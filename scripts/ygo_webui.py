#!/usr/bin/env python3
"""Zero-dependency local WebUI console for ygo-duel-ai.

Strictly binds to 127.0.0.1 (default port 18765).
Reuses core helpers/classes directly from scripts/ygo_tui.py and scripts/expansion_sync.py.
Uses only Python standard library.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = REPO_ROOT / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import expansion_sync  # noqa: E402
import ygo_tui  # noqa: E402

HUMAN_REPLAY_DIR = REPO_ROOT / "data" / "replays" / "human"
DEFAULT_WEBUI_PORT = 18765
AUTO_WATCH_COOLDOWN_S = 5.0
MAX_JSON_BODY_BYTES = 2 * 1024 * 1024


def _now_hms() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def _safe_is_file(p: Path) -> bool:
    try:
        return p.is_file()
    except (OSError, PermissionError):
        return False


def _safe_is_dir(p: Path) -> bool:
    try:
        return p.is_dir()
    except (OSError, PermissionError):
        return False


def _to_repo_rel_or_str(p: Path) -> str:
    try:
        return p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except Exception:
        return str(p)


def _validate_whitelisted_path(
    raw_path: str,
    allowed_dirs: Sequence[Path],
    allowed_exts: Sequence[str],
    require_suffix: str = "",
) -> Tuple[Optional[Path], str]:
    """Validate that raw_path resolves strictly inside allowed_dirs with an allowed extension."""
    s = str(raw_path or "").strip()
    if not s or "\x00" in s:
        return None, "路径不能为空"
    try:
        p = Path(s)
        if not p.is_absolute():
            p = REPO_ROOT / p
        resolved = p.resolve()
    except Exception:
        return None, f"非法路径: {s}"

    allowed_ok = False
    for base in allowed_dirs:
        try:
            base_res = base.resolve()
            resolved.relative_to(base_res)
            allowed_ok = True
            break
        except Exception:
            continue
    if not allowed_ok:
        return None, "路径超出允许的白名单目录"

    lower_name = resolved.name.lower()
    if require_suffix:
        if not lower_name.endswith(require_suffix.lower()):
            return None, f"不支持的文件后缀（需 {require_suffix}）"
    else:
        if not any(lower_name.endswith(ext.lower()) for ext in allowed_exts):
            return None, f"不支持的扩展名（允许: {', '.join(allowed_exts)}）"
    return resolved, ""


def _probe_local_mcp_configs() -> List[Dict[str, Any]]:
    home = Path.home()
    targets = [
        ("Antigravity 主配置", home / ".gemini" / "config" / "mcp_config.json", "json"),
        ("Antigravity 兼容配置", home / ".gemini" / "antigravity" / "mcp_config.json", "json"),
        ("DSH Desktop 配置", home / ".dsh" / "profiles" / "desktop" / "cordis.patch.yml", "yaml"),
    ]
    results: List[Dict[str, Any]] = []
    for label, path, kind in targets:
        exists = _safe_is_file(path)
        configured = False
        if exists:
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
                if kind == "json":
                    obj = json.loads(text)
                    servers = obj.get("mcpServers") if isinstance(obj, dict) else None
                    configured = isinstance(servers, dict) and ("ygo-duel-ai" in servers)
                else:
                    configured = ("ygo-duel-ai" in text) and ("mcp_diplomat_server.py" in text)
            except Exception:
                configured = False
        results.append({
            "label": label,
            "path": str(path),
            "exists": exists,
            "configured": configured,
        })
    return results


def _scan_human_replays(human_dir: Path = HUMAN_REPLAY_DIR) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not _safe_is_dir(human_dir):
        return items
    try:
        entries = list(human_dir.iterdir())
    except (OSError, PermissionError):
        return items
    for fp in entries:
        if not _safe_is_file(fp):
            continue
        ext = fp.suffix.lower()
        if ext not in (".yrp", ".yrp3d"):
            continue
        try:
            st = fp.stat()
            mtime = st.st_mtime
            size = st.st_size
        except OSError:
            mtime = 0.0
            size = 0
        items.append({
            "source": "Human",
            "label": fp.name,
            "stem": fp.stem,
            "mtime": mtime,
            "mtime_str": datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S") if mtime else "-",
            "size": size,
            "advice_jsonl": "",
            "summary_json": "",
            "replay_yrp": str(fp),
            "is_yrp3d": ext == ".yrp3d",
            "winner": None,
            "turns": None,
        })
    return items


class WebUIState:
    """Thread-safe state container shared by ThreadingHTTPServer handlers and auto-watch thread."""

    def __init__(
        self,
        extra_replay_whitelist: Optional[Sequence[Path]] = None,
        extra_deck_whitelist: Optional[Sequence[Path]] = None,
        expansion_dirs: Optional[Sequence[Path]] = None,
        expansion_cache_dir: Path = expansion_sync.DEFAULT_CACHE_DIR,
        config_path: Path = ygo_tui.DEFAULT_CONFIG_PATH,
    ) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._extra_replay_whitelist = list(extra_replay_whitelist or [])
        self._extra_deck_whitelist = list(extra_deck_whitelist or [])
        self._expansion_dirs = list(expansion_dirs) if expansion_dirs is not None else None
        self._expansion_cache_dir = Path(expansion_cache_dir)
        self._config_path = Path(config_path)

        self.cfg: Dict[str, Any] = ygo_tui.load_config(self._config_path)
        self.event_logs: Deque[str] = collections.deque(maxlen=80)
        self.expansion_state: Dict[str, Any] = expansion_sync.get_active_expansion_paths(
            cache_dir=self._expansion_cache_dir,
        )

        # Load card names using active expansion CDB if available
        active_cdb = self._resolve_active_cdb_path(self.expansion_state)
        self.card_names: Dict[int, str]
        self.card_aliases: Dict[int, int]
        self.card_names, self.card_aliases = ygo_tui.load_card_db(active_cdb)
        self.lflist_source: str
        self.lflists: List[Tuple[str, Dict[int, int]]]
        self.lflist_source, self.lflists = ygo_tui.load_lflists()
        self.decks: List[Dict[str, Any]] = ygo_tui.scan_decks(
            self.lflists, self.card_names, self.card_aliases,
        )
        self.models: List[str] = ygo_tui.scan_models(REPO_ROOT)

        self.monitor = ygo_tui.PortMonitor(
            str(self.cfg.get("host", "127.0.0.1")),
            int(self.cfg.get("port", 7911)),
            interval_s=1.0,
        )
        self.session: Optional[ygo_tui.BridgeSession] = None
        self.session_started_at: float = 0.0
        self.last_status: Dict[str, Any] = {}
        self.last_advice_rows: List[Dict[str, Any]] = []
        self.last_session_error: str = ""

        # Auto-watch storm-protection state
        self.auto_watch: bool = False
        self.auto_watch_paused_by_user: bool = False
        self.auto_watch_cooldown_until: float = 0.0

        self._watch_thread: Optional[threading.Thread] = None
        self._log_locked("WebUI 控制台已初始化")
        if self.expansion_state.get("has_expansions"):
            self._log_locked(
                f"已加载扩展卡库缓存: {self.expansion_state.get('expansion_cards_count', 0)} 张扩展卡 / "
                f"{self.expansion_state.get('expansion_scripts_count', 0)} 份脚本"
            )

    def _resolve_active_cdb_path(self, exp_state: Dict[str, Any]) -> Path:
        raw = str(exp_state.get("active_cdb", "") or "")
        if raw:
            p = Path(raw)
            if not p.is_absolute():
                p = REPO_ROOT / p
            if _safe_is_file(p):
                return p
        return ygo_tui.DEFAULT_CDB

    def _log_locked(self, msg: str) -> None:
        self.event_logs.append(f"[{_now_hms()}] {msg}")

    def log(self, msg: str) -> None:
        with self._lock:
            self._log_locked(msg)

    def start_background(self) -> None:
        # PortMonitor starts its polling thread inside __init__
        self._watch_thread = threading.Thread(target=self._auto_watch_loop, daemon=True)
        self._watch_thread.start()

    def shutdown(self) -> None:
        self._stop_event.set()
        self.monitor.stop()
        with self._lock:
            sess = self.session
            self.session = None
        if sess is not None:
            sess.stop()
            sess.cleanup_temp()
        if self._watch_thread is not None:
            self._watch_thread.join(timeout=1.5)

    def _allowed_deck_dirs(self) -> List[Path]:
        return [
            ygo_tui.MDPRO3_DECK_DIR,
            REPO_ROOT / "assets" / "decks",
            *self._extra_deck_whitelist,
        ]

    def _allowed_replay_dirs(self) -> List[Path]:
        return [
            ygo_tui.DEFAULT_RECORD_DIR,
            HUMAN_REPLAY_DIR,
            ygo_tui.MDPRO3_REPLAY_DIR,
            *self._extra_replay_whitelist,
        ]

    def _auto_watch_loop(self) -> None:
        while not self._stop_event.is_set():
            should_connect = False
            with self._lock:
                if self.session is not None and not self.session.is_alive():
                    st = self.session.read_status()
                    if st:
                        self.last_status = st
                    tail = self.session.get_stderr_tail()
                    if st.get("last_error"):
                        self.last_session_error = str(st["last_error"])
                    elif tail:
                        self.last_session_error = tail[-1]
                    old_sess = self.session
                    self.session = None
                    self.auto_watch_cooldown_until = time.monotonic() + AUTO_WATCH_COOLDOWN_S
                    err_brief = " ".join(str(self.last_session_error or "").splitlines()).strip()
                    if len(err_brief) > 160:
                        err_brief = err_brief[:157] + "..."
                    if err_brief:
                        self._log_locked(
                            f"Bridge 会话已结束（原因：{err_brief}），进入 {AUTO_WATCH_COOLDOWN_S:.0f}s 冷却防重连风暴"
                        )
                    else:
                        self._log_locked(f"Bridge 会话已结束，进入 {AUTO_WATCH_COOLDOWN_S:.0f}s 冷却防重连风暴")
                    try:
                        old_sess.cleanup_temp()
                    except Exception:
                        pass

                now = time.monotonic()
                if (
                    self.auto_watch
                    and not self.auto_watch_paused_by_user
                    and self.session is None
                    and now >= self.auto_watch_cooldown_until
                    and self.monitor.is_open
                ):
                    should_connect = True

            if should_connect:
                self.connect_bridge(trigger="auto_watch")

            self._stop_event.wait(0.5)

    def _build_session_cfg_locked(self) -> Dict[str, Any]:
        s_cfg = dict(self.cfg)
        exp = self.expansion_state
        if exp.get("has_expansions"):
            s_cfg["cdb_path"] = str(exp.get("active_cdb", "") or str(ygo_tui.DEFAULT_CDB))
            s_cfg["extra_script_dir"] = str(exp.get("extra_script_dir", "") or "")
            s_cfg["card_ir"] = str(exp.get("active_card_ir", "") or "")
        else:
            s_cfg["cdb_path"] = str(ygo_tui.DEFAULT_CDB)
            s_cfg["extra_script_dir"] = ""
            s_cfg["card_ir"] = ""
        return s_cfg

    def connect_bridge(self, trigger: str = "manual") -> Dict[str, Any]:
        with self._lock:
            if self.session is not None and self.session.is_alive():
                return {"ok": True, "already_running": True, "message": "Bridge 已在运行中"}
            if self.session is not None:
                old = self.session
                self.session = None
                try:
                    old.cleanup_temp()
                except Exception:
                    pass
            s_cfg = self._build_session_cfg_locked()
            sess = ygo_tui.BridgeSession(s_cfg)
            try:
                sess.start()
            except Exception as exc:
                self.last_session_error = str(exc)
                self._log_locked(f"启动 Bridge 失败: {exc}")
                sess.cleanup_temp()
                return {"ok": False, "error": str(exc)}
            self.session = sess
            self.session_started_at = time.time()
            self.last_status = {}
            self.last_advice_rows = []
            self.last_session_error = ""
            if trigger == "manual":
                self.auto_watch_paused_by_user = False
            self._log_locked(
                f"已发起连接 ({'自动守候' if trigger == 'auto_watch' else '手动'}) -> "
                f"{s_cfg.get('host')}:{s_cfg.get('port')} mode={s_cfg.get('mode')}"
            )
            return {"ok": True, "message": "Bridge 已启动"}

    def disconnect_bridge(self, pause_auto_watch: bool = True) -> Dict[str, Any]:
        with self._lock:
            sess = self.session
            self.session = None
            if pause_auto_watch:
                self.auto_watch_paused_by_user = True
                if self.auto_watch:
                    self._log_locked("手动断开已暂停本次自动守候（避免重连风暴）")
            self.auto_watch_cooldown_until = time.monotonic() + AUTO_WATCH_COOLDOWN_S
            if sess is not None:
                self._log_locked("正在断开 Bridge 会话...")
        if sess is not None:
            st = sess.read_status()
            sess.stop()
            sess.cleanup_temp()
            with self._lock:
                if st:
                    self.last_status = st
        return {"ok": True, "message": "已断开"}

    def set_auto_watch(self, enabled: bool) -> Dict[str, Any]:
        with self._lock:
            self.auto_watch = bool(enabled)
            if self.auto_watch:
                self.auto_watch_paused_by_user = False
                self._log_locked("已开启自动守候进房")
            else:
                self._log_locked("已关闭自动守候进房")
            return {
                "ok": True,
                "auto_watch": self.auto_watch,
                "auto_watch_paused_by_user": self.auto_watch_paused_by_user,
            }

    def update_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            new_cfg = dict(self.cfg)
            if "host" in updates:
                new_cfg["host"] = str(updates["host"]).strip() or "127.0.0.1"
            if "port" in updates:
                try:
                    port_i = int(updates["port"])
                    if not (1 <= port_i <= 65535):
                        return {"ok": False, "error": "端口必须在 1-65535 之间"}
                    new_cfg["port"] = port_i
                except (TypeError, ValueError):
                    return {"ok": False, "error": "端口格式无效"}
            if "name" in updates:
                new_cfg["name"] = str(updates["name"]).strip() or "YGO_AI"
            if "mode" in updates:
                m = str(updates["mode"]).strip()
                if m not in ("auto", "copilot", "copilot_observer"):
                    return {"ok": False, "error": f"无效模式: {m}"}
                new_cfg["mode"] = m
            if "persona" in updates:
                p = str(updates["persona"]).strip().lower()
                if p not in ygo_tui.PERSONA_LABELS:
                    return {"ok": False, "error": f"无效拟人难度档位: {p}"}
                new_cfg["persona"] = p
            if "deck" in updates:
                d_str = str(updates["deck"]).strip()
                if d_str:
                    resolved, err = _validate_whitelisted_path(
                        d_str, self._allowed_deck_dirs(), (".ydk",),
                    )
                    if resolved is None:
                        return {"ok": False, "error": f"卡组路径非法: {err}"}
                    new_cfg["deck"] = _to_repo_rel_or_str(resolved)
            if "model" in updates:
                new_cfg["model"] = str(updates["model"]).strip() or ygo_tui.DEFAULT_MODEL
            if "turn_order" in updates:
                to_s = str(updates["turn_order"]).strip()
                if to_s not in ("auto", "first", "second"):
                    return {"ok": False, "error": f"无效先后攻设置: {to_s}"}
                new_cfg["turn_order"] = to_s
            if "hand_choice" in updates:
                hc = str(updates["hand_choice"]).strip()
                if hc not in ("random", "rock", "paper", "scissors"):
                    return {"ok": False, "error": f"无效猜拳设置: {hc}"}
                new_cfg["hand_choice"] = hc
            if "room_pass" in updates:
                new_cfg["room_pass"] = str(updates["room_pass"])
            if "record_dir" in updates:
                new_cfg["record_dir"] = str(updates["record_dir"]).strip() or "data/replays/live"
            if "top_k" in updates:
                try:
                    tk = max(1, min(10, int(updates["top_k"])))
                    new_cfg["top_k"] = tk
                except (TypeError, ValueError):
                    return {"ok": False, "error": "top_k 必须为整数"}

            old_target = (str(self.cfg.get("host")), int(self.cfg.get("port", 7911)))
            new_target = (str(new_cfg.get("host")), int(new_cfg.get("port", 7911)))
            self.cfg = new_cfg
            ygo_tui.save_config(self.cfg, self._config_path)
            if old_target != new_target:
                self.monitor.set_target(new_target[0], new_target[1])
            p_cur = str(new_cfg.get("persona", "normal"))
            p_lbl = ygo_tui.PERSONA_LABELS.get(p_cur, p_cur)
            self._log_locked(
                f"配置已保存: {new_cfg['host']}:{new_cfg['port']} | mode={new_cfg['mode']} | "
                f"persona={p_cur}({p_lbl}) | deck={Path(str(new_cfg['deck'])).name}"
            )
            return {
                "ok": True,
                "config": dict(self.cfg),
                "persona": p_cur,
                "persona_label": p_lbl,
            }

    def reload_expansions(self, force: bool = True) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            exp_state = expansion_sync.sync_expansions(
                expansion_dirs=self._expansion_dirs,
                cache_dir=self._expansion_cache_dir,
                force=force,
            )
        except Exception as exc:
            self.log(f"扩展卡库热重载失败: {exc}")
            return {"ok": False, "error": str(exc)}

        active_cdb = self._resolve_active_cdb_path(exp_state)
        card_names, card_aliases = ygo_tui.load_card_db(active_cdb)
        lflist_source, lflists = ygo_tui.load_lflists()
        decks = ygo_tui.scan_decks(lflists, card_names, card_aliases)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        exp_state["reload_elapsed_ms"] = elapsed_ms

        with self._lock:
            self.expansion_state = exp_state
            self.card_names = card_names
            self.card_aliases = card_aliases
            self.lflist_source = lflist_source
            self.lflists = lflists
            self.decks = decks
            self._log_locked(
                f"扩展卡库已刷新 ({elapsed_ms:.0f}ms): "
                f"扩展卡={exp_state.get('expansion_cards_count', 0)}, "
                f"脚本={exp_state.get('expansion_scripts_count', 0)}, "
                f"总卡名={len(card_names)}"
            )
        return {
            "ok": True,
            "expansions": exp_state,
            "total_card_names": len(card_names),
            "elapsed_ms": elapsed_ms,
        }

    def send_bridge_command(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        cmd = str(body.get("cmd", "") or "").strip()
        if cmd not in ("swap_deck", "switch_seat", "start_duel", "quit"):
            return 400, {"ok": False, "error": f"不支持的控制命令: {cmd}"}

        payload: Dict[str, Any]
        if cmd == "swap_deck":
            raw_deck = str(body.get("deck", "") or "").strip()
            resolved, err = _validate_whitelisted_path(
                raw_deck, self._allowed_deck_dirs(), (".ydk",),
            )
            if resolved is None:
                return 400, {"ok": False, "error": f"swap_deck 路径非法: {err}"}
            if not _safe_is_file(resolved):
                return 400, {"ok": False, "error": f"卡组文件不存在: {raw_deck}"}
            deck_str = _to_repo_rel_or_str(resolved)
            payload = {"cmd": "swap_deck", "deck": deck_str}
        elif cmd == "switch_seat":
            target = str(body.get("target", "") or "").strip()
            if target not in ("observer", "duelist", "toggle_seat"):
                return 400, {"ok": False, "error": f"不支持的席位目标: {target}"}
            payload = {"cmd": "switch_seat", "target": target}
        else:
            payload = {"cmd": cmd}

        with self._lock:
            sess = self.session
            if sess is None or not sess.is_alive():
                return 409, {"ok": False, "error": "当前无活跃 Bridge 会话"}
            ok = sess.send_cmd(payload)
            if not ok:
                return 500, {"ok": False, "error": "向 Bridge 发送控制命令失败"}
            if cmd == "swap_deck":
                self.cfg["deck"] = payload["deck"]
                ygo_tui.save_config(self.cfg, self._config_path)
            elif cmd == "switch_seat" and payload["target"] == "observer":
                self._log_locked("已发送切入观战席指令（只读锁死，零 CTOS_RESPONSE）")
            self._log_locked(f"已发送大厅命令: {cmd} {payload.get('target', payload.get('deck', ''))}")
            return 200, {"ok": True, "sent": payload}

    def get_state_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            sess = self.session
            alive = sess is not None and sess.is_alive()
            status = dict(self.last_status)
            recent_advice = list(self.last_advice_rows)
            stderr_tail: List[str] = []
            if sess is not None:
                st_live = sess.read_status()
                if st_live:
                    status = st_live
                    self.last_status = st_live
                adv_path = str(status.get("advice_jsonl", "") or "")
                if adv_path:
                    recent_advice = sess.read_recent_advice(adv_path, limit=8)
                    self.last_advice_rows = recent_advice
                elif isinstance(status.get("last_advice"), dict):
                    recent_advice = [status["last_advice"]]
                stderr_tail = sess.get_stderr_tail()

            deck_str = str(status.get("deck") or self.cfg.get("deck", ""))
            deck_info = ygo_tui.find_deck_info(deck_str, self.decks)
            cooldown_rem = max(0.0, self.auto_watch_cooldown_until - time.monotonic())
            cur_persona = str(self.cfg.get("persona", "normal") or "normal")
            if cur_persona not in ygo_tui.PERSONA_LABELS:
                cur_persona = "normal"
            persona_label = ygo_tui.PERSONA_LABELS[cur_persona]
            return {
                "ok": True,
                "config": dict(self.cfg),
                "persona": cur_persona,
                "persona_label": persona_label,
                "persona_options": [
                    {"key": k, "label": ygo_tui.PERSONA_LABELS[k]}
                    for k in ygo_tui.PERSONA_ORDER
                ],
                "port_alive": bool(self.monitor.is_open),
                "auto_watch": self.auto_watch,
                "auto_watch_paused_by_user": self.auto_watch_paused_by_user,
                "auto_watch_cooldown_s": round(cooldown_rem, 1),
                "bridge_alive": alive,
                "bridge_status": status,
                "recent_advice": recent_advice,
                "stderr_tail": stderr_tail,
                "last_session_error": self.last_session_error,
                "deck_info": deck_info,
                "expansions": dict(self.expansion_state),
                "total_card_names": len(self.card_names),
                "phase_names": {str(k): v for k, v in ygo_tui.PHASE_NAMES.items()},
                "logs": list(self.event_logs),
            }

    def get_assets_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                "lflist_source": self.lflist_source,
                "decks": list(self.decks),
                "models": list(self.models),
                "total_card_names": len(self.card_names),
            }

    def get_replays_snapshot(self) -> Dict[str, Any]:
        raw_items = ygo_tui.scan_replays(
            record_dir=ygo_tui.DEFAULT_RECORD_DIR,
            mdpro3_replay_dir=ygo_tui.MDPRO3_REPLAY_DIR,
        )
        items: List[Dict[str, Any]] = []
        seen_paths: set[str] = set()
        for it in raw_items:
            adv_p = it.get("advice_path")
            sum_p = it.get("summary_path")
            yrp_p = it.get("yrp_path")
            adv_s = str(adv_p) if adv_p else ""
            sum_s = str(sum_p) if sum_p else ""
            yrp_s = str(yrp_p) if yrp_p else ""
            if yrp_s:
                seen_paths.add(yrp_s)
            mtime = float(it.get("mtime", 0.0) or 0.0)
            label = str(it.get("prefix", "") or "")
            if not label and yrp_p is not None:
                label = yrp_p.name
            elif not label and adv_p is not None:
                label = adv_p.name
            size = 0
            for cand in (yrp_p, adv_p, sum_p):
                if cand is not None:
                    try:
                        size += int(cand.stat().st_size)
                    except OSError:
                        pass
            items.append({
                "source": str(it.get("source", "Live")),
                "label": label,
                "stem": str(it.get("prefix", "") or ""),
                "mtime": mtime,
                "mtime_str": datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S") if mtime else "-",
                "size": size,
                "advice_jsonl": adv_s,
                "summary_json": sum_s,
                "replay_yrp": yrp_s,
                "is_yrp3d": yrp_s.lower().endswith(".yrp3d"),
                "winner": None,
                "turns": None,
            })
        for h in _scan_human_replays(HUMAN_REPLAY_DIR):
            if h["replay_yrp"] not in seen_paths:
                items.append(h)
        items.sort(key=lambda x: float(x.get("mtime", 0.0) or 0.0), reverse=True)
        return {"ok": True, "replays": items}

    def review_replay(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        raw_advice = str(body.get("advice_jsonl", "") or "").strip()
        raw_yrp = str(body.get("replay_yrp", "") or "").strip()
        raw_summary = str(body.get("summary_json", "") or "").strip()
        deep_analyze = bool(body.get("deep_analyze", False))

        if not raw_advice and not raw_yrp:
            return 400, {"ok": False, "error": "请提供 advice_jsonl 或 replay_yrp 路径"}

        allowed_dirs = self._allowed_replay_dirs()
        summary_obj: Optional[Dict[str, Any]] = None
        if raw_summary:
            s_path, err = _validate_whitelisted_path(raw_summary, allowed_dirs, (".json",))
            if s_path is None:
                return 400, {"ok": False, "error": f"summary_json 路径非法: {err}"}
            if _safe_is_file(s_path):
                try:
                    summary_obj = json.loads(s_path.read_text(encoding="utf-8"))
                except Exception:
                    summary_obj = None

        if raw_advice:
            a_path, err = _validate_whitelisted_path(
                raw_advice, allowed_dirs, (".jsonl",), require_suffix=".advice.jsonl",
            )
            if a_path is None:
                return 400, {"ok": False, "error": f"advice_jsonl 路径非法: {err}"}
            if not _safe_is_file(a_path):
                return 404, {"ok": False, "error": f"复盘文件不存在: {a_path.name}"}
            # Auto-discover sibling .summary.json if omitted
            if summary_obj is None:
                stem = a_path.name[: -len(".advice.jsonl")]
                sib = a_path.parent / f"{stem}.summary.json"
                if _safe_is_file(sib):
                    try:
                        summary_obj = json.loads(sib.read_text(encoding="utf-8"))
                    except Exception:
                        summary_obj = None
            report = ygo_tui.analyze_advice_jsonl(a_path, summary=summary_obj)
            return 200, {"ok": True, "kind": "advice", "review": report}

        # YRP / YRP3D branch
        y_path, err = _validate_whitelisted_path(raw_yrp, allowed_dirs, (".yrp", ".yrp3d"))
        if y_path is None:
            return 400, {"ok": False, "error": f"录像路径非法: {err}"}
        if y_path.suffix.lower() == ".yrp3d":
            return 200, {
                "ok": False,
                "is_yrp3d": True,
                "error": "检测到 MDPro3 3D 录像 (.yrp3d)，当前 C++ 内核仅支持标准 .yrp 录像深度分析。",
            }
        if not _safe_is_file(y_path):
            return 404, {"ok": False, "error": f"录像文件不存在: {y_path.name}"}

        if not deep_analyze:
            return 200, {
                "ok": True,
                "kind": "yrp_info",
                "replay_yrp": str(y_path),
                "name": y_path.name,
                "size": y_path.stat().st_size,
                "message": "标准 .yrp 录像就绪，点击「深度分析（C++ 内核）」开始复盘。",
            }

        with self._lock:
            model_path = str(self.cfg.get("model", ygo_tui.DEFAULT_MODEL) or ygo_tui.DEFAULT_MODEL)
        analysis = ygo_tui.run_yrp_deep_analysis(y_path, model_path=model_path)
        return 200, {"ok": bool(analysis.get("ok", False)), "kind": "yrp_deep", "analysis": analysis}

    def get_mcp_config_snapshot(self) -> Dict[str, Any]:
        snippet = ygo_tui.build_mcp_config_snippet()
        return {
            "ok": True,
            "snippet": snippet,
            "snippet_json": json.dumps(snippet, ensure_ascii=False, indent=2),
            "targets": _probe_local_mcp_configs(),
        }


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ygo-duel-ai 本地控制台</title>
<style>
  :root {
    --bg: #0b1020;
    --panel: #131b2e;
    --panel2: #1a243d;
    --border: #263452;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --cyan: #38bdf8;
    --green: #10b981;
    --amber: #f59e0b;
    --red: #f43f5e;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: "Segoe UI", "Microsoft YaHei", system-ui, sans-serif;
    background: var(--bg); color: var(--text); font-size: 14px;
  }
  button, input, select {
    font: inherit; color: var(--text); background: var(--panel2);
    border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px;
  }
  button { cursor: pointer; transition: background .15s, border-color .15s; }
  button:hover { border-color: var(--cyan); background: #223052; }
  button.primary { background: #0284c7; border-color: #38bdf8; }
  button.primary:hover { background: #0369a1; }
  button.danger { background: #be123c; border-color: #fb7185; }
  button.danger:hover { background: #9f1239; }
  button.success { background: #047857; border-color: #34d399; }
  button.small { padding: 4px 8px; font-size: 12px; }
  button:disabled { opacity: .45; cursor: not-allowed; }
  .topbar {
    position: sticky; top: 0; z-index: 20;
    background: rgba(11,16,32,.96); border-bottom: 1px solid var(--border);
    padding: 10px 16px; display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
  }
  .brand { font-weight: 700; font-size: 16px; color: var(--cyan); margin-right: 6px; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 999px; padding: 4px 10px; font-size: 12px;
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--red); display: inline-block; }
  .dot.on { background: var(--green); box-shadow: 0 0 8px var(--green); }
  .dot.warn { background: var(--amber); }
  .badge {
    display: inline-block; padding: 2px 7px; border-radius: 4px; font-size: 11px;
    border: 1px solid transparent;
  }
  .badge.ok { background: rgba(16,185,129,.18); color: #6ee7b7; border-color: rgba(16,185,129,.4); }
  .badge.warn { background: rgba(245,158,11,.18); color: #fcd34d; border-color: rgba(245,158,11,.4); }
  .badge.err { background: rgba(244,63,94,.18); color: #fda4af; border-color: rgba(244,63,94,.4); }
  .badge.info { background: rgba(56,189,248,.16); color: #7dd3fc; border-color: rgba(56,189,248,.35); }
  .spacer { flex: 1; }
  .tabs {
    display: flex; gap: 6px; padding: 10px 16px 0; border-bottom: 1px solid var(--border);
    background: #0f1629;
  }
  .tab {
    padding: 8px 14px; border: 1px solid transparent; border-bottom: none;
    border-radius: 8px 8px 0 0; color: var(--muted); background: transparent;
  }
  .tab.active {
    color: var(--cyan); background: var(--bg); border-color: var(--border); font-weight: 600;
  }
  .wrap { max-width: 1320px; margin: 0 auto; padding: 14px 16px 28px; }
  .pane { display: none; }
  .pane.active { display: block; }
  .grid { display: grid; gap: 12px; }
  .grid-2 { grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); }
  .grid-4 { grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px;
  }
  .card h3 { margin: 0 0 10px; font-size: 14px; color: var(--cyan); }
  .kpi-label { font-size: 12px; color: var(--muted); }
  .kpi-val { font-size: 20px; font-weight: 700; margin-top: 4px; }
  .winbar {
    height: 12px; background: #1e293b; border-radius: 999px; overflow: hidden;
    border: 1px solid var(--border); margin-top: 6px;
  }
  .winbar > div { height: 100%; background: linear-gradient(90deg, #0ea5e9, #10b981); transition: width .25s; }
  .row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid rgba(38,52,82,.7); }
  th { color: var(--muted); font-weight: 600; font-size: 12px; }
  tr:hover td { background: rgba(56,189,248,.05); }
  .logs {
    font-family: Consolas, monospace; font-size: 12px; color: var(--muted);
    background: #0a0f1d; border: 1px solid var(--border); border-radius: 6px;
    padding: 8px 10px; max-height: 160px; overflow-y: auto; white-space: pre-wrap;
  }
  .field { display: flex; flex-direction: column; gap: 4px; }
  .field label { font-size: 12px; color: var(--muted); }
  pre.code {
    background: #0a0f1d; border: 1px solid var(--border); border-radius: 6px;
    padding: 10px; overflow-x: auto; font-size: 12px; margin: 8px 0 0;
  }
  .split { display: grid; grid-template-columns: 380px 1fr; gap: 12px; }
  @media (max-width: 900px) { .split { grid-template-columns: 1fr; } }
  .list-item {
    padding: 9px 10px; border: 1px solid var(--border); border-radius: 8px;
    margin-bottom: 6px; cursor: pointer; background: var(--panel2);
  }
  .list-item:hover, .list-item.sel { border-color: var(--cyan); background: #1e2d4f; }
  .modal-bg {
    position: fixed; inset: 0; background: rgba(0,0,0,.65);
    display: none; align-items: center; justify-content: center; z-index: 50;
  }
  .modal-bg.open { display: flex; }
  .modal {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    width: min(640px, 92vw); max-height: 82vh; overflow-y: auto; padding: 18px;
  }
  .toast {
    position: fixed; right: 16px; bottom: 16px; z-index: 60;
    background: #1e293b; border: 1px solid var(--cyan); color: var(--text);
    padding: 10px 14px; border-radius: 8px; font-size: 13px; display: none;
  }
  .toast.show { display: block; }
  .muted { color: var(--muted); }
</style>
</head>
<body>
<div class="topbar">
  <span class="brand">ygo-duel-ai 控制台</span>
  <span class="pill"><span id="port-dot" class="dot"></span><span id="port-text">127.0.0.1:7911</span></span>
  <span class="pill">卡组: <strong id="top-deck">-</strong> <span id="top-deck-badge" class="badge info">-</span></span>
  <span class="pill">模型: <span id="top-model">-</span></span>
  <span class="pill">难度:
    <select id="top-persona" style="padding:2px 6px;font-size:12px">
      <option value="instant">极速测试 (无延迟)</option>
      <option value="casual">休闲 (轻松娱乐)</option>
      <option value="normal" selected>进阶 (拟人推荐)</option>
      <option value="serious">认真 (高强对局)</option>
      <option value="tryhard">全力 (深度搜索)</option>
    </select>
  </span>
  <span class="pill">先后攻/猜拳: <span id="top-meta">-</span></span>
  <span class="spacer"></span>
  <button id="btn-reload-exp" class="small" title="重新扫描 MDPro3 expansions 与 data/diy_expansions">🔄 刷新 DIY / 扩展卡库 <span id="exp-badge" class="badge info">0</span></button>
  <label class="pill" style="cursor:pointer"><input type="checkbox" id="chk-autowatch"> 自动守候 <span id="aw-cool" class="muted"></span></label>
  <button id="btn-connect" class="primary">连接</button>
  <button id="btn-disconnect" class="danger" disabled>断开</button>
</div>

<div class="tabs">
  <button class="tab active" data-tab="monitor">对局监控</button>
  <button class="tab" data-tab="decks">卡组池（只读）</button>
  <button class="tab" data-tab="replays">复盘回看</button>
  <button class="tab" data-tab="settings">设置与 MCP</button>
</div>

<div class="wrap">
  <!-- Monitor Tab -->
  <div id="tab-monitor" class="pane active">
    <div id="lobby-card" class="card" style="margin-bottom:12px">
      <h3>大厅准备与热控制（不断线）</h3>
      <div class="row" style="margin-bottom:10px">
        <span class="badge info" id="bridge-state-badge">未连接</span>
        <span id="seat-info" class="muted">席位: -</span>
        <span id="ver-info" class="muted">协议: -</span>
      </div>
      <div class="row" style="margin-bottom:10px">
        <button id="btn-cmd-swap">热切当前选中卡组</button>
        <button id="btn-cmd-obs">切观战参谋（只读）</button>
        <button id="btn-cmd-duelist">切回玩家席</button>
        <button id="btn-cmd-toggle">换座</button>
        <button id="btn-cmd-start" class="success">房主开局</button>
      </div>
      <div id="lobby-players" class="muted">等待房间玩家列表...</div>
    </div>

    <div class="grid grid-4" style="margin-bottom:12px">
      <div class="card">
        <div class="kpi-label">回合 / 阶段</div>
        <div class="kpi-val" id="hud-turn">T0 · -</div>
      </div>
      <div class="card">
        <div class="kpi-label">双方 LP (P0 vs P1)</div>
        <div class="kpi-val" id="hud-lp">8000 / 8000</div>
      </div>
      <div class="card">
        <div class="kpi-label">胜率预估</div>
        <div class="kpi-val" id="hud-winprob">50.0%</div>
        <div class="winbar"><div id="hud-winbar" style="width:50%"></div></div>
      </div>
      <div class="card">
        <div class="kpi-label">决策耗时 / 空连锁 / RETRY</div>
        <div class="kpi-val" id="hud-perf" style="font-size:15px">0.0ms | 0 | 0</div>
        <div class="kpi-label" id="hud-perf-sub">最大 0.0ms · 决策 0 步</div>
      </div>
    </div>

    <div class="grid grid-2">
      <div class="card">
        <h3>Top-3 候选决策</h3>
        <table>
          <thead><tr><th>#</th><th>动作类别</th><th>中文卡名</th><th>先验 P</th><th>估值 Q</th></tr></thead>
          <tbody id="hud-cands"><tr><td colspan="5" class="muted">等待实战决策...</td></tr></tbody>
        </table>
      </div>
      <div class="card">
        <h3>运行事件日志</h3>
        <div id="event-logs" class="logs">暂无日志</div>
      </div>
    </div>
  </div>

  <!-- Decks Tab -->
  <div id="tab-decks" class="pane">
    <div class="card">
      <div class="row" style="margin-bottom:10px">
        <input id="deck-search" type="text" placeholder="搜索卡组名称或路径..." style="min-width:240px">
        <select id="deck-source">
          <option value="ALL">全部来源</option>
          <option value="MDPro3">仅 MDPro3</option>
          <option value="Repo">仅 Repo</option>
        </select>
        <label style="display:flex;align-items:center;gap:6px;cursor:pointer">
          <input type="checkbox" id="deck-only-ok"> 仅看 0 违规
        </label>
        <span class="spacer"></span>
        <span id="deck-meta" class="muted">-</span>
      </div>
      <div style="overflow-x:auto">
        <table>
          <thead><tr><th>来源</th><th>卡组名</th><th>张数 (主/额/副)</th><th>禁卡表状态</th><th>操作</th></tr></thead>
          <tbody id="deck-tbody"><tr><td colspan="5" class="muted">加载中...</td></tr></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- Replays Tab -->
  <div id="tab-replays" class="pane">
    <div class="split">
      <div class="card">
        <div class="row" style="margin-bottom:8px">
          <h3 style="margin:0">录像与复盘列表</h3>
          <span class="spacer"></span>
          <button id="btn-refresh-replays" class="small">刷新</button>
        </div>
        <div id="replay-list" style="max-height:62vh;overflow-y:auto"></div>
      </div>
      <div class="card">
        <h3>复盘详情</h3>
        <div id="replay-detail" class="muted">请在左侧选择一条录像或实战复盘记录。</div>
      </div>
    </div>
  </div>

  <!-- Settings & MCP Tab -->
  <div id="tab-settings" class="pane">
    <div class="grid grid-2">
      <div class="card">
        <h3>连接与对局配置（持久化至 data/tui_last_config.json）</h3>
        <div class="grid grid-2" style="margin-bottom:10px">
          <div class="field"><label>主机 Host</label><input id="cfg-host" type="text"></div>
          <div class="field"><label>端口 Port</label><input id="cfg-port" type="number" min="1" max="65535"></div>
          <div class="field"><label>昵称 Name</label><input id="cfg-name" type="text"></div>
          <div class="field"><label>模式 Mode</label>
            <select id="cfg-mode">
              <option value="auto">自动出牌 (auto)</option>
              <option value="copilot">参谋提示 (copilot)</option>
              <option value="copilot_observer">观战参谋 (只读)</option>
            </select>
          </div>
          <div class="field"><label>拟人难度档位 Persona</label>
            <select id="cfg-persona">
              <option value="instant">极速测试 (无延迟)</option>
              <option value="casual">休闲 (轻松娱乐)</option>
              <option value="normal" selected>进阶 (拟人推荐)</option>
              <option value="serious">认真 (高强对局)</option>
              <option value="tryhard">全力 (深度搜索)</option>
            </select>
          </div>
          <div class="field"><label>ONNX 模型</label><select id="cfg-model"></select></div>
          <div class="field"><label>先后攻偏好</label>
            <select id="cfg-turn">
              <option value="auto">自动</option>
              <option value="first">先攻</option>
              <option value="second">后攻</option>
            </select>
          </div>
          <div class="field"><label>猜拳策略</label>
            <select id="cfg-hand">
              <option value="random">随机</option>
              <option value="rock">石头</option>
              <option value="paper">布</option>
              <option value="scissors">剪刀</option>
            </select>
          </div>
          <div class="field"><label>房间密码（可选）</label><input id="cfg-pass" type="text"></div>
        </div>
        <div class="row">
          <button id="btn-save-cfg" class="primary">保存配置</button>
          <span id="cfg-save-hint" class="muted"></span>
        </div>
      </div>

      <div class="card">
        <div class="row" style="margin-bottom:8px">
          <h3 style="margin:0">MCP 外交官状态与配置</h3>
          <span class="spacer"></span>
          <button id="btn-copy-mcp" class="small">一键复制 JSON</button>
        </div>
        <div id="mcp-targets"></div>
        <pre id="mcp-json" class="code">加载中...</pre>
      </div>
    </div>
  </div>
</div>

<!-- Deck Detail Modal -->
<div id="deck-modal" class="modal-bg">
  <div class="modal">
    <div class="row" style="margin-bottom:10px">
      <h3 id="modal-title" style="margin:0">卡组禁卡表详情</h3>
      <span class="spacer"></span>
      <button id="btn-close-modal" class="small">关闭</button>
    </div>
    <div id="modal-body"></div>
  </div>
</div>

<div id="toast" class="toast"></div>

<script>
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let appState = null;
let allDecks = [];
let allModels = [];
let selectedReplayIdx = -1;
let allReplays = [];
let settingsLoaded = false;

function toast(msg, isErr = false) {
  const el = $('toast');
  el.textContent = msg;
  el.style.borderColor = isErr ? '#f43f5e' : '#38bdf8';
  el.classList.add('show');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.remove('show'), 2600);
}

async function api(url, method = 'GET', body = null) {
  const opts = { method, headers: {} };
  if (body !== null) {
    opts.headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(body);
  }
  const resp = await fetch(url, opts);
  const data = await resp.json();
  return { status: resp.status, data };
}

// Tabs
document.querySelectorAll('.tab').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b === btn));
    document.querySelectorAll('.pane').forEach(p => p.classList.toggle('active', p.id === 'tab-' + btn.dataset.tab));
    if (btn.dataset.tab === 'decks' && !allDecks.length) loadAssets();
    if (btn.dataset.tab === 'replays') loadReplays();
    if (btn.dataset.tab === 'settings') { loadMcp(); if (!allModels.length) loadAssets(); }
  });
});

function renderState(s) {
  appState = s;
  const cfg = s.config || {};
  $('port-dot').className = 'dot ' + (s.port_alive ? 'on' : '');
  $('port-text').textContent = `${cfg.host || '127.0.0.1'}:${cfg.port || 7911}`;
  const di = s.deck_info;
  const deckName = di ? di.name : String(cfg.deck || '-').split(/[\\/]/).pop();
  $('top-deck').textContent = deckName;
  const badge = $('top-deck-badge');
  if (di) {
    badge.textContent = di.badge;
    badge.className = 'badge ' + (di.ok_all ? 'ok' : 'warn');
  } else {
    badge.textContent = '未知';
    badge.className = 'badge info';
  }
  $('top-model').textContent = String(cfg.model || '-').split(/[\\/]/).pop();
  const curPersona = s.persona || cfg.persona || 'normal';
  const curPersonaLabel = s.persona_label || curPersona;
  if ($('top-persona') && document.activeElement !== $('top-persona')) {
    $('top-persona').value = curPersona;
  }
  $('top-meta').textContent = `${cfg.turn_order || 'auto'} / ${cfg.hand_choice || 'random'}`;

  const exp = s.expansions || {};
  const expCount = exp.expansion_cards_count || 0;
  const expB = $('exp-badge');
  expB.textContent = exp.has_expansions ? `${expCount} DIY` : '0';
  expB.className = 'badge ' + (exp.has_expansions ? 'ok' : 'info');

  $('chk-autowatch').checked = !!s.auto_watch && !s.auto_watch_paused_by_user;
  $('aw-cool').textContent = s.auto_watch_cooldown_s > 0 ? `(冷却 ${s.auto_watch_cooldown_s}s)` : (s.auto_watch_paused_by_user ? '(手动已暂停)' : '');
  $('btn-connect').disabled = !!s.bridge_alive;
  $('btn-disconnect').disabled = !s.bridge_alive;

  const st = s.bridge_status || {};
  const bBadge = $('bridge-state-badge');
  if (s.bridge_alive) {
    bBadge.textContent = st.duel_started ? '对局进行中' : (st.connected ? '大厅已连接' : '连接中...');
    bBadge.className = 'badge ' + (st.duel_started ? 'ok' : 'info');
  } else {
    bBadge.textContent = s.last_session_error ? '已断开（有错误）' : '未连接';
    bBadge.className = 'badge ' + (s.last_session_error ? 'err' : 'warn');
  }
  const seatDesc = st.is_observer ? '观战席(只读)' : (typeof st.seat === 'number' ? `玩家席 P${st.seat}` : '未分配');
  const activePersonaLabel = st.persona_label || curPersonaLabel;
  $('seat-info').textContent = `席位: ${seatDesc}${st.is_host ? ' [房主]' : ''} · 模式: ${st.mode || cfg.mode || '-'} · 难度: ${activePersonaLabel}`;
  $('ver-info').textContent = `协议: ${st.negotiated_version || '-'}`;

  const players = st.lobby_players || {};
  const ready = st.seat_ready || {};
  const pKeys = Object.keys(players);
  if (pKeys.length) {
    $('lobby-players').innerHTML = pKeys.map(k =>
      `<span class="pill" style="margin-right:6px">席位 ${esc(k)}: ${esc(players[k])} <span class="badge ${ready[k] ? 'ok' : 'warn'}">${ready[k] ? '已准备' : '未准备'}</span></span>`
    ).join('');
  } else {
    $('lobby-players').textContent = s.bridge_alive ? '等待服务端同步玩家列表...' : '尚未连接房间';
  }

  const inLobby = s.bridge_alive && !st.duel_started;
  ['btn-cmd-swap','btn-cmd-obs','btn-cmd-duelist','btn-cmd-toggle','btn-cmd-start'].forEach(id => {
    $(id).disabled = !inLobby;
  });

  const turn = st.turns || 0;
  const lp = st.lp || [8000, 8000];
  const lastAdv = st.last_advice || null;
  const phMap = s.phase_names || {};
  const ph = lastAdv ? (phMap[String(lastAdv.phase || 0)] || '-') : '-';
  $('hud-turn').textContent = `T${turn} · ${ph}`;
  $('hud-lp').textContent = `${lp[0]} / ${lp[1]}`;
  const wp = (lastAdv && lastAdv.advice && typeof lastAdv.advice.root_win_prob === 'number')
    ? lastAdv.advice.root_win_prob : 0.5;
  $('hud-winprob').textContent = `${(wp * 100).toFixed(1)}%`;
  $('hud-winbar').style.width = `${Math.max(0, Math.min(100, wp * 100)).toFixed(1)}%`;

  const avgMs = Number(st.avg_advise_ms || 0);
  const maxMs = Number(st.max_advise_ms || 0);
  const advCnt = Number(st.advice_count || 0);
  const emptyCh = Number(st.empty_chains_shortcircuited || 0);
  const retries = Number(st.retries_seen || 0);
  const recovered = Number(st.retries_recovered || 0);
  $('hud-perf').textContent = `${avgMs.toFixed(1)}ms | 空连锁 ${emptyCh} | RETRY ${retries}(${recovered})`;
  $('hud-perf-sub').textContent = `最大 ${maxMs.toFixed(1)}ms · 决策 ${advCnt} 步`;

  const cands = (lastAdv && lastAdv.advice && Array.isArray(lastAdv.advice.candidates)) ? lastAdv.advice.candidates.slice(0, 3) : [];
  if (cands.length) {
    $('hud-cands').innerHTML = cands.map((c, i) =>
      `<tr><td>#${i+1}</td><td>${esc(c.category || 'act')}</td><td>${esc(c.card_name || '-')}</td><td>${(Number(c.prior||0)*100).toFixed(1)}%</td><td>${(Number(c.q_value||0)*100).toFixed(1)}%</td></tr>`
    ).join('');
  } else {
    $('hud-cands').innerHTML = '<tr><td colspan="5" class="muted">等待实战决策...</td></tr>';
  }

  const logs = s.logs || [];
  $('event-logs').textContent = logs.length ? logs.slice(-20).reverse().join('\n') : '暂无日志';

  if (!settingsLoaded) {
    $('cfg-host').value = cfg.host || '127.0.0.1';
    $('cfg-port').value = cfg.port || 7911;
    $('cfg-name').value = cfg.name || 'YGO_AI';
    $('cfg-mode').value = cfg.mode || 'auto';
    $('cfg-persona').value = curPersona;
    $('cfg-turn').value = cfg.turn_order || 'auto';
    $('cfg-hand').value = cfg.hand_choice || 'random';
    $('cfg-pass').value = cfg.room_pass || '';
    settingsLoaded = true;
  }
}

async function pollState() {
  try {
    const { data } = await api('/api/state');
    if (data && data.ok) renderState(data);
  } catch (e) {}
}

async function loadAssets() {
  const { data } = await api('/api/assets');
  if (!data || !data.ok) return;
  allDecks = data.decks || [];
  allModels = data.models || [];
  $('deck-meta').textContent = `共 ${allDecks.length} 套卡组 · 禁卡表: ${data.lflist_source || '-'}`;
  const sel = $('cfg-model');
  const curModel = (appState && appState.config && appState.config.model) || '';
  sel.innerHTML = allModels.map(m => `<option value="${esc(m)}" ${m === curModel ? 'selected' : ''}>${esc(m)}</option>`).join('');
  renderDecks();
}

function renderDecks() {
  const kw = $('deck-search').value.trim().toLowerCase();
  const src = $('deck-source').value;
  const onlyOk = $('deck-only-ok').checked;
  const rows = allDecks.filter(d => {
    if (src !== 'ALL' && d.source !== src) return false;
    if (onlyOk && !d.ok_all) return false;
    if (kw && !(String(d.name).toLowerCase().includes(kw) || String(d.path).toLowerCase().includes(kw))) return false;
    return true;
  });
  if (!rows.length) {
    $('deck-tbody').innerHTML = '<tr><td colspan="5" class="muted">没有匹配的卡组</td></tr>';
    return;
  }
  $('deck-tbody').innerHTML = rows.map(d => {
    const idx = allDecks.indexOf(d);
    const bCls = d.ok_all ? 'ok' : 'warn';
    return `<tr>
      <td><span class="badge info">${esc(d.source)}</span></td>
      <td>${esc(d.name)}</td>
      <td>${d.main}/${d.extra}/${d.side}</td>
      <td><span class="badge ${bCls}">${esc(d.badge)}</span></td>
      <td class="row">
        <button class="small" onclick="showDeckDetail(${idx})">详情</button>
        <button class="small primary" onclick="pickDeck(${idx})">选中/热切</button>
      </td>
    </tr>`;
  }).join('');
}

window.showDeckDetail = function(idx) {
  const d = allDecks[idx];
  if (!d) return;
  $('modal-title').textContent = `[${d.source}] ${d.name} - 禁卡表体检`;
  const checks = d.checks || [];
  let html = `<p class="muted">路径: ${esc(d.path)} · 主${d.main} / 额${d.extra} / 副${d.side}</p>`;
  checks.forEach(c => {
    const cls = c.ok ? 'ok' : 'err';
    html += `<div style="border-top:1px solid var(--border);padding:8px 0">
      <span class="badge ${cls}">${c.ok ? '0 违规' : c.violations.length + ' 项违规'}</span> <strong>${esc(c.lflist_name)}</strong>`;
    if (c.violations && c.violations.length) {
      html += '<ul style="margin:6px 0 0 18px;font-size:12px">';
      c.violations.forEach(v => {
        html += `<li>${esc(v.name || v.code)}: 当前 ${v.count} 张（允许 ${v.limit} 张）</li>`;
      });
      html += '</ul>';
    }
    html += '</div>';
  });
  $('modal-body').innerHTML = html;
  $('deck-modal').classList.add('open');
};

window.pickDeck = async function(idx) {
  const d = allDecks[idx];
  if (!d) return;
  const st = appState && appState.bridge_status;
  if (appState && appState.bridge_alive && st && !st.duel_started) {
    const { data } = await api('/api/bridge/command', 'POST', { cmd: 'swap_deck', deck: d.path });
    if (data.ok) toast(`大厅热切卡组: ${d.name}`);
    else toast(data.error || '热切失败', true);
  } else {
    const { data } = await api('/api/config', 'POST', { deck: d.path });
    if (data.ok) toast(`已设为默认卡组: ${d.name}`);
    else toast(data.error || '保存失败', true);
  }
  pollState();
};

$('btn-close-modal').onclick = () => $('deck-modal').classList.remove('open');
$('deck-modal').onclick = e => { if (e.target.id === 'deck-modal') $('deck-modal').classList.remove('open'); };
['deck-search', 'deck-source', 'deck-only-ok'].forEach(id => {
  $(id).addEventListener('input', renderDecks);
  $(id).addEventListener('change', renderDecks);
});

async function loadReplays() {
  const { data } = await api('/api/replays');
  if (!data || !data.ok) return;
  allReplays = data.replays || [];
  const box = $('replay-list');
  if (!allReplays.length) {
    box.innerHTML = '<div class="muted">未找到录像或实战复盘文件。</div>';
    return;
  }
  box.innerHTML = allReplays.map((r, i) => {
    const tag = r.is_yrp3d ? '<span class="badge warn">.yrp3d</span>' : (r.advice_jsonl ? '<span class="badge ok">复盘</span>' : '<span class="badge info">.yrp</span>');
    return `<div class="list-item ${i===selectedReplayIdx?'sel':''}" onclick="openReplay(${i})">
      <div class="row"><span class="badge info">${esc(r.source)}</span> ${tag} <strong>${esc(r.label)}</strong></div>
      <div class="muted" style="font-size:11px;margin-top:4px">${esc(r.mtime_str)} ${r.turns ? `· T${r.turns}` : ''}</div>
    </div>`;
  }).join('');
}

window.openReplay = async function(idx, deep = false) {
  selectedReplayIdx = idx;
  const r = allReplays[idx];
  if (!r) return;
  loadReplays();
  const detail = $('replay-detail');
  detail.innerHTML = deep ? '<div class="muted">正在调用 C++ 内核深度分析（可能需要数秒）...</div>' : '<div class="muted">加载中...</div>';
  const payload = {
    advice_jsonl: r.advice_jsonl || '',
    summary_json: r.summary_json || '',
    replay_yrp: r.replay_yrp || '',
    deep_analyze: deep,
  };
  const { data } = await api('/api/replays/review', 'POST', payload);
  if (!data.ok) {
    detail.innerHTML = `<span class="badge warn">${data.is_yrp3d ? '格式提示' : '错误'}</span> <p>${esc(data.error || '解析失败')}</p>`;
    return;
  }
  if (data.kind === 'advice') {
    const rev = data.review || {};
    const tps = rev.turning_points || [];
    let html = `<div class="row" style="margin-bottom:8px">
      <span class="badge info">总步数 ${rev.total_decisions || 0}</span>
      <span class="badge info">回合 ${rev.turns || '-'}</span>
      <span class="badge info">${esc(rev.outcome_label || '')}</span>
      <span class="badge ok">均耗时 ${Number(rev.avg_ms||0).toFixed(1)}ms</span>
      <span class="badge warn">最大耗时 ${Number(rev.max_ms||0).toFixed(1)}ms</span>
    </div>`;
    if (r.replay_yrp && !r.is_yrp3d) {
      html += `<button class="small primary" style="margin-bottom:10px" onclick="openReplay(${idx}, true)">深度分析（C++ 内核）</button>`;
    }
    html += '<h4>Top-3 胜率转折 / 伏笔点</h4>';
    if (!tps.length) {
      html += '<div class="muted">无明显胜率剧烈波动。</div>';
    } else {
      html += tps.map(tp => `<div class="list-item" style="cursor:default">
        <strong>T${esc(tp.turn)} ${esc(tp.phase_name || '')} · ΔWin ${(Number(tp.delta||0)*100).toFixed(1)}%</strong>
        <span class="muted">(${(Number(tp.prev_win_prob||0)*100).toFixed(1)}% → ${(Number(tp.win_prob||0)*100).toFixed(1)}%)</span>
        <div style="font-size:12px;margin-top:4px">${esc(tp.action || '')}</div>
        ${Array.isArray(tp.alternatives) && tp.alternatives.length ? `<div class="muted" style="font-size:11px;margin-top:2px">备选: ${esc(tp.alternatives.join(' / '))}</div>` : ''}
      </div>`).join('');
    }
    detail.innerHTML = html;
  } else if (data.kind === 'yrp_info') {
    detail.innerHTML = `<p>${esc(data.message)}</p><p class="muted">文件: ${esc(data.name)} (${data.size} bytes)</p>
      <button class="primary" onclick="openReplay(${idx}, true)">深度分析（C++ 内核）</button>`;
  } else if (data.kind === 'yrp_deep') {
    const an = data.analysis || {};
    const blunders = an.blunders || an.turning_points || [];
    detail.innerHTML = `<div class="row" style="margin-bottom:8px">
      <span class="badge ok">深度分析完成</span>
      <span class="badge info">步数 ${an.total_steps ?? '-'}</span>
      <span class="badge info">回合 ${an.turns ?? '-'}</span>
      <span class="badge warn">失误/转折 ${blunders.length}</span>
    </div><pre class="code">${esc(JSON.stringify(an, null, 2).slice(0, 6000))}</pre>`;
  }
};

async function loadMcp() {
  const { data } = await api('/api/mcp-config');
  if (!data || !data.ok) return;
  $('mcp-json').textContent = data.snippet_json || '';
  $('mcp-targets').innerHTML = (data.targets || []).map(t =>
    `<div class="row" style="margin-bottom:6px">
      <span class="badge ${t.configured ? 'ok' : (t.exists ? 'warn' : 'err')}">${t.configured ? '已挂载' : (t.exists ? '未挂载' : '不存在')}</span>
      <strong>${esc(t.label)}</strong>
      <span class="muted" style="font-size:12px">${esc(t.path)}</span>
    </div>`
  ).join('');
}

$('btn-refresh-replays').onclick = loadReplays;
$('btn-copy-mcp').onclick = async () => {
  try {
    await navigator.clipboard.writeText($('mcp-json').textContent);
    toast('已复制 MCP JSON 配置');
  } catch { toast('复制失败，请手动选中复制', true); }
};

$('btn-connect').onclick = async () => {
  const { data } = await api('/api/bridge/connect', 'POST', {});
  toast(data.ok ? (data.message || '已连接') : (data.error || '连接失败'), !data.ok);
  pollState();
};
$('btn-disconnect').onclick = async () => {
  const { data } = await api('/api/bridge/disconnect', 'POST', {});
  toast(data.ok ? '已断开（自动守候已暂停）' : (data.error || '失败'), !data.ok);
  pollState();
};
$('chk-autowatch').onchange = async e => {
  const { data } = await api('/api/bridge/auto-watch', 'POST', { enabled: e.target.checked });
  toast(data.ok ? (data.auto_watch ? '已开启自动守候进房' : '已关闭自动守候') : '设置失败', !data.ok);
  pollState();
};
$('btn-reload-exp').onclick = async () => {
  const btn = $('btn-reload-exp');
  btn.disabled = true;
  const { data } = await api('/api/expansions/reload', 'POST', {});
  btn.disabled = false;
  if (data.ok) {
    const e = data.expansions || {};
    toast(`扩展卡库已刷新: ${e.expansion_cards_count || 0} 张 DIY 卡 (${data.elapsed_ms}ms)`);
    loadAssets();
    pollState();
  } else {
    toast(data.error || '刷新失败', true);
  }
};

async function sendLobbyCmd(payload) {
  const { data } = await api('/api/bridge/command', 'POST', payload);
  toast(data.ok ? `指令已发送: ${payload.cmd}` : (data.error || '指令失败'), !data.ok);
  pollState();
}
$('btn-cmd-swap').onclick = () => sendLobbyCmd({ cmd: 'swap_deck', deck: (appState && appState.config && appState.config.deck) || '' });
$('btn-cmd-obs').onclick = () => sendLobbyCmd({ cmd: 'switch_seat', target: 'observer' });
$('btn-cmd-duelist').onclick = () => sendLobbyCmd({ cmd: 'switch_seat', target: 'duelist' });
$('btn-cmd-toggle').onclick = () => sendLobbyCmd({ cmd: 'switch_seat', target: 'toggle_seat' });
$('btn-cmd-start').onclick = () => sendLobbyCmd({ cmd: 'start_duel' });

$('top-persona').onchange = async e => {
  const val = e.target.value;
  const { data } = await api('/api/config', 'POST', { persona: val });
  if (data.ok) {
    if ($('cfg-persona')) $('cfg-persona').value = data.persona || val;
    toast(`已切换难度: ${data.persona_label || val}`);
    pollState();
  } else {
    toast(data.error || '切换失败', true);
  }
};

$('btn-save-cfg').onclick = async () => {
  const body = {
    host: $('cfg-host').value.trim(),
    port: Number($('cfg-port').value),
    name: $('cfg-name').value.trim(),
    mode: $('cfg-mode').value,
    persona: $('cfg-persona').value,
    model: $('cfg-model').value,
    turn_order: $('cfg-turn').value,
    hand_choice: $('cfg-hand').value,
    room_pass: $('cfg-pass').value,
  };
  const { data } = await api('/api/config', 'POST', body);
  if (data.ok) {
    $('cfg-save-hint').textContent = '已保存 ' + new Date().toLocaleTimeString();
    toast('配置已保存');
    pollState();
  } else {
    toast(data.error || '保存失败', true);
  }
};

pollState();
loadAssets();
loadMcp();
setInterval(pollState, 1000);
</script>
</body>
</html>
"""


def make_handler(state: WebUIState):
    class YgoWebHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html: str) -> None:
            raw = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
            try:
                length = int(self.headers.get("Content-Length", "0") or "0")
            except ValueError:
                return None, "Invalid Content-Length"
            if length < 0 or length > MAX_JSON_BODY_BYTES:
                return None, "Request body too large"
            if length == 0:
                return {}, None
            raw = self.rfile.read(length)
            try:
                obj = json.loads(raw.decode("utf-8"))
            except Exception:
                return None, "Invalid JSON payload"
            if not isinstance(obj, dict):
                return None, "JSON body must be an object"
            return obj, None

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send_html(INDEX_HTML)
            elif path == "/api/state":
                self._send_json(200, state.get_state_snapshot())
            elif path == "/api/assets":
                self._send_json(200, state.get_assets_snapshot())
            elif path == "/api/replays":
                self._send_json(200, state.get_replays_snapshot())
            elif path == "/api/mcp-config":
                self._send_json(200, state.get_mcp_config_snapshot())
            else:
                self._send_json(404, {"ok": False, "error": "Not found"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            body, err = self._read_json_body()
            if err is not None or body is None:
                self._send_json(400, {"ok": False, "error": err or "Bad request"})
                return
            if path == "/api/config":
                res = state.update_config(body)
                self._send_json(200 if res.get("ok") else 400, res)
            elif path == "/api/expansions/reload":
                res = state.reload_expansions(force=True)
                self._send_json(200 if res.get("ok") else 500, res)
            elif path == "/api/bridge/connect":
                res = state.connect_bridge(trigger="manual")
                self._send_json(200 if res.get("ok") else 500, res)
            elif path == "/api/bridge/disconnect":
                res = state.disconnect_bridge(pause_auto_watch=True)
                self._send_json(200, res)
            elif path == "/api/bridge/auto-watch":
                res = state.set_auto_watch(bool(body.get("enabled", False)))
                self._send_json(200, res)
            elif path == "/api/bridge/command":
                code, res = state.send_bridge_command(body)
                self._send_json(code, res)
            elif path == "/api/replays/review":
                code, res = state.review_replay(body)
                self._send_json(code, res)
            else:
                self._send_json(404, {"ok": False, "error": "Not found"})

    return YgoWebHandler


def _http_req(url: str, method: str = "GET", body: Optional[Dict[str, Any]] = None) -> Tuple[int, str]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return int(resp.status), resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return int(e.code), e.read().decode("utf-8", errors="ignore")


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="ygo_webui_selftest_") as td:
        tmp_dir = Path(td)
        # Create mock .advice.jsonl with sharp win_prob swing + dummy .yrp3d
        advice_path = tmp_dir / "mock_match.advice.jsonl"
        rows = [
            {"turn": 1, "phase": 4, "decision_type": "SELECT_IDLECMD", "advice": {"root_win_prob": 0.50, "telemetry": {"search_ms": 2.0}, "candidates": [{"category": "activate", "card_name": "圣炎王 迦楼罗不死鸟", "prior": 0.8, "q_value": 0.50}]}},
            {"turn": 2, "phase": 4, "decision_type": "SELECT_CHAIN", "advice": {"root_win_prob": 0.82, "telemetry": {"search_ms": 3.5}, "candidates": [{"category": "activate", "card_name": "灰流丽", "prior": 0.9, "q_value": 0.82}]}},
            {"turn": 3, "phase": 4, "decision_type": "SELECT_IDLECMD", "advice": {"root_win_prob": 0.31, "telemetry": {"search_ms": 4.2}, "candidates": [{"category": "sp_summon", "card_name": "炎王妃 乌鲁卡尼克斯", "prior": 0.7, "q_value": 0.31}]}},
            {"turn": 4, "phase": 8, "decision_type": "SELECT_BATTLECMD", "advice": {"root_win_prob": 0.65, "telemetry": {"search_ms": 1.8}, "candidates": [{"category": "attack", "card_name": "炎王神 天照大神", "prior": 0.95, "q_value": 0.65}]}},
        ]
        advice_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        yrp3d_path = tmp_dir / "mock_3d.yrp3d"
        yrp3d_path.write_bytes(b"MOCK3D")

        empty_exp = tmp_dir / "empty_exp"
        empty_exp.mkdir()
        exp_cache = tmp_dir / "exp_cache"
        # Legacy config file without persona key -> must fall back to "normal"
        legacy_cfg = tmp_dir / "tui_last_config.json"
        legacy_cfg.write_text(json.dumps({"host": "127.0.0.1", "port": 7911, "mode": "auto"}), encoding="utf-8")

        state = WebUIState(
            extra_replay_whitelist=[tmp_dir],
            expansion_dirs=[empty_exp],
            expansion_cache_dir=exp_cache,
            config_path=legacy_cfg,
        )
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = int(srv.server_address[1])
        base = f"http://127.0.0.1:{port}"
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            # 1) GET /
            c, html = _http_req(f"{base}/")
            assert c == 200 and "ygo-duel-ai 控制台" in html, c

            # 2) GET /api/state (including persona & Chinese label + legacy fallback)
            c, raw = _http_req(f"{base}/api/state")
            assert c == 200
            st = json.loads(raw)
            assert st["ok"] is True and "config" in st and "expansions" in st
            assert st["persona"] == "normal" and st["persona_label"] == ygo_tui.PERSONA_LABELS["normal"], st
            assert len(st.get("persona_options", [])) == 5, st

            # 2b) POST /api/config persona switching & invalid persona rejection
            c, raw = _http_req(f"{base}/api/config", method="POST", body={"persona": "serious"})
            assert c == 200, (c, raw)
            upd = json.loads(raw)
            assert upd["ok"] is True and upd["persona"] == "serious" and upd["persona_label"] == ygo_tui.PERSONA_LABELS["serious"]
            c, raw = _http_req(f"{base}/api/state")
            assert c == 200 and json.loads(raw)["persona"] == "serious"
            c, raw = _http_req(f"{base}/api/config", method="POST", body={"persona": "invalid_tier"})
            assert c == 400, (c, raw)

            # 3) GET /api/assets
            c, raw = _http_req(f"{base}/api/assets")
            assert c == 200
            assets = json.loads(raw)
            assert assets["ok"] is True and len(assets["models"]) >= 1
            decks = assets["decks"]
            fk_ht = next((d for d in decks if Path(d["path"]).name == "fire_king_modern_ht.ydk"), None)
            fk_p0 = next((d for d in decks if Path(d["path"]).name == "fire_king_p0.ydk"), None)
            assert fk_ht is not None and fk_ht["ok_all"] is False, fk_ht
            assert fk_p0 is not None and fk_p0["ok_all"] is True, fk_p0

            # 4) GET /api/replays
            c, raw = _http_req(f"{base}/api/replays")
            assert c == 200 and json.loads(raw)["ok"] is True

            # 5) GET /api/mcp-config
            c, raw = _http_req(f"{base}/api/mcp-config")
            assert c == 200
            mcp = json.loads(raw)
            assert mcp["ok"] is True and "ygo-duel-ai" in mcp["snippet_json"]

            # 6) POST /api/expansions/reload
            c, raw = _http_req(f"{base}/api/expansions/reload", method="POST", body={})
            assert c == 200 and json.loads(raw)["ok"] is True

            # 7) POST /api/replays/review (valid mock .advice.jsonl)
            c, raw = _http_req(f"{base}/api/replays/review", method="POST", body={"advice_jsonl": str(advice_path)})
            assert c == 200, (c, raw)
            rev = json.loads(raw)
            assert rev["ok"] is True and len(rev["review"]["turning_points"]) >= 1, rev

            # 8) POST /api/replays/review (.yrp3d friendly hint, not 500)
            c, raw = _http_req(f"{base}/api/replays/review", method="POST", body={"replay_yrp": str(yrp3d_path)})
            assert c == 200 and json.loads(raw).get("is_yrp3d") is True, (c, raw)

            # 9) Security: path traversal rejected with HTTP 400
            c, raw = _http_req(f"{base}/api/replays/review", method="POST", body={"advice_jsonl": r"..\..\Windows\System32\cmd.exe"})
            assert c == 400, (c, raw)
            c, raw = _http_req(f"{base}/api/bridge/command", method="POST", body={"cmd": "swap_deck", "deck": r"..\..\secret.ydk"})
            assert c == 400, (c, raw)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)
            state.shutdown()

    print(json.dumps({
        "self_test": "PASS",
        "port_binding": "127.0.0.1:ephemeral",
        "persona_state_and_switch": "PASS",
        "assets_lflist_check": "PASS",
        "mcp_config_check": "PASS",
        "expansions_reload": "PASS",
        "replay_review_and_yrp3d": "PASS",
        "whitelist_security_400": "PASS",
    }, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="ygo-duel-ai local zero-dependency WebUI console.")
    parser.add_argument("--port", type=int, default=DEFAULT_WEBUI_PORT)
    parser.add_argument("--no-open", action="store_true", help="Do not open browser automatically")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    state = WebUIState()
    state.start_background()
    server = ThreadingHTTPServer(("127.0.0.1", int(args.port)), make_handler(state))
    url = f"http://127.0.0.1:{int(server.server_address[1])}/"
    print(f"[ygo-webui] Running at {url} (Ctrl+C to stop)", flush=True)
    if not args.no_open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[ygo-webui] Stopping...", flush=True)
    finally:
        server.shutdown()
        server.server_close()
        state.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
