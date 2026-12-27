#!/usr/bin/env python3
"""Zero-dependency local WebUI console for ygo-duel-ai.

Strictly binds to 127.0.0.1 (default port 18765).
Reuses core helpers/classes directly from scripts/ygo_tui.py and scripts/expansion_sync.py.
Uses only Python standard library.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime
import hashlib
import hmac
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = REPO_ROOT / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import diy_sandbox  # noqa: E402
import expansion_sync  # noqa: E402
import ygo_tui  # noqa: E402

HUMAN_REPLAY_DIR = REPO_ROOT / "data" / "replays" / "human"
LOBBY_ROOMS_JSON = REPO_ROOT / "data" / "replays" / "lobby_rooms.json"
DEFAULT_WEBUI_PORT = 18765
DEFAULT_TRAIN_DIR = "data/selfplay/m19_text_v2"
DEFAULT_M19_HARNESS = REPO_ROOT / "build_m19" / ("headless_harness.exe" if os.name == "nt" else "headless_harness")
DEFAULT_LEGACY_HARNESS = REPO_ROOT / "build" / ("headless_harness.exe" if os.name == "nt" else "headless_harness")
DEFAULT_M19_MODEL = "data/selfplay/m19_text_v2/models/lobby_m19.onnx"
DEFAULT_FALLBACK_MODEL = "data/selfplay/m13_arch/models/champion.onnx"
AUTO_WATCH_COOLDOWN_S = 5.0
AUTO_FOLLOW_SWITCH_COOLDOWN_S = 3.0
AUTO_FOLLOW_ROOM_SPAWN_COOLDOWN_S = 5.0
DEFAULT_MAX_AUTO_AI_ROOMS = 4


def _resolve_default_harness() -> Path:
    if _safe_is_file(DEFAULT_M19_HARNESS):
        return DEFAULT_M19_HARNESS
    return DEFAULT_LEGACY_HARNESS


def _resolve_default_model() -> str:
    if _safe_is_file(REPO_ROOT / DEFAULT_M19_MODEL):
        return DEFAULT_M19_MODEL
    if _safe_is_file(REPO_ROOT / DEFAULT_FALLBACK_MODEL):
        return DEFAULT_FALLBACK_MODEL
    return ygo_tui.DEFAULT_MODEL


def _pick_auto_follow_rooms(
    snapshot: Optional[Dict[str, Any]],
    exclude_rooms: Optional[Sequence[str]] = None,
    active_counts: Optional[Dict[str, int]] = None,
    max_count: int = DEFAULT_MAX_AUTO_AI_ROOMS,
    now_ts: Optional[float] = None,
    max_age_s: float = 60.0,
) -> List[str]:
    """Return waiting room slots needing AI opponents (fills all empty seats in S#/M#/T#)."""
    if not isinstance(snapshot, dict) or not snapshot.get("ok"):
        return []
    updated_at = float(snapshot.get("updated_at", 0.0) or 0.0)
    cur_ts = float(now_ts if now_ts is not None else time.time())
    if updated_at <= 0.0 or (cur_ts - updated_at) > max_age_s:
        return []
    rooms = snapshot.get("rooms")
    if not isinstance(rooms, list):
        return []
    excluded = {str(x) for x in (exclude_rooms or ())}
    local_counts = active_counts or {}
    cands: List[Tuple[int, int, str, int]] = []
    for r in rooms:
        if not isinstance(r, dict):
            continue
        rk = str(r.get("room_key", "") or "").strip()
        if not rk or rk in excluded:
            continue
        hc = int(r.get("human_count", 0) or 0)
        ac = int(r.get("ai_count", 0) or 0)
        ms = max(2, int(r.get("max_seats", 2) or 2))
        in_duel = bool(r.get("in_duel", False))
        eff_ac = max(ac, int(local_counts.get(rk, 0) or 0))
        need = max(0, ms - hc - eff_ac)
        if hc > 0 and (not in_duel) and need > 0:
            cands.append((-hc, -need, rk, need))
    cands.sort()
    limit = max(0, int(max_count))
    picked: List[str] = []
    for _, _, rk, need in cands:
        for _ in range(need):
            if len(picked) >= limit:
                return picked
            picked.append(rk)
    return picked


def _pick_auto_follow_room(
    snapshot: Optional[Dict[str, Any]],
    now_ts: Optional[float] = None,
    max_age_s: float = 60.0,
) -> Optional[str]:
    """Choose the best waiting human room that needs an AI opponent (or None)."""
    picked = _pick_auto_follow_rooms(snapshot, max_count=1, now_ts=now_ts, max_age_s=max_age_s)
    return picked[0] if picked else None
MAX_JSON_BODY_BYTES = 2 * 1024 * 1024
AUTH_COOKIE_NAME = "ygo_webui_auth"
LOGIN_MAX_FAILURES = 5
LOGIN_LOCKOUT_S = 30.0


def _sanitize_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of config without exposing plaintext remote_access_token."""
    out = dict(cfg)
    raw_tok = str(out.pop("remote_access_token", "") or "")
    out["auth_enabled"] = bool(raw_tok)
    return out


def _parse_host_port(raw_addr: str) -> Tuple[Optional[str], Optional[int], str]:
    s = str(raw_addr or "").strip()
    if not s:
        return None, None, "地址不能为空"
    if "://" in s:
        s = s.split("://", 1)[1]
    s = s.split("/", 1)[0].strip()
    if not s:
        return None, None, "地址格式无效"
    if s.startswith("["):
        # IPv6 literal [addr]:port
        end = s.find("]")
        if end < 0 or end + 1 >= len(s) or s[end + 1] != ":":
            return None, None, "IPv6 地址需为 [addr]:port 格式"
        host = s[1:end].strip()
        port_s = s[end + 2:].strip()
    elif ":" in s:
        host, port_s = s.rsplit(":", 1)
        host = host.strip()
        port_s = port_s.strip()
    else:
        return None, None, "请填写 host:port 格式（例如 cn-hk.natfrp.cloud:34567）"
    if not host:
        return None, None, "主机名不能为空"
    try:
        port_i = int(port_s)
    except ValueError:
        return None, None, f"端口无效: {port_s}"
    if not (1 <= port_i <= 65535):
        return None, None, "端口必须在 1-65535 之间"
    return host, port_i, ""


def _detect_sakura_running() -> Tuple[bool, List[str]]:
    """Read-only check whether SakuraLauncher / SakuraFrpService / frpc is running."""
    names = ["SakuraLauncher.exe", "SakuraFrpService.exe", "frpc.exe"]
    found: List[str] = []
    if os.name == "nt":
        for img in names:
            try:
                proc = subprocess.run(
                    ["tasklist", "/FI", f"IMAGENAME eq {img}", "/NH"],
                    capture_output=True,
                    timeout=2.0,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                out_bytes = proc.stdout or b""
                if proc.returncode == 0 and img.lower().encode("ascii") in out_bytes.lower():
                    found.append(img)
            except Exception:
                continue
    return bool(found), found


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


def _is_matching_lobby_harness_proc(name: str, cmdline: str, port: int) -> bool:
    """Strictly match headless_harness(.exe) started with --tcp-lobby-port <port>.

    Never matches MDPro3.exe, python.exe, powershell.exe, cmd.exe, or training workers.
    """
    raw_name = str(name or "").strip().replace("\\", "/")
    base_name = raw_name.rsplit("/", 1)[-1].lower()
    if base_name not in ("headless_harness.exe", "headless_harness"):
        return False
    cmd = str(cmdline or "")
    if not cmd:
        return False
    port_i = int(port)
    pattern = rf"(?:^|\s)--tcp-lobby-port(?:=|\s+)(?:\"|')?{port_i}(?:\"|')?(?=\s|$)"
    return re.search(pattern, cmd) is not None


def _find_external_lobby_harness_pids(port: int) -> List[Dict[str, Any]]:
    """Find running headless_harness(.exe) processes serving --tcp-lobby-port <port>."""
    port_i = int(port)
    matches: List[Dict[str, Any]] = []
    if os.name == "nt":
        ps_cmd = (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
            "Get-CimInstance Win32_Process -Filter \"Name = 'headless_harness.exe'\" "
            "| Select-Object ProcessId, Name, CommandLine | ConvertTo-Json -Compress"
        )
        try:
            r = subprocess.run(
                ["powershell.exe", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8.0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if r.returncode != 0 or not (r.stdout or "").strip():
                return []
            data = json.loads(r.stdout.strip())
            rows = data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])
            for row in rows:
                if not isinstance(row, dict):
                    continue
                pid_raw = row.get("ProcessId")
                name = str(row.get("Name", "") or "")
                cmdline = str(row.get("CommandLine", "") or "")
                if pid_raw is None:
                    continue
                pid = int(pid_raw)
                if pid > 0 and _is_matching_lobby_harness_proc(name, cmdline, port_i):
                    matches.append({"pid": pid, "name": name, "cmdline": cmdline})
        except Exception:
            return []
        return matches

    # POSIX fallback
    try:
        r = subprocess.run(
            ["ps", "-eo", "pid=,comm=,args="],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
        )
        if r.returncode != 0:
            return []
        for line in (r.stdout or "").splitlines():
            parts = line.strip().split(None, 2)
            if len(parts) < 3:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            name, cmdline = parts[1], parts[2]
            if pid > 0 and _is_matching_lobby_harness_proc(name, cmdline, port_i):
                matches.append({"pid": pid, "name": name, "cmdline": cmdline})
    except Exception:
        return []
    return matches


def _terminate_lobby_harness_pid(pid: int, timeout_s: float = 3.0) -> bool:
    """Terminate a single verified headless_harness PID without touching process trees."""
    pid_i = int(pid)
    if pid_i <= 0:
        return False
    if os.name == "nt":
        try:
            r = subprocess.run(
                ["taskkill", "/PID", str(pid_i), "/F"],
                capture_output=True,
                text=True,
                timeout=max(1.0, float(timeout_s)),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return r.returncode == 0
        except Exception:
            return False
    try:
        os.kill(pid_i, 15)
        return True
    except OSError:
        return False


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
        initial_token: str = "",
        auto_start_headless_room: bool = True,
        auto_restart_lobby_on_reload: Optional[bool] = None,
        train_work_dir: str = "",
        diy_root: Optional[Path] = None,
        diy_harness_path: Optional[Path] = None,
        diy_official_cdb: Optional[Path] = None,
        diy_ir_path: Optional[Path] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._extra_replay_whitelist = list(extra_replay_whitelist or [])
        self._extra_deck_whitelist = list(extra_deck_whitelist or [])
        self._expansion_dirs = list(expansion_dirs) if expansion_dirs is not None else None
        self._expansion_cache_dir = Path(expansion_cache_dir)
        self._config_path = Path(config_path)
        self._auto_start_headless_room = bool(auto_start_headless_room)
        self._auto_restart_lobby_on_reload = (
            bool(auto_start_headless_room)
            if auto_restart_lobby_on_reload is None
            else bool(auto_restart_lobby_on_reload)
        )
        self._diy_root: Path = Path(diy_root) if diy_root is not None else diy_sandbox.DEFAULT_DIY_ROOT
        self._diy_harness_path: Path = Path(diy_harness_path) if diy_harness_path is not None else diy_sandbox.DEFAULT_HARNESS
        self._diy_official_cdb: Path = Path(diy_official_cdb) if diy_official_cdb is not None else diy_sandbox.DEFAULT_OFFICIAL_CDB
        self._diy_ir_path: Path = Path(diy_ir_path) if diy_ir_path is not None else diy_sandbox.DEFAULT_OFFICIAL_IR
        self.active_diy_packs: List[str] = []
        self.diy_overlay_cards_count: int = 0
        self.last_diy_reload_at: str = ""
        self._room_proc: Optional[subprocess.Popen[bytes]] = None
        self._room_mode_active: str = "single"
        self._room_port_active: int = 7911

        self.cfg: Dict[str, Any] = ygo_tui.load_config(self._config_path)
        # Preserve WebUI-only keys that ygo_tui.load_config filters out
        if _safe_is_file(self._config_path):
            try:
                _raw_cfg = json.loads(self._config_path.read_text(encoding="utf-8"))
                if isinstance(_raw_cfg, dict):
                    for _k in (
                        "remote_game_addr",
                        "remote_webui_addr",
                        "remote_access_token",
                        "headless_room_enabled",
                        "headless_room_mode",
                        "auto_follow_room",
                        "max_auto_ai_rooms",
                        "train_work_dir",
                    ):
                        if _k in _raw_cfg:
                            self.cfg[_k] = _raw_cfg[_k]
            except Exception:
                pass
        raw_train_dir = str(
            train_work_dir
            or os.environ.get("YGO_TRAIN_WORK_DIR", "")
            or self.cfg.get("train_work_dir", "")
            or DEFAULT_TRAIN_DIR
        ).strip()
        p_train = Path(raw_train_dir)
        self._train_work_dir: Path = p_train if p_train.is_absolute() else (REPO_ROOT / p_train)
        self._train_work_dir_rel: str = raw_train_dir.replace("\\", "/")
        self.cfg.setdefault("remote_game_addr", "")
        self.cfg.setdefault("remote_webui_addr", "")
        self.cfg.setdefault("remote_access_token", "")
        self.cfg.setdefault("headless_room_enabled", True)
        self.cfg.setdefault("headless_room_mode", "single")
        self.cfg.setdefault("auto_follow_room", True)
        self.cfg.setdefault("max_auto_ai_rooms", DEFAULT_MAX_AUTO_AI_ROOMS)
        if initial_token:
            self.cfg["remote_access_token"] = str(initial_token).strip()
        # Process-local cookie HMAC key + brute-force backoff state
        self._cookie_secret: bytes = secrets.token_bytes(32)
        self._login_failures: Dict[str, Tuple[int, float]] = {}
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
        self._current_bridge_room: str = ""
        self._last_follow_switch_at: float = 0.0
        # Multi-room concurrent AI pool: slot_key (e.g. "T#@1") -> BridgeSession
        self.auto_room_sessions: Dict[str, ygo_tui.BridgeSession] = {}
        self._auto_room_slot_meta: Dict[str, Dict[str, Any]] = {}
        self._auto_room_spawned_at: Dict[str, float] = {}
        self._auto_room_cooldown_until: Dict[str, float] = {}
        self._auto_slot_seq: int = 0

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

    def _resolve_extra_script_dir(self, exp_state: Dict[str, Any]) -> Optional[Path]:
        raw = str(exp_state.get("extra_script_dir", "") or "").strip()
        if raw:
            p = Path(raw)
            if not p.is_absolute():
                p = REPO_ROOT / p
            if _safe_is_dir(p):
                return p
        return None

    def _log_locked(self, msg: str) -> None:
        self.event_logs.append(f"[{_now_hms()}] {msg}")

    def log(self, msg: str) -> None:
        with self._lock:
            self._log_locked(msg)

    def start_background(self) -> None:
        # Auto-launch built-in headless C++ lobby room (zero manual MDPro3 host needed)
        if self._auto_start_headless_room and bool(self.cfg.get("headless_room_enabled", True)):
            self.start_headless_room()
        # PortMonitor starts its polling thread inside __init__
        self._watch_thread = threading.Thread(target=self._auto_watch_loop, daemon=True)
        self._watch_thread.start()

    def shutdown(self) -> None:
        self._stop_event.set()
        self.monitor.stop()
        with self._lock:
            sess = self.session
            self.session = None
            pool_sessions = list(self.auto_room_sessions.values())
            self.auto_room_sessions.clear()
            self._auto_room_slot_meta.clear()
        for ps in pool_sessions:
            try:
                ps.stop()
                ps.cleanup_temp()
            except Exception:
                pass
        if sess is not None:
            sess.stop()
            sess.cleanup_temp()
        self.stop_headless_room(quiet=True)
        if self._watch_thread is not None:
            self._watch_thread.join(timeout=1.5)

    def _is_port_open_local(self, port: int) -> bool:
        try:
            with socket.create_connection(("127.0.0.1", int(port)), timeout=0.35):
                return True
        except OSError:
            return False

    def _wait_for_port_free(self, port: int, timeout_s: float = 3.0) -> bool:
        deadline = time.monotonic() + max(0.2, float(timeout_s))
        while time.monotonic() < deadline:
            if not self._is_port_open_local(port):
                return True
            time.sleep(0.1)
        return not self._is_port_open_local(port)

    def start_headless_room(self, mode: Optional[str] = None) -> Dict[str, Any]:
        harness = _resolve_default_harness()
        if not _safe_is_file(harness):
            msg = f"未找到无头房间可执行文件: {harness}"
            self.log(msg)
            return {"ok": False, "error": msg}

        with self._lock:
            if mode is not None:
                m = str(mode).strip().lower()
                if m not in ("single", "match", "tag"):
                    return {"ok": False, "error": f"无效房间模式: {m}"}
                self.cfg["headless_room_mode"] = m
                ygo_tui.save_config(self.cfg, self._config_path)
            room_mode = str(self.cfg.get("headless_room_mode", "single") or "single")
            if room_mode not in ("single", "match", "tag"):
                room_mode = "single"
            room_port = int(self.cfg.get("port", 7911))
            active_cdb = self._resolve_active_cdb_path(self.expansion_state)
            extra_script_path = self._resolve_extra_script_dir(self.expansion_state)
            cdb_arg = _to_repo_rel_or_str(active_cdb)
            extra_script_arg = _to_repo_rel_or_str(extra_script_path) if extra_script_path is not None else ""
            proc = self._room_proc
            if proc is not None and proc.poll() is None:
                return {
                    "ok": True,
                    "running": True,
                    "pid": proc.pid,
                    "mode": self._room_mode_active,
                    "port": self._room_port_active,
                    "cdb": cdb_arg,
                    "extra_script_dir": extra_script_arg,
                    "message": "内置无头房间已在运行中",
                }

        # Do not collide with an external MDPro3 host already listening on room_port
        if self._is_port_open_local(room_port):
            msg = f"端口 :{room_port} 已被外部程序（如 MDPro3）占用，跳过内置无头房启动"
            self.log(msg)
            return {
                "ok": True,
                "running": False,
                "external_occupied": True,
                "port": room_port,
                "cdb": cdb_arg,
                "extra_script_dir": extra_script_arg,
                "message": msg,
            }

        cmd: List[str] = [
            str(harness),
            "--tcp-lobby-port", str(room_port),
            "--tcp-host-bind", "127.0.0.1",
            "--lobby-mode", room_mode,
            "--cdb", cdb_arg,
        ]
        if extra_script_arg:
            cmd.extend(["--extra-script-dir", extra_script_arg])
        # Note: join password carries S#/M#/T# room-routing codes, so do NOT pin --lobby-pass here.

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception as exc:
            msg = f"启动内置无头房间失败: {exc}"
            self.log(msg)
            return {"ok": False, "error": msg, "cdb": cdb_arg, "extra_script_dir": extra_script_arg}

        # Wait briefly for port to bind (or early crash)
        for _ in range(15):
            if proc.poll() is not None:
                msg = f"内置无头房间启动后异常退出 (exit={proc.returncode})"
                self.log(msg)
                return {"ok": False, "error": msg, "cdb": cdb_arg, "extra_script_dir": extra_script_arg}
            if self._is_port_open_local(room_port):
                break
            time.sleep(0.1)

        with self._lock:
            self._room_proc = proc
            self._room_mode_active = room_mode
            self._room_port_active = room_port
            label = "2v2 双打 (16000 LP)" if room_mode == "tag" else "1v1 单打 (8000 LP)"
            extra_note = f", extra_script_dir={extra_script_arg}" if extra_script_arg else ""
            self._log_locked(
                f"内置无头房间已自动就绪: 127.0.0.1:{room_port} [{label}] "
                f"PID={proc.pid} cdb={cdb_arg}{extra_note}"
            )
        return {
            "ok": True,
            "running": True,
            "pid": proc.pid,
            "mode": room_mode,
            "port": room_port,
            "cdb": cdb_arg,
            "extra_script_dir": extra_script_arg,
        }

    def _restart_lobby_for_expansions(self) -> Dict[str, Any]:
        with self._lock:
            room_port = int(self.cfg.get("port", 7911))
            active_cdb = self._resolve_active_cdb_path(self.expansion_state)
            extra_script_path = self._resolve_extra_script_dir(self.expansion_state)
            cdb_arg = _to_repo_rel_or_str(active_cdb)
            extra_script_arg = _to_repo_rel_or_str(extra_script_path) if extra_script_path is not None else ""
            managed_proc = self._room_proc
            managed_alive = bool(managed_proc is not None and managed_proc.poll() is None)
            managed_pid = managed_proc.pid if managed_alive and managed_proc is not None else None

        stopped_pids: List[int] = []
        replaced_external = False

        if managed_alive:
            if managed_pid is not None:
                stopped_pids.append(int(managed_pid))
            self.stop_headless_room(quiet=True)
            self._wait_for_port_free(room_port, timeout_s=3.0)
            res = self.start_headless_room()
            return {
                "lobby_restarted": bool(res.get("ok") and res.get("running")),
                "replaced_external": False,
                "stopped_pids": stopped_pids,
                "port": room_port,
                "pid": res.get("pid"),
                "cdb": str(res.get("cdb", cdb_arg) or cdb_arg),
                "extra_script_dir": str(res.get("extra_script_dir", extra_script_arg) or ""),
                "message": str(res.get("message") or res.get("error") or "已热重启内置无头大厅"),
                "result": res,
            }

        ext_procs = _find_external_lobby_harness_pids(room_port)
        if ext_procs:
            replaced_external = True
            for pinfo in ext_procs:
                pid = int(pinfo.get("pid", 0) or 0)
                if pid > 0 and _terminate_lobby_harness_pid(pid, timeout_s=3.0):
                    stopped_pids.append(pid)
            port_free = self._wait_for_port_free(room_port, timeout_s=3.0)
            if not port_free:
                msg = f"外部无头大厅 PID={stopped_pids} 终止后端口 :{room_port} 仍被占用，跳过重启"
                self.log(msg)
                return {
                    "lobby_restarted": False,
                    "replaced_external": replaced_external,
                    "stopped_pids": stopped_pids,
                    "port": room_port,
                    "pid": None,
                    "cdb": cdb_arg,
                    "extra_script_dir": extra_script_arg,
                    "message": msg,
                }
            res = self.start_headless_room()
            return {
                "lobby_restarted": bool(res.get("ok") and res.get("running")),
                "replaced_external": replaced_external,
                "stopped_pids": stopped_pids,
                "port": room_port,
                "pid": res.get("pid"),
                "cdb": str(res.get("cdb", cdb_arg) or cdb_arg),
                "extra_script_dir": str(res.get("extra_script_dir", extra_script_arg) or ""),
                "message": str(
                    res.get("message")
                    or res.get("error")
                    or f"已热替换外部无头大厅 (旧 PID={stopped_pids} -> 新 PID={res.get('pid')})"
                ),
                "result": res,
            }

        if self._is_port_open_local(room_port):
            msg = f"端口 :{room_port} 已被非 headless_harness 程序占用，未执行重启"
            return {
                "lobby_restarted": False,
                "replaced_external": False,
                "external_non_harness": True,
                "stopped_pids": [],
                "port": room_port,
                "pid": None,
                "cdb": cdb_arg,
                "extra_script_dir": extra_script_arg,
                "message": msg,
            }

        return {
            "lobby_restarted": False,
            "replaced_external": False,
            "stopped_pids": [],
            "port": room_port,
            "pid": None,
            "cdb": cdb_arg,
            "extra_script_dir": extra_script_arg,
            "message": f"端口 :{room_port} 当前无运行中的无头大厅",
        }

    def stop_headless_room(self, quiet: bool = False) -> Dict[str, Any]:
        with self._lock:
            proc = self._room_proc
            self._room_proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            if not quiet:
                self.log(f"内置无头房间已停止 (PID={proc.pid})")
        return {"ok": True, "running": False}

    def manage_headless_room(self, body: Dict[str, Any]) -> Dict[str, Any]:
        action = str(body.get("action", "") or "").strip().lower()
        mode = body.get("mode")
        if "enabled" in body:
            en = bool(body["enabled"])
            with self._lock:
                self.cfg["headless_room_enabled"] = en
                ygo_tui.save_config(self.cfg, self._config_path)
            if not en and not action:
                action = "stop"
            elif en and not action:
                action = "start"
        if action == "stop":
            return self.stop_headless_room()
        if action == "restart":
            self.stop_headless_room(quiet=True)
            time.sleep(0.2)
            return self.start_headless_room(mode=str(mode) if mode is not None else None)
        if action == "start":
            return self.start_headless_room(mode=str(mode) if mode is not None else None)
        return {"ok": False, "error": f"不支持的房间动作: {action}"}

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

    def _read_lobby_rooms_snapshot(self) -> Optional[Dict[str, Any]]:
        if not LOBBY_ROOMS_JSON.is_file():
            return None
        try:
            data = json.loads(LOBBY_ROOMS_JSON.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _primary_room_key_locked(self) -> str:
        rk = str(self._current_bridge_room or "").strip()
        if rk:
            return rk
        return "S#"

    def _auto_room_active_counts_locked(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        if self.session is not None:
            prk = self._primary_room_key_locked()
            counts[prk] = counts.get(prk, 0) + 1
        for slot_key in self.auto_room_sessions:
            meta = self._auto_room_slot_meta.get(slot_key) or {}
            rk = str(meta.get("room_key", "") or "").strip()
            if rk:
                counts[rk] = counts.get(rk, 0) + 1
        return counts

    def _next_ai_name_for_room_locked(self, room_key: str) -> str:
        base_name = str(self.cfg.get("name", "YGO_AI") or "YGO_AI").strip() or "YGO_AI"
        used = set()
        if self.session is not None and self._primary_room_key_locked() == room_key:
            used.add(base_name)
        for slot_key in self.auto_room_sessions:
            meta = self._auto_room_slot_meta.get(slot_key) or {}
            if str(meta.get("room_key", "") or "").strip() == room_key:
                used.add(str(meta.get("name", "") or ""))
        if base_name not in used:
            return base_name
        for idx in range(2, 16):
            cand = f"{base_name}_{idx}"
            if cand not in used:
                return cand
        self._auto_slot_seq += 1
        return f"{base_name}_{self._auto_slot_seq}"

    def _spawn_auto_room_session(self, room_key: str) -> bool:
        with self._lock:
            limit = max(1, min(8, int(self.cfg.get("max_auto_ai_rooms", DEFAULT_MAX_AUTO_AI_ROOMS) or DEFAULT_MAX_AUTO_AI_ROOMS)))
            active_n = len(self.auto_room_sessions) + (1 if self.session is not None else 0)
            if active_n >= limit:
                return False
            ai_name = self._next_ai_name_for_room_locked(room_key)
            s_cfg = self._build_session_cfg_locked()
            s_cfg["room_pass"] = str(room_key)
            s_cfg["name"] = ai_name
            sess = ygo_tui.BridgeSession(s_cfg)
            try:
                sess.start()
            except Exception as exc:
                self._auto_room_cooldown_until[room_key] = time.monotonic() + AUTO_FOLLOW_ROOM_SPAWN_COOLDOWN_S
                self._log_locked(f"[多房AI] 派往房间 {room_key} ({ai_name}) 失败: {exc}")
                sess.cleanup_temp()
                return False
            now_m = time.monotonic()
            self._auto_slot_seq += 1
            slot_key = f"{room_key}@{self._auto_slot_seq}"
            self.auto_room_sessions[slot_key] = sess
            self._auto_room_slot_meta[slot_key] = {"room_key": str(room_key), "name": ai_name, "spawned_at": now_m}
            self._auto_room_spawned_at[slot_key] = now_m
            active_n = len(self.auto_room_sessions) + (1 if self.session is not None else 0)
            self._log_locked(f"[多房AI] 已派 {ai_name} 自动填入房间 {room_key}（当前并发 {active_n}/{limit}）")
            return True

    def _auto_watch_loop(self) -> None:
        while not self._stop_event.is_set():
            should_connect = False
            spawn_targets: List[str] = []
            reap_sessions: List[Tuple[str, ygo_tui.BridgeSession]] = []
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
                    self._current_bridge_room = ""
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
                snap = self._read_lobby_rooms_snapshot() if bool(self.cfg.get("auto_follow_room", True)) else None
                rooms_by_key: Dict[str, Dict[str, Any]] = {}
                if isinstance(snap, dict) and isinstance(snap.get("rooms"), list):
                    for r in snap["rooms"]:
                        if isinstance(r, dict) and r.get("room_key"):
                            rooms_by_key[str(r["room_key"])] = r

                # Clean up dead or empty-room concurrent AI sessions
                for slot_key, ps in list(self.auto_room_sessions.items()):
                    meta = self._auto_room_slot_meta.get(slot_key) or {}
                    rk = str(meta.get("room_key", slot_key.split("@", 1)[0]) or "").strip()
                    ai_name = str(meta.get("name", "AI") or "AI")
                    if not ps.is_alive():
                        reap_sessions.append((slot_key, ps))
                        del self.auto_room_sessions[slot_key]
                        self._auto_room_slot_meta.pop(slot_key, None)
                        self._auto_room_spawned_at.pop(slot_key, None)
                        if rk:
                            self._auto_room_cooldown_until[rk] = now + AUTO_FOLLOW_ROOM_SPAWN_COOLDOWN_S
                        continue
                    spawned_age = now - float(self._auto_room_spawned_at.get(slot_key, now))
                    if spawned_age >= 6.0 and snap is not None:
                        rinfo = rooms_by_key.get(rk)
                        pst = ps.read_status() or {}
                        in_duel = bool(pst.get("duel_started", False)) or bool((rinfo or {}).get("in_duel", False))
                        hc = int((rinfo or {}).get("human_count", 0) or 0)
                        if (rinfo is None or hc == 0) and not in_duel:
                            reap_sessions.append((slot_key, ps))
                            del self.auto_room_sessions[slot_key]
                            self._auto_room_slot_meta.pop(slot_key, None)
                            self._auto_room_spawned_at.pop(slot_key, None)
                            self._log_locked(f"[多房AI] 房间 {rk} 已无真人等待，回收 {ai_name}")

                if (
                    self.auto_watch
                    and not self.auto_watch_paused_by_user
                    and self.monitor.is_open
                ):
                    limit = max(
                        1,
                        min(
                            8,
                            int(self.cfg.get("max_auto_ai_rooms", DEFAULT_MAX_AUTO_AI_ROOMS) or DEFAULT_MAX_AUTO_AI_ROOMS),
                        ),
                    )
                    if bool(self.cfg.get("auto_follow_room", True)) and snap is not None:
                        cooldown_rooms = [rk for rk, until in self._auto_room_cooldown_until.items() if now < until]
                        active_counts = self._auto_room_active_counts_locked()
                        slots_left = max(0, limit - len(self.auto_room_sessions) - (1 if self.session is not None else 0))
                        if self.session is None and now >= self.auto_watch_cooldown_until:
                            # Primary slot takes the first waiting slot if idle
                            primary_pick = _pick_auto_follow_rooms(
                                snap,
                                exclude_rooms=cooldown_rooms,
                                active_counts=active_counts,
                                max_count=1,
                            )
                            if primary_pick:
                                tgt = primary_pick[0]
                                should_connect = True
                                active_counts[tgt] = active_counts.get(tgt, 0) + 1
                                self._last_follow_switch_at = now
                                spawn_targets.append("__PRIMARY__:" + tgt)
                                slots_left = max(0, slots_left - 1)
                        if slots_left > 0:
                            extra = _pick_auto_follow_rooms(
                                snap,
                                exclude_rooms=cooldown_rooms,
                                active_counts=active_counts,
                                max_count=slots_left,
                            )
                            spawn_targets.extend(extra)

                    if not should_connect and self.session is None and now >= self.auto_watch_cooldown_until:
                        should_connect = True

            for rk, ps in reap_sessions:
                try:
                    ps.stop()
                    ps.cleanup_temp()
                except Exception:
                    pass

            for item in spawn_targets:
                if item.startswith("__PRIMARY__:"):
                    tgt = item[len("__PRIMARY__:") :]
                    with self._lock:
                        self._log_locked(f"[多房AI] 检测到真人等待房间 {tgt}，主 AI 自动进入")
                    self.connect_bridge(trigger="auto_follow", override_room_pass=tgt)
                else:
                    self._spawn_auto_room_session(item)

            if should_connect and not any(x.startswith("__PRIMARY__:") for x in spawn_targets):
                self.connect_bridge(trigger="auto_watch")

            self._stop_event.wait(0.5)

    def _build_session_cfg_locked(self) -> Dict[str, Any]:
        s_cfg = dict(self.cfg)
        s_cfg["harness"] = str(s_cfg.get("harness", "") or _resolve_default_harness())
        if not str(s_cfg.get("model", "") or "").strip():
            s_cfg["model"] = _resolve_default_model()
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

    def connect_bridge(self, trigger: str = "manual", override_room_pass: Optional[str] = None) -> Dict[str, Any]:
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
            if override_room_pass is not None:
                s_cfg["room_pass"] = str(override_room_pass)
            target_room = str(s_cfg.get("room_pass", "") or "")
            sess = ygo_tui.BridgeSession(s_cfg)
            try:
                sess.start()
            except Exception as exc:
                self.last_session_error = str(exc)
                self._log_locked(f"启动 Bridge 失败: {exc}")
                sess.cleanup_temp()
                return {"ok": False, "error": str(exc)}
            self.session = sess
            self._current_bridge_room = target_room
            self.session_started_at = time.time()
            self.last_status = {}
            self.last_advice_rows = []
            self.last_session_error = ""
            if trigger == "manual":
                self.auto_watch_paused_by_user = False
            trig_label = "自动追房" if trigger == "auto_follow" else ("自动守候" if trigger == "auto_watch" else "手动")
            room_label = f" room={target_room}" if target_room else ""
            self._log_locked(
                f"已发起连接 ({trig_label}) -> "
                f"{s_cfg.get('host')}:{s_cfg.get('port')}{room_label} mode={s_cfg.get('mode')}"
            )
            return {"ok": True, "message": "Bridge 已启动", "room": target_room}

    def disconnect_bridge(self, pause_auto_watch: bool = True) -> Dict[str, Any]:
        with self._lock:
            sess = self.session
            self.session = None
            self._current_bridge_room = ""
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
                new_cfg["model"] = str(updates["model"]).strip() or _resolve_default_model()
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
            if "auto_follow_room" in updates:
                new_cfg["auto_follow_room"] = bool(updates["auto_follow_room"])
            if "max_auto_ai_rooms" in updates:
                try:
                    new_cfg["max_auto_ai_rooms"] = max(1, min(8, int(updates["max_auto_ai_rooms"])))
                except (TypeError, ValueError):
                    return {"ok": False, "error": "max_auto_ai_rooms 必须为 1-8 的整数"}
            if "remote_game_addr" in updates:
                new_cfg["remote_game_addr"] = str(updates["remote_game_addr"]).strip()
            if "remote_webui_addr" in updates:
                new_cfg["remote_webui_addr"] = str(updates["remote_webui_addr"]).strip()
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
                "config": _sanitize_cfg(self.cfg),
                "persona": p_cur,
                "persona_label": p_lbl,
            }

    # ---- Remote access auth (never exempts 127.0.0.1 because Frp forwards via localhost) ----
    def _current_token_locked(self) -> str:
        return str(self.cfg.get("remote_access_token", "") or "")

    def is_auth_enabled(self) -> bool:
        with self._lock:
            return bool(self._current_token_locked())

    def _compute_auth_sig(self, token: str) -> str:
        tok_hash = hashlib.sha256(token.encode("utf-8")).digest()
        return hmac.new(self._cookie_secret, tok_hash, hashlib.sha256).hexdigest()

    def make_auth_cookie_header(self, clear: bool = False) -> str:
        if clear:
            return f"{AUTH_COOKIE_NAME}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0"
        with self._lock:
            tok = self._current_token_locked()
            sig = self._compute_auth_sig(tok) if tok else ""
        return f"{AUTH_COOKIE_NAME}={sig}; Path=/; HttpOnly; SameSite=Lax; Max-Age=604800"

    def verify_token_value(self, candidate: str) -> bool:
        with self._lock:
            tok = self._current_token_locked()
        if not tok:
            return True
        return hmac.compare_digest(str(candidate or "").encode("utf-8"), tok.encode("utf-8"))

    def verify_request_auth(self, headers: Any) -> bool:
        with self._lock:
            tok = self._current_token_locked()
            if not tok:
                return True
            expected_sig = self._compute_auth_sig(tok)
        auth_hdr = str(headers.get("Authorization", "") or "")
        if auth_hdr.lower().startswith("bearer "):
            bearer = auth_hdr[7:].strip()
            if hmac.compare_digest(bearer.encode("utf-8"), tok.encode("utf-8")):
                return True
        cookie_hdr = str(headers.get("Cookie", "") or "")
        if cookie_hdr:
            try:
                jar = SimpleCookie()
                jar.load(cookie_hdr)
                morsel = jar.get(AUTH_COOKIE_NAME)
                if morsel is not None:
                    return hmac.compare_digest(morsel.value.encode("utf-8"), expected_sig.encode("utf-8"))
            except Exception:
                return False
        return False

    def check_login_rate_limit(self, client_key: str) -> Tuple[bool, float]:
        now = time.monotonic()
        with self._lock:
            fails, lock_until = self._login_failures.get(client_key, (0, 0.0))
            if now < lock_until:
                return False, round(lock_until - now, 1)
            return True, 0.0

    def record_login_result(self, client_key: str, ok: bool) -> None:
        now = time.monotonic()
        with self._lock:
            if ok:
                self._login_failures.pop(client_key, None)
                return
            fails, _ = self._login_failures.get(client_key, (0, 0.0))
            fails += 1
            lock_until = now + LOGIN_LOCKOUT_S if fails >= LOGIN_MAX_FAILURES else 0.0
            if fails >= LOGIN_MAX_FAILURES:
                fails = 0
            self._login_failures[client_key] = (fails, lock_until)

    def set_remote_token(self, new_token: str) -> Dict[str, Any]:
        tok = str(new_token or "").strip()
        if tok and len(tok) < 4:
            return {"ok": False, "error": "口令长度至少需要 4 位"}
        if len(tok) > 128:
            return {"ok": False, "error": "口令长度不能超过 128 位"}
        with self._lock:
            self.cfg["remote_access_token"] = tok
            ygo_tui.save_config(self.cfg, self._config_path)
            self._login_failures.clear()
            if tok:
                self._log_locked("已启用/更新 WebUI 公网访问口令保护")
            else:
                self._log_locked("已关闭 WebUI 访问口令保护（仅建议纯本地使用）")
            return {"ok": True, "auth_enabled": bool(tok)}

    def get_remote_status(self) -> Dict[str, Any]:
        sakura_running, sakura_procs = _detect_sakura_running()
        with self._lock:
            proc = self._room_proc
            room_running = bool(proc is not None and proc.poll() is None)
            room_pid = proc.pid if room_running and proc is not None else None
            room_mode = self._room_mode_active if room_running else str(self.cfg.get("headless_room_mode", "single") or "single")
            return {
                "ok": True,
                "remote_game_addr": str(self.cfg.get("remote_game_addr", "") or ""),
                "remote_webui_addr": str(self.cfg.get("remote_webui_addr", "") or ""),
                "room_pass": str(self.cfg.get("room_pass", "") or ""),
                "auth_enabled": bool(self._current_token_locked()),
                "local_game_port": int(self.cfg.get("port", 7911)),
                "local_game_alive": bool(self.monitor.is_open),
                "local_webui_port": DEFAULT_WEBUI_PORT,
                "sakura_running": sakura_running,
                "sakura_procs": sakura_procs,
                "headless_room_enabled": bool(self.cfg.get("headless_room_enabled", True)),
                "headless_room_running": room_running,
                "headless_room_pid": room_pid,
                "headless_room_mode": room_mode,
            }

    def probe_remote_addr(self, raw_addr: str, timeout_s: float = 2.5) -> Dict[str, Any]:
        host, port_i, err = _parse_host_port(raw_addr)
        if err or host is None or port_i is None:
            return {"ok": False, "reachable": False, "error": err or "地址无效"}
        t0 = time.perf_counter()
        try:
            with socket.create_connection((host, port_i), timeout=timeout_s):
                rtt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return {
                    "ok": True,
                    "reachable": True,
                    "host": host,
                    "port": port_i,
                    "rtt_ms": rtt_ms,
                }
        except Exception as exc:
            rtt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "ok": True,
                "reachable": False,
                "host": host,
                "port": port_i,
                "rtt_ms": rtt_ms,
                "error": str(exc),
            }

    def reload_expansions(self, force: bool = True, restart_lobby: Optional[bool] = None) -> Dict[str, Any]:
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
        extra_script_path = self._resolve_extra_script_dir(exp_state)
        cdb_arg = _to_repo_rel_or_str(active_cdb)
        extra_script_arg = _to_repo_rel_or_str(extra_script_path) if extra_script_path is not None else ""
        card_names, card_aliases = ygo_tui.load_card_db(active_cdb)
        lflist_source, lflists = ygo_tui.load_lflists()
        decks = ygo_tui.scan_decks(lflists, card_names, card_aliases)

        with self._lock:
            self.expansion_state = exp_state
            self.card_names = card_names
            self.card_aliases = card_aliases
            self.lflist_source = lflist_source
            self.lflists = lflists
            self.decks = decks
            room_port = int(self.cfg.get("port", 7911))

        should_restart = (
            self._auto_restart_lobby_on_reload
            if restart_lobby is None
            else bool(restart_lobby)
        )
        if should_restart:
            lobby_info = self._restart_lobby_for_expansions()
        else:
            lobby_info = {
                "lobby_restarted": False,
                "replaced_external": False,
                "stopped_pids": [],
                "port": room_port,
                "pid": None,
                "cdb": cdb_arg,
                "extra_script_dir": extra_script_arg,
                "message": "已跳过大厅重启",
            }

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        exp_state["reload_elapsed_ms"] = elapsed_ms
        lobby_restarted = bool(lobby_info.get("lobby_restarted", False))
        lobby_pid = lobby_info.get("pid")
        lobby_cdb = str(lobby_info.get("cdb", cdb_arg) or cdb_arg)
        lobby_extra_script = str(lobby_info.get("extra_script_dir", extra_script_arg) or "")
        lobby_msg = str(lobby_info.get("message", "") or "")
        with self._lock:
            extra_log = f", extra_script_dir={lobby_extra_script}" if lobby_extra_script else ""
            pid_log = f" PID={lobby_pid}" if lobby_pid is not None else ""
            restart_flag = "已重启" if lobby_restarted else "未重启"
            self._log_locked(
                f"扩展卡库已刷新 ({elapsed_ms:.0f}ms): "
                f"扩展卡={exp_state.get('expansion_cards_count', 0)}, "
                f"脚本={exp_state.get('expansion_scripts_count', 0)}, "
                f"总卡名={len(card_names)} | "
                f"大厅:{restart_flag}{pid_log} cdb={lobby_cdb}{extra_log}"
            )
        return {
            "ok": True,
            "expansions": exp_state,
            "total_card_names": len(card_names),
            "elapsed_ms": elapsed_ms,
            "lobby_restarted": lobby_restarted,
            "lobby_pid": lobby_pid,
            "lobby_port": lobby_info.get("port", room_port),
            "lobby_cdb": lobby_cdb,
            "lobby_extra_script_dir": lobby_extra_script,
            "lobby_replaced_external": bool(lobby_info.get("replaced_external", False)),
            "lobby_stopped_pids": list(lobby_info.get("stopped_pids", []) or []),
            "lobby_message": lobby_msg,
            "lobby": lobby_info,
        }

    def get_diy_packs_snapshot(self) -> Dict[str, Any]:
        snap = diy_sandbox.list_diy_packs(self._diy_root)
        with self._lock:
            active_packs = list(self.active_diy_packs)
            ov_count = int(self.diy_overlay_cards_count)
            last_reload = self.last_diy_reload_at
        return {
            "ok": True,
            **snap,
            "active_diy_packs": active_packs,
            "overlay_cards_count": ov_count,
            "last_reload_at": last_reload,
        }

    def verify_diy_pack_api(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        raw_pack = str(body.get("pack", "") or "").strip()
        try:
            clean_name = diy_sandbox.validate_pack_name(raw_pack)
        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc)}
        timeout_s = float(body.get("timeout_s", 15.0) or 15.0)
        timeout_s = max(1.0, min(60.0, timeout_s))
        rep = diy_sandbox.verify_diy_pack(
            pack_name=clean_name,
            diy_root=self._diy_root,
            harness_path=self._diy_harness_path,
            official_cdb=self._diy_official_cdb,
            ir_path=self._diy_ir_path,
            timeout_s=timeout_s,
        )
        if rep.get("status") == "missing_staging":
            return 404, rep
        self.log(f"DIY 沙盒验收 {clean_name}: status={rep.get('status')} ok={rep.get('ok')}")
        return 200, rep

    def reload_diy_packs_api(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        t0 = time.perf_counter()
        raw_packs = body.get("packs", "all")
        if isinstance(raw_packs, list):
            packs_arg = ",".join(str(x).strip() for x in raw_packs if str(x).strip())
        else:
            packs_arg = str(raw_packs or "all").strip()
        try:
            ov = diy_sandbox.resolve_verified_diy_overlay(packs_arg, self._diy_root)
        except Exception as exc:
            return 400, {"ok": False, "error": str(exc)}

        with self._lock:
            exp_state = dict(getattr(self, "expansion_state", {}) or {})
        active_cdb = self._resolve_active_cdb_path(exp_state)
        base_names, base_aliases = ygo_tui.load_card_db(active_cdb)
        merged_names = dict(base_names)
        ov_count = 0
        for ov_cdb in ov.get("overlay_cdbs") or []:
            ov_names, _ = ygo_tui.load_card_db(Path(ov_cdb))
            merged_names.update(ov_names)
            ov_count += len(ov_names)
        now_iso = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        with self._lock:
            self.card_names = merged_names
            self.card_aliases = base_aliases
            self.active_diy_packs = list(ov.get("pack_names") or [])
            self.diy_overlay_cards_count = ov_count
            self.last_diy_reload_at = now_iso
            self._log_locked(
                f"DIY 卡包已热重载 ({elapsed_ms:.0f}ms): packs={self.active_diy_packs}, overlay_cards={ov_count}"
            )
        return 200, {
            "ok": True,
            "active_diy_packs": list(ov.get("pack_names") or []),
            "diy_patched": bool(ov.get("diy_patched", False)),
            "overlay_cards_count": ov_count,
            "total_card_names": len(merged_names),
            "elapsed_ms": elapsed_ms,
            "last_reload_at": now_iso,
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
                "config": _sanitize_cfg(self.cfg),
                "auth_enabled": bool(self._current_token_locked()),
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
                "auto_rooms_active": sorted(
                    str((self._auto_room_slot_meta.get(sk) or {}).get("room_key", sk.split("@", 1)[0]))
                    for sk in self.auto_room_sessions
                ),
                "max_auto_ai_rooms": max(1, min(8, int(self.cfg.get("max_auto_ai_rooms", DEFAULT_MAX_AUTO_AI_ROOMS) or DEFAULT_MAX_AUTO_AI_ROOMS))),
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

    def _is_pid_alive(self, pid: int) -> bool:
        if pid <= 0:
            return False
        if os.name == "nt":
            try:
                import ctypes
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                SYNCHRONIZE = 0x00100000
                PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
                handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, int(pid))
                if not handle:
                    if ctypes.get_last_error() == 5:  # ERROR_ACCESS_DENIED => process exists
                        return True
                    handle = kernel32.OpenProcess(SYNCHRONIZE, False, int(pid))
                    if not handle:
                        return ctypes.get_last_error() == 5
                    try:
                        WAIT_TIMEOUT = 0x00000102
                        return bool(kernel32.WaitForSingleObject(handle, 0) == WAIT_TIMEOUT)
                    finally:
                        kernel32.CloseHandle(handle)
                try:
                    exit_code = ctypes.c_ulong(0)
                    ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
                    return bool(ok and exit_code.value == 259)  # STILL_ACTIVE
                finally:
                    kernel32.CloseHandle(handle)
            except Exception:
                return False
        try:
            os.kill(int(pid), 0)
            return True
        except PermissionError:
            return True
        except OSError:
            return False

    def get_live_rl_status(self) -> Dict[str, Any]:
        """Strictly read-only status snapshot for the decoupled Live RL Loop card."""
        replay_1v1_dir = REPO_ROOT / "data" / "replays" / "human" / "1v1"
        replay_tag_dir = REPO_ROOT / "data" / "replays" / "human" / "tag"
        manifest_path = REPO_ROOT / "data" / "replays" / "human_manifest.json"
        work_dir = self._train_work_dir
        train_state_path = work_dir / "state.json"
        train_pid_path = work_dir / "live_train.pid"
        champ_onnx_path = work_dir / "models" / "champion.onnx"
        serve_state_path = REPO_ROOT / "data" / "replays" / "live_serve_state.json"

        def _count_replays(d: Path) -> int:
            if not d.is_dir():
                return 0
            return sum(
                1 for p in d.iterdir()
                if p.is_file() and ".tmp." not in p.name and p.suffix.lower() in (".yrp", ".yrp2", ".yrp3d")
            )

        replays_1v1 = _count_replays(replay_1v1_dir)
        replays_tag = _count_replays(replay_tag_dir)

        manifest_stats: Dict[str, Any] = {}
        l2_pending = 0
        if manifest_path.is_file():
            try:
                m = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest_stats = dict(m.get("stats", {}) or {})
                replays_map = m.get("replays", {})
                if isinstance(replays_map, dict):
                    for rec in replays_map.values():
                        if isinstance(rec, dict) and rec.get("status") == "exported":
                            if int(rec.get("l2_done", 0) or 0) < 2:
                                l2_pending += 1
            except Exception:
                pass

        train_state: Dict[str, Any] = {}
        if train_state_path.is_file():
            try:
                train_state = json.loads(train_state_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        serve_state: Dict[str, Any] = {}
        if serve_state_path.is_file():
            try:
                serve_state = json.loads(serve_state_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        champ_sha8 = ""
        if champ_onnx_path.is_file():
            try:
                h = hashlib.sha256()
                with champ_onnx_path.open("rb") as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        h.update(chunk)
                champ_sha8 = h.hexdigest()[:8]
            except OSError:
                champ_sha8 = ""

        train_pid = 0
        train_alive = False
        train_pid_source = ""
        train_lock_arch = ""
        train_lock_path = work_dir / ".train.lock"
        if train_lock_path.is_file():
            try:
                lock_data = json.loads(train_lock_path.read_text(encoding="utf-8"))
                if isinstance(lock_data, dict):
                    lock_pid = int(lock_data.get("pid", 0) or 0)
                    if lock_pid > 0 and self._is_pid_alive(lock_pid):
                        train_pid = lock_pid
                        train_alive = True
                        train_pid_source = "train_lock"
                        train_lock_arch = str(lock_data.get("arch", "") or "")
            except Exception:
                pass
        if not train_alive and train_pid_path.is_file():
            try:
                pid_val = int(train_pid_path.read_text(encoding="utf-8").strip())
                if pid_val > 0 and self._is_pid_alive(pid_val):
                    train_pid = pid_val
                    train_alive = True
                    train_pid_source = "live_train_pid"
            except Exception:
                train_pid = 0
                train_alive = False

        # Read-only metrics.csv history (last 40 iterations)
        metrics_path = work_dir / "metrics.csv"
        history: List[Dict[str, Any]] = []
        best_heur_wr = 0.0
        if metrics_path.is_file():
            try:
                with metrics_path.open("r", encoding="utf-8", errors="replace", newline="") as mf:
                    reader = csv.DictReader(mf)
                    all_rows: List[Dict[str, Any]] = []
                    for r in reader:
                        try:
                            it = int(r.get("iter", 0) or 0)
                            hv = float(r.get("vs_heur_wr", 0.0) or 0.0)
                            if hv > best_heur_wr:
                                best_heur_wr = hv
                            all_rows.append(
                                {
                                    "iter": it,
                                    "total_games": int(r.get("total_games", 0) or 0),
                                    "train_sec": round(float(r.get("train_sec", 0.0) or 0.0), 1),
                                    "val_loss": round(float(r.get("best_val_loss", 0.0) or 0.0), 4),
                                    "val_acc": round(float(r.get("val_acc", 0.0) or 0.0), 4),
                                    "vs_champ_wr": round(float(r.get("vs_champ_wr", 0.0) or 0.0), 4),
                                    "vs_heur_wr": round(hv, 4),
                                    "vs_rand_wr": round(float(r.get("vs_rand_wr", 0.0) or 0.0), 4),
                                    "holdout_heur_wr": round(float(r.get("holdout_heur_wr", 0.0) or 0.0), 4),
                                    "promoted": int(r.get("promoted", 0) or 0),
                                }
                            )
                        except (TypeError, ValueError):
                            continue
                    history = all_rows[-40:]
            except OSError:
                pass
        latest_metrics: Optional[Dict[str, Any]] = history[-1] if history else None

        # Read-only tail of latest train_*.log (last 16KB, O(1) cost)
        logs_dir = work_dir / "logs"
        active_log_name = ""
        log_tail: List[str] = []
        log_updated_at = ""
        log_age_sec: Optional[int] = None
        current_iter_hint = 0
        current_stage = "未启动" if not train_alive else "运行中"

        if logs_dir.is_dir():
            try:
                candidates = [p for p in logs_dir.glob("train_*.log") if p.is_file()]
                if candidates:
                    latest_log = max(candidates, key=lambda p: p.stat().st_mtime)
                    active_log_name = latest_log.name
                    st_log = latest_log.stat()
                    log_updated_at = datetime.datetime.fromtimestamp(st_log.st_mtime).strftime("%H:%M:%S")
                    log_age_sec = max(0, int(time.time() - st_log.st_mtime))
                    with latest_log.open("rb") as lf:
                        size = st_log.st_size
                        if size > 16384:
                            lf.seek(size - 16384)
                        raw_tail = lf.read().decode("utf-8", errors="replace")
                    lines = [ln.rstrip() for ln in raw_tail.splitlines() if ln.strip()]
                    log_tail = lines[-18:]
                    for ln in reversed(lines):
                        m_it = re.search(r"\[iter_(\d+)\]\s*start", ln)
                        if m_it:
                            current_iter_hint = int(m_it.group(1))
                            break
                    if train_alive:
                        for ln in reversed(lines):
                            m_ep = re.search(r"\[epoch\s+(\d+/\d+)\]", ln)
                            if m_ep:
                                current_stage = f"模型训练中 (epoch {m_ep.group(1)})"
                                break
                            if any(k in ln for k in ("[eval]", "confirm_eval", "vs_heur=", "[promote]", "[onnx]")):
                                current_stage = "评估 / 导出晋级中"
                                break
                            if any(k in ln for k in ("[train]", "[dataset]", "[init]")):
                                current_stage = "模型训练准备中"
                                break
                            if "[shard]" in ln:
                                current_stage = "写入训练分片中"
                                break
                            if "[collect]" in ln or "matchup" in ln or "[live-scan]" in ln:
                                current_stage = "自博弈采集中"
                                break
                            if re.search(r"\[iter_\d+\]\s*start", ln):
                                current_stage = "自博弈采集中"
                                break
            except OSError:
                pass

        league_summary: Dict[str, Any] = {}
        if isinstance(train_state.get("league_summary"), dict):
            league_summary = dict(train_state["league_summary"])
        else:
            lp_path = work_dir / "league_pool.json"
            if lp_path.is_file():
                try:
                    lp_data = json.loads(lp_path.read_text(encoding="utf-8"))
                    lp_entries = lp_data.get("entries", []) if isinstance(lp_data.get("entries"), list) else []
                    ranked_lp = sorted(
                        [e for e in lp_entries if isinstance(e, dict)],
                        key=lambda x: (float(x.get("winrate_vs_latest", 0.5)), -int(x.get("games_played", 0) or 0)),
                    )
                    league_summary = {
                        "pool_size": len(lp_entries),
                        "latest_elo": lp_data.get("latest_elo", 1000.0),
                        "hardest_opponents": ranked_lp[:3],
                    }
                except Exception:
                    league_summary = {}

        def _opt_float(val: Any, default: float = -1.0) -> float:
            try:
                return float(val) if val not in (None, "") else default
            except Exception:
                return default

        overall_wr_out = _opt_float(train_state.get("overall_winrate", latest_metrics.get("vs_heur_wr") if latest_metrics else -1.0))
        first_wr_out = _opt_float(train_state.get("going_first_winrate", latest_metrics.get("going_first_winrate") if latest_metrics else -1.0))
        second_wr_out = _opt_float(train_state.get("going_second_winrate", latest_metrics.get("going_second_winrate") if latest_metrics else -1.0))
        holdout_wr_out = _opt_float(train_state.get("holdout_winrate", latest_metrics.get("holdout_heur_wr") if latest_metrics else -1.0))
        avg_turns_out = _opt_float(train_state.get("avg_turns", latest_metrics.get("avg_turns") if latest_metrics else 0.0), 0.0)
        stall_rate_out = _opt_float(train_state.get("stall_timeout_rate", latest_metrics.get("stall_timeout_rate") if latest_metrics else 0.0), 0.0)
        throughput_out = _opt_float(train_state.get("rollout_throughput", latest_metrics.get("rollout_throughput") if latest_metrics else 0.0), 0.0)

        return {
            "ok": True,
            "work_dir": self._train_work_dir_rel,
            "replays_1v1": replays_1v1,
            "replays_tag": replays_tag,
            "human_exported": int(manifest_stats.get("exported", 0) or 0),
            "human_skipped_short": int(manifest_stats.get("skipped_short", 0) or 0),
            "human_samples": int(manifest_stats.get("total_human_samples", 0) or 0),
            "human_unique_decks": int(manifest_stats.get("unique_decks", 0) or 0),
            "l2_completed": int(manifest_stats.get("l2_completed_total", 0) or 0),
            "l2_pending": l2_pending,
            "champion_iter": int(train_state.get("champion_iter", 0) or 0),
            "train_iter": int(train_state.get("iter", 0) or 0),
            "train_total_games": int(train_state.get("total_games", 0) or 0),
            "champion_sha8": champ_sha8,
            "serve_model_sha8": str(serve_state.get("model_sha8", "") or ""),
            "serve_reload_count": int(serve_state.get("reload_count", 0) or 0),
            "serve_last_reload_at": str(serve_state.get("last_reload_at", "") or ""),
            "train_pid": train_pid,
            "train_alive": train_alive,
            "train_pid_source": train_pid_source,
            "train_lock_arch": train_lock_arch,
            "stop_requested": (work_dir / "STOP").is_file(),
            "current_iter_hint": current_iter_hint,
            "current_stage": current_stage,
            "best_heur_wr": round(best_heur_wr, 4),
            "overall_winrate": round(overall_wr_out, 4),
            "going_first_winrate": round(first_wr_out, 4),
            "going_second_winrate": round(second_wr_out, 4),
            "holdout_winrate": round(holdout_wr_out, 4),
            "avg_turns": round(avg_turns_out, 2),
            "stall_timeout_rate": round(stall_rate_out, 4),
            "rollout_throughput": round(throughput_out, 2),
            "shuffle_fixed_from_iter": train_state.get("shuffle_fixed_from_iter", None),
            "league_summary": league_summary,
            "latest_metrics": latest_metrics,
            "history": history,
            "active_log_name": active_log_name,
            "log_updated_at": log_updated_at,
            "log_age_sec": log_age_sec,
            "log_tail": log_tail,
        }

    def start_live_rl_loop(self, body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Launch start_overnight_train.ps1 with M19 hotfix recipe as a strictly detached background process."""
        cur = self.get_live_rl_status()
        if cur.get("train_alive"):
            return {
                "ok": False,
                "reused": True,
                "pid": cur.get("train_pid"),
                "error": f"后台 Live RL 训练已在运行 (PID={cur.get('train_pid')}, source={cur.get('train_pid_source') or 'unknown'})",
                "status": cur,
            }
        ps_script = REPO_ROOT / "scripts" / "start_overnight_train.ps1"
        if not ps_script.is_file():
            return {"ok": False, "error": f"未找到训练脚本: {ps_script}"}

        work_dir = self._train_work_dir
        logs_dir = work_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        stop_file = work_dir / "STOP"
        if stop_file.is_file():
            try:
                stop_file.unlink()
            except OSError:
                pass
        log_path = logs_dir / f"live_rl_detached_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        pid_path = work_dir / "live_train.pid"

        cmd = [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy", "Bypass",
            "-File", str(ps_script),
            "-WorkDir", self._train_work_dir_rel,
            "-Harness", "build_m19/headless_harness.exe",
            "-ArchPreset", "entity_crossattn_v2",
            "-CardTextEmb", "data/cache/card_text_emb.npz",
            "-PrivLossWeight", "0.25",
            "-PrivDistillAlpha", "0.10",
            "-AuxLossWeight", "0.15",
            "-ValueLossWeight", "0.5",
            "-Lr", "1.0e-4",
            "-Dropout", "0.20",
            "-WeightDecay", "1e-4",
            "-CollectAgent", "neural_search",
            "-RootSearch", "gumbel",
            "-GumbelM", "6",
            "-SearchBudget", "20",
            "-SearchMaxMs", "450",
            "-PcrFullProb", "0.45",
            "-PcrFastTemp", "0.35",
            "-WindowShards", "8",
            "-KeepShards", "12",
            "-BatchSize", "128",
            "-Epochs", "2",
            "-Patience", "1",
            "-WarmStartLatest",
            "-InferBackend", "shm_gpu",
            "-InferPrecision", "fp16",
            "-InferWorkers", "12",
            "-GateMinGoingSecondWr", "0.30",
            "-GateMinHoldoutWr", "0.32",
            "-InitPt", "data/selfplay/m13_arch/models/champion.pt",
            "-InitOnnx", "data/selfplay/m13_arch/models/champion.onnx",
            "-LiveLoop",
            "-Continuous",
        ]
        creationflags = 0
        if os.name == "nt":
            # Avoid combining DETACHED_PROCESS with CREATE_NO_WINDOW (MSDN conflict drops stdout/stderr pipes).
            creationflags = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            )
        log_fp = log_path.open("a", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdin=subprocess.DEVNULL,
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                close_fds=True,
                creationflags=creationflags,
                start_new_session=(os.name != "nt"),
            )
        finally:
            log_fp.close()
        pid_path.write_text(str(proc.pid), encoding="utf-8")
        with self._lock:
            self._log_locked(f"已独立拉起 24h 永续 Live RL 后台训练 (PID={proc.pid}, log={log_path.name})")
        return {
            "ok": True,
            "pid": proc.pid,
            "log": str(log_path.as_posix()),
            "detached": True,
            "continuous": True,
        }

    def request_stop_live_rl(self) -> Dict[str, Any]:
        """Write STOP sentinel so continuous training exits gracefully after the current cycle."""
        work_dir = self._train_work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
        stop_file = work_dir / "STOP"
        stop_file.write_text(f"stop requested at {datetime.datetime.now().isoformat()}\n", encoding="utf-8")
        with self._lock:
            self._log_locked("已写入 Live RL 优雅停止哨兵 (STOP)，当前循环结束后将自动停止")
        return {"ok": True, "stop_requested": True, "stop_file": str(stop_file.as_posix())}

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

        # YRP / YRP2 / YRP3D branch
        y_path, err = _validate_whitelisted_path(raw_yrp, allowed_dirs, (".yrp", ".yrp2", ".yrp3d"))
        if y_path is None:
            return 400, {"ok": False, "error": f"录像路径非法: {err}"}
        if not _safe_is_file(y_path):
            return 404, {"ok": False, "error": f"录像文件不存在: {y_path.name}"}

        is_yrp3d = y_path.suffix.lower() == ".yrp3d"
        if not deep_analyze:
            hint_msg = (
                "MDPro3 3D 录像 (.yrp3d) 已就绪，点击「深度分析」自动分流（内嵌 .yrp 或 3D 消息流透明桥接）。"
                if is_yrp3d
                else "标准 .yrp 录像就绪，点击「深度分析」开始复盘。"
            )
            return 200, {
                "ok": True,
                "kind": "yrp_info",
                "is_yrp3d": is_yrp3d,
                "replay_yrp": str(y_path),
                "name": y_path.name,
                "size": y_path.stat().st_size,
                "message": hint_msg,
            }

        with self._lock:
            model_path = str(self.cfg.get("model", ygo_tui.DEFAULT_MODEL) or ygo_tui.DEFAULT_MODEL)
        analysis = ygo_tui.run_yrp_deep_analysis(y_path, model_path=model_path)
        return 200, {
            "ok": bool(analysis.get("ok", False)),
            "is_yrp3d": is_yrp3d,
            "kind": "yrp_deep",
            "analysis": analysis,
            "error": "" if analysis.get("ok", False) else str(analysis.get("error", "深度分析失败")),
        }

    def _annotations_paths(self) -> Tuple[Path, Path, Path]:
        ann_p = Path(getattr(self, "annotations_jsonl", REPO_ROOT / "data" / "annotations" / "annotations.jsonl"))
        corr_p = Path(getattr(self, "corrections_shard", REPO_ROOT / "data" / "annotations" / "corrections.csr.npz"))
        harness_p = Path(getattr(self, "harness_path", _resolve_default_harness()))
        return ann_p, corr_p, harness_p

    def _compute_annotations_mastery(
        self,
        rows: List[Dict[str, Any]],
        corr_npz: Path,
        model_path: str,
    ) -> Tuple[Dict[int, Dict[str, Any]], bool, int]:
        """Compute champion mastery P(X) on CPU EP only (zero GPU contention)."""
        if not corr_npz.is_file():
            return {}, False, 0
        try:
            import numpy as np
            with np.load(corr_npz, allow_pickle=False) as d:
                n = int(np.asarray(d["z"]).shape[0])
                if n <= 0:
                    return {}, False, 0
                g_all = np.asarray(d["globals"], dtype=np.float32)
                e_all = np.asarray(d["entities"], dtype=np.float32)
                eo = np.asarray(d["entity_offsets"], dtype=np.int64)
                a_all = np.asarray(d["actions"], dtype=np.float32)
                ao = np.asarray(d["action_offsets"], dtype=np.int64)
                h_all = np.asarray(d["histories"], dtype=np.float32) if "histories" in d else np.zeros((0, 24), dtype=np.float32)
                ho = np.asarray(d["history_offsets"], dtype=np.int64) if "history_offsets" in d else np.zeros((n + 1,), dtype=np.int64)
                ta = np.asarray(d["action_idx"], dtype=np.int64)
        except Exception:
            return {}, False, 0

        mp = Path(model_path) if model_path else (REPO_ROOT / _resolve_default_model())
        if not mp.is_absolute():
            mp = REPO_ROOT / mp
        if not mp.is_file():
            return {}, False, n

        try:
            import numpy as np
            import onnxruntime as ort
            sess = ort.InferenceSession(str(mp), providers=["CPUExecutionProvider"])
            in_names = {inp.name for inp in sess.get_inputs()}
            in_shapes = {inp.name: inp.shape for inp in sess.get_inputs()}
            out_scores: Dict[int, Dict[str, Any]] = {}
            g_dim = int(in_shapes["global"][-1]) if "global" in in_shapes and isinstance(in_shapes["global"][-1], int) else g_all.shape[1]
            e_dim = int(in_shapes["entities"][-1]) if "entities" in in_shapes and isinstance(in_shapes["entities"][-1], int) else e_all.shape[1]
            a_dim = int(in_shapes["actions"][-1]) if "actions" in in_shapes and isinstance(in_shapes["actions"][-1], int) else a_all.shape[1]
            for i in range(n):
                g_row = np.zeros((1, g_dim), dtype=np.float32)
                gw = min(g_dim, g_all.shape[1])
                g_row[0, :gw] = g_all[i, :gw]

                e0, e1 = int(eo[i]), int(eo[i + 1])
                ne = max(1, e1 - e0)
                e_row = np.zeros((1, ne, e_dim), dtype=np.float32)
                em_row = np.zeros((1, ne), dtype=np.bool_)
                if e1 > e0:
                    ew = min(e_dim, e_all.shape[1])
                    e_row[0, : e1 - e0, :ew] = e_all[e0:e1, :ew]
                    em_row[0, : e1 - e0] = True

                a0, a1 = int(ao[i]), int(ao[i + 1])
                na = max(1, a1 - a0)
                a_row = np.zeros((1, na, a_dim), dtype=np.float32)
                am_row = np.zeros((1, na), dtype=np.bool_)
                if a1 > a0:
                    aw = min(a_dim, a_all.shape[1])
                    a_row[0, : a1 - a0, :aw] = a_all[a0:a1, :aw]
                    am_row[0, : a1 - a0] = True

                feed: Dict[str, Any] = {
                    "global": g_row,
                    "entities": e_row,
                    "entity_mask": em_row,
                    "actions": a_row,
                    "action_mask": am_row,
                }
                if "history" in in_names:
                    h0, h1 = int(ho[i]), int(ho[i + 1])
                    nh = max(1, min(16, h1 - h0))
                    h_row = np.zeros((1, nh, 24), dtype=np.float32)
                    hm_row = np.zeros((1, nh), dtype=np.bool_)
                    if h1 > h0:
                        seg = h_all[h0:h1][-16:]
                        hw = min(24, seg.shape[1])
                        h_row[0, : seg.shape[0], :hw] = seg[:, :hw]
                        hm_row[0, : seg.shape[0]] = True
                    feed["history"] = h_row
                    feed["history_mask"] = hm_row
                if "entity_text_emb" in in_names:
                    et_dim = int(in_shapes["entity_text_emb"][-1]) if isinstance(in_shapes["entity_text_emb"][-1], int) else 64
                    feed["entity_text_emb"] = np.zeros((1, ne, et_dim), dtype=np.float32)
                if "action_text_emb" in in_names:
                    at_dim = int(in_shapes["action_text_emb"][-1]) if isinstance(in_shapes["action_text_emb"][-1], int) else 64
                    feed["action_text_emb"] = np.zeros((1, na, at_dim), dtype=np.float32)

                logits = np.asarray(sess.run(None, feed)[0], dtype=np.float64).reshape(-1)
                valid_na = min(max(1, a1 - a0), logits.shape[0])
                lv = logits[:valid_na]
                lv_shift = lv - float(np.max(lv))
                ex = np.exp(np.clip(lv_shift, -50.0, 50.0))
                probs = ex / max(1e-12, float(np.sum(ex)))
                t_idx = int(ta[i])
                p_x = float(probs[t_idx]) if 0 <= t_idx < probs.shape[0] else 0.0
                top1_i = int(np.argmax(probs))
                out_scores[i] = {
                    "mastery_prob": round(p_x, 4),
                    "model_top1_idx": top1_i,
                    "model_top1_prob": round(float(probs[top1_i]), 4),
                }
            return out_scores, True, n
        except Exception:
            return {}, False, n

    def get_annotations_snapshot(self) -> Dict[str, Any]:
        import yrp_to_shard
        ann_p, corr_p, _ = self._annotations_paths()
        rows = yrp_to_shard.load_annotations(ann_p)
        with self._lock:
            model_path = str(self.cfg.get("model", ygo_tui.DEFAULT_MODEL) or ygo_tui.DEFAULT_MODEL)
        scores, mastery_ok, valid_n = self._compute_annotations_mastery(rows, corr_p, model_path)
        enriched: List[Dict[str, Any]] = []
        valid_cursor = 0
        for r in rows:
            item = dict(r)
            if valid_cursor < valid_n and valid_cursor in scores:
                item.update(scores[valid_cursor])
            else:
                item.setdefault("mastery_prob", None)
                item.setdefault("model_top1_idx", None)
                item.setdefault("model_top1_prob", None)
            # Only advance when shard row count matches or scores exist
            if valid_n == len(rows):
                valid_cursor += 1
            enriched.append(item)
        updated_at = ""
        if corr_p.is_file():
            updated_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(corr_p.stat().st_mtime))
        return {
            "ok": True,
            "annotations": enriched,
            "summary": {
                "total": len(rows),
                "valid_samples": valid_n,
                "updated_at": updated_at,
                "shard_path": str(corr_p),
                "model_path": model_path,
                "mastery_available": bool(mastery_ok),
            },
        }

    def add_annotation(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        import yrp_to_shard
        raw_src = str(body.get("source_replay", "") or "").strip()
        if not raw_src:
            return 400, {"ok": False, "error": "缺少 source_replay 参数"}
        allowed_dirs = self._allowed_replay_dirs()
        y_path, err = _validate_whitelisted_path(raw_src, allowed_dirs, (".yrp", ".yrp2", ".yrp3d"))
        if y_path is None:
            return 400, {"ok": False, "error": f"录像路径非法: {err}"}
        if not _safe_is_file(y_path):
            return 404, {"ok": False, "error": f"录像文件不存在: {y_path.name}"}
        try:
            step = int(body["step"])
            target_idx = int(body["target_action_idx"])
        except Exception:
            return 400, {"ok": False, "error": "step 与 target_action_idx 必须为整数"}
        if step < 0 or target_idx < 0:
            return 400, {"ok": False, "error": "step 与 target_action_idx 必须 >= 0"}

        ann_p, corr_p, harness_p = self._annotations_paths()
        with self._lock:
            model_path = str(self.cfg.get("model", ygo_tui.DEFAULT_MODEL) or ygo_tui.DEFAULT_MODEL)
        try:
            rec = yrp_to_shard.save_annotation(
                {
                    "source_replay": str(y_path),
                    "step": step,
                    "player": int(body.get("player", 0)) & 1,
                    "decision_type": str(body.get("decision_type", "IdleCmd") or "IdleCmd"),
                    "orig_action_idx": int(body.get("orig_action_idx", -1)),
                    "orig_label": str(body.get("orig_label", "") or ""),
                    "target_action_idx": target_idx,
                    "target_label": str(body.get("target_label", "") or ""),
                    "note": str(body.get("note", "") or ""),
                },
                jsonl_path=ann_p,
            )
            rebuild = yrp_to_shard.rebuild_corrections_shard(
                jsonl_path=ann_p,
                out_csr_npz=corr_p,
                harness=harness_p,
                model=Path(model_path) if model_path else None,
            )
            return 200, {"ok": True, "annotation": rec, "rebuild": rebuild}
        except Exception as exc:
            return 500, {"ok": False, "error": f"写入纠错失败: {exc}"}

    def delete_annotation_api(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        import yrp_to_shard
        ann_id = str(body.get("id", "") or "").strip()
        if not ann_id:
            return 400, {"ok": False, "error": "缺少 id 参数"}
        ann_p, corr_p, harness_p = self._annotations_paths()
        with self._lock:
            model_path = str(self.cfg.get("model", ygo_tui.DEFAULT_MODEL) or ygo_tui.DEFAULT_MODEL)
        ok = yrp_to_shard.delete_annotation(ann_id, jsonl_path=ann_p)
        if not ok:
            return 404, {"ok": False, "error": f"未找到错题 id: {ann_id}"}
        rebuild = yrp_to_shard.rebuild_corrections_shard(
            jsonl_path=ann_p,
            out_csr_npz=corr_p,
            harness=harness_p,
            model=Path(model_path) if model_path else None,
        )
        return 200, {"ok": True, "deleted": True, "id": ann_id, "rebuild": rebuild}

    def rebuild_annotations_api(self) -> Tuple[int, Dict[str, Any]]:
        import yrp_to_shard
        ann_p, corr_p, harness_p = self._annotations_paths()
        with self._lock:
            model_path = str(self.cfg.get("model", ygo_tui.DEFAULT_MODEL) or ygo_tui.DEFAULT_MODEL)
        rebuild = yrp_to_shard.rebuild_corrections_shard(
            jsonl_path=ann_p,
            out_csr_npz=corr_p,
            harness=harness_p,
            model=Path(model_path) if model_path else None,
        )
        snap = self.get_annotations_snapshot()
        snap["rebuild"] = rebuild
        return 200, snap

    def get_mcp_config_snapshot(self) -> Dict[str, Any]:
        snippet = ygo_tui.build_mcp_config_snippet()
        return {
            "ok": True,
            "snippet": snippet,
            "snippet_json": json.dumps(snippet, ensure_ascii=False, indent=2),
            "targets": _probe_local_mcp_configs(),
        }


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN" data-mode="dark" data-theme="blue-eyes">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ygo-duel-ai 本地控制台</title>
<style>
  /* =========================================================
     Material You (M3 Expressive) — Compact Desktop Design System
     Pure CSS Variables · Zero External Deps · Offline Ready
     ========================================================= */
  :root {
    --md-ease: cubic-bezier(0.2, 0, 0, 1);
    --md-spring: cubic-bezier(0.34, 1.36, 0.64, 1);
    --md-radius-xs: 8px;
    --md-radius-sm: 12px;
    --md-radius-md: 18px;
    --md-radius-lg: 24px;
    --md-radius-pill: 999px;
    --md-ok: #4ade80;
    --md-warn: #fbbf24;
    --md-err: #fb7185;
  }

  /* ---- Dark Mode Surface Tones (Default) ---- */
  html[data-mode="dark"] {
    color-scheme: dark;
    --md-surface: #0e1116;
    --md-surface-dim: #0a0d12;
    --md-surface-container-low: #141922;
    --md-surface-container: #1a202b;
    --md-surface-container-high: #222936;
    --md-surface-container-highest: #2c3545;
    --md-on-surface: #e8ecf4;
    --md-on-surface-variant: #9aa6bc;
    --md-outline: #4b566b;
    --md-outline-variant: rgba(148, 163, 194, 0.16);
    --md-glass: rgba(16, 21, 29, 0.78);
    --md-shadow-sm: 0 2px 8px rgba(0, 0, 0, 0.28);
    --md-shadow-md: 0 8px 28px rgba(0, 0, 0, 0.36);
    --md-shadow-lg: 0 18px 48px rgba(0, 0, 0, 0.5);
    --md-ok: #4edea3;
    --md-ok-container: rgba(16, 185, 129, 0.16);
    --md-on-ok-container: #7cf0c0;
    --md-warn: #fbbf24;
    --md-warn-container: rgba(245, 158, 11, 0.16);
    --md-on-warn-container: #fde68a;
    --md-err: #ff8a9e;
    --md-err-container: rgba(244, 63, 94, 0.18);
    --md-on-err-container: #ffb4c0;
    --md-scrim: rgba(4, 7, 12, 0.62);
    --md-code-bg: #0b0e14;
    --md-hover-tint: rgba(255, 255, 255, 0.045);
    --md-glass-hi: rgba(255, 255, 255, 0.075);
    --md-card-bg: color-mix(in srgb, var(--md-surface-container-low) 78%, transparent);
    --md-pill-bg: color-mix(in srgb, var(--md-surface-container-low) 74%, transparent);
    --md-tabs-bg: color-mix(in srgb, var(--md-surface-container) 78%, transparent);
    --md-orb-op: 0.92;
    --md-motif-op: 0.14;
    --md-noise-op: 0.032;
  }

  /* ---- Light Mode Surface Tones ---- */
  html[data-mode="light"] {
    color-scheme: light;
    --md-surface: #f5f7fb;
    --md-surface-dim: #ebeff6;
    --md-surface-container-low: #ffffff;
    --md-surface-container: #eef2f8;
    --md-surface-container-high: #e4e9f2;
    --md-surface-container-highest: #d9e0ec;
    --md-on-surface: #171c26;
    --md-on-surface-variant: #556074;
    --md-outline: #79849a;
    --md-outline-variant: rgba(23, 28, 38, 0.11);
    --md-glass: rgba(248, 250, 253, 0.82);
    --md-shadow-sm: 0 2px 10px rgba(20, 30, 55, 0.06);
    --md-shadow-md: 0 8px 24px rgba(20, 30, 55, 0.10);
    --md-shadow-lg: 0 20px 50px rgba(20, 30, 55, 0.18);
    --md-ok: #0d9468;
    --md-ok-container: rgba(16, 185, 129, 0.14);
    --md-on-ok-container: #065f46;
    --md-warn: #b45309;
    --md-warn-container: rgba(245, 158, 11, 0.16);
    --md-on-warn-container: #78350f;
    --md-err: #be123c;
    --md-err-container: rgba(244, 63, 94, 0.12);
    --md-on-err-container: #881337;
    --md-scrim: rgba(15, 23, 42, 0.34);
    --md-code-bg: #eef2f7;
    --md-hover-tint: rgba(23, 28, 38, 0.04);
    --md-glass-hi: rgba(255, 255, 255, 0.72);
    --md-card-bg: color-mix(in srgb, var(--md-surface-container-low) 76%, transparent);
    --md-pill-bg: color-mix(in srgb, var(--md-surface-container-low) 72%, transparent);
    --md-tabs-bg: color-mix(in srgb, var(--md-surface-container) 76%, transparent);
    --md-orb-op: 0.85;
    --md-motif-op: 0.11;
    --md-noise-op: 0.022;
  }

  /* ---- 5 Archetype Theme Palettes (Dark & Light tuned) ---- */
  /* 1. 青眼 (Blue-Eyes) — Ice Cobalt */
  html[data-theme="blue-eyes"][data-mode="dark"] {
    --md-primary: #8cc8ff;
    --md-on-primary: #00315b;
    --md-primary-container: #154572;
    --md-on-primary-container: #d1e7ff;
    --md-secondary-container: #1f334a;
    --md-on-secondary-container: #cde2fa;
    --md-accent-2: #6ae6e6;
    --md-glow-1: rgba(56, 165, 255, 0.20);
    --md-glow-2: rgba(106, 230, 230, 0.12);
  }
  html[data-theme="blue-eyes"][data-mode="light"] {
    --md-primary: #1565c0;
    --md-on-primary: #ffffff;
    --md-primary-container: #d5e6ff;
    --md-on-primary-container: #073164;
    --md-secondary-container: #e2ecf8;
    --md-on-secondary-container: #1d3557;
    --md-accent-2: #0284c7;
    --md-glow-1: rgba(37, 132, 235, 0.14);
    --md-glow-2: rgba(56, 189, 248, 0.10);
  }

  /* 2. 炎王 (Fire King) — Blazing Amber */
  html[data-theme="fire-king"][data-mode="dark"] {
    --md-primary: #ffb77c;
    --md-on-primary: #4e2200;
    --md-primary-container: #6a3207;
    --md-on-primary-container: #ffdcc2;
    --md-secondary-container: #3d281c;
    --md-on-secondary-container: #ffd9be;
    --md-accent-2: #ff7b54;
    --md-glow-1: rgba(255, 138, 61, 0.20);
    --md-glow-2: rgba(255, 92, 56, 0.12);
  }
  html[data-theme="fire-king"][data-mode="light"] {
    --md-primary: #c25100;
    --md-on-primary: #ffffff;
    --md-primary-container: #ffe1cc;
    --md-on-primary-container: #4a1c00;
    --md-secondary-container: #f9e8dc;
    --md-on-secondary-container: #4f2a13;
    --md-accent-2: #ea580c;
    --md-glow-1: rgba(234, 88, 12, 0.13);
    --md-glow-2: rgba(251, 146, 60, 0.11);
  }

  /* 3. 黑魔导 (Dark Magician) — Millennium Violet & Gold */
  html[data-theme="dark-magician"][data-mode="dark"] {
    --md-primary: #d0bcff;
    --md-on-primary: #341678;
    --md-primary-container: #4d2f99;
    --md-on-primary-container: #eaddff;
    --md-secondary-container: #312648;
    --md-on-secondary-container: #e3d6fb;
    --md-accent-2: #f6c967;
    --md-glow-1: rgba(168, 120, 255, 0.21);
    --md-glow-2: rgba(246, 201, 103, 0.11);
  }
  html[data-theme="dark-magician"][data-mode="light"] {
    --md-primary: #673ab7;
    --md-on-primary: #ffffff;
    --md-primary-container: #e9ddff;
    --md-on-primary-container: #2c0f66;
    --md-secondary-container: #efe8fb;
    --md-on-secondary-container: #3d2a5c;
    --md-accent-2: #b8860b;
    --md-glow-1: rgba(124, 58, 237, 0.13);
    --md-glow-2: rgba(234, 179, 8, 0.10);
  }

  /* 4. 巳剑 (Mitsurugi) — Jade Bamboo */
  html[data-theme="mitsurugi"][data-mode="dark"] {
    --md-primary: #6ce3c4;
    --md-on-primary: #00382d;
    --md-primary-container: #0b5142;
    --md-on-primary-container: #a8f8e0;
    --md-secondary-container: #1b3430;
    --md-on-secondary-container: #c5efe3;
    --md-accent-2: #9de58a;
    --md-glow-1: rgba(45, 212, 171, 0.19);
    --md-glow-2: rgba(134, 239, 172, 0.10);
  }
  html[data-theme="mitsurugi"][data-mode="light"] {
    --md-primary: #007965;
    --md-on-primary: #ffffff;
    --md-primary-container: #bff2e4;
    --md-on-primary-container: #003329;
    --md-secondary-container: #e0f2ed;
    --md-on-secondary-container: #17443a;
    --md-accent-2: #15803d;
    --md-glow-1: rgba(16, 185, 129, 0.13);
    --md-glow-2: rgba(52, 211, 153, 0.10);
  }

  /* 5. 雷火 (Ryzeal) — Plasma Crimson */
  html[data-theme="ryzeal"][data-mode="dark"] {
    --md-primary: #ff9ab2;
    --md-on-primary: #590021;
    --md-primary-container: #7c183c;
    --md-on-primary-container: #ffd9e2;
    --md-secondary-container: #3e2230;
    --md-on-secondary-container: #ffd7e1;
    --md-accent-2: #75c6ff;
    --md-glow-1: rgba(244, 63, 94, 0.19);
    --md-glow-2: rgba(56, 189, 248, 0.12);
  }
  html[data-theme="ryzeal"][data-mode="light"] {
    --md-primary: #be123c;
    --md-on-primary: #ffffff;
    --md-primary-container: #ffd9e2;
    --md-on-primary-container: #4d001b;
    --md-secondary-container: #f9e4ea;
    --md-on-secondary-container: #511e2d;
    --md-accent-2: #0284c7;
    --md-glow-1: rgba(225, 29, 72, 0.12);
    --md-glow-2: rgba(14, 165, 233, 0.09);
  }

  * { box-sizing: border-box; }
  html, body { min-height: 100%; }
  body {
    margin: 0;
    font-family: "Segoe UI Variable Text", "Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei", system-ui, -apple-system, sans-serif;
    background: var(--md-surface);
    color: var(--md-on-surface);
    font-size: 13.5px;
    line-height: 1.45;
    position: relative;
    overflow-x: hidden;
    transition: background-color .35s var(--md-ease), color .28s var(--md-ease);
  }

  /* =========================================================
     Layer 1 + 2: Animated Aurora Orbs + Film Grain + 5 Archetype Motifs
     ========================================================= */
  .bg-stage {
    position: fixed;
    inset: 0;
    z-index: 0;
    overflow: hidden;
    pointer-events: none;
  }
  .bg-orbs {
    position: absolute;
    inset: 0;
    opacity: var(--md-orb-op);
    transition: opacity .35s var(--md-ease);
  }
  .orb {
    position: absolute;
    border-radius: 50%;
    filter: blur(82px);
    will-change: transform;
    transition: background .55s var(--md-ease);
  }
  .orb-1 {
    width: 58vw;
    height: 58vw;
    max-width: 780px;
    max-height: 780px;
    top: -22vh;
    left: -12vw;
    background: radial-gradient(circle, var(--md-glow-1) 0%, color-mix(in srgb, var(--md-primary) 24%, transparent) 38%, transparent 72%);
    animation: orbFloat1 22s ease-in-out infinite alternate;
  }
  .orb-2 {
    width: 52vw;
    height: 52vw;
    max-width: 700px;
    max-height: 700px;
    top: -10vh;
    right: -14vw;
    background: radial-gradient(circle, var(--md-glow-2) 0%, color-mix(in srgb, var(--md-accent-2) 22%, transparent) 40%, transparent 72%);
    animation: orbFloat2 26s ease-in-out infinite alternate;
  }
  .orb-3 {
    width: 48vw;
    height: 48vw;
    max-width: 640px;
    max-height: 640px;
    bottom: -24vh;
    left: 28vw;
    background: radial-gradient(circle, color-mix(in srgb, var(--md-primary) 16%, transparent) 0%, color-mix(in srgb, var(--md-accent-2) 10%, transparent) 45%, transparent 74%);
    animation: orbFloat3 30s ease-in-out infinite alternate;
  }
  @keyframes orbFloat1 {
    0%   { transform: translate3d(0, 0, 0) scale(1); }
    50%  { transform: translate3d(7vw, 6vh, 0) scale(1.08); }
    100% { transform: translate3d(3vw, 14vh, 0) scale(0.96); }
  }
  @keyframes orbFloat2 {
    0%   { transform: translate3d(0, 0, 0) scale(1.02); }
    50%  { transform: translate3d(-8vw, 9vh, 0) scale(0.94); }
    100% { transform: translate3d(-4vw, 18vh, 0) scale(1.1); }
  }
  @keyframes orbFloat3 {
    0%   { transform: translate3d(0, 0, 0) scale(0.95); }
    50%  { transform: translate3d(-6vw, -8vh, 0) scale(1.08); }
    100% { transform: translate3d(8vw, -4vh, 0) scale(1.0); }
  }

  .bg-noise {
    position: absolute;
    inset: 0;
    opacity: var(--md-noise-op);
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='180' height='180'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.82' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");
    background-repeat: repeat;
    mix-blend-mode: overlay;
  }

  .bg-motifs {
    position: absolute;
    inset: 0;
    color: var(--md-primary);
    -webkit-mask-image: radial-gradient(ellipse 92% 88% at 50% 42%, #000 32%, rgba(0,0,0,0.45) 70%, transparent 100%);
    mask-image: radial-gradient(ellipse 92% 88% at 50% 42%, #000 32%, rgba(0,0,0,0.45) 70%, transparent 100%);
  }
  .motif {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    opacity: 0;
    transform: scale(1.02);
    transition: opacity .55s var(--md-ease), transform .7s var(--md-ease);
  }
  html[data-theme="blue-eyes"] .motif-blue-eyes,
  html[data-theme="fire-king"] .motif-fire-king,
  html[data-theme="dark-magician"] .motif-dark-magician,
  html[data-theme="mitsurugi"] .motif-mitsurugi,
  html[data-theme="ryzeal"] .motif-ryzeal {
    opacity: var(--md-motif-op);
    transform: scale(1);
  }

  /* Motif animations (gentle GPU transforms) */
  .spin-slow {
    transform-origin: center;
    transform-box: fill-box;
    animation: spinCW 96s linear infinite;
  }
  .spin-rev {
    transform-origin: center;
    transform-box: fill-box;
    animation: spinCCW 76s linear infinite;
  }
  .breathe-ring {
    transform-origin: center;
    transform-box: fill-box;
    animation: breatheRing 9s ease-in-out infinite;
  }
  .ember {
    animation: emberRise 10s ease-in-out infinite;
    opacity: 0;
  }
  .ember.e2 { animation-duration: 13s; animation-delay: -3s; }
  .ember.e3 { animation-duration: 11s; animation-delay: -6s; }
  .ember.e4 { animation-duration: 15s; animation-delay: -8s; }
  .ember.e5 { animation-duration: 12s; animation-delay: -2s; }
  .ember.e6 { animation-duration: 14s; animation-delay: -5s; }
  .pulse-node {
    animation: nodePulse 4.5s ease-in-out infinite;
  }
  .pulse-node.p2 { animation-delay: -1.5s; }
  .pulse-node.p3 { animation-delay: -3s; }
  @keyframes spinCW { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
  @keyframes spinCCW { from { transform: rotate(360deg); } to { transform: rotate(0deg); } }
  @keyframes breatheRing {
    0%, 100% { transform: scale(0.96); opacity: 0.55; }
    50%      { transform: scale(1.05); opacity: 0.95; }
  }
  @keyframes emberRise {
    0%   { transform: translateY(36px) scale(0.7); opacity: 0; }
    20%  { opacity: 0.85; }
    80%  { opacity: 0.45; }
    100% { transform: translateY(-130px) scale(1.15); opacity: 0; }
  }
  @keyframes nodePulse {
    0%, 100% { opacity: 0.35; }
    50%      { opacity: 1; }
  }

  @media (prefers-reduced-motion: reduce) {
    .orb, .spin-slow, .spin-rev, .breathe-ring, .ember, .pulse-node, .dot.on::after, .winbar > div::after {
      animation: none !important;
    }
  }

  /* Typography helpers */
  .tabular { font-variant-numeric: tabular-nums; }
  .muted { color: var(--md-on-surface-variant); }

  /* Controls */
  button, input, select {
    font: inherit;
    color: var(--md-on-surface);
    background: var(--md-surface-container-high);
    border: 1px solid var(--md-outline-variant);
    border-radius: var(--md-radius-sm);
    padding: 7px 12px;
    outline: none;
    transition:
      background-color .2s var(--md-ease),
      border-color .2s var(--md-ease),
      color .2s var(--md-ease),
      transform .14s var(--md-spring),
      box-shadow .2s var(--md-ease);
  }
  input:focus, select:focus {
    border-color: var(--md-primary);
    box-shadow: 0 0 0 3px color-mix(in srgb, var(--md-primary) 22%, transparent);
  }
  select option {
    background: var(--md-surface-container-high);
    color: var(--md-on-surface);
  }
  button {
    cursor: pointer;
    border-radius: var(--md-radius-pill);
    font-weight: 500;
    padding: 7px 14px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    user-select: none;
  }
  button:hover:not(:disabled) {
    background: var(--md-surface-container-highest);
    border-color: color-mix(in srgb, var(--md-primary) 45%, var(--md-outline-variant));
    box-shadow: var(--md-shadow-sm);
  }
  button:active:not(:disabled) {
    transform: scale(0.965);
  }
  button.primary {
    background: var(--md-primary);
    color: var(--md-on-primary);
    border-color: transparent;
    font-weight: 600;
  }
  button.primary:hover:not(:disabled) {
    filter: brightness(1.07);
    box-shadow: 0 4px 16px color-mix(in srgb, var(--md-primary) 34%, transparent);
  }
  button.tonal {
    background: var(--md-secondary-container);
    color: var(--md-on-secondary-container);
    border-color: transparent;
  }
  button.tonal:hover:not(:disabled) {
    background: var(--md-primary-container);
    color: var(--md-on-primary-container);
  }
  button.danger {
    background: var(--md-err-container);
    color: var(--md-on-err-container);
    border-color: color-mix(in srgb, var(--md-err) 35%, transparent);
    font-weight: 600;
  }
  button.danger:hover:not(:disabled) {
    background: color-mix(in srgb, var(--md-err) 28%, transparent);
  }
  button.success {
    background: var(--md-ok-container);
    color: var(--md-on-ok-container);
    border-color: color-mix(in srgb, var(--md-ok) 38%, transparent);
    font-weight: 600;
  }
  button.success:hover:not(:disabled) {
    background: color-mix(in srgb, var(--md-ok) 28%, transparent);
    box-shadow: 0 4px 14px color-mix(in srgb, var(--md-ok) 22%, transparent);
  }
  button.small { padding: 4px 11px; font-size: 12px; }
  button:disabled { opacity: 0.42; cursor: not-allowed; }
  input[type="checkbox"] {
    accent-color: var(--md-primary);
    width: 15px;
    height: 15px;
    margin: 0;
    cursor: pointer;
  }

  /* Glass Sticky Topbar */
  .topbar {
    position: sticky;
    top: 0;
    z-index: 30;
    background: var(--md-glass);
    backdrop-filter: blur(16px) saturate(145%);
    -webkit-backdrop-filter: blur(16px) saturate(145%);
    border-bottom: 1px solid var(--md-outline-variant);
    padding: 10px 18px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    transition: background-color .3s var(--md-ease), border-color .3s var(--md-ease);
  }
  .brand {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-weight: 700;
    font-size: 15.5px;
    letter-spacing: -0.01em;
    color: var(--md-on-surface);
    margin-right: 4px;
  }
  .brand-gem {
    width: 24px;
    height: 24px;
    border-radius: 9px;
    background: linear-gradient(135deg, var(--md-primary), var(--md-accent-2));
    color: var(--md-on-primary);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 13px;
    font-weight: 800;
    box-shadow: 0 4px 12px color-mix(in srgb, var(--md-primary) 35%, transparent);
    transition: background .35s var(--md-ease), box-shadow .35s var(--md-ease), transform .25s var(--md-spring);
  }
  .brand:hover .brand-gem { transform: rotate(12deg) scale(1.06); }

  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--md-pill-bg);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid var(--md-outline-variant);
    box-shadow: inset 0 1px 0 var(--md-glass-hi);
    border-radius: var(--md-radius-pill);
    padding: 4px 11px;
    font-size: 12px;
    color: var(--md-on-surface);
    transition: background-color .25s var(--md-ease), border-color .25s var(--md-ease);
  }
  .pill select {
    background: transparent;
    border: none;
    padding: 0 2px;
    font-size: 12px;
    font-weight: 600;
    color: var(--md-primary);
    cursor: pointer;
    box-shadow: none;
  }

  /* Animated Status Dot */
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--md-err);
    display: inline-block;
    position: relative;
    flex-shrink: 0;
  }
  .dot.on {
    background: var(--md-ok);
    box-shadow: 0 0 0 3px color-mix(in srgb, var(--md-ok) 25%, transparent);
  }
  .dot.on::after {
    content: "";
    position: absolute;
    inset: -3px;
    border-radius: 50%;
    border: 2px solid var(--md-ok);
    animation: pulseRing 2.1s ease-out infinite;
    opacity: 0;
  }
  .dot.warn { background: var(--md-warn); }
  @keyframes pulseRing {
    0% { transform: scale(0.8); opacity: 0.7; }
    75%, 100% { transform: scale(1.9); opacity: 0; }
  }

  /* M3 Theme Swatch Bar & Mode Toggle */
  .theme-bar {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 6px;
    border-radius: var(--md-radius-pill);
    background: var(--md-surface-container-low);
    border: 1px solid var(--md-outline-variant);
  }
  .swatch {
    width: 18px;
    height: 18px;
    padding: 0;
    border-radius: 50%;
    border: 2px solid transparent;
    cursor: pointer;
    position: relative;
    transition: transform .18s var(--md-spring), box-shadow .2s var(--md-ease);
  }
  .swatch:hover { transform: scale(1.18); box-shadow: none; }
  .swatch.active {
    transform: scale(1.12);
    box-shadow: 0 0 0 2px var(--md-surface-container-low), 0 0 0 4px var(--md-primary);
  }
  .swatch[data-set-theme="blue-eyes"] { background: linear-gradient(135deg, #60a5fa, #38e0e0); }
  .swatch[data-set-theme="fire-king"] { background: linear-gradient(135deg, #ff9f43, #ff5e3a); }
  .swatch[data-set-theme="dark-magician"] { background: linear-gradient(135deg, #a78bfa, #f6c967); }
  .swatch[data-set-theme="mitsurugi"] { background: linear-gradient(135deg, #2dd4bf, #86efac); }
  .swatch[data-set-theme="ryzeal"] { background: linear-gradient(135deg, #fb7185, #38bdf8); }
  .mode-btn {
    padding: 4px 10px;
    font-size: 12px;
    background: var(--md-secondary-container);
    color: var(--md-on-secondary-container);
    border: none;
  }
  .mode-btn:hover:not(:disabled) {
    background: var(--md-primary-container);
    color: var(--md-on-primary-container);
  }

  /* M3 Badges / Chips */
  .badge {
    display: inline-flex;
    align-items: center;
    padding: 2px 9px;
    border-radius: var(--md-radius-pill);
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.01em;
    border: 1px solid transparent;
    transition: background-color .25s var(--md-ease), color .25s var(--md-ease);
  }
  .badge.ok { background: var(--md-ok-container); color: var(--md-on-ok-container); }
  .badge.warn { background: var(--md-warn-container); color: var(--md-on-warn-container); }
  .badge.err { background: var(--md-err-container); color: var(--md-on-err-container); }
  .badge.info { background: var(--md-primary-container); color: var(--md-on-primary-container); }

  .spacer { flex: 1; }

  /* Floating Pill Navigation with Sliding Indicator */
  .nav-outer {
    position: relative;
    z-index: 10;
    max-width: 1320px;
    margin: 14px auto 0;
    padding: 0 18px;
  }
  .tabs {
    position: relative;
    display: inline-flex;
    align-items: center;
    gap: 2px;
    padding: 4px;
    border-radius: var(--md-radius-pill);
    background: var(--md-tabs-bg);
    backdrop-filter: blur(14px) saturate(135%);
    -webkit-backdrop-filter: blur(14px) saturate(135%);
    border: 1px solid var(--md-outline-variant);
    box-shadow: var(--md-shadow-sm), inset 0 1px 0 var(--md-glass-hi);
  }
  .tab-indicator {
    position: absolute;
    top: 4px;
    bottom: 4px;
    left: 0;
    width: 0;
    border-radius: var(--md-radius-pill);
    background: var(--md-primary-container);
    box-shadow: 0 2px 10px color-mix(in srgb, var(--md-primary) 20%, transparent);
    transition: transform .3s var(--md-spring), width .28s var(--md-ease), background-color .3s var(--md-ease);
    pointer-events: none;
    z-index: 0;
  }
  .tab {
    position: relative;
    z-index: 1;
    padding: 7px 16px;
    border: none;
    border-radius: var(--md-radius-pill);
    color: var(--md-on-surface-variant);
    background: transparent;
    font-weight: 500;
    font-size: 13px;
    transition: color .2s var(--md-ease), transform .14s var(--md-spring);
  }
  .tab:hover:not(:disabled) {
    background: transparent;
    border: none;
    box-shadow: none;
    color: var(--md-on-surface);
  }
  .tab.active {
    color: var(--md-on-primary-container);
    font-weight: 600;
  }

  /* Layout & Animated Panes */
  .wrap {
    position: relative;
    z-index: 2;
    max-width: 1320px;
    margin: 0 auto;
    padding: 14px 18px 34px;
  }
  .pane { display: none; }
  .pane.active {
    display: block;
    animation: paneEnter .28s var(--md-ease);
  }
  @keyframes paneEnter {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
  }

  .grid { display: grid; gap: 14px; }
  .grid-2 { grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); }
  .grid-4 { grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); }

  /* Layer 3: Frosted Tonal Glass M3 Cards */
  .card {
    background: var(--md-card-bg);
    backdrop-filter: blur(14px) saturate(138%);
    -webkit-backdrop-filter: blur(14px) saturate(138%);
    border: 1px solid var(--md-outline-variant);
    border-radius: var(--md-radius-lg);
    padding: 16px 18px;
    box-shadow: var(--md-shadow-sm), inset 0 1px 0 var(--md-glass-hi);
    transition:
      background-color .3s var(--md-ease),
      border-color .22s var(--md-ease),
      transform .22s var(--md-spring),
      box-shadow .22s var(--md-ease);
  }
  .kpi-card {
    position: relative;
    overflow: hidden;
  }
  .kpi-card::after {
    content: "";
    position: absolute;
    inset: 0;
    background: radial-gradient(120% 80% at 100% 0%, color-mix(in srgb, var(--md-primary) 9%, transparent), transparent 55%);
    pointer-events: none;
  }
  .kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: var(--md-shadow-md);
    border-color: color-mix(in srgb, var(--md-primary) 32%, var(--md-outline-variant));
  }
  .card h3 {
    margin: 0 0 11px;
    font-size: 14px;
    font-weight: 700;
    color: var(--md-primary);
    display: flex;
    align-items: center;
    gap: 8px;
    transition: color .28s var(--md-ease);
  }
  .card h4 {
    margin: 14px 0 8px;
    font-size: 13px;
    color: var(--md-on-surface-variant);
  }
  .kpi-label {
    font-size: 12px;
    font-weight: 500;
    color: var(--md-on-surface-variant);
  }
  .kpi-val {
    font-size: 22px;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin-top: 5px;
    font-variant-numeric: tabular-nums;
  }

  /* M3 Segmented Persona Bar */
  .seg-wrap {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-top: 10px;
    padding-top: 10px;
    border-top: 1px dashed var(--md-outline-variant);
  }
  .seg-label {
    font-size: 12px;
    font-weight: 600;
    color: var(--md-on-surface-variant);
  }
  .seg-bar {
    display: inline-flex;
    flex-wrap: wrap;
    padding: 3px;
    border-radius: var(--md-radius-pill);
    background: var(--md-surface-container);
    border: 1px solid var(--md-outline-variant);
    gap: 2px;
  }
  .seg-btn {
    padding: 5px 12px;
    font-size: 12px;
    border: none;
    border-radius: var(--md-radius-pill);
    background: transparent;
    color: var(--md-on-surface-variant);
    font-weight: 500;
  }
  .seg-btn:hover:not(:disabled) {
    background: var(--md-hover-tint);
    border: none;
    box-shadow: none;
    color: var(--md-on-surface);
  }
  .seg-btn.active {
    background: var(--md-primary);
    color: var(--md-on-primary);
    font-weight: 600;
    box-shadow: 0 2px 10px color-mix(in srgb, var(--md-primary) 30%, transparent);
  }

  /* Expressive Winrate Bar */
  .winbar {
    height: 10px;
    background: var(--md-surface-container-highest);
    border-radius: var(--md-radius-pill);
    overflow: hidden;
    margin-top: 9px;
    position: relative;
  }
  .winbar > div {
    height: 100%;
    border-radius: var(--md-radius-pill);
    background: linear-gradient(90deg, var(--md-primary), var(--md-accent-2));
    transition: width .42s var(--md-ease), background .35s var(--md-ease);
    position: relative;
    overflow: hidden;
  }
  .winbar > div.adv {
    background: linear-gradient(90deg, var(--md-ok), color-mix(in srgb, var(--md-accent-2) 85%, var(--md-ok)));
  }
  .winbar > div.dis {
    background: linear-gradient(90deg, var(--md-err), var(--md-warn));
  }
  .winbar > div::after {
    content: "";
    position: absolute;
    inset: 0;
    background: linear-gradient(90deg, transparent 0%, rgba(255,255,255,0.28) 50%, transparent 100%);
    transform: translateX(-100%);
    animation: sheen 3.2s ease-in-out infinite;
  }
  @keyframes sheen {
    0%, 55% { transform: translateX(-100%); }
    100% { transform: translateX(180%); }
  }

  .row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }

  /* Tables */
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td {
    text-align: left;
    padding: 9px 10px;
    border-bottom: 1px solid var(--md-outline-variant);
    font-variant-numeric: tabular-nums;
  }
  th {
    color: var(--md-on-surface-variant);
    font-weight: 600;
    font-size: 12px;
  }
  tbody tr { transition: background-color .16s var(--md-ease); }
  tbody tr:hover td { background: var(--md-hover-tint); }
  tbody tr:last-child td { border-bottom: none; }

  /* Logs & Code */
  .logs {
    font-family: "Cascadia Code", "JetBrains Mono", Consolas, monospace;
    font-size: 12px;
    color: var(--md-on-surface-variant);
    background: var(--md-code-bg);
    border: 1px solid var(--md-outline-variant);
    border-radius: var(--md-radius-md);
    padding: 10px 12px;
    max-height: 185px;
    overflow-y: auto;
    white-space: pre-wrap;
    line-height: 1.5;
  }
  .field { display: flex; flex-direction: column; gap: 5px; }
  .field label { font-size: 12px; font-weight: 500; color: var(--md-on-surface-variant); }
  pre.code {
    font-family: "Cascadia Code", "JetBrains Mono", Consolas, monospace;
    background: var(--md-code-bg);
    border: 1px solid var(--md-outline-variant);
    border-radius: var(--md-radius-md);
    padding: 12px;
    overflow-x: auto;
    font-size: 12px;
    margin: 8px 0 0;
  }

  /* Split View & List Items */
  .split { display: grid; grid-template-columns: 380px 1fr; gap: 14px; }
  @media (max-width: 920px) { .split { grid-template-columns: 1fr; } }
  .list-item {
    padding: 11px 13px;
    border: 1px solid var(--md-outline-variant);
    border-radius: var(--md-radius-md);
    margin-bottom: 8px;
    cursor: pointer;
    background: var(--md-surface-container);
    transition:
      background-color .18s var(--md-ease),
      border-color .18s var(--md-ease),
      transform .18s var(--md-spring);
  }
  .list-item:hover {
    border-color: color-mix(in srgb, var(--md-primary) 50%, var(--md-outline-variant));
    background: var(--md-surface-container-high);
    transform: translateX(2px);
  }
  .list-item.sel {
    border-color: var(--md-primary);
    background: var(--md-primary-container);
    color: var(--md-on-primary-container);
  }

  /* M3 Modal Dialog */
  .modal-bg {
    position: fixed;
    inset: 0;
    background: var(--md-scrim);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    display: none;
    align-items: center;
    justify-content: center;
    z-index: 50;
  }
  .modal-bg.open {
    display: flex;
    animation: fadeIn .18s var(--md-ease);
  }
  .modal {
    background: var(--md-surface-container-low);
    border: 1px solid var(--md-outline-variant);
    border-radius: var(--md-radius-lg);
    box-shadow: var(--md-shadow-lg);
    width: min(640px, 92vw);
    max-height: 82vh;
    overflow-y: auto;
    padding: 20px 22px;
    animation: popIn .24s var(--md-spring);
  }
  @keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
  @keyframes popIn {
    from { opacity: 0; transform: scale(0.94) translateY(8px); }
    to { opacity: 1; transform: scale(1) translateY(0); }
  }

  /* M3 Snackbar Toast */
  .toast {
    position: fixed;
    left: 50%;
    bottom: 22px;
    transform: translate(-50%, 16px) scale(0.96);
    opacity: 0;
    pointer-events: none;
    z-index: 60;
    background: var(--md-on-surface);
    color: var(--md-surface);
    border-left: 4px solid var(--md-primary);
    padding: 10px 18px;
    border-radius: var(--md-radius-md);
    box-shadow: var(--md-shadow-lg);
    font-size: 13px;
    font-weight: 500;
    transition: opacity .22s var(--md-ease), transform .26s var(--md-spring);
  }
  .toast.show {
    opacity: 1;
    transform: translate(-50%, 0) scale(1);
  }

  /* Auth Lock Overlay */
  .auth-overlay {
    position: fixed;
    inset: 0;
    z-index: 80;
    display: none;
    align-items: center;
    justify-content: center;
    padding: 18px;
    background: var(--md-scrim);
    backdrop-filter: blur(18px) saturate(140%);
    -webkit-backdrop-filter: blur(18px) saturate(140%);
  }
  .auth-overlay.open {
    display: flex;
    animation: fadeIn .2s var(--md-ease);
  }
  .auth-card {
    width: min(400px, 100%);
    background: var(--md-surface-container-low);
    border: 1px solid var(--md-outline-variant);
    border-radius: var(--md-radius-lg);
    padding: 24px 26px;
    box-shadow: var(--md-shadow-lg);
    animation: popIn .24s var(--md-spring);
  }
  .guide-list {
    margin: 6px 0 0;
    padding-left: 18px;
    line-height: 1.7;
    color: var(--md-on-surface-variant);
  }
  .guide-list strong { color: var(--md-on-surface); }
  .invite-box {
    font-family: "Cascadia Code", "JetBrains Mono", Consolas, monospace;
    font-size: 12px;
    background: var(--md-code-bg);
    border: 1px solid var(--md-outline-variant);
    border-radius: var(--md-radius-md);
    padding: 10px 12px;
    white-space: pre-wrap;
    color: var(--md-on-surface);
    margin-top: 10px;
  }

  /* Mobile Responsive Tuning */
  @media (max-width: 720px) {
    .topbar { padding: 8px 10px; gap: 6px; }
    .brand { font-size: 14px; }
    .pill { font-size: 11px; padding: 3px 8px; }
    .nav-outer { padding: 0 10px; margin-top: 10px; }
    .tabs {
      display: flex;
      width: 100%;
      overflow-x: auto;
      scrollbar-width: none;
    }
    .tabs::-webkit-scrollbar { display: none; }
    .tab { padding: 6px 12px; font-size: 12px; white-space: nowrap; flex-shrink: 0; }
    .wrap { padding: 10px 10px 28px; }
    .card { padding: 13px 14px; border-radius: var(--md-radius-md); }
    .grid-2, .grid-4 { grid-template-columns: 1fr; }
    .kpi-val { font-size: 19px; }
    button { padding: 8px 13px; }
  }

  /* Subtle scrollbars */
  ::-webkit-scrollbar { width: 8px; height: 8px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb {
    background: color-mix(in srgb, var(--md-outline) 45%, transparent);
    border-radius: 999px;
  }
  ::-webkit-scrollbar-thumb:hover {
    background: color-mix(in srgb, var(--md-primary) 55%, transparent);
  }
</style>
</head>
<body>
<div class="bg-stage" aria-hidden="true">
  <div class="bg-orbs">
    <div class="orb orb-1"></div>
    <div class="orb orb-2"></div>
    <div class="orb orb-3"></div>
  </div>
  <div class="bg-noise"></div>
  <div class="bg-motifs">
    <!-- 1. 青眼 (Blue-Eyes): Hexagonal ice-crystal grid + slow rotating octagram star -->
    <svg class="motif motif-blue-eyes" viewBox="0 0 1440 900" preserveAspectRatio="xMidYMid slice">
      <defs>
        <pattern id="pat-be-hex" width="76" height="66" patternUnits="userSpaceOnUse">
          <path d="M19 0 L57 0 L76 33 L57 66 L19 66 L0 33 Z" fill="none" stroke="currentColor" stroke-width="0.9"/>
        </pattern>
      </defs>
      <rect width="1440" height="900" fill="url(#pat-be-hex)" opacity="0.55"/>
      <g class="spin-slow" transform="translate(1160 220)">
        <circle r="210" fill="none" stroke="currentColor" stroke-width="1.4" stroke-dasharray="10 10"/>
        <circle r="158" fill="none" stroke="currentColor" stroke-width="1"/>
        <polygon points="0,-195 36,-36 195,0 36,36 0,195 -36,36 -195,0 -36,-36" fill="none" stroke="currentColor" stroke-width="1.3"/>
        <polygon points="0,-150 22,-22 150,0 22,22 0,150 -22,22 -150,0 -22,-22" fill="none" stroke="currentColor" stroke-width="0.9" transform="rotate(45)"/>
      </g>
    </svg>

    <!-- 2. 炎王 (Fire King): Concentric solar rings + gently rising embers -->
    <svg class="motif motif-fire-king" viewBox="0 0 1440 900" preserveAspectRatio="xMidYMid slice">
      <g class="breathe-ring" transform="translate(1120 740)">
        <circle r="180" fill="none" stroke="currentColor" stroke-width="1.6"/>
        <circle r="275" fill="none" stroke="currentColor" stroke-width="1.2" stroke-dasharray="22 14"/>
        <circle r="380" fill="none" stroke="currentColor" stroke-width="0.9"/>
        <circle r="490" fill="none" stroke="currentColor" stroke-width="0.7" stroke-dasharray="6 18"/>
      </g>
      <g transform="translate(240 160)" opacity="0.55">
        <circle class="breathe-ring" r="190" fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="14 14"/>
      </g>
      <circle class="ember" cx="220" cy="780" r="3.5" fill="currentColor"/>
      <circle class="ember e2" cx="460" cy="830" r="2.6" fill="currentColor"/>
      <circle class="ember e3" cx="760" cy="800" r="3.2" fill="currentColor"/>
      <circle class="ember e4" cx="1010" cy="820" r="4" fill="currentColor"/>
      <circle class="ember e5" cx="1220" cy="770" r="2.8" fill="currentColor"/>
      <circle class="ember e6" cx="1310" cy="840" r="3.4" fill="currentColor"/>
    </svg>

    <!-- 3. 黑魔导 (Dark Magician): Counter-rotating minimalist millennium circle -->
    <svg class="motif motif-dark-magician" viewBox="0 0 1440 900" preserveAspectRatio="xMidYMid slice">
      <g transform="translate(1140 280)">
        <g class="spin-slow">
          <circle r="265" fill="none" stroke="currentColor" stroke-width="1.5"/>
          <circle r="245" fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="6 8"/>
          <polygon points="0,-242 209,121 -209,121" fill="none" stroke="currentColor" stroke-width="1.2"/>
          <polygon points="0,242 209,-121 -209,-121" fill="none" stroke="currentColor" stroke-width="1.2"/>
        </g>
        <g class="spin-rev">
          <circle r="170" fill="none" stroke="currentColor" stroke-width="1.3" stroke-dasharray="18 10"/>
          <circle r="126" fill="none" stroke="currentColor" stroke-width="0.9"/>
          <rect x="-89" y="-89" width="178" height="178" fill="none" stroke="currentColor" stroke-width="1" transform="rotate(45)"/>
        </g>
      </g>
      <g class="spin-slow" transform="translate(190 740)" opacity="0.48">
        <circle r="160" fill="none" stroke="currentColor" stroke-width="1" stroke-dasharray="8 12"/>
        <circle r="110" fill="none" stroke="currentColor" stroke-width="0.8"/>
      </g>
    </svg>

    <!-- 4. 巳剑 (Mitsurugi): Eastern lattice + graceful blade arcs -->
    <svg class="motif motif-mitsurugi" viewBox="0 0 1440 900" preserveAspectRatio="xMidYMid slice">
      <defs>
        <pattern id="pat-ms-wave" width="96" height="48" patternUnits="userSpaceOnUse">
          <path d="M0 48 A48 48 0 0 1 96 48" fill="none" stroke="currentColor" stroke-width="0.9"/>
          <path d="M-48 48 A48 48 0 0 1 48 48" fill="none" stroke="currentColor" stroke-width="0.6" opacity="0.65"/>
        </pattern>
      </defs>
      <rect width="1440" height="900" fill="url(#pat-ms-wave)" opacity="0.52"/>
      <g class="breathe-ring">
        <path d="M-80 780 Q 520 520 1520 110" fill="none" stroke="currentColor" stroke-width="2"/>
        <path d="M-40 845 Q 600 560 1540 190" fill="none" stroke="currentColor" stroke-width="1.1" stroke-dasharray="28 14"/>
      </g>
      <g transform="translate(1200 240)" opacity="0.7">
        <path d="M0 -130 L42 0 L0 130 L-42 0 Z" fill="none" stroke="currentColor" stroke-width="1.3"/>
        <path d="M0 -190 L64 0 L0 190 L-64 0 Z" fill="none" stroke="currentColor" stroke-width="0.8"/>
      </g>
    </svg>

    <!-- 5. 雷火 (Ryzeal): Precision circuit grid + pulsing plasma nodes -->
    <svg class="motif motif-ryzeal" viewBox="0 0 1440 900" preserveAspectRatio="xMidYMid slice">
      <defs>
        <pattern id="pat-rz-grid" width="80" height="80" patternUnits="userSpaceOnUse">
          <path d="M80 0 L0 0 0 80" fill="none" stroke="currentColor" stroke-width="0.7" opacity="0.55"/>
          <circle cx="0" cy="0" r="1.8" fill="currentColor" opacity="0.65"/>
        </pattern>
      </defs>
      <rect width="1440" height="900" fill="url(#pat-rz-grid)" opacity="0.65"/>
      <g fill="none" stroke="currentColor" stroke-width="1.5">
        <path d="M120 160 L340 160 L410 230 L640 230 L720 150 L980 150"/>
        <path d="M1420 620 L1180 620 L1110 550 L900 550 L820 630 L560 630"/>
        <path d="M980 150 L1080 250 L1280 250"/>
        <path d="M220 740 L440 740 L520 660 L560 630"/>
      </g>
      <g fill="currentColor">
        <circle class="pulse-node" cx="410" cy="230" r="4.5"/>
        <circle class="pulse-node p2" cx="720" cy="150" r="5"/>
        <circle class="pulse-node p3" cx="1080" cy="250" r="4.5"/>
        <circle class="pulse-node p2" cx="1110" cy="550" r="5"/>
        <circle class="pulse-node" cx="820" cy="630" r="4.5"/>
        <circle class="pulse-node p3" cx="440" cy="740" r="4.2"/>
      </g>
    </svg>
  </div>
</div>
<div class="topbar">
  <span class="brand"><span class="brand-gem">✦</span>ygo-duel-ai 控制台</span>
  <span class="pill"><span id="port-dot" class="dot"></span><span id="port-text" class="tabular">127.0.0.1:7911</span></span>
  <span class="pill">卡组 <strong id="top-deck">-</strong> <span id="top-deck-badge" class="badge info">-</span></span>
  <span class="pill">模型 <span id="top-model">-</span></span>
  <span class="pill">难度
    <select id="top-persona">
      <option value="instant">极速测试 (无延迟)</option>
      <option value="casual">休闲 (轻松娱乐)</option>
      <option value="normal" selected>进阶 (拟人推荐)</option>
      <option value="serious">认真 (高强对局)</option>
      <option value="tryhard">全力 (深度搜索)</option>
    </select>
  </span>
  <span class="pill">先后攻/猜拳 <span id="top-meta">-</span></span>
  <span class="spacer"></span>
  <div class="theme-bar" title="切换卡组主题色">
    <button type="button" class="swatch active" data-set-theme="blue-eyes" title="青眼 · 冰晶钴蓝" aria-label="青眼主题"></button>
    <button type="button" class="swatch" data-set-theme="fire-king" title="炎王 · 炽焰琥珀" aria-label="炎王主题"></button>
    <button type="button" class="swatch" data-set-theme="dark-magician" title="黑魔导 · 千年紫金" aria-label="黑魔导主题"></button>
    <button type="button" class="swatch" data-set-theme="mitsurugi" title="巳剑 · 翠玉青竹" aria-label="巳剑主题"></button>
    <button type="button" class="swatch" data-set-theme="ryzeal" title="雷火 · 电浆绯红" aria-label="雷火主题"></button>
  </div>
  <button type="button" id="btn-mode-toggle" class="mode-btn" title="切换深色 / 浅色模式">🌙 深色</button>
  <button id="btn-reload-exp" class="small tonal" title="重新扫描 MDPro3 expansions 与 data/diy_expansions">🔄 DIY <span id="exp-badge" class="badge info">0</span></button>
  <label class="pill" style="cursor:pointer"><input type="checkbox" id="chk-autowatch"> 自动守候 <span id="aw-cool" class="muted"></span></label>
  <label class="pill" style="cursor:pointer" title="手机/好友开 S# / M# / T# 新房时，AI 并发派分身自动进房（满员自动让位）"><input type="checkbox" id="chk-autofollow"> 自动追房 <span id="af-count" class="muted"></span></label>
  <button id="btn-connect" class="primary">连接</button>
  <button id="btn-disconnect" class="danger" disabled>断开</button>
</div>

<div class="nav-outer">
  <div class="tabs" id="nav-tabs">
    <div class="tab-indicator" id="tab-indicator"></div>
    <button class="tab active" data-tab="monitor">对局监控</button>
    <button class="tab" data-tab="decks">卡组池（只读）</button>
    <button class="tab" data-tab="replays">复盘回看</button>
    <button class="tab" data-tab="annotations">错题本</button>
    <button class="tab" data-tab="remote">远程联机</button>
    <button class="tab" data-tab="settings">设置与 MCP</button>
  </div>
</div>

<div class="wrap">
  <!-- Monitor Tab -->
  <div id="tab-monitor" class="pane active">
    <div id="lobby-card" class="card" style="margin-bottom:14px">
      <h3>大厅准备与热控制（不断线）</h3>
      <div class="row" style="margin-bottom:10px">
        <span class="badge info" id="bridge-state-badge">未连接</span>
        <span id="seat-info" class="muted">席位: -</span>
        <span id="ver-info" class="muted tabular">协议: -</span>
      </div>
      <div class="row" style="margin-bottom:10px">
        <button id="btn-cmd-swap" class="tonal">热切当前选中卡组</button>
        <button id="btn-cmd-obs">切观战参谋（只读）</button>
        <button id="btn-cmd-duelist">切回玩家席</button>
        <button id="btn-cmd-toggle">换座</button>
        <button id="btn-cmd-start" class="success">房主开局</button>
      </div>
      <div id="lobby-players" class="muted">等待房间玩家列表...</div>
      <div class="seg-wrap">
        <span class="seg-label">拟人难度快切</span>
        <div class="seg-bar" id="seg-persona-bar">
          <button type="button" class="seg-btn" data-persona="instant">极速</button>
          <button type="button" class="seg-btn" data-persona="casual">休闲</button>
          <button type="button" class="seg-btn active" data-persona="normal">进阶</button>
          <button type="button" class="seg-btn" data-persona="serious">认真</button>
          <button type="button" class="seg-btn" data-persona="tryhard">全力</button>
        </div>
      </div>
    </div>

    <div id="live-rl-card" class="card" style="margin-bottom:14px">
      <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:10px;gap:8px;flex-wrap:wrap">
        <div class="row" style="align-items:center;gap:10px;flex-wrap:wrap">
          <h3 style="margin:0">Live RL Loop</h3>
          <span class="badge warn" id="lrl-train-badge">训练未启动</span>
          <span class="badge info" id="lrl-stage-badge" style="display:none">-</span>
          <span class="muted tabular" id="lrl-model-meta">代数: - · hash: -</span>
        </div>
        <div class="row" style="gap:8px">
          <button id="btn-lrl-start" class="tonal">启动 24h 永续训练</button>
          <button id="btn-lrl-stop" class="small" style="display:none">优雅停止</button>
        </div>
      </div>
      <div class="grid grid-4" style="gap:10px">
        <div>
          <div class="kpi-label">录像归档 (1v1 / Tag)</div>
          <div class="tabular" id="lrl-replays">0 / 0</div>
        </div>
        <div>
          <div class="kpi-label">已回流人类样本 / 卡组</div>
          <div class="tabular" id="lrl-samples">0 / 0</div>
        </div>
        <div>
          <div class="kpi-label">L2 反事实进度 (完成 / 待跑)</div>
          <div class="tabular" id="lrl-l2">0 / 0</div>
        </div>
        <div>
          <div class="kpi-label">热重载 (服务哈希 / 次数 / 时间)</div>
          <div class="tabular" id="lrl-reload">- · 0次 · -</div>
        </div>
      </div>
      <div class="grid grid-4" style="gap:10px;margin-top:8px">
        <div>
          <div class="kpi-label">先手 / 后手胜率</div>
          <div class="tabular" id="lrl-first-second">- / -</div>
        </div>
        <div>
          <div class="kpi-label">Holdout 胜率</div>
          <div class="tabular" id="lrl-holdout">-</div>
        </div>
        <div>
          <div class="kpi-label">平均回合 / 超时率</div>
          <div class="tabular" id="lrl-stall">- / -</div>
        </div>
        <div>
          <div class="kpi-label">吞吐 / PFSP 池</div>
          <div class="tabular" id="lrl-league">-</div>
        </div>
      </div>
      <div class="muted" id="lrl-hardest" style="margin-top:6px;font-size:12px">PFSP 最难快照: -</div>
      <div id="lrl-metrics-wrap" style="margin-top:12px;display:none">
        <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:4px;font-size:12px;flex-wrap:wrap;gap:6px">
          <span class="muted">胜率趋势：<span style="color:var(--md-primary,#a8c7fa)">━ vs ir_heuristic</span> · <span style="opacity:.75">┄ holdout</span> · <span style="color:#6dd58c">● 晋级</span></span>
          <span class="muted tabular" id="lrl-latest-stats">-</span>
        </div>
        <div id="lrl-chart"></div>
      </div>
      <details id="lrl-log-details" open style="margin-top:10px">
        <summary class="muted" style="cursor:pointer;font-size:12px" id="lrl-log-summary">实时训练日志（每 5 秒刷新）</summary>
        <pre id="lrl-log-tail" class="code" style="margin:6px 0 0;max-height:170px;overflow:auto;font-size:11px;line-height:1.45;white-space:pre-wrap;word-break:break-word">等待读取日志...</pre>
      </details>
      <div class="muted" style="margin-top:8px;font-size:12px">
        只读聚合状态 · 后台训练以独立进程组运行，关闭或重启 WebUI 绝不中断训练。
      </div>
    </div>

    <div class="grid grid-4" style="margin-bottom:14px">
      <div class="card kpi-card">
        <div class="kpi-label">回合 / 阶段</div>
        <div class="kpi-val" id="hud-turn">T0 · -</div>
      </div>
      <div class="card kpi-card">
        <div class="kpi-label">双方 LP (P0 vs P1)</div>
        <div class="kpi-val" id="hud-lp">8000 / 8000</div>
      </div>
      <div class="card kpi-card">
        <div class="kpi-label">胜率预估</div>
        <div class="kpi-val" id="hud-winprob">50.0%</div>
        <div class="winbar"><div id="hud-winbar" style="width:50%"></div></div>
      </div>
      <div class="card kpi-card">
        <div class="kpi-label">决策耗时 / 空连锁 / RETRY</div>
        <div class="kpi-val" id="hud-perf" style="font-size:15.5px">0.0ms | 0 | 0</div>
        <div class="kpi-label tabular" id="hud-perf-sub" style="margin-top:4px">最大 0.0ms · 决策 0 步</div>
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
      <div class="row" style="margin-bottom:12px">
        <input id="deck-search" type="text" placeholder="搜索卡组名称或路径..." style="min-width:240px;border-radius:999px;padding:7px 14px">
        <select id="deck-source">
          <option value="ALL">全部来源</option>
          <option value="MDPro3">仅 MDPro3</option>
          <option value="Repo">仅 Repo</option>
        </select>
        <label class="pill" style="cursor:pointer">
          <input type="checkbox" id="deck-only-ok"> 仅看 0 违规
        </label>
        <span class="spacer"></span>
        <span id="deck-meta" class="muted tabular">-</span>
      </div>
      <div style="overflow-x:auto">
        <table>
          <thead><tr><th>来源</th><th>卡组名</th><th>张数 (主/额/副)</th><th>禁卡表状态</th><th>操作</th></tr></thead>
          <tbody id="deck-tbody"><tr><td colspan="5" class="muted">加载中...</td></tr></tbody>
        </table>
      </div>
    </div>

    <div class="card" style="margin-top:14px">
      <div class="row" style="margin-bottom:10px">
        <h3 style="margin:0">DIY 卡包沙盒管理（三区隔离 · 内存只读叠加）</h3>
        <span class="spacer"></span>
        <span id="diy-zone-badges" class="row"></span>
        <button type="button" id="btn-diy-refresh" class="small tonal">刷新</button>
        <button type="button" id="btn-diy-reload" class="small primary">热重载已验证包</button>
      </div>
      <div class="muted" style="font-size:12px;margin-bottom:10px">
        官方底库 <code>assets/cards.cdb</code> 与基础 Card-IR 全程只读；撞号默认拒绝，仅白名单 <code>allow_official_override</code> 放行。
      </div>
      <div id="diy-packs-list"><div class="muted">点击刷新查看三区状态...</div></div>
    </div>
  </div>

  <!-- Replays Tab -->
  <div id="tab-replays" class="pane">
    <div class="split">
      <div class="card">
        <div class="row" style="margin-bottom:10px">
          <h3 style="margin:0">录像与复盘列表</h3>
          <span class="spacer"></span>
          <button id="btn-refresh-replays" class="small tonal">刷新</button>
        </div>
        <div id="replay-list" style="max-height:62vh;overflow-y:auto;padding-right:2px"></div>
      </div>
      <div class="card">
        <h3>复盘详情</h3>
        <div id="replay-detail" class="muted">请在左侧选择一条录像或实战复盘记录。</div>
      </div>
    </div>
  </div>

  <!-- Annotations (M17 Mistake Notebook) Tab -->
  <div id="tab-annotations" class="pane">
    <div class="card">
      <div class="row" style="margin-bottom:12px">
        <h3 style="margin:0">轻量错题本（Policy-Only 正向指路）</h3>
        <span class="spacer"></span>
        <span id="ann-summary-badges" class="row"></span>
        <button id="btn-rebuild-annotations" class="small tonal">重新打包分片</button>
        <button id="btn-refresh-annotations" class="small tonal">刷新</button>
      </div>
      <div class="muted" style="font-size:12px;margin-bottom:10px">
        说明：每条错题仅对 policy 头生效（<code>val_mask=0</code>, <code>aux_valid=0</code>），训练期启用 4% 占比上限、5x 单条上限、合法动作内 Label Smoothing 与 champion 掌握度 P(X) 动态降权。
      </div>
      <div id="annotations-list"><div class="muted">点击加载错题本...</div></div>
    </div>
  </div>

  <!-- Settings & MCP Tab -->
  <div id="tab-settings" class="pane">
    <div class="grid grid-2">
      <div class="card">
        <h3>连接与对局配置（持久化至 data/tui_last_config.json）</h3>
        <div class="grid grid-2" style="margin-bottom:14px">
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
          <span id="cfg-save-hint" class="muted tabular"></span>
        </div>
      </div>

      <div class="card">
        <div class="row" style="margin-bottom:10px">
          <h3 style="margin:0">MCP 外交官状态与配置</h3>
          <span class="spacer"></span>
          <button id="btn-copy-mcp" class="small tonal">一键复制 JSON</button>
        </div>
        <div id="mcp-targets"></div>
        <pre id="mcp-json" class="code">加载中...</pre>
      </div>
    </div>
  </div>

  <!-- Remote SakuraFrp & Mobile Tab -->
  <div id="tab-remote" class="pane">
    <div class="card" style="margin-bottom:14px">
      <h3>自建 YGOPro 多房间服务器（:7911 · 免开电脑 MDPro3 · 常驻待连）</h3>
      <div class="row" style="margin-bottom:10px">
        <span class="badge info" id="room-state-badge">检测中...</span>
        <span class="muted tabular" id="room-detail-info">支持 S# 单局 · M# BO3 · T# 双打 · 真人满员时 AI 自动让位转为观战学习</span>
      </div>
      <div class="row" style="margin-bottom:10px">
        <div class="seg-bar" id="seg-room-mode">
          <button type="button" class="seg-btn active" data-room-mode="single" data-room-prefix="S#">S# 单局 (8000)</button>
          <button type="button" class="seg-btn" data-room-mode="match" data-room-prefix="M#">M# BO3 (换备)</button>
          <button type="button" class="seg-btn" data-room-mode="tag" data-room-prefix="T#">T# 双打 (16000)</button>
        </div>
        <span class="spacer"></span>
        <label class="pill" style="cursor:pointer"><input type="checkbox" id="chk-room-autostart" checked> 随控制台自动开服</label>
        <button type="button" id="btn-room-start" class="primary small">启动 / 重启服务</button>
        <button type="button" id="btn-room-stop" class="danger small">停止服务</button>
      </div>
    </div>

    <div class="grid grid-2" style="margin-bottom:14px">
      <div class="card">
        <h3>樱花 Frp 联机与一键邀请</h3>
        <div class="row" style="margin-bottom:12px">
          <span class="badge info" id="rem-sakura-badge">检测中...</span>
          <span class="badge info" id="rem-local-badge">本地房检测中...</span>
          <span class="badge warn" id="rem-auth-badge">口令未开启</span>
        </div>
        <div class="grid grid-2" style="margin-bottom:12px">
          <div class="field">
            <label>游戏房公网地址（host:port）</label>
            <input id="rem-game-addr" type="text" placeholder="例如 cn-hk-bgp.natfrp.cloud:34567">
          </div>
          <div class="field">
            <label>WebUI 公网地址（可选，手机控 AI）</label>
            <input id="rem-webui-addr" type="text" placeholder="例如 cn-hk-bgp.natfrp.cloud:45678">
          </div>
          <div class="field">
            <label>房间密码（同步至联机设置）</label>
            <input id="rem-room-pass" type="text" placeholder="留空表示无密码">
          </div>
        </div>
        <div class="row">
          <button id="btn-rem-save" class="primary">保存远程配置</button>
          <button id="btn-rem-probe" class="tonal">测试隧道 RTT</button>
          <button id="btn-rem-invite" class="success">一键复制邀请</button>
          <span id="rem-probe-res" class="muted tabular"></span>
        </div>
        <div id="rem-invite-preview" class="invite-box">填写游戏房公网地址后，可一键复制给好友或手机 MDPro3 使用。</div>
      </div>

      <div class="card">
        <h3>WebUI 公网访问安全锁</h3>
        <p class="muted" style="margin:0 0 10px;font-size:12.5px">
          由于樱花 Frp 经本机 <code>127.0.0.1</code> 转发，<strong>开启口令后所有 API（含本机访问）均需登录 Cookie</strong>，彻底防公网裸奔。
        </p>
        <div class="field" style="margin-bottom:10px">
          <label>访问口令（至少 4 位）</label>
          <input id="auth-token-input" type="text" placeholder="输入或点击随机生成强口令" autocomplete="off">
        </div>
        <div class="row" style="margin-bottom:8px">
          <button type="button" id="btn-auth-gen" class="tonal small">🎲 随机生成</button>
          <button type="button" id="btn-auth-enable" class="primary small">启用 / 更新口令</button>
          <button type="button" id="btn-auth-disable" class="danger small">关闭口令</button>
          <button type="button" id="btn-auth-logout" class="small">退出登录</button>
        </div>
        <div id="auth-status-hint" class="muted" style="font-size:12px">当前未设置口令（仅建议纯本地使用）。</div>
      </div>
    </div>

    <div class="card">
      <h3>樱花 Frp 建隧道速查 &amp; 手机打自家 AI（4 步）</h3>
      <div class="grid grid-2">
        <div>
          <h4>① 在 SakuraLauncher 新建 2 条 TCP 隧道</h4>
          <ol class="guide-list">
            <li><strong>游戏房隧道</strong>：类型 <code>TCP</code> · 本地 IP <code>127.0.0.1</code> · 本地端口 <code>7911</code>（启动后记下公网 <code>域名:端口</code> 填到上方）</li>
            <li><strong>控制台隧道（可选）</strong>：类型 <code>TCP</code> · 本地 IP <code>127.0.0.1</code> · 本地端口 <code>18765</code>（<strong>务必先启用上方安全锁口令再开启此隧道！</strong>）</li>
          </ol>
        </div>
        <div>
          <h4>② 密码代码开房（自建服务器玩法）</h4>
          <ol class="guide-list">
            <li><strong>单局 1v1</strong>：密码填 <code>S#123</code>（或 <code>S#</code>），8000 LP，打完自动回大厅；</li>
            <li><strong>BO3 三局两胜</strong>：密码填 <code>M#123</code>，自动支持局间换副卡组与败方选先后攻；</li>
            <li><strong>2v2 双打 Tag</strong>：密码填 <code>T#123</code>，4 席位 16000 LP；</li>
            <li><strong>AI 自动让位学习</strong>：如果房间被 AI 占满，<strong>真人进房时 AI 会自动让出位置并切为只读观战学习模式</strong>！</li>
          </ol>
        </div>
      </div>
    </div>
  </div>
</div>

<!-- Auth Lock Overlay -->
<div id="auth-overlay" class="auth-overlay">
  <div class="auth-card">
    <h3 style="margin:0 0 6px;color:var(--md-primary)">🔒 ygo-duel-ai 控制台已锁定</h3>
    <p class="muted" style="margin:0 0 14px;font-size:12.5px">请输入访问口令以解锁远程控制面板。</p>
    <div class="field" style="margin-bottom:12px">
      <label>访问口令</label>
      <input id="login-token-input" type="password" placeholder="请输入口令..." autocomplete="current-password">
    </div>
    <div id="login-err" style="color:var(--md-err);font-size:12px;margin-bottom:10px;min-height:16px"></div>
    <button type="button" id="btn-login-submit" class="primary" style="width:100%">解锁进入控制台</button>
  </div>
</div>

<!-- Deck Detail Modal -->
<div id="deck-modal" class="modal-bg">
  <div class="modal">
    <div class="row" style="margin-bottom:10px">
      <h3 id="modal-title" style="margin:0">卡组禁卡表详情</h3>
      <span class="spacer"></span>
      <button id="btn-close-modal" class="small tonal">关闭</button>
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

const THEME_LABELS = {
  'blue-eyes': '青眼 · 冰晶钴蓝',
  'fire-king': '炎王 · 炽焰琥珀',
  'dark-magician': '黑魔导 · 千年紫金',
  'mitsurugi': '巳剑 · 翠玉青竹',
  'ryzeal': '雷火 · 电浆绯红',
};

function applyMode(mode, save = true) {
  const m = mode === 'light' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-mode', m);
  const btn = $('btn-mode-toggle');
  if (btn) btn.textContent = m === 'dark' ? '🌙 深色' : '☀️ 浅色';
  if (save) { try { localStorage.setItem('ygo_webui_mode', m); } catch {} }
}

function applyTheme(theme, save = true) {
  const t = THEME_LABELS[theme] ? theme : 'blue-eyes';
  document.documentElement.setAttribute('data-theme', t);
  document.querySelectorAll('.swatch').forEach(sw => {
    sw.classList.toggle('active', sw.dataset.setTheme === t);
  });
  if (save) { try { localStorage.setItem('ygo_webui_theme', t); } catch {} }
}

// Hydrate saved theme & mode immediately
(function initAppearance() {
  let savedMode = 'dark';
  let savedTheme = 'blue-eyes';
  try {
    savedMode = localStorage.getItem('ygo_webui_mode') || 'dark';
    savedTheme = localStorage.getItem('ygo_webui_theme') || 'blue-eyes';
  } catch {}
  applyMode(savedMode, false);
  applyTheme(savedTheme, false);
})();

$('btn-mode-toggle').addEventListener('click', () => {
  const cur = document.documentElement.getAttribute('data-mode');
  const next = cur === 'dark' ? 'light' : 'dark';
  applyMode(next, true);
  toast(next === 'dark' ? '已切换至深色模式' : '已切换至浅色模式');
});

document.querySelectorAll('.swatch').forEach(sw => {
  sw.addEventListener('click', () => {
    const t = sw.dataset.setTheme;
    applyTheme(t, true);
    toast(`主题已切换: ${THEME_LABELS[t] || t}`);
  });
});

function toast(msg, isErr = false) {
  const el = $('toast');
  el.textContent = msg;
  el.style.borderLeftColor = isErr ? 'var(--md-err)' : 'var(--md-primary)';
  el.classList.add('show');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.remove('show'), 2500);
}

let authLocked = false;

function setAuthLocked(locked) {
  authLocked = !!locked;
  const ov = $('auth-overlay');
  if (ov) ov.classList.toggle('open', authLocked);
  if (authLocked && $('login-token-input')) {
    setTimeout(() => $('login-token-input').focus(), 80);
  }
}

async function api(url, method = 'GET', body = null) {
  const opts = { method, headers: {}, credentials: 'same-origin' };
  if (body !== null) {
    opts.headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(body);
  }
  const resp = await fetch(url, opts);
  const data = await resp.json();
  if (resp.status === 401 && !url.startsWith('/api/auth/login')) {
    setAuthLocked(true);
  }
  return { status: resp.status, data };
}

// Sliding pill tab indicator
function updateTabIndicator() {
  const active = document.querySelector('#nav-tabs .tab.active');
  const ind = $('tab-indicator');
  if (!active || !ind) return;
  ind.style.width = active.offsetWidth + 'px';
  ind.style.transform = `translateX(${active.offsetLeft}px)`;
}

document.querySelectorAll('.tab').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b === btn));
    document.querySelectorAll('.pane').forEach(p => p.classList.toggle('active', p.id === 'tab-' + btn.dataset.tab));
    updateTabIndicator();
    if (btn.dataset.tab === 'decks') { if (!allDecks.length) loadAssets(); loadDiyPacks(); }
    if (btn.dataset.tab === 'replays') loadReplays();
    if (btn.dataset.tab === 'annotations') loadAnnotations();
    if (btn.dataset.tab === 'remote') loadRemoteStatus();
    if (btn.dataset.tab === 'settings') { loadMcp(); if (!allModels.length) loadAssets(); }
  });
});
window.addEventListener('resize', updateTabIndicator);
requestAnimationFrame(updateTabIndicator);

function syncPersonaUI(persona) {
  if ($('top-persona') && document.activeElement !== $('top-persona')) {
    $('top-persona').value = persona;
  }
  document.querySelectorAll('#seg-persona-bar .seg-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.persona === persona);
  });
}

async function switchPersona(val) {
  const { data } = await api('/api/config', 'POST', { persona: val });
  if (data.ok) {
    const p = data.persona || val;
    syncPersonaUI(p);
    if ($('cfg-persona')) $('cfg-persona').value = p;
    toast(`已切换难度: ${data.persona_label || p}`);
    pollState();
  } else {
    toast(data.error || '切换失败', true);
  }
}

document.querySelectorAll('#seg-persona-bar .seg-btn').forEach(btn => {
  btn.addEventListener('click', () => switchPersona(btn.dataset.persona));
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
  syncPersonaUI(curPersona);
  $('top-meta').textContent = `${cfg.turn_order || 'auto'} / ${cfg.hand_choice || 'random'}`;

  const exp = s.expansions || {};
  const expCount = exp.expansion_cards_count || 0;
  const expB = $('exp-badge');
  expB.textContent = exp.has_expansions ? `${expCount}` : '0';
  expB.className = 'badge ' + (exp.has_expansions ? 'ok' : 'info');

  $('chk-autowatch').checked = !!s.auto_watch && !s.auto_watch_paused_by_user;
  if ($('chk-autofollow')) $('chk-autofollow').checked = s.config ? s.config.auto_follow_room !== false : true;
  if ($('af-count')) {
    const activeN = (Array.isArray(s.auto_rooms_active) ? s.auto_rooms_active.length : 0) + (s.bridge_alive ? 1 : 0);
    const maxN = s.max_auto_ai_rooms || 4;
    $('af-count').textContent = activeN > 0 ? `(${activeN}/${maxN})` : '';
  }
  $('aw-cool').textContent = s.auto_watch_cooldown_s > 0 ? `(冷却 ${s.auto_watch_cooldown_s}s)` : (s.auto_watch_paused_by_user ? '(已暂停)' : '');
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
  const pct = Math.max(0, Math.min(100, wp * 100));
  $('hud-winprob').textContent = `${pct.toFixed(1)}%`;
  const bar = $('hud-winbar');
  bar.style.width = `${pct.toFixed(1)}%`;
  bar.classList.toggle('adv', wp >= 0.6);
  bar.classList.toggle('dis', wp <= 0.4);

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
      `<tr><td><span class="badge ${i===0?'info':''}">#${i+1}</span></td><td>${esc(c.category || 'act')}</td><td><strong>${esc(c.card_name || '-')}</strong></td><td>${(Number(c.prior||0)*100).toFixed(1)}%</td><td>${(Number(c.q_value||0)*100).toFixed(1)}%</td></tr>`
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
      <td><strong>${esc(d.name)}</strong></td>
      <td>${d.main}/${d.extra}/${d.side}</td>
      <td><span class="badge ${bCls}">${esc(d.badge)}</span></td>
      <td class="row">
        <button class="small tonal" onclick="showDeckDetail(${idx})">详情</button>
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
    html += `<div style="border-top:1px solid var(--md-outline-variant);padding:10px 0">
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
      <div class="muted tabular" style="font-size:11px;margin-top:4px">${esc(r.mtime_str)} ${r.turns ? `· T${r.turns}` : ''}</div>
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
    let html = `<div class="row" style="margin-bottom:10px">
      <span class="badge info">总步数 ${rev.total_decisions || 0}</span>
      <span class="badge info">回合 ${rev.turns || '-'}</span>
      <span class="badge info">${esc(rev.outcome_label || '')}</span>
      <span class="badge ok">均耗时 ${Number(rev.avg_ms||0).toFixed(1)}ms</span>
      <span class="badge warn">最大耗时 ${Number(rev.max_ms||0).toFixed(1)}ms</span>
    </div>`;
    if (r.replay_yrp) {
      html += `<button class="small primary" style="margin-bottom:10px" onclick="openReplay(${idx}, true)">深度分析（胜率曲线 / Top-3 伏笔）</button>`;
    }
    html += '<h4>Top-3 胜率转折 / 伏笔点</h4>';
    if (!tps.length) {
      html += '<div class="muted">无明显胜率剧烈波动。</div>';
    } else {
      html += tps.map(tp => `<div class="list-item" style="cursor:default">
        <strong>T${esc(tp.turn)} ${esc(tp.phase_name || '')} · ΔWin ${(Number(tp.delta||0)*100).toFixed(1)}%</strong>
        <span class="muted tabular">(${(Number(tp.prev_win_prob||0)*100).toFixed(1)}% → ${(Number(tp.win_prob||0)*100).toFixed(1)}%)</span>
        <div style="font-size:12px;margin-top:4px">${esc(tp.action || '')}</div>
        ${Array.isArray(tp.alternatives) && tp.alternatives.length ? `<div class="muted" style="font-size:11px;margin-top:2px">备选: ${esc(tp.alternatives.join(' / '))}</div>` : ''}
      </div>`).join('');
    }
    detail.innerHTML = html;
  } else if (data.kind === 'yrp_info') {
    const tag = data.is_yrp3d ? '<span class="badge warn">.yrp3d 透明桥接</span> ' : '<span class="badge info">.yrp</span> ';
    detail.innerHTML = `<p>${tag}${esc(data.message)}</p><p class="muted">文件: ${esc(data.name)} (${data.size} bytes)</p>
      <button class="primary" onclick="openReplay(${idx}, true)">深度分析（胜率曲线 / Top-3 伏笔）</button>`;
  } else if (data.kind === 'yrp_deep') {
    const an = data.analysis || {};
    const curve = Array.isArray(an.win_prob_curve) ? an.win_prob_curve : [];
    const blunders = Array.isArray(an.blunders) ? an.blunders : (Array.isArray(an.turning_points) ? an.turning_points : []);
    const topBlunders = Array.isArray(an.top_blunders) && an.top_blunders.length ? an.top_blunders : blunders.slice().sort((a, b) => Number(a.delta_win_prob||0) - Number(b.delta_win_prob||0)).slice(0, 3);
    const srcFmt = an.source_format || an.analysis_source || 'yrp';
    let svgHtml = '';
    if (curve.length >= 2) {
      const W = 620, H = 170, padL = 38, padR = 12, padT = 12, padB = 22;
      const plotW = W - padL - padR, plotH = H - padT - padB;
      const xOf = i => padL + (curve.length > 1 ? (i / (curve.length - 1)) * plotW : 0);
      const yOf = wp => padT + (1 - Math.max(0, Math.min(1, Number(wp || 0)))) * plotH;
      const pts = curve.map((c, i) => `${xOf(i).toFixed(1)},${yOf(c.win_prob).toFixed(1)}`).join(' ');
      const blunderSteps = new Set(blunders.map(b => Number(b.step)));
      const dots = curve.map((c, i) => blunderSteps.has(Number(c.step))
        ? `<circle cx="${xOf(i).toFixed(1)}" cy="${yOf(c.win_prob).toFixed(1)}" r="3.5" fill="var(--md-error,#f2b8b5)"><title>T${esc(c.turn)} Step#${esc(c.step)} ${(Number(c.win_prob||0)*100).toFixed(1)}%</title></circle>`
        : '').join('');
      const y50 = yOf(0.5).toFixed(1);
      svgHtml = `<div style="margin:10px 0"><svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;border-radius:10px;background:rgba(127,127,127,0.08)">
        <line x1="${padL}" y1="${padT}" x2="${W-padR}" y2="${padT}" stroke="currentColor" stroke-opacity="0.12" stroke-dasharray="3,3"/>
        <line x1="${padL}" y1="${y50}" x2="${W-padR}" y2="${y50}" stroke="currentColor" stroke-opacity="0.28" stroke-dasharray="4,4"/>
        <line x1="${padL}" y1="${padT+plotH}" x2="${W-padR}" y2="${padT+plotH}" stroke="currentColor" stroke-opacity="0.12" stroke-dasharray="3,3"/>
        <text x="${padL-6}" y="${padT+4}" font-size="10" text-anchor="end" fill="currentColor" opacity="0.6">100%</text>
        <text x="${padL-6}" y="${Number(y50)+3}" font-size="10" text-anchor="end" fill="currentColor" opacity="0.6">50%</text>
        <text x="${padL-6}" y="${padT+plotH+3}" font-size="10" text-anchor="end" fill="currentColor" opacity="0.6">0%</text>
        <polyline fill="none" stroke="var(--md-primary,#a8c7fa)" stroke-width="2" points="${pts}"/>
        ${dots}
        <text x="${padL}" y="${H-5}" font-size="10" fill="currentColor" opacity="0.55">Step 0</text>
        <text x="${W-padR}" y="${H-5}" font-size="10" text-anchor="end" fill="currentColor" opacity="0.55">Step ${curve.length - 1}</text>
      </svg></div>`;
    }
    let tpHtml = '<h4 style="margin:8px 0 6px">Top-3 伏笔转折</h4>';
    if (!topBlunders.length) {
      tpHtml += '<div class="muted">未检测到明显失误或胜率骤降。</div>';
    } else {
      tpHtml += topBlunders.map((b, i) => `<div class="list-item" style="cursor:default">
        <strong>#${i+1} T${esc(b.turn)} P${esc(b.player)} Step#${esc(b.step)} · Δ ${(Number(b.delta_win_prob||0)*100).toFixed(1)}%</strong>
        <span class="muted tabular">(Win ${(Number(b.win_prob||0)*100).toFixed(1)}%)</span>
        <div style="font-size:12px;margin-top:4px">实走: ${esc(b.chosen_action || '')} · 推荐 Top1: ${esc(b.top1_action || '')}</div>
      </div>`).join('');
    }
    const warnHtml = an.warning ? `<div class="badge warn" style="margin:6px 0;white-space:normal">${esc(an.warning)}</div>` : '';
    const srcReplayPath = r.replay_yrp || an.source_yrp || '';
    window._currentReplayReview = { source_replay: srcReplayPath, analysis: an, idx };
    let annByStep = {};
    try {
      const aRes = await api('/api/annotations');
      if (aRes && aRes.data && aRes.data.ok) {
        for (const row of (aRes.data.annotations || [])) {
          if (String(row.source_replay || '').endsWith(r.name || srcReplayPath.split(/[\\/]/).pop()) || String(row.source_replay || '') === srcReplayPath) {
            annByStep[Number(row.step)] = row;
          }
        }
      }
    } catch (_) {}
    const stepRows = curve.slice(0, 120).map((c, ci) => {
      const legal = Array.isArray(c.legal_actions) ? c.legal_actions : [];
      if (legal.length < 2) return '';
      const stNum = Number(c.step);
      const marked = annByStep[stNum];
      const topk = Array.isArray(c.top_k) ? c.top_k.map(t => `${t.label}(${(Number(t.prob||0)*100).toFixed(0)}%)`).join(' / ') : '';
      const opts = legal.map(a => `<option value="${esc(a.idx)}" ${Number(a.idx) === Number(marked ? marked.target_action_idx : (c.chosen_action_idx ?? 0)) ? 'selected' : ''}>#${esc(a.idx)} ${esc(a.label)}</option>`).join('');
      return `<div class="list-item" style="cursor:default;${marked ? 'border:1px solid var(--md-primary,#a8c7fa);' : ''}">
        <div class="row" style="gap:6px;flex-wrap:wrap">
          <strong>Step#${stNum} T${esc(c.turn)} P${esc(c.player)} ${esc(c.decision_type || '')}</strong>
          <span class="badge info tabular">Win ${(Number(c.win_prob||0)*100).toFixed(1)}%</span>
          ${marked ? `<span class="badge ok">已标错题 → ${esc(marked.target_label || '#' + marked.target_action_idx)}</span>` : ''}
        </div>
        <div class="muted" style="font-size:11px;margin:3px 0">实走: ${esc(c.chosen_action || '')} · Top-1: ${esc(c.top1_action || '')} ${topk ? `· Top-K: ${esc(topk)}` : ''}</div>
        <div class="row" style="gap:6px;margin-top:4px">
          <select id="corr-sel-${ci}" style="max-width:240px;font-size:12px">${opts}</select>
          <input id="corr-note-${ci}" type="text" placeholder="可选备注..." value="${marked ? esc(marked.note || '') : ''}" style="max-width:180px;font-size:12px">
          <button class="small tonal" onclick="submitStepCorrection(${ci})">一键纠错</button>
        </div>
      </div>`;
    }).join('');
    detail.innerHTML = `<div class="row" style="margin-bottom:8px">
      <span class="badge ok">深度分析完成</span>
      <span class="badge info">${esc(srcFmt)}</span>
      <span class="badge info">步数 ${an.total_steps ?? curve.length}</span>
      <span class="badge info">回合 ${an.turns ?? '-'}</span>
      <span class="badge info">胜方 ${an.winner >= 0 ? 'P' + an.winner : '未知'}</span>
      <span class="badge warn">失误/转折 ${blunders.length}</span>
    </div>${warnHtml}${svgHtml}${tpHtml}
    ${stepRows ? `<details style="margin-top:10px" open><summary class="muted" style="cursor:pointer;font-size:12px">逐帧动作与一键纠错（仅显示多分支步）</summary><div style="max-height:360px;overflow-y:auto;margin-top:6px">${stepRows}</div></details>` : ''}
    <details style="margin-top:10px"><summary class="muted" style="cursor:pointer;font-size:12px">查看原始 JSON</summary>
    <pre class="code" style="margin-top:6px">${esc(JSON.stringify(an, null, 2).slice(0, 6000))}</pre></details>`;
  }
};

window.submitStepCorrection = async function(curveIdx) {
  const ctx = window._currentReplayReview;
  if (!ctx || !ctx.analysis) return;
  const c = (ctx.analysis.win_prob_curve || [])[curveIdx];
  if (!c) return;
  const sel = $('corr-sel-' + curveIdx);
  const noteEl = $('corr-note-' + curveIdx);
  if (!sel) return;
  const tIdx = Number(sel.value);
  const legal = Array.isArray(c.legal_actions) ? c.legal_actions : [];
  const tObj = legal.find(a => Number(a.idx) === tIdx);
  const { data } = await api('/api/annotations/add', 'POST', {
    source_replay: ctx.source_replay,
    step: Number(c.step),
    player: Number(c.player || 0),
    decision_type: c.decision_type || 'IdleCmd',
    orig_action_idx: Number(c.chosen_action_idx ?? -1),
    orig_label: String(c.chosen_action || ''),
    target_action_idx: tIdx,
    target_label: tObj ? String(tObj.label || '') : '',
    note: noteEl ? noteEl.value : '',
  });
  if (data && data.ok) {
    toast(`已保存错题 Step#${c.step} 并更新 corrections.csr.npz`);
    openReplay(ctx.idx, true);
  } else {
    toast((data && data.error) || '保存纠错失败');
  }
};

async function loadAnnotations() {
  const box = $('annotations-list');
  const badges = $('ann-summary-badges');
  if (!box) return;
  const { data } = await api('/api/annotations');
  if (!data || !data.ok) {
    box.innerHTML = `<div class="muted">${esc((data && data.error) || '加载失败')}</div>`;
    return;
  }
  const s = data.summary || {};
  if (badges) {
    badges.innerHTML = `
      <span class="badge info">总错题 ${s.total || 0}</span>
      <span class="badge ok">有效样本 ${s.valid_samples || 0}</span>
      <span class="badge ${s.mastery_available ? 'ok' : 'warn'}">${s.mastery_available ? 'P(X) 已计算' : 'P(X) 暂不可用'}</span>
      ${s.updated_at ? `<span class="badge info">更新 ${esc(s.updated_at)}</span>` : ''}
    `;
  }
  const rows = data.annotations || [];
  if (!rows.length) {
    box.innerHTML = '<div class="muted">暂无错题。可在「复盘回看」深度分析后点击「一键纠错」添加。</div>';
    return;
  }
  box.innerHTML = rows.map(r => {
    const px = r.mastery_prob;
    const pxBadge = (px === null || px === undefined)
      ? '<span class="badge info">P(X) -</span>'
      : `<span class="badge ${px >= 0.8 ? 'ok' : (px >= 0.4 ? 'warn' : 'err')} tabular">P(X) ${(Number(px)*100).toFixed(1)}%</span>`;
    const base = String(r.source_replay || '').split(/[\\/]/).pop();
    return `<div class="list-item" style="cursor:default">
      <div class="row" style="gap:6px;flex-wrap:wrap">
        <strong>${esc(base)} · Step#${esc(r.step)} · ${esc(r.decision_type || '')}</strong>
        ${pxBadge}
        ${r.model_top1_idx !== null && r.model_top1_idx !== undefined ? `<span class="badge info tabular">Top1 #${esc(r.model_top1_idx)}</span>` : ''}
        <span class="spacer"></span>
        <button class="small tonal" onclick="deleteAnnotationItem('${esc(r.id)}')">撤销/删除</button>
      </div>
      <div style="font-size:12px;margin-top:4px">原动作: <code>${esc(r.orig_label || '#' + r.orig_action_idx)}</code> → 指路: <strong><code>${esc(r.target_label || '#' + r.target_action_idx)}</code></strong></div>
      ${r.note ? `<div class="muted" style="font-size:11px;margin-top:2px">备注: ${esc(r.note)}</div>` : ''}
    </div>`;
  }).join('');
}

window.deleteAnnotationItem = async function(id) {
  const { data } = await api('/api/annotations/delete', 'POST', { id });
  if (data && data.ok) {
    toast('已撤销错题并重建分片');
    loadAnnotations();
  } else {
    toast((data && data.error) || '删除失败');
  }
};

if ($('btn-refresh-annotations')) $('btn-refresh-annotations').onclick = loadAnnotations;
if ($('btn-rebuild-annotations')) $('btn-rebuild-annotations').onclick = async () => {
  const { data } = await api('/api/annotations/rebuild', 'POST', {});
  if (data && data.ok) {
    toast(`分片已重打包：有效 ${((data.rebuild||{}).valid_samples) || 0} 条`);
    loadAnnotations();
  } else {
    toast((data && data.error) || '重建失败');
  }
};

async function loadMcp() {
  const { data } = await api('/api/mcp-config');
  if (!data || !data.ok) return;
  $('mcp-json').textContent = data.snippet_json || '';
  $('mcp-targets').innerHTML = (data.targets || []).map(t =>
    `<div class="row" style="margin-bottom:8px">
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
if ($('chk-autofollow')) {
  $('chk-autofollow').onchange = async e => {
    const { data } = await api('/api/config', 'POST', { auto_follow_room: e.target.checked });
    toast(e.target.checked ? '已开启自动追房' : '已关闭自动追房', !data.ok);
    pollState();
  };
}
$('btn-reload-exp').onclick = async () => {
  const btn = $('btn-reload-exp');
  btn.disabled = true;
  const { data } = await api('/api/expansions/reload', 'POST', {});
  btn.disabled = false;
  if (data.ok) {
    const e = data.expansions || {};
    const lobbyNote = data.lobby_restarted ? ` | 大厅已热重启 PID=${data.lobby_pid || '-'}` : '';
    toast(`扩展卡库已刷新: ${e.expansion_cards_count || 0} 张 DIY 卡 (${data.elapsed_ms}ms)${lobbyNote}`);
    loadAssets();
    pollState();
  } else {
    toast(data.error || '刷新失败', true);
  }
};

async function loadDiyPacks() {
  const el = $('diy-packs-list');
  const badges = $('diy-zone-badges');
  if (!el) return;
  const { data } = await api('/api/diy/packs');
  if (!data || !data.ok) {
    el.innerHTML = `<div class="muted">加载失败：${esc((data && data.error) || 'unknown')}</div>`;
    return;
  }
  const st = data.staging || [], vf = data.verified || [], qr = data.quarantine || [];
  if (badges) {
    badges.innerHTML =
      `<span class="badge warn">待验 ${st.length}</span>` +
      `<span class="badge ok">已验证 ${vf.length}</span>` +
      `<span class="badge err">隔离 ${qr.length}</span>` +
      `<span class="badge info">已挂载 ${(data.active_diy_packs || []).length}</span>`;
  }
  const rows = [];
  for (const [zone, label, cls, list] of [
    ['staging', 'staging', 'warn', st],
    ['verified', 'verified', 'ok', vf],
    ['quarantine', 'quarantine', 'err', qr],
  ]) {
    for (const item of list) {
      const man = item.manifest || {};
      const rep = item.report || {};
      const sha = man.sha256 ? man.sha256.slice(0, 10) : '-';
      const cards = (rep.card_ids || man.card_ids || []).length;
      const ovr = ((item.meta || {}).allow_official_override) ? '<span class="badge warn">覆写白名单</span>' : '';
      const act = zone === 'staging'
        ? `<button type="button" class="small primary" onclick="verifyDiyPack('${esc(item.pack)}')">L1–L5 验收</button>`
        : `<span class="muted tabular" style="font-size:12px">${esc(sha)}</span>`;
      rows.push(`<tr><td><span class="badge ${cls}">${label}</span></td><td><strong>${esc(item.pack)}</strong> ${ovr}</td><td class="tabular">${cards || '-'}</td><td>${act}</td></tr>`);
    }
  }
  el.innerHTML = rows.length
    ? `<div style="overflow-x:auto"><table><thead><tr><th>状态区</th><th>卡包名</th><th>卡数</th><th>操作 / SHA</th></tr></thead><tbody>${rows.join('')}</tbody></table></div>`
    : `<div class="muted">data/diy/ 三区暂无卡包。</div>`;
}

async function verifyDiyPack(packName) {
  toast(`正在执行沙盒验收: ${packName}...`);
  const { data } = await api('/api/diy/verify', 'POST', { pack: packName });
  if (data && data.ok) {
    toast(`验收通过并迁入 verified/: ${packName}`);
  } else {
    toast(`验收未通过已移入 quarantine/: ${packName}`, true);
  }
  loadDiyPacks();
}

if ($('btn-diy-refresh')) $('btn-diy-refresh').onclick = () => loadDiyPacks();
if ($('btn-diy-reload')) {
  $('btn-diy-reload').onclick = async () => {
    const btn = $('btn-diy-reload');
    btn.disabled = true;
    const { data } = await api('/api/diy/reload', 'POST', { packs: 'all' });
    btn.disabled = false;
    if (data && data.ok) {
      toast(`已热重载 ${(data.active_diy_packs || []).length} 个 DIY 包（叠加卡名 ${data.overlay_cards_count || 0}）`);
      loadDiyPacks();
    } else {
      toast((data && data.error) || '热重载失败', true);
    }
  };
}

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

$('top-persona').onchange = async e => switchPersona(e.target.value);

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

function renderLiveRlChart(history) {
  const box = $('lrl-chart');
  if (!box || !Array.isArray(history) || history.length < 2) return;
  const W = 760, H = 138, padL = 36, padR = 12, padT = 10, padB = 22;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const xOf = i => padL + (i / (history.length - 1)) * plotW;
  const yOf = v => padT + (1 - Math.max(0, Math.min(1, Number(v || 0)))) * plotH;
  const heurPts = history.map((d, i) => `${xOf(i).toFixed(1)},${yOf(d.vs_heur_wr).toFixed(1)}`).join(' ');
  const holdPts = history.map((d, i) => `${xOf(i).toFixed(1)},${yOf(d.holdout_heur_wr).toFixed(1)}`).join(' ');
  const dots = history.map((d, i) => d.promoted
    ? `<circle cx="${xOf(i).toFixed(1)}" cy="${yOf(d.vs_heur_wr).toFixed(1)}" r="3.6" fill="#6dd58c"><title>iter_${d.iter} 晋级 · vs_heur ${(Number(d.vs_heur_wr||0)*100).toFixed(1)}%</title></circle>`
    : '').join('');
  const y50 = yOf(0.5).toFixed(1);
  const firstIt = history[0].iter, lastIt = history[history.length - 1].iter;
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;border-radius:10px;background:rgba(127,127,127,0.08)">
    <line x1="${padL}" y1="${padT}" x2="${W-padR}" y2="${padT}" stroke="currentColor" stroke-opacity="0.12" stroke-dasharray="3,3"/>
    <line x1="${padL}" y1="${y50}" x2="${W-padR}" y2="${y50}" stroke="currentColor" stroke-opacity="0.3" stroke-dasharray="4,4"/>
    <line x1="${padL}" y1="${padT+plotH}" x2="${W-padR}" y2="${padT+plotH}" stroke="currentColor" stroke-opacity="0.12" stroke-dasharray="3,3"/>
    <text x="${padL-6}" y="${padT+4}" font-size="10" text-anchor="end" fill="currentColor" opacity="0.6">100%</text>
    <text x="${padL-6}" y="${Number(y50)+3}" font-size="10" text-anchor="end" fill="currentColor" opacity="0.6">50%</text>
    <text x="${padL-6}" y="${padT+plotH+3}" font-size="10" text-anchor="end" fill="currentColor" opacity="0.6">0%</text>
    <polyline fill="none" stroke="currentColor" stroke-opacity="0.45" stroke-width="1.3" stroke-dasharray="4,3" points="${holdPts}"/>
    <polyline fill="none" stroke="var(--md-primary,#a8c7fa)" stroke-width="2" points="${heurPts}"/>
    ${dots}
    <text x="${padL}" y="${H-5}" font-size="10" fill="currentColor" opacity="0.55">iter_${firstIt}</text>
    <text x="${W-padR}" y="${H-5}" font-size="10" text-anchor="end" fill="currentColor" opacity="0.55">iter_${lastIt}</text>
  </svg>`;
}

async function loadLiveRlStatus() {
  try {
    const { status, data } = await api('/api/live-rl/status');
    if (status === 401 || !data || !data.ok) return;
    const tb = $('lrl-train-badge');
    if (tb) {
      tb.textContent = data.train_alive ? `后台训练运行中 (PID=${data.train_pid})` : '训练未启动';
      tb.className = 'badge ' + (data.train_alive ? 'ok' : 'warn');
    }
    const sbStage = $('lrl-stage-badge');
    if (sbStage) {
      if (data.train_alive && data.current_stage) {
        const itTxt = data.current_iter_hint ? ` · iter_${String(data.current_iter_hint).padStart(4, '0')}` : '';
        sbStage.textContent = data.current_stage + itTxt;
        sbStage.style.display = '';
      } else {
        sbStage.style.display = 'none';
      }
    }
    const mm = $('lrl-model-meta');
    if (mm) {
      const games = Number(data.train_total_games || 0).toLocaleString();
      mm.textContent = `代数: iter${data.champion_iter || 0}/${data.train_iter || 0} · ${games}局 · champion: ${data.champion_sha8 || '-'}`;
    }
    if ($('lrl-replays')) $('lrl-replays').textContent = `${data.replays_1v1 || 0} / ${data.replays_tag || 0}`;
    if ($('lrl-samples')) $('lrl-samples').textContent = `${data.human_samples || 0} / ${data.human_unique_decks || 0}`;
    if ($('lrl-l2')) $('lrl-l2').textContent = `${data.l2_completed || 0} / ${data.l2_pending || 0}`;
    if ($('lrl-reload')) {
      const t = data.serve_last_reload_at ? data.serve_last_reload_at.slice(11, 19) : '-';
      $('lrl-reload').textContent = `${data.serve_model_sha8 || '-'} · ${data.serve_reload_count || 0}次 · ${t}`;
    }
    const fmtOptPct = v => (v === null || v === undefined || Number(v) < 0) ? '-' : `${(Number(v) * 100).toFixed(1)}%`;
    if ($('lrl-first-second')) {
      $('lrl-first-second').textContent = `${fmtOptPct(data.going_first_winrate)} / ${fmtOptPct(data.going_second_winrate)}`;
    }
    if ($('lrl-holdout')) {
      $('lrl-holdout').textContent = fmtOptPct(data.holdout_winrate);
    }
    if ($('lrl-stall')) {
      const tAvg = Number(data.avg_turns || 0) > 0 ? Number(data.avg_turns).toFixed(1) : '-';
      $('lrl-stall').textContent = `${tAvg} / ${fmtOptPct(data.stall_timeout_rate)}`;
    }
    const ls = data.league_summary || {};
    if ($('lrl-league')) {
      const tp = Number(data.rollout_throughput || 0) > 0 ? `${Number(data.rollout_throughput).toFixed(1)}局/分` : '-';
      $('lrl-league').textContent = `${tp} · 池${ls.pool_size ?? '-'}`;
    }
    if ($('lrl-hardest')) {
      const hs = Array.isArray(ls.hardest_opponents) ? ls.hardest_opponents.slice(0, 3) : [];
      $('lrl-hardest').textContent = hs.length
        ? 'PFSP 最难快照: ' + hs.map(h => `${h.checkpoint_id}(${(Number(h.winrate_vs_latest ?? 0.5)*100).toFixed(1)}%)`).join(' · ')
        : 'PFSP 最难快照: -';
    }
    const mw = $('lrl-metrics-wrap');
    if (mw && Array.isArray(data.history) && data.history.length >= 2) {
      mw.style.display = '';
      renderLiveRlChart(data.history);
      const lm = data.latest_metrics || {};
      const st = $('lrl-latest-stats');
      if (st) {
        st.textContent = `最新 iter_${lm.iter ?? '-'} · loss ${Number(lm.val_loss||0).toFixed(4)} · acc ${(Number(lm.val_acc||0)*100).toFixed(1)}% · vs_heur ${(Number(lm.vs_heur_wr||0)*100).toFixed(1)}% (峰值 ${(Number(data.best_heur_wr||0)*100).toFixed(1)}%) · 耗时 ${lm.train_sec ?? '-'}s`;
      }
    }
    const sum = $('lrl-log-summary');
    if (sum) {
      if (data.active_log_name) {
        const ageTxt = (data.log_age_sec !== null && data.log_age_sec !== undefined) ? ` (${data.log_age_sec}s 前)` : '';
        sum.textContent = `实时训练日志: ${data.active_log_name} · 更新于 ${data.log_updated_at || '-'}${ageTxt}`;
      } else {
        sum.textContent = '实时训练日志（暂无日志文件）';
      }
    }
    const tailEl = $('lrl-log-tail');
    if (tailEl) {
      const nearBottom = (tailEl.scrollHeight - tailEl.scrollTop - tailEl.clientHeight) < 36;
      const txt = Array.isArray(data.log_tail) && data.log_tail.length
        ? data.log_tail.join('\n')
        : '暂无训练日志输出。';
      if (tailEl.textContent !== txt) {
        tailEl.textContent = txt;
        if (nearBottom) tailEl.scrollTop = tailEl.scrollHeight;
      }
    }
    const sb = $('btn-lrl-start');
    if (sb) sb.disabled = !!data.train_alive;
    const stb = $('btn-lrl-stop');
    if (stb) {
      stb.style.display = data.train_alive ? '' : 'none';
      stb.disabled = !!data.stop_requested;
      stb.textContent = data.stop_requested ? '已请求停止...' : '优雅停止';
    }
  } catch (e) {}
}

if ($('btn-lrl-stop')) {
  $('btn-lrl-stop').onclick = async () => {
    try {
      const { status, data } = await api('/api/live-rl/stop', 'POST', {});
      if (status === 200 && data && data.ok) {
        toast('已写入 STOP 哨兵，当前轮完成后将优雅停止');
      } else {
        toast((data && data.error) || '停止请求失败', true);
      }
      loadLiveRlStatus();
    } catch (e) {
      toast('停止请求异常: ' + e, true);
    }
  };
}

if ($('btn-lrl-start')) {
  $('btn-lrl-start').onclick = async () => {
    try {
      const { status, data } = await api('/api/live-rl/start', 'POST', {});
      if (status === 200 && data && data.ok) {
        toast(`已独立启动 Live RL (PID=${data.pid})`);
      } else {
        toast((data && data.error) || '启动失败', true);
      }
      loadLiveRlStatus();
    } catch (e) {
      toast('启动请求异常: ' + e, true);
    }
  };
}

pollState();
loadAssets();
loadMcp();
loadRemoteStatus();
loadLiveRlStatus();
setInterval(() => { if (!authLocked) pollState(); }, 1000);
setInterval(() => { if (!authLocked) loadLiveRlStatus(); }, 5000);

// ---- Remote SakuraFrp & Auth Lock handlers ----
let remoteLoaded = false;

function buildInviteText() {
  const g = ($('rem-game-addr') && $('rem-game-addr').value.trim()) || '';
  const w = ($('rem-webui-addr') && $('rem-webui-addr').value.trim()) || '';
  const p = ($('rem-room-pass') && $('rem-room-pass').value) || '';
  if (!g) return '填写游戏房公网地址后，可一键复制给好友或手机 MDPro3 使用。';
  let txt = `【ygo-duel-ai 远程约战邀请】\nMDPro3 直连地址: ${g}`;
  if (p) txt += `\n房间密码: ${p}`;
  if (w) txt += `\n手机控 AI 面板: http://${w.replace(/^https?:\/\//i, '')}`;
  txt += `\n提示: 进房后等待 AI 准备或由房主开局即可！`;
  return txt;
}

function updateInvitePreview() {
  const el = $('rem-invite-preview');
  if (el) el.textContent = buildInviteText();
}

function updateAuthUI(enabled) {
  const b = $('rem-auth-badge');
  const h = $('auth-status-hint');
  if (b) {
    b.textContent = enabled ? '口令保护已开启' : '口令未开启';
    b.className = 'badge ' + (enabled ? 'ok' : 'warn');
  }
  if (h) {
    h.textContent = enabled
      ? '已启用 HMAC 签名 Cookie 鉴权（公网穿透可放心使用）。'
      : '当前未设置口令（开启樱花 Frp 控制台隧道前务必先设置）。';
  }
  const logoutBtn = $('btn-auth-logout');
  if (logoutBtn) logoutBtn.disabled = !enabled;
}

async function loadRemoteStatus() {
  try {
    const { status, data } = await api('/api/remote/status');
    if (status === 401 || !data || !data.ok) return;
    const sb = $('rem-sakura-badge');
    if (sb) {
      sb.textContent = data.sakura_running ? '樱花 Frp 运行中' : '未检测到樱花 Frp';
      sb.className = 'badge ' + (data.sakura_running ? 'ok' : 'warn');
    }
    const lb = $('rem-local-badge');
    if (lb) {
      lb.textContent = data.local_game_alive
        ? `本地房 :${data.local_game_port} 已开`
        : `本地房 :${data.local_game_port} 未开`;
      lb.className = 'badge ' + (data.local_game_alive ? 'ok' : 'info');
    }
    updateAuthUI(!!data.auth_enabled);
    updateRoomUI(data);
    if (!remoteLoaded) {
      if ($('rem-game-addr')) $('rem-game-addr').value = data.remote_game_addr || '';
      if ($('rem-webui-addr')) $('rem-webui-addr').value = data.remote_webui_addr || '';
      if ($('rem-room-pass')) $('rem-room-pass').value = data.room_pass || '';
      remoteLoaded = true;
    }
    updateInvitePreview();
  } catch (e) {}
}

function updateRoomUI(data) {
  const rb = $('room-state-badge');
  const ri = $('room-detail-info');
  const chk = $('chk-room-autostart');
  const curPass = ($('rem-room-pass') && $('rem-room-pass').value.trim()) || data.room_pass || '';
  const upPass = curPass.toUpperCase();
  const activeMode = upPass.startsWith('M#') ? 'match' : (upPass.startsWith('T#') ? 'tag' : (upPass.startsWith('S#') ? 'single' : (data.headless_room_mode || 'single')));
  if (rb) {
    if (data.headless_room_running) {
      rb.textContent = `多房间服务运行中`;
      rb.className = 'badge ok';
    } else if (data.local_game_alive) {
      rb.textContent = `外部房已占用 :${data.local_game_port}`;
      rb.className = 'badge info';
    } else {
      rb.textContent = '已停止';
      rb.className = 'badge warn';
    }
  }
  if (ri) {
    ri.textContent = data.headless_room_running
      ? `127.0.0.1:${data.local_game_port} · S#单局 / M#BO3 / T#双打 · 真人满员 AI 自动让位 · PID=${data.headless_room_pid || '-'}`
      : (data.local_game_alive ? `检测到外部程序正在监听 :${data.local_game_port}` : '点击「启动 / 重启服务」即可随时开服');
  }
  if (chk) chk.checked = data.headless_room_enabled !== false;
  document.querySelectorAll('#seg-room-mode .seg-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.roomMode === activeMode);
  });
}

async function sendRoomAction(payload, okMsg) {
  const { status, data } = await api('/api/remote/room', 'POST', payload);
  if (status === 200 && data && data.ok) {
    toast(data.message || okMsg);
    loadRemoteStatus();
    pollState();
  } else {
    toast((data && data.error) || '房间操作失败', true);
  }
}

document.querySelectorAll('#seg-room-mode .seg-btn').forEach(btn => {
  btn.addEventListener('click', async () => {
    const m = btn.dataset.roomMode;
    const pfx = btn.dataset.roomPrefix || 'S#';
    const cur = ($('rem-room-pass') && $('rem-room-pass').value.trim()) || '';
    const suffix = cur.includes('#') ? cur.split('#').slice(1).join('#') : cur;
    const nextPass = pfx + suffix;
    if ($('rem-room-pass')) $('rem-room-pass').value = nextPass;
    if ($('cfg-pass')) $('cfg-pass').value = nextPass;
    await api('/api/config', 'POST', { room_pass: nextPass });
    updateInvitePreview();
    sendRoomAction({ action: 'start', mode: m, enabled: true }, `已切 AI 房间代码为 ${nextPass}`);
  });
});

if ($('btn-room-start')) {
  $('btn-room-start').onclick = () => sendRoomAction({ action: 'restart', enabled: true }, '内置无头房间已启动/重启');
}
if ($('btn-room-stop')) {
  $('btn-room-stop').onclick = () => sendRoomAction({ action: 'stop' }, '内置无头房间已停止');
}
if ($('chk-room-autostart')) {
  $('chk-room-autostart').onchange = e => sendRoomAction({ enabled: e.target.checked }, e.target.checked ? '已开启随控制台自动开房' : '已关闭自动开房');
}

['rem-game-addr', 'rem-webui-addr', 'rem-room-pass'].forEach(id => {
  if ($(id)) $(id).addEventListener('input', updateInvitePreview);
});

if ($('btn-rem-save')) {
  $('btn-rem-save').onclick = async () => {
    const body = {
      remote_game_addr: $('rem-game-addr').value.trim(),
      remote_webui_addr: $('rem-webui-addr').value.trim(),
      room_pass: $('rem-room-pass').value,
    };
    const { data } = await api('/api/config', 'POST', body);
    if (data.ok) {
      if ($('cfg-pass')) $('cfg-pass').value = body.room_pass;
      updateInvitePreview();
      toast('远程联机配置已保存');
      pollState();
    } else {
      toast(data.error || '保存失败', true);
    }
  };
}

if ($('btn-rem-probe')) {
  $('btn-rem-probe').onclick = async () => {
    const addr = $('rem-game-addr').value.trim();
    if (!addr) { toast('请先填写游戏房公网地址', true); return; }
    $('rem-probe-res').textContent = '探测中...';
    const { data } = await api('/api/remote/probe', 'POST', { addr });
    if (data.ok && data.reachable) {
      $('rem-probe-res').textContent = `✅ 连通 (${data.rtt_ms}ms)`;
      toast(`隧道连通: ${data.host}:${data.port} (${data.rtt_ms}ms)`);
    } else {
      $('rem-probe-res').textContent = `❌ 不可达`;
      toast(data.error || '隧道未连通（请确认隧道和游戏房已开启）', true);
    }
  };
}

if ($('btn-rem-invite')) {
  $('btn-rem-invite').onclick = async () => {
    const txt = buildInviteText();
    try {
      await navigator.clipboard.writeText(txt);
      toast('已复制远程约战邀请卡片');
    } catch {
      toast('复制失败，请手动选中下方文本复制', true);
    }
  };
}

if ($('btn-auth-gen')) {
  $('btn-auth-gen').onclick = () => {
    const chars = 'ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789';
    let out = '';
    const arr = new Uint32Array(12);
    crypto.getRandomValues(arr);
    for (let i = 0; i < arr.length; i++) out += chars[arr[i] % chars.length];
    $('auth-token-input').value = out;
    toast('已生成 12 位强口令，记得点击「启用 / 更新口令」');
  };
}

if ($('btn-auth-enable')) {
  $('btn-auth-enable').onclick = async () => {
    const tok = $('auth-token-input').value.trim();
    if (tok.length < 4) { toast('口令长度至少需要 4 位', true); return; }
    const { data } = await api('/api/auth/set-token', 'POST', { token: tok });
    if (data.ok) {
      updateAuthUI(true);
      toast('已启用访问口令保护（当前浏览器已自动保持登录）');
    } else {
      toast(data.error || '设置失败', true);
    }
  };
}

if ($('btn-auth-disable')) {
  $('btn-auth-disable').onclick = async () => {
    const { data } = await api('/api/auth/set-token', 'POST', { token: '' });
    if (data.ok) {
      updateAuthUI(false);
      $('auth-token-input').value = '';
      toast('已关闭访问口令保护');
    } else {
      toast(data.error || '操作失败', true);
    }
  };
}

if ($('btn-auth-logout')) {
  $('btn-auth-logout').onclick = async () => {
    await api('/api/auth/logout', 'POST', {});
    setAuthLocked(true);
    toast('已退出登录');
  };
}

async function doLogin() {
  const tok = $('login-token-input').value;
  $('login-err').textContent = '';
  const { status, data } = await api('/api/auth/login', 'POST', { token: tok });
  if (status === 200 && data.ok) {
    $('login-token-input').value = '';
    setAuthLocked(false);
    toast('解锁成功');
    pollState();
    loadAssets();
    loadMcp();
    loadRemoteStatus();
  } else {
    $('login-err').textContent = data.error || '口令错误';
  }
}

if ($('btn-login-submit')) $('btn-login-submit').onclick = doLogin;
if ($('login-token-input')) {
  $('login-token-input').addEventListener('keydown', e => {
    if (e.key === 'Enter') doLogin();
  });
}
</script>
</body>
</html>
"""


def make_handler(state: WebUIState):
    class YgoWebHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Dict[str, Any], extra_headers: Optional[List[Tuple[str, str]]] = None) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra_headers or []):
                self.send_header(k, v)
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

        def _require_auth(self) -> bool:
            if state.verify_request_auth(self.headers):
                return True
            self._send_json(401, {"ok": False, "error": "Unauthorized", "auth_required": True})
            return False

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send_html(INDEX_HTML)
            elif path == "/api/auth/status":
                self._send_json(200, {
                    "ok": True,
                    "auth_enabled": state.is_auth_enabled(),
                    "authenticated": state.verify_request_auth(self.headers),
                })
            elif path == "/api/state":
                if not self._require_auth():
                    return
                self._send_json(200, state.get_state_snapshot())
            elif path == "/api/assets":
                if not self._require_auth():
                    return
                self._send_json(200, state.get_assets_snapshot())
            elif path == "/api/replays":
                if not self._require_auth():
                    return
                self._send_json(200, state.get_replays_snapshot())
            elif path == "/api/annotations":
                if not self._require_auth():
                    return
                self._send_json(200, state.get_annotations_snapshot())
            elif path == "/api/mcp-config":
                if not self._require_auth():
                    return
                self._send_json(200, state.get_mcp_config_snapshot())
            elif path == "/api/remote/status":
                if not self._require_auth():
                    return
                self._send_json(200, state.get_remote_status())
            elif path == "/api/live-rl/status":
                if not self._require_auth():
                    return
                self._send_json(200, state.get_live_rl_status())
            elif path == "/api/diy/packs":
                if not self._require_auth():
                    return
                self._send_json(200, state.get_diy_packs_snapshot())
            else:
                self._send_json(404, {"ok": False, "error": "Not found"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            body, err = self._read_json_body()
            if err is not None or body is None:
                self._send_json(400, {"ok": False, "error": err or "Bad request"})
                return
            if path == "/api/auth/login":
                client_key = str(self.client_address[0]) if self.client_address else "local"
                allowed, retry_s = state.check_login_rate_limit(client_key)
                if not allowed:
                    self._send_json(429, {"ok": False, "error": f"失败次数过多，请在 {retry_s:.0f}s 后重试"})
                    return
                tok = str(body.get("token", "") or "")
                if state.verify_token_value(tok):
                    state.record_login_result(client_key, True)
                    self._send_json(
                        200,
                        {"ok": True, "auth_enabled": state.is_auth_enabled()},
                        extra_headers=[("Set-Cookie", state.make_auth_cookie_header(clear=False))],
                    )
                else:
                    state.record_login_result(client_key, False)
                    self._send_json(401, {"ok": False, "error": "口令错误"})
                return
            if path == "/api/auth/logout":
                self._send_json(
                    200,
                    {"ok": True},
                    extra_headers=[("Set-Cookie", state.make_auth_cookie_header(clear=True))],
                )
                return

            if not self._require_auth():
                return

            if path == "/api/auth/set-token":
                res = state.set_remote_token(str(body.get("token", "") or ""))
                if not res.get("ok"):
                    self._send_json(400, res)
                    return
                hdr = state.make_auth_cookie_header(clear=not bool(res.get("auth_enabled")))
                self._send_json(200, res, extra_headers=[("Set-Cookie", hdr)])
            elif path == "/api/remote/probe":
                res = state.probe_remote_addr(str(body.get("addr", "") or ""))
                self._send_json(200 if res.get("ok") else 400, res)
            elif path == "/api/remote/room":
                res = state.manage_headless_room(body)
                self._send_json(200 if res.get("ok") else 400, res)
            elif path == "/api/config":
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
            elif path == "/api/annotations/add":
                code, res = state.add_annotation(body)
                self._send_json(code, res)
            elif path == "/api/annotations/delete":
                code, res = state.delete_annotation_api(body)
                self._send_json(code, res)
            elif path == "/api/annotations/rebuild":
                code, res = state.rebuild_annotations_api()
                self._send_json(code, res)
            elif path == "/api/live-rl/start":
                res = state.start_live_rl_loop(body)
                self._send_json(200 if res.get("ok") else 400, res)
            elif path == "/api/live-rl/stop":
                res = state.request_stop_live_rl()
                self._send_json(200 if res.get("ok") else 400, res)
            elif path == "/api/diy/verify":
                code, res = state.verify_diy_pack_api(body)
                self._send_json(code, res)
            elif path == "/api/diy/reload":
                code, res = state.reload_diy_packs_api(body)
                self._send_json(code, res)
            else:
                self._send_json(404, {"ok": False, "error": "Not found"})

    return YgoWebHandler


def _http_req(
    url: str,
    method: str = "GET",
    body: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_hdrs = dict(headers or {})
    if data is not None:
        req_hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=req_hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return int(resp.status), resp.read().decode("utf-8"), resp.headers
    except urllib.error.HTTPError as e:
        return int(e.code), e.read().decode("utf-8", errors="ignore"), e.headers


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
            auto_start_headless_room=False,
        )
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = int(srv.server_address[1])
        base = f"http://127.0.0.1:{port}"
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            # 1) GET /
            c, html, _ = _http_req(f"{base}/")
            assert c == 200 and "ygo-duel-ai 控制台" in html and "tab-remote" in html, c

            # 2) GET /api/state (including persona & Chinese label + legacy fallback)
            c, raw, _ = _http_req(f"{base}/api/state")
            assert c == 200
            st = json.loads(raw)
            assert st["ok"] is True and "config" in st and "expansions" in st
            assert "remote_access_token" not in st["config"] and st["auth_enabled"] is False
            assert st["persona"] == "normal" and st["persona_label"] == ygo_tui.PERSONA_LABELS["normal"], st
            assert len(st.get("persona_options", [])) == 5, st

            # 2b) POST /api/config persona switching & invalid persona rejection
            c, raw, _ = _http_req(f"{base}/api/config", method="POST", body={"persona": "serious"})
            assert c == 200, (c, raw)
            upd = json.loads(raw)
            assert upd["ok"] is True and upd["persona"] == "serious" and upd["persona_label"] == ygo_tui.PERSONA_LABELS["serious"]
            c, raw, _ = _http_req(f"{base}/api/state")
            assert c == 200 and json.loads(raw)["persona"] == "serious"
            c, raw, _ = _http_req(f"{base}/api/config", method="POST", body={"persona": "invalid_tier"})
            assert c == 400, (c, raw)

            # 3) GET /api/assets
            c, raw, _ = _http_req(f"{base}/api/assets")
            assert c == 200
            assets = json.loads(raw)
            assert assets["ok"] is True and len(assets["models"]) >= 1
            decks = assets["decks"]
            fk_ht = next((d for d in decks if Path(d["path"]).name == "fire_king_modern_ht.ydk"), None)
            fk_p0 = next((d for d in decks if Path(d["path"]).name == "fire_king_p0.ydk"), None)
            assert fk_ht is not None and fk_ht["ok_all"] is False, fk_ht
            assert fk_p0 is not None and fk_p0["ok_all"] is True, fk_p0

            # 4) GET /api/replays
            c, raw, _ = _http_req(f"{base}/api/replays")
            assert c == 200 and json.loads(raw)["ok"] is True

            # 5) GET /api/mcp-config
            c, raw, _ = _http_req(f"{base}/api/mcp-config")
            assert c == 200
            mcp = json.loads(raw)
            assert mcp["ok"] is True and "ygo-duel-ai" in mcp["snippet_json"]

            # 6) POST /api/expansions/reload
            c, raw, _ = _http_req(f"{base}/api/expansions/reload", method="POST", body={})
            assert c == 200
            exp_res = json.loads(raw)
            assert exp_res["ok"] is True
            assert "lobby_restarted" in exp_res and "lobby_cdb" in exp_res and "lobby_extra_script_dir" in exp_res, exp_res

            # 6b) Strict process matcher & mocked external lobby hot-restart test (never touches real PIDs)
            assert _is_matching_lobby_harness_proc(
                "headless_harness.exe",
                r'"E:\repo\build\headless_harness.exe" --tcp-lobby-port 7911 --tcp-host-bind 127.0.0.1 --cdb assets/cards.cdb',
                7911,
            ) is True
            assert _is_matching_lobby_harness_proc(
                "headless_harness.exe",
                r'headless_harness.exe --tcp-lobby-port=7911 --lobby-mode single',
                7911,
            ) is True
            assert _is_matching_lobby_harness_proc(
                "MDPro3.exe",
                r'"D:\game\MDPro3\MDPro3.exe" --tcp-lobby-port 7911',
                7911,
            ) is False
            assert _is_matching_lobby_harness_proc(
                "python.exe",
                r'python.exe scripts/run_selfplay_loop.py --tcp-lobby-port 7911',
                7911,
            ) is False
            assert _is_matching_lobby_harness_proc(
                "powershell.exe",
                r'powershell.exe -File scripts/start_overnight_train.ps1 --tcp-lobby-port 7911',
                7911,
            ) is False
            assert _is_matching_lobby_harness_proc(
                "headless_harness.exe",
                r'headless_harness.exe --tcp-lobby-port 79110 --lobby-mode single',
                7911,
            ) is False
            assert _is_matching_lobby_harness_proc(
                "headless_harness.exe",
                r'headless_harness.exe --tcp-lobby-port 17911 --lobby-mode single',
                7911,
            ) is False
            assert _is_matching_lobby_harness_proc(
                "headless_harness.exe",
                r'headless_harness.exe --selfplay --workers 8',
                7911,
            ) is False
            assert state._resolve_extra_script_dir({"extra_script_dir": str(empty_exp)}) == empty_exp
            assert state._resolve_extra_script_dir({"active_script_dir": str(empty_exp)}) is None

            _orig_find = globals()["_find_external_lobby_harness_pids"]
            _orig_term = globals()["_terminate_lobby_harness_pid"]
            _orig_port_open = state._is_port_open_local
            _orig_start_room = state.start_headless_room
            _orig_port_cfg = state.cfg.get("port", 7911)
            _killed_mock: List[int] = []
            try:
                state.cfg["port"] = 19911
                globals()["_find_external_lobby_harness_pids"] = lambda p: (
                    [{"pid": 424242, "name": "headless_harness.exe", "cmdline": f"--tcp-lobby-port {p}"}]
                    if int(p) == 19911
                    else []
                )
                globals()["_terminate_lobby_harness_pid"] = lambda pid, timeout_s=3.0: (_killed_mock.append(pid) or True)
                state._is_port_open_local = lambda p: False
                state.start_headless_room = lambda mode=None: {
                    "ok": True,
                    "running": True,
                    "pid": 535353,
                    "port": 19911,
                    "cdb": "data/cache/expansions/merged_cards.cdb",
                    "extra_script_dir": "data/cache/expansions/scripts",
                }
                mock_rl = state._restart_lobby_for_expansions()
                assert mock_rl["lobby_restarted"] is True and mock_rl["replaced_external"] is True, mock_rl
                assert _killed_mock == [424242] and mock_rl["pid"] == 535353, (_killed_mock, mock_rl)
                assert mock_rl["cdb"] == "data/cache/expansions/merged_cards.cdb", mock_rl
                assert mock_rl["extra_script_dir"] == "data/cache/expansions/scripts", mock_rl

                # Non-harness process occupying port -> NEVER terminate
                _killed_mock.clear()
                globals()["_find_external_lobby_harness_pids"] = lambda p: []
                state._is_port_open_local = lambda p: True
                mock_nh = state._restart_lobby_for_expansions()
                assert mock_nh["lobby_restarted"] is False and mock_nh.get("external_non_harness") is True, mock_nh
                assert _killed_mock == [], _killed_mock
            finally:
                globals()["_find_external_lobby_harness_pids"] = _orig_find
                globals()["_terminate_lobby_harness_pid"] = _orig_term
                state._is_port_open_local = _orig_port_open
                state.start_headless_room = _orig_start_room
                state.cfg["port"] = _orig_port_cfg

            # 7) POST /api/replays/review (valid mock .advice.jsonl)
            c, raw, _ = _http_req(f"{base}/api/replays/review", method="POST", body={"advice_jsonl": str(advice_path)})
            assert c == 200, (c, raw)
            rev = json.loads(raw)
            assert rev["ok"] is True and len(rev["review"]["turning_points"]) >= 1, rev

            # 8) POST /api/replays/review (.yrp3d info & deep_analyze on synthetic .yrp3d)
            c, raw, _ = _http_req(f"{base}/api/replays/review", method="POST", body={"replay_yrp": str(yrp3d_path)})
            assert c == 200 and json.loads(raw).get("is_yrp3d") is True, (c, raw)
            # 8b) deep_analyze=True on valid synthetic .yrp3d
            import parse_yrp_to_jsonl as _py2j  # type: ignore
            real3d = tmp_dir / "synth_3d.yrp3d"
            real3d.write_bytes(_py2j.build_synthetic_yrp3d())
            c, raw, _ = _http_req(
                f"{base}/api/replays/review",
                method="POST",
                body={"replay_yrp": str(real3d), "deep_analyze": True},
            )
            assert c == 200, (c, raw)
            r3d = json.loads(raw)
            assert r3d["ok"] is True and r3d["kind"] == "yrp_deep" and r3d["is_yrp3d"] is True, r3d
            assert r3d["analysis"]["source_format"] == "yrp3d_msg_stream", r3d["analysis"]
            assert r3d["analysis"]["total_steps"] >= 1, r3d["analysis"]

            # 9) Security: path traversal rejected with HTTP 400
            c, raw, _ = _http_req(f"{base}/api/replays/review", method="POST", body={"advice_jsonl": r"..\..\Windows\System32\cmd.exe"})
            assert c == 400, (c, raw)
            c, raw, _ = _http_req(f"{base}/api/bridge/command", method="POST", body={"cmd": "swap_deck", "deck": r"..\..\secret.ydk"})
            assert c == 400, (c, raw)

            # 10) Remote status & loopback TCP RTT probe
            c, raw, _ = _http_req(f"{base}/api/remote/status")
            assert c == 200 and json.loads(raw)["ok"] is True, (c, raw)
            c, raw, _ = _http_req(f"{base}/api/remote/probe", method="POST", body={"addr": f"127.0.0.1:{port}"})
            pr = json.loads(raw)
            assert c == 200 and pr["reachable"] is True and pr["rtt_ms"] >= 0, (c, raw)

            # 11) Remote access token lock (must NOT exempt 127.0.0.1)
            c, raw, hdrs = _http_req(f"{base}/api/auth/set-token", method="POST", body={"token": "TestPass99"})
            assert c == 200 and json.loads(raw)["auth_enabled"] is True, (c, raw)
            # Without cookie -> 401
            c, raw, _ = _http_req(f"{base}/api/state")
            assert c == 401, (c, raw)
            # Wrong password -> 401
            c, raw, _ = _http_req(f"{base}/api/auth/login", method="POST", body={"token": "wrong"})
            assert c == 401, (c, raw)
            # Correct password -> 200 + Set-Cookie
            c, raw, hdrs = _http_req(f"{base}/api/auth/login", method="POST", body={"token": "TestPass99"})
            assert c == 200, (c, raw)
            set_cookie = str(hdrs.get("Set-Cookie", "")).split(";", 1)[0]
            assert AUTH_COOKIE_NAME in set_cookie, set_cookie
            # With cookie -> 200 and token NEVER leaked in config
            c, raw, _ = _http_req(f"{base}/api/state", headers={"Cookie": set_cookie})
            assert c == 200
            st_auth = json.loads(raw)
            assert st_auth["auth_enabled"] is True and "remote_access_token" not in st_auth["config"]
            assert "TestPass99" not in raw
            # Clear token -> unauthenticated 200 again
            c, raw, _ = _http_req(f"{base}/api/auth/set-token", method="POST", body={"token": ""}, headers={"Cookie": set_cookie})
            assert c == 200 and json.loads(raw)["auth_enabled"] is False
            c, raw, _ = _http_req(f"{base}/api/state")
            assert c == 200
            # 12) Tag 2v2 / Single auto-fill slot picker
            now_s = time.time()
            snap_tag = {
                "ok": True,
                "updated_at": now_s,
                "rooms": [
                    {"room_key": "T#", "mode": "tag", "human_count": 1, "ai_count": 0, "max_seats": 4, "in_duel": False},
                    {"room_key": "S#", "mode": "single", "human_count": 1, "ai_count": 1, "max_seats": 2, "in_duel": False},
                ],
            }
            assert _pick_auto_follow_rooms(snap_tag, max_count=4, now_ts=now_s) == ["T#", "T#", "T#"]
            assert _pick_auto_follow_rooms(snap_tag, active_counts={"T#": 1}, max_count=4, now_ts=now_s) == ["T#", "T#"]
            assert _pick_auto_follow_rooms(snap_tag, active_counts={"T#": 2}, max_count=4, now_ts=now_s) == ["T#"]
            assert _pick_auto_follow_rooms(snap_tag, active_counts={"T#": 3}, max_count=4, now_ts=now_s) == []
            assert _pick_auto_follow_rooms(snap_tag, max_count=2, now_ts=now_s) == ["T#", "T#"]
            snap_tag_2h = {
                "ok": True,
                "updated_at": now_s,
                "rooms": [
                    {"room_key": "T#abc", "mode": "tag", "human_count": 2, "ai_count": 1, "max_seats": 4, "in_duel": False},
                    {"room_key": "S#pk", "mode": "single", "human_count": 1, "ai_count": 0, "max_seats": 2, "in_duel": False},
                ],
            }
            assert _pick_auto_follow_rooms(snap_tag_2h, max_count=4, now_ts=now_s) == ["T#abc", "S#pk"]
            # Distinct AI nickname allocation (all start with YGO_AI for tcp_host yield recognition)
            state._auto_room_slot_meta["T#@1"] = {"room_key": "T#", "name": "YGO_AI"}
            state.auto_room_sessions["T#@1"] = None  # type: ignore[assignment]
            assert state._next_ai_name_for_room_locked("T#") == "YGO_AI_2"
            state.auto_room_sessions.clear()
            state._auto_room_slot_meta.clear()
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
        "remote_probe_and_auth_lock": "PASS",
        "tag_2v2_ai_autofill": "PASS",
    }, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="ygo-duel-ai local zero-dependency WebUI console.")
    parser.add_argument("--port", type=int, default=DEFAULT_WEBUI_PORT)
    parser.add_argument("--no-open", action="store_true", help="Do not open browser automatically")
    parser.add_argument("--token", type=str, default=os.environ.get("YGO_WEBUI_TOKEN", ""), help="Optional remote access password")
    parser.add_argument("--train-dir", type=str, default=os.environ.get("YGO_TRAIN_WORK_DIR", ""), help="Live RL work directory to monitor (default: data/selfplay/m19_text_v2)")
    parser.add_argument("--diy-root", type=str, default=str(diy_sandbox.DEFAULT_DIY_ROOT), help="M18: DIY workspace root directory")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    state = WebUIState(initial_token=args.token, train_work_dir=args.train_dir, diy_root=Path(args.diy_root))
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
