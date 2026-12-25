#!/usr/bin/env python3
"""Zero-dependency Windows CMD / PowerShell interactive TUI for ygo-duel-ai.

Features:
  - Read-only deck pool scanner across D:\\game\\MDPro3\\deck, assets/decks, assets/decks/pool
  - Read-only MDPro3 banlist (lflist_merged.conf / fallback assets/lflist.conf) legality check
  - Auto-watch target host:port and auto-join MDPro3 rooms via ygo_tcp_bridge.py
  - In-lobby hot deck swap (D) and hot seat switch (S: duelist <-> observer, T: toggle_seat)
  - Live duel HUD (turn/phase, LP, win-prob bar, latency, empty-chain short-circuits, Top-3 advice)
  - Dual-track live recording (.yrp + .advice.jsonl + .summary.json) & post-duel turning-point review
  - Replay viewer (data/replays/live & read-only D:\\game\\MDPro3\\replay) with C++ --analyze-yrp-json
  - One-click MCP diplomat JSON snippet display
  - Config persistence (data/tui_last_config.json)
  - Non-interactive --self-test verification mode
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

try:
    import msvcrt  # type: ignore
except ImportError:
    msvcrt = None  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = REPO_ROOT / "scripts"
BRIDGE_SCRIPT = SCRIPT_DIR / "ygo_tcp_bridge.py"
DEFAULT_HARNESS = REPO_ROOT / "build" / "headless_harness.exe"
DEFAULT_CDB = REPO_ROOT / "assets" / "cards.cdb"
REPO_LFLIST = REPO_ROOT / "assets" / "lflist.conf"
REPO_DECKS_DIR = REPO_ROOT / "assets" / "decks"
REPO_POOL_DIR = REPO_ROOT / "assets" / "decks" / "pool"
DEFAULT_CONFIG_PATH = REPO_ROOT / "data" / "tui_last_config.json"
DEFAULT_RECORD_DIR = REPO_ROOT / "data" / "replays" / "live"

MDPRO3_ROOT = Path(r"D:\game\MDPro3")
MDPRO3_DECK_DIR = MDPRO3_ROOT / "deck"
MDPRO3_REPLAY_DIR = MDPRO3_ROOT / "replay"
MDPRO3_LFLIST = MDPRO3_ROOT / "Data" / "lflist_merged.conf"

DEFAULT_MODEL = "data/selfplay/m95_teacher_4m/models/champion.onnx"
DEFAULT_DECK = "assets/decks/fire_king_p0.ydk"

DEFAULT_CONFIG: Dict[str, Any] = {
    "host": "127.0.0.1",
    "port": 7911,
    "name": "YGO_AI",
    "mode": "auto",  # auto | copilot | copilot_observer
    "persona": "normal",  # instant | casual | normal | serious | tryhard
    "deck": DEFAULT_DECK,
    "model": DEFAULT_MODEL,
    "turn_order": "auto",  # auto | first | second
    "hand_choice": "random",  # random | rock | paper | scissors
    "room_pass": "",
    "auto_connect": True,
    "record_dir": "data/replays/live",
    "top_k": 3,
}

PERSONA_ORDER: Tuple[str, ...] = ("instant", "casual", "normal", "serious", "tryhard")

PERSONA_LABELS: Dict[str, str] = {
    "instant": "极速测试 (无延迟)",
    "casual": "休闲 (轻松娱乐)",
    "normal": "进阶 (拟人推荐)",
    "serious": "认真 (高强对局)",
    "tryhard": "全力 (深度搜索)",
}

PHASE_NAMES: Dict[int, str] = {
    0x0001: "DP",
    0x0002: "SP",
    0x0004: "M1",
    0x0008: "BP",
    0x0010: "BStart",
    0x0020: "BStep",
    0x0040: "Dam",
    0x0080: "DamCal",
    0x0100: "M2",
    0x0200: "EP",
}

MODE_LABELS: Dict[str, str] = {
    "auto": "自动出牌 (auto)",
    "copilot": "参谋提示 (copilot)",
    "copilot_observer": "观战参谋 (只读)",
}

TURN_ORDER_LABELS: Dict[str, str] = {
    "auto": "自动",
    "first": "先攻",
    "second": "后攻",
}

HAND_CHOICE_LABELS: Dict[str, str] = {
    "random": "随机",
    "rock": "石头",
    "scissors": "剪刀",
    "paper": "布",
}


# ---------------------------------------------------------------------------
# Terminal / ANSI helpers
# ---------------------------------------------------------------------------

def enable_ansi_vt100() -> bool:
    """Enable VT100 ANSI escape processing on Windows consoles; safe fallback otherwise."""
    if not sys.stdout.isatty():
        return False
    if os.name != "nt":
        return True
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        if handle in (0, -1):
            return False
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
        if (mode.value & ENABLE_VIRTUAL_TERMINAL_PROCESSING) == 0:
            if not kernel32.SetConsoleMode(handle, mode.value | ENABLE_VIRTUAL_TERMINAL_PROCESSING):
                return False
        return True
    except Exception:
        return False


class Style:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _c(self, code: str, text: str) -> str:
        if not self.enabled:
            return text
        return f"\x1b[{code}m{text}\x1b[0m"

    def bold(self, text: str) -> str:
        return self._c("1", text)

    def dim(self, text: str) -> str:
        return self._c("2", text)

    def cyan(self, text: str) -> str:
        return self._c("36", text)

    def green(self, text: str) -> str:
        return self._c("32", text)

    def yellow(self, text: str) -> str:
        return self._c("33", text)

    def red(self, text: str) -> str:
        return self._c("31", text)

    def magenta(self, text: str) -> str:
        return self._c("35", text)

    def white(self, text: str) -> str:
        return self._c("97", text)


def clear_screen(ansi_enabled: bool) -> None:
    if ansi_enabled:
        sys.stdout.write("\x1b[2J\x1b[3J\x1b[H")
        sys.stdout.flush()
    elif os.name == "nt" and sys.stdout.isatty():
        os.system("cls")
    else:
        print("\n" * 2)


def get_term_width(default: int = 96) -> int:
    try:
        cols = shutil.get_terminal_size((default, 30)).columns
        return max(60, min(cols, 160))
    except Exception:
        return default


def char_width(ch: str) -> int:
    if unicodedata.combining(ch):
        return 0
    eaw = unicodedata.east_asian_width(ch)
    return 2 if eaw in ("W", "F") else 1


def display_width(text: str) -> int:
    # Strip basic ANSI escapes before measuring
    out = 0
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "\x1b" and i + 1 < n and text[i + 1] == "[":
            j = i + 2
            while j < n and not ("@" <= text[j] <= "~"):
                j += 1
            i = j + 1
            continue
        out += char_width(text[i])
        i += 1
    return out


def truncate_display(text: str, max_w: int) -> str:
    if display_width(text) <= max_w:
        return text
    if max_w <= 2:
        return text[:max_w]
    res: List[str] = []
    cur = 0
    for ch in text:
        w = char_width(ch)
        if cur + w > max_w - 1:
            break
        res.append(ch)
        cur += w
    res.append("…")
    return "".join(res)


def format_phase(phase: int) -> str:
    return PHASE_NAMES.get(int(phase), f"0x{int(phase):X}")


def make_bar(prob: float, width: int = 24) -> str:
    p = max(0.0, min(1.0, float(prob)))
    filled = int(round(p * width))
    return "█" * filled + "░" * (width - filled)


def read_key(timeout_s: float = 0.1) -> Optional[str]:
    """Non-blocking key read on Windows via msvcrt (handles scan codes & VT100 CSI)."""
    if msvcrt is not None and sys.stdin.isatty():
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch in ("\x00", "\xe0"):
                    ext = msvcrt.getwch()
                    mapping = {
                        "H": "UP",
                        "P": "DOWN",
                        "K": "LEFT",
                        "M": "RIGHT",
                        "I": "PGUP",
                        "Q": "PGDN",
                        "G": "HOME",
                        "O": "END",
                    }
                    return mapping.get(ext, "")
                if ch == "\x03":
                    raise KeyboardInterrupt
                if ch in ("\r", "\n"):
                    return "ENTER"
                if ch == "\x1b":
                    esc_wait = time.monotonic() + 0.015
                    while not msvcrt.kbhit() and time.monotonic() < esc_wait:
                        time.sleep(0.002)
                    if msvcrt.kbhit():
                        nxt = msvcrt.getwch()
                        if nxt == "[":
                            seq = ""
                            seq_wait = time.monotonic() + 0.02
                            while len(seq) < 6:
                                if not msvcrt.kbhit():
                                    if time.monotonic() >= seq_wait:
                                        break
                                    time.sleep(0.002)
                                    continue
                                c2 = msvcrt.getwch()
                                seq += c2
                                if c2.isalpha() or c2 == "~":
                                    break
                            vt_map = {
                                "A": "UP",
                                "B": "DOWN",
                                "C": "RIGHT",
                                "D": "LEFT",
                                "5~": "PGUP",
                                "6~": "PGDN",
                                "H": "HOME",
                                "1~": "HOME",
                                "F": "END",
                                "4~": "END",
                            }
                            return vt_map.get(seq, "")
                    return "ESC"
                if ch in ("\x08", "\x7f"):
                    return "BACKSPACE"
                return ch
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.02)
    time.sleep(max(0.0, timeout_s))
    return None


def wait_any_key(prompt: str = "按任意键返回...") -> None:
    print(f"\n{prompt}", flush=True)
    if msvcrt is not None and sys.stdin.isatty():
        while msvcrt.kbhit():
            msvcrt.getwch()
        read_key(timeout_s=3600.0)
    else:
        try:
            input()
        except EOFError:
            pass


def prompt_line(label: str, default: str = "") -> str:
    hint = f" [{default}]" if default else ""
    try:
        val = input(f"{label}{hint}: ").strip()
    except (EOFError, KeyboardInterrupt):
        return default
    return val if val else default


def _to_display_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except Exception:
        return str(path)


def _resolve_path(p_str: str) -> Path:
    p = Path(p_str)
    if p.is_absolute():
        return p
    return REPO_ROOT / p


def _python_exe() -> str:
    venv_py = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_py.is_file():
        return str(venv_py)
    return sys.executable or "python"


# ---------------------------------------------------------------------------
# Config persistence
# ---------------------------------------------------------------------------

def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    if config_path.is_file():
        try:
            raw = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if k in cfg:
                        cfg[k] = v
        except Exception:
            pass
    # Normalize types
    try:
        cfg["port"] = max(1, min(65535, int(cfg["port"])))
    except Exception:
        cfg["port"] = 7911
    try:
        cfg["top_k"] = max(1, min(5, int(cfg["top_k"])))
    except Exception:
        cfg["top_k"] = 3
    if cfg.get("mode") not in MODE_LABELS:
        cfg["mode"] = "auto"
    if cfg.get("persona") not in PERSONA_LABELS:
        cfg["persona"] = "normal"
    if cfg.get("turn_order") not in TURN_ORDER_LABELS:
        cfg["turn_order"] = "auto"
    if cfg.get("hand_choice") not in HAND_CHOICE_LABELS:
        cfg["hand_choice"] = "random"
    cfg["auto_connect"] = bool(cfg.get("auto_connect", True))
    return cfg


def save_config(cfg: Dict[str, Any], config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = config_path.with_suffix(config_path.suffix + ".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(config_path)


# ---------------------------------------------------------------------------
# Read-only CDB, LFLIST, deck & model scanners
# ---------------------------------------------------------------------------

def load_card_db(cdb_path: Path = DEFAULT_CDB) -> Tuple[Dict[int, str], Dict[int, int]]:
    """Read-only load of card names (texts.name) and aliases (datas.alias)."""
    names: Dict[int, str] = {}
    aliases: Dict[int, int] = {}
    if not cdb_path.is_file():
        return names, aliases
    conn: Optional[sqlite3.Connection] = None
    try:
        uri = f"file:{quote(cdb_path.resolve().as_posix(), safe=':/')}?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        except sqlite3.Error:
            conn = sqlite3.connect(str(cdb_path), timeout=2.0)
        for row in conn.execute("SELECT id, name FROM texts").fetchall():
            if row[0] is not None and row[1] is not None:
                names[int(row[0])] = str(row[1])
        try:
            for row in conn.execute("SELECT id, alias FROM datas").fetchall():
                if row[0] is not None and row[1]:
                    al = int(row[1])
                    if al > 0:
                        aliases[int(row[0])] = al
        except sqlite3.Error:
            pass
    except Exception:
        pass
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return names, aliases


def parse_lflist_file(lflist_path: Path) -> List[Tuple[str, Dict[int, int]]]:
    """Parse YGOPro/MDPro3 lflist conf into [(list_name, {code: max_count})]."""
    lists: List[Tuple[str, Dict[int, int]]] = []
    if not lflist_path.is_file():
        return lists
    cur_name: Optional[str] = None
    cur_map: Dict[int, int] = {}
    try:
        text = lflist_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return lists
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("!"):
            if cur_name is not None:
                lists.append((cur_name, cur_map))
            cur_name = line[1:].strip() or "Unnamed"
            cur_map = {}
            continue
        if line.startswith("#") or cur_name is None:
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit():
            try:
                code = int(parts[0])
                lim = int(parts[1])
                if 0 <= lim <= 3:
                    cur_map[code] = lim
            except ValueError:
                continue
    if cur_name is not None:
        lists.append((cur_name, cur_map))
    return lists


def _safe_is_file(p: Path) -> bool:
    try:
        return p.is_file()
    except OSError:
        return False


def _safe_is_dir(p: Path) -> bool:
    try:
        return p.is_dir()
    except OSError:
        return False


def load_lflists() -> Tuple[str, List[Tuple[str, Dict[int, int]]]]:
    if _safe_is_file(MDPRO3_LFLIST):
        parsed = parse_lflist_file(MDPRO3_LFLIST)
        if parsed:
            return str(MDPRO3_LFLIST), parsed
    if _safe_is_file(REPO_LFLIST):
        parsed = parse_lflist_file(REPO_LFLIST)
        if parsed:
            return _to_display_rel(REPO_LFLIST), parsed
    return "", []


def parse_ydk_counts(deck_path: Path) -> Tuple[List[int], List[int], List[int]]:
    main_c: List[int] = []
    extra_c: List[int] = []
    side_c: List[int] = []
    section = "none"
    try:
        text = deck_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return main_c, extra_c, side_c
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            continue
        if s == "#main":
            section = "main"
            continue
        if s == "#extra":
            section = "extra"
            continue
        if s == "!side":
            section = "side"
            continue
        if s.startswith("#"):
            continue
        if s.isdigit():
            code = int(s)
            if section == "main":
                main_c.append(code)
            elif section == "extra":
                extra_c.append(code)
            elif section == "side":
                side_c.append(code)
    return main_c, extra_c, side_c


def check_deck_legality(
    main_codes: List[int],
    extra_codes: List[int],
    side_codes: List[int],
    lflists: List[Tuple[str, Dict[int, int]]],
    card_names: Dict[int, str],
    card_aliases: Dict[int, int],
) -> Dict[str, Any]:
    all_codes = main_codes + extra_codes + side_codes
    # Group alt-art cards under alias when counting total copies
    canon_counts: Dict[int, int] = {}
    canon_sample: Dict[int, int] = {}
    for code in all_codes:
        canon = card_aliases.get(code, code)
        canon_counts[canon] = canon_counts.get(canon, 0) + 1
        canon_sample.setdefault(canon, code)

    per_list_violations: List[Tuple[str, int]] = []
    details: List[Dict[str, Any]] = []
    primary_violations = 0
    max_violations = 0

    for idx, (lf_name, lf_map) in enumerate(lflists):
        v_count = 0
        for canon, cnt in canon_counts.items():
            sample_code = canon_sample[canon]
            # Strictest limit among code, sample_code, and alias
            lim = 3
            if canon in lf_map:
                lim = min(lim, lf_map[canon])
            if sample_code in lf_map:
                lim = min(lim, lf_map[sample_code])
            if cnt > lim:
                excess = cnt - lim
                v_count += excess
                details.append(
                    {
                        "list_name": lf_name,
                        "code": sample_code,
                        "canon": canon,
                        "name": card_names.get(sample_code) or card_names.get(canon) or str(sample_code),
                        "count": cnt,
                        "limit": lim,
                        "excess": excess,
                    }
                )
        per_list_violations.append((lf_name, v_count))
        if idx == 0:
            primary_violations = v_count
        if v_count > max_violations:
            max_violations = v_count

    display_v = primary_violations if primary_violations > 0 else max_violations
    if max_violations == 0:
        badge = "✅ 0违规"
        ok_all = True
    elif primary_violations > 0:
        badge = f"⚠️ 需选N/A (违规{display_v}张)"
        ok_all = False
    else:
        badge = f"⚠️ 需选N/A (他表违规{display_v}张)"
        ok_all = False

    return {
        "main": len(main_codes),
        "extra": len(extra_codes),
        "side": len(side_codes),
        "ok_all": ok_all,
        "primary_violations": primary_violations,
        "max_violations": max_violations,
        "badge": badge,
        "per_list": per_list_violations,
        "violations": details,
    }


def scan_decks(
    lflists: List[Tuple[str, Dict[int, int]]],
    card_names: Dict[int, str],
    card_aliases: Dict[int, int],
    mdpro3_deck_dir: Path = MDPRO3_DECK_DIR,
    repo_decks_dir: Path = REPO_DECKS_DIR,
    repo_pool_dir: Path = REPO_POOL_DIR,
) -> List[Dict[str, Any]]:
    """Read-only scan of MDPro3 and repository .ydk deck pools."""
    sources: List[Tuple[str, Path]] = [
        ("MDPro3", mdpro3_deck_dir),
        ("Repo", repo_decks_dir),
        ("Repo", repo_pool_dir),
    ]
    seen_paths = set()
    decks: List[Dict[str, Any]] = []
    for source_tag, folder in sources:
        if not _safe_is_dir(folder):
            continue
        try:
            files = sorted(folder.glob("*.ydk"), key=lambda p: p.name.lower())
        except Exception:
            continue
        for fp in files:
            try:
                norm = str(fp.resolve()).lower()
            except Exception:
                norm = str(fp).lower()
            if norm in seen_paths or not fp.is_file():
                continue
            seen_paths.add(norm)
            mc, ec, sc = parse_ydk_counts(fp)
            legality = check_deck_legality(mc, ec, sc, lflists, card_names, card_aliases)
            path_str = str(fp) if source_tag == "MDPro3" else _to_display_rel(fp)
            decks.append(
                {
                    "source": source_tag,
                    "name": fp.stem,
                    "filename": fp.name,
                    "path": path_str,
                    "abs_path": str(fp.resolve()),
                    **legality,
                }
            )
    return decks


def scan_models(repo_root: Path = REPO_ROOT) -> List[str]:
    found: List[str] = []
    seen = set()
    patterns = [
        repo_root / "data" / "selfplay",
        repo_root / "models",
    ]
    if patterns[0].is_dir():
        for p in sorted(patterns[0].rglob("champion.onnx")):
            rel = p.resolve().relative_to(repo_root.resolve()).as_posix()
            if rel not in seen:
                seen.add(rel)
                found.append(rel)
    if patterns[1].is_dir():
        for p in sorted(patterns[1].glob("*.onnx")):
            rel = p.resolve().relative_to(repo_root.resolve()).as_posix()
            if rel not in seen:
                seen.add(rel)
                found.append(rel)
    return found


def find_deck_info(deck_path_str: str, decks: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not deck_path_str:
        return None
    target_abs = ""
    try:
        target_abs = str(_resolve_path(deck_path_str).resolve()).lower()
    except Exception:
        target_abs = deck_path_str.lower()
    for d in decks:
        if d["abs_path"].lower() == target_abs or d["path"].lower() == deck_path_str.lower():
            return d
    return None


# ---------------------------------------------------------------------------
# Replay / advice analysis & C++ --analyze-yrp-json integration
# ---------------------------------------------------------------------------

def _format_candidate_brief(cand: Dict[str, Any]) -> str:
    cat = str(cand.get("category", "act"))
    cname = str(cand.get("card_name", "") or "").strip()
    code = int(cand.get("card_code", 0) or 0)
    prior = float(cand.get("prior", 0.0) or 0.0) * 100.0
    qv = float(cand.get("q_value", 0.0) or 0.0) * 100.0
    label = f"{cname}" if cname else (f"code={code}" if code else "-")
    return f"{cat}: {label} (P={prior:.1f}% Q={qv:.1f}%)"


def analyze_advice_jsonl(
    advice_path: Path,
    summary: Optional[Dict[str, Any]] = None,
    top_turning_points: int = 3,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    if advice_path and advice_path.is_file():
        for line in advice_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict) and isinstance(obj.get("advice"), dict):
                    rows.append(obj)
            except Exception:
                continue

    latencies: List[float] = []
    turning_candidates: List[Dict[str, Any]] = []
    prev_wp: Optional[float] = None
    last_lp: List[int] = [8000, 8000]
    max_turn = 0

    for idx, row in enumerate(rows):
        adv = row["advice"]
        tel = adv.get("telemetry") if isinstance(adv.get("telemetry"), dict) else {}
        if "search_ms" in tel:
            try:
                latencies.append(float(tel["search_ms"]))
            except Exception:
                pass
        turn = int(row.get("turn", 0) or 0)
        max_turn = max(max_turn, turn)
        phase = int(row.get("phase", 0) or 0)
        lp = row.get("lp")
        if isinstance(lp, list) and len(lp) >= 2:
            last_lp = [int(lp[0]), int(lp[1])]
        wp = float(adv.get("root_win_prob", 0.5) or 0.5)
        cands = adv.get("candidates") if isinstance(adv.get("candidates"), list) else []
        top1_desc = _format_candidate_brief(cands[0]) if cands else str(row.get("decision_type", "decision"))
        alt_descs = [_format_candidate_brief(c) for c in cands[1:3]]

        if prev_wp is not None:
            delta = wp - prev_wp
            turning_candidates.append(
                {
                    "step": idx + 1,
                    "turn": turn,
                    "phase": phase,
                    "phase_name": format_phase(phase),
                    "decision_type": str(row.get("decision_type", "")),
                    "prev_win_prob": round(prev_wp, 6),
                    "win_prob": round(wp, 6),
                    "delta": round(delta, 6),
                    "abs_delta": abs(delta),
                    "action": top1_desc,
                    "alternatives": alt_descs,
                    "lp": list(last_lp),
                }
            )
        prev_wp = wp

    turning_candidates.sort(key=lambda x: (-x["abs_delta"], x["step"]))
    top_tps = turning_candidates[: max(1, top_turning_points)]
    for item in top_tps:
        item.pop("abs_delta", None)

    avg_ms = (sum(latencies) / len(latencies)) if latencies else 0.0
    max_ms = max(latencies) if latencies else 0.0
    s = summary or {}
    winner = s.get("winner")
    perspective = int(s.get("perspective_player", rows[-1].get("perspective_player", 0) if rows else 0) or 0)
    is_obs = bool(s.get("is_observer", False))
    if winner is None:
        outcome_label = "未决 / 进行中断"
    elif is_obs:
        outcome_label = f"观战结束 (胜方 P{winner})"
    elif int(winner) == (perspective & 1):
        outcome_label = f"胜 (P{winner})"
    else:
        outcome_label = f"负 (胜方 P{winner})"

    return {
        "advice_path": str(advice_path) if advice_path else "",
        "total_decisions": len(rows),
        "turns": int(s.get("turns", max_turn) or max_turn),
        "lp": s.get("lp", last_lp),
        "winner": winner,
        "outcome_label": outcome_label,
        "avg_ms": round(float(s.get("avg_advise_ms", avg_ms) or avg_ms), 2),
        "max_ms": round(float(s.get("max_advise_ms", max_ms) or max_ms), 2),
        "retries_seen": int(s.get("retries_seen", 0) or 0),
        "retries_recovered": int(s.get("retries_recovered", 0) or 0),
        "empty_chains_shortcircuited": int(s.get("empty_chains_shortcircuited", 0) or 0),
        "replay_yrp": str(s.get("replay_yrp", "") or ""),
        "turning_points": top_tps,
    }


def run_yrp_deep_analysis(
    yrp_path: Path,
    model_path: str = DEFAULT_MODEL,
    blunder_threshold: float = -0.15,
) -> Dict[str, Any]:
    if not yrp_path.is_file():
        return {"ok": False, "error": f"录像文件不存在: {yrp_path}"}
    if not DEFAULT_HARNESS.is_file():
        return {"ok": False, "error": f"未找到 C++ 内核: {DEFAULT_HARNESS}"}
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    tmp_path: Optional[Path] = None
    try:
        import parse_yrp_to_jsonl  # type: ignore

        parsed = parse_yrp_to_jsonl.parse_yrp_bytes(yrp_path.read_bytes(), source_name=yrp_path.name)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump(parsed, tf, ensure_ascii=False)
            tmp_path = Path(tf.name)
        model_arg = model_path
        mp = _resolve_path(model_path)
        if mp.is_file():
            model_arg = _to_display_rel(mp)
        cmd = [
            str(DEFAULT_HARNESS),
            "--analyze-yrp-json", str(tmp_path),
            "--p0-onnx-model", model_arg,
            "--blunder-threshold", f"{blunder_threshold:g}",
        ]
        proc = subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            cwd=str(REPO_ROOT),
            timeout=120,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[:500]
            return {"ok": False, "error": f"内核返回错误 (rc={proc.returncode}): {err}"}
        data = json.loads(proc.stdout)
        data["source_yrp"] = str(yrp_path)
        return data
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def scan_replays(record_dir: Path = DEFAULT_RECORD_DIR, mdpro3_replay_dir: Path = MDPRO3_REPLAY_DIR) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    # Live recorded sessions grouped by prefix
    if record_dir.is_dir():
        groups: Dict[str, Dict[str, Any]] = {}
        for fp in record_dir.iterdir():
            if not fp.is_file():
                continue
            name = fp.name
            if name.endswith(".summary.json"):
                prefix = name[: -len(".summary.json")]
                g = groups.setdefault(prefix, {"source": "Live", "prefix": prefix, "mtime": 0.0, "summary_path": None, "advice_path": None, "yrp_path": None})
                g["summary_path"] = fp
                g["mtime"] = max(g["mtime"], fp.stat().st_mtime)
            elif name.endswith(".advice.jsonl"):
                prefix = name[: -len(".advice.jsonl")]
                g = groups.setdefault(prefix, {"source": "Live", "prefix": prefix, "mtime": 0.0, "summary_path": None, "advice_path": None, "yrp_path": None})
                g["advice_path"] = fp
                g["mtime"] = max(g["mtime"], fp.stat().st_mtime)
            elif name.endswith(".yrp"):
                prefix = name[: -len(".yrp")]
                g = groups.setdefault(prefix, {"source": "Live", "prefix": prefix, "mtime": 0.0, "summary_path": None, "advice_path": None, "yrp_path": None})
                g["yrp_path"] = fp
                g["mtime"] = max(g["mtime"], fp.stat().st_mtime)
        items.extend(groups.values())

    # Read-only MDPro3 replays
    if _safe_is_dir(mdpro3_replay_dir):
        try:
            for fp in mdpro3_replay_dir.iterdir():
                if not fp.is_file():
                    continue
                if fp.suffix.lower() in (".yrp", ".yrp3d"):
                    items.append(
                        {
                            "source": "MDPro3",
                            "prefix": fp.name,
                            "mtime": fp.stat().st_mtime,
                            "summary_path": None,
                            "advice_path": None,
                            "yrp_path": fp,
                        }
                    )
        except Exception:
            pass

    items.sort(key=lambda x: x["mtime"], reverse=True)
    return items


def build_mcp_config_snippet(repo_root: Path = REPO_ROOT, python_exe: Optional[str] = None) -> Dict[str, Any]:
    py = python_exe or _python_exe()
    server = str((repo_root / "scripts" / "mcp_diplomat_server.py").resolve())
    return {
        "mcpServers": {
            "ygo-duel-ai": {
                "command": py,
                "args": [server],
                "env": {
                    "PYTHONUTF8": "1",
                    "PYTHONUNBUFFERED": "1",
                },
            }
        }
    }


# ---------------------------------------------------------------------------
# Port monitor & Bridge subprocess wrapper
# ---------------------------------------------------------------------------

def probe_tcp_port(host: str, port: int, timeout_s: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


class PortMonitor:
    def __init__(self, host: str, port: int, interval_s: float = 1.0) -> None:
        self.host = host
        self.port = port
        self.interval_s = interval_s
        self.is_open = False
        self.last_check_ts = 0.0
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def set_target(self, host: str, port: int) -> None:
        with self._lock:
            self.host = host
            self.port = port
            self.is_open = False

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            with self._lock:
                h, p = self.host, self.port
            ok = probe_tcp_port(h, p, timeout_s=0.5)
            with self._lock:
                if h == self.host and p == self.port:
                    self.is_open = ok
                    self.last_check_ts = time.time()
            self._stop_evt.wait(self.interval_s)

    def stop(self) -> None:
        self._stop_evt.set()


class BridgeSession:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = dict(cfg)
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="ygo_tui_status_"))
        self.status_file = self._tmp_dir / "bridge_status.json"
        self.proc: Optional[subprocess.Popen[str]] = None
        self.stderr_tail: List[str] = []
        self._stderr_lock = threading.Lock()
        self._advice_cache_path = ""
        self._advice_cache_size = 0
        self._advice_history: List[Dict[str, Any]] = []

    def build_cmd(self) -> List[str]:
        raw_mode = str(self.cfg.get("mode", "auto"))
        bridge_mode = "auto" if raw_mode == "auto" else "copilot"
        is_obs = raw_mode == "copilot_observer"
        rec_dir = str(self.cfg.get("record_dir", "data/replays/live") or "data/replays/live")
        rec_dir_abs = str(_resolve_path(rec_dir))
        deck_arg = str(self.cfg.get("deck", DEFAULT_DECK) or DEFAULT_DECK)
        model_arg = str(self.cfg.get("model", DEFAULT_MODEL) or DEFAULT_MODEL)
        cdb_arg = str(self.cfg.get("cdb_path", "") or str(DEFAULT_CDB))
        extra_script_arg = str(self.cfg.get("extra_script_dir", "") or "")
        card_ir_arg = str(self.cfg.get("card_ir", "") or "")
        persona_arg = str(self.cfg.get("persona", "normal") or "normal")
        if persona_arg not in PERSONA_LABELS:
            persona_arg = "normal"

        cmd = [
            _python_exe(),
            str(BRIDGE_SCRIPT),
            "--host", str(self.cfg.get("host", "127.0.0.1")),
            "--port", str(int(self.cfg.get("port", 7911))),
            "--name", str(self.cfg.get("name", "YGO_AI")),
            "--deck", deck_arg,
            "--model", model_arg,
            "--harness", str(DEFAULT_HARNESS),
            "--cdb", cdb_arg,
            "--mode", bridge_mode,
            "--persona", persona_arg,
            "--top-k", str(int(self.cfg.get("top_k", 3))),
            "--turn-order", str(self.cfg.get("turn_order", "auto")),
            "--hand-choice", str(self.cfg.get("hand_choice", "random")),
            "--status-file", str(self.status_file),
            "--record-dir", rec_dir_abs,
            "--control-stdin",
            "--timeout", "1800",
        ]
        if extra_script_arg:
            cmd += ["--extra-script-dir", extra_script_arg]
        if card_ir_arg:
            cmd += ["--card-ir", card_ir_arg]
        room_pass = str(self.cfg.get("room_pass", "") or "")
        if room_pass:
            cmd += ["--pass", room_pass]
        if is_obs:
            cmd += ["--observer"]
        return cmd

    def start(self) -> None:
        cmd = self.build_cmd()

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"

        self.proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        threading.Thread(target=self._drain_stderr, daemon=True).start()

    def _drain_stderr(self) -> None:
        if self.proc is None or self.proc.stderr is None:
            return
        for line in self.proc.stderr:
            s = line.strip()
            if not s:
                continue
            with self._stderr_lock:
                self.stderr_tail.append(s)
                if len(self.stderr_tail) > 10:
                    del self.stderr_tail[:-10]

    def get_stderr_tail(self) -> List[str]:
        with self._stderr_lock:
            return list(self.stderr_tail)

    def send_cmd(self, payload: Dict[str, Any]) -> bool:
        if self.proc is None or self.proc.poll() is not None or self.proc.stdin is None:
            return False
        try:
            self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            return True
        except Exception:
            return False

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def read_status(self) -> Dict[str, Any]:
        if not self.status_file.is_file():
            return {}
        try:
            return json.loads(self.status_file.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def read_recent_advice(self, advice_path_str: str, limit: int = 8) -> List[Dict[str, Any]]:
        if not advice_path_str:
            return []
        p = Path(advice_path_str)
        if not p.is_file():
            return []
        try:
            sz = p.stat().st_size
            if advice_path_str != self._advice_cache_path or sz != self._advice_cache_size:
                rows: List[Dict[str, Any]] = []
                for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                        if isinstance(obj, dict) and isinstance(obj.get("advice"), dict):
                            rows.append(obj)
                    except Exception:
                        continue
                self._advice_cache_path = advice_path_str
                self._advice_cache_size = sz
                self._advice_history = rows
        except Exception:
            return self._advice_history[-limit:]
        return self._advice_history[-limit:]

    def stop(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                self.send_cmd({"cmd": "quit"})
                try:
                    self.proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self.proc.terminate()
                    try:
                        self.proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        self.proc.kill()
                        self.proc.wait(timeout=1.0)
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
            except Exception:
                pass
            try:
                if self.proc.stderr:
                    self.proc.stderr.close()
            except Exception:
                pass

    def cleanup_temp(self) -> None:
        try:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Interactive TUI screens
# ---------------------------------------------------------------------------

class YgoTuiApp:
    def __init__(self) -> None:
        self.ansi = enable_ansi_vt100()
        self.st = Style(self.ansi)
        self.cfg = load_config()
        self.card_names, self.card_aliases = load_card_db()
        self.lflist_source, self.lflists = load_lflists()
        self.decks = scan_decks(self.lflists, self.card_names, self.card_aliases)
        self.models = scan_models()
        self.monitor = PortMonitor(str(self.cfg["host"]), int(self.cfg["port"]), interval_s=1.0)
        self.suppress_auto_until_close = False
        self.last_status_msg = ""

    def refresh_assets(self) -> None:
        self.lflist_source, self.lflists = load_lflists()
        self.decks = scan_decks(self.lflists, self.card_names, self.card_aliases)
        self.models = scan_models()

    def _deck_summary_line(self) -> str:
        info = find_deck_info(str(self.cfg["deck"]), self.decks)
        if info is None:
            return f"{Path(str(self.cfg['deck'])).name} (未在扫描池中找到)"
        badge = self.st.green(info["badge"]) if info["ok_all"] else self.st.yellow(info["badge"])
        return f"[{info['source']}] {info['name']} ({info['main']}/{info['extra']}/{info['side']})  {badge}"

    def _render_header(self, title: str = "ygo-duel-ai 控制台 M10.8") -> None:
        w = get_term_width()
        line = "═" * min(w - 2, 92)
        print(self.st.cyan(f"╔{line}╗"))
        print(self.st.cyan("║ ") + self.st.bold(self.st.white(title)))
        port_badge = self.st.green("🟢 房间已就绪") if self.monitor.is_open else self.st.red("🔴 等待建房")
        auto_badge = self.st.green("开") if self.cfg.get("auto_connect") else self.st.yellow("关")
        print(self.st.cyan("║ ") + f"目标: {self.cfg['host']}:{self.cfg['port']} [{port_badge}]  |  自动守候: {auto_badge}  |  模式: {MODE_LABELS.get(str(self.cfg['mode']), self.cfg['mode'])}")
        print(self.st.cyan("║ ") + f"卡组: {self._deck_summary_line()}")
        model_name = Path(str(self.cfg["model"])).parent.parent.name + "/" + Path(str(self.cfg["model"])).name if "selfplay" in str(self.cfg["model"]) else str(self.cfg["model"])
        persona_key = str(self.cfg.get("persona", "normal") or "normal")
        persona_label = PERSONA_LABELS.get(persona_key, PERSONA_LABELS["normal"])
        print(self.st.cyan("║ ") + f"模型: {model_name}  |  拟人难度: {self.st.magenta(persona_label)}  |  先后攻: {TURN_ORDER_LABELS.get(str(self.cfg['turn_order']), '自动')}  |  猜拳: {HAND_CHOICE_LABELS.get(str(self.cfg['hand_choice']), '随机')}")
        print(self.st.cyan(f"╚{line}╝"))

    def run(self) -> int:
        if not sys.stdin.isatty():
            print("检测到非交互终端 (no TTY)，请使用 --self-test 或在 Windows CMD/PowerShell 中运行。")
            return 0
        try:
            menu_items = [
                ("1", "启动 / 守候对局", "connect"),
                ("2", "选择卡组 (MDPro3 + 本仓只读)", "deck"),
                ("3", "选择 ONNX 模型", "model"),
                ("4", "切换运行模式 (自动 / 参谋 / 观战)", "mode"),
                ("5", "连接与对局参数设置", "settings"),
                ("6", "复盘回看 (Live + MDPro3 录像只读)", "replays"),
                ("7", "MCP 外交官接入配置", "mcp"),
                ("0", "退出", "exit"),
            ]
            cursor = 0
            last_render = 0.0
            last_port_open = None
            while True:
                port_open = self.monitor.is_open
                if not port_open:
                    self.suppress_auto_until_close = False

                if (
                    bool(self.cfg.get("auto_connect"))
                    and port_open
                    and not self.suppress_auto_until_close
                ):
                    self.run_bridge_view()
                    last_render = 0.0
                    continue

                now = time.monotonic()
                if now - last_render >= 0.8 or port_open != last_port_open:
                    clear_screen(self.ansi)
                    self._render_header()
                    print("")
                    for idx, (key, label, _) in enumerate(menu_items):
                        prefix = self.st.green("▶ ") if idx == cursor else "  "
                        text = f"[{key}] {label}"
                        print(prefix + (self.st.bold(text) if idx == cursor else text))
                    print("")
                    if self.lflist_source:
                        lf_names = " / ".join(n for n, _ in self.lflists)
                        print(self.st.dim(f"禁卡表(只读): {self.lflist_source} ({lf_names})  |  卡组池: {len(self.decks)} 套  |  模型: {len(self.models)} 个"))
                    if self.cfg.get("auto_connect") and self.suppress_auto_until_close and port_open:
                        print(self.st.yellow("提示: 已手动断开当前房间；按 [1] 可立即重连，或等房间重开后自动进房。"))
                    elif self.last_status_msg:
                        print(self.st.yellow(f"状态: {self.last_status_msg}"))
                    print(self.st.dim("操作: ↑↓ 选择  Enter 确认  数字键直达  P 切换难度  R 刷新卡组池  Q 退出"))
                    last_render = now
                    last_port_open = port_open

                k = read_key(timeout_s=0.2)
                if k is None:
                    continue
                last_render = 0.0
                if k == "UP":
                    cursor = (cursor - 1) % len(menu_items)
                elif k == "DOWN":
                    cursor = (cursor + 1) % len(menu_items)
                elif k in ("q", "Q", "ESC"):
                    break
                elif k in ("p", "P"):
                    cur_p = str(self.cfg.get("persona", "normal"))
                    nxt_p = PERSONA_ORDER[(PERSONA_ORDER.index(cur_p) + 1) % len(PERSONA_ORDER)] if cur_p in PERSONA_ORDER else "normal"
                    self.cfg["persona"] = nxt_p
                    save_config(self.cfg)
                    self.last_status_msg = f"已切换拟人难度: {PERSONA_LABELS[nxt_p]}"
                elif k in ("r", "R"):
                    self.refresh_assets()
                    self.last_status_msg = f"已刷新: {len(self.decks)} 套卡组, {len(self.models)} 个模型"
                else:
                    chosen_action = ""
                    if k == "ENTER":
                        chosen_action = menu_items[cursor][2]
                    else:
                        for idx, (mkey, _, act) in enumerate(menu_items):
                            if k == mkey:
                                cursor = idx
                                chosen_action = act
                                break
                    if chosen_action == "exit":
                        break
                    if chosen_action == "connect":
                        self.suppress_auto_until_close = False
                        self.run_bridge_view()
                    elif chosen_action == "deck":
                        picked = self.select_deck_screen(current_deck=str(self.cfg["deck"]))
                        if picked:
                            self.cfg["deck"] = picked["path"]
                            save_config(self.cfg)
                            self.last_status_msg = f"已切换卡组: {picked['name']}"
                    elif chosen_action == "model":
                        self.select_model_screen()
                    elif chosen_action == "mode":
                        order = ["auto", "copilot", "copilot_observer"]
                        cur = str(self.cfg.get("mode", "auto"))
                        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "auto"
                        self.cfg["mode"] = nxt
                        save_config(self.cfg)
                        self.last_status_msg = f"已切换模式: {MODE_LABELS[nxt]}"
                    elif chosen_action == "settings":
                        self.settings_screen()
                    elif chosen_action == "replays":
                        self.replays_screen()
                    elif chosen_action == "mcp":
                        self.mcp_screen()
        except KeyboardInterrupt:
            pass
        finally:
            self.monitor.stop()
        return 0

    def select_deck_screen(self, current_deck: str = "") -> Optional[Dict[str, Any]]:
        self.refresh_assets()
        filter_text = ""
        cursor = 0
        page_size = 16
        need_redraw = True
        while True:
            filtered = [
                d for d in self.decks
                if (not filter_text) or (filter_text.lower() in d["name"].lower()) or (filter_text.lower() in d["source"].lower())
            ]
            if not filtered:
                cursor = 0
            else:
                cursor = max(0, min(cursor, len(filtered) - 1))
            total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
            cur_page = (cursor // page_size) + 1 if filtered else 1
            page_start = (cursor // page_size) * page_size
            page_items = filtered[page_start : page_start + page_size]

            if need_redraw:
                clear_screen(self.ansi)
                print(self.st.bold(self.st.cyan("=== 选择卡组（严格只读） ===")))
                print(
                    f"筛选: {filter_text or '(全部)'}  |  共 {len(filtered)} 套  |  "
                    f"第 {cur_page}/{total_pages} 页  |  禁卡表: {self.lflist_source or '未加载'}"
                )
                print(self.st.dim("─" * 88))
                for i, d in enumerate(page_items):
                    abs_idx = page_start + i
                    marker = self.st.green("▶ ") if abs_idx == cursor else "  "
                    src_tag = self.st.magenta("[MDPro3]") if d["source"] == "MDPro3" else self.st.cyan("[Repo]  ")
                    cur_tag = " *" if d["path"] == current_deck or d["abs_path"].lower() == str(_resolve_path(current_deck)).lower() else ""
                    badge = self.st.green(d["badge"]) if d["ok_all"] else self.st.yellow(d["badge"])
                    name_disp = truncate_display(d["name"] + cur_tag, 32)
                    pad = max(1, 34 - display_width(name_disp))
                    print(f"{marker}{src_tag} {name_disp}{' ' * pad} ({d['main']:>2}/{d['extra']:>2}/{d['side']:>2})  {badge}")
                if not page_items:
                    print("  (没有匹配的卡组)")
                print(self.st.dim("─" * 88))
                print(self.st.dim("操作: ↑↓/WS 移动  ←→/AD/PgUp/PgDn 翻页  Enter 选定  V 违禁详情  / 筛选  C 清除  Q/ESC 取消"))
                need_redraw = False

            k = read_key(timeout_s=0.3)
            if k is None:
                continue
            if k in ("q", "Q", "ESC"):
                return None
            if k in ("UP", "w", "W") and filtered:
                cursor = (cursor - 1) % len(filtered)
                need_redraw = True
            elif k in ("DOWN", "s", "S") and filtered:
                cursor = (cursor + 1) % len(filtered)
                need_redraw = True
            elif k in ("PGUP", "LEFT", "a", "A", "[") and filtered:
                cursor = max(0, page_start - page_size)
                need_redraw = True
            elif k in ("PGDN", "RIGHT", "d", "D", "]") and filtered:
                next_page_start = page_start + page_size
                cursor = next_page_start if next_page_start < len(filtered) else len(filtered) - 1
                need_redraw = True
            elif k == "HOME" and filtered:
                cursor = 0
                need_redraw = True
            elif k == "END" and filtered:
                cursor = len(filtered) - 1
                need_redraw = True
            elif k == "ENTER" and filtered:
                return filtered[cursor]
            elif k in ("c", "C"):
                filter_text = ""
                cursor = 0
                need_redraw = True
            elif k == "/":
                filter_text = prompt_line("输入卡组关键词(留空清除)")
                cursor = 0
                need_redraw = True
            elif k in ("v", "V") and filtered:
                self._show_deck_violations(filtered[cursor])
                need_redraw = True

    def _show_deck_violations(self, deck: Dict[str, Any]) -> None:
        clear_screen(self.ansi)
        print(self.st.bold(self.st.cyan(f"=== 禁卡表体检详情: [{deck['source']}] {deck['name']} ===")))
        print(f"路径: {deck['path']}")
        print(f"张数: 主卡组 {deck['main']} / 额外 {deck['extra']} / 副卡组 {deck['side']}")
        print(f"结论: {deck['badge']}\n")
        for lf_name, v_cnt in deck.get("per_list", []):
            tag = self.st.green("0违规") if v_cnt == 0 else self.st.yellow(f"违规 {v_cnt} 张")
            print(f"  - {lf_name}: {tag}")
        viols = deck.get("violations", [])
        if viols:
            print("\n违禁明细:")
            for v in viols[:40]:
                print(f"  [{v['list_name']}] {v['name']} ({v['code']}): 持有 {v['count']} / 允许 {v['limit']}")
            if len(viols) > 40:
                print(f"  ... 共 {len(viols)} 条")
        wait_any_key()

    def select_model_screen(self) -> None:
        self.models = scan_models()
        if not self.models:
            self.last_status_msg = "未扫描到可用 .onnx 模型"
            return
        cursor = 0
        for i, m in enumerate(self.models):
            if m == self.cfg.get("model"):
                cursor = i
                break
        while True:
            clear_screen(self.ansi)
            print(self.st.bold(self.st.cyan("=== 选择 ONNX 模型 ===")))
            print("")
            for i, m in enumerate(self.models):
                mk = self.st.green("▶ ") if i == cursor else "  "
                cur = " *" if m == self.cfg.get("model") else ""
                print(f"{mk}{m}{cur}")
            print("\n" + self.st.dim("操作: ↑↓ 选择  Enter 确认  Q/ESC 返回"))
            k = read_key(timeout_s=0.3)
            if k is None:
                continue
            if k in ("q", "Q", "ESC"):
                return
            if k == "UP":
                cursor = (cursor - 1) % len(self.models)
            elif k == "DOWN":
                cursor = (cursor + 1) % len(self.models)
            elif k == "ENTER":
                self.cfg["model"] = self.models[cursor]
                save_config(self.cfg)
                self.last_status_msg = f"已切换模型: {self.models[cursor]}"
                return

    def settings_screen(self) -> None:
        fields = [
            ("host", "目标地址 (Host)", "str"),
            ("port", "目标端口 (Port)", "int"),
            ("name", "AI 昵称 (Name)", "str"),
            ("room_pass", "房间密码 (留空无密码)", "str"),
            ("persona", "拟人难度档位 (instant/casual/normal/serious/tryhard)", "cycle_persona"),
            ("turn_order", "猜拳赢后先后攻 (auto/first/second)", "cycle_tp"),
            ("hand_choice", "猜拳策略 (random/rock/scissors/paper)", "cycle_rps"),
            ("auto_connect", "自动守候建房并进房", "bool"),
            ("record_dir", "双轨录制目录", "str"),
            ("top_k", "推荐候选数 Top-K (1-5)", "int"),
        ]
        cursor = 0
        while True:
            clear_screen(self.ansi)
            print(self.st.bold(self.st.cyan("=== 连接与对局参数设置 ===")))
            print("")
            for i, (key, label, ftype) in enumerate(fields):
                mk = self.st.green("▶ ") if i == cursor else "  "
                val = self.cfg.get(key)
                if ftype == "bool":
                    val_s = "开启" if val else "关闭"
                elif ftype == "cycle_persona":
                    val_s = f"{val} ({PERSONA_LABELS.get(str(val), '')})"
                elif ftype == "cycle_tp":
                    val_s = f"{val} ({TURN_ORDER_LABELS.get(str(val), '')})"
                elif ftype == "cycle_rps":
                    val_s = f"{val} ({HAND_CHOICE_LABELS.get(str(val), '')})"
                else:
                    val_s = str(val) if str(val) != "" else "(空)"
                print(f"{mk}{label}: {self.st.white(val_s)}")
            print("\n" + self.st.dim("操作: ↑↓ 选择  Enter 修改/切换  Q/ESC 保存并返回"))
            k = read_key(timeout_s=0.3)
            if k is None:
                continue
            if k in ("q", "Q", "ESC"):
                self.monitor.set_target(str(self.cfg["host"]), int(self.cfg["port"]))
                save_config(self.cfg)
                return
            if k == "UP":
                cursor = (cursor - 1) % len(fields)
            elif k == "DOWN":
                cursor = (cursor + 1) % len(fields)
            elif k == "ENTER":
                key, label, ftype = fields[cursor]
                if ftype == "bool":
                    self.cfg[key] = not bool(self.cfg.get(key))
                elif ftype == "cycle_persona":
                    cur = str(self.cfg.get(key, "normal"))
                    self.cfg[key] = PERSONA_ORDER[(PERSONA_ORDER.index(cur) + 1) % len(PERSONA_ORDER)] if cur in PERSONA_ORDER else "normal"
                elif ftype == "cycle_tp":
                    opts = ["auto", "first", "second"]
                    cur = str(self.cfg.get(key, "auto"))
                    self.cfg[key] = opts[(opts.index(cur) + 1) % len(opts)] if cur in opts else "auto"
                elif ftype == "cycle_rps":
                    opts = ["random", "rock", "scissors", "paper"]
                    cur = str(self.cfg.get(key, "random"))
                    self.cfg[key] = opts[(opts.index(cur) + 1) % len(opts)] if cur in opts else "random"
                elif ftype == "int":
                    raw = prompt_line(label, str(self.cfg.get(key, "")))
                    try:
                        v = int(raw)
                        if key == "port":
                            v = max(1, min(65535, v))
                        elif key == "top_k":
                            v = max(1, min(5, v))
                        self.cfg[key] = v
                    except ValueError:
                        pass
                else:
                    raw = prompt_line(label, str(self.cfg.get(key, "")))
                    if key == "room_pass" and raw == "-":
                        raw = ""
                    self.cfg[key] = raw
                save_config(self.cfg)
                self.monitor.set_target(str(self.cfg["host"]), int(self.cfg["port"]))

    def run_bridge_view(self) -> None:
        # Wait for port if user entered manually while room not open yet
        while not probe_tcp_port(str(self.cfg["host"]), int(self.cfg["port"]), timeout_s=0.5):
            clear_screen(self.ansi)
            self._render_header("等待 MDPro3 房间开放...")
            print(f"\n正在守候 {self.cfg['host']}:{self.cfg['port']} ...")
            print(self.st.dim("请在 MDPro3 中创建局域网房间（默认端口 7911）。检测到房间后自动进房！"))
            print(self.st.dim("按 Q / ESC 返回主菜单"))
            k = read_key(timeout_s=0.8)
            if k in ("q", "Q", "ESC"):
                return

        session = BridgeSession(self.cfg)
        session.start()
        user_aborted = False
        last_render = 0.0
        final_status: Dict[str, Any] = {}
        try:
            while True:
                st = session.read_status()
                if st:
                    final_status = st
                alive = session.is_alive()
                now = time.monotonic()
                if now - last_render >= 0.25 or not alive:
                    self._render_live_screen(st, session)
                    last_render = now

                if not alive:
                    break

                k = read_key(timeout_s=0.15)
                if k is None:
                    continue
                last_render = 0.0
                if k in ("q", "Q", "ESC"):
                    user_aborted = True
                    self.suppress_auto_until_close = True
                    session.stop()
                    break
                duel_started = bool(st.get("duel_started", False))
                if not duel_started:
                    if k in ("d", "D"):
                        picked = self.select_deck_screen(current_deck=str(st.get("deck") or self.cfg["deck"]))
                        if picked:
                            session.send_cmd({"cmd": "swap_deck", "deck": picked["path"]})
                            self.cfg["deck"] = picked["path"]
                            save_config(self.cfg)
                    elif k in ("s", "S"):
                        cur_mode = str(st.get("mode", self.cfg["mode"]))
                        is_obs = bool(st.get("is_observer", False)) or cur_mode == "copilot"
                        target = "duelist" if is_obs else "observer"
                        session.send_cmd({"cmd": "switch_seat", "target": target})
                    elif k in ("t", "T"):
                        session.send_cmd({"cmd": "switch_seat", "target": "toggle_seat"})
                    elif k in ("g", "G"):
                        session.send_cmd({"cmd": "start_duel"})
        finally:
            if session.is_alive():
                session.stop()
            latest = session.read_status()
            if latest:
                final_status = latest
            stderr_tail = session.get_stderr_tail()
            session.cleanup_temp()

        # Check if we have duel data to review automatically
        summary_path_s = str(final_status.get("summary_json", "") or "")
        advice_path_s = str(final_status.get("advice_jsonl", "") or "")
        yrp_path_s = str(final_status.get("replay_yrp", "") or "")
        has_review = bool(
            (summary_path_s and Path(summary_path_s).is_file())
            or (advice_path_s and Path(advice_path_s).is_file() and Path(advice_path_s).stat().st_size > 0)
            or (yrp_path_s and Path(yrp_path_s).is_file())
        )
        if has_review:
            summary_obj = None
            if summary_path_s and Path(summary_path_s).is_file():
                try:
                    summary_obj = json.loads(Path(summary_path_s).read_text(encoding="utf-8"))
                except Exception:
                    summary_obj = None
            self.show_review_screen(
                title="局后自动复盘面板",
                advice_path=Path(advice_path_s) if advice_path_s else None,
                yrp_path=Path(yrp_path_s) if yrp_path_s else None,
                summary=summary_obj,
            )
            if not user_aborted and self.cfg.get("auto_connect"):
                self.suppress_auto_until_close = True
                self.last_status_msg = "本局复盘完成；房间关闭重开后自动继续守候，或按 [1] 立即重连。"
        elif not user_aborted:
            err = final_status.get("last_error") or (stderr_tail[-1] if stderr_tail else "连接已断开")
            self.last_status_msg = str(err)
            self.suppress_auto_until_close = True

    def _render_live_screen(self, st: Dict[str, Any], session: BridgeSession) -> None:
        clear_screen(self.ansi)
        w = get_term_width()
        line = "─" * min(w - 2, 92)
        duel_started = bool(st.get("duel_started", False))
        connected = bool(st.get("connected", False))
        mode = str(st.get("mode", self.cfg["mode"]))
        is_obs = bool(st.get("is_observer", False))
        seat_desc = "观战席(只读锁死)" if is_obs else (f"玩家席 P{st['seat']}" if isinstance(st.get("seat"), int) else "未分配")
        host_tag = " [房主]" if st.get("is_host") else ""

        if not duel_started:
            print(self.st.bold(self.st.cyan("=== 大厅准备面板（不断线热控制） ===")))
            conn_s = self.st.green("已连接") if connected else self.st.yellow("连接中...")
            p_key = str(st.get("persona") or self.cfg.get("persona", "normal"))
            p_lbl = str(st.get("persona_label") or PERSONA_LABELS.get(p_key, p_key))
            print(f"状态: {conn_s}  |  目标: {self.cfg['host']}:{self.cfg['port']}  |  协议: {st.get('negotiated_version', '-')}")
            print(f"席位: {self.st.white(seat_desc + host_tag)}  |  模式: {self.st.cyan(mode)}  |  难度: {self.st.magenta(p_lbl)}  |  观战人数: {st.get('watchers', 0)}")
            deck_str = str(st.get("deck") or self.cfg["deck"])
            d_info = find_deck_info(deck_str, self.decks)
            if d_info:
                badge = self.st.green(d_info["badge"]) if d_info["ok_all"] else self.st.yellow(d_info["badge"])
                print(f"卡组: [{d_info['source']}] {d_info['name']} ({d_info['main']}/{d_info['extra']}/{d_info['side']})  {badge}")
            else:
                print(f"卡组: {Path(deck_str).name}")
            print(line)
            print("房间玩家:")
            players = st.get("lobby_players") or {}
            ready_map = st.get("seat_ready") or {}
            if players:
                for pos, pname in players.items():
                    r_tag = self.st.green("已准备") if ready_map.get(str(pos)) else self.st.dim("未准备")
                    print(f"  席位 {pos}: {pname}  [{r_tag}]")
            else:
                print("  (等待服务端同步玩家列表...)")
            if st.get("last_error"):
                print(self.st.red(f"\n错误: {st['last_error']}"))
            events = st.get("control_events") or []
            if events:
                print(self.st.dim("\n最近事件:"))
                for ev in events[-5:]:
                    print(self.st.dim(f"  {ev}"))
            print(line)
            print(self.st.bold("热控制键: ") + "[D] 热切卡组  [S] 热切席位(玩家⇄观战)  [T] 换座  [G] 手动开局  [Q/ESC] 断开回主菜单")
            return

        # Active duel live HUD
        turn = int(st.get("turns", 0) or 0)
        lp = st.get("lp") or [8000, 8000]
        last_adv = st.get("last_advice") if isinstance(st.get("last_advice"), dict) else None
        phase_s = format_phase(int(last_adv.get("phase", 0) or 0)) if last_adv else "-"
        win_prob = 0.5
        if last_adv and isinstance(last_adv.get("advice"), dict):
            win_prob = float(last_adv["advice"].get("root_win_prob", 0.5) or 0.5)
        bar = make_bar(win_prob, 26)
        prob_color = self.st.green if win_prob >= 0.55 else (self.st.red if win_prob <= 0.45 else self.st.yellow)

        p_key = str(st.get("persona") or self.cfg.get("persona", "normal"))
        p_lbl = str(st.get("persona_label") or PERSONA_LABELS.get(p_key, p_key))
        print(self.st.bold(self.st.cyan(f"=== 实战实时监控  T{turn} [{phase_s}]  |  {seat_desc}  |  mode={mode}  |  {p_lbl} ===")))
        print(f"LP: P0 {self.st.white(str(lp[0]))}  vs  P1 {self.st.white(str(lp[1]))}    胜率: [{prob_color(bar)}] {prob_color(f'{win_prob*100:.1f}%')}")
        print(
            f"决策: {st.get('advice_count', 0)}  |  均耗时: {st.get('avg_advise_ms', 0.0):.2f}ms  |  "
            f"空连锁短路: {st.get('empty_chains_shortcircuited', 0)}  |  "
            f"MSG_RETRY: {st.get('retries_seen', 0)} (恢复 {st.get('retries_recovered', 0)})"
        )
        print(self.st.dim(f"录制: {Path(str(st.get('advice_jsonl', ''))).name if st.get('advice_jsonl') else '-'}  |  录像: {'已捕获' if st.get('replay_yrp') else '等待终局'}"))
        print(line)

        advice_path = str(st.get("advice_jsonl", "") or "")
        recent = session.read_recent_advice(advice_path, limit=8)
        if not recent and last_adv:
            recent = [last_adv]
        if recent:
            for row in recent:
                adv = row.get("advice") or {}
                r_turn = int(row.get("turn", 0) or 0)
                r_phase = format_phase(int(row.get("phase", 0) or 0))
                r_wp = float(adv.get("root_win_prob", 0.5) or 0.5) * 100.0
                tel = adv.get("telemetry") if isinstance(adv.get("telemetry"), dict) else {}
                ms = float(tel.get("search_ms", 0.0) or 0.0)
                print(self.st.cyan(f"[T{r_turn} {r_phase} {row.get('decision_type', '')}]") + f" Win={r_wp:.1f}% Eval={ms:.1f}ms")
                cands = adv.get("candidates") or []
                for rank, c in enumerate(cands[:3], start=1):
                    cname = str(c.get("card_name", "") or "-")
                    p_pct = float(c.get("prior", 0.0) or 0.0) * 100.0
                    q_pct = float(c.get("q_value", 0.0) or 0.0) * 100.0
                    print(f"   #{rank} {str(c.get('category', 'act')):<13} {cname}  (P={p_pct:.1f}% Q={q_pct:.1f}%)")
        else:
            print(self.st.dim("等待首步决策..."))

        if st.get("last_error"):
            print(self.st.red(f"\n错误: {st['last_error']}"))
        print(line)
        print(self.st.dim("操作: [Q / ESC] 断开退出回主菜单（已录制数据将自动弹出复盘）"))

    def show_review_screen(
        self,
        title: str,
        advice_path: Optional[Path] = None,
        yrp_path: Optional[Path] = None,
        summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        rep = analyze_advice_jsonl(advice_path or Path(""), summary=summary) if (advice_path or summary) else None
        yrp_analysis: Optional[Dict[str, Any]] = None
        while True:
            clear_screen(self.ansi)
            w = get_term_width()
            line = "─" * min(w - 2, 92)
            print(self.st.bold(self.st.cyan(f"=== {title} ===")))
            if rep:
                lp = rep.get("lp") or [0, 0]
                print(
                    f"结论: {self.st.white(rep['outcome_label'])}  |  回合: T{rep['turns']}  |  终局LP: {lp[0]}/{lp[1]}"
                )
                print(
                    f"总决策: {rep['total_decisions']}  |  均耗时: {rep['avg_ms']:.2f}ms (max {rep['max_ms']:.2f}ms)  |  "
                    f"空连锁短路: {rep['empty_chains_shortcircuited']}  |  MSG_RETRY: {rep['retries_seen']} (恢复 {rep['retries_recovered']})"
                )
                print(line)
                print(self.st.bold("Top-3 关键胜率转折 / 伏笔点:"))
                tps = rep.get("turning_points") or []
                if tps:
                    for idx, tp in enumerate(tps, start=1):
                        d_pct = tp["delta"] * 100.0
                        d_str = self.st.green(f"{d_pct:+.1f}%") if d_pct >= 0 else self.st.red(f"{d_pct:+.1f}%")
                        print(
                            f"  #{idx} [T{tp['turn']} {tp['phase_name']} Step#{tp['step']}] "
                            f"{tp['prev_win_prob']*100:.1f}% -> {tp['win_prob']*100:.1f}% ({d_str})  {tp['decision_type']}"
                        )
                        print(f"      推荐动作: {tp['action']}")
                        if tp.get("alternatives"):
                            print(self.st.dim("      替代候选: " + " | ".join(tp["alternatives"])))
                else:
                    print(self.st.dim("  (决策步数不足以计算相邻胜率变化)"))
            else:
                print(self.st.dim("此录像无伴随的 .advice.jsonl 轨迹，可按 [A] 调用 C++ 内核进行深度复盘。"))

            if yrp_path:
                print(f"\n录像文件: {yrp_path}")
            if yrp_analysis is not None:
                print(line)
                if not yrp_analysis.get("ok"):
                    print(self.st.red(f"C++ 深度分析失败: {yrp_analysis.get('error')}"))
                else:
                    print(
                        self.st.green("C++ --analyze-yrp-json 完成: ")
                        + f"steps={yrp_analysis.get('total_steps')}  turns={yrp_analysis.get('turns')}  "
                        + f"winner=P{yrp_analysis.get('winner')}  FoW违规={yrp_analysis.get('fog_of_war_violations')}  "
                        + f"失误数={len(yrp_analysis.get('blunders') or [])}"
                    )
                    for b in (yrp_analysis.get("blunders") or [])[:5]:
                        dp = float(b.get("delta_win_prob", 0.0)) * 100.0
                        print(
                            f"  [T{b.get('turn')} P{b.get('player')} Step#{b.get('step')}] "
                            f"Δ={dp:+.1f}% | 实走: {b.get('chosen_action')} | Top1: {b.get('top1_action')}"
                        )

            print(line)
            ops = "[A] 调用 C++ --analyze-yrp-json 深度分析  " if (yrp_path and yrp_path.is_file()) else ""
            print(self.st.dim(f"操作: {ops}[Q / ESC / Enter] 返回"))

            k = read_key(timeout_s=0.3)
            if k is None:
                continue
            if k in ("q", "Q", "ESC", "ENTER"):
                return
            if k in ("a", "A") and yrp_path and yrp_path.is_file():
                if yrp_path.suffix.lower() == ".yrp3d":
                    yrp_analysis = {"ok": False, "error": ".yrp3d 为 MDPro3 3D 扩展容器，当前 C++ 分析器仅支持标准 .yrp。"}
                else:
                    print("\n正在调用 build/headless_harness.exe --analyze-yrp-json ...")
                    yrp_analysis = run_yrp_deep_analysis(yrp_path, model_path=str(self.cfg.get("model", DEFAULT_MODEL)))

    def replays_screen(self) -> None:
        rec_dir = _resolve_path(str(self.cfg.get("record_dir", "data/replays/live") or "data/replays/live"))
        cursor = 0
        page_size = 16
        items = scan_replays(record_dir=rec_dir, mdpro3_replay_dir=MDPRO3_REPLAY_DIR)
        need_redraw = True
        while True:
            if items:
                cursor = max(0, min(cursor, len(items) - 1))
            else:
                cursor = 0
            total_pages = max(1, (len(items) + page_size - 1) // page_size)
            cur_page = (cursor // page_size) + 1 if items else 1
            page_start = (cursor // page_size) * page_size
            page = items[page_start : page_start + page_size]

            if need_redraw:
                clear_screen(self.ansi)
                print(self.st.bold(self.st.cyan(f"=== 复盘回看（Live + MDPro3 只读） | 共 {len(items)} 条 | 第 {cur_page}/{total_pages} 页 ===")))
                print(self.st.dim("─" * 88))
                for i, it in enumerate(page):
                    idx = page_start + i
                    mk = self.st.green("▶ ") if idx == cursor else "  "
                    src = self.st.cyan("[Live]  ") if it["source"] == "Live" else self.st.magenta("[MDPro3]")
                    ts_s = datetime.datetime.fromtimestamp(it["mtime"]).strftime("%Y-%m-%d %H:%M") if it["mtime"] else "-"
                    tags = []
                    if it.get("advice_path"):
                        tags.append("JSONL")
                    if it.get("yrp_path"):
                        tags.append(it["yrp_path"].suffix.upper().lstrip("."))
                    print(f"{mk}{src} {ts_s}  {truncate_display(it['prefix'], 44)}  [{'+'.join(tags)}]")
                if not page:
                    print("  (暂无录像或复盘记录)")
                print(self.st.dim("─" * 88))
                print(self.st.dim("操作: ↑↓/WS 选择  ←→/AD/PgUp/PgDn 翻页  Enter 查看复盘  R 刷新  Q/ESC 返回"))
                need_redraw = False

            k = read_key(timeout_s=0.3)
            if k is None:
                continue
            if k in ("q", "Q", "ESC"):
                return
            if k in ("r", "R"):
                items = scan_replays(record_dir=rec_dir, mdpro3_replay_dir=MDPRO3_REPLAY_DIR)
                need_redraw = True
            elif k in ("UP", "w", "W") and items:
                cursor = (cursor - 1) % len(items)
                need_redraw = True
            elif k in ("DOWN", "s", "S") and items:
                cursor = (cursor + 1) % len(items)
                need_redraw = True
            elif k in ("PGUP", "LEFT", "a", "A", "[") and items:
                cursor = max(0, page_start - page_size)
                need_redraw = True
            elif k in ("PGDN", "RIGHT", "d", "D", "]") and items:
                next_start = page_start + page_size
                cursor = next_start if next_start < len(items) else len(items) - 1
                need_redraw = True
            elif k == "ENTER" and items:
                it = items[cursor]
                sum_obj = None
                if it.get("summary_path") and it["summary_path"].is_file():
                    try:
                        sum_obj = json.loads(it["summary_path"].read_text(encoding="utf-8"))
                    except Exception:
                        sum_obj = None
                self.show_review_screen(
                    title=f"复盘回看: {it['prefix']}",
                    advice_path=it.get("advice_path"),
                    yrp_path=it.get("yrp_path"),
                    summary=sum_obj,
                )
                need_redraw = True

    def mcp_screen(self) -> None:
        clear_screen(self.ansi)
        print(self.st.bold(self.st.cyan("=== MCP 外交官接入配置 (scripts/mcp_diplomat_server.py) ===")))
        print("\n将下方 JSON 片段加入外部 LLM 客户端（如 Claude Desktop / Cursor / Antigravity）的 MCP 配置文件：\n")
        snippet = build_mcp_config_snippet(REPO_ROOT)
        print(json.dumps(snippet, ensure_ascii=False, indent=2))
        print("\n可用工具:")
        print("  - advise_move      : 评估单步 FoW 安全局面的 Top-K 走法与胜率")
        print("  - analyze_replay   : 分析 .yrp 录像的胜率曲线与失误点")
        print("  - evolve_deck      : 在卡组池上执行只读进化搜索")
        print("  - run_duel_session : 管理实时 TCP 对局会话")
        wait_any_key()


# ---------------------------------------------------------------------------
# Non-interactive --self-test
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    card_names, card_aliases = load_card_db()
    lf_src, lflists = load_lflists()
    assert lflists, "Expected non-empty lflists (MDPro3 or repo fallback)"

    decks = scan_decks(lflists, card_names, card_aliases)
    assert len(decks) > 0, "Expected at least one scanned deck"
    repo_count = sum(1 for d in decks if d["source"] == "Repo")
    mdpro3_count = sum(1 for d in decks if d["source"] == "MDPro3")
    assert repo_count > 0, "Expected repo decks in assets/decks/"

    ht_deck = find_deck_info("assets/decks/fire_king_modern_ht.ydk", decks)
    p0_deck = find_deck_info("assets/decks/fire_king_p0.ydk", decks)
    assert ht_deck is not None, "fire_king_modern_ht.ydk not found in scanned pool"
    assert p0_deck is not None, "fire_king_p0.ydk not found in scanned pool"
    assert ht_deck["ok_all"] is False and ht_deck["max_violations"] > 0, (
        f"Expected fire_king_modern_ht.ydk to have banlist violations, got {ht_deck}"
    )
    assert p0_deck["ok_all"] is True and p0_deck["max_violations"] == 0, (
        f"Expected fire_king_p0.ydk to have 0 violations, got {p0_deck}"
    )

    models = scan_models()
    assert len(models) > 0, "Expected at least one .onnx model"

    with tempfile.TemporaryDirectory(prefix="ygo_tui_selftest_") as td:
        td_path = Path(td)
        # Legacy config without "persona" must fall back to "normal"
        legacy_cfg_path = td_path / "legacy_tui_config.json"
        legacy_cfg_path.write_text(json.dumps({"host": "127.0.0.1", "port": 7911, "mode": "auto"}), encoding="utf-8")
        legacy_loaded = load_config(legacy_cfg_path)
        assert legacy_loaded["persona"] == "normal", f"legacy fallback failed: {legacy_loaded}"

        cfg_path = td_path / "tui_last_config.json"
        for pkey in PERSONA_ORDER:
            test_cfg = dict(DEFAULT_CONFIG)
            test_cfg["port"] = 17911
            test_cfg["deck"] = "assets/decks/fire_king_p0.ydk"
            test_cfg["turn_order"] = "second"
            test_cfg["persona"] = pkey
            save_config(test_cfg, cfg_path)
            loaded = load_config(cfg_path)
            assert loaded["port"] == 17911 and loaded["turn_order"] == "second" and loaded["auto_connect"] is True
            assert loaded["persona"] == pkey
            bs = BridgeSession(loaded)
            try:
                bcmd = bs.build_cmd()
                assert "--persona" in bcmd and bcmd[bcmd.index("--persona") + 1] == pkey
            finally:
                bs.cleanup_temp()

        # Mock .advice.jsonl for Top-3 turning-point review
        advice_path = td_path / "mock.advice.jsonl"
        mock_rows = [
            {"turn": 1, "phase": 0x0004, "decision_type": "SelectIdleCmd", "perspective_player": 0, "lp": [8000, 8000],
             "advice": {"root_win_prob": 0.50, "telemetry": {"search_ms": 4.2}, "candidates": [{"category": "activate", "card_code": 14558127, "card_name": "灰流丽", "prior": 0.6, "q_value": 0.52}, {"category": "summon", "card_code": 23434538, "card_name": "增殖的G", "prior": 0.3, "q_value": 0.48}]}},
            {"turn": 2, "phase": 0x0004, "decision_type": "SelectChain", "perspective_player": 0, "lp": [8000, 7200],
             "advice": {"root_win_prob": 0.72, "telemetry": {"search_ms": 5.1}, "candidates": [{"category": "activate", "card_code": 14558127, "card_name": "灰流丽", "prior": 0.8, "q_value": 0.72}, {"category": "cancel", "card_code": 0, "card_name": "", "prior": 0.2, "q_value": 0.51}]}},
            {"turn": 3, "phase": 0x0008, "decision_type": "SelectBattleCmd", "perspective_player": 0, "lp": [6500, 5000],
             "advice": {"root_win_prob": 0.38, "telemetry": {"search_ms": 6.0}, "candidates": [{"category": "attack", "card_code": 89631139, "card_name": "青眼白龙", "prior": 0.7, "q_value": 0.38}, {"category": "to_m2", "card_code": 0, "card_name": "", "prior": 0.3, "q_value": 0.55}]}},
            {"turn": 4, "phase": 0x0004, "decision_type": "SelectIdleCmd", "perspective_player": 0, "lp": [4000, 1200],
             "advice": {"root_win_prob": 0.81, "telemetry": {"search_ms": 3.8}, "candidates": [{"category": "summon", "card_code": 46986414, "card_name": "黑魔术师", "prior": 0.9, "q_value": 0.81}]}},
            {"turn": 5, "phase": 0x0008, "decision_type": "SelectBattleCmd", "perspective_player": 0, "lp": [4000, 0],
             "advice": {"root_win_prob": 0.92, "telemetry": {"search_ms": 2.9}, "candidates": [{"category": "attack", "card_code": 46986414, "card_name": "黑魔术师", "prior": 0.99, "q_value": 0.92}]}},
        ]
        advice_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in mock_rows) + "\n", encoding="utf-8")
        review = analyze_advice_jsonl(advice_path, summary={"winner": 0, "perspective_player": 0, "turns": 5, "lp": [4000, 0]})
        assert review["total_decisions"] == 5
        assert len(review["turning_points"]) == 3
        assert review["turning_points"][0]["turn"] == 4  # +0.43 jump
        assert review["turning_points"][1]["turn"] == 3  # -0.34 drop
        assert review["turning_points"][2]["turn"] == 2  # +0.22 jump

    mcp_cfg = build_mcp_config_snippet(REPO_ROOT)
    assert "mcpServers" in mcp_cfg and "ygo-duel-ai" in mcp_cfg["mcpServers"]
    assert Path(mcp_cfg["mcpServers"]["ygo-duel-ai"]["args"][0]).is_file()

    report = {
        "self_test": "PASS",
        "lflist_source": lf_src,
        "lflist_count": len(lflists),
        "decks_total": len(decks),
        "decks_repo": repo_count,
        "decks_mdpro3": mdpro3_count,
        "fire_king_modern_ht": {
            "badge": ht_deck["badge"],
            "primary_violations": ht_deck["primary_violations"],
            "max_violations": ht_deck["max_violations"],
        },
        "fire_king_p0": {
            "badge": p0_deck["badge"],
            "primary_violations": p0_deck["primary_violations"],
            "max_violations": p0_deck["max_violations"],
        },
        "models_found": len(models),
        "sample_model": models[0],
        "config_roundtrip_ok": True,
        "persona_tiers": list(PERSONA_ORDER),
        "persona_default": DEFAULT_CONFIG["persona"],
        "review_top_turn": review["turning_points"][0]["turn"],
        "review_top_delta": review["turning_points"][0]["delta"],
        "mcp_snippet_ok": True,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main() -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Interactive CMD/PowerShell TUI for ygo-duel-ai.")
    parser.add_argument("--self-test", action="store_true", help="Run non-interactive self-tests and exit.")
    args = parser.parse_args()
    if args.self_test:
        return run_self_test()
    return YgoTuiApp().run()


if __name__ == "__main__":
    raise SystemExit(main())
