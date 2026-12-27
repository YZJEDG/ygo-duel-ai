#!/usr/bin/env python3
"""Standard YGOPro / MDPro3 TCP bridge client (stdlib only, FoW-safe).

Supports two modes:
  - auto:    Full automated duel client (join, upload deck, ready, RPS/TP, CTOS_RESPONSE).
  - copilot: Strictly read-only advisor mode (NEVER sends CTOS_RESPONSE; emits MoveAdvice JSONL).

Features:
  - Persistent C++ --advise-stdio subprocess (< 10ms per decision, auto-restart once on pipe break)
  - --version flag (supports hex like 0x1360) + ERRMSG_VERERROR auto-reconnect once
  - Full high-frequency MSG_* parsing & legal response generation
  - MSG_RETRY safe backup rotation across all legal raw_responses
  - Optional read-only assets/cards.cdb card_name enrichment for human-readable copilot output
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import itertools
import json
import math
import os
import queue
import random
import re
import secrets
import shutil
import socket
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

# YGOPro CTOS protocol IDs
CTOS_RESPONSE = 0x01
CTOS_UPDATE_DECK = 0x02
CTOS_HAND_RESULT = 0x03
CTOS_TP_RESULT = 0x04
CTOS_PLAYER_INFO = 0x10
CTOS_JOIN_GAME = 0x12
CTOS_TIME_CONFIRM = 0x15
CTOS_CHAT = 0x16
CTOS_HS_TODUELIST = 0x20
CTOS_HS_READY = 0x22
CTOS_HS_NOTREADY = 0x23
CTOS_HS_TOOBSERVER = 0x24
CTOS_HS_START = 0x25

# YGOPro STOC protocol IDs
STOC_GAME_MSG = 0x01
STOC_ERROR_MSG = 0x02
STOC_SELECT_HAND = 0x03
STOC_SELECT_TP = 0x04
STOC_HAND_RESULT = 0x05
STOC_TP_RESULT = 0x06
STOC_CHANGE_SIDE = 0x07
STOC_WAITING_SIDE = 0x08
STOC_DECK_COUNT = 0x09
STOC_JOIN_GAME = 0x12
STOC_TYPE_CHANGE = 0x13
STOC_DUEL_START = 0x15
STOC_REPLAY = 0x16
STOC_DUEL_END = 0x17
STOC_TIME_LIMIT = 0x18
STOC_CHAT = 0x19
STOC_HS_PLAYER_ENTER = 0x20
STOC_HS_PLAYER_CHANGE = 0x21
STOC_HS_WATCH_CHANGE = 0x22

ERRMSG_JOINERROR = 1
ERRMSG_DECKERROR = 2
ERRMSG_SIDEERROR = 3
ERRMSG_VERERROR = 4

DECKERROR_LFLIST = 1
DECKERROR_OCGONLY = 2
DECKERROR_TCGONLY = 3
DECKERROR_UNKNOWNCARD = 4
DECKERROR_CARDCOUNT = 5
DECKERROR_MAINCOUNT = 6
DECKERROR_EXTRACOUNT = 7
DECKERROR_SIDECOUNT = 8
DECKERROR_INVALIDEXTRA = 9

PLAYERCHANGE_OBSERVE = 0x08
PLAYERCHANGE_READY = 0x09
PLAYERCHANGE_NOTREADY = 0x0A
PLAYERCHANGE_LEAVE = 0x0B

# YGOPro MSG IDs
MSG_RETRY = 1
MSG_HINT = 2
MSG_START = 4
MSG_WIN = 5
MSG_UPDATE_DATA = 6
MSG_UPDATE_CARD = 7
MSG_SELECT_BATTLECMD = 10
MSG_SELECT_IDLECMD = 11
MSG_SELECT_EFFECTYN = 12
MSG_SELECT_YESNO = 13
MSG_SELECT_OPTION = 14
MSG_SELECT_CARD = 15
MSG_SELECT_CHAIN = 16
MSG_SELECT_PLACE = 18
MSG_SELECT_POSITION = 19
MSG_SELECT_TRIBUTE = 20
MSG_SELECT_COUNTER = 22
MSG_SELECT_SUM = 23
MSG_SELECT_DISFIELD = 24
MSG_SORT_CARD = 25
MSG_SELECT_UNSELECT_CARD = 26
MSG_CONFIRM_CARDS = 31
MSG_SHUFFLE_DECK = 32
MSG_SHUFFLE_HAND = 33
MSG_NEW_TURN = 40
MSG_NEW_PHASE = 41
MSG_MOVE = 50
MSG_POS_CHANGE = 53
MSG_SET = 54
MSG_SUMMONING = 60
MSG_SPSUMMONING = 62
MSG_FLIPSUMMONING = 64
MSG_CHAINING = 70
MSG_CHAIN_SOLVED = 73
MSG_CHAIN_END = 74
MSG_DRAW = 90
MSG_DAMAGE = 91
MSG_RECOVER = 92
MSG_LPUPDATE = 94
MSG_PAY_LPCOST = 100
MSG_ROCK_PAPER_SCISSORS = 132
MSG_ANNOUNCE_RACE = 140
MSG_ANNOUNCE_ATTRIB = 141
MSG_ANNOUNCE_CARD = 142
MSG_ANNOUNCE_NUMBER = 143

# YGOPro HINT types
HINT_SELECTMSG = 3

# Locations & positions
LOCATION_DECK = 0x01
LOCATION_HAND = 0x02
LOCATION_MZONE = 0x04
LOCATION_SZONE = 0x08
LOCATION_GRAVE = 0x10
LOCATION_REMOVED = 0x20
LOCATION_EXTRA = 0x40
LOCATION_OVERLAY = 0x80
POS_FACEUP_ATTACK = 0x01
POS_FACEDOWN_ATTACK = 0x02
POS_FACEUP_DEFENSE = 0x04
POS_FACEDOWN_DEFENSE = 0x08
POS_FACEUP = POS_FACEUP_ATTACK | POS_FACEUP_DEFENSE
POS_FACEDOWN = POS_FACEDOWN_ATTACK | POS_FACEDOWN_DEFENSE

# Status & Query flags (matched strictly to third_party/ygopro-core/common.h)
STATUS_DISABLED = 0x0001
QUERY_CODE = 0x1
QUERY_POSITION = 0x2
QUERY_ALIAS = 0x4
QUERY_TYPE = 0x8
QUERY_LEVEL = 0x10
QUERY_RANK = 0x20
QUERY_ATTRIBUTE = 0x40
QUERY_RACE = 0x80
QUERY_ATTACK = 0x100
QUERY_DEFENSE = 0x200
QUERY_BASE_ATTACK = 0x400
QUERY_BASE_DEFENSE = 0x800
QUERY_REASON = 0x1000
QUERY_REASON_CARD = 0x2000
QUERY_EQUIP_CARD = 0x4000
QUERY_TARGET_CARD = 0x8000
QUERY_OVERLAY_CARD = 0x10000
QUERY_COUNTERS = 0x20000
QUERY_OWNER = 0x40000
QUERY_STATUS = 0x80000
QUERY_IS_PUBLIC = 0x100000  # MDPro3 / legacy YGOPro optional flag
QUERY_LSCALE = 0x200000
QUERY_RSCALE = 0x400000
QUERY_LINK = 0x800000

NON_FIELD_UPDATE_LOCATIONS = (LOCATION_HAND, LOCATION_GRAVE, LOCATION_REMOVED, LOCATION_EXTRA)

# Core card codes queried from assets/cards.cdb for go-second deck auto-detection
TENPAI_CORE_CODES = frozenset({
    39931513,  # 天杯龙 白龙
    65326118,  # 天杯龙 发龙
    91810826,  # 天杯龙 中龙
    23657016,  # 幻禄之天杯龙
    30336082,  # 杯满的灿幻庄
    66730191,  # 灿幻开门
})
GO_SECOND_DECK_KEYWORDS = (
    "tenpai",
    "天杯",
    "go_second",
    "second",
    "mikanko",
    "御巫",
    "numeron",
    "源数",
    "ancient_gear",
    "古代的机械",
    "cyber_dragon",
    "电子龙",
)

# Official YGOPro/MDPro3 RPS wire value mapping: 1=scissors, 2=rock, 3=paper
HAND_CHOICE_MAP = {"scissors": 1, "rock": 2, "paper": 3}

DEFAULT_CLIENT_VERSION = 0x1360
DEFAULT_MODEL_PATH = "data/selfplay/m11_local/models/champion.onnx"
DEFAULT_CDB_PATH = "assets/cards.cdb"
EXPANSION_MANIFEST_PATH = Path("data/cache/expansions/manifest.json")
STAPLE_ANNOUNCE_CODES = (14558127, 23434538, 10045474, 89631139, 46986414, 24224830, 65681983, 73642296)

# Human-like persona & difficulty presets (5 tiers)
PERSONA_ORDER: Tuple[str, ...] = ("instant", "casual", "normal", "serious", "tryhard")

PERSONA_PRESETS: Dict[str, Dict[str, Any]] = {
    "instant": {
        "key": "instant",
        "label": "极速测试 (无延迟)",
        "short_label": "极速",
        "description": "onnx_pv 贪心零延迟，适合自测与压测",
        "agent_mode": "onnx_pv",
        "search_budget": 0,
        "search_max_ms": 0.0,
        "shadow_lookahead": False,
        "shadow_max_ms": 0.0,
        "temperature": 0.0,
        "max_prob_drop": 0.0,
        "min_delay_s": 0.0,
        "max_delay_s": 0.0,
    },
    "casual": {
        "key": "casual",
        "label": "休闲 (轻松娱乐)",
        "short_label": "休闲",
        "description": "onnx_pv 受控温度采样，限制最大胜率跌幅防自杀，自然思考 0.3-2.2s",
        "agent_mode": "onnx_pv",
        "search_budget": 0,
        "search_max_ms": 0.0,
        "shadow_lookahead": False,
        "shadow_max_ms": 0.0,
        "temperature": 0.55,
        "max_prob_drop": 0.08,
        "min_delay_s": 0.3,
        "max_delay_s": 2.2,
    },
    "normal": {
        "key": "normal",
        "label": "进阶 (拟人推荐)",
        "short_label": "进阶",
        "description": "NeuralSearch(budget=8, 40ms) 轻度温度采样，自然思考 0.3-2.8s",
        "agent_mode": "neural_search",
        "search_budget": 8,
        "search_max_ms": 40.0,
        "shadow_lookahead": False,
        "shadow_max_ms": 0.0,
        "temperature": 0.25,
        "max_prob_drop": 0.03,
        "min_delay_s": 0.3,
        "max_delay_s": 2.8,
    },
    "serious": {
        "key": "serious",
        "label": "认真 (高强对局)",
        "short_label": "认真",
        "description": "NeuralSearch(budget=24, 150ms) + 影子前瞻(200ms) 贪心读牌，思考 0.3-3.5s",
        "agent_mode": "neural_search",
        "search_budget": 24,
        "search_max_ms": 150.0,
        "shadow_lookahead": True,
        "shadow_max_ms": 200.0,
        "temperature": 0.0,
        "max_prob_drop": 0.0,
        "min_delay_s": 0.3,
        "max_delay_s": 3.5,
    },
    "tryhard": {
        "key": "tryhard",
        "label": "全力 (深度搜索)",
        "short_label": "全力",
        "description": "NeuralSearch(budget=48, 400ms) + 影子前瞻(400ms) 贪心深算，思考 0.4-4.0s",
        "agent_mode": "neural_search",
        "search_budget": 48,
        "search_max_ms": 400.0,
        "shadow_lookahead": True,
        "shadow_max_ms": 400.0,
        "temperature": 0.0,
        "max_prob_drop": 0.0,
        "min_delay_s": 0.4,
        "max_delay_s": 4.0,
    },
}

FAST_PASS_CATEGORIES = frozenset({"cancel", "pass", "to_ep", "to_bp", "to_m2"})


def resolve_persona_config(
    persona: str = "instant",
    agent_mode: Optional[str] = None,
    search_budget: Optional[int] = None,
    search_max_ms: Optional[float] = None,
    no_human_delay: bool = False,
    shadow_lookahead: Optional[bool] = None,
    shadow_max_ms: Optional[float] = None,
) -> Dict[str, Any]:
    """Build effective persona config dict by merging preset with optional CLI overrides."""
    key = (persona or "instant").strip().lower()
    if key not in PERSONA_PRESETS:
        key = "instant"
    cfg = dict(PERSONA_PRESETS[key])
    if agent_mode in ("onnx_pv", "neural_search"):
        cfg["agent_mode"] = agent_mode
    if search_budget is not None:
        cfg["search_budget"] = max(0, int(search_budget))
    if search_max_ms is not None:
        cfg["search_max_ms"] = max(0.0, float(search_max_ms))
    if shadow_lookahead is not None:
        cfg["shadow_lookahead"] = bool(shadow_lookahead)
    if shadow_max_ms is not None:
        cfg["shadow_max_ms"] = float(shadow_max_ms)
    if bool(cfg.get("shadow_lookahead", False)):
        ms = float(cfg.get("shadow_max_ms", 200.0) or 200.0)
        cfg["shadow_max_ms"] = min(2000.0, max(50.0, ms))
    else:
        cfg["shadow_max_ms"] = 0.0
    if no_human_delay:
        cfg["min_delay_s"] = 0.0
        cfg["max_delay_s"] = 0.0
    return cfg


def select_persona_action(
    advice: Dict[str, Any],
    legal_actions: List[Dict[str, Any]],
    persona_cfg: Dict[str, Any],
    rng: Optional[random.Random] = None,
) -> int:
    """Select a legal action_id with controlled temperature sampling and max_prob_drop guard.

    Never picks candidates whose q_value falls more than max_prob_drop below the top-1
    candidate's q_value. Always falls back safely to a legal action_id.
    """
    if not isinstance(legal_actions, list) or not legal_actions:
        if isinstance(advice, dict):
            return int(advice.get("recommended_action_id", 0) or 0)
        return 0

    legal_ids = {int(act["action_id"]) for act in legal_actions if isinstance(act, dict) and "action_id" in act}
    fallback_id = int(legal_actions[0].get("action_id", 0)) if isinstance(legal_actions[0], dict) else 0

    raw_rec = None
    if isinstance(advice, dict) and "recommended_action_id" in advice:
        try:
            cand_rec = int(advice["recommended_action_id"])
            if cand_rec in legal_ids:
                raw_rec = cand_rec
        except (TypeError, ValueError):
            raw_rec = None

    cands_raw = advice.get("candidates") if isinstance(advice, dict) else None
    valid_cands: List[Dict[str, Any]] = []
    seen_ids = set()
    if isinstance(cands_raw, list):
        for c in cands_raw:
            if not isinstance(c, dict) or "action_id" not in c:
                continue
            try:
                aid = int(c["action_id"])
            except (TypeError, ValueError):
                continue
            if aid in legal_ids and aid not in seen_ids:
                seen_ids.add(aid)
                valid_cands.append(c)

    if not valid_cands:
        return raw_rec if raw_rec is not None else fallback_id

    best_fallback = raw_rec if raw_rec is not None else int(valid_cands[0]["action_id"])
    temp = float(persona_cfg.get("temperature", 0.0) or 0.0) if isinstance(persona_cfg, dict) else 0.0
    max_drop = float(persona_cfg.get("max_prob_drop", 0.0) or 0.0) if isinstance(persona_cfg, dict) else 0.0

    if temp <= 1e-6 or max_drop < 0.0 or len(valid_cands) <= 1:
        return best_fallback

    def _safe_float(val: Any, default: float) -> float:
        try:
            f = float(val)
            return f if math.isfinite(f) else default
        except (TypeError, ValueError):
            return default

    q_vals = [_safe_float(c.get("q_value"), 0.5) for c in valid_cands]
    top_q = max(q_vals)
    min_q = min(q_vals)
    q_spread = top_q - min_q

    # Hard blunder filter: strictly forbid candidates whose q_value drops > max_prob_drop below top_q
    eligible: List[Tuple[Dict[str, Any], float]] = []
    for c, qv in zip(valid_cands, q_vals):
        if (top_q - qv) <= (max_drop + 1e-9):
            eligible.append((c, qv))

    if not eligible:
        return best_fallback
    if len(eligible) == 1:
        return int(eligible[0][0]["action_id"])

    # When q_values are tied (typical onnx_pv output where all candidates share root_win_prob),
    # guard against picking absurdly low-prior blunders using policy prior floor.
    if q_spread <= 1e-9:
        priors_all = [_safe_float(c.get("prior"), -1.0) for c, _ in eligible]
        if all(p >= 0.0 for p in priors_all):
            max_p = max(priors_all)
            if max_p > 0.0:
                prior_floor = max(0.05, max_p * 0.2)
                filtered = [(c, qv) for (c, qv), p in zip(eligible, priors_all) if p >= prior_floor]
                if filtered:
                    eligible = filtered
        if len(eligible) == 1:
            return int(eligible[0][0]["action_id"])

    # Compute sampling scores for eligible candidates
    scores: List[float] = []
    if q_spread > 1e-9:
        # Scale q_value difference to logit-equivalent sharpness while respecting temperature
        eff_temp = max(temp * 0.25, 1e-6)
        scores = [(qv - top_q) / eff_temp for _, qv in eligible]
    else:
        logits = [_safe_float(c.get("logit"), float("nan")) for c, _ in eligible]
        if all(math.isfinite(lv) for lv in logits) and (max(logits) - min(logits)) > 1e-9:
            max_l = max(logits)
            scores = [(lv - max_l) / temp for lv in logits]
        else:
            priors = [max(_safe_float(c.get("prior"), 1.0 / len(eligible)), 1e-6) for c, _ in eligible]
            log_ps = [math.log(p) for p in priors]
            max_lp = max(log_ps)
            scores = [(lp - max_lp) / temp for lp in log_ps]

    weights: List[float] = []
    for sc in scores:
        clamped = max(-60.0, min(0.0, sc))
        weights.append(math.exp(clamped))
    total_w = sum(weights)
    if not (total_w > 0.0) or not math.isfinite(total_w):
        return best_fallback

    u = (rng.random() if rng is not None else random.random()) * total_w
    acc = 0.0
    for (c, _), w in zip(eligible, weights):
        acc += w
        if u <= acc:
            return int(c["action_id"])
    return int(eligible[-1][0]["action_id"])


def compute_human_think_delay(
    decision: Dict[str, Any],
    advice: Dict[str, Any],
    persona_cfg: Dict[str, Any],
    rng: Optional[random.Random] = None,
) -> float:
    """Compute realistic human-like thinking delay in seconds for auto mode.

    Factors:
      - Instant/disabled config -> 0.0s
      - Forced single action or obvious pass -> fast 0.2-0.5s range
      - Number of legal actions (branching factor)
      - Closeness of Top-1 vs Top-2 q_value (closer -> longer pause)
      - SelectChain window -> moderate reaction pause
    """
    if not isinstance(persona_cfg, dict):
        return 0.0
    max_d = float(persona_cfg.get("max_delay_s", 0.0) or 0.0)
    min_d = float(persona_cfg.get("min_delay_s", 0.0) or 0.0)
    if max_d <= 0.0:
        return 0.0
    min_d = max(0.0, min(min_d, max_d))

    rand_fn = rng.uniform if rng is not None else random.uniform
    decision_type = str(decision.get("decision_type", "") if isinstance(decision, dict) else "")
    legal_actions = decision.get("legal_actions", []) if isinstance(decision, dict) else []
    n_legal = len(legal_actions) if isinstance(legal_actions, list) else 0
    cands = advice.get("candidates", []) if isinstance(advice, dict) else []
    if not isinstance(cands, list):
        cands = []

    def _safe_f(val: Any, default: float) -> float:
        try:
            f = float(val)
            return f if math.isfinite(f) else default
        except (TypeError, ValueError):
            return default

    # Detect obvious / forced fast-pass decisions
    obvious_fast = n_legal <= 1
    if not obvious_fast and cands:
        top0 = cands[0] if isinstance(cands[0], dict) else {}
        top_cat = str(top0.get("category", "") or "").lower()
        top_prior = _safe_f(top0.get("prior"), 0.0)
        q_gap_check = (
            abs(_safe_f(top0.get("q_value"), 0.5) - _safe_f(cands[1].get("q_value"), 0.5))
            if (len(cands) >= 2 and isinstance(cands[1], dict))
            else 0.0
        )
        if top_cat in FAST_PASS_CATEGORIES and (top_prior >= 0.85 or q_gap_check >= 0.15):
            obvious_fast = True

    if obvious_fast:
        fast_hi = min(0.5, max_d)
        fast_lo = min(0.2, fast_hi)
        return round(rand_fn(fast_lo, fast_hi), 3)

    # Branching complexity in [0, 1]
    branch_factor = min(1.0, math.log2(max(1, n_legal)) / 3.5)

    # Closeness between Top-1 and Top-2 in [0, 1]
    closeness = 0.25
    if len(cands) >= 2 and isinstance(cands[0], dict) and isinstance(cands[1], dict):
        q1 = _safe_f(cands[0].get("q_value"), 0.5)
        q2 = _safe_f(cands[1].get("q_value"), 0.5)
        q_gap = abs(q1 - q2)
        if q_gap > 1e-6:
            closeness = max(0.0, 1.0 - min(q_gap, 0.25) / 0.25)
        else:
            p1 = _safe_f(cands[0].get("prior"), -1.0)
            p2 = _safe_f(cands[1].get("prior"), -1.0)
            if p1 >= 0.0 and p2 >= 0.0:
                p_gap = abs(p1 - p2)
                closeness = max(0.0, 1.0 - min(p_gap, 0.6) / 0.6)
            else:
                closeness = 0.5

    is_chain = decision_type == "SelectChain"
    weight = 0.35 * branch_factor + 0.50 * closeness + (0.18 if is_chain else 0.0)
    weight = max(0.0, min(1.0, weight))

    base_delay = min_d + (max_d - min_d) * weight
    if is_chain:
        # Keep chain reaction windows crisp and natural rather than overly long
        chain_cap = min(max_d, max(min_d + 0.8, max_d * 0.78))
        base_delay = min(base_delay, chain_cap)

    jittered = base_delay * rand_fn(0.85, 1.15)
    clamped = max(min_d, min(max_d, jittered))
    return round(clamped, 3)


def resolve_expansion_defaults() -> Tuple[str, str, str]:
    """Return (cdb_path, card_ir_path, extra_script_dir) from expansion cache manifest if valid."""
    if EXPANSION_MANIFEST_PATH.is_file():
        try:
            m = json.loads(EXPANSION_MANIFEST_PATH.read_text(encoding="utf-8"))
            if isinstance(m, dict) and m.get("has_expansions") is True:
                cdb_s = str(m.get("active_cdb", "") or "")
                ir_s = str(m.get("active_card_ir", "") or "")
                scr_s = str(m.get("extra_script_dir", "") or "")
                if cdb_s and ir_s and scr_s and Path(cdb_s).is_file() and Path(ir_s).is_file() and Path(scr_s).is_dir():
                    return cdb_s, ir_s, scr_s
        except Exception:
            pass
    return DEFAULT_CDB_PATH, "", ""


def parse_version_int(value: str) -> int:
    return int(value.strip(), 0)


def _load_single_cdb_names(cdb_path: str, out: Dict[int, str]) -> None:
    if not cdb_path:
        return
    p = Path(cdb_path)
    if not p.exists():
        return
    conn: Optional[sqlite3.Connection] = None
    try:
        uri = f"file:{quote(p.resolve().as_posix(), safe=':/')}?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        except sqlite3.Error:
            conn = sqlite3.connect(str(p), timeout=2.0)
        cur = conn.execute("SELECT id, name FROM texts")
        for row in cur.fetchall():
            if row[0] is not None and row[1] is not None:
                out[int(row[0])] = str(row[1])
    except Exception:
        return
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def load_card_names(cdb_path: str, overlay_cdbs: Optional[Sequence[str]] = None) -> Dict[int, str]:
    """Load read-only card code -> localized name mapping, with optional ordered DIY CDB overlays."""
    names: Dict[int, str] = {}
    _load_single_cdb_names(cdb_path, names)
    for ov in overlay_cdbs or ():
        _load_single_cdb_names(str(ov), names)
    return names


def send_frame(sock: socket.socket, proto: int, payload: bytes = b"") -> None:
    body = bytes([proto & 0xFF]) + payload
    header = struct.pack("<H", len(body))
    sock.sendall(header + body)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Socket closed while reading frame")
        buf.extend(chunk)
    return bytes(buf)


def recv_frame(sock: socket.socket) -> Tuple[int, bytes]:
    hdr = _recv_exact(sock, 2)
    (length,) = struct.unpack("<H", hdr)
    if length < 1:
        raise ValueError(f"Invalid frame length: {length}")
    body = _recv_exact(sock, length)
    return body[0], body[1:]


def _recv_frame_poll(sock: socket.socket, poll_s: float = 0.2, read_timeout_s: float = 30.0) -> Optional[Tuple[int, bytes]]:
    """Wait up to poll_s for the first header byte; once started, finish reading the full frame."""
    sock.settimeout(poll_s)
    try:
        first = sock.recv(1)
    except socket.timeout:
        return None
    if not first:
        raise ConnectionError("Socket closed while reading frame")
    sock.settimeout(max(5.0, read_timeout_s))
    second = _recv_exact(sock, 1)
    (length,) = struct.unpack("<H", first + second)
    if length < 1:
        raise ValueError(f"Invalid frame length: {length}")
    body = _recv_exact(sock, length)
    return body[0], body[1:]


def _sanitize_filename_stem(text: str, fallback: str = "session") -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f\s]+', "_", (text or "").strip()).strip("._")
    return cleaned[:48] if cleaned else fallback


def _start_stdin_control_reader(cmd_queue: "queue.Queue[Dict[str, Any]]") -> threading.Thread:
    def _reader() -> None:
        while True:
            try:
                line = sys.stdin.readline()
            except Exception:
                break
            if not line:
                break
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    cmd_queue.put(obj)
            except Exception:
                continue

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    return t


def _pack_utf16_fixed(text: str, byte_len: int = 40) -> bytes:
    raw = text.encode("utf-16-le")[: max(0, byte_len - 2)]
    return raw + b"\x00" * (byte_len - len(raw))


def build_player_info_payload(name: str) -> bytes:
    return _pack_utf16_fixed(name, 40)


def build_join_game_payload(room_pass: str = "", version: int = DEFAULT_CLIENT_VERSION, gameid: int = 0) -> bytes:
    # uint16 version, uint16 pad, uint32 gameid, char16[20] pass (40 bytes)
    return struct.pack("<HHI", version & 0xFFFF, 0, gameid & 0xFFFFFFFF) + _pack_utf16_fixed(room_pass, 40)


def parse_ydk_split(deck_path: str) -> Tuple[List[int], List[int], List[int]]:
    if not deck_path:
        return [], [], []
    p = Path(deck_path)
    if not p.exists():
        return [], [], []
    main: List[int] = []
    extra: List[int] = []
    side: List[int] = []
    section = "none"
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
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
                main.append(code)
            elif section == "extra":
                extra.append(code)
            elif section == "side":
                side.append(code)
    return main, extra, side


def parse_ydk_codes(deck_path: str) -> Tuple[List[int], List[int]]:
    main, extra, side = parse_ydk_split(deck_path)
    return main + extra, side


def choose_hand_result(
    hand_choice: str = "random",
    opponent_history: Optional[List[int]] = None,
) -> int:
    """Choose CTOS_HAND_RESULT value (1=rock, 2=scissors, 3=paper).

    Reserves opponent_history hook for future adaptive / Nash equilibrium mixed strategies.
    """
    choice = (hand_choice or "random").strip().lower()
    if choice in HAND_CHOICE_MAP:
        return HAND_CHOICE_MAP[choice]
    _ = opponent_history  # Hook reserved for opponent-distribution counter-play
    return secrets.randbelow(3) + 1


def choose_turn_order(
    turn_order: str = "auto",
    deck_path: str = "",
    main_codes: Optional[List[int]] = None,
) -> int:
    """Choose CTOS_TP_RESULT value (1=go first, 0=go second)."""
    mode = (turn_order or "auto").strip().lower()
    if mode == "first":
        return 1
    if mode == "second":
        return 0
    lower_name = Path(deck_path).name.lower() if deck_path else ""
    if any(kw in lower_name for kw in GO_SECOND_DECK_KEYWORDS):
        return 0
    if main_codes and any(code in TENPAI_CORE_CODES for code in main_codes):
        return 0
    return 1


def build_update_deck_payload(main_extra: List[int], side: List[int]) -> bytes:
    buf = struct.pack("<II", len(main_extra), len(side))
    if main_extra:
        buf += struct.pack(f"<{len(main_extra)}I", *main_extra)
    if side:
        buf += struct.pack(f"<{len(side)}I", *side)
    return buf


class _BufReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.off = 0

    def remaining(self) -> int:
        return len(self.data) - self.off

    def read_u8(self) -> int:
        v = self.data[self.off]
        self.off += 1
        return v

    def read_u16(self) -> int:
        (v,) = struct.unpack_from("<H", self.data, self.off)
        self.off += 2
        return v

    def read_u32(self) -> int:
        (v,) = struct.unpack_from("<I", self.data, self.off)
        self.off += 4
        return v

    def read_i32(self) -> int:
        (v,) = struct.unpack_from("<i", self.data, self.off)
        self.off += 4
        return v

    def skip(self, n: int) -> None:
        self.off = min(len(self.data), self.off + max(0, n))


class FoWBoardState:
    """Strictly Fog-of-War-safe local table state tracker."""

    def __init__(self, perspective_player: int = 0) -> None:
        self.perspective_player = perspective_player & 1
        self.turn_player = 0
        self.turn_count = 0
        self.phase = 0
        self.lp = [8000, 8000]
        self.deck_counts = [40, 40]
        self.extra_counts = [15, 15]
        self.my_deck_init_codes: List[int] = []
        self.my_extra_init_codes: List[int] = []
        self.my_deck_multiset: List[int] = []
        self.current_chain: List[Dict[str, Any]] = []
        # Key: (controller, location, sequence) -> dict
        self.zones: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
        self.public_history: List[Dict[str, Any]] = []
        # M13: per-player publicly activated card codes this turn (cleared on MSG_NEW_TURN) & pending HINT_SELECTMSG
        self.used_hopt_codes: List[List[int]] = [[], []]
        self.pending_select_hint: List[int] = [0, 0]
        # M20 Phase 3A: own-turn summon counter (MSG_SUMMONING=60 / MSG_SPSUMMONING=62 / MSG_FLIPSUMMONING=64)
        self.my_turn_summon_count: int = 0
        # M20: FoW-safe opponent known hand cards & chronological public event stream
        self.opp_known_hand_counts: Dict[int, int] = {}
        self.opp_known_hand_by_seq: Dict[int, int] = {}
        self.pending_public_events: List[str] = []
        self.recent_public_events: List[str] = []
        self.card_names: Dict[int, str] = {}
        self.winner: Optional[int] = None
        self.win_reason: Optional[int] = None
        self.is_observer: bool = False

    def set_deck_codes(self, main_codes: List[int], extra_codes: Optional[List[int]] = None) -> None:
        self.my_deck_init_codes = sorted(int(c) for c in main_codes if int(c) > 0)
        self.my_deck_multiset = list(self.my_deck_init_codes)
        self.my_extra_init_codes = [int(c) for c in (extra_codes or []) if int(c) > 0]

    def set_card_names(self, card_names: Optional[Dict[int, str]]) -> None:
        self.card_names = dict(card_names or {})

    def _card_label(self, code: int) -> str:
        clean = int(code) & 0x7FFFFFFF
        if clean <= 0:
            return "未知卡"
        return self.card_names.get(clean) or f"卡[{clean}]"

    def _actor_label(self, player: int) -> str:
        return "我方" if (player & 1) == self.perspective_player else "对方"

    def reset_opp_known_hand(self) -> None:
        self.opp_known_hand_counts.clear()
        self.opp_known_hand_by_seq.clear()

    def record_opp_known_hand(self, code: int, seq: Optional[int] = None) -> None:
        clean = int(code) & 0x7FFFFFFF
        if clean <= 0:
            return
        if seq is not None:
            old_code = self.opp_known_hand_by_seq.get(seq)
            if old_code == clean:
                return
            if old_code is not None:
                prev_cnt = int(self.opp_known_hand_counts.get(old_code, 0))
                if prev_cnt <= 1:
                    self.opp_known_hand_counts.pop(old_code, None)
                else:
                    self.opp_known_hand_counts[old_code] = prev_cnt - 1
            self.opp_known_hand_by_seq[seq] = clean
        self.opp_known_hand_counts[clean] = int(self.opp_known_hand_counts.get(clean, 0)) + 1

    def consume_opp_known_hand(self, code: int, seq: Optional[int] = None) -> None:
        clean = int(code) & 0x7FFFFFFF
        if seq is not None:
            self.opp_known_hand_by_seq.pop(seq, None)
        if clean <= 0:
            return
        cur = int(self.opp_known_hand_counts.get(clean, 0))
        if cur <= 1:
            self.opp_known_hand_counts.pop(clean, None)
        else:
            self.opp_known_hand_counts[clean] = cur - 1

    def push_public_event(self, text: str) -> None:
        msg = str(text or "").strip()
        if not msg:
            return
        self.pending_public_events.append(msg)
        if len(self.pending_public_events) > 64:
            self.pending_public_events = self.pending_public_events[-64:]
        self.recent_public_events.append(msg)
        if len(self.recent_public_events) > 64:
            self.recent_public_events = self.recent_public_events[-64:]

    def consume_public_events(self, limit: int = 20) -> List[str]:
        if limit <= 0 or not self.pending_public_events:
            return []
        take = min(int(limit), len(self.pending_public_events))
        out = self.pending_public_events[:take]
        self.pending_public_events = self.pending_public_events[take:]
        return out

    def init_deck_for_duel(self) -> None:
        me = self.perspective_player & 1
        target_main_len = max(0, int(self.deck_counts[me]))
        if self.my_deck_init_codes:
            self.my_deck_multiset = sorted(self.my_deck_init_codes)
        else:
            self.my_deck_multiset = [0] * target_main_len
        if self.my_extra_init_codes:
            for seq, code in enumerate(self.my_extra_init_codes):
                self.set_card(me, LOCATION_EXTRA, seq, POS_FACEDOWN_DEFENSE, code)

    def deck_remove_card(self, code: int) -> None:
        c = int(code) & 0x7FFFFFFF
        if c > 0:
            idx = bisect.bisect_left(self.my_deck_multiset, c)
            if idx < len(self.my_deck_multiset) and self.my_deck_multiset[idx] == c:
                self.my_deck_multiset.pop(idx)
                return
        if self.my_deck_multiset:
            self.my_deck_multiset.pop(0)

    def deck_add_card(self, code: int) -> None:
        c = int(code) & 0x7FFFFFFF if self.my_deck_init_codes else 0
        bisect.insort(self.my_deck_multiset, c)

    def _is_hidden(self, controller: int, location: int, position: int) -> bool:
        if (controller & 1) == self.perspective_player:
            return False
        if location == LOCATION_HAND:
            return (position & POS_FACEUP) == 0
        if location in (LOCATION_MZONE, LOCATION_SZONE, LOCATION_REMOVED, LOCATION_EXTRA):
            return (position & POS_FACEDOWN) != 0
        return location == LOCATION_DECK

    def set_card(
        self,
        controller: int,
        location: int,
        sequence: int,
        position: int,
        code: int,
        attack: int = 0,
        defense: int = 0,
        is_negated: bool = False,
        level: int = 0,
        rank: int = 0,
        link: int = 0,
    ) -> None:
        if location == LOCATION_DECK or (location & LOCATION_OVERLAY):
            return
        con = controller & 1
        hidden = self._is_hidden(con, location, position)
        safe_code = 0 if hidden else int(code)
        self.zones[(con, location, sequence)] = {
            "code": safe_code,
            "controller": con,
            "location": location,
            "sequence": sequence,
            "position": position,
            "attack": 0 if hidden else int(attack),
            "defense": 0 if hidden else int(defense),
            "level": 0 if hidden else int(level),
            "rank": 0 if hidden else int(rank),
            "link": 0 if hidden else int(link),
            "is_masked": bool(hidden),
            "is_negated": False if hidden else bool(is_negated),
            "active_flags": [],
        }

    def update_card_query(
        self,
        controller: int,
        location: int,
        sequence: int,
        fields: Dict[str, Any],
    ) -> None:
        if location == LOCATION_DECK or (location & LOCATION_OVERLAY):
            return
        con = controller & 1
        key = (con, location, sequence)
        existing = self.zones.get(key)
        pos = int(fields.get("position", existing["position"] if existing else (
            POS_FACEDOWN_DEFENSE if (con != self.perspective_player and location in (LOCATION_HAND, LOCATION_EXTRA)) else POS_FACEUP_ATTACK
        )))
        is_public_flag = bool(fields.get("is_public", False))
        hidden = self._is_hidden(con, location, pos) and not (
            is_public_flag and location == LOCATION_HAND and con != self.perspective_player
        )
        if hidden:
            self.zones[key] = {
                "code": 0,
                "controller": con,
                "location": location,
                "sequence": sequence,
                "position": pos,
                "attack": 0,
                "defense": 0,
                "level": 0,
                "rank": 0,
                "link": 0,
                "is_masked": True,
                "is_negated": False,
                "active_flags": [],
            }
            return

        new_code = int(fields["code"]) if "code" in fields else (int(existing["code"]) if existing else 0)
        if existing and not existing.get("is_masked", False) and "code" in fields and existing.get("code", 0) not in (0, new_code):
            # Slot now holds a different card; reset stale stats before applying new query fields
            base: Dict[str, Any] = {
                "attack": 0,
                "defense": 0,
                "level": 0,
                "rank": 0,
                "link": 0,
                "is_negated": False,
                "active_flags": [],
            }
        elif existing and not existing.get("is_masked", False):
            base = dict(existing)
        else:
            base = {
                "attack": 0,
                "defense": 0,
                "level": 0,
                "rank": 0,
                "link": 0,
                "is_negated": False,
                "active_flags": [],
            }

        self.zones[key] = {
            "code": new_code,
            "controller": con,
            "location": location,
            "sequence": sequence,
            "position": pos,
            "attack": int(fields.get("attack", base.get("attack", 0))),
            "defense": int(fields.get("defense", base.get("defense", 0))),
            "level": int(fields.get("level", base.get("level", 0))),
            "rank": int(fields.get("rank", base.get("rank", 0))),
            "link": int(fields.get("link", base.get("link", 0))),
            "is_masked": False,
            "is_negated": bool(fields.get("is_negated", base.get("is_negated", False))),
            "active_flags": list(base.get("active_flags", [])),
        }

    def remove_card(self, controller: int, location: int, sequence: int) -> None:
        self.zones.pop((controller & 1, location, sequence), None)

    def record_used_hopt(self, controller: int, code: int) -> None:
        clean = int(code) & 0x7FFFFFFF
        if clean == 0:
            return
        bucket = self.used_hopt_codes[controller & 1]
        if clean not in bucket:
            bucket.append(clean)

    def consume_select_hint(self, player: int) -> int:
        p = player & 1
        val = int(self.pending_select_hint[p])
        self.pending_select_hint[p] = 0
        return val

    def push_history(self, actor: int, event_kind: int, card_code: int, chain_depth: int = 0) -> None:
        safe_code = 0 if event_kind == 4 else int(card_code)
        self.public_history.append(
            {
                "actor": actor & 1,
                "turn": self.turn_count,
                "phase": self.phase,
                "event_kind": event_kind,
                "card_code": safe_code,
                "chain_depth": chain_depth,
            }
        )
        if len(self.public_history) > 64:
            self.public_history = self.public_history[-64:]

    def export_state_json(self) -> Dict[str, Any]:
        opp = 1 - self.perspective_player
        revealed: set[int] = set()
        for c in self.zones.values():
            if (int(c.get("controller", -1)) & 1) != opp:
                continue
            if c.get("is_masked", False):
                continue
            if self._is_hidden(opp, int(c.get("location", 0)), int(c.get("position", 0))):
                continue
            code = int(c.get("code", 0)) & 0x7FFFFFFF
            if code > 0:
                revealed.add(code)
        for ev in self.public_history:
            if (int(ev.get("actor", -1)) & 1) != opp:
                continue
            if int(ev.get("event_kind", 4)) == 4:
                continue
            code = int(ev.get("card_code", 0)) & 0x7FFFFFFF
            if code > 0:
                revealed.add(code)
        for code in self.used_hopt_codes[opp]:
            clean = int(code) & 0x7FFFFFFF
            if clean > 0:
                revealed.add(clean)
        return {
            "perspective_player": self.perspective_player,
            "turn_player": self.turn_player,
            "turn_count": self.turn_count,
            "phase": self.phase,
            "lp": list(self.lp),
            "my_deck_multiset": list(self.my_deck_multiset),
            "my_deck_sorted": True,
            "opp_deck_count": int(self.deck_counts[opp]),
            "opp_revealed_codes": sorted(revealed),
            "field_cards": list(self.zones.values()),
            "current_chain": list(self.current_chain),
            "active_locks": [],
            "used_hopt_codes": [list(self.used_hopt_codes[0]), list(self.used_hopt_codes[1])],
        }


def _select_sum_dfs(
    params: List[Tuple[int, int]],
    idx: int,
    acc: int,
    min_cnt: int,
    max_cnt: int,
    chosen: List[int],
) -> bool:
    if acc == 0 and min_cnt <= len(chosen) <= max_cnt:
        return True
    if idx >= len(params) or acc < 0 or len(chosen) >= max_cnt:
        return False
    p1, p2 = params[idx]
    chosen.append(idx)
    if p1 > 0 and _select_sum_dfs(params, idx + 1, acc - p1, min_cnt, max_cnt, chosen):
        return True
    if p2 > 0 and p2 != p1 and _select_sum_dfs(params, idx + 1, acc - p2, min_cnt, max_cnt, chosen):
        return True
    chosen.pop()
    return _select_sum_dfs(params, idx + 1, acc, min_cnt, max_cnt, chosen)


def _pick_bit_combos(avail: int, count: int, max_bit: int, limit: int = 8) -> List[int]:
    bits = [1 << i for i in range(max_bit) if avail & (1 << i)]
    if count <= 0 or not bits:
        return [0]
    if count >= len(bits):
        val = 0
        for b in bits:
            val |= b
        return [val]
    out: List[int] = []
    for combo in itertools.combinations(bits, count):
        val = 0
        for b in combo:
            val |= b
        out.append(val)
        if len(out) >= limit:
            break
    return out if out else [0]


def _parse_query_card_block(r: _BufReader, block_end: int) -> Dict[str, Any]:
    """Parse one ygopro-core card::get_infos block after reading block_len(u32)."""
    fields: Dict[str, Any] = {}
    if r.remaining() < 4 or r.off + 4 > block_end:
        r.off = block_end
        return fields
    flags = r.read_u32()

    def _can_read(n: int) -> bool:
        return r.off + n <= block_end and r.remaining() >= n

    if flags & QUERY_CODE and _can_read(4):
        fields["code"] = r.read_u32()
    if flags & QUERY_POSITION and _can_read(4):
        info_loc = r.read_u32()
        fields["controller"] = info_loc & 0xFF
        fields["location"] = (info_loc >> 8) & 0xFF
        fields["sequence"] = (info_loc >> 16) & 0xFF
        fields["position"] = (info_loc >> 24) & 0xFF
    if flags & QUERY_ALIAS and _can_read(4):
        r.skip(4)
    if flags & QUERY_TYPE and _can_read(4):
        fields["card_type"] = r.read_u32()
    if flags & QUERY_LEVEL and _can_read(4):
        fields["level"] = r.read_u32()
    if flags & QUERY_RANK and _can_read(4):
        fields["rank"] = r.read_u32()
    if flags & QUERY_ATTRIBUTE and _can_read(4):
        r.skip(4)
    if flags & QUERY_RACE and _can_read(4):
        r.skip(4)
    if flags & QUERY_ATTACK and _can_read(4):
        fields["attack"] = r.read_i32()
    if flags & QUERY_DEFENSE and _can_read(4):
        fields["defense"] = r.read_i32()
    if flags & QUERY_BASE_ATTACK and _can_read(4):
        r.skip(4)
    if flags & QUERY_BASE_DEFENSE and _can_read(4):
        r.skip(4)
    if flags & QUERY_REASON and _can_read(4):
        r.skip(4)
    if flags & QUERY_REASON_CARD and _can_read(4):
        r.skip(4)
    if flags & QUERY_EQUIP_CARD and _can_read(4):
        r.skip(4)
    if flags & QUERY_TARGET_CARD and _can_read(4):
        cnt = r.read_i32()
        if cnt > 0:
            r.skip(min(block_end - r.off, cnt * 4))
    if flags & QUERY_OVERLAY_CARD and _can_read(4):
        cnt = r.read_i32()
        if cnt > 0:
            r.skip(min(block_end - r.off, cnt * 4))
    if flags & QUERY_COUNTERS and _can_read(4):
        cnt = r.read_i32()
        if cnt > 0:
            r.skip(min(block_end - r.off, cnt * 4))
    if flags & QUERY_OWNER and _can_read(4):
        r.skip(4)
    if flags & QUERY_STATUS and _can_read(4):
        status_val = r.read_u32()
        fields["is_negated"] = bool(status_val & STATUS_DISABLED)
    if flags & QUERY_IS_PUBLIC and _can_read(4):
        fields["is_public"] = bool(r.read_u32())
    if flags & QUERY_LSCALE and _can_read(4):
        r.skip(4)
    if flags & QUERY_RSCALE and _can_read(4):
        r.skip(4)
    if flags & QUERY_LINK and _can_read(8):
        fields["link"] = r.read_u32()
        r.skip(4)  # link_marker

    r.off = block_end
    return fields


def parse_game_msg_decision(
    msg_id: int,
    payload: bytes,
    state: FoWBoardState,
) -> Optional[Dict[str, Any]]:
    """Parse STOC_GAME_MSG payload into either state update (None) or a decision descriptor."""
    r = _BufReader(payload)

    if msg_id == MSG_START:
        if r.remaining() < 17:
            return None
        ptype = r.read_u8()
        state.is_observer = (ptype & 0xF0) != 0
        state.perspective_player = ptype & 1
        r.read_u8()  # master rule byte
        lp0 = r.read_i32()
        lp1 = r.read_i32()
        state.lp = [lp0, lp1]
        d0 = r.read_u16()
        e0 = r.read_u16()
        d1 = r.read_u16()
        e1 = r.read_u16()
        state.deck_counts = [d0, d1]
        state.extra_counts = [e0, e1]
        state.zones.clear()
        state.current_chain.clear()
        state.public_history.clear()
        state.used_hopt_codes = [[], []]
        state.pending_select_hint = [0, 0]
        state.my_turn_summon_count = 0
        state.reset_opp_known_hand()
        state.pending_public_events.clear()
        state.recent_public_events.clear()
        state.init_deck_for_duel()
        return None

    if msg_id == MSG_WIN:
        if r.remaining() >= 2:
            state.winner = r.read_u8()
            state.win_reason = r.read_u8()
        return None

    if msg_id == MSG_HINT:
        if r.remaining() >= 6:
            htype = r.read_u8()
            hp = r.read_u8() & 1
            hdata = r.read_u32()
            if htype == HINT_SELECTMSG:
                state.pending_select_hint[hp] = int(hdata)
        return None

    if msg_id == MSG_NEW_TURN:
        if r.remaining() >= 1:
            state.turn_player = r.read_u8() & 1
            state.turn_count += 1
            state.used_hopt_codes = [[], []]
            state.pending_select_hint = [0, 0]
            state.my_turn_summon_count = 0
            state.push_public_event(f"T{state.turn_count} {state._actor_label(state.turn_player)}回合开始")
        return None

    if msg_id == MSG_NEW_PHASE:
        if r.remaining() >= 2:
            state.phase = r.read_u16()
        return None

    if msg_id in (MSG_DAMAGE, MSG_PAY_LPCOST):
        if r.remaining() >= 5:
            p = r.read_u8() & 1
            val = r.read_u32()
            state.lp[p] = max(0, state.lp[p] - int(val))
            verb = "受到" if msg_id == MSG_DAMAGE else "支付"
            unit = "点伤害" if msg_id == MSG_DAMAGE else "点LP"
            state.push_public_event(f"{state._actor_label(p)}{verb}{int(val)}{unit}(LP={state.lp[p]})")
        return None

    if msg_id == MSG_RECOVER:
        if r.remaining() >= 5:
            p = r.read_u8() & 1
            val = r.read_u32()
            state.lp[p] = state.lp[p] + int(val)
            state.push_public_event(f"{state._actor_label(p)}回复{int(val)}点LP(LP={state.lp[p]})")
        return None

    if msg_id == MSG_LPUPDATE:
        if r.remaining() >= 5:
            p = r.read_u8() & 1
            val = r.read_u32()
            state.lp[p] = int(val)
        return None

    if msg_id == MSG_DRAW:
        if r.remaining() < 2:
            return None
        player = r.read_u8() & 1
        count = r.read_u8()
        state.deck_counts[player] = max(0, state.deck_counts[player] - count)
        existing_seqs = [
            seq for (con, loc, seq) in state.zones.keys()
            if con == player and loc == LOCATION_HAND
        ]
        next_seq = (max(existing_seqs) + 1) if existing_seqs else 0
        for _ in range(count):
            if r.remaining() < 4:
                break
            raw_code = r.read_u32()
            is_pub = (raw_code & 0x80000000) != 0
            code = raw_code & 0x7FFFFFFF
            if player == state.perspective_player:
                state.deck_remove_card(code)
                state.set_card(player, LOCATION_HAND, next_seq, POS_FACEUP_ATTACK if is_pub else POS_FACEDOWN_DEFENSE, code)
            elif is_pub:
                state.set_card(player, LOCATION_HAND, next_seq, POS_FACEUP_ATTACK, code)
            else:
                state.set_card(player, LOCATION_HAND, next_seq, POS_FACEDOWN_DEFENSE, 0)
            next_seq += 1
        return None

    if msg_id == MSG_CONFIRM_CARDS:
        if r.remaining() < 3:
            return None
        _player = r.read_u8() & 1
        _skip_panel = r.read_u8()
        count = r.read_u8()
        opp = 1 - state.perspective_player
        confirmed_labels: List[str] = []
        confirmed_owner: Optional[int] = None
        for _ in range(count):
            if r.remaining() < 7:
                break
            code = r.read_u32() & 0x7FFFFFFF
            con = r.read_u8() & 1
            loc = r.read_u8()
            seq = r.read_u8()
            if code > 0:
                if confirmed_owner is None:
                    confirmed_owner = con
                confirmed_labels.append(state._card_label(code))
                if con == opp and loc == LOCATION_HAND:
                    state.record_opp_known_hand(code, seq=seq)
        if confirmed_labels:
            actor = state._actor_label(confirmed_owner if confirmed_owner is not None else opp)
            state.push_public_event(f"{actor}展示/检索 {len(confirmed_labels)}张: {', '.join(confirmed_labels)}")
        return None

    if msg_id == MSG_SHUFFLE_HAND:
        if r.remaining() < 2:
            return None
        player = r.read_u8() & 1
        count = r.read_u8()
        # Strict FoW: discard all hand card codes in shuffle packet; keep opp known count multiset only
        r.skip(4 * count)
        if player == (1 - state.perspective_player):
            state.opp_known_hand_by_seq.clear()
        return None

    if msg_id == MSG_MOVE:
        if r.remaining() >= 16:
            code = r.read_u32()
            clean_code = int(code) & 0x7FFFFFFF
            p_con = r.read_u8() & 1
            p_loc = r.read_u8()
            p_seq = r.read_u8()
            p_pos = r.read_u8()
            n_con = r.read_u8() & 1
            n_loc = r.read_u8()
            n_seq = r.read_u8()
            n_pos = r.read_u8()
            p_is_overlay = (p_loc & LOCATION_OVERLAY) != 0
            n_is_overlay = (n_loc & LOCATION_OVERLAY) != 0
            opp = 1 - state.perspective_player
            p_is_public = (
                p_loc == LOCATION_GRAVE
                or (
                    p_loc in (LOCATION_REMOVED, LOCATION_MZONE, LOCATION_SZONE, LOCATION_EXTRA)
                    and (p_pos & POS_FACEDOWN) == 0
                )
            )
            n_is_public = (
                n_loc == LOCATION_GRAVE
                or (
                    n_loc in (LOCATION_REMOVED, LOCATION_MZONE, LOCATION_SZONE, LOCATION_EXTRA)
                    and (n_pos & POS_FACEDOWN) == 0
                )
            )
            if p_loc == LOCATION_DECK:
                state.deck_counts[p_con] = max(0, state.deck_counts[p_con] - 1)
                if p_con == state.perspective_player:
                    state.deck_remove_card(code)
            elif p_loc == LOCATION_EXTRA:
                state.extra_counts[p_con] = max(0, state.extra_counts[p_con] - 1)
            if n_loc == LOCATION_DECK:
                state.deck_counts[n_con] += 1
                if n_con == state.perspective_player:
                    state.deck_add_card(code)
            elif n_loc == LOCATION_EXTRA:
                state.extra_counts[n_con] += 1
            if p_loc != 0 and not p_is_overlay:
                state.remove_card(p_con, p_loc, p_seq)
            if n_loc != 0 and not n_is_overlay:
                hidden = state._is_hidden(n_con, n_loc, n_pos)
                state.set_card(n_con, n_loc, n_seq, n_pos, 0 if hidden else code)
                if n_loc == LOCATION_MZONE and not hidden:
                    state.push_history(n_con, 2, code)
                elif n_loc in (LOCATION_MZONE, LOCATION_SZONE) and hidden:
                    state.push_history(n_con, 4, 0)

            # M20: FoW-safe opponent known hand tracking
            if n_con == opp and n_loc == LOCATION_HAND and p_loc != LOCATION_HAND and p_is_public and clean_code > 0:
                state.record_opp_known_hand(clean_code, seq=n_seq)
            elif p_con == opp and p_loc == LOCATION_HAND and n_loc != LOCATION_HAND:
                if n_is_public and clean_code > 0:
                    state.consume_opp_known_hand(clean_code, seq=p_seq)
                else:
                    # Face-down set / return to deck: clear stale seq slot only, never deduct card counts
                    state.opp_known_hand_by_seq.pop(p_seq, None)

            # M20: FoW-safe public movement events
            if not p_is_overlay and not n_is_overlay:
                if n_loc == LOCATION_HAND and p_loc != LOCATION_HAND and p_is_public and clean_code > 0:
                    src_zh = {
                        LOCATION_GRAVE: "墓地",
                        LOCATION_REMOVED: "除外区",
                        LOCATION_MZONE: "怪兽区",
                        LOCATION_SZONE: "魔陷区",
                        LOCATION_EXTRA: "额外区",
                    }.get(p_loc, "公开区")
                    state.push_public_event(f"{state._actor_label(n_con)}从{src_zh}回收 {state._card_label(clean_code)} 至手牌")
                elif n_loc == LOCATION_GRAVE and p_loc != LOCATION_GRAVE and clean_code > 0:
                    state.push_public_event(f"{state._actor_label(n_con)}的 {state._card_label(clean_code)} 送墓")
                elif n_loc == LOCATION_REMOVED and p_loc != LOCATION_REMOVED and (n_pos & POS_FACEDOWN) == 0 and clean_code > 0:
                    state.push_public_event(f"{state._actor_label(n_con)}的 {state._card_label(clean_code)} 表侧除外")
                elif n_loc in (LOCATION_MZONE, LOCATION_SZONE) and (n_pos & POS_FACEDOWN) != 0 and p_loc not in (LOCATION_MZONE, LOCATION_SZONE):
                    zone_zh = "怪兽" if n_loc == LOCATION_MZONE else "魔陷"
                    state.push_public_event(f"{state._actor_label(n_con)}盖放1张{zone_zh}")
        return None

    if msg_id == MSG_POS_CHANGE:
        if r.remaining() >= 9:
            code = r.read_u32()
            con = r.read_u8() & 1
            loc = r.read_u8()
            seq = r.read_u8()
            _p_pos = r.read_u8()
            n_pos = r.read_u8()
            hidden = state._is_hidden(con, loc, n_pos)
            state.set_card(con, loc, seq, n_pos, 0 if hidden else code)
        return None

    if msg_id == MSG_SET:
        if r.remaining() >= 8:
            _code = r.read_u32()  # strictly discarded for FoW
            con = r.read_u8() & 1
            loc = r.read_u8()
            seq = r.read_u8()
            pos = r.read_u8()
            state.set_card(con, loc, seq, pos, 0)
            state.push_history(con, 4, 0)
            zone_zh = "怪兽" if loc == LOCATION_MZONE else "魔陷"
            state.push_public_event(f"{state._actor_label(con)}盖放1张{zone_zh}")
        return None

    if msg_id in (MSG_SUMMONING, MSG_SPSUMMONING, MSG_FLIPSUMMONING):
        if r.remaining() >= 8:
            code = r.read_u32() & 0x7FFFFFFF
            info_loc = r.read_u32()
            con = info_loc & 1
            pos = (info_loc >> 24) & 0xFF
            if con == state.perspective_player:
                state.my_turn_summon_count += 1
            if (pos & POS_FACEDOWN) == 0 and code > 0:
                verb = {
                    MSG_SUMMONING: "通召",
                    MSG_SPSUMMONING: "特招",
                    MSG_FLIPSUMMONING: "反转召唤",
                }[msg_id]
                state.push_public_event(f"{state._actor_label(con)}{verb} {state._card_label(code)}")
        return None

    if msg_id == MSG_CHAINING:
        if r.remaining() >= 16:
            code = r.read_u32()
            _info_loc = r.read_u32()
            trig_con = r.read_u8() & 1
            trig_loc = r.read_u8()
            trig_seq = r.read_u8()
            desc = r.read_u32()
            chain_cnt = r.read_u8()
            state.current_chain.append(
                {
                    "chain_index": int(chain_cnt),
                    "triggering_player": int(trig_con),
                    "code": int(code),
                    "triggering_location": int(trig_loc),
                    "sequence": int(trig_seq),
                    "desc": int(desc),
                }
            )
            state.record_used_hopt(trig_con, code)
            state.push_history(trig_con, 0, code, chain_depth=chain_cnt)
            state.push_public_event(f"{state._actor_label(trig_con)}发动(C{int(chain_cnt)}) {state._card_label(code)}")
        return None

    if msg_id == MSG_CHAIN_SOLVED:
        chain_idx = r.read_u8() if r.remaining() >= 1 else 0
        if state.current_chain:
            matched_pos = None
            for i in range(len(state.current_chain) - 1, -1, -1):
                if int(state.current_chain[i].get("chain_index", -1)) == int(chain_idx):
                    matched_pos = i
                    break
            if matched_pos is not None:
                state.current_chain.pop(matched_pos)
            else:
                state.current_chain.pop()
        return None

    if msg_id == MSG_CHAIN_END:
        state.current_chain.clear()
        return None

    if msg_id == MSG_UPDATE_DATA:
        if r.remaining() < 2:
            return None
        player = r.read_u8() & 1
        location = r.read_u8()
        if location == LOCATION_DECK or (location & LOCATION_OVERLAY):
            return None
        seq = 0
        while r.remaining() >= 4:
            block_start = r.off
            block_len = r.read_u32()
            if block_len < 4 or block_start + block_len > len(r.data):
                break
            block_end = block_start + block_len
            if block_len == 4:
                if location in (LOCATION_MZONE, LOCATION_SZONE):
                    state.remove_card(player, location, seq)
                elif location in NON_FIELD_UPDATE_LOCATIONS:
                    if player != state.perspective_player and location in (LOCATION_HAND, LOCATION_EXTRA):
                        state.set_card(player, location, seq, POS_FACEDOWN_DEFENSE, 0)
                    elif (player, location, seq) not in state.zones:
                        state.set_card(player, location, seq, POS_FACEDOWN_DEFENSE, 0)
            else:
                fields = _parse_query_card_block(r, block_end)
                state.update_card_query(player, location, seq, fields)
            r.off = block_end
            seq += 1
        if location in NON_FIELD_UPDATE_LOCATIONS:
            stale_keys = [
                k for k in state.zones.keys()
                if k[0] == player and k[1] == location and k[2] >= seq
            ]
            for k in stale_keys:
                state.zones.pop(k, None)
            if location == LOCATION_EXTRA:
                state.extra_counts[player] = seq
        return None

    if msg_id == MSG_UPDATE_CARD:
        if r.remaining() < 7:
            return None
        player = r.read_u8() & 1
        location = r.read_u8()
        seq = r.read_u8()
        if location == LOCATION_DECK or (location & LOCATION_OVERLAY):
            return None
        block_start = r.off
        block_len = r.read_u32()
        if block_len < 4 or block_start + block_len > len(r.data):
            return None
        block_end = block_start + block_len
        if block_len == 4:
            if location in (LOCATION_MZONE, LOCATION_SZONE):
                state.remove_card(player, location, seq)
        else:
            fields = _parse_query_card_block(r, block_end)
            state.update_card_query(player, location, seq, fields)
        return None

    if msg_id == MSG_SELECT_IDLECMD:
        if r.remaining() < 1:
            return None
        player = r.read_u8() & 1
        actions: List[Dict[str, Any]] = []
        raw_responses: List[bytes] = []

        def _add(cat: str, code: int, desc: int, loc: int, seq: int, resp_i: int) -> None:
            actions.append(
                {
                    "action_id": len(actions),
                    "category": cat,
                    "card_code": int(code),
                    "desc_id": int(desc),
                    "location": int(loc),
                    "sequence": int(seq),
                    "raw_responsei": int(resp_i),
                }
            )
            raw_responses.append(struct.pack("<I", resp_i & 0xFFFFFFFF))

        def _read_card_list(cat: str, base_type: int, has_desc: bool = False) -> None:
            if r.remaining() < 1:
                return
            cnt = r.read_u8()
            for i in range(cnt):
                if r.remaining() < (11 if has_desc else 7):
                    break
                code = r.read_u32() & 0x7FFFFFFF
                _con = r.read_u8()
                loc = r.read_u8()
                seq = r.read_u8()
                desc = r.read_u32() if has_desc else 0
                _add(cat, code, desc, loc, seq, (i << 16) | base_type)

        _read_card_list("summon", 0, False)
        _read_card_list("spsummon", 1, False)
        _read_card_list("repos", 2, False)
        _read_card_list("mset", 3, False)
        _read_card_list("sset", 4, False)
        _read_card_list("activate", 5, True)

        to_bp = r.read_u8() if r.remaining() >= 1 else 0
        to_ep = r.read_u8() if r.remaining() >= 1 else 0
        if to_bp:
            _add("to_bp", 0, 0, 0, 0, 6)
        if to_ep or not actions:
            _add("to_ep", 0, 0, 0, 0, 7)

        return {
            "msg_id": msg_id,
            "decision_type": "IdleCmd",
            "player": player,
            "cancelable": False,
            "legal_actions": actions,
            "raw_responses": raw_responses,
        }

    if msg_id == MSG_SELECT_BATTLECMD:
        if r.remaining() < 1:
            return None
        player = r.read_u8() & 1
        actions = []
        raw_responses = []

        def _add_b(
            cat: str,
            code: int,
            desc: int,
            loc: int,
            seq: int,
            resp_i: int,
            can_direct: Optional[bool] = None,
        ) -> None:
            entry: Dict[str, Any] = {
                "action_id": len(actions),
                "category": cat,
                "card_code": int(code),
                "desc_id": int(desc),
                "location": int(loc),
                "sequence": int(seq),
                "raw_responsei": int(resp_i),
            }
            if can_direct is not None:
                entry["can_direct"] = bool(can_direct)
            actions.append(entry)
            raw_responses.append(struct.pack("<I", resp_i & 0xFFFFFFFF))

        act_cnt = r.read_u8() if r.remaining() >= 1 else 0
        for i in range(act_cnt):
            if r.remaining() < 11:
                break
            code = r.read_u32() & 0x7FFFFFFF
            _con = r.read_u8()
            loc = r.read_u8()
            seq = r.read_u8()
            desc = r.read_u32()
            _add_b("activate", code, desc, loc, seq, (i << 16) | 0)

        atk_cnt = r.read_u8() if r.remaining() >= 1 else 0
        for i in range(atk_cnt):
            if r.remaining() < 8:
                break
            code = r.read_u32()
            _con = r.read_u8()
            loc = r.read_u8()
            seq = r.read_u8()
            _direct = r.read_u8()
            _add_b("attack", code, 0, loc, seq, (i << 16) | 1, can_direct=bool(_direct))

        to_m2 = r.read_u8() if r.remaining() >= 1 else 0
        to_ep = r.read_u8() if r.remaining() >= 1 else 0
        if to_m2:
            _add_b("to_m2", 0, 0, 0, 0, 2)
        if to_ep or not actions:
            _add_b("to_ep", 0, 0, 0, 0, 3)

        return {
            "msg_id": msg_id,
            "decision_type": "BattleCmd",
            "player": player,
            "cancelable": False,
            "legal_actions": actions,
            "raw_responses": raw_responses,
        }

    if msg_id == MSG_SELECT_CHAIN:
        if r.remaining() < 3:
            return None
        player = r.read_u8() & 1
        chain_cnt = r.read_u8()
        _spe_cnt = r.read_u8()
        _hint0 = r.read_u32() if r.remaining() >= 4 else 0
        _hint1 = r.read_u32() if r.remaining() >= 4 else 0
        parsed_items: List[Tuple[int, int, int, int, int, int]] = []
        any_forced = False
        for i in range(chain_cnt):
            # Exact ygopro-core item layout: 14 bytes
            # flag(1) + forced(1) + code(4) + con(1) + loc(1) + seq(1) + subseq(1) + desc(4)
            if r.remaining() < 14:
                break
            _flag = r.read_u8()
            item_forced = r.read_u8()
            if item_forced != 0:
                any_forced = True
            code = r.read_u32()
            _con = r.read_u8()
            loc = r.read_u8()
            seq = r.read_u8()
            _sub = r.read_u8()
            desc = r.read_u32()
            parsed_items.append((i, code, loc, seq, desc, item_forced))

        actions = []
        raw_responses = []
        for i, code, loc, seq, desc, _forced in parsed_items:
            actions.append(
                {
                    "action_id": len(actions),
                    "category": "chain",
                    "card_code": int(code),
                    "desc_id": int(desc),
                    "location": int(loc),
                    "sequence": int(seq),
                    "raw_responsei": i,
                }
            )
            raw_responses.append(struct.pack("<i", i))
        if not any_forced:
            actions.append(
                {
                    "action_id": len(actions),
                    "category": "cancel",
                    "card_code": 0,
                    "desc_id": 0,
                    "location": 0,
                    "sequence": 0,
                    "raw_responsei": -1,
                }
            )
            raw_responses.append(struct.pack("<i", -1))
        return {
            "msg_id": msg_id,
            "decision_type": "SelectChain",
            "player": player,
            "chain_cnt": chain_cnt,
            "cancelable": not any_forced,
            "legal_actions": actions,
            "raw_responses": raw_responses,
        }

    if msg_id in (MSG_SELECT_PLACE, MSG_SELECT_DISFIELD):
        if r.remaining() < 6:
            return None
        player = r.read_u8() & 1
        count = r.read_u8()
        field_mask = r.read_u32()
        actions = []
        raw_responses = []
        scan_bits = (
            list(range(0, 7))
            + list(range(8, 14))
            + list(range(16, 23))
            + list(range(24, 30))
        )
        if count <= 1:
            for bit in scan_bits:
                if (field_mask & (1 << bit)) != 0:
                    continue
                z_player = player if bit < 16 else (1 - player)
                local = bit % 16
                z_loc = LOCATION_MZONE if local < 8 else LOCATION_SZONE
                seq = local % 8
                resp_b = bytes([z_player & 1, z_loc & 0xFF, seq & 0xFF])
                actions.append(
                    {
                        "action_id": len(actions),
                        "category": "place",
                        "card_code": 0,
                        "desc_id": 0,
                        "location": z_loc,
                        "sequence": seq,
                        "raw_responsei": 0,
                    }
                )
                raw_responses.append(resp_b)
            if not actions:
                raw_responses.append(bytes([player, LOCATION_MZONE, 0]))
                actions.append({"action_id": 0, "category": "place", "card_code": 0, "desc_id": 0, "location": LOCATION_MZONE, "sequence": 0, "raw_responsei": 0})
        else:
            def _pick_zones(bit_order: List[int]) -> Tuple[bytes, int, int]:
                selected = 0
                buf = bytearray()
                picked = 0
                first_loc = LOCATION_MZONE
                first_seq = 0
                for bit in bit_order:
                    if picked >= count:
                        break
                    mask = 1 << bit
                    if (field_mask & mask) or (selected & mask):
                        continue
                    z_player = player if bit < 16 else (1 - player)
                    local = bit % 16
                    z_loc = LOCATION_MZONE if local < 8 else LOCATION_SZONE
                    seq = local % 8
                    buf.extend((z_player & 1, z_loc & 0xFF, seq & 0xFF))
                    if picked == 0:
                        first_loc, first_seq = z_loc, seq
                    selected |= mask
                    if bit == 5:
                        selected |= 1 << (16 + 6)
                    elif bit == 6:
                        selected |= 1 << (16 + 5)
                    picked += 1
                while picked < count:
                    buf.extend((player, LOCATION_MZONE, 0))
                    picked += 1
                return bytes(buf), first_loc, first_seq

            b0, loc0, seq0 = _pick_zones(scan_bits)
            actions.append({"action_id": 0, "category": "place", "card_code": 0, "desc_id": 0, "location": loc0, "sequence": seq0, "raw_responsei": 0})
            raw_responses.append(b0)
            b1, loc1, seq1 = _pick_zones(list(reversed(scan_bits)))
            if b1 != b0:
                actions.append({"action_id": 1, "category": "place", "card_code": 0, "desc_id": 0, "location": loc1, "sequence": seq1, "raw_responsei": 0})
                raw_responses.append(b1)

        return {
            "msg_id": msg_id,
            "decision_type": "SelectPlace" if msg_id == MSG_SELECT_PLACE else "SelectDisfield",
            "player": player,
            "cancelable": False,
            "legal_actions": actions,
            "raw_responses": raw_responses,
        }

    if msg_id in (MSG_SELECT_EFFECTYN, MSG_SELECT_YESNO):
        player = r.read_u8() & 1 if r.remaining() >= 1 else state.perspective_player
        code = 0
        desc = 0
        loc = 0
        seq = 0
        con = 255
        cand_self_c = 0
        cand_opp_c = 0
        cand_dg_c = 0
        if msg_id == MSG_SELECT_EFFECTYN:
            if r.remaining() >= 4:
                code = r.read_u32() & 0x7FFFFFFF
            if r.remaining() >= 4:
                info_loc = r.read_u32()
                con = info_loc & 1
                loc = (info_loc >> 8) & 0xFF
                seq = (info_loc >> 16) & 0xFF
                if con == (player & 1):
                    cand_self_c = 1
                else:
                    cand_opp_c = 1
                if loc in (LOCATION_DECK, LOCATION_GRAVE, LOCATION_EXTRA, LOCATION_REMOVED):
                    cand_dg_c = 1
            if r.remaining() >= 4:
                desc = r.read_u32()
        else:
            if r.remaining() >= 4:
                desc = r.read_u32()
        hint_msg = state.consume_select_hint(player)
        actions = [
            {
                "action_id": 0,
                "category": "yes",
                "card_code": int(code),
                "desc_id": int(desc),
                "location": int(loc),
                "sequence": int(seq),
                "raw_responsei": 1,
                "target_controller": int(con),
            },
            {
                "action_id": 1,
                "category": "no",
                "card_code": int(code),
                "desc_id": int(desc),
                "location": 0,
                "sequence": 0,
                "raw_responsei": 0,
                "target_controller": 255,
            },
        ]
        return {
            "msg_id": msg_id,
            "decision_type": "SelectEffectYN" if msg_id == MSG_SELECT_EFFECTYN else "SelectYesNo",
            "player": player,
            "cancelable": False,
            "hint_msg": hint_msg,
            "select_desc": int(desc),
            "cand_self_count": cand_self_c,
            "cand_opp_count": cand_opp_c,
            "cand_deck_gy_count": cand_dg_c,
            "legal_actions": actions,
            "raw_responses": [struct.pack("<I", 1), struct.pack("<I", 0)],
        }

    if msg_id == MSG_SELECT_OPTION:
        player = r.read_u8() & 1 if r.remaining() >= 1 else state.perspective_player
        cnt = max(1, r.read_u8() if r.remaining() >= 1 else 1)
        descs: List[int] = []
        for i in range(cnt):
            descs.append(int(r.read_u32()) if r.remaining() >= 4 else i)
        hint_msg = state.consume_select_hint(player)
        actions = [
            {"action_id": i, "category": "option", "card_code": 0, "desc_id": descs[i], "location": 0, "sequence": i, "raw_responsei": i}
            for i in range(cnt)
        ]
        return {
            "msg_id": msg_id,
            "decision_type": "SelectOption",
            "player": player,
            "cancelable": False,
            "hint_msg": hint_msg,
            "select_desc": descs[0] if descs else 0,
            "legal_actions": actions,
            "raw_responses": [struct.pack("<I", i) for i in range(cnt)],
        }

    if msg_id == MSG_SELECT_POSITION:
        player = r.read_u8() & 1 if r.remaining() >= 1 else state.perspective_player
        code = r.read_u32() if r.remaining() >= 4 else 0
        positions = r.read_u8() if r.remaining() >= 1 else POS_FACEUP_ATTACK
        actions = []
        raw_responses = []
        for pos in (POS_FACEUP_ATTACK, POS_FACEUP_DEFENSE, POS_FACEDOWN_DEFENSE, POS_FACEDOWN_ATTACK):
            if positions & pos:
                actions.append(
                    {"action_id": len(actions), "category": "position", "card_code": code, "desc_id": pos, "location": 0, "sequence": 0, "raw_responsei": pos}
                )
                raw_responses.append(struct.pack("<I", pos))
        if not actions:
            actions.append({"action_id": 0, "category": "position", "card_code": code, "desc_id": POS_FACEUP_ATTACK, "location": 0, "sequence": 0, "raw_responsei": POS_FACEUP_ATTACK})
            raw_responses.append(struct.pack("<I", POS_FACEUP_ATTACK))
        return {
            "msg_id": msg_id,
            "decision_type": "SelectPosition",
            "player": player,
            "cancelable": False,
            "legal_actions": actions,
            "raw_responses": raw_responses,
        }

    if msg_id == MSG_SELECT_CARD:
        player = r.read_u8() & 1 if r.remaining() >= 1 else state.perspective_player
        cancelable = bool(r.read_u8()) if r.remaining() >= 1 else False
        min_sel = r.read_u8() if r.remaining() >= 1 else 1
        max_sel = r.read_u8() if r.remaining() >= 1 else min_sel
        cnt = r.read_u8() if r.remaining() >= 1 else 0
        hint_msg = state.consume_select_hint(player)
        codes: List[int] = []
        cons: List[int] = []
        locs: List[int] = []
        seqs: List[int] = []
        self_c = opp_c = dg_c = 0
        for _ in range(cnt):
            if r.remaining() < 8:
                break
            c = r.read_u32()
            con = r.read_u8() & 1
            loc = r.read_u8()
            seq = r.read_u8()
            pos = r.read_u8()
            codes.append(0 if state._is_hidden(con, loc, pos) else (int(c) & 0x7FFFFFFF))
            cons.append(con)
            locs.append(loc)
            seqs.append(seq)
            if con == player:
                self_c += 1
            else:
                opp_c += 1
            if loc in (LOCATION_DECK, LOCATION_GRAVE, LOCATION_EXTRA, LOCATION_REMOVED):
                dg_c += 1
        real_cnt = len(codes)
        eff_min = min(max(1, min_sel), real_cnt) if real_cnt > 0 else 0
        actions = []
        raw_responses = []
        if real_cnt == 0:
            actions.append({"action_id": 0, "category": "cancel", "card_code": 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": -1, "target_controller": 255})
            raw_responses.append(struct.pack("<i", -1))
        elif eff_min == 1:
            for i, c in enumerate(codes):
                actions.append({"action_id": len(actions), "category": "select_card", "card_code": c, "desc_id": 0, "location": locs[i], "sequence": seqs[i], "raw_responsei": 0, "target_controller": cons[i]})
                raw_responses.append(bytes([1, i]))
        else:
            seen_resp = set()
            for combo in itertools.combinations(range(real_cnt), eff_min):
                resp = bytes([eff_min]) + bytes(combo)
                if resp in seen_resp:
                    continue
                seen_resp.add(resp)
                actions.append({"action_id": len(actions), "category": "select_cards", "card_code": codes[combo[0]], "desc_id": 0, "location": locs[combo[0]], "sequence": seqs[combo[0]], "raw_responsei": 0, "target_controller": cons[combo[0]]})
                raw_responses.append(resp)
                if len(actions) >= 8:
                    break
        if cancelable and real_cnt > 0:
            actions.append({"action_id": len(actions), "category": "cancel", "card_code": 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": -1, "target_controller": 255})
            raw_responses.append(struct.pack("<i", -1))
        return {
            "msg_id": msg_id,
            "decision_type": "SelectCard",
            "player": player,
            "cancelable": cancelable,
            "min_select": int(min_sel),
            "max_select": int(max_sel),
            "hint_msg": hint_msg,
            "cand_self_count": self_c,
            "cand_opp_count": opp_c,
            "cand_deck_gy_count": dg_c,
            "legal_actions": actions,
            "raw_responses": raw_responses,
        }

    if msg_id == MSG_SELECT_TRIBUTE:
        player = r.read_u8() & 1 if r.remaining() >= 1 else state.perspective_player
        cancelable = bool(r.read_u8()) if r.remaining() >= 1 else False
        min_sel = r.read_u8() if r.remaining() >= 1 else 1
        max_sel = r.read_u8() if r.remaining() >= 1 else min_sel
        cnt = r.read_u8() if r.remaining() >= 1 else 0
        hint_msg = state.consume_select_hint(player)
        codes = []
        cons: List[int] = []
        locs: List[int] = []
        seqs: List[int] = []
        weights: List[int] = []
        self_c = opp_c = dg_c = 0
        for _ in range(cnt):
            if r.remaining() < 8:
                break
            c = r.read_u32()
            con = r.read_u8() & 1
            loc = r.read_u8()
            seq = r.read_u8()
            rp = r.read_u8()
            codes.append(0 if (con != state.perspective_player and loc == LOCATION_HAND) else (int(c) & 0x7FFFFFFF))
            cons.append(con)
            locs.append(loc)
            seqs.append(seq)
            weights.append(max(1, rp & 0xFF))
            if con == player:
                self_c += 1
            else:
                opp_c += 1
            if loc in (LOCATION_DECK, LOCATION_GRAVE, LOCATION_EXTRA, LOCATION_REMOVED):
                dg_c += 1
        real_cnt = len(codes)

        def _greedy_pick(order: List[int]) -> List[int]:
            picked: List[int] = []
            acc = 0
            for idx in order:
                if acc >= min_sel:
                    break
                picked.append(idx)
                acc += weights[idx]
            if not picked and real_cnt > 0:
                picked.append(0)
            return picked

        actions = []
        raw_responses = []
        fwd = _greedy_pick(list(range(real_cnt)))
        fwd_resp = bytes([len(fwd)]) + bytes(fwd)
        fi = fwd[0] if fwd else -1
        actions.append({"action_id": 0, "category": "select_tribute", "card_code": codes[fi] if fi >= 0 else 0, "desc_id": 0, "location": locs[fi] if fi >= 0 else 0, "sequence": seqs[fi] if fi >= 0 else 0, "raw_responsei": 0, "target_controller": cons[fi] if fi >= 0 else 255})
        raw_responses.append(fwd_resp)
        rev = _greedy_pick(list(reversed(range(real_cnt))))
        rev_resp = bytes([len(rev)]) + bytes(rev)
        if rev_resp != fwd_resp:
            ri = rev[0] if rev else -1
            actions.append({"action_id": len(actions), "category": "select_tribute", "card_code": codes[ri] if ri >= 0 else 0, "desc_id": 0, "location": locs[ri] if ri >= 0 else 0, "sequence": seqs[ri] if ri >= 0 else 0, "raw_responsei": 0, "target_controller": cons[ri] if ri >= 0 else 255})
            raw_responses.append(rev_resp)
        if cancelable:
            actions.append({"action_id": len(actions), "category": "cancel", "card_code": 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": -1, "target_controller": 255})
            raw_responses.append(struct.pack("<i", -1))
        return {
            "msg_id": msg_id,
            "decision_type": "SelectTribute",
            "player": player,
            "cancelable": cancelable,
            "min_select": int(min_sel),
            "max_select": int(max_sel),
            "hint_msg": hint_msg,
            "cand_self_count": self_c,
            "cand_opp_count": opp_c,
            "cand_deck_gy_count": dg_c,
            "legal_actions": actions,
            "raw_responses": raw_responses,
        }

    if msg_id == MSG_SELECT_UNSELECT_CARD:
        if r.remaining() < 6:
            return None
        player = r.read_u8() & 1
        finishable = bool(r.read_u8())
        cancelable = bool(r.read_u8())
        min_sel = r.read_u8()
        max_sel = r.read_u8()
        sel_count = r.read_u8()
        hint_msg = state.consume_select_hint(player)
        sel_codes: List[int] = []
        sel_cons: List[int] = []
        sel_locs: List[int] = []
        sel_seqs: List[int] = []
        self_c = opp_c = dg_c = 0
        for _ in range(sel_count):
            if r.remaining() < 8:
                break
            c = r.read_u32()
            con = r.read_u8() & 1
            loc = r.read_u8()
            seq = r.read_u8()
            pos = r.read_u8()
            sel_codes.append(0 if state._is_hidden(con, loc, pos) else (int(c) & 0x7FFFFFFF))
            sel_cons.append(con)
            sel_locs.append(loc)
            sel_seqs.append(seq)
            if con == player:
                self_c += 1
            else:
                opp_c += 1
            if loc in (LOCATION_DECK, LOCATION_GRAVE, LOCATION_EXTRA, LOCATION_REMOVED):
                dg_c += 1
        if r.remaining() >= 1:
            unsel_count = r.read_u8()
            for _ in range(unsel_count):
                if r.remaining() < 8:
                    break
                r.skip(4)
                con = r.read_u8() & 1
                loc = r.read_u8()
                r.skip(2)
                if con == player:
                    self_c += 1
                else:
                    opp_c += 1
                if loc in (LOCATION_DECK, LOCATION_GRAVE, LOCATION_EXTRA, LOCATION_REMOVED):
                    dg_c += 1
        actions = []
        raw_responses = []
        for i, c in enumerate(sel_codes):
            actions.append({"action_id": len(actions), "category": "select_card", "card_code": c, "desc_id": 0, "location": sel_locs[i], "sequence": sel_seqs[i], "raw_responsei": 0, "target_controller": sel_cons[i]})
            raw_responses.append(bytes([1, i]))
        if finishable or cancelable or not actions:
            actions.append({"action_id": len(actions), "category": "finish", "card_code": 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": -1, "target_controller": 255})
            raw_responses.append(struct.pack("<i", -1))
        return {
            "msg_id": msg_id,
            "decision_type": "SelectUnselectCard",
            "player": player,
            "cancelable": finishable or cancelable,
            "min_select": int(min_sel),
            "max_select": int(max_sel),
            "hint_msg": hint_msg,
            "cand_self_count": self_c,
            "cand_opp_count": opp_c,
            "cand_deck_gy_count": dg_c,
            "legal_actions": actions,
            "raw_responses": raw_responses,
        }

    if msg_id == MSG_SORT_CARD:
        player = r.read_u8() & 1 if r.remaining() >= 1 else state.perspective_player
        cnt = r.read_u8() if r.remaining() >= 1 else 0
        r.skip(7 * cnt)
        actions = [{"action_id": 0, "category": "keep_order", "card_code": 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": 0}]
        raw_responses = [b"\xff"]
        if cnt > 0:
            actions.append({"action_id": 1, "category": "identity_order", "card_code": 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": 0})
            raw_responses.append(bytes(range(cnt)))
        return {
            "msg_id": msg_id,
            "decision_type": "SortCard",
            "player": player,
            "cancelable": False,
            "legal_actions": actions,
            "raw_responses": raw_responses,
        }

    if msg_id == MSG_SELECT_COUNTER:
        if r.remaining() < 6:
            return None
        player = r.read_u8() & 1
        _ctype = r.read_u16()
        need = r.read_u16()
        cnt = r.read_u8()
        avail: List[int] = []
        for _ in range(cnt):
            if r.remaining() < 9:
                break
            r.skip(7)
            avail.append(r.read_u16())
        picks = [0] * len(avail)
        rem = need
        for i, av in enumerate(avail):
            if rem <= 0:
                break
            take = min(av, rem)
            picks[i] = take
            rem -= take
        resp = struct.pack(f"<{len(picks)}H", *picks) if picks else b""
        return {
            "msg_id": msg_id,
            "decision_type": "SelectCounter",
            "player": player,
            "cancelable": False,
            "legal_actions": [{"action_id": 0, "category": "counter", "card_code": 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": 0}],
            "raw_responses": [resp],
        }

    if msg_id == MSG_SELECT_SUM:
        if r.remaining() < 9:
            return None
        select_mode = r.read_u8()
        player = r.read_u8() & 1
        acc = r.read_u32()
        min_s = r.read_u8()
        max_s = r.read_u8()
        hint_msg = state.consume_select_hint(player)
        self_c = opp_c = dg_c = 0
        must_cnt = r.read_u8()
        rem = int(acc)
        for _ in range(must_cnt):
            if r.remaining() < 11:
                break
            r.skip(4)
            con = r.read_u8() & 1
            loc = r.read_u8()
            r.skip(1)
            if con == player:
                self_c += 1
            else:
                opp_c += 1
            if loc in (LOCATION_DECK, LOCATION_GRAVE, LOCATION_EXTRA, LOCATION_REMOVED):
                dg_c += 1
            sp = r.read_u32()
            rem -= int(sp & 0xFFFF)
        sel_cnt = r.read_u8() if r.remaining() >= 1 else 0
        params: List[Tuple[int, int]] = []
        for _ in range(sel_cnt):
            if r.remaining() < 11:
                break
            r.skip(4)
            con = r.read_u8() & 1
            loc = r.read_u8()
            r.skip(1)
            if con == player:
                self_c += 1
            else:
                opp_c += 1
            if loc in (LOCATION_DECK, LOCATION_GRAVE, LOCATION_EXTRA, LOCATION_REMOVED):
                dg_c += 1
            sp = r.read_u32()
            params.append((int(sp & 0xFFFF), int((sp >> 16) & 0xFFFF)))
        chosen: List[int] = []
        if select_mode == 0:
            _select_sum_dfs(params, 0, rem, min_s, max_s, chosen)
        else:
            s_acc = 0
            for i, (p1, _p2) in enumerate(params):
                if s_acc >= rem:
                    break
                chosen.append(i)
                s_acc += max(1, p1)
        resp = bytes([must_cnt + len(chosen)]) + bytes([0] * must_cnt) + bytes(chosen)
        actions = [{"action_id": 0, "category": "select_sum", "card_code": 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": 0}]
        raw_responses = [resp]
        if params and len(chosen) != 1:
            alt = bytes([must_cnt + 1]) + bytes([0] * must_cnt) + bytes([0])
            raw_responses.append(alt)
            actions.append({"action_id": 1, "category": "select_sum", "card_code": 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": 0})
        return {
            "msg_id": msg_id,
            "decision_type": "SelectSum",
            "player": player,
            "cancelable": False,
            "min_select": int(min_s),
            "max_select": int(max_s),
            "hint_msg": hint_msg,
            "cand_self_count": self_c,
            "cand_opp_count": opp_c,
            "cand_deck_gy_count": dg_c,
            "legal_actions": actions,
            "raw_responses": raw_responses,
        }

    if msg_id == MSG_ANNOUNCE_RACE:
        if r.remaining() < 6:
            return None
        player = r.read_u8() & 1
        cnt = r.read_u8()
        avail = r.read_u32()
        vals = _pick_bit_combos(avail, cnt, 26, limit=8)
        actions = [{"action_id": i, "category": "announce_race", "card_code": 0, "desc_id": v, "location": 0, "sequence": i, "raw_responsei": v} for i, v in enumerate(vals)]
        return {
            "msg_id": msg_id,
            "decision_type": "AnnounceRace",
            "player": player,
            "cancelable": False,
            "legal_actions": actions,
            "raw_responses": [struct.pack("<I", v & 0xFFFFFFFF) for v in vals],
        }

    if msg_id == MSG_ANNOUNCE_ATTRIB:
        if r.remaining() < 6:
            return None
        player = r.read_u8() & 1
        cnt = r.read_u8()
        avail = r.read_u32()
        vals = _pick_bit_combos(avail, cnt, 7, limit=8)
        actions = [{"action_id": i, "category": "announce_attrib", "card_code": 0, "desc_id": v, "location": 0, "sequence": i, "raw_responsei": v} for i, v in enumerate(vals)]
        return {
            "msg_id": msg_id,
            "decision_type": "AnnounceAttrib",
            "player": player,
            "cancelable": False,
            "legal_actions": actions,
            "raw_responses": [struct.pack("<I", v & 0xFFFFFFFF) for v in vals],
        }

    if msg_id == MSG_ANNOUNCE_CARD:
        player = r.read_u8() & 1 if r.remaining() >= 1 else state.perspective_player
        cnt = r.read_u8() if r.remaining() >= 1 else 0
        r.skip(4 * cnt)
        actions = [
            {"action_id": i, "category": "announce_card", "card_code": code, "desc_id": 0, "location": 0, "sequence": i, "raw_responsei": code}
            for i, code in enumerate(STAPLE_ANNOUNCE_CODES)
        ]
        return {
            "msg_id": msg_id,
            "decision_type": "AnnounceCard",
            "player": player,
            "cancelable": False,
            "legal_actions": actions,
            "raw_responses": [struct.pack("<I", code) for code in STAPLE_ANNOUNCE_CODES],
        }

    if msg_id == MSG_ANNOUNCE_NUMBER:
        player = r.read_u8() & 1 if r.remaining() >= 1 else state.perspective_player
        cnt = max(1, r.read_u8() if r.remaining() >= 1 else 1)
        r.skip(4 * cnt)
        actions = [
            {"action_id": i, "category": "announce_number", "card_code": 0, "desc_id": i, "location": 0, "sequence": i, "raw_responsei": i}
            for i in range(cnt)
        ]
        return {
            "msg_id": msg_id,
            "decision_type": "AnnounceNumber",
            "player": player,
            "cancelable": False,
            "legal_actions": actions,
            "raw_responses": [struct.pack("<I", i) for i in range(cnt)],
        }

    if msg_id == MSG_ROCK_PAPER_SCISSORS:
        player = r.read_u8() & 1 if r.remaining() >= 1 else state.perspective_player
        choices = (2, 1, 3)
        actions = [
            {"action_id": i, "category": "rps", "card_code": 0, "desc_id": v, "location": 0, "sequence": i, "raw_responsei": v}
            for i, v in enumerate(choices)
        ]
        return {
            "msg_id": msg_id,
            "decision_type": "RockPaperScissors",
            "player": player,
            "cancelable": False,
            "legal_actions": actions,
            "raw_responses": [struct.pack("<I", v) for v in choices],
        }

    return None


class HarnessAdvisor:
    """Persistent client for build/headless_harness.exe --advise-stdio with auto-restart."""

    def __init__(
        self,
        harness_path: str = "build/headless_harness.exe",
        model_path: str = DEFAULT_MODEL_PATH,
        top_k: int = 3,
        cdb_path: str = "",
        extra_script_dir: str = "",
        card_ir: str = "",
        diy_packs: str = "",
        diy_root: str = "",
        agent_mode: str = "onnx_pv",
        search_budget: int = 12,
        search_max_ms: float = 60.0,
        shadow_lookahead: bool = False,
        shadow_k: int = 3,
        shadow_max_ms: float = 200.0,
        live_serve_dir: str = "data/selfplay/m11_local/tmp",
        serve_state_path: str = "data/replays/live_serve_state.json",
    ) -> None:
        self.harness_path = Path(harness_path)
        self.model_path = Path(model_path) if model_path else Path(DEFAULT_MODEL_PATH)
        self.top_k = max(1, int(top_k))
        self.cdb_path = cdb_path
        self.extra_script_dir = extra_script_dir
        self.card_ir = card_ir
        self.diy_packs = diy_packs
        self.diy_root = diy_root
        self.agent_mode = agent_mode if agent_mode in ("onnx_pv", "neural_search") else "onnx_pv"
        self.search_budget = max(0, int(search_budget))
        self.search_max_ms = max(0.0, float(search_max_ms))
        self.shadow_lookahead = bool(shadow_lookahead)
        self.shadow_k = max(1, min(16, int(shadow_k)))
        self.shadow_max_ms = min(2000.0, max(50.0, float(shadow_max_ms or 200.0)))
        self.live_serve_dir = Path(live_serve_dir) if live_serve_dir else Path("data/selfplay/m11_local/tmp")
        self.serve_state_path = Path(serve_state_path) if serve_state_path else None
        self._active_model_sig: Optional[Tuple[int, int, str]] = None
        self._serve_model_path: Optional[Path] = None
        self.model_sha8: str = ""
        self.reload_count: int = 0
        self.last_reload_at: str = ""
        self._proc: Optional[subprocess.Popen[str]] = None
        self.last_cmd: List[str] = []
        self.latencies_ms: List[float] = []
        self.restarts: int = 0

    def _compute_file_sig(self, path: Path) -> Optional[Tuple[int, int, str]]:
        try:
            st = path.stat()
            if not path.is_file() or st.st_size <= 0:
                return None
            h = hashlib.sha256()
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            return (int(st.st_mtime_ns), int(st.st_size), h.hexdigest())
        except OSError:
            return None

    def _cleanup_old_snapshots(self, keep_path: Path) -> int:
        removed = 0
        if not self.live_serve_dir.is_dir():
            return 0
        for cand in self.live_serve_dir.glob("live_serve_*.onnx"):
            try:
                if cand.resolve() == keep_path.resolve():
                    continue
                cand.unlink(missing_ok=True)
                removed += 1
            except OSError:
                continue
        return removed

    def _write_serve_state(self) -> None:
        if self.serve_state_path is None:
            return
        try:
            payload = {
                "model_path": str(self.model_path.as_posix()),
                "serve_model_path": str(self._serve_model_path.as_posix()) if self._serve_model_path else "",
                "model_sha8": self.model_sha8,
                "reload_count": self.reload_count,
                "last_reload_at": self.last_reload_at,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            _write_json_atomic(self.serve_state_path, payload)
        except Exception:
            pass

    def maybe_reload_model(self, force: bool = False, restart_if_idle: bool = False) -> Dict[str, Any]:
        """Lock-free inter-game hot reload via immutable snapshot live_serve_<sha8>.onnx.

        Never holds an open Windows file handle on champion.onnx so training os.replace()
        never collides with PermissionError.
        """
        sig = self._compute_file_sig(self.model_path)
        if sig is None:
            return {"reloaded": False, "reason": "missing_or_busy", "sha8": self.model_sha8}

        if (
            not force
            and self._active_model_sig == sig
            and self._serve_model_path is not None
            and self._serve_model_path.is_file()
        ):
            return {
                "reloaded": False,
                "reason": "unchanged",
                "sha8": self.model_sha8,
                "serve_path": str(self._serve_model_path.as_posix()),
            }

        sha8 = sig[2][:8]
        self.live_serve_dir.mkdir(parents=True, exist_ok=True)
        snap_path = self.live_serve_dir / f"live_serve_{sha8}.onnx"
        if not snap_path.is_file() or snap_path.stat().st_size != sig[1]:
            tmp_snap = self.live_serve_dir / f"live_serve_{sha8}.onnx.tmp.{os.getpid()}.{time.time_ns()}"
            try:
                shutil.copyfile(self.model_path, tmp_snap)
                os.replace(tmp_snap, snap_path)
            except OSError as exc:
                try:
                    tmp_snap.unlink(missing_ok=True)
                except OSError:
                    pass
                return {"reloaded": False, "reason": f"copy_error:{exc}", "sha8": self.model_sha8}

        was_running = self._proc is not None and self._proc.poll() is None
        prev_sha8 = self.model_sha8
        self._serve_model_path = snap_path
        self._active_model_sig = sig
        self.model_sha8 = sha8
        self.reload_count += 1
        self.last_reload_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        if was_running or restart_if_idle:
            self._restart()
        removed = self._cleanup_old_snapshots(snap_path)
        self._write_serve_state()
        return {
            "reloaded": True,
            "reason": "updated" if prev_sha8 else "initial_snapshot",
            "prev_sha8": prev_sha8,
            "sha8": sha8,
            "serve_path": str(snap_path.as_posix()),
            "cleaned_old_snapshots": removed,
            "restarted_proc": bool(was_running or restart_if_idle),
        }

    def build_cmd(self) -> List[str]:
        active_model = (
            self._serve_model_path
            if (self._serve_model_path is not None and self._serve_model_path.is_file())
            else self.model_path
        )
        cmd = [
            str(self.harness_path),
            "--advise-stdio",
            "--p0-agent", self.agent_mode,
            "--p0-onnx-model", str(active_model),
            "--top-k", str(self.top_k),
        ]
        if self.agent_mode == "neural_search":
            if self.search_budget > 0:
                cmd += ["--search-budget", str(self.search_budget)]
            if self.search_max_ms > 0.0:
                cmd += ["--search-max-ms", f"{self.search_max_ms:g}"]
        if self.shadow_lookahead:
            cmd += [
                "--shadow-lookahead",
                "--shadow-k", str(self.shadow_k),
                "--shadow-max-ms", f"{self.shadow_max_ms:g}",
            ]
        if self.cdb_path:
            cmd += ["--cdb", self.cdb_path]
        if self.extra_script_dir:
            cmd += ["--extra-script-dir", self.extra_script_dir]
        if self.card_ir:
            cmd += ["--card-ir", self.card_ir]
        if self.diy_packs:
            cmd += ["--diy-packs", self.diy_packs]
            if self.diy_root:
                cmd += ["--diy-root", self.diy_root]
        return cmd

    def _start(self) -> bool:
        if not (self.harness_path.exists() and self.model_path.exists()):
            return False
        if self._proc is not None and self._proc.poll() is None:
            return True
        cmd = self.build_cmd()
        self.last_cmd = list(cmd)
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        return True

    def _restart(self) -> bool:
        self.close(send_quit=False)
        self.restarts += 1
        return self._start()

    def _query_once(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self._start() or self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("advise-stdio process unavailable")
        line_in = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        t0 = time.perf_counter()
        self._proc.stdin.write(line_in + "\n")
        self._proc.stdin.flush()
        line_out = self._proc.stdout.readline()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if not line_out:
            raise BrokenPipeError("EOF from advise-stdio")
        data = json.loads(line_out)
        if not isinstance(data, dict):
            raise ValueError("Invalid JSON response from advise-stdio")
        self.latencies_ms.append(dt_ms)
        return data

    def advise(
        self,
        state: FoWBoardState,
        decision: Dict[str, Any],
        shadow_k_override: Optional[int] = None,
        shadow_max_ms_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        actions = decision.get("legal_actions", [])
        if not (self.harness_path.exists() and self.model_path.exists() and len(actions) > 0):
            return self._fallback_advice(decision, reason="fallback")
        # RockPaperScissors is not a neural state decision
        if decision.get("decision_type") == "RockPaperScissors":
            return self._fallback_advice(decision, reason="rps_static")

        payload = {
            "decision_type": decision.get("decision_type", "IdleCmd"),
            "player": decision.get("player", state.perspective_player),
            "cancelable": bool(decision.get("cancelable", False)),
            "min_select": int(decision.get("min_select", 0) or 0),
            "max_select": int(decision.get("max_select", 0) or 0),
            "hint_msg": int(decision.get("hint_msg", 0) or 0),
            "select_desc": int(decision.get("select_desc", 0) or 0),
            "cand_self_count": int(decision.get("cand_self_count", 0) or 0),
            "cand_opp_count": int(decision.get("cand_opp_count", 0) or 0),
            "cand_deck_gy_count": int(decision.get("cand_deck_gy_count", 0) or 0),
            "state": state.export_state_json(),
            "legal_actions": actions,
            "public_history": state.public_history,
            "top_k": self.top_k,
        }
        if shadow_k_override is not None:
            payload["shadow_k"] = max(1, min(16, int(shadow_k_override)))
        if shadow_max_ms_override is not None:
            payload["shadow_max_ms"] = min(2000.0, max(50.0, float(shadow_max_ms_override)))
        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                data = self._query_once(payload)
                if data.get("ok"):
                    return data
                return self._fallback_advice(decision, reason=str(data.get("error", "advise_error")))
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    try:
                        if not self._restart():
                            break
                    except Exception as r_exc:
                        last_exc = r_exc
                        break
        return self._fallback_advice(decision, reason=f"harness_error: {last_exc}")

    def close(self, send_quit: bool = True) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if send_quit and proc.poll() is None and proc.stdin is not None:
                proc.stdin.write('{"cmd":"quit"}\n')
                proc.stdin.flush()
        except Exception:
            pass
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except Exception:
            pass

    def _fallback_advice(self, decision: Dict[str, Any], reason: str = "fallback") -> Dict[str, Any]:
        actions = decision.get("legal_actions", [])
        n = max(1, len(actions))
        cands = []
        for act in actions[: self.top_k]:
            cands.append(
                {
                    "action_id": act.get("action_id", 0),
                    "category": act.get("category", "unknown"),
                    "card_code": act.get("card_code", 0),
                    "desc_id": act.get("desc_id", 0),
                    "location": act.get("location", 0),
                    "sequence": act.get("sequence", 0),
                    "logit": 0.0,
                    "prior": round(1.0 / n, 6),
                    "q_value": 0.5,
                    "visits": 0,
                }
            )
        rec_id = actions[0]["action_id"] if actions else 0
        return {
            "ok": True,
            "model_mode": f"fallback:{reason}",
            "root_value": 0.0,
            "root_win_prob": 0.5,
            "recommended_action_id": rec_id,
            "candidates": cands,
            "belief_summary": {"archetype_profile": {}, "top_handtraps": []},
            "telemetry": {"search_ms": 0.0, "tt_hits": 0, "folded_actions": 0},
        }


def _enrich_candidate_names(advice: Dict[str, Any], card_names: Dict[int, str]) -> None:
    cands = advice.get("candidates")
    if not isinstance(cands, list):
        return
    for c in cands:
        if not isinstance(c, dict):
            continue
        code = int(c.get("card_code", 0) or 0)
        if code == 0:
            c["card_name"] = ""
        else:
            c["card_name"] = card_names.get(code, str(code))


def _is_valid_stat(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0


def apply_battle_guard(
    board: FoWBoardState,
    decision: Dict[str, Any],
    advice: Dict[str, Any],
    card_names: Optional[Dict[int, str]] = None,
    enabled: bool = True,
) -> Dict[str, Any]:
    """Inference-side, strictly FoW-safe BattleCmd anti-suicide guard.

    Never reads opponent face-down/hand/deck stats. Only intercepts when the model
    recommends a non-direct attack that cannot destroy/crash any face-up opponent
    monster and cannot meaningfully probe a face-down monster, while to_m2/to_ep is legal.
    """
    if not enabled or not isinstance(advice, dict):
        return advice
    if decision.get("decision_type") != "BattleCmd":
        return advice

    legal = decision.get("legal_actions", [])
    if not isinstance(legal, list) or not legal:
        return advice

    exit_act: Optional[Dict[str, Any]] = None
    for cat in ("to_m2", "to_ep"):
        for act in legal:
            if isinstance(act, dict) and act.get("category") == cat:
                exit_act = act
                break
        if exit_act is not None:
            break
    if exit_act is None:
        return advice

    rec_id = int(advice.get("recommended_action_id", 0))
    rec_act: Optional[Dict[str, Any]] = None
    for act in legal:
        if isinstance(act, dict) and int(act.get("action_id", -1)) == rec_id:
            rec_act = act
            break
    if rec_act is None or rec_act.get("category") != "attack":
        return advice

    # Allow direct attacks (and defensively allow if can_direct metadata is absent)
    if "can_direct" not in rec_act or bool(rec_act["can_direct"]):
        return advice

    player = int(decision.get("player", board.perspective_player)) & 1
    opp = 1 - player
    atk_loc = int(rec_act.get("location", LOCATION_MZONE))
    atk_seq = int(rec_act.get("sequence", 0))
    attacker = board.zones.get((player, atk_loc, atk_seq))
    if not isinstance(attacker, dict) or bool(attacker.get("is_masked", False)):
        return advice
    raw_atk = attacker.get("attack")
    if not _is_valid_stat(raw_atk):
        return advice
    attacker_atk = int(raw_atk)

    # Strictly FoW-safe opponent board scan (only face-up public ATK/DEF + facedown count)
    opp_faceup_atk: List[int] = []
    opp_faceup_def: List[int] = []
    opp_facedown_count = 0
    for (con, loc, _seq), card in board.zones.items():
        if con != opp or loc != LOCATION_MZONE or not isinstance(card, dict):
            continue
        pos = int(card.get("position", 0))
        if bool(card.get("is_masked", False)) or (pos & POS_FACEDOWN) != 0:
            opp_facedown_count += 1
            continue
        if (pos & POS_FACEUP_ATTACK) != 0:
            v = card.get("attack")
            if not _is_valid_stat(v):
                return advice
            opp_faceup_atk.append(int(v))
        elif (pos & POS_FACEUP_DEFENSE) != 0:
            v = card.get("defense")
            if not _is_valid_stat(v):
                return advice
            opp_faceup_def.append(int(v))
        else:
            return advice

    if not opp_faceup_atk and not opp_faceup_def:
        return advice

    # Allow conditions (never falsely veto)
    if any(attacker_atk >= oa for oa in opp_faceup_atk):
        return advice
    if any(attacker_atk > od for od in opp_faceup_def):
        return advice
    if opp_facedown_count > 0 and attacker_atk > 0:
        return advice

    atk_code = int(rec_act.get("card_code", attacker.get("code", 0)) or 0)
    atk_name = ""
    if card_names and atk_code:
        atk_name = card_names.get(atk_code, "")
    atk_label = f"{atk_name}({atk_code})" if atk_name else (str(atk_code) if atk_code else f"slot{atk_seq}")
    thresholds: List[str] = []
    min_opp_atk: Optional[int] = min(opp_faceup_atk) if opp_faceup_atk else None
    min_opp_def: Optional[int] = min(opp_faceup_def) if opp_faceup_def else None
    if min_opp_atk is not None:
        thresholds.append(f"opp_min_atk={min_opp_atk}")
    if min_opp_def is not None:
        thresholds.append(f"opp_min_def={min_opp_def}")
    if opp_facedown_count > 0:
        thresholds.append(f"opp_facedown={opp_facedown_count}")
    exit_cat = str(exit_act.get("category", "to_m2"))
    reason = (
        f"veto attack {atk_label} ATK={attacker_atk} vs [{', '.join(thresholds)}] "
        f"-> {exit_cat}"
    )

    patched = dict(advice)
    patched["recommended_action_id"] = int(exit_act["action_id"])
    patched["battle_guard_veto"] = reason
    patched["battle_guard_meta"] = {
        "original_action_id": rec_id,
        "original_card_code": atk_code,
        "original_card_name": atk_name,
        "attacker_atk": attacker_atk,
        "min_opp_atk": min_opp_atk,
        "min_opp_def": min_opp_def,
        "opp_faceup_count": len(opp_faceup_atk) + len(opp_faceup_def),
        "opp_facedown_count": opp_facedown_count,
        "redirected_action_id": int(exit_act["action_id"]),
        "redirected_category": exit_cat,
    }
    return patched


def _write_json_atomic(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _extract_my_remaining_extra(board: FoWBoardState) -> List[int]:
    """Strictly FoW-safe: return only our own face-down Extra Deck card codes."""
    me = board.perspective_player & 1
    saw_zone = False
    extra_codes: List[int] = []
    for c in board.zones.values():
        if not isinstance(c, dict):
            continue
        if (int(c.get("controller", -1)) & 1) != me:
            continue
        if int(c.get("location", 0)) != LOCATION_EXTRA:
            continue
        saw_zone = True
        if int(c.get("position", 0)) & POS_FACEDOWN:
            cid = int(c.get("code", 0) or 0) & 0x7FFFFFFF
            if cid > 0:
                extra_codes.append(cid)
    if not saw_zone:
        for raw in board.my_extra_init_codes:
            cid = int(raw) & 0x7FFFFFFF
            if cid > 0:
                extra_codes.append(cid)
    return extra_codes


def _build_decision_snapshot(
    decision_id: str,
    awaiting_commit: bool,
    board: FoWBoardState,
    decision: Optional[Dict[str, Any]],
    card_names: Dict[int, str],
    *,
    last_commit_ack: Optional[Dict[str, Any]] = None,
    ended_reason: str = "",
) -> Dict[str, Any]:
    me = board.perspective_player & 1
    used_hopt_dedup: List[int] = []
    seen_hopt: set[int] = set()
    for raw in board.used_hopt_codes[me]:
        cid = int(raw) & 0x7FFFFFFF
        if cid > 0 and cid not in seen_hopt:
            seen_hopt.add(cid)
            used_hopt_dedup.append(cid)

    legal_out: List[Dict[str, Any]] = []
    if awaiting_commit and isinstance(decision, dict):
        for idx, act in enumerate(decision.get("legal_actions") or []):
            if not isinstance(act, dict):
                continue
            cc = int(act.get("card_code", 0) or 0) & 0x7FFFFFFF
            cname = str(act.get("card_name") or (card_names.get(cc, "") if cc > 0 else ""))
            entry: Dict[str, Any] = {
                "action_index": idx,
                "action_id": int(act.get("action_id", idx)),
                "category": str(act.get("category", "")),
                "card_code": cc,
                "card_name": cname,
                "desc_id": int(act.get("desc_id", act.get("desc", 0)) or 0),
            }
            for opt_key in ("location", "sequence", "controller", "position"):
                if opt_key in act:
                    entry[opt_key] = act[opt_key]
            if isinstance(act.get("outcome_diff"), dict):
                entry["outcome_diff"] = act["outcome_diff"]
            if isinstance(act.get("combo_rollout"), dict):
                entry["combo_rollout"] = act["combo_rollout"]
            legal_out.append(entry)

    snap: Dict[str, Any] = {
        "ts": round(time.time(), 3),
        "decision_id": decision_id,
        "awaiting_commit": bool(awaiting_commit),
        "turn": int(board.turn_count),
        "phase": int(board.phase),
        "decision_type": str(decision.get("decision_type", "")) if isinstance(decision, dict) else "",
        "cancelable": bool(decision.get("cancelable", False)) if isinstance(decision, dict) else False,
        "hint_msg": int(decision.get("hint_msg", 0) or 0) if isinstance(decision, dict) else 0,
        "state_json": board.export_state_json(),
        "opp_known_hand_counts": {
            str(int(k) & 0x7FFFFFFF): int(v)
            for k, v in sorted(board.opp_known_hand_counts.items())
            if (int(k) & 0x7FFFFFFF) > 0 and int(v) > 0
        },
        "recent_public_events": list(board.recent_public_events[-32:]),
        "my_remaining_deck": list(board.my_deck_multiset),
        "my_remaining_extra": _extract_my_remaining_extra(board),
        "my_used_hopt": used_hopt_dedup,
        "legal_actions": legal_out,
    }
    if last_commit_ack is not None:
        snap["last_commit_ack"] = last_commit_ack
    if ended_reason:
        snap["ended_reason"] = ended_reason
    return snap


def _extract_error_code(payload: bytes) -> int:
    if len(payload) >= 8:
        return int(struct.unpack_from("<I", payload, 4)[0])
    if len(payload) >= 5:
        return int(struct.unpack_from("<I", payload, 1)[0])
    if len(payload) >= 3:
        return int(struct.unpack_from("<H", payload, 1)[0])
    return 0


def _extract_vererror_version(payload: bytes) -> int:
    return _extract_error_code(payload)


def _format_deck_error(code: int, card_names: Dict[int, str]) -> str:
    err_type = (code >> 28) & 0x0F
    card_code = code & 0x0FFFFFFF
    type_names = {
        DECKERROR_LFLIST: "LFLIST_VIOLATION",
        DECKERROR_OCGONLY: "OCG_ONLY",
        DECKERROR_TCGONLY: "TCG_ONLY",
        DECKERROR_UNKNOWNCARD: "UNKNOWN_CARD",
        DECKERROR_CARDCOUNT: "CARD_COUNT",
        DECKERROR_MAINCOUNT: "MAIN_COUNT",
        DECKERROR_EXTRACOUNT: "EXTRA_COUNT",
        DECKERROR_SIDECOUNT: "SIDE_COUNT",
        DECKERROR_INVALIDEXTRA: "INVALID_EXTRA",
    }
    label = type_names.get(err_type, f"TYPE_{err_type}")
    if card_code:
        cname = card_names.get(card_code, "")
        card_desc = f"{cname}({card_code})" if cname else str(card_code)
        return f"DECKERROR:{label}:{card_desc}"
    return f"DECKERROR:{label}"


def _decode_utf16_z(buf: bytes) -> str:
    raw = buf.decode("utf-16-le", errors="ignore")
    nul = raw.find("\x00")
    return raw[:nul] if nul >= 0 else raw


def _build_chat_payload(text: str) -> bytes:
    """Encode chat text as null-terminated UTF-16LE (max 255 UTF-16 code units)."""
    clean = (text or "").replace("\r", " ").replace("\n", " ").strip()
    if len(clean) > 250:
        clean = clean[:247] + "..."
    return clean.encode("utf-16-le", errors="ignore") + b"\x00\x00"


def _send_chat_safe(sock: socket.socket, text: str) -> None:
    try:
        send_frame(sock, CTOS_CHAT, _build_chat_payload(text))
    except OSError:
        pass


def _import_deepseek_harness() -> Any:
    _scripts_dir = str(Path(__file__).resolve().parent)
    if _scripts_dir not in sys.path:
        sys.path.insert(0, _scripts_dir)
    import deepseek_harness  # noqa: E402
    return deepseek_harness


def run_bridge_client(
    host: str,
    port: int,
    name: str,
    room_pass: str,
    deck_path: str,
    mode: str,
    harness_path: str,
    model_path: str,
    advice_out: str = "",
    status_file: str = "",
    top_k: int = 3,
    timeout_s: float = 30.0,
    version: int = DEFAULT_CLIENT_VERSION,
    cdb_path: str = DEFAULT_CDB_PATH,
    observer: bool = False,
    auto_start: bool = True,
    trace_file: str = "",
    hand_choice: str = "random",
    turn_order: str = "auto",
    record_dir: str = "",
    control_stdin: bool = False,
    control_queue: Optional["queue.Queue[Dict[str, Any]]"] = None,
    extra_script_dir: str = "",
    card_ir: str = "",
    diy_packs: str = "",
    diy_root: str = "data/diy",
    battle_guard: bool = True,
    persona: str = "instant",
    agent_mode: Optional[str] = None,
    search_budget: Optional[int] = None,
    search_max_ms: Optional[float] = None,
    no_human_delay: bool = False,
    shadow_lookahead: Optional[bool] = None,
    shadow_max_ms: Optional[float] = None,
    backend: str = "nn",
    llm_model: str = "deepseek-flash",
    llm_base_url: str = "https://api.deepseek.com/v1",
    llm_timeout: float = 25.0,
    deck_pool_dir: str = "",
    auto_redeck_after_duel: bool = False,
    llm_fast_filter: bool = True,
    deck_memory_path: str = "data/dsh_deck_memory.json",
    think_level: str = "smart",
    stateless_llm: bool = False,
    post_duel_reflect: bool = False,
    llm_shadow_lookahead: bool = True,
    llm_route: str = "llm",
    llm_lookahead_ms: float = 600.0,
    llm_depth: str = "normal",
    decision_snapshot_file: str = "",
) -> Dict[str, Any]:
    if mode not in ("auto", "copilot", "mcp_gated"):
        raise ValueError(f"Unsupported mode: {mode}")

    # Auto-detect expansion cache when caller uses defaults
    eff_cdb = cdb_path
    eff_ir = card_ir
    eff_extra_scripts = extra_script_dir
    if eff_cdb == DEFAULT_CDB_PATH and not eff_ir and not eff_extra_scripts:
        det_cdb, det_ir, det_scr = resolve_expansion_defaults()
        eff_cdb = det_cdb
        eff_ir = det_ir
        eff_extra_scripts = det_scr

    persona_cfg = resolve_persona_config(
        persona=persona,
        agent_mode=agent_mode,
        search_budget=search_budget,
        search_max_ms=search_max_ms,
        no_human_delay=no_human_delay,
        shadow_lookahead=shadow_lookahead,
        shadow_max_ms=shadow_max_ms,
    )

    active_mode = mode
    # Auto-detect expansion cache when caller uses defaults
    eff_backend_pre = (backend or "nn").strip().lower()
    eff_llm_lookahead_ms = min(2000.0, max(50.0, float(llm_lookahead_ms or 600.0)))
    enable_shadow_advisor = bool(persona_cfg.get("shadow_lookahead", False)) or (
        (eff_backend_pre == "llm" or mode == "mcp_gated") and bool(llm_shadow_lookahead)
    )
    adv_search_max_ms = float(persona_cfg["search_max_ms"])
    adv_shadow_max_ms = float(persona_cfg.get("shadow_max_ms", 200.0) or 200.0)
    if (eff_backend_pre == "llm" or mode == "mcp_gated") and bool(llm_shadow_lookahead):
        adv_search_max_ms = max(adv_search_max_ms, eff_llm_lookahead_ms)
        adv_shadow_max_ms = max(adv_shadow_max_ms, eff_llm_lookahead_ms)
    advisor = HarnessAdvisor(
        harness_path=harness_path,
        model_path=model_path,
        top_k=top_k,
        cdb_path=eff_cdb if eff_cdb != DEFAULT_CDB_PATH else "",
        extra_script_dir=eff_extra_scripts,
        card_ir=eff_ir,
        diy_packs=diy_packs,
        diy_root=diy_root,
        agent_mode=str(persona_cfg["agent_mode"]),
        search_budget=int(persona_cfg["search_budget"]),
        search_max_ms=adv_search_max_ms,
        shadow_lookahead=enable_shadow_advisor,
        shadow_k=3,
        shadow_max_ms=adv_shadow_max_ms,
    )
    init_reload = advisor.maybe_reload_model()
    diy_overlay_cdbs: List[str] = []
    if diy_packs.strip():
        try:
            _scripts_dir = str(Path(__file__).resolve().parent)
            if _scripts_dir not in sys.path:
                sys.path.insert(0, _scripts_dir)
            import diy_sandbox  # noqa: E402
            _ov = diy_sandbox.resolve_verified_diy_overlay(diy_packs, Path(diy_root or "data/diy"))
            diy_overlay_cdbs = list(_ov.get("overlay_cdbs") or [])
        except Exception as exc:
            print(f"[diy] warning: failed to resolve DIY overlay for card names: {exc}", file=sys.stderr)
    card_names = load_card_names(eff_cdb, diy_overlay_cdbs)

    # Optional DeepSeek Harness (DSH) backend & deck pool setup
    eff_backend = (backend or "nn").strip().lower()
    if eff_backend not in ("nn", "llm"):
        raise ValueError(f"Unsupported backend: {backend}")
    current_think_level = (think_level or "smart").strip().lower()
    if current_think_level not in ("off", "low", "smart", "high", "max"):
        current_think_level = "smart"
    current_llm_route = (llm_route or "llm").strip().lower()
    if current_llm_route not in ("llm", "hybrid"):
        current_llm_route = "llm"
    current_llm_depth = (llm_depth or "normal").strip().lower()
    if current_llm_depth not in ("normal", "deep"):
        current_llm_depth = "normal"
    deck_spec = (deck_path or "").strip()
    dsh_mod: Any = None
    dsh_store: Any = None
    dsh_client: Any = None
    dsh_deck_pool: Any = None
    dsh_memory: Any = None
    dsh_session: Any = None
    dsh_deck_memo_store: Any = None
    dsh_deck_memo_id: str = ""
    dsh_deck_memo_text: str = ""
    dsh_key_configured = False
    dsh_key_source = "none"
    dsh_pick_reason = ""
    need_dsh_pool = bool(
        eff_backend == "llm"
        or auto_redeck_after_duel
        or deck_spec.lower() in ("random", "llm")
    )
    if need_dsh_pool:
        dsh_mod = _import_deepseek_harness()
        dsh_store = dsh_mod.CardTextStore(cdb_path=eff_cdb)
        dsh_cfg = dsh_mod.load_deepseek_config(
            model=llm_model or None,
            base_url=llm_base_url or None,
            timeout_s=llm_timeout,
        )
        dsh_key_configured = bool(dsh_cfg["key_configured"])
        dsh_key_source = str(dsh_cfg["key_source"])
        dsh_client = dsh_mod.DeepSeekClient(
            api_key=str(dsh_cfg["api_key"]),
            base_url=str(dsh_cfg["base_url"]),
            model=str(dsh_cfg["model"]),
            timeout_s=float(dsh_cfg["timeout_s"]),
            max_retries=1,
        )
        pool_arg = [deck_pool_dir] if (deck_pool_dir or "").strip() else None
        dsh_deck_pool = dsh_mod.DeckPoolManager(dsh_store, pool_dirs=pool_arg)
        dsh_memory = dsh_mod.DuelActionMemory()
        if eff_backend == "llm" and not stateless_llm:
            dsh_session = dsh_mod.StatefulDuelSession()
        dsh_deck_memo_store = dsh_mod.DeckMemoryStore(memory_path=deck_memory_path or None)
        if deck_spec.lower() in ("random", "llm"):
            picked_entry, dsh_pick_reason = dsh_deck_pool.pick(deck_spec, client=dsh_client, avoid_last=False)
            if picked_entry is not None:
                deck_path = str(picked_entry["path"])
                print(
                    f"[deepseek_harness] selected deck ({deck_spec}): {picked_entry['name']} — {dsh_pick_reason}",
                    flush=True,
                )
            else:
                deck_path = ""
                print(
                    f"[deepseek_harness] WARN: no valid deck found for '{deck_spec}': {dsh_pick_reason}",
                    file=sys.stderr,
                    flush=True,
                )

    board = FoWBoardState(0)
    main_codes, extra_codes, side = parse_ydk_split(deck_path)
    main_extra = main_codes + extra_codes
    board.set_deck_codes(main_codes, extra_codes)
    board.set_card_names(card_names)
    if dsh_deck_memo_store is not None and dsh_store is not None:
        dsh_deck_memo_id, dsh_deck_memo_text = dsh_deck_memo_store.match_deck(
            Path(deck_path).stem if deck_path else "",
            main_codes=main_codes,
            extra_codes=extra_codes,
            card_store=dsh_store,
        )
        print(f"[deepseek_harness] active deck memo: {dsh_deck_memo_id}", flush=True)
    if dsh_session is not None and dsh_store is not None:
        dsh_session.reset(
            deck_name=Path(deck_path).stem if deck_path else "",
            main_codes=main_codes,
            extra_codes=extra_codes,
            deck_memo_text=dsh_deck_memo_text,
            card_store=dsh_store,
        )

    rec_dir_path: Optional[Path] = None
    rec_prefix = ""
    replay_yrp_path: Optional[Path] = None
    summary_json_path: Optional[Path] = None
    effective_advice_out = advice_out
    if record_dir:
        rec_dir_path = Path(record_dir)
        rec_dir_path.mkdir(parents=True, exist_ok=True)
        deck_stem = _sanitize_filename_stem(Path(deck_path).stem if deck_path else active_mode, fallback="copilot")
        base_prefix = f"{time.strftime('%Y%m%d_%H%M%S')}_{deck_stem}"
        rec_prefix = base_prefix
        seq_idx = 2
        while (
            (rec_dir_path / f"{rec_prefix}.yrp").exists()
            or (rec_dir_path / f"{rec_prefix}.advice.jsonl").exists()
            or (rec_dir_path / f"{rec_prefix}.summary.json").exists()
        ):
            rec_prefix = f"{base_prefix}_{seq_idx}"
            seq_idx += 1
        replay_yrp_path = rec_dir_path / f"{rec_prefix}.yrp"
        summary_json_path = rec_dir_path / f"{rec_prefix}.summary.json"
        if not effective_advice_out:
            effective_advice_out = str(rec_dir_path / f"{rec_prefix}.advice.jsonl")

    advice_fp = None
    if effective_advice_out:
        ap = Path(effective_advice_out)
        ap.parent.mkdir(parents=True, exist_ok=True)
        advice_fp = ap.open("a", encoding="utf-8")
    trace_fp = None
    if trace_file:
        tp = Path(trace_file)
        tp.parent.mkdir(parents=True, exist_ok=True)
        trace_fp = tp.open("a", encoding="utf-8")

    cmd_queue: Optional["queue.Queue[Dict[str, Any]]"] = control_queue
    if control_stdin and cmd_queue is None:
        cmd_queue = queue.Queue()
        _start_stdin_control_reader(cmd_queue)

    def _trace(direction: str, proto: int, payload: bytes, extra: str = "") -> None:
        if trace_fp is None:
            return
        msg_id = payload[0] if (proto == STOC_GAME_MSG and payload) else -1
        rec = {
            "ts": round(time.time(), 3),
            "dir": direction,
            "proto": hex(proto),
            "msg_id": msg_id,
            "len": len(payload),
            "hex": payload[:64].hex(),
        }
        if extra:
            rec["extra"] = extra
        trace_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        trace_fp.flush()

    current_version = int(version) & 0xFFFF
    version_retried = False
    last_decision_responses: List[bytes] = []
    retry_cursor = 0
    seat_ready: Dict[int, bool] = {}
    lobby_players: Dict[int, str] = {}
    duel_started = False
    ready_sent = False
    start_sent = False
    room_mode = 0
    user_quit = False
    control_events: List[str] = []
    snapshot_path = Path(decision_snapshot_file) if decision_snapshot_file else None
    decision_seq = 0
    current_decision_id = ""
    awaiting_commit = False
    pending_decision: Optional[Dict[str, Any]] = None

    status: Dict[str, Any] = {
        "mode": active_mode,
        "host": host,
        "port": port,
        "name": name,
        "deck": deck_path,
        "model": model_path,
        "connected": False,
        "duel_started": False,
        "ready_sent": False,
        "negotiated_version": hex(current_version),
        "version_retried": False,
        "is_host": False,
        "is_observer": bool(observer and active_mode == "copilot"),
        "seat": None,
        "watchers": 0,
        "lobby_players": {},
        "seat_ready": {},
        "auto_start_sent": False,
        "last_error": "",
        "responses_sent": 0,
        "retries_seen": 0,
        "retries_recovered": 0,
        "empty_chains_shortcircuited": 0,
        "battle_guard": bool(battle_guard),
        "battle_guard_vetoes": 0,
        "persona": persona_cfg["key"],
        "persona_label": persona_cfg["label"],
        "agent_mode": persona_cfg["agent_mode"],
        "search_budget": int(persona_cfg["search_budget"]),
        "search_max_ms": float(persona_cfg["search_max_ms"]),
        "shadow_lookahead": bool(persona_cfg.get("shadow_lookahead", False)),
        "shadow_max_ms": float(persona_cfg.get("shadow_max_ms", 0.0)),
        "shadow_used_count": 0,
        "shadow_fallback_count": 0,
        "last_shadow": {},
        "llm_route": current_llm_route,
        "llm_depth": current_llm_depth,
        "llm_lookahead_ms": eff_llm_lookahead_ms,
        "hybrid_fast_moves": 0,
        "no_human_delay": bool(no_human_delay),
        "persona_sampled_count": 0,
        "last_think_delay_s": 0.0,
        "update_data_msgs": 0,
        "update_card_msgs": 0,
        "hand_choice": hand_choice,
        "turn_order": turn_order,
        "chosen_hand": None,
        "chosen_turn_order": None,
        "advice_count": 0,
        "avg_advise_ms": 0.0,
        "max_advise_ms": 0.0,
        "winner": None,
        "turns": 0,
        "lp": list(board.lp),
        "perspective_player": board.perspective_player,
        "replay_yrp": "",
        "advice_jsonl": effective_advice_out if effective_advice_out else "",
        "summary_json": "",
        "model_sha8": init_reload.get("sha8", ""),
        "model_reload_count": advisor.reload_count,
        "model_last_reload_at": advisor.last_reload_at,
        "model_serve_path": str(advisor._serve_model_path.as_posix()) if advisor._serve_model_path else "",
        "control_events": control_events,
        "last_advice": None,
        "backend": eff_backend,
        "llm_model": dsh_client.model if dsh_client is not None else llm_model,
        "llm_key_configured": dsh_key_configured,
        "llm_key_source": dsh_key_source,
        "llm_calls": 0,
        "llm_fallbacks": 0,
        "last_llm_reason": "",
        "deck_spec": deck_spec,
        "deck_pick_reason": dsh_pick_reason,
        "auto_redeck_after_duel": bool(auto_redeck_after_duel),
        "duels_completed": 0,
        "deck_pool_count": len(dsh_deck_pool.decks) if dsh_deck_pool is not None else 0,
        "llm_fast_filter": bool(llm_fast_filter),
        "deck_memo_id": dsh_deck_memo_id,
        "think_level": current_think_level,
        "llm_stateful": bool(dsh_session is not None),
        "post_duel_reflect": bool(post_duel_reflect),
        "current_decision_id": current_decision_id,
        "awaiting_commit": awaiting_commit,
        "last_commit_ack": None,
        "decision_snapshot_file": str(snapshot_path) if snapshot_path else "",
    }
    status_path = Path(status_file) if status_file else None

    def _note_event(msg: str) -> None:
        control_events.append(f"{time.strftime('%H:%M:%S')} {msg}")
        if len(control_events) > 20:
            del control_events[:-20]

    def _emit_status() -> None:
        status["mode"] = active_mode
        status["deck"] = deck_path
        status["duel_started"] = duel_started
        status["ready_sent"] = ready_sent
        status["lp"] = list(board.lp)
        status["perspective_player"] = board.perspective_player
        status["turns"] = board.turn_count
        status["current_decision_id"] = current_decision_id
        status["awaiting_commit"] = awaiting_commit
        status["think_level"] = current_think_level
        status["llm_route"] = current_llm_route
        status["llm_depth"] = current_llm_depth
        status["lobby_players"] = {str(k): v for k, v in sorted(lobby_players.items())}
        status["seat_ready"] = {str(k): bool(v) for k, v in sorted(seat_ready.items())}
        if advisor.latencies_ms:
            status["avg_advise_ms"] = round(sum(advisor.latencies_ms) / len(advisor.latencies_ms), 3)
            status["max_advise_ms"] = round(max(advisor.latencies_ms), 3)
        status["advisor_restarts"] = advisor.restarts
        if status_path:
            _write_json_atomic(status_path, status)

    def _is_active_player() -> bool:
        return active_mode in ("auto", "mcp_gated") and not status["is_observer"]

    def _write_snapshot(
        dec_obj: Optional[Dict[str, Any]],
        *,
        waiting: bool,
        ended_reason: str = "",
    ) -> None:
        if snapshot_path is None:
            return
        snap = _build_decision_snapshot(
            decision_id=current_decision_id,
            awaiting_commit=waiting,
            board=board,
            decision=dec_obj,
            card_names=card_names,
            last_commit_ack=status.get("last_commit_ack"),
            ended_reason=ended_reason,
        )
        _write_json_atomic(snapshot_path, snap)

    def _clear_pending_snapshot(reason: str) -> None:
        nonlocal awaiting_commit, pending_decision
        had_pending = awaiting_commit or (pending_decision is not None)
        last_dec = pending_decision.get("decision") if isinstance(pending_decision, dict) else None
        awaiting_commit = False
        pending_decision = None
        if snapshot_path is not None and (had_pending or current_decision_id):
            _write_snapshot(last_dec, waiting=False, ended_reason=reason)

    def _merge_shadow_to_legal(dec_obj: Dict[str, Any], adv_obj: Optional[Dict[str, Any]]) -> None:
        if not isinstance(adv_obj, dict):
            return
        diff_map: Dict[int, Dict[str, Any]] = {}
        combo_map: Dict[int, Dict[str, Any]] = {}
        for _sc in (adv_obj.get("candidates") or []):
            if not isinstance(_sc, dict):
                continue
            _sc_aid = int(_sc.get("action_id", -999))
            if isinstance(_sc.get("outcome_diff"), dict):
                diff_map[_sc_aid] = _sc["outcome_diff"]
            if isinstance(_sc.get("combo_rollout"), dict):
                combo_map[_sc_aid] = _sc["combo_rollout"]
        if diff_map or combo_map:
            for _act in (dec_obj.get("legal_actions") or []):
                if not isinstance(_act, dict):
                    continue
                _aid = int(_act.get("action_id", -999))
                if _aid in diff_map:
                    _act["outcome_diff"] = diff_map[_aid]
                if _aid in combo_map:
                    _act["combo_rollout"] = combo_map[_aid]

    def _handle_control_cmd(cmd_obj: Dict[str, Any], sock: socket.socket) -> str:
        nonlocal active_mode, deck_path, main_codes, extra_codes, side, main_extra
        nonlocal ready_sent, start_sent, user_quit
        nonlocal awaiting_commit, pending_decision, last_decision_responses, retry_cursor
        nonlocal current_think_level, current_llm_route, current_llm_depth
        cmd = str(cmd_obj.get("cmd", "")).strip().lower()
        if cmd == "quit":
            user_quit = True
            _clear_pending_snapshot("quit")
            _note_event("quit requested")
            _emit_status()
            return "quit"
        if cmd in ("set_depth", "depth"):
            req_depth = str(cmd_obj.get("value", "") or "").strip().lower()
            if req_depth in ("normal", "deep"):
                current_llm_depth = req_depth
                status["llm_depth"] = current_llm_depth
                _note_event(f"control set_depth -> {current_llm_depth}")
                print(f"[deepseek_harness] control depth -> {current_llm_depth}", flush=True)
            else:
                _note_event(f"ignored invalid set_depth: {req_depth}")
            _emit_status()
            return "ok"
        if cmd in ("set_think", "think"):
            req_lvl = str(cmd_obj.get("value", "") or "").strip().lower()
            if req_lvl in ("off", "low", "smart", "high", "max"):
                current_think_level = req_lvl
                status["think_level"] = current_think_level
                _note_event(f"control set_think -> {current_think_level}")
                print(f"[deepseek_harness] control think -> {current_think_level}", flush=True)
            else:
                _note_event(f"ignored invalid set_think: {req_lvl}")
            _emit_status()
            return "ok"
        if cmd in ("set_route", "route"):
            req_route = str(cmd_obj.get("value", "") or "").strip().lower()
            if req_route in ("llm", "hybrid"):
                current_llm_route = req_route
                status["llm_route"] = current_llm_route
                _note_event(f"control set_route -> {current_llm_route}")
                print(f"[deepseek_harness] control route -> {current_llm_route}", flush=True)
            else:
                _note_event(f"ignored invalid set_route: {req_route}")
            _emit_status()
            return "ok"
        if cmd == "commit_action":
            req_did = str(cmd_obj.get("decision_id", "") or "").strip()
            req_cmd_id = str(cmd_obj.get("cmd_id", "") or "").strip()
            raw_idx = cmd_obj.get("action_index", None)
            raw_aid = cmd_obj.get("action_id", None)
            reason = str(cmd_obj.get("reason", "") or "").strip()
            def _make_ack(payload: Dict[str, Any]) -> Dict[str, Any]:
                if req_cmd_id:
                    payload["cmd_id"] = req_cmd_id
                return payload
            if active_mode != "mcp_gated" or status["is_observer"]:
                status["last_commit_ack"] = _make_ack({
                    "ok": False,
                    "error": "rejected_mode",
                    "mode": active_mode,
                    "is_observer": bool(status["is_observer"]),
                    "decision_id": req_did,
                    "ts": round(time.time(), 3),
                })
                _note_event(f"commit_action rejected: rejected_mode ({active_mode})")
                _emit_status()
                return "ok"
            if not awaiting_commit or not current_decision_id or req_did != current_decision_id or not isinstance(pending_decision, dict):
                status["last_commit_ack"] = _make_ack({
                    "ok": False,
                    "error": "stale_decision_id",
                    "decision_id": req_did,
                    "current_decision_id": current_decision_id,
                    "awaiting_commit": awaiting_commit,
                    "ts": round(time.time(), 3),
                })
                _note_event(f"commit_action rejected: stale_decision_id ({req_did} != {current_decision_id})")
                _emit_status()
                return "ok"
            pend_legal: List[Dict[str, Any]] = pending_decision.get("legal_actions") or []
            pend_resps: List[bytes] = pending_decision.get("raw_responses") or []
            resolved_idx = -1
            if raw_idx is not None:
                try:
                    cand_idx = int(raw_idx)
                except (TypeError, ValueError):
                    cand_idx = -1
                if 0 <= cand_idx < len(pend_legal):
                    resolved_idx = cand_idx
            if raw_aid is not None:
                try:
                    cand_aid = int(raw_aid)
                except (TypeError, ValueError):
                    cand_aid = None
                if cand_aid is None:
                    resolved_idx = -1
                else:
                    match_idx = -1
                    for i, act in enumerate(pend_legal):
                        if int(act.get("action_id", -999999)) == cand_aid:
                            match_idx = i
                            break
                    if resolved_idx >= 0:
                        if match_idx != resolved_idx:
                            resolved_idx = -1
                    else:
                        resolved_idx = match_idx
            if resolved_idx < 0 or resolved_idx >= len(pend_legal):
                status["last_commit_ack"] = _make_ack({
                    "ok": False,
                    "error": "invalid_index",
                    "decision_id": req_did,
                    "action_index": raw_idx,
                    "action_id": raw_aid,
                    "num_actions": len(pend_legal),
                    "ts": round(time.time(), 3),
                })
                _note_event(f"commit_action rejected: invalid_index ({raw_idx}/{raw_aid})")
                _emit_status()
                return "ok"
            resolved_aid = int(pend_legal[resolved_idx].get("action_id", resolved_idx))
            if pend_resps and resolved_idx < len(pend_resps):
                chosen_resp = pend_resps[resolved_idx]
                ordered: List[bytes] = []
                seen_b = set()
                for idx_i in [resolved_idx] + [j for j in range(len(pend_resps)) if j != resolved_idx]:
                    rb = pend_resps[idx_i]
                    if rb not in seen_b:
                        seen_b.add(rb)
                        ordered.append(rb)
            else:
                chosen_resp = struct.pack("<I", 0)
                ordered = [chosen_resp]
            last_decision_responses = ordered
            retry_cursor = 0
            send_frame(sock, CTOS_RESPONSE, chosen_resp)
            _trace("SEND", CTOS_RESPONSE, chosen_resp, extra=f"commit_action:{req_did}:idx={resolved_idx}")
            status["responses_sent"] += 1
            ack = _make_ack({
                "ok": True,
                "decision_id": req_did,
                "action_index": resolved_idx,
                "action_id": resolved_aid,
                "reason": reason,
                "ts": round(time.time(), 3),
            })
            status["last_commit_ack"] = ack
            last_dec_obj = pending_decision.get("decision")
            awaiting_commit = False
            pending_decision = None
            _write_snapshot(last_dec_obj, waiting=False, ended_reason="committed")
            _note_event(f"commit_action ok: {req_did} idx={resolved_idx} id={resolved_aid}")
            _emit_status()
            return "ok"
        if cmd == "start_duel":
            if duel_started:
                _note_event("ignored start_duel: duel already started")
            elif not status["is_host"]:
                _note_event("ignored start_duel: not host")
            else:
                send_frame(sock, CTOS_HS_START)
                _trace("SEND", CTOS_HS_START, b"", extra="control:start_duel")
                start_sent = True
                status["auto_start_sent"] = True
                _note_event("sent CTOS_HS_START")
            _emit_status()
            return "ok"
        if cmd == "swap_deck":
            if duel_started:
                _note_event("ignored swap_deck: duel already started")
                _emit_status()
                return "ok"
            new_deck = str(cmd_obj.get("deck", "")).strip()
            p = Path(new_deck) if new_deck else None
            if p is None or not p.is_file():
                msg = f"swap_deck failed: file not found ({new_deck})"
                status["last_error"] = msg
                _note_event(msg)
                _emit_status()
                return "ok"
            nm, ne, ns = parse_ydk_split(new_deck)
            if not nm:
                msg = f"swap_deck failed: empty main deck ({new_deck})"
                status["last_error"] = msg
                _note_event(msg)
                _emit_status()
                return "ok"
            deck_path = new_deck
            main_codes, extra_codes, side = nm, ne, ns
            main_extra = main_codes + extra_codes
            board.set_deck_codes(main_codes, extra_codes)
            if _is_active_player():
                if ready_sent:
                    send_frame(sock, CTOS_HS_NOTREADY)
                    _trace("SEND", CTOS_HS_NOTREADY, b"", extra="control:swap_deck")
                    ready_sent = False
                    if isinstance(status["seat"], int) and status["seat"] < 2:
                        seat_ready[status["seat"]] = False
                    start_sent = False
                deck_payload = build_update_deck_payload(main_extra, side)
                send_frame(sock, CTOS_UPDATE_DECK, deck_payload)
                _trace("SEND", CTOS_UPDATE_DECK, deck_payload, extra="control:swap_deck")
                send_frame(sock, CTOS_HS_READY)
                _trace("SEND", CTOS_HS_READY, b"", extra="control:swap_deck")
                ready_sent = True
                if isinstance(status["seat"], int) and status["seat"] < 2:
                    seat_ready[status["seat"]] = True
                _note_event(f"swapped deck & re-readied: {p.name}")
            else:
                _note_event(f"staged deck for duelist seat: {p.name}")
            status["last_error"] = ""
            _emit_status()
            return "ok"
        if cmd == "switch_seat":
            if duel_started:
                _note_event("ignored switch_seat: duel already started")
                _emit_status()
                return "ok"
            target = str(cmd_obj.get("target", "")).strip().lower()
            if target == "observer":
                if ready_sent:
                    send_frame(sock, CTOS_HS_NOTREADY)
                    _trace("SEND", CTOS_HS_NOTREADY, b"", extra="control:to_observer")
                    ready_sent = False
                    if isinstance(status["seat"], int) and status["seat"] < 2:
                        seat_ready[status["seat"]] = False
                    start_sent = False
                send_frame(sock, CTOS_HS_TOOBSERVER)
                _trace("SEND", CTOS_HS_TOOBSERVER, b"", extra="control:to_observer")
                active_mode = "copilot"
                status["is_observer"] = True
                _clear_pending_snapshot("switched_to_observer")
                _note_event("switched to observer (read-only copilot locked)")
                _emit_status()
                return "ok"
            if target in ("duelist", "toggle_seat"):
                if ready_sent:
                    send_frame(sock, CTOS_HS_NOTREADY)
                    _trace("SEND", CTOS_HS_NOTREADY, b"", extra="control:to_duelist")
                    ready_sent = False
                    if isinstance(status["seat"], int) and status["seat"] < 2:
                        seat_ready[status["seat"]] = False
                    start_sent = False
                send_frame(sock, CTOS_HS_TODUELIST)
                _trace("SEND", CTOS_HS_TODUELIST, b"", extra="control:to_duelist")
                active_mode = "auto"
                status["is_observer"] = False
                if main_extra:
                    deck_payload = build_update_deck_payload(main_extra, side)
                    send_frame(sock, CTOS_UPDATE_DECK, deck_payload)
                    _trace("SEND", CTOS_UPDATE_DECK, deck_payload, extra="control:to_duelist")
                    send_frame(sock, CTOS_HS_READY)
                    _trace("SEND", CTOS_HS_READY, b"", extra="control:to_duelist")
                    ready_sent = True
                    if isinstance(status["seat"], int) and status["seat"] < 2:
                        seat_ready[status["seat"]] = True
                _note_event(f"switched seat ({target}) -> auto duelist")
                _emit_status()
                return "ok"
            _note_event(f"ignored unknown switch_seat target: {target}")
            _emit_status()
            return "ok"
        if cmd:
            _note_event(f"ignored unknown cmd: {cmd}")
            _emit_status()
        return "ok"

    def _apply_deck_entry(
        sock: socket.socket,
        new_deck_path: str,
        reason_label: str,
        re_ready: bool = True,
    ) -> bool:
        nonlocal deck_path, main_codes, extra_codes, side, main_extra
        nonlocal ready_sent, start_sent, dsh_deck_memo_id, dsh_deck_memo_text
        p = Path(new_deck_path) if new_deck_path else None
        if p is None or not p.is_file():
            return False
        nm, ne, ns = parse_ydk_split(new_deck_path)
        if not nm:
            return False
        deck_path = new_deck_path
        main_codes, extra_codes, side = nm, ne, ns
        main_extra = main_codes + extra_codes
        board.set_deck_codes(main_codes, extra_codes)
        status["deck"] = deck_path
        status["deck_pick_reason"] = reason_label
        if dsh_deck_memo_store is not None and dsh_store is not None:
            dsh_deck_memo_id, dsh_deck_memo_text = dsh_deck_memo_store.match_deck(
                p.stem,
                main_codes=main_codes,
                extra_codes=extra_codes,
                card_store=dsh_store,
            )
            status["deck_memo_id"] = dsh_deck_memo_id
        if re_ready and _is_active_player():
            if ready_sent:
                send_frame(sock, CTOS_HS_NOTREADY)
                ready_sent = False
                if isinstance(status["seat"], int) and status["seat"] < 2:
                    seat_ready[status["seat"]] = False
                start_sent = False
            send_frame(sock, CTOS_UPDATE_DECK, build_update_deck_payload(main_extra, side))
            send_frame(sock, CTOS_HS_READY)
            ready_sent = True
            if isinstance(status["seat"], int) and status["seat"] < 2:
                seat_ready[status["seat"]] = True
        _note_event(f"deck -> {p.name} ({reason_label})")
        _emit_status()
        return True

    def _ensure_dsh_pool() -> Any:
        nonlocal dsh_mod, dsh_store, dsh_deck_pool
        if dsh_deck_pool is None:
            dsh_mod = _import_deepseek_harness()
            dsh_store = dsh_mod.CardTextStore(cdb_path=eff_cdb)
            pool_arg = [deck_pool_dir] if (deck_pool_dir or "").strip() else None
            dsh_deck_pool = dsh_mod.DeckPoolManager(dsh_store, pool_dirs=pool_arg)
            status["deck_pool_count"] = len(dsh_deck_pool.decks)
        return dsh_deck_pool

    def _handle_chat_message(sock: socket.socket, chat_payload: bytes) -> None:
        nonlocal current_think_level, current_llm_route, current_llm_depth
        if len(chat_payload) < 4:
            return
        sender = int(struct.unpack_from("<H", chat_payload, 0)[0])
        if sender == 0x10:
            return
        if isinstance(status["seat"], int) and sender == status["seat"]:
            return
        msg_text = _decode_utf16_z(chat_payload[2:]).strip()
        msg_low = msg_text.lower()
        if msg_low.startswith("!depth"):
            parts = msg_text.split(None, 1)
            if len(parts) == 1:
                _send_chat_safe(sock, f"[AI] 当前验线深度：{current_llm_depth}（可选: normal/deep）")
                return
            req_depth = parts[1].strip().lower()
            if req_depth not in ("normal", "deep"):
                _send_chat_safe(sock, f"[AI] 无效深度档位：{req_depth}（可选: normal/deep）")
                return
            current_llm_depth = req_depth
            status["llm_depth"] = current_llm_depth
            _note_event(f"chat !depth -> {current_llm_depth}")
            _emit_status()
            _send_chat_safe(sock, f"[AI] 已切换验线深度：{current_llm_depth}")
            print(f"[deepseek_harness] chat depth -> {current_llm_depth}", flush=True)
            return
        if msg_low.startswith("!route"):
            parts = msg_text.split(None, 1)
            if len(parts) == 1:
                _send_chat_safe(sock, f"[AI] 当前决策路由：{current_llm_route}（可选: llm/hybrid）")
                return
            req_route = parts[1].strip().lower()
            if req_route not in ("llm", "hybrid"):
                _send_chat_safe(sock, f"[AI] 无效路由：{req_route}（可选: llm/hybrid）")
                return
            current_llm_route = req_route
            status["llm_route"] = current_llm_route
            _note_event(f"chat !route -> {current_llm_route}")
            _emit_status()
            _send_chat_safe(sock, f"[AI] 已切换决策路由：{current_llm_route}")
            print(f"[deepseek_harness] chat route -> {current_llm_route}", flush=True)
            return
        if msg_low.startswith("!think"):
            parts = msg_text.split(None, 1)
            if len(parts) == 1:
                _send_chat_safe(sock, f"[AI] 当前思考强度：{current_think_level}（可选: off/low/smart/high/max）")
                return
            req_lvl = parts[1].strip().lower()
            if req_lvl not in ("off", "low", "smart", "high", "max"):
                _send_chat_safe(sock, f"[AI] 无效思考档位：{req_lvl}（可选: off/low/smart/high/max）")
                return
            current_think_level = req_lvl
            status["think_level"] = current_think_level
            _note_event(f"chat !think -> {current_think_level}")
            _emit_status()
            _send_chat_safe(sock, f"[AI] 已切换思考强度：{current_think_level}")
            print(f"[deepseek_harness] chat think -> {current_think_level}", flush=True)
            return
        if duel_started or not msg_low.startswith("!deck"):
            return
        parts = msg_text.split(None, 1)
        arg = parts[1].strip() if len(parts) > 1 else "list"
        arg_low = arg.lower()
        pool = _ensure_dsh_pool()
        if arg_low == "list":
            reply = pool.list_summary(limit=15)
            _note_event(f"chat !deck list -> {len(pool.decks)} decks")
            _send_chat_safe(sock, reply)
            return
        if arg_low in ("random", "rand"):
            ent, rsn = pool.pick("random", avoid_last=True)
        elif arg_low == "llm":
            ent, rsn = pool.pick("llm", client=dsh_client, avoid_last=True)
        else:
            ent, rsn = pool.pick(arg, client=dsh_client, avoid_last=False)
        if ent is None:
            _send_chat_safe(sock, f"[AI] 换卡组失败：{rsn}")
            return
        if _apply_deck_entry(sock, str(ent["path"]), rsn, re_ready=True):
            _send_chat_safe(sock, f"[AI] 已切换卡组：{ent['name']}（{rsn}）")
            print(f"[deepseek_harness] chat swap -> {ent['name']} ({rsn})", flush=True)
        else:
            _send_chat_safe(sock, f"[AI] 卡组读取失败：{ent['name']}")

    try:
        for _conn_attempt in range(2):
            reconnect_with_version = False
            with socket.create_connection((host, port), timeout=timeout_s) as sock:
                sock.settimeout(timeout_s)
                status["connected"] = True
                status["negotiated_version"] = hex(current_version)
                _emit_status()

                # Initial handshake
                send_frame(sock, CTOS_PLAYER_INFO, build_player_info_payload(name))
                send_frame(sock, CTOS_JOIN_GAME, build_join_game_payload(room_pass, version=current_version))

                idle_deadline = time.monotonic() + timeout_s
                while not user_quit:
                    if cmd_queue is not None:
                        drained_quit = False
                        while True:
                            try:
                                c_obj = cmd_queue.get_nowait()
                            except queue.Empty:
                                break
                            res = _handle_control_cmd(c_obj, sock)
                            idle_deadline = time.monotonic() + timeout_s
                            if res == "quit":
                                drained_quit = True
                                break
                        if drained_quit:
                            break
                        try:
                            frame = _recv_frame_poll(sock, poll_s=(0.05 if awaiting_commit else 0.2), read_timeout_s=timeout_s)
                        except (ConnectionError, EOFError, OSError) as exc:
                            _trace("ERR", 0xFF, b"", extra=repr(exc))
                            break
                        if frame is None:
                            if time.monotonic() >= idle_deadline:
                                _trace("ERR", 0xFF, b"", extra="idle_timeout")
                                break
                            continue
                        proto, payload = frame
                        idle_deadline = time.monotonic() + timeout_s
                    else:
                        try:
                            proto, payload = recv_frame(sock)
                        except (ConnectionError, EOFError, OSError) as exc:
                            _trace("ERR", 0xFF, b"", extra=repr(exc))
                            break
                    _trace("RECV", proto, payload)

                    if proto == STOC_ERROR_MSG:
                        err_msg = payload[0] if payload else 0
                        err_code = _extract_error_code(payload)
                        if err_msg == ERRMSG_VERERROR:
                            srv_ver = err_code & 0xFFFF
                            if not version_retried and srv_ver != 0 and srv_ver != current_version:
                                current_version = srv_ver
                                version_retried = True
                                status["version_retried"] = True
                                status["negotiated_version"] = hex(current_version)
                                reconnect_with_version = True
                                break
                            status["last_error"] = f"VERERROR:server={hex(srv_ver)},client={hex(current_version)}"
                            _emit_status()
                            print(f"[ygo_tcp_bridge] {status['last_error']}", file=sys.stderr, flush=True)
                            continue
                        if err_msg == ERRMSG_DECKERROR:
                            status["last_error"] = _format_deck_error(err_code, card_names)
                        elif err_msg == ERRMSG_JOINERROR:
                            status["last_error"] = f"JOINERROR:{err_code}"
                        elif err_msg == ERRMSG_SIDEERROR:
                            status["last_error"] = f"SIDEERROR:{err_code}"
                        else:
                            status["last_error"] = f"ERROR_MSG:{err_msg}:{err_code}"
                        _emit_status()
                        print(f"[ygo_tcp_bridge] {status['last_error']}", file=sys.stderr, flush=True)
                        continue
                    if proto == STOC_JOIN_GAME:
                        if len(payload) >= 6:
                            room_mode = int(payload[5])
                        if _is_active_player():
                            send_frame(sock, CTOS_UPDATE_DECK, build_update_deck_payload(main_extra, side))
                            send_frame(sock, CTOS_HS_READY)
                            ready_sent = True
                            if isinstance(status["seat"], int):
                                seat_ready[status["seat"]] = True
                            _emit_status()
                        elif observer:
                            send_frame(sock, CTOS_HS_TOOBSERVER)
                            status["is_observer"] = True
                            _emit_status()
                    elif proto == STOC_TYPE_CHANGE:
                        if payload:
                            ptype = payload[0]
                            seat = ptype & 0x0F
                            status["is_host"] = bool(ptype & 0x10)
                            status["seat"] = seat
                            if seat == 0x07:
                                if not status["is_observer"] and _is_active_player():
                                    _note_event("yielded seat to human -> observer learning mode (read-only)")
                                    status["yielded_to_human"] = True
                                status["is_observer"] = True
                                active_mode = "copilot"
                                _clear_pending_snapshot("became_observer")
                                ready_sent = False
                                start_sent = False
                            if ready_sent and seat < 4:
                                seat_ready[seat] = True
                            _emit_status()
                    elif proto == STOC_HS_PLAYER_ENTER:
                        if len(payload) >= 41:
                            pname = _decode_utf16_z(payload[:40])
                            pos = payload[40] & 0x0F
                            lobby_players[pos] = pname
                            seat_ready.setdefault(pos, False)
                            _emit_status()
                    elif proto == STOC_HS_PLAYER_CHANGE:
                        if payload:
                            val = payload[0]
                            pos = (val >> 4) & 0x0F
                            pstate = val & 0x0F
                            if pstate == PLAYERCHANGE_READY:
                                seat_ready[pos] = True
                            elif pstate in (PLAYERCHANGE_NOTREADY, PLAYERCHANGE_LEAVE, PLAYERCHANGE_OBSERVE):
                                seat_ready[pos] = False
                                start_sent = False
                            if (
                                _is_active_player()
                                and auto_start
                                and not duel_started
                                and not start_sent
                                and status["is_host"]
                                and isinstance(status["seat"], int)
                                and seat_ready.get(status["seat"], False)
                            ):
                                other_ready = any(
                                    r_ok for s_idx, r_ok in seat_ready.items() if s_idx != status["seat"] and s_idx < 2
                                )
                                if other_ready:
                                    send_frame(sock, CTOS_HS_START)
                                    start_sent = True
                                    status["auto_start_sent"] = True
                            _emit_status()
                    elif proto == STOC_HS_WATCH_CHANGE:
                        if len(payload) >= 2:
                            status["watchers"] = int(struct.unpack_from("<H", payload, 0)[0])
                            _emit_status()
                    elif proto == STOC_DECK_COUNT:
                        if len(payload) >= 12:
                            m0, e0, _s0, m1, e1, _s1 = struct.unpack_from("<HHHHHH", payload, 0)
                            board.deck_counts = [m0, m1]
                            board.extra_counts = [e0, e1]
                    elif proto == STOC_TIME_LIMIT:
                        if (
                            _is_active_player()
                            and payload
                            and (payload[0] & 1) == (board.perspective_player & 1)
                        ):
                            send_frame(sock, CTOS_TIME_CONFIRM)
                            _trace("SEND", CTOS_TIME_CONFIRM, b"")
                    elif proto == STOC_REPLAY:
                        if replay_yrp_path is not None and payload:
                            replay_yrp_path.write_bytes(payload)
                            status["replay_yrp"] = str(replay_yrp_path)
                            _note_event(f"saved replay: {replay_yrp_path.name} ({len(payload)}B)")
                            _emit_status()
                        continue
                    elif proto == STOC_CHAT:
                        _handle_chat_message(sock, payload)
                        continue
                    elif proto == STOC_DUEL_START:
                        duel_started = True
                        if dsh_memory is not None:
                            dsh_memory.reset()
                        if dsh_session is not None and dsh_store is not None:
                            dsh_session.reset(
                                deck_name=Path(deck_path).stem if deck_path else "",
                                main_codes=main_codes,
                                extra_codes=extra_codes,
                                deck_memo_text=dsh_deck_memo_text,
                                card_store=dsh_store,
                            )
                        _emit_status()
                    elif proto == STOC_SELECT_HAND:
                        if _is_active_player():
                            chosen_hand = choose_hand_result(hand_choice)
                            status["chosen_hand"] = chosen_hand
                            send_frame(sock, CTOS_HAND_RESULT, bytes([chosen_hand]))
                            _emit_status()
                    elif proto == STOC_SELECT_TP:
                        if _is_active_player():
                            chosen_tp = choose_turn_order(turn_order, deck_path, main_codes)
                            status["chosen_turn_order"] = chosen_tp
                            send_frame(sock, CTOS_TP_RESULT, bytes([chosen_tp]))
                    elif proto == STOC_CHANGE_SIDE:
                        if _is_active_player():
                            send_frame(sock, CTOS_UPDATE_DECK, build_update_deck_payload(main_extra, side))
                            _note_event("BO3 side-decking: re-submitted deck for next game")
                            _emit_status()
                    elif proto == STOC_WAITING_SIDE:
                        continue
                    elif proto == STOC_DUEL_END:
                        _clear_pending_snapshot("duel_end")
                        status["duels_completed"] = int(status.get("duels_completed", 0)) + 1
                        if (
                            post_duel_reflect
                            and eff_backend == "llm"
                            and dsh_mod is not None
                            and dsh_session is not None
                            and dsh_client is not None
                        ):
                            try:
                                _deck_stem = Path(deck_path).stem if deck_path else ""
                                _persp = int(board.perspective_player) & 1
                                if board.winner in (0, 1):
                                    _res_str = "win" if int(board.winner) == _persp else "loss"
                                else:
                                    _res_str = "draw"
                                ref_res = dsh_mod.reflect_after_duel(
                                    session=dsh_session,
                                    client=dsh_client,
                                    duel_meta={
                                        "turns": int(board.turn_count),
                                        "turn_count": int(board.turn_count),
                                        "winner": board.winner,
                                        "result": _res_str,
                                        "perspective_player": _persp,
                                        "deck": _deck_stem,
                                        "deck_name": _deck_stem,
                                        "deck_key": dsh_deck_memo_id or _deck_stem or "default",
                                        "deck_memo_id": dsh_deck_memo_id,
                                        "think_mode": current_think_level,
                                        "depth_mode": current_llm_depth,
                                        "lp": list(board.lp),
                                    },
                                )
                                if ref_res is not None:
                                    _note_event("post-duel reflection saved")
                            except Exception:
                                pass
                        hr = advisor.maybe_reload_model()
                        if hr.get("reloaded"):
                            status["model_sha8"] = hr.get("sha8", "")
                            status["model_reload_count"] = advisor.reload_count
                            status["model_last_reload_at"] = advisor.last_reload_at
                            status["model_serve_path"] = hr.get("serve_path", "")
                            _note_event(f"model hot-reloaded: {hr.get('sha8', '')}")
                        if auto_redeck_after_duel and not user_quit:
                            duel_started = False
                            ready_sent = False
                            start_sent = False
                            last_decision_responses = []
                            retry_cursor = 0
                            seat_ready.clear()
                            status["auto_start_sent"] = False
                            status["winner"] = None
                            board = FoWBoardState(0)
                            board.set_deck_codes(main_codes, extra_codes)
                            board.set_card_names(card_names)
                            pool = _ensure_dsh_pool()
                            redeck_mode = deck_spec if deck_spec.lower() in ("random", "llm") else "random"
                            ent, rsn = pool.pick(redeck_mode, client=dsh_client, avoid_last=True)
                            if ent is not None:
                                _apply_deck_entry(sock, str(ent["path"]), f"赛后自动:{rsn}", re_ready=True)
                                _send_chat_safe(sock, f"[AI] 对局结束，已自动换卡组：{ent['name']}（{rsn}）")
                                print(f"[deepseek_harness] post-duel redeck -> {ent['name']} ({rsn})", flush=True)
                            elif _is_active_player() and main_extra:
                                send_frame(sock, CTOS_UPDATE_DECK, build_update_deck_payload(main_extra, side))
                                send_frame(sock, CTOS_HS_READY)
                                ready_sent = True
                            _emit_status()
                            continue
                        break
                    elif proto == STOC_GAME_MSG:
                        if not payload:
                            continue
                        msg_id = payload[0]
                        msg_body = payload[1:]
                        if msg_id == MSG_RETRY:
                            status["retries_seen"] += 1
                            if active_mode == "auto" and not status["is_observer"]:
                                retry_cursor += 1
                                if retry_cursor < len(last_decision_responses):
                                    send_frame(sock, CTOS_RESPONSE, last_decision_responses[retry_cursor])
                                    status["responses_sent"] += 1
                                    status["retries_recovered"] += 1
                                    _emit_status()
                            continue

                        decision = parse_game_msg_decision(msg_id, msg_body, board)
                        if msg_id == MSG_UPDATE_DATA:
                            status["update_data_msgs"] += 1
                        elif msg_id == MSG_UPDATE_CARD:
                            status["update_card_msgs"] += 1
                        if msg_id == MSG_START and board.is_observer:
                            status["is_observer"] = True
                            active_mode = "copilot"
                            _clear_pending_snapshot("became_observer")
                        status["turns"] = board.turn_count
                        status["lp"] = list(board.lp)
                        if msg_id == MSG_WIN:
                            status["winner"] = board.winner
                            _clear_pending_snapshot("duel_win")
                            _emit_status()
                            if room_mode != 1:
                                break
                            # Match (BO3) mode: keep socket open for STOC_CHANGE_SIDE -> next game -> STOC_DUEL_END
                            continue
                        if decision is not None:
                            if (
                                decision.get("decision_type") == "SelectChain"
                                and decision.get("chain_cnt", len(decision.get("legal_actions", []))) == 0
                                and bool(decision.get("cancelable", False))
                            ):
                                status["empty_chains_shortcircuited"] += 1
                                if active_mode == "auto" and not status["is_observer"]:
                                    cancel_resp = struct.pack("<i", -1)
                                    last_decision_responses = [cancel_resp]
                                    retry_cursor = 0
                                    send_frame(sock, CTOS_RESPONSE, cancel_resp)
                                    _trace("SEND", CTOS_RESPONSE, cancel_resp, extra="SelectChain:empty_shortcircuit")
                                    status["responses_sent"] += 1
                                _emit_status()
                                continue

                            if eff_backend == "llm" and dsh_mod is not None and dsh_store is not None:
                                sh_adv: Optional[Dict[str, Any]] = None
                                if (
                                    llm_shadow_lookahead
                                    and decision.get("decision_type") in ("IdleCmd", "BattleCmd")
                                    and len(decision.get("legal_actions", []) or []) >= 2
                                    and advisor.harness_path.exists()
                                    and advisor.model_path.exists()
                                ):
                                    try:
                                        sh_k_ovr: Optional[int] = None
                                        sh_ms_ovr: Optional[float] = None
                                        if current_llm_depth == "deep" and current_think_level != "off" and dsh_mod.is_deep_lookahead_point(board, decision):
                                            sh_k_ovr = 8
                                            sh_ms_ovr = 1500.0
                                        sh_adv = advisor.advise(
                                            board,
                                            decision,
                                            shadow_k_override=sh_k_ovr,
                                            shadow_max_ms_override=sh_ms_ovr,
                                        )
                                        _merge_shadow_to_legal(decision, sh_adv)
                                    except Exception:
                                        sh_adv = None
                                if (
                                    current_llm_route == "hybrid"
                                    and sh_adv is None
                                    and decision.get("decision_type") not in ("IdleCmd", "RockPaperScissors")
                                    and len(decision.get("legal_actions", []) or []) >= 2
                                    and advisor.harness_path.exists()
                                    and advisor.model_path.exists()
                                ):
                                    try:
                                        sh_adv = advisor.advise(board, decision)
                                    except Exception:
                                        sh_adv = None
                                use_hybrid, hybrid_rsn = _should_use_hybrid_m19(
                                    board, decision, sh_adv, current_llm_route
                                )
                                if use_hybrid and isinstance(sh_adv, dict):
                                    advice = dict(sh_adv)
                                    advice["hybrid_m19"] = True
                                    advice["hybrid_reason"] = hybrid_rsn
                                    status["hybrid_fast_moves"] = int(status.get("hybrid_fast_moves", 0)) + 1
                                    _note_event(f"hybrid_m19: {hybrid_rsn}")
                                    print(f"[hybrid_m19] T{board.turn_count} {decision.get('decision_type')} -> {hybrid_rsn}", flush=True)
                                else:
                                    advice = dsh_mod.choose_action(
                                        board=board,
                                        decision=decision,
                                        card_store=dsh_store,
                                        client=dsh_client,
                                        fallback_advice_fn=lambda: advisor.advise(board, decision),
                                        memory=dsh_memory,
                                        deck_memory_text=dsh_deck_memo_text,
                                        enable_fast_filter=bool(llm_fast_filter),
                                        think_level=current_think_level,
                                        session=dsh_session,
                                        card_names=card_names,
                                        depth_level=current_llm_depth,
                                    )
                                    status["llm_calls"] = int(status.get("llm_calls", 0)) + 1
                                    if advice.get("llm_fallback"):
                                        status["llm_fallbacks"] = int(status.get("llm_fallbacks", 0)) + 1
                                    llm_rsn = str(advice.get("llm_reason") or "")
                                    if llm_rsn:
                                        status["last_llm_reason"] = llm_rsn
                                        _note_event(f"llm: {llm_rsn[:48]}")
                                    if dsh_memory is not None:
                                        rec_id_tmp = int(advice.get("recommended_action_id", 0) or 0)
                                        picked_lbl = f"id={rec_id_tmp}"
                                        for _act in decision.get("legal_actions", []) or []:
                                            if int(_act.get("action_id", -999)) == rec_id_tmp:
                                                picked_lbl = dsh_mod._format_action_label_compact(_act, dsh_store)
                                                break
                                        dsh_memory.record_action(board.turn_count, board.phase, picked_lbl, llm_rsn)
                                        dsh_memory.update_opp_revealed(board, dsh_store)
                                    print(dsh_mod.format_decision_log(board.turn_count, board.phase, advice, decision, dsh_store), flush=True)
                            else:
                                advice = advisor.advise(board, decision)
                                if advisor.shadow_lookahead and decision.get("decision_type") in ("IdleCmd", "BattleCmd"):
                                    _merge_shadow_to_legal(decision, advice)
                            _enrich_candidate_names(advice, card_names)
                            legal = decision.get("legal_actions", [])
                            if (
                                eff_backend != "llm"
                                and active_mode == "auto"
                                and not status["is_observer"]
                                and decision.get("decision_type") != "RockPaperScissors"
                                and isinstance(legal, list)
                                and legal
                            ):
                                orig_rec_id = int(advice.get("recommended_action_id", 0) or 0)
                                picked_id = select_persona_action(advice, legal, persona_cfg)
                                if picked_id != orig_rec_id:
                                    advice = dict(advice)
                                    advice["persona_orig_action_id"] = orig_rec_id
                                    advice["recommended_action_id"] = picked_id
                                    advice["persona_sampled"] = True
                                    status["persona_sampled_count"] += 1
                            advice = apply_battle_guard(
                                board,
                                decision,
                                advice,
                                card_names=card_names,
                                enabled=battle_guard,
                            )
                            if advice.get("battle_guard_veto"):
                                status["battle_guard_vetoes"] += 1
                                _note_event(f"battle_guard_veto: {advice['battle_guard_veto']}")
                            telem = advice.get("telemetry") if isinstance(advice.get("telemetry"), dict) else {}
                            shadow_log = {
                                "shadow_used": bool(telem.get("shadow_used", False)),
                                "shadow_intersect_count": int(telem.get("shadow_intersect_count", 0) or 0),
                                "shadow_ms": float(telem.get("shadow_ms", 0.0) or 0.0),
                                "shadow_fallback_reason": str(telem.get("shadow_fallback_reason", "") or ""),
                            }
                            if advisor.shadow_lookahead and decision.get("decision_type") in ("IdleCmd", "BattleCmd"):
                                if shadow_log["shadow_used"]:
                                    status["shadow_used_count"] += 1
                                elif shadow_log["shadow_fallback_reason"]:
                                    status["shadow_fallback_count"] += 1
                                status["last_shadow"] = shadow_log
                            rec_id = int(advice.get("recommended_action_id", 0))
                            advice_record = {
                                "ts": round(time.time(), 3),
                                "turn": board.turn_count,
                                "phase": board.phase,
                                "decision_type": decision.get("decision_type"),
                                "player": decision.get("player"),
                                "perspective_player": board.perspective_player,
                                "lp": list(board.lp),
                                "shadow": shadow_log,
                                "advice": advice,
                            }
                            status["advice_count"] += 1
                            status["last_advice"] = advice_record
                            if advice_fp:
                                advice_fp.write(json.dumps(advice_record, ensure_ascii=False) + "\n")
                                advice_fp.flush()
                            elif active_mode == "copilot":
                                print(json.dumps(advice_record, ensure_ascii=False), flush=True)

                            if active_mode == "mcp_gated" and not status["is_observer"]:
                                decision_seq += 1
                                current_decision_id = f"d_{decision_seq:06d}"
                                awaiting_commit = True
                                pending_decision = {
                                    "decision_id": current_decision_id,
                                    "decision": decision,
                                    "legal_actions": list(legal),
                                    "raw_responses": list(decision.get("raw_responses", [])),
                                }
                                _write_snapshot(decision, waiting=True)
                                _note_event(f"awaiting commit_action: {current_decision_id} ({decision.get('decision_type')}, {len(legal)} actions)")
                                _emit_status()
                                continue

                            if snapshot_path is not None and active_mode == "copilot":
                                decision_seq += 1
                                current_decision_id = f"d_{decision_seq:06d}"
                                _write_snapshot(decision, waiting=False)

                            _emit_status()

                            if active_mode == "auto" and not status["is_observer"]:
                                raw_resps = decision.get("raw_responses", [])
                                rec_idx = 0
                                if decision.get("decision_type") == "RockPaperScissors":
                                    target_rps = choose_hand_result(hand_choice)
                                    status["chosen_hand"] = target_rps
                                    for i, act in enumerate(legal):
                                        if act.get("raw_responsei") == target_rps and i < len(raw_resps):
                                            rec_idx = i
                                            break
                                else:
                                    for i, act in enumerate(legal):
                                        if act.get("action_id") == rec_id and i < len(raw_resps):
                                            rec_idx = i
                                            break
                                ordered: List[bytes] = []
                                if raw_resps:
                                    seen_b = set()
                                    for idx in [rec_idx] + [j for j in range(len(raw_resps)) if j != rec_idx]:
                                        rb = raw_resps[idx]
                                        if rb not in seen_b:
                                            seen_b.add(rb)
                                            ordered.append(rb)
                                else:
                                    ordered.append(struct.pack("<I", 0))
                                last_decision_responses = ordered
                                retry_cursor = 0
                                think_delay_s = 0.0
                                if (
                                    not no_human_delay
                                    and decision.get("decision_type") != "RockPaperScissors"
                                ):
                                    think_delay_s = compute_human_think_delay(decision, advice, persona_cfg)
                                status["last_think_delay_s"] = think_delay_s
                                if think_delay_s > 0.0:
                                    tel = advice.get("telemetry") if isinstance(advice.get("telemetry"), dict) else {}
                                    infer_s = max(0.0, float(tel.get("search_ms", 0.0) or 0.0) / 1000.0)
                                    rem_s = max(0.0, think_delay_s - infer_s)
                                    sleep_deadline = time.monotonic() + rem_s
                                    while not user_quit and time.monotonic() < sleep_deadline:
                                        if cmd_queue is not None:
                                            try:
                                                c_obj = cmd_queue.get_nowait()
                                                if _handle_control_cmd(c_obj, sock) == "quit":
                                                    break
                                            except queue.Empty:
                                                pass
                                        time.sleep(min(0.08, max(0.0, sleep_deadline - time.monotonic())))
                                if user_quit:
                                    break
                                send_frame(sock, CTOS_RESPONSE, last_decision_responses[0])
                                _trace("SEND", CTOS_RESPONSE, last_decision_responses[0], extra=str(decision.get("decision_type")))
                                status["responses_sent"] += 1
                                _emit_status()
                        else:
                            if msg_id in (10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 22, 23, 24, 25, 26, 132, 140, 141, 142, 143):
                                _trace("UNPARSED_DECISION", proto, payload)
            if user_quit or not reconnect_with_version:
                break
    finally:
        status["connected"] = False
        _clear_pending_snapshot("session_closed")
        if advice_fp:
            advice_fp.close()
        if trace_fp:
            trace_fp.close()
        if (
            summary_json_path is not None
            and (
                duel_started
                or status["advice_count"] > 0
                or bool(status["replay_yrp"])
                or status["winner"] is not None
            )
        ):
            status["summary_json"] = str(summary_json_path)
            if advisor.latencies_ms:
                status["avg_advise_ms"] = round(sum(advisor.latencies_ms) / len(advisor.latencies_ms), 3)
                status["max_advise_ms"] = round(max(advisor.latencies_ms), 3)
            summary_obj = {
                "ts": round(time.time(), 3),
                "prefix": rec_prefix,
                "mode": active_mode,
                "host": host,
                "port": port,
                "name": name,
                "deck": deck_path,
                "model": model_path,
                "perspective_player": board.perspective_player,
                "is_observer": status["is_observer"],
                "winner": status["winner"],
                "turns": board.turn_count,
                "lp": list(board.lp),
                "advice_count": status["advice_count"],
                "responses_sent": status["responses_sent"],
                "avg_advise_ms": status["avg_advise_ms"],
                "max_advise_ms": status["max_advise_ms"],
                "retries_seen": status["retries_seen"],
                "retries_recovered": status["retries_recovered"],
                "empty_chains_shortcircuited": status["empty_chains_shortcircuited"],
                "replay_yrp": status["replay_yrp"],
                "advice_jsonl": status["advice_jsonl"],
                "summary_json": str(summary_json_path),
                "last_error": status["last_error"],
            }
            _write_json_atomic(summary_json_path, summary_obj)
        try:
            hr_end = advisor.maybe_reload_model()
            status["model_sha8"] = hr_end.get("sha8", advisor.model_sha8)
            status["model_reload_count"] = advisor.reload_count
            status["model_last_reload_at"] = advisor.last_reload_at
            status["model_serve_path"] = hr_end.get("serve_path", status.get("model_serve_path", ""))
        except Exception:
            pass
        _emit_status()
        advisor.close()
    return status


def _unit_test_msg_parsers() -> Dict[str, Any]:
    st = FoWBoardState(0)
    # LP messages
    parse_game_msg_decision(MSG_DAMAGE, bytes([0]) + struct.pack("<I", 1200), st)
    assert st.lp[0] == 6800
    parse_game_msg_decision(MSG_RECOVER, bytes([0]) + struct.pack("<I", 500), st)
    assert st.lp[0] == 7300
    parse_game_msg_decision(MSG_PAY_LPCOST, bytes([1]) + struct.pack("<I", 1500), st)
    assert st.lp[1] == 6500
    parse_game_msg_decision(MSG_LPUPDATE, bytes([1]) + struct.pack("<I", 4000), st)
    assert st.lp[1] == 4000

    # MSG_SELECT_CHAIN exact 14-byte stride
    chain_body = bytearray([0, 2, 1]) + struct.pack("<II", 0, 0)
    chain_body += bytes([0, 0]) + struct.pack("<IBBBBI", 14558127, 0, LOCATION_HAND, 0, 0, 0)
    chain_body += bytes([0, 0]) + struct.pack("<IBBBBI", 23434538, 0, LOCATION_HAND, 1, 0, 0)
    d_chain = parse_game_msg_decision(MSG_SELECT_CHAIN, bytes(chain_body), st)
    assert d_chain is not None and len(d_chain["legal_actions"]) == 3 and d_chain["cancelable"] is True

    # MSG_SELECT_SUM exact DFS (target 8 = 3 + 5)
    sum_body = bytearray([0, 0]) + struct.pack("<I", 8) + bytes([1, 2, 0, 3])
    sum_body += struct.pack("<IBBBI", 1001, 0, LOCATION_MZONE, 0, 3)
    sum_body += struct.pack("<IBBBI", 1002, 0, LOCATION_MZONE, 1, 4)
    sum_body += struct.pack("<IBBBI", 1003, 0, LOCATION_MZONE, 2, 5)
    d_sum = parse_game_msg_decision(MSG_SELECT_SUM, bytes(sum_body), st)
    assert d_sum is not None and d_sum["raw_responses"][0] == bytes([2, 0, 2])

    # MSG_SELECT_UNSELECT_CARD
    unsel_body = bytearray([0, 1, 1, 1, 2, 2])
    unsel_body += struct.pack("<IBBBB", 14558127, 0, LOCATION_HAND, 0, POS_FACEUP_ATTACK)
    unsel_body += struct.pack("<IBBBB", 23434538, 1, LOCATION_HAND, 0, POS_FACEDOWN_DEFENSE)
    unsel_body += bytes([0])
    d_unsel = parse_game_msg_decision(MSG_SELECT_UNSELECT_CARD, bytes(unsel_body), st)
    assert d_unsel is not None and len(d_unsel["legal_actions"]) == 3
    # FoW check: opponent hidden card code MUST be masked to 0
    assert d_unsel["legal_actions"][1]["card_code"] == 0

    # MSG_SORT_CARD
    sort_body = bytes([0, 2]) + struct.pack("<IBBB", 14558127, 0, LOCATION_DECK, 0) + struct.pack("<IBBB", 23434538, 0, LOCATION_DECK, 1)
    d_sort = parse_game_msg_decision(MSG_SORT_CARD, sort_body, st)
    assert d_sort is not None and d_sort["raw_responses"][0] == b"\xff"

    # MSG_SELECT_COUNTER (need=3 across [2, 5])
    ctr_body = bytes([0]) + struct.pack("<HHB", 1, 3, 2)
    ctr_body += struct.pack("<IBBBH", 1001, 0, LOCATION_SZONE, 0, 2)
    ctr_body += struct.pack("<IBBBH", 1002, 0, LOCATION_SZONE, 1, 5)
    d_ctr = parse_game_msg_decision(MSG_SELECT_COUNTER, ctr_body, st)
    assert d_ctr is not None and struct.unpack("<HH", d_ctr["raw_responses"][0]) == (2, 1)

    # MSG_ANNOUNCE_RACE / ATTRIB / CARD / NUMBER
    d_race = parse_game_msg_decision(MSG_ANNOUNCE_RACE, bytes([0, 1]) + struct.pack("<I", 0x05), st)
    assert d_race is not None and len(d_race["raw_responses"]) == 2
    d_attr = parse_game_msg_decision(MSG_ANNOUNCE_ATTRIB, bytes([0, 1]) + struct.pack("<I", 0x0A), st)
    assert d_attr is not None and len(d_attr["raw_responses"]) == 2
    d_card = parse_game_msg_decision(MSG_ANNOUNCE_CARD, bytes([0, 0]), st)
    assert d_card is not None and len(d_card["raw_responses"]) >= 3
    d_num = parse_game_msg_decision(MSG_ANNOUNCE_NUMBER, bytes([0, 3]) + struct.pack("<III", 1, 2, 3), st)
    assert d_num is not None and len(d_num["raw_responses"]) == 3

    # EFFECT_FLAG_FIELD_ONLY high-bit mask (0x80000000) in IDLECMD / BATTLECMD activate
    idle_fo = bytearray([0, 0, 0, 0, 0, 0, 1]) + struct.pack("<IBBBI", 14558127 | 0x80000000, 0, LOCATION_SZONE, 0, 0) + bytes([0, 1])
    d_idle_fo = parse_game_msg_decision(MSG_SELECT_IDLECMD, bytes(idle_fo), st)
    assert d_idle_fo is not None and d_idle_fo["legal_actions"][0]["card_code"] == 14558127
    bat_fo = bytearray([0, 1]) + struct.pack("<IBBBI", 23434538 | 0x80000000, 0, LOCATION_SZONE, 0, 0) + bytes([0, 0, 1])
    d_bat_fo = parse_game_msg_decision(MSG_SELECT_BATTLECMD, bytes(bat_fo), st)
    assert d_bat_fo is not None and d_bat_fo["legal_actions"][0]["card_code"] == 23434538

    # MSG_START observer flag (0x10)
    st_obs = FoWBoardState(0)
    obs_start = bytes([0x10, 5]) + struct.pack("<iiHHHH", 8000, 8000, 35, 15, 35, 15)
    parse_game_msg_decision(MSG_START, obs_start, st_obs)
    assert st_obs.is_observer is True and st_obs.perspective_player == 0

    # Deck error formatting with localized card name
    derr = _format_deck_error((DECKERROR_LFLIST << 28) | 4280258, {4280258: "召命之神弓-阿波罗萨"})
    assert derr == "DECKERROR:LFLIST_VIOLATION:召命之神弓-阿波罗萨(4280258)"

    # Helper to encode a card query block
    def _mk_qblock(flags: int, body: bytes) -> bytes:
        return struct.pack("<II", 8 + len(body), flags) + body

    # MSG_UPDATE_DATA(6): face-up monster with atk/def/level/STATUS_DISABLED + empty slot cleanup
    st_upd = FoWBoardState(0)
    st_upd.set_card(0, LOCATION_MZONE, 1, POS_FACEUP_ATTACK, 99999999, attack=100, defense=100)
    q0_flags = QUERY_CODE | QUERY_POSITION | QUERY_LEVEL | QUERY_ATTACK | QUERY_DEFENSE | QUERY_STATUS | QUERY_IS_PUBLIC
    q0_body = struct.pack(
        "<IIIiiII",
        89631139,
        0 | (LOCATION_MZONE << 8) | (0 << 16) | (POS_FACEUP_ATTACK << 24),
        8,
        3000,
        2500,
        STATUS_DISABLED,
        1,
    )
    upd_m0 = bytes([0, LOCATION_MZONE]) + _mk_qblock(q0_flags, q0_body) + struct.pack("<I", 4)
    parse_game_msg_decision(MSG_UPDATE_DATA, upd_m0, st_upd)
    c0 = st_upd.zones[(0, LOCATION_MZONE, 0)]
    assert c0["code"] == 89631139 and c0["attack"] == 3000 and c0["defense"] == 2500
    assert c0["level"] == 8 and c0["is_negated"] is True and c0["is_masked"] is False
    assert (0, LOCATION_MZONE, 1) not in st_upd.zones, "empty slot (len=4) must clear stale card"

    # MSG_UPDATE_CARD(7): opponent face-down card MUST remain strictly masked (FoW)
    opp_fd_body = struct.pack(
        "<IIIiiI",
        46986414,
        1 | (LOCATION_MZONE << 8) | (0 << 16) | (POS_FACEDOWN_DEFENSE << 24),
        7,
        2500,
        2100,
        STATUS_DISABLED,
    )
    upd_c_opp = bytes([1, LOCATION_MZONE, 0]) + _mk_qblock(
        QUERY_CODE | QUERY_POSITION | QUERY_LEVEL | QUERY_ATTACK | QUERY_DEFENSE | QUERY_STATUS,
        opp_fd_body,
    )
    parse_game_msg_decision(MSG_UPDATE_CARD, upd_c_opp, st_upd)
    co = st_upd.zones[(1, LOCATION_MZONE, 0)]
    assert co["code"] == 0 and co["attack"] == 0 and co["defense"] == 0
    assert co["is_negated"] is False and co["is_masked"] is True

    # Opponent hand with block_len=4 stub must keep count intact & stay masked
    st_upd.set_card(1, LOCATION_HAND, 0, POS_FACEDOWN_DEFENSE, 14558127)
    st_upd.set_card(1, LOCATION_HAND, 1, POS_FACEDOWN_DEFENSE, 23434538)
    parse_game_msg_decision(MSG_UPDATE_DATA, bytes([1, LOCATION_HAND]) + struct.pack("<II", 4, 4), st_upd)
    opp_hand = [v for (c, l, _s), v in st_upd.zones.items() if c == 1 and l == LOCATION_HAND]
    assert len(opp_hand) == 2 and all(x["code"] == 0 and x["is_masked"] is True for x in opp_hand)

    # MSG_UPDATE_CARD(7): clear STATUS_DISABLED + update LINK
    q0_link_body = struct.pack("<IIII", 10045474, 0, 3, 0x007)
    parse_game_msg_decision(
        MSG_UPDATE_CARD,
        bytes([0, LOCATION_MZONE, 0]) + _mk_qblock(QUERY_CODE | QUERY_STATUS | QUERY_LINK, q0_link_body),
        st_upd,
    )
    c0_after = st_upd.zones[(0, LOCATION_MZONE, 0)]
    assert c0_after["code"] == 10045474 and c0_after["is_negated"] is False and c0_after["link"] == 3

    # my_deck_multiset init, MSG_DRAW, MSG_MOVE remove/add
    st_dk = FoWBoardState(0)
    st_dk.set_deck_codes([3000, 1000, 2000, 2000], [9001, 9002])
    parse_game_msg_decision(MSG_START, bytes([0, 5]) + struct.pack("<iiHHHH", 8000, 8000, 4, 2, 4, 2), st_dk)
    assert st_dk.my_deck_multiset == [1000, 2000, 2000, 3000]
    assert len([k for k in st_dk.zones if k[0] == 0 and k[1] == LOCATION_EXTRA]) == 2
    parse_game_msg_decision(MSG_DRAW, bytes([0, 1]) + struct.pack("<I", 2000), st_dk)
    assert st_dk.my_deck_multiset == [1000, 2000, 3000] and st_dk.deck_counts[0] == 3
    # Move 3000 from DECK to GRAVE, then back to DECK
    mv_out = struct.pack("<IBBBBBBBBI", 3000, 0, LOCATION_DECK, 0, 0, 0, LOCATION_GRAVE, 0, POS_FACEUP_ATTACK, 0)
    parse_game_msg_decision(MSG_MOVE, mv_out, st_dk)
    assert st_dk.my_deck_multiset == [1000, 2000]
    mv_in = struct.pack("<IBBBBBBBBI", 3000, 0, LOCATION_GRAVE, 0, POS_FACEUP_ATTACK, 0, LOCATION_DECK, 0, POS_FACEDOWN_DEFENSE, 0)
    parse_game_msg_decision(MSG_MOVE, mv_in, st_dk)
    assert st_dk.my_deck_multiset == [1000, 2000, 3000]
    exported = st_dk.export_state_json()
    assert exported["my_deck_multiset"] == [1000, 2000, 3000] and exported["my_deck_sorted"] is True
    assert "opp_revealed_codes" in exported and isinstance(exported["opp_revealed_codes"], list)
    # FoW check on opp_revealed_codes: hidden opponent hand must NOT appear, public opp grave/HOPT/history MUST appear
    st_fow = FoWBoardState(0)
    st_fow.set_card(1, LOCATION_HAND, 0, POS_FACEDOWN_DEFENSE, 14558127)
    st_fow.set_card(1, LOCATION_GRAVE, 0, POS_FACEUP_ATTACK, 23434538)
    st_fow.record_used_hopt(1, 10045474)
    st_fow.push_history(1, 0, 24224830, 1)
    st_fow.push_history(1, 4, 65681983, 0)  # set/facedown MUST stay masked out
    exp_fow = st_fow.export_state_json()
    assert 14558127 not in exp_fow["opp_revealed_codes"]
    assert 65681983 not in exp_fow["opp_revealed_codes"]
    assert exp_fow["opp_revealed_codes"] == [10045474, 23434538, 24224830]

    # MSG_CHAINING(70) / MSG_CHAIN_SOLVED(73) / MSG_CHAIN_END(74)
    ch_body1 = struct.pack("<IIBBBIB", 14558127, 0, 0, LOCATION_HAND, 0, 42, 1)
    ch_body2 = struct.pack("<IIBBBIB", 23434538, 0, 1, LOCATION_HAND, 1, 43, 2)
    parse_game_msg_decision(MSG_CHAINING, ch_body1, st_dk)
    parse_game_msg_decision(MSG_CHAINING, ch_body2, st_dk)
    assert len(st_dk.current_chain) == 2
    assert st_dk.current_chain[0]["code"] == 14558127 and st_dk.current_chain[0]["chain_index"] == 1
    assert st_dk.current_chain[0]["triggering_player"] == 0 and st_dk.current_chain[0]["triggering_location"] == LOCATION_HAND
    # Pop CL2 first (LIFO resolution)
    parse_game_msg_decision(MSG_CHAIN_SOLVED, bytes([2]), st_dk)
    assert len(st_dk.current_chain) == 1 and st_dk.current_chain[0]["chain_index"] == 1
    # Pop CL1
    parse_game_msg_decision(MSG_CHAIN_SOLVED, bytes([1]), st_dk)
    assert st_dk.current_chain == []
    # Extra MSG_CHAIN_SOLVED on empty stack must be safe
    parse_game_msg_decision(MSG_CHAIN_SOLVED, bytes([9]), st_dk)
    assert st_dk.current_chain == []
    parse_game_msg_decision(MSG_CHAINING, ch_body1, st_dk)
    parse_game_msg_decision(MSG_CHAIN_END, b"", st_dk)
    assert st_dk.current_chain == []

    # MSG_SELECT_EFFECTYN(12): 4-byte info_loc unpack -> yes action location/seq/controller & cand counts
    info_loc_gy = 0 | (LOCATION_GRAVE << 8) | (3 << 16) | (POS_FACEUP_ATTACK << 24)
    effyn_body = bytes([0]) + struct.pack("<III", 14558127, info_loc_gy, 1000)
    d_effyn = parse_game_msg_decision(MSG_SELECT_EFFECTYN, effyn_body, st_dk)
    assert d_effyn is not None and d_effyn["decision_type"] == "SelectEffectYN"
    assert d_effyn["cand_self_count"] == 1 and d_effyn["cand_opp_count"] == 0 and d_effyn["cand_deck_gy_count"] == 1
    a_yes, a_no = d_effyn["legal_actions"][0], d_effyn["legal_actions"][1]
    assert a_yes["location"] == LOCATION_GRAVE and a_yes["sequence"] == 3 and a_yes["target_controller"] == 0
    assert a_no["location"] == 0 and a_no["sequence"] == 0 and a_no["target_controller"] == 255

    # Empty MSG_SELECT_CHAIN(16) descriptor carries chain_cnt=0 and cancelable=True
    d_empty_chain = parse_game_msg_decision(MSG_SELECT_CHAIN, bytes([0, 0, 0]) + struct.pack("<II", 0, 0), st_dk)
    assert d_empty_chain is not None and d_empty_chain["chain_cnt"] == 0 and d_empty_chain["cancelable"] is True

    # RPS randomization & turn-order selection
    rps_samples = {choose_hand_result("random") for _ in range(60)}
    assert rps_samples.issubset({1, 2, 3}) and len(rps_samples) >= 2
    assert choose_hand_result("scissors") == 1 and choose_hand_result("rock") == 2 and choose_hand_result("paper") == 3
    assert choose_turn_order("auto", "assets/decks/tenpai_test.ydk", []) == 0
    assert choose_turn_order("auto", "assets/decks/my_deck.ydk", [39931513]) == 0
    assert choose_turn_order("auto", "assets/decks/fire_king_p0.ydk", [14558127]) == 1
    assert choose_turn_order("first", "assets/decks/tenpai_test.ydk", []) == 1
    assert choose_turn_order("second", "assets/decks/fire_king_p0.ydk", []) == 0

    return {"parsers_ok": True, "checked": 26}


def _unit_test_battle_guard() -> Dict[str, Any]:
    def _mk_battle_msg(atk_code: int, atk_seq: int, direct_flag: int, to_m2: int = 1, to_ep: int = 1) -> bytes:
        return (
            bytes([0, 0, 1])  # player=0, act_cnt=0, atk_cnt=1
            + struct.pack("<IBBBB", atk_code, 0, LOCATION_MZONE, atk_seq, direct_flag)
            + bytes([to_m2, to_ep])
        )

    # Scenario 1: 0-ATK monster vs 2500 ATK face-up ATK monster with to_m2 legal -> veto to to_m2
    b1 = FoWBoardState(0)
    b1.set_card(0, LOCATION_MZONE, 0, POS_FACEUP_ATTACK, 73642296, attack=0, defense=1800)  # 屋敷童
    b1.set_card(1, LOCATION_MZONE, 0, POS_FACEUP_ATTACK, 89631139, attack=2500, defense=2000)
    d1 = parse_game_msg_decision(MSG_SELECT_BATTLECMD, _mk_battle_msg(73642296, 0, 0, 1, 1), b1)
    assert d1 is not None and d1["legal_actions"][0]["can_direct"] is False
    a1_in = {"ok": True, "recommended_action_id": 0, "candidates": []}
    a1_out = apply_battle_guard(b1, d1, a1_in, card_names={73642296: "屋敷童"}, enabled=True)
    assert a1_out["recommended_action_id"] == 1
    assert d1["legal_actions"][1]["category"] == "to_m2"
    assert "battle_guard_veto" in a1_out and "屋敷童" in a1_out["battle_guard_veto"]

    # Scenario 2: 3000 ATK monster vs 2500 ATK face-up ATK monster -> allow attack
    b2 = FoWBoardState(0)
    b2.set_card(0, LOCATION_MZONE, 0, POS_FACEUP_ATTACK, 89631139, attack=3000, defense=2500)
    b2.set_card(1, LOCATION_MZONE, 0, POS_FACEUP_ATTACK, 46986414, attack=2500, defense=2100)
    d2 = parse_game_msg_decision(MSG_SELECT_BATTLECMD, _mk_battle_msg(89631139, 0, 0, 1, 1), b2)
    assert d2 is not None and d2["legal_actions"][0]["can_direct"] is False
    a2_in = {"ok": True, "recommended_action_id": 0, "candidates": []}
    a2_out = apply_battle_guard(b2, d2, a2_in, enabled=True)
    assert a2_out["recommended_action_id"] == 0 and "battle_guard_veto" not in a2_out

    # Scenario 3: can_direct=True (open board direct attack) -> allow attack
    b3 = FoWBoardState(0)
    b3.set_card(0, LOCATION_MZONE, 0, POS_FACEUP_ATTACK, 73642296, attack=0, defense=1800)
    b3.set_card(1, LOCATION_MZONE, 0, POS_FACEUP_ATTACK, 89631139, attack=2500, defense=2000)
    d3 = parse_game_msg_decision(MSG_SELECT_BATTLECMD, _mk_battle_msg(73642296, 0, 1, 1, 1), b3)
    assert d3 is not None and d3["legal_actions"][0]["can_direct"] is True
    a3_in = {"ok": True, "recommended_action_id": 0, "candidates": []}
    a3_out = apply_battle_guard(b3, d3, a3_in, enabled=True)
    assert a3_out["recommended_action_id"] == 0 and "battle_guard_veto" not in a3_out

    # Scenario 4: battle_guard=False (--no-battle-guard) -> preserve original selection
    a4_out = apply_battle_guard(b1, d1, a1_in, card_names={73642296: "屋敷童"}, enabled=False)
    assert a4_out["recommended_action_id"] == 0 and "battle_guard_veto" not in a4_out

    # Extra FoW / DEF / face-down safety checks
    # 4a: 1500 ATK vs 2500 face-up ATK + 1 face-down -> allow probe
    b_probe = FoWBoardState(0)
    b_probe.set_card(0, LOCATION_MZONE, 0, POS_FACEUP_ATTACK, 1001, attack=1500, defense=1000)
    b_probe.set_card(1, LOCATION_MZONE, 0, POS_FACEUP_ATTACK, 89631139, attack=2500, defense=2000)
    b_probe.set_card(1, LOCATION_MZONE, 1, POS_FACEDOWN_DEFENSE, 0)
    assert apply_battle_guard(b_probe, d1, a1_in, enabled=True)["recommended_action_id"] == 0

    # 4b: 1800 ATK vs 2000 face-up DEF (no face-down) -> veto to to_ep when no to_m2
    b_def = FoWBoardState(0)
    b_def.set_card(0, LOCATION_MZONE, 0, POS_FACEUP_ATTACK, 73642296, attack=1800, defense=1000)
    b_def.set_card(1, LOCATION_MZONE, 0, POS_FACEUP_DEFENSE, 1002, attack=0, defense=2000)
    d_ep = parse_game_msg_decision(MSG_SELECT_BATTLECMD, _mk_battle_msg(73642296, 0, 0, 0, 1), b_def)
    assert d_ep is not None
    a_def = apply_battle_guard(b_def, d_ep, a1_in, enabled=True)
    assert a_def["recommended_action_id"] == 1 and d_ep["legal_actions"][1]["category"] == "to_ep"

    # 4c: 2100 ATK vs 2000 face-up DEF -> allow destroy
    b_def_ok = FoWBoardState(0)
    b_def_ok.set_card(0, LOCATION_MZONE, 0, POS_FACEUP_ATTACK, 73642296, attack=2100, defense=1000)
    b_def_ok.set_card(1, LOCATION_MZONE, 0, POS_FACEUP_DEFENSE, 1002, attack=0, defense=2000)
    assert apply_battle_guard(b_def_ok, d_ep, a1_in, enabled=True)["recommended_action_id"] == 0

    return {
        "battle_guard_ok": True,
        "scenarios": {
            "zero_atk_vs_2500_veto_to_m2": "PASS",
            "atk_3000_vs_2500_allow": "PASS",
            "direct_attack_allow": "PASS",
            "guard_disabled_preserve_original": "PASS",
            "fow_probe_and_def_checks": "PASS",
        },
    }


def _unit_test_persona_and_delay(harness_path: str, model_path: str) -> Dict[str, Any]:
    # 1) Verify all 5 presets and CLI override merging
    assert tuple(PERSONA_PRESETS.keys()) == PERSONA_ORDER and len(PERSONA_PRESETS) == 5
    for key in PERSONA_ORDER:
        p = resolve_persona_config(key)
        assert p["key"] == key and p["label"]
        assert p["agent_mode"] in ("onnx_pv", "neural_search")
        assert 0.0 <= p["min_delay_s"] <= p["max_delay_s"]
    assert resolve_persona_config("instant")["max_delay_s"] == 0.0
    assert resolve_persona_config("casual")["agent_mode"] == "onnx_pv"
    assert resolve_persona_config("normal")["agent_mode"] == "neural_search"
    assert resolve_persona_config("normal")["search_budget"] == 8
    assert resolve_persona_config("serious")["search_budget"] == 24
    assert resolve_persona_config("serious")["shadow_lookahead"] is True
    assert resolve_persona_config("serious")["shadow_max_ms"] == 200.0
    assert resolve_persona_config("tryhard")["search_budget"] == 48
    assert resolve_persona_config("tryhard")["shadow_lookahead"] is True
    assert resolve_persona_config("tryhard")["shadow_max_ms"] == 400.0
    assert resolve_persona_config("normal")["shadow_lookahead"] is False
    ov = resolve_persona_config("casual", agent_mode="neural_search", search_budget=16, search_max_ms=90.0, no_human_delay=True, shadow_lookahead=True, shadow_max_ms=650.0)
    assert ov["agent_mode"] == "neural_search" and ov["search_budget"] == 16 and ov["search_max_ms"] == 90.0 and ov["max_delay_s"] == 0.0
    assert ov["shadow_lookahead"] is True and ov["shadow_max_ms"] == 650.0
    ov_cap = resolve_persona_config("casual", shadow_lookahead=True, shadow_max_ms=2500.0)
    assert ov_cap["shadow_max_ms"] == 2000.0

    # 2) HarnessAdvisor command passthrough check (plus live neural_search query if binary+model exist)
    adv_ns = HarnessAdvisor(
        harness_path=harness_path,
        model_path=model_path,
        top_k=3,
        agent_mode="neural_search",
        search_budget=8,
        search_max_ms=40.0,
    )
    cmd_ns = adv_ns.build_cmd()
    assert "--p0-agent" in cmd_ns and cmd_ns[cmd_ns.index("--p0-agent") + 1] == "neural_search"
    assert "--search-budget" in cmd_ns and cmd_ns[cmd_ns.index("--search-budget") + 1] == "8"
    assert "--search-max-ms" in cmd_ns and cmd_ns[cmd_ns.index("--search-max-ms") + 1] == "40"
    assert "--shadow-lookahead" not in cmd_ns

    adv_sh = HarnessAdvisor(
        harness_path=harness_path,
        model_path=model_path,
        top_k=3,
        agent_mode="neural_search",
        search_budget=24,
        search_max_ms=150.0,
        shadow_lookahead=True,
        shadow_k=3,
        shadow_max_ms=200.0,
    )
    cmd_sh = adv_sh.build_cmd()
    assert "--shadow-lookahead" in cmd_sh
    assert "--shadow-k" in cmd_sh and cmd_sh[cmd_sh.index("--shadow-k") + 1] == "3"
    assert "--shadow-max-ms" in cmd_sh and cmd_sh[cmd_sh.index("--shadow-max-ms") + 1] == "200"

    live_ns_mode = "skipped"
    if Path(harness_path).exists() and Path(model_path).exists():
        try:
            st_live = FoWBoardState(0)
            dec_live = {
                "decision_type": "IdleCmd",
                "player": 0,
                "cancelable": False,
                "legal_actions": [
                    {"action_id": 0, "category": "summon", "card_code": 14558127, "desc_id": 0, "location": LOCATION_HAND, "sequence": 0, "raw_responsei": 0},
                    {"action_id": 1, "category": "to_ep", "card_code": 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": 7},
                ],
            }
            res_ns = adv_ns.advise(st_live, dec_live)
            assert res_ns.get("ok") is True and res_ns.get("model_mode") == "neural_search", res_ns
            live_ns_mode = str(res_ns.get("model_mode"))
        finally:
            adv_ns.close()

    # 3) select_persona_action: max_prob_drop hard blunder boundary protection
    legal_3 = [
        {"action_id": 10, "category": "activate", "card_code": 14558127},
        {"action_id": 11, "category": "summon", "card_code": 23434538},
        {"action_id": 12, "category": "to_ep", "card_code": 0},
    ]
    adv_drop = {
        "recommended_action_id": 10,
        "candidates": [
            {"action_id": 10, "q_value": 0.72, "prior": 0.55, "logit": 1.2},
            {"action_id": 11, "q_value": 0.67, "prior": 0.30, "logit": 0.7},  # drop=0.05 <= 0.08 (allowed in casual, blocked in normal 0.03)
            {"action_id": 12, "q_value": 0.40, "prior": 0.15, "logit": 0.1},  # drop=0.32 > 0.08 (strictly forbidden!)
        ],
    }
    rng_casual = random.Random(2026)
    picks_casual = [select_persona_action(adv_drop, legal_3, PERSONA_PRESETS["casual"], rng=rng_casual) for _ in range(300)]
    assert 12 not in picks_casual, "max_prob_drop guard failed: forbidden blunder action 12 was picked!"
    assert 10 in picks_casual and 11 in picks_casual, f"expected controlled sampling over {{10, 11}}, got {set(picks_casual)}"

    rng_normal = random.Random(2026)
    picks_normal = [select_persona_action(adv_drop, legal_3, PERSONA_PRESETS["normal"], rng=rng_normal) for _ in range(100)]
    assert set(picks_normal) == {10}, f"normal max_prob_drop=0.03 should exclude drop=0.05, got {set(picks_normal)}"

    # Greedy tiers (instant/serious/tryhard) must strictly pick top-1
    for gkey in ("instant", "serious", "tryhard"):
        rng_g = random.Random(7)
        picks_g = {select_persona_action(adv_drop, legal_3, PERSONA_PRESETS[gkey], rng=rng_g) for _ in range(30)}
        assert picks_g == {10}, f"greedy tier {gkey} deviated: {picks_g}"

    # Safe fallback when advice is empty or recommends non-legal id
    assert select_persona_action({"recommended_action_id": 999, "candidates": []}, legal_3, PERSONA_PRESETS["casual"]) == 10

    # 4) compute_human_think_delay dynamic intervals
    rng_d = random.Random(123)
    dec_single = {"decision_type": "IdleCmd", "legal_actions": [{"action_id": 0, "category": "to_ep"}]}
    dec_multi = {"decision_type": "IdleCmd", "legal_actions": [{"action_id": i, "category": "activate"} for i in range(6)]}
    dec_chain = {"decision_type": "SelectChain", "legal_actions": [{"action_id": 0, "category": "activate"}, {"action_id": 1, "category": "cancel"}]}

    # instant -> always 0.0
    assert compute_human_think_delay(dec_multi, adv_drop, PERSONA_PRESETS["instant"], rng=rng_d) == 0.0

    # single legal action -> fast [0.2, 0.5]
    for pkey in ("casual", "normal", "serious", "tryhard"):
        for _ in range(25):
            d_fast = compute_human_think_delay(dec_single, {"candidates": [{"action_id": 0, "q_value": 0.5, "prior": 1.0}]}, PERSONA_PRESETS[pkey], rng=rng_d)
            assert 0.2 <= d_fast <= 0.5, f"{pkey} single-action delay out of [0.2, 0.5]: {d_fast}"

    # close top1/top2 q_value should average longer than wide gap
    adv_close = {"candidates": [{"action_id": 0, "q_value": 0.55, "prior": 0.52}, {"action_id": 1, "q_value": 0.54, "prior": 0.48}]}
    adv_wide = {"candidates": [{"action_id": 0, "q_value": 0.88, "prior": 0.90}, {"action_id": 1, "q_value": 0.25, "prior": 0.10}]}
    close_samples = [compute_human_think_delay(dec_multi, adv_close, PERSONA_PRESETS["serious"], rng=rng_d) for _ in range(80)]
    wide_samples = [compute_human_think_delay(dec_multi, adv_wide, PERSONA_PRESETS["serious"], rng=rng_d) for _ in range(80)]
    avg_close = sum(close_samples) / len(close_samples)
    avg_wide = sum(wide_samples) / len(wide_samples)
    assert avg_close > avg_wide, f"expected close-q delay ({avg_close:.3f}s) > wide-q delay ({avg_wide:.3f}s)"
    assert all(0.3 <= x <= 3.5 for x in close_samples + wide_samples)

    # SelectChain moderate pause within preset bounds
    chain_samples = [compute_human_think_delay(dec_chain, adv_close, PERSONA_PRESETS["normal"], rng=rng_d) for _ in range(40)]
    assert all(0.3 <= x <= 2.8 for x in chain_samples)

    return {
        "persona_ok": True,
        "presets": list(PERSONA_ORDER),
        "live_neural_search_mode": live_ns_mode,
        "max_prob_drop_guard": "PASS",
        "avg_delay_close_q_s": round(avg_close, 3),
        "avg_delay_wide_q_s": round(avg_wide, 3),
        "avg_delay_chain_s": round(sum(chain_samples) / len(chain_samples), 3),
    }


def _run_mock_server_session(
    mode: str,
    harness_path: str,
    model_path: str,
    tmp_dir: Path,
    inject_vererror: bool = False,
    inject_retry: bool = False,
    target_version: int = 0x1361,
    test_lobby_autostart: bool = False,
    observer: bool = False,
    persona: str = "instant",
    no_human_delay: bool = False,
) -> Dict[str, Any]:
    received_ctos: List[Tuple[int, bytes]] = []
    ready_evt = threading.Event()
    port_holder: List[int] = [0]

    def _server() -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 0))
            srv.listen(2)
            srv.settimeout(15.0)
            port_holder[0] = srv.getsockname()[1]
            ready_evt.set()

            if inject_vererror:
                c0, _ = srv.accept()
                with c0:
                    c0.settimeout(10.0)
                    recv_frame(c0)  # CTOS_PLAYER_INFO
                    recv_frame(c0)  # CTOS_JOIN_GAME (old version)
                    err_payload = struct.pack("<BBBB I", ERRMSG_VERERROR, 0, 0, 0, target_version)
                    send_frame(c0, STOC_ERROR_MSG, err_payload)

            conn, _ = srv.accept()
            with conn:
                conn.settimeout(10.0)
                p1, b1 = recv_frame(conn)
                received_ctos.append((p1, b1))
                p2, b2 = recv_frame(conn)
                received_ctos.append((p2, b2))
                if inject_vererror:
                    (got_ver,) = struct.unpack_from("<H", b2, 0)
                    assert got_ver == target_version, f"expected renegotiated version {hex(target_version)}, got {hex(got_ver)}"

                send_frame(conn, STOC_JOIN_GAME, struct.pack("<IIBBBB", 0, 0x5 << 16, 0, 0, 0, 0))

                if mode == "auto":
                    pu, bu = recv_frame(conn)
                    received_ctos.append((pu, bu))
                    pr, br = recv_frame(conn)
                    received_ctos.append((pr, br))
                    if test_lobby_autostart:
                        send_frame(conn, STOC_TYPE_CHANGE, bytes([0x10]))  # host at seat 0
                        send_frame(conn, STOC_HS_PLAYER_ENTER, _pack_utf16_fixed("OppBot", 40) + bytes([1]))
                        send_frame(conn, STOC_HS_WATCH_CHANGE, struct.pack("<H", 1))
                        send_frame(conn, STOC_CHAT, _pack_utf16_fixed("glhf", 20))
                        send_frame(conn, STOC_HS_PLAYER_CHANGE, bytes([(1 << 4) | PLAYERCHANGE_READY]))
                        ps, bs = recv_frame(conn)
                        received_ctos.append((ps, bs))
                        assert ps == CTOS_HS_START, f"expected CTOS_HS_START, got {hex(ps)}"
                        send_frame(conn, STOC_DUEL_START)
                    send_frame(conn, STOC_SELECT_HAND)
                    ph, bh = recv_frame(conn)
                    received_ctos.append((ph, bh))
                    send_frame(conn, STOC_SELECT_TP)
                    pt, bt = recv_frame(conn)
                    received_ctos.append((pt, bt))
                elif observer:
                    po, bo = recv_frame(conn)
                    received_ctos.append((po, bo))
                    assert po == CTOS_HS_TOOBSERVER, f"expected CTOS_HS_TOOBSERVER, got {hex(po)}"
                    send_frame(conn, STOC_TYPE_CHANGE, bytes([0x07]))

                msg_start = bytes([MSG_START, 0, 5]) + struct.pack("<iiHHHH", 8000, 8000, 35, 15, 35, 15)
                send_frame(conn, STOC_GAME_MSG, msg_start)
                send_frame(conn, STOC_GAME_MSG, bytes([MSG_NEW_TURN, 0]))
                send_frame(conn, STOC_GAME_MSG, bytes([MSG_NEW_PHASE]) + struct.pack("<H", 0x0004))

                idle_payload = bytearray([MSG_SELECT_IDLECMD, 0])
                idle_payload.append(1)
                idle_payload += struct.pack("<IBBB", 14558127, 0, LOCATION_HAND, 0)
                idle_payload += bytes([0, 0, 0, 0, 0])
                idle_payload += bytes([0, 1, 0])
                send_frame(conn, STOC_GAME_MSG, bytes(idle_payload))

                if mode == "auto":
                    pi, bi = recv_frame(conn)
                    received_ctos.append((pi, bi))
                    if inject_retry:
                        send_frame(conn, STOC_GAME_MSG, bytes([MSG_RETRY]))
                        pi2, bi2 = recv_frame(conn)
                        received_ctos.append((pi2, bi2))
                        assert bi2 != bi, "MSG_RETRY should rotate to a distinct backup response"

                # Empty SelectChain (chain_cnt=0, cancelable=True) must short-circuit without model call
                empty_chain_payload = bytes([MSG_SELECT_CHAIN, 0, 0, 0]) + struct.pack("<II", 0, 0)
                send_frame(conn, STOC_GAME_MSG, empty_chain_payload)
                if mode == "auto":
                    pc, bc = recv_frame(conn)
                    received_ctos.append((pc, bc))
                    assert pc == CTOS_RESPONSE and bc == struct.pack("<i", -1), "empty SelectChain must return -1"

                field_mask = 0xFFFFFFFF & ~(1 << 0) & ~(1 << 2)
                place_payload = bytes([MSG_SELECT_PLACE, 0, 1]) + struct.pack("<I", field_mask)
                send_frame(conn, STOC_GAME_MSG, place_payload)

                if mode == "auto":
                    pp, bp = recv_frame(conn)
                    received_ctos.append((pp, bp))

                send_frame(conn, STOC_GAME_MSG, bytes([MSG_WIN, 0, 1]))
                send_frame(conn, STOC_DUEL_END)
                time.sleep(0.05)

    t = threading.Thread(target=_server, daemon=True)
    t.start()
    assert ready_evt.wait(5.0), "Mock server failed to start"

    advice_file = tmp_dir / f"advice_{mode}_{persona}_{int(inject_vererror)}_{int(inject_retry)}_{int(test_lobby_autostart)}_{int(observer)}.jsonl"
    status_file = tmp_dir / f"status_{mode}_{persona}_{int(inject_vererror)}_{int(inject_retry)}_{int(test_lobby_autostart)}_{int(observer)}.json"
    t_run_start = time.monotonic()
    st = run_bridge_client(
        host="127.0.0.1",
        port=port_holder[0],
        name="SelfTestAI",
        room_pass="MOCK",
        deck_path="assets/decks/fire_king_modern_ht.ydk",
        mode=mode,
        harness_path=harness_path,
        model_path=model_path,
        advice_out=str(advice_file),
        status_file=str(status_file),
        top_k=3,
        timeout_s=10.0,
        version=0x1360,
        cdb_path=DEFAULT_CDB_PATH,
        observer=observer,
        persona=persona,
        no_human_delay=no_human_delay,
    )
    elapsed_run_s = time.monotonic() - t_run_start
    t.join(timeout=5.0)

    protos = [p for p, _ in received_ctos]
    resps = [b for p, b in received_ctos if p == CTOS_RESPONSE]
    advice_rows = [
        json.loads(line)
        for line in advice_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if mode == "auto":
        expected_resps = 4 if inject_retry else 3
        assert CTOS_PLAYER_INFO in protos, "missing CTOS_PLAYER_INFO"
        assert CTOS_JOIN_GAME in protos, "missing CTOS_JOIN_GAME"
        assert CTOS_UPDATE_DECK in protos, "missing CTOS_UPDATE_DECK"
        assert CTOS_HS_READY in protos, "missing CTOS_HS_READY"
        assert CTOS_HAND_RESULT in protos, "missing CTOS_HAND_RESULT"
        assert CTOS_TP_RESULT in protos, "missing CTOS_TP_RESULT"
        assert len(resps) == expected_resps, f"expected {expected_resps} CTOS_RESPONSE packets, got {len(resps)}"
        assert st["empty_chains_shortcircuited"] == 1
        assert st["advice_count"] == 2
        assert st["winner"] == 0, f"expected winner=0, got {st['winner']}"
        if inject_vererror:
            assert st["version_retried"] is True and st["negotiated_version"] == hex(target_version)
        if test_lobby_autostart:
            assert st["is_host"] is True and st["auto_start_sent"] is True and st["watchers"] == 1
        if inject_retry:
            assert st["retries_recovered"] == 1
    else:
        assert len(resps) == 0, f"copilot mode MUST send 0 CTOS_RESPONSE, sent {len(resps)}"
        assert st["empty_chains_shortcircuited"] == 1
        if observer:
            assert CTOS_HS_TOOBSERVER in protos and st["is_observer"] is True
        assert len(advice_rows) == 2, f"expected 2 advice rows in copilot mode, got {len(advice_rows)}"
        for row in advice_rows:
            adv = row["advice"]
            assert adv.get("ok") is True
            assert 0.0 <= float(adv.get("root_win_prob", -1.0)) <= 1.0
            assert len(adv.get("candidates", [])) >= 1
            for c in adv["candidates"]:
                assert "card_name" in c
        assert status_file.exists(), "status file missing in copilot mode"

    return {
        "mode": mode,
        "persona": st.get("persona"),
        "ctos_response_count": len(resps),
        "advice_rows": len(advice_rows),
        "elapsed_s": round(elapsed_run_s, 3),
        "winner": st["winner"],
        "version_retried": st["version_retried"],
        "negotiated_version": st["negotiated_version"],
        "retries_recovered": st["retries_recovered"],
        "empty_chains_shortcircuited": st["empty_chains_shortcircuited"],
        "chosen_hand": st["chosen_hand"],
        "chosen_turn_order": st["chosen_turn_order"],
        "avg_advise_ms": st["avg_advise_ms"],
        "last_model_mode": advice_rows[-1]["advice"].get("model_mode") if advice_rows else "",
        "sample_card_name": advice_rows[0]["advice"]["candidates"][0].get("card_name") if advice_rows else "",
    }


def _run_mock_hot_control_and_recording(
    harness_path: str,
    model_path: str,
    tmp_dir: Path,
) -> Dict[str, Any]:
    received_ctos: List[Tuple[int, bytes]] = []
    ready_evt = threading.Event()
    port_holder: List[int] = [0]
    cmd_q: "queue.Queue[Dict[str, Any]]" = queue.Queue()
    mock_yrp = b"yrp1" + b"\x00\x13\x00\x00" + b"\x01\x02\x03\x04" + b"MOCK_REPLAY_PAYLOAD_DATA"

    p0_main, p0_extra, p0_side = parse_ydk_split("assets/decks/fire_king_p0.ydk")
    expected_p0_payload = build_update_deck_payload(p0_main + p0_extra, p0_side)

    def _server() -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            srv.settimeout(15.0)
            port_holder[0] = srv.getsockname()[1]
            ready_evt.set()
            conn, _ = srv.accept()
            with conn:
                conn.settimeout(10.0)
                received_ctos.append(recv_frame(conn))  # CTOS_PLAYER_INFO
                received_ctos.append(recv_frame(conn))  # CTOS_JOIN_GAME
                send_frame(conn, STOC_JOIN_GAME, struct.pack("<IIBBBB", 0, 0x5 << 16, 0, 0, 0, 0))
                send_frame(conn, STOC_TYPE_CHANGE, bytes([0x00]))  # guest at seat 0
                received_ctos.append(recv_frame(conn))  # initial CTOS_UPDATE_DECK
                received_ctos.append(recv_frame(conn))  # initial CTOS_HS_READY

                # Trigger hot deck swap
                cmd_q.put({"cmd": "swap_deck", "deck": "assets/decks/fire_king_p0.ydk"})
                p_nr, _ = recv_frame(conn)
                received_ctos.append((p_nr, b""))
                assert p_nr == CTOS_HS_NOTREADY, f"expected CTOS_HS_NOTREADY on swap_deck, got {hex(p_nr)}"
                p_ud, b_ud = recv_frame(conn)
                received_ctos.append((p_ud, b_ud))
                assert p_ud == CTOS_UPDATE_DECK and b_ud == expected_p0_payload, "swap_deck payload mismatch"
                p_rd, _ = recv_frame(conn)
                received_ctos.append((p_rd, b""))
                assert p_rd == CTOS_HS_READY, f"expected CTOS_HS_READY on swap_deck, got {hex(p_rd)}"

                # Trigger hot seat switch to observer (must NOT send any CTOS_RESPONSE thereafter)
                cmd_q.put({"cmd": "switch_seat", "target": "observer"})
                p_nr2, _ = recv_frame(conn)
                received_ctos.append((p_nr2, b""))
                assert p_nr2 == CTOS_HS_NOTREADY, f"expected CTOS_HS_NOTREADY before observer, got {hex(p_nr2)}"
                p_obs, _ = recv_frame(conn)
                received_ctos.append((p_obs, b""))
                assert p_obs == CTOS_HS_TOOBSERVER, f"expected CTOS_HS_TOOBSERVER, got {hex(p_obs)}"
                send_frame(conn, STOC_TYPE_CHANGE, bytes([0x07]))

                # Also verify switching back to duelist and back to observer before duel starts
                cmd_q.put({"cmd": "switch_seat", "target": "duelist"})
                p_td, _ = recv_frame(conn)
                received_ctos.append((p_td, b""))
                assert p_td == CTOS_HS_TODUELIST, f"expected CTOS_HS_TODUELIST, got {hex(p_td)}"
                p_ud2, b_ud2 = recv_frame(conn)
                received_ctos.append((p_ud2, b_ud2))
                assert p_ud2 == CTOS_UPDATE_DECK and b_ud2 == expected_p0_payload
                p_rd2, _ = recv_frame(conn)
                received_ctos.append((p_rd2, b""))
                assert p_rd2 == CTOS_HS_READY
                send_frame(conn, STOC_TYPE_CHANGE, bytes([0x01]))

                cmd_q.put({"cmd": "switch_seat", "target": "observer"})
                p_nr3, _ = recv_frame(conn)
                received_ctos.append((p_nr3, b""))
                assert p_nr3 == CTOS_HS_NOTREADY
                p_obs2, _ = recv_frame(conn)
                received_ctos.append((p_obs2, b""))
                assert p_obs2 == CTOS_HS_TOOBSERVER
                send_frame(conn, STOC_TYPE_CHANGE, bytes([0x07]))

                # Start duel while in observer mode: MUST send 0 CTOS_RESPONSE
                send_frame(conn, STOC_DUEL_START)
                msg_start = bytes([MSG_START, 0x10, 5]) + struct.pack("<iiHHHH", 8000, 8000, 35, 15, 35, 15)
                send_frame(conn, STOC_GAME_MSG, msg_start)
                send_frame(conn, STOC_GAME_MSG, bytes([MSG_NEW_TURN, 0]))
                send_frame(conn, STOC_GAME_MSG, bytes([MSG_NEW_PHASE]) + struct.pack("<H", 0x0004))

                idle_payload = bytearray([MSG_SELECT_IDLECMD, 0])
                idle_payload.append(1)
                idle_payload += struct.pack("<IBBB", 14558127, 0, LOCATION_HAND, 0)
                idle_payload += bytes([0, 0, 0, 0, 0])
                idle_payload += bytes([0, 1, 0])
                send_frame(conn, STOC_GAME_MSG, bytes(idle_payload))

                field_mask = 0xFFFFFFFF & ~(1 << 0) & ~(1 << 2)
                send_frame(conn, STOC_GAME_MSG, bytes([MSG_SELECT_PLACE, 0, 1]) + struct.pack("<I", field_mask))

                send_frame(conn, STOC_REPLAY, mock_yrp)
                send_frame(conn, STOC_GAME_MSG, bytes([MSG_WIN, 0, 1]))
                send_frame(conn, STOC_DUEL_END)
                time.sleep(0.05)

    t = threading.Thread(target=_server, daemon=True)
    t.start()
    assert ready_evt.wait(5.0), "Hot-control mock server failed to start"

    rec_dir = tmp_dir / "live_rec"
    status_file = tmp_dir / "status_hot.json"
    st = run_bridge_client(
        host="127.0.0.1",
        port=port_holder[0],
        name="HotCtrlAI",
        room_pass="",
        deck_path="assets/decks/fire_king_modern_ht.ydk",
        mode="auto",
        harness_path=harness_path,
        model_path=model_path,
        status_file=str(status_file),
        top_k=3,
        timeout_s=10.0,
        version=0x1360,
        cdb_path=DEFAULT_CDB_PATH,
        record_dir=str(rec_dir),
        control_queue=cmd_q,
    )
    t.join(timeout=5.0)

    resps = [b for p, b in received_ctos if p == CTOS_RESPONSE]
    assert len(resps) == 0, f"observer hot-switch MUST send 0 CTOS_RESPONSE, sent {len(resps)}"
    assert st["mode"] == "copilot" and st["is_observer"] is True
    assert Path(st["deck"]).name == "fire_king_p0.ydk"
    assert st["replay_yrp"] and Path(st["replay_yrp"]).read_bytes() == mock_yrp
    assert st["advice_jsonl"] and Path(st["advice_jsonl"]).exists()
    assert st["summary_json"] and Path(st["summary_json"]).exists()
    advice_rows = [json.loads(ln) for ln in Path(st["advice_jsonl"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(advice_rows) == 2, f"expected 2 advice rows in dual-track recording, got {len(advice_rows)}"
    summary = json.loads(Path(st["summary_json"]).read_text(encoding="utf-8"))
    assert summary["winner"] == 0 and summary["advice_count"] == 2 and summary["is_observer"] is True
    return {
        "ctos_response_count": len(resps),
        "swapped_deck": Path(st["deck"]).name,
        "final_mode": st["mode"],
        "is_observer": st["is_observer"],
        "replay_yrp_bytes": Path(st["replay_yrp"]).stat().st_size,
        "advice_rows": len(advice_rows),
        "summary_ok": True,
    }


def _should_use_hybrid_m19(
    board: FoWBoardState,
    decision: Dict[str, Any],
    advice: Optional[Dict[str, Any]],
    current_llm_route: str,
) -> Tuple[bool, str]:
    """Conservative M19 fast-path gate; strictly disabled unless route == 'hybrid'."""
    if (current_llm_route or "llm").strip().lower() != "hybrid":
        return False, "route_llm"
    dec_type = str(decision.get("decision_type") or "")
    if dec_type in ("IdleCmd", "RockPaperScissors", ""):
        return False, f"disallowed_window:{dec_type}"
    for _act in (decision.get("legal_actions") or []):
        if isinstance(_act, dict) and (int(_act.get("card_code", 0) or 0) & 0x7FFFFFFF) >= 98000000:
            return False, "diy_card_in_candidates"
    for _card in (board.zones.values() if isinstance(getattr(board, "zones", None), dict) else ()):
        if not isinstance(_card, dict):
            continue
        if int(_card.get("location", 0) or 0) not in (LOCATION_MZONE, LOCATION_SZONE):
            continue
        if bool(_card.get("is_masked", False)):
            continue
        if (int(_card.get("code", 0) or 0) & 0x7FFFFFFF) >= 98000000:
            return False, "diy_card_on_field"
    if not isinstance(advice, dict) or not advice.get("ok"):
        return False, "no_valid_m19_advice"
    if str(advice.get("model_mode") or "").startswith("fallback"):
        return False, "m19_fallback"
    cands = advice.get("candidates") or []
    if not isinstance(cands, list) or len(cands) < 2:
        return False, "insufficient_candidates"
    for _sc in cands:
        if isinstance(_sc, dict) and (int(_sc.get("card_code", 0) or 0) & 0x7FFFFFFF) >= 98000000:
            return False, "diy_card_in_m19_candidates"
    ranked = sorted(
        (c for c in cands if isinstance(c, dict)),
        key=lambda c: (float(c.get("q_value", 0.0) or 0.0), float(c.get("prior", 0.0) or 0.0)),
        reverse=True,
    )
    if len(ranked) < 2:
        return False, "insufficient_candidates"
    p1 = float(ranked[0].get("prior", 0.0) or 0.0)
    q1 = float(ranked[0].get("q_value", 0.0) or 0.0)
    q2 = float(ranked[1].get("q_value", 0.0) or 0.0)
    if p1 < 0.88:
        return False, f"low_prior:{p1:.3f}"
    if (q1 - q2) < 0.12:
        return False, f"small_q_gap:{q1 - q2:.3f}"
    return True, f"prior={p1:.3f},q_gap={q1 - q2:.3f}"


def _unit_test_dsh_route_chat_and_hybrid(harness_path: str, model_path: str) -> Dict[str, Any]:
    # 1. Pure gate tests
    clean_board = FoWBoardState(0)
    clean_board.zones[(0, LOCATION_MZONE, 0)] = {
        "code": 89631139, "controller": 0, "location": LOCATION_MZONE, "sequence": 0, "position": POS_FACEUP_ATTACK, "is_masked": False,
    }
    diy_board = FoWBoardState(0)
    diy_board.zones[(0, LOCATION_MZONE, 0)] = {
        "code": 98000107, "controller": 0, "location": LOCATION_MZONE, "sequence": 0, "position": POS_FACEUP_ATTACK, "is_masked": False,
    }
    battle_dec = {
        "decision_type": "BattleCmd",
        "legal_actions": [
            {"action_id": 0, "card_code": 89631139, "category": "attack"},
            {"action_id": 1, "card_code": 0, "category": "to_ep"},
        ],
    }
    idle_dec = dict(battle_dec, decision_type="IdleCmd")
    diy_dec = {
        "decision_type": "BattleCmd",
        "legal_actions": [
            {"action_id": 0, "card_code": 98000201, "category": "activate"},
            {"action_id": 1, "card_code": 0, "category": "to_ep"},
        ],
    }
    strong_adv = {
        "ok": True,
        "model_mode": "neural_search",
        "candidates": [
            {"action_id": 0, "card_code": 89631139, "prior": 0.92, "q_value": 0.80},
            {"action_id": 1, "card_code": 0, "prior": 0.08, "q_value": 0.60},
        ],
    }
    weak_prior_adv = {
        "ok": True,
        "model_mode": "neural_search",
        "candidates": [
            {"action_id": 0, "card_code": 89631139, "prior": 0.85, "q_value": 0.80},
            {"action_id": 1, "card_code": 0, "prior": 0.15, "q_value": 0.60},
        ],
    }
    weak_qgap_adv = {
        "ok": True,
        "model_mode": "neural_search",
        "candidates": [
            {"action_id": 0, "card_code": 89631139, "prior": 0.92, "q_value": 0.70},
            {"action_id": 1, "card_code": 0, "prior": 0.08, "q_value": 0.60},
        ],
    }
    assert _should_use_hybrid_m19(clean_board, battle_dec, strong_adv, "llm")[0] is False
    assert _should_use_hybrid_m19(clean_board, battle_dec, strong_adv, "hybrid")[0] is True
    assert _should_use_hybrid_m19(clean_board, idle_dec, strong_adv, "hybrid")[0] is False
    assert _should_use_hybrid_m19(clean_board, diy_dec, strong_adv, "hybrid")[0] is False
    assert _should_use_hybrid_m19(diy_board, battle_dec, strong_adv, "hybrid")[0] is False
    assert _should_use_hybrid_m19(clean_board, battle_dec, weak_prior_adv, "hybrid")[0] is False
    assert _should_use_hybrid_m19(clean_board, battle_dec, weak_qgap_adv, "hybrid")[0] is False

    # 2. Live !route chat toggle & self-echo guard
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)
    chats_seen: List[str] = []

    def _srv() -> None:
        conn, _ = srv.accept()
        conn.settimeout(5.0)
        try:
            recv_frame(conn)
            recv_frame(conn)
            send_frame(conn, STOC_JOIN_GAME, b"\x00" * 16)
            send_frame(conn, STOC_TYPE_CHANGE, bytes([0x00]))
            recv_frame(conn)
            recv_frame(conn)
            send_frame(conn, STOC_CHAT, struct.pack("<H", 1) + "!route".encode("utf-16-le") + b"\x00\x00")
            p0, b0 = recv_frame(conn)
            assert p0 == CTOS_CHAT
            chats_seen.append(_decode_utf16_z(b0))
            send_frame(conn, STOC_CHAT, struct.pack("<H", 1) + "!route hybrid".encode("utf-16-le") + b"\x00\x00")
            p1, b1 = recv_frame(conn)
            assert p1 == CTOS_CHAT
            chats_seen.append(_decode_utf16_z(b1))
            # Self echo (!route llm from seat 0) must be ignored
            send_frame(conn, STOC_CHAT, struct.pack("<H", 0) + "!route llm".encode("utf-16-le") + b"\x00\x00")
            time.sleep(0.2)
        finally:
            conn.close()
            srv.close()

    t = threading.Thread(target=_srv, daemon=True)
    t.start()
    cmd_q: "queue.Queue[Dict[str, Any]]" = queue.Queue()

    def _stop() -> None:
        time.sleep(0.8)
        cmd_q.put({"cmd": "quit"})

    threading.Thread(target=_stop, daemon=True).start()
    st = run_bridge_client(
        host="127.0.0.1",
        port=port,
        name="DSH_RouteTest",
        room_pass="",
        deck_path="assets/decks/fire_king_p0.ydk",
        mode="auto",
        harness_path=harness_path,
        model_path=model_path,
        timeout_s=5.0,
        control_queue=cmd_q,
        backend="llm",
        llm_route="llm",
    )
    t.join(timeout=5.0)
    assert st["llm_route"] == "hybrid", st
    assert any("llm" in c for c in chats_seen), chats_seen
    assert any("hybrid" in c for c in chats_seen), chats_seen
    return {"route_chat_and_hybrid_gate_ok": True, "final_llm_route": st["llm_route"], "replies": chats_seen}


def _unit_test_dsh_think_chat(harness_path: str, model_path: str) -> Dict[str, Any]:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)
    chats_seen: List[str] = []

    def _srv() -> None:
        conn, _ = srv.accept()
        conn.settimeout(5.0)
        try:
            recv_frame(conn)
            recv_frame(conn)
            send_frame(conn, STOC_JOIN_GAME, b"\x00" * 16)
            send_frame(conn, STOC_TYPE_CHANGE, bytes([0x00]))
            # consume initial CTOS_UPDATE_DECK + CTOS_HS_READY
            recv_frame(conn)
            recv_frame(conn)
            # Human sends !think high
            send_frame(conn, STOC_CHAT, struct.pack("<H", 1) + "!think high".encode("utf-16-le") + b"\x00\x00")
            p, body = recv_frame(conn)
            assert p == CTOS_CHAT
            chats_seen.append(_decode_utf16_z(body))
            # Self echo (!think off from seat 0) must be ignored
            send_frame(conn, STOC_CHAT, struct.pack("<H", 0) + "!think off".encode("utf-16-le") + b"\x00\x00")
            time.sleep(0.2)
        finally:
            conn.close()
            srv.close()

    t = threading.Thread(target=_srv, daemon=True)
    t.start()
    cmd_q: "queue.Queue[Dict[str, Any]]" = queue.Queue()

    def _stop() -> None:
        time.sleep(0.8)
        cmd_q.put({"cmd": "quit"})

    threading.Thread(target=_stop, daemon=True).start()
    st = run_bridge_client(
        host="127.0.0.1",
        port=port,
        name="DSH_ThinkTest",
        room_pass="",
        deck_path="assets/decks/fire_king_p0.ydk",
        mode="auto",
        harness_path=harness_path,
        model_path=model_path,
        timeout_s=5.0,
        control_queue=cmd_q,
        backend="llm",
        think_level="smart",
    )
    t.join(timeout=5.0)
    assert st["think_level"] == "high", st
    assert any("high" in c for c in chats_seen), chats_seen
    return {"think_chat_ok": True, "final_think_level": st["think_level"], "reply": chats_seen[0]}


def _unit_test_m20_tracking() -> Dict[str, Any]:
    st = FoWBoardState(0)
    st.set_card_names({
        14558127: "灰流丽",
        23434538: "增殖的G",
        89631139: "青眼白龙",
        10045474: "无限泡影",
        99999991: "暗抽未知卡",
    })
    # Start duel: 40/15 each
    parse_game_msg_decision(MSG_START, bytes([0, 5]) + struct.pack("<iiHHHH", 8000, 8000, 40, 15, 40, 15), st)
    assert st.opp_known_hand_counts == {} and st.opp_known_hand_by_seq == {}
    assert st.consume_public_events() == []

    # Opponent secret draw (is_pub=0) MUST NOT populate opp_known_hand_counts
    parse_game_msg_decision(MSG_DRAW, bytes([1, 1]) + struct.pack("<I", 99999991), st)
    assert st.opp_known_hand_counts == {}

    # MSG_CONFIRM_CARDS (31): confirm opponent hand card Ash Blossom at seq=1
    conf_body = bytes([0, 0, 1]) + struct.pack("<IBBB", 14558127, 1, LOCATION_HAND, 1)
    parse_game_msg_decision(MSG_CONFIRM_CARDS, conf_body, st)
    assert st.opp_known_hand_counts == {14558127: 1} and st.opp_known_hand_by_seq == {1: 14558127}

    # MSG_MOVE (50): opponent recovers Maxx "C" from GRAVE to HAND (seq=2)
    mv_rec = struct.pack("<IBBBBBBBBI", 23434538, 1, LOCATION_GRAVE, 0, POS_FACEUP_ATTACK, 1, LOCATION_HAND, 2, POS_FACEDOWN_DEFENSE, 0)
    parse_game_msg_decision(MSG_MOVE, mv_rec, st)
    assert st.opp_known_hand_counts == {14558127: 1, 23434538: 1}

    # MSG_SHUFFLE_HAND (33): clears seq index, preserves multiset counts, NEVER leaks packet codes
    shuf_body = bytes([1, 3]) + struct.pack("<III", 14558127, 23434538, 99999991)
    parse_game_msg_decision(MSG_SHUFFLE_HAND, shuf_body, st)
    assert st.opp_known_hand_by_seq == {}
    assert st.opp_known_hand_counts == {14558127: 1, 23434538: 1}

    # Face-down set from hand MUST NOT deduct opp_known_hand_counts and MUST NOT leak card code
    mv_set = struct.pack("<IBBBBBBBBI", 14558127, 1, LOCATION_HAND, 0, POS_FACEDOWN_DEFENSE, 1, LOCATION_SZONE, 0, POS_FACEDOWN_DEFENSE, 0)
    parse_game_msg_decision(MSG_MOVE, mv_set, st)
    assert st.opp_known_hand_counts == {14558127: 1, 23434538: 1}

    # Opponent publicly moves Ash Blossom from HAND to GRAVE -> deducts 1
    mv_play = struct.pack("<IBBBBBBBBI", 14558127, 1, LOCATION_HAND, 0, POS_FACEDOWN_DEFENSE, 1, LOCATION_GRAVE, 0, POS_FACEUP_ATTACK, 0)
    parse_game_msg_decision(MSG_MOVE, mv_play, st)
    assert st.opp_known_hand_counts == {23434538: 1}

    # Extra deduction must never go negative
    st.consume_opp_known_hand(14558127)
    assert 14558127 not in st.opp_known_hand_counts

    # Events check: contains confirm, recover, face-down set (without leaking card name), send to grave
    parse_game_msg_decision(MSG_NEW_TURN, bytes([1]), st)
    parse_game_msg_decision(MSG_SUMMONING, struct.pack("<II", 89631139, 1 | (LOCATION_MZONE << 8) | (0 << 16) | (POS_FACEUP_ATTACK << 24)), st)
    parse_game_msg_decision(MSG_DAMAGE, bytes([0]) + struct.pack("<I", 1200), st)
    evs = st.consume_public_events(limit=20)
    assert any("展示/检索" in e and "灰流丽" in e for e in evs), evs
    assert any("回收" in e and "增殖的G" in e for e in evs), evs
    assert any("盖放1张魔陷" in e and "灰流丽" not in e for e in evs), evs
    assert any("灰流丽" in e and "送墓" in e for e in evs), evs
    assert any("T1 对方回合开始" in e for e in evs), evs
    assert any("通召 青眼白龙" in e for e in evs), evs
    assert any("我方受到1200点伤害" in e for e in evs), evs
    assert st.consume_public_events() == []
    return {"m20_tracking_ok": True, "events_verified": len(evs)}


def _unit_test_m20_phase3a(harness_path: str, model_path: str) -> Dict[str, Any]:
    """Phase 3A tests: summon counter, tactical alerts, TurnPlan/prefix-cache, smart escalation, !depth, deep 2-pass."""
    dsh = _import_deepseek_harness()

    # 1. Verify common.h summon message numbers and my_turn_summon_count accumulation/reset
    assert MSG_SUMMONING == 60 and MSG_SPSUMMONING == 62 and MSG_FLIPSUMMONING == 64
    st = FoWBoardState(0)
    st.set_card_names({89631139: "青眼白龙", 14558127: "灰流丽", 98000107: "灵征龙"})
    parse_game_msg_decision(MSG_START, bytes([0, 5]) + struct.pack("<iiHHHH", 8000, 3000, 40, 15, 40, 15), st)
    assert st.my_turn_summon_count == 0
    parse_game_msg_decision(MSG_NEW_TURN, bytes([0]), st)
    parse_game_msg_decision(MSG_NEW_PHASE, struct.pack("<H", 0x04), st)
    st.turn_player = 0
    # Own summon, sp summon, flip summon -> 3
    for mid in (MSG_SUMMONING, MSG_SPSUMMONING, MSG_FLIPSUMMONING):
        parse_game_msg_decision(mid, struct.pack("<II", 89631139, 0 | (LOCATION_MZONE << 8) | (0 << 16) | (POS_FACEUP_ATTACK << 24)), st)
    # Opponent summon must NOT increment my_turn_summon_count
    parse_game_msg_decision(MSG_SPSUMMONING, struct.pack("<II", 89631139, 1 | (LOCATION_MZONE << 8) | (0 << 16) | (POS_FACEUP_ATTACK << 24)), st)
    assert st.my_turn_summon_count == 3, st.my_turn_summon_count

    # 2. Tactical alerts: anti-Nibiru, lethal radar, opp_chain_window eat-handtrap tag
    st.set_card(0, LOCATION_MZONE, 0, POS_FACEUP_ATTACK, 89631139, attack=3000, defense=2500)
    st.set_card(1, LOCATION_HAND, 0, POS_FACEDOWN_DEFENSE, 0)
    dec_idle = {
        "decision_type": "IdleCmd",
        "player": 0,
        "legal_actions": [
            {
                "action_id": 0,
                "category": "activate",
                "card_code": 98000107,
                "location": LOCATION_HAND,
                "sequence": 0,
                "target_controller": 0,
                "outcome_diff": {"opp_chain_window": True, "my_hand_delta": -1},
            },
            {
                "action_id": 1,
                "category": "summon",
                "card_code": 89631139,
                "location": LOCATION_HAND,
                "sequence": 1,
                "target_controller": 0,
            },
            {"action_id": 2, "category": "to_bp", "card_code": 0},
        ],
    }
    store = dsh.CardTextStore()
    sess = dsh.StatefulDuelSession()
    sess.reset(deck_name="灵征龙测试", main_codes=[98000107, 89631139], extra_codes=[], deck_memo_text="【测试备忘】固定前缀", card_store=store)
    frozen_sys = sess.build_system_prompt()
    _, u1, _, _ = dsh.build_action_prompt_with_meta(st, dec_idle, store, system_prompt_override=frozen_sys)
    assert "[战术预警] 本回合已召唤 3 次" in u1 and "尼比鲁" in u1, u1
    assert "[斩杀雷达] 己方场攻总和 3000 >= 对手 LP 3000" in u1, u1
    assert "[对手有连锁窗口/可能吃坑]" in u1, u1

    # Turn change resets summon counter
    parse_game_msg_decision(MSG_NEW_TURN, bytes([1]), st)
    assert st.my_turn_summon_count == 0
    # Turn 1 back to own main for TurnPlan & deep tests
    parse_game_msg_decision(MSG_NEW_TURN, bytes([0]), st)
    parse_game_msg_decision(MSG_NEW_PHASE, struct.pack("<H", 0x04), st)
    st.turn_player = 0

    # 3. TurnPlan anchoring, cross-turn clearing, truncation <= 140, and byte-identical static system prefix
    long_plan = "展开目标：" + ("先出苍穹律防陨并保留墓地补点" * 10)
    calls: List[Dict[str, Any]] = []

    class _MockClient:
        model = "deepseek-flash"
        timeout_s = 25.0
        is_configured = True

        def __init__(self, mode: str = "normal") -> None:
            self.mode = mode

        def chat_messages_json(self, messages, max_tokens=1024, temperature=0.2, thinking_type="enabled", reasoning_effort="low", timeout_override=25.0):
            calls.append({"messages": messages, "max_tokens": max_tokens, "effort": reasoning_effort, "timeout": timeout_override})
            sys_c = str(messages[0]["content"]) if messages else ""
            if "展开规划师" in sys_c:
                if self.mode == "pass1_timeout":
                    raise TimeoutError("mock pass1 timeout")
                return {
                    "routes": [
                        {"name": "稳健防陨线", "starter": "灵征龙起手", "endboard": "苍穹律", "handtrap_plan": "被灰转墓地补点", "rollout_fix": "优先出康"},
                        {"name": "贪心展开线", "starter": "通召白龙", "endboard": "双怪站场", "handtrap_plan": "怕尼比鲁", "rollout_fix": "慎用"},
                    ],
                    "recommended_index": 0,
                    "summary": "稳健防陨线优于贪心线",
                }, {"latency_ms": 12.0}
            return {"action_index": 0, "reason": "按计划展开", "turn_plan": long_plan}, {"latency_ms": 18.0}

        def chat_json(self, sys_p, user_p, **kw):
            return self.chat_messages_json([{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}], **kw)

    cli_ok = _MockClient(mode="normal")
    adv1 = dsh.choose_action(st, dec_idle, store, cli_ok, think_level="smart", session=sess, depth_level="normal")
    assert adv1.get("think_effective") == "high", adv1
    assert len(sess.current_turn_plan["plan"]) == 140
    assert calls[-1]["messages"][0]["content"] == frozen_sys
    assert calls[-1]["max_tokens"] == 4096

    # Next step in same turn must inject [本回合战术板] at top of dynamic user prompt, keeping system byte-identical
    adv2 = dsh.choose_action(st, dec_idle, store, cli_ok, think_level="smart", session=sess, depth_level="normal")
    last_user = calls[-1]["messages"][-1]["content"]
    assert last_user.startswith("[本回合战术板] "), last_user[:80]
    assert calls[-1]["messages"][0]["content"] == frozen_sys
    # Advance turn -> TurnPlan cleared
    st.turn_count += 1
    assert sess.get_turn_plan_text(st.turn_count) == ""
    assert sess.current_turn_plan is None

    # 4. smart tier tuned escalation check
    assert dsh.resolve_think_profile("smart", dec_idle, board=st)["tag"] == "high"
    dec_sel2 = {"decision_type": "SelectCard", "legal_actions": [{"action_id": 0, "category": "select"}, {"action_id": 1, "category": "select"}]}
    assert dsh.resolve_think_profile("smart", dec_sel2, board=st)["tag"] == "low"
    dec_sel4 = {"decision_type": "SelectCard", "legal_actions": [{"action_id": i, "category": "select"} for i in range(4)]}
    assert dsh.resolve_think_profile("smart", dec_sel4, board=st)["tag"] == "high"
    dec_ch = {"decision_type": "SelectChain", "legal_actions": [{"action_id": 0, "category": "chain", "card_code": 14558127}, {"action_id": 1, "category": "cancel"}]}
    st.current_chain = [{"code": 89631139, "controller": 1, "location": LOCATION_MZONE}]
    assert dsh.resolve_think_profile("smart", dec_ch, board=st)["tag"] == "low"
    st.current_chain = []
    dec_btl2 = {"decision_type": "BattleCmd", "legal_actions": [{"action_id": 0, "category": "attack"}, {"action_id": 1, "category": "to_m2"}]}
    assert dsh.resolve_think_profile("smart", dec_btl2, board=st)["tag"] == "low"  # lethal radar but < 3 candidates
    dec_btl3 = {"decision_type": "BattleCmd", "legal_actions": [{"action_id": 0, "category": "attack"}, {"action_id": 1, "category": "attack"}, {"action_id": 2, "category": "to_m2"}]}
    assert dsh.resolve_think_profile("smart", dec_btl3, board=st)["tag"] == "high"  # lethal radar AND >= 3 candidates
    # Non-critical decision stays low (2048)
    st.lp[1] = 8000
    dec_low = {"decision_type": "BattleCmd", "legal_actions": [{"action_id": 0, "category": "attack"}, {"action_id": 1, "category": "to_m2"}]}
    prof_low = dsh.resolve_think_profile("smart", dec_low, board=st)
    assert prof_low["tag"] == "low" and prof_low["max_tokens"] == 2048, prof_low

    # 5. deep mode 2-pass proposer-critic (isolated Pass 1) + timeout graceful fallback
    sess_deep = dsh.StatefulDuelSession()
    sess_deep.reset(deck_name="灵征龙深验", main_codes=[98000107], extra_codes=[], deck_memo_text="【深度】", card_store=store)
    deep_sys = sess_deep.build_system_prompt()
    calls.clear()
    adv_deep = dsh.choose_action(st, dec_idle, store, cli_ok, think_level="smart", session=sess_deep, depth_level="deep")
    assert adv_deep.get("deep_2pass") is True and adv_deep.get("deep_pass1_ok") is True, adv_deep
    assert len(calls) == 2, f"expected 2 LLM calls in deep 2-pass, got {len(calls)}"
    assert "DEEP-2PASS 验线参考" in calls[1]["messages"][-1]["content"]
    assert "稳健防陨线" in calls[1]["messages"][-1]["content"]
    assert calls[1]["messages"][0]["content"] == deep_sys
    # Pass 1 must NOT pollute session history (only 1 turn pair recorded)
    assert sess_deep.turn_pair_count() == 1
    assert "[DEEP-2PASS ok" in dsh.format_decision_log(st.turn_count, st.phase, adv_deep, dec_idle, store)

    # Pass 1 timeout falls back cleanly to single-pass decision
    calls.clear()
    cli_to = _MockClient(mode="pass1_timeout")
    adv_to = dsh.choose_action(st, dec_idle, store, cli_to, think_level="smart", session=sess_deep, depth_level="deep")
    assert adv_to.get("deep_2pass") is True and adv_to.get("deep_pass1_ok") is False, adv_to
    assert not adv_to.get("llm_fallback", False)
    assert "[DEEP-2PASS fallback" in dsh.format_decision_log(st.turn_count, st.phase, adv_to, dec_idle, store)

    # 6. !depth normal|deep room chat command switching
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)
    depth_replies: List[str] = []

    def _srv_depth() -> None:
        conn, _ = srv.accept()
        conn.settimeout(5.0)
        try:
            recv_frame(conn)
            recv_frame(conn)
            send_frame(conn, STOC_JOIN_GAME, b"\x00" * 16)
            send_frame(conn, STOC_TYPE_CHANGE, bytes([0x00]))
            recv_frame(conn)
            recv_frame(conn)
            send_frame(conn, STOC_CHAT, struct.pack("<H", 1) + "!depth deep".encode("utf-16-le") + b"\x00\x00")
            p, body = recv_frame(conn)
            assert p == CTOS_CHAT
            depth_replies.append(_decode_utf16_z(body))
            send_frame(conn, STOC_CHAT, struct.pack("<H", 1) + "!depth".encode("utf-16-le") + b"\x00\x00")
            p2, body2 = recv_frame(conn)
            assert p2 == CTOS_CHAT
            depth_replies.append(_decode_utf16_z(body2))
            # Self echo must be ignored
            send_frame(conn, STOC_CHAT, struct.pack("<H", 0) + "!depth normal".encode("utf-16-le") + b"\x00\x00")
            time.sleep(0.2)
        finally:
            conn.close()
            srv.close()

    t = threading.Thread(target=_srv_depth, daemon=True)
    t.start()
    cmd_q: "queue.Queue[Dict[str, Any]]" = queue.Queue()

    def _stop_d() -> None:
        time.sleep(0.8)
        cmd_q.put({"cmd": "quit"})

    threading.Thread(target=_stop_d, daemon=True).start()
    st_chat = run_bridge_client(
        host="127.0.0.1",
        port=port,
        name="DSH_DepthTest",
        room_pass="",
        deck_path="assets/decks/fire_king_p0.ydk",
        mode="auto",
        harness_path=harness_path,
        model_path=model_path,
        timeout_s=5.0,
        control_queue=cmd_q,
        backend="llm",
        think_level="smart",
        llm_depth="normal",
    )
    t.join(timeout=5.0)
    assert st_chat["llm_depth"] == "deep", st_chat
    assert any("deep" in r for r in depth_replies), depth_replies

    # 7. Hot-control set_depth=normal via control_queue & mid-duel STOC_CHAT !depth normal + status.json echo
    srv2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv2.bind(("127.0.0.1", 0))
    port2 = srv2.getsockname()[1]
    srv2.listen(1)
    mid_duel_replies: List[str] = []

    def _srv_mid_duel_depth() -> None:
        conn, _ = srv2.accept()
        conn.settimeout(5.0)
        try:
            recv_frame(conn)
            recv_frame(conn)
            send_frame(conn, STOC_JOIN_GAME, b"\x00" * 16)
            send_frame(conn, STOC_TYPE_CHANGE, bytes([0x00]))
            recv_frame(conn)
            recv_frame(conn)
            send_frame(conn, STOC_DUEL_START, b"")
            # Mid-duel !depth normal MUST be honored (NOT dropped by duel_started!)
            send_frame(conn, STOC_CHAT, struct.pack("<H", 1) + "!depth normal".encode("utf-16-le") + b"\x00\x00")
            p_md, b_md = recv_frame(conn)
            assert p_md == CTOS_CHAT
            mid_duel_replies.append(_decode_utf16_z(b_md))
            # Also switch back to deep via chat so we can verify control_queue set_depth=normal overrides it
            send_frame(conn, STOC_CHAT, struct.pack("<H", 1) + "!depth deep".encode("utf-16-le") + b"\x00\x00")
            p_md2, b_md2 = recv_frame(conn)
            assert p_md2 == CTOS_CHAT
            mid_duel_replies.append(_decode_utf16_z(b_md2))
            time.sleep(0.6)
        finally:
            conn.close()
            srv2.close()

    with tempfile.TemporaryDirectory(prefix="ygo_depth_hot_") as td_h:
        st_file = Path(td_h) / "status.json"
        t2 = threading.Thread(target=_srv_mid_duel_depth, daemon=True)
        t2.start()
        cmd_q2: "queue.Queue[Dict[str, Any]]" = queue.Queue()

        def _drive_hot() -> None:
            time.sleep(0.35)
            cmd_q2.put({"cmd": "set_depth", "value": "normal"})
            cmd_q2.put({"cmd": "set_think", "value": "off"})
            cmd_q2.put({"cmd": "set_route", "value": "hybrid"})
            time.sleep(0.2)
            cmd_q2.put({"cmd": "quit"})

        threading.Thread(target=_drive_hot, daemon=True).start()
        st_hot = run_bridge_client(
            host="127.0.0.1",
            port=port2,
            name="DSH_HotDepthTest",
            room_pass="",
            deck_path="assets/decks/fire_king_p0.ydk",
            mode="auto",
            harness_path=harness_path,
            model_path=model_path,
            status_file=str(st_file),
            timeout_s=5.0,
            control_queue=cmd_q2,
            backend="llm",
            think_level="smart",
            llm_depth="deep",
        )
        t2.join(timeout=5.0)
        assert st_hot["llm_depth"] == "normal", st_hot
        assert st_hot["think_level"] == "off", st_hot
        assert st_hot["llm_route"] == "hybrid", st_hot
        assert any("normal" in r for r in mid_duel_replies), mid_duel_replies
        assert st_file.is_file()
        st_disk = json.loads(st_file.read_text(encoding="utf-8"))
        assert st_disk["llm_depth"] == "normal" and st_disk["think_level"] == "off" and st_disk["llm_route"] == "hybrid", st_disk
        # Confirm switched depth=normal no longer triggers DEEP-2PASS
        calls.clear()
        adv_norm = dsh.choose_action(st, dec_idle, store, cli_ok, think_level=st_hot["think_level"], session=sess_deep, depth_level=st_hot["llm_depth"])
        assert not adv_norm.get("deep_2pass") and len(calls) == 1, (adv_norm, len(calls))

    return {
        "phase3a_ok": True,
        "summon_msgs": {"summoning": MSG_SUMMONING, "spsummoning": MSG_SPSUMMONING, "flipsummoning": MSG_FLIPSUMMONING},
        "turn_plan_prefix_cache_ok": True,
        "smart_4class_escalation_ok": True,
        "deep_2pass_and_timeout_fallback_ok": True,
        "depth_chat_ok": True,
        "depth_hot_control_and_mid_duel_ok": True,
        "depth_replies": depth_replies,
        "mid_duel_replies": mid_duel_replies,
    }


def run_self_test(harness_path: str, model_path: str) -> int:
    parser_rep = _unit_test_msg_parsers()
    m20_rep = _unit_test_m20_tracking()
    battle_guard_rep = _unit_test_battle_guard()
    persona_rep = _unit_test_persona_and_delay(harness_path, model_path)
    with tempfile.TemporaryDirectory(prefix="ygo_tcp_selftest_") as td:
        td_path = Path(td)
        auto_rep = _run_mock_server_session("auto", harness_path, model_path, td_path)
        copilot_rep = _run_mock_server_session("copilot", harness_path, model_path, td_path)
        # Verify copilot mode with heavy human-delay persona (tryhard) NEVER blocks and sends 0 CTOS_RESPONSE
        copilot_tryhard_rep = _run_mock_server_session(
            "copilot", harness_path, model_path, td_path, persona="tryhard", no_human_delay=False
        )
        assert copilot_tryhard_rep["ctos_response_count"] == 0, "copilot+tryhard MUST send 0 CTOS_RESPONSE"
        assert copilot_tryhard_rep["last_model_mode"] in ("neural_search", "fallback:fallback"), copilot_tryhard_rep
        reconn_retry_rep = _run_mock_server_session(
            "auto",
            harness_path,
            model_path,
            td_path,
            inject_vererror=True,
            inject_retry=True,
            target_version=0x1362,
            test_lobby_autostart=True,
        )
        obs_rep = _run_mock_server_session(
            "copilot", harness_path, model_path, td_path, observer=True
        )
        hot_rep = _run_mock_hot_control_and_recording(harness_path, model_path, td_path)
    think_chat_rep = _unit_test_dsh_think_chat(harness_path, model_path)
    route_chat_rep = _unit_test_dsh_route_chat_and_hybrid(harness_path, model_path)
    phase3a_rep = _unit_test_m20_phase3a(harness_path, model_path)
    report = {
        "self_test": "PASS",
        "parsers": parser_rep,
        "m20_tracking": m20_rep,
        "battle_guard": battle_guard_rep,
        "persona": persona_rep,
        "auto": auto_rep,
        "copilot": copilot_rep,
        "copilot_tryhard_zero_resp": copilot_tryhard_rep,
        "copilot_observer": obs_rep,
        "vererror_0x1362_lobby_and_retry": reconn_retry_rep,
        "hot_control_and_recording": hot_rep,
        "dsh_think_chat": think_chat_rep,
        "dsh_route_chat_and_hybrid": route_chat_rep,
        "m20_phase3a": phase3a_rep,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Standard YGOPro / MDPro3 TCP bridge client.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7911)
    parser.add_argument("--name", type=str, default="YGO_AI")
    parser.add_argument("--pass", dest="room_pass", type=str, default="")
    parser.add_argument("--deck", type=str, default="")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--harness", type=str, default="build/headless_harness.exe")
    parser.add_argument("--cdb", type=str, default=DEFAULT_CDB_PATH)
    parser.add_argument("--extra-script-dir", type=str, default="", help="Optional extra/DIY Lua script directory")
    parser.add_argument("--card-ir", type=str, default="", help="Optional merged Card-IR JSON path")
    parser.add_argument("--diy-packs", type=str, default="", help="M18: verified DIY pack names (comma-separated or 'all')")
    parser.add_argument("--diy-root", type=str, default="data/diy", help="M18: DIY workspace root directory")
    parser.add_argument("--version", type=parse_version_int, default=DEFAULT_CLIENT_VERSION)
    parser.add_argument("--mode", choices=["auto", "copilot", "mcp_gated"], default="copilot")
    parser.add_argument("--advice-out", type=str, default="")
    parser.add_argument("--status-file", type=str, default="")
    parser.add_argument("--decision-snapshot-file", type=str, default="", help="Optional atomic JSON decision snapshot file for mcp_gated / external agents")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--observer", action="store_true", help="Send CTOS_HS_TOOBSERVER in copilot mode")
    parser.add_argument("--no-auto-start", action="store_true", help="Do not send CTOS_HS_START automatically when host")
    parser.add_argument("--hand-choice", choices=["random", "rock", "paper", "scissors"], default="random", help="RPS opening choice")
    parser.add_argument("--turn-order", choices=["auto", "first", "second"], default="auto", help="Turn order choice when winning RPS")
    parser.add_argument("--trace-file", type=str, default="", help="Optional JSONL wire trace log path")
    parser.add_argument("--record-dir", type=str, default="", help="Optional directory for dual-track .yrp + .advice.jsonl + .summary.json recording")
    parser.add_argument("--control-stdin", action="store_true", help="Enable non-blocking JSON line control commands on stdin")
    parser.add_argument(
        "--persona",
        choices=list(PERSONA_ORDER),
        default="instant",
        help="Human-like persona / difficulty tier (default: instant)",
    )
    parser.add_argument(
        "--agent-mode",
        choices=["onnx_pv", "neural_search"],
        default=None,
        help="Optional override for advisor agent mode",
    )
    parser.add_argument("--search-budget", type=int, default=None, help="Optional override for NeuralSearch budget")
    parser.add_argument("--search-max-ms", type=float, default=None, help="Optional override for NeuralSearch max ms")
    parser.add_argument(
        "--shadow-lookahead",
        dest="shadow_lookahead",
        action="store_true",
        default=None,
        help="Enable M15 shadow ygopro-core lookahead on macro IdleCmd/BattleCmd (default: preset)",
    )
    parser.add_argument(
        "--no-shadow-lookahead",
        dest="shadow_lookahead",
        action="store_false",
        help="Disable M15 shadow ygopro-core lookahead even on serious/tryhard presets",
    )
    parser.add_argument(
        "--shadow-max-ms",
        type=float,
        default=None,
        help="Optional override for M15 shadow lookahead budget in ms (50.0~2000.0)",
    )
    parser.add_argument(
        "--no-human-delay",
        action="store_true",
        default=False,
        help="Disable human-like thinking delay even on non-instant personas",
    )
    parser.add_argument(
        "--battle-guard",
        dest="battle_guard",
        action="store_true",
        default=True,
        help="Enable inference-side FoW-safe BattleCmd anti-suicide guard (default: on)",
    )
    parser.add_argument(
        "--no-battle-guard",
        dest="battle_guard",
        action="store_false",
        help="Disable inference-side BattleCmd anti-suicide guard",
    )
    parser.add_argument(
        "--backend",
        choices=["nn", "llm"],
        default="nn",
        help="Decision backend: nn (default ONNX/MCTS) or llm (DeepSeek Harness)",
    )
    parser.add_argument("--llm-model", type=str, default="deepseek-flash", help="DeepSeek model name")
    parser.add_argument(
        "--think-level",
        choices=["off", "low", "smart", "high", "max"],
        default="smart",
        help="DeepSeek V4.1-Flash thinking intensity (default: smart)",
    )
    parser.add_argument("--llm-base-url", type=str, default="https://api.deepseek.com/v1", help="DeepSeek API base URL")
    parser.add_argument("--llm-timeout", type=float, default=25.0, help="DeepSeek API timeout seconds")
    parser.add_argument("--deck-pool-dir", type=str, default="", help="Deck pool dirs separated by ';'")
    parser.add_argument(
        "--auto-redeck-after-duel",
        action="store_true",
        default=False,
        help="Stay in room and auto swap deck after each duel ends",
    )
    parser.add_argument(
        "--no-llm-fast-filter",
        action="store_true",
        default=False,
        help="Disable DSH v2 low-value prompt fast filter (SelectPosition / pass_chain)",
    )
    parser.add_argument(
        "--deck-memory",
        type=str,
        default="data/dsh_deck_memory.json",
        help="Path to DSH v2 deck strategy memo JSON",
    )
    parser.add_argument(
        "--stateless-llm",
        action="store_true",
        default=False,
        help="Disable M20 StatefulDuelSession (revert to stateless single-turn LLM prompts)",
    )
    parser.add_argument(
        "--post-duel-reflect",
        action="store_true",
        default=False,
        help="Run 1 lightweight post-duel reflection appended to data/replays/dsh_reflections.jsonl",
    )
    parser.add_argument(
        "--llm-shadow-lookahead",
        dest="llm_shadow_lookahead",
        action="store_true",
        default=True,
        help="Enable M20 1-ply ocgcore outcome_diff lookahead on macro IdleCmd/BattleCmd in LLM mode (default: on)",
    )
    parser.add_argument(
        "--no-llm-shadow-lookahead",
        dest="llm_shadow_lookahead",
        action="store_false",
        help="Disable M20 1-ply ocgcore outcome_diff lookahead in LLM mode",
    )
    parser.add_argument(
        "--llm-route",
        choices=["llm", "hybrid"],
        default="llm",
        help="Decision routing in LLM mode: llm (default, always DeepSeek) or hybrid (conservative M19 fast path)",
    )
    parser.add_argument(
        "--llm-lookahead-ms",
        type=float,
        default=600.0,
        help="Local harness search/shadow budget in ms for M20 combo rollout in LLM mode (default: 600.0)",
    )
    parser.add_argument(
        "--llm-depth",
        choices=["normal", "deep"],
        default="normal",
        help="LLM decision verification depth: normal (default) or deep (widened shadow + 2-pass main-phase forks)",
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test(args.harness, args.model)

    st = run_bridge_client(
        host=args.host,
        port=args.port,
        name=args.name,
        room_pass=args.room_pass,
        deck_path=args.deck,
        mode=args.mode,
        harness_path=args.harness,
        model_path=args.model,
        advice_out=args.advice_out,
        status_file=args.status_file,
        top_k=args.top_k,
        timeout_s=args.timeout,
        version=args.version,
        cdb_path=args.cdb,
        observer=bool(args.observer),
        auto_start=not bool(args.no_auto_start),
        trace_file=args.trace_file,
        hand_choice=args.hand_choice,
        turn_order=args.turn_order,
        record_dir=args.record_dir,
        control_stdin=bool(args.control_stdin),
        extra_script_dir=args.extra_script_dir,
        card_ir=args.card_ir,
        diy_packs=args.diy_packs,
        diy_root=args.diy_root,
        battle_guard=bool(args.battle_guard),
        persona=args.persona,
        agent_mode=args.agent_mode,
        search_budget=args.search_budget,
        search_max_ms=args.search_max_ms,
        no_human_delay=bool(args.no_human_delay),
        shadow_lookahead=args.shadow_lookahead,
        shadow_max_ms=args.shadow_max_ms,
        backend=args.backend,
        llm_model=args.llm_model,
        llm_base_url=args.llm_base_url,
        llm_timeout=args.llm_timeout,
        deck_pool_dir=args.deck_pool_dir,
        auto_redeck_after_duel=bool(args.auto_redeck_after_duel),
        llm_fast_filter=not bool(args.no_llm_fast_filter),
        deck_memory_path=args.deck_memory,
        think_level=args.think_level,
        stateless_llm=bool(args.stateless_llm),
        post_duel_reflect=bool(args.post_duel_reflect),
        llm_shadow_lookahead=bool(args.llm_shadow_lookahead),
        llm_route=str(args.llm_route),
        llm_lookahead_ms=float(args.llm_lookahead_ms),
        llm_depth=str(args.llm_depth),
        decision_snapshot_file=args.decision_snapshot_file,
    )
    print(json.dumps(st, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
