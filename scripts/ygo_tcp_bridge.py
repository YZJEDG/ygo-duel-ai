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
import itertools
import json
import secrets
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
CTOS_HS_READY = 0x22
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
MSG_NEW_TURN = 40
MSG_NEW_PHASE = 41
MSG_MOVE = 50
MSG_POS_CHANGE = 53
MSG_SET = 54
MSG_CHAINING = 70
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

# RPS wire value mapping matching existing bridge/tcp_host convention
HAND_CHOICE_MAP = {"rock": 1, "scissors": 2, "paper": 3}

DEFAULT_CLIENT_VERSION = 0x1360
DEFAULT_MODEL_PATH = "data/selfplay/m95_teacher_4m/models/champion.onnx"
DEFAULT_CDB_PATH = "assets/cards.cdb"
STAPLE_ANNOUNCE_CODES = (14558127, 23434538, 10045474, 89631139, 46986414, 24224830, 65681983, 73642296)


def parse_version_int(value: str) -> int:
    return int(value.strip(), 0)


def load_card_names(cdb_path: str) -> Dict[int, str]:
    """Load read-only card code -> localized name mapping from assets/cards.cdb."""
    if not cdb_path:
        return {}
    p = Path(cdb_path)
    if not p.exists():
        return {}
    conn: Optional[sqlite3.Connection] = None
    try:
        uri = f"file:{quote(p.resolve().as_posix(), safe=':/')}?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        except sqlite3.Error:
            conn = sqlite3.connect(str(p), timeout=2.0)
        cur = conn.execute("SELECT id, name FROM texts")
        return {int(row[0]): str(row[1]) for row in cur.fetchall() if row[0] is not None and row[1] is not None}
    except Exception:
        return {}
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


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
        self.winner: Optional[int] = None
        self.win_reason: Optional[int] = None
        self.is_observer: bool = False

    def set_deck_codes(self, main_codes: List[int], extra_codes: Optional[List[int]] = None) -> None:
        self.my_deck_init_codes = sorted(int(c) for c in main_codes if int(c) > 0)
        self.my_deck_multiset = list(self.my_deck_init_codes)
        self.my_extra_init_codes = [int(c) for c in (extra_codes or []) if int(c) > 0]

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
        return {
            "perspective_player": self.perspective_player,
            "turn_player": self.turn_player,
            "turn_count": self.turn_count,
            "phase": self.phase,
            "lp": list(self.lp),
            "my_deck_multiset": list(self.my_deck_multiset),
            "my_deck_sorted": True,
            "opp_deck_count": int(self.deck_counts[opp]),
            "field_cards": list(self.zones.values()),
            "current_chain": list(self.current_chain),
            "active_locks": [],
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
        state.init_deck_for_duel()
        return None

    if msg_id == MSG_WIN:
        if r.remaining() >= 2:
            state.winner = r.read_u8()
            state.win_reason = r.read_u8()
        return None

    if msg_id == MSG_NEW_TURN:
        if r.remaining() >= 1:
            state.turn_player = r.read_u8() & 1
            state.turn_count += 1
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
        return None

    if msg_id == MSG_RECOVER:
        if r.remaining() >= 5:
            p = r.read_u8() & 1
            val = r.read_u32()
            state.lp[p] = state.lp[p] + int(val)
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

    if msg_id == MSG_MOVE:
        if r.remaining() >= 16:
            code = r.read_u32()
            p_con = r.read_u8() & 1
            p_loc = r.read_u8()
            p_seq = r.read_u8()
            _p_pos = r.read_u8()
            n_con = r.read_u8() & 1
            n_loc = r.read_u8()
            n_seq = r.read_u8()
            n_pos = r.read_u8()
            p_is_overlay = (p_loc & LOCATION_OVERLAY) != 0
            n_is_overlay = (n_loc & LOCATION_OVERLAY) != 0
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
            state.push_history(trig_con, 0, code, chain_depth=chain_cnt)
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

        def _add_b(cat: str, code: int, desc: int, loc: int, seq: int, resp_i: int) -> None:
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
            _add_b("attack", code, 0, loc, seq, (i << 16) | 1)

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
        if msg_id == MSG_SELECT_EFFECTYN and r.remaining() >= 4:
            code = r.read_u32()
        actions = [
            {"action_id": 0, "category": "yes", "card_code": int(code), "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": 1},
            {"action_id": 1, "category": "no", "card_code": int(code), "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": 0},
        ]
        return {
            "msg_id": msg_id,
            "decision_type": "SelectEffectYN" if msg_id == MSG_SELECT_EFFECTYN else "SelectYesNo",
            "player": player,
            "cancelable": False,
            "legal_actions": actions,
            "raw_responses": [struct.pack("<I", 1), struct.pack("<I", 0)],
        }

    if msg_id == MSG_SELECT_OPTION:
        player = r.read_u8() & 1 if r.remaining() >= 1 else state.perspective_player
        cnt = max(1, r.read_u8() if r.remaining() >= 1 else 1)
        actions = [
            {"action_id": i, "category": "option", "card_code": 0, "desc_id": i, "location": 0, "sequence": i, "raw_responsei": i}
            for i in range(cnt)
        ]
        return {
            "msg_id": msg_id,
            "decision_type": "SelectOption",
            "player": player,
            "cancelable": False,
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
        _max_sel = r.read_u8() if r.remaining() >= 1 else min_sel
        cnt = r.read_u8() if r.remaining() >= 1 else 0
        codes: List[int] = []
        for _ in range(cnt):
            if r.remaining() < 8:
                break
            c = r.read_u32()
            con = r.read_u8() & 1
            loc = r.read_u8()
            _seq = r.read_u8()
            pos = r.read_u8()
            codes.append(0 if state._is_hidden(con, loc, pos) else int(c))
        real_cnt = len(codes)
        eff_min = min(max(1, min_sel), real_cnt) if real_cnt > 0 else 0
        actions = []
        raw_responses = []
        if real_cnt == 0:
            actions.append({"action_id": 0, "category": "cancel", "card_code": 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": -1})
            raw_responses.append(struct.pack("<i", -1))
        elif eff_min == 1:
            for i, c in enumerate(codes):
                actions.append({"action_id": len(actions), "category": "select_card", "card_code": c, "desc_id": 0, "location": 0, "sequence": i, "raw_responsei": 0})
                raw_responses.append(bytes([1, i]))
        else:
            seen_resp = set()
            for combo in itertools.combinations(range(real_cnt), eff_min):
                resp = bytes([eff_min]) + bytes(combo)
                if resp in seen_resp:
                    continue
                seen_resp.add(resp)
                actions.append({"action_id": len(actions), "category": "select_cards", "card_code": codes[combo[0]], "desc_id": 0, "location": 0, "sequence": combo[0], "raw_responsei": 0})
                raw_responses.append(resp)
                if len(actions) >= 8:
                    break
        if cancelable and real_cnt > 0:
            actions.append({"action_id": len(actions), "category": "cancel", "card_code": 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": -1})
            raw_responses.append(struct.pack("<i", -1))
        return {
            "msg_id": msg_id,
            "decision_type": "SelectCard",
            "player": player,
            "cancelable": cancelable,
            "legal_actions": actions,
            "raw_responses": raw_responses,
        }

    if msg_id == MSG_SELECT_TRIBUTE:
        player = r.read_u8() & 1 if r.remaining() >= 1 else state.perspective_player
        cancelable = bool(r.read_u8()) if r.remaining() >= 1 else False
        min_sel = r.read_u8() if r.remaining() >= 1 else 1
        _max_sel = r.read_u8() if r.remaining() >= 1 else min_sel
        cnt = r.read_u8() if r.remaining() >= 1 else 0
        codes = []
        weights: List[int] = []
        for _ in range(cnt):
            if r.remaining() < 8:
                break
            c = r.read_u32()
            con = r.read_u8() & 1
            loc = r.read_u8()
            _seq = r.read_u8()
            rp = r.read_u8()
            codes.append(0 if (con != state.perspective_player and loc == LOCATION_HAND) else int(c))
            weights.append(max(1, rp & 0xFF))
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
        actions.append({"action_id": 0, "category": "select_tribute", "card_code": codes[fwd[0]] if fwd else 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": 0})
        raw_responses.append(fwd_resp)
        rev = _greedy_pick(list(reversed(range(real_cnt))))
        rev_resp = bytes([len(rev)]) + bytes(rev)
        if rev_resp != fwd_resp:
            actions.append({"action_id": len(actions), "category": "select_tribute", "card_code": codes[rev[0]] if rev else 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": 0})
            raw_responses.append(rev_resp)
        if cancelable:
            actions.append({"action_id": len(actions), "category": "cancel", "card_code": 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": -1})
            raw_responses.append(struct.pack("<i", -1))
        return {
            "msg_id": msg_id,
            "decision_type": "SelectTribute",
            "player": player,
            "cancelable": cancelable,
            "legal_actions": actions,
            "raw_responses": raw_responses,
        }

    if msg_id == MSG_SELECT_UNSELECT_CARD:
        if r.remaining() < 6:
            return None
        player = r.read_u8() & 1
        finishable = bool(r.read_u8())
        cancelable = bool(r.read_u8())
        _min_sel = r.read_u8()
        _max_sel = r.read_u8()
        sel_count = r.read_u8()
        sel_codes: List[int] = []
        for _ in range(sel_count):
            if r.remaining() < 8:
                break
            c = r.read_u32()
            con = r.read_u8() & 1
            loc = r.read_u8()
            _seq = r.read_u8()
            pos = r.read_u8()
            sel_codes.append(0 if state._is_hidden(con, loc, pos) else int(c))
        if r.remaining() >= 1:
            unsel_count = r.read_u8()
            r.skip(8 * unsel_count)
        actions = []
        raw_responses = []
        for i, c in enumerate(sel_codes):
            actions.append({"action_id": len(actions), "category": "select_card", "card_code": c, "desc_id": 0, "location": 0, "sequence": i, "raw_responsei": 0})
            raw_responses.append(bytes([1, i]))
        if finishable or cancelable or not actions:
            actions.append({"action_id": len(actions), "category": "finish", "card_code": 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": -1})
            raw_responses.append(struct.pack("<i", -1))
        return {
            "msg_id": msg_id,
            "decision_type": "SelectUnselectCard",
            "player": player,
            "cancelable": finishable or cancelable,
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
        must_cnt = r.read_u8()
        rem = int(acc)
        for _ in range(must_cnt):
            if r.remaining() < 11:
                break
            r.skip(7)
            sp = r.read_u32()
            rem -= int(sp & 0xFFFF)
        sel_cnt = r.read_u8() if r.remaining() >= 1 else 0
        params: List[Tuple[int, int]] = []
        for _ in range(sel_cnt):
            if r.remaining() < 11:
                break
            r.skip(7)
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
    ) -> None:
        self.harness_path = Path(harness_path)
        self.model_path = Path(model_path) if model_path else Path(DEFAULT_MODEL_PATH)
        self.top_k = max(1, int(top_k))
        self._proc: Optional[subprocess.Popen[str]] = None
        self.latencies_ms: List[float] = []
        self.restarts: int = 0

    def _start(self) -> bool:
        if not (self.harness_path.exists() and self.model_path.exists()):
            return False
        if self._proc is not None and self._proc.poll() is None:
            return True
        self._proc = subprocess.Popen(
            [
                str(self.harness_path),
                "--advise-stdio",
                "--p0-onnx-model", str(self.model_path),
                "--top-k", str(self.top_k),
            ],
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

    def advise(self, state: FoWBoardState, decision: Dict[str, Any]) -> Dict[str, Any]:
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
            "state": state.export_state_json(),
            "legal_actions": actions,
            "public_history": state.public_history,
            "top_k": self.top_k,
        }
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


def _write_json_atomic(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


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
) -> Dict[str, Any]:
    if mode not in ("auto", "copilot"):
        raise ValueError(f"Unsupported mode: {mode}")

    advisor = HarnessAdvisor(harness_path=harness_path, model_path=model_path, top_k=top_k)
    card_names = load_card_names(cdb_path)
    board = FoWBoardState(0)
    main_codes, extra_codes, side = parse_ydk_split(deck_path)
    main_extra = main_codes + extra_codes
    board.set_deck_codes(main_codes, extra_codes)
    advice_fp = None
    if advice_out:
        ap = Path(advice_out)
        ap.parent.mkdir(parents=True, exist_ok=True)
        advice_fp = ap.open("a", encoding="utf-8")
    trace_fp = None
    if trace_file:
        tp = Path(trace_file)
        tp.parent.mkdir(parents=True, exist_ok=True)
        trace_fp = tp.open("a", encoding="utf-8")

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

    status: Dict[str, Any] = {
        "mode": mode,
        "host": host,
        "port": port,
        "name": name,
        "connected": False,
        "negotiated_version": hex(current_version),
        "version_retried": False,
        "is_host": False,
        "is_observer": bool(observer and mode == "copilot"),
        "seat": None,
        "watchers": 0,
        "auto_start_sent": False,
        "last_error": "",
        "responses_sent": 0,
        "retries_seen": 0,
        "retries_recovered": 0,
        "empty_chains_shortcircuited": 0,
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
        "last_advice": None,
    }
    status_path = Path(status_file) if status_file else None

    def _emit_status() -> None:
        if advisor.latencies_ms:
            status["avg_advise_ms"] = round(sum(advisor.latencies_ms) / len(advisor.latencies_ms), 3)
            status["max_advise_ms"] = round(max(advisor.latencies_ms), 3)
        status["advisor_restarts"] = advisor.restarts
        if status_path:
            _write_json_atomic(status_path, status)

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

                while True:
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
                        if mode == "auto":
                            send_frame(sock, CTOS_UPDATE_DECK, build_update_deck_payload(main_extra, side))
                            send_frame(sock, CTOS_HS_READY)
                            ready_sent = True
                            if isinstance(status["seat"], int):
                                seat_ready[status["seat"]] = True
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
                                status["is_observer"] = True
                            if ready_sent and seat < 2:
                                seat_ready[seat] = True
                            _emit_status()
                    elif proto == STOC_HS_PLAYER_ENTER:
                        if len(payload) >= 41:
                            pname = _decode_utf16_z(payload[:40])
                            pos = payload[40] & 0x0F
                            lobby_players[pos] = pname
                            seat_ready.setdefault(pos, False)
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
                                mode == "auto"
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
                        if mode == "auto" and payload and (payload[0] & 1) == (board.perspective_player & 1):
                            send_frame(sock, CTOS_TIME_CONFIRM)
                            _trace("SEND", CTOS_TIME_CONFIRM, b"")
                    elif proto == STOC_REPLAY:
                        continue
                    elif proto == STOC_CHAT:
                        continue
                    elif proto == STOC_DUEL_START:
                        duel_started = True
                    elif proto == STOC_SELECT_HAND:
                        if mode == "auto":
                            chosen_hand = choose_hand_result(hand_choice)
                            status["chosen_hand"] = chosen_hand
                            send_frame(sock, CTOS_HAND_RESULT, bytes([chosen_hand]))
                    elif proto == STOC_SELECT_TP:
                        if mode == "auto":
                            chosen_tp = choose_turn_order(turn_order, deck_path, main_codes)
                            status["chosen_turn_order"] = chosen_tp
                            send_frame(sock, CTOS_TP_RESULT, bytes([chosen_tp]))
                    elif proto == STOC_DUEL_END:
                        break
                    elif proto == STOC_GAME_MSG:
                        if not payload:
                            continue
                        msg_id = payload[0]
                        msg_body = payload[1:]
                        if msg_id == MSG_RETRY:
                            status["retries_seen"] += 1
                            if mode == "auto":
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
                        status["turns"] = board.turn_count
                        if msg_id == MSG_WIN:
                            status["winner"] = board.winner
                            _emit_status()
                            break
                        if decision is not None:
                            if (
                                decision.get("decision_type") == "SelectChain"
                                and decision.get("chain_cnt", len(decision.get("legal_actions", []))) == 0
                                and bool(decision.get("cancelable", False))
                            ):
                                status["empty_chains_shortcircuited"] += 1
                                if mode == "auto":
                                    cancel_resp = struct.pack("<i", -1)
                                    last_decision_responses = [cancel_resp]
                                    retry_cursor = 0
                                    send_frame(sock, CTOS_RESPONSE, cancel_resp)
                                    _trace("SEND", CTOS_RESPONSE, cancel_resp, extra="SelectChain:empty_shortcircuit")
                                    status["responses_sent"] += 1
                                _emit_status()
                                continue

                            advice = advisor.advise(board, decision)
                            _enrich_candidate_names(advice, card_names)
                            rec_id = int(advice.get("recommended_action_id", 0))
                            advice_record = {
                                "ts": round(time.time(), 3),
                                "turn": board.turn_count,
                                "phase": board.phase,
                                "decision_type": decision.get("decision_type"),
                                "player": decision.get("player"),
                                "lp": list(board.lp),
                                "advice": advice,
                            }
                            status["advice_count"] += 1
                            status["last_advice"] = advice_record
                            if advice_fp:
                                advice_fp.write(json.dumps(advice_record, ensure_ascii=False) + "\n")
                                advice_fp.flush()
                            elif mode == "copilot":
                                print(json.dumps(advice_record, ensure_ascii=False), flush=True)
                            _emit_status()

                            if mode == "auto":
                                raw_resps = decision.get("raw_responses", [])
                                legal = decision.get("legal_actions", [])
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
                                send_frame(sock, CTOS_RESPONSE, last_decision_responses[0])
                                _trace("SEND", CTOS_RESPONSE, last_decision_responses[0], extra=str(decision.get("decision_type")))
                                status["responses_sent"] += 1
                                _emit_status()
                        else:
                            if msg_id in (10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 22, 23, 24, 25, 26, 132, 140, 141, 142, 143):
                                _trace("UNPARSED_DECISION", proto, payload)
            if not reconnect_with_version:
                break
    finally:
        status["connected"] = False
        _emit_status()
        advisor.close()
        if advice_fp:
            advice_fp.close()
        if trace_fp:
            trace_fp.close()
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

    # MSG_CHAINING(70) / MSG_CHAIN_END(74)
    ch_body = struct.pack("<IIBBBIB", 14558127, 0, 0, LOCATION_HAND, 0, 42, 1)
    parse_game_msg_decision(MSG_CHAINING, ch_body, st_dk)
    assert len(st_dk.current_chain) == 1
    assert st_dk.current_chain[0]["code"] == 14558127 and st_dk.current_chain[0]["chain_index"] == 1
    assert st_dk.current_chain[0]["triggering_player"] == 0 and st_dk.current_chain[0]["triggering_location"] == LOCATION_HAND
    parse_game_msg_decision(MSG_CHAIN_END, b"", st_dk)
    assert st_dk.current_chain == []

    # Empty MSG_SELECT_CHAIN(16) descriptor carries chain_cnt=0 and cancelable=True
    d_empty_chain = parse_game_msg_decision(MSG_SELECT_CHAIN, bytes([0, 0, 0]) + struct.pack("<II", 0, 0), st_dk)
    assert d_empty_chain is not None and d_empty_chain["chain_cnt"] == 0 and d_empty_chain["cancelable"] is True

    # RPS randomization & turn-order selection
    rps_samples = {choose_hand_result("random") for _ in range(60)}
    assert rps_samples.issubset({1, 2, 3}) and len(rps_samples) >= 2
    assert choose_hand_result("rock") == 1 and choose_hand_result("scissors") == 2 and choose_hand_result("paper") == 3
    assert choose_turn_order("auto", "assets/decks/tenpai_test.ydk", []) == 0
    assert choose_turn_order("auto", "assets/decks/my_deck.ydk", [39931513]) == 0
    assert choose_turn_order("auto", "assets/decks/fire_king_p0.ydk", [14558127]) == 1
    assert choose_turn_order("first", "assets/decks/tenpai_test.ydk", []) == 1
    assert choose_turn_order("second", "assets/decks/fire_king_p0.ydk", []) == 0

    return {"parsers_ok": True, "checked": 26}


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

    advice_file = tmp_dir / f"advice_{mode}_{int(inject_vererror)}_{int(inject_retry)}_{int(test_lobby_autostart)}_{int(observer)}.jsonl"
    status_file = tmp_dir / f"status_{mode}_{int(inject_vererror)}_{int(inject_retry)}_{int(test_lobby_autostart)}_{int(observer)}.json"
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
    )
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
        "ctos_response_count": len(resps),
        "advice_rows": len(advice_rows),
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


def run_self_test(harness_path: str, model_path: str) -> int:
    parser_rep = _unit_test_msg_parsers()
    with tempfile.TemporaryDirectory(prefix="ygo_tcp_selftest_") as td:
        td_path = Path(td)
        auto_rep = _run_mock_server_session("auto", harness_path, model_path, td_path)
        copilot_rep = _run_mock_server_session("copilot", harness_path, model_path, td_path)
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
    report = {
        "self_test": "PASS",
        "parsers": parser_rep,
        "auto": auto_rep,
        "copilot": copilot_rep,
        "copilot_observer": obs_rep,
        "vererror_0x1362_lobby_and_retry": reconn_retry_rep,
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
    parser.add_argument("--version", type=parse_version_int, default=DEFAULT_CLIENT_VERSION)
    parser.add_argument("--mode", choices=["auto", "copilot"], default="copilot")
    parser.add_argument("--advice-out", type=str, default="")
    parser.add_argument("--status-file", type=str, default="")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--observer", action="store_true", help="Send CTOS_HS_TOOBSERVER in copilot mode")
    parser.add_argument("--no-auto-start", action="store_true", help="Do not send CTOS_HS_START automatically when host")
    parser.add_argument("--hand-choice", choices=["random", "rock", "paper", "scissors"], default="random", help="RPS opening choice")
    parser.add_argument("--turn-order", choices=["auto", "first", "second"], default="auto", help="Turn order choice when winning RPS")
    parser.add_argument("--trace-file", type=str, default="", help="Optional JSONL wire trace log path")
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
    )
    print(json.dumps(st, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
