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
import itertools
import json
import socket
import sqlite3
import struct
import subprocess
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
CTOS_CHAT = 0x16
CTOS_HS_READY = 0x22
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
STOC_JOIN_GAME = 0x12
STOC_TYPE_CHANGE = 0x13
STOC_DUEL_START = 0x16
STOC_DUEL_END = 0x17
STOC_HS_PLAYER_ENTER = 0x20
STOC_HS_PLAYER_CHANGE = 0x21

ERRMSG_VERERROR = 4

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
POS_FACEUP_ATTACK = 0x01
POS_FACEDOWN_ATTACK = 0x02
POS_FACEUP_DEFENSE = 0x04
POS_FACEDOWN_DEFENSE = 0x08
POS_FACEUP = POS_FACEUP_ATTACK | POS_FACEUP_DEFENSE
POS_FACEDOWN = POS_FACEDOWN_ATTACK | POS_FACEDOWN_DEFENSE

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


def parse_ydk_codes(deck_path: str) -> Tuple[List[int], List[int]]:
    if not deck_path:
        return [], []
    p = Path(deck_path)
    if not p.exists():
        return [], []
    main_extra: List[int] = []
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
            if section in ("main", "extra"):
                main_extra.append(code)
            elif section == "side":
                side.append(code)
    return main_extra, side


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
        # Key: (controller, location, sequence) -> dict
        self.zones: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
        self.public_history: List[Dict[str, Any]] = []
        self.winner: Optional[int] = None
        self.win_reason: Optional[int] = None

    def _is_hidden(self, controller: int, location: int, position: int) -> bool:
        if controller == self.perspective_player:
            return False
        if location == LOCATION_HAND:
            return (position & POS_FACEUP) == 0
        if location in (LOCATION_MZONE, LOCATION_SZONE, LOCATION_REMOVED, LOCATION_EXTRA):
            return (position & POS_FACEDOWN) != 0
        return location == LOCATION_DECK

    def set_card(self, controller: int, location: int, sequence: int, position: int, code: int, attack: int = 0, defense: int = 0) -> None:
        if location == LOCATION_DECK:
            return
        hidden = self._is_hidden(controller, location, position)
        safe_code = 0 if hidden else int(code)
        self.zones[(controller & 1, location, sequence)] = {
            "code": safe_code,
            "controller": controller & 1,
            "location": location,
            "sequence": sequence,
            "position": position,
            "attack": 0 if hidden else int(attack),
            "defense": 0 if hidden else int(defense),
            "is_masked": bool(hidden),
            "is_negated": False,
            "active_flags": [],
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
            "opp_deck_count": int(self.deck_counts[opp]),
            "field_cards": list(self.zones.values()),
            "current_chain": [],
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

    if msg_id == MSG_MOVE:
        if r.remaining() >= 16:
            code = r.read_u32()
            p_con = r.read_u8()
            p_loc = r.read_u8()
            p_seq = r.read_u8()
            _p_pos = r.read_u8()
            n_con = r.read_u8()
            n_loc = r.read_u8()
            n_seq = r.read_u8()
            n_pos = r.read_u8()
            if p_loc != 0:
                state.remove_card(p_con, p_loc, p_seq)
            if n_loc != 0:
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

    if msg_id in (MSG_UPDATE_DATA, MSG_UPDATE_CARD):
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
                code = r.read_u32()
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
            code = r.read_u32()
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


def _extract_vererror_version(payload: bytes) -> int:
    if len(payload) >= 8:
        return int(struct.unpack_from("<I", payload, 4)[0])
    if len(payload) >= 5:
        return int(struct.unpack_from("<I", payload, 1)[0])
    if len(payload) >= 3:
        return int(struct.unpack_from("<H", payload, 1)[0])
    return 0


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
) -> Dict[str, Any]:
    if mode not in ("auto", "copilot"):
        raise ValueError(f"Unsupported mode: {mode}")

    advisor = HarnessAdvisor(harness_path=harness_path, model_path=model_path, top_k=top_k)
    card_names = load_card_names(cdb_path)
    board = FoWBoardState(0)
    main_extra, side = parse_ydk_codes(deck_path)
    advice_fp = None
    if advice_out:
        ap = Path(advice_out)
        ap.parent.mkdir(parents=True, exist_ok=True)
        advice_fp = ap.open("a", encoding="utf-8")

    current_version = int(version) & 0xFFFF
    version_retried = False
    last_decision_responses: List[bytes] = []
    retry_cursor = 0

    status: Dict[str, Any] = {
        "mode": mode,
        "host": host,
        "port": port,
        "name": name,
        "connected": False,
        "negotiated_version": hex(current_version),
        "version_retried": False,
        "responses_sent": 0,
        "retries_seen": 0,
        "retries_recovered": 0,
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
                    except (ConnectionError, EOFError, OSError):
                        break

                    if proto == STOC_ERROR_MSG:
                        err_msg = payload[0] if payload else 0
                        if err_msg == ERRMSG_VERERROR and not version_retried:
                            srv_ver = _extract_vererror_version(payload) & 0xFFFF
                            if srv_ver != 0 and srv_ver != current_version:
                                current_version = srv_ver
                                version_retried = True
                                status["version_retried"] = True
                                status["negotiated_version"] = hex(current_version)
                                reconnect_with_version = True
                                break
                        continue
                    if proto == STOC_JOIN_GAME:
                        if mode == "auto":
                            send_frame(sock, CTOS_UPDATE_DECK, build_update_deck_payload(main_extra, side))
                            send_frame(sock, CTOS_HS_READY)
                    elif proto == STOC_SELECT_HAND:
                        if mode == "auto":
                            send_frame(sock, CTOS_HAND_RESULT, bytes([2]))  # scissors
                    elif proto == STOC_SELECT_TP:
                        if mode == "auto":
                            send_frame(sock, CTOS_TP_RESULT, bytes([1]))  # go first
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
                        status["turns"] = board.turn_count
                        if msg_id == MSG_WIN:
                            status["winner"] = board.winner
                            _emit_status()
                            break
                        if decision is not None:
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
                                status["responses_sent"] += 1
                                _emit_status()
            if not reconnect_with_version:
                break
    finally:
        status["connected"] = False
        _emit_status()
        advisor.close()
        if advice_fp:
            advice_fp.close()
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

    return {"parsers_ok": True, "checked": 11}


def _run_mock_server_session(
    mode: str,
    harness_path: str,
    model_path: str,
    tmp_dir: Path,
    inject_vererror: bool = False,
    inject_retry: bool = False,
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
                    err_payload = struct.pack("<BBBB I", ERRMSG_VERERROR, 0, 0, 0, 0x1361)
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
                    assert got_ver == 0x1361, f"expected renegotiated version 0x1361, got {hex(got_ver)}"

                send_frame(conn, STOC_JOIN_GAME, struct.pack("<IIBBBB", 0, 0x5 << 16, 0, 0, 0, 0))

                if mode == "auto":
                    pu, bu = recv_frame(conn)
                    received_ctos.append((pu, bu))
                    pr, br = recv_frame(conn)
                    received_ctos.append((pr, br))
                    send_frame(conn, STOC_SELECT_HAND)
                    ph, bh = recv_frame(conn)
                    received_ctos.append((ph, bh))
                    send_frame(conn, STOC_SELECT_TP)
                    pt, bt = recv_frame(conn)
                    received_ctos.append((pt, bt))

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

    advice_file = tmp_dir / f"advice_{mode}_{int(inject_vererror)}_{int(inject_retry)}.jsonl"
    status_file = tmp_dir / f"status_{mode}_{int(inject_vererror)}_{int(inject_retry)}.json"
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
        expected_resps = 3 if inject_retry else 2
        assert CTOS_PLAYER_INFO in protos, "missing CTOS_PLAYER_INFO"
        assert CTOS_JOIN_GAME in protos, "missing CTOS_JOIN_GAME"
        assert CTOS_UPDATE_DECK in protos, "missing CTOS_UPDATE_DECK"
        assert CTOS_HS_READY in protos, "missing CTOS_HS_READY"
        assert CTOS_HAND_RESULT in protos, "missing CTOS_HAND_RESULT"
        assert CTOS_TP_RESULT in protos, "missing CTOS_TP_RESULT"
        assert len(resps) == expected_resps, f"expected {expected_resps} CTOS_RESPONSE packets, got {len(resps)}"
        assert st["winner"] == 0, f"expected winner=0, got {st['winner']}"
        if inject_vererror:
            assert st["version_retried"] is True and st["negotiated_version"] == "0x1361"
        if inject_retry:
            assert st["retries_recovered"] == 1
    else:
        assert len(resps) == 0, f"copilot mode MUST send 0 CTOS_RESPONSE, sent {len(resps)}"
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
            "auto", harness_path, model_path, td_path, inject_vererror=True, inject_retry=True
        )
    report = {
        "self_test": "PASS",
        "parsers": parser_rep,
        "auto": auto_rep,
        "copilot": copilot_rep,
        "vererror_and_retry": reconn_retry_rep,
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
    )
    print(json.dumps(st, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
