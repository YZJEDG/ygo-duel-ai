#!/usr/bin/env python3
"""Standard YGOPro / MDPro3 TCP bridge client (stdlib only, FoW-safe).

Supports two modes:
  - auto:    Full automated duel client (join, upload deck, ready, RPS/TP, CTOS_RESPONSE).
  - copilot: Strictly read-only advisor mode (NEVER sends CTOS_RESPONSE; emits MoveAdvice JSONL).

Built-in --self-test spawns a local loopback Mock YGOPro TCP server and validates both modes.
"""

from __future__ import annotations

import argparse
import json
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
MSG_SELECT_DISFIELD = 24
MSG_NEW_TURN = 40
MSG_NEW_PHASE = 41
MSG_MOVE = 50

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
        r.read_u8()  # turn rule / master rule byte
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

    if msg_id in (MSG_UPDATE_DATA, MSG_UPDATE_CARD):
        # Ignored for structural simplicity; FoW masking enforced strictly by set_card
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
        if r.remaining() < 4:
            return None
        player = r.read_u8() & 1
        spe_cnt = r.read_u8()
        forced = r.read_u8()
        _hint0 = r.read_u32() if r.remaining() >= 4 else 0
        _hint1 = r.read_u32() if r.remaining() >= 4 else 0
        actions = []
        raw_responses = []
        if not forced:
            actions.append(
                {"action_id": 0, "category": "cancel", "card_code": 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": -1}
            )
            raw_responses.append(struct.pack("<i", -1))
        for i in range(spe_cnt):
            if r.remaining() < 12:
                break
            _flag = r.read_u8()
            code = r.read_u32()
            _con = r.read_u8()
            loc = r.read_u8()
            seq = r.read_u8()
            _sub = r.read_u8()
            desc = r.read_u32() if r.remaining() >= 4 else 0
            actions.append(
                {"action_id": len(actions), "category": "activate", "card_code": int(code), "desc_id": int(desc), "location": int(loc), "sequence": int(seq), "raw_responsei": i}
            )
            raw_responses.append(struct.pack("<i", i))
        return {
            "msg_id": msg_id,
            "decision_type": "SelectChain",
            "player": player,
            "cancelable": not bool(forced),
            "legal_actions": actions,
            "raw_responses": raw_responses,
        }

    if msg_id == MSG_SELECT_PLACE or msg_id == MSG_SELECT_DISFIELD:
        if r.remaining() < 6:
            return None
        player = r.read_u8() & 1
        _count = r.read_u8()
        field_mask = r.read_u32()
        avail = (~field_mask) & 0xFFFFFFFF
        actions = []
        raw_responses = []
        # Check player 0/1 MZONE (bits 0..6, 16..22) and SZONE (bits 8..13, 24..29)
        zone_specs = [
            (0, LOCATION_MZONE, range(0, 7)),
            (0, LOCATION_SZONE, range(8, 14)),
            (1, LOCATION_MZONE, range(16, 23)),
            (1, LOCATION_SZONE, range(24, 30)),
        ]
        for z_player, z_loc, bits in zone_specs:
            base = 0 if z_player == 0 else 16
            if z_loc == LOCATION_SZONE:
                base += 8
            for bit in bits:
                if avail & (1 << bit):
                    seq = bit - base
                    # Standard YGOPro 3-byte response: (player, location, sequence)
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
        return {
            "msg_id": msg_id,
            "decision_type": "SelectPlace",
            "player": player,
            "cancelable": False,
            "legal_actions": actions,
            "raw_responses": raw_responses,
        }

    if msg_id in (MSG_SELECT_EFFECTYN, MSG_SELECT_YESNO):
        player = r.read_u8() & 1 if r.remaining() >= 1 else state.perspective_player
        actions = [
            {"action_id": 0, "category": "yes", "card_code": 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": 1},
            {"action_id": 1, "category": "no", "card_code": 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": 0},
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
        cnt = r.read_u8() if r.remaining() >= 1 else 1
        cnt = max(1, cnt)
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

    if msg_id in (MSG_SELECT_CARD, MSG_SELECT_TRIBUTE):
        player = r.read_u8() & 1 if r.remaining() >= 1 else state.perspective_player
        cancelable = bool(r.read_u8()) if r.remaining() >= 1 else False
        min_sel = r.read_u8() if r.remaining() >= 1 else 1
        _max_sel = r.read_u8() if r.remaining() >= 1 else min_sel
        cnt = r.read_u8() if r.remaining() >= 1 else 0
        # Response format: [count:u8][idx0:u8][idx1:u8]...
        take = max(0, min(min_sel, cnt))
        idxs = bytes(range(take))
        resp = bytes([take]) + idxs
        actions = [
            {"action_id": 0, "category": "select_card", "card_code": 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": 0}
        ]
        raw_responses = [resp]
        if cancelable:
            actions.append(
                {"action_id": 1, "category": "cancel", "card_code": 0, "desc_id": 0, "location": 0, "sequence": 0, "raw_responsei": -1}
            )
            raw_responses.append(struct.pack("<i", -1))
        return {
            "msg_id": msg_id,
            "decision_type": "SelectCard" if msg_id == MSG_SELECT_CARD else "SelectTribute",
            "player": player,
            "cancelable": cancelable,
            "legal_actions": actions,
            "raw_responses": raw_responses,
        }

    return None


class HarnessAdvisor:
    """Calls build/headless_harness.exe --advise-json - with safe fallback."""

    def __init__(self, harness_path: str = "build/headless_harness.exe", model_path: str = DEFAULT_MODEL_PATH, top_k: int = 3) -> None:
        self.harness_path = Path(harness_path)
        self.model_path = Path(model_path) if model_path else Path(DEFAULT_MODEL_PATH)
        self.top_k = max(1, int(top_k))

    def advise(self, state: FoWBoardState, decision: Dict[str, Any]) -> Dict[str, Any]:
        actions = decision.get("legal_actions", [])
        if self.harness_path.exists() and self.model_path.exists() and len(actions) > 0:
            payload = {
                "decision_type": decision.get("decision_type", "IdleCmd"),
                "player": decision.get("player", state.perspective_player),
                "cancelable": bool(decision.get("cancelable", False)),
                "state": state.export_state_json(),
                "legal_actions": actions,
                "public_history": state.public_history,
                "top_k": self.top_k,
            }
            try:
                proc = subprocess.run(
                    [
                        str(self.harness_path),
                        "--advise-json", "-",
                        "--p0-onnx-model", str(self.model_path),
                        "--top-k", str(self.top_k),
                    ],
                    input=json.dumps(payload, ensure_ascii=False),
                    text=True,
                    capture_output=True,
                    timeout=15,
                    encoding="utf-8",
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    data = json.loads(proc.stdout)
                    if data.get("ok"):
                        return data
            except Exception as exc:
                fallback = self._fallback_advice(decision, reason=f"harness_error: {exc}")
                return fallback
        return self._fallback_advice(decision, reason="fallback")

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


def _write_json_atomic(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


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
) -> Dict[str, Any]:
    if mode not in ("auto", "copilot"):
        raise ValueError(f"Unsupported mode: {mode}")

    advisor = HarnessAdvisor(harness_path=harness_path, model_path=model_path, top_k=top_k)
    board = FoWBoardState(0)
    main_extra, side = parse_ydk_codes(deck_path)
    advice_fp = None
    if advice_out:
        ap = Path(advice_out)
        ap.parent.mkdir(parents=True, exist_ok=True)
        advice_fp = ap.open("a", encoding="utf-8")

    status: Dict[str, Any] = {
        "mode": mode,
        "host": host,
        "port": port,
        "name": name,
        "connected": False,
        "responses_sent": 0,
        "advice_count": 0,
        "winner": None,
        "turns": 0,
        "last_advice": None,
    }
    status_path = Path(status_file) if status_file else None

    def _emit_status() -> None:
        if status_path:
            _write_json_atomic(status_path, status)

    try:
        with socket.create_connection((host, port), timeout=timeout_s) as sock:
            sock.settimeout(timeout_s)
            status["connected"] = True
            _emit_status()

            # Initial handshake
            send_frame(sock, CTOS_PLAYER_INFO, build_player_info_payload(name))
            send_frame(sock, CTOS_JOIN_GAME, build_join_game_payload(room_pass))

            while True:
                try:
                    proto, payload = recv_frame(sock)
                except (ConnectionError, EOFError, OSError):
                    break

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
                    decision = parse_game_msg_decision(msg_id, msg_body, board)
                    status["turns"] = board.turn_count
                    if msg_id == MSG_WIN:
                        status["winner"] = board.winner
                        _emit_status()
                        break
                    if decision is not None:
                        advice = advisor.advise(board, decision)
                        rec_id = int(advice.get("recommended_action_id", 0))
                        advice_record = {
                            "ts": round(time.time(), 3),
                            "turn": board.turn_count,
                            "phase": board.phase,
                            "decision_type": decision.get("decision_type"),
                            "player": decision.get("player"),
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
                            chosen_bytes = raw_resps[0] if raw_resps else struct.pack("<I", 0)
                            for i, act in enumerate(legal):
                                if act.get("action_id") == rec_id and i < len(raw_resps):
                                    chosen_bytes = raw_resps[i]
                                    break
                            send_frame(sock, CTOS_RESPONSE, chosen_bytes)
                            status["responses_sent"] += 1
                            _emit_status()
    finally:
        status["connected"] = False
        _emit_status()
        if advice_fp:
            advice_fp.close()
    return status


def _run_mock_server_session(
    mode: str,
    harness_path: str,
    model_path: str,
    tmp_dir: Path,
) -> Dict[str, Any]:
    received_ctos: List[Tuple[int, bytes]] = []
    ready_evt = threading.Event()
    port_holder: List[int] = [0]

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
                # 1. Expect CTOS_PLAYER_INFO & CTOS_JOIN_GAME
                p1, b1 = recv_frame(conn)
                received_ctos.append((p1, b1))
                p2, b2 = recv_frame(conn)
                received_ctos.append((p2, b2))

                # Send STOC_JOIN_GAME
                send_frame(conn, STOC_JOIN_GAME, struct.pack("<IIBBBB", 0, 0x5 << 16, 0, 0, 0, 0))

                if mode == "auto":
                    # Expect UPDATE_DECK + HS_READY
                    pu, bu = recv_frame(conn)
                    received_ctos.append((pu, bu))
                    pr, br = recv_frame(conn)
                    received_ctos.append((pr, br))

                    # SELECT_HAND -> expect HAND_RESULT
                    send_frame(conn, STOC_SELECT_HAND)
                    ph, bh = recv_frame(conn)
                    received_ctos.append((ph, bh))

                    # SELECT_TP -> expect TP_RESULT
                    send_frame(conn, STOC_SELECT_TP)
                    pt, bt = recv_frame(conn)
                    received_ctos.append((pt, bt))

                # Send MSG_START, MSG_NEW_TURN, MSG_NEW_PHASE
                msg_start = bytes([MSG_START, 0, 5]) + struct.pack("<iiHHHH", 8000, 8000, 35, 15, 35, 15)
                send_frame(conn, STOC_GAME_MSG, msg_start)
                send_frame(conn, STOC_GAME_MSG, bytes([MSG_NEW_TURN, 0]))
                send_frame(conn, STOC_GAME_MSG, bytes([MSG_NEW_PHASE]) + struct.pack("<H", 0x0004))

                # Send MSG_IDLECMD with 1 summonable monster (Ash Blossom) + to_ep
                idle_payload = bytearray([MSG_SELECT_IDLECMD, 0])
                idle_payload.append(1)  # summon count
                idle_payload += struct.pack("<IBBB", 14558127, 0, LOCATION_HAND, 0)
                idle_payload += bytes([0, 0, 0, 0, 0])  # sp, repos, mset, sset, activate
                idle_payload += bytes([0, 1])  # to_bp=0, to_ep=1
                send_frame(conn, STOC_GAME_MSG, bytes(idle_payload))

                if mode == "auto":
                    pi, bi = recv_frame(conn)
                    received_ctos.append((pi, bi))

                # Send MSG_SELECT_PLACE (zone 0 free in player 0 MZONE)
                field_mask = 0xFFFFFFFF & ~(1 << 0) & ~(1 << 2)
                place_payload = bytes([MSG_SELECT_PLACE, 0, 1]) + struct.pack("<I", field_mask)
                send_frame(conn, STOC_GAME_MSG, place_payload)

                if mode == "auto":
                    pp, bp = recv_frame(conn)
                    received_ctos.append((pp, bp))

                # Send MSG_WIN
                send_frame(conn, STOC_GAME_MSG, bytes([MSG_WIN, 0, 1]))
                send_frame(conn, STOC_DUEL_END)
                # Give client time to process
                time.sleep(0.05)

    t = threading.Thread(target=_server, daemon=True)
    t.start()
    assert ready_evt.wait(5.0), "Mock server failed to start"

    advice_file = tmp_dir / f"advice_{mode}.jsonl"
    status_file = tmp_dir / f"status_{mode}.json"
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
        assert CTOS_PLAYER_INFO in protos, "missing CTOS_PLAYER_INFO"
        assert CTOS_JOIN_GAME in protos, "missing CTOS_JOIN_GAME"
        assert CTOS_UPDATE_DECK in protos, "missing CTOS_UPDATE_DECK"
        assert CTOS_HS_READY in protos, "missing CTOS_HS_READY"
        assert CTOS_HAND_RESULT in protos, "missing CTOS_HAND_RESULT"
        assert CTOS_TP_RESULT in protos, "missing CTOS_TP_RESULT"
        assert len(resps) == 2, f"expected 2 CTOS_RESPONSE packets, got {len(resps)}"
        assert len(resps[0]) == 4, f"MSG_IDLECMD response must be 4 bytes, got {len(resps[0])}"
        assert len(resps[1]) == 3, f"MSG_SELECT_PLACE response must be 3 bytes, got {len(resps[1])}"
        assert st["winner"] == 0, f"expected winner=0, got {st['winner']}"
    else:
        assert len(resps) == 0, f"copilot mode MUST send 0 CTOS_RESPONSE, sent {len(resps)}"
        assert len(advice_rows) == 2, f"expected 2 advice rows in copilot mode, got {len(advice_rows)}"
        for row in advice_rows:
            adv = row["advice"]
            assert adv.get("ok") is True
            assert 0.0 <= float(adv.get("root_win_prob", -1.0)) <= 1.0
            assert len(adv.get("candidates", [])) >= 1
        assert status_file.exists(), "status file missing in copilot mode"

    return {
        "mode": mode,
        "ctos_protos": [hex(p) for p in protos],
        "ctos_response_count": len(resps),
        "advice_rows": len(advice_rows),
        "winner": st["winner"],
        "last_model_mode": advice_rows[-1]["advice"].get("model_mode") if advice_rows else "",
    }


def run_self_test(harness_path: str, model_path: str) -> int:
    with tempfile.TemporaryDirectory(prefix="ygo_tcp_selftest_") as td:
        td_path = Path(td)
        auto_rep = _run_mock_server_session("auto", harness_path, model_path, td_path)
        copilot_rep = _run_mock_server_session("copilot", harness_path, model_path, td_path)
    report = {
        "self_test": "PASS",
        "auto": auto_rep,
        "copilot": copilot_rep,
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
    parser.add_argument("--mode", choices=["auto", "copilot"], default="copilot")
    parser.add_argument("--advice-out", type=str, default="")
    parser.add_argument("--status-file", type=str, default="")
    parser.add_argument("--top-k", type=int, default=3)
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
    )
    print(json.dumps(st, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
