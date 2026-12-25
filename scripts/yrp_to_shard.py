#!/usr/bin/env python3
"""Replay (.yrp / .yrp2 / MDPro3 .yrp3d) & BC JSONL -> M11 CSR (.csr.npz) shard pipeline.

First-principles invariants:
  - Pure +1/-1 terminal win-rate return discounted by gamma (default 0.995); ZERO intermediate reward shaping.
  - Strict Fog-of-War (FoW) zero-leakage guard on every exported state, entity, action, and public history event.
  - Optional --winner-only filter keeps only winning player decisions (z > 0) to prevent feeding human blunders.
  - 100% CSR schema parity with scripts/train_pv_smoke.py & scripts/run_selfplay_loop.py (--seed-shards):
      globals[N,48] float32, entities[E,48] float32, entity_offsets[N+1] int64,
      actions[A,32] float32, action_offsets[N+1] int64,
      histories[H,24] float32, history_offsets[N+1] int64,
      action_idx[N] int64, z[N] float32, match_id[N] uint64.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

# Ensure sibling scripts are importable regardless of current working directory
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from parse_yrp_to_jsonl import (
    YRP3D_DECISION_MSGS,
    YRP3D_MSG_RETRY,
    YRP3D_MSG_WAITING,
    build_synthetic_yrp,
    build_synthetic_yrp3d,
    iter_yrp3d_packets,
    parse_yrp_bytes,
)
from ygo_tcp_bridge import (
    LOCATION_DECK,
    LOCATION_EXTRA,
    LOCATION_GRAVE,
    LOCATION_HAND,
    LOCATION_MZONE,
    LOCATION_REMOVED,
    LOCATION_SZONE,
    MSG_NEW_TURN,
    POS_FACEDOWN,
    POS_FACEUP,
    FoWBoardState,
    parse_game_msg_decision,
)

# Exact tensor dimensions matching src/encoder/tensor_encoder.h & scripts/train_pv_smoke.py
GLOBAL_DIM_V2 = 48
GLOBAL_DIM_V3 = 64
GLOBAL_DIM_V4 = 80
ENTITY_DIM = 48
ENTITY_DIM_V2 = 49
ACTION_DIM = 32
ACTION_DIM_V2 = 36
HISTORY_DIM = 24
MAX_ENTITIES = 96
MAX_HISTORY = 16

# Exact bitmasks matching third_party/ygopro-core/common.h
POS_ATTACK = 0x03
TYPE_MONSTER = 0x1
TYPE_SPELL = 0x2
TYPE_TRAP = 0x4
TYPE_EFFECT = 0x20
TYPE_QUICKPLAY = 0x10000
TYPE_EQUIP = 0x40000
TYPE_COUNTER = 0x100000
TYPE_XYZ = 0x800000
TYPE_LINK = 0x4000000

PHASE_DRAW = 0x01
PHASE_STANDBY = 0x02
PHASE_MAIN1 = 0x04
PHASE_BATTLE_START = 0x08
PHASE_BATTLE_STEP = 0x10
PHASE_DAMAGE = 0x20
PHASE_DAMAGE_CAL = 0x40
PHASE_BATTLE = 0x80
PHASE_MAIN2 = 0x100
PHASE_END = 0x200

MSG_SUMMONING = 60
MSG_SUMMONED = 61
MSG_SPSUMMONING = 62
MSG_SPSUMMONED = 63
MSG_FLIPSUMMONED = 65
MSG_CHAIN_DISABLED = 76
MSG_ATTACK = 110

DEFAULT_HARNESS = "build/headless_harness.exe"
DEFAULT_MODEL = "data/selfplay/m11_local/models/champion.onnx"
DEFAULT_IR_PATH = "data/card_ir/cards_ir.json"

_ZONE_INDEX = {
    LOCATION_HAND: 0,
    LOCATION_MZONE: 1,
    LOCATION_SZONE: 2,
    LOCATION_GRAVE: 3,
    LOCATION_REMOVED: 4,
    LOCATION_EXTRA: 5,
}

_PHASE_INDEX = {
    PHASE_DRAW: 0,
    PHASE_STANDBY: 1,
    PHASE_MAIN1: 2,
    PHASE_BATTLE_START: 3,
    PHASE_BATTLE_STEP: 3,
    PHASE_DAMAGE: 3,
    PHASE_DAMAGE_CAL: 3,
    PHASE_BATTLE: 3,
    PHASE_MAIN2: 4,
    PHASE_END: 5,
}

_DECISION_TYPE_GROUP = {
    "IdleCmd": 0,
    "idle": 0,
    "BattleCmd": 1,
    "battle": 1,
    "SelectChain": 2,
    "chain": 2,
    "SelectCard": 3,
    "card": 3,
    "SelectTribute": 3,
    "tribute": 3,
    "SelectUnselectCard": 3,
    "unselect_card": 3,
    "SelectPlace": 4,
    "place": 4,
    "SelectDisfield": 4,
    "disfield": 4,
    "SelectYesNo": 5,
    "yes_no": 5,
    "SelectEffectYN": 5,
    "effect_yn": 5,
}


def _cpu_worker_env() -> Dict[str, str]:
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("ORT_DISABLE_ALL_SPIN", "1")
    return env


def _clamp_f(v: float, lo: float, hi: float) -> float:
    if not math.isfinite(v):
        return 0.0
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _round4(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    return round(v * 10000.0) * 0.0001


class _CardIRRecord:
    __slots__ = (
        "code",
        "type",
        "level",
        "atk",
        "def_",
        "setcodes",
        "is_handtrap",
        "has_hopt",
        "parse_confidence",
        "effects_count",
        "categories",
        "bridge_tags",
        "op_actions",
        "cost_actions",
        "has_beneficial_cost",
    )

    def __init__(self, raw: Dict[str, Any]) -> None:
        self.code = int(raw.get("code", 0))
        self.type = int(raw.get("type", 0))
        self.level = int(raw.get("level", 0))
        self.atk = int(raw.get("atk", 0))
        self.def_ = int(raw.get("def", 0))
        self.setcodes = [int(x) for x in raw.get("setcodes", [])]
        self.is_handtrap = bool(raw.get("is_handtrap", False))
        self.has_hopt = bool(raw.get("has_hopt", False))
        self.parse_confidence = str(raw.get("parse_confidence", "fallback"))
        effects = raw.get("effects", []) or []
        self.effects_count = len(effects)
        self.categories: Set[str] = set(raw.get("categories", []) or [])
        self.bridge_tags: Set[str] = set(raw.get("bridge_tags", []) or [])
        op_actions: Set[str] = set()
        cost_actions: Set[str] = set()
        has_beneficial = False
        for eff in effects:
            op_actions.update(eff.get("op_actions", []) or [])
            cost_actions.update(eff.get("cost_actions", []) or [])
            ctags = eff.get("cost_tags", []) or []
            if "GY_SETUP_COST" in ctags or "DESTROY_SYNERGY_COST" in ctags:
                has_beneficial = True
        self.op_actions = op_actions
        self.cost_actions = cost_actions
        self.has_beneficial_cost = has_beneficial


class CardIRCache:
    """Read-only Card-IR v2 lookup matching src/ir/card_ir.cpp."""

    def __init__(self, ir_path: Optional[Path] = None) -> None:
        self._records: Dict[int, _CardIRRecord] = {}
        if ir_path is not None and ir_path.is_file():
            raw = json.loads(ir_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for val in raw.values():
                    if isinstance(val, dict):
                        rec = _CardIRRecord(val)
                        if rec.code > 0:
                            self._records[rec.code] = rec

    def find(self, code: int) -> Optional[_CardIRRecord]:
        return self._records.get(int(code))

    def __len__(self) -> int:
        return len(self._records)


def assert_state_fow_safe(state: Dict[str, Any]) -> None:
    """Enforce Fog-of-War zero-leakage invariant on a state dict before tensor encoding."""
    me = int(state.get("perspective_player", 0)) & 1
    for card in state.get("field_cards", []):
        con = int(card.get("controller", 0)) & 1
        if con == me:
            continue
        loc = int(card.get("location", 0))
        pos = int(card.get("position", 0))
        is_masked = bool(card.get("is_masked", False))
        hidden_hand = (loc == LOCATION_HAND) and ((pos & POS_FACEUP) == 0)
        hidden_zone = (
            loc in (LOCATION_MZONE, LOCATION_SZONE, LOCATION_REMOVED, LOCATION_EXTRA)
            and ((pos & POS_FACEDOWN) != 0)
        )
        if hidden_hand or hidden_zone or is_masked:
            code = int(card.get("code", 0))
            atk = int(card.get("attack", 0))
            defn = int(card.get("defense", 0))
            neg = bool(card.get("is_negated", False))
            if code != 0 or atk != 0 or defn != 0 or neg:
                raise RuntimeError(
                    f"FoW violation: hidden opponent card at loc={loc} seq={card.get('sequence')} "
                    f"leaked code={code} atk={atk} def={defn} neg={neg}"
                )


class PythonTensorEncoder:
    """Bit-faithful Python port of C++ TensorEncoder (src/encoder/tensor_encoder.cpp)."""

    def __init__(self, ir_db: Optional[CardIRCache] = None) -> None:
        self.ir_db = ir_db

    def _encode_global(
        self,
        state: Dict[str, Any],
        public_history: Sequence[Dict[str, Any]],
        turn_summon_count: int = 0,
        decision_type: str = "",
        cancelable: bool = False,
        min_select: int = 0,
        max_select: int = 0,
        hint_msg: int = 0,
        cand_self_count: int = 0,
        cand_opp_count: int = 0,
        cand_deck_gy_count: int = 0,
        legal_actions: Sequence[Dict[str, Any]] = (),
    ) -> np.ndarray:
        g = np.zeros((GLOBAL_DIM_V4,), dtype=np.float32)
        me = int(state.get("perspective_player", 0)) & 1
        opp = 1 - me
        lp = state.get("lp", [8000, 8000])
        lp_me = int(lp[me]) if len(lp) > me else 8000
        lp_opp = int(lp[opp]) if len(lp) > opp else 8000
        turn_count = int(state.get("turn_count", 1))
        turn_player = int(state.get("turn_player", 0)) & 1
        phase = int(state.get("phase", PHASE_MAIN1))

        g[0] = _clamp_f(lp_me / 8000.0, 0.0, 2.0)
        g[1] = _clamp_f(lp_opp / 8000.0, 0.0, 2.0)
        g[2] = _clamp_f((lp_me - lp_opp) / 8000.0, -2.0, 2.0)

        g[3] = _clamp_f(min(turn_count, 20) / 20.0, 0.0, 1.0)
        g[4] = 1.0 if turn_player == me else 0.0
        g[5] = 1.0 if me == 0 else 0.0

        p_idx = _PHASE_INDEX.get(phase, -1)
        if p_idx >= 0:
            g[6 + p_idx] = 1.0

        my_hand = my_extra = my_grave = my_banished = 0
        opp_hand = opp_extra = opp_grave = opp_banished = 0
        opp_facedown_field = 0
        for c in state.get("field_cards", []):
            is_me = (int(c.get("controller", 0)) & 1) == me
            loc = int(c.get("location", 0))
            if loc == LOCATION_HAND:
                if is_me:
                    my_hand += 1
                else:
                    opp_hand += 1
            elif loc == LOCATION_EXTRA:
                if is_me:
                    my_extra += 1
                else:
                    opp_extra += 1
            elif loc == LOCATION_GRAVE:
                if is_me:
                    my_grave += 1
                else:
                    opp_grave += 1
            elif loc == LOCATION_REMOVED:
                if is_me:
                    my_banished += 1
                else:
                    opp_banished += 1
            elif loc in (LOCATION_MZONE, LOCATION_SZONE):
                if (not is_me) and bool(c.get("is_masked", False)):
                    opp_facedown_field += 1

        my_deck_len = len(state.get("my_deck_multiset", []))
        opp_deck_cnt = int(state.get("opp_deck_count", 35))
        chain_len = len(state.get("current_chain", []))

        g[12] = _clamp_f(my_hand / 10.0, 0.0, 2.0)
        g[13] = _clamp_f(my_deck_len / 60.0, 0.0, 2.0)
        g[14] = _clamp_f(my_extra / 15.0, 0.0, 2.0)
        g[15] = _clamp_f(my_grave / 30.0, 0.0, 2.0)
        g[16] = _clamp_f(my_banished / 20.0, 0.0, 2.0)

        g[17] = _clamp_f(opp_hand / 10.0, 0.0, 2.0)
        g[18] = _clamp_f(opp_deck_cnt / 60.0, 0.0, 2.0)
        g[19] = _clamp_f(opp_extra / 15.0, 0.0, 2.0)
        g[20] = _clamp_f(opp_grave / 30.0, 0.0, 2.0)
        g[21] = _clamp_f(opp_banished / 20.0, 0.0, 2.0)

        g[22] = _clamp_f(chain_len / 6.0, 0.0, 1.0)
        g[23] = _clamp_f(turn_summon_count / 5.0, 0.0, 2.0)
        g[24] = 1.0 if turn_summon_count >= 5 else 0.0

        # 25..31: neutral public-only belief counts (slots 25..29 = 0 when no timing belief engine)
        g[30] = _clamp_f(opp_hand / 10.0, 0.0, 2.0)
        g[31] = _clamp_f(opp_facedown_field / 10.0, 0.0, 2.0)

        # 38..45: recent K=16 public history aggregate features
        if public_history:
            tail = public_history[-MAX_HISTORY:]
            n = len(tail)
            my_cnt = opp_cnt = chain_act_cnt = negate_cnt = attack_cnt = sp_summon_cnt = opp_ht_cnt = 0
            code_counts: Dict[int, int] = {}
            max_same_code = 0
            for ev in tail:
                actor = int(ev.get("actor", 0)) & 1
                ek = int(ev.get("event_kind", 6))
                cd = int(ev.get("chain_depth", 0))
                code = 0 if ek == 4 else int(ev.get("card_code", 0))
                if actor == me:
                    my_cnt += 1
                else:
                    opp_cnt += 1
                if ek == 0 and cd > 0:
                    chain_act_cnt += 1
                if ek == 5:
                    negate_cnt += 1
                if ek == 3:
                    attack_cnt += 1
                if ek == 2:
                    sp_summon_cnt += 1
                if ek != 4 and code != 0:
                    c = code_counts.get(code, 0) + 1
                    code_counts[code] = c
                    if c > max_same_code:
                        max_same_code = c
                    if actor != me and self.ir_db is not None:
                        ir = self.ir_db.find(code)
                        if ir is not None and ir.is_handtrap:
                            opp_ht_cnt += 1
            denom = float(max(1, n))
            g[38] = _clamp_f(my_cnt / denom, 0.0, 1.0)
            g[39] = _clamp_f(opp_cnt / denom, 0.0, 1.0)
            g[40] = _clamp_f(chain_act_cnt / denom, 0.0, 1.0)
            g[41] = _clamp_f(negate_cnt / 4.0, 0.0, 1.0)
            g[42] = _clamp_f(attack_cnt / 6.0, 0.0, 1.0)
            g[43] = _clamp_f(sp_summon_cnt / 8.0, 0.0, 1.0)
            g[44] = _clamp_f(opp_ht_cnt / 4.0, 0.0, 1.0)
            g[45] = _clamp_f(max_same_code / denom, 0.0, 1.0)

        g[46] = _clamp_f(min(turn_count, 12) / 12.0, 0.0, 1.0)
        lp_sum = float(max(1, lp_me + lp_opp))
        g[47] = _clamp_f((lp_me - lp_opp) / lp_sum, -1.0, 1.0)

        # 48..63: explicit LIFO chain ownership & public chain-top Card-IR tags (matches tensor_encoder.cpp)
        chain = list(state.get("current_chain", []) or [])
        if chain:
            cn = len(chain)
            self_links = sum(1 for ch in chain if (int(ch.get("triggering_player", 0)) & 1) == me)
            opp_links = cn - self_links
            top = chain[-1]
            top_is_self = (int(top.get("triggering_player", 0)) & 1) == me
            g[48] = 1.0
            g[49] = 1.0 if top_is_self else 0.0
            g[50] = 0.0 if top_is_self else 1.0
            g[51] = _clamp_f(self_links / float(cn), 0.0, 1.0)
            g[52] = _clamp_f(opp_links / float(cn), 0.0, 1.0)
            if cn >= 2:
                prev = chain[-2]
                g[54] = 1.0 if (int(prev.get("triggering_player", 0)) & 1) != me else 0.0
            top_code = int(top.get("code", 0) or 0)
            if top_code != 0 and self.ir_db is not None:
                ir = self.ir_db.find(top_code)
                if ir is not None:
                    g[55] = 1.0 if (ir.type & TYPE_MONSTER) else 0.0
                    g[56] = 1.0 if (ir.type & TYPE_SPELL) else 0.0
                    g[57] = 1.0 if (ir.type & TYPE_TRAP) else 0.0
                    g[58] = 1.0 if ir.is_handtrap else 0.0
                    has_neg = (
                        ("NEGATE" in ir.categories)
                        or ("DISABLE" in ir.categories)
                        or any("NEGATE" in op or "DISABLE" in op for op in ir.op_actions)
                    )
                    g[59] = 1.0 if has_neg else 0.0
                    g[60] = 1.0 if (("DESTROY" in ir.categories) or ("DESTROY" in ir.op_actions)) else 0.0
                    g[61] = 1.0 if (("SEARCH_DECK" in ir.op_actions) or ("DRAW" in ir.op_actions)) else 0.0
            tloc = int(top.get("triggering_location", 0) or 0)
            g[62] = 1.0 if (tloc & (LOCATION_HAND | LOCATION_GRAVE | LOCATION_REMOVED)) else 0.0
            g[63] = 1.0 if (tloc & (LOCATION_MZONE | LOCATION_SZONE)) else 0.0
        g[53] = 1.0 if decision_type in ("SelectChain", "chain") else 0.0

        # 64..79: M13 selection intent semantics, constraints & candidate ownership distribution (matches C++)
        hmsg = int(hint_msg or 0)
        is_select_decision = decision_type in (
            "SelectCard", "card",
            "SelectUnselectCard", "unselect_card",
            "SelectTribute", "tribute",
            "SelectSum", "sum",
            "SelectEffectYN", "effect_yn",
            "SelectOption", "option",
            "SelectYesNo", "yes_no",
            "SortCard", "sort_card",
            "SelectCounter", "counter",
        )
        if is_select_decision or hmsg != 0:
            g[64] = 1.0 if hmsg in (502, 521) else 0.0
            g[65] = 1.0 if hmsg in (504, 501) else 0.0
            g[66] = 1.0 if hmsg == 506 else 0.0
            g[67] = 1.0 if hmsg in (509, 508, 527) else 0.0
            g[68] = 1.0 if hmsg == 503 else 0.0
            g[69] = 1.0 if (hmsg in (500, 531, 519) or decision_type in ("SelectTribute", "tribute")) else 0.0
            g[70] = 1.0 if hmsg == 573 else 0.0
            g[71] = 1.0 if hmsg in (505, 507) else 0.0
            g[72] = 1.0 if (
                hmsg in (551, 550, 555, 556, 511, 512, 513, 533, 520, 518, 528, 510)
                or decision_type in ("SelectEffectYN", "effect_yn", "SelectOption", "option")
            ) else 0.0

            g[73] = _clamp_f(float(min_select) / 5.0, 0.0, 1.0)
            g[74] = _clamp_f(float(max_select) / 5.0, 0.0, 1.0)
            g[75] = 1.0 if cancelable else 0.0

            self_c = int(cand_self_count or 0)
            opp_c = int(cand_opp_count or 0)
            dg_c = int(cand_deck_gy_count or 0)
            if self_c == 0 and opp_c == 0 and dg_c == 0:
                for act in legal_actions:
                    tc = int(act.get("target_controller", 255))
                    if tc in (0, 1):
                        if tc == me:
                            self_c += 1
                        else:
                            opp_c += 1
                    aloc = int(act.get("location", 0))
                    if aloc in (LOCATION_DECK, LOCATION_GRAVE, LOCATION_EXTRA, LOCATION_REMOVED):
                        dg_c += 1
            g[76] = 1.0 if (self_c > 0 and opp_c == 0) else 0.0
            g[77] = 1.0 if (opp_c > 0 and self_c == 0) else 0.0
            g[78] = 1.0 if (self_c > 0 and opp_c > 0) else 0.0
            g[79] = 1.0 if dg_c > 0 else 0.0

        for i in range(GLOBAL_DIM_V4):
            g[i] = _round4(float(g[i]))
        return g

    def _encode_entity(
        self,
        card: Dict[str, Any],
        me: int,
        used_hopt_codes: Sequence[Sequence[int]] = ((), ()),
    ) -> np.ndarray:
        e = np.zeros((ENTITY_DIM_V2,), dtype=np.float32)
        con = int(card.get("controller", 0)) & 1
        is_me = con == me
        e[0] = 1.0 if is_me else 0.0
        e[1] = 0.0 if is_me else 1.0

        loc = int(card.get("location", 0))
        z_idx = _ZONE_INDEX.get(loc, -1)
        if z_idx >= 0:
            e[2 + z_idx] = 1.0

        code = int(card.get("code", 0))
        is_masked = bool(card.get("is_masked", False))
        # Strict FoW invariant: hidden opponent cards emit ONLY anonymous placeholder.
        if (not is_me) and (is_masked or code == 0):
            e[8] = 1.0
            return e

        pos = int(card.get("position", 0))
        e[8] = 0.0
        e[9] = 1.0 if (pos & POS_ATTACK) else 0.0
        e[10] = 1.0 if (pos & POS_FACEUP) else 0.0
        e[11] = 1.0 if bool(card.get("is_negated", False)) else 0.0

        ir = self.ir_db.find(code) if (self.ir_db is not None and code != 0) else None
        raw_atk = int(card.get("attack", 0))
        raw_def = int(card.get("defense", 0))
        atk = raw_atk if (loc == LOCATION_MZONE and raw_atk >= 0) else (max(0, ir.atk) if ir else 0)
        defn = raw_def if (loc == LOCATION_MZONE and raw_def >= 0) else (max(0, ir.def_) if ir else 0)
        e[12] = _clamp_f(atk / 4000.0, 0.0, 2.0)
        e[13] = _clamp_f(defn / 4000.0, 0.0, 2.0)

        if ir is not None:
            lvl = ir.level & 0xFF
            e[14] = _clamp_f(lvl / 12.0, 0.0, 1.0)
            e[15] = 1.0 if (ir.type & TYPE_MONSTER) else 0.0
            e[16] = 1.0 if (ir.type & TYPE_SPELL) else 0.0
            e[17] = 1.0 if (ir.type & TYPE_TRAP) else 0.0
            e[18] = 1.0 if (ir.type & TYPE_EFFECT) else 0.0
            e[19] = 1.0 if (ir.type & TYPE_XYZ) else 0.0
            e[20] = 1.0 if (ir.type & TYPE_LINK) else 0.0
            e[21] = 1.0 if (ir.type & TYPE_QUICKPLAY) else 0.0
            e[22] = 1.0 if (ir.type & TYPE_COUNTER) else 0.0

            e[23] = 1.0 if ir.is_handtrap else 0.0
            e[24] = 1.0 if ir.has_hopt else 0.0
            e[25] = _clamp_f(ir.effects_count / 6.0, 0.0, 1.0)
            e[26] = 1.0 if ir.parse_confidence == "full" else (0.5 if ir.parse_confidence == "partial" else 0.0)

            ops = ir.op_actions
            e[27] = 1.0 if "SEARCH_DECK" in ops else 0.0
            e[28] = (
                1.0
                if (
                    "SPECIAL_SUMMON" in ops
                    or "SPECIAL_SUMMON_FROM_DECK" in ops
                    or "SPECIAL_SUMMON_FROM_GRAVE" in ops
                    or "SPECIAL_SUMMON_FROM_HAND" in ops
                )
                else 0.0
            )
            e[29] = 1.0 if "DESTROY" in ops else 0.0
            e[30] = 1.0 if ("NEGATE_ACTIVATION" in ops or "NEGATE_EFFECT" in ops) else 0.0
            e[31] = 1.0 if "DRAW" in ops else 0.0
            e[32] = 1.0 if "BANISH" in ops else 0.0
            e[33] = 1.0 if "BOUNCE" in ops else 0.0
            e[34] = 1.0 if "SEND_TO_GRAVE" in ops else 0.0
            e[35] = 1.0 if "SET_CARD" in ops else 0.0

            costs = ir.cost_actions
            e[36] = 1.0 if ir.has_beneficial_cost else 0.0
            e[37] = 1.0 if "DISCARD" in costs else 0.0
            e[38] = 1.0 if "PAY_LP" in costs else 0.0
            e[39] = 1.0 if "DETACH_XYZ" in costs else 0.0
            e[40] = 1.0 if "SEND_TO_GRAVE_FROM_HAND" in costs else 0.0
            e[41] = 1.0 if "SEND_TO_GRAVE_FROM_FIELD" in costs else 0.0
            e[42] = 1.0 if "SEND_TO_GRAVE_FROM_DECK" in costs else 0.0
            e[43] = 1.0 if ("BANISH" in costs or "BANISH_FROM_GRAVE" in costs) else 0.0
            e[44] = 1.0 if "TRIBUTE" in costs else 0.0
            e[45] = 1.0 if ("DESTROY" in ir.categories or "DESTROY_TRIGGER" in ir.bridge_tags) else 0.0
            e[46] = 1.0 if "GY_FLOATER" in ir.bridge_tags else 0.0

        e[47] = _clamp_f(int(card.get("sequence", 0)) / 7.0, 0.0, 1.0)
        # 48: runtime public HOPT flag (card code publicly activated this turn by card's controller)
        if code != 0 and len(used_hopt_codes) > con and (code & 0x7FFFFFFF) in used_hopt_codes[con]:
            e[48] = 1.0
        for i in range(ENTITY_DIM_V2):
            e[i] = _round4(float(e[i]))
        return e

    def _encode_action(
        self,
        state: Dict[str, Any],
        decision_type: str,
        cancelable: bool,
        action: Dict[str, Any],
    ) -> np.ndarray:
        a = np.zeros((ACTION_DIM_V2,), dtype=np.float32)
        dt_idx = _DECISION_TYPE_GROUP.get(decision_type, 6)
        a[dt_idx] = 1.0

        cat = str(action.get("category", ""))
        if cat == "summon":
            a[7] = 1.0
        elif cat == "spsummon":
            a[8] = 1.0
        elif cat == "activate":
            a[9] = 1.0
        elif cat in ("mset", "sset"):
            a[10] = 1.0
        elif cat == "attack":
            a[11] = 1.0
        elif cat == "to_bp":
            a[12] = 1.0
        elif cat in ("to_ep", "to_m2"):
            a[13] = 1.0
        elif cat in ("cancel", "finish", "no"):
            a[14] = 1.0
        else:
            a[15] = 1.0

        code = int(action.get("card_code", 0))
        act_loc = int(action.get("location", 0))
        act_seq = int(action.get("sequence", 0))
        card_visible = code != 0
        if card_visible:
            me = int(state.get("perspective_player", 0)) & 1
            tc_raw = int(action.get("target_controller", 255))
            is_own_action = (tc_raw == me) or (
                tc_raw == 255
                and cat in ("activate", "chain", "summon", "spsummon", "mset", "sset", "attack", "reposition")
            )
            if not is_own_action:
                for c in state.get("field_cards", []):
                    con = int(c.get("controller", 0)) & 1
                    if (
                        con != me
                        and bool(c.get("is_masked", False))
                        and int(c.get("location", 0)) == act_loc
                        and int(c.get("sequence", 0)) == act_seq
                        and (tc_raw == 255 or con == tc_raw)
                    ):
                        card_visible = False
                        break

        if card_visible and self.ir_db is not None:
            ir = self.ir_db.find(code)
            if ir is not None:
                ops = ir.op_actions
                a[16] = 1.0
                a[17] = _clamp_f(max(0, ir.atk) / 4000.0, 0.0, 2.0)
                a[18] = _clamp_f((ir.level & 0xFF) / 12.0, 0.0, 1.0)
                a[19] = 1.0 if ir.is_handtrap else 0.0
                a[20] = 1.0 if ir.has_beneficial_cost else 0.0
                a[21] = 1.0 if "SEARCH_DECK" in ops else 0.0
                a[22] = (
                    1.0
                    if (
                        "SPECIAL_SUMMON" in ops
                        or "SPECIAL_SUMMON_FROM_DECK" in ops
                        or "SPECIAL_SUMMON_FROM_GRAVE" in ops
                        or "SPECIAL_SUMMON_FROM_HAND" in ops
                    )
                    else 0.0
                )
                a[23] = 1.0 if "DESTROY" in ops else 0.0
                a[24] = 1.0 if ("NEGATE_ACTIVATION" in ops or "NEGATE_EFFECT" in ops) else 0.0
                a[25] = 1.0 if "DRAW" in ops else 0.0
                a[26] = 1.0 if "BANISH" in ops else 0.0
                a[27] = 1.0 if "BOUNCE" in ops else 0.0
                a[28] = 1.0 if "SEND_TO_GRAVE" in ops else 0.0
                a[29] = 1.0 if ir.has_hopt else 0.0

        if act_loc == LOCATION_HAND:
            loc_norm = 0.2
        elif act_loc == LOCATION_MZONE:
            loc_norm = 0.4
        elif act_loc == LOCATION_SZONE:
            loc_norm = 0.6
        elif act_loc == LOCATION_GRAVE:
            loc_norm = 0.8
        else:
            loc_norm = 1.0 if act_loc != 0 else 0.0
        a[30] = loc_norm
        a[31] = 1.0 if cancelable else 0.0

        # 32: runtime public HOPT flag (distinct from static a[29] = ir.has_hopt)
        me = int(state.get("perspective_player", 0)) & 1
        used_hopt = state.get("used_hopt_codes", [[], []])
        if card_visible and code != 0 and len(used_hopt) > me and (code & 0x7FFFFFFF) in used_hopt[me]:
            a[32] = 1.0
        # 33..35: candidate target ownership & non-field zone flags
        tc = int(action.get("target_controller", 255))
        if tc in (0, 1):
            a[33] = 1.0 if tc == me else 0.0
            a[34] = 1.0 if tc != me else 0.0
        a[35] = 1.0 if act_loc in (LOCATION_DECK, LOCATION_GRAVE, LOCATION_EXTRA, LOCATION_REMOVED) else 0.0

        for i in range(ACTION_DIM_V2):
            a[i] = _round4(float(a[i]))
        return a

    def _encode_history_event(self, state: Dict[str, Any], evt: Dict[str, Any]) -> np.ndarray:
        h = np.zeros((HISTORY_DIM,), dtype=np.float32)
        me = int(state.get("perspective_player", 0)) & 1
        turn_count = int(state.get("turn_count", 1))
        evt_turn = int(evt.get("turn", 0))
        actor = int(evt.get("actor", 0)) & 1
        phase = int(evt.get("phase", 0))
        kind = int(evt.get("event_kind", 6))
        if kind < 0 or kind >= 7:
            kind = 6

        h[0] = 1.0 if actor == me else 0.0
        delta = (turn_count - evt_turn) if turn_count >= evt_turn else 0
        h[1] = _clamp_f(min(delta, 10) / 10.0, 0.0, 1.0)
        p_idx = _PHASE_INDEX.get(phase, -1)
        if 0 <= p_idx < 6:
            h[2 + p_idx] = 1.0
        h[8 + kind] = 1.0

        # Strict FoW guard: NEVER decode card_code for set/facedown events (kind == 4)
        code = int(evt.get("card_code", 0))
        if kind != 4 and code != 0 and self.ir_db is not None:
            ir = self.ir_db.find(code)
            if ir is not None:
                is_monster = (ir.type & TYPE_MONSTER) != 0
                is_spell = (ir.type & TYPE_SPELL) != 0
                is_trap = (ir.type & TYPE_TRAP) != 0
                h[15] = 1.0 if is_monster else 0.0
                h[16] = 1.0 if is_spell else 0.0
                h[17] = 1.0 if is_trap else 0.0
                h[18] = 1.0 if ir.is_handtrap else 0.0
                ops = ir.op_actions
                h[19] = (
                    1.0
                    if (
                        "NEGATE" in ir.categories
                        or "DISABLE" in ir.categories
                        or "NEGATE_ACTIVATION" in ops
                        or "NEGATE_EFFECT" in ops
                    )
                    else 0.0
                )
                h[20] = 1.0 if "DESTROY" in ir.categories else 0.0
                is_reflect = is_monster and ir.atk == 0 and ir.def_ == 0 and ("DAMAGE" in ir.categories)
                if not is_reflect:
                    for sc in ir.setcodes:
                        fam = sc & 0xFFF
                        if fam in (0x18D, 0x1A5):
                            is_reflect = True
                            break
                h[21] = 1.0 if is_reflect else 0.0
                is_equip_spell = is_spell and ((ir.type & TYPE_EQUIP) != 0)
                h[22] = 1.0 if ((not is_equip_spell) and ("DAMAGE" in ir.categories)) else 0.0

        h[23] = _clamp_f(int(evt.get("chain_depth", 0)) / 6.0, 0.0, 1.0)
        for i in range(HISTORY_DIM):
            h[i] = _round4(float(h[i]))
        return h

    def encode(
        self,
        state: Dict[str, Any],
        decision_type: str,
        cancelable: bool,
        legal_actions: Sequence[Dict[str, Any]],
        public_history: Sequence[Dict[str, Any]],
        turn_summon_count: int = 0,
        min_select: int = 0,
        max_select: int = 0,
        hint_msg: int = 0,
        cand_self_count: int = 0,
        cand_opp_count: int = 0,
        cand_deck_gy_count: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert_state_fow_safe(state)
        g = self._encode_global(
            state,
            public_history,
            turn_summon_count=turn_summon_count,
            decision_type=decision_type,
            cancelable=cancelable,
            min_select=min_select,
            max_select=max_select,
            hint_msg=hint_msg,
            cand_self_count=cand_self_count,
            cand_opp_count=cand_opp_count,
            cand_deck_gy_count=cand_deck_gy_count,
            legal_actions=legal_actions,
        )

        me = int(state.get("perspective_player", 0)) & 1
        raw_hopt = state.get("used_hopt_codes", [[], []])
        used_hopt: Tuple[Set[int], Set[int]] = (
            set(int(c) & 0x7FFFFFFF for c in (raw_hopt[0] if len(raw_hopt) > 0 else ())),
            set(int(c) & 0x7FFFFFFF for c in (raw_hopt[1] if len(raw_hopt) > 1 else ())),
        )
        cards = state.get("field_cards", [])
        ent_rows: List[np.ndarray] = []

        def _push_matching(pred) -> None:
            for c in cards:
                if len(ent_rows) >= MAX_ENTITIES:
                    return
                if pred(c):
                    ent_rows.append(self._encode_entity(c, me, used_hopt))

        _push_matching(lambda c: int(c.get("location", 0)) == LOCATION_MZONE)
        _push_matching(lambda c: int(c.get("location", 0)) == LOCATION_SZONE)
        _push_matching(lambda c: int(c.get("location", 0)) == LOCATION_HAND and (int(c.get("controller", 0)) & 1) == me)
        _push_matching(lambda c: int(c.get("location", 0)) == LOCATION_HAND and (int(c.get("controller", 0)) & 1) != me)
        _push_matching(lambda c: int(c.get("location", 0)) == LOCATION_GRAVE)
        _push_matching(
            lambda c: int(c.get("location", 0)) == LOCATION_REMOVED
            and ((int(c.get("controller", 0)) & 1) == me or not bool(c.get("is_masked", False)))
        )
        _push_matching(lambda c: int(c.get("location", 0)) == LOCATION_EXTRA and (int(c.get("controller", 0)) & 1) == me)

        e = np.stack(ent_rows, axis=0).astype(np.float32) if ent_rows else np.zeros((0, ENTITY_DIM_V2), dtype=np.float32)
        act_rows = [self._encode_action(state, decision_type, cancelable, act) for act in legal_actions]
        a = np.stack(act_rows, axis=0).astype(np.float32) if act_rows else np.zeros((0, ACTION_DIM_V2), dtype=np.float32)

        hist_tail = public_history[-MAX_HISTORY:] if public_history else []
        hist_rows = [self._encode_history_event(state, ev) for ev in hist_tail]
        h = np.stack(hist_rows, axis=0).astype(np.float32) if hist_rows else np.zeros((0, HISTORY_DIM), dtype=np.float32)
        return g, e, a, h


def _match_response_to_action_idx(
    resp: Optional[bytes],
    legal_actions: Sequence[Dict[str, Any]],
    raw_responses: Sequence[Any],
) -> int:
    if resp is None or not legal_actions:
        return -1
    for ai, act in enumerate(legal_actions):
        rb = raw_responses[ai] if ai < len(raw_responses) else None
        if isinstance(rb, (bytes, bytearray)) and len(rb) > 0:
            rb_bytes = bytes(rb)
            if resp == rb_bytes or (len(resp) >= len(rb_bytes) and resp[: len(rb_bytes)] == rb_bytes):
                return ai
        raw_i = act.get("raw_responsei")
        if raw_i is not None and len(resp) >= 4:
            val = struct.unpack_from("<i", resp, 0)[0]
            if val == int(raw_i):
                return ai
    return -1


def extract_from_yrp3d_bytes(
    raw: bytes,
    source_name: str,
    encoder: PythonTensorEncoder,
    gamma: float = 0.995,
    winner_only: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Extract FoW-safe tensorized samples directly from a live-stream MDPro3 .yrp3d file."""
    parsed = parse_yrp_bytes(raw, source_name=source_name)
    if parsed.get("format") != "yrp3d":
        raise ValueError(f"Expected yrp3d format, got {parsed.get('format')}")
    meta = parsed.get("yrp3d_meta", {})
    winner = meta.get("winner")
    decision_packets = int(meta.get("decision_packets", 0))
    has_embedded = bool(meta.get("has_embedded_yrp", False))

    diag: Dict[str, Any] = {
        "source": source_name,
        "format": "yrp3d",
        "embedded_format": parsed.get("embedded_format"),
        "mode": "yrp3d_live_stream",
        "players": parsed.get("players", []),
        "winner": winner,
        "decision_packets": decision_packets,
        "waiting_packets": int(meta.get("waiting_packets", 0)),
        "num_responses": int(parsed.get("num_responses", 0)),
        "matched_decisions": 0,
        "unmatched_decisions": 0,
        "samples_kept": 0,
        "skipped_reason": "",
    }

    if decision_packets <= 0:
        diag["skipped_reason"] = "observer_stream_no_decision_packets"
        return [], diag
    if not has_embedded:
        diag["skipped_reason"] = "no_embedded_yrp_responses"
        return [], diag
    if winner not in (0, 1):
        diag["skipped_reason"] = "draw_or_unknown_winner"
        return [], diag

    packets, _, _ = iter_yrp3d_packets(raw)
    resps = [bytes.fromhex(h) for h in parsed.get("responses_hex", [])]
    persp = int(meta.get("perspective_player", 0)) & 1
    decks = parsed.get("decks", [])

    board = FoWBoardState(perspective_player=persp)
    if persp < len(decks):
        board.set_deck_codes(decks[persp].get("main", []), decks[persp].get("extra", []))

    resp_idx = 0
    turn_summon_count = 0
    raw_samples: List[Dict[str, Any]] = []
    matched = 0
    unmatched = 0

    for func, payload in packets:
        if func == MSG_NEW_TURN:
            turn_summon_count = 0
        elif func in (MSG_SUMMONED, MSG_SPSUMMONED, MSG_FLIPSUMMONED):
            turn_summon_count += 1
        elif func == MSG_SUMMONING and len(payload) >= 8:
            code = struct.unpack_from("<I", payload, 0)[0]
            con = payload[4] & 1
            board.push_history(con, 1, code, 0)
        elif func == MSG_ATTACK and len(payload) >= 4:
            con = payload[0] & 1
            board.push_history(con, 3, 0, 0)
        elif func == MSG_CHAIN_DISABLED:
            board.push_history(board.turn_player, 5, 0, len(board.current_chain))

        if func == YRP3D_MSG_WAITING:
            resp_idx += 1
            continue
        if func == YRP3D_MSG_RETRY:
            # Server rejected previous response; rewind resp_idx (embedded .yrp only stores accepted responses)
            resp_idx = max(0, resp_idx - 1)
            if raw_samples and raw_samples[-1].get("step_pos") == resp_idx:
                raw_samples.pop()
                matched = max(0, matched - 1)
            continue

        dec = parse_game_msg_decision(func, payload, board)
        if func not in YRP3D_DECISION_MSGS:
            continue

        step_pos = resp_idx
        resp = resps[resp_idx] if resp_idx < len(resps) else None
        resp_idx += 1

        if dec is None:
            unmatched += 1
            continue

        legal_actions = dec.get("legal_actions", [])
        raw_responses = dec.get("raw_responses", [])
        if not legal_actions:
            unmatched += 1
            continue

        aidx = _match_response_to_action_idx(resp, legal_actions, raw_responses)
        if aidx < 0:
            unmatched += 1
            continue

        matched += 1
        state_json = board.export_state_json()
        player = int(dec.get("player", persp)) & 1
        decision_type = str(dec.get("decision_type", "IdleCmd"))
        cancelable = bool(dec.get("cancelable", False))
        g, e, a, h = encoder.encode(
            state=state_json,
            decision_type=decision_type,
            cancelable=cancelable,
            legal_actions=legal_actions,
            public_history=board.public_history,
            turn_summon_count=turn_summon_count,
            min_select=int(dec.get("min_select", 0) or 0),
            max_select=int(dec.get("max_select", 0) or 0),
            hint_msg=int(dec.get("hint_msg", 0) or 0),
            cand_self_count=int(dec.get("cand_self_count", 0) or 0),
            cand_opp_count=int(dec.get("cand_opp_count", 0) or 0),
            cand_deck_gy_count=int(dec.get("cand_deck_gy_count", 0) or 0),
        )
        raw_samples.append(
            {
                "match_id": int(parsed["match_id"]),
                "player": player,
                "step_pos": step_pos,
                "global": g,
                "entities": e,
                "actions": a,
                "history": h,
                "action_idx": int(aidx),
            }
        )

    total_horizon = max(len(resps), (raw_samples[-1]["step_pos"] + 1) if raw_samples else 1)
    kept: List[Dict[str, Any]] = []
    for item in raw_samples:
        r_final = 1.0 if item["player"] == int(winner) else -1.0
        dist = max(0, total_horizon - 1 - int(item["step_pos"]))
        z = round(r_final * (gamma ** dist), 6)
        if winner_only and z <= 0.0:
            continue
        item["z"] = float(z)
        kept.append(item)

    diag["matched_decisions"] = matched
    diag["unmatched_decisions"] = unmatched
    diag["samples_kept"] = len(kept)
    return kept, diag


def _write_temp_ydk(path: Path, deck: Dict[str, List[int]]) -> None:
    lines = ["#created by yrp_to_shard", "#main"]
    lines.extend(str(int(c)) for c in deck.get("main", []))
    lines.append("#extra")
    lines.extend(str(int(c)) for c in deck.get("extra", []))
    lines.append("!side")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _to_cli_rel_path(path: Path, repo_root: Path) -> str:
    """Return a repo-relative POSIX path when possible to avoid MinGW non-ASCII path issues."""
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _format_action_label(act: Dict[str, Any]) -> str:
    code = int(act.get("card_code", 0) or 0)
    cat = str(act.get("category") or "")
    if code != 0:
        return f"{cat}:{code}"
    return cat if cat else f"action_{int(act.get('action_id', 0))}"


def _extract_top_blunders(
    curve: List[Dict[str, Any]],
    blunders: List[Dict[str, Any]],
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """Return up to `limit` worst win-prob drops (preferring flagged blunders)."""
    pool = blunders if blunders else [
        c for c in curve if float(c.get("delta_win_prob", 0.0) or 0.0) < 0.0
    ]
    if not pool:
        return []
    ranked = sorted(
        pool,
        key=lambda e: float(e.get("delta_win_prob", 0.0) or 0.0),
    )
    return ranked[: max(1, int(limit))]


def _annotate_headless_replay_result(
    result: Dict[str, Any],
    replay_path: Path,
    parsed: Dict[str, Any],
) -> Dict[str, Any]:
    result["ok"] = bool(result.get("ok", True))
    result["analysis_source"] = "headless_replay"
    result["source_yrp"] = str(replay_path)
    src_fmt = str(parsed.get("format") or replay_path.suffix.lstrip(".").lower())
    result["source_format"] = src_fmt
    if src_fmt == "yrp3d" and parsed.get("embedded_format"):
        result["embedded_format"] = str(parsed.get("embedded_format") or "")
    if "players" not in result and isinstance(parsed.get("players"), list):
        result["players"] = parsed["players"]
    curve = result.get("win_prob_curve") if isinstance(result.get("win_prob_curve"), list) else []
    blunders = result.get("blunders") if isinstance(result.get("blunders"), list) else []
    result["top_blunders"] = _extract_top_blunders(curve, blunders, limit=3)
    stopped_step = int(result.get("replay_stopped_step", -1))
    if stopped_step >= 0:
        result["partial_replay"] = True
        result["warning"] = (
            f"Headless replay stopped early at step {stopped_step} "
            f"(evaluated {result.get('total_steps', 0)}/{result.get('input_responses', 0)} responses). "
            "This commonly occurs for yrp2 seed_sequence or observer/puzzle replays in single-seed "
            "headless_harness; win_prob_curve and blunders are partial."
        )
    else:
        result["partial_replay"] = False
    return result


def _analyze_yrp3d_msg_stream(
    raw_bytes: bytes,
    parsed: Dict[str, Any],
    replay_path: Path,
    harness: Path,
    model_path: Path,
    blunder_threshold: float,
    repo_root: Path,
    top_k: int = 3,
    agent_mode: str = "onnx_pv",
) -> Dict[str, Any]:
    """Path B: analyze a client-perspective .yrp3d MSG_* stream via FoWBoardState + persistent --advise-stdio."""
    from ygo_tcp_bridge import HarnessAdvisor

    meta = parsed.get("yrp3d_meta", {})
    packets, _, _ = iter_yrp3d_packets(raw_bytes)
    resps = [bytes.fromhex(h) for h in parsed.get("responses_hex", []) if isinstance(h, str)]
    persp = int(meta.get("perspective_player", 0)) & 1
    decks = parsed.get("decks", [])
    blunder_thresh = -blunder_threshold if blunder_threshold > 0.0 else blunder_threshold

    board = FoWBoardState(perspective_player=persp)
    if persp < len(decks) and isinstance(decks[persp], dict):
        board.set_deck_codes(decks[persp].get("main", []), decks[persp].get("extra", []))

    prev_wp: List[float] = [0.5, 0.5]
    has_prev_wp: List[bool] = [False, False]
    prev_snapshots: List[Tuple[int, float, bool]] = []
    curve: List[Dict[str, Any]] = []
    blunders: List[Dict[str, Any]] = []

    resp_idx = 0
    orig_cwd = Path.cwd()
    need_chdir = orig_cwd.resolve() != repo_root.resolve()
    if need_chdir:
        os.chdir(str(repo_root))
    advisor = HarnessAdvisor(
        harness_path=_to_cli_rel_path(harness, repo_root),
        model_path=_to_cli_rel_path(model_path, repo_root),
        top_k=max(1, int(top_k)),
        agent_mode=agent_mode,
        serve_state_path="",
    )
    try:
        for func, payload in packets:
            if func == MSG_NEW_TURN:
                pass
            elif func == MSG_SUMMONING and len(payload) >= 8:
                code = struct.unpack_from("<I", payload, 0)[0]
                con = payload[4] & 1
                board.push_history(con, 1, code, 0)
            elif func == MSG_ATTACK and len(payload) >= 4:
                con = payload[0] & 1
                board.push_history(con, 3, 0, 0)
            elif func == MSG_CHAIN_DISABLED:
                board.push_history(board.turn_player, 5, 0, len(board.current_chain))

            if func == YRP3D_MSG_WAITING:
                resp_idx += 1
                continue
            if func == YRP3D_MSG_RETRY:
                resp_idx = max(0, resp_idx - 1)
                if curve and curve[-1].get("step") == resp_idx:
                    popped = curve.pop()
                    if blunders and blunders[-1].get("step") == resp_idx:
                        blunders.pop()
                    if prev_snapshots:
                        snap_p, snap_wp, snap_has = prev_snapshots.pop()
                        prev_wp[snap_p] = snap_wp
                        has_prev_wp[snap_p] = snap_has
                    else:
                        p_idx = int(popped.get("player", persp)) & 1
                        has_prev_wp[p_idx] = False
                        prev_wp[p_idx] = 0.5
                continue

            dec = parse_game_msg_decision(func, payload, board)
            if func not in YRP3D_DECISION_MSGS:
                continue

            step_pos = resp_idx
            resp = resps[resp_idx] if resp_idx < len(resps) else None
            resp_idx += 1

            if dec is None:
                continue
            legal_actions = dec.get("legal_actions", [])
            raw_responses = dec.get("raw_responses", [])
            if not legal_actions:
                continue

            p = int(dec.get("player", persp)) & 1
            advice = advisor.advise(board, dec)
            wp = float(advice.get("root_win_prob", 0.5))
            delta = (wp - prev_wp[p]) if has_prev_wp[p] else 0.0

            rec_id = int(advice.get("recommended_action_id", legal_actions[0].get("action_id", 0)))
            action_id_to_idx: Dict[int, int] = {}
            legal_actions_out: List[Dict[str, Any]] = []
            for ai, act in enumerate(legal_actions):
                aid = int(act.get("action_id", ai))
                action_id_to_idx[aid] = ai
                legal_actions_out.append({
                    "idx": ai,
                    "label": _format_action_label(act),
                    "category": str(act.get("category", "")),
                    "card_code": int(act.get("card_code", 0) or 0),
                })
            top1_idx = action_id_to_idx.get(rec_id, 0)
            top1_label = _format_action_label(legal_actions[top1_idx])

            top_k_out: List[Dict[str, Any]] = []
            for cand in (advice.get("candidates") or []):
                cid = int(cand.get("action_id", -1))
                cidx = action_id_to_idx.get(cid, -1)
                if cidx >= 0:
                    top_k_out.append({
                        "idx": cidx,
                        "label": _format_action_label(legal_actions[cidx]),
                        "prob": round(float(cand.get("prior", 0.0) or 0.0), 6),
                    })

            chosen_idx = _match_response_to_action_idx(resp, legal_actions, raw_responses)
            if 0 <= chosen_idx < len(legal_actions):
                chosen_label = _format_action_label(legal_actions[chosen_idx])
                matched_top1 = chosen_idx == top1_idx
            else:
                chosen_label = "raw_response"
                matched_top1 = False

            entry = {
                "step": step_pos,
                "turn": int(board.turn_count),
                "phase": int(board.phase),
                "player": p,
                "decision_type": str(dec.get("decision_type", "IdleCmd")),
                "chosen_action_idx": int(chosen_idx),
                "win_prob": round(wp, 6),
                "chosen_action": chosen_label,
                "top1_action": top1_label,
                "delta_win_prob": round(delta, 6),
                "legal_actions": legal_actions_out,
                "top_k": top_k_out,
            }
            curve.append(entry)
            prev_snapshots.append((p, prev_wp[p], has_prev_wp[p]))

            if has_prev_wp[p] and delta <= blunder_thresh and not matched_top1:
                blunders.append(entry)
            prev_wp[p] = wp
            has_prev_wp[p] = True
    finally:
        advisor.close()
        if need_chdir:
            os.chdir(str(orig_cwd))

    raw_winner = meta.get("winner")
    winner = int(raw_winner) if raw_winner in (0, 1) else -1
    return {
        "ok": True,
        "analysis_source": "yrp3d_stream",
        "partial_replay": False,
        "model_path": _to_cli_rel_path(model_path, repo_root),
        "source_yrp": str(replay_path),
        "source_format": "yrp3d_msg_stream",
        "embedded_format": str(parsed.get("embedded_format") or ""),
        "players": parsed.get("players", []),
        "total_steps": len(curve),
        "input_responses": len(resps),
        "turns": int(board.turn_count),
        "winner": winner,
        "replay_stopped_step": -1,
        "fog_of_war_violations": 0,
        "blunder_threshold": blunder_thresh,
        "win_prob_curve": curve,
        "blunders": blunders,
        "top_blunders": _extract_top_blunders(curve, blunders, limit=3),
    }


def _run_headless_analyze_json_safe(
    parsed: Dict[str, Any],
    replay_path: Path,
    harness: Path,
    model_path: Path,
    blunder_threshold: float,
    repo_root: Path,
    tmp_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run headless_harness.exe --analyze-yrp-json using a repo-relative ASCII temp file."""
    safe_dir = Path(tmp_dir) if tmp_dir is not None else (repo_root / "data" / "replays")
    safe_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = safe_dir / f".tmp_analyze_{os.urandom(6).hex()}.json"
    try:
        tmp_path.write_text(json.dumps(parsed, ensure_ascii=False), encoding="utf-8")
        tmp_arg = _to_cli_rel_path(tmp_path, repo_root)
        cmd = [
            _to_cli_rel_path(harness, repo_root),
            "--analyze-yrp-json", tmp_arg,
            "--p0-onnx-model", _to_cli_rel_path(model_path, repo_root),
            "--blunder-threshold", f"{blunder_threshold:g}",
        ]
        proc = subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            cwd=str(repo_root),
            timeout=120,
            encoding="utf-8",
            errors="replace",
            env=_cpu_worker_env(),
        )
        if proc.returncode != 0:
            err = (proc.stdout or proc.stderr or "").strip()[:500]
            raise RuntimeError(f"analyze_replay failed (rc={proc.returncode}): {err}")
        stdout = (proc.stdout or "").strip()
        if not stdout:
            raise RuntimeError(f"analyze_replay returned empty stdout: {(proc.stderr or '')[:400]}")
        idx = stdout.rfind("\n{")
        blob = stdout[idx + 1 :] if idx >= 0 else stdout
        result = json.loads(blob)
        return _annotate_headless_replay_result(result, replay_path, parsed)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def analyze_replay_compat(
    replay_path: Path | str,
    harness_exe: Optional[Path | str] = None,
    model_onnx: Optional[Path | str] = None,
    blunder_threshold: float = -0.15,
    top_k: int = 3,
    agent_mode: str = "onnx_pv",
    repo_root: Optional[Path | str] = None,
    tmp_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Unified replay analyzer supporting .yrp, .yrp2, and MDPro3 .yrp3d transparently.

    - Standard .yrp / .yrp2: invokes `headless_harness.exe --analyze-yrp-json` via a
      repo-relative ASCII temp file under `data/replays/.tmp_analyze_<rand>.json`.
    - .yrp3d dual-path routing:
      * Path A (embedded .yrp / reconstructable seed+responses): uses headless_harness
        when no client-perspective decision stream requires yrp2 multi-seed replay.
      * Path B (MSG_* 3D stream fallback): replays client-perspective decisions through
        FoWBoardState + persistent `HarnessAdvisor` (`--advise-stdio`), returning the
        exact same schema with `source_format="yrp3d_msg_stream"`.
    """
    root = Path(repo_root).resolve() if repo_root is not None else _SCRIPTS_DIR.parent.resolve()
    rep_p = Path(replay_path)
    if not rep_p.is_file():
        raise FileNotFoundError(f"Replay not found: {rep_p}")

    harness_p = Path(harness_exe) if harness_exe is not None else (root / DEFAULT_HARNESS)
    if not harness_p.is_absolute():
        harness_p = root / harness_p
    if not harness_p.is_file():
        raise FileNotFoundError(f"Harness not found: {harness_p}")

    model_str = str(model_onnx).strip() if model_onnx is not None else ""
    if model_str:
        model_p = Path(model_str)
        if not model_p.is_absolute():
            model_p = root / model_p
    else:
        model_p = root / DEFAULT_MODEL

    raw_bytes = rep_p.read_bytes()
    parsed = parse_yrp_bytes(raw_bytes, source_name=rep_p.name)
    safe_tmp_dir = Path(tmp_dir) if tmp_dir is not None else None

    if parsed.get("format") != "yrp3d":
        return _run_headless_analyze_json_safe(
            parsed=parsed,
            replay_path=rep_p,
            harness=harness_p,
            model_path=model_p,
            blunder_threshold=blunder_threshold,
            repo_root=root,
            tmp_dir=safe_tmp_dir,
        )

    meta = parsed.get("yrp3d_meta", {})
    has_embedded = bool(meta.get("has_embedded_yrp", False))
    decision_packets = int(meta.get("decision_packets", 0))

    # Client-perspective .yrp3d streams with decision packets (especially yrp2 multi-seed
    # recordings that single-seed headless_harness cannot replay past step 0) route directly
    # to Path B. Observer/embedded recordings without client decision packets route to Path A.
    if decision_packets > 0:
        return _analyze_yrp3d_msg_stream(
            raw_bytes=raw_bytes,
            parsed=parsed,
            replay_path=rep_p,
            harness=harness_p,
            model_path=model_p,
            blunder_threshold=blunder_threshold,
            repo_root=root,
            top_k=top_k,
            agent_mode=agent_mode,
        )

    if has_embedded:
        return _run_headless_analyze_json_safe(
            parsed=parsed,
            replay_path=rep_p,
            harness=harness_p,
            model_path=model_p,
            blunder_threshold=blunder_threshold,
            repo_root=root,
            tmp_dir=safe_tmp_dir,
        )

    raise ValueError(
        f"无法分析 .yrp3d ({rep_p.name})：既不包含可重演的内嵌 .yrp，也不含客户端决策消息流。"
    )


def run_analyze_yrp_json(
    parsed: Dict[str, Any],
    harness: Path,
    model: Optional[Path] = None,
) -> Dict[str, Any]:
    """Invoke build/headless_harness.exe --analyze-yrp-json on a parsed replay dict."""
    if not harness.exists():
        raise FileNotFoundError(f"Harness not found: {harness}")
    tmp_dir = Path(tempfile.mkdtemp(prefix="ygo_analyze_yrp_"))
    try:
        json_path = tmp_dir / "replay.json"
        json_path.write_text(json.dumps(parsed, ensure_ascii=False), encoding="utf-8")
        cmd = [str(harness), "--analyze-yrp-json", str(json_path)]
        if model is not None and model.exists():
            cmd.extend(["--onnx-model", str(model)])
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=_cpu_worker_env(),
        )
        stdout = proc.stdout.strip()
        if not stdout:
            raise RuntimeError(f"--analyze-yrp-json returned empty stdout (rc={proc.returncode}): {proc.stderr[:400]}")
        idx = stdout.rfind("\n{")
        blob = stdout[idx + 1 :] if idx >= 0 else stdout
        res = json.loads(blob)
        if int(res.get("fog_of_war_violations", 0)) != 0:
            raise RuntimeError(f"FoW violation detected by --analyze-yrp-json: {res.get('fog_of_war_violations')}")
        return res
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _match_action_label_idx(target_label: str, legal_actions: Sequence[Dict[str, Any]]) -> int:
    for idx, act in enumerate(legal_actions):
        cat = str(act.get("category", ""))
        code = int(act.get("card_code", 0))
        label = f"{cat}:{code}" if code != 0 else (cat if cat else f"action_{act.get('action_id', idx)}")
        if label == target_label:
            return idx
    return -1


def extract_from_yrp_via_harness(
    parsed: Dict[str, Any],
    harness: Path,
    model: Optional[Path],
    gamma: float = 0.995,
    winner_only: bool = False,
    allow_unresolved: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Extract C++ native tensor samples for .yrp/.yrp2 via --analyze-yrp-json + stdio --dump-dataset."""
    source_name = str(parsed.get("source", "<memory>"))
    diag: Dict[str, Any] = {
        "source": source_name,
        "format": parsed.get("format", "yrp1"),
        "mode": "harness_analyze_and_replay",
        "players": parsed.get("players", []),
        "num_responses": int(parsed.get("num_responses", 0)),
        "samples_kept": 0,
        "skipped_reason": "",
    }
    if not harness.exists():
        diag["skipped_reason"] = f"harness_not_found:{harness}"
        return [], diag

    analysis = run_analyze_yrp_json(parsed, harness=harness, model=model)
    winner = int(analysis.get("winner", -1))
    curve = analysis.get("win_prob_curve", []) or []
    diag["analyze_ok"] = bool(analysis.get("ok", False))
    diag["winner"] = winner
    diag["turns"] = int(analysis.get("turns", 0))
    diag["total_steps"] = int(analysis.get("total_steps", 0))
    diag["replay_stopped_step"] = int(analysis.get("replay_stopped_step", -1))
    diag["blunders"] = len(analysis.get("blunders", []) or [])
    diag["fog_of_war_violations"] = int(analysis.get("fog_of_war_violations", 0))

    if (not allow_unresolved and winner not in (0, 1)) or not curve:
        diag["skipped_reason"] = "unresolved_or_diverged_in_harness"
        return [], diag

    decks = parsed.get("decks", [])
    if len(decks) < 2 or not decks[0].get("main") or not decks[1].get("main"):
        diag["skipped_reason"] = "missing_decks"
        return [], diag

    tmp_dir = Path(tempfile.mkdtemp(prefix="ygo_yrp_replay_"))
    try:
        d0_path = tmp_dir / "deck0.ydk"
        d1_path = tmp_dir / "deck1.ydk"
        dump_jsonl = tmp_dir / "dump.jsonl"
        _write_temp_ydk(d0_path, decks[0])
        _write_temp_ydk(d1_path, decks[1])

        cmd = [
            str(harness),
            "--matches",
            "1",
            "--no-shuffle-on-start",
            "--seed",
            str(int(parsed.get("seed", 42))),
            "--deck0",
            str(d0_path),
            "--deck1",
            str(d1_path),
            "--p0-agent",
            "stdio",
            "--p1-agent",
            "stdio",
            "--gamma",
            f"{gamma:.6f}",
            "--dump-dataset",
            str(dump_jsonl),
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=_cpu_worker_env(),
        )
        assert proc.stdin is not None and proc.stdout is not None
        step_cursor = 0
        matched_steps = 0
        for line in proc.stdout:
            s = line.strip()
            if not s or not s.startswith("{"):
                continue
            try:
                msg = json.loads(s)
            except json.JSONDecodeError:
                continue
            mtype = msg.get("type")
            if mtype == "decision_request":
                legal = msg.get("encoded_state", {}).get("legal_actions", [])
                chosen_idx = 0
                if step_cursor < len(curve):
                    c_entry = curve[step_cursor]
                    raw_cidx = c_entry.get("chosen_action_idx")
                    if isinstance(raw_cidx, int) and 0 <= raw_cidx < len(legal):
                        chosen_idx = raw_cidx
                        matched_steps += 1
                    else:
                        target_label = str(c_entry.get("chosen_action", ""))
                        found = _match_action_label_idx(target_label, legal)
                        if found >= 0:
                            chosen_idx = found
                            matched_steps += 1
                step_cursor += 1
                proc.stdin.write(json.dumps({"action_index": chosen_idx}) + "\n")
                proc.stdin.flush()
            elif mtype == "match_end":
                break
        proc.stdin.close()
        proc.wait(timeout=30)

        if not dump_jsonl.exists() or dump_jsonl.stat().st_size == 0:
            diag["skipped_reason"] = "empty_harness_dump"
            return [], diag

        samples, j_diag = extract_from_tensor_jsonl(
            dump_jsonl,
            winner_only=winner_only,
            override_match_id=int(parsed["match_id"]),
        )
        diag["matched_stdio_steps"] = matched_steps
        diag["samples_kept"] = len(samples)
        diag["jsonl_skipped_nonfinite"] = j_diag.get("skipped_nonfinite", 0)
        return samples, diag
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _normalize_global_48(raw_g: Any) -> np.ndarray:
    g = np.asarray(raw_g, dtype=np.float32)
    if g.shape == (GLOBAL_DIM_V4,):
        return g
    if g.shape in ((32,), (GLOBAL_DIM_V2,), (GLOBAL_DIM_V3,)):
        out = np.zeros((GLOBAL_DIM_V4,), dtype=np.float32)
        out[: g.shape[0]] = g
        return out
    raise ValueError(f"Unsupported global feature shape: {g.shape}")


def _normalize_entities(raw_e: Any) -> np.ndarray:
    if raw_e is None or len(raw_e) == 0:
        return np.zeros((0, ENTITY_DIM_V2), dtype=np.float32)
    e = np.asarray(raw_e, dtype=np.float32)
    if e.ndim == 2 and e.shape[1] == ENTITY_DIM_V2:
        return e
    if e.ndim == 2 and e.shape[1] == ENTITY_DIM:
        out = np.zeros((e.shape[0], ENTITY_DIM_V2), dtype=np.float32)
        out[:, :ENTITY_DIM] = e
        return out
    raise ValueError(f"Unsupported entities feature shape: {e.shape}")


def _normalize_actions(raw_a: Any) -> np.ndarray:
    a = np.asarray(raw_a, dtype=np.float32)
    if a.ndim == 2 and a.shape[1] == ACTION_DIM_V2:
        return a
    if a.ndim == 2 and a.shape[1] == ACTION_DIM:
        out = np.zeros((a.shape[0], ACTION_DIM_V2), dtype=np.float32)
        out[:, :ACTION_DIM] = a
        return out
    raise ValueError(f"Unsupported actions feature shape: {a.shape}")


def _normalize_history_24(raw_h: Any) -> np.ndarray:
    if raw_h is None:
        return np.zeros((0, HISTORY_DIM), dtype=np.float32)
    h = np.asarray(raw_h, dtype=np.float32)
    if h.ndim == 1 and h.size == 0:
        return np.zeros((0, HISTORY_DIM), dtype=np.float32)
    if h.ndim != 2 or (h.shape[0] > 0 and h.shape[1] != HISTORY_DIM):
        raise ValueError(f"Unsupported history shape: {h.shape}")
    if h.shape[0] > MAX_HISTORY:
        h = h[-MAX_HISTORY:]
    return h


def extract_from_tensor_jsonl(
    jsonl_path: Path,
    winner_only: bool = False,
    override_match_id: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load tensorized BC / harness --dump-dataset JSONL rows."""
    samples: List[Dict[str, Any]] = []
    skipped_nonfinite = 0
    skipped_skeleton = 0
    total_lines = 0

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            total_lines += 1
            row = json.loads(s)
            if "global" not in row or "actions" not in row or "action_idx" not in row or "z" not in row:
                skipped_skeleton += 1
                continue
            z = float(row["z"])
            if winner_only and z <= 0.0:
                continue
            g = _normalize_global_48(row["global"])
            try:
                e = _normalize_entities(row.get("entities", []))
                a = _normalize_actions(row["actions"])
            except ValueError:
                skipped_nonfinite += 1
                continue
            h = _normalize_history_24(row.get("history"))
            aidx = int(row["action_idx"])
            if (
                a.ndim != 2
                or a.shape[0] <= 0
                or a.shape[1] != ACTION_DIM_V2
                or e.ndim != 2
                or (e.shape[0] > 0 and e.shape[1] != ENTITY_DIM_V2)
                or aidx < 0
                or aidx >= a.shape[0]
            ):
                skipped_nonfinite += 1
                continue
            if not (
                math.isfinite(z)
                and np.all(np.isfinite(g))
                and np.all(np.isfinite(e))
                and np.all(np.isfinite(a))
                and np.all(np.isfinite(h))
            ):
                skipped_nonfinite += 1
                continue
            mid = override_match_id if override_match_id is not None else int(row.get("match_id", 1))
            sample_item: Dict[str, Any] = {
                "match_id": mid & 0xFFFFFFFFFFFFFFFF,
                "global": g,
                "entities": e,
                "actions": a,
                "history": h,
                "action_idx": aidx,
                "z": float(z),
            }
            if "aux_opp_handtrap" in row:
                sample_item["aux_opp_handtrap"] = float(row.get("aux_opp_handtrap", 0.0))
                sample_item["aux_opp_ht_valid"] = float(row.get("aux_opp_ht_valid", 1.0))
            if "aux_resource_delta" in row:
                sample_item["aux_resource_delta"] = float(row.get("aux_resource_delta", 0.0))
                sample_item["aux_res_valid"] = float(row.get("aux_res_valid", 1.0))
            if "policy_mask" in row:
                pm_val = float(row.get("policy_mask", 1.0))
                if not math.isfinite(pm_val):
                    skipped_nonfinite += 1
                    continue
                sample_item["policy_mask"] = pm_val
            if "policy_target" in row and row["policy_target"] is not None:
                raw_pt = row["policy_target"]
                if isinstance(raw_pt, (list, tuple, np.ndarray)) and len(raw_pt) == a.shape[0]:
                    pt_arr = np.asarray(raw_pt, dtype=np.float32)
                    if np.all(np.isfinite(pt_arr)):
                        sample_item["policy_target"] = pt_arr
                    else:
                        skipped_nonfinite += 1
                        continue
            samples.append(sample_item)

    diag = {
        "source": str(jsonl_path),
        "format": "tensor_jsonl",
        "mode": "jsonl_direct",
        "total_lines": total_lines,
        "skipped_skeleton": skipped_skeleton,
        "skipped_nonfinite": skipped_nonfinite,
        "samples_kept": len(samples),
    }
    return samples, diag


def pack_samples_to_csr_npz(
    samples: Sequence[Dict[str, Any]],
    out_npz: Path,
    include_correction_keys: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Pack sample dicts into an atomic, train_pv_smoke-compatible CSR .npz shard."""
    if not samples:
        raise RuntimeError("No valid training samples collected; cannot write empty CSR shard.")

    g_list: List[np.ndarray] = []
    e_list: List[np.ndarray] = []
    a_list: List[np.ndarray] = []
    h_list: List[np.ndarray] = []
    e_offsets: List[int] = [0]
    a_offsets: List[int] = [0]
    h_offsets: List[int] = [0]
    aidx_list: List[int] = []
    z_list: List[float] = []
    mid_list: List[int] = []
    aux_ht_list: List[float] = []
    aux_ht_v_list: List[float] = []
    aux_rd_list: List[float] = []
    aux_rd_v_list: List[float] = []
    pol_mask_list: List[float] = []
    val_mask_list: List[float] = []
    is_corr_list: List[float] = []
    pol_tgt_list: List[np.ndarray] = []
    has_corr_meta = bool(include_correction_keys)

    for s in samples:
        g = _normalize_global_48(s["global"])
        e = _normalize_entities(s["entities"])
        a = _normalize_actions(s["actions"])
        h = np.asarray(s["history"], dtype=np.float32)
        aidx = int(s["action_idx"])
        z = float(s["z"])
        mid = int(s["match_id"]) & 0xFFFFFFFFFFFFFFFF

        if g.shape != (GLOBAL_DIM_V4,):
            raise ValueError(f"Invalid global shape: {g.shape}")
        if e.ndim != 2 or e.shape[1] != ENTITY_DIM_V2:
            raise ValueError(f"Invalid entities shape: {e.shape}")
        if a.ndim != 2 or a.shape[0] <= 0 or a.shape[1] != ACTION_DIM_V2:
            raise ValueError(f"Invalid actions shape: {a.shape}")
        if h.ndim != 2 or h.shape[1] != HISTORY_DIM:
            raise ValueError(f"Invalid history shape: {h.shape}")
        if aidx < 0 or aidx >= a.shape[0]:
            raise ValueError(f"Out-of-range action_idx={aidx} for num_actions={a.shape[0]}")
        if not (
            math.isfinite(z)
            and -1.00001 <= z <= 1.00001
            and np.all(np.isfinite(g))
            and np.all(np.isfinite(e))
            and np.all(np.isfinite(a))
            and np.all(np.isfinite(h))
        ):
            raise ValueError("Non-finite or out-of-range tensor/z value in sample")

        g_list.append(g)
        if e.shape[0] > 0:
            e_list.append(e)
        a_list.append(a)
        if h.shape[0] > 0:
            h_list.append(h)
        e_offsets.append(e_offsets[-1] + int(e.shape[0]))
        a_offsets.append(a_offsets[-1] + int(a.shape[0]))
        h_offsets.append(h_offsets[-1] + int(h.shape[0]))
        aidx_list.append(aidx)
        z_list.append(z)
        mid_list.append(mid)
        aux_ht_list.append(float(s.get("aux_opp_handtrap", 0.0)))
        aux_ht_v_list.append(float(s.get("aux_opp_ht_valid", 0.0)) if "aux_opp_handtrap" in s else 0.0)
        aux_rd_list.append(float(s.get("aux_resource_delta", 0.0)))
        aux_rd_v_list.append(float(s.get("aux_res_valid", 0.0)) if "aux_resource_delta" in s else 0.0)
        pm_val = float(s.get("policy_mask", 1.0))
        pol_mask_list.append(pm_val if math.isfinite(pm_val) else 1.0)
        if "val_mask" in s or "is_correction" in s:
            has_corr_meta = True
        vm_val = float(s.get("val_mask", 1.0))
        val_mask_list.append(vm_val if math.isfinite(vm_val) else 1.0)
        ic_val = float(s.get("is_correction", 0.0))
        is_corr_list.append(ic_val if math.isfinite(ic_val) else 0.0)
        raw_pt = s.get("policy_target")
        if raw_pt is not None:
            pt_arr = np.asarray(raw_pt, dtype=np.float32)
            if pt_arr.shape == (a.shape[0],) and np.all(np.isfinite(pt_arr)):
                pol_tgt_list.append(pt_arr)
            else:
                pol_tgt_list.append(np.zeros((a.shape[0],), dtype=np.float32))
        else:
            pol_tgt_list.append(np.zeros((a.shape[0],), dtype=np.float32))

    csr: Dict[str, np.ndarray] = {
        "globals": np.stack(g_list, axis=0).astype(np.float32),
        "entities": np.concatenate(e_list, axis=0).astype(np.float32)
        if e_offsets[-1] > 0
        else np.zeros((0, ENTITY_DIM_V2), dtype=np.float32),
        "entity_offsets": np.asarray(e_offsets, dtype=np.int64),
        "actions": np.concatenate(a_list, axis=0).astype(np.float32),
        "action_offsets": np.asarray(a_offsets, dtype=np.int64),
        "histories": np.concatenate(h_list, axis=0).astype(np.float32)
        if h_offsets[-1] > 0
        else np.zeros((0, HISTORY_DIM), dtype=np.float32),
        "history_offsets": np.asarray(h_offsets, dtype=np.int64),
        "action_idx": np.asarray(aidx_list, dtype=np.int64),
        "z": np.asarray(z_list, dtype=np.float32),
        "match_id": np.asarray(mid_list, dtype=np.uint64),
        "aux_opp_handtrap": np.asarray(aux_ht_list, dtype=np.float32),
        "aux_opp_ht_valid": np.asarray(aux_ht_v_list, dtype=np.float32),
        "aux_resource_delta": np.asarray(aux_rd_list, dtype=np.float32),
        "aux_res_valid": np.asarray(aux_rd_v_list, dtype=np.float32),
        "policy_mask": np.asarray(pol_mask_list, dtype=np.float32),
        "policy_targets": np.concatenate(pol_tgt_list, axis=0).astype(np.float32)
        if a_offsets[-1] > 0
        else np.zeros((0,), dtype=np.float32),
    }
    if has_corr_meta:
        csr["val_mask"] = np.asarray(val_mask_list, dtype=np.float32)
        csr["is_correction"] = np.asarray(is_corr_list, dtype=np.float32)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_suffix(".tmp.npz")
    np.savez(tmp_npz, **csr)
    os.replace(tmp_npz, out_npz)

    z_arr = csr["z"]
    ent_counts = np.diff(csr["entity_offsets"])
    act_counts = np.diff(csr["action_offsets"])
    hist_counts = np.diff(csr["history_offsets"])
    stats = {
        "out_npz": str(out_npz),
        "cache_size_mb": round(out_npz.stat().st_size / (1024 * 1024), 4),
        "total_samples": int(z_arr.shape[0]),
        "total_matches": int(np.unique(csr["match_id"]).shape[0]),
        "global_dim": int(csr["globals"].shape[1]),
        "avg_entities": round(float(ent_counts.mean()), 3),
        "avg_actions": round(float(act_counts.mean()), 3),
        "avg_history": round(float(hist_counts.mean()), 3),
        "z_min": round(float(z_arr.min()), 6),
        "z_max": round(float(z_arr.max()), 6),
        "z_mean": round(float(z_arr.mean()), 6),
        "z_positive_ratio": round(float((z_arr > 0).mean()), 4),
    }
    return csr, stats


def collect_input_files(inputs: Sequence[str]) -> List[Path]:
    supported = {".yrp", ".yrp2", ".yrp3d", ".jsonl"}
    files: List[Path] = []
    seen: Set[Path] = set()
    for raw in inputs:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Input path not found: {p}")
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                files.append(p)
        elif p.is_dir():
            for child in sorted(p.iterdir(), key=lambda x: x.name.lower()):
                if child.is_file() and child.suffix.lower() in supported:
                    rp = child.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        files.append(child)
    return files


def process_input_file(
    fp: Path,
    encoder: PythonTensorEncoder,
    harness: Path,
    model: Optional[Path],
    gamma: float,
    winner_only: bool,
    analyze_yrp3d: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    suffix = fp.suffix.lower()
    if suffix == ".jsonl":
        return extract_from_tensor_jsonl(fp, winner_only=winner_only)

    raw = fp.read_bytes()
    parsed = parse_yrp_bytes(raw, source_name=fp.name)
    fmt = parsed.get("format")

    if fmt == "yrp3d":
        samples, diag = extract_from_yrp3d_bytes(
            raw=raw,
            source_name=fp.name,
            encoder=encoder,
            gamma=gamma,
            winner_only=winner_only,
        )
        if analyze_yrp3d and parsed.get("yrp3d_meta", {}).get("has_embedded_yrp") and harness.exists():
            try:
                ana = run_analyze_yrp_json(parsed, harness=harness, model=model)
                diag["analyze_yrp_json"] = {
                    "ok": bool(ana.get("ok", False)),
                    "total_steps": int(ana.get("total_steps", 0)),
                    "replay_stopped_step": int(ana.get("replay_stopped_step", -1)),
                    "fog_of_war_violations": int(ana.get("fog_of_war_violations", 0)),
                    "blunders": len(ana.get("blunders", []) or []),
                }
            except Exception as exc:
                diag["analyze_yrp_json_error"] = str(exc)
        if samples:
            return samples, diag
        # Fallback for observer .yrp3d (no live decision packets) that embeds a playable yrp1/yrp2
        if parsed.get("yrp3d_meta", {}).get("has_embedded_yrp") and harness.exists():
            fb_samples, fb_diag = extract_from_yrp_via_harness(
                parsed=parsed,
                harness=harness,
                model=model,
                gamma=gamma,
                winner_only=winner_only,
            )
            diag["observer_harness_fallback"] = fb_diag
            diag["samples_kept"] = len(fb_samples)
            return fb_samples, diag
        return [], diag

    # Standard .yrp / .yrp2 path
    return extract_from_yrp_via_harness(
        parsed=parsed,
        harness=harness,
        model=model,
        gamma=gamma,
        winner_only=winner_only,
    )


def _to_repo_posix(path: Path) -> str:
    """Prefer repo-relative POSIX ASCII path for MinGW/C++ safety."""
    try:
        repo_root = Path(__file__).resolve().parent.parent
        rel = path.resolve().relative_to(repo_root)
        return rel.as_posix()
    except Exception:
        return path.as_posix()


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _load_cdb_card_ids(cdb_path: Path) -> Set[int]:
    if not cdb_path.exists():
        return set()
    uri = f"file:{cdb_path.resolve().as_posix()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    except Exception:
        conn = sqlite3.connect(str(cdb_path), timeout=5.0)
    try:
        cur = conn.execute("SELECT id FROM datas")
        return {int(row[0]) for row in cur.fetchall() if row and row[0] is not None}
    finally:
        conn.close()


def _canonical_deck_hash12(deck: Dict[str, List[int]]) -> str:
    main_sorted = sorted(int(c) for c in deck.get("main", []))
    extra_sorted = sorted(int(c) for c in deck.get("extra", []))
    payload = {"main": main_sorted, "extra": extra_sorted}
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def _validate_and_save_human_deck(
    deck: Dict[str, List[int]],
    decks_out: Path,
    valid_card_ids: Set[int],
) -> Tuple[bool, str, List[int], str]:
    main_codes = [int(c) for c in deck.get("main", [])]
    extra_codes = [int(c) for c in deck.get("extra", [])]
    if not (40 <= len(main_codes) <= 60):
        return False, "", [], f"invalid_main_size:{len(main_codes)}"
    if len(extra_codes) > 15:
        return False, "", [], f"invalid_extra_size:{len(extra_codes)}"
    if any(c <= 0 for c in main_codes + extra_codes):
        return False, "", [], "non_positive_card_code"

    missing: List[int] = []
    if valid_card_ids:
        missing = sorted({c for c in main_codes + extra_codes if c not in valid_card_ids})
        if missing:
            return False, "", missing[:16], f"missing_in_cdb:{len(missing)}"

    deck_hash = _canonical_deck_hash12({"main": main_codes, "extra": extra_codes})
    decks_out.mkdir(parents=True, exist_ok=True)
    out_path = decks_out / f"deck_{deck_hash}.ydk"
    if not out_path.exists():
        lines = ["#created by yrp_to_shard (live human replay)", "#main"]
        lines.extend(str(c) for c in main_codes)
        lines.append("#extra")
        lines.extend(str(c) for c in extra_codes)
        lines.append("!side")
        tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
        tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp_path, out_path)
    return True, _to_repo_posix(out_path), [], ""


def _load_manifest(manifest_path: Path) -> Dict[str, Any]:
    if manifest_path.exists():
        try:
            obj = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(obj, dict) and isinstance(obj.get("replays"), dict):
                return obj
        except Exception:
            pass
    return {"version": 1, "updated_at": "", "replays": {}, "stats": {}}


def _check_diy_sidecar(replay_path: Path) -> Tuple[bool, Dict[str, Any]]:
    """Return (is_diy, meta_dict) if a sibling .meta.json marks the replay as DIY/patched."""
    candidates = [
        replay_path.with_name(replay_path.name + ".meta.json"),
        replay_path.with_suffix(".meta.json"),
    ]
    for mp in candidates:
        if not mp.is_file():
            continue
        try:
            doc = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(doc, dict):
            diy_packs = doc.get("diy_packs")
            diy_patched = bool(doc.get("diy_patched", False))
            if diy_patched or (isinstance(diy_packs, list) and len(diy_packs) > 0) or (
                isinstance(diy_packs, str) and bool(diy_packs.strip())
            ):
                return True, {"sidecar": mp.name, "diy_packs": diy_packs or [], "diy_patched": diy_patched}
    return False, {}


def _find_non_official_deck_cards(parsed: Dict[str, Any], valid_card_ids: Set[int]) -> List[int]:
    if not valid_card_ids:
        return []
    unknown: Set[int] = set()
    for deck in parsed.get("decks", []) or []:
        if not isinstance(deck, dict):
            continue
        for zone in ("main", "extra", "side"):
            for cid in deck.get(zone, []) or []:
                try:
                    cid_i = int(cid) & 0x7FFFFFFF
                except Exception:
                    continue
                if cid_i > 0 and cid_i not in valid_card_ids:
                    unknown.add(cid_i)
    return sorted(unknown)


def _recompute_manifest_stats(manifest: Dict[str, Any]) -> Dict[str, Any]:
    replays = manifest.get("replays", {})
    exported = 0
    skipped_short = 0
    skipped_tag = 0
    skipped_diy = 0
    skipped_other = 0
    total_samples = 0
    l2_total = 0
    uniq_decks: Set[str] = set()
    for rec in replays.values():
        if not isinstance(rec, dict):
            continue
        st = str(rec.get("status", ""))
        if st == "exported":
            exported += 1
            total_samples += int(rec.get("samples", 0) or 0)
            l2_total += int(rec.get("l2_done", 0) or 0)
            for dk in (rec.get("deck0_path"), rec.get("deck1_path")):
                if dk:
                    uniq_decks.add(str(dk))
        elif st == "skipped_short":
            skipped_short += 1
        elif st == "skipped_tag":
            skipped_tag += 1
        elif st == "skipped_diy":
            skipped_diy += 1
        else:
            skipped_other += 1
    stats = {
        "total_seen": len(replays),
        "exported": exported,
        "skipped_short": skipped_short,
        "skipped_tag": skipped_tag,
        "skipped_diy": skipped_diy,
        "skipped_other": skipped_other,
        "total_human_samples": total_samples,
        "unique_decks": len(uniq_decks),
        "l2_completed_total": l2_total,
    }
    manifest["stats"] = stats
    manifest["updated_at"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    return stats


def run_incremental_scan(
    scan_dir: Path,
    out_dir: Path,
    decks_out: Path,
    manifest_path: Path,
    harness: Path,
    model: Optional[Path],
    ir_path: Path,
    cdb_path: Path,
    gamma: float = 0.995,
    min_steps: int = 6,
) -> Dict[str, Any]:
    """Incrementally scan human 1v1 replays, dedup by SHA-256, filter short/tag games,
    export full dual-perspective .csr.npz shards, validate/extract .ydk decks, and update manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    decks_out.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(manifest_path)
    replays_map: Dict[str, Any] = manifest["replays"]

    if not scan_dir.exists():
        stats = _recompute_manifest_stats(manifest)
        _atomic_write_json(manifest_path, manifest)
        return {
            "scan_mode": True,
            "scan_dir": _to_repo_posix(scan_dir),
            "files_found": 0,
            "skipped_dedup": 0,
            "newly_exported": 0,
            "newly_skipped_short": 0,
            "newly_skipped_tag": 0,
            "newly_skipped_diy": 0,
            "newly_skipped_other": 0,
            "stats": stats,
        }

    supported = {".yrp", ".yrp2", ".yrp3d"}
    candidates = [
        p for p in sorted(scan_dir.iterdir(), key=lambda x: x.name.lower())
        if p.is_file() and ".tmp." not in p.name and p.suffix.lower() in supported
    ]

    valid_card_ids: Optional[Set[int]] = None
    encoder: Optional[PythonTensorEncoder] = None

    skipped_dedup = 0
    newly_exported = 0
    newly_skipped_short = 0
    newly_skipped_tag = 0
    newly_skipped_diy = 0
    newly_skipped_other = 0
    dirty = False
    now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    for fp in candidates:
        raw = fp.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        sha8 = sha[:8]
        if sha in replays_map:
            skipped_dedup += 1
            continue

        rel_src = _to_repo_posix(fp)
        base_rec: Dict[str, Any] = {
            "replay_sha256": sha,
            "source_path": rel_src,
            "status": "",
            "shard_path": "",
            "deck0_path": "",
            "deck1_path": "",
            "deck0_valid": False,
            "deck1_valid": False,
            "seed": 0,
            "steps": 0,
            "samples": 0,
            "winner": -1,
            "l2_done": 0,
            "gamma": gamma,
            "updated_at": now_iso,
        }
        is_diy_sidecar, diy_meta = _check_diy_sidecar(fp)
        if is_diy_sidecar:
            base_rec["status"] = "skipped_diy"
            base_rec["reason"] = "diy_sidecar_marker"
            base_rec["diy_meta"] = diy_meta
            replays_map[sha] = base_rec
            newly_skipped_diy += 1
            dirty = True
            continue

        try:
            parsed = parse_yrp_bytes(raw, source_name=fp.name)
        except Exception as exc:
            base_rec["status"] = "skipped_error"
            base_rec["error"] = str(exc)
            replays_map[sha] = base_rec
            newly_skipped_other += 1
            dirty = True
            continue

        base_rec["seed"] = int(parsed.get("seed", 0) or 0)
        base_rec["match_id"] = int(sha[:16], 16)
        parsed["match_id"] = base_rec["match_id"]

        if bool(parsed.get("is_tag", False)):
            base_rec["status"] = "skipped_tag"
            base_rec["reason"] = "tag_2v2_excluded_from_1v1_training"
            replays_map[sha] = base_rec
            newly_skipped_tag += 1
            dirty = True
            continue

        if valid_card_ids is None:
            valid_card_ids = _load_cdb_card_ids(cdb_path)
        non_official_ids = _find_non_official_deck_cards(parsed, valid_card_ids)
        if non_official_ids:
            base_rec["status"] = "skipped_diy"
            base_rec["reason"] = "non_official_card_ids"
            base_rec["non_official_ids"] = non_official_ids[:20]
            replays_map[sha] = base_rec
            newly_skipped_diy += 1
            dirty = True
            continue

        num_resp = int(parsed.get("num_responses", 0) or 0)
        if num_resp < min_steps:
            base_rec["status"] = "skipped_short"
            base_rec["steps"] = num_resp
            base_rec["reason"] = f"responses<{min_steps}"
            replays_map[sha] = base_rec
            newly_skipped_short += 1
            dirty = True
            continue

        if encoder is None:
            ir_cache = CardIRCache(ir_path if ir_path.exists() else None)
            encoder = PythonTensorEncoder(ir_cache)

        try:
            fmt = parsed.get("format")
            if fmt == "yrp3d":
                samples, diag = extract_from_yrp3d_bytes(
                    raw=raw,
                    source_name=fp.name,
                    encoder=encoder,
                    gamma=gamma,
                    winner_only=False,
                )
                if not samples and parsed.get("yrp3d_meta", {}).get("has_embedded_yrp") and harness.exists():
                    samples, diag = extract_from_yrp_via_harness(
                        parsed=parsed,
                        harness=harness,
                        model=model,
                        gamma=gamma,
                        winner_only=False,
                    )
            else:
                samples, diag = extract_from_yrp_via_harness(
                    parsed=parsed,
                    harness=harness,
                    model=model,
                    gamma=gamma,
                    winner_only=False,
                )
        except Exception as exc:
            base_rec["status"] = "skipped_error"
            base_rec["error"] = str(exc)
            replays_map[sha] = base_rec
            newly_skipped_other += 1
            dirty = True
            continue

        total_steps = int(diag.get("total_steps", diag.get("samples_kept", len(samples))) or 0)
        base_rec["steps"] = total_steps
        base_rec["winner"] = int(diag.get("winner", -1) if diag.get("winner") is not None else -1)

        if total_steps < min_steps or len(samples) < min_steps:
            base_rec["status"] = "skipped_short"
            base_rec["reason"] = f"steps={total_steps},samples={len(samples)}<{min_steps}"
            if diag.get("skipped_reason"):
                base_rec["skipped_reason"] = diag["skipped_reason"]
            replays_map[sha] = base_rec
            newly_skipped_short += 1
            dirty = True
            continue

        if not samples:
            base_rec["status"] = "skipped_unresolved"
            base_rec["reason"] = str(diag.get("skipped_reason", "no_samples"))
            replays_map[sha] = base_rec
            newly_skipped_other += 1
            dirty = True
            continue

        shard_path = out_dir / f"human_{sha8}.csr.npz"
        _, csr_stats = pack_samples_to_csr_npz(samples, shard_path)
        base_rec["shard_path"] = _to_repo_posix(shard_path)
        base_rec["samples"] = int(csr_stats["total_samples"])
        base_rec["status"] = "exported"

        decks = parsed.get("decks", [])
        if len(decks) >= 2:
            d0_ok, d0_path, d0_miss, d0_err = _validate_and_save_human_deck(decks[0], decks_out, valid_card_ids)
            d1_ok, d1_path, d1_miss, d1_err = _validate_and_save_human_deck(decks[1], decks_out, valid_card_ids)
            base_rec["deck0_valid"] = d0_ok
            base_rec["deck0_path"] = d0_path
            base_rec["deck1_valid"] = d1_ok
            base_rec["deck1_path"] = d1_path
            if not d0_ok:
                base_rec["deck0_error"] = d0_err
                if d0_miss:
                    base_rec["deck0_missing"] = d0_miss
            if not d1_ok:
                base_rec["deck1_error"] = d1_err
                if d1_miss:
                    base_rec["deck1_missing"] = d1_miss

        replays_map[sha] = base_rec
        newly_exported += 1
        dirty = True

    stats = _recompute_manifest_stats(manifest)
    if dirty or not manifest_path.exists():
        _atomic_write_json(manifest_path, manifest)

    return {
        "scan_mode": True,
        "scan_dir": _to_repo_posix(scan_dir),
        "out_dir": _to_repo_posix(out_dir),
        "decks_out": _to_repo_posix(decks_out),
        "manifest": _to_repo_posix(manifest_path),
        "min_steps": min_steps,
        "files_found": len(candidates),
        "skipped_dedup": skipped_dedup,
        "newly_exported": newly_exported,
        "newly_skipped_short": newly_skipped_short,
        "newly_skipped_tag": newly_skipped_tag,
        "newly_skipped_diy": newly_skipped_diy,
        "newly_skipped_other": newly_skipped_other,
        "stats": stats,
    }


def verify_csr_with_trainer_loader(shard_path: Path) -> Dict[str, Any]:
    """Load the generated .csr.npz directly through scripts/train_pv_smoke.py's CSR loader + Dataset + collate."""
    # Never touch GPU during CPU verification
    from train_pv_smoke import YgoDataset, _load_csr_file, collate_batch

    csr, stats = _load_csr_file(shard_path)
    n = int(csr["z"].shape[0])
    indices = np.arange(n, dtype=np.int64)
    ds = YgoDataset(
        globals_arr=csr["globals"],
        entities_flat=csr["entities"],
        entity_offsets=csr["entity_offsets"],
        actions_flat=csr["actions"],
        action_offsets=csr["action_offsets"],
        action_idx=csr["action_idx"],
        z_arr=csr["z"],
        match_ids=csr["match_id"],
        indices=indices,
        histories_flat=csr["histories"],
        history_offsets=csr["history_offsets"],
    )
    assert len(ds) == n
    batch_items = [ds[i] for i in range(min(n, 8))]
    batch = collate_batch(batch_items)
    assert tuple(batch["global"].shape) == (len(batch_items), GLOBAL_DIM_V4)
    assert int(batch["entities"].shape[2]) == ENTITY_DIM_V2
    assert int(batch["actions"].shape[2]) == ACTION_DIM_V2
    assert int(batch["history"].shape[2]) == HISTORY_DIM
    assert tuple(batch["target_action"].shape) == (len(batch_items),)
    assert tuple(batch["target_z"].shape) == (len(batch_items),)
    return {
        "loader_verified": True,
        "trainer_stats": stats,
        "batch_shapes": {
            "global": list(batch["global"].shape),
            "entities": list(batch["entities"].shape),
            "actions": list(batch["actions"].shape),
            "history": list(batch["history"].shape),
            "target_action": list(batch["target_action"].shape),
            "target_z": list(batch["target_z"].shape),
        },
    }


def run_self_test(harness: Path, model: Path, ir_path: Path, gamma: float = 0.995) -> int:
    """End-to-end self-test: synthetic .yrp + .yrp3d + FoW guard + CSR verification via train_pv_smoke."""
    ir_cache = CardIRCache(ir_path if ir_path.exists() else None)
    encoder = PythonTensorEncoder(ir_cache)

    # 1. FoW negative test: hidden opponent card with non-zero code MUST raise RuntimeError
    bad_state = {
        "perspective_player": 0,
        "turn_player": 0,
        "turn_count": 1,
        "phase": PHASE_MAIN1,
        "lp": [8000, 8000],
        "my_deck_multiset": [],
        "opp_deck_count": 35,
        "field_cards": [
            {
                "code": 14558127,
                "controller": 1,
                "location": LOCATION_HAND,
                "sequence": 0,
                "position": 0x08,
                "attack": 0,
                "defense": 0,
                "is_masked": True,
                "is_negated": False,
            }
        ],
        "current_chain": [],
    }
    fow_caught = False
    try:
        assert_state_fow_safe(bad_state)
    except RuntimeError:
        fow_caught = True
    assert fow_caught, "FoW guard failed to catch leaked hidden opponent card!"

    tmp_dir = Path(tempfile.mkdtemp(prefix="ygo_yrp_to_shard_selftest_"))
    try:
        # 2. Synthetic .yrp + .yrp3d (winner=0 and winner=1)
        yrp_path = tmp_dir / "synthetic_test.yrp"
        yrp3d_win_path = tmp_dir / "synthetic_human_win.yrp3d"
        yrp3d_lose_path = tmp_dir / "synthetic_human_lose.yrp3d"

        yrp_path.write_bytes(build_synthetic_yrp(seed=20261299))
        yrp3d_win_path.write_bytes(build_synthetic_yrp3d(seed=20261299, winner=0, embed_yrp2=True))
        yrp3d_lose_path.write_bytes(build_synthetic_yrp3d(seed=20261300, winner=1, embed_yrp2=True))

        # Parse check on both synthetic .yrp and .yrp3d
        p_yrp = parse_yrp_bytes(yrp_path.read_bytes(), source_name=yrp_path.name)
        p_yrp3d = parse_yrp_bytes(yrp3d_win_path.read_bytes(), source_name=yrp3d_win_path.name)
        assert p_yrp["format"] == "yrp1" and p_yrp["num_responses"] == 3
        assert p_yrp3d["format"] == "yrp3d" and p_yrp3d["yrp3d_meta"]["responses_aligned_with_stream"] is True

        # Verify --analyze-yrp-json runs cleanly with 0 FoW violations on synthetic .yrp when harness exists
        yrp_analyze_ok = False
        if harness.exists():
            ana = run_analyze_yrp_json(p_yrp, harness=harness, model=model if model.exists() else None)
            assert ana.get("ok") is True and int(ana.get("fog_of_war_violations", 1)) == 0
            yrp_analyze_ok = True

        # Extract ALL sides (winner_only=False)
        samples_win, diag_win = extract_from_yrp3d_bytes(
            yrp3d_win_path.read_bytes(), yrp3d_win_path.name, encoder, gamma=gamma, winner_only=False
        )
        samples_lose, diag_lose = extract_from_yrp3d_bytes(
            yrp3d_lose_path.read_bytes(), yrp3d_lose_path.name, encoder, gamma=gamma, winner_only=False
        )
        assert len(samples_win) == 2 and all(s["z"] > 0.0 for s in samples_win)
        assert len(samples_lose) == 2 and all(s["z"] < 0.0 for s in samples_lose)
        # Check exact pure +1/-1 discounted value (no intermediate shaping)
        assert abs(samples_win[0]["z"] - round(gamma ** 2, 6)) < 1e-6
        assert abs(samples_win[1]["z"] - 1.0) < 1e-6
        assert abs(samples_lose[0]["z"] - round(-(gamma ** 2), 6)) < 1e-6
        assert abs(samples_lose[1]["z"] - (-1.0)) < 1e-6

        # Extract with --winner-only=True: loser replay MUST produce 0 samples, winner replay keeps 2
        samples_win_only, _ = extract_from_yrp3d_bytes(
            yrp3d_win_path.read_bytes(), yrp3d_win_path.name, encoder, gamma=gamma, winner_only=True
        )
        samples_lose_only, _ = extract_from_yrp3d_bytes(
            yrp3d_lose_path.read_bytes(), yrp3d_lose_path.name, encoder, gamma=gamma, winner_only=True
        )
        assert len(samples_win_only) == 2 and len(samples_lose_only) == 0

        # 3. Also test JSONL -> CSR packing (using a quick 1-match CPU vanilla harness dump if available)
        jsonl_samples: List[Dict[str, Any]] = []
        vanilla0 = Path("assets/decks/test_vanilla_p0.ydk")
        vanilla1 = Path("assets/decks/test_vanilla_p1.ydk")
        if harness.exists() and vanilla0.exists() and vanilla1.exists():
            dump_j = tmp_dir / "vanilla_dump.jsonl"
            proc = subprocess.run(
                [
                    str(harness),
                    "--matches",
                    "1",
                    "--seed",
                    "20261299",
                    "--deck0",
                    str(vanilla0),
                    "--deck1",
                    str(vanilla1),
                    "--p0-agent",
                    "ir_heuristic",
                    "--p1-agent",
                    "ir_heuristic",
                    "--gamma",
                    f"{gamma:.6f}",
                    "--dump-dataset",
                    str(dump_j),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=_cpu_worker_env(),
            )
            if proc.returncode == 0 and dump_j.exists() and dump_j.stat().st_size > 0:
                jsonl_samples, _ = extract_from_tensor_jsonl(dump_j, winner_only=True)

        # 4. Pack combined CSR .npz and verify directly through train_pv_smoke.py loader
        all_samples = samples_win + samples_lose + jsonl_samples
        out_all = tmp_dir / "selftest_all.csr.npz"
        _, pack_stats = pack_samples_to_csr_npz(all_samples, out_all)
        verify_all = verify_csr_with_trainer_loader(out_all)

        out_wo = tmp_dir / "selftest_winner_only.csr.npz"
        _, wo_stats = pack_samples_to_csr_npz(samples_win_only + jsonl_samples, out_wo)
        verify_wo = verify_csr_with_trainer_loader(out_wo)
        assert wo_stats["z_min"] > 0.0 and wo_stats["z_positive_ratio"] == 1.0

        report = {
            "self_test": "PASS",
            "fow_negative_guard": "PASS",
            "ir_loaded_count": len(ir_cache),
            "yrp_analyze_verified": yrp_analyze_ok,
            "yrp3d_win_samples": len(samples_win),
            "yrp3d_lose_samples": len(samples_lose),
            "yrp3d_winner_only_filtered": {"kept_from_win": len(samples_win_only), "kept_from_lose": len(samples_lose_only)},
            "harness_jsonl_samples": len(jsonl_samples),
            "csr_all": pack_stats,
            "csr_winner_only": wo_stats,
            "train_pv_smoke_loader_all": verify_all,
            "train_pv_smoke_loader_winner_only": verify_wo,
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert .yrp / .yrp2 / MDPro3 .yrp3d replays or BC JSONL into M11 .csr.npz shards."
    )
    parser.add_argument(
        "--input",
        action="append",
        default=[],
        help="Input file or directory (.yrp / .yrp2 / .yrp3d / .jsonl); may be passed multiple times",
    )
    parser.add_argument("--out", type=str, default="", help="Output .csr.npz shard path")
    parser.add_argument("--summary-json", type=str, default="", help="Optional JSON summary report path")
    parser.add_argument("--gamma", type=float, default=0.995, help="Terminal discount factor (default 0.995)")
    parser.add_argument(
        "--winner-only",
        action="store_true",
        help="Keep only winning player decisions (z > 0) to avoid feeding loser blunders",
    )
    parser.add_argument("--harness", type=str, default=DEFAULT_HARNESS, help="Path to headless_harness.exe")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="ONNX model path for --analyze-yrp-json")
    parser.add_argument("--ir-path", type=str, default=DEFAULT_IR_PATH, help="Card-IR v2 JSON path")
    parser.add_argument(
        "--analyze-yrp3d",
        action="store_true",
        help="Also run --analyze-yrp-json on .yrp3d files for blunder telemetry",
    )
    parser.add_argument("--verify-loader", action="store_true", help="Verify output shard via train_pv_smoke loader")
    parser.add_argument("--scan-dir", type=str, default="", help="Incremental scan mode: directory of human 1v1 replays")
    parser.add_argument("--out-dir", type=str, default="data/replays/human_shards", help="Incremental scan mode: output CSR shards dir")
    parser.add_argument("--decks-out", type=str, default="data/replays/human_decks", help="Incremental scan mode: extracted valid .ydk dir")
    parser.add_argument("--manifest", type=str, default="data/replays/human_manifest.json", help="Incremental scan mode: manifest JSON path")
    parser.add_argument("--min-steps", type=int, default=6, help="Minimum decision steps to keep a replay (default 6)")
    parser.add_argument("--cdb", type=str, default="assets/cards.cdb", help="SQLite cards.cdb for extracted deck validation")
    parser.add_argument("--self-test", action="store_true", help="Run end-to-end synthetic self-test")
    args = parser.parse_args()

    if not (0.0 < args.gamma <= 1.0):
        parser.error("--gamma must be in (0.0, 1.0]")
    if args.min_steps < 1:
        parser.error("--min-steps must be >= 1")

    harness = Path(args.harness)
    model = Path(args.model) if args.model else None
    ir_path = Path(args.ir_path)

    if args.self_test:
        return run_self_test(
            harness=harness,
            model=model if model is not None else Path(DEFAULT_MODEL),
            ir_path=ir_path,
            gamma=args.gamma,
        )

    if args.scan_dir:
        report = run_incremental_scan(
            scan_dir=Path(args.scan_dir),
            out_dir=Path(args.out_dir),
            decks_out=Path(args.decks_out),
            manifest_path=Path(args.manifest),
            harness=harness,
            model=model,
            ir_path=ir_path,
            cdb_path=Path(args.cdb),
            gamma=args.gamma,
            min_steps=args.min_steps,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if not args.input or not args.out:
        parser.error("Provide --input and --out, --scan-dir, or --self-test.")

    files = collect_input_files(args.input)
    if not files:
        raise FileNotFoundError(f"No supported replay/jsonl files found in {args.input}")

    ir_cache = CardIRCache(ir_path if ir_path.exists() else None)
    encoder = PythonTensorEncoder(ir_cache)

    all_samples: List[Dict[str, Any]] = []
    file_reports: List[Dict[str, Any]] = []
    for fp in files:
        samples, diag = process_input_file(
            fp=fp,
            encoder=encoder,
            harness=harness,
            model=model,
            gamma=args.gamma,
            winner_only=args.winner_only,
            analyze_yrp3d=args.analyze_yrp3d,
        )
        all_samples.extend(samples)
        file_reports.append(diag)

    out_npz = Path(args.out)
    _, csr_stats = pack_samples_to_csr_npz(all_samples, out_npz)

    loader_check: Optional[Dict[str, Any]] = None
    if args.verify_loader:
        loader_check = verify_csr_with_trainer_loader(out_npz)

    summary: Dict[str, Any] = {
        "out_npz": str(out_npz),
        "gamma": args.gamma,
        "winner_only": args.winner_only,
        "files_scanned": len(files),
        "ir_loaded_count": len(ir_cache),
        "csr_stats": csr_stats,
        "loader_verification": loader_check,
        "files": file_reports,
    }
    if args.summary_json:
        sp = Path(args.summary_json)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


# ---------------------------------------------------------------------------
# M17: Thin annotation ledger & Policy-Only corrections.csr.npz builder
# ---------------------------------------------------------------------------

DEFAULT_ANNOTATIONS_JSONL = Path("data/annotations/annotations.jsonl")
DEFAULT_CORRECTIONS_SHARD = Path("data/annotations/corrections.csr.npz")


def _utc_now_iso() -> str:
    import time
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_annotations_atomic(rows: Sequence[Dict[str, Any]], jsonl_path: Path) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = jsonl_path.with_suffix(jsonl_path.suffix + ".tmp")
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, jsonl_path)


def load_annotations(jsonl_path: Path = DEFAULT_ANNOTATIONS_JSONL) -> List[Dict[str, Any]]:
    p = Path(jsonl_path)
    if not p.is_file():
        return []
    out: List[Dict[str, Any]] = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and obj.get("id"):
                out.append(obj)
        except json.JSONDecodeError:
            continue
    return out


def save_annotation(
    entry: Dict[str, Any],
    jsonl_path: Path = DEFAULT_ANNOTATIONS_JSONL,
) -> Dict[str, Any]:
    import uuid

    src = str(entry.get("source_replay", "") or "").strip()
    if not src:
        raise ValueError("source_replay is required")
    step = int(entry["step"])
    target_idx = int(entry["target_action_idx"])
    if step < 0 or target_idx < 0:
        raise ValueError("step and target_action_idx must be >= 0")

    rec: Dict[str, Any] = {
        "id": str(entry.get("id") or uuid.uuid4().hex[:16]),
        "source_replay": src,
        "step": step,
        "player": int(entry.get("player", 0)) & 1,
        "decision_type": str(entry.get("decision_type", "IdleCmd") or "IdleCmd"),
        "orig_action_idx": int(entry.get("orig_action_idx", -1)),
        "orig_label": str(entry.get("orig_label", "") or ""),
        "target_action_idx": target_idx,
        "target_label": str(entry.get("target_label", "") or ""),
        "created_at": str(entry.get("created_at") or _utc_now_iso()),
        "note": str(entry.get("note", "") or "")[:300],
    }

    p = Path(jsonl_path)
    existing = load_annotations(p)
    # Upsert on identical (source_replay, step) so re-annotating the same step replaces cleanly.
    src_norm = os.path.normcase(os.path.normpath(src))
    replaced = False
    new_rows: List[Dict[str, Any]] = []
    for old in existing:
        old_src_norm = os.path.normcase(os.path.normpath(str(old.get("source_replay", ""))))
        if old_src_norm == src_norm and int(old.get("step", -1)) == step:
            rec["id"] = str(old.get("id") or rec["id"])
            new_rows.append(rec)
            replaced = True
        else:
            new_rows.append(old)
    if not replaced:
        new_rows.append(rec)
    _write_annotations_atomic(new_rows, p)
    return rec


def delete_annotation(
    ann_id: str,
    jsonl_path: Path = DEFAULT_ANNOTATIONS_JSONL,
) -> bool:
    target = str(ann_id or "").strip()
    if not target:
        return False
    p = Path(jsonl_path)
    existing = load_annotations(p)
    kept = [r for r in existing if str(r.get("id", "")) != target]
    if len(kept) == len(existing):
        return False
    _write_annotations_atomic(kept, p)
    return True


def _extract_replay_step_map(
    replay_path: Path,
    encoder: PythonTensorEncoder,
    harness: Path,
    model: Optional[Path],
    gamma: float = 0.995,
) -> Dict[int, Dict[str, Any]]:
    """Extract ALL decision samples from a replay indexed by decision step (winner_only=False)."""
    raw = replay_path.read_bytes()
    parsed = parse_yrp_bytes(raw, source_name=replay_path.name)
    fmt = parsed.get("format")
    step_map: Dict[int, Dict[str, Any]] = {}
    if fmt == "yrp3d":
        samples, _ = extract_from_yrp3d_bytes(
            raw=raw,
            source_name=replay_path.name,
            encoder=encoder,
            gamma=gamma,
            winner_only=False,
        )
        for s in samples:
            step_map[int(s.get("step_pos", -1))] = s
        if not step_map and parsed.get("yrp3d_meta", {}).get("has_embedded_yrp") and harness.exists():
            fb_samples, _ = extract_from_yrp_via_harness(
                parsed=parsed, harness=harness, model=model, gamma=gamma, winner_only=False, allow_unresolved=True
            )
            for i, s in enumerate(fb_samples):
                step_map[int(s.get("step_pos", i))] = s
    else:
        samples, _ = extract_from_yrp_via_harness(
            parsed=parsed, harness=harness, model=model, gamma=gamma, winner_only=False, allow_unresolved=True
        )
        for i, s in enumerate(samples):
            step_map[int(s.get("step_pos", i))] = s
    return step_map


def rebuild_corrections_shard(
    jsonl_path: Path = DEFAULT_ANNOTATIONS_JSONL,
    out_csr_npz: Path = DEFAULT_CORRECTIONS_SHARD,
    ir_path: Optional[Path] = None,
    harness: Optional[Path] = None,
    model: Optional[Path] = None,
    gamma: float = 0.995,
) -> Dict[str, Any]:
    """Rebuild Policy-Only corrections.csr.npz atomically from annotations.jsonl."""
    p_jsonl = Path(jsonl_path)
    p_out = Path(out_csr_npz)
    rows = load_annotations(p_jsonl)
    updated_at = _utc_now_iso()
    if not rows:
        if p_out.exists():
            try:
                p_out.unlink()
            except OSError:
                pass
        return {
            "ok": True,
            "jsonl_path": str(p_jsonl),
            "out_npz": str(p_out),
            "total_annotations": 0,
            "valid_samples": 0,
            "skipped": [],
            "updated_at": updated_at,
        }

    repo_root = Path(__file__).resolve().parent.parent
    eff_ir = Path(ir_path) if ir_path else (repo_root / "data" / "card_ir" / "cards_ir.json")
    eff_harness = Path(harness) if harness else (repo_root / "build" / "headless_harness.exe")
    eff_model = Path(model) if model else None
    ir_cache = CardIRCache(eff_ir if eff_ir.is_file() else None)
    encoder = PythonTensorEncoder(ir_cache)

    replay_cache: Dict[str, Dict[int, Dict[str, Any]]] = {}
    corr_samples: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    for ann in rows:
        ann_id = str(ann.get("id", ""))
        raw_src = str(ann.get("source_replay", "") or "").strip()
        src_path = Path(raw_src)
        if not src_path.is_absolute():
            src_path = (repo_root / src_path)
        if not src_path.is_file():
            skipped.append({"id": ann_id, "reason": f"replay_not_found:{raw_src}"})
            continue
        cache_key = str(src_path.resolve())
        if cache_key not in replay_cache:
            try:
                replay_cache[cache_key] = _extract_replay_step_map(
                    src_path, encoder=encoder, harness=eff_harness, model=eff_model, gamma=gamma
                )
            except Exception as exc:
                replay_cache[cache_key] = {}
                skipped.append({"id": ann_id, "reason": f"replay_parse_error:{exc}"})
                continue

        step = int(ann.get("step", -1))
        base_sample = replay_cache[cache_key].get(step)
        if base_sample is None:
            skipped.append({"id": ann_id, "reason": f"step_not_found:{step}"})
            continue

        actions_arr = _normalize_actions(base_sample["actions"])
        num_actions = int(actions_arr.shape[0])
        target_idx = int(ann.get("target_action_idx", -1))
        if target_idx < 0 or target_idx >= num_actions:
            skipped.append({"id": ann_id, "reason": f"target_action_idx_oob:{target_idx}/{num_actions}"})
            continue

        # Strict Policy-Only contract: zero gradient to value_head and both aux_heads.
        corr_samples.append({
            "match_id": int(base_sample["match_id"]),
            "player": int(base_sample.get("player", ann.get("player", 0))) & 1,
            "global": base_sample["global"],
            "entities": base_sample["entities"],
            "actions": actions_arr,
            "history": base_sample["history"],
            "action_idx": target_idx,
            "z": 0.0,
            "policy_mask": 1.0,
            "val_mask": 0.0,
            "aux_opp_handtrap": 0.0,
            "aux_opp_ht_valid": 0.0,
            "aux_resource_delta": 0.0,
            "aux_res_valid": 0.0,
            "is_correction": 1.0,
            "policy_target": np.zeros((num_actions,), dtype=np.float32),
        })

    if not corr_samples:
        if p_out.exists():
            try:
                p_out.unlink()
            except OSError:
                pass
        return {
            "ok": True,
            "jsonl_path": str(p_jsonl),
            "out_npz": str(p_out),
            "total_annotations": len(rows),
            "valid_samples": 0,
            "skipped": skipped,
            "updated_at": updated_at,
        }

    pack_samples_to_csr_npz(corr_samples, p_out, include_correction_keys=True)
    return {
        "ok": True,
        "jsonl_path": str(p_jsonl),
        "out_npz": str(p_out),
        "total_annotations": len(rows),
        "valid_samples": len(corr_samples),
        "skipped": skipped,
        "updated_at": updated_at,
    }


if __name__ == "__main__":
    raise SystemExit(main())
