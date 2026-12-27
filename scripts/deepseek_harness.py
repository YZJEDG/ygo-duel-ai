#!/usr/bin/env python3
"""DeepSeek Harness (DSH) decision backend for ygo-duel-ai TCP bridge.

Pure Python standard library implementation (no third-party dependencies).
Features:
- CardTextStore: read-only SQLite loader over merged_cards.cdb (with fallback to assets/cards.cdb)
  supporting official + DIY expansion cards (e.g., Lingzhenglong, Cubic DIY).
- FoW-safe compact board serialization & Chinese card-effect Prompt builder.
- Direct DeepSeek Chat Completions client (urllib.request) with JSON extraction,
  timeout, 1 fast retry, single-candidate instant bypass, and safe fallback.
- DeckPoolManager: scans and validates .ydk deck pools, supports random / llm / keyword picking.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sqlite3
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_TIMEOUT_S = 25.0
DEFAULT_THINK_LEVEL = "smart"
DEFAULT_DEPTH_LEVEL = "normal"

THINK_LEVEL_CHOICES: Tuple[str, ...] = ("off", "low", "smart", "high", "max")
DEPTH_LEVEL_CHOICES: Tuple[str, ...] = ("normal", "deep")
THINK_PROFILES: Dict[str, Dict[str, Any]] = {
    "off": {"tag": "off", "thinking_type": "disabled", "reasoning_effort": None, "max_tokens": 512, "timeout_s": 25.0},
    "low": {"tag": "low", "thinking_type": "enabled", "reasoning_effort": "low", "max_tokens": 2048, "timeout_s": 35.0},
    "high": {"tag": "high", "thinking_type": "enabled", "reasoning_effort": "high", "max_tokens": 4096, "timeout_s": 60.0},
    "max": {"tag": "max", "thinking_type": "enabled", "reasoning_effort": "max", "max_tokens": 8192, "timeout_s": 90.0},
}
PHASE_MAIN1 = 0x04
PHASE_MAIN2 = 0x100
MAIN_PHASES: Set[int] = {PHASE_MAIN1, PHASE_MAIN2}
PASS_CATEGORIES: Set[str] = {"to_bp", "to_m2", "to_ep", "cancel", "pass"}
SELECT_DECISION_TYPES: Set[str] = {
    "SelectCard",
    "SelectTribute",
    "SelectSum",
    "SelectUnselectCard",
}
COMPLEX_DECISION_TYPES: Set[str] = {
    "IdleCmd",
    "SelectIdleCmd",
    "SelectChain",
    "SelectCard",
    "SelectTribute",
    "SelectSum",
    "SelectUnselectCard",
}
TURN_PLAN_MAX_CHARS = 140
DIY_CODE_MIN = 98000000
DEEP_PASS1_TIMEOUT_DEFAULT_S = 15.0
DEEP_SHADOW_K = 8
DEEP_SHADOW_MAX_MS = 1500.0
JSON_RETRY_MAX_TOKENS = 256
JSON_RETRY_TIMEOUT_S = 10.0
JSON_RETRY_REASONING_TAIL_CHARS = 600
PLACE_COLUMN_KEYWORDS: Tuple[str, ...] = ("相同纵列", "纵列")
EMZ_PLACE_ORDER: Tuple[int, ...] = (5, 6)
MMZ_PLACE_ORDER: Tuple[int, ...] = (2, 1, 3, 0, 4)
SZ_PLACE_ORDER: Tuple[int, ...] = (0, 4, 1, 3, 2)


def _is_pass_action(act: Dict[str, Any]) -> bool:
    if not isinstance(act, dict):
        return False
    cat = str(act.get("category", "") or "").strip().lower()
    if cat in PASS_CATEGORIES:
        return True
    if cat in ("cancel", "pass") and int(act.get("raw_responsei", 0) or 0) == -1:
        return True
    return False


def _non_pass_action_count(decision: Optional[Dict[str, Any]]) -> int:
    legal = (decision or {}).get("legal_actions", []) or []
    return sum(1 for a in legal if isinstance(a, dict) and not _is_pass_action(a))


def _compute_my_faceup_attack_atk_sum(board: Any) -> int:
    if board is None:
        return 0
    me = int(getattr(board, "perspective_player", 0)) & 1
    zones = getattr(board, "zones", {}) or {}
    total = 0
    for c in zones.values():
        if not isinstance(c, dict):
            continue
        if (int(c.get("controller", -1)) & 1) != me:
            continue
        if int(c.get("location", 0)) != LOC_MZONE:
            continue
        if _is_zone_card_hidden(c, me):
            continue
        pos = int(c.get("position", 0))
        if (pos & POS_FACEUP_ATTACK) == 0:
            continue
        atk = c.get("attack")
        if isinstance(atk, (int, float)) and not isinstance(atk, bool) and atk > 0:
            total += int(atk)
    return total


def _opp_hand_count(board: Any) -> int:
    if board is None:
        return 0
    me = int(getattr(board, "perspective_player", 0)) & 1
    opp = 1 - me
    zones = getattr(board, "zones", {}) or {}
    return sum(
        1
        for c in zones.values()
        if isinstance(c, dict) and (int(c.get("controller", -1)) & 1) == opp and int(c.get("location", 0)) == LOC_HAND
    )


def _opp_has_field_or_hand(board: Any) -> bool:
    if board is None:
        return False
    me = int(getattr(board, "perspective_player", 0)) & 1
    opp = 1 - me
    zones = getattr(board, "zones", {}) or {}
    for c in zones.values():
        if not isinstance(c, dict):
            continue
        if (int(c.get("controller", -1)) & 1) != opp:
            continue
        if int(c.get("location", 0)) in (LOC_HAND, LOC_SZONE):
            return True
    return False


def _opp_has_field_cards(board: Any) -> bool:
    if board is None:
        return False
    me = int(getattr(board, "perspective_player", 0)) & 1
    opp = 1 - me
    zones = getattr(board, "zones", {}) or {}
    for c in zones.values():
        if not isinstance(c, dict):
            continue
        if (int(c.get("controller", -1)) & 1) != opp:
            continue
        if int(c.get("location", 0)) in (LOC_MZONE, LOC_SZONE):
            return True
    return False


def _is_lethal_radar(board: Any) -> Tuple[bool, int, int]:
    if board is None:
        return False, 0, 8000
    me = int(getattr(board, "perspective_player", 0)) & 1
    opp = 1 - me
    turn_player = int(getattr(board, "turn_player", 0)) & 1
    lp = list(getattr(board, "lp", [8000, 8000]))
    opp_lp = int(lp[opp]) if opp < len(lp) else 8000
    total_atk = _compute_my_faceup_attack_atk_sum(board)
    if turn_player == me and opp_lp > 0 and total_atk >= opp_lp:
        return True, total_atk, opp_lp
    return False, total_atk, opp_lp


def build_tactical_warnings(board: Any) -> List[str]:
    """Generate concise on-demand tactical alerts (anti-Nibiru & lethal radar)."""
    if board is None:
        return []
    me = int(getattr(board, "perspective_player", 0)) & 1
    turn_player = int(getattr(board, "turn_player", 0)) & 1
    phase = int(getattr(board, "phase", 0))
    warnings: List[str] = []
    summon_cnt = int(getattr(board, "my_turn_summon_count", 0) or 0)
    if turn_player == me and phase in MAIN_PHASES and summon_cnt >= 3 and _opp_hand_count(board) >= 1:
        warnings.append(
            f"[战术预警] 本回合已召唤 {summon_cnt} 次（第 5 次起进入尼比鲁射程），注意优先出怪兽康或保留续动补点"
        )
    is_lethal, total_atk, opp_lp = _is_lethal_radar(board)
    if is_lethal:
        warnings.append(
            f"[斩杀雷达] 己方场攻总和 {total_atk} >= 对手 LP {opp_lp}，优先评估斩杀路线"
        )
    return warnings


def resolve_think_profile(
    think_level: str,
    decision: Optional[Dict[str, Any]] = None,
    board: Any = None,
) -> Dict[str, Any]:
    """Resolve effective DeepSeek V4.1-Flash thinking config for the current decision."""
    lvl = (think_level or DEFAULT_THINK_LEVEL).strip().lower()
    if lvl not in THINK_LEVEL_CHOICES:
        lvl = DEFAULT_THINK_LEVEL
    if lvl == "smart":
        dec = decision or {}
        dec_type = str(dec.get("decision_type", "") or "")
        legal = dec.get("legal_actions", []) or []
        legal_cnt = len(legal)
        non_pass_cnt = _non_pass_action_count(dec)

        # 1. Own Main-phase IdleCmd: >= 3 non-pass candidates, or involves DIY card (>= 98000000) with >= 2 non-pass candidates
        if dec_type in ("IdleCmd", "SelectIdleCmd"):
            has_diy = any(
                isinstance(a, dict) and (int(a.get("card_code", 0) or 0) & 0x7FFFFFFF) >= DIY_CODE_MIN
                for a in legal
            )
            if non_pass_cnt >= 3 or (has_diy and non_pass_cnt >= 2):
                if board is None:
                    return dict(THINK_PROFILES["high"])
                me = int(getattr(board, "perspective_player", 0)) & 1
                if int(getattr(board, "turn_player", 0)) & 1 == me and int(getattr(board, "phase", 0)) in MAIN_PHASES:
                    return dict(THINK_PROFILES["high"])

        # 2. Multi-option search/select (SelectCard / SelectSum / SelectUnselectCard) with >= 4 candidates
        if dec_type in ("SelectCard", "SelectSum", "SelectUnselectCard") and legal_cnt >= 4:
            return dict(THINK_PROFILES["high"])

        # 3. BattleCmd with lethal radar AND >= 3 candidates
        if dec_type in ("BattleCmd", "SelectBattleCmd"):
            is_lethal, _, _ = _is_lethal_radar(board)
            if is_lethal and legal_cnt >= 3:
                return dict(THINK_PROFILES["high"])

        return dict(THINK_PROFILES["low"])
    return dict(THINK_PROFILES[lvl])


def is_deep_lookahead_point(board: Any, decision: Optional[Dict[str, Any]]) -> bool:
    """True when deep mode should widen build_m20 shadow lookahead (k=8, 1500ms)."""
    if board is None or not isinstance(decision, dict):
        return False
    me = int(getattr(board, "perspective_player", 0)) & 1
    if (int(getattr(board, "turn_player", 0)) & 1) != me:
        return False
    if int(getattr(board, "phase", 0)) not in MAIN_PHASES:
        return False
    dec_type = str(decision.get("decision_type", "") or "")
    if dec_type in ("IdleCmd", "SelectIdleCmd") and _non_pass_action_count(decision) >= 2:
        return True
    if dec_type == "SelectCard" and len(decision.get("legal_actions", []) or []) >= 3:
        return True
    return False


def should_trigger_deep_two_pass(
    board: Any,
    decision: Optional[Dict[str, Any]],
    session: Any = None,
) -> bool:
    """True on critical own Main1/Main2 forks for deep Proposer-Critic 2-pass verification."""
    if board is None or not isinstance(decision, dict):
        return False
    me = int(getattr(board, "perspective_player", 0)) & 1
    if (int(getattr(board, "turn_player", 0)) & 1) != me:
        return False
    if int(getattr(board, "phase", 0)) not in MAIN_PHASES:
        return False
    dec_type = str(decision.get("decision_type", "") or "")
    legal = decision.get("legal_actions", []) or []
    if dec_type in ("IdleCmd", "SelectIdleCmd") and _non_pass_action_count(decision) >= 2:
        return True
    if dec_type == "SelectCard" and len(legal) >= 3:
        has_diy = any(
            (int(a.get("card_code", 0) or 0) & 0x7FFFFFFF) >= DIY_CODE_MIN
            for a in legal
            if isinstance(a, dict)
        )
        turn_val = int(getattr(board, "turn_count", 0) or 0)
        is_first_main = bool(
            session is not None and getattr(session, "main_decision_turn", None) != turn_val
        )
        if has_diy or is_first_main:
            return True
    return False
DEFAULT_DESC_MAX_CHARS = 1200
DEFAULT_STATEFUL_MAX_TURNS = 160
DEFAULT_STATEFUL_MAX_CHARS = 300_000
DEFAULT_STATEFUL_KEEP_RECENT = 40
DEFAULT_REFLECTIONS_PATH = "data/replays/dsh_reflections.jsonl"
DEFAULT_MERGED_CDB = "data/cache/expansions/merged_cards.cdb"
DEFAULT_FALLBACK_CDB = "assets/cards.cdb"
DEFAULT_MDPRO3_DECK_DIR = r"D:\game\MDPro3\Deck"
DEFAULT_ASSETS_DECK_DIR = "assets/decks"
DEFAULT_DECK_MEMORY_PATH = "data/dsh_deck_memory.json"

# Common staple card IDs excluded when synthesizing generic deck composition hints
GENERIC_STAPLE_IDS: Set[int] = {
    14558127,  # 灰流丽
    23434538,  # 增殖的G
    94145021,  # 锁鸟
    10045474,  # 无限泡影
    24224830,  # 墓穴的指名者
    65681983,  # 抹杀之指名者
    27204311,  # 原始生命态 尼比鲁
    97268402,  # 效果遮蒙者
    59438930,  # 幽鬼兔
    42141493,  # 屋敷童
    18144506,  # 羽毛扫
    14532163,  # 闪电风暴
    5318639,   # 旋风
    25311006,  # 三战之才
    35269904,  # 三战之号
    48130397,  # 超融合
    15693423,  # 拮抗胜负
    73628505,  # 禁忌的一滴
    24299458,  # 禁滴/备选
    19613556,  # 大风暴
    83764718,  # 死者苏生
    54693926,  # 冥王结界波
    97045737,  # 圣王的粉碎
    40366667,  # 灵王的波动
    84192580,  # 多隆巴利乌斯/马查弥等
}

REPO_ROOT = Path(__file__).resolve().parent.parent

# YGOPro location / position / phase constants (kept self-contained to avoid circular import)
LOC_DECK = 0x01
LOC_HAND = 0x02
LOC_MZONE = 0x04
LOC_SZONE = 0x08
LOC_GRAVE = 0x10
LOC_REMOVED = 0x20
LOC_EXTRA = 0x40
LOC_OVERLAY = 0x80

POS_FACEUP_ATTACK = 0x01
POS_FACEDOWN_ATTACK = 0x02
POS_FACEUP_DEFENSE = 0x04
POS_FACEDOWN_DEFENSE = 0x08
POS_FACEUP = POS_FACEUP_ATTACK | POS_FACEUP_DEFENSE
POS_FACEDOWN = POS_FACEDOWN_ATTACK | POS_FACEDOWN_DEFENSE

TYPE_MONSTER = 0x1
TYPE_SPELL = 0x2
TYPE_TRAP = 0x4
TYPE_NORMAL = 0x10
TYPE_EFFECT = 0x20
TYPE_FUSION = 0x40
TYPE_RITUAL = 0x80
TYPE_SYNCHRO = 0x2000
TYPE_XYZ = 0x800000
TYPE_PENDULUM = 0x1000000
TYPE_LINK = 0x4000000
TYPE_TUNER = 0x1000
TYPE_QUICKPLAY = 0x10000
TYPE_CONTINUOUS = 0x20000
TYPE_EQUIP = 0x40000
TYPE_FIELD = 0x80000
TYPE_COUNTER = 0x100000

ATTR_LABELS: Dict[int, str] = {
    0x01: "地",
    0x02: "水",
    0x04: "炎",
    0x08: "风",
    0x10: "光",
    0x20: "暗",
    0x40: "神",
}

RACE_LABELS: Dict[int, str] = {
    0x1: "战士",
    0x2: "魔法师",
    0x4: "天使",
    0x8: "恶魔",
    0x10: "不死",
    0x20: "机械",
    0x40: "水",
    0x80: "炎",
    0x100: "岩石",
    0x200: "鸟兽",
    0x400: "植物",
    0x800: "昆虫",
    0x1000: "雷",
    0x2000: "龙",
    0x4000: "兽",
    0x8000: "兽战士",
    0x10000: "恐龙",
    0x20000: "鱼",
    0x40000: "海龙",
    0x80000: "爬虫类",
    0x100000: "念动力",
    0x200000: "幻神兽",
    0x400000: "创造神",
    0x800000: "幻龙",
    0x1000000: "电子界",
    0x2000000: "幻想魔",
}

PHASE_LABELS: Dict[int, str] = {
    0x01: "抽卡阶段(DP)",
    0x02: "准备阶段(SP)",
    0x04: "主要阶段1(M1)",
    0x08: "战斗阶段-开始(BP)",
    0x10: "战斗阶段-步(BS)",
    0x20: "战斗阶段-伤害(DAM)",
    0x40: "战斗阶段-伤害计算(CAL)",
    0x80: "战斗阶段-结束(BE)",
    0x100: "主要阶段2(M2)",
    0x200: "结束阶段(EP)",
}

LOC_LABELS: Dict[int, str] = {
    LOC_DECK: "卡组",
    LOC_HAND: "手牌",
    LOC_MZONE: "怪兽区",
    LOC_SZONE: "魔陷区",
    LOC_GRAVE: "墓地",
    LOC_REMOVED: "除外区",
    LOC_EXTRA: "额外卡组",
}

CATEGORY_LABELS: Dict[str, str] = {
    "summon": "通常召唤",
    "spsummon": "特殊召唤",
    "reposition": "表示形式变更",
    "mset": "盖放怪兽",
    "sset": "盖放魔陷",
    "activate": "发动效果",
    "chain": "连锁发动",
    "attack": "攻击宣言",
    "to_bp": "进入战斗阶段",
    "to_m2": "进入主要阶段2",
    "to_ep": "结束回合",
    "yes": "是/发动",
    "no": "否/不发动",
    "cancel": "取消/跳过",
    "finish": "结束选择",
    "select_card": "选择卡片",
    "select_cards": "选择多张卡片",
    "select_tribute": "选择祭品",
    "select_sum": "选择合计星级卡片",
    "option": "选择效果选项",
    "position": "选择表示形式",
    "place": "选择放置格子",
    "keep_order": "保持顺序",
    "identity_order": "原序",
    "counter": "放置/移除指示物",
    "announce_race": "宣言种族",
    "announce_attrib": "宣言属性",
    "announce_card": "宣言卡名",
    "announce_number": "宣言数字",
    "rps": "猜拳",
}


def _read_env_file(env_path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not env_path.is_file():
        return values
    try:
        for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
                v = v[1:-1]
            if k:
                values[k] = v
    except OSError:
        return values
    return values


def load_deepseek_config(
    repo_root: Optional[Path] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Load DeepSeek API key and runtime settings without ever logging the full key."""
    root = Path(repo_root) if repo_root else REPO_ROOT
    env_file_vars = _read_env_file(root / ".env.deepseek")

    api_key = (os.environ.get("DEEPSEEK_API_KEY") or env_file_vars.get("DEEPSEEK_API_KEY") or "").strip()
    eff_base_url = (
        base_url
        or os.environ.get("DEEPSEEK_BASE_URL")
        or env_file_vars.get("DEEPSEEK_BASE_URL")
        or DEFAULT_BASE_URL
    ).strip()
    eff_model = (
        model
        or os.environ.get("DEEPSEEK_MODEL")
        or env_file_vars.get("DEEPSEEK_MODEL")
        or DEFAULT_MODEL
    ).strip()
    eff_timeout = float(timeout_s if timeout_s is not None else DEFAULT_TIMEOUT_S)
    if eff_timeout <= 0:
        eff_timeout = DEFAULT_TIMEOUT_S
    key_source = "none"
    if os.environ.get("DEEPSEEK_API_KEY", "").strip():
        key_source = "env"
    elif env_file_vars.get("DEEPSEEK_API_KEY", "").strip():
        key_source = ".env.deepseek"
    return {
        "api_key": api_key,
        "key_configured": bool(api_key),
        "key_source": key_source,
        "key_hint": mask_api_key(api_key),
        "base_url": eff_base_url,
        "model": eff_model,
        "timeout_s": eff_timeout,
    }


def mask_api_key(api_key: str) -> str:
    k = (api_key or "").strip()
    if not k:
        return ""
    if len(k) <= 8:
        return "***"
    return f"{k[:3]}...{k[-4:]}"


def _format_card_type(ctype: int) -> str:
    if ctype & TYPE_MONSTER:
        tags: List[str] = ["怪兽"]
        if ctype & TYPE_FUSION:
            tags.append("融合")
        if ctype & TYPE_SYNCHRO:
            tags.append("同调")
        if ctype & TYPE_XYZ:
            tags.append("超量")
        if ctype & TYPE_LINK:
            tags.append("连接")
        if ctype & TYPE_RITUAL:
            tags.append("仪式")
        if ctype & TYPE_PENDULUM:
            tags.append("灵摆")
        if ctype & TYPE_TUNER:
            tags.append("调整")
        if ctype & TYPE_EFFECT:
            tags.append("效果")
        elif ctype & TYPE_NORMAL:
            tags.append("通常")
        return "/".join(tags)
    if ctype & TYPE_SPELL:
        if ctype & TYPE_QUICKPLAY:
            return "速攻魔法"
        if ctype & TYPE_CONTINUOUS:
            return "永续魔法"
        if ctype & TYPE_EQUIP:
            return "装备魔法"
        if ctype & TYPE_FIELD:
            return "场地魔法"
        if ctype & TYPE_RITUAL:
            return "仪式魔法"
        return "通常魔法"
    if ctype & TYPE_TRAP:
        if ctype & TYPE_CONTINUOUS:
            return "永续陷阱"
        if ctype & TYPE_COUNTER:
            return "反击陷阱"
        return "通常陷阱"
    return "卡片"


def _clean_text(text: str, max_chars: int = DEFAULT_DESC_MAX_CHARS) -> str:
    s = re.sub(r"\s+", " ", (text or "").replace("\r", " ").replace("\n", " ")).strip()
    if max_chars > 0 and len(s) > max_chars:
        return s[:max_chars].rstrip() + "..."
    return s


def _pos_label(pos: int) -> str:
    if pos & POS_FACEUP_ATTACK:
        return "表攻"
    if pos & POS_FACEUP_DEFENSE:
        return "表守"
    if pos & POS_FACEDOWN_DEFENSE:
        return "里守/盖"
    if pos & POS_FACEDOWN_ATTACK:
        return "里攻/盖"
    return ""


def _resolve_default_cdb(repo_root: Optional[Path] = None) -> str:
    root = Path(repo_root) if repo_root else REPO_ROOT
    manifest_p = root / "data" / "cache" / "expansions" / "manifest.json"
    if manifest_p.is_file():
        try:
            m = json.loads(manifest_p.read_text(encoding="utf-8"))
            act = str(m.get("active_cdb", "") or "")
            if act:
                cand = Path(act) if Path(act).is_absolute() else (root / act)
                if cand.is_file():
                    return str(cand)
        except Exception:
            pass
    merged = root / DEFAULT_MERGED_CDB
    if merged.is_file():
        return str(merged)
    fb = root / DEFAULT_FALLBACK_CDB
    if fb.is_file():
        return str(fb)
    return str(merged)


class CardTextStore:
    """Read-only SQLite card database loader with full in-memory cache."""

    def __init__(self, cdb_path: Optional[str] = None, repo_root: Optional[Path] = None) -> None:
        self.repo_root = Path(repo_root) if repo_root else REPO_ROOT
        if cdb_path:
            p = Path(cdb_path)
            if not p.is_absolute():
                p = self.repo_root / p
            if p.is_file():
                resolved = str(p)
            else:
                resolved = _resolve_default_cdb(self.repo_root)
        else:
            resolved = _resolve_default_cdb(self.repo_root)
        self.cdb_path = resolved
        self._cards: Dict[int, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        p = Path(self.cdb_path)
        if not p.is_file():
            return
        uri_path = p.resolve().as_posix()
        conn = sqlite3.connect(f"file:{uri_path}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            cur.execute(
                """
                SELECT t.id, t.name, t.desc,
                       COALESCE(t.str1, ''), COALESCE(t.str2, ''), COALESCE(t.str3, ''), COALESCE(t.str4, ''),
                       COALESCE(t.str5, ''), COALESCE(t.str6, ''), COALESCE(t.str7, ''), COALESCE(t.str8, ''),
                       COALESCE(t.str9, ''), COALESCE(t.str10, ''), COALESCE(t.str11, ''), COALESCE(t.str12, ''),
                       COALESCE(t.str13, ''), COALESCE(t.str14, ''), COALESCE(t.str15, ''), COALESCE(t.str16, ''),
                       COALESCE(d.type, 0), COALESCE(d.atk, 0), COALESCE(d.def, 0),
                       COALESCE(d.level, 0), COALESCE(d.race, 0), COALESCE(d.attribute, 0)
                FROM texts t
                LEFT JOIN datas d ON t.id = d.id
                """
            )
            for row in cur.fetchall():
                cid = int(row[0]) & 0x7FFFFFFF
                strings = [_clean_text(str(row[i] or ""), max_chars=240) for i in range(3, 19)]
                raw_level = int(row[22] or 0)
                level_val = raw_level & 0xFF
                self._cards[cid] = {
                    "id": cid,
                    "name": str(row[1] or "").strip(),
                    "desc": str(row[2] or "").strip(),
                    "strings": strings,
                    "type": int(row[19] or 0),
                    "atk": int(row[20] if row[20] is not None else 0),
                    "def": int(row[21] if row[21] is not None else 0),
                    "level": level_val,
                    "race": int(row[23] or 0),
                    "attribute": int(row[24] or 0),
                }
        finally:
            conn.close()

    def get_effect_hint(self, card_code: int, desc_code: Any) -> str:
        """Resolve per-effect hint string from texts.str1..str16 or direct text description."""
        if desc_code is None or isinstance(desc_code, bool):
            return ""
        if isinstance(desc_code, str):
            raw_s = desc_code.strip()
            if not raw_s:
                return ""
            if not raw_s.isdigit():
                return _clean_text(raw_s, max_chars=120)
            dc = int(raw_s)
        else:
            try:
                dc = int(desc_code)
            except Exception:
                return ""
        if dc <= 0:
            return ""
        cc = int(card_code or 0) & 0x7FFFFFFF
        if cc > 0 and cc * 16 <= dc < cc * 16 + 16:
            c = self.get(cc)
            if c:
                strings = c.get("strings") or []
                idx = dc - cc * 16
                if 0 <= idx < len(strings) and strings[idx]:
                    return str(strings[idx])
        if dc >= 16:
            hint_card = (dc >> 4) & 0x7FFFFFFF
            idx = dc & 0xF
            c_hint = self.get(hint_card)
            if c_hint:
                strings = c_hint.get("strings") or []
                if 0 <= idx < len(strings) and strings[idx]:
                    return str(strings[idx])
        return ""

    def __len__(self) -> int:
        return len(self._cards)

    def has_card(self, code: int) -> bool:
        return (int(code) & 0x7FFFFFFF) in self._cards

    def get(self, code: int) -> Optional[Dict[str, Any]]:
        return self._cards.get(int(code) & 0x7FFFFFFF)

    def get_name(self, code: int) -> str:
        c = self.get(code)
        if c and c.get("name"):
            return str(c["name"])
        clean = int(code) & 0x7FFFFFFF
        return str(clean) if clean else ""

    def format_card_brief(self, code: int, max_desc_chars: int = DEFAULT_DESC_MAX_CHARS) -> str:
        c = self.get(code)
        if not c:
            return f"[{int(code) & 0x7FFFFFFF}] 未知卡片"
        ctype = int(c["type"])
        type_str = _format_card_type(ctype)
        meta_parts: List[str] = [type_str]
        if ctype & TYPE_MONSTER:
            attr_str = ATTR_LABELS.get(int(c["attribute"]), "")
            race_str = RACE_LABELS.get(int(c["race"]), "")
            if attr_str or race_str:
                meta_parts.append(f"{attr_str}{race_str}族" if race_str else attr_str)
            lvl = int(c["level"])
            if lvl > 0:
                if ctype & TYPE_LINK:
                    meta_parts.append(f"Link-{lvl}")
                elif ctype & TYPE_XYZ:
                    meta_parts.append(f"{lvl}阶")
                else:
                    meta_parts.append(f"{lvl}星")
            atk_s = "?" if c["atk"] == -2 else str(c["atk"])
            if ctype & TYPE_LINK:
                meta_parts.append(f"ATK {atk_s}")
            else:
                def_s = "?" if c["def"] == -2 else str(c["def"])
                meta_parts.append(f"ATK {atk_s}/DEF {def_s}")
        desc = _clean_text(str(c["desc"]), max_chars=max_desc_chars)
        return f"[{c['id']}] {c['name']}（{' | '.join(meta_parts)}）：{desc}"


def _is_zone_card_hidden(card: Dict[str, Any], perspective_player: int) -> bool:
    if bool(card.get("is_masked", False)):
        return True
    con = int(card.get("controller", -1)) & 1
    if con == (perspective_player & 1):
        return False
    loc = int(card.get("location", 0))
    pos = int(card.get("position", 0))
    if loc == LOC_HAND:
        return (pos & POS_FACEUP) == 0
    if loc in (LOC_MZONE, LOC_SZONE, LOC_REMOVED, LOC_EXTRA):
        return (pos & POS_FACEDOWN) != 0
    return loc == LOC_DECK


def _format_zone_card(
    card: Dict[str, Any],
    perspective_player: int,
    card_store: CardTextStore,
    visible_ids: Set[int],
) -> str:
    if _is_zone_card_hidden(card, perspective_player):
        return "里侧/未知卡"
    code = int(card.get("code", 0) or 0) & 0x7FFFFFFF
    if code <= 0:
        return "未知卡"
    visible_ids.add(code)
    name = card_store.get_name(code)
    loc = int(card.get("location", 0))
    pos = int(card.get("position", 0))
    seq = int(card.get("sequence", 0))
    extras: List[str] = []
    if loc in (LOC_MZONE, LOC_SZONE):
        pl = _pos_label(pos)
        if pl:
            extras.append(pl)
    if loc == LOC_MZONE:
        atk = card.get("attack")
        dfn = card.get("defense")
        if isinstance(atk, int) and atk >= 0:
            if pos & POS_FACEUP_DEFENSE and isinstance(dfn, int) and dfn >= 0:
                extras.append(f"守{dfn}/攻{atk}")
            else:
                extras.append(f"攻{atk}")
    if card.get("is_negated"):
        extras.append("无效中")
    tag = f"({'/'.join(extras)})" if extras else ""
    if loc in (LOC_MZONE, LOC_SZONE):
        return f"#{seq} {name}[{code}]{tag}"
    return f"{name}[{code}]{tag}"


def _format_code_counts(codes: Sequence[int], card_store: CardTextStore) -> str:
    """Aggregate card codes into deterministic Chinese count summary (e.g., 光灵征龙-辉耀×2, 增殖的G×3)."""
    counter: collections.Counter[int] = collections.Counter()
    for raw in codes:
        try:
            cid = int(raw) & 0x7FFFFFFF
        except Exception:
            continue
        if cid > 0:
            counter[cid] += 1
    if not counter:
        return ""
    items = sorted(counter.items(), key=lambda kv: (-kv[1], card_store.get_name(kv[0]), kv[0]))
    parts: List[str] = []
    for cid, cnt in items:
        nm = card_store.get_name(cid) or str(cid)
        parts.append(f"{nm}×{cnt}" if cnt > 1 else f"{nm}×1")
    return ", ".join(parts)


def _extract_my_used_hopt_codes(board: Any, me: int) -> List[int]:
    """Strictly FoW-safe: extract only our own HOPT-used card codes this turn."""
    raw = getattr(board, "used_hopt", None)
    if raw is None:
        raw = getattr(board, "used_hopt_codes", None)
    if not raw:
        return []
    bucket: Any = []
    if isinstance(raw, dict):
        if me in raw:
            bucket = raw[me]
        elif str(me) in raw:
            bucket = raw[str(me)]
    elif isinstance(raw, (list, tuple)) and len(raw) == 2 and all(isinstance(x, (list, tuple, set)) for x in raw):
        bucket = raw[me]
    elif isinstance(raw, (list, tuple, set)):
        bucket = raw
    out: List[int] = []
    seen: Set[int] = set()
    for item in bucket or []:
        try:
            cid = int(item) & 0x7FFFFFFF
        except Exception:
            continue
        if cid > 0 and cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


def _extract_my_remaining_decks(board: Any, zones: Dict[Any, Dict[str, Any]], me: int) -> Tuple[List[int], List[int]]:
    """Strictly FoW-safe: extract only our own remaining main deck and extra deck card codes."""
    main_raw = getattr(board, "my_deck_multiset", None)
    if main_raw is None:
        main_raw = getattr(board, "my_remaining_deck", None)
    main_codes: List[int] = []
    for raw in main_raw or []:
        try:
            cid = int(raw) & 0x7FFFFFFF
        except Exception:
            continue
        if cid > 0:
            main_codes.append(cid)

    extra_codes: List[int] = []
    saw_my_extra_zone = False
    for c in zones.values():
        if not isinstance(c, dict):
            continue
        con = int(c.get("controller", -1)) & 1
        if con != me:
            continue
        loc = int(c.get("location", 0))
        if loc != LOC_EXTRA:
            continue
        saw_my_extra_zone = True
        pos = int(c.get("position", 0))
        if pos & POS_FACEDOWN:
            cid = int(c.get("code", 0) or 0) & 0x7FFFFFFF
            if cid > 0:
                extra_codes.append(cid)
    if not saw_my_extra_zone:
        fallback_extra = getattr(board, "my_remaining_extra", None)
        if fallback_extra is None:
            fallback_extra = getattr(board, "my_extra_init_codes", None)
        for raw in fallback_extra or []:
            try:
                cid = int(raw) & 0x7FFFFFFF
            except Exception:
                continue
            if cid > 0:
                extra_codes.append(cid)
    return main_codes, extra_codes


def serialize_fow_board(
    board: Any,
    card_store: CardTextStore,
    decision: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], List[int]]:
    """Strictly Fog-of-War-safe board summary + deduplicated visible card IDs."""
    me = int(getattr(board, "perspective_player", 0)) & 1
    opp = 1 - me
    turn_player = int(getattr(board, "turn_player", 0)) & 1
    turn_count = int(getattr(board, "turn_count", 0))
    phase = int(getattr(board, "phase", 0))
    lp = list(getattr(board, "lp", [8000, 8000]))
    deck_counts = list(getattr(board, "deck_counts", [0, 0]))
    extra_counts = list(getattr(board, "extra_counts", [0, 0]))
    zones = getattr(board, "zones", {}) or {}
    current_chain = getattr(board, "current_chain", []) or []

    visible_ids: Set[int] = set()

    def _collect(player: int) -> Dict[str, Any]:
        hand: List[str] = []
        hand_hidden = 0
        mzone: List[str] = []
        szone: List[str] = []
        grave: List[str] = []
        removed: List[str] = []
        removed_hidden = 0
        extra_faceup: List[str] = []
        extra_facedown = 0
        for key in sorted(zones.keys()):
            c = zones[key]
            con = int(c.get("controller", -1)) & 1
            if con != player:
                continue
            loc = int(c.get("location", 0))
            hidden = _is_zone_card_hidden(c, me)
            if loc == LOC_HAND:
                if hidden:
                    hand_hidden += 1
                else:
                    hand.append(_format_zone_card(c, me, card_store, visible_ids))
            elif loc == LOC_MZONE:
                mzone.append(_format_zone_card(c, me, card_store, visible_ids))
            elif loc == LOC_SZONE:
                szone.append(_format_zone_card(c, me, card_store, visible_ids))
            elif loc == LOC_GRAVE:
                grave.append(_format_zone_card(c, me, card_store, visible_ids))
            elif loc == LOC_REMOVED:
                if hidden:
                    removed_hidden += 1
                else:
                    removed.append(_format_zone_card(c, me, card_store, visible_ids))
            elif loc == LOC_EXTRA:
                if hidden:
                    extra_facedown += 1
                else:
                    extra_faceup.append(_format_zone_card(c, me, card_store, visible_ids))
        info: Dict[str, Any] = {
            "lp": lp[player] if player < len(lp) else 8000,
            "deck_count": deck_counts[player] if player < len(deck_counts) else 0,
            "extra_count": extra_counts[player] if player < len(extra_counts) else 0,
            "hand": hand,
            "hand_hidden_count": hand_hidden,
            "mzone": mzone,
            "szone": szone,
            "grave": grave,
            "removed": removed,
            "removed_hidden_count": removed_hidden,
            "extra_faceup": extra_faceup,
            "extra_facedown_count": extra_facedown,
        }
        return info

    my_info = _collect(me)
    opp_info = _collect(opp)
    opp_known_raw = getattr(board, "opp_known_hand_counts", None) or {}
    opp_known_labels: List[str] = []
    opp_known_total = 0
    if isinstance(opp_known_raw, dict):
        for raw_cid in sorted(opp_known_raw.keys()):
            try:
                cid = int(raw_cid) & 0x7FFFFFFF
                cnt = int(opp_known_raw[raw_cid])
            except (TypeError, ValueError):
                continue
            if cid <= 0 or cnt <= 0:
                continue
            visible_ids.add(cid)
            nm = card_store.get_name(cid) or str(cid)
            opp_known_labels.append(f"{nm}×{cnt}")
            opp_known_total += cnt
    opp_info["known_hand_labels"] = opp_known_labels
    opp_info["known_hand_count"] = opp_known_total

    my_rem_main_codes, my_rem_extra_codes = _extract_my_remaining_decks(board, zones, me)
    my_info["remaining_main_summary"] = _format_code_counts(my_rem_main_codes, card_store)
    my_info["remaining_extra_summary"] = _format_code_counts(my_rem_extra_codes, card_store)

    my_used_hopt_codes = _extract_my_used_hopt_codes(board, me)
    my_used_hopt_labels: List[str] = []
    for cid in my_used_hopt_codes:
        nm = card_store.get_name(cid) or str(cid)
        my_used_hopt_labels.append(f"{nm}[{cid}]")

    chain_items: List[str] = []
    for idx, ch in enumerate(current_chain, 1):
        if not isinstance(ch, dict):
            continue
        ch_con = int(ch.get("controller", ch.get("player", -1)))
        ch_code = int(ch.get("code", ch.get("card_code", 0)) or 0) & 0x7FFFFFFF
        ch_loc = int(ch.get("location", 0))
        actor = "我方" if (ch_con & 1) == me else "对方"
        if ch.get("is_masked") or ch_code <= 0:
            chain_items.append(f"C{idx} {actor} 未知效果")
        else:
            visible_ids.add(ch_code)
            chain_items.append(f"C{idx} {actor} {card_store.get_name(ch_code)}[{ch_code}] ({LOC_LABELS.get(ch_loc, '')})")

    # Include candidate card codes (strictly excluding masked / 0 codes)
    if isinstance(decision, dict):
        for act in decision.get("legal_actions", []) or []:
            if not isinstance(act, dict):
                continue
            cc = int(act.get("card_code", 0) or 0) & 0x7FFFFFFF
            if cc > 0:
                visible_ids.add(cc)

    board_obj = {
        "turn": turn_count,
        "turn_owner": "我方" if turn_player == me else "对方",
        "phase": PHASE_LABELS.get(phase, f"0x{phase:X}"),
        "me": my_info,
        "opp": opp_info,
        "current_chain": chain_items,
        "my_used_hopt": my_used_hopt_labels,
        "my_turn_summon_count": int(getattr(board, "my_turn_summon_count", 0) or 0),
    }
    return board_obj, sorted(visible_ids)


def _format_outcome_diff(
    diff: Dict[str, Any],
    card_store: CardTextStore,
    card_names: Optional[Dict[int, str]] = None,
) -> str:
    def _nm(raw_code: Any) -> str:
        cid = int(raw_code or 0) & 0x7FFFFFFF
        if cid <= 0:
            return "未知"
        if card_names and cid in card_names and card_names[cid]:
            return str(card_names[cid])
        return card_store.get_name(cid) or str(cid)

    tags: List[str] = []
    lp_me = int(diff.get("lp_delta_me", 0) or 0)
    lp_opp = int(diff.get("lp_delta_opp", 0) or 0)
    if lp_me != 0:
        tags.append(f"我方LP{lp_me:+d}")
    if lp_opp != 0:
        tags.append(f"对方LP{lp_opp:+d}")

    my_m_d = int(diff.get("my_mzone_delta", 0) or 0)
    my_m_add = [_nm(c) for c in (diff.get("my_mzone_added") or []) if int(c or 0) > 0]
    if my_m_d != 0:
        s = f"我方怪{my_m_d:+d}"
        if my_m_add:
            s += f"({', '.join(my_m_add)})"
        tags.append(s)
    elif my_m_add:
        tags.append(f"我方怪登场({', '.join(my_m_add)})")

    opp_m_d = int(diff.get("opp_mzone_delta", 0) or 0)
    opp_m_rem = [_nm(c) for c in (diff.get("opp_mzone_removed") or []) if int(c or 0) > 0]
    if opp_m_d != 0:
        s = f"对方怪{opp_m_d:+d}"
        if opp_m_rem:
            s += f"({', '.join(opp_m_rem)})"
        tags.append(s)
    elif opp_m_rem:
        tags.append(f"对方怪离场({', '.join(opp_m_rem)})")

    for key, label in (
        ("my_szone_delta", "我方魔陷"),
        ("opp_szone_delta", "对方魔陷"),
        ("my_hand_delta", "手牌"),
        ("my_grave_delta", "我方墓"),
        ("opp_grave_delta", "对方墓"),
    ):
        val = int(diff.get(key, 0) or 0)
        if val != 0:
            tags.append(f"{label}{val:+d}")

    if diff.get("duel_ended"):
        tags.append(f"决斗结束(胜者={diff.get('winner', -1)})")
    elif diff.get("opp_chain_window"):
        tags.append("对方可能有连锁时点")
    else:
        nxt = str(diff.get("next_decision_type") or "").strip()
        if nxt:
            nxt_cnt = int(diff.get("next_legal_count", 0) or 0)
            tags.append(f"后续={nxt}({nxt_cnt})")

    if diff.get("has_random_event"):
        tags.append("含随机")

    if not tags:
        return ""
    return f" -> [ocgcore实测: {', '.join(tags)}]"


def _format_combo_rollout(
    combo_rollout: Dict[str, Any],
    card_store: CardTextStore,
    card_names: Optional[Dict[int, str]] = None,
) -> str:
    steps = int(combo_rollout.get("steps_taken", 0) or 0)
    if steps <= 0:
        return ""

    def _nm(raw_code: Any) -> str:
        cid = int(raw_code or 0) & 0x7FFFFFFF
        if cid <= 0:
            return "未知"
        if card_names and cid in card_names and card_names[cid]:
            return str(card_names[cid])
        return card_store.get_name(cid) or str(cid)

    mzone_names = [_nm(c) for c in (combo_rollout.get("final_my_mzone") or []) if int(c or 0) > 0]
    mzone_str = "+".join(mzone_names) if mzone_names else "无"
    total_atk = int(combo_rollout.get("final_my_total_atk", 0) or 0)
    hand_cnt = int(combo_rollout.get("final_my_hand_count", 0) or 0)
    raw_wp = float(combo_rollout.get("final_eval_win_prob", 0.5) or 0.5)
    win_pct = int(round(max(0.0, min(1.0, raw_wp)) * 100.0))
    return f" | [沙盒展开参考({steps}步): 终场怪={mzone_str}, 总打点={total_atk}, 剩手牌={hand_cnt}, 参考胜率={win_pct}%]"


def _format_action_line(
    idx: int,
    act: Dict[str, Any],
    card_store: CardTextStore,
    me: int,
    card_names: Optional[Dict[int, str]] = None,
    opp_has_hand_or_backrow: bool = False,
) -> str:
    cat = str(act.get("category", "unknown"))
    cat_zh = CATEGORY_LABELS.get(cat, cat)
    cc = int(act.get("card_code", 0) or 0) & 0x7FFFFFFF
    loc = int(act.get("location", 0) or 0)
    seq = int(act.get("sequence", 0) or 0)
    tc = act.get("target_controller")
    parts: List[str] = [f"[{idx}] {cat_zh}({cat})"]
    raw_desc: Any = act.get("desc_id")
    if not raw_desc:
        raw_desc = act.get("desc")
    if not raw_desc:
        raw_desc = act.get("effect_desc")
    effect_hint = card_store.get_effect_hint(cc, raw_desc)
    if cc > 0:
        card_part = f"{card_store.get_name(cc)}[{cc}]"
        if effect_hint:
            card_part = f"{card_part} (效果提示: {effect_hint})"
        parts.append(card_part)
    elif effect_hint:
        parts.append(f"(效果提示: {effect_hint})")
    if loc > 0:
        owner = ""
        if isinstance(tc, int) and tc in (0, 1):
            owner = "我方" if (tc & 1) == me else "对方"
        parts.append(f"{owner}{LOC_LABELS.get(loc, hex(loc))}#{seq}")
    if cat == "position":
        pl = _pos_label(int(act.get("raw_responsei", 0) or 0))
        if pl:
            parts.append(pl)
    line = " | ".join(parts)
    od = act.get("outcome_diff")
    if isinstance(od, dict) and od:
        line += _format_outcome_diff(od, card_store, card_names=card_names)
        if od.get("opp_chain_window") and opp_has_hand_or_backrow:
            line += " [对手有连锁窗口/可能吃坑]"
    cr = act.get("combo_rollout")
    if isinstance(cr, dict) and int(cr.get("steps_taken", 0) or 0) > 0:
        line += _format_combo_rollout(cr, card_store, card_names=card_names)
    return line


def _format_action_label_compact(act: Dict[str, Any], card_store: CardTextStore) -> str:
    cat = str(act.get("category", "unknown"))
    cat_zh = CATEGORY_LABELS.get(cat, cat)
    cc = int(act.get("card_code", 0) or 0) & 0x7FFFFFFF
    if cc > 0:
        nm = card_store.get_name(cc)
        return f"{cat_zh}:{nm}"
    if cat == "position":
        pl = _pos_label(int(act.get("raw_responsei", 0) or 0))
        if pl:
            return f"{cat_zh}:{pl}"
    return cat_zh


def format_decision_log(
    turn: int,
    phase: int,
    advice: Dict[str, Any],
    decision: Dict[str, Any],
    card_store: CardTextStore,
) -> str:
    """Compact single-line Chinese console log for live play visibility."""
    phase_s = PHASE_LABELS.get(int(phase), f"0x{int(phase):X}")
    mode_s = str(advice.get("model_mode", "unknown"))
    telem = advice.get("telemetry") if isinstance(advice.get("telemetry"), dict) else {}
    lat_ms = float(telem.get("search_ms", 0.0) or 0.0)
    rec_id = int(advice.get("recommended_action_id", 0) or 0)
    chosen_act: Optional[Dict[str, Any]] = None
    for act in decision.get("legal_actions", []) or []:
        if int(act.get("action_id", -999)) == rec_id:
            chosen_act = act
            break
    if chosen_act is None and (decision.get("legal_actions") or []):
        chosen_act = decision["legal_actions"][0]
    action_label = _format_action_label_compact(chosen_act, card_store) if chosen_act else f"id={rec_id}"
    reason = _clean_text(str(advice.get("llm_reason") or ""), max_chars=50)
    retry_tag = " [json_retry_ok]" if advice.get("json_retry_ok") else ""
    deep_tag = ""
    if advice.get("deep_2pass"):
        total_ms = float(advice.get("deep_total_ms", lat_ms) or lat_ms)
        p1_stat = "ok" if advice.get("deep_pass1_ok") else "fallback"
        deep_tag = f" [DEEP-2PASS {p1_stat} {total_ms:.0f}ms]"
    return f"[DSH T{int(turn)} {phase_s}] {mode_s}{retry_tag}{deep_tag} ({lat_ms:.0f}ms) -> {action_label} | {reason}"


class DuelActionMemory:
    """Per-duel short-term action memory, public opp card log, and same-phase pass markers."""

    def __init__(self, max_actions: int = 8, max_opp_cards: int = 12) -> None:
        self.max_actions = max(1, int(max_actions))
        self.max_opp_cards = max(1, int(max_opp_cards))
        self.recent_actions: List[str] = []
        self.opp_revealed_cards: List[str] = []
        self._opp_revealed_seen: Set[str] = set()
        self.pass_chain_marks: Set[Tuple[int, int, int]] = set()
        self.last_action_turn: int = -1
        self.last_action_phase: int = -1
        self.last_action_card_code: int = 0

    def reset(self) -> None:
        self.recent_actions.clear()
        self.opp_revealed_cards.clear()
        self._opp_revealed_seen.clear()
        self.pass_chain_marks.clear()
        self.last_action_turn = -1
        self.last_action_phase = -1
        self.last_action_card_code = 0

    def note_action_card(self, turn: int, phase: int, card_code: int) -> None:
        cc = int(card_code or 0) & 0x7FFFFFFF
        self.last_action_turn = int(turn)
        self.last_action_phase = int(phase)
        self.last_action_card_code = cc

    def get_last_action_card(self, turn: int, phase: int) -> int:
        if self.last_action_turn == int(turn) and self.last_action_phase == int(phase):
            return int(self.last_action_card_code or 0)
        return 0

    def record_action(
        self,
        turn: int,
        phase: int,
        action_label: str,
        reason: str = "",
    ) -> None:
        phase_short = PHASE_LABELS.get(int(phase), f"0x{int(phase):X}")
        # Keep phase code concise inside memory entry
        if "(" in phase_short and phase_short.endswith(")"):
            phase_short = phase_short[phase_short.rfind("(") + 1 : -1]
        rsn = _clean_text(reason, max_chars=24)
        entry = f"[T{int(turn)} {phase_short}] {_clean_text(action_label, max_chars=24)}"
        if rsn:
            entry += f" | {rsn}"
        if len(entry) > 60:
            entry = entry[:57].rstrip() + "..."
        self.recent_actions.append(entry)
        if len(self.recent_actions) > self.max_actions:
            del self.recent_actions[: len(self.recent_actions) - self.max_actions]

    def update_opp_revealed(self, board: Any, card_store: CardTextStore) -> None:
        """Strictly FoW-safe: record only opponent cards in public zones / face-up / chain."""
        me = int(getattr(board, "perspective_player", 0)) & 1
        opp = 1 - me
        zones = getattr(board, "zones", {}) or {}
        candidates: List[int] = []
        for c in zones.values():
            if not isinstance(c, dict):
                continue
            if (int(c.get("controller", -1)) & 1) != opp:
                continue
            if _is_zone_card_hidden(c, me):
                continue
            loc = int(c.get("location", 0))
            if loc not in (LOC_MZONE, LOC_SZONE, LOC_GRAVE, LOC_REMOVED, LOC_EXTRA, LOC_HAND):
                continue
            cc = int(c.get("code", 0) or 0) & 0x7FFFFFFF
            if cc > 0:
                candidates.append(cc)
        for ch in getattr(board, "current_chain", []) or []:
            if not isinstance(ch, dict):
                continue
            if (int(ch.get("controller", ch.get("player", -1))) & 1) != opp:
                continue
            if ch.get("is_masked"):
                continue
            cc = int(ch.get("code", ch.get("card_code", 0)) or 0) & 0x7FFFFFFF
            if cc > 0:
                candidates.append(cc)
        for cc in candidates:
            nm = card_store.get_name(cc)
            if not nm or nm in self._opp_revealed_seen:
                continue
            self._opp_revealed_seen.add(nm)
            self.opp_revealed_cards.append(nm)
            if len(self.opp_revealed_cards) > self.max_opp_cards:
                dropped = self.opp_revealed_cards.pop(0)
                self._opp_revealed_seen.discard(dropped)

    def add_pass_chain(self, turn: int, phase: int, card_code: int) -> None:
        clean = int(card_code) & 0x7FFFFFFF
        if clean > 0:
            self.pass_chain_marks.add((int(turn), int(phase), clean))

    def should_fast_pass(self, turn: int, phase: int, card_code: int) -> bool:
        clean = int(card_code) & 0x7FFFFFFF
        return (int(turn), int(phase), clean) in self.pass_chain_marks

    def format_for_prompt(self) -> str:
        parts: List[str] = []
        if self.recent_actions:
            parts.append("本局近期己方行动（用于保持展开连贯，避免重复或断片）：\n" + "\n".join(f"- {x}" for x in self.recent_actions))
        if self.opp_revealed_cards:
            parts.append("本局已公开对手关键卡：" + "、".join(self.opp_revealed_cards))
        return "\n\n".join(parts)


class DeckMemoryStore:
    """Loads per-archetype deck strategy memos to append to the System Prompt tail."""

    def __init__(self, memory_path: Optional[str] = None, repo_root: Optional[Path] = None) -> None:
        self.repo_root = Path(repo_root) if repo_root else REPO_ROOT
        if memory_path:
            p = Path(memory_path)
            self.memory_path = str(p if p.is_absolute() else (self.repo_root / p))
        else:
            self.memory_path = str(self.repo_root / DEFAULT_DECK_MEMORY_PATH)
        self.entries: List[Dict[str, Any]] = []
        self.default_entry: Dict[str, Any] = {
            "id": "default_modern",
            "title": "通用现代卡组思路",
            "tips": [
                "先攻优先完整展开并建立尽量多样的阻抗终场，避免无意义空过。",
                "后攻先识别对手终场核心阻抗，用诱饵踩坑后再交主轴展开并测算斩杀。",
                "检索/抽滤/特招后连贯使用入手资源，避免遗忘或重复触发低价值时点。",
            ],
        }
        self._load()

    def _load(self) -> None:
        p = Path(self.memory_path)
        if not p.is_file():
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                raw_decks = data.get("decks")
                if isinstance(raw_decks, list):
                    self.entries = [e for e in raw_decks if isinstance(e, dict)]
                raw_def = data.get("default")
                if isinstance(raw_def, dict) and isinstance(raw_def.get("tips"), list):
                    self.default_entry = raw_def
        except Exception:
            return

    def match_deck(
        self,
        deck_name: str,
        main_codes: Optional[Sequence[int]] = None,
        extra_codes: Optional[Sequence[int]] = None,
        card_store: Optional[CardTextStore] = None,
    ) -> Tuple[str, str]:
        """Return (memo_id, formatted_system_prompt_suffix)."""
        name_low = (deck_name or "").strip().lower()
        code_set: Set[int] = set()
        for c in (main_codes or []):
            code_set.add(int(c) & 0x7FFFFFFF)
        for c in (extra_codes or []):
            code_set.add(int(c) & 0x7FFFFFFF)

        matched: Optional[Dict[str, Any]] = None
        # Priority 1: keyword match on deck filename/name
        for ent in self.entries:
            kws = [str(k).strip().lower() for k in (ent.get("keywords") or []) if str(k).strip()]
            if name_low and any(kw in name_low for kw in kws):
                matched = ent
                break
        # Priority 2: core card ID overlap
        if matched is None and code_set:
            best_score = 0
            for ent in self.entries:
                core_ids = {int(x) & 0x7FFFFFFF for x in (ent.get("core_card_ids") or [])}
                hit = len(core_ids & code_set)
                if hit > best_score and hit >= 1:
                    best_score = hit
                    matched = ent

        if matched is not None:
            title = str(matched.get("title") or matched.get("id") or "卡组备忘")
            tips = [str(t).strip() for t in (matched.get("tips") or []) if str(t).strip()][:12]
            text = f"【本局卡组备忘：{title}】\n" + "\n".join(f"- {t}" for t in tips)
            return str(matched.get("id") or "matched"), text

        # Fallback: generic default + top-5 frequent non-staple card composition hint
        title = str(self.default_entry.get("title") or "通用现代卡组思路")
        tips = [str(t).strip() for t in (self.default_entry.get("tips") or []) if str(t).strip()][:6]
        extra_line = ""
        if main_codes and card_store is not None:
            filtered = [int(c) & 0x7FFFFFFF for c in main_codes if (int(c) & 0x7FFFFFFF) not in GENERIC_STAPLE_IDS]
            counts = collections.Counter(filtered)
            top_names: List[str] = []
            for cid, _ in counts.most_common(8):
                nm = card_store.get_name(cid)
                if nm and nm not in top_names:
                    top_names.append(nm)
                if len(top_names) >= 5:
                    break
            if top_names:
                extra_line = f"\n- 当前卡组高频核心构成：{'、'.join(top_names)}。"
        text = f"【本局卡组备忘：{title}】\n" + "\n".join(f"- {t}" for t in tips) + extra_line
        return str(self.default_entry.get("id") or "default_modern"), text


def _has_any_link_monster(board: Any, card_store: CardTextStore, me: int) -> bool:
    for c in (getattr(board, "zones", {}) or {}).values():
        if not isinstance(c, dict):
            continue
        if int(c.get("location", 0)) != LOC_MZONE:
            continue
        if _is_zone_card_hidden(c, me):
            continue
        if int(c.get("link", 0) or 0) > 0:
            return True
        if (int(c.get("type", 0) or 0) & TYPE_LINK) != 0:
            return True
        cc_z = int(c.get("code", 0) or 0) & 0x7FFFFFFF
        if cc_z > 0:
            card_z = card_store.get(cc_z)
            if card_z is not None and (int(card_z.get("type", 0)) & TYPE_LINK) != 0:
                return True
    return False


def _collect_place_related_codes(
    board: Any,
    decision: Dict[str, Any],
    memory: Optional[DuelActionMemory],
) -> Set[int]:
    codes: Set[int] = set()
    dc = int(decision.get("card_code", 0) or 0) & 0x7FFFFFFF
    if dc > 0:
        codes.add(dc)
    for act in decision.get("legal_actions", []) or []:
        if isinstance(act, dict):
            cc = int(act.get("card_code", 0) or 0) & 0x7FFFFFFF
            if cc > 0:
                codes.add(cc)
    for ch_src in (
        decision.get("current_chain"),
        getattr(board, "current_chain", None),
    ):
        if not isinstance(ch_src, (list, tuple)):
            continue
        for ch in ch_src:
            if isinstance(ch, dict):
                cc = int(ch.get("code", 0) or 0) & 0x7FFFFFFF
                if cc > 0:
                    codes.add(cc)
    if memory is not None:
        turn_v = int(getattr(board, "turn_count", 0))
        phase_v = int(getattr(board, "phase", 0))
        last_cc = memory.get_last_action_card(turn_v, phase_v)
        if last_cc > 0:
            codes.add(last_cc)
    return codes


def fast_filter_action(
    board: Any,
    decision: Dict[str, Any],
    card_store: CardTextStore,
    memory: Optional[DuelActionMemory] = None,
) -> Optional[Dict[str, Any]]:
    """Conservative zero-API fast filter for low-value prompts (SelectPosition, SelectPlace & pass_chain)."""
    dec_type = str(decision.get("decision_type", ""))
    legal = decision.get("legal_actions", []) or []
    if len(legal) <= 1:
        return None

    # Rule A: SelectPosition with only face-up ATK vs face-up DEF
    if dec_type == "SelectPosition" and len(legal) == 2:
        pos_map: Dict[int, int] = {}
        card_code = 0
        for i, act in enumerate(legal):
            raw_pos = int(act.get("raw_responsei", 0) or 0)
            pos_map[raw_pos] = i
            if not card_code:
                card_code = int(act.get("card_code", 0) or 0) & 0x7FFFFFFF
        if set(pos_map.keys()) == {POS_FACEUP_ATTACK, POS_FACEUP_DEFENSE} and card_code > 0:
            card = card_store.get(card_code)
            if card is not None and (int(card.get("type", 0)) & TYPE_MONSTER):
                atk = int(card.get("atk", -1))
                dfn = int(card.get("def", -1))
                if atk >= 0 and dfn >= 0:
                    nm = card.get("name") or str(card_code)
                    if atk >= dfn and atk > 0:
                        idx = pos_map[POS_FACEUP_ATTACK]
                        return _build_llm_advice(
                            decision=decision,
                            picked_idx=idx,
                            reason_text=f"快判：{nm}攻{atk}≥守{dfn}选表攻",
                            card_store=card_store,
                            model_mode="llm_fast_pos",
                            latency_ms=0.0,
                            visible_card_count=1,
                            model_name="fast_filter",
                        )
                    if atk == 0 and dfn >= 1500:
                        idx = pos_map[POS_FACEUP_DEFENSE]
                        return _build_llm_advice(
                            decision=decision,
                            picked_idx=idx,
                            reason_text=f"快判：{nm}攻0/守{dfn}选表守",
                            card_store=card_store,
                            model_mode="llm_fast_pos",
                            latency_ms=0.0,
                            visible_card_count=1,
                            model_name="fast_filter",
                        )

    # Rule B: Same-(turn, phase) short-lived chain pass suppression
    if memory is not None and dec_type in ("SelectChain", "SelectEffectYN"):
        turn = int(getattr(board, "turn_count", 0))
        phase = int(getattr(board, "phase", 0))
        skip_cats = ("cancel", "no")
        skip_idx: Optional[int] = None
        active_codes: Set[int] = set()
        for i, act in enumerate(legal):
            cat = str(act.get("category", "")).lower()
            if cat in skip_cats:
                skip_idx = i
            else:
                cc = int(act.get("card_code", 0) or 0) & 0x7FFFFFFF
                if cc <= 0:
                    return None
                active_codes.add(cc)
        if skip_idx is not None and len(active_codes) == 1:
            only_code = next(iter(active_codes))
            if memory.should_fast_pass(turn, phase, only_code):
                nm = card_store.get_name(only_code)
                return _build_llm_advice(
                    decision=decision,
                    picked_idx=skip_idx,
                    reason_text=f"同阶段静默跳过：{nm}",
                    card_store=card_store,
                    model_mode="llm_fast_pass",
                    latency_ms=0.0,
                    visible_card_count=1,
                    model_name="fast_filter",
                )

    # Rule C: SelectPlace (own zone only; no SelectDisfield; no Link monsters on either side; no column keywords)
    if dec_type == "SelectPlace":
        me = int(getattr(board, "perspective_player", 0)) & 1
        dec_player = decision.get("player")
        if dec_player is not None and (int(dec_player) & 1) != me:
            return None
        raw_resps = decision.get("raw_responses")
        has_aligned_raw = isinstance(raw_resps, (list, tuple)) and len(raw_resps) == len(legal)
        locs: Set[int] = set()
        for i, act in enumerate(legal):
            if not isinstance(act, dict):
                return None
            if str(act.get("category", "")).strip().lower() != "place":
                return None
            loc = int(act.get("location", 0) or 0)
            seq = act.get("sequence")
            if loc not in (LOC_MZONE, LOC_SZONE) or seq is None or isinstance(seq, bool):
                return None
            seq_i = int(seq)
            if loc == LOC_MZONE and seq_i not in (0, 1, 2, 3, 4, 5, 6):
                return None
            if loc == LOC_SZONE and seq_i not in (0, 1, 2, 3, 4, 5):
                return None
            tc = act.get("target_controller")
            if tc is not None and (int(tc) & 1) != me:
                return None
            ctrl = act.get("controller")
            if ctrl is not None and (int(ctrl) & 1) != me:
                return None
            if has_aligned_raw:
                rb = raw_resps[i]
                if not isinstance(rb, (bytes, bytearray)) or len(rb) != 3:
                    return None
                if (rb[0] & 1) != me:
                    return None
            locs.add(loc)
        if len(locs) != 1:
            return None
        if _has_any_link_monster(board, card_store, me):
            return None
        for cc in _collect_place_related_codes(board, decision, memory):
            card = card_store.get(cc)
            if card is None:
                continue
            desc = str(card.get("desc") or "")
            if any(kw in desc for kw in PLACE_COLUMN_KEYWORDS):
                return None

        best_idx = 0
        best_rank = (99, 99)
        only_loc = next(iter(locs))
        for i, act in enumerate(legal):
            seq_i = int(act.get("sequence", -1))
            if only_loc == LOC_MZONE:
                if seq_i in EMZ_PLACE_ORDER:
                    rank = (0, EMZ_PLACE_ORDER.index(seq_i))
                elif seq_i in MMZ_PLACE_ORDER:
                    rank = (1, MMZ_PLACE_ORDER.index(seq_i))
                else:
                    rank = (9, seq_i)
            else:
                if seq_i in SZ_PLACE_ORDER:
                    rank = (2, SZ_PLACE_ORDER.index(seq_i))
                elif seq_i == 5:
                    rank = (3, 0)
                else:
                    rank = (9, seq_i)
            if rank < best_rank:
                best_rank = rank
                best_idx = i
        picked_seq = int(legal[best_idx].get("sequence", 0))
        if only_loc == LOC_MZONE:
            if picked_seq in EMZ_PLACE_ORDER:
                reason_s = f"快判：优先空闲额外怪兽区(格{picked_seq})"
            else:
                reason_s = f"快判：中央优先主怪兽区(格{picked_seq})"
        else:
            reason_s = f"快判：避开中间格选魔陷区(格{picked_seq})"
        return _build_llm_advice(
            decision=decision,
            picked_idx=best_idx,
            reason_text=reason_s,
            card_store=card_store,
            model_mode="llm_fast_place",
            latency_ms=0.0,
            visible_card_count=0,
            model_name="fast_filter",
        )

    return None


BASE_SYSTEM_PROMPT = (
    "你是顶级的游戏王大师决斗/OCG实机AI选手（支持DIY扩展卡）。"
    "请严格依据当前公开局面、合法候选列表以及附带的中文卡面效果文本，做出最有利于获胜的决策。"
    "思考过程务必简洁凝练，不要冗长复述卡文，优先留足预算输出完整合法 JSON。"
    "你必须只输出一个合法的 JSON 对象，格式严格为："
    '{"action_index": <0到N-1的整数>, "reason": "<30字以内的简短中文理由>", "pass_chain_card": <可选,整数卡号>, "turn_plan": "<可选,<=140字>"}。'
    "其中 pass_chain_card 仅在你认为本回合当前阶段若再次只询问某张卡要不要连锁发动可直接跳过时填写该卡卡号，否则省略。"
    "其中 turn_plan 为可选字段：主阶起手或局势变化时填写本回合展开目标与吃坑备选线（<=140字），其余步骤可省略并沿用当前计划。"
    "严禁输出任何 JSON 以外的文字，严禁选择超出候选范围的索引。"
    "注意：不要自杀式攻击高攻怪兽；有展开资源时优先合理展开与做场；面对对手关键动作时合理交手坑/连锁；留意已用 HOPT 限制与同卡多效果提示。"
    "`[沙盒展开参考]` 仅为按常规策略顺推的保底终场样本，并非唯一展开线，请结合完整卡面与当前战略自主拍板。"
)


def _format_deck_summary_text(
    deck_name: str,
    main_codes: Optional[Sequence[int]],
    extra_codes: Optional[Sequence[int]],
    card_store: Optional[CardTextStore],
) -> str:
    if card_store is None or (not main_codes and not extra_codes):
        return ""
    parts: List[str] = []
    title = (deck_name or "").strip() or "当前卡组"
    parts.append(f"【己方初始卡组摘要：{title}】")
    if main_codes:
        parts.append(f"- 主卡组({len(main_codes)}张): {_format_code_counts(main_codes, card_store)}")
    if extra_codes:
        parts.append(f"- 额外卡组({len(extra_codes)}张): {_format_code_counts(extra_codes, card_store)}")
    return "\n".join(parts)


class StatefulDuelSession:
    """Single-duel multi-turn conversation state maximizing DeepSeek prefix cache hits."""

    def __init__(
        self,
        max_turns: int = DEFAULT_STATEFUL_MAX_TURNS,
        max_chars: int = DEFAULT_STATEFUL_MAX_CHARS,
        keep_recent_turns: int = DEFAULT_STATEFUL_KEEP_RECENT,
    ) -> None:
        self.max_turns = max(2, int(max_turns))
        self.max_chars = max(8000, int(max_chars))
        self.keep_recent_turns = max(2, min(int(keep_recent_turns), self.max_turns))
        self.system_prompt: str = ""
        self.history: List[Dict[str, str]] = []
        self.sent_card_ids: Set[int] = set()
        self.deck_name: str = ""
        self.deck_memo_text: str = ""
        self.deck_summary_text: str = ""
        self.completed_turns: int = 0
        self.current_turn_plan: Optional[Dict[str, Any]] = None
        self.main_decision_turn: Optional[int] = None

    def reset(
        self,
        deck_name: str = "",
        main_codes: Optional[Sequence[int]] = None,
        extra_codes: Optional[Sequence[int]] = None,
        deck_memo_text: str = "",
        card_store: Optional[CardTextStore] = None,
    ) -> None:
        self.system_prompt = ""
        self.history.clear()
        self.sent_card_ids.clear()
        self.deck_name = (deck_name or "").strip()
        self.deck_memo_text = (deck_memo_text or "").strip()
        self.deck_summary_text = _format_deck_summary_text(
            self.deck_name, main_codes, extra_codes, card_store
        )
        self.completed_turns = 0
        self.current_turn_plan = None
        self.main_decision_turn = None
        if self.deck_memo_text or self.deck_summary_text:
            self.build_system_prompt(self.deck_memo_text)

    def sync_turn(self, turn: int) -> None:
        """Clear stale TurnPlan automatically when duel turn advances."""
        t = int(turn)
        if self.current_turn_plan is not None and int(self.current_turn_plan.get("turn", -1)) != t:
            self.current_turn_plan = None
        if self.main_decision_turn is not None and self.main_decision_turn != t:
            self.main_decision_turn = None

    def update_turn_plan(self, turn: int, phase: int, plan: str) -> None:
        """Store or overwrite current turn plan, truncated strictly to <= 140 chars."""
        t = int(turn)
        self.sync_turn(t)
        cleaned = re.sub(r"\s+", " ", str(plan or "")).strip()
        if not cleaned:
            return
        if len(cleaned) > TURN_PLAN_MAX_CHARS:
            cleaned = cleaned[:TURN_PLAN_MAX_CHARS]
        self.current_turn_plan = {
            "turn": t,
            "phase": int(phase),
            "plan": cleaned,
            "step": int(self.completed_turns + 1),
        }

    def get_turn_plan_text(self, turn: int) -> str:
        self.sync_turn(turn)
        if not self.current_turn_plan:
            return ""
        return str(self.current_turn_plan.get("plan") or "")

    def mark_main_decision(self, turn: int) -> None:
        self.main_decision_turn = int(turn)

    def build_system_prompt(self, deck_memo_text: str = "") -> str:
        """Freeze system prompt on first build so prefix remains byte-identical all duel."""
        if self.system_prompt:
            return self.system_prompt
        blocks: List[str] = [BASE_SYSTEM_PROMPT]
        memo = (self.deck_memo_text or deck_memo_text or "").strip()
        if memo:
            self.deck_memo_text = memo
            blocks.append(memo)
        if self.deck_summary_text:
            blocks.append(self.deck_summary_text)
        self.system_prompt = "\n\n".join(blocks)
        return self.system_prompt

    def get_messages(self, extra_user: Optional[str] = None) -> List[Dict[str, str]]:
        """Return sanitized messages (role + content only; never reasoning_content)."""
        msgs: List[Dict[str, str]] = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        for m in self.history:
            role = str(m.get("role", ""))
            if role in ("user", "assistant"):
                msgs.append({"role": role, "content": str(m.get("content", ""))})
        if extra_user is not None:
            msgs.append({"role": "user", "content": str(extra_user)})
        return msgs

    def total_chars(self) -> int:
        return len(self.system_prompt) + sum(len(m.get("content", "")) for m in self.history)

    def turn_pair_count(self) -> int:
        return len(self.history) // 2

    def _trim_history(self) -> None:
        pairs = self.turn_pair_count()
        if pairs <= self.max_turns and self.total_chars() <= self.max_chars:
            return
        keep_msgs = self.keep_recent_turns * 2
        if len(self.history) > keep_msgs:
            self.history = self.history[-keep_msgs:]
        while len(self.history) > 4 and self.total_chars() > self.max_chars:
            self.history = self.history[2:]

    def commit_turn(
        self,
        user_content: str,
        assistant_content: str,
        sent_ids: Optional[Sequence[int]] = None,
    ) -> None:
        self.history.append({"role": "user", "content": str(user_content)})
        self.history.append({"role": "assistant", "content": str(assistant_content)})
        if sent_ids:
            for cid in sent_ids:
                try:
                    clean = int(cid) & 0x7FFFFFFF
                except Exception:
                    continue
                if clean > 0:
                    self.sent_card_ids.add(clean)
        self.completed_turns += 1
        self._trim_history()

    def record_action_summary(
        self,
        turn: int,
        phase: int,
        decision_type: str,
        picked_idx: int,
        action_label: str,
        reason: str,
        model_mode: str,
    ) -> None:
        """Append compact user/assistant turn for fast-filtered, single-option, or fallback actions."""
        if not self.system_prompt:
            self.build_system_prompt()
        phase_s = PHASE_LABELS.get(int(phase), f"0x{int(phase):X}")
        u_brief = f"[T{int(turn)} {phase_s} | {decision_type}] 自动/快速记录"
        a_obj = {
            "action_index": int(picked_idx),
            "action": _clean_text(action_label, max_chars=48),
            "reason": _clean_text(reason, max_chars=60),
            "mode": str(model_mode),
        }
        self.commit_turn(u_brief, json.dumps(a_obj, ensure_ascii=False), sent_ids=None)


def build_action_prompt_with_meta(
    board: Any,
    decision: Dict[str, Any],
    card_store: CardTextStore,
    max_desc_chars: int = DEFAULT_DESC_MAX_CHARS,
    memory: Optional[DuelActionMemory] = None,
    deck_memory_text: str = "",
    sent_card_ids: Optional[Set[int]] = None,
    system_prompt_override: Optional[str] = None,
    card_names: Optional[Dict[int, str]] = None,
    turn_plan_text: str = "",
    deep_pass1_notes: str = "",
    consume_events: bool = True,
) -> Tuple[str, str, List[int], List[int]]:
    """Build prompts returning (system_prompt, user_prompt, visible_ids, new_card_ids_sent)."""
    board_obj, visible_ids = serialize_fow_board(board, card_store, decision=decision)
    me = int(getattr(board, "perspective_player", 0)) & 1
    legal = decision.get("legal_actions", []) or []
    dec_type = str(decision.get("decision_type", "Unknown"))

    public_events: List[str] = []
    if consume_events:
        consume_fn = getattr(board, "consume_public_events", None)
        if callable(consume_fn):
            try:
                raw_evs = consume_fn()
                if isinstance(raw_evs, list):
                    public_events = [str(e).strip() for e in raw_evs if str(e).strip()]
            except Exception:
                public_events = []
    else:
        raw_pending = getattr(board, "pending_public_events", None)
        if isinstance(raw_pending, list):
            public_events = [str(e).strip() for e in raw_pending[:20] if str(e).strip()]

    def _fmt_side(label: str, s: Dict[str, Any], include_remaining: bool = False) -> str:
        known_labels = s.get("known_hand_labels") or []
        known_cnt = int(s.get("known_hand_count", 0) or 0)
        if known_labels:
            total_hand = int(s.get("hand_hidden_count", 0) or 0) + len(s["hand"])
            unk_left = max(0, total_hand - known_cnt - len(s["hand"]))
            parts_h: List[str] = []
            if s["hand"]:
                parts_h.extend(s["hand"])
            parts_h.append(f"已知明牌 [{', '.join(known_labels)}]")
            if unk_left > 0:
                hand_s = ", ".join(parts_h) + f" + 未知手牌×{unk_left}"
            else:
                hand_s = ", ".join(parts_h)
        else:
            hand_s = ", ".join(s["hand"]) if s["hand"] else "无"
            if s["hand_hidden_count"] > 0:
                hand_s = (hand_s + ", " if s["hand"] else "") + f"未知手牌×{s['hand_hidden_count']}"
        rem_s = ", ".join(s["removed"]) if s["removed"] else "无"
        if s["removed_hidden_count"] > 0:
            rem_s = (rem_s + ", " if s["removed"] else "") + f"里侧除外×{s['removed_hidden_count']}"
        ex_s = ", ".join(s["extra_faceup"]) if s["extra_faceup"] else "无"
        if s["extra_facedown_count"] > 0:
            ex_s = (ex_s + ", " if s["extra_faceup"] else "") + f"里侧额外×{s['extra_facedown_count']}"
        lines = [
            f"【{label}】LP={s['lp']} 卡组剩={s['deck_count']} 额外剩={s['extra_count']}",
            f"  手牌: {hand_s}",
            f"  怪兽区: {', '.join(s['mzone']) if s['mzone'] else '空'}",
            f"  魔陷区: {', '.join(s['szone']) if s['szone'] else '空'}",
            f"  墓地: {', '.join(s['grave']) if s['grave'] else '空'}",
            f"  除外: {rem_s}",
            f"  额外: {ex_s}",
        ]
        if include_remaining:
            rem_main = str(s.get("remaining_main_summary") or "")
            rem_extra = str(s.get("remaining_extra_summary") or "")
            if rem_main:
                lines.append(f"  剩余主卡组清单: {rem_main}")
            if rem_extra:
                lines.append(f"  剩余额外卡组清单: {rem_extra}")
        return "\n".join(lines)

    opp_hand_or_backrow = _opp_has_field_or_hand(board)
    cand_lines = [
        _format_action_line(
            i,
            act,
            card_store,
            me,
            card_names=card_names,
            opp_has_hand_or_backrow=opp_hand_or_backrow,
        )
        for i, act in enumerate(legal)
    ]
    if sent_card_ids is not None:
        new_ids = [cid for cid in visible_ids if cid not in sent_card_ids]
        already_ids = [cid for cid in visible_ids if cid in sent_card_ids]
    else:
        new_ids = list(visible_ids)
        already_ids = []
    card_lines = [card_store.format_card_brief(cid, max_desc_chars=max_desc_chars) for cid in new_ids]
    already_note = ""
    if already_ids:
        already_labels = [f"{card_store.get_name(cid)}[{cid}]" for cid in already_ids]
        already_note = f"（已在前序轮次发过完整效果，请直接参照上文：{', '.join(already_labels)}）"

    extra_hints: List[str] = []
    if decision.get("cancelable"):
        extra_hints.append("可取消")
    if "min_select" in decision or "max_select" in decision:
        extra_hints.append(f"选择数量 {decision.get('min_select', 1)}~{decision.get('max_select', 1)}")
    if decision.get("hint_msg"):
        extra_hints.append(f"提示码={decision.get('hint_msg')}")
    hint_str = f"（{'，'.join(extra_hints)}）" if extra_hints else ""

    if system_prompt_override is not None:
        system_prompt = system_prompt_override
    else:
        system_prompt = BASE_SYSTEM_PROMPT
        if deck_memory_text:
            system_prompt = system_prompt + "\n\n" + deck_memory_text.strip()

    user_parts: List[str] = []
    if turn_plan_text and str(turn_plan_text).strip():
        user_parts.append(f"[本回合战术板] {str(turn_plan_text).strip()[:TURN_PLAN_MAX_CHARS]}")
    if public_events:
        user_parts.append(
            "本步前公开事件流（按时序）：\n" + "\n".join(f"- {ev}" for ev in public_events)
        )
    user_parts.append(
        f"当前回合: T{board_obj['turn']}（{board_obj['turn_owner']}回合） | 阶段: {board_obj['phase']}"
    )
    tactical_warnings = build_tactical_warnings(board)
    if tactical_warnings:
        user_parts.append("\n".join(tactical_warnings))
    if memory is not None:
        mem_text = memory.format_for_prompt()
        if mem_text:
            user_parts.append(mem_text)
    if board_obj.get("my_used_hopt"):
        user_parts.append(
            "我方本回合已用HOPT卡（请勿重复尝试同名一回合一次已失效效果）: "
            + ", ".join(board_obj["my_used_hopt"])
        )
    user_parts.extend([
        _fmt_side("我方", board_obj["me"], include_remaining=True),
        _fmt_side("对方", board_obj["opp"], include_remaining=False),
        f"当前连锁: {' -> '.join(board_obj['current_chain']) if board_obj['current_chain'] else '无'}",
        f"当前决策类型: {dec_type}{hint_str}",
        "合法候选（只能选 action_index）：\n" + "\n".join(cand_lines),
    ])
    if card_lines:
        card_block = "相关卡片中文效果（按ID去重，新增）：\n" + "\n".join(card_lines)
        if already_note:
            card_block += "\n" + already_note
        user_parts.append(card_block)
    elif already_note:
        user_parts.append("相关卡片中文效果：\n" + already_note)
    else:
        user_parts.append("相关卡片中文效果（按ID去重）：\n（当前无可见具体卡片）")
    if deep_pass1_notes and str(deep_pass1_notes).strip():
        user_parts.append(
            "[DEEP-2PASS 验线参考（来自独立多路线规划，请逐项核验合法性与 HOPT/自肃后输出最终决策 JSON，含 action_index / reason / turn_plan）]\n"
            + str(deep_pass1_notes).strip()
        )
    return system_prompt, "\n\n".join(user_parts), visible_ids, new_ids


def build_action_prompt(
    board: Any,
    decision: Dict[str, Any],
    card_store: CardTextStore,
    max_desc_chars: int = DEFAULT_DESC_MAX_CHARS,
    memory: Optional[DuelActionMemory] = None,
    deck_memory_text: str = "",
    sent_card_ids: Optional[Set[int]] = None,
) -> Tuple[str, str, int]:
    """Construct compact Chinese system + user prompts with FoW-safe visible card texts."""
    sys_p, user_p, visible_ids, _new_ids = build_action_prompt_with_meta(
        board=board,
        decision=decision,
        card_store=card_store,
        max_desc_chars=max_desc_chars,
        memory=memory,
        deck_memory_text=deck_memory_text,
        sent_card_ids=sent_card_ids,
    )
    return sys_p, user_p, len(visible_ids)


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Fault-tolerant JSON object extractor (handles raw JSON, ```json fences, or surrounded text)."""
    if not text:
        return None
    s = text.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    fence_match = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", s, flags=re.IGNORECASE)
    if fence_match:
        try:
            obj = json.loads(fence_match.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    idx_match = re.search(r'"action_index"\s*:\s*(-?\d+)', s)
    if idx_match:
        rsn_match = re.search(r'"reason"\s*:\s*"([^"]*)"', s)
        return {
            "action_index": int(idx_match.group(1)),
            "reason": rsn_match.group(1) if rsn_match else "",
        }
    return None


def _build_chat_endpoint(base_url: str) -> str:
    b = (base_url or DEFAULT_BASE_URL).strip().rstrip("/")
    if b.endswith("/chat/completions"):
        return b
    return b + "/chat/completions"


class DeepSeekClient:
    """Pure stdlib urllib.request client for DeepSeek Chat Completions API."""

    def __init__(
        self,
        api_key: str = "",
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = 1,
        transport: Optional[Callable[[str, Dict[str, Any], Dict[str, str], float], Dict[str, Any]]] = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.base_url = (base_url or DEFAULT_BASE_URL).strip()
        self.endpoint = _build_chat_endpoint(self.base_url)
        self.model = (model or DEFAULT_MODEL).strip()
        self.timeout_s = max(1.0, float(timeout_s or DEFAULT_TIMEOUT_S))
        self.max_retries = max(0, int(max_retries))
        self._transport = transport
        self.call_count = 0

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key) or (self._transport is not None)

    def _default_transport(
        self,
        url: str,
        payload: Dict[str, Any],
        headers: Dict[str, str],
        timeout_s: float,
    ) -> Dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)

    def chat_messages_json(
        self,
        messages: Sequence[Dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.2,
        thinking_type: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        timeout_override: Optional[float] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        """Send multi-turn chat completion request (strictly stripping reasoning_content)."""
        t0 = time.perf_counter()
        if not self.is_configured:
            return None, {"ok": False, "error": "missing_api_key", "latency_ms": 0.0, "model": self.model}

        clean_msgs: List[Dict[str, str]] = []
        for m in messages:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).strip()
            if role not in ("system", "user", "assistant"):
                continue
            clean_msgs.append({"role": role, "content": str(m.get("content", ""))})

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": clean_msgs,
            "response_format": {"type": "json_object"},
            "max_tokens": int(max_tokens),
        }
        eff_thinking = (thinking_type or "").strip().lower() if thinking_type else ""
        if eff_thinking in ("enabled", "disabled"):
            payload["thinking"] = {"type": eff_thinking}
            if eff_thinking == "enabled" and reasoning_effort:
                payload["reasoning_effort"] = str(reasoning_effort).strip().lower()
        if eff_thinking != "enabled" and "reasoner" not in self.model.lower():
            payload["temperature"] = float(temperature)

        eff_timeout = max(1.0, float(timeout_override if timeout_override is not None else self.timeout_s))
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "ygo-duel-ai-deepseek-harness/2.2",
        }
        transport = self._transport or self._default_transport

        last_err = ""
        attempts = 0
        need_json_retry = False
        retry_trigger = ""
        retry_reasoning = ""
        for attempt in range(self.max_retries + 1):
            attempts += 1
            self.call_count += 1
            try:
                resp_obj = transport(self.endpoint, payload, headers, eff_timeout)
                content = ""
                reasoning_content = ""
                finish_reason = ""
                choices = resp_obj.get("choices") if isinstance(resp_obj, dict) else None
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    finish_reason = str(choices[0].get("finish_reason") or "").strip().lower()
                    msg = choices[0].get("message")
                    if isinstance(msg, dict):
                        content = str(msg.get("content") or "")
                        reasoning_content = str(msg.get("reasoning_content") or "")
                parsed = extract_json_object(content)
                if finish_reason == "length":
                    retry_trigger = "length"
                elif not content.strip():
                    retry_trigger = "empty_content"
                elif parsed is None:
                    retry_trigger = "invalid_json"
                if not retry_trigger and parsed is not None:
                    lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    return parsed, {
                        "ok": True,
                        "latency_ms": lat_ms,
                        "attempts": attempts,
                        "model": self.model,
                        "error": "",
                    }
                last_err = f"invalid_json:{content[:80]}" if parsed is None else f"truncated_finish_reason:{finish_reason}"
                retry_reasoning = reasoning_content
                need_json_retry = True
                break
            except urllib.error.HTTPError as exc:
                last_err = f"http_{exc.code}"
                # Do not retry auth/bad-request errors
                if exc.code in (400, 401, 403, 404):
                    break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = f"net_error:{type(exc).__name__}"
            except Exception as exc:
                last_err = f"error:{type(exc).__name__}"
            if attempt < self.max_retries:
                time.sleep(0.35)

        if need_json_retry:
            tail_reasoning = retry_reasoning.strip()
            if len(tail_reasoning) > JSON_RETRY_REASONING_TAIL_CHARS:
                tail_reasoning = tail_reasoning[-JSON_RETRY_REASONING_TAIL_CHARS:]
            retry_parts: List[str] = []
            if tail_reasoning:
                retry_parts.append(f"【刚才的思考结论线索（末尾截断）】\n{tail_reasoning}")
            retry_parts.append(
                "上一次响应未输出完整合法 JSON（内容为空、被截断或格式错误）。"
                "请直接输出一个完整合法的决策 JSON 对象，不要附加解释文字。"
            )
            retry_payload: Dict[str, Any] = {
                "model": self.model,
                "messages": list(clean_msgs) + [{"role": "user", "content": "\n\n".join(retry_parts)}],
                "response_format": {"type": "json_object"},
                "max_tokens": JSON_RETRY_MAX_TOKENS,
                "thinking": {"type": "disabled"},
            }
            if "reasoner" not in self.model.lower():
                retry_payload["temperature"] = 0.0
            attempts += 1
            self.call_count += 1
            retry_err = ""
            try:
                r_obj = transport(self.endpoint, retry_payload, headers, JSON_RETRY_TIMEOUT_S)
                r_content = ""
                r_choices = r_obj.get("choices") if isinstance(r_obj, dict) else None
                if isinstance(r_choices, list) and r_choices and isinstance(r_choices[0], dict):
                    r_msg = r_choices[0].get("message")
                    if isinstance(r_msg, dict):
                        r_content = str(r_msg.get("content") or "")
                r_parsed = extract_json_object(r_content)
                lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if r_parsed is not None:
                    return r_parsed, {
                        "ok": True,
                        "latency_ms": lat_ms,
                        "attempts": attempts,
                        "model": self.model,
                        "error": "",
                        "json_retry": True,
                        "json_retry_ok": True,
                        "json_retry_reason": retry_trigger,
                    }
                retry_err = f"invalid_json:{r_content[:80]}"
            except urllib.error.HTTPError as exc:
                retry_err = f"http_{exc.code}"
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                retry_err = f"net_error:{type(exc).__name__}"
            except Exception as exc:
                retry_err = f"error:{type(exc).__name__}"
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return None, {
                "ok": False,
                "latency_ms": lat_ms,
                "attempts": attempts,
                "model": self.model,
                "error": f"json_retry_failed({retry_trigger}):{retry_err}",
                "json_retry": True,
                "json_retry_ok": False,
                "json_retry_reason": retry_trigger,
            }

        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return None, {
            "ok": False,
            "latency_ms": lat_ms,
            "attempts": attempts,
            "model": self.model,
            "error": last_err,
        }

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.2,
        thinking_type: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        timeout_override: Optional[float] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        """Send single-turn chat completion request (delegates to chat_messages_json)."""
        return self.chat_messages_json(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            thinking_type=thinking_type,
            reasoning_effort=reasoning_effort,
            timeout_override=timeout_override,
        )

    def ping(self) -> Dict[str, Any]:
        """Minimal HTTP 200 + JSON connectivity probe with thinking disabled (never prints the key)."""
        parsed, telem = self.chat_json(
            system_prompt='只返回 JSON: {"ok": true}',
            user_prompt="连通性测试",
            max_tokens=32,
            temperature=0.0,
            thinking_type="disabled",
            timeout_override=15.0,
        )
        return {
            "ok": bool(parsed is not None and telem.get("ok")),
            "model": self.model,
            "endpoint": self.endpoint,
            "latency_ms": telem.get("latency_ms", 0.0),
            "error": telem.get("error", ""),
            "response_ok_field": parsed.get("ok") if isinstance(parsed, dict) else None,
        }


def _make_heuristic_fallback_advice(
    decision: Dict[str, Any],
    card_store: CardTextStore,
    reason: str,
) -> Dict[str, Any]:
    legal = decision.get("legal_actions", []) or []
    cands: List[Dict[str, Any]] = []
    if legal:
        n = len(legal)
        for i, act in enumerate(legal):
            cc = int(act.get("card_code", 0) or 0)
            cands.append(
                {
                    "action_id": int(act.get("action_id", i)),
                    "category": str(act.get("category", "unknown")),
                    "card_code": cc,
                    "card_name": card_store.get_name(cc) if cc > 0 else "",
                    "prior": round(1.0 / n, 4),
                    "q_value": 0.5,
                }
            )
    rec_id = int(legal[0].get("action_id", 0)) if legal else 0
    return {
        "ok": True,
        "model_mode": f"llm_fallback:{reason}",
        "root_value": 0.0,
        "root_win_prob": 0.5,
        "recommended_action_id": rec_id,
        "candidates": cands,
        "belief_summary": {"archetype_profile": {}, "top_handtraps": []},
        "telemetry": {"search_ms": 0.0, "tt_hits": 0, "folded_actions": 0},
        "llm_reason": f"降级执行 ({reason})",
        "llm_fallback": True,
        "llm_error": reason,
    }


def _build_llm_advice(
    decision: Dict[str, Any],
    picked_idx: int,
    reason_text: str,
    card_store: CardTextStore,
    model_mode: str,
    latency_ms: float,
    visible_card_count: int,
    model_name: str,
) -> Dict[str, Any]:
    legal = decision.get("legal_actions", []) or []
    picked_act = legal[picked_idx]
    rec_id = int(picked_act.get("action_id", picked_idx))
    cands: List[Dict[str, Any]] = []
    # Put picked candidate first for top-k readability
    order = [picked_idx] + [i for i in range(len(legal)) if i != picked_idx]
    for rank, idx in enumerate(order):
        act = legal[idx]
        cc = int(act.get("card_code", 0) or 0)
        cands.append(
            {
                "action_id": int(act.get("action_id", idx)),
                "category": str(act.get("category", "unknown")),
                "card_code": cc,
                "card_name": card_store.get_name(cc) if cc > 0 else "",
                "prior": 1.0 if rank == 0 else 0.0,
                "q_value": 0.6 if rank == 0 else 0.4,
            }
        )
    return {
        "ok": True,
        "model_mode": model_mode,
        "root_value": 0.0,
        "root_win_prob": 0.5,
        "recommended_action_id": rec_id,
        "candidates": cands,
        "belief_summary": {"archetype_profile": {}, "top_handtraps": []},
        "telemetry": {
            "search_ms": round(float(latency_ms), 2),
            "tt_hits": 0,
            "folded_actions": 0,
            "visible_card_count": int(visible_card_count),
        },
        "llm_reason": reason_text,
        "llm_model": model_name,
        "llm_fallback": False,
        "llm_error": "",
    }


DEEP_PASS1_SYSTEM_PROMPT = (
    "你是顶级的游戏王展开规划师（支持DIY扩展卡）。"
    "请依据公开局面、完整卡面效果、ocgcore 实测 outcome_diff、沙盒 combo_rollout、剩余卡组与已用 HOPT，"
    "独立对比 2~3 条完整展开路线（起手、终场、吃坑妥协线，以及对沙盒展开参考的修正）。"
    "你必须只输出一个合法的 JSON 对象，格式严格为："
    '{"routes": [{"name": "<路线名>", "starter": "<起手动作>", "endboard": "<预期终场>", "handtrap_plan": "<吃坑妥协线>", "rollout_fix": "<对combo_rollout的修正>"}], '
    '"recommended_index": <0到N-1的整数>, "summary": "<80字以内的路线取舍总结>"}。'
    "严禁输出 JSON 以外的文字。"
)


def _format_deep_pass1_notes(parsed: Dict[str, Any], max_chars: int = 1200) -> str:
    """Format structured Pass-1 multi-route plan into concise text for Pass-2 critique."""
    lines: List[str] = []
    routes = parsed.get("routes")
    if isinstance(routes, list):
        for i, rt in enumerate(routes[:3], 1):
            if not isinstance(rt, dict):
                continue
            name = _clean_text(str(rt.get("name") or f"路线{i}"), max_chars=40)
            starter = _clean_text(str(rt.get("starter") or ""), max_chars=60)
            endboard = _clean_text(str(rt.get("endboard") or ""), max_chars=80)
            ht = _clean_text(str(rt.get("handtrap_plan") or ""), max_chars=80)
            fix = _clean_text(str(rt.get("rollout_fix") or ""), max_chars=80)
            parts = [f"路线{i}({name})"]
            if starter:
                parts.append(f"起手={starter}")
            if endboard:
                parts.append(f"终场={endboard}")
            if ht:
                parts.append(f"吃坑妥协={ht}")
            if fix:
                parts.append(f"修正参考={fix}")
            lines.append(" | ".join(parts))
    rec_idx = parsed.get("recommended_index")
    if rec_idx is not None and not isinstance(rec_idx, bool):
        lines.append(f"规划倾向 action_index={rec_idx}")
    summary = _clean_text(str(parsed.get("summary") or ""), max_chars=140)
    if summary:
        lines.append(f"取舍总结: {summary}")
    text = "\n".join(lines).strip()
    if len(text) > max_chars:
        text = text[:max_chars]
    return text


def _run_deep_pass1(
    board: Any,
    decision: Dict[str, Any],
    card_store: CardTextStore,
    client: DeepSeekClient,
    max_desc_chars: int = DEFAULT_DESC_MAX_CHARS,
    memory: Optional[DuelActionMemory] = None,
    deck_memory_text: str = "",
    card_names: Optional[Dict[int, str]] = None,
    think_level: str = DEFAULT_THINK_LEVEL,
    timeout_s: float = DEEP_PASS1_TIMEOUT_DEFAULT_S,
) -> Tuple[str, float, bool]:
    """Isolated Pass-1 multi-route planning call (never mutates StatefulDuelSession)."""
    t0 = time.perf_counter()
    try:
        _, plan_user_prompt, _, _ = build_action_prompt_with_meta(
            board=board,
            decision=decision,
            card_store=card_store,
            max_desc_chars=max_desc_chars,
            memory=memory,
            deck_memory_text="",
            sent_card_ids=None,
            system_prompt_override=DEEP_PASS1_SYSTEM_PROMPT,
            card_names=card_names,
            consume_events=False,
        )
        p1_sys = DEEP_PASS1_SYSTEM_PROMPT
        if deck_memory_text and deck_memory_text.strip():
            p1_sys = p1_sys + "\n\n" + deck_memory_text.strip()
        p1_profile = THINK_PROFILES["max"] if str(think_level).strip().lower() == "max" else THINK_PROFILES["high"]
        p1_messages = [
            {"role": "system", "content": p1_sys},
            {"role": "user", "content": plan_user_prompt + "\n\n请对比列出 2~3 条完整展开路线，按规定 JSON 格式输出。"},
        ]
        eff_p1_timeout = max(1.0, float(timeout_s or DEEP_PASS1_TIMEOUT_DEFAULT_S))
        parsed, _telem = client.chat_messages_json(
            messages=p1_messages,
            max_tokens=int(p1_profile["max_tokens"]),
            temperature=0.3,
            thinking_type=str(p1_profile["thinking_type"]),
            reasoning_effort=p1_profile["reasoning_effort"],
            timeout_override=eff_p1_timeout,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if not isinstance(parsed, dict):
            return "", dt_ms, False
        notes = _format_deep_pass1_notes(parsed)
        return notes, dt_ms, bool(notes)
    except Exception:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return "", dt_ms, False


def choose_action(
    board: Any,
    decision: Dict[str, Any],
    card_store: CardTextStore,
    client: Optional[DeepSeekClient],
    fallback_advice_fn: Optional[Callable[[], Dict[str, Any]]] = None,
    max_desc_chars: int = DEFAULT_DESC_MAX_CHARS,
    memory: Optional[DuelActionMemory] = None,
    deck_memory_text: str = "",
    enable_fast_filter: bool = True,
    think_level: str = DEFAULT_THINK_LEVEL,
    session: Optional[StatefulDuelSession] = None,
    card_names: Optional[Dict[int, str]] = None,
    depth_level: str = DEFAULT_DEPTH_LEVEL,
    deep_pass1_timeout_s: float = DEEP_PASS1_TIMEOUT_DEFAULT_S,
) -> Dict[str, Any]:
    """Select an action via DeepSeek API with optional StatefulDuelSession, TurnPlan, deep 2-pass & fallback."""
    t_total_start = time.perf_counter()
    legal = decision.get("legal_actions", []) or []
    turn_val = int(getattr(board, "turn_count", 0))
    phase_val = int(getattr(board, "phase", 0))
    dec_type = str(decision.get("decision_type", "Unknown"))
    eff_depth = (depth_level or DEFAULT_DEPTH_LEVEL).strip().lower()
    if eff_depth not in DEPTH_LEVEL_CHOICES:
        eff_depth = DEFAULT_DEPTH_LEVEL
    if session is not None:
        session.sync_turn(turn_val)

    def _record_session_bypass(adv: Dict[str, Any]) -> None:
        if session is None:
            return
        rec_id = int(adv.get("recommended_action_id", 0) or 0)
        p_idx = 0
        lbl = f"id={rec_id}"
        for i, act in enumerate(legal):
            if int(act.get("action_id", -999)) == rec_id:
                p_idx = i
                lbl = _format_action_label_compact(act, card_store)
                break
        session.record_action_summary(
            turn=turn_val,
            phase=phase_val,
            decision_type=dec_type,
            picked_idx=p_idx,
            action_label=lbl,
            reason=str(adv.get("llm_reason") or ""),
            model_mode=str(adv.get("model_mode") or "bypass"),
        )

    def _fallback(err: str) -> Dict[str, Any]:
        if fallback_advice_fn is not None:
            try:
                fb = dict(fallback_advice_fn())
                fb["llm_fallback"] = True
                fb["llm_error"] = err
                fb["llm_reason"] = f"降级到备用决策 ({err})"
                _record_session_bypass(fb)
                return fb
            except Exception:
                pass
        fb = _make_heuristic_fallback_advice(decision, card_store, err)
        _record_session_bypass(fb)
        return fb

    if not legal:
        return _fallback("empty_legal_actions")

    # Fast bypass: only one legal action -> 0 API calls
    if len(legal) == 1:
        adv_single = _build_llm_advice(
            decision=decision,
            picked_idx=0,
            reason_text="唯一合法候选，直接执行",
            card_store=card_store,
            model_mode="llm_single_fast",
            latency_ms=0.0,
            visible_card_count=0,
            model_name=client.model if client else DEFAULT_MODEL,
        )
        _record_session_bypass(adv_single)
        return adv_single

    # Low-value prompt fast filter (SelectPosition & same-phase pass_chain) -> 0 API calls
    if enable_fast_filter:
        fast_adv = fast_filter_action(board, decision, card_store, memory=memory)
        if fast_adv is not None:
            _record_session_bypass(fast_adv)
            return fast_adv

    if client is None or not client.is_configured:
        return _fallback("missing_api_key")

    if memory is not None:
        memory.update_opp_revealed(board, card_store)

    deep_2pass_used = False
    deep_pass1_ok = False
    deep_pass1_ms = 0.0
    deep_pass1_notes = ""
    eff_think = (think_level or DEFAULT_THINK_LEVEL).strip().lower()
    if eff_depth == "deep" and eff_think != "off" and should_trigger_deep_two_pass(board, decision, session=session):
        deep_2pass_used = True
        deep_pass1_notes, deep_pass1_ms, deep_pass1_ok = _run_deep_pass1(
            board=board,
            decision=decision,
            card_store=card_store,
            client=client,
            max_desc_chars=max_desc_chars,
            memory=memory,
            deck_memory_text=deck_memory_text,
            card_names=card_names,
            think_level=think_level,
            timeout_s=deep_pass1_timeout_s,
        )

    turn_plan_text = session.get_turn_plan_text(turn_val) if session is not None else ""
    sys_override = session.build_system_prompt(deck_memory_text) if session is not None else None
    sent_filter = session.sent_card_ids if session is not None else None
    sys_prompt, user_prompt, visible_ids, new_ids = build_action_prompt_with_meta(
        board=board,
        decision=decision,
        card_store=card_store,
        max_desc_chars=max_desc_chars,
        memory=memory,
        deck_memory_text=deck_memory_text,
        sent_card_ids=sent_filter,
        system_prompt_override=sys_override,
        card_names=card_names,
        turn_plan_text=turn_plan_text,
        deep_pass1_notes=deep_pass1_notes,
    )
    profile = resolve_think_profile(think_level, decision, board=board)
    eff_timeout = max(float(client.timeout_s), float(profile["timeout_s"])) if profile["thinking_type"] == "enabled" else float(profile["timeout_s"])
    if session is not None:
        messages = session.get_messages(extra_user=user_prompt)
        parsed, telem = client.chat_messages_json(
            messages=messages,
            max_tokens=int(profile["max_tokens"]),
            temperature=0.2,
            thinking_type=str(profile["thinking_type"]),
            reasoning_effort=profile["reasoning_effort"],
            timeout_override=eff_timeout,
        )
    else:
        parsed, telem = client.chat_json(
            sys_prompt,
            user_prompt,
            max_tokens=int(profile["max_tokens"]),
            temperature=0.2,
            thinking_type=str(profile["thinking_type"]),
            reasoning_effort=profile["reasoning_effort"],
            timeout_override=eff_timeout,
        )
    if parsed is None:
        return _fallback(str(telem.get("error") or "api_failed"))

    raw_idx = parsed.get("action_index")
    try:
        if isinstance(raw_idx, bool):
            raise ValueError("bool index")
        picked_idx = int(raw_idx)
    except Exception:
        return _fallback(f"bad_action_index:{raw_idx!r}")

    if not (0 <= picked_idx < len(legal)):
        return _fallback(f"index_out_of_range:{picked_idx}/{len(legal)}")

    # Optional same-phase pass_chain_card suppression marker
    pass_code = parsed.get("pass_chain_card")
    if memory is not None and pass_code is not None and not isinstance(pass_code, bool):
        try:
            pc = int(pass_code) & 0x7FFFFFFF
            if pc > 0:
                memory.add_pass_chain(
                    turn=turn_val,
                    phase=phase_val,
                    card_code=pc,
                )
        except Exception:
            pass

    reason_text = _clean_text(str(parsed.get("reason") or ""), max_chars=80)
    raw_turn_plan = parsed.get("turn_plan")
    saved_turn_plan = ""
    if isinstance(raw_turn_plan, str) and raw_turn_plan.strip():
        saved_turn_plan = re.sub(r"\s+", " ", raw_turn_plan.strip())[:TURN_PLAN_MAX_CHARS]
    if session is not None:
        assistant_obj: Dict[str, Any] = {
            "action_index": picked_idx,
            "reason": reason_text or "DeepSeek 决策",
        }
        if pass_code is not None and not isinstance(pass_code, bool):
            try:
                pc_val = int(pass_code) & 0x7FFFFFFF
                if pc_val > 0:
                    assistant_obj["pass_chain_card"] = pc_val
            except Exception:
                pass
        if saved_turn_plan:
            assistant_obj["turn_plan"] = saved_turn_plan
            session.update_turn_plan(turn_val, phase_val, saved_turn_plan)
        me_p = int(getattr(board, "perspective_player", 0)) & 1
        if (int(getattr(board, "turn_player", 0)) & 1) == me_p and phase_val in MAIN_PHASES:
            session.mark_main_decision(turn_val)
        session.commit_turn(
            user_content=user_prompt,
            assistant_content=json.dumps(assistant_obj, ensure_ascii=False),
            sent_ids=new_ids,
        )

    # Track last acted card code in same (turn, phase) for SelectPlace column-keyword checks
    if memory is not None and dec_type != "SelectPlace":
        picked_act_obj = legal[picked_idx]
        picked_cc = int(picked_act_obj.get("card_code", 0) or 0) & 0x7FFFFFFF
        picked_cat = str(picked_act_obj.get("category", "")).strip().lower()
        if picked_cc > 0:
            memory.note_action_card(turn_val, phase_val, picked_cc)
        elif picked_cat in ("to_bp", "to_m2", "to_ep"):
            memory.note_action_card(turn_val, phase_val, 0)

    deep_total_ms = (time.perf_counter() - t_total_start) * 1000.0
    adv = _build_llm_advice(
        decision=decision,
        picked_idx=picked_idx,
        reason_text=reason_text or "DeepSeek 决策",
        card_store=card_store,
        model_mode=f"{client.model}[{profile['tag']}]",
        latency_ms=float(telem.get("latency_ms", 0.0)),
        visible_card_count=len(visible_ids),
        model_name=client.model,
    )
    adv["think_level"] = str(think_level)
    adv["think_effective"] = str(profile["tag"])
    adv["depth_level"] = str(eff_depth)
    adv["stateful_session"] = bool(session is not None)
    if telem.get("json_retry_ok"):
        adv["json_retry_ok"] = True
        adv["json_retry_reason"] = str(telem.get("json_retry_reason") or "")
    if saved_turn_plan:
        adv["turn_plan"] = saved_turn_plan
    if deep_2pass_used:
        adv["deep_2pass"] = True
        adv["deep_pass1_ok"] = bool(deep_pass1_ok)
        adv["deep_pass1_ms"] = round(float(deep_pass1_ms), 2)
        adv["deep_total_ms"] = round(float(deep_total_ms), 2)
        p1_stat = "ok" if deep_pass1_ok else "fallback"
        print(
            f"[DEEP-2PASS] T{turn_val} {PHASE_LABELS.get(phase_val, hex(phase_val))} pass1={p1_stat} ({deep_pass1_ms:.0f}ms) total={deep_total_ms:.0f}ms",
            flush=True,
        )
    if session is not None:
        adv["new_cards_sent"] = len(new_ids)
    return adv


def _normalize_duel_result(meta: Dict[str, Any]) -> str:
    raw_res = str(meta.get("result") or "").strip().lower()
    if raw_res in ("win", "loss", "draw"):
        return raw_res
    winner = meta.get("winner")
    persp = meta.get("perspective_player")
    if winner is None or persp is None:
        return "draw"
    try:
        w = int(winner)
        p = int(persp) & 1
    except (TypeError, ValueError):
        return "draw"
    if w in (0, 1):
        return "win" if w == p else "loss"
    return "draw"


def reflect_after_duel(
    session: Optional[StatefulDuelSession],
    client: Optional[DeepSeekClient],
    duel_meta: Optional[Dict[str, Any]] = None,
    out_path: str = DEFAULT_REFLECTIONS_PATH,
) -> Optional[Dict[str, Any]]:
    """Structured post-duel reflection appended to JSONL only (never mutates deck memory)."""
    try:
        if session is None or client is None or not client.is_configured:
            return None
        meta = dict(duel_meta) if isinstance(duel_meta, dict) else {}
        turns = int(meta.get("turns", meta.get("turn_count", 0)) or 0)
        if turns < 2:
            return None
        if not session.system_prompt or not session.history:
            return None
        deck_key = str(meta.get("deck_key") or meta.get("deck_memo_id") or meta.get("deck") or "default").strip() or "default"
        deck_name = str(meta.get("deck_name") or meta.get("deck") or deck_key).strip() or deck_key
        result_str = _normalize_duel_result(meta)
        think_mode = str(meta.get("think_mode") or meta.get("think_level") or DEFAULT_THINK_LEVEL).strip()
        depth_mode = str(meta.get("depth_mode") or meta.get("llm_depth") or DEFAULT_DEPTH_LEVEL).strip()
        meta_summary = json.dumps(meta, ensure_ascii=False)
        reflect_prompt = (
            f"本局决斗已结束，元信息：{meta_summary}\n"
            "请基于本局完整对话，进行结构化复盘并只输出一个合法 JSON 对象，格式严格为："
            '{"summary": "<60字以内的本局复盘总结>", '
            '"verified_combos": ["<实测有效的展开/配合>", ...], '
            '"rules_gotchas": ["<遇到的自肃/HOPT/规则陷阱或关键失误>", ...], '
            '"matchup_tips": ["<对局思路/交坑与防陨要点>", ...]}。'
            "每项数组最多 4 条，每条不超过 60 字。"
        )
        profile = THINK_PROFILES["low"]
        messages = session.get_messages(extra_user=reflect_prompt)
        parsed, telem = client.chat_messages_json(
            messages=messages,
            max_tokens=768,
            temperature=0.2,
            thinking_type=str(profile["thinking_type"]),
            reasoning_effort=profile["reasoning_effort"],
            timeout_override=20.0,
        )
        if not isinstance(parsed, dict):
            return None

        def _norm_list(val: Any) -> List[str]:
            if not isinstance(val, list):
                return []
            return [_clean_text(str(x), max_chars=80) for x in val[:5] if str(x).strip()]

        verified_combos = _norm_list(parsed.get("verified_combos") or parsed.get("good_combos"))
        rules_gotchas = _norm_list(parsed.get("rules_gotchas") or parsed.get("lock_traps"))
        matchup_tips = _norm_list(parsed.get("matchup_tips") or parsed.get("mistakes"))
        summary = _clean_text(str(parsed.get("summary") or ""), max_chars=120)

        record: Dict[str, Any] = {
            "ts": round(time.time(), 3),
            "model": client.model,
            "latency_ms": float(telem.get("latency_ms", 0.0) or 0.0),
            "deck_key": deck_key,
            "deck_name": deck_name,
            "result": result_str,
            "turn_count": turns,
            "think_mode": think_mode,
            "depth_mode": depth_mode,
            "summary": summary,
            "verified_combos": verified_combos,
            "rules_gotchas": rules_gotchas,
            "matchup_tips": matchup_tips,
            # Legacy compatibility fields
            "duel_meta": meta,
            "mistakes": matchup_tips,
            "lock_traps": rules_gotchas,
            "good_combos": verified_combos,
        }
        p = Path(out_path)
        if not p.is_absolute():
            p = REPO_ROOT / p
        p.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with p.open("a", encoding="utf-8", newline="\n") as fp:
            fp.write(line)
        return record
    except Exception:
        return None


def _parse_ydk_sections(deck_path: Path) -> Tuple[List[int], List[int], List[int]]:
    main: List[int] = []
    extra: List[int] = []
    side: List[int] = []
    section = "none"
    for line in deck_path.read_text(encoding="utf-8", errors="ignore").splitlines():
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


class DeckPoolManager:
    """Scans, validates, and selects .ydk decks (random / llm / keyword match)."""

    def __init__(
        self,
        card_store: CardTextStore,
        pool_dirs: Optional[Sequence[str]] = None,
        repo_root: Optional[Path] = None,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.card_store = card_store
        self.repo_root = Path(repo_root) if repo_root else REPO_ROOT
        self.rng = rng or random.Random()
        self.last_deck_path: str = ""
        self.pool_dirs: List[Path] = self._resolve_pool_dirs(pool_dirs)
        self.decks: List[Dict[str, Any]] = []
        self.rejected: List[Dict[str, str]] = []
        self.rescan()

    def _resolve_pool_dirs(self, pool_dirs: Optional[Sequence[str]]) -> List[Path]:
        raw: List[str] = []
        if pool_dirs:
            for item in pool_dirs:
                for part in str(item).split(";"):
                    p = part.strip()
                    if p:
                        raw.append(p)
        else:
            raw = [DEFAULT_MDPRO3_DECK_DIR, str(self.repo_root / DEFAULT_ASSETS_DECK_DIR)]

        out: List[Path] = []
        seen: Set[str] = set()
        for r in raw:
            p = Path(r)
            if not p.is_absolute():
                p = self.repo_root / p
            if not p.is_dir():
                continue
            key = os.path.normcase(str(p.resolve()))
            if key not in seen:
                seen.add(key)
                out.append(p)
        return out

    def _validate_deck(self, path: Path) -> Tuple[Optional[Dict[str, Any]], str]:
        try:
            main, extra, side = _parse_ydk_sections(path)
        except Exception as exc:
            return None, f"read_error:{type(exc).__name__}"
        if not (40 <= len(main) <= 60):
            return None, f"invalid_main_count:{len(main)}"
        if len(extra) > 15:
            return None, f"invalid_extra_count:{len(extra)}"
        if len(self.card_store) > 0:
            missing = [c for c in (main + extra + side) if not self.card_store.has_card(c)]
            if missing:
                return None, f"unknown_card:{missing[0]}"
        # Build core card summary (top 5 most frequent in main deck)
        counts = collections.Counter(main)
        core_names: List[str] = []
        for cid, _ in counts.most_common(5):
            nm = self.card_store.get_name(cid)
            if nm and nm not in core_names:
                core_names.append(nm)
        return {
            "path": str(path),
            "name": path.stem,
            "filename": path.name,
            "main_count": len(main),
            "extra_count": len(extra),
            "side_count": len(side),
            "core_summary": "、".join(core_names[:5]),
            "is_diy": any((c & 0x7FFFFFFF) >= 98000100 and (c & 0x7FFFFFFF) <= 98000999 for c in (main + extra)),
        }, ""

    def rescan(self) -> int:
        found: List[Dict[str, Any]] = []
        rejected: List[Dict[str, str]] = []
        seen_paths: Set[str] = set()
        for d in self.pool_dirs:
            for p in sorted(d.glob("*.ydk")):
                if not p.is_file():
                    continue
                norm = os.path.normcase(str(p.resolve()))
                if norm in seen_paths:
                    continue
                seen_paths.add(norm)
                entry, err = self._validate_deck(p)
                if entry is not None:
                    found.append(entry)
                else:
                    rejected.append({"path": str(p), "name": p.stem, "reason": err})
        self.decks = found
        self.rejected = rejected
        return len(self.decks)

    def list_summary(self, limit: int = 15) -> str:
        total = len(self.decks)
        if total == 0:
            return "当前卡组池为空（没有通过校验的 .ydk）"
        shown = self.decks[: max(1, int(limit))]
        names = [f"{d['name']}{'(DIY)' if d['is_diy'] else ''}" for d in shown]
        suffix = f" 等共{total}套" if total > len(shown) else f"（共{total}套）"
        return f"可用卡组{suffix}: " + " / ".join(names)

    def pick(
        self,
        spec: str,
        client: Optional[DeepSeekClient] = None,
        avoid_last: bool = True,
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        """Return (deck_entry_or_none, reason_text)."""
        raw = (spec or "").strip()
        if not raw or raw.lower() == "random":
            return self._pick_random(avoid_last=avoid_last)
        if raw.lower() == "llm":
            return self._pick_llm(client=client, avoid_last=avoid_last)

        # Direct file path check
        p = Path(raw)
        if not p.is_absolute():
            p_rel = self.repo_root / raw
            if p_rel.is_file():
                p = p_rel
        if p.is_file():
            entry, err = self._validate_deck(p)
            if entry is not None:
                self.last_deck_path = entry["path"]
                return entry, f"指定卡组文件: {entry['name']}"
            # Return minimal entry if file exists on disk so explicit user paths still work
            m, e, s = _parse_ydk_sections(p)
            if m:
                ent = {
                    "path": str(p),
                    "name": p.stem,
                    "filename": p.name,
                    "main_count": len(m),
                    "extra_count": len(e),
                    "side_count": len(s),
                    "core_summary": "",
                    "is_diy": False,
                }
                self.last_deck_path = ent["path"]
                return ent, f"指定卡组文件(校验告警:{err}): {ent['name']}"
            return None, f"卡组文件无效: {err}"

        # Keyword / fuzzy match
        q = raw.lower()
        exact = [d for d in self.decks if d["name"].lower() == q or d["filename"].lower() == q]
        if exact:
            ent = exact[0]
            self.last_deck_path = ent["path"]
            return ent, f"精确匹配: {ent['name']}"
        substr = [
            d
            for d in self.decks
            if q in d["name"].lower() or q in d["filename"].lower() or q in d["core_summary"].lower()
        ]
        if substr:
            ent = substr[0]
            self.last_deck_path = ent["path"]
            return ent, f"关键词匹配({raw}): {ent['name']}"
        return None, f"未找到匹配“{raw}”的合法卡组（共{len(self.decks)}套可选）"

    def _pick_random(self, avoid_last: bool = True) -> Tuple[Optional[Dict[str, Any]], str]:
        if not self.decks:
            return None, "卡组池为空"
        candidates = self.decks
        if avoid_last and len(self.decks) > 1 and self.last_deck_path:
            non_last = [d for d in self.decks if os.path.normcase(d["path"]) != os.path.normcase(self.last_deck_path)]
            if non_last:
                candidates = non_last
        picked = self.rng.choice(candidates)
        self.last_deck_path = picked["path"]
        return picked, f"随机抽取（池内{len(self.decks)}套）"

    def _pick_llm(
        self,
        client: Optional[DeepSeekClient],
        avoid_last: bool = True,
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        if not self.decks:
            return None, "卡组池为空"
        if client is None or not client.is_configured:
            ent, _ = self._pick_random(avoid_last=avoid_last)
            return ent, "未配置API Key，降级随机抽取"
        lines = []
        for i, d in enumerate(self.decks):
            diy_tag = "[DIY]" if d["is_diy"] else ""
            lines.append(f"[{i}] {d['name']}{diy_tag}（主{d['main_count']}/额外{d['extra_count']}）核心: {d['core_summary']}")
        sys_prompt = (
            "你要从以下游戏王卡组池中挑选一套本局出战的卡组。"
            "请尽量多样化选择（包括尝试DIY卡组）。"
            '严格只输出 JSON: {"deck_index": <0到N-1的整数>, "reason": "<25字以内的中文理由>"}。'
        )
        last_hint = f"\n上一局刚用过: {Path(self.last_deck_path).stem}，本局尽量换一套。" if (avoid_last and self.last_deck_path) else ""
        user_prompt = "可选卡组池：\n" + "\n".join(lines) + last_hint
        parsed, telem = client.chat_json(sys_prompt, user_prompt, max_tokens=160, temperature=0.8)
        if parsed is not None:
            raw_idx = parsed.get("deck_index")
            try:
                if not isinstance(raw_idx, bool):
                    idx = int(raw_idx)
                    if 0 <= idx < len(self.decks):
                        picked = self.decks[idx]
                        self.last_deck_path = picked["path"]
                        rsn = _clean_text(str(parsed.get("reason") or ""), max_chars=50)
                        return picked, rsn or "DeepSeek 自主选择"
            except Exception:
                pass
        ent, _ = self._pick_random(avoid_last=avoid_last)
        return ent, f"AI选卡降级随机({telem.get('error', 'parse_error')})"


def run_self_test() -> int:
    """Offline self-test verifying CardTextStore, FoW safety, Mock API, fallback, and DeckPoolManager."""
    store = CardTextStore(repo_root=REPO_ROOT)
    assert len(store) > 10000, f"Expected merged_cards.cdb with >10k cards, got {len(store)}"

    # 1. Verify Lingzhenglong (98000107) and Cubic DIY (98000201) Chinese name, 1200-char non-truncation & str1..str16 hints
    assert DEFAULT_DESC_MAX_CHARS == 1200, DEFAULT_DESC_MAX_CHARS
    c_lzl = store.get(98000107)
    c_cub = store.get(98000201)
    assert c_lzl is not None and "灵征龙" in c_lzl["name"] and len(c_lzl["desc"]) > 320, c_lzl
    assert c_cub is not None and "方界" in c_cub["name"] and len(c_cub["desc"]) > 50, c_cub
    brief_lzl_320 = store.format_card_brief(98000107, max_desc_chars=320)
    assert "98000107" in brief_lzl_320 and brief_lzl_320.endswith("..."), brief_lzl_320
    brief_lzl_full = store.format_card_brief(98000107)
    assert not brief_lzl_full.endswith("...") and len(brief_lzl_full) > len(brief_lzl_320), brief_lzl_full
    expected_desc_tail = _clean_text(c_lzl["desc"], max_chars=1200)[-20:]
    assert expected_desc_tail in brief_lzl_full, (expected_desc_tail, brief_lzl_full[-40:])

    # Verify get_effect_hint resolves str1..str16 via card_code * 16 + k
    hint0 = store.get_effect_hint(98000107, 98000107 * 16 + 0)
    hint1 = store.get_effect_hint(98000107, 98000107 * 16 + 1)
    assert hint0 and hint1 and hint0 != hint1, (hint0, hint1)
    assert store.get_effect_hint(98000107, 0) == ""

    # Mock board with FoW hidden opponent card (must NOT leak code/name into prompt)
    class _DummyBoard:
        perspective_player = 0
        turn_player = 0
        turn_count = 1
        phase = 0x04
        lp = [8000, 8000]
        deck_counts = [35, 35]
        extra_counts = [15, 15]
        current_chain: List[Dict[str, Any]] = []
        zones = {
            (0, LOC_HAND, 0): {"code": 98000107, "controller": 0, "location": LOC_HAND, "sequence": 0, "position": POS_FACEUP_ATTACK, "is_masked": False},
            (1, LOC_HAND, 0): {"code": 98000201, "controller": 1, "location": LOC_HAND, "sequence": 0, "position": POS_FACEDOWN_DEFENSE, "is_masked": True},
            (1, LOC_SZONE, 0): {"code": 98000207, "controller": 1, "location": LOC_SZONE, "sequence": 0, "position": POS_FACEDOWN_DEFENSE, "is_masked": False},
        }

    board = _DummyBoard()

    # 2. Single-candidate fast bypass (0 network calls)
    called = {"n": 0}

    def _mock_ok(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: float) -> Dict[str, Any]:
        called["n"] += 1
        return {"choices": [{"message": {"content": '{"action_index": 1, "reason": "优先发动灵征龙效果"}'}}]}

    cli_ok = DeepSeekClient(api_key="sk-test-fake", model="deepseek-chat", max_retries=0, transport=_mock_ok)
    dec_single = {"decision_type": "IdleCmd", "legal_actions": [{"action_id": 0, "category": "to_ep", "card_code": 0}]}
    res_single = choose_action(board, dec_single, store, cli_ok)
    assert res_single["model_mode"] == "llm_single_fast" and called["n"] == 0, (res_single, called)

    # 3. FoW safety check + normal API parse
    dec_multi = {
        "decision_type": "IdleCmd",
        "legal_actions": [
            {"action_id": 10, "category": "summon", "card_code": 98000107, "location": LOC_HAND, "sequence": 0},
            {"action_id": 11, "category": "activate", "card_code": 98000107, "location": LOC_HAND, "sequence": 0},
            {"action_id": 12, "category": "to_ep", "card_code": 0, "location": 0, "sequence": 0},
        ],
    }
    _sp, up, vis_cnt = build_action_prompt(board, dec_multi, store)
    assert "光灵征龙-辉耀" in up and vis_cnt == 1
    assert "98000201" not in up and "方界引导者" not in up, "FoW leak detected for opp hidden hand!"
    assert "98000207" not in up and "方界裁断" not in up, "FoW leak detected for opp set trap!"

    res_ok = choose_action(board, dec_multi, store, cli_ok)
    assert res_ok["recommended_action_id"] == 11 and res_ok["llm_fallback"] is False and called["n"] == 1, res_ok

    # 4. Markdown-fenced JSON tolerance
    def _mock_fenced(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: float) -> Dict[str, Any]:
        return {"choices": [{"message": {"content": '好的，决策如下：\n```json\n{"action_index": 0, "reason": "通招展开"}\n```'}}]}

    res_fenced = choose_action(board, dec_multi, store, DeepSeekClient(api_key="sk-x", max_retries=0, transport=_mock_fenced))
    assert res_fenced["recommended_action_id"] == 10 and res_fenced["llm_fallback"] is False, res_fenced

    # 5. Timeout / invalid index auto-fallback
    def _mock_timeout(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: float) -> Dict[str, Any]:
        raise TimeoutError("simulated timeout")

    res_to = choose_action(
        board,
        dec_multi,
        store,
        DeepSeekClient(api_key="sk-x", max_retries=0, transport=_mock_timeout),
        fallback_advice_fn=lambda: {
            "ok": True,
            "model_mode": "nn_fallback",
            "recommended_action_id": 12,
            "candidates": [],
            "telemetry": {"search_ms": 1.0},
        },
    )
    assert res_to["llm_fallback"] is True and res_to["recommended_action_id"] == 12, res_to

    def _mock_oob(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: float) -> Dict[str, Any]:
        return {"choices": [{"message": {"content": '{"action_index": 99, "reason": "bad"}'}}]}

    res_oob = choose_action(board, dec_multi, store, DeepSeekClient(api_key="sk-x", max_retries=0, transport=_mock_oob))
    assert res_oob["llm_fallback"] is True and res_oob["recommended_action_id"] == 10, res_oob

    # 6. DeckPoolManager scan, invalid deck filter, random non-repeat, keyword & LLM pick
    with tempfile.TemporaryDirectory(prefix="dsh_deck_test_") as td:
        bad_ydk = Path(td) / "broken_deck.ydk"
        bad_ydk.write_text("#main\n12345\n12345\n", encoding="utf-8")
        dpm = DeckPoolManager(store, pool_dirs=[DEFAULT_MDPRO3_DECK_DIR, str(REPO_ROOT / DEFAULT_ASSETS_DECK_DIR), td], repo_root=REPO_ROOT)
        assert len(dpm.decks) >= 2, f"Expected >=2 valid decks, got {len(dpm.decks)}"
        assert any(r["name"] == "broken_deck" for r in dpm.rejected), dpm.rejected
        d1, _ = dpm.pick("random", avoid_last=True)
        d2, _ = dpm.pick("random", avoid_last=True)
        assert d1 is not None and d2 is not None and d1["path"] != d2["path"], (d1, d2)
        d_lzl, _ = dpm.pick("灵征龙")
        assert d_lzl is not None and "灵征龙" in d_lzl["name"], d_lzl
        d_cub, _ = dpm.pick("方界")
        assert d_cub is not None and "方界" in d_cub["name"], d_cub

        def _mock_deck_pick(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: float) -> Dict[str, Any]:
            return {"choices": [{"message": {"content": '{"deck_index": 0, "reason": "尝试首套卡组"}'}}]}

        d_llm, r_llm = dpm.pick("llm", client=DeepSeekClient(api_key="sk-x", max_retries=0, transport=_mock_deck_pick))
        assert d_llm is not None and d_llm["path"] == dpm.decks[0]["path"], (d_llm, r_llm)

    # 7. v2 Short-term action memory (FoW-safe + reset)
    mem = DuelActionMemory()
    mem.update_opp_revealed(board, store)
    assert "方界引导者 普拉纳" not in mem.opp_revealed_cards and "方界裁断" not in mem.opp_revealed_cards
    mem.record_action(1, 0x04, "发动效果:光灵征龙-辉耀", "检索暗灵征龙")
    mem.record_action(1, 0x04, "特殊召唤:暗灵征龙-晦冥", "展开做终端")
    _sp_m, up_m, _ = build_action_prompt(board, dec_multi, store, memory=mem)
    assert "发动效果:光灵征龙-辉耀" in up_m and "特殊召唤:暗灵征龙-晦冥" in up_m, up_m
    mem.reset()
    assert not mem.recent_actions and not mem.opp_revealed_cards and not mem.pass_chain_marks

    # 8. v2 Deck memory store matching (lingzhenglong / cubic / yubel / default)
    dms = DeckMemoryStore(repo_root=REPO_ROOT)
    mid_lzl, txt_lzl = dms.match_deck("灵征龙", main_codes=[98000107], card_store=store)
    mid_cub, txt_cub = dms.match_deck("DIY方界", main_codes=[15610297], card_store=store)
    mid_yub, txt_yub = dms.match_deck("尤贝尔(Yubel)", main_codes=[78371393], card_store=store)
    mid_def, txt_def = dms.match_deck("未知卡组XYZ", main_codes=[89631139, 89631139, 14558127, 14558127, 14558127], card_store=store)
    assert mid_lzl == "lingzhenglong_v2" and "圣灵征龙-苍穹律" in txt_lzl
    assert mid_cub == "cubic_v1" and "毗贾姆" in txt_cub
    assert mid_yub == "yubel" and "于贝尔" in txt_yub
    assert mid_def == "default_modern" and "青眼白龙" in txt_def and "灰流丽" not in txt_def, (mid_def, txt_def)
    sp_memo, _, _ = build_action_prompt(board, dec_multi, store, deck_memory_text=txt_lzl)
    assert sp_memo.endswith(txt_lzl.strip()), "Deck memo must be appended to System Prompt tail!"

    # 9. v2 Fast filter: SelectPosition (ATK>=DEF -> ATK; ATK==0 & DEF>=1500 -> DEF) with 0 API calls
    ff_calls = {"n": 0}

    def _mock_ff(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: float) -> Dict[str, Any]:
        ff_calls["n"] += 1
        return {"choices": [{"message": {"content": '{"action_index": 1, "reason": "跳过低价值连锁", "pass_chain_card": 14558127}'}}]}

    cli_ff = DeepSeekClient(api_key="sk-ff", max_retries=0, transport=_mock_ff)
    dec_pos_atk = {
        "decision_type": "SelectPosition",
        "legal_actions": [
            {"action_id": 0, "category": "position", "card_code": 98000107, "raw_responsei": POS_FACEUP_ATTACK},
            {"action_id": 1, "category": "position", "card_code": 98000107, "raw_responsei": POS_FACEUP_DEFENSE},
        ],
    }
    adv_pos_atk = choose_action(board, dec_pos_atk, store, cli_ff, memory=mem, enable_fast_filter=True)
    assert adv_pos_atk["model_mode"] == "llm_fast_pos" and adv_pos_atk["recommended_action_id"] == 0 and ff_calls["n"] == 0, adv_pos_atk

    # Synthetic 0/2000 monster check using card_store temporary injection
    store._cards[99999991] = {"id": 99999991, "name": "测试盾怪", "desc": "test", "type": TYPE_MONSTER | TYPE_EFFECT, "atk": 0, "def": 2000, "level": 4, "race": 1, "attribute": 1}
    dec_pos_def = {
        "decision_type": "SelectPosition",
        "legal_actions": [
            {"action_id": 0, "category": "position", "card_code": 99999991, "raw_responsei": POS_FACEUP_ATTACK},
            {"action_id": 1, "category": "position", "card_code": 99999991, "raw_responsei": POS_FACEUP_DEFENSE},
        ],
    }
    adv_pos_def = choose_action(board, dec_pos_def, store, cli_ff, memory=mem, enable_fast_filter=True)
    store._cards.pop(99999991, None)
    assert adv_pos_def["model_mode"] == "llm_fast_pos" and adv_pos_def["recommended_action_id"] == 1 and ff_calls["n"] == 0, adv_pos_def

    # 10. v2 Fast filter: pass_chain_card suppression + phase change / new card circuit-breaker
    dec_chain_ash = {
        "decision_type": "SelectChain",
        "cancelable": True,
        "legal_actions": [
            {"action_id": 0, "category": "chain", "card_code": 14558127, "location": LOC_HAND, "sequence": 0},
            {"action_id": 1, "category": "cancel", "card_code": 0, "location": 0, "sequence": 0},
        ],
    }
    # First call -> invokes API (ff_calls=1) and records pass_chain_card(T1, M1, 14558127)
    r_c1 = choose_action(board, dec_chain_ash, store, cli_ff, memory=mem, enable_fast_filter=True)
    assert ff_calls["n"] == 1 and r_c1["recommended_action_id"] == 1
    # Second call same (T1, M1), only ash -> 0 API calls fast pass!
    r_c2 = choose_action(board, dec_chain_ash, store, cli_ff, memory=mem, enable_fast_filter=True)
    assert ff_calls["n"] == 1 and r_c2["model_mode"] == "llm_fast_pass" and r_c2["recommended_action_id"] == 1, r_c2
    # New candidate card appears -> circuit-breaker triggers API (ff_calls=2)!
    dec_chain_new = {
        "decision_type": "SelectChain",
        "cancelable": True,
        "legal_actions": [
            {"action_id": 0, "category": "chain", "card_code": 14558127, "location": LOC_HAND, "sequence": 0},
            {"action_id": 1, "category": "chain", "card_code": 23434538, "location": LOC_HAND, "sequence": 1},
            {"action_id": 2, "category": "cancel", "card_code": 0, "location": 0, "sequence": 0},
        ],
    }
    choose_action(board, dec_chain_new, store, cli_ff, memory=mem, enable_fast_filter=True)
    assert ff_calls["n"] == 2
    # Phase changes (M1 -> BP) -> circuit-breaker triggers API (ff_calls=3)!
    board.phase = 0x08
    choose_action(board, dec_chain_ash, store, cli_ff, memory=mem, enable_fast_filter=True)
    assert ff_calls["n"] == 3
    board.phase = 0x04

    log_line = format_decision_log(1, 0x04, r_c2, dec_chain_ash, store)
    assert log_line.startswith("[DSH T1 ") and "llm_fast_pass" in log_line, log_line

    # 11. DeepSeek-V4.1-Flash (deepseek-flash) default model + 5-level thinking payload + smart routing
    assert DEFAULT_MODEL == "deepseek-flash", DEFAULT_MODEL
    captured_payloads: List[Dict[str, Any]] = []

    def _mock_capture(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: float) -> Dict[str, Any]:
        captured_payloads.append(dict(payload))
        return {"choices": [{"message": {"content": '{"action_index": 0, "reason": "flash ok"}'}}]}

    cli_cap = DeepSeekClient(api_key="sk-cap", max_retries=0, transport=_mock_capture)
    assert cli_cap.model == "deepseek-flash"
    for lvl, exp_type, exp_eff, exp_tok in [
        ("off", "disabled", None, 512),
        ("low", "enabled", "low", 2048),
        ("high", "enabled", "high", 4096),
        ("max", "enabled", "max", 8192),
    ]:
        captured_payloads.clear()
        adv_t = choose_action(board, dec_multi, store, cli_cap, enable_fast_filter=False, think_level=lvl)
        assert len(captured_payloads) == 1
        pl = captured_payloads[0]
        assert pl["model"] == "deepseek-flash"
        assert pl["thinking"] == {"type": exp_type}, pl
        assert pl["max_tokens"] == exp_tok, pl
        if exp_type == "enabled":
            assert pl.get("reasoning_effort") == exp_eff, pl
            assert "temperature" not in pl, f"thinking enabled must omit temperature: {pl}"
        else:
            assert "reasoning_effort" not in pl
            assert "temperature" in pl
        assert adv_t["model_mode"] == f"deepseek-flash[{lvl}]", adv_t

    # Smart routing: SelectIdleCmd (>=3) -> high; simple 2-option SelectYesNo -> low
    dec_idle3 = {
        "decision_type": "SelectIdleCmd",
        "legal_actions": [
            {"action_id": 0, "category": "summon", "card_code": 98000107},
            {"action_id": 1, "category": "activate", "card_code": 98000107},
            {"action_id": 2, "category": "to_ep", "card_code": 0},
        ],
    }
    dec_yn2 = {
        "decision_type": "SelectYesNo",
        "legal_actions": [
            {"action_id": 0, "category": "yes", "card_code": 0},
            {"action_id": 1, "category": "no", "card_code": 0},
        ],
    }
    captured_payloads.clear()
    adv_sh = choose_action(board, dec_idle3, store, cli_cap, enable_fast_filter=False, think_level="smart")
    assert adv_sh["model_mode"] == "deepseek-flash[high]" and captured_payloads[-1]["reasoning_effort"] == "high"
    adv_sl = choose_action(board, dec_yn2, store, cli_cap, enable_fast_filter=False, think_level="smart")
    assert adv_sl["model_mode"] == "deepseek-flash[low]" and captured_payloads[-1]["reasoning_effort"] == "low"

    # Also verify ping() disables thinking
    captured_payloads.clear()
    ping_res = cli_cap.ping()
    assert ping_res["ok"] is True and captured_payloads[-1]["thinking"] == {"type": "disabled"} and captured_payloads[-1]["max_tokens"] == 32

    # 12. M20 Phase 0: effect hint in action line, remaining deck list & used_hopt (FoW-safe)
    class _M20Board:
        perspective_player = 0
        turn_player = 0
        turn_count = 2
        phase = 0x04
        lp = [8000, 7200]
        deck_counts = [3, 34]
        extra_counts = [1, 15]
        my_deck_multiset = [98000107, 98000107, 23434538]
        my_extra_init_codes = [98000107]
        used_hopt = [[98000107], [98000201]]
        current_chain: List[Dict[str, Any]] = []
        zones = {
            (0, LOC_HAND, 0): {"code": 98000107, "controller": 0, "location": LOC_HAND, "sequence": 0, "position": POS_FACEUP_ATTACK, "is_masked": False},
            (1, LOC_HAND, 0): {"code": 98000201, "controller": 1, "location": LOC_HAND, "sequence": 0, "position": POS_FACEDOWN_DEFENSE, "is_masked": True},
        }

    m20_board = _M20Board()
    dec_m20_1 = {
        "decision_type": "SelectIdleCmd",
        "legal_actions": [
            {"action_id": 0, "category": "activate", "card_code": 98000107, "desc_id": 98000107 * 16 + 0, "location": LOC_HAND, "sequence": 0},
            {"action_id": 1, "category": "activate", "card_code": 98000107, "desc": 98000107 * 16 + 1, "location": LOC_HAND, "sequence": 0},
            {"action_id": 2, "category": "to_ep", "card_code": 0, "location": 0, "sequence": 0},
        ],
    }
    _sp_m20, up_m20, vis_m20, new_m20 = build_action_prompt_with_meta(m20_board, dec_m20_1, store)
    assert f"(效果提示: {hint0})" in up_m20 and f"(效果提示: {hint1})" in up_m20, up_m20
    assert "光灵征龙-辉耀×2" in up_m20 and "增殖的G×1" in up_m20, up_m20
    assert "我方本回合已用HOPT卡" in up_m20 and "光灵征龙-辉耀[98000107]" in up_m20, up_m20
    assert "98000201" not in up_m20 and "方界引导者" not in up_m20, "FoW leak detected in M20 remaining/HOPT prompt!"
    assert 98000107 in vis_m20 and 98000107 in new_m20

    # 13. M20 Phase 0: StatefulDuelSession dedup, byte-stable system prompt, assistant append, reset & sliding window
    sess = StatefulDuelSession(max_turns=6, max_chars=120_000, keep_recent_turns=3)
    sess.reset(deck_name="灵征龙测试", main_codes=[98000107, 98000107, 23434538], extra_codes=[], deck_memo_text=txt_lzl, card_store=store)
    sys_snap = sess.system_prompt
    assert "灵征龙测试" in sys_snap and txt_lzl.strip() in sys_snap

    sess_payloads: List[Dict[str, Any]] = []

    def _mock_sess(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: float) -> Dict[str, Any]:
        sess_payloads.append(json.loads(json.dumps(payload)))
        return {"choices": [{"message": {"content": '{"action_index": 0, "reason": "多轮决策测试"}', "reasoning_content": "secret_thought"}}]}

    cli_sess = DeepSeekClient(api_key="sk-sess", max_retries=0, transport=_mock_sess)
    r_s1 = choose_action(m20_board, dec_m20_1, store, cli_sess, enable_fast_filter=False, think_level="low", session=sess)
    assert r_s1["stateful_session"] is True and r_s1["new_cards_sent"] == 1
    assert len(sess_payloads[0]["messages"]) == 2
    assert sess_payloads[0]["messages"][0]["content"] == sys_snap
    assert expected_desc_tail in sess_payloads[0]["messages"][1]["content"]

    # Round 2 with same card 98000107 -> MUST NOT resend full description, system prompt byte-identical, no reasoning_content
    r_s2 = choose_action(m20_board, dec_m20_1, store, cli_sess, enable_fast_filter=False, think_level="low", session=sess)
    assert r_s2["new_cards_sent"] == 0
    msgs_r2 = sess_payloads[1]["messages"]
    assert len(msgs_r2) == 4
    assert msgs_r2[0]["content"] == sys_snap
    assert msgs_r2[2]["role"] == "assistant" and "reasoning_content" not in msgs_r2[2]
    assert "已在前序轮次发过完整效果" in msgs_r2[3]["content"]
    assert expected_desc_tail not in msgs_r2[3]["content"]

    # 14. M20 Phase 0: reflect_after_duel mock writes JSONL and does NOT touch dsh_deck_memory.json
    deck_mem_path = REPO_ROOT / DEFAULT_DECK_MEMORY_PATH
    deck_mem_before = deck_mem_path.read_bytes() if deck_mem_path.is_file() else None
    with tempfile.TemporaryDirectory(prefix="dsh_reflect_test_") as td_ref:
        ref_file = Path(td_ref) / "dsh_reflections.jsonl"

        def _mock_reflect(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: float) -> Dict[str, Any]:
            assert payload["max_tokens"] == 768 and timeout_s == 20.0
            assert payload["thinking"] == {"type": "enabled"} and payload["reasoning_effort"] == "low"
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"summary": "辉耀检索顺畅但未防灰", "verified_combos": ["辉耀检索"], "rules_gotchas": ["光属性自肃"], "matchup_tips": ["未防灰流丽"]}'
                        }
                    }
                ]
            }

        cli_ref = DeepSeekClient(api_key="sk-ref", max_retries=0, transport=_mock_reflect)
        ref_skip = reflect_after_duel(sess, cli_ref, duel_meta={"turns": 1}, out_path=str(ref_file))
        assert ref_skip is None and not ref_file.exists()
        ref_ok = reflect_after_duel(
            sess,
            cli_ref,
            duel_meta={"turns": 4, "winner": 0, "perspective_player": 0, "deck": "灵征龙测试", "deck_key": "lingzhenglong_v2", "think_mode": "smart", "depth_mode": "deep"},
            out_path=str(ref_file),
        )
        assert ref_ok is not None and ref_file.is_file()
        lines = ref_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        row = json.loads(lines[0])
        assert row["deck_key"] == "lingzhenglong_v2" and row["deck_name"] == "灵征龙测试"
        assert row["result"] == "win" and row["turn_count"] == 4
        assert row["think_mode"] == "smart" and row["depth_mode"] == "deep"
        assert row["summary"] == "辉耀检索顺畅但未防灰"
        assert row["verified_combos"] == ["辉耀检索"]
        assert row["rules_gotchas"] == ["光属性自肃"]
        assert row["matchup_tips"] == ["未防灰流丽"]
        # Legacy compatibility fields remain populated
        assert row["mistakes"] == ["未防灰流丽"] and row["lock_traps"] == ["光属性自肃"] and row["good_combos"] == ["辉耀检索"]
    deck_mem_after = deck_mem_path.read_bytes() if deck_mem_path.is_file() else None
    assert deck_mem_before == deck_mem_after, "reflect_after_duel must NEVER modify dsh_deck_memory.json!"

    # Sliding window compaction check (max_turns=6, keep_recent_turns=3)
    for k in range(8):
        sess.commit_turn(f"u{k}", f'{{"action_index": 0, "reason": "r{k}"}}', sent_ids=[])
    assert sess.turn_pair_count() <= 6 and sess.system_prompt == sys_snap and "u7" in sess.history[-2]["content"]
    sess.reset()
    assert not sess.history and not sess.sent_card_ids and not sess.system_prompt

    # 15. M20 Phase 1A: opp_known_hand display + effect injection, public events stream, [ocgcore实测] outcome_diff formatting
    class _M20P1ABoard:
        perspective_player = 0
        turn_player = 0
        turn_count = 3
        phase = 0x04
        lp = [8000, 7200]
        deck_counts = [30, 32]
        extra_counts = [14, 15]
        my_deck_multiset = [98000107]
        my_extra_init_codes = []
        used_hopt = [[], []]
        current_chain: List[Dict[str, Any]] = []
        opp_known_hand_counts = {98000201: 2}
        _events = ["T3 我方回合开始", "对方展示/检索 1张: 方界引导者"]
        zones = {
            (0, LOC_HAND, 0): {"code": 98000107, "controller": 0, "location": LOC_HAND, "sequence": 0, "position": POS_FACEUP_ATTACK, "is_masked": False},
            (1, LOC_HAND, 0): {"code": 0, "controller": 1, "location": LOC_HAND, "sequence": 0, "position": POS_FACEDOWN_DEFENSE, "is_masked": True},
            (1, LOC_HAND, 1): {"code": 0, "controller": 1, "location": LOC_HAND, "sequence": 1, "position": POS_FACEDOWN_DEFENSE, "is_masked": True},
            (1, LOC_HAND, 2): {"code": 0, "controller": 1, "location": LOC_HAND, "sequence": 2, "position": POS_FACEDOWN_DEFENSE, "is_masked": True},
        }

        def consume_public_events(self, limit: int = 20) -> List[str]:
            out = list(self._events[:limit])
            self._events = self._events[limit:]
            return out

    p1a_board = _M20P1ABoard()
    dec_p1a = {
        "decision_type": "IdleCmd",
        "legal_actions": [
            {
                "action_id": 0,
                "category": "spsummon",
                "card_code": 98000107,
                "location": LOC_HAND,
                "sequence": 0,
                "outcome_diff": {
                    "lp_delta_me": 0,
                    "lp_delta_opp": 0,
                    "my_mzone_delta": 1,
                    "opp_mzone_delta": 0,
                    "my_szone_delta": 0,
                    "opp_szone_delta": 0,
                    "my_hand_delta": -1,
                    "my_grave_delta": 0,
                    "opp_grave_delta": 0,
                    "my_mzone_added": [98000107],
                    "opp_mzone_removed": [],
                    "next_decision_type": "SelectCard",
                    "next_legal_count": 3,
                    "opp_chain_window": False,
                    "has_random_event": False,
                    "duel_ended": False,
                    "winner": -1,
                },
            },
            {
                "action_id": 1,
                "category": "attack",
                "card_code": 98000107,
                "location": LOC_MZONE,
                "sequence": 0,
                "outcome_diff": {
                    "lp_delta_me": -1200,
                    "my_mzone_delta": -1,
                    "opp_chain_window": True,
                    "has_random_event": True,
                    "next_decision_type": "OppChain",
                    "next_legal_count": 0,
                },
            },
        ],
    }
    _sp_p1a, up_p1a, vis_p1a, new_p1a = build_action_prompt_with_meta(p1a_board, dec_p1a, store)
    assert up_p1a.startswith("本步前公开事件流（按时序）：\n- T3 我方回合开始\n- 对方展示/检索 1张: 方界引导者"), up_p1a
    assert "已知明牌 [方界引导者 普拉纳×2] + 未知手牌×1" in up_p1a, up_p1a
    assert 98000201 in vis_p1a and 98000201 in new_p1a, "opp known hand card MUST have full effect injected!"
    assert "[98000201] 方界引导者 普拉纳" in up_p1a, up_p1a
    assert "[ocgcore实测: 我方怪+1(光灵征龙-辉耀), 手牌-1, 后续=SelectCard(3)]" in up_p1a, up_p1a
    assert "[ocgcore实测: 我方LP-1200, 我方怪-1, 对方可能有连锁时点, 含随机]" in up_p1a, up_p1a
    assert p1a_board.consume_public_events() == []

    # 16. M20 Phase 2A: relaxed StatefulDuelSession window defaults + [沙盒展开参考] formatting
    default_sess = StatefulDuelSession()
    assert default_sess.max_turns == 160, default_sess.max_turns
    assert default_sess.max_chars == 300_000, default_sess.max_chars
    assert default_sess.keep_recent_turns == 40, default_sess.keep_recent_turns
    assert "`[沙盒展开参考]`" in BASE_SYSTEM_PROMPT
    cr_sample = {
        "has_combo_rollout": True,
        "steps_taken": 4,
        "stop_reason": "to_ep",
        "final_my_mzone": [98000107, 98000201],
        "final_my_total_atk": 5800,
        "final_my_hand_count": 3,
        "final_eval_win_prob": 0.71,
    }
    cr_line = _format_action_line(
        0,
        {"action_id": 0, "category": "spsummon", "card_code": 98000107, "location": LOC_HAND, "sequence": 0, "combo_rollout": cr_sample},
        store,
        0,
    )
    assert "[沙盒展开参考(4步): 终场怪=光灵征龙-辉耀+方界引导者 普拉纳, 总打点=5800, 剩手牌=3, 参考胜率=71%]" in cr_line, cr_line
    assert _format_combo_rollout({"steps_taken": 0, "final_my_mzone": [98000107]}, store) == ""

    # 17. Hotfix: no-think JSON retry, 0ms llm_fast_place, and tuned smart thresholds
    assert "思考过程务必简洁凝练" in BASE_SYSTEM_PROMPT

    # 17a. Truncated empty content + reasoning_content triggers 1 fast no-think retry (no onnx_pv fallback)
    retry_calls: List[Dict[str, Any]] = []
    long_head = "HEAD_DROP_" + ("x" * 700)
    tail_clue = "最终结论：选动作1展开"
    full_reasoning = long_head + tail_clue

    def _mock_trunc_then_ok(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: float) -> Dict[str, Any]:
        retry_calls.append({"payload": json.loads(json.dumps(payload)), "timeout": timeout_s})
        if len(retry_calls) == 1:
            return {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": "", "reasoning_content": full_reasoning},
                    }
                ]
            }
        return {"choices": [{"finish_reason": "stop", "message": {"content": '{"action_index": 1, "reason": "重试恢复决策"}'}}]}

    cli_retry_ok = DeepSeekClient(api_key="sk-retry", max_retries=1, transport=_mock_trunc_then_ok)
    fb_hit = {"n": 0}
    adv_retry_ok = choose_action(
        board,
        dec_multi,
        store,
        cli_retry_ok,
        fallback_advice_fn=lambda: (fb_hit.__setitem__("n", fb_hit["n"] + 1) or {"ok": True, "model_mode": "onnx_pv", "recommended_action_id": 12, "candidates": [], "telemetry": {"search_ms": 1.0}}),
        enable_fast_filter=False,
        think_level="smart",
    )
    assert len(retry_calls) == 2, f"expected 1 main + 1 fast no-think retry, got {len(retry_calls)}"
    assert fb_hit["n"] == 0 and adv_retry_ok["llm_fallback"] is False, adv_retry_ok
    assert adv_retry_ok["recommended_action_id"] == 11 and adv_retry_ok.get("json_retry_ok") is True, adv_retry_ok
    r_pl = retry_calls[1]["payload"]
    assert r_pl["thinking"] == {"type": "disabled"} and r_pl["max_tokens"] == 256 and retry_calls[1]["timeout"] == 10.0, retry_calls[1]
    r_user_msg = r_pl["messages"][-1]["content"]
    assert tail_clue in r_user_msg and "HEAD_DROP_" not in r_user_msg, r_user_msg
    retry_log_line = format_decision_log(1, 0x04, adv_retry_ok, dec_multi, store)
    assert "[json_retry_ok]" in retry_log_line, retry_log_line

    # invalid_json also triggers fast no-think retry and recovers
    inv_calls = {"n": 0}

    def _mock_inv_then_ok(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: float) -> Dict[str, Any]:
        inv_calls["n"] += 1
        if inv_calls["n"] == 1:
            return {"choices": [{"finish_reason": "stop", "message": {"content": "{broken json"}}]}
        return {"choices": [{"finish_reason": "stop", "message": {"content": '{"action_index": 0, "reason": "JSON修复"}'}}]}

    adv_inv_ok = choose_action(board, dec_multi, store, DeepSeekClient(api_key="sk-inv", max_retries=0, transport=_mock_inv_then_ok), enable_fast_filter=False, think_level="low")
    assert inv_calls["n"] == 2 and adv_inv_ok["llm_fallback"] is False and adv_inv_ok["recommended_action_id"] == 10 and adv_inv_ok.get("json_retry_ok") is True

    # Both primary and no-think retry fail -> falls back to onnx_pv with clear reason
    fail_calls = {"n": 0}

    def _mock_always_empty(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: float) -> Dict[str, Any]:
        fail_calls["n"] += 1
        return {"choices": [{"finish_reason": "length", "message": {"content": "", "reasoning_content": "想太多"}}]}

    adv_retry_fail = choose_action(
        board,
        dec_multi,
        store,
        DeepSeekClient(api_key="sk-fail", max_retries=1, transport=_mock_always_empty),
        fallback_advice_fn=lambda: {"ok": True, "model_mode": "onnx_pv", "recommended_action_id": 12, "candidates": [], "telemetry": {"search_ms": 1.0}},
        enable_fast_filter=False,
        think_level="low",
    )
    assert fail_calls["n"] == 2 and adv_retry_fail["llm_fallback"] is True and adv_retry_fail["recommended_action_id"] == 12
    assert "json_retry_failed(length)" in adv_retry_fail["llm_error"], adv_retry_fail
    fail_log_line = format_decision_log(1, 0x04, adv_retry_fail, dec_multi, store)
    assert "[json_retry_ok]" not in fail_log_line and "json_retry_failed(length)" in fail_log_line, fail_log_line

    # 17b. llm_fast_place: 0ms placement priority & Link/column/opponent/SelectDisfield guards
    def _make_place_dec(seqs: Sequence[int], loc: int = LOC_MZONE, dec_type: str = "SelectPlace", z_player: int = 0, card_code: int = 0) -> Dict[str, Any]:
        acts = [
            {"action_id": idx, "category": "place", "card_code": card_code, "desc_id": 0, "location": loc, "sequence": sq, "raw_responsei": 0}
            for idx, sq in enumerate(seqs)
        ]
        raws = [bytes([z_player & 1, loc & 0xFF, sq & 0xFF]) for sq in seqs]
        return {"decision_type": dec_type, "player": 0, "cancelable": False, "legal_actions": acts, "raw_responses": raws}

    place_api_calls = {"n": 0}

    def _mock_place_llm(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: float) -> Dict[str, Any]:
        place_api_calls["n"] += 1
        return {"choices": [{"message": {"content": '{"action_index": 0, "reason": "LLM选格"}'}}]}

    cli_pl = DeepSeekClient(api_key="sk-pl", max_retries=0, transport=_mock_place_llm)
    mem_pl = DuelActionMemory()

    # MMZ center-first: 2 -> 1 -> 3 -> 0 -> 4
    adv_mmz = choose_action(board, _make_place_dec([0, 1, 2, 3, 4], LOC_MZONE), store, cli_pl, memory=mem_pl)
    assert adv_mmz["model_mode"] == "llm_fast_place" and adv_mmz["recommended_action_id"] == 2 and place_api_calls["n"] == 0, adv_mmz
    place_log_line = format_decision_log(1, 0x04, adv_mmz, _make_place_dec([0, 1, 2, 3, 4], LOC_MZONE), store)
    assert "llm_fast_place (0ms) -> 选择放置格子 | 快判：" in place_log_line, place_log_line
    adv_mmz2 = choose_action(board, _make_place_dec([0, 4, 3, 1], LOC_MZONE), store, cli_pl, memory=mem_pl)
    assert adv_mmz2["model_mode"] == "llm_fast_place" and adv_mmz2["recommended_action_id"] == 3 and place_api_calls["n"] == 0, adv_mmz2  # seq 1
    # EMZ available -> picks EMZ 5 (or 6)
    adv_emz = choose_action(board, _make_place_dec([0, 2, 5, 6], LOC_MZONE), store, cli_pl, memory=mem_pl)
    assert adv_emz["model_mode"] == "llm_fast_place" and adv_emz["recommended_action_id"] == 2 and place_api_calls["n"] == 0, adv_emz  # seq 5
    # SZONE outer-first anti-Impermanence: 0 -> 4 -> 1 -> 3 -> 2
    adv_sz = choose_action(board, _make_place_dec([2, 3, 1, 4, 0], LOC_SZONE), store, cli_pl, memory=mem_pl)
    assert adv_sz["model_mode"] == "llm_fast_place" and adv_sz["recommended_action_id"] == 4 and place_api_calls["n"] == 0, adv_sz  # seq 0
    adv_sz2 = choose_action(board, _make_place_dec([2, 3, 1, 4], LOC_SZONE), store, cli_pl, memory=mem_pl)
    assert adv_sz2["model_mode"] == "llm_fast_place" and adv_sz2["recommended_action_id"] == 3 and place_api_calls["n"] == 0, adv_sz2  # seq 4

    # Guard: SelectDisfield & opponent zones MUST pass through to LLM
    adv_dis = choose_action(board, _make_place_dec([0, 1, 2], LOC_MZONE, dec_type="SelectDisfield", z_player=1), store, cli_pl, memory=mem_pl)
    assert adv_dis["model_mode"] != "llm_fast_place" and place_api_calls["n"] == 1
    adv_opp_z = choose_action(board, _make_place_dec([0, 1, 2], LOC_MZONE, dec_type="SelectPlace", z_player=1), store, cli_pl, memory=mem_pl)
    assert adv_opp_z["model_mode"] != "llm_fast_place" and place_api_calls["n"] == 2

    # Guard: Link monster on either side MUST pass through to LLM
    class _LinkBoard(_DummyBoard):
        zones = {
            (0, LOC_MZONE, 5): {"code": 99999992, "controller": 0, "location": LOC_MZONE, "sequence": 5, "position": POS_FACEUP_ATTACK, "link": 1, "is_masked": False},
        }
    store._cards[99999992] = {"id": 99999992, "name": "测试连接怪", "desc": "link", "type": TYPE_MONSTER | TYPE_LINK, "atk": 1000, "def": 0, "level": 1, "race": 1, "attribute": 1}
    store._cards[99999993] = {"id": 99999993, "name": "测试纵列陷阱", "desc": "让相同纵列的效果无效。", "type": TYPE_TRAP, "atk": 0, "def": 0, "level": 0, "race": 0, "attribute": 0}
    try:
        adv_link = choose_action(_LinkBoard(), _make_place_dec([0, 1, 2], LOC_MZONE), store, cli_pl, memory=mem_pl)
        assert adv_link["model_mode"] != "llm_fast_place" and place_api_calls["n"] == 3
        # Guard: Link monster on opponent side (via card_store type lookup without link field)
        class _OppLinkBoard(_DummyBoard):
            zones = {
                (1, LOC_MZONE, 5): {"code": 99999992, "controller": 1, "location": LOC_MZONE, "sequence": 5, "position": POS_FACEUP_ATTACK, "is_masked": False},
            }
        adv_olink = choose_action(_OppLinkBoard(), _make_place_dec([0, 1, 2], LOC_MZONE), store, cli_pl, memory=mem_pl)
        assert adv_olink["model_mode"] != "llm_fast_place" and place_api_calls["n"] == 4
        # Guard: column keyword via decision card_code & via memory.note_action_card
        adv_col1 = choose_action(board, _make_place_dec([0, 1, 2, 3, 4], LOC_SZONE, card_code=99999993), store, cli_pl, memory=mem_pl)
        assert adv_col1["model_mode"] != "llm_fast_place" and place_api_calls["n"] == 5
        mem_pl.note_action_card(board.turn_count, board.phase, 99999993)
        adv_col2 = choose_action(board, _make_place_dec([0, 1, 2, 3, 4], LOC_SZONE), store, cli_pl, memory=mem_pl)
        assert adv_col2["model_mode"] != "llm_fast_place" and place_api_calls["n"] == 6
        mem_pl.reset()
        # Real Infinite Impermanence (10045474) if present in cdb
        c_imp = store.get(10045474)
        if c_imp is not None and "纵列" in str(c_imp.get("desc") or ""):
            mem_pl.note_action_card(board.turn_count, board.phase, 10045474)
            adv_imp = choose_action(board, _make_place_dec([0, 1, 2, 3, 4], LOC_SZONE), store, cli_pl, memory=mem_pl)
            assert adv_imp["model_mode"] != "llm_fast_place" and place_api_calls["n"] == 7
    finally:
        store._cards.pop(99999992, None)
        store._cards.pop(99999993, None)

    # 17c. Tuned smart escalation thresholds
    dec_idle_2_nondiy = {
        "decision_type": "IdleCmd",
        "legal_actions": [
            {"action_id": 0, "category": "summon", "card_code": 89631139},
            {"action_id": 1, "category": "activate", "card_code": 14558127},
            {"action_id": 2, "category": "to_ep", "card_code": 0},
        ],
    }
    dec_idle_3_nondiy = {
        "decision_type": "IdleCmd",
        "legal_actions": [
            {"action_id": 0, "category": "summon", "card_code": 89631139},
            {"action_id": 1, "category": "activate", "card_code": 14558127},
            {"action_id": 2, "category": "sset", "card_code": 10045474},
            {"action_id": 3, "category": "to_ep", "card_code": 0},
        ],
    }
    assert resolve_think_profile("smart", dec_idle_2_nondiy, board=board)["tag"] == "low"
    assert resolve_think_profile("smart", dec_idle_2_nondiy, board=board)["max_tokens"] == 2048
    assert resolve_think_profile("smart", dec_idle_3_nondiy, board=board)["tag"] == "high"
    assert resolve_think_profile("smart", dec_idle_3_nondiy, board=board)["max_tokens"] == 4096
    assert resolve_think_profile("smart", dec_idle3, board=board)["tag"] == "high"  # DIY + >=2 non-pass
    for sdt in ("SelectCard", "SelectSum", "SelectUnselectCard"):
        assert resolve_think_profile("smart", {"decision_type": sdt, "legal_actions": [{"action_id": i} for i in range(3)]}, board=board)["tag"] == "low"
        assert resolve_think_profile("smart", {"decision_type": sdt, "legal_actions": [{"action_id": i} for i in range(4)]}, board=board)["tag"] == "high"
    dec_ch3 = {"decision_type": "SelectChain", "current_chain": [{"code": 89631139}], "legal_actions": [{"action_id": 0, "category": "chain", "card_code": 14558127}, {"action_id": 1, "category": "chain", "card_code": 23434538}, {"action_id": 2, "category": "cancel"}]}
    assert resolve_think_profile("smart", dec_ch3, board=board)["tag"] == "low"
    # BattleCmd: non-lethal 3 -> low; lethal 2 -> low; lethal 3 -> high
    class _LethalBoard(_DummyBoard):
        lp = [8000, 3000]
        zones = {
            (0, LOC_MZONE, 0): {"code": 89631139, "controller": 0, "location": LOC_MZONE, "sequence": 0, "position": POS_FACEUP_ATTACK, "attack": 3000, "is_masked": False},
        }
    assert resolve_think_profile("smart", {"decision_type": "BattleCmd", "legal_actions": [{"action_id": i, "category": "attack"} for i in range(3)]}, board=board)["tag"] == "low"
    assert resolve_think_profile("smart", {"decision_type": "BattleCmd", "legal_actions": [{"action_id": 0, "category": "attack"}, {"action_id": 1, "category": "to_m2"}]}, board=_LethalBoard())["tag"] == "low"
    assert resolve_think_profile("smart", {"decision_type": "BattleCmd", "legal_actions": [{"action_id": 0, "category": "attack"}, {"action_id": 1, "category": "attack"}, {"action_id": 2, "category": "to_m2"}]}, board=_LethalBoard())["tag"] == "high"

    # 17d. think_level="off" MUST disable DEEP-2PASS even when depth_level="deep"
    off_deep_calls: List[Dict[str, Any]] = []

    def _mock_off_deep(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: float) -> Dict[str, Any]:
        off_deep_calls.append(dict(payload))
        return {"choices": [{"message": {"content": '{"action_index": 0, "reason": "off秒出"}'}}]}

    adv_off_deep = choose_action(
        board,
        dec_idle3,
        store,
        DeepSeekClient(api_key="sk-off-deep", max_retries=0, transport=_mock_off_deep),
        enable_fast_filter=False,
        think_level="off",
        depth_level="deep",
    )
    assert len(off_deep_calls) == 1, f"think=off must NOT run DEEP-2PASS, got {len(off_deep_calls)} calls"
    assert not adv_off_deep.get("deep_2pass"), adv_off_deep
    assert adv_off_deep["model_mode"] == "deepseek-flash[off]", adv_off_deep

    report = {
        "self_test": "PASS",
        "default_model": DEFAULT_MODEL,
        "default_desc_max_chars": DEFAULT_DESC_MAX_CHARS,
        "cdb_path": store.cdb_path,
        "cdb_cards": len(store),
        "lingzhenglong_98000107": c_lzl["name"],
        "cubic_98000201": c_cub["name"],
        "effect_hint_sample": [hint0, hint1],
        "single_bypass_calls": called["n"] - 1,
        "fow_safe": True,
        "mock_api_and_fallbacks": "PASS",
        "deck_pool_valid_count": len(dpm.decks),
        "deck_pool_rejected_count": len(dpm.rejected),
        "deck_pool_list_preview": dpm.list_summary(limit=6),
        "v2_action_memory": "PASS",
        "v2_deck_memory_matches": {"lzl": mid_lzl, "cubic": mid_cub, "yubel": mid_yub, "default": mid_def},
        "v2_fast_filter_pos": "PASS",
        "v2_fast_filter_pass_chain_and_breaker": "PASS",
        "v2_think_profiles_and_smart": "PASS",
        "v2_log_sample": log_line,
        "m20_full_desc_1200": "PASS",
        "m20_effect_hints_str1_16": "PASS",
        "m20_remaining_deck_and_hopt": "PASS",
        "m20_stateful_session_dedup_and_window": "PASS",
        "m20_reflect_after_duel": "PASS",
        "m20_phase1a_opp_known_events_outcome_diff": "PASS",
        "m20_phase2a_window_and_combo_rollout": "PASS",
        "m20_hotfix_json_retry_fast_place_smart": "PASS",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="DeepSeek Harness (DSH) module for ygo-duel-ai.")
    parser.add_argument("--cdb", type=str, default="", help="Optional path to cards.cdb / merged_cards.cdb")
    parser.add_argument("--model", type=str, default="", help="Optional model override")
    parser.add_argument("--base-url", type=str, default="", help="Optional base URL override")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--think-level", choices=list(THINK_LEVEL_CHOICES), default=DEFAULT_THINK_LEVEL)
    parser.add_argument("--ping", action="store_true", help="Send minimal connectivity probe if key configured")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-test suite")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if args.ping:
        cfg = load_deepseek_config(REPO_ROOT, model=args.model or None, base_url=args.base_url or None, timeout_s=args.timeout)
        if not cfg["key_configured"]:
            print(json.dumps({"ok": False, "reason": "DEEPSEEK_API_KEY not configured", "key_source": cfg["key_source"]}, ensure_ascii=False, indent=2))
            return 1
        cli = DeepSeekClient(api_key=cfg["api_key"], base_url=cfg["base_url"], model=cfg["model"], timeout_s=cfg["timeout_s"], max_retries=0)
        res = cli.ping()
        res["key_source"] = cfg["key_source"]
        res["key_hint"] = cfg["key_hint"]
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1

    store = CardTextStore(cdb_path=args.cdb or None, repo_root=REPO_ROOT)
    dpm = DeckPoolManager(store, repo_root=REPO_ROOT)
    cfg = load_deepseek_config(REPO_ROOT, model=args.model or None, base_url=args.base_url or None, timeout_s=args.timeout)
    print(
        json.dumps(
            {
                "cdb_path": store.cdb_path,
                "cdb_cards": len(store),
                "key_configured": cfg["key_configured"],
                "key_source": cfg["key_source"],
                "model": cfg["model"],
                "base_url": cfg["base_url"],
                "deck_pool_count": len(dpm.decks),
                "deck_pool_preview": dpm.list_summary(limit=10),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
