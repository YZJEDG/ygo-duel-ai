#!/usr/bin/env python3
"""Banlist-driven AI deck builder, repairer, prior miner & win-rate evolver (Milestone 7.5)."""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import random
import re
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from deck_manager import (
    Banlist,
    CardDB,
    parse_ydk,
    run_smoke_duel,
    validate_deck,
    write_ydk,
)

# Verified modern OCG staples fallback (used when priors are absent or sparse)
FALLBACK_MAIN_STAPLES = [
    14558127,  # 灰流丽 (Ash Blossom)
    23434538,  # 增殖的G (Maxx "C")
    10045474,  # 无限泡影 (Infinite Impermanence)
    97268402,  # 效果遮蒙者 (Effect Veiler)
    24224830,  # 墓穴的指名者 (Called by the Grave)
    65681983,  # 抹杀之指名者 (Crossout Designator)
    94145021,  # 小丑与锁鸟 (Droll & Lock Bird)
    27204311,  # 原始生命态 尼比鲁 (Nibiru)
    59438930,  # 幽鬼兔 (Ghost Ogre)
    73642296,  # 屋敷童 (Ghost Belle)
    42141493,  # 欢聚友伴·茸茸长尾山雀 (Mulcharmy Fuwalos)
    84192580,  # 欢聚友伴·抖抖海月水母 (Mulcharmy Purulia)
    14532163,  # 闪电风暴 (Lightning Storm)
    18144507,  # 鹰身女妖的羽毛扫 (Harpie's Feather Duster)
    19613556,  # 大风暴 (Heavy Storm)
    12580477,  # 雷击 (Raigeki)
    53129443,  # 黑洞 (Dark Hole)
    25311006,  # 三战之才 (Triple Tactics Talent)
    35269904,  # 三战之号 (Triple Tactics Thrust)
    97045737,  # 圣王的粉碎 (Dominus Impulse)
    40366667,  # 灵王的波动 (Dominus Purge)
    54693926,  # 冥王结界波 (Dark Ruler No More)
    24299458,  # 禁忌的一滴 (Forbidden Droplet)
    67750322,  # 骷髅大王 (Skull Meister)
    38814750,  # PSY骨架装备·γ (Gamma)
    49036338,  # PSY骨架驱动者 (Driver)
    34267821,  # 古遗物-圣枪 (Artifact Lancea)
    84211599,  # 金满而谦虚之壶 (Pot of Prosperity)
    35261759,  # 强欲而贪欲之壶 (Pot of Desires)
    48130397,  # 超融合 (Super Polymerization)
]

FALLBACK_EXTRA_STAPLES = [
    29301450,  # S：P小夜骑士 (S:P Little Knight)
    65741786,  # I：P百变莱娜 (I:P Masquerena)
    86066372,  # 访问码语者 (Accesscode Talker)
    38342335,  # 梦幻崩影·独角兽 (Knightmare Unicorn)
    75452921,  # 梦幻崩影·地狱犬 (Knightmare Cerberus)
    98127546,  # 闭锁世界的冥神 (Underworld Goddess)
    90448279,  # 天霆号 阿宙斯 (AA-ZEUS)
    60465049,  # 念力终结处刑者 (Psychic End Punisher)
    41999284,  # 连接栗子球 (Linkuriboh)
    60303245,  # 转生炎兽 独角兔 (Salamangreat Almiraj)
    73580471,  # 黑蔷薇龙 (Black Rose Dragon)
    84815190,  # 鲜花女男爵 (Baronne de Fleur)
    63288573,  # 闪刀姬-燎里 (Sky Striker Ace - Kagari)
    41209827,  # 凶饿毒融合龙 (Starving Venom Fusion Dragon)
    85289965,  # 刺刀枪管龙 (Borrelsword Dragon)
    82633039,  # 鸟铳士 卡斯泰尔 (Castel)
    74586817,  # PSY骨架王·Ω (PSY-Framelord Omega)
    48905153,  # 十二兽 龙枪 (Zoodiac Drident)
    59822133,  # 青眼精灵龙 (Blue-Eyes Spirit Dragon)
    8264361,   # 暗影之暗灵使 达克 (Dharc)
    97661969,  # 崔嵬之地灵使 奥丝 (Aussa)
    46947713,  # 转码语者 (Transcode Talker)
    51409648,  # 击铁龙 蓝迅龙 (Striker Dragon)
]

TYPE_MONSTER = 0x1
TYPE_SPELL = 0x2
TYPE_TRAP = 0x4


class CardIRIndex:
    """Fast lookup wrapper over data/card_ir/cards_ir.json + CardDB."""

    def __init__(
        self,
        ir_path: Path | str,
        db: CardDB,
        script_dir: Path | str = "third_party/ygopro-scripts",
    ) -> None:
        self.db = db
        self.script_dir = Path(script_dir)
        self.ir: Dict[int, dict] = {}
        p = Path(ir_path)
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            for k, v in raw.items():
                try:
                    self.ir[int(k)] = v
                except ValueError:
                    continue

        self.by_setcode: Dict[int, List[int]] = collections.defaultdict(list)
        self.handtraps: List[int] = []
        self.legal_script_cache: Dict[int, bool] = {}

        for cid, card in self.db.cards.items():
            # Skip tokens / non-playable weird types (TYPE_TOKEN = 0x4000)
            if card["type"] & 0x4000:
                continue
            if not self._playable(cid):
                continue
            for sc in card["setcodes"]:
                self.by_setcode[sc].append(cid)
            ir_entry = self.ir.get(cid)
            if ir_entry and ir_entry.get("is_handtrap"):
                self.handtraps.append(cid)

    def _playable(self, code: int) -> bool:
        cid = int(code)
        if cid in self.legal_script_cache:
            return self.legal_script_cache[cid]
        if not self.db.has_card(cid):
            self.legal_script_cache[cid] = False
            return False
        c = self.db.get_card(cid)
        assert c is not None
        if c["type"] & 0x4000:  # Token
            self.legal_script_cache[cid] = False
            return False
        if self.db.is_normal_no_effect_monster(cid):
            self.legal_script_cache[cid] = True
            return True
        if (self.script_dir / f"c{cid}.lua").exists():
            self.legal_script_cache[cid] = True
            return True
        canon = self.db.canonical_code(cid)
        ok = canon != cid and (self.script_dir / f"c{canon}.lua").exists()
        self.legal_script_cache[cid] = ok
        return ok

    def is_playable(self, code: int) -> bool:
        return self._playable(code)

    def is_handtrap(self, code: int) -> bool:
        e = self.ir.get(int(code))
        return bool(e and e.get("is_handtrap"))

    def role_score(self, code: int) -> float:
        e = self.ir.get(int(code))
        if not e:
            return 1.0
        cats = set(e.get("categories") or [])
        score = 1.0
        if e.get("is_handtrap"):
            score += 2.2
        if "SEARCH" in cats or "TOHAND" in cats:
            score += 1.8
        if "SPECIAL_SUMMON" in cats:
            score += 1.5
        if "NEGATE" in cats or "DISABLE" in cats:
            score += 1.4
        if "DESTROY" in cats or "REMOVE" in cats or "TOGRAVE" in cats:
            score += 0.9
        if "DRAW" in cats:
            score += 1.0
        return score


def _canon_counts(cards: List[int], db: CardDB) -> Dict[int, int]:
    cnt: Dict[int, int] = collections.Counter()
    for c in cards:
        cnt[db.canonical_code(c)] += 1
    return cnt


def _can_add(code: int, counts: Dict[int, int], banlist: Banlist, db: CardDB, ir_idx: CardIRIndex) -> bool:
    if not ir_idx.is_playable(code):
        return False
    canon = db.canonical_code(code)
    lim = banlist.get_limit(canon, db)
    if lim <= 0:
        return False
    return counts.get(canon, 0) < lim


def _dominant_setcodes(cards: List[int], db: CardDB, top_k: int = 4) -> List[int]:
    sc_cnt: Dict[int, int] = collections.Counter()
    for cid in cards:
        c = db.get_card(cid)
        if not c:
            continue
        for sc in c["setcodes"]:
            sc_cnt[sc] += 1
    return [sc for sc, _ in sc_cnt.most_common(top_k)]


def load_priors(priors_path: Optional[Path | str]) -> dict:
    if not priors_path:
        return {}
    p = Path(priors_path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def build_priors(
    pool_dir: Path | str,
    ir_path: Path | str,
    cdb_path: Path | str,
    out_path: Path | str,
    manifest_path: Optional[Path | str] = None,
) -> dict:
    db = CardDB(cdb_path)
    pdir = Path(pool_dir)
    deck_files = sorted(pdir.glob("*.ydk"))
    if not deck_files:
        raise RuntimeError(f"No .ydk decks found in {pdir}")

    arch_map: Dict[str, str] = {}
    if manifest_path and Path(manifest_path).exists():
        man = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        for rec in man.get("decks", []):
            fname = Path(rec.get("file", "")).name
            if fname:
                arch_map[fname] = str(rec.get("archetype", "unknown"))

    global_main_decks: Dict[int, int] = collections.Counter()
    global_main_copies: Dict[int, int] = collections.Counter()
    global_extra_decks: Dict[int, int] = collections.Counter()
    global_extra_copies: Dict[int, int] = collections.Counter()
    cooccur: Dict[int, Dict[int, int]] = collections.defaultdict(collections.Counter)

    by_arch: Dict[str, dict] = {}
    by_sc: Dict[int, dict] = {}

    def _ensure_bucket(container: dict, key) -> dict:
        if key not in container:
            container[key] = {
                "deck_count": 0,
                "main_sizes": [],
                "extra_sizes": [],
                "main_decks": collections.Counter(),
                "main_copies": collections.Counter(),
                "extra_decks": collections.Counter(),
                "extra_copies": collections.Counter(),
                "setcodes": collections.Counter(),
            }
        return container[key]

    for df in deck_files:
        parsed = parse_ydk(df)
        main_canon = [db.canonical_code(c) for c in parsed["main"] if db.has_card(c)]
        extra_canon = [db.canonical_code(c) for c in parsed["extra"] if db.has_card(c)]
        m_cnt = collections.Counter(main_canon)
        e_cnt = collections.Counter(extra_canon)

        for c, n in m_cnt.items():
            global_main_decks[c] += 1
            global_main_copies[c] += n
        for c, n in e_cnt.items():
            global_extra_decks[c] += 1
            global_extra_copies[c] += n

        uniq_all = sorted(set(m_cnt.keys()) | set(e_cnt.keys()))
        for i, c1 in enumerate(uniq_all):
            for c2 in uniq_all[i + 1 :]:
                cooccur[c1][c2] += 1
                cooccur[c2][c1] += 1

        arch = arch_map.get(df.name, re.sub(r"_\d+$", "", df.stem))
        ab = _ensure_bucket(by_arch, arch)
        ab["deck_count"] += 1
        ab["main_sizes"].append(len(main_canon))
        ab["extra_sizes"].append(len(extra_canon))
        for c, n in m_cnt.items():
            ab["main_decks"][c] += 1
            ab["main_copies"][c] += n
        for c, n in e_cnt.items():
            ab["extra_decks"][c] += 1
            ab["extra_copies"][c] += n
        for sc in _dominant_setcodes(main_canon + extra_canon, db, top_k=3):
            ab["setcodes"][sc] += 1

        for sc in _dominant_setcodes(main_canon, db, top_k=2):
            sb = _ensure_bucket(by_sc, sc)
            sb["deck_count"] += 1
            sb["main_sizes"].append(len(main_canon))
            sb["extra_sizes"].append(len(extra_canon))
            for c, n in m_cnt.items():
                sb["main_decks"][c] += 1
                sb["main_copies"][c] += n
            for c, n in e_cnt.items():
                sb["extra_decks"][c] += 1
                sb["extra_copies"][c] += n

    def _serialize_card_stats(decks_c: collections.Counter, copies_c: collections.Counter, top_n: int = 80) -> dict:
        out = {}
        for code, dcnt in decks_c.most_common(top_n):
            out[str(code)] = {
                "decks": int(dcnt),
                "avg_copies": round(copies_c[code] / max(1, dcnt), 2),
            }
        return out

    def _serialize_buckets(buckets: dict, key_fn=str) -> dict:
        out = {}
        for k, b in buckets.items():
            out[key_fn(k)] = {
                "deck_count": int(b["deck_count"]),
                "main_sizes": sorted(b["main_sizes"]),
                "extra_sizes": sorted(b["extra_sizes"]),
                "main_cards": _serialize_card_stats(b["main_decks"], b["main_copies"], top_n=80),
                "extra_cards": _serialize_card_stats(b["extra_decks"], b["extra_copies"], top_n=40),
                "setcodes": [int(sc) for sc, _ in b["setcodes"].most_common(6)],
            }
        return out

    cooccur_out = {
        str(c): [[int(other), int(cnt)] for other, cnt in nbrs.most_common(25)]
        for c, nbrs in cooccur.items()
    }

    priors = {
        "schema_version": 1,
        "num_decks": len(deck_files),
        "global_staples_main": _serialize_card_stats(global_main_decks, global_main_copies, top_n=120),
        "global_staples_extra": _serialize_card_stats(global_extra_decks, global_extra_copies, top_n=80),
        "by_archetype": _serialize_buckets(by_arch, key_fn=str),
        "by_setcode": _serialize_buckets(by_sc, key_fn=lambda x: f"0x{x:x}"),
        "cooccurrence": cooccur_out,
    }
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(priors, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "out_path": str(out_p),
        "num_decks": len(deck_files),
        "num_archetypes": len(by_arch),
        "num_setcodes": len(by_sc),
        "num_cooccur_keys": len(cooccur_out),
    }


def _rank_replacement_candidates(
    current_cards: List[int],
    is_extra: bool,
    banlist: Banlist,
    db: CardDB,
    ir_idx: CardIRIndex,
    priors: dict,
    dom_setcodes: List[int],
) -> List[Tuple[int, float]]:
    scores: Dict[int, float] = collections.defaultdict(float)
    co_map = priors.get("cooccurrence", {}) if priors else {}
    sc_map = priors.get("by_setcode", {}) if priors else {}

    # 1. Co-occurrence with surviving cards
    for cid in set(current_cards):
        canon = str(db.canonical_code(cid))
        for other_id, cnt in co_map.get(canon, []):
            oid = int(other_id)
            if db.has_card(oid) and (db.is_extra_card(oid) == is_extra):
                scores[db.canonical_code(oid)] += float(cnt) * 3.0

    # 2. Same dominant setcode priors
    for rank_i, sc in enumerate(dom_setcodes[:3]):
        key = f"0x{sc:x}"
        bucket = sc_map.get(key)
        if not bucket:
            continue
        card_dict = bucket.get("extra_cards" if is_extra else "main_cards", {})
        w = max(0.5, 2.5 - rank_i * 0.7)
        for cid_s, info in card_dict.items():
            oid = int(cid_s)
            if db.has_card(oid) and (db.is_extra_card(oid) == is_extra):
                scores[db.canonical_code(oid)] += float(info.get("decks", 1)) * w

    # 3. Direct Card-IR same-setcode playable cards
    for sc in dom_setcodes[:2]:
        for oid in ir_idx.by_setcode.get(sc, []):
            if db.is_extra_card(oid) == is_extra:
                scores[db.canonical_code(oid)] += ir_idx.role_score(oid) * 0.8

    # 4. Global staples from tournament priors + fallback list
    staples_key = "global_staples_extra" if is_extra else "global_staples_main"
    for cid_s, info in (priors.get(staples_key, {}) if priors else {}).items():
        oid = int(cid_s)
        if db.has_card(oid) and (db.is_extra_card(oid) == is_extra):
            scores[db.canonical_code(oid)] += float(info.get("decks", 1)) * 1.4

    fallback = FALLBACK_EXTRA_STAPLES if is_extra else FALLBACK_MAIN_STAPLES
    for i, oid in enumerate(fallback):
        if db.has_card(oid) and (db.is_extra_card(oid) == is_extra):
            scores[db.canonical_code(oid)] += max(0.2, 1.5 - i * 0.03)

    if not is_extra:
        # Boost remaining copies of already-included archetype cards
        existing_cnt = collections.Counter(db.canonical_code(c) for c in current_cards)
        for canon, cnt in existing_cnt.items():
            if cnt < banlist.get_limit(canon, db):
                scores[canon] += 1.2 * cnt

    ranked = [(cid, sc) for cid, sc in scores.items() if banlist.get_limit(cid, db) > 0 and ir_idx.is_playable(cid)]
    ranked.sort(key=lambda kv: kv[1], reverse=True)
    return ranked


def repair_deck_lists(
    main: List[int],
    extra: List[int],
    side: List[int],
    banlist: Banlist,
    db: CardDB,
    ir_idx: CardIRIndex,
    priors: Optional[dict] = None,
    rng: Optional[random.Random] = None,
) -> Tuple[List[int], List[int], List[int], dict]:
    if rng is None:
        rng = random.Random(20261270)
    target_main = max(40, min(60, len(main)))
    target_extra = min(15, len(extra))

    counts: Dict[int, int] = collections.Counter()
    new_main: List[int] = []
    new_extra: List[int] = []
    removed: List[dict] = []
    added: List[dict] = []

    def _filter_zone(src: List[int], dst: List[int], is_extra: bool) -> None:
        for cid in src:
            if not db.has_card(cid):
                removed.append({"code": cid, "name": "", "reason": "missing_cdb"})
                continue
            if db.is_extra_card(cid) != is_extra:
                removed.append({"code": cid, "name": db.get_name(cid), "reason": "wrong_zone"})
                continue
            if not ir_idx.is_playable(cid):
                removed.append({"code": cid, "name": db.get_name(cid), "reason": "missing_script"})
                continue
            canon = db.canonical_code(cid)
            if db.is_extra_card(canon) != is_extra:
                removed.append({"code": cid, "name": db.get_name(cid), "reason": "wrong_canon_zone"})
                continue
            lim = banlist.get_limit(canon, db)
            if counts[canon] >= lim:
                removed.append({"code": cid, "name": db.get_name(cid), "reason": f"banlist_limit_{lim}"})
                continue
            dst.append(canon)
            counts[canon] += 1

    _filter_zone(main, new_main, is_extra=False)
    _filter_zone(extra, new_extra, is_extra=True)

    # Cap if unexpectedly oversized
    while len(new_main) > 60:
        popped = new_main.pop()
        counts[db.canonical_code(popped)] -= 1
        removed.append({"code": popped, "name": db.get_name(popped), "reason": "main_over_60"})
    while len(new_extra) > 15:
        popped = new_extra.pop()
        counts[db.canonical_code(popped)] -= 1
        removed.append({"code": popped, "name": db.get_name(popped), "reason": "extra_over_15"})

    dom_sc = _dominant_setcodes(new_main + new_extra, db, top_k=4)

    def _fill_zone(dst: List[int], target: int, is_extra: bool) -> None:
        if len(dst) >= target:
            return
        candidates = _rank_replacement_candidates(
            new_main + new_extra, is_extra, banlist, db, ir_idx, priors or {}, dom_sc
        )
        # Try highest-scored legal candidates with slight diversity among top tier
        guard = 0
        while len(dst) < target and guard < 300:
            guard += 1
            legal = [(c, w) for c, w in candidates if _can_add(c, counts, banlist, db, ir_idx)]
            if not legal:
                break
            top_slice = legal[: min(8, len(legal))]
            weights = [max(0.05, w) for _, w in top_slice]
            pick = rng.choices([c for c, _ in top_slice], weights=weights, k=1)[0]
            canon = db.canonical_code(pick)
            dst.append(canon)
            counts[canon] += 1
            added.append({"code": canon, "name": db.get_name(canon), "zone": "extra" if is_extra else "main"})

    _fill_zone(new_main, target_main, is_extra=False)
    _fill_zone(new_extra, target_extra, is_extra=True)

    # Filter side deck to legal playable cards up to 15 (non-conflicting with main+extra)
    side_counts = collections.Counter(counts)
    new_side: List[int] = []
    for cid in side:
        if len(new_side) >= 15:
            break
        if _can_add(cid, side_counts, banlist, db, ir_idx):
            canon = db.canonical_code(cid)
            new_side.append(canon)
            side_counts[canon] += 1

    repaired = bool(removed or added or len(new_side) != len(side))
    report = {
        "repaired": repaired,
        "target_main": target_main,
        "final_main": len(new_main),
        "target_extra": target_extra,
        "final_extra": len(new_extra),
        "removed_count": len(removed),
        "added_count": len(added),
        "removed": removed[:20],
        "added": added[:20],
    }
    return new_main, new_extra, new_side, report


def _resolve_theme(
    theme: str,
    db: CardDB,
    ir_idx: CardIRIndex,
    priors: dict,
    rng: random.Random,
) -> Tuple[str, List[int], dict]:
    """Return (resolved_name, target_setcodes, arch_prior_bucket)."""
    by_arch = priors.get("by_archetype", {}) if priors else {}
    if theme.lower() == "auto":
        if by_arch:
            name = rng.choice(list(by_arch.keys()))
            bucket = by_arch[name]
            return name, [int(s) for s in bucket.get("setcodes", [])], bucket
        rich_scs = [sc for sc, cards in ir_idx.by_setcode.items() if len(cards) >= 12]
        sc = rng.choice(rich_scs)
        return f"setcode_0x{sc:x}", [sc], {}

    # 1. Hex setcode (e.g. 0x81)
    if theme.lower().startswith("0x"):
        sc = int(theme, 16)
        return f"setcode_0x{sc:x}", [sc], priors.get("by_setcode", {}).get(f"0x{sc:x}", {})

    # 2. Archetype prior match (exact then substring)
    low = theme.lower()
    for name, bucket in by_arch.items():
        if name.lower() == low:
            return name, [int(s) for s in bucket.get("setcodes", [])], bucket
    matches = [(name, bucket) for name, bucket in by_arch.items() if low in name.lower()]
    if matches:
        name, bucket = max(matches, key=lambda kv: kv[1].get("deck_count", 0))
        return name, [int(s) for s in bucket.get("setcodes", [])], bucket

    # 3. Search cards.cdb card names for matching keyword -> dominant setcodes
    sc_cnt: Dict[int, int] = collections.Counter()
    for cid, card in db.cards.items():
        if not ir_idx.is_playable(cid):
            continue
        if low in card["name"].lower():
            for sc in card["setcodes"]:
                sc_cnt[sc] += 1
    if not sc_cnt:
        raise ValueError(f"Could not resolve theme '{theme}' in priors or cards.cdb")
    dom = [sc for sc, _ in sc_cnt.most_common(3)]
    return theme, dom, {}


def _weighted_sample_copy_count(avg_copies: float, limit: int, rng: random.Random) -> int:
    if limit <= 0:
        return 0
    base = max(1, min(limit, int(round(avg_copies))))
    delta = rng.choices([-1, 0, 1], weights=[0.2, 0.65, 0.15], k=1)[0]
    return max(1, min(limit, base + delta))


def build_deck_candidate(
    theme: str,
    banlist: Banlist,
    db: CardDB,
    ir_idx: CardIRIndex,
    priors: dict,
    main_size_spec: str = "auto",
    extra_size_spec: str = "auto",
    rng: Optional[random.Random] = None,
) -> Tuple[List[int], List[int], dict]:
    if rng is None:
        rng = random.Random()
    resolved_name, dom_scs, arch_bucket = _resolve_theme(theme, db, ir_idx, priors, rng)

    # Determine target main & extra sizes naturally
    if main_size_spec == "auto":
        emp_sizes = arch_bucket.get("main_sizes") or []
        if emp_sizes:
            target_main = max(40, min(60, int(rng.choice(emp_sizes)) + rng.choice([0, 0, 0, 1, -1])))
            target_main = max(40, min(60, target_main))
        else:
            target_main = rng.choices([40, 41, 42, 43, 44, 45, 50, 60], weights=[35, 12, 12, 8, 6, 7, 4, 4], k=1)[0]
    else:
        target_main = max(40, min(60, int(main_size_spec)))

    if extra_size_spec == "auto":
        emp_ex = arch_bucket.get("extra_sizes") or []
        target_extra = max(0, min(15, int(rng.choice(emp_ex)))) if emp_ex else 15
    else:
        target_extra = max(0, min(15, int(extra_size_spec)))

    counts: Dict[int, int] = collections.Counter()
    main: List[int] = []
    extra: List[int] = []

    def _try_add_n(cid: int, n: int, dst: List[int], max_len: int, is_extra: bool) -> int:
        if db.is_extra_card(cid) != is_extra:
            return 0
        added_n = 0
        for _ in range(n):
            if len(dst) >= max_len:
                break
            if not _can_add(cid, counts, banlist, db, ir_idx):
                break
            canon = db.canonical_code(cid)
            dst.append(canon)
            counts[canon] += 1
            added_n += 1
        return added_n

    # 1. Core engine from archetype priors (if available) + Card-IR setcode cards
    arch_main = arch_bucket.get("main_cards", {}) if arch_bucket else {}
    arch_extra = arch_bucket.get("extra_cards", {}) if arch_bucket else {}
    deck_cnt_base = max(1, int(arch_bucket.get("deck_count", 1))) if arch_bucket else 1

    core_main_target = int(round(target_main * 0.65))
    if arch_main:
        weighted_core = []
        for cid_s, info in arch_main.items():
            cid = int(cid_s)
            if db.has_card(cid) and not db.is_extra_card(cid) and ir_idx.is_playable(cid):
                freq = float(info.get("decks", 1)) / deck_cnt_base
                w = (freq * 3.0 + ir_idx.role_score(cid) * 0.4) * rng.uniform(0.75, 1.3)
                weighted_core.append((cid, w, float(info.get("avg_copies", 2.0))))
        weighted_core.sort(key=lambda x: x[1], reverse=True)
        for cid, _, avg_c in weighted_core:
            if len(main) >= core_main_target:
                break
            lim = banlist.get_limit(cid, db)
            want = _weighted_sample_copy_count(avg_c, lim, rng)
            _try_add_n(cid, want, main, target_main, is_extra=False)
    else:
        # Pure Card-IR setcode construction (no deck template needed!)
        sc_pool: List[Tuple[int, float]] = []
        seen_c = set()
        for r_i, sc in enumerate(dom_scs):
            for cid in ir_idx.by_setcode.get(sc, []):
                canon = db.canonical_code(cid)
                if canon in seen_c or db.is_extra_card(canon):
                    continue
                seen_c.add(canon)
                score = (ir_idx.role_score(canon) * (1.2 - 0.15 * r_i)) * rng.uniform(0.65, 1.45)
                sc_pool.append((canon, score))
        sc_pool.sort(key=lambda x: x[1], reverse=True)
        for cid, _ in sc_pool:
            if len(main) >= core_main_target:
                break
            lim = banlist.get_limit(cid, db)
            avg_c = 2.6 if ir_idx.role_score(cid) >= 2.5 else 1.5
            want = _weighted_sample_copy_count(avg_c, lim, rng)
            _try_add_n(cid, want, main, target_main, is_extra=False)

    # 2. Fill remaining main slots with legal handtraps / staples / co-occurring tech
    ht_target = min(target_main, len(main) + max(4, int(round(target_main * 0.22))))
    ht_pool = list(set(ir_idx.handtraps) | {c for c in FALLBACK_MAIN_STAPLES if db.has_card(c) and ir_idx.is_handtrap(c)})
    staple_priors = priors.get("global_staples_main", {}) if priors else {}
    ht_scored = []
    for cid in ht_pool:
        canon = db.canonical_code(cid)
        if db.is_extra_card(canon) or not ir_idx.is_playable(canon):
            continue
        lim = banlist.get_limit(canon, db)
        if lim <= 0:
            continue
        pw = float(staple_priors.get(str(canon), {}).get("decks", 0)) * 2.0 + 1.0
        ht_scored.append((canon, pw * rng.uniform(0.6, 1.5)))
    ht_scored.sort(key=lambda x: x[1], reverse=True)
    for cid, _ in ht_scored:
        if len(main) >= ht_target:
            break
        lim = banlist.get_limit(cid, db)
        _try_add_n(cid, _weighted_sample_copy_count(min(lim, 2.5), lim, rng), main, target_main, is_extra=False)

    # 3. Extra deck: archetype core first, then priors / staples
    if arch_extra:
        weighted_ex = []
        for cid_s, info in arch_extra.items():
            cid = int(cid_s)
            if db.has_card(cid) and db.is_extra_card(cid) and ir_idx.is_playable(cid):
                freq = float(info.get("decks", 1)) / deck_cnt_base
                weighted_ex.append((cid, freq * rng.uniform(0.75, 1.3), float(info.get("avg_copies", 1.2))))
        weighted_ex.sort(key=lambda x: x[1], reverse=True)
        for cid, _, avg_c in weighted_ex:
            if len(extra) >= target_extra:
                break
            lim = banlist.get_limit(cid, db)
            want = max(1, min(lim, int(round(avg_c))))
            _try_add_n(cid, want, extra, target_extra, is_extra=True)
    else:
        ex_pool: List[Tuple[int, float]] = []
        seen_e = set()
        for sc in dom_scs:
            for cid in ir_idx.by_setcode.get(sc, []):
                canon = db.canonical_code(cid)
                if canon in seen_e or not db.is_extra_card(canon):
                    continue
                seen_e.add(canon)
                ex_pool.append((canon, ir_idx.role_score(canon) * rng.uniform(0.7, 1.4)))
        ex_pool.sort(key=lambda x: x[1], reverse=True)
        for cid, _ in ex_pool:
            if len(extra) >= target_extra:
                break
            _try_add_n(cid, 1, extra, target_extra, is_extra=True)

    # 4. Final repair/fill guarantee using co-occurrence & staples
    main, extra, _, rep = repair_deck_lists(
        main,
        extra,
        [],
        banlist=banlist,
        db=db,
        ir_idx=ir_idx,
        priors=priors,
        rng=rng,
    )
    # Repair respects current len if <40 -> bumps to 40, ensure exact target_main/extra
    if len(main) < target_main or len(extra) < target_extra:
        cands_m = _rank_replacement_candidates(main + extra, False, banlist, db, ir_idx, priors, dom_scs)
        while len(main) < target_main:
            legal = [c for c, _ in cands_m if _can_add(c, counts, banlist, db, ir_idx)]
            if not legal:
                break
            pick = rng.choice(legal[: min(12, len(legal))])
            main.append(pick)
            counts = _canon_counts(main + extra, db)
        cands_e = _rank_replacement_candidates(main + extra, True, banlist, db, ir_idx, priors, dom_scs)
        while len(extra) < target_extra:
            legal = [c for c, _ in cands_e if _can_add(c, counts, banlist, db, ir_idx)]
            if not legal:
                break
            pick = rng.choice(legal[: min(10, len(legal))])
            extra.append(pick)
            counts = _canon_counts(main + extra, db)

    # Rebuild strictly canonical valid lists
    main, extra, _, _ = repair_deck_lists(main, extra, [], banlist, db, ir_idx, priors, rng)
    meta = {
        "theme": resolved_name,
        "setcodes": [f"0x{s:x}" for s in dom_scs],
        "main_count": len(main),
        "extra_count": len(extra),
        "target_main": target_main,
        "target_extra": target_extra,
    }
    return main, extra, meta


def _mutate_deck(
    parent_a: Tuple[List[int], List[int]],
    parent_b: Optional[Tuple[List[int], List[int]]],
    banlist: Banlist,
    db: CardDB,
    ir_idx: CardIRIndex,
    priors: dict,
    rng: random.Random,
) -> Tuple[List[int], List[int], str]:
    main = list(parent_a[0])
    extra = list(parent_a[1])
    dom_sc = _dominant_setcodes(main + extra, db, top_k=3)
    op = rng.choices(["ratio", "swap", "thickness", "extra_swap", "crossover"], weights=[30, 30, 15, 10, 15], k=1)[0]

    if op == "crossover" and parent_b is not None:
        m_b, e_b = parent_b
        cut = max(1, len(main) // 2)
        main = main[:cut] + m_b[len(m_b) // 2 :]
        if extra and e_b:
            ec = max(1, len(extra) // 2)
            extra = extra[:ec] + e_b[len(e_b) // 2 :]
    elif op == "ratio":
        counts = _canon_counts(main + extra, db)
        # Drop 1 copy and add 1 copy of another existing/candidate main card
        if main:
            drop_i = rng.randrange(len(main))
            drop_c = main.pop(drop_i)
            counts[db.canonical_code(drop_c)] -= 1
            cands = _rank_replacement_candidates(main + extra, False, banlist, db, ir_idx, priors, dom_sc)
            legal = [c for c, _ in cands[:25] if _can_add(c, counts, banlist, db, ir_idx)]
            if legal:
                main.append(rng.choice(legal))
            else:
                main.append(drop_c)
    elif op == "swap":
        n_swaps = rng.choice([1, 2])
        for _ in range(n_swaps):
            if not main:
                break
            counts = _canon_counts(main + extra, db)
            drop_i = rng.randrange(len(main))
            drop_c = main.pop(drop_i)
            counts[db.canonical_code(drop_c)] -= 1
            cands = _rank_replacement_candidates(main + extra, False, banlist, db, ir_idx, priors, dom_sc)
            legal = [c for c, _ in cands[:40] if _can_add(c, counts, banlist, db, ir_idx) and c != drop_c]
            if legal:
                main.append(rng.choice(legal))
            else:
                main.append(drop_c)
    elif op == "thickness":
        counts = _canon_counts(main + extra, db)
        if len(main) < 60 and (len(main) <= 40 or rng.random() < 0.55):
            # Grow by 1-2 cards
            add_n = rng.choice([1, 2])
            cands = _rank_replacement_candidates(main + extra, False, banlist, db, ir_idx, priors, dom_sc)
            for _ in range(add_n):
                if len(main) >= 60:
                    break
                legal = [c for c, _ in cands[:30] if _can_add(c, counts, banlist, db, ir_idx)]
                if not legal:
                    break
                pick = rng.choice(legal)
                main.append(pick)
                counts[db.canonical_code(pick)] += 1
        elif len(main) > 40:
            rm_n = min(len(main) - 40, rng.choice([1, 2]))
            for _ in range(rm_n):
                main.pop(rng.randrange(len(main)))
    elif op == "extra_swap" and extra:
        counts = _canon_counts(main + extra, db)
        drop_i = rng.randrange(len(extra))
        drop_c = extra.pop(drop_i)
        counts[db.canonical_code(drop_c)] -= 1
        cands = _rank_replacement_candidates(main + extra, True, banlist, db, ir_idx, priors, dom_sc)
        legal = [c for c, _ in cands[:25] if _can_add(c, counts, banlist, db, ir_idx) and c != drop_c]
        if legal:
            extra.append(rng.choice(legal))
        else:
            extra.append(drop_c)

    # Strictly enforce banlist & bounds after mutation
    main, extra, _, _ = repair_deck_lists(main, extra, [], banlist, db, ir_idx, priors, rng)
    return main, extra, op


def _eval_candidate_vs_pool(
    harness_path: Path,
    cand_ydk: Path,
    opponents: List[Path],
    agent: str,
    onnx_model: str,
    pairs_per_opp: int,
    seed: int,
) -> dict:
    wins = 0
    total_games = 0
    for oi, opp in enumerate(opponents):
        cmd = [
            str(harness_path),
            "--matches", str(pairs_per_opp),
            "--swap-seats",
            "--seed", str(seed + oi * 101),
            "--deck0", str(cand_ydk),
            "--deck1", str(opp),
            "--p0-agent", agent,
            "--p1-agent", agent,
        ]
        if agent == "onnx_pv":
            cmd.extend(["--onnx-model", onnx_model, "--nn-temp", "0.0"])
        import subprocess
        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env, timeout=120)
        if proc.returncode != 0:
            return {"ok": False, "win_rate": 0.0, "reason": f"exit_{proc.returncode}"}
        data = json.loads(proc.stdout.strip())
        if (
            int(data.get("retry_count", -1)) != 0
            or int(data.get("script_errors", -1)) != 0
            or int(data.get("fog_of_war_violations", -1)) != 0
        ):
            return {"ok": False, "win_rate": 0.0, "reason": "invariant_violation"}
        wins += int(data.get("agent_a_wins", 0))
        total_games += int(data.get("total_games", 0))
    return {
        "ok": True,
        "wins": wins,
        "total_games": total_games,
        "win_rate": round(wins / max(1, total_games), 4),
    }


def evolve_deck(
    seed_deck: Path,
    pool_dir: Path,
    output_path: Path,
    banlist: Banlist,
    db: CardDB,
    ir_idx: CardIRIndex,
    priors: dict,
    harness_path: Path,
    generations: int = 3,
    pop_size: int = 6,
    opps_per_eval: int = 3,
    pairs_per_opp: int = 2,
    agent: str = "ir_heuristic",
    onnx_model: str = "",
    workers: int = 4,
    seed: int = 20261280,
) -> dict:
    rng = random.Random(seed)
    opp_pool = sorted(pool_dir.glob("*.ydk"))
    if not opp_pool:
        raise RuntimeError(f"Opponent pool empty: {pool_dir}")

    parsed = parse_ydk(seed_deck)
    base_main, base_extra, _, _ = repair_deck_lists(
        parsed["main"], parsed["extra"], [], banlist, db, ir_idx, priors, rng
    )
    population: List[Tuple[List[int], List[int], str]] = [(base_main, base_extra, "seed")]
    while len(population) < pop_size:
        m, e, op = _mutate_deck((base_main, base_extra), None, banlist, db, ir_idx, priors, rng)
        population.append((m, e, op))

    history: List[dict] = []
    best_overall: Optional[dict] = None

    with tempfile.TemporaryDirectory(prefix="ygo_evolve_") as tmpd:
        tmp_dir = Path(tmpd)
        for gen in range(1, generations + 1):
            opps = rng.sample(opp_pool, k=min(opps_per_eval, len(opp_pool)))
            cand_paths: List[Path] = []
            for idx, (m, e, op) in enumerate(population):
                cp = tmp_dir / f"g{gen}_c{idx}.ydk"
                write_ydk(cp, m, e, comments=[f"#evolve gen={gen} idx={idx} op={op}"])
                cand_paths.append(cp)

            eval_seed = seed + gen * 10000
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                futs = [
                    ex.submit(
                        _eval_candidate_vs_pool,
                        harness_path,
                        cp,
                        opps,
                        agent,
                        onnx_model,
                        pairs_per_opp,
                        eval_seed + idx * 500,
                    )
                    for idx, cp in enumerate(cand_paths)
                ]
                scores = [f.result() for f in futs]

            ranked = []
            for idx, (item, sc) in enumerate(zip(population, scores)):
                if sc.get("ok"):
                    ranked.append((sc["win_rate"], sc["wins"], sc["total_games"], idx, item))
            if not ranked:
                raise RuntimeError(f"All candidates failed evaluation in generation {gen}")
            ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)

            top_wr, top_w, top_g, top_idx, top_item = ranked[0]
            seed_wr = scores[0]["win_rate"] if scores[0].get("ok") else -1.0
            gen_rec = {
                "generation": gen,
                "best_win_rate": top_wr,
                "best_record": f"{top_w}/{top_g}",
                "best_op": top_item[2],
                "best_main_size": len(top_item[0]),
                "best_extra_size": len(top_item[1]),
                "seed_or_elite0_wr": seed_wr,
                "valid_candidates": len(ranked),
                "opponents": [p.name for p in opps],
            }
            history.append(gen_rec)
            print(f"[evolve gen {gen}/{generations}] {json.dumps(gen_rec, ensure_ascii=False)}", flush=True)

            if best_overall is None or top_wr >= best_overall["win_rate"]:
                best_overall = {
                    "win_rate": top_wr,
                    "main": list(top_item[0]),
                    "extra": list(top_item[1]),
                    "generation": gen,
                    "op": top_item[2],
                }

            if gen == generations:
                break

            # Elitism: keep top 2 valid candidates, fill rest with mutated offspring/crossovers
            elites = [x[4] for x in ranked[: min(2, len(ranked))]]
            next_pop: List[Tuple[List[int], List[int], str]] = [
                (list(elites[0][0]), list(elites[0][1]), "elite")
            ]
            if len(elites) > 1 and pop_size >= 3:
                next_pop.append((list(elites[1][0]), list(elites[1][1]), "elite"))
            while len(next_pop) < pop_size:
                pa = rng.choice(elites)
                pb = rng.choice(elites) if len(elites) > 1 else None
                m, e, op = _mutate_deck((pa[0], pa[1]), (pb[0], pb[1]) if pb else None, banlist, db, ir_idx, priors, rng)
                next_pop.append((m, e, op))
            population = next_pop

    assert best_overall is not None
    write_ydk(
        output_path,
        best_overall["main"],
        best_overall["extra"],
        comments=[
            f"#evolved by ygo-duel-ai deck_builder (banlist={banlist.name}, agent={agent})",
            f"#best_gen={best_overall['generation']} win_rate={best_overall['win_rate']}",
        ],
    )
    check = validate_deck(
        output_path,
        banlist=banlist,
        db=db,
        script_dir=ir_idx.script_dir,
        smoke_harness=True,
        harness_path=harness_path,
        smoke_matches=2,
        smoke_seed=seed + 99999,
    )
    return {
        "seed_deck": str(seed_deck),
        "output": str(output_path),
        "banlist": banlist.name,
        "agent": agent,
        "seed_gen1_wr": history[0]["seed_or_elite0_wr"],
        "best_win_rate": best_overall["win_rate"],
        "best_generation": best_overall["generation"],
        "best_main_size": len(best_overall["main"]),
        "best_extra_size": len(best_overall["extra"]),
        "validation_ok": check["ok"],
        "validation_errors": check["errors"],
        "history": history,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Banlist-driven AI deck builder, repairer, and evolver.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--lflist", default="assets/lflist.conf")
    common.add_argument("--banlist", default="")
    common.add_argument("--cdb", default="assets/cards.cdb")
    common.add_argument("--ir", default="data/card_ir/cards_ir.json")
    common.add_argument("--scripts", default="third_party/ygopro-scripts")
    common.add_argument("--priors", default="data/deck_stats/cooccurrence_priors.json")
    common.add_argument("--harness", default="build/headless_harness.exe")
    common.add_argument("--seed", type=int, default=20261270)

    p_priors = sub.add_parser("build-priors", parents=[common])
    p_priors.add_argument("--pool-dir", default="assets/decks/pool")
    p_priors.add_argument("--manifest", default="data/deck_stats/manifest.json")
    p_priors.add_argument("--output", default="data/deck_stats/cooccurrence_priors.json")

    p_rep = sub.add_parser("repair", parents=[common])
    p_rep.add_argument("--input", required=True)
    p_rep.add_argument("--output", required=True)
    p_rep.add_argument("--smoke-harness", action="store_true")

    p_build = sub.add_parser("build", parents=[common])
    p_build.add_argument("--theme", default="auto")
    p_build.add_argument("--count", type=int, default=3)
    p_build.add_argument("--out-dir", required=True)
    p_build.add_argument("--main-size", default="auto")
    p_build.add_argument("--extra-size", default="auto")
    p_build.add_argument("--smoke-harness", action="store_true")

    p_evo = sub.add_parser("evolve", parents=[common])
    p_evo.add_argument("--seed-deck", required=True)
    p_evo.add_argument("--pool-dir", default="assets/decks/pool")
    p_evo.add_argument("--generations", type=int, default=2)
    p_evo.add_argument("--pop-size", type=int, default=4)
    p_evo.add_argument("--opps-per-eval", type=int, default=3)
    p_evo.add_argument("--pairs-per-opp", type=int, default=2)
    p_evo.add_argument("--agent", choices=["ir_heuristic", "onnx_pv"], default="ir_heuristic")
    p_evo.add_argument("--onnx-model", default="")
    p_evo.add_argument("--workers", type=int, default=4)
    p_evo.add_argument("--output", required=True)
    p_evo.add_argument("--report", default="")

    args = parser.parse_args()

    if args.cmd == "build-priors":
        res = build_priors(args.pool_dir, args.ir, args.cdb, args.output, args.manifest)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    db = CardDB(args.cdb)
    banlist = Banlist.load(args.lflist, args.banlist or None)
    ir_idx = CardIRIndex(args.ir, db, args.scripts)
    priors = load_priors(args.priors)
    rng = random.Random(args.seed)

    if args.cmd == "repair":
        parsed = parse_ydk(args.input)
        nm, ne, ns, rep = repair_deck_lists(
            parsed["main"], parsed["extra"], parsed["side"], banlist, db, ir_idx, priors, rng
        )
        write_ydk(
            args.output,
            nm,
            ne,
            ns,
            comments=[f"#repaired by ygo-duel-ai (banlist={banlist.name})"],
        )
        val = validate_deck(
            args.output,
            banlist,
            db,
            script_dir=args.scripts,
            smoke_harness=args.smoke_harness,
            harness_path=args.harness,
            smoke_matches=2,
        )
        print(json.dumps({"repair": rep, "validation": val}, ensure_ascii=False, indent=2))
        return 0 if val["ok"] else 1

    if args.cmd == "build":
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        built = []
        for i in range(args.count):
            sub_rng = random.Random(args.seed + i * 97)
            m, e, meta = build_deck_candidate(
                args.theme, banlist, db, ir_idx, priors, args.main_size, args.extra_size, sub_rng
            )
            slug = re.sub(r"[^a-z0-9_]+", "_", meta["theme"].lower()).strip("_") or "deck"
            out_p = out_dir / f"built_{slug}_{i + 1:02d}.ydk"
            write_ydk(
                out_p,
                m,
                e,
                comments=[f"#built by ygo-duel-ai theme={meta['theme']} banlist={banlist.name}"],
            )
            val = validate_deck(
                out_p,
                banlist,
                db,
                script_dir=args.scripts,
                smoke_harness=args.smoke_harness,
                harness_path=args.harness,
                smoke_matches=2,
                smoke_seed=args.seed + i * 31,
            )
            built.append({"file": str(out_p), "meta": meta, "ok": val["ok"], "errors": val["errors"], "smoke": val["smoke"]})
        ok_n = sum(1 for b in built if b["ok"])
        print(json.dumps({"built": len(built), "passed": ok_n, "items": built}, ensure_ascii=False, indent=2))
        return 0 if ok_n == len(built) else 1

    if args.cmd == "evolve":
        if args.agent == "onnx_pv" and not args.onnx_model:
            parser.error("--onnx-model is required when --agent onnx_pv")
        res = evolve_deck(
            seed_deck=Path(args.seed_deck),
            pool_dir=Path(args.pool_dir),
            output_path=Path(args.output),
            banlist=banlist,
            db=db,
            ir_idx=ir_idx,
            priors=priors,
            harness_path=Path(args.harness),
            generations=args.generations,
            pop_size=args.pop_size,
            opps_per_eval=args.opps_per_eval,
            pairs_per_opp=args.pairs_per_opp,
            agent=args.agent,
            onnx_model=args.onnx_model,
            workers=args.workers,
            seed=args.seed,
        )
        if args.report:
            rp = Path(args.report)
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["validation_ok"] else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
