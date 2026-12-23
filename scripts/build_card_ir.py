#!/usr/bin/env python3
"""Offline compiler for L2 Card-IR (cards.cdb + ygopro-scripts -> cards_ir.json)."""

import argparse
import json
import pathlib
import re
import sqlite3
import time

EFFECT_TYPES = [
    ("EFFECT_TYPE_IGNITION", "IGNITION"),
    ("EFFECT_TYPE_QUICK_O", "QUICK_O"),
    ("EFFECT_TYPE_QUICK_F", "QUICK_F"),
    ("EFFECT_TYPE_TRIGGER_O", "TRIGGER_O"),
    ("EFFECT_TYPE_TRIGGER_F", "TRIGGER_F"),
    ("EFFECT_TYPE_CONTINUOUS", "CONTINUOUS"),
    ("EFFECT_TYPE_ACTIVATE", "ACTIVATE"),
    ("EFFECT_TYPE_FIELD", "FIELD"),
    ("EFFECT_TYPE_SINGLE", "SINGLE"),
]

CATEGORY_RE = re.compile(r"\bCATEGORY_([A-Z0-9_]+)\b")
RANGE_RE = re.compile(r"SetRange\s*\(([^)]*)\)")
LOC_RE = re.compile(r"\b(LOCATION_(?:HAND|MZONE|SZONE|GRAVE|REMOVED|FZONE))\b")
HOPT_RE = re.compile(r"SetCountLimit\s*\([^)]*,\s*(?:id\b|c\d+\b)")
LOCK_TOKENS = [
    ("EFFECT_CANNOT_SPECIAL_SUMMON", "CANNOT_SPECIAL_SUMMON"),
    ("EFFECT_CANNOT_SUMMON", "CANNOT_SUMMON"),
    ("EFFECT_CANNOT_ATTACK", "CANNOT_ATTACK"),
    ("EFFECT_CANNOT_ACTIVATE", "CANNOT_ACTIVATE"),
    ("EFFECT_CANNOT_DRAW", "CANNOT_DRAW"),
]

CLASSIC_HANDTRAPS = {
    14558127,  # Ash Blossom & Joyous Spring
    23434538,  # Maxx "C"
    97268402,  # Effect Veiler
    27204311,  # Nibiru, the Primal Being
    59438930,  # Ghost Ogre & Snow Rabbit
    10045474,  # Infinite Impermanence
}


def decode_setcodes(val: int) -> list[int]:
    out = []
    while val:
        sc = val & 0xFFFF
        if sc:
            out.append(sc)
        val >>= 16
    return out


def parse_script(lua_text: str, code: int) -> dict:
    effect_types = sorted({label for tok, label in EFFECT_TYPES if tok in lua_text})
    categories = sorted(set(CATEGORY_RE.findall(lua_text)))

    trigger_events = set()
    for m in re.finditer(r"SetCode\s*\(([^)]*)\)", lua_text):
        for ev in re.findall(r"\bEVENT_[A-Z0-9_]+\b", m.group(1)):
            trigger_events.add(ev)
    trigger_events_list = sorted(trigger_events)

    activate_locations = set()
    for m in RANGE_RE.finditer(lua_text):
        for loc in LOC_RE.findall(m.group(1)):
            activate_locations.add(loc)
    activate_locations_list = sorted(activate_locations)

    is_handtrap = code in CLASSIC_HANDTRAPS or (
        "LOCATION_HAND" in activate_locations
        and (
            "QUICK_O" in effect_types
            or "EVENT_CHAINING" in trigger_events
            or "EVENT_FREE_CHAIN" in trigger_events
        )
    )
    has_hopt = bool(HOPT_RE.search(lua_text))
    locks = sorted({label for tok, label in LOCK_TOKENS if tok in lua_text})

    bridge_tags = set()
    if "EVENT_DESTROYED" in trigger_events or "DESTROY" in categories:
        bridge_tags.add("DESTROY_TRIGGER")
    if "LOCATION_GRAVE" in activate_locations and "SPECIAL_SUMMON" in categories:
        bridge_tags.add("GY_FLOATER")
    if "SEARCH" in categories or "TOHAND" in categories:
        bridge_tags.add("DECK_SEARCHER")
    if "NEGATE" in categories or "DISABLE" in categories:
        bridge_tags.add("NEGATOR")
    if "CANNOT_SPECIAL_SUMMON" in locks:
        bridge_tags.add("EXTRA_DECK_LOCK")

    return {
        "effect_types": effect_types,
        "categories": categories,
        "trigger_events": trigger_events_list,
        "activate_locations": activate_locations_list,
        "is_handtrap": is_handtrap,
        "has_hopt": has_hopt,
        "locks": locks,
        "bridge_tags": sorted(bridge_tags),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cdb", default="assets/cards.cdb")
    parser.add_argument("--scripts", default="third_party/ygopro-scripts")
    parser.add_argument("--output", default="data/card_ir/cards_ir.json")
    parser.add_argument("--inspect-deck", default="")
    args = parser.parse_args()

    t0 = time.perf_counter()
    scripts_dir = pathlib.Path(args.scripts)
    con = sqlite3.connect(args.cdb)
    cur = con.cursor()
    rows = cur.execute(
        """
        SELECT d.id, COALESCE(t.name, ''), d.alias, d.setcode, d.type,
               d.atk, d.def, d.level, d.race, d.attribute
        FROM datas d
        LEFT JOIN texts t ON d.id = t.id
        ORDER BY d.id ASC
        """
    ).fetchall()
    con.close()

    records = {}
    with_script = 0
    handtraps = 0
    hopt_count = 0

    for code, name, alias, setcode, ctype, atk, defense, raw_level, race, attr in rows:
        level = raw_level & 0xFF
        lscale = (raw_level >> 24) & 0xFF
        rscale = (raw_level >> 16) & 0xFF
        link_marker = 0
        if ctype & 0x4000000:  # TYPE_LINK
            link_marker = defense
            defense = 0

        script_path = scripts_dir / f"c{code}.lua"
        if not script_path.exists() and alias:
            script_path = scripts_dir / f"c{alias}.lua"

        has_script = script_path.exists()
        if has_script:
            with_script += 1
            lua_text = script_path.read_text(encoding="utf-8", errors="ignore")
            parsed = parse_script(lua_text, code)
        else:
            parsed = {
                "effect_types": [],
                "categories": [],
                "trigger_events": [],
                "activate_locations": [],
                "is_handtrap": False,
                "has_hopt": False,
                "locks": [],
                "bridge_tags": [],
            }

        if parsed["is_handtrap"]:
            handtraps += 1
        if parsed["has_hopt"]:
            hopt_count += 1

        records[str(code)] = {
            "code": code,
            "name": name,
            "alias": alias,
            "type": ctype,
            "attribute": attr,
            "race": race,
            "level": level,
            "atk": atk,
            "def": defense,
            "lscale": lscale,
            "rscale": rscale,
            "link_marker": link_marker,
            "setcodes": decode_setcodes(setcode),
            "has_script": has_script,
            **parsed,
        }

    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    elapsed = time.perf_counter() - t0
    size_mb = out_path.stat().st_size / (1024 * 1024)

    print(
        json.dumps(
            {
                "total_cards": len(records),
                "with_script": with_script,
                "handtraps": handtraps,
                "has_hopt": hopt_count,
                "output": str(out_path),
                "size_mb": round(size_mb, 2),
                "elapsed_s": round(elapsed, 2),
            },
            ensure_ascii=False,
        )
    )

    if args.inspect_deck:
        deck_path = pathlib.Path(args.inspect_deck)
        seen = []
        for line in deck_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.isdigit() and s not in seen:
                seen.append(s)
        print(f"--- Inspect deck: {deck_path} ({len(seen)} unique cards) ---")
        for s in seen[:8]:
            r = records.get(s)
            if r:
                print(
                    f"  {r['code']} {r['name']}: script={r['has_script']} "
                    f"hopt={r['has_hopt']} cats={r['categories'][:4]} tags={r['bridge_tags']}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
