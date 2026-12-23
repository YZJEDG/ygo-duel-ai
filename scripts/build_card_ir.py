#!/usr/bin/env python3
"""Offline compiler for L2 Card-IR v2 (cards.cdb + ygopro-scripts -> cards_ir.json).

3-layer extraction (100% backward compatible with v1 fields):
  Layer 1: cards.cdb base stats/metadata
  Layer 2: per-effect skeleton (effects[]) parsed from CreateEffect..RegisterEffect blocks
  Layer 3: cost/target/operation Lua body flow & beneficial-cost recognition
"""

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

FUNC_DEF_RE = re.compile(
    r"^\s*function\s+([A-Za-z_][A-Za-z0-9_.]*)\s*\(", re.MULTILINE
)
LOCAL_FUNC_DEF_RE = re.compile(
    r"^\s*local\s+function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.MULTILINE
)
CREATE_EFFECT_RE = re.compile(
    r"local\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*Effect\.CreateEffect\s*\("
)


def decode_setcodes(val: int) -> list[int]:
    out = []
    while val:
        sc = val & 0xFFFF
        if sc:
            out.append(sc)
        val >>= 16
    return out


def extract_lua_functions(lua_text: str) -> dict[str, str]:
    """Extract top-level Lua function bodies by tracking block nesting heuristically."""
    lines = lua_text.splitlines()
    funcs: dict[str, str] = {}
    i = 0
    n = len(lines)
    open_re = re.compile(r"\b(?:function|if|for|while|repeat)\b")
    close_re = re.compile(r"\b(?:end|until)\b")
    header_re = re.compile(
        r"^\s*(?:local\s+)?function\s+([A-Za-z_][A-Za-z0-9_.]*)\s*\("
    )
    while i < n:
        m = header_re.match(lines[i])
        if m:
            fname = m.group(1)
            depth = 1
            body = [lines[i]]
            i += 1
            while i < n and depth > 0:
                raw = lines[i]
                stripped = raw.split("--", 1)[0]
                # Remove string literals roughly before keyword counting
                stripped = re.sub(r'"[^"]*"|\'[^\']*\'', "", stripped)
                depth += len(open_re.findall(stripped))
                depth -= len(close_re.findall(stripped))
                body.append(raw)
                i += 1
            funcs[fname] = "\n".join(body)
        else:
            i += 1
    return funcs


def extract_cost_actions(body: str) -> tuple[list[str], list[str]]:
    actions: set[str] = set()
    cost_tags: set[str] = set()
    if not body:
        return [], []
    if "Duel.SendtoGrave" in body:
        if "LOCATION_DECK" in body:
            actions.add("SEND_TO_GRAVE_FROM_DECK")
            cost_tags.add("GY_SETUP_COST")
        if "LOCATION_HAND" in body:
            actions.add("SEND_TO_GRAVE_FROM_HAND")
            cost_tags.add("GY_SETUP_COST")
        if "LOCATION_ONFIELD" in body or "LOCATION_MZONE" in body or "LOCATION_SZONE" in body:
            actions.add("SEND_TO_GRAVE_FROM_FIELD")
        if "REASON_DISCARD" in body:
            actions.add("DISCARD")
    if "REASON_DISCARD" in body and "DISCARD" not in actions:
        actions.add("DISCARD")
    if "DiscardHand" in body or "DiscardDeck" in body:
        actions.add("DISCARD")
        if "DiscardDeck" in body:
            cost_tags.add("GY_SETUP_COST")
    if "Duel.Destroy" in body:
        if "LOCATION_HAND" in body or "LOCATION_ONFIELD" in body or "LOCATION_MZONE" in body:
            actions.add("DESTROY_HAND_OR_FIELD")
        else:
            actions.add("DESTROY_HAND_OR_FIELD")
        cost_tags.add("DESTROY_SYNERGY_COST")
    if "Duel.Release" in body:
        actions.add("TRIBUTE")
    if "Duel.Remove" in body:
        if "LOCATION_GRAVE" in body:
            actions.add("BANISH_FROM_GRAVE")
        else:
            actions.add("BANISH")
    if "Duel.PayLPCost" in body:
        actions.add("PAY_LP")
    if "RemoveOverlayCard" in body or "CheckRemoveOverlayCard" in body:
        actions.add("DETACH_XYZ")
        cost_tags.add("DETACH_COST")
    return sorted(actions), sorted(cost_tags)


def extract_op_actions(body: str) -> list[str]:
    actions: set[str] = set()
    if not body:
        return []
    if "Duel.SendtoHand" in body and "LOCATION_DECK" in body:
        actions.add("SEARCH_DECK")
    elif "Duel.SendtoHand" in body and ("LOCATION_ONFIELD" in body or "LOCATION_MZONE" in body or "LOCATION_SZONE" in body):
        actions.add("BOUNCE")
    if "Duel.SpecialSummon" in body:
        if "LOCATION_DECK" in body:
            actions.add("SPECIAL_SUMMON_FROM_DECK")
        if "LOCATION_GRAVE" in body:
            actions.add("SPECIAL_SUMMON_FROM_GRAVE")
        if "LOCATION_HAND" in body:
            actions.add("SPECIAL_SUMMON_FROM_HAND")
        if not any(a.startswith("SPECIAL_SUMMON_FROM_") for a in actions):
            actions.add("SPECIAL_SUMMON")
    if "Duel.Destroy" in body:
        actions.add("DESTROY")
    if "Duel.SendtoGrave" in body:
        actions.add("SEND_TO_GRAVE")
    if "Duel.NegateActivation" in body:
        actions.add("NEGATE_ACTIVATION")
    if "Duel.NegateEffect" in body or "Duel.NegateRelatedChain" in body:
        actions.add("NEGATE_EFFECT")
    if "EFFECT_DISABLE" in body and "NEGATE_EFFECT" not in actions:
        actions.add("NEGATE_EFFECT")
    if "Duel.Draw" in body:
        actions.add("DRAW")
    if "Duel.Remove" in body:
        actions.add("BANISH")
    if "Duel.SSet" in body:
        actions.add("SET_CARD")
    return sorted(actions)


def extract_effect_blocks(lua_text: str, funcs: dict[str, str]) -> tuple[list[dict], str]:
    """Split initial_effect CreateEffect..RegisterEffect blocks and enrich with Layer 3."""
    matches = list(CREATE_EFFECT_RE.finditer(lua_text))
    if not matches:
        return [], "fallback"

    effects: list[dict] = []
    seen_ids: set[str] = set()
    any_full = False
    any_partial = False

    for idx, m in enumerate(matches):
        var = m.group(1)
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(lua_text)
        # Bound block tightly around RegisterEffect if found
        reg_m = re.search(rf"RegisterEffect\s*\(\s*{re.escape(var)}\b[^)]*\)", lua_text[start:end])
        block = lua_text[start:start + reg_m.end()] if reg_m else lua_text[start:min(end, start + 1500)]

        eid = var
        if eid in seen_ids:
            eid = f"{var}_{idx + 1}"
        seen_ids.add(eid)

        eff_types = sorted({label for tok, label in EFFECT_TYPES if tok in block})
        ev_codes = sorted({
            ev for cm in re.finditer(r"SetCode\s*\(([^)]*)\)", block)
            for ev in re.findall(r"\bEVENT_[A-Z0-9_]+\b", cm.group(1))
        })
        ranges = sorted({
            loc for rm in RANGE_RE.finditer(block)
            for loc in LOC_RE.findall(rm.group(1))
        })
        cats = sorted(set(CATEGORY_RE.findall(block)))
        has_hopt = bool(HOPT_RE.search(block))

        cost_actions: list[str] = []
        cost_tags: list[str] = []
        op_actions_set: set[str] = set()
        resolved_any_fn = False
        had_fn_ref = False

        def resolve_fn(setter_name: str) -> str:
            nonlocal had_fn_ref, resolved_any_fn
            sm = re.search(rf"{setter_name}\s*\(\s*([A-Za-z_][A-Za-z0-9_.]*)\s*\)", block)
            if not sm:
                return ""
            had_fn_ref = True
            fname = sm.group(1)
            if fname in funcs:
                resolved_any_fn = True
                return funcs[fname]
            return ""

        cost_body = resolve_fn("SetCost")
        if cost_body:
            cost_actions, cost_tags = extract_cost_actions(cost_body)

        tg_body = resolve_fn("SetTarget")
        op_body = resolve_fn("SetOperation")
        if tg_body:
            op_actions_set.update(extract_op_actions(tg_body))
        if op_body:
            op_actions_set.update(extract_op_actions(op_body))

        if op_body or (not had_fn_ref and (eff_types or cats)):
            any_full = True
        elif resolved_any_fn or eff_types or cats:
            any_partial = True

        effects.append({
            "effect_id": eid,
            "effect_type": eff_types,
            "event_codes": ev_codes,
            "range": ranges,
            "categories": cats,
            "has_hopt": has_hopt,
            "cost_actions": cost_actions,
            "op_actions": sorted(op_actions_set),
            "cost_tags": cost_tags,
        })

    if any_full:
        conf = "full"
    elif any_partial:
        conf = "partial"
    else:
        conf = "fallback"
    return effects, conf


def parse_script(lua_text: str, code: int) -> dict:
    # Layer 1-compatible flat v1 extraction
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

    # Layer 2 & 3 extraction (fail-safe)
    try:
        funcs = extract_lua_functions(lua_text)
        effects, confidence = extract_effect_blocks(lua_text, funcs)
    except Exception:
        effects, confidence = [], "fallback"

    return {
        "effect_types": effect_types,
        "categories": categories,
        "trigger_events": trigger_events_list,
        "activate_locations": activate_locations_list,
        "is_handtrap": is_handtrap,
        "has_hopt": has_hopt,
        "locks": locks,
        "bridge_tags": sorted(bridge_tags),
        "schema_version": 2,
        "parse_confidence": confidence,
        "effects": effects,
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
    conf_counts = {"full": 0, "partial": 0, "fallback": 0}
    total_effects = 0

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
                "schema_version": 2,
                "parse_confidence": "fallback",
                "effects": [],
            }

        conf_counts[parsed["parse_confidence"]] = conf_counts.get(parsed["parse_confidence"], 0) + 1
        total_effects += len(parsed["effects"])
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
                "schema_version": 2,
                "total_cards": len(records),
                "with_script": with_script,
                "total_effects": total_effects,
                "confidence": conf_counts,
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
        for s in seen[:14]:
            r = records.get(s)
            if r:
                effs = r.get("effects", [])
                cost_a = sorted({a for e in effs for a in e.get("cost_actions", [])})
                op_a = sorted({a for e in effs for a in e.get("op_actions", [])})
                ctags = sorted({t for e in effs for t in e.get("cost_tags", [])})
                print(
                    f"  {r['code']} {r['name']}: conf={r['parse_confidence']} effs={len(effs)} "
                    f"cost={cost_a} op={op_a[:4]} ctags={ctags}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
