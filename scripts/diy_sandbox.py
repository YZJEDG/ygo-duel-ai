#!/usr/bin/env python3
"""M18 DIY card pack L1-L5 headless sandbox validator and atomic lifecycle manager.

Guarantees:
- Official assets/cards.cdb, third_party/ygopro-scripts, and data/card_ir/cards_ir.json
  are strictly read-only and never modified.
- Default Deny for official card ID collisions unless pack_meta.json declares BOTH
  `"allow_official_override": true` AND lists every colliding ID in `"patched_official_ids"`.
- L2/L3/L5 run inside an isolated child process (`headless_harness --verify-diy-pack`)
  with a hard timeout so infinite Lua loops or crashes cannot affect callers.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import quote

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import expansion_sync  # noqa: E402

SANDBOX_VERSION = "m18_v1"
DEFAULT_DIY_ROOT = REPO_ROOT / "data" / "diy"
DEFAULT_OFFICIAL_CDB = REPO_ROOT / "assets" / "cards.cdb"
DEFAULT_OFFICIAL_IR = REPO_ROOT / "data" / "card_ir" / "cards_ir.json"
DEFAULT_OFFICIAL_SCRIPTS = REPO_ROOT / "third_party" / "ygopro-scripts"
DEFAULT_HARNESS = REPO_ROOT / "build" / "headless_harness.exe"

TYPE_MONSTER = 0x1
TYPE_NORMAL = 0x10
TYPE_TOKEN = 0x4000
VALID_TYPE_MASK = (
    0x1 | 0x2 | 0x4 | 0x10 | 0x20 | 0x40 | 0x80 | 0x100 | 0x200 | 0x400 | 0x800
    | 0x1000 | 0x2000 | 0x4000 | 0x8000 | 0x10000 | 0x20000 | 0x40000 | 0x80000
    | 0x100000 | 0x200000 | 0x400000 | 0x800000 | 0x1000000 | 0x2000000 | 0x4000000
)

REQUIRED_DATAS_COLS = {"id", "ot", "alias", "setcode", "type", "atk", "def", "level", "race", "attribute"}
REQUIRED_TEXTS_COLS = {"id", "name", "desc"}

ALLOWED_OVERRIDE_KEYS = {"mode", "flags_add", "flags_remove", "effect_hints", "reason", "verified_by"}
ALLOWED_HINT_KEYS = {"trigger_zone", "timing", "cost", "impact", "disruption_tier"}
ALLOWED_OVERRIDE_FLAGS = {
    "is_handtrap",
    "has_hopt",
    "can_negate",
    "can_destroy",
    "can_search",
    "gy_floater",
    "extra_deck_lock",
    "DESTROY_TRIGGER",
    "GY_FLOATER",
    "DECK_SEARCHER",
    "NEGATOR",
    "EXTRA_DECK_LOCK",
}

_ZONE_MAP = {
    "HAND": "LOCATION_HAND",
    "GRAVE": "LOCATION_GRAVE",
    "GY": "LOCATION_GRAVE",
    "MZONE": "LOCATION_MZONE",
    "FIELD": "LOCATION_MZONE",
    "SZONE": "LOCATION_SZONE",
    "DECK": "LOCATION_DECK",
    "REMOVED": "LOCATION_REMOVED",
    "BANISHED": "LOCATION_REMOVED",
    "EXTRA": "LOCATION_EXTRA",
}

_IMPACT_MAP = {
    "NEGATE_EFFECT": "NEGATE",
    "NEGATE_ACTIVATION": "NEGATE",
    "NEGATE": "NEGATE",
    "DISABLE": "DISABLE",
    "NEGATE_MONSTER": "DISABLE",
    "DESTROY": "DESTROY",
    "SEARCH": "SEARCH",
    "TOHAND": "TOHAND",
    "ADD_TO_HAND": "TOHAND",
    "SPECIAL_SUMMON": "SPECIAL_SUMMON",
    "TOGRAVE": "TOGRAVE",
    "SEND_TO_GY": "TOGRAVE",
    "REMOVE": "REMOVE",
    "BANISH": "REMOVE",
    "DRAW": "DRAW",
}

_TIMING_MAP = {
    "QUICK": "QUICK_O",
    "IGNITION": "IGNITION",
    "TRIGGER": "TRIGGER_O",
    "CONTINUOUS": "CONTINUOUS",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def ensure_diy_dirs(diy_root: Path = DEFAULT_DIY_ROOT) -> Dict[str, Path]:
    root = Path(diy_root)
    zones = {
        "root": root,
        "staging": root / "staging",
        "verified": root / "verified",
        "quarantine": root / "quarantine",
    }
    for p in zones.values():
        p.mkdir(parents=True, exist_ok=True)
    return zones


def validate_pack_name(pack_name: str) -> str:
    name = (pack_name or "").strip()
    if not name or name in (".", "..") or "/" in name or "\\" in name or ".." in name:
        raise ValueError(f"Invalid DIY pack name: {pack_name!r}")
    if not re.match(r"^[A-Za-z0-9._-]+$", name):
        raise ValueError(f"DIY pack name contains unsafe characters: {pack_name!r}")
    return name


def _open_sqlite_ro(db_path: Path) -> sqlite3.Connection:
    uri = f"file:{quote(db_path.resolve().as_posix(), safe=':/')}?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=5.0)


def load_official_card_ids(official_cdb: Path = DEFAULT_OFFICIAL_CDB) -> Set[int]:
    if not official_cdb.exists():
        return set()
    conn = _open_sqlite_ro(official_cdb)
    try:
        rows = conn.execute("SELECT id FROM datas").fetchall()
        return {int(r[0]) for r in rows if r[0] is not None}
    finally:
        conn.close()


def _compute_pack_sha256(pack_dir: Path) -> str:
    h = hashlib.sha256()
    candidates: List[Path] = []
    for name in ("pack_meta.json", "cards.cdb", "ir_override.json"):
        p = pack_dir / name
        if p.is_file():
            candidates.append(p)
    script_dir = pack_dir / "script"
    if script_dir.is_dir():
        for lp in sorted(script_dir.rglob("*.lua"), key=lambda x: x.as_posix().lower()):
            if lp.is_file():
                candidates.append(lp)
    candidates.sort(key=lambda x: x.relative_to(pack_dir).as_posix().lower())
    for p in candidates:
        rel = p.relative_to(pack_dir).as_posix().encode("utf-8")
        h.update(rel)
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def _atomic_move_dir(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst)
    try:
        os.replace(str(src), str(dst))
    except OSError:
        tmp_dst = dst.with_name(f"{dst.name}.moving.{os.getpid()}")
        if tmp_dst.exists():
            shutil.rmtree(tmp_dst)
        shutil.copytree(str(src), str(tmp_dst))
        os.replace(str(tmp_dst), str(dst))
        shutil.rmtree(str(src), ignore_errors=True)


def _validate_ir_override(override_path: Path) -> Tuple[bool, List[str], Optional[Dict[str, Any]]]:
    errors: List[str] = []
    try:
        doc = json.loads(override_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, [f"Invalid ir_override.json JSON: {exc}"], None
    if not isinstance(doc, dict) or doc.get("schema_version") != 1:
        return False, ["ir_override.json requires schema_version == 1"], None
    overrides = doc.get("overrides")
    if not isinstance(overrides, dict):
        return False, ["ir_override.json requires object field 'overrides'"], None
    for code_str, patch in overrides.items():
        if not str(code_str).isdigit():
            errors.append(f"Invalid card code key in ir_override.json: {code_str}")
            continue
        if not isinstance(patch, dict):
            errors.append(f"Override patch for {code_str} must be an object")
            continue
        unknown = set(patch.keys()) - ALLOWED_OVERRIDE_KEYS
        if unknown:
            errors.append(f"Unknown keys in ir_override.json for {code_str}: {sorted(unknown)}")
        mode = patch.get("mode", "merge")
        if mode not in ("merge", "replace"):
            errors.append(f"Invalid mode {mode!r} in ir_override.json for {code_str}")
        for fk in ("flags_add", "flags_remove"):
            if fk in patch:
                fv = patch[fk]
                if not isinstance(fv, list) or not all(isinstance(x, str) for x in fv):
                    errors.append(f"{fk} must be a list of strings for {code_str}")
                else:
                    bad_flags = [x for x in fv if x not in ALLOWED_OVERRIDE_FLAGS]
                    if bad_flags:
                        errors.append(f"Unsupported {fk} values for {code_str}: {bad_flags}")
        if "effect_hints" in patch:
            eh = patch["effect_hints"]
            if not isinstance(eh, list):
                errors.append(f"effect_hints must be a list for {code_str}")
            else:
                for idx, h in enumerate(eh):
                    if not isinstance(h, dict):
                        errors.append(f"effect_hints[{idx}] must be an object for {code_str}")
                        continue
                    unk_h = set(h.keys()) - ALLOWED_HINT_KEYS
                    if unk_h:
                        errors.append(f"Unknown effect_hints[{idx}] keys for {code_str}: {sorted(unk_h)}")
    return (len(errors) == 0), errors, (doc if not errors else None)


def _apply_override_flag(rec: Dict[str, Any], flag: str, enable: bool) -> None:
    cats = list(rec.get("categories") or [])
    locks = list(rec.get("locks") or [])
    tags = list(rec.get("bridge_tags") or [])

    def _set_list(lst: List[str], val: str, on: bool) -> List[str]:
        if on:
            if val not in lst:
                lst.append(val)
            return lst
        return [x for x in lst if x != val]

    if flag == "is_handtrap":
        rec["is_handtrap"] = enable
    elif flag == "has_hopt":
        rec["has_hopt"] = enable
    elif flag == "can_negate":
        cats = _set_list(cats, "NEGATE", enable)
        tags = _set_list(tags, "NEGATOR", enable)
    elif flag == "can_destroy":
        cats = _set_list(cats, "DESTROY", enable)
        tags = _set_list(tags, "DESTROY_TRIGGER", enable)
    elif flag == "can_search":
        cats = _set_list(cats, "SEARCH", enable)
        tags = _set_list(tags, "DECK_SEARCHER", enable)
    elif flag == "gy_floater":
        tags = _set_list(tags, "GY_FLOATER", enable)
    elif flag == "extra_deck_lock":
        locks = _set_list(locks, "CANNOT_SPECIAL_SUMMON", enable)
        tags = _set_list(tags, "EXTRA_DECK_LOCK", enable)
    elif flag in ("DESTROY_TRIGGER", "GY_FLOATER", "DECK_SEARCHER", "NEGATOR", "EXTRA_DECK_LOCK"):
        tags = _set_list(tags, flag, enable)

    rec["categories"] = cats
    rec["locks"] = locks
    rec["bridge_tags"] = tags


def _apply_ir_override_dict(records: Dict[str, Dict[str, Any]], override_doc: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out = dict(records)
    for code_str, patch in (override_doc.get("overrides") or {}).items():
        key = str(code_str)
        mode = patch.get("mode", "merge")
        base = dict(out.get(key) or {"code": int(code_str), "name": ""})
        if mode == "replace":
            rec: Dict[str, Any] = {
                "code": int(base.get("code", int(code_str))),
                "name": base.get("name", ""),
                "alias": base.get("alias", 0),
                "type": base.get("type", 0),
                "attribute": base.get("attribute", 0),
                "race": base.get("race", 0),
                "level": base.get("level", 0),
                "atk": base.get("atk", 0),
                "def": base.get("def", 0),
                "lscale": base.get("lscale", 0),
                "rscale": base.get("rscale", 0),
                "link_marker": base.get("link_marker", 0),
                "setcodes": list(base.get("setcodes") or []),
                "has_script": bool(base.get("has_script", False)),
                "effect_types": [],
                "categories": [],
                "trigger_events": [],
                "activate_locations": [],
                "is_handtrap": False,
                "has_hopt": False,
                "locks": [],
                "bridge_tags": [],
                "schema_version": 2,
                "parse_confidence": "override_v1",
                "effects": [],
            }
        else:
            rec = dict(base)
            rec["effect_types"] = list(base.get("effect_types") or [])
            rec["categories"] = list(base.get("categories") or [])
            rec["trigger_events"] = list(base.get("trigger_events") or [])
            rec["activate_locations"] = list(base.get("activate_locations") or [])
            rec["locks"] = list(base.get("locks") or [])
            rec["bridge_tags"] = list(base.get("bridge_tags") or [])
            rec["effects"] = list(base.get("effects") or [])

        for f in patch.get("flags_add") or []:
            _apply_override_flag(rec, f, True)
        for f in patch.get("flags_remove") or []:
            _apply_override_flag(rec, f, False)

        for idx, hint in enumerate(patch.get("effect_hints") or [], start=1):
            eff: Dict[str, Any] = {
                "effect_id": f"override_e{idx}",
                "effect_type": [],
                "event_codes": [],
                "range": [],
                "categories": [],
                "has_hopt": bool(rec.get("has_hopt", False)),
                "cost_actions": [],
                "op_actions": [],
                "cost_tags": [],
            }
            tz = hint.get("trigger_zone")
            if isinstance(tz, str) and tz:
                loc = _ZONE_MAP.get(tz, tz)
                if loc not in eff["range"]:
                    eff["range"].append(loc)
                if loc not in rec["activate_locations"]:
                    rec["activate_locations"].append(loc)
            tm = hint.get("timing")
            if isinstance(tm, str) and tm:
                et = _TIMING_MAP.get(tm, tm)
                if et not in eff["effect_type"]:
                    eff["effect_type"].append(et)
                if et not in rec["effect_types"]:
                    rec["effect_types"].append(et)
            cost = hint.get("cost")
            if isinstance(cost, str) and cost:
                eff["cost_actions"].append(cost)
            for imp in hint.get("impact") or []:
                if isinstance(imp, str) and imp:
                    cat = _IMPACT_MAP.get(imp, imp)
                    if cat not in eff["categories"]:
                        eff["categories"].append(cat)
                    if imp not in eff["op_actions"]:
                        eff["op_actions"].append(imp)
                    if cat not in rec["categories"]:
                        rec["categories"].append(cat)
                    if cat in ("NEGATE", "DISABLE") and "NEGATOR" not in rec["bridge_tags"]:
                        rec["bridge_tags"].append("NEGATOR")
                    elif cat == "DESTROY" and "DESTROY_TRIGGER" not in rec["bridge_tags"]:
                        rec["bridge_tags"].append("DESTROY_TRIGGER")
                    elif cat in ("SEARCH", "TOHAND") and "DECK_SEARCHER" not in rec["bridge_tags"]:
                        rec["bridge_tags"].append("DECK_SEARCHER")
            rec["effects"].append(eff)

        rec["parse_confidence"] = "override_v1"
        out[key] = rec
    return out


def _run_l1_static(
    pack_dir: Path,
    official_cdb: Path,
) -> Tuple[bool, Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    errors: List[str] = []
    warnings: List[str] = []
    meta_path = pack_dir / "pack_meta.json"
    cdb_path = pack_dir / "cards.cdb"
    meta: Dict[str, Any] = {}
    card_rows: List[Dict[str, Any]] = []

    if not meta_path.is_file():
        errors.append("Missing pack_meta.json")
    else:
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                errors.append("pack_meta.json must be a JSON object")
            else:
                meta = loaded
        except Exception as exc:
            errors.append(f"Invalid pack_meta.json JSON: {exc}")

    allow_override = meta.get("allow_official_override") is True
    raw_whitelist = meta.get("patched_official_ids")
    whitelist_ids: Set[int] = set()
    if raw_whitelist is not None:
        if not isinstance(raw_whitelist, list):
            errors.append("patched_official_ids must be a list of integers")
        else:
            for item in raw_whitelist:
                try:
                    whitelist_ids.add(int(item))
                except Exception:
                    errors.append(f"Invalid card ID in patched_official_ids: {item!r}")

    if not cdb_path.is_file():
        errors.append("Missing cards.cdb")
    else:
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = _open_sqlite_ro(cdb_path)
            tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            for req_tbl in ("datas", "texts"):
                if req_tbl not in tables:
                    errors.append(f"cards.cdb missing required table: {req_tbl}")
            if "datas" in tables and "texts" in tables:
                d_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(datas)").fetchall()}
                t_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(texts)").fetchall()}
                miss_d = sorted(REQUIRED_DATAS_COLS - d_cols)
                miss_t = sorted(REQUIRED_TEXTS_COLS - t_cols)
                if miss_d:
                    errors.append(f"datas table missing columns: {miss_d}")
                if miss_t:
                    errors.append(f"texts table missing columns: {miss_t}")
                if not miss_d and not miss_t:
                    rows = conn.execute(
                        """
                        SELECT d.id, d.type, d.atk, d.def, d.level, d.race, d.attribute, COALESCE(t.name, '')
                        FROM datas d LEFT JOIN texts t ON d.id = t.id
                        ORDER BY d.id ASC
                        """
                    ).fetchall()
                    if not rows:
                        errors.append("cards.cdb contains 0 card rows in datas")
                    official_ids = load_official_card_ids(official_cdb)
                    colliding_denied: List[int] = []
                    colliding_allowed: List[int] = []
                    for r in rows:
                        cid, ctype, atk, defense, level, race, attr, name = r
                        cid_i = int(cid)
                        ctype_i = int(ctype or 0)
                        atk_i = int(atk or 0)
                        def_i = int(defense or 0)
                        if cid_i <= 0:
                            errors.append(f"Invalid card id <= 0: {cid_i}")
                        if ctype_i <= 0 or (ctype_i & ~VALID_TYPE_MASK) != 0:
                            errors.append(f"Invalid type bitmask for card {cid_i}: 0x{ctype_i:x}")
                        if atk_i < -2 or def_i < -2:
                            errors.append(f"Invalid atk/def for card {cid_i}: atk={atk_i}, def={def_i}")
                        if cid_i in official_ids:
                            if allow_override and cid_i in whitelist_ids:
                                colliding_allowed.append(cid_i)
                            else:
                                colliding_denied.append(cid_i)
                        card_rows.append({
                            "id": cid_i,
                            "type": ctype_i,
                            "atk": atk_i,
                            "def": def_i,
                            "level": int(level or 0),
                            "name": str(name or ""),
                        })
                    if colliding_denied:
                        errors.append(
                            f"OFFICIAL_ID_COLLISION_DENIED: {colliding_denied} "
                            "(requires allow_official_override=true and explicit patched_official_ids whitelist)"
                        )
                    if colliding_allowed:
                        warnings.append(f"OFFICIAL_OVERRIDE_ALLOWED: {colliding_allowed}")
        except sqlite3.Error as exc:
            errors.append(f"SQLite validation error on cards.cdb: {exc}")
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    ovr_path = pack_dir / "ir_override.json"
    if ovr_path.is_file():
        ovr_ok, ovr_errs, _ = _validate_ir_override(ovr_path)
        if not ovr_ok:
            errors.extend(ovr_errs)

    report = {
        "ok": len(errors) == 0,
        "card_count": len(card_rows),
        "card_ids": [c["id"] for c in card_rows],
        "allow_official_override": allow_override,
        "patched_official_ids": sorted(whitelist_ids),
        "errors": errors,
        "warnings": warnings,
    }
    return report["ok"], report, meta, card_rows


def _run_l4_ir(
    pack_dir: Path,
    card_rows: List[Dict[str, Any]],
) -> Tuple[bool, Dict[str, Any], Dict[str, Dict[str, Any]]]:
    errors: List[str] = []
    warnings: List[str] = []
    cdb_path = pack_dir / "cards.cdb"
    script_dir = pack_dir / "script"
    target_ids = {int(c["id"]) for c in card_rows}
    records: Dict[str, Dict[str, Any]] = {}
    try:
        records = expansion_sync._build_incremental_ir_records(
            cdb_path,
            script_dir,
            target_ids,
            fallback_script_dir=DEFAULT_OFFICIAL_SCRIPTS,
        )
    except Exception as exc:
        errors.append(f"Incremental Card-IR compilation failed: {exc}")
        return False, {"ok": False, "errors": errors, "warnings": warnings, "compiled_count": 0}, {}

    ovr_path = pack_dir / "ir_override.json"
    override_applied = False
    if ovr_path.is_file():
        ovr_ok, ovr_errs, ovr_doc = _validate_ir_override(ovr_path)
        if not ovr_ok or ovr_doc is None:
            errors.extend(ovr_errs)
        else:
            records = _apply_ir_override_dict(records, ovr_doc)
            override_applied = True

    for c in card_rows:
        cid = int(c["id"])
        ctype = int(c["type"])
        is_effect_like = (ctype & TYPE_TOKEN) == 0 and (
            ((ctype & TYPE_MONSTER) != 0 and (ctype & TYPE_NORMAL) == 0)
            or (ctype & TYPE_MONSTER) == 0
        )
        if not is_effect_like:
            continue
        lp = script_dir / f"c{cid}.lua"
        if not lp.is_file():
            continue
        lua_text = lp.read_text(encoding="utf-8", errors="ignore")
        reg_count = len(re.findall(r"\b(?:RegisterEffect|CreateEffect)\s*\(", lua_text))
        rec = records.get(str(cid), {})
        has_any_ir = bool(rec.get("categories") or rec.get("effects") or rec.get("effect_types"))
        if reg_count >= 2 and not has_any_ir:
            warnings.append(f"IR_SPARSE_WARNING: card {cid} registers effects in Lua but static IR is empty")

    return (
        len(errors) == 0,
        {
            "ok": len(errors) == 0,
            "compiled_count": len(records),
            "override_applied": override_applied,
            "errors": errors,
            "warnings": warnings,
        },
        records,
    )


def verify_diy_pack(
    pack_name: str,
    diy_root: Path = DEFAULT_DIY_ROOT,
    harness_path: Path = DEFAULT_HARNESS,
    official_cdb: Path = DEFAULT_OFFICIAL_CDB,
    ir_path: Path = DEFAULT_OFFICIAL_IR,
    timeout_s: float = 15.0,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    clean_name = validate_pack_name(pack_name)
    zones = ensure_diy_dirs(Path(diy_root))
    staging_dir = zones["staging"] / clean_name
    verified_dir = zones["verified"] / clean_name
    quarantine_dir = zones["quarantine"] / clean_name

    if not staging_dir.is_dir():
        return {
            "ok": False,
            "pack": clean_name,
            "status": "missing_staging",
            "error": f"Staging pack not found: {staging_dir}",
        }

    # L1 static validation + official ID default-deny check
    l1_ok, l1_rep, meta, card_rows = _run_l1_static(staging_dir, Path(official_cdb))
    l2_rep: Dict[str, Any] = {"ok": False, "skipped": True, "errors": []}
    l3_rep: Dict[str, Any] = {"ok": False, "skipped": True, "errors": []}
    l4_rep: Dict[str, Any] = {"ok": False, "skipped": True, "errors": [], "warnings": []}
    l5_rep: Dict[str, Any] = {"ok": False, "skipped": True, "errors": []}
    ir_delta: Dict[str, Dict[str, Any]] = {}

    if l1_ok:
        # L4 Card-IR incremental compile (compile before subprocess so ir_delta can also be verified)
        l4_ok, l4_rep, ir_delta = _run_l4_ir(staging_dir, card_rows)
        if l4_ok and ir_delta:
            _write_json_atomic(staging_dir / "ir_delta.json", ir_delta)

        # L2 + L3 + L5 isolated child process with hard timeout
        harness = Path(harness_path)
        if not harness.is_file():
            l2_rep = {"ok": False, "errors": [f"Harness binary not found: {harness}"]}
            l3_rep = {"ok": False, "errors": ["Skipped: harness missing"]}
            l5_rep = {"ok": False, "errors": ["Skipped: harness missing"]}
        else:
            def _cli_path(p: Path) -> str:
                try:
                    return p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
                except Exception:
                    return str(p)

            cmd = [
                str(harness),
                "--verify-diy-pack",
                _cli_path(staging_dir),
                "--cdb",
                _cli_path(Path(official_cdb)),
                "--ir-path",
                _cli_path(Path(ir_path)),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=max(1.0, float(timeout_s)),
                    check=False,
                )
                stdout_str = (proc.stdout or "").strip()
                stderr_tail = (proc.stderr or "")[-1200:]
                parsed: Optional[Dict[str, Any]] = None
                if stdout_str:
                    for line in reversed(stdout_str.splitlines()):
                        line = line.strip()
                        if line.startswith("{") and line.endswith("}"):
                            try:
                                parsed = json.loads(line)
                                break
                            except Exception:
                                continue
                if parsed is None:
                    msg = f"Harness exited rc={proc.returncode} without valid JSON. stderr={stderr_tail}"
                    l2_rep = {"ok": False, "errors": [msg]}
                    l3_rep = {"ok": False, "errors": [msg]}
                    l5_rep = {"ok": False, "errors": [msg]}
                else:
                    l2_rep = dict(parsed.get("l2") or {"ok": False, "errors": ["missing l2"]})
                    l3_rep = dict(parsed.get("l3") or {"ok": False, "errors": ["missing l3"]})
                    l5_rep = dict(parsed.get("l5") or {"ok": False, "errors": ["missing l5"]})
                    if proc.returncode != 0 and l2_rep.get("ok") and l3_rep.get("ok") and l5_rep.get("ok"):
                        l2_rep["ok"] = False
                        l2_rep.setdefault("errors", []).append(f"Non-zero harness exit rc={proc.returncode}")
            except subprocess.TimeoutExpired:
                msg = f"HARD_TIMEOUT_KILLED: sandbox subprocess exceeded {timeout_s:.1f}s (possible Lua infinite loop)"
                l2_rep = {"ok": False, "timeout": True, "errors": [msg]}
                l3_rep = {"ok": False, "timeout": True, "errors": [msg]}
                l5_rep = {"ok": False, "timeout": True, "errors": [msg]}
            except Exception as exc:
                msg = f"Sandbox subprocess error: {exc}"
                l2_rep = {"ok": False, "errors": [msg]}
                l3_rep = {"ok": False, "errors": [msg]}
                l5_rep = {"ok": False, "errors": [msg]}

    all_warnings: List[str] = list(l1_rep.get("warnings") or []) + list(l4_rep.get("warnings") or [])
    all_ok = bool(l1_ok and l2_rep.get("ok") and l3_rep.get("ok") and l4_rep.get("ok") and l5_rep.get("ok"))
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    report: Dict[str, Any] = {
        "ok": all_ok,
        "pack": clean_name,
        "sandbox_version": SANDBOX_VERSION,
        "verified_at": _now_iso(),
        "elapsed_ms": elapsed_ms,
        "allow_official_override": bool(meta.get("allow_official_override") is True),
        "patched_official_ids": list(l1_rep.get("patched_official_ids") or []),
        "card_ids": list(l1_rep.get("card_ids") or []),
        "warnings": all_warnings,
        "stages": {
            "l1": l1_rep,
            "l2": l2_rep,
            "l3": l3_rep,
            "l4": l4_rep,
            "l5": l5_rep,
        },
    }

    if all_ok:
        sha = _compute_pack_sha256(staging_dir)
        manifest = {
            "schema_version": 1,
            "pack": clean_name,
            "sandbox_version": SANDBOX_VERSION,
            "verified_at": report["verified_at"],
            "sha256": sha,
            "allow_official_override": report["allow_official_override"],
            "patched_official_ids": report["patched_official_ids"],
            "card_ids": report["card_ids"],
            "warnings": all_warnings,
            "ir_delta_count": len(ir_delta),
        }
        _write_json_atomic(staging_dir / "ir_delta.json", ir_delta)
        _write_json_atomic(staging_dir / "manifest.json", manifest)
        _write_json_atomic(staging_dir / "verify_report.json", report)
        _atomic_move_dir(staging_dir, verified_dir)
        report["status"] = "verified"
        report["destination"] = str(verified_dir)
        report["manifest"] = manifest
    else:
        tmp_delta = staging_dir / "ir_delta.json"
        if tmp_delta.exists():
            try:
                tmp_delta.unlink()
            except OSError:
                pass
        _write_json_atomic(staging_dir / "verify_report.json", report)
        _atomic_move_dir(staging_dir, quarantine_dir)
        report["status"] = "quarantined"
        report["destination"] = str(quarantine_dir)

    return report


def list_diy_packs(diy_root: Path = DEFAULT_DIY_ROOT) -> Dict[str, Any]:
    zones = ensure_diy_dirs(Path(diy_root))
    result: Dict[str, Any] = {
        "diy_root": str(zones["root"]),
        "staging": [],
        "verified": [],
        "quarantine": [],
    }
    for zone_name in ("staging", "verified", "quarantine"):
        zdir = zones[zone_name]
        items: List[Dict[str, Any]] = []
        for entry in sorted(zdir.iterdir(), key=lambda x: x.name.lower()):
            if not entry.is_dir():
                continue
            item: Dict[str, Any] = {
                "pack": entry.name,
                "zone": zone_name,
                "has_cdb": (entry / "cards.cdb").is_file(),
                "has_scripts": (entry / "script").is_dir(),
                "has_ir_override": (entry / "ir_override.json").is_file(),
                "has_ir_delta": (entry / "ir_delta.json").is_file(),
            }
            for jf, key in (("pack_meta.json", "meta"), ("manifest.json", "manifest"), ("verify_report.json", "report")):
                jp = entry / jf
                if jp.is_file():
                    try:
                        item[key] = json.loads(jp.read_text(encoding="utf-8"))
                    except Exception:
                        item[key] = {"error": f"Failed to parse {jf}"}
            items.append(item)
        result[zone_name] = items
    return result


def resolve_verified_diy_overlay(
    diy_packs_arg: str,
    diy_root: Path = DEFAULT_DIY_ROOT,
) -> Dict[str, Any]:
    raw = (diy_packs_arg or "").strip()
    if not raw:
        return {
            "pack_names": [],
            "overlay_cdbs": [],
            "extra_script_dirs": [],
            "ir_delta_files": [],
            "ir_override_files": [],
            "diy_patched": False,
        }
    verified_dir = Path(diy_root) / "verified"
    if not verified_dir.is_dir():
        raise FileNotFoundError(f"DIY verified dir not found: {verified_dir}")
    if raw == "all":
        names = sorted(
            e.name for e in verified_dir.iterdir()
            if e.is_dir() and (e / "cards.cdb").is_file()
        )
    else:
        names = [validate_pack_name(p) for p in raw.split(",") if p.strip()]

    out: Dict[str, Any] = {
        "pack_names": [],
        "overlay_cdbs": [],
        "extra_script_dirs": [],
        "ir_delta_files": [],
        "ir_override_files": [],
        "diy_patched": False,
    }
    for name in names:
        pdir = verified_dir / name
        cdb = pdir / "cards.cdb"
        if not cdb.is_file():
            raise FileNotFoundError(f"Verified DIY pack missing cards.cdb: {pdir}")
        out["pack_names"].append(name)
        out["overlay_cdbs"].append(str(cdb))
        scr = pdir / "script"
        if scr.is_dir():
            out["extra_script_dirs"].append(str(scr))
        if (pdir / "ir_delta.json").is_file():
            out["ir_delta_files"].append(str(pdir / "ir_delta.json"))
        if (pdir / "ir_override.json").is_file():
            out["ir_override_files"].append(str(pdir / "ir_override.json"))
        mp = pdir / "pack_meta.json"
        if mp.is_file():
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
                if isinstance(meta, dict) and meta.get("allow_official_override") is True:
                    out["diy_patched"] = True
            except Exception:
                pass
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="M18 DIY card pack L1-L5 headless sandbox validator")
    parser.add_argument("--verify", type=str, default="", help="Verify a pack inside data/diy/staging/<pack>")
    parser.add_argument("--list", action="store_true", help="List staging / verified / quarantine packs")
    parser.add_argument("--diy-root", type=str, default=str(DEFAULT_DIY_ROOT))
    parser.add_argument("--harness", type=str, default=str(DEFAULT_HARNESS))
    parser.add_argument("--official-cdb", type=str, default=str(DEFAULT_OFFICIAL_CDB))
    parser.add_argument("--ir-path", type=str, default=str(DEFAULT_OFFICIAL_IR))
    parser.add_argument("--timeout", type=float, default=15.0)
    args = parser.parse_args(argv)

    diy_root = Path(args.diy_root)
    ensure_diy_dirs(diy_root)

    if args.verify:
        rep = verify_diy_pack(
            pack_name=args.verify,
            diy_root=diy_root,
            harness_path=Path(args.harness),
            official_cdb=Path(args.official_cdb),
            ir_path=Path(args.ir_path),
            timeout_s=args.timeout,
        )
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0 if rep.get("ok") else 1

    if args.list:
        print(json.dumps(list_diy_packs(diy_root), ensure_ascii=False, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
