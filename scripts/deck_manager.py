#!/usr/bin/env python3
"""Official OCG banlist loader and 4-layer deck hard validator (Milestone 7.5)."""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import re
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

TYPE_MONSTER = 0x1
TYPE_NORMAL = 0x10
TYPE_EFFECT = 0x20
TYPE_FUSION = 0x40
TYPE_SYNCHRO = 0x2000
TYPE_XYZ = 0x800000
TYPE_PENDULUM = 0x1000000
TYPE_LINK = 0x4000000
EXTRA_MASK = TYPE_FUSION | TYPE_SYNCHRO | TYPE_XYZ | TYPE_LINK

LF_LINE_RE = re.compile(r"^(\d+)\s+([0-3])\b")


def decode_setcodes(val: int) -> List[int]:
    out: List[int] = []
    v = int(val)
    while v > 0:
        sc = v & 0xFFFF
        if sc:
            out.append(sc)
        v >>= 16
    return out


class CardDB:
    """Read-only SQLite wrapper for assets/cards.cdb with alias canonicalization."""

    def __init__(self, cdb_path: Path | str = "assets/cards.cdb") -> None:
        self.cdb_path = Path(cdb_path)
        if not self.cdb_path.exists():
            raise FileNotFoundError(f"cards.cdb not found: {self.cdb_path}")
        self.cards: Dict[int, dict] = {}
        conn = sqlite3.connect(str(self.cdb_path))
        try:
            cur = conn.execute(
                "SELECT d.id, d.ot, d.alias, d.setcode, d.type, d.atk, d.def, d.level, "
                "d.race, d.attribute, d.category, t.name "
                "FROM datas d LEFT JOIN texts t ON d.id = t.id"
            )
            for row in cur.fetchall():
                cid = int(row[0])
                setcode = int(row[3] or 0)
                self.cards[cid] = {
                    "id": cid,
                    "ot": int(row[1] or 0),
                    "alias": int(row[2] or 0),
                    "setcode": setcode,
                    "setcodes": decode_setcodes(setcode),
                    "type": int(row[4] or 0),
                    "atk": int(row[5] or 0),
                    "def": int(row[6] or 0),
                    "level": int(row[7] or 0),
                    "race": int(row[8] or 0),
                    "attribute": int(row[9] or 0),
                    "category": int(row[10] or 0),
                    "name": str(row[11] or ""),
                }
        finally:
            conn.close()

        self._canonical_cache: Dict[int, int] = {}
        self.alias_groups: Dict[int, List[int]] = collections.defaultdict(list)
        for cid in self.cards:
            canon = self.canonical_code(cid)
            self.alias_groups[canon].append(cid)

    def has_card(self, code: int) -> bool:
        return int(code) in self.cards

    def get_card(self, code: int) -> Optional[dict]:
        return self.cards.get(int(code))

    def get_name(self, code: int) -> str:
        c = self.cards.get(int(code))
        return c["name"] if c else ""

    def canonical_code(self, code: int) -> int:
        cid = int(code)
        if cid in self._canonical_cache:
            return self._canonical_cache[cid]
        cur = cid
        seen = {cur}
        while cur in self.cards:
            nxt = int(self.cards[cur]["alias"])
            if nxt == 0 or nxt not in self.cards or nxt in seen:
                break
            seen.add(nxt)
            cur = nxt
        self._canonical_cache[cid] = cur
        return cur

    def is_extra_card(self, code: int) -> bool:
        c = self.cards.get(int(code))
        if not c:
            return False
        return bool(c["type"] & EXTRA_MASK)

    def is_normal_no_effect_monster(self, code: int) -> bool:
        c = self.cards.get(int(code))
        if not c:
            return False
        t = c["type"]
        return bool((t & TYPE_MONSTER) and (t & TYPE_NORMAL) and not (t & (TYPE_EFFECT | TYPE_PENDULUM)))


class Banlist:
    """Official OCG lflist.conf parser with alias-aware limit lookup."""

    def __init__(self, name: str, limits: Dict[int, int], source_path: str = "") -> None:
        self.name = name
        self.limits = dict(limits)
        self.source_path = source_path

    @classmethod
    def load_sections(cls, lflist_path: Path | str) -> Dict[str, Dict[int, int]]:
        path = Path(lflist_path)
        if not path.exists():
            raise FileNotFoundError(f"lflist.conf not found: {path}")
        sections: Dict[str, Dict[int, int]] = {}
        cur_name: Optional[str] = None
        for raw in path.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith("$"):
                continue
            if line.startswith("!"):
                cur_name = line[1:].strip()
                sections.setdefault(cur_name, {})
                continue
            if cur_name is None:
                continue
            m = LF_LINE_RE.match(line)
            if m:
                sections[cur_name][int(m.group(1))] = int(m.group(2))
        return sections

    @classmethod
    def load(cls, lflist_path: Path | str = "assets/lflist.conf", name: Optional[str] = None) -> "Banlist":
        sections = cls.load_sections(lflist_path)
        if not sections:
            raise ValueError(f"No banlist sections found in {lflist_path}")
        if name:
            if name in sections:
                return cls(name=name, limits=sections[name], source_path=str(lflist_path))
            # Allow substring match
            for sec_name, lims in sections.items():
                if name.lower() in sec_name.lower():
                    return cls(name=sec_name, limits=lims, source_path=str(lflist_path))
            raise ValueError(f"Banlist '{name}' not found in {lflist_path}. Available: {list(sections.keys())}")

        # Auto-select latest OCG section
        ocg_names = [k for k in sections.keys() if "OCG" in k.upper()]
        chosen = sorted(ocg_names)[-1] if ocg_names else sorted(sections.keys())[-1]
        return cls(name=chosen, limits=sections[chosen], source_path=str(lflist_path))

    def get_limit(self, code: int, db: Optional[CardDB] = None) -> int:
        cid = int(code)
        if db is None:
            return self.limits.get(cid, 3)
        canon = db.canonical_code(cid)
        lim = min(self.limits.get(cid, 3), self.limits.get(canon, 3))
        for member in db.alias_groups.get(canon, ()):
            if member in self.limits:
                lim = min(lim, self.limits[member])
        return lim

    def summary(self) -> dict:
        counts = collections.Counter(self.limits.values())
        return {
            "name": self.name,
            "source_path": self.source_path,
            "forbidden": counts.get(0, 0),
            "limited": counts.get(1, 0),
            "semi_limited": counts.get(2, 0),
            "total_entries": len(self.limits),
        }


def parse_ydk(ydk_path: Path | str) -> dict:
    path = Path(ydk_path)
    if not path.exists():
        raise FileNotFoundError(f"YDK file not found: {path}")
    main: List[int] = []
    extra: List[int] = []
    side: List[int] = []
    comments: List[str] = []
    section: Optional[str] = None

    for raw in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if low == "#main":
            section = "main"
            continue
        if low == "#extra":
            section = "extra"
            continue
        if low == "!side":
            section = "side"
            continue
        if line.startswith("#") or line.startswith("!"):
            comments.append(line)
            continue
        if line.isdigit():
            cid = int(line)
            if section == "main":
                main.append(cid)
            elif section == "extra":
                extra.append(cid)
            elif section == "side":
                side.append(cid)
    return {"main": main, "extra": extra, "side": side, "comments": comments}


def write_ydk(
    ydk_path: Path | str,
    main: List[int],
    extra: List[int],
    side: Optional[List[int]] = None,
    comments: Optional[List[str]] = None,
) -> Path:
    path = Path(ydk_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    if comments:
        for c in comments:
            txt = c if c.startswith("#") else f"# {c}"
            lines.append(txt)
    else:
        lines.append("#created by ygo-duel-ai")
    lines.append("#main")
    lines.extend(str(int(c)) for c in main)
    lines.append("#extra")
    lines.extend(str(int(c)) for c in extra)
    lines.append("!side")
    if side:
        lines.extend(str(int(c)) for c in side)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _has_script(code: int, db: CardDB, script_dir: Path) -> bool:
    if db.is_normal_no_effect_monster(code):
        return True
    if (script_dir / f"c{code}.lua").exists():
        return True
    canon = db.canonical_code(code)
    if canon != code and (script_dir / f"c{canon}.lua").exists():
        return True
    return False


def _worker_env() -> dict:
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    return env


def run_smoke_duel(
    harness_path: Path,
    deck0: Path,
    deck1: Path,
    matches: int = 2,
    seed: int = 20261260,
    p0_agent: str = "ir_heuristic",
    p1_agent: str = "random",
    timeout_s: int = 60,
) -> dict:
    cmd = [
        str(harness_path),
        "--matches", str(matches),
        "--seed", str(seed),
        "--deck0", str(deck0),
        "--deck1", str(deck1),
        "--p0-agent", p0_agent,
        "--p1-agent", p1_agent,
    ]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=_worker_env(),
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "reason": "timeout",
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
    elapsed_s = round(time.monotonic() - t0, 2)
    if proc.returncode != 0:
        return {
            "ok": False,
            "reason": f"exit_code_{proc.returncode}",
            "stderr": proc.stderr.strip()[-400:],
            "elapsed_s": elapsed_s,
        }
    try:
        data = json.loads(proc.stdout.strip())
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "reason": f"bad_json:{exc}",
            "elapsed_s": elapsed_s,
        }
    retries = int(data.get("retry_count", -1))
    script_err = int(data.get("script_errors", -1))
    fow = int(data.get("fog_of_war_violations", -1))
    ok = (retries == 0 and script_err == 0 and fow == 0)
    return {
        "ok": ok,
        "retry_count": retries,
        "script_errors": script_err,
        "fog_of_war_violations": fow,
        "draws_or_unresolved": int(data.get("draws_or_unresolved", 0)),
        "last_retry_msg": str(data.get("last_retry_msg", "")),
        "avg_turns": data.get("avg_turns", 0.0),
        "avg_decisions": data.get("avg_decisions", 0.0),
        "elapsed_s": elapsed_s,
        "reason": "ok" if ok else (
            "retry" if retries != 0 else ("script_error" if script_err != 0 else "fow_violation")
        ),
    }


def validate_deck(
    ydk_path: Path | str,
    banlist: Banlist,
    db: CardDB,
    script_dir: Path | str = "third_party/ygopro-scripts",
    check_side: bool = False,
    smoke_harness: bool = False,
    harness_path: Path | str = "build/headless_harness.exe",
    smoke_matches: int = 2,
    smoke_seed: int = 20261260,
) -> dict:
    path = Path(ydk_path)
    sdir = Path(script_dir)
    deck = parse_ydk(path)
    main = deck["main"]
    extra = deck["extra"]
    side = deck["side"]

    errors: List[dict] = []

    # Layer 1: Deck counts and zone placement
    if not (40 <= len(main) <= 60):
        errors.append({"layer": "count", "msg": f"main_size={len(main)} (must be 40..60)"})
    if not (0 <= len(extra) <= 15):
        errors.append({"layer": "count", "msg": f"extra_size={len(extra)} (must be 0..15)"})
    if not (0 <= len(side) <= 15):
        errors.append({"layer": "count", "msg": f"side_size={len(side)} (must be 0..15)"})

    wrong_main = [c for c in main if db.has_card(c) and db.is_extra_card(c)]
    wrong_extra = [c for c in extra if db.has_card(c) and not db.is_extra_card(c)]
    if wrong_main:
        errors.append({"layer": "zone", "msg": f"extra cards in main: {sorted(set(wrong_main))[:10]}"})
    if wrong_extra:
        errors.append({"layer": "zone", "msg": f"main cards in extra: {sorted(set(wrong_extra))[:10]}"})

    # Layer 2: Banlist compliance with alias canonicalization
    pool_cards = main + extra + (side if check_side else [])
    canon_counts: Dict[int, int] = collections.Counter()
    for cid in pool_cards:
        canon_counts[db.canonical_code(cid)] += 1

    banlist_violations: List[dict] = []
    for canon, cnt in sorted(canon_counts.items()):
        lim = banlist.get_limit(canon, db)
        if cnt > lim:
            banlist_violations.append({
                "code": canon,
                "name": db.get_name(canon),
                "count": cnt,
                "limit": lim,
            })
    if banlist_violations:
        errors.append({
            "layer": "banlist",
            "msg": f"{len(banlist_violations)} banlist violation(s)",
            "details": banlist_violations[:10],
        })

    # Layer 3: Asset completeness (CDB + Lua scripts)
    all_unique = sorted(set(main + extra + (side if check_side else [])))
    missing_cdb = [c for c in all_unique if not db.has_card(c)]
    missing_lua = [c for c in all_unique if db.has_card(c) and not _has_script(c, db, sdir)]
    if missing_cdb:
        errors.append({"layer": "cdb", "msg": f"missing in cards.cdb: {missing_cdb[:10]}", "details": missing_cdb})
    if missing_lua:
        errors.append({
            "layer": "script",
            "msg": f"missing lua scripts: {missing_lua[:10]}",
            "details": [{"code": c, "name": db.get_name(c)} for c in missing_lua],
        })

    # Layer 4: Live harness zero-retry smoke (only if static layers passed)
    smoke_result = None
    if smoke_harness and not errors:
        smoke_result = run_smoke_duel(
            harness_path=Path(harness_path),
            deck0=path,
            deck1=path,
            matches=smoke_matches,
            seed=smoke_seed,
            p0_agent="ir_heuristic",
            p1_agent="random",
        )
        if not smoke_result["ok"]:
            errors.append({
                "layer": "smoke",
                "msg": f"smoke failed: {smoke_result.get('reason')} {smoke_result.get('last_retry_msg', '')}".strip(),
                "details": smoke_result,
            })

    return {
        "deck": str(path),
        "ok": len(errors) == 0,
        "banlist": banlist.name,
        "main_count": len(main),
        "extra_count": len(extra),
        "side_count": len(side),
        "errors": errors,
        "fail_layers": sorted(set(e["layer"] for e in errors)),
        "smoke": smoke_result,
    }


def validate_directory(
    deck_dir: Path | str,
    banlist: Banlist,
    db: CardDB,
    script_dir: Path | str = "third_party/ygopro-scripts",
    check_side: bool = False,
    smoke_harness: bool = False,
    harness_path: Path | str = "build/headless_harness.exe",
    smoke_matches: int = 2,
    workers: int = 4,
) -> dict:
    paths = sorted(Path(deck_dir).glob("*.ydk"))
    results: List[dict] = []
    if not paths:
        return {
            "dir": str(deck_dir),
            "banlist": banlist.name,
            "total": 0,
            "passed": 0,
            "failed": 0,
            "fail_reason_counts": {},
            "results": [],
        }

    def _one(idx_p: Tuple[int, Path]) -> dict:
        idx, p = idx_p
        return validate_deck(
            ydk_path=p,
            banlist=banlist,
            db=db,
            script_dir=script_dir,
            check_side=check_side,
            smoke_harness=smoke_harness,
            harness_path=harness_path,
            smoke_matches=smoke_matches,
            smoke_seed=20261260 + idx * 17,
        )

    if smoke_harness and workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_one, enumerate(paths)))
    else:
        results = [_one((i, p)) for i, p in enumerate(paths)]

    fail_reasons: Dict[str, int] = collections.Counter()
    passed = 0
    for r in results:
        if r["ok"]:
            passed += 1
        else:
            for layer in r["fail_layers"]:
                fail_reasons[layer] += 1

    return {
        "dir": str(deck_dir),
        "banlist": banlist.name,
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "fail_reason_counts": dict(fail_reasons),
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="OCG banlist loader and 4-layer deck validator.")
    parser.add_argument("--deck", type=str, default="", help="Single .ydk file to validate")
    parser.add_argument("--dir", type=str, default="", help="Directory of .ydk files to validate")
    parser.add_argument("--lflist", type=str, default="assets/lflist.conf")
    parser.add_argument("--banlist", type=str, default="", help="Specific section name (default: latest OCG)")
    parser.add_argument("--cdb", type=str, default="assets/cards.cdb")
    parser.add_argument("--scripts", type=str, default="third_party/ygopro-scripts")
    parser.add_argument("--harness", type=str, default="build/headless_harness.exe")
    parser.add_argument("--check-side", action="store_true")
    parser.add_argument("--smoke-harness", action="store_true")
    parser.add_argument("--smoke-matches", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-summary", type=str, default="")
    parser.add_argument("--show-banlist", action="store_true")
    args = parser.parse_args()

    db = CardDB(args.cdb)
    banlist = Banlist.load(args.lflist, args.banlist or None)

    if args.show_banlist:
        print(json.dumps(banlist.summary(), ensure_ascii=False, indent=2))
        if not args.deck and not args.dir:
            return 0

    if not args.deck and not args.dir:
        parser.error("Provide --deck, --dir, or --show-banlist.")

    if args.deck:
        res = validate_deck(
            ydk_path=args.deck,
            banlist=banlist,
            db=db,
            script_dir=args.scripts,
            check_side=args.check_side,
            smoke_harness=args.smoke_harness,
            harness_path=args.harness,
            smoke_matches=args.smoke_matches,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        if args.out_summary:
            out_p = Path(args.out_summary)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0 if res["ok"] else 1

    summary = validate_directory(
        deck_dir=args.dir,
        banlist=banlist,
        db=db,
        script_dir=args.scripts,
        check_side=args.check_side,
        smoke_harness=args.smoke_harness,
        harness_path=args.harness,
        smoke_matches=args.smoke_matches,
        workers=args.workers,
    )
    if args.out_summary:
        out_p = Path(args.out_summary)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    compact = {k: v for k, v in summary.items() if k != "results"}
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
