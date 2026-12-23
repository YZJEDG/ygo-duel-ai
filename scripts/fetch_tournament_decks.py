#!/usr/bin/env python3
"""Fetch real 2025-2026 OCG tournament meta decks, repair to latest OCG banlist,
run 4-layer + cross-deck zero-retry validation, and split into pool/holdout/custom.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import random
import re
import shutil
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from deck_builder import CardIRIndex, load_priors, repair_deck_lists
from deck_manager import Banlist, CardDB, parse_ydk, run_smoke_duel, validate_deck, write_ydk

API_BASE = "https://ygoprodeck.com/api/decks/getDecks.php"

TARGET_ARCHETYPES = [
    "Ryzeal",
    "Maliss",
    "Yummy",
    "Mitsurugi",
    "Dracotail",
    "K9",
    "Killer Tune",
    "Kewl Tune",
    "Elvennotes",
    "Fire King",
    "Branded",
    "Labrynth",
    "Sky Striker",
    "Blue-Eyes",
    "Fiendsmith",
    "Mermail",
    "Primite",
    "White Forest",
    "Tenpai",
    "Voiceless",
    "Yubel",
    "Snake-Eye",
    "Memento",
    "Centur-Ion",
    "Purrely",
    "Vanquish Soul",
    "Rescue-ACE",
    "Crystron",
    "Rikka",
    "Tearlaments",
    "Spright",
    "Runick",
    "Floowandereeze",
    "Traptrix",
    "Salamangreat",
    "Orcust",
    "Lunalight",
    "Shaddoll",
    "Unchained",
    "Swordsoul",
    "Chimera",
    "Exosister",
    "Dragon Link",
    "Mathmech",
    "Odion",
    "Radiant Typhoon",
    "Artmage",
    "Hecahands",
    "Magistus",
]

# Preferred distinct archetypes to consider for holdout blind testing
PREFERRED_HOLDOUT = [
    "Sky Striker",
    "Labrynth",
    "Blue-Eyes",
    "Mermail",
    "Exosister",
    "Salamangreat",
    "Orcust",
    "Traptrix",
    "Centur-Ion",
    "Purrely",
    "Floowandereeze",
    "Unchained",
    "Swordsoul",
    "Chimera",
    "Rikka",
]

RECENT_RE = re.compile(r"(day|week|month|year|hour|minute)s?\s+ago", re.IGNORECASE)


def _is_recent_2025_2026(submit_date: str) -> bool:
    s = (submit_date or "").strip().lower()
    if not s:
        return True
    if "2 years" in s or "3 years" in s or "4 years" in s or "5 years" in s:
        return False
    m = re.search(r"(\d+)\s+year", s)
    if m and int(m.group(1)) > 1:
        return False
    return bool(RECENT_RE.search(s)) or ("2025" in s) or ("2026" in s)


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:40] or "deck"


def _infer_archetype(deck_name: str, query_hint: str = "") -> str:
    dn = (deck_name or "").lower()
    for arch in TARGET_ARCHETYPES:
        if arch.lower() in dn:
            if arch in ("Killer Tune", "Kewl Tune"):
                return "Kewl Tune"
            return arch
    if query_hint:
        return "Kewl Tune" if query_hint in ("Killer Tune", "Kewl Tune") else query_hint
    tokens = re.findall(r"[A-Za-z0-9-]+", deck_name or "")
    return tokens[0] if tokens else "Other"


def _http_get_json(url: str, retries: int = 3, delay_s: float = 0.25) -> list:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ygo-duel-ai/1.0"}
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=18) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data if isinstance(data, list) else []
        except Exception as exc:
            last_err = exc
            time.sleep(delay_s * (2 ** attempt))
    print(f"  [warn] fetch failed ({last_err}): {url}", flush=True)
    return []


def _parse_card_list(raw) -> List[int]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    if not isinstance(raw, list):
        return []
    out: List[int] = []
    for item in raw:
        try:
            out.append(int(item))
        except (TypeError, ValueError):
            continue
    return out


def fetch_raw_candidates(max_per_arch: int = 5, recent_pages: int = 6, sleep_s: float = 0.2) -> List[dict]:
    seen_urls: set[str] = set()
    candidates: List[dict] = []

    def _ingest(items: list, query_hint: str) -> int:
        added = 0
        for d in items:
            purl = str(d.get("pretty_url") or d.get("deck_name") or "")
            if not purl or purl in seen_urls:
                continue
            submit_date = str(d.get("submit_date") or "")
            if not _is_recent_2025_2026(submit_date):
                continue
            main = _parse_card_list(d.get("main_deck"))
            extra = _parse_card_list(d.get("extra_deck"))
            side = _parse_card_list(d.get("side_deck"))
            if len(main) < 35 or len(main) > 65:
                continue
            seen_urls.add(purl)
            candidates.append(
                {
                    "deck_name": str(d.get("deck_name") or "Unknown"),
                    "archetype": _infer_archetype(str(d.get("deck_name") or ""), query_hint),
                    "submit_date": submit_date,
                    "tournament": str(d.get("tournamentName") or ""),
                    "placement": str(d.get("tournamentPlacement") or ""),
                    "pretty_url": purl,
                    "main": main,
                    "extra": extra,
                    "side": side,
                    "source": "ygoprodeck_ocg",
                }
            )
            added += 1
        return added

    # 1. Recent tournament pages
    for page_i in range(recent_pages):
        offset = page_i * 20
        u = f"{API_BASE}?format=Tournament%20Meta%20Decks%20OCG&from=2025-01-01&offset={offset}"
        items = _http_get_json(u)
        n = _ingest(items, "")
        print(f"[fetch] recent offset={offset} raw={len(items)} kept={n}", flush=True)
        time.sleep(sleep_s)

    # 2. Targeted archetype coverage
    arch_counts = collections.Counter(c["archetype"] for c in candidates)
    for arch in TARGET_ARCHETYPES:
        norm = "Kewl Tune" if arch in ("Killer Tune", "Kewl Tune") else arch
        if arch_counts.get(norm, 0) >= max_per_arch:
            continue
        q = urllib.parse.quote(arch)
        u = f"{API_BASE}?format=Tournament%20Meta%20Decks%20OCG&name={q}"
        items = _http_get_json(u)
        n = _ingest(items[: max_per_arch * 2], arch)
        if n:
            arch_counts = collections.Counter(c["archetype"] for c in candidates)
        print(f"[fetch] arch='{arch}' raw={len(items)} added={n}", flush=True)
        time.sleep(sleep_s)

    return candidates


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch and validate real 2025-2026 OCG tournament decks.")
    parser.add_argument("--lflist", default="assets/lflist.conf")
    parser.add_argument("--banlist", default="")
    parser.add_argument("--cdb", default="assets/cards.cdb")
    parser.add_argument("--ir", default="data/card_ir/cards_ir.json")
    parser.add_argument("--scripts", default="third_party/ygopro-scripts")
    parser.add_argument("--harness", default="build/headless_harness.exe")
    parser.add_argument("--pool-dir", default="assets/decks/pool")
    parser.add_argument("--holdout-dir", default="assets/decks/holdout")
    parser.add_argument("--custom-dir", default="assets/decks/custom")
    parser.add_argument("--stats-dir", default="data/deck_stats")
    parser.add_argument("--target-pool", type=int, default=95)
    parser.add_argument("--max-per-arch", type=int, default=3)
    parser.add_argument("--holdout-count", type=int, default=8)
    parser.add_argument("--recent-pages", type=int, default=8)
    parser.add_argument("--cross-stress-games", type=int, default=40)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261275)
    args = parser.parse_args()

    t0 = time.monotonic()
    db = CardDB(args.cdb)
    banlist = Banlist.load(args.lflist, args.banlist or None)
    ir_idx = CardIRIndex(args.ir, db, args.scripts)
    priors = load_priors(Path(args.stats_dir) / "cooccurrence_priors.json")
    harness = Path(args.harness)

    print(f"[banlist] {json.dumps(banlist.summary(), ensure_ascii=False)}", flush=True)
    raw_cands = fetch_raw_candidates(max_per_arch=args.max_per_arch + 1, recent_pages=args.recent_pages)

    # Also include existing fire_king_modern_ht.ydk if present
    fk_existing = Path("assets/decks/fire_king_modern_ht.ydk")
    if fk_existing.exists():
        p = parse_ydk(fk_existing)
        raw_cands.append(
            {
                "deck_name": "Fire King Modern HT (local baseline)",
                "archetype": "Fire King",
                "submit_date": "local",
                "tournament": "ygo-duel-ai baseline",
                "placement": "",
                "pretty_url": "local://fire_king_modern_ht",
                "main": p["main"],
                "extra": p["extra"],
                "side": p["side"],
                "source": "local",
            }
        )

    print(f"[fetch] total raw candidates={len(raw_cands)}", flush=True)

    # Pre-select candidates with archetype diversity cap before smoke harness
    by_arch: Dict[str, List[dict]] = collections.defaultdict(list)
    for c in raw_cands:
        by_arch[c["archetype"]].append(c)

    # Prioritize decks with fewer missing cards / newer entries
    shortlist: List[dict] = []
    rejected: List[dict] = []
    seen_hashes: set[str] = set()

    for arch, lst in sorted(by_arch.items()):
        kept_arch = 0
        # Sort: prefer local/recent, fewer missing CDB/scripts
        def _miss_count(item: dict) -> int:
            all_c = set(item["main"] + item["extra"])
            return sum(1 for cid in all_c if not db.has_card(cid) or not ir_idx.is_playable(cid))

        lst_sorted = sorted(lst, key=_miss_count)
        for item in lst_sorted:
            if kept_arch >= args.max_per_arch + 2:  # allow spare in case smoke fails
                break
            miss = _miss_count(item)
            if miss > 8:
                rejected.append({
                    "deck_name": item["deck_name"],
                    "archetype": arch,
                    "stage": "precheck_missing_assets",
                    "missing_count": miss,
                    "pretty_url": item["pretty_url"],
                })
                continue
            h = hashlib.blake2b(repr((sorted(item["main"]), sorted(item["extra"]))).encode("utf-8"), digest_size=8).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            item["_hash"] = h
            item["_miss_precheck"] = miss
            shortlist.append(item)
            kept_arch += 1

    print(f"[shortlist] {len(shortlist)} candidates across {len(by_arch)} archetypes", flush=True)

    # Repair & static validate into temp dir, then run concurrent smoke harness
    repaired_count = 0
    staged: List[Tuple[dict, Path, dict]] = []
    with tempfile.TemporaryDirectory(prefix="ygo_fetch_") as tmpd:
        tmp_dir = Path(tmpd)
        for idx, item in enumerate(shortlist):
            rng = random.Random(args.seed + idx * 13)
            # First test raw static compliance
            nm, ne, ns = item["main"], item["extra"], item["side"]
            rep_info = {"repaired": False, "removed_count": 0, "added_count": 0}
            raw_ydk = tmp_dir / f"cand_{idx:04d}.ydk"
            write_ydk(raw_ydk, nm, ne, ns, comments=[f"# {item['deck_name']} | {item['tournament']}"])
            static_res = validate_deck(raw_ydk, banlist, db, script_dir=args.scripts, smoke_harness=False)
            if not static_res["ok"]:
                nm, ne, ns, rep_info = repair_deck_lists(nm, ne, ns, banlist, db, ir_idx, priors, rng)
                write_ydk(
                    raw_ydk,
                    nm,
                    ne,
                    ns,
                    comments=[
                        f"# {item['deck_name']} | {item['tournament']} (repaired to {banlist.name})",
                        f"# source={item['pretty_url']}",
                    ],
                )
                static_res = validate_deck(raw_ydk, banlist, db, script_dir=args.scripts, smoke_harness=False)
                if not static_res["ok"]:
                    rejected.append({
                        "deck_name": item["deck_name"],
                        "archetype": item["archetype"],
                        "stage": "static_after_repair",
                        "errors": static_res["fail_layers"],
                        "pretty_url": item["pretty_url"],
                    })
                    continue
                repaired_count += 1
            item["_main_final"] = nm
            item["_extra_final"] = ne
            item["_side_final"] = ns
            item["_repaired"] = rep_info["repaired"]
            item["_repair_removed"] = rep_info["removed_count"]
            item["_repair_added"] = rep_info["added_count"]
            staged.append((item, raw_ydk, rep_info))

        print(f"[smoke] running Layer-4 zero-retry smoke on {len(staged)} candidates (workers={args.workers})...", flush=True)

        def _smoke_one(args_t: Tuple[int, Tuple[dict, Path, dict]]) -> Tuple[dict, Path, dict]:
            i, (item, ydk_p, _) = args_t
            res = validate_deck(
                ydk_p,
                banlist=banlist,
                db=db,
                script_dir=args.scripts,
                smoke_harness=True,
                harness_path=harness,
                smoke_matches=2,
                smoke_seed=args.seed + i * 29,
            )
            return item, ydk_p, res

        passed_items: List[Tuple[dict, dict]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for item, ydk_p, vres in ex.map(_smoke_one, enumerate(staged)):
                if vres["ok"]:
                    passed_items.append((item, vres))
                else:
                    rejected.append({
                        "deck_name": item["deck_name"],
                        "archetype": item["archetype"],
                        "stage": "smoke_harness",
                        "errors": vres["fail_layers"],
                        "detail": vres["errors"][0]["msg"] if vres["errors"] else "",
                        "pretty_url": item["pretty_url"],
                    })

        print(f"[smoke] passed={len(passed_items)}/{len(staged)} rejected={len(staged) - len(passed_items)}", flush=True)

        # Balance pool per archetype & select holdout (distinct archetypes)
        pool_dir = Path(args.pool_dir)
        holdout_dir = Path(args.holdout_dir)
        custom_dir = Path(args.custom_dir)
        for d in (pool_dir, holdout_dir, custom_dir):
            d.mkdir(parents=True, exist_ok=True)
        # Clear old managed decks in pool & holdout only
        for old in list(pool_dir.glob("*.ydk")) + list(holdout_dir.glob("*.ydk")):
            old.unlink(missing_ok=True)

        # Write custom README.txt if missing
        custom_readme = custom_dir / "README.txt"
        if not custom_readme.exists():
            custom_readme.write_text(
                "Drop custom .ydk deck files into this directory.\n"
                "Validate them with:\n"
                "  .\\.venv\\Scripts\\python.exe scripts/deck_manager.py --dir assets/decks/custom --smoke-harness\n",
                encoding="utf-8",
            )

        passed_by_arch: Dict[str, List[Tuple[dict, dict]]] = collections.defaultdict(list)
        for item, vres in passed_items:
            passed_by_arch[item["archetype"]].append((item, vres))

        # Choose holdout archetypes (distinct, non-overlapping with pool)
        holdout_archs: List[str] = []
        for pref in PREFERRED_HOLDOUT:
            if len(holdout_archs) >= args.holdout_count:
                break
            if pref in passed_by_arch:
                holdout_archs.append(pref)
        if len(holdout_archs) < args.holdout_count:
            for arch in sorted(passed_by_arch.keys()):
                if len(holdout_archs) >= args.holdout_count:
                    break
                if arch not in holdout_archs and len(passed_by_arch[arch]) >= 1:
                    holdout_archs.append(arch)

        manifest_decks: List[dict] = []
        written_holdout: List[Path] = []
        written_pool: List[Path] = []

        # Write holdout decks
        for hi, arch in enumerate(holdout_archs):
            item, vres = passed_by_arch[arch][0]
            fname = f"holdout_{hi + 1:02d}_{_slug(arch)}.ydk"
            out_p = holdout_dir / fname
            write_ydk(
                out_p,
                item["_main_final"],
                item["_extra_final"],
                item["_side_final"],
                comments=[
                    f"# {item['deck_name']} | arch={arch} | split=holdout",
                    f"# banlist={banlist.name} | source={item['pretty_url']}",
                ],
            )
            written_holdout.append(out_p)
            manifest_decks.append({
                "file": out_p.as_posix(),
                "split": "holdout",
                "archetype": arch,
                "deck_name": item["deck_name"],
                "submit_date": item["submit_date"],
                "tournament": item["tournament"],
                "pretty_url": item["pretty_url"],
                "repaired": item["_repaired"],
                "repair_removed": item["_repair_removed"],
                "repair_added": item["_repair_added"],
                "main_count": len(item["_main_final"]),
                "extra_count": len(item["_extra_final"]),
                "source": item["source"],
            })

        # Write pool decks (exclude holdout archetypes so holdout is 100% unseen!)
        pool_candidates: List[Tuple[str, dict, dict]] = []
        for arch, lst in sorted(passed_by_arch.items()):
            if arch in holdout_archs:
                continue
            for item, vres in lst[: args.max_per_arch]:
                pool_candidates.append((arch, item, vres))

        # Round-robin pick if exceeding target_pool to keep max archetype diversity
        if len(pool_candidates) > args.target_pool:
            by_a: Dict[str, List[Tuple[str, dict, dict]]] = collections.defaultdict(list)
            for row in pool_candidates:
                by_a[row[0]].append(row)
            picked: List[Tuple[str, dict, dict]] = []
            rnd = 0
            while len(picked) < args.target_pool:
                any_added = False
                for arch in sorted(by_a.keys()):
                    if rnd < len(by_a[arch]) and len(picked) < args.target_pool:
                        picked.append(by_a[arch][rnd])
                        any_added = True
                if not any_added:
                    break
                rnd += 1
            pool_candidates = picked

        arch_seq: Dict[str, int] = collections.Counter()
        for pi, (arch, item, vres) in enumerate(pool_candidates):
            arch_seq[arch] += 1
            fname = f"{_slug(arch)}_{arch_seq[arch]:02d}.ydk"
            out_p = pool_dir / fname
            write_ydk(
                out_p,
                item["_main_final"],
                item["_extra_final"],
                item["_side_final"],
                comments=[
                    f"# {item['deck_name']} | arch={arch} | split=pool",
                    f"# banlist={banlist.name} | source={item['pretty_url']}",
                ],
            )
            written_pool.append(out_p)
            manifest_decks.append({
                "file": out_p.as_posix(),
                "split": "pool",
                "archetype": arch,
                "deck_name": item["deck_name"],
                "submit_date": item["submit_date"],
                "tournament": item["tournament"],
                "pretty_url": item["pretty_url"],
                "repaired": item["_repaired"],
                "repair_removed": item["_repair_removed"],
                "repair_added": item["_repair_added"],
                "main_count": len(item["_main_final"]),
                "extra_count": len(item["_extra_final"]),
                "source": item["source"],
            })

    # Cross-deck heterogeneous zero-retry stress test
    all_validated = written_pool + written_holdout
    cross_rng = random.Random(args.seed + 777)
    cross_results = []
    cross_failures = []
    if len(all_validated) >= 2 and args.cross_stress_games > 0:
        print(f"[cross-stress] running {args.cross_stress_games} heterogeneous cross-deck games...", flush=True)
        match_specs = []
        for gi in range(args.cross_stress_games):
            d0, d1 = cross_rng.sample(all_validated, 2)
            match_specs.append((gi, d0, d1))

        def _cross_one(spec: Tuple[int, Path, Path]) -> Tuple[Path, Path, dict]:
            gi, d0, d1 = spec
            r = run_smoke_duel(
                harness_path=harness,
                deck0=d0,
                deck1=d1,
                matches=1,
                seed=args.seed + 50000 + gi * 37,
                p0_agent="ir_heuristic",
                p1_agent="ir_heuristic",
                timeout_s=60,
            )
            return d0, d1, r

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for d0, d1, r in ex.map(_cross_one, match_specs):
                cross_results.append(r)
                if not r["ok"]:
                    cross_failures.append({
                        "deck0": d0.name,
                        "deck1": d1.name,
                        "reason": r.get("reason"),
                        "last_retry_msg": r.get("last_retry_msg", ""),
                    })

    stats_dir = Path(args.stats_dir)
    stats_dir.mkdir(parents=True, exist_ok=True)
    pool_arch_dist = dict(collections.Counter(d["archetype"] for d in manifest_decks if d["split"] == "pool").most_common())
    holdout_arch_dist = dict(collections.Counter(d["archetype"] for d in manifest_decks if d["split"] == "holdout").most_common())
    manifest = {
        "banlist": banlist.summary(),
        "total_pool": len(written_pool),
        "total_holdout": len(written_holdout),
        "total_repaired": sum(1 for d in manifest_decks if d["repaired"]),
        "pool_archetypes": pool_arch_dist,
        "holdout_archetypes": holdout_arch_dist,
        "decks": manifest_decks,
    }
    (stats_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    reject_by_stage = dict(collections.Counter(r["stage"] for r in rejected))
    report = {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "raw_candidates": len(raw_cands),
        "shortlisted": len(shortlist),
        "repaired_candidates": repaired_count,
        "pool_count": len(written_pool),
        "holdout_count": len(written_holdout),
        "pool_archetype_count": len(pool_arch_dist),
        "holdout_archetype_count": len(holdout_arch_dist),
        "rejected_count": len(rejected),
        "rejected_by_stage": reject_by_stage,
        "rejected_samples": rejected[:40],
        "cross_stress": {
            "games": len(cross_results),
            "passed": sum(1 for r in cross_results if r["ok"]),
            "failed": len(cross_failures),
            "failures": cross_failures[:20],
        },
    }
    (stats_dir / "fetch_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== FETCH SUMMARY ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
