#!/usr/bin/env python3
"""Synthesize clean T1-T4 winning combo textbook CSR shards (pure +1/-1 discounted z, FoW-safe)."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

from train_pv_smoke import (
    ACTION_DIM,
    ENTITY_DIM,
    GLOBAL_DIM_V2,
    HISTORY_DIM,
    _normalize_global_vec,
    _normalize_history_arr,
    _validate_and_summarize_csr,
)

PRIORITY_POOL_KEYWORDS = (
    "maliss",
    "dragon_link",
    "mathmech",
    "fiendsmith",
    "branded",
    "centur_ion",
    "memento",
    "mitsurugi",
    "lunalight",
    "fire_king",
    "ryzeal",
    "tenpai",
    "yubel",
    "purrely",
    "chimera",
    "crystron",
    "atlantean",
    "k9",
)


def _fnv1a_64(text: str) -> int:
    h = 14695981039346656037
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def _worker_env() -> dict:
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("ORT_DISABLE_ALL_SPIN", "1")
    return env


def _parse_harness_json(stdout: str, label: str) -> dict:
    text = stdout.strip()
    idx = text.rfind("\n{")
    raw = text[idx + 1 :] if idx >= 0 else text
    if not raw.startswith("{"):
        raise RuntimeError(f"[{label}] No JSON object found in stdout tail: {text[-400:]}")
    return json.loads(raw)


def _select_decks(deck_dirs: List[str], max_decks: int) -> List[Path]:
    found: List[Path] = []
    seen: Set[Path] = set()

    for d_str in deck_dirs:
        d = Path(d_str)
        if not d.exists():
            continue
        ydks = sorted(d.glob("*.ydk"))
        if "m8_stress" in d_str.replace("\\", "/"):
            ordered = ydks
        else:
            preferred = []
            others = []
            for p in ydks:
                name_l = p.stem.lower()
                if any(k in name_l for k in PRIORITY_POOL_KEYWORDS) and name_l.endswith("_01"):
                    preferred.append(p)
                elif any(k in name_l for k in PRIORITY_POOL_KEYWORDS):
                    others.append(p)
            ordered = preferred + others + [p for p in ydks if p not in preferred and p not in others]

        for p in ordered:
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(p)

    if max_decks > 0 and len(found) > max_decks:
        return found[:max_decks]
    return found


def _build_batch_plan(
    decks: List[Path],
    matches_per_pair: int,
    seed_base: int,
    use_neural_search: bool,
    rng: random.Random,
) -> List[dict]:
    plan: List[dict] = []
    batch_id = 0
    for idx, d0 in enumerate(decks):
        opp = decks[(idx + 1) % len(decks)]
        # Fast, high-tactical-quality heuristic pair
        h_matches = max(1, (matches_per_pair * 3) // 4) if use_neural_search else matches_per_pair
        plan.append(
            {
                "label": f"heur_{d0.stem}_vs_{opp.stem}",
                "deck0": d0,
                "deck1": opp,
                "p0_agent": "ir_heuristic",
                "p1_agent": "ir_heuristic",
                "matches": h_matches,
                "seed": seed_base + batch_id * 1009,
            }
        )
        batch_id += 1

        # Optional neural_search vs ir_heuristic pair for policy-guided combo lines + M9.5 telemetry
        if use_neural_search:
            ns_matches = max(1, matches_per_pair - h_matches)
            opp2 = decks[(idx + 3) % len(decks)] if len(decks) > 3 else opp
            plan.append(
                {
                    "label": f"ns_{d0.stem}_vs_{opp2.stem}",
                    "deck0": d0,
                    "deck1": opp2,
                    "p0_agent": "neural_search",
                    "p1_agent": "ir_heuristic",
                    "matches": ns_matches,
                    "seed": seed_base + batch_id * 1009,
                }
            )
            batch_id += 1
    rng.shuffle(plan)
    return plan


def _run_batch(
    job: dict,
    harness: Path,
    model: Path,
    search_budget: int,
    search_max_ms: float,
    gamma: float,
    tmp_dir: Path,
) -> dict:
    out_jsonl = tmp_dir / f"{job['label']}_{job['seed']}.jsonl"
    deck0_str = str(job["deck0"])
    deck1_str = str(job["deck1"])
    cmd = [
        str(harness),
        "--matches", str(job["matches"]),
        "--swap-seats",
        "--seed", str(job["seed"]),
        "--deck0", deck0_str,
        "--deck1", deck1_str,
        "--p0-agent", job["p0_agent"],
        "--p1-agent", job["p1_agent"],
        "--gamma", f"{gamma:.6f}",
        "--dump-dataset", str(out_jsonl),
    ]
    if job["p0_agent"] == "neural_search":
        cmd.extend(
            [
                "--p0-onnx-model", str(model),
                "--search-budget", str(search_budget),
                "--search-max-ms", f"{search_max_ms:.2f}",
            ]
        )

    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_worker_env(),
    )
    wall_s = round(time.monotonic() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"[{job['label']}] rc={proc.returncode}: {proc.stderr.strip()[-600:]}")

    res = _parse_harness_json(proc.stdout, job["label"])
    script_err = int(res.get("script_errors", 0))
    retry_cnt = int(res.get("retry_count", 0))
    fow_viol = int(res.get("fog_of_war_violations", 0))
    if script_err != 0 or retry_cnt != 0 or fow_viol != 0:
        raise RuntimeError(
            f"[{job['label']}] Hard invariant violation: "
            f"script_errors={script_err} retry_count={retry_cnt} fow={fow_viol}"
        )

    # Reconstruct exact match_id mapping from main.cpp FNV-1a formula
    match_meta: Dict[int, dict] = {}
    for rec in res.get("game_records", []):
        winner_agent = int(rec.get("winner_agent", -1))
        if winner_agent not in (0, 1):
            continue
        if (
            int(rec.get("script_errors", 0)) != 0
            or int(rec.get("retry_count", 0)) != 0
            or int(rec.get("fog_of_war_violations", 0)) != 0
        ):
            continue
        match_idx = int(rec.get("match_idx", 0))
        swapped = int(rec.get("first_agent", 0)) == 1
        base_seed = int(job["seed"]) + match_idx
        match_key = (
            f"{base_seed}:{'1' if swapped else '0'}:"
            f"{job['p0_agent']}:{job['p1_agent']}:{deck0_str}:{deck1_str}"
        )
        mid = _fnv1a_64(match_key)
        winner_deck = deck0_str if winner_agent == 0 else deck1_str
        match_meta[mid] = {
            "match_id": mid,
            "turns": int(rec.get("turns", 999)),
            "decisions": int(rec.get("decisions", 9999)),
            "loop_breaks": int(rec.get("loop_breaks", 0)),
            "winner_agent": winner_agent,
            "winner_deck": winner_deck,
            "p0_agent": job["p0_agent"],
            "p1_agent": job["p1_agent"],
            "deck0": deck0_str,
            "deck1": deck1_str,
            "batch_label": job["label"],
        }

    return {
        "label": job["label"],
        "jsonl": out_jsonl,
        "match_meta": match_meta,
        "games": int(res.get("total_games", 0)),
        "draws": int(res.get("draws_or_unresolved", 0)),
        "tt_hits": int(res.get("tt_hits", 0)),
        "folded_actions": int(res.get("folded_actions", 0)),
        "elided_searches": int(res.get("elided_searches", 0)),
        "leaf_evals": int(res.get("leaf_evals", 0)),
        "search_calls": int(res.get("search_calls", 0)),
        "wall_s": wall_s,
    }


def _pack_selected_csr(
    batch_results: List[dict],
    selected_mids_by_file: Dict[Path, Set[int]],
    out_npz: Path,
    winner_only: bool,
) -> Tuple[dict, dict]:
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
    skipped_nonfinite = 0
    matched_games: Set[int] = set()

    for br in batch_results:
        jpath: Path = br["jsonl"]
        keep_mids = selected_mids_by_file.get(jpath, set())
        if not keep_mids or not jpath.exists():
            continue
        with jpath.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                mid = int(row["match_id"])
                if mid not in keep_mids:
                    continue
                z = float(row["z"])
                if winner_only and z <= 0.0:
                    continue
                g = _normalize_global_vec(row["global"])
                raw_e = row["entities"]
                raw_a = row["actions"]
                e = (
                    np.asarray(raw_e, dtype=np.float32)
                    if len(raw_e) > 0
                    else np.zeros((0, ENTITY_DIM), dtype=np.float32)
                )
                a = np.asarray(raw_a, dtype=np.float32)
                h = _normalize_history_arr(row.get("history"))
                aidx = int(row["action_idx"])
                if a.ndim != 2 or a.shape[0] <= 0 or aidx < 0 or aidx >= a.shape[0]:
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

                g_list.append(g)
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
                matched_games.add(mid)

    if not g_list:
        raise RuntimeError("No valid textbook samples passed filtering.")

    csr = {
        "globals": np.stack(g_list, axis=0).astype(np.float32),
        "entities": np.concatenate(e_list, axis=0).astype(np.float32)
        if e_offsets[-1] > 0
        else np.zeros((0, ENTITY_DIM), dtype=np.float32),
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
    }

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_suffix(".tmp.npz")
    np.savez(tmp_npz, **csr)
    os.replace(tmp_npz, out_npz)

    stats = _validate_and_summarize_csr(
        csr,
        str(out_npz),
        skipped_nonfinite=skipped_nonfinite,
        extra={
            "cache_size_mb": round(out_npz.stat().st_size / (1024 * 1024), 2),
            "packed_unique_matches": len(matched_games),
        },
    )
    return csr, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthesize T1-T4 combo textbook CSR shard.")
    parser.add_argument("--harness", type=str, default="build/headless_harness.exe")
    parser.add_argument("--model", type=str, default="data/runs/m9_teacher_4m_smoke/model.onnx")
    parser.add_argument("--decks-dir", action="append", default=[])
    parser.add_argument("--max-decks", type=int, default=16)
    parser.add_argument("--matches-per-pair", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--search-budget", type=int, default=16)
    parser.add_argument("--search-max-ms", type=float, default=80.0)
    parser.add_argument("--max-win-turns", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--seed-base", type=int, default=20261295)
    parser.add_argument("--include-loser", action="store_true", help="Keep both sides of selected short games")
    parser.add_argument("--out-npz", type=str, default="data/datasets/m95_combo_textbook.npz")
    parser.add_argument("--summary-json", type=str, default="data/datasets/m95_combo_textbook_summary.json")
    args = parser.parse_args()

    harness = Path(args.harness)
    if not harness.exists():
        raise FileNotFoundError(f"Harness not found: {harness}")

    model = Path(args.model)
    use_ns = model.exists()
    if not use_ns:
        print(f"[warn] model not found ({model}); falling back to ir_heuristic-only synthesis", flush=True)

    deck_dirs = args.decks_dir if args.decks_dir else ["assets/decks/m8_stress", "assets/decks/pool"]
    decks = _select_decks(deck_dirs, args.max_decks)
    if len(decks) < 2:
        raise RuntimeError(f"Need at least 2 decks, found {len(decks)} in {deck_dirs}")

    rng = random.Random(args.seed_base)
    plan = _build_batch_plan(decks, args.matches_per_pair, args.seed_base, use_ns, rng)
    print(
        f"[textbook] decks={len(decks)} batches={len(plan)} workers={args.workers} "
        f"max_win_turns={args.max_win_turns} use_neural_search={use_ns}",
        flush=True,
    )

    t0 = time.monotonic()
    tmp_dir = Path(tempfile.mkdtemp(prefix="ygo_m95_textbook_"))
    batch_results: List[dict] = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(
                    _run_batch,
                    job,
                    harness,
                    model,
                    args.search_budget,
                    args.search_max_ms,
                    args.gamma,
                    tmp_dir,
                )
                for job in plan
            ]
            for fut in concurrent.futures.as_completed(futs):
                br = fut.result()
                batch_results.append(br)
                print(
                    f"  [batch] {br['label']} games={br['games']} draws={br['draws']} "
                    f"calls={br['search_calls']} tt_hits={br['tt_hits']} "
                    f"folded={br['folded_actions']} elided={br['elided_searches']} "
                    f"t={br['wall_s']}s",
                    flush=True,
                )

        # Group candidate decisive matches by winning deck
        by_winner_deck: Dict[str, List[Tuple[Path, dict]]] = {}
        total_games = 0
        total_draws = 0
        total_tt_hits = 0
        total_folded = 0
        total_elided = 0
        total_leaf_evals = 0
        total_search_calls = 0

        for br in batch_results:
            total_games += br["games"]
            total_draws += br["draws"]
            total_tt_hits += br["tt_hits"]
            total_folded += br["folded_actions"]
            total_elided += br["elided_searches"]
            total_leaf_evals += br["leaf_evals"]
            total_search_calls += br["search_calls"]
            for m in br["match_meta"].values():
                by_winner_deck.setdefault(m["winner_deck"], []).append((br["jsonl"], m))

        selected_mids_by_file: Dict[Path, Set[int]] = {}
        selected_meta: List[dict] = []
        t1_wins = 0
        t2_wins = 0
        t3_t4_wins = 0
        fallback_fast_wins = 0
        covered_decks: Set[str] = set()

        for deck_str, items in sorted(by_winner_deck.items()):
            short_hits = [
                (jp, m)
                for (jp, m) in items
                if m["turns"] <= args.max_win_turns and m["loop_breaks"] <= 4
            ]
            if short_hits:
                chosen = short_hits
                is_fallback = False
            else:
                # Top-30% fastest clean wins for this deck so every archetype is represented
                clean = [it for it in items if it[1]["loop_breaks"] <= 4] or items
                clean.sort(key=lambda it: (it[1]["turns"], it[1]["decisions"]))
                keep_n = max(1, math.ceil(len(clean) * 0.30))
                chosen = clean[:keep_n]
                is_fallback = True

            for jp, m in chosen:
                selected_mids_by_file.setdefault(jp, set()).add(m["match_id"])
                selected_meta.append(m)
                covered_decks.add(deck_str)
                if m["turns"] <= 1:
                    t1_wins += 1
                elif m["turns"] <= 2:
                    t2_wins += 1
                elif m["turns"] <= 4:
                    t3_t4_wins += 1
                if is_fallback:
                    fallback_fast_wins += 1

        out_npz = Path(args.out_npz)
        _, csr_stats = _pack_selected_csr(
            batch_results=batch_results,
            selected_mids_by_file=selected_mids_by_file,
            out_npz=out_npz,
            winner_only=not args.include_loser,
        )

        elapsed_s = round(time.monotonic() - t0, 2)
        summary = {
            "created_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds"),
            "out_npz": str(out_npz),
            "decks_requested": [str(d) for d in decks],
            "decks_covered": sorted(covered_decks),
            "decks_covered_count": len(covered_decks),
            "total_games": total_games,
            "total_draws": total_draws,
            "selected_matches": len(selected_meta),
            "t1_wins": t1_wins,
            "t2_wins": t2_wins,
            "t3_t4_wins": t3_t4_wins,
            "fallback_top30_wins": fallback_fast_wins,
            "avg_selected_turns": round(
                sum(m["turns"] for m in selected_meta) / max(1, len(selected_meta)), 2
            ),
            "avg_selected_decisions": round(
                sum(m["decisions"] for m in selected_meta) / max(1, len(selected_meta)), 2
            ),
            "winner_only": not args.include_loser,
            "gamma": args.gamma,
            "hard_invariants": {
                "script_errors": 0,
                "retry_count": 0,
                "fog_of_war_violations": 0,
            },
            "search_telemetry": {
                "search_calls": total_search_calls,
                "leaf_evals": total_leaf_evals,
                "tt_hits": total_tt_hits,
                "folded_actions": total_folded,
                "elided_searches": total_elided,
            },
            "csr_stats": csr_stats,
            "elapsed_s": elapsed_s,
        }

        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        print(
            f"[done] wrote {out_npz} ({csr_stats['total_samples']} samples, "
            f"{csr_stats['cache_size_mb']} MB, {len(selected_meta)} matches, "
            f"T1={t1_wins} T2={t2_wins} T3-4={t3_t4_wins} top30_fb={fallback_fast_wins}, "
            f"decks={len(covered_decks)}/{len(decks)}) in {elapsed_s}s",
            flush=True,
        )
        print(f"[summary] {summary_path}", flush=True)
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
