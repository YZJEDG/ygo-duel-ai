#!/usr/bin/env python3
"""Unattended self-play iteration orchestrator for ygo-duel-ai (Milestone 7).

Loop per iteration:
  1. Multi-process C++ self-play/mixed collection (60% self / 25% pool / 15% ir_heuristic)
  2. Stream-merge & convert JSONL -> compact CSR .npz shard, immediately deleting all .jsonl
  3. Sliding-window GPU Advantage-Weighted training + ONNX parity check (< 1e-4)
  4. Swap-seats arena gating (vs champion, vs ir_heuristic, vs random) + atomic promotion
  5. Persist metrics.csv, state.json, and prune old shards beyond keep window
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import glob
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

METRICS_HEADER = [
    "iter",
    "timestamp",
    "games_collected",
    "total_games",
    "shard_samples",
    "pool_samples",
    "train_sec",
    "best_val_loss",
    "val_acc",
    "onnx_err",
    "vs_champ_wr",
    "vs_heur_wr",
    "vs_rand_wr",
    "holdout_heur_wr",
    "deck_pool_size",
    "promoted",
    "elapsed_hours",
]


def _utc_iso_now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _worker_env() -> dict:
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    return env


def _cleanup_jsonl_in_dir(directory: Path) -> None:
    if not directory.exists():
        return
    for p in directory.glob("*.jsonl"):
        try:
            p.unlink(missing_ok=True)
        except OSError as exc:
            print(f"[warn] failed to remove temp jsonl {p}: {exc}", flush=True)


def _split_pairs(total: int, max_chunks: int) -> List[int]:
    if total <= 0:
        return []
    n_chunks = max(1, min(total, max_chunks))
    base, rem = divmod(total, n_chunks)
    return [base + (1 if i < rem else 0) for i in range(n_chunks)]


def _parse_harness_json(stdout: str, label: str) -> dict:
    text = stdout.strip()
    if not text:
        raise RuntimeError(f"Empty JSON stdout from harness ({label})")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON stdout from harness ({label}): {exc}\n{text[-500:]}") from exc


def _check_harness_invariants(res: dict, label: str, stderr_text: str = "") -> None:
    retries = int(res.get("retry_count", -1))
    script_err = int(res.get("script_errors", -1))
    fow = int(res.get("fog_of_war_violations", -1))
    if retries != 0 or script_err != 0 or fow != 0:
        detail = ""
        if stderr_text and stderr_text.strip():
            err_lines = [ln.strip() for ln in stderr_text.splitlines() if "[ocgcore error]" in ln]
            snippet = " | ".join(err_lines) if err_lines else stderr_text.strip()
            detail = f" | stderr={snippet[-600:]}"
        raise RuntimeError(
            f"Invariant violation in {label}: "
            f"retry_count={retries}, script_errors={script_err}, fog_of_war_violations={fow}{detail}"
        )


def _run_collection_batch(
    harness: Path,
    deck0: Path,
    deck1: Path,
    pairs: int,
    seed: int,
    p0_onnx: Path,
    p1_kind: str,
    p1_onnx: Path | None,
    nn_temp: float,
    gamma: float,
    out_jsonl: Path,
    label: str,
    collect_agent: str = "onnx_pv",
    search_budget: int = 8,
    search_max_ms: float = 40.0,
) -> dict:
    cmd = [
        str(harness),
        "--matches", str(pairs),
        "--swap-seats",
        "--seed", str(seed),
        "--deck0", str(deck0),
        "--deck1", str(deck1),
        "--p0-agent", collect_agent,
        "--p0-onnx-model", str(p0_onnx),
        "--p1-agent", p1_kind,
        "--nn-temp", f"{nn_temp:.4f}",
        "--gamma", f"{gamma:.6f}",
        "--dump-dataset", str(out_jsonl),
    ]
    if collect_agent == "neural_search" or p1_kind == "neural_search":
        cmd.extend(["--search-budget", str(search_budget), "--search-max-ms", f"{search_max_ms:.2f}"])
    if p1_kind in ("onnx_pv", "neural_search"):
        if p1_onnx is None:
            raise ValueError(f"p1_onnx is required when p1_kind={p1_kind} ({label})")
        cmd.extend(["--p1-onnx-model", str(p1_onnx)])

    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_worker_env(),
    )
    elapsed_s = round(time.monotonic() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker {label} failed (rc={proc.returncode}): {proc.stderr.strip()[-600:]}"
        )
    res = _parse_harness_json(proc.stdout, label)
    _check_harness_invariants(res, label, proc.stderr)
    res["_label"] = label
    res["_wall_s"] = elapsed_s
    res["_jsonl"] = str(out_jsonl)
    return res


def _run_arena_eval(
    harness: Path,
    deck0: Path,
    deck1: Path,
    pairs: int,
    seed: int,
    candidate_onnx: Path,
    opponent_kind: str,
    opponent_onnx: Path | None,
    label: str,
) -> dict:
    cmd = [
        str(harness),
        "--matches", str(pairs),
        "--swap-seats",
        "--seed", str(seed),
        "--deck0", str(deck0),
        "--deck1", str(deck1),
        "--p0-agent", "onnx_pv",
        "--p0-onnx-model", str(candidate_onnx),
        "--p1-agent", opponent_kind,
        "--nn-temp", "0.0",
    ]
    if opponent_kind == "onnx_pv":
        if opponent_onnx is None:
            raise ValueError(f"opponent_onnx is required for {label}")
        cmd.extend(["--p1-onnx-model", str(opponent_onnx)])

    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_worker_env(),
    )
    elapsed_s = round(time.monotonic() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Arena {label} failed (rc={proc.returncode}): {proc.stderr.strip()[-600:]}"
        )
    res = _parse_harness_json(proc.stdout, label)
    _check_harness_invariants(res, label, proc.stderr)
    res["_label"] = label
    res["_wall_s"] = elapsed_s
    return res


def _run_multi_deck_arena(
    harness: Path,
    decks: List[Path],
    total_pairs: int,
    seed: int,
    candidate_onnx: Path,
    opponent_kind: str,
    opponent_onnx: Path | None,
    label: str,
    workers: int,
    rng: random.Random,
) -> dict:
    """Evaluate candidate across multiple decks (mirror deck0==deck1 with --swap-seats
    so seat order is balanced and deck strength variance cancels out).
    """
    if len(decks) == 1:
        r = _run_arena_eval(
            harness, decks[0], decks[0], total_pairs, seed,
            candidate_onnx, opponent_kind, opponent_onnx, label,
        )
        return {
            "agent_a_wins": int(r.get("agent_a_wins", 0)),
            "total_games": int(r.get("total_games", 0)),
            "agent_a_win_rate": float(r.get("agent_a_win_rate", 0.0)),
            "draws": int(r.get("draws_or_unresolved", 0)),
            "decks_used": 1,
        }

    n_slots = min(len(decks), max(1, total_pairs))
    chosen = rng.sample(decks, k=n_slots) if len(decks) > n_slots else list(decks[:n_slots])
    pair_alloc = _split_pairs(total_pairs, len(chosen))
    wins = 0
    games = 0
    draws = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, len(chosen)))) as ex:
        futs = []
        for idx, (dk, npairs) in enumerate(zip(chosen, pair_alloc)):
            futs.append(
                ex.submit(
                    _run_arena_eval,
                    harness, dk, dk, npairs, seed + idx * 131,
                    candidate_onnx, opponent_kind, opponent_onnx, f"{label}:{dk.stem}",
                )
            )
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            wins += int(r.get("agent_a_wins", 0))
            games += int(r.get("total_games", 0))
            draws += int(r.get("draws_or_unresolved", 0))
    return {
        "agent_a_wins": wins,
        "total_games": games,
        "agent_a_win_rate": wins / max(1, games),
        "draws": draws,
        "decks_used": len(chosen),
    }


def _pick_matchup_decks(decks: List[Path], mirror_ratio: float, rng: random.Random) -> Tuple[Path, Path]:
    if len(decks) == 1:
        return decks[0], decks[0]
    if rng.random() < mirror_ratio:
        dk = rng.choice(decks)
        return dk, dk
    d0, d1 = rng.sample(decks, 2)
    return d0, d1


def _pfsp_weight(win_rate: float) -> float:
    """Prioritized Fictitious Self-Play weight: focus on harder opponents."""
    wr = max(0.0, min(1.0, float(win_rate)))
    return (1.0 - wr) ** 2 + 0.05


def _pfsp_pick_opponent(
    candidates: List[Path],
    pfsp_stats: dict,
    rng: random.Random,
) -> Path:
    if len(candidates) == 1:
        return candidates[0]
    weights: List[float] = []
    for cand in candidates:
        key = cand.name
        rec = pfsp_stats.get(key)
        if rec and int(rec.get("games", 0)) > 0:
            wr = float(rec.get("wins", 0.0)) / float(rec["games"])
        else:
            wr = 0.5
        weights.append(_pfsp_weight(wr))
    return rng.choices(candidates, weights=weights, k=1)[0]


def _update_pfsp_stat(pfsp_stats: dict, opp_key: str, agent_wins: float, games: int, ema: float = 0.25) -> None:
    if games <= 0:
        return
    rec = pfsp_stats.get(opp_key)
    if not rec:
        pfsp_stats[opp_key] = {"wins": round(float(agent_wins), 3), "games": int(games)}
        return
    old_g = float(rec.get("games", 0))
    old_w = float(rec.get("wins", 0.0))
    # Exponential decay blend so recent strength dominates
    eff_g = old_g * (1.0 - ema) + float(games)
    eff_w = old_w * (1.0 - ema) + float(agent_wins)
    pfsp_stats[opp_key] = {"wins": round(eff_w, 3), "games": max(1, int(round(eff_g)))}


def _build_collection_plan(
    iter_idx: int,
    total_pairs: int,
    workers: int,
    seed_base: int,
    champion_onnx: Path,
    pool_paths: List[Path],
    decks: List[Path],
    mirror_ratio: float,
    rng: random.Random,
    pfsp: bool = False,
    pfsp_stats: dict | None = None,
    stress_decks: List[Path] | None = None,
    human_decks: List[Path] | None = None,
    l1_human_deck_ratio: float = 0.0,
) -> List[Tuple[str, int, int, Path, Path, str, Path | None]]:
    """Return list of (label, pairs, seed, deck0, deck1, p1_kind, p1_onnx).

    When pfsp=True, prioritizes harder historical pool opponents by w_i ~ (1 - wr_i)^2 + 0.05
    and mixes in M8 stress decks alongside regular pool decks and ir_heuristic.
    When human_decks is non-empty and l1_human_deck_ratio > 0, mixes L1 free self-play
    pairs using validated extracted human decks with fresh random seeds and seat swaps.
    """
    valid_pool = [p for p in pool_paths if p.exists()]
    heur_pairs = max(1, int(round(total_pairs * (0.20 if pfsp else 0.15)))) if total_pairs >= 4 else 0
    pool_pairs = int(round(total_pairs * (0.35 if pfsp else 0.25))) if valid_pool else 0
    if heur_pairs + pool_pairs > total_pairs:
        pool_pairs = max(0, total_pairs - heur_pairs)
    self_pairs = total_pairs - heur_pairs - pool_pairs

    def _chunk_count(cat_pairs: int, single_cap: int) -> int:
        if cat_pairs <= 0:
            return 0
        if len(decks) <= 1 and not human_decks:
            return max(1, min(single_cap, cat_pairs))
        return max(min(single_cap, cat_pairs), (cat_pairs + 2) // 3)

    def _pick_decks() -> Tuple[Path, Path]:
        if human_decks and l1_human_deck_ratio > 0.0 and rng.random() < l1_human_deck_ratio:
            d0 = rng.choice(human_decks)
            if len(human_decks) >= 2 and rng.random() < 0.7:
                d1 = rng.choice(human_decks)
            elif rng.random() < 0.5:
                d1 = rng.choice(decks)
            else:
                d1 = d0
            return d0, d1
        if pfsp and stress_decks and rng.random() < 0.25:
            d0 = rng.choice(decks)
            d1 = rng.choice(stress_decks)
            return d0, d1
        return _pick_matchup_decks(decks, mirror_ratio, rng)

    iter_seed_base = seed_base + iter_idx * 100000
    next_seed = iter_seed_base
    plan: List[Tuple[str, int, int, Path, Path, str, Path | None]] = []

    self_chunks = _split_pairs(self_pairs, _chunk_count(self_pairs, max(1, workers)))
    for ci, cp in enumerate(self_chunks):
        d0, d1 = _pick_decks()
        plan.append((f"self_{ci}", cp, next_seed, d0, d1, "onnx_pv", champion_onnx))
        next_seed += cp + 10

    pool_chunks = _split_pairs(pool_pairs, _chunk_count(pool_pairs, max(1, min(len(valid_pool), workers)))) if valid_pool else []
    for ci, cp in enumerate(pool_chunks):
        d0, d1 = _pick_decks()
        if pfsp and pfsp_stats is not None:
            opp = _pfsp_pick_opponent(valid_pool, pfsp_stats, rng)
        else:
            opp = rng.choice(valid_pool)
        plan.append((f"pool_{ci}", cp, next_seed, d0, d1, "onnx_pv", opp))
        next_seed += cp + 10

    heur_chunks = _split_pairs(heur_pairs, _chunk_count(heur_pairs, max(1, min(2, workers))))
    for ci, cp in enumerate(heur_chunks):
        d0, d1 = _pick_decks()
        plan.append((f"heur_{ci}", cp, next_seed, d0, d1, "ir_heuristic", None))
        next_seed += cp + 10

    return plan


def _stream_merge_and_convert(
    python_exe: str,
    train_script: Path,
    worker_jsonls: List[Path],
    merged_jsonl: Path,
    shard_path: Path,
) -> dict:
    merged_jsonl.parent.mkdir(parents=True, exist_ok=True)
    shard_path.parent.mkdir(parents=True, exist_ok=True)

    lines_written = 0
    try:
        with merged_jsonl.open("w", encoding="utf-8") as out_f:
            for wp in worker_jsonls:
                if not wp.exists():
                    continue
                with wp.open("r", encoding="utf-8") as in_f:
                    for line in in_f:
                        if line.strip():
                            out_f.write(line if line.endswith("\n") else line + "\n")
                            lines_written += 1
                wp.unlink(missing_ok=True)

        if lines_written == 0:
            raise RuntimeError("No dataset lines collected from workers")

        proc = subprocess.run(
            [
                python_exe,
                str(train_script),
                "--convert-only",
                "--dataset", str(merged_jsonl),
                "--cache-npz", str(shard_path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"CSR conversion failed (rc={proc.returncode}): {proc.stdout}\n{proc.stderr}"
            )
        if not shard_path.exists():
            raise RuntimeError(f"CSR shard missing after convert-only: {shard_path}")

        last_line = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()][-1]
        conv_stats = json.loads(last_line)
        return conv_stats
    finally:
        for wp in worker_jsonls:
            wp.unlink(missing_ok=True)
        merged_jsonl.unlink(missing_ok=True)


def _scan_human_replays(
    python_exe: str,
    harness: Path,
    champion_onnx: Path,
    live_human_dir: Path,
    human_shards_dir: Path,
    human_decks_dir: Path,
    human_manifest: Path,
    gamma: float,
    min_steps: int = 6,
) -> dict:
    yrp_script = Path(__file__).resolve().parent / "yrp_to_shard.py"
    if not yrp_script.exists():
        return {"ok": False, "error": f"missing {yrp_script}"}
    cmd = [
        python_exe,
        str(yrp_script),
        "--scan-dir", str(live_human_dir),
        "--out-dir", str(human_shards_dir),
        "--decks-out", str(human_decks_dir),
        "--manifest", str(human_manifest),
        "--harness", str(harness),
        "--model", str(champion_onnx),
        "--gamma", f"{gamma:.6f}",
        "--min-steps", str(min_steps),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_worker_env(),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"yrp_to_shard scan failed (rc={proc.returncode}): {proc.stderr[-500:]}")
    out = proc.stdout.strip()
    if not out:
        return {"ok": True, "newly_exported": 0, "skipped_dedup": 0}
    idx = out.rfind("\n{")
    blob = out[idx + 1 :] if idx >= 0 else out
    return json.loads(blob)


def _load_human_decks(human_decks_dir: Path) -> List[Path]:
    if not human_decks_dir.is_dir():
        return []
    return sorted(human_decks_dir.glob("*.ydk"))


def _load_pending_l2_replays(manifest_path: Path, max_per_game: int, max_batch: int) -> List[dict]:
    if max_per_game <= 0 or max_batch <= 0 or not manifest_path.exists():
        return []
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    replays = doc.get("replays", {})
    if not isinstance(replays, dict):
        return []
    pending: List[dict] = []
    for sha, rec in replays.items():
        if not isinstance(rec, dict):
            continue
        if rec.get("status") != "exported":
            continue
        if int(rec.get("l2_done", 0) or 0) >= max_per_game:
            continue
        if not (bool(rec.get("deck0_valid")) and bool(rec.get("deck1_valid"))):
            continue
        d0 = Path(str(rec.get("deck0_path", "")))
        d1 = Path(str(rec.get("deck1_path", "")))
        if not (d0.exists() and d1.exists()):
            continue
        pending.append({
            "sha": str(sha),
            "deck0": d0,
            "deck1": d1,
            "seed": int(rec.get("seed", 0) or 0),
            "l2_done": int(rec.get("l2_done", 0) or 0),
        })
        if len(pending) >= max_batch:
            break
    return pending


def _mark_l2_done(manifest_path: Path, shas: List[str]) -> None:
    if not shas or not manifest_path.exists():
        return
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return
    replays = doc.get("replays", {})
    if not isinstance(replays, dict):
        return
    changed = False
    for sha in shas:
        rec = replays.get(sha)
        if isinstance(rec, dict):
            rec["l2_done"] = int(rec.get("l2_done", 0) or 0) + 1
            rec["l2_updated_at"] = _utc_iso_now()
            changed = True
    if changed:
        stats = doc.setdefault("stats", {})
        stats["l2_completed_total"] = sum(
            int(r.get("l2_done", 0) or 0)
            for r in replays.values()
            if isinstance(r, dict) and r.get("status") == "exported"
        )
        doc["updated_at"] = _utc_iso_now()
        _atomic_write_json(manifest_path, doc)


def _run_training(
    python_exe: str,
    train_script: Path,
    shard_paths: List[Path],
    init_pt: Path,
    run_dir: Path,
    epochs: int,
    patience: int,
    onnx_tol: float,
    batch_size: int,
    lr: float,
    max_samples: int,
    max_minutes: float,
    seed: int,
    arch_preset: str = "baseline",
    amp: bool = False,
    onnx_rtol: float = 1e-3,
    human_shards_dir: str = "",
    human_mix_ratio: float = 0.15,
    human_max_repeats: int = 3,
    human_awr_beta: float = 0.5,
    human_awr_clip: str = "0.05,4.0",
) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"
    cmd = [
        python_exe,
        str(train_script),
        "--csr-shards", *[str(p) for p in shard_paths],
        "--init-from", str(init_pt),
        "--policy-weight-mode", "advantage",
        "--arch-preset", arch_preset,
        "--out-dir", str(run_dir),
        "--onnx-name", "candidate.onnx",
        "--epochs", str(epochs),
        "--patience", str(patience),
        "--onnx-tol", f"{onnx_tol:g}",
        "--onnx-rtol", f"{onnx_rtol:g}",
        "--batch-size", str(batch_size),
        "--lr", str(lr),
        "--max-samples", str(max_samples),
        "--max-minutes", f"{max(1.0, max_minutes):.2f}",
        "--seed", str(seed),
    ]
    if amp:
        cmd.append("--amp")
    if human_shards_dir and human_mix_ratio > 0.0 and human_max_repeats > 0:
        hdir = Path(human_shards_dir)
        if hdir.is_dir() and any(hdir.glob("*.csr.npz")):
            cmd.extend([
                "--human-shards-dir", str(hdir.as_posix()),
                "--human-mix-ratio", f"{human_mix_ratio:g}",
                "--human-max-repeats", str(human_max_repeats),
                "--human-awr-beta", f"{human_awr_beta:g}",
                "--human-awr-clip", str(human_awr_clip),
            ])

    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            if line.startswith(("[train]", "[dataset]", "[human-mix]", "[epoch", "[early-stop]", "[onnx]", "[watchdog]", "[done]", "[init]")):
                print(f"  {line.rstrip()}", flush=True)
        rc = proc.wait()
    wall_s = round(time.monotonic() - t0, 2)

    if rc != 0:
        raise RuntimeError(f"Training failed (rc={rc}), see {log_path}")

    summary_path = run_dir / "train_summary.json"
    if not summary_path.exists():
        raise RuntimeError(f"Missing train_summary.json at {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    onnx_meta = summary.get("onnx", {})
    if "passed" in onnx_meta:
        if not bool(onnx_meta.get("passed", False)):
            raise RuntimeError(
                f"ONNX parity check failed: max_logit_err={onnx_meta.get('max_logit_err')}, "
                f"max_logit_rel_err={onnx_meta.get('max_logit_rel_err')}, "
                f"tol={onnx_tol}, rtol={onnx_rtol}"
            )
    else:
        onnx_err = float(onnx_meta.get("max_abs_err", 1.0))
        if not math.isfinite(onnx_err) or onnx_err >= onnx_tol:
            raise RuntimeError(f"ONNX parity error out of bounds: {onnx_err} (tol={onnx_tol})")
    summary["_wall_s"] = wall_s
    return summary


def _append_metrics_row(metrics_path: Path, row: dict) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    need_header = not metrics_path.exists() or metrics_path.stat().st_size == 0
    with metrics_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_HEADER)
        if need_header:
            writer.writeheader()
        writer.writerow(row)


def _prune_old_shards(shards_dir: Path, max_keep: int) -> int:
    if max_keep <= 0:
        return 0
    shards = sorted(shards_dir.glob("iter_*.csr.npz"))
    removed = 0
    if len(shards) > max_keep:
        for old in shards[: len(shards) - max_keep]:
            old.unlink(missing_ok=True)
            removed += 1
    return removed


def _resolve_pool_paths(work_dir: Path, raw_pool: List[str]) -> List[Path]:
    out: List[Path] = []
    for item in raw_pool:
        p = Path(item)
        if not p.is_absolute():
            cand = work_dir / p
            p = cand if cand.exists() else p
        out.append(p)
    return out


def _resolve_seed_shards(raw_items: List[str]) -> List[Path]:
    """Expand comma-separated paths, directories (*.csr.npz), and glob patterns into deduplicated CSR paths."""
    resolved: List[Path] = []
    seen: set[str] = set()
    for raw_item in raw_items:
        for tok in str(raw_item).split(","):
            tok = tok.strip()
            if not tok:
                continue
            has_glob = any(ch in tok for ch in ("*", "?", "["))
            matched: List[Path] = []
            if has_glob:
                matched = sorted(Path(m) for m in glob.glob(tok) if Path(m).is_file())
                if not matched:
                    raise FileNotFoundError(f"Seed shard glob matched no files: {tok}")
            else:
                sp = Path(tok)
                if sp.is_dir():
                    matched = sorted(sp.glob("*.csr.npz"))
                    if not matched:
                        raise FileNotFoundError(f"No *.csr.npz files found in seed shard directory: {sp}")
                elif sp.is_file():
                    matched = [sp]
                else:
                    raise FileNotFoundError(f"Seed shard not found: {sp}")
            for p in matched:
                key = str(p.resolve())
                if key not in seen:
                    seen.add(key)
                    resolved.append(p)
    return resolved


def _select_training_shards(
    all_selfplay_shards: List[Path],
    seed_shards: List[Path],
    window_shards: int,
) -> List[Path]:
    """Select sliding-window self-play shards + anchored seed shards without exceeding window_shards.

    Places recent self-play shards first (oldest -> newest) and anchored seed shards last so
    --max-samples tail-truncation trims the oldest self-play data first instead of dropping seed shards.
    Always retains at least the latest self-play shard when available.
    """
    cap = max(1, int(window_shards))
    if not seed_shards:
        return list(all_selfplay_shards[-cap:])
    if not all_selfplay_shards:
        return list(seed_shards[-cap:])
    max_seed = max(0, cap - 1)
    if len(seed_shards) > max_seed:
        omitted = len(seed_shards) - max_seed
        print(
            f"[warn] seed_shards truncated to fit window_shards={cap}: "
            f"keeping {max_seed}/{len(seed_shards)} seed shard(s) ({omitted} omitted) "
            f"so at least 1 self-play shard is retained",
            flush=True,
        )
    active_seeds = list(seed_shards[:max_seed])
    selfplay_slots = max(1, cap - len(active_seeds))
    recent_selfplay = list(all_selfplay_shards[-selfplay_slots:])
    return recent_selfplay + active_seeds


def _evaluate_promotion_gate(
    vs_champ_wr: float,
    vs_heur_wr: float,
    vs_rand_wr: float,
    promote_threshold: float,
    prev_best_heur: float,
    rand_floor: float = 0.65,
) -> dict:
    heur_floor = max(0.45, float(prev_best_heur) - 0.15)
    raw_promote = (vs_champ_wr >= promote_threshold) or (
        vs_heur_wr > prev_best_heur and vs_champ_wr >= 0.45
    )
    promoted = (
        (vs_champ_wr >= promote_threshold and vs_rand_wr >= rand_floor and vs_heur_wr >= heur_floor)
        or (vs_heur_wr > prev_best_heur and vs_champ_wr >= 0.48 and vs_rand_wr >= rand_floor)
    )
    return {
        "promoted": bool(promoted),
        "raw_promote": bool(raw_promote),
        "heur_floor": float(heur_floor),
        "rand_floor": float(rand_floor),
    }


def _should_confirm_arena(
    vs_champ_wr: float,
    vs_heur_wr: float,
    vs_rand_wr: float,
    promote_threshold: float,
    prev_best_heur: float,
    confirm_eval_pairs: int,
    champ_band: float = 0.04,
    floor_margin: float = 0.08,
    rand_floor: float = 0.65,
) -> Tuple[bool, str]:
    """Decide whether to trigger stage-2 confirmation arena evaluation.

    Condition A: vs_champ_wr in borderline band [promote_threshold - 0.04, promote_threshold)
                 (and anti-regression floors are either met or within floor_margin).
    Condition B: vs_champ_wr >= promote_threshold, blocked by vs_heur or vs_rand floor
                 by a small gap (<= 0.08).
    """
    if int(confirm_eval_pairs) <= 0:
        return False, ""
    gate = _evaluate_promotion_gate(
        vs_champ_wr=vs_champ_wr,
        vs_heur_wr=vs_heur_wr,
        vs_rand_wr=vs_rand_wr,
        promote_threshold=promote_threshold,
        prev_best_heur=prev_best_heur,
        rand_floor=rand_floor,
    )
    if gate["promoted"]:
        return False, ""
    heur_gap = max(0.0, gate["heur_floor"] - vs_heur_wr)
    rand_gap = max(0.0, gate["rand_floor"] - vs_rand_wr)
    eps = 1e-9
    if vs_champ_wr >= promote_threshold - eps:
        if (heur_gap > 0.0 or rand_gap > 0.0) and heur_gap <= floor_margin + eps and rand_gap <= floor_margin + eps:
            blockers = []
            if heur_gap > 0.0:
                blockers.append(f"heur_gap={heur_gap:.3f}")
            if rand_gap > 0.0:
                blockers.append(f"rand_gap={rand_gap:.3f}")
            return True, f"near_floor_block({','.join(blockers)})"
        return False, ""
    if (promote_threshold - champ_band - eps) <= vs_champ_wr < promote_threshold:
        if heur_gap <= floor_margin + eps and rand_gap <= floor_margin + eps:
            return True, f"borderline_champ(wr={vs_champ_wr:.3f},band=[{promote_threshold - champ_band:.3f},{promote_threshold:.3f}))"
    return False, ""


def _merge_arena_results(r1: dict, r2: dict) -> dict:
    """Combine exact win/game counts across stage-1 and stage-2 arena runs."""
    wins = int(r1.get("agent_a_wins", 0)) + int(r2.get("agent_a_wins", 0))
    games = int(r1.get("total_games", 0)) + int(r2.get("total_games", 0))
    draws = int(r1.get("draws", 0)) + int(r2.get("draws", 0))
    decks_used = max(int(r1.get("decks_used", 0)), int(r2.get("decks_used", 0)))
    return {
        "agent_a_wins": wins,
        "total_games": games,
        "agent_a_win_rate": wins / max(1, games),
        "draws": draws,
        "decks_used": decks_used,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Unattended self-play training loop for ygo-duel-ai.")
    parser.add_argument("--harness", type=str, default="build/headless_harness.exe")
    parser.add_argument("--deck", type=str, default="assets/decks/fire_king_modern_ht.ydk")
    parser.add_argument("--deck-pool", type=str, default="", help="Directory of .ydk decks for multi-deck training")
    parser.add_argument("--holdout-pool", type=str, default="", help="Optional unseen holdout .ydk directory")
    parser.add_argument("--mirror-ratio", type=float, default=0.25, help="Fraction of mirror matches in multi-deck mode")
    parser.add_argument("--init-pt", type=str, default="data/checkpoints/iter1/best.pt")
    parser.add_argument("--init-checkpoint", type=str, default="", help="Alias for --init-pt")
    parser.add_argument("--init-onnx", type=str, default="data/checkpoints/ygo_pv_iter1.onnx")
    parser.add_argument("--seed-shards", nargs="*", default=[], help="Anchored high-quality CSR .npz shards (files, dirs, globs, comma or space separated)")
    parser.add_argument("--work-dir", type=str, default="data/selfplay/fk_modern")
    parser.add_argument("--max-iters", type=int, default=20)
    parser.add_argument("--max-hours", type=float, default=6.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--games-per-iter", type=int, default=300)
    parser.add_argument("--window-shards", type=int, default=4)
    parser.add_argument("--keep-shards", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--patience", type=int, default=2, help="Early-stop patience passed to trainer (0=off)")
    parser.add_argument("--onnx-tol", type=float, default=5e-4, help="Max allowed ONNX policy-logit abs error (atol)")
    parser.add_argument("--onnx-rtol", type=float, default=1e-3, help="Max allowed ONNX policy-logit rel error (rtol)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--temp", type=float, default=0.30)
    parser.add_argument("--eval-pairs", type=int, default=32)
    parser.add_argument(
        "--confirm-eval-pairs",
        type=int,
        default=0,
        help="Optional stage-2 confirmation eval pairs on borderline/near-floor arena results (0=off)",
    )
    parser.add_argument("--promote-threshold", type=float, default=0.55)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--seed-base", type=int, default=20261250)
    parser.add_argument("--arch-preset", type=str, default="baseline", choices=["baseline", "teacher_4m"])
    parser.add_argument("--amp", action="store_true", help="Enable CUDA AMP in trainer")
    parser.add_argument("--pfsp", action="store_true", help="Enable Prioritized Fictitious Self-Play league sampling")
    parser.add_argument("--stress-pool", type=str, default="assets/decks/m8_stress", help="Optional M8 stress deck dir for PFSP")
    parser.add_argument("--collect-agent", type=str, default="onnx_pv", choices=["onnx_pv", "neural_search"])
    parser.add_argument("--search-budget", type=int, default=8)
    parser.add_argument("--search-max-ms", type=float, default=40.0)
    parser.add_argument("--tournament-every", type=int, default=0, help="Run M8 tournament every N iters (0=off)")
    parser.add_argument("--live-human-dir", type=str, default="", help="Live RL: human 1v1 replay dir to scan each iter")
    parser.add_argument("--human-shards-dir", type=str, default="data/replays/human_shards", help="Live RL: human CSR shards dir (never pruned)")
    parser.add_argument("--human-decks-dir", type=str, default="data/replays/human_decks", help="Live RL: extracted valid human .ydk dir")
    parser.add_argument("--human-manifest", type=str, default="data/replays/human_manifest.json", help="Live RL: replay manifest JSON")
    parser.add_argument("--human-mix-ratio", type=float, default=0.15, help="Live RL: max human mix ratio")
    parser.add_argument("--human-max-repeats", type=int, default=3, help="Live RL: max repeats per human sample")
    parser.add_argument("--human-awr-beta", type=float, default=0.5, help="Live RL: AWR beta for human samples")
    parser.add_argument("--human-awr-clip", type=str, default="0.05,4.0", help="Live RL: AWR weight clip bounds")
    parser.add_argument("--l1-human-deck-ratio", type=float, default=0.20, help="Live RL: L1 free self-play fraction using human decks")
    parser.add_argument("--l2-max-replays-per-game", type=int, default=2, help="Live RL: max L2 same-seed counterfactual replays per human game")
    parser.add_argument("--l2-temp", type=float, default=0.45, help="Live RL: exploration temperature for L2 counterfactual replays")
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.games_per_iter < 2 or args.games_per_iter % 2 != 0:
        parser.error("--games-per-iter must be an even integer >= 2.")
    if args.workers < 1:
        parser.error("--workers must be >= 1.")
    if args.window_shards < 1:
        parser.error("--window-shards must be >= 1.")
    if args.eval_pairs < 1:
        parser.error("--eval-pairs must be >= 1.")
    if args.confirm_eval_pairs < 0:
        parser.error("--confirm-eval-pairs must be >= 0.")
    if args.patience < 0:
        parser.error("--patience must be >= 0.")
    if args.onnx_tol <= 0.0:
        parser.error("--onnx-tol must be > 0.")
    if args.onnx_rtol < 0.0:
        parser.error("--onnx-rtol must be >= 0.")
    if not (0.0 <= args.mirror_ratio <= 1.0):
        parser.error("--mirror-ratio must be in [0.0, 1.0].")

    harness = Path(args.harness)
    train_script = Path(__file__).resolve().parent / "train_pv_smoke.py"
    if not harness.exists():
        raise FileNotFoundError(f"Harness not found: {harness}")
    if not train_script.exists():
        raise FileNotFoundError(f"Trainer script not found: {train_script}")

    if args.deck_pool:
        dp_dir = Path(args.deck_pool)
        deck_list = sorted(dp_dir.glob("*.ydk"))
        if not deck_list:
            raise FileNotFoundError(f"No .ydk files found in --deck-pool: {dp_dir}")
    else:
        deck = Path(args.deck)
        if not deck.exists():
            raise FileNotFoundError(f"Deck not found: {deck}")
        deck_list = [deck]

    holdout_list: List[Path] = []
    if args.holdout_pool:
        hp_dir = Path(args.holdout_pool)
        holdout_list = sorted(hp_dir.glob("*.ydk"))
        if not holdout_list:
            raise FileNotFoundError(f"No .ydk files found in --holdout-pool: {hp_dir}")

    stress_list: List[Path] = []
    if args.pfsp and args.stress_pool:
        sp_dir = Path(args.stress_pool)
        if sp_dir.exists():
            stress_list = sorted(sp_dir.glob("*.ydk"))

    if args.init_checkpoint:
        args.init_pt = args.init_checkpoint

    seed_shards = _resolve_seed_shards(args.seed_shards)

    print(
        f"[decks] pool_size={len(deck_list)} holdout_size={len(holdout_list)} "
        f"stress_size={len(stress_list)} mirror_ratio={args.mirror_ratio:.2f} "
        f"arch={args.arch_preset} pfsp={args.pfsp} collect_agent={args.collect_agent} "
        f"confirm_eval_pairs={args.confirm_eval_pairs} seed_shards={len(seed_shards)}",
        flush=True,
    )

    work_dir = Path(args.work_dir)
    shards_dir = work_dir / "shards"
    models_dir = work_dir / "models"
    pool_dir = models_dir / "pool"
    runs_dir = work_dir / "runs"
    tmp_dir = work_dir / "tmp"
    state_path = work_dir / "state.json"
    metrics_path = work_dir / "metrics.csv"
    champion_pt = models_dir / "champion.pt"
    champion_onnx = models_dir / "champion.onnx"

    for d in (shards_dir, models_dir, pool_dir, runs_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)
    _cleanup_jsonl_in_dir(tmp_dir)

    session_t0 = time.monotonic()

    if args.resume:
        if not state_path.exists():
            raise FileNotFoundError(f"--resume requested but state file not found: {state_path}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if not champion_pt.exists() or not champion_onnx.exists():
            raise FileNotFoundError("Missing champion.pt or champion.onnx in work_dir/models/")
        if not seed_shards and state.get("seed_shards"):
            saved_seeds = [s for s in state.get("seed_shards", []) if Path(s).exists()]
            if saved_seeds:
                seed_shards = _resolve_seed_shards(saved_seeds)
                print(f"[resume] restored {len(seed_shards)} seed_shards from state.json", flush=True)
        elif seed_shards:
            state["seed_shards"] = [str(p) for p in seed_shards]
        start_iter = int(state["iter"]) + 1
        print(
            f"[resume] work_dir={work_dir} next_iter={start_iter} "
            f"champion_iter={state['champion_iter']} total_games={state['total_games']} "
            f"best_heur_wr={state['best_heuristic_wr']:.3f} pool={len(state.get('pool', []))}",
            flush=True,
        )
    else:
        if state_path.exists():
            raise RuntimeError(
                f"Existing state found at {state_path}. Pass --resume to continue or pick a new --work-dir."
            )
        init_pt = Path(args.init_pt)
        init_onnx = Path(args.init_onnx)
        if not init_pt.exists():
            raise FileNotFoundError(f"Initial checkpoint not found: {init_pt}")
        if not init_onnx.exists():
            raise FileNotFoundError(f"Initial ONNX not found: {init_onnx}")

        _atomic_copy(init_pt, champion_pt)
        _atomic_copy(init_onnx, champion_onnx)

        # Measure baseline win rate against ir_heuristic for fair promotion gating
        base_eval = _run_multi_deck_arena(
            harness=harness,
            decks=deck_list,
            total_pairs=args.eval_pairs,
            seed=args.seed_base - 1000,
            candidate_onnx=champion_onnx,
            opponent_kind="ir_heuristic",
            opponent_onnx=None,
            label="baseline_heur",
            workers=args.workers,
            rng=random.Random(args.seed_base - 1000),
        )
        base_heur_wr = float(base_eval.get("agent_a_win_rate", 0.0))
        state = {
            "iter": 0,
            "champion_iter": 0,
            "best_heuristic_wr": round(base_heur_wr, 6),
            "pool": [],
            "pfsp_stats": {},
            "seed_shards": [str(p) for p in seed_shards],
            "total_games": 0,
            "total_elapsed_sec": 0.0,
            "created_at": _utc_iso_now(),
            "updated_at": _utc_iso_now(),
        }
        _atomic_write_json(state_path, state)
        start_iter = 1
        print(
            f"[init] work_dir={work_dir} copied champion from {init_pt} / {init_onnx} | "
            f"baseline vs ir_heuristic={base_heur_wr:.3f} ({base_eval['total_games']}g, {base_eval['decks_used']} decks)",
            flush=True,
        )

    prior_elapsed_sec = float(state.get("total_elapsed_sec", 0.0))
    total_pairs = args.games_per_iter // 2
    keep_shards = max(args.window_shards, args.keep_shards)

    if start_iter > args.max_iters:
        print(
            f"[done] Already at iter={state['iter']} >= max_iters={args.max_iters}. Nothing to do.",
            flush=True,
        )
        return 0

    for it in range(start_iter, args.max_iters + 1):
        elapsed_h = (time.monotonic() - session_t0) / 3600.0
        if elapsed_h >= args.max_hours:
            print(
                f"[watchdog] Session reached max_hours ({elapsed_h:.3f}h >= {args.max_hours:.3f}h) "
                f"before iter {it}. Stopping cleanly.",
                flush=True,
            )
            break

        iter_t0 = time.monotonic()
        iter_tag = f"iter_{it:04d}"
        print(f"\n=== [{iter_tag}] start ({_utc_iso_now()}) ===", flush=True)
        rng = random.Random(args.seed_base + it * 9973)
        pool_paths = _resolve_pool_paths(work_dir, list(state.get("pool", [])))
        pfsp_stats = state.setdefault("pfsp_stats", {})

        # Step 0 (Live RL): Incremental scan of human 1v1 replays -> shards + valid decks + manifest
        live_rl_enabled = bool(args.live_human_dir)
        human_decks_now: List[Path] = []
        pending_l2: List[dict] = []
        if live_rl_enabled:
            h_in_dir = Path(args.live_human_dir)
            h_shards_dir = Path(args.human_shards_dir)
            h_decks_dir = Path(args.human_decks_dir)
            h_manifest = Path(args.human_manifest)
            try:
                scan_rep = _scan_human_replays(
                    python_exe=args.python,
                    harness=harness,
                    champion_onnx=champion_onnx,
                    live_human_dir=h_in_dir,
                    human_shards_dir=h_shards_dir,
                    human_decks_dir=h_decks_dir,
                    human_manifest=h_manifest,
                    gamma=args.gamma,
                    min_steps=6,
                )
                print(
                    f"  [live-scan] found={scan_rep.get('files_found', 0)} "
                    f"new={scan_rep.get('newly_exported', 0)} "
                    f"dedup={scan_rep.get('skipped_dedup', 0)} "
                    f"short={scan_rep.get('newly_skipped_short', 0)} "
                    f"total_samples={scan_rep.get('stats', {}).get('total_human_samples', 0)}",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [live-scan] warning: scan failed ({exc}); continuing iteration", flush=True)
            human_decks_now = _load_human_decks(h_decks_dir)
            pending_l2 = _load_pending_l2_replays(
                h_manifest,
                max_per_game=max(0, args.l2_max_replays_per_game),
                max_batch=max(1, min(8, args.workers)),
            )

        # Step 1: Multi-process mixed collection -> stream convert -> delete temp JSONLs
        plan = _build_collection_plan(
            iter_idx=it,
            total_pairs=total_pairs,
            workers=args.workers,
            seed_base=args.seed_base,
            champion_onnx=champion_onnx,
            pool_paths=pool_paths,
            decks=deck_list,
            mirror_ratio=args.mirror_ratio,
            rng=rng,
            pfsp=args.pfsp,
            pfsp_stats=pfsp_stats,
            stress_decks=stress_list,
            human_decks=human_decks_now if live_rl_enabled else None,
            l1_human_deck_ratio=args.l1_human_deck_ratio if live_rl_enabled else 0.0,
        )
        worker_jsonls: List[Path] = []
        collect_t0 = time.monotonic()
        collect_failed = False
        games_collected = 0
        draws_total = 0
        l2_completed_shas: List[str] = []

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool_exec:
                futs = {}
                for label, pairs, seed, d0, d1, p1_kind, p1_onnx in plan:
                    out_jsonl = tmp_dir / f"{iter_tag}_{label}.jsonl"
                    worker_jsonls.append(out_jsonl)
                    fut = pool_exec.submit(
                        _run_collection_batch,
                        harness,
                        d0,
                        d1,
                        pairs,
                        seed,
                        champion_onnx,
                        p1_kind,
                        p1_onnx,
                        args.temp,
                        args.gamma,
                        out_jsonl,
                        f"{iter_tag}:{label}",
                        args.collect_agent,
                        args.search_budget,
                        args.search_max_ms,
                    )
                    futs[fut] = (label, p1_kind, p1_onnx, "")
                for l2_i, l2_item in enumerate(pending_l2):
                    l2_label = f"l2_{l2_i}"
                    l2_jsonl = tmp_dir / f"{iter_tag}_{l2_label}.jsonl"
                    worker_jsonls.append(l2_jsonl)
                    l2_fut = pool_exec.submit(
                        _run_collection_batch,
                        harness,
                        l2_item["deck0"],
                        l2_item["deck1"],
                        1,
                        l2_item["seed"],
                        champion_onnx,
                        "onnx_pv",
                        champion_onnx,
                        args.l2_temp,
                        args.gamma,
                        l2_jsonl,
                        f"{iter_tag}:{l2_label}",
                        args.collect_agent,
                        args.search_budget,
                        args.search_max_ms,
                    )
                    futs[l2_fut] = (l2_label, "l2_cf", champion_onnx, l2_item["sha"])
                for fut in concurrent.futures.as_completed(futs):
                    label, p1_kind, p1_onnx, l2_sha = futs[fut]
                    res = fut.result()
                    g_cnt = int(res.get("total_games", 0))
                    games_collected += g_cnt
                    draws_total += int(res.get("draws_or_unresolved", 0))
                    if l2_sha:
                        l2_completed_shas.append(l2_sha)
                    if args.pfsp and p1_kind == "onnx_pv" and p1_onnx is not None and label.startswith("pool_"):
                        _update_pfsp_stat(
                            pfsp_stats,
                            p1_onnx.name,
                            float(res.get("agent_a_wins", 0.0)),
                            g_cnt,
                        )
                    elif args.pfsp and p1_kind == "ir_heuristic":
                        _update_pfsp_stat(
                            pfsp_stats,
                            "ir_heuristic",
                            float(res.get("agent_a_wins", 0.0)),
                            g_cnt,
                        )
                    if len(plan) <= 8:
                        tt_info = ""
                        if args.collect_agent == "neural_search":
                            tt_info = (
                                f" tt={res.get('tt_hits', 0)}"
                                f" fold={res.get('folded_actions', 0)}"
                                f" elide={res.get('elided_searches', 0)}"
                            )
                        print(
                            f"  [collect] {res['_label']} games={res['total_games']} "
                            f"draws={res.get('draws_or_unresolved', 0)} "
                            f"wrA={res.get('agent_a_win_rate', 0.0):.3f}{tt_info} t={res['_wall_s']}s",
                            flush=True,
                        )
            if len(plan) > 8:
                print(
                    f"  [collect] {len(plan)} matchup batches completed: "
                    f"games={games_collected} draws={draws_total}",
                    flush=True,
                )
        except Exception as exc:
            collect_failed = True
            print(f"  [error] Step 1 collection failed for {iter_tag}: {exc}", flush=True)
            _cleanup_jsonl_in_dir(tmp_dir)

        if collect_failed:
            print(f"  [skip] Skipping {iter_tag} to preserve healthy champion.", flush=True)
            continue

        if live_rl_enabled and l2_completed_shas:
            _mark_l2_done(Path(args.human_manifest), l2_completed_shas)
            print(f"  [live-l2] completed {len(l2_completed_shas)} counterfactual replay pairs (temp={args.l2_temp})", flush=True)

        shard_path = shards_dir / f"{iter_tag}.csr.npz"
        merged_jsonl = tmp_dir / f"{iter_tag}_merged.jsonl"
        try:
            conv_stats = _stream_merge_and_convert(
                python_exe=args.python,
                train_script=train_script,
                worker_jsonls=worker_jsonls,
                merged_jsonl=merged_jsonl,
                shard_path=shard_path,
            )
        except Exception as exc:
            print(f"  [error] CSR conversion failed for {iter_tag}: {exc}", flush=True)
            shard_path.unlink(missing_ok=True)
            _cleanup_jsonl_in_dir(tmp_dir)
            continue

        collect_sec = round(time.monotonic() - collect_t0, 2)
        shard_samples = int(conv_stats.get("total_samples", 0))
        shard_mb = float(conv_stats.get("cache_size_mb", 0.0))
        print(
            f"  [shard] {shard_path.name} samples={shard_samples} matches={conv_stats.get('total_matches')} "
            f"size={shard_mb:.2f}MB draws={draws_total} collect_s={collect_sec:.1f}s",
            flush=True,
        )

        # Check time budget before GPU training
        elapsed_h = (time.monotonic() - session_t0) / 3600.0
        if elapsed_h >= args.max_hours:
            print(
                f"[watchdog] Session reached max_hours ({elapsed_h:.3f}h >= {args.max_hours:.3f}h) "
                f"before training {iter_tag}. Keeping shard and stopping cleanly.",
                flush=True,
            )
            break

        # Step 2: Sliding-window GPU Advantage-Weighted training + ONNX check
        all_shards = sorted(shards_dir.glob("iter_*.csr.npz"))
        window_shards = _select_training_shards(all_shards, seed_shards, args.window_shards)
        run_dir = runs_dir / iter_tag
        rem_minutes = max(1.0, (args.max_hours - elapsed_h) * 60.0)
        try:
            train_summary = _run_training(
                python_exe=args.python,
                train_script=train_script,
                shard_paths=window_shards,
                init_pt=champion_pt,
                run_dir=run_dir,
                epochs=args.epochs,
                patience=args.patience,
                onnx_tol=args.onnx_tol,
                onnx_rtol=args.onnx_rtol,
                batch_size=args.batch_size,
                lr=args.lr,
                max_samples=args.max_samples,
                max_minutes=min(30.0, rem_minutes),
                seed=args.seed_base + it * 31,
                arch_preset=args.arch_preset,
                amp=args.amp,
                human_shards_dir=args.human_shards_dir if live_rl_enabled else "",
                human_mix_ratio=args.human_mix_ratio,
                human_max_repeats=args.human_max_repeats,
                human_awr_beta=args.human_awr_beta,
                human_awr_clip=args.human_awr_clip,
            )
        except Exception as exc:
            print(f"  [error] Step 2 training failed for {iter_tag}: {exc}", flush=True)
            continue

        pool_samples = int(train_summary.get("dataset", {}).get("total_samples", 0))
        train_sec = float(train_summary.get("total_train_s", train_summary.get("_wall_s", 0.0)))
        best_val_loss = float(train_summary.get("best_val_loss", 0.0))
        history = train_summary.get("history", [])
        val_acc = float(history[-1].get("val_policy_acc_multi", 0.0)) if history else 0.0
        if history:
            best_ep = min(history, key=lambda r: float(r.get("val_total", 1e9)))
            val_acc = float(best_ep.get("val_policy_acc_multi", val_acc))
        onnx_err = float(train_summary.get("onnx", {}).get("max_abs_err", 0.0))

        # Step 3: Swap-seats Arena Gating (--nn-temp 0.0)
        cand_pt = run_dir / "best.pt"
        cand_onnx = run_dir / "candidate.onnx"
        rand_pairs = max(5, args.eval_pairs // 2)
        arena_seed = args.seed_base + it * 100000 + 80000
        arena_t0 = time.monotonic()

        try:
            arena_rng = random.Random(arena_seed)
            r_champ = _run_multi_deck_arena(
                harness, deck_list, args.eval_pairs, arena_seed,
                cand_onnx, "onnx_pv", champion_onnx, f"{iter_tag}:vs_champ",
                args.workers, arena_rng,
            )
            r_heur = _run_multi_deck_arena(
                harness, deck_list, args.eval_pairs, arena_seed + 1000,
                cand_onnx, "ir_heuristic", None, f"{iter_tag}:vs_heur",
                args.workers, arena_rng,
            )
            r_rand = _run_multi_deck_arena(
                harness, deck_list, rand_pairs, arena_seed + 2000,
                cand_onnx, "random", None, f"{iter_tag}:vs_rand",
                args.workers, arena_rng,
            )
            holdout_heur_wr = -1.0
            if holdout_list:
                r_hold = _run_multi_deck_arena(
                    harness, holdout_list, len(holdout_list), arena_seed + 3000,
                    cand_onnx, "ir_heuristic", None, f"{iter_tag}:holdout",
                    args.workers, random.Random(arena_seed + 3000),
                )
                holdout_heur_wr = float(r_hold.get("agent_a_win_rate", 0.0))
        except Exception as exc:
            print(f"  [error] Step 3 arena failed for {iter_tag}: {exc}", flush=True)
            continue

        arena_sec = round(time.monotonic() - arena_t0, 2)
        vs_champ_wr = float(r_champ.get("agent_a_win_rate", 0.0))
        vs_heur_wr = float(r_heur.get("agent_a_win_rate", 0.0))
        vs_rand_wr = float(r_rand.get("agent_a_win_rate", 0.0))

        prev_best_heur = float(state.get("best_heuristic_wr", 0.0))
        gate = _evaluate_promotion_gate(
            vs_champ_wr=vs_champ_wr,
            vs_heur_wr=vs_heur_wr,
            vs_rand_wr=vs_rand_wr,
            promote_threshold=args.promote_threshold,
            prev_best_heur=prev_best_heur,
        )
        rand_floor = gate["rand_floor"]
        heur_floor = gate["heur_floor"]
        raw_promote = gate["raw_promote"]
        promoted = gate["promoted"]

        need_confirm, confirm_reason = _should_confirm_arena(
            vs_champ_wr=vs_champ_wr,
            vs_heur_wr=vs_heur_wr,
            vs_rand_wr=vs_rand_wr,
            promote_threshold=args.promote_threshold,
            prev_best_heur=prev_best_heur,
            confirm_eval_pairs=args.confirm_eval_pairs,
        )
        if need_confirm:
            confirm_seed = arena_seed + 10000
            confirm_rand_pairs = (
                args.confirm_eval_pairs
                if vs_rand_wr < rand_floor
                else max(5, args.confirm_eval_pairs // 2)
            )
            print(
                f"  [arena-confirm] triggered ({confirm_reason}): "
                f"stage1 vs_champ={vs_champ_wr:.3f} ({r_champ['agent_a_wins']}/{r_champ['total_games']}) "
                f"vs_heur={vs_heur_wr:.3f} ({r_heur['agent_a_wins']}/{r_heur['total_games']}) "
                f"vs_rand={vs_rand_wr:.3f} ({r_rand['agent_a_wins']}/{r_rand['total_games']}) -> "
                f"running +{args.confirm_eval_pairs}p (rand +{confirm_rand_pairs}p) seed={confirm_seed}",
                flush=True,
            )
            try:
                confirm_rng = random.Random(confirm_seed)
                r2_champ = _run_multi_deck_arena(
                    harness, deck_list, args.confirm_eval_pairs, confirm_seed,
                    cand_onnx, "onnx_pv", champion_onnx, f"{iter_tag}:confirm_champ",
                    args.workers, confirm_rng,
                )
                r2_heur = _run_multi_deck_arena(
                    harness, deck_list, args.confirm_eval_pairs, confirm_seed + 1000,
                    cand_onnx, "ir_heuristic", None, f"{iter_tag}:confirm_heur",
                    args.workers, confirm_rng,
                )
                r2_rand = _run_multi_deck_arena(
                    harness, deck_list, confirm_rand_pairs, confirm_seed + 2000,
                    cand_onnx, "random", None, f"{iter_tag}:confirm_rand",
                    args.workers, confirm_rng,
                )
                r_champ = _merge_arena_results(r_champ, r2_champ)
                r_heur = _merge_arena_results(r_heur, r2_heur)
                r_rand = _merge_arena_results(r_rand, r2_rand)
                vs_champ_wr = float(r_champ["agent_a_win_rate"])
                vs_heur_wr = float(r_heur["agent_a_win_rate"])
                vs_rand_wr = float(r_rand["agent_a_win_rate"])
                gate = _evaluate_promotion_gate(
                    vs_champ_wr=vs_champ_wr,
                    vs_heur_wr=vs_heur_wr,
                    vs_rand_wr=vs_rand_wr,
                    promote_threshold=args.promote_threshold,
                    prev_best_heur=prev_best_heur,
                )
                raw_promote = gate["raw_promote"]
                promoted = gate["promoted"]
                arena_sec = round(time.monotonic() - arena_t0, 2)
                print(
                    f"  [arena-confirm] merged: "
                    f"vs_champ={vs_champ_wr:.3f} ({r_champ['agent_a_wins']}/{r_champ['total_games']}) "
                    f"vs_heur={vs_heur_wr:.3f} ({r_heur['agent_a_wins']}/{r_heur['total_games']}) "
                    f"vs_rand={vs_rand_wr:.3f} ({r_rand['agent_a_wins']}/{r_rand['total_games']}) | "
                    f"final_promoted={promoted}",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [error] Step 3 confirmation arena failed for {iter_tag}: {exc}", flush=True)
                continue

        if raw_promote and not promoted:
            print(
                f"  [arena] promote_blocked_by_floor: vs_champ={vs_champ_wr:.3f} "
                f"vs_heur={vs_heur_wr:.3f} (floor={heur_floor:.3f}) "
                f"vs_rand={vs_rand_wr:.3f} (floor={rand_floor:.3f})",
                flush=True,
            )

        if promoted:
            _atomic_copy(cand_pt, champion_pt)
            _atomic_copy(cand_onnx, champion_onnx)
            pool_copy = pool_dir / f"champ_{iter_tag}.onnx"
            _atomic_copy(cand_onnx, pool_copy)
            rel_pool = pool_copy.relative_to(work_dir).as_posix()
            pool_list = list(state.get("pool", []))
            if rel_pool not in pool_list:
                pool_list.append(rel_pool)
            state["pool"] = pool_list
            state["champion_iter"] = it
            state["best_heuristic_wr"] = round(max(prev_best_heur, vs_heur_wr), 6)

        # Step 4: Persist metrics.csv, state.json, and prune old shards
        state["iter"] = it
        state["total_games"] = int(state.get("total_games", 0)) + games_collected
        session_elapsed_sec = time.monotonic() - session_t0
        total_elapsed_sec = prior_elapsed_sec + session_elapsed_sec
        state["total_elapsed_sec"] = round(total_elapsed_sec, 2)
        state["updated_at"] = _utc_iso_now()
        _atomic_write_json(state_path, state)

        total_elapsed_hours = total_elapsed_sec / 3600.0
        row = {
            "iter": it,
            "timestamp": state["updated_at"],
            "games_collected": games_collected,
            "total_games": state["total_games"],
            "shard_samples": shard_samples,
            "pool_samples": pool_samples,
            "train_sec": round(train_sec, 2),
            "best_val_loss": round(best_val_loss, 6),
            "val_acc": round(val_acc, 4),
            "onnx_err": f"{onnx_err:.3e}",
            "vs_champ_wr": round(vs_champ_wr, 4),
            "vs_heur_wr": round(vs_heur_wr, 4),
            "vs_rand_wr": round(vs_rand_wr, 4),
            "holdout_heur_wr": round(holdout_heur_wr, 4) if holdout_heur_wr >= 0.0 else -1,
            "deck_pool_size": len(deck_list),
            "promoted": int(promoted),
            "elapsed_hours": round(total_elapsed_hours, 4),
        }
        _append_metrics_row(metrics_path, row)

        pruned = _prune_old_shards(shards_dir, keep_shards)
        _cleanup_jsonl_in_dir(tmp_dir)
        if args.tournament_every > 0 and (it % args.tournament_every == 0):
            t_script = Path(__file__).resolve().parent / "run_tournament.py"
            t_out = work_dir / "tournaments" / iter_tag
            if t_script.exists():
                print(f"  [tournament] running M8 check -> {t_out}", flush=True)
                subprocess.run(
                    [
                        args.python, str(t_script),
                        "--preset", "m8_stress",
                        "--out-dir", str(t_out),
                        "--model", str(champion_onnx),
                    ],
                    check=False,
                )
        iter_wall_s = round(time.monotonic() - iter_t0, 2)
        hold_str = f"{holdout_heur_wr:.3f}" if holdout_heur_wr >= 0.0 else "N/A"
        print(
            f"[{iter_tag}] done in {iter_wall_s:.1f}s "
            f"(collect={collect_sec:.1f}s train={train_sec:.1f}s arena={arena_sec:.1f}s) | "
            f"decks={len(deck_list)} pool={pool_samples} val_loss={best_val_loss:.4f} acc={val_acc:.3f} onnx={onnx_err:.2e} | "
            f"vs_champ={vs_champ_wr:.3f} vs_heur={vs_heur_wr:.3f} vs_rand={vs_rand_wr:.3f} holdout={hold_str} | "
            f"promoted={promoted} champ_iter={state['champion_iter']} pruned={pruned} "
            f"elapsed={total_elapsed_hours:.3f}h",
            flush=True,
        )

    _cleanup_jsonl_in_dir(tmp_dir)
    print(
        f"\n[loop-exit] iter={state['iter']} champion_iter={state['champion_iter']} "
        f"total_games={state['total_games']} best_heur_wr={state['best_heuristic_wr']:.3f} "
        f"metrics={metrics_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
