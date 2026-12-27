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
import atexit
import concurrent.futures
import csv
import datetime as dt
import glob
import json
import math
import os
import queue
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from deck_manager import DeckTierPool  # noqa: E402
from league_manager import LeagueManager, OpponentPick  # noqa: E402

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
    "going_first_winrate",
    "going_second_winrate",
    "avg_turns",
    "stall_timeout_rate",
    "rollout_throughput",
    "league_pool_size",
    "deck_pool_size",
    "promoted",
    "elapsed_hours",
]

_ITER_SHARD_RE = re.compile(r"^iter_(\d+)\.csr\.npz$")


@dataclass
class LeagueConfig:
    """Centralized hyperparameters for the decoupled 3-layer hybrid league."""

    max_turns: int = 25
    self_ratio: float = 0.40
    pfsp_ratio: float = 0.40
    baseline_ratio: float = 0.20
    pfsp_power: float = 2.0
    pfsp_eps: float = 0.05
    pfsp_ema_alpha: float = 0.20
    max_pool_size: int = 24
    anchor_interval: int = 10
    meta_vs_meta_ratio: float = 0.50
    meta_vs_offmeta_ratio: float = 0.30
    mirror_deck_ratio: float = 0.20
    deck_tiers_file: str = ""
    eval_interval: int = 5
    gate_min_bo3_wr: float = 0.52
    gate_min_going_second_wr: float = 0.38
    gate_max_second_drop: float = 0.15
    gate_min_holdout_wr: float = 0.40
    tournament_preset: str = "m8_stress"
    tournament_config: str = ""
    tournament_swiss_rounds: int = 2
    tournament_top_cut: int = 4
    async_stream_rollout: bool = True
    shuffle_fixed_from_iter: Optional[int] = None


def _derive_seed64(base_seed: int, iter_idx: int, pair_idx: int) -> int:
    """Deterministic 64-bit SplitMix64 seed derivation preventing cross-pair collisions."""
    x = (
        (int(base_seed) & 0xFFFFFFFFFFFFFFFF)
        ^ ((int(iter_idx) & 0xFFFFFFFF) * 0x9E3779B97F4A7C15)
        ^ ((int(pair_idx) & 0xFFFFFFFF) * 0xBF58476D1CE4E5B9)
    ) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def _filter_clean_shards(
    shards: List[Path],
    shuffle_fixed_from_iter: Optional[int],
) -> Tuple[List[Path], List[Path]]:
    """Quarantine historical pre-shuffle shards without deleting files on disk."""
    if shuffle_fixed_from_iter is None or shuffle_fixed_from_iter <= 0:
        return list(shards), []
    clean: List[Path] = []
    quarantined: List[Path] = []
    for sp in shards:
        m = _ITER_SHARD_RE.match(sp.name)
        if m and int(m.group(1)) < int(shuffle_fixed_from_iter):
            quarantined.append(sp)
        else:
            clean.append(sp)
    return clean, quarantined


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


def _atomic_copy_pool_model(onnx_src: Path, onnx_dst: Path, pt_src: Optional[Path] = None) -> Optional[Path]:
    """Atomically copy an ONNX snapshot into models/pool/ and sync its sibling .pt when present."""
    _atomic_copy(onnx_src, onnx_dst)
    cand_pt: Optional[Path] = None
    if pt_src is not None and pt_src.is_file():
        cand_pt = pt_src
    else:
        sibling_pt = onnx_src.with_suffix(".pt")
        if sibling_pt.is_file():
            cand_pt = sibling_pt
    if cand_pt is not None:
        pt_dst = onnx_dst.with_suffix(".pt")
        _atomic_copy(cand_pt, pt_dst)
        return pt_dst
    return None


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
        first_err_match = res.get("first_script_error_match")
        if script_err > 0 and isinstance(first_err_match, dict) and first_err_match:
            detail += f" | first_script_error_match={json.dumps(first_err_match, ensure_ascii=False)}"
        if stderr_text and stderr_text.strip():
            err_lines = [ln.strip() for ln in stderr_text.splitlines() if "[ocgcore error]" in ln]
            snippet = " | ".join(err_lines) if err_lines else stderr_text.strip()
            detail += f" | stderr={snippet[-600:]}"
        raise RuntimeError(
            f"Invariant violation in {label}: "
            f"retry_count={retries}, script_errors={script_err}, fog_of_war_violations={fow}{detail}"
        )


def _resolve_pt_for_onnx(onnx_path: Path | None, work_dir: Path | None = None) -> Path | None:
    if onnx_path is None:
        return None
    cand = onnx_path.with_suffix(".pt")
    if cand.is_file():
        return cand
    if work_dir is not None:
        name = onnx_path.stem
        if name.startswith("champ_iter_"):
            it_tag = name[len("champ_") :]
            run_pt = work_dir / "runs" / it_tag / "best.pt"
            if run_pt.is_file():
                return run_pt
        if name == "champion":
            cp = work_dir / "models" / "champion.pt"
            if cp.is_file():
                return cp
    return None


class _ShmBatchInferSession:
    """Context manager managing a Python PyTorch CUDA batch_infer_server.py lifecycle."""

    def __init__(
        self,
        python_exe: str,
        model_map: Dict[int, Path],
        *,
        arch_preset: str = "entity_crossattn_v1",
        precision: str = "fp32",
        batch_wait_us: int = 400,
        target_batch: int = 8,
        shm_prefix: str = "ygo_m14",
        max_slots: int = 32,
        ready_timeout_s: float = 60.0,
    ) -> None:
        self.python_exe = python_exe
        self.model_map = dict(model_map)
        self.arch_preset = arch_preset
        self.precision = precision
        self.batch_wait_us = batch_wait_us
        self.target_batch = target_batch
        self.shm_name = f"{shm_prefix}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        self.max_slots = max_slots
        self.ready_timeout_s = ready_timeout_s
        self.proc: Optional[subprocess.Popen[str]] = None
        self.ready_info: Dict[str, Any] = {}
        self.shutdown_info: Dict[str, Any] = {}
        self.slots: "queue.Queue[int]" = queue.Queue()
        for sid in range(max_slots):
            self.slots.put(sid)

    def acquire_slot(self) -> int:
        return self.slots.get()

    def release_slot(self, slot_id: int) -> None:
        self.slots.put(slot_id)

    def __enter__(self) -> "_ShmBatchInferSession":
        server_script = _SCRIPT_DIR / "batch_infer_server.py"
        model_args = [f"{mid}={p}" for mid, p in sorted(self.model_map.items())]
        cmd = [
            self.python_exe,
            str(server_script),
            "--shm-name", self.shm_name,
            "--models", *model_args,
            "--arch-preset", self.arch_preset,
            "--precision", self.precision,
            "--batch-wait-us", str(self.batch_wait_us),
            "--target-batch", str(self.target_batch),
            "--exit-on-stdin-eof",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=_worker_env(),
        )
        t0 = time.monotonic()
        while True:
            if self.proc.poll() is not None:
                err_out = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"batch_infer_server exited prematurely (rc={self.proc.returncode}): {err_out[-600:]}")
            if (time.monotonic() - t0) > self.ready_timeout_s:
                self.__exit__(None, None, None)
                raise TimeoutError(f"batch_infer_server ready handshake timed out ({self.ready_timeout_s}s)")
            assert self.proc.stdout is not None
            line = self.proc.stdout.readline()
            if not line:
                continue
            try:
                msg = json.loads(line.strip())
            except json.JSONDecodeError:
                continue
            if msg.get("event") == "ready":
                self.ready_info = msg
                print(
                    f"[shm-infer] ready pid={msg.get('pid')} device={msg.get('device')} "
                    f"precision={msg.get('precision')} cuda_graph={msg.get('cuda_graph')} "
                    f"target_batch={msg.get('target_batch')} vram={msg.get('vram_mb')}MB",
                    flush=True,
                )
                break
            if msg.get("event") == "error":
                self.__exit__(None, None, None)
                raise RuntimeError(f"batch_infer_server startup error: {msg.get('error')}")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.write("stop\n")
                proc.stdin.flush()
                proc.stdin.close()
        except Exception:
            pass
        try:
            out_tail, _err_tail = proc.communicate(timeout=10.0)
            for ln in (out_tail or "").splitlines():
                try:
                    msg = json.loads(ln.strip())
                    if msg.get("event") == "shutdown":
                        self.shutdown_info = msg
                except json.JSONDecodeError:
                    pass
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)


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
    max_turns: int = 0,
    shm_sess: Optional[_ShmBatchInferSession] = None,
    p0_model_id: int = 0,
    p1_model_id: Optional[int] = None,
    root_search: str = "puct",
    pcr_full_prob: float = 1.0,
    pcr_fast_temp: float = 0.85,
    gumbel_m: int = 8,
    gumbel_c_visit: float = 50.0,
    gumbel_c_scale: float = 1.0,
) -> dict:
    cmd = [
        str(harness),
        "--matches", str(pairs),
        "--swap-seats",
        "--match-format", "bo1",
        "--seed", str(seed),
        "--deck0", str(deck0),
        "--deck1", str(deck1),
        "--p0-agent", collect_agent,
        "--p1-agent", p1_kind,
        "--nn-temp", f"{nn_temp:.4f}",
        "--gamma", f"{gamma:.6f}",
        "--dump-dataset", str(out_jsonl),
    ]
    if max_turns > 0:
        cmd.extend(["--max-turns", str(max_turns)])
    if collect_agent == "neural_search" or p1_kind == "neural_search":
        cmd.extend([
            "--search-budget", str(search_budget),
            "--search-max-ms", f"{search_max_ms:.2f}",
            "--root-search", str(root_search),
            "--pcr-full-prob", f"{pcr_full_prob:.4f}",
            "--pcr-fast-temp", f"{pcr_fast_temp:.4f}",
            "--gumbel-m", str(gumbel_m),
            "--gumbel-c-visit", f"{gumbel_c_visit:.3f}",
            "--gumbel-c-scale", f"{gumbel_c_scale:.3f}",
        ])

    use_shm_p0 = shm_sess is not None and p0_model_id in shm_sess.model_map
    use_shm_p1 = p1_kind not in ("onnx_pv", "neural_search") or (
        shm_sess is not None and p1_model_id is not None and p1_model_id in shm_sess.model_map
    )
    use_shm = use_shm_p0 and use_shm_p1

    slot_id: Optional[int] = None
    if use_shm:
        assert shm_sess is not None
        slot_id = shm_sess.acquire_slot()
        cmd.extend(["--infer-shm", shm_sess.shm_name, "--infer-slot", str(slot_id), "--infer-model-id", str(p0_model_id)])
        if p1_kind in ("onnx_pv", "neural_search") and p1_model_id is not None:
            cmd.extend(["--p1-infer-model-id", str(p1_model_id)])
    else:
        cmd.extend(["--p0-onnx-model", str(p0_onnx)])
        if p1_kind in ("onnx_pv", "neural_search"):
            if p1_onnx is None:
                raise ValueError(f"p1_onnx is required when p1_kind={p1_kind} ({label})")
            cmd.extend(["--p1-onnx-model", str(p1_onnx)])

    try:
        t0 = time.monotonic()
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=_worker_env(),
        )
        elapsed_s = round(time.monotonic() - t0, 2)
    finally:
        if slot_id is not None and shm_sess is not None:
            shm_sess.release_slot(slot_id)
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
    max_turns: int = 0,
    shm_sess: Optional[_ShmBatchInferSession] = None,
    cand_model_id: int = 0,
    opp_model_id: Optional[int] = None,
) -> dict:
    cmd = [
        str(harness),
        "--matches", str(pairs),
        "--swap-seats",
        "--match-format", "bo1",
        "--seed", str(seed),
        "--deck0", str(deck0),
        "--deck1", str(deck1),
        "--p0-agent", "onnx_pv",
        "--p1-agent", opponent_kind,
        "--nn-temp", "0.0",
    ]
    if max_turns > 0:
        cmd.extend(["--max-turns", str(max_turns)])

    use_shm_p0 = shm_sess is not None and cand_model_id in shm_sess.model_map
    use_shm_p1 = opponent_kind != "onnx_pv" or (
        shm_sess is not None and opp_model_id is not None and opp_model_id in shm_sess.model_map
    )
    use_shm = use_shm_p0 and use_shm_p1

    slot_id: Optional[int] = None
    if use_shm:
        assert shm_sess is not None
        slot_id = shm_sess.acquire_slot()
        cmd.extend(["--infer-shm", shm_sess.shm_name, "--infer-slot", str(slot_id), "--infer-model-id", str(cand_model_id)])
        if opponent_kind == "onnx_pv" and opp_model_id is not None:
            cmd.extend(["--p1-infer-model-id", str(opp_model_id)])
    else:
        cmd.extend(["--p0-onnx-model", str(candidate_onnx)])
        if opponent_kind == "onnx_pv":
            if opponent_onnx is None:
                raise ValueError(f"opponent_onnx is required for {label}")
            cmd.extend(["--p1-onnx-model", str(opponent_onnx)])

    try:
        t0 = time.monotonic()
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=_worker_env(),
        )
        elapsed_s = round(time.monotonic() - t0, 2)
    finally:
        if slot_id is not None and shm_sess is not None:
            shm_sess.release_slot(slot_id)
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
    max_turns: int = 0,
    shm_sess: Optional[_ShmBatchInferSession] = None,
    cand_model_id: int = 0,
    opp_model_id: Optional[int] = None,
) -> dict:
    """Evaluate candidate across multiple decks (mirror deck0==deck1 with --swap-seats
    so seat order is balanced and deck strength variance cancels out).
    """
    if len(decks) == 1:
        r = _run_arena_eval(
            harness, decks[0], decks[0], total_pairs, seed,
            candidate_onnx, opponent_kind, opponent_onnx, label,
            max_turns=max_turns,
            shm_sess=shm_sess,
            cand_model_id=cand_model_id,
            opp_model_id=opp_model_id,
        )
        gf_g = int(r.get("going_first_games_a", 0))
        gf_w = int(r.get("going_first_wins_a", 0))
        gs_g = int(r.get("going_second_games_a", 0))
        gs_w = int(r.get("going_second_wins_a", 0))
        st_c = int(r.get("stall_timeout_count", 0))
        tg = max(1, int(r.get("total_games", 0)))
        return {
            "agent_a_wins": int(r.get("agent_a_wins", 0)),
            "total_games": int(r.get("total_games", 0)),
            "agent_a_win_rate": float(r.get("agent_a_win_rate", 0.0)),
            "draws": int(r.get("draws_or_unresolved", 0)),
            "decks_used": 1,
            "going_first_wins_a": gf_w,
            "going_first_games_a": gf_g,
            "going_first_winrate": (gf_w / gf_g) if gf_g > 0 else -1.0,
            "going_second_wins_a": gs_w,
            "going_second_games_a": gs_g,
            "going_second_winrate": (gs_w / gs_g) if gs_g > 0 else -1.0,
            "stall_timeout_count": st_c,
            "stall_timeout_rate": st_c / tg,
            "avg_turns": float(r.get("avg_turns", 0.0)),
        }

    n_slots = min(len(decks), max(1, total_pairs))
    chosen = rng.sample(decks, k=n_slots) if len(decks) > n_slots else list(decks[:n_slots])
    pair_alloc = _split_pairs(total_pairs, len(chosen))
    wins = 0
    games = 0
    draws = 0
    gf_w = gf_g = gs_w = gs_g = st_c = 0
    turn_sum = 0.0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, len(chosen)))) as ex:
        futs = []
        for idx, (dk, npairs) in enumerate(zip(chosen, pair_alloc)):
            futs.append(
                ex.submit(
                    _run_arena_eval,
                    harness, dk, dk, npairs, _derive_seed64(seed, idx, 0),
                    candidate_onnx, opponent_kind, opponent_onnx, f"{label}:{dk.stem}",
                    max_turns, shm_sess, cand_model_id, opp_model_id,
                )
            )
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            g_cnt = int(r.get("total_games", 0))
            wins += int(r.get("agent_a_wins", 0))
            games += g_cnt
            draws += int(r.get("draws_or_unresolved", 0))
            gf_w += int(r.get("going_first_wins_a", 0))
            gf_g += int(r.get("going_first_games_a", 0))
            gs_w += int(r.get("going_second_wins_a", 0))
            gs_g += int(r.get("going_second_games_a", 0))
            st_c += int(r.get("stall_timeout_count", 0))
            turn_sum += float(r.get("avg_turns", 0.0)) * g_cnt
    return {
        "agent_a_wins": wins,
        "total_games": games,
        "agent_a_win_rate": wins / max(1, games),
        "draws": draws,
        "decks_used": len(chosen),
        "going_first_wins_a": gf_w,
        "going_first_games_a": gf_g,
        "going_first_winrate": (gf_w / gf_g) if gf_g > 0 else -1.0,
        "going_second_wins_a": gs_w,
        "going_second_games_a": gs_g,
        "going_second_winrate": (gs_w / gs_g) if gs_g > 0 else -1.0,
        "stall_timeout_count": st_c,
        "stall_timeout_rate": st_c / max(1, games),
        "avg_turns": turn_sum / max(1, games),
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
    aux_loss_weight: float = 0.15,
    value_loss_weight: float = 1.0,
    priv_loss_weight: float = 0.5,
    priv_distill_alpha: float = 0.35,
    card_text_emb: str = "data/cache/card_text_emb.npz",
    dropout: float = 0.1,
    weight_decay: float = 1e-4,
    human_shards_dir: str = "",
    human_mix_ratio: float = 0.15,
    human_max_repeats: int = 3,
    human_awr_beta: float = 0.5,
    human_awr_clip: str = "0.05,4.0",
    correction_shard: str = "",
    correction_mix_ratio: float = 0.04,
    correction_max_repeats: int = 5,
    correction_label_smoothing: float = 0.05,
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
        "--aux-loss-weight", f"{aux_loss_weight:g}",
        "--value-loss-weight", f"{value_loss_weight:g}",
        "--priv-loss-weight", f"{priv_loss_weight:g}",
        "--priv-distill-alpha", f"{priv_distill_alpha:g}",
        "--card-text-emb", str(card_text_emb),
        "--dropout", f"{dropout:g}",
        "--weight-decay", f"{weight_decay:g}",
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
    if correction_shard and correction_mix_ratio > 0.0 and correction_max_repeats > 0:
        cpath = Path(correction_shard)
        if cpath.is_file():
            cmd.extend([
                "--correction-shard", str(cpath.as_posix()),
                "--correction-mix-ratio", f"{correction_mix_ratio:g}",
                "--correction-max-repeats", str(correction_max_repeats),
                "--correction-label-smoothing", f"{correction_label_smoothing:g}",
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
            if line.startswith(("[train]", "[dataset]", "[human-mix]", "[correction-mix]", "[epoch", "[early-stop]", "[onnx]", "[watchdog]", "[done]", "[init]")):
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
    if metrics_path.exists() and metrics_path.stat().st_size > 0:
        with metrics_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            existing_fields = list(reader.fieldnames or [])
            if existing_fields != METRICS_HEADER:
                old_rows = list(reader)
                merged_rows = old_rows + [row]
                tmp = metrics_path.with_suffix(".csv.tmp")
                with tmp.open("w", encoding="utf-8", newline="") as wf:
                    writer = csv.DictWriter(wf, fieldnames=METRICS_HEADER, extrasaction="ignore")
                    writer.writeheader()
                    for r in merged_rows:
                        writer.writerow({k: r.get(k, "") for k in METRICS_HEADER})
                replaced = False
                for _attempt in range(10):
                    try:
                        os.replace(tmp, metrics_path)
                        replaced = True
                        break
                    except PermissionError:
                        time.sleep(0.15)
                if not replaced:
                    # Windows fallback when a read-only viewer (e.g. WebUI) holds metrics.csv open
                    content = tmp.read_text(encoding="utf-8")
                    with metrics_path.open("r+", encoding="utf-8", newline="") as rf:
                        rf.seek(0)
                        rf.write(content)
                        rf.truncate()
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                return
        for _attempt in range(10):
            try:
                with metrics_path.open("a", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=METRICS_HEADER, extrasaction="ignore")
                    writer.writerow({k: row.get(k, "") for k in METRICS_HEADER})
                return
            except PermissionError:
                time.sleep(0.15)
        with metrics_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=METRICS_HEADER, extrasaction="ignore")
            writer.writerow({k: row.get(k, "") for k in METRICS_HEADER})
        return
    with metrics_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_HEADER, extrasaction="ignore")
        writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in METRICS_HEADER})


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


def _resolve_warm_start_init(
    champion_pt: Path,
    latest_pt: Path,
    warm_start_latest: bool,
    fallback_to_champion: bool,
) -> Tuple[Path, str]:
    """Select training init checkpoint for M18.7 warm-start continuity."""
    if warm_start_latest and not fallback_to_champion and latest_pt.is_file():
        return latest_pt, "latest.pt"
    return champion_pt, "champion.pt"


def _update_warm_start_checkpoint(
    promoted: bool,
    vs_champ_wr: float,
    cand_pt: Path,
    latest_pt: Path,
    warm_start_latest: bool,
) -> Tuple[bool, str]:
    """Update models/latest.pt after arena gating; return (fallback_to_champion, message)."""
    if not warm_start_latest:
        return False, ""
    if promoted:
        _atomic_copy(cand_pt, latest_pt)
        return False, f"promoted -> synced latest.pt (vs_champ={vs_champ_wr:.3f})"
    if vs_champ_wr >= 0.48:
        _atomic_copy(cand_pt, latest_pt)
        return False, f"saved latest.pt (vs_champ={vs_champ_wr:.3f} >= 0.480)"
    if vs_champ_wr < 0.45:
        if latest_pt.exists():
            try:
                latest_pt.unlink()
            except OSError:
                pass
        return True, f"vs_champ={vs_champ_wr:.3f} < 0.450, falling back to champion.pt"
    return False, f"keeping previous init checkpoint (0.450 <= vs_champ={vs_champ_wr:.3f} < 0.480)"


def _evaluate_promotion_gate(
    vs_champ_wr: float,
    vs_heur_wr: float,
    vs_rand_wr: float,
    promote_threshold: float,
    prev_best_heur: float,
    rand_floor: float = 0.65,
    going_second_wr: float = -1.0,
    prev_champ_second_wr: float = -1.0,
    holdout_wr: float = -1.0,
    bo3_wr: float = -1.0,
    league_cfg: Optional[LeagueConfig] = None,
) -> dict:
    # M18.7 tiered heuristic floor: decisive win vs champion (>=0.58) lowers floor to 0.38;
    # standard win (0.55 <= wr < 0.58) lowers hard floor to 0.42.
    if vs_champ_wr >= 0.58:
        heur_floor = 0.38
    elif vs_champ_wr >= 0.55:
        heur_floor = max(0.42, float(prev_best_heur) - 0.15)
    else:
        heur_floor = max(0.45, float(prev_best_heur) - 0.15)
    raw_promote = (vs_champ_wr >= promote_threshold) or (
        vs_heur_wr > prev_best_heur and vs_champ_wr >= 0.45
    )
    base_promoted = (
        (vs_champ_wr >= promote_threshold and vs_rand_wr >= rand_floor and vs_heur_wr >= heur_floor)
        or (vs_heur_wr > prev_best_heur and vs_champ_wr >= 0.48 and vs_rand_wr >= rand_floor)
    )
    blockers: List[str] = []
    if league_cfg is not None:
        if bo3_wr >= 0.0 and bo3_wr < league_cfg.gate_min_bo3_wr:
            blockers.append(f"bo3_wr={bo3_wr:.3f}<{league_cfg.gate_min_bo3_wr:.3f}")
        if going_second_wr >= 0.0:
            if going_second_wr < league_cfg.gate_min_going_second_wr:
                blockers.append(f"going_second={going_second_wr:.3f}<{league_cfg.gate_min_going_second_wr:.3f}")
            if prev_champ_second_wr >= 0.0:
                ref_g2 = min(float(prev_champ_second_wr), 0.50)
                drop = ref_g2 - going_second_wr
                if drop > league_cfg.gate_max_second_drop:
                    blockers.append(
                        f"going_second_drop={drop:.3f}>{league_cfg.gate_max_second_drop:.3f}"
                    )
        if holdout_wr >= 0.0 and holdout_wr < league_cfg.gate_min_holdout_wr:
            blockers.append(f"holdout_wr={holdout_wr:.3f}<{league_cfg.gate_min_holdout_wr:.3f}")
    promoted = bool(base_promoted) and (len(blockers) == 0)
    return {
        "promoted": promoted,
        "raw_promote": bool(raw_promote),
        "heur_floor": float(heur_floor),
        "rand_floor": float(rand_floor),
        "composite_blockers": blockers,
    }


def _run_tournament_gatekeeper(
    python_exe: str,
    harness: Path,
    model_onnx: Path,
    out_dir: Path,
    league_cfg: LeagueConfig,
    seed: int,
    workers: int,
    allow_anomalies: bool = True,
) -> Dict[str, Any]:
    """Run decoupled BO3 Swiss + Top-Cut tournament acceptance track (with .yrp3d export)."""
    t_script = Path(__file__).resolve().parent / "run_tournament.py"
    if not t_script.exists():
        return {"ok": False, "error": f"run_tournament.py not found: {t_script}"}
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        python_exe,
        str(t_script),
        "--harness", str(harness),
        "--model", str(model_onnx),
        "--out-dir", str(out_dir),
        "--workers", str(max(1, workers)),
        "--seed", str(seed & 0x7FFFFFFF),
        "--swiss-rounds", str(max(1, league_cfg.tournament_swiss_rounds)),
        "--top-cut", str(league_cfg.tournament_top_cut),
        "--export-replays",
    ]
    if league_cfg.max_turns > 0:
        cmd.extend(["--max-turns", str(league_cfg.max_turns)])
    if league_cfg.tournament_config:
        cmd.extend(["--config", str(league_cfg.tournament_config)])
    else:
        cmd.extend(["--preset", str(league_cfg.tournament_preset or "m8_stress")])
    if allow_anomalies:
        cmd.append("--allow-anomalies")
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=_worker_env())
    wall_s = round(time.monotonic() - t0, 2)
    res_path = out_dir / "results.json"
    summary: Dict[str, Any] = {
        "ok": proc.returncode == 0 and res_path.exists(),
        "rc": proc.returncode,
        "wall_s": wall_s,
        "out_dir": str(out_dir),
        "replay_files": [],
        "bo3_winrate": -1.0,
        "going_second_winrate": -1.0,
    }
    if res_path.exists():
        try:
            tdata = json.loads(res_path.read_text(encoding="utf-8"))
            summary["champion_id"] = tdata.get("champion_id", "")
            summary["replay_files"] = list(tdata.get("replay_files", []))
            matches = tdata.get("matches", []) if isinstance(tdata.get("matches"), list) else []
            cand_mw = cand_mg = 0
            gs_w = gs_g = 0
            for m in matches:
                if not isinstance(m, dict):
                    continue
                if m.get("a_match_wins", 0) > m.get("b_match_wins", 0):
                    cand_mw += 1
                cand_mg += 1
                gs_w += int(m.get("going_second_wins_a", 0))
                gs_g += int(m.get("going_second_games_a", 0))
            summary["matches_count"] = len(matches)
            summary["bo3_winrate"] = round(cand_mw / cand_mg, 4) if cand_mg > 0 else -1.0
            summary["going_second_winrate"] = round(gs_w / gs_g, 4) if gs_g > 0 else -1.0
        except Exception as exc:
            summary["parse_error"] = str(exc)
    if not summary["ok"]:
        summary["stderr_tail"] = proc.stderr.strip()[-400:]
    return summary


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


def _is_pid_alive(pid: int) -> bool:
    """Return True if a process with the given PID is currently alive."""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            SYNCHRONIZE = 0x00100000
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, int(pid))
            if not handle:
                err = ctypes.get_last_error()
                if err == 5:  # ERROR_ACCESS_DENIED => process exists
                    return True
                handle = kernel32.OpenProcess(SYNCHRONIZE, False, int(pid))
                if not handle:
                    return ctypes.get_last_error() == 5
                try:
                    WAIT_TIMEOUT = 0x00000102
                    return bool(kernel32.WaitForSingleObject(handle, 0) == WAIT_TIMEOUT)
                finally:
                    kernel32.CloseHandle(handle)
            try:
                exit_code = ctypes.c_ulong(0)
                ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
                return bool(ok and exit_code.value == 259)  # STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _read_train_lock(lock_path: Path) -> Optional[Dict[str, Any]]:
    if not lock_path.is_file():
        return None
    try:
        data = json.loads(lock_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _acquire_train_lock(work_dir: Path, arch: str = "") -> Tuple[bool, Optional[int]]:
    """Acquire exclusive work_dir/.train.lock for this process.

    Returns (True, None) on success, or (False, owner_pid) if another live PID holds the lock.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    lock_path = work_dir / ".train.lock"
    my_pid = os.getpid()

    existing = _read_train_lock(lock_path)
    if existing is not None:
        try:
            owner_pid = int(existing.get("pid", 0) or 0)
        except (TypeError, ValueError):
            owner_pid = 0
        if owner_pid > 0 and owner_pid != my_pid and _is_pid_alive(owner_pid):
            return False, owner_pid

    payload = {
        "pid": my_pid,
        "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "arch": str(arch or ""),
    }
    tmp_path = work_dir / f".train.lock.tmp.{my_pid}.{uuid.uuid4().hex[:8]}"
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, lock_path)

    def _release_train_lock() -> None:
        try:
            cur = _read_train_lock(lock_path)
            if cur is not None:
                try:
                    if int(cur.get("pid", 0) or 0) != my_pid:
                        return
                except (TypeError, ValueError):
                    pass
            if lock_path.exists():
                lock_path.unlink()
        except OSError:
            pass

    atexit.register(_release_train_lock)

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            prev_handler = signal.getsignal(sig)

            def _make_handler(s: Any, prev: Any) -> Any:
                def _handler(signum: int, frame: Any) -> None:
                    _release_train_lock()
                    if callable(prev):
                        prev(signum, frame)
                        return
                    if s == getattr(signal, "SIGINT", None):
                        raise KeyboardInterrupt
                    raise SystemExit(0)

                return _handler

            signal.signal(sig, _make_handler(sig, prev_handler))
        except (ValueError, OSError, AttributeError):
            pass

    return True, None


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
    parser.add_argument("--arch-preset", type=str, default="baseline", choices=["baseline", "teacher_4m", "entity_crossattn_v1", "entity_crossattn_v2"])
    parser.add_argument("--aux-loss-weight", type=float, default=0.15, help="Training-only auxiliary head loss weight (0=off)")
    parser.add_argument("--value-loss-weight", type=float, default=1.0, help="Weight for value MSE loss in trainer (default 1.0)")
    parser.add_argument("--priv-loss-weight", type=float, default=0.5, help="M19.2: Training-only privileged critic MSE loss weight")
    parser.add_argument("--priv-distill-alpha", type=float, default=0.35, help="M19.2: Distillation blend alpha from detached v_priv into student value_head")
    parser.add_argument("--card-text-emb", type=str, default="data/cache/card_text_emb.npz", help="M19.1: Path to card_text_emb.npz for entity_crossattn_v2")
    parser.add_argument("--dropout", type=float, default=0.1, help="Model dropout passed to trainer (default 0.1)")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay passed to trainer (default 1e-4)")
    parser.add_argument("--warm-start-latest", action="store_true", help="M18.7: warm-start next iter from models/latest.pt when vs_champ >= 0.48; fall back to champion.pt when < 0.45 or on error")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA AMP in trainer")
    parser.add_argument("--pfsp", action="store_true", help="Enable Prioritized Fictitious Self-Play league sampling")
    parser.add_argument("--stress-pool", type=str, default="assets/decks/m8_stress", help="Optional M8 stress deck dir for PFSP")
    parser.add_argument("--collect-agent", type=str, default="onnx_pv", choices=["onnx_pv", "neural_search"])
    parser.add_argument("--search-budget", type=int, default=8)
    parser.add_argument("--search-max-ms", type=float, default=40.0)
    parser.add_argument("--root-search", type=str, default="puct", choices=["puct", "gumbel"])
    parser.add_argument("--pcr-full-prob", type=float, default=1.0)
    parser.add_argument("--pcr-fast-temp", type=float, default=0.85)
    parser.add_argument("--gumbel-m", type=int, default=8)
    parser.add_argument("--gumbel-c-visit", type=float, default=50.0)
    parser.add_argument("--gumbel-c-scale", type=float, default=1.0)
    parser.add_argument("--infer-backend", type=str, default="local", choices=["local", "shm_gpu"])
    parser.add_argument("--infer-precision", type=str, default="fp32", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--infer-workers", type=int, default=0, help="Override worker count when --infer-backend shm_gpu (0=use --workers)")
    parser.add_argument("--tournament-every", type=int, default=0, help="Legacy alias for --eval-interval (0=use eval-interval)")
    parser.add_argument("--eval-interval", type=int, default=5, help="Run BO3 world tournament gatekeeper every N iters (0=off)")
    parser.add_argument("--eval-tournament", action="store_true", help="Standalone mode: run BO3 Swiss + Top-Cut acceptance track once and exit")
    parser.add_argument("--tournament-preset", type=str, default="m8_stress")
    parser.add_argument("--tournament-config", type=str, default="")
    parser.add_argument("--tournament-swiss-rounds", type=int, default=2)
    parser.add_argument("--tournament-top-cut", type=int, default=4, choices=[0, 2, 4, 8])
    parser.add_argument("--max-turns", type=int, default=25, help="Hard turn cap per single training game (stall_timeout)")
    parser.add_argument("--self-ratio", type=float, default=0.40, help="League opponent ratio: latest self-play")
    parser.add_argument("--pfsp-ratio", type=float, default=0.40, help="League opponent ratio: PFSP hard historical")
    parser.add_argument("--baseline-ratio", type=float, default=0.20, help="League opponent ratio: fixed baseline anchor")
    parser.add_argument("--pfsp-power", type=float, default=2.0, help="PFSP exponent p in (1 - wr + eps)^p")
    parser.add_argument("--pfsp-eps", type=float, default=0.05, help="PFSP floor epsilon")
    parser.add_argument("--pfsp-ema-alpha", type=float, default=0.20, help="EMA smoothing alpha for league winrate_vs_latest")
    parser.add_argument("--max-pool-size", type=int, default=24, help="Maximum ONNX snapshots retained in league_pool.json")
    parser.add_argument("--anchor-interval", type=int, default=10, help="Protect milestone snapshot every N iters")
    parser.add_argument("--deck-tiers-file", type=str, default="", help="Optional JSON/YAML overriding deck tier: meta|offmeta")
    parser.add_argument("--meta-vs-meta-ratio", type=float, default=0.50, help="Deck sampling ratio: Meta vs Meta")
    parser.add_argument("--meta-vs-offmeta-ratio", type=float, default=0.30, help="Deck sampling ratio: Meta vs Off-Meta")
    parser.add_argument("--mirror-deck-ratio", type=float, default=0.20, help="Deck sampling ratio: Mirror match")
    parser.add_argument("--gate-min-bo3-wr", type=float, default=0.52, help="Composite gate min BO3 winrate")
    parser.add_argument("--gate-min-going-second-wr", type=float, default=0.38, help="Composite gate min going-second winrate")
    parser.add_argument("--gate-max-second-drop", type=float, default=0.15, help="Composite gate max allowed going-second drop")
    parser.add_argument("--gate-min-holdout-wr", type=float, default=0.40, help="Composite gate min holdout winrate")
    parser.add_argument("--sync-legacy-plan", action="store_true", help="Disable async streaming paired rollout and use legacy batch plan")
    parser.add_argument("--shuffle-fixed-from-iter", type=int, default=0, help="Quarantine shards with iter < N (0=auto on legacy resume)")
    parser.add_argument("--live-human-dir", type=str, default="", help="Live RL: human 1v1 replay dir to scan each iter")
    parser.add_argument("--human-shards-dir", type=str, default="data/replays/human_shards", help="Live RL: human CSR shards dir (never pruned)")
    parser.add_argument("--human-decks-dir", type=str, default="data/replays/human_decks", help="Live RL: extracted valid human .ydk dir")
    parser.add_argument("--human-manifest", type=str, default="data/replays/human_manifest.json", help="Live RL: replay manifest JSON")
    parser.add_argument("--human-mix-ratio", type=float, default=0.15, help="Live RL: max human mix ratio")
    parser.add_argument("--human-max-repeats", type=int, default=3, help="Live RL: max repeats per human sample")
    parser.add_argument("--human-awr-beta", type=float, default=0.5, help="Live RL: AWR beta for human samples")
    parser.add_argument("--human-awr-clip", type=str, default="0.05,4.0", help="Live RL: AWR weight clip bounds")
    parser.add_argument("--correction-shard", type=str, default="", help="M17: optional Policy-Only corrections.csr.npz path")
    parser.add_argument("--correction-mix-ratio", type=float, default=0.04, help="M17: max ratio of correction samples per iter")
    parser.add_argument("--correction-max-repeats", type=int, default=5, help="M17: max repeats per correction sample per iter")
    parser.add_argument("--correction-label-smoothing", type=float, default=0.05, help="M17: legal-action label smoothing eps")
    parser.add_argument("--l1-human-deck-ratio", type=float, default=0.20, help="Live RL: L1 free self-play fraction using human decks")
    parser.add_argument("--l2-max-replays-per-game", type=int, default=2, help="Live RL: max L2 same-seed counterfactual replays per human game")
    parser.add_argument("--l2-temp", type=float, default=0.45, help="Live RL: exploration temperature for L2 counterfactual replays")
    parser.add_argument("--diy-packs", type=str, default="", help="M18: optional DIY pack names (blocked unless --allow-diy-training)")
    parser.add_argument("--allow-diy-training", action="store_true", default=False, help="M18: explicitly permit DIY packs during experimental training")
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if str(args.diy_packs or "").strip() and not bool(args.allow_diy_training):
        print(
            "[ASSERTION FAILED] Refusing self-play training with --diy-packs "
            f"({args.diy_packs!r}) unless --allow-diy-training is explicitly set.",
            file=sys.stderr,
        )
        raise SystemExit(2)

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

    work_dir_early = Path(args.work_dir)
    lock_ok, owner_pid = _acquire_train_lock(work_dir_early, arch=args.arch_preset)
    if not lock_ok:
        print(
            f"[lock] work_dir={work_dir_early} is already owned by live PID={owner_pid}, exiting to prevent duplicate trainer.",
            flush=True,
        )
        return 0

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

    eff_eval_interval = args.tournament_every if args.tournament_every > 0 else args.eval_interval
    league_cfg = LeagueConfig(
        max_turns=max(1, int(args.max_turns)),
        self_ratio=args.self_ratio,
        pfsp_ratio=args.pfsp_ratio,
        baseline_ratio=args.baseline_ratio,
        pfsp_power=args.pfsp_power,
        pfsp_eps=args.pfsp_eps,
        pfsp_ema_alpha=args.pfsp_ema_alpha,
        max_pool_size=max(2, int(args.max_pool_size)),
        anchor_interval=max(1, int(args.anchor_interval)),
        meta_vs_meta_ratio=args.meta_vs_meta_ratio,
        meta_vs_offmeta_ratio=args.meta_vs_offmeta_ratio,
        mirror_deck_ratio=args.mirror_deck_ratio,
        deck_tiers_file=args.deck_tiers_file,
        eval_interval=max(0, int(eff_eval_interval)),
        gate_min_bo3_wr=args.gate_min_bo3_wr,
        gate_min_going_second_wr=args.gate_min_going_second_wr,
        gate_max_second_drop=args.gate_max_second_drop,
        gate_min_holdout_wr=args.gate_min_holdout_wr,
        tournament_preset=args.tournament_preset,
        tournament_config=args.tournament_config,
        tournament_swiss_rounds=max(1, int(args.tournament_swiss_rounds)),
        tournament_top_cut=int(args.tournament_top_cut),
        async_stream_rollout=not bool(args.sync_legacy_plan),
        shuffle_fixed_from_iter=int(args.shuffle_fixed_from_iter) if args.shuffle_fixed_from_iter > 0 else None,
    )

    deck_tier_pool = DeckTierPool(
        train_decks=deck_list,
        holdout_decks=holdout_list,
        tiers_file=league_cfg.deck_tiers_file or None,
        meta_vs_meta_ratio=league_cfg.meta_vs_meta_ratio,
        meta_vs_offmeta_ratio=league_cfg.meta_vs_offmeta_ratio,
        mirror_ratio=league_cfg.mirror_deck_ratio,
    )

    print(
        f"[decks] pool_size={len(deck_list)} (meta={len(deck_tier_pool.meta_decks)}, offmeta={len(deck_tier_pool.offmeta_decks)}) "
        f"holdout_size={len(holdout_list)} stress_size={len(stress_list)} "
        f"ratios=({league_cfg.meta_vs_meta_ratio:.2f}/{league_cfg.meta_vs_offmeta_ratio:.2f}/{league_cfg.mirror_deck_ratio:.2f}) "
        f"max_turns={league_cfg.max_turns} eval_interval={league_cfg.eval_interval} "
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
    latest_pt = models_dir / "latest.pt"

    for d in (shards_dir, models_dir, pool_dir, runs_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)
    _cleanup_jsonl_in_dir(tmp_dir)

    league_pool_path = work_dir / "league_pool.json"
    league = LeagueManager(
        pool_file=league_pool_path,
        work_dir=work_dir,
        self_ratio=league_cfg.self_ratio,
        pfsp_ratio=league_cfg.pfsp_ratio,
        baseline_ratio=league_cfg.baseline_ratio,
        pfsp_power=league_cfg.pfsp_power,
        pfsp_eps=league_cfg.pfsp_eps,
        ema_alpha=league_cfg.pfsp_ema_alpha,
        max_pool_size=league_cfg.max_pool_size,
        anchor_interval=league_cfg.anchor_interval,
    )

    if args.eval_tournament:
        eval_onnx = champion_onnx if champion_onnx.exists() else Path(args.init_onnx)
        if not eval_onnx.exists():
            raise FileNotFoundError(f"Tournament model not found: {eval_onnx}")
        t_out = work_dir / "tournaments" / f"manual_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        tsum = _run_tournament_gatekeeper(
            python_exe=args.python,
            harness=harness,
            model_onnx=eval_onnx,
            out_dir=t_out,
            league_cfg=league_cfg,
            seed=args.seed_base,
            workers=args.workers,
            allow_anomalies=True,
        )
        print(json.dumps(tsum, ensure_ascii=False, indent=2), flush=True)
        return 0 if tsum.get("ok") else 1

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
        # Phase 0 quarantine: legacy pre-shuffle state.json has no shuffle_fixed_from_iter
        if league_cfg.shuffle_fixed_from_iter is not None:
            state["shuffle_fixed_from_iter"] = int(league_cfg.shuffle_fixed_from_iter)
        elif state.get("shuffle_fixed_from_iter") is None:
            state["shuffle_fixed_from_iter"] = start_iter
            old_shards = [p.name for p in sorted(shards_dir.glob("iter_*.csr.npz"))]
            state["quarantined_unshuffled_shards"] = old_shards
            print(
                f"[quarantine] legacy pre-shuffle run detected: setting shuffle_fixed_from_iter={start_iter}, "
                f"isolating {len(old_shards)} old shard(s) (champion weights kept intact as cold-start baseline)",
                flush=True,
            )
        league_cfg.shuffle_fixed_from_iter = int(state["shuffle_fixed_from_iter"])
        imported_n = league.import_legacy_state(state)
        if imported_n > 0:
            print(f"[league] imported {imported_n} entries from legacy state.json -> {league_pool_path.name}", flush=True)
        state.setdefault("going_first_winrate", -1.0)
        state.setdefault("going_second_winrate", -1.0)
        state.setdefault("holdout_winrate", -1.0)
        state.setdefault("avg_turns", 0.0)
        state.setdefault("stall_timeout_rate", 0.0)
        state.setdefault("rollout_throughput", 0.0)
        state.setdefault("champion_going_second_wr", -1.0)
        state["league_summary"] = league.summary(top_k_hardest=3)
        state["deck_tier_summary"] = deck_tier_pool.summary()
        print(
            f"[resume] work_dir={work_dir} next_iter={start_iter} "
            f"champion_iter={state['champion_iter']} total_games={state['total_games']} "
            f"best_heur_wr={state['best_heuristic_wr']:.3f} pool={league.summary()['pool_size']} "
            f"shuffle_from=iter_{league_cfg.shuffle_fixed_from_iter:04d}",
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
            seed=_derive_seed64(args.seed_base, 0, 999),
            candidate_onnx=champion_onnx,
            opponent_kind="ir_heuristic",
            opponent_onnx=None,
            label="baseline_heur",
            workers=args.workers,
            rng=random.Random(args.seed_base - 1000),
            max_turns=league_cfg.max_turns,
        )
        base_heur_wr = float(base_eval.get("agent_a_win_rate", 0.0))
        baseline_copy = pool_dir / "baseline_iter_0000.onnx"
        _atomic_copy_pool_model(init_onnx, baseline_copy, init_pt)
        league.register_checkpoint("baseline_iter_0000", baseline_copy, 0, tag="baseline", elo=1000.0, agent_kind="onnx_pv")
        league.register_checkpoint("ir_heuristic", "", 0, tag="baseline", elo=1000.0, agent_kind="ir_heuristic")
        league_cfg.shuffle_fixed_from_iter = 1
        state = {
            "iter": 0,
            "champion_iter": 0,
            "best_heuristic_wr": round(base_heur_wr, 6),
            "pool": [baseline_copy.relative_to(work_dir).as_posix()],
            "pfsp_stats": {},
            "seed_shards": [str(p) for p in seed_shards],
            "shuffle_fixed_from_iter": 1,
            "overall_winrate": round(base_heur_wr, 4),
            "going_first_winrate": round(float(base_eval.get("going_first_winrate", -1.0)), 4),
            "going_second_winrate": round(float(base_eval.get("going_second_winrate", -1.0)), 4),
            "champion_going_second_wr": round(float(base_eval.get("going_second_winrate", -1.0)), 4),
            "holdout_winrate": -1.0,
            "avg_turns": round(float(base_eval.get("avg_turns", 0.0)), 2),
            "stall_timeout_rate": round(float(base_eval.get("stall_timeout_rate", 0.0)), 4),
            "rollout_throughput": 0.0,
            "league_summary": league.summary(top_k_hardest=3),
            "deck_tier_summary": deck_tier_pool.summary(),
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

    stop_sentinel = work_dir / "STOP"

    for it in range(start_iter, args.max_iters + 1):
        if stop_sentinel.is_file():
            print(
                f"[stop] STOP sentinel detected ({stop_sentinel}) before iter {it}. Stopping cleanly.",
                flush=True,
            )
            break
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

        # Step 1: Async streaming paired-rollout collection (Phase 1/2/3/4) -> stream convert -> delete temp JSONLs
        worker_jsonls: List[Path] = []
        collect_t0 = time.monotonic()
        collect_failed = False
        stop_requested_mid_collect = False
        games_collected = 0
        draws_total = 0
        rollout_stall_count = 0
        rollout_turns_sum = 0.0
        rollout_gf_wins = rollout_gf_games = 0
        rollout_gs_wins = rollout_gs_games = 0
        opp_type_counts: Dict[str, int] = {"self": 0, "pfsp": 0, "baseline": 0, "l2_cf": 0}
        matchup_type_counts: Dict[str, int] = {"meta_vs_meta": 0, "meta_vs_offmeta": 0, "mirror": 0, "l1_human": 0}
        l2_completed_shas: List[str] = []
        rollout_meta_records: List[dict] = []

        try:
            if league_cfg.async_stream_rollout:
                # Build streaming paired-rollout task queue (no synchronous barrier per category!)
                next_pair_idx = 0
                l2_queue = list(pending_l2)
                in_flight: Dict[concurrent.futures.Future, dict] = {}

                def _make_next_task() -> Optional[dict]:
                    nonlocal next_pair_idx
                    if l2_queue:
                        l2_item = l2_queue.pop(0)
                        pidx = next_pair_idx
                        next_pair_idx += 1
                        label = f"l2_{pidx}"
                        return {
                            "label": label,
                            "d0": l2_item["deck0"],
                            "d1": l2_item["deck1"],
                            "seed": _derive_seed64(l2_item["seed"], it, pidx),
                            "p1_kind": "onnx_pv",
                            "p1_onnx": champion_onnx,
                            "nn_temp": args.l2_temp,
                            "opp_type": "l2_cf",
                            "checkpoint_id": "latest_champion",
                            "matchup_type": "l1_human",
                            "l2_sha": l2_item["sha"],
                        }
                    if next_pair_idx >= total_pairs:
                        return None
                    pidx = next_pair_idx
                    next_pair_idx += 1
                    pick: OpponentPick = league.sample_opponent(champion_onnx, rng)
                    if live_rl_enabled and human_decks_now and args.l1_human_deck_ratio > 0.0 and rng.random() < args.l1_human_deck_ratio:
                        d0 = rng.choice(human_decks_now)
                        d1 = rng.choice(human_decks_now) if (len(human_decks_now) >= 2 and rng.random() < 0.7) else rng.choice(deck_list)
                        mtype = "l1_human"
                    else:
                        d0, d1, mtype = deck_tier_pool.sample_pair(rng)
                    return {
                        "label": f"pair_{pidx:04d}",
                        "d0": d0,
                        "d1": d1,
                        "seed": _derive_seed64(args.seed_base, it, pidx),
                        "p1_kind": pick.agent_kind,
                        "p1_onnx": pick.onnx_path,
                        "nn_temp": args.temp,
                        "opp_type": pick.opponent_type,
                        "checkpoint_id": pick.checkpoint_id,
                        "matchup_type": mtype,
                        "l2_sha": "",
                    }

                eff_collect_workers = args.infer_workers if (args.infer_backend == "shm_gpu" and args.infer_workers > 0) else args.workers
                collect_shm_ctx = None
                path_to_mid: Dict[str, int] = {}
                if args.infer_backend == "shm_gpu" and champion_pt.is_file():
                    mid_map: Dict[int, Path] = {0: champion_pt}
                    path_to_mid[str(champion_onnx.resolve())] = 0
                    next_mid = 1
                    for ent in league.entries.values():
                        if getattr(ent, "agent_kind", "") not in ("onnx_pv", "neural_search") or not ent.path:
                            continue
                        ep = Path(ent.path)
                        if not ep.is_absolute():
                            ep = work_dir / ep
                        pt_p = _resolve_pt_for_onnx(ep, work_dir)
                        if pt_p is not None and str(ep.resolve()) not in path_to_mid:
                            mid_map[next_mid] = pt_p
                            path_to_mid[str(ep.resolve())] = next_mid
                            next_mid += 1
                    collect_shm_ctx = _ShmBatchInferSession(
                        args.python,
                        mid_map,
                        arch_preset=args.arch_preset,
                        precision=args.infer_precision,
                        shm_prefix="ygo_collect",
                        max_slots=max(32, eff_collect_workers),
                    )
                rollout_puct_sims = 0
                rollout_non_elided_calls = 0
                rollout_pcr_full_steps = 0
                rollout_pcr_fast_steps = 0
                rollout_full_step_timeouts = 0
                rollout_inferences = 0
                rollout_infer_ms_sum = 0.0
                from contextlib import nullcontext
                with (collect_shm_ctx if collect_shm_ctx is not None else nullcontext()) as active_shm:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=eff_collect_workers) as pool_exec:
                        def _submit_one(task: dict) -> None:
                            out_jsonl = tmp_dir / f"{iter_tag}_{task['label']}.jsonl"
                            worker_jsonls.append(out_jsonl)
                            p1_mid: Optional[int] = None
                            if active_shm is not None and task["p1_onnx"] is not None:
                                p1_mid = path_to_mid.get(str(Path(task["p1_onnx"]).resolve()))
                            fut = pool_exec.submit(
                                _run_collection_batch,
                                harness,
                                task["d0"],
                                task["d1"],
                                1,
                                task["seed"],
                                champion_onnx,
                                task["p1_kind"],
                                task["p1_onnx"],
                                task["nn_temp"],
                                args.gamma,
                                out_jsonl,
                                f"{iter_tag}:{task['label']}",
                                args.collect_agent,
                                args.search_budget,
                                args.search_max_ms,
                                league_cfg.max_turns,
                                active_shm,
                                0,
                                p1_mid,
                                args.root_search,
                                args.pcr_full_prob,
                                args.pcr_fast_temp,
                                args.gumbel_m,
                                args.gumbel_c_visit,
                                args.gumbel_c_scale,
                            )
                            in_flight[fut] = task

                        while len(in_flight) < eff_collect_workers:
                            t = _make_next_task()
                            if t is None:
                                break
                            _submit_one(t)

                        while in_flight:
                            done, _pending = concurrent.futures.wait(
                                set(in_flight.keys()),
                                return_when=concurrent.futures.FIRST_COMPLETED,
                            )
                            if not stop_requested_mid_collect and stop_sentinel.is_file():
                                stop_requested_mid_collect = True
                                print(
                                    f"  [stop] STOP sentinel detected during {iter_tag} collection; "
                                    f"draining {len(in_flight)} in-flight pair(s) and stopping cleanly.",
                                    flush=True,
                                )
                            for fut in done:
                                task = in_flight.pop(fut)
                                res = fut.result()
                                g_cnt = int(res.get("total_games", 0))
                                games_collected += g_cnt
                                draws_total += int(res.get("draws_or_unresolved", 0))
                                rollout_stall_count += int(res.get("stall_timeout_count", 0))
                                rollout_turns_sum += float(res.get("avg_turns", 0.0)) * g_cnt
                                rollout_gf_wins += int(res.get("going_first_wins_a", 0))
                                rollout_gf_games += int(res.get("going_first_games_a", 0))
                                rollout_gs_wins += int(res.get("going_second_wins_a", 0))
                                rollout_gs_games += int(res.get("going_second_games_a", 0))
                                rollout_puct_sims += int(res.get("puct_sims", 0))
                                rollout_pcr_full_steps += int(res.get("pcr_full_steps", 0))
                                rollout_pcr_fast_steps += int(res.get("pcr_fast_steps", 0))
                                rollout_full_step_timeouts += int(res.get("full_step_timeouts", 0))
                                sc = int(res.get("search_calls", 0))
                                es = int(res.get("elided_searches", 0))
                                if sc > es:
                                    rollout_non_elided_calls += (sc - es)
                                inf_c = int(res.get("inferences_run", 0))
                                rollout_inferences += inf_c
                                rollout_infer_ms_sum += float(res.get("total_infer_ms", 0.0))
                                opp_type_counts[task["opp_type"]] = opp_type_counts.get(task["opp_type"], 0) + 1
                                matchup_type_counts[task["matchup_type"]] = matchup_type_counts.get(task["matchup_type"], 0) + 1
                                if task["l2_sha"]:
                                    l2_completed_shas.append(task["l2_sha"])
                                if task["opp_type"] in ("pfsp", "baseline") and task["checkpoint_id"] in league.entries:
                                    league.update_match_result(
                                        task["checkpoint_id"],
                                        float(res.get("agent_a_wins", 0.0)),
                                        g_cnt,
                                    )
                                for gr in res.get("game_records", []):
                                    rollout_meta_records.append({
                                        "seed": gr.get("seed"),
                                        "is_going_first": bool(gr.get("is_going_first", False)),
                                        "winner_agent": gr.get("winner_agent"),
                                        "turns": gr.get("turns"),
                                        "stall_timeout": bool(gr.get("stall_timeout", False)),
                                        "matchup_type": task["matchup_type"],
                                        "opponent_type": task["opp_type"],
                                        "opponent_id": task["checkpoint_id"],
                                    })
                                # Immediately refill the freed worker slot unless STOP requested!
                                if not stop_requested_mid_collect:
                                    nxt = _make_next_task()
                                    if nxt is not None:
                                        _submit_one(nxt)
                league.save()
                avg_puct = (rollout_puct_sims / rollout_non_elided_calls) if rollout_non_elided_calls > 0 else 0.0
                full_step_avg_sims = (rollout_puct_sims / rollout_pcr_full_steps) if rollout_pcr_full_steps > 0 else 0.0
                avg_inf_ms = (rollout_infer_ms_sum / rollout_inferences) if rollout_inferences > 0 else 0.0
                shm_stat = ""
                if collect_shm_ctx is not None and collect_shm_ctx.shutdown_info:
                    si = collect_shm_ctx.shutdown_info
                    shm_stat = (
                        f" shm(avg_bs={si.get('avg_batch_size')},gpu_ms={si.get('avg_gpu_ms')},"
                        f"p95_wait={si.get('p95_wait_ms')},vram={si.get('peak_vram_mb')}MB)"
                    )
                print(
                    f"  [collect-async] backend={args.infer_backend} workers={eff_collect_workers} "
                    f"pairs={next_pair_idx} games={games_collected} draws={draws_total} "
                    f"stall={rollout_stall_count} avg_puct_sims={avg_puct:.2f} "
                    f"pcr_full_steps={rollout_pcr_full_steps} pcr_fast_steps={rollout_pcr_fast_steps} "
                    f"full_step_avg_sims={full_step_avg_sims:.2f} full_step_timeouts={rollout_full_step_timeouts} "
                    f"avg_infer_ms={avg_inf_ms:.2f}"
                    f"{shm_stat} opp={opp_type_counts} matchup={matchup_type_counts}",
                    flush=True,
                )
            else:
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
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool_exec:
                    futs = {}
                    for label, pairs, seed, d0, d1, p1_kind, p1_onnx in plan:
                        out_jsonl = tmp_dir / f"{iter_tag}_{label}.jsonl"
                        worker_jsonls.append(out_jsonl)
                        fut = pool_exec.submit(
                            _run_collection_batch,
                            harness, d0, d1, pairs, _derive_seed64(seed, it, 0),
                            champion_onnx, p1_kind, p1_onnx, args.temp, args.gamma,
                            out_jsonl, f"{iter_tag}:{label}",
                            args.collect_agent, args.search_budget, args.search_max_ms,
                            league_cfg.max_turns,
                            None, 0, None,
                            args.root_search, args.pcr_full_prob, args.pcr_fast_temp,
                            args.gumbel_m, args.gumbel_c_visit, args.gumbel_c_scale,
                        )
                        futs[fut] = (label, p1_kind, p1_onnx, "")
                    for fut in concurrent.futures.as_completed(futs):
                        label, p1_kind, p1_onnx, l2_sha = futs[fut]
                        res = fut.result()
                        g_cnt = int(res.get("total_games", 0))
                        games_collected += g_cnt
                        draws_total += int(res.get("draws_or_unresolved", 0))
                        rollout_stall_count += int(res.get("stall_timeout_count", 0))
                        rollout_turns_sum += float(res.get("avg_turns", 0.0)) * g_cnt
                        rollout_gf_wins += int(res.get("going_first_wins_a", 0))
                        rollout_gf_games += int(res.get("going_first_games_a", 0))
                        rollout_gs_wins += int(res.get("going_second_wins_a", 0))
                        rollout_gs_games += int(res.get("going_second_games_a", 0))
        except Exception as exc:
            collect_failed = True
            print(f"  [error] Step 1 collection failed for {iter_tag}: {exc}", flush=True)
            _cleanup_jsonl_in_dir(tmp_dir)

        if collect_failed:
            print(f"  [skip] Skipping {iter_tag} to preserve healthy champion.", flush=True)
            continue

        if stop_requested_mid_collect:
            _cleanup_jsonl_in_dir(tmp_dir)
            print(
                f"[stop] STOP sentinel honored mid-collection for {iter_tag} "
                f"(partial jsonl discarded). Stopping cleanly.",
                flush=True,
            )
            break

        if live_rl_enabled and l2_completed_shas:
            _mark_l2_done(Path(args.human_manifest), l2_completed_shas)
            print(f"  [live-l2] completed {len(l2_completed_shas)} counterfactual replay pairs (temp={args.l2_temp})", flush=True)

        collect_sec = round(time.monotonic() - collect_t0, 2)
        rollout_throughput = round((games_collected / max(1e-6, collect_sec)) * 60.0, 2)
        rollout_avg_turns = round(rollout_turns_sum / max(1, games_collected), 2)
        rollout_stall_rate = round(rollout_stall_count / max(1, games_collected), 4)
        rollout_gf_wr = round(rollout_gf_wins / rollout_gf_games, 4) if rollout_gf_games > 0 else -1.0
        rollout_gs_wr = round(rollout_gs_wins / rollout_gs_games, 4) if rollout_gs_games > 0 else -1.0
        if rollout_meta_records:
            meta_dir = work_dir / "rollouts"
            meta_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(
                meta_dir / f"{iter_tag}_meta.json",
                {
                    "iter": it,
                    "games": games_collected,
                    "opp_type_counts": opp_type_counts,
                    "matchup_type_counts": matchup_type_counts,
                    "going_first_winrate": rollout_gf_wr,
                    "going_second_winrate": rollout_gs_wr,
                    "avg_turns": rollout_avg_turns,
                    "stall_timeout_rate": rollout_stall_rate,
                    "rollout_throughput": rollout_throughput,
                    "records": rollout_meta_records,
                },
            )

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

        shard_samples = int(conv_stats.get("total_samples", 0))
        shard_mb = float(conv_stats.get("cache_size_mb", 0.0))
        print(
            f"  [shard] {shard_path.name} samples={shard_samples} matches={conv_stats.get('total_matches')} "
            f"size={shard_mb:.2f}MB draws={draws_total} stall={rollout_stall_count} "
            f"tput={rollout_throughput:.1f}g/min collect_s={collect_sec:.1f}s",
            flush=True,
        )

        # Check STOP sentinel and time budget before GPU training
        if stop_sentinel.is_file():
            print(
                f"[stop] STOP sentinel detected ({stop_sentinel}) before training {iter_tag}. Keeping shard and stopping cleanly.",
                flush=True,
            )
            break
        elapsed_h = (time.monotonic() - session_t0) / 3600.0
        if elapsed_h >= args.max_hours:
            print(
                f"[watchdog] Session reached max_hours ({elapsed_h:.3f}h >= {args.max_hours:.3f}h) "
                f"before training {iter_tag}. Keeping shard and stopping cleanly.",
                flush=True,
            )
            break

        # Step 2: Sliding-window GPU Advantage-Weighted training + ONNX check (with Phase 0 quarantine!)
        all_shards_raw = sorted(shards_dir.glob("iter_*.csr.npz"))
        all_shards, quarantined_shards = _filter_clean_shards(all_shards_raw, league_cfg.shuffle_fixed_from_iter)
        if quarantined_shards:
            print(
                f"  [quarantine] excluded {len(quarantined_shards)} pre-shuffle shard(s) "
                f"(< iter_{league_cfg.shuffle_fixed_from_iter:04d}): "
                f"{', '.join(p.name for p in quarantined_shards[:4])}{'...' if len(quarantined_shards) > 4 else ''}",
                flush=True,
            )
        window_shards = _select_training_shards(all_shards, seed_shards, args.window_shards)
        run_dir = runs_dir / iter_tag
        rem_minutes = max(1.0, (args.max_hours - elapsed_h) * 60.0)
        train_init_pt, init_label = _resolve_warm_start_init(
            champion_pt=champion_pt,
            latest_pt=latest_pt,
            warm_start_latest=bool(args.warm_start_latest),
            fallback_to_champion=bool(state.get("warm_start_fallback_to_champion", False)),
        )
        print(f"  [init] warm-start from {init_label}", flush=True)
        try:
            train_summary = _run_training(
                python_exe=args.python,
                train_script=train_script,
                shard_paths=window_shards,
                init_pt=train_init_pt,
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
                aux_loss_weight=args.aux_loss_weight,
                value_loss_weight=args.value_loss_weight,
                priv_loss_weight=args.priv_loss_weight,
                priv_distill_alpha=args.priv_distill_alpha,
                card_text_emb=args.card_text_emb,
                dropout=args.dropout,
                weight_decay=args.weight_decay,
                human_shards_dir=args.human_shards_dir if live_rl_enabled else "",
                human_mix_ratio=args.human_mix_ratio,
                human_max_repeats=args.human_max_repeats,
                human_awr_beta=args.human_awr_beta,
                human_awr_clip=args.human_awr_clip,
                correction_shard=args.correction_shard,
                correction_mix_ratio=args.correction_mix_ratio,
                correction_max_repeats=args.correction_max_repeats,
                correction_label_smoothing=args.correction_label_smoothing,
            )
        except Exception as exc:
            if args.warm_start_latest:
                state["warm_start_fallback_to_champion"] = True
                if latest_pt.exists():
                    try:
                        latest_pt.unlink()
                    except OSError:
                        pass
                print(f"  [warm-start] exception in {iter_tag} Step 2, falling back to champion.pt", flush=True)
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
            eff_eval_workers = args.infer_workers if (args.infer_backend == "shm_gpu" and args.infer_workers > 0) else args.workers
            eval_shm_ctx = None
            if args.infer_backend == "shm_gpu" and cand_pt.is_file() and champion_pt.is_file():
                eval_shm_ctx = _ShmBatchInferSession(
                    args.python,
                    {0: cand_pt, 1: champion_pt},
                    arch_preset=args.arch_preset,
                    precision=args.infer_precision,
                    shm_prefix="ygo_eval",
                    max_slots=max(32, eff_eval_workers),
                )
            from contextlib import nullcontext
            arena_rng = random.Random(arena_seed)
            with (eval_shm_ctx if eval_shm_ctx is not None else nullcontext()) as active_eval_shm:
                r_champ = _run_multi_deck_arena(
                    harness, deck_list, args.eval_pairs, arena_seed,
                    cand_onnx, "onnx_pv", champion_onnx, f"{iter_tag}:vs_champ",
                    eff_eval_workers, arena_rng, max_turns=league_cfg.max_turns,
                    shm_sess=active_eval_shm, cand_model_id=0, opp_model_id=1,
                )
                r_heur = _run_multi_deck_arena(
                    harness, deck_list, args.eval_pairs, arena_seed + 1000,
                    cand_onnx, "ir_heuristic", None, f"{iter_tag}:vs_heur",
                    eff_eval_workers, arena_rng, max_turns=league_cfg.max_turns,
                    shm_sess=active_eval_shm, cand_model_id=0, opp_model_id=None,
                )
                r_rand = _run_multi_deck_arena(
                    harness, deck_list, rand_pairs, arena_seed + 2000,
                    cand_onnx, "random", None, f"{iter_tag}:vs_rand",
                    eff_eval_workers, arena_rng, max_turns=league_cfg.max_turns,
                    shm_sess=active_eval_shm, cand_model_id=0, opp_model_id=None,
                )
                holdout_heur_wr = -1.0
                if holdout_list:
                    r_hold = _run_multi_deck_arena(
                        harness, holdout_list, len(holdout_list), arena_seed + 3000,
                        cand_onnx, "ir_heuristic", None, f"{iter_tag}:holdout",
                        eff_eval_workers, random.Random(arena_seed + 3000), max_turns=league_cfg.max_turns,
                        shm_sess=active_eval_shm, cand_model_id=0, opp_model_id=None,
                    )
                    holdout_heur_wr = float(r_hold.get("agent_a_win_rate", 0.0))
        except Exception as exc:
            if args.warm_start_latest:
                state["warm_start_fallback_to_champion"] = True
                if latest_pt.exists():
                    try:
                        latest_pt.unlink()
                    except OSError:
                        pass
                print(f"  [warm-start] exception in {iter_tag} Step 3, falling back to champion.pt", flush=True)
            print(f"  [error] Step 3 arena failed for {iter_tag}: {exc}", flush=True)
            continue

        arena_sec = round(time.monotonic() - arena_t0, 2)
        vs_champ_wr = float(r_champ.get("agent_a_win_rate", 0.0))
        vs_heur_wr = float(r_heur.get("agent_a_win_rate", 0.0))
        vs_rand_wr = float(r_rand.get("agent_a_win_rate", 0.0))
        arena_gf_wr = float(r_heur.get("going_first_winrate", rollout_gf_wr))
        arena_gs_wr = float(r_heur.get("going_second_winrate", rollout_gs_wr))

        # Periodic BO3 World Championship Gatekeeper (every eval_interval iterations)
        last_tourn: Dict[str, Any] = {}
        tourn_bo3_wr = -1.0
        if league_cfg.eval_interval > 0 and (it % league_cfg.eval_interval == 0):
            t_out = work_dir / "tournaments" / iter_tag
            print(f"  [tournament-gate] running BO3 Swiss + Top-Cut acceptance -> {t_out}", flush=True)
            last_tourn = _run_tournament_gatekeeper(
                python_exe=args.python,
                harness=harness,
                model_onnx=cand_onnx,
                out_dir=t_out,
                league_cfg=league_cfg,
                seed=arena_seed + 50000,
                workers=args.workers,
                allow_anomalies=True,
            )
            tourn_bo3_wr = float(last_tourn.get("bo3_winrate", -1.0))
            state["last_tournament"] = last_tourn
            print(
                f"  [tournament-gate] ok={last_tourn.get('ok')} bo3_wr={tourn_bo3_wr:.3f} "
                f"replays={len(last_tourn.get('replay_files', []))} t={last_tourn.get('wall_s', 0)}s",
                flush=True,
            )

        prev_best_heur = float(state.get("best_heuristic_wr", 0.0))
        prev_champ_second_wr = float(state.get("champion_going_second_wr", -1.0))
        gate = _evaluate_promotion_gate(
            vs_champ_wr=vs_champ_wr,
            vs_heur_wr=vs_heur_wr,
            vs_rand_wr=vs_rand_wr,
            promote_threshold=args.promote_threshold,
            prev_best_heur=prev_best_heur,
            going_second_wr=arena_gs_wr,
            prev_champ_second_wr=prev_champ_second_wr,
            holdout_wr=holdout_heur_wr,
            bo3_wr=tourn_bo3_wr,
            league_cfg=league_cfg,
        )
        rand_floor = gate["rand_floor"]
        heur_floor = gate["heur_floor"]
        raw_promote = gate["raw_promote"]
        promoted = gate["promoted"]
        if gate.get("composite_blockers"):
            print(
                f"  [composite-gate] blocked promotion: {', '.join(gate['composite_blockers'])}",
                flush=True,
            )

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
                    going_second_wr=arena_gs_wr,
                    prev_champ_second_wr=prev_champ_second_wr,
                    holdout_wr=holdout_heur_wr,
                    bo3_wr=tourn_bo3_wr,
                    league_cfg=league_cfg,
                )
                rand_floor = gate["rand_floor"]
                heur_floor = gate["heur_floor"]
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
                if args.warm_start_latest:
                    state["warm_start_fallback_to_champion"] = True
                    if latest_pt.exists():
                        try:
                            latest_pt.unlink()
                        except OSError:
                            pass
                    print(f"  [warm-start] exception in {iter_tag} Step 3 confirm, falling back to champion.pt", flush=True)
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
            _atomic_copy_pool_model(cand_onnx, pool_copy, cand_pt)
            rel_pool = pool_copy.relative_to(work_dir).as_posix()
            pool_list = list(state.get("pool", []))
            if rel_pool not in pool_list:
                pool_list.append(rel_pool)
            state["pool"] = pool_list
            state["champion_iter"] = it
            state["best_heuristic_wr"] = round(max(prev_best_heur, vs_heur_wr), 6)
            state["champion_going_second_wr"] = round(arena_gs_wr, 4)
            league.register_checkpoint(
                checkpoint_id=f"champ_{iter_tag}",
                path=pool_copy,
                iter_idx=it,
                tag="champion",
                elo=league.latest_elo,
                agent_kind="onnx_pv",
            )

        if args.warm_start_latest:
            ws_fallback, ws_msg = _update_warm_start_checkpoint(
                promoted=bool(promoted),
                vs_champ_wr=float(vs_champ_wr),
                cand_pt=cand_pt,
                latest_pt=latest_pt,
                warm_start_latest=True,
            )
            state["warm_start_fallback_to_champion"] = ws_fallback
            print(f"  [warm-start] {ws_msg}", flush=True)

        # Step 4: Persist metrics.csv, state.json, league_pool.json, and prune old shards
        league_sum = league.summary(top_k_hardest=3)
        state["iter"] = it
        state["total_games"] = int(state.get("total_games", 0)) + games_collected
        state["overall_winrate"] = round(vs_heur_wr, 4)
        state["going_first_winrate"] = round(arena_gf_wr, 4)
        state["going_second_winrate"] = round(arena_gs_wr, 4)
        state["holdout_winrate"] = round(holdout_heur_wr, 4) if holdout_heur_wr >= 0.0 else -1.0
        state["avg_turns"] = rollout_avg_turns
        state["stall_timeout_rate"] = rollout_stall_rate
        state["rollout_throughput"] = rollout_throughput
        state["league_summary"] = league_sum
        state["deck_tier_summary"] = deck_tier_pool.summary()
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
            "going_first_winrate": round(arena_gf_wr, 4),
            "going_second_winrate": round(arena_gs_wr, 4),
            "avg_turns": rollout_avg_turns,
            "stall_timeout_rate": rollout_stall_rate,
            "rollout_throughput": rollout_throughput,
            "league_pool_size": league_sum.get("pool_size", 0),
            "deck_pool_size": len(deck_list),
            "promoted": int(promoted),
            "elapsed_hours": round(total_elapsed_hours, 4),
        }
        _append_metrics_row(metrics_path, row)

        pruned = _prune_old_shards(shards_dir, keep_shards)
        _cleanup_jsonl_in_dir(tmp_dir)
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
