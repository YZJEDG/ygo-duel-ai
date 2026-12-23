#!/usr/bin/env python3
"""End-to-end neural agent runner over ExternalStdioAgent (--stdio-tensor) with loop suppression."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Deque, Dict, List, Tuple

import numpy as np

GLOBAL_DIM = 32
ENTITY_DIM = 48
ACTION_DIM = 32


class LoopSuppressor:
    """Reversible-loop suppressor matching C++ OnnxPolicyValueAgent semantics."""

    def __init__(self, window_size: int = 64) -> None:
        self.window_size = max(4, window_size)
        self.history: Deque[str] = collections.deque()
        self.counts: Dict[str, int] = {}

    def _sig(self, tensor_obs: dict, action_vec: List[float], action_id: int) -> str:
        # Compact state-action signature from normalized global features + action vector + action_id
        g = tensor_obs["global"]
        key = (
            round(float(g[0]), 3),
            round(float(g[1]), 3),
            round(float(g[3]), 3),
            tuple(round(float(v), 2) for v in g[6:14]),
            round(float(g[17]), 2),
            tuple(round(float(v), 2) for v in action_vec[:16]),
            round(float(action_vec[17]), 2) if len(action_vec) > 17 else 0.0,
            int(action_id),
        )
        return hashlib.blake2b(repr(key).encode("utf-8"), digest_size=8).hexdigest()

    def apply(self, tensor_obs: dict, action_ids: List[int], logits: np.ndarray) -> Tuple[np.ndarray, bool]:
        if len(action_ids) <= 1:
            return logits, False
        raw_a = tensor_obs["actions"]
        out = logits.copy()
        modified = False
        for i, aid in enumerate(action_ids):
            sig = self._sig(tensor_obs, raw_a[i], aid)
            cnt = self.counts.get(sig, 0)
            if cnt >= 4:
                out[i] -= 1e6
                modified = True
            elif cnt >= 2:
                out[i] -= 2.5 * float(cnt - 1)
                modified = True
        return out, modified

    def record(self, tensor_obs: dict, action_ids: List[int], chosen_idx: int) -> None:
        sig = self._sig(tensor_obs, tensor_obs["actions"][chosen_idx], action_ids[chosen_idx])
        self.history.append(sig)
        self.counts[sig] = self.counts.get(sig, 0) + 1
        while len(self.history) > self.window_size:
            old = self.history.popleft()
            if self.counts.get(old, 0) <= 1:
                self.counts.pop(old, None)
            else:
                self.counts[old] -= 1


class OnnxPolicyClient:
    def __init__(self, model_path: Path, temperature: float = 0.0, seed: int = 42) -> None:
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.backend = "onnxruntime-cpu"
        self.temperature = max(0.0, float(temperature))
        self.rng = np.random.default_rng(seed)
        self.loop = LoopSuppressor(window_size=64)
        self.loop_breaks = 0

    def reset_match(self) -> None:
        self.loop = LoopSuppressor(window_size=64)

    def choose_action_index(self, tensor_obs: dict, action_ids: List[int]) -> Tuple[int, float]:
        g = np.asarray(tensor_obs["global"], dtype=np.float32).reshape(1, GLOBAL_DIM)
        raw_e = tensor_obs.get("entities", [])
        if len(raw_e) > 0:
            e = np.asarray(raw_e, dtype=np.float32).reshape(1, len(raw_e), ENTITY_DIM)
            em = np.ones((1, len(raw_e)), dtype=bool)
        else:
            e = np.zeros((1, 1, ENTITY_DIM), dtype=np.float32)
            em = np.zeros((1, 1), dtype=bool)

        raw_a = tensor_obs["actions"]
        na = len(raw_a)
        a = np.asarray(raw_a, dtype=np.float32).reshape(1, na, ACTION_DIM)
        am = np.ones((1, na), dtype=bool)

        logits_batch, value_batch = self.sess.run(
            None,
            {
                "global": g,
                "entities": e,
                "entity_mask": em,
                "actions": a,
                "action_mask": am,
            },
        )
        raw_logits = logits_batch[0].astype(np.float64)
        raw_best = int(np.argmax(raw_logits))
        adj_logits, modified = self.loop.apply(tensor_obs, action_ids, raw_logits)

        if na == 1 or self.temperature <= 1e-5:
            chosen = int(np.argmax(adj_logits))
        else:
            scaled = (adj_logits - np.max(adj_logits)) / self.temperature
            probs = np.exp(np.clip(scaled, -60.0, 0.0))
            s = float(probs.sum())
            if not np.isfinite(s) or s <= 0.0:
                chosen = int(np.argmax(adj_logits))
            else:
                chosen = int(self.rng.choice(na, p=probs / s))

        if modified and chosen != raw_best:
            self.loop_breaks += 1
        self.loop.record(tensor_obs, action_ids, chosen)
        return chosen, float(value_batch[0])


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate ONNX Policy-Value agent via stdio-tensor.")
    parser.add_argument("--harness", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--matches", type=int, default=5)
    parser.add_argument("--swap-seats", action="store_true")
    parser.add_argument("--seed", type=int, default=20261242)
    parser.add_argument("--deck", type=str, default="assets/decks/fire_king_modern_ht.ydk")
    parser.add_argument("--opponent", type=str, default="random")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    client = OnnxPolicyClient(model_path, temperature=args.temperature, seed=args.seed)

    cmd = [
        args.harness,
        "--matches",
        str(args.matches),
        "--seed",
        str(args.seed),
        "--deck0",
        args.deck,
        "--deck1",
        args.deck,
        "--p0-agent",
        "stdio",
        "--p1-agent",
        args.opponent,
        "--stdio-tensor",
    ]
    if args.swap_seats:
        cmd.append("--swap-seats")

    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    decisions_served = 0
    protocol_errors = 0
    infer_ms_total = 0.0
    match_results = []

    try:
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                protocol_errors += 1
                continue

            mtype = msg.get("type")
            if mtype == "decision_request":
                tensor_obs = msg.get("tensor")
                action_ids = msg.get("action_ids", [])
                if not tensor_obs or not action_ids:
                    protocol_errors += 1
                    resp = {"action_index": 0}
                else:
                    ti0 = time.perf_counter()
                    aidx, _val = client.choose_action_index(tensor_obs, action_ids)
                    infer_ms_total += (time.perf_counter() - ti0) * 1000.0
                    if aidx < 0 or aidx >= len(action_ids):
                        protocol_errors += 1
                        aidx = 0
                    resp = {"action_index": aidx, "action_id": action_ids[aidx]}
                    decisions_served += 1
                proc.stdin.write(json.dumps(resp) + "\n")
                proc.stdin.flush()
            elif mtype == "match_end":
                match_results.append(msg.get("result", {}))
                client.reset_match()
            else:
                protocol_errors += 1
    finally:
        proc.stdin.close()
        stderr_text = proc.stderr.read()
        ret = proc.wait(timeout=30)

    elapsed_ms = (time.monotonic() - t0) * 1000.0
    harness_summary = {}
    if stderr_text.strip():
        try:
            harness_summary = json.loads(stderr_text)
        except json.JSONDecodeError:
            harness_summary = {"raw_stderr": stderr_text[:2000]}

    nn_wins = 0
    opp_wins = 0
    draws = 0
    for mr in match_results:
        w = int(mr.get("winner", -1))
        swapped = bool(mr.get("swapped", False))
        if w == 0:
            if swapped:
                opp_wins += 1
            else:
                nn_wins += 1
        elif w == 1:
            if swapped:
                nn_wins += 1
            else:
                opp_wins += 1
        else:
            draws += 1

    total_games = len(match_results)
    report = {
        "model": str(model_path),
        "backend": client.backend,
        "opponent": args.opponent,
        "deck": args.deck,
        "swap_seats": args.swap_seats,
        "temperature": args.temperature,
        "total_games": total_games,
        "nn_wins": nn_wins,
        "opp_wins": opp_wins,
        "draws": draws,
        "nn_win_rate": round(nn_wins / max(1, total_games), 4),
        "decisions_served": decisions_served,
        "avg_infer_ms": round(infer_ms_total / max(1, decisions_served), 4),
        "loop_breaks": client.loop_breaks,
        "protocol_errors": protocol_errors,
        "retry_count": harness_summary.get("retry_count", -1),
        "script_errors": harness_summary.get("script_errors", -1),
        "fog_of_war_violations": harness_summary.get("fog_of_war_violations", -1),
        "p0_first_turn_win_rate": harness_summary.get("p0_first_turn_win_rate", None),
        "avg_turns": harness_summary.get("avg_turns", None),
        "elapsed_ms": round(elapsed_ms, 2),
        "exit_code": ret,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    ok = (
        ret == 0
        and protocol_errors == 0
        and report["retry_count"] == 0
        and report["fog_of_war_violations"] == 0
        and report["script_errors"] == 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
