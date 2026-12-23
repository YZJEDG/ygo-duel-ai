#!/usr/bin/env python3
"""External NDJSON stdio driver for L5 Decision-Core (pure stdlib)."""

import argparse
import json
import os
import pathlib
import subprocess
import time
import urllib.request


def mock_choose_action(encoded_state: dict, turn_actions: int) -> tuple[int, str]:
    meta = encoded_state.get("meta", {})
    dtype = meta.get("decision_type", "")
    turn = meta.get("turn_count", 1)
    actions = encoded_state.get("legal_actions", [])
    if not actions:
        return 0, "no_actions"

    # Extract top handtrap belief for reasoning trace
    ht_beliefs = (encoded_state.get("belief") or {}).get("handtrap_beliefs") or []
    top_ht = ht_beliefs[0]["archetype_tag"] if ht_beliefs else "NONE"
    top_p = round(ht_beliefs[0]["probability"], 3) if ht_beliefs else 0.0

    def find_cat(*cats: str):
        for c in cats:
            for a in actions:
                if a.get("category") == c:
                    return a
        return None

    if dtype == "IdleCmd":
        if turn_actions < 18:
            pick = find_cat("spsummon", "summon", "activate", "sset", "mset")
            if pick:
                return pick["action_id"], f"mock:proactive:{pick['category']}({pick.get('card_name','')}) ht={top_ht}:{top_p}"
        pick = find_cat("to_bp" if turn > 1 else "to_ep", "to_ep")
        if pick:
            return pick["action_id"], f"mock:phase:{pick['category']}"
    elif dtype == "BattleCmd":
        pick = find_cat("attack", "to_m2", "to_ep")
        if pick:
            return pick["action_id"], f"mock:battle:{pick['category']}"
    elif dtype == "SelectChain":
        if meta.get("cancelable"):
            cancel = find_cat("cancel")
            if cancel:
                return cancel["action_id"], f"mock:chain:conservative_pass ht={top_ht}:{top_p}"
        return actions[0]["action_id"], f"mock:chain:forced_first({actions[0].get('card_name','')})"
    elif dtype in ("SelectEffectYN", "SelectYesNo"):
        yes = find_cat("yes")
        if yes:
            return yes["action_id"], "mock:yes"

    return actions[0]["action_id"], f"mock:default:{actions[0].get('category','')}"


def openai_compat_choose_action(encoded_state: dict) -> tuple[int, str]:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/")
    model = os.environ.get("OPENAI_MODEL", "").strip()
    if not api_key or not base_url or not model:
        raise RuntimeError(
            "Missing OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL environment variables"
        )
    url = f"{base_url}/chat/completions"
    prompt = (
        "You are a Yu-Gi-Oh! duel AI. Given the encoded state JSON, pick the best legal action.\n"
        "Respond strictly with JSON: {\"action_id\": <int>, \"reason\": \"<short reason>\"}\n"
        f"STATE:\n{json.dumps(encoded_state, ensure_ascii=False)}"
    )
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    return int(parsed["action_id"]), str(parsed.get("reason", ""))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harness", default="build/headless_harness.exe")
    parser.add_argument("--deck0", default="assets/decks/fire_king_p0.ydk")
    parser.add_argument("--deck1", default="assets/decks/fire_king_p0.ydk")
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--backend", choices=["mock", "openai-compat"], default="mock")
    parser.add_argument("--p1-agent", default="ir_heuristic")
    parser.add_argument("--trace-out", default="data/traces/latest_stdio_trace.jsonl")
    args = parser.parse_args()

    cmd = [
        args.harness,
        "--matches", "1",
        "--seed", str(args.seed),
        "--deck0", args.deck0,
        "--deck1", args.deck1,
        "--p0-agent", "stdio",
        "--p1-agent", args.p1_agent,
    ]

    trace_path = pathlib.Path(args.trace_out)
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    decisions = 0
    protocol_errors = 0
    match_result = {}
    last_turn = -1
    turn_actions = 0

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    with trace_path.open("w", encoding="utf-8") as tf:
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                protocol_errors += 1
                continue
            mtype = msg.get("type")
            if mtype == "decision_request":
                encoded = msg.get("encoded_state", {})
                cur_turn = encoded.get("meta", {}).get("turn_count", 0)
                if cur_turn != last_turn:
                    last_turn = cur_turn
                    turn_actions = 0
                turn_actions += 1
                if args.backend == "mock":
                    action_id, reason = mock_choose_action(encoded, turn_actions)
                else:
                    action_id, reason = openai_compat_choose_action(encoded)
                proc.stdin.write(json.dumps({"action_id": action_id}) + "\n")
                proc.stdin.flush()
                decisions += 1
                tf.write(
                    json.dumps(
                        {
                            "step": decisions,
                            "turn": encoded.get("meta", {}).get("turn_count"),
                            "decision_type": encoded.get("meta", {}).get("decision_type"),
                            "action_id": action_id,
                            "reason": reason,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            elif mtype == "match_end":
                match_result = msg.get("result", {})

    stderr_out = proc.stderr.read() if proc.stderr else ""
    rc = proc.wait()
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    summary = {
        "exit_code": rc,
        "backend": args.backend,
        "decisions_served": decisions,
        "protocol_errors": protocol_errors,
        "elapsed_ms": elapsed_ms,
        "trace_out": str(trace_path),
        "match_result": match_result,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if rc != 0 and stderr_out:
        print(stderr_out)
    return rc if protocol_errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
