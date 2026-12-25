#!/usr/bin/env python3
"""Thin JSON / MCP (JSON-RPC 2.0 over stdio) diplomat server for ygo-duel-ai (stdlib only).

Exposes exactly 4 objective numeric atomic tools (silent kernel):
  1. advise_move
  2. analyze_replay
  3. evolve_deck
  4. run_duel_session

Supports both Content-Length framed stdio and line-delimited JSON-RPC over stdio,
plus --cli-call and --self-test.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_HARNESS = str(REPO_ROOT / "build" / "headless_harness.exe")
DEFAULT_MODEL = str(REPO_ROOT / "data" / "selfplay" / "m95_teacher_4m" / "models" / "champion.onnx")
M11_LOCAL_MODEL = str(REPO_ROOT / "data" / "selfplay" / "m11_local" / "models" / "champion.onnx")
VALID_AGENT_MODES = ("onnx_pv", "neural_search")
VALID_PERSONAS = ("instant", "casual", "normal", "serious", "tryhard")
SUPPORTED_REPLAY_EXTENSIONS = (".yrp", ".yrp2", ".yrp3d")
SERVER_INFO = {"name": "ygo-duel-ai-kernel", "version": "0.11.0"}
PROTOCOL_VERSION = "2024-11-05"

SESSION_DIR = Path(tempfile.gettempdir()) / "ygo_duel_ai_mcp_sessions"
_ACTIVE_PROCS: Dict[str, subprocess.Popen[str]] = {}

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "advise_move",
        "description": (
            "Query the silent C++ kernel for FoW-safe Top-K move advice, prior, Q-value, visits, "
            "root value, belief summary, and search telemetry (supports onnx_pv and neural_search)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "state_json": {
                    "oneOf": [{"type": "object"}, {"type": "string"}],
                    "description": "FoW-safe decision JSON object (or JSON string) or sample_duel descriptor.",
                },
                "model_path": {
                    "type": "string",
                    "description": (
                        "Optional ONNX model path. When omitted, auto-selects "
                        "data/selfplay/m11_local/models/champion.onnx if present, "
                        "otherwise falls back to data/selfplay/m95_teacher_4m/models/champion.onnx."
                    ),
                },
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 3},
                "agent_mode": {
                    "type": "string",
                    "enum": ["onnx_pv", "neural_search"],
                    "default": "onnx_pv",
                    "description": "Inference mode: fast policy-value forward pass (onnx_pv) or PUCT search (neural_search).",
                },
                "search_budget": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 8,
                    "description": "PUCT simulation budget when agent_mode is neural_search.",
                },
                "search_max_ms": {
                    "type": "number",
                    "minimum": 1.0,
                    "default": 40.0,
                    "description": "Maximum search time budget in milliseconds when agent_mode is neural_search.",
                },
            },
            "required": ["state_json"],
        },
    },
    {
        "name": "analyze_replay",
        "description": (
            "Parse a YGOPro / MDPro3 replay (.yrp, .yrp2, or .yrp3d) via parse_yrp_to_jsonl.parse_yrp_bytes "
            "and compute per-step win-probability curve and blunder points via headless ygopro-core."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "yrp_path": {
                    "type": "string",
                    "description": "Path to .yrp, .yrp2, or .yrp3d replay file.",
                },
                "model_path": {
                    "type": "string",
                    "description": (
                        "Optional ONNX model path. When omitted, auto-selects "
                        "data/selfplay/m11_local/models/champion.onnx if present, "
                        "otherwise falls back to data/selfplay/m95_teacher_4m/models/champion.onnx."
                    ),
                },
                "blunder_threshold": {"type": "number", "default": -0.15},
            },
            "required": ["yrp_path"],
        },
    },
    {
        "name": "evolve_deck",
        "description": "Run banlist-legal AI deck evolution via scripts/deck_builder.py evolve and return objective metrics.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "seed_deck": {"type": "string", "description": "Seed .ydk deck path."},
                "output_path": {"type": "string", "description": "Output .ydk deck path."},
                "pool_dir": {"type": "string", "default": "assets/decks/pool"},
                "generations": {"type": "integer", "minimum": 1, "default": 2},
                "pop_size": {"type": "integer", "minimum": 2, "default": 4},
                "agent": {"type": "string", "enum": ["ir_heuristic", "onnx_pv"], "default": "ir_heuristic"},
                "onnx_model": {"type": "string", "default": ""},
            },
            "required": ["seed_deck", "output_path"],
        },
    },
    {
        "name": "run_duel_session",
        "description": (
            "Start, inspect, or stop a local scripts/ygo_tcp_bridge.py session "
            "(auto or read-only copilot mode, with optional human-like persona preset)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["start", "status", "stop"]},
                "session_id": {"type": "string"},
                "host": {"type": "string", "default": "127.0.0.1"},
                "port": {"type": "integer", "default": 7911},
                "mode": {"type": "string", "enum": ["auto", "copilot"], "default": "copilot"},
                "deck": {"type": "string", "default": ""},
                "model": {
                    "type": "string",
                    "default": "",
                    "description": (
                        "Optional ONNX model path. When omitted, auto-selects "
                        "data/selfplay/m11_local/models/champion.onnx if present, "
                        "otherwise falls back to data/selfplay/m95_teacher_4m/models/champion.onnx."
                    ),
                },
                "room_pass": {"type": "string", "default": ""},
                "persona": {
                    "type": "string",
                    "enum": ["instant", "casual", "normal", "serious", "tryhard"],
                    "description": (
                        "Optional human-like difficulty/pacing preset passed as --persona to "
                        "ygo_tcp_bridge.py (instant|casual|normal|serious|tryhard). Omit to use bridge default."
                    ),
                },
            },
            "required": ["action"],
        },
    },
]


def resolve_default_model_path(explicit_model_path: str = "") -> str:
    """Resolve ONNX model path: explicit > data/selfplay/m11_local/models/champion.onnx (if present) > DEFAULT_MODEL."""
    cleaned = explicit_model_path.strip()
    if cleaned:
        return cleaned
    if Path(M11_LOCAL_MODEL).is_file():
        return M11_LOCAL_MODEL
    return DEFAULT_MODEL


def _resolve_repo_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (REPO_ROOT / path)


def _to_cli_rel_path(p: str) -> str:
    """Prefer repo-relative POSIX paths so MinGW C++ std::filesystem avoids non-ASCII absolute paths."""
    full = _resolve_repo_path(p)
    try:
        return full.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(full)


def _session_meta_paths(session_id: str) -> Tuple[Path, Path, Path]:
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch for ch in session_id if ch.isalnum() or ch in ("_", "-"))
    return (
        SESSION_DIR / f"{safe}.meta.json",
        SESSION_DIR / f"{safe}.status.json",
        SESSION_DIR / f"{safe}.advice.jsonl",
    )


def _build_advise_cmd(
    harness: Path,
    model_path: str,
    top_k: int,
    agent_mode: str = "onnx_pv",
    search_budget: int = 8,
    search_max_ms: float = 40.0,
) -> List[str]:
    if agent_mode not in VALID_AGENT_MODES:
        raise ValueError(
            f"Invalid agent_mode: {agent_mode} (expected one of {', '.join(VALID_AGENT_MODES)})"
        )
    if search_budget < 1:
        raise ValueError(f"search_budget must be >= 1, got {search_budget}")
    if search_max_ms <= 0.0:
        raise ValueError(f"search_max_ms must be > 0, got {search_max_ms}")

    cmd = [
        str(harness),
        "--advise-json", "-",
        "--p0-onnx-model", _to_cli_rel_path(model_path),
        "--p0-agent", agent_mode,
        "--top-k", str(top_k),
    ]
    if agent_mode == "neural_search":
        cmd.extend([
            "--search-budget", str(search_budget),
            "--search-max-ms", f"{search_max_ms:g}",
        ])
    return cmd


def _tool_advise_move(args: Dict[str, Any]) -> Dict[str, Any]:
    raw_state = args.get("state_json")
    if isinstance(raw_state, str):
        state_payload = raw_state
    elif isinstance(raw_state, dict):
        state_payload = json.dumps(raw_state, ensure_ascii=False)
    else:
        raise ValueError("state_json must be a JSON object or JSON string")

    model_path = resolve_default_model_path(str(args.get("model_path") or ""))
    top_k = max(1, int(args.get("top_k", 3)))
    agent_mode = str(args.get("agent_mode") or "onnx_pv").strip()
    search_budget = int(args.get("search_budget", 8))
    search_max_ms = float(args.get("search_max_ms", 40.0))

    harness = _resolve_repo_path(DEFAULT_HARNESS)
    if not harness.exists():
        raise FileNotFoundError(f"Harness not found: {harness}")

    cmd = _build_advise_cmd(
        harness=harness,
        model_path=model_path,
        top_k=top_k,
        agent_mode=agent_mode,
        search_budget=search_budget,
        search_max_ms=search_max_ms,
    )
    proc = subprocess.run(
        cmd,
        input=state_payload,
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
        timeout=60,
        encoding="utf-8",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"advise_move failed (rc={proc.returncode}): {proc.stdout or proc.stderr}")
    return json.loads(proc.stdout)


_MSG_NEW_TURN = 40
_MSG_SUMMONING = 60
_MSG_SUMMONED = 61
_MSG_SPSUMMONED = 63
_MSG_FLIPSUMMONED = 65
_MSG_CHAIN_DISABLED = 75
_MSG_ATTACK = 110


def _format_action_label(act: Dict[str, Any]) -> str:
    code = int(act.get("card_code", 0) or 0)
    cat = str(act.get("category") or "")
    if code != 0:
        return f"{cat}:{code}"
    return cat if cat else f"action_{int(act.get('action_id', 0))}"


def _match_response_to_action_idx(
    resp: Optional[bytes],
    legal_actions: List[Dict[str, Any]],
    raw_responses: List[Any],
) -> int:
    if resp is None or not legal_actions:
        return -1
    for ai, act in enumerate(legal_actions):
        rb = raw_responses[ai] if ai < len(raw_responses) else None
        if isinstance(rb, (bytes, bytearray)) and len(rb) > 0:
            rb_bytes = bytes(rb)
            if resp == rb_bytes or (len(resp) >= len(rb_bytes) and resp[: len(rb_bytes)] == rb_bytes):
                return ai
        raw_i = act.get("raw_responsei")
        if raw_i is not None and len(resp) >= 4:
            val = struct.unpack_from("<i", resp, 0)[0]
            if val == int(raw_i):
                return ai
    return -1


def _annotate_headless_replay_result(
    result: Dict[str, Any],
    yrp_path: Path,
    parsed: Dict[str, Any],
) -> Dict[str, Any]:
    result["analysis_source"] = "headless_replay"
    result["source_yrp"] = str(yrp_path)
    result["source_format"] = str(parsed.get("format") or yrp_path.suffix.lstrip(".").lower())
    if "players" not in result and isinstance(parsed.get("players"), list):
        result["players"] = parsed["players"]
    stopped_step = int(result.get("replay_stopped_step", -1))
    if stopped_step >= 0:
        result["partial_replay"] = True
        result["warning"] = (
            f"Headless replay stopped early at step {stopped_step} "
            f"(evaluated {result.get('total_steps', 0)}/{result.get('input_responses', 0)} responses). "
            "This commonly occurs for yrp2 seed_sequence or observer/puzzle replays in single-seed "
            "headless_harness; win_prob_curve and blunders are partial."
        )
    else:
        result["partial_replay"] = False
    return result


def _analyze_yrp3d_stream(
    raw_bytes: bytes,
    parsed: Dict[str, Any],
    yrp_path: Path,
    model_path: str,
    blunder_threshold: float,
    harness: Path,
) -> Dict[str, Any]:
    """Analyze a client-perspective MDPro3 .yrp3d replay stream via FoWBoardState + persistent --advise-stdio."""
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import parse_yrp_to_jsonl  # type: ignore
    import ygo_tcp_bridge  # type: ignore

    meta = parsed.get("yrp3d_meta", {})
    packets, _, _ = parse_yrp_to_jsonl.iter_yrp3d_packets(raw_bytes)
    resps = [bytes.fromhex(h) for h in parsed.get("responses_hex", []) if isinstance(h, str)]
    persp = int(meta.get("perspective_player", 0)) & 1
    decks = parsed.get("decks", [])
    blunder_thresh = -blunder_threshold if blunder_threshold > 0.0 else blunder_threshold

    board = ygo_tcp_bridge.FoWBoardState(perspective_player=persp)
    if persp < len(decks) and isinstance(decks[persp], dict):
        board.set_deck_codes(decks[persp].get("main", []), decks[persp].get("extra", []))

    prev_wp: List[float] = [0.5, 0.5]
    has_prev_wp: List[bool] = [False, False]
    prev_snapshots: List[Tuple[int, float, bool]] = []
    curve: List[Dict[str, Any]] = []
    blunders: List[Dict[str, Any]] = []

    resp_idx = 0
    orig_cwd = Path.cwd()
    need_chdir = orig_cwd.resolve() != REPO_ROOT.resolve()
    if need_chdir:
        os.chdir(str(REPO_ROOT))
    advisor = ygo_tcp_bridge.HarnessAdvisor(
        harness_path=_to_cli_rel_path(str(harness)),
        model_path=_to_cli_rel_path(model_path),
        top_k=3,
        agent_mode="onnx_pv",
    )
    try:
        for func, payload in packets:
            if func == _MSG_NEW_TURN:
                pass
            elif func == _MSG_SUMMONING and len(payload) >= 8:
                code = struct.unpack_from("<I", payload, 0)[0]
                con = payload[4] & 1
                board.push_history(con, 1, code, 0)
            elif func == _MSG_ATTACK and len(payload) >= 4:
                con = payload[0] & 1
                board.push_history(con, 3, 0, 0)
            elif func == _MSG_CHAIN_DISABLED:
                board.push_history(board.turn_player, 5, 0, len(board.current_chain))

            if func == parse_yrp_to_jsonl.YRP3D_MSG_WAITING:
                resp_idx += 1
                continue
            if func == parse_yrp_to_jsonl.YRP3D_MSG_RETRY:
                resp_idx = max(0, resp_idx - 1)
                if curve and curve[-1].get("step") == resp_idx:
                    popped = curve.pop()
                    if blunders and blunders[-1].get("step") == resp_idx:
                        blunders.pop()
                    if prev_snapshots:
                        snap_p, snap_wp, snap_has = prev_snapshots.pop()
                        prev_wp[snap_p] = snap_wp
                        has_prev_wp[snap_p] = snap_has
                    else:
                        p_idx = int(popped.get("player", persp)) & 1
                        has_prev_wp[p_idx] = False
                        prev_wp[p_idx] = 0.5
                continue

            dec = ygo_tcp_bridge.parse_game_msg_decision(func, payload, board)
            if func not in parse_yrp_to_jsonl.YRP3D_DECISION_MSGS:
                continue

            step_pos = resp_idx
            resp = resps[resp_idx] if resp_idx < len(resps) else None
            resp_idx += 1

            if dec is None:
                continue
            legal_actions = dec.get("legal_actions", [])
            raw_responses = dec.get("raw_responses", [])
            if not legal_actions:
                continue

            p = int(dec.get("player", persp)) & 1
            advice = advisor.advise(board, dec)
            wp = float(advice.get("root_win_prob", 0.5))
            delta = (wp - prev_wp[p]) if has_prev_wp[p] else 0.0

            rec_id = int(advice.get("recommended_action_id", legal_actions[0].get("action_id", 0)))
            top1_idx = 0
            for ai, act in enumerate(legal_actions):
                if int(act.get("action_id", -1)) == rec_id:
                    top1_idx = ai
                    break
            top1_label = _format_action_label(legal_actions[top1_idx])

            chosen_idx = _match_response_to_action_idx(resp, legal_actions, raw_responses)
            if 0 <= chosen_idx < len(legal_actions):
                chosen_label = _format_action_label(legal_actions[chosen_idx])
                matched_top1 = chosen_idx == top1_idx
            else:
                chosen_label = "raw_response"
                matched_top1 = False

            entry = {
                "step": step_pos,
                "turn": int(board.turn_count),
                "phase": int(board.phase),
                "player": p,
                "win_prob": round(wp, 6),
                "chosen_action": chosen_label,
                "top1_action": top1_label,
                "delta_win_prob": round(delta, 6),
            }
            curve.append(entry)
            prev_snapshots.append((p, prev_wp[p], has_prev_wp[p]))

            if has_prev_wp[p] and delta <= blunder_thresh and not matched_top1:
                blunders.append(entry)
            prev_wp[p] = wp
            has_prev_wp[p] = True
    finally:
        advisor.close()
        if need_chdir:
            os.chdir(str(orig_cwd))

    raw_winner = meta.get("winner")
    winner = int(raw_winner) if raw_winner in (0, 1) else -1
    return {
        "ok": True,
        "analysis_source": "yrp3d_stream",
        "partial_replay": False,
        "model_path": _to_cli_rel_path(model_path),
        "source_yrp": str(yrp_path),
        "source_format": "yrp3d",
        "embedded_format": str(parsed.get("embedded_format") or ""),
        "players": parsed.get("players", []),
        "total_steps": len(curve),
        "input_responses": len(resps),
        "turns": int(board.turn_count),
        "winner": winner,
        "replay_stopped_step": -1,
        "fog_of_war_violations": 0,
        "blunder_threshold": blunder_thresh,
        "win_prob_curve": curve,
        "blunders": blunders,
    }


def _tool_analyze_replay(args: Dict[str, Any]) -> Dict[str, Any]:
    yrp_path = _resolve_repo_path(str(args.get("yrp_path", "")))
    if not yrp_path.exists():
        raise FileNotFoundError(f"Replay not found: {yrp_path}")
    model_path = resolve_default_model_path(str(args.get("model_path") or ""))
    blunder_threshold = float(args.get("blunder_threshold", -0.15))

    harness = _resolve_repo_path(DEFAULT_HARNESS)
    if not harness.exists():
        raise FileNotFoundError(f"Harness not found: {harness}")

    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import parse_yrp_to_jsonl  # type: ignore

    raw_bytes = yrp_path.read_bytes()
    parsed = parse_yrp_to_jsonl.parse_yrp_bytes(raw_bytes, source_name=yrp_path.name)

    if (
        parsed.get("format") == "yrp3d"
        and int(parsed.get("yrp3d_meta", {}).get("decision_packets", 0)) > 0
    ):
        return _analyze_yrp3d_stream(
            raw_bytes=raw_bytes,
            parsed=parsed,
            yrp_path=yrp_path,
            model_path=model_path,
            blunder_threshold=blunder_threshold,
            harness=harness,
        )

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump(parsed, tf, ensure_ascii=False)
            tmp_path = Path(tf.name)

        cmd = [
            str(harness),
            "--analyze-yrp-json", _to_cli_rel_path(str(tmp_path)),
            "--p0-onnx-model", _to_cli_rel_path(model_path),
            "--blunder-threshold", f"{blunder_threshold:g}",
        ]
        proc = subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            cwd=str(REPO_ROOT),
            timeout=120,
            encoding="utf-8",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"analyze_replay failed (rc={proc.returncode}): {proc.stdout or proc.stderr}")
        result = json.loads(proc.stdout)
        return _annotate_headless_replay_result(result, yrp_path, parsed)
    finally:
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _tool_evolve_deck(args: Dict[str, Any]) -> Dict[str, Any]:
    seed_deck = _resolve_repo_path(str(args.get("seed_deck", "")))
    if not seed_deck.exists():
        raise FileNotFoundError(f"seed_deck not found: {seed_deck}")
    output_path = _resolve_repo_path(str(args.get("output_path", "")))
    pool_dir = str(args.get("pool_dir") or "assets/decks/pool")
    generations = max(1, int(args.get("generations", 2)))
    pop_size = max(2, int(args.get("pop_size", 4)))
    agent = str(args.get("agent") or "ir_heuristic")
    onnx_model = str(args.get("onnx_model") or "")

    deck_builder = SCRIPT_DIR / "deck_builder.py"
    if not deck_builder.exists():
        raise FileNotFoundError(f"deck_builder.py not found: {deck_builder}")

    cmd = [
        sys.executable,
        str(deck_builder),
        "evolve",
        "--seed-deck", str(seed_deck),
        "--pool-dir", str(_resolve_repo_path(pool_dir)),
        "--generations", str(generations),
        "--pop-size", str(pop_size),
        "--agent", agent,
        "--output", str(output_path),
    ]
    if onnx_model:
        cmd.extend(["--onnx-model", str(_resolve_repo_path(onnx_model))])

    proc = subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        cwd=str(REPO_ROOT),
        timeout=300,
        encoding="utf-8",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"evolve_deck failed (rc={proc.returncode}): {proc.stdout or proc.stderr}")
    stdout = proc.stdout.strip()
    try:
        parsed = json.loads(stdout)
    except json.JSONDecodeError:
        parsed = {"raw_output": stdout}
    return {"ok": True, "output_path": str(output_path), "result": parsed}


def _build_duel_session_cmd(
    bridge: Path,
    host: str,
    port: int,
    mode: str,
    model: str,
    advice_p: Path,
    status_p: Path,
    deck: str = "",
    room_pass: str = "",
    persona: str = "",
) -> List[str]:
    if mode not in ("auto", "copilot"):
        raise ValueError(f"Invalid mode: {mode} (expected auto|copilot)")
    persona_clean = persona.strip()
    if persona_clean and persona_clean not in VALID_PERSONAS:
        raise ValueError(
            f"Invalid persona: {persona_clean} (expected one of {', '.join(VALID_PERSONAS)})"
        )

    cmd = [
        sys.executable,
        str(bridge),
        "--host", host,
        "--port", str(port),
        "--mode", mode,
        "--model", _to_cli_rel_path(model),
        "--harness", _to_cli_rel_path(DEFAULT_HARNESS),
        "--advice-out", str(advice_p),
        "--status-file", str(status_p),
    ]
    if deck:
        cmd.extend(["--deck", _to_cli_rel_path(deck)])
    if room_pass:
        cmd.extend(["--pass", room_pass])
    if persona_clean:
        cmd.extend(["--persona", persona_clean])
    return cmd


def _tool_run_duel_session(args: Dict[str, Any]) -> Dict[str, Any]:
    action = str(args.get("action", "")).lower()
    if action not in ("start", "status", "stop"):
        raise ValueError(f"Invalid action: {action} (expected start|status|stop)")

    if action == "start":
        session_id = str(args.get("session_id") or f"sess_{uuid.uuid4().hex[:8]}")
        host = str(args.get("host") or "127.0.0.1")
        port = int(args.get("port", 7911))
        mode = str(args.get("mode") or "copilot").strip().lower()
        deck = str(args.get("deck") or "")
        model = resolve_default_model_path(str(args.get("model") or ""))
        room_pass = str(args.get("room_pass") or "")
        persona = str(args.get("persona") or "").strip()

        meta_p, status_p, advice_p = _session_meta_paths(session_id)
        bridge = SCRIPT_DIR / "ygo_tcp_bridge.py"
        if not bridge.exists():
            raise FileNotFoundError(f"ygo_tcp_bridge.py not found: {bridge}")

        cmd = _build_duel_session_cmd(
            bridge=bridge,
            host=host,
            port=port,
            mode=mode,
            model=model,
            advice_p=advice_p,
            status_p=status_p,
            deck=deck,
            room_pass=room_pass,
            persona=persona,
        )

        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        _ACTIVE_PROCS[session_id] = proc
        meta = {
            "session_id": session_id,
            "pid": proc.pid,
            "host": host,
            "port": port,
            "mode": mode,
            "persona": persona,
            "model": _to_cli_rel_path(model),
            "started_at": round(time.time(), 3),
            "status_file": str(status_p),
            "advice_file": str(advice_p),
        }
        meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "action": "start", **meta}

    session_id = str(args.get("session_id") or "")
    if not session_id:
        raise ValueError("session_id is required for status/stop")
    meta_p, status_p, advice_p = _session_meta_paths(session_id)
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {"session_id": session_id}
    proc = _ACTIVE_PROCS.get(session_id)
    running = False
    exit_code: Optional[int] = None
    if proc is not None:
        exit_code = proc.poll()
        running = exit_code is None

    if action == "status":
        status_data = json.loads(status_p.read_text(encoding="utf-8")) if status_p.exists() else None
        advice_lines = 0
        if advice_p.exists():
            advice_lines = sum(1 for ln in advice_p.read_text(encoding="utf-8").splitlines() if ln.strip())
        return {
            "ok": True,
            "action": "status",
            "session_id": session_id,
            "running": running,
            "exit_code": exit_code,
            "meta": meta,
            "status": status_data,
            "advice_count": advice_lines,
        }

    # action == "stop"
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3.0)
        exit_code = proc.returncode
    _ACTIVE_PROCS.pop(session_id, None)
    status_data = json.loads(status_p.read_text(encoding="utf-8")) if status_p.exists() else None
    return {
        "ok": True,
        "action": "stop",
        "session_id": session_id,
        "running": False,
        "exit_code": exit_code,
        "status": status_data,
    }


def dispatch_tool_call(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    if name == "advise_move":
        return _tool_advise_move(arguments)
    if name == "analyze_replay":
        return _tool_analyze_replay(arguments)
    if name == "evolve_deck":
        return _tool_evolve_deck(arguments)
    if name == "run_duel_session":
        return _tool_run_duel_session(arguments)
    raise ValueError(f"Unknown tool: {name}")


def handle_jsonrpc_message(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method = msg.get("method", "")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized" or msg_id is None:
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "serverInfo": SERVER_INFO,
                "capabilities": {"tools": {}},
            },
        }

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"tools": TOOL_SCHEMAS},
        }

    if method == "tools/call":
        tname = str(params.get("name", ""))
        targs = params.get("arguments") or {}
        try:
            res = dispatch_tool_call(tname, targs)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False)}],
                    "structuredContent": res,
                    "isError": False,
                },
            }
        except Exception as exc:
            err_obj = {"ok": False, "error": str(exc)}
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(err_obj, ensure_ascii=False)}],
                    "structuredContent": err_obj,
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _read_stdio_message(stdin: BinaryIO) -> Tuple[Optional[Dict[str, Any]], str]:
    while True:
        line = stdin.readline()
        if not line:
            return None, "eof"
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stdin.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stdin.read(length)
            if not body:
                return None, "eof"
            return json.loads(body.decode("utf-8")), "framed"
        return json.loads(stripped.decode("utf-8")), "line"


def _write_stdio_message(stdout: BinaryIO, obj: Dict[str, Any], framing: str) -> None:
    raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    if framing == "framed":
        stdout.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
    else:
        stdout.write(raw + b"\n")
    stdout.flush()


def run_stdio_server() -> int:
    stdin_bin = sys.stdin.buffer
    stdout_bin = sys.stdout.buffer
    while True:
        msg, framing = _read_stdio_message(stdin_bin)
        if msg is None:
            break
        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            _write_stdio_message(stdout_bin, resp, framing)
    return 0


def run_self_test() -> int:
    # 1. initialize & tools/list + schema contracts
    init_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp and init_resp["result"]["serverInfo"]["name"] == "ygo-duel-ai-kernel"
    assert handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    list_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_resp is not None
    tools_by_name = {t["name"]: t for t in list_resp["result"]["tools"]}
    names = list(tools_by_name.keys())
    assert names == ["advise_move", "analyze_replay", "evolve_deck", "run_duel_session"], f"unexpected tools: {names}"

    adv_props = tools_by_name["advise_move"]["inputSchema"]["properties"]
    assert adv_props["agent_mode"]["enum"] == list(VALID_AGENT_MODES)
    assert adv_props["search_budget"]["default"] == 8
    assert adv_props["search_max_ms"]["default"] == 40.0

    rep_desc = tools_by_name["analyze_replay"]["description"]
    for ext in SUPPORTED_REPLAY_EXTENSIONS:
        assert ext in rep_desc, f"analyze_replay description missing {ext}"

    sess_props = tools_by_name["run_duel_session"]["inputSchema"]["properties"]
    assert sess_props["persona"]["enum"] == list(VALID_PERSONAS)

    # Default model path policy verification
    resolved_default_model = resolve_default_model_path("")
    if Path(M11_LOCAL_MODEL).is_file():
        assert resolved_default_model == M11_LOCAL_MODEL
    else:
        assert resolved_default_model == DEFAULT_MODEL
    assert resolve_default_model_path(DEFAULT_MODEL) == DEFAULT_MODEL

    # 2. advise_move (real harness sample_duel: default onnx_pv + neural_search + validation)
    sample_duel_req = {
        "mode": "sample_duel",
        "deck0": "assets/decks/fire_king_modern_ht.ydk",
        "deck1": "assets/decks/fire_king_modern_ht.ydk",
        "seed": 42,
        "target_decision": 3,
    }
    adv_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "advise_move",
                "arguments": {
                    "state_json": sample_duel_req,
                    "top_k": 3,
                },
            },
        }
    )
    assert adv_resp and adv_resp["result"]["isError"] is False, f"advise_move error: {adv_resp}"
    adv_data = adv_resp["result"]["structuredContent"]
    assert adv_data["ok"] is True and adv_data["model_mode"] == "onnx_pv" and len(adv_data["candidates"]) >= 1

    adv_ns_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 31,
            "method": "tools/call",
            "params": {
                "name": "advise_move",
                "arguments": {
                    "state_json": {**sample_duel_req, "target_decision": 0},
                    "top_k": 3,
                    "agent_mode": "neural_search",
                    "search_budget": 8,
                    "search_max_ms": 40.0,
                },
            },
        }
    )
    assert adv_ns_resp and adv_ns_resp["result"]["isError"] is False, f"advise_move neural_search error: {adv_ns_resp}"
    adv_ns_data = adv_ns_resp["result"]["structuredContent"]
    assert adv_ns_data["ok"] is True and adv_ns_data["model_mode"] == "neural_search"
    assert len(adv_ns_data["candidates"]) >= 1
    assert "q_value" in adv_ns_data["candidates"][0] and "visits" in adv_ns_data["candidates"][0]
    assert isinstance(adv_ns_data.get("telemetry"), dict) and "search_ms" in adv_ns_data["telemetry"]

    adv_bad_mode = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 32,
            "method": "tools/call",
            "params": {
                "name": "advise_move",
                "arguments": {
                    "state_json": sample_duel_req,
                    "agent_mode": "invalid_mode",
                },
            },
        }
    )
    assert adv_bad_mode and adv_bad_mode["result"]["isError"] is True

    # 3. analyze_replay (synthetic .yrp -> real harness)
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import parse_yrp_to_jsonl  # type: ignore
    import ygo_tcp_bridge  # type: ignore

    with tempfile.TemporaryDirectory(prefix="ygo_mcp_selftest_") as td:
        yrp_file = Path(td) / "synthetic.yrp"
        yrp_file.write_bytes(parse_yrp_to_jsonl.build_synthetic_yrp())
        rep_resp = handle_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "analyze_replay",
                    "arguments": {"yrp_path": str(yrp_file), "blunder_threshold": -0.15},
                },
            }
        )
        assert rep_resp and rep_resp["result"]["isError"] is False, f"analyze_replay error: {rep_resp}"
        rep_data = rep_resp["result"]["structuredContent"]
        assert rep_data["ok"] is True
        assert rep_data.get("analysis_source") == "headless_replay"
        assert rep_data.get("partial_replay") is False

        # 3b. partial_replay warning annotation unit check
        partial_mock = _annotate_headless_replay_result(
            {"ok": True, "total_steps": 3, "input_responses": 492, "replay_stopped_step": 2},
            yrp_file,
            {"format": "yrp2", "players": ["P0", "P1"]},
        )
        assert partial_mock["analysis_source"] == "headless_replay"
        assert partial_mock["partial_replay"] is True
        assert "stopped early at step 2" in partial_mock.get("warning", "")

        # 3c. analyze_replay on synthetic client-perspective .yrp3d (yrp3d_stream path)
        yrp3d_file = Path(td) / "synthetic.yrp3d"
        yrp3d_file.write_bytes(parse_yrp_to_jsonl.build_synthetic_yrp3d())
        rep3d_resp = handle_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 41,
                "method": "tools/call",
                "params": {
                    "name": "analyze_replay",
                    "arguments": {"yrp_path": str(yrp3d_file), "blunder_threshold": -0.15},
                },
            }
        )
        assert rep3d_resp and rep3d_resp["result"]["isError"] is False, f"analyze_replay yrp3d error: {rep3d_resp}"
        rep3d_data = rep3d_resp["result"]["structuredContent"]
        assert rep3d_data["ok"] is True
        assert rep3d_data["analysis_source"] == "yrp3d_stream"
        assert rep3d_data["partial_replay"] is False
        assert rep3d_data["replay_stopped_step"] == -1
        assert rep3d_data["total_steps"] >= 1
        assert rep3d_data["winner"] == 0

        # 4. evolve_deck validation check (missing seed_deck returns isError=True cleanly)
        evo_err = handle_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "evolve_deck",
                    "arguments": {
                        "seed_deck": str(Path(td) / "missing.ydk"),
                        "output_path": str(Path(td) / "out.ydk"),
                    },
                },
            }
        )
        assert evo_err and evo_err["result"]["isError"] is True

        # 5. run_duel_session persona validation & CLI builder checks
        bad_persona_resp = handle_jsonrpc_message(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "run_duel_session",
                    "arguments": {"action": "start", "persona": "invalid_tier"},
                },
            }
        )
        assert bad_persona_resp and bad_persona_resp["result"]["isError"] is True

        bridge_p = SCRIPT_DIR / "ygo_tcp_bridge.py"
        cmd_no_persona = _build_duel_session_cmd(
            bridge=bridge_p,
            host="127.0.0.1",
            port=7911,
            mode="copilot",
            model=resolved_default_model,
            advice_p=Path(td) / "a.jsonl",
            status_p=Path(td) / "s.json",
        )
        assert "--persona" not in cmd_no_persona
        cmd_with_persona = _build_duel_session_cmd(
            bridge=bridge_p,
            host="127.0.0.1",
            port=7911,
            mode="auto",
            model=resolved_default_model,
            advice_p=Path(td) / "a.jsonl",
            status_p=Path(td) / "s.json",
            persona="serious",
        )
        assert "--persona" in cmd_with_persona and cmd_with_persona[cmd_with_persona.index("--persona") + 1] == "serious"

        # 6. run_duel_session against ephemeral Mock YGOPro TCP server (copilot mode, no --persona forced)
        ready_evt = threading.Event()
        port_box: List[int] = [0]

        def _mock_srv() -> None:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                srv.bind(("127.0.0.1", 0))
                srv.listen(1)
                srv.settimeout(10.0)
                port_box[0] = srv.getsockname()[1]
                ready_evt.set()
                conn, _ = srv.accept()
                with conn:
                    conn.settimeout(10.0)
                    ygo_tcp_bridge.recv_frame(conn)
                    ygo_tcp_bridge.recv_frame(conn)
                    ygo_tcp_bridge.send_frame(conn, ygo_tcp_bridge.STOC_JOIN_GAME, struct.pack("<IIBBBB", 0, 0x5 << 16, 0, 0, 0, 0))
                    msg_start = bytes([ygo_tcp_bridge.MSG_START, 0, 5]) + struct.pack("<iiHHHH", 8000, 8000, 35, 15, 35, 15)
                    ygo_tcp_bridge.send_frame(conn, ygo_tcp_bridge.STOC_GAME_MSG, msg_start)
                    ygo_tcp_bridge.send_frame(conn, ygo_tcp_bridge.STOC_GAME_MSG, bytes([ygo_tcp_bridge.MSG_NEW_TURN, 0]))
                    ygo_tcp_bridge.send_frame(conn, ygo_tcp_bridge.STOC_GAME_MSG, bytes([ygo_tcp_bridge.MSG_NEW_PHASE]) + struct.pack("<H", 0x0004))
                    idle = bytearray([ygo_tcp_bridge.MSG_SELECT_IDLECMD, 0, 1])
                    idle += struct.pack("<IBBB", 14558127, 0, ygo_tcp_bridge.LOCATION_HAND, 0)
                    idle += bytes([0, 0, 0, 0, 0, 0, 1])
                    ygo_tcp_bridge.send_frame(conn, ygo_tcp_bridge.STOC_GAME_MSG, bytes(idle))
                    time.sleep(0.4)
                    ygo_tcp_bridge.send_frame(conn, ygo_tcp_bridge.STOC_GAME_MSG, bytes([ygo_tcp_bridge.MSG_WIN, 0, 1]))
                    ygo_tcp_bridge.send_frame(conn, ygo_tcp_bridge.STOC_DUEL_END)

        t = threading.Thread(target=_mock_srv, daemon=True)
        t.start()
        assert ready_evt.wait(5.0)

        sid = f"selftest_{uuid.uuid4().hex[:6]}"
        start_r = dispatch_tool_call("run_duel_session", {"action": "start", "session_id": sid, "port": port_box[0], "mode": "copilot"})
        assert start_r["ok"] is True
        time.sleep(1.0)
        status_r = dispatch_tool_call("run_duel_session", {"action": "status", "session_id": sid})
        assert status_r["ok"] is True
        stop_r = dispatch_tool_call("run_duel_session", {"action": "stop", "session_id": sid})
        assert stop_r["ok"] is True and stop_r["running"] is False
        t.join(timeout=5.0)

    report = {
        "self_test": "PASS",
        "server_info": SERVER_INFO,
        "tools": names,
        "resolved_default_model": _to_cli_rel_path(resolved_default_model),
        "advise_move_sample": {
            "model_mode": adv_data.get("model_mode"),
            "model_path": adv_data.get("model_path"),
            "root_win_prob": adv_data.get("root_win_prob"),
            "recommended_action_id": adv_data.get("recommended_action_id"),
            "num_candidates": len(adv_data.get("candidates", [])),
        },
        "advise_move_neural_search_sample": {
            "model_mode": adv_ns_data.get("model_mode"),
            "model_path": adv_ns_data.get("model_path"),
            "root_win_prob": adv_ns_data.get("root_win_prob"),
            "recommended_action_id": adv_ns_data.get("recommended_action_id"),
            "top1_q_value": adv_ns_data["candidates"][0].get("q_value"),
            "top1_visits": adv_ns_data["candidates"][0].get("visits"),
            "telemetry": adv_ns_data.get("telemetry"),
        },
        "analyze_replay_sample": {
            "analysis_source": rep_data.get("analysis_source"),
            "source_format": rep_data.get("source_format"),
            "partial_replay": rep_data.get("partial_replay"),
            "total_steps": rep_data.get("total_steps"),
            "turns": rep_data.get("turns"),
            "replay_stopped_step": rep_data.get("replay_stopped_step"),
        },
        "analyze_replay_yrp3d_stream_sample": {
            "analysis_source": rep3d_data.get("analysis_source"),
            "source_format": rep3d_data.get("source_format"),
            "partial_replay": rep3d_data.get("partial_replay"),
            "total_steps": rep3d_data.get("total_steps"),
            "turns": rep3d_data.get("turns"),
            "winner": rep3d_data.get("winner"),
            "replay_stopped_step": rep3d_data.get("replay_stopped_step"),
        },
        "partial_replay_warning_check": "PASS",
        "duel_session_sample": {
            "session_id": sid,
            "advice_count": status_r.get("advice_count"),
            "stopped": not stop_r.get("running", True),
            "persona_schema_and_validation": "PASS",
        },
        "evolve_deck_missing_check": "PASS",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Thin JSON / MCP diplomat server for ygo-duel-ai.")
    parser.add_argument("--cli-call", type=str, default="", help="Call a single tool directly by name")
    parser.add_argument("--args-json", type=str, default="{}", help="JSON arguments for --cli-call")
    parser.add_argument("--self-test", action="store_true", help="Run full offline MCP self-test")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if args.cli_call:
        parsed_args = json.loads(args.args_json)
        result = dispatch_tool_call(args.cli_call, parsed_args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    return run_stdio_server()


if __name__ == "__main__":
    raise SystemExit(main())
