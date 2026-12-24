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
SERVER_INFO = {"name": "ygo-duel-ai-kernel", "version": "0.10.0"}
PROTOCOL_VERSION = "2024-11-05"

SESSION_DIR = Path(tempfile.gettempdir()) / "ygo_duel_ai_mcp_sessions"
_ACTIVE_PROCS: Dict[str, subprocess.Popen[str]] = {}

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "advise_move",
        "description": "Query the silent C++ kernel for FoW-safe Top-K move advice, prior, Q-value, root value, and belief summary.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "state_json": {
                    "oneOf": [{"type": "object"}, {"type": "string"}],
                    "description": "FoW-safe decision JSON object (or JSON string) or sample_duel descriptor.",
                },
                "model_path": {"type": "string", "description": "Optional ONNX model path."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 3},
            },
            "required": ["state_json"],
        },
    },
    {
        "name": "analyze_replay",
        "description": "Parse a YGOPro .yrp replay and compute per-step win-probability curve and blunder points via headless ygopro-core.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "yrp_path": {"type": "string", "description": "Path to .yrp replay file."},
                "model_path": {"type": "string", "description": "Optional ONNX model path."},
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
        "description": "Start, inspect, or stop a local scripts/ygo_tcp_bridge.py session (auto or read-only copilot mode).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["start", "status", "stop"]},
                "session_id": {"type": "string"},
                "host": {"type": "string", "default": "127.0.0.1"},
                "port": {"type": "integer", "default": 7911},
                "mode": {"type": "string", "enum": ["auto", "copilot"], "default": "copilot"},
                "deck": {"type": "string", "default": ""},
                "model": {"type": "string", "default": ""},
                "room_pass": {"type": "string", "default": ""},
            },
            "required": ["action"],
        },
    },
]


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


def _tool_advise_move(args: Dict[str, Any]) -> Dict[str, Any]:
    raw_state = args.get("state_json")
    if isinstance(raw_state, str):
        state_payload = raw_state
    elif isinstance(raw_state, dict):
        state_payload = json.dumps(raw_state, ensure_ascii=False)
    else:
        raise ValueError("state_json must be a JSON object or JSON string")

    model_path = str(args.get("model_path") or DEFAULT_MODEL)
    top_k = max(1, int(args.get("top_k", 3)))
    harness = _resolve_repo_path(DEFAULT_HARNESS)
    if not harness.exists():
        raise FileNotFoundError(f"Harness not found: {harness}")

    cmd = [
        str(harness),
        "--advise-json", "-",
        "--p0-onnx-model", _to_cli_rel_path(model_path),
        "--top-k", str(top_k),
    ]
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


def _tool_analyze_replay(args: Dict[str, Any]) -> Dict[str, Any]:
    yrp_path = _resolve_repo_path(str(args.get("yrp_path", "")))
    if not yrp_path.exists():
        raise FileNotFoundError(f"Replay not found: {yrp_path}")
    model_path = str(args.get("model_path") or DEFAULT_MODEL)
    blunder_threshold = float(args.get("blunder_threshold", -0.15))

    harness = _resolve_repo_path(DEFAULT_HARNESS)
    if not harness.exists():
        raise FileNotFoundError(f"Harness not found: {harness}")

    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import parse_yrp_to_jsonl  # type: ignore

    parsed = parse_yrp_to_jsonl.parse_yrp_bytes(yrp_path.read_bytes(), source_name=yrp_path.name)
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
        result["source_yrp"] = str(yrp_path)
        return result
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


def _tool_run_duel_session(args: Dict[str, Any]) -> Dict[str, Any]:
    action = str(args.get("action", "")).lower()
    if action not in ("start", "status", "stop"):
        raise ValueError(f"Invalid action: {action} (expected start|status|stop)")

    if action == "start":
        session_id = str(args.get("session_id") or f"sess_{uuid.uuid4().hex[:8]}")
        host = str(args.get("host") or "127.0.0.1")
        port = int(args.get("port", 7911))
        mode = str(args.get("mode") or "copilot")
        deck = str(args.get("deck") or "")
        model = str(args.get("model") or DEFAULT_MODEL)
        room_pass = str(args.get("room_pass") or "")

        meta_p, status_p, advice_p = _session_meta_paths(session_id)
        bridge = SCRIPT_DIR / "ygo_tcp_bridge.py"
        if not bridge.exists():
            raise FileNotFoundError(f"ygo_tcp_bridge.py not found: {bridge}")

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
    # 1. initialize & tools/list
    init_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp and init_resp["result"]["serverInfo"]["name"] == "ygo-duel-ai-kernel"
    assert handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    list_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_resp is not None
    names = [t["name"] for t in list_resp["result"]["tools"]]
    assert names == ["advise_move", "analyze_replay", "evolve_deck", "run_duel_session"], f"unexpected tools: {names}"

    # 2. advise_move (real harness sample_duel)
    adv_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "advise_move",
                "arguments": {
                    "state_json": {
                        "mode": "sample_duel",
                        "deck0": "assets/decks/fire_king_modern_ht.ydk",
                        "deck1": "assets/decks/fire_king_modern_ht.ydk",
                        "seed": 42,
                        "target_decision": 3,
                    },
                    "top_k": 3,
                },
            },
        }
    )
    assert adv_resp and adv_resp["result"]["isError"] is False, f"advise_move error: {adv_resp}"
    adv_data = adv_resp["result"]["structuredContent"]
    assert adv_data["ok"] is True and len(adv_data["candidates"]) >= 1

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

        # 5. run_duel_session against ephemeral Mock YGOPro TCP server (copilot mode)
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
        "advise_move_sample": {
            "model_mode": adv_data.get("model_mode"),
            "root_win_prob": adv_data.get("root_win_prob"),
            "recommended_action_id": adv_data.get("recommended_action_id"),
            "num_candidates": len(adv_data.get("candidates", [])),
        },
        "analyze_replay_sample": {
            "total_steps": rep_data.get("total_steps"),
            "turns": rep_data.get("turns"),
            "replay_stopped_step": rep_data.get("replay_stopped_step"),
        },
        "duel_session_sample": {
            "session_id": sid,
            "advice_count": status_r.get("advice_count"),
            "stopped": not stop_r.get("running", True),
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
