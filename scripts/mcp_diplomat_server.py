#!/usr/bin/env python3
"""Thin JSON / MCP (JSON-RPC 2.0 over stdio) diplomat server for ygo-duel-ai (stdlib only).

Exposes 7 objective atomic tools:
  1. advise_move
  2. analyze_replay
  3. evolve_deck
  4. run_duel_session
  5. inspect_state
  6. verify_branches
  7. commit_action

Upgraded for M20 Phase 2B:
  - Auto-probes build_m20/headless_harness.exe -> build_m19 -> build
  - Auto-probes lobby_m19.onnx -> m19 champion.onnx -> m11_local champion.onnx -> legacy default
  - Auto-mounts merged_cards.cdb + extra_script_dir + card_ir from data/cache/expansions/manifest.json
  - PersistentAdvisorProcess (--advise-stdio --shadow-lookahead --search-max-ms 600) with auto-restart & atexit cleanup
  - Controlled mcp_gated duel sessions with atomic decision_snapshot.json, CardTextStore enrichment, and commit_action safety gates

Supports both Content-Length framed stdio and line-delimited JSON-RPC over stdio,
plus --cli-call and --self-test.
"""

from __future__ import annotations

import argparse
import atexit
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
from typing import Any, BinaryIO, Dict, List, Optional, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

HARNESS_CANDIDATES: Tuple[str, ...] = (
    str(REPO_ROOT / "build_m20" / "headless_harness.exe"),
    str(REPO_ROOT / "build_m19" / "headless_harness.exe"),
    str(REPO_ROOT / "build" / "headless_harness.exe"),
)
DEFAULT_HARNESS = HARNESS_CANDIDATES[2]

MODEL_CANDIDATES: Tuple[str, ...] = (
    str(REPO_ROOT / "data" / "selfplay" / "m19_text_v2" / "models" / "lobby_m19.onnx"),
    str(REPO_ROOT / "data" / "selfplay" / "m19_text_v2" / "models" / "champion.onnx"),
    str(REPO_ROOT / "data" / "selfplay" / "m11_local" / "models" / "champion.onnx"),
    str(REPO_ROOT / "data" / "selfplay" / "m95_teacher_4m" / "models" / "champion.onnx"),
)
M11_LOCAL_MODEL = MODEL_CANDIDATES[2]
DEFAULT_MODEL = MODEL_CANDIDATES[3]

EXPANSION_MANIFEST_PATH = REPO_ROOT / "data" / "cache" / "expansions" / "manifest.json"
DEFAULT_CDB_PATH = str(REPO_ROOT / "assets" / "cards.cdb")

VALID_AGENT_MODES = ("onnx_pv", "neural_search")
VALID_PERSONAS = ("instant", "casual", "normal", "serious", "tryhard")
VALID_SESSION_MODES = ("auto", "copilot", "mcp_gated")
SUPPORTED_REPLAY_EXTENSIONS = (".yrp", ".yrp2", ".yrp3d")
SERVER_INFO = {"name": "ygo-duel-ai-kernel", "version": "0.20.0"}
PROTOCOL_VERSION = "2024-11-05"

DEFAULT_SHADOW_K = 5
DEFAULT_SEARCH_MAX_MS = 600.0
DEFAULT_DESC_MAX_CHARS = 1200

SESSION_DIR = Path(tempfile.gettempdir()) / "ygo_duel_ai_mcp_sessions"
_ACTIVE_PROCS: Dict[str, subprocess.Popen[str]] = {}
_ACTIVE_LOGS: Dict[str, Any] = {}
_CARD_STORE_CACHE: Dict[str, Any] = {}
_CARD_STORE_LOCK = threading.Lock()

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "advise_move",
        "description": (
            "Query the persistent C++ kernel (build_m20 --advise-stdio) for FoW-safe Top-K move advice, "
            "prior, Q-value, visits, root value, belief summary, optional shadow lookahead (outcome_diff & "
            "combo_rollout), and search telemetry (supports onnx_pv and neural_search)."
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
                        "lobby_m19.onnx -> m19 champion.onnx -> m11_local champion.onnx -> legacy default."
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
                "shadow_lookahead": {
                    "type": "boolean",
                    "description": "Optional override enabling M20 1-ply outcome_diff & 20-step combo_rollout shadow lookahead.",
                },
                "shadow_k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 16,
                    "description": "Optional override for number of top candidates evaluated by shadow lookahead.",
                },
                "shadow_max_ms": {
                    "type": "number",
                    "minimum": 50.0,
                    "maximum": 2000.0,
                    "description": "Optional override for shadow lookahead time budget in milliseconds.",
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
                        "lobby_m19.onnx -> m19 champion.onnx -> m11_local champion.onnx -> legacy default."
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
            "(auto, read-only copilot, or controlled mcp_gated mode with optional human-like persona preset)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["start", "status", "stop"]},
                "session_id": {"type": "string"},
                "host": {"type": "string", "default": "127.0.0.1"},
                "port": {"type": "integer", "default": 7911},
                "mode": {"type": "string", "enum": ["auto", "copilot", "mcp_gated"], "default": "copilot"},
                "deck": {"type": "string", "default": ""},
                "model": {
                    "type": "string",
                    "default": "",
                    "description": (
                        "Optional ONNX model path. When omitted, auto-selects "
                        "lobby_m19.onnx -> m19 champion.onnx -> m11_local champion.onnx -> legacy default."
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
    {
        "name": "inspect_state",
        "description": (
            "Read the latest FoW-safe decision_snapshot.json and status.json for a duel session, "
            "enriched with full Chinese/DIY card texts and str1..str16 effect hints from merged_cards.cdb."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "Active duel session ID."},
                "include_card_texts": {
                    "type": "boolean",
                    "default": True,
                    "description": "Attach full CardTextStore descriptions and str1..str16 hints for visible/legal cards.",
                },
                "max_desc_chars": {
                    "type": "integer",
                    "minimum": 64,
                    "maximum": 4000,
                    "default": 1200,
                    "description": "Maximum description length per card.",
                },
            },
            "required": ["session_id"],
        },
    },
    {
        "name": "verify_branches",
        "description": (
            "Run batched 1-Ply outcome_diff and 20-step combo_rollout sandbox verification via the "
            "persistent build_m20 --advise-stdio --shadow-lookahead kernel."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": "string",
                    "description": "Active duel session ID (reads decision_snapshot.json). Mutually exclusive with state_json.",
                },
                "state_json": {
                    "oneOf": [{"type": "object"}, {"type": "string"}],
                    "description": "FoW-safe decision JSON object (or JSON string) or sample_duel descriptor.",
                },
                "action_ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Optional list of specific action_ids to filter in the verification report.",
                },
                "top_k": {"type": "integer", "minimum": 1, "maximum": 16, "default": 5},
                "search_max_ms": {"type": "number", "minimum": 50.0, "maximum": 2000.0, "default": 600.0},
            },
        },
    },
    {
        "name": "commit_action",
        "description": (
            "Commit one verified action to a controlled mcp_gated duel session via stdin control protocol "
            "and wait for an explicit acknowledgement (ok | stale_decision_id | invalid_index | rejected_mode)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "Controlled mcp_gated duel session ID."},
                "decision_id": {"type": "string", "description": "Exact decision_id returned by inspect_state."},
                "action_index": {"type": "integer", "minimum": 0, "description": "0-based action index into legal_actions."},
                "action_id": {"type": "integer", "description": "Optional/alternative action_id matching legal_actions."},
                "reason": {"type": "string", "default": "", "description": "Optional audit reason logged with the commit."},
                "wait_ack_ms": {"type": "integer", "minimum": 50, "maximum": 15000, "default": 1500},
            },
            "required": ["session_id", "decision_id"],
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


def resolve_default_harness_path(explicit_harness_path: str = "") -> str:
    """Resolve harness executable: explicit > build_m20 > build_m19 > build."""
    cleaned = explicit_harness_path.strip()
    if cleaned:
        return str(_resolve_repo_path(cleaned))
    for cand in HARNESS_CANDIDATES:
        if Path(cand).is_file():
            return cand
    return DEFAULT_HARNESS


def resolve_default_model_path(explicit_model_path: str = "") -> str:
    """Resolve ONNX model: explicit > lobby_m19.onnx > m19 champion.onnx > m11_local champion.onnx > legacy."""
    cleaned = explicit_model_path.strip()
    if cleaned:
        return cleaned
    for cand in MODEL_CANDIDATES:
        if Path(cand).is_file():
            return cand
    return DEFAULT_MODEL


def resolve_expansion_config() -> Dict[str, str]:
    """Read data/cache/expansions/manifest.json and return cdb_path, extra_script_dir, card_ir."""
    cfg = {"cdb_path": DEFAULT_CDB_PATH, "extra_script_dir": "", "card_ir": "", "has_expansions": ""}
    if EXPANSION_MANIFEST_PATH.is_file():
        try:
            manifest = json.loads(EXPANSION_MANIFEST_PATH.read_text(encoding="utf-8"))
            if isinstance(manifest, dict):
                act_cdb = str(manifest.get("active_cdb", "") or "").strip()
                if act_cdb:
                    cand_cdb = _resolve_repo_path(act_cdb)
                    if cand_cdb.is_file():
                        cfg["cdb_path"] = str(cand_cdb)
                act_scr = str(manifest.get("extra_script_dir", "") or "").strip()
                if act_scr:
                    cand_scr = _resolve_repo_path(act_scr)
                    if cand_scr.is_dir():
                        cfg["extra_script_dir"] = str(cand_scr)
                act_ir = str(manifest.get("active_card_ir", "") or "").strip()
                if act_ir:
                    cand_ir = _resolve_repo_path(act_ir)
                    if cand_ir.is_file():
                        cfg["card_ir"] = str(cand_ir)
                if manifest.get("has_expansions"):
                    cfg["has_expansions"] = "1"
        except Exception:
            pass
    return cfg


def _get_card_text_store(cdb_path: str = "") -> Any:
    exp_cfg = resolve_expansion_config()
    eff_cdb = cdb_path or exp_cfg["cdb_path"]
    with _CARD_STORE_LOCK:
        store = _CARD_STORE_CACHE.get(eff_cdb)
        if store is None:
            if str(SCRIPT_DIR) not in sys.path:
                sys.path.insert(0, str(SCRIPT_DIR))
            import deepseek_harness  # type: ignore

            store = deepseek_harness.CardTextStore(cdb_path=eff_cdb, repo_root=REPO_ROOT)
            _CARD_STORE_CACHE[eff_cdb] = store
        return store


class PersistentAdvisorProcess:
    """Thread-safe persistent client for headless_harness.exe --advise-stdio with auto-restart."""

    def __init__(
        self,
        harness_path: str,
        model_path: str,
        agent_mode: str = "onnx_pv",
        top_k: int = 5,
        search_budget: int = 8,
        search_max_ms: float = DEFAULT_SEARCH_MAX_MS,
        shadow_lookahead: bool = True,
        shadow_k: int = DEFAULT_SHADOW_K,
        shadow_max_ms: float = DEFAULT_SEARCH_MAX_MS,
        cdb_path: str = "",
        extra_script_dir: str = "",
        card_ir: str = "",
    ) -> None:
        self.harness_path = Path(harness_path)
        self.model_path = _resolve_repo_path(model_path)
        self.agent_mode = agent_mode if agent_mode in VALID_AGENT_MODES else "onnx_pv"
        self.top_k = max(1, int(top_k))
        self.search_budget = max(1, int(search_budget))
        self.search_max_ms = max(1.0, float(search_max_ms))
        self.shadow_lookahead = bool(shadow_lookahead)
        self.shadow_k = max(1, min(16, int(shadow_k)))
        self.shadow_max_ms = min(2000.0, max(50.0, float(shadow_max_ms)))
        self.cdb_path = cdb_path
        self.extra_script_dir = extra_script_dir
        self.card_ir = card_ir
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self.last_cmd: List[str] = []
        self.restarts: int = 0
        self.call_count: int = 0

    @property
    def pid(self) -> Optional[int]:
        if self._proc is not None and self._proc.poll() is None:
            return int(self._proc.pid)
        return None

    def build_cmd(self) -> List[str]:
        cmd = [
            str(self.harness_path),
            "--advise-stdio",
            "--p0-agent", self.agent_mode,
            "--p0-onnx-model", _to_cli_rel_path(str(self.model_path)),
            "--top-k", str(self.top_k),
            "--search-max-ms", f"{self.search_max_ms:g}",
        ]
        if self.agent_mode == "neural_search":
            cmd.extend(["--search-budget", str(self.search_budget)])
        if self.shadow_lookahead:
            cmd.extend([
                "--shadow-lookahead",
                "--shadow-k", str(self.shadow_k),
                "--shadow-max-ms", f"{self.shadow_max_ms:g}",
            ])
        if self.cdb_path and Path(self.cdb_path).is_file():
            cmd.extend(["--cdb", _to_cli_rel_path(self.cdb_path)])
        if self.extra_script_dir and Path(self.extra_script_dir).is_dir():
            cmd.extend(["--extra-script-dir", _to_cli_rel_path(self.extra_script_dir)])
        if self.card_ir and Path(self.card_ir).is_file():
            cmd.extend(["--card-ir", _to_cli_rel_path(self.card_ir)])
        return cmd

    def _start_locked(self) -> bool:
        if not self.harness_path.is_file():
            raise FileNotFoundError(f"Harness not found: {self.harness_path}")
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")
        if self._proc is not None and self._proc.poll() is None:
            return True
        cmd = self.build_cmd()
        self.last_cmd = list(cmd)
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            cwd=str(REPO_ROOT),
            bufsize=1,
        )
        return False

    def _close_locked(self, send_quit: bool = True) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if send_quit and proc.poll() is None and proc.stdin is not None:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=1.5)
        except Exception:
            pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

    def close(self) -> None:
        with self._lock:
            self._close_locked(send_quit=True)

    def query(self, payload: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Send one JSON request and return (response_dict, meta_dict)."""
        line_in = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            last_exc: Optional[Exception] = None
            for attempt in range(2):
                try:
                    reused = self._start_locked()
                    assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
                    t0 = time.perf_counter()
                    self._proc.stdin.write(line_in + "\n")
                    self._proc.stdin.flush()
                    line_out = self._proc.stdout.readline()
                    rpc_ms = (time.perf_counter() - t0) * 1000.0
                    if not line_out:
                        raise BrokenPipeError("EOF from advise-stdio subprocess")
                    data = json.loads(line_out)
                    if not isinstance(data, dict):
                        raise ValueError("Invalid JSON response from advise-stdio subprocess")
                    self.call_count += 1
                    meta = {
                        "advisor_pid": int(self._proc.pid),
                        "advisor_reused": bool(reused),
                        "advisor_restarts": self.restarts,
                        "advisor_calls": self.call_count,
                        "rpc_ms": round(rpc_ms, 3),
                        "harness_path": _to_cli_rel_path(str(self.harness_path)),
                    }
                    return data, meta
                except Exception as exc:
                    last_exc = exc
                    if attempt == 0:
                        self._close_locked(send_quit=False)
                        self.restarts += 1
                        continue
            raise RuntimeError(f"advise-stdio query failed after restart: {last_exc}")


class _AdvisorPool:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._procs: Dict[Tuple[Any, ...], PersistentAdvisorProcess] = {}

    def get(
        self,
        *,
        harness_path: str,
        model_path: str,
        agent_mode: str = "onnx_pv",
        search_budget: int = 8,
        search_max_ms: float = DEFAULT_SEARCH_MAX_MS,
        shadow_lookahead: bool = True,
        shadow_k: int = DEFAULT_SHADOW_K,
        shadow_max_ms: float = DEFAULT_SEARCH_MAX_MS,
        cdb_path: str = "",
        extra_script_dir: str = "",
        card_ir: str = "",
    ) -> PersistentAdvisorProcess:
        eff_search_budget = max(1, int(search_budget)) if agent_mode == "neural_search" else 0
        key = (
            _to_cli_rel_path(harness_path),
            _to_cli_rel_path(model_path),
            agent_mode,
            eff_search_budget,
            bool(shadow_lookahead),
            _to_cli_rel_path(cdb_path) if cdb_path else "",
            _to_cli_rel_path(extra_script_dir) if extra_script_dir else "",
            _to_cli_rel_path(card_ir) if card_ir else "",
        )
        with self._lock:
            proc = self._procs.get(key)
            if proc is None:
                proc = PersistentAdvisorProcess(
                    harness_path=harness_path,
                    model_path=model_path,
                    agent_mode=agent_mode,
                    top_k=5,
                    search_budget=max(1, int(search_budget)),
                    search_max_ms=max(float(search_max_ms), DEFAULT_SEARCH_MAX_MS),
                    shadow_lookahead=shadow_lookahead,
                    shadow_k=max(1, min(16, int(shadow_k))),
                    shadow_max_ms=max(float(shadow_max_ms), DEFAULT_SEARCH_MAX_MS),
                    cdb_path=cdb_path,
                    extra_script_dir=extra_script_dir,
                    card_ir=card_ir,
                )
                self._procs[key] = proc
            return proc

    def close_all(self) -> None:
        with self._lock:
            items = list(self._procs.values())
            self._procs.clear()
        for proc in items:
            try:
                proc.close()
            except Exception:
                pass


_ADVISOR_POOL = _AdvisorPool()


def _cleanup_on_exit() -> None:
    _ADVISOR_POOL.close_all()
    for sid, proc in list(_ACTIVE_PROCS.items()):
        if proc.poll() is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    proc.stdin.flush()
                    proc.wait(timeout=1.0)
            except Exception:
                pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        log_fp = _ACTIVE_LOGS.pop(sid, None)
        if log_fp is not None:
            try:
                log_fp.close()
            except Exception:
                pass


atexit.register(_cleanup_on_exit)


def _safe_session_id(session_id: str) -> str:
    return "".join(ch for ch in session_id if ch.isalnum() or ch in ("_", "-"))


def _session_meta_paths(session_id: str) -> Tuple[Path, Path, Path]:
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    safe = _safe_session_id(session_id)
    return (
        SESSION_DIR / f"{safe}.meta.json",
        SESSION_DIR / f"{safe}.status.json",
        SESSION_DIR / f"{safe}.advice.jsonl",
    )


def _session_extra_paths(session_id: str) -> Tuple[Path, Path]:
    safe = _safe_session_id(session_id)
    sdir = SESSION_DIR / safe
    sdir.mkdir(parents=True, exist_ok=True)
    return sdir / "decision_snapshot.json", sdir / "bridge.log"


def _read_json_file(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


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

    exp_cfg = resolve_expansion_config()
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
    if exp_cfg["cdb_path"] and Path(exp_cfg["cdb_path"]).is_file():
        cmd.extend(["--cdb", _to_cli_rel_path(exp_cfg["cdb_path"])])
    if exp_cfg["extra_script_dir"] and Path(exp_cfg["extra_script_dir"]).is_dir():
        cmd.extend(["--extra-script-dir", _to_cli_rel_path(exp_cfg["extra_script_dir"])])
    if exp_cfg["card_ir"] and Path(exp_cfg["card_ir"]).is_file():
        cmd.extend(["--card-ir", _to_cli_rel_path(exp_cfg["card_ir"])])
    return cmd


def _tool_advise_move(args: Dict[str, Any]) -> Dict[str, Any]:
    raw_state = args.get("state_json")
    if isinstance(raw_state, str):
        req_obj = json.loads(raw_state)
    elif isinstance(raw_state, dict):
        req_obj = dict(raw_state)
    else:
        raise ValueError("state_json must be a JSON object or JSON string")
    if not isinstance(req_obj, dict):
        raise ValueError("state_json must decode to a JSON object")

    model_path = resolve_default_model_path(str(args.get("model_path") or ""))
    top_k = max(1, int(args.get("top_k", 3)))
    agent_mode = str(args.get("agent_mode") or "onnx_pv").strip()
    search_budget = int(args.get("search_budget", 8))
    search_max_ms = float(args.get("search_max_ms", 40.0))

    if agent_mode not in VALID_AGENT_MODES:
        raise ValueError(
            f"Invalid agent_mode: {agent_mode} (expected one of {', '.join(VALID_AGENT_MODES)})"
        )
    if search_budget < 1:
        raise ValueError(f"search_budget must be >= 1, got {search_budget}")
    if search_max_ms <= 0.0:
        raise ValueError(f"search_max_ms must be > 0, got {search_max_ms}")

    harness = Path(resolve_default_harness_path())
    if not harness.exists():
        raise FileNotFoundError(f"Harness not found: {harness}")

    exp_cfg = resolve_expansion_config()
    want_shadow = bool(args["shadow_lookahead"]) if "shadow_lookahead" in args and args["shadow_lookahead"] is not None else True
    req_obj["top_k"] = top_k
    if want_shadow:
        req_obj["shadow_lookahead"] = True
        if "shadow_k" in args and args["shadow_k"] is not None:
            req_obj["shadow_k"] = max(1, min(16, int(args["shadow_k"])))
        if "shadow_max_ms" in args and args["shadow_max_ms"] is not None:
            req_obj["shadow_max_ms"] = min(2000.0, max(50.0, float(args["shadow_max_ms"])))
        elif search_max_ms >= 50.0:
            req_obj["shadow_max_ms"] = min(2000.0, max(50.0, search_max_ms))

    advisor = _ADVISOR_POOL.get(
        harness_path=str(harness),
        model_path=model_path,
        agent_mode=agent_mode,
        search_budget=search_budget,
        search_max_ms=max(search_max_ms, DEFAULT_SEARCH_MAX_MS),
        shadow_lookahead=True,
        shadow_k=DEFAULT_SHADOW_K,
        shadow_max_ms=DEFAULT_SEARCH_MAX_MS,
        cdb_path=exp_cfg["cdb_path"],
        extra_script_dir=exp_cfg["extra_script_dir"],
        card_ir=exp_cfg["card_ir"],
    )
    res, meta = advisor.query(req_obj)
    if not res.get("ok"):
        raise RuntimeError(f"advise_move failed: {res}")
    telem = res.get("telemetry")
    if isinstance(telem, dict):
        telem.setdefault("advisor_pid", meta["advisor_pid"])
        telem.setdefault("advisor_reused", meta["advisor_reused"])
        telem.setdefault("rpc_ms", meta["rpc_ms"])
    return res


def _annotate_headless_replay_result(
    result: Dict[str, Any],
    yrp_path: Path,
    parsed: Dict[str, Any],
) -> Dict[str, Any]:
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import yrp_to_shard  # type: ignore

    return yrp_to_shard._annotate_headless_replay_result(result, yrp_path, parsed)


def _tool_analyze_replay(args: Dict[str, Any]) -> Dict[str, Any]:
    yrp_path = _resolve_repo_path(str(args.get("yrp_path", "")))
    if not yrp_path.exists():
        raise FileNotFoundError(f"Replay not found: {yrp_path}")
    model_path = resolve_default_model_path(str(args.get("model_path") or ""))
    blunder_threshold = float(args.get("blunder_threshold", -0.15))

    harness = Path(resolve_default_harness_path())
    if not harness.exists():
        raise FileNotFoundError(f"Harness not found: {harness}")

    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import yrp_to_shard  # type: ignore

    return yrp_to_shard.analyze_replay_compat(
        replay_path=yrp_path,
        harness_exe=harness,
        model_onnx=model_path,
        blunder_threshold=blunder_threshold,
        top_k=3,
        agent_mode="onnx_pv",
        repo_root=REPO_ROOT,
    )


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
    decision_snapshot_p: Optional[Path] = None,
    harness: str = "",
) -> List[str]:
    if mode not in VALID_SESSION_MODES:
        raise ValueError(f"Invalid mode: {mode} (expected {'|'.join(VALID_SESSION_MODES)})")
    persona_clean = persona.strip()
    if persona_clean and persona_clean not in VALID_PERSONAS:
        raise ValueError(
            f"Invalid persona: {persona_clean} (expected one of {', '.join(VALID_PERSONAS)})"
        )

    eff_harness = resolve_default_harness_path(harness)
    exp_cfg = resolve_expansion_config()
    cmd = [
        sys.executable,
        str(bridge),
        "--host", host,
        "--port", str(port),
        "--mode", mode,
        "--model", _to_cli_rel_path(model),
        "--harness", _to_cli_rel_path(eff_harness),
        "--advice-out", str(advice_p),
        "--status-file", str(status_p),
    ]
    if exp_cfg["cdb_path"] and Path(exp_cfg["cdb_path"]).is_file():
        cmd.extend(["--cdb", _to_cli_rel_path(exp_cfg["cdb_path"])])
    if exp_cfg["extra_script_dir"] and Path(exp_cfg["extra_script_dir"]).is_dir():
        cmd.extend(["--extra-script-dir", _to_cli_rel_path(exp_cfg["extra_script_dir"])])
    if exp_cfg["card_ir"] and Path(exp_cfg["card_ir"]).is_file():
        cmd.extend(["--card-ir", _to_cli_rel_path(exp_cfg["card_ir"])])
    if deck:
        cmd.extend(["--deck", _to_cli_rel_path(deck)])
    if room_pass:
        cmd.extend(["--pass", room_pass])
    if persona_clean:
        cmd.extend(["--persona", persona_clean])
    if mode == "mcp_gated":
        cmd.extend(["--control-stdin", "--llm-shadow-lookahead"])
        if decision_snapshot_p is not None:
            cmd.extend(["--decision-snapshot-file", str(decision_snapshot_p)])
    elif decision_snapshot_p is not None:
        cmd.extend(["--decision-snapshot-file", str(decision_snapshot_p)])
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
        snapshot_p, log_p = _session_extra_paths(session_id)
        # Clear stale snapshot/status from a reused session_id
        for stale_p in (status_p, snapshot_p):
            try:
                if stale_p.exists():
                    stale_p.unlink()
            except Exception:
                pass

        bridge = SCRIPT_DIR / "ygo_tcp_bridge.py"
        if not bridge.exists():
            raise FileNotFoundError(f"ygo_tcp_bridge.py not found: {bridge}")

        eff_harness = resolve_default_harness_path()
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
            decision_snapshot_p=(snapshot_p if mode == "mcp_gated" else None),
            harness=eff_harness,
        )

        if mode == "mcp_gated":
            log_fp = log_p.open("a", encoding="utf-8")
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdin=subprocess.PIPE,
                stdout=log_fp,
                stderr=log_fp,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
            _ACTIVE_LOGS[session_id] = log_fp
        else:
            log_fp = None
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
            )
        _ACTIVE_PROCS[session_id] = proc
        meta = {
            "session_id": session_id,
            "pid": proc.pid,
            "host": host,
            "port": port,
            "mode": mode,
            "persona": persona,
            "harness": _to_cli_rel_path(eff_harness),
            "model": _to_cli_rel_path(model),
            "started_at": round(time.time(), 3),
            "status_file": str(status_p),
            "advice_file": str(advice_p),
            "decision_snapshot_file": str(snapshot_p) if mode == "mcp_gated" else "",
            "bridge_log_file": str(log_p) if mode == "mcp_gated" else "",
        }
        meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "action": "start", **meta}

    session_id = str(args.get("session_id") or "")
    if not session_id:
        raise ValueError("session_id is required for status/stop")
    meta_p, status_p, advice_p = _session_meta_paths(session_id)
    snapshot_p, _log_p = _session_extra_paths(session_id)
    meta = _read_json_file(meta_p) or {"session_id": session_id}
    proc = _ACTIVE_PROCS.get(session_id)
    running = False
    exit_code: Optional[int] = None
    if proc is not None:
        exit_code = proc.poll()
        running = exit_code is None

    if action == "status":
        status_data = _read_json_file(status_p)
        snap_data = _read_json_file(snapshot_p) if meta.get("mode") == "mcp_gated" else None
        advice_lines = 0
        if advice_p.exists():
            advice_lines = sum(1 for ln in advice_p.read_text(encoding="utf-8").splitlines() if ln.strip())
        resp: Dict[str, Any] = {
            "ok": True,
            "action": "status",
            "session_id": session_id,
            "running": running,
            "exit_code": exit_code,
            "meta": meta,
            "status": status_data,
            "advice_count": advice_lines,
        }
        if snap_data is not None:
            resp["decision_snapshot_summary"] = {
                "decision_id": snap_data.get("decision_id", ""),
                "awaiting_commit": bool(snap_data.get("awaiting_commit", False)),
                "turn": snap_data.get("turn", 0),
                "phase": snap_data.get("phase", 0),
                "decision_type": snap_data.get("decision_type", ""),
                "num_legal_actions": len(snap_data.get("legal_actions") or []),
            }
        return resp

    # action == "stop"
    if proc is not None and proc.poll() is None:
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=2.0)
        except Exception:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3.0)
        exit_code = proc.returncode
    _ACTIVE_PROCS.pop(session_id, None)
    log_fp = _ACTIVE_LOGS.pop(session_id, None)
    if log_fp is not None:
        try:
            log_fp.close()
        except Exception:
            pass
    status_data = _read_json_file(status_p)
    return {
        "ok": True,
        "action": "stop",
        "session_id": session_id,
        "running": False,
        "exit_code": exit_code,
        "status": status_data,
    }


def _collect_fow_safe_card_codes(snapshot: Dict[str, Any]) -> List[int]:
    """Collect only FoW-safe visible card codes (never touches is_masked opponent hidden cards)."""
    seen: Set[int] = set()
    ordered: List[int] = []

    def _add(raw_code: Any) -> None:
        try:
            cid = int(raw_code or 0) & 0x7FFFFFFF
        except (TypeError, ValueError):
            return
        if cid > 0 and cid not in seen:
            seen.add(cid)
            ordered.append(cid)

    state_json = snapshot.get("state_json") if isinstance(snapshot.get("state_json"), dict) else {}
    for card in (state_json.get("field_cards") or []):
        if not isinstance(card, dict):
            continue
        if bool(card.get("is_masked", False)):
            continue
        _add(card.get("code", 0))
    for raw in (state_json.get("opp_revealed_codes") or []):
        _add(raw)
    opp_known = snapshot.get("opp_known_hand_counts")
    if isinstance(opp_known, dict):
        for raw_k, raw_v in opp_known.items():
            try:
                if int(raw_v) > 0:
                    _add(raw_k)
            except (TypeError, ValueError):
                continue
    for raw in (snapshot.get("my_used_hopt") or []):
        _add(raw)
    for act in (snapshot.get("legal_actions") or []):
        if isinstance(act, dict):
            _add(act.get("card_code", 0))
    return ordered


def _tool_inspect_state(args: Dict[str, Any]) -> Dict[str, Any]:
    session_id = str(args.get("session_id") or "").strip()
    if not session_id:
        raise ValueError("session_id is required")
    include_card_texts = bool(args.get("include_card_texts", True))
    max_desc_chars = max(64, min(4000, int(args.get("max_desc_chars", DEFAULT_DESC_MAX_CHARS))))

    meta_p, status_p, _advice_p = _session_meta_paths(session_id)
    snapshot_p, _log_p = _session_extra_paths(session_id)
    meta = _read_json_file(meta_p) or {"session_id": session_id}
    status_data = _read_json_file(status_p)
    snap_data = _read_json_file(snapshot_p)
    if snap_data is None:
        return {
            "ok": False,
            "error": "snapshot_not_ready",
            "session_id": session_id,
            "mode": (status_data or {}).get("mode", meta.get("mode", "")),
            "awaiting_commit": False,
            "status": status_data,
        }

    exp_cfg = resolve_expansion_config()
    legal_out: List[Dict[str, Any]] = []
    for act in (snap_data.get("legal_actions") or []):
        if isinstance(act, dict):
            legal_out.append(dict(act))

    card_texts: Dict[str, Dict[str, Any]] = {}
    if include_card_texts:
        store = _get_card_text_store(exp_cfg["cdb_path"])
        for cid in _collect_fow_safe_card_codes(snap_data):
            rec = store.get(cid)
            if rec is None:
                continue
            raw_desc = str(rec.get("desc") or "")
            desc_trimmed = raw_desc if len(raw_desc) <= max_desc_chars else (raw_desc[:max_desc_chars] + "…")
            str_map = {
                f"str{i + 1}": str(s)
                for i, s in enumerate(rec.get("strings") or [])
                if str(s or "").strip()
            }
            card_texts[str(cid)] = {
                "id": int(rec["id"]),
                "name": str(rec.get("name") or ""),
                "type": int(rec.get("type", 0)),
                "atk": int(rec.get("atk", 0)),
                "def": int(rec.get("def", 0)),
                "level": int(rec.get("level", 0)),
                "race": int(rec.get("race", 0)),
                "attribute": int(rec.get("attribute", 0)),
                "desc": desc_trimmed,
                "brief": store.format_card_brief(cid, max_desc_chars=max_desc_chars),
                "strings": str_map,
            }
        for act in legal_out:
            cc = int(act.get("card_code", 0) or 0) & 0x7FFFFFFF
            if cc > 0 and not act.get("card_name"):
                act["card_name"] = store.get_name(cc)
            desc_id = act.get("desc_id", 0)
            if desc_id:
                hint = store.get_effect_hint(cc, desc_id)
                if hint:
                    act["effect_hint"] = hint

    state_json = snap_data.get("state_json") if isinstance(snap_data.get("state_json"), dict) else {}
    return {
        "ok": True,
        "session_id": session_id,
        "mode": (status_data or {}).get("mode", meta.get("mode", "")),
        "is_observer": bool((status_data or {}).get("is_observer", False)),
        "awaiting_commit": bool(snap_data.get("awaiting_commit", False)),
        "decision_id": str(snap_data.get("decision_id") or ""),
        "turn": int(snap_data.get("turn", 0)),
        "phase": int(snap_data.get("phase", 0)),
        "decision_type": str(snap_data.get("decision_type") or ""),
        "cancelable": bool(snap_data.get("cancelable", False)),
        "hint_msg": int(snap_data.get("hint_msg", 0) or 0),
        "lp": list(state_json.get("lp") or (status_data or {}).get("lp") or [8000, 8000]),
        "perspective_player": int(state_json.get("perspective_player", 0)),
        "state_json": state_json,
        "opp_known_hand_counts": dict(snap_data.get("opp_known_hand_counts") or {}),
        "recent_public_events": list(snap_data.get("recent_public_events") or []),
        "my_remaining_deck": list(snap_data.get("my_remaining_deck") or []),
        "my_remaining_extra": list(snap_data.get("my_remaining_extra") or []),
        "my_used_hopt": list(snap_data.get("my_used_hopt") or []),
        "legal_actions": legal_out,
        "last_commit_ack": snap_data.get("last_commit_ack") or (status_data or {}).get("last_commit_ack"),
        "ended_reason": str(snap_data.get("ended_reason") or ""),
        "card_texts": card_texts,
        "cdb_path": _to_cli_rel_path(exp_cfg["cdb_path"]),
        "status": status_data,
    }


def _tool_verify_branches(args: Dict[str, Any]) -> Dict[str, Any]:
    session_id = str(args.get("session_id") or "").strip()
    raw_state = args.get("state_json")
    if bool(session_id) == (raw_state is not None):
        raise ValueError("Provide exactly one of session_id or state_json")

    top_k = max(1, min(16, int(args.get("top_k", 5))))
    search_max_ms = min(2000.0, max(50.0, float(args.get("search_max_ms", DEFAULT_SEARCH_MAX_MS))))
    raw_filter_ids = args.get("action_ids")
    filter_ids: Optional[Set[int]] = None
    if isinstance(raw_filter_ids, list) and raw_filter_ids:
        filter_ids = {int(x) for x in raw_filter_ids}

    snap_source: Optional[Dict[str, Any]] = None
    if session_id:
        snapshot_p, _log_p = _session_extra_paths(session_id)
        snap_source = _read_json_file(snapshot_p)
        if snap_source is None:
            raise FileNotFoundError(f"No decision_snapshot.json found for session_id={session_id}")
        legal_actions = list(snap_source.get("legal_actions") or [])
        state_obj = snap_source.get("state_json") if isinstance(snap_source.get("state_json"), dict) else {}
        req_payload: Dict[str, Any] = {
            "decision_type": str(snap_source.get("decision_type") or "IdleCmd"),
            "player": int(state_obj.get("perspective_player", 0)),
            "cancelable": bool(snap_source.get("cancelable", False)),
            "hint_msg": int(snap_source.get("hint_msg", 0) or 0),
            "state": state_obj,
            "legal_actions": legal_actions,
            "public_history": [],
        }
    else:
        if isinstance(raw_state, str):
            parsed = json.loads(raw_state)
        elif isinstance(raw_state, dict):
            parsed = dict(raw_state)
        else:
            raise ValueError("state_json must be a JSON object or JSON string")
        if not isinstance(parsed, dict):
            raise ValueError("state_json must decode to a JSON object")
        req_payload = dict(parsed)
        if "state" not in req_payload and "state_json" in req_payload:
            req_payload["state"] = req_payload.pop("state_json")

    legal_list = req_payload.get("legal_actions") if isinstance(req_payload.get("legal_actions"), list) else []
    eff_k = top_k
    if filter_ids is not None:
        if legal_list:
            eff_k = max(eff_k, min(16, len(legal_list)))
        else:
            eff_k = max(eff_k, min(16, max(top_k, len(filter_ids) * 2)))

    req_payload["top_k"] = eff_k
    req_payload["shadow_lookahead"] = True
    req_payload["shadow_k"] = eff_k
    req_payload["shadow_max_ms"] = search_max_ms

    harness = Path(resolve_default_harness_path())
    model_path = resolve_default_model_path()
    exp_cfg = resolve_expansion_config()
    advisor = _ADVISOR_POOL.get(
        harness_path=str(harness),
        model_path=model_path,
        agent_mode="onnx_pv",
        search_max_ms=DEFAULT_SEARCH_MAX_MS,
        shadow_lookahead=True,
        shadow_k=DEFAULT_SHADOW_K,
        shadow_max_ms=DEFAULT_SEARCH_MAX_MS,
        cdb_path=exp_cfg["cdb_path"],
        extra_script_dir=exp_cfg["extra_script_dir"],
        card_ir=exp_cfg["card_ir"],
    )
    res, meta = advisor.query(req_payload)
    if not res.get("ok"):
        raise RuntimeError(f"verify_branches failed: {res}")

    # Optional card name backfill from CardTextStore
    store = None
    try:
        store = _get_card_text_store(exp_cfg["cdb_path"])
    except Exception:
        store = None

    legal_by_id: Dict[int, Dict[str, Any]] = {}
    for act in legal_list:
        if isinstance(act, dict) and "action_id" in act:
            legal_by_id[int(act["action_id"])] = act

    branches: List[Dict[str, Any]] = []
    for cand in (res.get("candidates") or []):
        if not isinstance(cand, dict):
            continue
        aid = int(cand.get("action_id", -1))
        if filter_ids is not None and aid not in filter_ids:
            continue
        l_act = legal_by_id.get(aid, {})
        cc = int(cand.get("card_code", l_act.get("card_code", 0)) or 0) & 0x7FFFFFFF
        cname = str(cand.get("card_name") or l_act.get("card_name") or "")
        if not cname and cc > 0 and store is not None:
            cname = store.get_name(cc)
        branch: Dict[str, Any] = {
            "action_id": aid,
            "card_code": cc,
            "card_name": cname,
            "category": str(cand.get("category") or l_act.get("category") or ""),
            "prior": cand.get("prior", 0.0),
            "q_value": cand.get("q_value", 0.0),
            "visits": cand.get("visits", 0),
            "outcome_diff": cand.get("outcome_diff"),
            "combo_rollout": cand.get("combo_rollout"),
        }
        branches.append(branch)
        if len(branches) >= top_k:
            break

    telem = dict(res.get("telemetry") or {}) if isinstance(res.get("telemetry"), dict) else {}
    telem["rpc_ms"] = meta["rpc_ms"]
    telem["advisor_pid"] = meta["advisor_pid"]
    telem["advisor_reused"] = meta["advisor_reused"]

    return {
        "ok": True,
        "session_id": session_id or None,
        "decision_id": (snap_source or {}).get("decision_id"),
        "advisor_pid": meta["advisor_pid"],
        "advisor_reused": meta["advisor_reused"],
        "advisor_restarts": meta["advisor_restarts"],
        "harness_path": meta["harness_path"],
        "model_mode": res.get("model_mode"),
        "model_path": res.get("model_path"),
        "root_win_prob": res.get("root_win_prob"),
        "recommended_action_id": res.get("recommended_action_id"),
        "branches": branches,
        "telemetry": telem,
    }


def _tool_commit_action(args: Dict[str, Any]) -> Dict[str, Any]:
    session_id = str(args.get("session_id") or "").strip()
    decision_id = str(args.get("decision_id") or "").strip()
    if not session_id:
        raise ValueError("session_id is required")
    if not decision_id:
        raise ValueError("decision_id is required")
    action_index = args.get("action_index", None)
    action_id = args.get("action_id", None)
    if action_index is None and action_id is None:
        raise ValueError("Either action_index or action_id is required")
    reason = str(args.get("reason") or "").strip()
    wait_ack_ms = max(50, min(15000, int(args.get("wait_ack_ms", 1500))))

    meta_p, status_p, _advice_p = _session_meta_paths(session_id)
    meta = _read_json_file(meta_p) or {}
    status_data = _read_json_file(status_p) or {}
    eff_mode = str(status_data.get("mode") or meta.get("mode") or "").strip().lower()
    is_obs = bool(status_data.get("is_observer", False))

    # Double safety gate: NEVER commit into copilot or observer sessions
    if eff_mode != "mcp_gated" or is_obs:
        return {
            "ok": False,
            "error": "rejected_mode",
            "session_id": session_id,
            "decision_id": decision_id,
            "mode": eff_mode,
            "is_observer": is_obs,
        }

    proc = _ACTIVE_PROCS.get(session_id)
    if proc is None or proc.poll() is not None or proc.stdin is None or proc.stdin.closed:
        return {
            "ok": False,
            "error": "session_not_running",
            "session_id": session_id,
            "decision_id": decision_id,
        }

    cmd_id = f"ack_{uuid.uuid4().hex[:10]}"
    cmd_obj: Dict[str, Any] = {
        "cmd": "commit_action",
        "cmd_id": cmd_id,
        "decision_id": decision_id,
        "reason": reason,
    }
    if action_index is not None:
        cmd_obj["action_index"] = int(action_index)
    if action_id is not None:
        cmd_obj["action_id"] = int(action_id)

    try:
        proc.stdin.write(json.dumps(cmd_obj, ensure_ascii=False) + "\n")
        proc.stdin.flush()
    except OSError as exc:
        return {
            "ok": False,
            "error": f"stdin_write_failed: {exc}",
            "session_id": session_id,
            "decision_id": decision_id,
        }

    deadline = time.monotonic() + (wait_ack_ms / 1000.0)
    while time.monotonic() < deadline:
        cur_status = _read_json_file(status_p)
        if isinstance(cur_status, dict):
            ack = cur_status.get("last_commit_ack")
            if isinstance(ack, dict) and str(ack.get("cmd_id") or "") == cmd_id:
                return {**ack, "session_id": session_id}
        if proc.poll() is not None:
            # Final read after exit
            cur_status = _read_json_file(status_p)
            if isinstance(cur_status, dict):
                ack = cur_status.get("last_commit_ack")
                if isinstance(ack, dict) and str(ack.get("cmd_id") or "") == cmd_id:
                    return {**ack, "session_id": session_id}
            return {
                "ok": False,
                "error": "session_exited_before_ack",
                "session_id": session_id,
                "decision_id": decision_id,
            }
        time.sleep(0.025)

    return {
        "ok": False,
        "error": "ack_timeout",
        "session_id": session_id,
        "decision_id": decision_id,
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
    if name == "inspect_state":
        return _tool_inspect_state(arguments)
    if name == "verify_branches":
        return _tool_verify_branches(arguments)
    if name == "commit_action":
        return _tool_commit_action(arguments)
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
    # 1. initialize & tools/list + schema contracts (all 7 tools)
    init_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp and init_resp["result"]["serverInfo"]["name"] == "ygo-duel-ai-kernel"
    assert handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    list_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_resp is not None
    tools_by_name = {t["name"]: t for t in list_resp["result"]["tools"]}
    names = list(tools_by_name.keys())
    expected_tools = [
        "advise_move",
        "analyze_replay",
        "evolve_deck",
        "run_duel_session",
        "inspect_state",
        "verify_branches",
        "commit_action",
    ]
    assert names == expected_tools, f"unexpected tools: {names}"

    adv_props = tools_by_name["advise_move"]["inputSchema"]["properties"]
    assert adv_props["agent_mode"]["enum"] == list(VALID_AGENT_MODES)
    assert adv_props["search_budget"]["default"] == 8
    assert adv_props["search_max_ms"]["default"] == 40.0

    rep_desc = tools_by_name["analyze_replay"]["description"]
    for ext in SUPPORTED_REPLAY_EXTENSIONS:
        assert ext in rep_desc, f"analyze_replay description missing {ext}"

    sess_props = tools_by_name["run_duel_session"]["inputSchema"]["properties"]
    assert sess_props["persona"]["enum"] == list(VALID_PERSONAS)
    assert sess_props["mode"]["enum"] == list(VALID_SESSION_MODES)

    # Default harness, model, and expansion manifest resolution
    resolved_harness = resolve_default_harness_path("")
    resolved_default_model = resolve_default_model_path("")
    exp_cfg = resolve_expansion_config()
    if Path(HARNESS_CANDIDATES[0]).is_file():
        assert resolved_harness == HARNESS_CANDIDATES[0], f"expected build_m20, got {resolved_harness}"
    if Path(MODEL_CANDIDATES[0]).is_file():
        assert resolved_default_model == MODEL_CANDIDATES[0], f"expected lobby_m19, got {resolved_default_model}"
    assert Path(exp_cfg["cdb_path"]).is_file(), f"missing resolved cdb: {exp_cfg['cdb_path']}"
    assert resolve_default_model_path(DEFAULT_MODEL) == DEFAULT_MODEL

    # 2. Persistent build_m20 verify_branches (cold + warm PID reuse, real outcome_diff + combo_rollout)
    sample_duel_vb = {
        "mode": "sample_duel",
        "deck0": "assets/decks/fire_king_p0.ydk",
        "deck1": "assets/decks/fire_king_p0.ydk",
        "seed": 42,
        "target_decision": 0,
    }
    t_vb1_0 = time.perf_counter()
    vb1_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 21,
            "method": "tools/call",
            "params": {
                "name": "verify_branches",
                "arguments": {"state_json": sample_duel_vb, "top_k": 5, "search_max_ms": 600.0},
            },
        }
    )
    vb1_wall_ms = round((time.perf_counter() - t_vb1_0) * 1000.0, 2)
    assert vb1_resp and vb1_resp["result"]["isError"] is False, f"verify_branches #1 error: {vb1_resp}"
    vb1 = vb1_resp["result"]["structuredContent"]
    assert vb1["ok"] is True and len(vb1["branches"]) >= 1
    assert any(
        isinstance(b.get("outcome_diff"), dict) and "next_decision_type" in b["outcome_diff"]
        for b in vb1["branches"]
    ), f"missing outcome_diff: {vb1['branches']}"
    assert any(isinstance(b.get("combo_rollout"), dict) and b["combo_rollout"].get("has_combo_rollout") for b in vb1["branches"]), f"missing combo_rollout: {vb1['branches']}"
    assert "shadow_ms" in (vb1.get("telemetry") or {})

    t_vb2_0 = time.perf_counter()
    vb2_resp = handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 22,
            "method": "tools/call",
            "params": {
                "name": "verify_branches",
                "arguments": {"state_json": sample_duel_vb, "top_k": 5, "search_max_ms": 600.0},
            },
        }
    )
    vb2_wall_ms = round((time.perf_counter() - t_vb2_0) * 1000.0, 2)
    assert vb2_resp and vb2_resp["result"]["isError"] is False, f"verify_branches #2 error: {vb2_resp}"
    vb2 = vb2_resp["result"]["structuredContent"]
    assert vb2["advisor_pid"] == vb1["advisor_pid"], f"expected persistent PID reuse: {vb1['advisor_pid']} vs {vb2['advisor_pid']}"
    assert vb2["advisor_reused"] is True

    # 3. advise_move (real harness sample_duel: default onnx_pv + neural_search + validation)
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
                "arguments": {"state_json": sample_duel_req, "top_k": 3},
            },
        }
    )
    assert adv_resp and adv_resp["result"]["isError"] is False, f"advise_move error: {adv_resp}"
    adv_data = adv_resp["result"]["structuredContent"]
    assert adv_data["ok"] is True and adv_data["model_mode"] == "onnx_pv" and len(adv_data["candidates"]) >= 1
    assert adv_data.get("telemetry", {}).get("advisor_pid") == vb1["advisor_pid"], "advise_move should reuse same persistent onnx_pv advisor PID"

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
                "arguments": {"state_json": sample_duel_req, "agent_mode": "invalid_mode"},
            },
        }
    )
    assert adv_bad_mode and adv_bad_mode["result"]["isError"] is True

    # 4. analyze_replay (synthetic .yrp & .yrp3d -> real harness)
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

        partial_mock = _annotate_headless_replay_result(
            {"ok": True, "total_steps": 3, "input_responses": 492, "replay_stopped_step": 2},
            yrp_file,
            {"format": "yrp2", "players": ["P0", "P1"]},
        )
        assert partial_mock["analysis_source"] == "headless_replay"
        assert partial_mock["partial_replay"] is True
        assert "stopped early at step 2" in partial_mock.get("warning", "")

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

        # 5. evolve_deck validation check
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

        # 6. run_duel_session persona/mode validation & CLI builder checks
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

        # 7. E2E Mock TCP: copilot mode MUST reject commit_action & send 0 CTOS_RESPONSE
        cp_ready = threading.Event()
        cp_port: List[int] = [0]
        cp_ctos_resps: List[bytes] = []

        def _mock_copilot_srv() -> None:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                srv.bind(("127.0.0.1", 0))
                srv.listen(1)
                srv.settimeout(10.0)
                cp_port[0] = srv.getsockname()[1]
                cp_ready.set()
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
                    conn.settimeout(0.6)
                    try:
                        while True:
                            p, b = ygo_tcp_bridge.recv_frame(conn)
                            if p == ygo_tcp_bridge.CTOS_RESPONSE:
                                cp_ctos_resps.append(b)
                    except (socket.timeout, ConnectionError, EOFError, OSError):
                        pass
                    try:
                        ygo_tcp_bridge.send_frame(conn, ygo_tcp_bridge.STOC_GAME_MSG, bytes([ygo_tcp_bridge.MSG_WIN, 0, 1]))
                        ygo_tcp_bridge.send_frame(conn, ygo_tcp_bridge.STOC_DUEL_END)
                    except OSError:
                        pass

        t_cp = threading.Thread(target=_mock_copilot_srv, daemon=True)
        t_cp.start()
        assert cp_ready.wait(5.0)
        sid_cp = f"selftest_cp_{uuid.uuid4().hex[:6]}"
        start_cp = dispatch_tool_call("run_duel_session", {"action": "start", "session_id": sid_cp, "port": cp_port[0], "mode": "copilot"})
        assert start_cp["ok"] is True
        time.sleep(0.5)
        reject_cp = dispatch_tool_call("commit_action", {"session_id": sid_cp, "decision_id": "d_000001", "action_index": 0})
        assert reject_cp["ok"] is False and reject_cp["error"] == "rejected_mode", f"expected rejected_mode, got {reject_cp}"
        status_cp = dispatch_tool_call("run_duel_session", {"action": "status", "session_id": sid_cp})
        assert status_cp["ok"] is True
        stop_cp = dispatch_tool_call("run_duel_session", {"action": "stop", "session_id": sid_cp})
        assert stop_cp["ok"] is True and stop_cp["running"] is False
        t_cp.join(timeout=5.0)
        assert len(cp_ctos_resps) == 0, f"copilot mode MUST send 0 CTOS_RESPONSE, got {len(cp_ctos_resps)}"

        # 8. E2E Mock TCP: mcp_gated -> inspect_state (DIY 98000108 + FoW) -> verify_branches -> commit_action (valid + stale + invalid)
        diy_code = 98000108  # 暗灵征龙-晦冥 (552 chars in merged_cards.cdb)
        mg_ready = threading.Event()
        mg_port: List[int] = [0]
        mg_received_resp: List[bytes] = []

        def _mock_gated_srv() -> None:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                srv.bind(("127.0.0.1", 0))
                srv.listen(1)
                srv.settimeout(15.0)
                mg_port[0] = srv.getsockname()[1]
                mg_ready.set()
                conn, _ = srv.accept()
                with conn:
                    conn.settimeout(15.0)
                    ygo_tcp_bridge.recv_frame(conn)  # CTOS_PLAYER_INFO
                    ygo_tcp_bridge.recv_frame(conn)  # CTOS_JOIN_GAME
                    ygo_tcp_bridge.send_frame(conn, ygo_tcp_bridge.STOC_JOIN_GAME, struct.pack("<IIBBBB", 0, 0x5 << 16, 0, 0, 0, 0))
                    # Drain CTOS_UPDATE_DECK + CTOS_HS_READY from mcp_gated player
                    ygo_tcp_bridge.recv_frame(conn)
                    ygo_tcp_bridge.recv_frame(conn)
                    ygo_tcp_bridge.send_frame(conn, ygo_tcp_bridge.STOC_DUEL_START)
                    msg_start = bytes([ygo_tcp_bridge.MSG_START, 0, 5]) + struct.pack("<iiHHHH", 8000, 8000, 35, 15, 35, 15)
                    ygo_tcp_bridge.send_frame(conn, ygo_tcp_bridge.STOC_GAME_MSG, msg_start)
                    ygo_tcp_bridge.send_frame(conn, ygo_tcp_bridge.STOC_GAME_MSG, bytes([ygo_tcp_bridge.MSG_NEW_TURN, 0]))
                    ygo_tcp_bridge.send_frame(conn, ygo_tcp_bridge.STOC_GAME_MSG, bytes([ygo_tcp_bridge.MSG_NEW_PHASE]) + struct.pack("<H", 0x0004))
                    # Put DIY card in player's hand & hidden facedown card in opponent's S/T (FoW must mask!)
                    ygo_tcp_bridge.send_frame(
                        conn,
                        ygo_tcp_bridge.STOC_GAME_MSG,
                        bytes([ygo_tcp_bridge.MSG_MOVE]) + struct.pack("<IBBBBBBBBB", diy_code, 0, 0, 0, 0, 0, ygo_tcp_bridge.LOCATION_HAND, 0, ygo_tcp_bridge.POS_FACEUP_ATTACK, 0) + struct.pack("<I", 0),
                    )
                    ygo_tcp_bridge.send_frame(
                        conn,
                        ygo_tcp_bridge.STOC_GAME_MSG,
                        bytes([ygo_tcp_bridge.MSG_MOVE]) + struct.pack("<IBBBBBBBBB", 14558127, 0, 0, 0, 0, 1, ygo_tcp_bridge.LOCATION_SZONE, 0, ygo_tcp_bridge.POS_FACEDOWN, 0) + struct.pack("<I", 0),
                    )
                    # Build IdleCmd: 1 summon (DIY 98000108) + 1 activate (DIY 98000108, desc=diy_code*16) + to_ep
                    idle = bytearray([ygo_tcp_bridge.MSG_SELECT_IDLECMD, 0])
                    idle.append(1)  # summon
                    idle += struct.pack("<IBBB", diy_code, 0, ygo_tcp_bridge.LOCATION_HAND, 0)
                    idle.append(0)  # spsummon
                    idle.append(0)  # repos
                    idle.append(0)  # mset
                    idle.append(0)  # sset
                    idle.append(1)  # activate
                    idle += struct.pack("<IBBBI", diy_code, 0, ygo_tcp_bridge.LOCATION_HAND, 0, diy_code * 16)
                    idle += bytes([0, 1])  # to_bp=0, to_ep=1
                    ygo_tcp_bridge.send_frame(conn, ygo_tcp_bridge.STOC_GAME_MSG, bytes(idle))
                    # Wait for commit_action CTOS_RESPONSE
                    proto, body = ygo_tcp_bridge.recv_frame(conn)
                    if proto == ygo_tcp_bridge.CTOS_RESPONSE:
                        mg_received_resp.append(body)
                    ygo_tcp_bridge.send_frame(conn, ygo_tcp_bridge.STOC_GAME_MSG, bytes([ygo_tcp_bridge.MSG_WIN, 0, 1]))
                    ygo_tcp_bridge.send_frame(conn, ygo_tcp_bridge.STOC_DUEL_END)

        t_mg = threading.Thread(target=_mock_gated_srv, daemon=True)
        t_mg.start()
        assert mg_ready.wait(5.0)
        sid_mg = f"selftest_mg_{uuid.uuid4().hex[:6]}"
        start_mg = dispatch_tool_call(
            "run_duel_session",
            {
                "action": "start",
                "session_id": sid_mg,
                "port": mg_port[0],
                "mode": "mcp_gated",
                "deck": "assets/decks/fire_king_p0.ydk",
            },
        )
        assert start_mg["ok"] is True

        # Wait up to 8s for awaiting_commit decision_snapshot.json
        insp: Dict[str, Any] = {}
        wait_dl = time.monotonic() + 8.0
        while time.monotonic() < wait_dl:
            insp = dispatch_tool_call("inspect_state", {"session_id": sid_mg, "include_card_texts": True, "max_desc_chars": 1200})
            if insp.get("ok") and insp.get("awaiting_commit"):
                break
            time.sleep(0.1)
        assert insp.get("ok") is True and insp.get("awaiting_commit") is True, f"inspect_state not ready: {insp}"
        did = str(insp["decision_id"])
        assert did.startswith("d_"), f"unexpected decision_id: {did}"
        assert str(diy_code) in insp["card_texts"], f"DIY card {diy_code} missing from card_texts"
        diy_text = insp["card_texts"][str(diy_code)]
        assert "暗灵征龙-晦冥" in diy_text["name"]
        assert len(diy_text["desc"]) > 300, f"expected full DIY desc (>300 chars), got {len(diy_text['desc'])}"
        # Verify FoW masking: hidden opp facedown S/T card (14558127) must NOT leak into card_texts or field_cards
        assert "14558127" not in insp["card_texts"], "FoW leak: opponent facedown card leaked into card_texts"
        for fc in insp["state_json"].get("field_cards", []):
            if fc.get("controller") == 1 and fc.get("location") == ygo_tcp_bridge.LOCATION_SZONE:
                assert fc.get("is_masked") is True and int(fc.get("code", 0)) == 0, f"FoW leak in field_cards: {fc}"

        # verify_branches from live session_id (must reuse same persistent PID!)
        vb_sess = dispatch_tool_call("verify_branches", {"session_id": sid_mg, "action_ids": [0, 1], "top_k": 3, "search_max_ms": 600.0})
        assert vb_sess["ok"] is True and vb_sess["advisor_pid"] == vb1["advisor_pid"] and vb_sess["advisor_reused"] is True
        assert all(b["action_id"] in (0, 1) for b in vb_sess["branches"])

        # commit_action rejection checks: stale_decision_id & invalid_index
        stale_ack = dispatch_tool_call("commit_action", {"session_id": sid_mg, "decision_id": "d_999999", "action_index": 0})
        assert stale_ack["ok"] is False and stale_ack["error"] == "stale_decision_id", f"expected stale_decision_id, got {stale_ack}"

        inv_ack = dispatch_tool_call("commit_action", {"session_id": sid_mg, "decision_id": did, "action_index": 99})
        assert inv_ack["ok"] is False and inv_ack["error"] == "invalid_index", f"expected invalid_index, got {inv_ack}"

        # Valid commit_action (action_index=0 -> summon DIY 98000108, raw resp=0)
        ok_ack = dispatch_tool_call("commit_action", {"session_id": sid_mg, "decision_id": did, "action_index": 0, "reason": "selftest_commit"})
        assert ok_ack["ok"] is True and ok_ack["decision_id"] == did and ok_ack["action_index"] == 0, f"expected ok ack, got {ok_ack}"

        t_mg.join(timeout=6.0)
        assert len(mg_received_resp) == 1 and mg_received_resp[0] == struct.pack("<I", 0), f"unexpected CTOS_RESPONSE: {mg_received_resp}"
        # After commit/end, snapshot awaiting_commit must be False
        insp_after = dispatch_tool_call("inspect_state", {"session_id": sid_mg, "include_card_texts": False})
        assert insp_after.get("awaiting_commit") is False

        stop_mg = dispatch_tool_call("run_duel_session", {"action": "stop", "session_id": sid_mg})
        assert stop_mg["ok"] is True and stop_mg["running"] is False

    report = {
        "self_test": "PASS",
        "server_info": SERVER_INFO,
        "tools": names,
        "resolved_harness": _to_cli_rel_path(resolved_harness),
        "resolved_default_model": _to_cli_rel_path(resolved_default_model),
        "expansion_cdb": _to_cli_rel_path(exp_cfg["cdb_path"]),
        "expansion_extra_script_dir": _to_cli_rel_path(exp_cfg["extra_script_dir"]) if exp_cfg["extra_script_dir"] else "",
        "persistent_verify_branches": {
            "advisor_pid": vb1["advisor_pid"],
            "reused_same_pid": vb2["advisor_pid"] == vb1["advisor_pid"] and vb2["advisor_reused"],
            "cold_wall_ms": vb1_wall_ms,
            "warm_wall_ms": vb2_wall_ms,
            "cold_rpc_ms": vb1["telemetry"].get("rpc_ms"),
            "warm_rpc_ms": vb2["telemetry"].get("rpc_ms"),
            "shadow_ms_cold": vb1["telemetry"].get("shadow_ms"),
            "shadow_ms_warm": vb2["telemetry"].get("shadow_ms"),
            "num_branches": len(vb1["branches"]),
        },
        "advise_move_sample": {
            "model_mode": adv_data.get("model_mode"),
            "model_path": adv_data.get("model_path"),
            "root_win_prob": adv_data.get("root_win_prob"),
            "recommended_action_id": adv_data.get("recommended_action_id"),
            "num_candidates": len(adv_data.get("candidates", [])),
            "reused_same_pid": adv_data.get("telemetry", {}).get("advisor_pid") == vb1["advisor_pid"],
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
        "duel_session_copilot_sample": {
            "session_id": sid_cp,
            "commit_rejected_mode": reject_cp.get("error"),
            "ctos_responses_sent": len(cp_ctos_resps),
            "stopped": not stop_cp.get("running", True),
            "persona_schema_and_validation": "PASS",
        },
        "mcp_gated_e2e_sample": {
            "session_id": sid_mg,
            "decision_id": did,
            "diy_card_name": diy_text["name"],
            "diy_desc_len": len(diy_text["desc"]),
            "fow_masked_opp_szone": True,
            "verify_branches_count": len(vb_sess["branches"]),
            "stale_reject": stale_ack.get("error"),
            "invalid_index_reject": inv_ack.get("error"),
            "commit_ok": ok_ack.get("ok"),
            "awaiting_after_commit": insp_after.get("awaiting_commit"),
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
