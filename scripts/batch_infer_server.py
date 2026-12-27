#!/usr/bin/env python3
"""M14 Windows Named Shared Memory (SHM) + PyTorch CUDA dynamic batched inference server.

Matches the exact binary layout defined in src/decision/shm_pv_agent.h:
  - Global header: 64 bytes
  - Per-slot control: 64 bytes
  - Per-slot payload: float32 global[80], entities[96,49], actions[256,36], history[16,24], resp_logits[256]
  - Slot stride: 58,624 bytes (64-byte aligned), max_slots = 32 (~1.79 MB total)

Designed for zero-copy multi-worker self-play/eval batching on RTX GPUs with:
  - Multi-model residency & model_id routing
  - fp32 (default, TF32 disabled for ORT parity) / bf16 / fp16 autocast precision modes
  - ABOVE_NORMAL_PRIORITY_CLASS so heavy C++ workers never starve GPU dispatch
  - Dynamic batching window (--batch-wait-us) with tight per-batch entity/action/history slicing
  - Background heartbeat thread + clean shutdown releasing CUDA VRAM before training
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import json
import os
import signal
import struct
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import train_pv_smoke as tps

# Exact constants matching src/decision/shm_pv_agent.h
SHM_MAGIC = 0x59474F4D  # "YGOM" LE
SHM_PROTOCOL_VERSION = 2
SHM_MAX_SLOTS = 32
SHM_GLOBAL_DIM = 80
SHM_ENTITY_DIM = 49
SHM_ACTION_DIM = 36
SHM_HISTORY_DIM = 24
SHM_MAX_ENTITIES = 96
SHM_MAX_ACTIONS = 256
SHM_MAX_HISTORY = 16
SHM_CARD_TEXT_DIM = 64

SLOT_IDLE = 0
SLOT_REQ_READY = 1
SLOT_RESP_READY = 2
SLOT_ERROR = 3

ERR_OK = 0
ERR_BAD_MODEL = 1
ERR_BAD_SHAPE = 2
ERR_INFER = 3
ERR_SHUTDOWN = 4

HDR_FMT = "<IIIIIIIIIIIIQQ"
HDR_SIZE = struct.calcsize(HDR_FMT)
assert HDR_SIZE == 64, f"Header size mismatch: {HDR_SIZE}"

CTRL_FMT = "<IIIIIIIfQQ16s"
CTRL_SIZE = struct.calcsize(CTRL_FMT)
assert CTRL_SIZE == 64, f"Slot ctrl size mismatch: {CTRL_SIZE}"

OFF_GLOBAL = CTRL_SIZE
BYTES_GLOBAL = SHM_GLOBAL_DIM * 4
OFF_ENTITIES = OFF_GLOBAL + BYTES_GLOBAL
BYTES_ENTITIES = SHM_MAX_ENTITIES * SHM_ENTITY_DIM * 4
OFF_ACTIONS = OFF_ENTITIES + BYTES_ENTITIES
BYTES_ACTIONS = SHM_MAX_ACTIONS * SHM_ACTION_DIM * 4
OFF_HISTORY = OFF_ACTIONS + BYTES_ACTIONS
BYTES_HISTORY = SHM_MAX_HISTORY * SHM_HISTORY_DIM * 4
OFF_ENT_CARD_IDS = OFF_HISTORY + BYTES_HISTORY
BYTES_ENT_CARD_IDS = SHM_MAX_ENTITIES * 4
OFF_ACT_CARD_IDS = OFF_ENT_CARD_IDS + BYTES_ENT_CARD_IDS
BYTES_ACT_CARD_IDS = SHM_MAX_ACTIONS * 4
OFF_RESP_LOGITS = OFF_ACT_CARD_IDS + BYTES_ACT_CARD_IDS
BYTES_RESP_LOGITS = SHM_MAX_ACTIONS * 4
SLOT_STRIDE = OFF_RESP_LOGITS + BYTES_RESP_LOGITS
assert SLOT_STRIDE % 64 == 0, f"Slot stride not 64B-aligned: {SLOT_STRIDE}"
TOTAL_SHM_BYTES = HDR_SIZE + SHM_MAX_SLOTS * SLOT_STRIDE

# Header field byte offsets
HDR_OFF_SERVER_ALIVE = 40
HDR_OFF_HEARTBEAT_MS = 48

# Slot control field byte offsets
CTRL_OFF_STATE = 0
CTRL_OFF_MODEL_ID = 4
CTRL_OFF_NUM_ENT = 8
CTRL_OFF_NUM_ACT = 12
CTRL_OFF_NUM_HIST = 16
CTRL_OFF_SEQ_ID = 20
CTRL_OFF_ERR_CODE = 24
CTRL_OFF_RESP_VALUE = 28
CTRL_OFF_REQ_SUBMIT_US = 32
CTRL_OFF_RESP_READY_US = 40

# Win32 constants
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
PAGE_READWRITE = 0x04
FILE_MAP_ALL_ACCESS = 0x000F001F
WAIT_OBJECT_0 = 0x00000000
WAIT_TIMEOUT = 0x00000102
ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000


def _normalize_win_name(name: str) -> str:
    if name.startswith("Local\\") or name.startswith("Global\\"):
        return name
    return "Local\\" + name


class Win32ShmTransport:
    """Thin ctypes wrapper for Windows Named FileMapping + Named Events."""

    def __init__(self, shm_name: str) -> None:
        if os.name != "nt":
            raise RuntimeError("Win32ShmTransport requires Windows")
        self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._bind_prototypes()

        self.shm_name = shm_name
        self.map_name = _normalize_win_name(shm_name)
        self.req_name = _normalize_win_name(f"{shm_name}_req")
        self.stop_name = _normalize_win_name(f"{shm_name}_stop")

        size_hi = (TOTAL_SHM_BYTES >> 32) & 0xFFFFFFFF
        size_lo = TOTAL_SHM_BYTES & 0xFFFFFFFF
        self.mapping = self.k32.CreateFileMappingW(
            ctypes.c_void_p(INVALID_HANDLE_VALUE),
            None,
            PAGE_READWRITE,
            size_hi,
            size_lo,
            self.map_name,
        )
        if not self.mapping:
            err = ctypes.get_last_error()
            raise OSError(f"CreateFileMappingW({self.map_name}) failed: winerr={err}")

        self.view = self.k32.MapViewOfFile(
            self.mapping,
            FILE_MAP_ALL_ACCESS,
            0,
            0,
            TOTAL_SHM_BYTES,
        )
        if not self.view:
            err = ctypes.get_last_error()
            self.k32.CloseHandle(self.mapping)
            self.mapping = None
            raise OSError(f"MapViewOfFile({self.map_name}) failed: winerr={err}")

        self.base_addr = int(self.view)
        # Zero entire region and write protocol header with server_alive=0 until models are ready.
        ctypes.memset(ctypes.c_void_p(self.base_addr), 0, TOTAL_SHM_BYTES)
        hdr_bytes = struct.pack(
            HDR_FMT,
            SHM_MAGIC,
            SHM_PROTOCOL_VERSION,
            SHM_MAX_SLOTS,
            SHM_GLOBAL_DIM,
            SHM_ENTITY_DIM,
            SHM_ACTION_DIM,
            SHM_HISTORY_DIM,
            SHM_MAX_ENTITIES,
            SHM_MAX_ACTIONS,
            SHM_MAX_HISTORY,
            0,  # server_alive=0 until ready
            SLOT_STRIDE,
            self.tick_ms(),
            0,
        )
        ctypes.memmove(ctypes.c_void_p(self.base_addr), hdr_bytes, HDR_SIZE)

        # Auto-reset request event, manual-reset stop event, per-slot auto-reset response events.
        self.req_event = self.k32.CreateEventW(None, False, False, self.req_name)
        if not self.req_event:
            raise OSError(f"CreateEventW({self.req_name}) failed: winerr={ctypes.get_last_error()}")
        self.stop_event = self.k32.CreateEventW(None, True, False, self.stop_name)
        if not self.stop_event:
            raise OSError(f"CreateEventW({self.stop_name}) failed: winerr={ctypes.get_last_error()}")

        self.resp_events: List[int] = []
        for sid in range(SHM_MAX_SLOTS):
            ev_name = _normalize_win_name(f"{shm_name}_resp_{sid}")
            ev = self.k32.CreateEventW(None, False, False, ev_name)
            if not ev:
                raise OSError(f"CreateEventW({ev_name}) failed: winerr={ctypes.get_last_error()}")
            self.resp_events.append(ev)

        # Pre-bind zero-copy ctypes scalars and numpy views for every slot.
        self.hdr_alive = ctypes.c_uint32.from_address(self.base_addr + HDR_OFF_SERVER_ALIVE)
        self.hdr_hb = ctypes.c_uint64.from_address(self.base_addr + HDR_OFF_HEARTBEAT_MS)

        self.slot_state = []
        self.slot_model_id = []
        self.slot_n_ent = []
        self.slot_n_act = []
        self.slot_n_hist = []
        self.slot_err = []
        self.slot_val = []
        self.slot_g = []
        self.slot_e = []
        self.slot_a = []
        self.slot_h = []
        self.slot_ecids = []
        self.slot_acids = []
        self.slot_resp_logits = []

        raw_buf = (ctypes.c_uint8 * TOTAL_SHM_BYTES).from_address(self.base_addr)
        full_u8 = np.ctypeslib.as_array(raw_buf)
        for sid in range(SHM_MAX_SLOTS):
            sb = self.base_addr + HDR_SIZE + sid * SLOT_STRIDE
            off = HDR_SIZE + sid * SLOT_STRIDE
            self.slot_state.append(ctypes.c_uint32.from_address(sb + CTRL_OFF_STATE))
            self.slot_model_id.append(ctypes.c_uint32.from_address(sb + CTRL_OFF_MODEL_ID))
            self.slot_n_ent.append(ctypes.c_uint32.from_address(sb + CTRL_OFF_NUM_ENT))
            self.slot_n_act.append(ctypes.c_uint32.from_address(sb + CTRL_OFF_NUM_ACT))
            self.slot_n_hist.append(ctypes.c_uint32.from_address(sb + CTRL_OFF_NUM_HIST))
            self.slot_err.append(ctypes.c_uint32.from_address(sb + CTRL_OFF_ERR_CODE))
            self.slot_val.append(ctypes.c_float.from_address(sb + CTRL_OFF_RESP_VALUE))

            self.slot_g.append(np.frombuffer(full_u8[off + OFF_GLOBAL : off + OFF_GLOBAL + BYTES_GLOBAL], dtype=np.float32))
            self.slot_e.append(
                np.frombuffer(full_u8[off + OFF_ENTITIES : off + OFF_ENTITIES + BYTES_ENTITIES], dtype=np.float32).reshape(
                    SHM_MAX_ENTITIES, SHM_ENTITY_DIM
                )
            )
            self.slot_a.append(
                np.frombuffer(full_u8[off + OFF_ACTIONS : off + OFF_ACTIONS + BYTES_ACTIONS], dtype=np.float32).reshape(
                    SHM_MAX_ACTIONS, SHM_ACTION_DIM
                )
            )
            self.slot_h.append(
                np.frombuffer(full_u8[off + OFF_HISTORY : off + OFF_HISTORY + BYTES_HISTORY], dtype=np.float32).reshape(
                    SHM_MAX_HISTORY, SHM_HISTORY_DIM
                )
            )
            self.slot_ecids.append(
                np.frombuffer(full_u8[off + OFF_ENT_CARD_IDS : off + OFF_ENT_CARD_IDS + BYTES_ENT_CARD_IDS], dtype=np.uint32)
            )
            self.slot_acids.append(
                np.frombuffer(full_u8[off + OFF_ACT_CARD_IDS : off + OFF_ACT_CARD_IDS + BYTES_ACT_CARD_IDS], dtype=np.uint32)
            )
            self.slot_resp_logits.append(
                np.frombuffer(full_u8[off + OFF_RESP_LOGITS : off + OFF_RESP_LOGITS + BYTES_RESP_LOGITS], dtype=np.float32)
            )

    def _bind_prototypes(self) -> None:
        k = self.k32
        k.CreateFileMappingW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.DWORD, wt.LPCWSTR]
        k.CreateFileMappingW.restype = ctypes.c_void_p
        k.MapViewOfFile.argtypes = [ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.DWORD, ctypes.c_size_t]
        k.MapViewOfFile.restype = ctypes.c_void_p
        k.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
        k.UnmapViewOfFile.restype = wt.BOOL
        k.CreateEventW.argtypes = [ctypes.c_void_p, wt.BOOL, wt.BOOL, wt.LPCWSTR]
        k.CreateEventW.restype = ctypes.c_void_p
        k.SetEvent.argtypes = [ctypes.c_void_p]
        k.SetEvent.restype = wt.BOOL
        k.WaitForSingleObject.argtypes = [ctypes.c_void_p, wt.DWORD]
        k.WaitForSingleObject.restype = wt.DWORD
        k.CloseHandle.argtypes = [ctypes.c_void_p]
        k.CloseHandle.restype = wt.BOOL
        k.GetCurrentProcess.argtypes = []
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, wt.DWORD]
        k.SetPriorityClass.restype = wt.BOOL
        k.GetTickCount64.argtypes = []
        k.GetTickCount64.restype = ctypes.c_uint64

    def set_above_normal_priority(self) -> bool:
        return bool(self.k32.SetPriorityClass(self.k32.GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS))

    def tick_ms(self) -> int:
        return int(self.k32.GetTickCount64())

    def set_alive(self, alive: bool) -> None:
        self.hdr_hb.value = self.tick_ms()
        self.hdr_alive.value = 1 if alive else 0

    def wait_req(self, timeout_ms: int) -> bool:
        return int(self.k32.WaitForSingleObject(self.req_event, int(timeout_ms))) == WAIT_OBJECT_0

    def is_stop_signaled(self) -> bool:
        return int(self.k32.WaitForSingleObject(self.stop_event, 0)) == WAIT_OBJECT_0

    def signal_slot(self, sid: int) -> None:
        self.k32.SetEvent(self.resp_events[sid])

    def wake_all_error(self, err_code: int = ERR_SHUTDOWN) -> None:
        for sid in range(SHM_MAX_SLOTS):
            if self.slot_state[sid].value == SLOT_REQ_READY:
                self.slot_err[sid].value = err_code
                self.slot_state[sid].value = SLOT_ERROR
            self.k32.SetEvent(self.resp_events[sid])

    def close(self) -> None:
        for ev in getattr(self, "resp_events", []):
            if ev:
                self.k32.CloseHandle(ev)
        self.resp_events = []
        if getattr(self, "req_event", None):
            self.k32.CloseHandle(self.req_event)
            self.req_event = None
        if getattr(self, "stop_event", None):
            self.k32.CloseHandle(self.stop_event)
            self.stop_event = None
        if getattr(self, "view", None):
            self.k32.UnmapViewOfFile(ctypes.c_void_p(self.view))
            self.view = None
        if getattr(self, "mapping", None):
            self.k32.CloseHandle(self.mapping)
            self.mapping = None


def _parse_model_specs(raw_specs: List[str]) -> Dict[int, Path]:
    models: Dict[int, Path] = {}
    for spec in raw_specs:
        for item in spec.split(","):
            tok = item.strip()
            if not tok:
                continue
            if "=" not in tok:
                raise ValueError(f"Invalid --models entry (expected ID=PATH): {tok}")
            k_str, p_str = tok.split("=", 1)
            mid = int(k_str.strip())
            path = Path(p_str.strip())
            if not path.is_file():
                raise FileNotFoundError(f"Model checkpoint not found for model_id={mid}: {path}")
            models[mid] = path
    if not models:
        raise ValueError("At least one model must be provided via --models ID=PATH")
    return models


def _load_model(path: Path, device: torch.device, fallback_arch: str) -> Tuple[torch.nn.Module, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if "model_state" in ckpt else ckpt
    if "model_config" in ckpt and isinstance(ckpt["model_config"], dict):
        cfg = dict(ckpt["model_config"])
    else:
        arch = str(ckpt.get("arch_preset", ""))
        if not arch:
            # Auto-detect v1 vs v2 from state_dict keys/shapes when legacy ckpt omits model_config
            if isinstance(state, dict) and "entity_text_proj.0.weight" in state:
                arch = "entity_crossattn_v2"
            elif (
                isinstance(state, dict)
                and "entity_in.0.weight" in state
                and getattr(state["entity_in.0.weight"], "shape", (0, 0))[1] == SHM_ENTITY_DIM
            ):
                arch = "entity_crossattn_v1"
            else:
                arch = fallback_arch
        cfg = tps.build_model_config(arch)
    # M19.2: Strictly drop training-only privileged critic modules/weights during inference.
    cfg["use_priv_critic"] = False
    if isinstance(state, dict):
        state = {
            k: v
            for k, v in state.items()
            if not k.startswith(("priv_encoder.", "priv_value_head."))
        }
    model = tps.YgoEntityPolicyValueNet(**cfg)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Model load mismatch for {path}: missing={missing} unexpected={unexpected}")
    model.to(device)
    model.eval()
    return model, cfg


B_BUCKETS: Tuple[int, ...] = (1, 2, 4, 8, 16, 32)
E_BUCKETS: Tuple[int, ...] = (32, 64, 96)
A_BUCKETS: Tuple[int, ...] = (32, 64, 128, 256)


def _ceil_bucket(n: int, buckets: Tuple[int, ...]) -> int:
    for b in buckets:
        if n <= b:
            return b
    return buckets[-1]


class _GraphBucketEntry:
    """Static pinned-host + CUDA buffers bound to a single captured CUDAGraph bucket."""

    def __init__(
        self,
        b_bkt: int,
        e_bkt: int,
        a_bkt: int,
        h_bkt: int,
        device: torch.device,
        use_card_text: bool = False,
        card_text_dim: int = SHM_CARD_TEXT_DIM,
    ) -> None:
        self.b_bkt = b_bkt
        self.e_bkt = e_bkt
        self.a_bkt = a_bkt
        self.h_bkt = h_bkt
        self.use_card_text = use_card_text
        self.card_text_dim = card_text_dim

        # Contiguous pinned host buffers for fast DMA H2D / D2H transfers (zero per-req alloc)
        self.pin_g = torch.zeros((b_bkt, SHM_GLOBAL_DIM), dtype=torch.float32, pin_memory=True)
        self.pin_e = torch.zeros((b_bkt, e_bkt, SHM_ENTITY_DIM), dtype=torch.float32, pin_memory=True)
        self.pin_em = torch.zeros((b_bkt, e_bkt), dtype=torch.bool, pin_memory=True)
        self.pin_a = torch.zeros((b_bkt, a_bkt, SHM_ACTION_DIM), dtype=torch.float32, pin_memory=True)
        self.pin_am = torch.zeros((b_bkt, a_bkt), dtype=torch.bool, pin_memory=True)
        self.pin_h = torch.zeros((b_bkt, h_bkt, SHM_HISTORY_DIM), dtype=torch.float32, pin_memory=True)
        self.pin_hm = torch.zeros((b_bkt, h_bkt), dtype=torch.bool, pin_memory=True)
        if use_card_text:
            self.pin_et = torch.zeros((b_bkt, e_bkt, card_text_dim), dtype=torch.float32, pin_memory=True)
            self.pin_at = torch.zeros((b_bkt, a_bkt, card_text_dim), dtype=torch.float32, pin_memory=True)
            self.pin_et_np = self.pin_et.numpy()
            self.pin_at_np = self.pin_at.numpy()
        else:
            self.pin_et = self.pin_at = self.pin_et_np = self.pin_at_np = None

        self.pin_g_np = self.pin_g.numpy()
        self.pin_e_np = self.pin_e.numpy()
        self.pin_em_np = self.pin_em.numpy()
        self.pin_a_np = self.pin_a.numpy()
        self.pin_am_np = self.pin_am.numpy()
        self.pin_h_np = self.pin_h.numpy()
        self.pin_hm_np = self.pin_hm.numpy()

        self.pin_logits = torch.zeros((b_bkt, a_bkt), dtype=torch.float32, pin_memory=True)
        self.pin_val = torch.zeros((b_bkt,), dtype=torch.float32, pin_memory=True)
        self.pin_logits_np = self.pin_logits.numpy()
        self.pin_val_np = self.pin_val.numpy()

        # Static GPU tensors captured by CUDAGraph
        self.gpu_g = torch.zeros((b_bkt, SHM_GLOBAL_DIM), dtype=torch.float32, device=device)
        self.gpu_e = torch.zeros((b_bkt, e_bkt, SHM_ENTITY_DIM), dtype=torch.float32, device=device)
        self.gpu_em = torch.ones((b_bkt, e_bkt), dtype=torch.bool, device=device)
        self.gpu_a = torch.zeros((b_bkt, a_bkt, SHM_ACTION_DIM), dtype=torch.float32, device=device)
        self.gpu_am = torch.ones((b_bkt, a_bkt), dtype=torch.bool, device=device)
        self.gpu_h = torch.zeros((b_bkt, h_bkt, SHM_HISTORY_DIM), dtype=torch.float32, device=device)
        self.gpu_hm = torch.ones((b_bkt, h_bkt), dtype=torch.bool, device=device)
        if use_card_text:
            self.gpu_et = torch.zeros((b_bkt, e_bkt, card_text_dim), dtype=torch.float32, device=device)
            self.gpu_at = torch.zeros((b_bkt, a_bkt, card_text_dim), dtype=torch.float32, device=device)
        else:
            self.gpu_et = self.gpu_at = None

        self.graph: Optional[torch.cuda.CUDAGraph] = None
        self.gpu_logits: Optional[torch.Tensor] = None
        self.gpu_val: Optional[torch.Tensor] = None


class CudaGraphBucketCache:
    """Lazy-capture bucketed CUDA Graph runner sharing one graph memory pool."""

    def __init__(self, device: torch.device, precision: str = "fp32") -> None:
        self.device = device
        self.precision = precision
        self.stream = torch.cuda.Stream(device=device)
        self.pool = torch.cuda.graphs.graph_pool_handle()
        self.cache: Dict[Tuple[int, int, int, int], _GraphBucketEntry] = {}
        self.failed_keys: set = set()
        self.captures = 0
        self.hits = 0
        self.misses = 0
        self.fallbacks = 0

    def _capture(self, key: Tuple[int, int, int, int], model: torch.nn.Module) -> Optional[_GraphBucketEntry]:
        _mid, b_bkt, e_bkt, a_bkt = key
        use_ct = bool(getattr(model, "use_card_text_emb", False))
        ct_dim = int(getattr(model, "card_text_emb_dim", SHM_CARD_TEXT_DIM))
        entry = _GraphBucketEntry(b_bkt, e_bkt, a_bkt, SHM_MAX_HISTORY, self.device, use_card_text=use_ct, card_text_dim=ct_dim)
        try:
            with torch.inference_mode():
                with torch.cuda.stream(self.stream):
                    # Warmup 3x on dedicated stream before capture (required by PyTorch CUDA Graphs)
                    for _ in range(3):
                        _forward_batch(
                            model,
                            entry.gpu_g,
                            entry.gpu_e,
                            entry.gpu_em,
                            entry.gpu_a,
                            entry.gpu_am,
                            entry.gpu_h,
                            entry.gpu_hm,
                            self.precision,
                            self.device,
                            et_t=entry.gpu_et,
                            at_t=entry.gpu_at,
                        )
                    self.stream.synchronize()

                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=self.pool, stream=self.stream):
                        logits_out, val_out = _forward_batch(
                            model,
                            entry.gpu_g,
                            entry.gpu_e,
                            entry.gpu_em,
                            entry.gpu_a,
                            entry.gpu_am,
                            entry.gpu_h,
                            entry.gpu_hm,
                            self.precision,
                            self.device,
                            et_t=entry.gpu_et,
                            at_t=entry.gpu_at,
                        )
                    self.stream.synchronize()
            entry.graph = graph
            entry.gpu_logits = logits_out
            entry.gpu_val = val_out
            self.cache[key] = entry
            self.captures += 1
            return entry
        except Exception as exc:
            self.failed_keys.add(key)
            self.fallbacks += 1
            print(
                json.dumps(
                    {
                        "event": "graph_capture_fallback",
                        "key": list(key),
                        "error": str(exc),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            return None

    def get_entry(self, model_id: int, model: torch.nn.Module, b_act: int, max_e: int, max_a: int) -> Optional[_GraphBucketEntry]:
        b_bkt = _ceil_bucket(b_act, B_BUCKETS)
        e_bkt = _ceil_bucket(max_e, E_BUCKETS)
        a_bkt = _ceil_bucket(max_a, A_BUCKETS)
        key = (model_id, b_bkt, e_bkt, a_bkt)
        entry = self.cache.get(key)
        if entry is not None:
            self.hits += 1
            return entry
        if key in self.failed_keys:
            self.fallbacks += 1
            return None
        self.misses += 1
        return self._capture(key, model)

    def run_entry(self, entry: _GraphBucketEntry, h2d_and_d2h: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        assert entry.graph is not None and entry.gpu_logits is not None and entry.gpu_val is not None
        with torch.cuda.stream(self.stream):
            if h2d_and_d2h:
                entry.gpu_g.copy_(entry.pin_g, non_blocking=True)
                entry.gpu_e.copy_(entry.pin_e, non_blocking=True)
                entry.gpu_em.copy_(entry.pin_em, non_blocking=True)
                entry.gpu_a.copy_(entry.pin_a, non_blocking=True)
                entry.gpu_am.copy_(entry.pin_am, non_blocking=True)
                entry.gpu_h.copy_(entry.pin_h, non_blocking=True)
                entry.gpu_hm.copy_(entry.pin_hm, non_blocking=True)
                if entry.use_card_text and entry.gpu_et is not None and entry.pin_et is not None:
                    entry.gpu_et.copy_(entry.pin_et, non_blocking=True)
                    entry.gpu_at.copy_(entry.pin_at, non_blocking=True)
            entry.graph.replay()
            if h2d_and_d2h:
                entry.pin_logits.copy_(entry.gpu_logits, non_blocking=True)
                entry.pin_val.copy_(entry.gpu_val, non_blocking=True)
        self.stream.synchronize()
        return entry.pin_logits_np, entry.pin_val_np

    def stats(self) -> dict:
        total = self.hits + self.misses + self.fallbacks
        return {
            "graph_captures": self.captures,
            "graph_hits": self.hits,
            "graph_misses": self.misses,
            "graph_fallbacks": self.fallbacks,
            "graph_hit_rate": round(self.hits / total, 4) if total > 0 else 0.0,
        }

    def clear(self) -> None:
        self.cache.clear()
        self.failed_keys.clear()


def _forward_batch(
    model: torch.nn.Module,
    g_t: torch.Tensor,
    e_t: torch.Tensor,
    em_t: torch.Tensor,
    a_t: torch.Tensor,
    am_t: torch.Tensor,
    h_t: torch.Tensor,
    hm_t: torch.Tensor,
    precision: str,
    device: torch.device,
    et_t: Optional[torch.Tensor] = None,
    at_t: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    use_ct = bool(getattr(model, "use_card_text_emb", False))
    with torch.inference_mode():
        if device.type == "cuda" and precision in ("bf16", "fp16"):
            amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                if use_ct:
                    out = model(g_t, e_t, em_t, a_t, am_t, h_t, hm_t, entity_text_emb=et_t, action_text_emb=at_t)
                else:
                    out = model(g_t, e_t, em_t, a_t, am_t, h_t, hm_t)
        else:
            if use_ct:
                out = model(g_t, e_t, em_t, a_t, am_t, h_t, hm_t, entity_text_emb=et_t, action_text_emb=at_t)
            else:
                out = model(g_t, e_t, em_t, a_t, am_t, h_t, hm_t)
    # Model returns (logits, value) or (logits, value, aux_dict)
    logits = out[0].float()
    value = out[1].float()
    return logits, value


def main() -> int:
    parser = argparse.ArgumentParser(description="Windows SHM + PyTorch CUDA dynamic batched inference server")
    parser.add_argument("--shm-name", type=str, required=True, help="Windows named SHM base name")
    parser.add_argument("--models", type=str, nargs="+", required=True, help="Mapping(s) ID=PATH.pt")
    parser.add_argument("--arch-preset", type=str, default="entity_crossattn_v1")
    parser.add_argument("--precision", type=str, choices=("fp32", "bf16", "fp16"), default="fp32")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-wait-us", type=int, default=400, help="Dynamic micro-batch wait window in us")
    parser.add_argument("--target-batch", type=int, default=8, help="Dispatch immediately when batch reaches N")
    parser.add_argument("--heartbeat-ms", type=int, default=200, help="Heartbeat update interval in ms")
    parser.add_argument("--exit-on-stdin-eof", action="store_true", help="Exit cleanly if parent closes stdin")
    parser.add_argument("--no-priority-boost", action="store_true")
    parser.add_argument("--card-text-emb", type=str, default=str(tps.DEFAULT_CARD_TEXT_EMB_NPZ))
    parser.add_argument(
        "--cuda-graph",
        dest="cuda_graph",
        action="store_true",
        default=True,
        help="Enable bucketed CUDA Graph replay with pinned host buffers (default on CUDA)",
    )
    parser.add_argument(
        "--no-cuda-graph",
        dest="cuda_graph",
        action="store_false",
        help="Disable CUDA Graph and run eager PyTorch forward (for A/B benchmarks)",
    )
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print(json.dumps({"event": "error", "error": "CUDA requested but not available"}), flush=True)
        return 1

    device = torch.device(args.device)
    use_cuda_graph = bool(args.cuda_graph and device.type == "cuda")
    # Disable TF32 for FP32 mode so outputs match C++ ORT tightly (< 1e-5).
    if args.precision == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    model_paths = _parse_model_specs(args.models)
    shm = Win32ShmTransport(args.shm_name)
    prio_ok = False
    if not args.no_priority_boost:
        prio_ok = shm.set_above_normal_priority()

    stop_flag = threading.Event()

    def _on_signal(_sig, _frame) -> None:
        stop_flag.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    if args.exit_on_stdin_eof:
        def _watch_stdin() -> None:
            try:
                while not stop_flag.is_set():
                    line = sys.stdin.readline()
                    if not line:
                        stop_flag.set()
                        break
                    if line.strip().lower() in ("stop", "quit", "exit"):
                        stop_flag.set()
                        break
            except Exception:
                stop_flag.set()

        threading.Thread(target=_watch_stdin, daemon=True).start()

    hb_stop = threading.Event()

    def _heartbeat_loop() -> None:
        interval_s = max(0.05, args.heartbeat_ms / 1000.0)
        while not hb_stop.is_set():
            shm.hdr_hb.value = shm.tick_ms()
            hb_stop.wait(interval_s)

    models: Dict[int, torch.nn.Module] = {}
    cg_cache: Optional[CudaGraphBucketCache] = None
    total_reqs = 0
    total_batches = 0
    total_batch_items = 0
    total_gpu_ms = 0.0
    wait_samples_ms: List[float] = []
    peak_vram_mb = 0.0

    # Pre-allocate reusable CPU staging buffers (max_slots rows).
    buf_g = np.zeros((SHM_MAX_SLOTS, SHM_GLOBAL_DIM), dtype=np.float32)
    buf_e = np.zeros((SHM_MAX_SLOTS, SHM_MAX_ENTITIES, SHM_ENTITY_DIM), dtype=np.float32)
    buf_em = np.zeros((SHM_MAX_SLOTS, SHM_MAX_ENTITIES), dtype=np.bool_)
    buf_a = np.zeros((SHM_MAX_SLOTS, SHM_MAX_ACTIONS, SHM_ACTION_DIM), dtype=np.float32)
    buf_am = np.zeros((SHM_MAX_SLOTS, SHM_MAX_ACTIONS), dtype=np.bool_)
    buf_h = np.zeros((SHM_MAX_SLOTS, SHM_MAX_HISTORY, SHM_HISTORY_DIM), dtype=np.float32)
    buf_hm = np.zeros((SHM_MAX_SLOTS, SHM_MAX_HISTORY), dtype=np.bool_)
    buf_et = np.zeros((SHM_MAX_SLOTS, SHM_MAX_ENTITIES, SHM_CARD_TEXT_DIM), dtype=np.float32)
    buf_at = np.zeros((SHM_MAX_SLOTS, SHM_MAX_ACTIONS, SHM_CARD_TEXT_DIM), dtype=np.float32)
    card_text_table: Optional[tps.CardTextEmbTable] = None

    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for mid, mpath in sorted(model_paths.items()):
            mod, cfg = _load_model(mpath, device, args.arch_preset)
            models[mid] = mod
            use_ct_m = bool(getattr(mod, "use_card_text_emb", False))
            if use_ct_m and card_text_table is None:
                ct_p = Path(args.card_text_emb)
                card_text_table = tps.CardTextEmbTable.from_npz(ct_p) if ct_p.is_file() else tps.CardTextEmbTable.empty(SHM_CARD_TEXT_DIM)
            # Warmup once on CUDA to avoid first-batch kernel compilation jitter during self-play.
            wg = torch.zeros((1, SHM_GLOBAL_DIM), dtype=torch.float32, device=device)
            we = torch.zeros((1, 8, SHM_ENTITY_DIM), dtype=torch.float32, device=device)
            wem = torch.ones((1, 8), dtype=torch.bool, device=device)
            wa = torch.zeros((1, 4, SHM_ACTION_DIM), dtype=torch.float32, device=device)
            wam = torch.ones((1, 4), dtype=torch.bool, device=device)
            wh = torch.zeros((1, 4, SHM_HISTORY_DIM), dtype=torch.float32, device=device)
            whm = torch.ones((1, 4), dtype=torch.bool, device=device)
            wet = torch.zeros((1, 8, SHM_CARD_TEXT_DIM), dtype=torch.float32, device=device) if use_ct_m else None
            wat = torch.zeros((1, 4, SHM_CARD_TEXT_DIM), dtype=torch.float32, device=device) if use_ct_m else None
            _forward_batch(mod, wg, we, wem, wa, wam, wh, whm, args.precision, device, et_t=wet, at_t=wat)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            if use_cuda_graph:
                cg_cache = CudaGraphBucketCache(device=device, precision=args.precision)
            vram_mb = torch.cuda.memory_allocated(device) / (1024.0 * 1024.0)
        else:
            vram_mb = 0.0

        hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
        hb_thread.start()
        shm.set_alive(True)

        print(
            json.dumps(
                {
                    "event": "ready",
                    "pid": os.getpid(),
                    "shm_name": args.shm_name,
                    "models": sorted(models.keys()),
                    "precision": args.precision,
                    "device": str(device),
                    "cuda_graph": use_cuda_graph,
                    "priority_boost": prio_ok,
                    "batch_wait_us": args.batch_wait_us,
                    "target_batch": args.target_batch,
                    "vram_mb": round(vram_mb, 2),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

        wait_ns = max(0, int(args.batch_wait_us)) * 1000
        target_batch = max(1, min(SHM_MAX_SLOTS, int(args.target_batch)))

        while not stop_flag.is_set() and not shm.is_stop_signaled():
            # Collect any already-pending slots immediately, else sleep briefly on req_event.
            ready: List[int] = [sid for sid in range(SHM_MAX_SLOTS) if shm.slot_state[sid].value == SLOT_REQ_READY]
            if not ready:
                shm.wait_req(5)
                if stop_flag.is_set() or shm.is_stop_signaled():
                    break
                ready = [sid for sid in range(SHM_MAX_SLOTS) if shm.slot_state[sid].value == SLOT_REQ_READY]
                if not ready:
                    continue

            t_first = time.perf_counter_ns()
            if wait_ns > 0 and len(ready) < target_batch:
                deadline = t_first + wait_ns
                seen = set(ready)
                while len(ready) < target_batch:
                    if time.perf_counter_ns() >= deadline or stop_flag.is_set():
                        break
                    for sid in range(SHM_MAX_SLOTS):
                        if sid not in seen and shm.slot_state[sid].value == SLOT_REQ_READY:
                            ready.append(sid)
                            seen.add(sid)
                    if len(ready) < target_batch:
                        time.sleep(0)

            wait_ms = (time.perf_counter_ns() - t_first) / 1e6
            if len(wait_samples_ms) < 50000:
                wait_samples_ms.append(wait_ms)

            # Group ready slots by model_id so each model runs a single fused CUDA forward pass.
            by_model: Dict[int, List[int]] = defaultdict(list)
            for sid in ready:
                mid = int(shm.slot_model_id[sid].value)
                by_model[mid].append(sid)

            for mid, sids in by_model.items():
                mod = models.get(mid)
                if mod is None:
                    for sid in sids:
                        shm.slot_err[sid].value = ERR_BAD_MODEL
                        shm.slot_state[sid].value = SLOT_ERROR
                        shm.signal_slot(sid)
                    continue

                bsz = len(sids)
                valid_sids: List[int] = []
                n_ents: List[int] = []
                n_acts: List[int] = []
                n_hists: List[int] = []
                for sid in sids:
                    ne = int(shm.slot_n_ent[sid].value)
                    na = int(shm.slot_n_act[sid].value)
                    nh = int(shm.slot_n_hist[sid].value)
                    if ne > SHM_MAX_ENTITIES or na > SHM_MAX_ACTIONS or nh > SHM_MAX_HISTORY:
                        shm.slot_err[sid].value = ERR_BAD_SHAPE
                        shm.slot_state[sid].value = SLOT_ERROR
                        shm.signal_slot(sid)
                        continue
                    valid_sids.append(sid)
                    n_ents.append(ne)
                    n_acts.append(na)
                    n_hists.append(nh)

                if not valid_sids:
                    continue

                bsz = len(valid_sids)
                max_e = max(1, max(n_ents))
                max_a = max(1, max(n_acts))
                max_h = max(1, max(n_hists))

                tg0 = time.perf_counter_ns()
                entry: Optional[_GraphBucketEntry] = None
                if cg_cache is not None:
                    entry = cg_cache.get_entry(mid, mod, bsz, max_e, max_a)

                if entry is not None:
                    em_np = entry.pin_em_np
                    am_np = entry.pin_am_np
                    hm_np = entry.pin_hm_np
                    em_np.fill(False)
                    am_np.fill(False)
                    hm_np.fill(False)
                    g_np = entry.pin_g_np
                    e_np = entry.pin_e_np
                    a_np = entry.pin_a_np
                    h_np = entry.pin_h_np
                    et_np = entry.pin_et_np
                    at_np = entry.pin_at_np
                    if et_np is not None:
                        et_np.fill(0.0)
                    if at_np is not None:
                        at_np.fill(0.0)

                    for row, sid in enumerate(valid_sids):
                        g_np[row] = shm.slot_g[sid]
                        ne = n_ents[row]
                        na = n_acts[row]
                        nh = n_hists[row]
                        if ne > 0:
                            e_np[row, :ne] = shm.slot_e[sid][:ne]
                            em_np[row, :ne] = True
                            if et_np is not None and card_text_table is not None:
                                et_np[row, :ne] = card_text_table.lookup(shm.slot_ecids[sid][:ne])
                        if na > 0:
                            a_np[row, :na] = shm.slot_a[sid][:na]
                            am_np[row, :na] = True
                            if at_np is not None and card_text_table is not None:
                                at_np[row, :na] = card_text_table.lookup(shm.slot_acids[sid][:na])
                        if nh > 0:
                            h_np[row, :nh] = shm.slot_h[sid][:nh]
                            hm_np[row, :nh] = True
                    # Keep padded batch rows finite (outputs beyond [:bsz] are discarded)
                    if bsz < entry.b_bkt:
                        em_np[bsz:, 0] = True
                        am_np[bsz:, 0] = True
                        hm_np[bsz:, 0] = True

                    try:
                        logits_np, val_np = cg_cache.run_entry(entry, h2d_and_d2h=True)
                    except Exception as exc:
                        for sid in valid_sids:
                            shm.slot_err[sid].value = ERR_INFER
                            shm.slot_state[sid].value = SLOT_ERROR
                            shm.signal_slot(sid)
                        print(json.dumps({"event": "infer_error", "error": str(exc)}), flush=True)
                        continue
                else:
                    em_slice = buf_em[:bsz, :max_e]
                    am_slice = buf_am[:bsz, :max_a]
                    hm_slice = buf_hm[:bsz, :max_h]
                    em_slice.fill(False)
                    am_slice.fill(False)
                    hm_slice.fill(False)
                    e_slice = buf_e[:bsz, :max_e, :]
                    a_slice = buf_a[:bsz, :max_a, :]
                    h_slice = buf_h[:bsz, :max_h, :]
                    e_slice.fill(0.0)
                    a_slice.fill(0.0)
                    h_slice.fill(0.0)
                    g_slice = buf_g[:bsz, :]
                    use_ct_e = bool(getattr(mod, "use_card_text_emb", False))
                    et_slice = buf_et[:bsz, :max_e, :] if use_ct_e else None
                    at_slice = buf_at[:bsz, :max_a, :] if use_ct_e else None
                    if et_slice is not None:
                        et_slice.fill(0.0)
                    if at_slice is not None:
                        at_slice.fill(0.0)

                    for row, sid in enumerate(valid_sids):
                        g_slice[row] = shm.slot_g[sid]
                        ne = n_ents[row]
                        na = n_acts[row]
                        nh = n_hists[row]
                        if ne > 0:
                            e_slice[row, :ne] = shm.slot_e[sid][:ne]
                            em_slice[row, :ne] = True
                            if et_slice is not None and card_text_table is not None:
                                et_slice[row, :ne] = card_text_table.lookup(shm.slot_ecids[sid][:ne])
                        if na > 0:
                            a_slice[row, :na] = shm.slot_a[sid][:na]
                            am_slice[row, :na] = True
                            if at_slice is not None and card_text_table is not None:
                                at_slice[row, :na] = card_text_table.lookup(shm.slot_acids[sid][:na])
                        if nh > 0:
                            h_slice[row, :nh] = shm.slot_h[sid][:nh]
                            hm_slice[row, :nh] = True

                    try:
                        g_t = torch.from_numpy(g_slice).to(device)
                        e_t = torch.from_numpy(e_slice).to(device)
                        em_t = torch.from_numpy(em_slice).to(device)
                        a_t = torch.from_numpy(a_slice).to(device)
                        am_t = torch.from_numpy(am_slice).to(device)
                        h_t = torch.from_numpy(h_slice).to(device)
                        hm_t = torch.from_numpy(hm_slice).to(device)
                        et_t = torch.from_numpy(et_slice).to(device) if et_slice is not None else None
                        at_t = torch.from_numpy(at_slice).to(device) if at_slice is not None else None
                        logits_t, val_t = _forward_batch(
                            mod, g_t, e_t, em_t, a_t, am_t, h_t, hm_t, args.precision, device,
                            et_t=et_t, at_t=at_t,
                        )
                        logits_np = logits_t.cpu().numpy()
                        val_np = val_t.cpu().numpy()
                    except Exception as exc:
                        for sid in valid_sids:
                            shm.slot_err[sid].value = ERR_INFER
                            shm.slot_state[sid].value = SLOT_ERROR
                            shm.signal_slot(sid)
                        print(json.dumps({"event": "infer_error", "error": str(exc)}), flush=True)
                        continue
                gpu_ms = (time.perf_counter_ns() - tg0) / 1e6

                total_reqs += bsz
                total_batches += 1
                total_batch_items += bsz
                total_gpu_ms += gpu_ms

                for row, sid in enumerate(valid_sids):
                    na = n_acts[row]
                    if na > 0:
                        shm.slot_resp_logits[sid][:na] = logits_np[row, :na]
                    shm.slot_val[sid].value = float(val_np[row])
                    shm.slot_err[sid].value = ERR_OK
                    shm.slot_state[sid].value = SLOT_RESP_READY
                    shm.signal_slot(sid)

        if device.type == "cuda":
            peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    finally:
        hb_stop.set()
        shm.set_alive(False)
        shm.wake_all_error(ERR_SHUTDOWN)
        shm.close()
        cg_stats = cg_cache.stats() if cg_cache is not None else {
            "graph_captures": 0,
            "graph_hits": 0,
            "graph_misses": 0,
            "graph_fallbacks": 0,
            "graph_hit_rate": 0.0,
        }
        if cg_cache is not None:
            cg_cache.clear()
            cg_cache = None
        models.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    p95_wait_ms = float(np.percentile(wait_samples_ms, 95)) if wait_samples_ms else 0.0
    summary = {
        "event": "shutdown",
        "shm_name": args.shm_name,
        "precision": args.precision,
        "cuda_graph": use_cuda_graph,
        "total_reqs": total_reqs,
        "total_batches": total_batches,
        "avg_batch_size": round(total_batch_items / total_batches, 3) if total_batches > 0 else 0.0,
        "avg_gpu_ms": round(total_gpu_ms / total_batches, 4) if total_batches > 0 else 0.0,
        "p95_wait_ms": round(p95_wait_ms, 4),
        "peak_vram_mb": round(peak_vram_mb, 2),
        **cg_stats,
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
