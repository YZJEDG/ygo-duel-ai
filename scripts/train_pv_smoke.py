#!/usr/bin/env python3
"""Lightweight Entity-Attention Policy-Value smoke trainer with watchdogs and ONNX export."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

GLOBAL_DIM = 32
GLOBAL_DIM_V2 = 48
GLOBAL_DIM_V3 = 64
GLOBAL_DIM_V4 = 80
ENTITY_DIM = 48
ENTITY_DIM_V2 = 49
ACTION_DIM = 32
ACTION_DIM_V2 = 36
HISTORY_DIM = 24
MAX_HISTORY = 16
CARD_TEXT_EMB_DIM = 64
PRIV_GLOBAL_DIM = 32
DEFAULT_CARD_TEXT_EMB_NPZ = Path("data/cache/card_text_emb.npz")


class CardTextEmbTable:
    """Fast vectorized lookup table for 64-dim card text semantic priors (0/missing -> zero vector)."""

    def __init__(self, card_ids: np.ndarray, embeddings: np.ndarray, meta: dict | None = None) -> None:
        cids = np.asarray(card_ids, dtype=np.int32).reshape(-1)
        embs = np.asarray(embeddings, dtype=np.float32)
        if embs.ndim != 2:
            raise ValueError(f"Expected 2D card_text_emb array, got {embs.shape}")
        if cids.shape[0] != embs.shape[0]:
            raise ValueError(f"card_ids length {cids.shape[0]} != embeddings rows {embs.shape[0]}")
        order = np.argsort(cids)
        self.sorted_ids = cids[order].astype(np.int32, copy=False)
        self.dim = int(embs.shape[1])
        # Row 0 is reserved for unknown/hidden/zero card_id; valid entries sit at index + 1.
        self.table = np.zeros((embs.shape[0] + 1, self.dim), dtype=np.float32)
        self.table_with_zero = np.zeros((embs.shape[0] + 1, self.dim), dtype=np.float16)
        if embs.shape[0] > 0:
            ordered = embs[order]
            self.table[1:] = ordered
            self.table_with_zero[1:] = ordered.astype(np.float16, copy=False)
        self.meta = dict(meta or {})

    @classmethod
    def from_npz(cls, path: Path) -> "CardTextEmbTable":
        with np.load(path, allow_pickle=False) as d:
            cids = np.asarray(d["card_ids"], dtype=np.int32)
            embs = np.asarray(d["embeddings"], dtype=np.float32)
            meta = json.loads(str(d["meta_json"])) if "meta_json" in d.files else {}
        return cls(cids, embs, meta)

    @classmethod
    def empty(cls, dim: int = CARD_TEXT_EMB_DIM) -> "CardTextEmbTable":
        return cls(np.zeros((0,), dtype=np.int32), np.zeros((0, dim), dtype=np.float32), {"encoder": "empty"})

    def map_ids_to_indices(self, card_ids: np.ndarray) -> np.ndarray:
        """Batch-map raw card_ids to int32 row indices in [0, M] (0 = zero sentinel for missing/0)."""
        arr = np.asarray(card_ids, dtype=np.int64)
        orig_shape = arr.shape
        if arr.size == 0 or self.sorted_ids.size == 0:
            return np.zeros(orig_shape, dtype=np.int32)
        flat = (arr.reshape(-1) & 0x7FFFFFFF).astype(np.int32, copy=False)
        idx = np.searchsorted(self.sorted_ids, flat)
        safe_idx = np.minimum(idx, self.sorted_ids.size - 1)
        hit = (flat > 0) & (idx < self.sorted_ids.size) & (self.sorted_ids[safe_idx] == flat)
        row_idx = np.where(hit, idx + 1, 0).astype(np.int32, copy=False)
        return row_idx.reshape(orig_shape)

    def as_torch_table(self, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        src = self.table_with_zero if dtype == torch.float16 else self.table
        return torch.from_numpy(src).to(device=device, dtype=dtype).contiguous()

    def lookup(self, ids: np.ndarray) -> np.ndarray:
        row_idx = self.map_ids_to_indices(ids)
        if row_idx.size == 0 or self.sorted_ids.size == 0:
            return np.zeros((*row_idx.shape, self.dim), dtype=np.float32)
        return self.table[row_idx]


def _resolve_text_emb_batch(
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    use_text: bool,
    table_gpu: torch.Tensor | None = None,
    non_blocking: bool = False,
) -> Tuple[torch.Tensor | None, torch.Tensor | None]:
    if not use_text:
        return None, None
    if table_gpu is not None and "entity_card_idx" in batch and "action_card_idx" in batch:
        ei = batch["entity_card_idx"].to(device, non_blocking=non_blocking).long()
        ai = batch["action_card_idx"].to(device, non_blocking=non_blocking).long()
        return table_gpu[ei], table_gpu[ai]
    if "entity_text_emb" in batch and "action_text_emb" in batch:
        return (
            batch["entity_text_emb"].to(device, non_blocking=non_blocking),
            batch["action_text_emb"].to(device, non_blocking=non_blocking),
        )
    return None, None


def _normalize_global_vec(arr: np.ndarray) -> np.ndarray:
    g = np.asarray(arr, dtype=np.float32)
    if g.shape == (GLOBAL_DIM_V4,):
        return g
    if g.shape in ((GLOBAL_DIM,), (GLOBAL_DIM_V2,), (GLOBAL_DIM_V3,)):
        out = np.zeros((GLOBAL_DIM_V4,), dtype=np.float32)
        out[: g.shape[0]] = g
        return out
    raise ValueError(f"Unsupported global feature shape: {g.shape} (expected (32,), (48,), (64,), or (80,))")


def _normalize_entities_arr(raw) -> np.ndarray:
    if raw is None:
        return np.zeros((0, ENTITY_DIM_V2), dtype=np.float32)
    e = np.asarray(raw, dtype=np.float32)
    if e.ndim == 1 and e.size == 0:
        return np.zeros((0, ENTITY_DIM_V2), dtype=np.float32)
    if e.ndim == 2 and e.shape[1] == ENTITY_DIM_V2:
        return e
    if e.ndim == 2 and e.shape[1] == ENTITY_DIM:
        out = np.zeros((e.shape[0], ENTITY_DIM_V2), dtype=np.float32)
        out[:, :ENTITY_DIM] = e
        return out
    raise ValueError(f"Unsupported entity feature shape: {e.shape} (expected (*, 48) or (*, 49))")


def _normalize_actions_arr(raw) -> np.ndarray:
    a = np.asarray(raw, dtype=np.float32)
    if a.ndim == 1 and a.size == 0:
        return np.zeros((0, ACTION_DIM_V2), dtype=np.float32)
    if a.ndim == 2 and a.shape[1] == ACTION_DIM_V2:
        return a
    if a.ndim == 2 and a.shape[1] == ACTION_DIM:
        out = np.zeros((a.shape[0], ACTION_DIM_V2), dtype=np.float32)
        out[:, :ACTION_DIM] = a
        return out
    raise ValueError(f"Unsupported action feature shape: {a.shape} (expected (*, 32) or (*, 36))")


def _normalize_history_arr(raw) -> np.ndarray:
    if raw is None:
        return np.zeros((0, HISTORY_DIM), dtype=np.float32)
    h = np.asarray(raw, dtype=np.float32)
    if h.ndim == 1 and h.size == 0:
        return np.zeros((0, HISTORY_DIM), dtype=np.float32)
    if h.ndim != 2 or (h.shape[0] > 0 and h.shape[1] != HISTORY_DIM):
        raise ValueError(f"Unsupported history feature shape: {h.shape} (expected (*, {HISTORY_DIM}))")
    if h.shape[0] > MAX_HISTORY:
        h = h[-MAX_HISTORY:]
    return h


class YgoDataset(Dataset):
    """Stores variable-length TensorObservation samples in compact CSR numpy arrays."""

    def __init__(
        self,
        globals_arr: np.ndarray,
        entities_flat: np.ndarray,
        entity_offsets: np.ndarray,
        actions_flat: np.ndarray,
        action_offsets: np.ndarray,
        action_idx: np.ndarray,
        z_arr: np.ndarray,
        match_ids: np.ndarray,
        indices: np.ndarray,
        histories_flat: np.ndarray | None = None,
        history_offsets: np.ndarray | None = None,
        is_human: np.ndarray | None = None,
        aux_opp_handtrap: np.ndarray | None = None,
        aux_opp_ht_valid: np.ndarray | None = None,
        aux_resource_delta: np.ndarray | None = None,
        aux_res_valid: np.ndarray | None = None,
        policy_mask: np.ndarray | None = None,
        policy_targets_flat: np.ndarray | None = None,
        val_mask: np.ndarray | None = None,
        is_correction: np.ndarray | None = None,
        sample_weight: np.ndarray | None = None,
        entity_card_ids_flat: np.ndarray | None = None,
        action_card_ids_flat: np.ndarray | None = None,
        entity_card_idx_flat: np.ndarray | None = None,
        action_card_idx_flat: np.ndarray | None = None,
        card_text_table: CardTextEmbTable | None = None,
        priv_global: np.ndarray | None = None,
        priv_valid: np.ndarray | None = None,
    ) -> None:
        self.globals_arr = globals_arr
        self.entities_flat = entities_flat
        self.entity_offsets = entity_offsets
        self.actions_flat = actions_flat
        self.action_offsets = action_offsets
        self.histories_flat = (
            histories_flat
            if histories_flat is not None
            else np.zeros((0, HISTORY_DIM), dtype=np.float32)
        )
        self.history_offsets = (
            history_offsets
            if history_offsets is not None
            else np.zeros((int(z_arr.shape[0]) + 1,), dtype=np.int64)
        )
        self.action_idx = action_idx
        self.z_arr = z_arr
        self.match_ids = match_ids
        self.indices = indices
        n_all = int(z_arr.shape[0])
        self.is_human = (
            np.asarray(is_human, dtype=bool)
            if is_human is not None
            else np.zeros((n_all,), dtype=bool)
        )
        self.aux_opp_handtrap = (
            np.asarray(aux_opp_handtrap, dtype=np.float32)
            if aux_opp_handtrap is not None
            else np.zeros((n_all,), dtype=np.float32)
        )
        self.aux_opp_ht_valid = (
            np.asarray(aux_opp_ht_valid, dtype=np.float32)
            if aux_opp_ht_valid is not None
            else np.zeros((n_all,), dtype=np.float32)
        )
        self.aux_resource_delta = (
            np.asarray(aux_resource_delta, dtype=np.float32)
            if aux_resource_delta is not None
            else np.zeros((n_all,), dtype=np.float32)
        )
        self.aux_res_valid = (
            np.asarray(aux_res_valid, dtype=np.float32)
            if aux_res_valid is not None
            else np.zeros((n_all,), dtype=np.float32)
        )
        self.policy_mask = (
            np.asarray(policy_mask, dtype=np.float32)
            if policy_mask is not None
            else np.ones((n_all,), dtype=np.float32)
        )
        self.val_mask = (
            np.asarray(val_mask, dtype=np.float32)
            if val_mask is not None
            else np.ones((n_all,), dtype=np.float32)
        )
        self.is_correction = (
            np.asarray(is_correction, dtype=np.float32)
            if is_correction is not None
            else np.zeros((n_all,), dtype=np.float32)
        )
        self.sample_weight = (
            np.asarray(sample_weight, dtype=np.float32)
            if sample_weight is not None
            else np.ones((n_all,), dtype=np.float32)
        )
        total_actions = int(action_offsets[-1]) if action_offsets.size > 0 else 0
        total_entities = int(entity_offsets[-1]) if entity_offsets.size > 0 else 0
        self.policy_targets_flat = (
            np.asarray(policy_targets_flat, dtype=np.float32)
            if policy_targets_flat is not None
            else np.zeros((total_actions,), dtype=np.float32)
        )
        self.card_text_table = card_text_table
        self.entity_card_ids_flat = (
            np.asarray(entity_card_ids_flat, dtype=np.int32)
            if entity_card_ids_flat is not None
            else np.zeros((total_entities,), dtype=np.int32)
        )
        self.action_card_ids_flat = (
            np.asarray(action_card_ids_flat, dtype=np.int32)
            if action_card_ids_flat is not None
            else np.zeros((total_actions,), dtype=np.int32)
        )
        # M19.4a: Pre-map all card_ids to int32 table row indices once at Dataset init (no per-sample searchsorted).
        if entity_card_idx_flat is not None and action_card_idx_flat is not None:
            self.entity_card_idx_flat: np.ndarray | None = np.asarray(entity_card_idx_flat, dtype=np.int32)
            self.action_card_idx_flat: np.ndarray | None = np.asarray(action_card_idx_flat, dtype=np.int32)
        elif self.card_text_table is not None:
            self.entity_card_idx_flat = self.card_text_table.map_ids_to_indices(self.entity_card_ids_flat)
            self.action_card_idx_flat = self.card_text_table.map_ids_to_indices(self.action_card_ids_flat)
        else:
            self.entity_card_idx_flat = None
            self.action_card_idx_flat = None
        self.priv_global = (
            np.asarray(priv_global, dtype=np.float16)
            if priv_global is not None
            else np.zeros((n_all, PRIV_GLOBAL_DIM), dtype=np.float16)
        )
        self.priv_valid = (
            np.asarray(priv_valid, dtype=np.uint8)
            if priv_valid is not None
            else np.zeros((n_all,), dtype=np.uint8)
        )

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, pos: int) -> dict:
        idx = int(self.indices[pos])
        e0 = int(self.entity_offsets[idx])
        e1 = int(self.entity_offsets[idx + 1])
        a0 = int(self.action_offsets[idx])
        a1 = int(self.action_offsets[idx + 1])
        h0 = int(self.history_offsets[idx])
        h1 = int(self.history_offsets[idx + 1])
        item = {
            "global": self.globals_arr[idx],
            "entities": self.entities_flat[e0:e1],
            "actions": self.actions_flat[a0:a1],
            "history": self.histories_flat[h0:h1],
            "action_idx": int(self.action_idx[idx]),
            "z": float(self.z_arr[idx]),
            "is_human": bool(self.is_human[idx]),
            "aux_opp_handtrap": float(self.aux_opp_handtrap[idx]),
            "aux_opp_ht_valid": float(self.aux_opp_ht_valid[idx]),
            "aux_resource_delta": float(self.aux_resource_delta[idx]),
            "aux_res_valid": float(self.aux_res_valid[idx]),
            "policy_mask": float(self.policy_mask[idx]),
            "policy_target": self.policy_targets_flat[a0:a1],
            "val_mask": float(self.val_mask[idx]),
            "is_correction": float(self.is_correction[idx]),
            "sample_weight": float(self.sample_weight[idx]),
            "priv_global": np.asarray(self.priv_global[idx], dtype=np.float32),
            "priv_valid": float(self.priv_valid[idx]),
        }
        if self.entity_card_idx_flat is not None and self.action_card_idx_flat is not None:
            item["entity_card_idx"] = self.entity_card_idx_flat[e0:e1]
            item["action_card_idx"] = self.action_card_idx_flat[a0:a1]
        return item


def collate_batch(batch: List[dict]) -> Dict[str, torch.Tensor]:
    bsz = len(batch)
    g_dim = int(batch[0]["global"].shape[0])
    e_dim = int(batch[0]["entities"].shape[1]) if batch[0]["entities"].ndim == 2 and batch[0]["entities"].shape[1] > 0 else ENTITY_DIM_V2
    a_dim = int(batch[0]["actions"].shape[1]) if batch[0]["actions"].ndim == 2 and batch[0]["actions"].shape[1] > 0 else ACTION_DIM_V2
    max_e = max(max(1, int(s["entities"].shape[0])) for s in batch)
    max_a = max(max(1, int(s["actions"].shape[0])) for s in batch)
    max_h = max(max(1, int(s["history"].shape[0])) for s in batch)

    globals_t = np.zeros((bsz, g_dim), dtype=np.float32)
    entities_t = np.zeros((bsz, max_e, e_dim), dtype=np.float32)
    entity_mask = np.zeros((bsz, max_e), dtype=bool)
    actions_t = np.zeros((bsz, max_a, a_dim), dtype=np.float32)
    action_mask = np.zeros((bsz, max_a), dtype=bool)
    history_t = np.zeros((bsz, max_h, HISTORY_DIM), dtype=np.float32)
    history_mask = np.zeros((bsz, max_h), dtype=bool)
    targets_a = np.zeros((bsz,), dtype=np.int64)
    targets_z = np.zeros((bsz,), dtype=np.float32)
    action_counts = np.zeros((bsz,), dtype=np.int64)
    is_human_t = np.zeros((bsz,), dtype=bool)
    aux_ht_t = np.zeros((bsz,), dtype=np.float32)
    aux_ht_v_t = np.zeros((bsz,), dtype=np.float32)
    aux_rd_t = np.zeros((bsz,), dtype=np.float32)
    aux_rd_v_t = np.zeros((bsz,), dtype=np.float32)
    policy_mask_t = np.ones((bsz,), dtype=np.float32)
    policy_targets_t = np.zeros((bsz, max_a), dtype=np.float32)
    val_mask_t = np.ones((bsz,), dtype=np.float32)
    is_correction_t = np.zeros((bsz,), dtype=np.float32)
    sample_weight_t = np.ones((bsz,), dtype=np.float32)
    priv_global_t = np.zeros((bsz, PRIV_GLOBAL_DIM), dtype=np.float32)
    priv_valid_t = np.zeros((bsz,), dtype=np.float32)
    has_card_idx = "entity_card_idx" in batch[0]
    if has_card_idx:
        ent_idx_t = np.zeros((bsz, max_e), dtype=np.int32)
        act_idx_t = np.zeros((bsz, max_a), dtype=np.int32)
    has_text_emb = "entity_text_emb" in batch[0]
    if has_text_emb:
        t_dim = int(batch[0]["entity_text_emb"].shape[1]) if batch[0]["entity_text_emb"].ndim == 2 else CARD_TEXT_EMB_DIM
        ent_text_t = np.zeros((bsz, max_e, t_dim), dtype=np.float32)
        act_text_t = np.zeros((bsz, max_a, t_dim), dtype=np.float32)

    for i, s in enumerate(batch):
        globals_t[i] = s["global"]
        ne = int(s["entities"].shape[0])
        if ne > 0:
            entities_t[i, :ne, : s["entities"].shape[1]] = s["entities"]
            entity_mask[i, :ne] = True
        na = int(s["actions"].shape[0])
        if na > 0:
            actions_t[i, :na, : s["actions"].shape[1]] = s["actions"]
            action_mask[i, :na] = True
        nh = int(s["history"].shape[0])
        if nh > 0:
            if nh > MAX_HISTORY:
                history_t[i, :MAX_HISTORY] = s["history"][-MAX_HISTORY:]
                history_mask[i, :MAX_HISTORY] = True
            else:
                history_t[i, :nh] = s["history"]
                history_mask[i, :nh] = True
        targets_a[i] = int(s["action_idx"])
        targets_z[i] = float(s["z"])
        action_counts[i] = na
        is_human_t[i] = bool(s.get("is_human", False))
        aux_ht_t[i] = float(s.get("aux_opp_handtrap", 0.0))
        aux_ht_v_t[i] = float(s.get("aux_opp_ht_valid", 0.0))
        aux_rd_t[i] = float(s.get("aux_resource_delta", 0.0))
        aux_rd_v_t[i] = float(s.get("aux_res_valid", 0.0))
        policy_mask_t[i] = float(s.get("policy_mask", 1.0))
        val_mask_t[i] = float(s.get("val_mask", 1.0))
        is_correction_t[i] = float(s.get("is_correction", 0.0))
        sample_weight_t[i] = float(s.get("sample_weight", 1.0))
        pg = s.get("priv_global")
        if pg is not None:
            pg_arr = np.asarray(pg, dtype=np.float32)
            if pg_arr.shape == (PRIV_GLOBAL_DIM,):
                priv_global_t[i] = pg_arr
        priv_valid_t[i] = float(s.get("priv_valid", 0.0))
        pt = s.get("policy_target")
        if pt is not None and na > 0:
            pt_arr = np.asarray(pt, dtype=np.float32)
            if pt_arr.shape[0] == na:
                policy_targets_t[i, :na] = pt_arr
        if has_card_idx:
            if ne > 0:
                ent_idx_t[i, :ne] = s["entity_card_idx"]
            if na > 0:
                act_idx_t[i, :na] = s["action_card_idx"]
        if has_text_emb:
            if ne > 0:
                ent_text_t[i, :ne] = s["entity_text_emb"]
            if na > 0:
                act_text_t[i, :na] = s["action_text_emb"]

    out = {
        "global": torch.from_numpy(globals_t),
        "entities": torch.from_numpy(entities_t),
        "entity_mask": torch.from_numpy(entity_mask),
        "actions": torch.from_numpy(actions_t),
        "action_mask": torch.from_numpy(action_mask),
        "history": torch.from_numpy(history_t),
        "history_mask": torch.from_numpy(history_mask),
        "target_action": torch.from_numpy(targets_a),
        "target_z": torch.from_numpy(targets_z),
        "action_counts": torch.from_numpy(action_counts),
        "is_human": torch.from_numpy(is_human_t),
        "aux_opp_handtrap": torch.from_numpy(aux_ht_t),
        "aux_opp_ht_valid": torch.from_numpy(aux_ht_v_t),
        "aux_resource_delta": torch.from_numpy(aux_rd_t),
        "aux_res_valid": torch.from_numpy(aux_rd_v_t),
        "policy_mask": torch.from_numpy(policy_mask_t),
        "policy_targets": torch.from_numpy(policy_targets_t),
        "val_mask": torch.from_numpy(val_mask_t),
        "is_correction": torch.from_numpy(is_correction_t),
        "sample_weight": torch.from_numpy(sample_weight_t),
        "priv_global": torch.from_numpy(priv_global_t),
        "priv_valid": torch.from_numpy(priv_valid_t),
    }
    if has_card_idx:
        out["entity_card_idx"] = torch.from_numpy(ent_idx_t)
        out["action_card_idx"] = torch.from_numpy(act_idx_t)
    if has_text_emb:
        out["entity_text_emb"] = torch.from_numpy(ent_text_t)
        out["action_text_emb"] = torch.from_numpy(act_text_t)
    return out


class _ActionEntityCrossAttention(nn.Module):
    """ONNX-opset-17-friendly pre-norm Action-to-Entity Cross-Attention block."""

    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn1 = nn.Linear(d_model, d_ff)
        self.ffn_drop = nn.Dropout(dropout)
        self.ffn2 = nn.Linear(d_ff, d_model)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        kv_key_padding_mask: torch.Tensor,
        has_any_kv: torch.Tensor,
    ) -> torch.Tensor:
        bsz, na, _ = q_in.shape
        ne = kv_in.shape[1]
        qn = self.norm_q(q_in)
        kvn = self.norm_kv(kv_in)
        q = self.q_proj(qn).reshape(bsz, na, self.nhead, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(kvn).reshape(bsz, ne, self.nhead, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(kvn).reshape(bsz, ne, self.nhead, self.head_dim).permute(0, 2, 1, 3)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        mask_val = -1e4 if scores.dtype == torch.float16 else -1e9
        scores = scores.masked_fill(kv_key_padding_mask.unsqueeze(1).unsqueeze(2), mask_val)
        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, na, self.d_model)
        out = self.out_proj(out)
        # Gate cross-attn residual strictly to 0 on zero-entity states
        out = torch.where(has_any_kv.unsqueeze(1), out, torch.zeros_like(out))
        x = q_in + out
        h2 = self.norm2(x)
        x = x + self.ffn2(self.ffn_drop(F.gelu(self.ffn1(h2))))
        return x


class YgoEntityPolicyValueNet(nn.Module):
    """Entity-Attention Policy-Value network (baseline, teacher_4m & M13 entity_crossattn_v1)."""

    def __init__(
        self,
        global_dim: int = GLOBAL_DIM,
        entity_dim: int = ENTITY_DIM,
        action_dim: int = ACTION_DIM,
        d_model: int = 192,
        nhead: int = 6,
        d_ff: int = 512,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_history: bool = False,
        history_dim: int = HISTORY_DIM,
        history_num_layers: int = 2,
        history_d_ff: int = 512,
        use_cross_attn: bool = False,
        use_aux_heads: bool = False,
        use_card_text_emb: bool = False,
        card_text_emb_dim: int = CARD_TEXT_EMB_DIM,
        use_priv_critic: bool = False,
        priv_global_dim: int = PRIV_GLOBAL_DIM,
    ) -> None:
        super().__init__()
        self.global_dim = global_dim
        self.entity_dim = entity_dim
        self.action_dim = action_dim
        self.d_model = d_model
        self.use_history = use_history
        self.history_dim = history_dim
        self.use_cross_attn = use_cross_attn
        self.use_aux_heads = use_aux_heads
        self.use_card_text_emb = use_card_text_emb
        self.card_text_emb_dim = card_text_emb_dim
        self.use_priv_critic = use_priv_critic
        self.priv_global_dim = priv_global_dim
        self.scale = 1.0 / math.sqrt(float(d_model))

        if self.use_card_text_emb:
            self.entity_text_proj = nn.Sequential(
                nn.Linear(card_text_emb_dim, card_text_emb_dim),
                nn.LayerNorm(card_text_emb_dim),
                nn.GELU(),
            )
            self.action_text_proj = nn.Sequential(
                nn.Linear(card_text_emb_dim, card_text_emb_dim),
                nn.LayerNorm(card_text_emb_dim),
                nn.GELU(),
            )
            ent_in_dim = entity_dim + card_text_emb_dim
            act_in_dim = action_dim + card_text_emb_dim
        else:
            ent_in_dim = entity_dim
            act_in_dim = action_dim

        self.entity_in = nn.Sequential(
            nn.Linear(ent_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.entity_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.pool_attn = nn.Linear(d_model, 1)

        if self.use_history:
            self.history_in = nn.Sequential(
                nn.Linear(history_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            hist_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=history_d_ff,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.history_encoder = nn.TransformerEncoder(
                hist_layer,
                num_layers=history_num_layers,
                enable_nested_tensor=False,
            )
            self.history_pool_attn = nn.Linear(d_model, 1)
            fusion_in = global_dim + d_model + d_model
        else:
            fusion_in = global_dim + d_model

        self.state_fusion = nn.Sequential(
            nn.Linear(fusion_in, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )

        self.action_proj = nn.Sequential(
            nn.Linear(act_in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        if self.use_cross_attn:
            self.action_cross_attn = _ActionEntityCrossAttention(
                d_model=d_model,
                nhead=nhead,
                d_ff=d_model * 2,
                dropout=dropout,
            )
            self.action_head = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Linear(d_model, 1),
            )

        self.value_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

        if self.use_aux_heads:
            # Training-only auxiliary heads; NEVER exported to ONNX
            self.aux_opp_handtrap_head = nn.Sequential(
                nn.Linear(d_model, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            self.aux_resource_delta_head = nn.Sequential(
                nn.Linear(d_model, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )

        if self.use_priv_critic:
            # M19.2: Training-only asymmetric privileged critic; NEVER exported to ONNX or SHM.
            self.priv_encoder = nn.Sequential(
                nn.Linear(priv_global_dim, 64),
                nn.LayerNorm(64),
                nn.GELU(),
            )
            self.priv_value_head = nn.Sequential(
                nn.Linear(d_model + 64, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, 1),
                nn.Tanh(),
            )

    def _masked_pool(
        self,
        h: torch.Tensor,
        valid_mask: torch.Tensor,
        pool_layer: nn.Linear,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        has_any = valid_mask.any(dim=1, keepdim=True)
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            h_f32 = h.float()
            attn_scores = pool_layer(h_f32).squeeze(-1)
            mask_val = -1e4 if attn_scores.dtype == torch.float16 else -1e9
            attn_scores = attn_scores.masked_fill(~valid_mask, mask_val)
            attn_weights = torch.softmax(attn_scores, dim=-1) * valid_mask.float()
            weight_sum = attn_weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            attn_weights = attn_weights / weight_sum
            pooled = torch.sum(h_f32 * attn_weights.unsqueeze(-1), dim=1)
            pooled = torch.where(has_any, pooled, torch.zeros_like(pooled))
        return pooled.to(dtype=out_dtype)

    def forward(
        self,
        global_feats: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        history: torch.Tensor | None = None,
        history_mask: torch.Tensor | None = None,
        return_aux: bool = False,
        entity_text_emb: torch.Tensor | None = None,
        action_text_emb: torch.Tensor | None = None,
        priv_global: torch.Tensor | None = None,
        return_priv: bool = False,
    ):
        g_in = global_feats[:, : self.global_dim]
        ent_f = entities[:, :, : self.entity_dim].to(dtype=g_in.dtype)
        act_f = actions[:, :, : self.action_dim].to(dtype=g_in.dtype)
        if self.use_card_text_emb:
            if entity_text_emb is None:
                et = torch.zeros(
                    (ent_f.shape[0], ent_f.shape[1], self.card_text_emb_dim),
                    device=ent_f.device,
                    dtype=g_in.dtype,
                )
            else:
                et = entity_text_emb[:, :, : self.card_text_emb_dim].to(device=ent_f.device, dtype=g_in.dtype)
            ent_f = torch.cat([ent_f, self.entity_text_proj(et)], dim=-1)
            if action_text_emb is None:
                at = torch.zeros(
                    (act_f.shape[0], act_f.shape[1], self.card_text_emb_dim),
                    device=act_f.device,
                    dtype=g_in.dtype,
                )
            else:
                at = action_text_emb[:, :, : self.card_text_emb_dim].to(device=act_f.device, dtype=g_in.dtype)
            act_f = torch.cat([act_f, self.action_text_proj(at)], dim=-1)
        e_valid = entity_mask.to(dtype=torch.bool)
        has_any_ent = e_valid.any(dim=1, keepdim=True)

        safe_key_pad = (~e_valid).clone()
        safe_key_pad[:, 0] = safe_key_pad[:, 0] & has_any_ent.squeeze(1)

        h = self.entity_in(ent_f)
        h = self.entity_encoder(h, src_key_padding_mask=safe_key_pad)
        pooled = self._masked_pool(h, e_valid, self.pool_attn, g_in.dtype)

        if self.use_history:
            if history is None or history_mask is None:
                hist_pooled = torch.zeros(
                    (g_in.shape[0], self.d_model), device=g_in.device, dtype=g_in.dtype
                )
            else:
                hist_f = history.to(dtype=g_in.dtype)
                h_valid = history_mask.to(dtype=torch.bool)
                has_any_hist = h_valid.any(dim=1, keepdim=True)
                safe_h_pad = (~h_valid).clone()
                safe_h_pad[:, 0] = safe_h_pad[:, 0] & has_any_hist.squeeze(1)
                hh = self.history_in(hist_f)
                hh = self.history_encoder(hh, src_key_padding_mask=safe_h_pad)
                hist_pooled = self._masked_pool(hh, h_valid, self.history_pool_attn, g_in.dtype)
            fused_in = torch.cat([g_in, pooled, hist_pooled], dim=-1)
        else:
            fused_in = torch.cat([g_in, pooled], dim=-1)

        state_vec = self.state_fusion(fused_in)
        act_emb = self.action_proj(act_f)

        if self.use_cross_attn:
            act_ca = self.action_cross_attn(act_emb, h, safe_key_pad, has_any_ent)
            with torch.amp.autocast(device_type=state_vec.device.type, enabled=False):
                state_exp = state_vec.float().unsqueeze(1).expand(-1, act_ca.shape[1], -1)
                logits = self.action_head(torch.cat([act_ca.float(), state_exp], dim=-1)).squeeze(-1)
                a_valid = action_mask.to(dtype=torch.bool)
                l_mask_val = -1e4 if logits.dtype == torch.float16 else -1e9
                logits = logits.masked_fill(~a_valid, l_mask_val)
                value = self.value_head(state_vec.float()).squeeze(-1)
        else:
            with torch.amp.autocast(device_type=state_vec.device.type, enabled=False):
                logits = torch.einsum("bd,bad->ba", state_vec.float(), act_emb.float()) * self.scale
                a_valid = action_mask.to(dtype=torch.bool)
                l_mask_val = -1e4 if logits.dtype == torch.float16 else -1e9
                logits = logits.masked_fill(~a_valid, l_mask_val)
                value = self.value_head(state_vec.float()).squeeze(-1)

        want_aux = bool(return_aux and self.use_aux_heads)
        want_priv = bool(return_priv and self.use_priv_critic)
        if not want_aux and not want_priv:
            return logits, value
        with torch.amp.autocast(device_type=state_vec.device.type, enabled=False):
            sf = state_vec.float()
            out: list[torch.Tensor | None] = [logits, value]
            if want_aux:
                out.append(self.aux_opp_handtrap_head(sf).squeeze(-1))
                out.append(self.aux_resource_delta_head(sf).squeeze(-1))
            if want_priv:
                if priv_global is None:
                    pg_in = torch.zeros((sf.shape[0], self.priv_global_dim), device=sf.device, dtype=torch.float32)
                else:
                    pg_in = priv_global[:, : self.priv_global_dim].to(device=sf.device, dtype=torch.float32)
                pf = self.priv_encoder(pg_in)
                v_priv = self.priv_value_head(torch.cat([sf, pf], dim=-1)).squeeze(-1)
                out.append(v_priv)
        return tuple(out)


def load_dataset(path: Path) -> Tuple[List[dict], dict]:
    samples: List[dict] = []
    match_ids = set()
    skipped_nonfinite = 0
    total_entities = 0
    total_actions = 0
    z_values: List[float] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            g = _normalize_global_vec(row["global"])
            e = np.asarray(row["entities"], dtype=np.float32)
            if e.ndim == 1 and e.size == 0:
                e = np.zeros((0, ENTITY_DIM), dtype=np.float32)
            a = np.asarray(row["actions"], dtype=np.float32)
            if a.ndim == 1 and a.size == 0:
                continue
            h = _normalize_history_arr(row.get("history"))
            z = float(row["z"])
            aidx = int(row["action_idx"])

            if (
                g.shape != (GLOBAL_DIM_V3,)
                or e.ndim != 2
                or (e.shape[0] > 0 and e.shape[1] != ENTITY_DIM)
                or a.ndim != 2
                or a.shape[1] != ACTION_DIM
                or aidx < 0
                or aidx >= a.shape[0]
            ):
                raise ValueError(f"Invalid tensor shape at line {line_no}")

            if (
                not np.all(np.isfinite(g))
                or not np.all(np.isfinite(e))
                or not np.all(np.isfinite(a))
                or not np.all(np.isfinite(h))
                or not math.isfinite(z)
            ):
                skipped_nonfinite += 1
                continue

            mid = int(row["match_id"])
            match_ids.add(mid)
            total_entities += int(e.shape[0])
            total_actions += int(a.shape[0])
            z_values.append(z)
            samples.append(
                {
                    "match_id": mid,
                    "global": g,
                    "entities": e,
                    "actions": a,
                    "history": h,
                    "action_idx": aidx,
                    "z": z,
                }
            )

    if not samples:
        raise RuntimeError(f"No valid samples loaded from {path}")

    z_arr = np.asarray(z_values, dtype=np.float32)
    stats = {
        "total_samples": len(samples),
        "total_matches": len(match_ids),
        "skipped_nonfinite": skipped_nonfinite,
        "avg_entities": round(total_entities / len(samples), 3),
        "avg_actions": round(total_actions / len(samples), 3),
        "z_min": round(float(z_arr.min()), 6),
        "z_max": round(float(z_arr.max()), 6),
        "z_mean": round(float(z_arr.mean()), 6),
        "z_positive_ratio": round(float((z_arr > 0).mean()), 4),
    }
REQUIRED_CSR_KEYS = (
    "globals",
    "entities",
    "entity_offsets",
    "actions",
    "action_offsets",
    "action_idx",
    "z",
    "match_id",
)


def _validate_and_summarize_csr(csr: dict, source_label: str, skipped_nonfinite: int = 0, extra: dict | None = None) -> dict:
    for key in REQUIRED_CSR_KEYS:
        if key not in csr:
            raise ValueError(f"CSR missing required key '{key}' in {source_label}")

    g = np.asarray(csr["globals"], dtype=np.float32)
    e = np.asarray(csr["entities"], dtype=np.float32)
    eo = np.asarray(csr["entity_offsets"], dtype=np.int64)
    a = np.asarray(csr["actions"], dtype=np.float32)
    ao = np.asarray(csr["action_offsets"], dtype=np.int64)
    aidx = np.asarray(csr["action_idx"], dtype=np.int64)
    z_arr = np.asarray(csr["z"], dtype=np.float32)
    mids = np.asarray(csr["match_id"], dtype=np.uint64)

    n = int(z_arr.shape[0])
    if n <= 0:
        raise ValueError(f"CSR contains 0 samples in {source_label}")
    if g.ndim != 2 or g.shape[0] != n or g.shape[1] not in (GLOBAL_DIM, GLOBAL_DIM_V2, GLOBAL_DIM_V3, GLOBAL_DIM_V4):
        raise ValueError(f"Invalid globals shape {g.shape} (expected ({n}, 32|48|64|80)) in {source_label}")
    if e.ndim != 2 or e.shape[1] not in (ENTITY_DIM, ENTITY_DIM_V2):
        raise ValueError(f"Invalid entities shape {e.shape} (expected (*, {ENTITY_DIM}|{ENTITY_DIM_V2})) in {source_label}")
    if a.ndim != 2 or a.shape[1] not in (ACTION_DIM, ACTION_DIM_V2):
        raise ValueError(f"Invalid actions shape {a.shape} (expected (*, {ACTION_DIM}|{ACTION_DIM_V2})) in {source_label}")
    if eo.shape != (n + 1,) or ao.shape != (n + 1,):
        raise ValueError(f"Invalid offset shapes eo={eo.shape}, ao={ao.shape} (expected ({n + 1},)) in {source_label}")
    if aidx.shape != (n,) or mids.shape != (n,):
        raise ValueError(f"Invalid index shapes action_idx={aidx.shape}, match_id={mids.shape} in {source_label}")
    if int(eo[0]) != 0 or int(eo[-1]) != int(e.shape[0]):
        raise ValueError(f"Entity offset boundary mismatch in {source_label}: [{eo[0]}..{eo[-1]}] vs {e.shape[0]}")
    if int(ao[0]) != 0 or int(ao[-1]) != int(a.shape[0]):
        raise ValueError(f"Action offset boundary mismatch in {source_label}: [{ao[0]}..{ao[-1]}] vs {a.shape[0]}")

    avg_history = 0.0
    if "histories" in csr and "history_offsets" in csr:
        hf = np.asarray(csr["histories"], dtype=np.float32)
        ho = np.asarray(csr["history_offsets"], dtype=np.int64)
        if hf.ndim != 2 or hf.shape[1] != HISTORY_DIM:
            raise ValueError(f"Invalid histories shape {hf.shape} in {source_label}")
        if ho.shape != (n + 1,) or int(ho[0]) != 0 or int(ho[-1]) != int(hf.shape[0]):
            raise ValueError(f"History offset boundary mismatch in {source_label}")
        if not np.all(np.isfinite(hf)):
            raise ValueError(f"Non-finite value detected in histories of {source_label}")
        avg_history = float(np.diff(ho).mean())

    ent_counts = np.diff(eo)
    act_counts = np.diff(ao)
    if np.any(ent_counts < 0) or np.any(act_counts <= 0):
        raise ValueError(f"Invalid non-monotonic offsets or zero-action sample in {source_label}")
    if np.any(aidx < 0) or np.any(aidx >= act_counts):
        raise ValueError(f"Out-of-range action_idx detected in {source_label}")

    if not (np.all(np.isfinite(g)) and np.all(np.isfinite(e)) and np.all(np.isfinite(a)) and np.all(np.isfinite(z_arr))):
        raise ValueError(f"Non-finite (NaN/Inf) value detected in CSR {source_label}")

    if "policy_mask" in csr:
        pm = np.asarray(csr["policy_mask"], dtype=np.float32)
        if pm.shape != (n,) or not np.all(np.isfinite(pm)):
            raise ValueError(f"Invalid policy_mask shape/values {pm.shape} in {source_label}")
    if "policy_targets" in csr:
        pt = np.asarray(csr["policy_targets"], dtype=np.float32)
        if pt.shape != (int(a.shape[0]),) or not np.all(np.isfinite(pt)):
            raise ValueError(f"Invalid policy_targets shape/values {pt.shape} (expected ({a.shape[0]},)) in {source_label}")
    priv_valid_count = 0
    if "priv_global" in csr:
        pg = np.asarray(csr["priv_global"], dtype=np.float32)
        if pg.ndim != 2 or pg.shape != (n, PRIV_GLOBAL_DIM) or not np.all(np.isfinite(pg)):
            raise ValueError(f"Invalid priv_global shape/values {pg.shape} (expected ({n}, {PRIV_GLOBAL_DIM})) in {source_label}")
    if "priv_valid" in csr:
        pv = np.asarray(csr["priv_valid"], dtype=np.uint8)
        if pv.shape != (n,):
            raise ValueError(f"Invalid priv_valid shape {pv.shape} (expected ({n},)) in {source_label}")
        priv_valid_count = int((pv > 0).sum())

    stats = {
        "total_samples": n,
        "total_matches": int(np.unique(mids).shape[0]),
        "global_dim": int(g.shape[1]),
        "entity_dim": int(e.shape[1]),
        "action_dim": int(a.shape[1]),
        "skipped_nonfinite": int(skipped_nonfinite),
        "avg_entities": round(float(ent_counts.mean()), 3),
        "avg_actions": round(float(act_counts.mean()), 3),
        "avg_history": round(avg_history, 3),
        "priv_valid_count": priv_valid_count,
        "priv_valid_ratio": round(float(priv_valid_count) / max(1, n), 4),
        "z_min": round(float(z_arr.min()), 6),
        "z_max": round(float(z_arr.max()), 6),
        "z_mean": round(float(z_arr.mean()), 6),
        "z_positive_ratio": round(float((z_arr > 0).mean()), 4),
    }
    if extra:
        stats.update(extra)
    return stats


def _load_csr_file(path: Path) -> Tuple[dict, dict]:
    if not path.exists():
        raise FileNotFoundError(f"CSR shard not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        csr = {k: data[k] for k in data.files}
    # Seamlessly upgrade legacy 32/48/64-dim globals, 48-dim entities & 32-dim actions to M13 v4 layout
    n = int(np.asarray(csr["z"]).shape[0])
    g = np.asarray(csr["globals"], dtype=np.float32)
    if g.ndim == 2 and g.shape[1] in (GLOBAL_DIM, GLOBAL_DIM_V2, GLOBAL_DIM_V3):
        g_pad = np.zeros((g.shape[0], GLOBAL_DIM_V4), dtype=np.float32)
        g_pad[:, : g.shape[1]] = g
        csr["globals"] = g_pad
    e = np.asarray(csr["entities"], dtype=np.float32)
    if e.ndim == 2 and e.shape[1] == ENTITY_DIM:
        e_pad = np.zeros((e.shape[0], ENTITY_DIM_V2), dtype=np.float32)
        e_pad[:, :ENTITY_DIM] = e
        csr["entities"] = e_pad
    a = np.asarray(csr["actions"], dtype=np.float32)
    if a.ndim == 2 and a.shape[1] == ACTION_DIM:
        a_pad = np.zeros((a.shape[0], ACTION_DIM_V2), dtype=np.float32)
        a_pad[:, :ACTION_DIM] = a
        csr["actions"] = a_pad
    if "histories" not in csr or "history_offsets" not in csr:
        csr["histories"] = np.zeros((0, HISTORY_DIM), dtype=np.float32)
        csr["history_offsets"] = np.zeros((n + 1,), dtype=np.int64)
    for ak in ("aux_opp_handtrap", "aux_opp_ht_valid", "aux_resource_delta", "aux_res_valid"):
        if ak not in csr:
            csr[ak] = np.zeros((n,), dtype=np.float32)
    # M16: optional soft policy target & PCR policy loss mask (legacy shards default to mask=1, target=0)
    total_actions = int(np.asarray(csr["action_offsets"])[-1])
    if "policy_mask" not in csr:
        csr["policy_mask"] = np.ones((n,), dtype=np.float32)
    if "policy_targets" not in csr:
        csr["policy_targets"] = np.zeros((total_actions,), dtype=np.float32)
    # M17: optional Policy-Only correction flags (legacy shards default to val_mask=1, is_correction=0)
    if "val_mask" not in csr:
        csr["val_mask"] = np.ones((n,), dtype=np.float32)
    if "is_correction" not in csr:
        csr["is_correction"] = np.zeros((n,), dtype=np.float32)
    # M19.1: optional FoW-safe entity/action card_ids (legacy shards default to 0)
    total_entities = int(np.asarray(csr["entity_offsets"])[-1])
    if "entity_card_ids" not in csr:
        csr["entity_card_ids"] = np.zeros((total_entities,), dtype=np.int32)
    if "action_card_ids" not in csr:
        csr["action_card_ids"] = np.zeros((total_actions,), dtype=np.int32)
    # M19.2: optional training-only privileged global critic features (legacy shards default to zeros + valid=0)
    if "priv_global" not in csr:
        csr["priv_global"] = np.zeros((n, PRIV_GLOBAL_DIM), dtype=np.float16)
    else:
        csr["priv_global"] = np.asarray(csr["priv_global"], dtype=np.float16)
    if "priv_valid" not in csr:
        csr["priv_valid"] = np.zeros((n,), dtype=np.uint8)
    else:
        csr["priv_valid"] = (np.asarray(csr["priv_valid"], dtype=np.uint8) > 0).astype(np.uint8)
    stats = _validate_and_summarize_csr(
        csr,
        str(path),
        extra={"cache_size_mb": round(path.stat().st_size / (1024 * 1024), 2)},
    )
    return csr, stats


def _concat_csr_shards(shard_paths: List[Path], max_samples: int = 0) -> Tuple[dict, dict]:
    if not shard_paths:
        raise ValueError("No CSR shards provided")

    g_parts: List[np.ndarray] = []
    e_parts: List[np.ndarray] = []
    a_parts: List[np.ndarray] = []
    h_parts: List[np.ndarray] = []
    eo_parts: List[np.ndarray] = []
    ao_parts: List[np.ndarray] = []
    ho_parts: List[np.ndarray] = []
    aidx_parts: List[np.ndarray] = []
    z_parts: List[np.ndarray] = []
    mid_parts: List[np.ndarray] = []
    aux_ht_parts: List[np.ndarray] = []
    aux_ht_v_parts: List[np.ndarray] = []
    aux_rd_parts: List[np.ndarray] = []
    aux_rd_v_parts: List[np.ndarray] = []
    pol_mask_parts: List[np.ndarray] = []
    pol_tgt_parts: List[np.ndarray] = []
    val_mask_parts: List[np.ndarray] = []
    is_corr_parts: List[np.ndarray] = []
    ent_cid_parts: List[np.ndarray] = []
    act_cid_parts: List[np.ndarray] = []
    priv_g_parts: List[np.ndarray] = []
    priv_v_parts: List[np.ndarray] = []

    e_base = 0
    a_base = 0
    h_base = 0
    next_mid_base = np.uint64(1)
    shard_stats: List[dict] = []

    for sp in shard_paths:
        csr, st = _load_csr_file(sp)
        g_parts.append(np.asarray(csr["globals"], dtype=np.float32))
        e_arr = np.asarray(csr["entities"], dtype=np.float32)
        a_arr = np.asarray(csr["actions"], dtype=np.float32)
        h_arr = np.asarray(csr["histories"], dtype=np.float32)
        eo_arr = np.asarray(csr["entity_offsets"], dtype=np.int64)
        ao_arr = np.asarray(csr["action_offsets"], dtype=np.int64)
        ho_arr = np.asarray(csr["history_offsets"], dtype=np.int64)

        e_parts.append(e_arr)
        a_parts.append(a_arr)
        h_parts.append(h_arr)
        if not eo_parts:
            eo_parts.append(eo_arr + e_base)
            ao_parts.append(ao_arr + a_base)
            ho_parts.append(ho_arr + h_base)
        else:
            eo_parts.append(eo_arr[1:] + e_base)
            ao_parts.append(ao_arr[1:] + a_base)
            ho_parts.append(ho_arr[1:] + h_base)

        e_base += int(e_arr.shape[0])
        a_base += int(a_arr.shape[0])
        h_base += int(h_arr.shape[0])

        aidx_parts.append(np.asarray(csr["action_idx"], dtype=np.int64))
        z_parts.append(np.asarray(csr["z"], dtype=np.float32))
        aux_ht_parts.append(np.asarray(csr["aux_opp_handtrap"], dtype=np.float32))
        aux_ht_v_parts.append(np.asarray(csr["aux_opp_ht_valid"], dtype=np.float32))
        aux_rd_parts.append(np.asarray(csr["aux_resource_delta"], dtype=np.float32))
        aux_rd_v_parts.append(np.asarray(csr["aux_res_valid"], dtype=np.float32))
        pol_mask_parts.append(np.asarray(csr["policy_mask"], dtype=np.float32))
        pol_tgt_parts.append(np.asarray(csr["policy_targets"], dtype=np.float32))
        val_mask_parts.append(np.asarray(csr.get("val_mask", np.ones((int(csr["z"].shape[0]),), dtype=np.float32)), dtype=np.float32))
        is_corr_parts.append(np.asarray(csr.get("is_correction", np.zeros((int(csr["z"].shape[0]),), dtype=np.float32)), dtype=np.float32))
        ent_cid_parts.append(np.asarray(csr.get("entity_card_ids", np.zeros((int(e_arr.shape[0]),), dtype=np.int32)), dtype=np.int32))
        act_cid_parts.append(np.asarray(csr.get("action_card_ids", np.zeros((int(a_arr.shape[0]),), dtype=np.int32)), dtype=np.int32))
        shard_n = int(csr["z"].shape[0])
        priv_g_parts.append(np.asarray(csr.get("priv_global", np.zeros((shard_n, PRIV_GLOBAL_DIM), dtype=np.float16)), dtype=np.float16))
        priv_v_parts.append(np.asarray(csr.get("priv_valid", np.zeros((shard_n,), dtype=np.uint8)), dtype=np.uint8))

        # Remap match_id per shard to guarantee zero cross-shard collisions
        raw_mids = np.asarray(csr["match_id"], dtype=np.uint64)
        uniq_mids, inv = np.unique(raw_mids, return_inverse=True)
        remapped_mids = inv.astype(np.uint64) + next_mid_base
        next_mid_base = np.uint64(int(next_mid_base) + int(uniq_mids.shape[0]))
        mid_parts.append(remapped_mids)

        shard_stats.append(
            {
                "path": str(sp),
                "samples": st["total_samples"],
                "matches": st["total_matches"],
                "size_mb": st["cache_size_mb"],
            }
        )

    merged = {
        "globals": np.concatenate(g_parts, axis=0),
        "entities": np.concatenate(e_parts, axis=0) if e_base > 0 else np.zeros((0, ENTITY_DIM_V2), dtype=np.float32),
        "entity_offsets": np.concatenate(eo_parts, axis=0),
        "actions": np.concatenate(a_parts, axis=0),
        "action_offsets": np.concatenate(ao_parts, axis=0),
        "histories": np.concatenate(h_parts, axis=0) if h_base > 0 else np.zeros((0, HISTORY_DIM), dtype=np.float32),
        "history_offsets": np.concatenate(ho_parts, axis=0),
        "action_idx": np.concatenate(aidx_parts, axis=0),
        "z": np.concatenate(z_parts, axis=0),
        "match_id": np.concatenate(mid_parts, axis=0),
        "aux_opp_handtrap": np.concatenate(aux_ht_parts, axis=0),
        "aux_opp_ht_valid": np.concatenate(aux_ht_v_parts, axis=0),
        "aux_resource_delta": np.concatenate(aux_rd_parts, axis=0),
        "aux_res_valid": np.concatenate(aux_rd_v_parts, axis=0),
        "policy_mask": np.concatenate(pol_mask_parts, axis=0),
        "policy_targets": np.concatenate(pol_tgt_parts, axis=0) if a_base > 0 else np.zeros((0,), dtype=np.float32),
        "val_mask": np.concatenate(val_mask_parts, axis=0),
        "is_correction": np.concatenate(is_corr_parts, axis=0),
        "entity_card_ids": np.concatenate(ent_cid_parts, axis=0) if e_base > 0 else np.zeros((0,), dtype=np.int32),
        "action_card_ids": np.concatenate(act_cid_parts, axis=0) if a_base > 0 else np.zeros((0,), dtype=np.int32),
        "priv_global": np.concatenate(priv_g_parts, axis=0),
        "priv_valid": np.concatenate(priv_v_parts, axis=0),
    }

    raw_total = int(merged["z"].shape[0])
    truncated = False
    if max_samples > 0 and raw_total > max_samples:
        start = raw_total - max_samples
        e_start = int(merged["entity_offsets"][start])
        a_start = int(merged["action_offsets"][start])
        h_start = int(merged["history_offsets"][start])
        merged = {
            "globals": merged["globals"][start:],
            "entities": merged["entities"][e_start:],
            "entity_offsets": merged["entity_offsets"][start:] - e_start,
            "actions": merged["actions"][a_start:],
            "action_offsets": merged["action_offsets"][start:] - a_start,
            "histories": merged["histories"][h_start:],
            "history_offsets": merged["history_offsets"][start:] - h_start,
            "action_idx": merged["action_idx"][start:],
            "z": merged["z"][start:],
            "match_id": merged["match_id"][start:],
            "aux_opp_handtrap": merged["aux_opp_handtrap"][start:],
            "aux_opp_ht_valid": merged["aux_opp_ht_valid"][start:],
            "aux_resource_delta": merged["aux_resource_delta"][start:],
            "aux_res_valid": merged["aux_res_valid"][start:],
            "policy_mask": merged["policy_mask"][start:],
            "policy_targets": merged["policy_targets"][a_start:],
            "val_mask": merged["val_mask"][start:],
            "is_correction": merged["is_correction"][start:],
            "entity_card_ids": merged["entity_card_ids"][e_start:],
            "action_card_ids": merged["action_card_ids"][a_start:],
            "priv_global": merged["priv_global"][start:],
            "priv_valid": merged["priv_valid"][start:],
        }
        truncated = True

    stats = _validate_and_summarize_csr(
        merged,
        f"{len(shard_paths)} csr shards",
        extra={
            "num_shards": len(shard_paths),
            "raw_total_samples": raw_total,
            "truncated_to_max_samples": truncated,
            "shards": shard_stats,
        },
    )
    return merged, stats


def _load_or_build_csr_cache(path: Path, cache_path: Path) -> Tuple[dict, dict]:
    if cache_path.exists() and cache_path.stat().st_mtime >= path.stat().st_mtime:
        csr, stats = _load_csr_file(cache_path)
        stats["cache_hit"] = True
        return csr, stats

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
    aux_ht_list: List[float] = []
    aux_ht_v_list: List[float] = []
    aux_rd_list: List[float] = []
    aux_rd_v_list: List[float] = []
    pol_mask_list: List[float] = []
    pol_tgt_list: List[np.ndarray] = []
    ent_cid_list: List[np.ndarray] = []
    act_cid_list: List[np.ndarray] = []
    priv_g_list: List[np.ndarray] = []
    priv_v_list: List[int] = []
    skipped_nonfinite = 0

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            g = _normalize_global_vec(row["global"])
            e = _normalize_entities_arr(row.get("entities", []))
            a = _normalize_actions_arr(row["actions"])
            if a.shape[0] == 0:
                continue
            h = _normalize_history_arr(row.get("history"))
            z = float(row["z"])
            aidx = int(row["action_idx"])

            if (
                g.shape != (GLOBAL_DIM_V4,)
                or e.ndim != 2
                or (e.shape[0] > 0 and e.shape[1] != ENTITY_DIM_V2)
                or a.ndim != 2
                or a.shape[1] != ACTION_DIM_V2
                or aidx < 0
                or aidx >= a.shape[0]
            ):
                raise ValueError(f"Invalid tensor shape at line {line_no}")

            if (
                not np.all(np.isfinite(g))
                or not np.all(np.isfinite(e))
                or not np.all(np.isfinite(a))
                or not np.all(np.isfinite(h))
                or not math.isfinite(z)
            ):
                skipped_nonfinite += 1
                continue

            pm_val = float(row.get("policy_mask", 1.0))
            raw_pt = row.get("policy_target")
            if raw_pt is not None and isinstance(raw_pt, (list, tuple)) and len(raw_pt) > 0:
                if len(raw_pt) != a.shape[0]:
                    skipped_nonfinite += 1
                    continue
                pt_arr = np.asarray(raw_pt, dtype=np.float32)
                if not np.all(np.isfinite(pt_arr)):
                    skipped_nonfinite += 1
                    continue
            else:
                pt_arr = np.zeros((a.shape[0],), dtype=np.float32)
            if not math.isfinite(pm_val):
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
            mid_list.append(int(row["match_id"]))
            has_ht = "aux_opp_handtrap" in row
            has_rd = "aux_resource_delta" in row
            aux_ht_list.append(float(row.get("aux_opp_handtrap", 0.0)) if has_ht else 0.0)
            aux_ht_v_list.append(float(row.get("aux_opp_ht_valid", 1.0)) if has_ht else 0.0)
            aux_rd_list.append(float(row.get("aux_resource_delta", 0.0)) if has_rd else 0.0)
            aux_rd_v_list.append(float(row.get("aux_res_valid", 1.0)) if has_rd else 0.0)
            pol_mask_list.append(pm_val)
            pol_tgt_list.append(pt_arr)
            raw_ecids = row.get("entity_card_ids")
            if raw_ecids is not None and len(raw_ecids) == e.shape[0]:
                ent_cid_list.append(np.asarray(raw_ecids, dtype=np.int64).astype(np.int32))
            else:
                ent_cid_list.append(np.zeros((e.shape[0],), dtype=np.int32))
            raw_acids = row.get("action_card_ids")
            if raw_acids is not None and len(raw_acids) == a.shape[0]:
                act_cid_list.append(np.asarray(raw_acids, dtype=np.int64).astype(np.int32))
            else:
                act_cid_list.append(np.zeros((a.shape[0],), dtype=np.int32))
            raw_pg = row.get("priv_global")
            if raw_pg is not None and isinstance(raw_pg, (list, tuple)) and len(raw_pg) == PRIV_GLOBAL_DIM:
                pg_arr = np.asarray(raw_pg, dtype=np.float32)
                if np.all(np.isfinite(pg_arr)):
                    priv_g_list.append(pg_arr.astype(np.float16))
                    priv_v_list.append(1)
                else:
                    priv_g_list.append(np.zeros((PRIV_GLOBAL_DIM,), dtype=np.float16))
                    priv_v_list.append(0)
            else:
                priv_g_list.append(np.zeros((PRIV_GLOBAL_DIM,), dtype=np.float16))
                priv_v_list.append(0)

    if not g_list:
        raise RuntimeError(f"No valid samples loaded from {path}")

    csr = {
        "globals": np.stack(g_list, axis=0).astype(np.float32),
        "entities": np.concatenate(e_list, axis=0).astype(np.float32)
        if e_offsets[-1] > 0
        else np.zeros((0, ENTITY_DIM_V2), dtype=np.float32),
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
        "aux_opp_handtrap": np.asarray(aux_ht_list, dtype=np.float32),
        "aux_opp_ht_valid": np.asarray(aux_ht_v_list, dtype=np.float32),
        "aux_resource_delta": np.asarray(aux_rd_list, dtype=np.float32),
        "aux_res_valid": np.asarray(aux_rd_v_list, dtype=np.float32),
        "policy_mask": np.asarray(pol_mask_list, dtype=np.float32),
        "policy_targets": np.concatenate(pol_tgt_list, axis=0).astype(np.float32)
        if a_offsets[-1] > 0
        else np.zeros((0,), dtype=np.float32),
        "entity_card_ids": np.concatenate(ent_cid_list, axis=0).astype(np.int32)
        if e_offsets[-1] > 0
        else np.zeros((0,), dtype=np.int32),
        "action_card_ids": np.concatenate(act_cid_list, axis=0).astype(np.int32)
        if a_offsets[-1] > 0
        else np.zeros((0,), dtype=np.int32),
        "priv_global": np.stack(priv_g_list, axis=0).astype(np.float16),
        "priv_valid": np.asarray(priv_v_list, dtype=np.uint8),
    }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_cache = cache_path.with_suffix(".tmp.npz")
    np.savez(tmp_cache, **csr)
    os.replace(tmp_cache, cache_path)

    z_arr = csr["z"]
    stats = _validate_and_summarize_csr(
        csr,
        str(cache_path),
        skipped_nonfinite=skipped_nonfinite,
        extra={
            "cache_hit": False,
            "cache_size_mb": round(cache_path.stat().st_size / (1024 * 1024), 2),
        },
    )
    return csr, stats


def split_indices_by_match(match_ids: np.ndarray, val_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    unique_mids = sorted(int(m) for m in np.unique(match_ids))
    rng = random.Random(seed)
    rng.shuffle(unique_mids)
    n_val = max(1, int(round(len(unique_mids) * val_ratio))) if len(unique_mids) > 1 else 0
    val_set = np.asarray(unique_mids[:n_val], dtype=match_ids.dtype)
    is_val = np.isin(match_ids, val_set)
    train_idx = np.nonzero(~is_val)[0]
    val_idx = np.nonzero(is_val)[0]
    if val_idx.size == 0:
        val_idx = train_idx[: max(1, train_idx.size // 10)]
    return train_idx, val_idx


def parse_awr_clip(raw: str) -> Tuple[float, float]:
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"Invalid --human-awr-clip '{raw}', expected 'min,max' e.g. '0.05,4.0'")
    lo, hi = float(parts[0]), float(parts[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo <= hi):
        raise ValueError(f"Invalid --human-awr-clip bounds ({lo}, {hi})")
    return lo, hi


def select_human_sample_indices(
    n_selfplay: int,
    n_human_total: int,
    mix_ratio: float,
    max_repeats: int,
    seed: int = 20261240,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Dual-cap human sample selection preventing small-sample overfitting:
    N_human_used = min(floor(N_selfplay * r / (1 - r)), N_human_total * max_repeats).
    Each human sample appears at most max_repeats times."""
    r = float(mix_ratio)
    mr = max(0, int(max_repeats))
    if n_selfplay <= 0 or n_human_total <= 0 or r <= 0.0 or mr <= 0:
        return np.zeros((0,), dtype=np.int64), {
            "n_selfplay": int(n_selfplay),
            "n_human_total": int(n_human_total),
            "cap_ratio": 0,
            "cap_repeat": int(n_human_total * mr),
            "n_human_used": 0,
            "effective_ratio": 0.0,
            "max_sample_repeats": 0,
        }
    if r >= 1.0:
        raise ValueError("--human-mix-ratio must be in [0.0, 1.0)")
    cap_ratio = int(math.floor(n_selfplay * (r / (1.0 - r))))
    cap_repeat = int(n_human_total * mr)
    n_used = min(cap_ratio, cap_repeat)
    if n_used <= 0:
        return np.zeros((0,), dtype=np.int64), {
            "n_selfplay": int(n_selfplay),
            "n_human_total": int(n_human_total),
            "cap_ratio": cap_ratio,
            "cap_repeat": cap_repeat,
            "n_human_used": 0,
            "effective_ratio": 0.0,
            "max_sample_repeats": 0,
        }
    rng = np.random.default_rng(seed)
    full_reps, rem = divmod(n_used, n_human_total)
    parts: List[np.ndarray] = [np.arange(n_human_total, dtype=np.int64) for _ in range(full_reps)]
    if rem > 0:
        parts.append(rng.choice(n_human_total, size=rem, replace=False).astype(np.int64))
    sel = np.concatenate(parts, axis=0)
    eff_max_rep = full_reps + (1 if rem > 0 else 0)
    return sel, {
        "n_selfplay": int(n_selfplay),
        "n_human_total": int(n_human_total),
        "cap_ratio": cap_ratio,
        "cap_repeat": cap_repeat,
        "n_human_used": int(sel.shape[0]),
        "effective_ratio": round(float(sel.shape[0]) / float(n_selfplay + sel.shape[0]), 6),
        "max_sample_repeats": int(eff_max_rep),
    }


def _gather_csr_by_indices(csr: dict, indices: np.ndarray) -> dict:
    idx_arr = np.asarray(indices, dtype=np.int64)
    n = int(idx_arr.shape[0])
    g_dim = int(csr["globals"].shape[1])
    e_dim = int(csr["entities"].shape[1]) if csr["entities"].ndim == 2 and csr["entities"].shape[1] > 0 else ENTITY_DIM_V2
    a_dim = int(csr["actions"].shape[1]) if csr["actions"].ndim == 2 and csr["actions"].shape[1] > 0 else ACTION_DIM_V2
    if n == 0:
        return {
            "globals": np.zeros((0, g_dim), dtype=np.float32),
            "entities": np.zeros((0, e_dim), dtype=np.float32),
            "entity_offsets": np.zeros((1,), dtype=np.int64),
            "actions": np.zeros((0, a_dim), dtype=np.float32),
            "action_offsets": np.zeros((1,), dtype=np.int64),
            "histories": np.zeros((0, HISTORY_DIM), dtype=np.float32),
            "history_offsets": np.zeros((1,), dtype=np.int64),
            "action_idx": np.zeros((0,), dtype=np.int64),
            "z": np.zeros((0,), dtype=np.float32),
            "match_id": np.zeros((0,), dtype=np.uint64),
            "aux_opp_handtrap": np.zeros((0,), dtype=np.float32),
            "aux_opp_ht_valid": np.zeros((0,), dtype=np.float32),
            "aux_resource_delta": np.zeros((0,), dtype=np.float32),
            "aux_res_valid": np.zeros((0,), dtype=np.float32),
            "policy_mask": np.zeros((0,), dtype=np.float32),
            "policy_targets": np.zeros((0,), dtype=np.float32),
            "val_mask": np.zeros((0,), dtype=np.float32),
            "is_correction": np.zeros((0,), dtype=np.float32),
            "entity_card_ids": np.zeros((0,), dtype=np.int32),
            "action_card_ids": np.zeros((0,), dtype=np.int32),
            "priv_global": np.zeros((0, PRIV_GLOBAL_DIM), dtype=np.float16),
            "priv_valid": np.zeros((0,), dtype=np.uint8),
        }
    eo = csr["entity_offsets"]
    ao = csr["action_offsets"]
    ho = csr["history_offsets"]
    e_flat = csr["entities"]
    a_flat = csr["actions"]
    h_flat = csr["histories"]
    ecid_flat = csr.get("entity_card_ids")
    acid_flat = csr.get("action_card_ids")

    g_out = np.asarray(csr["globals"][idx_arr], dtype=np.float32)
    e_parts: List[np.ndarray] = []
    a_parts: List[np.ndarray] = []
    h_parts: List[np.ndarray] = []
    pt_parts: List[np.ndarray] = []
    ecid_parts: List[np.ndarray] = []
    acid_parts: List[np.ndarray] = []
    pt_flat = csr.get("policy_targets")
    e_off = np.empty((n + 1,), dtype=np.int64)
    a_off = np.empty((n + 1,), dtype=np.int64)
    h_off = np.empty((n + 1,), dtype=np.int64)
    e_off[0] = 0
    a_off[0] = 0
    h_off[0] = 0
    for i, k_raw in enumerate(idx_arr):
        k = int(k_raw)
        e0, e1 = int(eo[k]), int(eo[k + 1])
        a0, a1 = int(ao[k]), int(ao[k + 1])
        h0, h1 = int(ho[k]), int(ho[k + 1])
        if e1 > e0:
            e_parts.append(e_flat[e0:e1])
            ecid_parts.append(ecid_flat[e0:e1] if ecid_flat is not None else np.zeros((e1 - e0,), dtype=np.int32))
        if a1 > a0:
            a_parts.append(a_flat[a0:a1])
            acid_parts.append(acid_flat[a0:a1] if acid_flat is not None else np.zeros((a1 - a0,), dtype=np.int32))
            if pt_flat is not None:
                pt_parts.append(pt_flat[a0:a1])
            else:
                pt_parts.append(np.zeros((a1 - a0,), dtype=np.float32))
        if h1 > h0:
            h_parts.append(h_flat[h0:h1])
        e_off[i + 1] = e_off[i] + (e1 - e0)
        a_off[i + 1] = a_off[i] + (a1 - a0)
        h_off[i + 1] = h_off[i] + (h1 - h0)

    return {
        "globals": g_out,
        "entities": np.concatenate(e_parts, axis=0).astype(np.float32) if e_parts else np.zeros((0, e_dim), dtype=np.float32),
        "entity_offsets": e_off,
        "actions": np.concatenate(a_parts, axis=0).astype(np.float32) if a_parts else np.zeros((0, a_dim), dtype=np.float32),
        "action_offsets": a_off,
        "histories": np.concatenate(h_parts, axis=0).astype(np.float32) if h_parts else np.zeros((0, HISTORY_DIM), dtype=np.float32),
        "history_offsets": h_off,
        "action_idx": np.asarray(csr["action_idx"][idx_arr], dtype=np.int64),
        "z": np.asarray(csr["z"][idx_arr], dtype=np.float32),
        "match_id": np.asarray(csr["match_id"][idx_arr], dtype=np.uint64),
        "aux_opp_handtrap": np.asarray(csr["aux_opp_handtrap"][idx_arr], dtype=np.float32) if "aux_opp_handtrap" in csr else np.zeros((n,), dtype=np.float32),
        "aux_opp_ht_valid": np.asarray(csr["aux_opp_ht_valid"][idx_arr], dtype=np.float32) if "aux_opp_ht_valid" in csr else np.zeros((n,), dtype=np.float32),
        "aux_resource_delta": np.asarray(csr["aux_resource_delta"][idx_arr], dtype=np.float32) if "aux_resource_delta" in csr else np.zeros((n,), dtype=np.float32),
        "aux_res_valid": np.asarray(csr["aux_res_valid"][idx_arr], dtype=np.float32) if "aux_res_valid" in csr else np.zeros((n,), dtype=np.float32),
        "policy_mask": np.asarray(csr["policy_mask"][idx_arr], dtype=np.float32) if "policy_mask" in csr else np.ones((n,), dtype=np.float32),
        "policy_targets": np.concatenate(pt_parts, axis=0).astype(np.float32) if pt_parts else np.zeros((0,), dtype=np.float32),
        "val_mask": np.asarray(csr["val_mask"][idx_arr], dtype=np.float32) if "val_mask" in csr else np.ones((n,), dtype=np.float32),
        "is_correction": np.asarray(csr["is_correction"][idx_arr], dtype=np.float32) if "is_correction" in csr else np.zeros((n,), dtype=np.float32),
        "entity_card_ids": np.concatenate(ecid_parts, axis=0).astype(np.int32) if ecid_parts else np.zeros((0,), dtype=np.int32),
        "action_card_ids": np.concatenate(acid_parts, axis=0).astype(np.int32) if acid_parts else np.zeros((0,), dtype=np.int32),
        "priv_global": np.asarray(csr["priv_global"][idx_arr], dtype=np.float16) if "priv_global" in csr else np.zeros((n, PRIV_GLOBAL_DIM), dtype=np.float16),
        "priv_valid": np.asarray(csr["priv_valid"][idx_arr], dtype=np.uint8) if "priv_valid" in csr else np.zeros((n,), dtype=np.uint8),
    }


def _merge_train_csr_with_human(
    sp_csr: dict,
    sp_train_idx: np.ndarray,
    human_csr: dict,
    human_sel_idx: np.ndarray,
) -> Tuple[dict, np.ndarray, np.ndarray]:
    sp_sub = _gather_csr_by_indices(sp_csr, sp_train_idx)
    hu_sub = _gather_csr_by_indices(human_csr, human_sel_idx)

    e_base = int(sp_sub["entities"].shape[0])
    a_base = int(sp_sub["actions"].shape[0])
    h_base = int(sp_sub["histories"].shape[0])
    sp_n = int(sp_sub["z"].shape[0])
    hu_n = int(hu_sub["z"].shape[0])
    mid_offset = np.uint64(int(np.max(sp_sub["match_id"])) + 1) if sp_n > 0 else np.uint64(1)

    merged = {
        "globals": np.concatenate([sp_sub["globals"], hu_sub["globals"]], axis=0),
        "entities": np.concatenate([sp_sub["entities"], hu_sub["entities"]], axis=0),
        "entity_offsets": np.concatenate([sp_sub["entity_offsets"], hu_sub["entity_offsets"][1:] + e_base], axis=0),
        "actions": np.concatenate([sp_sub["actions"], hu_sub["actions"]], axis=0),
        "action_offsets": np.concatenate([sp_sub["action_offsets"], hu_sub["action_offsets"][1:] + a_base], axis=0),
        "histories": np.concatenate([sp_sub["histories"], hu_sub["histories"]], axis=0),
        "history_offsets": np.concatenate([sp_sub["history_offsets"], hu_sub["history_offsets"][1:] + h_base], axis=0),
        "action_idx": np.concatenate([sp_sub["action_idx"], hu_sub["action_idx"]], axis=0),
        "z": np.concatenate([sp_sub["z"], hu_sub["z"]], axis=0),
        "match_id": np.concatenate([sp_sub["match_id"], hu_sub["match_id"] + mid_offset], axis=0),
        "aux_opp_handtrap": np.concatenate([sp_sub["aux_opp_handtrap"], hu_sub["aux_opp_handtrap"]], axis=0),
        "aux_opp_ht_valid": np.concatenate([sp_sub["aux_opp_ht_valid"], hu_sub["aux_opp_ht_valid"]], axis=0),
        "aux_resource_delta": np.concatenate([sp_sub["aux_resource_delta"], hu_sub["aux_resource_delta"]], axis=0),
        "aux_res_valid": np.concatenate([sp_sub["aux_res_valid"], hu_sub["aux_res_valid"]], axis=0),
        "policy_mask": np.concatenate([sp_sub["policy_mask"], hu_sub["policy_mask"]], axis=0),
        "policy_targets": np.concatenate([sp_sub["policy_targets"], hu_sub["policy_targets"]], axis=0),
        "val_mask": np.concatenate([sp_sub["val_mask"], hu_sub["val_mask"]], axis=0),
        "is_correction": np.concatenate([sp_sub["is_correction"], hu_sub["is_correction"]], axis=0),
        "entity_card_ids": np.concatenate([sp_sub["entity_card_ids"], hu_sub["entity_card_ids"]], axis=0),
        "action_card_ids": np.concatenate([sp_sub["action_card_ids"], hu_sub["action_card_ids"]], axis=0),
        "priv_global": np.concatenate([sp_sub["priv_global"], hu_sub["priv_global"]], axis=0),
        "priv_valid": np.concatenate([sp_sub["priv_valid"], hu_sub["priv_valid"]], axis=0),
    }
    is_human = np.zeros((sp_n + hu_n,), dtype=bool)
    if hu_n > 0:
        is_human[sp_n:] = True
    train_indices = np.arange(sp_n + hu_n, dtype=np.int64)
    return merged, train_indices, is_human


def select_correction_sample_indices(
    n_base: int,
    n_corr_total: int,
    mix_ratio: float = 0.04,
    max_repeats: int = 5,
    seed: int = 20261701,
) -> Tuple[np.ndarray, dict]:
    """Select correction sample indices under hard ratio cap and per-sample repeat cap."""
    eff_ratio = max(0.0, min(0.5, float(mix_ratio)))
    eff_max_rep = max(0, int(max_repeats))
    if n_base <= 0 or n_corr_total <= 0 or eff_ratio <= 0.0 or eff_max_rep <= 0:
        return np.zeros((0,), dtype=np.int64), {
            "corr_loaded": int(n_corr_total),
            "corr_effective": 0,
            "mix_ratio_cap": eff_ratio,
            "max_sample_repeats": eff_max_rep,
        }
    cap_by_ratio = int(math.floor(float(n_base) * eff_ratio / max(1e-6, 1.0 - eff_ratio)))
    cap_by_repeat = int(n_corr_total) * eff_max_rep
    n_eff = max(0, min(cap_by_ratio, cap_by_repeat))
    if n_eff == 0:
        return np.zeros((0,), dtype=np.int64), {
            "corr_loaded": int(n_corr_total),
            "corr_effective": 0,
            "mix_ratio_cap": eff_ratio,
            "max_sample_repeats": eff_max_rep,
        }
    rng = np.random.default_rng(int(seed))
    full_reps = n_eff // n_corr_total
    rem = n_eff % n_corr_total
    chunks = [np.arange(n_corr_total, dtype=np.int64) for _ in range(full_reps)]
    if rem > 0:
        perm = rng.permutation(n_corr_total).astype(np.int64)
        chunks.append(perm[:rem])
    sel = np.concatenate(chunks, axis=0)
    return sel, {
        "corr_loaded": int(n_corr_total),
        "corr_effective": int(sel.shape[0]),
        "mix_ratio_cap": eff_ratio,
        "max_sample_repeats": eff_max_rep,
    }


def compute_correction_mastery_weights(
    model: nn.Module,
    corr_csr: dict,
    device: torch.device,
    batch_size: int = 64,
    floor_w: float = 0.05,
    card_text_table: CardTextEmbTable | None = None,
    card_text_table_gpu: torch.Tensor | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute P(X) = P_model(target_action_idx | X) and dynamic weight clip((1-P(X))/0.5, 0.05, 1.0)."""
    n_corr = int(corr_csr["z"].shape[0])
    if n_corr == 0:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    was_training = model.training
    model.eval()
    use_text = bool(getattr(model, "use_card_text_emb", False))
    eff_table_gpu = card_text_table_gpu
    if use_text and eff_table_gpu is None and card_text_table is not None:
        eff_table_gpu = card_text_table.as_torch_table(device)
    ds = YgoDataset(
        corr_csr["globals"], corr_csr["entities"], corr_csr["entity_offsets"],
        corr_csr["actions"], corr_csr["action_offsets"], corr_csr["action_idx"],
        corr_csr["z"], corr_csr["match_id"], np.arange(n_corr, dtype=np.int64),
        corr_csr.get("histories"), corr_csr.get("history_offsets"),
        val_mask=corr_csr.get("val_mask"),
        is_correction=corr_csr.get("is_correction"),
        entity_card_ids_flat=corr_csr.get("entity_card_ids"),
        action_card_ids_flat=corr_csr.get("action_card_ids"),
        card_text_table=card_text_table if use_text else None,
    )
    loader = DataLoader(ds, batch_size=max(1, int(batch_size)), shuffle=False, collate_fn=collate_batch)
    px_parts: List[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            g = batch["global"].to(device)
            e = batch["entities"].to(device)
            em = batch["entity_mask"].to(device)
            a = batch["actions"].to(device)
            am = batch["action_mask"].to(device)
            ta = batch["target_action"].to(device)
            et, at = _resolve_text_emb_batch(batch, device, use_text, eff_table_gpu)
            if getattr(model, "use_history", False):
                h = batch["history"].to(device)
                hm = batch["history_mask"].to(device)
                logits, _ = model(g, e, em, a, am, h, hm, entity_text_emb=et, action_text_emb=at)
            else:
                logits, _ = model(g, e, em, a, am, entity_text_emb=et, action_text_emb=at)
            logits_f = logits.float().masked_fill(~am, -1e9)
            probs = F.softmax(logits_f, dim=-1)
            px_b = probs.gather(1, ta.clamp(0, probs.shape[-1] - 1).unsqueeze(1)).squeeze(1)
            px_parts.append(px_b.cpu().numpy().astype(np.float32))
    if was_training:
        model.train()
    px = np.concatenate(px_parts, axis=0) if px_parts else np.zeros((0,), dtype=np.float32)
    px = np.nan_to_num(px, nan=0.0, posinf=1.0, neginf=0.0)
    w = np.clip((1.0 - px) / 0.5, float(floor_w), 1.0).astype(np.float32)
    return px, w


def _merge_train_csr_with_corrections(
    base_csr: dict,
    base_indices: np.ndarray,
    base_is_human: np.ndarray,
    corr_csr: dict,
    corr_sel_idx: np.ndarray,
    corr_sel_weights: np.ndarray,
) -> Tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    b_sub = _gather_csr_by_indices(base_csr, base_indices)
    c_sub = _gather_csr_by_indices(corr_csr, corr_sel_idx)
    e_base = int(b_sub["entities"].shape[0])
    a_base = int(b_sub["actions"].shape[0])
    h_base = int(b_sub["histories"].shape[0])
    b_n = int(b_sub["z"].shape[0])
    c_n = int(c_sub["z"].shape[0])
    mid_offset = np.uint64(int(np.max(b_sub["match_id"])) + 1) if b_n > 0 else np.uint64(1)

    merged = {
        "globals": np.concatenate([b_sub["globals"], c_sub["globals"]], axis=0),
        "entities": np.concatenate([b_sub["entities"], c_sub["entities"]], axis=0),
        "entity_offsets": np.concatenate([b_sub["entity_offsets"], c_sub["entity_offsets"][1:] + e_base], axis=0),
        "actions": np.concatenate([b_sub["actions"], c_sub["actions"]], axis=0),
        "action_offsets": np.concatenate([b_sub["action_offsets"], c_sub["action_offsets"][1:] + a_base], axis=0),
        "histories": np.concatenate([b_sub["histories"], c_sub["histories"]], axis=0),
        "history_offsets": np.concatenate([b_sub["history_offsets"], c_sub["history_offsets"][1:] + h_base], axis=0),
        "action_idx": np.concatenate([b_sub["action_idx"], c_sub["action_idx"]], axis=0),
        "z": np.concatenate([b_sub["z"], np.zeros((c_n,), dtype=np.float32)], axis=0),
        "match_id": np.concatenate([b_sub["match_id"], c_sub["match_id"] + mid_offset], axis=0),
        "aux_opp_handtrap": np.concatenate([b_sub["aux_opp_handtrap"], np.zeros((c_n,), dtype=np.float32)], axis=0),
        "aux_opp_ht_valid": np.concatenate([b_sub["aux_opp_ht_valid"], np.zeros((c_n,), dtype=np.float32)], axis=0),
        "aux_resource_delta": np.concatenate([b_sub["aux_resource_delta"], np.zeros((c_n,), dtype=np.float32)], axis=0),
        "aux_res_valid": np.concatenate([b_sub["aux_res_valid"], np.zeros((c_n,), dtype=np.float32)], axis=0),
        "policy_mask": np.concatenate([b_sub["policy_mask"], np.ones((c_n,), dtype=np.float32)], axis=0),
        "policy_targets": np.concatenate([b_sub["policy_targets"], np.zeros((int(c_sub["actions"].shape[0]),), dtype=np.float32)], axis=0),
        "val_mask": np.concatenate([b_sub["val_mask"], np.zeros((c_n,), dtype=np.float32)], axis=0),
        "is_correction": np.concatenate([b_sub["is_correction"], np.ones((c_n,), dtype=np.float32)], axis=0),
        "entity_card_ids": np.concatenate([b_sub["entity_card_ids"], c_sub["entity_card_ids"]], axis=0),
        "action_card_ids": np.concatenate([b_sub["action_card_ids"], c_sub["action_card_ids"]], axis=0),
        "priv_global": np.concatenate([b_sub["priv_global"], np.zeros((c_n, PRIV_GLOBAL_DIM), dtype=np.float16)], axis=0),
        "priv_valid": np.concatenate([b_sub["priv_valid"], np.zeros((c_n,), dtype=np.uint8)], axis=0),
    }
    is_human_out = np.zeros((b_n + c_n,), dtype=bool)
    if base_is_human is not None and base_is_human.shape[0] == b_n:
        is_human_out[:b_n] = base_is_human
    sample_weight_out = np.ones((b_n + c_n,), dtype=np.float32)
    if c_n > 0:
        sample_weight_out[b_n:] = np.asarray(corr_sel_weights, dtype=np.float32)
    return merged, np.arange(b_n + c_n, dtype=np.int64), is_human_out, sample_weight_out


def compute_losses(
    logits: torch.Tensor,
    value: torch.Tensor,
    target_action: torch.Tensor,
    target_z: torch.Tensor,
    action_counts: torch.Tensor,
    weight_mode: str = "uniform",
    adv_beta: float = 0.8,
    is_human: torch.Tensor | None = None,
    human_awr_beta: float = 0.5,
    human_awr_clip: Tuple[float, float] = (0.05, 4.0),
    aux_ht_logit: torch.Tensor | None = None,
    aux_res_pred: torch.Tensor | None = None,
    target_aux_ht: torch.Tensor | None = None,
    target_aux_ht_valid: torch.Tensor | None = None,
    target_aux_res: torch.Tensor | None = None,
    target_aux_res_valid: torch.Tensor | None = None,
    aux_loss_weight: float = 0.0,
    policy_mask: torch.Tensor | None = None,
    target_policy_probs: torch.Tensor | None = None,
    val_mask: torch.Tensor | None = None,
    is_correction: torch.Tensor | None = None,
    action_mask: torch.Tensor | None = None,
    sample_weight: torch.Tensor | None = None,
    correction_label_smoothing: float = 0.05,
    value_loss_weight: float = 1.0,
    v_priv: torch.Tensor | None = None,
    priv_valid: torch.Tensor | None = None,
    priv_loss_weight: float = 0.5,
    priv_distill_alpha: float = 0.35,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pol_valid = action_counts > 1
    if policy_mask is not None:
        pol_valid = pol_valid & (policy_mask.to(device=pol_valid.device) > 0.5)
    if pol_valid.any():
        logits_v = logits[pol_valid]
        ta_v = target_action[pol_valid]
        hard_ce = F.cross_entropy(logits_v, ta_v, reduction="none")
        if target_policy_probs is not None:
            tp_v = target_policy_probs[pol_valid].to(dtype=logits_v.dtype, device=logits_v.device).clamp_min(0.0)
            has_soft = tp_v.sum(dim=-1) > 0.5
            if has_soft.any():
                log_probs = F.log_softmax(logits_v, dim=-1)
                safe_log_probs = torch.where(torch.isfinite(log_probs), log_probs, torch.zeros_like(log_probs))
                soft_ce = -(tp_v * safe_log_probs).sum(dim=-1)
                ce = torch.where(has_soft, soft_ce, hard_ce)
            else:
                ce = hard_ce
        else:
            ce = hard_ce

        # M17: legal-action-only label smoothing for correction samples (zero probability mass on padding).
        ic_v = None
        if is_correction is not None:
            ic_v = is_correction[pol_valid].to(device=logits_v.device) > 0.5
            if ic_v.any():
                eps = max(0.0, min(0.5, float(correction_label_smoothing)))
                if eps > 0.0:
                    if action_mask is not None:
                        av_v = (action_mask[pol_valid].to(device=logits_v.device) > 0.5).to(dtype=logits_v.dtype)
                    else:
                        ac_v = action_counts[pol_valid].to(device=logits_v.device)
                        pos = torch.arange(logits_v.shape[-1], device=logits_v.device).unsqueeze(0)
                        av_v = (pos < ac_v.unsqueeze(1)).to(dtype=logits_v.dtype)
                    valid_cnt = av_v.sum(dim=-1, keepdim=True).clamp_min(1.0)
                    oh = F.one_hot(ta_v.clamp(0, logits_v.shape[-1] - 1), num_classes=logits_v.shape[-1]).to(dtype=logits_v.dtype)
                    smooth_pi = ((1.0 - eps) * oh + eps * (av_v / valid_cnt)) * av_v
                    lp_c = F.log_softmax(logits_v, dim=-1)
                    safe_lp_c = torch.where(
                        (av_v > 0.5) & torch.isfinite(lp_c),
                        lp_c,
                        torch.zeros_like(lp_c),
                    )
                    corr_ce = -(smooth_pi * safe_lp_c).sum(dim=-1)
                    ce = torch.where(ic_v, corr_ce, ce)
                else:
                    ce = torch.where(ic_v, hard_ce, ce)

        tz_m = target_z[pol_valid]
        v_det = value[pol_valid].detach()
        if weight_mode == "outcome":
            w_sp = torch.clamp(1.0 + 0.6 * tz_m, 0.2, 1.6)
        elif weight_mode == "advantage":
            adv_sp = tz_m - v_det
            w_sp = torch.clamp(torch.exp(adv_beta * adv_sp), 0.25, 3.0)
        else:
            w_sp = torch.ones_like(ce)

        if is_human is not None:
            hm = is_human[pol_valid].to(dtype=torch.bool, device=ce.device)
            if hm.any():
                adv_h = tz_m - v_det
                beta_safe = max(1e-4, float(human_awr_beta))
                w_lo, w_hi = float(human_awr_clip[0]), float(human_awr_clip[1])
                w_h = torch.clamp(torch.exp(adv_h / beta_safe), w_lo, w_hi)
                w = torch.where(hm, w_h, w_sp)
            else:
                w = w_sp
        else:
            w = w_sp

        # M17: override weight with champion mastery P(X) dynamic weight for correction samples.
        if ic_v is not None and ic_v.any() and sample_weight is not None:
            sw_v = sample_weight[pol_valid].to(dtype=w.dtype, device=w.device).clamp_min(0.0)
            w = torch.where(ic_v, sw_v, w)

        w_eff = w.to(dtype=ce.dtype).clamp_min(0.0)
        policy_loss = (ce * w_eff).sum() / w_eff.sum().clamp_min(1e-6)
    else:
        policy_loss = logits.sum() * 0.0

    # M19.2: Asymmetric privileged critic loss & low-variance value distillation
    priv_loss = logits.new_tensor(0.0)
    alpha = max(0.0, min(1.0, float(priv_distill_alpha)))
    use_priv_term = (
        v_priv is not None
        and priv_valid is not None
        and float(priv_loss_weight) >= 0.0
    )
    if val_mask is not None:
        vm = val_mask.to(dtype=value.dtype, device=value.device).clamp(0.0, 1.0)
    else:
        vm = torch.ones_like(value)
    vm_sum = vm.sum()
    mse_z = (value - target_z) ** 2
    if use_priv_term:
        vp = v_priv.to(dtype=value.dtype, device=value.device)
        pv = (priv_valid.to(dtype=value.dtype, device=value.device) > 0.5).to(dtype=value.dtype) * vm
        pv_sum = pv.sum()
        if pv_sum > 0.0:
            priv_loss = (((vp - target_z) ** 2) * pv).sum() / pv_sum.clamp_min(1.0)
            mse_distill = (value - vp.detach()) ** 2
            student_per = torch.where(pv > 0.5, (1.0 - alpha) * mse_z + alpha * mse_distill, mse_z)
        else:
            student_per = mse_z
    else:
        student_per = mse_z
    if vm_sum > 0.0:
        value_loss = (student_per * vm).sum() / vm_sum.clamp_min(1.0)
    else:
        value_loss = value.sum() * 0.0

    # Optional training-only auxiliary losses (strictly zero reward shaping on RL target z)
    aux_loss = logits.new_tensor(0.0)
    if aux_loss_weight > 0.0:
        aux_parts: List[torch.Tensor] = []
        if aux_ht_logit is not None and target_aux_ht is not None and target_aux_ht_valid is not None:
            ht_mask = target_aux_ht_valid > 0.5
            if ht_mask.any():
                aux_parts.append(
                    F.binary_cross_entropy_with_logits(
                        aux_ht_logit[ht_mask], target_aux_ht[ht_mask]
                    )
                )
        if aux_res_pred is not None and target_aux_res is not None and target_aux_res_valid is not None:
            rd_mask = target_aux_res_valid > 0.5
            if rd_mask.any():
                aux_parts.append(
                    F.smooth_l1_loss(aux_res_pred[rd_mask], target_aux_res[rd_mask])
                )
        if aux_parts:
            aux_loss = torch.stack(aux_parts).mean()

    total_loss = (
        policy_loss
        + float(value_loss_weight) * value_loss
        + float(aux_loss_weight) * aux_loss
        + (float(priv_loss_weight) * priv_loss if use_priv_term else 0.0)
    )
    return total_loss, policy_loss, value_loss, aux_loss, priv_loss


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    aux_loss_weight: float = 0.0,
    value_loss_weight: float = 1.0,
    priv_loss_weight: float = 0.0,
    priv_distill_alpha: float = 0.0,
    card_text_table_gpu: torch.Tensor | None = None,
) -> Dict[str, float]:
    model.eval()
    total_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    policy_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    value_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    val_mse_sum = torch.zeros((), device=device, dtype=torch.float64)
    val_mse_w_sum = torch.zeros((), device=device, dtype=torch.float64)
    aux_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    priv_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    priv_w_sum = torch.zeros((), device=device, dtype=torch.float64)
    total_n = 0
    multi_n = 0
    multi_correct = torch.zeros((), device=device, dtype=torch.int64)
    use_history = bool(getattr(model, "use_history", False))
    use_aux = bool(getattr(model, "use_aux_heads", False)) and aux_loss_weight > 0.0
    use_text = bool(getattr(model, "use_card_text_emb", False))
    use_priv = bool(getattr(model, "use_priv_critic", False))

    with torch.no_grad():
        for batch in loader:
            g = batch["global"].to(device, non_blocking=True)
            e = batch["entities"].to(device, non_blocking=True)
            em = batch["entity_mask"].to(device, non_blocking=True)
            a = batch["actions"].to(device, non_blocking=True)
            am = batch["action_mask"].to(device, non_blocking=True)
            ta = batch["target_action"].to(device, non_blocking=True)
            tz = batch["target_z"].to(device, non_blocking=True)
            ac = batch["action_counts"].to(device, non_blocking=True)
            pm = batch["policy_mask"].to(device, non_blocking=True)
            tp = batch["policy_targets"].to(device, non_blocking=True)
            vm = batch["val_mask"].to(device, non_blocking=True)
            et, at = _resolve_text_emb_batch(batch, device, use_text, card_text_table_gpu, non_blocking=True)
            pg = batch["priv_global"].to(device, non_blocking=True) if (use_priv and "priv_global" in batch) else None
            pv = batch["priv_valid"].to(device, non_blocking=True) if (use_priv and "priv_valid" in batch) else None

            aux_ht_logit = aux_res_pred = v_priv = None
            h_arg = batch["history"].to(device, non_blocking=True) if use_history else None
            hm_arg = batch["history_mask"].to(device, non_blocking=True) if use_history else None
            out = model(
                g, e, em, a, am, h_arg, hm_arg,
                return_aux=use_aux,
                entity_text_emb=et, action_text_emb=at,
                priv_global=pg,
                return_priv=use_priv,
            )
            logits, value = out[0], out[1]
            cur = 2
            if use_aux:
                aux_ht_logit, aux_res_pred = out[cur], out[cur + 1]
                cur += 2
            if use_priv:
                v_priv = out[cur]
            total_l, pol_l, val_l, aux_l, priv_l = compute_losses(
                logits, value, ta, tz, ac,
                aux_ht_logit=aux_ht_logit,
                aux_res_pred=aux_res_pred,
                target_aux_ht=batch["aux_opp_handtrap"].to(device, non_blocking=True) if use_aux else None,
                target_aux_ht_valid=batch["aux_opp_ht_valid"].to(device, non_blocking=True) if use_aux else None,
                target_aux_res=batch["aux_resource_delta"].to(device, non_blocking=True) if use_aux else None,
                target_aux_res_valid=batch["aux_res_valid"].to(device, non_blocking=True) if use_aux else None,
                aux_loss_weight=aux_loss_weight if use_aux else 0.0,
                policy_mask=pm,
                target_policy_probs=tp,
                val_mask=vm,
                value_loss_weight=value_loss_weight,
                v_priv=v_priv if use_priv else None,
                priv_valid=pv if use_priv else None,
                priv_loss_weight=priv_loss_weight if use_priv else 0.0,
                priv_distill_alpha=priv_distill_alpha if use_priv else 0.0,
            )
            bsz = int(g.shape[0])
            total_loss_sum += total_l.detach().to(torch.float64) * bsz
            policy_loss_sum += pol_l.detach().to(torch.float64) * bsz
            value_loss_sum += val_l.detach().to(torch.float64) * bsz
            aux_loss_sum += aux_l.detach().to(torch.float64) * bsz
            vm_f = vm.to(dtype=torch.float64).clamp(0.0, 1.0)
            val_mse_sum += (((value.float() - tz.float()) ** 2).to(torch.float64) * vm_f).sum()
            val_mse_w_sum += vm_f.sum()
            if use_priv and v_priv is not None and pv is not None:
                pv_f = ((pv > 0.5).to(dtype=torch.float64)) * vm_f
                priv_loss_sum += (((v_priv.float() - tz.float()) ** 2).to(torch.float64) * pv_f).sum()
                priv_w_sum += pv_f.sum()
            total_n += bsz

            mm = ac > 1
            if mm.any():
                preds = logits[mm].argmax(dim=-1)
                multi_correct += (preds == ta[mm]).sum()
                multi_n += int(mm.sum().item())

    return {
        "total_loss": float(total_loss_sum.item()) / max(1, total_n),
        "policy_loss": float(policy_loss_sum.item()) / max(1, total_n),
        "value_loss": float(value_loss_sum.item()) / max(1, total_n),
        "val_mse": float((val_mse_sum / val_mse_w_sum.clamp_min(1.0)).item()),
        "aux_loss": float(aux_loss_sum.item()) / max(1, total_n),
        "priv_value_loss": float((priv_loss_sum / priv_w_sum.clamp_min(1.0)).item()) if float(priv_w_sum.item()) > 0.0 else 0.0,
        "priv_valid_ratio": float(priv_w_sum.item()) / max(1.0, float(val_mse_w_sum.item())),
        "policy_acc_multi": int(multi_correct.item()) / max(1, multi_n),
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_val_loss: float,
    config: dict,
    history: List[dict],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "config": config,
            "history": history,
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


class _OnnxFriendlyEncoderLayer(nn.Module):
    """Dynamic-shape-safe equivalent of norm_first nn.TransformerEncoderLayer (eval mode)."""

    def __init__(self, src_layer: nn.TransformerEncoderLayer) -> None:
        super().__init__()
        self.num_heads = src_layer.self_attn.num_heads
        self.embed_dim = src_layer.self_attn.embed_dim
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.norm1 = src_layer.norm1
        self.norm2 = src_layer.norm2
        self.linear1 = src_layer.linear1
        self.linear2 = src_layer.linear2
        self.in_proj_weight = src_layer.self_attn.in_proj_weight
        self.in_proj_bias = src_layer.self_attn.in_proj_bias
        self.out_proj = src_layer.self_attn.out_proj

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        # Pre-norm self-attention with fully dynamic (B, L) reshapes
        h = self.norm1(x)
        bsz, seq_len, _ = h.shape
        qkv = F.linear(h, self.in_proj_weight, self.in_proj_bias)
        qkv = qkv.reshape(bsz, seq_len, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = attn.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), -1e9)
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, self.embed_dim)
        x = x + self.out_proj(out)
        # Pre-norm FFN (GELU)
        h2 = self.norm2(x)
        x = x + self.linear2(F.gelu(self.linear1(h2)))
        return x


class _OnnxExportWrapper(nn.Module):
    """Wraps baseline YgoEntityPolicyValueNet (5 inputs) for dynamic-shape-safe ONNX export."""

    def __init__(self, model: YgoEntityPolicyValueNet) -> None:
        super().__init__()
        self.global_dim = model.global_dim
        self.d_model = model.d_model
        self.scale = model.scale
        self.entity_in = model.entity_in
        self.layers = nn.ModuleList(
            [_OnnxFriendlyEncoderLayer(layer) for layer in model.entity_encoder.layers]
        )
        self.pool_attn = model.pool_attn
        self.state_fusion = model.state_fusion
        self.action_proj = model.action_proj
        self.value_head = model.value_head

    def forward(
        self,
        global_feats: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g_in = global_feats[:, : self.global_dim]
        e_valid = entity_mask.to(dtype=torch.bool)
        has_any_ent = e_valid.any(dim=1, keepdim=True)
        first_col_valid = e_valid[:, :1] | (~has_any_ent)
        safe_e_valid = torch.cat([first_col_valid, e_valid[:, 1:]], dim=1)
        safe_key_pad = ~safe_e_valid

        h = self.entity_in(entities)
        for layer in self.layers:
            h = layer(h, safe_key_pad)

        attn_scores = self.pool_attn(h).squeeze(-1)
        attn_scores = attn_scores.masked_fill(~e_valid, -1e9)
        attn_weights = torch.softmax(attn_scores, dim=-1) * e_valid.float()
        attn_weights = attn_weights / attn_weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pooled = torch.sum(h * attn_weights.unsqueeze(-1), dim=1)
        pooled = torch.where(has_any_ent, pooled, torch.zeros_like(pooled))

        state_vec = self.state_fusion(torch.cat([g_in, pooled], dim=-1))
        act_emb = self.action_proj(actions)
        logits = torch.sum(state_vec.unsqueeze(1) * act_emb, dim=-1) * self.scale
        logits = logits.masked_fill(~action_mask.to(dtype=torch.bool), -1e9)
        value = self.value_head(state_vec).squeeze(-1)
        return logits, value


class _OnnxExportWrapperV2(nn.Module):
    """Wraps Teacher 4M YgoEntityPolicyValueNet (7 inputs w/ History) for ONNX export."""

    def __init__(self, model: YgoEntityPolicyValueNet) -> None:
        super().__init__()
        self.global_dim = model.global_dim
        self.d_model = model.d_model
        self.scale = model.scale
        self.entity_in = model.entity_in
        self.layers = nn.ModuleList(
            [_OnnxFriendlyEncoderLayer(layer) for layer in model.entity_encoder.layers]
        )
        self.pool_attn = model.pool_attn
        self.history_in = model.history_in
        self.history_layers = nn.ModuleList(
            [_OnnxFriendlyEncoderLayer(layer) for layer in model.history_encoder.layers]
        )
        self.history_pool_attn = model.history_pool_attn
        self.state_fusion = model.state_fusion
        self.action_proj = model.action_proj
        self.value_head = model.value_head

    def _pool(
        self,
        seq: torch.Tensor,
        valid_mask: torch.Tensor,
        pool_layer: nn.Linear,
    ) -> torch.Tensor:
        has_any = valid_mask.any(dim=1, keepdim=True)
        scores = pool_layer(seq).squeeze(-1)
        scores = scores.masked_fill(~valid_mask, -1e9)
        weights = torch.softmax(scores, dim=-1) * valid_mask.float()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pooled = torch.sum(seq * weights.unsqueeze(-1), dim=1)
        return torch.where(has_any, pooled, torch.zeros_like(pooled))

    def forward(
        self,
        global_feats: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        history: torch.Tensor,
        history_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g_in = global_feats[:, : self.global_dim]

        e_valid = entity_mask.to(dtype=torch.bool)
        has_any_ent = e_valid.any(dim=1, keepdim=True)
        safe_e_valid = torch.cat([e_valid[:, :1] | (~has_any_ent), e_valid[:, 1:]], dim=1)
        h = self.entity_in(entities)
        for layer in self.layers:
            h = layer(h, ~safe_e_valid)
        pooled = self._pool(h, e_valid, self.pool_attn)

        h_valid = history_mask.to(dtype=torch.bool)
        has_any_hist = h_valid.any(dim=1, keepdim=True)
        safe_h_valid = torch.cat([h_valid[:, :1] | (~has_any_hist), h_valid[:, 1:]], dim=1)
        hh = self.history_in(history)
        for layer in self.history_layers:
            hh = layer(hh, ~safe_h_valid)
        hist_pooled = self._pool(hh, h_valid, self.history_pool_attn)

        state_vec = self.state_fusion(torch.cat([g_in, pooled, hist_pooled], dim=-1))
        act_emb = self.action_proj(actions)
        logits = torch.sum(state_vec.unsqueeze(1) * act_emb, dim=-1) * self.scale
        logits = logits.masked_fill(~action_mask.to(dtype=torch.bool), -1e9)
        value = self.value_head(state_vec).squeeze(-1)
        return logits, value


class _OnnxExportWrapperV3(nn.Module):
    """Wraps M13 entity_crossattn_v1 (7 inputs w/ History + Cross-Attention; NO aux heads exported)."""

    def __init__(self, model: YgoEntityPolicyValueNet) -> None:
        super().__init__()
        self.global_dim = model.global_dim
        self.entity_dim = model.entity_dim
        self.action_dim = model.action_dim
        self.d_model = model.d_model
        self.entity_in = model.entity_in
        self.layers = nn.ModuleList(
            [_OnnxFriendlyEncoderLayer(layer) for layer in model.entity_encoder.layers]
        )
        self.pool_attn = model.pool_attn
        self.history_in = model.history_in
        self.history_layers = nn.ModuleList(
            [_OnnxFriendlyEncoderLayer(layer) for layer in model.history_encoder.layers]
        )
        self.history_pool_attn = model.history_pool_attn
        self.state_fusion = model.state_fusion
        self.action_proj = model.action_proj
        self.action_cross_attn = model.action_cross_attn
        self.action_head = model.action_head
        self.value_head = model.value_head

    def _pool(self, seq: torch.Tensor, valid_mask: torch.Tensor, pool_layer: nn.Linear) -> torch.Tensor:
        has_any = valid_mask.any(dim=1, keepdim=True)
        scores = pool_layer(seq).squeeze(-1)
        scores = scores.masked_fill(~valid_mask, -1e9)
        weights = torch.softmax(scores, dim=-1) * valid_mask.float()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pooled = torch.sum(seq * weights.unsqueeze(-1), dim=1)
        return torch.where(has_any, pooled, torch.zeros_like(pooled))

    def forward(
        self,
        global_feats: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        history: torch.Tensor,
        history_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g_in = global_feats[:, : self.global_dim]
        ent_f = entities[:, :, : self.entity_dim]
        act_f = actions[:, :, : self.action_dim]

        e_valid = entity_mask.to(dtype=torch.bool)
        has_any_ent = e_valid.any(dim=1, keepdim=True)
        safe_e_valid = torch.cat([e_valid[:, :1] | (~has_any_ent), e_valid[:, 1:]], dim=1)
        safe_e_pad = ~safe_e_valid
        h = self.entity_in(ent_f)
        for layer in self.layers:
            h = layer(h, safe_e_pad)
        pooled = self._pool(h, e_valid, self.pool_attn)

        h_valid = history_mask.to(dtype=torch.bool)
        has_any_hist = h_valid.any(dim=1, keepdim=True)
        safe_h_valid = torch.cat([h_valid[:, :1] | (~has_any_hist), h_valid[:, 1:]], dim=1)
        hh = self.history_in(history)
        for layer in self.history_layers:
            hh = layer(hh, ~safe_h_valid)
        hist_pooled = self._pool(hh, h_valid, self.history_pool_attn)

        state_vec = self.state_fusion(torch.cat([g_in, pooled, hist_pooled], dim=-1))
        act_emb = self.action_proj(act_f)
        act_ca = self.action_cross_attn(act_emb, h, safe_e_pad, has_any_ent)
        state_exp = state_vec.unsqueeze(1).expand(-1, act_ca.shape[1], -1)
        logits = self.action_head(torch.cat([act_ca, state_exp], dim=-1)).squeeze(-1)
        logits = logits.masked_fill(~action_mask.to(dtype=torch.bool), -1e9)
        value = self.value_head(state_vec).squeeze(-1)
        return logits, value


class _OnnxExportWrapperV4(nn.Module):
    """Wraps M19.1 entity_crossattn_v2 (9 inputs: V3 + entity_text_emb + action_text_emb; NO aux heads exported)."""

    def __init__(self, model: YgoEntityPolicyValueNet) -> None:
        super().__init__()
        self.global_dim = model.global_dim
        self.entity_dim = model.entity_dim
        self.action_dim = model.action_dim
        self.card_text_emb_dim = model.card_text_emb_dim
        self.d_model = model.d_model
        self.entity_text_proj = model.entity_text_proj
        self.action_text_proj = model.action_text_proj
        self.entity_in = model.entity_in
        self.layers = nn.ModuleList(
            [_OnnxFriendlyEncoderLayer(layer) for layer in model.entity_encoder.layers]
        )
        self.pool_attn = model.pool_attn
        self.history_in = model.history_in
        self.history_layers = nn.ModuleList(
            [_OnnxFriendlyEncoderLayer(layer) for layer in model.history_encoder.layers]
        )
        self.history_pool_attn = model.history_pool_attn
        self.state_fusion = model.state_fusion
        self.action_proj = model.action_proj
        self.action_cross_attn = model.action_cross_attn
        self.action_head = model.action_head
        self.value_head = model.value_head

    def _pool(self, seq: torch.Tensor, valid_mask: torch.Tensor, pool_layer: nn.Linear) -> torch.Tensor:
        has_any = valid_mask.any(dim=1, keepdim=True)
        scores = pool_layer(seq).squeeze(-1)
        scores = scores.masked_fill(~valid_mask, -1e9)
        weights = torch.softmax(scores, dim=-1) * valid_mask.float()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pooled = torch.sum(seq * weights.unsqueeze(-1), dim=1)
        return torch.where(has_any, pooled, torch.zeros_like(pooled))

    def forward(
        self,
        global_feats: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
        history: torch.Tensor,
        history_mask: torch.Tensor,
        entity_text_emb: torch.Tensor,
        action_text_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g_in = global_feats[:, : self.global_dim]
        ent_f = torch.cat(
            [entities[:, :, : self.entity_dim], self.entity_text_proj(entity_text_emb[:, :, : self.card_text_emb_dim])],
            dim=-1,
        )
        act_f = torch.cat(
            [actions[:, :, : self.action_dim], self.action_text_proj(action_text_emb[:, :, : self.card_text_emb_dim])],
            dim=-1,
        )

        e_valid = entity_mask.to(dtype=torch.bool)
        has_any_ent = e_valid.any(dim=1, keepdim=True)
        safe_e_valid = torch.cat([e_valid[:, :1] | (~has_any_ent), e_valid[:, 1:]], dim=1)
        safe_e_pad = ~safe_e_valid
        h = self.entity_in(ent_f)
        for layer in self.layers:
            h = layer(h, safe_e_pad)
        pooled = self._pool(h, e_valid, self.pool_attn)

        h_valid = history_mask.to(dtype=torch.bool)
        has_any_hist = h_valid.any(dim=1, keepdim=True)
        safe_h_valid = torch.cat([h_valid[:, :1] | (~has_any_hist), h_valid[:, 1:]], dim=1)
        hh = self.history_in(history)
        for layer in self.history_layers:
            hh = layer(hh, ~safe_h_valid)
        hist_pooled = self._pool(hh, h_valid, self.history_pool_attn)

        state_vec = self.state_fusion(torch.cat([g_in, pooled, hist_pooled], dim=-1))
        act_emb = self.action_proj(act_f)
        act_ca = self.action_cross_attn(act_emb, h, safe_e_pad, has_any_ent)
        state_exp = state_vec.unsqueeze(1).expand(-1, act_ca.shape[1], -1)
        logits = self.action_head(torch.cat([act_ca, state_exp], dim=-1)).squeeze(-1)
        logits = logits.masked_fill(~action_mask.to(dtype=torch.bool), -1e9)
        value = self.value_head(state_vec).squeeze(-1)
        return logits, value


def export_and_verify_onnx(
    model: nn.Module,
    onnx_path: Path,
    device: torch.device,
    logit_tol: float = 5e-4,
    logit_rtol: float = 1e-3,
    value_tol: float = 1e-4,
) -> dict:
    model_cpu = model.to(torch.device("cpu")).eval()
    use_history = bool(getattr(model_cpu, "use_history", False))
    use_cross_attn = bool(getattr(model_cpu, "use_cross_attn", False))
    use_card_text = bool(getattr(model_cpu, "use_card_text_emb", False))
    ct_dim = int(getattr(model_cpu, "card_text_emb_dim", CARD_TEXT_EMB_DIM))
    g_dim = int(getattr(model_cpu, "global_dim", GLOBAL_DIM))
    e_dim = int(getattr(model_cpu, "entity_dim", ENTITY_DIM))
    a_dim = int(getattr(model_cpu, "action_dim", ACTION_DIM))
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_g = torch.randn(2, g_dim, dtype=torch.float32)
    dummy_e = torch.randn(2, 12, e_dim, dtype=torch.float32)
    dummy_em = torch.ones(2, 12, dtype=torch.bool)
    dummy_em[1, 8:] = False
    dummy_a = torch.randn(2, 7, a_dim, dtype=torch.float32)
    dummy_am = torch.ones(2, 7, dtype=torch.bool)
    dummy_am[1, 5:] = False

    if use_history and use_card_text:
        export_mod = _OnnxExportWrapperV4(model_cpu).eval()
        dummy_h = torch.randn(2, 6, HISTORY_DIM, dtype=torch.float32)
        dummy_hm = torch.ones(2, 6, dtype=torch.bool)
        dummy_hm[1, 3:] = False
        dummy_et = torch.randn(2, 12, ct_dim, dtype=torch.float32)
        dummy_at = torch.randn(2, 7, ct_dim, dtype=torch.float32)
        torch.onnx.export(
            export_mod,
            (dummy_g, dummy_e, dummy_em, dummy_a, dummy_am, dummy_h, dummy_hm, dummy_et, dummy_at),
            str(onnx_path),
            input_names=[
                "global",
                "entities",
                "entity_mask",
                "actions",
                "action_mask",
                "history",
                "history_mask",
                "entity_text_emb",
                "action_text_emb",
            ],
            output_names=["policy_logits", "value"],
            dynamic_axes={
                "global": {0: "batch"},
                "entities": {0: "batch", 1: "num_entities"},
                "entity_mask": {0: "batch", 1: "num_entities"},
                "actions": {0: "batch", 1: "num_actions"},
                "action_mask": {0: "batch", 1: "num_actions"},
                "history": {0: "batch", 1: "num_history"},
                "history_mask": {0: "batch", 1: "num_history"},
                "entity_text_emb": {0: "batch", 1: "num_entities"},
                "action_text_emb": {0: "batch", 1: "num_actions"},
                "policy_logits": {0: "batch", 1: "num_actions"},
                "value": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
    elif use_history:
        export_mod = (_OnnxExportWrapperV3(model_cpu) if use_cross_attn else _OnnxExportWrapperV2(model_cpu)).eval()
        dummy_h = torch.randn(2, 6, HISTORY_DIM, dtype=torch.float32)
        dummy_hm = torch.ones(2, 6, dtype=torch.bool)
        dummy_hm[1, 3:] = False
        torch.onnx.export(
            export_mod,
            (dummy_g, dummy_e, dummy_em, dummy_a, dummy_am, dummy_h, dummy_hm),
            str(onnx_path),
            input_names=[
                "global",
                "entities",
                "entity_mask",
                "actions",
                "action_mask",
                "history",
                "history_mask",
            ],
            output_names=["policy_logits", "value"],
            dynamic_axes={
                "global": {0: "batch"},
                "entities": {0: "batch", 1: "num_entities"},
                "entity_mask": {0: "batch", 1: "num_entities"},
                "actions": {0: "batch", 1: "num_actions"},
                "action_mask": {0: "batch", 1: "num_actions"},
                "history": {0: "batch", 1: "num_history"},
                "history_mask": {0: "batch", 1: "num_history"},
                "policy_logits": {0: "batch", 1: "num_actions"},
                "value": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
    else:
        export_mod = _OnnxExportWrapper(model_cpu).eval()
        torch.onnx.export(
            export_mod,
            (dummy_g, dummy_e, dummy_em, dummy_a, dummy_am),
            str(onnx_path),
            input_names=["global", "entities", "entity_mask", "actions", "action_mask"],
            output_names=["policy_logits", "value"],
            dynamic_axes={
                "global": {0: "batch"},
                "entities": {0: "batch", 1: "num_entities"},
                "entity_mask": {0: "batch", 1: "num_entities"},
                "actions": {0: "batch", 1: "num_actions"},
                "action_mask": {0: "batch", 1: "num_actions"},
                "policy_logits": {0: "batch", 1: "num_actions"},
                "value": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    test_cases = [
        (1, 5, 3, 1, False),
        (2, 12, 7, 8, False),
        (3, 18, 11, 16, True),  # includes zero-entity and zero-history row
    ]
    max_logit_err = 0.0
    max_logit_rel_err = 0.0
    max_allow_ratio = 0.0
    max_value_err = 0.0
    any_logit_exceed = False
    all_abs_diffs: list[np.ndarray] = []
    rng = np.random.default_rng(1234)
    for b, ne, na, nh, include_zero_row in test_cases:
        g_np = rng.standard_normal((b, g_dim)).astype(np.float32)
        e_np = rng.standard_normal((b, ne, e_dim)).astype(np.float32)
        em_np = np.ones((b, ne), dtype=bool)
        if b > 1:
            em_np[0, max(1, ne - 2) :] = False
        if include_zero_row:
            em_np[-1, :] = False
        a_np = rng.standard_normal((b, na, a_dim)).astype(np.float32)
        am_np = np.ones((b, na), dtype=bool)
        if b > 1:
            am_np[0, max(1, na - 2) :] = False

        if use_history and use_card_text:
            h_np = rng.standard_normal((b, nh, HISTORY_DIM)).astype(np.float32)
            hm_np = np.ones((b, nh), dtype=bool)
            et_np = rng.standard_normal((b, ne, ct_dim)).astype(np.float32)
            at_np = rng.standard_normal((b, na, ct_dim)).astype(np.float32)
            if b > 1:
                hm_np[0, max(1, nh - 2) :] = False
            if include_zero_row:
                hm_np[-1, :] = False
            with torch.no_grad():
                pt_logits, pt_val = model_cpu(
                    torch.from_numpy(g_np),
                    torch.from_numpy(e_np),
                    torch.from_numpy(em_np),
                    torch.from_numpy(a_np),
                    torch.from_numpy(am_np),
                    torch.from_numpy(h_np),
                    torch.from_numpy(hm_np),
                    entity_text_emb=torch.from_numpy(et_np),
                    action_text_emb=torch.from_numpy(at_np),
                )
            ort_logits, ort_val = sess.run(
                None,
                {
                    "global": g_np,
                    "entities": e_np,
                    "entity_mask": em_np,
                    "actions": a_np,
                    "action_mask": am_np,
                    "history": h_np,
                    "history_mask": hm_np,
                    "entity_text_emb": et_np,
                    "action_text_emb": at_np,
                },
            )
        elif use_history:
            h_np = rng.standard_normal((b, nh, HISTORY_DIM)).astype(np.float32)
            hm_np = np.ones((b, nh), dtype=bool)
            if b > 1:
                hm_np[0, max(1, nh - 2) :] = False
            if include_zero_row:
                hm_np[-1, :] = False
            with torch.no_grad():
                pt_logits, pt_val = model_cpu(
                    torch.from_numpy(g_np),
                    torch.from_numpy(e_np),
                    torch.from_numpy(em_np),
                    torch.from_numpy(a_np),
                    torch.from_numpy(am_np),
                    torch.from_numpy(h_np),
                    torch.from_numpy(hm_np),
                )
            ort_logits, ort_val = sess.run(
                None,
                {
                    "global": g_np,
                    "entities": e_np,
                    "entity_mask": em_np,
                    "actions": a_np,
                    "action_mask": am_np,
                    "history": h_np,
                    "history_mask": hm_np,
                },
            )
        else:
            with torch.no_grad():
                pt_logits, pt_val = model_cpu(
                    torch.from_numpy(g_np),
                    torch.from_numpy(e_np),
                    torch.from_numpy(em_np),
                    torch.from_numpy(a_np),
                    torch.from_numpy(am_np),
                )
            ort_logits, ort_val = sess.run(
                None,
                {
                    "global": g_np,
                    "entities": e_np,
                    "entity_mask": em_np,
                    "actions": a_np,
                    "action_mask": am_np,
                },
            )
        pt_valid = pt_logits.numpy()[am_np]
        ort_valid = ort_logits[am_np]
        abs_diff = np.abs(pt_valid - ort_valid)
        allow = logit_tol + logit_rtol * np.abs(pt_valid)
        exceed_mask = abs_diff > allow
        if abs_diff.size > 0:
            all_abs_diffs.append(abs_diff.astype(np.float64, copy=False))
            max_logit_err = max(max_logit_err, float(abs_diff.max()))
            rel_diff = abs_diff / np.maximum(np.abs(pt_valid), 1.0)
            max_logit_rel_err = max(max_logit_rel_err, float(rel_diff.max()))
            allow_ratio = abs_diff / np.maximum(allow, 1e-12)
            max_allow_ratio = max(max_allow_ratio, float(allow_ratio.max()))
            if not np.all(np.isfinite(abs_diff)) or bool(exceed_mask.any()):
                any_logit_exceed = True
        val_diff = np.abs(pt_val.numpy() - ort_val)
        if not np.all(np.isfinite(val_diff)):
            max_value_err = float("inf")
        else:
            max_value_err = max(max_value_err, float(val_diff.max()))

    median_logit_err = float(np.median(np.concatenate(all_abs_diffs))) if all_abs_diffs else 0.0
    model.to(device)
    max_err = max(max_logit_err, max_value_err)
    if any_logit_exceed or not np.isfinite(max_value_err) or max_value_err >= value_tol:
        raise RuntimeError(
            f"ONNX parity check failed: max_logit_err={max_logit_err:.3e}, "
            f"max_logit_rel_err={max_logit_rel_err:.3e}, "
            f"median_logit_err={median_logit_err:.3e}, "
            f"logit_tol={logit_tol:.1e}, logit_rtol={logit_rtol:.1e}, "
            f"max_value_err={max_value_err:.3e} (value_tol={value_tol:.1e})"
        )

    return {
        "onnx_path": str(onnx_path),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "global_dim": g_dim,
        "entity_dim": e_dim,
        "action_dim": a_dim,
        "use_history": use_history,
        "use_cross_attn": use_cross_attn,
        "use_card_text_emb": use_card_text,
        "card_text_emb_dim": ct_dim if use_card_text else 0,
        "num_inputs": 9 if (use_history and use_card_text) else (7 if use_history else 5),
        "max_logit_abs_err": float(f"{max_logit_err:.3e}"),
        "max_logit_err": float(f"{max_logit_err:.3e}"),
        "max_logit_rel_err": float(f"{max_logit_rel_err:.3e}"),
        "median_logit_err": float(f"{median_logit_err:.3e}"),
        "max_allow_ratio": float(f"{max_allow_ratio:.3e}"),
        "max_value_abs_err": float(f"{max_value_err:.3e}"),
        "max_value_err": float(f"{max_value_err:.3e}"),
        "max_abs_err": float(f"{max_err:.3e}"),
        "logit_tol": logit_tol,
        "logit_rtol": logit_rtol,
        "value_tol": value_tol,
        "passed": True,
    }


ARCH_PRESET_CHOICES = ("baseline", "compact", "medium", "teacher_4m", "entity_crossattn_v1", "entity_crossattn_v2")


def build_model_config(
    arch_preset: str,
    *,
    d_model: int = 192,
    nhead: int = 6,
    d_ff: int = 512,
    num_layers: int = 2,
    dropout: float = 0.1,
) -> dict:
    """Return canonical YgoEntityPolicyValueNet kwargs for a named architecture preset."""
    if arch_preset == "entity_crossattn_v2":
        return {
            "global_dim": GLOBAL_DIM_V4,
            "entity_dim": ENTITY_DIM_V2,
            "action_dim": ACTION_DIM_V2,
            "d_model": 192,
            "nhead": 6,
            "d_ff": 768,
            "num_layers": 4,
            "dropout": dropout,
            "use_history": True,
            "history_dim": HISTORY_DIM,
            "history_num_layers": 2,
            "history_d_ff": 384,
            "use_cross_attn": True,
            "use_aux_heads": True,
            "use_card_text_emb": True,
            "card_text_emb_dim": CARD_TEXT_EMB_DIM,
            "use_priv_critic": True,
            "priv_global_dim": PRIV_GLOBAL_DIM,
        }
    if arch_preset == "entity_crossattn_v1":
        return {
            "global_dim": GLOBAL_DIM_V4,
            "entity_dim": ENTITY_DIM_V2,
            "action_dim": ACTION_DIM_V2,
            "d_model": 192,
            "nhead": 6,
            "d_ff": 768,
            "num_layers": 4,
            "dropout": dropout,
            "use_history": True,
            "history_dim": HISTORY_DIM,
            "history_num_layers": 2,
            "history_d_ff": 384,
            "use_cross_attn": True,
            "use_aux_heads": True,
        }
    if arch_preset == "teacher_4m":
        return {
            "global_dim": GLOBAL_DIM_V3,
            "entity_dim": ENTITY_DIM,
            "action_dim": ACTION_DIM,
            "d_model": 256,
            "nhead": 8,
            "d_ff": 1024,
            "num_layers": 4,
            "dropout": dropout,
            "use_history": True,
            "history_dim": HISTORY_DIM,
            "history_num_layers": 2,
            "history_d_ff": 512,
        }
    if arch_preset == "medium":
        return {
            "global_dim": GLOBAL_DIM_V3,
            "entity_dim": ENTITY_DIM,
            "action_dim": ACTION_DIM,
            "d_model": 144,
            "nhead": 6,
            "d_ff": 384,
            "num_layers": 2,
            "dropout": dropout,
            "use_history": True,
            "history_dim": HISTORY_DIM,
            "history_num_layers": 1,
            "history_d_ff": 256,
        }
    if arch_preset == "compact":
        return {
            "global_dim": GLOBAL_DIM_V3,
            "entity_dim": ENTITY_DIM,
            "action_dim": ACTION_DIM,
            "d_model": 96,
            "nhead": 4,
            "d_ff": 256,
            "num_layers": 2,
            "dropout": dropout,
            "use_history": True,
            "history_dim": HISTORY_DIM,
            "history_num_layers": 1,
            "history_d_ff": 192,
        }
    if arch_preset == "baseline":
        return {
            "global_dim": GLOBAL_DIM,
            "entity_dim": ENTITY_DIM,
            "action_dim": ACTION_DIM,
            "d_model": d_model,
            "nhead": nhead,
            "d_ff": d_ff,
            "num_layers": num_layers,
            "dropout": dropout,
            "use_history": False,
        }
    raise ValueError(f"Unknown arch_preset: {arch_preset!r} (expected one of {ARCH_PRESET_CHOICES})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train lightweight YGO Policy-Value smoke model.")
    parser.add_argument("--dataset", type=str, default="")
    parser.add_argument("--csr-shards", nargs="+", default=[])
    parser.add_argument("--cache-npz", type=str, default="")
    parser.add_argument("--convert-only", action="store_true")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="data/checkpoints")
    parser.add_argument("--onnx-name", type=str, default="ygo_pv_smoke.onnx")
    parser.add_argument("--policy-weight-mode", type=str, default="advantage", choices=["uniform", "outcome", "advantage"])
    parser.add_argument("--adv-beta", type=float, default=0.8)
    parser.add_argument("--init-from", type=str, default="")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes (0=main process)")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--arch-preset", type=str, default="baseline", choices=list(ARCH_PRESET_CHOICES))
    parser.add_argument("--amp", action="store_true", help="Enable CUDA AMP mixed precision (bf16/fp16+GradScaler)")
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--nhead", type=int, default=6)
    parser.add_argument("--d-ff", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=2, help="Early-stop after N epochs without val_loss gain (0=off)")
    parser.add_argument("--onnx-tol", type=float, default=5e-4, help="Max allowed abs error (atol) for ONNX policy logits")
    parser.add_argument("--onnx-rtol", type=float, default=1e-3, help="Max allowed rel error (rtol) for ONNX policy logits")
    parser.add_argument("--max-minutes", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=20261240)
    parser.add_argument("--human-shards-dir", type=str, default="", help="Optional dir of human replay .csr.npz shards for AWR mixing")
    parser.add_argument("--human-mix-ratio", type=float, default=0.15, help="Target human sample ratio in training set")
    parser.add_argument("--human-max-repeats", type=int, default=3, help="Max repeats per human sample per iteration")
    parser.add_argument("--human-awr-beta", type=float, default=0.5, help="AWR temperature beta for human policy loss")
    parser.add_argument("--human-awr-clip", type=str, default="0.05,4.0", help="AWR weight clip bounds 'min,max'")
    parser.add_argument("--correction-shard", type=str, default="", help="Optional Policy-Only corrections.csr.npz path")
    parser.add_argument("--correction-mix-ratio", type=float, default=0.04, help="Hard max ratio of correction samples per iter")
    parser.add_argument("--correction-max-repeats", type=int, default=5, help="Hard max repeats per correction sample per iter")
    parser.add_argument("--correction-label-smoothing", type=float, default=0.05, help="Legal-action-only label smoothing eps for corrections")
    parser.add_argument("--aux-loss-weight", type=float, default=0.15, help="Weight for training-only auxiliary heads (0=off)")
    parser.add_argument("--value-loss-weight", type=float, default=1.0, help="Weight for value MSE loss in total_loss (default 1.0)")
    parser.add_argument("--priv-loss-weight", type=float, default=0.5, help="M19.2: Weight for training-only privileged critic MSE loss")
    parser.add_argument("--priv-distill-alpha", type=float, default=0.35, help="M19.2: Distillation blend alpha from detached v_priv into student value_head")
    parser.add_argument("--card-text-emb", type=str, default=str(DEFAULT_CARD_TEXT_EMB_NPZ), help="M19.1: path to card_text_emb.npz for entity_crossattn_v2")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    human_awr_clip = parse_awr_clip(args.human_awr_clip)
    if not (0.0 <= args.human_mix_ratio < 1.0):
        parser.error("--human-mix-ratio must be in [0.0, 1.0).")
    if args.human_max_repeats < 0:
        parser.error("--human-max-repeats must be >= 0.")
    if args.human_awr_beta <= 0.0:
        parser.error("--human-awr-beta must be > 0.")

    if not args.dataset and not args.csr_shards:
        parser.error("Either --dataset or --csr-shards must be provided.")
    if args.convert_only and not args.dataset:
        parser.error("--convert-only requires --dataset.")
    if args.max_samples < 0:
        parser.error("--max-samples must be >= 0.")
    if args.patience < 0:
        parser.error("--patience must be >= 0.")
    if args.onnx_tol <= 0.0:
        parser.error("--onnx-tol must be > 0.")
    if args.onnx_rtol < 0.0:
        parser.error("--onnx-rtol must be >= 0.")
    if args.aux_loss_weight < 0.0:
        parser.error("--aux-loss-weight must be >= 0.")
    if args.value_loss_weight < 0.0:
        parser.error("--value-loss-weight must be >= 0.")
    if args.priv_loss_weight < 0.0:
        parser.error("--priv-loss-weight must be >= 0.")
    if not (0.0 <= args.priv_distill_alpha <= 1.0):
        parser.error("--priv-distill-alpha must be in [0.0, 1.0].")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1.")
    if args.num_workers < 0:
        parser.error("--num-workers must be >= 0.")

    if args.convert_only:
        t_conv = time.monotonic()
        dataset_path = Path(args.dataset)
        cache_path = Path(args.cache_npz) if args.cache_npz else dataset_path.with_suffix(".csr.npz")
        _, ds_stats = _load_or_build_csr_cache(dataset_path, cache_path)
        conv_s = round(time.monotonic() - t_conv, 3)
        print(
            json.dumps(
                {
                    "convert_only": True,
                    "dataset": str(dataset_path),
                    "cache_npz": str(cache_path),
                    "convert_s": conv_s,
                    **ds_stats,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 0

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    use_cuda = torch.cuda.is_available() and not args.cpu
    device = torch.device("cuda" if use_cuda else "cpu")
    device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    use_amp = bool(use_cuda and (args.amp or args.arch_preset == "baseline"))
    use_bf16 = bool(use_amp and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = bool(use_amp and not use_bf16)
    print(
        f"[train] device={device} ({device_name}) torch={torch.__version__} preset={args.arch_preset} "
        f"batch_size={args.batch_size} num_workers={args.num_workers} pin_memory={use_cuda} "
        f"amp={'bfloat16' if use_bf16 else ('float16+scaler' if use_amp else 'fp32')} "
        f"value_loss_weight={args.value_loss_weight:g} "
        f"lr={args.lr:g} dropout={args.dropout:g} weight_decay={args.weight_decay:g}",
        flush=True,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = out_dir / "latest.pt"
    best_ckpt = out_dir / "best.pt"
    onnx_path = out_dir / args.onnx_name

    t_load = time.monotonic()
    if args.csr_shards:
        shard_paths = [Path(p) for p in args.csr_shards]
        csr, ds_stats = _concat_csr_shards(shard_paths, max_samples=args.max_samples)
    else:
        dataset_path = Path(args.dataset)
        cache_path = Path(args.cache_npz) if args.cache_npz else dataset_path.with_suffix(".csr.npz")
        csr, ds_stats = _load_or_build_csr_cache(dataset_path, cache_path)
        if args.max_samples > 0 and int(csr["z"].shape[0]) > args.max_samples:
            raw_total = int(csr["z"].shape[0])
            start = raw_total - args.max_samples
            e_start = int(csr["entity_offsets"][start])
            a_start = int(csr["action_offsets"][start])
            h_start = int(csr["history_offsets"][start])
            csr = {
                "globals": csr["globals"][start:],
                "entities": csr["entities"][e_start:],
                "entity_offsets": csr["entity_offsets"][start:] - e_start,
                "actions": csr["actions"][a_start:],
                "action_offsets": csr["action_offsets"][start:] - a_start,
                "histories": csr["histories"][h_start:],
                "history_offsets": csr["history_offsets"][start:] - h_start,
                "action_idx": csr["action_idx"][start:],
                "z": csr["z"][start:],
                "match_id": csr["match_id"][start:],
                "aux_opp_handtrap": csr["aux_opp_handtrap"][start:],
                "aux_opp_ht_valid": csr["aux_opp_ht_valid"][start:],
                "aux_resource_delta": csr["aux_resource_delta"][start:],
                "aux_res_valid": csr["aux_res_valid"][start:],
                "policy_mask": csr["policy_mask"][start:],
                "policy_targets": csr["policy_targets"][a_start:],
                "val_mask": csr["val_mask"][start:],
                "is_correction": csr["is_correction"][start:],
                "entity_card_ids": csr["entity_card_ids"][e_start:],
                "action_card_ids": csr["action_card_ids"][a_start:],
                "priv_global": csr["priv_global"][start:],
                "priv_valid": csr["priv_valid"][start:],
            }
            ds_stats = _validate_and_summarize_csr(
                csr,
                str(cache_path),
                skipped_nonfinite=ds_stats.get("skipped_nonfinite", 0),
                extra={
                    "raw_total_samples": raw_total,
                    "truncated_to_max_samples": True,
                },
            )
    train_idx, val_idx = split_indices_by_match(csr["match_id"], args.val_ratio, args.seed)

    # Optional M12 Live RL human shard mixing with strict dual-cap guard
    human_mix_stats: Dict[str, Any] = {
        "enabled": False,
        "human_shards_dir": args.human_shards_dir,
        "human_shards_count": 0,
        "n_selfplay": int(train_idx.size),
        "n_human_total": 0,
        "n_human_used": 0,
        "cap_ratio": 0,
        "cap_repeat": 0,
        "effective_ratio": 0.0,
        "max_sample_repeats": 0,
        "human_awr_beta": float(args.human_awr_beta),
        "human_awr_clip": [float(human_awr_clip[0]), float(human_awr_clip[1])],
    }
    train_csr = csr
    train_ds_indices = train_idx
    train_is_human = np.zeros((int(csr["z"].shape[0]),), dtype=bool)
    if args.human_shards_dir and args.human_mix_ratio > 0.0 and args.human_max_repeats > 0:
        hdir = Path(args.human_shards_dir)
        human_paths = sorted(hdir.glob("*.csr.npz")) if hdir.is_dir() else []
        if human_paths:
            h_csr, _ = _concat_csr_shards(human_paths, max_samples=0)
            h_sel, h_sel_stats = select_human_sample_indices(
                n_selfplay=int(train_idx.size),
                n_human_total=int(h_csr["z"].shape[0]),
                mix_ratio=args.human_mix_ratio,
                max_repeats=args.human_max_repeats,
                seed=args.seed + 7919,
            )
            human_mix_stats.update(h_sel_stats)
            human_mix_stats["human_shards_count"] = len(human_paths)
            if h_sel.size > 0:
                train_csr, train_ds_indices, train_is_human = _merge_train_csr_with_human(
                    csr, train_idx, h_csr, h_sel
                )
                human_mix_stats["enabled"] = True
            print(f"[human-mix] {json.dumps(human_mix_stats, ensure_ascii=False)}", flush=True)

    load_s = time.monotonic() - t_load
    print(
        f"[dataset] {json.dumps(ds_stats, ensure_ascii=False)} "
        f"train={train_ds_indices.size} val={val_idx.size} load_s={load_s:.2f}s",
        flush=True,
    )

    model_cfg = build_model_config(
        args.arch_preset,
        d_model=args.d_model,
        nhead=args.nhead,
        d_ff=args.d_ff,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    use_card_text = bool(model_cfg.get("use_card_text_emb", False))
    card_text_table: CardTextEmbTable | None = None
    card_text_table_gpu: torch.Tensor | None = None
    val_ent_card_idx: np.ndarray | None = None
    val_act_card_idx: np.ndarray | None = None
    tr_ent_card_idx: np.ndarray | None = None
    tr_act_card_idx: np.ndarray | None = None
    if use_card_text:
        ct_path = Path(args.card_text_emb)
        if ct_path.is_file():
            card_text_table = CardTextEmbTable.from_npz(ct_path)
            print(
                f"[card-text] loaded {ct_path} cards={card_text_table.sorted_ids.size} "
                f"dim={card_text_table.dim} encoder={card_text_table.meta.get('encoder', 'unknown')}",
                flush=True,
            )
        else:
            card_text_table = CardTextEmbTable.empty(int(model_cfg.get("card_text_emb_dim", CARD_TEXT_EMB_DIM)))
            print(f"[card-text] WARNING: {ct_path} not found, using zero embeddings fallback", flush=True)
        card_text_table_gpu = card_text_table.as_torch_table(device)
        t_map0 = time.monotonic()
        csr_ecids = csr.get("entity_card_ids")
        csr_acids = csr.get("action_card_ids")
        if csr_ecids is not None:
            val_ent_card_idx = card_text_table.map_ids_to_indices(csr_ecids)
        if csr_acids is not None:
            val_act_card_idx = card_text_table.map_ids_to_indices(csr_acids)
        if train_csr is csr:
            tr_ent_card_idx = val_ent_card_idx
            tr_act_card_idx = val_act_card_idx
        else:
            tr_ecids = train_csr.get("entity_card_ids")
            tr_acids = train_csr.get("action_card_ids")
            if tr_ecids is not None:
                tr_ent_card_idx = card_text_table.map_ids_to_indices(tr_ecids)
            if tr_acids is not None:
                tr_act_card_idx = card_text_table.map_ids_to_indices(tr_acids)
        ecids = csr_ecids
        acids = csr_acids
        e_nz = int((ecids > 0).sum()) if ecids is not None else 0
        e_tot = int(ecids.size) if ecids is not None else 0
        a_nz = int((acids > 0).sum()) if acids is not None else 0
        a_tot = int(acids.size) if acids is not None else 0
        print(
            f"[card-text] pre-mapped int32 indices in {time.monotonic() - t_map0:.3f}s "
            f"(table_gpu={tuple(card_text_table_gpu.shape)} {card_text_table_gpu.dtype}); "
            f"nonzero coverage: entities={e_nz}/{e_tot} "
            f"({(100.0 * e_nz / max(1, e_tot)):.1f}%) actions={a_nz}/{a_tot} "
            f"({(100.0 * a_nz / max(1, a_tot)):.1f}%)",
            flush=True,
        )

    train_ds = YgoDataset(
        train_csr["globals"], train_csr["entities"], train_csr["entity_offsets"],
        train_csr["actions"], train_csr["action_offsets"], train_csr["action_idx"],
        train_csr["z"], train_csr["match_id"], train_ds_indices,
        train_csr["histories"], train_csr["history_offsets"],
        is_human=train_is_human,
        aux_opp_handtrap=train_csr.get("aux_opp_handtrap"),
        aux_opp_ht_valid=train_csr.get("aux_opp_ht_valid"),
        aux_resource_delta=train_csr.get("aux_resource_delta"),
        aux_res_valid=train_csr.get("aux_res_valid"),
        policy_mask=train_csr.get("policy_mask"),
        policy_targets_flat=train_csr.get("policy_targets"),
        entity_card_ids_flat=train_csr.get("entity_card_ids"),
        action_card_ids_flat=train_csr.get("action_card_ids"),
        entity_card_idx_flat=tr_ent_card_idx,
        action_card_idx_flat=tr_act_card_idx,
        card_text_table=card_text_table,
        priv_global=train_csr.get("priv_global"),
        priv_valid=train_csr.get("priv_valid"),
    )
    val_ds = YgoDataset(
        csr["globals"], csr["entities"], csr["entity_offsets"],
        csr["actions"], csr["action_offsets"], csr["action_idx"],
        csr["z"], csr["match_id"], val_idx,
        csr["histories"], csr["history_offsets"],
        aux_opp_handtrap=csr.get("aux_opp_handtrap"),
        aux_opp_ht_valid=csr.get("aux_opp_ht_valid"),
        aux_resource_delta=csr.get("aux_resource_delta"),
        aux_res_valid=csr.get("aux_res_valid"),
        policy_mask=csr.get("policy_mask"),
        policy_targets_flat=csr.get("policy_targets"),
        entity_card_ids_flat=csr.get("entity_card_ids"),
        action_card_ids_flat=csr.get("action_card_ids"),
        entity_card_idx_flat=val_ent_card_idx,
        action_card_idx_flat=val_act_card_idx,
        card_text_table=card_text_table,
        priv_global=csr.get("priv_global"),
        priv_valid=csr.get("priv_valid"),
    )
    loader_common: Dict[str, object] = {
        "batch_size": args.batch_size,
        "collate_fn": collate_batch,
        "pin_memory": use_cuda,
        "num_workers": args.num_workers,
    }
    if args.num_workers > 0:
        loader_common["persistent_workers"] = True
        loader_common["prefetch_factor"] = 2

    train_loader = DataLoader(train_ds, shuffle=True, **loader_common)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_common)

    model = YgoEntityPolicyValueNet(**model_cfg).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[model] YgoEntityPolicyValueNet ({args.arch_preset}) params={param_count:,} ({param_count / 1e6:.3f}M)", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 1
    best_val_loss = float("inf")
    epochs_no_improve = 0
    history: List[dict] = []

    if args.init_from and not (args.resume and latest_ckpt.exists()):
        init_path = Path(args.init_from)
        if init_path.exists():
            init_ckpt = torch.load(init_path, map_location=device, weights_only=False)
            src_state = dict(init_ckpt["model_state"])
            # Lossless zero-padded warm-start when expanding global_dim (e.g. 48 -> 64)
            fk = "state_fusion.0.weight"
            if fk in src_state and fk in model.state_dict():
                sw = src_state[fk]
                tw = model.state_dict()[fk]
                if sw.shape[0] == tw.shape[0] and sw.shape[1] < tw.shape[1]:
                    old_g_pad = tw.shape[1] - sw.shape[1]
                    padded = torch.zeros_like(tw, dtype=sw.dtype, device=sw.device)
                    old_g_dim = model.global_dim - old_g_pad
                    if old_g_dim > 0:
                        padded[:, :old_g_dim] = sw[:, :old_g_dim]
                        padded[:, model.global_dim :] = sw[:, old_g_dim:]
                        src_state[fk] = padded
                        print(
                            f"[init] zero-padded global fusion layer ({old_g_dim} -> {model.global_dim}) "
                            f"for lossless warm-start",
                            flush=True,
                        )
            # M19.1: Lossless zero-padded warm-start from v1 -> v2 (expands entity_in & action_proj inputs by +64)
            v2_warmstart = False
            for pk in ("entity_in.0.weight", "action_proj.0.weight"):
                if pk in src_state and pk in model.state_dict():
                    sw = src_state[pk]
                    tw = model.state_dict()[pk]
                    if sw.shape[0] == tw.shape[0] and sw.shape[1] < tw.shape[1]:
                        padded = torch.zeros_like(tw, dtype=sw.dtype, device=sw.device)
                        padded[:, : sw.shape[1]] = sw
                        src_state[pk] = padded
                        v2_warmstart = True
                        print(
                            f"[init] zero-padded {pk} ({sw.shape[1]} -> {tw.shape[1]}) "
                            f"for lossless v1->v2 warm-start",
                            flush=True,
                        )
            # M19.1/M19.2: Lossless warm-start allowing newly added text_proj and/or priv_critic keys
            allow_missing_prefixes: List[str] = []
            if v2_warmstart:
                allow_missing_prefixes.extend(["entity_text_proj.", "action_text_proj."])
            if bool(getattr(model, "use_priv_critic", False)):
                allow_missing_prefixes.extend(["priv_encoder.", "priv_value_head."])
            if allow_missing_prefixes:
                missing, unexpected = model.load_state_dict(src_state, strict=False)
                unexpected_missing = [k for k in missing if not k.startswith(tuple(allow_missing_prefixes))]
                if unexpected or unexpected_missing:
                    raise RuntimeError(
                        f"warm-start mismatch: missing={unexpected_missing} unexpected={unexpected}"
                    )
                print(
                    f"[init] initialized weights from {init_path} "
                    f"(v2_expand={v2_warmstart}, new keys={len(missing)})",
                    flush=True,
                )
            else:
                model.load_state_dict(src_state)
                print(f"[init] initialized weights from {init_path}", flush=True)

    if args.resume and latest_ckpt.exists():
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scaler_state" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt["best_val_loss"])
        history = list(ckpt.get("history", []))
        if history:
            best_idx = min(range(len(history)), key=lambda i: float(history[i]["val_total"]))
            epochs_no_improve = (len(history) - 1) - best_idx
        print(
            f"[resume] resumed from epoch {start_epoch - 1}, best_val_loss={best_val_loss:.5f}, "
            f"no_improve={epochs_no_improve}",
            flush=True,
        )

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    # M17: Merge Policy-Only correction shard with triple guardrails & champion P(X) mastery gating.
    corr_stats: dict = {"enabled": False, "corr_loaded": 0, "corr_effective": 0, "corr_avg_px": 0.0, "corr_avg_w": 0.0}
    train_sample_weight: np.ndarray | None = None
    if args.correction_shard and args.correction_mix_ratio > 0.0 and args.correction_max_repeats > 0:
        c_path = Path(args.correction_shard)
        if c_path.is_file():
            try:
                corr_csr, _ = _load_csr_file(c_path)
                n_corr_total = int(corr_csr["z"].shape[0])
                c_sel, c_sel_st = select_correction_sample_indices(
                    n_base=int(train_ds_indices.size),
                    n_corr_total=n_corr_total,
                    mix_ratio=args.correction_mix_ratio,
                    max_repeats=args.correction_max_repeats,
                    seed=args.seed + 17003,
                )
                corr_stats.update(c_sel_st)
                if c_sel.size > 0:
                    px_all, w_all = compute_correction_mastery_weights(
                        model, corr_csr, device=device, batch_size=min(64, max(1, args.batch_size)), floor_w=0.05,
                        card_text_table=card_text_table,
                        card_text_table_gpu=card_text_table_gpu,
                    )
                    sel_w = w_all[c_sel]
                    sel_px = px_all[c_sel]
                    train_csr, train_ds_indices, train_is_human, train_sample_weight = _merge_train_csr_with_corrections(
                        train_csr, train_ds_indices, train_is_human, corr_csr, c_sel, sel_w
                    )
                    corr_stats["enabled"] = True
                    corr_stats["corr_avg_px"] = round(float(sel_px.mean()), 4)
                    corr_stats["corr_avg_w"] = round(float(sel_w.mean()), 4)
                    train_ds = YgoDataset(
                        train_csr["globals"], train_csr["entities"], train_csr["entity_offsets"],
                        train_csr["actions"], train_csr["action_offsets"], train_csr["action_idx"],
                        train_csr["z"], train_csr["match_id"], train_ds_indices,
                        train_csr["histories"], train_csr["history_offsets"],
                        is_human=train_is_human,
                        aux_opp_handtrap=train_csr.get("aux_opp_handtrap"),
                        aux_opp_ht_valid=train_csr.get("aux_opp_ht_valid"),
                        aux_resource_delta=train_csr.get("aux_resource_delta"),
                        aux_res_valid=train_csr.get("aux_res_valid"),
                        policy_mask=train_csr.get("policy_mask"),
                        policy_targets_flat=train_csr.get("policy_targets"),
                        val_mask=train_csr.get("val_mask"),
                        is_correction=train_csr.get("is_correction"),
                        sample_weight=train_sample_weight,
                        entity_card_ids_flat=train_csr.get("entity_card_ids"),
                        action_card_ids_flat=train_csr.get("action_card_ids"),
                        card_text_table=card_text_table,
                    )
                    train_loader = DataLoader(train_ds, shuffle=True, **loader_common)
                print(
                    f"[correction-mix] corr_loaded={corr_stats['corr_loaded']} "
                    f"corr_effective={corr_stats['corr_effective']} "
                    f"corr_avg_px={corr_stats['corr_avg_px']:.4f} "
                    f"corr_avg_w={corr_stats['corr_avg_w']:.4f} "
                    f"enabled={corr_stats['enabled']}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[correction-mix] WARNING: skipped {c_path}: {exc}", flush=True)

    t_start = time.monotonic()
    aborted_reason = ""

    for epoch in range(start_epoch, args.epochs + 1):
        elapsed_min = (time.monotonic() - t_start) / 60.0
        if elapsed_min >= args.max_minutes:
            aborted_reason = f"watchdog_timeout ({elapsed_min:.2f}m >= {args.max_minutes:.2f}m)"
            print(f"[watchdog] {aborted_reason}, stopping cleanly.", flush=True)
            break

        ep_t0 = time.monotonic()
        model.train()
        tr_total_sum = 0.0
        tr_pol_sum = 0.0
        tr_val_sum = 0.0
        tr_aux_sum = 0.0
        tr_priv_sum = 0.0
        tr_priv_valid_n = 0
        tr_n = 0
        tr_pol_valid_n = 0
        tr_soft_pol_n = 0
        use_aux_train = bool(getattr(model, "use_aux_heads", False)) and args.aux_loss_weight > 0.0
        use_priv_train = bool(getattr(model, "use_priv_critic", False))

        for step, batch in enumerate(train_loader, start=1):
            g = batch["global"].to(device, non_blocking=True)
            e = batch["entities"].to(device, non_blocking=True)
            em = batch["entity_mask"].to(device, non_blocking=True)
            a = batch["actions"].to(device, non_blocking=True)
            am = batch["action_mask"].to(device, non_blocking=True)
            ta = batch["target_action"].to(device, non_blocking=True)
            tz = batch["target_z"].to(device, non_blocking=True)
            ac = batch["action_counts"].to(device, non_blocking=True)
            ih = batch["is_human"].to(device, non_blocking=True)
            pm = batch["policy_mask"].to(device, non_blocking=True)
            tp = batch["policy_targets"].to(device, non_blocking=True)
            et, at = _resolve_text_emb_batch(batch, device, use_card_text, card_text_table_gpu, non_blocking=True)
            pg = batch["priv_global"].to(device, non_blocking=True) if (use_priv_train and "priv_global" in batch) else None
            pv = batch["priv_valid"].to(device, non_blocking=True) if (use_priv_train and "priv_valid" in batch) else None
            h_arg = batch["history"].to(device, non_blocking=True) if model.use_history else None
            hm_arg = batch["history_mask"].to(device, non_blocking=True) if model.use_history else None

            optimizer.zero_grad(set_to_none=True)
            eff_mode = "uniform" if (args.policy_weight_mode == "advantage" and epoch == 1 and not args.init_from) else args.policy_weight_mode
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                aux_ht_logit = aux_res_pred = v_priv = None
                out = model(
                    g, e, em, a, am, h_arg, hm_arg,
                    return_aux=use_aux_train,
                    entity_text_emb=et, action_text_emb=at,
                    priv_global=pg,
                    return_priv=use_priv_train,
                )
                logits, value = out[0], out[1]
                cur = 2
                if use_aux_train:
                    aux_ht_logit, aux_res_pred = out[cur], out[cur + 1]
                    cur += 2
                if use_priv_train:
                    v_priv = out[cur]
                total_l, pol_l, val_l, aux_l, priv_l = compute_losses(
                    logits.float(), value.float(), ta, tz, ac,
                    weight_mode=eff_mode, adv_beta=args.adv_beta,
                    is_human=ih,
                    human_awr_beta=args.human_awr_beta,
                    human_awr_clip=human_awr_clip,
                    aux_ht_logit=aux_ht_logit,
                    aux_res_pred=aux_res_pred,
                    target_aux_ht=batch["aux_opp_handtrap"].to(device, non_blocking=True) if use_aux_train else None,
                    target_aux_ht_valid=batch["aux_opp_ht_valid"].to(device, non_blocking=True) if use_aux_train else None,
                    target_aux_res=batch["aux_resource_delta"].to(device, non_blocking=True) if use_aux_train else None,
                    target_aux_res_valid=batch["aux_res_valid"].to(device, non_blocking=True) if use_aux_train else None,
                    aux_loss_weight=args.aux_loss_weight if use_aux_train else 0.0,
                    policy_mask=pm,
                    target_policy_probs=tp,
                    val_mask=batch["val_mask"].to(device, non_blocking=True),
                    is_correction=batch["is_correction"].to(device, non_blocking=True),
                    action_mask=am,
                    sample_weight=batch["sample_weight"].to(device, non_blocking=True),
                    correction_label_smoothing=args.correction_label_smoothing,
                    value_loss_weight=args.value_loss_weight,
                    v_priv=v_priv if use_priv_train else None,
                    priv_valid=pv if use_priv_train else None,
                    priv_loss_weight=args.priv_loss_weight if use_priv_train else 0.0,
                    priv_distill_alpha=args.priv_distill_alpha if use_priv_train else 0.0,
                )

            # Single host-device sync to inspect all scalar losses
            loss_vals = torch.stack((total_l.detach(), pol_l.detach(), val_l.detach(), aux_l.detach(), priv_l.detach())).cpu().tolist()
            if not all(math.isfinite(v) for v in loss_vals):
                aborted_reason = f"nan_or_inf_loss at epoch={epoch} step={step}"
                print(f"[watchdog] FATAL: {aborted_reason}. Keeping last healthy checkpoint.", flush=True)
                return 2

            scaler.scale(total_l).backward()
            scaler.unscale_(optimizer)

            # Single fused norm check + clip (replaces per-parameter GPU sync loop)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if not bool(torch.isfinite(grad_norm).item()):
                if use_scaler:
                    # Allow GradScaler dynamic backoff on transient fp16 overflow, abort if repeated
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() < 1.0:
                        aborted_reason = f"persistent_fp16_overflow at epoch={epoch} step={step}"
                        print(f"[watchdog] FATAL: {aborted_reason}. Keeping last healthy checkpoint.", flush=True)
                        return 2
                    continue
                aborted_reason = f"nan_or_inf_grad at epoch={epoch} step={step}"
                print(f"[watchdog] FATAL: {aborted_reason}. Keeping last healthy checkpoint.", flush=True)
                return 2

            scaler.step(optimizer)
            scaler.update()

            bsz = int(g.shape[0])
            tr_total_sum += float(loss_vals[0]) * bsz
            tr_pol_sum += float(loss_vals[1]) * bsz
            tr_val_sum += float(loss_vals[2]) * bsz
            tr_aux_sum += float(loss_vals[3]) * bsz
            tr_priv_sum += float(loss_vals[4]) * bsz
            if pv is not None:
                tr_priv_valid_n += int((pv > 0.5).sum().item())
            tr_n += bsz
            pol_v = (ac > 1) & (pm > 0.5)
            pv_cnt = int(pol_v.sum().item())
            tr_pol_valid_n += pv_cnt
            if pv_cnt > 0:
                tr_soft_pol_n += int((tp[pol_v].clamp_min(0.0).sum(dim=-1) > 0.5).sum().item())

        train_total = tr_total_sum / max(1, tr_n)
        train_pol = tr_pol_sum / max(1, tr_n)
        train_val = tr_val_sum / max(1, tr_n)
        train_aux = tr_aux_sum / max(1, tr_n)
        train_priv = tr_priv_sum / max(1, tr_n)
        train_priv_cov = tr_priv_valid_n / max(1, tr_n)
        pol_mask_ratio = tr_pol_valid_n / max(1, tr_n)
        soft_pol_ratio = tr_soft_pol_n / max(1, tr_pol_valid_n)
        val_metrics = evaluate(
            model,
            val_loader,
            device,
            aux_loss_weight=args.aux_loss_weight if use_aux_train else 0.0,
            value_loss_weight=args.value_loss_weight,
            priv_loss_weight=args.priv_loss_weight if use_priv_train else 0.0,
            priv_distill_alpha=args.priv_distill_alpha if use_priv_train else 0.0,
            card_text_table_gpu=card_text_table_gpu,
        )
        ep_s = time.monotonic() - ep_t0
        peak_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if use_cuda else 0.0

        rec = {
            "epoch": epoch,
            "train_total": round(train_total, 5),
            "train_policy": round(train_pol, 5),
            "train_value": round(train_val, 5),
            "train_aux": round(train_aux, 5),
            "train_priv": round(train_priv, 5),
            "train_priv_cov": round(train_priv_cov, 4),
            "pol_mask_ratio": round(pol_mask_ratio, 4),
            "soft_pol_ratio": round(soft_pol_ratio, 4),
            "val_total": round(val_metrics["total_loss"], 5),
            "val_policy": round(val_metrics["policy_loss"], 5),
            "val_value": round(val_metrics["value_loss"], 5),
            "val_mse": round(val_metrics["val_mse"], 5),
            "val_aux": round(val_metrics["aux_loss"], 5),
            "val_priv": round(val_metrics["priv_value_loss"], 5),
            "val_priv_cov": round(val_metrics["priv_valid_ratio"], 4),
            "val_policy_acc_multi": round(val_metrics["policy_acc_multi"], 4),
            "epoch_s": round(ep_s, 3),
            "peak_vram_mb": round(peak_mb, 2),
        }
        history.append(rec)
        print(
            f"[epoch {epoch:02d}/{args.epochs:02d}] "
            f"tr_tot={train_total:.4f} (pol={train_pol:.4f}, val={train_val:.4f}, aux={train_aux:.4f}, "
            f"priv={train_priv:.4f}, priv_cov={train_priv_cov:.3f}, "
            f"pol_mask_ratio={pol_mask_ratio:.3f}, soft_pol_ratio={soft_pol_ratio:.3f}) | "
            f"va_tot={val_metrics['total_loss']:.4f} (pol={val_metrics['policy_loss']:.4f}, "
            f"va_val={val_metrics['val_mse']:.4f}, va_priv={val_metrics['priv_value_loss']:.4f}, "
            f"aux={val_metrics['aux_loss']:.4f}, acc={val_metrics['policy_acc_multi']:.3f}) | "
            f"t={ep_s:.2f}s vram={peak_mb:.1f}MB",
            flush=True,
        )

        save_checkpoint(latest_ckpt, model, optimizer, scaler, epoch, best_val_loss, model_cfg, history)
        if val_metrics["total_loss"] < best_val_loss:
            best_val_loss = val_metrics["total_loss"]
            epochs_no_improve = 0
            save_checkpoint(best_ckpt, model, optimizer, scaler, epoch, best_val_loss, model_cfg, history)
        else:
            epochs_no_improve += 1
            if args.patience > 0 and epochs_no_improve >= args.patience:
                aborted_reason = (
                    f"early_stop (no val_loss gain for {epochs_no_improve} epochs, "
                    f"best={best_val_loss:.5f})"
                )
                print(f"[early-stop] {aborted_reason}", flush=True)
                break

    total_s = time.monotonic() - t_start
    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if use_cuda else 0.0

    # Export best checkpoint to ONNX and verify numerical parity
    if best_ckpt.exists():
        best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(best_state["model_state"])
    onnx_info = export_and_verify_onnx(
        model,
        onnx_path,
        device,
        logit_tol=args.onnx_tol,
        logit_rtol=args.onnx_rtol,
        value_tol=1e-4,
    )
    print(f"[onnx] {json.dumps(onnx_info, ensure_ascii=False)}", flush=True)

    summary = {
        "device": str(device),
        "device_name": device_name,
        "torch_version": torch.__version__,
        "arch_preset": args.arch_preset,
        "amp": bool(use_amp),
        "model_config": model_cfg,
        "param_count": param_count,
        "dataset": ds_stats,
        "train_samples": int(train_ds_indices.size),
        "val_samples": int(val_idx.size),
        "human_mix": human_mix_stats,
        "policy_weight_mode": args.policy_weight_mode,
        "adv_beta": args.adv_beta,
        "aux_loss_weight": args.aux_loss_weight,
        "value_loss_weight": args.value_loss_weight,
        "priv_loss_weight": args.priv_loss_weight,
        "priv_distill_alpha": args.priv_distill_alpha,
        "priv_valid_ratio": ds_stats.get("priv_valid_ratio", 0.0),
        "init_from": args.init_from,
        "patience": args.patience,
        "onnx_tol": args.onnx_tol,
        "onnx_rtol": args.onnx_rtol,
        "epochs_completed": len(history),
        "best_val_loss": round(best_val_loss, 6),
        "total_train_s": round(total_s, 3),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "aborted_reason": aborted_reason,
        "history": history,
        "onnx": onnx_info,
    }
    summary_path = out_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] summary saved to {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
