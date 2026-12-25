#!/usr/bin/env python3
"""M12 Offline Knowledge Distillation: distill teacher_4m (.pt) into compact/medium student (.pt + .onnx).

First-principles compliance:
  - Value head optimizes only a weighted blend of teacher v_T and true terminal +1/-1 outcome z
    (strictly zero intermediate reward shaping).
  - Policy head optimizes temperature-scaled masked KL(softmax(z_T / T) || softmax(z_S / T))
    combined with hard-target cross-entropy on multi-action states.
  - Exports student ONNX and enforces the same atol + rtol parity gate as train_pv_smoke.py.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from train_pv_smoke import (  # noqa: E402
    ACTION_DIM,
    ARCH_PRESET_CHOICES,
    ENTITY_DIM,
    GLOBAL_DIM_V2,
    HISTORY_DIM,
    YgoDataset,
    YgoEntityPolicyValueNet,
    _concat_csr_shards,
    build_model_config,
    collate_batch,
    export_and_verify_onnx,
    save_checkpoint,
    split_indices_by_match,
)


def resolve_csr_shards(raw_items: List[str]) -> List[Path]:
    """Expand files, directories (*.csr.npz), globs, and comma-separated tokens into unique paths."""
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
                    raise FileNotFoundError(f"CSR shard glob matched no files: {tok}")
            else:
                sp = Path(tok)
                if sp.is_dir():
                    matched = sorted(sp.glob("*.csr.npz"))
                    if not matched:
                        raise FileNotFoundError(f"No *.csr.npz files in directory: {sp}")
                elif sp.is_file():
                    matched = [sp]
                else:
                    raise FileNotFoundError(f"CSR shard not found: {sp}")
            for p in matched:
                key = str(p.resolve())
                if key not in seen:
                    seen.add(key)
                    resolved.append(p)
    if not resolved:
        raise ValueError("No CSR shards resolved.")
    return resolved


def load_teacher_model(
    teacher_pt: Path,
    device: torch.device,
    fallback_preset: str = "teacher_4m",
) -> Tuple[YgoEntityPolicyValueNet, dict]:
    if not teacher_pt.exists():
        raise FileNotFoundError(f"Teacher checkpoint not found: {teacher_pt}")
    ckpt = torch.load(teacher_pt, map_location=device, weights_only=False)
    cfg = dict(ckpt["config"]) if isinstance(ckpt, dict) and isinstance(ckpt.get("config"), dict) else build_model_config(fallback_preset)
    teacher = YgoEntityPolicyValueNet(**cfg).to(device)
    state_dict = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    teacher.load_state_dict(state_dict)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, cfg


def compute_distill_losses(
    student_logits: torch.Tensor,
    student_value: torch.Tensor,
    teacher_logits: torch.Tensor,
    teacher_value: torch.Tensor,
    action_mask: torch.Tensor,
    target_action: torch.Tensor,
    target_z: torch.Tensor,
    action_counts: torch.Tensor,
    *,
    temperature: float = 2.0,
    alpha_policy: float = 0.7,
    alpha_value: float = 0.5,
    value_weight: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Compute masked KL+CE policy distillation loss and teacher+terminal-z value loss."""
    t = max(1e-3, float(temperature))
    a_pol = float(alpha_policy)
    a_val = float(alpha_value)
    w_val = float(value_weight)

    multi_mask = action_counts > 1
    if multi_mask.any():
        am_m = action_mask[multi_mask].to(dtype=torch.bool)
        z_t = teacher_logits[multi_mask].detach().float().masked_fill(~am_m, -1e9)
        z_s = student_logits[multi_mask].float().masked_fill(~am_m, -1e9)

        log_p_t = F.log_softmax(z_t / t, dim=-1)
        p_t = torch.exp(log_p_t) * am_m.float()
        log_p_s = F.log_softmax(z_s / t, dim=-1)
        kl_elem = torch.where(am_m, p_t * (log_p_t - log_p_s), torch.zeros_like(p_t))
        kl_loss = kl_elem.sum(dim=-1).mean() * (t * t)
        ce_loss = F.cross_entropy(z_s, target_action[multi_mask])
        policy_loss = a_pol * kl_loss + (1.0 - a_pol) * ce_loss
    else:
        zero = student_logits.new_tensor(0.0, dtype=torch.float32)
        kl_loss = zero
        ce_loss = zero
        policy_loss = zero

    s_val = student_value.float()
    t_val = teacher_value.detach().float()
    z_true = target_z.float()
    val_teacher_mse = F.mse_loss(s_val, t_val)
    val_z_mse = F.mse_loss(s_val, z_true)
    value_loss = a_val * val_teacher_mse + (1.0 - a_val) * val_z_mse

    total_loss = policy_loss + w_val * value_loss
    return {
        "total": total_loss,
        "policy": policy_loss,
        "kl": kl_loss,
        "ce": ce_loss,
        "value": value_loss,
        "val_teacher_mse": val_teacher_mse,
        "val_z_mse": val_z_mse,
    }


def _forward_model(
    model: YgoEntityPolicyValueNet,
    g: torch.Tensor,
    e: torch.Tensor,
    em: torch.Tensor,
    a: torch.Tensor,
    am: torch.Tensor,
    h: torch.Tensor | None,
    hm: torch.Tensor | None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if getattr(model, "use_history", False):
        return model(g, e, em, a, am, h, hm)
    return model(g, e, em, a, am)


def evaluate_distill(
    student: YgoEntityPolicyValueNet,
    teacher: YgoEntityPolicyValueNet,
    loader: DataLoader,
    device: torch.device,
    *,
    temperature: float,
    alpha_policy: float,
    alpha_value: float,
    value_weight: float,
) -> Dict[str, float]:
    student.eval()
    teacher.eval()
    sums = {
        k: torch.zeros((), device=device, dtype=torch.float64)
        for k in ("total", "policy", "kl", "ce", "value", "val_teacher_mse", "val_z_mse")
    }
    total_n = 0
    multi_n = 0
    hard_correct = torch.zeros((), device=device, dtype=torch.int64)
    teacher_agree = torch.zeros((), device=device, dtype=torch.int64)
    need_hist = bool(getattr(student, "use_history", False) or getattr(teacher, "use_history", False))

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
            h = batch["history"].to(device, non_blocking=True) if need_hist else None
            hm = batch["history_mask"].to(device, non_blocking=True) if need_hist else None

            t_logits, t_val = _forward_model(teacher, g, e, em, a, am, h, hm)
            s_logits, s_val = _forward_model(student, g, e, em, a, am, h, hm)
            losses = compute_distill_losses(
                s_logits,
                s_val,
                t_logits,
                t_val,
                am,
                ta,
                tz,
                ac,
                temperature=temperature,
                alpha_policy=alpha_policy,
                alpha_value=alpha_value,
                value_weight=value_weight,
            )
            bsz = int(g.shape[0])
            for k in sums:
                sums[k] += losses[k].detach().to(torch.float64) * bsz
            total_n += bsz

            mm = ac > 1
            if mm.any():
                s_pred = s_logits[mm].argmax(dim=-1)
                t_pred = t_logits[mm].argmax(dim=-1)
                hard_correct += (s_pred == ta[mm]).sum()
                teacher_agree += (s_pred == t_pred).sum()
                multi_n += int(mm.sum().item())

    denom = max(1, total_n)
    return {
        "total_loss": float(sums["total"].item()) / denom,
        "policy_loss": float(sums["policy"].item()) / denom,
        "kl_loss": float(sums["kl"].item()) / denom,
        "ce_loss": float(sums["ce"].item()) / denom,
        "value_loss": float(sums["value"].item()) / denom,
        "val_teacher_mse": float(sums["val_teacher_mse"].item()) / denom,
        "val_z_mse": float(sums["val_z_mse"].item()) / denom,
        "policy_acc_multi": int(hard_correct.item()) / max(1, multi_n),
        "teacher_top1_agree": int(teacher_agree.item()) / max(1, multi_n),
    }


def run_distillation(
    *,
    teacher_pt: Path,
    shard_paths: List[Path],
    out_dir: Path,
    onnx_name: str = "student.onnx",
    teacher_preset: str = "teacher_4m",
    student_preset: str = "compact",
    student_cfg_override: dict | None = None,
    max_samples: int = 0,
    val_ratio: float = 0.15,
    epochs: int = 6,
    batch_size: int = 256,
    num_workers: int = 0,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.1,
    temperature: float = 2.0,
    alpha_policy: float = 0.7,
    alpha_value: float = 0.5,
    value_weight: float = 1.0,
    patience: int = 2,
    max_minutes: float = 30.0,
    onnx_tol: float = 5e-4,
    onnx_rtol: float = 1e-3,
    value_tol: float = 1e-4,
    device_str: str = "auto",
    amp: bool = False,
    seed: int = 20261260,
    quiet: bool = False,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if device_str == "cpu":
        use_cuda = False
    elif device_str == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is not available.")
        use_cuda = True
    else:
        use_cuda = torch.cuda.is_available()

    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if use_cuda else "cpu")
    device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    use_amp = bool(use_cuda and amp)
    use_bf16 = bool(use_amp and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = bool(use_amp and not use_bf16)

    if not quiet:
        print(
            f"[distill] device={device} ({device_name}) student={student_preset} "
            f"batch_size={batch_size} T={temperature} alpha_pol={alpha_policy} alpha_val={alpha_value} "
            f"amp={'bfloat16' if use_bf16 else ('float16+scaler' if use_amp else 'fp32')}",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = out_dir / "latest.pt"
    best_ckpt = out_dir / "best.pt"
    onnx_path = out_dir / onnx_name

    t_load = time.monotonic()
    csr, ds_stats = _concat_csr_shards(shard_paths, max_samples=max_samples)
    train_idx, val_idx = split_indices_by_match(csr["match_id"], val_ratio, seed)
    load_s = time.monotonic() - t_load
    if not quiet:
        print(
            f"[dataset] shards={len(shard_paths)} samples={ds_stats['total_samples']} "
            f"train={train_idx.size} val={val_idx.size} load_s={load_s:.2f}s",
            flush=True,
        )

    train_ds = YgoDataset(
        csr["globals"], csr["entities"], csr["entity_offsets"],
        csr["actions"], csr["action_offsets"], csr["action_idx"],
        csr["z"], csr["match_id"], train_idx,
        csr["histories"], csr["history_offsets"],
    )
    val_ds = YgoDataset(
        csr["globals"], csr["entities"], csr["entity_offsets"],
        csr["actions"], csr["action_offsets"], csr["action_idx"],
        csr["z"], csr["match_id"], val_idx,
        csr["histories"], csr["history_offsets"],
    )

    loader_kwargs: Dict[str, object] = {
        "batch_size": batch_size,
        "collate_fn": collate_batch,
        "pin_memory": use_cuda,
        "num_workers": num_workers,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    teacher, teacher_cfg = load_teacher_model(teacher_pt, device, fallback_preset=teacher_preset)
    teacher_params = sum(p.numel() for p in teacher.parameters())

    student_cfg = dict(student_cfg_override) if student_cfg_override is not None else build_model_config(
        student_preset, dropout=dropout
    )
    student = YgoEntityPolicyValueNet(**student_cfg).to(device)
    student_params = sum(p.numel() for p in student.parameters())
    compression_ratio = student_params / max(1, teacher_params)

    if not quiet:
        print(
            f"[models] teacher={teacher_params:,} ({teacher_params / 1e6:.3f}M) -> "
            f"student={student_params:,} ({student_params / 1e6:.3f}M) "
            f"ratio={compression_ratio:.3f}x ({1.0 / max(1e-9, compression_ratio):.2f}x smaller)",
            flush=True,
        )

    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    need_hist = bool(getattr(student, "use_history", False) or getattr(teacher, "use_history", False))

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    best_val_loss = float("inf")
    epochs_no_improve = 0
    history: List[dict] = []
    aborted_reason = ""
    t_start = time.monotonic()

    for epoch in range(1, epochs + 1):
        elapsed_min = (time.monotonic() - t_start) / 60.0
        if elapsed_min >= max_minutes:
            aborted_reason = f"watchdog_timeout ({elapsed_min:.2f}m >= {max_minutes:.2f}m)"
            if not quiet:
                print(f"[watchdog] {aborted_reason}, stopping cleanly.", flush=True)
            break

        ep_t0 = time.monotonic()
        student.train()
        teacher.eval()
        tr_sums = {k: 0.0 for k in ("total", "policy", "kl", "ce", "value")}
        tr_n = 0

        for step, batch in enumerate(train_loader, start=1):
            g = batch["global"].to(device, non_blocking=True)
            e = batch["entities"].to(device, non_blocking=True)
            em = batch["entity_mask"].to(device, non_blocking=True)
            a = batch["actions"].to(device, non_blocking=True)
            am = batch["action_mask"].to(device, non_blocking=True)
            ta = batch["target_action"].to(device, non_blocking=True)
            tz = batch["target_z"].to(device, non_blocking=True)
            ac = batch["action_counts"].to(device, non_blocking=True)
            h = batch["history"].to(device, non_blocking=True) if need_hist else None
            hm = batch["history_mask"].to(device, non_blocking=True) if need_hist else None

            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    t_logits, t_val = _forward_model(teacher, g, e, em, a, am, h, hm)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                s_logits, s_val = _forward_model(student, g, e, em, a, am, h, hm)
                losses = compute_distill_losses(
                    s_logits,
                    s_val,
                    t_logits,
                    t_val,
                    am,
                    ta,
                    tz,
                    ac,
                    temperature=temperature,
                    alpha_policy=alpha_policy,
                    alpha_value=alpha_value,
                    value_weight=value_weight,
                )

            loss_vals = torch.stack(
                (
                    losses["total"].detach(),
                    losses["policy"].detach(),
                    losses["kl"].detach(),
                    losses["ce"].detach(),
                    losses["value"].detach(),
                )
            ).cpu().tolist()
            if not all(math.isfinite(v) for v in loss_vals):
                raise RuntimeError(f"Non-finite distillation loss at epoch={epoch} step={step}: {loss_vals}")

            scaler.scale(losses["total"]).backward()
            scaler.unscale_(optimizer)

            grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            if not bool(torch.isfinite(grad_norm).item()):
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() < 1.0:
                        raise RuntimeError(f"Persistent fp16 overflow at epoch={epoch} step={step}")
                    continue
                raise RuntimeError(f"Non-finite gradient norm at epoch={epoch} step={step}")

            scaler.step(optimizer)
            scaler.update()

            bsz = int(g.shape[0])
            tr_sums["total"] += float(loss_vals[0]) * bsz
            tr_sums["policy"] += float(loss_vals[1]) * bsz
            tr_sums["kl"] += float(loss_vals[2]) * bsz
            tr_sums["ce"] += float(loss_vals[3]) * bsz
            tr_sums["value"] += float(loss_vals[4]) * bsz
            tr_n += bsz

        val_metrics = evaluate_distill(
            student,
            teacher,
            val_loader,
            device,
            temperature=temperature,
            alpha_policy=alpha_policy,
            alpha_value=alpha_value,
            value_weight=value_weight,
        )
        ep_s = time.monotonic() - ep_t0
        peak_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if use_cuda else 0.0
        denom = max(1, tr_n)
        rec = {
            "epoch": epoch,
            "train_total": round(tr_sums["total"] / denom, 5),
            "train_policy": round(tr_sums["policy"] / denom, 5),
            "train_kl": round(tr_sums["kl"] / denom, 5),
            "train_ce": round(tr_sums["ce"] / denom, 5),
            "train_value": round(tr_sums["value"] / denom, 5),
            "val_total": round(val_metrics["total_loss"], 5),
            "val_policy": round(val_metrics["policy_loss"], 5),
            "val_kl": round(val_metrics["kl_loss"], 5),
            "val_ce": round(val_metrics["ce_loss"], 5),
            "val_value": round(val_metrics["value_loss"], 5),
            "val_teacher_mse": round(val_metrics["val_teacher_mse"], 5),
            "val_z_mse": round(val_metrics["val_z_mse"], 5),
            "val_policy_acc_multi": round(val_metrics["policy_acc_multi"], 4),
            "val_teacher_top1_agree": round(val_metrics["teacher_top1_agree"], 4),
            "epoch_s": round(ep_s, 3),
            "peak_vram_mb": round(peak_mb, 2),
        }
        history.append(rec)
        if not quiet:
            print(
                f"[epoch {epoch:02d}/{epochs:02d}] "
                f"tr={rec['train_total']:.4f} (kl={rec['train_kl']:.4f}, ce={rec['train_ce']:.4f}, val={rec['train_value']:.4f}) | "
                f"va={rec['val_total']:.4f} (kl={rec['val_kl']:.4f}, ce={rec['val_ce']:.4f}, val={rec['val_value']:.4f}, "
                f"acc={rec['val_policy_acc_multi']:.3f}, agree={rec['val_teacher_top1_agree']:.3f}) | "
                f"t={ep_s:.2f}s vram={peak_mb:.1f}MB",
                flush=True,
            )

        save_checkpoint(latest_ckpt, student, optimizer, scaler, epoch, best_val_loss, student_cfg, history)
        if val_metrics["total_loss"] < best_val_loss:
            best_val_loss = val_metrics["total_loss"]
            epochs_no_improve = 0
            save_checkpoint(best_ckpt, student, optimizer, scaler, epoch, best_val_loss, student_cfg, history)
        else:
            epochs_no_improve += 1
            if patience > 0 and epochs_no_improve >= patience:
                aborted_reason = (
                    f"early_stop (no val_loss gain for {epochs_no_improve} epochs, best={best_val_loss:.5f})"
                )
                if not quiet:
                    print(f"[early-stop] {aborted_reason}", flush=True)
                break

    total_s = time.monotonic() - t_start
    peak_vram_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if use_cuda else 0.0

    if best_ckpt.exists():
        best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
        student.load_state_dict(best_state["model_state"])

    onnx_info = export_and_verify_onnx(
        student,
        onnx_path,
        device,
        logit_tol=onnx_tol,
        logit_rtol=onnx_rtol,
        value_tol=value_tol,
    )
    if not quiet:
        print(f"[onnx] {json.dumps(onnx_info, ensure_ascii=False)}", flush=True)

    summary = {
        "device": str(device),
        "device_name": device_name,
        "torch_version": torch.__version__,
        "teacher_pt": str(teacher_pt),
        "teacher_config": teacher_cfg,
        "teacher_params": teacher_params,
        "student_preset": student_preset,
        "student_config": student_cfg,
        "student_params": student_params,
        "compression_ratio": round(compression_ratio, 4),
        "temperature": temperature,
        "alpha_policy": alpha_policy,
        "alpha_value": alpha_value,
        "value_weight": value_weight,
        "amp": bool(use_amp),
        "dataset": ds_stats,
        "train_samples": int(train_idx.size),
        "val_samples": int(val_idx.size),
        "epochs_completed": len(history),
        "best_val_loss": round(best_val_loss, 6),
        "total_train_s": round(total_s, 3),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "aborted_reason": aborted_reason,
        "history": history,
        "onnx": onnx_info,
    }
    summary_path = out_dir / "distill_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if not quiet:
        print(f"[done] distill summary saved to {summary_path}", flush=True)
    return summary


def _make_synthetic_csr_shard(path: Path, n_samples: int = 48, n_matches: int = 8, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((n_samples, GLOBAL_DIM_V2)).astype(np.float32)
    ent_counts = rng.integers(2, 7, size=n_samples)
    act_counts = rng.integers(2, 6, size=n_samples)
    hist_counts = rng.integers(0, 5, size=n_samples)

    eo = np.zeros(n_samples + 1, dtype=np.int64)
    ao = np.zeros(n_samples + 1, dtype=np.int64)
    ho = np.zeros(n_samples + 1, dtype=np.int64)
    eo[1:] = np.cumsum(ent_counts)
    ao[1:] = np.cumsum(act_counts)
    ho[1:] = np.cumsum(hist_counts)

    e = rng.standard_normal((int(eo[-1]), ENTITY_DIM)).astype(np.float32)
    a = rng.standard_normal((int(ao[-1]), ACTION_DIM)).astype(np.float32)
    h = (
        rng.standard_normal((int(ho[-1]), HISTORY_DIM)).astype(np.float32)
        if int(ho[-1]) > 0
        else np.zeros((0, HISTORY_DIM), dtype=np.float32)
    )
    aidx = np.array([int(rng.integers(0, int(c))) for c in act_counts], dtype=np.int64)
    mids = np.array([(i % n_matches) + 1 for i in range(n_samples)], dtype=np.uint64)
    # Pure terminal +1/-1 outcome discounted by gamma=0.995^step
    match_sign = {m: (1.0 if (m % 2 == 0) else -1.0) for m in range(1, n_matches + 1)}
    z = np.array([match_sign[int(m)] * (0.995 ** (i // n_matches)) for i, m in enumerate(mids)], dtype=np.float32)

    np.savez(
        path,
        globals=g,
        entities=e,
        entity_offsets=eo,
        actions=a,
        action_offsets=ao,
        histories=h,
        history_offsets=ho,
        action_idx=aidx,
        z=z,
        match_id=mids,
    )


def run_self_test() -> int:
    """Pure-CPU synthetic distillation + ONNX export smoke check (<5s, never touches CUDA)."""
    t0 = time.monotonic()
    # 1. Verify canonical student presets fall inside the 0.3M-0.8M target envelope
    teacher_4m_params = sum(p.numel() for p in YgoEntityPolicyValueNet(**build_model_config("teacher_4m")).parameters())
    compact_params = sum(p.numel() for p in YgoEntityPolicyValueNet(**build_model_config("compact")).parameters())
    medium_params = sum(p.numel() for p in YgoEntityPolicyValueNet(**build_model_config("medium")).parameters())
    assert 200_000 <= compact_params <= 450_000, f"compact params out of expected range: {compact_params}"
    assert 500_000 <= medium_params <= 850_000, f"medium params out of expected range: {medium_params}"
    assert compact_params < medium_params < teacher_4m_params

    # 2. Run 1-epoch CPU distillation on tiny synthetic shard + tiny teacher/student + ONNX parity gate
    with tempfile.TemporaryDirectory(prefix="ygo_distill_selftest_") as tmp:
        tmp_dir = Path(tmp)
        shard_path = tmp_dir / "synth_01.csr.npz"
        _make_synthetic_csr_shard(shard_path, n_samples=48, n_matches=8, seed=2026)

        teacher_cfg = {
            "global_dim": GLOBAL_DIM_V2,
            "entity_dim": ENTITY_DIM,
            "action_dim": ACTION_DIM,
            "d_model": 48,
            "nhead": 4,
            "d_ff": 96,
            "num_layers": 1,
            "dropout": 0.0,
            "use_history": True,
            "history_dim": HISTORY_DIM,
            "history_num_layers": 1,
            "history_d_ff": 64,
        }
        student_cfg = {
            "global_dim": GLOBAL_DIM_V2,
            "entity_dim": ENTITY_DIM,
            "action_dim": ACTION_DIM,
            "d_model": 32,
            "nhead": 4,
            "d_ff": 64,
            "num_layers": 1,
            "dropout": 0.0,
            "use_history": True,
            "history_dim": HISTORY_DIM,
            "history_num_layers": 1,
            "history_d_ff": 48,
        }
        torch.manual_seed(2026)
        teacher_mod = YgoEntityPolicyValueNet(**teacher_cfg)
        teacher_pt = tmp_dir / "teacher_tiny.pt"
        torch.save({"model_state": teacher_mod.state_dict(), "config": teacher_cfg}, teacher_pt)

        out_dir = tmp_dir / "out"
        summary = run_distillation(
            teacher_pt=teacher_pt,
            shard_paths=[shard_path],
            out_dir=out_dir,
            onnx_name="student_selftest.onnx",
            student_preset="compact",
            student_cfg_override=student_cfg,
            epochs=1,
            batch_size=16,
            lr=1e-3,
            temperature=2.0,
            alpha_policy=0.7,
            alpha_value=0.5,
            device_str="cpu",
            amp=False,
            seed=2026,
            quiet=True,
        )
        assert summary["device"] == "cpu"
        assert summary["epochs_completed"] == 1
        assert math.isfinite(float(summary["best_val_loss"]))
        assert summary["onnx"]["passed"] is True
        assert (out_dir / "best.pt").is_file()
        assert (out_dir / "student_selftest.onnx").is_file()
        assert (out_dir / "distill_summary.json").is_file()

    elapsed = time.monotonic() - t0
    print(
        f"[self-test] PASS in {elapsed:.2f}s | device=cpu | "
        f"presets: compact={compact_params/1e6:.3f}M, medium={medium_params/1e6:.3f}M, teacher_4m={teacher_4m_params/1e6:.3f}M | "
        f"onnx_err={summary['onnx']['max_abs_err']:.2e} (passed={summary['onnx']['passed']})",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="M12 offline distillation from teacher_4m to compact/medium student.")
    parser.add_argument("--self-test", action="store_true", help="Run fast pure-CPU synthetic self-test (<5s)")
    parser.add_argument("--teacher-pt", type=str, default="", help="Path to teacher checkpoint (.pt)")
    parser.add_argument("--teacher-preset", type=str, default="teacher_4m", choices=list(ARCH_PRESET_CHOICES))
    parser.add_argument("--csr-shards", nargs="+", default=[], help="CSR .npz shards (files, dirs, globs, comma-separated)")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--student-preset", type=str, default="compact", choices=list(ARCH_PRESET_CHOICES))
    parser.add_argument("--out-dir", type=str, default="data/distill/student_compact")
    parser.add_argument("--onnx-name", type=str, default="student.onnx")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--temperature", type=float, default=2.0, help="Softmax temperature T for policy KL")
    parser.add_argument("--alpha-policy", type=float, default=0.7, help="Weight of KL vs hard-action CE in [0,1]")
    parser.add_argument("--alpha-value", type=float, default=0.5, help="Weight of teacher v_T vs true terminal z in [0,1]")
    parser.add_argument("--value-weight", type=float, default=1.0, help="Relative weight of value loss vs policy loss")
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--max-minutes", type=float, default=30.0)
    parser.add_argument("--onnx-tol", type=float, default=5e-4, help="Max allowed abs error (atol) for ONNX policy logits")
    parser.add_argument("--onnx-rtol", type=float, default=1e-3, help="Max allowed rel error (rtol) for ONNX policy logits")
    parser.add_argument("--value-tol", type=float, default=1e-4, help="Max allowed abs error for ONNX value head")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--amp", action="store_true", help="Enable CUDA AMP when running on CUDA")
    parser.add_argument("--seed", type=int, default=20261260)
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.teacher_pt:
        parser.error("--teacher-pt is required unless --self-test is specified.")
    if not args.csr_shards:
        parser.error("--csr-shards is required unless --self-test is specified.")
    if not (0.0 <= args.alpha_policy <= 1.0):
        parser.error("--alpha-policy must be in [0.0, 1.0].")
    if not (0.0 <= args.alpha_value <= 1.0):
        parser.error("--alpha-value must be in [0.0, 1.0].")
    if args.temperature <= 0.0:
        parser.error("--temperature must be > 0.")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1.")

    shard_paths = resolve_csr_shards(args.csr_shards)
    run_distillation(
        teacher_pt=Path(args.teacher_pt),
        shard_paths=shard_paths,
        out_dir=Path(args.out_dir),
        onnx_name=args.onnx_name,
        teacher_preset=args.teacher_preset,
        student_preset=args.student_preset,
        max_samples=args.max_samples,
        val_ratio=args.val_ratio,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        temperature=args.temperature,
        alpha_policy=args.alpha_policy,
        alpha_value=args.alpha_value,
        value_weight=args.value_weight,
        patience=args.patience,
        max_minutes=args.max_minutes,
        onnx_tol=args.onnx_tol,
        onnx_rtol=args.onnx_rtol,
        value_tol=args.value_tol,
        device_str=args.device,
        amp=args.amp,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
