#!/usr/bin/env python3
"""Bi-directional champion relay bundle manager for ygo-duel-ai (M11).

Transfers only compact champion artifacts between local offline runs and Colab Pro:
  - models/champion.pt
  - models/champion.onnx
  - metrics.csv (if present)
  - state.json (if present)
  - relay_manifest.json

Pure Python standard library (zero external dependencies).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Tuple

SCHEMA_VERSION = 1
VALID_SOURCES = ("local", "colab")
REQUIRED_ARCHIVE_MEMBERS = (
    "relay_manifest.json",
    "models/champion.pt",
    "models/champion.onnx",
)


def _iso_now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _backup_timestamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: dict) -> None:
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    _atomic_write_bytes(path, raw)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=f".{dst.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with src.open("rb") as fin, os.fdopen(fd, "wb") as fout:
            shutil.copyfileobj(fin, fout, length=1024 * 1024)
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _safe_load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_zip_member(name: str) -> str:
    """Reject Zip-Slip paths (absolute paths, drive letters, backslashes, '..')."""
    if not name or "\x00" in name:
        raise ValueError(f"Unsafe archive member name: {name!r}")
    if "\\" in name or name.startswith("/"):
        raise ValueError(f"Unsafe archive path (backslash or absolute): {name!r}")
    if len(name) >= 2 and name[1] == ":":
        raise ValueError(f"Unsafe archive path (drive letter): {name!r}")
    posix = PurePosixPath(name)
    if posix.is_absolute():
        raise ValueError(f"Unsafe absolute archive path: {name!r}")
    if ".." in posix.parts:
        raise ValueError(f"Unsafe archive path traversal detected: {name!r}")
    return posix.as_posix()


def _safe_extract_zip(bundle_path: Path, stage_dir: Path) -> List[str]:
    stage_resolved = stage_dir.resolve()
    extracted: List[str] = []
    with zipfile.ZipFile(bundle_path, mode="r") as zf:
        for info in zf.infolist():
            norm_name = _validate_zip_member(info.filename)
            if info.is_dir():
                target_dir = (stage_dir / norm_name).resolve()
                if target_dir != stage_resolved and not target_dir.is_relative_to(stage_resolved):
                    raise ValueError(f"Zip-Slip directory escape blocked: {info.filename!r}")
                target_dir.mkdir(parents=True, exist_ok=True)
                continue
            target_path = (stage_dir / norm_name).resolve()
            if not target_path.is_relative_to(stage_resolved):
                raise ValueError(f"Zip-Slip file escape blocked: {info.filename!r}")
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, mode="r") as src, target_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            extracted.append(norm_name)
    return extracted


def _read_csv_rows(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    if not path.exists():
        return [], []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = [dict(r) for r in reader]
    return fields, rows


def _merge_relay_history(history_path: Path, incoming_metrics: Path, source: str) -> int:
    """Incrementally merge incoming metrics.csv into relay_history.csv with dedup."""
    if not incoming_metrics.exists():
        return 0
    existing_fields, existing_rows = _read_csv_rows(history_path)
    new_fields, new_rows = _read_csv_rows(incoming_metrics)
    if not new_rows:
        return 0

    fieldnames: List[str] = ["relay_source"]
    for col in existing_fields + new_fields:
        if col and col not in fieldnames:
            fieldnames.append(col)

    seen = set()
    merged: List[Dict[str, str]] = []

    def _row_key(row: Dict[str, str]) -> Tuple[str, str, str]:
        return (
            str(row.get("relay_source", "")).strip(),
            str(row.get("timestamp", "")).strip(),
            str(row.get("iter", "")).strip(),
        )

    for r in existing_rows:
        norm = {k: str(r.get(k, "") or "") for k in fieldnames}
        key = _row_key(norm)
        if key not in seen:
            seen.add(key)
            merged.append(norm)

    added = 0
    for r in new_rows:
        norm = {k: str(r.get(k, "") or "") for k in fieldnames}
        norm["relay_source"] = source
        key = _row_key(norm)
        if key not in seen:
            seen.add(key)
            merged.append(norm)
            added += 1

    # Write atomically using UTF-8 no BOM and LF newlines
    history_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(history_path.parent), prefix=".relay_history.", suffix=".csv.tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(merged)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, history_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return added


def _create_backup_dir(models_dir: Path) -> Path:
    base = models_dir / f"relay_backup_{_backup_timestamp()}"
    if not base.exists():
        base.mkdir(parents=True, exist_ok=True)
        return base
    for seq in range(1, 1000):
        cand = models_dir / f"relay_backup_{_backup_timestamp()}_{seq:02d}"
        if not cand.exists():
            cand.mkdir(parents=True, exist_ok=True)
            return cand
    raise RuntimeError(f"Could not allocate unique backup directory under {models_dir}")


def _filter_existing_pool_entries(work_dir: Path, raw_pool: object) -> List[str]:
    if not isinstance(raw_pool, list):
        return []
    kept: List[str] = []
    for item in raw_pool:
        if not isinstance(item, str) or not item.strip():
            continue
        p = Path(item)
        cand = p if p.is_absolute() else (work_dir / p)
        if cand.exists():
            kept.append(item)
    return kept


def export_bundle(work_dir: Path, out_path: Path, source: str) -> dict:
    if source not in VALID_SOURCES:
        raise ValueError(f"Invalid source {source!r}; expected one of {VALID_SOURCES}")
    models_dir = work_dir / "models"
    champion_pt = models_dir / "champion.pt"
    champion_onnx = models_dir / "champion.onnx"
    if not champion_pt.is_file():
        raise FileNotFoundError(f"Missing champion checkpoint: {champion_pt}")
    if not champion_onnx.is_file():
        raise FileNotFoundError(f"Missing champion ONNX model: {champion_onnx}")

    state_path = work_dir / "state.json"
    metrics_path = work_dir / "metrics.csv"
    state = _safe_load_json(state_path)

    pt_sha256 = _sha256_file(champion_pt)
    onnx_sha256 = _sha256_file(champion_onnx)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "source": source,
        "exported_at": _iso_now(),
        "iter": int(state.get("iter", 0)),
        "champion_iter": int(state.get("champion_iter", 0)),
        "total_games": int(state.get("total_games", 0)),
        "best_heuristic_wr": float(state.get("best_heuristic_wr", 0.0)),
        "pt_sha256": pt_sha256,
        "onnx_sha256": onnx_sha256,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), prefix=".relay_", suffix=".zip.tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, mode="w") as zf:
            # Store large binary weights without re-compressing for fast I/O
            zf.write(champion_pt, arcname="models/champion.pt", compress_type=zipfile.ZIP_STORED)
            zf.write(champion_onnx, arcname="models/champion.onnx", compress_type=zipfile.ZIP_STORED)
            if metrics_path.is_file():
                zf.write(metrics_path, arcname="metrics.csv", compress_type=zipfile.ZIP_DEFLATED)
            if state_path.is_file():
                zf.write(state_path, arcname="state.json", compress_type=zipfile.ZIP_DEFLATED)
            zf.writestr(
                "relay_manifest.json",
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                compress_type=zipfile.ZIP_DEFLATED,
            )
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(
        f"[relay export] OK -> {out_path.as_posix()} ({size_mb:.2f} MB) | "
        f"source={source} iter={manifest['iter']} champ_iter={manifest['champion_iter']} "
        f"total_games={manifest['total_games']} best_heur_wr={manifest['best_heuristic_wr']:.4f} "
        f"pt={pt_sha256[:12]} onnx={onnx_sha256[:12]}"
    )
    return manifest


def import_bundle(bundle_path: Path, work_dir: Path, force: bool = False) -> Tuple[int, str]:
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Relay bundle not found: {bundle_path}")
    if not zipfile.is_zipfile(bundle_path):
        raise ValueError(f"Not a valid zip archive: {bundle_path}")

    work_dir.mkdir(parents=True, exist_ok=True)
    models_dir = work_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    state_path = work_dir / "state.json"
    history_path = work_dir / "relay_history.csv"
    dst_pt = models_dir / "champion.pt"
    dst_onnx = models_dir / "champion.onnx"

    with tempfile.TemporaryDirectory(prefix="ygo_relay_stage_") as tmp_dir_str:
        stage_dir = Path(tmp_dir_str)
        extracted = _safe_extract_zip(bundle_path, stage_dir)
        extracted_set = set(extracted)
        missing = [m for m in REQUIRED_ARCHIVE_MEMBERS if m not in extracted_set]
        if missing:
            raise ValueError(f"Relay bundle missing required members: {missing}")

        manifest = json.loads((stage_dir / "relay_manifest.json").read_text(encoding="utf-8"))
        for req_key in ("source", "pt_sha256", "onnx_sha256"):
            if req_key not in manifest:
                raise ValueError(f"relay_manifest.json missing field: {req_key}")

        stage_pt = stage_dir / "models" / "champion.pt"
        stage_onnx = stage_dir / "models" / "champion.onnx"
        actual_pt_sha = _sha256_file(stage_pt)
        actual_onnx_sha = _sha256_file(stage_onnx)
        expected_pt_sha = str(manifest["pt_sha256"]).lower()
        expected_onnx_sha = str(manifest["onnx_sha256"]).lower()

        if actual_pt_sha != expected_pt_sha:
            raise ValueError(
                f"champion.pt sha256 mismatch: expected={expected_pt_sha} actual={actual_pt_sha}"
            )
        if actual_onnx_sha != expected_onnx_sha:
            raise ValueError(
                f"champion.onnx sha256 mismatch: expected={expected_onnx_sha} actual={actual_onnx_sha}"
            )

        incoming_source = str(manifest.get("source", "unknown"))
        incoming_iter = int(manifest.get("iter", 0))
        incoming_champ_iter = int(manifest.get("champion_iter", 0))
        incoming_total_games = int(manifest.get("total_games", 0))
        incoming_best_heur = float(manifest.get("best_heuristic_wr", 0.0))

        # Idempotent skip if target already holds the exact same champion.pt (and champion.onnx matches)
        if not force and dst_pt.is_file():
            cur_pt_sha = _sha256_file(dst_pt)
            cur_onnx_ok = dst_onnx.is_file() and (_sha256_file(dst_onnx) == actual_onnx_sha)
            if cur_pt_sha == actual_pt_sha and cur_onnx_ok:
                msg = (
                    f"[relay import] 已是最新冠军，跳过导入 "
                    f"(pt={cur_pt_sha[:12]}, source={incoming_source}, total_games={incoming_total_games})"
                )
                print(msg)
                return 0, "skipped_same"
            if cur_pt_sha == actual_pt_sha and not cur_onnx_ok:
                print("[relay import] champion.pt 已相同但 champion.onnx 缺失/不一致，继续同步补齐。")

        # Anti-regression guard: reject older bundle unless --force
        cur_state = _safe_load_json(state_path)
        cur_total_games = int(cur_state.get("total_games", 0)) if cur_state else 0
        if not force and cur_state and cur_total_games > incoming_total_games:
            err_msg = (
                f"[relay import] 拒绝覆盖：目标目录进度更新 "
                f"(target total_games={cur_total_games} > bundle total_games={incoming_total_games}, "
                f"source={incoming_source})。如确需回退请显式传入 --force。"
            )
            print(err_msg, file=sys.stderr)
            return 2, "rejected_older"

        # Backup existing champion weights (and state.json) before replacing
        backup_dir: Optional[Path] = None
        if dst_pt.is_file() or dst_onnx.is_file():
            backup_dir = _create_backup_dir(models_dir)
            if dst_pt.is_file():
                _atomic_copy_file(dst_pt, backup_dir / "champion.pt")
            if dst_onnx.is_file():
                _atomic_copy_file(dst_onnx, backup_dir / "champion.onnx")
            if state_path.is_file():
                _atomic_copy_file(state_path, backup_dir / "state.json")

        # Atomically replace champion weights
        _atomic_copy_file(stage_pt, dst_pt)
        _atomic_copy_file(stage_onnx, dst_onnx)

        # Merge metrics.csv into relay_history.csv (dedup by relay_source, timestamp, iter)
        incoming_metrics = stage_dir / "metrics.csv"
        added_rows = _merge_relay_history(history_path, incoming_metrics, incoming_source)

        # Merge/refresh state.json so run_selfplay_loop.py --resume works cleanly
        incoming_state = _safe_load_json(stage_dir / "state.json")
        now_iso = _iso_now()
        new_state = dict(cur_state) if cur_state else {}

        # Preserve only pool entries that actually exist on disk under target work_dir
        new_state["pool"] = _filter_existing_pool_entries(work_dir, new_state.get("pool", []))
        if not isinstance(new_state.get("pfsp_stats"), dict):
            inc_pfsp = incoming_state.get("pfsp_stats", {})
            new_state["pfsp_stats"] = dict(inc_pfsp) if isinstance(inc_pfsp, dict) else {}

        new_state["iter"] = incoming_iter
        new_state["champion_iter"] = incoming_champ_iter
        new_state["total_games"] = incoming_total_games
        new_state["best_heuristic_wr"] = round(incoming_best_heur, 6)
        if "total_elapsed_sec" in incoming_state:
            new_state["total_elapsed_sec"] = round(
                max(float(new_state.get("total_elapsed_sec", 0.0)), float(incoming_state.get("total_elapsed_sec", 0.0)))
                if not force
                else float(incoming_state.get("total_elapsed_sec", 0.0)),
                2,
            )
        else:
            new_state.setdefault("total_elapsed_sec", 0.0)
        new_state.setdefault("created_at", str(incoming_state.get("created_at", now_iso)))
        new_state["updated_at"] = now_iso
        new_state["champion_pt"] = "models/champion.pt"
        new_state["champion_onnx"] = "models/champion.onnx"
        new_state["last_relay_import"] = {
            "source": incoming_source,
            "exported_at": str(manifest.get("exported_at", "")),
            "imported_at": now_iso,
            "bundle": bundle_path.name,
            "iter": incoming_iter,
            "champion_iter": incoming_champ_iter,
            "total_games": incoming_total_games,
            "best_heuristic_wr": round(incoming_best_heur, 6),
            "pt_sha256": actual_pt_sha,
            "onnx_sha256": actual_onnx_sha,
            "forced": bool(force),
        }
        _atomic_write_json(state_path, new_state)

        backup_info = backup_dir.relative_to(work_dir).as_posix() if backup_dir else "none"
        msg = (
            f"[relay import] OK <- {bundle_path.as_posix()} | source={incoming_source} "
            f"iter={incoming_iter} champ_iter={incoming_champ_iter} total_games={incoming_total_games} "
            f"best_heur_wr={incoming_best_heur:.4f} pt={actual_pt_sha[:12]} onnx={actual_onnx_sha[:12]} "
            f"history_added={added_rows} backup={backup_info}"
        )
        print(msg)
        return 0, "imported"


def show_status(work_dir: Path, recent: int = 5) -> dict:
    models_dir = work_dir / "models"
    champion_pt = models_dir / "champion.pt"
    champion_onnx = models_dir / "champion.onnx"
    state = _safe_load_json(work_dir / "state.json")
    last_import = state.get("last_relay_import", {}) if isinstance(state.get("last_relay_import"), dict) else {}
    backups = sorted(p for p in models_dir.glob("relay_backup_*") if p.is_dir()) if models_dir.exists() else []

    pt_sha = _sha256_file(champion_pt) if champion_pt.is_file() else ""
    onnx_sha = _sha256_file(champion_onnx) if champion_onnx.is_file() else ""
    pt_mb = (champion_pt.stat().st_size / (1024.0 * 1024.0)) if champion_pt.is_file() else 0.0
    onnx_mb = (champion_onnx.stat().st_size / (1024.0 * 1024.0)) if champion_onnx.is_file() else 0.0
    source_label = str(last_import.get("source", "local (unimported)"))

    print(f"=== Relay Status: {work_dir.as_posix()} ===")
    print(f"champion.pt   : {pt_sha if pt_sha else 'MISSING'}" + (f" ({pt_mb:.2f} MB)" if pt_sha else ""))
    print(f"champion.onnx : {onnx_sha if onnx_sha else 'MISSING'}" + (f" ({onnx_mb:.2f} MB)" if onnx_sha else ""))
    print(f"source        : {source_label}")
    print(
        f"progress      : iter={state.get('iter', 0)} champion_iter={state.get('champion_iter', 0)} "
        f"total_games={state.get('total_games', 0)} best_heuristic_wr={float(state.get('best_heuristic_wr', 0.0)):.4f}"
    )
    print(f"backups       : {len(backups)}")
    if last_import:
        print(
            f"last_import   : {last_import.get('imported_at', '')} from {last_import.get('source', '')} "
            f"(bundle={last_import.get('bundle', '')}, forced={last_import.get('forced', False)})"
        )

    metrics_path = work_dir / "metrics.csv"
    history_path = work_dir / "relay_history.csv"
    src_csv = history_path if history_path.is_file() else metrics_path
    recent_rows: List[Dict[str, str]] = []
    if src_csv.is_file():
        _, rows = _read_csv_rows(src_csv)
        recent_rows = rows[-max(1, recent) :]
        print(f"recent ({src_csv.name}, last {len(recent_rows)}):")
        for r in recent_rows:
            src_col = f" src={r.get('relay_source')}" if "relay_source" in r else ""
            print(
                f"  iter={r.get('iter', '')}{src_col} games={r.get('total_games', '')} "
                f"loss={r.get('best_val_loss', '')} acc={r.get('val_acc', '')} "
                f"vs_champ={r.get('vs_champ_wr', '')} vs_heur={r.get('vs_heur_wr', '')} "
                f"holdout={r.get('holdout_heur_wr', '')} promoted={r.get('promoted', '')}"
            )
    else:
        print("recent        : (no metrics.csv or relay_history.csv)")

    return {
        "pt_sha256": pt_sha,
        "onnx_sha256": onnx_sha,
        "source": source_label,
        "iter": int(state.get("iter", 0)) if state else 0,
        "champion_iter": int(state.get("champion_iter", 0)) if state else 0,
        "total_games": int(state.get("total_games", 0)) if state else 0,
        "best_heuristic_wr": float(state.get("best_heuristic_wr", 0.0)) if state else 0.0,
        "backups": len(backups),
        "recent_count": len(recent_rows),
    }


def _write_dummy_run(
    work_dir: Path,
    pt_bytes: bytes,
    onnx_bytes: bytes,
    iter_idx: int,
    champ_iter: int,
    total_games: int,
    best_heur_wr: float,
    metrics_rows: List[Dict[str, str]],
) -> None:
    models_dir = work_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "champion.pt").write_bytes(pt_bytes)
    (models_dir / "champion.onnx").write_bytes(onnx_bytes)
    state = {
        "iter": iter_idx,
        "champion_iter": champ_iter,
        "best_heuristic_wr": best_heur_wr,
        "pool": ["models/pool/nonexistent_old_champ.onnx"],
        "pfsp_stats": {"ir_heuristic": {"wins": 5.0, "games": 10}},
        "total_games": total_games,
        "total_elapsed_sec": 123.4,
        "created_at": "2026-12-24T10:00:00+08:00",
        "updated_at": "2026-12-24T11:00:00+08:00",
    }
    _atomic_write_json(work_dir / "state.json", state)
    fields = [
        "iter",
        "timestamp",
        "games_collected",
        "total_games",
        "best_val_loss",
        "val_acc",
        "vs_champ_wr",
        "vs_heur_wr",
        "holdout_heur_wr",
        "promoted",
    ]
    with (work_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(metrics_rows)


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="ygo_relay_selftest_") as td:
        root = Path(td)
        src_new = root / "src_new"
        src_old = root / "src_old"
        dst = root / "dst"
        bundle_new = root / "relay_new.zip"
        bundle_old = root / "relay_old.zip"
        bundle_dup = root / "relay_dup.zip"
        bundle_bad_sha = root / "relay_bad_sha.zip"
        bundle_zipslip = root / "relay_zipslip.zip"

        rows_new = [
            {
                "iter": "1",
                "timestamp": "2026-12-24T10:05:00+08:00",
                "games_collected": "120",
                "total_games": "120",
                "best_val_loss": "0.85",
                "val_acc": "0.78",
                "vs_champ_wr": "0.55",
                "vs_heur_wr": "0.52",
                "holdout_heur_wr": "0.50",
                "promoted": "1",
            },
            {
                "iter": "2",
                "timestamp": "2026-12-24T10:15:00+08:00",
                "games_collected": "120",
                "total_games": "240",
                "best_val_loss": "0.81",
                "val_acc": "0.80",
                "vs_champ_wr": "0.58",
                "vs_heur_wr": "0.60",
                "holdout_heur_wr": "0.56",
                "promoted": "1",
            },
        ]
        _write_dummy_run(src_new, b"PT_V2_WEIGHTS" * 16, b"ONNX_V2_MODEL" * 16, 2, 2, 240, 0.60, rows_new)

        # 1. Export newer bundle
        manifest_new = export_bundle(src_new, bundle_new, source="colab")
        assert bundle_new.is_file(), "bundle_new not created"
        assert manifest_new["schema_version"] == SCHEMA_VERSION
        assert manifest_new["source"] == "colab"
        assert manifest_new["total_games"] == 240
        assert manifest_new["iter"] == 2
        assert manifest_new["champion_iter"] == 2
        assert abs(manifest_new["best_heuristic_wr"] - 0.60) < 1e-9

        # 2. Import into empty destination
        rc, status = import_bundle(bundle_new, dst, force=False)
        assert rc == 0 and status == "imported", (rc, status)
        assert (dst / "models" / "champion.pt").read_bytes() == b"PT_V2_WEIGHTS" * 16
        assert (dst / "models" / "champion.onnx").read_bytes() == b"ONNX_V2_MODEL" * 16
        dst_state = _safe_load_json(dst / "state.json")
        assert dst_state["total_games"] == 240
        assert dst_state["champion_pt"] == "models/champion.pt"
        assert dst_state["champion_onnx"] == "models/champion.onnx"
        assert dst_state["last_relay_import"]["source"] == "colab"
        assert dst_state["pool"] == [], "nonexistent pool entry should be pruned"

        # 3. Re-import same bundle -> idempotent skip
        rc, status = import_bundle(bundle_new, dst, force=False)
        assert rc == 0 and status == "skipped_same", (rc, status)
        backups_after_skip = list((dst / "models").glob("relay_backup_*"))
        assert len(backups_after_skip) == 0, f"unexpected backup on skip: {backups_after_skip}"

        # 4. Anti-regression guard: older bundle rejected without --force
        rows_old = [
            {
                "iter": "1",
                "timestamp": "2026-12-24T09:05:00+08:00",
                "games_collected": "100",
                "total_games": "100",
                "best_val_loss": "0.91",
                "val_acc": "0.74",
                "vs_champ_wr": "0.50",
                "vs_heur_wr": "0.45",
                "holdout_heur_wr": "0.42",
                "promoted": "0",
            },
        ]
        _write_dummy_run(src_old, b"PT_V1_OLD" * 16, b"ONNX_V1_OLD" * 16, 1, 1, 100, 0.45, rows_old)
        export_bundle(src_old, bundle_old, source="local")
        rc, status = import_bundle(bundle_old, dst, force=False)
        assert rc != 0 and status == "rejected_older", (rc, status)
        assert (dst / "models" / "champion.pt").read_bytes() == b"PT_V2_WEIGHTS" * 16

        # 5. Force import older bundle -> succeeds with backup + history merge
        rc, status = import_bundle(bundle_old, dst, force=True)
        assert rc == 0 and status == "imported", (rc, status)
        assert (dst / "models" / "champion.pt").read_bytes() == b"PT_V1_OLD" * 16
        backups_after_force = [p for p in (dst / "models").glob("relay_backup_*") if p.is_dir()]
        assert len(backups_after_force) == 1, f"expected 1 backup, got {backups_after_force}"
        assert (backups_after_force[0] / "champion.pt").read_bytes() == b"PT_V2_WEIGHTS" * 16

        # 6. Merge & deduplicate relay_history.csv
        rows_dup = rows_new + [
            {
                "iter": "3",
                "timestamp": "2026-12-24T12:00:00+08:00",
                "games_collected": "120",
                "total_games": "360",
                "best_val_loss": "0.78",
                "val_acc": "0.82",
                "vs_champ_wr": "0.62",
                "vs_heur_wr": "0.63",
                "holdout_heur_wr": "0.59",
                "promoted": "1",
            },
        ]
        src_dup = root / "src_dup"
        _write_dummy_run(src_dup, b"PT_V3_LATEST" * 16, b"ONNX_V3_LATEST" * 16, 3, 3, 360, 0.63, rows_dup)
        export_bundle(src_dup, bundle_dup, source="colab")
        rc, status = import_bundle(bundle_dup, dst, force=False)
        assert rc == 0 and status == "imported", (rc, status)
        h_fields, h_rows = _read_csv_rows(dst / "relay_history.csv")
        assert "relay_source" in h_fields
        # 2 (colab iter 1,2) + 1 (local iter 1) + 1 (colab iter 3) = 4 unique rows
        assert len(h_rows) == 4, f"expected 4 deduped rows, got {len(h_rows)}: {h_rows}"

        # 7. SHA256 tamper check
        with zipfile.ZipFile(bundle_dup, "r") as zin, zipfile.ZipFile(bundle_bad_sha, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "models/champion.pt":
                    data = b"CORRUPTED_BYTES" + data[15:]
                zout.writestr(item, data)
        try:
            import_bundle(bundle_bad_sha, root / "dst_bad_sha", force=True)
            raise AssertionError("tampered sha256 bundle should have failed")
        except ValueError as exc:
            assert "sha256 mismatch" in str(exc)

        # 8. Zip-Slip protection check
        with zipfile.ZipFile(bundle_zipslip, "w") as zout:
            zout.writestr("../evil.txt", "pwned")
            zout.writestr("relay_manifest.json", json.dumps(manifest_new))
            zout.writestr("models/champion.pt", b"x")
            zout.writestr("models/champion.onnx", b"y")
        try:
            import_bundle(bundle_zipslip, root / "dst_zipslip", force=True)
            raise AssertionError("zip-slip bundle should have failed")
        except ValueError as exc:
            assert "traversal" in str(exc).lower() or "unsafe" in str(exc).lower()

        # 9. Status output check
        info = show_status(dst)
        assert info["source"] == "colab"
        assert info["total_games"] == 360
        assert info["backups"] == 2
        assert info["recent_count"] == 4

    print("[PASS] relay_sync --self-test passed (export, import, skip, anti-regression, force, backup, dedup, sha256, zip-slip, status)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Bi-directional champion relay bundle tool for ygo-duel-ai.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in end-to-end self-test in temp dir")
    sub = parser.add_subparsers(dest="command")

    p_exp = sub.add_parser("export", help="Export champion weights and metadata into a relay zip bundle")
    p_exp.add_argument("--work-dir", required=True, help="Source training work-dir")
    p_exp.add_argument("--out", required=True, help="Output relay zip path")
    p_exp.add_argument("--source", choices=VALID_SOURCES, default="local", help="Origin tag: local or colab")

    p_imp = sub.add_parser("import", help="Safely import a relay zip bundle into work-dir")
    p_imp.add_argument("--bundle", required=True, help="Input relay zip path")
    p_imp.add_argument("--work-dir", required=True, help="Target training work-dir")
    p_imp.add_argument("--force", action="store_true", help="Allow overwriting even if target has more total_games")

    p_st = sub.add_parser("status", help="Show champion hash, source, progress, backups and recent metrics")
    p_st.add_argument("--work-dir", required=True, help="Training work-dir to inspect")
    p_st.add_argument("--recent", type=int, default=5, help="Number of recent metric rows to print")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.command == "export":
        export_bundle(Path(args.work_dir), Path(args.out), args.source)
        return 0
    if args.command == "import":
        rc, _ = import_bundle(Path(args.bundle), Path(args.work_dir), force=args.force)
        return rc
    if args.command == "status":
        show_status(Path(args.work_dir), recent=args.recent)
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
