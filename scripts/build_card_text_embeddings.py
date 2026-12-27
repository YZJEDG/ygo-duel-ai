#!/usr/bin/env python3
"""Build offline 64-dim L2-normalized float16 card text semantic prior embeddings.

Reads card metadata and effect text (read-only) from:
  - assets/cards.cdb
  - data/cache/expansions/merged_cards.cdb (optional overlay)

Outputs:
  - data/cache/card_text_emb.npz      (card_ids: int32[N], embeddings: float16[N, 64], meta_json: str)
  - data/cache/card_text_emb.bin      (compact binary lookup table for zero-dep C++ ONNX/SHM runtime)
  - data/cache/card_text_emb_pca.npz  (PCA projection params for --incremental DIY updates)

Encoder priority:
  1. Pretrained Chinese/bilingual transformer model (default: BAAI/bge-small-zh-v1.5)
     via --hf-endpoint (default: https://hf-mirror.com) or local HF cache.
  2. Automatic offline fallback: Yu-Gi-Oh mechanic keyword features + char/word
     n-gram TF-IDF + TruncatedSVD (pure NumPy, zero extra dependencies).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import struct
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_CDB = REPO_ROOT / "assets" / "cards.cdb"
DEFAULT_MERGED_CDB = REPO_ROOT / "data" / "cache" / "expansions" / "merged_cards.cdb"
DEFAULT_OUT_NPZ = REPO_ROOT / "data" / "cache" / "card_text_emb.npz"
DEFAULT_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"

BIN_MAGIC = b"YGTE"
BIN_VERSION = 1

# Yu-Gi-Oh bitmask labels (aligned with OCGCore constants)
_TYPE_FLAGS: Sequence[Tuple[int, str]] = (
    (0x1, "怪兽"),
    (0x2, "魔法"),
    (0x4, "陷阱"),
    (0x10, "通常"),
    (0x20, "效果"),
    (0x40, "融合"),
    (0x80, "仪式"),
    (0x200, "灵魂"),
    (0x400, "同盟"),
    (0x800, "二重"),
    (0x1000, "调整"),
    (0x2000, "同调"),
    (0x4000, "衍生物"),
    (0x10000, "速攻"),
    (0x20000, "永续"),
    (0x40000, "装备"),
    (0x80000, "场地"),
    (0x100000, "反击"),
    (0x200000, "反转"),
    (0x400000, "卡通"),
    (0x800000, "超量"),
    (0x1000000, "灵摆"),
    (0x2000000, "特殊召唤"),
    (0x4000000, "连接"),
)

_ATTR_FLAGS: Sequence[Tuple[int, str]] = (
    (0x01, "地"),
    (0x02, "水"),
    (0x04, "炎"),
    (0x08, "风"),
    (0x10, "光"),
    (0x20, "暗"),
    (0x40, "神"),
)

_RACE_FLAGS: Sequence[Tuple[int, str]] = (
    (0x1, "战士"),
    (0x2, "魔法师"),
    (0x4, "天使"),
    (0x8, "恶魔"),
    (0x10, "不死"),
    (0x20, "机械"),
    (0x40, "水"),
    (0x80, "炎"),
    (0x100, "岩石"),
    (0x200, "鸟兽"),
    (0x400, "植物"),
    (0x800, "昆虫"),
    (0x1000, "雷"),
    (0x2000, "龙"),
    (0x4000, "兽"),
    (0x8000, "兽战士"),
    (0x10000, "恐龙"),
    (0x20000, "鱼"),
    (0x40000, "海龙"),
    (0x80000, "爬虫类"),
    (0x100000, "念动力"),
    (0x200000, "幻神兽"),
    (0x400000, "创造神"),
    (0x800000, "幻龙"),
    (0x1000000, "电子界"),
    (0x2000000, "幻想魔"),
)

# High-signal Yu-Gi-Oh mechanic keywords for offline TF-IDF fallback enrichment
_YGO_KEYWORDS: Sequence[str] = (
    "加入手卡",
    "特殊召唤",
    "通常召唤",
    "抽",
    "送去墓地",
    "从卡组",
    "从墓地",
    "从额外卡组",
    "从手卡",
    "除外",
    "破坏",
    "无效",
    "发动无效",
    "效果无效",
    "回到手卡",
    "回到卡组",
    "解放",
    "丢弃",
    "对方回合",
    "一回合一次",
    "取除",
    "超量素材",
    "融合召唤",
    "同调召唤",
    "超量召唤",
    "连接召唤",
    "仪式召唤",
    "灵摆",
    "攻击力",
    "守备力",
    "里侧表示",
    "表侧表示",
    "伤害",
    "基本分",
    "不能",
    "不受",
    "代替",
    "盖放",
    "指示物",
    "装备",
    "连锁",
    "战斗阶段",
    "主要阶段",
    "准备阶段",
    "结束阶段",
    "取对象",
    "不取对象",
)


def _decode_bits(mask: int, table: Sequence[Tuple[int, str]]) -> str:
    return "/".join(label for bit, label in table if mask & bit)


def _format_stat(val: int) -> str:
    return "?" if val == -2 else str(val)


def format_card_text(
    name: str,
    ctype: int,
    attr: int,
    race: int,
    level_raw: int,
    atk: int,
    defense: int,
    desc: str,
) -> str:
    """Assemble standardized description: 卡名 | 卡种/属性/种族/星阶/刻度/攻守 | 效果文本."""
    type_str = _decode_bits(ctype, _TYPE_FLAGS) or "未知"
    meta_parts: List[str] = [type_str]
    is_monster = bool(ctype & 0x1)
    if is_monster:
        attr_str = _decode_bits(attr, _ATTR_FLAGS)
        race_str = _decode_bits(race, _RACE_FLAGS)
        if attr_str:
            meta_parts.append(f"{attr_str}属性")
        if race_str:
            meta_parts.append(f"{race_str}族")
        lvl = level_raw & 0xFF
        if ctype & 0x4000000:
            meta_parts.append(f"Link-{lvl}")
        elif ctype & 0x800000:
            meta_parts.append(f"{lvl}阶")
        else:
            meta_parts.append(f"{lvl}星")
        if ctype & 0x1000000:
            lscale = (level_raw >> 24) & 0xFF
            rscale = (level_raw >> 16) & 0xFF
            meta_parts.append(f"刻度{lscale}/{rscale}")
        if ctype & 0x4000000:
            meta_parts.append(f"ATK {_format_stat(atk)}")
        else:
            meta_parts.append(f"ATK {_format_stat(atk)}/DEF {_format_stat(defense)}")

    clean_name = " ".join((name or "").strip().split())
    clean_desc = " ".join((desc or "").replace("\r", " ").replace("\n", " ").split())
    return f"{clean_name} | {' '.join(meta_parts)} | {clean_desc}"


def load_cards_from_cdbs(cdb_paths: Sequence[Path]) -> Tuple[Dict[int, dict], List[str]]:
    """Read-only merge of card rows from one or more YGOPro SQLite .cdb files."""
    cards: Dict[int, dict] = {}
    used_cdbs: List[str] = []
    for p in cdb_paths:
        if not p.is_file():
            continue
        uri = f"file:{p.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            sql = (
                "SELECT d.id, d.type, d.attribute, d.race, d.level, d.atk, d.def, "
                "COALESCE(t.name, ''), COALESCE(t.desc, '') "
                "FROM datas d LEFT JOIN texts t ON d.id = t.id"
            )
            count = 0
            for row in conn.execute(sql):
                cid = int(row[0])
                if cid <= 0 or cid > 0x7FFFFFFF:
                    continue
                ctype, attr, race, lvl, atk, defense = (int(x) for x in row[1:7])
                name, desc = str(row[7] or ""), str(row[8] or "")
                text = format_card_text(name, ctype, attr, race, lvl, atk, defense, desc)
                cards[cid] = {
                    "id": cid,
                    "name": name.strip(),
                    "type": ctype,
                    "attr": attr,
                    "race": race,
                    "level": lvl,
                    "atk": atk,
                    "def": defense,
                    "desc": desc,
                    "text": text,
                }
                count += 1
            used_cdbs.append(f"{p} ({count})")
        finally:
            conn.close()
    return cards, used_cdbs


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    return x / norms


def _fit_pca(vecs: np.ndarray, out_dim: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Mean-centered exact SVD PCA -> (projected[N, out_dim], mean[D], components[out_dim, D], evr)."""
    x = np.asarray(vecs, dtype=np.float32)
    mean = x.mean(axis=0, keepdims=True)
    xc = x - mean
    # Use covariance eigendecomposition when D <= 2048 (fast & exact)
    n, d = xc.shape
    eff_dim = min(out_dim, d, max(1, n - 1))
    if d <= 2048:
        cov = (xc.T @ xc) / max(1, n - 1)
        evals, evecs = np.linalg.eigh(cov.astype(np.float64))
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        components = evecs[:, order[:eff_dim]].T.astype(np.float32)
        total_var = float(evals.sum())
        evr = float(evals[:eff_dim].sum() / total_var) if total_var > 1e-12 else 0.0
    else:
        _, s, vt = np.linalg.svd(xc, full_matrices=False)
        s2 = s.astype(np.float64) ** 2
        total_var = float(s2.sum())
        components = vt[:eff_dim].astype(np.float32)
        evr = float(s2[:eff_dim].sum() / total_var) if total_var > 1e-12 else 0.0

    proj = xc @ components.T
    if proj.shape[1] < out_dim:
        pad = np.zeros((proj.shape[0], out_dim - proj.shape[1]), dtype=np.float32)
        proj = np.concatenate([proj, pad], axis=1)
        cpad = np.zeros((out_dim - components.shape[0], d), dtype=np.float32)
        components = np.concatenate([components, cpad], axis=0)
    proj = _l2_normalize(proj)
    return proj, mean.squeeze(0).astype(np.float32), components, evr


def _apply_pca(vecs: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    xc = np.asarray(vecs, dtype=np.float32) - mean[None, :]
    proj = xc @ components.T
    return _l2_normalize(proj)


def _encode_with_transformers(
    texts: Sequence[str],
    model_name: str,
    hf_endpoint: str,
    batch_size: int,
    max_length: int,
    device_str: str,
) -> Tuple[np.ndarray, str]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    # Try local cache first (offline-safe & fast), then download via endpoint
    t0 = time.monotonic()
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModel.from_pretrained(model_name, local_files_only=True)
        load_src = "local_cache"
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        load_src = hf_endpoint or "default_hf"

    model.eval().to(device)
    use_amp = device.type == "cuda"
    print(
        f"[emb] loaded {model_name} from {load_src} on {device} "
        f"(load_s={time.monotonic() - t0:.2f}s, n={len(texts)})",
        flush=True,
    )

    is_bge = "bge" in model_name.lower()
    out_chunks: List[np.ndarray] = []
    t_enc = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch_txt = list(texts[i : i + batch_size])
            enc = tokenizer(
                batch_txt,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    res = model(**enc)
            else:
                res = model(**enc)
            hidden = res.last_hidden_state.float()
            if is_bge:
                emb = hidden[:, 0]
            else:
                mask = enc["attention_mask"].unsqueeze(-1).float()
                emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-8)
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            out_chunks.append(emb.cpu().numpy().astype(np.float32))
            if (i // batch_size) % 20 == 0 and i > 0:
                print(
                    f"[emb] progress {i}/{len(texts)} ({time.monotonic() - t_enc:.1f}s)",
                    flush=True,
                )

    vecs = np.concatenate(out_chunks, axis=0)
    print(
        f"[emb] encoded {vecs.shape[0]} cards -> dim={vecs.shape[1]} "
        f"in {time.monotonic() - t_enc:.2f}s",
        flush=True,
    )
    return vecs, f"transformers:{model_name}"


def _hash_bucket(token: str, n_buckets: int) -> Tuple[int, float]:
    h = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(h, "little")
    idx = val % n_buckets
    sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
    return idx, sign


def _tokenize_ygo_ngrams(text: str) -> List[str]:
    clean = re.sub(r"[\s，。、；：！？「」『』（）\(\)\[\]【】·|,/]+", " ", text)
    tokens: List[str] = []
    for kw in _YGO_KEYWORDS:
        if kw in text:
            tokens.append(f"kw:{kw}")
            tokens.append(f"kw:{kw}")
    for seg in clean.split():
        if not seg:
            continue
        if len(seg) <= 4:
            tokens.append(f"w:{seg}")
        for k in (2, 3):
            if len(seg) >= k:
                for i in range(len(seg) - k + 1):
                    tokens.append(seg[i : i + k])
    return tokens


def _encode_offline_tfidf_svd(
    texts: Sequence[str],
    out_dim: int,
    n_buckets: int = 1024,
) -> Tuple[np.ndarray, str]:
    """Pure-NumPy fallback: mechanic keywords + hashed char/word n-gram TF-IDF + SVD."""
    n = len(texts)
    df = Counter()
    doc_tfs: List[Counter] = []
    for txt in texts:
        cnt = Counter(_tokenize_ygo_ngrams(txt))
        doc_tfs.append(cnt)
        for tok in cnt.keys():
            df[tok] += 1

    mat = np.zeros((n, n_buckets), dtype=np.float32)
    log_n = math.log(max(2, n + 1))
    for i, cnt in enumerate(doc_tfs):
        for tok, tf in cnt.items():
            idf = math.log((n + 1) / (df[tok] + 1)) + 1.0
            if idf <= 0.0:
                continue
            w = (1.0 + math.log(tf)) * (idf / log_n)
            b, sgn = _hash_bucket(tok, n_buckets)
            mat[i, b] += sgn * w
    mat = _l2_normalize(mat)
    # Return raw high-dim matrix; caller runs PCA/SVD to out_dim
    return mat, f"offline_tfidf_hash{n_buckets}_svd{out_dim}"


def _write_bin_table(bin_path: Path, card_ids: np.ndarray, embeddings: np.ndarray) -> None:
    """Write compact little-endian binary table for zero-dependency C++ binary search."""
    assert card_ids.dtype == np.int32 and embeddings.dtype == np.float16
    order = np.argsort(card_ids)
    cids = card_ids[order].astype(np.int32, copy=False)
    embs = embeddings[order].astype(np.float16, copy=False)
    header = struct.pack("<4sIII", BIN_MAGIC, BIN_VERSION, int(embs.shape[1]), int(cids.shape[0]))
    tmp = bin_path.with_suffix(".bin.tmp")
    with tmp.open("wb") as f:
        f.write(header)
        f.write(cids.tobytes(order="C"))
        f.write(embs.tobytes(order="C"))
    os.replace(tmp, bin_path)


def load_card_text_table(npz_path: Path = DEFAULT_OUT_NPZ) -> Tuple[Dict[int, int], np.ndarray, dict]:
    """Helper to load card_id -> row_idx lookup and float32 embedding matrix."""
    with np.load(npz_path, allow_pickle=False) as data:
        cids = np.asarray(data["card_ids"], dtype=np.int32)
        embs = np.asarray(data["embeddings"], dtype=np.float32)
        meta = json.loads(str(data["meta_json"])) if "meta_json" in data.files else {}
    lookup = {int(c): i for i, c in enumerate(cids)}
    return lookup, embs, meta


def _semantic_sanity_check(
    card_ids: np.ndarray,
    embeddings: np.ndarray,
    cards: Dict[int, dict],
) -> List[dict]:
    """Print Top-5 cosine neighbors for 3 representative Yu-Gi-Oh anchor cards."""
    emb_f = _l2_normalize(embeddings.astype(np.float32))
    id_to_idx = {int(c): i for i, c in enumerate(card_ids)}
    name_to_id: Dict[str, int] = {}
    for cid, row in cards.items():
        nm = row.get("name", "")
        if nm and nm not in name_to_id and cid in id_to_idx:
            name_to_id[nm] = cid

    anchor_groups: List[Tuple[str, ...]] = [
        ("灰流丽",),
        ("增殖的G", "增殖的 G"),
        ("天丛云之巳剑", "无限泡影", "原始生命态 尼比鲁"),
    ]
    results: List[dict] = []
    print("\n=== Semantic Nearest-Neighbor Sanity Check (cosine, 64-dim float16) ===", flush=True)
    for candidates in anchor_groups:
        anchor_id: Optional[int] = None
        for nm in candidates:
            if nm in name_to_id:
                anchor_id = name_to_id[nm]
                break
        if anchor_id is None:
            for kw in candidates:
                for nm, cid in name_to_id.items():
                    if kw in nm:
                        anchor_id = cid
                        break
                if anchor_id is not None:
                    break
        if anchor_id is None:
            print(f"[check] anchor not found for {candidates}", flush=True)
            continue
        idx = id_to_idx[anchor_id]
        sims = emb_f @ emb_f[idx]
        sims[idx] = -2.0
        top_idx = np.argsort(sims)[::-1][:5]
        anchor_name = cards[anchor_id]["name"]
        neighbors = []
        print(f"Anchor: {anchor_name} (id={anchor_id})", flush=True)
        for rank, ni in enumerate(top_idx, start=1):
            ncid = int(card_ids[ni])
            nname = cards.get(ncid, {}).get("name", str(ncid))
            score = float(sims[ni])
            neighbors.append({"rank": rank, "id": ncid, "name": nname, "cosine": round(score, 4)})
            print(f"  #{rank} {nname} (id={ncid}) cos={score:.4f}", flush=True)
        results.append({"anchor_id": anchor_id, "anchor_name": anchor_name, "top5": neighbors})
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 64-dim float16 card text semantic embeddings.")
    parser.add_argument("--cdb", type=str, nargs="*", default=[str(DEFAULT_BASE_CDB), str(DEFAULT_MERGED_CDB)])
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT_NPZ))
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--hf-endpoint", type=str, default=DEFAULT_HF_ENDPOINT)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--incremental", action="store_true", help="Only encode new card_ids missing from existing --out")
    parser.add_argument("--force-fallback", action="store_true", help="Skip transformers and use offline TF-IDF+SVD fallback")
    args = parser.parse_args()

    t_all = time.monotonic()
    cdb_paths = [Path(p) for p in args.cdb]
    out_npz = Path(args.out)
    out_bin = out_npz.with_suffix(".bin")
    pca_npz = out_npz.with_name(out_npz.stem + "_pca.npz")
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    cards, used_cdbs = load_cards_from_cdbs(cdb_paths)
    if not cards:
        raise RuntimeError(f"No card records found in CDB paths: {cdb_paths}")
    all_ids = sorted(cards.keys())
    print(f"[cdb] loaded {len(all_ids)} unique cards from: {', '.join(used_cdbs)}", flush=True)

    existing_ids: np.ndarray | None = None
    existing_embs: np.ndarray | None = None
    existing_meta: dict = {}
    pca_mean: np.ndarray | None = None
    pca_components: np.ndarray | None = None
    if args.incremental and out_npz.is_file() and pca_npz.is_file():
        with np.load(out_npz, allow_pickle=False) as d:
            existing_ids = np.asarray(d["card_ids"], dtype=np.int32)
            existing_embs = np.asarray(d["embeddings"], dtype=np.float16)
            existing_meta = json.loads(str(d["meta_json"])) if "meta_json" in d.files else {}
        with np.load(pca_npz, allow_pickle=False) as pd:
            pca_mean = np.asarray(pd["mean"], dtype=np.float32)
            pca_components = np.asarray(pd["components"], dtype=np.float32)
        existing_set = set(int(x) for x in existing_ids.tolist())
        missing_ids = [cid for cid in all_ids if cid not in existing_set]
        if not missing_ids:
            print(f"[incremental] 0 new cards to encode (already {len(existing_ids)} cached).", flush=True)
            _semantic_sanity_check(existing_ids, existing_embs, cards)
            return 0
        target_ids = missing_ids
        incremental_mode = True
        print(f"[incremental] encoding {len(target_ids)} new cards (reusing {len(existing_ids)} cached).", flush=True)
    else:
        target_ids = all_ids
        incremental_mode = False

    target_texts = [cards[cid]["text"] for cid in target_ids]
    encoder_used = ""
    raw_vecs: np.ndarray | None = None
    fallback_reason = ""

    if not args.force_fallback:
        try:
            raw_vecs, encoder_used = _encode_with_transformers(
                target_texts,
                model_name=args.model,
                hf_endpoint=args.hf_endpoint,
                batch_size=args.batch_size,
                max_length=args.max_length,
                device_str=args.device,
            )
        except Exception as exc:
            fallback_reason = f"{type(exc).__name__}: {exc}"
            print(f"[emb] transformers encoder unavailable ({fallback_reason}); using offline TF-IDF+SVD fallback.", flush=True)

    if raw_vecs is None:
        if incremental_mode:
            # Cannot reuse a transformer PCA matrix with TF-IDF vectors; recompute full table cleanly.
            print("[incremental] encoder fallback triggered; recomputing full table for consistency.", flush=True)
            incremental_mode = False
            target_ids = all_ids
            target_texts = [cards[cid]["text"] for cid in target_ids]
        raw_vecs, encoder_used = _encode_offline_tfidf_svd(target_texts, out_dim=args.dim)

    if incremental_mode and pca_mean is not None and pca_components is not None and existing_ids is not None and existing_embs is not None:
        if raw_vecs.shape[1] != pca_mean.shape[0]:
            raise RuntimeError(
                f"Incremental dim mismatch: encoded dim={raw_vecs.shape[1]} vs cached PCA dim={pca_mean.shape[0]}"
            )
        new_proj = _apply_pca(raw_vecs, pca_mean, pca_components).astype(np.float16)
        new_ids = np.asarray(target_ids, dtype=np.int32)
        final_ids = np.concatenate([existing_ids, new_ids], axis=0)
        final_embs = np.concatenate([existing_embs, new_proj], axis=0)
        order = np.argsort(final_ids)
        final_ids = final_ids[order]
        final_embs = final_embs[order]
        evr = float(existing_meta.get("pca_explained_variance_ratio", 0.0))
        encoder_used = str(existing_meta.get("encoder", encoder_used))
    else:
        proj, mean, comps, evr = _fit_pca(raw_vecs, out_dim=args.dim)
        final_ids = np.asarray(target_ids, dtype=np.int32)
        final_embs = proj.astype(np.float16)
        order = np.argsort(final_ids)
        final_ids = final_ids[order]
        final_embs = final_embs[order]
        tmp_pca = pca_npz.with_suffix(".pca.tmp.npz")
        np.savez(tmp_pca, mean=mean, components=comps)
        os.replace(tmp_pca, pca_npz)

    meta = {
        "encoder": encoder_used,
        "fallback_reason": fallback_reason,
        "dim": int(args.dim),
        "raw_dim": int(raw_vecs.shape[1]),
        "num_cards": int(final_ids.shape[0]),
        "dtype": "float16",
        "l2_normalized": True,
        "pca_explained_variance_ratio": round(evr, 4),
        "cdbs": used_cdbs,
        "incremental": incremental_mode,
        "build_seconds": round(time.monotonic() - t_all, 2),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    tmp_npz = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        card_ids=final_ids,
        embeddings=final_embs,
        meta_json=np.array(json.dumps(meta, ensure_ascii=False)),
    )
    os.replace(tmp_npz, out_npz)
    _write_bin_table(out_bin, final_ids, final_embs)

    npz_mb = out_npz.stat().st_size / (1024 * 1024)
    bin_mb = out_bin.stat().st_size / (1024 * 1024)
    print(
        f"[saved] {out_npz} ({npz_mb:.2f} MB) + {out_bin} ({bin_mb:.2f} MB) | "
        f"cards={final_ids.shape[0]} dim={final_embs.shape[1]} encoder={encoder_used} "
        f"pca_evr={evr:.4f} elapsed={meta['build_seconds']:.2f}s",
        flush=True,
    )
    _semantic_sanity_check(final_ids, final_embs, cards)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
