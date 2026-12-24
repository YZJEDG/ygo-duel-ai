#!/usr/bin/env python3
"""Read-only DIY / expansion card database, Lua script & incremental Card-IR sync tool.

Strictly read-only with respect to external directories (e.g. D:\\game\\MDPro3\\expansions)
and repository base assets (assets/cards.cdb, data/card_ir/cards_ir.json).
All merged outputs are written strictly under cache_dir (default: data/cache/expansions/).
Pure Python standard library (reuses scripts/build_card_ir.py parsing helpers).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = REPO_ROOT / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_card_ir  # noqa: E402

DEFAULT_MDPRO3_EXPANSIONS = Path(r"D:\game\MDPro3\expansions")
DEFAULT_DIY_EXPANSIONS = REPO_ROOT / "data" / "diy_expansions"
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "cache" / "expansions"
DEFAULT_BASE_CDB = REPO_ROOT / "assets" / "cards.cdb"
DEFAULT_BASE_CARD_IR = REPO_ROOT / "data" / "card_ir" / "cards_ir.json"

MANIFEST_FILENAME = "manifest.json"
MERGED_CDB_FILENAME = "merged_cards.cdb"
MERGED_IR_FILENAME = "merged_cards_ir.json"
SCRIPTS_SUBDIR = "scripts"


def _to_repo_rel_or_str(path: Path, repo_root: Path = REPO_ROOT) -> str:
    """Prefer repo-relative POSIX path so C++ MinGW fopen/ifstream stays ASCII-safe."""
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except Exception:
        return path.resolve().as_posix()


def _safe_is_dir(p: Path) -> bool:
    try:
        return p.is_dir()
    except (OSError, PermissionError):
        return False


def _safe_is_file(p: Path) -> bool:
    try:
        return p.is_file()
    except (OSError, PermissionError):
        return False


def _is_safe_rel_posix(raw_name: str) -> Optional[PurePosixPath]:
    """Validate a zip entry or relative script path to prevent zip-slip traversal."""
    norm = raw_name.replace("\\", "/")
    if not norm or norm.startswith("/") or ":" in norm.split("/")[0]:
        return None
    p = PurePosixPath(norm)
    parts = [part for part in p.parts if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        return None
    return PurePosixPath(*parts)


def _extract_lua_rel_path(rel_posix: str) -> Optional[str]:
    """Normalize a loose or zipped .lua path to its relative path inside scripts/."""
    safe = _is_safe_rel_posix(rel_posix)
    if safe is None:
        return None
    parts = list(safe.parts)
    if not parts or not parts[-1].lower().endswith(".lua"):
        return None
    lower_parts = [x.lower() for x in parts]
    # Strip leading script/ or scripts/ prefix if present (standard .ypk layout: script/c123.lua)
    if "script" in lower_parts[:-1]:
        idx = lower_parts.index("script")
        parts = parts[idx + 1 :]
    elif "scripts" in lower_parts[:-1]:
        idx = lower_parts.index("scripts")
        parts = parts[idx + 1 :]
    if not parts:
        return None
    if any(part == ".." for part in parts):
        return None
    return "/".join(parts)


def _scan_expansion_sources(
    expansion_dirs: Sequence[Path],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Scan expansion directories read-only.

    Returns (cdbs, luas, ypks), each sorted deterministically.
    """
    cdbs: List[Dict[str, Any]] = []
    luas: List[Dict[str, Any]] = []
    ypks: List[Dict[str, Any]] = []

    for d_idx, raw_dir in enumerate(expansion_dirs):
        exp_dir = Path(raw_dir)
        if not _safe_is_dir(exp_dir):
            continue
        try:
            walk_iter = list(os.walk(exp_dir))
        except (OSError, PermissionError):
            continue

        walk_iter.sort(key=lambda item: item[0].lower())
        for root_str, dirnames, filenames in walk_iter:
            dirnames.sort(key=str.lower)
            filenames.sort(key=str.lower)
            root_path = Path(root_str)
            for fname in filenames:
                fpath = root_path / fname
                try:
                    st = fpath.stat()
                except (OSError, PermissionError):
                    continue
                if not _safe_is_file(fpath):
                    continue
                try:
                    rel = fpath.relative_to(exp_dir).as_posix()
                except ValueError:
                    rel = fname
                ext = fpath.suffix.lower()
                entry = {
                    "dir_idx": d_idx,
                    "source_dir": str(exp_dir),
                    "rel": rel,
                    "path": fpath,
                    "size": int(st.st_size),
                    "mtime_ns": int(st.st_mtime_ns),
                }
                if ext == ".cdb":
                    cdbs.append(entry)
                elif ext == ".lua":
                    lua_rel = _extract_lua_rel_path(rel)
                    if lua_rel:
                        entry["lua_rel"] = lua_rel
                        luas.append(entry)
                elif ext == ".ypk":
                    ypks.append(entry)

    return cdbs, luas, ypks


def _compute_fingerprint(
    cdbs: Sequence[Dict[str, Any]],
    luas: Sequence[Dict[str, Any]],
    ypks: Sequence[Dict[str, Any]],
    base_cdb: Path,
    base_card_ir: Path,
) -> str:
    h = hashlib.sha256()
    for label, p in (("base_cdb", base_cdb), ("base_ir", base_card_ir)):
        if _safe_is_file(p):
            try:
                st = p.stat()
                h.update(f"{label}|{st.st_size}|{st.st_mtime_ns}\n".encode("utf-8"))
            except OSError:
                h.update(f"{label}|missing\n".encode("utf-8"))
        else:
            h.update(f"{label}|missing\n".encode("utf-8"))
    for kind, items in (("cdb", cdbs), ("lua", luas), ("ypk", ypks)):
        for it in items:
            line = f"{kind}|{it['dir_idx']}|{it['rel']}|{it['size']}|{it['mtime_ns']}\n"
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def _get_table_columns(conn: sqlite3.Connection, table_name: str) -> List[str]:
    try:
        rows = conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
        return [str(r[1]) for r in rows if len(r) > 1 and r[1]]
    except sqlite3.Error:
        return []


def _merge_single_cdb(
    dst_conn: sqlite3.Connection,
    src_cdb_path: Path,
    dst_datas_cols: List[str],
    dst_texts_cols: List[str],
) -> Set[int]:
    """Merge datas & texts from src_cdb_path into dst_conn via INSERT OR REPLACE."""
    affected_ids: Set[int] = set()
    src_conn: Optional[sqlite3.Connection] = None
    try:
        uri = f"file:{src_cdb_path.resolve().as_posix()}?mode=ro"
        try:
            src_conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        except sqlite3.Error:
            src_conn = sqlite3.connect(str(src_cdb_path), timeout=5.0)

        for table_name, dst_cols in (("datas", dst_datas_cols), ("texts", dst_texts_cols)):
            src_cols = _get_table_columns(src_conn, table_name)
            if not src_cols or not dst_cols:
                continue
            common_cols = [c for c in src_cols if c in dst_cols]
            if "id" not in common_cols:
                continue
            id_idx = common_cols.index("id")
            quoted_cols = ", ".join(f'"{c}"' for c in common_cols)
            placeholders = ", ".join("?" for _ in common_cols)
            rows = src_conn.execute(f'SELECT {quoted_cols} FROM "{table_name}"').fetchall()
            if not rows:
                continue
            dst_conn.executemany(
                f'INSERT OR REPLACE INTO "{table_name}" ({quoted_cols}) VALUES ({placeholders})',
                rows,
            )
            for row in rows:
                val = row[id_idx]
                if val is not None:
                    try:
                        affected_ids.add(int(val))
                    except (TypeError, ValueError):
                        pass
    finally:
        if src_conn is not None:
            src_conn.close()
    return affected_ids


def _write_safe_file(root_dir: Path, rel_posix: str, data: bytes) -> bool:
    safe = _is_safe_rel_posix(rel_posix)
    if safe is None:
        return False
    root_resolved = root_dir.resolve()
    target = (root_resolved / Path(*safe.parts)).resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return True


def _build_incremental_ir_records(
    merged_cdb_path: Path,
    scripts_dir: Path,
    target_ids: Set[int],
    fallback_script_dir: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    """Compile L2 Card-IR strictly for target_ids using build_card_ir helpers."""
    if not target_ids:
        return {}
    records: Dict[str, Dict[str, Any]] = {}
    conn = sqlite3.connect(str(merged_cdb_path), timeout=5.0)
    try:
        id_list = sorted(target_ids)
        # Process in chunks to stay well under SQLite variable limit
        for offset in range(0, len(id_list), 500):
            chunk = id_list[offset : offset + 500]
            placeholders = ", ".join("?" for _ in chunk)
            rows = conn.execute(
                f"""
                SELECT d.id, COALESCE(t.name, ''), d.alias, d.setcode, d.type,
                       d.atk, d.def, d.level, d.race, d.attribute
                FROM datas d
                LEFT JOIN texts t ON d.id = t.id
                WHERE d.id IN ({placeholders})
                ORDER BY d.id ASC
                """,
                chunk,
            ).fetchall()

            for code, name, alias, setcode, ctype, atk, defense, raw_level, race, attr in rows:
                code_i = int(code)
                alias_i = int(alias or 0)
                ctype_i = int(ctype or 0)
                raw_lvl_i = int(raw_level or 0)
                atk_i = int(atk or 0)
                def_i = int(defense or 0)
                race_i = int(race or 0)
                attr_i = int(attr or 0)
                level = raw_lvl_i & 0xFF
                lscale = (raw_lvl_i >> 24) & 0xFF
                rscale = (raw_lvl_i >> 16) & 0xFF
                link_marker = 0
                if ctype_i & 0x4000000:  # TYPE_LINK
                    link_marker = def_i
                    def_i = 0

                script_path: Optional[Path] = None
                candidates = [scripts_dir / f"c{code_i}.lua"]
                if alias_i:
                    candidates.append(scripts_dir / f"c{alias_i}.lua")
                if fallback_script_dir is not None and _safe_is_dir(fallback_script_dir):
                    candidates.append(fallback_script_dir / f"c{code_i}.lua")
                    if alias_i:
                        candidates.append(fallback_script_dir / f"c{alias_i}.lua")
                for cand in candidates:
                    if _safe_is_file(cand):
                        script_path = cand
                        break

                has_script = script_path is not None
                if script_path is not None:
                    lua_text = script_path.read_text(encoding="utf-8", errors="ignore")
                    parsed = build_card_ir.parse_script(lua_text, code_i)
                else:
                    parsed = {
                        "effect_types": [],
                        "categories": [],
                        "trigger_events": [],
                        "activate_locations": [],
                        "is_handtrap": False,
                        "has_hopt": False,
                        "locks": [],
                        "bridge_tags": [],
                        "schema_version": 2,
                        "parse_confidence": "fallback",
                        "effects": [],
                    }

                records[str(code_i)] = {
                    "code": code_i,
                    "name": str(name or ""),
                    "alias": alias_i,
                    "type": ctype_i,
                    "attribute": attr_i,
                    "race": race_i,
                    "level": level,
                    "atk": atk_i,
                    "def": def_i,
                    "lscale": lscale,
                    "rscale": rscale,
                    "link_marker": link_marker,
                    "setcodes": build_card_ir.decode_setcodes(int(setcode or 0)),
                    "has_script": has_script,
                    **parsed,
                }
    finally:
        conn.close()
    return records


def _extract_code_from_script_name(lua_rel: str) -> Optional[int]:
    fname = PurePosixPath(lua_rel).name
    if fname.startswith("c") and fname.lower().endswith(".lua"):
        stem = fname[1:-4]
        if stem.isdigit():
            return int(stem)
    return None


def _default_manifest(
    base_cdb: Path,
    base_card_ir: Path,
    repo_root: Path,
    elapsed_ms: float,
    fingerprint: str = "",
) -> Dict[str, Any]:
    return {
        "has_expansions": False,
        "cache_hit": False,
        "fingerprint": fingerprint,
        "active_cdb": _to_repo_rel_or_str(base_cdb, repo_root),
        "active_card_ir": _to_repo_rel_or_str(base_card_ir, repo_root),
        "extra_script_dir": "",
        "expansion_cards_count": 0,
        "expansion_scripts_count": 0,
        "sources": [],
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_ms": round(elapsed_ms, 2),
    }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def sync_expansions(
    expansion_dirs: Optional[Sequence[Path]] = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    base_cdb: Path = DEFAULT_BASE_CDB,
    base_card_ir: Path = DEFAULT_BASE_CARD_IR,
    repo_root: Path = REPO_ROOT,
    force: bool = False,
) -> Dict[str, Any]:
    """Synchronize read-only expansion dirs into cache_dir with incremental Card-IR."""
    t0 = time.perf_counter()
    dirs = list(expansion_dirs) if expansion_dirs is not None else [DEFAULT_MDPRO3_EXPANSIONS, DEFAULT_DIY_EXPANSIONS]
    cache_path = Path(cache_dir)
    manifest_path = cache_path / MANIFEST_FILENAME
    merged_cdb_path = cache_path / MERGED_CDB_FILENAME
    merged_ir_path = cache_path / MERGED_IR_FILENAME
    scripts_dir = cache_path / SCRIPTS_SUBDIR

    cdbs, luas, ypks = _scan_expansion_sources(dirs)
    if not cdbs and not luas and not ypks:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        manifest = _default_manifest(base_cdb, base_card_ir, repo_root, elapsed_ms)
        # Do not create redundant copies when no expansion exists; drop stale manifest if present.
        if _safe_is_file(manifest_path):
            try:
                manifest_path.unlink()
            except OSError:
                pass
        return manifest

    fp = _compute_fingerprint(cdbs, luas, ypks, base_cdb, base_card_ir)
    if not force and _safe_is_file(manifest_path):
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                isinstance(old, dict)
                and old.get("fingerprint") == fp
                and old.get("has_expansions") is True
                and _safe_is_file(merged_cdb_path)
                and _safe_is_file(merged_ir_path)
                and _safe_is_dir(scripts_dir)
            ):
                old["cache_hit"] = True
                old["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return old
        except Exception:
            pass

    if not _safe_is_file(base_cdb):
        raise FileNotFoundError(f"Base cards.cdb not found: {base_cdb}")

    cache_path.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="exp_sync_", dir=str(cache_path)))
    try:
        tmp_cdb = tmp_dir / MERGED_CDB_FILENAME
        tmp_scripts = tmp_dir / SCRIPTS_SUBDIR
        tmp_scripts.mkdir(parents=True, exist_ok=True)
        shutil.copy2(base_cdb, tmp_cdb)

        affected_ids: Set[int] = set()
        extracted_scripts: Set[str] = set()
        sources_summary: List[Dict[str, Any]] = []
        skipped_zip_entries = 0

        dst_conn = sqlite3.connect(str(tmp_cdb), timeout=5.0)
        try:
            dst_datas_cols = _get_table_columns(dst_conn, "datas")
            dst_texts_cols = _get_table_columns(dst_conn, "texts")

            # 1) Loose .cdb files
            for item in cdbs:
                ids = _merge_single_cdb(dst_conn, item["path"], dst_datas_cols, dst_texts_cols)
                affected_ids.update(ids)
                sources_summary.append({"kind": "cdb", "rel": item["rel"], "cards": len(ids)})

            # 2) Loose .lua files
            for item in luas:
                lua_rel = item["lua_rel"]
                data = item["path"].read_bytes()
                if _write_safe_file(tmp_scripts, lua_rel, data):
                    extracted_scripts.add(lua_rel)
                    sc_code = _extract_code_from_script_name(lua_rel)
                    if sc_code is not None:
                        affected_ids.add(sc_code)

            # 3) .ypk ZIP archives (containing .cdb and script/*.lua)
            for item in ypks:
                ypk_cards = 0
                ypk_scripts = 0
                try:
                    with zipfile.ZipFile(item["path"], "r") as zf:
                        infos = sorted(zf.infolist(), key=lambda z: z.filename.lower())
                        for zi in infos:
                            if zi.is_dir():
                                continue
                            safe = _is_safe_rel_posix(zi.filename)
                            if safe is None:
                                skipped_zip_entries += 1
                                continue
                            lower_name = safe.as_posix().lower()
                            if lower_name.endswith(".cdb"):
                                raw_cdb = zf.read(zi.filename)
                                tmp_member = tmp_dir / f"ypk_{hashlib.sha1(zi.filename.encode('utf-8')).hexdigest()[:10]}.cdb"
                                tmp_member.write_bytes(raw_cdb)
                                ids = _merge_single_cdb(dst_conn, tmp_member, dst_datas_cols, dst_texts_cols)
                                affected_ids.update(ids)
                                ypk_cards += len(ids)
                                try:
                                    tmp_member.unlink()
                                except OSError:
                                    pass
                            elif lower_name.endswith(".lua"):
                                lua_rel = _extract_lua_rel_path(safe.as_posix())
                                if not lua_rel:
                                    skipped_zip_entries += 1
                                    continue
                                data = zf.read(zi.filename)
                                if _write_safe_file(tmp_scripts, lua_rel, data):
                                    extracted_scripts.add(lua_rel)
                                    ypk_scripts += 1
                                    sc_code = _extract_code_from_script_name(lua_rel)
                                    if sc_code is not None:
                                        affected_ids.add(sc_code)
                except (zipfile.BadZipFile, OSError):
                    sources_summary.append({"kind": "ypk_error", "rel": item["rel"], "cards": 0, "scripts": 0})
                    continue
                sources_summary.append({"kind": "ypk", "rel": item["rel"], "cards": ypk_cards, "scripts": ypk_scripts})

            dst_conn.commit()
        finally:
            dst_conn.close()

        # Atomically replace merged_cards.cdb and scripts/
        os.replace(tmp_cdb, merged_cdb_path)
        if scripts_dir.exists():
            backup_scripts = tmp_dir / "old_scripts_backup"
            os.replace(scripts_dir, backup_scripts)
        os.replace(tmp_scripts, scripts_dir)

        # Incremental Card-IR merge (compile ONLY affected_ids!)
        base_ir_records: Dict[str, Any] = {}
        if _safe_is_file(base_card_ir):
            try:
                loaded = json.loads(base_card_ir.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    base_ir_records = loaded
            except Exception:
                base_ir_records = {}

        fallback_scripts = repo_root / "third_party" / "ygopro-scripts"
        new_ir_records = _build_incremental_ir_records(
            merged_cdb_path=merged_cdb_path,
            scripts_dir=scripts_dir,
            target_ids=affected_ids,
            fallback_script_dir=fallback_scripts if _safe_is_dir(fallback_scripts) else None,
        )
        base_ir_records.update(new_ir_records)
        _atomic_write_text(
            merged_ir_path,
            json.dumps(base_ir_records, ensure_ascii=False, separators=(",", ":")),
        )

        if luas:
            sources_summary.append({"kind": "lua_loose", "count": len(luas)})

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        manifest: Dict[str, Any] = {
            "has_expansions": True,
            "cache_hit": False,
            "fingerprint": fp,
            "active_cdb": _to_repo_rel_or_str(merged_cdb_path, repo_root),
            "active_card_ir": _to_repo_rel_or_str(merged_ir_path, repo_root),
            "extra_script_dir": _to_repo_rel_or_str(scripts_dir, repo_root),
            "expansion_cards_count": len(new_ir_records),
            "expansion_scripts_count": len(extracted_scripts),
            "skipped_zip_entries": skipped_zip_entries,
            "sources": sources_summary,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "elapsed_ms": round(elapsed_ms, 2),
        }
        _atomic_write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        return manifest
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def get_active_expansion_paths(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    base_cdb: Path = DEFAULT_BASE_CDB,
    base_card_ir: Path = DEFAULT_BASE_CARD_IR,
    repo_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Read manifest.json without re-scanning; fall back cleanly to base assets."""
    manifest_path = Path(cache_dir) / MANIFEST_FILENAME
    if _safe_is_file(manifest_path):
        try:
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(m, dict) and m.get("has_expansions") is True:
                cdb_p = Path(str(m.get("active_cdb", "")))
                ir_p = Path(str(m.get("active_card_ir", "")))
                scr_p = Path(str(m.get("extra_script_dir", "")))
                if not cdb_p.is_absolute():
                    cdb_p = repo_root / cdb_p
                if not ir_p.is_absolute():
                    ir_p = repo_root / ir_p
                if not scr_p.is_absolute():
                    scr_p = repo_root / scr_p
                if _safe_is_file(cdb_p) and _safe_is_file(ir_p) and _safe_is_dir(scr_p):
                    return m
        except Exception:
            pass
    return _default_manifest(base_cdb, base_card_ir, repo_root, 0.0)


def _create_mini_cdb(path: Path, cards: Sequence[Tuple[int, str, str, int, int, int, int, int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            """
            CREATE TABLE datas (
                id INTEGER PRIMARY KEY, ot INTEGER, alias INTEGER, setcode INTEGER,
                type INTEGER, atk INTEGER, def INTEGER, level INTEGER,
                race INTEGER, attribute INTEGER, category INTEGER
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE texts (
                id INTEGER PRIMARY KEY, name TEXT, desc TEXT,
                str1 TEXT, str2 TEXT, str3 TEXT, str4 TEXT,
                str5 TEXT, str6 TEXT, str7 TEXT, str8 TEXT,
                str9 TEXT, str10 TEXT, str11 TEXT, str12 TEXT,
                str13 TEXT, str14 TEXT, str15 TEXT, str16 TEXT
            )
            """
        )
        for cid, name, desc, ctype, atk, defense, level, race, attr in cards:
            conn.execute(
                "INSERT INTO datas VALUES (?, 3, 0, 0, ?, ?, ?, ?, ?, ?, 0)",
                (cid, ctype, atk, defense, level, race, attr),
            )
            conn.execute(
                "INSERT INTO texts VALUES (?, ?, ?, '', '', '', '', '', '', '', '', '', '', '', '', '', '', '', '')",
                (cid, name, desc),
            )
        conn.commit()
    finally:
        conn.close()


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="ygo_exp_selftest_") as td:
        root = Path(td)
        base_cdb = root / "base_cards.cdb"
        base_ir = root / "base_cards_ir.json"
        exp_dir = root / "expansions"
        empty_dir = root / "empty_expansions"
        cache_dir = root / "cache"
        empty_dir.mkdir()
        exp_dir.mkdir()

        # Base assets (must remain untouched)
        _create_mini_cdb(base_cdb, [(10000001, "Base Card", "Base desc", 0x21, 1000, 1000, 4, 1, 1)])
        base_ir.write_text(json.dumps({"10000001": {"code": 10000001, "name": "Base Card"}}), encoding="utf-8")
        base_cdb_before = base_cdb.read_bytes()
        base_ir_before = base_ir.read_bytes()

        # 0) Empty expansion dir -> returns defaults, no merged files created
        res_empty = sync_expansions(
            expansion_dirs=[empty_dir],
            cache_dir=cache_dir,
            base_cdb=base_cdb,
            base_card_ir=base_ir,
            repo_root=root,
        )
        assert res_empty["has_expansions"] is False
        assert res_empty["extra_script_dir"] == ""
        assert not (cache_dir / MERGED_CDB_FILENAME).exists()

        # 1) Loose DIY .cdb + .lua (99990001)
        _create_mini_cdb(exp_dir / "diy_pack.cdb", [(99990001, "DIY炎王龙", "搜索炎王", 0x21, 2500, 1800, 7, 1, 4)])
        diy_lua_1 = """
local s,id=GetID()
function s.initial_effect(c)
    local e1=Effect.CreateEffect(c)
    e1:SetCategory(CATEGORY_TOHAND+CATEGORY_SEARCH)
    e1:SetType(EFFECT_TYPE_IGNITION)
    e1:SetRange(LOCATION_MZONE)
    e1:SetCountLimit(1,id)
    e1:SetOperation(s.op)
    c:RegisterEffect(e1)
end
function s.op(e,tp,eg,ep,ev,re,r,rp)
    Duel.SendtoHand(nil,nil,REASON_EFFECT)
end
"""
        (exp_dir / "c99990001.lua").write_text(diy_lua_1, encoding="utf-8")

        # 2) .ypk archive with 99990002 + zip-slip attempt
        ypk_cdb = root / "tmp_ypk.cdb"
        _create_mini_cdb(ypk_cdb, [(99990002, "DIY星辰使", "抽卡", 0x21, 1800, 1200, 4, 2, 16)])
        ypk_path = exp_dir / "diy_bundle.ypk"
        with zipfile.ZipFile(ypk_path, "w") as zf:
            zf.write(ypk_cdb, arcname="diy.cdb")
            zf.writestr("script/c99990002.lua", "function c99990002.initial_effect(c) local e1=Effect.CreateEffect(c) e1:SetCategory(CATEGORY_DRAW) c:RegisterEffect(e1) end")
            zf.writestr("../../evil_slip.lua", "error('zip slip!')")

        res1 = sync_expansions(
            expansion_dirs=[exp_dir],
            cache_dir=cache_dir,
            base_cdb=base_cdb,
            base_card_ir=base_ir,
            repo_root=root,
        )
        assert res1["has_expansions"] is True
        assert res1["cache_hit"] is False
        assert res1["expansion_cards_count"] == 2, res1
        assert res1["expansion_scripts_count"] == 2, res1
        assert res1["skipped_zip_entries"] == 1, res1
        assert not (root / "evil_slip.lua").exists()

        # Verify merged_cards.cdb contains 10000001, 99990001, 99990002
        conn = sqlite3.connect(str(cache_dir / MERGED_CDB_FILENAME))
        try:
            ids = {int(r[0]) for r in conn.execute("SELECT id FROM datas").fetchall()}
            names = {int(r[0]): r[1] for r in conn.execute("SELECT id, name FROM texts").fetchall()}
        finally:
            conn.close()
        assert {10000001, 99990001, 99990002}.issubset(ids), ids
        assert names[99990001] == "DIY炎王龙"
        assert names[99990002] == "DIY星辰使"

        # Verify merged_cards_ir.json contains 99990001 & 99990002
        merged_ir = json.loads((cache_dir / MERGED_IR_FILENAME).read_text(encoding="utf-8"))
        assert "10000001" in merged_ir
        assert "99990001" in merged_ir and merged_ir["99990001"]["has_script"] is True
        assert "99990002" in merged_ir and merged_ir["99990002"]["has_script"] is True
        assert merged_ir["99990001"]["has_hopt"] is True
        assert "SEARCH" in merged_ir["99990001"]["categories"]

        # 3) Second call hits cache
        res2 = sync_expansions(
            expansion_dirs=[exp_dir],
            cache_dir=cache_dir,
            base_cdb=base_cdb,
            base_card_ir=base_ir,
            repo_root=root,
        )
        assert res2["cache_hit"] is True

        # 4) Base files completely untouched
        assert base_cdb.read_bytes() == base_cdb_before
        assert base_ir.read_bytes() == base_ir_before

        # 5) get_active_expansion_paths returns active manifest
        active = get_active_expansion_paths(cache_dir=cache_dir, base_cdb=base_cdb, base_card_ir=base_ir, repo_root=root)
        assert active["has_expansions"] is True

    print(json.dumps({
        "self_test": "PASS",
        "empty_default": "PASS",
        "merged_cdb_and_ypk": "PASS",
        "zip_slip_guard": "PASS",
        "incremental_card_ir": "PASS",
        "cache_hit": "PASS",
        "base_untouched": "PASS",
    }, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync read-only DIY/expansion CDB, Lua scripts & incremental Card-IR.")
    parser.add_argument("--expansion-dir", action="append", default=[], help="Additional expansion directory (repeatable)")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--base-cdb", default=str(DEFAULT_BASE_CDB))
    parser.add_argument("--base-card-ir", default=str(DEFAULT_BASE_CARD_IR))
    parser.add_argument("--force", action="store_true", help="Force rebuild even if fingerprint matches")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    exp_dirs = [Path(p) for p in args.expansion_dir] if args.expansion_dir else [DEFAULT_MDPRO3_EXPANSIONS, DEFAULT_DIY_EXPANSIONS]
    manifest = sync_expansions(
        expansion_dirs=exp_dirs,
        cache_dir=Path(args.cache_dir),
        base_cdb=Path(args.base_cdb),
        base_card_ir=Path(args.base_card_ir),
        force=bool(args.force),
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
