#!/usr/bin/env python3
"""Curate, deduplicate, budget-bound, and safely merge DSH deck memory from post-duel reflections.

Pure Python standard library implementation (zero third-party dependencies).
Safety guarantees:
- NEVER prints or logs plaintext API keys from .env.deepseek.
- By default NEVER modifies data/dsh_deck_memory.json; writes candidate JSON and prints diff only.
- Only when --apply is explicitly passed does it create a timestamped backup under
  data/m20_flywheel/backups/ (or --backup-dir) and atomically replace the target memory file.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import difflib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REFLECTIONS_PATH = "data/replays/dsh_reflections.jsonl"
DEFAULT_MEMORY_PATH = "data/dsh_deck_memory.json"
DEFAULT_OUT_PATH = "data/m20_flywheel/deck_memory_candidates.json"
DEFAULT_BACKUP_DIR = "data/m20_flywheel/backups"
MAX_TIPS_PER_DECK = 12
MAX_TOTAL_CHARS_PER_DECK = 1500


def _resolve_path(path_str: str, repo_root: Path = REPO_ROOT) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (repo_root / p)


def _norm_tip_key(text: str) -> str:
    """Normalize tip text for deduplication."""
    s = re.sub(r"[\s，。；、：！？,.;:!?'\"“”‘’()（）\[\]【】·\-—]+", "", str(text or "").strip().lower())
    return s


def _clean_tip(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip())


def enforce_deck_budget(
    tips: Sequence[str],
    max_items: int = MAX_TIPS_PER_DECK,
    max_total_chars: int = MAX_TOTAL_CHARS_PER_DECK,
) -> List[str]:
    """Deduplicate and enforce strict per-deck item count & total character budgets."""
    seen: set[str] = set()
    out: List[str] = []
    total_chars = 0
    for raw in tips:
        t = _clean_tip(raw)
        if not t:
            continue
        k = _norm_tip_key(t)
        if not k or k in seen:
            continue
        if len(out) >= max_items:
            break
        remaining = max_total_chars - total_chars
        if remaining <= 0:
            break
        if len(t) > remaining:
            if remaining < 8:
                break
            t = t[:remaining].rstrip()
            k = _norm_tip_key(t)
            if not k or k in seen:
                continue
        seen.add(k)
        out.append(t)
        total_chars += len(t)
    return out


def parse_reflection_lines(path: Path) -> List[Dict[str, Any]]:
    """Load reflections JSONL with backward compatibility for legacy JSON and plain-text lines."""
    if not path.is_file():
        return []
    records: List[Dict[str, Any]] = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("{"):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    meta = obj.get("duel_meta") if isinstance(obj.get("duel_meta"), dict) else {}
                    deck_key = str(
                        obj.get("deck_key")
                        or meta.get("deck_key")
                        or meta.get("deck_memo_id")
                        or meta.get("deck")
                        or "default"
                    ).strip() or "default"
                    deck_name = str(
                        obj.get("deck_name")
                        or meta.get("deck_name")
                        or meta.get("deck")
                        or deck_key
                    ).strip() or deck_key
                    result = str(obj.get("result") or "draw").strip().lower()
                    if result not in ("win", "loss", "draw"):
                        result = "draw"

                    def _str_list(val: Any) -> List[str]:
                        if isinstance(val, list):
                            return [_clean_tip(x) for x in val if _clean_tip(x)]
                        if isinstance(val, str) and val.strip():
                            return [_clean_tip(val)]
                        return []

                    verified = _str_list(obj.get("verified_combos")) or _str_list(obj.get("good_combos"))
                    gotchas = _str_list(obj.get("rules_gotchas")) or _str_list(obj.get("lock_traps"))
                    matchups = _str_list(obj.get("matchup_tips")) or _str_list(obj.get("mistakes"))
                    summary = _clean_tip(obj.get("summary") or "")
                    records.append(
                        {
                            "deck_key": deck_key,
                            "deck_name": deck_name,
                            "result": result,
                            "turn_count": int(obj.get("turn_count", meta.get("turns", 0)) or 0),
                            "think_mode": str(obj.get("think_mode") or meta.get("think_level") or "smart"),
                            "depth_mode": str(obj.get("depth_mode") or meta.get("llm_depth") or "normal"),
                            "summary": summary,
                            "verified_combos": verified,
                            "rules_gotchas": gotchas,
                            "matchup_tips": matchups,
                            "source": "json",
                        }
                    )
                    continue
            except Exception:
                pass
        # Legacy plain-text fallback
        deck_key = "default"
        text = line
        m = re.match(r"^\[([^\]]+)\]\s*(.+)$", line)
        if m:
            deck_key = _clean_tip(m.group(1)) or "default"
            text = _clean_tip(m.group(2))
        records.append(
            {
                "deck_key": deck_key,
                "deck_name": deck_key,
                "result": "draw",
                "turn_count": 0,
                "think_mode": "",
                "depth_mode": "",
                "summary": text,
                "verified_combos": [],
                "rules_gotchas": [],
                "matchup_tips": [text] if text else [],
                "source": "text",
            }
        )
    return records


def aggregate_by_deck(
    records: Sequence[Dict[str, Any]],
    deck_filter: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    target = (deck_filter or "").strip().lower()
    groups: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        dk = str(rec.get("deck_key") or "default").strip() or "default"
        if target and dk.lower() != target:
            continue
        g = groups.setdefault(
            dk,
            {
                "deck_key": dk,
                "deck_name": str(rec.get("deck_name") or dk),
                "games": 0,
                "wins": 0,
                "losses": 0,
                "draws": 0,
                "summaries": [],
                "verified_combos": [],
                "rules_gotchas": [],
                "matchup_tips": [],
            },
        )
        g["games"] += 1
        res = rec.get("result", "draw")
        if res == "win":
            g["wins"] += 1
        elif res == "loss":
            g["losses"] += 1
        else:
            g["draws"] += 1
        if rec.get("summary"):
            g["summaries"].append(str(rec["summary"]))
        g["verified_combos"].extend(rec.get("verified_combos") or [])
        g["rules_gotchas"].extend(rec.get("rules_gotchas") or [])
        g["matchup_tips"].extend(rec.get("matchup_tips") or [])
    return groups


def _find_existing_deck_entry(memory_obj: Dict[str, Any], deck_key: str) -> Optional[Dict[str, Any]]:
    dk_low = deck_key.strip().lower()
    default_ent = memory_obj.get("default")
    if isinstance(default_ent, dict) and str(default_ent.get("id") or "").strip().lower() == dk_low:
        return default_ent
    for ent in memory_obj.get("decks") or []:
        if not isinstance(ent, dict):
            continue
        ent_id = str(ent.get("id") or "").strip().lower()
        if ent_id == dk_low:
            return ent
        kws = [str(k).strip().lower() for k in (ent.get("keywords") or [])]
        if dk_low in kws:
            return ent
    return None


def curate_deck_rules(
    existing_tips: Sequence[str],
    group: Dict[str, Any],
    max_items: int = MAX_TIPS_PER_DECK,
    max_total_chars: int = MAX_TOTAL_CHARS_PER_DECK,
) -> List[str]:
    """Rule-based deduplication & frequency aggregation (zero token, deterministic)."""
    weighted: List[Tuple[str, int, int]] = []
    freq: "collections.Counter[str]" = collections.Counter()
    canonical: Dict[str, str] = {}
    first_seen: Dict[str, int] = {}
    priority: Dict[str, int] = {}
    seq = 0

    def _add(items: Sequence[str], base_prio: int) -> None:
        nonlocal seq
        for raw in items:
            t = _clean_tip(raw)
            if not t:
                continue
            k = _norm_tip_key(t)
            if not k:
                continue
            freq[k] += 1
            if k not in canonical or len(t) > len(canonical[k]):
                canonical[k] = t
            if k not in first_seen:
                first_seen[k] = seq
                seq += 1
            if k not in priority or base_prio > priority[k]:
                priority[k] = base_prio

    _add(existing_tips, base_prio=3)
    _add(group.get("rules_gotchas") or [], base_prio=4)
    _add(group.get("verified_combos") or [], base_prio=3)
    _add(group.get("matchup_tips") or [], base_prio=2)
    _add(group.get("summaries") or [], base_prio=1)

    for k in canonical:
        weighted.append((canonical[k], freq[k] * 10 + priority[k], -first_seen[k]))
    weighted.sort(key=lambda x: (x[1], x[2]), reverse=True)
    return enforce_deck_budget([w[0] for w in weighted], max_items=max_items, max_total_chars=max_total_chars)


def _import_dsh() -> Any:
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import deepseek_harness  # noqa: E402
    return deepseek_harness


def curate_deck_with_llm(
    deck_key: str,
    existing_tips: Sequence[str],
    group: Dict[str, Any],
    client: Any,
    max_items: int = MAX_TIPS_PER_DECK,
    max_total_chars: int = MAX_TOTAL_CHARS_PER_DECK,
) -> Tuple[List[str], bool]:
    """Use deepseek-flash to deduplicate, resolve conflicts, and distill concise deck tips."""
    sys_prompt = (
        "你是游戏王卡组战术记忆整理专家。请将已有卡组要点与多局复盘记录去重、消解冲突、合并精炼。\n"
        f"硬约束：输出要点最多 {max_items} 条，所有要点总字符数不超过 {max_total_chars} 字。\n"
        '你必须只输出一个合法 JSON 对象：{"tips": ["要点1", "要点2", ...]}。严禁输出 JSON 以外的文字。'
    )
    payload = {
        "deck_key": deck_key,
        "games": group.get("games", 0),
        "wins": group.get("wins", 0),
        "losses": group.get("losses", 0),
        "existing_tips": list(existing_tips),
        "verified_combos": list(group.get("verified_combos") or [])[:40],
        "rules_gotchas": list(group.get("rules_gotchas") or [])[:40],
        "matchup_tips": list(group.get("matchup_tips") or [])[:40],
        "summaries": list(group.get("summaries") or [])[:20],
    }
    user_prompt = json.dumps(payload, ensure_ascii=False, indent=2)
    try:
        parsed, _telem = client.chat_json(
            sys_prompt,
            user_prompt,
            max_tokens=1024,
            temperature=0.2,
            thinking_type="disabled",
            timeout_override=30.0,
        )
        if isinstance(parsed, dict) and isinstance(parsed.get("tips"), list):
            cleaned = enforce_deck_budget(
                [str(x) for x in parsed["tips"]],
                max_items=max_items,
                max_total_chars=max_total_chars,
            )
            if cleaned:
                return cleaned, True
    except Exception:
        pass
    # Safe fallback to rule-based curation
    return curate_deck_rules(existing_tips, group, max_items=max_items, max_total_chars=max_total_chars), False


def build_candidate_memory(
    memory_obj: Dict[str, Any],
    groups: Dict[str, Dict[str, Any]],
    use_llm: bool = True,
    client: Any = None,
    max_items: int = MAX_TIPS_PER_DECK,
    max_total_chars: int = MAX_TOTAL_CHARS_PER_DECK,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build updated candidate memory JSON without mutating input object in place."""
    candidate = json.loads(json.dumps(memory_obj, ensure_ascii=False))
    if not isinstance(candidate, dict):
        candidate = {"version": 1, "decks": []}
    if not isinstance(candidate.get("decks"), list):
        candidate["decks"] = []

    stats: Dict[str, Any] = {}
    for dk in sorted(groups.keys()):
        grp = groups[dk]
        existing = _find_existing_deck_entry(candidate, dk)
        existing_tips = list(existing.get("tips") or []) if isinstance(existing, dict) else []
        used_llm_ok = False
        if use_llm and client is not None and getattr(client, "is_configured", False):
            new_tips, used_llm_ok = curate_deck_with_llm(
                dk, existing_tips, grp, client, max_items=max_items, max_total_chars=max_total_chars
            )
        else:
            new_tips = curate_deck_rules(
                existing_tips, grp, max_items=max_items, max_total_chars=max_total_chars
            )

        if existing is not None:
            existing["tips"] = new_tips
        else:
            candidate["decks"].append(
                {
                    "id": dk,
                    "keywords": [str(grp.get("deck_name") or dk), dk],
                    "core_card_ids": [],
                    "title": str(grp.get("deck_name") or dk),
                    "tips": new_tips,
                }
            )
        stats[dk] = {
            "games": int(grp.get("games", 0)),
            "old_tips": len(existing_tips),
            "new_tips": len(new_tips),
            "total_chars": sum(len(t) for t in new_tips),
            "llm_used": bool(used_llm_ok),
        }
    return candidate, stats


def render_memory_diff(old_obj: Dict[str, Any], new_obj: Dict[str, Any], label: str = "dsh_deck_memory.json") -> str:
    old_txt = json.dumps(old_obj, ensure_ascii=False, indent=2).splitlines(keepends=True)
    new_txt = json.dumps(new_obj, ensure_ascii=False, indent=2).splitlines(keepends=True)
    diff_lines = list(difflib.unified_diff(old_txt, new_txt, fromfile=f"a/{label}", tofile=f"b/{label}"))
    return "".join(diff_lines) if diff_lines else "(无差异)"


def _write_json_atomic(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(text)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def apply_memory_with_backup(
    target_path: Path,
    candidate_obj: Dict[str, Any],
    backup_dir: Path,
) -> Optional[Path]:
    """Create timestamped backup if target exists, then atomically replace target."""
    backup_path: Optional[Path] = None
    if target_path.is_file():
        backup_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = backup_dir / f"dsh_deck_memory_{ts}.json"
        if backup_path.exists():
            backup_path = backup_dir / f"dsh_deck_memory_{ts}_{os.getpid()}.json"
        backup_path.write_bytes(target_path.read_bytes())
    _write_json_atomic(target_path, candidate_obj)
    return backup_path


def run_self_test() -> int:
    """End-to-end self-test in an isolated temporary directory (never touches real data files)."""
    with tempfile.TemporaryDirectory(prefix="curate_mem_selftest_") as td:
        root = Path(td)
        mem_path = root / "dsh_deck_memory.json"
        ref_path = root / "dsh_reflections.jsonl"
        out_path = root / "candidates.json"
        bak_dir = root / "backups"

        orig_mem = {
            "version": 1,
            "decks": [
                {
                    "id": "lingzhenglong_v2",
                    "keywords": ["灵征龙"],
                    "core_card_ids": [98000107],
                    "title": "灵征龙 v2",
                    "tips": ["先凑齐左右灵摆刻度再灵摆召唤。"],
                }
            ],
            "default": {"id": "default_modern", "title": "通用", "tips": ["先攻尽量做阻抗。"]},
        }
        mem_path.write_text(json.dumps(orig_mem, ensure_ascii=False, indent=2), encoding="utf-8")

        # Mix new structured JSON, legacy JSON, and legacy plain-text lines
        sample_lines = [
            json.dumps(
                {
                    "deck_key": "lingzhenglong_v2",
                    "deck_name": "灵征龙",
                    "result": "win",
                    "turn_count": 3,
                    "think_mode": "smart",
                    "depth_mode": "deep",
                    "summary": "防陨成功做苍穹律",
                    "verified_combos": ["苍穹律+同属性循环稳定压制", "先凑齐左右灵摆刻度再灵摆召唤"],
                    "rules_gotchas": ["注意同名HOPT已用后勿空点"] + [f"超长要点{i}:" + ("测" * 160) for i in range(1, 16)],
                    "matchup_tips": ["留补点防尼比鲁与灰流丽"],
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "duel_meta": {"deck_memo_id": "cubic_v1", "deck": "方界"},
                    "good_combos": ["保留3种方界卡触发暗黑方界神"],
                    "lock_traps": ["别过早丢光方界展示件"],
                    "mistakes": ["防灰流丽骗坑"],
                },
                ensure_ascii=False,
            ),
            "旧格式纯文本复盘：后攻注意计算斩杀场攻。",
        ]
        ref_path.write_text("\n".join(sample_lines) + "\n", encoding="utf-8")

        records = parse_reflection_lines(ref_path)
        assert len(records) == 3, records
        groups = aggregate_by_deck(records)
        assert set(groups.keys()) == {"lingzhenglong_v2", "cubic_v1", "default"}, groups.keys()

        cand, stats = build_candidate_memory(orig_mem, groups, use_llm=False)
        for dk, st in stats.items():
            assert st["new_tips"] <= MAX_TIPS_PER_DECK, (dk, st)
            assert st["total_chars"] <= MAX_TOTAL_CHARS_PER_DECK, (dk, st)

        # Verify default candidate-only mode does NOT mutate target memory file
        orig_bytes = mem_path.read_bytes()
        _write_json_atomic(out_path, cand)
        assert out_path.is_file()
        assert mem_path.read_bytes() == orig_bytes

        diff_txt = render_memory_diff(orig_mem, cand)
        assert "--- a/dsh_deck_memory.json" in diff_txt and "+++ b/dsh_deck_memory.json" in diff_txt
        assert "cubic_v1" in diff_txt

        # Verify --apply backs up original and atomically replaces target
        bak_path = apply_memory_with_backup(mem_path, cand, bak_dir)
        assert bak_path is not None and bak_path.is_file()
        assert bak_path.read_bytes() == orig_bytes
        updated = json.loads(mem_path.read_text(encoding="utf-8"))
        assert any(d.get("id") == "cubic_v1" for d in updated["decks"])
        for d in updated["decks"]:
            tips = d.get("tips") or []
            assert len(tips) <= MAX_TIPS_PER_DECK
            assert sum(len(t) for t in tips) <= MAX_TOTAL_CHARS_PER_DECK

        report = {
            "self_test": "PASS",
            "records_parsed": len(records),
            "decks_curated": stats,
            "diff_lines": len(diff_txt.splitlines()),
            "backup_created": bak_path.name,
            "budgets": {"max_items": MAX_TIPS_PER_DECK, "max_total_chars": MAX_TOTAL_CHARS_PER_DECK},
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Curate DSH deck memory from post-duel reflections JSONL.")
    parser.add_argument("--deck", type=str, default="", help="Optional deck_key filter (omit to process all decks)")
    parser.add_argument("--reflections", type=str, default=DEFAULT_REFLECTIONS_PATH, help="Reflections JSONL path")
    parser.add_argument("--memory", type=str, default=DEFAULT_MEMORY_PATH, help="Target deck memory JSON path")
    parser.add_argument("--out", type=str, default=DEFAULT_OUT_PATH, help="Candidate output JSON path")
    parser.add_argument("--backup-dir", type=str, default=DEFAULT_BACKUP_DIR, help="Backup directory for --apply")
    parser.add_argument("--no-llm", action="store_true", help="Use pure rule-based dedup & frequency aggregation")
    parser.add_argument("--apply", action="store_true", help="Backup target memory and atomically apply candidate")
    parser.add_argument("--self-test", action="store_true", help="Run isolated temp-dir end-to-end self-test")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    ref_path = _resolve_path(args.reflections)
    mem_path = _resolve_path(args.memory)
    out_path = _resolve_path(args.out)
    bak_dir = _resolve_path(args.backup_dir)

    records = parse_reflection_lines(ref_path)
    if not records:
        print(json.dumps({"ok": True, "message": "未找到复盘记录", "reflections": str(ref_path)}, ensure_ascii=False))
        return 0

    groups = aggregate_by_deck(records, deck_filter=args.deck or None)
    if not groups:
        print(json.dumps({"ok": True, "message": f"未匹配到卡组 {args.deck} 的复盘记录"}, ensure_ascii=False))
        return 0

    orig_mem: Dict[str, Any] = {"version": 1, "decks": []}
    if mem_path.is_file():
        orig_mem = json.loads(mem_path.read_text(encoding="utf-8"))

    client = None
    if not args.no_llm:
        try:
            dsh = _import_dsh()
            cfg = dsh.load_deepseek_config(REPO_ROOT, model="deepseek-flash")
            if cfg.get("key_configured"):
                client = dsh.DeepSeekClient(
                    api_key=str(cfg["api_key"]),
                    base_url=str(cfg["base_url"]),
                    model=str(cfg["model"]),
                    timeout_s=float(cfg.get("timeout_s", 30.0)),
                    max_retries=1,
                )
        except Exception:
            client = None

    candidate, stats = build_candidate_memory(
        orig_mem,
        groups,
        use_llm=not bool(args.no_llm),
        client=client,
        max_items=MAX_TIPS_PER_DECK,
        max_total_chars=MAX_TOTAL_CHARS_PER_DECK,
    )
    _write_json_atomic(out_path, candidate)
    diff_txt = render_memory_diff(orig_mem, candidate, label=mem_path.name)
    print(f"=== 候选记忆已写入: {out_path} ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("=== Diff 预览 ===")
    print(diff_txt)

    if args.apply:
        bak_path = apply_memory_with_backup(mem_path, candidate, bak_dir)
        print(f"=== 已应用至: {mem_path} ===")
        if bak_path is not None:
            print(f"=== 原文件已备份至: {bak_path} ===")
    else:
        print("=== 安全提示: 未传入 --apply，未修改真实记忆文件。确认 Diff 无误后可加 --apply 应用。 ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
