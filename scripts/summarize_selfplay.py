#!/usr/bin/env python3
"""Summarize an unattended self-play work-dir into LATEST_REPORT.md."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                continue
    return round(total / (1024 * 1024), 2)


def _to_float(val: str | float | int | None, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _to_int(val: str | float | int | None, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _best_metric(rows: List[dict], key: str, higher_is_better: bool = True, ignore_neg: bool = False) -> Optional[dict]:
    valid = []
    for r in rows:
        raw = r.get(key)
        if raw is None or raw == "":
            continue
        v = _to_float(raw, float("nan"))
        if v != v:  # NaN
            continue
        if ignore_neg and v < 0:
            continue
        valid.append((v, r))
    if not valid:
        return None
    valid.sort(key=lambda x: x[0], reverse=higher_is_better)
    return {"value": valid[0][0], "iter": _to_int(valid[0][1].get("iter"))}


def _fmt_metric_trend(rows: List[dict], key: str, higher_is_better: bool = True, ignore_neg: bool = False, fmt: str = "{:.4f}") -> str:
    valid = [r for r in rows if r.get(key) not in (None, "") and (not ignore_neg or _to_float(r.get(key), -1.0) >= 0.0)]
    if not valid:
        return "N/A"
    first_v = _to_float(valid[0].get(key))
    last_v = _to_float(valid[-1].get(key))
    best = _best_metric(rows, key, higher_is_better=higher_is_better, ignore_neg=ignore_neg)
    if best is None:
        return "N/A"
    return f"{fmt.format(first_v)} → {fmt.format(last_v)}（历史最优 `{fmt.format(best['value'])}` @ iter `{best['iter']}`）"


def generate_report(work_dir: Path) -> Tuple[Path, str]:
    state_path = work_dir / "state.json"
    metrics_path = work_dir / "metrics.csv"
    models_dir = work_dir / "models"
    shards_dir = work_dir / "shards"
    runs_dir = work_dir / "runs"
    logs_dir = work_dir / "logs"

    state: dict = {}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))

    rows: List[dict] = []
    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = [dict(r) for r in reader if r.get("iter")]

    shards_mb = _dir_size_mb(shards_dir)
    runs_mb = _dir_size_mb(runs_dir)
    models_mb = _dir_size_mb(models_dir)
    logs_mb = _dir_size_mb(logs_dir)
    total_mb = _dir_size_mb(work_dir)
    residual_jsonls = len(list(work_dir.rglob("*.jsonl"))) if work_dir.exists() else 0

    champ_pt = models_dir / "champion.pt"
    champ_onnx = models_dir / "champion.onnx"
    pool_onnx = sorted((models_dir / "pool").glob("*.onnx")) if (models_dir / "pool").exists() else []

    cur_iter = _to_int(state.get("iter"), len(rows))
    champ_iter = _to_int(state.get("champion_iter"), 0)
    total_games = _to_int(state.get("total_games"), sum(_to_int(r.get("games_collected")) for r in rows))
    total_hours = round(_to_float(state.get("total_elapsed_sec"), 0.0) / 3600.0, 4)
    if total_hours == 0.0 and rows:
        total_hours = round(_to_float(rows[-1].get("elapsed_hours"), 0.0), 4)
    best_heur_state = _to_float(state.get("best_heuristic_wr"), -1.0)
    deck_pool_size = _to_int(rows[-1].get("deck_pool_size"), 1) if rows else 0
    latest_onnx_err = str(rows[-1].get("onnx_err", "N/A")) if rows else "N/A"
    now_str = dt.datetime.now().astimezone().isoformat(timespec="seconds")

    # Backward-compatible Phase 5 disaggregated metrics & PFSP league summary
    def _opt_pct(val: object) -> str:
        if val is None or val in ("", "N/A"):
            return "N/A"
        f = _to_float(val, -1.0)
        return "N/A" if f < 0.0 else f"{f * 100.0:.2f}%"

    latest_row = rows[-1] if rows else {}
    overall_wr_v = state.get("overall_winrate", latest_row.get("vs_heur_wr", None))
    first_wr_v = state.get("going_first_winrate", latest_row.get("going_first_winrate", None))
    second_wr_v = state.get("going_second_winrate", latest_row.get("going_second_winrate", None))
    holdout_wr_v = state.get("holdout_winrate", latest_row.get("holdout_heur_wr", None))
    avg_turns_v = state.get("avg_turns", latest_row.get("avg_turns", None))
    stall_rate_v = state.get("stall_timeout_rate", latest_row.get("stall_timeout_rate", None))
    throughput_v = state.get("rollout_throughput", latest_row.get("rollout_throughput", None))
    shuffle_from = state.get("shuffle_fixed_from_iter", None)
    league_summary = state.get("league_summary") if isinstance(state.get("league_summary"), dict) else {}
    if not league_summary:
        lp_path = work_dir / "league_pool.json"
        if lp_path.exists():
            try:
                lp_data = json.loads(lp_path.read_text(encoding="utf-8"))
                lp_entries = lp_data.get("entries", []) if isinstance(lp_data.get("entries"), list) else []
                ranked_lp = sorted(
                    [e for e in lp_entries if isinstance(e, dict)],
                    key=lambda x: (_to_float(x.get("winrate_vs_latest"), 0.5), -_to_int(x.get("games_played"), 0)),
                )
                league_summary = {
                    "pool_size": len(lp_entries),
                    "latest_elo": lp_data.get("latest_elo", 1000.0),
                    "hardest_opponents": ranked_lp[:3],
                }
            except Exception:
                league_summary = {}

    promoted_rows = [r for r in rows if _to_int(r.get("promoted")) == 1]
    recent_rows = rows[-10:]

    lines: List[str] = [
        f"# 自博弈训练成果摘要（`{work_dir.name}`）",
        "",
        f"> 生成时间：`{now_str}`  ",
        f"> 工作目录：`{work_dir.as_posix()}`",
        "",
        "## 1. 运行概览",
        "",
        "| 指标 | 数值 |",
        "| :--- | :--- |",
        f"| 当前已完成代数 | `{cur_iter}`（metrics 记录 `{len(rows)}` 行） |",
        f"| 累计采集对局数 | `{total_games}` |",
        f"| 卡组池规模 | `{deck_pool_size if deck_pool_size > 0 else 'N/A'}` |",
        f"| 真洗牌生效起始代次 | `{f'iter_{int(shuffle_from):04d}' if shuffle_from is not None else 'legacy/unknown'}` |",
        f"| 累计耗时 | `{total_hours:.4f}` 小时 |",
        f"| 当前 Champion 代次 | `iter_{champ_iter:04d}`（历史快照 `{len(pool_onnx)}` 个） |",
        f"| Champion 权重 | `{champ_pt.as_posix()}`（存在：`{champ_pt.exists()}`） |",
        f"| Champion ONNX | `{champ_onnx.as_posix()}`（存在：`{champ_onnx.exists()}`） |",
        f"| 状态文件记录最高 `vs_heur_wr` | `{best_heur_state:.4f}` |" if best_heur_state >= 0 else "| 状态文件记录最高 `vs_heur_wr` | `N/A` |",
        "",
        "## 1b. 分维赛制指标与 PFSP 联赛池",
        "",
        "| 指标 | 数值 |",
        "| :--- | :--- |",
        f"| `overall_winrate` | `{_opt_pct(overall_wr_v)}` |",
        f"| `going_first_winrate`（先手） | `{_opt_pct(first_wr_v)}` |",
        f"| `going_second_winrate`（后手） | `{_opt_pct(second_wr_v)}` |",
        f"| `holdout_winrate`（未见卡组） | `{_opt_pct(holdout_wr_v)}` |",
        f"| `avg_turns`（平均回合） | `{f'{_to_float(avg_turns_v):.2f}' if avg_turns_v not in (None, '', 'N/A') else 'N/A'}` |",
        f"| `stall_timeout_rate`（超回合截断率） | `{_opt_pct(stall_rate_v)}` |",
        f"| `rollout_throughput`（采样吞吐） | `{f'{_to_float(throughput_v):.2f} games/min' if throughput_v not in (None, '', 'N/A') else 'N/A'}` |",
        f"| PFSP 对手池规模 | `{league_summary.get('pool_size', len(pool_onnx))}`（Latest Elo: `{league_summary.get('latest_elo', 'N/A')}`） |",
        "",
    ]
    hardest_opps = league_summary.get("hardest_opponents") if isinstance(league_summary.get("hardest_opponents"), list) else []
    if hardest_opps:
        lines.extend([
            "**最难打的 Top-3 历史快照（PFSP）：**",
            "",
            "| checkpoint_id | tag | games | winrate_vs_latest | elo |",
            "|---|---|---:|---:|---:|",
        ])
        for ho in hardest_opps[:3]:
            if isinstance(ho, dict):
                lines.append(
                    f"| `{ho.get('checkpoint_id', '')}` | `{ho.get('tag', '')}` | "
                    f"{_to_int(ho.get('games_played', 0))} | {_to_float(ho.get('winrate_vs_latest', 0.5)):.4f} | "
                    f"{_to_float(ho.get('elo', 1000.0)):.1f} |"
                )
        lines.append("")
    lines.extend([
        "## 2. 晋级记录表（`promoted == 1`）",
        "",
    ])

    if promoted_rows:
        lines.extend([
            "| iter | timestamp | vs_champ_wr | vs_heur_wr | vs_rand_wr | holdout_heur_wr |",
            "|---:|---|---:|---:|---:|---:|",
        ])
        for r in promoted_rows:
            hold = r.get("holdout_heur_wr", "N/A")
            if hold in ("-1", "-1.0", "", None):
                hold = "N/A"
            lines.append(
                f"| {r.get('iter')} | {r.get('timestamp', '')} | {r.get('vs_champ_wr', '')} | "
                f"{r.get('vs_heur_wr', '')} | {r.get('vs_rand_wr', '')} | {hold} |"
            )
    else:
        lines.append("_暂无晋级记录（Champion 保持初始权重，门控正常生效）。_")

    lines.extend([
        "",
        "## 3. 趋势摘要（首代 → 末代 / 历史最优）",
        "",
        f"- **`vs_heur_wr`**：{_fmt_metric_trend(rows, 'vs_heur_wr', higher_is_better=True)}",
        f"- **`holdout_heur_wr`**：{_fmt_metric_trend(rows, 'holdout_heur_wr', higher_is_better=True, ignore_neg=True)}",
        f"- **`vs_rand_wr`**：{_fmt_metric_trend(rows, 'vs_rand_wr', higher_is_better=True)}",
        f"- **`best_val_loss`**：{_fmt_metric_trend(rows, 'best_val_loss', higher_is_better=False, fmt='{:.6f}')}",
        f"- **`val_acc`**：{_fmt_metric_trend(rows, 'val_acc', higher_is_better=True)}",
        "",
        "## 4. 健康度与磁盘检查",
        "",
        "| 检查项 | 状态 / 数值 |",
        "| :--- | :--- |",
        f"| 最新 ONNX 最大误差 | `{latest_onnx_err}`（要求 `< 5e-4`） |",
        f"| 残留临时 `.jsonl` 数量 | `{residual_jsonls}`（要求 `0`） |",
        f"| 目录总磁盘占用 | `{total_mb:.2f} MB` |",
        f"| 分片 `shards/` | `{shards_mb:.2f} MB` |",
        f"| 训练输出 `runs/` | `{runs_mb:.2f} MB` |",
        f"| 模型 `models/` | `{models_mb:.2f} MB` |",
        f"| 日志 `logs/` | `{logs_mb:.2f} MB` |",
        "",
        "## 5. 最近 10 代明细（`metrics.csv`）",
        "",
    ])

    if recent_rows:
        cols = [
            "iter",
            "games_collected",
            "total_games",
            "shard_samples",
            "pool_samples",
            "train_sec",
            "best_val_loss",
            "val_acc",
            "onnx_err",
            "vs_champ_wr",
            "vs_heur_wr",
            "vs_rand_wr",
            "holdout_heur_wr",
            "deck_pool_size",
            "promoted",
            "elapsed_hours",
        ]
        # Filter to columns actually present in CSV
        present_cols = [c for c in cols if any(c in r for r in recent_rows)]
        lines.append("| " + " | ".join(present_cols) + " |")
        lines.append("|" + "|".join("---:" for _ in present_cols) + "|")
        for r in recent_rows:
            lines.append("| " + " | ".join(str(r.get(c, "")) for c in present_cols) + " |")
    else:
        lines.append("_`metrics.csv` 暂无数据行。_")

    lines.append("")
    report_path = work_dir / "LATEST_REPORT.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = report_path.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    os.replace(tmp, report_path)

    brief = (
        f"[summary] report={report_path} iter={cur_iter} champion=iter_{champ_iter:04d} "
        f"games={total_games} hours={total_hours:.4f} promoted={len(promoted_rows)} "
        f"onnx_err={latest_onnx_err} residual_jsonl={residual_jsonls} disk={total_mb:.2f}MB"
    )
    return report_path, brief


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate LATEST_REPORT.md from self-play work-dir.")
    parser.add_argument("--work-dir", default="data/selfplay/ocg_meta_m75")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    if not work_dir.exists():
        raise FileNotFoundError(f"work-dir not found: {work_dir}")
    _, brief = generate_report(work_dir)
    print(brief, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
