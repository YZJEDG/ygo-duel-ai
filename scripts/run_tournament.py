#!/usr/bin/env python3
"""OCG World Championship tournament scheduler (BO3 + side-deck + Swiss + Top Cut)."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import os
import random
import re
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class Entrant:
    id: str
    name: str
    archetype: str
    category: str  # otk | ftk | reflect | control_meta
    deck: str
    agent: str  # onnx_pv | neural_search | ir_heuristic | random
    model: str = ""
    prefer_second: bool = False
    search_budget: int = 0
    search_max_ms: float = 0.0


@dataclass
class Standing:
    entrant_id: str
    match_wins: int = 0
    match_losses: int = 0
    match_draws: int = 0
    byes: int = 0
    game_wins: int = 0
    game_losses: int = 0
    game_draws: int = 0
    opponents: List[str] = field(default_factory=list)
    had_bye: bool = False

    @property
    def points(self) -> int:
        return self.match_wins * 3 + self.match_draws

    @property
    def played_matches(self) -> int:
        return self.match_wins + self.match_losses + self.match_draws - self.byes

    @property
    def match_wr_floor(self) -> float:
        denom = max(1, self.match_wins + self.match_losses + self.match_draws)
        return max(1.0 / 3.0, self.match_wins / denom)

    @property
    def game_wr_floor(self) -> float:
        total = self.game_wins + self.game_losses + self.game_draws
        if total <= 0:
            return 1.0 / 3.0
        return max(1.0 / 3.0, self.game_wins / total)


def _worker_env() -> dict:
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    return env


def _build_m8_stress_preset(model_path: str) -> List[Entrant]:
    specs = [
        ("tenpai_01", "Tenpai", "otk", "assets/decks/m8_stress/tenpai_01.ydk", True),
        ("lunalight_01", "Lunalight", "otk", "assets/decks/m8_stress/lunalight_01.ydk", False),
        ("mikanko_01", "Mikanko", "reflect", "assets/decks/m8_stress/mikanko_01.ydk", True),
        ("yubel_01", "Yubel", "reflect", "assets/decks/m8_stress/yubel_01.ydk", False),
        ("burn_ftk_01", "ChainBurn", "ftk", "assets/decks/m8_stress/burn_ftk_01.ydk", False),
        ("runick_01", "Runick", "control_meta", "assets/decks/m8_stress/runick_01.ydk", False),
        ("ryzeal_01", "Ryzeal", "control_meta", "assets/decks/m8_stress/ryzeal_01.ydk", False),
        ("labrynth_01", "Labrynth", "control_meta", "assets/decks/m8_stress/labrynth_01.ydk", False),
    ]
    entrants: List[Entrant] = []
    for slug, arch, cat, dk, pref_sec in specs:
        entrants.append(
            Entrant(
                id=f"pv_{slug}",
                name=f"ONNX_{arch}",
                archetype=arch,
                category=cat,
                deck=dk,
                agent="onnx_pv",
                model=model_path,
                prefer_second=pref_sec,
            )
        )
        entrants.append(
            Entrant(
                id=f"hr_{slug}",
                name=f"Heur_{arch}",
                archetype=arch,
                category=cat,
                deck=dk,
                agent="ir_heuristic",
                model="",
                prefer_second=pref_sec,
            )
        )
    return entrants


def _build_m9_verify_preset(legacy_model: str, teacher_model: str) -> List[Entrant]:
    specs = [
        ("tenpai_01", "Tenpai", "otk", "assets/decks/m8_stress/tenpai_01.ydk", True),
        ("mikanko_01", "Mikanko", "reflect", "assets/decks/m8_stress/mikanko_01.ydk", True),
        ("labrynth_01", "Labrynth", "control_meta", "assets/decks/m8_stress/labrynth_01.ydk", False),
        ("ryzeal_01", "Ryzeal", "control_meta", "assets/decks/m8_stress/ryzeal_01.ydk", False),
    ]
    entrants: List[Entrant] = []
    for slug, arch, cat, dk, pref_sec in specs:
        entrants.append(
            Entrant(
                id=f"t4m_pv_{slug}",
                name=f"Teacher4M_PV_{arch}",
                archetype=arch,
                category=cat,
                deck=dk,
                agent="onnx_pv",
                model=teacher_model,
                prefer_second=pref_sec,
            )
        )
        entrants.append(
            Entrant(
                id=f"t4m_puct_{slug}",
                name=f"Teacher4M_PUCT_{arch}",
                archetype=arch,
                category=cat,
                deck=dk,
                agent="neural_search",
                model=teacher_model,
                prefer_second=pref_sec,
                search_budget=8,
                search_max_ms=40.0,
            )
        )
        entrants.append(
            Entrant(
                id=f"v1_pv_{slug}",
                name=f"Legacy084M_{arch}",
                archetype=arch,
                category=cat,
                deck=dk,
                agent="onnx_pv",
                model=legacy_model,
                prefer_second=pref_sec,
            )
        )
        entrants.append(
            Entrant(
                id=f"hr_{slug}",
                name=f"Heur_{arch}",
                archetype=arch,
                category=cat,
                deck=dk,
                agent="ir_heuristic",
                model="",
                prefer_second=pref_sec,
            )
        )
    return entrants


def _load_entrants_from_json(cfg_path: Path) -> List[Entrant]:
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    items = raw["entrants"] if isinstance(raw, dict) and "entrants" in raw else raw
    entrants: List[Entrant] = []
    for item in items:
        entrants.append(
            Entrant(
                id=str(item["id"]),
                name=str(item.get("name", item["id"])),
                archetype=str(item.get("archetype", "unknown")),
                category=str(item.get("category", "control_meta")),
                deck=str(item["deck"]),
                agent=str(item["agent"]),
                model=str(item.get("model", "")),
                prefer_second=bool(item.get("prefer_second", False)),
                search_budget=int(item.get("search_budget", 0)),
                search_max_ms=float(item.get("search_max_ms", 0.0)),
            )
        )
    return entrants


def _compute_tiebreakers(standings: Dict[str, Standing]) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    omw: Dict[str, float] = {}
    gw: Dict[str, float] = {}
    for eid, st in standings.items():
        gw[eid] = st.game_wr_floor
        if st.opponents:
            omw[eid] = sum(standings[oid].match_wr_floor for oid in st.opponents) / len(st.opponents)
        else:
            omw[eid] = 1.0 / 3.0
    oomw: Dict[str, float] = {}
    for eid, st in standings.items():
        if st.opponents:
            oomw[eid] = sum(omw[oid] for oid in st.opponents) / len(st.opponents)
        else:
            oomw[eid] = 1.0 / 3.0
    return omw, oomw, gw


def _rank_entrants(standings: Dict[str, Standing]) -> List[Tuple[str, float, float, float]]:
    omw, oomw, gw = _compute_tiebreakers(standings)
    ids = list(standings.keys())
    ids.sort(
        key=lambda eid: (
            standings[eid].points,
            round(omw[eid], 8),
            round(oomw[eid], 8),
            round(gw[eid], 8),
            standings[eid].game_wins,
            eid,
        ),
        reverse=True,
    )
    return [(eid, omw[eid], oomw[eid], gw[eid]) for eid in ids]


def _swiss_pair_round(
    standings: Dict[str, Standing],
    played_pairs: Set[frozenset],
    rng: random.Random,
) -> Tuple[List[Tuple[str, str]], Optional[str]]:
    # Group by points, deterministically shuffle within each score bracket
    by_pts: Dict[int, List[str]] = defaultdict(list)
    for eid, st in standings.items():
        by_pts[st.points].append(eid)
    ordered: List[str] = []
    for pts in sorted(by_pts.keys(), reverse=True):
        grp = by_pts[pts][:]
        rng.shuffle(grp)
        ordered.extend(grp)

    bye_id: Optional[str] = None
    if len(ordered) % 2 == 1:
        for idx in range(len(ordered) - 1, -1, -1):
            cand = ordered[idx]
            if not standings[cand].had_bye:
                bye_id = ordered.pop(idx)
                break
        if bye_id is None:
            bye_id = ordered.pop()

    def backtrack(pool: List[str]) -> Optional[List[Tuple[str, str]]]:
        if not pool:
            return []
        a = pool[0]
        for i in range(1, len(pool)):
            b = pool[i]
            if frozenset((a, b)) in played_pairs:
                continue
            rest = pool[1:i] + pool[i + 1 :]
            sub = backtrack(rest)
            if sub is not None:
                return [(a, b)] + sub
        return None

    pairs = backtrack(ordered)
    if pairs is None:
        # Fallback if graph becomes tight in late rounds
        pairs = [(ordered[i], ordered[i + 1]) for i in range(0, len(ordered), 2)]
    return pairs, bye_id


def _format_cmd(cmd: List[str]) -> str:
    parts = []
    for tok in cmd:
        if " " in tok or "\t" in tok:
            parts.append(f'"{tok}"')
        else:
            parts.append(tok)
    return " ".join(parts)


def _extract_error_lines(stderr_text: str) -> List[str]:
    if not stderr_text:
        return []
    lines = [ln.strip() for ln in stderr_text.splitlines() if "[ocgcore error]" in ln]
    if not lines and stderr_text.strip():
        lines = [stderr_text.strip()[-600:]]
    return lines


def _cluster_error_key(msg: str) -> str:
    m = re.search(r"(c\d+\.lua(?::\d+)?)", msg)
    if m:
        return m.group(1)
    m2 = re.search(r"([a-zA-Z_][a-zA-Z0-9_]*\.lua(?::\d+)?)", msg)
    if m2:
        return m2.group(1)
    return re.sub(r"\d+", "#", msg)[:90]


def _run_bo3_match(
    harness: str,
    a: Entrant,
    b: Entrant,
    seed: int,
    stage: str,
    round_idx: int,
    match_label: str,
    replay_dir: Optional[Path] = None,
    max_turns: int = 0,
) -> dict:
    cmd = [
        harness,
        "--match-format", "bo3",
        "--matches", "1",
        "--enable-side",
        "--nn-temp", "0.0",
        "--seed", str(seed),
        "--deck0", a.deck,
        "--deck1", b.deck,
        "--p0-agent", a.agent,
        "--p1-agent", b.agent,
    ]
    if max_turns > 0:
        cmd.extend(["--max-turns", str(max_turns)])
    if replay_dir is not None:
        cmd.extend(["--dump-replay-dir", str(replay_dir)])
    if a.agent in ("onnx_pv", "neural_search"):
        cmd.extend(["--p0-onnx-model", a.model])
    if b.agent in ("onnx_pv", "neural_search"):
        cmd.extend(["--p1-onnx-model", b.model])
    if a.agent == "neural_search" or b.agent == "neural_search":
        sb = max(a.search_budget, b.search_budget) or 8
        sm = max(a.search_max_ms, b.search_max_ms) or 40.0
        cmd.extend(["--search-budget", str(sb), "--search-max-ms", f"{sm:.2f}"])
    if a.prefer_second:
        cmd.append("--p0-prefer-second")
    if b.prefer_second:
        cmd.append("--p1-prefer-second")

    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_worker_env(),
    )
    wall_s = round(time.monotonic() - t0, 3)
    stderr_lines = _extract_error_lines(proc.stderr)
    cmd_str = _format_cmd(cmd)

    anomalies: List[dict] = []
    if proc.returncode != 0:
        anomalies.append({
            "type": "nonzero_exit",
            "stage": stage,
            "round": round_idx,
            "match_label": match_label,
            "a": a.id,
            "b": b.id,
            "rc": proc.returncode,
            "errors": stderr_lines,
            "repro_cmd": cmd_str,
        })
        return {
            "stage": stage,
            "round": round_idx,
            "label": match_label,
            "a_id": a.id,
            "b_id": b.id,
            "seed": seed,
            "wall_s": wall_s,
            "repro_cmd": cmd_str,
            "error": f"rc={proc.returncode}",
            "stderr_lines": stderr_lines,
            "anomalies": anomalies,
            "a_match_wins": 0,
            "b_match_wins": 0,
            "match_draws": 1,
            "a_game_wins": 0,
            "b_game_wins": 0,
            "game_draws": 0,
            "game_records": [],
            "script_errors": 0,
            "retry_count": 0,
            "fog_of_war_violations": 0,
            "loop_breaks": 0,
        }

    data = json.loads(proc.stdout.strip())
    script_err = int(data.get("script_errors", 0))
    retries = int(data.get("retry_count", 0))
    fow = int(data.get("fog_of_war_violations", 0))
    m_draws = int(data.get("match_draws", 0))
    g_draws = int(data.get("draws_or_unresolved", 0))
    game_records = list(data.get("game_records", []))
    max_dec = max((int(gr.get("decisions", 0)) for gr in game_records), default=0)

    if script_err > 0:
        anomalies.append({
            "type": "script_errors",
            "stage": stage,
            "round": round_idx,
            "match_label": match_label,
            "a": a.id,
            "b": b.id,
            "count": script_err,
            "errors": stderr_lines,
            "repro_cmd": cmd_str,
        })
    if retries > 0:
        anomalies.append({
            "type": "retry_count",
            "stage": stage,
            "round": round_idx,
            "match_label": match_label,
            "a": a.id,
            "b": b.id,
            "count": retries,
            "last_retry_msg": data.get("last_retry_msg", ""),
            "repro_cmd": cmd_str,
        })
    if fow > 0:
        anomalies.append({
            "type": "fog_of_war_violations",
            "stage": stage,
            "round": round_idx,
            "match_label": match_label,
            "a": a.id,
            "b": b.id,
            "count": fow,
            "repro_cmd": cmd_str,
        })
    if m_draws > 0 or g_draws > 0:
        anomalies.append({
            "type": "draw_or_unresolved",
            "stage": stage,
            "round": round_idx,
            "match_label": match_label,
            "a": a.id,
            "b": b.id,
            "match_draws": m_draws,
            "game_draws": g_draws,
            "repro_cmd": cmd_str,
        })
    if max_dec > 400:
        anomalies.append({
            "type": "high_decisions",
            "stage": stage,
            "round": round_idx,
            "match_label": match_label,
            "a": a.id,
            "b": b.id,
            "max_decisions": max_dec,
            "repro_cmd": cmd_str,
        })

    return {
        "stage": stage,
        "round": round_idx,
        "label": match_label,
        "a_id": a.id,
        "b_id": b.id,
        "seed": seed,
        "wall_s": wall_s,
        "repro_cmd": cmd_str,
        "a_match_wins": int(data.get("agent_a_match_wins", 0)),
        "b_match_wins": int(data.get("agent_b_match_wins", 0)),
        "match_draws": m_draws,
        "a_game_wins": int(data.get("agent_a_wins", 0)),
        "b_game_wins": int(data.get("agent_b_wins", 0)),
        "game_draws": g_draws,
        "game_records": game_records,
        "going_first_wins_a": int(data.get("going_first_wins_a", 0)),
        "going_first_games_a": int(data.get("going_first_games_a", 0)),
        "going_second_wins_a": int(data.get("going_second_wins_a", 0)),
        "going_second_games_a": int(data.get("going_second_games_a", 0)),
        "stall_timeout_count": int(data.get("stall_timeout_count", 0)),
        "replay_files": [str(g.get("replay_file", "")) for g in game_records if g.get("replay_file")],
        "script_errors": script_err,
        "retry_count": retries,
        "fog_of_war_violations": fow,
        "loop_breaks": int(data.get("loop_breaks", 0)),
        "search_calls": int(data.get("search_calls", 0)),
        "leaf_evals": int(data.get("leaf_evals", 0)),
        "tt_hits": int(data.get("tt_hits", 0)),
        "folded_actions": int(data.get("folded_actions", 0)),
        "elided_searches": int(data.get("elided_searches", 0)),
        "total_search_ms": float(data.get("total_search_ms", 0.0)),
        "stderr_lines": stderr_lines,
        "anomalies": anomalies,
    }


def _top_cut_order(k: int) -> List[Tuple[int, int]]:
    if k == 8:
        return [(0, 7), (3, 4), (1, 6), (2, 5)]
    if k == 4:
        return [(0, 3), (1, 2)]
    if k == 2:
        return [(0, 1)]
    raise ValueError(f"Unsupported --top-cut value: {k} (supported: 0, 2, 4, 8)")


def _pct(num: int, den: int) -> str:
    if den <= 0:
        return "N/A"
    return f"{100.0 * num / den:.2f}%"


def _build_report_md(
    title: str,
    entrants: Dict[str, Entrant],
    standings: Dict[str, Standing],
    ranked: List[Tuple[str, float, float, float]],
    all_matches: List[dict],
    top_cut_rounds: List[dict],
    champion_id: Optional[str],
    anomalies: List[dict],
    wall_s: float,
    swiss_rounds: int,
    top_cut: int,
) -> str:
    now_iso = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    total_matches = len(all_matches)
    total_games = sum(len(m["game_records"]) for m in all_matches)
    total_script_err = sum(m["script_errors"] for m in all_matches)
    total_retry = sum(m["retry_count"] for m in all_matches)
    total_fow = sum(m["fog_of_war_violations"] for m in all_matches)
    total_loop_breaks = sum(m["loop_breaks"] for m in all_matches)
    total_search_calls = sum(int(m.get("search_calls", 0)) for m in all_matches)
    total_leaf_evals = sum(int(m.get("leaf_evals", 0)) for m in all_matches)
    total_tt_hits = sum(int(m.get("tt_hits", 0)) for m in all_matches)
    total_folded = sum(int(m.get("folded_actions", 0)) for m in all_matches)
    total_elided = sum(int(m.get("elided_searches", 0)) for m in all_matches)
    total_search_ms = sum(float(m.get("total_search_ms", 0.0)) for m in all_matches)
    tt_rate = (100.0 * total_tt_hits / total_leaf_evals) if total_leaf_evals > 0 else 0.0
    total_g_draws = sum(m["game_draws"] for m in all_matches)

    lines: List[str] = [
        f"# {title}",
        "",
        f"> 生成时间：`{now_iso}` | 赛制：`BO3 + 15张副卡组换备 + {swiss_rounds}轮瑞士轮 + Top {top_cut}`",
        "",
        "## 1. 赛程概览与硬不变量",
        "",
        "| 指标 | 数值 |",
        "| :--- | :--- |",
        f"| 参赛席位 | `{len(entrants)}` |",
        f"| 总 Match 数 / 总小局数 | `{total_matches}` / `{total_games}` |",
        f"| 总耗时 | `{wall_s:.2f} s` |",
        f"| 总冠军 | `{entrants[champion_id].name} ({champion_id})` |" if champion_id else "| 总冠军 | `N/A` |",
        f"| `script_errors` | `{total_script_err}` |",
        f"| `retry_count` | `{total_retry}` |",
        f"| `fog_of_war_violations` | `{total_fow}` |",
        f"| 平局/未决小局 | `{total_g_draws}` |",
        f"| `loop_breaks` 总次数 | `{total_loop_breaks}` |",
        f"| `search_calls` / `leaf_evals` | `{total_search_calls}` / `{total_leaf_evals}` |",
        f"| `tt_hits` (命中率) | `{total_tt_hits}` (`{tt_rate:.2f}%`) |",
        f"| `folded_actions` / `elided_searches` | `{total_folded}` / `{total_elided}` |",
        f"| `total_search_ms` | `{total_search_ms:.1f} ms` |",
        f"| 记录异常条目数（`anomalies.json`） | `{len(anomalies)}` |",
        "",
        "## 2. 瑞士轮最终积分榜（Konami 官方小分）",
        "",
        "| 排名 | 席位 | 卡组类别 | 模型 | 胜-负-平 | 积分 | OMW% | OOMW% | GW% |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for rank, (eid, omw, oomw, gw) in enumerate(ranked, 1):
        e = entrants[eid]
        st = standings[eid]
        lines.append(
            f"| {rank} | {e.name} (`{eid}`) | `{e.category}` | `{e.agent}` | "
            f"{st.match_wins}-{st.match_losses}-{st.match_draws} | {st.points} | "
            f"{100*omw:.2f}% | {100*oomw:.2f}% | {100*gw:.2f}% |"
        )

    if top_cut_rounds:
        lines.extend(["", "## 3. Top Cut 淘汰赛对阵树", ""])
        for tr in top_cut_rounds:
            lines.append(f"### {tr['name']}")
            for m in tr["matches"]:
                ea = entrants[m["a_id"]].name
                eb = entrants[m["b_id"]].name
                wn = entrants[m["winner_id"]].name
                tie_note = " ⚠️ **平局按瑞士轮高排名晋级**" if m.get("tiebreak_by_seed") else ""
                lines.append(
                    f"- **{ea}** vs **{eb}** → `{m['a_game_wins']}-{m['b_game_wins']}` "
                    f"（晋级：**{wn}**）{tie_note}"
                )
            lines.append("")

    # M8 OTK / FTK Slices
    def aggregate_slice(filter_fn) -> dict:
        m_w = m_l = m_d = 0
        g_w = g_l = g_d = 0
        first_w = first_n = sec_w = sec_n = 0
        t1 = t2 = 0
        turns_sum = dec_sum = swap_sum = lb_sum = 0
        g_n = 0
        for m in all_matches:
            ea = entrants[m["a_id"]]
            eb = entrants[m["b_id"]]
            for side, me in ((0, ea), (1, eb)):
                if not filter_fn(me):
                    continue
                if side == 0:
                    m_w += m["a_match_wins"]
                    m_l += m["b_match_wins"]
                else:
                    m_w += m["b_match_wins"]
                    m_l += m["a_match_wins"]
                m_d += m["match_draws"]
                for gr in m["game_records"]:
                    g_n += 1
                    w_ag = int(gr.get("winner_agent", -1))
                    f_ag = int(gr.get("first_agent", 0))
                    is_first = (f_ag == side)
                    if w_ag == side:
                        g_w += 1
                        if is_first:
                            first_w += 1
                        else:
                            sec_w += 1
                    elif w_ag == (1 - side):
                        g_l += 1
                    else:
                        g_d += 1
                    if is_first:
                        first_n += 1
                    else:
                        sec_n += 1
                    if gr.get("t1_finish") and w_ag == side:
                        t1 += 1
                    if gr.get("t2_finish") and w_ag == side:
                        t2 += 1
                    turns_sum += int(gr.get("turns", 0))
                    dec_sum += int(gr.get("decisions", 0))
                    swap_sum += int(gr.get("side_swaps_a" if side == 0 else "side_swaps_b", 0))
                    lb_key = "loop_breaks_a" if side == 0 else "loop_breaks_b"
                    lb_sum += int(gr.get(lb_key, 0))
        return {
            "m_w": m_w, "m_l": m_l, "m_d": m_d,
            "g_w": g_w, "g_l": g_l, "g_d": g_d, "g_n": g_n,
            "first_w": first_w, "first_n": first_n,
            "sec_w": sec_w, "sec_n": sec_n,
            "t1": t1, "t2": t2,
            "avg_turns": turns_sum / max(1, g_n),
            "avg_dec": dec_sum / max(1, g_n),
            "avg_swaps": swap_sum / max(1, g_n),
            "lb": lb_sum,
        }

    lines.extend([
        "## 4. M8 OTK/FTK 专项切片",
        "",
        "### 按卡组类别",
        "| 类别 | Match 胜率 | 先手小局胜率 | 后手小局胜率 | T1 胜率(FTK) | T2 胜率(OTK) | 平均回合 | 平均决策 | 局均换备 | `loop_breaks` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cat in sorted({e.category for e in entrants.values()}):
        s = aggregate_slice(lambda e, c=cat: e.category == c)
        lines.append(
            f"| `{cat}` | {_pct(s['m_w'], s['m_w']+s['m_l']+s['m_d'])} ({s['m_w']}/{s['m_w']+s['m_l']+s['m_d']}) | "
            f"{_pct(s['first_w'], s['first_n'])} | {_pct(s['sec_w'], s['sec_n'])} | "
            f"{_pct(s['t1'], s['g_n'])} | {_pct(s['t2'], s['g_n'])} | "
            f"{s['avg_turns']:.2f} | {s['avg_dec']:.1f} | {s['avg_swaps']:.2f} | {s['lb']} |"
        )

    lines.extend([
        "",
        "### 按模型 Agent",
        "| Agent | Match 胜率 | 先手小局胜率 | 后手小局胜率 | T1 胜率(FTK) | T2 胜率(OTK) | 平均回合 | 平均决策 | 局均换备 | `loop_breaks` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for ag in sorted({e.agent for e in entrants.values()}):
        s = aggregate_slice(lambda e, a=ag: e.agent == a)
        lines.append(
            f"| `{ag}` | {_pct(s['m_w'], s['m_w']+s['m_l']+s['m_d'])} ({s['m_w']}/{s['m_w']+s['m_l']+s['m_d']}) | "
            f"{_pct(s['first_w'], s['first_n'])} | {_pct(s['sec_w'], s['sec_n'])} | "
            f"{_pct(s['t1'], s['g_n'])} | {_pct(s['t2'], s['g_n'])} | "
            f"{s['avg_turns']:.2f} | {s['avg_dec']:.1f} | {s['avg_swaps']:.2f} | {s['lb']} |"
        )

    lines.extend(["", "## 5. 引擎边界体检与异常聚类", ""])
    if not anomalies:
        lines.append("- **零异常**：全程 `script_errors=0 / retry_count=0 / fog_of_war_violations=0 / draws=0`，且无 `decisions > 400` 异常对局。")
    else:
        type_counts = Counter(a["type"] for a in anomalies)
        hard_cnt = sum(
            1 for a in anomalies if a["type"] in ("nonzero_exit", "script_errors", "retry_count", "fog_of_war_violations")
        )
        lines.append(
            f"- 硬违例：`{hard_cnt}` 条 | 提示/长对局等条目总计：`{len(anomalies)}` 条，分类：`{dict(type_counts)}`"
        )
        err_clusters = Counter()
        for a in anomalies:
            for msg in a.get("errors", []):
                err_clusters[_cluster_error_key(msg)] += 1
        if err_clusters:
            lines.extend(["", "| `[ocgcore error]` 聚类 | 出现次数 |", "| :--- | ---: |"])
            for k, cnt in err_clusters.most_common(20):
                lines.append(f"| `{k}` | {cnt} |")
        lines.extend(["", "详细最小复现命令见同目录 `anomalies.json`。"])

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run OCG World Championship BO3 Swiss + Top Cut tournament.")
    parser.add_argument("--preset", type=str, default="m8_stress", choices=["m8_stress", "m9_verify", ""])
    parser.add_argument("--config", type=str, default="", help="Optional JSON entrant config overriding --preset")
    parser.add_argument("--model", type=str, default="data/selfplay/ocg_meta_m75/models/champion.onnx")
    parser.add_argument("--teacher-model", type=str, default="data/runs/m9_teacher_4m_smoke/model.onnx")
    parser.add_argument("--harness", type=str, default="build/headless_harness.exe")
    parser.add_argument("--out-dir", type=str, default="data/eval/m8_tournament")
    parser.add_argument("--swiss-rounds", type=int, default=0, help="0 = auto ceil(log2(N))")
    parser.add_argument("--top-cut", type=int, default=8, choices=[0, 2, 4, 8])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261280)
    parser.add_argument("--max-turns", type=int, default=0, help="Optional hard turn limit (0=harness default)")
    parser.add_argument("--export-replays", action="store_true", default=True, help="Export Top-Cut .yrp3d replays")
    parser.add_argument("--no-export-replays", action="store_false", dest="export_replays")
    parser.add_argument("--allow-anomalies", action="store_true")
    args = parser.parse_args()

    if args.config:
        entrant_list = _load_entrants_from_json(Path(args.config))
        title = f"OCG 世界赛战报（自定义配置：`{Path(args.config).name}`）"
    elif args.preset == "m9_verify":
        entrant_list = _build_m9_verify_preset(args.model, args.teacher_model)
        title = "OCG 世界赛战报（M9 验兵：16 席位 Teacher4M PV / Teacher4M PUCT / Legacy 0.84M / IR Heuristic）"
    else:
        entrant_list = _build_m8_stress_preset(args.model)
        title = "OCG 世界赛战报（M8 极限考场：16 席位 `onnx_pv` vs `ir_heuristic`）"

    if len(entrant_list) < 2:
        raise ValueError("Need at least 2 entrants.")
    if args.top_cut > len(entrant_list):
        raise ValueError(f"--top-cut {args.top_cut} exceeds entrants count {len(entrant_list)}")

    entrants: Dict[str, Entrant] = {e.id: e for e in entrant_list}
    standings: Dict[str, Standing] = {e.id: Standing(entrant_id=e.id) for e in entrant_list}
    swiss_rounds = args.swiss_rounds if args.swiss_rounds > 0 else int(math.ceil(math.log2(len(entrant_list))))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    played_pairs: Set[frozenset] = set()
    all_matches: List[dict] = []
    all_anomalies: List[dict] = []
    top_cut_rounds_out: List[dict] = []

    t0 = time.monotonic()
    print(
        f"[tournament] entrants={len(entrant_list)} swiss_rounds={swiss_rounds} "
        f"top_cut={args.top_cut} workers={args.workers} allow_anomalies={args.allow_anomalies}",
        flush=True,
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        # 1. Swiss Rounds
        for r in range(1, swiss_rounds + 1):
            pairs, bye_id = _swiss_pair_round(standings, played_pairs, rng)
            print(f"\n=== Swiss Round {r}/{swiss_rounds} ({len(pairs)} BO3 matches, bye={bye_id}) ===", flush=True)
            if bye_id is not None:
                st = standings[bye_id]
                st.match_wins += 1
                st.byes += 1
                st.had_bye = True

            futs = []
            for mi, (aid, bid) in enumerate(pairs):
                played_pairs.add(frozenset((aid, bid)))
                mseed = args.seed + r * 10000 + mi * 101
                futs.append(
                    ex.submit(
                        _run_bo3_match,
                        args.harness,
                        entrants[aid],
                        entrants[bid],
                        mseed,
                        "swiss",
                        r,
                        f"S{r}-M{mi+1}",
                        replay_dir=None,
                        max_turns=args.max_turns,
                    )
                )

            round_results = [f.result() for f in concurrent.futures.as_completed(futs)]
            round_results.sort(key=lambda x: x["label"])
            for res in round_results:
                all_matches.append(res)
                all_anomalies.extend(res["anomalies"])
                sta = standings[res["a_id"]]
                stb = standings[res["b_id"]]
                sta.opponents.append(res["b_id"])
                stb.opponents.append(res["a_id"])
                sta.game_wins += res["a_game_wins"]
                sta.game_losses += res["b_game_wins"]
                sta.game_draws += res["game_draws"]
                stb.game_wins += res["b_game_wins"]
                stb.game_losses += res["a_game_wins"]
                stb.game_draws += res["game_draws"]
                if res["a_match_wins"] > res["b_match_wins"]:
                    sta.match_wins += 1
                    stb.match_losses += 1
                elif res["b_match_wins"] > res["a_match_wins"]:
                    stb.match_wins += 1
                    sta.match_losses += 1
                else:
                    sta.match_draws += 1
                    stb.match_draws += 1
                print(
                    f"  [{res['label']}] {entrants[res['a_id']].name} vs {entrants[res['b_id']].name} "
                    f"-> {res['a_game_wins']}-{res['b_game_wins']} (draws={res['game_draws']}, "
                    f"err={res['script_errors']}, lb={res['loop_breaks']}, t={res['wall_s']:.1f}s)",
                    flush=True,
                )

        ranked = _rank_entrants(standings)
        seed_rank = {eid: idx for idx, (eid, *_rest) in enumerate(ranked)}

        # 2. Top Cut Single Elimination
        champion_id: Optional[str] = ranked[0][0]
        if args.top_cut > 0:
            bracket_ids = [eid for eid, *_rest in ranked[: args.top_cut]]
            pairs_idx = _top_cut_order(args.top_cut)
            cur_pairs = [(bracket_ids[i], bracket_ids[j]) for i, j in pairs_idx]
            tc_round = 1
            while cur_pairs:
                stage_name = {
                    4: "Quarterfinals (Top 8)",
                    2: "Semifinals (Top 4)",
                    1: "Grand Final",
                }.get(len(cur_pairs), f"Top Cut R{tc_round}")
                print(f"\n=== {stage_name} ===", flush=True)
                futs = []
                for mi, (aid, bid) in enumerate(cur_pairs):
                    mseed = args.seed + 900000 + tc_round * 10000 + mi * 131
                    futs.append(
                        ex.submit(
                            _run_bo3_match,
                            args.harness,
                            entrants[aid],
                            entrants[bid],
                            mseed,
                            "top_cut",
                            tc_round,
                            f"TC{tc_round}-M{mi+1}",
                            replay_dir=(out_dir / "replays" / f"TC{tc_round}-M{mi+1}") if args.export_replays else None,
                            max_turns=args.max_turns,
                        )
                    )
                tc_results = [f.result() for f in concurrent.futures.as_completed(futs)]
                tc_results.sort(key=lambda x: x["label"])
                next_winners: List[str] = []
                stage_records: List[dict] = []
                for res in tc_results:
                    all_matches.append(res)
                    all_anomalies.extend(res["anomalies"])
                    tiebreak_by_seed = False
                    if res["a_match_wins"] > res["b_match_wins"]:
                        winner_id = res["a_id"]
                    elif res["b_match_wins"] > res["a_match_wins"]:
                        winner_id = res["b_id"]
                    else:
                        tiebreak_by_seed = True
                        winner_id = res["a_id"] if seed_rank[res["a_id"]] < seed_rank[res["b_id"]] else res["b_id"]
                    res["winner_id"] = winner_id
                    res["tiebreak_by_seed"] = tiebreak_by_seed
                    stage_records.append(res)
                    next_winners.append(winner_id)
                    print(
                        f"  [{res['label']}] {entrants[res['a_id']].name} vs {entrants[res['b_id']].name} "
                        f"-> {res['a_game_wins']}-{res['b_game_wins']} | advance={entrants[winner_id].name}"
                        f"{' (tiebreak)' if tiebreak_by_seed else ''}",
                        flush=True,
                    )
                top_cut_rounds_out.append({"name": stage_name, "matches": stage_records})
                if len(next_winners) == 1:
                    champion_id = next_winners[0]
                    break
                cur_pairs = [(next_winners[i], next_winners[i + 1]) for i in range(0, len(next_winners), 2)]
                tc_round += 1

    wall_s = time.monotonic() - t0
    report_md = _build_report_md(
        title=title,
        entrants=entrants,
        standings=standings,
        ranked=ranked,
        all_matches=all_matches,
        top_cut_rounds=top_cut_rounds_out,
        champion_id=champion_id,
        anomalies=all_anomalies,
        wall_s=wall_s,
        swiss_rounds=swiss_rounds,
        top_cut=args.top_cut,
    )

    all_replays: List[str] = []
    for m in all_matches:
        all_replays.extend(m.get("replay_files", []))

    results_payload = {
        "title": title,
        "swiss_rounds": swiss_rounds,
        "top_cut": args.top_cut,
        "champion_id": champion_id,
        "wall_s": round(wall_s, 3),
        "replay_files": all_replays,
        "ranked": [
            {
                "rank": idx + 1,
                "id": eid,
                "name": entrants[eid].name,
                "category": entrants[eid].category,
                "agent": entrants[eid].agent,
                "points": standings[eid].points,
                "record": f"{standings[eid].match_wins}-{standings[eid].match_losses}-{standings[eid].match_draws}",
                "omw": round(omw, 6),
                "oomw": round(oomw, 6),
                "gw": round(gw, 6),
            }
            for idx, (eid, omw, oomw, gw) in enumerate(ranked)
        ],
        "top_cut_rounds": top_cut_rounds_out,
        "matches": all_matches,
    }
    (out_dir / "results.json").write_text(json.dumps(results_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "anomalies.json").write_text(json.dumps(all_anomalies, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "REPORT.md").write_text(report_md, encoding="utf-8")

    hard_violations = sum(
        1 for a in all_anomalies if a["type"] in ("nonzero_exit", "script_errors", "retry_count", "fog_of_war_violations")
    )
    print(
        f"\n[done] champion={entrants[champion_id].name if champion_id else 'N/A'} "
        f"matches={len(all_matches)} anomalies={len(all_anomalies)} hard_violations={hard_violations} "
        f"wall={wall_s:.1f}s report={out_dir / 'REPORT.md'}",
        flush=True,
    )
    if hard_violations > 0 and not args.allow_anomalies:
        print("[fail] Strict mode detected hard invariant violations. See anomalies.json.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
