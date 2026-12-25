#!/usr/bin/env python3
"""Unit tests & isolated end-to-end smoke test for Phase 0-5 decoupled league pipeline.

All temporary artifacts are written under tmp/test_shuffle_and_league and cleaned up
automatically. Never modifies data/selfplay/ live weights or reports.
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = REPO_ROOT / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from deck_manager import DeckTierPool  # noqa: E402
from league_manager import LeagueManager, pfsp_weight  # noqa: E402
from parse_yrp_to_jsonl import is_yrp3d_bytes, parse_yrp3d_bytes  # noqa: E402
from run_selfplay_loop import (  # noqa: E402
    LeagueConfig,
    _derive_seed64,
    _evaluate_promotion_gate,
    _filter_clean_shards,
)
from summarize_selfplay import generate_report  # noqa: E402
import ygo_webui  # noqa: E402


def test_league_manager(tmp_root: Path) -> None:
    # 1. PFSP weight formula
    w_hard = pfsp_weight(0.10, power=2.0, eps=0.05)
    w_easy = pfsp_weight(0.90, power=2.0, eps=0.05)
    assert abs(w_hard - (1.0 - 0.10 + 0.05) ** 2) < 1e-9
    assert abs(w_easy - (1.0 - 0.90 + 0.05) ** 2) < 1e-9
    assert w_hard > w_easy * 30, f"expected hard >> easy weight: {w_hard} vs {w_easy}"

    # 2. Cold-start fallback (empty pool, no historical, no baseline)
    lm_empty = LeagueManager(tmp_root / "lm_empty" / "league_pool.json", work_dir=tmp_root / "lm_empty")
    dummy_latest = tmp_root / "lm_empty" / "champion.onnx"
    dummy_latest.parent.mkdir(parents=True, exist_ok=True)
    dummy_latest.write_bytes(b"latest")
    rng = random.Random(12345)
    for _ in range(50):
        pick = lm_empty.sample_opponent(dummy_latest, rng)
        assert pick.opponent_type == "self" and pick.onnx_path == dummy_latest

    # 3. 4:4:2 stratified sampling ratios with real dummy files
    wd = tmp_root / "lm_full"
    pdir = wd / "models" / "pool"
    pdir.mkdir(parents=True, exist_ok=True)
    champ = wd / "models" / "champion.onnx"
    champ.write_bytes(b"champ")
    base_onnx = pdir / "baseline_0.onnx"
    base_onnx.write_bytes(b"base")
    h1 = pdir / "champ_iter_0005.onnx"
    h2 = pdir / "champ_iter_0010.onnx"
    h1.write_bytes(b"h1")
    h2.write_bytes(b"h2")

    lm = LeagueManager(wd / "league_pool.json", work_dir=wd, max_pool_size=4, anchor_interval=10)
    lm.register_checkpoint("baseline_0", base_onnx, 0, tag="baseline", elo=950.0)
    lm.register_checkpoint("champ_iter_0005", h1, 5, tag="historical", elo=1000.0, winrate_vs_latest=0.20)
    lm.register_checkpoint("champ_iter_0010", h2, 10, tag="historical", elo=1020.0, winrate_vs_latest=0.80)
    lm.register_checkpoint("champ_iter_0012", champ, 12, tag="champion", elo=1050.0)

    counts = {"self": 0, "pfsp": 0, "baseline": 0}
    pfsp_picks = {"champ_iter_0005": 0, "champ_iter_0010": 0}
    for _ in range(2000):
        pk = lm.sample_opponent(champ, rng)
        counts[pk.opponent_type] += 1
        if pk.opponent_type == "pfsp":
            pfsp_picks[pk.checkpoint_id] += 1

    assert abs(counts["self"] / 2000.0 - 0.40) < 0.05, f"self ratio drift: {counts}"
    assert abs(counts["pfsp"] / 2000.0 - 0.40) < 0.05, f"pfsp ratio drift: {counts}"
    assert abs(counts["baseline"] / 2000.0 - 0.20) < 0.05, f"baseline ratio drift: {counts}"
    assert pfsp_picks["champ_iter_0005"] > pfsp_picks["champ_iter_0010"] * 10, f"PFSP bias failed: {pfsp_picks}"

    # 4. EMA update & summary
    before_wr = lm.entries["champ_iter_0005"].winrate_vs_latest
    lm.update_match_result("champ_iter_0005", latest_wins=2.0, games=2)
    after_wr = lm.entries["champ_iter_0005"].winrate_vs_latest
    assert after_wr > before_wr, f"EMA did not increase on wins: {before_wr} -> {after_wr}"
    lsum = lm.summary(top_k_hardest=3)
    assert lsum["pool_size"] == 4 and len(lsum["hardest_opponents"]) == 3

    # 5. Pool capacity eviction protecting baseline, champion, and anchor (iter % 10 == 0)
    for it in (13, 14, 15):
        hp = pdir / f"champ_iter_{it:04d}.onnx"
        hp.write_bytes(b"h")
        lm.register_checkpoint(f"champ_iter_{it:04d}", hp, it, tag="historical")
    assert "baseline_0" in lm.entries
    assert "champ_iter_0010" in lm.entries  # protected milestone anchor
    assert sum(1 for e in lm.entries.values() if e.agent_kind == "onnx_pv") <= 4

    # 6. Legacy state.json import compatibility
    lm_leg = LeagueManager(wd / "leg_pool.json", work_dir=wd)
    imported = lm_leg.import_legacy_state({
        "champion_iter": 10,
        "pool": ["models/pool/champ_iter_0005.onnx", "models/pool/champ_iter_0010.onnx"],
        "pfsp_stats": {
            "champ_iter_0005.onnx": {"wins": 10, "games": 20},
            "ir_heuristic": {"wins": 8, "games": 16},
        },
    })
    assert imported >= 2 and "ir_heuristic" in lm_leg.entries
    print(f"[PASS] league_manager: counts={counts} pfsp_picks={pfsp_picks} ema={before_wr:.3f}->{after_wr:.3f}")


def test_deck_manager_tiers_and_holdout(tmp_root: Path) -> None:
    pool_dir = REPO_ROOT / "assets" / "decks" / "pool"
    hold_dir = REPO_ROOT / "assets" / "decks" / "holdout"
    train_decks = sorted(pool_dir.glob("*.ydk"))
    holdout_decks = sorted(hold_dir.glob("*.ydk"))
    assert len(train_decks) >= 90 and len(holdout_decks) == 8

    # 1. Holdout leakage hard assertion
    leaked = list(train_decks) + [holdout_decks[0]]
    leak_caught = False
    try:
        DeckTierPool(leaked, holdout_decks)
    except ValueError as exc:
        leak_caught = "Holdout leakage detected" in str(exc)
    assert leak_caught, "DeckTierPool failed to block holdout leakage!"

    # 2. Override JSON + 50/30/20 distribution
    tiers_json = tmp_root / "deck_tiers.json"
    tiers_json.write_text(json.dumps({"amazoness_01": "meta"}), encoding="utf-8")
    dtp = DeckTierPool(train_decks, holdout_decks, tiers_file=tiers_json)
    assert dtp.get_tier("amazoness_01.ydk") == "meta"

    rng = random.Random(20261225)
    mc = {"meta_vs_meta": 0, "meta_vs_offmeta": 0, "mirror": 0}
    for _ in range(2000):
        d0, d1, mt = dtp.sample_pair(rng)
        mc[mt] += 1
        assert d0.name not in {h.name for h in holdout_decks}
        assert d1.name not in {h.name for h in holdout_decks}
        if mt == "mirror":
            assert d0 == d1
        elif mt == "meta_vs_meta":
            assert dtp.get_tier(d0) == "meta" and dtp.get_tier(d1) == "meta"
        elif mt == "meta_vs_offmeta":
            assert dtp.get_tier(d0) == "meta" and dtp.get_tier(d1) == "offmeta"

    assert abs(mc["meta_vs_meta"] / 2000.0 - 0.50) < 0.05, f"meta_vs_meta drift: {mc}"
    assert abs(mc["meta_vs_offmeta"] / 2000.0 - 0.30) < 0.05, f"meta_vs_offmeta drift: {mc}"
    assert abs(mc["mirror"] / 2000.0 - 0.20) < 0.05, f"mirror drift: {mc}"
    print(f"[PASS] deck_manager: {dtp.summary()} sampled={mc}")


def test_quarantine_and_composite_gate(tmp_root: Path) -> None:
    shards = [tmp_root / f"iter_{i:04d}.csr.npz" for i in (33, 39, 40, 41, 42)]
    clean, quar = _filter_clean_shards(shards, shuffle_fixed_from_iter=41)
    assert [p.name for p in quar] == ["iter_0033.csr.npz", "iter_0039.csr.npz", "iter_0040.csr.npz"]
    assert [p.name for p in clean] == ["iter_0041.csr.npz", "iter_0042.csr.npz"]

    # Composite gate blocks promotion on going_second drop or low holdout
    lcfg = LeagueConfig(gate_min_bo3_wr=0.52, gate_min_going_second_wr=0.38, gate_max_second_drop=0.10, gate_min_holdout_wr=0.40)
    g_pass = _evaluate_promotion_gate(0.60, 0.55, 0.80, 0.55, 0.50, going_second_wr=0.45, prev_champ_second_wr=0.50, holdout_wr=0.48, bo3_wr=0.58, league_cfg=lcfg)
    assert g_pass["promoted"] is True
    g_blk_gs = _evaluate_promotion_gate(0.60, 0.55, 0.80, 0.55, 0.50, going_second_wr=0.35, prev_champ_second_wr=0.50, holdout_wr=0.48, bo3_wr=0.58, league_cfg=lcfg)
    assert g_blk_gs["promoted"] is False and any("going_second" in b for b in g_blk_gs["composite_blockers"])
    g_blk_hold = _evaluate_promotion_gate(0.60, 0.55, 0.80, 0.55, 0.50, going_second_wr=0.45, prev_champ_second_wr=0.50, holdout_wr=0.30, bo3_wr=0.58, league_cfg=lcfg)
    assert g_blk_hold["promoted"] is False and any("holdout_wr" in b for b in g_blk_hold["composite_blockers"])

    # Distinct 64-bit seed derivation
    seeds = {_derive_seed64(20261250, it, p) for it in range(1, 5) for p in range(20)}
    assert len(seeds) == 80
    print("[PASS] quarantine_and_composite_gate: clean=2 quar=3 seeds=80/80")


def test_e2e_smoke(tmp_root: Path) -> None:
    harness = Path("build/headless_harness.exe")
    init_pt = Path("data/selfplay/m11_local/models/champion.pt")
    init_onnx = Path("data/selfplay/m11_local/models/champion.onnx")
    if not (REPO_ROOT / harness).exists() or not (REPO_ROOT / init_pt).exists() or not (REPO_ROOT / init_onnx).exists():
        raise FileNotFoundError("Missing harness or champion weights for E2E smoke")

    # 1. Mini 2-iteration async streaming paired-rollout training track (use repo-relative ASCII paths for MinGW)
    rel_tmp = Path("tmp/test_shuffle_and_league")
    mini_pool = rel_tmp / "mini_pool"
    mini_hold = rel_tmp / "mini_hold"
    (REPO_ROOT / mini_pool).mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / mini_hold).mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "assets" / "decks" / "fire_king_p0.ydk", REPO_ROOT / mini_pool / "fire_king_01.ydk")
    shutil.copy2(REPO_ROOT / "assets" / "decks" / "test_vanilla_p0.ydk", REPO_ROOT / mini_pool / "vanilla_off_01.ydk")
    shutil.copy2(REPO_ROOT / "assets" / "decks" / "holdout" / "holdout_01_sky_striker.ydk", REPO_ROOT / mini_hold / "holdout_01_sky_striker.ydk")

    wd_rel = rel_tmp / "smoke_work"
    wd = REPO_ROOT / wd_rel
    cmd_train = [
        sys.executable, str(SCRIPT_DIR / "run_selfplay_loop.py"),
        "--harness", str(harness),
        "--deck-pool", str(mini_pool),
        "--holdout-pool", str(mini_hold),
        "--init-pt", str(init_pt),
        "--init-onnx", str(init_onnx),
        "--work-dir", str(wd_rel),
        "--arch-preset", "teacher_4m",
        "--max-iters", "2",
        "--workers", "2",
        "--games-per-iter", "4",
        "--epochs", "1",
        "--batch-size", "32",
        "--eval-pairs", "1",
        "--max-turns", "25",
        "--eval-interval", "0",
        "--onnx-tol", "5e-3",
        "--python", sys.executable,
    ]
    proc = subprocess.run(cmd_train, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(REPO_ROOT))
    print("=== E2E TRAIN SMOKE LOG (TAIL) ===")
    print("\n".join(proc.stdout.splitlines()[-20:]))
    if proc.returncode != 0:
        print("STDERR:", proc.stderr[-1000:])
        raise RuntimeError(f"E2E training smoke failed rc={proc.returncode}")

    # Verify rollout metadata, distinct 64-bit seeds, paired first/second, zero residual jsonl
    assert len(list(wd.rglob("*.jsonl"))) == 0, "Residual .jsonl detected!"
    meta1 = json.loads((wd / "rollouts" / "iter_0001_meta.json").read_text(encoding="utf-8"))
    recs = meta1["records"]
    assert len(recs) == 4, f"Expected 4 games in iter 1, got {len(recs)}"
    assert len({r["seed"] for r in recs}) == 4, f"Expected 4 distinct 64-bit seeds: {recs}"
    assert sum(1 for r in recs if r["is_going_first"]) == 2
    assert sum(1 for r in recs if not r["is_going_first"]) == 2
    assert all(r["matchup_type"] in ("meta_vs_meta", "meta_vs_offmeta", "mirror") for r in recs)
    assert all(r["opponent_type"] in ("self", "pfsp", "baseline") for r in recs)

    # 2. Mini BO3 Swiss + Top-Cut acceptance track with real .yrp3d replay export
    tcfg_rel = rel_tmp / "mini_tourn.json"
    tcfg = REPO_ROOT / tcfg_rel
    tcfg.write_text(json.dumps({
        "entrants": [
            {"id": "cand_fk", "name": "Cand_FK", "category": "cand", "agent": "onnx_pv", "model": str(init_onnx).replace("\\", "/"), "deck": "assets/decks/test_vanilla_p0.ydk"},
            {"id": "heur_1", "name": "Heur_1", "category": "base", "agent": "ir_heuristic", "model": "", "deck": "assets/decks/test_vanilla_p1.ydk"},
        ]
    }), encoding="utf-8")
    cmd_tourn = [
        sys.executable, str(SCRIPT_DIR / "run_selfplay_loop.py"),
        "--harness", str(harness),
        "--deck-pool", str(mini_pool),
        "--work-dir", str(wd_rel),
        "--eval-tournament",
        "--tournament-config", str(tcfg_rel),
        "--tournament-swiss-rounds", "1",
        "--tournament-top-cut", "2",
        "--max-turns", "6",
        "--workers", "2",
        "--python", sys.executable,
    ]
    pt = subprocess.run(cmd_tourn, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(REPO_ROOT))
    print("=== E2E BO3 TOURNAMENT GATE LOG ===")
    print(pt.stdout[-1200:])
    assert pt.returncode == 0, f"Tournament gate failed: {pt.stderr[-600:]}"
    tsum = json.loads(pt.stdout[pt.stdout.index("{"):])
    assert len(tsum.get("replay_files", [])) >= 1, f"Expected >= 1 exported .yrp3d replay: {tsum}"
    rp_raw = Path(tsum["replay_files"][0])
    rp = rp_raw if rp_raw.is_absolute() else (REPO_ROOT / rp_raw)
    assert rp.suffix == ".yrp3d" and rp.is_file()
    raw_yrp3d = rp.read_bytes()
    assert is_yrp3d_bytes(raw_yrp3d), f"Invalid .yrp3d framing: {rp}"
    parsed_yrp3d = parse_yrp3d_bytes(raw_yrp3d, source_name=rp.name)
    assert parsed_yrp3d["format"] == "yrp3d"
    print(f"[PASS] tournament_yrp3d_export: {rp.name} ({len(raw_yrp3d)}B) valid=True")

    # 3. Verify LATEST_REPORT.md contains new metrics & PFSP summary
    rep_path, brief = generate_report(wd)
    rep_text = rep_path.read_text(encoding="utf-8")
    for key in ("overall_winrate", "going_first_winrate", "going_second_winrate", "holdout_winrate", "avg_turns", "stall_timeout_rate", "rollout_throughput", "PFSP"):
        assert key in rep_text, f"Missing '{key}' in LATEST_REPORT.md"
    print("[PASS] summarize_selfplay:", brief)

    # 4. Verify legacy state.json compatibility in summarize_selfplay & ygo_webui
    leg_wd = tmp_root / "legacy_state_wd"
    leg_wd.mkdir(parents=True, exist_ok=True)
    (leg_wd / "state.json").write_text(json.dumps({
        "iter": 40,
        "champion_iter": 39,
        "best_heuristic_wr": 0.5268,
        "pool": [],
        "total_games": 7040,
        "total_elapsed_sec": 3600.0,
    }), encoding="utf-8")
    leg_rep, _ = generate_report(leg_wd)
    assert "overall_winrate" in leg_rep.read_text(encoding="utf-8")
    print("[PASS] legacy_state_compat_report")

    # Verify ygo_webui --self-test & get_live_rl_status fields (read-only on legacy m11_local/state.json)
    st_proc = subprocess.run([sys.executable, str(SCRIPT_DIR / "ygo_webui.py"), "--self-test"], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(REPO_ROOT))
    assert st_proc.returncode == 0, f"WebUI self-test failed: {st_proc.stderr[-600:]}"
    ctrl = ygo_webui.WebUIState(auto_start_headless_room=False)
    try:
        lrl_st = ctrl.get_live_rl_status()
        for field in ("overall_winrate", "going_first_winrate", "going_second_winrate", "holdout_winrate", "avg_turns", "stall_timeout_rate", "rollout_throughput", "league_summary"):
            assert field in lrl_st, f"Missing field '{field}' in WebUI get_live_rl_status"
    finally:
        ctrl.shutdown()
    print("[PASS] webui_live_rl_fields")


def main() -> int:
    tmp_root = REPO_ROOT / "tmp" / "test_shuffle_and_league"
    if tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    try:
        test_league_manager(tmp_root)
        test_deck_manager_tiers_and_holdout(tmp_root)
        test_quarantine_and_composite_gate(tmp_root)
        test_e2e_smoke(tmp_root)
        print("\n[ALL PASS] Phase 0-5 unit & E2E smoke tests PASSED.")
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
