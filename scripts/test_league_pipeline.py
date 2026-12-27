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
    _resolve_warm_start_init,
    _update_warm_start_checkpoint,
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


def test_m18_7_tiered_gate_and_warm_start(tmp_root: Path) -> None:
    lcfg = LeagueConfig(
        gate_min_bo3_wr=0.52,
        gate_min_going_second_wr=0.30,
        gate_max_second_drop=0.10,
        gate_min_holdout_wr=0.32,
    )
    prev_best_heur = 0.5357

    # Historical iter_0044 (decisive win vs champion, blocked before M18.7)
    g44 = _evaluate_promotion_gate(
        vs_champ_wr=0.6071, vs_heur_wr=0.3929, vs_rand_wr=0.7321,
        promote_threshold=0.55, prev_best_heur=prev_best_heur,
        going_second_wr=0.4688, prev_champ_second_wr=0.5312, holdout_wr=0.5625,
        league_cfg=lcfg,
    )
    assert g44["heur_floor"] == 0.38 and g44["promoted"] is True

    # Historical iter_0046 (decisive win vs champion, blocked before M18.7)
    g46 = _evaluate_promotion_gate(
        vs_champ_wr=0.5804, vs_heur_wr=0.4107, vs_rand_wr=0.6500,
        promote_threshold=0.55, prev_best_heur=prev_best_heur,
        going_second_wr=0.5000, prev_champ_second_wr=0.5312, holdout_wr=0.3750,
        league_cfg=lcfg,
    )
    assert g46["heur_floor"] == 0.38 and g46["promoted"] is True

    # Boundary: decisive win (>=0.58) still blocks below 0.38, below rand 0.65, or on holdout/g2
    assert _evaluate_promotion_gate(0.58, 0.379, 0.70, 0.55, prev_best_heur, league_cfg=lcfg)["promoted"] is False
    assert _evaluate_promotion_gate(0.58, 0.50, 0.649, 0.55, prev_best_heur, league_cfg=lcfg)["promoted"] is False
    assert _evaluate_promotion_gate(0.60, 0.45, 0.70, 0.55, prev_best_heur, holdout_wr=0.30, league_cfg=lcfg)["promoted"] is False
    assert _evaluate_promotion_gate(0.60, 0.45, 0.70, 0.55, prev_best_heur, going_second_wr=0.25, prev_champ_second_wr=0.53, league_cfg=lcfg)["promoted"] is False

    # Boundary: standard win [0.55, 0.58) uses 0.42 floor
    g_std_pass = _evaluate_promotion_gate(0.56, 0.42, 0.70, 0.55, prev_best_heur, league_cfg=lcfg)
    g_std_fail = _evaluate_promotion_gate(0.56, 0.419, 0.70, 0.55, prev_best_heur, league_cfg=lcfg)
    assert g_std_pass["heur_floor"] == 0.42 and g_std_pass["promoted"] is True
    assert g_std_fail["heur_floor"] == 0.42 and g_std_fail["promoted"] is False

    # Boundary: below 0.55 keeps max(0.45, prev_best_heur - 0.15)
    g_low = _evaluate_promotion_gate(0.50, 0.44, 0.70, 0.55, prev_best_heur, league_cfg=lcfg)
    assert g_low["heur_floor"] == 0.45 and g_low["promoted"] is False

    # Warm-start continuity & fallback checks
    ws_dir = tmp_root / "warm_start"
    ws_dir.mkdir(parents=True, exist_ok=True)
    champ_pt = ws_dir / "champion.pt"
    latest_pt = ws_dir / "latest.pt"
    cand1 = ws_dir / "cand1.pt"
    cand2 = ws_dir / "cand2.pt"
    cand3 = ws_dir / "cand3.pt"
    champ_pt.write_bytes(b"champ")
    cand1.write_bytes(b"cand1")
    cand2.write_bytes(b"cand2")
    cand3.write_bytes(b"cand3")

    # Disabled flag always uses champion.pt
    assert _resolve_warm_start_init(champ_pt, latest_pt, False, False) == (champ_pt, "champion.pt")
    fb, msg = _update_warm_start_checkpoint(False, 0.50, cand1, latest_pt, False)
    assert fb is False and msg == "" and not latest_pt.exists()

    # No latest.pt yet -> champion.pt
    assert _resolve_warm_start_init(champ_pt, latest_pt, True, False) == (champ_pt, "champion.pt")

    # Unpromoted with vs_champ >= 0.48 -> saves latest.pt
    fb, msg = _update_warm_start_checkpoint(False, 0.48, cand1, latest_pt, True)
    assert fb is False and latest_pt.read_bytes() == b"cand1"
    assert _resolve_warm_start_init(champ_pt, latest_pt, True, fb) == (latest_pt, "latest.pt")

    # Neutral band [0.45, 0.48) -> preserves prior latest.pt
    fb, msg = _update_warm_start_checkpoint(False, 0.46, cand2, latest_pt, True)
    assert fb is False and latest_pt.read_bytes() == b"cand1"

    # Regression (< 0.45) -> removes latest.pt and falls back to champion.pt
    fb, msg = _update_warm_start_checkpoint(False, 0.449, cand2, latest_pt, True)
    assert fb is True and not latest_pt.exists()
    assert _resolve_warm_start_init(champ_pt, latest_pt, True, fb) == (champ_pt, "champion.pt")

    # Promotion -> syncs latest.pt and clears fallback
    fb, msg = _update_warm_start_checkpoint(True, 0.61, cand3, latest_pt, True)
    assert fb is False and latest_pt.read_bytes() == b"cand3"
    assert _resolve_warm_start_init(champ_pt, latest_pt, True, fb) == (latest_pt, "latest.pt")
    print("[PASS] m18_7_tiered_gate_and_warm_start")


def test_m19_1_going_second_drop_gate(tmp_root: Path) -> None:
    # Default LeagueConfig must relax gate_max_second_drop to 0.15 while keeping other guards intact
    default_cfg = LeagueConfig()
    assert default_cfg.gate_max_second_drop == 0.15, f"unexpected default: {default_cfg.gate_max_second_drop}"

    lcfg = LeagueConfig(
        gate_min_bo3_wr=0.52,
        gate_min_going_second_wr=0.30,
        gate_min_holdout_wr=0.32,
    )
    prev_best_heur = 0.5357

    # Real iter_0073 numbers: drop = 0.5312 - 0.4062 = 0.1250 <= 0.15 -> MUST PASS
    g73 = _evaluate_promotion_gate(
        vs_champ_wr=0.6250,
        vs_heur_wr=0.4219,
        vs_rand_wr=0.6875,
        promote_threshold=0.55,
        prev_best_heur=prev_best_heur,
        going_second_wr=0.4062,
        prev_champ_second_wr=0.5312,
        holdout_wr=0.5625,
        league_cfg=lcfg,
    )
    assert g73["promoted"] is True, f"iter_0073 should promote under drop<=0.15, got {g73}"

    # Near-boundary inside tolerance: drop = 0.5312 - 0.3813 = 0.1499 <= 0.15 -> PASS
    g_eq = _evaluate_promotion_gate(
        vs_champ_wr=0.6250,
        vs_heur_wr=0.4219,
        vs_rand_wr=0.6875,
        promote_threshold=0.55,
        prev_best_heur=prev_best_heur,
        going_second_wr=0.3813,
        prev_champ_second_wr=0.5312,
        holdout_wr=0.5625,
        league_cfg=lcfg,
    )
    assert g_eq["promoted"] is True, f"drop==0.1499 inside boundary should pass, got {g_eq}"

    # Severe drop > 0.15 relative to capped ref_g2=min(0.5312, 0.50)=0.50 (0.50 - 0.3490 = 0.1510) -> MUST BLOCK
    g_drop = _evaluate_promotion_gate(
        vs_champ_wr=0.6250,
        vs_heur_wr=0.4219,
        vs_rand_wr=0.6875,
        promote_threshold=0.55,
        prev_best_heur=prev_best_heur,
        going_second_wr=0.3490,
        prev_champ_second_wr=0.5312,
        holdout_wr=0.5625,
        league_cfg=lcfg,
    )
    assert g_drop["promoted"] is False and any("going_second_drop" in b for b in g_drop["composite_blockers"]), (
        f"drop>0.15 must block, got {g_drop}"
    )

    # Hotfix regression: lucky champion g2=0.6875 (m19 iter_0016) must cap ref_g2 at 0.50
    # iter_0024-like candidate: cand_g2=0.4062 -> drop = 0.50 - 0.4062 = 0.0938 <= 0.15 -> PASS
    g_cap_pass = _evaluate_promotion_gate(
        vs_champ_wr=0.6250,
        vs_heur_wr=0.4219,
        vs_rand_wr=0.7812,
        promote_threshold=0.55,
        prev_best_heur=0.5469,
        going_second_wr=0.4062,
        prev_champ_second_wr=0.6875,
        holdout_wr=0.5000,
        league_cfg=lcfg,
    )
    assert g_cap_pass["promoted"] is True, f"champ_g2=0.6875, cand_g2=0.4062 should PASS under 0.50 cap, got {g_cap_pass}"

    # Still blocks genuine collapse: cand_g2=0.3400 -> drop = 0.50 - 0.3400 = 0.1600 > 0.15 -> BLOCK
    g_cap_block = _evaluate_promotion_gate(
        vs_champ_wr=0.6250,
        vs_heur_wr=0.4219,
        vs_rand_wr=0.7812,
        promote_threshold=0.55,
        prev_best_heur=0.5469,
        going_second_wr=0.3400,
        prev_champ_second_wr=0.6875,
        holdout_wr=0.5000,
        league_cfg=lcfg,
    )
    assert g_cap_block["promoted"] is False and any("going_second_drop" in b for b in g_cap_block["composite_blockers"]), (
        f"champ_g2=0.6875, cand_g2=0.3400 must BLOCK under 0.50 cap, got {g_cap_block}"
    )

    # Absolute floor (< 0.30) still blocks regardless of drop tolerance
    g_floor = _evaluate_promotion_gate(
        vs_champ_wr=0.6250,
        vs_heur_wr=0.4219,
        vs_rand_wr=0.6875,
        promote_threshold=0.55,
        prev_best_heur=prev_best_heur,
        going_second_wr=0.29,
        prev_champ_second_wr=0.40,
        holdout_wr=0.5625,
        league_cfg=lcfg,
    )
    assert g_floor["promoted"] is False and any("going_second=" in b for b in g_floor["composite_blockers"]), (
        f"going_second<0.30 must block, got {g_floor}"
    )
    print("[PASS] m19_1_going_second_drop_gate (default=0.15, ref_g2_cap=0.50, iter_0073=PASS, iter_0024_cap=PASS, drop>0.15=BLOCK)")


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


def test_m19_2_priv_critic_and_distill(tmp_root: Path) -> None:
    import numpy as np
    import torch
    import batch_infer_server as bis
    import train_pv_smoke as tps

    # 1. Config & module check: entity_crossattn_v2 enables priv critic
    cfg = tps.build_model_config("entity_crossattn_v2")
    assert cfg.get("use_priv_critic") is True
    assert cfg.get("priv_global_dim") == 32
    model = tps.YgoEntityPolicyValueNet(**cfg)
    assert hasattr(model, "priv_encoder") and hasattr(model, "priv_value_head")

    # 2. Loss & detach distillation numerical contract
    logits = torch.randn(4, 3)
    v_student = torch.tensor([0.1, 0.2, -0.3, 0.4], requires_grad=True)
    v_priv = torch.tensor([0.8, 0.9, -0.9, 0.5], requires_grad=True)
    ta = torch.tensor([0, 1, 2, 0], dtype=torch.int64)
    tz = torch.tensor([1.0, 1.0, -1.0, 1.0], dtype=torch.float32)
    ac = torch.tensor([3, 3, 3, 3], dtype=torch.int64)
    pv = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float32)
    alpha = 0.35
    total_l, _pol_l, val_l, _aux_l, priv_l = tps.compute_losses(
        logits, v_student, ta, tz, ac,
        v_priv=v_priv, priv_valid=pv,
        priv_loss_weight=0.5, priv_distill_alpha=alpha,
        value_loss_weight=1.0,
    )
    exp_priv = (((v_priv[:2] - tz[:2]) ** 2).mean()).item()
    exp_stu_01 = (1.0 - alpha) * ((v_student[:2] - tz[:2]) ** 2) + alpha * ((v_student[:2] - v_priv[:2]) ** 2)
    exp_stu_23 = (v_student[2:] - tz[2:]) ** 2
    exp_val = torch.cat([exp_stu_01, exp_stu_23]).mean().item()
    assert abs(priv_l.item() - exp_priv) < 1e-6, (priv_l.item(), exp_priv)
    assert abs(val_l.item() - exp_val) < 1e-6, (val_l.item(), exp_val)

    # Verify v_priv receives NO gradient from student distillation term
    val_l.backward(retain_graph=True)
    assert v_priv.grad is None or float(v_priv.grad.abs().sum().item()) == 0.0
    assert v_student.grad is not None and float(v_student.grad.abs().sum().item()) > 0.0
    # Verify total_l trains v_priv on valid samples only (index 2,3 must be 0 grad)
    v_priv.grad = None
    priv_l.backward()
    assert float(v_priv.grad[2:].abs().sum().item()) == 0.0
    assert float(v_priv.grad[:2].abs().sum().item()) > 0.0

    # 3. CSR JSONL round-trip with missing & valid priv_global
    jsonl_p = tmp_root / "m19_2_sample.jsonl"
    csr_p = tmp_root / "m19_2_sample.csr.npz"
    base_row = {
        "match_id": 1,
        "action_idx": 0,
        "z": 1.0,
        "global": [0.0] * tps.GLOBAL_DIM_V4,
        "entities": [[0.0] * tps.ENTITY_DIM_V2],
        "actions": [[0.0] * tps.ACTION_DIM_V2, [0.1] * tps.ACTION_DIM_V2],
        "history": [[0.0] * tps.HISTORY_DIM],
        "entity_card_ids": [14558127],
        "action_card_ids": [14558127, 0],
    }
    row_with_priv = dict(base_row, priv_global=[0.25] * 32)
    row_no_priv = dict(base_row, match_id=2)
    jsonl_p.write_text(json.dumps(row_with_priv) + "\n" + json.dumps(row_no_priv) + "\n", encoding="utf-8")
    csr, st = tps._load_or_build_csr_cache(jsonl_p, csr_p)
    assert csr["priv_global"].dtype == np.float16 and csr["priv_global"].shape == (2, 32)
    assert csr["priv_valid"].dtype == np.uint8 and csr["priv_valid"].tolist() == [1, 0]
    assert st["priv_valid_count"] == 1 and abs(st["priv_valid_ratio"] - 0.5) < 1e-4

    # 4. batch_infer_server drops priv_* weights and keeps inference model lean
    ckpt_p = tmp_root / "m19_2_ckpt.pt"
    torch.save({"model_state": model.state_dict(), "model_config": cfg, "arch_preset": "entity_crossattn_v2"}, ckpt_p)
    inf_model, inf_cfg = bis._load_model(ckpt_p, torch.device("cpu"), "entity_crossattn_v2")
    assert inf_cfg.get("use_priv_critic") is False
    assert not hasattr(inf_model, "priv_encoder") and not hasattr(inf_model, "priv_value_head")

    # 5. ONNX export keeps 9 inputs and 2 outputs (no priv_global)
    onnx_p = tmp_root / "m19_2_export.onnx"
    info = tps.export_and_verify_onnx(model, onnx_p, torch.device("cpu"), logit_tol=5e-4, logit_rtol=1e-3, value_tol=1e-4)
    assert info["num_inputs"] == 9, info
    assert info["passed"] is True, info
    assert all("priv" not in nm.lower() for nm in info.get("input_names", [])), info
    print(f"[PASS] m19_2_priv_critic_and_distill (onnx_inputs={info['num_inputs']}, max_abs_err={info['max_abs_err']})")


def main() -> int:
    tmp_root = REPO_ROOT / "tmp" / "test_shuffle_and_league"
    if tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    try:
        test_league_manager(tmp_root)
        test_deck_manager_tiers_and_holdout(tmp_root)
        test_quarantine_and_composite_gate(tmp_root)
        test_m18_7_tiered_gate_and_warm_start(tmp_root)
        test_m19_1_going_second_drop_gate(tmp_root)
        test_m19_2_priv_critic_and_distill(tmp_root)
        test_e2e_smoke(tmp_root)
        print("\n[ALL PASS] Phase 0-5 unit & E2E smoke tests PASSED.")
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
