#include "belief/belief_engine.h"
#include "bridge/duel_runner.h"
#include "bridge/random_agent.h"
#include "ir/card_ir.h"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void Expect(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

double GetProb(const ygo_ai::BeliefSnapshot& snap, const std::string& tag) {
    for (const auto& hb : snap.handtrap_beliefs) {
        if (hb.archetype_tag == tag) {
            return hb.probability;
        }
    }
    return -1.0;
}

void TestCardIRLoadAndV2(const ygo_ai::CardIRDatabase& ir_db) {
    std::cout << "[TEST] test_card_ir_load_and_handtraps\n";
    Expect(ir_db.Size() > 15000, "ir_db.Size() > 15000");

    const auto* ash = ir_db.Find(14558127); // 灰流丽
    const auto* maxxc = ir_db.Find(23434538); // 增殖的G
    const auto* imperm = ir_db.Find(10045474); // 无限泡影
    Expect(ash && ash->is_handtrap, "Ash Blossom is_handtrap");
    Expect(maxxc && maxxc->is_handtrap, "Maxx C is_handtrap");
    Expect(imperm && imperm->is_handtrap, "Infinite Impermanence is_handtrap");
    Expect(ash && !ash->effects.empty() && ash->HasCostAction("DISCARD") && ash->HasOpAction("NEGATE_EFFECT"),
           "Ash Blossom v2 cost=DISCARD and op=NEGATE_EFFECT");
    Expect(maxxc && !maxxc->effects.empty() && maxxc->HasOpAction("DRAW"),
           "Maxx C v2 op=DRAW");

    const auto* kirin = ir_db.Find(2526224); // 炎王神兽 麒麟
    Expect(kirin && !kirin->effects.empty() && kirin->parse_confidence == "full",
           "Kirin v2 parse_confidence=full");
    Expect(kirin && kirin->HasOpAction("DESTROY"), "Kirin v2 op=DESTROY");

    const auto* vanilla = ir_db.Find(89631139); // 青眼白龙
    Expect(vanilla && vanilla->parse_confidence == "fallback",
           "Vanilla card safely falls back to parse_confidence=fallback");
}

void TestFogOfWarMasking(const ygo_ai::CardIRDatabase& ir_db) {
    std::cout << "[TEST] test_fog_of_war_masking\n";
    ygo_ai::DuelConfig cfg;
    cfg.cdb_path = "assets/cards.cdb";
    cfg.script_dir = "third_party/ygopro-scripts";
    cfg.deck0_path = "assets/decks/fire_king_modern_ht.ydk";
    cfg.deck1_path = "assets/decks/fire_king_modern_ht.ydk";
    cfg.seed = 20261230;
    const auto r = ygo_ai::DuelRunner(cfg).RunRandomMatch(&ir_db);
    Expect(r.fog_of_war_violations == 0, "fog_of_war_violations == 0");
    Expect(r.retry_count == 0, "retry_count == 0 on modern deck");
    Expect(r.script_errors == 0, "script_errors == 0 on modern deck");
}

void TestBeliefEngineInvariants(const ygo_ai::CardIRDatabase& ir_db) {
    std::cout << "[TEST] test_belief_engine_invariants\n";
    ygo_ai::BeliefEngine be(0, &ir_db);
    ygo_ai::FullDuelState st;
    st.perspective_player = 0;
    st.opp_deck_count = 35;
    be.ObserveState(st);

    const double ash0 = GetProb(be.GetSnapshot(), "ASH_BLOSSOM_TYPE");
    const double nib0 = GetProb(be.GetSnapshot(), "NIBIRU_TYPE");

    // Non-search/non-draw/non-spsummon vanilla card pass must NOT decay ASH
    ygo_ai::TimingWindowEvent e1;
    e1.window_player = 1;
    e1.had_optional_chain = true;
    e1.player_activated = false;
    e1.last_chain_code = 89631139;
    e1.turn_summon_count = 2;
    be.ObserveTimingWindow(e1);
    Expect(std::abs(GetProb(be.GetSnapshot(), "ASH_BLOSSOM_TYPE") - ash0) < 1e-9,
           "ASH unchanged on irrelevant chain pass");
    Expect(std::abs(GetProb(be.GetSnapshot(), "NIBIRU_TYPE") - nib0) < 1e-9,
           "NIBIRU unchanged when turn_summon_count < 5");

    // When turn_summon_count >= 5, pass MUST decay NIBIRU
    e1.turn_summon_count = 5;
    be.ObserveTimingWindow(e1);
    Expect(GetProb(be.GetSnapshot(), "NIBIRU_TYPE") < nib0,
           "NIBIRU decays when turn_summon_count >= 5");

    // NoResponseOpportunity on searcher must strongly reduce ASH
    be.ObserveNoResponseOpportunity(44455560); // 炎王妃 火神不死鸟
    const double ash_after_no_win = GetProb(be.GetSnapshot(), "ASH_BLOSSOM_TYPE");
    Expect(ash_after_no_win < ash0, "ASH drops on searcher no-response window");

    // ObserveDraw must re-inflate probabilities
    be.ObserveDraw(1, 2);
    Expect(GetProb(be.GetSnapshot(), "ASH_BLOSSOM_TYPE") > ash_after_no_win,
           "ObserveDraw re-inflates ASH probability");
}

void TestDeterministicReplay(const ygo_ai::CardIRDatabase& ir_db) {
    std::cout << "[TEST] test_deterministic_action_replay\n";
    ygo_ai::DuelConfig cfg;
    cfg.cdb_path = "assets/cards.cdb";
    cfg.script_dir = "third_party/ygopro-scripts";
    cfg.deck0_path = "assets/decks/fire_king_p0.ydk";
    cfg.deck1_path = "assets/decks/fire_king_p0.ydk";
    cfg.seed = 20261299;
    cfg.record_actions = true;
    cfg.max_decisions = 25;

    ygo_ai::RandomHeuristicAgent p0(101);
    ygo_ai::RandomHeuristicAgent p1(202);
    const auto full_r = ygo_ai::DuelRunner(cfg).RunMatch(p0, p1, &ir_db);
    Expect(full_r.recorded_actions.size() >= 20, "recorded_actions >= 20");

    // First capture exact state after prefix via ReplayExact twice and verify exact match
    std::vector<ygo_ai::RecordedAction> prefix(
        full_r.recorded_actions.begin(),
        full_r.recorded_actions.begin() + std::min<size_t>(20, full_r.recorded_actions.size()));
    const auto rep1 = ygo_ai::DuelRunner::ReplayExact(cfg, prefix, 0, &ir_db);
    const auto rep2 = ygo_ai::DuelRunner::ReplayExact(cfg, prefix, 0, &ir_db);
    Expect(rep1.has_sample_state && rep2.has_sample_state, "ReplayExact returns state");
    Expect(rep1.sample_state.turn_count == rep2.sample_state.turn_count, "replay turn_count match");
    Expect(rep1.sample_state.phase == rep2.sample_state.phase, "replay phase match");
    Expect(rep1.sample_state.lp[0] == rep2.sample_state.lp[0] &&
               rep1.sample_state.lp[1] == rep2.sample_state.lp[1],
           "replay lp match");
    Expect(rep1.sample_state.field_cards.size() == rep2.sample_state.field_cards.size(),
           "replay field_cards size match");
}

} // namespace

int main() {
    ygo_ai::CardIRDatabase ir_db;
    std::string err;
    if (!ir_db.LoadFromFile("data/card_ir/cards_ir.json", &err)) {
        std::cerr << "[FATAL] " << err << "\n";
        return 1;
    }

    TestCardIRLoadAndV2(ir_db);
    TestFogOfWarMasking(ir_db);
    TestBeliefEngineInvariants(ir_db);
    TestDeterministicReplay(ir_db);

    if (g_failures > 0) {
        std::cerr << "[RESULT] FAILED with " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "[RESULT] ALL CORE INVARIANTS PASSED.\n";
    return 0;
}
