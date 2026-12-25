#include "belief/belief_engine.h"
#include "bridge/duel_runner.h"
#include "bridge/random_agent.h"
#include "common.h"
#include "decision/ir_heuristic_agent.h"
#include "decision/neural_search_agent.h"
#include "decision/onnx_pv_agent.h"
#include "encoder/tensor_encoder.h"
#include "ir/card_ir.h"

#include <sqlite3.h>
#include <algorithm>
#include <set>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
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

void TestTensorEncoderInvariants(const ygo_ai::CardIRDatabase& ir_db) {
    std::cout << "[TEST] test_tensor_encoder_invariants\n";
    ygo_ai::TensorEncoder enc(&ir_db);

    // Build two contexts where opponent has a masked hand card (Ash Blossom vs Vanilla Blue-Eyes)
    // and a masked facedown backrow card (Infinite Impermanence vs Mirror Force).
    auto make_ctx = [](uint32_t hidden_hand_code, uint32_t hidden_szone_code) {
        ygo_ai::DecisionContext ctx;
        ctx.type = ygo_ai::DecisionType::IdleCmd;
        ctx.player = 0;
        ctx.cancelable = false;
        ctx.turn_summon_count = 3;
        ctx.state.perspective_player = 0;
        ctx.state.turn_player = 0;
        ctx.state.turn_count = 1;
        ctx.state.phase = PHASE_MAIN1;
        ctx.state.lp[0] = 8000;
        ctx.state.lp[1] = 7200;
        ctx.state.opp_deck_count = 35;
        ctx.state.my_deck_multiset = {44455560, 2526224, 14558127};

        ygo_ai::CardInstanceState my_hand;
        my_hand.code = 2526224; // 炎王神兽 麒麟
        my_hand.controller = 0;
        my_hand.location = LOCATION_HAND;
        my_hand.sequence = 0;
        my_hand.position = POS_FACEUP_ATTACK;
        my_hand.is_masked = false;
        ctx.state.field_cards.push_back(my_hand);

        ygo_ai::CardInstanceState opp_hand;
        opp_hand.code = hidden_hand_code;
        opp_hand.controller = 1;
        opp_hand.location = LOCATION_HAND;
        opp_hand.sequence = 0;
        opp_hand.position = POS_FACEDOWN;
        opp_hand.attack = (hidden_hand_code == 14558127) ? 0 : 3000;
        opp_hand.defense = (hidden_hand_code == 14558127) ? 1800 : 2500;
        opp_hand.is_masked = true;
        ctx.state.field_cards.push_back(opp_hand);

        ygo_ai::CardInstanceState opp_set;
        opp_set.code = hidden_szone_code;
        opp_set.controller = 1;
        opp_set.location = LOCATION_SZONE;
        opp_set.sequence = 1;
        opp_set.position = POS_FACEDOWN;
        opp_set.is_masked = true;
        ctx.state.field_cards.push_back(opp_set);

        ygo_ai::LegalAction a0;
        a0.action_id = 0;
        a0.category = "activate";
        a0.card_code = 2526224;
        a0.location = LOCATION_HAND;
        a0.sequence = 0;
        ctx.legal_actions.push_back(a0);

        ygo_ai::LegalAction a1;
        a1.action_id = 1;
        a1.category = "to_ep";
        ctx.legal_actions.push_back(a1);

        // Adversarial action referencing hidden opponent set card
        ygo_ai::LegalAction a2;
        a2.action_id = 2;
        a2.category = "select_card";
        a2.card_code = hidden_szone_code;
        a2.location = LOCATION_SZONE;
        a2.sequence = 1;
        ctx.legal_actions.push_back(a2);

        return ctx;
    };

    const auto ctx_ash = make_ctx(14558127, 10045474);
    const auto ctx_vanilla = make_ctx(89631139, 44095762);

    ygo_ai::BeliefEngine be(0, &ir_db);
    be.ObserveState(ctx_ash.state);
    const auto snap = be.GetSnapshot();

    const auto obs_ash = enc.Encode(ctx_ash, &snap);
    const auto obs_vanilla = enc.Encode(ctx_vanilla, &snap);

    Expect(obs_ash.global_feats.size() == ygo_ai::kGlobalFeatDim, "global_feats dim == 80");
    Expect(obs_ash.entity_feats.size() == 3, "entity_feats count == 3");
    Expect(obs_ash.action_feats.size() == ctx_ash.legal_actions.size(), "action_feats matches legal_actions");

    for (float v : obs_ash.global_feats) {
        Expect(std::isfinite(v), "global_feats finite");
    }
    for (const auto& ef : obs_ash.entity_feats) {
        for (float v : ef) {
            Expect(std::isfinite(v), "entity_feats finite");
        }
    }
    for (const auto& af : obs_ash.action_feats) {
        for (float v : af) {
            Expect(std::isfinite(v), "action_feats finite");
        }
    }

    // Entities are ordered: SZONE (opp_set), own HAND (my_hand), opp HAND (opp_hand)
    Expect(std::memcmp(obs_ash.entity_feats[0].data(), obs_vanilla.entity_feats[0].data(),
                       sizeof(obs_ash.entity_feats[0])) == 0,
           "masked opponent backrow token is byte-identical across different card codes");
    Expect(std::memcmp(obs_ash.entity_feats[2].data(), obs_vanilla.entity_feats[2].data(),
                       sizeof(obs_ash.entity_feats[2])) == 0,
           "masked opponent hand token is byte-identical across Ash vs Vanilla");
    Expect(std::memcmp(obs_ash.action_feats[2].data(), obs_vanilla.action_feats[2].data(),
                       sizeof(obs_ash.action_feats[2])) == 0,
           "action targeting masked opponent card leaks zero IR features");
}

void TestOnnxAgentAndLoopBreak(const ygo_ai::CardIRDatabase& ir_db) {
#ifndef YGO_HAS_ONNXRUNTIME
    (void)ir_db;
    std::cout << "[SKIP] test_onnx_agent_inference_and_loop_break (built without ORT)\n";
#else
    const std::string model_path = "data/checkpoints/ygo_pv_smoke.onnx";
    if (!std::filesystem::exists(model_path)) {
        std::cout << "[SKIP] test_onnx_agent_inference_and_loop_break (missing " << model_path << ")\n";
        return;
    }
    std::cout << "[TEST] test_onnx_agent_inference_and_loop_break\n";
    auto model = std::make_shared<ygo_ai::OnnxPolicyValueModel>();
    std::string err;
    Expect(model->Load(model_path, &err), "OnnxPolicyValueModel::Load succeeds");

    ygo_ai::DecisionContext ctx;
    ctx.type = ygo_ai::DecisionType::IdleCmd;
    ctx.player = 0;
    ctx.state.perspective_player = 0;
    ctx.state.turn_player = 0;
    ctx.state.turn_count = 1;
    ctx.state.phase = PHASE_MAIN1;
    ctx.state.lp[0] = 8000;
    ctx.state.lp[1] = 8000;
    ctx.state.opp_deck_count = 35;

    ygo_ai::LegalAction a0;
    a0.action_id = 0;
    a0.category = "activate";
    a0.card_code = 2526224;
    a0.location = LOCATION_HAND;
    ctx.legal_actions.push_back(a0);

    ygo_ai::LegalAction a1;
    a1.action_id = 1;
    a1.category = "to_ep";
    ctx.legal_actions.push_back(a1);

    // Verify finite output including empty-entity observation
    const ygo_ai::TensorObservation obs = ygo_ai::TensorEncoder(&ir_db).Encode(ctx, nullptr);
    const auto ev = model->Evaluate(obs);
    Expect(ev.logits.size() == 2, "ONNX logits size == 2");
    Expect(std::isfinite(ev.logits[0]) && std::isfinite(ev.logits[1]), "ONNX logits finite");
    Expect(std::isfinite(ev.value) && ev.value >= -1.0f && ev.value <= 1.0f, "ONNX value in [-1,1]");

    // Repeated identical state+action must trigger loop break and switch action
    ygo_ai::OnnxPolicyValueAgent agent(model, &ir_db, 0.0f, 123, true);
    const uint32_t first = agent.ChooseActionIndex(ctx);
    bool switched = false;
    for (int i = 0; i < 8; ++i) {
        if (agent.ChooseActionIndex(ctx) != first) {
            switched = true;
            break;
        }
    }
    Expect(switched, "loop suppression switches action on repeated identical state");
    Expect(agent.LoopBreaks() > 0, "loop_breaks > 0 after forced switch");
#endif
}

void TestNeuralSearchFairView(const ygo_ai::CardIRDatabase& ir_db) {
#ifndef YGO_HAS_ONNXRUNTIME
    (void)ir_db;
    std::cout << "[SKIP] test_neural_search_fair_view (built without ORT)\n";
#else
    const std::string model_path = "data/checkpoints/ygo_pv_smoke.onnx";
    if (!std::filesystem::exists(model_path)) {
        std::cout << "[SKIP] test_neural_search_fair_view (missing " << model_path << ")\n";
        return;
    }
    std::cout << "[TEST] test_neural_search_fair_view\n";
    auto model = std::make_shared<ygo_ai::OnnxPolicyValueModel>();
    std::string err;
    Expect(model->Load(model_path, &err), "NeuralSearch model load succeeds");

    ygo_ai::DuelConfig cfg;
    cfg.cdb_path = "assets/cards.cdb";
    cfg.script_dir = "third_party/ygopro-scripts";
    cfg.deck0_path = "assets/decks/fire_king_modern_ht.ydk";
    cfg.deck1_path = "assets/decks/fire_king_modern_ht.ydk";
    cfg.seed = 20261255;
    cfg.record_actions = true;
    cfg.max_decisions = 60;
    cfg.max_turns = 8;

    ygo_ai::NeuralSearchConfig scfg;
    scfg.determinizations = 2;
    scfg.max_candidates = 2;
    scfg.lookahead_steps = 1;
    scfg.seed = 77;
    ygo_ai::NeuralSearchAgent p0(model, &ir_db, scfg);
    ygo_ai::RandomHeuristicAgent p1(88);
    const auto r = ygo_ai::DuelRunner(cfg).RunMatch(p0, p1, &ir_db);
    Expect(r.retry_count == 0, "neural_search retry_count == 0");
    Expect(r.script_errors == 0, "neural_search script_errors == 0");
    Expect(r.fog_of_war_violations == 0, "neural_search fog_of_war_violations == 0");
    Expect(p0.LeafEvals() > 0, "neural_search leaf_evals > 0");
#endif
}

void TestSideDeckAndBo3Invariants(const ygo_ai::CardIRDatabase& ir_db) {
    std::cout << "[TEST] test_side_deck_and_bo3_invariants\n";
    // Build a temporary YDK with a valid 15-card !side (including extra & main staples)
    const std::string base_path = "assets/decks/fire_king_modern_ht.ydk";
    ygo_ai::DeckData base = ygo_ai::LoadYdkDeck(base_path);
    Expect(!base.main.empty(), "base main deck non-empty");

    // Populate a synthetic 15-card side deck with known main & extra cards from cards.cdb
    const std::string cdb = "assets/cards.cdb";
    std::vector<uint32_t> side_cards = {
        41420027, // 神之宣告 (Counter Trap, going-first)
        10045474, // 无限泡影 (Trap/handtrap)
        14558127, // 灰流丽 (handtrap)
        23434538, // 增殖的G (handtrap)
        18144507, // 羽毛扫 (normal spell board break)
        53129443, // 黑洞 (normal spell board break)
        19613556, // 大风暴 (check if extra? No, spell)
        27204311, // 原始生命态 尼比鲁 (handtrap)
        94145021, // 锁鸟 (handtrap)
        59438930, // 幽鬼兔 (handtrap)
        73642296, // 屋敷童 (handtrap)
        65681983, // 抹杀之指名者 (quick spell)
        24224830, // 墓穴的指名者 (quick spell)
        97268402, // 效遮 (handtrap)
        48130397  // 超融合 (quick spell)
    };
    const std::filesystem::path tmp_ydk = std::filesystem::temp_directory_path() / "ygo_m8_side_test.ydk";
    {
        std::ofstream ofs(tmp_ydk);
        ofs << "#main\n";
        for (uint32_t c : base.main) ofs << c << "\n";
        ofs << "#extra\n";
        for (uint32_t c : base.extra) ofs << c << "\n";
        ofs << "!side\n";
        for (uint32_t c : side_cards) ofs << c << "\n";
    }
    const ygo_ai::DeckData parsed = ygo_ai::LoadYdkDeck(tmp_ydk.string());
    std::error_code ec;
    std::filesystem::remove(tmp_ydk, ec);

    Expect(parsed.main.size() == base.main.size(), "parsed !side keeps main size");
    Expect(parsed.extra.size() == base.extra.size(), "parsed !side keeps extra size");
    Expect(parsed.side.size() == 15, "parsed !side has 15 cards");
    Expect(ygo_ai::IsExtraDeckCard(cdb, 41420027) == false, "Solemn Judgment is not extra");
    Expect(ygo_ai::IsExtraDeckCard(cdb, 86066372) == true, "Accesscode Talker is extra");

    // Verify 1:1 zone-preserving swap invariant for both going first and going second
    auto multiset_of = [](const ygo_ai::DeckData& d) {
        std::vector<uint32_t> all;
        all.insert(all.end(), d.main.begin(), d.main.end());
        all.insert(all.end(), d.extra.begin(), d.extra.end());
        all.insert(all.end(), d.side.begin(), d.side.end());
        std::sort(all.begin(), all.end());
        return all;
    };
    const auto base_all = multiset_of(parsed);

    for (bool going_first : {true, false}) {
        ygo_ai::DeckData swapped_deck;
        const int swaps = ygo_ai::ApplySideDeckSwap(parsed, swapped_deck, going_first, cdb, &ir_db, 6);
        Expect(swaps >= 0 && swaps <= 6, "side swaps within budget");
        Expect(swapped_deck.main.size() == parsed.main.size(), "swap preserves main count");
        Expect(swapped_deck.extra.size() == parsed.extra.size() && swapped_deck.extra.size() <= 15,
               "swap preserves extra count <= 15");
        Expect(swapped_deck.side.size() == parsed.side.size() && swapped_deck.side.size() <= 15,
               "swap preserves side count <= 15");
        Expect(multiset_of(swapped_deck) == base_all, "swap preserves exact card multiset");
        for (uint32_t c : swapped_deck.main) {
            Expect(!ygo_ai::IsExtraDeckCard(cdb, c), "no extra card leaked into main");
        }
        for (uint32_t c : swapped_deck.extra) {
            Expect(ygo_ai::IsExtraDeckCard(cdb, c), "no main card leaked into extra");
        }
    }

    // Verify memory deck override runs cleanly with FoW/retry/script invariants
    ygo_ai::DeckData ovr0, ovr1;
    ygo_ai::ApplySideDeckSwap(parsed, ovr0, true, cdb, &ir_db, 6);
    ygo_ai::ApplySideDeckSwap(parsed, ovr1, false, cdb, &ir_db, 6);
    ygo_ai::DuelConfig cfg;
    cfg.cdb_path = cdb;
    cfg.script_dir = "third_party/ygopro-scripts";
    cfg.deck0_path = base_path;
    cfg.deck1_path = base_path;
    cfg.use_deck0_override = true;
    cfg.deck0_override = ovr0;
    cfg.use_deck1_override = true;
    cfg.deck1_override = ovr1;
    cfg.seed = 20261288;
    const auto r = ygo_ai::DuelRunner(cfg).RunRandomMatch(&ir_db);
    Expect(r.retry_count == 0, "override match retry_count == 0");
    Expect(r.script_errors == 0, "override match script_errors == 0");
    Expect(r.fog_of_war_violations == 0, "override match fog_of_war_violations == 0");
}

void TestHistoryAndArchetypeFoW(const ygo_ai::CardIRDatabase& ir_db) {
    std::cout << "[TEST] test_history_and_archetype_fow\n";
    ygo_ai::BeliefEngine belief(0, &ir_db);

    // Observe public opponent state (revealed monster + masked hand/facedown)
    ygo_ai::FullDuelState st;
    st.perspective_player = 0;
    st.turn_player = 1;
    st.turn_count = 3;
    st.phase = PHASE_MAIN1;
    st.lp[0] = 6000;
    st.lp[1] = 8000;
    st.opp_deck_count = 34;

    ygo_ai::CardInstanceState opp_hidden;
    opp_hidden.controller = 1;
    opp_hidden.location = LOCATION_HAND;
    opp_hidden.is_masked = true;
    opp_hidden.code = 0;
    st.field_cards.push_back(opp_hidden);

    ygo_ai::CardInstanceState opp_pub;
    opp_pub.controller = 1;
    opp_pub.location = LOCATION_MZONE;
    opp_pub.is_masked = false;
    opp_pub.code = 6327734; // Mikanko card (reflect archetype)
    st.field_cards.push_back(opp_pub);

    belief.ObserveState(st);
    const ygo_ai::BeliefSnapshot snap = belief.GetSnapshot();
    Expect(snap.archetype_profile.reflect_threat >= 0.0f && snap.archetype_profile.reflect_threat <= 1.0f,
           "archetype reflect_threat in [0,1]");
    Expect(snap.archetype_profile.handtrap_density >= 0.0f && snap.archetype_profile.handtrap_density <= 1.0f,
           "archetype handtrap_density in [0,1]");
    const nlohmann::json bjson = snap.ToJson();
    Expect(bjson.contains("archetype_profile"), "BeliefSnapshot::ToJson contains archetype_profile");

    // Verify facedown set event (kind=4) leaks zero IR tags even if caller erroneously passed a code
    std::vector<ygo_ai::PublicHistoryEvent> hist_set_zero;
    ygo_ai::PublicHistoryEvent ev_zero;
    ev_zero.actor = 1; ev_zero.turn = 2; ev_zero.phase = PHASE_MAIN1;
    ev_zero.event_kind = 4; ev_zero.card_code = 0; ev_zero.chain_depth = 0;
    hist_set_zero.push_back(ev_zero);

    std::vector<ygo_ai::PublicHistoryEvent> hist_set_ash;
    ygo_ai::PublicHistoryEvent ev_ash = ev_zero;
    ev_ash.card_code = 14558127; // Ash Blossom
    hist_set_ash.push_back(ev_ash);

    ygo_ai::DecisionContext ctx_a;
    ctx_a.state = st;
    ctx_a.belief = &snap;
    ctx_a.public_history = &hist_set_zero;
    ygo_ai::DecisionContext ctx_b = ctx_a;
    ctx_b.public_history = &hist_set_ash;

    ygo_ai::TensorEncoder enc(&ir_db);
    const auto obs_a = enc.Encode(ctx_a, &snap);
    const auto obs_b = enc.Encode(ctx_b, &snap);

    Expect(ygo_ai::kGlobalFeatDim == 80, "kGlobalFeatDim == 80");
    Expect(ygo_ai::kEntityFeatDim == 49, "kEntityFeatDim == 49");
    Expect(ygo_ai::kActionFeatDim == 36, "kActionFeatDim == 36");
    Expect(ygo_ai::kHistoryFeatDim == 24, "kHistoryFeatDim == 24");
    Expect(obs_a.history_feats.size() == 1 && obs_b.history_feats.size() == 1, "history size == 1");
    Expect(std::memcmp(obs_a.history_feats[0].data(), obs_b.history_feats[0].data(),
                       sizeof(obs_a.history_feats[0])) == 0,
           "set/facedown history event ignores card_code (FoW safe)");
    Expect(std::memcmp(obs_a.global_feats.data(), obs_b.global_feats.data(),
                       sizeof(obs_a.global_feats)) == 0,
           "global aggregate features ignore facedown card_code (FoW safe)");
    for (float v : obs_a.global_feats) {
        Expect(std::isfinite(v), "global feature finite");
    }
    for (float v : obs_a.history_feats[0]) {
        Expect(std::isfinite(v), "history feature finite");
    }
    const auto j = obs_a.ToJson();
    Expect(j.contains("history") && j["global"].size() == 80, "TensorObservation::ToJson has history & 80-dim global");

    // Explicit LIFO chain ownership & chain-top public IR encoding (g[48..63])
    ygo_ai::DecisionContext chain_ctx;
    chain_ctx.type = ygo_ai::DecisionType::SelectChain;
    chain_ctx.player = 0;
    chain_ctx.state.perspective_player = 0;
    chain_ctx.state.turn_count = 1;
    chain_ctx.state.phase = PHASE_MAIN1;
    chain_ctx.state.lp[0] = 8000;
    chain_ctx.state.lp[1] = 8000;
    ygo_ai::ChainLinkState cl1;
    cl1.chain_index = 1; cl1.triggering_player = 1; cl1.code = 14558127; cl1.triggering_location = LOCATION_HAND;
    ygo_ai::ChainLinkState cl2;
    cl2.chain_index = 2; cl2.triggering_player = 0; cl2.code = 24224830; cl2.triggering_location = LOCATION_SZONE;
    chain_ctx.state.current_chain = {cl1, cl2};
    const auto obs_self_top = enc.Encode(chain_ctx, &snap);
    Expect(obs_self_top.global_feats[48] == 1.0f, "chain nonempty");
    Expect(obs_self_top.global_feats[49] == 1.0f && obs_self_top.global_feats[50] == 0.0f, "chain top is self");
    Expect(std::fabs(obs_self_top.global_feats[51] - 0.5f) < 1e-5f, "chain self ratio 0.5");
    Expect(std::fabs(obs_self_top.global_feats[52] - 0.5f) < 1e-5f, "chain opp ratio 0.5");
    Expect(obs_self_top.global_feats[53] == 1.0f, "is_select_chain == 1");
    Expect(obs_self_top.global_feats[54] == 1.0f, "chain prev is opp");
    Expect(obs_self_top.global_feats[63] == 1.0f && obs_self_top.global_feats[62] == 0.0f, "chain top from field");

    chain_ctx.state.current_chain = {cl1};
    const auto obs_opp_top = enc.Encode(chain_ctx, &snap);
    Expect(obs_opp_top.global_feats[49] == 0.0f && obs_opp_top.global_feats[50] == 1.0f, "chain top is opp");
    Expect(obs_opp_top.global_feats[54] == 0.0f, "single link has no prev opp");
    Expect(obs_opp_top.global_feats[62] == 1.0f && obs_opp_top.global_feats[63] == 0.0f, "chain top from hand");

    // M13: Selection intent encoding (DESTROY vs TOGRAVE, SELECT_EFFECTYN, SELECT_OPTION, ownership)
    ygo_ai::DecisionContext sel_destroy;
    sel_destroy.type = ygo_ai::DecisionType::SelectCard;
    sel_destroy.player = 0;
    sel_destroy.cancelable = true;
    sel_destroy.min_select = 1;
    sel_destroy.max_select = 2;
    sel_destroy.hint_msg = 502; // HINTMSG_DESTROY
    sel_destroy.cand_self_count = 1;
    sel_destroy.cand_opp_count = 1;
    sel_destroy.cand_deck_gy_count = 0;
    sel_destroy.state.perspective_player = 0;
    sel_destroy.state.turn_count = 2;
    sel_destroy.state.phase = PHASE_MAIN1;
    ygo_ai::LegalAction sa0; sa0.action_id = 0; sa0.category = "select_card"; sa0.card_code = 14558127; sa0.location = LOCATION_MZONE; sa0.target_controller = 0;
    ygo_ai::LegalAction sa1; sa1.action_id = 1; sa1.category = "select_card"; sa1.card_code = 24224830; sa1.location = LOCATION_SZONE; sa1.target_controller = 1;
    sel_destroy.legal_actions = {sa0, sa1};
    const auto obs_dest = enc.Encode(sel_destroy, &snap);
    Expect(obs_dest.global_feats[64] == 1.0f && obs_dest.global_feats[65] == 0.0f, "SELECT_CARD HINTMSG_DESTROY slot g[64]");
    Expect(std::fabs(obs_dest.global_feats[73] - 0.2f) < 1e-5f, "min_select norm 1/5");
    Expect(std::fabs(obs_dest.global_feats[74] - 0.4f) < 1e-5f, "max_select norm 2/5");
    Expect(obs_dest.global_feats[75] == 1.0f, "cancelable flag g[75]");
    Expect(obs_dest.global_feats[76] == 0.0f && obs_dest.global_feats[77] == 0.0f && obs_dest.global_feats[78] == 1.0f,
           "mixed self/opp candidate ownership g[78]");
    Expect(obs_dest.action_feats[0][33] == 1.0f && obs_dest.action_feats[0][34] == 0.0f, "action 0 target is self");
    Expect(obs_dest.action_feats[1][33] == 0.0f && obs_dest.action_feats[1][34] == 1.0f, "action 1 target is opp");

    ygo_ai::DecisionContext sel_gy = sel_destroy;
    sel_gy.hint_msg = 504; // HINTMSG_TOGRAVE
    sel_gy.cancelable = false;
    sel_gy.cand_self_count = 2;
    sel_gy.cand_opp_count = 0;
    sel_gy.cand_deck_gy_count = 1;
    const auto obs_gy = enc.Encode(sel_gy, &snap);
    Expect(obs_gy.global_feats[64] == 0.0f && obs_gy.global_feats[65] == 1.0f, "SELECT_CARD HINTMSG_TOGRAVE slot g[65]");
    Expect(obs_gy.global_feats[76] == 1.0f && obs_gy.global_feats[79] == 1.0f, "pure self + deck/gy flags");

    ygo_ai::DecisionContext sel_yn;
    sel_yn.type = ygo_ai::DecisionType::SelectEffectYN;
    sel_yn.player = 0;
    sel_yn.state.perspective_player = 0;
    sel_yn.legal_actions = {{0, "yes", 14558127, 100, 0, 0, 1, {}, false}, {1, "no", 14558127, 100, 0, 0, 0, {}, false}};
    const auto obs_yn = enc.Encode(sel_yn, &snap);
    Expect(obs_yn.global_feats[72] == 1.0f, "SELECT_EFFECTYN sets intent slot g[72]");

    ygo_ai::DecisionContext sel_opt;
    sel_opt.type = ygo_ai::DecisionType::SelectOption;
    sel_opt.player = 0;
    sel_opt.state.perspective_player = 0;
    sel_opt.legal_actions = {{0, "option", 0, 10, 0, 0, 0, {}, false}, {1, "option", 0, 11, 0, 0, 1, {}, false}};
    const auto obs_opt = enc.Encode(sel_opt, &snap);
    Expect(obs_opt.global_feats[72] == 1.0f, "SELECT_OPTION sets intent slot g[72]");

    // M13: Runtime HOPT flag flips 0 -> 1 on activation and resets to 0 on new turn clear, FoW safe
    ygo_ai::DecisionContext hopt_ctx;
    hopt_ctx.type = ygo_ai::DecisionType::IdleCmd;
    hopt_ctx.player = 0;
    hopt_ctx.state.perspective_player = 0;
    hopt_ctx.state.turn_count = 1;
    hopt_ctx.state.phase = PHASE_MAIN1;
    ygo_ai::CardInstanceState my_ash;
    my_ash.code = 14558127; my_ash.controller = 0; my_ash.location = LOCATION_HAND; my_ash.sequence = 0; my_ash.position = POS_FACEUP_ATTACK;
    ygo_ai::CardInstanceState opp_hidden_hopt;
    opp_hidden_hopt.code = 0; opp_hidden_hopt.controller = 1; opp_hidden_hopt.location = LOCATION_HAND; opp_hidden_hopt.sequence = 0; opp_hidden_hopt.position = POS_FACEDOWN_DEFENSE; opp_hidden_hopt.is_masked = true;
    hopt_ctx.state.field_cards = {my_ash, opp_hidden_hopt};
    hopt_ctx.legal_actions = {{0, "activate", 14558127, 0, LOCATION_HAND, 0, 5, {}, false}};
    const auto obs_h0 = enc.Encode(hopt_ctx, &snap);
    Expect(obs_h0.entity_feats[0][48] == 0.0f && obs_h0.action_feats[0][32] == 0.0f, "HOPT used initially 0");

    hopt_ctx.state.used_hopt_codes[0] = {14558127};
    hopt_ctx.state.used_hopt_codes[1] = {14558127};
    const auto obs_h1 = enc.Encode(hopt_ctx, &snap);
    Expect(obs_h1.entity_feats[0][48] == 1.0f && obs_h1.action_feats[0][32] == 1.0f, "HOPT used flips to 1 after activation");
    Expect(obs_h1.entity_feats[1][48] == 0.0f && obs_h1.entity_feats[1][8] == 1.0f, "Hidden opponent card never leaks HOPT flag");

    hopt_ctx.state.used_hopt_codes[0].clear();
    hopt_ctx.state.used_hopt_codes[1].clear();
    const auto obs_h2 = enc.Encode(hopt_ctx, &snap);
    Expect(obs_h2.entity_feats[0][48] == 0.0f && obs_h2.action_feats[0][32] == 0.0f, "HOPT used resets to 0 on new turn");
}

void TestOnnxDualVersionCompat(const ygo_ai::CardIRDatabase& ir_db) {
#ifndef YGO_HAS_ONNXRUNTIME
    (void)ir_db;
    std::cout << "[SKIP] test_onnx_dual_version_compat (built without ORT)\n";
#else
    std::cout << "[TEST] test_onnx_dual_version_compat\n";
    ygo_ai::DecisionContext ctx;
    ctx.type = ygo_ai::DecisionType::IdleCmd;
    ctx.player = 0;
    ctx.state.perspective_player = 0;
    ctx.state.turn_count = 1;
    ctx.state.phase = PHASE_MAIN1;
    ctx.state.lp[0] = 8000;
    ctx.state.lp[1] = 8000;
    ygo_ai::LegalAction a0; a0.action_id = 0; a0.category = "to_ep";
    ygo_ai::LegalAction a1; a1.action_id = 1; a1.category = "to_bp";
    ctx.legal_actions = {a0, a1};

    std::vector<ygo_ai::PublicHistoryEvent> hist;
    ygo_ai::PublicHistoryEvent he;
    he.actor = 0; he.turn = 1; he.phase = PHASE_MAIN1; he.event_kind = 1; he.card_code = 14558127; he.chain_depth = 0;
    hist.push_back(he);
    ctx.public_history = &hist;

    const auto obs = ygo_ai::TensorEncoder(&ir_db).Encode(ctx, nullptr);

    const std::string legacy_path = "data/selfplay/ocg_meta_m75/models/champion.onnx";
    if (std::filesystem::exists(legacy_path)) {
        auto v1 = std::make_shared<ygo_ai::OnnxPolicyValueModel>();
        std::string err;
        Expect(v1->Load(legacy_path, &err), "legacy iter_0023 32-dim ONNX loads seamlessly");
        Expect(v1->ExpectedGlobalDim() == 32 && !v1->HasHistoryInput(),
               "legacy ONNX auto-detected as 32-dim no-history");
        const auto ev1 = v1->Evaluate(obs);
        Expect(ev1.logits.size() == 2 && std::isfinite(ev1.value), "legacy ONNX evaluates 48-dim+history obs cleanly");
    }

    const std::string teacher_path = "data/runs/m9_teacher_4m_smoke/model.onnx";
    if (std::filesystem::exists(teacher_path)) {
        auto v2 = std::make_shared<ygo_ai::OnnxPolicyValueModel>();
        std::string err;
        Expect(v2->Load(teacher_path, &err), "teacher_4m 48-dim+history ONNX loads seamlessly");
        Expect(v2->ExpectedGlobalDim() == 48 && v2->HasHistoryInput(),
               "teacher_4m ONNX auto-detected as 48-dim with history");
        const auto ev2 = v2->Evaluate(obs);
        Expect(ev2.logits.size() == 2 && std::isfinite(ev2.value), "teacher_4m ONNX evaluates cleanly");
    } else {
        std::cout << "[INFO] teacher_4m smoke ONNX not yet built; skipped v2 load check\n";
    }
#endif
}

void TestNeuralSearchQuiescentPuct(const ygo_ai::CardIRDatabase& ir_db) {
#ifndef YGO_HAS_ONNXRUNTIME
    (void)ir_db;
    std::cout << "[SKIP] test_neural_search_quiescent_puct (built without ORT)\n";
#else
    std::string model_path = "data/runs/m9_teacher_4m_smoke/model.onnx";
    if (!std::filesystem::exists(model_path)) {
        model_path = "data/selfplay/ocg_meta_m75/models/champion.onnx";
    }
    if (!std::filesystem::exists(model_path)) {
        std::cout << "[SKIP] test_neural_search_quiescent_puct (no ONNX model)\n";
        return;
    }
    std::cout << "[TEST] test_neural_search_quiescent_puct\n";
    auto model = std::make_shared<ygo_ai::OnnxPolicyValueModel>();
    std::string err;
    Expect(model->Load(model_path, &err), "Quiescent PUCT model loads");

    ygo_ai::DuelConfig cfg;
    cfg.cdb_path = "assets/cards.cdb";
    cfg.script_dir = "third_party/ygopro-scripts";
    cfg.deck0_path = "assets/decks/fire_king_modern_ht.ydk";
    cfg.deck1_path = "assets/decks/fire_king_modern_ht.ydk";
    cfg.seed = 20261299;
    cfg.record_actions = true;
    cfg.max_decisions = 50;
    cfg.max_turns = 6;

    ygo_ai::NeuralSearchConfig scfg;
    scfg.search_budget = 6;
    scfg.max_candidates = 4;
    scfg.lookahead_steps = 1;
    scfg.quiescent_extra_steps = 4;
    scfg.counterfactual_weight = 0.25f;
    scfg.max_search_ms = 40.0;
    scfg.seed = 99;
    ygo_ai::NeuralSearchAgent p0(model, &ir_db, scfg);
    ygo_ai::IRHeuristicAgent p1(&ir_db, 100);
    const auto r = ygo_ai::DuelRunner(cfg).RunMatch(p0, p1, &ir_db);
    Expect(r.retry_count == 0, "quiescent PUCT retry_count == 0");
    Expect(r.script_errors == 0, "quiescent PUCT script_errors == 0");
    Expect(r.fog_of_war_violations == 0, "quiescent PUCT fog_of_war_violations == 0");
    Expect(p0.LeafEvals() > 0, "quiescent PUCT leaf_evals > 0");
#endif
}

void TestSelectPlaceSpatialGuard(const ygo_ai::CardIRDatabase& ir_db) {
    std::cout << "[TEST] test_select_place_spatial_guard\n";
    ygo_ai::FullDuelState empty;
    empty.perspective_player = 0;

    // 1. All 5 MMZ open, no risk -> folded to 1 representative (center col seq=2)
    {
        const uint32_t mask_mmz = ~0x1FU;
        const auto acts = ygo_ai::BuildSelectPlaceActions(0, mask_mmz, empty, false, &ir_db);
        Expect(acts.size() == 1 && acts[0].location == LOCATION_MZONE && acts[0].sequence == 2,
               "empty MMZ folds to single center representative (seq=2)");
    }

    // 2. EMZ (5, 6) + MMZ (0..4) open -> EMZs stay separate from MMZ
    {
        const uint32_t mask_emz_mmz = ~0x7FU;
        const auto acts = ygo_ai::BuildSelectPlaceActions(0, mask_emz_mmz, empty, false, &ir_db);
        Expect(acts.size() == 3, "EMZ 5, 6 + 1 folded MMZ yields 3 actions");
        bool has_5 = false, has_6 = false, has_mmz = false;
        for (const auto& a : acts) {
            if (a.location == LOCATION_MZONE && a.sequence == 5) has_5 = true;
            if (a.location == LOCATION_MZONE && a.sequence == 6) has_6 = true;
            if (a.location == LOCATION_MZONE && a.sequence < 5) has_mmz = true;
        }
        Expect(has_5 && has_6 && has_mmz, "EMZ 5/6 preserved independently from MMZ");
    }

    // 3. Opponent facedown backrow (masked, code=0) at opp seq=2 -> player col=2 risk bucket
    {
        ygo_ai::FullDuelState st = empty;
        ygo_ai::CardInstanceState set_trap;
        set_trap.controller = 1;
        set_trap.location = LOCATION_SZONE;
        set_trap.sequence = 2; // opposite player col = 4 - 2 = 2
        set_trap.position = POS_FACEDOWN;
        set_trap.is_masked = true;
        set_trap.code = 0;
        st.field_cards.push_back(set_trap);

        const uint32_t mask_mmz = ~0x1FU;
        const auto acts = ygo_ai::BuildSelectPlaceActions(0, mask_mmz, st, false, &ir_db);
        Expect(acts.size() == 2, "opp backrow splits MMZ into safe + risk buckets");
        bool has_risk = false, has_safe = false;
        for (const auto& a : acts) {
            if (a.sequence == 2) has_risk = true;
            else has_safe = true;
        }
        Expect(has_risk && has_safe, "MMZ preserves both risk col (2) and safe col");
    }

    // 4. Symmetric mirror column mapping: opp seq=0 -> player col=4
    {
        ygo_ai::FullDuelState st = empty;
        ygo_ai::CardInstanceState set_trap;
        set_trap.controller = 1;
        set_trap.location = LOCATION_SZONE;
        set_trap.sequence = 0; // opposite player col = 4 - 0 = 4
        set_trap.position = POS_FACEDOWN;
        set_trap.is_masked = true;
        set_trap.code = 0;
        st.field_cards.push_back(set_trap);

        const uint32_t mask_mmz = ~0x1FU;
        const auto acts = ygo_ai::BuildSelectPlaceActions(0, mask_mmz, st, false, &ir_db);
        Expect(acts.size() == 2, "opp seq=0 splits MMZ into safe + risk col=4");
        bool has_col4 = false, has_col2 = false;
        for (const auto& a : acts) {
            if (a.sequence == 4) has_col4 = true;
            if (a.sequence == 2) has_col2 = true;
        }
        Expect(has_col4 && has_col2, "opp seq=0 maps to player col=4 while safe rep stays col=2");
    }

    // 5. Link risk keeps all 5 MMZ slots
    {
        const uint32_t mask_mmz = ~0x1FU;
        const auto acts = ygo_ai::BuildSelectPlaceActions(0, mask_mmz, empty, true, &ir_db);
        Expect(acts.size() == 5, "link_summon_flow preserves all 5 legal MMZ slots");
    }

    // 6. Face-up Link on field (if 146746 present in IR)
    if (ir_db.Find(146746) != nullptr && (ir_db.Find(146746)->type & TYPE_LINK) != 0) {
        ygo_ai::FullDuelState st = empty;
        ygo_ai::CardInstanceState lnk;
        lnk.controller = 0;
        lnk.location = LOCATION_MZONE;
        lnk.sequence = 5;
        lnk.position = POS_FACEUP_ATTACK;
        lnk.is_masked = false;
        lnk.code = 146746;
        st.field_cards.push_back(lnk);
        const auto acts = ygo_ai::BuildSelectPlaceActions(0, ~0x1FU, st, false, &ir_db);
        Expect(acts.size() == 5, "face-up Link monster disables MMZ folding");
    }

    // 7. Pendulum risk keeps SZONE 0 and 4 separate, folds 1..3
    if (ir_db.Find(41546) != nullptr && (ir_db.Find(41546)->type & TYPE_PENDULUM) != 0) {
        ygo_ai::FullDuelState st = empty;
        ygo_ai::CardInstanceState pend;
        pend.controller = 0;
        pend.location = LOCATION_HAND;
        pend.sequence = 0;
        pend.position = POS_FACEUP;
        pend.is_masked = false;
        pend.code = 41546;
        st.field_cards.push_back(pend);
        const uint32_t mask_sz = ~(0x1F00U); // SZONE seq 0..4
        const auto acts = ygo_ai::BuildSelectPlaceActions(0, mask_sz, st, false, &ir_db);
        Expect(acts.size() == 3, "pendulum risk keeps SZONE 0, 4 separate and folds 1..3");
        bool has_0 = false, has_4 = false, has_mid = false;
        for (const auto& a : acts) {
            if (a.location == LOCATION_SZONE && a.sequence == 0) has_0 = true;
            if (a.location == LOCATION_SZONE && a.sequence == 4) has_4 = true;
            if (a.location == LOCATION_SZONE && a.sequence >= 1 && a.sequence <= 3) has_mid = true;
        }
        Expect(has_0 && has_4 && has_mid, "SZONE pendulum endpoints 0 & 4 preserved");
    }
}

void TestNeuralSearchFoldingAndTT(const ygo_ai::CardIRDatabase& ir_db) {
    std::cout << "[TEST] test_neural_search_folding_and_tt\n";

    // 1. Canonical hash unordered-zone invariance, field sensitivity, and FoW safety
    auto make_card = [](uint8_t ctrl, uint8_t loc, uint8_t seq, uint32_t code, bool masked) {
        ygo_ai::CardInstanceState c;
        c.controller = ctrl;
        c.location = loc;
        c.sequence = seq;
        c.position = masked ? POS_FACEDOWN : POS_FACEUP_ATTACK;
        c.code = code;
        c.is_masked = masked;
        return c;
    };

    ygo_ai::DecisionContext ctx1;
    ctx1.type = ygo_ai::DecisionType::IdleCmd;
    ctx1.player = 0;
    ctx1.turn_summon_count = 1;
    ctx1.state.perspective_player = 0;
    ctx1.state.turn_count = 1;
    ctx1.state.phase = PHASE_MAIN1;
    ctx1.state.lp[0] = 8000;
    ctx1.state.lp[1] = 8000;
    ctx1.state.field_cards = {
        make_card(0, LOCATION_HAND, 0, 14558127, false),
        make_card(0, LOCATION_HAND, 1, 23434538, false),
        make_card(0, LOCATION_GRAVE, 0, 10045474, false),
        make_card(0, LOCATION_GRAVE, 1, 27204311, false),
        make_card(0, LOCATION_MZONE, 0, 59438930, false),
        make_card(1, LOCATION_SZONE, 2, 11111111, true)
    };
    ctx1.legal_actions.push_back({0, "to_ep", 0, 0, 0, 0, 0, {}, false});

    ygo_ai::DecisionContext ctx2 = ctx1;
    ctx2.state.field_cards = {
        make_card(0, LOCATION_HAND, 1, 14558127, false), // swapped hand seq
        make_card(0, LOCATION_HAND, 0, 23434538, false),
        make_card(0, LOCATION_GRAVE, 1, 10045474, false), // swapped grave seq
        make_card(0, LOCATION_GRAVE, 0, 27204311, false),
        make_card(0, LOCATION_MZONE, 0, 59438930, false),
        make_card(1, LOCATION_SZONE, 2, 22222222, true)  // different hidden code behind mask
    };

    const uint64_t h1 = ygo_ai::NeuralSearchAgent::ComputeCanonicalStateHash(ctx1, nullptr);
    const uint64_t h2 = ygo_ai::NeuralSearchAgent::ComputeCanonicalStateHash(ctx2, nullptr);
    Expect(h1 == h2, "canonical hash invariant to unordered zone order and masked hidden codes");

    ygo_ai::DecisionContext ctx_zone_diff = ctx1;
    ctx_zone_diff.state.field_cards[4].sequence = 1; // MZONE seq changed
    Expect(ygo_ai::NeuralSearchAgent::ComputeCanonicalStateHash(ctx_zone_diff, nullptr) != h1,
           "canonical hash sensitive to on-field MZONE sequence");

    ygo_ai::DecisionContext ctx_code_diff = ctx1;
    ctx_code_diff.state.field_cards[4].code = 14558127; // MZONE code changed
    Expect(ygo_ai::NeuralSearchAgent::ComputeCanonicalStateHash(ctx_code_diff, nullptr) != h1,
           "canonical hash sensitive to face-up card code");

    ygo_ai::BeliefSnapshot b_low, b_high;
    b_low.archetype_profile.otk_threat = 0.01f;
    b_high.archetype_profile.otk_threat = 0.90f;
    Expect(ygo_ai::NeuralSearchAgent::ComputeCanonicalStateHash(ctx1, &b_low) !=
               ygo_ai::NeuralSearchAgent::ComputeCanonicalStateHash(ctx1, &b_high),
           "canonical hash sensitive to quantized belief profile");

#ifdef YGO_HAS_ONNXRUNTIME
    std::string model_path = "data/runs/m9_teacher_4m_smoke/model.onnx";
    if (!std::filesystem::exists(model_path)) {
        model_path = "data/selfplay/ocg_meta_m75/models/champion.onnx";
    }
    if (!std::filesystem::exists(model_path)) {
        std::cout << "[SKIP] NeuralSearch folding/TT runtime check (no ONNX model)\n";
        return;
    }
    auto model = std::make_shared<ygo_ai::OnnxPolicyValueModel>();
    std::string err;
    Expect(model->Load(model_path, &err), "M9.5 test model loads");

    // 2. Identical hand actions -> folded into 1 class & forced-move elided (0 leaf evals)
    {
        ygo_ai::NeuralSearchConfig fcfg;
        fcfg.search_budget = 8;
        fcfg.max_candidates = 4;
        fcfg.seed = 77;
        ygo_ai::NeuralSearchAgent agent(model, &ir_db, fcfg);

        ygo_ai::DuelConfig dummy_cfg;
        std::vector<ygo_ai::RecordedAction> empty_prefix;
        agent.BindReplayContext(&dummy_cfg, &empty_prefix);

        ygo_ai::DecisionContext fctx = ctx1;
        fctx.legal_actions.clear();
        for (uint32_t i = 0; i < 3; ++i) {
            fctx.legal_actions.push_back({i, "activate", 14558127, 0, LOCATION_HAND, static_cast<uint8_t>(i), static_cast<int32_t>(i), {}, false});
        }
        const uint32_t pick = agent.ChooseActionIndex(fctx);
        Expect(pick < 3, "folded forced-move returns valid index");
        Expect(agent.FoldedActions() == 2, "3 identical hand actions fold 2 duplicates");
        Expect(agent.ElidedSearches() == 1, "single equivalence class triggers forced-move elision");
        Expect(agent.LeafEvals() == 0, "forced-move elision performs 0 simulation leaf evals");
    }

    // 3. Real match smoke verifying zero FoW violations and TT telemetry integrity
    {
        ygo_ai::DuelConfig cfg;
        cfg.cdb_path = "assets/cards.cdb";
        cfg.script_dir = "third_party/ygopro-scripts";
        cfg.deck0_path = "assets/decks/fire_king_modern_ht.ydk";
        cfg.deck1_path = "assets/decks/fire_king_modern_ht.ydk";
        cfg.seed = 20261295;
        cfg.record_actions = true;
        cfg.max_decisions = 120;
        cfg.max_turns = 8;

        ygo_ai::NeuralSearchConfig scfg;
        scfg.search_budget = 16;
        scfg.max_candidates = 4;
        scfg.lookahead_steps = 1;
        scfg.quiescent_extra_steps = 2;
        scfg.max_search_ms = 80.0;
        scfg.seed = 42;
        ygo_ai::NeuralSearchAgent p0(model, &ir_db, scfg);
        ygo_ai::IRHeuristicAgent p1(&ir_db, 43);
        const auto r = ygo_ai::DuelRunner(cfg).RunMatch(p0, p1, &ir_db);
        Expect(r.retry_count == 0, "M9.5 neural search match retry_count == 0");
        Expect(r.script_errors == 0, "M9.5 neural search match script_errors == 0");
        Expect(r.fog_of_war_violations == 0, "M9.5 neural search match fog_of_war_violations == 0");
        Expect(p0.LeafEvals() > 0, "M9.5 neural search match leaf_evals > 0");
        std::cout << "[INFO] M9.5 smoke stats: calls=" << p0.SearchCalls()
                  << " leaf_evals=" << p0.LeafEvals()
                  << " tt_hits=" << p0.TTHits()
                  << " folded=" << p0.FoldedActions()
                  << " elided=" << p0.ElidedSearches() << "\n";
    }
#endif
}

void TestMoveAdviceInvariants(const ygo_ai::CardIRDatabase& ir_db) {
#if !defined(YGO_HAS_ONNXRUNTIME)
    (void)ir_db;
    std::cout << "[SKIP] MoveAdvice invariants (ONNX Runtime disabled)\n";
#else
    std::vector<std::string> model_paths = {
        "data/selfplay/m95_teacher_4m/models/champion.onnx",
        "data/selfplay/ocg_meta_m75/models/champion.onnx"
    };

    ygo_ai::DecisionContext ctx;
    ctx.type = ygo_ai::DecisionType::IdleCmd;
    ctx.player = 0;
    ctx.state.perspective_player = 0;
    ctx.state.turn_player = 0;
    ctx.state.turn_count = 1;
    ctx.state.phase = PHASE_MAIN1;
    ctx.state.lp[0] = 8000;
    ctx.state.lp[1] = 8000;
    ctx.state.opp_deck_count = 35;

    // Own hand cards + strictly masked opponent hand card (FoW safe)
    ygo_ai::CardInstanceState c0;
    c0.code = 14558127;
    c0.controller = 0;
    c0.location = LOCATION_HAND;
    c0.sequence = 0;
    c0.position = POS_FACEUP_ATTACK;
    ctx.state.field_cards.push_back(c0);

    ygo_ai::CardInstanceState c1;
    c1.code = 14558127;
    c1.controller = 0;
    c1.location = LOCATION_HAND;
    c1.sequence = 1;
    c1.position = POS_FACEUP_ATTACK;
    ctx.state.field_cards.push_back(c1);

    ygo_ai::CardInstanceState opp_hidden;
    opp_hidden.code = 0;
    opp_hidden.controller = 1;
    opp_hidden.location = LOCATION_HAND;
    opp_hidden.sequence = 0;
    opp_hidden.position = POS_FACEDOWN_DEFENSE;
    opp_hidden.is_masked = true;
    ctx.state.field_cards.push_back(opp_hidden);

    ctx.legal_actions.push_back({0, "activate", 14558127, 0, LOCATION_HAND, 0, 0, {}, false});
    ctx.legal_actions.push_back({1, "activate", 14558127, 0, LOCATION_HAND, 1, 1, {}, false});
    ctx.legal_actions.push_back({2, "summon", 14558127, 0, LOCATION_HAND, 0, 2, {}, false});
    ctx.legal_actions.push_back({3, "to_ep", 0, 0, 0, 0, 7, {}, false});

    int tested = 0;
    for (const auto& mp : model_paths) {
        if (!std::filesystem::exists(mp)) {
            continue;
        }
        auto model = std::make_shared<ygo_ai::OnnxPolicyValueModel>();
        std::string err;
        Expect(model->Load(mp, &err), ("MoveAdvice loads model: " + mp).c_str());

        // 1. OnnxPolicyValueAgent::EvaluateAdvice
        ygo_ai::OnnxPolicyValueAgent pv_agent(model, &ir_db, 0.0f, 42, true);
        const ygo_ai::MoveAdvice pv_adv = pv_agent.EvaluateAdvice(ctx, 3);
        Expect(pv_adv.root_value >= -1.0f && pv_adv.root_value <= 1.0f, "PV root_value in [-1, 1]");
        Expect(pv_adv.root_win_prob >= 0.0 && pv_adv.root_win_prob <= 1.0, "PV root_win_prob in [0, 1]");
        Expect(pv_adv.top_candidates.size() == 3, "PV returns requested top_k=3");
        double pv_prior_sum = 0.0;
        for (size_t i = 0; i < pv_adv.top_candidates.size(); ++i) {
            const auto& it = pv_adv.top_candidates[i];
            Expect(it.prior >= 0.0 && it.prior <= 1.0001, "PV candidate prior in [0, 1]");
            Expect(it.q_value >= 0.0 && it.q_value <= 1.0, "PV candidate q_value in [0, 1]");
            Expect(it.visits == 0, "PV mode visits == 0");
            pv_prior_sum += it.prior;
            if (i > 0) {
                Expect(pv_adv.top_candidates[i - 1].prior >= it.prior - 1e-12, "PV candidates sorted by prior desc");
            }
        }
        Expect(pv_prior_sum <= 1.001, "PV top_k prior sum <= 1");
        Expect(pv_agent.InferencesRun() == 0, "PV EvaluateAdvice is read-only (does not mutate counters)");

        // 2. NeuralSearchAgent::EvaluateAdvice (graceful folded-prior fallback without replay context)
        ygo_ai::NeuralSearchConfig ncfg;
        ncfg.search_budget = 8;
        ncfg.max_candidates = 4;
        ygo_ai::NeuralSearchAgent ns_agent(model, &ir_db, ncfg);
        const ygo_ai::MoveAdvice ns_adv = ns_agent.EvaluateAdvice(ctx, 3);
        Expect(ns_adv.root_value >= -1.0f && ns_adv.root_value <= 1.0f, "NS root_value in [-1, 1]");
        Expect(ns_adv.root_win_prob >= 0.0 && ns_adv.root_win_prob <= 1.0, "NS root_win_prob in [0, 1]");
        Expect(ns_adv.folded_actions >= 1, "NS EvaluateAdvice folds duplicate hand actions");
        Expect(ns_adv.top_candidates.size() >= 1 && ns_adv.top_candidates.size() <= 3, "NS returns bounded candidates");
        double ns_prior_sum = 0.0;
        for (const auto& it : ns_adv.top_candidates) {
            Expect(it.prior >= 0.0 && it.prior <= 1.0001, "NS candidate prior in [0, 1]");
            Expect(it.q_value >= 0.0 && it.q_value <= 1.0, "NS candidate q_value in [0, 1]");
            ns_prior_sum += it.prior;
        }
        Expect(ns_prior_sum <= 1.001, "NS prior sum <= 1");
        Expect(ns_agent.SearchCalls() == 0, "NS EvaluateAdvice is read-only (does not mutate counters)");
        ++tested;
    }
    Expect(tested >= 1, "MoveAdvice tested at least one ONNX model");
#endif
}

void TestPhase0DeckShuffleDiversity(const ygo_ai::CardIRDatabase& ir_db) {
    std::set<std::vector<uint32_t>> unique_hands;
    const uint64_t base_seed = 0x20261225ABCDEF01ULL;
    for (int i = 0; i < 10; ++i) {
        ygo_ai::DuelConfig cfg;
        cfg.cdb_path = "assets/cards.cdb";
        cfg.script_dir = "third_party/ygopro-scripts";
        cfg.deck0_path = "assets/decks/fire_king_p0.ydk";
        cfg.deck1_path = "assets/decks/fire_king_p0.ydk";
        cfg.seed = base_seed + static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL;
        cfg.shuffle_decks_on_start = true;
        cfg.max_turns = 1;
        cfg.max_decisions = 20;
        Expect((cfg.duel_opt & DUEL_PSEUDO_SHUFFLE) == 0, "DUEL_PSEUDO_SHUFFLE must be disabled");
        ygo_ai::IRHeuristicAgent p0(&ir_db, 100 + i);
        ygo_ai::IRHeuristicAgent p1(&ir_db, 200 + i);
        const auto r = ygo_ai::DuelRunner(cfg).RunMatch(p0, p1, &ir_db);
        Expect(r.opening_hand_p0.size() == 5, "Phase 0 opening hand has 5 cards");
        std::vector<uint32_t> sorted_hand = r.opening_hand_p0;
        std::sort(sorted_hand.begin(), sorted_hand.end());
        std::cout << "[INFO] ShuffleTest game " << i << " seed=" << cfg.seed << " hand=[";
        for (size_t k = 0; k < sorted_hand.size(); ++k) {
            if (k > 0) std::cout << ",";
            std::cout << sorted_hand[k];
        }
        std::cout << "]\n";
        unique_hands.insert(sorted_hand);
    }
    std::cout << "[INFO] ShuffleTest unique opening hands across 10 games: " << unique_hands.size() << "/10\n";
    Expect(unique_hands.size() >= 8, "Phase 0: 10 games same deck must produce >= 8 distinct opening hands");

    // Verify no-shuffle mode preserves deterministic deck order (required for .yrp replays)
    std::vector<uint32_t> fixed_hands[2];
    for (int i = 0; i < 2; ++i) {
        ygo_ai::DuelConfig cfg;
        cfg.cdb_path = "assets/cards.cdb";
        cfg.script_dir = "third_party/ygopro-scripts";
        cfg.deck0_path = "assets/decks/fire_king_p0.ydk";
        cfg.deck1_path = "assets/decks/fire_king_p0.ydk";
        cfg.seed = 0x1111222233334444ULL + static_cast<uint64_t>(i);
        cfg.shuffle_decks_on_start = false;
        cfg.max_turns = 1;
        cfg.max_decisions = 20;
        ygo_ai::IRHeuristicAgent p0(&ir_db, 10 + i);
        ygo_ai::IRHeuristicAgent p1(&ir_db, 20 + i);
        const auto r = ygo_ai::DuelRunner(cfg).RunMatch(p0, p1, &ir_db);
        fixed_hands[i] = r.opening_hand_p0;
    }
    Expect(fixed_hands[0] == fixed_hands[1], "no-shuffle replay mode keeps identical opening hand");

    // Verify stall_timeout triggers cleanly when max_turns is exceeded
    {
        ygo_ai::DuelConfig cfg;
        cfg.cdb_path = "assets/cards.cdb";
        cfg.script_dir = "third_party/ygopro-scripts";
        cfg.deck0_path = "assets/decks/test_vanilla_p0.ydk";
        cfg.deck1_path = "assets/decks/test_vanilla_p1.ydk";
        cfg.seed = 0xCAFEBABE12345678ULL;
        cfg.shuffle_decks_on_start = true;
        cfg.max_turns = 1;
        cfg.max_decisions = 200;
        ygo_ai::IRHeuristicAgent p0(&ir_db, 7);
        ygo_ai::IRHeuristicAgent p1(&ir_db, 8);
        const auto r = ygo_ai::DuelRunner(cfg).RunMatch(p0, p1, &ir_db);
        Expect(r.stall_timeout, "max_turns=1 triggers stall_timeout flag");
    }
}

void TestM16PcrAndGumbelInvariants(const ygo_ai::CardIRDatabase& ir_db) {
    std::cout << "[TEST] test_m16_pcr_and_gumbel_invariants\n";

    // 1. Completed-Q target distribution validity, symmetry split & determinism (zero Gumbel noise leak)
    {
        const std::vector<double> group_lse = {1.2, 0.5, -0.3};
        const std::vector<uint32_t> visits = {4, 2, 0};
        const std::vector<double> q_hat = {0.75, 0.25, 0.5};
        const std::vector<std::vector<uint32_t>> members = {{0, 1}, {2}, {3}};
        const std::vector<float> act_logits = {0.5f, 0.5f, 0.5f, -0.3f};

        const auto t1 = ygo_ai::NeuralSearchAgent::ComputeGumbelCompletedQTarget(
            group_lse, visits, q_hat, 0.2, members, act_logits, 50.0f, 1.0f);
        const auto t2 = ygo_ai::NeuralSearchAgent::ComputeGumbelCompletedQTarget(
            group_lse, visits, q_hat, 0.2, members, act_logits, 50.0f, 1.0f);
        Expect(t1.size() == 4, "M16 Completed-Q target matches legal action count");
        Expect(t1 == t2, "M16 Completed-Q target is deterministic (no Gumbel noise leakage)");
        double sum = 0.0;
        bool all_ok = true;
        for (float v : t1) {
            if (!std::isfinite(v) || v < 0.0f) {
                all_ok = false;
            }
            sum += static_cast<double>(v);
        }
        Expect(all_ok, "M16 Completed-Q target entries finite and non-negative");
        Expect(std::abs(sum - 1.0) < 1e-5, "M16 Completed-Q target sums to 1.0");
        // Group 0 has higher logit and higher Q than group 1 -> higher probability mass
        Expect((t1[0] + t1[1]) > t1[2], "M16 Completed-Q favors higher logit/Q group");
        // Equal intra-group logits split group mass evenly
        Expect(std::abs(t1[0] - t1[1]) < 1e-5, "M16 Completed-Q splits equal-logit symmetry group evenly");

        // Robustness against NaN / extreme values
        const std::vector<double> bad_q = {std::numeric_limits<double>::quiet_NaN(), 1.5, -0.5};
        const auto t_safe = ygo_ai::NeuralSearchAgent::ComputeGumbelCompletedQTarget(
            group_lse, visits, bad_q, std::numeric_limits<double>::quiet_NaN(), members, act_logits, 50.0f, 1.0f);
        double safe_sum = 0.0;
        bool safe_ok = true;
        for (float v : t_safe) {
            if (!std::isfinite(v) || v < 0.0f) safe_ok = false;
            safe_sum += static_cast<double>(v);
        }
        Expect(safe_ok && std::abs(safe_sum - 1.0) < 1e-5, "M16 Completed-Q handles NaN/out-of-range safely");
    }

    // 2. N_legal == 1 fast early exit (0 model forward, 0 sims, policy_mask=0, empty target)
    {
        ygo_ai::NeuralSearchConfig ncfg;
        ncfg.root_search_mode = "gumbel";
        ncfg.pcr_full_prob = 0.5f;
        ygo_ai::NeuralSearchAgent agent(nullptr, &ir_db, ncfg);
        ygo_ai::DecisionContext ctx1;
        ctx1.type = ygo_ai::DecisionType::IdleCmd;
        ctx1.player = 0;
        ctx1.legal_actions.push_back({0, "to_ep", 0, 0, 0, 0, 7, {}, false});
        const uint32_t chosen = agent.ChooseActionIndex(ctx1);
        Expect(chosen == 0, "M16 N_legal==1 returns index 0");
        Expect(agent.InferencesRun() == 0, "M16 N_legal==1 skips model forward (0 inferences)");
        Expect(agent.LeafEvals() == 0 && agent.PuctSims() == 0, "M16 N_legal==1 runs 0 simulations");
        Expect(agent.LastPolicyMask() == 0.0f && agent.LastPolicyTarget().empty(),
               "M16 N_legal==1 sets policy_mask=0 and empty policy_target");
    }

#if defined(YGO_HAS_ONNXRUNTIME)
    // 3. End-to-end Gumbel + PCR match FoW safety & target invariants
    const std::string model_path = "data/selfplay/m13_arch/models/champion.onnx";
    const std::string fallback_model = "data/selfplay/m95_teacher_4m/models/champion.onnx";
    const std::string use_model = std::filesystem::exists(model_path) ? model_path : fallback_model;
    if (std::filesystem::exists(use_model)) {
        auto model = std::make_shared<ygo_ai::OnnxPolicyValueModel>();
        std::string err;
        Expect(model->Load(use_model, &err), "M16 Gumbel loads ONNX model");

        ygo_ai::DuelConfig cfg;
        cfg.cdb_path = "assets/cards.cdb";
        cfg.script_dir = "third_party/ygopro-scripts";
        cfg.deck0_path = "assets/decks/fire_king_p0.ydk";
        cfg.deck1_path = "assets/decks/fire_king_p0.ydk";
        cfg.seed = 20261601ULL;
        cfg.record_actions = true;
        cfg.max_decisions = 120;
        cfg.max_turns = 8;

        ygo_ai::NeuralSearchConfig gcfg;
        gcfg.root_search_mode = "gumbel";
        gcfg.pcr_full_prob = 0.5f;
        gcfg.pcr_fast_temp = 0.85f;
        gcfg.gumbel_max_considered = 8;
        gcfg.gumbel_c_visit = 50.0f;
        gcfg.gumbel_c_scale = 1.0f;
        gcfg.search_budget = 16;
        gcfg.lookahead_steps = 1;
        gcfg.quiescent_extra_steps = 2;
        gcfg.max_search_ms = 120.0;
        gcfg.seed = 1601;

        ygo_ai::NeuralSearchAgent p0(model, &ir_db, gcfg);
        ygo_ai::IRHeuristicAgent p1(&ir_db, 1602);
        uint32_t checked_soft_targets = 0;
        cfg.on_decision = [&](const ygo_ai::DecisionContext& dctx, uint32_t) {
            if (dctx.player != 0) return;
            const auto& pt = p0.LastPolicyTarget();
            const float pm = p0.LastPolicyMask();
            if (!pt.empty()) {
                Expect(pm > 0.5f, "M16 non-empty Gumbel policy_target implies policy_mask=1");
                Expect(pt.size() == dctx.legal_actions.size(), "M16 policy_target matches legal_actions size");
                double s = 0.0;
                for (float v : pt) {
                    Expect(std::isfinite(v) && v >= 0.0f, "M16 policy_target entry finite and >= 0");
                    s += static_cast<double>(v);
                }
                Expect(std::abs(s - 1.0) < 1e-4, "M16 policy_target sums to 1.0");
                ++checked_soft_targets;
            }
        };
        const auto r = ygo_ai::DuelRunner(cfg).RunMatch(p0, p1, &ir_db);
        Expect(r.retry_count == 0, "M16 Gumbel match retry_count == 0");
        Expect(r.script_errors == 0, "M16 Gumbel match script_errors == 0");
        Expect(r.fog_of_war_violations == 0, "M16 Gumbel match fog_of_war_violations == 0");
        Expect(p0.PcrFullSteps() + p0.PcrFastSteps() > 0, "M16 PCR counters advance");
        std::cout << "[INFO] M16 Gumbel smoke: full=" << p0.PcrFullSteps()
                  << " fast=" << p0.PcrFastSteps()
                  << " sims=" << p0.PuctSims()
                  << " timeouts=" << p0.FullStepTimeouts()
                  << " soft_targets=" << checked_soft_targets << "\n";
    }
#endif
}

void TestM15ShadowLookaheadInvariants(const ygo_ai::CardIRDatabase& ir_db) {
    // 1. Capture real macro IdleCmd and BattleCmd snapshots from an authentic duel.
    ygo_ai::DuelConfig cfg;
    cfg.cdb_path = "assets/cards.cdb";
    cfg.script_dir = "third_party/ygopro-scripts";
    cfg.deck0_path = "assets/decks/test_vanilla_p0.ydk";
    cfg.deck1_path = "assets/decks/test_vanilla_p1.ydk";
    cfg.seed = 20261501ULL;
    cfg.max_turns = 12;
    cfg.max_decisions = 200;

    ygo_ai::DecisionContext idle_ctx;
    std::vector<ygo_ai::PublicHistoryEvent> idle_hist;
    ygo_ai::BeliefSnapshot idle_belief;
    bool got_idle = false;

    ygo_ai::DecisionContext battle_ctx;
    std::vector<ygo_ai::PublicHistoryEvent> battle_hist;
    ygo_ai::BeliefSnapshot battle_belief;
    bool got_battle = false;

    cfg.on_decision = [&](const ygo_ai::DecisionContext& dctx, uint32_t) {
        if (!got_idle && dctx.type == ygo_ai::DecisionType::IdleCmd &&
            dctx.legal_actions.size() >= 2 && dctx.state.lp[0] > 0 && dctx.state.lp[1] > 0) {
            idle_ctx = dctx;
            idle_ctx.public_history = nullptr;
            idle_ctx.belief = nullptr;
            if (dctx.public_history) idle_hist = *dctx.public_history;
            if (dctx.belief) idle_belief = *dctx.belief;
            got_idle = true;
        }
        if (!got_battle && dctx.type == ygo_ai::DecisionType::BattleCmd &&
            dctx.legal_actions.size() >= 2 && dctx.state.lp[0] > 0 && dctx.state.lp[1] > 0) {
            battle_ctx = dctx;
            battle_ctx.public_history = nullptr;
            battle_ctx.belief = nullptr;
            if (dctx.public_history) battle_hist = *dctx.public_history;
            if (dctx.belief) battle_belief = *dctx.belief;
            got_battle = true;
        }
    };

    ygo_ai::IRHeuristicAgent a0(&ir_db, 1501);
    ygo_ai::IRHeuristicAgent a1(&ir_db, 1502);
    ygo_ai::DuelRunner(cfg).RunMatch(a0, a1, &ir_db);
    Expect(got_idle, "M15 captured real IdleCmd snapshot");
    Expect(got_battle, "M15 captured real BattleCmd snapshot");

    // Lightweight mock evaluator so unit test does not depend on external ONNX file availability.
    class StubEvaluator final : public ygo_ai::IPolicyValueEvaluator {
    public:
        bool IsLoaded() const override { return true; }
        size_t ExpectedGlobalDim() const override { return ygo_ai::kGlobalFeatDim; }
        size_t ExpectedEntityDim() const override { return ygo_ai::kEntityFeatDim; }
        size_t ExpectedActionDim() const override { return ygo_ai::kActionFeatDim; }
        bool HasHistoryInput() const override { return true; }
        ygo_ai::OnnxEvalResult Evaluate(const ygo_ai::TensorObservation& obs) const override {
            ygo_ai::OnnxEvalResult r;
            const size_t n = obs.action_feats.size();
            r.logits.assign(n, 0.0f);
            for (size_t i = 0; i < n; ++i) {
                r.logits[i] = static_cast<float>(0.05 * static_cast<double>(n - i));
            }
            r.value = 0.1f;
            return r;
        }
    };
    StubEvaluator stub_eval;

    auto verify_auth_action = [](const ygo_ai::ShadowLookaheadResult& res,
                                 const std::vector<ygo_ai::LegalAction>& auth,
                                 const char* label) {
        Expect(res.shadow_used, label);
        Expect(res.shadow_intersect_count >= 2, "M15 shadow intersect_count >= 2");
        Expect(res.fallback_reason.empty(), "M15 shadow success has empty fallback_reason");
        Expect(res.recommended_auth_index < auth.size(), "M15 recommended_auth_index in range");
        bool found_id = false;
        for (const auto& a : auth) {
            if (a.action_id == res.recommended_action_id) {
                found_id = true;
                break;
            }
        }
        Expect(found_id, "M15 recommended_action_id strictly belongs to authoritative legal_actions");
    };

    // 2. Normal IdleCmd shadow K=3 lookahead
    if (got_idle) {
        ygo_ai::ShadowSnapshotSpec spec;
        spec.decision_type = idle_ctx.type;
        spec.player = idle_ctx.player;
        spec.turn_summon_count = idle_ctx.turn_summon_count;
        spec.state = idle_ctx.state;
        spec.public_history = idle_hist;
        spec.legal_actions = idle_ctx.legal_actions;
        spec.belief = idle_belief;
        spec.has_belief = true;
        spec.cdb_path = "assets/cards.cdb";
        spec.script_dir = "third_party/ygopro-scripts";
        spec.shadow_k = 3;
        spec.shadow_max_ms = 200.0;
        spec.lookahead_steps = 1;
        spec.quiescent_extra_steps = 1;
        spec.seed = 1515;

        const auto res = ygo_ai::EvaluateShadowLookahead(spec, &stub_eval, &ir_db);
        std::cout << "[INFO] M15 IdleCmd shadow: used=" << res.shadow_used
                  << " worlds=" << res.shadow_worlds_run
                  << " intersect=" << res.shadow_intersect_count
                  << " ms=" << res.shadow_ms
                  << " rec_id=" << res.recommended_action_id
                  << " reason=" << res.fallback_reason << "\n";
        verify_auth_action(res, idle_ctx.legal_actions, "M15 IdleCmd shadow_used == true");
        Expect(res.shadow_k == 3, "M15 IdleCmd shadow_k == 3");
        Expect(res.shadow_ms < 500.0, "M15 IdleCmd shadow_ms bounded under hard cap");
    }

    // 3. Normal BattleCmd shadow K=3 lookahead
    if (got_battle) {
        ygo_ai::ShadowSnapshotSpec spec;
        spec.decision_type = battle_ctx.type;
        spec.player = battle_ctx.player;
        spec.turn_summon_count = battle_ctx.turn_summon_count;
        spec.state = battle_ctx.state;
        spec.public_history = battle_hist;
        spec.legal_actions = battle_ctx.legal_actions;
        spec.belief = battle_belief;
        spec.has_belief = true;
        spec.cdb_path = "assets/cards.cdb";
        spec.script_dir = "third_party/ygopro-scripts";
        spec.shadow_k = 3;
        spec.shadow_max_ms = 200.0;
        spec.lookahead_steps = 1;
        spec.quiescent_extra_steps = 1;
        spec.seed = 1516;

        const auto res = ygo_ai::EvaluateShadowLookahead(spec, &stub_eval, &ir_db);
        std::cout << "[INFO] M15 BattleCmd shadow: used=" << res.shadow_used
                  << " worlds=" << res.shadow_worlds_run
                  << " intersect=" << res.shadow_intersect_count
                  << " ms=" << res.shadow_ms
                  << " rec_id=" << res.recommended_action_id
                  << " reason=" << res.fallback_reason << "\n";
        verify_auth_action(res, battle_ctx.legal_actions, "M15 BattleCmd shadow_used == true");
        Expect(res.shadow_ms < 500.0, "M15 BattleCmd shadow_ms bounded under hard cap");
    }

    // 4. Micro sub-window (SelectCard) must NOT trigger shadow lookahead.
    {
        ygo_ai::ShadowSnapshotSpec micro_spec;
        micro_spec.decision_type = ygo_ai::DecisionType::SelectCard;
        micro_spec.player = 0;
        micro_spec.state = got_idle ? idle_ctx.state : ygo_ai::FullDuelState{};
        micro_spec.legal_actions = {
            {0, "select_card", 100, 0, 0x04, 0, 0, {}, false},
            {1, "select_card", 200, 0, 0x04, 1, 1, {}, false},
        };
        const auto res = ygo_ai::EvaluateShadowLookahead(micro_spec, &stub_eval, &ir_db);
        Expect(!res.shadow_used, "M15 micro SelectCard shadow_used == false");
        Expect(res.fallback_reason == "unsupported_decision_type", "M15 micro SelectCard fallback reason");
    }

    // 5. Corrupt / conflicting / FoW-violating snapshots must degrade gracefully without crashing.
    {
        ygo_ai::ShadowSnapshotSpec bad_lp;
        bad_lp.decision_type = ygo_ai::DecisionType::IdleCmd;
        bad_lp.player = 0;
        bad_lp.state.perspective_player = 0;
        bad_lp.state.turn_player = 0;
        bad_lp.state.lp[0] = 0;
        bad_lp.state.lp[1] = 8000;
        bad_lp.legal_actions = {
            {0, "to_ep", 0, 0, 0, 0, 7, {}, false},
            {1, "to_bp", 0, 0, 0, 0, 6, {}, false},
        };
        const auto r_lp = ygo_ai::EvaluateShadowLookahead(bad_lp, &stub_eval, &ir_db);
        Expect(!r_lp.shadow_used && r_lp.fallback_reason == "invalid_lp", "M15 invalid LP degrades cleanly");

        ygo_ai::ShadowSnapshotSpec bad_fow = bad_lp;
        bad_fow.state.lp[0] = 8000;
        ygo_ai::CardInstanceState leaked;
        leaked.code = 14558127U;
        leaked.controller = 1;
        leaked.location = 0x02U; // LOCATION_HAND
        leaked.position = 0x08U; // POS_FACEDOWN_DEFENSE
        leaked.is_masked = true;
        bad_fow.state.field_cards.push_back(leaked);
        const auto r_fow = ygo_ai::EvaluateShadowLookahead(bad_fow, &stub_eval, &ir_db);
        std::cout << "[INFO] M15 bad_fow reason=" << r_fow.fallback_reason << "\n";
        Expect(!r_fow.shadow_used && r_fow.fallback_reason == "fow_violation", "M15 FoW violation degrades cleanly");

        ygo_ai::ShadowSnapshotSpec bad_slot = bad_lp;
        bad_slot.state.lp[0] = 8000;
        ygo_ai::CardInstanceState c1;
        c1.code = 89631139U;
        c1.controller = 0;
        c1.location = 0x04U;
        c1.sequence = 0;
        c1.position = 0x01U;
        bad_slot.state.field_cards.push_back(c1);
        bad_slot.state.field_cards.push_back(c1); // duplicate slot
        const auto r_slot = ygo_ai::EvaluateShadowLookahead(bad_slot, &stub_eval, &ir_db);
        Expect(!r_slot.shadow_used && r_slot.fallback_reason == "conflicting_field_slot", "M15 conflicting slot degrades cleanly");

        ygo_ai::ShadowSnapshotSpec bad_actions = bad_lp;
        bad_actions.state.lp[0] = 8000;
        bad_actions.state.turn_count = 1;
        bad_actions.state.phase = PHASE_MAIN1;
        bad_actions.legal_actions = {
            {0, "summon", 99999999U, 0, 0x02, 0, 0, {}, false},
            {1, "activate", 99999998U, 0, 0x02, 1, 5, {}, false},
        };
        const auto r_int = ygo_ai::EvaluateShadowLookahead(bad_actions, &stub_eval, &ir_db);
        std::cout << "[INFO] M15 bad_actions reason=" << r_int.fallback_reason << "\n";
        Expect(!r_int.shadow_used && r_int.fallback_reason == "insufficient_intersect", "M15 insufficient intersect degrades cleanly");
    }
}

void TestM18DiyOverlayInvariants(const ygo_ai::CardIRDatabase& base_ir_db) {
    std::cout << "[TEST] m18_diy_overlay_invariants\n";
    ygo_ai::CardIRDatabase ir_db;
    std::string err;
    Expect(ir_db.LoadFromFile("data/card_ir/cards_ir.json", &err), "M18 load base Card-IR");
    Expect(ir_db.OverlaySize() == 0, "M18 initial overlay size is 0");
    const auto* orig_ash = base_ir_db.Find(14558127U);
    Expect(orig_ash != nullptr, "M18 official card 14558127 present in base IR");
    const size_t base_count = ir_db.Size();

    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "ygo_m18_unit_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);

    // 1. Load overlay delta JSON for original DIY card 99000001
    const std::filesystem::path delta_path = tmp_dir / "ir_delta.json";
    {
        std::ofstream ofs(delta_path);
        ofs << R"({
            "99000001": {
                "code": 99000001,
                "name": "M18 Test Dragon",
                "type": 33,
                "atk": 2500,
                "def": 2000,
                "level": 7,
                "has_script": true,
                "categories": ["SPECIAL_SUMMON"],
                "parse_confidence": "v2"
            }
        })";
    }
    Expect(ir_db.LoadOverlayFile(delta_path.string(), &err), "M18 LoadOverlayFile succeeded");
    Expect(ir_db.Size() == base_count, "M18 base IR size unchanged after overlay load");
    Expect(ir_db.OverlaySize() == 1, "M18 overlay size == 1");
    const auto* diy_card = ir_db.Find(99000001U);
    Expect(diy_card != nullptr && diy_card->atk == 2500, "M18 Find(99000001) hits overlay");
    Expect(ir_db.FindBase(99000001U) == nullptr, "M18 FindBase(99000001) remains nullptr");

    // 2. Apply valid ir_override.json (merge + replace)
    const std::filesystem::path ovr_path = tmp_dir / "ir_override.json";
    {
        std::ofstream ofs(ovr_path);
        ofs << R"({
            "schema_version": 1,
            "pack": "m18_unit",
            "overrides": {
                "14558127": {
                    "mode": "merge",
                    "flags_add": ["can_negate", "has_hopt"],
                    "flags_remove": [],
                    "effect_hints": [
                        {
                            "trigger_zone": "HAND",
                            "timing": "QUICK",
                            "cost": "DISCARD_SELF",
                            "impact": ["NEGATE_EFFECT"],
                            "disruption_tier": 3
                        }
                    ]
                },
                "99000001": {
                    "mode": "replace",
                    "flags_add": ["is_handtrap", "can_destroy"]
                }
            }
        })";
    }
    Expect(ir_db.ApplyOverrideJson(ovr_path.string(), &err), "M18 ApplyOverrideJson succeeded");
    const auto* ov_ash = ir_db.Find(14558127U);
    const auto* base_ash_after = ir_db.FindBase(14558127U);
    Expect(ov_ash != nullptr && ov_ash->HasCategory("NEGATE") && ov_ash->parse_confidence == "override_v1",
           "M18 Find(14558127) returns merged override");
    Expect(base_ash_after != nullptr && base_ash_after->parse_confidence != "override_v1",
           "M18 base 14558127 untouched");
    const auto* rep_diy = ir_db.Find(99000001U);
    Expect(rep_diy != nullptr && rep_diy->is_handtrap && rep_diy->HasCategory("DESTROY") &&
               !rep_diy->HasCategory("SPECIAL_SUMMON"),
           "M18 replace mode overwrites categories while preserving identity");

    // 3. Reject invalid override key without mutating overlay
    const std::filesystem::path bad_ovr = tmp_dir / "bad_override.json";
    {
        std::ofstream ofs(bad_ovr);
        ofs << R"({"schema_version": 1, "overrides": {"99000001": {"bad_key": 123}}})";
    }
    err.clear();
    Expect(!ir_db.ApplyOverrideJson(bad_ovr.string(), &err) && !err.empty(),
           "M18 invalid override key rejected");
    Expect(ir_db.OverlaySize() == 2, "M18 overlay unchanged after rejected override");

    // 4. ClearOverlay restores base cleanly
    ir_db.ClearOverlay();
    Expect(ir_db.OverlaySize() == 0, "M18 ClearOverlay empties overlay");
    Expect(ir_db.Find(99000001U) == nullptr, "M18 DIY card absent after ClearOverlay");
    const auto* restored_ash = ir_db.Find(14558127U);
    Expect(restored_ash != nullptr && orig_ash != nullptr &&
               restored_ash->parse_confidence == orig_ash->parse_confidence,
           "M18 official card restored after ClearOverlay");

    // 5. Multi-readonly CDB overlay (later overrides earlier) & clean restore
    const std::filesystem::path cdb1 = tmp_dir / "ov1.cdb";
    const std::filesystem::path cdb2 = tmp_dir / "ov2.cdb";
    auto write_test_cdb = [](const std::filesystem::path& p, uint32_t id, int atk, int def) {
        sqlite3* db = nullptr;
        if (sqlite3_open(p.string().c_str(), &db) != SQLITE_OK) return false;
        const char* ddl =
            "CREATE TABLE datas(id INTEGER PRIMARY KEY,ot INT,alias INT,setcode INT,type INT,atk INT,def INT,level INT,race INT,attribute INT,category INT);"
            "CREATE TABLE texts(id INTEGER PRIMARY KEY,name TEXT,desc TEXT,str1 TEXT,str2 TEXT,str3 TEXT,str4 TEXT,str5 TEXT,str6 TEXT,str7 TEXT,str8 TEXT,str9 TEXT,str10 TEXT,str11 TEXT,str12 TEXT,str13 TEXT,str14 TEXT,str15 TEXT,str16 TEXT);";
        char* errmsg = nullptr;
        bool ok = (sqlite3_exec(db, ddl, nullptr, nullptr, &errmsg) == SQLITE_OK);
        if (errmsg) sqlite3_free(errmsg);
        if (ok) {
            std::string ins = "INSERT INTO datas VALUES(" + std::to_string(id) + ",3,0,0,17," +
                              std::to_string(atk) + "," + std::to_string(def) + ",4,1,1,0);";
            ok = (sqlite3_exec(db, ins.c_str(), nullptr, nullptr, &errmsg) == SQLITE_OK);
            if (errmsg) sqlite3_free(errmsg);
        }
        sqlite3_close(db);
        return ok;
    };
    Expect(write_test_cdb(cdb1, 99000001U, 1900, 1000), "M18 create ov1.cdb");
    Expect(write_test_cdb(cdb2, 99000001U, 2500, 2000), "M18 create ov2.cdb");

    Expect(ygo_ai::ReloadCoreEnvironment(
               "assets/cards.cdb",
               {cdb1.string(), cdb2.string()},
               "third_party/ygopro-scripts",
               {}),
           "M18 ReloadCoreEnvironment with 2 overlays");
    uint32_t out_type = 0;
    int32_t out_atk = -1;
    int32_t out_def = -1;
    Expect(ygo_ai::LookupLoadedCardStats(99000001U, &out_type, &out_atk, &out_def) && out_atk == 2500 && out_def == 2000,
           "M18 later overlay CDB overrides earlier in memory");
    Expect(ygo_ai::LookupLoadedCardStats(14558127U, &out_type, &out_atk, &out_def),
           "M18 official card remains accessible during overlay");
    ygo_ai::ClearScriptCache();
    Expect(ygo_ai::ReloadCoreEnvironment("assets/cards.cdb", {}, "third_party/ygopro-scripts", {}),
           "M18 reload base CDB without overlays");
    Expect(!ygo_ai::LookupLoadedCardStats(99000001U, &out_type, &out_atk, &out_def),
           "M18 DIY card gone after unloading overlay CDBs");

    std::filesystem::remove_all(tmp_dir, ec);
}

void TestM18_5GameplayFixesInvariants(const ygo_ai::CardIRDatabase& ir_db) {
    std::cout << "[TEST] test_m18_5_gameplay_fixes_invariants\n";
    ygo_ai::TensorEncoder enc(&ir_db);

    // 1. Direct TensorEncoder verification for MSG_SELECT_EFFECTYN unpacked info_loc
    {
        ygo_ai::DecisionContext ctx;
        ctx.type = ygo_ai::DecisionType::SelectEffectYN;
        ctx.player = 0;
        ctx.state.perspective_player = 0;
        ctx.state.turn_count = 1;
        ctx.state.phase = PHASE_MAIN1;
        ctx.cand_self_count = 1;
        ctx.cand_opp_count = 0;
        ctx.cand_deck_gy_count = 1;
        ctx.legal_actions = {
            {0, "yes", 2526224, 1000, LOCATION_GRAVE, 2, 1, {}, false, 0},
            {1, "no", 2526224, 1000, 0, 0, 0, {}, false, 0xFF}
        };
        const auto obs = enc.Encode(ctx, nullptr);
        Expect(std::abs(obs.action_feats[0][30] - 0.8f) < 1e-5f, "M18.5 EFFECTYN yes GY a[30]==0.8");
        Expect(obs.action_feats[0][33] == 1.0f && obs.action_feats[0][34] == 0.0f && obs.action_feats[0][35] == 1.0f,
               "M18.5 EFFECTYN yes self GY a[33..35]");
        Expect(obs.action_feats[1][30] == 0.0f && obs.action_feats[1][33] == 0.0f &&
               obs.action_feats[1][34] == 0.0f && obs.action_feats[1][35] == 0.0f,
               "M18.5 EFFECTYN no keeps zero location/ownership");
        Expect(obs.global_feats[76] == 1.0f && obs.global_feats[77] == 0.0f &&
               obs.global_feats[78] == 0.0f && obs.global_feats[79] == 1.0f,
               "M18.5 EFFECTYN self GY g[76..79]");
    }
    {
        ygo_ai::DecisionContext ctx;
        ctx.type = ygo_ai::DecisionType::SelectEffectYN;
        ctx.player = 0;
        ctx.state.perspective_player = 0;
        ctx.state.turn_count = 1;
        ctx.state.phase = PHASE_MAIN1;
        ctx.cand_self_count = 0;
        ctx.cand_opp_count = 1;
        ctx.cand_deck_gy_count = 0;
        ctx.legal_actions = {
            {0, "yes", 14558127, 1001, LOCATION_MZONE, 1, 1, {}, false, 1},
            {1, "no", 14558127, 1001, 0, 0, 0, {}, false, 0xFF}
        };
        const auto obs = enc.Encode(ctx, nullptr);
        Expect(std::abs(obs.action_feats[0][30] - 0.4f) < 1e-5f, "M18.5 EFFECTYN opp MZONE a[30]==0.4");
        Expect(obs.action_feats[0][33] == 0.0f && obs.action_feats[0][34] == 1.0f && obs.action_feats[0][35] == 0.0f,
               "M18.5 EFFECTYN opp MZONE a[33..35]");
        Expect(obs.global_feats[76] == 0.0f && obs.global_feats[77] == 1.0f &&
               obs.global_feats[78] == 0.0f && obs.global_feats[79] == 0.0f,
               "M18.5 EFFECTYN opp MZONE g[76..79]");
    }

    // 2. Real DuelRunner check: MSG_SELECT_EFFECTYN info_loc + MSG_SELECT_CARD multi-pick combos
    struct M18_5InspectorAgent : public ygo_ai::IDecisionAgent {
        const ygo_ai::TensorEncoder* encoder = nullptr;
        uint32_t effectyn_seen = 0;
        bool effectyn_ok = true;
        uint32_t multicard_seen = 0;
        bool multicard_ok = true;
        uint32_t multicard_max_combos = 0;
        std::mt19937 rng{2026185};

        uint32_t ChooseActionIndex(const ygo_ai::DecisionContext& ctx) override {
            if (ctx.legal_actions.empty()) return 0;
            if (ctx.type == ygo_ai::DecisionType::SelectEffectYN && ctx.legal_actions.size() >= 2) {
                ++effectyn_seen;
                const auto& yes = ctx.legal_actions[0];
                const auto& no = ctx.legal_actions[1];
                const auto obs = encoder->Encode(ctx, nullptr);
                if (yes.location == 0 || yes.target_controller > 1 || no.target_controller != 0xFF ||
                    (ctx.cand_self_count + ctx.cand_opp_count) != 1 ||
                    obs.action_feats[0][30] <= 0.0f ||
                    (obs.action_feats[0][33] + obs.action_feats[0][34]) != 1.0f ||
                    (obs.global_feats[76] + obs.global_feats[77]) != 1.0f) {
                    effectyn_ok = false;
                }
                return 0; // activate to keep game active
            }
            if (ctx.type == ygo_ai::DecisionType::SelectCard && ctx.min_select >= 2) {
                uint32_t sc_cnt = 0;
                std::vector<std::vector<uint8_t>> seen_resps;
                for (const auto& act : ctx.legal_actions) {
                    if (act.category == "select_cards") {
                        ++sc_cnt;
                        if (!act.is_bytes_response || act.raw_responseb.size() != 1 + ctx.min_select ||
                            act.raw_responseb[0] != ctx.min_select) {
                            multicard_ok = false;
                        } else {
                            for (size_t k = 2; k < act.raw_responseb.size(); ++k) {
                                if (act.raw_responseb[k] <= act.raw_responseb[k - 1]) {
                                    multicard_ok = false;
                                }
                            }
                        }
                        if (std::find(seen_resps.begin(), seen_resps.end(), act.raw_responseb) != seen_resps.end()) {
                            multicard_ok = false;
                        }
                        seen_resps.push_back(act.raw_responseb);
                    }
                }
                ++multicard_seen;
                multicard_max_combos = std::max(multicard_max_combos, sc_cnt);
                if (sc_cnt < 1 || sc_cnt > 8) {
                    multicard_ok = false;
                }
                // Intentionally submit non-zero combination (index 1) when >= 2 combos exist
                return (sc_cnt >= 2) ? 1U : 0U;
            }
            // Prefer activating Graceful Charity (79571449) when available in IdleCmd
            for (uint32_t i = 0; i < ctx.legal_actions.size(); ++i) {
                if (ctx.legal_actions[i].card_code == 79571449U && ctx.legal_actions[i].category == "activate") {
                    return i;
                }
            }
            std::uniform_int_distribution<uint32_t> dist(0, static_cast<uint32_t>(ctx.legal_actions.size() - 1));
            return dist(rng);
        }
    };

    // 2a. Multi-card select test using Graceful Charity (79571449): draw 3, discard 2 from hand (min=2, count>=6 -> 8 combos)
    {
        M18_5InspectorAgent agent;
        agent.encoder = &enc;
        ygo_ai::DeckData gc_deck;
        for (int i = 0; i < 20; ++i) gc_deck.main.push_back(79571449U); // Graceful Charity
        for (int i = 0; i < 20; ++i) gc_deck.main.push_back(89631139U); // Blue-Eyes White Dragon
        ygo_ai::DuelConfig cfg;
        cfg.cdb_path = "assets/cards.cdb";
        cfg.script_dir = "third_party/ygopro-scripts";
        cfg.use_deck0_override = true;
        cfg.use_deck1_override = true;
        cfg.deck0_override = gc_deck;
        cfg.deck1_override = gc_deck;
        cfg.max_turns = 6;
        cfg.seed = 20261851;
        const auto res = ygo_ai::DuelRunner(cfg).RunMatch(agent, agent, &ir_db);
        Expect(res.script_errors == 0 && res.retry_count == 0,
               "M18.5 multi-card select duel has 0 script_errors and 0 retries");
        Expect(agent.multicard_seen > 0 && agent.multicard_ok && agent.multicard_max_combos >= 2 && agent.multicard_max_combos <= 8,
               "M18.5 MSG_SELECT_CARD(min>=2) generates 2..8 valid unique combos");
    }

    // 2b. Live MSG_SELECT_EFFECTYN test on modern Fire King deck
    {
        M18_5InspectorAgent agent;
        agent.encoder = &enc;
        for (uint64_t s = 0; s < 4 && agent.effectyn_seen == 0; ++s) {
            ygo_ai::DuelConfig cfg;
            cfg.cdb_path = "assets/cards.cdb";
            cfg.script_dir = "third_party/ygopro-scripts";
            cfg.deck0_path = "assets/decks/fire_king_modern_ht.ydk";
            cfg.deck1_path = "assets/decks/fire_king_modern_ht.ydk";
            cfg.max_turns = 12;
            cfg.seed = 20261852 + s;
            const auto res = ygo_ai::DuelRunner(cfg).RunMatch(agent, agent, &ir_db);
            Expect(res.script_errors == 0 && res.retry_count == 0,
                   "M18.5 Fire King duel has 0 script_errors and 0 retries");
        }
        Expect(agent.effectyn_seen > 0 && agent.effectyn_ok,
               "M18.5 live MSG_SELECT_EFFECTYN unpacks info_loc with non-zero features");
    }
}

} // namespace

int main() {
    ygo_ai::CardIRDatabase ir_db;
    std::string err;
    if (!ir_db.LoadFromFile("data/card_ir/cards_ir.json", &err)) {
        std::cerr << "[FATAL] " << err << "\n";
        return 1;
    }

    TestPhase0DeckShuffleDiversity(ir_db);
    TestCardIRLoadAndV2(ir_db);
    TestFogOfWarMasking(ir_db);
    TestBeliefEngineInvariants(ir_db);
    TestDeterministicReplay(ir_db);
    TestTensorEncoderInvariants(ir_db);
    TestOnnxAgentAndLoopBreak(ir_db);
    TestNeuralSearchFairView(ir_db);
    TestSideDeckAndBo3Invariants(ir_db);
    TestHistoryAndArchetypeFoW(ir_db);
    TestOnnxDualVersionCompat(ir_db);
    TestNeuralSearchQuiescentPuct(ir_db);
    TestSelectPlaceSpatialGuard(ir_db);
    TestNeuralSearchFoldingAndTT(ir_db);
    TestMoveAdviceInvariants(ir_db);
    TestM16PcrAndGumbelInvariants(ir_db);
    TestM15ShadowLookaheadInvariants(ir_db);
    TestM18DiyOverlayInvariants(ir_db);
    TestM18_5GameplayFixesInvariants(ir_db);

    if (g_failures > 0) {
        std::cerr << "[RESULT] FAILED with " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "[RESULT] ALL CORE INVARIANTS PASSED.\n";
    return 0;
}
