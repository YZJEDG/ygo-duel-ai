#include "belief/belief_engine.h"
#include "bridge/duel_runner.h"
#include "bridge/random_agent.h"
#include "common.h"
#include "decision/ir_heuristic_agent.h"
#include "decision/neural_search_agent.h"
#include "decision/onnx_pv_agent.h"
#include "encoder/tensor_encoder.h"
#include "ir/card_ir.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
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

    Expect(obs_ash.global_feats.size() == ygo_ai::kGlobalFeatDim, "global_feats dim == 48");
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

    Expect(ygo_ai::kGlobalFeatDim == 48, "kGlobalFeatDim == 48");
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
    Expect(j.contains("history") && j["global"].size() == 48, "TensorObservation::ToJson has history & 48-dim global");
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
    TestTensorEncoderInvariants(ir_db);
    TestOnnxAgentAndLoopBreak(ir_db);
    TestNeuralSearchFairView(ir_db);
    TestSideDeckAndBo3Invariants(ir_db);
    TestHistoryAndArchetypeFoW(ir_db);
    TestOnnxDualVersionCompat(ir_db);
    TestNeuralSearchQuiescentPuct(ir_db);

    if (g_failures > 0) {
        std::cerr << "[RESULT] FAILED with " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "[RESULT] ALL CORE INVARIANTS PASSED.\n";
    return 0;
}
