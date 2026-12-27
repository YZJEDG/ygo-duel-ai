#include "belief/belief_engine.h"
#include "bridge/duel_runner.h"
#include "bridge/random_agent.h"
#include "bridge/state_exporter.h"
#include "bridge/tcp_host.h"
#include "decision/external_stdio_agent.h"
#include "decision/ir_heuristic_agent.h"
#include "decision/neural_search_agent.h"
#include "decision/onnx_pv_agent.h"
#include "decision/rollout_search_agent.h"
#include "decision/shm_pv_agent.h"
#include "encoder/semantic_encoder.h"
#include "encoder/tensor_encoder.h"
#include "ir/card_ir.h"
#include "common.h"

#include <nlohmann/json.hpp>
#include <sqlite3.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr const char* kDefaultAdviseModelPath = "data/selfplay/m95_teacher_4m/models/champion.onnx";

uint8_t HexNibble(char c) {
    if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(10 + (c - 'a'));
    if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(10 + (c - 'A'));
    return 0;
}

std::vector<uint8_t> ParseHexBytes(const std::string& hex) {
    std::vector<uint8_t> out;
    out.reserve(hex.size() / 2);
    for (size_t i = 0; i + 1 < hex.size(); i += 2) {
        out.push_back(static_cast<uint8_t>((HexNibble(hex[i]) << 4) | HexNibble(hex[i + 1])));
    }
    return out;
}

std::string FormatActionLabel(const ygo_ai::LegalAction& act) {
    if (act.card_code != 0) {
        return act.category + ":" + std::to_string(act.card_code);
    }
    return act.category.empty() ? ("action_" + std::to_string(act.action_id)) : act.category;
}

bool ResponseMatchesAction(const ygo_ai::RecordedAction& rec, const ygo_ai::LegalAction& act) {
    if (act.is_bytes_response) {
        if (rec.responseb.size() < act.raw_responseb.size()) {
            return false;
        }
        return std::memcmp(rec.responseb.data(), act.raw_responseb.data(), act.raw_responseb.size()) == 0;
    }
    return rec.responsei == act.raw_responsei;
}

ygo_ai::DecisionType DecisionTypeFromString(const std::string& s) {
    if (s == "IdleCmd" || s == "idle") return ygo_ai::DecisionType::IdleCmd;
    if (s == "BattleCmd" || s == "battle") return ygo_ai::DecisionType::BattleCmd;
    if (s == "SelectChain" || s == "chain") return ygo_ai::DecisionType::SelectChain;
    if (s == "SelectEffectYN" || s == "effect_yn") return ygo_ai::DecisionType::SelectEffectYN;
    if (s == "SelectYesNo" || s == "yes_no") return ygo_ai::DecisionType::SelectYesNo;
    if (s == "SelectOption" || s == "option") return ygo_ai::DecisionType::SelectOption;
    if (s == "SelectCard" || s == "card") return ygo_ai::DecisionType::SelectCard;
    if (s == "SelectTribute" || s == "tribute") return ygo_ai::DecisionType::SelectTribute;
    if (s == "SelectPosition" || s == "position") return ygo_ai::DecisionType::SelectPosition;
    if (s == "SelectPlace" || s == "place") return ygo_ai::DecisionType::SelectPlace;
    if (s == "SelectDisfield" || s == "disfield") return ygo_ai::DecisionType::SelectDisfield;
    if (s == "SelectUnselectCard" || s == "unselect_card") return ygo_ai::DecisionType::SelectUnselectCard;
    if (s == "SortCard" || s == "sort_card") return ygo_ai::DecisionType::SortCard;
    if (s == "SelectSum" || s == "sum") return ygo_ai::DecisionType::SelectSum;
    if (s == "SelectCounter" || s == "counter") return ygo_ai::DecisionType::SelectCounter;
    if (s == "AnnounceRace" || s == "announce_race") return ygo_ai::DecisionType::AnnounceRace;
    if (s == "AnnounceAttrib" || s == "announce_attrib") return ygo_ai::DecisionType::AnnounceAttrib;
    if (s == "AnnounceCard" || s == "announce_card") return ygo_ai::DecisionType::AnnounceCard;
    if (s == "AnnounceNumber" || s == "announce_number") return ygo_ai::DecisionType::AnnounceNumber;
    return ygo_ai::DecisionType::IdleCmd;
}

const char* DecisionTypeToString(ygo_ai::DecisionType t) {
    switch (t) {
    case ygo_ai::DecisionType::IdleCmd: return "IdleCmd";
    case ygo_ai::DecisionType::BattleCmd: return "BattleCmd";
    case ygo_ai::DecisionType::SelectChain: return "SelectChain";
    case ygo_ai::DecisionType::SelectEffectYN: return "SelectEffectYN";
    case ygo_ai::DecisionType::SelectYesNo: return "SelectYesNo";
    case ygo_ai::DecisionType::SelectOption: return "SelectOption";
    case ygo_ai::DecisionType::SelectCard: return "SelectCard";
    case ygo_ai::DecisionType::SelectTribute: return "SelectTribute";
    case ygo_ai::DecisionType::SelectPosition: return "SelectPosition";
    case ygo_ai::DecisionType::SelectPlace: return "SelectPlace";
    case ygo_ai::DecisionType::SelectDisfield: return "SelectDisfield";
    case ygo_ai::DecisionType::SelectUnselectCard: return "SelectUnselectCard";
    case ygo_ai::DecisionType::SortCard: return "SortCard";
    case ygo_ai::DecisionType::SelectSum: return "SelectSum";
    case ygo_ai::DecisionType::SelectCounter: return "SelectCounter";
    case ygo_ai::DecisionType::AnnounceRace: return "AnnounceRace";
    case ygo_ai::DecisionType::AnnounceAttrib: return "AnnounceAttrib";
    case ygo_ai::DecisionType::AnnounceCard: return "AnnounceCard";
    case ygo_ai::DecisionType::AnnounceNumber: return "AnnounceNumber";
    default: return "IdleCmd";
    }
}

bool CheckJsonStateFoW(const ygo_ai::FullDuelState& st, std::string* err_out) {
    constexpr uint8_t kLocHand = 0x02U;
    constexpr uint8_t kLocMZone = 0x04U;
    constexpr uint8_t kLocSZone = 0x08U;
    constexpr uint8_t kLocRemoved = 0x20U;
    constexpr uint8_t kLocExtra = 0x40U;
    constexpr uint8_t kPosFaceUp = 0x01U | 0x04U; // POS_FACEUP_ATTACK | POS_FACEUP_DEFENSE
    constexpr uint8_t kPosFaceDown = 0x02U | 0x08U;

    for (const auto& c : st.field_cards) {
        if (c.controller == st.perspective_player) {
            continue;
        }
        const bool hidden_hand = (c.location == kLocHand) && ((c.position & kPosFaceUp) == 0);
        const bool hidden_zone =
            (c.location == kLocMZone || c.location == kLocSZone ||
             c.location == kLocRemoved || c.location == kLocExtra) &&
            ((c.position & kPosFaceDown) != 0);
        if ((hidden_hand || hidden_zone || c.is_masked) && c.code != 0) {
            if (err_out) {
                *err_out = "FoW violation: hidden opponent card leaked non-zero code " + std::to_string(c.code);
            }
            return false;
        }
    }
    return true;
}

ygo_ai::FullDuelState ParseFullStateJson(const nlohmann::json& j) {
    ygo_ai::FullDuelState st;
    st.perspective_player = static_cast<uint8_t>(j.value("perspective_player", 0));
    st.turn_player = static_cast<uint8_t>(j.value("turn_player", 0));
    st.turn_count = j.value("turn_count", 1U);
    st.phase = static_cast<uint16_t>(j.value("phase", 0x0004U));
    if (j.contains("lp") && j["lp"].is_array() && j["lp"].size() >= 2) {
        st.lp[0] = j["lp"][0].get<int32_t>();
        st.lp[1] = j["lp"][1].get<int32_t>();
    }
    st.opp_deck_count = j.value("opp_deck_count", 35U);
    if (j.contains("my_deck_multiset") && j["my_deck_multiset"].is_array()) {
        for (const auto& v : j["my_deck_multiset"]) {
            st.my_deck_multiset.push_back(v.get<uint32_t>());
        }
    }
    if (j.contains("field_cards") && j["field_cards"].is_array()) {
        for (const auto& cj : j["field_cards"]) {
            ygo_ai::CardInstanceState c;
            c.code = cj.value("code", 0U);
            c.controller = static_cast<uint8_t>(cj.value("controller", 0));
            c.location = static_cast<uint8_t>(cj.value("location", 0));
            c.sequence = static_cast<uint8_t>(cj.value("sequence", 0));
            c.position = static_cast<uint8_t>(cj.value("position", 0));
            c.attack = cj.value("attack", 0);
            c.defense = cj.value("defense", 0);
            c.is_masked = cj.value("is_masked", false);
            c.is_negated = cj.value("is_negated", false);
            if (cj.contains("active_flags") && cj["active_flags"].is_array()) {
                for (const auto& fv : cj["active_flags"]) {
                    c.active_flags.push_back(fv.get<uint32_t>());
                }
            }
            st.field_cards.push_back(std::move(c));
        }
    }
    if (j.contains("current_chain") && j["current_chain"].is_array()) {
        for (const auto& chj : j["current_chain"]) {
            ygo_ai::ChainLinkState ch;
            ch.chain_index = static_cast<uint8_t>(chj.value("chain_index", 1));
            ch.triggering_player = static_cast<uint8_t>(chj.value("triggering_player", 0));
            ch.code = chj.value("code", 0U);
            ch.triggering_location = static_cast<uint16_t>(chj.value("triggering_location", 0));
            st.current_chain.push_back(ch);
        }
    }
    if (j.contains("active_locks") && j["active_locks"].is_array()) {
        for (const auto& lk : j["active_locks"]) {
            st.active_locks.push_back(lk.get<std::string>());
        }
    }
    if (j.contains("used_hopt_codes") && j["used_hopt_codes"].is_array() && j["used_hopt_codes"].size() >= 2) {
        for (size_t p = 0; p < 2; ++p) {
            if (j["used_hopt_codes"][p].is_array()) {
                for (const auto& cv : j["used_hopt_codes"][p]) {
                    const uint32_t code = cv.get<uint32_t>() & 0x7FFFFFFFU;
                    if (code != 0) {
                        st.used_hopt_codes[p].push_back(code);
                    }
                }
            }
        }
    }
    return st;
}

std::vector<ygo_ai::LegalAction> ParseLegalActionsJson(const nlohmann::json& arr) {
    std::vector<ygo_ai::LegalAction> out;
    if (!arr.is_array()) {
        return out;
    }
    out.reserve(arr.size());
    for (size_t i = 0; i < arr.size(); ++i) {
        const auto& aj = arr[i];
        ygo_ai::LegalAction act;
        act.action_id = aj.value("action_id", static_cast<uint32_t>(i));
        act.category = aj.value("category", std::string("activate"));
        act.card_code = aj.value("card_code", 0U);
        act.desc_id = aj.value("desc_id", 0U);
        act.location = static_cast<uint8_t>(aj.value("location", 0));
        act.sequence = static_cast<uint8_t>(aj.value("sequence", 0));
        act.raw_responsei = aj.value("raw_responsei", 0);
        act.target_controller = static_cast<uint8_t>(aj.value("target_controller", 255));
        out.push_back(std::move(act));
    }
    return out;
}

std::vector<ygo_ai::PublicHistoryEvent> ParsePublicHistoryJson(const nlohmann::json& arr) {
    std::vector<ygo_ai::PublicHistoryEvent> out;
    if (!arr.is_array()) {
        return out;
    }
    for (const auto& hj : arr) {
        ygo_ai::PublicHistoryEvent ev;
        ev.actor = static_cast<uint8_t>(hj.value("actor", 0));
        ev.turn = hj.value("turn", 0U);
        ev.phase = static_cast<uint16_t>(hj.value("phase", 0));
        ev.event_kind = static_cast<uint8_t>(hj.value("event_kind", 6));
        ev.card_code = (ev.event_kind == 4) ? 0U : hj.value("card_code", 0U);
        ev.chain_depth = static_cast<uint8_t>(hj.value("chain_depth", 0));
        out.push_back(ev);
    }
    return out;
}

ygo_ai::BeliefSnapshot ParseBeliefJson(const nlohmann::json& j, uint8_t default_p) {
    ygo_ai::BeliefSnapshot snap;
    snap.perspective_player = static_cast<uint8_t>(j.value("perspective_player", default_p));
    snap.opp_unknown_hand_count = j.value("opp_unknown_hand_count", 0U);
    snap.opp_facedown_field_count = j.value("opp_facedown_field_count", 0U);
    snap.opp_deck_count = j.value("opp_deck_count", 0U);
    snap.opp_revealed_unique_cards = j.value("opp_revealed_unique_cards", 0U);
    if (j.contains("archetype_profile") && j["archetype_profile"].is_object()) {
        const auto& ap = j["archetype_profile"];
        snap.archetype_profile.reflect_threat = ap.value("reflect_threat", 0.0f);
        snap.archetype_profile.otk_threat = ap.value("otk_threat", 0.0f);
        snap.archetype_profile.burn_ftk_threat = ap.value("burn_ftk_threat", 0.0f);
        snap.archetype_profile.heavy_trap_threat = ap.value("heavy_trap_threat", 0.0f);
        snap.archetype_profile.combo_meta_threat = ap.value("combo_meta_threat", 0.0f);
        snap.archetype_profile.handtrap_density = ap.value("handtrap_density", 0.0f);
    }
    if (j.contains("handtrap_beliefs") && j["handtrap_beliefs"].is_array()) {
        for (const auto& hb : j["handtrap_beliefs"]) {
            ygo_ai::HandtrapBelief item;
            item.archetype_tag = hb.value("archetype_tag", std::string());
            item.probability = hb.value("probability", 0.0);
            item.pass_observations = hb.value("pass_observations", 0U);
            item.no_window_observations = hb.value("no_window_observations", 0U);
            snap.handtrap_beliefs.push_back(std::move(item));
        }
    }
    return snap;
}

nlohmann::json BuildBeliefSummaryJson(const ygo_ai::BeliefSnapshot& snap) {
    std::vector<ygo_ai::HandtrapBelief> sorted_ht = snap.handtrap_beliefs;
    std::sort(sorted_ht.begin(), sorted_ht.end(), [](const auto& a, const auto& b) {
        return a.probability > b.probability;
    });
    nlohmann::json top_ht = nlohmann::json::array();
    for (size_t i = 0; i < sorted_ht.size() && i < 5; ++i) {
        top_ht.push_back({
            {"archetype_tag", sorted_ht[i].archetype_tag},
            {"probability", std::round(sorted_ht[i].probability * 10000.0) / 10000.0}
        });
    }
    return {
        {"archetype_profile", {
            {"reflect_threat", snap.archetype_profile.reflect_threat},
            {"otk_threat", snap.archetype_profile.otk_threat},
            {"burn_ftk_threat", snap.archetype_profile.burn_ftk_threat},
            {"heavy_trap_threat", snap.archetype_profile.heavy_trap_threat},
            {"combo_meta_threat", snap.archetype_profile.combo_meta_threat},
            {"handtrap_density", snap.archetype_profile.handtrap_density}
        }},
        {"top_handtraps", std::move(top_ht)}
    };
}

nlohmann::json EvaluateSingleAdviceJson(
    const nlohmann::json& req,
    const ygo_ai::OnnxPolicyValueAgent* pv_agent,
    const ygo_ai::NeuralSearchAgent* ns_agent,
    const std::string& model_path,
    const std::string& agent_mode,
    const ygo_ai::CardIRDatabase* ir_db,
    uint32_t default_top_k,
    const std::string& cdb_path = "assets/cards.cdb",
    const std::string& extra_script_dir = "",
    const ygo_ai::IPolicyValueEvaluator* shadow_evaluator = nullptr,
    bool shadow_lookahead_enabled = false,
    uint32_t shadow_k = 3,
    double shadow_max_ms = 200.0,
    const std::string& root_search_mode = "puct") {
    const uint32_t eff_top_k = std::max<uint32_t>(1U, req.value("top_k", default_top_k));
    ygo_ai::DecisionContext ctx;
    std::vector<ygo_ai::PublicHistoryEvent> pub_hist;
    std::vector<uint32_t> opp_revealed_codes;
    ygo_ai::BeliefSnapshot belief_snap;
    bool has_belief = false;

    auto collect_revealed_codes = [&](const nlohmann::json& jarr) {
        if (!jarr.is_array()) return;
        for (const auto& v : jarr) {
            if (v.is_number_unsigned() || v.is_number_integer()) {
                const uint32_t code = v.get<uint32_t>() & 0x7FFFFFFFU;
                if (code != 0) opp_revealed_codes.push_back(code);
            }
        }
    };

    if (req.value("mode", "") == "sample_duel") {
        ygo_ai::DuelConfig cfg;
        cfg.cdb_path = cdb_path;
        cfg.script_dir = "third_party/ygopro-scripts";
        cfg.extra_script_dir = extra_script_dir;
        cfg.deck0_path = req.value("deck0", std::string("assets/decks/fire_king_modern_ht.ydk"));
        cfg.deck1_path = req.value("deck1", std::string("assets/decks/fire_king_modern_ht.ydk"));
        cfg.seed = req.value("seed", 42U);
        cfg.max_decisions = req.value("target_decision", 5U) + 32U;
        cfg.max_turns = 20;
        const uint32_t target_dec = req.value("target_decision", 5U);
        uint32_t seen = 0;
        bool captured = false;

        cfg.on_decision = [&](const ygo_ai::DecisionContext& dctx, uint32_t) {
            if (captured) return;
            if (seen == target_dec || (dctx.legal_actions.size() > 1 && seen >= target_dec)) {
                ctx = dctx;
                if (dctx.public_history) pub_hist = *dctx.public_history;
                if (dctx.belief) {
                    belief_snap = *dctx.belief;
                    has_belief = true;
                }
                captured = true;
            }
            ++seen;
        };

        ygo_ai::IRHeuristicAgent a0(ir_db, cfg.seed ^ 0xA5A5A5A5U);
        ygo_ai::IRHeuristicAgent a1(ir_db, cfg.seed ^ 0x5A5A5A5AU);
        const ygo_ai::DuelResult r = ygo_ai::DuelRunner(cfg).RunMatch(a0, a1, ir_db);
        if (!captured) {
            if (!r.has_sample_context) {
                return {{"ok", false}, {"error", "Could not capture target decision in sample_duel"}};
            }
            ctx = r.sample_context;
            pub_hist = r.sample_history;
        }
        ctx.public_history = &pub_hist;
        if (!has_belief) {
            ygo_ai::BeliefEngine be(ctx.player, ir_db);
            be.ObserveState(ctx.state);
            belief_snap = be.GetSnapshot();
            has_belief = true;
        }
        ctx.belief = &belief_snap;
    } else {
        if (!req.contains("state") || !req.contains("legal_actions")) {
            return {{"ok", false}, {"error", "Missing required 'state' or 'legal_actions' fields"}};
        }
        ctx.type = DecisionTypeFromString(req.value("decision_type", std::string("IdleCmd")));
        ctx.state = ParseFullStateJson(req["state"]);
        ctx.player = static_cast<uint8_t>(req.value("player", static_cast<int>(ctx.state.perspective_player)));
        ctx.cancelable = req.value("cancelable", false);
        ctx.min_select = req.value("min_select", 0U);
        ctx.max_select = req.value("max_select", 0U);
        ctx.hint_msg = req.value("hint_msg", 0U);
        ctx.select_desc = req.value("select_desc", 0U);
        ctx.cand_self_count = static_cast<uint8_t>(std::min<uint32_t>(255U, req.value("cand_self_count", 0U)));
        ctx.cand_opp_count = static_cast<uint8_t>(std::min<uint32_t>(255U, req.value("cand_opp_count", 0U)));
        ctx.cand_deck_gy_count = static_cast<uint8_t>(std::min<uint32_t>(255U, req.value("cand_deck_gy_count", 0U)));
        ctx.turn_summon_count = req.value("turn_summon_count", 0U);
        ctx.legal_actions = ParseLegalActionsJson(req["legal_actions"]);

        std::string fow_err;
        if (!CheckJsonStateFoW(ctx.state, &fow_err)) {
            return {{"ok", false}, {"error", fow_err}};
        }
        if (req["state"].contains("opp_revealed_codes")) {
            collect_revealed_codes(req["state"]["opp_revealed_codes"]);
        }
        if (req.contains("opp_revealed_codes")) {
            collect_revealed_codes(req["opp_revealed_codes"]);
        }
        if (req.contains("public_history")) {
            pub_hist = ParsePublicHistoryJson(req["public_history"]);
            ctx.public_history = &pub_hist;
        }
        if (req.contains("belief") && req["belief"].is_object()) {
            belief_snap = ParseBeliefJson(req["belief"], ctx.player);
            has_belief = true;
        } else {
            ygo_ai::BeliefEngine be(ctx.player, ir_db);
            be.ObserveState(ctx.state);
            belief_snap = be.GetSnapshot();
            has_belief = true;
        }
        ctx.belief = &belief_snap;
    }

    if (ctx.legal_actions.empty()) {
        return {{"ok", false}, {"error", "No legal_actions provided"}};
    }

    const bool use_search = (agent_mode == "neural_search" && ns_agent != nullptr);
    ygo_ai::MoveAdvice advice;
    if (use_search) {
        advice = ns_agent->EvaluateAdvice(ctx, eff_top_k);
    } else if (pv_agent != nullptr) {
        advice = pv_agent->EvaluateAdvice(ctx, eff_top_k);
    } else {
        return {{"ok", false}, {"error", "No advisor agent initialized"}};
    }

    // M15: Shadow ygopro-core lookahead (phase 1: macro IdleCmd/BattleCmd with >=2 legal actions only).
    const bool req_shadow = req.value("shadow_lookahead", false);
    const bool want_shadow = shadow_lookahead_enabled || req_shadow;
    const uint32_t eff_shadow_k = std::clamp<uint32_t>(req.value("shadow_k", shadow_k), 1U, 16U);
    const double eff_shadow_max_ms = std::clamp(req.value("shadow_max_ms", shadow_max_ms), 50.0, 2000.0);
    const std::string eff_root_mode = req.value("root_search_mode", root_search_mode);
    const bool is_macro_window =
        (ctx.type == ygo_ai::DecisionType::IdleCmd || ctx.type == ygo_ai::DecisionType::BattleCmd);

    bool shadow_used = false;
    uint32_t shadow_k_out = want_shadow ? eff_shadow_k : 0U;
    uint32_t shadow_intersect_count = 0U;
    double shadow_ms = 0.0;
    std::string shadow_fallback_reason;
    std::unordered_map<uint32_t, ygo_ai::ShadowOutcomeDiff> outcome_diffs_by_action_id;
    std::unordered_map<uint32_t, ygo_ai::ShadowComboRollout> combo_rollouts_by_action_id;

    if (want_shadow) {
        if (!is_macro_window) {
            shadow_fallback_reason = "skipped_micro_window";
        } else if (ctx.legal_actions.size() < 2) {
            shadow_fallback_reason = "insufficient_legal_actions";
        } else if (!shadow_evaluator || !shadow_evaluator->IsLoaded()) {
            shadow_fallback_reason = "no_evaluator";
        } else {
            try {
                // Compute full authoritative root logits for prior weighting across intersected candidates.
                std::vector<float> root_logits;
                float root_val = advice.root_value;
                bool has_root_eval = false;
                ygo_ai::TensorEncoder sh_enc(ir_db);
                const ygo_ai::TensorObservation root_obs = sh_enc.Encode(ctx, ctx.belief);
                const ygo_ai::OnnxEvalResult root_ev = shadow_evaluator->Evaluate(root_obs);
                if (root_ev.logits.size() == ctx.legal_actions.size()) {
                    root_logits = root_ev.logits;
                    root_val = std::isfinite(root_ev.value) ? std::clamp(root_ev.value, -1.0f, 1.0f) : advice.root_value;
                    has_root_eval = true;
                }

                ygo_ai::ShadowSnapshotSpec spec;
                spec.decision_type = ctx.type;
                spec.player = ctx.player;
                spec.turn_summon_count = ctx.turn_summon_count;
                spec.state = ctx.state;
                spec.public_history = pub_hist;
                spec.legal_actions = ctx.legal_actions;
                spec.opp_revealed_codes = opp_revealed_codes;
                spec.belief = belief_snap;
                spec.has_belief = has_belief;
                spec.cdb_path = cdb_path;
                spec.script_dir = "third_party/ygopro-scripts";
                spec.extra_script_dir = extra_script_dir;
                spec.shadow_k = eff_shadow_k;
                spec.shadow_max_ms = eff_shadow_max_ms;
                spec.root_search_mode = (eff_root_mode == "gumbel") ? "gumbel" : "puct";
                spec.seed = static_cast<uint32_t>(
                    (ctx.state.turn_count * 2654435761U) ^
                    (static_cast<uint32_t>(ctx.state.phase) * 40503U) ^
                    (static_cast<uint32_t>(ctx.legal_actions.size()) * 12289U) ^
                    42U);

                const ygo_ai::ShadowLookaheadResult sh_res = ygo_ai::EvaluateShadowLookahead(
                    spec,
                    shadow_evaluator,
                    ir_db,
                    has_root_eval ? &root_logits : nullptr,
                    root_val,
                    has_root_eval);

                shadow_k_out = sh_res.shadow_k;
                shadow_intersect_count = sh_res.shadow_intersect_count;
                shadow_ms = sh_res.shadow_ms;
                shadow_fallback_reason = sh_res.fallback_reason;

                if (sh_res.shadow_used && sh_res.recommended_auth_index < ctx.legal_actions.size()) {
                    shadow_used = true;
                    advice.recommended_index = sh_res.recommended_auth_index;
                    advice.root_value = sh_res.root_value;
                    advice.root_win_prob = sh_res.root_win_prob;

                    // Refresh top_candidates using shadow-evaluated Q values and visit counts.
                    std::vector<ygo_ai::ActionAdviceItem> merged;
                    merged.reserve(sh_res.candidates.size());
                    for (const auto& sc : sh_res.candidates) {
                        if (sc.auth_action_index >= ctx.legal_actions.size()) continue;
                        const auto& act = ctx.legal_actions[sc.auth_action_index];
                        ygo_ai::ActionAdviceItem item;
                        item.action_id = act.action_id;
                        item.category = act.category;
                        item.card_code = act.card_code;
                        item.desc_id = act.desc_id;
                        item.location = act.location;
                        item.sequence = act.sequence;
                        item.logit = (has_root_eval && sc.auth_action_index < root_logits.size() &&
                                      std::isfinite(root_logits[sc.auth_action_index]))
                                         ? root_logits[sc.auth_action_index]
                                         : 0.0f;
                        item.prior = sc.prior;
                        item.q_value = sc.q_value;
                        item.visits = sc.visits;
                        if (sc.outcome_diff.has_outcome_diff) {
                            outcome_diffs_by_action_id[act.action_id] = sc.outcome_diff;
                        }
                        if (sc.combo_rollout.has_combo_rollout) {
                            combo_rollouts_by_action_id[act.action_id] = sc.combo_rollout;
                        }
                        merged.push_back(std::move(item));
                    }
                    if (!merged.empty()) {
                        if (merged.size() > eff_top_k) {
                            merged.resize(eff_top_k);
                        }
                        advice.top_candidates = std::move(merged);
                    }
                }
            } catch (const std::exception& e) {
                shadow_used = false;
                shadow_fallback_reason = std::string("shadow_exception:") + e.what();
            } catch (...) {
                shadow_used = false;
                shadow_fallback_reason = "shadow_unknown_exception";
            }
        }
    }

    nlohmann::json cands = nlohmann::json::array();
    for (const auto& it : advice.top_candidates) {
        nlohmann::json entry = {
            {"action_id", it.action_id},
            {"category", it.category},
            {"card_code", it.card_code},
            {"desc_id", it.desc_id},
            {"location", it.location},
            {"sequence", it.sequence},
            {"logit", it.logit},
            {"prior", std::round(it.prior * 1000000.0) / 1000000.0},
            {"q_value", std::round(it.q_value * 1000000.0) / 1000000.0},
            {"visits", it.visits}
        };
        auto od_it = outcome_diffs_by_action_id.find(it.action_id);
        if (od_it != outcome_diffs_by_action_id.end() && od_it->second.has_outcome_diff) {
            const auto& od = od_it->second;
            entry["outcome_diff"] = {
                {"lp_delta_me", od.lp_delta_me},
                {"lp_delta_opp", od.lp_delta_opp},
                {"my_mzone_delta", od.my_mzone_delta},
                {"opp_mzone_delta", od.opp_mzone_delta},
                {"my_szone_delta", od.my_szone_delta},
                {"opp_szone_delta", od.opp_szone_delta},
                {"my_hand_delta", od.my_hand_delta},
                {"my_grave_delta", od.my_grave_delta},
                {"opp_grave_delta", od.opp_grave_delta},
                {"my_mzone_added", od.my_mzone_added},
                {"opp_mzone_removed", od.opp_mzone_removed},
                {"next_decision_type", od.next_decision_type},
                {"next_legal_count", od.next_legal_count},
                {"opp_chain_window", od.opp_chain_window},
                {"has_random_event", od.has_random_event},
                {"duel_ended", od.duel_ended},
                {"winner", od.winner}
            };
        }
        auto cr_it = combo_rollouts_by_action_id.find(it.action_id);
        if (cr_it != combo_rollouts_by_action_id.end() && cr_it->second.has_combo_rollout) {
            const auto& cr = cr_it->second;
            entry["combo_rollout"] = {
                {"has_combo_rollout", true},
                {"steps_taken", cr.steps_taken},
                {"stop_reason", cr.stop_reason},
                {"final_my_mzone", cr.final_my_mzone},
                {"final_my_total_atk", cr.final_my_total_atk},
                {"final_my_szone_count", cr.final_my_szone_count},
                {"final_my_hand_count", cr.final_my_hand_count},
                {"final_my_grave_count", cr.final_my_grave_count},
                {"lp_delta_me", cr.lp_delta_me},
                {"lp_delta_opp", cr.lp_delta_opp},
                {"final_eval_win_prob", std::round(static_cast<double>(cr.final_eval_win_prob) * 1000000.0) / 1000000.0},
                {"step_trace", cr.step_trace}
            };
        }
        cands.push_back(std::move(entry));
    }

    const uint32_t rec_id =
        advice.recommended_index < ctx.legal_actions.size()
            ? ctx.legal_actions[advice.recommended_index].action_id
            : 0U;

    return {
        {"ok", true},
        {"model_mode", use_search ? "neural_search" : "onnx_pv"},
        {"model_path", model_path},
        {"player", ctx.player},
        {"turn_count", ctx.state.turn_count},
        {"phase", ctx.state.phase},
        {"root_value", std::round(static_cast<double>(advice.root_value) * 1000000.0) / 1000000.0},
        {"root_win_prob", std::round(advice.root_win_prob * 1000000.0) / 1000000.0},
        {"recommended_action_id", rec_id},
        {"candidates", std::move(cands)},
        {"belief_summary", BuildBeliefSummaryJson(belief_snap)},
        {"telemetry", {
            {"search_ms", std::round(advice.search_ms * 1000.0) / 1000.0},
            {"tt_hits", advice.tt_hits},
            {"folded_actions", advice.folded_actions},
            {"shadow_used", shadow_used},
            {"shadow_k", shadow_k_out},
            {"shadow_intersect_count", shadow_intersect_count},
            {"shadow_ms", std::round(shadow_ms * 1000.0) / 1000.0},
            {"shadow_fallback_reason", shadow_fallback_reason}
        }}
    };
}

int RunAdviseJsonMode(
    const std::string& input_spec,
    const std::string& model_path_in,
    const std::string& agent_mode,
    uint32_t top_k,
    uint32_t search_budget,
    double search_max_ms,
    const ygo_ai::CardIRDatabase* ir_db,
    const std::string& cdb_path = "assets/cards.cdb",
    const std::string& extra_script_dir = "",
    bool shadow_lookahead = false,
    uint32_t shadow_k = 3,
    double shadow_max_ms = 200.0,
    const std::string& root_search_mode = "puct") {
    std::string raw_text;
    if (input_spec == "-") {
        std::ostringstream oss;
        oss << std::cin.rdbuf();
        raw_text = oss.str();
    } else {
        std::ifstream ifs(input_spec);
        if (!ifs.is_open()) {
            std::cout << nlohmann::json({{"ok", false}, {"error", "Cannot open advise-json input: " + input_spec}}).dump(2) << "\n";
            return 1;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        raw_text = oss.str();
    }

    nlohmann::json req;
    try {
        req = nlohmann::json::parse(raw_text);
    } catch (const std::exception& e) {
        std::cout << nlohmann::json({{"ok", false}, {"error", std::string("Invalid JSON: ") + e.what()}}).dump(2) << "\n";
        return 1;
    }

    std::string model_path = model_path_in.empty() ? std::string(kDefaultAdviseModelPath) : model_path_in;
    auto model = std::make_shared<ygo_ai::OnnxPolicyValueModel>();
    std::string oerr;
    if (!model->Load(model_path, &oerr)) {
        std::cout << nlohmann::json({{"ok", false}, {"error", "Failed to load ONNX model: " + oerr}}).dump(2) << "\n";
        return 1;
    }

    ygo_ai::OnnxPolicyValueAgent pv_agent(model, ir_db, 0.0f, 42, false);
    std::unique_ptr<ygo_ai::NeuralSearchAgent> ns_agent;
    if (agent_mode == "neural_search") {
        ygo_ai::NeuralSearchConfig ncfg;
        ncfg.search_budget = search_budget;
        ncfg.max_candidates = std::max<uint32_t>(5U, top_k);
        ncfg.max_search_ms = search_max_ms;
        ns_agent = std::make_unique<ygo_ai::NeuralSearchAgent>(model, ir_db, ncfg);
    }

    const nlohmann::json out = EvaluateSingleAdviceJson(
        req, &pv_agent, ns_agent.get(), model_path, agent_mode, ir_db, top_k, cdb_path, extra_script_dir,
        model.get(), shadow_lookahead, shadow_k, shadow_max_ms, root_search_mode);
    std::cout << out.dump(2) << "\n";
    return out.value("ok", false) ? 0 : 1;
}

int RunAdviseStdioMode(
    const std::string& model_path_in,
    const std::string& agent_mode,
    uint32_t top_k,
    uint32_t search_budget,
    double search_max_ms,
    const ygo_ai::CardIRDatabase* ir_db,
    const std::string& cdb_path = "assets/cards.cdb",
    const std::string& extra_script_dir = "",
    bool shadow_lookahead = false,
    uint32_t shadow_k = 3,
    double shadow_max_ms = 200.0,
    const std::string& root_search_mode = "puct") {
    const std::string model_path = model_path_in.empty() ? std::string(kDefaultAdviseModelPath) : model_path_in;
    auto model = std::make_shared<ygo_ai::OnnxPolicyValueModel>();
    std::string oerr;
    if (!model->Load(model_path, &oerr)) {
        std::cout << nlohmann::json({{"ok", false}, {"error", "Failed to load ONNX model: " + oerr}}).dump() << "\n" << std::flush;
        return 1;
    }

    ygo_ai::OnnxPolicyValueAgent pv_agent(model, ir_db, 0.0f, 42, false);
    std::unique_ptr<ygo_ai::NeuralSearchAgent> ns_agent;
    if (agent_mode == "neural_search") {
        ygo_ai::NeuralSearchConfig ncfg;
        ncfg.search_budget = search_budget;
        ncfg.max_candidates = std::max<uint32_t>(5U, top_k);
        ncfg.max_search_ms = search_max_ms;
        ns_agent = std::make_unique<ygo_ai::NeuralSearchAgent>(model, ir_db, ncfg);
    }

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const auto first_non_ws = line.find_first_not_of(" \t");
        if (first_non_ws == std::string::npos) {
            continue;
        }
        try {
            const nlohmann::json req = nlohmann::json::parse(line);
            if (req.is_object() && req.value("cmd", std::string()) == "quit") {
                break;
            }
            const nlohmann::json out = EvaluateSingleAdviceJson(
                req, &pv_agent, ns_agent.get(), model_path, agent_mode, ir_db, top_k, cdb_path, extra_script_dir,
                model.get(), shadow_lookahead, shadow_k, shadow_max_ms, root_search_mode);
            std::cout << out.dump() << "\n" << std::flush;
        } catch (const std::exception& e) {
            std::cout << nlohmann::json({{"ok", false}, {"error", std::string("advise-stdio error: ") + e.what()}}).dump()
                      << "\n" << std::flush;
        }
    }
    return 0;
}

int RunAnalyzeYrpJsonMode(
    const std::string& json_path,
    const std::string& model_path_in,
    double blunder_threshold_in,
    const ygo_ai::CardIRDatabase* ir_db,
    const std::string& cdb_path = "assets/cards.cdb",
    const std::string& extra_script_dir = "") {
    std::ifstream ifs(json_path);
    if (!ifs.is_open()) {
        std::cout << nlohmann::json({{"ok", false}, {"error", "Cannot open yrp json: " + json_path}}).dump(2) << "\n";
        return 1;
    }
    nlohmann::json doc;
    try {
        ifs >> doc;
    } catch (const std::exception& e) {
        std::cout << nlohmann::json({{"ok", false}, {"error", std::string("Invalid yrp JSON: ") + e.what()}}).dump(2) << "\n";
        return 1;
    }

    std::string model_path = model_path_in.empty() ? std::string(kDefaultAdviseModelPath) : model_path_in;
    auto model = std::make_shared<ygo_ai::OnnxPolicyValueModel>();
    std::string oerr;
    if (!model->Load(model_path, &oerr)) {
        std::cout << nlohmann::json({{"ok", false}, {"error", "Failed to load ONNX model: " + oerr}}).dump(2) << "\n";
        return 1;
    }

    const double blunder_thresh = blunder_threshold_in > 0.0 ? -blunder_threshold_in : blunder_threshold_in;

    ygo_ai::DuelConfig cfg;
    cfg.cdb_path = cdb_path;
    cfg.script_dir = "third_party/ygopro-scripts";
    cfg.extra_script_dir = extra_script_dir;
    cfg.seed = static_cast<uint64_t>(doc.value("seed", 42ULL));
    cfg.shuffle_decks_on_start = false; // .yrp decks are already post-shuffle
    cfg.start_lp = doc.value("start_lp", 8000U);
    cfg.start_hand = doc.value("start_hand", 5U);
    cfg.draw_count = doc.value("draw_count", 1U);
    cfg.duel_opt = doc.value("opt", (5U << 16));
    if (cfg.duel_opt == 0) cfg.duel_opt = (5U << 16);

    if (!doc.contains("decks") || !doc["decks"].is_array() || doc["decks"].size() < 2) {
        std::cout << nlohmann::json({{"ok", false}, {"error", "yrp JSON must contain decks[0] and decks[1]"}}).dump(2) << "\n";
        return 1;
    }
    auto load_deck_json = [](const nlohmann::json& dj) -> ygo_ai::DeckData {
        ygo_ai::DeckData dd;
        if (dj.contains("main") && dj["main"].is_array()) {
            for (const auto& c : dj["main"]) dd.main.push_back(c.get<uint32_t>());
        }
        if (dj.contains("extra") && dj["extra"].is_array()) {
            for (const auto& c : dj["extra"]) dd.extra.push_back(c.get<uint32_t>());
        }
        return dd;
    };
    cfg.use_deck0_override = true;
    cfg.deck0_override = load_deck_json(doc["decks"][0]);
    cfg.use_deck1_override = true;
    cfg.deck1_override = load_deck_json(doc["decks"][1]);

    std::vector<std::vector<uint8_t>> raw_responses;
    const std::string resp_key = doc.contains("responses_hex") ? "responses_hex" : "responses";
    if (doc.contains(resp_key) && doc[resp_key].is_array()) {
        for (const auto& rv : doc[resp_key]) {
            if (rv.is_string()) {
                raw_responses.push_back(ParseHexBytes(rv.get<std::string>()));
            }
        }
    }

    ygo_ai::OnnxPolicyValueAgent advisor(model, ir_db, 0.0f, 42, false);
    double prev_wp[2] = {0.5, 0.5};
    bool has_prev_wp[2] = {false, false};
    nlohmann::json curve = nlohmann::json::array();
    nlohmann::json blunders = nlohmann::json::array();

    const ygo_ai::DuelResult r = ygo_ai::DuelRunner::ReplayRawResponses(
        cfg,
        raw_responses,
        [&](size_t step_idx, const ygo_ai::DecisionContext& ctx, const ygo_ai::RecordedAction& chosen_rec) {
            const uint8_t p = ctx.player & 1U;
            const ygo_ai::MoveAdvice adv = advisor.EvaluateAdvice(ctx, 3);
            const double wp = adv.root_win_prob;
            const double delta = has_prev_wp[p] ? (wp - prev_wp[p]) : 0.0;

            std::string chosen_label = "raw_response";
            std::string top1_label = "none";
            int32_t chosen_idx = -1;
            bool matched_top1 = false;
            nlohmann::json legal_arr = nlohmann::json::array();
            nlohmann::json top_k_arr = nlohmann::json::array();
            if (!ctx.legal_actions.empty()) {
                const uint32_t top1_idx = adv.recommended_index < ctx.legal_actions.size() ? adv.recommended_index : 0U;
                top1_label = FormatActionLabel(ctx.legal_actions[top1_idx]);
                for (size_t ai = 0; ai < ctx.legal_actions.size(); ++ai) {
                    const auto& act = ctx.legal_actions[ai];
                    const std::string lbl = FormatActionLabel(act);
                    legal_arr.push_back({
                        {"idx", ai},
                        {"label", lbl},
                        {"category", act.category},
                        {"card_code", act.card_code}
                    });
                    if (chosen_idx < 0 && ResponseMatchesAction(chosen_rec, act)) {
                        chosen_idx = static_cast<int32_t>(ai);
                        chosen_label = lbl;
                        if (ai == top1_idx) {
                            matched_top1 = true;
                        }
                    }
                }
                for (const auto& tc : adv.top_candidates) {
                    int32_t tc_idx = -1;
                    std::string tc_lbl;
                    for (size_t ai = 0; ai < ctx.legal_actions.size(); ++ai) {
                        if (ctx.legal_actions[ai].action_id == tc.action_id) {
                            tc_idx = static_cast<int32_t>(ai);
                            tc_lbl = FormatActionLabel(ctx.legal_actions[ai]);
                            break;
                        }
                    }
                    if (tc_idx >= 0) {
                        top_k_arr.push_back({
                            {"idx", tc_idx},
                            {"label", tc_lbl},
                            {"prob", std::round(tc.prior * 1000000.0) / 1000000.0}
                        });
                    }
                }
            }

            nlohmann::json entry = {
                {"step", step_idx},
                {"turn", ctx.state.turn_count},
                {"phase", ctx.state.phase},
                {"player", p},
                {"decision_type", DecisionTypeToString(ctx.type)},
                {"chosen_action_idx", chosen_idx},
                {"win_prob", std::round(wp * 1000000.0) / 1000000.0},
                {"chosen_action", chosen_label},
                {"top1_action", top1_label},
                {"delta_win_prob", std::round(delta * 1000000.0) / 1000000.0},
                {"legal_actions", std::move(legal_arr)},
                {"top_k", std::move(top_k_arr)}
            };
            curve.push_back(entry);

            if (has_prev_wp[p] && delta <= blunder_thresh && !matched_top1) {
                blunders.push_back(entry);
            }
            prev_wp[p] = wp;
            has_prev_wp[p] = true;
        },
        ir_db);

    nlohmann::json out = {
        {"ok", true},
        {"model_path", model_path},
        {"total_steps", curve.size()},
        {"input_responses", raw_responses.size()},
        {"turns", r.turns},
        {"winner", r.winner},
        {"replay_stopped_step", r.replay_stopped_step},
        {"fog_of_war_violations", r.fog_of_war_violations},
        {"blunder_threshold", blunder_thresh},
        {"win_prob_curve", std::move(curve)},
        {"blunders", std::move(blunders)}
    };
    std::cout << out.dump(2) << "\n";
    return (r.fog_of_war_violations == 0) ? 0 : 1;
}

std::unique_ptr<ygo_ai::IDecisionAgent> CreateAgent(
    const std::string& kind,
    const ygo_ai::CardIRDatabase* ir_db,
    uint32_t seed,
    const std::string& name,
    uint32_t rollout_k,
    bool stdio_tensor,
    const std::shared_ptr<const ygo_ai::IPolicyValueEvaluator>& pv_model,
    float nn_temp,
    uint32_t search_dets,
    uint32_t search_budget,
    double search_max_ms,
    const std::string& root_search_mode = "puct",
    float pcr_full_prob = 1.0f,
    float pcr_fast_temp = 0.85f,
    uint32_t gumbel_max_considered = 8U,
    float gumbel_c_visit = 50.0f,
    float gumbel_c_scale = 1.0f) {
    if (kind == "ir_heuristic") {
        return std::make_unique<ygo_ai::IRHeuristicAgent>(ir_db, seed);
    }
    if (kind == "stdio") {
        return std::make_unique<ygo_ai::ExternalStdioAgent>(ir_db, name, stdio_tensor);
    }
    if (kind == "onnx_pv") {
        return std::make_unique<ygo_ai::OnnxPolicyValueAgent>(pv_model, ir_db, nn_temp, seed, true);
    }
    if (kind == "neural_search") {
        ygo_ai::NeuralSearchConfig ncfg;
        ncfg.determinizations = search_dets;
        ncfg.search_budget = search_budget;
        ncfg.max_candidates = 5;
        ncfg.lookahead_steps = 2;
        ncfg.quiescent_extra_steps = 4;
        ncfg.max_search_ms = search_max_ms;
        ncfg.seed = seed;
        ncfg.root_search_mode = root_search_mode;
        ncfg.pcr_full_prob = pcr_full_prob;
        ncfg.pcr_fast_temp = pcr_fast_temp;
        ncfg.gumbel_max_considered = gumbel_max_considered;
        ncfg.gumbel_c_visit = gumbel_c_visit;
        ncfg.gumbel_c_scale = gumbel_c_scale;
        return std::make_unique<ygo_ai::NeuralSearchAgent>(pv_model, ir_db, ncfg);
    }
    if (kind == "rollout_search") {
        ygo_ai::RolloutSearchConfig scfg;
        scfg.determinizations = rollout_k;
        scfg.max_candidates = 4;
        scfg.max_rollout_turns = 25;
        scfg.max_rollout_decisions = 120;
        scfg.max_rollouts_per_match = 640;
        scfg.seed = seed;
        return std::make_unique<ygo_ai::RolloutSearchAgent>(ir_db, scfg);
    }
    return std::make_unique<ygo_ai::RandomHeuristicAgent>(seed);
}

} // namespace

static void AppendU32LeMain(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFU));
}

static bool WriteYrp3dFromDuelResult(
    const std::filesystem::path& out_path,
    uint64_t seed64,
    const ygo_ai::DuelConfig& cfg,
    const ygo_ai::DuelResult& r,
    const std::string& p0_name,
    const std::string& p1_name) {
    if (r.shuffled_main0.empty() || r.shuffled_main1.empty()) {
        return false;
    }
    auto enc_utf16 = [](const std::string& s, size_t nbytes) {
        std::vector<uint8_t> out(nbytes, 0);
        size_t pos = 0;
        for (unsigned char ch : s) {
            if (pos + 2 >= nbytes) break;
            if (ch < 0x80U) {
                out[pos] = ch;
                pos += 2;
            }
        }
        return out;
    };
    std::vector<uint8_t> payload;
    payload.reserve(1024 + r.recorded_actions.size() * 8);
    auto n0 = enc_utf16(p0_name, 40);
    auto n1 = enc_utf16(p1_name, 40);
    payload.insert(payload.end(), n0.begin(), n0.end());
    payload.insert(payload.end(), n1.begin(), n1.end());
    AppendU32LeMain(payload, cfg.start_lp);
    AppendU32LeMain(payload, cfg.start_hand);
    AppendU32LeMain(payload, cfg.draw_count);
    AppendU32LeMain(payload, cfg.duel_opt & ~0x10U); // forbid DUEL_PSEUDO_SHUFFLE (0x10)
    AppendU32LeMain(payload, static_cast<uint32_t>(r.shuffled_main0.size()));
    for (uint32_t c : r.shuffled_main0) AppendU32LeMain(payload, c);
    AppendU32LeMain(payload, static_cast<uint32_t>(r.extra0.size()));
    for (uint32_t c : r.extra0) AppendU32LeMain(payload, c);
    AppendU32LeMain(payload, static_cast<uint32_t>(r.shuffled_main1.size()));
    for (uint32_t c : r.shuffled_main1) AppendU32LeMain(payload, c);
    AppendU32LeMain(payload, static_cast<uint32_t>(r.extra1.size()));
    for (uint32_t c : r.extra1) AppendU32LeMain(payload, c);
    for (const auto& act : r.recorded_actions) {
        if (act.is_bytes) {
            if (act.responseb.empty() || act.responseb.size() > 255U) continue;
            payload.push_back(static_cast<uint8_t>(act.responseb.size()));
            payload.insert(payload.end(), act.responseb.begin(), act.responseb.end());
        } else {
            uint8_t b[4]{};
            const int32_t iv = act.responsei;
            std::memcpy(b, &iv, 4);
            payload.push_back(4U);
            payload.insert(payload.end(), b, b + 4);
        }
    }
    std::vector<uint8_t> yrp1;
    yrp1.reserve(32 + payload.size());
    AppendU32LeMain(yrp1, 0x31707279U); // 'yrp1'
    AppendU32LeMain(yrp1, 0x1360U);
    AppendU32LeMain(yrp1, 0U); // uncompressed
    AppendU32LeMain(yrp1, static_cast<uint32_t>(seed64 ^ (seed64 >> 32)));
    AppendU32LeMain(yrp1, static_cast<uint32_t>(payload.size()));
    AppendU32LeMain(yrp1, 0U);
    yrp1.insert(yrp1.end(), 8, 0U);
    yrp1.insert(yrp1.end(), payload.begin(), payload.end());

    // Wrap inside standard MDPro3 .yrp3d YRP3D_MSG_REPLAY (0xE7) packet
    std::vector<uint8_t> yrp3d;
    yrp3d.reserve(5 + yrp1.size());
    yrp3d.push_back(0xE7U);
    AppendU32LeMain(yrp3d, static_cast<uint32_t>(yrp1.size()));
    yrp3d.insert(yrp3d.end(), yrp1.begin(), yrp1.end());

    std::error_code ec;
    if (out_path.has_parent_path()) {
        std::filesystem::create_directories(out_path.parent_path(), ec);
    }
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(yrp3d.data()), static_cast<std::streamsize>(yrp3d.size()));
    return ofs.good();
}

static uint64_t MixSeed64(uint64_t base, uint64_t stream_idx) {
    uint64_t x = base ^ (stream_idx * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

struct DiyPackResolution {
    std::vector<std::string> pack_names;
    std::vector<std::string> overlay_cdbs;
    std::vector<std::string> extra_script_dirs;
    std::vector<std::string> ir_delta_files;
    std::vector<std::string> ir_override_files;
    bool diy_patched = false;
};

static std::vector<std::string> SplitCsv(const std::string& raw) {
    std::vector<std::string> out;
    std::string cur;
    for (char ch : raw) {
        if (ch == ',') {
            if (!cur.empty()) {
                out.push_back(cur);
                cur.clear();
            }
        } else if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n') {
            cur.push_back(ch);
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

static bool ResolveDiyPacks(
    const std::string& diy_root,
    const std::string& diy_packs_arg,
    DiyPackResolution& out,
    std::string* err_out) {
    out = DiyPackResolution{};
    if (diy_packs_arg.empty()) return true;
    const std::filesystem::path verified_dir = std::filesystem::path(diy_root) / "verified";
    if (!std::filesystem::exists(verified_dir) || !std::filesystem::is_directory(verified_dir)) {
        if (err_out) *err_out = "DIY verified directory not found: " + verified_dir.string();
        return false;
    }
    std::vector<std::string> requested;
    if (diy_packs_arg == "all") {
        for (const auto& ent : std::filesystem::directory_iterator(verified_dir)) {
            if (!ent.is_directory()) continue;
            if (std::filesystem::exists(ent.path() / "cards.cdb")) {
                requested.push_back(ent.path().filename().string());
            }
        }
        std::sort(requested.begin(), requested.end());
    } else {
        requested = SplitCsv(diy_packs_arg);
    }
    for (const auto& name : requested) {
        if (name.find("..") != std::string::npos || name.find('/') != std::string::npos || name.find('\\') != std::string::npos) {
            if (err_out) *err_out = "Invalid DIY pack name: " + name;
            return false;
        }
        const std::filesystem::path pack_dir = verified_dir / name;
        const std::filesystem::path cdb = pack_dir / "cards.cdb";
        if (!std::filesystem::is_directory(pack_dir) || !std::filesystem::exists(cdb)) {
            if (err_out) *err_out = "Verified DIY pack missing or incomplete: " + pack_dir.string();
            return false;
        }
        out.pack_names.push_back(name);
        out.overlay_cdbs.push_back(cdb.generic_string());
        const std::filesystem::path scr = pack_dir / "script";
        if (std::filesystem::is_directory(scr)) {
            out.extra_script_dirs.push_back(scr.generic_string());
        }
        const std::filesystem::path ir_delta = pack_dir / "ir_delta.json";
        if (std::filesystem::exists(ir_delta)) {
            out.ir_delta_files.push_back(ir_delta.generic_string());
        }
        const std::filesystem::path ir_ovr = pack_dir / "ir_override.json";
        if (std::filesystem::exists(ir_ovr)) {
            out.ir_override_files.push_back(ir_ovr.generic_string());
        }
        const std::filesystem::path meta_p = pack_dir / "pack_meta.json";
        if (std::filesystem::exists(meta_p)) {
            try {
                std::ifstream mifs(meta_p);
                nlohmann::json mj;
                mifs >> mj;
                if (mj.is_object() && mj.value("allow_official_override", false)) {
                    out.diy_patched = true;
                }
            } catch (...) {
            }
        }
    }
    return true;
}

static bool ApplyDiyIrOverlays(ygo_ai::CardIRDatabase& ir_db, const DiyPackResolution& diy, std::string* err_out) {
    for (const auto& df : diy.ir_delta_files) {
        if (!ir_db.LoadOverlayFile(df, err_out)) return false;
    }
    for (const auto& ov : diy.ir_override_files) {
        if (!ir_db.ApplyOverrideJson(ov, err_out)) return false;
    }
    return true;
}

static int RunVerifyDiyPackMode(
    const std::string& staging_dir_str,
    const std::string& base_cdb,
    const std::string& ir_path) {
    const std::filesystem::path staging_dir(staging_dir_str);
    const std::filesystem::path overlay_cdb = staging_dir / "cards.cdb";
    const std::filesystem::path overlay_scr = staging_dir / "script";
    if (!std::filesystem::is_directory(staging_dir) || !std::filesystem::exists(overlay_cdb)) {
        std::cout << nlohmann::json({
            {"ok", false},
            {"staging_dir", staging_dir.generic_string()},
            {"error", "staging_dir or cards.cdb missing"}
        }).dump() << "\n";
        return 1;
    }

    std::vector<uint32_t> pack_card_ids;
    sqlite3* db = nullptr;
    if (sqlite3_open_v2(overlay_cdb.string().c_str(), &db, SQLITE_OPEN_READONLY, nullptr) != SQLITE_OK) {
        if (db) sqlite3_close(db);
        std::cout << nlohmann::json({
            {"ok", false},
            {"staging_dir", staging_dir.generic_string()},
            {"error", "Failed to open staging cards.cdb read-only"}
        }).dump() << "\n";
        return 1;
    }
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db, "SELECT id FROM datas ORDER BY id ASC;", -1, &stmt, nullptr) == SQLITE_OK) {
        while (sqlite3_step(stmt) == SQLITE_ROW) {
            pack_card_ids.push_back(static_cast<uint32_t>(sqlite3_column_int64(stmt, 0)));
        }
        sqlite3_finalize(stmt);
    }
    sqlite3_close(db);

    if (pack_card_ids.empty()) {
        std::cout << nlohmann::json({
            {"ok", false},
            {"staging_dir", staging_dir.generic_string()},
            {"pack_card_ids", pack_card_ids},
            {"error", "No cards found in staging cards.cdb"}
        }).dump() << "\n";
        return 1;
    }

    ygo_ai::CardIRDatabase ir_db;
    if (std::filesystem::exists(ir_path)) {
        std::string ir_err;
        (void)ir_db.LoadFromFile(ir_path, &ir_err);
    }
    const std::filesystem::path ir_delta = staging_dir / "ir_delta.json";
    if (std::filesystem::exists(ir_delta)) {
        std::string ov_err;
        if (!ir_db.LoadOverlayFile(ir_delta.string(), &ov_err)) {
            std::cout << nlohmann::json({{"ok", false}, {"error", "ir_delta load failed: " + ov_err}}).dump() << "\n";
            return 1;
        }
    }
    const std::filesystem::path ir_ovr = staging_dir / "ir_override.json";
    if (std::filesystem::exists(ir_ovr)) {
        std::string ov_err;
        if (!ir_db.ApplyOverrideJson(ir_ovr.string(), &ov_err)) {
            std::cout << nlohmann::json({{"ok", false}, {"error", "ir_override failed: " + ov_err}}).dump() << "\n";
            return 1;
        }
    }

    std::vector<std::string> test_decks;
    const std::filesystem::path decks_dir = staging_dir / "decks";
    if (std::filesystem::is_directory(decks_dir)) {
        for (const auto& ent : std::filesystem::directory_iterator(decks_dir)) {
            if (ent.is_regular_file() && ent.path().extension() == ".ydk") {
                test_decks.push_back(ent.path().generic_string());
            }
        }
        std::sort(test_decks.begin(), test_decks.end());
    }
    const std::string deck0_opt = test_decks.size() >= 1 ? test_decks[0] : "";
    const std::string deck1_opt = test_decks.size() >= 2 ? test_decks[1] : "";

    const ygo_ai::DiyVerifyReport rep = ygo_ai::VerifyDiyPackCore(
        base_cdb,
        overlay_cdb.generic_string(),
        "third_party/ygopro-scripts",
        std::filesystem::is_directory(overlay_scr) ? overlay_scr.generic_string() : "",
        pack_card_ids,
        deck0_opt,
        deck1_opt,
        &ir_db);

    nlohmann::json out = {
        {"ok", rep.ok},
        {"staging_dir", staging_dir.generic_string()},
        {"pack_card_ids", pack_card_ids},
        {"l2", {
            {"ok", rep.l2_ok},
            {"checked_cards", rep.l2_checked_cards},
            {"errors", rep.l2_errors}
        }},
        {"l3", {
            {"ok", rep.l3_ok},
            {"steps", rep.l3_steps},
            {"turns", rep.l3_turns},
            {"elapsed_ms", rep.l3_elapsed_ms},
            {"script_errors", rep.l3_script_errors},
            {"errors", rep.l3_errors}
        }},
        {"l5", {
            {"ok", rep.l5_ok},
            {"games_played", rep.l5_games_played},
            {"decisions_checked", rep.l5_decisions_checked},
            {"nonfinite_count", rep.l5_nonfinite_count},
            {"oob_action_count", rep.l5_oob_action_count},
            {"script_errors", rep.l5_script_errors},
            {"errors", rep.l5_errors}
        }}
    };
    std::cout << out.dump() << "\n";
    return rep.ok ? 0 : 1;
}

int main(int argc, char* argv[]) {
    int matches = 10;
    uint64_t base_seed = 20261223ULL;
    uint32_t max_turns = 200;
    bool shuffle_decks_on_start = true;
    std::string deck0 = "assets/decks/test_vanilla_p0.ydk";
    std::string deck1 = "assets/decks/test_vanilla_p1.ydk";
    std::string ir_path = "data/card_ir/cards_ir.json";
    std::string cdb_path = "assets/cards.cdb";
    std::string extra_script_dir;
    std::string diy_packs_arg;
    std::string diy_root = "data/diy";
    bool allow_diy_training = false;
    std::string verify_diy_pack_dir;
    std::string p0_kind = "random";
    std::string p1_kind = "random";
    uint32_t rollout_k = 4;
    bool dump_state = false;
    bool dump_encoded_state = false;
    bool swap_seats = false;
    bool eval_belief = false;
    bool stdio_tensor = false;
    std::string dump_dataset_path;
    std::string dump_replay_dir;
    bool append_dataset = false;
    double gamma = 0.995;
    std::string onnx_model_path;
    std::string p0_onnx_model_path;
    std::string p1_onnx_model_path;
    float nn_temp = 0.0f;
    uint32_t search_dets = 4;
    uint32_t search_budget = 12;
    double search_max_ms = 60.0;
    std::string root_search_mode = "puct";
    float pcr_full_prob = 1.0f;
    float pcr_fast_temp = 0.85f;
    uint32_t gumbel_m = 8;
    float gumbel_c_visit = 50.0f;
    float gumbel_c_scale = 1.0f;
    std::string match_format = "bo1";
    bool p0_prefer_second = false;
    bool p1_prefer_second = false;
    bool enable_side = false;
    std::string advise_json_path;
    bool advise_stdio = false;
    bool shadow_lookahead = false;
    uint32_t shadow_k = 3;
    double shadow_max_ms = 200.0;
    bool shadow_max_ms_explicit = false;
    std::string analyze_yrp_json_path;
    uint32_t top_k = 3;
    double blunder_threshold = -0.15;
    int tcp_host_port = 0;
    std::string tcp_host_bind = "127.0.0.1";
    bool host_copilot_driver = false;
    uint32_t tcp_host_version = 0x1360;
    bool tcp_host_enforce_version = false;
    int tcp_lobby_port = 0;
    std::string lobby_mode = "single";
    std::string lobby_pass;
    uint32_t lobby_max_duels = 0;
    std::string lobby_replay_dir = "data/replays/human";
    std::string infer_shm_name;
    uint32_t infer_slot_id = 0;
    uint32_t infer_model_id = 0;
    int32_t p1_infer_model_id = -1;
    uint32_t infer_shm_timeout_ms = 5000U;
    uint32_t infer_shm_hb_timeout_ms = 3000U;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--matches" && i + 1 < argc) {
            matches = std::stoi(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            base_seed = static_cast<uint64_t>(std::stoull(argv[++i]));
        } else if (arg == "--max-turns" && i + 1 < argc) {
            max_turns = std::max<uint32_t>(1U, static_cast<uint32_t>(std::stoul(argv[++i])));
        } else if (arg == "--no-shuffle-on-start") {
            shuffle_decks_on_start = false;
        } else if (arg == "--deck0" && i + 1 < argc) {
            deck0 = argv[++i];
        } else if (arg == "--deck1" && i + 1 < argc) {
            deck1 = argv[++i];
        } else if ((arg == "--ir-path" || arg == "--card-ir") && i + 1 < argc) {
            ir_path = argv[++i];
        } else if (arg == "--cdb" && i + 1 < argc) {
            cdb_path = argv[++i];
        } else if (arg == "--extra-script-dir" && i + 1 < argc) {
            extra_script_dir = argv[++i];
        } else if (arg == "--diy-packs" && i + 1 < argc) {
            diy_packs_arg = argv[++i];
        } else if (arg == "--diy-root" && i + 1 < argc) {
            diy_root = argv[++i];
        } else if (arg == "--allow-diy-training") {
            allow_diy_training = true;
        } else if (arg == "--verify-diy-pack" && i + 1 < argc) {
            verify_diy_pack_dir = argv[++i];
        } else if (arg == "--p0-agent" && i + 1 < argc) {
            p0_kind = argv[++i];
        } else if (arg == "--p1-agent" && i + 1 < argc) {
            p1_kind = argv[++i];
        } else if (arg == "--rollout-k" && i + 1 < argc) {
            rollout_k = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--dump-state") {
            dump_state = true;
        } else if (arg == "--dump-encoded-state") {
            dump_encoded_state = true;
        } else if (arg == "--swap-seats") {
            swap_seats = true;
        } else if (arg == "--eval-belief") {
            eval_belief = true;
        } else if (arg == "--stdio-tensor") {
            stdio_tensor = true;
        } else if (arg == "--dump-dataset" && i + 1 < argc) {
            dump_dataset_path = argv[++i];
        } else if (arg == "--dump-replay-dir" && i + 1 < argc) {
            dump_replay_dir = argv[++i];
        } else if (arg == "--append-dataset") {
            append_dataset = true;
        } else if (arg == "--gamma" && i + 1 < argc) {
            gamma = std::stod(argv[++i]);
        } else if (arg == "--onnx-model" && i + 1 < argc) {
            onnx_model_path = argv[++i];
        } else if (arg == "--p0-onnx-model" && i + 1 < argc) {
            p0_onnx_model_path = argv[++i];
        } else if (arg == "--p1-onnx-model" && i + 1 < argc) {
            p1_onnx_model_path = argv[++i];
        } else if (arg == "--nn-temp" && i + 1 < argc) {
            nn_temp = std::stof(argv[++i]);
        } else if (arg == "--search-dets" && i + 1 < argc) {
            search_dets = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--search-budget" && i + 1 < argc) {
            search_budget = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--search-max-ms" && i + 1 < argc) {
            search_max_ms = std::stod(argv[++i]);
        } else if (arg == "--root-search" && i + 1 < argc) {
            root_search_mode = argv[++i];
        } else if (arg == "--pcr-full-prob" && i + 1 < argc) {
            pcr_full_prob = std::clamp(std::stof(argv[++i]), 0.0f, 1.0f);
        } else if (arg == "--pcr-fast-temp" && i + 1 < argc) {
            pcr_fast_temp = std::max(0.0f, std::stof(argv[++i]));
        } else if (arg == "--gumbel-m" && i + 1 < argc) {
            gumbel_m = std::max<uint32_t>(1U, static_cast<uint32_t>(std::stoul(argv[++i])));
        } else if (arg == "--gumbel-c-visit" && i + 1 < argc) {
            gumbel_c_visit = std::max(0.0f, std::stof(argv[++i]));
        } else if (arg == "--gumbel-c-scale" && i + 1 < argc) {
            gumbel_c_scale = std::max(0.0f, std::stof(argv[++i]));
        } else if (arg == "--match-format" && i + 1 < argc) {
            match_format = argv[++i];
        } else if (arg == "--p0-prefer-second") {
            p0_prefer_second = true;
        } else if (arg == "--p1-prefer-second") {
            p1_prefer_second = true;
        } else if (arg == "--enable-side") {
            enable_side = true;
        } else if (arg == "--advise-json" && i + 1 < argc) {
            advise_json_path = argv[++i];
        } else if (arg == "--advise-stdio") {
            advise_stdio = true;
        } else if (arg == "--shadow-lookahead") {
            shadow_lookahead = true;
        } else if (arg == "--shadow-k" && i + 1 < argc) {
            shadow_k = std::clamp<uint32_t>(static_cast<uint32_t>(std::stoul(argv[++i])), 1U, 16U);
        } else if (arg == "--shadow-max-ms" && i + 1 < argc) {
            shadow_max_ms = std::clamp(std::stod(argv[++i]), 50.0, 2000.0);
            shadow_max_ms_explicit = true;
        } else if (arg == "--analyze-yrp-json" && i + 1 < argc) {
            analyze_yrp_json_path = argv[++i];
        } else if (arg == "--top-k" && i + 1 < argc) {
            top_k = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--blunder-threshold" && i + 1 < argc) {
            blunder_threshold = std::stod(argv[++i]);
        } else if (arg == "--tcp-host-port" && i + 1 < argc) {
            tcp_host_port = std::stoi(argv[++i]);
        } else if (arg == "--tcp-host-bind" && i + 1 < argc) {
            tcp_host_bind = argv[++i];
        } else if (arg == "--host-copilot-driver") {
            host_copilot_driver = true;
        } else if (arg == "--tcp-host-version" && i + 1 < argc) {
            tcp_host_version = static_cast<uint32_t>(std::stoul(argv[++i], nullptr, 0));
            tcp_host_enforce_version = true;
        } else if (arg == "--tcp-lobby-port" && i + 1 < argc) {
            tcp_lobby_port = std::stoi(argv[++i]);
        } else if (arg == "--lobby-mode" && i + 1 < argc) {
            lobby_mode = argv[++i];
        } else if (arg == "--lobby-pass" && i + 1 < argc) {
            lobby_pass = argv[++i];
        } else if (arg == "--lobby-max-duels" && i + 1 < argc) {
            lobby_max_duels = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--replay-dir" && i + 1 < argc) {
            lobby_replay_dir = argv[++i];
        } else if (arg == "--infer-shm" && i + 1 < argc) {
            infer_shm_name = argv[++i];
        } else if (arg == "--infer-slot" && i + 1 < argc) {
            infer_slot_id = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--infer-model-id" && i + 1 < argc) {
            infer_model_id = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--p1-infer-model-id" && i + 1 < argc) {
            p1_infer_model_id = std::stoi(argv[++i]);
        } else if (arg == "--infer-timeout-ms" && i + 1 < argc) {
            infer_shm_timeout_ms = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--infer-hb-timeout-ms" && i + 1 < argc) {
            infer_shm_hb_timeout_ms = static_cast<uint32_t>(std::stoul(argv[++i]));
        }
    }

    if (match_format != "bo1" && match_format != "bo3") {
        std::cerr << "[ygo-duel-ai] Invalid --match-format: " << match_format << " (expected bo1 or bo3)\n";
        return 1;
    }
    if (root_search_mode != "puct" && root_search_mode != "gumbel") {
        std::cerr << "[ygo-duel-ai] Invalid --root-search: " << root_search_mode << " (expected puct or gumbel)\n";
        return 1;
    }

    if (!verify_diy_pack_dir.empty()) {
        return RunVerifyDiyPackMode(verify_diy_pack_dir, cdb_path, ir_path);
    }

    if (!diy_packs_arg.empty() && !allow_diy_training && (!dump_dataset_path.empty() || stdio_tensor)) {
        std::cerr << "[ygo-duel-ai] Refusing training/dataset dump with --diy-packs unless --allow-diy-training is explicitly set.\n";
        return 2;
    }

    DiyPackResolution diy_res;
    if (!diy_packs_arg.empty()) {
        std::string diy_err;
        if (!ResolveDiyPacks(diy_root, diy_packs_arg, diy_res, &diy_err)) {
            std::cerr << "[ygo-duel-ai] DIY pack resolution failed: " << diy_err << "\n";
            return 1;
        }
    }

    if (!advise_json_path.empty() || advise_stdio || !analyze_yrp_json_path.empty() || tcp_host_port > 0 || tcp_lobby_port > 0) {
        if (tcp_lobby_port > 0) {
            ygo_ai::TcpLobbyConfig lcfg;
            lcfg.bind_addr = tcp_host_bind;
            lcfg.port = static_cast<uint16_t>(tcp_lobby_port);
            lcfg.cdb_path = cdb_path;
            lcfg.overlay_cdbs = diy_res.overlay_cdbs;
            lcfg.extra_script_dir = extra_script_dir;
            lcfg.extra_script_dirs = diy_res.extra_script_dirs;
            lcfg.diy_packs = diy_res.pack_names;
            lcfg.diy_patched = diy_res.diy_patched;
            lcfg.default_mode = lobby_mode;
            lcfg.tag_mode = (lobby_mode == "tag" || lobby_mode == "2v2");
            lcfg.room_pass = lobby_pass;
            lcfg.server_version = tcp_host_version;
            lcfg.max_duels = lobby_max_duels;
            lcfg.replay_dir = lobby_replay_dir;
            return ygo_ai::RunTcpLobbyMode(lcfg);
        }
        ygo_ai::CardIRDatabase ir_db_cmd;
        bool ir_ok_cmd = false;
        if (std::filesystem::exists(ir_path)) {
            std::string ir_err;
            ir_ok_cmd = ir_db_cmd.LoadFromFile(ir_path, &ir_err);
        }
        if (ir_ok_cmd && !diy_res.pack_names.empty()) {
            std::string ov_err;
            if (!ApplyDiyIrOverlays(ir_db_cmd, diy_res, &ov_err)) {
                std::cerr << "[ygo-duel-ai] DIY IR overlay error: " << ov_err << "\n";
                return 1;
            }
        }
        const std::string eff_model = !p0_onnx_model_path.empty() ? p0_onnx_model_path : onnx_model_path;
        if (advise_stdio) {
            if (!diy_res.overlay_cdbs.empty() || !diy_res.extra_script_dirs.empty()) {
                (void)ygo_ai::ReloadCoreEnvironment(
                    cdb_path, diy_res.overlay_cdbs, "third_party/ygopro-scripts", diy_res.extra_script_dirs, extra_script_dir);
            }
            return RunAdviseStdioMode(
                eff_model,
                p0_kind,
                top_k,
                search_budget,
                search_max_ms,
                ir_ok_cmd ? &ir_db_cmd : nullptr,
                cdb_path,
                extra_script_dir,
                shadow_lookahead,
                shadow_k,
                shadow_max_ms,
                root_search_mode);
        }
        if (tcp_host_port > 0) {
            ygo_ai::TcpHostConfig hcfg;
            hcfg.bind_addr = tcp_host_bind;
            hcfg.port = static_cast<uint16_t>(tcp_host_port);
            hcfg.cdb_path = cdb_path;
            hcfg.overlay_cdbs = diy_res.overlay_cdbs;
            hcfg.extra_script_dir = extra_script_dir;
            hcfg.extra_script_dirs = diy_res.extra_script_dirs;
            hcfg.diy_packs = diy_res.pack_names;
            hcfg.diy_patched = diy_res.diy_patched;
            hcfg.deck0_path = deck0;
            hcfg.deck1_path = deck1;
            hcfg.p1_agent_kind = (p1_kind == "random" || p1_kind == "onnx_pv" || p1_kind == "ir_heuristic")
                                     ? p1_kind
                                     : std::string("ir_heuristic");
            hcfg.p1_onnx_model_path = !p1_onnx_model_path.empty() ? p1_onnx_model_path : onnx_model_path;
            hcfg.seed = static_cast<uint32_t>(base_seed ^ (base_seed >> 32));
            hcfg.server_version = tcp_host_version;
            hcfg.enforce_version = tcp_host_enforce_version;
            hcfg.host_copilot_driver = host_copilot_driver;
            return ygo_ai::RunTcpHostMode(hcfg, ir_ok_cmd ? &ir_db_cmd : nullptr);
        }
        if (shadow_lookahead && !shadow_max_ms_explicit && search_max_ms > shadow_max_ms) {
        shadow_max_ms = std::clamp(search_max_ms, 50.0, 2000.0);
    }
    if (!advise_json_path.empty()) {
            return RunAdviseJsonMode(
                advise_json_path,
                eff_model,
                p0_kind,
                top_k,
                search_budget,
                search_max_ms,
                ir_ok_cmd ? &ir_db_cmd : nullptr,
                cdb_path,
                extra_script_dir,
                shadow_lookahead,
                shadow_k,
                shadow_max_ms,
                root_search_mode);
        }
        return RunAnalyzeYrpJsonMode(
            analyze_yrp_json_path,
            eff_model,
            blunder_threshold,
            ir_ok_cmd ? &ir_db_cmd : nullptr,
            cdb_path,
            extra_script_dir);
    }

    const bool stdio_mode = (p0_kind == "stdio" || p1_kind == "stdio");
    const bool need_record = (p0_kind == "rollout_search" || p1_kind == "rollout_search" ||
                              p0_kind == "neural_search" || p1_kind == "neural_search" ||
                              !dump_replay_dir.empty());
    const bool need_p0_onnx = (p0_kind == "onnx_pv" || p0_kind == "neural_search");
    const bool need_p1_onnx = (p1_kind == "onnx_pv" || p1_kind == "neural_search");
    if (p0_onnx_model_path.empty()) p0_onnx_model_path = onnx_model_path;
    if (p1_onnx_model_path.empty()) p1_onnx_model_path = onnx_model_path;

    const bool use_shm_infer = !infer_shm_name.empty();
    std::shared_ptr<ygo_ai::ShmPvConnection> shm_conn;
    std::shared_ptr<const ygo_ai::IPolicyValueEvaluator> p0_model;
    std::shared_ptr<const ygo_ai::IPolicyValueEvaluator> p1_model;
    if (use_shm_infer && (need_p0_onnx || need_p1_onnx)) {
        shm_conn = std::make_shared<ygo_ai::ShmPvConnection>();
        std::string serr;
        if (!shm_conn->Connect(infer_shm_name, infer_slot_id, infer_shm_timeout_ms, infer_shm_hb_timeout_ms, &serr)) {
            std::cerr << "[ygo-duel-ai] Failed to connect SHM inference server '" << infer_shm_name
                      << "' slot=" << infer_slot_id << ": " << serr << "\n";
            return 2;
        }
        const uint32_t eff_p1_model_id = (p1_infer_model_id >= 0) ? static_cast<uint32_t>(p1_infer_model_id) : infer_model_id;
        if (need_p0_onnx) {
            p0_model = std::make_shared<ygo_ai::ShmPvEvaluator>(shm_conn, infer_model_id);
        }
        if (need_p1_onnx) {
            if (p0_model && eff_p1_model_id == infer_model_id) {
                p1_model = p0_model;
            } else {
                p1_model = std::make_shared<ygo_ai::ShmPvEvaluator>(shm_conn, eff_p1_model_id);
            }
        }
    } else {
        std::shared_ptr<ygo_ai::OnnxPolicyValueModel> p0_onnx;
        std::shared_ptr<ygo_ai::OnnxPolicyValueModel> p1_onnx;
        if (need_p0_onnx) {
            p0_onnx = std::make_shared<ygo_ai::OnnxPolicyValueModel>();
            std::string oerr;
            if (!p0_onnx->Load(p0_onnx_model_path, &oerr)) {
                std::cerr << "[ygo-duel-ai] Failed to load p0 ONNX model: " << oerr << "\n";
                return 1;
            }
            p0_model = p0_onnx;
        }
        if (need_p1_onnx) {
            if (p0_onnx && p1_onnx_model_path == p0_onnx_model_path) {
                p1_model = p0_onnx;
            } else {
                p1_onnx = std::make_shared<ygo_ai::OnnxPolicyValueModel>();
                std::string oerr;
                if (!p1_onnx->Load(p1_onnx_model_path, &oerr)) {
                    std::cerr << "[ygo-duel-ai] Failed to load p1 ONNX model: " << oerr << "\n";
                    return 1;
                }
                p1_model = p1_onnx;
            }
        }
    }

    ygo_ai::CardIRDatabase ir_db;
    bool ir_loaded = false;
    long long ir_load_ms = 0;
    if (std::filesystem::exists(ir_path)) {
        const auto ir_t0 = std::chrono::steady_clock::now();
        std::string err;
        ir_loaded = ir_db.LoadFromFile(ir_path, &err);
        const auto ir_t1 = std::chrono::steady_clock::now();
        ir_load_ms = std::chrono::duration_cast<std::chrono::milliseconds>(ir_t1 - ir_t0).count();
        if (!ir_loaded) {
            std::cerr << "[ygo-duel-ai] IR load warning: " << err << "\n";
        } else if (!diy_res.pack_names.empty()) {
            std::string ov_err;
            if (!ApplyDiyIrOverlays(ir_db, diy_res, &ov_err)) {
                std::cerr << "[ygo-duel-ai] DIY IR overlay error: " << ov_err << "\n";
                return 1;
            }
        }
    }

    int wins_seat[3] = {0, 0, 0}; // p0_seat, p1_seat, draw
    int agent_a_wins = 0;
    int agent_b_wins = 0;
    int going_first_wins_a = 0;
    int going_first_games_a = 0;
    int going_second_wins_a = 0;
    int going_second_games_a = 0;
    int stall_timeout_count = 0;
    int agent_a_match_wins = 0;
    int agent_b_match_wins = 0;
    int match_draws = 0;
    int total_games = 0;
    nlohmann::json game_records = nlohmann::json::array();
    uint64_t total_turns = 0;
    uint64_t total_decisions = 0;
    uint64_t total_retries = 0;
    uint64_t total_script_errors = 0;
    uint64_t total_fow_violations = 0;
    uint64_t total_chain_windows = 0;
    uint64_t total_search_calls = 0;
    uint64_t total_rollouts = 0;
    uint64_t total_leaf_evals = 0;
    uint64_t total_puct_sims = 0;
    double total_search_ms = 0.0;
    uint64_t total_tt_hits = 0;
    uint64_t total_folded_actions = 0;
    uint64_t total_elided_searches = 0;
    uint64_t total_pcr_full_steps = 0;
    uint64_t total_pcr_fast_steps = 0;
    uint64_t total_full_step_timeouts = 0;
    uint64_t total_inferences = 0;
    double total_infer_ms = 0.0;
    uint64_t total_loop_breaks = 0;
    ygo_ai::BeliefEvalStats belief_stats;
    std::string last_retry_msg;
    nlohmann::json first_script_error_match = nlohmann::json::object();
    bool has_sample = false;
    ygo_ai::FullDuelState sample_state;
    ygo_ai::DecisionContext sample_context;
    ygo_ai::BeliefEngine belief(0, ir_loaded ? &ir_db : nullptr);
    bool has_belief_sample = false;
    ygo_ai::BeliefSnapshot sample_belief;

    std::ofstream dataset_ofs;
    uint64_t dataset_matches_written = 0;
    uint64_t dataset_samples_written = 0;
    if (!dump_dataset_path.empty()) {
        const std::filesystem::path dp(dump_dataset_path);
        if (dp.has_parent_path()) {
            std::filesystem::create_directories(dp.parent_path());
        }
        const auto mode = std::ios::out | (append_dataset ? std::ios::app : std::ios::trunc);
        dataset_ofs.open(dp, mode);
        if (!dataset_ofs.is_open()) {
            std::cerr << "[ygo-duel-ai] Failed to open dataset output: " << dump_dataset_path << "\n";
            return 1;
        }
    }
    const ygo_ai::TensorEncoder tensor_encoder(ir_loaded ? &ir_db : nullptr);

    struct PendingSample {
        uint8_t player = 0;
        uint32_t turn_count = 0;
        uint32_t action_idx = 0;
        uint32_t chosen_card_code = 0;
        bool chosen_is_public_ht = false;
        float res_score_p0 = 0.0f; // (p0_hand+p0_field - p1_hand-p1_field) + (lp0-lp1)/4000
        float policy_mask = 1.0f;
        std::vector<float> policy_target;
        std::array<float, 32> priv_global{};
        bool has_priv_global = true;
        nlohmann::json tensor_json;
    };

    auto extract_priv_global = [&](const ygo_ai::PrivilegedDuelState& pst, uint8_t p) -> std::array<float, 32> {
        std::array<float, 32> pg{};
        const uint8_t opp = static_cast<uint8_t>(1U - (p & 1U));
        auto lookup_ir = [&](const ygo_ai::PrivilegedCardInfo& c) -> const ygo_ai::CardIR* {
            if (!ir_loaded) return nullptr;
            if (const auto* ir = ir_db.Find(c.code)) return ir;
            if (c.alias != 0) return ir_db.Find(c.alias);
            return nullptr;
        };
        auto match_code = [](const ygo_ai::PrivilegedCardInfo& c, uint32_t target) -> bool {
            return c.code == target || c.alias == target;
        };
        auto is_other_ht = [&](const ygo_ai::PrivilegedCardInfo& c, const ygo_ai::CardIR* ir) -> bool {
            if (match_code(c, 14558127U) || match_code(c, 23434538U) ||
                match_code(c, 10045474U) || match_code(c, 27204311U) || match_code(c, 97268402U)) {
                return false;
            }
            if (match_code(c, 73642296U) || match_code(c, 59438930U) || match_code(c, 94145021U)) {
                return true;
            }
            return ir && ir->is_handtrap;
        };
        auto is_any_ht = [&](const ygo_ai::PrivilegedCardInfo& c, const ygo_ai::CardIR* ir) -> bool {
            if (match_code(c, 14558127U) || match_code(c, 23434538U) ||
                match_code(c, 10045474U) || match_code(c, 27204311U) || match_code(c, 97268402U) ||
                match_code(c, 73642296U) || match_code(c, 59438930U) || match_code(c, 94145021U)) {
                return true;
            }
            return ir && ir->is_handtrap;
        };
        auto has_destroy_tag = [](const ygo_ai::CardIR* ir) -> bool {
            return ir && (ir->HasCategory("DESTROY") || ir->HasOpAction("DESTROY"));
        };
        auto has_negate_tag = [](const ygo_ai::CardIR* ir) -> bool {
            return ir && (ir->HasCategory("NEGATE") || ir->HasCategory("DISABLE") ||
                          ir->HasOpAction("NEGATE_ACTIVATION") || ir->HasOpAction("NEGATE_EFFECT"));
        };
        auto has_banish_tag = [](const ygo_ai::CardIR* ir) -> bool {
            return ir && (ir->HasCategory("REMOVE") || ir->HasCategory("BANISH") || ir->HasOpAction("REMOVE"));
        };

        // 1. Opponent true hand composition (12 dims: [0..11])
        int opp_h_mon = 0, opp_h_spl = 0, opp_h_trp = 0;
        int opp_h_ash = 0, opp_h_maxxc = 0, opp_h_imperm = 0, opp_h_nib = 0, opp_h_veiler = 0, opp_h_other_ht = 0;
        int32_t opp_h_max_atk = 0;
        bool opp_h_high_lv = false;
        bool opp_h_can_ss = false;
        float opp_hidden_val = 0.0f;

        for (const auto& c : pst.hand[opp]) {
            const auto* ir = lookup_ir(c);
            if (c.is_monster) ++opp_h_mon;
            if (c.is_spell) ++opp_h_spl;
            if (c.is_trap) ++opp_h_trp;
            const bool any_ht = is_any_ht(c, ir);
            if (match_code(c, 14558127U)) ++opp_h_ash;
            else if (match_code(c, 23434538U)) ++opp_h_maxxc;
            else if (match_code(c, 10045474U)) ++opp_h_imperm;
            else if (match_code(c, 27204311U)) ++opp_h_nib;
            else if (match_code(c, 97268402U)) ++opp_h_veiler;
            else if (is_other_ht(c, ir)) ++opp_h_other_ht;

            bool c_can_ss = false;
            if (c.is_monster) {
                if (c.atk > opp_h_max_atk) opp_h_max_atk = c.atk;
                const uint32_t lv = (c.level & 0xFFU);
                if (lv >= 5U) opp_h_high_lv = true;
                if (ir && (ir->HasCategory("SPECIAL_SUMMON") || ir->HasOpAction("SPECIAL_SUMMON"))) {
                    c_can_ss = true;
                    opp_h_can_ss = true;
                }
            }
            if (any_ht) {
                opp_hidden_val += 1.5f;
            } else if (c.is_monster && (c_can_ss || (c.level & 0xFFU) >= 5U)) {
                opp_hidden_val += 1.0f;
            } else if (c.is_monster) {
                opp_hidden_val += 0.7f;
            } else {
                opp_hidden_val += 0.8f;
            }
        }
        const int opp_h_ht_total = opp_h_ash + opp_h_maxxc + opp_h_imperm + opp_h_nib + opp_h_veiler + opp_h_other_ht;
        pg[0] = std::clamp(static_cast<float>(opp_h_mon) / 6.0f, 0.0f, 3.0f);
        pg[1] = std::clamp(static_cast<float>(opp_h_spl) / 6.0f, 0.0f, 3.0f);
        pg[2] = std::clamp(static_cast<float>(opp_h_trp) / 6.0f, 0.0f, 3.0f);
        pg[3] = std::clamp(static_cast<float>(opp_h_ash) / 3.0f, 0.0f, 2.0f);
        pg[4] = std::clamp(static_cast<float>(opp_h_maxxc) / 3.0f, 0.0f, 2.0f);
        pg[5] = std::clamp(static_cast<float>(opp_h_imperm) / 3.0f, 0.0f, 2.0f);
        pg[6] = std::clamp(static_cast<float>(opp_h_nib) / 3.0f, 0.0f, 2.0f);
        pg[7] = std::clamp(static_cast<float>(opp_h_veiler) / 3.0f, 0.0f, 2.0f);
        pg[8] = std::clamp(static_cast<float>(opp_h_other_ht) / 3.0f, 0.0f, 3.0f);
        pg[9] = std::clamp(static_cast<float>(opp_h_ht_total) / 4.0f, 0.0f, 2.0f);
        pg[10] = std::clamp(static_cast<float>(std::max<int32_t>(0, opp_h_max_atk)) / 4000.0f, 0.0f, 3.0f);
        pg[11] = (opp_h_high_lv ? 0.5f : 0.0f) + (opp_h_can_ss ? 0.5f : 0.0f);

        // 2. Opponent true facedown & backrow composition (8 dims: [12..19])
        int opp_fd_mon = 0, opp_fd_qp = 0, opp_fd_ntrap = 0, opp_fd_ctrap = 0, opp_fd_cont = 0;
        int opp_fd_dest = 0, opp_fd_neg = 0, opp_fd_ban = 0;
        for (const auto& c : pst.mzone[opp]) {
            if (!c.is_facedown) continue;
            ++opp_fd_mon;
            opp_hidden_val += 0.6f;
            const auto* ir = lookup_ir(c);
            if (has_destroy_tag(ir)) { ++opp_fd_dest; opp_hidden_val += 0.3f; }
            if (has_negate_tag(ir)) { ++opp_fd_neg; opp_hidden_val += 0.4f; }
            if (has_banish_tag(ir)) { ++opp_fd_ban; opp_hidden_val += 0.3f; }
        }
        for (const auto& c : pst.szone[opp]) {
            if (!c.is_facedown) continue;
            const bool is_qp = (c.is_spell && c.is_quickplay);
            const bool is_ct = (c.is_trap && c.is_counter);
            const bool is_cont = ((c.is_spell || c.is_trap) && c.is_continuous);
            const bool is_nt = (c.is_trap && !c.is_continuous && !c.is_counter);
            if (is_qp) ++opp_fd_qp;
            if (is_nt) ++opp_fd_ntrap;
            if (is_ct) ++opp_fd_ctrap;
            if (is_cont) ++opp_fd_cont;
            opp_hidden_val += (is_ct || is_qp || is_nt) ? 1.2f : 0.8f;
            const auto* ir = lookup_ir(c);
            if (has_destroy_tag(ir)) { ++opp_fd_dest; opp_hidden_val += 0.4f; }
            if (has_negate_tag(ir)) { ++opp_fd_neg; opp_hidden_val += 0.5f; }
            if (has_banish_tag(ir)) { ++opp_fd_ban; opp_hidden_val += 0.4f; }
        }
        pg[12] = std::clamp(static_cast<float>(opp_fd_mon) / 5.0f, 0.0f, 2.0f);
        pg[13] = std::clamp(static_cast<float>(opp_fd_qp) / 5.0f, 0.0f, 2.0f);
        pg[14] = std::clamp(static_cast<float>(opp_fd_ntrap) / 5.0f, 0.0f, 2.0f);
        pg[15] = std::clamp(static_cast<float>(opp_fd_ctrap) / 5.0f, 0.0f, 2.0f);
        pg[16] = std::clamp(static_cast<float>(opp_fd_cont) / 5.0f, 0.0f, 2.0f);
        pg[17] = std::clamp(static_cast<float>(opp_fd_dest) / 5.0f, 0.0f, 2.0f);
        pg[18] = std::clamp(static_cast<float>(opp_fd_neg) / 5.0f, 0.0f, 2.0f);
        pg[19] = std::clamp(static_cast<float>(opp_fd_ban) / 5.0f, 0.0f, 2.0f);

        // 3. Both main deck & extra deck remaining composition (8 dims: [20..27])
        auto deck_ratios = [&](const std::vector<ygo_ai::PrivilegedCardInfo>& deck, float& mon_r, float& st_r, float& ht_r) {
            if (deck.empty()) {
                mon_r = st_r = ht_r = 0.0f;
                return;
            }
            int mon = 0, st = 0, ht = 0;
            for (const auto& c : deck) {
                const auto* ir = lookup_ir(c);
                if (c.is_monster) ++mon;
                if (c.is_spell || c.is_trap) ++st;
                if (is_any_ht(c, ir)) ++ht;
            }
            const float inv = 1.0f / static_cast<float>(deck.size());
            mon_r = std::clamp(static_cast<float>(mon) * inv, 0.0f, 1.0f);
            st_r = std::clamp(static_cast<float>(st) * inv, 0.0f, 1.0f);
            ht_r = std::clamp(static_cast<float>(ht) * inv, 0.0f, 1.0f);
        };
        deck_ratios(pst.main_deck[p], pg[20], pg[21], pg[22]);
        deck_ratios(pst.main_deck[opp], pg[23], pg[24], pg[25]);
        pg[26] = std::clamp(static_cast<float>(pst.extra_deck[p].size()) / 15.0f, 0.0f, 1.5f);
        pg[27] = std::clamp(static_cast<float>(pst.extra_deck[opp].size()) / 15.0f, 0.0f, 1.5f);

        // 4. True resource differentials (4 dims: [28..31])
        const int32_t my_res_cnt = static_cast<int32_t>(pst.hand[p].size() + pst.mzone[p].size() + pst.szone[p].size());
        const int32_t opp_res_cnt = static_cast<int32_t>(pst.hand[opp].size() + pst.mzone[opp].size() + pst.szone[opp].size());
        pg[28] = std::clamp(opp_hidden_val / 8.0f, 0.0f, 3.0f);
        pg[29] = std::clamp(static_cast<float>(my_res_cnt - opp_res_cnt) / 10.0f, -3.0f, 3.0f);
        pg[30] = std::clamp(static_cast<float>(pst.lp[p] - pst.lp[opp]) / 8000.0f, -3.0f, 3.0f);
        const float turn_sign = (pst.turn_player == p) ? 0.5f : -0.5f;
        const float order_bonus = (pst.turn_count <= 1U) ? 0.25f : ((pst.turn_count == 2U) ? -0.10f : 0.0f);
        const float phase_bonus = pst.is_main_phase ? 0.25f : (pst.is_battle_phase ? -0.25f : 0.0f);
        pg[31] = std::clamp(turn_sign + order_bonus + phase_bonus, -1.0f, 1.0f);

        for (float& v : pg) {
            if (!std::isfinite(v)) v = 0.0f;
        }
        return pg;
    };

    const ygo_ai::DeckData base_deck_a = (match_format == "bo3" && enable_side) ? ygo_ai::LoadYdkDeck(deck0) : ygo_ai::DeckData{};
    const ygo_ai::DeckData base_deck_b = (match_format == "bo3" && enable_side) ? ygo_ai::LoadYdkDeck(deck1) : ygo_ai::DeckData{};
    bool fatal_abort = false;
    std::string fatal_abort_msg;

    auto run_one = [&](uint64_t seed,
                       bool swapped,
                       const ygo_ai::DeckData* deck_a_ovr,
                       const ygo_ai::DeckData* deck_b_ovr,
                       int match_idx,
                       int game_idx,
                       int side_swaps_a,
                       int side_swaps_b) -> int {
        ygo_ai::DuelConfig cfg;
        cfg.cdb_path = cdb_path;
        cfg.overlay_cdbs = diy_res.overlay_cdbs;
        cfg.script_dir = "third_party/ygopro-scripts";
        cfg.extra_script_dir = extra_script_dir;
        cfg.extra_script_dirs = diy_res.extra_script_dirs;
        cfg.deck0_path = swapped ? deck1 : deck0;
        cfg.deck1_path = swapped ? deck0 : deck1;
        cfg.max_turns = max_turns;
        cfg.shuffle_decks_on_start = shuffle_decks_on_start;
        const ygo_ai::DeckData* seat0_ovr = swapped ? deck_b_ovr : deck_a_ovr;
        const ygo_ai::DeckData* seat1_ovr = swapped ? deck_a_ovr : deck_b_ovr;
        if (seat0_ovr && !seat0_ovr->main.empty()) {
            cfg.use_deck0_override = true;
            cfg.deck0_override = *seat0_ovr;
        }
        if (seat1_ovr && !seat1_ovr->main.empty()) {
            cfg.use_deck1_override = true;
            cfg.deck1_override = *seat1_ovr;
        }
        // Every duel receives its own distinct 64-bit seed (never reused across paired games).
        cfg.seed = seed;
        cfg.record_actions = need_record;
        cfg.eval_belief = eval_belief;

        std::vector<PendingSample> match_samples;
        ygo_ai::IDecisionAgent* seat_agents[2] = {nullptr, nullptr};
        if (dataset_ofs.is_open()) {
            match_samples.reserve(160);
            cfg.on_decision_priv = [&](const ygo_ai::DecisionContext& ctx, uint32_t chosen_idx, intptr_t pduel) {
                if (ctx.legal_actions.empty()) {
                    return;
                }
                PendingSample ps;
                ps.player = static_cast<uint8_t>(ctx.player & 1U);
                ps.turn_count = ctx.state.turn_count;
                ps.action_idx = chosen_idx;
                if (auto* ns = dynamic_cast<ygo_ai::NeuralSearchAgent*>(seat_agents[ps.player])) {
                    ps.policy_mask = ns->LastPolicyMask();
                    ps.policy_target = ns->LastPolicyTarget();
                } else {
                    ps.policy_mask = 1.0f;
                    ps.policy_target.clear();
                }
                const auto& chosen_act = ctx.legal_actions[std::min<size_t>(chosen_idx, ctx.legal_actions.size() - 1)];
                const bool is_act_cat = (chosen_act.category == "activate" || chosen_act.category == "chain");
                ps.chosen_card_code = is_act_cat ? (chosen_act.card_code & 0x7FFFFFFFU) : 0U;
                if (is_act_cat && ps.chosen_card_code != 0 && ir_loaded) {
                    if (const auto* ir = ir_db.Find(ps.chosen_card_code)) {
                        ps.chosen_is_public_ht = ir->is_handtrap;
                    }
                }
                int32_t c_p0 = 0, c_p1 = 0;
                for (const auto& fc : ctx.state.field_cards) {
                    if (fc.location == LOCATION_HAND || fc.location == LOCATION_MZONE || fc.location == LOCATION_SZONE) {
                        if ((fc.controller & 1U) == 0) ++c_p0; else ++c_p1;
                    }
                }
                ps.res_score_p0 = static_cast<float>(c_p0 - c_p1) +
                                  static_cast<float>(ctx.state.lp[0] - ctx.state.lp[1]) / 4000.0f;
                // M19.2: TRAINING-ONLY privileged global vector (never touches ctx.state or TensorEncoder).
                const ygo_ai::PrivilegedDuelState priv_st = ygo_ai::ExportPrivilegedState(pduel);
                ps.priv_global = extract_priv_global(priv_st, ps.player);
                ps.has_priv_global = true;
                ps.tensor_json = tensor_encoder.Encode(ctx, ctx.belief).ToJson();
                match_samples.push_back(std::move(ps));
            };
        }

        const std::string& seat0_kind = swapped ? p1_kind : p0_kind;
        const std::string& seat1_kind = swapped ? p0_kind : p1_kind;
        const auto& seat0_model = swapped ? p1_model : p0_model;
        const auto& seat1_model = swapped ? p0_model : p1_model;
        const uint32_t swap_salt = swapped ? 0x9E3779B9U : 0U;
        const uint32_t seed32 = static_cast<uint32_t>(seed ^ (seed >> 32));

        auto p0 = CreateAgent(seat0_kind, ir_loaded ? &ir_db : nullptr, seed32 ^ 0xA5A5A5A5U ^ swap_salt, "p0", rollout_k, stdio_tensor, seat0_model, nn_temp, search_dets, search_budget, search_max_ms, root_search_mode, pcr_full_prob, pcr_fast_temp, gumbel_m, gumbel_c_visit, gumbel_c_scale);
        auto p1 = CreateAgent(seat1_kind, ir_loaded ? &ir_db : nullptr, seed32 ^ 0x5A5A5A5AU ^ swap_salt, "p1", rollout_k, stdio_tensor, seat1_model, nn_temp, search_dets, search_budget, search_max_ms, root_search_mode, pcr_full_prob, pcr_fast_temp, gumbel_m, gumbel_c_visit, gumbel_c_scale);
        seat_agents[0] = p0.get();
        seat_agents[1] = p1.get();

        ygo_ai::DuelRunner runner(cfg);
        ygo_ai::DuelResult r;
        try {
            r = runner.RunMatch(*p0, *p1, ir_loaded ? &ir_db : nullptr);
        } catch (const std::exception& e) {
            fatal_abort = true;
            fatal_abort_msg = e.what();
            std::cerr << "[ygo-duel-ai] Match aborted cleanly: " << e.what() << "\n";
            return 2;
        }

        uint64_t game_loop_breaks_a = 0;
        uint64_t game_loop_breaks_b = 0;
        auto accumulate_agent_stats = [&](ygo_ai::IDecisionAgent* agent, bool is_agent_a) {
            uint64_t& lb_dst = is_agent_a ? game_loop_breaks_a : game_loop_breaks_b;
            if (auto* rs = dynamic_cast<ygo_ai::RolloutSearchAgent*>(agent)) {
                total_search_calls += rs->SearchCalls();
                total_rollouts += rs->RolloutsRun();
                total_search_ms += rs->TotalSearchMs();
            }
            if (auto* ns = dynamic_cast<ygo_ai::NeuralSearchAgent*>(agent)) {
                total_search_calls += ns->SearchCalls();
                total_leaf_evals += ns->LeafEvals();
                total_puct_sims += ns->PuctSims();
                total_search_ms += ns->TotalSearchMs();
                total_inferences += ns->InferencesRun();
                total_infer_ms += ns->TotalInferMs();
                total_loop_breaks += ns->LoopBreaks();
                total_tt_hits += ns->TTHits();
                total_folded_actions += ns->FoldedActions();
                total_elided_searches += ns->ElidedSearches();
                total_pcr_full_steps += ns->PcrFullSteps();
                total_pcr_fast_steps += ns->PcrFastSteps();
                total_full_step_timeouts += ns->FullStepTimeouts();
                lb_dst += ns->LoopBreaks();
            }
            if (auto* oa = dynamic_cast<ygo_ai::OnnxPolicyValueAgent*>(agent)) {
                total_inferences += oa->InferencesRun();
                total_infer_ms += oa->TotalInferMs();
                total_loop_breaks += oa->LoopBreaks();
                lb_dst += oa->LoopBreaks();
            }
        };
        accumulate_agent_stats(p0.get(), !swapped);
        accumulate_agent_stats(p1.get(), swapped);

        if (dataset_ofs.is_open() && (r.winner == 0 || r.winner == 1) && !match_samples.empty()) {
            const std::string match_key = std::to_string(seed) + ":" + (swapped ? "1" : "0") + ":" +
                                          p0_kind + ":" + p1_kind + ":" + deck0 + ":" + deck1;
            uint64_t match_id = 14695981039346656037ULL;
            for (unsigned char ch : match_key) {
                match_id ^= static_cast<uint64_t>(ch);
                match_id *= 1099511628211ULL;
            }
            const size_t total_steps = match_samples.size();
            for (size_t t = 0; t < total_steps; ++t) {
                const auto& s = match_samples[t];
                const double r_final = (static_cast<int>(s.player) == r.winner) ? 1.0 : -1.0;
                const double z = r_final * std::pow(gamma, static_cast<double>(total_steps - 1 - t));

                // Post-hoc auxiliary head labels (strictly training-loss targets, NEVER fed as inputs)
                const uint8_t opp = static_cast<uint8_t>(1U - (s.player & 1U));
                float aux_opp_ht = 0.0f;
                const size_t ht_end = std::min(total_steps, t + 9);
                for (size_t k = t + 1; k < ht_end; ++k) {
                    if (match_samples[k].turn_count != s.turn_count) {
                        break;
                    }
                    if (match_samples[k].player == opp && match_samples[k].chosen_is_public_ht) {
                        aux_opp_ht = 1.0f;
                        break;
                    }
                }
                const float cur_res = (s.player == 0) ? s.res_score_p0 : -s.res_score_p0;
                size_t fut_idx = total_steps - 1;
                const uint32_t target_turn = s.turn_count + 2;
                for (size_t k = t + 1; k < total_steps; ++k) {
                    if (match_samples[k].turn_count >= target_turn) {
                        fut_idx = k;
                        break;
                    }
                }
                const float fut_res = (s.player == 0) ? match_samples[fut_idx].res_score_p0
                                                      : -match_samples[fut_idx].res_score_p0;
                const float raw_delta = (fut_res - cur_res) / 10.0f;
                const float aux_res_delta = std::clamp(raw_delta, -2.0f, 2.0f);
                const float aux_res_valid = (fut_idx > t) ? 1.0f : 0.0f;

                nlohmann::json row = {
                    {"match_id", match_id},
                    {"player", s.player},
                    {"step", t},
                    {"total_steps", total_steps},
                    {"z", std::round(z * 1000000.0) / 1000000.0},
                    {"aux_opp_handtrap", aux_opp_ht},
                    {"aux_opp_ht_valid", 1.0f},
                    {"aux_resource_delta", std::round(static_cast<double>(aux_res_delta) * 10000.0) / 10000.0},
                    {"aux_res_valid", aux_res_valid},
                    {"policy_mask", s.policy_mask},
                    {"policy_target", s.policy_target},
                    {"action_idx", s.action_idx},
                    {"global", s.tensor_json["global"]},
                    {"entities", s.tensor_json["entities"]},
                    {"actions", s.tensor_json["actions"]},
                    {"history", s.tensor_json["history"]},
                    {"entity_card_ids", s.tensor_json["entity_card_ids"]},
                    {"action_card_ids", s.tensor_json["action_card_ids"]}
                };
                if (s.has_priv_global) {
                    nlohmann::json pg_json = nlohmann::json::array();
                    for (float v : s.priv_global) {
                        const double d = std::isfinite(v) ? static_cast<double>(v) : 0.0;
                        pg_json.push_back(std::round(d * 10000.0) / 10000.0);
                    }
                    row["priv_global"] = std::move(pg_json);
                }
                dataset_ofs << row.dump() << "\n";
            }
            ++dataset_matches_written;
            dataset_samples_written += static_cast<uint64_t>(total_steps);
        }

        int winner_agent = -1;
        ++total_games;
        if (r.winner == 0) {
            ++wins_seat[0];
            if (swapped) {
                ++agent_b_wins;
                winner_agent = 1;
            } else {
                ++agent_a_wins;
                winner_agent = 0;
            }
        } else if (r.winner == 1) {
            ++wins_seat[1];
            if (swapped) {
                ++agent_a_wins;
                winner_agent = 0;
            } else {
                ++agent_b_wins;
                winner_agent = 1;
            }
        } else {
            ++wins_seat[2];
        }
        const bool is_going_first_a = !swapped;
        if (is_going_first_a) {
            ++going_first_games_a;
            if (winner_agent == 0) ++going_first_wins_a;
        } else {
            ++going_second_games_a;
            if (winner_agent == 0) ++going_second_wins_a;
        }
        if (r.stall_timeout) {
            ++stall_timeout_count;
        }

        std::string saved_replay_file;
        if (!dump_replay_dir.empty() && !r.recorded_actions.empty()) {
            std::ostringstream rf;
            rf << "m" << match_idx << "_g" << game_idx << "_s" << std::hex << cfg.seed << std::dec << ".yrp3d";
            const std::filesystem::path rp = std::filesystem::path(dump_replay_dir) / rf.str();
            const std::string p0_nm = seat0_kind;
            const std::string p1_nm = seat1_kind;
            if (WriteYrp3dFromDuelResult(rp, cfg.seed, cfg, r, p0_nm, p1_nm)) {
                saved_replay_file = rp.generic_string();
            }
        }

        game_records.push_back({
            {"match_idx", match_idx},
            {"game_idx", game_idx},
            {"seed", cfg.seed},
            {"first_agent", swapped ? 1 : 0},
            {"is_going_first", is_going_first_a},
            {"winner_agent", winner_agent},
            {"turns", r.turns},
            {"decisions", r.decisions},
            {"stall_timeout", r.stall_timeout},
            {"opening_hand_p0", r.opening_hand_p0},
            {"replay_file", saved_replay_file},
            {"t1_finish", r.turns <= 1},
            {"t2_finish", r.turns <= 2},
            {"side_swaps_a", side_swaps_a},
            {"side_swaps_b", side_swaps_b},
            {"script_errors", r.script_errors},
            {"retry_count", r.retry_count},
            {"fog_of_war_violations", r.fog_of_war_violations},
            {"loop_breaks", game_loop_breaks_a + game_loop_breaks_b},
            {"loop_breaks_a", game_loop_breaks_a},
            {"loop_breaks_b", game_loop_breaks_b}
        });

        total_turns += r.turns;
        total_decisions += r.decisions;
        total_retries += r.retry_count;
        if (r.script_errors > 0 && first_script_error_match.empty()) {
            first_script_error_match = {
                {"deck0", cfg.deck0_path},
                {"deck1", cfg.deck1_path},
                {"seed", seed}
            };
        }
        total_script_errors += r.script_errors;
        total_fow_violations += r.fog_of_war_violations;
        total_chain_windows += r.chain_windows;
        if (eval_belief) {
            belief_stats.Merge(r.belief_eval);
        }
        if (!r.last_retry_msg.empty()) {
            last_retry_msg = r.last_retry_msg;
        }
        if (!has_sample && r.has_sample_state) {
            sample_state = r.sample_state;
            has_sample = true;
            if (r.has_sample_context) {
                sample_context = r.sample_context;
                belief.Reset(0);
                belief.ObserveState(r.sample_state);
                for (const auto& evt : r.timing_events) {
                    belief.ObserveTimingWindow(evt);
                }
                sample_belief = belief.GetSnapshot();
                has_belief_sample = true;
            }
        }
        if (stdio_mode) {
            nlohmann::json end_msg = {
                {"protocol", "ygo_ai_v1"},
                {"type", "match_end"},
                {"result", {
                    {"winner", r.winner},
                    {"swapped", swapped},
                    {"turns", r.turns},
                    {"decisions", r.decisions},
                    {"retry_count", r.retry_count},
                    {"script_errors", r.script_errors},
                    {"fog_of_war_violations", r.fog_of_war_violations}
                }}
            };
            std::cout << end_msg.dump() << "\n" << std::flush;
        }
        return winner_agent;
    };

    const auto t0 = std::chrono::steady_clock::now();
    if (match_format == "bo1") {
        for (int m = 0; m < matches; ++m) {
            const uint64_t seed_g1 = MixSeed64(base_seed, static_cast<uint64_t>(m) * 2ULL);
            run_one(seed_g1, false, nullptr, nullptr, m, 0, 0, 0);
            if (swap_seats) {
                if (fatal_abort) break;
                const uint64_t seed_g2 = MixSeed64(base_seed, static_cast<uint64_t>(m) * 2ULL + 1ULL);
                run_one(seed_g2, true, nullptr, nullptr, m, 1, 0, 0);
            }
            if (fatal_abort) break;
        }
        agent_a_match_wins = agent_a_wins;
        agent_b_match_wins = agent_b_wins;
        match_draws = wins_seat[2];
    } else {
        int match_counter = 0;
        const int rps_loops = swap_seats ? 2 : 1;
        for (int m = 0; m < matches; ++m) {
            const uint64_t mseed = MixSeed64(base_seed, 0x100000ULL + static_cast<uint64_t>(m));
            for (int rf = 0; rf < rps_loops; ++rf) {
                int games_won_a = 0;
                int games_won_b = 0;
                bool a_wins_rps = (((mseed ^ 0x517CC1B7ULL) & 1ULL) == 0ULL);
                if (rf == 1) a_wins_rps = !a_wins_rps;
                bool a_first = a_wins_rps ? !p0_prefer_second : p1_prefer_second;
                ygo_ai::DeckData cur_a;
                ygo_ai::DeckData cur_b;
                for (int g = 0; g < 5 && games_won_a < 2 && games_won_b < 2; ++g) {
                    int swaps_a = 0;
                    int swaps_b = 0;
                    const ygo_ai::DeckData* ovr_a = nullptr;
                    const ygo_ai::DeckData* ovr_b = nullptr;
                    if (g >= 1 && enable_side) {
                        swaps_a = ygo_ai::ApplySideDeckSwap(base_deck_a, cur_a, a_first, cdb_path, ir_loaded ? &ir_db : nullptr);
                        swaps_b = ygo_ai::ApplySideDeckSwap(base_deck_b, cur_b, !a_first, cdb_path, ir_loaded ? &ir_db : nullptr);
                        if (!cur_a.main.empty()) ovr_a = &cur_a;
                        if (!cur_b.main.empty()) ovr_b = &cur_b;
                    }
                    const uint64_t game_seed = MixSeed64(mseed, static_cast<uint64_t>(rf * 8 + g + 1));
                    const int w = run_one(game_seed, !a_first, ovr_a, ovr_b, match_counter, g, swaps_a, swaps_b);
                    if (fatal_abort) break;
                    if (w == 0) {
                        ++games_won_a;
                        // Loser (Agent B) chooses turn order for next game
                        a_first = p1_prefer_second;
                    } else if (w == 1) {
                        ++games_won_b;
                        // Loser (Agent A) chooses turn order for next game
                        a_first = !p0_prefer_second;
                    }
                }
                if (fatal_abort) break;
                if (games_won_a >= 2 || games_won_a > games_won_b) {
                    ++agent_a_match_wins;
                } else if (games_won_b >= 2 || games_won_b > games_won_a) {
                    ++agent_b_match_wins;
                } else {
                    ++match_draws;
                }
                ++match_counter;
            }
            if (fatal_abort) break;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (fatal_abort) {
        if (dataset_ofs.is_open()) {
            dataset_ofs.flush();
        }
        return 2;
    }
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    const int total_matches = agent_a_match_wins + agent_b_match_wins + match_draws;

    nlohmann::json out = {
        {"match_format", match_format},
        {"matches", matches},
        {"swap_seats", swap_seats},
        {"pairs", swap_seats ? matches : 0},
        {"total_games", total_games},
        {"p0_agent", p0_kind},
        {"p1_agent", p1_kind},
        {"deck0", deck0},
        {"deck1", deck1},
        {"wins_p0", wins_seat[0]},
        {"wins_p1", wins_seat[1]},
        {"draws_or_unresolved", wins_seat[2]},
        {"p0_first_turn_win_rate", total_games > 0 ? static_cast<double>(wins_seat[0]) / total_games : 0.0},
        {"agent_a_wins", agent_a_wins},
        {"agent_b_wins", agent_b_wins},
        {"agent_a_win_rate", total_games > 0 ? static_cast<double>(agent_a_wins) / total_games : 0.0},
        {"agent_b_win_rate", total_games > 0 ? static_cast<double>(agent_b_wins) / total_games : 0.0},
        {"going_first_wins_a", going_first_wins_a},
        {"going_first_games_a", going_first_games_a},
        {"going_first_win_rate_a", going_first_games_a > 0 ? static_cast<double>(going_first_wins_a) / going_first_games_a : 0.0},
        {"going_second_wins_a", going_second_wins_a},
        {"going_second_games_a", going_second_games_a},
        {"going_second_win_rate_a", going_second_games_a > 0 ? static_cast<double>(going_second_wins_a) / going_second_games_a : 0.0},
        {"stall_timeout_count", stall_timeout_count},
        {"stall_timeout_rate", total_games > 0 ? static_cast<double>(stall_timeout_count) / total_games : 0.0},
        {"shuffle_decks_on_start", shuffle_decks_on_start},
        {"max_turns", max_turns},
        {"agent_a_match_wins", agent_a_match_wins},
        {"agent_b_match_wins", agent_b_match_wins},
        {"match_draws", match_draws},
        {"agent_a_match_win_rate", total_matches > 0 ? static_cast<double>(agent_a_match_wins) / total_matches : 0.0},
        {"game_records", std::move(game_records)},
        {"avg_turns", total_games > 0 ? static_cast<double>(total_turns) / total_games : 0.0},
        {"avg_decisions", total_games > 0 ? static_cast<double>(total_decisions) / total_games : 0.0},
        {"elapsed_ms", elapsed_ms},
        {"retry_count", total_retries},
        {"last_retry_msg", last_retry_msg},
        {"script_errors", total_script_errors},
        {"first_script_error_match", first_script_error_match},
        {"fog_of_war_violations", total_fow_violations},
        {"chain_windows", total_chain_windows},
        {"ir_loaded", ir_loaded},
        {"ir_count", ir_db.Size()},
        {"ir_load_ms", ir_load_ms}
    };

    if (need_record) {
        out["rollout_k"] = rollout_k;
        out["search_dets"] = search_dets;
        out["search_calls"] = total_search_calls;
        out["rollouts_run"] = total_rollouts;
        out["leaf_evals"] = total_leaf_evals;
        out["puct_sims"] = total_puct_sims;
        const uint64_t non_elided = (total_search_calls > total_elided_searches)
                                        ? (total_search_calls - total_elided_searches)
                                        : 0ULL;
        out["avg_puct_sims"] = non_elided > 0 ? static_cast<double>(total_puct_sims) / static_cast<double>(non_elided) : 0.0;
        out["avg_puct_sims_all"] = total_search_calls > 0 ? static_cast<double>(total_puct_sims) / static_cast<double>(total_search_calls) : 0.0;
        out["total_search_ms"] = total_search_ms;
        out["tt_hits"] = total_tt_hits;
        out["folded_actions"] = total_folded_actions;
        out["elided_searches"] = total_elided_searches;
        out["root_search_mode"] = root_search_mode;
        out["pcr_full_prob"] = pcr_full_prob;
        out["pcr_full_steps"] = total_pcr_full_steps;
        out["pcr_fast_steps"] = total_pcr_fast_steps;
        out["full_step_avg_sims"] = total_pcr_full_steps > 0
                                        ? static_cast<double>(total_puct_sims) / static_cast<double>(total_pcr_full_steps)
                                        : 0.0;
        out["full_step_timeouts"] = total_full_step_timeouts;
    }

    if (need_p0_onnx || need_p1_onnx) {
        out["infer_backend"] = use_shm_infer ? "shm_gpu" : "local";
        out["nn_temp"] = nn_temp;
        out["inferences_run"] = total_inferences;
        out["total_infer_ms"] = total_infer_ms;
        out["avg_infer_ms"] = total_inferences > 0 ? total_infer_ms / static_cast<double>(total_inferences) : 0.0;
        out["loop_breaks"] = total_loop_breaks;
    }

    if (eval_belief) {
        nlohmann::json per_tag = nlohmann::json::object();
        for (const auto& kv : belief_stats.tag_samples) {
            per_tag[kv.first] = belief_stats.tag_brier_sum[kv.first] / kv.second;
        }
        out["belief_samples"] = belief_stats.samples;
        out["brier_score"] = belief_stats.samples > 0
                                 ? belief_stats.brier_sum / static_cast<double>(belief_stats.samples)
                                 : 0.0;
        out["brier_by_tag"] = std::move(per_tag);
    }

    if (!dump_dataset_path.empty()) {
        dataset_ofs.flush();
        out["dataset_path"] = dump_dataset_path;
        out["dataset_gamma"] = gamma;
        out["dataset_matches_written"] = dataset_matches_written;
        out["dataset_samples_written"] = dataset_samples_written;
        out["dataset_append"] = append_dataset;
    }

    if (dump_encoded_state && has_belief_sample) {
        ygo_ai::SemanticEncoder encoder(ir_loaded ? &ir_db : nullptr);
        out["encoded_state"] = encoder.EncodeDecisionContext(sample_context, &sample_belief);
    } else if (dump_state && has_sample) {
        out["sample_state"] = ygo_ai::ToJson(sample_state);
    }

    if (stdio_mode) {
        std::cerr << out.dump(2) << "\n";
    } else {
        std::cout << out.dump(2) << "\n";
    }
    return (total_fow_violations == 0) ? 0 : 1;
}
