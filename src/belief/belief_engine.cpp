#include "belief/belief_engine.h"

#include "common.h"

#include <algorithm>
#include <cmath>

namespace ygo_ai {

nlohmann::json BeliefSnapshot::ToJson() const {
    nlohmann::json ht = nlohmann::json::array();
    for (const auto& b : handtrap_beliefs) {
        ht.push_back({
            {"archetype_tag", b.archetype_tag},
            {"probability", b.probability},
            {"pass_observations", b.pass_observations},
            {"no_window_observations", b.no_window_observations}
        });
    }
    return {
        {"perspective_player", perspective_player},
        {"opp_unknown_hand_count", opp_unknown_hand_count},
        {"opp_facedown_field_count", opp_facedown_field_count},
        {"opp_deck_count", opp_deck_count},
        {"opp_revealed_unique_cards", opp_revealed_unique_cards},
        {"handtrap_beliefs", std::move(ht)}
    };
}

std::string BeliefEngine::ClassifyHandtrapTag(uint32_t code, const CardIRDatabase* ir_db) {
    switch (code) {
    case 14558127: return "ASH_BLOSSOM_TYPE";
    case 23434538: return "MAXX_C_TYPE";
    case 10045474:
    case 97268402: return "IMPERM_VEILER_TYPE";
    case 27204311: return "NIBIRU_TYPE";
    case 59438930: return "DESTROY_HANDTRAP_TYPE";
    default: break;
    }
    if (!ir_db || code == 0) {
        return "";
    }
    const CardIR* ir = ir_db->Find(code);
    if (!ir || !ir->is_handtrap) {
        return "";
    }
    if (ir->HasCategory("NEGATE") || ir->HasCategory("DISABLE")) {
        return "IMPERM_VEILER_TYPE";
    }
    if (ir->HasCategory("DRAW")) {
        return "MAXX_C_TYPE";
    }
    if (ir->HasCategory("DESTROY")) {
        return "DESTROY_HANDTRAP_TYPE";
    }
    return "";
}

BeliefEngine::BeliefEngine(uint8_t perspective_player, const CardIRDatabase* ir_db)
    : perspective_player_(perspective_player), ir_db_(ir_db) {
    InitDefaultPriors();
}

void BeliefEngine::InitDefaultPriors() {
    beliefs_ = {
        {"ASH_BLOSSOM_TYPE", 0.35, 0, 0},
        {"MAXX_C_TYPE", 0.30, 0, 0},
        {"IMPERM_VEILER_TYPE", 0.30, 0, 0},
        {"NIBIRU_TYPE", 0.15, 0, 0},
        {"DESTROY_HANDTRAP_TYPE", 0.25, 0, 0}
    };
    prior_deck_rate_ = {
        {"ASH_BLOSSOM_TYPE", 0.075},
        {"MAXX_C_TYPE", 0.075},
        {"IMPERM_VEILER_TYPE", 0.075},
        {"NIBIRU_TYPE", 0.035},
        {"DESTROY_HANDTRAP_TYPE", 0.050}
    };
}

void BeliefEngine::Reset(uint8_t perspective_player) {
    perspective_player_ = perspective_player;
    opp_unknown_hand_count_ = 0;
    opp_facedown_field_count_ = 0;
    opp_deck_count_ = 0;
    opp_known_card_counts_.clear();
    InitDefaultPriors();
}

void BeliefEngine::LoadOpponentPriorDeck(const std::vector<uint32_t>& deck_codes) {
    if (deck_codes.empty() || !ir_db_) {
        return;
    }
    std::unordered_map<std::string, uint32_t> counts;
    for (uint32_t code : deck_codes) {
        const std::string tag = ClassifyHandtrapTag(code, ir_db_);
        if (!tag.empty()) {
            ++counts[tag];
        }
    }
    const double total = static_cast<double>(deck_codes.size());
    for (auto& b : beliefs_) {
        const double rate = static_cast<double>(counts[b.archetype_tag]) / std::max(1.0, total);
        prior_deck_rate_[b.archetype_tag] = std::clamp(rate, 0.0, 0.5);
        b.probability = std::clamp(1.0 - std::pow(1.0 - rate, 5.0), 0.01, 0.95);
    }
}

HandtrapBelief* BeliefEngine::FindBelief(const std::string& tag) {
    for (auto& b : beliefs_) {
        if (b.archetype_tag == tag) {
            return &b;
        }
    }
    return nullptr;
}

void BeliefEngine::ObserveState(const FullDuelState& state) {
    if (state.perspective_player != perspective_player_) {
        return;
    }
    opp_unknown_hand_count_ = 0;
    opp_facedown_field_count_ = 0;
    opp_deck_count_ = state.opp_deck_count;

    std::unordered_map<uint32_t, uint32_t> current_counts;
    for (const auto& c : state.field_cards) {
        if (c.controller == perspective_player_) {
            continue;
        }
        if (c.is_masked) {
            if (c.location == LOCATION_HAND) {
                ++opp_unknown_hand_count_;
            } else if (c.location == LOCATION_MZONE || c.location == LOCATION_SZONE) {
                ++opp_facedown_field_count_;
            }
        } else if (c.code != 0) {
            ++current_counts[c.code];
        }
    }
    for (const auto& kv : current_counts) {
        auto& known = opp_known_card_counts_[kv.first];
        if (kv.second > known) {
            known = kv.second;
        }
    }
}

void BeliefEngine::ObserveTimingWindow(const TimingWindowEvent& evt) {
    if (evt.window_player == perspective_player_) {
        return;
    }
    if (evt.player_activated || !evt.had_optional_chain) {
        return;
    }

    const CardIR* chain_ir = (ir_db_ && evt.last_chain_code != 0)
                                 ? ir_db_->Find(evt.last_chain_code)
                                 : nullptr;

    // 1. ASH_BLOSSOM_TYPE: decay only on search/tohand/draw/spsummon/tograve chains
    if (chain_ir) {
        const bool ash_relevant =
            chain_ir->HasCategory("SEARCH") || chain_ir->HasCategory("TOHAND") ||
            chain_ir->HasCategory("DRAW") || chain_ir->HasCategory("SPECIAL_SUMMON") ||
            chain_ir->HasCategory("TOGRAVE");
        if (ash_relevant) {
            if (HandtrapBelief* ash = FindBelief("ASH_BLOSSOM_TYPE")) {
                ash->probability = std::clamp(ash->probability * 0.85, 0.01, 0.99);
                ++ash->pass_observations;
            }
        }
    }

    // 2. NIBIRU_TYPE: NEVER decay before 5 summons in the turn
    if (evt.turn_summon_count >= 5) {
        if (HandtrapBelief* nib = FindBelief("NIBIRU_TYPE")) {
            nib->probability = std::clamp(nib->probability * 0.55, 0.01, 0.99);
            ++nib->pass_observations;
        }
    }

    // 3. MAXX_C_TYPE: decay on summon window or special-summon chain pass
    if (evt.is_summon_window || (chain_ir && chain_ir->HasCategory("SPECIAL_SUMMON"))) {
        if (HandtrapBelief* mc = FindBelief("MAXX_C_TYPE")) {
            mc->probability = std::clamp(mc->probability * 0.88, 0.01, 0.99);
            ++mc->pass_observations;
        }
    }

    // 4. IMPERM_VEILER_TYPE: decay mildly on summon landing window or active monster chain
    if (evt.is_summon_window || chain_ir != nullptr) {
        if (HandtrapBelief* iv = FindBelief("IMPERM_VEILER_TYPE")) {
            iv->probability = std::clamp(iv->probability * 0.90, 0.01, 0.99);
            ++iv->pass_observations;
        }
    }

    // 5. DESTROY_HANDTRAP_TYPE: decay mildly on destroy / key field effect window
    if (chain_ir && (chain_ir->HasCategory("DESTROY") || chain_ir->HasCategory("SPECIAL_SUMMON"))) {
        if (HandtrapBelief* dh = FindBelief("DESTROY_HANDTRAP_TYPE")) {
            dh->probability = std::clamp(dh->probability * 0.93, 0.01, 0.99);
            ++dh->pass_observations;
        }
    }
}

void BeliefEngine::ObserveNoResponseOpportunity(uint32_t my_action_code) {
    if (!ir_db_ || my_action_code == 0) {
        return;
    }
    const CardIR* ir = ir_db_->Find(my_action_code);
    if (!ir) {
        return;
    }
    const bool triggers_ash =
        ir->HasCategory("SEARCH") || ir->HasCategory("TOHAND") ||
        ir->HasCategory("DRAW") || ir->HasCategory("SPECIAL_SUMMON") ||
        ir->HasCategory("TOGRAVE");
    if (triggers_ash) {
        if (HandtrapBelief* ash = FindBelief("ASH_BLOSSOM_TYPE")) {
            ash->probability = std::clamp(ash->probability * 0.55, 0.01, 0.99);
            ++ash->no_window_observations;
        }
    }
    if (ir->HasCategory("SPECIAL_SUMMON")) {
        if (HandtrapBelief* mc = FindBelief("MAXX_C_TYPE")) {
            mc->probability = std::clamp(mc->probability * 0.70, 0.01, 0.99);
            ++mc->no_window_observations;
        }
    }
}

void BeliefEngine::ObserveDraw(uint8_t player, uint32_t count) {
    if (player == perspective_player_ || count == 0 || opp_deck_count_ == 0) {
        return;
    }
    for (auto& b : beliefs_) {
        const auto it = prior_deck_rate_.find(b.archetype_tag);
        const double rate = (it != prior_deck_rate_.end()) ? it->second : 0.05;
        if (rate <= 0.0) {
            continue;
        }
        const double p_draw = 1.0 - std::pow(1.0 - rate, static_cast<double>(count));
        b.probability = std::clamp(1.0 - (1.0 - b.probability) * (1.0 - p_draw), 0.01, 0.99);
    }
}

BeliefSnapshot BeliefEngine::GetSnapshot() const {
    BeliefSnapshot snap;
    snap.perspective_player = perspective_player_;
    snap.opp_unknown_hand_count = opp_unknown_hand_count_;
    snap.opp_facedown_field_count = opp_facedown_field_count_;
    snap.opp_deck_count = opp_deck_count_;
    snap.opp_revealed_unique_cards = static_cast<uint32_t>(opp_known_card_counts_.size());
    snap.opp_known_card_counts = opp_known_card_counts_;
    snap.handtrap_beliefs = beliefs_;
    std::sort(snap.handtrap_beliefs.begin(), snap.handtrap_beliefs.end(),
              [](const HandtrapBelief& a, const HandtrapBelief& b) {
                  return a.probability > b.probability;
              });
    return snap;
}

} // namespace ygo_ai
