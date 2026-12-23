#include "belief/belief_engine.h"

#include "common.h"

#include <algorithm>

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
    double total = static_cast<double>(deck_codes.size());
    uint32_t ht_count = 0;
    for (uint32_t code : deck_codes) {
        if (const CardIR* ir = ir_db_->Find(code)) {
            if (ir->is_handtrap) {
                ++ht_count;
            }
        }
    }
    const double base_p = std::clamp(ht_count / std::max(1.0, total), 0.05, 0.90);
    for (auto& b : beliefs_) {
        b.probability = std::clamp(b.probability * 0.5 + base_p * 0.5, 0.02, 0.95);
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
    if (!evt.player_activated && evt.had_optional_chain) {
        for (auto& b : beliefs_) {
            // Mild Bayesian decay on voluntary pass
            b.probability = std::clamp(b.probability * 0.92, 0.01, 0.99);
            ++b.pass_observations;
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
        ir->HasCategory("SPECIAL_SUMMON") || ir->HasCategory("TOGRAVE");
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
