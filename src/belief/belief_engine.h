#pragma once

#include "bridge/decision_agent.h"
#include "bridge/state_exporter.h"
#include "ir/card_ir.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ygo_ai {

struct HandtrapBelief {
    std::string archetype_tag;
    double probability = 0.0;
    uint32_t pass_observations = 0;
    uint32_t no_window_observations = 0;
};

struct ArchetypeProfile {
    float reflect_threat = 0.0f;
    float otk_threat = 0.0f;
    float burn_ftk_threat = 0.0f;
    float heavy_trap_threat = 0.0f;
    float combo_meta_threat = 0.0f;
    float handtrap_density = 0.0f;
};

struct BeliefSnapshot {
    uint8_t perspective_player = 0;
    uint32_t opp_unknown_hand_count = 0;
    uint32_t opp_facedown_field_count = 0;
    uint32_t opp_deck_count = 0;
    uint32_t opp_revealed_unique_cards = 0;
    std::unordered_map<uint32_t, uint32_t> opp_known_card_counts;
    std::vector<HandtrapBelief> handtrap_beliefs;
    ArchetypeProfile archetype_profile{};

    nlohmann::json ToJson() const;
};

class BeliefEngine {
public:
    BeliefEngine(uint8_t perspective_player, const CardIRDatabase* ir_db = nullptr);

    void Reset(uint8_t perspective_player);
    void LoadOpponentPriorDeck(const std::vector<uint32_t>& deck_codes);
    void ObserveState(const FullDuelState& state);
    void ObserveTimingWindow(const TimingWindowEvent& evt);
    void ObserveNoResponseOpportunity(uint32_t my_action_code);
    void ObserveDraw(uint8_t player, uint32_t count);

    BeliefSnapshot GetSnapshot() const;

    static std::string ClassifyHandtrapTag(uint32_t code, const CardIRDatabase* ir_db);

private:
    void InitDefaultPriors();
    HandtrapBelief* FindBelief(const std::string& tag);

    uint8_t perspective_player_ = 0;
    const CardIRDatabase* ir_db_ = nullptr;
    uint32_t opp_unknown_hand_count_ = 0;
    uint32_t opp_facedown_field_count_ = 0;
    uint32_t opp_deck_count_ = 0;
    uint32_t opp_chain_events_ = 0;
    uint32_t opp_summon_windows_ = 0;
    uint32_t opp_battle_events_ = 0;
    uint32_t max_turn_summons_seen_ = 0;
    std::unordered_map<uint32_t, uint32_t> opp_known_card_counts_;
    std::vector<HandtrapBelief> beliefs_;
    std::unordered_map<std::string, double> prior_deck_rate_;
};

} // namespace ygo_ai
