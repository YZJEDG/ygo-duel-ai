#pragma once

#include "belief/belief_engine.h"
#include "bridge/decision_agent.h"
#include "ir/card_ir.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <vector>

namespace ygo_ai {

inline constexpr size_t kGlobalFeatDim = 80;
inline constexpr size_t kEntityFeatDim = 49;
inline constexpr size_t kActionFeatDim = 36;
inline constexpr size_t kHistoryFeatDim = 24;
inline constexpr size_t kMaxEntities = 96;
inline constexpr size_t kMaxHistory = 16;

struct TensorObservation {
    std::array<float, kGlobalFeatDim> global_feats{};
    std::vector<std::array<float, kEntityFeatDim>> entity_feats;
    std::vector<std::array<float, kActionFeatDim>> action_feats;
    std::vector<std::array<float, kHistoryFeatDim>> history_feats;
    // M19.1: FoW-safe public card IDs aligned 1:1 with entity_feats / action_feats (0 if hidden/masked/non-card)
    std::vector<uint32_t> entity_card_ids;
    std::vector<uint32_t> action_card_ids;

    nlohmann::json ToJson() const;
};

class TensorEncoder {
public:
    explicit TensorEncoder(const CardIRDatabase* ir_db = nullptr);

    TensorObservation Encode(
        const DecisionContext& ctx,
        const BeliefSnapshot* belief = nullptr) const;

private:
    std::array<float, kGlobalFeatDim> EncodeGlobal(
        const DecisionContext& ctx,
        const BeliefSnapshot* belief) const;

    std::array<float, kEntityFeatDim> EncodeEntity(
        const CardInstanceState& card,
        uint8_t perspective_player,
        const std::vector<uint32_t> (&used_hopt_codes)[2]) const;

    std::array<float, kActionFeatDim> EncodeAction(
        const DecisionContext& ctx,
        const LegalAction& action) const;

    std::array<float, kHistoryFeatDim> EncodeHistoryEvent(
        const DecisionContext& ctx,
        const PublicHistoryEvent& evt) const;

    const CardIRDatabase* ir_db_ = nullptr;
};

} // namespace ygo_ai
