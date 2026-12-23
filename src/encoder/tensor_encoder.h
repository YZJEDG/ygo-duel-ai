#pragma once

#include "belief/belief_engine.h"
#include "bridge/decision_agent.h"
#include "ir/card_ir.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <vector>

namespace ygo_ai {

inline constexpr size_t kGlobalFeatDim = 32;
inline constexpr size_t kEntityFeatDim = 48;
inline constexpr size_t kActionFeatDim = 32;
inline constexpr size_t kMaxEntities = 96;

struct TensorObservation {
    std::array<float, kGlobalFeatDim> global_feats{};
    std::vector<std::array<float, kEntityFeatDim>> entity_feats;
    std::vector<std::array<float, kActionFeatDim>> action_feats;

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
        uint8_t perspective_player) const;

    std::array<float, kActionFeatDim> EncodeAction(
        const DecisionContext& ctx,
        const LegalAction& action) const;

    const CardIRDatabase* ir_db_ = nullptr;
};

} // namespace ygo_ai
