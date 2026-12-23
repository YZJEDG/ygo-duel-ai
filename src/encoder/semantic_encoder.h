#pragma once

#include "belief/belief_engine.h"
#include "bridge/decision_agent.h"
#include "ir/card_ir.h"

#include <nlohmann/json.hpp>

namespace ygo_ai {

class SemanticEncoder {
public:
    explicit SemanticEncoder(const CardIRDatabase* ir_db = nullptr);

    nlohmann::json EncodeDecisionContext(
        const DecisionContext& ctx,
        const BeliefSnapshot* belief = nullptr) const;

private:
    std::string CardName(uint32_t code) const;
    std::vector<std::string> CompactTags(uint32_t code) const;

    const CardIRDatabase* ir_db_ = nullptr;
};

} // namespace ygo_ai
