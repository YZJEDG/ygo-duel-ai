#pragma once

#include "bridge/decision_agent.h"

#include <cstdint>
#include <random>

namespace ygo_ai {

class RandomHeuristicAgent : public IDecisionAgent {
public:
    explicit RandomHeuristicAgent(uint32_t seed = 42);

    uint32_t ChooseActionIndex(const DecisionContext& ctx) override;

private:
    std::mt19937 rng_;
    uint32_t last_turn_ = 0;
    uint32_t actions_this_turn_ = 0;
};

} // namespace ygo_ai
