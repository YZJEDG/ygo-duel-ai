#pragma once

#include "bridge/decision_agent.h"
#include "ir/card_ir.h"

#include <cstdint>
#include <random>
#include <unordered_map>

namespace ygo_ai {

class IRHeuristicAgent : public IDecisionAgent {
public:
    explicit IRHeuristicAgent(const CardIRDatabase* ir_db = nullptr, uint32_t seed = 42);

    uint32_t ChooseActionIndex(const DecisionContext& ctx) override;

private:
    double ScoreCardValue(uint32_t code) const;
    double ScoreAction(const DecisionContext& ctx, const LegalAction& act) const;

    const CardIRDatabase* ir_db_ = nullptr;
    std::mt19937 rng_;
    uint32_t last_turn_ = 0;
    uint32_t actions_this_turn_ = 0;
    std::unordered_map<uint32_t, uint32_t> activations_this_turn_;
};

} // namespace ygo_ai
