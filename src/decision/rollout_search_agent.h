#pragma once

#include "bridge/decision_agent.h"
#include "bridge/duel_runner.h"
#include "decision/ir_heuristic_agent.h"
#include "ir/card_ir.h"

#include <cstdint>
#include <vector>

namespace ygo_ai {

struct RolloutSearchConfig {
    uint32_t determinizations = 4;
    uint32_t max_candidates = 4;
    uint32_t max_rollout_turns = 25;
    uint32_t max_rollout_decisions = 120;
    uint32_t max_rollouts_per_match = 640;
    uint32_t seed = 42;
};

class RolloutSearchAgent : public IDecisionAgent {
public:
    RolloutSearchAgent(const CardIRDatabase* ir_db, RolloutSearchConfig cfg = {});

    void BindReplayContext(const DuelConfig* cfg,
                           const std::vector<RecordedAction>* prefix) override;

    uint32_t ChooseActionIndex(const DecisionContext& ctx) override;

    uint64_t SearchCalls() const { return search_calls_; }
    uint64_t RolloutsRun() const { return rollouts_run_; }
    double TotalSearchMs() const { return total_search_ms_; }

private:
    const CardIRDatabase* ir_db_ = nullptr;
    RolloutSearchConfig cfg_;
    IRHeuristicAgent fallback_;
    const DuelConfig* bound_cfg_ = nullptr;
    const std::vector<RecordedAction>* bound_prefix_ = nullptr;
    uint64_t search_calls_ = 0;
    uint64_t rollouts_run_ = 0;
    double total_search_ms_ = 0.0;
};

} // namespace ygo_ai
