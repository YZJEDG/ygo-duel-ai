#pragma once

#include "bridge/decision_agent.h"
#include "bridge/duel_runner.h"
#include "decision/onnx_pv_agent.h"
#include "encoder/tensor_encoder.h"
#include "ir/card_ir.h"

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace ygo_ai {

struct NeuralSearchConfig {
    uint32_t determinizations = 4; // legacy alias; used if search_budget == 0
    uint32_t search_budget = 12;   // total PUCT simulations per decision
    uint32_t max_candidates = 5;
    uint32_t lookahead_steps = 2;
    uint32_t quiescent_extra_steps = 4;
    float c_puct = 1.25f;
    float counterfactual_weight = 0.25f;
    double max_search_ms = 60.0;
    uint32_t seed = 42;
};

// Fair-view Policy-guided shallow lookahead search evaluated by Value Network leaves.
class NeuralSearchAgent : public IDecisionAgent {
public:
    NeuralSearchAgent(
        std::shared_ptr<const IPolicyValueEvaluator> model,
        const CardIRDatabase* ir_db,
        NeuralSearchConfig cfg = {});

    void BindReplayContext(const DuelConfig* cfg,
                           const std::vector<RecordedAction>* prefix) override;
    uint32_t ChooseActionIndex(const DecisionContext& ctx) override;
    MoveAdvice EvaluateAdvice(const DecisionContext& ctx, uint32_t top_k = 3) const;

    uint64_t SearchCalls() const { return search_calls_; }
    uint64_t LeafEvals() const { return leaf_evals_; }
    uint64_t PuctSims() const { return total_puct_sims_; }
    uint64_t InferencesRun() const { return inferences_run_ + fallback_.InferencesRun(); }
    double TotalInferMs() const { return total_infer_ms_ + fallback_.TotalInferMs(); }
    double TotalSearchMs() const { return total_search_ms_; }
    uint64_t LoopBreaks() const { return loop_breaks_; }
    uint64_t TTHits() const { return tt_hits_; }
    uint64_t FoldedActions() const { return folded_actions_; }
    uint64_t ElidedSearches() const { return elided_searches_; }

    static uint64_t ComputeCanonicalStateHash(const DecisionContext& ctx,
                                              const BeliefSnapshot* belief);

private:
    static constexpr size_t kMaxLeafTTEntries = 16384;

    std::shared_ptr<const IPolicyValueEvaluator> model_;
    const CardIRDatabase* ir_db_ = nullptr;
    TensorEncoder encoder_;
    LoopSuppressor loop_;
    NeuralSearchConfig cfg_;
    OnnxPolicyValueAgent fallback_;
    std::unordered_map<uint64_t, double> leaf_tt_;

    const DuelConfig* bound_cfg_ = nullptr;
    const std::vector<RecordedAction>* bound_prefix_ = nullptr;

    uint64_t search_calls_ = 0;
    uint64_t leaf_evals_ = 0;
    uint64_t total_puct_sims_ = 0;
    uint64_t inferences_run_ = 0;
    double total_infer_ms_ = 0.0;
    double total_search_ms_ = 0.0;
    uint64_t loop_breaks_ = 0;
    uint64_t tt_hits_ = 0;
    uint64_t folded_actions_ = 0;
    uint64_t elided_searches_ = 0;
};

} // namespace ygo_ai
