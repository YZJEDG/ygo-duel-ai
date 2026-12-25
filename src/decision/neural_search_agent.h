#pragma once

#include "bridge/decision_agent.h"
#include "bridge/duel_runner.h"
#include "decision/onnx_pv_agent.h"
#include "encoder/tensor_encoder.h"
#include "ir/card_ir.h"

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace ygo_ai {

struct NeuralSearchConfig {
    uint32_t determinizations = 4; // legacy alias; used if search_budget == 0
    uint32_t search_budget = 12;   // total PUCT/Gumbel simulations per decision
    uint32_t max_candidates = 5;
    uint32_t lookahead_steps = 2;
    uint32_t quiescent_extra_steps = 4;
    float c_puct = 1.25f;
    float counterfactual_weight = 0.25f;
    double max_search_ms = 60.0;
    uint32_t seed = 42;
    // M16: KataGo PCR + Gumbel AlphaZero root search (defaults preserve exact legacy PUCT behavior)
    std::string root_search_mode = "puct"; // "puct" or "gumbel"
    float pcr_full_prob = 1.0f;            // [0, 1]; 1.0 disables PCR random truncation
    float pcr_fast_temp = 0.85f;           // Fast playout prior softmax temperature
    uint32_t gumbel_max_considered = 8;    // Sequential Halving initial candidate cap (m)
    float gumbel_c_visit = 50.0f;
    float gumbel_c_scale = 1.0f;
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
    uint64_t PcrFullSteps() const { return pcr_full_steps_; }
    uint64_t PcrFastSteps() const { return pcr_fast_steps_; }
    uint64_t FullStepTimeouts() const { return full_step_timeouts_; }
    float LastPolicyMask() const { return last_policy_mask_; }
    const std::vector<float>& LastPolicyTarget() const { return last_policy_target_; }

    static uint64_t ComputeCanonicalStateHash(const DecisionContext& ctx,
                                              const BeliefSnapshot* belief);

    // Pure noiseless Completed-Q target distribution over all legal actions (zero Gumbel noise input).
    static std::vector<float> ComputeGumbelCompletedQTarget(
        const std::vector<double>& group_lse_logits,
        const std::vector<uint32_t>& visit_counts,
        const std::vector<double>& q_hat,
        double root_value,
        const std::vector<std::vector<uint32_t>>& group_members,
        const std::vector<float>& action_logits,
        float c_visit,
        float c_scale);

private:
    static constexpr size_t kMaxLeafTTEntries = 16384;

    std::shared_ptr<const IPolicyValueEvaluator> model_;
    const CardIRDatabase* ir_db_ = nullptr;
    TensorEncoder encoder_;
    LoopSuppressor loop_;
    NeuralSearchConfig cfg_;
    OnnxPolicyValueAgent fallback_;
    std::mt19937 rng_;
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
    uint64_t pcr_full_steps_ = 0;
    uint64_t pcr_fast_steps_ = 0;
    uint64_t full_step_timeouts_ = 0;
    float last_policy_mask_ = 0.0f;
    std::vector<float> last_policy_target_;
};

} // namespace ygo_ai
