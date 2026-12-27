#pragma once

#include "bridge/decision_agent.h"
#include "decision/pv_evaluator.h"
#include "encoder/tensor_encoder.h"
#include "ir/card_ir.h"

#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace ygo_ai {

struct ActionAdviceItem {
    uint32_t action_id = 0;
    std::string category;
    uint32_t card_code = 0;
    uint32_t desc_id = 0;
    uint8_t location = 0;
    uint8_t sequence = 0;
    float logit = 0.0f;
    double prior = 0.0;
    double q_value = 0.5;   // [0, 1] predicted win rate (root_win_prob in pure network mode)
    uint32_t visits = 0;    // PUCT visit count (0 in pure network mode)
};

struct MoveAdvice {
    float root_value = 0.0f;       // [-1, 1]
    double root_win_prob = 0.5;    // [0, 1]
    uint32_t recommended_index = 0;
    double search_ms = 0.0;
    uint64_t tt_hits = 0;
    uint64_t folded_actions = 0;
    std::vector<ActionAdviceItem> top_candidates;
};

// Reusable reversible-loop suppressor shared by OnnxPolicyValueAgent and NeuralSearchAgent.
class LoopSuppressor {
public:
    explicit LoopSuppressor(size_t window_size = 64);

    void Reset();
    uint64_t ComputeSignature(const DecisionContext& ctx, const LegalAction& action) const;
    uint32_t CountRecent(uint64_t sig) const;
    bool ApplyPenalties(const DecisionContext& ctx, std::vector<float>& logits) const;
    void Record(const DecisionContext& ctx, const LegalAction& action);

private:
    size_t window_size_ = 64;
    std::deque<uint64_t> history_;
    std::unordered_map<uint64_t, uint32_t> counts_;
};

// Thread-safe read-only wrapper around an ONNX Runtime Policy-Value session.
class OnnxPolicyValueModel : public IPolicyValueEvaluator {
public:
    OnnxPolicyValueModel();
    ~OnnxPolicyValueModel() override;

    OnnxPolicyValueModel(const OnnxPolicyValueModel&) = delete;
    OnnxPolicyValueModel& operator=(const OnnxPolicyValueModel&) = delete;

    bool Load(const std::string& model_path, std::string* err_msg = nullptr);
    bool IsLoaded() const override;
    size_t ExpectedGlobalDim() const override { return expected_global_dim_; }
    size_t ExpectedEntityDim() const override { return expected_entity_dim_; }
    size_t ExpectedActionDim() const override { return expected_action_dim_; }
    bool HasHistoryInput() const override { return has_history_input_; }
    bool HasCardTextInput() const { return has_card_text_input_; }
    OnnxEvalResult Evaluate(const TensorObservation& obs) const override;

    static bool IsCompiledWithOnnxRuntime();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    size_t expected_global_dim_ = 32;
    size_t expected_entity_dim_ = 48;
    size_t expected_action_dim_ = 32;
    size_t expected_card_text_dim_ = 64;
    bool has_history_input_ = false;
    bool has_card_text_input_ = false;
};

class OnnxPolicyValueAgent : public IDecisionAgent {
public:
    OnnxPolicyValueAgent(
        std::shared_ptr<const IPolicyValueEvaluator> model,
        const CardIRDatabase* ir_db,
        float temperature = 0.0f,
        uint32_t seed = 42,
        bool enable_loop_suppression = true);

    uint32_t ChooseActionIndex(const DecisionContext& ctx) override;
    MoveAdvice EvaluateAdvice(const DecisionContext& ctx, uint32_t top_k = 3) const;

    uint64_t InferencesRun() const { return inferences_run_; }
    double TotalInferMs() const { return total_infer_ms_; }
    double AvgInferMs() const {
        return inferences_run_ > 0 ? total_infer_ms_ / static_cast<double>(inferences_run_) : 0.0;
    }
    uint64_t LoopBreaks() const { return loop_breaks_; }
    void ResetLoopState() { loop_.Reset(); }

private:
    std::shared_ptr<const IPolicyValueEvaluator> model_;
    TensorEncoder encoder_;
    LoopSuppressor loop_;
    float temperature_ = 0.0f;
    uint32_t rng_state_ = 42;
    bool enable_loop_suppression_ = true;

    uint64_t inferences_run_ = 0;
    double total_infer_ms_ = 0.0;
    uint64_t loop_breaks_ = 0;
};

} // namespace ygo_ai
