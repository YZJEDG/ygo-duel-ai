#pragma once

#include "bridge/decision_agent.h"
#include "encoder/tensor_encoder.h"
#include "ir/card_ir.h"

#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace ygo_ai {

struct OnnxEvalResult {
    std::vector<float> logits;
    float value = 0.0f;
    double infer_ms = 0.0;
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
class OnnxPolicyValueModel {
public:
    OnnxPolicyValueModel();
    ~OnnxPolicyValueModel();

    OnnxPolicyValueModel(const OnnxPolicyValueModel&) = delete;
    OnnxPolicyValueModel& operator=(const OnnxPolicyValueModel&) = delete;

    bool Load(const std::string& model_path, std::string* err_msg = nullptr);
    bool IsLoaded() const;
    size_t ExpectedGlobalDim() const { return expected_global_dim_; }
    bool HasHistoryInput() const { return has_history_input_; }
    OnnxEvalResult Evaluate(const TensorObservation& obs) const;

    static bool IsCompiledWithOnnxRuntime();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    size_t expected_global_dim_ = 32;
    bool has_history_input_ = false;
};

class OnnxPolicyValueAgent : public IDecisionAgent {
public:
    OnnxPolicyValueAgent(
        std::shared_ptr<const OnnxPolicyValueModel> model,
        const CardIRDatabase* ir_db,
        float temperature = 0.0f,
        uint32_t seed = 42,
        bool enable_loop_suppression = true);

    uint32_t ChooseActionIndex(const DecisionContext& ctx) override;

    uint64_t InferencesRun() const { return inferences_run_; }
    double TotalInferMs() const { return total_infer_ms_; }
    double AvgInferMs() const {
        return inferences_run_ > 0 ? total_infer_ms_ / static_cast<double>(inferences_run_) : 0.0;
    }
    uint64_t LoopBreaks() const { return loop_breaks_; }
    void ResetLoopState() { loop_.Reset(); }

private:
    std::shared_ptr<const OnnxPolicyValueModel> model_;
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
