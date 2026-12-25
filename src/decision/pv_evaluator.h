#pragma once

#include "encoder/tensor_encoder.h"

#include <cstddef>
#include <vector>

namespace ygo_ai {

struct OnnxEvalResult {
    std::vector<float> logits;
    float value = 0.0f;
    double infer_ms = 0.0;
};

// Minimal synchronous Policy-Value evaluator interface shared by local ORT
// (OnnxPolicyValueModel) and Windows SHM GPU batched inference (ShmPvEvaluator).
class IPolicyValueEvaluator {
public:
    virtual ~IPolicyValueEvaluator() = default;

    virtual bool IsLoaded() const = 0;
    virtual size_t ExpectedGlobalDim() const = 0;
    virtual size_t ExpectedEntityDim() const = 0;
    virtual size_t ExpectedActionDim() const = 0;
    virtual bool HasHistoryInput() const = 0;
    virtual OnnxEvalResult Evaluate(const TensorObservation& obs) const = 0;
};

} // namespace ygo_ai
