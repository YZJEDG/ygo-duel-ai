#pragma once

#include "bridge/decision_agent.h"
#include "encoder/semantic_encoder.h"
#include "encoder/tensor_encoder.h"
#include "ir/card_ir.h"

#include <cstdint>
#include <string>

namespace ygo_ai {

class ExternalStdioAgent : public IDecisionAgent {
public:
    ExternalStdioAgent(const CardIRDatabase* ir_db,
                       std::string agent_name = "p0",
                       bool tensor_mode = false);

    uint32_t ChooseActionIndex(const DecisionContext& ctx) override;

private:
    SemanticEncoder encoder_;
    TensorEncoder tensor_encoder_;
    std::string agent_name_;
    bool tensor_mode_ = false;
};

} // namespace ygo_ai
