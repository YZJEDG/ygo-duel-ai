#pragma once

#include "bridge/decision_agent.h"
#include "encoder/semantic_encoder.h"
#include "ir/card_ir.h"

#include <cstdint>
#include <string>

namespace ygo_ai {

class ExternalStdioAgent : public IDecisionAgent {
public:
    ExternalStdioAgent(const CardIRDatabase* ir_db, std::string agent_name = "p0");

    uint32_t ChooseActionIndex(const DecisionContext& ctx) override;

private:
    SemanticEncoder encoder_;
    std::string agent_name_;
};

} // namespace ygo_ai
