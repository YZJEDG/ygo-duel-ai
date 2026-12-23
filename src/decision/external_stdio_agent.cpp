#include "decision/external_stdio_agent.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <string>

namespace ygo_ai {

ExternalStdioAgent::ExternalStdioAgent(const CardIRDatabase* ir_db, std::string agent_name)
    : encoder_(ir_db), agent_name_(std::move(agent_name)) {}

uint32_t ExternalStdioAgent::ChooseActionIndex(const DecisionContext& ctx) {
    if (ctx.legal_actions.empty()) {
        return 0;
    }

    nlohmann::json req = {
        {"protocol", "ygo_ai_v1"},
        {"type", "decision_request"},
        {"agent", agent_name_},
        {"encoded_state", encoder_.EncodeDecisionContext(ctx, ctx.belief)}
    };

    std::cout << req.dump() << "\n" << std::flush;

    std::string line;
    if (!std::getline(std::cin, line)) {
        std::cerr << "[stdio agent:" << agent_name_ << "] EOF on stdin, falling back to action index 0\n";
        return 0;
    }

    try {
        const auto resp = nlohmann::json::parse(line);
        const uint32_t target_id = resp.value("action_id", 0U);
        for (uint32_t i = 0; i < static_cast<uint32_t>(ctx.legal_actions.size()); ++i) {
            if (ctx.legal_actions[i].action_id == target_id) {
                return i;
            }
        }
        std::cerr << "[stdio agent:" << agent_name_ << "] Unknown action_id=" << target_id
                  << ", falling back to index 0\n";
    } catch (const std::exception& e) {
        std::cerr << "[stdio agent:" << agent_name_ << "] JSON parse error: " << e.what()
                  << ", falling back to index 0\n";
    }
    return 0;
}

} // namespace ygo_ai
