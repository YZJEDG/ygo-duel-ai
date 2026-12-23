#include "decision/external_stdio_agent.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <string>

namespace ygo_ai {

ExternalStdioAgent::ExternalStdioAgent(const CardIRDatabase* ir_db,
                                         std::string agent_name,
                                         bool tensor_mode)
    : encoder_(ir_db),
      tensor_encoder_(ir_db),
      agent_name_(std::move(agent_name)),
      tensor_mode_(tensor_mode) {}

uint32_t ExternalStdioAgent::ChooseActionIndex(const DecisionContext& ctx) {
    if (ctx.legal_actions.empty()) {
        return 0;
    }

    nlohmann::json req;
    if (tensor_mode_) {
        nlohmann::json action_ids = nlohmann::json::array();
        for (const auto& a : ctx.legal_actions) {
            action_ids.push_back(a.action_id);
        }
        req = {
            {"protocol", "ygo_ai_v1"},
            {"type", "decision_request"},
            {"mode", "tensor"},
            {"agent", agent_name_},
            {"tensor", tensor_encoder_.Encode(ctx, ctx.belief).ToJson()},
            {"action_ids", std::move(action_ids)}
        };
    } else {
        req = {
            {"protocol", "ygo_ai_v1"},
            {"type", "decision_request"},
            {"agent", agent_name_},
            {"encoded_state", encoder_.EncodeDecisionContext(ctx, ctx.belief)}
        };
    }

    std::cout << req.dump() << "\n" << std::flush;

    std::string line;
    if (!std::getline(std::cin, line)) {
        std::cerr << "[stdio agent:" << agent_name_ << "] EOF on stdin, falling back to action index 0\n";
        return 0;
    }

    try {
        const auto resp = nlohmann::json::parse(line);
        if (resp.contains("action_index") && resp["action_index"].is_number_integer()) {
            const int64_t aidx = resp["action_index"].get<int64_t>();
            if (aidx >= 0 && static_cast<size_t>(aidx) < ctx.legal_actions.size()) {
                return static_cast<uint32_t>(aidx);
            }
            std::cerr << "[stdio agent:" << agent_name_ << "] Out-of-range action_index=" << aidx
                      << ", falling back to index 0\n";
            return 0;
        }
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
