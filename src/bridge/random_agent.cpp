#include "bridge/random_agent.h"

#include <algorithm>
#include <vector>

namespace ygo_ai {

RandomHeuristicAgent::RandomHeuristicAgent(uint32_t seed)
    : rng_(seed) {}

uint32_t RandomHeuristicAgent::ChooseActionIndex(const DecisionContext& ctx) {
    if (ctx.legal_actions.empty()) {
        return 0;
    }

    if (ctx.state.turn_count != last_turn_) {
        last_turn_ = ctx.state.turn_count;
        actions_this_turn_ = 0;
    }
    ++actions_this_turn_;

    auto pick_from = [&](const std::vector<uint32_t>& indices) -> uint32_t {
        std::uniform_int_distribution<size_t> dist(0, indices.size() - 1);
        return indices[dist(rng_)];
    };

    if (ctx.type == DecisionType::IdleCmd) {
        std::vector<uint32_t> proactive;
        std::vector<uint32_t> to_battle;
        std::vector<uint32_t> to_end;
        for (uint32_t i = 0; i < ctx.legal_actions.size(); ++i) {
            const auto& cat = ctx.legal_actions[i].category;
            if (cat == "summon" || cat == "spsummon" || cat == "activate" ||
                cat == "mset" || cat == "sset") {
                proactive.push_back(i);
            } else if (cat == "to_bp") {
                to_battle.push_back(i);
            } else if (cat == "to_ep") {
                to_end.push_back(i);
            }
        }
        // Prevent excessive loops in one turn
        if (!proactive.empty() && actions_this_turn_ < 16) {
            return pick_from(proactive);
        }
        if (!to_battle.empty()) {
            return to_battle.front();
        }
        if (!to_end.empty()) {
            return to_end.front();
        }
    } else if (ctx.type == DecisionType::BattleCmd) {
        std::vector<uint32_t> attacks;
        std::vector<uint32_t> to_m2;
        std::vector<uint32_t> to_ep;
        for (uint32_t i = 0; i < ctx.legal_actions.size(); ++i) {
            const auto& cat = ctx.legal_actions[i].category;
            if (cat == "attack") {
                attacks.push_back(i);
            } else if (cat == "to_m2") {
                to_m2.push_back(i);
            } else if (cat == "to_ep") {
                to_ep.push_back(i);
            }
        }
        if (!attacks.empty()) {
            return pick_from(attacks);
        }
        if (!to_m2.empty()) {
            return to_m2.front();
        }
        if (!to_ep.empty()) {
            return to_ep.front();
        }
    }

    std::uniform_int_distribution<uint32_t> dist(
        0, static_cast<uint32_t>(ctx.legal_actions.size() - 1));
    return dist(rng_);
}

} // namespace ygo_ai
