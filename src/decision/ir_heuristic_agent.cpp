#include "decision/ir_heuristic_agent.h"

#include "common.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace ygo_ai {

namespace {

bool HasTag(const std::vector<std::string>& tags, const char* target) {
    return std::find(tags.begin(), tags.end(), target) != tags.end();
}

} // namespace

IRHeuristicAgent::IRHeuristicAgent(const CardIRDatabase* ir_db, uint32_t seed)
    : ir_db_(ir_db), rng_(seed) {}

double IRHeuristicAgent::ScoreCardValue(uint32_t code) const {
    if (!ir_db_ || code == 0) {
        return 1.0;
    }
    const CardIR* ir = ir_db_->Find(code);
    if (!ir) {
        return 1.0;
    }
    double score = 1.0 + std::max(0, ir->atk) / 1000.0;
    if (HasTag(ir->bridge_tags, "DECK_SEARCHER")) score += 4.5;
    if (HasTag(ir->bridge_tags, "NEGATOR")) score += 4.0;
    if (HasTag(ir->bridge_tags, "GY_FLOATER")) score += 3.5;
    if (HasTag(ir->bridge_tags, "DESTROY_TRIGGER")) score += 3.0;
    if (ir->HasCategory("DRAW")) score += 3.5;
    if (ir->HasCategory("SPECIAL_SUMMON")) score += 2.5;
    if (ir->is_handtrap) score += 2.0;
    return score;
}

double IRHeuristicAgent::ScoreAction(const DecisionContext& ctx, const LegalAction& act) const {
    const std::string& cat = act.category;
    const CardIR* ir = (ir_db_ && act.card_code != 0) ? ir_db_->Find(act.card_code) : nullptr;
    const double card_val = ScoreCardValue(act.card_code);

    if (ctx.type == DecisionType::IdleCmd) {
        if (actions_this_turn_ >= 18) {
            if (cat == "to_bp") return 100.0;
            if (cat == "to_ep") return 90.0;
            return -10.0;
        }
        if (cat == "activate") {
            auto it = activations_this_turn_.find(act.card_code);
            if (it != activations_this_turn_.end() && it->second >= 2) {
                return -5.0;
            }
            double s = 12.0 + card_val;
            if (ir) {
                if (HasTag(ir->bridge_tags, "DECK_SEARCHER") || ir->HasCategory("DRAW")) s += 8.0;
                if (ir->HasCategory("SPECIAL_SUMMON") || HasTag(ir->bridge_tags, "GY_FLOATER")) s += 6.0;
            }
            return s;
        }
        if (cat == "spsummon") return 14.0 + card_val;
        if (cat == "summon") return 11.0 + card_val;
        if (cat == "mset") return 4.0 + card_val * 0.2;
        if (cat == "sset") return 5.0;
        if (cat == "reposition") return 1.0;
        if (cat == "to_bp") return (ctx.state.turn_count == 1) ? -50.0 : 8.0;
        if (cat == "to_ep") return (ctx.state.turn_count == 1) ? 3.5 : 2.0;
    } else if (ctx.type == DecisionType::BattleCmd) {
        if (cat == "attack") {
            int32_t my_atk = 0;
            int32_t opp_max_stat = -1;
            int32_t opp_monsters = 0;
            for (const auto& c : ctx.state.field_cards) {
                if (c.location != LOCATION_MZONE) continue;
                if (c.controller == ctx.player && c.sequence == act.sequence) {
                    my_atk = c.attack;
                } else if (c.controller != ctx.player) {
                    ++opp_monsters;
                    const int32_t stat = c.is_masked ? 1500 : ((c.position & POS_ATTACK) ? c.attack : c.defense);
                    opp_max_stat = std::max(opp_max_stat, stat);
                }
            }
            if (opp_monsters == 0) return 50.0 + my_atk / 100.0;
            if (my_atk >= opp_max_stat) return 30.0 + (my_atk - opp_max_stat) / 100.0;
            return 2.0 + my_atk / 1000.0;
        }
        if (cat == "activate") return 12.0 + card_val;
        if (cat == "to_m2") return 6.0;
        if (cat == "to_ep") return 5.0;
    } else if (ctx.type == DecisionType::SelectChain) {
        if (!ctx.cancelable) {
            return (cat == "cancel") ? -100.0 : 20.0 + card_val;
        }
        if (cat == "cancel") {
            return 5.0;
        }
        // Check if opponent's chain top is high threat
        bool opp_threat = false;
        if (!ctx.state.current_chain.empty()) {
            const auto& top = ctx.state.current_chain.back();
            if (top.triggering_player != ctx.player && ir_db_) {
                if (const CardIR* top_ir = ir_db_->Find(top.code)) {
                    opp_threat = HasTag(top_ir->bridge_tags, "DECK_SEARCHER") ||
                                 HasTag(top_ir->bridge_tags, "NEGATOR") ||
                                 top_ir->HasCategory("SPECIAL_SUMMON") ||
                                 top_ir->HasCategory("DESTROY");
                }
            }
        }
        if (opp_threat && ir && (HasTag(ir->bridge_tags, "NEGATOR") || ir->is_handtrap)) {
            return 25.0 + card_val;
        }
        if (ir && (HasTag(ir->bridge_tags, "DESTROY_TRIGGER") || HasTag(ir->bridge_tags, "GY_FLOATER"))) {
            return 16.0 + card_val;
        }
        return opp_threat ? (10.0 + card_val * 0.5) : 3.0;
    } else if (ctx.type == DecisionType::SelectEffectYN || ctx.type == DecisionType::SelectYesNo) {
        if (cat == "yes") {
            if (ir && (HasTag(ir->bridge_tags, "DECK_SEARCHER") ||
                       HasTag(ir->bridge_tags, "GY_FLOATER") ||
                       HasTag(ir->bridge_tags, "DESTROY_TRIGGER") ||
                       ir->HasCategory("DRAW") ||
                       ir->HasCategory("SPECIAL_SUMMON"))) {
                return 20.0;
            }
            return 10.0;
        }
        return 4.0;
    } else if (ctx.type == DecisionType::SelectCard || ctx.type == DecisionType::SelectUnselectCard) {
        if (cat == "cancel" || cat == "finish") return -1.0;
        return 5.0 + card_val;
    } else if (ctx.type == DecisionType::SelectPosition) {
        if (act.raw_responsei == POS_FACEUP_ATTACK) return 10.0;
        if (act.raw_responsei == POS_FACEUP_DEFENSE) return 5.0;
        return 3.0;
    }

    return 1.0;
}

uint32_t IRHeuristicAgent::ChooseActionIndex(const DecisionContext& ctx) {
    if (ctx.legal_actions.empty()) {
        return 0;
    }
    if (ctx.state.turn_count != last_turn_) {
        last_turn_ = ctx.state.turn_count;
        actions_this_turn_ = 0;
        activations_this_turn_.clear();
    }
    ++actions_this_turn_;

    uint32_t best_idx = 0;
    double best_score = -1e9;
    std::uniform_real_distribution<double> jitter(0.0, 0.25);

    for (uint32_t i = 0; i < static_cast<uint32_t>(ctx.legal_actions.size()); ++i) {
        const double s = ScoreAction(ctx, ctx.legal_actions[i]) + jitter(rng_);
        if (s > best_score) {
            best_score = s;
            best_idx = i;
        }
    }

    const LegalAction& chosen = ctx.legal_actions[best_idx];
    if (chosen.category == "activate" && chosen.card_code != 0) {
        ++activations_this_turn_[chosen.card_code];
    }
    return best_idx;
}

} // namespace ygo_ai
