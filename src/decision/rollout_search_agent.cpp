#include "decision/rollout_search_agent.h"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <vector>

namespace ygo_ai {

RolloutSearchAgent::RolloutSearchAgent(const CardIRDatabase* ir_db, RolloutSearchConfig cfg)
    : ir_db_(ir_db), cfg_(cfg), fallback_(ir_db, cfg.seed) {}

void RolloutSearchAgent::BindReplayContext(const DuelConfig* cfg,
                                           const std::vector<RecordedAction>* prefix) {
    bound_cfg_ = cfg;
    bound_prefix_ = prefix;
}

uint32_t RolloutSearchAgent::ChooseActionIndex(const DecisionContext& ctx) {
    if (ctx.legal_actions.empty()) {
        return 0;
    }
    const bool searchable =
        (ctx.type == DecisionType::IdleCmd ||
         ctx.type == DecisionType::BattleCmd ||
         ctx.type == DecisionType::SelectChain);

    if (!searchable || ctx.legal_actions.size() <= 1 || !bound_cfg_ || !bound_prefix_ ||
        rollouts_run_ >= cfg_.max_rollouts_per_match) {
        return fallback_.ChooseActionIndex(ctx);
    }

    const auto t0 = std::chrono::steady_clock::now();
    ++search_calls_;

    // Put fallback's top choice first, then remaining legal actions up to max_candidates
    const uint32_t top_choice = fallback_.ChooseActionIndex(ctx);
    std::vector<uint32_t> candidates;
    candidates.push_back(top_choice);
    for (uint32_t i = 0; i < static_cast<uint32_t>(ctx.legal_actions.size()); ++i) {
        if (candidates.size() >= cfg_.max_candidates) {
            break;
        }
        if (i != top_choice) {
            candidates.push_back(i);
        }
    }

    DuelConfig roll_cfg = *bound_cfg_;
    roll_cfg.record_actions = false;
    roll_cfg.fast_rollout_mode = true;
    roll_cfg.eval_belief = false;
    roll_cfg.max_turns = std::max(ctx.state.turn_count + cfg_.max_rollout_turns, bound_cfg_->max_turns);
    roll_cfg.max_decisions = static_cast<uint32_t>(bound_prefix_->size()) + cfg_.max_rollout_decisions;

    uint32_t best_idx = top_choice;
    double best_win_rate = -1.0;

    for (uint32_t cand : candidates) {
        double score_sum = 0.0;
        for (uint32_t d = 0; d < cfg_.determinizations; ++d) {
            const uint32_t det_seed = cfg_.seed ^ (static_cast<uint32_t>(search_calls_) * 2654435761U) ^
                                      (d * 40503U) ^ (cand * 12289U);
            IRHeuristicAgent sim_p0(ir_db_, det_seed ^ 0x11111111U);
            IRHeuristicAgent sim_p1(ir_db_, det_seed ^ 0x22222222U);
            const DuelResult r = DuelRunner::SimulateFromReplay(
                roll_cfg,
                *bound_prefix_,
                ctx.player,
                det_seed,
                cand,
                true,
                sim_p0,
                sim_p1,
                ir_db_,
                ctx.belief);
            ++rollouts_run_;
            if (r.winner == static_cast<int>(ctx.player)) {
                score_sum += 1.0;
            } else if (r.winner == -1) {
                score_sum += 0.5;
            }
        }
        const double avg = score_sum / static_cast<double>(std::max<uint32_t>(1, cfg_.determinizations));
        if (avg > best_win_rate) {
            best_win_rate = avg;
            best_idx = cand;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    total_search_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return best_idx;
}

} // namespace ygo_ai
