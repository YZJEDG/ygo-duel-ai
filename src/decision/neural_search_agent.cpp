#include "decision/neural_search_agent.h"

#include <algorithm>
#include <chrono>
#include <numeric>
#include <vector>

namespace ygo_ai {

NeuralSearchAgent::NeuralSearchAgent(
    std::shared_ptr<const OnnxPolicyValueModel> model,
    const CardIRDatabase* ir_db,
    NeuralSearchConfig cfg)
    : model_(std::move(model)),
      ir_db_(ir_db),
      encoder_(ir_db),
      loop_(64),
      cfg_(cfg),
      fallback_(model_, ir_db, 0.0f, cfg.seed, true) {}

void NeuralSearchAgent::BindReplayContext(const DuelConfig* cfg,
                                          const std::vector<RecordedAction>* prefix) {
    bound_cfg_ = cfg;
    bound_prefix_ = prefix;
}

uint32_t NeuralSearchAgent::ChooseActionIndex(const DecisionContext& ctx) {
    if (ctx.legal_actions.empty()) {
        return 0;
    }
    if (!model_ || !model_->IsLoaded()) {
        return 0;
    }

    const bool searchable =
        (ctx.type == DecisionType::IdleCmd ||
         ctx.type == DecisionType::BattleCmd ||
         ctx.type == DecisionType::SelectChain);

    if (!searchable || ctx.legal_actions.size() <= 1 || !bound_cfg_ || !bound_prefix_) {
        const uint32_t chosen = fallback_.ChooseActionIndex(ctx);
        loop_.Record(ctx, ctx.legal_actions[chosen]);
        return chosen;
    }

    const auto t0 = std::chrono::steady_clock::now();
    ++search_calls_;

    // Root Policy evaluation to rank true Top-K candidate actions
    const TensorObservation root_obs = encoder_.Encode(ctx, ctx.belief);
    OnnxEvalResult root_eval = model_->Evaluate(root_obs);
    if (root_eval.logits.size() != ctx.legal_actions.size()) {
        const uint32_t chosen = fallback_.ChooseActionIndex(ctx);
        loop_.Record(ctx, ctx.legal_actions[chosen]);
        return chosen;
    }

    uint32_t raw_top = 0;
    for (uint32_t i = 1; i < static_cast<uint32_t>(root_eval.logits.size()); ++i) {
        if (root_eval.logits[i] > root_eval.logits[raw_top]) {
            raw_top = i;
        }
    }
    const bool penalized = loop_.ApplyPenalties(ctx, root_eval.logits);

    std::vector<uint32_t> order(ctx.legal_actions.size());
    std::iota(order.begin(), order.end(), 0U);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return root_eval.logits[a] > root_eval.logits[b];
    });

    const size_t k_cands = std::min<size_t>(order.size(), std::max<uint32_t>(1, cfg_.max_candidates));
    order.resize(k_cands);

    DuelConfig look_cfg = *bound_cfg_;
    look_cfg.record_actions = false;
    look_cfg.fast_rollout_mode = true;
    look_cfg.eval_belief = false;
    look_cfg.on_decision = nullptr;

    uint32_t best_idx = order[0];
    double best_score = -1.0;
    const uint32_t dets = std::max<uint32_t>(1, cfg_.determinizations);
    const uint32_t steps = 1U + cfg_.lookahead_steps;

    for (uint32_t cand : order) {
        double score_sum = 0.0;
        for (uint32_t d = 0; d < dets; ++d) {
            const uint32_t det_seed = cfg_.seed ^
                                      (static_cast<uint32_t>(search_calls_) * 2654435761U) ^
                                      (d * 40503U) ^ (cand * 12289U);
            OnnxPolicyValueAgent sim_p0(model_, ir_db_, 0.0f, det_seed ^ 0x11111111U, false);
            OnnxPolicyValueAgent sim_p1(model_, ir_db_, 0.0f, det_seed ^ 0x22222222U, false);
            const DuelResult r = DuelRunner::EvaluateAfterReplaySteps(
                look_cfg,
                *bound_prefix_,
                ctx.player,
                det_seed,
                cand,
                steps,
                sim_p0,
                sim_p1,
                ir_db_,
                ctx.belief);
            ++leaf_evals_;

            if (r.winner == static_cast<int>(ctx.player)) {
                score_sum += 1.0;
            } else if (r.winner != -1) {
                score_sum += 0.0;
            } else if (r.has_sample_context) {
                const TensorObservation leaf_obs = encoder_.Encode(r.sample_context, ctx.belief);
                const OnnxEvalResult leaf_eval = model_->Evaluate(leaf_obs);
                const double win_prob = 0.5 * (static_cast<double>(leaf_eval.value) + 1.0);
                score_sum += std::clamp(win_prob, 0.0, 1.0);
            } else {
                score_sum += 0.5;
            }
        }
        const double avg = score_sum / static_cast<double>(dets);
        // Tiny tie-breaker toward root policy preference
        const double score = avg + 1e-4 * static_cast<double>(root_eval.logits[cand]);
        if (score > best_score) {
            best_score = score;
            best_idx = cand;
        }
    }

    if (penalized && best_idx != raw_top) {
        ++loop_breaks_;
    }
    loop_.Record(ctx, ctx.legal_actions[best_idx]);

    const auto t1 = std::chrono::steady_clock::now();
    total_search_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return best_idx;
}

} // namespace ygo_ai
