#include "decision/neural_search_agent.h"

#include "belief/belief_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <vector>

namespace ygo_ai {

namespace {

uint32_t HandtrapTagToCode(const std::string& tag) {
    if (tag == "ASH_BLOSSOM_TYPE") return 14558127U;
    if (tag == "MAXX_C_TYPE") return 23434538U;
    if (tag == "IMPERM_VEILER_TYPE") return 10045474U;
    if (tag == "NIBIRU_TYPE") return 27204311U;
    if (tag == "DESTROY_HANDTRAP_TYPE") return 59438930U;
    return 0U;
}

uint32_t PickCounterfactualHandtrap(const BeliefSnapshot* belief, double min_prob = 0.35) {
    if (!belief) {
        return 0U;
    }
    uint32_t best_code = 0U;
    double best_prob = min_prob;
    for (const auto& hb : belief->handtrap_beliefs) {
        const uint32_t code = HandtrapTagToCode(hb.archetype_tag);
        if (code != 0U && hb.probability >= best_prob) {
            best_prob = hb.probability;
            best_code = code;
        }
    }
    return best_code;
}

bool IsHandtrapVulnerableAction(const LegalAction& act, const CardIRDatabase* ir_db) {
    if (act.category == "spsummon") {
        return true;
    }
    if (act.card_code == 0 || !ir_db) {
        return false;
    }
    const CardIR* ir = ir_db->Find(act.card_code);
    if (!ir) {
        return false;
    }
    return ir->HasCategory("SEARCH") ||
           ir->HasCategory("TOHAND") ||
           ir->HasCategory("SPECIAL_SUMMON") ||
           ir->HasCategory("DRAW");
}

} // namespace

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

    // Root Policy evaluation to form prior P(a) and select Top-K candidates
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

    // Normalized softmax prior P(a) over Top-K candidates (post loop-suppression)
    float max_logit = root_eval.logits[order[0]];
    for (size_t i = 1; i < k_cands; ++i) {
        max_logit = std::max(max_logit, root_eval.logits[order[i]]);
    }
    std::vector<double> priors(k_cands, 0.0);
    double prior_sum = 0.0;
    for (size_t i = 0; i < k_cands; ++i) {
        const double v = std::exp(std::clamp(static_cast<double>(root_eval.logits[order[i]] - max_logit), -20.0, 20.0));
        priors[i] = v;
        prior_sum += v;
    }
    for (size_t i = 0; i < k_cands; ++i) {
        priors[i] = (prior_sum > 0.0) ? (priors[i] / prior_sum) : (1.0 / static_cast<double>(k_cands));
    }

    DuelConfig look_cfg = *bound_cfg_;
    look_cfg.record_actions = false;
    look_cfg.fast_rollout_mode = true;
    look_cfg.eval_belief = false;
    look_cfg.on_decision = nullptr;

    const uint32_t budget = (cfg_.search_budget > 0)
                                ? cfg_.search_budget
                                : std::max<uint32_t>(1U, cfg_.determinizations * static_cast<uint32_t>(k_cands));
    const uint32_t steps = 1U + cfg_.lookahead_steps;
    const uint32_t cf_ht_code =
        (ctx.type == DecisionType::IdleCmd) ? PickCounterfactualHandtrap(ctx.belief, 0.35) : 0U;
    const double cf_w = std::clamp(static_cast<double>(cfg_.counterfactual_weight), 0.0, 0.9);
    const double root_win_prior = std::clamp(0.5 * (static_cast<double>(root_eval.value) + 1.0), 0.0, 1.0);

    std::vector<uint32_t> visits(k_cands, 0);
    std::vector<double> reg_sum(k_cands, 0.0);
    std::vector<uint32_t> reg_cnt(k_cands, 0);
    std::vector<double> cf_sum(k_cands, 0.0);
    std::vector<uint32_t> cf_cnt(k_cands, 0);

    auto compute_q = [&](size_t i) -> double {
        if (visits[i] == 0) {
            return root_win_prior;
        }
        const double reg_q = (reg_cnt[i] > 0) ? (reg_sum[i] / static_cast<double>(reg_cnt[i])) : root_win_prior;
        if (cf_cnt[i] == 0) {
            return reg_q;
        }
        const double cf_q = cf_sum[i] / static_cast<double>(cf_cnt[i]);
        if (reg_cnt[i] == 0) {
            return cf_q;
        }
        return (1.0 - cf_w) * reg_q + cf_w * cf_q;
    };

    uint32_t total_visits = 0;
    for (uint32_t sim = 0; sim < budget; ++sim) {
        if (cfg_.max_search_ms > 0.0 && sim > 0) {
            const auto now = std::chrono::steady_clock::now();
            const double elapsed_ms = std::chrono::duration<double, std::milli>(now - t0).count();
            if (elapsed_ms >= cfg_.max_search_ms) {
                break;
            }
        }

        // PUCT selection over Top-K candidates
        size_t sel = 0;
        double best_ucb = -1e9;
        const double sqrt_total = std::sqrt(static_cast<double>(total_visits) + 1.0);
        for (size_t i = 0; i < k_cands; ++i) {
            const double q = compute_q(i);
            const double u = static_cast<double>(cfg_.c_puct) * priors[i] *
                             (sqrt_total / (1.0 + static_cast<double>(visits[i])));
            const double ucb = q + u;
            if (ucb > best_ucb) {
                best_ucb = ucb;
                sel = i;
            }
        }

        const uint32_t cand = order[sel];
        const bool use_cf = (cf_ht_code != 0U) &&
                            (cf_w > 0.0) &&
                            (visits[sel] > 0) &&
                            ((visits[sel] % 2U) == 1U) &&
                            IsHandtrapVulnerableAction(ctx.legal_actions[cand], ir_db_);

        const uint32_t det_seed = cfg_.seed ^
                                  (static_cast<uint32_t>(search_calls_) * 2654435761U) ^
                                  (sim * 40503U) ^ (cand * 12289U) ^
                                  (use_cf ? 0xC001FACEU : 0U);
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
            ctx.belief,
            cfg_.quiescent_extra_steps,
            use_cf ? cf_ht_code : 0U);
        ++leaf_evals_;

        double leaf_val = 0.5;
        if (r.winner == static_cast<int>(ctx.player)) {
            leaf_val = 1.0;
        } else if (r.winner != -1) {
            leaf_val = 0.0;
        } else if (r.has_sample_context) {
            DecisionContext leaf_ctx = r.sample_context;
            leaf_ctx.public_history = &r.sample_history;
            const TensorObservation leaf_obs = encoder_.Encode(leaf_ctx, ctx.belief);
            const OnnxEvalResult leaf_eval = model_->Evaluate(leaf_obs);
            leaf_val = std::clamp(0.5 * (static_cast<double>(leaf_eval.value) + 1.0), 0.0, 1.0);
        }

        ++visits[sel];
        ++total_visits;
        if (use_cf) {
            cf_sum[sel] += leaf_val;
            ++cf_cnt[sel];
        } else {
            reg_sum[sel] += leaf_val;
            ++reg_cnt[sel];
        }
    }

    // Select final action by visit count, breaking ties by Q value and root prior
    size_t best_sel = 0;
    uint32_t best_n = visits[0];
    double best_q = compute_q(0) + 1e-4 * priors[0];
    for (size_t i = 1; i < k_cands; ++i) {
        const double q = compute_q(i) + 1e-4 * priors[i];
        if (visits[i] > best_n || (visits[i] == best_n && q > best_q)) {
            best_n = visits[i];
            best_q = q;
            best_sel = i;
        }
    }

    const uint32_t best_idx = order[best_sel];
    if (penalized && best_idx != raw_top) {
        ++loop_breaks_;
    }
    loop_.Record(ctx, ctx.legal_actions[best_idx]);

    const auto t1 = std::chrono::steady_clock::now();
    total_search_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return best_idx;
}

} // namespace ygo_ai
