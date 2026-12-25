#include "decision/neural_search_agent.h"

#include "belief/belief_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>

namespace ygo_ai {

namespace {

constexpr uint8_t kLocDeck = 0x01U;
constexpr uint8_t kLocHand = 0x02U;
constexpr uint8_t kLocMZone = 0x04U;
constexpr uint8_t kLocSZone = 0x08U;
constexpr uint8_t kLocGrave = 0x10U;
constexpr uint8_t kLocRemoved = 0x20U;
constexpr uint8_t kLocExtra = 0x40U;

bool IsUnorderedZoneLocation(uint8_t loc) {
    return loc == kLocDeck || loc == kLocHand || loc == kLocGrave ||
           loc == kLocRemoved || loc == kLocExtra;
}

uint64_t SplitMix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

void HashMixU64(uint64_t& h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
    h = SplitMix64(h);
}

void HashMixString(uint64_t& h, const std::string& s) {
    HashMixU64(h, static_cast<uint64_t>(s.size()));
    for (unsigned char ch : s) {
        h ^= static_cast<uint64_t>(ch);
        h *= 1099511628211ULL;
    }
    h = SplitMix64(h);
}

int64_t QuantizeProb05(double p) {
    const double clamped = std::clamp(p, 0.0, 1.0);
    return static_cast<int64_t>(std::llround(clamped / 0.05));
}

struct ActionFoldKey {
    bool foldable = false;
    std::string category;
    uint32_t card_code = 0;
    uint32_t desc_id = 0;
    uint8_t location = 0;
    uint32_t unique_idx = 0;

    bool operator<(const ActionFoldKey& o) const {
        if (foldable != o.foldable) return foldable < o.foldable;
        if (category != o.category) return category < o.category;
        if (card_code != o.card_code) return card_code < o.card_code;
        if (desc_id != o.desc_id) return desc_id < o.desc_id;
        if (location != o.location) return location < o.location;
        return unique_idx < o.unique_idx;
    }
};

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
    std::shared_ptr<const IPolicyValueEvaluator> model,
    const CardIRDatabase* ir_db,
    NeuralSearchConfig cfg)
    : model_(std::move(model)),
      ir_db_(ir_db),
      encoder_(ir_db),
      loop_(64),
      cfg_(cfg),
      fallback_(model_, ir_db, 0.0f, cfg.seed, true),
      rng_(cfg.seed ^ 0x9E3779B9U) {}

uint64_t NeuralSearchAgent::ComputeCanonicalStateHash(const DecisionContext& ctx,
                                                      const BeliefSnapshot* belief) {
    uint64_t h = 14695981039346656037ULL;
    const FullDuelState& st = ctx.state;

    HashMixU64(h, static_cast<uint64_t>(ctx.type));
    HashMixU64(h, static_cast<uint64_t>(ctx.player));
    HashMixU64(h, static_cast<uint64_t>(ctx.turn_summon_count));
    HashMixU64(h, static_cast<uint64_t>(ctx.legal_actions.size()));

    HashMixU64(h, static_cast<uint64_t>(st.perspective_player));
    HashMixU64(h, static_cast<uint64_t>(st.turn_player));
    HashMixU64(h, static_cast<uint64_t>(st.turn_count));
    HashMixU64(h, static_cast<uint64_t>(st.phase));
    HashMixU64(h, static_cast<uint64_t>(static_cast<uint32_t>(st.lp[0])));
    HashMixU64(h, static_cast<uint64_t>(static_cast<uint32_t>(st.lp[1])));
    HashMixU64(h, static_cast<uint64_t>(st.opp_deck_count));

    HashMixU64(h, static_cast<uint64_t>(st.current_chain.size()));
    for (const auto& ch : st.current_chain) {
        HashMixU64(h, static_cast<uint64_t>(ch.chain_index));
        HashMixU64(h, static_cast<uint64_t>(ch.triggering_player));
        HashMixU64(h, static_cast<uint64_t>(ch.code));
        HashMixU64(h, static_cast<uint64_t>(ch.triggering_location));
    }

    std::vector<std::string> locks = st.active_locks;
    std::sort(locks.begin(), locks.end());
    HashMixU64(h, static_cast<uint64_t>(locks.size()));
    for (const auto& lk : locks) {
        HashMixString(h, lk);
    }

    // Separate ordered on-field zones from unordered zones.
    // Enforce FoW safety: if is_masked is true, ignore code/atk/def/negated/flags.
    using OnFieldKey = std::tuple<uint8_t, uint8_t, uint8_t, uint32_t, uint8_t,
                                  int32_t, int32_t, uint8_t, uint8_t, std::vector<uint32_t>>;
    using UnorderedKey = std::tuple<uint8_t, uint8_t, uint32_t, uint8_t,
                                    uint8_t, std::vector<uint32_t>>;
    std::vector<OnFieldKey> on_field;
    std::vector<UnorderedKey> unordered;
    on_field.reserve(st.field_cards.size());
    unordered.reserve(st.field_cards.size());

    for (const auto& c : st.field_cards) {
        const uint32_t safe_code = c.is_masked ? 0U : c.code;
        const int32_t safe_atk = c.is_masked ? 0 : c.attack;
        const int32_t safe_def = c.is_masked ? 0 : c.defense;
        const uint8_t safe_neg = (c.is_masked || !c.is_negated) ? 0U : 1U;
        std::vector<uint32_t> safe_flags;
        if (!c.is_masked && !c.active_flags.empty()) {
            safe_flags = c.active_flags;
            std::sort(safe_flags.begin(), safe_flags.end());
        }

        if (c.location == kLocMZone || c.location == kLocSZone) {
            on_field.emplace_back(
                c.controller, c.location, c.sequence, safe_code, c.position,
                safe_atk, safe_def, c.is_masked ? 1U : 0U, safe_neg, std::move(safe_flags));
        } else {
            unordered.emplace_back(
                c.controller, c.location, safe_code, c.position,
                c.is_masked ? 1U : 0U, std::move(safe_flags));
        }
    }

    std::sort(on_field.begin(), on_field.end());
    std::sort(unordered.begin(), unordered.end());

    HashMixU64(h, 0xF1E1D00000000001ULL);
    HashMixU64(h, static_cast<uint64_t>(on_field.size()));
    for (const auto& e : on_field) {
        HashMixU64(h, std::get<0>(e));
        HashMixU64(h, std::get<1>(e));
        HashMixU64(h, std::get<2>(e));
        HashMixU64(h, std::get<3>(e));
        HashMixU64(h, std::get<4>(e));
        HashMixU64(h, static_cast<uint32_t>(std::get<5>(e)));
        HashMixU64(h, static_cast<uint32_t>(std::get<6>(e)));
        HashMixU64(h, std::get<7>(e));
        HashMixU64(h, std::get<8>(e));
        const auto& fl = std::get<9>(e);
        HashMixU64(h, static_cast<uint64_t>(fl.size()));
        for (uint32_t f : fl) {
            HashMixU64(h, f);
        }
    }

    HashMixU64(h, 0xA0B0C0D000000002ULL);
    HashMixU64(h, static_cast<uint64_t>(unordered.size()));
    for (const auto& e : unordered) {
        HashMixU64(h, std::get<0>(e));
        HashMixU64(h, std::get<1>(e));
        HashMixU64(h, std::get<2>(e));
        HashMixU64(h, std::get<3>(e));
        HashMixU64(h, std::get<4>(e));
        const auto& fl = std::get<5>(e);
        HashMixU64(h, static_cast<uint64_t>(fl.size()));
        for (uint32_t f : fl) {
            HashMixU64(h, f);
        }
    }

    HashMixU64(h, 0x4154534800000003ULL);
    if (ctx.public_history && !ctx.public_history->empty()) {
        const size_t n = ctx.public_history->size();
        const size_t start = (n > 4) ? (n - 4) : 0;
        HashMixU64(h, static_cast<uint64_t>(n - start));
        for (size_t i = start; i < n; ++i) {
            const auto& ev = (*ctx.public_history)[i];
            HashMixU64(h, ev.actor);
            HashMixU64(h, ev.event_kind);
            HashMixU64(h, ev.card_code);
            HashMixU64(h, ev.chain_depth);
        }
    } else {
        HashMixU64(h, 0);
    }

    if (belief) {
        HashMixU64(h, 0xB311EF0000000004ULL);
        const auto& ap = belief->archetype_profile;
        HashMixU64(h, static_cast<uint64_t>(QuantizeProb05(ap.reflect_threat)));
        HashMixU64(h, static_cast<uint64_t>(QuantizeProb05(ap.otk_threat)));
        HashMixU64(h, static_cast<uint64_t>(QuantizeProb05(ap.burn_ftk_threat)));
        HashMixU64(h, static_cast<uint64_t>(QuantizeProb05(ap.heavy_trap_threat)));
        HashMixU64(h, static_cast<uint64_t>(QuantizeProb05(ap.combo_meta_threat)));
        HashMixU64(h, static_cast<uint64_t>(QuantizeProb05(ap.handtrap_density)));
        double max_ht = 0.0;
        for (const auto& hb : belief->handtrap_beliefs) {
            max_ht = std::max(max_ht, hb.probability);
        }
        HashMixU64(h, static_cast<uint64_t>(QuantizeProb05(max_ht)));
    }
    return h;
}

void NeuralSearchAgent::BindReplayContext(const DuelConfig* cfg,
                                          const std::vector<RecordedAction>* prefix) {
    bound_cfg_ = cfg;
    bound_prefix_ = prefix;
}

std::vector<float> NeuralSearchAgent::ComputeGumbelCompletedQTarget(
    const std::vector<double>& group_lse_logits,
    const std::vector<uint32_t>& visit_counts,
    const std::vector<double>& q_hat,
    double root_value,
    const std::vector<std::vector<uint32_t>>& group_members,
    const std::vector<float>& action_logits,
    float c_visit,
    float c_scale) {
    const size_t n_groups = group_lse_logits.size();
    const size_t n_actions = action_logits.size();
    if (n_groups == 0 || n_actions == 0 ||
        visit_counts.size() != n_groups ||
        q_hat.size() != n_groups ||
        group_members.size() != n_groups) {
        return {};
    }

    auto stable_softmax = [](const std::vector<double>& xs) -> std::vector<double> {
        std::vector<double> out(xs.size(), 0.0);
        if (xs.empty()) {
            return out;
        }
        double max_x = -std::numeric_limits<double>::infinity();
        for (double x : xs) {
            if (std::isfinite(x) && x > max_x) {
                max_x = x;
            }
        }
        if (!std::isfinite(max_x)) {
            const double u = 1.0 / static_cast<double>(xs.size());
            std::fill(out.begin(), out.end(), u);
            return out;
        }
        double sum = 0.0;
        for (size_t i = 0; i < xs.size(); ++i) {
            if (!std::isfinite(xs[i])) {
                out[i] = 0.0;
                continue;
            }
            const double diff = xs[i] - max_x;
            const double e = (diff < -60.0) ? 0.0 : std::exp(diff);
            out[i] = e;
            sum += e;
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) {
            const double u = 1.0 / static_cast<double>(xs.size());
            std::fill(out.begin(), out.end(), u);
            return out;
        }
        const double inv = 1.0 / sum;
        for (double& v : out) {
            v *= inv;
        }
        return out;
    };

    const std::vector<double> pi_prior = stable_softmax(group_lse_logits);
    const double safe_rv = std::isfinite(root_value) ? root_value : 0.0;
    const double v_pi = std::clamp(0.5 * (safe_rv + 1.0), 0.0, 1.0);

    uint64_t n_tot = 0;
    uint32_t max_n = 0;
    double visited_pi_sum = 0.0;
    double visited_pi_q_sum = 0.0;
    for (size_t k = 0; k < n_groups; ++k) {
        const uint32_t nk = visit_counts[k];
        if (nk > 0) {
            n_tot += static_cast<uint64_t>(nk);
            if (nk > max_n) {
                max_n = nk;
            }
            const double qk = std::isfinite(q_hat[k]) ? std::clamp(q_hat[k], 0.0, 1.0) : v_pi;
            visited_pi_sum += pi_prior[k];
            visited_pi_q_sum += pi_prior[k] * qk;
        }
    }

    double v_mix = v_pi;
    if (n_tot > 0 && visited_pi_sum > 1e-8) {
        const double n_tot_d = static_cast<double>(n_tot);
        v_mix = (v_pi + (n_tot_d / visited_pi_sum) * visited_pi_q_sum) / (1.0 + n_tot_d);
        v_mix = std::isfinite(v_mix) ? std::clamp(v_mix, 0.0, 1.0) : v_pi;
    }

    const double sigma_coeff =
        (std::max(0.0, static_cast<double>(c_visit)) + static_cast<double>(max_n)) *
        std::max(0.0, static_cast<double>(c_scale));
    std::vector<double> imp_logits(n_groups, 0.0);
    for (size_t k = 0; k < n_groups; ++k) {
        const double q_comp = (visit_counts[k] > 0 && std::isfinite(q_hat[k]))
                                  ? std::clamp(q_hat[k], 0.0, 1.0)
                                  : v_mix;
        const double lk = std::isfinite(group_lse_logits[k]) ? group_lse_logits[k] : 0.0;
        imp_logits[k] = lk + sigma_coeff * q_comp;
    }

    const std::vector<double> p_imp = stable_softmax(imp_logits);
    std::vector<double> target_d(n_actions, 0.0);
    for (size_t k = 0; k < n_groups; ++k) {
        const auto& members = group_members[k];
        if (members.empty()) {
            continue;
        }
        std::vector<double> m_logits;
        m_logits.reserve(members.size());
        for (uint32_t aidx : members) {
            if (aidx < n_actions) {
                m_logits.push_back(static_cast<double>(action_logits[aidx]));
            }
        }
        if (m_logits.empty()) {
            continue;
        }
        const std::vector<double> m_probs = stable_softmax(m_logits);
        size_t pos = 0;
        for (uint32_t aidx : members) {
            if (aidx < n_actions) {
                target_d[aidx] += p_imp[k] * m_probs[pos++];
            }
        }
    }

    double sum_all = 0.0;
    bool all_finite = true;
    for (double v : target_d) {
        if (!std::isfinite(v) || v < 0.0) {
            all_finite = false;
            break;
        }
        sum_all += v;
    }

    std::vector<float> target_f(n_actions, 0.0f);
    if (!all_finite || !(sum_all > 0.0)) {
        const float u = 1.0f / static_cast<float>(n_actions);
        std::fill(target_f.begin(), target_f.end(), u);
        return target_f;
    }
    double fsum = 0.0;
    size_t max_idx = 0;
    for (size_t i = 0; i < n_actions; ++i) {
        target_f[i] = static_cast<float>(target_d[i] / sum_all);
        if (!std::isfinite(target_f[i]) || target_f[i] < 0.0f) {
            target_f[i] = 0.0f;
        }
        fsum += static_cast<double>(target_f[i]);
        if (target_f[i] > target_f[max_idx]) {
            max_idx = i;
        }
    }
    if (!(fsum > 0.0) || !std::isfinite(fsum)) {
        const float u = 1.0f / static_cast<float>(n_actions);
        std::fill(target_f.begin(), target_f.end(), u);
    } else {
        target_f[max_idx] = std::max(0.0f, static_cast<float>(static_cast<double>(target_f[max_idx]) + (1.0 - fsum)));
    }
    return target_f;
}

uint32_t NeuralSearchAgent::ChooseActionIndex(const DecisionContext& ctx) {
    last_policy_mask_ = 0.0f;
    last_policy_target_.clear();

    if (ctx.legal_actions.empty()) {
        return 0;
    }
    // M16: N_legal == 1 fast early exit (skip pointless model forward pass)
    if (ctx.legal_actions.size() == 1) {
        loop_.Record(ctx, ctx.legal_actions[0]);
        return 0;
    }
    if (!model_ || !model_->IsLoaded()) {
        return 0;
    }

    const bool searchable =
        (ctx.type == DecisionType::IdleCmd ||
         ctx.type == DecisionType::BattleCmd ||
         ctx.type == DecisionType::SelectChain ||
         ctx.type == DecisionType::SelectPlace);

    if (!searchable || !bound_cfg_ || !bound_prefix_) {
        const uint32_t chosen = fallback_.ChooseActionIndex(ctx);
        loop_.Record(ctx, ctx.legal_actions[chosen]);
        return chosen;
    }

    const auto t0 = std::chrono::steady_clock::now();
    ++search_calls_;

    // Root Policy evaluation to form prior P(a) and select Top-K candidates
    const TensorObservation root_obs = encoder_.Encode(ctx, ctx.belief);
    OnnxEvalResult root_eval = model_->Evaluate(root_obs);
    ++inferences_run_;
    total_infer_ms_ += root_eval.infer_ms;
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

    // Symmetry Action Folding over unordered zones (HAND/GRAVE/REMOVED/EXTRA/DECK)
    const bool allow_fold =
        (ctx.type == DecisionType::IdleCmd ||
         ctx.type == DecisionType::BattleCmd ||
         ctx.type == DecisionType::SelectChain);

    struct FoldGroup {
        uint32_t rep_idx = 0;
        float rep_logit = -1e30f;
        std::vector<uint32_t> members;
        double group_lse_logit = 0.0;
    };

    std::map<ActionFoldKey, size_t> key_to_group;
    std::vector<FoldGroup> groups;
    groups.reserve(ctx.legal_actions.size());

    for (uint32_t i = 0; i < static_cast<uint32_t>(ctx.legal_actions.size()); ++i) {
        const auto& act = ctx.legal_actions[i];
        ActionFoldKey key;
        if (allow_fold && act.card_code != 0 && IsUnorderedZoneLocation(act.location)) {
            key.foldable = true;
            key.category = act.category;
            key.card_code = act.card_code;
            key.desc_id = act.desc_id;
            key.location = act.location;
            key.unique_idx = 0;
        } else {
            key.foldable = false;
            key.category = act.category;
            key.card_code = act.card_code;
            key.desc_id = act.desc_id;
            key.location = act.location;
            key.unique_idx = i;
        }

        const float logit = root_eval.logits[i];
        auto it = key_to_group.find(key);
        if (it == key_to_group.end()) {
            FoldGroup g;
            g.rep_idx = i;
            g.rep_logit = logit;
            g.members.push_back(i);
            key_to_group.emplace(std::move(key), groups.size());
            groups.push_back(std::move(g));
        } else {
            FoldGroup& g = groups[it->second];
            g.members.push_back(i);
            if (logit > g.rep_logit) {
                g.rep_logit = logit;
                g.rep_idx = i;
            }
        }
    }

    if (groups.size() < ctx.legal_actions.size()) {
        folded_actions_ += static_cast<uint64_t>(ctx.legal_actions.size() - groups.size());
    }

    // Forced-Move Elision: only one equivalence class remains -> zero PUCT simulations.
    if (groups.size() == 1) {
        const uint32_t best_idx = groups[0].rep_idx;
        ++elided_searches_;
        if (penalized && best_idx != raw_top) {
            ++loop_breaks_;
        }
        loop_.Record(ctx, ctx.legal_actions[best_idx]);
        const auto t1 = std::chrono::steady_clock::now();
        total_search_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
        return best_idx;
    }

    // Aggregate probability mass per equivalence class via numerically stable log-sum-exp.
    std::vector<double> group_lse_logits(groups.size(), 0.0);
    std::vector<std::vector<uint32_t>> group_members(groups.size());
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        auto& g = groups[gi];
        double sum_exp = 0.0;
        for (uint32_t mi : g.members) {
            const double diff = static_cast<double>(root_eval.logits[mi]) - static_cast<double>(g.rep_logit);
            sum_exp += (diff < -60.0) ? 0.0 : std::exp(diff);
        }
        g.group_lse_logit = static_cast<double>(g.rep_logit) + std::log(std::max(sum_exp, 1e-12));
        group_lse_logits[gi] = g.group_lse_logit;
        group_members[gi] = g.members;
    }

    // M16: KataGo Playout Cap Randomization (PCR) Fast Playout branch
    const float pcr_prob = std::clamp(cfg_.pcr_full_prob, 0.0f, 1.0f);
    if (pcr_prob < 1.0f) {
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        if (u01(rng_) >= pcr_prob) {
            uint32_t chosen = 0;
            if (cfg_.pcr_fast_temp <= 1e-4f) {
                float best_l = root_eval.logits[0];
                for (uint32_t i = 1; i < static_cast<uint32_t>(root_eval.logits.size()); ++i) {
                    if (root_eval.logits[i] > best_l) {
                        best_l = root_eval.logits[i];
                        chosen = i;
                    }
                }
            } else {
                const double inv_t = 1.0 / static_cast<double>(cfg_.pcr_fast_temp);
                double max_sl = -std::numeric_limits<double>::infinity();
                for (float lv : root_eval.logits) {
                    const double sl = static_cast<double>(lv) * inv_t;
                    if (std::isfinite(sl) && sl > max_sl) {
                        max_sl = sl;
                    }
                }
                std::vector<double> weights(root_eval.logits.size(), 0.0);
                double w_sum = 0.0;
                for (size_t i = 0; i < root_eval.logits.size(); ++i) {
                    const double sl = static_cast<double>(root_eval.logits[i]) * inv_t;
                    const double diff = sl - max_sl;
                    const double w = (std::isfinite(diff) && diff >= -60.0) ? std::exp(diff) : 0.0;
                    weights[i] = w;
                    w_sum += w;
                }
                if (w_sum > 0.0 && std::isfinite(w_sum)) {
                    std::discrete_distribution<uint32_t> dist(weights.begin(), weights.end());
                    chosen = dist(rng_);
                } else {
                    chosen = raw_top;
                }
            }
            ++pcr_fast_steps_;
            last_policy_mask_ = 0.0f;
            last_policy_target_.clear();
            if (penalized && chosen != raw_top) {
                ++loop_breaks_;
            }
            loop_.Record(ctx, ctx.legal_actions[chosen]);
            const auto t1 = std::chrono::steady_clock::now();
            total_search_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
            return chosen;
        }
    }

    // Full Search branch
    ++pcr_full_steps_;

    DuelConfig look_cfg = *bound_cfg_;
    look_cfg.record_actions = false;
    look_cfg.fast_rollout_mode = true;
    look_cfg.eval_belief = false;
    look_cfg.on_decision = nullptr;

    const uint32_t steps = 1U + cfg_.lookahead_steps;
    const uint32_t cf_ht_code =
        (ctx.type == DecisionType::IdleCmd) ? PickCounterfactualHandtrap(ctx.belief, 0.35) : 0U;
    const double cf_w = std::clamp(static_cast<double>(cfg_.counterfactual_weight), 0.0, 0.9);
    const double root_win_prior = std::clamp(0.5 * (static_cast<double>(root_eval.value) + 1.0), 0.0, 1.0);

    auto run_single_sim = [&](uint32_t cand, uint32_t sim_idx, uint32_t prev_visits, bool& out_use_cf) -> double {
        out_use_cf = (cf_ht_code != 0U) &&
                     (cf_w > 0.0) &&
                     (prev_visits > 0) &&
                     ((prev_visits % 2U) == 1U) &&
                     IsHandtrapVulnerableAction(ctx.legal_actions[cand], ir_db_);

        const uint32_t det_seed = cfg_.seed ^
                                  (static_cast<uint32_t>(search_calls_) * 2654435761U) ^
                                  (sim_idx * 40503U) ^ (cand * 12289U) ^
                                  (out_use_cf ? 0xC001FACEU : 0U);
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
            out_use_cf ? cf_ht_code : 0U);
        inferences_run_ += sim_p0.InferencesRun() + sim_p1.InferencesRun();
        total_infer_ms_ += sim_p0.TotalInferMs() + sim_p1.TotalInferMs();
        ++leaf_evals_;

        double leaf_val = 0.5;
        if (r.winner == static_cast<int>(ctx.player)) {
            leaf_val = 1.0;
        } else if (r.winner != -1) {
            leaf_val = 0.0;
        } else if (r.has_sample_context) {
            DecisionContext leaf_ctx = r.sample_context;
            leaf_ctx.public_history = &r.sample_history;
            const uint64_t leaf_hash = ComputeCanonicalStateHash(leaf_ctx, ctx.belief);
            auto tt_it = leaf_tt_.find(leaf_hash);
            if (tt_it != leaf_tt_.end()) {
                leaf_val = tt_it->second;
                ++tt_hits_;
            } else {
                const TensorObservation leaf_obs = encoder_.Encode(leaf_ctx, ctx.belief);
                const OnnxEvalResult leaf_eval = model_->Evaluate(leaf_obs);
                ++inferences_run_;
                total_infer_ms_ += leaf_eval.infer_ms;
                leaf_val = std::clamp(0.5 * (static_cast<double>(leaf_eval.value) + 1.0), 0.0, 1.0);
                if (leaf_tt_.size() >= kMaxLeafTTEntries) {
                    leaf_tt_.clear();
                }
                leaf_tt_.emplace(leaf_hash, leaf_val);
            }
        }
        return leaf_val;
    };

    // M16: Gumbel AlphaZero (Sequential Halving + Completed-Q dense policy target)
    if (cfg_.root_search_mode == "gumbel") {
        const size_t n_groups = groups.size();
        const size_t m_init = std::min<size_t>(n_groups, std::max<uint32_t>(1U, cfg_.gumbel_max_considered));
        std::uniform_real_distribution<double> ug(1e-7, 1.0 - 1e-7);
        std::vector<double> gumbel_noise(n_groups, 0.0);
        for (size_t k = 0; k < n_groups; ++k) {
            const double u = ug(rng_);
            gumbel_noise[k] = -std::log(-std::log(u));
        }

        std::vector<size_t> active(n_groups);
        std::iota(active.begin(), active.end(), 0U);
        std::sort(active.begin(), active.end(), [&](size_t a, size_t b) {
            return (gumbel_noise[a] + group_lse_logits[a]) > (gumbel_noise[b] + group_lse_logits[b]);
        });
        active.resize(m_init);

        uint32_t phases = 1U;
        for (size_t cap = 2U; cap < m_init; cap <<= 1U) {
            ++phases;
        }
        const uint32_t budget = (cfg_.search_budget > 0)
                                    ? cfg_.search_budget
                                    : std::max<uint32_t>(1U, cfg_.determinizations * static_cast<uint32_t>(m_init));

        std::vector<uint32_t> visit_count(n_groups, 0U);
        std::vector<double> reg_sum(n_groups, 0.0);
        std::vector<uint32_t> reg_cnt(n_groups, 0U);
        std::vector<double> cf_sum(n_groups, 0.0);
        std::vector<uint32_t> cf_cnt(n_groups, 0U);

        auto compute_group_q = [&](size_t k) -> double {
            if (visit_count[k] == 0U) {
                return root_win_prior;
            }
            const double reg_q = (reg_cnt[k] > 0U)
                                     ? (reg_sum[k] / static_cast<double>(reg_cnt[k]))
                                     : root_win_prior;
            if (cf_cnt[k] == 0U) {
                return reg_q;
            }
            const double cf_q = cf_sum[k] / static_cast<double>(cf_cnt[k]);
            if (reg_cnt[k] == 0U) {
                return cf_q;
            }
            return (1.0 - cf_w) * reg_q + cf_w * cf_q;
        };

        auto current_max_n = [&]() -> uint32_t {
            uint32_t mn = 0U;
            for (uint32_t v : visit_count) {
                if (v > mn) {
                    mn = v;
                }
            }
            return mn;
        };

        uint32_t total_visits = 0U;
        bool timed_out = false;
        for (uint32_t p = 0U; p < phases && !timed_out; ++p) {
            const size_t mp = active.size();
            if (mp <= 1U) {
                break;
            }
            if (total_visits >= budget) {
                break;
            }
            const uint32_t rem_budget = budget - total_visits;
            const uint32_t stages_left = phases - p;
            const uint32_t stage_budget =
                std::max<uint32_t>(static_cast<uint32_t>(mp), (rem_budget + stages_left - 1U) / stages_left);
            const uint32_t sims_per_cand =
                std::max<uint32_t>(1U, stage_budget / static_cast<uint32_t>(mp));

            for (uint32_t s = 0U; s < sims_per_cand && !timed_out; ++s) {
                for (size_t gi : active) {
                    if (total_visits >= budget) {
                        break;
                    }
                    if (cfg_.max_search_ms > 0.0 && total_visits > 0U) {
                        const auto now = std::chrono::steady_clock::now();
                        const double elapsed_ms = std::chrono::duration<double, std::milli>(now - t0).count();
                        if (elapsed_ms >= cfg_.max_search_ms) {
                            timed_out = true;
                            ++full_step_timeouts_;
                            break;
                        }
                    }
                    bool use_cf = false;
                    const double leaf_val = run_single_sim(groups[gi].rep_idx, total_visits, visit_count[gi], use_cf);
                    ++visit_count[gi];
                    ++total_visits;
                    if (use_cf) {
                        cf_sum[gi] += leaf_val;
                        ++cf_cnt[gi];
                    } else {
                        reg_sum[gi] += leaf_val;
                        ++reg_cnt[gi];
                    }
                }
                if (total_visits >= budget) {
                    break;
                }
            }

            if (active.size() > 1U && !timed_out) {
                const double sigma_coeff =
                    (std::max(0.0, static_cast<double>(cfg_.gumbel_c_visit)) + static_cast<double>(current_max_n())) *
                    std::max(0.0, static_cast<double>(cfg_.gumbel_c_scale));
                std::sort(active.begin(), active.end(), [&](size_t a, size_t b) {
                    const double sa = gumbel_noise[a] + group_lse_logits[a] + sigma_coeff * compute_group_q(a);
                    const double sb = gumbel_noise[b] + group_lse_logits[b] + sigma_coeff * compute_group_q(b);
                    return sa > sb;
                });
                const size_t keep = (p + 1U >= phases) ? 1U : ((active.size() + 1U) / 2U);
                active.resize(keep);
            }
        }

        if (active.size() > 1U) {
            const double sigma_coeff =
                (std::max(0.0, static_cast<double>(cfg_.gumbel_c_visit)) + static_cast<double>(current_max_n())) *
                std::max(0.0, static_cast<double>(cfg_.gumbel_c_scale));
            std::sort(active.begin(), active.end(), [&](size_t a, size_t b) {
                const double sa = gumbel_noise[a] + group_lse_logits[a] + sigma_coeff * compute_group_q(a);
                const double sb = gumbel_noise[b] + group_lse_logits[b] + sigma_coeff * compute_group_q(b);
                return sa > sb;
            });
            active.resize(1U);
        }

        total_puct_sims_ += total_visits;

        std::vector<double> q_hat(n_groups, root_win_prior);
        for (size_t k = 0; k < n_groups; ++k) {
            if (visit_count[k] > 0U) {
                q_hat[k] = compute_group_q(k);
            }
        }

        last_policy_target_ = ComputeGumbelCompletedQTarget(
            group_lse_logits,
            visit_count,
            q_hat,
            static_cast<double>(root_eval.value),
            group_members,
            root_eval.logits,
            cfg_.gumbel_c_visit,
            cfg_.gumbel_c_scale);
        last_policy_mask_ = 1.0f;

        const uint32_t best_idx = groups[active[0]].rep_idx;
        if (penalized && best_idx != raw_top) {
            ++loop_breaks_;
        }
        loop_.Record(ctx, ctx.legal_actions[best_idx]);

        const auto t1 = std::chrono::steady_clock::now();
        total_search_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
        return best_idx;
    }

    // Legacy PUCT branch (100% preserved default behavior)
    std::vector<size_t> group_order(groups.size());
    std::iota(group_order.begin(), group_order.end(), 0U);
    std::sort(group_order.begin(), group_order.end(), [&](size_t a, size_t b) {
        return groups[a].group_lse_logit > groups[b].group_lse_logit;
    });

    const size_t k_cands = std::min<size_t>(group_order.size(), std::max<uint32_t>(1, cfg_.max_candidates));
    group_order.resize(k_cands);

    std::vector<uint32_t> order(k_cands, 0U);
    for (size_t i = 0; i < k_cands; ++i) {
        order[i] = groups[group_order[i]].rep_idx;
    }

    // Normalized softmax prior P(a) over Top-K equivalence-class aggregated logits.
    double max_logit = groups[group_order[0]].group_lse_logit;
    for (size_t i = 1; i < k_cands; ++i) {
        max_logit = std::max(max_logit, groups[group_order[i]].group_lse_logit);
    }
    std::vector<double> priors(k_cands, 0.0);
    double prior_sum = 0.0;
    for (size_t i = 0; i < k_cands; ++i) {
        const double v = std::exp(std::clamp(
            groups[group_order[i]].group_lse_logit - max_logit, -20.0, 20.0));
        priors[i] = v;
        prior_sum += v;
    }
    for (size_t i = 0; i < k_cands; ++i) {
        priors[i] = (prior_sum > 0.0) ? (priors[i] / prior_sum) : (1.0 / static_cast<double>(k_cands));
    }

    const uint32_t budget = (cfg_.search_budget > 0)
                                ? cfg_.search_budget
                                : std::max<uint32_t>(1U, cfg_.determinizations * static_cast<uint32_t>(k_cands));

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
                ++full_step_timeouts_;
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

        bool use_cf = false;
        const double leaf_val = run_single_sim(order[sel], sim, visits[sel], use_cf);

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

    total_puct_sims_ += total_visits;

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

    last_policy_mask_ = 1.0f;
    last_policy_target_.clear();

    const uint32_t best_idx = order[best_sel];
    if (penalized && best_idx != raw_top) {
        ++loop_breaks_;
    }
    loop_.Record(ctx, ctx.legal_actions[best_idx]);

    const auto t1 = std::chrono::steady_clock::now();
    total_search_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
    return best_idx;
}

MoveAdvice NeuralSearchAgent::EvaluateAdvice(const DecisionContext& ctx, uint32_t top_k) const {
    MoveAdvice advice;
    if (ctx.legal_actions.empty()) {
        return advice;
    }
    if (!model_ || !model_->IsLoaded()) {
        return fallback_.EvaluateAdvice(ctx, top_k);
    }

    const auto t0 = std::chrono::steady_clock::now();
    const size_t n = ctx.legal_actions.size();
    const uint32_t req_k = std::max<uint32_t>(1U, top_k);

    const TensorObservation root_obs = encoder_.Encode(ctx, ctx.belief);
    OnnxEvalResult root_eval = model_->Evaluate(root_obs);
    advice.root_value = std::isfinite(root_eval.value) ? std::clamp(root_eval.value, -1.0f, 1.0f) : 0.0f;
    advice.root_win_prob = std::clamp(0.5 * (static_cast<double>(advice.root_value) + 1.0), 0.0, 1.0);

    if (root_eval.logits.size() != n) {
        return fallback_.EvaluateAdvice(ctx, req_k);
    }

    // Symmetry Action Folding over unordered zones (HAND/GRAVE/REMOVED/EXTRA/DECK)
    const bool allow_fold =
        (ctx.type == DecisionType::IdleCmd ||
         ctx.type == DecisionType::BattleCmd ||
         ctx.type == DecisionType::SelectChain);

    struct FoldGroup {
        uint32_t rep_idx = 0;
        float rep_logit = -1e30f;
        std::vector<uint32_t> members;
        double group_lse_logit = 0.0;
    };

    std::map<ActionFoldKey, size_t> key_to_group;
    std::vector<FoldGroup> groups;
    groups.reserve(n);

    for (uint32_t i = 0; i < static_cast<uint32_t>(n); ++i) {
        const auto& act = ctx.legal_actions[i];
        ActionFoldKey key;
        if (allow_fold && act.card_code != 0 && IsUnorderedZoneLocation(act.location)) {
            key.foldable = true;
            key.category = act.category;
            key.card_code = act.card_code;
            key.desc_id = act.desc_id;
            key.location = act.location;
            key.unique_idx = 0;
        } else {
            key.foldable = false;
            key.category = act.category;
            key.card_code = act.card_code;
            key.desc_id = act.desc_id;
            key.location = act.location;
            key.unique_idx = i;
        }

        const float logit = std::isfinite(root_eval.logits[i]) ? root_eval.logits[i] : -1e9f;
        auto it = key_to_group.find(key);
        if (it == key_to_group.end()) {
            FoldGroup g;
            g.rep_idx = i;
            g.rep_logit = logit;
            g.members.push_back(i);
            key_to_group.emplace(std::move(key), groups.size());
            groups.push_back(std::move(g));
        } else {
            FoldGroup& g = groups[it->second];
            g.members.push_back(i);
            if (logit > g.rep_logit) {
                g.rep_logit = logit;
                g.rep_idx = i;
            }
        }
    }

    if (groups.size() < n) {
        advice.folded_actions = static_cast<uint64_t>(n - groups.size());
    }

    for (auto& g : groups) {
        double sum_exp = 0.0;
        for (uint32_t mi : g.members) {
            const float lv = std::isfinite(root_eval.logits[mi]) ? root_eval.logits[mi] : -1e9f;
            sum_exp += std::exp(std::clamp(
                static_cast<double>(lv - g.rep_logit), -20.0, 20.0));
        }
        g.group_lse_logit = static_cast<double>(g.rep_logit) + std::log(std::max(sum_exp, 1e-12));
    }

    std::vector<size_t> group_order(groups.size());
    std::iota(group_order.begin(), group_order.end(), 0U);
    std::stable_sort(group_order.begin(), group_order.end(), [&](size_t a, size_t b) {
        return groups[a].group_lse_logit > groups[b].group_lse_logit;
    });

    const size_t k_pool = std::min<size_t>(
        group_order.size(),
        std::max<size_t>(req_k, std::max<uint32_t>(1U, cfg_.max_candidates)));
    group_order.resize(k_pool);

    std::vector<uint32_t> order(k_pool, 0U);
    for (size_t i = 0; i < k_pool; ++i) {
        order[i] = groups[group_order[i]].rep_idx;
    }

    double max_logit = groups[group_order[0]].group_lse_logit;
    for (size_t i = 1; i < k_pool; ++i) {
        max_logit = std::max(max_logit, groups[group_order[i]].group_lse_logit);
    }
    std::vector<double> priors(k_pool, 0.0);
    double prior_sum = 0.0;
    for (size_t i = 0; i < k_pool; ++i) {
        const double v = std::exp(std::clamp(
            groups[group_order[i]].group_lse_logit - max_logit, -20.0, 20.0));
        priors[i] = v;
        prior_sum += v;
    }
    for (size_t i = 0; i < k_pool; ++i) {
        priors[i] = (prior_sum > 0.0) ? (priors[i] / prior_sum) : (1.0 / static_cast<double>(k_pool));
    }

    std::vector<uint32_t> visits(k_pool, 0);
    std::vector<double> reg_sum(k_pool, 0.0);
    std::vector<uint32_t> reg_cnt(k_pool, 0);
    std::vector<double> cf_sum(k_pool, 0.0);
    std::vector<uint32_t> cf_cnt(k_pool, 0);
    const double cf_w = std::clamp(static_cast<double>(cfg_.counterfactual_weight), 0.0, 0.9);

    auto compute_q = [&](size_t i) -> double {
        if (visits[i] == 0) {
            return advice.root_win_prob;
        }
        const double reg_q = (reg_cnt[i] > 0) ? (reg_sum[i] / static_cast<double>(reg_cnt[i])) : advice.root_win_prob;
        if (cf_cnt[i] == 0) {
            return reg_q;
        }
        const double cf_q = cf_sum[i] / static_cast<double>(cf_cnt[i]);
        if (reg_cnt[i] == 0) {
            return cf_q;
        }
        return (1.0 - cf_w) * reg_q + cf_w * cf_q;
    };

    const bool searchable =
        (ctx.type == DecisionType::IdleCmd ||
         ctx.type == DecisionType::BattleCmd ||
         ctx.type == DecisionType::SelectChain ||
         ctx.type == DecisionType::SelectPlace);

    if (searchable && k_pool > 1 && bound_cfg_ && bound_prefix_) {
        DuelConfig look_cfg = *bound_cfg_;
        look_cfg.record_actions = false;
        look_cfg.fast_rollout_mode = true;
        look_cfg.eval_belief = false;
        look_cfg.on_decision = nullptr;

        const uint32_t budget = (cfg_.search_budget > 0)
                                    ? cfg_.search_budget
                                    : std::max<uint32_t>(1U, cfg_.determinizations * static_cast<uint32_t>(k_pool));
        const uint32_t steps = 1U + cfg_.lookahead_steps;
        const uint32_t cf_ht_code =
            (ctx.type == DecisionType::IdleCmd) ? PickCounterfactualHandtrap(ctx.belief, 0.35) : 0U;

        std::unordered_map<uint64_t, double> local_tt;
        uint32_t total_visits = 0;
        for (uint32_t sim = 0; sim < budget; ++sim) {
            if (cfg_.max_search_ms > 0.0 && sim > 0) {
                const auto now = std::chrono::steady_clock::now();
                const double elapsed_ms = std::chrono::duration<double, std::milli>(now - t0).count();
                if (elapsed_ms >= cfg_.max_search_ms) {
                    break;
                }
            }

            size_t sel = 0;
            double best_ucb = -1e9;
            const double sqrt_total = std::sqrt(static_cast<double>(total_visits) + 1.0);
            for (size_t i = 0; i < k_pool; ++i) {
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
                                      (static_cast<uint32_t>(search_calls_ + 1) * 2654435761U) ^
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

            double leaf_val = 0.5;
            if (r.winner == static_cast<int>(ctx.player)) {
                leaf_val = 1.0;
            } else if (r.winner != -1) {
                leaf_val = 0.0;
            } else if (r.has_sample_context) {
                DecisionContext leaf_ctx = r.sample_context;
                leaf_ctx.public_history = &r.sample_history;
                const uint64_t leaf_hash = ComputeCanonicalStateHash(leaf_ctx, ctx.belief);
                auto shared_it = leaf_tt_.find(leaf_hash);
                auto local_it = local_tt.find(leaf_hash);
                if (shared_it != leaf_tt_.end()) {
                    leaf_val = shared_it->second;
                    ++advice.tt_hits;
                } else if (local_it != local_tt.end()) {
                    leaf_val = local_it->second;
                    ++advice.tt_hits;
                } else {
                    const TensorObservation leaf_obs = encoder_.Encode(leaf_ctx, ctx.belief);
                    const OnnxEvalResult leaf_eval = model_->Evaluate(leaf_obs);
                    leaf_val = std::clamp(0.5 * (static_cast<double>(leaf_eval.value) + 1.0), 0.0, 1.0);
                    if (local_tt.size() < kMaxLeafTTEntries) {
                        local_tt.emplace(leaf_hash, leaf_val);
                    }
                }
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
    }

    std::vector<size_t> rank(k_pool);
    std::iota(rank.begin(), rank.end(), 0U);
    std::stable_sort(rank.begin(), rank.end(), [&](size_t a, size_t b) {
        if (visits[a] != visits[b]) return visits[a] > visits[b];
        const double qa = compute_q(a) + 1e-4 * priors[a];
        const double qb = compute_q(b) + 1e-4 * priors[b];
        if (qa != qb) return qa > qb;
        return priors[a] > priors[b];
    });

    const size_t out_k = std::min<size_t>(k_pool, req_k);
    advice.recommended_index = order[rank[0]];
    advice.top_candidates.reserve(out_k);
    for (size_t i = 0; i < out_k; ++i) {
        const size_t slot = rank[i];
        const uint32_t ai = order[slot];
        const auto& act = ctx.legal_actions[ai];
        ActionAdviceItem item;
        item.action_id = act.action_id;
        item.category = act.category;
        item.card_code = act.card_code;
        item.desc_id = act.desc_id;
        item.location = act.location;
        item.sequence = act.sequence;
        item.logit = std::isfinite(root_eval.logits[ai]) ? root_eval.logits[ai] : -1e9f;
        item.prior = priors[slot];
        item.q_value = compute_q(slot);
        item.visits = visits[slot];
        advice.top_candidates.push_back(std::move(item));
    }

    const auto t1 = std::chrono::steady_clock::now();
    advice.search_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return advice;
}

} // namespace ygo_ai
