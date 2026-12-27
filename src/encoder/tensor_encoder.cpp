#include "encoder/tensor_encoder.h"

#include "common.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace ygo_ai {

namespace {

float Sanitize(float v) {
    return std::isfinite(v) ? v : 0.0f;
}

float ClampF(float v, float lo, float hi) {
    if (!std::isfinite(v)) {
        return 0.0f;
    }
    return std::clamp(v, lo, hi);
}

float Round4(float v) {
    const float s = Sanitize(v);
    return std::round(s * 10000.0f) * 0.0001f;
}

int ZoneIndex(uint8_t loc) {
    switch (loc) {
    case LOCATION_HAND: return 0;
    case LOCATION_MZONE: return 1;
    case LOCATION_SZONE: return 2;
    case LOCATION_GRAVE: return 3;
    case LOCATION_REMOVED: return 4;
    case LOCATION_EXTRA: return 5;
    default: return -1;
    }
}

int PhaseIndex(uint16_t phase) {
    switch (phase) {
    case PHASE_DRAW: return 0;
    case PHASE_STANDBY: return 1;
    case PHASE_MAIN1: return 2;
    case PHASE_BATTLE_START:
    case PHASE_BATTLE_STEP:
    case PHASE_DAMAGE:
    case PHASE_DAMAGE_CAL:
    case PHASE_BATTLE:
        return 3;
    case PHASE_MAIN2: return 4;
    case PHASE_END: return 5;
    default: return -1;
    }
}

int DecisionTypeGroup(DecisionType t) {
    switch (t) {
    case DecisionType::IdleCmd: return 0;
    case DecisionType::BattleCmd: return 1;
    case DecisionType::SelectChain: return 2;
    case DecisionType::SelectCard:
    case DecisionType::SelectTribute:
    case DecisionType::SelectUnselectCard:
        return 3;
    case DecisionType::SelectPlace:
    case DecisionType::SelectDisfield:
        return 4;
    case DecisionType::SelectYesNo:
    case DecisionType::SelectEffectYN:
        return 5;
    default:
        return 6;
    }
}

bool HasStringTag(const std::vector<std::string>& tags, const char* target) {
    return std::find(tags.begin(), tags.end(), target) != tags.end();
}

bool HasAnySpecialSummonOp(const CardIR& ir) {
    return ir.HasOpAction("SPECIAL_SUMMON") ||
           ir.HasOpAction("SPECIAL_SUMMON_FROM_DECK") ||
           ir.HasOpAction("SPECIAL_SUMMON_FROM_GRAVE") ||
           ir.HasOpAction("SPECIAL_SUMMON_FROM_HAND");
}

bool HasAnyNegateOp(const CardIR& ir) {
    return ir.HasOpAction("NEGATE_ACTIVATION") || ir.HasOpAction("NEGATE_EFFECT");
}

float ConfidenceValue(const std::string& conf) {
    if (conf == "full") return 1.0f;
    if (conf == "partial") return 0.5f;
    return 0.0f;
}

float GetBeliefProb(const BeliefSnapshot* belief, const char* tag) {
    if (!belief) {
        return 0.0f;
    }
    for (const auto& hb : belief->handtrap_beliefs) {
        if (hb.archetype_tag == tag) {
            return ClampF(static_cast<float>(hb.probability), 0.0f, 1.0f);
        }
    }
    return 0.0f;
}

template <size_t N>
nlohmann::json ArrayToJson(const std::array<float, N>& arr) {
    nlohmann::json j = nlohmann::json::array();
    for (size_t i = 0; i < N; ++i) {
        j.push_back(Round4(arr[i]));
    }
    return j;
}

bool ContainsCode(const std::vector<uint32_t>& codes, uint32_t code) {
    if (code == 0) {
        return false;
    }
    return std::find(codes.begin(), codes.end(), code) != codes.end();
}

} // namespace

nlohmann::json TensorObservation::ToJson() const {
    nlohmann::json entities = nlohmann::json::array();
    for (const auto& e : entity_feats) {
        entities.push_back(ArrayToJson(e));
    }
    nlohmann::json actions = nlohmann::json::array();
    for (const auto& a : action_feats) {
        actions.push_back(ArrayToJson(a));
    }
    nlohmann::json history = nlohmann::json::array();
    for (const auto& h : history_feats) {
        history.push_back(ArrayToJson(h));
    }
    return {
        {"global", ArrayToJson(global_feats)},
        {"entities", std::move(entities)},
        {"actions", std::move(actions)},
        {"history", std::move(history)},
        {"entity_card_ids", entity_card_ids},
        {"action_card_ids", action_card_ids}
    };
}

TensorEncoder::TensorEncoder(const CardIRDatabase* ir_db)
    : ir_db_(ir_db) {}

std::array<float, kGlobalFeatDim> TensorEncoder::EncodeGlobal(
    const DecisionContext& ctx,
    const BeliefSnapshot* belief) const {
    std::array<float, kGlobalFeatDim> g{};
    const FullDuelState& st = ctx.state;
    const uint8_t me = (st.perspective_player <= 1) ? st.perspective_player : 0;
    const uint8_t opp = static_cast<uint8_t>(1 - me);

    // 0..2: normalized LP
    g[0] = ClampF(static_cast<float>(st.lp[me]) / 8000.0f, 0.0f, 2.0f);
    g[1] = ClampF(static_cast<float>(st.lp[opp]) / 8000.0f, 0.0f, 2.0f);
    g[2] = ClampF(static_cast<float>(st.lp[me] - st.lp[opp]) / 8000.0f, -2.0f, 2.0f);

    // 3..5: turn & seat metadata
    g[3] = ClampF(static_cast<float>(std::min<uint32_t>(st.turn_count, 20)) / 20.0f, 0.0f, 1.0f);
    g[4] = (st.turn_player == me) ? 1.0f : 0.0f;
    g[5] = (me == 0) ? 1.0f : 0.0f;

    // 6..11: phase one-hot (DP, SP, M1, BP, M2, EP)
    const int p_idx = PhaseIndex(st.phase);
    if (p_idx >= 0) {
        g[6 + static_cast<size_t>(p_idx)] = 1.0f;
    }

    // Count zones strictly from perspective-visible state
    uint32_t my_hand = 0, my_extra = 0, my_grave = 0, my_banished = 0;
    uint32_t opp_hand = 0, opp_extra = 0, opp_grave = 0, opp_banished = 0;
    uint32_t opp_facedown_field = 0;
    for (const auto& c : st.field_cards) {
        const bool is_me = (c.controller == me);
        switch (c.location) {
        case LOCATION_HAND:
            if (is_me) ++my_hand; else ++opp_hand;
            break;
        case LOCATION_EXTRA:
            if (is_me) ++my_extra; else ++opp_extra;
            break;
        case LOCATION_GRAVE:
            if (is_me) ++my_grave; else ++opp_grave;
            break;
        case LOCATION_REMOVED:
            if (is_me) ++my_banished; else ++opp_banished;
            break;
        case LOCATION_MZONE:
        case LOCATION_SZONE:
            if (!is_me && c.is_masked) ++opp_facedown_field;
            break;
        default:
            break;
        }
    }

    // 12..16: self zone counts
    g[12] = ClampF(static_cast<float>(my_hand) / 10.0f, 0.0f, 2.0f);
    g[13] = ClampF(static_cast<float>(st.my_deck_multiset.size()) / 60.0f, 0.0f, 2.0f);
    g[14] = ClampF(static_cast<float>(my_extra) / 15.0f, 0.0f, 2.0f);
    g[15] = ClampF(static_cast<float>(my_grave) / 30.0f, 0.0f, 2.0f);
    g[16] = ClampF(static_cast<float>(my_banished) / 20.0f, 0.0f, 2.0f);

    // 17..21: opponent zone counts
    g[17] = ClampF(static_cast<float>(opp_hand) / 10.0f, 0.0f, 2.0f);
    g[18] = ClampF(static_cast<float>(st.opp_deck_count) / 60.0f, 0.0f, 2.0f);
    g[19] = ClampF(static_cast<float>(opp_extra) / 15.0f, 0.0f, 2.0f);
    g[20] = ClampF(static_cast<float>(opp_grave) / 30.0f, 0.0f, 2.0f);
    g[21] = ClampF(static_cast<float>(opp_banished) / 20.0f, 0.0f, 2.0f);

    // 22..24: chain depth & Nibiru summon counter
    g[22] = ClampF(static_cast<float>(st.current_chain.size()) / 6.0f, 0.0f, 1.0f);
    g[23] = ClampF(static_cast<float>(ctx.turn_summon_count) / 5.0f, 0.0f, 2.0f);
    g[24] = (ctx.turn_summon_count >= 5) ? 1.0f : 0.0f;

    // 25..31: L3 Belief features (slots 0..31 strictly preserved for backward compat)
    g[25] = GetBeliefProb(belief, "ASH_BLOSSOM_TYPE");
    g[26] = GetBeliefProb(belief, "MAXX_C_TYPE");
    g[27] = GetBeliefProb(belief, "IMPERM_VEILER_TYPE");
    g[28] = GetBeliefProb(belief, "NIBIRU_TYPE");
    g[29] = GetBeliefProb(belief, "DESTROY_HANDTRAP_TYPE");
    g[30] = ClampF(static_cast<float>(belief ? belief->opp_unknown_hand_count : opp_hand) / 10.0f, 0.0f, 2.0f);
    g[31] = ClampF(static_cast<float>(belief ? belief->opp_facedown_field_count : opp_facedown_field) / 10.0f, 0.0f, 2.0f);

    // 32..37: 6-axis opponent archetype threat profile (strictly public belief)
    if (belief) {
        g[32] = ClampF(belief->archetype_profile.reflect_threat, 0.0f, 1.0f);
        g[33] = ClampF(belief->archetype_profile.otk_threat, 0.0f, 1.0f);
        g[34] = ClampF(belief->archetype_profile.burn_ftk_threat, 0.0f, 1.0f);
        g[35] = ClampF(belief->archetype_profile.heavy_trap_threat, 0.0f, 1.0f);
        g[36] = ClampF(belief->archetype_profile.combo_meta_threat, 0.0f, 1.0f);
        g[37] = ClampF(belief->archetype_profile.handtrap_density, 0.0f, 1.0f);
    }

    // 38..47: public history aggregate features (recent K=16 events)
    if (ctx.public_history && !ctx.public_history->empty()) {
        const auto& hist = *ctx.public_history;
        const size_t start = (hist.size() > kMaxHistory) ? (hist.size() - kMaxHistory) : 0;
        const size_t n = hist.size() - start;
        uint32_t my_cnt = 0;
        uint32_t opp_cnt = 0;
        uint32_t chain_act_cnt = 0;
        uint32_t negate_cnt = 0;
        uint32_t attack_cnt = 0;
        uint32_t sp_summon_cnt = 0;
        uint32_t opp_ht_cnt = 0;
        std::unordered_map<uint32_t, uint32_t> code_counts;
        uint32_t max_same_code = 0;

        for (size_t i = start; i < hist.size(); ++i) {
            const auto& ev = hist[i];
            if (ev.actor == me) {
                ++my_cnt;
            } else {
                ++opp_cnt;
            }
            if (ev.event_kind == 0 && ev.chain_depth > 0) {
                ++chain_act_cnt;
            }
            if (ev.event_kind == 5) {
                ++negate_cnt;
            }
            if (ev.event_kind == 3) {
                ++attack_cnt;
            }
            if (ev.event_kind == 2) {
                ++sp_summon_cnt;
            }
            // Only inspect card_code on non-facedown (event_kind != 4) public events
            if (ev.event_kind != 4 && ev.card_code != 0) {
                const uint32_t c = ++code_counts[ev.card_code];
                if (c > max_same_code) {
                    max_same_code = c;
                }
                if (ev.actor != me && ir_db_) {
                    const CardIR* ir = ir_db_->Find(ev.card_code);
                    if (ir && ir->is_handtrap) {
                        ++opp_ht_cnt;
                    }
                }
            }
        }
        const float denom = static_cast<float>(std::max<size_t>(1, n));
        g[38] = ClampF(static_cast<float>(my_cnt) / denom, 0.0f, 1.0f);
        g[39] = ClampF(static_cast<float>(opp_cnt) / denom, 0.0f, 1.0f);
        g[40] = ClampF(static_cast<float>(chain_act_cnt) / denom, 0.0f, 1.0f);
        g[41] = ClampF(static_cast<float>(negate_cnt) / 4.0f, 0.0f, 1.0f);
        g[42] = ClampF(static_cast<float>(attack_cnt) / 6.0f, 0.0f, 1.0f);
        g[43] = ClampF(static_cast<float>(sp_summon_cnt) / 8.0f, 0.0f, 1.0f);
        g[44] = ClampF(static_cast<float>(opp_ht_cnt) / 4.0f, 0.0f, 1.0f);
        g[45] = ClampF(static_cast<float>(max_same_code) / denom, 0.0f, 1.0f);
    }
    g[46] = ClampF(static_cast<float>(std::min<uint32_t>(st.turn_count, 12)) / 12.0f, 0.0f, 1.0f);
    const float lp_sum = static_cast<float>(std::max<int32_t>(1, st.lp[me] + st.lp[opp]));
    g[47] = ClampF(static_cast<float>(st.lp[me] - st.lp[opp]) / lp_sum, -1.0f, 1.0f);

    // 48..63: explicit LIFO chain ownership & public chain-top Card-IR tags (FoW safe: chain links are revealed)
    if (!st.current_chain.empty()) {
        const size_t cn = st.current_chain.size();
        uint32_t self_links = 0;
        uint32_t opp_links = 0;
        for (const auto& ch : st.current_chain) {
            if ((ch.triggering_player & 1U) == me) {
                ++self_links;
            } else {
                ++opp_links;
            }
        }
        const auto& top = st.current_chain.back();
        const bool top_is_self = ((top.triggering_player & 1U) == me);
        g[48] = 1.0f;
        g[49] = top_is_self ? 1.0f : 0.0f;
        g[50] = top_is_self ? 0.0f : 1.0f;
        g[51] = ClampF(static_cast<float>(self_links) / static_cast<float>(cn), 0.0f, 1.0f);
        g[52] = ClampF(static_cast<float>(opp_links) / static_cast<float>(cn), 0.0f, 1.0f);
        if (cn >= 2) {
            const auto& prev = st.current_chain[cn - 2];
            g[54] = ((prev.triggering_player & 1U) != me) ? 1.0f : 0.0f;
        }
        if (top.code != 0 && ir_db_) {
            if (const CardIR* ir = ir_db_->Find(top.code)) {
                g[55] = (ir->type & TYPE_MONSTER) ? 1.0f : 0.0f;
                g[56] = (ir->type & TYPE_SPELL) ? 1.0f : 0.0f;
                g[57] = (ir->type & TYPE_TRAP) ? 1.0f : 0.0f;
                g[58] = ir->is_handtrap ? 1.0f : 0.0f;
                g[59] = (ir->HasCategory("NEGATE") || ir->HasCategory("DISABLE") || HasAnyNegateOp(*ir)) ? 1.0f : 0.0f;
                g[60] = (ir->HasCategory("DESTROY") || ir->HasOpAction("DESTROY")) ? 1.0f : 0.0f;
                g[61] = (ir->HasOpAction("SEARCH_DECK") || ir->HasOpAction("DRAW")) ? 1.0f : 0.0f;
            }
        }
        const uint16_t tloc = top.triggering_location;
        g[62] = (tloc & (LOCATION_HAND | LOCATION_GRAVE | LOCATION_REMOVED)) ? 1.0f : 0.0f;
        g[63] = (tloc & (LOCATION_MZONE | LOCATION_SZONE)) ? 1.0f : 0.0f;
    }
    g[53] = (ctx.type == DecisionType::SelectChain) ? 1.0f : 0.0f;

    // 64..79: M13 selection intent semantics, constraints & candidate ownership distribution (FoW-safe)
    const uint32_t hmsg = ctx.hint_msg;
    const bool is_select_decision =
        (ctx.type == DecisionType::SelectCard ||
         ctx.type == DecisionType::SelectUnselectCard ||
         ctx.type == DecisionType::SelectTribute ||
         ctx.type == DecisionType::SelectSum ||
         ctx.type == DecisionType::SelectEffectYN ||
         ctx.type == DecisionType::SelectOption ||
         ctx.type == DecisionType::SelectYesNo ||
         ctx.type == DecisionType::SortCard ||
         ctx.type == DecisionType::SelectCounter);
    if (is_select_decision || hmsg != 0) {
        // 64..72: core HINTMSG_* semantic categories (ygopro-scripts constant.lua 500..575)
        g[64] = (hmsg == 502 || hmsg == 521) ? 1.0f : 0.0f;                               // DESTROY / DESREPLACE
        g[65] = (hmsg == 504 || hmsg == 501) ? 1.0f : 0.0f;                               // TOGRAVE / DISCARD
        g[66] = (hmsg == 506) ? 1.0f : 0.0f;                                              // ATOHAND
        g[67] = (hmsg == 509 || hmsg == 508 || hmsg == 527) ? 1.0f : 0.0f;                // SPSUMMON / SUMMON / TOFIELD
        g[68] = (hmsg == 503) ? 1.0f : 0.0f;                                              // REMOVE (banish)
        g[69] = (hmsg == 500 || hmsg == 531 || hmsg == 519 ||
                 ctx.type == DecisionType::SelectTribute) ? 1.0f : 0.0f;                  // RELEASE / TRIBUTE / REMOVEXYZ
        g[70] = (hmsg == 573) ? 1.0f : 0.0f;                                              // DISABLE / NEGATE
        g[71] = (hmsg == 505 || hmsg == 507) ? 1.0f : 0.0f;                               // RTOHAND / TODECK
        g[72] = (hmsg == 551 || hmsg == 550 || hmsg == 555 || hmsg == 556 ||
                 hmsg == 511 || hmsg == 512 || hmsg == 513 || hmsg == 533 ||
                 hmsg == 520 || hmsg == 518 || hmsg == 528 || hmsg == 510 ||
                 ctx.type == DecisionType::SelectEffectYN ||
                 ctx.type == DecisionType::SelectOption) ? 1.0f : 0.0f;                   // TARGET / EFFECT / OPTION / MATERIAL

        // 73..75: selection constraints
        g[73] = ClampF(static_cast<float>(ctx.min_select) / 5.0f, 0.0f, 1.0f);
        g[74] = ClampF(static_cast<float>(ctx.max_select) / 5.0f, 0.0f, 1.0f);
        g[75] = ctx.cancelable ? 1.0f : 0.0f;

        // 76..79: candidate ownership & zone distribution (pure self / pure opp / mixed / deck+gy+extra+removed)
        uint32_t self_c = ctx.cand_self_count;
        uint32_t opp_c = ctx.cand_opp_count;
        uint32_t dg_c = ctx.cand_deck_gy_count;
        if (self_c == 0 && opp_c == 0 && dg_c == 0) {
            for (const auto& act : ctx.legal_actions) {
                if (act.target_controller <= 1) {
                    if (act.target_controller == me) ++self_c;
                    else ++opp_c;
                }
                if (act.location == LOCATION_DECK || act.location == LOCATION_GRAVE ||
                    act.location == LOCATION_EXTRA || act.location == LOCATION_REMOVED) {
                    ++dg_c;
                }
            }
        }
        g[76] = (self_c > 0 && opp_c == 0) ? 1.0f : 0.0f;
        g[77] = (opp_c > 0 && self_c == 0) ? 1.0f : 0.0f;
        g[78] = (self_c > 0 && opp_c > 0) ? 1.0f : 0.0f;
        g[79] = (dg_c > 0) ? 1.0f : 0.0f;
    }

    for (float& v : g) {
        v = Sanitize(v);
    }
    return g;
}

std::array<float, kEntityFeatDim> TensorEncoder::EncodeEntity(
    const CardInstanceState& card,
    uint8_t perspective_player,
    const std::vector<uint32_t> (&used_hopt_codes)[2]) const {
    std::array<float, kEntityFeatDim> e{};
    const bool is_me = (card.controller == perspective_player);
    e[0] = is_me ? 1.0f : 0.0f;
    e[1] = is_me ? 0.0f : 1.0f;

    const int z_idx = ZoneIndex(card.location);
    if (z_idx >= 0) {
        e[2 + static_cast<size_t>(z_idx)] = 1.0f;
    }

    // Strict Fog-of-War invariant: hidden opponent cards emit ONLY anonymous placeholder.
    // Never query ir_db_ or expose any card-specific stats/position/code bits.
    if (!is_me && (card.is_masked || card.code == 0)) {
        e[8] = 1.0f;
        return e;
    }

    e[8] = 0.0f;
    e[9] = (card.position & POS_ATTACK) ? 1.0f : 0.0f;
    e[10] = (card.position & POS_FACEUP) ? 1.0f : 0.0f;
    e[11] = card.is_negated ? 1.0f : 0.0f;

    const CardIR* ir = (ir_db_ && card.code != 0) ? ir_db_->Find(card.code) : nullptr;
    const int32_t atk = (card.location == LOCATION_MZONE && card.attack >= 0)
                            ? card.attack
                            : (ir ? std::max<int32_t>(0, ir->atk) : 0);
    const int32_t def = (card.location == LOCATION_MZONE && card.defense >= 0)
                            ? card.defense
                            : (ir ? std::max<int32_t>(0, ir->def) : 0);
    e[12] = ClampF(static_cast<float>(atk) / 4000.0f, 0.0f, 2.0f);
    e[13] = ClampF(static_cast<float>(def) / 4000.0f, 0.0f, 2.0f);

    if (ir) {
        const uint32_t lvl = ir->level & 0xFFU;
        e[14] = ClampF(static_cast<float>(lvl) / 12.0f, 0.0f, 1.0f);
        e[15] = (ir->type & TYPE_MONSTER) ? 1.0f : 0.0f;
        e[16] = (ir->type & TYPE_SPELL) ? 1.0f : 0.0f;
        e[17] = (ir->type & TYPE_TRAP) ? 1.0f : 0.0f;
        e[18] = (ir->type & TYPE_EFFECT) ? 1.0f : 0.0f;
        e[19] = (ir->type & TYPE_XYZ) ? 1.0f : 0.0f;
        e[20] = (ir->type & TYPE_LINK) ? 1.0f : 0.0f;
        e[21] = (ir->type & TYPE_QUICKPLAY) ? 1.0f : 0.0f;
        e[22] = (ir->type & TYPE_COUNTER) ? 1.0f : 0.0f;

        e[23] = ir->is_handtrap ? 1.0f : 0.0f;
        e[24] = ir->has_hopt ? 1.0f : 0.0f;
        e[25] = ClampF(static_cast<float>(ir->effects.size()) / 6.0f, 0.0f, 1.0f);
        e[26] = ConfidenceValue(ir->parse_confidence);

        e[27] = ir->HasOpAction("SEARCH_DECK") ? 1.0f : 0.0f;
        e[28] = HasAnySpecialSummonOp(*ir) ? 1.0f : 0.0f;
        e[29] = ir->HasOpAction("DESTROY") ? 1.0f : 0.0f;
        e[30] = HasAnyNegateOp(*ir) ? 1.0f : 0.0f;
        e[31] = ir->HasOpAction("DRAW") ? 1.0f : 0.0f;
        e[32] = ir->HasOpAction("BANISH") ? 1.0f : 0.0f;
        e[33] = ir->HasOpAction("BOUNCE") ? 1.0f : 0.0f;
        e[34] = ir->HasOpAction("SEND_TO_GRAVE") ? 1.0f : 0.0f;
        e[35] = ir->HasOpAction("SET_CARD") ? 1.0f : 0.0f;

        e[36] = ir->HasBeneficialCost() ? 1.0f : 0.0f;
        e[37] = ir->HasCostAction("DISCARD") ? 1.0f : 0.0f;
        e[38] = ir->HasCostAction("PAY_LP") ? 1.0f : 0.0f;
        e[39] = ir->HasCostAction("DETACH_XYZ") ? 1.0f : 0.0f;
        e[40] = ir->HasCostAction("SEND_TO_GRAVE_FROM_HAND") ? 1.0f : 0.0f;
        e[41] = ir->HasCostAction("SEND_TO_GRAVE_FROM_FIELD") ? 1.0f : 0.0f;
        e[42] = ir->HasCostAction("SEND_TO_GRAVE_FROM_DECK") ? 1.0f : 0.0f;
        e[43] = (ir->HasCostAction("BANISH") || ir->HasCostAction("BANISH_FROM_GRAVE")) ? 1.0f : 0.0f;
        e[44] = ir->HasCostAction("TRIBUTE") ? 1.0f : 0.0f;
        e[45] = (ir->HasCategory("DESTROY") || HasStringTag(ir->bridge_tags, "DESTROY_TRIGGER")) ? 1.0f : 0.0f;
        e[46] = HasStringTag(ir->bridge_tags, "GY_FLOATER") ? 1.0f : 0.0f;
    }

    e[47] = ClampF(static_cast<float>(card.sequence) / 7.0f, 0.0f, 1.0f);
    // 48: runtime public HOPT flag (card code publicly activated this turn by card's controller)
    const uint8_t ctrl = (card.controller <= 1) ? card.controller : 0;
    e[48] = ContainsCode(used_hopt_codes[ctrl], card.code) ? 1.0f : 0.0f;
    for (float& v : e) {
        v = Sanitize(v);
    }
    return e;
}

std::array<float, kActionFeatDim> TensorEncoder::EncodeAction(
    const DecisionContext& ctx,
    const LegalAction& action) const {
    std::array<float, kActionFeatDim> a{};

    // 0..6: DecisionType group one-hot
    const int dt_idx = DecisionTypeGroup(ctx.type);
    if (dt_idx >= 0 && dt_idx < 7) {
        a[static_cast<size_t>(dt_idx)] = 1.0f;
    }

    // 7..15: action category flags
    const std::string& cat = action.category;
    if (cat == "summon") a[7] = 1.0f;
    else if (cat == "spsummon") a[8] = 1.0f;
    else if (cat == "activate") a[9] = 1.0f;
    else if (cat == "mset" || cat == "sset") a[10] = 1.0f;
    else if (cat == "attack") a[11] = 1.0f;
    else if (cat == "to_bp") a[12] = 1.0f;
    else if (cat == "to_ep" || cat == "to_m2") a[13] = 1.0f;
    else if (cat == "cancel" || cat == "finish" || cat == "no") a[14] = 1.0f;
    else a[15] = 1.0f;

    // 16..29: visible associated Card-IR v2 summary
    bool card_visible = (action.card_code != 0);
    if (card_visible) {
        // Guard against leaking hidden opponent card code if ever present in an action.
        // Only match masked opponent cards when the action targets that opponent slot
        // (never falsely mask the perspective player's own hand/field cards sharing loc/seq).
        const uint8_t me = (ctx.state.perspective_player <= 1) ? ctx.state.perspective_player : 0;
        const bool is_own_action = (action.target_controller == me) ||
                                   (action.target_controller == 0xFF &&
                                    (cat == "activate" || cat == "chain" || cat == "summon" ||
                                     cat == "spsummon" || cat == "mset" || cat == "sset" ||
                                     cat == "attack" || cat == "reposition"));
        if (!is_own_action) {
            for (const auto& c : ctx.state.field_cards) {
                if (c.controller != me && c.is_masked &&
                    c.location == action.location && c.sequence == action.sequence &&
                    (action.target_controller == 0xFF || c.controller == action.target_controller)) {
                    card_visible = false;
                    break;
                }
            }
        }
    }

    if (card_visible && ir_db_) {
        if (const CardIR* ir = ir_db_->Find(action.card_code)) {
            a[16] = 1.0f;
            a[17] = ClampF(static_cast<float>(std::max<int32_t>(0, ir->atk)) / 4000.0f, 0.0f, 2.0f);
            a[18] = ClampF(static_cast<float>(ir->level & 0xFFU) / 12.0f, 0.0f, 1.0f);
            a[19] = ir->is_handtrap ? 1.0f : 0.0f;
            a[20] = ir->HasBeneficialCost() ? 1.0f : 0.0f;
            a[21] = ir->HasOpAction("SEARCH_DECK") ? 1.0f : 0.0f;
            a[22] = HasAnySpecialSummonOp(*ir) ? 1.0f : 0.0f;
            a[23] = ir->HasOpAction("DESTROY") ? 1.0f : 0.0f;
            a[24] = HasAnyNegateOp(*ir) ? 1.0f : 0.0f;
            a[25] = ir->HasOpAction("DRAW") ? 1.0f : 0.0f;
            a[26] = ir->HasOpAction("BANISH") ? 1.0f : 0.0f;
            a[27] = ir->HasOpAction("BOUNCE") ? 1.0f : 0.0f;
            a[28] = ir->HasOpAction("SEND_TO_GRAVE") ? 1.0f : 0.0f;
            a[29] = ir->has_hopt ? 1.0f : 0.0f;
        }
    }

    // 30..31: action location & cancelable flag
    float loc_norm = 0.0f;
    switch (action.location) {
    case LOCATION_HAND: loc_norm = 0.2f; break;
    case LOCATION_MZONE: loc_norm = 0.4f; break;
    case LOCATION_SZONE: loc_norm = 0.6f; break;
    case LOCATION_GRAVE: loc_norm = 0.8f; break;
    default:
        loc_norm = (action.location != 0) ? 1.0f : 0.0f;
        break;
    }
    a[30] = loc_norm;
    a[31] = ctx.cancelable ? 1.0f : 0.0f;

    // 32: runtime public HOPT flag (distinct from static a[29] = ir->has_hopt)
    const uint8_t me = (ctx.state.perspective_player <= 1) ? ctx.state.perspective_player : 0;
    a[32] = (card_visible && ContainsCode(ctx.state.used_hopt_codes[me], action.card_code)) ? 1.0f : 0.0f;
    // 33..35: candidate target ownership & non-field zone flags (FoW-safe public location metadata)
    if (action.target_controller <= 1) {
        a[33] = (action.target_controller == me) ? 1.0f : 0.0f;
        a[34] = (action.target_controller != me) ? 1.0f : 0.0f;
    }
    a[35] = (action.location == LOCATION_DECK || action.location == LOCATION_GRAVE ||
             action.location == LOCATION_EXTRA || action.location == LOCATION_REMOVED) ? 1.0f : 0.0f;

    for (float& v : a) {
        v = Sanitize(v);
    }
    return a;
}

std::array<float, kHistoryFeatDim> TensorEncoder::EncodeHistoryEvent(
    const DecisionContext& ctx,
    const PublicHistoryEvent& evt) const {
    std::array<float, kHistoryFeatDim> h{};
    const uint8_t me = (ctx.state.perspective_player <= 1) ? ctx.state.perspective_player : 0;

    // 0: actor is self
    h[0] = (evt.actor == me) ? 1.0f : 0.0f;

    // 1: normalized turn delta
    const uint32_t delta = (ctx.state.turn_count >= evt.turn) ? (ctx.state.turn_count - evt.turn) : 0;
    h[1] = ClampF(static_cast<float>(std::min<uint32_t>(delta, 10)) / 10.0f, 0.0f, 1.0f);

    // 2..7: phase group one-hot (6)
    const int p_idx = PhaseIndex(evt.phase);
    if (p_idx >= 0 && p_idx < 6) {
        h[2 + static_cast<size_t>(p_idx)] = 1.0f;
    }

    // 8..14: event_kind one-hot (7)
    const uint8_t kind = (evt.event_kind < 7) ? evt.event_kind : 6;
    h[8 + static_cast<size_t>(kind)] = 1.0f;

    // 15..22: public card IR tags (monster, spell, trap, handtrap, negate, destroy, reflect, burn)
    // Strict FoW guard: NEVER decode card_code for set/facedown events (kind == 4)
    if (evt.event_kind != 4 && evt.card_code != 0 && ir_db_) {
        if (const CardIR* ir = ir_db_->Find(evt.card_code)) {
            const bool is_monster = (ir->type & TYPE_MONSTER) != 0;
            const bool is_spell = (ir->type & TYPE_SPELL) != 0;
            const bool is_trap = (ir->type & TYPE_TRAP) != 0;
            h[15] = is_monster ? 1.0f : 0.0f;
            h[16] = is_spell ? 1.0f : 0.0f;
            h[17] = is_trap ? 1.0f : 0.0f;
            h[18] = ir->is_handtrap ? 1.0f : 0.0f;
            h[19] = (ir->HasCategory("NEGATE") || ir->HasCategory("DISABLE") || HasAnyNegateOp(*ir)) ? 1.0f : 0.0f;
            h[20] = ir->HasCategory("DESTROY") ? 1.0f : 0.0f;
            bool is_reflect = (is_monster && ir->atk == 0 && ir->def == 0 && ir->HasCategory("DAMAGE"));
            if (!is_reflect) {
                for (uint32_t sc : ir->setcodes) {
                    const uint32_t fam = sc & 0xfffU;
                    if (fam == 0x18dU || fam == 0x1a5U) {
                        is_reflect = true;
                        break;
                    }
                }
            }
            h[21] = is_reflect ? 1.0f : 0.0f;
            h[22] = (!(is_spell && (ir->type & TYPE_EQUIP) != 0) && ir->HasCategory("DAMAGE")) ? 1.0f : 0.0f;
        }
    }

    // 23: chain depth norm
    h[23] = ClampF(static_cast<float>(evt.chain_depth) / 6.0f, 0.0f, 1.0f);

    for (float& v : h) {
        v = Sanitize(v);
    }
    return h;
}

TensorObservation TensorEncoder::Encode(
    const DecisionContext& ctx,
    const BeliefSnapshot* belief) const {
    TensorObservation obs;
    obs.global_feats = EncodeGlobal(ctx, belief);

    const uint8_t me = (ctx.state.perspective_player <= 1) ? ctx.state.perspective_player : 0;
    const auto& cards = ctx.state.field_cards;

    // Collect in priority order so capping at kMaxEntities never drops board/hand cards first.
    obs.entity_feats.reserve(std::min(kMaxEntities, cards.size()));
    obs.entity_card_ids.reserve(std::min(kMaxEntities, cards.size()));
    auto push_matching = [&](auto pred) {
        for (const auto& c : cards) {
            if (obs.entity_feats.size() >= kMaxEntities) {
                return;
            }
            if (pred(c)) {
                obs.entity_feats.push_back(EncodeEntity(c, me, ctx.state.used_hopt_codes));
                const bool is_me = (c.controller == me);
                const bool masked_opp = (!is_me && (c.is_masked || c.code == 0));
                obs.entity_card_ids.push_back(masked_opp ? 0U : (c.code & 0x7FFFFFFFU));
            }
        }
    };

    push_matching([](const CardInstanceState& c) { return c.location == LOCATION_MZONE; });
    push_matching([](const CardInstanceState& c) { return c.location == LOCATION_SZONE; });
    push_matching([me](const CardInstanceState& c) { return c.location == LOCATION_HAND && c.controller == me; });
    push_matching([me](const CardInstanceState& c) { return c.location == LOCATION_HAND && c.controller != me; });
    push_matching([](const CardInstanceState& c) { return c.location == LOCATION_GRAVE; });
    push_matching([me](const CardInstanceState& c) {
        return c.location == LOCATION_REMOVED && (c.controller == me || !c.is_masked);
    });
    push_matching([me](const CardInstanceState& c) { return c.location == LOCATION_EXTRA && c.controller == me; });

    obs.action_feats.reserve(ctx.legal_actions.size());
    obs.action_card_ids.reserve(ctx.legal_actions.size());
    for (const auto& act : ctx.legal_actions) {
        obs.action_feats.push_back(EncodeAction(ctx, act));
        // FoW-safe public card code matching EncodeAction visibility rules
        bool card_visible = (act.card_code != 0);
        if (card_visible) {
            const std::string& cat = act.category;
            const bool is_own_action = (act.target_controller == me) ||
                                       (act.target_controller == 0xFF &&
                                        (cat == "activate" || cat == "chain" || cat == "summon" ||
                                         cat == "spsummon" || cat == "mset" || cat == "sset" ||
                                         cat == "attack" || cat == "reposition"));
            if (!is_own_action) {
                for (const auto& c : ctx.state.field_cards) {
                    if (c.controller != me && c.is_masked &&
                        c.location == act.location && c.sequence == act.sequence &&
                        (act.target_controller == 0xFF || c.controller == act.target_controller)) {
                        card_visible = false;
                        break;
                    }
                }
            }
        }
        obs.action_card_ids.push_back(card_visible ? (act.card_code & 0x7FFFFFFFU) : 0U);
    }

    if (ctx.public_history && !ctx.public_history->empty()) {
        const auto& hist = *ctx.public_history;
        const size_t start = (hist.size() > kMaxHistory) ? (hist.size() - kMaxHistory) : 0;
        obs.history_feats.reserve(hist.size() - start);
        for (size_t i = start; i < hist.size(); ++i) {
            obs.history_feats.push_back(EncodeHistoryEvent(ctx, hist[i]));
        }
    }

    return obs;
}

} // namespace ygo_ai
