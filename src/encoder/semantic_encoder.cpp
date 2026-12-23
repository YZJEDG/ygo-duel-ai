#include "encoder/semantic_encoder.h"

#include "common.h"

#include <map>
#include <unordered_set>

namespace ygo_ai {

namespace {

std::string PhaseName(uint16_t phase) {
    switch (phase) {
    case PHASE_DRAW: return "DRAW";
    case PHASE_STANDBY: return "STANDBY";
    case PHASE_MAIN1: return "MAIN1";
    case PHASE_BATTLE_START: return "BATTLE_START";
    case PHASE_BATTLE_STEP: return "BATTLE_STEP";
    case PHASE_DAMAGE: return "DAMAGE";
    case PHASE_DAMAGE_CAL: return "DAMAGE_CAL";
    case PHASE_BATTLE: return "BATTLE";
    case PHASE_MAIN2: return "MAIN2";
    case PHASE_END: return "END";
    default: return "UNKNOWN";
    }
}

std::string DecisionTypeName(DecisionType t) {
    switch (t) {
    case DecisionType::IdleCmd: return "IdleCmd";
    case DecisionType::BattleCmd: return "BattleCmd";
    case DecisionType::SelectChain: return "SelectChain";
    case DecisionType::SelectEffectYN: return "SelectEffectYN";
    case DecisionType::SelectYesNo: return "SelectYesNo";
    case DecisionType::SelectOption: return "SelectOption";
    case DecisionType::SelectCard: return "SelectCard";
    case DecisionType::SelectTribute: return "SelectTribute";
    case DecisionType::SelectPosition: return "SelectPosition";
    case DecisionType::SelectPlace: return "SelectPlace";
    case DecisionType::SelectDisfield: return "SelectDisfield";
    case DecisionType::SelectUnselectCard: return "SelectUnselectCard";
    case DecisionType::SortCard: return "SortCard";
    case DecisionType::SelectSum: return "SelectSum";
    case DecisionType::SelectCounter: return "SelectCounter";
    case DecisionType::AnnounceRace: return "AnnounceRace";
    case DecisionType::AnnounceAttrib: return "AnnounceAttrib";
    case DecisionType::AnnounceCard: return "AnnounceCard";
    case DecisionType::AnnounceNumber: return "AnnounceNumber";
    default: return "Unknown";
    }
}

const char* ZoneKey(uint8_t loc) {
    switch (loc) {
    case LOCATION_HAND: return "hand";
    case LOCATION_MZONE: return "mzone";
    case LOCATION_SZONE: return "szone";
    case LOCATION_GRAVE: return "grave";
    case LOCATION_REMOVED: return "banished";
    case LOCATION_EXTRA: return "extra";
    default: return nullptr;
    }
}

nlohmann::json EmptyZones() {
    return {
        {"hand", nlohmann::json::array()},
        {"mzone", nlohmann::json::array()},
        {"szone", nlohmann::json::array()},
        {"grave", nlohmann::json::array()},
        {"banished", nlohmann::json::array()},
        {"extra", nlohmann::json::array()}
    };
}

} // namespace

SemanticEncoder::SemanticEncoder(const CardIRDatabase* ir_db)
    : ir_db_(ir_db) {}

std::string SemanticEncoder::CardName(uint32_t code) const {
    if (!ir_db_ || code == 0) {
        return "";
    }
    if (const CardIR* ir = ir_db_->Find(code)) {
        return ir->name;
    }
    return "";
}

std::vector<std::string> SemanticEncoder::CompactTags(uint32_t code) const {
    std::vector<std::string> out;
    if (!ir_db_ || code == 0) {
        return out;
    }
    const CardIR* ir = ir_db_->Find(code);
    if (!ir) {
        return out;
    }
    std::unordered_set<std::string> seen;
    auto push_all = [&](const std::vector<std::string>& src) {
        for (const auto& s : src) {
            if (out.size() >= 8) {
                return;
            }
            if (seen.insert(s).second) {
                out.push_back(s);
            }
        }
    };
    push_all(ir->bridge_tags);
    push_all(ir->locks);
    push_all(ir->categories);
    return out;
}

nlohmann::json SemanticEncoder::EncodeDecisionContext(
    const DecisionContext& ctx,
    const BeliefSnapshot* belief) const {
    const FullDuelState& st = ctx.state;

    nlohmann::json my_zones = EmptyZones();
    nlohmann::json opp_zones = EmptyZones();

    for (const auto& c : st.field_cards) {
        const char* zk = ZoneKey(c.location);
        if (!zk) {
            continue;
        }
        if (c.controller == st.perspective_player) {
            my_zones[zk].push_back({
                {"code", c.code},
                {"name", CardName(c.code)},
                {"pos", c.position},
                {"seq", c.sequence},
                {"atk", c.attack},
                {"def", c.defense},
                {"is_negated", c.is_negated},
                {"ir_tags", CompactTags(c.code)}
            });
        } else if (c.is_masked) {
            opp_zones[zk].push_back({
                {"masked", true},
                {"location", c.location},
                {"seq", c.sequence},
                {"pos", c.position}
            });
        } else {
            opp_zones[zk].push_back({
                {"code", c.code},
                {"name", CardName(c.code)},
                {"pos", c.position},
                {"seq", c.sequence},
                {"atk", c.attack},
                {"def", c.defense},
                {"is_negated", c.is_negated},
                {"ir_tags", CompactTags(c.code)}
            });
        }
    }
    opp_zones["opp_deck_count"] = st.opp_deck_count;

    // Aggregated multiset summary (sorted, no draw order)
    std::map<uint32_t, uint32_t> deck_counts;
    for (uint32_t code : st.my_deck_multiset) {
        ++deck_counts[code];
    }
    nlohmann::json deck_cards = nlohmann::json::array();
    for (const auto& kv : deck_counts) {
        deck_cards.push_back({
            {"code", kv.first},
            {"name", CardName(kv.first)},
            {"count", kv.second}
        });
    }

    nlohmann::json chain = nlohmann::json::array();
    for (const auto& ch : st.current_chain) {
        chain.push_back({
            {"chain_index", ch.chain_index},
            {"triggering_player", ch.triggering_player},
            {"code", ch.code},
            {"name", CardName(ch.code)},
            {"location", ch.triggering_location}
        });
    }

    nlohmann::json actions = nlohmann::json::array();
    for (const auto& a : ctx.legal_actions) {
        actions.push_back({
            {"action_id", a.action_id},
            {"category", a.category},
            {"card_code", a.card_code},
            {"card_name", CardName(a.card_code)},
            {"location", a.location},
            {"sequence", a.sequence},
            {"desc_id", a.desc_id}
        });
    }

    nlohmann::json root = {
        {"meta", {
            {"perspective_player", st.perspective_player},
            {"turn_count", st.turn_count},
            {"turn_player", st.turn_player},
            {"phase", st.phase},
            {"phase_name", PhaseName(st.phase)},
            {"lp", {st.lp[0], st.lp[1]}},
            {"decision_type", DecisionTypeName(ctx.type)},
            {"cancelable", ctx.cancelable},
            {"min_select", ctx.min_select},
            {"max_select", ctx.max_select}
        }},
        {"my_zones", std::move(my_zones)},
        {"my_deck_summary", {
            {"total_count", st.my_deck_multiset.size()},
            {"cards", std::move(deck_cards)}
        }},
        {"opp_zones", std::move(opp_zones)},
        {"current_chain", std::move(chain)},
        {"active_locks", st.active_locks},
        {"legal_actions", std::move(actions)}
    };

    if (belief) {
        root["belief"] = belief->ToJson();
    }
    return root;
}

} // namespace ygo_ai
