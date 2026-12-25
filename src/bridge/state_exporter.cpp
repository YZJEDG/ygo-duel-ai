#include "bridge/state_exporter.h"

#include "card.h"
#include "duel.h"
#include "effect.h"
#include "field.h"

#include <algorithm>
#include <unordered_set>

namespace ygo_ai {

namespace {

bool IsHiddenFromPerspective(const card* pcard, uint8_t location, uint8_t perspective_player) {
    if (!pcard) {
        return true;
    }
    if (pcard->current.controler == perspective_player) {
        return false;
    }
    if (location == LOCATION_HAND) {
        return !pcard->is_position(POS_FACEUP);
    }
    if (location == LOCATION_MZONE || location == LOCATION_SZONE ||
        location == LOCATION_REMOVED || location == LOCATION_EXTRA) {
        return pcard->is_position(POS_FACEDOWN) != 0;
    }
    return false;
}

void AppendZoneCards(FullDuelState& state,
                     const card_vector& zone,
                     uint8_t location,
                     uint8_t perspective_player) {
    for (uint8_t seq = 0; seq < static_cast<uint8_t>(zone.size()); ++seq) {
        card* pcard = zone[seq];
        if (!pcard) {
            continue;
        }
        CardInstanceState inst;
        inst.controller = pcard->current.controler;
        inst.location = location;
        inst.sequence = seq;
        inst.position = pcard->current.position;

        if (IsHiddenFromPerspective(pcard, location, perspective_player)) {
            inst.code = 0;
            inst.attack = 0;
            inst.defense = 0;
            inst.is_masked = true;
            inst.is_negated = false;
            inst.active_flags.clear();
        } else {
            inst.code = pcard->data.code;
            inst.attack = pcard->get_attack();
            inst.defense = pcard->get_defense();
            inst.is_masked = false;
            inst.is_negated = pcard->is_status(STATUS_DISABLED) != 0;
        }
        state.field_cards.push_back(std::move(inst));
    }
}

} // namespace

FullDuelState ExportFullState(intptr_t pduel, uint8_t perspective_player) {
    FullDuelState state;
    state.perspective_player = perspective_player;

    if (pduel == 0) {
        return state;
    }
    auto* pd = reinterpret_cast<duel*>(pduel);
    field* gf = pd->game_field;
    if (!gf) {
        return state;
    }

    state.turn_count = static_cast<uint32_t>(gf->infos.turn_id);
    state.turn_player = gf->infos.turn_player;
    state.phase = static_cast<uint16_t>(gf->infos.phase);
    state.lp[0] = gf->player[0].lp;
    state.lp[1] = gf->player[1].lp;

    for (uint8_t p = 0; p < 2; ++p) {
        const player_info& pi = gf->player[p];
        AppendZoneCards(state, pi.list_hand, LOCATION_HAND, perspective_player);
        AppendZoneCards(state, pi.list_mzone, LOCATION_MZONE, perspective_player);
        AppendZoneCards(state, pi.list_szone, LOCATION_SZONE, perspective_player);
        AppendZoneCards(state, pi.list_grave, LOCATION_GRAVE, perspective_player);
        AppendZoneCards(state, pi.list_remove, LOCATION_REMOVED, perspective_player);
        AppendZoneCards(state, pi.list_extra, LOCATION_EXTRA, perspective_player);
    }

    // Main deck multiset (sorted to erase draw order) for self; count only for opponent
    const player_info& my_pi = gf->player[perspective_player];
    state.my_deck_multiset.reserve(my_pi.list_main.size());
    for (card* pcard : my_pi.list_main) {
        if (pcard) {
            state.my_deck_multiset.push_back(pcard->data.code);
        }
    }
    std::sort(state.my_deck_multiset.begin(), state.my_deck_multiset.end());

    const player_info& opp_pi = gf->player[1 - perspective_player];
    state.opp_deck_count = static_cast<uint32_t>(opp_pi.list_main.size());

    // Current chain stack
    for (size_t i = 0; i < gf->core.current_chain.size(); ++i) {
        const chain& ch = gf->core.current_chain[i];
        ChainLinkState cls;
        cls.chain_index = static_cast<uint8_t>(i + 1);
        cls.triggering_player = ch.triggering_player;
        cls.triggering_location = static_cast<uint16_t>(ch.triggering_location);
        if (ch.triggering_effect && ch.triggering_effect->get_handler()) {
            cls.code = ch.triggering_effect->get_handler()->data.code;
        }
        state.current_chain.push_back(cls);
    }

    // Common aura locks (read-only scan without Lua callbacks)
    std::unordered_set<std::string> seen_locks;
    auto record_lock = [&](const std::string& label) {
        if (seen_locks.insert(label).second) {
            state.active_locks.push_back(label);
        }
    };
    for (const auto& entry : gf->effects.aura_effect) {
        effect* pe = entry.second;
        if (!pe) {
            continue;
        }
        if (pe->code == EFFECT_CANNOT_SPECIAL_SUMMON) {
            record_lock("CANNOT_SPECIAL_SUMMON");
        } else if (pe->code == EFFECT_CANNOT_SUMMON) {
            record_lock("CANNOT_SUMMON");
        } else if (pe->code == EFFECT_CANNOT_ACTIVATE) {
            record_lock("CANNOT_ACTIVATE");
        }
    }

    return state;
}

nlohmann::json ToJson(const FullDuelState& state) {
    nlohmann::json cards = nlohmann::json::array();
    for (const auto& c : state.field_cards) {
        cards.push_back({
            {"code", c.code},
            {"controller", c.controller},
            {"location", c.location},
            {"sequence", c.sequence},
            {"position", c.position},
            {"attack", c.attack},
            {"defense", c.defense},
            {"is_masked", c.is_masked},
            {"is_negated", c.is_negated},
            {"active_flags", c.active_flags}
        });
    }

    nlohmann::json chain = nlohmann::json::array();
    for (const auto& ch : state.current_chain) {
        chain.push_back({
            {"chain_index", ch.chain_index},
            {"triggering_player", ch.triggering_player},
            {"code", ch.code},
            {"triggering_location", ch.triggering_location}
        });
    }

    return {
        {"perspective_player", state.perspective_player},
        {"turn_player", state.turn_player},
        {"turn_count", state.turn_count},
        {"phase", state.phase},
        {"lp", {state.lp[0], state.lp[1]}},
        {"field_cards", std::move(cards)},
        {"my_deck_multiset", state.my_deck_multiset},
        {"my_deck_sorted", std::is_sorted(state.my_deck_multiset.begin(), state.my_deck_multiset.end())},
        {"opp_deck_count", state.opp_deck_count},
        {"current_chain", std::move(chain)},
        {"active_locks", state.active_locks},
        {"used_hopt_codes", {state.used_hopt_codes[0], state.used_hopt_codes[1]}}
    };
}

} // namespace ygo_ai
