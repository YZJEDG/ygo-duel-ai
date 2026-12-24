#include "belief/belief_engine.h"

#include "common.h"

#include <algorithm>
#include <cmath>

namespace ygo_ai {

namespace {

bool HasSetcodeFamily(const CardIR& ir, uint32_t family) {
    for (uint32_t sc : ir.setcodes) {
        if ((sc & 0xfffU) == family || sc == family) {
            return true;
        }
    }
    return false;
}

bool NameContainsAny(const std::string& name, std::initializer_list<const char*> needles) {
    for (const char* n : needles) {
        if (name.find(n) != std::string::npos) {
            return true;
        }
    }
    return false;
}

} // namespace

nlohmann::json BeliefSnapshot::ToJson() const {
    nlohmann::json ht = nlohmann::json::array();
    for (const auto& b : handtrap_beliefs) {
        ht.push_back({
            {"archetype_tag", b.archetype_tag},
            {"probability", b.probability},
            {"pass_observations", b.pass_observations},
            {"no_window_observations", b.no_window_observations}
        });
    }
    return {
        {"perspective_player", perspective_player},
        {"opp_unknown_hand_count", opp_unknown_hand_count},
        {"opp_facedown_field_count", opp_facedown_field_count},
        {"opp_deck_count", opp_deck_count},
        {"opp_revealed_unique_cards", opp_revealed_unique_cards},
        {"handtrap_beliefs", std::move(ht)},
        {"archetype_profile", {
            {"reflect_threat", archetype_profile.reflect_threat},
            {"otk_threat", archetype_profile.otk_threat},
            {"burn_ftk_threat", archetype_profile.burn_ftk_threat},
            {"heavy_trap_threat", archetype_profile.heavy_trap_threat},
            {"combo_meta_threat", archetype_profile.combo_meta_threat},
            {"handtrap_density", archetype_profile.handtrap_density}
        }}
    };
}

std::string BeliefEngine::ClassifyHandtrapTag(uint32_t code, const CardIRDatabase* ir_db) {
    switch (code) {
    case 14558127: return "ASH_BLOSSOM_TYPE";
    case 23434538: return "MAXX_C_TYPE";
    case 10045474:
    case 97268402: return "IMPERM_VEILER_TYPE";
    case 27204311: return "NIBIRU_TYPE";
    case 59438930: return "DESTROY_HANDTRAP_TYPE";
    default: break;
    }
    if (!ir_db || code == 0) {
        return "";
    }
    const CardIR* ir = ir_db->Find(code);
    if (!ir || !ir->is_handtrap) {
        return "";
    }
    if (ir->HasCategory("NEGATE") || ir->HasCategory("DISABLE")) {
        return "IMPERM_VEILER_TYPE";
    }
    if (ir->HasCategory("DRAW")) {
        return "MAXX_C_TYPE";
    }
    if (ir->HasCategory("DESTROY")) {
        return "DESTROY_HANDTRAP_TYPE";
    }
    return "";
}

BeliefEngine::BeliefEngine(uint8_t perspective_player, const CardIRDatabase* ir_db)
    : perspective_player_(perspective_player), ir_db_(ir_db) {
    InitDefaultPriors();
}

void BeliefEngine::InitDefaultPriors() {
    beliefs_ = {
        {"ASH_BLOSSOM_TYPE", 0.35, 0, 0},
        {"MAXX_C_TYPE", 0.30, 0, 0},
        {"IMPERM_VEILER_TYPE", 0.30, 0, 0},
        {"NIBIRU_TYPE", 0.15, 0, 0},
        {"DESTROY_HANDTRAP_TYPE", 0.25, 0, 0}
    };
    prior_deck_rate_ = {
        {"ASH_BLOSSOM_TYPE", 0.075},
        {"MAXX_C_TYPE", 0.075},
        {"IMPERM_VEILER_TYPE", 0.075},
        {"NIBIRU_TYPE", 0.035},
        {"DESTROY_HANDTRAP_TYPE", 0.050}
    };
}

void BeliefEngine::Reset(uint8_t perspective_player) {
    perspective_player_ = perspective_player;
    opp_unknown_hand_count_ = 0;
    opp_facedown_field_count_ = 0;
    opp_deck_count_ = 0;
    opp_chain_events_ = 0;
    opp_summon_windows_ = 0;
    opp_battle_events_ = 0;
    max_turn_summons_seen_ = 0;
    opp_known_card_counts_.clear();
    InitDefaultPriors();
}

void BeliefEngine::LoadOpponentPriorDeck(const std::vector<uint32_t>& deck_codes) {
    if (deck_codes.empty() || !ir_db_) {
        return;
    }
    std::unordered_map<std::string, uint32_t> counts;
    for (uint32_t code : deck_codes) {
        const std::string tag = ClassifyHandtrapTag(code, ir_db_);
        if (!tag.empty()) {
            ++counts[tag];
        }
    }
    const double total = static_cast<double>(deck_codes.size());
    for (auto& b : beliefs_) {
        const double rate = static_cast<double>(counts[b.archetype_tag]) / std::max(1.0, total);
        prior_deck_rate_[b.archetype_tag] = std::clamp(rate, 0.0, 0.5);
        b.probability = std::clamp(1.0 - std::pow(1.0 - rate, 5.0), 0.01, 0.95);
    }
}

HandtrapBelief* BeliefEngine::FindBelief(const std::string& tag) {
    for (auto& b : beliefs_) {
        if (b.archetype_tag == tag) {
            return &b;
        }
    }
    return nullptr;
}

void BeliefEngine::ObserveState(const FullDuelState& state) {
    if (state.perspective_player != perspective_player_) {
        return;
    }
    opp_unknown_hand_count_ = 0;
    opp_facedown_field_count_ = 0;
    opp_deck_count_ = state.opp_deck_count;

    std::unordered_map<uint32_t, uint32_t> current_counts;
    for (const auto& c : state.field_cards) {
        if (c.controller == perspective_player_) {
            continue;
        }
        if (c.is_masked) {
            if (c.location == LOCATION_HAND) {
                ++opp_unknown_hand_count_;
            } else if (c.location == LOCATION_MZONE || c.location == LOCATION_SZONE) {
                ++opp_facedown_field_count_;
            }
        } else if (c.code != 0) {
            ++current_counts[c.code];
        }
    }
    for (const auto& kv : current_counts) {
        auto& known = opp_known_card_counts_[kv.first];
        if (kv.second > known) {
            known = kv.second;
        }
    }
}

void BeliefEngine::ObserveTimingWindow(const TimingWindowEvent& evt) {
    if (evt.window_player == perspective_player_) {
        return;
    }
    if (evt.player_activated && evt.had_optional_chain) {
        ++opp_chain_events_;
    }
    if (evt.is_summon_window) {
        ++opp_summon_windows_;
    }
    if (evt.turn_summon_count > max_turn_summons_seen_) {
        max_turn_summons_seen_ = evt.turn_summon_count;
    }
    if (evt.phase == PHASE_BATTLE_START || evt.phase == PHASE_BATTLE_STEP ||
        evt.phase == PHASE_DAMAGE || evt.phase == PHASE_DAMAGE_CAL ||
        evt.phase == PHASE_BATTLE) {
        ++opp_battle_events_;
    }
    if (evt.player_activated || !evt.had_optional_chain) {
        return;
    }

    const CardIR* chain_ir = (ir_db_ && evt.last_chain_code != 0)
                                 ? ir_db_->Find(evt.last_chain_code)
                                 : nullptr;

    // 1. ASH_BLOSSOM_TYPE: decay only on search/tohand/draw/spsummon/tograve chains
    if (chain_ir) {
        const bool ash_relevant =
            chain_ir->HasCategory("SEARCH") || chain_ir->HasCategory("TOHAND") ||
            chain_ir->HasCategory("DRAW") || chain_ir->HasCategory("SPECIAL_SUMMON") ||
            chain_ir->HasCategory("TOGRAVE");
        if (ash_relevant) {
            if (HandtrapBelief* ash = FindBelief("ASH_BLOSSOM_TYPE")) {
                ash->probability = std::clamp(ash->probability * 0.85, 0.01, 0.99);
                ++ash->pass_observations;
            }
        }
    }

    // 2. NIBIRU_TYPE: NEVER decay before 5 summons in the turn
    if (evt.turn_summon_count >= 5) {
        if (HandtrapBelief* nib = FindBelief("NIBIRU_TYPE")) {
            nib->probability = std::clamp(nib->probability * 0.55, 0.01, 0.99);
            ++nib->pass_observations;
        }
    }

    // 3. MAXX_C_TYPE: decay on summon window or special-summon chain pass
    if (evt.is_summon_window || (chain_ir && chain_ir->HasCategory("SPECIAL_SUMMON"))) {
        if (HandtrapBelief* mc = FindBelief("MAXX_C_TYPE")) {
            mc->probability = std::clamp(mc->probability * 0.88, 0.01, 0.99);
            ++mc->pass_observations;
        }
    }

    // 4. IMPERM_VEILER_TYPE: decay mildly on summon landing window or active monster chain
    if (evt.is_summon_window || chain_ir != nullptr) {
        if (HandtrapBelief* iv = FindBelief("IMPERM_VEILER_TYPE")) {
            iv->probability = std::clamp(iv->probability * 0.90, 0.01, 0.99);
            ++iv->pass_observations;
        }
    }

    // 5. DESTROY_HANDTRAP_TYPE: decay mildly on destroy / key field effect window
    if (chain_ir && (chain_ir->HasCategory("DESTROY") || chain_ir->HasCategory("SPECIAL_SUMMON"))) {
        if (HandtrapBelief* dh = FindBelief("DESTROY_HANDTRAP_TYPE")) {
            dh->probability = std::clamp(dh->probability * 0.93, 0.01, 0.99);
            ++dh->pass_observations;
        }
    }
}

void BeliefEngine::ObserveNoResponseOpportunity(uint32_t my_action_code) {
    if (!ir_db_ || my_action_code == 0) {
        return;
    }
    const CardIR* ir = ir_db_->Find(my_action_code);
    if (!ir) {
        return;
    }
    const bool triggers_ash =
        ir->HasCategory("SEARCH") || ir->HasCategory("TOHAND") ||
        ir->HasCategory("DRAW") || ir->HasCategory("SPECIAL_SUMMON") ||
        ir->HasCategory("TOGRAVE");
    if (triggers_ash) {
        if (HandtrapBelief* ash = FindBelief("ASH_BLOSSOM_TYPE")) {
            ash->probability = std::clamp(ash->probability * 0.55, 0.01, 0.99);
            ++ash->no_window_observations;
        }
    }
    if (ir->HasCategory("SPECIAL_SUMMON")) {
        if (HandtrapBelief* mc = FindBelief("MAXX_C_TYPE")) {
            mc->probability = std::clamp(mc->probability * 0.70, 0.01, 0.99);
            ++mc->no_window_observations;
        }
    }
}

void BeliefEngine::ObserveDraw(uint8_t player, uint32_t count) {
    if (player == perspective_player_ || count == 0 || opp_deck_count_ == 0) {
        return;
    }
    for (auto& b : beliefs_) {
        const auto it = prior_deck_rate_.find(b.archetype_tag);
        const double rate = (it != prior_deck_rate_.end()) ? it->second : 0.05;
        if (rate <= 0.0) {
            continue;
        }
        const double p_draw = 1.0 - std::pow(1.0 - rate, static_cast<double>(count));
        b.probability = std::clamp(1.0 - (1.0 - b.probability) * (1.0 - p_draw), 0.01, 0.99);
    }
}

BeliefSnapshot BeliefEngine::GetSnapshot() const {
    BeliefSnapshot snap;
    snap.perspective_player = perspective_player_;
    snap.opp_unknown_hand_count = opp_unknown_hand_count_;
    snap.opp_facedown_field_count = opp_facedown_field_count_;
    snap.opp_deck_count = opp_deck_count_;
    snap.opp_revealed_unique_cards = static_cast<uint32_t>(opp_known_card_counts_.size());
    snap.opp_known_card_counts = opp_known_card_counts_;
    snap.handtrap_beliefs = beliefs_;
    std::sort(snap.handtrap_beliefs.begin(), snap.handtrap_beliefs.end(),
              [](const HandtrapBelief& a, const HandtrapBelief& b) {
                  return a.probability > b.probability;
              });

    // Compute 6-axis opponent archetype profile STRICTLY from public known cards & public windows.
    uint32_t total_known = 0;
    float reflect_hits = 0.0f;
    float otk_hits = 0.0f;
    float burn_hits = 0.0f;
    float trap_hits = 0.0f;
    float combo_hits = 0.0f;
    float ht_hits = 0.0f;

    if (ir_db_) {
        for (const auto& kv : opp_known_card_counts_) {
            const uint32_t code = kv.first;
            const uint32_t cnt = kv.second;
            total_known += cnt;
            const CardIR* ir = ir_db_->Find(code);
            if (!ir) {
                continue;
            }
            const float w = static_cast<float>(cnt);
            const bool is_monster = (ir->type & TYPE_MONSTER) != 0;
            const bool is_spell = (ir->type & TYPE_SPELL) != 0;
            const bool is_trap = (ir->type & TYPE_TRAP) != 0;
            const bool is_counter_trap = is_trap && ((ir->type & TYPE_COUNTER) != 0);
            const bool is_equip = is_spell && ((ir->type & TYPE_EQUIP) != 0);

            // 1. Reflect threat (Mikanko 0x18d, Yubel 0x1a5, 0/0 reflect bodies)
            if (HasSetcodeFamily(*ir, 0x18dU) || HasSetcodeFamily(*ir, 0x1a5U) ||
                NameContainsAny(ir->name, {"御巫", "于贝尔", "尤贝尔", "Mikanko", "Yubel"}) ||
                (is_monster && ir->atk == 0 && ir->def == 0 && ir->HasCategory("DAMAGE"))) {
                reflect_hits += w * 2.0f;
            } else if (is_equip && ir->HasCategory("DAMAGE")) {
                reflect_hits += w;
            }

            // 2. OTK threat (Tenpai 0x1aa, Lunalight 0xdf, high ATK beaters)
            if (HasSetcodeFamily(*ir, 0x1aaU) || HasSetcodeFamily(*ir, 0xdfU) ||
                NameContainsAny(ir->name, {"天杯", "月光", "Tenpai", "Lunalight"})) {
                otk_hits += w * 2.0f;
            } else if ((is_monster && ir->atk >= 2400) || ir->HasCategory("ATKCHANGE")) {
                otk_hits += w * 0.7f;
            }

            // 3. Burn / FTK threat
            if ((!is_equip && ir->HasCategory("DAMAGE")) ||
                NameContainsAny(ir->name, {"连锁爆击", "波动加农", "破坏轮", "停战协定", "Chain Strike"})) {
                burn_hits += w * 1.8f;
            }

            // 4. Heavy trap threat (Labrynth 0x17e, Traptrix 0x08a, counter/normal traps)
            if (HasSetcodeFamily(*ir, 0x17eU) || HasSetcodeFamily(*ir, 0x08aU) ||
                NameContainsAny(ir->name, {"白银之城", "拉比林斯", "虫惑魔", "Labrynth", "Traptrix"})) {
                trap_hits += w * 1.8f;
            } else if (is_counter_trap) {
                trap_hits += w * 1.5f;
            } else if (is_trap) {
                trap_hits += w;
            }

            // 5. Combo / meta expansion density
            if (ir->HasCategory("SPECIAL_SUMMON") || ir->HasCategory("SEARCH") ||
                ir->HasCategory("TOHAND") || ir->HasCategory("FUSION_SUMMON")) {
                combo_hits += w;
            }

            // 6. Observed handtrap count
            if (ir->is_handtrap || !ClassifyHandtrapTag(code, ir_db_).empty()) {
                ht_hits += w;
            }
        }
    }

    const float denom = std::max(4.0f, static_cast<float>(total_known));
    float belief_mean = 0.0f;
    if (!beliefs_.empty()) {
        double sum = 0.0;
        for (const auto& b : beliefs_) {
            sum += b.probability;
        }
        belief_mean = static_cast<float>(sum / static_cast<double>(beliefs_.size()));
    }

    const float battle_sig = std::clamp(static_cast<float>(opp_battle_events_) / 6.0f, 0.0f, 1.0f);
    const float chain_sig = std::clamp(static_cast<float>(opp_chain_events_) / 10.0f, 0.0f, 1.0f);
    const float summon_sig = std::clamp(static_cast<float>(max_turn_summons_seen_) / 8.0f, 0.0f, 1.0f);
    const float facedown_sig = std::clamp(static_cast<float>(opp_facedown_field_count_) / 5.0f, 0.0f, 1.0f);

    ArchetypeProfile prof;
    prof.reflect_threat = std::clamp(reflect_hits / denom, 0.0f, 1.0f);
    prof.otk_threat = std::clamp(0.75f * (otk_hits / denom) + 0.25f * battle_sig, 0.0f, 1.0f);
    prof.burn_ftk_threat = std::clamp(0.80f * (burn_hits / denom) + 0.20f * chain_sig, 0.0f, 1.0f);
    prof.heavy_trap_threat = std::clamp(0.70f * (trap_hits / denom) + 0.30f * facedown_sig, 0.0f, 1.0f);
    prof.combo_meta_threat = std::clamp(0.60f * (combo_hits / denom) + 0.40f * summon_sig, 0.0f, 1.0f);
    prof.handtrap_density = std::clamp(0.45f * (ht_hits / denom) + 0.55f * belief_mean, 0.0f, 1.0f);
    snap.archetype_profile = prof;
    return snap;
}

} // namespace ygo_ai
