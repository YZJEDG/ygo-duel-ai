#include "ir/card_ir.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <unordered_set>

namespace ygo_ai {

namespace {

bool Contains(const std::vector<std::string>& vec, std::string_view target) {
    return std::find(vec.begin(), vec.end(), target) != vec.end();
}

void AddUnique(std::vector<std::string>& vec, const std::string& val) {
    if (!val.empty() && !Contains(vec, val)) {
        vec.push_back(val);
    }
}

void RemoveValue(std::vector<std::string>& vec, std::string_view val) {
    vec.erase(std::remove(vec.begin(), vec.end(), val), vec.end());
}

CardIR ParseCardIRJson(uint32_t key_code, const nlohmann::json& j) {
    CardIR c;
    c.code = j.value("code", key_code);
    c.name = j.value("name", std::string{});
    c.alias = j.value("alias", 0U);
    c.type = j.value("type", 0U);
    c.attribute = j.value("attribute", 0U);
    c.race = j.value("race", 0U);
    c.level = j.value("level", 0U);
    c.atk = j.value("atk", 0);
    c.def = j.value("def", 0);
    c.lscale = j.value("lscale", 0U);
    c.rscale = j.value("rscale", 0U);
    c.link_marker = j.value("link_marker", 0U);
    c.setcodes = j.value("setcodes", std::vector<uint32_t>{});
    c.has_script = j.value("has_script", false);
    c.effect_types = j.value("effect_types", std::vector<std::string>{});
    c.categories = j.value("categories", std::vector<std::string>{});
    c.trigger_events = j.value("trigger_events", std::vector<std::string>{});
    c.activate_locations = j.value("activate_locations", std::vector<std::string>{});
    c.is_handtrap = j.value("is_handtrap", false);
    c.has_hopt = j.value("has_hopt", false);
    c.locks = j.value("locks", std::vector<std::string>{});
    c.bridge_tags = j.value("bridge_tags", std::vector<std::string>{});
    c.parse_confidence = j.value("parse_confidence", std::string{"fallback"});

    if (j.contains("effects") && j["effects"].is_array()) {
        c.effects.reserve(j["effects"].size());
        for (const auto& ej : j["effects"]) {
            EffectIR e;
            e.effect_id = ej.value("effect_id", std::string{});
            e.effect_type = ej.value("effect_type", std::vector<std::string>{});
            e.event_codes = ej.value("event_codes", std::vector<std::string>{});
            e.range = ej.value("range", std::vector<std::string>{});
            e.categories = ej.value("categories", std::vector<std::string>{});
            e.has_hopt = ej.value("has_hopt", false);
            e.cost_actions = ej.value("cost_actions", std::vector<std::string>{});
            e.op_actions = ej.value("op_actions", std::vector<std::string>{});
            e.cost_tags = ej.value("cost_tags", std::vector<std::string>{});
            c.effects.push_back(std::move(e));
        }
    }
    return c;
}

bool ApplyOverrideFlag(CardIR& c, const std::string& flag, bool enable, std::string* err_msg) {
    if (flag == "is_handtrap") {
        c.is_handtrap = enable;
        return true;
    }
    if (flag == "has_hopt") {
        c.has_hopt = enable;
        return true;
    }
    if (flag == "can_negate") {
        if (enable) {
            AddUnique(c.categories, "NEGATE");
            AddUnique(c.bridge_tags, "NEGATOR");
        } else {
            RemoveValue(c.categories, "NEGATE");
            RemoveValue(c.bridge_tags, "NEGATOR");
        }
        return true;
    }
    if (flag == "can_destroy") {
        if (enable) {
            AddUnique(c.categories, "DESTROY");
            AddUnique(c.bridge_tags, "DESTROY_TRIGGER");
        } else {
            RemoveValue(c.categories, "DESTROY");
            RemoveValue(c.bridge_tags, "DESTROY_TRIGGER");
        }
        return true;
    }
    if (flag == "can_search") {
        if (enable) {
            AddUnique(c.categories, "SEARCH");
            AddUnique(c.bridge_tags, "DECK_SEARCHER");
        } else {
            RemoveValue(c.categories, "SEARCH");
            RemoveValue(c.bridge_tags, "DECK_SEARCHER");
        }
        return true;
    }
    if (flag == "gy_floater") {
        if (enable) {
            AddUnique(c.bridge_tags, "GY_FLOATER");
        } else {
            RemoveValue(c.bridge_tags, "GY_FLOATER");
        }
        return true;
    }
    if (flag == "extra_deck_lock") {
        if (enable) {
            AddUnique(c.locks, "CANNOT_SPECIAL_SUMMON");
            AddUnique(c.bridge_tags, "EXTRA_DECK_LOCK");
        } else {
            RemoveValue(c.locks, "CANNOT_SPECIAL_SUMMON");
            RemoveValue(c.bridge_tags, "EXTRA_DECK_LOCK");
        }
        return true;
    }
    static const std::unordered_set<std::string> kKnownBridgeTags = {
        "DESTROY_TRIGGER", "GY_FLOATER", "DECK_SEARCHER", "NEGATOR", "EXTRA_DECK_LOCK"
    };
    if (kKnownBridgeTags.count(flag) > 0) {
        if (enable) AddUnique(c.bridge_tags, flag);
        else RemoveValue(c.bridge_tags, flag);
        return true;
    }
    if (err_msg) {
        *err_msg = "Unsupported ir_override flag: " + flag;
    }
    return false;
}

std::string NormalizeZoneLocation(const std::string& zone) {
    if (zone.rfind("LOCATION_", 0) == 0) return zone;
    if (zone == "HAND") return "LOCATION_HAND";
    if (zone == "GRAVE" || zone == "GY") return "LOCATION_GRAVE";
    if (zone == "MZONE" || zone == "FIELD") return "LOCATION_MZONE";
    if (zone == "SZONE") return "LOCATION_SZONE";
    if (zone == "DECK") return "LOCATION_DECK";
    if (zone == "REMOVED" || zone == "BANISHED") return "LOCATION_REMOVED";
    if (zone == "EXTRA") return "LOCATION_EXTRA";
    return zone;
}

std::string NormalizeImpactCategory(const std::string& impact) {
    if (impact == "NEGATE_EFFECT" || impact == "NEGATE_ACTIVATION" || impact == "NEGATE") return "NEGATE";
    if (impact == "DISABLE" || impact == "NEGATE_MONSTER") return "DISABLE";
    if (impact == "DESTROY") return "DESTROY";
    if (impact == "SEARCH") return "SEARCH";
    if (impact == "TOHAND" || impact == "ADD_TO_HAND") return "TOHAND";
    if (impact == "SPECIAL_SUMMON") return "SPECIAL_SUMMON";
    if (impact == "TOGRAVE" || impact == "SEND_TO_GY") return "TOGRAVE";
    if (impact == "REMOVE" || impact == "BANISH") return "REMOVE";
    if (impact == "DRAW") return "DRAW";
    return impact;
}

} // namespace

bool CardIR::HasCategory(std::string_view cat) const {
    return Contains(categories, cat);
}

bool CardIR::HasLock(std::string_view lock) const {
    return Contains(locks, lock);
}

bool CardIR::HasTriggerEvent(std::string_view ev) const {
    return Contains(trigger_events, ev);
}

bool CardIR::HasBeneficialCost() const {
    for (const auto& eff : effects) {
        if (Contains(eff.cost_tags, "GY_SETUP_COST") ||
            Contains(eff.cost_tags, "DESTROY_SYNERGY_COST")) {
            return true;
        }
    }
    return false;
}

bool CardIR::HasCostAction(std::string_view action) const {
    for (const auto& eff : effects) {
        if (Contains(eff.cost_actions, action)) {
            return true;
        }
    }
    return false;
}

bool CardIR::HasOpAction(std::string_view action) const {
    for (const auto& eff : effects) {
        if (Contains(eff.op_actions, action)) {
            return true;
        }
    }
    return false;
}

bool CardIRDatabase::LoadFromFile(const std::string& json_path, std::string* err_msg) {
    std::ifstream ifs(json_path);
    if (!ifs.is_open()) {
        if (err_msg) {
            *err_msg = "Failed to open Card-IR file: " + json_path;
        }
        return false;
    }

    nlohmann::json root;
    try {
        ifs >> root;
    } catch (const std::exception& e) {
        if (err_msg) {
            *err_msg = std::string("JSON parse error: ") + e.what();
        }
        return false;
    }

    if (!root.is_object()) {
        if (err_msg) {
            *err_msg = "Card-IR JSON root must be an object";
        }
        return false;
    }

    cards_.clear();
    overlay_cards_.clear();
    cards_.reserve(root.size());
    for (auto it = root.begin(); it != root.end(); ++it) {
        uint32_t key_code = 0;
        try {
            key_code = static_cast<uint32_t>(std::stoul(it.key()));
        } catch (...) {
            key_code = 0;
        }
        CardIR c = ParseCardIRJson(key_code, it.value());
        cards_.emplace(c.code, std::move(c));
    }
    return true;
}

bool CardIRDatabase::LoadOverlayFile(const std::string& json_path, std::string* err_msg) {
    std::ifstream ifs(json_path);
    if (!ifs.is_open()) {
        if (err_msg) {
            *err_msg = "Failed to open Card-IR overlay file: " + json_path;
        }
        return false;
    }

    nlohmann::json root;
    try {
        ifs >> root;
    } catch (const std::exception& e) {
        if (err_msg) {
            *err_msg = std::string("Overlay JSON parse error: ") + e.what();
        }
        return false;
    }

    if (!root.is_object()) {
        if (err_msg) {
            *err_msg = "Card-IR overlay JSON root must be an object";
        }
        return false;
    }

    const nlohmann::json* cards_obj = &root;
    if (root.contains("cards") && root["cards"].is_object()) {
        cards_obj = &root["cards"];
    }
    for (auto it = cards_obj->begin(); it != cards_obj->end(); ++it) {
        if (!it.value().is_object()) {
            if (err_msg) {
                *err_msg = "Overlay entry must be an object: " + it.key();
            }
            return false;
        }
        uint32_t key_code = 0;
        try {
            key_code = static_cast<uint32_t>(std::stoul(it.key()));
        } catch (...) {
            if (err_msg) {
                *err_msg = "Invalid overlay card key: " + it.key();
            }
            return false;
        }
        CardIR c = ParseCardIRJson(key_code, it.value());
        if (c.code == 0) {
            c.code = key_code;
        }
        overlay_cards_[c.code] = std::move(c);
    }
    return true;
}

bool CardIRDatabase::ApplyOverrideJson(const std::string& json_path, std::string* err_msg) {
    std::ifstream ifs(json_path);
    if (!ifs.is_open()) {
        if (err_msg) {
            *err_msg = "Failed to open ir_override file: " + json_path;
        }
        return false;
    }

    nlohmann::json root;
    try {
        ifs >> root;
    } catch (const std::exception& e) {
        if (err_msg) {
            *err_msg = std::string("ir_override JSON parse error: ") + e.what();
        }
        return false;
    }

    if (!root.is_object() || root.value("schema_version", 0) != 1) {
        if (err_msg) {
            *err_msg = "ir_override.json requires schema_version == 1";
        }
        return false;
    }
    if (!root.contains("overrides") || !root["overrides"].is_object()) {
        if (err_msg) {
            *err_msg = "ir_override.json requires object field 'overrides'";
        }
        return false;
    }

    static const std::unordered_set<std::string> kAllowedPatchKeys = {
        "mode", "flags_add", "flags_remove", "effect_hints", "reason", "verified_by"
    };
    static const std::unordered_set<std::string> kAllowedHintKeys = {
        "trigger_zone", "timing", "cost", "impact", "disruption_tier"
    };

    // Validate & stage into a temporary map so failures never leave partial state.
    std::vector<std::pair<uint32_t, CardIR>> staged;
    const auto& overrides = root["overrides"];
    for (auto it = overrides.begin(); it != overrides.end(); ++it) {
        uint32_t code = 0;
        try {
            code = static_cast<uint32_t>(std::stoul(it.key()));
        } catch (...) {
            if (err_msg) *err_msg = "Invalid card code in ir_override: " + it.key();
            return false;
        }
        const auto& patch = it.value();
        if (!patch.is_object()) {
            if (err_msg) *err_msg = "Override patch must be object for card " + it.key();
            return false;
        }
        for (auto pit = patch.begin(); pit != patch.end(); ++pit) {
            if (kAllowedPatchKeys.count(pit.key()) == 0) {
                if (err_msg) *err_msg = "Unknown ir_override key '" + pit.key() + "' for card " + it.key();
                return false;
            }
        }
        const std::string mode = patch.value("mode", std::string("merge"));
        if (mode != "merge" && mode != "replace") {
            if (err_msg) *err_msg = "Invalid override mode '" + mode + "' for card " + it.key();
            return false;
        }

        CardIR next;
        if (mode == "merge") {
            auto ov_it = overlay_cards_.find(code);
            if (ov_it != overlay_cards_.end()) {
                next = ov_it->second;
            } else {
                auto base_it = cards_.find(code);
                if (base_it != cards_.end()) {
                    next = base_it->second;
                } else {
                    next.code = code;
                }
            }
        } else {
            // Replace mode clears parsed effects/flags while preserving basic card identity if known.
            const CardIR* src = nullptr;
            auto ov_it = overlay_cards_.find(code);
            if (ov_it != overlay_cards_.end()) {
                src = &ov_it->second;
            } else {
                auto base_it = cards_.find(code);
                if (base_it != cards_.end()) {
                    src = &base_it->second;
                }
            }
            if (src != nullptr) {
                next.code = src->code;
                next.name = src->name;
                next.alias = src->alias;
                next.type = src->type;
                next.attribute = src->attribute;
                next.race = src->race;
                next.level = src->level;
                next.atk = src->atk;
                next.def = src->def;
                next.lscale = src->lscale;
                next.rscale = src->rscale;
                next.link_marker = src->link_marker;
                next.setcodes = src->setcodes;
                next.has_script = src->has_script;
            } else {
                next.code = code;
            }
        }
        next.code = code;

        if (patch.contains("flags_add")) {
            if (!patch["flags_add"].is_array()) {
                if (err_msg) *err_msg = "flags_add must be an array for card " + it.key();
                return false;
            }
            for (const auto& fv : patch["flags_add"]) {
                if (!fv.is_string() || !ApplyOverrideFlag(next, fv.get<std::string>(), true, err_msg)) {
                    return false;
                }
            }
        }
        if (patch.contains("flags_remove")) {
            if (!patch["flags_remove"].is_array()) {
                if (err_msg) *err_msg = "flags_remove must be an array for card " + it.key();
                return false;
            }
            for (const auto& fv : patch["flags_remove"]) {
                if (!fv.is_string() || !ApplyOverrideFlag(next, fv.get<std::string>(), false, err_msg)) {
                    return false;
                }
            }
        }
        if (patch.contains("effect_hints")) {
            if (!patch["effect_hints"].is_array()) {
                if (err_msg) *err_msg = "effect_hints must be an array for card " + it.key();
                return false;
            }
            size_t hint_idx = 0;
            for (const auto& hj : patch["effect_hints"]) {
                if (!hj.is_object()) {
                    if (err_msg) *err_msg = "effect_hints element must be object for card " + it.key();
                    return false;
                }
                for (auto hit = hj.begin(); hit != hj.end(); ++hit) {
                    if (kAllowedHintKeys.count(hit.key()) == 0) {
                        if (err_msg) *err_msg = "Unknown effect_hint key '" + hit.key() + "' for card " + it.key();
                        return false;
                    }
                }
                EffectIR eff;
                eff.effect_id = "override_e" + std::to_string(++hint_idx);
                if (hj.contains("trigger_zone") && hj["trigger_zone"].is_string()) {
                    const std::string loc = NormalizeZoneLocation(hj["trigger_zone"].get<std::string>());
                    AddUnique(eff.range, loc);
                    AddUnique(next.activate_locations, loc);
                }
                if (hj.contains("timing") && hj["timing"].is_string()) {
                    const std::string timing = hj["timing"].get<std::string>();
                    if (timing == "QUICK") {
                        AddUnique(eff.effect_type, "QUICK_O");
                        AddUnique(next.effect_types, "QUICK_O");
                    } else if (timing == "IGNITION") {
                        AddUnique(eff.effect_type, "IGNITION");
                        AddUnique(next.effect_types, "IGNITION");
                    } else if (timing == "TRIGGER") {
                        AddUnique(eff.effect_type, "TRIGGER_O");
                        AddUnique(next.effect_types, "TRIGGER_O");
                    } else if (timing == "CONTINUOUS") {
                        AddUnique(eff.effect_type, "CONTINUOUS");
                        AddUnique(next.effect_types, "CONTINUOUS");
                    } else {
                        AddUnique(eff.effect_type, timing);
                        AddUnique(next.effect_types, timing);
                    }
                }
                if (hj.contains("cost") && hj["cost"].is_string()) {
                    AddUnique(eff.cost_actions, hj["cost"].get<std::string>());
                }
                if (hj.contains("impact") && hj["impact"].is_array()) {
                    for (const auto& iv : hj["impact"]) {
                        if (iv.is_string()) {
                            const std::string raw_imp = iv.get<std::string>();
                            const std::string cat = NormalizeImpactCategory(raw_imp);
                            AddUnique(eff.categories, cat);
                            AddUnique(eff.op_actions, raw_imp);
                            AddUnique(next.categories, cat);
                            if (cat == "NEGATE" || cat == "DISABLE") {
                                AddUnique(next.bridge_tags, "NEGATOR");
                            } else if (cat == "DESTROY") {
                                AddUnique(next.bridge_tags, "DESTROY_TRIGGER");
                            } else if (cat == "SEARCH" || cat == "TOHAND") {
                                AddUnique(next.bridge_tags, "DECK_SEARCHER");
                            }
                        }
                    }
                }
                eff.has_hopt = next.has_hopt;
                next.effects.push_back(std::move(eff));
            }
        }
        next.parse_confidence = "override_v1";
        staged.emplace_back(code, std::move(next));
    }

    for (auto& kv : staged) {
        overlay_cards_[kv.first] = std::move(kv.second);
    }
    return true;
}

void CardIRDatabase::ClearOverlay() {
    overlay_cards_.clear();
}

const CardIR* CardIRDatabase::Find(uint32_t code) const {
    auto oit = overlay_cards_.find(code);
    if (oit != overlay_cards_.end()) {
        return &oit->second;
    }
    auto it = cards_.find(code);
    return (it == cards_.end()) ? nullptr : &it->second;
}

const CardIR* CardIRDatabase::FindBase(uint32_t code) const {
    auto it = cards_.find(code);
    return (it == cards_.end()) ? nullptr : &it->second;
}

} // namespace ygo_ai
