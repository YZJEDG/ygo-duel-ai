#include "ir/card_ir.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>

namespace ygo_ai {

namespace {

bool Contains(const std::vector<std::string>& vec, std::string_view target) {
    return std::find(vec.begin(), vec.end(), target) != vec.end();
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
    cards_.reserve(root.size());
    for (auto it = root.begin(); it != root.end(); ++it) {
        const auto& j = it.value();
        CardIR c;
        c.code = j.value("code", 0U);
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
        cards_.emplace(c.code, std::move(c));
    }
    return true;
}

const CardIR* CardIRDatabase::Find(uint32_t code) const {
    auto it = cards_.find(code);
    return (it == cards_.end()) ? nullptr : &it->second;
}

} // namespace ygo_ai
