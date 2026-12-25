#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ygo_ai {

struct EffectIR {
    std::string effect_id;
    std::vector<std::string> effect_type;
    std::vector<std::string> event_codes;
    std::vector<std::string> range;
    std::vector<std::string> categories;
    bool has_hopt = false;
    std::vector<std::string> cost_actions;
    std::vector<std::string> op_actions;
    std::vector<std::string> cost_tags;
};

struct CardIR {
    uint32_t code = 0;
    std::string name;
    uint32_t alias = 0;
    uint32_t type = 0;
    uint32_t attribute = 0;
    uint32_t race = 0;
    uint32_t level = 0;
    int32_t atk = 0;
    int32_t def = 0;
    uint32_t lscale = 0;
    uint32_t rscale = 0;
    uint32_t link_marker = 0;
    std::vector<uint32_t> setcodes;
    bool has_script = false;
    std::vector<std::string> effect_types;
    std::vector<std::string> categories;
    std::vector<std::string> trigger_events;
    std::vector<std::string> activate_locations;
    bool is_handtrap = false;
    bool has_hopt = false;
    std::vector<std::string> locks;
    std::vector<std::string> bridge_tags;

    // v2 3-layer fields (backward compatible with v1 JSON)
    std::string parse_confidence = "fallback";
    std::vector<EffectIR> effects;

    bool HasCategory(std::string_view cat) const;
    bool HasLock(std::string_view lock) const;
    bool HasTriggerEvent(std::string_view ev) const;
    bool HasBeneficialCost() const;
    bool HasCostAction(std::string_view action) const;
    bool HasOpAction(std::string_view action) const;
};

class CardIRDatabase {
public:
    bool LoadFromFile(const std::string& json_path, std::string* err_msg = nullptr);
    bool LoadOverlayFile(const std::string& json_path, std::string* err_msg = nullptr);
    bool ApplyOverrideJson(const std::string& json_path, std::string* err_msg = nullptr);
    void ClearOverlay();
    const CardIR* Find(uint32_t code) const;
    const CardIR* FindBase(uint32_t code) const;
    size_t Size() const { return cards_.size(); }
    size_t OverlaySize() const { return overlay_cards_.size(); }

private:
    std::unordered_map<uint32_t, CardIR> cards_;
    std::unordered_map<uint32_t, CardIR> overlay_cards_;
};

} // namespace ygo_ai
