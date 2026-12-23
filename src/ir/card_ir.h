#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ygo_ai {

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

    bool HasCategory(std::string_view cat) const;
    bool HasLock(std::string_view lock) const;
    bool HasTriggerEvent(std::string_view ev) const;
};

class CardIRDatabase {
public:
    bool LoadFromFile(const std::string& json_path, std::string* err_msg = nullptr);
    const CardIR* Find(uint32_t code) const;
    size_t Size() const { return cards_.size(); }

private:
    std::unordered_map<uint32_t, CardIR> cards_;
};

} // namespace ygo_ai
