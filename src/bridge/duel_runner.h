#pragma once

#include <cstdint>
#include <string>

namespace ygo_ai {

struct DuelConfig {
    std::string cdb_path;
    std::string script_dir;
    std::string deck0_path;
    std::string deck1_path;
    uint32_t seed = 42;
};

struct DuelResult {
    int winner = -1; // 0 或 1，-1 表示平局/未决
    uint32_t turns = 0;
    uint32_t decisions = 0;
};

class DuelRunner {
public:
    explicit DuelRunner(DuelConfig config);
    ~DuelRunner();

    DuelRunner(const DuelRunner&) = delete;
    DuelRunner& operator=(const DuelRunner&) = delete;

    DuelResult RunRandomMatch();

private:
    DuelConfig config_;
    intptr_t pduel_ = 0;
};

} // namespace ygo_ai
