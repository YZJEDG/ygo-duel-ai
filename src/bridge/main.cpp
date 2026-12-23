#include "bridge/duel_runner.h"

#include <iostream>

int main() {
    ygo_ai::DuelConfig cfg;
    cfg.cdb_path = "assets/cards.cdb";
    cfg.script_dir = "assets/script";
    cfg.deck0_path = "assets/decks/fire_king_p0.ydk";
    cfg.deck1_path = "assets/decks/fire_king_p1.ydk";
    cfg.seed = 20261223;

    ygo_ai::DuelRunner runner(cfg);
    const auto result = runner.RunRandomMatch();

    std::cout << "[ygo-duel-ai] Headless Harness initialized. "
              << "winner=" << result.winner
              << ", turns=" << result.turns
              << ", decisions=" << result.decisions << "\n";
    return 0;
}
