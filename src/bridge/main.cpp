#include "bridge/duel_runner.h"

#include "ocgapi.h"
#include <nlohmann/json.hpp>
#include <sqlite3.h>

#include <cstdint>
#include <iostream>
#include <string>

int main() {
    const std::string cdb_path = "assets/cards.cdb";

    // 1. SQLite3 smoke check
    sqlite3* db = nullptr;
    int card_count = -1;
    if (sqlite3_open_v2(cdb_path.c_str(), &db, SQLITE_OPEN_READONLY, nullptr) == SQLITE_OK) {
        sqlite3_stmt* stmt = nullptr;
        if (sqlite3_prepare_v2(db, "SELECT COUNT(*) FROM datas;", -1, &stmt, nullptr) == SQLITE_OK) {
            if (sqlite3_step(stmt) == SQLITE_ROW) {
                card_count = sqlite3_column_int(stmt, 0);
            }
            sqlite3_finalize(stmt);
        }
        sqlite3_close(db);
    } else {
        std::cerr << "[ygo-duel-ai] Failed to open " << cdb_path << "\n";
        if (db) sqlite3_close(db);
        return 1;
    }

    // 2. ocgcore + Lua 5.3 smoke check
    intptr_t pduel = create_duel(20261223);
    const bool ocgcore_ok = (pduel != 0);
    if (ocgcore_ok) {
        end_duel(pduel);
    }

    // 3. nlohmann/json smoke check
    nlohmann::json summary = {
        {"project", "ygo-duel-ai"},
        {"cdb_path", cdb_path},
        {"card_count", card_count},
        {"ocgcore_create_end_ok", ocgcore_ok},
        {"seed", 20261223}
    };

    std::cout << summary.dump() << "\n";
    return (card_count > 0 && ocgcore_ok) ? 0 : 1;
}
