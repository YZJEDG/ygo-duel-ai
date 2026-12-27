#include "bridge/duel_runner.h"
#include "belief/belief_engine.h"
#include "bridge/random_agent.h"
#include "decision/ir_heuristic_agent.h"
#include "decision/onnx_pv_agent.h"
#include "decision/pv_evaluator.h"
#include "encoder/tensor_encoder.h"
#include "ir/card_ir.h"

#include "card.h"
#include "card_data.h"
#include "common.h"
#include "duel.h"
#include "field.h"
#include "ocgapi.h"
#include <sqlite3.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stack>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ygo_ai {

namespace {

struct CoreEnv {
    std::unordered_map<uint32_t, card_data> cards;
    std::unordered_map<std::string, DeckData> deck_cache;
    std::unordered_map<std::string, std::vector<uint8_t>> script_cache;
    std::string script_dir;
    std::string extra_script_dir;
    std::vector<std::string> extra_script_dirs;
    uint32_t script_errors = 0;
    std::string loaded_cdb;
    std::vector<std::string> loaded_overlay_cdbs;
    bool capture_errors = false;
    std::vector<std::string> captured_errors;
};

CoreEnv g_env;

uint32_t CardReaderCallback(uint32_t code, card_data* data) {
    if (!data) {
        return 0;
    }
    auto it = g_env.cards.find(code);
    if (it == g_env.cards.end()) {
        data->clear();
        return 0;
    }
    *data = it->second;
    return 0;
}

uint8_t* ScriptReaderCallback(const char* script_name, int* len) {
    if (!script_name || !len) {
        return nullptr;
    }
    std::string rel(script_name);
    if (rel.rfind("./script/", 0) == 0) {
        rel = rel.substr(9);
    } else if (rel.rfind("script/", 0) == 0) {
        rel = rel.substr(7);
    } else if (rel.rfind("./", 0) == 0) {
        rel = rel.substr(2);
    }
    auto it = g_env.script_cache.find(rel);
    if (it != g_env.script_cache.end()) {
        if (it->second.empty()) {
            *len = 0;
            return nullptr;
        }
        *len = static_cast<int>(it->second.size());
        return it->second.data();
    }
    auto try_read = [&](const std::string& base_dir, std::vector<uint8_t>& out_buf) -> bool {
        if (base_dir.empty()) {
            return false;
        }
        const std::string full_path = base_dir + "/" + rel;
        std::ifstream ifs(full_path, std::ios::binary | std::ios::ate);
        if (!ifs.is_open()) {
            return false;
        }
        const auto size = ifs.tellg();
        if (size <= 0) {
            return false;
        }
        out_buf.resize(static_cast<size_t>(size));
        ifs.seekg(0, std::ios::beg);
        ifs.read(reinterpret_cast<char*>(out_buf.data()), size);
        return true;
    };
    std::vector<uint8_t> buf;
    bool found = false;
    for (const auto& dir : g_env.extra_script_dirs) {
        if (try_read(dir, buf)) {
            found = true;
            break;
        }
    }
    if (!found && try_read(g_env.extra_script_dir, buf)) {
        found = true;
    }
    if (!found && try_read(g_env.script_dir, buf)) {
        found = true;
    }
    if (!found) {
        g_env.script_cache.emplace(rel, std::vector<uint8_t>{});
        *len = 0;
        return nullptr;
    }
    auto [ins_it, _] = g_env.script_cache.emplace(rel, std::move(buf));
    *len = static_cast<int>(ins_it->second.size());
    return ins_it->second.data();
}

uint32_t MessageHandlerCallback(intptr_t pduel, uint32_t msg_type) {
    (void)msg_type;
    char msg_buf[1024]{};
    get_log_message(pduel, msg_buf);
    ++g_env.script_errors;
    if (g_env.capture_errors) {
        g_env.captured_errors.emplace_back(msg_buf);
    }
    std::cerr << "[ocgcore error] " << msg_buf << "\n";
    return 0;
}

bool LoadSingleCdbReadonly(const std::string& path, std::unordered_map<uint32_t, card_data>& out_cards) {
    sqlite3* db = nullptr;
    const int open_rc = sqlite3_open_v2(path.c_str(), &db, SQLITE_OPEN_READONLY, nullptr);
    if (open_rc != SQLITE_OK) {
        std::cerr << "[ocgcore error] sqlite3_open_v2 failed for '" << path << "' rc=" << open_rc
                  << (db ? (std::string(" msg=") + sqlite3_errmsg(db)) : "") << "\n";
        if (db) {
            sqlite3_close(db);
        }
        return false;
    }
    sqlite3_busy_timeout(db, 3000);
    const char* sql = "SELECT id, ot, alias, setcode, type, atk, def, level, race, attribute FROM datas;";
    sqlite3_stmt* stmt = nullptr;
    bool ok = false;
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) == SQLITE_OK) {
        ok = true;
        while (sqlite3_step(stmt) == SQLITE_ROW) {
            card_data cd;
            cd.code = static_cast<uint32_t>(sqlite3_column_int64(stmt, 0));
            cd.alias = static_cast<uint32_t>(sqlite3_column_int64(stmt, 2));
            const uint64_t setcode_u64 = static_cast<uint64_t>(sqlite3_column_int64(stmt, 3));
            write_setcode(cd.setcode, setcode_u64);
            cd.type = static_cast<uint32_t>(sqlite3_column_int64(stmt, 4));
            cd.attack = sqlite3_column_int(stmt, 5);
            cd.defense = sqlite3_column_int(stmt, 6);
            const uint32_t raw_level = static_cast<uint32_t>(sqlite3_column_int64(stmt, 7));
            cd.level = raw_level & 0xffU;
            cd.lscale = (raw_level >> 24) & 0xffU;
            cd.rscale = (raw_level >> 16) & 0xffU;
            cd.race = static_cast<uint32_t>(sqlite3_column_int64(stmt, 8));
            cd.attribute = static_cast<uint32_t>(sqlite3_column_int64(stmt, 9));
            if (cd.type & TYPE_LINK) {
                cd.link_marker = static_cast<uint32_t>(cd.defense);
                cd.defense = 0;
            }
            out_cards[cd.code] = cd;
        }
        sqlite3_finalize(stmt);
    }
    sqlite3_close(db);
    return ok;
}

bool EnsureEnvLoaded(
    const std::string& cdb_path,
    const std::string& script_dir,
    const std::string& extra_script_dir = "",
    const std::vector<std::string>& overlay_cdbs = {},
    const std::vector<std::string>& extra_script_dirs = {}) {
    if (g_env.script_dir != script_dir ||
        g_env.extra_script_dir != extra_script_dir ||
        g_env.extra_script_dirs != extra_script_dirs) {
        g_env.script_cache.clear();
        g_env.script_dir = script_dir;
        g_env.extra_script_dir = extra_script_dir;
        g_env.extra_script_dirs = extra_script_dirs;
    }
    if (g_env.loaded_cdb == cdb_path &&
        g_env.loaded_overlay_cdbs == overlay_cdbs &&
        !g_env.cards.empty()) {
        return true;
    }
    std::unordered_map<uint32_t, card_data> next_cards;
    if (!LoadSingleCdbReadonly(cdb_path, next_cards)) {
        return false;
    }
    for (const auto& ov : overlay_cdbs) {
        if (ov.empty()) continue;
        if (!LoadSingleCdbReadonly(ov, next_cards)) {
            return false;
        }
    }
    g_env.cards = std::move(next_cards);
    g_env.loaded_cdb = cdb_path;
    g_env.loaded_overlay_cdbs = overlay_cdbs;
    g_env.script_cache.clear();
    return !g_env.cards.empty();
}

const DeckData& LoadYdkCached(const std::string& path) {
    auto it = g_env.deck_cache.find(path);
    if (it != g_env.deck_cache.end()) {
        return it->second;
    }
    DeckData d;
    std::ifstream ifs(path);
    if (ifs.is_open()) {
        std::string line;
        int section = 0;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.empty()) continue;
            if (line == "#main") { section = 1; continue; }
            if (line == "#extra") { section = 2; continue; }
            if (line == "!side") { section = 3; continue; }
            if (line[0] == '#') continue;
            uint32_t code = 0;
            try {
                code = static_cast<uint32_t>(std::stoul(line));
            } catch (...) {
                continue;
            }
            if (section == 1) d.main.push_back(code);
            else if (section == 2) d.extra.push_back(code);
            else if (section == 3 && d.side.size() < 15) d.side.push_back(code);
        }
    }
    return g_env.deck_cache.emplace(path, std::move(d)).first->second;
}

int ScoreSideCardForTurn(uint32_t code, bool going_first, bool is_extra, const CardIRDatabase* ir_db) {
    if (is_extra) {
        // Keep extra-deck swaps conservative unless IR strongly differentiates
        return 0;
    }
    const auto it = g_env.cards.find(code);
    const uint32_t ctype = (it != g_env.cards.end()) ? it->second.type : 0;
    const CardIR* ir = ir_db ? ir_db->Find(code) : nullptr;
    const bool is_trap = (ctype & TYPE_TRAP) != 0;
    const bool is_counter_trap = is_trap && ((ctype & TYPE_COUNTER) != 0);
    const bool is_quick_spell = ((ctype & TYPE_SPELL) != 0) && ((ctype & TYPE_QUICKPLAY) != 0);
    const bool is_normal_spell = ((ctype & TYPE_SPELL) != 0) && ((ctype & TYPE_NORMAL) != 0);
    const bool is_handtrap = ir && ir->is_handtrap;
    const bool has_negate = ir && (ir->HasCategory("NEGATE") || ir->HasCategory("DISABLE") ||
                                   ir->HasOpAction("NEGATE") || ir->HasOpAction("NEGATE_EFFECT"));
    const bool has_board_break = ir && (ir->HasCategory("DESTROY") || ir->HasCategory("REMOVE") ||
                                        ir->HasCategory("TOHAND") || ir->HasCategory("TODECK") ||
                                        ir->HasOpAction("DESTROY") || ir->HasOpAction("REMOVE"));
    const bool has_search = ir && (ir->HasCategory("SEARCH") || ir->HasCategory("DRAW") ||
                                   ir->HasOpAction("SEARCH") || ir->HasOpAction("DRAW"));

    if (going_first) {
        int s = 0;
        if (is_counter_trap) s += 5;
        else if (is_trap) s += 4;
        if (has_negate) s += 3;
        if (is_quick_spell && (has_negate || has_board_break)) s += 2;
        if (has_search) s += 1;
        if (is_handtrap && !is_trap) s += 1;
        if (is_normal_spell && has_board_break && !has_search) s -= 2;
        return s;
    }
    int s = 0;
    if (is_handtrap) s += 5;
    if (is_normal_spell && has_board_break) s += 4;
    if (is_quick_spell && has_board_break) s += 3;
    if (has_negate && !is_trap) s += 2;
    if (has_search) s += 1;
    if (is_trap && !is_handtrap) s -= 3;
    return s;
}

class BufReader {
public:
    BufReader(const uint8_t* data, int32_t len)
        : data_(data), len_(len), pos_(0) {}

    bool Has(int32_t n) const { return pos_ + n <= len_; }
    int32_t Remaining() const { return len_ - pos_; }

    uint8_t ReadU8() {
        if (!Has(1)) return 0;
        return data_[pos_++];
    }
    uint16_t ReadU16() {
        uint16_t v = 0;
        if (Has(2)) {
            std::memcpy(&v, data_ + pos_, 2);
            pos_ += 2;
        }
        return v;
    }
    uint32_t ReadU32() {
        uint32_t v = 0;
        if (Has(4)) {
            std::memcpy(&v, data_ + pos_, 4);
            pos_ += 4;
        }
        return v;
    }
    void Skip(int32_t n) {
        pos_ = std::min(len_, pos_ + n);
    }

private:
    const uint8_t* data_;
    int32_t len_;
    int32_t pos_;
};

uint32_t CheckFogOfWar(const FullDuelState& state) {
    uint32_t violations = 0;
    if (!std::is_sorted(state.my_deck_multiset.begin(), state.my_deck_multiset.end())) {
        ++violations;
    }
    for (const auto& c : state.field_cards) {
        if (c.controller == state.perspective_player) {
            continue;
        }
        if (c.location == LOCATION_HAND && !c.is_masked && !(c.position & POS_FACEUP)) {
            ++violations;
        }
        if ((c.location == LOCATION_MZONE || c.location == LOCATION_SZONE ||
             c.location == LOCATION_REMOVED || c.location == LOCATION_EXTRA) &&
            (c.position & POS_FACEDOWN) && (!c.is_masked || c.code != 0)) {
            ++violations;
        }
    }
    return violations;
}

void ReadInfoLoc(BufReader& r, uint8_t* out_con, uint8_t* out_loc, uint8_t* out_seq) {
    const uint32_t info_loc = r.ReadU32();
    if (out_con) *out_con = static_cast<uint8_t>(info_loc & 1U);
    if (out_loc) *out_loc = static_cast<uint8_t>((info_loc >> 8) & 0xFFU);
    if (out_seq) *out_seq = static_cast<uint8_t>((info_loc >> 16) & 0xFFU);
}

std::vector<std::vector<uint8_t>> GenerateSelectCardCombos(
    uint8_t count,
    uint8_t pick,
    uint8_t me,
    const std::vector<uint8_t>& cons,
    size_t max_combos = 8) {
    std::vector<std::vector<uint8_t>> chosen;
    if (pick == 0 || count < pick || max_combos == 0) {
        return chosen;
    }
    auto emit_lex = [](const std::vector<uint8_t>& pool,
                       size_t k,
                       size_t limit,
                       std::vector<std::vector<uint8_t>>& out) {
        if (k == 0 || pool.size() < k || limit == 0) {
            return;
        }
        std::vector<size_t> pos(k);
        for (size_t i = 0; i < k; ++i) pos[i] = i;
        while (out.size() < limit) {
            std::vector<uint8_t> combo;
            combo.reserve(k);
            for (size_t i = 0; i < k; ++i) combo.push_back(pool[pos[i]]);
            out.push_back(std::move(combo));
            size_t idx = k;
            while (idx > 0) {
                --idx;
                if (pos[idx] != idx + pool.size() - k) {
                    ++pos[idx];
                    for (size_t j = idx + 1; j < k; ++j) {
                        pos[j] = pos[j - 1] + 1;
                    }
                    break;
                }
                if (idx == 0) {
                    return;
                }
            }
        }
    };
    std::vector<uint8_t> opp_idx;
    std::vector<uint8_t> self_idx;
    opp_idx.reserve(count);
    self_idx.reserve(count);
    for (uint8_t i = 0; i < count; ++i) {
        if (i < cons.size() && cons[i] != me) {
            opp_idx.push_back(i);
        } else {
            self_idx.push_back(i);
        }
    }
    // 1. Pure opponent combinations
    if (opp_idx.size() >= pick && chosen.size() < max_combos) {
        emit_lex(opp_idx, pick, max_combos, chosen);
    }
    // 2. Mixed faction combinations (higher opponent count first)
    if (chosen.size() < max_combos && !opp_idx.empty() && !self_idx.empty()) {
        const size_t max_k_opp = std::min<size_t>(pick - 1, opp_idx.size());
        for (size_t k_opp = max_k_opp; k_opp >= 1 && chosen.size() < max_combos; --k_opp) {
            const size_t k_self = pick - k_opp;
            if (k_self > self_idx.size()) {
                continue;
            }
            const size_t need = max_combos - chosen.size();
            std::vector<std::vector<uint8_t>> o_combos;
            std::vector<std::vector<uint8_t>> s_combos;
            emit_lex(opp_idx, k_opp, need, o_combos);
            emit_lex(self_idx, k_self, need, s_combos);
            for (const auto& oc : o_combos) {
                for (const auto& sc : s_combos) {
                    if (chosen.size() >= max_combos) break;
                    std::vector<uint8_t> merged;
                    merged.reserve(pick);
                    merged.insert(merged.end(), oc.begin(), oc.end());
                    merged.insert(merged.end(), sc.begin(), sc.end());
                    std::sort(merged.begin(), merged.end());
                    if (std::find(chosen.begin(), chosen.end(), merged) == chosen.end()) {
                        chosen.push_back(std::move(merged));
                    }
                }
                if (chosen.size() >= max_combos) break;
            }
        }
    }
    // 3. Pure self combinations
    if (self_idx.size() >= pick && chosen.size() < max_combos) {
        emit_lex(self_idx, pick, max_combos, chosen);
    }
    if (chosen.empty()) {
        std::vector<uint8_t> fallback;
        fallback.reserve(pick);
        for (uint8_t i = 0; i < pick; ++i) fallback.push_back(i);
        chosen.push_back(std::move(fallback));
    }
    return chosen;
}

bool SelectSumDFS(const std::vector<std::pair<int32_t, int32_t>>& params,
                  size_t idx,
                  int32_t acc,
                  int32_t min_cnt,
                  int32_t max_cnt,
                  std::vector<uint8_t>& chosen) {
    if (acc == 0 && static_cast<int32_t>(chosen.size()) >= min_cnt) {
        return true;
    }
    if (idx >= params.size() || acc < 0 || static_cast<int32_t>(chosen.size()) >= max_cnt) {
        return false;
    }
    if (SelectSumDFS(params, idx + 1, acc, min_cnt, max_cnt, chosen)) {
        return true;
    }
    const int32_t o1 = params[idx].first;
    const int32_t o2 = params[idx].second;
    if (o1 > 0 && o1 <= acc) {
        chosen.push_back(static_cast<uint8_t>(idx));
        if (SelectSumDFS(params, idx + 1, acc - o1, min_cnt, max_cnt, chosen)) {
            return true;
        }
        chosen.pop_back();
    }
    if (o2 > 0 && o2 != o1 && o2 <= acc) {
        chosen.push_back(static_cast<uint8_t>(idx));
        if (SelectSumDFS(params, idx + 1, acc - o2, min_cnt, max_cnt, chosen)) {
            return true;
        }
        chosen.pop_back();
    }
    return false;
}

void DeterminizeHiddenState(
    intptr_t pduel,
    uint8_t perspective_player,
    uint32_t det_seed,
    uint32_t forced_opp_handtrap_code = 0) {
    if (pduel == 0 || perspective_player > 1) {
        return;
    }
    auto* pd = reinterpret_cast<duel*>(pduel);
    field* gf = pd->game_field;
    if (!gf) {
        return;
    }
    std::mt19937 rng(det_seed);

    // 1. Fair-view iron rule: ALWAYS shuffle self main deck so search never peeks own top deck
    auto& my_main = gf->player[perspective_player].list_main;
    std::shuffle(my_main.begin(), my_main.end(), rng);
    for (size_t i = 0; i < my_main.size(); ++i) {
        if (my_main[i]) {
            my_main[i]->current.sequence = static_cast<uint8_t>(i);
        }
    }

    // 2. Shuffle opponent's hidden hand cards + opponent's main deck together
    const uint8_t opp = static_cast<uint8_t>(1 - perspective_player);
    auto& opp_hand = gf->player[opp].list_hand;
    auto& opp_main = gf->player[opp].list_main;

    std::vector<size_t> hidden_hand_slots;
    std::vector<card*> pool;
    for (size_t i = 0; i < opp_hand.size(); ++i) {
        card* c = opp_hand[i];
        if (c && !c->is_position(POS_FACEUP)) {
            hidden_hand_slots.push_back(i);
            pool.push_back(c);
        }
    }
    const size_t hidden_hand_cnt = hidden_hand_slots.size();
    for (card* c : opp_main) {
        pool.push_back(c);
    }
    if (pool.size() > 1) {
        std::shuffle(pool.begin(), pool.end(), rng);
        // Fair counterfactual handtrap injection: search the ENTIRE shuffled pool (hidden hand + deck)
        // so it behaves purely as conditional posterior sampling and NEVER peeks opponent's true hand.
        if (forced_opp_handtrap_code != 0 && hidden_hand_cnt > 0) {
            for (size_t i = 0; i < pool.size(); ++i) {
                if (pool[i] && pool[i]->data.code == forced_opp_handtrap_code) {
                    if (i != 0) {
                        std::swap(pool[0], pool[i]);
                    }
                    break;
                }
            }
        }
        for (size_t k = 0; k < hidden_hand_cnt; ++k) {
            card* c = pool[k];
            const size_t slot = hidden_hand_slots[k];
            opp_hand[slot] = c;
            if (c) {
                c->current.location = LOCATION_HAND;
                c->current.sequence = static_cast<uint8_t>(slot);
            }
        }
        for (size_t k = 0; k < opp_main.size(); ++k) {
            card* c = pool[hidden_hand_cnt + k];
            opp_main[k] = c;
            if (c) {
                c->current.location = LOCATION_DECK;
                c->current.sequence = static_cast<uint8_t>(k);
            }
        }
    }
}

// Side-channel evaluator ONLY (never fed back into BeliefEngine or agents)
void EvaluateBeliefSideChannel(intptr_t pduel,
                               const BeliefSnapshot& snap,
                               const CardIRDatabase* ir_db,
                               BeliefEvalStats& stats) {
    if (pduel == 0 || snap.perspective_player > 1) {
        return;
    }
    auto* pd = reinterpret_cast<duel*>(pduel);
    field* gf = pd->game_field;
    if (!gf) {
        return;
    }
    const uint8_t opp = static_cast<uint8_t>(1 - snap.perspective_player);
    std::unordered_set<std::string> true_tags;
    for (card* c : gf->player[opp].list_hand) {
        if (!c) continue;
        const std::string tag = BeliefEngine::ClassifyHandtrapTag(c->data.code, ir_db);
        if (!tag.empty()) {
            true_tags.insert(tag);
        }
    }
    for (const auto& hb : snap.handtrap_beliefs) {
        const double y = true_tags.count(hb.archetype_tag) ? 1.0 : 0.0;
        const double diff = hb.probability - y;
        const double b = diff * diff;
        stats.brier_sum += b;
        stats.samples += 1;
        stats.tag_brier_sum[hb.archetype_tag] += b;
        stats.tag_samples[hb.archetype_tag] += 1;
    }
}

inline uint64_t SplitMix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

intptr_t CreateAndStartDuel(
    const DuelConfig& cfg,
    std::vector<uint32_t>* out_main0 = nullptr,
    std::vector<uint32_t>* out_main1 = nullptr,
    std::vector<uint32_t>* out_extra0 = nullptr,
    std::vector<uint32_t>* out_extra1 = nullptr) {
    bool env_ok = false;
    for (int attempt = 0; attempt < 3; ++attempt) {
        if (EnsureEnvLoaded(cfg.cdb_path, cfg.script_dir, cfg.extra_script_dir, cfg.overlay_cdbs, cfg.extra_script_dirs)) {
            env_ok = true;
            break;
        }
        if (attempt + 1 < 3) {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
    }
    if (!env_ok) {
        std::cerr << "[CreateAndStartDuel error] EnsureEnvLoaded failed for cdb='" << cfg.cdb_path << "'\n";
        return 0;
    }
    set_card_reader(CardReaderCallback);
    set_script_reader(ScriptReaderCallback);
    set_message_handler(MessageHandlerCallback);

    const DeckData& d0 = cfg.use_deck0_override ? cfg.deck0_override : LoadYdkCached(cfg.deck0_path);
    const DeckData& d1 = cfg.use_deck1_override ? cfg.deck1_override : LoadYdkCached(cfg.deck1_path);
    if (d0.main.empty() || d1.main.empty()) {
        std::cerr << "[CreateAndStartDuel error] empty main deck: deck0='" << cfg.deck0_path
                  << "'(" << d0.main.size() << ") deck1='" << cfg.deck1_path
                  << "'(" << d1.main.size() << ")\n";
        return 0;
    }

    // Expand 64-bit seed into full SEED_COUNT (8 x 32-bit = 256-bit) sequence for create_duel_v2.
    uint64_t sm_state = cfg.seed;
    uint32_t seed_seq[SEED_COUNT]{};
    for (int i = 0; i < SEED_COUNT; i += 2) {
        const uint64_t w = SplitMix64(sm_state);
        seed_seq[i] = static_cast<uint32_t>(w & 0xFFFFFFFFULL);
        if (i + 1 < SEED_COUNT) {
            seed_seq[i + 1] = static_cast<uint32_t>((w >> 32) & 0xFFFFFFFFULL);
        }
    }
    intptr_t pd = create_duel_v2(seed_seq);
    if (pd == 0) {
        std::cerr << "[CreateAndStartDuel error] create_duel_v2 returned 0 for seed=" << cfg.seed << "\n";
        return 0;
    }
    set_player_info(pd, 0, cfg.start_lp, cfg.start_hand, cfg.draw_count);
    set_player_info(pd, 1, cfg.start_lp, cfg.start_hand, cfg.draw_count);

    std::vector<uint32_t> main0 = d0.main;
    std::vector<uint32_t> main1 = d1.main;
    if (cfg.shuffle_decks_on_start) {
        // ygopro-core start_duel() draws immediately without shuffling; shuffle copies deterministically here.
        std::mt19937_64 deck_rng(SplitMix64(sm_state));
        std::shuffle(main0.begin(), main0.end(), deck_rng);
        std::shuffle(main1.begin(), main1.end(), deck_rng);
    }
    if (out_main0) *out_main0 = main0;
    if (out_main1) *out_main1 = main1;
    if (out_extra0) *out_extra0 = d0.extra;
    if (out_extra1) *out_extra1 = d1.extra;

    for (auto it = main0.rbegin(); it != main0.rend(); ++it) {
        new_card(pd, *it, 0, 0, LOCATION_DECK, 0, POS_FACEDOWN_DEFENSE);
    }
    for (auto it = d0.extra.rbegin(); it != d0.extra.rend(); ++it) {
        new_card(pd, *it, 0, 0, LOCATION_EXTRA, 0, POS_FACEDOWN_DEFENSE);
    }
    for (auto it = main1.rbegin(); it != main1.rend(); ++it) {
        new_card(pd, *it, 1, 1, LOCATION_DECK, 0, POS_FACEDOWN_DEFENSE);
    }
    for (auto it = d1.extra.rbegin(); it != d1.extra.rend(); ++it) {
        new_card(pd, *it, 1, 1, LOCATION_EXTRA, 0, POS_FACEDOWN_DEFENSE);
    }
    // Strictly forbid DUEL_PSEUDO_SHUFFLE (0x10) on start_duel so all duels use true RNG shuffling.
    const uint32_t safe_duel_opt = cfg.duel_opt & ~static_cast<uint32_t>(DUEL_PSEUDO_SHUFFLE);
    start_duel(pd, safe_duel_opt);
    return pd;
}

struct ComboRolloutController {
    uint8_t me = 0;
    int max_steps = 20;
    double branch_max_ms = 180.0;
    std::chrono::steady_clock::time_point start_time{};
    int steps_taken = 0;
    bool stopped = false;
    std::string stop_reason;
    std::vector<std::string> step_trace;
    DecisionContext final_ctx;
    bool has_final_ctx = false;
    std::vector<PublicHistoryEvent> final_history;
};

class ComboNoopOppAgent final : public IDecisionAgent {
public:
    uint32_t ChooseActionIndex(const DecisionContext&) override { return 0; }
};

DuelResult DriveDuelLoop(
    intptr_t pduel,
    const DuelConfig& cfg,
    IDecisionAgent& p0,
    IDecisionAgent& p1,
    const CardIRDatabase* ir_db,
    const std::vector<RecordedAction>* replay_prefix,
    bool do_determinize,
    uint8_t det_perspective,
    uint32_t det_seed,
    uint32_t forced_first_action_index,
    bool has_forced_action,
    bool stop_after_prefix,
    uint32_t stop_after_post_prefix_steps = 0,
    uint32_t quiescent_extra_steps = 0,
    uint32_t forced_opp_handtrap_code = 0,
    const ReplayDecisionCallback* replay_cb = nullptr,
    ComboRolloutController* combo_ctrl = nullptr) {
    DuelResult result;
    const uint32_t err_before = g_env.script_errors;

    BeliefEngine belief_p0(0, ir_db);
    BeliefEngine belief_p1(1, ir_db);
    if (!cfg.fast_rollout_mode) {
        const DeckData& d0 = cfg.use_deck0_override ? cfg.deck0_override : LoadYdkCached(cfg.deck0_path);
        const DeckData& d1 = cfg.use_deck1_override ? cfg.deck1_override : LoadYdkCached(cfg.deck1_path);
        belief_p0.LoadOpponentPriorDeck(d1.main);
        belief_p1.LoadOpponentPriorDeck(d0.main);
    }

    std::vector<uint8_t> msg_buf(0x20000);
    bool ended = false;
    std::string last_msg_name;
    std::string last_diag;
    uint32_t turn_summon_count = 0;
    uint16_t cur_phase = 0;
    uint8_t cur_chain_depth = 0;
    uint32_t pending_select_hint[2] = {0, 0};
    std::vector<uint32_t> used_hopt_codes[2];
    auto record_used_hopt = [&](uint8_t ctrl, uint32_t code) {
        const uint8_t p = static_cast<uint8_t>(ctrl & 1U);
        const uint32_t clean = code & 0x7FFFFFFFU;
        if (clean == 0) {
            return;
        }
        auto& vec = used_hopt_codes[p];
        if (std::find(vec.begin(), vec.end(), clean) == vec.end()) {
            vec.push_back(clean);
        }
    };
    auto is_select_intent_type = [](DecisionType t) -> bool {
        return t == DecisionType::SelectCard ||
               t == DecisionType::SelectUnselectCard ||
               t == DecisionType::SelectTribute ||
               t == DecisionType::SelectSum ||
               t == DecisionType::SelectEffectYN ||
               t == DecisionType::SelectOption ||
               t == DecisionType::SelectYesNo ||
               t == DecisionType::SortCard ||
               t == DecisionType::SelectCounter;
    };
    std::vector<uint8_t> chain_actors;
    std::vector<PublicHistoryEvent> public_history;
    public_history.reserve(64);
    auto push_history = [&](uint8_t actor, uint8_t event_kind, uint32_t card_code, uint8_t chain_depth) {
        PublicHistoryEvent ev;
        ev.actor = actor;
        ev.turn = result.turns;
        ev.phase = cur_phase;
        ev.event_kind = event_kind;
        // Strict FoW guard: set/facedown events MUST NEVER carry card_code
        ev.card_code = (event_kind == 4) ? 0U : card_code;
        ev.chain_depth = chain_depth;
        if (public_history.size() >= 64) {
            public_history.erase(public_history.begin());
        }
        public_history.push_back(ev);
    };
    bool last_was_summon = false;
    bool pending_opp_check = false;
    uint8_t pending_actor = 0;
    uint32_t pending_action_code = 0;
    size_t replay_idx = 0;
    uint32_t post_prefix_steps = 0;
    bool forced_pending = has_forced_action;
    bool determinized_done = false;
    const size_t prefix_len = replay_prefix ? replay_prefix->size() : 0;

    while (!ended && result.turns <= cfg.max_turns && result.decisions <= cfg.max_decisions) {
        const uint32_t res = process(pduel);
        const int32_t len = static_cast<int32_t>(res & PROCESSOR_BUFFER_LEN);
        if (len <= 0) {
            if (res & PROCESSOR_END) {
                break;
            }
            continue;
        }
        const int32_t got = get_message(pduel, msg_buf.data());
        BufReader r(msg_buf.data(), got);

        while (r.Remaining() > 0 && !ended) {
            const uint8_t msg = r.ReadU8();
            auto submit_decision = [&](DecisionContext& ctx, const std::string& diag) {
                const bool in_replay = (replay_prefix != nullptr && replay_idx < prefix_len);
                if (in_replay) {
                    const size_t cur_step = replay_idx;
                    const RecordedAction& rec = (*replay_prefix)[replay_idx++];
                    if (replay_cb && *replay_cb) {
                        ctx.state = ExportFullState(pduel, ctx.player);
                        ctx.state.used_hopt_codes[0] = used_hopt_codes[0];
                        ctx.state.used_hopt_codes[1] = used_hopt_codes[1];
                        if (is_select_intent_type(ctx.type)) {
                            const uint8_t sp = static_cast<uint8_t>(ctx.player & 1U);
                            if (ctx.hint_msg == 0 && pending_select_hint[sp] != 0) {
                                ctx.hint_msg = pending_select_hint[sp];
                            }
                            pending_select_hint[sp] = 0;
                        }
                        ctx.turn_summon_count = turn_summon_count;
                        ctx.public_history = &public_history;
                        if (!cfg.fast_rollout_mode) {
                            result.fog_of_war_violations += CheckFogOfWar(ctx.state);
                            BeliefEngine& my_belief = (ctx.player == 0) ? belief_p0 : belief_p1;
                            my_belief.ObserveState(ctx.state);
                            BeliefSnapshot snap = my_belief.GetSnapshot();
                            ctx.belief = &snap;
                            (*replay_cb)(cur_step, ctx, rec);
                            ctx.belief = nullptr;
                        } else {
                            (*replay_cb)(cur_step, ctx, rec);
                        }
                    }
                    if (rec.is_bytes) {
                        uint8_t resp_buf[512]{};
                        const size_t n = std::min(rec.responseb.size(), sizeof(resp_buf));
                        if (n > 0) std::memcpy(resp_buf, rec.responseb.data(), n);
                        set_responseb(pduel, resp_buf);
                    } else {
                        set_responsei(pduel, rec.responsei);
                    }
                    ++result.decisions;
                    if (stop_after_prefix && replay_idx >= prefix_len) {
                        result.sample_state = ExportFullState(pduel, det_perspective);
                        result.has_sample_state = true;
                        ended = true;
                    }
                    return;
                }
                if (replay_cb && *replay_cb) {
                    // Raw replay exhausted without MSG_WIN: stop cleanly instead of inventing moves.
                    result.replay_stopped_step = static_cast<int32_t>(replay_idx);
                    ended = true;
                    return;
                }

                if (do_determinize && !determinized_done) {
                    DeterminizeHiddenState(pduel, det_perspective, det_seed, forced_opp_handtrap_code);
                    determinized_done = true;
                }

                ctx.state = ExportFullState(pduel, ctx.player);
                ctx.state.used_hopt_codes[0] = used_hopt_codes[0];
                ctx.state.used_hopt_codes[1] = used_hopt_codes[1];
                if (is_select_intent_type(ctx.type)) {
                    const uint8_t sp = static_cast<uint8_t>(ctx.player & 1U);
                    if (ctx.hint_msg == 0 && pending_select_hint[sp] != 0) {
                        ctx.hint_msg = pending_select_hint[sp];
                    }
                    pending_select_hint[sp] = 0;
                }
                ctx.turn_summon_count = turn_summon_count;
                ctx.public_history = &public_history;
                if (!cfg.fast_rollout_mode) {
                    result.fog_of_war_violations += CheckFogOfWar(ctx.state);
                }

                BeliefSnapshot snap;
                if (!cfg.fast_rollout_mode) {
                    BeliefEngine& my_belief = (ctx.player == 0) ? belief_p0 : belief_p1;
                    my_belief.ObserveState(ctx.state);
                    snap = my_belief.GetSnapshot();
                    ctx.belief = &snap;

                    if (cfg.eval_belief) {
                        EvaluateBeliefSideChannel(pduel, snap, ir_db, result.belief_eval);
                    }

                    if (pending_opp_check && ctx.type != DecisionType::SelectChain) {
                        BeliefEngine& actor_belief = (pending_actor == 0) ? belief_p0 : belief_p1;
                        actor_belief.ObserveNoResponseOpportunity(pending_action_code);
                        pending_opp_check = false;
                    }

                    if (!result.has_sample_state && result.decisions == 2) {
                        result.sample_state = ctx.state;
                        result.has_sample_state = true;
                        result.sample_history = public_history;
                        result.sample_context = ctx;
                        result.sample_context.belief = nullptr;
                        result.sample_context.public_history = nullptr; // avoid dangling self-pointer on move/return
                        result.has_sample_context = true;
                    }
                }

                auto snapshot_combo_stop = [&](const char* reason) {
                    combo_ctrl->stopped = true;
                    combo_ctrl->stop_reason = reason;
                    DecisionContext snap_ctx = ctx;
                    snap_ctx.player = combo_ctrl->me;
                    snap_ctx.state = ExportFullState(pduel, combo_ctrl->me);
                    snap_ctx.belief = nullptr;
                    snap_ctx.public_history = nullptr;
                    combo_ctrl->final_history = public_history;
                    combo_ctrl->final_ctx = std::move(snap_ctx);
                    combo_ctrl->has_final_ctx = true;
                    ended = true;
                };

                uint32_t idx = 0;
                if (!ctx.legal_actions.empty()) {
                    if (forced_pending) {
                        idx = std::min<uint32_t>(
                            forced_first_action_index,
                            static_cast<uint32_t>(ctx.legal_actions.size() - 1));
                        forced_pending = false;
                    } else if (combo_ctrl && !combo_ctrl->stopped) {
                        const double dt_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - combo_ctrl->start_time).count();
                        if (dt_ms >= combo_ctrl->branch_max_ms) {
                            snapshot_combo_stop("time_budget");
                            return;
                        }
                        if ((ctx.player & 1U) != (combo_ctrl->me & 1U)) {
                            bool auto_passed = false;
                            if (ctx.type == DecisionType::SelectChain && ctx.cancelable) {
                                for (uint32_t oi = 0; oi < static_cast<uint32_t>(ctx.legal_actions.size()); ++oi) {
                                    const auto& oa = ctx.legal_actions[oi];
                                    if (oa.category == "cancel" || (!oa.is_bytes_response && oa.raw_responsei == -1)) {
                                        idx = oi;
                                        auto_passed = true;
                                        break;
                                    }
                                }
                            } else if (ctx.type == DecisionType::SelectEffectYN || ctx.type == DecisionType::SelectYesNo) {
                                for (uint32_t oi = 0; oi < static_cast<uint32_t>(ctx.legal_actions.size()); ++oi) {
                                    const auto& oa = ctx.legal_actions[oi];
                                    if (!oa.is_bytes_response && oa.raw_responsei == 0) {
                                        idx = oi;
                                        auto_passed = true;
                                        break;
                                    }
                                }
                            }
                            if (!auto_passed) {
                                snapshot_combo_stop("opp_forced_choice");
                                return;
                            }
                        } else {
                            if (ctx.type == DecisionType::IdleCmd) {
                                bool has_proactive = false;
                                for (const auto& ma : ctx.legal_actions) {
                                    if (ma.category != "to_bp" && ma.category != "to_ep") {
                                        has_proactive = true;
                                        break;
                                    }
                                }
                                if (!has_proactive) {
                                    snapshot_combo_stop("no_proactive_action");
                                    return;
                                }
                            }
                            if (combo_ctrl->steps_taken >= combo_ctrl->max_steps) {
                                snapshot_combo_stop("max_steps");
                                return;
                            }
                            IDecisionAgent& agent = (ctx.player == 0) ? p0 : p1;
                            idx = agent.ChooseActionIndex(ctx);
                            if (idx >= ctx.legal_actions.size()) {
                                idx = 0;
                            }
                            const auto& chosen_act = ctx.legal_actions[idx];
                            if (chosen_act.category == "to_bp") {
                                snapshot_combo_stop("to_bp");
                                return;
                            }
                            if (chosen_act.category == "to_ep") {
                                snapshot_combo_stop("to_ep");
                                return;
                            }
                            ++combo_ctrl->steps_taken;
                            if (combo_ctrl->step_trace.size() < 8U &&
                                chosen_act.category != "place" &&
                                chosen_act.category != "position" &&
                                chosen_act.category != "cancel" &&
                                chosen_act.category != "no") {
                                const uint32_t clean_code = chosen_act.card_code & 0x7FFFFFFFU;
                                if (clean_code > 0) {
                                    combo_ctrl->step_trace.push_back(
                                        chosen_act.category + ":" + std::to_string(clean_code));
                                } else {
                                    combo_ctrl->step_trace.push_back(chosen_act.category);
                                }
                            }
                        }
                    } else {
                        IDecisionAgent& agent = (ctx.player == 0) ? p0 : p1;
                        if (cfg.record_actions) {
                            agent.BindReplayContext(&cfg, &result.recorded_actions);
                        }
                        idx = agent.ChooseActionIndex(ctx);
                        if (idx >= ctx.legal_actions.size()) {
                            idx = 0;
                        }
                        if (!cfg.fast_rollout_mode) {
                            if (cfg.on_decision_priv) {
                                cfg.on_decision_priv(ctx, idx, pduel);
                            } else if (cfg.on_decision) {
                                cfg.on_decision(ctx, idx);
                            }
                        }
                    }

                    const LegalAction& act = ctx.legal_actions[idx];
                    if (ctx.type == DecisionType::SelectChain && !cfg.fast_rollout_mode) {
                        TimingWindowEvent evt;
                        evt.turn_count = ctx.state.turn_count;
                        evt.phase = ctx.state.phase;
                        evt.window_player = ctx.player;
                        evt.had_optional_chain = ctx.cancelable;
                        evt.player_activated = (act.category != "cancel");
                        evt.last_chain_code = ctx.state.current_chain.empty()
                                                  ? 0
                                                  : ctx.state.current_chain.back().code;
                        evt.turn_summon_count = turn_summon_count;
                        evt.is_summon_window = last_was_summon;
                        last_was_summon = false;
                        result.timing_events.push_back(evt);
                        belief_p0.ObserveTimingWindow(evt);
                        belief_p1.ObserveTimingWindow(evt);
                        if (pending_opp_check && ctx.player != pending_actor) {
                            pending_opp_check = false;
                        }
                    } else if (!cfg.fast_rollout_mode &&
                               (ctx.type == DecisionType::IdleCmd || ctx.type == DecisionType::BattleCmd) &&
                               (act.category == "activate" || act.category == "spsummon") &&
                               act.card_code != 0) {
                        pending_opp_check = true;
                        pending_actor = ctx.player;
                        pending_action_code = act.card_code;
                    }

                    if (cfg.record_actions) {
                        RecordedAction rec;
                        rec.player = ctx.player;
                        rec.is_bytes = act.is_bytes_response;
                        rec.responsei = act.raw_responsei;
                        rec.responseb = act.raw_responseb;
                        result.recorded_actions.push_back(std::move(rec));
                    }

                    if (act.is_bytes_response) {
                        uint8_t resp_buf[512]{};
                        const size_t n = std::min(act.raw_responseb.size(), sizeof(resp_buf));
                        if (n > 0) std::memcpy(resp_buf, act.raw_responseb.data(), n);
                        last_diag = diag + " resp=bytes[" + std::to_string(n) + "]={" +
                                    std::to_string(resp_buf[0]) + "," +
                                    std::to_string(resp_buf[1]) + "}";
                        set_responseb(pduel, resp_buf);
                    } else {
                        last_diag = diag + " resp=i(" + std::to_string(act.raw_responsei) + ")";
                        set_responsei(pduel, act.raw_responsei);
                    }
                }
                ++result.decisions;
                if (!in_replay && stop_after_post_prefix_steps > 0) {
                    ++post_prefix_steps;
                    const bool in_chain = (cur_chain_depth > 0);
                    const bool in_damage_window =
                        (cur_phase == PHASE_BATTLE_STEP ||
                         cur_phase == PHASE_DAMAGE ||
                         cur_phase == PHASE_DAMAGE_CAL);
                    const uint32_t hard_cap = stop_after_post_prefix_steps + quiescent_extra_steps;
                    const bool should_stop =
                        (post_prefix_steps >= hard_cap) ||
                        (post_prefix_steps >= stop_after_post_prefix_steps && !in_chain && !in_damage_window);
                    if (should_stop) {
                        DecisionContext leaf_ctx;
                        leaf_ctx.type = DecisionType::IdleCmd;
                        leaf_ctx.player = det_perspective;
                        leaf_ctx.turn_summon_count = turn_summon_count;
                        leaf_ctx.state = ExportFullState(pduel, det_perspective);
                        result.fog_of_war_violations += CheckFogOfWar(leaf_ctx.state);
                        result.sample_state = leaf_ctx.state;
                        result.has_sample_state = true;
                        result.sample_history = public_history;
                        result.sample_context = std::move(leaf_ctx);
                        result.sample_context.belief = nullptr;
                        result.sample_context.public_history = nullptr; // caller binds &r.sample_history
                        result.has_sample_context = true;
                        ended = true;
                    }
                }
            };

            switch (msg) {
            case MSG_RETRY:
                ++result.retry_count;
                result.last_retry_msg = last_msg_name;
                if (replay_cb && *replay_cb) {
                    result.replay_stopped_step = static_cast<int32_t>(replay_idx > 0 ? replay_idx - 1 : 0);
                } else {
                    std::cerr << "[retry] turn=" << result.turns << " dec=" << result.decisions
                              << " last_msg=" << last_msg_name << " " << last_diag
                              << " pkt_len=" << got << " rem=" << r.Remaining() << "\n";
                }
                ended = true;
                break;
            case MSG_WIN: {
                const uint8_t winner = r.ReadU8();
                r.ReadU8();
                result.winner = (winner == 0 || winner == 1) ? static_cast<int>(winner) : -1;
                ended = true;
                break;
            }
            case MSG_HINT: {
                const uint8_t htype = r.ReadU8();
                const uint8_t hp = static_cast<uint8_t>(r.ReadU8() & 1U);
                const uint32_t hdata = r.ReadU32();
                if (htype == HINT_SELECTMSG) {
                    pending_select_hint[hp] = hdata;
                }
                break;
            }
            case MSG_CARD_HINT:
                r.Skip(9);
                break;
            case MSG_PLAYER_HINT:
                r.Skip(6);
                break;
            case MSG_NEW_TURN:
                r.ReadU8();
                ++result.turns;
                turn_summon_count = 0;
                last_was_summon = false;
                used_hopt_codes[0].clear();
                used_hopt_codes[1].clear();
                pending_select_hint[0] = 0;
                pending_select_hint[1] = 0;
                break;
            case MSG_NEW_PHASE:
                cur_phase = r.ReadU16();
                break;
            case MSG_DRAW: {
                const uint8_t p = r.ReadU8();
                const uint8_t count = r.ReadU8();
                if (p == 0 && result.opening_hand_p0.empty() && count > 0 && r.Remaining() >= static_cast<size_t>(4 * count)) {
                    result.opening_hand_p0.reserve(count);
                    for (uint8_t di = 0; di < count; ++di) {
                        result.opening_hand_p0.push_back(r.ReadU32() & 0x7FFFFFFFU);
                    }
                } else {
                    r.Skip(4 * count);
                }
                if (!cfg.fast_rollout_mode) {
                    belief_p0.ObserveDraw(p, count);
                    belief_p1.ObserveDraw(p, count);
                }
                break;
            }
            case MSG_SHUFFLE_DECK:
            case MSG_SWAP_GRAVE_DECK:
                r.ReadU8();
                break;
            case MSG_REVERSE_DECK:
                break;
            case MSG_DECK_TOP:
                r.Skip(6);
                break;
            case MSG_SHUFFLE_HAND:
            case MSG_SHUFFLE_EXTRA: {
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(4 * count);
                break;
            }
            case MSG_SHUFFLE_SET_CARD: {
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(8 * count);
                break;
            }
            case MSG_RANDOM_SELECTED: {
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(4 * count);
                break;
            }
            case MSG_MISSED_EFFECT:
                r.Skip(8);
                break;
            case MSG_MATCH_KILL:
                r.Skip(4);
                break;
            case MSG_MOVE:
                r.Skip(16);
                break;
            case MSG_POS_CHANGE:
                r.Skip(9);
                break;
            case MSG_SET: {
                r.ReadU32(); // code intentionally discarded for strict FoW
                const uint32_t info_loc = r.ReadU32();
                const uint8_t actor = static_cast<uint8_t>(info_loc & 0xffU);
                push_history(actor, 4, 0U, cur_chain_depth);
                break;
            }
            case MSG_SWAP:
                r.Skip(16);
                break;
            case MSG_FIELD_DISABLED:
                r.Skip(4);
                break;
            case MSG_SUMMONING:
            case MSG_SPSUMMONING:
            case MSG_FLIPSUMMONING: {
                const uint32_t code = r.ReadU32();
                const uint32_t info_loc = r.ReadU32();
                const uint8_t actor = static_cast<uint8_t>(info_loc & 0xffU);
                const uint8_t pos = static_cast<uint8_t>((info_loc >> 24) & 0xffU);
                const bool is_public = (pos & POS_FACEDOWN) == 0;
                const uint8_t kind = (msg == MSG_SPSUMMONING) ? 2 : 1;
                push_history(actor, kind, is_public ? code : 0U, cur_chain_depth);
                break;
            }
            case MSG_SUMMONED:
            case MSG_SPSUMMONED:
            case MSG_FLIPSUMMONED:
                ++turn_summon_count;
                last_was_summon = true;
                break;
            case MSG_CHAINING: {
                const uint32_t code = r.ReadU32();
                r.ReadU32(); // info_loc
                const uint8_t ctrl = r.ReadU8();
                r.Skip(6); // loc(1) + seq(1) + desc(4)
                const uint8_t chain_count = r.ReadU8();
                cur_chain_depth = chain_count;
                chain_actors.push_back(ctrl);
                record_used_hopt(ctrl, code);
                push_history(ctrl, 0, code, chain_count);
                break;
            }
            case MSG_CHAINED:
            case MSG_CHAIN_SOLVING:
            case MSG_CHAIN_SOLVED:
                r.Skip(1);
                break;
            case MSG_CHAIN_NEGATED:
            case MSG_CHAIN_DISABLED: {
                const uint8_t idx = r.ReadU8();
                uint8_t neg_actor = 0;
                if (idx >= 1 && idx <= chain_actors.size()) {
                    // Opponent of the negated chain link acted as the negator
                    neg_actor = static_cast<uint8_t>(1 - (chain_actors[idx - 1] & 1U));
                }
                push_history(neg_actor, 5, 0U, idx);
                break;
            }
            case MSG_CHAIN_END:
                cur_chain_depth = 0;
                chain_actors.clear();
                break;
            case MSG_DAMAGE:
            case MSG_RECOVER:
            case MSG_LPUPDATE:
            case MSG_PAY_LPCOST:
                r.Skip(5);
                break;
            case MSG_ATTACK: {
                const uint32_t atk_loc = r.ReadU32();
                r.ReadU32(); // target_loc
                const uint8_t actor = static_cast<uint8_t>(atk_loc & 0xffU);
                push_history(actor, 3, 0U, cur_chain_depth);
                break;
            }
            case MSG_BATTLE:
                r.Skip(26);
                break;
            case MSG_ATTACK_DISABLED:
            case MSG_DAMAGE_STEP_START:
            case MSG_DAMAGE_STEP_END:
                break;
            case MSG_EQUIP:
            case MSG_CARD_TARGET:
            case MSG_CANCEL_TARGET:
                r.Skip(8);
                break;
            case MSG_CONFIRM_DECKTOP:
            case MSG_CONFIRM_EXTRATOP: {
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(7 * count);
                break;
            }
            case MSG_CONFIRM_CARDS: {
                r.ReadU8();
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(7 * count);
                break;
            }
            case MSG_ADD_COUNTER:
            case MSG_REMOVE_COUNTER:
                r.Skip(7);
                break;
            case MSG_TOSS_COIN:
            case MSG_TOSS_DICE: {
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(count);
                break;
            }
            case MSG_HAND_RES:
                r.Skip(1);
                break;
            case MSG_BECOME_TARGET: {
                const uint8_t count = r.ReadU8();
                r.Skip(4 * count);
                break;
            }
            case MSG_SELECT_IDLECMD: {
                last_msg_name = "MSG_SELECT_IDLECMD";
                DecisionContext ctx;
                ctx.type = DecisionType::IdleCmd;
                ctx.player = r.ReadU8();
                uint32_t id = 0;
                auto read_cmd_list = [&](const char* cat, int32_t cmd_type, bool has_desc) {
                    const uint8_t count = r.ReadU8();
                    for (uint8_t i = 0; i < count; ++i) {
                        const uint32_t code = r.ReadU32();
                        r.ReadU8();
                        const uint8_t loc = r.ReadU8();
                        const uint8_t seq = r.ReadU8();
                        const uint32_t desc = has_desc ? r.ReadU32() : 0;
                        ctx.legal_actions.push_back({id++, cat, code, desc, loc, seq,
                                                     (static_cast<int32_t>(i) << 16) | cmd_type, {}, false});
                    }
                };
                read_cmd_list("summon", 0, false);
                read_cmd_list("spsummon", 1, false);
                read_cmd_list("reposition", 2, false);
                read_cmd_list("mset", 3, false);
                read_cmd_list("sset", 4, false);
                read_cmd_list("activate", 5, true);
                const uint8_t to_bp = r.ReadU8();
                const uint8_t to_ep = r.ReadU8();
                r.ReadU8();
                if (to_bp) ctx.legal_actions.push_back({id++, "to_bp", 0, 0, 0, 0, 6, {}, false});
                if (to_ep) ctx.legal_actions.push_back({id++, "to_ep", 0, 0, 0, 0, 7, {}, false});
                submit_decision(ctx, "actions=" + std::to_string(ctx.legal_actions.size()));
                break;
            }
            case MSG_SELECT_BATTLECMD: {
                last_msg_name = "MSG_SELECT_BATTLECMD";
                DecisionContext ctx;
                ctx.type = DecisionType::BattleCmd;
                ctx.player = r.ReadU8();
                uint32_t id = 0;
                const uint8_t act_count = r.ReadU8();
                for (uint8_t i = 0; i < act_count; ++i) {
                    const uint32_t code = r.ReadU32();
                    r.ReadU8();
                    const uint8_t loc = r.ReadU8();
                    const uint8_t seq = r.ReadU8();
                    const uint32_t desc = r.ReadU32();
                    ctx.legal_actions.push_back({id++, "activate", code, desc, loc, seq,
                                                 (static_cast<int32_t>(i) << 16) | 0, {}, false});
                }
                const uint8_t atk_count = r.ReadU8();
                for (uint8_t i = 0; i < atk_count; ++i) {
                    const uint32_t code = r.ReadU32();
                    r.ReadU8();
                    const uint8_t loc = r.ReadU8();
                    const uint8_t seq = r.ReadU8();
                    r.ReadU8();
                    ctx.legal_actions.push_back({id++, "attack", code, 0, loc, seq,
                                                 (static_cast<int32_t>(i) << 16) | 1, {}, false});
                }
                const uint8_t to_m2 = r.ReadU8();
                const uint8_t to_ep = r.ReadU8();
                if (to_m2) ctx.legal_actions.push_back({id++, "to_m2", 0, 0, 0, 0, 2, {}, false});
                if (to_ep) ctx.legal_actions.push_back({id++, "to_ep", 0, 0, 0, 0, 3, {}, false});
                submit_decision(ctx, "actions=" + std::to_string(ctx.legal_actions.size()));
                break;
            }
            case MSG_SELECT_CHAIN: {
                last_msg_name = "MSG_SELECT_CHAIN";
                ++result.chain_windows;
                DecisionContext ctx;
                ctx.type = DecisionType::SelectChain;
                ctx.player = r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.ReadU8();
                r.Skip(8);
                bool any_forced = false;
                uint32_t id = 0;
                for (uint8_t i = 0; i < count; ++i) {
                    r.ReadU8();
                    const uint8_t forced = r.ReadU8();
                    if (forced != 0) any_forced = true;
                    const uint32_t code = r.ReadU32();
                    r.ReadU8();
                    const uint8_t loc = r.ReadU8();
                    const uint8_t seq = r.ReadU8();
                    r.ReadU8();
                    const uint32_t desc = r.ReadU32();
                    ctx.legal_actions.push_back({id++, "chain", code, desc, loc, seq,
                                                 static_cast<int32_t>(i), {}, false});
                }
                ctx.cancelable = !any_forced;
                if (!any_forced) {
                    ctx.legal_actions.push_back({id++, "cancel", 0, 0, 0, 0, -1, {}, false});
                }
                submit_decision(ctx, "count=" + std::to_string(count) + " forced=" + std::to_string(any_forced));
                break;
            }
            case MSG_SELECT_EFFECTYN: {
                last_msg_name = "MSG_SELECT_EFFECTYN";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectEffectYN;
                ctx.player = r.ReadU8();
                const uint32_t code = r.ReadU32() & 0x7FFFFFFFU;
                uint8_t con = 0xFF;
                uint8_t loc = 0;
                uint8_t seq = 0;
                ReadInfoLoc(r, &con, &loc, &seq);
                const uint32_t desc = r.ReadU32();
                ctx.select_desc = desc;
                ctx.cand_self_count = (con == (ctx.player & 1U)) ? 1U : 0U;
                ctx.cand_opp_count = (con != (ctx.player & 1U)) ? 1U : 0U;
                ctx.cand_deck_gy_count = (loc == LOCATION_DECK || loc == LOCATION_GRAVE ||
                                          loc == LOCATION_EXTRA || loc == LOCATION_REMOVED) ? 1U : 0U;
                ctx.legal_actions = {
                    {0, "yes", code, desc, loc, seq, 1, {}, false, con},
                    {1, "no", code, desc, 0, 0, 0, {}, false, 0xFF}
                };
                submit_decision(ctx, "code=" + std::to_string(code));
                break;
            }
            case MSG_SELECT_YESNO: {
                last_msg_name = "MSG_SELECT_YESNO";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectYesNo;
                ctx.player = r.ReadU8();
                const uint32_t desc = r.ReadU32();
                ctx.legal_actions = {
                    {0, "yes", 0, desc, 0, 0, 1, {}, false},
                    {1, "no", 0, desc, 0, 0, 0, {}, false}
                };
                submit_decision(ctx, "desc=" + std::to_string(desc));
                break;
            }
            case MSG_SELECT_OPTION: {
                last_msg_name = "MSG_SELECT_OPTION";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectOption;
                ctx.player = r.ReadU8();
                const uint8_t count = r.ReadU8();
                for (uint8_t i = 0; i < count; ++i) {
                    const uint32_t desc = r.ReadU32();
                    if (i == 0) {
                        ctx.select_desc = desc;
                    }
                    ctx.legal_actions.push_back({i, "option", 0, desc, 0, 0, i, {}, false});
                }
                submit_decision(ctx, "count=" + std::to_string(count));
                break;
            }
            case MSG_SELECT_CARD: {
                last_msg_name = "MSG_SELECT_CARD";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectCard;
                ctx.player = r.ReadU8();
                ctx.cancelable = (r.ReadU8() != 0);
                ctx.min_select = r.ReadU8();
                ctx.max_select = r.ReadU8();
                const uint8_t count = r.ReadU8();
                std::vector<uint32_t> codes;
                std::vector<uint8_t> cons, locs, seqs;
                codes.reserve(count);
                cons.reserve(count);
                locs.reserve(count);
                seqs.reserve(count);
                uint32_t self_c = 0, opp_c = 0, dg_c = 0;
                for (uint8_t i = 0; i < count; ++i) {
                    const uint32_t raw_code = r.ReadU32();
                    const uint8_t con = static_cast<uint8_t>(r.ReadU8() & 1U);
                    const uint8_t loc = r.ReadU8();
                    const uint8_t seq = r.ReadU8();
                    const uint8_t pos = r.ReadU8();
                    const bool hidden = (con != (ctx.player & 1U)) &&
                                        (loc == LOCATION_HAND || loc == LOCATION_DECK ||
                                         loc == LOCATION_EXTRA || (pos & POS_FACEDOWN) != 0);
                    codes.push_back(hidden ? 0U : (raw_code & 0x7FFFFFFFU));
                    cons.push_back(con);
                    locs.push_back(loc);
                    seqs.push_back(seq);
                    if (con == (ctx.player & 1U)) ++self_c; else ++opp_c;
                    if (loc == LOCATION_DECK || loc == LOCATION_GRAVE ||
                        loc == LOCATION_EXTRA || loc == LOCATION_REMOVED) ++dg_c;
                }
                ctx.cand_self_count = static_cast<uint8_t>(std::min<uint32_t>(255U, self_c));
                ctx.cand_opp_count = static_cast<uint8_t>(std::min<uint32_t>(255U, opp_c));
                ctx.cand_deck_gy_count = static_cast<uint8_t>(std::min<uint32_t>(255U, dg_c));
                const uint32_t effective_min = std::min<uint32_t>(std::max<uint32_t>(1, ctx.min_select), count);
                if (count == 0) {
                    ctx.legal_actions.push_back({0, "cancel", 0, 0, 0, 0, -1, {}, false, 0xFF});
                } else if (effective_min == 1) {
                    for (uint8_t i = 0; i < count; ++i) {
                        std::vector<uint8_t> resp = {1, i};
                        ctx.legal_actions.push_back({i, "select_card", codes[i], 0, locs[i], seqs[i], 0, std::move(resp), true, cons[i]});
                    }
                } else {
                    const uint8_t pick = static_cast<uint8_t>(effective_min);
                    const auto combos = GenerateSelectCardCombos(
                        count, pick, static_cast<uint8_t>(ctx.player & 1U), cons, 8);
                    for (const auto& combo : combos) {
                        std::vector<uint8_t> resp;
                        resp.reserve(1 + combo.size());
                        resp.push_back(pick);
                        for (uint8_t idx : combo) resp.push_back(idx);
                        const uint8_t rep = combo[0];
                        ctx.legal_actions.push_back({
                            static_cast<uint32_t>(ctx.legal_actions.size()),
                            "select_cards",
                            codes[rep],
                            0,
                            locs[rep],
                            seqs[rep],
                            0,
                            std::move(resp),
                            true,
                            cons[rep]
                        });
                    }
                }
                if (ctx.cancelable && count > 0) {
                    ctx.legal_actions.push_back({static_cast<uint32_t>(ctx.legal_actions.size()),
                                                 "cancel", 0, 0, 0, 0, -1, {}, false, 0xFF});
                }
                submit_decision(ctx, "min=" + std::to_string(ctx.min_select) +
                                         " max=" + std::to_string(ctx.max_select) +
                                         " count=" + std::to_string(count));
                break;
            }
            case MSG_SELECT_TRIBUTE: {
                last_msg_name = "MSG_SELECT_TRIBUTE";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectTribute;
                ctx.player = r.ReadU8();
                ctx.cancelable = (r.ReadU8() != 0);
                ctx.min_select = r.ReadU8();
                ctx.max_select = r.ReadU8();
                const uint8_t count = r.ReadU8();
                std::vector<uint8_t> weights, cons, locs, seqs;
                std::vector<uint32_t> codes;
                uint32_t self_c = 0, opp_c = 0, dg_c = 0;
                for (uint8_t i = 0; i < count; ++i) {
                    const uint32_t raw_code = r.ReadU32();
                    const uint8_t con = static_cast<uint8_t>(r.ReadU8() & 1U);
                    const uint8_t loc = r.ReadU8();
                    const uint8_t seq = r.ReadU8();
                    const uint8_t rp = r.ReadU8();
                    const bool hidden = (con != (ctx.player & 1U)) && (loc == LOCATION_HAND);
                    codes.push_back(hidden ? 0U : (raw_code & 0x7FFFFFFFU));
                    cons.push_back(con);
                    locs.push_back(loc);
                    seqs.push_back(seq);
                    weights.push_back(static_cast<uint8_t>(std::max<uint8_t>(1, rp & 0xffU)));
                    if (con == (ctx.player & 1U)) ++self_c; else ++opp_c;
                    if (loc == LOCATION_DECK || loc == LOCATION_GRAVE ||
                        loc == LOCATION_EXTRA || loc == LOCATION_REMOVED) ++dg_c;
                }
                ctx.cand_self_count = static_cast<uint8_t>(std::min<uint32_t>(255U, self_c));
                ctx.cand_opp_count = static_cast<uint8_t>(std::min<uint32_t>(255U, opp_c));
                ctx.cand_deck_gy_count = static_cast<uint8_t>(std::min<uint32_t>(255U, dg_c));
                std::vector<uint8_t> picked;
                uint32_t sum = 0;
                for (uint8_t i = 0; i < count && sum < ctx.min_select; ++i) {
                    picked.push_back(i);
                    sum += weights[i];
                }
                if (picked.empty() && count > 0) picked.push_back(0);
                std::vector<uint8_t> resp;
                resp.push_back(static_cast<uint8_t>(picked.size()));
                for (uint8_t idx : picked) resp.push_back(idx);
                ctx.legal_actions.push_back({0, "select_tribute",
                                             codes.empty() ? 0 : codes[picked[0]],
                                             0,
                                             locs.empty() ? uint8_t(0) : locs[picked[0]],
                                             seqs.empty() ? uint8_t(0) : seqs[picked[0]],
                                             0, std::move(resp), true,
                                             cons.empty() ? uint8_t(0xFF) : cons[picked[0]]});
                if (ctx.cancelable) {
                    ctx.legal_actions.push_back({1, "cancel", 0, 0, 0, 0, -1, {}, false, 0xFF});
                }
                submit_decision(ctx, "count=" + std::to_string(count));
                break;
            }
            case MSG_SELECT_POSITION: {
                last_msg_name = "MSG_SELECT_POSITION";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectPosition;
                ctx.player = r.ReadU8();
                const uint32_t code = r.ReadU32();
                const uint8_t positions = r.ReadU8();
                uint32_t id = 0;
                for (uint8_t p : {uint8_t(POS_FACEUP_ATTACK), uint8_t(POS_FACEDOWN_ATTACK),
                                  uint8_t(POS_FACEUP_DEFENSE), uint8_t(POS_FACEDOWN_DEFENSE)}) {
                    if (positions & p) {
                        ctx.legal_actions.push_back({id++, "position", code, 0, 0, 0, p, {}, false});
                    }
                }
                if (ctx.legal_actions.empty()) {
                    ctx.legal_actions.push_back({0, "position", code, 0, 0, 0, POS_FACEUP_ATTACK, {}, false});
                }
                submit_decision(ctx, "pos=" + std::to_string(positions));
                break;
            }
            case MSG_SELECT_PLACE:
            case MSG_SELECT_DISFIELD: {
                last_msg_name = (msg == MSG_SELECT_PLACE) ? "MSG_SELECT_PLACE" : "MSG_SELECT_DISFIELD";
                DecisionContext ctx;
                ctx.type = (msg == MSG_SELECT_PLACE) ? DecisionType::SelectPlace : DecisionType::SelectDisfield;
                ctx.player = r.ReadU8();
                const uint8_t count = r.ReadU8();
                const uint32_t field_mask = r.ReadU32();
                if (msg == MSG_SELECT_PLACE && count == 1) {
                    const FullDuelState snap_state = ExportFullState(pduel, ctx.player);
                    ctx.legal_actions = BuildSelectPlaceActions(ctx.player, field_mask, snap_state, false, ir_db);
                } else {
                    uint32_t selected = 0;
                    std::vector<uint8_t> resp;
                    uint8_t first_loc = LOCATION_MZONE;
                    uint8_t first_seq = 0;
                    if (count == 0) {
                        resp = {0, 0, 0};
                    } else {
                        const uint32_t scan_bits[] = {
                            0, 1, 2, 3, 4, 5, 6,
                            8, 9, 10, 11, 12, 13,
                            16, 17, 18, 19, 20, 21, 22,
                            24, 25, 26, 27, 28, 29
                        };
                        uint8_t picked = 0;
                        for (uint32_t bit : scan_bits) {
                            if (picked >= count) break;
                            const uint32_t mask = (1U << bit);
                            if ((field_mask & mask) || (selected & mask)) continue;
                            const uint8_t p = (bit < 16) ? ctx.player : static_cast<uint8_t>(1 - ctx.player);
                            const uint32_t local = bit % 16;
                            const uint8_t loc = (local < 8) ? LOCATION_MZONE : LOCATION_SZONE;
                            const uint8_t seq = static_cast<uint8_t>(local % 8);
                            resp.push_back(p);
                            resp.push_back(loc);
                            resp.push_back(seq);
                            if (picked == 0) {
                                first_loc = loc;
                                first_seq = seq;
                            }
                            selected |= mask;
                            if (bit == 5) selected |= (1U << (16 + 6));
                            else if (bit == 6) selected |= (1U << (16 + 5));
                            ++picked;
                        }
                        while (picked < count) {
                            resp.push_back(ctx.player);
                            resp.push_back(LOCATION_MZONE);
                            resp.push_back(0);
                            ++picked;
                        }
                    }
                    ctx.legal_actions.push_back({0, "place", 0, 0, first_loc, first_seq, 0, std::move(resp), true});
                }
                submit_decision(ctx, "count=" + std::to_string(count));
                break;
            }
            case MSG_SELECT_UNSELECT_CARD: {
                last_msg_name = "MSG_SELECT_UNSELECT_CARD";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectUnselectCard;
                ctx.player = r.ReadU8();
                const uint8_t finishable = r.ReadU8();
                const uint8_t cancelable = r.ReadU8();
                ctx.min_select = r.ReadU8();
                ctx.max_select = r.ReadU8();
                const uint8_t sel_count = r.ReadU8();
                std::vector<uint32_t> codes;
                std::vector<uint8_t> cons, locs, seqs;
                uint32_t self_c = 0, opp_c = 0, dg_c = 0;
                for (uint8_t i = 0; i < sel_count; ++i) {
                    const uint32_t raw_code = r.ReadU32();
                    const uint8_t con = static_cast<uint8_t>(r.ReadU8() & 1U);
                    const uint8_t loc = r.ReadU8();
                    const uint8_t seq = r.ReadU8();
                    const uint8_t pos = r.ReadU8();
                    const bool hidden = (con != (ctx.player & 1U)) &&
                                        (loc == LOCATION_HAND || loc == LOCATION_DECK ||
                                         loc == LOCATION_EXTRA || (pos & POS_FACEDOWN) != 0);
                    codes.push_back(hidden ? 0U : (raw_code & 0x7FFFFFFFU));
                    cons.push_back(con);
                    locs.push_back(loc);
                    seqs.push_back(seq);
                    if (con == (ctx.player & 1U)) ++self_c; else ++opp_c;
                    if (loc == LOCATION_DECK || loc == LOCATION_GRAVE ||
                        loc == LOCATION_EXTRA || loc == LOCATION_REMOVED) ++dg_c;
                }
                const uint8_t unsel_count = r.ReadU8();
                for (uint8_t i = 0; i < unsel_count; ++i) {
                    r.ReadU32();
                    const uint8_t con = static_cast<uint8_t>(r.ReadU8() & 1U);
                    const uint8_t loc = r.ReadU8();
                    r.Skip(2);
                    if (con == (ctx.player & 1U)) ++self_c; else ++opp_c;
                    if (loc == LOCATION_DECK || loc == LOCATION_GRAVE ||
                        loc == LOCATION_EXTRA || loc == LOCATION_REMOVED) ++dg_c;
                }
                ctx.cand_self_count = static_cast<uint8_t>(std::min<uint32_t>(255U, self_c));
                ctx.cand_opp_count = static_cast<uint8_t>(std::min<uint32_t>(255U, opp_c));
                ctx.cand_deck_gy_count = static_cast<uint8_t>(std::min<uint32_t>(255U, dg_c));
                uint32_t id = 0;
                for (uint8_t i = 0; i < sel_count; ++i) {
                    std::vector<uint8_t> resp = {1, i};
                    ctx.legal_actions.push_back({id++, "select_card", codes[i], 0, locs[i], seqs[i], 0, std::move(resp), true, cons[i]});
                }
                if (finishable || cancelable || ctx.legal_actions.empty()) {
                    ctx.cancelable = true;
                    ctx.legal_actions.push_back({id++, "finish", 0, 0, 0, 0, -1, {}, false, 0xFF});
                }
                submit_decision(ctx, "sel=" + std::to_string(sel_count));
                break;
            }
            case MSG_SORT_CARD: {
                last_msg_name = "MSG_SORT_CARD";
                DecisionContext ctx;
                ctx.type = DecisionType::SortCard;
                ctx.player = r.ReadU8();
                const uint8_t count = r.ReadU8();
                for (uint8_t i = 0; i < count; ++i) r.Skip(7);
                std::vector<uint8_t> resp = {0xff};
                ctx.legal_actions.push_back({0, "keep_order", 0, 0, 0, 0, 0, std::move(resp), true});
                submit_decision(ctx, "count=" + std::to_string(count));
                break;
            }
            case MSG_SELECT_COUNTER: {
                last_msg_name = "MSG_SELECT_COUNTER";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectCounter;
                ctx.player = r.ReadU8();
                r.ReadU16();
                uint16_t need = r.ReadU16();
                const uint8_t count = r.ReadU8();
                std::vector<uint16_t> avail(count, 0);
                for (uint8_t i = 0; i < count; ++i) {
                    r.Skip(7);
                    avail[i] = r.ReadU16();
                }
                std::vector<uint8_t> resp(count * 2, 0);
                for (uint8_t i = 0; i < count && need > 0; ++i) {
                    const uint16_t take = std::min<uint16_t>(avail[i], need);
                    std::memcpy(resp.data() + i * 2, &take, 2);
                    need = static_cast<uint16_t>(need - take);
                }
                ctx.legal_actions.push_back({0, "counter", 0, 0, 0, 0, 0, std::move(resp), true});
                submit_decision(ctx, "count=" + std::to_string(count));
                break;
            }
            case MSG_SELECT_SUM: {
                last_msg_name = "MSG_SELECT_SUM";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectSum;
                const uint8_t select_mode = r.ReadU8();
                ctx.player = r.ReadU8();
                const int32_t acc = static_cast<int32_t>(r.ReadU32());
                const uint8_t min_s = r.ReadU8();
                const uint8_t max_s = r.ReadU8();
                ctx.min_select = min_s;
                ctx.max_select = max_s;
                uint32_t self_c = 0, opp_c = 0, dg_c = 0;
                const uint8_t must_count = r.ReadU8();
                int32_t rem = acc;
                for (uint8_t i = 0; i < must_count; ++i) {
                    r.Skip(4);
                    const uint8_t con = static_cast<uint8_t>(r.ReadU8() & 1U);
                    const uint8_t loc = r.ReadU8();
                    r.Skip(1);
                    if (con == (ctx.player & 1U)) ++self_c; else ++opp_c;
                    if (loc == LOCATION_DECK || loc == LOCATION_GRAVE ||
                        loc == LOCATION_EXTRA || loc == LOCATION_REMOVED) ++dg_c;
                    const uint32_t sp = r.ReadU32();
                    rem -= static_cast<int32_t>(sp & 0xffffU);
                }
                const uint8_t sel_count = r.ReadU8();
                std::vector<std::pair<int32_t, int32_t>> params;
                for (uint8_t i = 0; i < sel_count; ++i) {
                    r.Skip(4);
                    const uint8_t con = static_cast<uint8_t>(r.ReadU8() & 1U);
                    const uint8_t loc = r.ReadU8();
                    r.Skip(1);
                    if (con == (ctx.player & 1U)) ++self_c; else ++opp_c;
                    if (loc == LOCATION_DECK || loc == LOCATION_GRAVE ||
                        loc == LOCATION_EXTRA || loc == LOCATION_REMOVED) ++dg_c;
                    const uint32_t sp = r.ReadU32();
                    params.push_back({static_cast<int32_t>(sp & 0xffffU),
                                      static_cast<int32_t>((sp >> 16) & 0xffffU)});
                }
                ctx.cand_self_count = static_cast<uint8_t>(std::min<uint32_t>(255U, self_c));
                ctx.cand_opp_count = static_cast<uint8_t>(std::min<uint32_t>(255U, opp_c));
                ctx.cand_deck_gy_count = static_cast<uint8_t>(std::min<uint32_t>(255U, dg_c));
                std::vector<uint8_t> chosen;
                if (select_mode == 0) {
                    SelectSumDFS(params, 0, rem, min_s, max_s, chosen);
                } else {
                    int32_t sum = 0;
                    for (uint8_t i = 0; i < sel_count && sum < rem; ++i) {
                        chosen.push_back(i);
                        sum += std::max(1, params[i].first);
                    }
                }
                std::vector<uint8_t> resp;
                resp.push_back(static_cast<uint8_t>(must_count + chosen.size()));
                for (uint8_t i = 0; i < must_count; ++i) resp.push_back(0);
                for (uint8_t idx : chosen) resp.push_back(idx);
                ctx.legal_actions.push_back({0, "select_sum", 0, 0, 0, 0, 0, std::move(resp), true});
                submit_decision(ctx, "mode=" + std::to_string(select_mode));
                break;
            }
            case MSG_ANNOUNCE_RACE: {
                last_msg_name = "MSG_ANNOUNCE_RACE";
                DecisionContext ctx;
                ctx.type = DecisionType::AnnounceRace;
                ctx.player = r.ReadU8();
                const uint8_t count = r.ReadU8();
                const uint32_t avail = r.ReadU32();
                int32_t val = 0;
                uint8_t picked = 0;
                for (uint32_t bit = 1; bit < (1U << 26) && picked < count; bit <<= 1) {
                    if (avail & bit) { val |= static_cast<int32_t>(bit); ++picked; }
                }
                ctx.legal_actions.push_back({0, "announce_race", 0, 0, 0, 0, val, {}, false});
                submit_decision(ctx, "count=" + std::to_string(count));
                break;
            }
            case MSG_ANNOUNCE_ATTRIB: {
                last_msg_name = "MSG_ANNOUNCE_ATTRIB";
                DecisionContext ctx;
                ctx.type = DecisionType::AnnounceAttrib;
                ctx.player = r.ReadU8();
                const uint8_t count = r.ReadU8();
                const uint32_t avail = r.ReadU32();
                int32_t val = 0;
                uint8_t picked = 0;
                for (uint32_t bit = 1; bit < 0x80U && picked < count; bit <<= 1) {
                    if (avail & bit) { val |= static_cast<int32_t>(bit); ++picked; }
                }
                ctx.legal_actions.push_back({0, "announce_attrib", 0, 0, 0, 0, val, {}, false});
                submit_decision(ctx, "count=" + std::to_string(count));
                break;
            }
            case MSG_ANNOUNCE_CARD: {
                last_msg_name = "MSG_ANNOUNCE_CARD";
                DecisionContext ctx;
                ctx.type = DecisionType::AnnounceCard;
                ctx.player = r.ReadU8();
                const uint8_t count = r.ReadU8();
                std::vector<uint32_t> opcodes;
                opcodes.reserve(count);
                for (uint8_t i = 0; i < count; ++i) {
                    opcodes.push_back(r.ReadU32());
                }

                auto is_declarable = [&](const card_data& cd) -> bool {
                    if (cd.alias != 0) {
                        return false;
                    }
                    std::stack<int32_t> st;
                    for (uint32_t op : opcodes) {
                        switch (op) {
                        case OPCODE_ADD:
                            if (st.size() >= 2) {
                                const int32_t rhs = st.top(); st.pop();
                                const int32_t lhs = st.top(); st.pop();
                                st.push(lhs + rhs);
                            }
                            break;
                        case OPCODE_SUB:
                            if (st.size() >= 2) {
                                const int32_t rhs = st.top(); st.pop();
                                const int32_t lhs = st.top(); st.pop();
                                st.push(lhs - rhs);
                            }
                            break;
                        case OPCODE_MUL:
                            if (st.size() >= 2) {
                                const int32_t rhs = st.top(); st.pop();
                                const int32_t lhs = st.top(); st.pop();
                                st.push(lhs * rhs);
                            }
                            break;
                        case OPCODE_DIV:
                            if (st.size() >= 2) {
                                const int32_t rhs = st.top(); st.pop();
                                const int32_t lhs = st.top(); st.pop();
                                st.push(rhs != 0 ? lhs / rhs : 0);
                            }
                            break;
                        case OPCODE_AND:
                            if (st.size() >= 2) {
                                const int32_t rhs = st.top(); st.pop();
                                const int32_t lhs = st.top(); st.pop();
                                st.push(static_cast<int32_t>(lhs && rhs));
                            }
                            break;
                        case OPCODE_OR:
                            if (st.size() >= 2) {
                                const int32_t rhs = st.top(); st.pop();
                                const int32_t lhs = st.top(); st.pop();
                                st.push(static_cast<int32_t>(lhs || rhs));
                            }
                            break;
                        case OPCODE_NEG:
                            if (!st.empty()) {
                                const int32_t val = st.top(); st.pop();
                                st.push(-val);
                            }
                            break;
                        case OPCODE_NOT:
                            if (!st.empty()) {
                                const int32_t val = st.top(); st.pop();
                                st.push(static_cast<int32_t>(!val));
                            }
                            break;
                        case OPCODE_ISCODE:
                            if (!st.empty()) {
                                const int32_t code = st.top(); st.pop();
                                st.push(static_cast<int32_t>(cd.code == static_cast<uint32_t>(code)));
                            }
                            break;
                        case OPCODE_ISSETCARD:
                            if (!st.empty()) {
                                const int32_t sc = st.top(); st.pop();
                                st.push(static_cast<int32_t>(cd.is_setcode(sc)));
                            }
                            break;
                        case OPCODE_ISTYPE:
                            if (!st.empty()) {
                                const int32_t val = st.top(); st.pop();
                                st.push(static_cast<int32_t>(cd.type & static_cast<uint32_t>(val)));
                            }
                            break;
                        case OPCODE_ISRACE:
                            if (!st.empty()) {
                                const int32_t race = st.top(); st.pop();
                                st.push(static_cast<int32_t>(cd.race & static_cast<uint32_t>(race)));
                            }
                            break;
                        case OPCODE_ISATTRIBUTE:
                            if (!st.empty()) {
                                const int32_t attr = st.top(); st.pop();
                                st.push(static_cast<int32_t>(cd.attribute & static_cast<uint32_t>(attr)));
                            }
                            break;
                        default:
                            st.push(static_cast<int32_t>(op));
                            break;
                        }
                    }
                    if (st.size() != 1 || st.top() == 0) {
                        return false;
                    }
                    if (!second_code.count(cd.code) && (cd.rule_code || (cd.type & TYPE_TOKEN))) {
                        return false;
                    }
                    return true;
                };

                std::unordered_set<uint32_t> seen_codes;
                constexpr size_t kMaxAnnounceOptions = 16;
                auto try_push_code = [&](uint32_t code) {
                    if (ctx.legal_actions.size() >= kMaxAnnounceOptions || code == 0) {
                        return;
                    }
                    if (seen_codes.count(code)) {
                        return;
                    }
                    auto it = g_env.cards.find(code);
                    if (it == g_env.cards.end()) {
                        return;
                    }
                    if (opcodes.empty() || is_declarable(it->second)) {
                        seen_codes.insert(code);
                        const uint32_t aid = static_cast<uint32_t>(ctx.legal_actions.size());
                        ctx.legal_actions.push_back(
                            {aid, "announce_card", code, 0, 0, 0, static_cast<int32_t>(code), {}, false});
                    }
                };

                // Fair Fog-of-War: only check own private zones + public opponent zones
                auto* pd = reinterpret_cast<duel*>(pduel);
                if (pd && pd->game_field && ctx.player <= 1) {
                    const uint8_t me = ctx.player;
                    const uint8_t opp = static_cast<uint8_t>(1 - me);
                    const auto& my_p = pd->game_field->player[me];
                    for (card* c : my_p.list_main) { if (c) try_push_code(c->data.code); }
                    for (card* c : my_p.list_hand) { if (c) try_push_code(c->data.code); }
                    for (card* c : my_p.list_mzone) { if (c) try_push_code(c->data.code); }
                    for (card* c : my_p.list_szone) { if (c) try_push_code(c->data.code); }
                    for (card* c : my_p.list_grave) { if (c) try_push_code(c->data.code); }
                    const auto& opp_p = pd->game_field->player[opp];
                    for (card* c : opp_p.list_mzone) { if (c && (c->current.position & POS_FACEUP)) try_push_code(c->data.code); }
                    for (card* c : opp_p.list_szone) { if (c && (c->current.position & POS_FACEUP)) try_push_code(c->data.code); }
                    for (card* c : opp_p.list_grave) { if (c) try_push_code(c->data.code); }
                    for (card* c : opp_p.list_remove) { if (c && (c->current.position & POS_FACEUP)) try_push_code(c->data.code); }
                }
                for (uint32_t staple : {14558127U, 23434538U, 10045474U, 89631139U, 46986414U}) {
                    try_push_code(staple);
                }
                if (ctx.legal_actions.empty()) {
                    for (const auto& kv : g_env.cards) {
                        if (is_declarable(kv.second)) {
                            const uint32_t code = kv.first;
                            ctx.legal_actions.push_back(
                                {0, "announce_card", code, 0, 0, 0, static_cast<int32_t>(code), {}, false});
                            break;
                        }
                    }
                }
                if (ctx.legal_actions.empty()) {
                    ctx.legal_actions.push_back({0, "announce_card", 89631139, 0, 0, 0, 89631139, {}, false});
                }
                submit_decision(ctx, "op_count=" + std::to_string(count));
                break;
            }
            case MSG_ANNOUNCE_NUMBER: {
                last_msg_name = "MSG_ANNOUNCE_NUMBER";
                DecisionContext ctx;
                ctx.type = DecisionType::AnnounceNumber;
                ctx.player = r.ReadU8();
                const uint8_t count = r.ReadU8();
                for (uint8_t i = 0; i < count; ++i) {
                    r.ReadU32();
                    ctx.legal_actions.push_back({i, "announce_number", 0, 0, 0, 0, i, {}, false});
                }
                submit_decision(ctx, "count=" + std::to_string(count));
                break;
            }
            case MSG_ROCK_PAPER_SCISSORS: {
                last_msg_name = "MSG_ROCK_PAPER_SCISSORS";
                DecisionContext ctx;
                ctx.player = r.ReadU8();
                ctx.legal_actions.push_back({0, "rock", 0, 0, 0, 0, 2, {}, false});
                submit_decision(ctx, "rps");
                break;
            }
            default:
                std::cerr << "[unhandled msg] id=" << static_cast<int>(msg)
                          << " remaining=" << r.Remaining()
                          << " turn=" << result.turns << " dec=" << result.decisions << "\n";
                r.Skip(r.Remaining());
                break;
            }
        }
    }

    if (!ended && (result.turns > cfg.max_turns || result.decisions > cfg.max_decisions)) {
        result.stall_timeout = true;
    }
    result.script_errors = g_env.script_errors - err_before;
    return result;
}

} // namespace

DuelRunner::DuelRunner(DuelConfig config)
    : config_(std::move(config)) {}

DuelRunner::~DuelRunner() {
    if (pduel_ != 0) {
        end_duel(pduel_);
        pduel_ = 0;
    }
}

DuelResult DuelRunner::RunRandomMatch(const CardIRDatabase* ir_db) {
    const uint32_t s32 = static_cast<uint32_t>(config_.seed ^ (config_.seed >> 32));
    RandomHeuristicAgent p0(s32 ^ 0xA5A5A5A5U);
    RandomHeuristicAgent p1(s32 ^ 0x5A5A5A5AU);
    return RunMatch(p0, p1, ir_db);
}

DuelResult DuelRunner::RunMatch(IDecisionAgent& p0, IDecisionAgent& p1, const CardIRDatabase* ir_db) {
    if (pduel_ != 0) {
        end_duel(pduel_);
        pduel_ = 0;
    }
    std::vector<uint32_t> m0, m1, e0, e1;
    pduel_ = config_.record_actions
                 ? CreateAndStartDuel(config_, &m0, &m1, &e0, &e1)
                 : CreateAndStartDuel(config_);
    if (pduel_ == 0) {
        DuelResult err;
        err.script_errors = 1;
        return err;
    }
    DuelResult r = DriveDuelLoop(
        pduel_, config_, p0, p1, ir_db,
        nullptr, false, 0, 0, 0, false, false);
    if (config_.record_actions) {
        r.shuffled_main0 = std::move(m0);
        r.shuffled_main1 = std::move(m1);
        r.extra0 = std::move(e0);
        r.extra1 = std::move(e1);
    }
    end_duel(pduel_);
    pduel_ = 0;
    return r;
}

DuelResult DuelRunner::ReplayExact(
    const DuelConfig& cfg,
    const std::vector<RecordedAction>& prefix_actions,
    uint8_t perspective_player,
    const CardIRDatabase* ir_db) {
    intptr_t sandbox = CreateAndStartDuel(cfg);
    if (sandbox == 0) {
        DuelResult err;
        err.script_errors = 1;
        return err;
    }
    RandomHeuristicAgent dummy0(0);
    RandomHeuristicAgent dummy1(1);
    DuelConfig replay_cfg = cfg;
    replay_cfg.record_actions = false;
    replay_cfg.fast_rollout_mode = true;
    DuelResult r = DriveDuelLoop(
        sandbox, replay_cfg, dummy0, dummy1, ir_db,
        &prefix_actions, false, perspective_player, 0, 0, false, true);
    end_duel(sandbox);
    return r;
}

DuelResult DuelRunner::SimulateFromReplay(
    const DuelConfig& cfg,
    const std::vector<RecordedAction>& prefix_actions,
    uint8_t perspective_player,
    uint32_t determinization_seed,
    uint32_t forced_first_action_index,
    bool has_forced_action,
    IDecisionAgent& p0_rollout,
    IDecisionAgent& p1_rollout,
    const CardIRDatabase* ir_db,
    const BeliefSnapshot* /*belief_hint*/,
    uint32_t forced_opp_handtrap_code) {
    intptr_t sandbox = CreateAndStartDuel(cfg);
    if (sandbox == 0) {
        DuelResult err;
        err.script_errors = 1;
        return err;
    }
    DuelConfig sim_cfg = cfg;
    sim_cfg.record_actions = false;
    sim_cfg.fast_rollout_mode = true;
    DuelResult r = DriveDuelLoop(
        sandbox, sim_cfg, p0_rollout, p1_rollout, ir_db,
        &prefix_actions, true, perspective_player, determinization_seed,
        forced_first_action_index, has_forced_action, false, 0, 0, forced_opp_handtrap_code);
    end_duel(sandbox);
    return r;
}

DuelResult DuelRunner::EvaluateAfterReplaySteps(
    const DuelConfig& cfg,
    const std::vector<RecordedAction>& prefix_actions,
    uint8_t perspective_player,
    uint32_t determinization_seed,
    uint32_t forced_first_action_index,
    uint32_t max_post_prefix_steps,
    IDecisionAgent& p0_rollout,
    IDecisionAgent& p1_rollout,
    const CardIRDatabase* ir_db,
    const BeliefSnapshot* /*belief_hint*/,
    uint32_t quiescent_extra_steps,
    uint32_t forced_opp_handtrap_code) {
    intptr_t sandbox = CreateAndStartDuel(cfg);
    if (sandbox == 0) {
        DuelResult err;
        err.script_errors = 1;
        return err;
    }
    DuelConfig sim_cfg = cfg;
    sim_cfg.record_actions = false;
    sim_cfg.fast_rollout_mode = true;
    DuelResult r = DriveDuelLoop(
        sandbox, sim_cfg, p0_rollout, p1_rollout, ir_db,
        &prefix_actions, true, perspective_player, determinization_seed,
        forced_first_action_index, true, false,
        std::max<uint32_t>(1, max_post_prefix_steps),
        quiescent_extra_steps,
        forced_opp_handtrap_code);
    end_duel(sandbox);
    return r;
}

DuelResult DuelRunner::ReplayRawResponses(
    const DuelConfig& cfg,
    const std::vector<std::vector<uint8_t>>& raw_responses,
    const ReplayDecisionCallback& cb,
    const CardIRDatabase* ir_db) {
    // External .yrp replays already store post-shuffle deck order; never re-shuffle them.
    DuelConfig replay_cfg = cfg;
    replay_cfg.shuffle_decks_on_start = false;
    replay_cfg.record_actions = false;
    replay_cfg.fast_rollout_mode = false;
    intptr_t sandbox = CreateAndStartDuel(replay_cfg);
    if (sandbox == 0) {
        DuelResult err;
        err.script_errors = 1;
        err.replay_stopped_step = 0;
        return err;
    }
    std::vector<RecordedAction> prefix;
    prefix.reserve(raw_responses.size());
    for (const auto& raw : raw_responses) {
        RecordedAction rec;
        rec.is_bytes = true;
        rec.responseb = raw;
        if (raw.size() >= 4) {
            int32_t iv = 0;
            std::memcpy(&iv, raw.data(), 4);
            rec.responsei = iv;
        }
        prefix.push_back(std::move(rec));
    }
    RandomHeuristicAgent dummy0(0);
    RandomHeuristicAgent dummy1(1);
    DuelResult r = DriveDuelLoop(
        sandbox, replay_cfg, dummy0, dummy1, ir_db,
        &prefix, false, 0, 0, 0, false, false, 0, 0, 0, &cb);
    end_duel(sandbox);
    return r;
}

DeckData LoadYdkDeck(const std::string& path) {
    return LoadYdkCached(path);
}

namespace {
bool CardHasTypeMaskForPlace(uint32_t code, uint32_t type_mask, const CardIRDatabase* ir_db) {
    if (code == 0) {
        return false;
    }
    if (ir_db) {
        if (const CardIR* ir = ir_db->Find(code)) {
            return (ir->type & type_mask) != 0;
        }
    }
    auto it = g_env.cards.find(code);
    if (it != g_env.cards.end()) {
        return (it->second.type & type_mask) != 0;
    }
    return false;
}
} // namespace

std::vector<LegalAction> BuildSelectPlaceActions(
    uint8_t player,
    uint32_t field_mask,
    const FullDuelState& state,
    bool link_summon_flow,
    const CardIRDatabase* ir_db) {
    bool has_link_risk = link_summon_flow;
    bool has_pendulum_risk = false;
    bool opp_backrow_risk_col[5] = {false, false, false, false, false};
    const uint8_t opp = static_cast<uint8_t>(1 - player);

    // Strictly FoW-safe scan: never inspect masked card codes.
    for (const auto& c : state.field_cards) {
        if (!c.is_masked && c.code != 0) {
            if ((c.location == LOCATION_MZONE || c.location == LOCATION_SZONE) &&
                (c.position & POS_FACEDOWN) == 0 &&
                CardHasTypeMaskForPlace(c.code, TYPE_LINK, ir_db)) {
                has_link_risk = true;
            }
            if (c.controller == player &&
                (c.location == LOCATION_HAND || c.location == LOCATION_EXTRA ||
                 c.location == LOCATION_MZONE || c.location == LOCATION_SZONE) &&
                CardHasTypeMaskForPlace(c.code, TYPE_PENDULUM, ir_db)) {
                has_pendulum_risk = true;
            }
        }
        if (c.controller == opp && c.location == LOCATION_SZONE && c.sequence < 5 &&
            (c.is_masked || (c.position & POS_FACEDOWN) != 0)) {
            const uint8_t my_col = static_cast<uint8_t>(4 - c.sequence);
            opp_backrow_risk_col[my_col] = true;
        }
    }

    std::vector<LegalAction> actions;
    uint32_t next_id = 0;
    auto push_slot = [&](uint8_t p, uint8_t loc, uint8_t seq) {
        actions.push_back({next_id++, "place", 0, 0, loc, seq, 0, {p, loc, seq}, true});
    };

    // 1. EMZ (LOCATION_MZONE seq 5, 6): always keep individually.
    for (uint8_t seq : {uint8_t(5), uint8_t(6)}) {
        if ((field_mask & (1U << seq)) == 0) {
            push_slot(player, LOCATION_MZONE, seq);
        }
    }

    // 2. MMZ (LOCATION_MZONE seq 0..4): center-first ordering.
    constexpr uint8_t kCenterOrder[5] = {2, 1, 3, 0, 4};
    if (has_link_risk) {
        for (uint8_t seq : kCenterOrder) {
            if ((field_mask & (1U << seq)) == 0) {
                push_slot(player, LOCATION_MZONE, seq);
            }
        }
    } else {
        bool picked_safe = false;
        bool picked_risk = false;
        for (uint8_t seq : kCenterOrder) {
            if ((field_mask & (1U << seq)) != 0) {
                continue;
            }
            if (opp_backrow_risk_col[seq]) {
                if (!picked_risk) {
                    push_slot(player, LOCATION_MZONE, seq);
                    picked_risk = true;
                }
            } else {
                if (!picked_safe) {
                    push_slot(player, LOCATION_MZONE, seq);
                    picked_safe = true;
                }
            }
        }
    }

    // 3. SZONE (LOCATION_SZONE seq 0..4): respect link & pendulum endpoints.
    if (has_link_risk) {
        for (uint8_t seq : kCenterOrder) {
            if ((field_mask & (1U << (8U + seq))) == 0) {
                push_slot(player, LOCATION_SZONE, seq);
            }
        }
    } else if (has_pendulum_risk) {
        for (uint8_t seq : {uint8_t(0), uint8_t(4)}) {
            if ((field_mask & (1U << (8U + seq))) == 0) {
                push_slot(player, LOCATION_SZONE, seq);
            }
        }
        bool picked_safe = false;
        bool picked_risk = false;
        for (uint8_t seq : {uint8_t(2), uint8_t(1), uint8_t(3)}) {
            if ((field_mask & (1U << (8U + seq))) != 0) {
                continue;
            }
            if (opp_backrow_risk_col[seq]) {
                if (!picked_risk) {
                    push_slot(player, LOCATION_SZONE, seq);
                    picked_risk = true;
                }
            } else {
                if (!picked_safe) {
                    push_slot(player, LOCATION_SZONE, seq);
                    picked_safe = true;
                }
            }
        }
    } else {
        bool picked_safe = false;
        bool picked_risk = false;
        for (uint8_t seq : kCenterOrder) {
            if ((field_mask & (1U << (8U + seq))) != 0) {
                continue;
            }
            if (opp_backrow_risk_col[seq]) {
                if (!picked_risk) {
                    push_slot(player, LOCATION_SZONE, seq);
                    picked_risk = true;
                }
            } else {
                if (!picked_safe) {
                    push_slot(player, LOCATION_SZONE, seq);
                    picked_safe = true;
                }
            }
        }
    }

    // 4. Field Zone (LOCATION_SZONE seq 5).
    if ((field_mask & (1U << 13U)) == 0) {
        push_slot(player, LOCATION_SZONE, 5);
    }

    // 5. Opponent zones (if field_mask allows selecting opponent slots).
    const uint32_t opp_bits[] = {
        16, 17, 18, 19, 20, 21, 22,
        24, 25, 26, 27, 28, 29
    };
    for (uint32_t bit : opp_bits) {
        if ((field_mask & (1U << bit)) == 0) {
            const uint32_t local = bit % 16;
            const uint8_t loc = (local < 8) ? LOCATION_MZONE : LOCATION_SZONE;
            const uint8_t seq = static_cast<uint8_t>(local % 8);
            push_slot(opp, loc, seq);
        }
    }

    if (actions.empty()) {
        push_slot(player, LOCATION_MZONE, 0);
    }
    return actions;
}

void ClearScriptCache() {
    g_env.script_cache.clear();
}

bool ReloadCoreEnvironment(
    const std::string& cdb_path,
    const std::vector<std::string>& overlay_cdbs,
    const std::string& script_dir,
    const std::vector<std::string>& extra_script_dirs,
    const std::string& extra_script_dir) {
    g_env.loaded_cdb.clear();
    g_env.loaded_overlay_cdbs.clear();
    g_env.script_cache.clear();
    return EnsureEnvLoaded(cdb_path, script_dir, extra_script_dir, overlay_cdbs, extra_script_dirs);
}

bool LookupLoadedCardStats(uint32_t code, uint32_t* out_type, int32_t* out_atk, int32_t* out_def) {
    auto it = g_env.cards.find(code);
    if (it == g_env.cards.end()) {
        return false;
    }
    if (out_type) *out_type = it->second.type;
    if (out_atk) *out_atk = it->second.attack;
    if (out_def) *out_def = it->second.defense;
    return true;
}

DiyVerifyReport VerifyDiyPackCore(
    const std::string& base_cdb,
    const std::string& overlay_cdb,
    const std::string& base_script_dir,
    const std::string& overlay_script_dir,
    const std::vector<uint32_t>& pack_card_ids,
    const std::string& deck0_path,
    const std::string& deck1_path,
    const CardIRDatabase* ir_db) {
    DiyVerifyReport rep;
    const std::vector<std::string> ov_cdbs = overlay_cdb.empty() ? std::vector<std::string>{} : std::vector<std::string>{overlay_cdb};
    const std::vector<std::string> ov_scripts = overlay_script_dir.empty() ? std::vector<std::string>{} : std::vector<std::string>{overlay_script_dir};
    if (!ReloadCoreEnvironment(base_cdb, ov_cdbs, base_script_dir, ov_scripts, "")) {
        rep.l2_errors.push_back("Failed to load base/overlay CDB into core environment");
        return rep;
    }
    set_card_reader(CardReaderCallback);
    set_script_reader(ScriptReaderCallback);
    set_message_handler(MessageHandlerCallback);

    // L2: Load every card in the pack via ocgcore new_card() to trigger Lua syntax + initial_effect(c).
    g_env.capture_errors = true;
    g_env.captured_errors.clear();
    const uint32_t l2_err_before = g_env.script_errors;
    uint32_t seed_seq[SEED_COUNT]{};
    uint64_t sm = 0xD17C4ADULL;
    for (int i = 0; i < SEED_COUNT; i += 2) {
        const uint64_t w = SplitMix64(sm);
        seed_seq[i] = static_cast<uint32_t>(w & 0xFFFFFFFFULL);
        if (i + 1 < SEED_COUNT) seed_seq[i + 1] = static_cast<uint32_t>((w >> 32) & 0xFFFFFFFFULL);
    }
    intptr_t pd = create_duel_v2(seed_seq);
    if (pd == 0) {
        rep.l2_errors.push_back("create_duel_v2 returned 0 during L2 check");
        g_env.capture_errors = false;
        return rep;
    }
    uint8_t deck_seq = 0;
    uint8_t extra_seq = 0;
    constexpr uint32_t kExtraMask = TYPE_FUSION | TYPE_SYNCHRO | TYPE_XYZ | TYPE_LINK;
    for (uint32_t code : pack_card_ids) {
        auto it = g_env.cards.find(code);
        if (it == g_env.cards.end()) {
            rep.l2_errors.push_back("Pack card missing from overlay CDB: " + std::to_string(code));
            continue;
        }
        const uint32_t ctype = it->second.type;
        ++rep.l2_checked_cards;
        if (ctype & TYPE_TOKEN) {
            continue;
        }
        if (ctype & kExtraMask) {
            new_card(pd, code, 0, 0, LOCATION_EXTRA, extra_seq++, POS_FACEDOWN_DEFENSE);
        } else {
            new_card(pd, code, 0, 0, LOCATION_DECK, deck_seq++, POS_FACEDOWN_DEFENSE);
        }
    }
    end_duel(pd);
    if (g_env.script_errors > l2_err_before) {
        rep.l2_errors.insert(rep.l2_errors.end(), g_env.captured_errors.begin(), g_env.captured_errors.end());
    }
    rep.l2_ok = rep.l2_errors.empty();
    g_env.captured_errors.clear();
    g_env.capture_errors = false;

    if (!rep.l2_ok) {
        return rep;
    }

    // Build safe fallback vanilla dummy deck (40 cards) and pack-inclusive test deck.
    std::vector<uint32_t> vanilla_pool;
    for (const auto& kv : g_env.cards) {
        const uint32_t c = kv.first;
        const auto& cd = kv.second;
        if (c >= 99000000U) continue;
        if ((cd.type & TYPE_MONSTER) && (cd.type & TYPE_NORMAL) &&
            !(cd.type & TYPE_PENDULUM) && !(cd.type & kExtraMask) && !(cd.type & TYPE_TOKEN)) {
            if (cd.level >= 1 && cd.level <= 4 && cd.attack >= 1000 && cd.attack <= 2000) {
                vanilla_pool.push_back(c);
                if (vanilla_pool.size() >= 15) break;
            }
        }
    }
    std::sort(vanilla_pool.begin(), vanilla_pool.end());
    if (vanilla_pool.empty()) {
        vanilla_pool.push_back(89631139U);
    }

    DeckData dummy_deck;
    size_t vi = 0;
    while (dummy_deck.main.size() < 40) {
        dummy_deck.main.push_back(vanilla_pool[vi % vanilla_pool.size()]);
        ++vi;
    }

    DeckData pack_deck;
    for (uint32_t code : pack_card_ids) {
        auto it = g_env.cards.find(code);
        if (it == g_env.cards.end()) continue;
        const uint32_t ctype = it->second.type;
        if (ctype & TYPE_TOKEN) continue;
        if (ctype & kExtraMask) {
            if (pack_deck.extra.size() < 15) pack_deck.extra.push_back(code);
        } else {
            for (int k = 0; k < 3 && pack_deck.main.size() < 40; ++k) {
                pack_deck.main.push_back(code);
            }
        }
    }
    vi = 0;
    while (pack_deck.main.size() < 40) {
        pack_deck.main.push_back(vanilla_pool[vi % vanilla_pool.size()]);
        ++vi;
    }

    // L3: Lifecycle smoke (<=200 steps, <=3s).
    {
        DuelConfig l3_cfg;
        l3_cfg.cdb_path = base_cdb;
        l3_cfg.overlay_cdbs = ov_cdbs;
        l3_cfg.script_dir = base_script_dir;
        l3_cfg.extra_script_dirs = ov_scripts;
        l3_cfg.use_deck0_override = true;
        l3_cfg.deck0_override = pack_deck;
        l3_cfg.use_deck1_override = true;
        l3_cfg.deck1_override = dummy_deck;
        l3_cfg.seed = 20261803ULL;
        l3_cfg.max_turns = 20;
        l3_cfg.max_decisions = 199;
        l3_cfg.record_actions = false;
        RandomHeuristicAgent p0(18031U);
        RandomHeuristicAgent p1(18032U);
        g_env.capture_errors = true;
        g_env.captured_errors.clear();
        const auto t0 = std::chrono::steady_clock::now();
        const DuelResult dr = DuelRunner(l3_cfg).RunMatch(p0, p1, ir_db);
        const auto t1 = std::chrono::steady_clock::now();
        g_env.capture_errors = false;
        rep.l3_elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        rep.l3_steps = dr.decisions;
        rep.l3_turns = dr.turns;
        rep.l3_script_errors = dr.script_errors;
        if (dr.script_errors > 0) {
            rep.l3_errors.insert(rep.l3_errors.end(), g_env.captured_errors.begin(), g_env.captured_errors.end());
            if (rep.l3_errors.empty()) rep.l3_errors.push_back("L3 ocgcore script_errors=" + std::to_string(dr.script_errors));
        }
        if (dr.decisions > 200) {
            rep.l3_errors.push_back("L3 exceeded max steps 200: " + std::to_string(dr.decisions));
        }
        if (rep.l3_elapsed_ms > 3000.0) {
            rep.l3_errors.push_back("L3 exceeded timeout 3000ms: " + std::to_string(rep.l3_elapsed_ms));
        }
        g_env.captured_errors.clear();
        rep.l3_ok = rep.l3_errors.empty();
    }

    // L5: 2 headless matches with TensorEncoder finite check & action bounds check.
    if (rep.l3_ok) {
        DeckData d0 = pack_deck;
        DeckData d1 = dummy_deck;
        if (!deck0_path.empty()) {
            const DeckData loaded0 = LoadYdkDeck(deck0_path);
            if (!loaded0.main.empty()) d0 = loaded0;
        }
        if (!deck1_path.empty()) {
            const DeckData loaded1 = LoadYdkDeck(deck1_path);
            if (!loaded1.main.empty()) d1 = loaded1;
        }
        const TensorEncoder enc(ir_db);
        auto check_finite_arr = [&](const auto& v) {
            for (float x : v) {
                if (!std::isfinite(x)) ++rep.l5_nonfinite_count;
            }
        };
        for (int g = 0; g < 2; ++g) {
            DuelConfig l5_cfg;
            l5_cfg.cdb_path = base_cdb;
            l5_cfg.overlay_cdbs = ov_cdbs;
            l5_cfg.script_dir = base_script_dir;
            l5_cfg.extra_script_dirs = ov_scripts;
            l5_cfg.use_deck0_override = true;
            l5_cfg.deck0_override = (g == 0) ? d0 : d1;
            l5_cfg.use_deck1_override = true;
            l5_cfg.deck1_override = (g == 0) ? d1 : d0;
            l5_cfg.seed = 20261850ULL + static_cast<uint64_t>(g);
            l5_cfg.max_turns = 30;
            l5_cfg.max_decisions = 250;
            l5_cfg.on_decision = [&](const DecisionContext& ctx, uint32_t chosen_idx) {
                ++rep.l5_decisions_checked;
                if (ctx.legal_actions.empty() || chosen_idx >= ctx.legal_actions.size()) {
                    ++rep.l5_oob_action_count;
                }
                const auto obs = enc.Encode(ctx, nullptr);
                check_finite_arr(obs.global_feats);
                for (const auto& ef : obs.entity_feats) check_finite_arr(ef);
                for (const auto& af : obs.action_feats) check_finite_arr(af);
                for (const auto& hf : obs.history_feats) check_finite_arr(hf);
            };
            RandomHeuristicAgent p0(18500U + static_cast<uint32_t>(g) * 2U);
            RandomHeuristicAgent p1(18501U + static_cast<uint32_t>(g) * 2U);
            g_env.capture_errors = true;
            g_env.captured_errors.clear();
            const DuelResult dr = DuelRunner(l5_cfg).RunMatch(p0, p1, ir_db);
            g_env.capture_errors = false;
            ++rep.l5_games_played;
            rep.l5_script_errors += dr.script_errors;
            if (dr.script_errors > 0) {
                rep.l5_errors.insert(rep.l5_errors.end(), g_env.captured_errors.begin(), g_env.captured_errors.end());
            }
            g_env.captured_errors.clear();
        }
        if (rep.l5_nonfinite_count > 0) {
            rep.l5_errors.push_back("L5 non-finite tensor entries: " + std::to_string(rep.l5_nonfinite_count));
        }
        if (rep.l5_oob_action_count > 0) {
            rep.l5_errors.push_back("L5 out-of-bounds action indices: " + std::to_string(rep.l5_oob_action_count));
        }
        if (rep.l5_script_errors > 0 && rep.l5_errors.empty()) {
            rep.l5_errors.push_back("L5 script_errors=" + std::to_string(rep.l5_script_errors));
        }
        if (rep.l5_decisions_checked == 0) {
            rep.l5_errors.push_back("L5 checked 0 decisions");
        }
        rep.l5_ok = rep.l5_errors.empty();
    }

    rep.ok = rep.l2_ok && rep.l3_ok && rep.l5_ok;
    return rep;
}

bool IsExtraDeckCard(const std::string& cdb_path, uint32_t code) {
    if (!EnsureEnvLoaded(
            cdb_path,
            g_env.script_dir.empty() ? "third_party/ygopro-scripts" : g_env.script_dir,
            g_env.extra_script_dir,
            g_env.loaded_overlay_cdbs,
            g_env.extra_script_dirs)) {
        return false;
    }
    auto it = g_env.cards.find(code);
    if (it == g_env.cards.end()) {
        return false;
    }
    constexpr uint32_t kExtraMask = TYPE_FUSION | TYPE_SYNCHRO | TYPE_XYZ | TYPE_LINK;
    return (it->second.type & kExtraMask) != 0;
}

int ApplySideDeckSwap(
    const DeckData& base_deck,
    DeckData& out_deck,
    bool going_first,
    const std::string& cdb_path,
    const CardIRDatabase* ir_db,
    int max_swaps) {
    out_deck = base_deck;
    if (out_deck.side.empty() || max_swaps <= 0) {
        return 0;
    }
    EnsureEnvLoaded(
        cdb_path,
        g_env.script_dir.empty() ? "third_party/ygopro-scripts" : g_env.script_dir,
        g_env.extra_script_dir,
        g_env.loaded_overlay_cdbs,
        g_env.extra_script_dirs);

    auto swap_zone = [&](std::vector<uint32_t>& zone, bool is_extra, int budget) -> int {
        int swaps = 0;
        while (swaps < budget) {
            int best_side_idx = -1;
            int best_side_score = -1000;
            for (size_t i = 0; i < out_deck.side.size(); ++i) {
                const uint32_t scode = out_deck.side[i];
                if (IsExtraDeckCard(cdb_path, scode) != is_extra) {
                    continue;
                }
                const int sc = ScoreSideCardForTurn(scode, going_first, is_extra, ir_db);
                if (sc > best_side_score) {
                    best_side_score = sc;
                    best_side_idx = static_cast<int>(i);
                }
            }
            if (best_side_idx < 0) {
                break;
            }
            int worst_zone_idx = -1;
            int worst_zone_score = 1000;
            for (size_t j = 0; j < zone.size(); ++j) {
                const uint32_t zcode = zone[j];
                if (zcode == out_deck.side[static_cast<size_t>(best_side_idx)]) {
                    continue;
                }
                if (IsExtraDeckCard(cdb_path, zcode) != is_extra) {
                    continue;
                }
                const int zc = ScoreSideCardForTurn(zcode, going_first, is_extra, ir_db);
                if (zc < worst_zone_score) {
                    worst_zone_score = zc;
                    worst_zone_idx = static_cast<int>(j);
                }
            }
            if (worst_zone_idx < 0 || best_side_score <= worst_zone_score) {
                break;
            }
            std::swap(zone[static_cast<size_t>(worst_zone_idx)], out_deck.side[static_cast<size_t>(best_side_idx)]);
            ++swaps;
        }
        return swaps;
    };

    const int main_swaps = swap_zone(out_deck.main, false, max_swaps);
    const int extra_swaps = swap_zone(out_deck.extra, true, max_swaps - main_swaps);
    return main_swaps + extra_swaps;
}

namespace {

inline bool ShadowIsExtraType(uint32_t type) {
    return (type & (TYPE_FUSION | TYPE_SYNCHRO | TYPE_XYZ | TYPE_LINK)) != 0;
}

struct ShadowDummyPools {
    std::string cdb_tag;
    std::vector<uint32_t> main_monsters;
    std::vector<uint32_t> extra_monsters;
};

ShadowDummyPools g_shadow_dummies;

const ShadowDummyPools& GetShadowDummyPools() {
    if (g_shadow_dummies.cdb_tag == g_env.loaded_cdb &&
        !g_shadow_dummies.main_monsters.empty()) {
        return g_shadow_dummies;
    }
    g_shadow_dummies.cdb_tag = g_env.loaded_cdb;
    g_shadow_dummies.main_monsters.clear();
    g_shadow_dummies.extra_monsters.clear();

    std::vector<uint32_t> codes;
    codes.reserve(g_env.cards.size());
    for (const auto& kv : g_env.cards) {
        codes.push_back(kv.first);
    }
    std::sort(codes.begin(), codes.end());

    for (uint32_t code : codes) {
        const auto& cd = g_env.cards.at(code);
        if (ShadowIsExtraType(cd.type)) {
            if (g_shadow_dummies.extra_monsters.size() < 16) {
                g_shadow_dummies.extra_monsters.push_back(code);
            }
        } else if ((cd.type & TYPE_MONSTER) && (cd.type & TYPE_NORMAL) && !(cd.type & TYPE_TOKEN)) {
            if (g_shadow_dummies.main_monsters.size() < 64) {
                g_shadow_dummies.main_monsters.push_back(code);
            }
        }
        if (g_shadow_dummies.main_monsters.size() >= 64 &&
            g_shadow_dummies.extra_monsters.size() >= 16) {
            break;
        }
    }
    if (g_shadow_dummies.main_monsters.empty()) {
        for (uint32_t code : codes) {
            const auto& cd = g_env.cards.at(code);
            if (!ShadowIsExtraType(cd.type) && (cd.type & TYPE_MONSTER) && !(cd.type & TYPE_TOKEN)) {
                g_shadow_dummies.main_monsters.push_back(code);
                if (g_shadow_dummies.main_monsters.size() >= 32) break;
            }
        }
    }
    return g_shadow_dummies;
}

uint32_t ShadowHandtrapTagToCode(const std::string& tag) {
    if (tag == "ASH_BLOSSOM_TYPE") return 14558127U;
    if (tag == "MAXX_C_TYPE") return 23434538U;
    if (tag == "IMPERM_VEILER_TYPE") return 10045474U;
    if (tag == "NIBIRU_TYPE") return 27204311U;
    if (tag == "DESTROY_HANDTRAP_TYPE") return 59438930U;
    return 0U;
}

std::string ValidateShadowSpecStatic(const ShadowSnapshotSpec& spec) {
    if (spec.decision_type != DecisionType::IdleCmd &&
        spec.decision_type != DecisionType::BattleCmd) {
        return "unsupported_decision_type";
    }
    if (spec.legal_actions.size() < 2) {
        return "insufficient_legal_actions";
    }
    if (spec.player > 1 || spec.state.perspective_player > 1 ||
        spec.player != spec.state.perspective_player) {
        return "invalid_player";
    }
    if (spec.state.turn_player > 1 || spec.state.turn_player != spec.player) {
        return "turn_player_mismatch";
    }
    if (spec.state.lp[0] <= 0 || spec.state.lp[1] <= 0) {
        return "invalid_lp";
    }
    if (CheckFogOfWar(spec.state) != 0) {
        return "fow_violation";
    }
    for (const auto& c : spec.state.field_cards) {
        if (c.controller == spec.state.perspective_player) {
            continue;
        }
        const bool hidden_hand = (c.location == LOCATION_HAND) && ((c.position & POS_FACEUP) == 0);
        const bool hidden_zone =
            (c.location == LOCATION_MZONE || c.location == LOCATION_SZONE ||
             c.location == LOCATION_REMOVED || c.location == LOCATION_EXTRA) &&
            ((c.position & POS_FACEDOWN) != 0);
        if ((hidden_hand || hidden_zone || c.is_masked) && c.code != 0) {
            return "fow_violation";
        }
    }
    const uint16_t ph = spec.state.phase;
    if (spec.decision_type == DecisionType::IdleCmd) {
        if (ph != 0 && ph != PHASE_MAIN1 && ph != PHASE_MAIN2) {
            return "phase_decision_mismatch";
        }
    } else {
        if (ph != 0 && ph != PHASE_BATTLE_START && ph != PHASE_BATTLE_STEP && ph != PHASE_BATTLE) {
            return "phase_decision_mismatch";
        }
    }
    return "";
}

intptr_t BuildShadowDuelWorld(
    const ShadowSnapshotSpec& spec,
    uint32_t det_seed,
    std::string* err_out) {
    const uint8_t me = spec.player;
    const uint8_t opp = static_cast<uint8_t>(1U - me);
    const auto& dummies = GetShadowDummyPools();
    if (dummies.main_monsters.empty()) {
        if (err_out) *err_out = "no_dummy_cards_in_cdb";
        return 0;
    }

    // Track occupied on-field slots and verify no conflicts / out-of-range zones.
    std::set<std::tuple<uint8_t, uint8_t, uint8_t>> occupied_onfield;
    bool emz_owner[2][2] = {{false, false}, {false, false}}; // [player][0=seq5,1=seq6]

    std::vector<CardInstanceState> onfield_known;
    std::vector<CardInstanceState> my_hand, my_grave, my_removed, my_extra;
    std::vector<CardInstanceState> opp_pub_hand, opp_grave, opp_pub_removed;
    std::vector<uint8_t> opp_fd_mzone_seqs;
    std::vector<uint8_t> opp_fd_szone_seqs;
    uint32_t opp_hidden_hand_count = 0;
    uint32_t opp_fd_removed_count = 0;
    uint32_t opp_extra_count = 0;

    std::unordered_map<uint32_t, uint32_t> opp_visible_counts;

    for (const auto& c : spec.state.field_cards) {
        if (c.controller > 1) {
            if (err_out) *err_out = "invalid_controller";
            return 0;
        }
        const uint8_t loc = c.location;
        if (loc == LOCATION_DECK || (loc & LOCATION_OVERLAY)) {
            continue;
        }
        if (loc == LOCATION_MZONE || loc == LOCATION_SZONE) {
            if (loc == LOCATION_MZONE && c.sequence >= 7) {
                if (err_out) *err_out = "invalid_zone_sequence";
                return 0;
            }
            if (loc == LOCATION_SZONE && c.sequence >= 6) {
                if (err_out) *err_out = "invalid_zone_sequence";
                return 0;
            }
            const auto key = std::make_tuple(c.controller, loc, c.sequence);
            if (!occupied_onfield.insert(key).second) {
                if (err_out) *err_out = "conflicting_field_slot";
                return 0;
            }
            if (loc == LOCATION_MZONE && (c.sequence == 5 || c.sequence == 6)) {
                const uint8_t emz_idx = static_cast<uint8_t>(c.sequence - 5);
                if (emz_owner[1U - c.controller][1U - emz_idx]) {
                    if (err_out) *err_out = "conflicting_emz_slot";
                    return 0;
                }
                emz_owner[c.controller][emz_idx] = true;
            }
        }

        const uint32_t clean_code = c.code & 0x7FFFFFFFU;
        if (c.controller == me) {
            if (clean_code != 0 && g_env.cards.find(clean_code) == g_env.cards.end()) {
                if (err_out) *err_out = "missing_card_data";
                return 0;
            }
            if (loc == LOCATION_MZONE || loc == LOCATION_SZONE) {
                if (clean_code != 0) {
                    onfield_known.push_back(c);
                } else {
                    if (err_out) *err_out = "missing_self_field_code";
                    return 0;
                }
            } else if (loc == LOCATION_HAND) {
                if (clean_code != 0) my_hand.push_back(c);
            } else if (loc == LOCATION_GRAVE) {
                if (clean_code != 0) my_grave.push_back(c);
            } else if (loc == LOCATION_REMOVED) {
                if (clean_code != 0) my_removed.push_back(c);
            } else if (loc == LOCATION_EXTRA) {
                if (clean_code != 0) my_extra.push_back(c);
            }
        } else {
            const bool is_hidden_opp = c.is_masked || clean_code == 0;
            if (loc == LOCATION_MZONE) {
                if (is_hidden_opp) {
                    opp_fd_mzone_seqs.push_back(c.sequence);
                } else {
                    if (g_env.cards.find(clean_code) == g_env.cards.end()) {
                        if (err_out) *err_out = "missing_card_data";
                        return 0;
                    }
                    onfield_known.push_back(c);
                    ++opp_visible_counts[clean_code];
                }
            } else if (loc == LOCATION_SZONE) {
                if (is_hidden_opp) {
                    opp_fd_szone_seqs.push_back(c.sequence);
                } else {
                    if (g_env.cards.find(clean_code) == g_env.cards.end()) {
                        if (err_out) *err_out = "missing_card_data";
                        return 0;
                    }
                    onfield_known.push_back(c);
                    ++opp_visible_counts[clean_code];
                }
            } else if (loc == LOCATION_HAND) {
                if (is_hidden_opp) {
                    ++opp_hidden_hand_count;
                } else if (g_env.cards.find(clean_code) != g_env.cards.end()) {
                    opp_pub_hand.push_back(c);
                    ++opp_visible_counts[clean_code];
                } else {
                    ++opp_hidden_hand_count;
                }
            } else if (loc == LOCATION_GRAVE) {
                if (!is_hidden_opp && g_env.cards.find(clean_code) != g_env.cards.end()) {
                    opp_grave.push_back(c);
                    ++opp_visible_counts[clean_code];
                }
            } else if (loc == LOCATION_REMOVED) {
                if (is_hidden_opp) {
                    ++opp_fd_removed_count;
                } else if (g_env.cards.find(clean_code) != g_env.cards.end()) {
                    opp_pub_removed.push_back(c);
                    ++opp_visible_counts[clean_code];
                }
            } else if (loc == LOCATION_EXTRA) {
                ++opp_extra_count;
            }
        }
    }

    // Self remaining main deck (fair-view shuffled).
    std::vector<uint32_t> self_deck;
    self_deck.reserve(spec.state.my_deck_multiset.size());
    std::mt19937 rng(det_seed);
    for (size_t i = 0; i < spec.state.my_deck_multiset.size(); ++i) {
        const uint32_t clean = spec.state.my_deck_multiset[i] & 0x7FFFFFFFU;
        if (clean == 0) {
            self_deck.push_back(dummies.main_monsters[i % dummies.main_monsters.size()]);
        } else if (g_env.cards.find(clean) != g_env.cards.end()) {
            if (!ShadowIsExtraType(g_env.cards.at(clean).type)) {
                self_deck.push_back(clean);
            }
        } else {
            if (err_out) *err_out = "missing_card_data";
            return 0;
        }
    }
    if (self_deck.size() > 1) {
        std::shuffle(self_deck.begin(), self_deck.end(), rng);
    }

    // Opponent hidden pool: STRICTLY from public info + BeliefEngine (zero ground-truth leak!).
    const uint32_t opp_deck_cnt = std::min<uint32_t>(spec.state.opp_deck_count, 60U);
    const size_t total_opp_hidden =
        static_cast<size_t>(opp_hidden_hand_count) +
        opp_fd_mzone_seqs.size() +
        opp_fd_szone_seqs.size() +
        static_cast<size_t>(opp_fd_removed_count) +
        static_cast<size_t>(opp_deck_cnt);

    std::unordered_map<uint32_t, uint32_t> opp_known_total;
    auto register_opp_known = [&](uint32_t raw_code, uint32_t count) {
        const uint32_t code = raw_code & 0x7FFFFFFFU;
        if (code == 0 || count == 0) return;
        auto it = g_env.cards.find(code);
        if (it == g_env.cards.end() || ShadowIsExtraType(it->second.type)) return;
        uint32_t& slot = opp_known_total[code];
        slot = std::min<uint32_t>(3U, std::max(slot, count));
    };
    for (const auto& kv : opp_visible_counts) {
        register_opp_known(kv.first, kv.second);
    }
    for (uint32_t code : spec.opp_revealed_codes) {
        register_opp_known(code, 1U);
    }
    for (uint32_t code : spec.state.used_hopt_codes[opp]) {
        register_opp_known(code, 1U);
    }
    for (const auto& ev : spec.public_history) {
        if (ev.actor == opp && ev.event_kind != 4 && ev.card_code != 0) {
            register_opp_known(ev.card_code, 1U);
        }
    }
    if (spec.has_belief) {
        for (const auto& kv : spec.belief.opp_known_card_counts) {
            register_opp_known(kv.first, kv.second);
        }
    }

    std::vector<uint32_t> opp_hidden_pool;
    opp_hidden_pool.reserve(std::max<size_t>(total_opp_hidden, 16));
    std::unordered_map<uint32_t, uint32_t> pool_counts = opp_visible_counts;

    // 1) Add revealed non-visible copies first (up to 3 copies total).
    for (const auto& kv : opp_known_total) {
        const uint32_t code = kv.first;
        const uint32_t vis = opp_visible_counts.count(code) ? opp_visible_counts.at(code) : 0U;
        if (kv.second > vis) {
            const uint32_t add = kv.second - vis;
            for (uint32_t k = 0; k < add && opp_hidden_pool.size() < total_opp_hidden; ++k) {
                opp_hidden_pool.push_back(code);
                ++pool_counts[code];
            }
        }
    }

    // 2) Sample handtrap staples according to BeliefEngine posterior probabilities.
    if (spec.has_belief && opp_hidden_pool.size() < total_opp_hidden) {
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        for (const auto& hb : spec.belief.handtrap_beliefs) {
            if (opp_hidden_pool.size() >= total_opp_hidden) break;
            const uint32_t code = ShadowHandtrapTagToCode(hb.archetype_tag);
            if (code == 0 || g_env.cards.find(code) == g_env.cards.end()) continue;
            const double p = std::clamp(hb.probability, 0.0, 1.0);
            if (p <= 0.05) continue;
            if (uni(rng) < p && pool_counts[code] < 3U) {
                opp_hidden_pool.push_back(code);
                ++pool_counts[code];
            }
        }
    }

    // 3) Fill remaining hidden slots with neutral main-deck vanilla monsters (zero script errors).
    size_t filler_idx = 0;
    while (opp_hidden_pool.size() < total_opp_hidden) {
        opp_hidden_pool.push_back(dummies.main_monsters[filler_idx % dummies.main_monsters.size()]);
        ++filler_idx;
    }
    if (opp_hidden_pool.size() > 1) {
        std::shuffle(opp_hidden_pool.begin(), opp_hidden_pool.end(), rng);
    }

    // Partition opponent hidden pool cleanly for facedown SZone vs MZone vs hand/removed/deck.
    auto pop_matching = [&](bool want_st) -> uint32_t {
        for (size_t i = 0; i < opp_hidden_pool.size(); ++i) {
            const auto it = g_env.cards.find(opp_hidden_pool[i]);
            if (it == g_env.cards.end()) continue;
            const bool is_st = (it->second.type & (TYPE_SPELL | TYPE_TRAP)) != 0;
            const bool is_mon = (it->second.type & TYPE_MONSTER) != 0;
            if ((want_st && is_st) || (!want_st && is_mon)) {
                const uint32_t code = opp_hidden_pool[i];
                opp_hidden_pool[i] = opp_hidden_pool.back();
                opp_hidden_pool.pop_back();
                return code;
            }
        }
        if (!opp_hidden_pool.empty()) {
            const uint32_t code = opp_hidden_pool.back();
            opp_hidden_pool.pop_back();
            return code;
        }
        return dummies.main_monsters[0];
    };

    uint64_t sm_state = static_cast<uint64_t>(det_seed) ^ 0x9E3779B97F4A7C15ULL;
    uint32_t seed_seq[SEED_COUNT]{};
    for (int i = 0; i < SEED_COUNT; i += 2) {
        const uint64_t w = SplitMix64(sm_state);
        seed_seq[i] = static_cast<uint32_t>(w & 0xFFFFFFFFULL);
        if (i + 1 < SEED_COUNT) {
            seed_seq[i + 1] = static_cast<uint32_t>((w >> 32) & 0xFFFFFFFFULL);
        }
    }

    intptr_t pd_raw = create_duel_v2(seed_seq);
    if (pd_raw == 0) {
        if (err_out) *err_out = "create_duel_failed";
        return 0;
    }
    set_player_info(pd_raw, 0, spec.state.lp[0], 0, 1);
    set_player_info(pd_raw, 1, spec.state.lp[1], 0, 1);

    duel* pd = reinterpret_cast<duel*>(pd_raw);
    field* gf = pd->game_field;
    gf->core.duel_rule = 5;

    auto sort_by_seq = [](std::vector<CardInstanceState>& vec) {
        std::sort(vec.begin(), vec.end(), [](const CardInstanceState& a, const CardInstanceState& b) {
            return a.sequence < b.sequence;
        });
    };
    sort_by_seq(my_hand);
    sort_by_seq(my_grave);
    sort_by_seq(my_removed);
    sort_by_seq(my_extra);
    sort_by_seq(opp_pub_hand);
    sort_by_seq(opp_grave);
    sort_by_seq(opp_pub_removed);

    // 1. Place known on-field cards at exact controller/location/sequence/position.
    for (const auto& c : onfield_known) {
        const uint32_t clean = c.code & 0x7FFFFFFFU;
        uint8_t pos = c.position;
        if (pos == 0) {
            pos = (c.location == LOCATION_MZONE) ? POS_FACEUP_ATTACK : POS_FACEUP;
        }
        new_card(pd_raw, clean, c.controller, c.controller, c.location, c.sequence, pos);
    }

    // 2. Place opponent facedown on-field slots from determinized pool.
    for (uint8_t seq : opp_fd_mzone_seqs) {
        const uint32_t code = pop_matching(false);
        new_card(pd_raw, code, opp, opp, LOCATION_MZONE, seq, POS_FACEDOWN_DEFENSE);
    }
    for (uint8_t seq : opp_fd_szone_seqs) {
        const uint32_t code = pop_matching(true);
        new_card(pd_raw, code, opp, opp, LOCATION_SZONE, seq, POS_FACEDOWN);
    }

    // 3. Place self non-deck zones.
    for (const auto& c : my_hand) {
        new_card(pd_raw, c.code & 0x7FFFFFFFU, me, me, LOCATION_HAND, 0,
                 c.position ? c.position : POS_FACEUP_ATTACK);
    }
    for (const auto& c : my_grave) {
        new_card(pd_raw, c.code & 0x7FFFFFFFU, me, me, LOCATION_GRAVE, 0, POS_FACEUP_ATTACK);
    }
    for (const auto& c : my_removed) {
        new_card(pd_raw, c.code & 0x7FFFFFFFU, me, me, LOCATION_REMOVED, 0,
                 c.position ? c.position : POS_FACEUP_ATTACK);
    }
    for (auto it = my_extra.rbegin(); it != my_extra.rend(); ++it) {
        const uint8_t pos = it->position ? it->position : POS_FACEDOWN_DEFENSE;
        new_card(pd_raw, it->code & 0x7FFFFFFFU, me, me, LOCATION_EXTRA, 0, pos);
    }

    // 4. Place opponent public & determinized hidden non-deck zones.
    for (const auto& c : opp_pub_hand) {
        new_card(pd_raw, c.code & 0x7FFFFFFFU, opp, opp, LOCATION_HAND, 0,
                 c.position ? c.position : POS_FACEUP_ATTACK);
    }
    for (uint32_t i = 0; i < opp_hidden_hand_count; ++i) {
        const uint32_t code = pop_matching(false);
        new_card(pd_raw, code, opp, opp, LOCATION_HAND, 0, POS_FACEDOWN);
    }
    for (const auto& c : opp_grave) {
        new_card(pd_raw, c.code & 0x7FFFFFFFU, opp, opp, LOCATION_GRAVE, 0, POS_FACEUP_ATTACK);
    }
    for (const auto& c : opp_pub_removed) {
        new_card(pd_raw, c.code & 0x7FFFFFFFU, opp, opp, LOCATION_REMOVED, 0,
                 c.position ? c.position : POS_FACEUP_ATTACK);
    }
    for (uint32_t i = 0; i < opp_fd_removed_count; ++i) {
        const uint32_t code = pop_matching(false);
        new_card(pd_raw, code, opp, opp, LOCATION_REMOVED, 0, POS_FACEDOWN);
    }
    if (!dummies.extra_monsters.empty()) {
        for (uint32_t i = 0; i < opp_extra_count; ++i) {
            new_card(pd_raw, dummies.extra_monsters[i % dummies.extra_monsters.size()],
                     opp, opp, LOCATION_EXTRA, 0, POS_FACEDOWN_DEFENSE);
        }
    }

    // 5. Place main decks (both shuffled/fair-view).
    for (auto it = self_deck.rbegin(); it != self_deck.rend(); ++it) {
        new_card(pd_raw, *it, me, me, LOCATION_DECK, 0, POS_FACEDOWN_DEFENSE);
    }
    for (uint32_t i = 0; i < opp_deck_cnt && !opp_hidden_pool.empty(); ++i) {
        const uint32_t code = opp_hidden_pool.back();
        opp_hidden_pool.pop_back();
        new_card(pd_raw, code, opp, opp, LOCATION_DECK, 0, POS_FACEDOWN_DEFENSE);
    }

    // Start shadow duel with DUEL_PSEUDO_SHUFFLE as specified for deterministic shadow simulation.
    const uint32_t shadow_duel_opt = (5U << 16) | static_cast<uint32_t>(DUEL_PSEUDO_SHUFFLE);
    start_duel(pd_raw, shadow_duel_opt);

    // Jump turn processor directly to target macro phase (no extra start draws).
    // Note: field::add_process appends to core.subunits, so clear BOTH units and subunits!
    gf->core.units.clear();
    gf->core.subunits.clear();
    const uint16_t turn_id = static_cast<uint16_t>(std::max<uint32_t>(1U, spec.state.turn_count));
    gf->infos.turn_id = turn_id;
    gf->infos.turn_player = spec.state.turn_player;
    gf->infos.turn_id_by_player[0] = static_cast<uint16_t>((turn_id + 1U) / 2U);
    gf->infos.turn_id_by_player[1] = static_cast<uint16_t>(turn_id / 2U);
    if (spec.state.turn_player == 1 && turn_id == 1) {
        gf->infos.turn_id_by_player[0] = 0;
        gf->infos.turn_id_by_player[1] = 1;
    }

    uint16_t target_step = 8; // PHASE_MAIN1 -> PROCESSOR_IDLE_COMMAND
    uint16_t target_phase = PHASE_MAIN1;
    if (spec.decision_type == DecisionType::BattleCmd) {
        target_step = 11; // PHASE_BATTLE_STEP -> PROCESSOR_BATTLE_COMMAND
        target_phase = PHASE_BATTLE_STEP;
    } else if (spec.state.phase == PHASE_MAIN2) {
        target_step = 14; // PHASE_MAIN2 -> PROCESSOR_IDLE_COMMAND
        target_phase = PHASE_MAIN2;
    }
    gf->infos.phase = target_phase;
    gf->core.phase_action = FALSE;
    gf->core.battle_phase_count[spec.player] = (target_phase == PHASE_MAIN2) ? 1U : 0U;
    gf->core.summon_count[spec.player] = std::min<uint32_t>(spec.turn_summon_count, 10U);
    gf->add_process(PROCESSOR_TURN, target_step, nullptr, nullptr, spec.state.turn_player, 0);
    pd->clear_buffer();
    return pd_raw;
}

bool AdvanceShadowToPrompt(
    intptr_t pduel,
    DecisionType target_type,
    uint8_t target_player,
    DecisionContext& out_ctx,
    std::string* err_out) {
    const uint32_t err_before = g_env.script_errors;
    std::vector<uint8_t> msg_buf(0x20000);

    for (int iter = 0; iter < 32; ++iter) {
        const uint32_t res = process(pduel);
        if (g_env.script_errors > err_before) {
            if (err_out) *err_out = "script_error";
            return false;
        }
        const int32_t len = static_cast<int32_t>(res & PROCESSOR_BUFFER_LEN);
        if (len <= 0) {
            if (res & PROCESSOR_END) {
                if (err_out) *err_out = "shadow_ended_early";
                return false;
            }
            continue;
        }
        const int32_t got = get_message(pduel, msg_buf.data());
        BufReader r(msg_buf.data(), got);
        while (r.Remaining() > 0) {
            const uint8_t msg = r.ReadU8();
            switch (msg) {
            case MSG_SELECT_IDLECMD: {
                DecisionContext ctx;
                ctx.type = DecisionType::IdleCmd;
                ctx.player = r.ReadU8();
                uint32_t id = 0;
                auto read_list = [&](const char* cat, int32_t cmd_type, bool has_desc) {
                    const uint8_t count = r.ReadU8();
                    for (uint8_t i = 0; i < count; ++i) {
                        const uint32_t code = r.ReadU32() & 0x7FFFFFFFU;
                        r.ReadU8();
                        const uint8_t loc = r.ReadU8();
                        const uint8_t seq = r.ReadU8();
                        const uint32_t desc = has_desc ? r.ReadU32() : 0U;
                        ctx.legal_actions.push_back({id++, cat, code, desc, loc, seq,
                                                     (static_cast<int32_t>(i) << 16) | cmd_type, {}, false});
                    }
                };
                read_list("summon", 0, false);
                read_list("spsummon", 1, false);
                read_list("reposition", 2, false);
                read_list("mset", 3, false);
                read_list("sset", 4, false);
                read_list("activate", 5, true);
                const uint8_t to_bp = r.ReadU8();
                const uint8_t to_ep = r.ReadU8();
                r.ReadU8();
                if (to_bp) ctx.legal_actions.push_back({id++, "to_bp", 0, 0, 0, 0, 6, {}, false});
                if (to_ep) ctx.legal_actions.push_back({id++, "to_ep", 0, 0, 0, 0, 7, {}, false});
                if (target_type == DecisionType::IdleCmd && ctx.player == target_player) {
                    out_ctx = std::move(ctx);
                    return true;
                }
                if (err_out) *err_out = "shadow_prompt_mismatch";
                return false;
            }
            case MSG_SELECT_BATTLECMD: {
                DecisionContext ctx;
                ctx.type = DecisionType::BattleCmd;
                ctx.player = r.ReadU8();
                uint32_t id = 0;
                const uint8_t act_count = r.ReadU8();
                for (uint8_t i = 0; i < act_count; ++i) {
                    const uint32_t code = r.ReadU32() & 0x7FFFFFFFU;
                    r.ReadU8();
                    const uint8_t loc = r.ReadU8();
                    const uint8_t seq = r.ReadU8();
                    const uint32_t desc = r.ReadU32();
                    ctx.legal_actions.push_back({id++, "activate", code, desc, loc, seq,
                                                 (static_cast<int32_t>(i) << 16) | 0, {}, false});
                }
                const uint8_t atk_count = r.ReadU8();
                for (uint8_t i = 0; i < atk_count; ++i) {
                    const uint32_t code = r.ReadU32() & 0x7FFFFFFFU;
                    r.ReadU8();
                    const uint8_t loc = r.ReadU8();
                    const uint8_t seq = r.ReadU8();
                    r.ReadU8();
                    ctx.legal_actions.push_back({id++, "attack", code, 0, loc, seq,
                                                 (static_cast<int32_t>(i) << 16) | 1, {}, false});
                }
                const uint8_t to_m2 = r.ReadU8();
                const uint8_t to_ep = r.ReadU8();
                if (to_m2) ctx.legal_actions.push_back({id++, "to_m2", 0, 0, 0, 0, 2, {}, false});
                if (to_ep) ctx.legal_actions.push_back({id++, "to_ep", 0, 0, 0, 0, 3, {}, false});
                if (target_type == DecisionType::BattleCmd && ctx.player == target_player) {
                    out_ctx = std::move(ctx);
                    return true;
                }
                if (err_out) *err_out = "shadow_prompt_mismatch";
                return false;
            }
            case MSG_NEW_PHASE:
                r.Skip(2);
                break;
            case MSG_NEW_TURN:
                r.Skip(1);
                break;
            case MSG_HINT:
                r.Skip(6);
                break;
            case MSG_CARD_HINT:
                r.Skip(9);
                break;
            case MSG_PLAYER_HINT:
                r.Skip(6);
                break;
            case MSG_RETRY:
                if (err_out) *err_out = "shadow_retry";
                return false;
            case MSG_WIN:
                if (err_out) *err_out = "shadow_ended_early";
                return false;
            case MSG_SELECT_CHAIN:
            case MSG_SELECT_EFFECTYN:
            case MSG_SELECT_YESNO:
            case MSG_SELECT_OPTION:
            case MSG_SELECT_CARD:
            case MSG_SELECT_TRIBUTE:
            case MSG_SELECT_POSITION:
            case MSG_SELECT_PLACE:
            case MSG_SELECT_DISFIELD:
            case MSG_SELECT_UNSELECT_CARD:
            case MSG_SORT_CARD:
            case MSG_SELECT_SUM:
            case MSG_SELECT_COUNTER:
            case MSG_ANNOUNCE_RACE:
            case MSG_ANNOUNCE_ATTRIB:
            case MSG_ANNOUNCE_CARD:
            case MSG_ANNOUNCE_NUMBER:
                if (err_out) *err_out = "shadow_prompt_mismatch";
                return false;
            default:
                // Unknown setup/info message: stop parsing this chunk safely and continue stepping.
                r.Skip(r.Remaining());
                break;
            }
        }
    }
    if (err_out) *err_out = "shadow_prompt_timeout";
    return false;
}

struct MatchedActionPair {
    uint32_t auth_idx = 0;
    uint32_t shadow_idx = 0;
};

std::vector<MatchedActionPair> MatchShadowToAuthActions(
    const std::vector<LegalAction>& auth,
    const std::vector<LegalAction>& shadow) {
    using StrictKey = std::tuple<std::string, uint32_t, uint8_t, uint8_t, uint32_t>;
    using LooseKey = std::tuple<std::string, uint32_t, uint8_t, uint32_t>;

    std::vector<bool> auth_used(auth.size(), false);
    std::vector<bool> shadow_used(shadow.size(), false);
    std::vector<MatchedActionPair> pairs;

    // Pass 1: strict match on (category, card_code, location, sequence, desc_id)
    std::map<StrictKey, std::vector<uint32_t>> shadow_strict;
    for (uint32_t j = 0; j < static_cast<uint32_t>(shadow.size()); ++j) {
        const auto& s = shadow[j];
        shadow_strict[std::make_tuple(s.category, s.card_code & 0x7FFFFFFFU, s.location, s.sequence, s.desc_id)].push_back(j);
    }
    for (uint32_t i = 0; i < static_cast<uint32_t>(auth.size()); ++i) {
        const auto& a = auth[i];
        const StrictKey key = std::make_tuple(a.category, a.card_code & 0x7FFFFFFFU, a.location, a.sequence, a.desc_id);
        auto it = shadow_strict.find(key);
        if (it == shadow_strict.end()) continue;
        for (uint32_t j : it->second) {
            if (!shadow_used[j]) {
                auth_used[i] = true;
                shadow_used[j] = true;
                pairs.push_back({i, j});
                break;
            }
        }
    }

    // Pass 2: secondary match ONLY when sequence is missing/zero AND (category, card_code, location, desc_id)
    // is strictly unique (count == 1) on BOTH sides (never force ambiguous matches).
    std::map<LooseKey, std::vector<uint32_t>> auth_loose;
    std::map<LooseKey, std::vector<uint32_t>> shadow_loose;
    for (uint32_t i = 0; i < static_cast<uint32_t>(auth.size()); ++i) {
        if (auth_used[i] || auth[i].sequence != 0) continue;
        const auto& a = auth[i];
        auth_loose[std::make_tuple(a.category, a.card_code & 0x7FFFFFFFU, a.location, a.desc_id)].push_back(i);
    }
    for (uint32_t j = 0; j < static_cast<uint32_t>(shadow.size()); ++j) {
        if (shadow_used[j]) continue;
        const auto& s = shadow[j];
        shadow_loose[std::make_tuple(s.category, s.card_code & 0x7FFFFFFFU, s.location, s.desc_id)].push_back(j);
    }
    for (const auto& kv : auth_loose) {
        if (kv.second.size() != 1) continue;
        auto sit = shadow_loose.find(kv.first);
        if (sit == shadow_loose.end() || sit->second.size() != 1) continue;
        const uint32_t i = kv.second[0];
        const uint32_t j = sit->second[0];
        if (!auth_used[i] && !shadow_used[j]) {
            auth_used[i] = true;
            shadow_used[j] = true;
            pairs.push_back({i, j});
        }
    }
    return pairs;
}

int CountZoneCards(const FullDuelState& st, uint8_t player, uint8_t loc) {
    int count = 0;
    for (const auto& c : st.field_cards) {
        if ((c.controller & 1U) == (player & 1U) && c.location == loc) {
            ++count;
        }
    }
    return count;
}

std::vector<uint32_t> CollectPublicFaceupMzoneCodes(const FullDuelState& st, uint8_t player) {
    std::vector<uint32_t> codes;
    for (const auto& c : st.field_cards) {
        if ((c.controller & 1U) != (player & 1U) || c.location != LOCATION_MZONE) {
            continue;
        }
        if (c.is_masked || (c.position & POS_FACEDOWN) != 0) {
            continue;
        }
        const uint32_t clean = c.code & 0x7FFFFFFFU;
        if (clean != 0) {
            codes.push_back(clean);
        }
    }
    std::sort(codes.begin(), codes.end());
    return codes;
}

std::vector<uint32_t> ComputeMultisetAdded(
    const std::vector<uint32_t>& target,
    const std::vector<uint32_t>& base) {
    std::vector<uint32_t> added;
    size_t i = 0;
    size_t j = 0;
    while (i < target.size() && j < base.size()) {
        if (target[i] == base[j]) {
            ++i;
            ++j;
        } else if (target[i] < base[j]) {
            added.push_back(target[i++]);
        } else {
            ++j;
        }
    }
    while (i < target.size()) {
        added.push_back(target[i++]);
    }
    return added;
}

ShadowOutcomeDiff MeasureOnePlyOutcomeDiff(
    const ShadowSnapshotSpec& spec,
    uint32_t det_seed,
    uint32_t shadow_idx,
    const CardIRDatabase* ir_db) {
    ShadowOutcomeDiff diff;
    const uint32_t err_before = g_env.script_errors;
    std::string err;
    intptr_t pd_diff = BuildShadowDuelWorld(spec, det_seed, &err);
    if (pd_diff == 0) {
        return diff;
    }

    auto cleanup = [&]() {
        if (pd_diff != 0) {
            end_duel(pd_diff);
            pd_diff = 0;
        }
    };

    DecisionContext root_ctx;
    if (!AdvanceShadowToPrompt(pd_diff, spec.decision_type, spec.player, root_ctx, &err) ||
        shadow_idx >= root_ctx.legal_actions.size()) {
        cleanup();
        return diff;
    }

    const uint8_t me = static_cast<uint8_t>(spec.player & 1U);
    const uint8_t opp = static_cast<uint8_t>(1U - me);
    const FullDuelState before = ExportFullState(pd_diff, me);
    const std::vector<uint32_t> before_my_mzone = CollectPublicFaceupMzoneCodes(before, me);
    const std::vector<uint32_t> before_opp_mzone = CollectPublicFaceupMzoneCodes(before, opp);

    const LegalAction& root_act = root_ctx.legal_actions[shadow_idx];
    if (root_act.is_bytes_response) {
        uint8_t resp_buf[512]{};
        const size_t nb = std::min(root_act.raw_responseb.size(), sizeof(resp_buf));
        if (nb > 0) std::memcpy(resp_buf, root_act.raw_responseb.data(), nb);
        set_responseb(pd_diff, resp_buf);
    } else {
        set_responsei(pd_diff, root_act.raw_responsei);
    }

    std::vector<uint8_t> msg_buf(0x20000);
    bool stopped = false;
    bool aborted = false;
    bool responded = false;
    bool attack_target_picked = false;
    uint8_t last_select_hint_player = 0xFF;
    uint32_t last_select_hint_desc = 0;
    constexpr int kMaxAutoSteps = 48;
    int auto_steps = 0;

    auto set_next_prompt = [&](const char* type_name, uint8_t next_player, int legal_count,
                               bool opp_forced_choice = false) {
        if ((next_player & 1U) != me) {
            diff.opp_chain_window = true;
            diff.next_decision_type = opp_forced_choice ? "OppForcedChoice" : "OppChain";
            diff.next_legal_count = 0;
        } else {
            // Preserve diff.opp_chain_window if we already auto-passed an opponent optional window.
            diff.next_decision_type = type_name;
            diff.next_legal_count = std::max(0, legal_count);
        }
        stopped = true;
    };

    for (int iter = 0; iter < 128 && !stopped && !aborted; ++iter) {
        responded = false;
        const uint32_t res = process(pd_diff);
        if (g_env.script_errors > err_before) {
            aborted = true;
            break;
        }
        const int32_t len = static_cast<int32_t>(res & PROCESSOR_BUFFER_LEN);
        if (len <= 0) {
            if (res & PROCESSOR_END) {
                diff.duel_ended = true;
                diff.next_decision_type = "DuelEnd";
                diff.next_legal_count = 0;
                stopped = true;
            }
            continue;
        }
        const int32_t got = get_message(pd_diff, msg_buf.data());
        BufReader r(msg_buf.data(), got);
        while (r.Remaining() > 0 && !stopped && !aborted && !responded) {
            const uint8_t msg = r.ReadU8();
            switch (msg) {
            case MSG_RETRY:
                aborted = true;
                break;
            case MSG_WIN: {
                const uint8_t w = r.ReadU8();
                r.ReadU8();
                diff.duel_ended = true;
                diff.winner = (w == 0 || w == 1) ? static_cast<int>(w) : -1;
                diff.next_decision_type = "DuelEnd";
                diff.next_legal_count = 0;
                stopped = true;
                break;
            }
            case MSG_HINT: {
                const uint8_t htype = r.ReadU8();
                const uint8_t hplayer = r.ReadU8();
                const uint32_t hdesc = r.ReadU32();
                if (htype == HINT_SELECTMSG) {
                    last_select_hint_player = hplayer;
                    last_select_hint_desc = hdesc;
                }
                break;
            }
            case MSG_PLAYER_HINT:
                r.Skip(6);
                break;
            case MSG_CARD_HINT:
                r.Skip(9);
                break;
            case MSG_NEW_TURN:
                r.Skip(1);
                break;
            case MSG_NEW_PHASE:
                r.Skip(2);
                break;
            case MSG_DRAW: {
                diff.has_random_event = true;
                r.ReadU8();
                const uint8_t cnt = r.ReadU8();
                r.Skip(4 * cnt);
                break;
            }
            case MSG_SHUFFLE_DECK:
                diff.has_random_event = true;
                r.Skip(1);
                break;
            case MSG_SWAP_GRAVE_DECK:
                r.Skip(1);
                break;
            case MSG_REVERSE_DECK:
                break;
            case MSG_DECK_TOP:
                r.Skip(6);
                break;
            case MSG_SHUFFLE_HAND:
            case MSG_SHUFFLE_EXTRA: {
                diff.has_random_event = true;
                r.ReadU8();
                const uint8_t cnt = r.ReadU8();
                r.Skip(4 * cnt);
                break;
            }
            case MSG_SHUFFLE_SET_CARD: {
                diff.has_random_event = true;
                r.ReadU8();
                const uint8_t cnt = r.ReadU8();
                r.Skip(8 * cnt);
                break;
            }
            case MSG_RANDOM_SELECTED: {
                diff.has_random_event = true;
                r.ReadU8();
                const uint8_t cnt = r.ReadU8();
                r.Skip(4 * cnt);
                break;
            }
            case MSG_TOSS_COIN:
            case MSG_TOSS_DICE: {
                diff.has_random_event = true;
                r.ReadU8();
                const uint8_t cnt = r.ReadU8();
                r.Skip(cnt);
                break;
            }
            case MSG_MISSED_EFFECT:
            case MSG_EQUIP:
            case MSG_CARD_TARGET:
            case MSG_CANCEL_TARGET:
            case MSG_ATTACK:
            case MSG_SUMMONING:
            case MSG_SPSUMMONING:
            case MSG_FLIPSUMMONING:
            case MSG_SET:
                r.Skip(8);
                break;
            case MSG_MATCH_KILL:
            case MSG_FIELD_DISABLED:
                r.Skip(4);
                break;
            case MSG_MOVE:
            case MSG_SWAP:
            case MSG_CHAINING:
                r.Skip(16);
                break;
            case MSG_POS_CHANGE:
                r.Skip(9);
                break;
            case MSG_SUMMONED:
            case MSG_SPSUMMONED:
            case MSG_FLIPSUMMONED:
            case MSG_CHAIN_END:
            case MSG_ATTACK_DISABLED:
            case MSG_DAMAGE_STEP_START:
            case MSG_DAMAGE_STEP_END:
                break;
            case MSG_CHAINED:
            case MSG_CHAIN_SOLVING:
            case MSG_CHAIN_SOLVED:
            case MSG_CHAIN_NEGATED:
            case MSG_CHAIN_DISABLED:
            case MSG_HAND_RES:
                r.Skip(1);
                break;
            case MSG_DAMAGE:
            case MSG_RECOVER:
            case MSG_LPUPDATE:
            case MSG_PAY_LPCOST:
                r.Skip(5);
                break;
            case MSG_BATTLE:
                r.Skip(26);
                break;
            case MSG_CONFIRM_DECKTOP:
            case MSG_CONFIRM_EXTRATOP: {
                r.ReadU8();
                const uint8_t cnt = r.ReadU8();
                r.Skip(7 * cnt);
                break;
            }
            case MSG_CONFIRM_CARDS: {
                r.ReadU8();
                r.ReadU8();
                const uint8_t cnt = r.ReadU8();
                r.Skip(7 * cnt);
                break;
            }
            case MSG_ADD_COUNTER:
            case MSG_REMOVE_COUNTER:
                r.Skip(7);
                break;
            case MSG_BECOME_TARGET: {
                const uint8_t cnt = r.ReadU8();
                r.Skip(4 * cnt);
                break;
            }
            case MSG_SELECT_IDLECMD: {
                const uint8_t np = r.ReadU8();
                int cnt = 0;
                for (int list_i = 0; list_i < 6; ++list_i) {
                    const uint8_t n = r.ReadU8();
                    cnt += static_cast<int>(n);
                    r.Skip(static_cast<size_t>(n) * (list_i == 5 ? 11U : 7U));
                }
                const uint8_t to_bp = r.ReadU8();
                const uint8_t to_ep = r.ReadU8();
                r.ReadU8();
                cnt += (to_bp ? 1 : 0) + (to_ep ? 1 : 0);
                set_next_prompt("IdleCmd", np, cnt);
                break;
            }
            case MSG_SELECT_BATTLECMD: {
                const uint8_t np = r.ReadU8();
                const uint8_t act_cnt = r.ReadU8();
                r.Skip(static_cast<size_t>(act_cnt) * 11U);
                const uint8_t atk_cnt = r.ReadU8();
                r.Skip(static_cast<size_t>(atk_cnt) * 8U);
                const uint8_t to_m2 = r.ReadU8();
                const uint8_t to_ep = r.ReadU8();
                const int cnt = static_cast<int>(act_cnt) + static_cast<int>(atk_cnt) +
                                (to_m2 ? 1 : 0) + (to_ep ? 1 : 0);
                set_next_prompt("BattleCmd", np, cnt);
                break;
            }
            case MSG_SELECT_CHAIN: {
                const uint8_t np = r.ReadU8();
                const uint8_t cnt = r.ReadU8();
                r.ReadU8();
                r.Skip(8);
                bool any_forced = false;
                for (uint8_t i = 0; i < cnt; ++i) {
                    r.ReadU8();
                    if (r.ReadU8() != 0) any_forced = true;
                    r.Skip(12);
                }
                if ((np & 1U) != me) {
                    if (!any_forced) {
                        diff.opp_chain_window = true;
                        if (auto_steps < kMaxAutoSteps) {
                            ++auto_steps;
                            set_responsei(pd_diff, -1);
                            responded = true;
                            break;
                        }
                        set_next_prompt("OppChain", np, 0, false);
                        break;
                    }
                    set_next_prompt("OppForcedChoice", np, 0, true);
                    break;
                }
                if (cnt == 0 && !any_forced && auto_steps < kMaxAutoSteps) {
                    ++auto_steps;
                    set_responsei(pd_diff, -1);
                    responded = true;
                    break;
                }
                set_next_prompt("SelectChain", np, static_cast<int>(cnt) + (any_forced ? 0 : 1));
                break;
            }
            case MSG_SELECT_EFFECTYN: {
                const uint8_t np = r.ReadU8();
                r.Skip(12);
                if ((np & 1U) != me) {
                    diff.opp_chain_window = true;
                    if (auto_steps < kMaxAutoSteps) {
                        ++auto_steps;
                        set_responsei(pd_diff, 0);
                        responded = true;
                        break;
                    }
                    set_next_prompt("OppChain", np, 0, false);
                    break;
                }
                set_next_prompt("SelectEffectYN", np, 2);
                break;
            }
            case MSG_SELECT_YESNO: {
                const uint8_t np = r.ReadU8();
                r.Skip(4);
                if ((np & 1U) != me) {
                    diff.opp_chain_window = true;
                    if (auto_steps < kMaxAutoSteps) {
                        ++auto_steps;
                        set_responsei(pd_diff, 0);
                        responded = true;
                        break;
                    }
                    set_next_prompt("OppChain", np, 0, false);
                    break;
                }
                set_next_prompt("SelectYesNo", np, 2);
                break;
            }
            case MSG_SELECT_OPTION: {
                const uint8_t np = r.ReadU8();
                const uint8_t cnt = r.ReadU8();
                r.Skip(static_cast<size_t>(cnt) * 4U);
                set_next_prompt("SelectOption", np, static_cast<int>(cnt), true);
                break;
            }
            case MSG_SELECT_CARD: {
                const uint8_t np = r.ReadU8();
                const uint8_t cancelable = r.ReadU8();
                const uint8_t min_sel = r.ReadU8();
                const uint8_t max_sel = r.ReadU8();
                const uint8_t cnt = r.ReadU8();
                r.Skip(static_cast<size_t>(cnt) * 8U);
                const bool is_single_attack_target =
                    (root_act.category == "attack" && !attack_target_picked &&
                     (np & 1U) == me && last_select_hint_player == me &&
                     last_select_hint_desc == 549U && min_sel == 1 && max_sel == 1 && cnt == 1);
                last_select_hint_desc = 0;
                if (is_single_attack_target && auto_steps < kMaxAutoSteps) {
                    uint8_t resp_buf[512]{};
                    resp_buf[0] = 1;
                    resp_buf[1] = 0;
                    attack_target_picked = true;
                    ++auto_steps;
                    set_responseb(pd_diff, resp_buf);
                    responded = true;
                    break;
                }
                set_next_prompt("SelectCard", np, static_cast<int>(cnt) + ((cancelable && cnt > 0) ? 1 : 0), true);
                break;
            }
            case MSG_SELECT_TRIBUTE: {
                const uint8_t np = r.ReadU8();
                const uint8_t cancelable = r.ReadU8();
                r.ReadU8();
                r.ReadU8();
                const uint8_t cnt = r.ReadU8();
                r.Skip(static_cast<size_t>(cnt) * 8U);
                set_next_prompt("SelectTribute", np, static_cast<int>(cnt) + (cancelable ? 1 : 0), true);
                break;
            }
            case MSG_SELECT_POSITION: {
                const uint8_t np = r.ReadU8();
                r.ReadU32();
                const uint8_t positions = r.ReadU8();
                int cnt = 0;
                uint8_t only_bit = POS_FACEUP_ATTACK;
                for (uint8_t bit : {uint8_t(POS_FACEUP_ATTACK), uint8_t(POS_FACEDOWN_ATTACK),
                                    uint8_t(POS_FACEUP_DEFENSE), uint8_t(POS_FACEDOWN_DEFENSE)}) {
                    if (positions & bit) {
                        only_bit = bit;
                        ++cnt;
                    }
                }
                if ((np & 1U) == me && cnt == 1 && auto_steps < kMaxAutoSteps) {
                    ++auto_steps;
                    set_responsei(pd_diff, only_bit);
                    responded = true;
                    break;
                }
                set_next_prompt("SelectPosition", np, std::max(1, cnt), true);
                break;
            }
            case MSG_SELECT_PLACE:
            case MSG_SELECT_DISFIELD: {
                const uint8_t np = r.ReadU8();
                const uint8_t count = r.ReadU8();
                const uint32_t field_mask = r.ReadU32();
                if (msg == MSG_SELECT_PLACE && (np & 1U) == me && count == 1 && auto_steps < kMaxAutoSteps) {
                    const FullDuelState snap_state = ExportFullState(pd_diff, me);
                    const auto place_acts = BuildSelectPlaceActions(me, field_mask, snap_state, false, ir_db);
                    if (!place_acts.empty() && place_acts[0].is_bytes_response && !place_acts[0].raw_responseb.empty()) {
                        uint8_t resp_buf[512]{};
                        const size_t nb = std::min(place_acts[0].raw_responseb.size(), sizeof(resp_buf));
                        std::memcpy(resp_buf, place_acts[0].raw_responseb.data(), nb);
                        ++auto_steps;
                        set_responseb(pd_diff, resp_buf);
                        responded = true;
                        break;
                    }
                }
                set_next_prompt(msg == MSG_SELECT_PLACE ? "SelectPlace" : "SelectDisfield", np, 1, true);
                break;
            }
            case MSG_SELECT_UNSELECT_CARD: {
                const uint8_t np = r.ReadU8();
                const uint8_t finishable = r.ReadU8();
                const uint8_t cancelable = r.ReadU8();
                r.ReadU8();
                r.ReadU8();
                const uint8_t sel_cnt = r.ReadU8();
                r.Skip(static_cast<size_t>(sel_cnt) * 8U);
                const uint8_t unsel_cnt = r.ReadU8();
                r.Skip(static_cast<size_t>(unsel_cnt) * 8U);
                set_next_prompt(
                    "SelectUnselectCard",
                    np,
                    static_cast<int>(sel_cnt) + ((finishable || cancelable || sel_cnt == 0) ? 1 : 0),
                    true);
                break;
            }
            case MSG_SORT_CARD: {
                const uint8_t np = r.ReadU8();
                const uint8_t cnt = r.ReadU8();
                r.Skip(static_cast<size_t>(cnt) * 7U);
                set_next_prompt("SortCard", np, 1, true);
                break;
            }
            case MSG_SELECT_COUNTER: {
                const uint8_t np = r.ReadU8();
                r.Skip(4);
                const uint8_t cnt = r.ReadU8();
                r.Skip(static_cast<size_t>(cnt) * 9U);
                set_next_prompt("SelectCounter", np, 1, true);
                break;
            }
            case MSG_SELECT_SUM: {
                r.ReadU8(); // select_mode
                const uint8_t np = r.ReadU8();
                set_next_prompt("SelectSum", np, 1, true);
                r.Skip(r.Remaining());
                break;
            }
            case MSG_ANNOUNCE_RACE:
            case MSG_ANNOUNCE_ATTRIB:
            case MSG_ANNOUNCE_CARD:
            case MSG_ANNOUNCE_NUMBER: {
                const uint8_t np = r.ReadU8();
                const char* tname = "Announce";
                if (msg == MSG_ANNOUNCE_RACE) tname = "AnnounceRace";
                else if (msg == MSG_ANNOUNCE_ATTRIB) tname = "AnnounceAttrib";
                else if (msg == MSG_ANNOUNCE_CARD) tname = "AnnounceCard";
                else if (msg == MSG_ANNOUNCE_NUMBER) tname = "AnnounceNumber";
                set_next_prompt(tname, np, 1, true);
                r.Skip(r.Remaining());
                break;
            }
            default:
                // Unknown non-decision message chunk: stop parsing this chunk safely and keep stepping.
                r.Skip(r.Remaining());
                break;
            }
        }
    }

    if (!aborted && stopped) {
        const FullDuelState after = ExportFullState(pd_diff, me);
        const std::vector<uint32_t> after_my_mzone = CollectPublicFaceupMzoneCodes(after, me);
        const std::vector<uint32_t> after_opp_mzone = CollectPublicFaceupMzoneCodes(after, opp);

        diff.lp_delta_me = after.lp[me] - before.lp[me];
        diff.lp_delta_opp = after.lp[opp] - before.lp[opp];
        diff.my_mzone_delta = CountZoneCards(after, me, LOCATION_MZONE) - CountZoneCards(before, me, LOCATION_MZONE);
        diff.opp_mzone_delta = CountZoneCards(after, opp, LOCATION_MZONE) - CountZoneCards(before, opp, LOCATION_MZONE);
        diff.my_szone_delta = CountZoneCards(after, me, LOCATION_SZONE) - CountZoneCards(before, me, LOCATION_SZONE);
        diff.opp_szone_delta = CountZoneCards(after, opp, LOCATION_SZONE) - CountZoneCards(before, opp, LOCATION_SZONE);
        diff.my_hand_delta = CountZoneCards(after, me, LOCATION_HAND) - CountZoneCards(before, me, LOCATION_HAND);
        diff.my_grave_delta = CountZoneCards(after, me, LOCATION_GRAVE) - CountZoneCards(before, me, LOCATION_GRAVE);
        diff.opp_grave_delta = CountZoneCards(after, opp, LOCATION_GRAVE) - CountZoneCards(before, opp, LOCATION_GRAVE);
        diff.my_mzone_added = ComputeMultisetAdded(after_my_mzone, before_my_mzone);
        diff.opp_mzone_removed = ComputeMultisetAdded(before_opp_mzone, after_opp_mzone);
        diff.has_outcome_diff = true;
    }

    cleanup();
    return diff;
}

ShadowComboRollout MeasureMultiStepComboRollout(
    const ShadowSnapshotSpec& spec,
    uint32_t det_seed,
    uint32_t shadow_idx,
    const IPolicyValueEvaluator* evaluator,
    const CardIRDatabase* ir_db,
    double branch_max_ms) {
    ShadowComboRollout out;
    const uint32_t err_before = g_env.script_errors;
    const auto t_start = std::chrono::steady_clock::now();
    std::string err;
    intptr_t pd = BuildShadowDuelWorld(spec, det_seed, &err);
    if (pd == 0) {
        return out;
    }
    auto cleanup = [&]() {
        if (pd != 0) {
            end_duel(pd);
            pd = 0;
        }
    };

    DecisionContext root_ctx;
    if (!AdvanceShadowToPrompt(pd, spec.decision_type, spec.player, root_ctx, &err) ||
        shadow_idx >= root_ctx.legal_actions.size()) {
        cleanup();
        return out;
    }

    const uint8_t me = static_cast<uint8_t>(spec.player & 1U);
    const uint8_t opp = static_cast<uint8_t>(1U - me);
    const FullDuelState before = ExportFullState(pd, me);

    const LegalAction& root_act = root_ctx.legal_actions[shadow_idx];
    if (root_act.is_bytes_response) {
        uint8_t resp_buf[512]{};
        const size_t nb = std::min(root_act.raw_responseb.size(), sizeof(resp_buf));
        if (nb > 0) std::memcpy(resp_buf, root_act.raw_responseb.data(), nb);
        set_responseb(pd, resp_buf);
    } else {
        set_responsei(pd, root_act.raw_responsei);
    }

    ComboRolloutController ctrl;
    ctrl.me = me;
    ctrl.max_steps = 20;
    ctrl.branch_max_ms = std::clamp(branch_max_ms, 20.0, 180.0);
    ctrl.start_time = t_start;

    DuelConfig sim_cfg;
    sim_cfg.cdb_path = spec.cdb_path;
    sim_cfg.overlay_cdbs = spec.overlay_cdbs;
    sim_cfg.script_dir = spec.script_dir;
    sim_cfg.extra_script_dir = spec.extra_script_dir;
    sim_cfg.extra_script_dirs = spec.extra_script_dirs;
    sim_cfg.record_actions = false;
    sim_cfg.fast_rollout_mode = true;
    sim_cfg.eval_belief = false;
    sim_cfg.max_turns = spec.state.turn_count + 2U;
    sim_cfg.max_decisions = 80U;

    ComboNoopOppAgent opp_agent;
    DuelResult r;
    if (evaluator && evaluator->IsLoaded()) {
        std::shared_ptr<const IPolicyValueEvaluator> eval_view(evaluator, [](const IPolicyValueEvaluator*) {});
        OnnxPolicyValueAgent self_onnx(eval_view, ir_db, 0.0f, det_seed ^ 0x44444444U, false);
        if (me == 0) {
            r = DriveDuelLoop(pd, sim_cfg, self_onnx, opp_agent, ir_db, nullptr, false, me, det_seed,
                              0, false, false, 0, 0, 0, nullptr, &ctrl);
        } else {
            r = DriveDuelLoop(pd, sim_cfg, opp_agent, self_onnx, ir_db, nullptr, false, me, det_seed,
                              0, false, false, 0, 0, 0, nullptr, &ctrl);
        }
    } else {
        IRHeuristicAgent self_heur(ir_db, det_seed ^ 0x33333333U);
        if (me == 0) {
            r = DriveDuelLoop(pd, sim_cfg, self_heur, opp_agent, ir_db, nullptr, false, me, det_seed,
                              0, false, false, 0, 0, 0, nullptr, &ctrl);
        } else {
            r = DriveDuelLoop(pd, sim_cfg, opp_agent, self_heur, ir_db, nullptr, false, me, det_seed,
                              0, false, false, 0, 0, 0, nullptr, &ctrl);
        }
    }

    const bool had_error = (r.retry_count > 0 || g_env.script_errors > err_before);
    g_env.script_errors = err_before;
    if (had_error) {
        cleanup();
        return out;
    }

    FullDuelState after;
    DecisionContext eval_ctx;
    bool has_eval_ctx = false;
    if (ctrl.has_final_ctx) {
        after = ctrl.final_ctx.state;
        eval_ctx = ctrl.final_ctx;
        eval_ctx.public_history = &ctrl.final_history;
        eval_ctx.belief = spec.has_belief ? &spec.belief : nullptr;
        has_eval_ctx = true;
    } else {
        after = ExportFullState(pd, me);
        eval_ctx.type = DecisionType::IdleCmd;
        eval_ctx.player = me;
        eval_ctx.turn_summon_count = spec.turn_summon_count;
        eval_ctx.state = after;
        eval_ctx.public_history = &spec.public_history;
        eval_ctx.belief = spec.has_belief ? &spec.belief : nullptr;
        has_eval_ctx = true;
    }
    cleanup();

    if (CheckFogOfWar(after) != 0) {
        return out;
    }

    out.steps_taken = ctrl.steps_taken;
    out.step_trace = std::move(ctrl.step_trace);
    if (ctrl.stopped) {
        out.stop_reason = ctrl.stop_reason;
    } else if (r.winner != -1) {
        out.stop_reason = "duel_end";
    } else {
        const double elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count();
        out.stop_reason = (elapsed >= ctrl.branch_max_ms) ? "time_budget" : "max_steps";
    }

    int total_atk = 0;
    for (const auto& c : after.field_cards) {
        if ((c.controller & 1U) != me || c.location != LOCATION_MZONE) continue;
        if (c.is_masked || (c.position & POS_FACEDOWN) != 0) continue;
        const uint32_t clean = c.code & 0x7FFFFFFFU;
        if (clean != 0) {
            out.final_my_mzone.push_back(clean);
        }
        if (c.attack > 0) {
            total_atk += static_cast<int>(c.attack);
        }
    }
    out.final_my_total_atk = total_atk;
    out.final_my_szone_count = CountZoneCards(after, me, LOCATION_SZONE);
    out.final_my_hand_count = CountZoneCards(after, me, LOCATION_HAND);
    out.final_my_grave_count = CountZoneCards(after, me, LOCATION_GRAVE);
    out.lp_delta_me = after.lp[me] - before.lp[me];
    out.lp_delta_opp = after.lp[opp] - before.lp[opp];

    if (r.winner == static_cast<int>(me)) {
        out.final_eval_win_prob = 1.0f;
    } else if (r.winner != -1) {
        out.final_eval_win_prob = 0.0f;
    } else if (evaluator && evaluator->IsLoaded() && has_eval_ctx) {
        TensorEncoder enc(ir_db);
        const TensorObservation leaf_obs = enc.Encode(eval_ctx, eval_ctx.belief);
        const OnnxEvalResult leaf_ev = evaluator->Evaluate(leaf_obs);
        if (std::isfinite(leaf_ev.value)) {
            out.final_eval_win_prob = static_cast<float>(
                std::clamp(0.5 * (static_cast<double>(leaf_ev.value) + 1.0), 0.0, 1.0));
        }
    }

    out.has_combo_rollout = true;
    return out;
}

} // namespace

ShadowLookaheadResult EvaluateShadowLookahead(
    const ShadowSnapshotSpec& spec,
    const IPolicyValueEvaluator* evaluator,
    const CardIRDatabase* ir_db,
    const std::vector<float>* root_logits_opt,
    float root_value_opt,
    bool has_root_eval) {
    ShadowLookaheadResult out;
    const auto t0 = std::chrono::steady_clock::now();
    // Protect global script error counters from sandbox lookahead pollution.
    const uint32_t saved_script_errors = g_env.script_errors;
    const bool saved_capture_errors = g_env.capture_errors;
    const size_t saved_captured_size = g_env.captured_errors.size();
    struct ScriptErrorGuard {
        uint32_t saved_err;
        bool saved_cap;
        size_t saved_sz;
        ~ScriptErrorGuard() {
            g_env.script_errors = saved_err;
            g_env.capture_errors = saved_cap;
            if (g_env.captured_errors.size() > saved_sz) {
                g_env.captured_errors.resize(saved_sz);
            }
        }
    } err_guard{saved_script_errors, saved_capture_errors, saved_captured_size};
    g_env.capture_errors = false;
    auto finish = [&](const std::string& reason) -> ShadowLookaheadResult {
        const auto t1 = std::chrono::steady_clock::now();
        out.shadow_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out.fallback_reason = reason;
        return out;
    };

    try {
        const uint32_t eff_k = std::clamp<uint32_t>(spec.shadow_k, 1U, 16U);
        const double eff_max_ms = std::clamp(spec.shadow_max_ms, 50.0, 2000.0);
        out.shadow_k = eff_k;

        const std::string pre_err = ValidateShadowSpecStatic(spec);
        if (!pre_err.empty()) {
            return finish(pre_err);
        }
        if (!evaluator || !evaluator->IsLoaded()) {
            return finish("no_evaluator");
        }
        if (!EnsureEnvLoaded(spec.cdb_path, spec.script_dir, spec.extra_script_dir, spec.overlay_cdbs, spec.extra_script_dirs)) {
            return finish("cdb_load_failed");
        }
        set_card_reader(CardReaderCallback);
        set_script_reader(ScriptReaderCallback);
        set_message_handler(MessageHandlerCallback);

        // Probe world 0 to verify snapshot reconstruction and authoritative legal action intersection.
        const uint32_t seed0 = spec.seed ^ 0x9E3779B9U;
        std::string w0_err;
        intptr_t pd0 = BuildShadowDuelWorld(spec, seed0, &w0_err);
        if (pd0 == 0) {
            return finish(w0_err.empty() ? "world_build_failed" : w0_err);
        }
        DecisionContext shadow_ctx0;
        const bool ok0 = AdvanceShadowToPrompt(pd0, spec.decision_type, spec.player, shadow_ctx0, &w0_err);
        end_duel(pd0);
        pd0 = 0;
        if (!ok0) {
            return finish(w0_err.empty() ? "shadow_advance_failed" : w0_err);
        }

        const std::vector<MatchedActionPair> base_matches =
            MatchShadowToAuthActions(spec.legal_actions, shadow_ctx0.legal_actions);
        out.shadow_intersect_count = static_cast<uint32_t>(base_matches.size());
        if (base_matches.size() < 2) {
            return finish("insufficient_intersect");
        }

        // Obtain root logits/value from authoritative observation (reuse if caller passed them).
        TensorEncoder encoder(ir_db);
        std::vector<float> root_logits;
        float root_value = 0.0f;
        if (has_root_eval && root_logits_opt && root_logits_opt->size() == spec.legal_actions.size()) {
            root_logits = *root_logits_opt;
            root_value = std::isfinite(root_value_opt) ? std::clamp(root_value_opt, -1.0f, 1.0f) : 0.0f;
        } else {
            DecisionContext auth_ctx;
            auth_ctx.type = spec.decision_type;
            auth_ctx.player = spec.player;
            auth_ctx.turn_summon_count = spec.turn_summon_count;
            auth_ctx.state = spec.state;
            auth_ctx.legal_actions = spec.legal_actions;
            auth_ctx.public_history = &spec.public_history;
            auth_ctx.belief = spec.has_belief ? &spec.belief : nullptr;
            const TensorObservation root_obs = encoder.Encode(auth_ctx, auth_ctx.belief);
            const OnnxEvalResult root_ev = evaluator->Evaluate(root_obs);
            root_value = std::isfinite(root_ev.value) ? std::clamp(root_ev.value, -1.0f, 1.0f) : 0.0f;
            if (root_ev.logits.size() != spec.legal_actions.size()) {
                return finish("root_eval_mismatch");
            }
            root_logits = root_ev.logits;
        }

        out.root_value = root_value;
        out.root_win_prob = std::clamp(0.5 * (static_cast<double>(root_value) + 1.0), 0.0, 1.0);

        // Sort intersected candidates by prior logit descending and cap pool size.
        std::vector<MatchedActionPair> pool = base_matches;
        std::stable_sort(pool.begin(), pool.end(), [&](const MatchedActionPair& a, const MatchedActionPair& b) {
            const float la = std::isfinite(root_logits[a.auth_idx]) ? root_logits[a.auth_idx] : -1e9f;
            const float lb = std::isfinite(root_logits[b.auth_idx]) ? root_logits[b.auth_idx] : -1e9f;
            return la > lb;
        });
        const size_t max_pool = std::max<size_t>(2U, std::min<size_t>(pool.size(), std::max<uint32_t>(2U, spec.gumbel_max_considered)));
        pool.resize(max_pool);

        double max_logit = -1e30;
        for (const auto& mp : pool) {
            const float lv = std::isfinite(root_logits[mp.auth_idx]) ? root_logits[mp.auth_idx] : -1e9f;
            max_logit = std::max(max_logit, static_cast<double>(lv));
        }
        std::vector<double> priors(max_pool, 0.0);
        double prior_sum = 0.0;
        for (size_t i = 0; i < max_pool; ++i) {
            const float lv = std::isfinite(root_logits[pool[i].auth_idx]) ? root_logits[pool[i].auth_idx] : -1e9f;
            priors[i] = std::exp(std::clamp(static_cast<double>(lv) - max_logit, -20.0, 20.0));
            prior_sum += priors[i];
        }
        for (size_t i = 0; i < max_pool; ++i) {
            priors[i] = (prior_sum > 0.0) ? (priors[i] / prior_sum) : (1.0 / static_cast<double>(max_pool));
        }

        // Map auth_idx -> slot in pool
        std::vector<double> q_sum(max_pool, 0.0);
        std::vector<uint32_t> visits(max_pool, 0U);
        std::vector<ShadowOutcomeDiff> outcome_diffs(max_pool);

        // For Gumbel root mode: draw deterministic Gumbel scores once per call for Sequential Halving focus.
        const bool use_gumbel = (spec.root_search_mode == "gumbel");
        std::vector<size_t> eval_order(max_pool);
        std::iota(eval_order.begin(), eval_order.end(), 0U);
        std::vector<double> gumbel_noise(max_pool, 0.0);
        if (use_gumbel) {
            std::mt19937 grng(spec.seed ^ 0x6A09E667U);
            std::uniform_real_distribution<double> u01(1e-6, 1.0 - 1e-6);
            for (size_t i = 0; i < max_pool; ++i) {
                gumbel_noise[i] = -std::log(-std::log(u01(grng)));
            }
            std::stable_sort(eval_order.begin(), eval_order.end(), [&](size_t a, size_t b) {
                const double sa = gumbel_noise[a] + std::log(std::max(priors[a], 1e-12));
                const double sb = gumbel_noise[b] + std::log(std::max(priors[b], 1e-12));
                return sa > sb;
            });
        }

        // Wrap non-owning evaluator pointer into a non-deleting shared_ptr for OnnxPolicyValueAgent rollouts.
        std::shared_ptr<const IPolicyValueEvaluator> eval_view(evaluator, [](const IPolicyValueEvaluator*) {});

        DuelConfig sim_cfg;
        sim_cfg.cdb_path = spec.cdb_path;
        sim_cfg.overlay_cdbs = spec.overlay_cdbs;
        sim_cfg.script_dir = spec.script_dir;
        sim_cfg.extra_script_dir = spec.extra_script_dir;
        sim_cfg.extra_script_dirs = spec.extra_script_dirs;
        sim_cfg.record_actions = false;
        sim_cfg.fast_rollout_mode = true;
        sim_cfg.eval_belief = false;
        sim_cfg.max_turns = spec.state.turn_count + 4U;
        sim_cfg.max_decisions = std::max<uint32_t>(4U, spec.lookahead_steps + spec.quiescent_extra_steps + 6U);

        const uint32_t look_steps = std::max<uint32_t>(1U, spec.lookahead_steps);
        const uint32_t q_extra = spec.quiescent_extra_steps;

        auto elapsed_ms = [&]() -> double {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };

        const bool do_combo_rollout = (spec.decision_type == DecisionType::IdleCmd);
        const double combo_reserve_ms = do_combo_rollout
                                            ? std::clamp(eff_max_ms * 0.58, 120.0, 540.0)
                                            : 0.0;
        const double world_budget_ms = std::max(40.0, eff_max_ms - combo_reserve_ms);

        uint32_t total_sims = 0;
        for (uint32_t k = 0; k < eff_k; ++k) {
            if (k > 0 && elapsed_ms() >= world_budget_ms) {
                break;
            }
            const uint32_t det_seed_k = spec.seed ^ (0x9E3779B9U + k * 2654435761U);

            // Build world k once to get exact per-world intersection (handles world-dependent prompts).
            std::string wk_err;
            DecisionContext sctx_k;
            intptr_t probe_k = BuildShadowDuelWorld(spec, det_seed_k, &wk_err);
            if (probe_k == 0) {
                continue;
            }
            const bool probe_ok = AdvanceShadowToPrompt(probe_k, spec.decision_type, spec.player, sctx_k, &wk_err);
            end_duel(probe_k);
            if (!probe_ok) {
                continue;
            }
            const std::vector<MatchedActionPair> matches_k = MatchShadowToAuthActions(spec.legal_actions, sctx_k.legal_actions);
            std::unordered_map<uint32_t, uint32_t> auth_to_shadow_k;
            for (const auto& mp : matches_k) {
                auth_to_shadow_k[mp.auth_idx] = mp.shadow_idx;
            }

            // In Gumbel mode on later worlds, halve down to top scoring survivors.
            std::vector<size_t> world_order = eval_order;
            if (use_gumbel && k > 0 && world_order.size() > 2) {
                const size_t keep = std::max<size_t>(2U, (world_order.size() + 1U) / 2U);
                std::stable_sort(world_order.begin(), world_order.end(), [&](size_t a, size_t b) {
                    const double qa = visits[a] > 0 ? (q_sum[a] / static_cast<double>(visits[a])) : out.root_win_prob;
                    const double qb = visits[b] > 0 ? (q_sum[b] / static_cast<double>(visits[b])) : out.root_win_prob;
                    const double sa = gumbel_noise[a] + std::log(std::max(priors[a], 1e-12)) +
                                      static_cast<double>(spec.gumbel_c_scale) * (qa - 0.5) * 4.0;
                    const double sb = gumbel_noise[b] + std::log(std::max(priors[b], 1e-12)) +
                                      static_cast<double>(spec.gumbel_c_scale) * (qb - 0.5) * 4.0;
                    return sa > sb;
                });
                world_order.resize(keep);
            }

            uint32_t sims_in_world = 0;
            for (size_t slot : world_order) {
                if (total_sims > 0 && elapsed_ms() >= world_budget_ms * 0.96) {
                    break;
                }
                const uint32_t auth_i = pool[slot].auth_idx;
                auto sit = auth_to_shadow_k.find(auth_i);
                if (sit == auth_to_shadow_k.end()) {
                    continue;
                }
                const uint32_t shadow_i = sit->second;
                if (shadow_i >= sctx_k.legal_actions.size()) {
                    continue;
                }

                const uint32_t sim_err_before = g_env.script_errors;
                if (!outcome_diffs[slot].has_outcome_diff) {
                    ShadowOutcomeDiff measured = MeasureOnePlyOutcomeDiff(spec, det_seed_k, shadow_i, ir_db);
                    if (measured.has_outcome_diff && g_env.script_errors == sim_err_before) {
                        outcome_diffs[slot] = std::move(measured);
                    }
                    g_env.script_errors = sim_err_before;
                }
                std::string sim_err;
                intptr_t pd_sim = BuildShadowDuelWorld(spec, det_seed_k, &sim_err);
                if (pd_sim == 0) {
                    continue;
                }
                DecisionContext sim_root;
                if (!AdvanceShadowToPrompt(pd_sim, spec.decision_type, spec.player, sim_root, &sim_err) ||
                    shadow_i >= sim_root.legal_actions.size()) {
                    end_duel(pd_sim);
                    continue;
                }

                // Force root action directly in the determinized shadow world.
                const LegalAction& root_act = sim_root.legal_actions[shadow_i];
                if (root_act.is_bytes_response) {
                    uint8_t resp_buf[512]{};
                    const size_t nb = std::min(root_act.raw_responseb.size(), sizeof(resp_buf));
                    if (nb > 0) std::memcpy(resp_buf, root_act.raw_responseb.data(), nb);
                    set_responseb(pd_sim, resp_buf);
                } else {
                    set_responsei(pd_sim, root_act.raw_responsei);
                }

                OnnxPolicyValueAgent sim_p0(eval_view, ir_db, 0.0f, det_seed_k ^ 0x11111111U, false);
                OnnxPolicyValueAgent sim_p1(eval_view, ir_db, 0.0f, det_seed_k ^ 0x22222222U, false);

                const DuelResult r = DriveDuelLoop(
                    pd_sim,
                    sim_cfg,
                    sim_p0,
                    sim_p1,
                    ir_db,
                    nullptr,
                    false,
                    spec.player,
                    det_seed_k,
                    0,
                    false,
                    false,
                    look_steps,
                    q_extra,
                    0U,
                    nullptr);
                end_duel(pd_sim);

                if (r.retry_count > 0 || g_env.script_errors > sim_err_before) {
                    continue;
                }

                double leaf_val = out.root_win_prob;
                if (r.winner == static_cast<int>(spec.player)) {
                    leaf_val = 1.0;
                } else if (r.winner != -1) {
                    leaf_val = 0.0;
                } else if (r.has_sample_context) {
                    DecisionContext leaf_ctx = r.sample_context;
                    leaf_ctx.public_history = &r.sample_history;
                    leaf_ctx.belief = spec.has_belief ? &spec.belief : nullptr;
                    const TensorObservation leaf_obs = encoder.Encode(leaf_ctx, leaf_ctx.belief);
                    const OnnxEvalResult leaf_ev = evaluator->Evaluate(leaf_obs);
                    if (std::isfinite(leaf_ev.value)) {
                        leaf_val = std::clamp(0.5 * (static_cast<double>(leaf_ev.value) + 1.0), 0.0, 1.0);
                    }
                }

                q_sum[slot] += leaf_val;
                ++visits[slot];
                ++total_sims;
                ++sims_in_world;
            }
            if (sims_in_world > 0) {
                ++out.shadow_worlds_run;
            }
        }

        if (total_sims == 0 || out.shadow_worlds_run == 0) {
            return finish("no_world_evaluated");
        }

        out.auth_q_values.assign(spec.legal_actions.size(), out.root_win_prob);
        out.auth_visits.assign(spec.legal_actions.size(), 0U);
        out.candidates.reserve(max_pool);

        for (size_t i = 0; i < max_pool; ++i) {
            const uint32_t auth_i = pool[i].auth_idx;
            const double mean_q = (visits[i] > 0) ? (q_sum[i] / static_cast<double>(visits[i])) : out.root_win_prob;
            out.auth_q_values[auth_i] = mean_q;
            out.auth_visits[auth_i] = visits[i];
            ShadowLookaheadCandidate cand;
            cand.auth_action_index = auth_i;
            cand.auth_action_id = spec.legal_actions[auth_i].action_id;
            cand.shadow_action_index = pool[i].shadow_idx;
            cand.prior = priors[i];
            cand.q_value = mean_q;
            cand.visits = visits[i];
            cand.outcome_diff = outcome_diffs[i];
            out.candidates.push_back(cand);
        }

        // Rank candidates by aggregated Q across determinized worlds (with prior tie-break).
        std::stable_sort(out.candidates.begin(), out.candidates.end(),
                         [&](const ShadowLookaheadCandidate& a, const ShadowLookaheadCandidate& b) {
            const bool va = a.visits > 0;
            const bool vb = b.visits > 0;
            if (va != vb) return va > vb;
            const double sa = a.q_value + 1e-4 * a.prior;
            const double sb = b.q_value + 1e-4 * b.prior;
            if (sa != sb) return sa > sb;
            if (a.visits != b.visits) return a.visits > b.visits;
            return a.prior > b.prior;
        });

        // M20 Phase 2A: multi-step combo rollout on top-3 non-phase-switch proactive IdleCmd candidates.
        if (do_combo_rollout) {
            const uint32_t max_combo_branches = std::min<uint32_t>(3U, eff_k);
            uint32_t combo_ran = 0;
            for (auto& cand : out.candidates) {
                if (combo_ran >= max_combo_branches) {
                    break;
                }
                if (cand.auth_action_index >= spec.legal_actions.size()) {
                    continue;
                }
                const std::string& cat = spec.legal_actions[cand.auth_action_index].category;
                if (cat == "to_ep" || cat == "to_bp") {
                    continue;
                }
                const double remaining_ms = eff_max_ms - elapsed_ms();
                if (combo_ran > 0 && remaining_ms < 25.0) {
                    break;
                }
                const double branch_ms = std::clamp(
                    (remaining_ms > 25.0) ? remaining_ms : 120.0, 25.0, 180.0);
                ShadowComboRollout cr = MeasureMultiStepComboRollout(
                    spec, seed0, cand.shadow_action_index, evaluator, ir_db, branch_ms);
                if (cr.has_combo_rollout) {
                    cand.combo_rollout = std::move(cr);
                }
                ++combo_ran;
            }
        }

        out.recommended_auth_index = out.candidates[0].auth_action_index;
        out.recommended_action_id = out.candidates[0].auth_action_id;
        out.shadow_used = true;
        return finish("");
    } catch (const std::exception& e) {
        return finish(std::string("exception:") + e.what());
    } catch (...) {
        return finish("unknown_exception");
    }
}

} // namespace ygo_ai
