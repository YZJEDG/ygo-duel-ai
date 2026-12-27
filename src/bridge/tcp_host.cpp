#include "bridge/tcp_host.h"

#include "belief/belief_engine.h"
#include "bridge/duel_runner.h"
#include "bridge/random_agent.h"
#include "bridge/state_exporter.h"
#include "decision/ir_heuristic_agent.h"
#include "decision/onnx_pv_agent.h"

#include "card_data.h"
#include "common.h"
#include "ocgapi.h"

#include <nlohmann/json.hpp>
#include <sqlite3.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using SocketHandle = SOCKET;
constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
inline int CloseSocketHandle(SocketHandle s) { return closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
using SocketHandle = int;
constexpr SocketHandle kInvalidSocket = -1;
inline int CloseSocketHandle(SocketHandle s) { return close(s); }
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ygo_ai {
namespace {

// YGOPro TCP framing IDs (clean-room definitions matching standard wire protocol)
constexpr uint8_t kCtosResponse = 0x01;
constexpr uint8_t kCtosUpdateDeck = 0x02;
constexpr uint8_t kCtosHandResult = 0x03;
constexpr uint8_t kCtosTpResult = 0x04;
constexpr uint8_t kCtosPlayerInfo = 0x10;
constexpr uint8_t kCtosJoinGame = 0x12;
constexpr uint8_t kCtosLeaveGame = 0x13;
constexpr uint8_t kCtosSurrender = 0x14;
constexpr uint8_t kCtosTimeConfirm = 0x15;
constexpr uint8_t kCtosChat = 0x16;
constexpr uint8_t kCtosHsToDuelist = 0x20;
constexpr uint8_t kCtosHsReady = 0x22;
constexpr uint8_t kCtosHsNotReady = 0x23;
constexpr uint8_t kCtosHsToObserver = 0x24;
constexpr uint8_t kCtosHsStart = 0x25;

constexpr uint8_t kStocGameMsg = 0x01;
constexpr uint8_t kStocErrorMsg = 0x02;
constexpr uint8_t kStocSelectHand = 0x03;
constexpr uint8_t kStocSelectTp = 0x04;
constexpr uint8_t kStocHandResult = 0x05;
constexpr uint8_t kStocTpResult = 0x06;
constexpr uint8_t kStocChangeSide = 0x07;
constexpr uint8_t kStocWaitingSide = 0x08;
constexpr uint8_t kStocDeckCount = 0x09;
constexpr uint8_t kStocJoinGame = 0x12;
constexpr uint8_t kStocTypeChange = 0x13;
constexpr uint8_t kStocDuelStart = 0x15;
constexpr uint8_t kStocReplay = 0x16;
constexpr uint8_t kStocDuelEnd = 0x17;
constexpr uint8_t kStocTimeLimit = 0x18;
constexpr uint8_t kStocChat = 0x19;
constexpr uint8_t kStocHsPlayerEnter = 0x20;
constexpr uint8_t kStocHsPlayerChange = 0x21;
constexpr uint8_t kStocHsWatchChange = 0x22;

constexpr uint8_t kPlayerChangeObserve = 0x08;
constexpr uint8_t kPlayerChangeReady = 0x09;
constexpr uint8_t kPlayerChangeNotReady = 0x0A;
constexpr uint8_t kPlayerChangeLeave = 0x0B;

constexpr uint8_t kErrMsgJoinError = 1;
constexpr uint8_t kErrMsgVerError = 4;
constexpr uint8_t kMsgWaitingId = 3;
constexpr uint8_t kMsgStartId = 4;
constexpr uint8_t kMsgUpdateDataId = 6;
constexpr uint8_t kMsgTagSwapId = 161;
constexpr uint32_t kUpdateDataQueryFlags =
    QUERY_CODE | QUERY_POSITION | QUERY_ALIAS | QUERY_TYPE |
    QUERY_LEVEL | QUERY_RANK | QUERY_ATTRIBUTE | QUERY_RACE |
    QUERY_ATTACK | QUERY_DEFENSE | QUERY_BASE_ATTACK | QUERY_BASE_DEFENSE |
    QUERY_REASON | QUERY_EQUIP_CARD | QUERY_TARGET_CARD | QUERY_OVERLAY_CARD |
    QUERY_COUNTERS | QUERY_OWNER | QUERY_STATUS | QUERY_LSCALE |
    QUERY_RSCALE | QUERY_LINK;

struct HostCoreEnv {
    std::unordered_map<uint32_t, card_data> cards;
    std::unordered_map<std::string, std::vector<uint8_t>> script_cache;
    std::mutex script_mutex;
    std::mutex io_mutex;
    std::string script_dir;
    std::string extra_script_dir;
    std::vector<std::string> extra_script_dirs;
    std::atomic<uint32_t> script_errors{0};
    std::string loaded_cdb;
    std::vector<std::string> loaded_overlay_cdbs;
};

HostCoreEnv g_host_env;

uint32_t HostCardReader(uint32_t code, card_data* data) {
    if (!data) {
        return 0;
    }
    auto it = g_host_env.cards.find(code);
    if (it == g_host_env.cards.end()) {
        data->clear();
        return 0;
    }
    *data = it->second;
    return 0;
}

uint8_t* HostScriptReader(const char* script_name, int* len) {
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
    std::lock_guard<std::mutex> lock(g_host_env.script_mutex);
    auto it = g_host_env.script_cache.find(rel);
    if (it != g_host_env.script_cache.end()) {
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
    for (const auto& dir : g_host_env.extra_script_dirs) {
        if (try_read(dir, buf)) {
            found = true;
            break;
        }
    }
    if (!found && try_read(g_host_env.extra_script_dir, buf)) {
        found = true;
    }
    if (!found && try_read(g_host_env.script_dir, buf)) {
        found = true;
    }
    if (!found) {
        g_host_env.script_cache.emplace(rel, std::vector<uint8_t>{});
        *len = 0;
        return nullptr;
    }
    auto [ins_it, _] = g_host_env.script_cache.emplace(rel, std::move(buf));
    *len = static_cast<int>(ins_it->second.size());
    return ins_it->second.data();
}

uint32_t HostMessageHandler(intptr_t pduel, uint32_t msg_type) {
    (void)msg_type;
    char msg_buf[1024]{};
    get_log_message(pduel, msg_buf);
    std::lock_guard<std::mutex> lock(g_host_env.io_mutex);
    ++g_host_env.script_errors;
    std::cerr << "[tcp_host ocgcore] " << msg_buf << "\n";
    return 0;
}

bool LoadSingleHostCdbReadonly(const std::string& path, std::unordered_map<uint32_t, card_data>& out_cards) {
    sqlite3* db = nullptr;
    if (sqlite3_open_v2(path.c_str(), &db, SQLITE_OPEN_READONLY, nullptr) != SQLITE_OK) {
        if (db) sqlite3_close(db);
        return false;
    }
    const char* sql = "SELECT id, ot, alias, setcode, type, atk, def, level, race, attribute FROM datas;";
    sqlite3_stmt* stmt = nullptr;
    bool ok = false;
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) == SQLITE_OK) {
        ok = true;
        while (sqlite3_step(stmt) == SQLITE_ROW) {
            card_data cd;
            cd.code = static_cast<uint32_t>(sqlite3_column_int64(stmt, 0));
            cd.alias = static_cast<uint32_t>(sqlite3_column_int64(stmt, 2));
            const uint64_t sc = static_cast<uint64_t>(sqlite3_column_int64(stmt, 3));
            write_setcode(cd.setcode, sc);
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

bool EnsureHostEnvLoaded(
    const std::string& cdb_path,
    const std::string& script_dir,
    const std::string& extra_script_dir = "",
    const std::vector<std::string>& overlay_cdbs = {},
    const std::vector<std::string>& extra_script_dirs = {}) {
    if (g_host_env.script_dir != script_dir ||
        g_host_env.extra_script_dir != extra_script_dir ||
        g_host_env.extra_script_dirs != extra_script_dirs) {
        std::lock_guard<std::mutex> lock(g_host_env.script_mutex);
        g_host_env.script_cache.clear();
        g_host_env.script_dir = script_dir;
        g_host_env.extra_script_dir = extra_script_dir;
        g_host_env.extra_script_dirs = extra_script_dirs;
    }
    if (g_host_env.loaded_cdb == cdb_path &&
        g_host_env.loaded_overlay_cdbs == overlay_cdbs &&
        !g_host_env.cards.empty()) {
        return true;
    }
    std::unordered_map<uint32_t, card_data> next_cards;
    if (!LoadSingleHostCdbReadonly(cdb_path, next_cards)) {
        return false;
    }
    for (const auto& ov : overlay_cdbs) {
        if (ov.empty()) continue;
        if (!LoadSingleHostCdbReadonly(ov, next_cards)) {
            return false;
        }
    }
    g_host_env.cards = std::move(next_cards);
    g_host_env.loaded_cdb = cdb_path;
    g_host_env.loaded_overlay_cdbs = overlay_cdbs;
    {
        std::lock_guard<std::mutex> lock(g_host_env.script_mutex);
        g_host_env.script_cache.clear();
    }
    return !g_host_env.cards.empty();
}

struct ScopedWsa {
    bool ok = true;
    ScopedWsa() {
#ifdef _WIN32
        WSADATA wsa{};
        ok = (WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
#endif
    }
    ~ScopedWsa() {
#ifdef _WIN32
        if (ok) WSACleanup();
#endif
    }
};

struct ScopedSocket {
    SocketHandle fd = kInvalidSocket;
    explicit ScopedSocket(SocketHandle s = kInvalidSocket) : fd(s) {}
    ~ScopedSocket() { Reset(); }
    ScopedSocket(const ScopedSocket&) = delete;
    ScopedSocket& operator=(const ScopedSocket&) = delete;
    void Reset(SocketHandle s = kInvalidSocket) {
        if (fd != kInvalidSocket) {
            CloseSocketHandle(fd);
        }
        fd = s;
    }
    bool Valid() const { return fd != kInvalidSocket; }
};

void SetSocketTimeout(SocketHandle fd, uint32_t timeout_ms) {
#ifdef _WIN32
    DWORD tv = static_cast<DWORD>(timeout_ms);
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
    struct timeval tv{};
    tv.tv_sec = static_cast<long>(timeout_ms / 1000U);
    tv.tv_usec = static_cast<long>((timeout_ms % 1000U) * 1000U);
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
}

bool SendAll(SocketHandle fd, const uint8_t* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const int chunk = static_cast<int>(std::min<size_t>(len - sent, 65536U));
#ifdef _WIN32
        const int n = send(fd, reinterpret_cast<const char*>(data + sent), chunk, 0);
#else
        const ssize_t n = send(fd, data + sent, static_cast<size_t>(chunk), 0);
#endif
        if (n <= 0) {
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool RecvAll(SocketHandle fd, uint8_t* data, size_t len) {
    size_t got = 0;
    while (got < len) {
        const int chunk = static_cast<int>(std::min<size_t>(len - got, 65536U));
#ifdef _WIN32
        const int n = recv(fd, reinterpret_cast<char*>(data + got), chunk, 0);
#else
        const ssize_t n = recv(fd, data + got, static_cast<size_t>(chunk), 0);
#endif
        if (n <= 0) {
            return false;
        }
        got += static_cast<size_t>(n);
    }
    return true;
}

bool SendFrame(SocketHandle fd, uint8_t proto, const uint8_t* payload, size_t payload_len) {
    if (payload_len + 1 > 65535U) {
        return false;
    }
    const uint16_t frame_len = static_cast<uint16_t>(payload_len + 1);
    std::vector<uint8_t> buf(2 + frame_len);
    buf[0] = static_cast<uint8_t>(frame_len & 0xFFU);
    buf[1] = static_cast<uint8_t>((frame_len >> 8) & 0xFFU);
    buf[2] = proto;
    if (payload_len > 0 && payload != nullptr) {
        std::memcpy(buf.data() + 3, payload, payload_len);
    }
    return SendAll(fd, buf.data(), buf.size());
}

bool SendGameMsg(SocketHandle fd, uint8_t msg_id, const uint8_t* body, size_t body_len) {
    std::vector<uint8_t> payload(1 + body_len);
    payload[0] = msg_id;
    if (body_len > 0 && body != nullptr) {
        std::memcpy(payload.data() + 1, body, body_len);
    }
    return SendFrame(fd, kStocGameMsg, payload.data(), payload.size());
}

bool RecvFrame(SocketHandle fd, uint8_t& proto, std::vector<uint8_t>& payload) {
    uint8_t hdr[2]{};
    if (!RecvAll(fd, hdr, 2)) {
        return false;
    }
    const uint16_t frame_len = static_cast<uint16_t>(hdr[0] | (static_cast<uint16_t>(hdr[1]) << 8));
    if (frame_len < 1) {
        return false;
    }
    std::vector<uint8_t> body(frame_len);
    if (!RecvAll(fd, body.data(), body.size())) {
        return false;
    }
    proto = body[0];
    payload.assign(body.begin() + 1, body.end());
    return true;
}

class HostBufReader {
public:
    HostBufReader(const uint8_t* data, size_t len) : data_(data), len_(len) {}
    size_t Remaining() const { return len_ > pos_ ? (len_ - pos_) : 0; }
    size_t Pos() const { return pos_; }
    uint8_t ReadU8() {
        if (pos_ >= len_) return 0;
        return data_[pos_++];
    }
    uint16_t ReadU16() {
        if (pos_ + 2 > len_) { pos_ = len_; return 0; }
        uint16_t v = 0;
        std::memcpy(&v, data_ + pos_, 2);
        pos_ += 2;
        return v;
    }
    uint32_t ReadU32() {
        if (pos_ + 4 > len_) { pos_ = len_; return 0; }
        uint32_t v = 0;
        std::memcpy(&v, data_ + pos_, 4);
        pos_ += 4;
        return v;
    }
    void Skip(size_t n) {
        pos_ = std::min(len_, pos_ + n);
    }
private:
    const uint8_t* data_;
    size_t len_;
    size_t pos_ = 0;
};

void ZeroU32At(std::vector<uint8_t>& buf, size_t off) {
    if (off + 4 <= buf.size()) {
        std::memset(buf.data() + off, 0, 4);
    }
}

uint32_t CheckHostFoW(const FullDuelState& state) {
    uint32_t violations = 0;
    for (const auto& c : state.field_cards) {
        if (c.controller == state.perspective_player) continue;
        const bool hidden_hand = (c.location == LOCATION_HAND) && ((c.position & POS_FACEUP) == 0);
        const bool hidden_zone =
            (c.location == LOCATION_MZONE || c.location == LOCATION_SZONE ||
             c.location == LOCATION_REMOVED || c.location == LOCATION_EXTRA) &&
            ((c.position & POS_FACEDOWN) != 0);
        if ((hidden_hand || hidden_zone || c.is_masked) && c.code != 0) {
            ++violations;
        }
    }
    return violations;
}

bool SelectSumDFS(const std::vector<std::pair<int32_t, int32_t>>& params,
                  size_t idx,
                  int32_t acc,
                  int32_t min_cnt,
                  int32_t max_cnt,
                  std::vector<uint8_t>& chosen) {
    if (acc == 0 && static_cast<int32_t>(chosen.size()) >= min_cnt &&
        static_cast<int32_t>(chosen.size()) <= max_cnt) {
        return true;
    }
    if (idx >= params.size() || acc < 0 || static_cast<int32_t>(chosen.size()) >= max_cnt) {
        return false;
    }
    chosen.push_back(static_cast<uint8_t>(idx));
    if (params[idx].first > 0 && SelectSumDFS(params, idx + 1, acc - params[idx].first, min_cnt, max_cnt, chosen)) {
        return true;
    }
    if (params[idx].second > 0 && params[idx].second != params[idx].first &&
        SelectSumDFS(params, idx + 1, acc - params[idx].second, min_cnt, max_cnt, chosen)) {
        return true;
    }
    chosen.pop_back();
    return SelectSumDFS(params, idx + 1, acc, min_cnt, max_cnt, chosen);
}

bool IsPublicZoneLoc(uint8_t loc, uint8_t pos) {
    if (loc == LOCATION_GRAVE) return true;
    if ((loc == LOCATION_MZONE || loc == LOCATION_SZONE || loc == LOCATION_REMOVED) && (pos & POS_FACEUP) != 0) {
        return true;
    }
    return false;
}

bool IsHiddenZoneForPlayer(uint8_t con, uint8_t loc, uint8_t pos, uint8_t viewer) {
    if (con == viewer) return false;
    if (loc == LOCATION_DECK || loc == LOCATION_EXTRA || loc == LOCATION_HAND) {
        return (pos & POS_FACEUP) == 0;
    }
    if (loc == LOCATION_MZONE || loc == LOCATION_SZONE || loc == LOCATION_REMOVED) {
        return (pos & POS_FACEDOWN) != 0;
    }
    return false;
}

// Mask any opponent hidden card code before forwarding raw MSG_* bytes over TCP.
void SanitizeMsgForViewer(uint8_t msg_id, std::vector<uint8_t>& body, uint8_t viewer) {
    switch (msg_id) {
    case MSG_DRAW: {
        if (body.size() >= 2) {
            const uint8_t p = body[0];
            const uint8_t cnt = body[1];
            if (p != viewer) {
                for (uint8_t i = 0; i < cnt; ++i) {
                    const size_t off = 2 + static_cast<size_t>(i) * 4;
                    if (off + 4 <= body.size()) {
                        uint32_t raw_code = 0;
                        std::memcpy(&raw_code, body.data() + off, 4);
                        if ((raw_code & 0x80000000U) == 0U) {
                            ZeroU32At(body, off);
                        }
                    }
                }
            }
        }
        break;
    }
    case MSG_SET: {
        if (body.size() >= 8) {
            const uint8_t con = body[4];
            if (con != viewer) {
                ZeroU32At(body, 0);
            }
        }
        break;
    }
    case MSG_MOVE: {
        if (body.size() >= 12) {
            const uint8_t p_loc = body[5];
            const uint8_t p_pos = body[7];
            const uint8_t n_con = body[8];
            const uint8_t n_loc = body[9];
            const uint8_t n_pos = body[11];
            const bool src_public = IsPublicZoneLoc(p_loc, p_pos);
            const bool dst_hidden = IsHiddenZoneForPlayer(n_con, n_loc, n_pos, viewer);
            if (!src_public && dst_hidden) {
                ZeroU32At(body, 0);
            }
        }
        break;
    }
    case MSG_SHUFFLE_HAND:
    case MSG_SHUFFLE_EXTRA: {
        if (body.size() >= 2) {
            const uint8_t p = body[0];
            const uint8_t cnt = body[1];
            if (p != viewer) {
                for (uint8_t i = 0; i < cnt; ++i) {
                    ZeroU32At(body, 2 + static_cast<size_t>(i) * 4);
                }
            }
        }
        break;
    }
    case MSG_SUMMONING:
    case MSG_SPSUMMONING:
    case MSG_FLIPSUMMONING: {
        if (body.size() >= 8) {
            const uint8_t con = body[4];
            const uint8_t pos = body[7];
            if (con != viewer && (pos & POS_FACEDOWN) != 0) {
                ZeroU32At(body, 0);
            }
        }
        break;
    }
    case MSG_SELECT_CARD:
    case MSG_SELECT_TRIBUTE: {
        if (body.size() >= 5) {
            const uint8_t cnt = body[4];
            for (uint8_t i = 0; i < cnt; ++i) {
                const size_t off = 5 + static_cast<size_t>(i) * 8;
                if (off + 8 <= body.size()) {
                    const uint8_t con = body[off + 4];
                    const uint8_t loc = body[off + 5];
                    const uint8_t pos = body[off + 7];
                    if (IsHiddenZoneForPlayer(con, loc, pos, viewer)) {
                        ZeroU32At(body, off);
                    }
                }
            }
        }
        break;
    }
    case MSG_SELECT_UNSELECT_CARD: {
        if (body.size() >= 6) {
            const uint8_t sel_cnt = body[5];
            size_t off = 6;
            for (uint8_t i = 0; i < sel_cnt && off + 8 <= body.size(); ++i, off += 8) {
                const uint8_t con = body[off + 4];
                const uint8_t loc = body[off + 5];
                const uint8_t pos = body[off + 7];
                if (IsHiddenZoneForPlayer(con, loc, pos, viewer)) {
                    ZeroU32At(body, off);
                }
            }
            if (off < body.size()) {
                const uint8_t unsel_cnt = body[off++];
                for (uint8_t i = 0; i < unsel_cnt && off + 8 <= body.size(); ++i, off += 8) {
                    const uint8_t con = body[off + 4];
                    const uint8_t loc = body[off + 5];
                    const uint8_t pos = body[off + 7];
                    if (IsHiddenZoneForPlayer(con, loc, pos, viewer)) {
                        ZeroU32At(body, off);
                    }
                }
            }
        }
        break;
    }
    case kMsgTagSwapId: {
        // Layout: [playerid:u8][mcount:u8][ecount:u8][pcount:u8][hcount:u8][topcode:u32]
        //         [hand_codes: hcount * u32][extra_codes: ecount * u32]
        // High bit 0x80000000 marks face-up/public cards.
        if (body.size() >= 9) {
            const uint8_t p = body[0];
            const uint8_t ecount = body[2];
            const uint8_t hcount = body[4];
            if (p != viewer) {
                size_t off = 9;
                for (uint8_t i = 0; i < hcount && off + 4 <= body.size(); ++i, off += 4) {
                    uint32_t code = 0;
                    std::memcpy(&code, body.data() + off, 4);
                    if ((code & 0x80000000U) == 0) {
                        ZeroU32At(body, off);
                    }
                }
                for (uint8_t i = 0; i < ecount && off + 4 <= body.size(); ++i, off += 4) {
                    uint32_t code = 0;
                    std::memcpy(&code, body.data() + off, 4);
                    if ((code & 0x80000000U) == 0) {
                        ZeroU32At(body, off);
                    }
                }
            }
        }
        break;
    }
    default:
        break;
    }
}

void AppendU32(std::vector<uint8_t>& out, uint32_t v) {
    const size_t pos = out.size();
    out.resize(pos + 4);
    std::memcpy(out.data() + pos, &v, 4);
}

// Parse query_field_card buffer and mask any hidden opponent card to a position-only stub.
void SanitizeUpdateDataForViewer(
    const uint8_t* raw,
    size_t raw_len,
    uint8_t player,
    uint8_t location,
    uint8_t viewer,
    std::vector<uint8_t>& out) {
    size_t off = 0;
    uint8_t seq = 0;
    while (off + 4 <= raw_len) {
        uint32_t block_len = 0;
        std::memcpy(&block_len, raw + off, 4);
        if (block_len < 4 || off + block_len > raw_len) {
            break;
        }
        if (block_len == 4 || block_len < 8) {
            AppendU32(out, 4U);
            off += block_len;
            ++seq;
            continue;
        }
        uint32_t flags = 0;
        std::memcpy(&flags, raw + off + 4, 4);
        uint32_t pos = POS_FACEDOWN_DEFENSE;
        uint32_t info_loc = static_cast<uint32_t>(player) |
                            (static_cast<uint32_t>(location) << 8) |
                            (static_cast<uint32_t>(seq) << 16) |
                            (pos << 24);
        if (flags & QUERY_POSITION) {
            size_t foff = off + 8;
            if (flags & QUERY_CODE) {
                foff += 4;
            }
            if (foff + 4 <= off + block_len) {
                std::memcpy(&info_loc, raw + foff, 4);
                pos = (info_loc >> 24) & 0xFFU;
            }
        }
        if (IsHiddenZoneForPlayer(player, location, static_cast<uint8_t>(pos), viewer)) {
            const uint32_t safe_pos = (location == LOCATION_MZONE || location == LOCATION_SZONE ||
                                       location == LOCATION_REMOVED || location == LOCATION_EXTRA)
                                          ? (pos & 0x0AU ? pos : POS_FACEDOWN_DEFENSE)
                                          : POS_FACEDOWN_DEFENSE;
            const uint32_t safe_info = static_cast<uint32_t>(player) |
                                       (static_cast<uint32_t>(location) << 8) |
                                       (static_cast<uint32_t>(seq) << 16) |
                                       (safe_pos << 24);
            AppendU32(out, 12U);
            AppendU32(out, QUERY_POSITION);
            AppendU32(out, safe_info);
        } else {
            out.insert(out.end(), raw + off, raw + off + block_len);
        }
        off += block_len;
        ++seq;
    }
}

void SendUpdateDataForViewer(SocketHandle fd, intptr_t pduel, uint8_t viewer, uint32_t* sent_counter) {
    static constexpr uint8_t kLocations[] = {
        LOCATION_MZONE,
        LOCATION_SZONE,
        LOCATION_HAND,
        LOCATION_GRAVE,
        LOCATION_REMOVED,
        LOCATION_EXTRA,
    };
    std::vector<uint8_t> qbuf(0x10000);
    std::vector<uint8_t> msg_body;
    msg_body.reserve(1024);
    for (uint8_t p = 0; p < 2; ++p) {
        for (uint8_t loc : kLocations) {
            const int32_t qlen = query_field_card(pduel, p, loc, kUpdateDataQueryFlags, qbuf.data(), 0);
            if (qlen <= 0) {
                continue;
            }
            msg_body.clear();
            msg_body.push_back(p);
            msg_body.push_back(loc);
            SanitizeUpdateDataForViewer(qbuf.data(), static_cast<size_t>(qlen), p, loc, viewer, msg_body);
            if (msg_body.size() + 2U > 65535U) {
                continue;
            }
            if (SendGameMsg(fd, kMsgUpdateDataId, msg_body.data(), msg_body.size()) && sent_counter) {
                ++(*sent_counter);
            }
        }
    }
}

void ApplyRawResponse(intptr_t pduel, const std::vector<uint8_t>& resp) {
    uint8_t buf[512]{};
    const size_t n = std::min(resp.size(), sizeof(buf));
    if (n > 0) {
        std::memcpy(buf, resp.data(), n);
    }
    set_responseb(pduel, buf);
}

void ApplyActionResponse(intptr_t pduel, const LegalAction& act) {
    if (act.is_bytes_response) {
        ApplyRawResponse(pduel, act.raw_responseb);
    } else {
        set_responsei(pduel, act.raw_responsei);
    }
}

std::unique_ptr<IDecisionAgent> CreateHostAgent(
    const std::string& kind,
    const std::string& onnx_model_path,
    const CardIRDatabase* ir_db,
    uint32_t seed) {
    if (kind == "onnx_pv" && !onnx_model_path.empty()) {
        auto model = std::make_shared<OnnxPolicyValueModel>();
        std::string err;
        if (model->Load(onnx_model_path, &err)) {
            return std::make_unique<OnnxPolicyValueAgent>(model, ir_db, 0.0f, seed, true);
        }
        std::cerr << "[tcp_host] Warning: failed to load ONNX model for host agent: " << err
                  << "; falling back to ir_heuristic\n";
    }
    if (kind == "random") {
        return std::make_unique<RandomHeuristicAgent>(seed);
    }
    return std::make_unique<IRHeuristicAgent>(ir_db, seed);
}

} // namespace

void ClearHostScriptCache() {
    std::lock_guard<std::mutex> lock(g_host_env.script_mutex);
    g_host_env.script_cache.clear();
}

int RunTcpHostMode(const TcpHostConfig& cfg, const CardIRDatabase* ir_db) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!EnsureHostEnvLoaded(cfg.cdb_path, cfg.script_dir, cfg.extra_script_dir, cfg.overlay_cdbs, cfg.extra_script_dirs)) {
        std::cout << nlohmann::json({{"ok", false}, {"error", "Failed to load CDB: " + cfg.cdb_path}}).dump() << "\n";
        return 1;
    }

    const DeckData d0 = LoadYdkDeck(cfg.deck0_path);
    const DeckData d1 = LoadYdkDeck(cfg.deck1_path);
    if (d0.main.empty() || d1.main.empty()) {
        std::cout << nlohmann::json({{"ok", false}, {"error", "Failed to load deck0 or deck1"}}).dump() << "\n";
        return 1;
    }

    ScopedWsa wsa;
    if (!wsa.ok) {
        std::cout << nlohmann::json({{"ok", false}, {"error", "WSAStartup failed"}}).dump() << "\n";
        return 1;
    }

    ScopedSocket srv(socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
    if (!srv.Valid()) {
        std::cout << nlohmann::json({{"ok", false}, {"error", "socket() failed"}}).dump() << "\n";
        return 1;
    }
    int opt = 1;
    setsockopt(srv.fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg.port);
    if (inet_pton(AF_INET, cfg.bind_addr.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }

    if (bind(srv.fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::cout << nlohmann::json({{"ok", false}, {"error", "bind() failed on port " + std::to_string(cfg.port)}}).dump() << "\n";
        return 1;
    }
    if (listen(srv.fd, 2) != 0) {
        std::cout << nlohmann::json({{"ok", false}, {"error", "listen() failed"}}).dump() << "\n";
        return 1;
    }

    std::cerr << "[tcp_host] listening on " << cfg.bind_addr << ":" << cfg.port
              << " mode=" << (cfg.host_copilot_driver ? "copilot_driver" : "auto_client")
              << " version=0x" << std::hex << cfg.server_version << std::dec << "\n" << std::flush;

    ScopedSocket client;
    uint32_t version_renegotiations = 0;
    bool handshake_ok = false;

    for (int conn_attempt = 0; conn_attempt < 3 && !handshake_ok; ++conn_attempt) {
        sockaddr_in caddr{};
#ifdef _WIN32
        int clen = sizeof(caddr);
#else
        socklen_t clen = sizeof(caddr);
#endif
        SocketHandle accepted = accept(srv.fd, reinterpret_cast<sockaddr*>(&caddr), &clen);
        if (accepted == kInvalidSocket) {
            std::cout << nlohmann::json({{"ok", false}, {"error", "accept() failed"}}).dump() << "\n";
            return 1;
        }
        client.Reset(accepted);
        SetSocketTimeout(client.fd, cfg.timeout_ms);

        bool got_join = false;
        bool ver_rejected = false;
        for (int step = 0; step < 8 && !got_join; ++step) {
            uint8_t proto = 0;
            std::vector<uint8_t> payload;
            if (!RecvFrame(client.fd, proto, payload)) {
                break;
            }
            if (proto == kCtosPlayerInfo) {
                continue;
            }
            if (proto == kCtosJoinGame) {
                uint16_t client_ver = 0;
                if (payload.size() >= 2) {
                    client_ver = static_cast<uint16_t>(payload[0] | (static_cast<uint16_t>(payload[1]) << 8));
                }
                if (cfg.enforce_version && client_ver != static_cast<uint16_t>(cfg.server_version & 0xFFFFU)) {
                    uint8_t err_payload[8]{};
                    err_payload[0] = kErrMsgVerError;
                    std::memcpy(err_payload + 4, &cfg.server_version, 4);
                    SendFrame(client.fd, kStocErrorMsg, err_payload, sizeof(err_payload));
                    ++version_renegotiations;
                    ver_rejected = true;
                    break;
                }
                got_join = true;
            }
        }
        if (ver_rejected) {
            client.Reset();
            continue;
        }
        if (!got_join) {
            client.Reset();
            continue;
        }

        // Send STOC_JOIN_GAME (12 bytes matching mock/standard layout)
        uint8_t join_resp[12]{};
        const uint32_t rule_field = 5U << 16;
        std::memcpy(join_resp + 4, &rule_field, 4);
        if (!SendFrame(client.fd, kStocJoinGame, join_resp, sizeof(join_resp))) {
            std::cout << nlohmann::json({{"ok", false}, {"error", "Failed to send STOC_JOIN_GAME"}}).dump() << "\n";
            return 1;
        }

        if (!cfg.host_copilot_driver) {
            bool is_ready = false;
            for (int step = 0; step < 16 && !is_ready; ++step) {
                uint8_t proto = 0;
                std::vector<uint8_t> payload;
                if (!RecvFrame(client.fd, proto, payload)) {
                    std::cout << nlohmann::json({{"ok", false}, {"error", "Client disconnected before HS_READY"}}).dump() << "\n";
                    return 1;
                }
                if (proto == kCtosUpdateDeck) {
                    continue;
                }
                if (proto == kCtosHsReady) {
                    is_ready = true;
                }
            }
            if (!is_ready) {
                std::cout << nlohmann::json({{"ok", false}, {"error", "Did not receive CTOS_HS_READY"}}).dump() << "\n";
                return 1;
            }
            if (!SendFrame(client.fd, kStocSelectHand, nullptr, 0)) return 1;
            uint8_t proto = 0;
            std::vector<uint8_t> payload;
            if (!RecvFrame(client.fd, proto, payload) || proto != kCtosHandResult) {
                std::cout << nlohmann::json({{"ok", false}, {"error", "Expected CTOS_HAND_RESULT"}}).dump() << "\n";
                return 1;
            }
            if (!SendFrame(client.fd, kStocSelectTp, nullptr, 0)) return 1;
            if (!RecvFrame(client.fd, proto, payload) || proto != kCtosTpResult) {
                std::cout << nlohmann::json({{"ok", false}, {"error", "Expected CTOS_TP_RESULT"}}).dump() << "\n";
                return 1;
            }
        }
        SendFrame(client.fd, kStocDuelStart, nullptr, 0);
        {
            const uint16_t deck_counts[6] = {
                static_cast<uint16_t>(d0.main.size()),
                static_cast<uint16_t>(d0.extra.size()),
                0U,
                static_cast<uint16_t>(d1.main.size()),
                static_cast<uint16_t>(d1.extra.size()),
                0U,
            };
            SendFrame(client.fd, kStocDeckCount, reinterpret_cast<const uint8_t*>(deck_counts), sizeof(deck_counts));
        }
        handshake_ok = true;
    }

    if (!handshake_ok) {
        std::cout << nlohmann::json({{"ok", false}, {"error", "TCP handshake failed"}}).dump() << "\n";
        return 1;
    }

    // Start real ygopro-core duel
    set_card_reader(HostCardReader);
    set_script_reader(HostScriptReader);
    set_message_handler(HostMessageHandler);

    const uint32_t err_before = g_host_env.script_errors;
    intptr_t pduel = create_duel(cfg.seed);
    if (pduel == 0) {
        std::cout << nlohmann::json({{"ok", false}, {"error", "create_duel failed"}}).dump() << "\n";
        return 1;
    }
    struct DuelGuard {
        intptr_t pd = 0;
        ~DuelGuard() { if (pd != 0) end_duel(pd); }
    } duel_guard{pduel};

    set_player_info(pduel, 0, cfg.start_lp, cfg.start_hand, cfg.draw_count);
    set_player_info(pduel, 1, cfg.start_lp, cfg.start_hand, cfg.draw_count);
    for (auto it = d0.main.rbegin(); it != d0.main.rend(); ++it) {
        new_card(pduel, *it, 0, 0, LOCATION_DECK, 0, POS_FACEDOWN_DEFENSE);
    }
    for (auto it = d0.extra.rbegin(); it != d0.extra.rend(); ++it) {
        new_card(pduel, *it, 0, 0, LOCATION_EXTRA, 0, POS_FACEDOWN_DEFENSE);
    }
    for (auto it = d1.main.rbegin(); it != d1.main.rend(); ++it) {
        new_card(pduel, *it, 1, 1, LOCATION_DECK, 0, POS_FACEDOWN_DEFENSE);
    }
    for (auto it = d1.extra.rbegin(); it != d1.extra.rend(); ++it) {
        new_card(pduel, *it, 1, 1, LOCATION_EXTRA, 0, POS_FACEDOWN_DEFENSE);
    }
    start_duel(pduel, cfg.duel_opt);

    // Emit MSG_START to player 0 TCP client
    {
        std::vector<uint8_t> start_body(18, 0);
        start_body[0] = 0x00; // player 0 goes first view
        start_body[1] = 0x05; // master rule 5
        const int32_t lp0 = static_cast<int32_t>(cfg.start_lp);
        const int32_t lp1 = static_cast<int32_t>(cfg.start_lp);
        const uint16_t d0m = static_cast<uint16_t>(d0.main.size());
        const uint16_t d0e = static_cast<uint16_t>(d0.extra.size());
        const uint16_t d1m = static_cast<uint16_t>(d1.main.size());
        const uint16_t d1e = static_cast<uint16_t>(d1.extra.size());
        std::memcpy(start_body.data() + 2, &lp0, 4);
        std::memcpy(start_body.data() + 6, &lp1, 4);
        std::memcpy(start_body.data() + 10, &d0m, 2);
        std::memcpy(start_body.data() + 12, &d0e, 2);
        std::memcpy(start_body.data() + 14, &d1m, 2);
        std::memcpy(start_body.data() + 16, &d1e, 2);
        SendGameMsg(client.fd, kMsgStartId, start_body.data(), start_body.size());
    }

    auto p0_driver = CreateHostAgent("ir_heuristic", "", ir_db, cfg.seed ^ 0xA5A5A5A5U);
    auto p1_agent = CreateHostAgent(cfg.p1_agent_kind, cfg.p1_onnx_model_path, ir_db, cfg.seed ^ 0x5A5A5A5AU);
    BeliefEngine belief_p0(0, ir_db);
    BeliefEngine belief_p1(1, ir_db);
    belief_p0.LoadOpponentPriorDeck(d1.main);
    belief_p1.LoadOpponentPriorDeck(d0.main);

    std::vector<uint8_t> msg_buf(0x20000);
    std::vector<PublicHistoryEvent> public_history;
    public_history.reserve(64);
    std::vector<uint8_t> chain_actors;

    bool ended = false;
    bool client_disconnected = false;
    int winner = -1;
    uint32_t turns = 0;
    uint32_t decisions = 0;
    uint32_t client_decisions = 0;
    uint32_t client_responses = 0;
    uint32_t update_data_msgs_sent = 0;
    uint32_t retry_count = 0;
    uint32_t fow_violations = 0;
    uint32_t turn_summon_count = 0;
    uint16_t cur_phase = 0;
    uint8_t cur_chain_depth = 0;
    uint8_t last_decision_player = 1;
    uint32_t protocol_errors = 0;
    std::string last_msg_name;

    auto push_history = [&](uint8_t actor, uint8_t event_kind, uint32_t card_code, uint8_t chain_depth) {
        PublicHistoryEvent ev;
        ev.actor = actor;
        ev.turn = turns;
        ev.phase = cur_phase;
        ev.event_kind = event_kind;
        ev.card_code = (event_kind == 4) ? 0U : card_code;
        ev.chain_depth = chain_depth;
        if (public_history.size() >= 64) {
            public_history.erase(public_history.begin());
        }
        public_history.push_back(ev);
    };

    auto wait_client_response = [&]() -> bool {
        while (true) {
            uint8_t proto = 0;
            std::vector<uint8_t> payload;
            if (!RecvFrame(client.fd, proto, payload)) {
                client_disconnected = true;
                ended = true;
                return false;
            }
            if (proto == kCtosResponse) {
                ApplyRawResponse(pduel, payload);
                ++client_responses;
                return true;
            }
            if (proto == kCtosTimeConfirm) {
                continue;
            }
            // Ignore benign chatter/keepalive frames
        }
    };

    auto handle_decision = [&](DecisionContext& ctx, uint8_t msg_id, const uint8_t* raw_body, size_t body_len) {
        last_decision_player = ctx.player;
        ++decisions;
        std::vector<uint8_t> sanitized(raw_body, raw_body + body_len);
        if (ctx.player == 0) {
            SendUpdateDataForViewer(client.fd, pduel, 0, &update_data_msgs_sent);
            SanitizeMsgForViewer(msg_id, sanitized, 0);
            ++client_decisions;
            const FullDuelState st0 = ExportFullState(pduel, 0);
            fow_violations += CheckHostFoW(st0);

            if (!SendGameMsg(client.fd, msg_id, sanitized.data(), sanitized.size())) {
                client_disconnected = true;
                ended = true;
                return;
            }
            if (!cfg.host_copilot_driver) {
                wait_client_response();
                return;
            }
            // Copilot mode: host drives p0 locally while client only observes
            ctx.state = st0;
            ctx.turn_summon_count = turn_summon_count;
            ctx.public_history = &public_history;
            belief_p0.ObserveState(ctx.state);
            BeliefSnapshot snap = belief_p0.GetSnapshot();
            ctx.belief = &snap;
            uint32_t idx = p0_driver->ChooseActionIndex(ctx);
            if (idx >= ctx.legal_actions.size()) idx = 0;
            ApplyActionResponse(pduel, ctx.legal_actions[idx]);
            return;
        }

        // Player 1 decision (never leaked to player 0 client)
        ctx.state = ExportFullState(pduel, 1);
        ctx.turn_summon_count = turn_summon_count;
        ctx.public_history = &public_history;
        belief_p1.ObserveState(ctx.state);
        BeliefSnapshot snap = belief_p1.GetSnapshot();
        ctx.belief = &snap;
        uint32_t idx = p1_agent->ChooseActionIndex(ctx);
        if (idx >= ctx.legal_actions.size()) idx = 0;
        ApplyActionResponse(pduel, ctx.legal_actions[idx]);
    };

    while (!ended && turns <= cfg.max_turns && decisions <= cfg.max_decisions) {
        const uint32_t res = process(pduel);
        const int32_t len = static_cast<int32_t>(res & PROCESSOR_BUFFER_LEN);
        if (len <= 0) {
            if (res & PROCESSOR_END) break;
            continue;
        }
        const int32_t got = get_message(pduel, msg_buf.data());
        HostBufReader r(msg_buf.data(), static_cast<size_t>(got));

        while (r.Remaining() > 0 && !ended) {
            const uint8_t msg = r.ReadU8();
            const size_t body_start = r.Pos();

            auto forward_slice = [&](size_t end_pos) {
                std::vector<uint8_t> body(msg_buf.data() + body_start, msg_buf.data() + end_pos);
                SanitizeMsgForViewer(msg, body, 0);
                if (!SendGameMsg(client.fd, msg, body.data(), body.size())) {
                    client_disconnected = true;
                    ended = true;
                }
            };

            switch (msg) {
            case MSG_RETRY: {
                ++retry_count;
                std::cerr << "[tcp_host retry] #" << retry_count
                          << " player=" << static_cast<int>(last_decision_player)
                          << " last_msg=" << last_msg_name << "\n";
                if (last_decision_player == 0 && !cfg.host_copilot_driver && retry_count <= 32) {
                    if (!SendGameMsg(client.fd, MSG_RETRY, nullptr, 0)) {
                        client_disconnected = true;
                        ended = true;
                    } else {
                        wait_client_response();
                    }
                } else {
                    ended = true;
                }
                break;
            }
            case MSG_WIN: {
                const uint8_t w = r.ReadU8();
                r.ReadU8();
                winner = (w == 0 || w == 1) ? static_cast<int>(w) : -1;
                forward_slice(r.Pos());
                ended = true;
                break;
            }
            case MSG_HINT:
                r.Skip(6);
                forward_slice(r.Pos());
                break;
            case MSG_CARD_HINT:
                r.Skip(9);
                forward_slice(r.Pos());
                break;
            case MSG_PLAYER_HINT:
                r.Skip(6);
                forward_slice(r.Pos());
                break;
            case MSG_NEW_TURN:
                r.ReadU8();
                ++turns;
                turn_summon_count = 0;
                forward_slice(r.Pos());
                break;
            case MSG_NEW_PHASE:
                cur_phase = r.ReadU16();
                forward_slice(r.Pos());
                break;
            case MSG_DRAW: {
                const uint8_t p = r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(4 * static_cast<size_t>(count));
                belief_p0.ObserveDraw(p, count);
                belief_p1.ObserveDraw(p, count);
                forward_slice(r.Pos());
                break;
            }
            case MSG_SHUFFLE_DECK:
            case MSG_SWAP_GRAVE_DECK:
                r.ReadU8();
                forward_slice(r.Pos());
                break;
            case MSG_REVERSE_DECK:
                forward_slice(r.Pos());
                break;
            case MSG_DECK_TOP:
                r.Skip(6);
                forward_slice(r.Pos());
                break;
            case MSG_SHUFFLE_HAND:
            case MSG_SHUFFLE_EXTRA: {
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(4 * static_cast<size_t>(count));
                forward_slice(r.Pos());
                break;
            }
            case MSG_SHUFFLE_SET_CARD: {
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(8 * static_cast<size_t>(count));
                forward_slice(r.Pos());
                break;
            }
            case MSG_RANDOM_SELECTED: {
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(4 * static_cast<size_t>(count));
                forward_slice(r.Pos());
                break;
            }
            case MSG_MISSED_EFFECT:
                r.Skip(8);
                forward_slice(r.Pos());
                break;
            case MSG_MATCH_KILL:
                r.Skip(4);
                forward_slice(r.Pos());
                break;
            case MSG_MOVE:
                r.Skip(16);
                forward_slice(r.Pos());
                break;
            case MSG_POS_CHANGE:
                r.Skip(9);
                forward_slice(r.Pos());
                break;
            case MSG_SET: {
                r.ReadU32();
                const uint32_t info_loc = r.ReadU32();
                push_history(static_cast<uint8_t>(info_loc & 0xffU), 4, 0U, cur_chain_depth);
                forward_slice(r.Pos());
                break;
            }
            case MSG_SWAP:
                r.Skip(16);
                forward_slice(r.Pos());
                break;
            case MSG_FIELD_DISABLED:
                r.Skip(4);
                forward_slice(r.Pos());
                break;
            case MSG_SUMMONING:
            case MSG_SPSUMMONING:
            case MSG_FLIPSUMMONING: {
                const uint32_t code = r.ReadU32();
                const uint32_t info_loc = r.ReadU32();
                const uint8_t actor = static_cast<uint8_t>(info_loc & 0xffU);
                const uint8_t pos = static_cast<uint8_t>((info_loc >> 24) & 0xffU);
                const bool is_public = (pos & POS_FACEDOWN) == 0;
                push_history(actor, (msg == MSG_SPSUMMONING) ? 2 : 1, is_public ? code : 0U, cur_chain_depth);
                forward_slice(r.Pos());
                break;
            }
            case MSG_SUMMONED:
            case MSG_SPSUMMONED:
            case MSG_FLIPSUMMONED:
                ++turn_summon_count;
                forward_slice(r.Pos());
                break;
            case MSG_CHAINING: {
                const uint32_t code = r.ReadU32();
                r.ReadU32();
                const uint8_t ctrl = r.ReadU8();
                r.Skip(6);
                const uint8_t chain_count = r.ReadU8();
                cur_chain_depth = chain_count;
                chain_actors.push_back(ctrl);
                push_history(ctrl, 0, code, chain_count);
                forward_slice(r.Pos());
                break;
            }
            case MSG_CHAINED:
            case MSG_CHAIN_SOLVING:
            case MSG_CHAIN_SOLVED:
                r.Skip(1);
                forward_slice(r.Pos());
                break;
            case MSG_CHAIN_NEGATED:
            case MSG_CHAIN_DISABLED: {
                const uint8_t idx = r.ReadU8();
                uint8_t neg_actor = 0;
                if (idx >= 1 && idx <= chain_actors.size()) {
                    neg_actor = static_cast<uint8_t>(1 - (chain_actors[idx - 1] & 1U));
                }
                push_history(neg_actor, 5, 0U, idx);
                forward_slice(r.Pos());
                break;
            }
            case MSG_CHAIN_END:
                cur_chain_depth = 0;
                chain_actors.clear();
                forward_slice(r.Pos());
                break;
            case MSG_DAMAGE:
            case MSG_RECOVER:
            case MSG_LPUPDATE:
            case MSG_PAY_LPCOST:
                r.Skip(5);
                forward_slice(r.Pos());
                break;
            case MSG_ATTACK: {
                const uint32_t atk_loc = r.ReadU32();
                r.ReadU32();
                push_history(static_cast<uint8_t>(atk_loc & 0xffU), 3, 0U, cur_chain_depth);
                forward_slice(r.Pos());
                break;
            }
            case MSG_BATTLE:
                r.Skip(26);
                forward_slice(r.Pos());
                break;
            case MSG_ATTACK_DISABLED:
            case MSG_DAMAGE_STEP_START:
            case MSG_DAMAGE_STEP_END:
                forward_slice(r.Pos());
                break;
            case MSG_EQUIP:
            case MSG_CARD_TARGET:
            case MSG_CANCEL_TARGET:
                r.Skip(8);
                forward_slice(r.Pos());
                break;
            case MSG_CONFIRM_DECKTOP:
            case MSG_CONFIRM_EXTRATOP: {
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(7 * static_cast<size_t>(count));
                forward_slice(r.Pos());
                break;
            }
            case MSG_CONFIRM_CARDS: {
                r.ReadU8();
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(7 * static_cast<size_t>(count));
                forward_slice(r.Pos());
                break;
            }
            case MSG_ADD_COUNTER:
            case MSG_REMOVE_COUNTER:
                r.Skip(7);
                forward_slice(r.Pos());
                break;
            case MSG_TOSS_COIN:
            case MSG_TOSS_DICE: {
                r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(count);
                forward_slice(r.Pos());
                break;
            }
            case MSG_HAND_RES:
                r.Skip(1);
                forward_slice(r.Pos());
                break;
            case MSG_BECOME_TARGET: {
                const uint8_t count = r.ReadU8();
                r.Skip(4 * static_cast<size_t>(count));
                forward_slice(r.Pos());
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
                handle_decision(ctx, msg, msg_buf.data() + body_start, r.Pos() - body_start);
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
                handle_decision(ctx, msg, msg_buf.data() + body_start, r.Pos() - body_start);
                break;
            }
            case MSG_SELECT_CHAIN: {
                last_msg_name = "MSG_SELECT_CHAIN";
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
                handle_decision(ctx, msg, msg_buf.data() + body_start, r.Pos() - body_start);
                break;
            }
            case MSG_SELECT_EFFECTYN: {
                last_msg_name = "MSG_SELECT_EFFECTYN";
                DecisionContext ctx;
                ctx.type = DecisionType::SelectEffectYN;
                ctx.player = r.ReadU8();
                const uint32_t code = r.ReadU32();
                r.Skip(4);
                const uint32_t desc = r.ReadU32();
                ctx.legal_actions = {
                    {0, "yes", code, desc, 0, 0, 1, {}, false},
                    {1, "no", code, desc, 0, 0, 0, {}, false}
                };
                handle_decision(ctx, msg, msg_buf.data() + body_start, r.Pos() - body_start);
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
                handle_decision(ctx, msg, msg_buf.data() + body_start, r.Pos() - body_start);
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
                    ctx.legal_actions.push_back({i, "option", 0, desc, 0, 0, i, {}, false});
                }
                handle_decision(ctx, msg, msg_buf.data() + body_start, r.Pos() - body_start);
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
                codes.reserve(count);
                for (uint8_t i = 0; i < count; ++i) {
                    codes.push_back(r.ReadU32());
                    r.ReadU32();
                }
                const uint32_t eff_min = std::min<uint32_t>(std::max<uint32_t>(1, ctx.min_select), count);
                if (count == 0) {
                    ctx.legal_actions.push_back({0, "cancel", 0, 0, 0, 0, -1, {}, false});
                } else if (eff_min == 1) {
                    for (uint8_t i = 0; i < count; ++i) {
                        std::vector<uint8_t> resp = {1, i};
                        ctx.legal_actions.push_back({i, "select_card", codes[i], 0, 0, i, 0, std::move(resp), true});
                    }
                } else {
                    std::vector<uint8_t> resp;
                    resp.push_back(static_cast<uint8_t>(eff_min));
                    for (uint8_t i = 0; i < eff_min; ++i) resp.push_back(i);
                    ctx.legal_actions.push_back({0, "select_cards", codes[0], 0, 0, 0, 0, std::move(resp), true});
                }
                if (ctx.cancelable && count > 0) {
                    ctx.legal_actions.push_back({static_cast<uint32_t>(ctx.legal_actions.size()),
                                                 "cancel", 0, 0, 0, 0, -1, {}, false});
                }
                handle_decision(ctx, msg, msg_buf.data() + body_start, r.Pos() - body_start);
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
                std::vector<uint8_t> weights;
                std::vector<uint32_t> codes;
                for (uint8_t i = 0; i < count; ++i) {
                    codes.push_back(r.ReadU32());
                    r.Skip(3);
                    weights.push_back(std::max<uint8_t>(1, r.ReadU8()));
                }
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
                                             0, 0, 0, 0, std::move(resp), true});
                if (ctx.cancelable) {
                    ctx.legal_actions.push_back({1, "cancel", 0, 0, 0, 0, -1, {}, false});
                }
                handle_decision(ctx, msg, msg_buf.data() + body_start, r.Pos() - body_start);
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
                handle_decision(ctx, msg, msg_buf.data() + body_start, r.Pos() - body_start);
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
                            if (picked == 0) { first_loc = loc; first_seq = seq; }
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
                handle_decision(ctx, msg, msg_buf.data() + body_start, r.Pos() - body_start);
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
                for (uint8_t i = 0; i < sel_count; ++i) {
                    codes.push_back(r.ReadU32());
                    r.ReadU32();
                }
                const uint8_t unsel_count = r.ReadU8();
                for (uint8_t i = 0; i < unsel_count; ++i) {
                    codes.push_back(r.ReadU32());
                    r.ReadU32();
                }
                uint32_t id = 0;
                for (uint8_t i = 0; i < sel_count; ++i) {
                    std::vector<uint8_t> resp = {1, i};
                    ctx.legal_actions.push_back({id++, "select_card", codes[i], 0, 0, i, 0, std::move(resp), true});
                }
                if (finishable || cancelable || ctx.legal_actions.empty()) {
                    ctx.cancelable = true;
                    ctx.legal_actions.push_back({id++, "finish", 0, 0, 0, 0, -1, {}, false});
                }
                handle_decision(ctx, msg, msg_buf.data() + body_start, r.Pos() - body_start);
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
                handle_decision(ctx, msg, msg_buf.data() + body_start, r.Pos() - body_start);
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
                std::vector<uint8_t> resp(static_cast<size_t>(count) * 2, 0);
                for (uint8_t i = 0; i < count && need > 0; ++i) {
                    const uint16_t take = std::min<uint16_t>(avail[i], need);
                    std::memcpy(resp.data() + static_cast<size_t>(i) * 2, &take, 2);
                    need = static_cast<uint16_t>(need - take);
                }
                ctx.legal_actions.push_back({0, "counter", 0, 0, 0, 0, 0, std::move(resp), true});
                handle_decision(ctx, msg, msg_buf.data() + body_start, r.Pos() - body_start);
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
                const uint8_t must_count = r.ReadU8();
                int32_t rem = acc;
                for (uint8_t i = 0; i < must_count; ++i) {
                    r.Skip(7);
                    const uint32_t sp = r.ReadU32();
                    rem -= static_cast<int32_t>(sp & 0xffffU);
                }
                const uint8_t sel_count = r.ReadU8();
                std::vector<std::pair<int32_t, int32_t>> params;
                for (uint8_t i = 0; i < sel_count; ++i) {
                    r.Skip(7);
                    const uint32_t sp = r.ReadU32();
                    params.push_back({static_cast<int32_t>(sp & 0xffffU),
                                      static_cast<int32_t>((sp >> 16) & 0xffffU)});
                }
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
                handle_decision(ctx, msg, msg_buf.data() + body_start, r.Pos() - body_start);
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
                handle_decision(ctx, msg, msg_buf.data() + body_start, r.Pos() - body_start);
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
                handle_decision(ctx, msg, msg_buf.data() + body_start, r.Pos() - body_start);
                break;
            }
            case MSG_ANNOUNCE_CARD: {
                last_msg_name = "MSG_ANNOUNCE_CARD";
                DecisionContext ctx;
                ctx.type = DecisionType::AnnounceCard;
                ctx.player = r.ReadU8();
                const uint8_t count = r.ReadU8();
                r.Skip(4 * static_cast<size_t>(count));
                ctx.legal_actions.push_back({0, "announce_card", 14558127U, 0, 0, 0, 14558127, {}, false});
                handle_decision(ctx, msg, msg_buf.data() + body_start, r.Pos() - body_start);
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
                handle_decision(ctx, msg, msg_buf.data() + body_start, r.Pos() - body_start);
                break;
            }
            case MSG_ROCK_PAPER_SCISSORS: {
                last_msg_name = "MSG_ROCK_PAPER_SCISSORS";
                DecisionContext ctx;
                ctx.player = r.ReadU8();
                ctx.legal_actions.push_back({0, "scissors", 0, 0, 0, 0, 2, {}, false});
                handle_decision(ctx, msg, msg_buf.data() + body_start, r.Pos() - body_start);
                break;
            }
            default:
                ++protocol_errors;
                std::cerr << "[tcp_host unhandled msg] id=" << static_cast<int>(msg)
                          << " remaining=" << r.Remaining() << "\n";
                r.Skip(r.Remaining());
                break;
            }
        }
    }

    SendFrame(client.fd, kStocDuelEnd, nullptr, 0);
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const FullDuelState final_p0 = ExportFullState(pduel, 0);
    int32_t max_faceup_atk = 0;
    uint32_t p0_extra_count = 0;
    uint32_t negated_faceup_count = 0;
    for (const auto& c : final_p0.field_cards) {
        if (c.controller == 0 && c.location == LOCATION_EXTRA) {
            ++p0_extra_count;
        }
        if (c.location == LOCATION_MZONE && !c.is_masked && (c.position & POS_FACEUP)) {
            if (c.attack > max_faceup_atk) max_faceup_atk = c.attack;
            if (c.is_negated) ++negated_faceup_count;
        }
    }

    nlohmann::json summary = {
        {"ok", !client_disconnected && protocol_errors == 0},
        {"port", cfg.port},
        {"host_copilot_driver", cfg.host_copilot_driver},
        {"p1_agent", cfg.p1_agent_kind},
        {"seed", cfg.seed},
        {"server_version", cfg.server_version},
        {"version_renegotiations", version_renegotiations},
        {"winner", winner},
        {"turns", turns},
        {"decisions", decisions},
        {"client_decisions", client_decisions},
        {"client_responses", client_responses},
        {"update_data_msgs_sent", update_data_msgs_sent},
        {"final_p0_lp", {final_p0.lp[0], final_p0.lp[1]}},
        {"final_p0_deck_count", final_p0.my_deck_multiset.size()},
        {"final_p0_extra_count", p0_extra_count},
        {"final_max_faceup_atk", max_faceup_atk},
        {"final_negated_faceup_count", negated_faceup_count},
        {"retry_count", retry_count},
        {"protocol_errors", protocol_errors},
        {"script_errors", g_host_env.script_errors - err_before},
        {"fog_of_war_violations", fow_violations},
        {"client_disconnected", client_disconnected},
        {"elapsed_ms", std::round(elapsed_ms * 100.0) / 100.0}
    };
    std::cout << summary.dump(2) << "\n" << std::flush;
    return (fow_violations == 0 && protocol_errors == 0 && !client_disconnected) ? 0 : 1;
}

namespace {

std::vector<uint8_t> EncodeUtf16Fixed(const std::string& utf8, size_t byte_len) {
    std::vector<uint8_t> out(byte_len, 0);
    size_t wi = 0;
    size_t i = 0;
    while (i < utf8.size() && wi + 2 < byte_len) {
        uint32_t cp = 0;
        const uint8_t c0 = static_cast<uint8_t>(utf8[i]);
        if (c0 < 0x80U) {
            cp = c0;
            i += 1;
        } else if ((c0 & 0xE0U) == 0xC0U && i + 1 < utf8.size()) {
            cp = ((c0 & 0x1FU) << 6) | (static_cast<uint8_t>(utf8[i + 1]) & 0x3FU);
            i += 2;
        } else if ((c0 & 0xF0U) == 0xE0U && i + 2 < utf8.size()) {
            cp = ((c0 & 0x0FU) << 12) |
                 ((static_cast<uint8_t>(utf8[i + 1]) & 0x3FU) << 6) |
                 (static_cast<uint8_t>(utf8[i + 2]) & 0x3FU);
            i += 3;
        } else if ((c0 & 0xF8U) == 0xF0U && i + 3 < utf8.size()) {
            cp = ((c0 & 0x07U) << 18) |
                 ((static_cast<uint8_t>(utf8[i + 1]) & 0x3FU) << 12) |
                 ((static_cast<uint8_t>(utf8[i + 2]) & 0x3FU) << 6) |
                 (static_cast<uint8_t>(utf8[i + 3]) & 0x3FU);
            i += 4;
        } else {
            ++i;
            continue;
        }
        if (cp <= 0xFFFFU) {
            out[wi++] = static_cast<uint8_t>(cp & 0xFFU);
            out[wi++] = static_cast<uint8_t>((cp >> 8) & 0xFFU);
        } else if (wi + 4 <= byte_len) {
            cp -= 0x10000U;
            const uint16_t hi = static_cast<uint16_t>(0xD800U + ((cp >> 10) & 0x3FFU));
            const uint16_t lo = static_cast<uint16_t>(0xDC00U + (cp & 0x3FFU));
            out[wi++] = static_cast<uint8_t>(hi & 0xFFU);
            out[wi++] = static_cast<uint8_t>((hi >> 8) & 0xFFU);
            out[wi++] = static_cast<uint8_t>(lo & 0xFFU);
            out[wi++] = static_cast<uint8_t>((lo >> 8) & 0xFFU);
        }
    }
    return out;
}

std::string DecodeUtf16Z(const uint8_t* data, size_t byte_len) {
    std::string out;
    for (size_t i = 0; i + 1 < byte_len; i += 2) {
        const uint16_t cu = static_cast<uint16_t>(data[i]) | (static_cast<uint16_t>(data[i + 1]) << 8);
        if (cu == 0) break;
        uint32_t cp = cu;
        if (cu >= 0xD800U && cu <= 0xDBFFU && i + 3 < byte_len) {
            const uint16_t lo = static_cast<uint16_t>(data[i + 2]) | (static_cast<uint16_t>(data[i + 3]) << 8);
            if (lo >= 0xDC00U && lo <= 0xDFFFU) {
                cp = 0x10000U + ((static_cast<uint32_t>(cu - 0xD800U) << 10) | (lo - 0xDC00U));
                i += 2;
            }
        }
        if (cp < 0x80U) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800U) {
            out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else if (cp < 0x10000U) {
            out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else {
            out.push_back(static_cast<char>(0xF0U | (cp >> 18)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        }
    }
    return out;
}

bool IsExtraCardCode(uint32_t code) {
    constexpr uint32_t kExtraMask = TYPE_FUSION | TYPE_SYNCHRO | TYPE_XYZ | TYPE_LINK;
    auto it = g_host_env.cards.find(code);
    if (it == g_host_env.cards.end()) {
        return false;
    }
    return (it->second.type & kExtraMask) != 0;
}

struct ParsedLobbyDeck {
    std::vector<uint32_t> main;
    std::vector<uint32_t> extra;
    std::vector<uint32_t> side;
};

bool ParseUpdateDeckPayload(const std::vector<uint8_t>& payload, ParsedLobbyDeck& out) {
    out.main.clear();
    out.extra.clear();
    out.side.clear();
    if (payload.size() < 8) return false;
    int32_t mainc = 0;
    int32_t sidec = 0;
    std::memcpy(&mainc, payload.data(), 4);
    std::memcpy(&sidec, payload.data() + 4, 4);
    if (mainc < 0 || mainc > 120 || sidec < 0 || sidec > 30) return false;
    const size_t need = 8 + static_cast<size_t>(mainc + sidec) * 4;
    if (payload.size() < need) return false;
    size_t off = 8;
    for (int32_t i = 0; i < mainc; ++i, off += 4) {
        uint32_t code = 0;
        std::memcpy(&code, payload.data() + off, 4);
        if (code == 0) continue;
        if (IsExtraCardCode(code)) {
            out.extra.push_back(code);
        } else {
            out.main.push_back(code);
        }
    }
    for (int32_t i = 0; i < sidec; ++i, off += 4) {
        uint32_t code = 0;
        std::memcpy(&code, payload.data() + off, 4);
        if (code != 0) out.side.push_back(code);
    }
    return !out.main.empty();
}

int SeatToTeam(int seat, bool tag_mode) {
    if (seat < 0) return -1;
    if (tag_mode) return (seat < 2) ? 0 : 1;
    return (seat == 0) ? 0 : 1;
}

bool WaitReadable(const std::vector<SocketHandle>& fds, uint32_t timeout_ms, std::vector<SocketHandle>& ready_out) {
    ready_out.clear();
    if (fds.empty()) return false;
    fd_set readfds;
    FD_ZERO(&readfds);
    SocketHandle maxfd = 0;
    for (SocketHandle fd : fds) {
        if (fd == kInvalidSocket) continue;
        FD_SET(fd, &readfds);
#ifndef _WIN32
        if (fd > maxfd) maxfd = fd;
#else
        (void)maxfd;
#endif
    }
    struct timeval tv{};
    tv.tv_sec = static_cast<long>(timeout_ms / 1000U);
    tv.tv_usec = static_cast<long>((timeout_ms % 1000U) * 1000U);
    const int rc = select(
#ifdef _WIN32
        0,
#else
        maxfd + 1,
#endif
        &readfds, nullptr, nullptr, &tv);
    if (rc <= 0) return false;
    for (SocketHandle fd : fds) {
        if (fd != kInvalidSocket && FD_ISSET(fd, &readfds)) {
            ready_out.push_back(fd);
        }
    }
    return !ready_out.empty();
}

size_t ComputeLobbyMsgBodyLen(uint8_t msg, const uint8_t* data, size_t max_len) {
    HostBufReader r(data, max_len);
    switch (msg) {
    case MSG_RETRY:
    case MSG_REVERSE_DECK:
    case MSG_CHAIN_END:
    case MSG_ATTACK_DISABLED:
    case MSG_DAMAGE_STEP_START:
    case MSG_DAMAGE_STEP_END:
        return 0;
    case MSG_SHUFFLE_DECK:
    case MSG_SWAP_GRAVE_DECK:
    case MSG_CHAINED:
    case MSG_CHAIN_SOLVING:
    case MSG_CHAIN_SOLVED:
    case MSG_CHAIN_NEGATED:
    case MSG_CHAIN_DISABLED:
    case MSG_HAND_RES:
    case MSG_NEW_TURN:
    case MSG_ROCK_PAPER_SCISSORS:
        return std::min<size_t>(1, max_len);
    case MSG_WIN:
    case MSG_NEW_PHASE:
        return std::min<size_t>(2, max_len);
    case MSG_MATCH_KILL:
    case MSG_FIELD_DISABLED:
        return std::min<size_t>(4, max_len);
    case MSG_DAMAGE:
    case MSG_RECOVER:
    case MSG_LPUPDATE:
    case MSG_PAY_LPCOST:
        return std::min<size_t>(5, max_len);
    case MSG_HINT:
    case MSG_PLAYER_HINT:
    case MSG_DECK_TOP:
        return std::min<size_t>(6, max_len);
    case MSG_ADD_COUNTER:
    case MSG_REMOVE_COUNTER:
        return std::min<size_t>(7, max_len);
    case MSG_MISSED_EFFECT:
    case MSG_SET:
    case MSG_SUMMONING:
    case MSG_SPSUMMONING:
    case MSG_FLIPSUMMONING:
    case MSG_ATTACK:
    case MSG_EQUIP:
    case MSG_CARD_TARGET:
    case MSG_CANCEL_TARGET:
        return std::min<size_t>(8, max_len);
    case MSG_CARD_HINT:
    case MSG_POS_CHANGE:
        return std::min<size_t>(9, max_len);
    case MSG_MOVE:
    case MSG_SWAP:
    case MSG_CHAINING:
        return std::min<size_t>(16, max_len);
    case MSG_BATTLE:
        return std::min<size_t>(26, max_len);
    case MSG_DRAW:
    case MSG_SHUFFLE_HAND:
    case MSG_SHUFFLE_EXTRA:
    case MSG_RANDOM_SELECTED: {
        r.ReadU8();
        const uint8_t cnt = r.ReadU8();
        r.Skip(4 * static_cast<size_t>(cnt));
        return r.Pos();
    }
    case MSG_SHUFFLE_SET_CARD: {
        r.ReadU8();
        const uint8_t cnt = r.ReadU8();
        r.Skip(8 * static_cast<size_t>(cnt));
        return r.Pos();
    }
    case MSG_CONFIRM_DECKTOP:
    case MSG_CONFIRM_EXTRATOP: {
        r.ReadU8();
        const uint8_t cnt = r.ReadU8();
        r.Skip(7 * static_cast<size_t>(cnt));
        return r.Pos();
    }
    case MSG_CONFIRM_CARDS: {
        r.ReadU8();
        r.ReadU8();
        const uint8_t cnt = r.ReadU8();
        r.Skip(7 * static_cast<size_t>(cnt));
        return r.Pos();
    }
    case MSG_TOSS_COIN:
    case MSG_TOSS_DICE: {
        r.ReadU8();
        const uint8_t cnt = r.ReadU8();
        r.Skip(cnt);
        return r.Pos();
    }
    case MSG_BECOME_TARGET: {
        const uint8_t cnt = r.ReadU8();
        r.Skip(4 * static_cast<size_t>(cnt));
        return r.Pos();
    }
    case kMsgTagSwapId: {
        // [playerid:u8][mcount:u8][ecount:u8][pcount:u8][hcount:u8][topcode:u32][hand*4][extra*4]
        r.ReadU8();
        r.ReadU8();
        const uint8_t ecount = r.ReadU8();
        r.ReadU8();
        const uint8_t hcount = r.ReadU8();
        r.ReadU32();
        r.Skip(4 * static_cast<size_t>(hcount));
        r.Skip(4 * static_cast<size_t>(ecount));
        return r.Pos();
    }
    case MSG_SUMMONED:
    case MSG_SPSUMMONED:
    case MSG_FLIPSUMMONED:
        return 0;
    case MSG_SELECT_IDLECMD: {
        r.ReadU8();
        for (int k = 0; k < 6; ++k) {
            const uint8_t cnt = r.ReadU8();
            r.Skip(static_cast<size_t>(cnt) * (k == 5 ? 11U : 7U));
        }
        r.Skip(3);
        return r.Pos();
    }
    case MSG_SELECT_BATTLECMD: {
        r.ReadU8();
        const uint8_t act_c = r.ReadU8();
        r.Skip(static_cast<size_t>(act_c) * 11U);
        const uint8_t atk_c = r.ReadU8();
        r.Skip(static_cast<size_t>(atk_c) * 8U);
        r.Skip(2);
        return r.Pos();
    }
    case MSG_SELECT_CHAIN: {
        r.ReadU8();
        const uint8_t cnt = r.ReadU8();
        r.Skip(9);
        r.Skip(static_cast<size_t>(cnt) * 14U);
        return r.Pos();
    }
    case MSG_SELECT_EFFECTYN:
        return std::min<size_t>(13, max_len);
    case MSG_SELECT_YESNO:
        return std::min<size_t>(5, max_len);
    case MSG_SELECT_OPTION: {
        r.ReadU8();
        const uint8_t cnt = r.ReadU8();
        r.Skip(4 * static_cast<size_t>(cnt));
        return r.Pos();
    }
    case MSG_SELECT_CARD:
    case MSG_SELECT_TRIBUTE: {
        r.Skip(4);
        const uint8_t cnt = r.ReadU8();
        r.Skip(8 * static_cast<size_t>(cnt));
        return r.Pos();
    }
    case MSG_SELECT_POSITION:
        return std::min<size_t>(6, max_len);
    case MSG_SELECT_PLACE:
    case MSG_SELECT_DISFIELD:
        return std::min<size_t>(6, max_len);
    case MSG_SELECT_UNSELECT_CARD: {
        r.Skip(5);
        const uint8_t sc = r.ReadU8();
        r.Skip(8 * static_cast<size_t>(sc));
        const uint8_t uc = r.ReadU8();
        r.Skip(8 * static_cast<size_t>(uc));
        return r.Pos();
    }
    case MSG_SORT_CARD: {
        r.ReadU8();
        const uint8_t cnt = r.ReadU8();
        r.Skip(7 * static_cast<size_t>(cnt));
        return r.Pos();
    }
    case MSG_SELECT_COUNTER: {
        r.Skip(5);
        const uint8_t cnt = r.ReadU8();
        r.Skip(9 * static_cast<size_t>(cnt));
        return r.Pos();
    }
    case MSG_SELECT_SUM: {
        r.Skip(8);
        const uint8_t mc = r.ReadU8();
        r.Skip(11 * static_cast<size_t>(mc));
        const uint8_t sc = r.ReadU8();
        r.Skip(11 * static_cast<size_t>(sc));
        return r.Pos();
    }
    case MSG_ANNOUNCE_RACE:
    case MSG_ANNOUNCE_ATTRIB:
        return std::min<size_t>(6, max_len);
    case MSG_ANNOUNCE_CARD:
    case MSG_ANNOUNCE_NUMBER: {
        r.ReadU8();
        const uint8_t cnt = r.ReadU8();
        r.Skip(4 * static_cast<size_t>(cnt));
        return r.Pos();
    }
    default:
        return max_len;
    }
}

bool IsDecisionMsgId(uint8_t msg) {
    switch (msg) {
    case MSG_SELECT_IDLECMD:
    case MSG_SELECT_BATTLECMD:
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
    case MSG_SELECT_COUNTER:
    case MSG_SELECT_SUM:
    case MSG_ANNOUNCE_RACE:
    case MSG_ANNOUNCE_ATTRIB:
    case MSG_ANNOUNCE_CARD:
    case MSG_ANNOUNCE_NUMBER:
    case MSG_ROCK_PAPER_SCISSORS:
        return true;
    default:
        return false;
    }
}

constexpr uint8_t kModeSingle = 0;
constexpr uint8_t kModeMatch = 1;
constexpr uint8_t kModeTag = 2;

std::string ModeToString(uint8_t mode) {
    if (mode == kModeMatch) return "match";
    if (mode == kModeTag) return "tag";
    return "single";
}

uint8_t DefaultModeFromString(const std::string& s) {
    std::string lower;
    lower.reserve(s.size());
    for (unsigned char ch : s) lower.push_back(static_cast<char>(std::tolower(ch)));
    if (lower == "match" || lower == "bo3" || lower == "m") return kModeMatch;
    if (lower == "tag" || lower == "2v2" || lower == "t") return kModeTag;
    return kModeSingle;
}

std::string TrimAscii(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

struct ParsedRoomCode {
    uint8_t mode = kModeSingle;
    std::string room_key;
};

ParsedRoomCode ParseRoomCode(const std::string& raw_pass, uint8_t default_mode) {
    const std::string trimmed = TrimAscii(raw_pass);
    if (trimmed.size() >= 2 && trimmed[1] == '#') {
        const char pfx = static_cast<char>(std::toupper(static_cast<unsigned char>(trimmed[0])));
        const std::string rest = trimmed.substr(2);
        if (pfx == 'S') return {kModeSingle, "S#" + rest};
        if (pfx == 'M') return {kModeMatch, "M#" + rest};
        if (pfx == 'T') return {kModeTag, "T#" + rest};
    }
    const char def_pfx = (default_mode == kModeMatch) ? 'M' : ((default_mode == kModeTag) ? 'T' : 'S');
    return {default_mode, std::string(1, def_pfx) + "#" + trimmed};
}

bool IsAiNickname(const std::string& name) {
    std::string lower;
    lower.reserve(name.size());
    for (unsigned char ch : name) lower.push_back(static_cast<char>(std::tolower(ch)));
    if (lower.rfind("ygo_ai", 0) == 0) return true;
    if (lower.find("[ai]") != std::string::npos) return true;
    return false;
}

void EmitLobbyJson(const nlohmann::json& j) {
    std::lock_guard<std::mutex> lock(g_host_env.io_mutex);
    std::cout << j.dump() << "\n" << std::flush;
}

constexpr uint32_t kYrp1Magic = 0x31707279U; // 'yrp1' little-endian
constexpr uint32_t kReplayTagFlag = 0x00000002U;

struct ReplayPlayerSnapshot {
    std::string name;
    std::vector<uint32_t> main;
    std::vector<uint32_t> extra;
};

void AppendU32Le(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFU));
}

std::string SanitizeReplayToken(const std::string& raw, size_t max_len = 24) {
    std::string out;
    out.reserve(std::min(raw.size(), max_len));
    for (unsigned char ch : raw) {
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
            (ch >= '0' && ch <= '9') || ch == '_' || ch == '-') {
            out.push_back(static_cast<char>(ch));
        } else if (!out.empty() && out.back() != '_') {
            out.push_back('_');
        }
        if (out.size() >= max_len) break;
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    if (out.empty()) out = "room";
    return out;
}

std::string FormatReplayTimestamp() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &tt);
#else
    localtime_r(&tt, &tm_buf);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S");
    return oss.str();
}

std::vector<uint8_t> BuildYrp1ReplayBytes(
    uint32_t version,
    bool tag_mode,
    uint32_t seed,
    uint32_t start_lp,
    uint32_t start_hand,
    uint32_t draw_count,
    uint32_t duel_opt,
    const std::vector<ReplayPlayerSnapshot>& players,
    const std::vector<std::vector<uint8_t>>& responses) {
    std::vector<uint8_t> payload;
    payload.reserve(1024 + responses.size() * 8);

    for (const auto& p : players) {
        std::vector<uint8_t> name_utf16 = EncodeUtf16Fixed(p.name, 40);
        payload.insert(payload.end(), name_utf16.begin(), name_utf16.end());
    }
    AppendU32Le(payload, start_lp);
    AppendU32Le(payload, start_hand);
    AppendU32Le(payload, draw_count);
    AppendU32Le(payload, duel_opt);

    for (const auto& p : players) {
        AppendU32Le(payload, static_cast<uint32_t>(p.main.size()));
        for (uint32_t code : p.main) AppendU32Le(payload, code);
        AppendU32Le(payload, static_cast<uint32_t>(p.extra.size()));
        for (uint32_t code : p.extra) AppendU32Le(payload, code);
    }

    for (const auto& resp : responses) {
        if (resp.empty() || resp.size() > 255U) continue;
        payload.push_back(static_cast<uint8_t>(resp.size()));
        payload.insert(payload.end(), resp.begin(), resp.end());
    }

    std::vector<uint8_t> out;
    out.reserve(32 + payload.size());
    AppendU32Le(out, kYrp1Magic);
    AppendU32Le(out, version);
    AppendU32Le(out, tag_mode ? kReplayTagFlag : 0U); // uncompressed standard yrp1
    AppendU32Le(out, seed);
    AppendU32Le(out, static_cast<uint32_t>(payload.size()));
    AppendU32Le(out, 0U); // hash
    out.insert(out.end(), 8, 0U); // lzma props (unused when uncompressed)
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

bool AtomicWriteReplayFile(
    const std::filesystem::path& target_path,
    const std::vector<uint8_t>& bytes,
    uint64_t seq,
    std::string* err_out) {
    std::error_code ec;
    if (target_path.has_parent_path()) {
        std::filesystem::create_directories(target_path.parent_path(), ec);
        if (ec) {
            if (err_out) *err_out = "create_directories failed: " + ec.message();
            return false;
        }
    }
    const std::filesystem::path tmp_path = target_path.string() + ".tmp." + std::to_string(seq);
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            if (err_out) *err_out = "open tmp replay failed: " + tmp_path.string();
            return false;
        }
        if (!bytes.empty()) {
            ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        }
        ofs.flush();
        if (!ofs.good()) {
            if (err_out) *err_out = "write tmp replay failed: " + tmp_path.string();
            ofs.close();
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
    }
    std::filesystem::remove(target_path, ec);
    ec.clear();
    std::filesystem::rename(tmp_path, target_path, ec);
    if (ec) {
        if (err_out) *err_out = "rename tmp replay failed: " + ec.message();
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
        return false;
    }
    return true;
}

struct LobbyClient {
    SocketHandle fd = kInvalidSocket;
    std::string name = "Player";
    int seat = -1; // 0..max_seats-1 or -1 for observer
    bool is_host = false;
    bool is_ai = false;
    bool ready = false;
    bool has_deck = false;
    bool joined = false;
    bool closed = false;
    ParsedLobbyDeck deck;
    uint8_t hand_choice = 0; // YGOPro wire: 1=scissors, 2=rock, 3=paper
    uint8_t tp_choice = 0;
    bool side_done = false;
};

struct LobbyRoom {
    std::string room_key;
    uint8_t mode = kModeSingle; // 0=single, 1=match, 2=tag
    std::mutex pending_mutex;
    std::vector<std::unique_ptr<LobbyClient>> pending_clients;
    std::atomic<int> human_count{0};
    std::atomic<int> ai_count{0};
    std::atomic<int> max_seats{2};
    std::atomic<bool> in_duel{false};
    std::atomic<bool> done{false};
};

} // namespace

int RunTcpLobbyMode(const TcpLobbyConfig& cfg) {
    if (!EnsureHostEnvLoaded(cfg.cdb_path, cfg.script_dir, cfg.extra_script_dir, cfg.overlay_cdbs, cfg.extra_script_dirs)) {
        EmitLobbyJson({{"ok", false}, {"error", "Failed to load cards.cdb: " + cfg.cdb_path}});
        return 1;
    }

    // Register ygopro-core callbacks once before spawning any room threads.
    set_card_reader(HostCardReader);
    set_script_reader(HostScriptReader);
    set_message_handler(HostMessageHandler);

    ScopedWsa wsa;
    if (!wsa.ok) {
        EmitLobbyJson({{"ok", false}, {"error", "WSAStartup failed"}});
        return 1;
    }

    ScopedSocket listen_sock(socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
    if (!listen_sock.Valid()) {
        EmitLobbyJson({{"ok", false}, {"error", "socket() failed"}});
        return 1;
    }
    int reuse = 1;
    setsockopt(listen_sock.fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg.port);
    if (cfg.bind_addr == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (inet_pton(AF_INET, cfg.bind_addr.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }
    if (bind(listen_sock.fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        listen(listen_sock.fd, 32) != 0) {
        EmitLobbyJson({{"ok", false}, {"error", "bind/listen failed on " + cfg.bind_addr + ":" + std::to_string(cfg.port)}});
        return 1;
    }

    const uint8_t default_mode = cfg.tag_mode ? kModeTag : DefaultModeFromString(cfg.default_mode);
    EmitLobbyJson({
        {"event", "lobby_ready"},
        {"ok", true},
        {"bind", cfg.bind_addr},
        {"port", cfg.port},
        {"multi_room", true},
        {"default_mode", ModeToString(default_mode)},
        {"prefixes", {"S#", "M#", "T#"}},
        {"ai_auto_yield", true},
        {"auto_start", cfg.auto_start_when_all_ready}
    });

    std::atomic<bool> stop_flag{false};
    std::atomic<uint32_t> completed_duels{0};
    std::atomic<uint64_t> replay_seq{0};
    std::mutex rooms_mutex;
    std::mutex dump_rooms_mutex;
    std::unordered_map<std::string, std::shared_ptr<LobbyRoom>> rooms;
    std::vector<std::thread> room_threads;
    std::mutex threads_mutex;

    const std::filesystem::path lobby_rooms_path = [&]() {
        if (!cfg.replay_dir.empty()) {
            const std::filesystem::path base(cfg.replay_dir);
            if (base.has_parent_path() && !base.parent_path().empty()) {
                return base.parent_path() / "lobby_rooms.json";
            }
        }
        return std::filesystem::path("data/replays/lobby_rooms.json");
    }();

    auto dump_lobby_rooms_json = [&]() {
        nlohmann::json arr = nlohmann::json::array();
        {
            std::lock_guard<std::mutex> lock(rooms_mutex);
            for (const auto& kv : rooms) {
                const auto& r = kv.second;
                if (!r || r->done.load()) continue;
                arr.push_back({
                    {"room_key", r->room_key},
                    {"mode", ModeToString(r->mode)},
                    {"human_count", r->human_count.load()},
                    {"ai_count", r->ai_count.load()},
                    {"max_seats", r->max_seats.load()},
                    {"in_duel", r->in_duel.load()}
                });
            }
        }
        const nlohmann::json doc = {
            {"ok", true},
            {"port", cfg.port},
            {"updated_at", static_cast<int64_t>(std::time(nullptr))},
            {"rooms", std::move(arr)}
        };
        std::lock_guard<std::mutex> dlock(dump_rooms_mutex);
        std::error_code ec;
        if (lobby_rooms_path.has_parent_path()) {
            std::filesystem::create_directories(lobby_rooms_path.parent_path(), ec);
        }
        std::filesystem::path tmp = lobby_rooms_path;
        tmp += ".tmp";
        {
            std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
            if (!ofs.is_open()) return;
            const std::string text = doc.dump();
            ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
            ofs.flush();
        }
#ifdef _WIN32
        MoveFileExA(tmp.string().c_str(), lobby_rooms_path.string().c_str(), MOVEFILE_REPLACE_EXISTING);
#else
        std::filesystem::rename(tmp, lobby_rooms_path, ec);
#endif
    };
    dump_lobby_rooms_json();

    auto run_room_loop = [&](std::shared_ptr<LobbyRoom> room) {
        const bool tag_mode = (room->mode == kModeTag);
        const bool match_mode = (room->mode == kModeMatch);
        const int max_seats = tag_mode ? 4 : 2;
        const uint32_t eff_lp = (cfg.start_lp > 0) ? cfg.start_lp : (tag_mode ? 16000U : 8000U);
        const uint32_t duel_opt = (5U << 16) | (tag_mode ? DUEL_TAG_MODE : 0U);

        std::vector<std::unique_ptr<LobbyClient>> clients;
        std::random_device rd;
        std::seed_seq rng_seed{
            rd(),
            rd(),
            static_cast<uint32_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count()),
            static_cast<uint32_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count() >> 32),
            static_cast<uint32_t>(std::hash<std::string>{}(room->room_key)),
            static_cast<uint32_t>(reinterpret_cast<std::uintptr_t>(room.get())),
        };
        std::mt19937 rng(rng_seed);

        auto send_type_change = [&](LobbyClient& c) {
            const uint8_t seat_code = (c.seat >= 0) ? static_cast<uint8_t>(c.seat & 0x0FU) : 0x07U;
            const uint8_t val = static_cast<uint8_t>((c.is_host ? 0x10U : 0x00U) | seat_code);
            if (!SendFrame(c.fd, kStocTypeChange, &val, 1)) c.closed = true;
        };

        auto broadcast = [&](uint8_t proto, const uint8_t* data, size_t len, const LobbyClient* skip = nullptr) {
            for (auto& cp : clients) {
                if (cp->closed || !cp->joined || cp.get() == skip) continue;
                if (!SendFrame(cp->fd, proto, data, len)) cp->closed = true;
            }
        };

        auto broadcast_system_chat = [&](const std::string& text) {
            std::vector<uint8_t> chat;
            chat.push_back(0x10);
            chat.push_back(0x00);
            std::vector<uint8_t> msg = EncodeUtf16Fixed(text, 256);
            chat.insert(chat.end(), msg.begin(), msg.end());
            broadcast(kStocChat, chat.data(), chat.size());
        };

        auto broadcast_watch_count = [&]() {
            uint16_t wc = 0;
            for (auto& cp : clients) {
                if (!cp->closed && cp->joined && cp->seat < 0) ++wc;
            }
            broadcast(kStocHsWatchChange, reinterpret_cast<const uint8_t*>(&wc), 2);
        };

        auto broadcast_player_enter = [&](const LobbyClient& who) {
            if (who.seat < 0) return;
            std::vector<uint8_t> pkt = EncodeUtf16Fixed(who.name, 40);
            pkt.push_back(static_cast<uint8_t>(who.seat & 0x0FU));
            broadcast(kStocHsPlayerEnter, pkt.data(), pkt.size());
        };

        auto broadcast_player_change = [&](int seat, uint8_t state_code) {
            if (seat < 0) return;
            const uint8_t val = static_cast<uint8_t>(((seat & 0x0F) << 4) | (state_code & 0x0F));
            broadcast(kStocHsPlayerChange, &val, 1);
        };

        auto get_seat_client = [&](int seat) -> LobbyClient* {
            for (auto& cp : clients) {
                if (!cp->closed && cp->joined && cp->seat == seat) return cp.get();
            }
            return nullptr;
        };

        auto find_first_empty_seat = [&]() -> int {
            for (int s = 0; s < max_seats; ++s) {
                if (!get_seat_client(s)) return s;
            }
            return -1;
        };

        auto ensure_host = [&]() -> LobbyClient* {
            LobbyClient* cur_host = nullptr;
            LobbyClient* seated_human = nullptr;
            LobbyClient* seated_any = nullptr;
            LobbyClient* any_cli = nullptr;
            for (auto& cp : clients) {
                if (cp->closed || !cp->joined) continue;
                if (!any_cli) any_cli = cp.get();
                if (cp->is_host && !cur_host) cur_host = cp.get();
                if (cp->seat >= 0) {
                    if (!seated_any) seated_any = cp.get();
                    if (!cp->is_ai && !seated_human) seated_human = cp.get();
                }
            }
            // Always prefer a seated human as room host (hand over from AI seamlessly)
            LobbyClient* desired = seated_human ? seated_human : (seated_any ? seated_any : any_cli);
            if (!desired) return nullptr;
            if (cur_host == desired) return nullptr;
            if (cur_host) {
                cur_host->is_host = false;
                send_type_change(*cur_host);
            }
            desired->is_host = true;
            send_type_change(*desired);
            return desired;
        };

        auto try_yield_ai_seat = [&](LobbyClient& newcomer) -> int {
            if (newcomer.is_ai) return -1;
            // Prefer yielding highest-numbered AI seat (e.g. P1 in single, P3..P0 in tag)
            for (int s = max_seats - 1; s >= 0; --s) {
                LobbyClient* occupant = get_seat_client(s);
                if (occupant && occupant->is_ai && occupant != &newcomer) {
                    const int yielded_seat = occupant->seat;
                    const bool was_host = occupant->is_host;
                    occupant->seat = -1;
                    occupant->ready = false;
                    occupant->is_host = false;
                    broadcast_player_change(yielded_seat, kPlayerChangeObserve);
                    if (was_host) {
                        newcomer.is_host = true;
                    }
                    send_type_change(*occupant);
                    broadcast_watch_count();
                    const std::string notice = "[AI] " + occupant->name + " 已自动让位给 " + newcomer.name + "，转为观战学习模式";
                    broadcast_system_chat(notice);
                    EmitLobbyJson({
                        {"event", "ai_yielded"},
                        {"room", room->room_key},
                        {"mode", ModeToString(room->mode)},
                        {"ai", occupant->name},
                        {"human", newcomer.name},
                        {"seat", yielded_seat}
                    });
                    return yielded_seat;
                }
            }
            return -1;
        };

        auto send_join_game = [&](LobbyClient& c) {
            // Exact YGOPro HostInfo layout (20 bytes):
            //   0..3 lflist(u32), 4 rule(u8), 5 mode(u8), 6 duel_rule(u8),
            //   7 no_check_deck(u8), 8 no_shuffle_deck(u8), 9..11 pad,
            //   12..15 start_lp(i32), 16 start_hand(u8), 17 draw_count(u8), 18..19 time_limit(u16)
            uint8_t hi[20]{};
            hi[4] = 0;
            hi[5] = room->mode; // 0=Single, 1=Match (BO3), 2=Tag (2v2)
            hi[6] = 5;          // duel_rule = Master Rule 2020 (5)
            hi[7] = 1;          // no_check_deck = 1
            hi[8] = 0;          // no_shuffle_deck = 0 (shuffle deck normally!)
            std::memcpy(hi + 12, &eff_lp, 4);
            hi[16] = static_cast<uint8_t>(cfg.start_hand);
            hi[17] = static_cast<uint8_t>(cfg.draw_count);
            std::memcpy(hi + 18, &cfg.time_limit, 2);
            if (!SendFrame(c.fd, kStocJoinGame, hi, sizeof(hi))) c.closed = true;
        };

        auto admit_client = [&](std::unique_ptr<LobbyClient> cli_u, bool allow_ai_yield) {
            LobbyClient& c = *cli_u;
            c.joined = true;
            c.seat = find_first_empty_seat();
            if (c.seat < 0 && allow_ai_yield && !c.is_ai) {
                c.seat = try_yield_ai_seat(c);
            }
            clients.push_back(std::move(cli_u));
            LobbyClient& ref = *clients.back();
            send_join_game(ref);
            LobbyClient* host_updated = ensure_host();
            if (host_updated != &ref) {
                send_type_change(ref);
            }
            for (auto& other : clients) {
                if (other->closed || !other->joined || other->seat < 0 || other.get() == &ref) continue;
                std::vector<uint8_t> pkt = EncodeUtf16Fixed(other->name, 40);
                pkt.push_back(static_cast<uint8_t>(other->seat & 0x0FU));
                SendFrame(ref.fd, kStocHsPlayerEnter, pkt.data(), pkt.size());
                const uint8_t ch = static_cast<uint8_t>(
                    ((other->seat & 0x0F) << 4) | (other->ready ? kPlayerChangeReady : kPlayerChangeNotReady));
                SendFrame(ref.fd, kStocHsPlayerChange, &ch, 1);
            }
            if (ref.seat >= 0) {
                broadcast_player_enter(ref);
                broadcast_player_change(ref.seat, kPlayerChangeNotReady);
            }
            broadcast_watch_count();
        };

        auto update_room_counts = [&]() {
            int hc = 0;
            int ac = 0;
            for (const auto& cp : clients) {
                if (cp->closed || !cp->joined) continue;
                if (cp->is_ai) ++ac;
                else ++hc;
            }
            room->human_count.store(hc);
            room->ai_count.store(ac);
            dump_lobby_rooms_json();
        };

        auto drain_pending = [&](bool allow_ai_yield = false) {
            std::vector<std::unique_ptr<LobbyClient>> incoming;
            {
                std::lock_guard<std::mutex> lock(room->pending_mutex);
                incoming.swap(room->pending_clients);
            }
            if (incoming.empty()) return;
            for (auto& c : incoming) {
                admit_client(std::move(c), allow_ai_yield);
            }
            update_room_counts();
        };

        auto all_seats_ready = [&]() -> bool {
            for (int s = 0; s < max_seats; ++s) {
                LobbyClient* sc = get_seat_client(s);
                if (!sc || !sc->ready || !sc->has_deck) return false;
            }
            return true;
        };

        auto cleanup_closed = [&]() {
            bool changed = false;
            for (auto it = clients.begin(); it != clients.end(); ) {
                if ((*it)->closed) {
                    const int old_seat = (*it)->seat;
                    const bool was_joined = (*it)->joined;
                    CloseSocketHandle((*it)->fd);
                    it = clients.erase(it);
                    changed = true;
                    if (was_joined && old_seat >= 0) {
                        broadcast_player_change(old_seat, kPlayerChangeLeave);
                    }
                } else {
                    ++it;
                }
            }
            if (changed) {
                ensure_host();
                broadcast_watch_count();
                update_room_counts();
            }
        };

        auto handle_lobby_packet = [&](LobbyClient& c, uint8_t proto, const std::vector<uint8_t>& payload, bool& start_requested) {
            switch (proto) {
            case kCtosUpdateDeck: {
                ParsedLobbyDeck parsed;
                if (ParseUpdateDeckPayload(payload, parsed)) {
                    c.deck = std::move(parsed);
                    c.has_deck = true;
                }
                break;
            }
            case kCtosHsReady: {
                if (c.seat >= 0 && c.has_deck) {
                    c.ready = true;
                    broadcast_player_change(c.seat, kPlayerChangeReady);
                } else if (c.seat >= 0) {
                    broadcast_player_change(c.seat, kPlayerChangeNotReady);
                }
                break;
            }
            case kCtosHsNotReady: {
                if (c.seat >= 0) {
                    c.ready = false;
                    broadcast_player_change(c.seat, kPlayerChangeNotReady);
                }
                break;
            }
            case kCtosHsToObserver: {
                if (c.seat >= 0) {
                    const int old = c.seat;
                    c.seat = -1;
                    c.ready = false;
                    broadcast_player_change(old, kPlayerChangeObserve);
                    send_type_change(c);
                    broadcast_watch_count();
                }
                break;
            }
            case kCtosHsToDuelist: {
                const int old = c.seat;
                int target = -1;
                if (old >= 0) {
                    for (int off = 1; off < max_seats; ++off) {
                        const int cand = (old + off) % max_seats;
                        if (!get_seat_client(cand)) { target = cand; break; }
                    }
                } else {
                    target = find_first_empty_seat();
                    if (target < 0 && !c.is_ai) {
                        target = try_yield_ai_seat(c);
                    }
                }
                if (target >= 0) {
                    c.seat = target;
                    c.ready = false;
                    if (old >= 0) broadcast_player_change(old, kPlayerChangeLeave);
                    send_type_change(c);
                    broadcast_player_enter(c);
                    broadcast_player_change(target, kPlayerChangeNotReady);
                    broadcast_watch_count();
                }
                break;
            }
            case kCtosHsStart: {
                if (c.is_host && all_seats_ready()) start_requested = true;
                break;
            }
            case kCtosLeaveGame: {
                c.closed = true;
                break;
            }
            case kCtosChat: {
                std::vector<uint8_t> chat(2 + payload.size(), 0);
                const uint16_t sender = (c.seat >= 0) ? static_cast<uint16_t>(c.seat) : 0x10U;
                std::memcpy(chat.data(), &sender, 2);
                if (!payload.empty()) std::memcpy(chat.data() + 2, payload.data(), payload.size());
                broadcast(kStocChat, chat.data(), chat.size());
                break;
            }
            default:
                break;
            }
        };

        auto empty_since = std::chrono::steady_clock::now();
        while (!stop_flag.load()) {
            // ---- Phase 1: Lobby wait ----
            bool start_requested = false;
            auto all_ready_since = std::chrono::steady_clock::time_point::max();
            while (!start_requested && !stop_flag.load()) {
                drain_pending(true);
                std::vector<SocketHandle> watch_fds;
                for (auto& cp : clients) if (!cp->closed) watch_fds.push_back(cp->fd);
                if (watch_fds.empty()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    drain_pending(true);
                    if (clients.empty()) {
                        const auto idle_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - empty_since).count();
                        if (idle_ms >= 2000) {
                            goto room_exit;
                        }
                        continue;
                    }
                } else {
                    empty_since = std::chrono::steady_clock::now();
                }
                std::vector<SocketHandle> readable;
                WaitReadable(watch_fds, 150U, readable);
                for (SocketHandle fd : readable) {
                    for (auto& cp : clients) {
                        if (cp->fd == fd && !cp->closed) {
                            uint8_t proto = 0;
                            std::vector<uint8_t> payload;
                            if (!RecvFrame(cp->fd, proto, payload)) {
                                cp->closed = true;
                            } else {
                                handle_lobby_packet(*cp, proto, payload, start_requested);
                            }
                            break;
                        }
                    }
                }
                cleanup_closed();
                if (cfg.auto_start_when_all_ready && all_seats_ready()) {
                    if (all_ready_since == std::chrono::steady_clock::time_point::max()) {
                        all_ready_since = std::chrono::steady_clock::now();
                    } else if (std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now() - all_ready_since).count() >= 600) {
                        start_requested = true;
                    }
                } else {
                    all_ready_since = std::chrono::steady_clock::time_point::max();
                }
            }
            if (stop_flag.load()) break;

            LobbyClient* t0_a = get_seat_client(0);
            LobbyClient* t0_b = tag_mode ? get_seat_client(1) : nullptr;
            LobbyClient* t1_a = get_seat_client(tag_mode ? 2 : 1);
            LobbyClient* t1_b = tag_mode ? get_seat_client(3) : nullptr;
            if (!t0_a || !t1_a || (tag_mode && (!t0_b || !t1_b))) continue;

            // ---- Phase 2: Start duel UI first, then RPS & TP (captains) ----
            // Match official YGOPro SingleDuel::StartDuel wire order:
            //   1) STOC_DUEL_START  (hides lobby / "exit" panel on YGOMobile & classic YGOPro)
            //   2) STOC_DECK_COUNT  (initializes deck/extra/side counts)
            //   3) STOC_SELECT_HAND (shows rock-paper-scissors hands cleanly on the field)
            room->in_duel.store(true);
            dump_lobby_rooms_json();
            broadcast(kStocDuelStart, nullptr, 0);
            {
                const uint16_t dc_t0[6] = {
                    static_cast<uint16_t>(t0_a->deck.main.size()),
                    static_cast<uint16_t>(t0_a->deck.extra.size()),
                    static_cast<uint16_t>(t0_a->deck.side.size()),
                    static_cast<uint16_t>(t1_a->deck.main.size()),
                    static_cast<uint16_t>(t1_a->deck.extra.size()),
                    static_cast<uint16_t>(t1_a->deck.side.size()),
                };
                const uint16_t dc_t1[6] = {dc_t0[3], dc_t0[4], dc_t0[5], dc_t0[0], dc_t0[1], dc_t0[2]};
                for (auto& cp : clients) {
                    if (cp->closed || !cp->joined) continue;
                    const int team = (cp->seat >= 0) ? SeatToTeam(cp->seat, tag_mode) : -1;
                    const uint16_t* dc = (team == 1) ? dc_t1 : dc_t0;
                    if (!SendFrame(cp->fd, kStocDeckCount, reinterpret_cast<const uint8_t*>(dc), 12)) cp->closed = true;
                }
            }

            int rps_winner_team = -1;
            bool aborted_pre = false;
            while (rps_winner_team < 0 && !aborted_pre && !stop_flag.load()) {
                t0_a->hand_choice = 0;
                t1_a->hand_choice = 0;
                if (!SendFrame(t0_a->fd, kStocSelectHand, nullptr, 0)) { t0_a->closed = true; aborted_pre = true; break; }
                if (!SendFrame(t1_a->fd, kStocSelectHand, nullptr, 0)) { t1_a->closed = true; aborted_pre = true; break; }
                while ((t0_a->hand_choice == 0 || t1_a->hand_choice == 0) && !aborted_pre && !stop_flag.load()) {
                    drain_pending();
                    std::vector<SocketHandle> fds;
                    for (auto& cp : clients) if (!cp->closed) fds.push_back(cp->fd);
                    std::vector<SocketHandle> ready;
                    WaitReadable(fds, 150U, ready);
                    for (SocketHandle fd : ready) {
                        for (auto& cp : clients) {
                            if (cp->fd == fd && !cp->closed) {
                                uint8_t proto = 0;
                                std::vector<uint8_t> payload;
                                if (!RecvFrame(cp->fd, proto, payload)) {
                                    cp->closed = true;
                                    if (cp.get() == t0_a || cp.get() == t1_a || cp.get() == t0_b || cp.get() == t1_b) aborted_pre = true;
                                } else if (proto == kCtosHandResult && !payload.empty()) {
                                    const uint8_t h = static_cast<uint8_t>(std::clamp<int>(payload[0], 1, 3));
                                    if (cp.get() == t0_a || cp.get() == t1_a) cp->hand_choice = h;
                                }
                                break;
                            }
                        }
                    }
                }
                if (aborted_pre || stop_flag.load()) break;
                const uint8_t h0 = t0_a->hand_choice;
                const uint8_t h1 = t1_a->hand_choice;
                uint8_t hr0[2] = {h0, h1};
                uint8_t hr1[2] = {h1, h0};
                SendFrame(t0_a->fd, kStocHandResult, hr0, 2);
                if (t0_b) SendFrame(t0_b->fd, kStocHandResult, hr0, 2);
                SendFrame(t1_a->fd, kStocHandResult, hr1, 2);
                if (t1_b) SendFrame(t1_b->fd, kStocHandResult, hr1, 2);
                for (auto& cp : clients) if (!cp->closed && cp->joined && cp->seat < 0) SendFrame(cp->fd, kStocHandResult, hr0, 2);
                if (h0 == h1) continue;
                // YGOPro/MDPro3 official wire mapping: 1=scissors, 2=rock, 3=paper
                const bool t0_wins = (h0 == 1 && h1 == 3) || (h0 == 2 && h1 == 1) || (h0 == 3 && h1 == 2);
                rps_winner_team = t0_wins ? 0 : 1;
                EmitLobbyJson({
                    {"event", "rps_result"},
                    {"room", room->room_key},
                    {"h0", h0},
                    {"h1", h1},
                    {"winner_team", rps_winner_team}
                });
            }
            if (aborted_pre || stop_flag.load()) {
                room->in_duel.store(false);
                dump_lobby_rooms_json();
                if (!stop_flag.load()) {
                    broadcast(kStocDuelEnd, nullptr, 0);
                    for (auto& cp : clients) {
                        if (!cp->closed && cp->joined && cp->seat >= 0) {
                            cp->ready = false;
                            broadcast_player_change(cp->seat, kPlayerChangeNotReady);
                        }
                    }
                }
                cleanup_closed();
                continue;
            }

            auto ask_tp = [&](LobbyClient* picker, int picker_team) -> int {
                picker->tp_choice = 255;
                if (!SendFrame(picker->fd, kStocSelectTp, nullptr, 0)) { picker->closed = true; return -1; }
                while (picker->tp_choice == 255 && !stop_flag.load()) {
                    drain_pending();
                    std::vector<SocketHandle> fds;
                    for (auto& cp : clients) if (!cp->closed) fds.push_back(cp->fd);
                    std::vector<SocketHandle> ready;
                    WaitReadable(fds, 150U, ready);
                    for (SocketHandle fd : ready) {
                        for (auto& cp : clients) {
                            if (cp->fd == fd && !cp->closed) {
                                uint8_t proto = 0;
                                std::vector<uint8_t> payload;
                                if (!RecvFrame(cp->fd, proto, payload)) {
                                    cp->closed = true;
                                    if (cp.get() == t0_a || cp.get() == t1_a || cp.get() == t0_b || cp.get() == t1_b) return -1;
                                } else if (proto == kCtosTpResult && !payload.empty() && cp.get() == picker) {
                                    picker->tp_choice = (payload[0] != 0) ? 1 : 0;
                                }
                                break;
                            }
                        }
                    }
                }
                if (picker->tp_choice == 255) return -1;
                return (picker->tp_choice == 1) ? picker_team : (1 - picker_team);
            };

            int first_team = ask_tp((rps_winner_team == 0) ? t0_a : t1_a, rps_winner_team);
            if (first_team < 0) {
                room->in_duel.store(false);
                dump_lobby_rooms_json();
                if (!stop_flag.load()) {
                    broadcast(kStocDuelEnd, nullptr, 0);
                    for (auto& cp : clients) {
                        if (!cp->closed && cp->joined && cp->seat >= 0) {
                            cp->ready = false;
                            broadcast_player_change(cp->seat, kPlayerChangeNotReady);
                        }
                    }
                }
                cleanup_closed();
                continue;
            }

            // ---- Phase 3: Match / Single / Tag duel loop ----
            int match_wins[2] = {0, 0};
            int games_played = 0;
            uint32_t total_steps = 0;
            bool match_aborted = false;
            nlohmann::json saved_replays = nlohmann::json::array();
            LobbyClient* team_members[2][2] = {{t0_a, t0_b}, {t1_a, t1_b}};

            while (!stop_flag.load() && !match_aborted) {
                const int second_team = 1 - first_team;
                uint8_t core_of_team[2]{};
                core_of_team[first_team] = 0;
                core_of_team[second_team] = 1;
                int active_idx[2] = {0, 0};

                auto active_client_for_core = [&](uint8_t core_p) -> LobbyClient* {
                    const int team = (core_p == 0) ? first_team : second_team;
                    LobbyClient* c = team_members[team][active_idx[core_p & 1]];
                    return c ? c : team_members[team][0];
                };
                auto viewer_for_client = [&](const LobbyClient& c) -> uint8_t {
                    if (c.seat < 0) return 2U;
                    const int team = SeatToTeam(c.seat, tag_mode);
                    if (team < 0) return 2U;
                    return core_of_team[team];
                };

                // Game 1 already sent STOC_DUEL_START + STOC_DECK_COUNT before RPS (Phase 2).
                // Subsequent Match (BO3) games resend them after side-decking.
                if (games_played > 0) {
                    broadcast(kStocDuelStart, nullptr, 0);
                    LobbyClient* p0_m = team_members[first_team][0];
                    LobbyClient* p1_m = team_members[second_team][0];
                    const uint16_t dc_t0[6] = {
                        static_cast<uint16_t>(p0_m->deck.main.size()),
                        static_cast<uint16_t>(p0_m->deck.extra.size()),
                        static_cast<uint16_t>(p0_m->deck.side.size()),
                        static_cast<uint16_t>(p1_m->deck.main.size()),
                        static_cast<uint16_t>(p1_m->deck.extra.size()),
                        static_cast<uint16_t>(p1_m->deck.side.size()),
                    };
                    const uint16_t dc_t1[6] = {dc_t0[3], dc_t0[4], dc_t0[5], dc_t0[0], dc_t0[1], dc_t0[2]};
                    for (auto& cp : clients) {
                        if (cp->closed || !cp->joined) continue;
                        const uint8_t v = viewer_for_client(*cp);
                        const uint16_t* dc = (v == 1) ? dc_t1 : dc_t0;
                        if (!SendFrame(cp->fd, kStocDeckCount, reinterpret_cast<const uint8_t*>(dc), 12)) cp->closed = true;
                    }
                }

                const uint32_t seed = rng();
                std::mt19937 deck_shuffle_rng(seed ^ 0x9E3779B9U);
                std::vector<ReplayPlayerSnapshot> replay_players;
                std::vector<std::vector<uint8_t>> recorded_responses;
                {
                    const int ordered_teams[2] = {first_team, second_team};
                    for (int ti = 0; ti < 2; ++ti) {
                        const int team = ordered_teams[ti];
                        LobbyClient* c_main = team_members[team][0];
                        ReplayPlayerSnapshot snap_main;
                        snap_main.name = c_main ? c_main->name : ("Player" + std::to_string(ti));
                        if (c_main) {
                            snap_main.main = c_main->deck.main;
                            std::shuffle(snap_main.main.begin(), snap_main.main.end(), deck_shuffle_rng);
                            snap_main.extra = c_main->deck.extra;
                        }
                        replay_players.push_back(std::move(snap_main));
                        if (tag_mode) {
                            LobbyClient* c_tag = team_members[team][1];
                            ReplayPlayerSnapshot snap_tag;
                            snap_tag.name = c_tag ? c_tag->name : ("TagPartner" + std::to_string(ti));
                            if (c_tag) {
                                snap_tag.main = c_tag->deck.main;
                                std::shuffle(snap_tag.main.begin(), snap_tag.main.end(), deck_shuffle_rng);
                                snap_tag.extra = c_tag->deck.extra;
                            }
                            replay_players.push_back(std::move(snap_tag));
                        }
                    }
                }
                intptr_t pduel = create_duel(seed);
                if (pduel == 0) { match_aborted = true; break; }
                set_player_info(pduel, 0, eff_lp, cfg.start_hand, cfg.draw_count);
                set_player_info(pduel, 1, eff_lp, cfg.start_hand, cfg.draw_count);
                for (int core_p = 0; core_p < 2; ++core_p) {
                    const size_t main_idx = static_cast<size_t>(tag_mode ? (core_p * 2) : core_p);
                    const ReplayPlayerSnapshot& rp_main = replay_players[main_idx];
                    for (auto it = rp_main.main.rbegin(); it != rp_main.main.rend(); ++it) {
                        new_card(pduel, *it, static_cast<uint8_t>(core_p), static_cast<uint8_t>(core_p), LOCATION_DECK, 0, POS_FACEDOWN_DEFENSE);
                    }
                    for (auto it = rp_main.extra.rbegin(); it != rp_main.extra.rend(); ++it) {
                        new_card(pduel, *it, static_cast<uint8_t>(core_p), static_cast<uint8_t>(core_p), LOCATION_EXTRA, 0, POS_FACEDOWN_DEFENSE);
                    }
                    if (tag_mode && (main_idx + 1) < replay_players.size()) {
                        const ReplayPlayerSnapshot& rp_tag = replay_players[main_idx + 1];
                        for (auto it = rp_tag.main.rbegin(); it != rp_tag.main.rend(); ++it) {
                            new_tag_card(pduel, *it, static_cast<uint8_t>(core_p), LOCATION_DECK);
                        }
                        for (auto it = rp_tag.extra.rbegin(); it != rp_tag.extra.rend(); ++it) {
                            new_tag_card(pduel, *it, static_cast<uint8_t>(core_p), LOCATION_EXTRA);
                        }
                    }
                }
                start_duel(pduel, duel_opt);

                for (auto& cp : clients) {
                    if (cp->closed || !cp->joined) continue;
                    const uint8_t v = viewer_for_client(*cp);
                    std::vector<uint8_t> start_body(18, 0);
                    start_body[0] = (v == 0) ? 0x00 : ((v == 1) ? 0x01 : 0x10);
                    start_body[1] = 0x05;
                    const int32_t lp_val = static_cast<int32_t>(eff_lp);
                    std::memcpy(start_body.data() + 2, &lp_val, 4);
                    std::memcpy(start_body.data() + 6, &lp_val, 4);
                    const uint16_t d0m = static_cast<uint16_t>(team_members[first_team][0]->deck.main.size());
                    const uint16_t d0e = static_cast<uint16_t>(team_members[first_team][0]->deck.extra.size());
                    const uint16_t d1m = static_cast<uint16_t>(team_members[second_team][0]->deck.main.size());
                    const uint16_t d1e = static_cast<uint16_t>(team_members[second_team][0]->deck.extra.size());
                    std::memcpy(start_body.data() + 10, &d0m, 2);
                    std::memcpy(start_body.data() + 12, &d0e, 2);
                    std::memcpy(start_body.data() + 14, &d1m, 2);
                    std::memcpy(start_body.data() + 16, &d1e, 2);
                    if (!SendGameMsg(cp->fd, kMsgStartId, start_body.data(), start_body.size())) cp->closed = true;
                }

                std::vector<uint8_t> msg_buf(0x20000);
                bool game_ended = false;
                int game_win_team = -1;
                uint8_t last_decision_core_p = 0;
                uint32_t retry_streak = 0;
                uint32_t game_steps = 0;

                auto broadcast_msg_sanitized = [&](uint8_t msg_id, const uint8_t* raw_body, size_t body_len) {
                    for (auto& cp : clients) {
                        if (cp->closed || !cp->joined) continue;
                        std::vector<uint8_t> body(raw_body, raw_body + body_len);
                        SanitizeMsgForViewer(msg_id, body, viewer_for_client(*cp));
                        if (!SendGameMsg(cp->fd, msg_id, body.data(), body.size())) cp->closed = true;
                    }
                };
                auto refresh_all_updates = [&]() {
                    for (auto& cp : clients) {
                        if (cp->closed || !cp->joined) continue;
                        SendUpdateDataForViewer(cp->fd, pduel, viewer_for_client(*cp), nullptr);
                    }
                };
                auto wait_response_from = [&](LobbyClient* target, uint8_t core_p) -> bool {
                    // Standard YGOPro STOC_TimeLimit layout: [player:u8][pad:u8=0][left_time:u16 LE] (4 bytes)
                    uint8_t tl[4]{};
                    tl[0] = core_p;
                    std::memcpy(tl + 2, &cfg.time_limit, 2);
                    broadcast(kStocTimeLimit, tl, sizeof(tl));
                    while (!game_ended && !stop_flag.load()) {
                        drain_pending();
                        if (!target || target->closed) { game_ended = true; match_aborted = true; return false; }
                        std::vector<SocketHandle> fds;
                        for (auto& cp : clients) if (!cp->closed) fds.push_back(cp->fd);
                        std::vector<SocketHandle> ready;
                        WaitReadable(fds, 150U, ready);
                        for (SocketHandle fd : ready) {
                            for (auto& cp : clients) {
                                if (cp->fd == fd && !cp->closed) {
                                    uint8_t proto = 0;
                                    std::vector<uint8_t> payload;
                                    if (!RecvFrame(cp->fd, proto, payload)) {
                                        cp->closed = true;
                                        if (cp.get() == target || cp->seat >= 0) {
                                            game_ended = true;
                                            match_aborted = true;
                                            return false;
                                        }
                                    } else if (proto == kCtosResponse && cp.get() == target) {
                                        if (!payload.empty() && payload.size() <= 255U) {
                                            recorded_responses.push_back(payload);
                                        }
                                        ApplyRawResponse(pduel, payload);
                                        return true;
                                    } else if (proto == kCtosSurrender && cp->seat >= 0) {
                                        const int surrender_team = SeatToTeam(cp->seat, tag_mode);
                                        if (surrender_team == 0 || surrender_team == 1) {
                                            const int win_team = 1 - surrender_team;
                                            const uint8_t win_body[2] = {core_of_team[win_team], 0x00U};
                                            game_win_team = win_team;
                                            broadcast_msg_sanitized(MSG_WIN, win_body, sizeof(win_body));
                                            game_ended = true;
                                            EmitLobbyJson({
                                                {"event", "surrender"},
                                                {"room", room->room_key},
                                                {"seat", cp->seat},
                                                {"win_team", win_team}
                                            });
                                            return false;
                                        }
                                    } else if (proto == kCtosLeaveGame) {
                                        cp->closed = true;
                                        if (cp.get() == target || cp->seat >= 0) {
                                            game_ended = true;
                                            match_aborted = true;
                                            return false;
                                        }
                                    } else if (proto == kCtosChat) {
                                        std::vector<uint8_t> chat(2 + payload.size(), 0);
                                        const uint16_t sender = (cp->seat >= 0) ? static_cast<uint16_t>(cp->seat) : 0x10U;
                                        std::memcpy(chat.data(), &sender, 2);
                                        if (!payload.empty()) std::memcpy(chat.data() + 2, payload.data(), payload.size());
                                        broadcast(kStocChat, chat.data(), chat.size());
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    return false;
                };

                while (!game_ended && !stop_flag.load() && game_steps < 10000U) {
                    const uint32_t res = process(pduel);
                    const int32_t len = static_cast<int32_t>(res & PROCESSOR_BUFFER_LEN);
                    if (len <= 0) {
                        if (res & PROCESSOR_END) break;
                        continue;
                    }
                    const int32_t got = get_message(pduel, msg_buf.data());
                    size_t pos = 0;
                    while (pos < static_cast<size_t>(got) && !game_ended && !stop_flag.load()) {
                        const uint8_t msg = msg_buf[pos++];
                        const size_t body_len = ComputeLobbyMsgBodyLen(msg, msg_buf.data() + pos, static_cast<size_t>(got) - pos);
                        const uint8_t* body_ptr = msg_buf.data() + pos;
                        pos += body_len;

                        if (msg == MSG_RETRY) {
                            if (!recorded_responses.empty()) {
                                recorded_responses.pop_back();
                            }
                            ++retry_streak;
                            std::cerr << "[tcp_lobby retry] room=" << room->room_key
                                      << " streak=" << retry_streak
                                      << " player=" << static_cast<int>(last_decision_core_p)
                                      << " steps=" << game_steps << "\n";
                            if (retry_streak > 32) { game_ended = true; break; }
                            LobbyClient* target = active_client_for_core(last_decision_core_p);
                            if (target && !target->closed) {
                                SendGameMsg(target->fd, MSG_RETRY, nullptr, 0);
                                wait_response_from(target, last_decision_core_p);
                            } else {
                                game_ended = true;
                                match_aborted = true;
                            }
                            continue;
                        }
                        if (msg == kMsgTagSwapId && body_len >= 1) {
                            const uint8_t swap_p = body_ptr[0] & 1U;
                            active_idx[swap_p] ^= 1;
                            broadcast_msg_sanitized(msg, body_ptr, body_len);
                            refresh_all_updates();
                            continue;
                        }
                        if (msg == MSG_WIN) {
                            if (body_len >= 1 && (body_ptr[0] == 0 || body_ptr[0] == 1)) {
                                game_win_team = (body_ptr[0] == 0) ? first_team : second_team;
                            }
                            broadcast_msg_sanitized(msg, body_ptr, body_len);
                            game_ended = true;
                            break;
                        }
                        if (IsDecisionMsgId(msg) && body_len >= 1) {
                            retry_streak = 0;
                            ++game_steps;
                            const uint8_t dp = (msg == MSG_SELECT_SUM && body_len >= 2) ? body_ptr[1] : body_ptr[0];
                            last_decision_core_p = dp & 1U;
                            LobbyClient* target = active_client_for_core(last_decision_core_p);
                            if (!target || target->closed) { game_ended = true; match_aborted = true; break; }
                            SendUpdateDataForViewer(target->fd, pduel, last_decision_core_p, nullptr);
                            std::vector<uint8_t> san(body_ptr, body_ptr + body_len);
                            SanitizeMsgForViewer(msg, san, last_decision_core_p);
                            if (!SendGameMsg(target->fd, msg, san.data(), san.size())) {
                                target->closed = true;
                                game_ended = true;
                                match_aborted = true;
                                break;
                            }
                            for (auto& cp : clients) {
                                if (cp->closed || !cp->joined || cp.get() == target) continue;
                                if (!SendGameMsg(cp->fd, kMsgWaitingId, nullptr, 0)) cp->closed = true;
                            }
                            wait_response_from(target, last_decision_core_p);
                            continue;
                        }
                        broadcast_msg_sanitized(msg, body_ptr, body_len);
                        if (msg == MSG_NEW_PHASE || msg == MSG_CHAIN_END) {
                            refresh_all_updates();
                        }
                    }
                }
                end_duel(pduel);
                ++games_played;
                total_steps += game_steps;
                if (game_win_team == 0 || game_win_team == 1) {
                    ++match_wins[game_win_team];
                }

                if (game_steps > 0 || game_win_team >= 0 || !recorded_responses.empty()) {
                    const std::vector<uint8_t> yrp_bytes = BuildYrp1ReplayBytes(
                        cfg.server_version,
                        tag_mode,
                        seed,
                        eff_lp,
                        cfg.start_hand,
                        cfg.draw_count,
                        duel_opt,
                        replay_players,
                        recorded_responses);
                    bool broadcasted = false;
                    if (!yrp_bytes.empty() && yrp_bytes.size() <= 65534U) {
                        broadcast(kStocReplay, yrp_bytes.data(), yrp_bytes.size());
                        broadcasted = true;
                    }
                    const std::string bucket = tag_mode ? "tag" : "1v1";
                    std::string saved_path_str;
                    std::string save_err;
                    bool saved_ok = false;
                    if (!cfg.replay_dir.empty()) {
                        const uint64_t rseq = ++replay_seq;
                        std::ostringstream fname;
                        fname << ModeToString(room->mode)
                              << "_" << FormatReplayTimestamp()
                              << "_r" << SanitizeReplayToken(room->room_key, 20)
                              << "_g" << games_played
                              << "_s" << std::hex << seed << std::dec
                              << "_" << rseq << ".yrp";
                        const std::filesystem::path target_path =
                            std::filesystem::path(cfg.replay_dir) / bucket / fname.str();
                        saved_ok = AtomicWriteReplayFile(target_path, yrp_bytes, rseq, &save_err);
                        if (saved_ok) {
                            saved_path_str = target_path.generic_string();
                            saved_replays.push_back(saved_path_str);
                            if (!cfg.diy_packs.empty() || cfg.diy_patched) {
                                nlohmann::json meta = {
                                    {"schema_version", 1},
                                    {"replay_file", target_path.filename().string()},
                                    {"diy_packs", cfg.diy_packs},
                                    {"diy_patched", cfg.diy_patched || !cfg.diy_packs.empty()},
                                    {"created_at", FormatReplayTimestamp()}
                                };
                                const std::string meta_str = meta.dump(2) + "\n";
                                const std::vector<uint8_t> meta_bytes(meta_str.begin(), meta_str.end());
                                const std::filesystem::path meta_path(target_path.string() + ".meta.json");
                                std::string meta_err;
                                (void)AtomicWriteReplayFile(meta_path, meta_bytes, rseq, &meta_err);
                            }
                        }
                    }
                    nlohmann::json ev = {
                        {"event", "game_replay_saved"},
                        {"room", room->room_key},
                        {"mode", ModeToString(room->mode)},
                        {"bucket", bucket},
                        {"game_index", games_played},
                        {"seed", seed},
                        {"steps", game_steps},
                        {"responses", recorded_responses.size()},
                        {"bytes", yrp_bytes.size()},
                        {"win_team", game_win_team},
                        {"broadcasted", broadcasted},
                        {"saved", saved_ok},
                        {"path", saved_path_str}
                    };
                    if (!cfg.diy_packs.empty() || cfg.diy_patched) {
                        ev["diy_packs"] = cfg.diy_packs;
                        ev["diy_patched"] = cfg.diy_patched || !cfg.diy_packs.empty();
                    }
                    if (!save_err.empty()) ev["error"] = save_err;
                    EmitLobbyJson(ev);
                }

                // Single / Tag ends after 1 game; Match (BO3) continues until 2 wins.
                if (!match_mode || match_aborted || stop_flag.load() ||
                    match_wins[0] >= 2 || match_wins[1] >= 2 || games_played >= 5) {
                    break;
                }

                // ---- BO3 Side-decking phase ----
                t0_a->side_done = false;
                t1_a->side_done = false;
                SendFrame(t0_a->fd, kStocChangeSide, nullptr, 0);
                SendFrame(t1_a->fd, kStocChangeSide, nullptr, 0);
                for (auto& cp : clients) {
                    if (!cp->closed && cp->joined && cp->seat < 0) SendFrame(cp->fd, kStocWaitingSide, nullptr, 0);
                }
                while ((!t0_a->side_done || !t1_a->side_done) && !match_aborted && !stop_flag.load()) {
                    drain_pending();
                    std::vector<SocketHandle> fds;
                    for (auto& cp : clients) if (!cp->closed) fds.push_back(cp->fd);
                    std::vector<SocketHandle> ready;
                    WaitReadable(fds, 150U, ready);
                    for (SocketHandle fd : ready) {
                        for (auto& cp : clients) {
                            if (cp->fd == fd && !cp->closed) {
                                uint8_t proto = 0;
                                std::vector<uint8_t> payload;
                                if (!RecvFrame(cp->fd, proto, payload)) {
                                    cp->closed = true;
                                    if (cp.get() == t0_a || cp.get() == t1_a) match_aborted = true;
                                } else if (proto == kCtosUpdateDeck && (cp.get() == t0_a || cp.get() == t1_a)) {
                                    ParsedLobbyDeck parsed;
                                    if (ParseUpdateDeckPayload(payload, parsed)) {
                                        cp->deck = std::move(parsed);
                                        cp->has_deck = true;
                                        cp->side_done = true;
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
                if (match_aborted || stop_flag.load()) break;
                const int chooser_team = (game_win_team == 0 || game_win_team == 1) ? (1 - game_win_team) : second_team;
                LobbyClient* chooser = (chooser_team == 0) ? t0_a : t1_a;
                const int next_first = ask_tp(chooser, chooser_team);
                if (next_first < 0) { match_aborted = true; break; }
                first_team = next_first;
            }

            room->in_duel.store(false);
            dump_lobby_rooms_json();
            broadcast(kStocDuelEnd, nullptr, 0);
            const uint32_t idx = ++completed_duels;
            EmitLobbyJson({
                {"event", "duel_end"},
                {"duel_index", idx},
                {"room", room->room_key},
                {"mode", ModeToString(room->mode)},
                {"games", games_played},
                {"score", {match_wins[0], match_wins[1]}},
                {"steps", total_steps},
                {"aborted", match_aborted},
                {"replays", saved_replays}
            });
            if (cfg.max_duels > 0 && idx >= cfg.max_duels) {
                stop_flag.store(true);
            }

            for (auto& cp : clients) {
                if (!cp->closed && cp->joined && cp->seat >= 0) {
                    cp->ready = false;
                    broadcast_player_change(cp->seat, kPlayerChangeNotReady);
                }
            }
            cleanup_closed();
        }

    room_exit:
        for (auto& cp : clients) {
            if (cp->fd != kInvalidSocket) CloseSocketHandle(cp->fd);
        }
        room->done.store(true);
        {
            std::lock_guard<std::mutex> lock(rooms_mutex);
            auto it = rooms.find(room->room_key);
            if (it != rooms.end() && it->second == room) {
                rooms.erase(it);
            }
        }
        dump_lobby_rooms_json();
    };

    auto route_client = [&](SocketHandle cfd) {
        SetSocketTimeout(cfd, 5000U);
        auto cli = std::make_unique<LobbyClient>();
        cli->fd = cfd;
        bool got_join = false;
        std::string raw_pass;
        for (int step = 0; step < 8 && !got_join; ++step) {
            uint8_t proto = 0;
            std::vector<uint8_t> payload;
            if (!RecvFrame(cfd, proto, payload)) {
                CloseSocketHandle(cfd);
                return;
            }
            if (proto == kCtosPlayerInfo && payload.size() >= 2) {
                const std::string nm = DecodeUtf16Z(payload.data(), std::min<size_t>(payload.size(), 40));
                if (!nm.empty()) cli->name = nm;
            } else if (proto == kCtosJoinGame) {
                if (payload.size() >= 10) {
                    const size_t avail = std::min<size_t>(payload.size() - 8, 40);
                    raw_pass = DecodeUtf16Z(payload.data() + 8, avail);
                }
                got_join = true;
            }
        }
        if (!got_join) {
            CloseSocketHandle(cfd);
            return;
        }
        cli->is_ai = IsAiNickname(cli->name);
        const ParsedRoomCode rc = ParseRoomCode(raw_pass, default_mode);

        std::shared_ptr<LobbyRoom> target_room;
        bool created = false;
        {
            std::lock_guard<std::mutex> lock(rooms_mutex);
            auto it = rooms.find(rc.room_key);
            if (it != rooms.end() && !it->second->done.load()) {
                target_room = it->second;
            } else {
                target_room = std::make_shared<LobbyRoom>();
                target_room->room_key = rc.room_key;
                target_room->mode = rc.mode;
                target_room->max_seats.store((rc.mode == kModeTag) ? 4 : 2);
                rooms[rc.room_key] = target_room;
                created = true;
            }
            const bool newcomer_is_ai = cli->is_ai;
            {
                std::lock_guard<std::mutex> plock(target_room->pending_mutex);
                target_room->pending_clients.push_back(std::move(cli));
            }
            if (newcomer_is_ai) target_room->ai_count.fetch_add(1);
            else target_room->human_count.fetch_add(1);
        }
        dump_lobby_rooms_json();
        if (created) {
            EmitLobbyJson({
                {"event", "room_created"},
                {"room", target_room->room_key},
                {"mode", ModeToString(target_room->mode)}
            });
            std::lock_guard<std::mutex> tlock(threads_mutex);
            room_threads.emplace_back(run_room_loop, target_room);
        }
    };

    while (!stop_flag.load()) {
        std::vector<SocketHandle> fds = {listen_sock.fd};
        std::vector<SocketHandle> ready;
        WaitReadable(fds, 200U, ready);
        if (ready.empty()) continue;
        sockaddr_in cli_addr{};
#ifdef _WIN32
        int cli_len = sizeof(cli_addr);
#else
        socklen_t cli_len = sizeof(cli_addr);
#endif
        SocketHandle cfd = accept(listen_sock.fd, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
        if (cfd == kInvalidSocket) continue;
        std::thread(route_client, cfd).detach();
    }

    std::vector<std::thread> to_join;
    {
        std::lock_guard<std::mutex> tlock(threads_mutex);
        to_join.swap(room_threads);
    }
    for (auto& th : to_join) {
        if (th.joinable()) th.join();
    }
    return 0;
}

} // namespace ygo_ai
