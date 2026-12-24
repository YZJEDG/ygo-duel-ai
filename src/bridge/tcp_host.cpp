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
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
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
constexpr uint8_t kCtosTimeConfirm = 0x15;
constexpr uint8_t kCtosHsReady = 0x22;

constexpr uint8_t kStocGameMsg = 0x01;
constexpr uint8_t kStocErrorMsg = 0x02;
constexpr uint8_t kStocSelectHand = 0x03;
constexpr uint8_t kStocSelectTp = 0x04;
constexpr uint8_t kStocDeckCount = 0x09;
constexpr uint8_t kStocJoinGame = 0x12;
constexpr uint8_t kStocDuelStart = 0x15;
constexpr uint8_t kStocDuelEnd = 0x17;
constexpr uint8_t kStocTimeLimit = 0x18;

constexpr uint8_t kErrMsgVerError = 4;
constexpr uint8_t kMsgStartId = 4;
constexpr uint8_t kMsgUpdateDataId = 6;
constexpr uint32_t kUpdateDataQueryFlags =
    QUERY_CODE | QUERY_POSITION | QUERY_LEVEL | QUERY_RANK |
    QUERY_ATTACK | QUERY_DEFENSE | QUERY_STATUS | QUERY_LINK;

struct HostCoreEnv {
    std::unordered_map<uint32_t, card_data> cards;
    std::unordered_map<std::string, std::vector<uint8_t>> script_cache;
    std::string script_dir;
    std::string extra_script_dir;
    uint32_t script_errors = 0;
    std::string loaded_cdb;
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
    if (!try_read(g_host_env.extra_script_dir, buf) && !try_read(g_host_env.script_dir, buf)) {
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
    ++g_host_env.script_errors;
    std::cerr << "[tcp_host ocgcore] " << msg_buf << "\n";
    return 0;
}

bool EnsureHostEnvLoaded(const std::string& cdb_path, const std::string& script_dir, const std::string& extra_script_dir = "") {
    if (g_host_env.script_dir != script_dir || g_host_env.extra_script_dir != extra_script_dir) {
        g_host_env.script_cache.clear();
        g_host_env.script_dir = script_dir;
        g_host_env.extra_script_dir = extra_script_dir;
    }
    if (g_host_env.loaded_cdb == cdb_path && !g_host_env.cards.empty()) {
        return true;
    }
    sqlite3* db = nullptr;
    if (sqlite3_open_v2(cdb_path.c_str(), &db, SQLITE_OPEN_READONLY, nullptr) != SQLITE_OK) {
        if (db) sqlite3_close(db);
        return false;
    }
    g_host_env.cards.clear();
    const char* sql = "SELECT id, ot, alias, setcode, type, atk, def, level, race, attribute FROM datas;";
    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) == SQLITE_OK) {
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
            g_host_env.cards[cd.code] = cd;
        }
        sqlite3_finalize(stmt);
    }
    sqlite3_close(db);
    g_host_env.loaded_cdb = cdb_path;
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

int RunTcpHostMode(const TcpHostConfig& cfg, const CardIRDatabase* ir_db) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!EnsureHostEnvLoaded(cfg.cdb_path, cfg.script_dir, cfg.extra_script_dir)) {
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

} // namespace ygo_ai
