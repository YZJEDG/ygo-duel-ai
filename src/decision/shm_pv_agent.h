#pragma once

#include "decision/pv_evaluator.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

namespace ygo_ai {

// Shared-memory binary protocol constants (must match scripts/batch_infer_server.py).
inline constexpr uint32_t kShmMagic = 0x59474F4DU; // "YGOM" LE
inline constexpr uint32_t kShmProtocolVersion = 2U;
inline constexpr uint32_t kShmMaxSlots = 32U;
inline constexpr uint32_t kShmGlobalDim = static_cast<uint32_t>(kGlobalFeatDim);   // 80
inline constexpr uint32_t kShmEntityDim = static_cast<uint32_t>(kEntityFeatDim);   // 49
inline constexpr uint32_t kShmActionDim = static_cast<uint32_t>(kActionFeatDim);   // 36
inline constexpr uint32_t kShmHistoryDim = static_cast<uint32_t>(kHistoryFeatDim); // 24
inline constexpr uint32_t kShmMaxEntities = static_cast<uint32_t>(kMaxEntities);   // 96
inline constexpr uint32_t kShmMaxActions = 256U;
inline constexpr uint32_t kShmMaxHistory = static_cast<uint32_t>(kMaxHistory);     // 16

inline constexpr uint32_t kShmSlotIdle = 0U;
inline constexpr uint32_t kShmSlotReqReady = 1U;
inline constexpr uint32_t kShmSlotRespReady = 2U;
inline constexpr uint32_t kShmSlotError = 3U;

inline constexpr uint32_t kShmErrOk = 0U;
inline constexpr uint32_t kShmErrBadModel = 1U;
inline constexpr uint32_t kShmErrBadShape = 2U;
inline constexpr uint32_t kShmErrInfer = 3U;
inline constexpr uint32_t kShmErrShutdown = 4U;

#pragma pack(push, 1)
struct ShmGlobalHeader {
    uint32_t magic;
    uint32_t protocol_version;
    uint32_t max_slots;
    uint32_t global_dim;
    uint32_t entity_dim;
    uint32_t action_dim;
    uint32_t history_dim;
    uint32_t max_entities;
    uint32_t max_actions;
    uint32_t max_history;
    uint32_t server_alive;
    uint32_t slot_stride;
    uint64_t server_heartbeat_ms;
    uint64_t reserved;
};

struct ShmSlotControl {
    uint32_t state;
    uint32_t model_id;
    uint32_t num_entities;
    uint32_t num_actions;
    uint32_t num_history;
    uint32_t seq_id;
    uint32_t err_code;
    float resp_value;
    uint64_t req_submit_us;
    uint64_t resp_ready_us;
    uint8_t pad[16];
};
#pragma pack(pop)

static_assert(sizeof(ShmGlobalHeader) == 64, "ShmGlobalHeader must be 64 bytes");
static_assert(sizeof(ShmSlotControl) == 64, "ShmSlotControl must be 64 bytes");

inline constexpr size_t kShmOffsetGlobal = sizeof(ShmSlotControl);
inline constexpr size_t kShmBytesGlobal = static_cast<size_t>(kShmGlobalDim) * sizeof(float);
inline constexpr size_t kShmOffsetEntities = kShmOffsetGlobal + kShmBytesGlobal;
inline constexpr size_t kShmBytesEntities = static_cast<size_t>(kShmMaxEntities) * kShmEntityDim * sizeof(float);
inline constexpr size_t kShmOffsetActions = kShmOffsetEntities + kShmBytesEntities;
inline constexpr size_t kShmBytesActions = static_cast<size_t>(kShmMaxActions) * kShmActionDim * sizeof(float);
inline constexpr size_t kShmOffsetHistory = kShmOffsetActions + kShmBytesActions;
inline constexpr size_t kShmBytesHistory = static_cast<size_t>(kShmMaxHistory) * kShmHistoryDim * sizeof(float);
inline constexpr size_t kShmOffsetEntCardIds = kShmOffsetHistory + kShmBytesHistory;
inline constexpr size_t kShmBytesEntCardIds = static_cast<size_t>(kShmMaxEntities) * sizeof(uint32_t);
inline constexpr size_t kShmOffsetActCardIds = kShmOffsetEntCardIds + kShmBytesEntCardIds;
inline constexpr size_t kShmBytesActCardIds = static_cast<size_t>(kShmMaxActions) * sizeof(uint32_t);
inline constexpr size_t kShmOffsetRespLogits = kShmOffsetActCardIds + kShmBytesActCardIds;
inline constexpr size_t kShmBytesRespLogits = static_cast<size_t>(kShmMaxActions) * sizeof(float);
inline constexpr size_t kShmSlotStride = kShmOffsetRespLogits + kShmBytesRespLogits;

static_assert(kShmSlotStride % 64 == 0, "kShmSlotStride must be 64-byte aligned");

// Holds a mapped Windows SHM region and owns a single exclusive slot.
// Multiple ShmPvEvaluator instances (e.g. P0/P1 with different model_ids)
// can safely share one ShmPvConnection inside a single-worker process.
class ShmPvConnection {
public:
    ShmPvConnection();
    ~ShmPvConnection();

    ShmPvConnection(const ShmPvConnection&) = delete;
    ShmPvConnection& operator=(const ShmPvConnection&) = delete;

    bool Connect(const std::string& shm_name,
                 uint32_t slot_id,
                 uint32_t timeout_ms = 5000U,
                 uint32_t heartbeat_timeout_ms = 3000U,
                 std::string* err_msg = nullptr);
    void Close();
    bool IsConnected() const;
    bool HasFatalError() const { return fatal_error_; }
    std::string LastError() const;
    uint32_t SlotId() const { return slot_id_; }
    const std::string& ShmName() const { return shm_name_; }

    OnnxEvalResult Evaluate(uint32_t model_id, const TensorObservation& obs);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    mutable std::mutex mu_;
    std::string shm_name_;
    std::string last_error_;
    uint32_t slot_id_ = 0U;
    uint32_t seq_id_ = 0U;
    uint32_t timeout_ms_ = 5000U;
    uint32_t heartbeat_timeout_ms_ = 3000U;
    bool fatal_error_ = false;
};

class ShmPvEvaluator : public IPolicyValueEvaluator {
public:
    ShmPvEvaluator(std::shared_ptr<ShmPvConnection> conn, uint32_t model_id);

    bool IsLoaded() const override;
    size_t ExpectedGlobalDim() const override { return kShmGlobalDim; }
    size_t ExpectedEntityDim() const override { return kShmEntityDim; }
    size_t ExpectedActionDim() const override { return kShmActionDim; }
    bool HasHistoryInput() const override { return true; }
    OnnxEvalResult Evaluate(const TensorObservation& obs) const override;

    uint32_t ModelId() const { return model_id_; }

private:
    std::shared_ptr<ShmPvConnection> conn_;
    uint32_t model_id_ = 0U;
};

} // namespace ygo_ai
