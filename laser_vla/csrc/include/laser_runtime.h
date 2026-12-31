#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "laser_hal_abi.h"

namespace laser_hal {

enum HalChannel {
  HAL_CH_IO = 0,
  HAL_CH_DECODE = 1,
  HAL_CH_COMPUTE = 2,
  HAL_CH_ACTION = 3,
  HAL_NUM_CHANNELS = 4
};

class StaleSeqError : public std::runtime_error {
 public:
  explicit StaleSeqError(const std::string& msg) : std::runtime_error(msg) {}
};

class BusBackpressureError : public std::runtime_error {
 public:
  explicit BusBackpressureError(const std::string& msg) : std::runtime_error(msg) {}
};

class CapacityError : public std::runtime_error {
 public:
  explicit CapacityError(const std::string& msg) : std::runtime_error(msg) {}
};

class HalRuntime {
 public:
  explicit HalRuntime(int device_id = 0);
  ~HalRuntime();

  HalRuntime(const HalRuntime&) = delete;
  HalRuntime& operator=(const HalRuntime&) = delete;

  uintptr_t stream_handle(int channel) const;
  cudaStream_t cuda_stream(int channel) const;

  void record_event(int channel, int event_id);
  void wait_event(int wait_channel, int event_id);
  void sync_channel(int channel);
  void sync_all();

  void prefetch_l2_async(uintptr_t dev_ptr, size_t bytes, int channel);

 private:
  void ensure_event(int event_id);

  int device_id_ = 0;
  cudaStream_t streams_[HAL_NUM_CHANNELS]{};
  std::unordered_map<int, cudaEvent_t> events_;
  std::unordered_map<int, int> event_channels_;
  mutable std::mutex mu_;
};

struct StepMetaCell {
  uint64_t step_id = 0;
  size_t head = 0;
  size_t tail = 0;
  size_t valid_len = 0;
  uint64_t total_written = 0;
};

struct StagedCommit {
  bool active = false;
  size_t staged_count = 0;
  StepMetaCell snapshot{};
};

class MirroredRingBuffer {
 public:
  MirroredRingBuffer(size_t window_len, size_t elem_bytes, uintptr_t device_ptr = 0);
  ~MirroredRingBuffer();

  MirroredRingBuffer(const MirroredRingBuffer&) = delete;
  MirroredRingBuffer& operator=(const MirroredRingBuffer&) = delete;

  size_t window_len() const { return window_len_; }
  size_t elem_bytes() const { return elem_bytes_; }
  uintptr_t device_ptr() const { return device_ptr_; }
  StepMetaCell committed_meta() const { return committed_; }
  bool has_staged() const { return staged_.active; }

  void stage_write(uintptr_t src_ptr, size_t elem_count, uintptr_t stream_ptr = 0);
  void commit(uint64_t step_id);
  void rollback();

  uintptr_t contiguous_read_ptr() const;
  std::vector<RingSegmentDesc> segment_descriptors() const;

 private:
  size_t window_len_ = 0;
  size_t elem_bytes_ = 0;
  uintptr_t device_ptr_ = 0;
  bool owns_device_mem_ = false;
  void* stage_dev_buf_ = nullptr;
  uintptr_t pending_stream_ptr_ = 0;
  StepMetaCell committed_{};
  StagedCommit staged_{};
  size_t pending_write_pos_ = 0;
};

class SteadyStateAllocGuard {
 public:
  explicit SteadyStateAllocGuard(bool enabled = false) : enabled_(enabled) {}
  void set_enabled(bool enabled) { enabled_ = enabled; }
  bool enabled() const { return enabled_; }
  void record_alloc(size_t bytes);
  uint64_t malloc_count() const { return malloc_count_; }
  void reset() { malloc_count_ = 0; }

 private:
  bool enabled_ = false;
  uint64_t malloc_count_ = 0;
};

class BudgetBroker {
 public:
  static void validate_budget(size_t total_requested_bytes, size_t vram_budget_bytes);
};

class StaticArenas {
 public:
  explicit StaticArenas(int device_id = 0);
  ~StaticArenas();

  StaticArenas(const StaticArenas&) = delete;
  StaticArenas& operator=(const StaticArenas&) = delete;

  void allocate(
      size_t constant_bytes,
      size_t transient_bytes,
      size_t shared_bytes,
      size_t session_bytes,
      size_t vram_budget_bytes);

  void release();

  uintptr_t arena_base_ptr(const std::string& kind) const;
  size_t arena_capacity_bytes(const std::string& kind) const;
  void swap_session_buffers();
  int active_session_bank() const { return active_session_bank_; }

  LaserDLManagedTensor* create_dlpack_managed_tensor(
      const std::string& kind,
      size_t offset_bytes,
      const std::vector<int64_t>& shape,
      const std::string& dtype) const;

  void enable_steady_state_guard(bool enabled);
  void record_alloc_violation(size_t bytes) { guard_.record_alloc(bytes); }
  uint64_t steady_state_malloc_count() const { return guard_.malloc_count(); }

 private:
  int kind_index(const std::string& kind) const;

  int device_id_ = 0;
  ArenaSlab slabs_[4]{};
  void* session_shadow_host_ = nullptr;
  int active_session_bank_ = 0;
  bool allocated_ = false;
  SteadyStateAllocGuard guard_{false};
};

struct WriteSlotLease {
  uint64_t seq_id = 0;
  uint32_t slot_idx = 0;
  uintptr_t data_ptr = 0;
  size_t capacity_bytes = 0;
  size_t payload_bytes = 0;
  bool active = false;
};

struct ReadSlotLease {
  uint64_t seq_id = 0;
  uint32_t slot_idx = 0;
  uintptr_t data_ptr = 0;
  size_t payload_bytes = 0;
  bool active = false;
};

class StaticBusWire {
 public:
  StaticBusWire(uint32_t src_stage, uint32_t dst_stage, uint32_t epoch_id, uint64_t vector_clock)
      : src_stage_(src_stage), dst_stage_(dst_stage), epoch_id_(epoch_id), vector_clock_(vector_clock) {}
  uint32_t src_stage() const { return src_stage_; }
  uint32_t dst_stage() const { return dst_stage_; }
  uint32_t epoch_id() const { return epoch_id_; }
  uint64_t vector_clock() const { return vector_clock_; }

  static std::vector<StaticBusWire> prune_redundant(const std::vector<StaticBusWire>& wires);

 private:
  uint32_t src_stage_;
  uint32_t dst_stage_;
  uint32_t epoch_id_;
  uint64_t vector_clock_;
};

class ZeroCopyChannel {
 public:
  ZeroCopyChannel(size_t capacity, size_t slot_bytes, const std::string& mode = "fifo", bool use_device_mem = false);
  ~ZeroCopyChannel();

  ZeroCopyChannel(const ZeroCopyChannel&) = delete;
  ZeroCopyChannel& operator=(const ZeroCopyChannel&) = delete;

  WriteSlotLease acquire_write_lease(uint64_t seq_id);
  void publish(WriteSlotLease& lease, size_t payload_bytes = 0);
  ReadSlotLease acquire_read_lease(uint64_t expected_min_seq = 0);
  void release_read_lease(ReadSlotLease& lease);

  void write_bytes(WriteSlotLease& lease, const std::string& data);
  std::string read_bytes(const ReadSlotLease& lease) const;

  size_t capacity() const { return capacity_; }
  size_t slot_bytes() const { return slot_bytes_; }
  const std::string& mode() const { return mode_; }
  size_t unread_count() const;

 private:
  size_t capacity_ = 0;
  size_t slot_bytes_ = 0;
  std::string mode_;
  bool use_device_mem_ = false;
  bool is_cuda_host_alloc_ = false;
  uint8_t* buffer_ = nullptr;
  std::vector<BusEnvelopeC> envelopes_;
  std::vector<uint32_t> reader_pin_counts_;

  uint64_t total_published_ = 0;
  uint64_t read_cursor_ = 0;
  uint64_t latest_seq_ = 0;
  bool has_published_ = false;
  mutable std::mutex mu_;
};

}  // namespace laser_hal
