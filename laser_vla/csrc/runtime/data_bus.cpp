#include "laser_runtime.h"

#include <chrono>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace laser_hal {

namespace {

inline uint64_t bus_now_ns() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

}  // namespace

std::vector<StaticBusWire> StaticBusWire::prune_redundant(const std::vector<StaticBusWire>& wires) {
  // Keep latest vector-clock wire per (src_stage, dst_stage, epoch_id)
  struct Key {
    uint32_t src, dst, epoch;
    bool operator==(const Key& o) const { return src == o.src && dst == o.dst && epoch == o.epoch; }
  };
  struct Hash {
    size_t operator()(const Key& k) const {
      return (static_cast<size_t>(k.src) << 32) ^ (static_cast<size_t>(k.dst) << 16) ^ k.epoch;
    }
  };
  std::unordered_map<Key, StaticBusWire, Hash> best;
  for (const auto& w : wires) {
    Key key{w.src_stage(), w.dst_stage(), w.epoch_id()};
    auto it = best.find(key);
    if (it == best.end() || w.vector_clock() > it->second.vector_clock()) {
      best.insert_or_assign(key, w);
    }
  }
  std::vector<StaticBusWire> out;
  out.reserve(best.size());
  for (const auto& kv : best) {
    out.push_back(kv.second);
  }
  return out;
}

ZeroCopyChannel::ZeroCopyChannel(
    size_t capacity,
    size_t slot_bytes,
    const std::string& mode,
    bool use_device_mem)
    : capacity_(capacity), slot_bytes_(slot_bytes), mode_(mode), use_device_mem_(use_device_mem) {
  if (capacity_ == 0 || slot_bytes_ == 0) {
    throw std::invalid_argument("ZeroCopyChannel requires positive capacity and slot_bytes");
  }
  if (mode_ != "fifo" && mode_ != "latest") {
    throw std::invalid_argument("ZeroCopyChannel mode must be 'fifo' or 'latest'");
  }
  const size_t total = capacity_ * slot_bytes_;
  if (use_device_mem_) {
    cudaError_t err = cudaMalloc(&buffer_, total);
    if (err != cudaSuccess) {
      throw CapacityError(std::string("ZeroCopyChannel cudaMalloc failed: ") + cudaGetErrorString(err));
    }
    cudaMemset(buffer_, 0, total);
  } else {
    cudaError_t err = cudaHostAlloc(&buffer_, total, cudaHostAllocMapped);
    if (err != cudaSuccess) {
      cudaGetLastError();
      buffer_ = new uint8_t[total]();
      is_cuda_host_alloc_ = false;
    } else {
      std::memset(buffer_, 0, total);
      is_cuda_host_alloc_ = true;
    }
  }
  envelopes_.resize(capacity_);
  reader_pin_counts_.assign(capacity_, 0);
}

ZeroCopyChannel::~ZeroCopyChannel() {
  if (buffer_ != nullptr) {
    if (use_device_mem_) {
      cudaFree(buffer_);
    } else if (is_cuda_host_alloc_) {
      cudaFreeHost(buffer_);
    } else {
      delete[] buffer_;
    }
    buffer_ = nullptr;
  }
}

WriteSlotLease ZeroCopyChannel::acquire_write_lease(uint64_t seq_id) {
  std::lock_guard<std::mutex> lock(mu_);
  if (has_published_ && seq_id <= latest_seq_) {
    throw StaleSeqError("StaleSeqError: write seq_id must strictly increase");
  }
  if (mode_ == "fifo") {
    const uint64_t unread = total_published_ - read_cursor_;
    if (unread >= capacity_) {
      throw BusBackpressureError("BusBackpressureError: FIFO channel is full");
    }
  }
  const uint32_t slot_idx = static_cast<uint32_t>(total_published_ % capacity_);
  if (mode_ == "fifo" && reader_pin_counts_[slot_idx] > 0) {
    throw BusBackpressureError("BusBackpressureError: target slot is still pinned by reader");
  }

  WriteSlotLease lease{};
  lease.seq_id = seq_id;
  lease.slot_idx = slot_idx;
  lease.data_ptr = reinterpret_cast<uintptr_t>(buffer_ + static_cast<size_t>(slot_idx) * slot_bytes_);
  lease.capacity_bytes = slot_bytes_;
  lease.payload_bytes = slot_bytes_;
  lease.active = true;
  return lease;
}

void ZeroCopyChannel::publish(WriteSlotLease& lease, size_t payload_bytes) {
  if (!lease.active) {
    throw std::invalid_argument("WriteSlotLease is not active");
  }
  std::lock_guard<std::mutex> lock(mu_);
  const size_t actual_bytes = (payload_bytes > 0) ? payload_bytes : lease.payload_bytes;
  if (actual_bytes > slot_bytes_) {
    throw std::invalid_argument("publish payload_bytes exceeds slot_bytes");
  }
  BusEnvelopeC& env = envelopes_[lease.slot_idx];
  env.seq_id = lease.seq_id;
  env.timestamp_ns = bus_now_ns();
  env.payload_bytes = actual_bytes;
  env.slot_idx = lease.slot_idx;
  env.valid = 1;

  latest_seq_ = lease.seq_id;
  has_published_ = true;
  ++total_published_;
  if (mode_ == "latest" && (total_published_ - read_cursor_) > capacity_) {
    read_cursor_ = total_published_ - capacity_;
  }
  lease.active = false;
}

ReadSlotLease ZeroCopyChannel::acquire_read_lease(uint64_t expected_min_seq) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!has_published_) {
    throw StaleSeqError("StaleSeqError: channel has no published messages");
  }

  uint64_t target_idx_pos = 0;
  if (mode_ == "latest") {
    target_idx_pos = total_published_ - 1;
    const uint32_t slot_idx = static_cast<uint32_t>(target_idx_pos % capacity_);
    const BusEnvelopeC& env = envelopes_[slot_idx];
    if (!env.valid || env.seq_id < expected_min_seq) {
      throw StaleSeqError(
          "StaleSeqError: latest seq (" + std::to_string(env.seq_id) +
          ") < expected_min_seq (" + std::to_string(expected_min_seq) + ")");
    }
    read_cursor_ = total_published_;
    ++reader_pin_counts_[slot_idx];
    ReadSlotLease lease{};
    lease.seq_id = env.seq_id;
    lease.slot_idx = slot_idx;
    lease.data_ptr = reinterpret_cast<uintptr_t>(buffer_ + static_cast<size_t>(slot_idx) * slot_bytes_);
    lease.payload_bytes = env.payload_bytes;
    lease.active = true;
    return lease;
  }

  // FIFO mode: consume oldest unread slot >= expected_min_seq
  if (read_cursor_ >= total_published_) {
    throw StaleSeqError("StaleSeqError: no unread FIFO messages available");
  }
  const uint32_t slot_idx = static_cast<uint32_t>(read_cursor_ % capacity_);
  const BusEnvelopeC& env = envelopes_[slot_idx];
  if (!env.valid || env.seq_id < expected_min_seq) {
    throw StaleSeqError(
        "StaleSeqError: FIFO head seq (" + std::to_string(env.seq_id) +
        ") < expected_min_seq (" + std::to_string(expected_min_seq) + ")");
  }
  ++read_cursor_;
  ++reader_pin_counts_[slot_idx];

  ReadSlotLease lease{};
  lease.seq_id = env.seq_id;
  lease.slot_idx = slot_idx;
  lease.data_ptr = reinterpret_cast<uintptr_t>(buffer_ + static_cast<size_t>(slot_idx) * slot_bytes_);
  lease.payload_bytes = env.payload_bytes;
  lease.active = true;
  return lease;
}

void ZeroCopyChannel::release_read_lease(ReadSlotLease& lease) {
  if (!lease.active) return;
  std::lock_guard<std::mutex> lock(mu_);
  if (lease.slot_idx < reader_pin_counts_.size() && reader_pin_counts_[lease.slot_idx] > 0) {
    --reader_pin_counts_[lease.slot_idx];
  }
  lease.active = false;
}

void ZeroCopyChannel::write_bytes(WriteSlotLease& lease, const std::string& data) {
  if (!lease.active) throw std::invalid_argument("WriteSlotLease is not active");
  if (data.size() > lease.capacity_bytes) {
    throw std::invalid_argument("write_bytes exceeds slot capacity");
  }
  void* dst = reinterpret_cast<void*>(lease.data_ptr);
  if (use_device_mem_) {
    cudaMemcpy(dst, data.data(), data.size(), cudaMemcpyHostToDevice);
  } else {
    std::memcpy(dst, data.data(), data.size());
  }
  lease.payload_bytes = data.size();
}

std::string ZeroCopyChannel::read_bytes(const ReadSlotLease& lease) const {
  if (!lease.active) throw std::invalid_argument("ReadSlotLease is not active");
  std::string out(lease.payload_bytes, '\0');
  const void* src = reinterpret_cast<const void*>(lease.data_ptr);
  if (use_device_mem_) {
    cudaMemcpy(out.data(), src, lease.payload_bytes, cudaMemcpyDeviceToHost);
  } else {
    std::memcpy(out.data(), src, lease.payload_bytes);
  }
  return out;
}

size_t ZeroCopyChannel::unread_count() const {
  std::lock_guard<std::mutex> lock(mu_);
  return static_cast<size_t>(total_published_ - read_cursor_);
}

}  // namespace laser_hal
