#include "laser_runtime.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace laser_hal {

MirroredRingBuffer::MirroredRingBuffer(size_t window_len, size_t elem_bytes, uintptr_t device_ptr)
    : window_len_(window_len), elem_bytes_(elem_bytes), device_ptr_(device_ptr) {
  if (window_len_ == 0 || elem_bytes_ == 0) {
    throw std::invalid_argument("MirroredRingBuffer requires positive window_len and elem_bytes");
  }
  const size_t total_bytes = 2 * window_len_ * elem_bytes_;
  if (device_ptr_ == 0) {
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, total_bytes);
    if (err != cudaSuccess) {
      throw std::runtime_error(std::string("MirroredRingBuffer cudaMalloc failed: ") + cudaGetErrorString(err));
    }
    cudaMemset(ptr, 0, total_bytes);
    device_ptr_ = reinterpret_cast<uintptr_t>(ptr);
    owns_device_mem_ = true;
  }
  const size_t stage_bytes = window_len_ * elem_bytes_;
  cudaError_t stage_err = cudaMalloc(&stage_dev_buf_, stage_bytes);
  if (stage_err != cudaSuccess) {
    if (owns_device_mem_ && device_ptr_ != 0) {
      cudaFree(reinterpret_cast<void*>(device_ptr_));
      device_ptr_ = 0;
    }
    throw std::runtime_error(std::string("MirroredRingBuffer staging cudaMalloc failed: ") + cudaGetErrorString(stage_err));
  }
  cudaMemset(stage_dev_buf_, 0, stage_bytes);
}

MirroredRingBuffer::~MirroredRingBuffer() {
  if (stage_dev_buf_ != nullptr) {
    cudaFree(stage_dev_buf_);
    stage_dev_buf_ = nullptr;
  }
  if (owns_device_mem_ && device_ptr_ != 0) {
    cudaFree(reinterpret_cast<void*>(device_ptr_));
    device_ptr_ = 0;
  }
}

void MirroredRingBuffer::stage_write(uintptr_t src_ptr, size_t elem_count, uintptr_t stream_ptr) {
  if (elem_count == 0) return;
  if (!staged_.active) {
    staged_.active = true;
    staged_.snapshot = committed_;
    staged_.staged_count = 0;
    pending_write_pos_ = committed_.tail;
  }
  if (staged_.staged_count + elem_count > window_len_) {
    throw std::invalid_argument("stage_write elem_count exceeds window_len");
  }

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  const uint8_t* src = reinterpret_cast<const uint8_t*>(src_ptr);

  cudaPointerAttributes attrs{};
  cudaError_t attr_err = cudaPointerGetAttributes(&attrs, src);
  cudaMemcpyKind kind = cudaMemcpyDeviceToDevice;
  if (attr_err != cudaSuccess || attrs.type == cudaMemoryTypeHost || attrs.type == cudaMemoryTypeUnregistered) {
    cudaGetLastError();
    kind = cudaMemcpyHostToDevice;
  }

  uint8_t* stage_dst = static_cast<uint8_t*>(stage_dev_buf_) + staged_.staged_count * elem_bytes_;
  cudaError_t err = cudaMemcpyAsync(stage_dst, src, elem_count * elem_bytes_, kind, stream);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("MirroredRingBuffer staging copy failed: ") + cudaGetErrorString(err));
  }
  if (stream == nullptr) {
    cudaStreamSynchronize(nullptr);
  }
  staged_.staged_count += elem_count;
  pending_stream_ptr_ = stream_ptr;
}

void MirroredRingBuffer::commit(uint64_t step_id) {
  if (!staged_.active) {
    committed_.step_id = step_id;
    return;
  }
  const size_t added = staged_.staged_count;
  if (added > 0) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(pending_stream_ptr_);
    uint8_t* base = reinterpret_cast<uint8_t*>(device_ptr_);
    const uint8_t* stage_src = static_cast<const uint8_t*>(stage_dev_buf_);
    // Coalesce ring write into at most two contiguous spans (primary + 2xW mirror).
    const size_t first_count = std::min(added, window_len_ - committed_.tail);
    const size_t second_count = added - first_count;
    const size_t first_bytes = first_count * elem_bytes_;
    const size_t tail_off = committed_.tail * elem_bytes_;
    const size_t mirror_off = window_len_ * elem_bytes_;

    cudaError_t err = cudaMemcpyAsync(base + tail_off, stage_src, first_bytes, cudaMemcpyDeviceToDevice, stream);
    if (err != cudaSuccess) {
      throw std::runtime_error(std::string("MirroredRingBuffer commit primary copy failed: ") + cudaGetErrorString(err));
    }
    err = cudaMemcpyAsync(base + mirror_off + tail_off, stage_src, first_bytes, cudaMemcpyDeviceToDevice, stream);
    if (err != cudaSuccess) {
      throw std::runtime_error(std::string("MirroredRingBuffer commit mirror copy failed: ") + cudaGetErrorString(err));
    }
    if (second_count > 0) {
      const size_t second_bytes = second_count * elem_bytes_;
      const uint8_t* second_src = stage_src + first_bytes;
      err = cudaMemcpyAsync(base, second_src, second_bytes, cudaMemcpyDeviceToDevice, stream);
      if (err != cudaSuccess) {
        throw std::runtime_error(std::string("MirroredRingBuffer commit primary wrap copy failed: ") + cudaGetErrorString(err));
      }
      err = cudaMemcpyAsync(base + mirror_off, second_src, second_bytes, cudaMemcpyDeviceToDevice, stream);
      if (err != cudaSuccess) {
        throw std::runtime_error(std::string("MirroredRingBuffer commit mirror wrap copy failed: ") + cudaGetErrorString(err));
      }
    }
    if (stream == nullptr) {
      cudaStreamSynchronize(nullptr);
    }
  }

  const uint64_t new_total = committed_.total_written + added;
  const size_t new_valid = std::min(window_len_, committed_.valid_len + added);
  const size_t new_tail = static_cast<size_t>(new_total % window_len_);
  const size_t new_head = (new_total >= window_len_) ? new_tail : 0;

  committed_.step_id = step_id;
  committed_.total_written = new_total;
  committed_.valid_len = new_valid;
  committed_.tail = new_tail;
  committed_.head = new_head;

  staged_.active = false;
  staged_.staged_count = 0;
  pending_write_pos_ = committed_.tail;
}

void MirroredRingBuffer::rollback() {
  if (!staged_.active) return;
  // O(1) rollback: discard staging count without ever touching committed ring slots
  committed_ = staged_.snapshot;
  staged_.active = false;
  staged_.staged_count = 0;
  pending_write_pos_ = committed_.tail;
}

uintptr_t MirroredRingBuffer::contiguous_read_ptr() const {
  return device_ptr_ + committed_.head * elem_bytes_;
}

std::vector<RingSegmentDesc> MirroredRingBuffer::segment_descriptors() const {
  std::vector<RingSegmentDesc> segs;
  if (committed_.valid_len == 0) {
    return segs;
  }
  // Physical split segments within [0, window_len_) for MultiSegmentRing consumers
  const size_t first_len = std::min(committed_.valid_len, window_len_ - committed_.head);
  RingSegmentDesc seg0{};
  seg0.segment_id = 0u;
  seg0.device_ptr = static_cast<uint64_t>(device_ptr_ + committed_.head * elem_bytes_);
  seg0.start_token = static_cast<uint32_t>(committed_.head);
  seg0.token_count = static_cast<uint32_t>(first_len);
  seg0.elem_bytes = static_cast<uint64_t>(elem_bytes_);
  segs.push_back(seg0);
  if (first_len < committed_.valid_len) {
    const size_t second_len = committed_.valid_len - first_len;
    RingSegmentDesc seg1{};
    seg1.segment_id = 1u;
    seg1.device_ptr = static_cast<uint64_t>(device_ptr_);
    seg1.start_token = 0u;
    seg1.token_count = static_cast<uint32_t>(second_len);
    seg1.elem_bytes = static_cast<uint64_t>(elem_bytes_);
    segs.push_back(seg1);
  }
  return segs;
}

}  // namespace laser_hal
