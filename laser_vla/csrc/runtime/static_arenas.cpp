#include "laser_runtime.h"

#include <cstring>
#include <stdexcept>

namespace laser_hal {

void SteadyStateAllocGuard::record_alloc(size_t bytes) {
  if (enabled_ && bytes > 0) {
    ++malloc_count_;
    throw std::runtime_error("SteadyStateAllocGuard violation: runtime allocation forbidden in steady state");
  }
}

void BudgetBroker::validate_budget(size_t total_requested_bytes, size_t vram_budget_bytes) {
  if (total_requested_bytes > vram_budget_bytes) {
    throw CapacityError(
        "CapacityError: requested arena bytes (" + std::to_string(total_requested_bytes) +
        ") exceed VRAM budget (" + std::to_string(vram_budget_bytes) + ")");
  }
}

StaticArenas::StaticArenas(int device_id) : device_id_(device_id) {
  for (int i = 0; i < 4; ++i) {
    slabs_[i].kind = i;
    slabs_[i].device_id = device_id_;
  }
}

StaticArenas::~StaticArenas() {
  release();
}

int StaticArenas::kind_index(const std::string& kind) const {
  if (kind == "constant") return 0;
  if (kind == "transient") return 1;
  if (kind == "shared") return 2;
  if (kind == "session") return 3;
  throw std::invalid_argument("Unknown arena kind: " + kind);
}

void StaticArenas::allocate(
    size_t constant_bytes,
    size_t transient_bytes,
    size_t shared_bytes,
    size_t session_bytes,
    size_t vram_budget_bytes) {
  // Double-buffered SessionArena reserves 2x session_bytes when > 0
  const size_t session_backing = session_bytes * 2;
  const size_t total = constant_bytes + transient_bytes + shared_bytes + session_backing;

  if (guard_.enabled()) {
    guard_.record_alloc(total);
  }

  BudgetBroker::validate_budget(total, vram_budget_bytes);

  release();
  cudaSetDevice(device_id_);

  const size_t sizes[4] = {constant_bytes, transient_bytes, shared_bytes, session_backing};
  for (int i = 0; i < 4; ++i) {
    slabs_[i].kind = i;
    slabs_[i].capacity_bytes = sizes[i];
    slabs_[i].used_bytes = 0;
    slabs_[i].device_id = device_id_;
    slabs_[i].host_pinned = 0;
    slabs_[i].base_ptr = 0;
    if (sizes[i] > 0) {
      void* ptr = nullptr;
      cudaError_t err = cudaMalloc(&ptr, sizes[i]);
      if (err != cudaSuccess) {
        release();
        throw CapacityError(std::string("CapacityError: cudaMalloc failed: ") + cudaGetErrorString(err));
      }
      cudaMemset(ptr, 0, sizes[i]);
      slabs_[i].base_ptr = reinterpret_cast<uint64_t>(ptr);
    }
  }
  if (session_bytes > 0) {
    cudaError_t err = cudaHostAlloc(&session_shadow_host_, session_bytes, cudaHostAllocDefault);
    if (err != cudaSuccess) {
      session_shadow_host_ = nullptr;
    }
  }
  active_session_bank_ = 0;
  allocated_ = true;
}

void StaticArenas::release() {
  for (int i = 0; i < 4; ++i) {
    if (slabs_[i].base_ptr != 0) {
      cudaFree(reinterpret_cast<void*>(slabs_[i].base_ptr));
      slabs_[i].base_ptr = 0;
    }
    slabs_[i].capacity_bytes = 0;
    slabs_[i].used_bytes = 0;
  }
  if (session_shadow_host_ != nullptr) {
    cudaFreeHost(session_shadow_host_);
    session_shadow_host_ = nullptr;
  }
  allocated_ = false;
}

uintptr_t StaticArenas::arena_base_ptr(const std::string& kind) const {
  const int idx = kind_index(kind);
  if (idx == 3 && slabs_[3].capacity_bytes > 0) {
    const size_t half = slabs_[3].capacity_bytes / 2;
    return static_cast<uintptr_t>(slabs_[3].base_ptr + static_cast<uint64_t>(active_session_bank_) * half);
  }
  return static_cast<uintptr_t>(slabs_[idx].base_ptr);
}

size_t StaticArenas::arena_capacity_bytes(const std::string& kind) const {
  const int idx = kind_index(kind);
  if (idx == 3) {
    return static_cast<size_t>(slabs_[3].capacity_bytes / 2);
  }
  return static_cast<size_t>(slabs_[idx].capacity_bytes);
}

void StaticArenas::swap_session_buffers() {
  active_session_bank_ = 1 - active_session_bank_;
}

void StaticArenas::enable_steady_state_guard(bool enabled) {
  guard_.set_enabled(enabled);
  if (enabled) {
    guard_.reset();
  }
}

namespace {

struct DLPackShapeCtx {
  std::vector<int64_t> shape;
  std::vector<int64_t> strides;
};

void dlpack_deleter(LaserDLManagedTensor* self) {
  if (self == nullptr) return;
  auto* ctx = static_cast<DLPackShapeCtx*>(self->manager_ctx);
  delete ctx;
  delete self;
}

LaserDLDataType parse_dlpack_dtype(const std::string& dtype) {
  if (dtype == "float32" || dtype == "fp32" || dtype == "f32") {
    return LaserDLDataType{2u /* kDLFloat */, 32u, 1u};
  }
  if (dtype == "float16" || dtype == "fp16" || dtype == "f16") {
    return LaserDLDataType{2u /* kDLFloat */, 16u, 1u};
  }
  if (dtype == "bfloat16" || dtype == "bf16") {
    return LaserDLDataType{4u /* kDLBfloat */, 16u, 1u};
  }
  if (dtype == "float8_e4m3fn" || dtype == "fp8" || dtype == "fp8_e4m3") {
    return LaserDLDataType{10u /* kDLFloat8_e4m3fn */, 8u, 1u};
  }
  if (dtype == "uint8" || dtype == "u8" || dtype == "e8m0") {
    return LaserDLDataType{1u /* kDLUInt */, 8u, 1u};
  }
  if (dtype == "int32" || dtype == "i32") {
    return LaserDLDataType{0u /* kDLInt */, 32u, 1u};
  }
  if (dtype == "int64" || dtype == "i64") {
    return LaserDLDataType{0u /* kDLInt */, 64u, 1u};
  }
  throw std::invalid_argument("Unsupported DLPack dtype string: " + dtype);
}

}  // namespace

LaserDLManagedTensor* StaticArenas::create_dlpack_managed_tensor(
    const std::string& kind,
    size_t offset_bytes,
    const std::vector<int64_t>& shape,
    const std::string& dtype) const {
  const uintptr_t base = arena_base_ptr(kind);
  const size_t cap = arena_capacity_bytes(kind);
  if (base == 0 || cap == 0) {
    throw CapacityError("Arena '" + kind + "' is not allocated");
  }
  const LaserDLDataType dl_dtype = parse_dlpack_dtype(dtype);
  const size_t elem_bytes = (dl_dtype.bits + 7u) / 8u;
  size_t numel = 1;
  for (int64_t d : shape) {
    if (d < 0) throw std::invalid_argument("Negative shape dimension in dlpack_view");
    numel *= static_cast<size_t>(d);
  }
  const size_t view_bytes = numel * elem_bytes;
  if (offset_bytes + view_bytes > cap) {
    throw CapacityError("dlpack_view exceeds arena '" + kind + "' capacity");
  }

  auto* ctx = new DLPackShapeCtx();
  ctx->shape = shape;
  ctx->strides.resize(shape.size());
  int64_t stride = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    ctx->strides[i] = stride;
    stride *= (shape[i] > 0) ? shape[i] : 1;
  }

  auto* managed = new LaserDLManagedTensor();
  managed->dl_tensor.data = reinterpret_cast<void*>(base);
  managed->dl_tensor.device = LaserDLDevice{2 /* kDLCUDA */, device_id_};
  managed->dl_tensor.ndim = static_cast<int32_t>(shape.size());
  managed->dl_tensor.dtype = dl_dtype;
  managed->dl_tensor.shape = ctx->shape.empty() ? nullptr : ctx->shape.data();
  managed->dl_tensor.strides = ctx->strides.empty() ? nullptr : ctx->strides.data();
  managed->dl_tensor.byte_offset = static_cast<uint64_t>(offset_bytes);
  managed->manager_ctx = ctx;
  managed->deleter = dlpack_deleter;
  return managed;
}

}  // namespace laser_hal
