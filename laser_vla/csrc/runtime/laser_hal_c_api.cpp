#include "laser_hal_c_api.h"

#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "laser_runtime.h"
#include "laser_sm120_kernels.h"

struct laser_hal_runtime_t {
  std::unique_ptr<laser_hal::HalRuntime> impl;
};

struct laser_static_arenas_t {
  std::unique_ptr<laser_hal::StaticArenas> impl;
  LaserExternalSchedulerHookC hook{};
  bool has_hook = false;
};

struct laser_mirrored_ring_t {
  std::unique_ptr<laser_hal::MirroredRingBuffer> impl;
};

struct laser_zero_copy_channel_t {
  std::unique_ptr<laser_hal::ZeroCopyChannel> impl;
};

namespace {

thread_local std::string tl_last_error;

int set_error(int code, const std::string& msg) {
  tl_last_error = msg;
  return code;
}

int translate_exception(const std::exception& e) {
  const std::string msg = e.what();
  if (dynamic_cast<const laser_hal::CapacityError*>(&e) != nullptr) {
    return set_error(LASER_STATUS_CAPACITY_ERROR, msg);
  }
  if (dynamic_cast<const laser_hal::StaleSeqError*>(&e) != nullptr) {
    return set_error(LASER_STATUS_STALE_SEQ_ERROR, msg);
  }
  if (dynamic_cast<const laser_hal::BusBackpressureError*>(&e) != nullptr) {
    return set_error(LASER_STATUS_BACKPRESSURE_ERROR, msg);
  }
  if (msg.find("SteadyStateAllocGuard") != std::string::npos) {
    return set_error(LASER_STATUS_STEADY_STATE_ALLOC_VIOLATION, msg);
  }
  if (dynamic_cast<const std::invalid_argument*>(&e) != nullptr ||
      dynamic_cast<const std::out_of_range*>(&e) != nullptr) {
    return set_error(LASER_STATUS_INVALID_ARGUMENT, msg);
  }
  return set_error(LASER_STATUS_CUDA_ERROR, msg);
}

const char* arena_kind_to_str(int kind) {
  switch (kind) {
    case 0:
      return "constant";
    case 1:
      return "transient";
    case 2:
      return "shared";
    case 3:
      return "session";
    default:
      return nullptr;
  }
}

laser_hal::KernelShapeMeta to_cpp_meta(const LaserKernelShapeMetaC* c) {
  laser_hal::KernelShapeMeta m{};
  if (c == nullptr) return m;
  m.M = c->M;
  m.N = c->N;
  m.K = c->K;
  m.epilogue = c->epilogue;
  m.quantize_out = c->quantize_out;
  m.sf_layout = c->sf_layout;
  m.mxfp8_inputs = c->mxfp8_inputs;
  m.alpha = c->alpha;
  m.eps = c->eps;
  m.has_bias = c->has_bias;
  m.has_residual = c->has_residual;
  m.tile_config = c->tile_config;
  m.precision_mode = c->precision_mode;
  m.block_size = c->block_size;
  m.global_scale = c->global_scale;

  m.batch = c->batch;
  m.q_tokens = c->q_tokens;
  m.kv_tokens = c->kv_tokens;
  m.kv_stride = c->kv_stride;
  m.q_heads = c->q_heads;
  m.kv_heads = c->kv_heads;
  m.head_dim = c->head_dim;
  m.d_rot = c->d_rot;
  m.kv_seq_offset = c->kv_seq_offset;
  m.kv_seq_stride = c->kv_seq_stride;
  m.segments = c->segments;
  m.max_segment_tokens = c->max_segment_tokens;
  m.causal = c->causal;
  m.window_size = c->window_size;
  m.banded_width = c->banded_width;
  m.scale = c->scale;
  m.is_bf16 = c->is_bf16;
  m.use_ring_segments = c->use_ring_segments;
  m.layout_bhsd = c->layout_bhsd;
  m.has_qk_norm = c->has_qk_norm;

  m.has_res_gate = c->has_res_gate;
  m.has_norm_w = c->has_norm_w;
  m.has_ada_scale = c->has_ada_scale;
  m.has_ada_shift = c->has_ada_shift;
  m.ada_add_one = c->ada_add_one;
  m.ada_broadcast = c->ada_broadcast;

  m.seq_len = c->seq_len;
  m.h_k = c->h_k;
  m.h_v = c->h_v;
  m.d_k = c->d_k;
  m.d_v = c->d_v;
  m.use_qk_l2norm = c->use_qk_l2norm;
  m.use_g = c->use_g;
  m.use_beta_sigmoid = c->use_beta_sigmoid;
  m.store_final_state = c->store_final_state;

  m.hidden_dim = c->hidden_dim;
  m.ffn_dim = c->ffn_dim;
  m.num_steps = c->num_steps;
  m.num_layers = c->num_layers;
  m.dt = c->dt;
  m.use_pdl = c->use_pdl;
  m.act_kind = c->act_kind;

  m.in_h = c->in_h;
  m.in_w = c->in_w;
  m.out_h = c->out_h;
  m.out_w = c->out_w;
  m.patch_size = c->patch_size;
  m.is_chw = c->is_chw;
  m.out_dtype = c->out_dtype;
  m.mean[0] = c->mean[0];
  m.mean[1] = c->mean[1];
  m.mean[2] = c->mean[2];
  m.inv_std[0] = c->inv_std[0];
  m.inv_std[1] = c->inv_std[1];
  m.inv_std[2] = c->inv_std[2];

  m.op_kind = c->op_kind;
  m.ndim = c->ndim;
  m.dtype_in = c->dtype_in;
  m.dtype_out = c->dtype_out;
  m.idx_dtype = c->idx_dtype;
  m.bcast_mode = c->bcast_mode;
  m.concat_axis = c->concat_axis;
  m.out_nchw = c->out_nchw;
  m.in_c = c->in_c;
  m.out_c = c->out_c;
  m.in_t = c->in_t;
  m.kt = c->kt;
  m.kh = c->kh;
  m.kw = c->kw;
  m.scalar_b = c->scalar_b;
  for (int i = 0; i < 6; ++i) {
    m.dims[i] = c->dims[i];
    m.sub_dims[i] = c->sub_dims[i];
    m.offsets[i] = c->offsets[i];
    m.perm[i] = c->perm[i];
  }
  return m;
}

}  // namespace

extern "C" {

const char* laser_hal_last_error(void) {
  return tl_last_error.c_str();
}

void laser_kernel_shape_meta_init(LaserKernelShapeMetaC* out_meta) {
  if (out_meta == nullptr) return;
  std::memset(out_meta, 0, sizeof(*out_meta));
  out_meta->alpha = 1.0f;
  out_meta->eps = 1e-6f;
  out_meta->precision_mode = LASER_PRECISION_BF16;
  out_meta->block_size = 32;
  out_meta->global_scale = 1.0f;
  out_meta->batch = 1;
  out_meta->is_bf16 = 1;
  out_meta->layout_bhsd = -1;
  out_meta->has_qk_norm = -1;
  out_meta->has_norm_w = 1;
  out_meta->ada_add_one = 1;
  out_meta->use_qk_l2norm = 1;
  out_meta->use_g = 1;
  out_meta->store_final_state = 1;
  out_meta->num_steps = 1;
  out_meta->num_layers = 1;
  out_meta->dt = 0.1f;
  out_meta->use_pdl = 0;  // Orthogonal toggle: default off for Tier-1 Fair
  out_meta->act_kind = LASER_EPILOGUE_SILU;
  out_meta->patch_size = 14;
  out_meta->out_dtype = LASER_DTYPE_BF16;
  out_meta->mean[0] = out_meta->mean[1] = out_meta->mean[2] = 0.5f;
  out_meta->inv_std[0] = out_meta->inv_std[1] = out_meta->inv_std[2] = 2.0f;
  out_meta->dtype_in = LASER_DTYPE_BF16;
  out_meta->dtype_out = LASER_DTYPE_BF16;
  out_meta->idx_dtype = LASER_DTYPE_INT64;
  out_meta->in_t = 1;
  out_meta->kt = 1;
  for (int i = 0; i < 6; ++i) {
    out_meta->perm[i] = i;
  }
}

int laser_hal_runtime_create(int device_id, laser_hal_runtime_handle_t* out_rt) {
  if (out_rt == nullptr) {
    return set_error(LASER_STATUS_INVALID_ARGUMENT, "out_rt is null");
  }
  try {
    auto* wrapper = new laser_hal_runtime_t();
    wrapper->impl = std::make_unique<laser_hal::HalRuntime>(device_id);
    *out_rt = wrapper;
    tl_last_error.clear();
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

void laser_hal_runtime_destroy(laser_hal_runtime_handle_t rt) {
  delete rt;
}

int laser_hal_runtime_stream(laser_hal_runtime_handle_t rt, int channel, uint64_t* out_stream) {
  if (rt == nullptr || out_stream == nullptr) {
    return set_error(LASER_STATUS_INVALID_ARGUMENT, "null argument to laser_hal_runtime_stream");
  }
  try {
    *out_stream = static_cast<uint64_t>(rt->impl->stream_handle(channel));
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int laser_hal_runtime_record_event(laser_hal_runtime_handle_t rt, int channel, int event_id) {
  if (rt == nullptr) return set_error(LASER_STATUS_INVALID_ARGUMENT, "rt is null");
  try {
    rt->impl->record_event(channel, event_id);
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int laser_hal_runtime_wait_event(laser_hal_runtime_handle_t rt, int wait_channel, int event_id) {
  if (rt == nullptr) return set_error(LASER_STATUS_INVALID_ARGUMENT, "rt is null");
  try {
    rt->impl->wait_event(wait_channel, event_id);
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int laser_hal_runtime_sync_all(laser_hal_runtime_handle_t rt) {
  if (rt == nullptr) return set_error(LASER_STATUS_INVALID_ARGUMENT, "rt is null");
  try {
    rt->impl->sync_all();
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int laser_hal_runtime_prefetch_l2_async(laser_hal_runtime_handle_t rt, uint64_t dev_ptr, size_t bytes, int channel) {
  if (rt == nullptr) return set_error(LASER_STATUS_INVALID_ARGUMENT, "rt is null");
  try {
    rt->impl->prefetch_l2_async(static_cast<uintptr_t>(dev_ptr), bytes, channel);
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int laser_hal_dispatch_sm120(
    const char* kernel_id,
    const uint64_t* inputs,
    size_t num_inputs,
    const uint64_t* outputs,
    size_t num_outputs,
    const LaserKernelShapeMetaC* meta,
    uint64_t stream_handle) {
  if (kernel_id == nullptr || meta == nullptr) {
    return set_error(LASER_STATUS_INVALID_ARGUMENT, "kernel_id and meta must be non-null");
  }
  try {
    std::vector<uintptr_t> in_ptrs(num_inputs);
    for (size_t i = 0; i < num_inputs; ++i) {
      in_ptrs[i] = static_cast<uintptr_t>(inputs[i]);
    }
    std::vector<uintptr_t> out_ptrs(num_outputs);
    for (size_t i = 0; i < num_outputs; ++i) {
      out_ptrs[i] = static_cast<uintptr_t>(outputs[i]);
    }
    const laser_hal::KernelShapeMeta cpp_meta = to_cpp_meta(meta);
    laser_hal::dispatch_sm120_kernel(
        std::string(kernel_id),
        in_ptrs,
        out_ptrs,
        cpp_meta,
        static_cast<uintptr_t>(stream_handle));
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int laser_static_arenas_create(int device_id, laser_static_arenas_handle_t* out_arenas) {
  if (out_arenas == nullptr) {
    return set_error(LASER_STATUS_INVALID_ARGUMENT, "out_arenas is null");
  }
  try {
    auto* wrapper = new laser_static_arenas_t();
    wrapper->impl = std::make_unique<laser_hal::StaticArenas>(device_id);
    *out_arenas = wrapper;
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

void laser_static_arenas_destroy(laser_static_arenas_handle_t arenas) {
  delete arenas;
}

int laser_static_arenas_allocate(
    laser_static_arenas_handle_t arenas,
    size_t constant_bytes,
    size_t transient_bytes,
    size_t shared_bytes,
    size_t session_bytes,
    size_t vram_budget_bytes) {
  if (arenas == nullptr) return set_error(LASER_STATUS_INVALID_ARGUMENT, "arenas is null");
  const size_t total_requested = constant_bytes + transient_bytes + shared_bytes + (session_bytes * 2);
  if (arenas->has_hook &&
      !laser_scheduler_hook_check_admission(&arenas->hook, total_requested, vram_budget_bytes)) {
    return set_error(LASER_STATUS_CAPACITY_ERROR,
                     "CapacityError: ExternalSchedulerHook rejected arena allocation");
  }
  try {
    arenas->impl->allocate(constant_bytes, transient_bytes, shared_bytes, session_bytes, vram_budget_bytes);
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int laser_static_arenas_base_ptr(laser_static_arenas_handle_t arenas, int kind, uint64_t* out_ptr) {
  if (arenas == nullptr || out_ptr == nullptr) {
    return set_error(LASER_STATUS_INVALID_ARGUMENT, "null argument to laser_static_arenas_base_ptr");
  }
  const char* kstr = arena_kind_to_str(kind);
  if (kstr == nullptr) {
    return set_error(LASER_STATUS_INVALID_ARGUMENT, "invalid arena kind");
  }
  try {
    *out_ptr = static_cast<uint64_t>(arenas->impl->arena_base_ptr(kstr));
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int laser_static_arenas_capacity_bytes(laser_static_arenas_handle_t arenas, int kind, size_t* out_bytes) {
  if (arenas == nullptr || out_bytes == nullptr) {
    return set_error(LASER_STATUS_INVALID_ARGUMENT, "null argument to laser_static_arenas_capacity_bytes");
  }
  const char* kstr = arena_kind_to_str(kind);
  if (kstr == nullptr) {
    return set_error(LASER_STATUS_INVALID_ARGUMENT, "invalid arena kind");
  }
  try {
    *out_bytes = arenas->impl->arena_capacity_bytes(kstr);
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int laser_static_arenas_swap_session(laser_static_arenas_handle_t arenas) {
  if (arenas == nullptr) return set_error(LASER_STATUS_INVALID_ARGUMENT, "arenas is null");
  arenas->impl->swap_session_buffers();
  if (arenas->has_hook) {
    laser_scheduler_hook_notify_swap(&arenas->hook, arenas->impl->active_session_bank());
  }
  return LASER_STATUS_OK;
}

int laser_static_arenas_active_session_bank(laser_static_arenas_handle_t arenas) {
  if (arenas == nullptr) return -1;
  return arenas->impl->active_session_bank();
}

int laser_static_arenas_set_steady_state_guard(laser_static_arenas_handle_t arenas, int enabled) {
  if (arenas == nullptr) return set_error(LASER_STATUS_INVALID_ARGUMENT, "arenas is null");
  arenas->impl->enable_steady_state_guard(enabled != 0);
  return LASER_STATUS_OK;
}

uint64_t laser_static_arenas_steady_state_malloc_count(laser_static_arenas_handle_t arenas) {
  if (arenas == nullptr) return 0;
  return arenas->impl->steady_state_malloc_count();
}

int laser_static_arenas_record_alloc_violation(laser_static_arenas_handle_t arenas, size_t bytes) {
  if (arenas == nullptr) return set_error(LASER_STATUS_INVALID_ARGUMENT, "arenas is null");
  try {
    arenas->impl->record_alloc_violation(bytes);
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int laser_static_arenas_set_scheduler_hook(
    laser_static_arenas_handle_t arenas,
    const LaserExternalSchedulerHookC* hook) {
  if (arenas == nullptr) return set_error(LASER_STATUS_INVALID_ARGUMENT, "arenas is null");
  if (hook == nullptr) {
    arenas->hook = LaserExternalSchedulerHookC{};
    arenas->has_hook = false;
  } else {
    arenas->hook = *hook;
    arenas->has_hook = true;
  }
  return LASER_STATUS_OK;
}

int laser_budget_validate(size_t requested_bytes, size_t budget_bytes) {
  try {
    laser_hal::BudgetBroker::validate_budget(requested_bytes, budget_bytes);
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int laser_mirrored_ring_create(
    size_t window_len,
    size_t elem_bytes,
    uint64_t external_device_ptr,
    laser_mirrored_ring_handle_t* out_ring) {
  if (out_ring == nullptr) return set_error(LASER_STATUS_INVALID_ARGUMENT, "out_ring is null");
  try {
    auto* wrapper = new laser_mirrored_ring_t();
    wrapper->impl = std::make_unique<laser_hal::MirroredRingBuffer>(
        window_len, elem_bytes, static_cast<uintptr_t>(external_device_ptr));
    *out_ring = wrapper;
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

void laser_mirrored_ring_destroy(laser_mirrored_ring_handle_t ring) {
  delete ring;
}

int laser_mirrored_ring_stage_write(
    laser_mirrored_ring_handle_t ring,
    uint64_t src_ptr,
    size_t elem_count,
    uint64_t stream_handle) {
  if (ring == nullptr) return set_error(LASER_STATUS_INVALID_ARGUMENT, "ring is null");
  try {
    ring->impl->stage_write(
        static_cast<uintptr_t>(src_ptr),
        elem_count,
        static_cast<uintptr_t>(stream_handle));
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int laser_mirrored_ring_commit(laser_mirrored_ring_handle_t ring, uint64_t step_id) {
  if (ring == nullptr) return set_error(LASER_STATUS_INVALID_ARGUMENT, "ring is null");
  try {
    ring->impl->commit(step_id);
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int laser_mirrored_ring_rollback(laser_mirrored_ring_handle_t ring) {
  if (ring == nullptr) return set_error(LASER_STATUS_INVALID_ARGUMENT, "ring is null");
  ring->impl->rollback();
  return LASER_STATUS_OK;
}

int laser_mirrored_ring_contiguous_ptr(laser_mirrored_ring_handle_t ring, uint64_t* out_ptr) {
  if (ring == nullptr || out_ptr == nullptr) {
    return set_error(LASER_STATUS_INVALID_ARGUMENT, "null argument to laser_mirrored_ring_contiguous_ptr");
  }
  *out_ptr = static_cast<uint64_t>(ring->impl->contiguous_read_ptr());
  return LASER_STATUS_OK;
}

int laser_mirrored_ring_segments(
    laser_mirrored_ring_handle_t ring,
    RingSegmentDesc* out_segs,
    size_t max_segs,
    size_t* out_count) {
  if (ring == nullptr || out_count == nullptr) {
    return set_error(LASER_STATUS_INVALID_ARGUMENT, "null argument to laser_mirrored_ring_segments");
  }
  auto segs = ring->impl->segment_descriptors();
  *out_count = segs.size();
  if (out_segs != nullptr) {
    const size_t n = std::min(max_segs, segs.size());
    for (size_t i = 0; i < n; ++i) {
      out_segs[i] = segs[i];
    }
  }
  return LASER_STATUS_OK;
}

int laser_mirrored_ring_meta(
    laser_mirrored_ring_handle_t ring,
    uint64_t* out_step_id,
    size_t* out_head,
    size_t* out_tail,
    size_t* out_valid_len,
    uint64_t* out_total_written) {
  if (ring == nullptr) return set_error(LASER_STATUS_INVALID_ARGUMENT, "ring is null");
  const auto meta = ring->impl->committed_meta();
  if (out_step_id) *out_step_id = meta.step_id;
  if (out_head) *out_head = meta.head;
  if (out_tail) *out_tail = meta.tail;
  if (out_valid_len) *out_valid_len = meta.valid_len;
  if (out_total_written) *out_total_written = meta.total_written;
  return LASER_STATUS_OK;
}

int laser_zero_copy_channel_create(
    size_t capacity,
    size_t slot_bytes,
    int latest_mode,
    int use_device_mem,
    laser_zero_copy_channel_handle_t* out_ch) {
  if (out_ch == nullptr) return set_error(LASER_STATUS_INVALID_ARGUMENT, "out_ch is null");
  try {
    auto* wrapper = new laser_zero_copy_channel_t();
    wrapper->impl = std::make_unique<laser_hal::ZeroCopyChannel>(
        capacity, slot_bytes, latest_mode ? "latest" : "fifo", use_device_mem != 0);
    *out_ch = wrapper;
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

void laser_zero_copy_channel_destroy(laser_zero_copy_channel_handle_t ch) {
  delete ch;
}

int laser_zero_copy_channel_acquire_write(
    laser_zero_copy_channel_handle_t ch,
    uint64_t seq_id,
    BusEnvelopeC* out_env,
    uint64_t* out_data_ptr) {
  if (ch == nullptr || out_env == nullptr || out_data_ptr == nullptr) {
    return set_error(LASER_STATUS_INVALID_ARGUMENT, "null argument to acquire_write");
  }
  try {
    auto lease = ch->impl->acquire_write_lease(seq_id);
    out_env->seq_id = lease.seq_id;
    out_env->timestamp_ns = 0;
    out_env->payload_bytes = lease.payload_bytes;
    out_env->slot_idx = lease.slot_idx;
    out_env->valid = 1;
    *out_data_ptr = static_cast<uint64_t>(lease.data_ptr);
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int laser_zero_copy_channel_publish(
    laser_zero_copy_channel_handle_t ch,
    uint32_t slot_idx,
    uint64_t seq_id,
    size_t payload_bytes) {
  if (ch == nullptr) return set_error(LASER_STATUS_INVALID_ARGUMENT, "ch is null");
  try {
    laser_hal::WriteSlotLease lease{};
    lease.seq_id = seq_id;
    lease.slot_idx = slot_idx;
    lease.capacity_bytes = ch->impl->slot_bytes();
    lease.payload_bytes = payload_bytes > 0 ? payload_bytes : ch->impl->slot_bytes();
    lease.active = true;
    ch->impl->publish(lease, payload_bytes);
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int laser_zero_copy_channel_acquire_read(
    laser_zero_copy_channel_handle_t ch,
    uint64_t expected_min_seq,
    BusEnvelopeC* out_env,
    uint64_t* out_data_ptr) {
  if (ch == nullptr || out_env == nullptr || out_data_ptr == nullptr) {
    return set_error(LASER_STATUS_INVALID_ARGUMENT, "null argument to acquire_read");
  }
  try {
    auto lease = ch->impl->acquire_read_lease(expected_min_seq);
    out_env->seq_id = lease.seq_id;
    out_env->timestamp_ns = 0;
    out_env->payload_bytes = lease.payload_bytes;
    out_env->slot_idx = lease.slot_idx;
    out_env->valid = 1;
    *out_data_ptr = static_cast<uint64_t>(lease.data_ptr);
    return LASER_STATUS_OK;
  } catch (const std::exception& e) {
    return translate_exception(e);
  }
}

int laser_zero_copy_channel_release_read(
    laser_zero_copy_channel_handle_t ch,
    uint32_t slot_idx) {
  if (ch == nullptr) return set_error(LASER_STATUS_INVALID_ARGUMENT, "ch is null");
  laser_hal::ReadSlotLease lease{};
  lease.slot_idx = slot_idx;
  lease.active = true;
  ch->impl->release_read_lease(lease);
  return LASER_STATUS_OK;
}

size_t laser_zero_copy_channel_unread_count(laser_zero_copy_channel_handle_t ch) {
  if (ch == nullptr) return 0;
  return ch->impl->unread_count();
}

int laser_hal_list_provenance(
    KernelProvenanceC* out_items,
    size_t max_items,
    size_t* out_count) {
  if (out_count == nullptr) {
    return set_error(LASER_STATUS_INVALID_ARGUMENT, "out_count is null");
  }
  auto list = laser_hal::list_sm120_kernel_provenance();
  if (out_items != nullptr) {
    const size_t n = std::min(max_items, list.size());
    for (size_t i = 0; i < n; ++i) {
      out_items[i] = list[i];
    }
    *out_count = n;
  } else {
    *out_count = list.size();
  }
  return LASER_STATUS_OK;
}

int laser_scheduler_hook_check_admission(
    const LaserExternalSchedulerHookC* hook,
    size_t requested_bytes,
    size_t budget_bytes) {
  if (hook != nullptr && hook->on_admission_check != nullptr) {
    return hook->on_admission_check(hook->user_data, requested_bytes, budget_bytes);
  }
  return (requested_bytes <= budget_bytes) ? 1 : 0;
}

void laser_scheduler_hook_notify_swap(
    const LaserExternalSchedulerHookC* hook,
    int new_bank) {
  if (hook != nullptr && hook->on_session_swap != nullptr) {
    hook->on_session_swap(hook->user_data, new_bank);
  }
}

void laser_scheduler_hook_emit_slice(
    const LaserExternalSchedulerHookC* hook,
    const LaserResourceSliceC* slice) {
  if (hook != nullptr && hook->on_telemetry_slice != nullptr && slice != nullptr) {
    hook->on_telemetry_slice(hook->user_data, slice);
  }
}

void laser_hal_reset_kernel_hit_counts(void) {
  laser_hal::reset_sm120_kernel_hit_counts();
}

size_t laser_hal_format_kernel_hit_counts_json(char* out_buf, size_t buf_bytes) {
  const std::string js = laser_hal::format_sm120_kernel_hit_counts_json();
  if (out_buf != nullptr && buf_bytes > 0) {
    const size_t n = std::min(buf_bytes - 1, js.size());
    std::memcpy(out_buf, js.data(), n);
    out_buf[n] = '\0';
  }
  return js.size();
}

}  // extern "C"
