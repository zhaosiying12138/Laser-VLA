#pragma once

#include "laser_hal_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

// Opaque C handles for pure C/C++ IREE HAL integration
typedef struct laser_hal_runtime_t* laser_hal_runtime_handle_t;
typedef struct laser_static_arenas_t* laser_static_arenas_handle_t;
typedef struct laser_mirrored_ring_t* laser_mirrored_ring_handle_t;
typedef struct laser_zero_copy_channel_t* laser_zero_copy_channel_handle_t;

typedef enum LaserStatusCode {
  LASER_STATUS_OK = 0,
  LASER_STATUS_INVALID_ARGUMENT = -1,
  LASER_STATUS_CAPACITY_ERROR = -2,
  LASER_STATUS_STALE_SEQ_ERROR = -3,
  LASER_STATUS_BACKPRESSURE_ERROR = -4,
  LASER_STATUS_STEADY_STATE_ALLOC_VIOLATION = -5,
  LASER_STATUS_CUDA_ERROR = -6,
  LASER_STATUS_INTERNAL_ERROR = -7
} LaserStatusCode;

typedef struct LaserKernelShapeMetaC {
  int64_t M;
  int64_t N;
  int64_t K;
  int32_t epilogue;
  int32_t quantize_out;
  int32_t sf_layout;
  int32_t mxfp8_inputs;
  float alpha;
  float eps;
  int32_t has_bias;
  int32_t has_residual;
  int32_t tile_config;
  int32_t precision_mode;
  int32_t block_size;
  float global_scale;

  // Attention & RoPE / KV-ring params
  int32_t batch;
  int32_t q_tokens;
  int32_t kv_tokens;
  int32_t kv_stride;
  int32_t q_heads;
  int32_t kv_heads;
  int32_t head_dim;
  int32_t d_rot;
  int32_t kv_seq_offset;
  int32_t kv_seq_stride;
  int32_t segments;
  int32_t max_segment_tokens;
  int32_t causal;
  int32_t window_size;
  int32_t banded_width;
  float scale;
  int32_t is_bf16;
  int32_t use_ring_segments;
  int32_t layout_bhsd;
  int32_t has_qk_norm;

  // Fused Norm + AdaLN/AdaRMS + Gated Residual params
  int32_t has_res_gate;
  int32_t has_norm_w;
  int32_t has_ada_scale;
  int32_t has_ada_shift;
  int32_t ada_add_one;
  int32_t ada_broadcast;

  // Linear recurrence params
  int32_t seq_len;
  int32_t h_k;
  int32_t h_v;
  int32_t d_k;
  int32_t d_v;
  int32_t use_qk_l2norm;
  int32_t use_g;
  int32_t use_beta_sigmoid;
  int32_t store_final_state;

  // Action MegaKernel params
  int32_t hidden_dim;
  int32_t ffn_dim;
  int32_t num_steps;
  int32_t num_layers;
  float dt;
  int32_t use_pdl;
  int32_t act_kind;

  // Image Pack params
  int32_t in_h;
  int32_t in_w;
  int32_t out_h;
  int32_t out_w;
  int32_t patch_size;
  int32_t is_chw;
  int32_t out_dtype;
  float mean[3];
  float inv_std[3];

  // Generic Tier-2 TensorOp params
  int32_t op_kind;
  int32_t ndim;
  int32_t dtype_in;
  int32_t dtype_out;
  int32_t idx_dtype;
  int32_t bcast_mode;
  int32_t concat_axis;
  int32_t out_nchw;
  int32_t in_c;
  int32_t out_c;
  int32_t in_t;
  int32_t kt;
  int32_t kh;
  int32_t kw;
  float scalar_b;
  int64_t dims[6];
  int64_t sub_dims[6];
  int64_t offsets[6];
  int32_t perm[6];
} LaserKernelShapeMetaC;

// Paper-2 dynamic scheduling extension hook (decoupled from static compiler solver)
typedef struct LaserResourceSliceC {
  const char* resource_id;
  const char* phase;
  double t_start_us;
  double t_end_us;
  float unit_share;
  float bw_gbs;
} LaserResourceSliceC;

typedef struct LaserExternalSchedulerHookC {
  void* user_data;
  int (*on_admission_check)(void* user_data, size_t requested_bytes, size_t budget_bytes);
  void (*on_session_swap)(void* user_data, int new_bank);
  void (*on_telemetry_slice)(void* user_data, const LaserResourceSliceC* slice);
} LaserExternalSchedulerHookC;

// Last error message for the calling thread.
const char* laser_hal_last_error(void);

// Initialize a LaserKernelShapeMetaC struct with canonical defaults.
void laser_kernel_shape_meta_init(LaserKernelShapeMetaC* out_meta);

// 4-Channel Async HalRuntime API
int laser_hal_runtime_create(int device_id, laser_hal_runtime_handle_t* out_rt);
void laser_hal_runtime_destroy(laser_hal_runtime_handle_t rt);
int laser_hal_runtime_stream(laser_hal_runtime_handle_t rt, int channel, uint64_t* out_stream);
int laser_hal_runtime_record_event(laser_hal_runtime_handle_t rt, int channel, int event_id);
int laser_hal_runtime_wait_event(laser_hal_runtime_handle_t rt, int wait_channel, int event_id);
int laser_hal_runtime_sync_all(laser_hal_runtime_handle_t rt);
int laser_hal_runtime_prefetch_l2_async(laser_hal_runtime_handle_t rt, uint64_t dev_ptr, size_t bytes, int channel);

// CUDA Graph capture-safe SM120 kernel dispatch wrapper.
// Zero cudaDeviceSynchronize / cudaStreamSynchronize / cudaMalloc inside.
int laser_hal_dispatch_sm120(
    const char* kernel_id,
    const uint64_t* inputs,
    size_t num_inputs,
    const uint64_t* outputs,
    size_t num_outputs,
    const LaserKernelShapeMetaC* meta,
    uint64_t stream_handle);

// StaticArenas + SteadyStateAllocGuard + BudgetBroker API
int laser_static_arenas_create(int device_id, laser_static_arenas_handle_t* out_arenas);
void laser_static_arenas_destroy(laser_static_arenas_handle_t arenas);
int laser_static_arenas_allocate(
    laser_static_arenas_handle_t arenas,
    size_t constant_bytes,
    size_t transient_bytes,
    size_t shared_bytes,
    size_t session_bytes,
    size_t vram_budget_bytes);
int laser_static_arenas_base_ptr(laser_static_arenas_handle_t arenas, int kind, uint64_t* out_ptr);
int laser_static_arenas_capacity_bytes(laser_static_arenas_handle_t arenas, int kind, size_t* out_bytes);
int laser_static_arenas_swap_session(laser_static_arenas_handle_t arenas);
int laser_static_arenas_active_session_bank(laser_static_arenas_handle_t arenas);
int laser_static_arenas_set_steady_state_guard(laser_static_arenas_handle_t arenas, int enabled);
uint64_t laser_static_arenas_steady_state_malloc_count(laser_static_arenas_handle_t arenas);
int laser_static_arenas_record_alloc_violation(laser_static_arenas_handle_t arenas, size_t bytes);
int laser_static_arenas_set_scheduler_hook(
    laser_static_arenas_handle_t arenas,
    const LaserExternalSchedulerHookC* hook);
int laser_budget_validate(size_t requested_bytes, size_t budget_bytes);

// MirroredRingBuffer + MultiSegmentRing API
int laser_mirrored_ring_create(
    size_t window_len,
    size_t elem_bytes,
    uint64_t external_device_ptr,
    laser_mirrored_ring_handle_t* out_ring);
void laser_mirrored_ring_destroy(laser_mirrored_ring_handle_t ring);
int laser_mirrored_ring_stage_write(
    laser_mirrored_ring_handle_t ring,
    uint64_t src_ptr,
    size_t elem_count,
    uint64_t stream_handle);
int laser_mirrored_ring_commit(laser_mirrored_ring_handle_t ring, uint64_t step_id);
int laser_mirrored_ring_rollback(laser_mirrored_ring_handle_t ring);
int laser_mirrored_ring_contiguous_ptr(laser_mirrored_ring_handle_t ring, uint64_t* out_ptr);
int laser_mirrored_ring_segments(
    laser_mirrored_ring_handle_t ring,
    RingSegmentDesc* out_segs,
    size_t max_segs,
    size_t* out_count);
int laser_mirrored_ring_meta(
    laser_mirrored_ring_handle_t ring,
    uint64_t* out_step_id,
    size_t* out_head,
    size_t* out_tail,
    size_t* out_valid_len,
    uint64_t* out_total_written);

// ZeroCopyChannel API
int laser_zero_copy_channel_create(
    size_t capacity,
    size_t slot_bytes,
    int latest_mode,
    int use_device_mem,
    laser_zero_copy_channel_handle_t* out_ch);
void laser_zero_copy_channel_destroy(laser_zero_copy_channel_handle_t ch);
int laser_zero_copy_channel_acquire_write(
    laser_zero_copy_channel_handle_t ch,
    uint64_t seq_id,
    BusEnvelopeC* out_env,
    uint64_t* out_data_ptr);
int laser_zero_copy_channel_publish(
    laser_zero_copy_channel_handle_t ch,
    uint32_t slot_idx,
    uint64_t seq_id,
    size_t payload_bytes);
int laser_zero_copy_channel_acquire_read(
    laser_zero_copy_channel_handle_t ch,
    uint64_t expected_min_seq,
    BusEnvelopeC* out_env,
    uint64_t* out_data_ptr);
int laser_zero_copy_channel_release_read(
    laser_zero_copy_channel_handle_t ch,
    uint32_t slot_idx);
size_t laser_zero_copy_channel_unread_count(laser_zero_copy_channel_handle_t ch);

// Provenance enumeration
int laser_hal_list_provenance(
    KernelProvenanceC* out_items,
    size_t max_items,
    size_t* out_count);

// Per-kernel dispatch hit-count telemetry
void laser_hal_reset_kernel_hit_counts(void);
size_t laser_hal_format_kernel_hit_counts_json(char* out_buf, size_t buf_bytes);

// External scheduler hook dispatch helpers
int laser_scheduler_hook_check_admission(
    const LaserExternalSchedulerHookC* hook,
    size_t requested_bytes,
    size_t budget_bytes);
void laser_scheduler_hook_notify_swap(
    const LaserExternalSchedulerHookC* hook,
    int new_bank);
void laser_scheduler_hook_emit_slice(
    const LaserExternalSchedulerHookC* hook,
    const LaserResourceSliceC* slice);

#ifdef __cplusplus
}
#endif
