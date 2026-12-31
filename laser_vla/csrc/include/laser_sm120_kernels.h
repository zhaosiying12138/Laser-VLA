#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

#include "laser_hal_abi.h"

namespace laser_hal {

struct KernelShapeMeta {
  // GEMM / Quantize params
  int64_t M = 0;
  int64_t N = 0;
  int64_t K = 0;
  int epilogue = LASER_EPILOGUE_NONE;
  int quantize_out = 0;
  int sf_layout = LASER_SF_LINEAR;
  int mxfp8_inputs = 0;
  float alpha = 1.0f;
  float eps = 1e-6f;
  int has_bias = 0;
  int has_residual = 0;
  int tile_config = 0;  // 0=default, 1=smallm, 2=streamk, 3=adaln_swiglu
  int precision_mode = LASER_PRECISION_BF16;  // 0=BF16, 1=MXFP8, 2=NVFP4, 3=INT8, 4=FP8
  int block_size = 32;  // 32 for MXFP8 (1x32), 16 for NVFP4 (1x16)
  float global_scale = 1.0f;

  // Attention & RoPE / KV-ring params
  int batch = 1;
  int q_tokens = 0;
  int kv_tokens = 0;
  int kv_stride = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int d_rot = 0;
  int kv_seq_offset = 0;
  int kv_seq_stride = 0;
  int segments = 0;
  int max_segment_tokens = 0;
  int causal = 0;
  int window_size = 0;
  int banded_width = 0;
  float scale = 0.0f;
  int is_bf16 = 1;
  int use_ring_segments = 0;
  int layout_bhsd = -1;
  int has_qk_norm = -1;

  // Fused Norm + AdaLN/AdaRMS + Gated Residual params
  int has_res_gate = 0;
  int has_norm_w = 1;
  int has_ada_scale = 0;
  int has_ada_shift = 0;
  int ada_add_one = 1;
  int ada_broadcast = 0;

  // GatedDeltaNet params
  int seq_len = 0;
  int h_k = 0;
  int h_v = 0;
  int d_k = 0;
  int d_v = 0;
  int use_qk_l2norm = 1;
  int use_g = 1;
  int use_beta_sigmoid = 0;
  int store_final_state = 1;

  // Action MegaKernel params
  int hidden_dim = 0;
  int ffn_dim = 0;
  int num_steps = 1;
  int num_layers = 1;
  float dt = 0.1f;
  int use_pdl = 1;
  int act_kind = LASER_EPILOGUE_SILU;

  // Image Pack params
  int in_h = 0;
  int in_w = 0;
  int out_h = 0;
  int out_w = 0;
  int patch_size = 14;
  int is_chw = 0;
  int out_dtype = LASER_DTYPE_BF16;
  float mean[3] = {0.5f, 0.5f, 0.5f};
  float inv_std[3] = {2.0f, 2.0f, 2.0f};

  // Generic Tier-2 TensorOp params
  int op_kind = 0;
  int ndim = 0;
  int dtype_in = LASER_DTYPE_BF16;
  int dtype_out = LASER_DTYPE_BF16;
  int idx_dtype = LASER_DTYPE_INT64;
  int bcast_mode = 0;
  int concat_axis = 0;
  int out_nchw = 0;
  int in_c = 0;
  int out_c = 0;
  int in_t = 1;
  int kt = 1;
  int kh = 0;
  int kw = 0;
  float scalar_b = 0.0f;
  int64_t dims[6] = {0, 0, 0, 0, 0, 0};
  int64_t sub_dims[6] = {0, 0, 0, 0, 0, 0};
  int64_t offsets[6] = {0, 0, 0, 0, 0, 0};
  int perm[6] = {0, 1, 2, 3, 4, 5};
};

std::vector<KernelProvenanceC> list_sm120_kernel_provenance();

cudaError_t launch_apxinf_segmented_attn_l0(
    const void* query,
    const void* key,
    const void* value,
    const uint32_t* offsets,
    void* output,
    int segments,
    int max_segment_tokens,
    int total_tokens,
    int heads,
    int head_dim,
    float scale,
    int is_bf16,
    cudaStream_t stream);

cudaError_t launch_laser_flash_attn_split_kv_sm120(
    const void* query,
    const void* key,
    const void* value,
    const uint32_t* cu_seqlens,
    const RingSegmentDesc* ring_segments,
    int num_ring_segments,
    void* output,
    int batch,
    int q_tokens,
    int kv_tokens,
    int kv_stride,
    int q_heads,
    int kv_heads,
    int head_dim,
    int segments,
    int causal,
    int window_size,
    int banded_width,
    float scale,
    int is_bf16,
    cudaStream_t stream,
    int layout_bhsd = 0,
    int use_pdl = 0,
    const void* key2 = nullptr,
    const void* value2 = nullptr,
    int kv_seg0_len = 0,
    int kv2_stride = 0);

cudaError_t launch_cutlass_sm120_uncovered_gemm(
    const void* a_ptr,
    const void* b_ptr,
    const void* sfa_ptr,
    const void* sfb_ptr,
    const void* bias_ptr,
    const void* residual_or_norm_w_ptr,
    void* out_ptr,
    void* out_sf_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream);

cudaError_t launch_cutlass_sm120_nvfp4_gemm(
    const void* a_ptr,
    const void* b_ptr,
    const void* sfa_ptr,
    const void* sfb_ptr,
    const void* bias_ptr,
    const void* residual_or_norm_w_ptr,
    void* out_ptr,
    void* out_sf_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream);

cudaError_t launch_cutlass_sm120_int8_gemm(
    const void* a_ptr,
    const void* b_ptr,
    const void* sa_ptr,
    const void* sb_ptr,
    const void* bias_ptr,
    const void* residual_or_norm_w_ptr,
    void* out_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream);

cudaError_t launch_cutlass_sm120_adaln_swiglu(
    const void* x_ptr,
    const void* w_gate_up_ptr,
    const void* shift_ptr,
    const void* scale_ptr,
    const void* norm_w_ptr,
    const void* bias_ptr,
    void* out_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream);

cudaError_t launch_laser_gated_deltanet_rec_sm120(
    const void* q_ptr,
    const void* k_ptr,
    const void* v_ptr,
    const void* g_ptr,
    const void* beta_ptr,
    const void* h0_ptr,
    void* o_ptr,
    void* ht_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream);

cudaError_t launch_laser_action_megakernel_pdl_sm120(
    const void* x_in_ptr,
    const void* cond_ptr,
    const ActionStepDesc* step_descs_dev,
    void* x_out_ptr,
    void* workspace_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream);

cudaError_t launch_laser_action_loop_sm120(
    const ActionOpDesc* ops_dev,
    uint32_t num_ops,
    const ActionPtrTable& ptr_table,
    const KernelShapeMeta& meta,
    cudaStream_t stream);

cudaError_t launch_laser_uint8_image_pack_sm120(
    const uint8_t* img_ptr,
    void* out_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream);

cudaError_t launch_l2_prefetch_touch(
    const void* dev_ptr,
    size_t bytes,
    cudaStream_t stream);

void init_cublaslt_workspace(int device_id = 0);
void init_gdn_scratch_workspace(int device_id = 0);
void init_flash_splitkv_scratch(int device_id = 0);
void init_action_megakernel_scratch(int device_id = 0);
int cached_sm_count(int device_id = 0);

bool try_cublaslt_matmul_sm120(
    const void* a_ptr,
    const void* b_ptr,
    const void* sfa_ptr,
    const void* sfb_ptr,
    const void* bias_ptr,
    const void* residual_or_norm_w_ptr,
    void* out_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream);

void dispatch_sm120_kernel(
    const std::string& kernel_id,
    const std::vector<uintptr_t>& inputs,
    const std::vector<uintptr_t>& outputs,
    const KernelShapeMeta& meta,
    uintptr_t stream_ptr);

void reset_sm120_kernel_hit_counts();
std::string format_sm120_kernel_hit_counts_json();

}  // namespace laser_hal
