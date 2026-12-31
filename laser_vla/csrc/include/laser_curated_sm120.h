// SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
// ATTRIBUTION: source_repo=https://github.com/LiangSu8899/FlashRT.git commit=a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004 file=csrc/kernels/pdl_launch.cuh;csrc/kernels/w4a16_gemm_sm120.cu;csrc/kernels/fp4_w4a4_mma_cksplit_sm120.cu;csrc/kernels/fp4_w4a4_mma_warpsplit_sm120.cu;csrc/attention/fmha_fp8_causal_gqa_sm120.cu symbol=flash_rt::pdl::launch;w4a16_gemm_sm120_bf16;fp4_w4a4_mma_cksplit_bf16out;fp4_w4a4_mma_sm120_warpsplit_bf16out;fmha_fp8_kernel license=Apache-2.0
// ATTRIBUTION: source_repo=https://github.com/X-Square-Robot/xinfer.git commit=e516c5ea7ed9f7c2ffe284034223de67c0d307ca file=xinfer/ops/backends/cuda/src/gemm/sm120/streamk_bf16_sm120.cu;xinfer/ops/backends/cuda/src/gemm/sm120/tile_mxfp8_sm120.cu;xinfer/ops/backends/cuda/src/gemm/sm120/tile_nvfp4_sm120.cu;xinfer/ops/backends/cuda/src/norm/nvfp4_norm_quant.cu;xinfer/ops/backends/cuda/src/attention/attention_kvcache_splitkv.cu;xinfer/ops/backends/cuda/src/gated_delta_rule/gated_delta_rule_prefill_chunk32.cu;xinfer/ops/backends/cuda/src/norm/double_adarmsnorm.cu;xinfer/ops/backends/cuda/src/denoise_output/denoise_output_euler_kernel.cu symbol=gemm_streamk_bf16_sm120;tile_mxfp8_kernel;tile_nvfp4_128_kernel;tile_nvfp4_256_kernel;layernorm_quant_nvfp4_rowreg_kernel;launch_attention_kvcache_splitkv;LaunchChunk32;DoubleAdaRMSNormBf16H1024Kernel;denoise_output::Launch license=Apache-2.0

#pragma once

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#include "laser_hal_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum LaserCuratedW8Fmt {
  LASER_W8_FMT_INT8 = 0,
  LASER_W8_FMT_MXFP8 = 1,
  LASER_W8_FMT_FP8 = 2,
  LASER_W8_FMT_INT8_B32 = 3,
  LASER_W8_FMT_INT8_B32_E8M0 = 4
} LaserCuratedW8Fmt;

typedef enum LaserCuratedAttnMode {
  LASER_ATTN_NONCAUSAL_VIT = 0,
  LASER_ATTN_CAUSAL_GQA = 1,
  LASER_ATTN_CROSS = 2
} LaserCuratedAttnMode;

typedef enum LaserCuratedNormMode {
  LASER_NORM_RMS = 0,
  LASER_NORM_ONE_PLUS_W_RMS = 1,
  LASER_NORM_LAYERNORM = 2,
  LASER_NORM_ADA_RMS = 3,
  LASER_NORM_DOUBLE_ADA_RMS = 4
} LaserCuratedNormMode;

// Pre-allocates static scratch workspaces (split-K partials, Stream-K barriers,
// Split-KV attention buffers, Chunk-32 WY state buffers) so steady-state graph
// execution performs zero device allocations.
void laser_curated_init_workspaces(int device_id);
void laser_curated_init_attn_gdn_workspaces(int device_id);

// ============================================================================
// 1. Full-Spectrum SM120 GEMMs (curated_gemm_sm120.cu)
// ============================================================================

// Skinny weight-only NVFP4 GEMM (W4A16) for 1 <= M <= 64.
// Computes D[M, N] = alpha * (A[M, K] @ W[N, K]^T) + bias[N] + residual[M, N].
// A is BF16 [M, K]; W is packed E2M1 [N, K/2]; SFB is UE4M3 [N, K/16] (linear or 128x4 swizzled).
int laser_curated_w4a16_skinny_sm120(
    const void* a_bf16,
    const void* w_fp4,
    const void* sfb,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    int sf_layout,
    int enable_pdl,
    void* stream);

int laser_curated_w4a16_skinny_epi_sm120(
    const void* a_bf16,
    const void* w_fp4,
    const void* sfb,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    int sf_layout,
    int epilogue,
    int enable_pdl,
    void* stream);

// Skinny W8A16 / FP8 GEMM for 1 <= M <= 64.
// w_fmt=0: INT8 W[N,K] + per-channel float w_scale[N] (or nullptr -> alpha).
// w_fmt=1: MXFP8 E4M3 W[N,K] + UE8M0 SFB[N,K/32] (linear or 128x4 swizzled).
// w_fmt=2: FP8 E4M3 W[N,K] + per-channel float w_scale[N] (quantizes BF16 A on-the-fly in smem).
int laser_curated_w8a16_skinny_sm120(
    const void* a_bf16,
    const void* w_q8,
    const void* scale_or_sfb,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int64_t M,
    int64_t N,
    int64_t K,
    int w_fmt,
    float alpha,
    int sf_layout,
    int enable_pdl,
    void* stream);

int laser_curated_w8a16_skinny_epi_sm120(
    const void* a_bf16,
    const void* w_q8,
    const void* scale_or_sfb,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int64_t M,
    int64_t N,
    int64_t K,
    int w_fmt,
    float alpha,
    int sf_layout,
    int epilogue,
    int enable_pdl,
    void* stream);

// Fast warp-specialized TMA INT8 1x32 block-scaled W8A16 kernel (linear SF, K%256==0 / K%512==0 for E8M0).
// Returns cudaSuccess on launch, or cudaErrorNotSupported/cudaErrorInvalidValue if preconditions aren't met.
int laser_curated_w8a16_int8_b32_tma_sm120(
    const void* a_bf16,
    const void* w_int8,
    const void* scale_or_sfb,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int64_t M,
    int64_t N,
    int64_t K,
    int w_fmt,
    float alpha,
    int sf_layout,
    int epilogue,
    int enable_pdl,
    void* stream);

int laser_curated_bf16_skinny_sm120(
    const void* a_bf16,
    const void* w_bf16,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    int enable_pdl,
    void* stream);

int laser_curated_w8a8_skinny_sm120(
    const void* a_fp8,
    const void* b_fp8,
    const void* sfa,
    const void* sfb,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    int sf_layout,
    int epilogue,
    int enable_pdl,
    void* stream);

typedef struct LaserSkinnyFusedEpilogueC {
  int precision_mode;
  int mxfp8_inputs;
  int epilogue;
  int quantize_out;
  int sf_layout;
  int has_bias;
  int has_residual;
  int has_res_gate;
  int has_norm_w;
  int has_ada_scale;
  int has_ada_shift;
  int ada_add_one;
  int ada_broadcast;
  int64_t ada_stride;
  float alpha;
  float global_scale;
  float eps;
  const void* bias;
  const void* residual;
  const void* res_gate;
  const void* norm_w;
  const void* ada_scale;
  const void* ada_shift;
  void* res_out;
  void* out;
  void* out_scale;
} LaserSkinnyFusedEpilogueC;

// Fused 1 <= M <= 64 skinny GEMM + K-split partial consumer:
// Supports LASER_EPILOGUE_SWIGLU / GEGLU (over [Gate|Up] packed N = 2*H -> [M, H]),
// LASER_EPILOGUE_RMSNORM / RES_RMSNORM / RES_ADARMS (with optional res_gate, norm_w,
// ada_scale/shift, zero-copy ada_stride, and optional BF16 or MXFP8 quantized out).
int laser_curated_skinny_fused_sm120(
    const void* a_ptr,
    const void* b_ptr,
    const void* sfa_ptr,
    const void* sfb_ptr,
    int64_t M,
    int64_t N,
    int64_t K,
    const LaserSkinnyFusedEpilogueC* epi_desc,
    int enable_pdl,
    void* stream);

// 82-SM wave-balanced Mid-M GEMM (1 <= M <= 256, primary regime 64 <= M <= 256).
// Dispatches Stream-K BF16 (64x128x32 occupancy=1), cksplit/96x128 NVFP4 W4A4,
// or wave-balanced MXFP8/FP8 MMA kernels.
int laser_curated_midm_gemm_sm120(
    const void* a_ptr,
    const void* b_ptr,
    const void* sfa_ptr,
    const void* sfb_ptr,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int64_t M,
    int64_t N,
    int64_t K,
    int precision_mode,
    int sf_layout,
    float alpha,
    int enable_pdl,
    void* stream);

// Persistent TMA Stream-K / Tile GateUp+GLU BF16 GEMM (raw [2N, K] = [W_gate; W_up]).
// Supports epilogue=LASER_EPILOGUE_SWIGLU (5) or LASER_EPILOGUE_GEGLU (6) + optional bias[2N].
int laser_curated_tma_streamk_glu_bf16_sm120(
    const void* a_bf16,
    const void* w_2n_k_bf16,
    const void* bias_2n_bf16,
    void* out_bf16,
    int64_t M,
    int64_t H_out,
    int64_t K,
    int epilogue,
    int enable_pdl,
    void* stream);

// Offline/init-time packer from standard row-major MXFP8 W[N, K] + SFB[N, K/32] (linear or 128x4)
// into nk_tile256 layout ([N/256][K/64][256*64 data + 1024B E8M0 scales]).
// epilogue_hint: LASER_EPILOGUE_NONE/RESIDUAL_ADD/GELU (plain row order), or -1 for RoPE pair order.
int laser_pack_mxfp8_nk_tile256_sm120(
    const void* w_fp8,
    const void* sfb,
    int src_sf_layout,
    void* packed_out,
    int64_t N,
    int64_t K,
    int rope_cols,
    void* stream);

// Whole-tile SM120 TMA+MMA MXFP8 GEMM on nk_tile256 packed weights (zero cross-CTA sync).
// Supports:
//   - epilogue = LASER_EPILOGUE_GELU + quantize_out = LASER_PRECISION_MXFP8 (gelu_quant128)
//   - epilogue = LASER_EPILOGUE_NONE with rope_ptr != nullptr && rope_cols > 0 (qkv_rope -> BF16)
//   - epilogue = LASER_EPILOGUE_RESIDUAL_ADD / NONE (residual_kernel -> BF16)
int laser_curated_tile_mxfp8_sm120(
    const void* a_fp8,
    const void* sfa_swizzled,
    const void* w_packed_nk256,
    const void* bias_bf16,
    const void* residual_bf16,
    const float* rope_pairs4,
    void* out_ptr,
    void* out_scale,
    int64_t M,
    int64_t N,
    int64_t K,
    int rope_cols,
    int epilogue,
    int quantize_out,
    int sf_layout,
    int enable_pdl,
    void* stream);

// CUTLASS SM120a 128x128x256 NVFP4 W4A4 GEMM with fused per-col bias + GELU + packed NVFP4
// + UE4M3 swizzled SF output (for M > 64).
int laser_cutlass_nvfp4_gelu_fp4out_sm120(
    const void* a_packed,
    const void* b_packed,
    const void* sfa,
    const void* sfb,
    const void* bias_bf16,
    void* d_packed,
    void* sfd,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    int epilogue,
    int enable_pdl,
    void* stream);

// Offline/init-time packer from standard row-major NVFP4 W[N, K/2] + SFB[N, K/16] (linear or 128x4)
// into nk_tile128 ([N/128][K/128][9216]), nk_tile256 ([N/256][K/128][18432]), or GLU nk_tile256
// ([N/256][K/128][18432] where N = 2*H and [W_gate; W_up]).
int laser_pack_nvfp4_nk_tile_sm120(
    const void* w_fp4,
    const void* sfb,
    int src_sf_layout,
    void* packed_out,
    int64_t N,
    int64_t K,
    int tile_cols,
    int is_glu,
    int rope_cols,
    void* stream);

// Whole-tile SM120 TMA+MMA NVFP4 GEMM on nk_tile128 or nk_tile256 packed weights (zero workspace, any K % 128 == 0).
// Supports 128-col (kPlain / kResidual + optional 3-segment alpha0/alpha1/alpha2 for QKV) and
// 256-col (kPlain, kGeluTanh [op_kind=0], kGelu [op_kind=1], kGeluTanhQuant/kGeluQuant, kQkvRope, kGluSiluQuant).
int laser_curated_tile_nvfp4_sm120(
    const void* a_fp4,
    const void* sfa_swizzled,
    const void* w_packed_nk,
    const void* bias_bf16,
    const void* residual_bf16,
    const float* rope_pairs4,
    void* out_ptr,
    void* out_scale,
    int64_t M,
    int64_t N,
    int64_t K,
    int tile_cols,
    int rope_cols,
    int gelu_erf,
    float alpha0,
    float alpha1,
    float alpha2,
    int n0,
    int n1,
    int epilogue,
    int quantize_out,
    int sf_layout,
    int enable_pdl,
    void* stream);

// Offline/init-time or runtime 1x32 block-scaled INT8 weight quantizer:
// W_bf16[N, K] -> out_int8[N, K] (int8) + out_sf[N, K/32] (bf16 if sf_is_e8m0==0, else uint8 E8M0).
int laser_quantize_int8_b32_sm120(
    const void* w_bf16,
    void* out_int8,
    void* out_sf,
    int64_t N,
    int64_t K,
    int sf_is_e8m0,
    int sf_layout,
    int enable_pdl,
    void* stream);

// Large-M GEMM (M > 256, or general M >= 1) across NVFP4 (W4A4/W4A16/warpsplit),
// MXFP8, FP8, and Stream-K BF16.
int laser_curated_largem_gemm_sm120(
    const void* a_ptr,
    const void* b_ptr,
    const void* sfa_ptr,
    const void* sfb_ptr,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int64_t M,
    int64_t N,
    int64_t K,
    int precision_mode,
    int sf_layout,
    float alpha,
    int enable_pdl,
    void* stream);

// Persistent TMA Stream-K / Tile GateUp+GLU BF16 GEMM (raw [2N, K] = [W_gate; W_up]).
// Supports epilogue=LASER_EPILOGUE_SWIGLU (5) or LASER_EPILOGUE_GEGLU (6) + optional bias[2N].
int laser_curated_tma_streamk_glu_bf16_sm120(
    const void* a_bf16,
    const void* w_2n_k_bf16,
    const void* bias_2n_bf16,
    void* out_bf16,
    int64_t M,
    int64_t H_out,
    int64_t K,
    int epilogue,
    int enable_pdl,
    void* stream);

// Offline/init-time packer from standard row-major MXFP8 W[N, K] + SFB[N, K/32] (linear or 128x4)
// into nk_tile256 layout ([N/256][K/64][256*64 data + 1024B E8M0 scales]).
// epilogue_hint: LASER_EPILOGUE_NONE/RESIDUAL_ADD/GELU (plain row order), or -1 for RoPE pair order.
int laser_pack_mxfp8_nk_tile256_sm120(
    const void* w_fp8,
    const void* sfb,
    int src_sf_layout,
    void* packed_out,
    int64_t N,
    int64_t K,
    int rope_cols,
    void* stream);

// Whole-tile SM120 TMA+MMA MXFP8 GEMM on nk_tile256 packed weights (zero cross-CTA sync).
// Supports:
//   - epilogue = LASER_EPILOGUE_GELU + quantize_out = LASER_PRECISION_MXFP8 (gelu_quant128)
//   - epilogue = LASER_EPILOGUE_NONE with rope_ptr != nullptr && rope_cols > 0 (qkv_rope -> BF16)
//   - epilogue = LASER_EPILOGUE_RESIDUAL_ADD / NONE (residual_kernel -> BF16)
int laser_curated_tile_mxfp8_sm120(
    const void* a_fp8,
    const void* sfa_swizzled,
    const void* w_packed_nk256,
    const void* bias_bf16,
    const void* residual_bf16,
    const float* rope_pairs4,
    void* out_ptr,
    void* out_scale,
    int64_t M,
    int64_t N,
    int64_t K,
    int rope_cols,
    int epilogue,
    int quantize_out,
    int sf_layout,
    int enable_pdl,
    void* stream);

// CUTLASS SM120a 128x128x256 NVFP4 W4A4 GEMM with fused per-col bias + GELU + packed NVFP4
// + UE4M3 swizzled SF output (for M > 64).
int laser_cutlass_nvfp4_gelu_fp4out_sm120(
    const void* a_packed,
    const void* b_packed,
    const void* sfa,
    const void* sfb,
    const void* bias_bf16,
    void* d_packed,
    void* sfd,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    int epilogue,
    int enable_pdl,
    void* stream);

// Offline/init-time packer from standard row-major NVFP4 W[N, K/2] + SFB[N, K/16] (linear or 128x4)
// into nk_tile128 ([N/128][K/128][9216]), nk_tile256 ([N/256][K/128][18432]), or GLU nk_tile256
// ([N/256][K/128][18432] where N = 2*H and [W_gate; W_up]).
int laser_pack_nvfp4_nk_tile_sm120(
    const void* w_fp4,
    const void* sfb,
    int src_sf_layout,
    void* packed_out,
    int64_t N,
    int64_t K,
    int tile_cols,
    int is_glu,
    int rope_cols,
    void* stream);

// Whole-tile SM120 TMA+MMA NVFP4 GEMM on nk_tile128 or nk_tile256 packed weights (zero workspace, any K % 128 == 0).
// Supports 128-col (kPlain / kResidual + optional 3-segment alpha0/alpha1/alpha2 for QKV) and
// 256-col (kPlain, kGeluTanh [op_kind=0], kGelu [op_kind=1], kGeluTanhQuant/kGeluQuant, kQkvRope, kGluSiluQuant).
int laser_curated_tile_nvfp4_sm120(
    const void* a_fp4,
    const void* sfa_swizzled,
    const void* w_packed_nk,
    const void* bias_bf16,
    const void* residual_bf16,
    const float* rope_pairs4,
    void* out_ptr,
    void* out_scale,
    int64_t M,
    int64_t N,
    int64_t K,
    int tile_cols,
    int rope_cols,
    int gelu_erf,
    float alpha0,
    float alpha1,
    float alpha2,
    int n0,
    int n1,
    int epilogue,
    int quantize_out,
    int sf_layout,
    int enable_pdl,
    void* stream);

// Offline/init-time or runtime 1x32 block-scaled INT8 weight quantizer:
// W_bf16[N, K] -> out_int8[N, K] (int8) + out_sf[N, K/32] (bf16 if sf_is_e8m0==0, else uint8 E8M0).
int laser_quantize_int8_b32_sm120(
    const void* w_bf16,
    void* out_int8,
    void* out_sf,
    int64_t N,
    int64_t K,
    int sf_is_e8m0,
    int sf_layout,
    int enable_pdl,
    void* stream);

// ============================================================================
// 2. Attention + Dual-Mode GDN + Causal Conv1d (curated_attn_gdn_sm120.cu)
// ============================================================================

// 82-SM Split-KV small-M Attention (1 <= q_len <= 64) with PDL-chained finalize.
// Supports GQA, causal masking, sliding window, BHSD/BSHD layouts, optional k_new/v_new append,
// and optional MXFP8 direct output quantization.
int laser_curated_splitkv_attn_sm120(
    const void* q_bf16,
    void* k_cache_bf16,
    void* v_cache_bf16,
    const void* k_new_bf16,
    const void* v_new_bf16,
    const int32_t* prefix_len_dev,
    void* out_ptr,
    void* out_scale,
    int batch,
    int q_len,
    int kv_len,
    int q_heads,
    int kv_heads,
    int head_dim,
    int causal,
    int window_size,
    float softmax_scale,
    int layout_bhsd,
    int out_quant_mode,
    int enable_pdl,
    void* stream);

// Extended Split-KV entrypoint supporting arbitrary kv_stride and 2-segment ring KV
// (seg0 in k_cache_bf16/v_cache_bf16 of length kv_seg0_len with stride kv_stride;
//  seg1 in k_cache2_bf16/v_cache2_bf16 of length kv_len - kv_seg0_len with stride kv2_stride).
int laser_curated_splitkv_attn_ring_sm120(
    const void* q_bf16,
    void* k_cache_bf16,
    void* v_cache_bf16,
    const void* k_new_bf16,
    const void* v_new_bf16,
    const int32_t* prefix_len_dev,
    void* out_ptr,
    void* out_scale,
    int batch,
    int q_len,
    int kv_len,
    int q_heads,
    int kv_heads,
    int head_dim,
    int kv_stride,
    const void* k_cache2_bf16,
    const void* v_cache2_bf16,
    int kv_seg0_len,
    int kv2_stride,
    int causal,
    int window_size,
    float softmax_scale,
    int layout_bhsd,
    int out_quant_mode,
    int enable_pdl,
    void* stream);

// Extended Split-KV entrypoint supporting FROM_QKV mode (inline interleaved or rotate-half RoPE on Q
// and local K from packed QKV[M, (Hq+2*Hkv)*D], optionally writing new K/V into the tail after prefix).
int laser_curated_splitkv_attn_qkv_ex2_sm120(
    const void* qkv_bf16,
    const void* rope_cos_or_packed_bf16,
    const void* rope_sin_bf16,
    void* k_cache_bf16,
    void* v_cache_bf16,
    const int32_t* prefix_len_dev,
    void* out_ptr,
    void* out_scale,
    int batch,
    int q_len,
    int kv_len,
    int prefix_len,
    int q_heads,
    int kv_heads,
    int head_dim,
    int kv_stride,
    int causal,
    int window_size,
    float softmax_scale,
    int layout_bhsd,
    int out_quant_mode,
    int rotate_half,
    int cos_sin_full_dim,
    int cos_sin_is_batched,
    int write_kv_cache,
    int enable_pdl,
    void* stream);

int laser_curated_splitkv_attn_qkv_ex_sm120(
    const void* qkv_bf16,
    const void* rope_cos_or_packed_bf16,
    const void* rope_sin_bf16,
    void* k_cache_bf16,
    void* v_cache_bf16,
    const int32_t* prefix_len_dev,
    void* out_ptr,
    void* out_scale,
    int batch,
    int q_len,
    int kv_len,
    int prefix_len,
    int q_heads,
    int kv_heads,
    int head_dim,
    int kv_stride,
    int causal,
    int window_size,
    float softmax_scale,
    int layout_bhsd,
    int out_quant_mode,
    int rotate_half,
    int cos_sin_full_dim,
    int cos_sin_is_batched,
    int enable_pdl,
    void* stream);

int laser_curated_splitkv_attn_qkv_sm120(
    const void* qkv_bf16,
    const void* rope_cos_sin_bf16,
    void* k_cache_bf16,
    void* v_cache_bf16,
    const int32_t* prefix_len_dev,
    void* out_ptr,
    void* out_scale,
    int batch,
    int q_len,
    int kv_len,
    int prefix_len,
    int q_heads,
    int kv_heads,
    int head_dim,
    int kv_stride,
    int causal,
    int window_size,
    float softmax_scale,
    int layout_bhsd,
    int out_quant_mode,
    int enable_pdl,
    void* stream);

// Prefill / ViT / Causal GQA / Cross-Attention on SM120.
// attn_mode: 0=NONCAUSAL_VIT (BF16 including head_dim=72,64,128,256),
//            1=CAUSAL_GQA (FP8 E4M3 or BF16 with LPT heavy-first CTA schedule),
//            2=CROSS (split-KV cross-attention over long static KV).
// precision_mode: LASER_PRECISION_BF16 (0) or LASER_PRECISION_FP8 (4).
int laser_curated_prefill_attn_sm120(
    const void* q_ptr,
    const void* k_ptr,
    const void* v_ptr,
    void* out_ptr,
    void* out_sf,
    int batch,
    int q_len,
    int kv_len,
    int q_heads,
    int kv_heads,
    int head_dim,
    int attn_mode,
    int precision_mode,
    float softmax_scale,
    int layout_bhsd,
    int enable_pdl,
    void* stream);

// Extended prefill attention entrypoint supporting quantized output (out_quant_mode:
// BF16, FP8 static scale via out_sf as float*, or NVFP4 packed out_ptr + swizzled UE4M3 out_sf).
int laser_curated_prefill_attn_ex_sm120(
    const void* q_ptr,
    const void* k_ptr,
    const void* v_ptr,
    void* out_ptr,
    void* out_sf,
    int batch,
    int q_len,
    int kv_len,
    int q_heads,
    int kv_heads,
    int head_dim,
    int attn_mode,
    int precision_mode,
    int out_quant_mode,
    float softmax_scale,
    int layout_bhsd,
    int enable_pdl,
    void* stream);

// Chunk-32 WY Tensor-Core Gated DeltaNet prefill/update (3-stage PDL chain).
// q,k: [B, S, Hk, Dk] BF16; v: [B, S, Hv, Dv] BF16; g,beta: [B, S, Hv] FP32 (or BF16 if g_is_bf16).
// h0,ht: [B, Hv, Dk, Dv] FP32 (nullable); o: [B, S, Hv, Dv] BF16.
int laser_curated_gdn_chunk32_sm120(
    const void* q_bf16,
    const void* k_bf16,
    const void* v_bf16,
    const void* g_ptr,
    const void* beta_ptr,
    const void* h0_fp32,
    void* o_bf16,
    void* ht_fp32,
    int batch,
    int seq_len,
    int h_k,
    int h_v,
    int d_k,
    int d_v,
    float scale,
    int use_qk_l2norm,
    int use_g,
    int use_beta_sigmoid,
    int store_final_state,
    int g_is_bf16,
    int enable_pdl,
    void* stream);

// Dual-mode 1D Causal Depthwise Conv1d + optional bias + optional SiLU.
// Prefill mode (seq_len > 1 and state_bf16 == nullptr): coalesced channel-major fwd.
// State-update mode (state_bf16 != nullptr): single-token (seq_len == 1) or chunked (seq_len > 1)
// in-place rolling state [B, C, kernel_size - 1] update.
int laser_curated_causal_conv1d_sm120(
    const void* x_bf16,
    const void* weight_bf16,
    const void* bias_bf16,
    void* out_bf16,
    void* state_bf16,
    int batch,
    int seq_len,
    int channels,
    int kernel_size,
    int apply_silu,
    int enable_pdl,
    void* stream);

// ============================================================================
// 3. Fused Epilogues & Integrators (curated_epilogue_sm120.cu)
// ============================================================================

// Fused tanh-GELU / GeGLU + optional clip + direct BF16 / MXFP8 / NVFP4 quantize.
// up_bf16 == nullptr && is_geglu == 0: unary GELU on [M, N].
// up_bf16 == nullptr && is_geglu != 0: packed GeGLU on [M, 2*N] ([gate | up]).
// up_bf16 != nullptr: split GeGLU on gate[M, N], up[M, N].
int laser_curated_geglu_quant_sm120(
    const void* gate_or_packed_bf16,
    const void* up_bf16,
    const float* clip_cap,
    void* out_ptr,
    void* out_scale_ptr,
    int64_t M,
    int64_t N,
    int is_geglu,
    int quant_mode,
    int sf_layout,
    float global_scale,
    int enable_pdl,
    void* stream);

// Fused SiLU(gate)*up + direct BF16 / MXFP8 / NVFP4 quantize (plus even-col FP4 compaction).
// compact_only != 0: compacts duplicated even-col NVFP4 [M, N] -> [M, N/2] via uint4->uint2 gather.
int laser_curated_swiglu_quant_sm120(
    const void* gate_or_packed,
    const void* up_bf16,
    void* out_ptr,
    void* out_scale_ptr,
    int64_t M,
    int64_t N,
    int compact_only,
    int quant_mode,
    int sf_layout,
    float global_scale,
    int enable_pdl,
    void* stream);

// Unified Fused Residual + Norm + Modulation + Direct Quantize (BF16 / MXFP8 / NVFP4 / FP8).
// norm_mode: 0=RMSNorm, 1=(1+w) RMSNorm, 2=LayerNorm, 3=AdaNorm (RMS or LN + scale/shift),
//            4=Double AdaRMSNorm (two-step residual/branch state transition for D=1024).
int laser_curated_res_norm_quant_sm120(
    void* x_or_res_bf16,
    const void* addend_or_branch_bf16,
    const void* res_gate_bf16,
    const void* gamma_bf16,
    const void* beta_bf16,
    const void* ada_scale,
    const void* ada_shift,
    void* residual_out_bf16,
    void* y_out,
    void* scale_out,
    int64_t M,
    int64_t K,
    int norm_mode,
    float eps,
    int ada_add_one,
    int ada_broadcast,
    int64_t seq_len,
    int mod_is_fp32,
    int quant_mode,
    int sf_layout,
    float global_scale,
    int enable_pdl,
    void* stream);

// Fused Denoising Output Euler Step: optional prenorm (0=None, 1=RMSNorm, 2=AdaRMS) +
// output linear head W[A, K] (+ bias) + optional row_mask/dof blend + x_next = x + dt * v.
int laser_curated_euler_step_sm120(
    const void* h_ptr,
    const void* w_ptr,
    const void* bias_ptr,
    const void* norm_w_ptr,
    const void* shift_ptr,
    const float* x_fp32,
    float* out_fp32,
    const uint8_t* row_mask,
    const void* dof_mask,
    const float* vpad_fp32,
    const int32_t* pinned_rows,
    const float* pinned_values,
    int batch,
    int seq_len,
    int out_dim,
    int hidden_dim,
    int prenorm_mode,
    float eps,
    float dt,
    const float* dt_per_batch,
    int h_is_bf16,
    int w_is_bf16,
    int mod_is_bf16,
    int dof_is_fp32,
    int enable_pdl,
    void* stream);

// Generalized Cooperative Multi-Step Persistent Action Decoder (SM120a, M_act <= 16).
// Parameterized strictly by architectural dimensions & precision (zero model specialization).
typedef struct LaserCoopActionLayerC {
  uint64_t w_qkv, sf_qkv, w_o, sf_o, w_gu, sf_gu, w_down, sf_down;
  uint64_t norm1_w, norm2_w, b_qkv, b_o, b_gu, b_down;
  uint64_t k_write, v_write, k_base, v_base;
  float alpha_qkv, alpha_o, alpha_gu, alpha_down;
  float inv_gs_qkv, inv_gs_o, inv_gs_gu, inv_gs_down;
} LaserCoopActionLayerC;

typedef struct LaserCoopActionConfigC {
  int32_t M;
  int32_t steps;
  int32_t layers;
  int32_t hidden_dim;
  int32_t ffn_dim;
  int32_t q_heads;
  int32_t kv_heads;
  int32_t head_dim;
  int32_t in_dim;
  int32_t out_dim;
  int32_t kv_len;
  int32_t prefix_len;
  int32_t act_kind;        // 0=GEGLU, 1=SWIGLU
  int32_t precision_mode;  // LASER_PRECISION_NVFP4 / MXFP8 / BF16
  int32_t act_is_bf16;     // 0=quantized activations (W8A8/W4A4/BF16), 1=BF16 activations (W8A16/W4A16)
  int32_t sf_layout;
  int32_t ada_add_one;
  int32_t ada_broadcast;    // 0=[steps*layers,M,3*D], 1=[steps*layers,3*D], 2=[steps,3*D]
  int32_t rope_interleaved; // 0=rotate-half (k, k+Dh/2), 1=interleaved (2k, 2k+1)
  int32_t is_euler;
  float dt;
  float attn_scale;
  float eps;
  uint64_t noise_or_x;     // [M, in_dim] BF16
  uint64_t action_out;     // [M, out_dim] BF16 (or in-out x for Euler)
  uint64_t w_in, b_in, w_out, b_out, final_norm_w;
  uint64_t rope;           // [M, head_dim] BF16 (cos, sin) interleaved or null
  uint64_t style_attn;     // [steps*layers*M*3*D] or [M*3*D] BF16 (nullable)
  uint64_t style_ffn;      // [steps*layers*M*3*D] or [M*3*D] BF16 (nullable)
  uint64_t style_final;    // [M*2*D] BF16 (nullable)
  uint64_t seqused;        // optional device int32 prefix_len
  uint64_t dev_layers;     // optional device pointer to LaserCoopActionLayerC[layers] (graph-capture safe)
  const LaserCoopActionLayerC* host_layers;  // host array of `layers` descriptors (used when dev_layers == 0)
} LaserCoopActionConfigC;

int laser_coop_action_decoder_sm120(
    const LaserCoopActionConfigC* cfg,
    int enable_pdl,
    void* stream);

#ifdef __cplusplus
}  // extern "C"

namespace laser_hal {

inline void init_curated_sm120_workspaces(int device_id = 0) {
  laser_curated_init_workspaces(device_id);
}

inline cudaError_t launch_curated_w4a16_skinny_sm120(
    const void* a_bf16,
    const void* w_fp4,
    const void* sfb,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha = 1.0f,
    int sf_layout = LASER_SF_LINEAR,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr) {
  return static_cast<cudaError_t>(laser_curated_w4a16_skinny_sm120(
      a_bf16, w_fp4, sfb, bias_bf16, residual_bf16, out_bf16,
      M, N, K, alpha, sf_layout, enable_pdl, static_cast<void*>(stream)));
}

inline cudaError_t launch_curated_w4a16_skinny_epi_sm120(
    const void* a_bf16,
    const void* w_fp4,
    const void* sfb,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha = 1.0f,
    int sf_layout = LASER_SF_LINEAR,
    int epilogue = LASER_EPILOGUE_NONE,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr) {
  return static_cast<cudaError_t>(laser_curated_w4a16_skinny_epi_sm120(
      a_bf16, w_fp4, sfb, bias_bf16, residual_bf16, out_bf16,
      M, N, K, alpha, sf_layout, epilogue, enable_pdl, static_cast<void*>(stream)));
}

inline cudaError_t launch_curated_w8a16_skinny_sm120(
    const void* a_bf16,
    const void* w_q8,
    const void* scale_or_sfb,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int64_t M,
    int64_t N,
    int64_t K,
    int w_fmt = LASER_W8_FMT_INT8,
    float alpha = 1.0f,
    int sf_layout = LASER_SF_LINEAR,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr) {
  return static_cast<cudaError_t>(laser_curated_w8a16_skinny_sm120(
      a_bf16, w_q8, scale_or_sfb, bias_bf16, residual_bf16, out_bf16,
      M, N, K, w_fmt, alpha, sf_layout, enable_pdl, static_cast<void*>(stream)));
}

inline cudaError_t launch_curated_w8a16_skinny_epi_sm120(
    const void* a_bf16,
    const void* w_q8,
    const void* scale_or_sfb,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int64_t M,
    int64_t N,
    int64_t K,
    int w_fmt = LASER_W8_FMT_INT8,
    float alpha = 1.0f,
    int sf_layout = LASER_SF_LINEAR,
    int epilogue = LASER_EPILOGUE_NONE,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr) {
  return static_cast<cudaError_t>(laser_curated_w8a16_skinny_epi_sm120(
      a_bf16, w_q8, scale_or_sfb, bias_bf16, residual_bf16, out_bf16,
      M, N, K, w_fmt, alpha, sf_layout, epilogue, enable_pdl, static_cast<void*>(stream)));
}

inline cudaError_t launch_curated_bf16_skinny_sm120(
    const void* a_bf16,
    const void* w_bf16,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha = 1.0f,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr) {
  return static_cast<cudaError_t>(laser_curated_bf16_skinny_sm120(
      a_bf16, w_bf16, bias_bf16, residual_bf16, out_bf16,
      M, N, K, alpha, enable_pdl, static_cast<void*>(stream)));
}

inline cudaError_t launch_curated_skinny_fused_sm120(
    const void* a_ptr,
    const void* b_ptr,
    const void* sfa_ptr,
    const void* sfb_ptr,
    int64_t M,
    int64_t N,
    int64_t K,
    const LaserSkinnyFusedEpilogueC& epi_desc,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr) {
  return static_cast<cudaError_t>(laser_curated_skinny_fused_sm120(
      a_ptr, b_ptr, sfa_ptr, sfb_ptr, M, N, K, &epi_desc,
      enable_pdl, static_cast<void*>(stream)));
}

inline cudaError_t launch_curated_midm_gemm_sm120(
    const void* a_ptr,
    const void* b_ptr,
    const void* sfa_ptr,
    const void* sfb_ptr,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int64_t M,
    int64_t N,
    int64_t K,
    int precision_mode = LASER_PRECISION_BF16,
    int sf_layout = LASER_SF_LINEAR,
    float alpha = 1.0f,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr) {
  return static_cast<cudaError_t>(laser_curated_midm_gemm_sm120(
      a_ptr, b_ptr, sfa_ptr, sfb_ptr, bias_bf16, residual_bf16, out_bf16,
      M, N, K, precision_mode, sf_layout, alpha, enable_pdl, static_cast<void*>(stream)));
}

inline cudaError_t launch_curated_largem_gemm_sm120(
    const void* a_ptr,
    const void* b_ptr,
    const void* sfa_ptr,
    const void* sfb_ptr,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int64_t M,
    int64_t N,
    int64_t K,
    int precision_mode = LASER_PRECISION_NVFP4,
    int sf_layout = LASER_SF_SWIZZLED_128X4,
    float alpha = 1.0f,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr) {
  return static_cast<cudaError_t>(laser_curated_largem_gemm_sm120(
      a_ptr, b_ptr, sfa_ptr, sfb_ptr, bias_bf16, residual_bf16, out_bf16,
      M, N, K, precision_mode, sf_layout, alpha, enable_pdl, static_cast<void*>(stream)));
}

inline cudaError_t launch_curated_splitkv_attn_sm120(
    const void* q_bf16,
    void* k_cache_bf16,
    void* v_cache_bf16,
    const void* k_new_bf16,
    const void* v_new_bf16,
    const int32_t* prefix_len_dev,
    void* out_ptr,
    void* out_scale,
    int batch,
    int q_len,
    int kv_len,
    int q_heads,
    int kv_heads,
    int head_dim,
    int causal = 1,
    int window_size = 0,
    float softmax_scale = 0.0f,
    int layout_bhsd = 0,
    int out_quant_mode = LASER_PRECISION_BF16,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr) {
  return static_cast<cudaError_t>(laser_curated_splitkv_attn_sm120(
      q_bf16, k_cache_bf16, v_cache_bf16, k_new_bf16, v_new_bf16, prefix_len_dev,
      out_ptr, out_scale, batch, q_len, kv_len, q_heads, kv_heads, head_dim,
      causal, window_size, softmax_scale, layout_bhsd, out_quant_mode,
      enable_pdl, static_cast<void*>(stream)));
}

inline cudaError_t launch_curated_splitkv_attn_ring_sm120(
    const void* q_bf16,
    void* k_cache_bf16,
    void* v_cache_bf16,
    const void* k_new_bf16,
    const void* v_new_bf16,
    const int32_t* prefix_len_dev,
    void* out_ptr,
    void* out_scale,
    int batch,
    int q_len,
    int kv_len,
    int q_heads,
    int kv_heads,
    int head_dim,
    int kv_stride,
    const void* k_cache2_bf16,
    const void* v_cache2_bf16,
    int kv_seg0_len,
    int kv2_stride,
    int causal = 1,
    int window_size = 0,
    float softmax_scale = 0.0f,
    int layout_bhsd = 0,
    int out_quant_mode = LASER_PRECISION_BF16,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr) {
  return static_cast<cudaError_t>(laser_curated_splitkv_attn_ring_sm120(
      q_bf16, k_cache_bf16, v_cache_bf16, k_new_bf16, v_new_bf16, prefix_len_dev,
      out_ptr, out_scale, batch, q_len, kv_len, q_heads, kv_heads, head_dim,
      kv_stride, k_cache2_bf16, v_cache2_bf16, kv_seg0_len, kv2_stride,
      causal, window_size, softmax_scale, layout_bhsd, out_quant_mode,
      enable_pdl, static_cast<void*>(stream)));
}

inline cudaError_t launch_curated_prefill_attn_sm120(
    const void* q_ptr,
    const void* k_ptr,
    const void* v_ptr,
    void* out_ptr,
    void* out_sf,
    int batch,
    int q_len,
    int kv_len,
    int q_heads,
    int kv_heads,
    int head_dim,
    int attn_mode = LASER_ATTN_NONCAUSAL_VIT,
    int precision_mode = LASER_PRECISION_BF16,
    float softmax_scale = 0.0f,
    int layout_bhsd = 0,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr) {
  return static_cast<cudaError_t>(laser_curated_prefill_attn_sm120(
      q_ptr, k_ptr, v_ptr, out_ptr, out_sf, batch, q_len, kv_len,
      q_heads, kv_heads, head_dim, attn_mode, precision_mode,
      softmax_scale, layout_bhsd, enable_pdl, static_cast<void*>(stream)));
}

inline cudaError_t launch_curated_gdn_chunk32_sm120(
    const void* q_bf16,
    const void* k_bf16,
    const void* v_bf16,
    const void* g_ptr,
    const void* beta_ptr,
    const void* h0_fp32,
    void* o_bf16,
    void* ht_fp32,
    int batch,
    int seq_len,
    int h_k,
    int h_v,
    int d_k,
    int d_v,
    float scale = 0.0f,
    int use_qk_l2norm = 1,
    int use_g = 1,
    int use_beta_sigmoid = 0,
    int store_final_state = 1,
    int g_is_bf16 = 0,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr) {
  return static_cast<cudaError_t>(laser_curated_gdn_chunk32_sm120(
      q_bf16, k_bf16, v_bf16, g_ptr, beta_ptr, h0_fp32, o_bf16, ht_fp32,
      batch, seq_len, h_k, h_v, d_k, d_v, scale, use_qk_l2norm, use_g,
      use_beta_sigmoid, store_final_state, g_is_bf16, enable_pdl,
      static_cast<void*>(stream)));
}

inline cudaError_t launch_curated_causal_conv1d_sm120(
    const void* x_bf16,
    const void* weight_bf16,
    const void* bias_bf16,
    void* out_bf16,
    void* state_bf16,
    int batch,
    int seq_len,
    int channels,
    int kernel_size,
    int apply_silu = 1,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr) {
  return static_cast<cudaError_t>(laser_curated_causal_conv1d_sm120(
      x_bf16, weight_bf16, bias_bf16, out_bf16, state_bf16,
      batch, seq_len, channels, kernel_size, apply_silu, enable_pdl,
      static_cast<void*>(stream)));
}

inline cudaError_t launch_curated_geglu_quant_sm120(
    const void* gate_or_packed_bf16,
    const void* up_bf16,
    const float* clip_cap,
    void* out_ptr,
    void* out_scale_ptr,
    int64_t M,
    int64_t N,
    int is_geglu = 1,
    int quant_mode = LASER_PRECISION_NVFP4,
    int sf_layout = LASER_SF_SWIZZLED_128X4,
    float global_scale = 1.0f,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr) {
  return static_cast<cudaError_t>(laser_curated_geglu_quant_sm120(
      gate_or_packed_bf16, up_bf16, clip_cap, out_ptr, out_scale_ptr,
      M, N, is_geglu, quant_mode, sf_layout, global_scale, enable_pdl,
      static_cast<void*>(stream)));
}

inline cudaError_t launch_curated_swiglu_quant_sm120(
    const void* gate_or_packed,
    const void* up_bf16,
    void* out_ptr,
    void* out_scale_ptr,
    int64_t M,
    int64_t N,
    int compact_only = 0,
    int quant_mode = LASER_PRECISION_NVFP4,
    int sf_layout = LASER_SF_SWIZZLED_128X4,
    float global_scale = 1.0f,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr) {
  return static_cast<cudaError_t>(laser_curated_swiglu_quant_sm120(
      gate_or_packed, up_bf16, out_ptr, out_scale_ptr,
      M, N, compact_only, quant_mode, sf_layout, global_scale, enable_pdl,
      static_cast<void*>(stream)));
}

inline cudaError_t launch_curated_res_norm_quant_sm120(
    void* x_or_res_bf16,
    const void* addend_or_branch_bf16,
    const void* res_gate_bf16,
    const void* gamma_bf16,
    const void* beta_bf16,
    const void* ada_scale,
    const void* ada_shift,
    void* residual_out_bf16,
    void* y_out,
    void* scale_out,
    int64_t M,
    int64_t K,
    int norm_mode = LASER_NORM_RMS,
    float eps = 1e-6f,
    int ada_add_one = 1,
    int ada_broadcast = 0,
    int64_t seq_len = 0,
    int mod_is_fp32 = 0,
    int quant_mode = LASER_PRECISION_BF16,
    int sf_layout = LASER_SF_SWIZZLED_128X4,
    float global_scale = 1.0f,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr) {
  return static_cast<cudaError_t>(laser_curated_res_norm_quant_sm120(
      x_or_res_bf16, addend_or_branch_bf16, res_gate_bf16, gamma_bf16, beta_bf16,
      ada_scale, ada_shift, residual_out_bf16, y_out, scale_out,
      M, K, norm_mode, eps, ada_add_one, ada_broadcast, seq_len, mod_is_fp32,
      quant_mode, sf_layout, global_scale, enable_pdl, static_cast<void*>(stream)));
}

inline cudaError_t launch_curated_euler_step_sm120(
    const void* h_ptr,
    const void* w_ptr,
    const void* bias_ptr,
    const void* norm_w_ptr,
    const void* shift_ptr,
    const float* x_fp32,
    float* out_fp32,
    const uint8_t* row_mask,
    const void* dof_mask,
    const float* vpad_fp32,
    const int32_t* pinned_rows,
    const float* pinned_values,
    int batch,
    int seq_len,
    int out_dim,
    int hidden_dim,
    int prenorm_mode = 0,
    float eps = 1e-6f,
    float dt = 0.1f,
    const float* dt_per_batch = nullptr,
    int h_is_bf16 = 1,
    int w_is_bf16 = 1,
    int mod_is_bf16 = 1,
    int dof_is_fp32 = 0,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr) {
  return static_cast<cudaError_t>(laser_curated_euler_step_sm120(
      h_ptr, w_ptr, bias_ptr, norm_w_ptr, shift_ptr, x_fp32, out_fp32,
      row_mask, dof_mask, vpad_fp32, pinned_rows, pinned_values,
      batch, seq_len, out_dim, hidden_dim, prenorm_mode, eps, dt, dt_per_batch,
      h_is_bf16, w_is_bf16, mod_is_bf16, dof_is_fp32, enable_pdl,
      static_cast<void*>(stream)));
}

inline cudaError_t launch_curated_tma_streamk_glu_bf16_sm120(
    const void* a_bf16,
    const void* w_2n_k_bf16,
    const void* bias_2n_bf16,
    void* out_bf16,
    int64_t M,
    int64_t H_out,
    int64_t K,
    int epilogue = LASER_EPILOGUE_SWIGLU,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr) {
  return static_cast<cudaError_t>(laser_curated_tma_streamk_glu_bf16_sm120(
      a_bf16, w_2n_k_bf16, bias_2n_bf16, out_bf16, M, H_out, K, epilogue,
      enable_pdl, static_cast<void*>(stream)));
}

inline cudaError_t launch_curated_tile_mxfp8_sm120(
    const void* a_fp8,
    const void* sfa_swizzled,
    const void* w_packed_nk256,
    const void* bias_bf16,
    const void* residual_bf16,
    const float* rope_pairs4,
    void* out_ptr,
    void* out_scale,
    int64_t M,
    int64_t N,
    int64_t K,
    int rope_cols = 0,
    int epilogue = LASER_EPILOGUE_NONE,
    int quantize_out = 0,
    int sf_layout = LASER_SF_NK_TILE256,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr) {
  return static_cast<cudaError_t>(laser_curated_tile_mxfp8_sm120(
      a_fp8, sfa_swizzled, w_packed_nk256, bias_bf16, residual_bf16, rope_pairs4,
      out_ptr, out_scale, M, N, K, rope_cols, epilogue, quantize_out, sf_layout,
      enable_pdl, static_cast<void*>(stream)));
}

}  // namespace laser_hal
#endif
