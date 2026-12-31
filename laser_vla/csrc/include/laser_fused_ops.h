// SPDX-License-Identifier: Apache-2.0
// ATTRIBUTION: source_repo=https://github.com/LiangSu8899/FlashRT.git commit=a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004 file=csrc/kernels/pdl_launch.cuh;csrc/kernels/quantize.cu;csrc/kernels/nvfp4_convert.cuh symbol=flash_rt::pdl::launch;pdl_trigger;pdl_wait;float_to_ue4m3_ceil;float2_to_fp4_e2m1x2_exact license=Apache-2.0
// ATTRIBUTION: source_repo=https://github.com/X-Square-Robot/xinfer.git commit=e516c5ea7ed9f7c2ffe284034223de67c0d307ca file=xinfer/ops/backends/cuda/src/common/cuda_pdl.cuh;xinfer/ops/backends/cuda/src/norm/rmsnorm_quant_mxfp8_vec16.cuh;xinfer/ops/backends/cuda/src/norm/layernorm_rowreg_bf16.cuh symbol=xinfer::cuda::pdl_launch;rmsnorm_quant_mxfp8_vec16_kernel;layernorm_rowreg_bf16_kernel license=Apache-2.0

#pragma once

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#include "laser_hal_abi.h"

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>

namespace laser_hal {
namespace pdl {

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

inline bool device_supports_pdl() {
  static const bool supported = []() {
    int dev = 0;
    int major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
      return false;
    }
    return major >= 9;
  }();
  return supported;
}

template <typename... KArgs, typename... Args>
inline cudaError_t launch(
    void (*kernel)(KArgs...),
    dim3 grid,
    dim3 block,
    size_t smem,
    cudaStream_t stream,
    bool enable_pdl,
    Args&&... args) {
  if (grid.x == 0 || grid.y == 0 || grid.z == 0) {
    return cudaSuccess;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;

  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  const bool use_pdl = enable_pdl && device_supports_pdl();
  cfg.attrs = use_pdl ? attr : nullptr;
  cfg.numAttrs = use_pdl ? 1u : 0u;

  return cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
}

}  // namespace pdl

// ============================================================================
// SM120 Fused Elementwise / Norm / Activation / RoPE + Direct Quantization Ops
//
// quant_mode:
//   0 (LASER_PRECISION_BF16)  : y_out is BF16 [M, K], scale_out unused (nullptr)
//   1 (LASER_PRECISION_MXFP8) : y_out is FP8 E4M3 [M, K],
//                               scale_out is UE8M0 [M, ceil(K/32)] (or 128x4 swizzled)
//   2 (LASER_PRECISION_NVFP4) : y_out is packed FP4 E2M1x2 uint8 [M, K/2],
//                               scale_out is UE4M3 [M, ceil(K/16)] (or 128x4 swizzled)
//
// sf_layout:
//   0 (LASER_SF_LINEAR)        : row-major [M, num_k_blks]
//   1 (LASER_SF_SWIZZLED_128X4): cuBLASLt / CUTLASS 128x4 block-scaled atom layout
// ============================================================================

// Fused (optional gated residual add) + RMSNorm + (optional Ada scale/shift) +
// direct BF16 / MXFP8 1x32 / NVFP4 1x16 output.
// - If residual != nullptr: h = residual + (res_gate ? x * res_gate : x).
// - If residual != nullptr && residual_out != nullptr: writes h (BF16) to residual_out
//   (residual_out may alias x or residual).
cudaError_t launch_fused_residual_rmsnorm_quant_sm120(
    const void* x,
    const void* residual,
    const void* gamma,
    void* residual_out,
    void* y_out,
    void* scale_out,
    int64_t M,
    int64_t K,
    float eps = 1e-6f,
    int quant_mode = LASER_PRECISION_BF16,
    int sf_layout = LASER_SF_LINEAR,
    float global_scale = 1.0f,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr,
    const void* res_gate = nullptr,
    const void* ada_scale = nullptr,
    const void* ada_shift = nullptr,
    int ada_add_one = 1,
    int ada_broadcast = 0,
    int64_t seq_len = 0,
    int res_is_f32 = 0,
    int x_is_f32 = 0,
    int64_t ada_stride = 0);

// Fused (optional gated residual add) + LayerNorm (mean/var + optional gamma/beta) +
// (optional Ada scale/shift) + direct BF16 / MXFP8 1x32 / NVFP4 1x16 output.
cudaError_t launch_fused_layernorm_quant_sm120(
    const void* x,
    const void* residual,
    const void* gamma,
    const void* beta,
    void* residual_out,
    void* y_out,
    void* scale_out,
    int64_t M,
    int64_t K,
    float eps = 1e-6f,
    int quant_mode = LASER_PRECISION_BF16,
    int sf_layout = LASER_SF_LINEAR,
    float global_scale = 1.0f,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr,
    const void* res_gate = nullptr,
    const void* ada_scale = nullptr,
    const void* ada_shift = nullptr,
    int ada_add_one = 1,
    int ada_broadcast = 0,
    int64_t seq_len = 0,
    int res_is_f32 = 0,
    int x_is_f32 = 0,
    int64_t ada_stride = 0);

// Unified dispatcher for RMSNorm (is_layernorm=0) or LayerNorm (is_layernorm=1) +
// optional gated residual + optional Ada scale/shift + direct quantize.
cudaError_t launch_fused_norm_ada_quant_sm120(
    const void* x,
    const void* residual,
    const void* res_gate,
    const void* gamma,
    const void* beta,
    const void* ada_scale,
    const void* ada_shift,
    void* residual_out,
    void* y_out,
    void* scale_out,
    int64_t M,
    int64_t K,
    float eps = 1e-6f,
    int is_layernorm = 0,
    int ada_add_one = 1,
    int ada_broadcast = 0,
    int64_t seq_len = 0,
    int quant_mode = LASER_PRECISION_BF16,
    int sf_layout = LASER_SF_LINEAR,
    float global_scale = 1.0f,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr,
    int res_is_f32 = 0,
    int x_is_f32 = 0,
    int64_t ada_stride = 0);

// Fused SiLU(gate) * up + direct BF16 / MXFP8 1x32 / NVFP4 1x16 output.
// Supports both:
//   - split mode: up != nullptr, gate_or_packed is [M, N], up is [M, N]
//   - packed mode: up == nullptr, gate_or_packed is [M, 2*N] with [gate | up] per row
cudaError_t launch_fused_silu_mul_quant_sm120(
    const void* gate_or_packed,
    const void* up,
    void* y_out,
    void* scale_out,
    int64_t M,
    int64_t N,
    int quant_mode = LASER_PRECISION_BF16,
    int sf_layout = LASER_SF_LINEAR,
    float global_scale = 1.0f,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr);

// Fused tanh-approx GELU(x) / GeGLU + direct BF16 / MXFP8 1x32 / NVFP4 1x16 output.
// Supports:
//   - unary GELU: up == nullptr && is_geglu == 0 (input is [M, N])
//   - split GeGLU: up != nullptr (gate is [M, N], up is [M, N])
//   - packed GeGLU: up == nullptr && is_geglu != 0 (packed [M, 2*N] with [gate | up] per row)
cudaError_t launch_fused_gelu_quant_sm120(
    const void* x_or_packed,
    const void* up,
    void* y_out,
    void* scale_out,
    int64_t M,
    int64_t N,
    int is_geglu = 0,
    int quant_mode = LASER_PRECISION_BF16,
    int sf_layout = LASER_SF_LINEAR,
    float global_scale = 1.0f,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr);

// Fused QKV split + optional qkv_bias + optional per-head Q/K RMSNorm +
// partial/full rotate-half RoPE -> BHSD (layout_bhsd=1) or BSHD (layout_bhsd=0) layout,
// with optional kv_seq_offset / kv_seq_stride for direct KV ring write.
cudaError_t launch_fused_qkv_rope_split_sm120(
    const void* qkv,
    const void* cos_table,
    const void* sin_table,
    const void* q_norm_w,
    const void* k_norm_w,
    void* q_out,
    void* k_out,
    void* v_out,
    int64_t B,
    int64_t S,
    int64_t Hq,
    int64_t Hkv,
    int64_t D,
    int cos_sin_is_batched = 0,
    int cos_sin_full_dim = 0,
    float eps = 1e-6f,
    int enable_pdl = 1,
    cudaStream_t stream = nullptr,
    int64_t d_rot = 0,
    const void* qkv_bias = nullptr,
    int layout_bhsd = 1,
    int64_t kv_seq_offset = 0,
    int64_t kv_seq_stride = 0);

}  // namespace laser_hal
#endif  // __cplusplus

#ifdef __cplusplus
extern "C" {
#endif

int laser_fused_residual_rmsnorm_quant_sm120(
    const void* x,
    const void* residual,
    const void* gamma,
    void* residual_out,
    void* y_out,
    void* scale_out,
    int64_t M,
    int64_t K,
    float eps,
    int quant_mode,
    int sf_layout,
    float global_scale,
    int enable_pdl,
    void* stream);

int laser_fused_layernorm_quant_sm120(
    const void* x,
    const void* residual,
    const void* gamma,
    const void* beta,
    void* residual_out,
    void* y_out,
    void* scale_out,
    int64_t M,
    int64_t K,
    float eps,
    int quant_mode,
    int sf_layout,
    float global_scale,
    int enable_pdl,
    void* stream);

int laser_fused_silu_mul_quant_sm120(
    const void* gate_or_packed,
    const void* up,
    void* y_out,
    void* scale_out,
    int64_t M,
    int64_t N,
    int quant_mode,
    int sf_layout,
    float global_scale,
    int enable_pdl,
    void* stream);

int laser_fused_gelu_quant_sm120(
    const void* x_or_packed,
    const void* up,
    void* y_out,
    void* scale_out,
    int64_t M,
    int64_t N,
    int is_geglu,
    int quant_mode,
    int sf_layout,
    float global_scale,
    int enable_pdl,
    void* stream);

int laser_fused_qkv_rope_split_sm120(
    const void* qkv,
    const void* cos_table,
    const void* sin_table,
    const void* q_norm_w,
    const void* k_norm_w,
    void* q_out,
    void* k_out,
    void* v_out,
    int64_t B,
    int64_t S,
    int64_t Hq,
    int64_t Hkv,
    int64_t D,
    int cos_sin_is_batched,
    int cos_sin_full_dim,
    float eps,
    int enable_pdl,
    void* stream);

#ifdef __cplusplus
}
#endif
