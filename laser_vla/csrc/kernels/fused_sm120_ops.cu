// SPDX-License-Identifier: Apache-2.0
// ATTRIBUTION: source_repo=https://github.com/LiangSu8899/FlashRT.git commit=a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004 file=csrc/kernels/pdl_launch.cuh;csrc/kernels/quantize.cu;csrc/kernels/nvfp4_convert.cuh;csrc/kernels/qk_norm_rope_rotate_half_bf16.cu symbol=flash_rt::pdl::launch;rms_norm_to_nvfp4_swizzled_bf16_v3_rows_kernel;float_to_ue4m3_ceil;float2_to_fp4_e2m1x2_exact;qk_norm_rope_rotate_half_bf16_kernel license=Apache-2.0
// ATTRIBUTION: source_repo=https://github.com/X-Square-Robot/xinfer.git commit=e516c5ea7ed9f7c2ffe284034223de67c0d307ca file=xinfer/ops/backends/cuda/src/norm/rmsnorm_quant_mxfp8_vec16.cuh;xinfer/ops/backends/cuda/src/norm/layernorm_rowreg_bf16.cuh;xinfer/ops/backends/cuda/src/norm/bf16_vector.cuh;xinfer/ops/backends/cuda/src/quant/mxfp8_format_core.cuh symbol=rmsnorm_quant_mxfp8_vec16_kernel;layernorm_rowreg_bf16_kernel;unpack_bf16x8;pack_bf16x2;scale_offset license=Apache-2.0
// ATTRIBUTION: source_repo=https://github.com/infinigence/ApxInf.git commit=b6f0d9036d7383aa87540570a4cd50ca27c15d4d file=crates/apxinf-cuda-new/native/kernels/custom/gemm.cuh symbol=sf_swizzled_128x4_idx;encode_e8m0_ceil;decode_e8m0 license=Apache-2.0

#include "laser_fused_ops.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace laser_hal {
namespace {

// ============================================================================
// Device Numeric, Vector, Scale-Layout, and Quantization Helpers
// ============================================================================

__host__ inline bool host_is_aligned_16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__host__ inline bool host_is_aligned_4(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u;
}

__device__ __forceinline__ void unpack_bf16x8(const uint4& packed, float* out) {
  const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[2 * i] = __uint_as_float(words[i] << 16);
    out[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
  }
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  const __nv_bfloat162 pair = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&pair);
}

__device__ __forceinline__ uint4 pack_bf16x8(const float* vals) {
  uint4 out;
  out.x = pack_bf16x2(vals[0], vals[1]);
  out.y = pack_bf16x2(vals[2], vals[3]);
  out.z = pack_bf16x2(vals[4], vals[5]);
  out.w = pack_bf16x2(vals[6], vals[7]);
  return out;
}

__device__ __forceinline__ int64_t sf_linear_idx(int64_t row, int64_t k_blk, int64_t num_k_blks) {
  return row * num_k_blks + k_blk;
}

__device__ __forceinline__ int64_t sf_swizzled_128x4_idx(int64_t row, int64_t k_blk, int64_t num_k_blks) {
  const int64_t num_k_tiles = (num_k_blks + 3) >> 2;
  const int64_t tile_m = row >> 7;
  const int64_t tile_k = k_blk >> 2;
  const int64_t m_inner = row & 31;
  const int64_t m_quad = (row & 127) >> 5;
  const int64_t k_inner = k_blk & 3;
  return (tile_m * num_k_tiles + tile_k) * 512 + (m_inner * 16 + m_quad * 4 + k_inner);
}

__device__ __forceinline__ int64_t sf_offset(int64_t row, int64_t k_blk, int64_t num_k_blks, int sf_layout) {
  return (sf_layout == LASER_SF_SWIZZLED_128X4)
             ? sf_swizzled_128x4_idx(row, k_blk, num_k_blks)
             : sf_linear_idx(row, k_blk, num_k_blks);
}

// MXFP8 E8M0 scale encoding (ceil so max|x| / scale <= 448.0f)
__device__ __forceinline__ uint8_t encode_e8m0_ceil(float amax) {
  if (amax <= 0.0f) return 127u;
  float target_scale = amax / 448.0f;
  if (target_scale < 1.17549435e-38f) target_scale = 1.17549435e-38f;
  const uint32_t bits = __float_as_uint(target_scale);
  uint32_t exp_bits = (bits >> 23) & 0xffu;
  const uint32_t mant = bits & 0x7fffffu;
  if (mant != 0u && exp_bits < 254u) {
    exp_bits += 1u;
  }
  if (exp_bits > 254u) exp_bits = 254u;
  return static_cast<uint8_t>(exp_bits);
}

__device__ __forceinline__ float decode_e8m0_inv(uint8_t e8m0) {
  if (e8m0 <= 253u) {
    return __uint_as_float(static_cast<uint32_t>(254u - e8m0) << 23);
  }
  return 5.87747175e-39f;  // 2^(127 - 254)
}

__device__ __forceinline__ uint32_t e4m3x2_satfinite(float lo, float hi) {
  return static_cast<uint32_t>(
      __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint4 quantize_e4m3x16(const float* vals, float inv_scale) {
  uint4 out;
  uint32_t* words = reinterpret_cast<uint32_t*>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t lo = e4m3x2_satfinite(vals[4 * i + 0] * inv_scale, vals[4 * i + 1] * inv_scale);
    const uint32_t hi = e4m3x2_satfinite(vals[4 * i + 2] * inv_scale, vals[4 * i + 3] * inv_scale);
    words[i] = lo | (hi << 16);
  }
  return out;
}

// NVFP4 UE4M3 scale encoding (ceil so max|v| / scale <= 6.0f)
__device__ __forceinline__ uint8_t encode_ue4m3_ceil(float v) {
  if (v <= 0.0f) return 0u;
  if (v > 240.0f) return 0xFEu;
  const uint32_t bits = __float_as_uint(v);
  const int float_exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
  const uint32_t frac = bits & 0x7FFFFFu;
  int ue_exp = float_exp + 7;
  if (ue_exp <= 0) {
    int m = static_cast<int>(ceilf(v * 512.0f));
    if (m > 7) return static_cast<uint8_t>(1u << 3);
    if (m < 1) m = 1;
    return static_cast<uint8_t>(m);
  }
  if (ue_exp >= 15) return 0xFEu;
  int m = static_cast<int>(frac >> 20);
  if (frac & 0xFFFFFu) ++m;
  if (m >= 8) {
    m = 0;
    ++ue_exp;
  }
  if (ue_exp >= 15) return 0xFEu;
  return static_cast<uint8_t>((ue_exp << 3) | m);
}

__device__ __forceinline__ float decode_ue4m3(uint8_t v) {
  const int e = (v >> 3) & 0xF;
  const int m = v & 0x7;
  if (e == 0) return static_cast<float>(m) * 0.001953125f;
  return __uint_as_float((static_cast<uint32_t>(e + 120) << 23) | (static_cast<uint32_t>(m) << 20));
}

__device__ __forceinline__ uint8_t float2_to_fp4_e2m1x2_exact(float lo, float hi) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM121_ALL)
  uint16_t r;
  asm("{\n.reg .b8 b;\ncvt.rn.satfinite.e2m1x2.f32 b, %2, %1;\ncvt.u16.u8 %0, b;\n}"
      : "=h"(r)
      : "f"(lo), "f"(hi));
  const float al = fabsf(lo);
  const float ah = fabsf(hi);
  uint32_t c = r;
  c += ((al == 0.25f) | (al == 1.25f) | (al == 2.5f) | (al == 5.0f)) +
       (((ah == 0.25f) | (ah == 1.25f) | (ah == 2.5f) | (ah == 5.0f)) << 4);
  c = (c & 0x77u) | (lo < 0.0f ? 0x8u : 0u) | (hi < 0.0f ? 0x80u : 0u);
  return static_cast<uint8_t>(c);
#else
  auto encode_branchless = [](float v) -> uint8_t {
    const float a = fabsf(v);
    const uint8_t sign = (v < 0.0f) ? 0x8u : 0x0u;
    const uint8_t mag = static_cast<uint8_t>(
        (a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) + (a >= 1.75f) +
        (a >= 2.5f) + (a >= 3.5f) + (a >= 5.0f));
    return sign | mag;
  };
  return static_cast<uint8_t>((encode_branchless(hi) << 4) | (encode_branchless(lo) & 0x0Fu));
#endif
}

__device__ __forceinline__ uint2 quantize_nvfp4x16(
    const float* vals,
    float inv_global_scale,
    uint8_t& out_ue4m3) {
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    amax = fmaxf(amax, fabsf(vals[i]));
  }
  const float scaled_amax = amax * inv_global_scale;
  out_ue4m3 = encode_ue4m3_ceil(scaled_amax / 6.0f);
  const float fscale = decode_ue4m3(out_ue4m3);
  const float inv_total = (fscale > 0.0f) ? (inv_global_scale * __frcp_rn(fscale)) : 0.0f;

  uint8_t pk[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    pk[i] = float2_to_fp4_e2m1x2_exact(vals[2 * i] * inv_total, vals[2 * i + 1] * inv_total);
  }
  return *reinterpret_cast<const uint2*>(pk);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* s_warp) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) {
    s_warp[warp] = v;
  }
  __syncthreads();
  const int num_warps = (blockDim.x + 31) >> 5;
  float total = (tid < num_warps) ? s_warp[lane] : 0.0f;
  if (warp == 0) {
    total = warp_reduce_sum(total);
    if (lane == 0) {
      s_warp[0] = total;
    }
  }
  __syncthreads();
  return s_warp[0];
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

// ============================================================================
// 1. Fused (Optional Residual Add) + RMSNorm + Quantize (BF16 / MXFP8 / NVFP4)
// ============================================================================

__device__ __forceinline__ int64_t resolve_ada_row(
    int64_t row, int ada_broadcast, int64_t seq_len) {
  if (ada_broadcast == 1) return 0;
  if (ada_broadcast == 2 && seq_len > 0) return row / seq_len;
  return row;
}

template <bool kHasResidual, bool kWriteResidualOut, bool kHasGamma, int kQuantMode, bool kHasAdaOrGate = false>
__global__ void fused_residual_rmsnorm_quant_vec16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ gamma,
    __nv_bfloat16* __restrict__ residual_out,
    void* __restrict__ y_out,
    uint8_t* __restrict__ scale_out,
    int64_t M,
    int64_t K,
    int threads_per_row,
    int rows_per_block,
    float eps,
    int sf_layout,
    float inv_global_scale,
    const __nv_bfloat16* __restrict__ res_gate,
    const __nv_bfloat16* __restrict__ ada_scale,
    const __nv_bfloat16* __restrict__ ada_shift,
    int ada_add_one,
    int ada_broadcast,
    int64_t seq_len,
    int64_t ada_stride = 0) {
  constexpr int kColsPerThread = 16;
  constexpr int kThreadsPerTile = 8;

  extern __shared__ float shared_tile_sum[];

  const int thread = threadIdx.x;
  const int warp_lanes = min(32, static_cast<int>(blockDim.x) - (thread & ~31));
  const uint32_t lanes = (warp_lanes == 32) ? 0xffffffffu : ((1u << warp_lanes) - 1u);

  const int local_row = thread / threads_per_row;
  const int t = thread - local_row * threads_per_row;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * rows_per_block + local_row;
  const bool live = (row < M);
  const int64_t col = static_cast<int64_t>(t) * kColsPerThread;
  const int64_t eff_ada_stride = (ada_stride > 0) ? ada_stride : K;
  const int64_t mod_row = live ? resolve_ada_row(row, ada_broadcast, seq_len) : 0;
  const int64_t ada_off = mod_row * eff_ada_stride + col;

  pdl::pdl_wait();

  // Load affine gamma after PDL dependency wait
  float g_vals[kColsPerThread];
  if constexpr (kHasGamma) {
    const uint4* g4 = reinterpret_cast<const uint4*>(gamma + col);
    unpack_bf16x8(g4[0], g_vals);
    unpack_bf16x8(g4[1], g_vals + 8);
  }

  float h_vals[kColsPerThread];
  if (live) {
    const uint4* x4 = reinterpret_cast<const uint4*>(x + row * K + col);
    unpack_bf16x8(x4[0], h_vals);
    unpack_bf16x8(x4[1], h_vals + 8);
    if constexpr (kHasResidual) {
      if constexpr (kHasAdaOrGate) {
        if (res_gate != nullptr) {
          float rg_vals[kColsPerThread];
          const uint4* rg4 = reinterpret_cast<const uint4*>(res_gate + ada_off);
          unpack_bf16x8(rg4[0], rg_vals);
          unpack_bf16x8(rg4[1], rg_vals + 8);
#pragma unroll
          for (int i = 0; i < kColsPerThread; ++i) {
            h_vals[i] *= rg_vals[i];
          }
        }
      }
      float r_vals[kColsPerThread];
      const uint4* r4 = reinterpret_cast<const uint4*>(residual + row * K + col);
      unpack_bf16x8(r4[0], r_vals);
      unpack_bf16x8(r4[1], r_vals + 8);
#pragma unroll
      for (int i = 0; i < kColsPerThread; ++i) {
        h_vals[i] += r_vals[i];
      }
      if constexpr (kWriteResidualOut) {
        uint4* ro4 = reinterpret_cast<uint4*>(residual_out + row * K + col);
        const uint4 p0 = pack_bf16x8(h_vals);
        const uint4 p1 = pack_bf16x8(h_vals + 8);
        ro4[0] = p0;
        ro4[1] = p1;
        unpack_bf16x8(p0, h_vals);
        unpack_bf16x8(p1, h_vals + 8);
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < kColsPerThread; ++i) {
      h_vals[i] = 0.0f;
    }
  }

  float sum_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < kColsPerThread; ++i) {
    sum_sq += h_vals[i] * h_vals[i];
  }
  sum_sq += __shfl_xor_sync(lanes, sum_sq, 1);
  sum_sq += __shfl_xor_sync(lanes, sum_sq, 2);
  sum_sq += __shfl_xor_sync(lanes, sum_sq, 4);
  if ((thread & (kThreadsPerTile - 1)) == 0) {
    shared_tile_sum[thread / kThreadsPerTile] = sum_sq;
  }
  __syncthreads();

  const int tiles_per_row = threads_per_row / kThreadsPerTile;
  const float* row_tiles = shared_tile_sum + local_row * tiles_per_row;
  float total_sq = 0.0f;
  for (int i = 0; i < tiles_per_row; ++i) {
    total_sq += row_tiles[i];
  }
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(K) + eps);

#pragma unroll
  for (int i = 0; i < kColsPerThread; ++i) {
    float y = h_vals[i] * inv_rms;
    if constexpr (kHasGamma) {
      y *= g_vals[i];
    }
    h_vals[i] = y;
  }

  if constexpr (kHasAdaOrGate) {
    if (live) {
      if (ada_scale != nullptr) {
        float sc_vals[kColsPerThread];
        const uint4* sc4 = reinterpret_cast<const uint4*>(ada_scale + ada_off);
        unpack_bf16x8(sc4[0], sc_vals);
        unpack_bf16x8(sc4[1], sc_vals + 8);
#pragma unroll
        for (int i = 0; i < kColsPerThread; ++i) {
          h_vals[i] *= (ada_add_one ? (1.0f + sc_vals[i]) : sc_vals[i]);
        }
      }
      if (ada_shift != nullptr) {
        float sh_vals[kColsPerThread];
        const uint4* sh4 = reinterpret_cast<const uint4*>(ada_shift + ada_off);
        unpack_bf16x8(sh4[0], sh_vals);
        unpack_bf16x8(sh4[1], sh_vals + 8);
#pragma unroll
        for (int i = 0; i < kColsPerThread; ++i) {
          h_vals[i] += sh_vals[i];
        }
      }
    }
  }

  if constexpr (kQuantMode == LASER_PRECISION_BF16) {
    if (live) {
      uint4* dst4 = reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(y_out) + row * K + col);
      dst4[0] = pack_bf16x8(h_vals);
      dst4[1] = pack_bf16x8(h_vals + 8);
    }
  } else if constexpr (kQuantMode == LASER_PRECISION_MXFP8) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < kColsPerThread; ++i) {
      amax = fmaxf(amax, fabsf(h_vals[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(lanes, amax, 1));
    if (live) {
      const uint8_t e8m0 = encode_e8m0_ceil(amax);
      const float inv_scale = decode_e8m0_inv(e8m0);
      if ((t & 1) == 0 && scale_out != nullptr) {
        const int64_t num_k_blks = K >> 5;
        const int64_t k_blk = t >> 1;
        scale_out[sf_offset(row, k_blk, num_k_blks, sf_layout)] = e8m0;
      }
      uint4* dst4 = reinterpret_cast<uint4*>(static_cast<__nv_fp8_e4m3*>(y_out) + row * K + col);
      dst4[0] = quantize_e4m3x16(h_vals, inv_scale);
    }
    if (blockIdx.x == 0 && scale_out != nullptr && sf_layout == LASER_SF_SWIZZLED_128X4) {
      const int64_t num_k_blks = K >> 5;
      const int64_t padded_rows = ((M + 127) / 128) * 128;
      const int64_t padded_total = padded_rows * num_k_blks;
      const int64_t live_total = M * num_k_blks;
      for (int64_t p = threadIdx.x; p < padded_total; p += blockDim.x) {
        if (p >= live_total) {
          const int64_t pr = p / num_k_blks;
          const int64_t pk = p - pr * num_k_blks;
          scale_out[sf_offset(pr, pk, num_k_blks, sf_layout)] = 127u;
        }
      }
    }
  } else {
    if (live) {
      uint8_t ue4m3 = 0u;
      const uint2 packed_fp4 = quantize_nvfp4x16(h_vals, inv_global_scale, ue4m3);
      if (scale_out != nullptr) {
        const int64_t num_k_blks = K >> 4;
        scale_out[sf_offset(row, t, num_k_blks, sf_layout)] = ue4m3;
      }
      uint2* dst2 = reinterpret_cast<uint2*>(static_cast<uint8_t*>(y_out) + row * (K >> 1) + (col >> 1));
      dst2[0] = packed_fp4;
    } else if (scale_out != nullptr && sf_layout == LASER_SF_SWIZZLED_128X4) {
      const int64_t padded_rows = ((M + 127) >> 7) << 7;
      if (row < padded_rows) {
        scale_out[sf_offset(row, t, K >> 4, sf_layout)] = 0u;
      }
    }
    if (blockIdx.x == gridDim.x - 1 && scale_out != nullptr && sf_layout == LASER_SF_SWIZZLED_128X4) {
      const int64_t padded_rows = ((M + 127) >> 7) << 7;
      const int64_t start_r = static_cast<int64_t>(gridDim.x) * rows_per_block;
      for (int64_t r = start_r + local_row; r < padded_rows; r += rows_per_block) {
        scale_out[sf_offset(r, t, K >> 4, sf_layout)] = 0u;
      }
    }
  }
  __syncthreads();
  pdl::pdl_trigger();
}

__global__ void fused_residual_rmsnorm_quant_generic_kernel(
    const void* __restrict__ x,
    const void* __restrict__ residual,
    const __nv_bfloat16* __restrict__ gamma,
    void* __restrict__ residual_out,
    void* __restrict__ y_out,
    uint8_t* __restrict__ scale_out,
    int64_t M,
    int64_t K,
    float eps,
    int quant_mode,
    int sf_layout,
    float inv_global_scale,
    const __nv_bfloat16* __restrict__ res_gate,
    const __nv_bfloat16* __restrict__ ada_scale,
    const __nv_bfloat16* __restrict__ ada_shift,
    int ada_add_one,
    int ada_broadcast,
    int64_t seq_len,
    int res_is_f32,
    int x_is_f32,
    int64_t ada_stride = 0) {
  __shared__ float s_warp[32];
  pdl::pdl_wait();
  const int64_t row = blockIdx.x;
  if (row >= M) {
    pdl::pdl_trigger();
    return;
  }

  const int64_t eff_ada_stride = (ada_stride > 0) ? ada_stride : K;
  const int64_t mod_row = resolve_ada_row(row, ada_broadcast, seq_len);
  const __nv_bfloat16* row_x_bf = x_is_f32 ? nullptr : (static_cast<const __nv_bfloat16*>(x) + row * K);
  const float* row_x_f32 = x_is_f32 ? (static_cast<const float*>(x) + row * K) : nullptr;
  const __nv_bfloat16* row_r_bf = (residual != nullptr && !res_is_f32) ? (static_cast<const __nv_bfloat16*>(residual) + row * K) : nullptr;
  const float* row_r_f32 = (residual != nullptr && res_is_f32) ? (static_cast<const float*>(residual) + row * K) : nullptr;
  const __nv_bfloat16* row_rg = (res_gate != nullptr) ? (res_gate + mod_row * eff_ada_stride) : nullptr;
  const __nv_bfloat16* row_as = (ada_scale != nullptr) ? (ada_scale + mod_row * eff_ada_stride) : nullptr;
  const __nv_bfloat16* row_ash = (ada_shift != nullptr) ? (ada_shift + mod_row * eff_ada_stride) : nullptr;
  __nv_bfloat16* row_ro_bf = (residual != nullptr && residual_out != nullptr && !res_is_f32) ? (static_cast<__nv_bfloat16*>(residual_out) + row * K) : nullptr;
  float* row_ro_f32 = (residual != nullptr && residual_out != nullptr && res_is_f32) ? (static_cast<float*>(residual_out) + row * K) : nullptr;
  const bool has_res = (residual != nullptr);
  const bool has_ro = (has_res && residual_out != nullptr);

  auto read_x = [&](int64_t col) -> float {
    return x_is_f32 ? row_x_f32[col] : __bfloat162float(row_x_bf[col]);
  };
  auto read_r = [&](int64_t col) -> float {
    return res_is_f32 ? row_r_f32[col] : __bfloat162float(row_r_bf[col]);
  };
  auto read_ro = [&](int64_t col) -> float {
    return res_is_f32 ? row_ro_f32[col] : __bfloat162float(row_ro_bf[col]);
  };

  float sq_sum = 0.0f;
  for (int64_t col = threadIdx.x; col < K; col += blockDim.x) {
    float v = read_x(col);
    if (has_res) {
      if (row_rg != nullptr) v *= __bfloat162float(__ldg(&row_rg[col]));
      v += read_r(col);
      if (has_ro) {
        if (res_is_f32) {
          row_ro_f32[col] = v;
        } else {
          const __nv_bfloat16 h_bf = __float2bfloat16_rn(v);
          row_ro_bf[col] = h_bf;
          v = __bfloat162float(h_bf);
        }
      }
    }
    sq_sum += v * v;
  }
  const float total_sq = block_reduce_sum(sq_sum, s_warp);
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(K) + eps);

  // If residual_out aliased x or residual, row_ro holds the updated h; otherwise read row_x (+ row_r).
  const bool need_add_pass2 = (has_res && !has_ro);

  auto eval_norm_ada = [&](int64_t col) -> float {
    float v = has_ro ? read_ro(col) : read_x(col);
    if (need_add_pass2) {
      if (row_rg != nullptr) v *= __bfloat162float(__ldg(&row_rg[col]));
      v += read_r(col);
    }
    v *= inv_rms;
    if (gamma != nullptr) v *= __bfloat162float(__ldg(&gamma[col]));
    if (row_as != nullptr) {
      const float sc = __bfloat162float(__ldg(&row_as[col]));
      v *= (ada_add_one ? (1.0f + sc) : sc);
    }
    if (row_ash != nullptr) {
      v += __bfloat162float(__ldg(&row_ash[col]));
    }
    return v;
  };

  if (quant_mode == LASER_PRECISION_BF16) {
    __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(y_out) + row * K;
    for (int64_t col = threadIdx.x; col < K; col += blockDim.x) {
      dst[col] = __float2bfloat16_rn(eval_norm_ada(col));
    }
  } else if (quant_mode == LASER_PRECISION_MXFP8) {
    __nv_fp8_e4m3* dst = static_cast<__nv_fp8_e4m3*>(y_out) + row * K;
    const int64_t num_k_blks = (K + 31) / 32;
    for (int64_t kb = threadIdx.x; kb < num_k_blks; kb += blockDim.x) {
      const int64_t base = kb * 32;
      float vals[32];
      float amax = 0.0f;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const int64_t col = base + j;
        const float v = (col < K) ? eval_norm_ada(col) : 0.0f;
        vals[j] = v;
        amax = fmaxf(amax, fabsf(v));
      }
      const uint8_t e8m0 = encode_e8m0_ceil(amax);
      const float inv_scale = decode_e8m0_inv(e8m0);
      if (scale_out != nullptr) {
        scale_out[sf_offset(row, kb, num_k_blks, sf_layout)] = e8m0;
      }
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const int64_t col = base + j;
        if (col < K) {
          dst[col] = __nv_fp8_e4m3(fminf(448.0f, fmaxf(-448.0f, vals[j] * inv_scale)));
        }
      }
    }
  } else {
    uint8_t* dst = static_cast<uint8_t*>(y_out) + row * ((K + 1) / 2);
    const int64_t num_k_blks = (K + 15) / 16;
    for (int64_t kb = threadIdx.x; kb < num_k_blks; kb += blockDim.x) {
      const int64_t base = kb * 16;
      float vals[16];
      float amax = 0.0f;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int64_t col = base + j;
        const float v = (col < K) ? eval_norm_ada(col) : 0.0f;
        vals[j] = v;
        amax = fmaxf(amax, fabsf(v));
      }
      const uint8_t ue4m3 = encode_ue4m3_ceil((amax * inv_global_scale) / 6.0f);
      const float fscale = decode_ue4m3(ue4m3);
      const float inv_total = (fscale > 0.0f) ? (inv_global_scale * __frcp_rn(fscale)) : 0.0f;
      if (scale_out != nullptr) {
        scale_out[sf_offset(row, kb, num_k_blks, sf_layout)] = ue4m3;
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int64_t col = base + 2 * j;
        if (col < K) {
          const float v0 = vals[2 * j] * inv_total;
          const float v1 = (col + 1 < K) ? (vals[2 * j + 1] * inv_total) : 0.0f;
          dst[col >> 1] = float2_to_fp4_e2m1x2_exact(v0, v1);
        }
      }
    }
  }
  __syncthreads();
  pdl::pdl_trigger();
}

// ============================================================================
// 2. Fused (Optional Residual Add) + LayerNorm + Quantize (BF16 / MXFP8 / NVFP4)
// ============================================================================

template <bool kHasResidual, bool kWriteResidualOut, bool kHasGamma, bool kHasBeta, int kQuantMode, bool kHasAdaOrGate = false, bool kResF32 = false>
__global__ void fused_layernorm_quant_vec16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const void* __restrict__ residual,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    void* __restrict__ residual_out,
    void* __restrict__ y_out,
    uint8_t* __restrict__ scale_out,
    int64_t M,
    int64_t K,
    int threads_per_row,
    int rows_per_block,
    float eps,
    int sf_layout,
    float inv_global_scale,
    const __nv_bfloat16* __restrict__ res_gate,
    const __nv_bfloat16* __restrict__ ada_scale,
    const __nv_bfloat16* __restrict__ ada_shift,
    int ada_add_one,
    int ada_broadcast,
    int64_t seq_len,
    int64_t ada_stride = 0) {
  constexpr int kColsPerThread = 16;
  constexpr int kThreadsPerTile = 8;

  extern __shared__ float smem[];
  const int total_tiles = (static_cast<int>(blockDim.x) / kThreadsPerTile);
  float* shared_sum = smem;
  float* shared_var = smem + total_tiles;

  const int thread = threadIdx.x;
  const int warp_lanes = min(32, static_cast<int>(blockDim.x) - (thread & ~31));
  const uint32_t lanes = (warp_lanes == 32) ? 0xffffffffu : ((1u << warp_lanes) - 1u);

  const int local_row = thread / threads_per_row;
  const int t = thread - local_row * threads_per_row;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * rows_per_block + local_row;
  const bool live = (row < M);
  const int64_t col = static_cast<int64_t>(t) * kColsPerThread;
  const int64_t eff_ada_stride = (ada_stride > 0) ? ada_stride : K;
  const int64_t mod_row = live ? resolve_ada_row(row, ada_broadcast, seq_len) : 0;
  const int64_t ada_off = mod_row * eff_ada_stride + col;

  pdl::pdl_wait();

  // Load affine params after PDL dependency wait
  float g_vals[kColsPerThread];
  float b_vals[kColsPerThread];
  if constexpr (kHasGamma) {
    const uint4* g4 = reinterpret_cast<const uint4*>(gamma + col);
    unpack_bf16x8(g4[0], g_vals);
    unpack_bf16x8(g4[1], g_vals + 8);
  }
  if constexpr (kHasBeta) {
    const uint4* b4 = reinterpret_cast<const uint4*>(beta + col);
    unpack_bf16x8(b4[0], b_vals);
    unpack_bf16x8(b4[1], b_vals + 8);
  }

  float h_vals[kColsPerThread];
  if (live) {
    const uint4* x4 = reinterpret_cast<const uint4*>(x + row * K + col);
    unpack_bf16x8(x4[0], h_vals);
    unpack_bf16x8(x4[1], h_vals + 8);
    if constexpr (kHasResidual) {
      if constexpr (kHasAdaOrGate) {
        if (res_gate != nullptr) {
          float rg_vals[kColsPerThread];
          const uint4* rg4 = reinterpret_cast<const uint4*>(res_gate + ada_off);
          unpack_bf16x8(rg4[0], rg_vals);
          unpack_bf16x8(rg4[1], rg_vals + 8);
#pragma unroll
          for (int i = 0; i < kColsPerThread; ++i) {
            h_vals[i] *= rg_vals[i];
          }
        }
      }
      float r_vals[kColsPerThread];
      if constexpr (kResF32) {
        const float4* r4 = reinterpret_cast<const float4*>(static_cast<const float*>(residual) + row * K + col);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const float4 rf = r4[g];
          r_vals[g * 4 + 0] = rf.x;
          r_vals[g * 4 + 1] = rf.y;
          r_vals[g * 4 + 2] = rf.z;
          r_vals[g * 4 + 3] = rf.w;
        }
      } else {
        const uint4* r4 = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(residual) + row * K + col);
        unpack_bf16x8(r4[0], r_vals);
        unpack_bf16x8(r4[1], r_vals + 8);
      }
#pragma unroll
      for (int i = 0; i < kColsPerThread; ++i) {
        h_vals[i] += r_vals[i];
      }
      if constexpr (kWriteResidualOut) {
        if constexpr (kResF32) {
          float4* ro4 = reinterpret_cast<float4*>(static_cast<float*>(residual_out) + row * K + col);
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            ro4[g] = make_float4(h_vals[g * 4 + 0], h_vals[g * 4 + 1], h_vals[g * 4 + 2], h_vals[g * 4 + 3]);
          }
        } else {
          uint4* ro4 = reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(residual_out) + row * K + col);
          const uint4 p0 = pack_bf16x8(h_vals);
          const uint4 p1 = pack_bf16x8(h_vals + 8);
          ro4[0] = p0;
          ro4[1] = p1;
          unpack_bf16x8(p0, h_vals);
          unpack_bf16x8(p1, h_vals + 8);
        }
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < kColsPerThread; ++i) {
      h_vals[i] = 0.0f;
    }
  }

  // Pass 1: mean
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kColsPerThread; ++i) {
    sum += h_vals[i];
  }
  sum += __shfl_xor_sync(lanes, sum, 1);
  sum += __shfl_xor_sync(lanes, sum, 2);
  sum += __shfl_xor_sync(lanes, sum, 4);
  if ((thread & (kThreadsPerTile - 1)) == 0) {
    shared_sum[thread / kThreadsPerTile] = sum;
  }
  __syncthreads();

  const int tiles_per_row = threads_per_row / kThreadsPerTile;
  const int row_tile_base = local_row * tiles_per_row;
  float total_sum = 0.0f;
  for (int i = 0; i < tiles_per_row; ++i) {
    total_sum += shared_sum[row_tile_base + i];
  }
  const float mean = total_sum / static_cast<float>(K);

  // Pass 2: variance (two-pass in registers, zero HBM re-read)
  float var_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kColsPerThread; ++i) {
    const float d = h_vals[i] - mean;
    var_sum = fmaf(d, d, var_sum);
  }
  var_sum += __shfl_xor_sync(lanes, var_sum, 1);
  var_sum += __shfl_xor_sync(lanes, var_sum, 2);
  var_sum += __shfl_xor_sync(lanes, var_sum, 4);
  if ((thread & (kThreadsPerTile - 1)) == 0) {
    shared_var[thread / kThreadsPerTile] = var_sum;
  }
  __syncthreads();

  float total_var = 0.0f;
  for (int i = 0; i < tiles_per_row; ++i) {
    total_var += shared_var[row_tile_base + i];
  }
  const float inv_std = rsqrtf(total_var / static_cast<float>(K) + eps);

#pragma unroll
  for (int i = 0; i < kColsPerThread; ++i) {
    float y = (h_vals[i] - mean) * inv_std;
    if constexpr (kHasGamma) y *= g_vals[i];
    if constexpr (kHasBeta) y += b_vals[i];
    h_vals[i] = y;
  }

  if constexpr (kHasAdaOrGate) {
    if (live) {
      if (ada_scale != nullptr) {
        float sc_vals[kColsPerThread];
        const uint4* sc4 = reinterpret_cast<const uint4*>(ada_scale + ada_off);
        unpack_bf16x8(sc4[0], sc_vals);
        unpack_bf16x8(sc4[1], sc_vals + 8);
#pragma unroll
        for (int i = 0; i < kColsPerThread; ++i) {
          h_vals[i] *= (ada_add_one ? (1.0f + sc_vals[i]) : sc_vals[i]);
        }
      }
      if (ada_shift != nullptr) {
        float sh_vals[kColsPerThread];
        const uint4* sh4 = reinterpret_cast<const uint4*>(ada_shift + ada_off);
        unpack_bf16x8(sh4[0], sh_vals);
        unpack_bf16x8(sh4[1], sh_vals + 8);
#pragma unroll
        for (int i = 0; i < kColsPerThread; ++i) {
          h_vals[i] += sh_vals[i];
        }
      }
    }
  }

  if constexpr (kQuantMode == LASER_PRECISION_BF16) {
    if (live) {
      uint4* dst4 = reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(y_out) + row * K + col);
      dst4[0] = pack_bf16x8(h_vals);
      dst4[1] = pack_bf16x8(h_vals + 8);
    }
  } else if constexpr (kQuantMode == LASER_PRECISION_MXFP8) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < kColsPerThread; ++i) {
      amax = fmaxf(amax, fabsf(h_vals[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(lanes, amax, 1));
    if (live) {
      const uint8_t e8m0 = encode_e8m0_ceil(amax);
      const float inv_scale = decode_e8m0_inv(e8m0);
      if ((t & 1) == 0 && scale_out != nullptr) {
        const int64_t num_k_blks = K >> 5;
        const int64_t k_blk = t >> 1;
        scale_out[sf_offset(row, k_blk, num_k_blks, sf_layout)] = e8m0;
      }
      uint4* dst4 = reinterpret_cast<uint4*>(static_cast<__nv_fp8_e4m3*>(y_out) + row * K + col);
      dst4[0] = quantize_e4m3x16(h_vals, inv_scale);
    }
    if (blockIdx.x == 0 && scale_out != nullptr && sf_layout == LASER_SF_SWIZZLED_128X4) {
      const int64_t num_k_blks = K >> 5;
      const int64_t padded_rows = ((M + 127) / 128) * 128;
      const int64_t padded_total = padded_rows * num_k_blks;
      const int64_t live_total = M * num_k_blks;
      for (int64_t p = threadIdx.x; p < padded_total; p += blockDim.x) {
        if (p >= live_total) {
          const int64_t pr = p / num_k_blks;
          const int64_t pk = p - pr * num_k_blks;
          scale_out[sf_offset(pr, pk, num_k_blks, sf_layout)] = 127u;
        }
      }
    }
  } else {
    if (live) {
      uint8_t ue4m3 = 0u;
      const uint2 packed_fp4 = quantize_nvfp4x16(h_vals, inv_global_scale, ue4m3);
      if (scale_out != nullptr) {
        const int64_t num_k_blks = K >> 4;
        scale_out[sf_offset(row, t, num_k_blks, sf_layout)] = ue4m3;
      }
      uint2* dst2 = reinterpret_cast<uint2*>(static_cast<uint8_t*>(y_out) + row * (K >> 1) + (col >> 1));
      dst2[0] = packed_fp4;
    } else if (scale_out != nullptr && sf_layout == LASER_SF_SWIZZLED_128X4) {
      const int64_t padded_rows = ((M + 127) >> 7) << 7;
      if (row < padded_rows) {
        scale_out[sf_offset(row, t, K >> 4, sf_layout)] = 0u;
      }
    }
    if (blockIdx.x == gridDim.x - 1 && scale_out != nullptr && sf_layout == LASER_SF_SWIZZLED_128X4) {
      const int64_t padded_rows = ((M + 127) >> 7) << 7;
      const int64_t start_r = static_cast<int64_t>(gridDim.x) * rows_per_block;
      for (int64_t r = start_r + local_row; r < padded_rows; r += rows_per_block) {
        scale_out[sf_offset(r, t, K >> 4, sf_layout)] = 0u;
      }
    }
  }
  __syncthreads();
  pdl::pdl_trigger();
}

__global__ void fused_layernorm_quant_generic_kernel(
    const void* __restrict__ x,
    const void* __restrict__ residual,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    void* __restrict__ residual_out,
    void* __restrict__ y_out,
    uint8_t* __restrict__ scale_out,
    int64_t M,
    int64_t K,
    float eps,
    int quant_mode,
    int sf_layout,
    float inv_global_scale,
    const __nv_bfloat16* __restrict__ res_gate,
    const __nv_bfloat16* __restrict__ ada_scale,
    const __nv_bfloat16* __restrict__ ada_shift,
    int ada_add_one,
    int ada_broadcast,
    int64_t seq_len,
    int res_is_f32,
    int x_is_f32,
    int64_t ada_stride = 0) {
  __shared__ float s_warp[32];
  pdl::pdl_wait();
  const int64_t row = blockIdx.x;
  if (row >= M) {
    pdl::pdl_trigger();
    return;
  }

  const int64_t eff_ada_stride = (ada_stride > 0) ? ada_stride : K;
  const int64_t mod_row = resolve_ada_row(row, ada_broadcast, seq_len);
  const __nv_bfloat16* row_x_bf = x_is_f32 ? nullptr : (static_cast<const __nv_bfloat16*>(x) + row * K);
  const float* row_x_f32 = x_is_f32 ? (static_cast<const float*>(x) + row * K) : nullptr;
  const __nv_bfloat16* row_r_bf = (residual != nullptr && !res_is_f32) ? (static_cast<const __nv_bfloat16*>(residual) + row * K) : nullptr;
  const float* row_r_f32 = (residual != nullptr && res_is_f32) ? (static_cast<const float*>(residual) + row * K) : nullptr;
  const __nv_bfloat16* row_rg = (res_gate != nullptr) ? (res_gate + mod_row * eff_ada_stride) : nullptr;
  const __nv_bfloat16* row_as = (ada_scale != nullptr) ? (ada_scale + mod_row * eff_ada_stride) : nullptr;
  const __nv_bfloat16* row_ash = (ada_shift != nullptr) ? (ada_shift + mod_row * eff_ada_stride) : nullptr;
  __nv_bfloat16* row_ro_bf = (residual != nullptr && residual_out != nullptr && !res_is_f32) ? (static_cast<__nv_bfloat16*>(residual_out) + row * K) : nullptr;
  float* row_ro_f32 = (residual != nullptr && residual_out != nullptr && res_is_f32) ? (static_cast<float*>(residual_out) + row * K) : nullptr;
  const bool has_res = (residual != nullptr);
  const bool has_ro = (has_res && residual_out != nullptr);

  auto read_x = [&](int64_t col) -> float {
    return x_is_f32 ? row_x_f32[col] : __bfloat162float(row_x_bf[col]);
  };
  auto read_r = [&](int64_t col) -> float {
    return res_is_f32 ? row_r_f32[col] : __bfloat162float(row_r_bf[col]);
  };
  auto read_ro = [&](int64_t col) -> float {
    return res_is_f32 ? row_ro_f32[col] : __bfloat162float(row_ro_bf[col]);
  };

  float sum = 0.0f;
  for (int64_t col = threadIdx.x; col < K; col += blockDim.x) {
    float v = read_x(col);
    if (has_res) {
      if (row_rg != nullptr) v *= __bfloat162float(__ldg(&row_rg[col]));
      v += read_r(col);
      if (has_ro) {
        if (res_is_f32) {
          row_ro_f32[col] = v;
        } else {
          const __nv_bfloat16 h_bf = __float2bfloat16_rn(v);
          row_ro_bf[col] = h_bf;
          v = __bfloat162float(h_bf);
        }
      }
    }
    sum += v;
  }
  const float mean = block_reduce_sum(sum, s_warp) / static_cast<float>(K);

  const bool need_add_pass2 = (has_res && !has_ro);

  float var_sum = 0.0f;
  for (int64_t col = threadIdx.x; col < K; col += blockDim.x) {
    float v = has_ro ? read_ro(col) : read_x(col);
    if (need_add_pass2) {
      if (row_rg != nullptr) v *= __bfloat162float(__ldg(&row_rg[col]));
      v += read_r(col);
    }
    const float d = v - mean;
    var_sum = fmaf(d, d, var_sum);
  }
  const float inv_std = rsqrtf(block_reduce_sum(var_sum, s_warp) / static_cast<float>(K) + eps);

  auto eval_ln_ada = [&](int64_t col) -> float {
    float v = has_ro ? read_ro(col) : read_x(col);
    if (need_add_pass2) {
      if (row_rg != nullptr) v *= __bfloat162float(__ldg(&row_rg[col]));
      v += read_r(col);
    }
    float y = (v - mean) * inv_std;
    if (gamma != nullptr) y *= __bfloat162float(__ldg(&gamma[col]));
    if (beta != nullptr) y += __bfloat162float(__ldg(&beta[col]));
    if (row_as != nullptr) {
      const float sc = __bfloat162float(__ldg(&row_as[col]));
      y *= (ada_add_one ? (1.0f + sc) : sc);
    }
    if (row_ash != nullptr) {
      y += __bfloat162float(__ldg(&row_ash[col]));
    }
    return y;
  };

  if (quant_mode == LASER_PRECISION_BF16) {
    __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(y_out) + row * K;
    for (int64_t col = threadIdx.x; col < K; col += blockDim.x) {
      dst[col] = __float2bfloat16_rn(eval_ln_ada(col));
    }
  } else if (quant_mode == LASER_PRECISION_MXFP8) {
    __nv_fp8_e4m3* dst = static_cast<__nv_fp8_e4m3*>(y_out) + row * K;
    const int64_t num_k_blks = (K + 31) / 32;
    for (int64_t kb = threadIdx.x; kb < num_k_blks; kb += blockDim.x) {
      const int64_t base = kb * 32;
      float vals[32];
      float amax = 0.0f;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const int64_t col = base + j;
        const float y = (col < K) ? eval_ln_ada(col) : 0.0f;
        vals[j] = y;
        amax = fmaxf(amax, fabsf(y));
      }
      const uint8_t e8m0 = encode_e8m0_ceil(amax);
      const float inv_scale = decode_e8m0_inv(e8m0);
      if (scale_out != nullptr) {
        scale_out[sf_offset(row, kb, num_k_blks, sf_layout)] = e8m0;
      }
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const int64_t col = base + j;
        if (col < K) {
          dst[col] = __nv_fp8_e4m3(fminf(448.0f, fmaxf(-448.0f, vals[j] * inv_scale)));
        }
      }
    }
  } else {
    uint8_t* dst = static_cast<uint8_t*>(y_out) + row * ((K + 1) / 2);
    const int64_t num_k_blks = (K + 15) / 16;
    for (int64_t kb = threadIdx.x; kb < num_k_blks; kb += blockDim.x) {
      const int64_t base = kb * 16;
      float vals[16];
      float amax = 0.0f;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int64_t col = base + j;
        const float y = (col < K) ? eval_ln_ada(col) : 0.0f;
        vals[j] = y;
        amax = fmaxf(amax, fabsf(y));
      }
      const uint8_t ue4m3 = encode_ue4m3_ceil((amax * inv_global_scale) / 6.0f);
      const float fscale = decode_ue4m3(ue4m3);
      const float inv_total = (fscale > 0.0f) ? (inv_global_scale * __frcp_rn(fscale)) : 0.0f;
      if (scale_out != nullptr) {
        scale_out[sf_offset(row, kb, num_k_blks, sf_layout)] = ue4m3;
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int64_t col = base + 2 * j;
        if (col < K) {
          const float v0 = vals[2 * j] * inv_total;
          const float v1 = (col + 1 < K) ? (vals[2 * j + 1] * inv_total) : 0.0f;
          dst[col >> 1] = float2_to_fp4_e2m1x2_exact(v0, v1);
        }
      }
    }
  }
  __syncthreads();
  pdl::pdl_trigger();
}

// ============================================================================
// 3. Fused SiLU*Up / GELU / GeGLU + Quantize (BF16 / MXFP8 / NVFP4)
// ============================================================================

// ActKind: 0 = silu(g)*u, 1 = gelu_tanh(x), 2 = gelu_tanh(g)*u
template <int kActKind, bool kPackedGateUp, int kQuantMode>
__global__ void fused_act_quant_vec16_kernel(
    const __nv_bfloat16* __restrict__ x_or_packed,
    const __nv_bfloat16* __restrict__ up,
    void* __restrict__ y_out,
    uint8_t* __restrict__ scale_out,
    int64_t M,
    int64_t N,
    int sf_layout,
    float inv_global_scale) {
  const int64_t chunks_per_row = N >> 4;
  const int64_t total_chunks = M * chunks_per_row;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool live = (tid < total_chunks);

  pdl::pdl_wait();

  int64_t row = 0;
  int64_t chunk = 0;
  int64_t col = 0;
  float y_vals[16];

  if (live) {
    row = tid / chunks_per_row;
    chunk = tid - row * chunks_per_row;
    col = chunk << 4;

    float g_vals[16];
    if constexpr (kPackedGateUp) {
      const uint4* g4 = reinterpret_cast<const uint4*>(x_or_packed + row * (2 * N) + col);
      const uint4* u4 = reinterpret_cast<const uint4*>(x_or_packed + row * (2 * N) + N + col);
      float u_vals[16];
      unpack_bf16x8(g4[0], g_vals);
      unpack_bf16x8(g4[1], g_vals + 8);
      unpack_bf16x8(u4[0], u_vals);
      unpack_bf16x8(u4[1], u_vals + 8);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        if constexpr (kActKind == 0) {
          y_vals[i] = silu_f32(g_vals[i]) * u_vals[i];
        } else {
          y_vals[i] = gelu_tanh_f32(g_vals[i]) * u_vals[i];
        }
      }
    } else if constexpr (kActKind == 1) {
      const uint4* x4 = reinterpret_cast<const uint4*>(x_or_packed + row * N + col);
      unpack_bf16x8(x4[0], g_vals);
      unpack_bf16x8(x4[1], g_vals + 8);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        y_vals[i] = gelu_tanh_f32(g_vals[i]);
      }
    } else {
      const uint4* g4 = reinterpret_cast<const uint4*>(x_or_packed + row * N + col);
      const uint4* u4 = reinterpret_cast<const uint4*>(up + row * N + col);
      float u_vals[16];
      unpack_bf16x8(g4[0], g_vals);
      unpack_bf16x8(g4[1], g_vals + 8);
      unpack_bf16x8(u4[0], u_vals);
      unpack_bf16x8(u4[1], u_vals + 8);
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        if constexpr (kActKind == 0) {
          y_vals[i] = silu_f32(g_vals[i]) * u_vals[i];
        } else {
          y_vals[i] = gelu_tanh_f32(g_vals[i]) * u_vals[i];
        }
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      y_vals[i] = 0.0f;
    }
  }

  if constexpr (kQuantMode == LASER_PRECISION_BF16) {
    if (live) {
      uint4* dst4 = reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(y_out) + row * N + col);
      dst4[0] = pack_bf16x8(y_vals);
      dst4[1] = pack_bf16x8(y_vals + 8);
    }
  } else if constexpr (kQuantMode == LASER_PRECISION_MXFP8) {
    // Requires N % 32 == 0 so chunks_per_row is even; (tid ^ 1) is in same row & same warp.
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      amax = fmaxf(amax, fabsf(y_vals[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    if (live) {
      const uint8_t e8m0 = encode_e8m0_ceil(amax);
      const float inv_scale = decode_e8m0_inv(e8m0);
      if ((chunk & 1) == 0 && scale_out != nullptr) {
        const int64_t num_k_blks = N >> 5;
        scale_out[sf_offset(row, chunk >> 1, num_k_blks, sf_layout)] = e8m0;
      }
      uint4* dst4 = reinterpret_cast<uint4*>(static_cast<__nv_fp8_e4m3*>(y_out) + row * N + col);
      dst4[0] = quantize_e4m3x16(y_vals, inv_scale);
    }
  } else {
    if (live) {
      uint8_t ue4m3 = 0u;
      const uint2 packed_fp4 = quantize_nvfp4x16(y_vals, inv_global_scale, ue4m3);
      if (scale_out != nullptr) {
        const int64_t num_k_blks = N >> 4;
        scale_out[sf_offset(row, chunk, num_k_blks, sf_layout)] = ue4m3;
      }
      uint2* dst2 = reinterpret_cast<uint2*>(static_cast<uint8_t*>(y_out) + row * (N >> 1) + (col >> 1));
      dst2[0] = packed_fp4;
    } else if (scale_out != nullptr && sf_layout == LASER_SF_SWIZZLED_128X4) {
      const int64_t padded_rows = ((M + 127) >> 7) << 7;
      const int64_t pr = tid / chunks_per_row;
      if (pr < padded_rows) {
        const int64_t pc = tid - pr * chunks_per_row;
        scale_out[sf_offset(pr, pc, chunks_per_row, sf_layout)] = 0u;
      }
    }
    if (blockIdx.x == gridDim.x - 1 && scale_out != nullptr && sf_layout == LASER_SF_SWIZZLED_128X4) {
      const int64_t padded_rows = ((M + 127) >> 7) << 7;
      const int64_t start_tid = static_cast<int64_t>(gridDim.x) * blockDim.x;
      const int64_t end_tid = padded_rows * chunks_per_row;
      for (int64_t ptid = start_tid + threadIdx.x; ptid < end_tid; ptid += blockDim.x) {
        const int64_t pr = ptid / chunks_per_row;
        const int64_t pc = ptid - pr * chunks_per_row;
        scale_out[sf_offset(pr, pc, chunks_per_row, sf_layout)] = 0u;
      }
    }
  }
  __syncthreads();
  pdl::pdl_trigger();
}

__global__ void fused_act_quant_generic_kernel(
    const __nv_bfloat16* __restrict__ x_or_packed,
    const __nv_bfloat16* __restrict__ up,
    void* __restrict__ y_out,
    uint8_t* __restrict__ scale_out,
    int64_t M,
    int64_t N,
    int act_kind,
    int packed_gate_up,
    int quant_mode,
    int sf_layout,
    float inv_global_scale) {
  pdl::pdl_wait();
  const int64_t row = blockIdx.x;
  if (row >= M) {
    pdl::pdl_trigger();
    return;
  }

  const __nv_bfloat16* g_ptr = packed_gate_up ? (x_or_packed + row * (2 * N)) : (x_or_packed + row * N);
  const __nv_bfloat16* u_ptr = packed_gate_up ? (x_or_packed + row * (2 * N) + N)
                                              : ((up != nullptr) ? (up + row * N) : nullptr);

  auto eval_col = [&](int64_t col) -> float {
    const float g = __bfloat162float(g_ptr[col]);
    if (act_kind == 0) {
      return silu_f32(g) * __bfloat162float(u_ptr[col]);
    } else if (act_kind == 1) {
      return gelu_tanh_f32(g);
    } else {
      return gelu_tanh_f32(g) * __bfloat162float(u_ptr[col]);
    }
  };

  if (quant_mode == LASER_PRECISION_BF16) {
    __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(y_out) + row * N;
    for (int64_t col = threadIdx.x; col < N; col += blockDim.x) {
      dst[col] = __float2bfloat16_rn(eval_col(col));
    }
  } else if (quant_mode == LASER_PRECISION_MXFP8) {
    __nv_fp8_e4m3* dst = static_cast<__nv_fp8_e4m3*>(y_out) + row * N;
    const int64_t num_k_blks = (N + 31) / 32;
    for (int64_t kb = threadIdx.x; kb < num_k_blks; kb += blockDim.x) {
      const int64_t base = kb * 32;
      float vals[32];
      float amax = 0.0f;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const int64_t col = base + j;
        const float v = (col < N) ? eval_col(col) : 0.0f;
        vals[j] = v;
        amax = fmaxf(amax, fabsf(v));
      }
      const uint8_t e8m0 = encode_e8m0_ceil(amax);
      const float inv_scale = decode_e8m0_inv(e8m0);
      if (scale_out != nullptr) {
        scale_out[sf_offset(row, kb, num_k_blks, sf_layout)] = e8m0;
      }
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const int64_t col = base + j;
        if (col < N) {
          dst[col] = __nv_fp8_e4m3(fminf(448.0f, fmaxf(-448.0f, vals[j] * inv_scale)));
        }
      }
    }
  } else {
    uint8_t* dst = static_cast<uint8_t*>(y_out) + row * ((N + 1) / 2);
    const int64_t num_k_blks = (N + 15) / 16;
    for (int64_t kb = threadIdx.x; kb < num_k_blks; kb += blockDim.x) {
      const int64_t base = kb * 16;
      float vals[16];
      float amax = 0.0f;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int64_t col = base + j;
        const float v = (col < N) ? eval_col(col) : 0.0f;
        vals[j] = v;
        amax = fmaxf(amax, fabsf(v));
      }
      const uint8_t ue4m3 = encode_ue4m3_ceil((amax * inv_global_scale) / 6.0f);
      const float fscale = decode_ue4m3(ue4m3);
      const float inv_total = (fscale > 0.0f) ? (inv_global_scale * __frcp_rn(fscale)) : 0.0f;
      if (scale_out != nullptr) {
        scale_out[sf_offset(row, kb, num_k_blks, sf_layout)] = ue4m3;
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int64_t col = base + 2 * j;
        if (col < N) {
          const float v0 = vals[2 * j] * inv_total;
          const float v1 = (col + 1 < N) ? (vals[2 * j + 1] * inv_total) : 0.0f;
          dst[col >> 1] = float2_to_fp4_e2m1x2_exact(v0, v1);
        }
      }
    }
    if (row == M - 1 && scale_out != nullptr && sf_layout == LASER_SF_SWIZZLED_128X4) {
      const int64_t padded_rows = ((M + 127) >> 7) << 7;
      for (int64_t pr = M; pr < padded_rows; ++pr) {
        for (int64_t kb = threadIdx.x; kb < num_k_blks; kb += blockDim.x) {
          scale_out[sf_offset(pr, kb, num_k_blks, sf_layout)] = 0u;
        }
      }
    }
  }
  __syncthreads();
  pdl::pdl_trigger();
}

// ============================================================================
// 4. Fused QKV Split + Optional Q/K RMSNorm + Rotate-Half RoPE -> BHSD Layout
// ============================================================================

template <int kPairsPerLane, bool kCosSinFullDim>
__global__ void fused_qkv_rope_split_vec_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ cos_table,
    const __nv_bfloat16* __restrict__ sin_table,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ qkv_bias,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int64_t B,
    int64_t S,
    int64_t Hq,
    int64_t Hkv,
    int64_t D,
    int cos_sin_is_batched,
    int layout_bhsd,
    int64_t kv_seq_offset,
    int64_t kv_stride,
    float eps) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps_per_block = blockDim.x >> 5;
  const int64_t warp_id = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;

  pdl::pdl_wait();

  const int64_t H_total = Hq + 2 * Hkv;
  const int64_t total_warps = B * S * H_total;
  if (warp_id < total_warps) {
    const int64_t token_idx = warp_id / H_total;
    const int64_t head_slot = warp_id - token_idx * H_total;
    const int64_t b = token_idx / S;
    const int64_t s = token_idx - b * S;
    const int64_t qkv_stride = H_total * D;
    const int64_t kv_pos = kv_seq_offset + s;

    if (head_slot >= Hq + Hkv) {
      const int64_t h = head_slot - Hq - Hkv;
      const int64_t head_off = (Hq + Hkv + h) * D;
      const __nv_bfloat16* src_v = qkv + token_idx * qkv_stride + head_off;
      __nv_bfloat16* dst_v = layout_bhsd
          ? (v_out + ((b * Hkv + h) * kv_stride + kv_pos) * D)
          : (v_out + ((b * kv_stride + kv_pos) * Hkv + h) * D);
      const int vec_iters = static_cast<int>(D >> 3);
      if (qkv_bias == nullptr) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src_v);
        uint4* dst4 = reinterpret_cast<uint4*>(dst_v);
        for (int i = lane; i < vec_iters; i += 32) {
          dst4[i] = src4[i];
        }
      } else {
        const __nv_bfloat162* src2 = reinterpret_cast<const __nv_bfloat162*>(src_v);
        const __nv_bfloat162* bias2 = reinterpret_cast<const __nv_bfloat162*>(qkv_bias + head_off);
        __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(dst_v);
        const int n2 = static_cast<int>(D >> 1);
        for (int i = lane; i < n2; i += 32) {
          const float2 fv = __bfloat1622float2(src2[i]);
          const float2 fb = __bfloat1622float2(__ldg(&bias2[i]));
          dst2[i] = __floats2bfloat162_rn(fv.x + fb.x, fv.y + fb.y);
        }
      }
    } else {
      const bool is_q = (head_slot < Hq);
  const int64_t h = is_q ? head_slot : (head_slot - Hq);
  const int64_t head_off = is_q ? (h * D) : ((Hq + h) * D);
  const __nv_bfloat16* src = qkv + token_idx * qkv_stride + head_off;
  const __nv_bfloat16* bias_qk = (qkv_bias != nullptr) ? (qkv_bias + head_off) : nullptr;
  __nv_bfloat16* dst = is_q
      ? (layout_bhsd ? (q_out + ((b * Hq + h) * S + s) * D)
                     : (q_out + ((b * S + s) * Hq + h) * D))
      : (layout_bhsd ? (k_out + ((b * Hkv + h) * kv_stride + kv_pos) * D)
                     : (k_out + ((b * kv_stride + kv_pos) * Hkv + h) * D));
  const __nv_bfloat16* norm_w = is_q ? q_norm_w : k_norm_w;

  const int64_t half = D >> 1;
  const int64_t cs_row = cos_sin_is_batched ? (b * S + s) : s;
  const int64_t cs_base = cs_row * (kCosSinFullDim ? D : half);
  const __nv_bfloat16* cos_row = cos_table + cs_base;
  const __nv_bfloat16* sin_row = sin_table + cs_base;

  // Each lane loads up to 2 pairs (when kPairsPerLane == 0, supports any even D <= 128)
  constexpr int kCap = (kPairsPerLane == 0) ? 2 : kPairsPerLane;
  float lo_vals[kCap];
  float hi_vals[kCap];
  float ssq = 0.0f;

  if constexpr (kPairsPerLane == 0) {
    lo_vals[0] = lo_vals[1] = 0.0f;
    hi_vals[0] = hi_vals[1] = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = lane + it * 32;
      if (idx < half) {
        float a = __bfloat162float(src[idx]);
        float b_val = __bfloat162float(src[half + idx]);
        if (bias_qk != nullptr) {
          a += __bfloat162float(__ldg(&bias_qk[idx]));
          b_val += __bfloat162float(__ldg(&bias_qk[half + idx]));
        }
        lo_vals[it] = a;
        hi_vals[it] = b_val;
        ssq += a * a + b_val * b_val;
      }
    }
  } else if constexpr (kPairsPerLane == 1) {
    float a = __bfloat162float(src[lane]);
    float b_val = __bfloat162float(src[half + lane]);
    if (bias_qk != nullptr) {
      a += __bfloat162float(__ldg(&bias_qk[lane]));
      b_val += __bfloat162float(__ldg(&bias_qk[half + lane]));
    }
    lo_vals[0] = a;
    hi_vals[0] = b_val;
    ssq = a * a + b_val * b_val;
  } else {
    constexpr int kVec2 = kPairsPerLane / 2;
    const __nv_bfloat162* src_lo2 = reinterpret_cast<const __nv_bfloat162*>(src + lane * kPairsPerLane);
    const __nv_bfloat162* src_hi2 = reinterpret_cast<const __nv_bfloat162*>(src + half + lane * kPairsPerLane);
    const __nv_bfloat162* b_lo2 = (bias_qk != nullptr) ? reinterpret_cast<const __nv_bfloat162*>(bias_qk + lane * kPairsPerLane) : nullptr;
    const __nv_bfloat162* b_hi2 = (bias_qk != nullptr) ? reinterpret_cast<const __nv_bfloat162*>(bias_qk + half + lane * kPairsPerLane) : nullptr;
#pragma unroll
    for (int j = 0; j < kVec2; ++j) {
      float2 f_lo = __bfloat1622float2(src_lo2[j]);
      float2 f_hi = __bfloat1622float2(src_hi2[j]);
      if (bias_qk != nullptr) {
        const float2 bl = __bfloat1622float2(__ldg(&b_lo2[j]));
        const float2 bh = __bfloat1622float2(__ldg(&b_hi2[j]));
        f_lo.x += bl.x;
        f_lo.y += bl.y;
        f_hi.x += bh.x;
        f_hi.y += bh.y;
      }
      lo_vals[2 * j] = f_lo.x;
      lo_vals[2 * j + 1] = f_lo.y;
      hi_vals[2 * j] = f_hi.x;
      hi_vals[2 * j + 1] = f_hi.y;
      ssq += f_lo.x * f_lo.x + f_lo.y * f_lo.y + f_hi.x * f_hi.x + f_hi.y * f_hi.y;
    }
  }

  float inv_rms = 1.0f;
  if (norm_w != nullptr) {
    ssq = warp_reduce_sum(ssq);
    inv_rms = rsqrtf(ssq / static_cast<float>(D) + eps);
  }

  if constexpr (kPairsPerLane == 0) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = lane + it * 32;
      if (idx < half) {
        float x_lo = lo_vals[it];
        float x_hi = hi_vals[it];
        if (norm_w != nullptr) {
          x_lo *= inv_rms * __bfloat162float(__ldg(&norm_w[idx]));
          x_hi *= inv_rms * __bfloat162float(__ldg(&norm_w[half + idx]));
        }
        const float c0 = __bfloat162float(__ldg(&cos_row[idx]));
        const float s0 = __bfloat162float(__ldg(&sin_row[idx]));
        const float c1 = kCosSinFullDim ? __bfloat162float(__ldg(&cos_row[half + idx])) : c0;
        const float s1 = kCosSinFullDim ? __bfloat162float(__ldg(&sin_row[half + idx])) : s0;
        dst[idx] = __float2bfloat16_rn(x_lo * c0 - x_hi * s0);
        dst[half + idx] = __float2bfloat16_rn(x_hi * c1 + x_lo * s1);
      }
    }
  } else if constexpr (kPairsPerLane == 1) {
    float x_lo = lo_vals[0];
    float x_hi = hi_vals[0];
    if (norm_w != nullptr) {
      x_lo *= inv_rms * __bfloat162float(__ldg(&norm_w[lane]));
      x_hi *= inv_rms * __bfloat162float(__ldg(&norm_w[half + lane]));
    }
    const float c0 = __bfloat162float(__ldg(&cos_row[lane]));
    const float s0 = __bfloat162float(__ldg(&sin_row[lane]));
    const float c1 = kCosSinFullDim ? __bfloat162float(__ldg(&cos_row[half + lane])) : c0;
    const float s1 = kCosSinFullDim ? __bfloat162float(__ldg(&sin_row[half + lane])) : s0;
    dst[lane] = __float2bfloat16_rn(x_lo * c0 - x_hi * s0);
    dst[half + lane] = __float2bfloat16_rn(x_hi * c1 + x_lo * s1);
  } else {
    constexpr int kVec2 = kPairsPerLane / 2;
    __nv_bfloat162* dst_lo2 = reinterpret_cast<__nv_bfloat162*>(dst + lane * kPairsPerLane);
    __nv_bfloat162* dst_hi2 = reinterpret_cast<__nv_bfloat162*>(dst + half + lane * kPairsPerLane);
#pragma unroll
    for (int j = 0; j < kVec2; ++j) {
      const int d_off = lane * kPairsPerLane + 2 * j;
      float lo0 = lo_vals[2 * j];
      float lo1 = lo_vals[2 * j + 1];
      float hi0 = hi_vals[2 * j];
      float hi1 = hi_vals[2 * j + 1];
      if (norm_w != nullptr) {
        const float2 w_lo = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(norm_w + d_off)));
        const float2 w_hi = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(norm_w + half + d_off)));
        lo0 *= inv_rms * w_lo.x;
        lo1 *= inv_rms * w_lo.y;
        hi0 *= inv_rms * w_hi.x;
        hi1 *= inv_rms * w_hi.y;
      }
      const float2 c_lo = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(cos_row + d_off)));
      const float2 s_lo = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(sin_row + d_off)));
      float2 c_hi = c_lo;
      float2 s_hi = s_lo;
      if constexpr (kCosSinFullDim) {
        c_hi = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(cos_row + half + d_off)));
        s_hi = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(sin_row + half + d_off)));
      }
      dst_lo2[j] = __floats2bfloat162_rn(lo0 * c_lo.x - hi0 * s_lo.x, lo1 * c_lo.y - hi1 * s_lo.y);
      dst_hi2[j] = __floats2bfloat162_rn(hi0 * c_hi.x + lo0 * s_hi.x, hi1 * c_hi.y + lo1 * s_hi.y);
    }
    }
    }
  }
  __syncthreads();
  pdl::pdl_trigger();
}

__global__ void fused_qkv_rope_split_generic_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ cos_table,
    const __nv_bfloat16* __restrict__ sin_table,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ qkv_bias,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int64_t B,
    int64_t S,
    int64_t Hq,
    int64_t Hkv,
    int64_t D,
    int64_t d_rot,
    int cos_sin_is_batched,
    int cos_sin_full_dim,
    int layout_bhsd,
    int64_t kv_seq_offset,
    int64_t kv_stride,
    float eps) {
  const int warp_in_block = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps_per_block = blockDim.x >> 5;
  const int64_t warp_id = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_in_block;

  pdl::pdl_wait();

  const int64_t H_total = Hq + 2 * Hkv;
  if (warp_id < B * S * H_total) {
    const int64_t token_idx = warp_id / H_total;
    const int64_t head_slot = warp_id - token_idx * H_total;
    const int64_t b = token_idx / S;
    const int64_t s = token_idx - b * S;
    const int64_t qkv_stride = H_total * D;
    const int64_t kv_pos = kv_seq_offset + s;

    if (head_slot >= Hq + Hkv) {
      const int64_t h = head_slot - Hq - Hkv;
      const int64_t head_off = (Hq + Hkv + h) * D;
      const __nv_bfloat16* src = qkv + token_idx * qkv_stride + head_off;
      const __nv_bfloat16* bias_v = (qkv_bias != nullptr) ? (qkv_bias + head_off) : nullptr;
      __nv_bfloat16* dst = layout_bhsd
          ? (v_out + ((b * Hkv + h) * kv_stride + kv_pos) * D)
          : (v_out + ((b * kv_stride + kv_pos) * Hkv + h) * D);
      for (int64_t d = lane; d < D; d += 32) {
        float v = __bfloat162float(src[d]);
        if (bias_v != nullptr) v += __bfloat162float(__ldg(&bias_v[d]));
        dst[d] = __float2bfloat16_rn(v);
      }
    } else {
      const bool is_q = (head_slot < Hq);
  const int64_t h = is_q ? head_slot : (head_slot - Hq);
  const int64_t head_off = is_q ? (h * D) : ((Hq + h) * D);
  const __nv_bfloat16* src = qkv + token_idx * qkv_stride + head_off;
  const __nv_bfloat16* bias_qk = (qkv_bias != nullptr) ? (qkv_bias + head_off) : nullptr;
  __nv_bfloat16* dst = is_q
      ? (layout_bhsd ? (q_out + ((b * Hq + h) * S + s) * D)
                     : (q_out + ((b * S + s) * Hq + h) * D))
      : (layout_bhsd ? (k_out + ((b * Hkv + h) * kv_stride + kv_pos) * D)
                     : (k_out + ((b * kv_stride + kv_pos) * Hkv + h) * D));
  const __nv_bfloat16* norm_w = is_q ? q_norm_w : k_norm_w;

  float inv_rms = 1.0f;
  if (norm_w != nullptr) {
    float ssq = 0.0f;
    for (int64_t d = lane; d < D; d += 32) {
      float v = __bfloat162float(src[d]);
      if (bias_qk != nullptr) v += __bfloat162float(__ldg(&bias_qk[d]));
      ssq += v * v;
    }
    ssq = warp_reduce_sum(ssq);
    inv_rms = rsqrtf(ssq / static_cast<float>(D) + eps);
  }

  const int64_t actual_rot = (d_rot > 0 && d_rot < D) ? d_rot : D;
  const int64_t half_rot = actual_rot >> 1;
  const int64_t cs_row = cos_sin_is_batched ? (b * S + s) : s;
  const int64_t cs_base = cs_row * (cos_sin_full_dim ? actual_rot : half_rot);
  const __nv_bfloat16* cos_row = cos_table + cs_base;
  const __nv_bfloat16* sin_row = sin_table + cs_base;

  for (int64_t d = lane; d < half_rot; d += 32) {
    float x_lo = __bfloat162float(src[d]);
    float x_hi = __bfloat162float(src[half_rot + d]);
    if (bias_qk != nullptr) {
      x_lo += __bfloat162float(__ldg(&bias_qk[d]));
      x_hi += __bfloat162float(__ldg(&bias_qk[half_rot + d]));
    }
    if (norm_w != nullptr) {
      x_lo *= inv_rms * __bfloat162float(__ldg(&norm_w[d]));
      x_hi *= inv_rms * __bfloat162float(__ldg(&norm_w[half_rot + d]));
    }
    const float c0 = __bfloat162float(__ldg(&cos_row[d]));
    const float s0 = __bfloat162float(__ldg(&sin_row[d]));
    const float c1 = cos_sin_full_dim ? __bfloat162float(__ldg(&cos_row[half_rot + d])) : c0;
    const float s1 = cos_sin_full_dim ? __bfloat162float(__ldg(&sin_row[half_rot + d])) : s0;
    dst[d] = __float2bfloat16_rn(x_lo * c0 - x_hi * s0);
    dst[half_rot + d] = __float2bfloat16_rn(x_hi * c1 + x_lo * s1);
  }
  for (int64_t d = actual_rot + lane; d < D; d += 32) {
    float v = __bfloat162float(src[d]);
    if (bias_qk != nullptr) v += __bfloat162float(__ldg(&bias_qk[d]));
    if (norm_w != nullptr) v *= inv_rms * __bfloat162float(__ldg(&norm_w[d]));
    dst[d] = __float2bfloat16_rn(v);
  }
    }
  }
  __syncthreads();
  pdl::pdl_trigger();
}

// ============================================================================
// Template Dispatch Helpers
// ============================================================================

template <bool kHasRes, bool kWriteResOut, bool kHasGamma, int kQuantMode, bool kHasAdaOrGate = false>
cudaError_t dispatch_rmsnorm_vec16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* residual,
    const __nv_bfloat16* gamma,
    __nv_bfloat16* residual_out,
    void* y_out,
    uint8_t* scale_out,
    int64_t M,
    int64_t K,
    int threads_per_row,
    int rows_per_block,
    float eps,
    int sf_layout,
    float inv_global_scale,
    bool enable_pdl,
    cudaStream_t stream,
    const __nv_bfloat16* res_gate,
    const __nv_bfloat16* ada_scale,
    const __nv_bfloat16* ada_shift,
    int ada_add_one,
    int ada_broadcast,
    int64_t seq_len,
    int64_t ada_stride = 0) {
  const int threads = threads_per_row * rows_per_block;
  const int blocks = static_cast<int>((M + rows_per_block - 1) / rows_per_block);
  const size_t smem = static_cast<size_t>(threads / 8) * sizeof(float);
  return pdl::launch(
      fused_residual_rmsnorm_quant_vec16_kernel<kHasRes, kWriteResOut, kHasGamma, kQuantMode, kHasAdaOrGate>,
      dim3(blocks),
      dim3(threads),
      smem,
      stream,
      enable_pdl,
      x,
      residual,
      gamma,
      residual_out,
      y_out,
      scale_out,
      M,
      K,
      threads_per_row,
      rows_per_block,
      eps,
      sf_layout,
      inv_global_scale,
      res_gate,
      ada_scale,
      ada_shift,
      ada_add_one,
      ada_broadcast,
      seq_len,
      ada_stride);
}

template <bool kHasRes, bool kWriteResOut, bool kHasGamma, bool kHasBeta, int kQuantMode, bool kHasAdaOrGate = false, bool kResF32 = false>
cudaError_t dispatch_layernorm_vec16(
    const __nv_bfloat16* x,
    const void* residual,
    const __nv_bfloat16* gamma,
    const __nv_bfloat16* beta,
    void* residual_out,
    void* y_out,
    uint8_t* scale_out,
    int64_t M,
    int64_t K,
    int threads_per_row,
    int rows_per_block,
    float eps,
    int sf_layout,
    float inv_global_scale,
    bool enable_pdl,
    cudaStream_t stream,
    const __nv_bfloat16* res_gate,
    const __nv_bfloat16* ada_scale,
    const __nv_bfloat16* ada_shift,
    int ada_add_one,
    int ada_broadcast,
    int64_t seq_len,
    int64_t ada_stride = 0) {
  const int threads = threads_per_row * rows_per_block;
  const int blocks = static_cast<int>((M + rows_per_block - 1) / rows_per_block);
  const size_t smem = static_cast<size_t>(2 * (threads / 8)) * sizeof(float);
  return pdl::launch(
      fused_layernorm_quant_vec16_kernel<kHasRes, kWriteResOut, kHasGamma, kHasBeta, kQuantMode, kHasAdaOrGate, kResF32>,
      dim3(blocks),
      dim3(threads),
      smem,
      stream,
      enable_pdl,
      x,
      residual,
      gamma,
      beta,
      residual_out,
      y_out,
      scale_out,
      M,
      K,
      threads_per_row,
      rows_per_block,
      eps,
      sf_layout,
      inv_global_scale,
      res_gate,
      ada_scale,
      ada_shift,
      ada_add_one,
      ada_broadcast,
      seq_len,
      ada_stride);
}

template <int kActKind, bool kPacked, int kQuantMode>
cudaError_t dispatch_act_vec16(
    const __nv_bfloat16* x_or_packed,
    const __nv_bfloat16* up,
    void* y_out,
    uint8_t* scale_out,
    int64_t M,
    int64_t N,
    int sf_layout,
    float inv_global_scale,
    bool enable_pdl,
    cudaStream_t stream) {
  const int64_t total_chunks = M * (N >> 4);
  const int threads = 256;
  const int blocks = static_cast<int>((total_chunks + threads - 1) / threads);
  return pdl::launch(
      fused_act_quant_vec16_kernel<kActKind, kPacked, kQuantMode>,
      dim3(blocks),
      dim3(threads),
      0,
      stream,
      enable_pdl,
      x_or_packed,
      up,
      y_out,
      scale_out,
      M,
      N,
      sf_layout,
      inv_global_scale);
}

}  // namespace

// ============================================================================
// Public C++ Launchers
// ============================================================================

cudaError_t launch_fused_residual_rmsnorm_quant_sm120(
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
    cudaStream_t stream,
    const void* res_gate,
    const void* ada_scale,
    const void* ada_shift,
    int ada_add_one,
    int ada_broadcast,
    int64_t seq_len,
    int res_is_f32,
    int x_is_f32,
    int64_t ada_stride) {
  if (M <= 0 || K <= 0 || x == nullptr || y_out == nullptr) {
    return (M == 0 || K == 0) ? cudaSuccess : cudaErrorInvalidValue;
  }
  if (quant_mode < LASER_PRECISION_BF16 || quant_mode > LASER_PRECISION_NVFP4) {
    return cudaErrorInvalidValue;
  }

  const float inv_gs = (global_scale > 0.0f) ? (1.0f / global_scale) : 1.0f;
  const bool has_res = (residual != nullptr);
  const bool write_res = (has_res && residual_out != nullptr);
  const bool has_gamma = (gamma != nullptr);
  const bool has_res_gate = (res_gate != nullptr);
  const bool has_ada_scale = (ada_scale != nullptr);
  const bool has_ada_shift = (ada_shift != nullptr);
  const bool has_ada_or_gate = (has_res_gate || has_ada_scale || has_ada_shift);

  const bool aligned =
      host_is_aligned_16(x) &&
      (!has_res || host_is_aligned_16(residual)) &&
      (!write_res || host_is_aligned_16(residual_out)) &&
      (!has_gamma || host_is_aligned_16(gamma)) &&
      (!has_res_gate || host_is_aligned_16(res_gate)) &&
      (!has_ada_scale || host_is_aligned_16(ada_scale)) &&
      (!has_ada_shift || host_is_aligned_16(ada_shift)) &&
      ((quant_mode == LASER_PRECISION_NVFP4) ? (reinterpret_cast<uintptr_t>(y_out) % 8 == 0)
                                             : host_is_aligned_16(y_out));

  if (!x_is_f32 && !res_is_f32 && aligned && (K % 128 == 0) && K >= 128 && K <= 4096) {
    const int threads_per_row = static_cast<int>(K / 16);
    int rows_per_block = 1;
    if (threads_per_row <= 16) {
      rows_per_block = 32 / threads_per_row;
    } else if (threads_per_row == 32 && M >= 16) {
      rows_per_block = 4;
    } else if (threads_per_row == 64 && M >= 16) {
      rows_per_block = 2;
    }

    const auto* xp = static_cast<const __nv_bfloat16*>(x);
    const auto* rp = static_cast<const __nv_bfloat16*>(residual);
    const auto* gp = static_cast<const __nv_bfloat16*>(gamma);
    const auto* rgp = static_cast<const __nv_bfloat16*>(res_gate);
    const auto* asp = static_cast<const __nv_bfloat16*>(ada_scale);
    const auto* ashp = static_cast<const __nv_bfloat16*>(ada_shift);
    auto* rop = static_cast<__nv_bfloat16*>(residual_out);
    auto* sop = static_cast<uint8_t*>(scale_out);
    const bool pdl = (enable_pdl != 0);

    auto run_ada = [&](auto hr, auto wr, auto hg, auto qm) {
      if (has_ada_or_gate) {
        return dispatch_rmsnorm_vec16<hr, wr, hg, qm, true>(
            xp, rp, gp, rop, y_out, sop, M, K, threads_per_row, rows_per_block,
            eps, sf_layout, inv_gs, pdl, stream,
            rgp, asp, ashp, ada_add_one, ada_broadcast, seq_len, ada_stride);
      } else {
        return dispatch_rmsnorm_vec16<hr, wr, hg, qm, false>(
            xp, rp, gp, rop, y_out, sop, M, K, threads_per_row, rows_per_block,
            eps, sf_layout, inv_gs, pdl, stream,
            nullptr, nullptr, nullptr, 1, 0, 0);
      }
    };
    auto run_gamma = [&](auto hr, auto wr, auto qm) {
      if (has_gamma) return run_ada(hr, wr, std::true_type{}, qm);
      return run_ada(hr, wr, std::false_type{}, qm);
    };
    auto run_res = [&](auto qm) {
      if (has_res) {
        if (write_res) return run_gamma(std::true_type{}, std::true_type{}, qm);
        return run_gamma(std::true_type{}, std::false_type{}, qm);
      }
      return run_gamma(std::false_type{}, std::false_type{}, qm);
    };

    if (quant_mode == LASER_PRECISION_BF16) {
      return run_res(std::integral_constant<int, LASER_PRECISION_BF16>{});
    } else if (quant_mode == LASER_PRECISION_MXFP8) {
      return run_res(std::integral_constant<int, LASER_PRECISION_MXFP8>{});
    } else {
      return run_res(std::integral_constant<int, LASER_PRECISION_NVFP4>{});
    }
  }

  return pdl::launch(
      fused_residual_rmsnorm_quant_generic_kernel,
      dim3(static_cast<unsigned>(M)),
      dim3(256),
      0,
      stream,
      enable_pdl != 0,
      x,
      residual,
      static_cast<const __nv_bfloat16*>(gamma),
      residual_out,
      y_out,
      static_cast<uint8_t*>(scale_out),
      M,
      K,
      eps,
      quant_mode,
      sf_layout,
      inv_gs,
      static_cast<const __nv_bfloat16*>(res_gate),
      static_cast<const __nv_bfloat16*>(ada_scale),
      static_cast<const __nv_bfloat16*>(ada_shift),
      ada_add_one,
      ada_broadcast,
      seq_len,
      res_is_f32,
      x_is_f32,
      ada_stride);
}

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
    float eps,
    int quant_mode,
    int sf_layout,
    float global_scale,
    int enable_pdl,
    cudaStream_t stream,
    const void* res_gate,
    const void* ada_scale,
    const void* ada_shift,
    int ada_add_one,
    int ada_broadcast,
    int64_t seq_len,
    int res_is_f32,
    int x_is_f32,
    int64_t ada_stride) {
  if (M <= 0 || K <= 0 || x == nullptr || y_out == nullptr) {
    return (M == 0 || K == 0) ? cudaSuccess : cudaErrorInvalidValue;
  }
  if (quant_mode < LASER_PRECISION_BF16 || quant_mode > LASER_PRECISION_NVFP4) {
    return cudaErrorInvalidValue;
  }

  const float inv_gs = (global_scale > 0.0f) ? (1.0f / global_scale) : 1.0f;
  const bool has_res = (residual != nullptr);
  const bool write_res = (has_res && residual_out != nullptr);
  const bool has_gamma = (gamma != nullptr);
  const bool has_beta = (beta != nullptr);
  const bool has_res_gate = (res_gate != nullptr);
  const bool has_ada_scale = (ada_scale != nullptr);
  const bool has_ada_shift = (ada_shift != nullptr);
  const bool has_ada_or_gate = (has_res_gate || has_ada_scale || has_ada_shift);

  const bool aligned =
      host_is_aligned_16(x) &&
      (!has_res || host_is_aligned_16(residual)) &&
      (!write_res || host_is_aligned_16(residual_out)) &&
      (!has_gamma || host_is_aligned_16(gamma)) &&
      (!has_beta || host_is_aligned_16(beta)) &&
      (!has_res_gate || host_is_aligned_16(res_gate)) &&
      (!has_ada_scale || host_is_aligned_16(ada_scale)) &&
      (!has_ada_shift || host_is_aligned_16(ada_shift)) &&
      ((quant_mode == LASER_PRECISION_NVFP4) ? (reinterpret_cast<uintptr_t>(y_out) % 8 == 0)
                                             : host_is_aligned_16(y_out));

  if (!x_is_f32 && aligned && (K % 128 == 0) && K >= 128 && K <= 4096) {
    const int threads_per_row = static_cast<int>(K / 16);
    int rows_per_block = 1;
    if (threads_per_row <= 16) {
      rows_per_block = 32 / threads_per_row;
    } else if (threads_per_row == 32 && M >= 16) {
      rows_per_block = 4;
    } else if (threads_per_row == 64 && M >= 16) {
      rows_per_block = 2;
    }

    const auto* xp = static_cast<const __nv_bfloat16*>(x);
    const auto* gp = static_cast<const __nv_bfloat16*>(gamma);
    const auto* bp = static_cast<const __nv_bfloat16*>(beta);
    const auto* rgp = static_cast<const __nv_bfloat16*>(res_gate);
    const auto* asp = static_cast<const __nv_bfloat16*>(ada_scale);
    const auto* ashp = static_cast<const __nv_bfloat16*>(ada_shift);
    auto* sop = static_cast<uint8_t*>(scale_out);
    const bool pdl = (enable_pdl != 0);
    const bool res_f32 = (res_is_f32 != 0);

    auto run_ada = [&](auto hr, auto wr, auto hg, auto hb, auto qm) {
      if constexpr (decltype(hr)::value) {
        if (res_f32) {
          if (has_ada_or_gate) {
            return dispatch_layernorm_vec16<hr, wr, hg, hb, qm, true, true>(
                xp, residual, gp, bp, residual_out, y_out, sop, M, K, threads_per_row, rows_per_block,
                eps, sf_layout, inv_gs, pdl, stream,
                rgp, asp, ashp, ada_add_one, ada_broadcast, seq_len, ada_stride);
          } else {
            return dispatch_layernorm_vec16<hr, wr, hg, hb, qm, false, true>(
                xp, residual, gp, bp, residual_out, y_out, sop, M, K, threads_per_row, rows_per_block,
                eps, sf_layout, inv_gs, pdl, stream,
                nullptr, nullptr, nullptr, 1, 0, 0);
          }
        }
      }
      if (has_ada_or_gate) {
        return dispatch_layernorm_vec16<hr, wr, hg, hb, qm, true, false>(
            xp, residual, gp, bp, residual_out, y_out, sop, M, K, threads_per_row, rows_per_block,
            eps, sf_layout, inv_gs, pdl, stream,
            rgp, asp, ashp, ada_add_one, ada_broadcast, seq_len, ada_stride);
      } else {
        return dispatch_layernorm_vec16<hr, wr, hg, hb, qm, false, false>(
            xp, residual, gp, bp, residual_out, y_out, sop, M, K, threads_per_row, rows_per_block,
            eps, sf_layout, inv_gs, pdl, stream,
            nullptr, nullptr, nullptr, 1, 0, 0);
      }
    };
    auto run_affine = [&](auto hr, auto wr, auto qm) {
      if (has_gamma && has_beta) return run_ada(hr, wr, std::true_type{}, std::true_type{}, qm);
      if (has_gamma) return run_ada(hr, wr, std::true_type{}, std::false_type{}, qm);
      if (has_beta) return run_ada(hr, wr, std::false_type{}, std::true_type{}, qm);
      return run_ada(hr, wr, std::false_type{}, std::false_type{}, qm);
    };
    auto run_res = [&](auto qm) {
      if (has_res) {
        if (write_res) return run_affine(std::true_type{}, std::true_type{}, qm);
        return run_affine(std::true_type{}, std::false_type{}, qm);
      }
      return run_affine(std::false_type{}, std::false_type{}, qm);
    };

    if (quant_mode == LASER_PRECISION_BF16) {
      return run_res(std::integral_constant<int, LASER_PRECISION_BF16>{});
    } else if (quant_mode == LASER_PRECISION_MXFP8) {
      return run_res(std::integral_constant<int, LASER_PRECISION_MXFP8>{});
    } else {
      return run_res(std::integral_constant<int, LASER_PRECISION_NVFP4>{});
    }
  }

  return pdl::launch(
      fused_layernorm_quant_generic_kernel,
      dim3(static_cast<unsigned>(M)),
      dim3(256),
      0,
      stream,
      enable_pdl != 0,
      x,
      residual,
      static_cast<const __nv_bfloat16*>(gamma),
      static_cast<const __nv_bfloat16*>(beta),
      residual_out,
      y_out,
      static_cast<uint8_t*>(scale_out),
      M,
      K,
      eps,
      quant_mode,
      sf_layout,
      inv_gs,
      static_cast<const __nv_bfloat16*>(res_gate),
      static_cast<const __nv_bfloat16*>(ada_scale),
      static_cast<const __nv_bfloat16*>(ada_shift),
      ada_add_one,
      ada_broadcast,
      seq_len,
      res_is_f32,
      x_is_f32,
      ada_stride);
}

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
    float eps,
    int is_layernorm,
    int ada_add_one,
    int ada_broadcast,
    int64_t seq_len,
    int quant_mode,
    int sf_layout,
    float global_scale,
    int enable_pdl,
    cudaStream_t stream,
    int res_is_f32,
    int x_is_f32,
    int64_t ada_stride) {
  if (is_layernorm) {
    return launch_fused_layernorm_quant_sm120(
        x, residual, gamma, beta, residual_out, y_out, scale_out, M, K, eps,
        quant_mode, sf_layout, global_scale, enable_pdl, stream,
        res_gate, ada_scale, ada_shift, ada_add_one, ada_broadcast, seq_len,
        res_is_f32, x_is_f32, ada_stride);
  }
  return launch_fused_residual_rmsnorm_quant_sm120(
      x, residual, gamma, residual_out, y_out, scale_out, M, K, eps,
      quant_mode, sf_layout, global_scale, enable_pdl, stream,
      res_gate, ada_scale, ada_shift, ada_add_one, ada_broadcast, seq_len,
      res_is_f32, x_is_f32, ada_stride);
}

cudaError_t launch_fused_silu_mul_quant_sm120(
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
    cudaStream_t stream) {
  if (M <= 0 || N <= 0 || gate_or_packed == nullptr || y_out == nullptr) {
    return (M == 0 || N == 0) ? cudaSuccess : cudaErrorInvalidValue;
  }
  if (quant_mode < LASER_PRECISION_BF16 || quant_mode > LASER_PRECISION_NVFP4) {
    return cudaErrorInvalidValue;
  }

  const float inv_gs = (global_scale > 0.0f) ? (1.0f / global_scale) : 1.0f;
  const bool packed = (up == nullptr);
  const bool div_ok = (quant_mode == LASER_PRECISION_MXFP8) ? (N % 32 == 0) : (N % 16 == 0);
  const bool aligned =
      host_is_aligned_16(gate_or_packed) &&
      (packed || host_is_aligned_16(up)) &&
      ((quant_mode == LASER_PRECISION_NVFP4) ? (reinterpret_cast<uintptr_t>(y_out) % 8 == 0)
                                             : host_is_aligned_16(y_out));

  if (aligned && div_ok) {
    const auto* xp = static_cast<const __nv_bfloat16*>(gate_or_packed);
    const auto* up_p = static_cast<const __nv_bfloat16*>(up);
    auto* sop = static_cast<uint8_t*>(scale_out);
    const bool pdl = (enable_pdl != 0);

    if (packed) {
      if (quant_mode == LASER_PRECISION_BF16) {
        return dispatch_act_vec16<0, true, LASER_PRECISION_BF16>(
            xp, up_p, y_out, sop, M, N, sf_layout, inv_gs, pdl, stream);
      } else if (quant_mode == LASER_PRECISION_MXFP8) {
        return dispatch_act_vec16<0, true, LASER_PRECISION_MXFP8>(
            xp, up_p, y_out, sop, M, N, sf_layout, inv_gs, pdl, stream);
      } else {
        return dispatch_act_vec16<0, true, LASER_PRECISION_NVFP4>(
            xp, up_p, y_out, sop, M, N, sf_layout, inv_gs, pdl, stream);
      }
    } else {
      if (quant_mode == LASER_PRECISION_BF16) {
        return dispatch_act_vec16<0, false, LASER_PRECISION_BF16>(
            xp, up_p, y_out, sop, M, N, sf_layout, inv_gs, pdl, stream);
      } else if (quant_mode == LASER_PRECISION_MXFP8) {
        return dispatch_act_vec16<0, false, LASER_PRECISION_MXFP8>(
            xp, up_p, y_out, sop, M, N, sf_layout, inv_gs, pdl, stream);
      } else {
        return dispatch_act_vec16<0, false, LASER_PRECISION_NVFP4>(
            xp, up_p, y_out, sop, M, N, sf_layout, inv_gs, pdl, stream);
      }
    }
  }

  return pdl::launch(
      fused_act_quant_generic_kernel,
      dim3(static_cast<unsigned>(M)),
      dim3(256),
      0,
      stream,
      enable_pdl != 0,
      static_cast<const __nv_bfloat16*>(gate_or_packed),
      static_cast<const __nv_bfloat16*>(up),
      y_out,
      static_cast<uint8_t*>(scale_out),
      M,
      N,
      0,
      packed ? 1 : 0,
      quant_mode,
      sf_layout,
      inv_gs);
}

cudaError_t launch_fused_gelu_quant_sm120(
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
    cudaStream_t stream) {
  if (M <= 0 || N <= 0 || x_or_packed == nullptr || y_out == nullptr) {
    return (M == 0 || N == 0) ? cudaSuccess : cudaErrorInvalidValue;
  }
  if (quant_mode < LASER_PRECISION_BF16 || quant_mode > LASER_PRECISION_NVFP4) {
    return cudaErrorInvalidValue;
  }

  const float inv_gs = (global_scale > 0.0f) ? (1.0f / global_scale) : 1.0f;
  const bool split_geglu = (up != nullptr);
  const bool packed_geglu = (up == nullptr && is_geglu != 0);
  const int act_kind = (split_geglu || packed_geglu) ? 2 : 1;

  const bool div_ok = (quant_mode == LASER_PRECISION_MXFP8) ? (N % 32 == 0) : (N % 16 == 0);
  const bool aligned =
      host_is_aligned_16(x_or_packed) &&
      (!split_geglu || host_is_aligned_16(up)) &&
      ((quant_mode == LASER_PRECISION_NVFP4) ? (reinterpret_cast<uintptr_t>(y_out) % 8 == 0)
                                             : host_is_aligned_16(y_out));

  if (aligned && div_ok) {
    const auto* xp = static_cast<const __nv_bfloat16*>(x_or_packed);
    const auto* up_p = static_cast<const __nv_bfloat16*>(up);
    auto* sop = static_cast<uint8_t*>(scale_out);
    const bool pdl = (enable_pdl != 0);

    if (act_kind == 1) {
      if (quant_mode == LASER_PRECISION_BF16) {
        return dispatch_act_vec16<1, false, LASER_PRECISION_BF16>(
            xp, up_p, y_out, sop, M, N, sf_layout, inv_gs, pdl, stream);
      } else if (quant_mode == LASER_PRECISION_MXFP8) {
        return dispatch_act_vec16<1, false, LASER_PRECISION_MXFP8>(
            xp, up_p, y_out, sop, M, N, sf_layout, inv_gs, pdl, stream);
      } else {
        return dispatch_act_vec16<1, false, LASER_PRECISION_NVFP4>(
            xp, up_p, y_out, sop, M, N, sf_layout, inv_gs, pdl, stream);
      }
    } else if (packed_geglu) {
      if (quant_mode == LASER_PRECISION_BF16) {
        return dispatch_act_vec16<2, true, LASER_PRECISION_BF16>(
            xp, up_p, y_out, sop, M, N, sf_layout, inv_gs, pdl, stream);
      } else if (quant_mode == LASER_PRECISION_MXFP8) {
        return dispatch_act_vec16<2, true, LASER_PRECISION_MXFP8>(
            xp, up_p, y_out, sop, M, N, sf_layout, inv_gs, pdl, stream);
      } else {
        return dispatch_act_vec16<2, true, LASER_PRECISION_NVFP4>(
            xp, up_p, y_out, sop, M, N, sf_layout, inv_gs, pdl, stream);
      }
    } else {
      if (quant_mode == LASER_PRECISION_BF16) {
        return dispatch_act_vec16<2, false, LASER_PRECISION_BF16>(
            xp, up_p, y_out, sop, M, N, sf_layout, inv_gs, pdl, stream);
      } else if (quant_mode == LASER_PRECISION_MXFP8) {
        return dispatch_act_vec16<2, false, LASER_PRECISION_MXFP8>(
            xp, up_p, y_out, sop, M, N, sf_layout, inv_gs, pdl, stream);
      } else {
        return dispatch_act_vec16<2, false, LASER_PRECISION_NVFP4>(
            xp, up_p, y_out, sop, M, N, sf_layout, inv_gs, pdl, stream);
      }
    }
  }

  return pdl::launch(
      fused_act_quant_generic_kernel,
      dim3(static_cast<unsigned>(M)),
      dim3(256),
      0,
      stream,
      enable_pdl != 0,
      static_cast<const __nv_bfloat16*>(x_or_packed),
      static_cast<const __nv_bfloat16*>(up),
      y_out,
      static_cast<uint8_t*>(scale_out),
      M,
      N,
      act_kind,
      packed_geglu ? 1 : 0,
      quant_mode,
      sf_layout,
      inv_gs);
}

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
    int cos_sin_is_batched,
    int cos_sin_full_dim,
    float eps,
    int enable_pdl,
    cudaStream_t stream,
    int64_t d_rot,
    const void* qkv_bias,
    int layout_bhsd,
    int64_t kv_seq_offset,
    int64_t kv_seq_stride) {
  if (B <= 0 || S <= 0 || Hq <= 0 || Hkv <= 0 || D <= 0 || (D & 1) != 0) {
    return (B == 0 || S == 0) ? cudaSuccess : cudaErrorInvalidValue;
  }
  if (qkv == nullptr || cos_table == nullptr || sin_table == nullptr ||
      q_out == nullptr || k_out == nullptr || v_out == nullptr) {
    return cudaErrorInvalidValue;
  }
  const int64_t actual_rot = (d_rot > 0 && d_rot < D) ? d_rot : D;
  if ((actual_rot & 1) != 0) {
    return cudaErrorInvalidValue;
  }
  const int64_t kv_stride = (kv_seq_stride > 0) ? kv_seq_stride : (kv_seq_offset + S);

  const int64_t total_warps = B * S * (Hq + 2 * Hkv);
  const int warps_per_block = 4;  // 128 threads
  const int blocks = static_cast<int>((total_warps + warps_per_block - 1) / warps_per_block);

  const bool aligned_16 =
      host_is_aligned_16(qkv) && host_is_aligned_16(v_out);
  const bool aligned_4 =
      host_is_aligned_4(qkv) && host_is_aligned_4(cos_table) && host_is_aligned_4(sin_table) &&
      host_is_aligned_4(q_out) && host_is_aligned_4(k_out) &&
      (q_norm_w == nullptr || host_is_aligned_4(q_norm_w)) &&
      (k_norm_w == nullptr || host_is_aligned_4(k_norm_w)) &&
      (qkv_bias == nullptr || host_is_aligned_4(qkv_bias));

  const auto* qkv_p = static_cast<const __nv_bfloat16*>(qkv);
  const auto* cos_p = static_cast<const __nv_bfloat16*>(cos_table);
  const auto* sin_p = static_cast<const __nv_bfloat16*>(sin_table);
  const auto* qnw_p = static_cast<const __nv_bfloat16*>(q_norm_w);
  const auto* knw_p = static_cast<const __nv_bfloat16*>(k_norm_w);
  const auto* bias_p = static_cast<const __nv_bfloat16*>(qkv_bias);
  auto* qo_p = static_cast<__nv_bfloat16*>(q_out);
  auto* ko_p = static_cast<__nv_bfloat16*>(k_out);
  auto* vo_p = static_cast<__nv_bfloat16*>(v_out);
  const bool pdl = (enable_pdl != 0);

  if (aligned_16 && aligned_4 && actual_rot == D &&
      (D == 48 || D == 64 || D == 80 || D == 128 || D == 256)) {
    auto launch_vec = [&](auto pairs_tag) {
      constexpr int kPairs = decltype(pairs_tag)::value;
      if (cos_sin_full_dim != 0) {
        return pdl::launch(
            fused_qkv_rope_split_vec_kernel<kPairs, true>,
            dim3(blocks),
            dim3(warps_per_block * 32),
            0,
            stream,
            pdl,
            qkv_p,
            cos_p,
            sin_p,
            qnw_p,
            knw_p,
            bias_p,
            qo_p,
            ko_p,
            vo_p,
            B,
            S,
            Hq,
            Hkv,
            D,
            cos_sin_is_batched,
            layout_bhsd,
            kv_seq_offset,
            kv_stride,
            eps);
      } else {
        return pdl::launch(
            fused_qkv_rope_split_vec_kernel<kPairs, false>,
            dim3(blocks),
            dim3(warps_per_block * 32),
            0,
            stream,
            pdl,
            qkv_p,
            cos_p,
            sin_p,
            qnw_p,
            knw_p,
            bias_p,
            qo_p,
            ko_p,
            vo_p,
            B,
            S,
            Hq,
            Hkv,
            D,
            cos_sin_is_batched,
            layout_bhsd,
            kv_seq_offset,
            kv_stride,
            eps);
      }
    };
    if (D == 64) return launch_vec(std::integral_constant<int, 1>{});
    if (D == 128) return launch_vec(std::integral_constant<int, 2>{});
    if (D == 256) return launch_vec(std::integral_constant<int, 4>{});
    return launch_vec(std::integral_constant<int, 0>{});
  }

  return pdl::launch(
      fused_qkv_rope_split_generic_kernel,
      dim3(blocks),
      dim3(warps_per_block * 32),
      0,
      stream,
      pdl,
      qkv_p,
      cos_p,
      sin_p,
      qnw_p,
      knw_p,
      bias_p,
      qo_p,
      ko_p,
      vo_p,
      B,
      S,
      Hq,
      Hkv,
      D,
      actual_rot,
      cos_sin_is_batched,
      cos_sin_full_dim,
      layout_bhsd,
      kv_seq_offset,
      kv_stride,
      eps);
}

}  // namespace laser_hal

// ============================================================================
// C ABI Wrappers
// ============================================================================

extern "C" {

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
    void* stream) {
  return static_cast<int>(laser_hal::launch_fused_residual_rmsnorm_quant_sm120(
      x, residual, gamma, residual_out, y_out, scale_out, M, K, eps, quant_mode,
      sf_layout, global_scale, enable_pdl, static_cast<cudaStream_t>(stream)));
}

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
    void* stream) {
  return static_cast<int>(laser_hal::launch_fused_layernorm_quant_sm120(
      x, residual, gamma, beta, residual_out, y_out, scale_out, M, K, eps,
      quant_mode, sf_layout, global_scale, enable_pdl, static_cast<cudaStream_t>(stream)));
}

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
    void* stream) {
  return static_cast<int>(laser_hal::launch_fused_silu_mul_quant_sm120(
      gate_or_packed, up, y_out, scale_out, M, N, quant_mode, sf_layout,
      global_scale, enable_pdl, static_cast<cudaStream_t>(stream)));
}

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
    void* stream) {
  return static_cast<int>(laser_hal::launch_fused_gelu_quant_sm120(
      x_or_packed, up, y_out, scale_out, M, N, is_geglu, quant_mode, sf_layout,
      global_scale, enable_pdl, static_cast<cudaStream_t>(stream)));
}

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
    void* stream) {
  return static_cast<int>(laser_hal::launch_fused_qkv_rope_split_sm120(
      qkv, cos_table, sin_table, q_norm_w, k_norm_w, q_out, k_out, v_out,
      B, S, Hq, Hkv, D, cos_sin_is_batched, cos_sin_full_dim, eps, enable_pdl,
      static_cast<cudaStream_t>(stream)));
}

}  // extern "C"
