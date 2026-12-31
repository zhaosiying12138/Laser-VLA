// SPDX-License-Identifier: Apache-2.0
// ATTRIBUTION: source_repo=https://github.com/LiangSu8899/FlashRT.git commit=a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004 file=csrc/kernels/silu_mul_to_nvfp4_swizzled.cu;csrc/quantize/gelu_mul_quant_nvfp4_swizzled.cu;csrc/kernels/fp4_swiglu_compact_sm120.cu;csrc/kernels/ada_norm_periodic_style.cu;csrc/gemm/fp4/nvfp4_skinny_common.cuh symbol=silu_mul_to_nvfp4_swizzled_kernel;gelu_mul_quant_nvfp4_kernel;swiglu_even_col_compact_v2_kernel;ada_rms_norm_style_kernel;e2m1x4 license=Apache-2.0
// ATTRIBUTION: source_repo=https://github.com/X-Square-Robot/xinfer.git commit=e516c5ea7ed9f7c2ffe284034223de67c0d307ca file=xinfer/ops/backends/cuda/src/norm/double_adarmsnorm.cu;xinfer/ops/backends/cuda/src/denoise_output/denoise_output_euler_kernel.cu symbol=DoubleAdaRMSNormBf16H1024Kernel;denoise_output::Launch;tail_kernel license=Apache-2.0

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "laser_curated_sm120.h"
#include "laser_pdl_helper.cuh"

namespace laser_hal {
namespace curated_epilogue {
namespace {

// ============================================================================
// Device Numeric, Scale-Layout, and PTX Quantization Helpers
// ============================================================================

__device__ __forceinline__ int64_t sf_linear_idx(int64_t row, int64_t k_blk, int64_t num_k_blks) {
  return row * num_k_blks + k_blk;
}

__device__ __forceinline__ int64_t sf_swizzled_128x4_idx(int64_t row, int64_t k_blk, int64_t num_k_blks) {
  const int64_t num_k_tiles = (num_k_blks + 3) >> 2;
  const int64_t tile_m = row >> 7;
  const int64_t tile_k = k_blk >> 2;
  const int64_t m_inner = row & 31;
  const int64_t m_quad = (row >> 5) & 3;
  const int64_t k_inner = k_blk & 3;
  return (tile_m * num_k_tiles + tile_k) * 512 + (m_inner * 16 + m_quad * 4 + k_inner);
}

__device__ __forceinline__ int64_t sf_offset(int64_t row, int64_t k_blk, int64_t num_k_blks, int sf_layout) {
  return (sf_layout == LASER_SF_SWIZZLED_128X4)
             ? sf_swizzled_128x4_idx(row, k_blk, num_k_blks)
             : sf_linear_idx(row, k_blk, num_k_blks);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float rbf(float x) {
  return __bfloat162float(__float2bfloat16(x));
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float tanh_gelu_f32(float x) {
  float th;
  asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(x * fmaf(0.035677408f, x * x, 0.79788456f)));
  return 0.5f * fmaf(x, th, x);
}

__device__ __forceinline__ uint16_t e2m1x4_ptx(float v0, float v1, float v2, float v3) {
  const __nv_fp4x2_storage_t b0 = __nv_cvt_float2_to_fp4x2(make_float2(v0, v1), __NV_E2M1, cudaRoundNearest);
  const __nv_fp4x2_storage_t b1 = __nv_cvt_float2_to_fp4x2(make_float2(v2, v3), __NV_E2M1, cudaRoundNearest);
  return static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
}

__device__ __forceinline__ uint32_t e4m3x4_ptx(float a, float b, float c, float d) {
  const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint8_t encode_ue4m3_ceil(float v) {
  if (v <= 0.0f) return 0;
  if (v > 240.0f) return 0xFE;
  const uint32_t bits = __float_as_uint(v);
  const int float_exp = static_cast<int>((bits >> 23) & 0xFF) - 127;
  const uint32_t frac = bits & 0x7FFFFFu;
  int ue_exp = float_exp + 7;
  if (ue_exp <= 0) {
    int m = static_cast<int>(ceilf(v * 512.0f));
    if (m > 7) return static_cast<uint8_t>(1 << 3);
    if (m < 1) m = 1;
    return static_cast<uint8_t>(m);
  }
  if (ue_exp >= 15) return 0xFE;
  int m = static_cast<int>(frac >> 20);
  if (frac & 0xFFFFFu) ++m;
  if (m >= 8) {
    m = 0;
    ++ue_exp;
  }
  if (ue_exp >= 15) return 0xFE;
  return static_cast<uint8_t>((ue_exp << 3) | m);
}

__device__ __forceinline__ float decode_ue4m3(uint8_t v) {
  const int e = (v >> 3) & 0xF;
  const int m = v & 0x7;
  if (e == 0) return ldexpf(static_cast<float>(m) * 0.125f, -6);
  return ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
}

__device__ __forceinline__ uint8_t encode_e8m0_ceil(float amax) {
  if (amax <= 0.0f) return 127;
  float target = amax / 448.0f;
  if (target < 1.17549435e-38f) target = 1.17549435e-38f;
  const uint32_t bits = __float_as_uint(target);
  uint32_t exp_b = (bits >> 23) & 0xffu;
  if ((bits & 0x7fffffu) != 0 && exp_b < 254u) exp_b += 1u;
  if (exp_b > 254u) exp_b = 254u;
  return static_cast<uint8_t>(exp_b);
}

__device__ __forceinline__ float decode_e8m0(uint8_t s) {
  return exp2f(static_cast<float>(static_cast<int>(s) - 127));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float block_sum(float v, float* red) {
  v = warp_sum(v);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nw = blockDim.x >> 5;
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float s = (lane < nw) ? red[lane] : 0.0f;
  if (warp == 0) s = warp_sum(s);
  if (threadIdx.x == 0) red[0] = s;
  __syncthreads();
  return red[0];
}

// ============================================================================
// 1. Fused GeGLU / GELU & SwiGLU + Direct BF16 / MXFP8 / NVFP4 Quantization
// ============================================================================

template <int ACT_KIND, int QUANT_MODE>
__global__ void __launch_bounds__(256) fused_glu_quant_chunked_kernel(
    const __nv_bfloat16* __restrict__ gate_or_packed,
    const __nv_bfloat16* __restrict__ up,
    const float* __restrict__ clip_cap,
    void* __restrict__ out_ptr,
    uint8_t* __restrict__ sf_out,
    int64_t M,
    int64_t N,
    int is_glu,
    int sf_layout,
    float inv_gs) {
  // ACT_KIND: 0=SiLU*up, 1=GELU/GeGLU
  // 256 threads/CTA, 8 elements/thread -> CHUNK = 2048 columns per CTA
  constexpr int kChunk = 2048;
  pdl_wait();

  const int64_t row = blockIdx.x;
  const int64_t c0 = static_cast<int64_t>(blockIdx.y) * kChunk + static_cast<int64_t>(threadIdx.x) * 8;
  const int lane = threadIdx.x & 31;
  const bool in_range = (row < M && c0 < N && (c0 + 7) < N);

  float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (in_range) {
    const int64_t g_off = (is_glu && up == nullptr)
                              ? (row * (2 * N) + c0)
                              : (row * N + c0);
    const uint4 gp = *reinterpret_cast<const uint4*>(gate_or_packed + g_off);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gp);
    uint4 up_v = make_uint4(0u, 0u, 0u, 0u);
    if (is_glu) {
      const __nv_bfloat16* u_ptr = (up != nullptr) ? (up + row * N + c0) : (gate_or_packed + g_off + N);
      up_v = *reinterpret_cast<const uint4*>(u_ptr);
    }
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&up_v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 gf = __bfloat1622float2(g2[i]);
      const float a0 = (ACT_KIND == 0) ? silu_f32(gf.x) : tanh_gelu_f32(gf.x);
      const float a1 = (ACT_KIND == 0) ? silu_f32(gf.y) : tanh_gelu_f32(gf.y);
      if (is_glu) {
        const float2 uf = __bfloat1622float2(u2[i]);
        v[2 * i] = rbf(rbf(a0) * uf.x);
        v[2 * i + 1] = rbf(rbf(a1) * uf.y);
      } else {
        v[2 * i] = rbf(a0);
        v[2 * i + 1] = rbf(a1);
      }
    }
  } else if (row < M && c0 < N) {
    const int64_t g_off = (is_glu && up == nullptr) ? (row * (2 * N) + c0) : (row * N + c0);
    const __nv_bfloat16* u_ptr = is_glu ? ((up != nullptr) ? (up + row * N + c0) : (gate_or_packed + g_off + N)) : nullptr;
    for (int i = 0; i < 8 && (c0 + i) < N; ++i) {
      const float g_val = __bfloat162float(gate_or_packed[g_off + i]);
      const float a_val = (ACT_KIND == 0) ? silu_f32(g_val) : tanh_gelu_f32(g_val);
      v[i] = is_glu ? rbf(rbf(a_val) * __bfloat162float(u_ptr[i])) : rbf(a_val);
    }
  }

  if constexpr (QUANT_MODE == LASER_PRECISION_BF16) {
    if (in_range) {
      uint4 out_u;
      out_u.x = pack_bf16x2(v[0], v[1]);
      out_u.y = pack_bf16x2(v[2], v[3]);
      out_u.z = pack_bf16x2(v[4], v[5]);
      out_u.w = pack_bf16x2(v[6], v[7]);
      *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(out_ptr) + row * N + c0) = out_u;
    } else if (row < M && c0 < N) {
      auto* ob = static_cast<__nv_bfloat16*>(out_ptr) + row * N + c0;
      for (int i = 0; i < 8 && (c0 + i) < N; ++i) ob[i] = __float2bfloat16_rn(v[i]);
    }
  } else if constexpr (QUANT_MODE == LASER_PRECISION_NVFP4) {
    // 1x16 block = 2 adjacent threads (lane ^ 1)
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] *= inv_gs;
      amax = fmaxf(amax, fabsf(v[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const int64_t k_blk = c0 >> 4;
    if (clip_cap != nullptr && c0 < N) {
      const float cap = clip_cap[k_blk];
      if (cap > 0.0f && isfinite(cap)) amax = fminf(amax, cap);
    }
    const uint8_t ue = encode_ue4m3_ceil(fmaxf(amax * (1.0f / 6.0f), 1e-6f));
    const float sc = decode_ue4m3(ue);
    const float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const uint16_t lo = e2m1x4_ptx(v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s);
    const uint16_t hi = e2m1x4_ptx(v[4] * inv_s, v[5] * inv_s, v[6] * inv_s, v[7] * inv_s);
    const uint32_t packed = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    if (in_range) {
      *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(out_ptr) + ((row * N + c0) >> 1)) = packed;
      if ((lane & 1) == 0 && sf_out != nullptr) {
        const int64_t num_k_blks = (N + 15) >> 4;
        sf_out[sf_offset(row, k_blk, num_k_blks, sf_layout)] = ue;
      }
    }
  } else if constexpr (QUANT_MODE == LASER_PRECISION_MXFP8) {
    // 1x32 block = 4 adjacent threads (lane ^ 1, lane ^ 2)
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] *= inv_gs;
      amax = fmaxf(amax, fabsf(v[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint8_t e8 = encode_e8m0_ceil(amax);
    const float inv_s = 1.0f / decode_e8m0(e8);
    const uint32_t p0 = e4m3x4_ptx(v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s);
    const uint32_t p1 = e4m3x4_ptx(v[4] * inv_s, v[5] * inv_s, v[6] * inv_s, v[7] * inv_s);
    if (in_range) {
      *reinterpret_cast<uint2*>(static_cast<uint8_t*>(out_ptr) + row * N + c0) = make_uint2(p0, p1);
      if ((lane & 3) == 0 && sf_out != nullptr) {
        const int64_t num_k_blks = (N + 31) >> 5;
        sf_out[sf_offset(row, c0 >> 5, num_k_blks, sf_layout)] = e8;
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

__global__ void __launch_bounds__(256) swiglu_even_col_compact_kernel(
    const uint8_t* __restrict__ in_packed,
    uint8_t* __restrict__ out_packed,
    int64_t M,
    int64_t inter) {
  pdl_wait();
  if ((inter & 15) == 0) {
    const int64_t row_chunks = inter >> 4;
    const int64_t total = M * row_chunks;
    const int64_t out_cols = inter >> 1;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
      const int64_t row = idx / row_chunks;
      const int64_t c = idx - row * row_chunks;
      const uint4 v = *reinterpret_cast<const uint4*>(in_packed + row * inter + (c << 4));
      const uint8_t* b = reinterpret_cast<const uint8_t*>(&v);
      uint8_t ob[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        ob[j] = (b[2 * j] & 0x0Fu) | ((b[2 * j + 1] & 0x0Fu) << 4);
      }
      *reinterpret_cast<uint2*>(out_packed + row * out_cols + (c << 3)) = *reinterpret_cast<const uint2*>(ob);
    }
  } else {
    const int64_t out_cols = inter >> 1;
    const int64_t total = M * out_cols;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
      const int64_t row = idx / out_cols;
      const int64_t k = idx - row * out_cols;
      const uint8_t* irow = in_packed + row * inter;
      out_packed[row * out_cols + k] = (irow[2 * k] & 0x0Fu) | ((irow[2 * k + 1] & 0x0Fu) << 4);
    }
  }
  __syncthreads();
  pdl_trigger();
}

// ============================================================================
// 2. Unified Residual + Norm (RMS, (1+w)RMS, LN, AdaNorm) + Direct Quantize
// ============================================================================

__device__ __forceinline__ float load_mod_elem(const void* ptr, int64_t idx, int mod_is_fp32) {
  return mod_is_fp32 ? static_cast<const float*>(ptr)[idx]
                     : __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
}

__global__ void __launch_bounds__(256) unified_res_norm_quant_kernel(
    __nv_bfloat16* __restrict__ x_or_res,
    const __nv_bfloat16* __restrict__ addend,
    const __nv_bfloat16* __restrict__ res_gate,
    const __nv_bfloat16* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ beta,
    const void* __restrict__ ada_scale,
    const void* __restrict__ ada_shift,
    __nv_bfloat16* __restrict__ residual_out,
    void* __restrict__ y_out,
    void* __restrict__ scale_out,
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
    float inv_gs) {
  // 1 CTA per row, 256 threads; supports arbitrary K (vectorized by 16/32 when aligned).
  __shared__ float red[32];
  __shared__ float red_mean[32];
  pdl_wait();
  const int64_t row = blockIdx.x;
  if (row >= M) {
    pdl_trigger();
    return;
  }
  const int tid = threadIdx.x;
  const int lane = tid & 31;

  const int64_t row_off = row * K;
  const int64_t mod_row = (ada_broadcast == 1)
                              ? 0
                              : ((ada_broadcast == 2 && seq_len > 0) ? (row / seq_len) : row);
  const int64_t mod_off = mod_row * K;

  float local_sum = 0.0f;
  float local_sq = 0.0f;
  const bool need_mean = (norm_mode == LASER_NORM_LAYERNORM);

  for (int64_t c = tid; c < K; c += 256) {
    float xv = __bfloat162float(x_or_res[row_off + c]);
    if (addend != nullptr) {
      const float av = __bfloat162float(addend[row_off + c]);
      const float gv = (res_gate != nullptr) ? load_mod_elem(res_gate, mod_off + c, mod_is_fp32) : 1.0f;
      xv = rbf(xv + rbf(av * gv));
      if (residual_out != nullptr) {
        residual_out[row_off + c] = __float2bfloat16_rn(xv);
      }
    }
    if (need_mean) local_sum += xv;
    local_sq += xv * xv;
  }

  float mean = 0.0f;
  float inv_std = 1.0f;
  if (need_mean) {
    mean = block_sum(local_sum, red_mean) / static_cast<float>(K);
    const float sq_sum = block_sum(local_sq, red);
    const float var = fmaxf(sq_sum / static_cast<float>(K) - mean * mean, 0.0f);
    inv_std = rsqrtf(var + eps);
  } else {
    const float sq_sum = block_sum(local_sq, red);
    inv_std = rsqrtf(sq_sum / static_cast<float>(K) + eps);
  }

  auto load_post_res = [&](int64_t c) -> float {
    if (residual_out != nullptr) {
      return __bfloat162float(residual_out[row_off + c]);
    }
    float xv = __bfloat162float(x_or_res[row_off + c]);
    if (addend != nullptr) {
      const float av = __bfloat162float(addend[row_off + c]);
      const float gv = (res_gate != nullptr) ? load_mod_elem(res_gate, mod_off + c, mod_is_fp32) : 1.0f;
      xv = rbf(xv + rbf(av * gv));
    }
    return xv;
  };

  if (quant_mode == LASER_PRECISION_BF16) {
    auto* yb = static_cast<__nv_bfloat16*>(y_out) + row_off;
    for (int64_t c = tid; c < K; c += 256) {
      const float xv = load_post_res(c);
      float v = (xv - mean) * inv_std;
      if (gamma != nullptr) {
        const float w = __bfloat162float(gamma[c]);
        v *= (norm_mode == LASER_NORM_ONE_PLUS_W_RMS) ? (1.0f + w) : w;
      }
      if (beta != nullptr) v += __bfloat162float(beta[c]);
      if (ada_scale != nullptr) {
        const float sc = load_mod_elem(ada_scale, mod_off + c, mod_is_fp32);
        v *= (ada_add_one ? (1.0f + sc) : sc);
      }
      if (ada_shift != nullptr) {
        v += load_mod_elem(ada_shift, mod_off + c, mod_is_fp32);
      }
      yb[c] = __float2bfloat16_rn(v);
    }
  } else if (quant_mode == LASER_PRECISION_NVFP4) {
    // Each thread processes 4 consecutive cols -> 4 threads (16 cols) = 1 NVFP4 block
    const int64_t num_k_blks = (K + 15) >> 4;
    auto* yp = static_cast<uint8_t*>(y_out) + (row_off >> 1);
    auto* sf = static_cast<uint8_t*>(scale_out);
    for (int64_t c0 = static_cast<int64_t>(tid) * 4; c0 < K; c0 += 256 * 4) {
      float vals[4] = {0.f, 0.f, 0.f, 0.f};
      float amax = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int64_t c = c0 + i;
        if (c < K) {
          const float xv = load_post_res(c);
          float v = (xv - mean) * inv_std;
          if (gamma != nullptr) {
            const float w = __bfloat162float(gamma[c]);
            v *= (norm_mode == LASER_NORM_ONE_PLUS_W_RMS) ? (1.0f + w) : w;
          }
          if (beta != nullptr) v += __bfloat162float(beta[c]);
          if (ada_scale != nullptr) {
            const float sc = load_mod_elem(ada_scale, mod_off + c, mod_is_fp32);
            v *= (ada_add_one ? (1.0f + sc) : sc);
          }
          if (ada_shift != nullptr) v += load_mod_elem(ada_shift, mod_off + c, mod_is_fp32);
          v = rbf(v) * inv_gs;
          vals[i] = v;
          amax = fmaxf(amax, fabsf(v));
        }
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      const uint8_t ue = encode_ue4m3_ceil(fmaxf(amax * (1.0f / 6.0f), 1e-6f));
      const float sc = decode_ue4m3(ue);
      const float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      const uint16_t pk = e2m1x4_ptx(vals[0] * inv_s, vals[1] * inv_s, vals[2] * inv_s, vals[3] * inv_s);
      if ((c0 + 3) < K) {
        *reinterpret_cast<uint16_t*>(yp + (c0 >> 1)) = pk;
      }
      if ((lane & 3) == 0 && sf != nullptr) {
        sf[sf_offset(row, c0 >> 4, num_k_blks, sf_layout)] = ue;
      }
    }
  } else if (quant_mode == LASER_PRECISION_MXFP8) {
    // 4 elements/thread, 8 threads/block (32 cols)
    const int64_t num_k_blks = (K + 31) >> 5;
    auto* y8 = static_cast<uint8_t*>(y_out) + row_off;
    auto* sf = static_cast<uint8_t*>(scale_out);
    for (int64_t c0 = static_cast<int64_t>(tid) * 4; c0 < K; c0 += 256 * 4) {
      float vals[4] = {0.f, 0.f, 0.f, 0.f};
      float amax = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int64_t c = c0 + i;
        if (c < K) {
          const float xv = load_post_res(c);
          float v = (xv - mean) * inv_std;
          if (gamma != nullptr) {
            const float w = __bfloat162float(gamma[c]);
            v *= (norm_mode == LASER_NORM_ONE_PLUS_W_RMS) ? (1.0f + w) : w;
          }
          if (beta != nullptr) v += __bfloat162float(beta[c]);
          if (ada_scale != nullptr) {
            const float sc = load_mod_elem(ada_scale, mod_off + c, mod_is_fp32);
            v *= (ada_add_one ? (1.0f + sc) : sc);
          }
          if (ada_shift != nullptr) v += load_mod_elem(ada_shift, mod_off + c, mod_is_fp32);
          v = rbf(v) * inv_gs;
          vals[i] = v;
          amax = fmaxf(amax, fabsf(v));
        }
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
      const uint8_t e8 = encode_e8m0_ceil(amax);
      const float inv_s = 1.0f / decode_e8m0(e8);
      if ((c0 + 3) < K) {
        *reinterpret_cast<uint32_t*>(y8 + c0) = e4m3x4_ptx(vals[0] * inv_s, vals[1] * inv_s, vals[2] * inv_s, vals[3] * inv_s);
      }
      if ((lane & 7) == 0 && sf != nullptr) {
        sf[sf_offset(row, c0 >> 5, num_k_blks, sf_layout)] = e8;
      }
    }
  } else {
    // LASER_PRECISION_FP8: per-128 block FP8 (1 warp per 128 cols, FP32 scale_out)
    const int warp = tid >> 5;
    const int nblk = static_cast<int>(K >> 7);
    auto* y8 = static_cast<uint8_t*>(y_out) + row_off;
    auto* sf_f32 = static_cast<float*>(scale_out);
    for (int blk = warp; blk < nblk; blk += 8) {
      const int64_t d0 = (static_cast<int64_t>(blk) << 7) + (lane << 2);
      float vals[4];
      float amax = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int64_t c = d0 + i;
        const float xv = load_post_res(c);
        float v = (xv - mean) * inv_std;
        if (gamma != nullptr) {
          const float w = __bfloat162float(gamma[c]);
          v *= (norm_mode == LASER_NORM_ONE_PLUS_W_RMS) ? (1.0f + w) : w;
        }
        if (beta != nullptr) v += __bfloat162float(beta[c]);
        if (ada_scale != nullptr) {
          const float sc = load_mod_elem(ada_scale, mod_off + c, mod_is_fp32);
          v *= (ada_add_one ? (1.0f + sc) : sc);
        }
        if (ada_shift != nullptr) v += load_mod_elem(ada_shift, mod_off + c, mod_is_fp32);
        v = rbf(v);
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
      }
      amax = fmaxf(fabsf(vals[0]), fmaxf(fabsf(vals[1]), fmaxf(fabsf(vals[2]), fabsf(vals[3]))));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      const float s = fmaxf(amax / 448.0f, 1e-12f);
      const float inv_s = 1.0f / s;
      if (lane == 0 && sf_f32 != nullptr) sf_f32[row * nblk + blk] = s;
      *reinterpret_cast<uint32_t*>(y8 + d0) = e4m3x4_ptx(vals[0] * inv_s, vals[1] * inv_s, vals[2] * inv_s, vals[3] * inv_s);
    }
  }
  __syncthreads();
  pdl_trigger();
}

// Double AdaRMSNorm fused kernel for D=1024 (two state transitions in 1 CTA)
__global__ void __launch_bounds__(512) double_adarmsnorm_h1024_kernel(
    __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ branch,
    __nv_bfloat16* __restrict__ next_gate,
    const __nv_bfloat16* __restrict__ prev_gate,
    const void* __restrict__ mod1,
    const void* __restrict__ mod2,
    float eps,
    int tokens_per_mod,
    int mod_is_fp32) {
  constexpr int kH = 1024;
  __shared__ float red[32];
  __shared__ float inv_rms1;
  __shared__ float inv_rms2;

  pdl_wait();

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int s0 = 2 * tid;
  const int s1 = s0 + 1;
  const int64_t row_base = static_cast<int64_t>(row) * kH;
  const int mod_row = (tokens_per_mod > 1) ? (row / tokens_per_mod) : row;
  const int64_t mod_base = static_cast<int64_t>(mod_row) * (3 * kH);
  const int64_t gate_base = static_cast<int64_t>(mod_row) * kH;
  const bool writes_gate = (tokens_per_mod <= 1) || ((row % tokens_per_mod) == 0);

  const float b0 = __bfloat162float(branch[row_base + s0]);
  const float b1 = __bfloat162float(branch[row_base + s1]);
  const float pg0 = __bfloat162float(prev_gate[gate_base + s0]);
  const float pg1 = __bfloat162float(prev_gate[gate_base + s1]);
  const float res0 = __bfloat162float(residual[row_base + s0]);
  const float res1 = __bfloat162float(residual[row_base + s1]);

  const float r1_0 = rbf(res0 + rbf(b0 * pg0));
  const float r1_1 = rbf(res1 + rbf(b1 * pg1));
  const float sq1 = block_sum(r1_0 * r1_0 + r1_1 * r1_1, red);
  if (tid == 0) inv_rms1 = rsqrtf(sq1 / static_cast<float>(kH) + eps);
  __syncthreads();

  const float n1_0 = rbf(r1_0 * inv_rms1 * (1.0f + load_mod_elem(mod1, mod_base + s0, mod_is_fp32)) +
                           load_mod_elem(mod1, mod_base + kH + s0, mod_is_fp32));
  const float n1_1 = rbf(r1_1 * inv_rms1 * (1.0f + load_mod_elem(mod1, mod_base + s1, mod_is_fp32)) +
                           load_mod_elem(mod1, mod_base + kH + s1, mod_is_fp32));
  const float g1_0 = rbf(load_mod_elem(mod1, mod_base + 2 * kH + s0, mod_is_fp32));
  const float g1_1 = rbf(load_mod_elem(mod1, mod_base + 2 * kH + s1, mod_is_fp32));

  const float r2_0 = rbf(r1_0 + rbf(n1_0 * g1_0));
  const float r2_1 = rbf(r1_1 + rbf(n1_1 * g1_1));
  const float sq2 = block_sum(r2_0 * r2_0 + r2_1 * r2_1, red);
  if (tid == 0) inv_rms2 = rsqrtf(sq2 / static_cast<float>(kH) + eps);
  __syncthreads();

  residual[row_base + s0] = __float2bfloat16_rn(r2_0);
  residual[row_base + s1] = __float2bfloat16_rn(r2_1);
  branch[row_base + s0] = __float2bfloat16_rn(
      r2_0 * inv_rms2 * (1.0f + load_mod_elem(mod2, mod_base + s0, mod_is_fp32)) +
      load_mod_elem(mod2, mod_base + kH + s0, mod_is_fp32));
  branch[row_base + s1] = __float2bfloat16_rn(
      r2_1 * inv_rms2 * (1.0f + load_mod_elem(mod2, mod_base + s1, mod_is_fp32)) +
      load_mod_elem(mod2, mod_base + kH + s1, mod_is_fp32));
  if (writes_gate && next_gate != nullptr) {
    next_gate[gate_base + s0] = __float2bfloat16_rn(load_mod_elem(mod2, mod_base + 2 * kH + s0, mod_is_fp32));
    next_gate[gate_base + s1] = __float2bfloat16_rn(load_mod_elem(mod2, mod_base + 2 * kH + s1, mod_is_fp32));
  }
  __syncthreads();
  pdl_trigger();
}

// ============================================================================
// 3. Fused Denoising Output Euler Step (K=1024 Fast Path + General Fallback)
// ============================================================================

__device__ __forceinline__ void load4_any(const void* base, int64_t off, int is_bf16, float* f) {
  if (is_bf16) {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(base) + off));
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
  } else {
    const float4 v = __ldg(reinterpret_cast<const float4*>(static_cast<const float*>(base) + off));
    f[0] = v.x; f[1] = v.y; f[2] = v.z; f[3] = v.w;
  }
}

__device__ __forceinline__ float4 load4_cg_any(const void* base, int64_t off, int is_bf16) {
  if (is_bf16) {
    const uint2 u = __ldcg(reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(base) + off));
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
  }
  return __ldcg(reinterpret_cast<const float4*>(static_cast<const float*>(base) + off));
}

template <int CNT, int S>
__device__ __forceinline__ void wred(float* acc, int lane, int& base) {
  if constexpr (S >= 1) {
    if constexpr (CNT > 1) {
      constexpr int h = CNT / 2;
      const bool up = (lane & S) != 0;
#pragma unroll
      for (int i = 0; i < h; ++i) {
        const float send = up ? acc[i] : acc[i + h];
        const float keep = up ? acc[i + h] : acc[i];
        acc[i] = keep + __shfl_xor_sync(0xffffffffu, send, S);
      }
      if (up) base += h;
      wred<h, S / 2>(acc, lane, base);
    } else {
      acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], S);
      wred<1, S / 2>(acc, lane, base);
    }
  }
}

template <int N>
__device__ __forceinline__ void block_reduce_n(float (&acc)[N], float (*red)[N], int lane, int warp) {
  int base = 0;
  wred<N, 16>(acc, lane, base);
  constexpr int NV = (N >= 32) ? (N / 32) : 1;
  constexpr int LM = (N >= 32) ? 0 : (32 / N - 1);
  if ((lane & LM) == 0) {
#pragma unroll
    for (int i = 0; i < NV; ++i) red[warp][base + i] = acc[i];
  }
}

template <int RPC, int OPC, int PN>
__global__ void __launch_bounds__(256) euler_tail_h1024_kernel(
    const void* __restrict__ h_ptr,
    const void* __restrict__ w_ptr,
    const void* __restrict__ bias_ptr,
    const void* __restrict__ norm_w_ptr,
    const void* __restrict__ shift_ptr,
    const float* __restrict__ x_fp32,
    float* __restrict__ out_fp32,
    const uint8_t* __restrict__ row_mask,
    const void* __restrict__ dof_mask,
    const float* __restrict__ vpad_fp32,
    const int32_t* __restrict__ pinned_rows,
    const float* __restrict__ pinned_values,
    int B, int M, int A, float eps, float dt, const float* __restrict__ dt_t,
    int h_is_bf16, int w_is_bf16, int mod_is_bf16, int dof_is_fp32) {
  constexpr int NA0 = RPC + RPC * OPC;
  constexpr int NA = NA0 <= 16 ? 16 : (NA0 <= 32 ? 32 : (NA0 <= 64 ? 64 : 128));
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;
  const int rows = B * M;
  const int r0 = blockIdx.x * RPC;
  const int o0 = blockIdx.y * OPC;

  __shared__ float redC[8][16];
  __shared__ float redA[8][NA];
  __shared__ float sC[OPC];

  pdl_wait();

  // Load constants & reduce shift*W after PDL dependency wait
  float wa[OPC][4];
#pragma unroll
  for (int o = 0; o < OPC; ++o) {
    if (o0 + o < A) {
      load4_any(w_ptr, static_cast<int64_t>(o0 + o) * 1024 + 4 * t, w_is_bf16, wa[o]);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) wa[o][i] = 0.0f;
    }
  }
  float f[4] = {1.f, 1.f, 1.f, 1.f};
  float sh[4] = {0.f, 0.f, 0.f, 0.f};
  if (PN != 0 && norm_w_ptr != nullptr) load4_any(norm_w_ptr, 4 * t, mod_is_bf16, f);
  if (PN == 2 && shift_ptr != nullptr) load4_any(shift_ptr, 4 * t, mod_is_bf16, sh);

  float bias_v = 0.0f;
  if (t < OPC && bias_ptr != nullptr && o0 + t < A) {
    bias_v = w_is_bf16
                 ? __bfloat162float(static_cast<const __nv_bfloat16*>(bias_ptr)[o0 + t])
                 : static_cast<const float*>(bias_ptr)[o0 + t];
  }
  if (PN == 2) {
    float c[16] = {};
#pragma unroll
    for (int o = 0; o < OPC; ++o) {
      c[o] = fmaf(sh[0], wa[o][0], fmaf(sh[1], wa[o][1], fmaf(sh[2], wa[o][2], sh[3] * wa[o][3])));
    }
    block_reduce_n<16>(c, redC, lane, warp);
    __syncthreads();
  }
  if (t < OPC) {
    float v = bias_v;
    if (PN == 2) {
#pragma unroll
      for (int k = 0; k < 8; ++k) v += redC[k][t];
    }
    sC[t] = v;
  }
  if (PN != 0) {
#pragma unroll
    for (int o = 0; o < OPC; ++o)
#pragma unroll
      for (int i = 0; i < 4; ++i) wa[o][i] *= (PN == 2 ? (1.0f + f[i]) : f[i]);
  }

  const int jr = t / OPC;
  const int jo = t % OPC;
  const int ji = r0 + jr;
  const int ja = o0 + jo;
  const bool owner = (t < RPC * OPC) && (ji < rows) && (ja < A);
  const int jb = ji / M;
  const int jt = ji - jb * M;
  const int64_t e = static_cast<int64_t>(ji) * A + ja;

  float4 hv[RPC];
#pragma unroll
  for (int r = 0; r < RPC; ++r) {
    const int i = r0 + r;
    hv[r] = (i < rows) ? load4_cg_any(h_ptr, static_cast<int64_t>(i) * 1024 + 4 * t, h_is_bf16)
                       : make_float4(0.f, 0.f, 0.f, 0.f);
  }
  const float xv = owner ? __ldcg(x_fp32 + e) : 0.0f;

  float acc[NA] = {};
#pragma unroll
  for (int r = 0; r < RPC; ++r) {
    const float4 hh = hv[r];
    acc[r] = hh.x * hh.x + hh.y * hh.y + hh.z * hh.z + hh.w * hh.w;
#pragma unroll
    for (int o = 0; o < OPC; ++o) {
      acc[RPC + r * OPC + o] = fmaf(hh.x, wa[o][0], fmaf(hh.y, wa[o][1], fmaf(hh.z, wa[o][2], hh.w * wa[o][3])));
    }
  }
  block_reduce_n<NA>(acc, redA, lane, warp);
  __syncthreads();

  if (owner) {
    float ss = 0.0f, dot = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      ss += redA[k][jr];
      dot += redA[k][RPC + t];
    }
    float pred = (PN == 0) ? (dot + sC[jo]) : fmaf(rsqrtf(ss * (1.0f / 1024.0f) + eps), dot, sC[jo]);
    if (row_mask != nullptr && row_mask[ji] == 0) pred = 0.0f;
    float v = pred;
    if (dof_mask != nullptr && vpad_fp32 != nullptr) {
      const float m = dof_is_fp32
                          ? static_cast<const float*>(dof_mask)[e]
                          : static_cast<float>(static_cast<const uint8_t*>(dof_mask)[e] != 0);
      v = __fadd_rn(__fmul_rn(vpad_fp32[e], __fsub_rn(1.0f, m)), __fmul_rn(pred, m));
    }
    const float dt_eff = (dt_t != nullptr) ? dt_t[jb] : dt;
    float xn = __fadd_rn(xv, __fmul_rn(dt_eff, v));
    if (pinned_rows != nullptr && jt < pinned_rows[jb]) {
      xn = (pinned_values != nullptr) ? pinned_values[e] : xv;
    }
    out_fp32[e] = xn;
  }
  __syncthreads();
  pdl_trigger();
}

__global__ void __launch_bounds__(256) euler_tail_generic_kernel(
    const void* __restrict__ h_ptr,
    const void* __restrict__ w_ptr,
    const void* __restrict__ bias_ptr,
    const void* __restrict__ norm_w_ptr,
    const void* __restrict__ shift_ptr,
    const float* __restrict__ x_fp32,
    float* __restrict__ out_fp32,
    const uint8_t* __restrict__ row_mask,
    const void* __restrict__ dof_mask,
    const float* __restrict__ vpad_fp32,
    const int32_t* __restrict__ pinned_rows,
    const float* __restrict__ pinned_values,
    int B, int M, int A, int K, int prenorm_mode, float eps, float dt, const float* __restrict__ dt_t,
    int h_is_bf16, int w_is_bf16, int mod_is_bf16, int dof_is_fp32) {
  __shared__ float red[32];
  pdl_wait();
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= B * M) {
    pdl_trigger();
    return;
  }

  const int b = row / M;
  const int t = row - b * M;

  float sq = 0.0f;
  for (int k = tid; k < K; k += 256) {
    const float hv = h_is_bf16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(h_ptr)[static_cast<int64_t>(row) * K + k])
                               : static_cast<const float*>(h_ptr)[static_cast<int64_t>(row) * K + k];
    sq += hv * hv;
  }
  const float rstd = (prenorm_mode != 0) ? rsqrtf(block_sum(sq, red) / static_cast<float>(K) + eps) : 1.0f;

  for (int a = 0; a < A; ++a) {
    float acc = 0.0f;
    for (int k = tid; k < K; k += 256) {
      const float hv = h_is_bf16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(h_ptr)[static_cast<int64_t>(row) * K + k])
                                 : static_cast<const float*>(h_ptr)[static_cast<int64_t>(row) * K + k];
      float hn = hv * rstd;
      if (prenorm_mode != 0 && norm_w_ptr != nullptr) {
        const float fw = mod_is_bf16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(norm_w_ptr)[k])
                                     : static_cast<const float*>(norm_w_ptr)[k];
        hn *= (prenorm_mode == 2) ? (1.0f + fw) : fw;
      }
      if (prenorm_mode == 2 && shift_ptr != nullptr) {
        const float sh = mod_is_bf16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(shift_ptr)[k])
                                     : static_cast<const float*>(shift_ptr)[k];
        hn += sh;
      }
      const float wv = w_is_bf16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(w_ptr)[static_cast<int64_t>(a) * K + k])
                                 : static_cast<const float*>(w_ptr)[static_cast<int64_t>(a) * K + k];
      acc = fmaf(hn, wv, acc);
    }
    const float dot = block_sum(acc, red);
    if (tid == 0) {
      float bv = 0.0f;
      if (bias_ptr != nullptr) {
        bv = w_is_bf16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(bias_ptr)[a])
                       : static_cast<const float*>(bias_ptr)[a];
      }
      float pred = dot + bv;
      if (row_mask != nullptr && row_mask[row] == 0) pred = 0.0f;
      const int64_t e = static_cast<int64_t>(row) * A + a;
      float v = pred;
      if (dof_mask != nullptr && vpad_fp32 != nullptr) {
        const float m = dof_is_fp32
                            ? static_cast<const float*>(dof_mask)[e]
                            : static_cast<float>(static_cast<const uint8_t*>(dof_mask)[e] != 0);
        v = vpad_fp32[e] * (1.0f - m) + pred * m;
      }
      const float dt_eff = (dt_t != nullptr) ? dt_t[b] : dt;
      float xn = x_fp32[e] + dt_eff * v;
      if (pinned_rows != nullptr && t < pinned_rows[b]) {
        xn = (pinned_values != nullptr) ? pinned_values[e] : x_fp32[e];
      }
      out_fp32[e] = xn;
    }
    __syncthreads();
  }
  __syncthreads();
  pdl_trigger();
}

}  // namespace
}  // namespace curated_epilogue
}  // namespace laser_hal

extern "C" {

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
    void* stream) {
  using namespace laser_hal::curated_epilogue;
  if (!gate_or_packed_bf16 || !out_ptr || M < 1 || N < 1) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const float inv_gs = (global_scale > 0.0f) ? (1.0f / global_scale) : 1.0f;
  const dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>((N + 2047) / 2048));
  const auto* gp = static_cast<const __nv_bfloat16*>(gate_or_packed_bf16);
  const auto* up = static_cast<const __nv_bfloat16*>(up_bf16);
  auto* sf = static_cast<uint8_t*>(out_scale_ptr);

  if (quant_mode == LASER_PRECISION_NVFP4) {
    return static_cast<int>(laser_hal::launch_with_pdl(
        fused_glu_quant_chunked_kernel<1, LASER_PRECISION_NVFP4>,
        grid, dim3(256), 0, st, enable_pdl,
        gp, up, clip_cap, out_ptr, sf, M, N, is_geglu, sf_layout, inv_gs));
  }
  if (quant_mode == LASER_PRECISION_MXFP8) {
    return static_cast<int>(laser_hal::launch_with_pdl(
        fused_glu_quant_chunked_kernel<1, LASER_PRECISION_MXFP8>,
        grid, dim3(256), 0, st, enable_pdl,
        gp, up, clip_cap, out_ptr, sf, M, N, is_geglu, sf_layout, inv_gs));
  }
  return static_cast<int>(laser_hal::launch_with_pdl(
      fused_glu_quant_chunked_kernel<1, LASER_PRECISION_BF16>,
      grid, dim3(256), 0, st, enable_pdl,
      gp, up, clip_cap, out_ptr, sf, M, N, is_geglu, sf_layout, inv_gs));
}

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
    void* stream) {
  using namespace laser_hal::curated_epilogue;
  if (!gate_or_packed || !out_ptr || M < 1 || N < 1) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (compact_only) {
    const int64_t total = ((N & 15) == 0) ? (M * (N >> 4)) : (M * (N >> 1));
    const int blocks = static_cast<int>(std::min<int64_t>((total + 255) / 256, 65535));
    return static_cast<int>(laser_hal::launch_with_pdl(
        swiglu_even_col_compact_kernel, dim3(blocks), dim3(256), 0, st, enable_pdl,
        static_cast<const uint8_t*>(gate_or_packed), static_cast<uint8_t*>(out_ptr), M, N));
  }

  const float inv_gs = (global_scale > 0.0f) ? (1.0f / global_scale) : 1.0f;
  const dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>((N + 2047) / 2048));
  const auto* gp = static_cast<const __nv_bfloat16*>(gate_or_packed);
  const auto* up = static_cast<const __nv_bfloat16*>(up_bf16);
  auto* sf = static_cast<uint8_t*>(out_scale_ptr);

  if (quant_mode == LASER_PRECISION_NVFP4) {
    return static_cast<int>(laser_hal::launch_with_pdl(
        fused_glu_quant_chunked_kernel<0, LASER_PRECISION_NVFP4>,
        grid, dim3(256), 0, st, enable_pdl,
        gp, up, nullptr, out_ptr, sf, M, N, 1, sf_layout, inv_gs));
  }
  if (quant_mode == LASER_PRECISION_MXFP8) {
    return static_cast<int>(laser_hal::launch_with_pdl(
        fused_glu_quant_chunked_kernel<0, LASER_PRECISION_MXFP8>,
        grid, dim3(256), 0, st, enable_pdl,
        gp, up, nullptr, out_ptr, sf, M, N, 1, sf_layout, inv_gs));
  }
  return static_cast<int>(laser_hal::launch_with_pdl(
      fused_glu_quant_chunked_kernel<0, LASER_PRECISION_BF16>,
      grid, dim3(256), 0, st, enable_pdl,
      gp, up, nullptr, out_ptr, sf, M, N, 1, sf_layout, inv_gs));
}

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
    void* stream) {
  using namespace laser_hal::curated_epilogue;
  if (!x_or_res_bf16 || M < 1 || K < 1) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);

  if (norm_mode == LASER_NORM_DOUBLE_ADA_RMS && K == 1024 && addend_or_branch_bf16 != nullptr &&
      res_gate_bf16 != nullptr && ada_scale != nullptr && ada_shift != nullptr) {
    const int tokens_per_mod = (ada_broadcast == 2 && seq_len > 0) ? static_cast<int>(seq_len) : 1;
    return static_cast<int>(laser_hal::launch_with_pdl(
        double_adarmsnorm_h1024_kernel, dim3(static_cast<unsigned>(M)), dim3(512), 0, st, enable_pdl,
        static_cast<__nv_bfloat16*>(x_or_res_bf16),
        const_cast<__nv_bfloat16*>(static_cast<const __nv_bfloat16*>(addend_or_branch_bf16)),
        static_cast<__nv_bfloat16*>(const_cast<void*>(static_cast<const void*>(gamma_bf16))),
        static_cast<const __nv_bfloat16*>(res_gate_bf16),
        ada_scale, ada_shift, eps, tokens_per_mod, mod_is_fp32));
  }

  if (!y_out) return static_cast<int>(cudaErrorInvalidValue);
  const float inv_gs = (global_scale > 0.0f) ? (1.0f / global_scale) : 1.0f;
  return static_cast<int>(laser_hal::launch_with_pdl(
      unified_res_norm_quant_kernel,
      dim3(static_cast<unsigned>(M)), dim3(256), 0, st, enable_pdl,
      static_cast<__nv_bfloat16*>(x_or_res_bf16),
      static_cast<const __nv_bfloat16*>(addend_or_branch_bf16),
      static_cast<const __nv_bfloat16*>(res_gate_bf16),
      static_cast<const __nv_bfloat16*>(gamma_bf16),
      static_cast<const __nv_bfloat16*>(beta_bf16),
      ada_scale, ada_shift,
      static_cast<__nv_bfloat16*>(residual_out_bf16),
      y_out, scale_out, M, K, norm_mode, eps, ada_add_one, ada_broadcast, seq_len,
      mod_is_fp32, quant_mode, sf_layout, inv_gs));
}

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
    void* stream) {
  using namespace laser_hal::curated_epilogue;
  if (!h_ptr || !w_ptr || !x_fp32 || !out_fp32 || batch < 1 || seq_len < 1 || out_dim < 1 || hidden_dim < 1) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int rows = batch * seq_len;

  if (hidden_dim == 1024 && out_dim <= 32) {
    constexpr int OPC = 8;
    const unsigned gy = static_cast<unsigned>((out_dim + OPC - 1) / OPC);
    const bool aligned = ((reinterpret_cast<uintptr_t>(h_ptr) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u);
    if (aligned) {
      if (rows <= 12) {
        const dim3 grid((rows + 1) / 2, gy);
        if (prenorm_mode == 0) return static_cast<int>(laser_hal::launch_with_pdl(euler_tail_h1024_kernel<2, OPC, 0>, grid, dim3(256), 0, st, enable_pdl, h_ptr, w_ptr, bias_ptr, norm_w_ptr, shift_ptr, x_fp32, out_fp32, row_mask, dof_mask, vpad_fp32, pinned_rows, pinned_values, batch, seq_len, out_dim, eps, dt, dt_per_batch, h_is_bf16, w_is_bf16, mod_is_bf16, dof_is_fp32));
        if (prenorm_mode == 1) return static_cast<int>(laser_hal::launch_with_pdl(euler_tail_h1024_kernel<2, OPC, 1>, grid, dim3(256), 0, st, enable_pdl, h_ptr, w_ptr, bias_ptr, norm_w_ptr, shift_ptr, x_fp32, out_fp32, row_mask, dof_mask, vpad_fp32, pinned_rows, pinned_values, batch, seq_len, out_dim, eps, dt, dt_per_batch, h_is_bf16, w_is_bf16, mod_is_bf16, dof_is_fp32));
        return static_cast<int>(laser_hal::launch_with_pdl(euler_tail_h1024_kernel<2, OPC, 2>, grid, dim3(256), 0, st, enable_pdl, h_ptr, w_ptr, bias_ptr, norm_w_ptr, shift_ptr, x_fp32, out_fp32, row_mask, dof_mask, vpad_fp32, pinned_rows, pinned_values, batch, seq_len, out_dim, eps, dt, dt_per_batch, h_is_bf16, w_is_bf16, mod_is_bf16, dof_is_fp32));
      } else if (rows <= 20) {
        const dim3 grid((rows + 3) / 4, gy);
        if (prenorm_mode == 0) return static_cast<int>(laser_hal::launch_with_pdl(euler_tail_h1024_kernel<4, OPC, 0>, grid, dim3(256), 0, st, enable_pdl, h_ptr, w_ptr, bias_ptr, norm_w_ptr, shift_ptr, x_fp32, out_fp32, row_mask, dof_mask, vpad_fp32, pinned_rows, pinned_values, batch, seq_len, out_dim, eps, dt, dt_per_batch, h_is_bf16, w_is_bf16, mod_is_bf16, dof_is_fp32));
        if (prenorm_mode == 1) return static_cast<int>(laser_hal::launch_with_pdl(euler_tail_h1024_kernel<4, OPC, 1>, grid, dim3(256), 0, st, enable_pdl, h_ptr, w_ptr, bias_ptr, norm_w_ptr, shift_ptr, x_fp32, out_fp32, row_mask, dof_mask, vpad_fp32, pinned_rows, pinned_values, batch, seq_len, out_dim, eps, dt, dt_per_batch, h_is_bf16, w_is_bf16, mod_is_bf16, dof_is_fp32));
        return static_cast<int>(laser_hal::launch_with_pdl(euler_tail_h1024_kernel<4, OPC, 2>, grid, dim3(256), 0, st, enable_pdl, h_ptr, w_ptr, bias_ptr, norm_w_ptr, shift_ptr, x_fp32, out_fp32, row_mask, dof_mask, vpad_fp32, pinned_rows, pinned_values, batch, seq_len, out_dim, eps, dt, dt_per_batch, h_is_bf16, w_is_bf16, mod_is_bf16, dof_is_fp32));
      } else {
        const dim3 grid((rows + 7) / 8, gy);
        if (prenorm_mode == 0) return static_cast<int>(laser_hal::launch_with_pdl(euler_tail_h1024_kernel<8, OPC, 0>, grid, dim3(256), 0, st, enable_pdl, h_ptr, w_ptr, bias_ptr, norm_w_ptr, shift_ptr, x_fp32, out_fp32, row_mask, dof_mask, vpad_fp32, pinned_rows, pinned_values, batch, seq_len, out_dim, eps, dt, dt_per_batch, h_is_bf16, w_is_bf16, mod_is_bf16, dof_is_fp32));
        if (prenorm_mode == 1) return static_cast<int>(laser_hal::launch_with_pdl(euler_tail_h1024_kernel<8, OPC, 1>, grid, dim3(256), 0, st, enable_pdl, h_ptr, w_ptr, bias_ptr, norm_w_ptr, shift_ptr, x_fp32, out_fp32, row_mask, dof_mask, vpad_fp32, pinned_rows, pinned_values, batch, seq_len, out_dim, eps, dt, dt_per_batch, h_is_bf16, w_is_bf16, mod_is_bf16, dof_is_fp32));
        return static_cast<int>(laser_hal::launch_with_pdl(euler_tail_h1024_kernel<8, OPC, 2>, grid, dim3(256), 0, st, enable_pdl, h_ptr, w_ptr, bias_ptr, norm_w_ptr, shift_ptr, x_fp32, out_fp32, row_mask, dof_mask, vpad_fp32, pinned_rows, pinned_values, batch, seq_len, out_dim, eps, dt, dt_per_batch, h_is_bf16, w_is_bf16, mod_is_bf16, dof_is_fp32));
      }
    }
  }

  return static_cast<int>(laser_hal::launch_with_pdl(
      euler_tail_generic_kernel, dim3(rows), dim3(256), 0, st, enable_pdl,
      h_ptr, w_ptr, bias_ptr, norm_w_ptr, shift_ptr, x_fp32, out_fp32,
      row_mask, dof_mask, vpad_fp32, pinned_rows, pinned_values,
      batch, seq_len, out_dim, hidden_dim, prenorm_mode, eps, dt, dt_per_batch,
      h_is_bf16, w_is_bf16, mod_is_bf16, dof_is_fp32));
}

}  // extern "C"
