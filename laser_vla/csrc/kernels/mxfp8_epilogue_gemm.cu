// SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
// ATTRIBUTION: source_repo=https://github.com/infinigence/ApxInf.git commit=b6f0d9036d7383aa87540570a4cd50ca27c15d4d file=crates/apxinf-cuda-new/native/kernels/custom/gemm.cuh;crates/apxinf-cuda-new/native/kernels/custom/nvfp4_weight_gemv.cu symbol=finish;dequantize_i8_bf16;nvfp4_a16_blackwell_gemv_bf16 license=Apache-2.0
// ATTRIBUTION: source_repo=https://github.com/NVIDIA/cutlass.git commit=da5e086dab31d63815acafdac9a9c5893b1c69e2 file=cutlass/include/cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp;cutlass/include/cute/arch/mma_sm120.hpp symbol=cutlass::gemm::collective::CollectiveMma;cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS license=BSD-3-Clause
// ATTRIBUTION: source_repo=https://github.com/X-Square-Robot/xinfer.git commit=e516c5ea7ed9f7c2ffe284034223de67c0d307ca file=xinfer/ops/backends/cuda/gemm_sm120.py;xinfer/ops/backends/cuda/src/gemm/sm120/tile_mxfp8_sm120.cu symbol=smallm_bf16_sm120;streamk_bf16_sm120;tile_mxfp8_kernel license=Apache-2.0
// ATTRIBUTION: source_repo=https://github.com/LiangSu8899/FlashRT.git commit=a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004 file=csrc/kernels/fp4_w4a4_mma_sm120.cu;csrc/conv/motus/motus_bf16_rms_silu_quant_nvfp4_sm120.cu symbol=fp32_to_e2m1;fp32_to_ue4m3_ceil;SM120_16x8x64_TN_VS license=Apache-2.0

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

#include "gemm.cuh"
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/collective/collective_mma_decl.hpp"
#include "cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp"
#include "cute/arch/mma_sm120.hpp"
#include "laser_pdl_helper.cuh"
#include "laser_sm120_kernels.h"
#include "laser_curated_sm120.h"

namespace laser_hal {

namespace {

__device__ __host__ inline int64_t sf_linear_idx(int64_t row, int64_t k_blk, int64_t num_k_blks) {
  return row * num_k_blks + k_blk;
}

__device__ __host__ inline int64_t sf_swizzled_128x4_idx(int64_t row, int64_t k_blk, int64_t num_k_blks) {
  const int64_t num_k_tiles = (num_k_blks + 3) / 4;
  const int64_t tile_m = row / 128;
  const int64_t tile_k = k_blk / 4;
  const int64_t m_inner = row % 32;
  const int64_t m_quad = (row % 128) / 32;
  const int64_t k_inner = k_blk % 4;
  return (tile_m * num_k_tiles + tile_k) * 512 + (m_inner * 16 + m_quad * 4 + k_inner);
}

__device__ inline int64_t sf_offset(int64_t row, int64_t k_blk, int64_t num_k_blks, int sf_layout) {
  if (sf_layout == LASER_SF_SWIZZLED_128X4) {
    return sf_swizzled_128x4_idx(row, k_blk, num_k_blks);
  }
  return sf_linear_idx(row, k_blk, num_k_blks);
}

__device__ inline float decode_e8m0(uint8_t s) {
  int exp_val = static_cast<int>(s) - 127;
  return exp2f(static_cast<float>(exp_val));
}

__device__ inline float apply_pointwise_epilogue(float x, int epilogue) {
  if (epilogue == LASER_EPILOGUE_GELU) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
  } else if (epilogue == LASER_EPILOGUE_SILU) {
    return x / (1.0f + expf(-x));
  }
  return x;
}

__device__ __forceinline__ float decode_e2m1_nibble(uint8_t nib) {
  const uint32_t packed = static_cast<uint32_t>(nib & 0xFu);
  const uint32_t h_bits = ((packed & 0x7u) << 9) | ((packed & 0x8u) << 12);
  const __half h = *reinterpret_cast<const __half*>(&h_bits);
  return __half2float(h) * 16384.0f;
}

__device__ __forceinline__ float decode_ue4m3(uint8_t v) {
  const int e = (v >> 3) & 0xF;
  const int m = v & 0x7;
  if (e == 0) return ldexpf(static_cast<float>(m) / 8.0f, -6);
  return ldexpf(1.0f + static_cast<float>(m) / 8.0f, e - 7);
}

// Row-wise RMSNorm kernel (for non-quantized RMSNorm epilogue)
__global__ void rmsnorm_row_kernel(
    const __nv_bfloat16* __restrict__ in_out_src,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_bf16,
    int64_t M,
    int64_t N,
    float eps) {
  extern __shared__ float s_reduce[];
  pdl_wait();
  const int64_t row = blockIdx.x;
  if (row >= M) {
    pdl_trigger();
    return;
  }

  float sq_sum = 0.0f;
  for (int64_t col = threadIdx.x; col < N; col += blockDim.x) {
    float v = __bfloat162float(in_out_src[row * N + col]);
    sq_sum += v * v;
  }
  s_reduce[threadIdx.x] = sq_sum;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      s_reduce[threadIdx.x] += s_reduce[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float inv_rms = rsqrtf(s_reduce[0] / static_cast<float>(N) + eps);
  for (int64_t col = threadIdx.x; col < N; col += blockDim.x) {
    float v = __bfloat162float(in_out_src[row * N + col]) * inv_rms;
    if (norm_w != nullptr) {
      v *= __bfloat162float(norm_w[col]);
    }
    out_bf16[row * N + col] = __float2bfloat16_rn(v);
  }
  __syncthreads();
  pdl_trigger();
}

}  // namespace

namespace {

__device__ __forceinline__ uint32_t gemm_su32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void gemm_cp16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(gemm_su32(dst)), "l"(src));
}
__device__ __forceinline__ void gemm_ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(gemm_su32(p)));
}
__device__ __forceinline__ void gemm_mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int BN, int STAGES>
__global__ void __launch_bounds__(128) m16_mma_bf16_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ C,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    int epilogue,
    int has_bias,
    int has_residual) {
#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  constexpr int BK = 64;
  constexpr int S_STR = BK + 8;
  __shared__ __nv_bfloat16 sm_A[STAGES][16][S_STR];
  __shared__ __nv_bfloat16 sm_B[STAGES][BN][S_STR];
  __shared__ float sm_red[4][16][BN + 4];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * BN;
  const int64_t m_base = static_cast<int64_t>(blockIdx.y) * 16;
  const int m_rows = static_cast<int>(min(static_cast<int64_t>(16), M - m_base));
  if (n0 >= N || m_rows <= 0) {
    pdl_trigger();
    return;
  }

  constexpr int NA = BN / 8;
  float acc[NA][4];
#pragma unroll
  for (int b = 0; b < NA; ++b) {
    acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;
  }

  auto issue_stage = [&](int st, int64_t k0) {
    for (int i = tid; i < 16 * (BK / 8); i += 128) {
      const int r = i / (BK / 8);
      const int kv = (i % (BK / 8)) * 8;
      if (r < m_rows) {
        gemm_cp16(&sm_A[st][r][kv], A + (m_base + r) * K + k0 + kv);
      } else {
        *reinterpret_cast<uint4*>(&sm_A[st][r][kv]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    for (int i = tid; i < BN * (BK / 8); i += 128) {
      const int c = i / (BK / 8);
      const int kv = (i % (BK / 8)) * 8;
      if (n0 + c < N) {
        gemm_cp16(&sm_B[st][c][kv], B + (n0 + c) * K + k0 + kv);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  const int64_t ntiles = K / BK;
  for (int s = 0; s < STAGES - 1 && s < ntiles; ++s) {
    issue_stage(s, static_cast<int64_t>(s) * BK);
  }

  for (int64_t t = 0; t < ntiles; ++t) {
    const int st = static_cast<int>(t % STAGES);
    const int64_t nxt = t + STAGES - 1;
    if (nxt < ntiles) {
      issue_stage(static_cast<int>(nxt % STAGES), nxt * BK);
      asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2));
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::);
    }
    __syncthreads();

    const int k0 = warp * 16;
    uint32_t af[4];
    gemm_ldsm_x4(af, &sm_A[st][lane & 15][k0 + ((lane >> 4) << 3)]);
#pragma unroll
    for (int b = 0; b < NA; b += 2) {
      uint32_t bf[4];
      gemm_ldsm_x4(bf, &sm_B[st][b * 8 + (lane & 15)][k0 + ((lane >> 4) << 3)]);
      gemm_mma16816(acc[b], af, bf[0], bf[2]);
      gemm_mma16816(acc[b + 1], af, bf[1], bf[3]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int b = 0; b < NA; ++b) {
    const int r = lane >> 2;
    const int c = b * 8 + (lane & 3) * 2;
    *reinterpret_cast<float2*>(&sm_red[warp][r][c]) = make_float2(acc[b][0], acc[b][1]);
    *reinterpret_cast<float2*>(&sm_red[warp][r + 8][c]) = make_float2(acc[b][2], acc[b][3]);
  }
  __syncthreads();

  for (int i = tid; i < m_rows * BN; i += 128) {
    const int r = i / BN;
    const int c = i % BN;
    const int64_t row = m_base + r;
    const int64_t col = n0 + c;
    if (col < N) {
      float val = (sm_red[0][r][c] + sm_red[1][r][c] + sm_red[2][r][c] + sm_red[3][r][c]) * alpha;
      if (has_bias && bias != nullptr) {
        val += __bfloat162float(bias[col]);
      }
      val = apply_pointwise_epilogue(val, epilogue);
      if (epilogue == LASER_EPILOGUE_RESIDUAL_ADD && has_residual && residual != nullptr) {
        val += __bfloat162float(residual[row * N + col]);
      }
      C[row * N + col] = __float2bfloat16_rn(val);
    }
  }
  __syncthreads();
  pdl_trigger();
}

template <int WARPS_PER_CTA, int RPT>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32) gemv_w8a16_mxfp8_rpt_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_fp8_e4m3* __restrict__ B_fp8,
    const uint8_t* __restrict__ SFB,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ C,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    int sf_layout,
    int epilogue,
    int has_bias,
    int has_residual) {
  pdl_wait();
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t m = static_cast<int64_t>(blockIdx.y);
  const int64_t row0 = (static_cast<int64_t>(blockIdx.x) * WARPS_PER_CTA + warp) * RPT;
  if (m < M && row0 < N) {
    const uint4* __restrict__ a4 = reinterpret_cast<const uint4*>(A + m * K);
    const int64_t k8 = K >> 3;
    const int64_t num_k_blks = K >> 5;
    float acc[RPT];
#pragma unroll
    for (int r = 0; r < RPT; ++r) acc[r] = 0.0f;

    for (int64_t i = lane; i < k8; i += 32) {
      const uint4 va = __ldg(&a4[i]);
      const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&va);
      float2 fa[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) fa[j] = __bfloat1622float2(pa[j]);
      const int64_t k_blk = i >> 2;

#pragma unroll
      for (int r = 0; r < RPT; ++r) {
        if (row0 + r < N) {
          const uint2 vb = __ldg(reinterpret_cast<const uint2*>(B_fp8 + (row0 + r) * K) + i);
          const __nv_fp8_e4m3* pb = reinterpret_cast<const __nv_fp8_e4m3*>(&vb);
          const float sb = decode_e8m0(SFB[sf_offset(row0 + r, k_blk, num_k_blks, sf_layout)]);
          float sub = 0.0f;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            sub = fmaf(fa[j].x, static_cast<float>(pb[2 * j]), sub);
            sub = fmaf(fa[j].y, static_cast<float>(pb[2 * j + 1]), sub);
          }
          acc[r] = fmaf(sub, sb, acc[r]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < RPT; ++r) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
      }
      if (lane == 0 && (row0 + r) < N) {
        const int64_t col = row0 + r;
        float val = acc[r] * alpha;
        if (has_bias && bias != nullptr) {
          val += __bfloat162float(bias[col]);
        }
        val = apply_pointwise_epilogue(val, epilogue);
        if (epilogue == LASER_EPILOGUE_RESIDUAL_ADD && has_residual && residual != nullptr) {
          val += __bfloat162float(residual[m * N + col]);
        }
        C[m * N + col] = __float2bfloat16_rn(val);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

template <int WARPS_PER_CTA, int RPT>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32) gemv_w4a16_nvfp4_rpt_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ B_fp4,
    const uint8_t* __restrict__ SFB,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ C,
    int64_t M,
    int64_t N,
    int64_t K,
    float effective_alpha,
    int sf_layout,
    int epilogue,
    int has_bias,
    int has_residual) {
  pdl_wait();
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t m = static_cast<int64_t>(blockIdx.y);
  const int64_t row0 = (static_cast<int64_t>(blockIdx.x) * WARPS_PER_CTA + warp) * RPT;
  if (m < M && row0 < N) {
    const uint4* __restrict__ a4 = reinterpret_cast<const uint4*>(A + m * K);
    const int64_t k8 = K >> 3;
    const int64_t packed_k = K >> 1;
    const int64_t num_k_blks = K >> 4;
    float acc[RPT];
#pragma unroll
    for (int r = 0; r < RPT; ++r) acc[r] = 0.0f;

    for (int64_t i = lane; i < k8; i += 32) {
      const uint4 va = __ldg(&a4[i]);
      const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&va);
      float2 fa[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) fa[j] = __bfloat1622float2(pa[j]);
      const int64_t k_blk = i >> 1;

#pragma unroll
      for (int r = 0; r < RPT; ++r) {
        if (row0 + r < N) {
          const uint32_t vb = __ldg(reinterpret_cast<const uint32_t*>(B_fp4 + (row0 + r) * packed_k) + i);
          const float sb = decode_ue4m3(SFB[sf_offset(row0 + r, k_blk, num_k_blks, sf_layout)]);
          float sub = 0.0f;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint8_t lo = static_cast<uint8_t>((vb >> (j * 8)) & 0xFu);
            const uint8_t hi = static_cast<uint8_t>((vb >> (j * 8 + 4)) & 0xFu);
            sub = fmaf(fa[j].x, decode_e2m1_nibble(lo), sub);
            sub = fmaf(fa[j].y, decode_e2m1_nibble(hi), sub);
          }
          acc[r] = fmaf(sub, sb, acc[r]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < RPT; ++r) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
      }
      if (lane == 0 && (row0 + r) < N) {
        const int64_t col = row0 + r;
        float val = acc[r] * effective_alpha;
        if (has_bias && bias != nullptr) {
          val += __bfloat162float(bias[col]);
        }
        val = apply_pointwise_epilogue(val, epilogue);
        if (epilogue == LASER_EPILOGUE_RESIDUAL_ADD && has_residual && residual != nullptr) {
          val += __bfloat162float(residual[m * N + col]);
        }
        C[m * N + col] = __float2bfloat16_rn(val);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

template <int WARPS_PER_CTA, int RPT>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32) gemv_bf16_rpt_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ C,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    int epilogue,
    int has_bias,
    int has_residual) {
  pdl_wait();
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t m = static_cast<int64_t>(blockIdx.y);
  const int64_t row0 = (static_cast<int64_t>(blockIdx.x) * WARPS_PER_CTA + warp) * RPT;
  if (m < M && row0 < N) {
    const uint4* __restrict__ a4 = reinterpret_cast<const uint4*>(A + m * K);
    const int64_t k8 = K >> 3;
    float acc[RPT];
#pragma unroll
    for (int r = 0; r < RPT; ++r) acc[r] = 0.0f;

    for (int64_t i = lane; i < k8; i += 32) {
      const uint4 va = __ldg(&a4[i]);
      const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&va);
      float2 fa[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) fa[j] = __bfloat1622float2(pa[j]);

#pragma unroll
      for (int r = 0; r < RPT; ++r) {
        if (row0 + r < N) {
          const uint4 vb = __ldg(reinterpret_cast<const uint4*>(B + (row0 + r) * K) + i);
          const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&vb);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 fb = __bfloat1622float2(pb[j]);
            acc[r] = fmaf(fa[j].x, fb.x, acc[r]);
            acc[r] = fmaf(fa[j].y, fb.y, acc[r]);
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < RPT; ++r) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
      }
      if (lane == 0 && (row0 + r) < N) {
        const int64_t col = row0 + r;
        float val = acc[r] * alpha;
        if (has_bias && bias != nullptr) {
          val += __bfloat162float(bias[col]);
        }
        val = apply_pointwise_epilogue(val, epilogue);
        if (epilogue == LASER_EPILOGUE_RESIDUAL_ADD && has_residual && residual != nullptr) {
          val += __bfloat162float(residual[m * N + col]);
        }
        C[m * N + col] = __float2bfloat16_rn(val);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

__global__ void gelu_inplace_bf16_vec8_kernel(__nv_bfloat16* __restrict__ out, int64_t total_u4) {
  pdl_wait();
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kGeluCoeff = 0.044715f;
  if (idx < total_u4) {
    uint4* u4_ptr = reinterpret_cast<uint4*>(out);
    uint4 v = u4_ptr[idx];
    __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __bfloat1622float2(p2[i]);
      const float t0 = tanhf(kSqrt2OverPi * (f.x + kGeluCoeff * f.x * f.x * f.x));
      const float t1 = tanhf(kSqrt2OverPi * (f.y + kGeluCoeff * f.y * f.y * f.y));
      f.x = 0.5f * f.x * (1.0f + t0);
      f.y = 0.5f * f.y * (1.0f + t1);
      p2[i] = __float22bfloat162_rn(f);
    }
    u4_ptr[idx] = v;
  }
  __syncthreads();
  pdl_trigger();
}

__global__ void gelu_inplace_bf16_kernel(__nv_bfloat16* __restrict__ out, int64_t total_elems) {
  pdl_wait();
  const int64_t vec_elems = total_elems / 2;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kGeluCoeff = 0.044715f;
  if (idx < vec_elems) {
    __nv_bfloat162* vec_ptr = reinterpret_cast<__nv_bfloat162*>(out);
    float2 f = __bfloat1622float2(vec_ptr[idx]);
    float t0 = tanhf(kSqrt2OverPi * (f.x + kGeluCoeff * f.x * f.x * f.x));
    float t1 = tanhf(kSqrt2OverPi * (f.y + kGeluCoeff * f.y * f.y * f.y));
    f.x = 0.5f * f.x * (1.0f + t0);
    f.y = 0.5f * f.y * (1.0f + t1);
    vec_ptr[idx] = __float22bfloat162_rn(f);
  } else if (idx == vec_elems && (total_elems & 1)) {
    const int64_t tail = total_elems - 1;
    float v = __bfloat162float(out[tail]);
    float t = tanhf(kSqrt2OverPi * (v + kGeluCoeff * v * v * v));
    out[tail] = __float2bfloat16_rn(0.5f * v * (1.0f + t));
  }
  __syncthreads();
  pdl_trigger();
}

__global__ void gelu_fp32_to_bf16_vec8_kernel(
    const float* __restrict__ src_f32,
    const __nv_bfloat16* __restrict__ bias_bf16,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t total_u4,
    int64_t N) {
  pdl_wait();
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kGeluCoeff = 0.044715f;
  if (idx < total_u4) {
    const float4* f4_ptr = reinterpret_cast<const float4*>(src_f32);
    float4 a = f4_ptr[idx * 2];
    float4 b = f4_ptr[idx * 2 + 1];
    if (bias_bf16 != nullptr) {
      const int64_t col_u4 = (idx * 8) % N;
      const uint4 bv = *reinterpret_cast<const uint4*>(bias_bf16 + col_u4);
      const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&bv);
      const float2 b0 = __bfloat1622float2(pb[0]);
      const float2 b1 = __bfloat1622float2(pb[1]);
      const float2 b2 = __bfloat1622float2(pb[2]);
      const float2 b3 = __bfloat1622float2(pb[3]);
      a.x += b0.x; a.y += b0.y; a.z += b1.x; a.w += b1.y;
      b.x += b2.x; b.y += b2.y; b.z += b3.x; b.w += b3.y;
    }
    auto gelu1 = [](float x) -> float {
      const float z = kSqrt2OverPi * (x + kGeluCoeff * x * x * x);
      return 0.5f * x * (1.0f + tanhf(z));
    };
    uint4 out_u4;
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out_u4);
    po[0] = __floats2bfloat162_rn(gelu1(a.x), gelu1(a.y));
    po[1] = __floats2bfloat162_rn(gelu1(a.z), gelu1(a.w));
    po[2] = __floats2bfloat162_rn(gelu1(b.x), gelu1(b.y));
    po[3] = __floats2bfloat162_rn(gelu1(b.z), gelu1(b.w));
    reinterpret_cast<uint4*>(dst_bf16)[idx] = out_u4;
  }
  __syncthreads();
  pdl_trigger();
}

__global__ void gelu_fp32_to_bf16_kernel(
    const float* __restrict__ src_f32,
    const __nv_bfloat16* __restrict__ bias_bf16,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t total_elems,
    int64_t N) {
  pdl_wait();
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kGeluCoeff = 0.044715f;
  if (idx < total_elems) {
    float x = src_f32[idx];
    if (bias_bf16 != nullptr) x += __bfloat162float(bias_bf16[idx % N]);
    const float z = kSqrt2OverPi * (x + kGeluCoeff * x * x * x);
    dst_bf16[idx] = __float2bfloat16_rn(0.5f * x * (1.0f + tanhf(z)));
  }
  __syncthreads();
  pdl_trigger();
}

__global__ void silu_inplace_bf16_vec8_kernel(__nv_bfloat16* __restrict__ out, int64_t total_u4) {
  pdl_wait();
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < total_u4) {
    uint4* u4_ptr = reinterpret_cast<uint4*>(out);
    uint4 v = u4_ptr[idx];
    __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(p2[i]);
      p2[i] = __floats2bfloat162_rn(f.x / (1.0f + expf(-f.x)), f.y / (1.0f + expf(-f.y)));
    }
    u4_ptr[idx] = v;
  }
  __syncthreads();
  pdl_trigger();
}

__global__ void silu_inplace_bf16_kernel(__nv_bfloat16* __restrict__ out, int64_t total_elems) {
  pdl_wait();
  const int64_t vec_elems = total_elems / 2;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < vec_elems) {
    __nv_bfloat162* vec_ptr = reinterpret_cast<__nv_bfloat162*>(out);
    __nv_bfloat162 v = vec_ptr[idx];
    float x0 = __bfloat162float(__low2bfloat16(v));
    float x1 = __bfloat162float(__high2bfloat16(v));
    float y0 = x0 / (1.0f + expf(-x0));
    float y1 = x1 / (1.0f + expf(-x1));
    vec_ptr[idx] = __floats2bfloat162_rn(y0, y1);
  }
  if (idx == 0 && (total_elems & 1LL)) {
    const int64_t last = total_elems - 1;
    float x = __bfloat162float(out[last]);
    out[last] = __float2bfloat16_rn(x / (1.0f + expf(-x)));
  }
  __syncthreads();
  pdl_trigger();
}

__global__ void gelu_inplace_f32_kernel(float* __restrict__ out, int64_t total_elems) {
  pdl_wait();
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kGeluCoeff = 0.044715f;
  if (idx < total_elems) {
    float v = out[idx];
    float t = tanhf(kSqrt2OverPi * (v + kGeluCoeff * v * v * v));
    out[idx] = 0.5f * v * (1.0f + t);
  }
  __syncthreads();
  pdl_trigger();
}

__global__ void silu_inplace_f32_kernel(float* __restrict__ out, int64_t total_elems) {
  pdl_wait();
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < total_elems) {
    float v = out[idx];
    out[idx] = v / (1.0f + expf(-v));
  }
  __syncthreads();
  pdl_trigger();
}

__global__ void add_bias_bf16_to_f32_kernel(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ bias,
    int64_t total_elems,
    int64_t N,
    int apply_gelu,
    int apply_silu) {
  pdl_wait();
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < total_elems) {
    float v = out[idx] + __bfloat162float(bias[idx % N]);
    if (apply_gelu) {
      constexpr float kSqrt2OverPi = 0.7978845608028654f;
      constexpr float kGeluCoeff = 0.044715f;
      v = 0.5f * v * (1.0f + tanhf(kSqrt2OverPi * (v + kGeluCoeff * v * v * v)));
    } else if (apply_silu) {
      v = v / (1.0f + expf(-v));
    }
    out[idx] = v;
  }
  __syncthreads();
  pdl_trigger();
}

constexpr size_t kCublasLtWorkspaceBytes = 48ULL * 1024ULL * 1024ULL;

struct CublasLtAlgoKey {
  int64_t m;
  int64_t n;
  int64_t k;
  int32_t precision;
  uint32_t epilogue_lt;
  uint8_t has_bias;
  uint8_t has_residual;
  uint8_t sf_a_valid;
  uint8_t align_mask;
  uint8_t c_is_f32;
  uint8_t d_is_f32;

  bool operator==(const CublasLtAlgoKey& o) const {
    return m == o.m && n == o.n && k == o.k && precision == o.precision &&
           epilogue_lt == o.epilogue_lt && has_bias == o.has_bias &&
           has_residual == o.has_residual && sf_a_valid == o.sf_a_valid &&
           align_mask == o.align_mask && c_is_f32 == o.c_is_f32 &&
           d_is_f32 == o.d_is_f32;
  }
};

struct CublasLtAlgoKeyHash {
  size_t operator()(const CublasLtAlgoKey& k) const {
    uint64_t h = static_cast<uint64_t>(k.m) * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<uint64_t>(k.n) * 0xbf58476d1ce4e5b9ULL + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= static_cast<uint64_t>(k.k) * 0x94d049bb133111ebULL + 0x9e3779b9 + (h << 6) + (h >> 2);
    uint64_t flags = (static_cast<uint64_t>(k.precision) << 40) |
                     (static_cast<uint64_t>(k.epilogue_lt) << 16) |
                     (static_cast<uint64_t>(k.has_bias) << 8) |
                     (static_cast<uint64_t>(k.has_residual) << 9) |
                     (static_cast<uint64_t>(k.sf_a_valid) << 10) |
                     (static_cast<uint64_t>(k.c_is_f32) << 11) |
                     (static_cast<uint64_t>(k.d_is_f32) << 12) |
                     static_cast<uint64_t>(k.align_mask);
    return static_cast<size_t>(h ^ flags);
  }
};

struct CublasLtCachedAlgo {
  bool found = false;
  bool need_post_gelu = false;
  bool need_post_bias = false;
  bool need_f32_tmp = false;
  cublasLtMatmulAlgo_t algo{};
};

struct CublasLtRuntimeState {
  static constexpr int kWorkspacePoolSize = 8;
  struct WorkspaceSlot {
    cudaStream_t stream = nullptr;
    void* ptr = nullptr;
  };
  std::once_flag init_once;
  cublasLtHandle_t handle = nullptr;
  void* workspace = nullptr;
  WorkspaceSlot ws_pool[kWorkspacePoolSize]{};
  std::mutex ws_mu;
  float* device_one_f32 = nullptr;
  std::mutex cache_mu;
  std::unordered_map<CublasLtAlgoKey, CublasLtCachedAlgo, CublasLtAlgoKeyHash> algo_cache;
  bool ready = false;
};

CublasLtRuntimeState& cublaslt_state() {
  static CublasLtRuntimeState state;
  return state;
}

__device__ __forceinline__ uint32_t m16_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void m16_cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(m16_smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void m16_ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(m16_smem_u32(p)));
}
__device__ __forceinline__ void m16_ldsm_x2(uint32_t (&r)[2], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1]) : "r"(m16_smem_u32(p)));
}
__device__ __forceinline__ void m16_mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ size_t m16_sf_offset_128x4(int row, int k_grp, int k_grps_total) {
  const size_t row_blk = static_cast<size_t>(row >> 7);
  const size_t row_in = static_cast<size_t>(row & 127);
  const size_t r32 = row_in & 31;
  const size_t m4 = row_in >> 5;
  const size_t k_blk = static_cast<size_t>(k_grp >> 2);
  const size_t k_in = static_cast<size_t>(k_grp & 3);
  const size_t num_k_blks = static_cast<size_t>((k_grps_total + 3) >> 2);
  return ((row_blk * num_k_blks + k_blk) << 9) + (r32 << 4) + (m4 << 2) + k_in;
}
__device__ __forceinline__ float m16_ue8m0_to_float(uint8_t e) {
  if (e == 255) return 0.0f;
  return __uint_as_float(static_cast<uint32_t>(e) << 23);
}
__device__ __forceinline__ float m16_ue4m3_to_float(uint8_t u) {
  return decode_ue4m3(u);
}
__device__ __forceinline__ float m16_e2m1_nib_to_float(uint8_t nib) {
  static constexpr float LUT[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return LUT[nib & 15];
}
__device__ __forceinline__ float m16_apply_epi(float v, int epi) {
  if (epi == LASER_EPILOGUE_GELU) {
    return 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
  } else if (epi == LASER_EPILOGUE_SILU) {
    return v / (1.0f + expf(-v));
  }
  return v;
}

template <int BN, int BK, int STAGES>
__global__ void __launch_bounds__(128) m16_mma_bf16_bk_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ res,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, float alpha, int epi, int use_bias, int use_res) {
  pdl_wait();
  constexpr int S_STR = BK + 8;
  __shared__ __nv_bfloat16 sm_A[STAGES][16][S_STR];
  __shared__ __nv_bfloat16 sm_B[STAGES][BN][S_STR];
  __shared__ float sm_red[4][16][BN + 4];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n0 = blockIdx.x * BN;
  const int m_base = blockIdx.y * 16;
  const int m_rows = min(16, M - m_base);
  if (n0 >= N || m_rows <= 0) {
    pdl_trigger();
    return;
  }

  constexpr int NA = BN / 8;
  float acc[NA][4];
#pragma unroll
  for (int b = 0; b < NA; ++b) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;

  auto issue_stage = [&](int st, int k0) {
    for (int i = tid; i < 16 * (BK / 8); i += 128) {
      int r = i / (BK / 8), kv = (i % (BK / 8)) * 8;
      if (r < m_rows) m16_cp_async16(&sm_A[st][r][kv], A + static_cast<int64_t>(m_base + r) * K + k0 + kv);
      else *reinterpret_cast<uint4*>(&sm_A[st][r][kv]) = make_uint4(0, 0, 0, 0);
    }
    for (int i = tid; i < BN * (BK / 8); i += 128) {
      int c = i / (BK / 8), kv = (i % (BK / 8)) * 8;
      if (n0 + c < N) m16_cp_async16(&sm_B[st][c][kv], B + static_cast<int64_t>(n0 + c) * K + k0 + kv);
      else *reinterpret_cast<uint4*>(&sm_B[st][c][kv]) = make_uint4(0, 0, 0, 0);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  const int ntiles = K / BK;
  const int pre = min(STAGES - 1, ntiles);
  for (int s = 0; s < pre; ++s) issue_stage(s, s * BK);

  for (int t = 0; t < ntiles; ++t) {
    const int st = t % STAGES;
    const int nxt = t + STAGES - 1;
    if (nxt < ntiles) issue_stage(nxt % STAGES, nxt * BK);
    if (nxt < ntiles) {
      asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2));
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::);
    }
    __syncthreads();

    constexpr int K_SUB = BK / 64;
#pragma unroll
    for (int ks = 0; ks < K_SUB; ++ks) {
      const int k0 = warp * 16 + ks * 64;
      uint32_t af[4];
      m16_ldsm_x4(af, &sm_A[st][lane % 16][k0 + (lane / 16) * 8]);
      if constexpr (NA == 1) {
        uint32_t bf[2];
        m16_ldsm_x2(bf, &sm_B[st][lane % 8][k0 + ((lane / 8) & 1) * 8]);
        m16_mma16816(acc[0], af, bf[0], bf[1]);
      } else {
#pragma unroll
        for (int b = 0; b < NA; b += 2) {
          uint32_t bf[4];
          m16_ldsm_x4(bf, &sm_B[st][b * 8 + (lane % 16)][k0 + (lane / 16) * 8]);
          m16_mma16816(acc[b], af, bf[0], bf[2]);
          m16_mma16816(acc[b + 1], af, bf[1], bf[3]);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int b = 0; b < NA; ++b) {
    int r = lane >> 2, c = b * 8 + (lane & 3) * 2;
    *reinterpret_cast<float2*>(&sm_red[warp][r][c]) = make_float2(acc[b][0], acc[b][1]);
    *reinterpret_cast<float2*>(&sm_red[warp][r + 8][c]) = make_float2(acc[b][2], acc[b][3]);
  }
  __syncthreads();
  for (int i = tid; i < m_rows * BN; i += 128) {
    int r = i / BN, c = i % BN;
    int row = m_base + r;
    if (n0 + c < N) {
      float v = alpha * (sm_red[0][r][c] + sm_red[1][r][c] + sm_red[2][r][c] + sm_red[3][r][c]);
      if (use_bias && bias != nullptr) v += __bfloat162float(bias[n0 + c]);
      v = m16_apply_epi(v, epi);
      if (use_res && res != nullptr) v += __bfloat162float(res[static_cast<int64_t>(row) * N + n0 + c]);
      C[static_cast<int64_t>(row) * N + n0 + c] = __float2bfloat16_rn(v);
    }
  }
  __syncthreads();
  pdl_trigger();
}

template <int BN, int STAGES>
__global__ void __launch_bounds__(128) m16_mma_w8a16_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ sfb,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ res,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, float alpha, int sf_layout, int epi, int use_bias, int use_res) {
  pdl_wait();
  constexpr int BK = 64;
  constexpr int S_STR = BK + 8;
  __shared__ __nv_bfloat16 sm_A[STAGES][16][S_STR];
  __shared__ __nv_bfloat16 sm_B[BN][S_STR];
  __shared__ uint8_t sm_Bq[STAGES][BN][BK];
  __shared__ float sm_red[4][16][BN + 4];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n0 = blockIdx.x * BN;
  const int m_base = blockIdx.y * 16;
  const int m_rows = min(16, M - m_base);
  if (n0 >= N || m_rows <= 0) {
    pdl_trigger();
    return;
  }

  constexpr int NA = BN / 8;
  float acc[NA][4];
#pragma unroll
  for (int b = 0; b < NA; ++b) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;

  auto issue_stage = [&](int st, int k0) {
    for (int i = tid; i < 16 * (BK / 8); i += 128) {
      int r = i / (BK / 8), kv = (i % (BK / 8)) * 8;
      if (r < m_rows) m16_cp_async16(&sm_A[st][r][kv], A + static_cast<int64_t>(m_base + r) * K + k0 + kv);
      else *reinterpret_cast<uint4*>(&sm_A[st][r][kv]) = make_uint4(0, 0, 0, 0);
    }
    for (int i = tid; i < BN * (BK / 16); i += 128) {
      int c = i / (BK / 16), kv = (i % (BK / 16)) * 16;
      if (n0 + c < N) m16_cp_async16(&sm_Bq[st][c][kv], B + static_cast<int64_t>(n0 + c) * K + k0 + kv);
      else *reinterpret_cast<uint4*>(&sm_Bq[st][c][kv]) = make_uint4(0, 0, 0, 0);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  const int ntiles = K / BK;
  const int k_grps_total = K >> 5;
  const int pre = min(STAGES - 1, ntiles);
  for (int s = 0; s < pre; ++s) issue_stage(s, s * BK);

  for (int t = 0; t < ntiles; ++t) {
    const int st = t % STAGES;
    const int nxt = t + STAGES - 1;
    if (nxt < ntiles) issue_stage(nxt % STAGES, nxt * BK);
    if (nxt < ntiles) {
      asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2));
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::);
    }
    __syncthreads();

    if (tid < BN * (BK / 8)) {
      int c = tid >> 3;
      int kv = (tid & 7) << 3;
      int kg = (t << 1) + (kv >> 5);
      size_t sf_off = (sf_layout == LASER_SF_SWIZZLED_128X4)
          ? m16_sf_offset_128x4(n0 + c, kg, k_grps_total)
          : (static_cast<size_t>(n0 + c) * k_grps_total + kg);
      float sc = (n0 + c < N) ? m16_ue8m0_to_float(sfb[sf_off]) : 0.f;
      uint2 q8 = *reinterpret_cast<const uint2*>(&sm_Bq[st][c][kv]);
      uint8_t* bytes = reinterpret_cast<uint8_t*>(&q8);
      __nv_bfloat16 out8[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(bytes[j]), __NV_E4M3);
        out8[j] = __float2bfloat16(__half2float(*reinterpret_cast<__half*>(&hr)) * sc);
      }
      *reinterpret_cast<uint4*>(&sm_B[c][kv]) = *reinterpret_cast<uint4*>(out8);
    }
    __syncthreads();

    const int k0 = warp * 16;
    uint32_t af[4];
    m16_ldsm_x4(af, &sm_A[st][lane % 16][k0 + (lane / 16) * 8]);
#pragma unroll
    for (int b = 0; b < NA; b += 2) {
      uint32_t bf[4];
      m16_ldsm_x4(bf, &sm_B[b * 8 + (lane % 16)][k0 + (lane / 16) * 8]);
      m16_mma16816(acc[b], af, bf[0], bf[2]);
      m16_mma16816(acc[b + 1], af, bf[1], bf[3]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int b = 0; b < NA; ++b) {
    int r = lane >> 2, c = b * 8 + (lane & 3) * 2;
    *reinterpret_cast<float2*>(&sm_red[warp][r][c]) = make_float2(acc[b][0], acc[b][1]);
    *reinterpret_cast<float2*>(&sm_red[warp][r + 8][c]) = make_float2(acc[b][2], acc[b][3]);
  }
  __syncthreads();
  for (int i = tid; i < m_rows * BN; i += 128) {
    int r = i / BN, c = i % BN;
    int row = m_base + r;
    if (n0 + c < N) {
      float v = alpha * (sm_red[0][r][c] + sm_red[1][r][c] + sm_red[2][r][c] + sm_red[3][r][c]);
      if (use_bias && bias != nullptr) v += __bfloat162float(bias[n0 + c]);
      v = m16_apply_epi(v, epi);
      if (use_res && res != nullptr) v += __bfloat162float(res[static_cast<int64_t>(row) * N + n0 + c]);
      C[static_cast<int64_t>(row) * N + n0 + c] = __float2bfloat16_rn(v);
    }
  }
  __syncthreads();
  pdl_trigger();
}

template <int BN, int STAGES>
__global__ void __launch_bounds__(128) m16_mma_w4a16_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ sfb,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ res,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K, float alpha, int sf_layout, int epi, int use_bias, int use_res) {
  pdl_wait();
  constexpr int BK = 64;
  constexpr int S_STR = BK + 8;
  __shared__ __nv_bfloat16 sm_A[STAGES][16][S_STR];
  __shared__ __nv_bfloat16 sm_B[BN][S_STR];
  __shared__ uint8_t sm_Bq[STAGES][BN][BK / 2];
  __shared__ float sm_red[4][16][BN + 4];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n0 = blockIdx.x * BN;
  const int m_base = blockIdx.y * 16;
  const int m_rows = min(16, M - m_base);
  if (n0 >= N || m_rows <= 0) {
    pdl_trigger();
    return;
  }

  constexpr int NA = BN / 8;
  float acc[NA][4];
#pragma unroll
  for (int b = 0; b < NA; ++b) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;

  auto issue_stage = [&](int st, int k0) {
    for (int i = tid; i < 16 * (BK / 8); i += 128) {
      int r = i / (BK / 8), kv = (i % (BK / 8)) * 8;
      if (r < m_rows) m16_cp_async16(&sm_A[st][r][kv], A + static_cast<int64_t>(m_base + r) * K + k0 + kv);
      else *reinterpret_cast<uint4*>(&sm_A[st][r][kv]) = make_uint4(0, 0, 0, 0);
    }
    for (int i = tid; i < BN * (BK / 32); i += 128) {
      int c = i / (BK / 32), kvb = (i % (BK / 32)) * 16;
      if (n0 + c < N) m16_cp_async16(&sm_Bq[st][c][kvb], B + static_cast<int64_t>(n0 + c) * (K >> 1) + (k0 >> 1) + kvb);
      else *reinterpret_cast<uint4*>(&sm_Bq[st][c][kvb]) = make_uint4(0, 0, 0, 0);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  const int ntiles = K / BK;
  const int k_grps_total = K >> 4;
  const int pre = min(STAGES - 1, ntiles);
  for (int s = 0; s < pre; ++s) issue_stage(s, s * BK);

  for (int t = 0; t < ntiles; ++t) {
    const int st = t % STAGES;
    const int nxt = t + STAGES - 1;
    if (nxt < ntiles) issue_stage(nxt % STAGES, nxt * BK);
    if (nxt < ntiles) {
      asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2));
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::);
    }
    __syncthreads();

    if (tid < BN * (BK / 8)) {
      int c = tid >> 3;
      int kv = (tid & 7) << 3;
      int kg = (t << 2) + (kv >> 4);
      size_t sf_off = (sf_layout == LASER_SF_SWIZZLED_128X4)
          ? m16_sf_offset_128x4(n0 + c, kg, k_grps_total)
          : (static_cast<size_t>(n0 + c) * k_grps_total + kg);
      float sc = (n0 + c < N) ? m16_ue4m3_to_float(sfb[sf_off]) : 0.f;
      uint32_t q4 = *reinterpret_cast<const uint32_t*>(&sm_Bq[st][c][kv >> 1]);
      uint8_t* bytes = reinterpret_cast<uint8_t*>(&q4);
      __nv_bfloat16 out8[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        out8[2 * j]     = __float2bfloat16(m16_e2m1_nib_to_float(bytes[j] & 15) * sc);
        out8[2 * j + 1] = __float2bfloat16(m16_e2m1_nib_to_float(bytes[j] >> 4) * sc);
      }
      *reinterpret_cast<uint4*>(&sm_B[c][kv]) = *reinterpret_cast<uint4*>(out8);
    }
    __syncthreads();

    const int k0 = warp * 16;
    uint32_t af[4];
    m16_ldsm_x4(af, &sm_A[st][lane % 16][k0 + (lane / 16) * 8]);
#pragma unroll
    for (int b = 0; b < NA; b += 2) {
      uint32_t bf[4];
      m16_ldsm_x4(bf, &sm_B[b * 8 + (lane % 16)][k0 + (lane / 16) * 8]);
      m16_mma16816(acc[b], af, bf[0], bf[2]);
      m16_mma16816(acc[b + 1], af, bf[1], bf[3]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int b = 0; b < NA; ++b) {
    int r = lane >> 2, c = b * 8 + (lane & 3) * 2;
    *reinterpret_cast<float2*>(&sm_red[warp][r][c]) = make_float2(acc[b][0], acc[b][1]);
    *reinterpret_cast<float2*>(&sm_red[warp][r + 8][c]) = make_float2(acc[b][2], acc[b][3]);
  }
  __syncthreads();
  for (int i = tid; i < m_rows * BN; i += 128) {
    int r = i / BN, c = i % BN;
    int row = m_base + r;
    if (n0 + c < N) {
      float v = alpha * (sm_red[0][r][c] + sm_red[1][r][c] + sm_red[2][r][c] + sm_red[3][r][c]);
      if (use_bias && bias != nullptr) v += __bfloat162float(bias[n0 + c]);
      v = m16_apply_epi(v, epi);
      if (use_res && res != nullptr) v += __bfloat162float(res[static_cast<int64_t>(row) * N + n0 + c]);
      C[static_cast<int64_t>(row) * N + n0 + c] = __float2bfloat16_rn(v);
    }
  }
  __syncthreads();
  pdl_trigger();
}

}  // namespace

void init_cublaslt_workspace(int device_id) {
  auto& st = cublaslt_state();
  std::call_once(st.init_once, [device_id, &st]() {
    if (device_id >= 0) {
      (void)cudaSetDevice(device_id);
    }
    if (cublasLtCreate(&st.handle) != CUBLAS_STATUS_SUCCESS) {
      st.handle = nullptr;
      return;
    }
    if (cudaMalloc(&st.workspace, kCublasLtWorkspaceBytes) != cudaSuccess) {
      st.workspace = nullptr;
      cublasLtDestroy(st.handle);
      st.handle = nullptr;
      return;
    }
    st.ws_pool[0].stream = nullptr;
    st.ws_pool[0].ptr = st.workspace;
    if (cudaMalloc(reinterpret_cast<void**>(&st.device_one_f32), sizeof(float)) == cudaSuccess) {
      const float one = 1.0f;
      (void)cudaMemcpy(st.device_one_f32, &one, sizeof(float), cudaMemcpyHostToDevice);
    }
    st.ready = true;
  });
}

namespace {
void* get_cublaslt_workspace_for_stream(CublasLtRuntimeState& st, cudaStream_t stream) {
  if (stream == nullptr) return st.workspace;
  std::lock_guard<std::mutex> lock(st.ws_mu);
  for (int i = 0; i < CublasLtRuntimeState::kWorkspacePoolSize; ++i) {
    if (st.ws_pool[i].ptr != nullptr && st.ws_pool[i].stream == stream) {
      return st.ws_pool[i].ptr;
    }
  }
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  const bool is_capturing =
      (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
  if (!is_capturing) {
    for (int i = 1; i < CublasLtRuntimeState::kWorkspacePoolSize; ++i) {
      if (st.ws_pool[i].ptr == nullptr) {
        void* ws = nullptr;
        if (cudaMalloc(&ws, kCublasLtWorkspaceBytes) == cudaSuccess) {
          st.ws_pool[i].stream = stream;
          st.ws_pool[i].ptr = ws;
          return ws;
        }
        break;
      }
    }
  }
  return st.workspace;
}
}  // namespace

bool try_m16_mma_bf16_fallback_sm120(
    const void* a_ptr,
    const void* b_ptr,
    const void* bias_ptr,
    const void* residual_or_norm_w_ptr,
    void* out_ptr,
    const KernelShapeMeta& meta,
    int eff_prec,
    cudaStream_t stream) {
  const int64_t M = meta.M;
  const int64_t N = meta.N;
  const int64_t K = meta.K;
  if (eff_prec != LASER_PRECISION_BF16 || meta.dtype_out == LASER_DTYPE_FP32 ||
      M < 1 || M > 64 || N < 256 || K < 256 ||
      (K & 63) != 0 || (N & 15) != 0 || meta.epilogue == LASER_EPILOGUE_RMSNORM ||
      ((reinterpret_cast<uintptr_t>(a_ptr) & 15) != 0) ||
      ((reinterpret_cast<uintptr_t>(b_ptr) & 15) != 0)) {
    return false;
  }
  // For M > 16 with large N or activation epilogues (e.g. M=40 N=6144 epi=GELU),
  // SM120 cublasLt (+ FP32 GELU) is ~2x faster than non-split-K m16_mma_bf16.
  if (M > 16 &&
      (N >= 2048 || meta.epilogue == LASER_EPILOGUE_GELU || meta.epilogue == LASER_EPILOGUE_SILU)) {
    return false;
  }
  const unsigned m_tiles = static_cast<unsigned>((M + 15) / 16);
  const int use_bias_i = (meta.has_bias != 0 && bias_ptr != nullptr) ? 1 : 0;
  const int use_res_i =
      (meta.epilogue == LASER_EPILOGUE_RESIDUAL_ADD && meta.has_residual != 0 &&
       residual_or_norm_w_ptr != nullptr)
          ? 1
          : 0;
  if (M <= 32 && (meta.epilogue == LASER_EPILOGUE_NONE || meta.epilogue == LASER_EPILOGUE_RESIDUAL_ADD) &&
      (N & 31) == 0 && (K & 127) == 0 &&
      ((reinterpret_cast<uintptr_t>(out_ptr) & 3) == 0) &&
      (!use_bias_i || (reinterpret_cast<uintptr_t>(bias_ptr) & 3) == 0) &&
      (!use_res_i || (reinterpret_cast<uintptr_t>(residual_or_norm_w_ptr) & 3) == 0)) {
    if (laser_curated_bf16_skinny_sm120(
            a_ptr, b_ptr, use_bias_i ? bias_ptr : nullptr,
            use_res_i ? residual_or_norm_w_ptr : nullptr,
            out_ptr, M, N, K, meta.alpha, meta.use_pdl, static_cast<void*>(stream)) == cudaSuccess) {
      return true;
    }
  }
  cudaError_t merr = cudaSuccess;
  if (N <= 512) {
    dim3 grid(static_cast<unsigned>((N + 7) / 8), m_tiles);
    merr = launch_with_pdl(
        m16_mma_bf16_bk_kernel<8, 64, 3>, grid, dim3(128), 0, stream, meta.use_pdl,
        static_cast<const __nv_bfloat16*>(a_ptr),
        static_cast<const __nv_bfloat16*>(b_ptr),
        static_cast<const __nv_bfloat16*>(bias_ptr),
        static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr),
        static_cast<__nv_bfloat16*>(out_ptr),
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        meta.alpha, meta.epilogue, use_bias_i, use_res_i);
  } else if (N <= 2048 && (K & 127) == 0) {
    dim3 grid(static_cast<unsigned>((N + 15) / 16), m_tiles);
    merr = launch_with_pdl(
        m16_mma_bf16_bk_kernel<16, 128, 3>, grid, dim3(128), 0, stream, meta.use_pdl,
        static_cast<const __nv_bfloat16*>(a_ptr),
        static_cast<const __nv_bfloat16*>(b_ptr),
        static_cast<const __nv_bfloat16*>(bias_ptr),
        static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr),
        static_cast<__nv_bfloat16*>(out_ptr),
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        meta.alpha, meta.epilogue, use_bias_i, use_res_i);
  } else {
    dim3 grid(static_cast<unsigned>((N + 31) / 32), m_tiles);
    merr = launch_with_pdl(
        m16_mma_bf16_kernel<32, 3>, grid, dim3(128), 0, stream, meta.use_pdl,
        static_cast<const __nv_bfloat16*>(a_ptr),
        static_cast<const __nv_bfloat16*>(b_ptr),
        static_cast<const __nv_bfloat16*>(bias_ptr),
        static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr),
        static_cast<__nv_bfloat16*>(out_ptr),
        M, N, K, meta.alpha, meta.epilogue, use_bias_i, use_res_i);
  }
  return (merr == cudaSuccess);
}

static bool execute_matmul_sm120(
    bool vendorOnly,
    const void* a_ptr,
    const void* b_ptr,
    const void* sfa_ptr,
    const void* sfb_ptr,
    const void* bias_ptr,
    const void* residual_or_norm_w_ptr,
    void* out_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream) {
  const int64_t M = meta.M;
  const int64_t N = meta.N;
  const int64_t K = meta.K;

  if (M <= 0 || N <= 0 || K <= 0 || meta.quantize_out != 0 || meta.tile_config == 3) {
    return false;
  }
  if (a_ptr == nullptr || b_ptr == nullptr || out_ptr == nullptr) {
    return false;
  }

  int eff_prec = meta.precision_mode;
  if (eff_prec == LASER_PRECISION_BF16 && meta.mxfp8_inputs) {
    eff_prec = LASER_PRECISION_MXFP8;
  }

  if (!vendorOnly) {
    if (eff_prec == LASER_PRECISION_MXFP8 && meta.mxfp8_inputs == 0 &&
        meta.dtype_out != LASER_DTYPE_FP32 &&
        sfa_ptr == nullptr && sfb_ptr != nullptr && M <= 4 && N >= 256 && K >= 256 &&
        (K & 31) == 0 && meta.epilogue != LASER_EPILOGUE_RMSNORM &&
        ((reinterpret_cast<uintptr_t>(a_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(b_ptr) & 7) == 0)) {
      const int use_bias_i = (meta.has_bias != 0 && bias_ptr != nullptr) ? 1 : 0;
      const int use_res_i =
          (meta.epilogue == LASER_EPILOGUE_RESIDUAL_ADD && meta.has_residual != 0 &&
           residual_or_norm_w_ptr != nullptr)
              ? 1
              : 0;
      dim3 grid(static_cast<unsigned>((N + 7) / 8), static_cast<unsigned>(M));
      if (launch_with_pdl(
              gemv_w8a16_mxfp8_rpt_kernel<4, 2>, grid, dim3(128), 0, stream, meta.use_pdl,
              static_cast<const __nv_bfloat16*>(a_ptr),
              static_cast<const __nv_fp8_e4m3*>(b_ptr),
              static_cast<const uint8_t*>(sfb_ptr),
              static_cast<const __nv_bfloat16*>(bias_ptr),
              static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr),
              static_cast<__nv_bfloat16*>(out_ptr),
              M, N, K, meta.alpha, meta.sf_layout, meta.epilogue, use_bias_i, use_res_i) == cudaSuccess) {
        return true;
      }
    }

    if (eff_prec == LASER_PRECISION_NVFP4 && meta.mxfp8_inputs == 0 &&
        meta.dtype_out != LASER_DTYPE_FP32 &&
        sfa_ptr == nullptr && sfb_ptr != nullptr && M <= 4 && N >= 256 && K >= 256 &&
        (K & 15) == 0 && meta.epilogue != LASER_EPILOGUE_RMSNORM &&
        ((reinterpret_cast<uintptr_t>(a_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(b_ptr) & 3) == 0)) {
      const int use_bias_i = (meta.has_bias != 0 && bias_ptr != nullptr) ? 1 : 0;
      const int use_res_i =
          (meta.epilogue == LASER_EPILOGUE_RESIDUAL_ADD && meta.has_residual != 0 &&
           residual_or_norm_w_ptr != nullptr)
              ? 1
              : 0;
      const float eff_alpha = meta.alpha * ((meta.global_scale > 0.0f) ? meta.global_scale : 1.0f);
      dim3 grid(static_cast<unsigned>((N + 7) / 8), static_cast<unsigned>(M));
      if (launch_with_pdl(
              gemv_w4a16_nvfp4_rpt_kernel<4, 2>, grid, dim3(128), 0, stream, meta.use_pdl,
              static_cast<const __nv_bfloat16*>(a_ptr),
              static_cast<const uint8_t*>(b_ptr),
              static_cast<const uint8_t*>(sfb_ptr),
              static_cast<const __nv_bfloat16*>(bias_ptr),
              static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr),
              static_cast<__nv_bfloat16*>(out_ptr),
              M, N, K, eff_alpha, meta.sf_layout, meta.epilogue, use_bias_i, use_res_i) == cudaSuccess) {
        return true;
      }
    }

    if (eff_prec == LASER_PRECISION_BF16 && meta.dtype_out != LASER_DTYPE_FP32 &&
        M <= 4 && N >= 256 && K >= 256 &&
        (K & 7) == 0 && meta.epilogue != LASER_EPILOGUE_RMSNORM &&
        ((reinterpret_cast<uintptr_t>(a_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(b_ptr) & 15) == 0)) {
      const int use_bias_i = (meta.has_bias != 0 && bias_ptr != nullptr) ? 1 : 0;
      const int use_res_i =
          (meta.epilogue == LASER_EPILOGUE_RESIDUAL_ADD && meta.has_residual != 0 &&
           residual_or_norm_w_ptr != nullptr)
              ? 1
              : 0;
      cudaError_t gerr = cudaSuccess;
      if (N >= 2048 || K >= 3072) {
        dim3 grid(static_cast<unsigned>((N + 7) / 8), static_cast<unsigned>(M));
        gerr = launch_with_pdl(
            gemv_bf16_rpt_kernel<4, 2>, grid, dim3(128), 0, stream, meta.use_pdl,
            static_cast<const __nv_bfloat16*>(a_ptr),
            static_cast<const __nv_bfloat16*>(b_ptr),
            static_cast<const __nv_bfloat16*>(bias_ptr),
            static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr),
            static_cast<__nv_bfloat16*>(out_ptr),
            M, N, K, meta.alpha, meta.epilogue, use_bias_i, use_res_i);
      } else {
        dim3 grid(static_cast<unsigned>((N + 1) / 2), static_cast<unsigned>(M));
        gerr = launch_with_pdl(
            gemv_bf16_rpt_kernel<2, 1>, grid, dim3(64), 0, stream, meta.use_pdl,
            static_cast<const __nv_bfloat16*>(a_ptr),
            static_cast<const __nv_bfloat16*>(b_ptr),
            static_cast<const __nv_bfloat16*>(bias_ptr),
            static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr),
            static_cast<__nv_bfloat16*>(out_ptr),
            M, N, K, meta.alpha, meta.epilogue, use_bias_i, use_res_i);
      }
      if (gerr == cudaSuccess) {
        return true;
      }
    }

    if (eff_prec == LASER_PRECISION_MXFP8 && M >= 1 && M <= 64 &&
        sfa_ptr == nullptr && sfb_ptr != nullptr && N >= 64 && K >= 256 &&
        (K & 63) == 0 && (N & 15) == 0 && meta.epilogue != LASER_EPILOGUE_RMSNORM &&
        meta.dtype_out != LASER_DTYPE_FP32 &&
        ((reinterpret_cast<uintptr_t>(a_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(b_ptr) & 15) == 0)) {
      const int use_bias_i = (meta.has_bias != 0 && bias_ptr != nullptr) ? 1 : 0;
      const int use_res_i =
          (meta.epilogue == LASER_EPILOGUE_RESIDUAL_ADD && meta.has_residual != 0 &&
           residual_or_norm_w_ptr != nullptr)
              ? 1
              : 0;
      dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + 15) / 16));
      if (launch_with_pdl(
              m16_mma_w8a16_mxfp8_kernel<16, 3>, grid, dim3(128), 0, stream, meta.use_pdl,
              static_cast<const __nv_bfloat16*>(a_ptr),
              static_cast<const uint8_t*>(b_ptr),
              static_cast<const uint8_t*>(sfb_ptr),
              static_cast<const __nv_bfloat16*>(bias_ptr),
              static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr),
              static_cast<__nv_bfloat16*>(out_ptr),
              static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
              meta.alpha, meta.sf_layout, meta.epilogue, use_bias_i, use_res_i) == cudaSuccess) {
        return true;
      }
    }

    if (eff_prec == LASER_PRECISION_NVFP4 && M >= 1 && M <= 64 &&
        sfa_ptr == nullptr && sfb_ptr != nullptr && N >= 64 && K >= 256 &&
        (K & 63) == 0 && (N & 15) == 0 && meta.epilogue != LASER_EPILOGUE_RMSNORM &&
        meta.dtype_out != LASER_DTYPE_FP32 &&
        ((reinterpret_cast<uintptr_t>(a_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(b_ptr) & 15) == 0)) {
      const int use_bias_i = (meta.has_bias != 0 && bias_ptr != nullptr) ? 1 : 0;
      const int use_res_i =
          (meta.epilogue == LASER_EPILOGUE_RESIDUAL_ADD && meta.has_residual != 0 &&
           residual_or_norm_w_ptr != nullptr)
              ? 1
              : 0;
      const float eff_alpha = meta.alpha * ((meta.global_scale > 0.0f) ? meta.global_scale : 1.0f);
      dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + 15) / 16));
      if (launch_with_pdl(
              m16_mma_w4a16_nvfp4_kernel<16, 3>, grid, dim3(128), 0, stream, meta.use_pdl,
              static_cast<const __nv_bfloat16*>(a_ptr),
              static_cast<const uint8_t*>(b_ptr),
              static_cast<const uint8_t*>(sfb_ptr),
              static_cast<const __nv_bfloat16*>(bias_ptr),
              static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr),
              static_cast<__nv_bfloat16*>(out_ptr),
              static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
              eff_alpha, meta.sf_layout, meta.epilogue, use_bias_i, use_res_i) == cudaSuccess) {
        return true;
      }
    }

    if (try_m16_mma_bf16_fallback_sm120(
            a_ptr, b_ptr, bias_ptr, residual_or_norm_w_ptr, out_ptr, meta, eff_prec, stream)) {
      return true;
    }

  }

  auto run_cublaslt = [&]() -> bool {
    auto& st = cublaslt_state();
    if (!st.ready) {
      cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
      if (cudaStreamGetCaptureInfo(stream, &cap_status, nullptr) == cudaSuccess &&
          cap_status != cudaStreamCaptureStatusNone) {
        return false;
      }
      init_cublaslt_workspace(0);
      if (!st.ready || st.handle == nullptr || st.workspace == nullptr) {
        return false;
      }
    }

    cudaDataType_t type_a = CUDA_R_16BF;
    cudaDataType_t type_b = CUDA_R_16BF;
    cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    int scale_mode = -1;
    float effective_alpha = meta.alpha;

    switch (eff_prec) {
      case LASER_PRECISION_BF16:
        if ((K % 4) != 0) return false;
        type_a = CUDA_R_16BF;
        type_b = CUDA_R_16BF;
        break;
      case LASER_PRECISION_FP8:
        if ((K % 16) != 0) return false;
        type_a = CUDA_R_8F_E4M3;
        type_b = CUDA_R_8F_E4M3;
        scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F;
        break;
      case LASER_PRECISION_MXFP8:
        if (meta.sf_layout != LASER_SF_SWIZZLED_128X4 || (K % 32) != 0 ||
            sfa_ptr == nullptr || sfb_ptr == nullptr) {
          return false;
        }
        type_a = CUDA_R_8F_E4M3;
        type_b = CUDA_R_8F_E4M3;
        scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        break;
      case LASER_PRECISION_NVFP4:
        if (meta.sf_layout != LASER_SF_SWIZZLED_128X4 || (K % 32) != 0 ||
            sfa_ptr == nullptr || sfb_ptr == nullptr) {
          return false;
        }
        type_a = CUDA_R_4F_E2M1;
        type_b = CUDA_R_4F_E2M1;
        scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        effective_alpha *= (meta.global_scale > 0.0f) ? meta.global_scale : 1.0f;
        break;
      case LASER_PRECISION_INT8:
        if ((K % 16) != 0 || sfa_ptr == nullptr || sfb_ptr == nullptr) {
          return false;
        }
        type_a = CUDA_R_8I;
        type_b = CUDA_R_8I;
        scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
        break;
      default:
        return false;
    }

    const bool use_bias = (meta.has_bias != 0 && bias_ptr != nullptr);
    const bool use_residual =
        (meta.epilogue == LASER_EPILOGUE_RESIDUAL_ADD && meta.has_residual != 0 &&
         residual_or_norm_w_ptr != nullptr);
    const bool need_post_silu = (meta.epilogue == LASER_EPILOGUE_SILU);
    const bool need_post_rmsnorm =
        (meta.epilogue == LASER_EPILOGUE_RMSNORM && residual_or_norm_w_ptr != nullptr);
    const bool d_is_f32 = (eff_prec == LASER_PRECISION_BF16 && meta.dtype_out == LASER_DTYPE_FP32);
    const bool c_is_f32 = (eff_prec == LASER_PRECISION_BF16) &&
                          (use_residual ? (meta.dtype_in == LASER_DTYPE_FP32 || d_is_f32) : d_is_f32);
    if (need_post_rmsnorm && d_is_f32) {
      return false;
    }

    cublasLtEpilogue_t epi_lt = use_bias ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
    if (meta.epilogue == LASER_EPILOGUE_GELU) {
      epi_lt = use_bias ? CUBLASLT_EPILOGUE_GELU_BIAS : CUBLASLT_EPILOGUE_GELU;
    }

    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatrixLayout_t d_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    auto cleanup = [&]() {
      if (pref) cublasLtMatmulPreferenceDestroy(pref);
      if (d_desc) cublasLtMatrixLayoutDestroy(d_desc);
      if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
      if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
      if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
      if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    };

    if (cublasLtMatmulDescCreate(&op_desc, compute_type, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
      cleanup();
      return false;
    }

    // Row-major D[M, N] = A[M, K] @ B[N, K]^T  <=>  Col-major D^T[N, M] = B_col^T @ A_col
    const cublasOperation_t transa = CUBLAS_OP_T;
    const cublasOperation_t transb = CUBLAS_OP_N;
    (void)cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
    (void)cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));

    const uint32_t epi_u32 = static_cast<uint32_t>(epi_lt);
    (void)cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi_u32, sizeof(epi_u32));

    if (use_bias) {
      const cudaDataType_t bias_dt = CUDA_R_16BF;
      (void)cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));
      (void)cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dt, sizeof(bias_dt));
    }

    if (scale_mode >= 0) {
      const uint32_t sm_u32 = static_cast<uint32_t>(scale_mode);
      const void* lt_a_scale = (scale_mode == CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F)
                                   ? (sfb_ptr ? sfb_ptr : st.device_one_f32)
                                   : sfb_ptr;
      const void* lt_b_scale = (scale_mode == CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F)
                                   ? (sfa_ptr ? sfa_ptr : st.device_one_f32)
                                   : sfa_ptr;
      if (lt_a_scale == nullptr || lt_b_scale == nullptr) {
        cleanup();
        return false;
      }
      (void)cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm_u32, sizeof(sm_u32));
      (void)cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm_u32, sizeof(sm_u32));
      (void)cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &lt_a_scale, sizeof(lt_a_scale));
      (void)cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &lt_b_scale, sizeof(lt_b_scale));
    }

    const cudaDataType_t c_type = c_is_f32 ? CUDA_R_32F : CUDA_R_16BF;
    const cudaDataType_t d_type = d_is_f32 ? CUDA_R_32F : CUDA_R_16BF;
    if (cublasLtMatrixLayoutCreate(&a_desc, type_b, static_cast<uint64_t>(K), static_cast<uint64_t>(N), K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&b_desc, type_a, static_cast<uint64_t>(K), static_cast<uint64_t>(M), K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&c_desc, c_type, static_cast<uint64_t>(N), static_cast<uint64_t>(M), N) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&d_desc, d_type, static_cast<uint64_t>(N), static_cast<uint64_t>(M), N) != CUBLAS_STATUS_SUCCESS) {
      cleanup();
      return false;
    }

    const void* c_ptr = use_residual ? residual_or_norm_w_ptr : out_ptr;
    const float beta = use_residual ? 1.0f : 0.0f;

    const uint8_t align_mask =
        static_cast<uint8_t>((((reinterpret_cast<uintptr_t>(a_ptr) & 15) == 0) ? 1 : 0) |
                             (((reinterpret_cast<uintptr_t>(b_ptr) & 15) == 0) ? 2 : 0) |
                             (((reinterpret_cast<uintptr_t>(c_ptr) & 15) == 0) ? 4 : 0) |
                             (((reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0) ? 8 : 0));

    CublasLtAlgoKey key{
        M, N, K, eff_prec, epi_u32,
        static_cast<uint8_t>(use_bias ? 1 : 0),
        static_cast<uint8_t>(use_residual ? 1 : 0),
        static_cast<uint8_t>((sfa_ptr != nullptr && sfb_ptr != nullptr) ? 1 : 0),
        align_mask,
        static_cast<uint8_t>(c_is_f32 ? 1 : 0),
        static_cast<uint8_t>(d_is_f32 ? 1 : 0)};

    bool need_post_gelu = false;
    bool need_post_bias = false;
    bool need_f32_tmp = false;
    cublasLtMatmulAlgo_t algo{};
    bool have_algo = false;
    {
      std::lock_guard<std::mutex> lock(st.cache_mu);
      auto it = st.algo_cache.find(key);
      if (it != st.algo_cache.end()) {
        if (!it->second.found) {
          cleanup();
          return false;
        }
        algo = it->second.algo;
        need_post_gelu = it->second.need_post_gelu;
        need_post_bias = it->second.need_post_bias;
        need_f32_tmp = it->second.need_f32_tmp;
        have_algo = true;
      }
    }

    auto make_plain_desc = [&](cublasLtMatmulDesc_t* out_desc, bool with_bias) -> bool {
      if (cublasLtMatmulDescCreate(out_desc, compute_type, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
      (void)cublasLtMatmulDescSetAttribute(*out_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
      (void)cublasLtMatmulDescSetAttribute(*out_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));
      const uint32_t ng_epi = static_cast<uint32_t>(with_bias ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT);
      (void)cublasLtMatmulDescSetAttribute(*out_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ng_epi, sizeof(ng_epi));
      if (with_bias) {
        const cudaDataType_t bias_dt = CUDA_R_16BF;
        (void)cublasLtMatmulDescSetAttribute(*out_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr));
        (void)cublasLtMatmulDescSetAttribute(*out_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_dt, sizeof(bias_dt));
      }
      if (scale_mode >= 0) {
        const uint32_t sm_u32 = static_cast<uint32_t>(scale_mode);
        const void* lt_a_scale = (scale_mode == CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F)
                                     ? (sfb_ptr ? sfb_ptr : st.device_one_f32) : sfb_ptr;
        const void* lt_b_scale = (scale_mode == CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F)
                                     ? (sfa_ptr ? sfa_ptr : st.device_one_f32) : sfa_ptr;
        (void)cublasLtMatmulDescSetAttribute(*out_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm_u32, sizeof(sm_u32));
        (void)cublasLtMatmulDescSetAttribute(*out_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm_u32, sizeof(sm_u32));
        (void)cublasLtMatmulDescSetAttribute(*out_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &lt_a_scale, sizeof(lt_a_scale));
        (void)cublasLtMatmulDescSetAttribute(*out_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &lt_b_scale, sizeof(lt_b_scale));
      }
      return true;
    };

    if (!have_algo) {
      if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        cleanup();
        return false;
      }
      const size_t max_ws = kCublasLtWorkspaceBytes;
      (void)cublasLtMatmulPreferenceSetAttribute(
          pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

      constexpr int kMaxHeur = 32;
      const bool is_gelu = (epi_lt == CUBLASLT_EPILOGUE_GELU || epi_lt == CUBLASLT_EPILOGUE_GELU_BIAS);
      cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
      int returned_results = 0;
      const cublasStatus_t h_status = cublasLtMatmulAlgoGetHeuristic(
          st.handle, op_desc, a_desc, b_desc, c_desc, d_desc, pref, kMaxHeur, heurs, &returned_results);
      bool found_valid = false;
      int first_valid_idx = -1;
      if (h_status == CUBLAS_STATUS_SUCCESS) {
        for (int hi = 0; hi < returned_results; ++hi) {
          if (heurs[hi].state == CUBLAS_STATUS_SUCCESS) {
            first_valid_idx = hi;
            break;
          }
        }
      }
      if (first_valid_idx >= 0) {
        int chosen_idx = first_valid_idx;
        if (is_gelu && !d_is_f32 && heurs[first_valid_idx].wavesCount < 0.85f) {
          for (int hi = first_valid_idx + 1; hi < returned_results; ++hi) {
            if (heurs[hi].state == CUBLAS_STATUS_SUCCESS && heurs[hi].wavesCount >= 2.0f) {
              chosen_idx = hi;
              break;
            }
          }
        }
        algo = heurs[chosen_idx].algo;
        found_valid = true;
      } else if (is_gelu) {
        // Fallback to plain DEFAULT/BIAS SM120 TMA + FP32 GELU rather than pre-GELU BF16 rounding
        const size_t f32_bytes_req =
            ((static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float)) + 255ULL) & ~255ULL;
        const bool can_f32_tmp =
            (!d_is_f32 && !use_residual &&
             f32_bytes_req <= kCublasLtWorkspaceBytes - (4ULL * 1024ULL * 1024ULL));
        if (can_f32_tmp) {
          const size_t max_ws_f32 = kCublasLtWorkspaceBytes - f32_bytes_req;
          cublasLtMatmulPreference_t pref_f32 = nullptr;
          cublasLtMatrixLayout_t d_f32_desc = nullptr;
          if (cublasLtMatmulPreferenceCreate(&pref_f32) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&d_f32_desc, CUDA_R_32F, static_cast<uint64_t>(N), static_cast<uint64_t>(M), N) == CUBLAS_STATUS_SUCCESS) {
            (void)cublasLtMatmulPreferenceSetAttribute(
                pref_f32, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws_f32, sizeof(max_ws_f32));
            auto try_f32_plain = [&](bool with_bias) -> bool {
              cublasLtMatmulDesc_t ng_desc = nullptr;
              bool ok = false;
              if (make_plain_desc(&ng_desc, with_bias)) {
                cublasLtMatmulHeuristicResult_t ng_heurs[kMaxHeur]{};
                int ng_ret = 0;
                if (cublasLtMatmulAlgoGetHeuristic(
                        st.handle, ng_desc, a_desc, b_desc, d_f32_desc, d_f32_desc, pref_f32,
                        kMaxHeur, ng_heurs, &ng_ret) == CUBLAS_STATUS_SUCCESS) {
                  for (int hi = 0; hi < ng_ret; ++hi) {
                    if (ng_heurs[hi].state == CUBLAS_STATUS_SUCCESS &&
                        ng_heurs[hi].workspaceSize <= max_ws_f32) {
                      algo = ng_heurs[hi].algo;
                      need_f32_tmp = true;
                      need_post_gelu = true;
                      need_post_bias = (use_bias && !with_bias);
                      found_valid = true;
                      ok = true;
                      break;
                    }
                  }
                }
              }
              if (ng_desc) cublasLtMatmulDescDestroy(ng_desc);
              return ok;
            };
            if (!try_f32_plain(use_bias) && use_bias) {
              (void)try_f32_plain(false);
            }
          }
          if (d_f32_desc) cublasLtMatrixLayoutDestroy(d_f32_desc);
          if (pref_f32) cublasLtMatmulPreferenceDestroy(pref_f32);
        }
        if (!found_valid && !d_is_f32 && first_valid_idx >= 0) {
          algo = heurs[first_valid_idx].algo;
          found_valid = true;
        }
        if (!found_valid) {
          cublasLtMatmulDesc_t ng_desc = nullptr;
          if (make_plain_desc(&ng_desc, use_bias)) {
            cublasLtMatmulHeuristicResult_t ng_heurs[kMaxHeur]{};
            int ng_ret = 0;
            if (cublasLtMatmulAlgoGetHeuristic(
                    st.handle, ng_desc, a_desc, b_desc, c_desc, d_desc, pref, kMaxHeur, ng_heurs, &ng_ret) ==
                    CUBLAS_STATUS_SUCCESS &&
                ng_ret > 0) {
              int ng_any = -1;
              for (int hi = 0; hi < ng_ret; ++hi) {
                if (ng_heurs[hi].state == CUBLAS_STATUS_SUCCESS) {
                  ng_any = hi;
                  break;
                }
              }
              if (ng_any >= 0) {
                algo = ng_heurs[ng_any].algo;
                need_post_gelu = true;
                found_valid = true;
              }
            }
          }
          if (ng_desc) cublasLtMatmulDescDestroy(ng_desc);
        }
      }
      if (!found_valid && first_valid_idx >= 0) {
        algo = heurs[first_valid_idx].algo;
        found_valid = true;
      }
      if (!found_valid && d_is_f32 && use_bias) {
        cublasLtMatmulDesc_t nb_desc = nullptr;
        if (make_plain_desc(&nb_desc, false)) {
          cublasLtMatmulHeuristicResult_t nb_heurs[kMaxHeur]{};
          int nb_ret = 0;
          if (cublasLtMatmulAlgoGetHeuristic(
                  st.handle, nb_desc, a_desc, b_desc, c_desc, d_desc, pref, kMaxHeur, nb_heurs, &nb_ret) ==
                  CUBLAS_STATUS_SUCCESS &&
              nb_ret > 0) {
            for (int hi = 0; hi < nb_ret; ++hi) {
              if (nb_heurs[hi].state == CUBLAS_STATUS_SUCCESS) {
                algo = nb_heurs[hi].algo;
                need_post_bias = true;
                need_post_gelu = is_gelu;
                found_valid = true;
                break;
              }
            }
          }
        }
        if (nb_desc) cublasLtMatmulDescDestroy(nb_desc);
      }
      if (!found_valid) {
        {
          std::lock_guard<std::mutex> lock(st.cache_mu);
          st.algo_cache.emplace(key, CublasLtCachedAlgo{false, false, false, false, {}});
        }
        cleanup();
        return false;
      }
      std::lock_guard<std::mutex> lock(st.cache_mu);
      st.algo_cache.emplace(key, CublasLtCachedAlgo{true, need_post_gelu, need_post_bias, need_f32_tmp, algo});
    }

    cublasLtMatmulDesc_t run_desc = op_desc;
    cublasLtMatmulDesc_t ng_run_desc = nullptr;
    if (need_post_gelu || need_post_bias) {
      if (make_plain_desc(&ng_run_desc, !need_post_bias && use_bias)) {
        run_desc = ng_run_desc;
      } else {
        cleanup();
        return false;
      }
    }

    void* run_ws = get_cublaslt_workspace_for_stream(st, stream);
    void* exec_d_ptr = out_ptr;
    const void* exec_c_ptr = c_ptr;
    cublasLtMatrixLayout_t exec_c_desc = c_desc;
    cublasLtMatrixLayout_t exec_d_desc = d_desc;
    cublasLtMatrixLayout_t f32_tmp_desc = nullptr;
    size_t exec_ws_bytes = kCublasLtWorkspaceBytes;
    if (need_f32_tmp) {
      const size_t f32_bytes_req =
          ((static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float)) + 255ULL) & ~255ULL;
      if (f32_bytes_req > kCublasLtWorkspaceBytes ||
          cublasLtMatrixLayoutCreate(&f32_tmp_desc, CUDA_R_32F, static_cast<uint64_t>(N), static_cast<uint64_t>(M), N) != CUBLAS_STATUS_SUCCESS) {
        if (f32_tmp_desc) cublasLtMatrixLayoutDestroy(f32_tmp_desc);
        if (ng_run_desc) cublasLtMatmulDescDestroy(ng_run_desc);
        cleanup();
        return false;
      }
      exec_ws_bytes = kCublasLtWorkspaceBytes - f32_bytes_req;
      exec_d_ptr = static_cast<uint8_t*>(run_ws) + exec_ws_bytes;
      exec_c_ptr = exec_d_ptr;
      exec_c_desc = f32_tmp_desc;
      exec_d_desc = f32_tmp_desc;
    }

    const cublasStatus_t run_status = cublasLtMatmul(
        st.handle,
        run_desc,
        &effective_alpha,
        b_ptr,
        a_desc,
        a_ptr,
        b_desc,
        &beta,
        exec_c_ptr,
        exec_c_desc,
        exec_d_ptr,
        exec_d_desc,
        &algo,
        run_ws,
        exec_ws_bytes,
        stream);

    if (f32_tmp_desc) cublasLtMatrixLayoutDestroy(f32_tmp_desc);
    if (ng_run_desc) cublasLtMatmulDescDestroy(ng_run_desc);
    cleanup();
    if (run_status != CUBLAS_STATUS_SUCCESS) {
      return false;
    }

    if (need_f32_tmp && need_post_gelu) {
      const int64_t total_elems = M * N;
      constexpr int threads = 256;
      const __nv_bfloat16* opt_bias = (need_post_bias && use_bias) ? static_cast<const __nv_bfloat16*>(bias_ptr) : nullptr;
      if ((N & 7) == 0 && (total_elems & 7) == 0 &&
          (reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0 &&
          (opt_bias == nullptr || (reinterpret_cast<uintptr_t>(opt_bias) & 15) == 0)) {
        const int64_t u4_elems = total_elems >> 3;
        const int blocks = static_cast<int>((u4_elems + threads - 1) / threads);
        if (launch_with_pdl(
                gelu_fp32_to_bf16_vec8_kernel, dim3(blocks), dim3(threads), 0, stream, meta.use_pdl,
                static_cast<const float*>(exec_d_ptr), opt_bias,
                static_cast<__nv_bfloat16*>(out_ptr), u4_elems, N) != cudaSuccess) {
          return false;
        }
      } else {
        const int blocks = static_cast<int>((total_elems + threads - 1) / threads);
        if (launch_with_pdl(
                gelu_fp32_to_bf16_kernel, dim3(blocks), dim3(threads), 0, stream, meta.use_pdl,
                static_cast<const float*>(exec_d_ptr), opt_bias,
                static_cast<__nv_bfloat16*>(out_ptr), total_elems, N) != cudaSuccess) {
          return false;
        }
      }
    } else if (need_post_bias && d_is_f32 && use_bias) {
      const int64_t total_elems = M * N;
      constexpr int threads = 256;
      const int blocks = static_cast<int>((total_elems + threads - 1) / threads);
      if (launch_with_pdl(
              add_bias_bf16_to_f32_kernel, dim3(blocks), dim3(threads), 0, stream, meta.use_pdl,
              static_cast<float*>(out_ptr), static_cast<const __nv_bfloat16*>(bias_ptr),
              total_elems, N, need_post_gelu ? 1 : 0, need_post_silu ? 1 : 0) != cudaSuccess) {
        return false;
      }
    } else if (need_post_gelu) {
      const int64_t total_elems = M * N;
      constexpr int threads = 256;
      if (d_is_f32) {
        const int blocks = static_cast<int>((total_elems + threads - 1) / threads);
        if (launch_with_pdl(
                gelu_inplace_f32_kernel, dim3(blocks), dim3(threads), 0, stream, meta.use_pdl,
                static_cast<float*>(out_ptr), total_elems) != cudaSuccess) {
          return false;
        }
      } else if ((total_elems & 7) == 0 && (reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0) {
        const int64_t u4_elems = total_elems >> 3;
        const int blocks = static_cast<int>((u4_elems + threads - 1) / threads);
        if (launch_with_pdl(
                gelu_inplace_bf16_vec8_kernel, dim3(blocks), dim3(threads), 0, stream, meta.use_pdl,
                static_cast<__nv_bfloat16*>(out_ptr), u4_elems) != cudaSuccess) {
          return false;
        }
      } else {
        const int64_t vec_elems = std::max<int64_t>(1, (total_elems + 1) / 2);
        const int blocks = static_cast<int>((vec_elems + threads - 1) / threads);
        if (launch_with_pdl(
                gelu_inplace_bf16_kernel, dim3(blocks), dim3(threads), 0, stream, meta.use_pdl,
                static_cast<__nv_bfloat16*>(out_ptr), total_elems) != cudaSuccess) {
          return false;
        }
      }
    } else if (need_post_silu) {
      const int64_t total_elems = M * N;
      constexpr int threads = 256;
      if (d_is_f32) {
        const int blocks = static_cast<int>((total_elems + threads - 1) / threads);
        if (launch_with_pdl(
                silu_inplace_f32_kernel, dim3(blocks), dim3(threads), 0, stream, meta.use_pdl,
                static_cast<float*>(out_ptr), total_elems) != cudaSuccess) {
          return false;
        }
      } else if ((total_elems & 7) == 0 && (reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0) {
        const int64_t u4_elems = total_elems >> 3;
        const int blocks = static_cast<int>((u4_elems + threads - 1) / threads);
        if (launch_with_pdl(
                silu_inplace_bf16_vec8_kernel, dim3(blocks), dim3(threads), 0, stream, meta.use_pdl,
                static_cast<__nv_bfloat16*>(out_ptr), u4_elems) != cudaSuccess) {
          return false;
        }
      } else {
        const int64_t vec_elems = std::max<int64_t>(1, (total_elems + 1) / 2);
        const int blocks = static_cast<int>((vec_elems + threads - 1) / threads);
        if (launch_with_pdl(
                silu_inplace_bf16_kernel, dim3(blocks), dim3(threads), 0, stream, meta.use_pdl,
                static_cast<__nv_bfloat16*>(out_ptr), total_elems) != cudaSuccess) {
          return false;
        }
      }
    } else if (need_post_rmsnorm) {
      constexpr int norm_threads = 256;
      if (launch_with_pdl(
              rmsnorm_row_kernel,
              dim3(static_cast<unsigned>(M)), dim3(norm_threads),
              norm_threads * sizeof(float), stream, meta.use_pdl,
              static_cast<const __nv_bfloat16*>(out_ptr),
              static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr),
              static_cast<__nv_bfloat16*>(out_ptr),
              M, N, meta.eps) != cudaSuccess) {
        return false;
      }
    }

    return true;
  };

  return run_cublaslt();
}

bool try_cublaslt_matmul_sm120(
    const void* a_ptr,
    const void* b_ptr,
    const void* sfa_ptr,
    const void* sfb_ptr,
    const void* bias_ptr,
    const void* residual_or_norm_w_ptr,
    void* out_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream) {
  return execute_matmul_sm120(false, a_ptr, b_ptr, sfa_ptr, sfb_ptr, bias_ptr,
                              residual_or_norm_w_ptr, out_ptr, meta, stream);
}

bool launch_vendor_matmul_sm120(
    const void* a_ptr,
    const void* b_ptr,
    const void* sfa_ptr,
    const void* sfb_ptr,
    const void* bias_ptr,
    const void* residual_or_norm_w_ptr,
    void* out_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream) {
  return execute_matmul_sm120(true, a_ptr, b_ptr, sfa_ptr, sfb_ptr, bias_ptr,
                              residual_or_norm_w_ptr, out_ptr, meta, stream);
}

}  // namespace laser_hal
