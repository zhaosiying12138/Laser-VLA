// SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
// ATTRIBUTION: source_repo=https://github.com/NVIDIA/cutlass.git commit=da5e086dab31d63815acafdac9a9c5893b1c69e2 file=cutlass/include/cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp;cutlass/include/cute/arch/mma_sm120.hpp symbol=cutlass::gemm::collective::CollectiveMma;cute::SM120_16x8x32_TN;cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS license=BSD-3-Clause
// ATTRIBUTION: source_repo=https://github.com/LiangSu8899/FlashRT.git commit=a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004 file=csrc/kernels/fp4_w4a4_mma_sm120.cu;csrc/kernels/megakernel/action_ffn_megakernel_v6t_sm120.cu;csrc/gemm/fp4/cutlass_nvfp4_gemm_bias_gelu_fp4out_sm120.cu symbol=SM120_16x8x64_TN_VS;action_ffn_v6t::mma_m16n8k32_e4m3;fp4_w4a16_gemm_bias_gelu_fp4out_sm120 license=Apache-2.0
// ATTRIBUTION: source_repo=laser-vla-local commit=phase3-sm120 file=csrc/kernels/cutlass_sm120_uncovered.cu symbol=laser_quantize_int8_b32_sm120 license=Apache-2.0

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_mma_decl.hpp"
#include "cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "cute/arch/mma_sm80.hpp"
#include "cute/arch/mma_sm120.hpp"
#include "laser_pdl_helper.cuh"
#include "laser_sm120_kernels.h"
#include "laser_curated_sm120.h"

namespace laser_hal {

namespace {

__device__ __forceinline__ int64_t sf_linear_idx(int64_t row, int64_t k_blk, int64_t num_k_blks) {
  return row * num_k_blks + k_blk;
}

__device__ __forceinline__ int64_t sf_swizzled_128x4_idx(int64_t row, int64_t k_blk, int64_t num_k_blks) {
  const int64_t num_k_tiles = (num_k_blks + 3) / 4;
  const int64_t tile_m = row / 128;
  const int64_t tile_k = k_blk / 4;
  const int64_t m_inner = row % 32;
  const int64_t m_quad = (row % 128) / 32;
  const int64_t k_inner = k_blk % 4;
  return (tile_m * num_k_tiles + tile_k) * 512 + (m_inner * 16 + m_quad * 4 + k_inner);
}

__device__ __forceinline__ uint8_t read_sf(
    const uint8_t* __restrict__ sf,
    int64_t row,
    int64_t k_blk,
    int64_t max_rows,
    int64_t num_k_blks,
    int sf_layout) {
  if (row >= max_rows || k_blk >= num_k_blks || sf == nullptr) {
    return 127;  // 2^0 = 1.0
  }
  const int64_t idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                          ? sf_swizzled_128x4_idx(row, k_blk, num_k_blks)
                          : sf_linear_idx(row, k_blk, num_k_blks);
  uint8_t val = sf[idx];
  return (val == 255) ? 254 : val;
}

__device__ __forceinline__ float decode_e8m0(uint8_t s) {
  return exp2f(static_cast<float>(static_cast<int>(s) - 127));
}

__device__ __forceinline__ uint8_t encode_e8m0_ceil(float amax) {
  if (amax <= 0.0f) return 127;
  float target_scale = amax / 448.0f;
  if (target_scale < 1.17549435e-38f) target_scale = 1.17549435e-38f;
  uint32_t bits = __float_as_uint(target_scale);
  uint32_t exp_bits = (bits >> 23) & 0xffu;
  uint32_t mant = bits & 0x7fffffu;
  if (mant != 0 && exp_bits < 254u) {
    exp_bits += 1u;
  }
  if (exp_bits > 254u) exp_bits = 254u;
  return static_cast<uint8_t>(exp_bits);
}

__device__ __forceinline__ float apply_pointwise_epilogue(float x, int epilogue) {
  if (epilogue == LASER_EPILOGUE_GELU) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
  } else if (epilogue == LASER_EPILOGUE_SILU) {
    return x / (1.0f + expf(-x));
  }
  return x;
}

__device__ __forceinline__ uint32_t fp8x2_to_bf16x2_u32(const uint8_t* ptr) {
  const __nv_fp8_e4m3* p = reinterpret_cast<const __nv_fp8_e4m3*>(ptr);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(static_cast<float>(p[0]), static_cast<float>(p[1]));
  return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void mma_m16n8k32_s8_s32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
  asm volatile(
      "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
  d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ float decode_e2m1_sm120(uint8_t nib) {
  const uint32_t packed = static_cast<uint32_t>(nib & 0xFu);
  const uint32_t h_bits = ((packed & 0x7u) << 9) | ((packed & 0x8u) << 12);
  const __half h = *reinterpret_cast<const __half*>(&h_bits);
  return __half2float(h) * 16384.0f;
}

__device__ __forceinline__ uint8_t encode_e2m1_sm120(float v) {
  const uint8_t sign = (v < 0.0f) ? 0x8u : 0x0u;
  const float a = fabsf(v);
  uint8_t mag = 7u;
  if (a < 0.25f) mag = 0u;
  else if (a < 0.75f) mag = 1u;
  else if (a < 1.25f) mag = 2u;
  else if (a < 1.75f) mag = 3u;
  else if (a < 2.5f) mag = 4u;
  else if (a < 3.5f) mag = 5u;
  else if (a < 5.0f) mag = 6u;
  return sign | mag;
}

__device__ __forceinline__ uint8_t encode_ue4m3_ceil_sm120(float v) {
  if (v <= 0.0f) return 0;
  if (v >= 448.0f) return 0x7Eu;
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
  if (ue_exp > 15) return 0x7Eu;
  int m = static_cast<int>(frac >> 20);
  if (frac & 0xFFFFFu) ++m;
  if (m >= 8) { m = 0; ++ue_exp; }
  if (ue_exp > 15) return 0x7Eu;
  return static_cast<uint8_t>(min(126, (ue_exp << 3) | m));
}

__device__ __forceinline__ float decode_ue4m3_sm120(uint8_t v) {
  const int e = (v >> 3) & 0xF;
  const int m = v & 0x7;
  if (e == 0) return ldexpf(static_cast<float>(m) / 8.0f, -6);
  return ldexpf(1.0f + static_cast<float>(m) / 8.0f, e - 7);
}

__device__ __forceinline__ uint8_t read_sf_nvfp4(
    const uint8_t* __restrict__ sf,
    int64_t row,
    int64_t k_blk,
    int64_t max_rows,
    int64_t num_k_blks,
    int sf_layout) {
  if (row >= max_rows || k_blk >= num_k_blks || sf == nullptr) {
    return 0x38u;  // UE4M3(1.0): exp=7, man=0 -> 0x38
  }
  const int64_t idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                          ? sf_swizzled_128x4_idx(row, k_blk, num_k_blks)
                          : sf_linear_idx(row, k_blk, num_k_blks);
  return sf[idx];
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" :::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

template <int BM, int BN, int BK, int SA_STRIDE, int SB_STRIDE, bool ALIGNED_16B>
__device__ __forceinline__ void load_bf16_tiles(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16 (*smem_A)[SA_STRIDE],
    __nv_bfloat16 (*smem_B)[SB_STRIDE],
    int64_t m_block,
    int64_t n_block,
    int64_t k_base,
    int64_t M,
    int64_t N,
    int64_t K,
    int tid,
    int num_threads) {
  if constexpr (ALIGNED_16B) {
    constexpr int VECS_PER_ROW = BK / 8;
    constexpr int TOTAL_A_VECS = BM * VECS_PER_ROW;
    constexpr int TOTAL_B_VECS = BN * VECS_PER_ROW;
    for (int idx = tid; idx < TOTAL_A_VECS; idx += num_threads) {
      int r = idx / VECS_PER_ROW;
      int kv = (idx % VECS_PER_ROW) * 8;
      int64_t row = m_block + r;
      int64_t col = k_base + kv;
      if (row < M && col < K) {
        cp_async_16(&smem_A[r][kv], &A[row * K + col]);
      } else {
        *reinterpret_cast<uint4*>(&smem_A[r][kv]) = make_uint4(0, 0, 0, 0);
      }
    }
    for (int idx = tid; idx < TOTAL_B_VECS; idx += num_threads) {
      int c = idx / VECS_PER_ROW;
      int kv = (idx % VECS_PER_ROW) * 8;
      int64_t n_row = n_block + c;
      int64_t col = k_base + kv;
      if (n_row < N && col < K) {
        cp_async_16(&smem_B[c][kv], &B[n_row * K + col]);
      } else {
        *reinterpret_cast<uint4*>(&smem_B[c][kv]) = make_uint4(0, 0, 0, 0);
      }
    }
    cp_async_commit();
  } else {
    constexpr int TOTAL_A = BM * BK;
    constexpr int TOTAL_B = BN * BK;
    const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.0f);
    for (int idx = tid; idx < TOTAL_A; idx += num_threads) {
      int r = idx / BK;
      int k = idx % BK;
      int64_t row = m_block + r;
      int64_t col = k_base + k;
      smem_A[r][k] = (row < M && col < K) ? A[row * K + col] : zero_bf16;
    }
    for (int idx = tid; idx < TOTAL_B; idx += num_threads) {
      int c = idx / BK;
      int k = idx % BK;
      int64_t n_row = n_block + c;
      int64_t col = k_base + k;
      smem_B[c][k] = (n_row < N && col < K) ? B[n_row * K + col] : zero_bf16;
    }
  }
}

// ============================================================================
// (a1) Small-M BF16 TensorCore GEMM (BM=16, BN=32, BK=64, 4 warps split-K)
// ============================================================================
template <bool ALIGNED_16B>
__global__ void laser_cutlass_sm120_tc_gemm_bf16_smallm_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    void* __restrict__ out_ptr,
    uint8_t* __restrict__ out_sf,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    int epilogue,
    int quantize_out,
    int sf_layout,
    int has_bias,
    int has_residual) {
  constexpr int BM = 16;
  constexpr int BN = 32;
  constexpr int BK = 64;
  constexpr int SA_STRIDE = BK + 8;  // 72 BF16 = 144B (16B aligned, bank-conflict-free)
  constexpr int SB_STRIDE = BK + 8;
  constexpr int WN_TILES = BN / 8;   // 4

  __shared__ union {
    struct {
      __nv_bfloat16 A[2][BM][SA_STRIDE];
      __nv_bfloat16 B[2][BN][SB_STRIDE];
    } ab;
    float c_reduce[4][BM][BN + 1];
  } smem;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int t = lane & 3;

  const int64_t n_block = static_cast<int64_t>(blockIdx.x) * BN;
  const int64_t m_block = static_cast<int64_t>(blockIdx.y) * BM;
  pdl_wait();
  if (m_block >= M || n_block >= N) {
    pdl_trigger();
    return;
  }

  float acc[WN_TILES][4];
#pragma unroll
  for (int wn = 0; wn < WN_TILES; ++wn) {
    acc[wn][0] = acc[wn][1] = acc[wn][2] = acc[wn][3] = 0.0f;
  }

  const int64_t num_k_tiles = (K + BK - 1) / BK;
  int stage = 0;

  load_bf16_tiles<BM, BN, BK, SA_STRIDE, SB_STRIDE, ALIGNED_16B>(
      A, B, smem.ab.A[0], smem.ab.B[0], m_block, n_block, 0, M, N, K, tid, 128);
  if constexpr (ALIGNED_16B) {
    cp_async_wait<0>();
  }
  __syncthreads();

  for (int64_t kt = 0; kt < num_k_tiles; ++kt) {
    const int next_stage = stage ^ 1;
    if (kt + 1 < num_k_tiles) {
      load_bf16_tiles<BM, BN, BK, SA_STRIDE, SB_STRIDE, ALIGNED_16B>(
          A, B, smem.ab.A[next_stage], smem.ab.B[next_stage],
          m_block, n_block, (kt + 1) * BK, M, N, K, tid, 128);
    }

    const int k0 = warp_id * 16;
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.ab.A[stage][grp][k0 + t * 2]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.ab.A[stage][grp + 8][k0 + t * 2]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.ab.A[stage][grp][k0 + t * 2 + 8]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.ab.A[stage][grp + 8][k0 + t * 2 + 8]);

#pragma unroll
    for (int wn = 0; wn < WN_TILES; ++wn) {
      const int n0 = wn * 8;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.ab.B[stage][n0 + grp][k0 + t * 2]);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.ab.B[stage][n0 + grp][k0 + t * 2 + 8]);
      mma_m16n8k16_bf16_f32(
          acc[wn][0], acc[wn][1], acc[wn][2], acc[wn][3],
          a0, a1, a2, a3, b0, b1,
          acc[wn][0], acc[wn][1], acc[wn][2], acc[wn][3]);
    }

    if (kt + 1 < num_k_tiles) {
      if constexpr (ALIGNED_16B) {
        cp_async_wait<0>();
      }
      stage = next_stage;
    }
    __syncthreads();
  }

#pragma unroll
  for (int wn = 0; wn < WN_TILES; ++wn) {
    const int n0 = wn * 8 + t * 2;
    smem.c_reduce[warp_id][grp][n0] = acc[wn][0];
    smem.c_reduce[warp_id][grp][n0 + 1] = acc[wn][1];
    smem.c_reduce[warp_id][grp + 8][n0] = acc[wn][2];
    smem.c_reduce[warp_id][grp + 8][n0 + 1] = acc[wn][3];
  }
  __syncthreads();

  for (int idx = tid; idx < BM * BN; idx += 128) {
    const int r = idx / BN;
    const int c = idx % BN;
    const int64_t row = m_block + r;
    const int64_t col = n_block + c;
    if (row < M && col < N) {
      float sum = smem.c_reduce[0][r][c] + smem.c_reduce[1][r][c] +
                  smem.c_reduce[2][r][c] + smem.c_reduce[3][r][c];
      float val = sum * alpha;
      if (has_bias && bias != nullptr) {
        val += __bfloat162float(bias[col]);
      }
      val = apply_pointwise_epilogue(val, epilogue);
      if (epilogue == LASER_EPILOGUE_RESIDUAL_ADD && has_residual && residual != nullptr) {
        val += __bfloat162float(residual[row * N + col]);
      }
      if (quantize_out) {
        smem.c_reduce[0][r][c] = val;
      } else {
        static_cast<__nv_bfloat16*>(out_ptr)[row * N + col] = __float2bfloat16_rn(val);
      }
    } else if (quantize_out) {
      smem.c_reduce[0][r][c] = 0.0f;
    }
  }
  if (quantize_out) {
    __syncthreads();
    const int64_t num_n_blks = (N + 31) / 32;
    const int64_t n_blk = blockIdx.x;
    for (int r = warp_id; r < BM; r += 4) {
      const int64_t row = m_block + r;
      const int64_t col = n_block + lane;
      float v = (row < M && col < N) ? smem.c_reduce[0][r][lane] : 0.0f;
      float amax = fabsf(v);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      }
      const uint8_t e8m0 = encode_e8m0_ceil(amax);
      const float inv_scale = 1.0f / decode_e8m0(e8m0);
      if (row < M && lane == 0 && out_sf != nullptr && n_blk < num_n_blks) {
        const int64_t sf_idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                                 ? sf_swizzled_128x4_idx(row, n_blk, num_n_blks)
                                 : sf_linear_idx(row, n_blk, num_n_blks);
        out_sf[sf_idx] = e8m0;
      }
      if (row < M && col < N) {
        static_cast<__nv_fp8_e4m3*>(out_ptr)[row * N + col] = __nv_fp8_e4m3(v * inv_scale);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

// ============================================================================
// (a2) Medium/Large-M BF16 TensorCore GEMM (2x2 warps in M/N, double-buffered)
// ============================================================================
template <int BM, int BN, int BK, bool ALIGNED_16B>
__global__ void laser_cutlass_sm120_tc_gemm_bf16_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    void* __restrict__ out_ptr,
    uint8_t* __restrict__ out_sf,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    int epilogue,
    int quantize_out,
    int sf_layout,
    int has_bias,
    int has_residual) {
  constexpr int SA_STRIDE = BK + 8;
  constexpr int SB_STRIDE = BK + 8;
  constexpr int WARP_M = BM / 2;
  constexpr int WARP_N = BN / 2;
  constexpr int WM_TILES = WARP_M / 16;
  constexpr int WN_TILES = WARP_N / 8;
  constexpr int K_STEPS = BK / 16;

  __shared__ union {
    struct {
      __nv_bfloat16 A[2][BM][SA_STRIDE];
      __nv_bfloat16 B[2][BN][SB_STRIDE];
    } ab;
    float c_epi[BM][BN + 1];
  } smem;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int t = lane & 3;

  const int wm_id = warp_id >> 1;
  const int wn_id = warp_id & 1;
  const int warp_m_off = wm_id * WARP_M;
  const int warp_n_off = wn_id * WARP_N;

  const int64_t n_block = static_cast<int64_t>(blockIdx.x) * BN;
  const int64_t m_block = static_cast<int64_t>(blockIdx.y) * BM;
  pdl_wait();
  if (m_block >= M || n_block >= N) {
    pdl_trigger();
    return;
  }

  float acc[WM_TILES][WN_TILES][4];
#pragma unroll
  for (int wm = 0; wm < WM_TILES; ++wm) {
#pragma unroll
    for (int wn = 0; wn < WN_TILES; ++wn) {
      acc[wm][wn][0] = acc[wm][wn][1] = acc[wm][wn][2] = acc[wm][wn][3] = 0.0f;
    }
  }

  const int64_t num_k_tiles = (K + BK - 1) / BK;
  int stage = 0;

  load_bf16_tiles<BM, BN, BK, SA_STRIDE, SB_STRIDE, ALIGNED_16B>(
      A, B, smem.ab.A[0], smem.ab.B[0], m_block, n_block, 0, M, N, K, tid, 128);
  if constexpr (ALIGNED_16B) {
    cp_async_wait<0>();
  }
  __syncthreads();

  for (int64_t kt = 0; kt < num_k_tiles; ++kt) {
    const int next_stage = stage ^ 1;
    if (kt + 1 < num_k_tiles) {
      load_bf16_tiles<BM, BN, BK, SA_STRIDE, SB_STRIDE, ALIGNED_16B>(
          A, B, smem.ab.A[next_stage], smem.ab.B[next_stage],
          m_block, n_block, (kt + 1) * BK, M, N, K, tid, 128);
    }

#pragma unroll
    for (int ks = 0; ks < K_STEPS; ++ks) {
      const int k0 = ks * 16;
      uint32_t a_reg[WM_TILES][4];
#pragma unroll
      for (int wm = 0; wm < WM_TILES; ++wm) {
        const int m0 = warp_m_off + wm * 16;
        a_reg[wm][0] = *reinterpret_cast<const uint32_t*>(&smem.ab.A[stage][m0 + grp][k0 + t * 2]);
        a_reg[wm][1] = *reinterpret_cast<const uint32_t*>(&smem.ab.A[stage][m0 + grp + 8][k0 + t * 2]);
        a_reg[wm][2] = *reinterpret_cast<const uint32_t*>(&smem.ab.A[stage][m0 + grp][k0 + t * 2 + 8]);
        a_reg[wm][3] = *reinterpret_cast<const uint32_t*>(&smem.ab.A[stage][m0 + grp + 8][k0 + t * 2 + 8]);
      }

#pragma unroll
      for (int wn = 0; wn < WN_TILES; ++wn) {
        const int n0 = warp_n_off + wn * 8;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.ab.B[stage][n0 + grp][k0 + t * 2]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.ab.B[stage][n0 + grp][k0 + t * 2 + 8]);
#pragma unroll
        for (int wm = 0; wm < WM_TILES; ++wm) {
          mma_m16n8k16_bf16_f32(
              acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
              a_reg[wm][0], a_reg[wm][1], a_reg[wm][2], a_reg[wm][3],
              b0, b1,
              acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3]);
        }
      }
    }

    if (kt + 1 < num_k_tiles) {
      if constexpr (ALIGNED_16B) {
        cp_async_wait<0>();
      }
      stage = next_stage;
    }
    __syncthreads();
  }

  auto eval_elem = [&](int64_t r, int64_t c, float val) -> float {
    val *= alpha;
    if (has_bias && bias != nullptr) {
      val += __bfloat162float(bias[c]);
    }
    val = apply_pointwise_epilogue(val, epilogue);
    if (epilogue == LASER_EPILOGUE_RESIDUAL_ADD && has_residual && residual != nullptr) {
      val += __bfloat162float(residual[r * N + c]);
    }
    return val;
  };

  if (quantize_out) {
    __syncthreads();
#pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {
      const int lr0 = warp_m_off + wm * 16 + grp;
      const int lr1 = lr0 + 8;
      const int64_t r0 = m_block + lr0;
      const int64_t r1 = m_block + lr1;
#pragma unroll
      for (int wn = 0; wn < WN_TILES; ++wn) {
        const int lc0 = warp_n_off + wn * 8 + t * 2;
        const int64_t c0 = n_block + lc0;
        smem.c_epi[lr0][lc0] = (r0 < M && c0 < N) ? eval_elem(r0, c0, acc[wm][wn][0]) : 0.0f;
        smem.c_epi[lr0][lc0 + 1] = (r0 < M && (c0 + 1) < N) ? eval_elem(r0, c0 + 1, acc[wm][wn][1]) : 0.0f;
        smem.c_epi[lr1][lc0] = (r1 < M && c0 < N) ? eval_elem(r1, c0, acc[wm][wn][2]) : 0.0f;
        smem.c_epi[lr1][lc0 + 1] = (r1 < M && (c0 + 1) < N) ? eval_elem(r1, c0 + 1, acc[wm][wn][3]) : 0.0f;
      }
    }
    __syncthreads();
    const int64_t num_n_blks = (N + 31) / 32;
    constexpr int GROUPS_PER_ROW = BN / 32;
    for (int gid = warp_id; gid < BM * GROUPS_PER_ROW; gid += 4) {
      const int lr = gid / GROUPS_PER_ROW;
      const int g = gid % GROUPS_PER_ROW;
      const int lc = g * 32 + lane;
      const int64_t row = m_block + lr;
      const int64_t col = n_block + lc;
      const int64_t n_blk = col / 32;
      float v = (row < M && col < N) ? smem.c_epi[lr][lc] : 0.0f;
      float amax = fabsf(v);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      }
      const uint8_t e8m0 = encode_e8m0_ceil(amax);
      const float inv_scale = 1.0f / decode_e8m0(e8m0);
      if (row < M && lane == 0 && out_sf != nullptr && n_blk < num_n_blks) {
        const int64_t sf_idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                                 ? sf_swizzled_128x4_idx(row, n_blk, num_n_blks)
                                 : sf_linear_idx(row, n_blk, num_n_blks);
        out_sf[sf_idx] = e8m0;
      }
      if (row < M && col < N) {
        static_cast<__nv_fp8_e4m3*>(out_ptr)[row * N + col] = __nv_fp8_e4m3(v * inv_scale);
      }
    }
  } else {
    auto* out_bf16 = static_cast<__nv_bfloat16*>(out_ptr);
#pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {
      const int64_t r0 = m_block + warp_m_off + wm * 16 + grp;
      const int64_t r1 = r0 + 8;
#pragma unroll
      for (int wn = 0; wn < WN_TILES; ++wn) {
        const int64_t c0 = n_block + warp_n_off + wn * 8 + t * 2;
        if (r0 < M && c0 < N) out_bf16[r0 * N + c0] = __float2bfloat16_rn(eval_elem(r0, c0, acc[wm][wn][0]));
        if (r0 < M && (c0 + 1) < N) out_bf16[r0 * N + c0 + 1] = __float2bfloat16_rn(eval_elem(r0, c0 + 1, acc[wm][wn][1]));
        if (r1 < M && c0 < N) out_bf16[r1 * N + c0] = __float2bfloat16_rn(eval_elem(r1, c0, acc[wm][wn][2]));
        if (r1 < M && (c0 + 1) < N) out_bf16[r1 * N + c0 + 1] = __float2bfloat16_rn(eval_elem(r1, c0 + 1, acc[wm][wn][3]));
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

// ============================================================================
// (b) Block-Scaled 1x32 E4M3 + E8M0 On-the-Fly Warp-Dequant -> BF16 TensorCore
// ============================================================================
template <int BM, int BN, int BK, bool ALIGNED_16B>
__device__ __forceinline__ void load_mxfp8_tiles(
    const __nv_fp8_e4m3* __restrict__ A,
    const __nv_fp8_e4m3* __restrict__ B,
    const uint8_t* __restrict__ SFA,
    const uint8_t* __restrict__ SFB,
    uint8_t (*smem_A)[BK + 16],
    uint8_t (*smem_B)[BK + 16],
    float (*smem_SFA)[BK / 32],
    float (*smem_SFB)[BK / 32],
    int64_t m_block,
    int64_t n_block,
    int64_t k_base,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t num_k_blks,
    int sf_layout,
    int tid,
    int num_threads) {
  constexpr int K_BLKS_STAGE = BK / 32;
  if constexpr (ALIGNED_16B) {
    constexpr int VECS_PER_ROW = BK / 16;
    constexpr int TOTAL_A_VECS = BM * VECS_PER_ROW;
    constexpr int TOTAL_B_VECS = BN * VECS_PER_ROW;
    for (int idx = tid; idx < TOTAL_A_VECS; idx += num_threads) {
      int r = idx / VECS_PER_ROW;
      int kv = (idx % VECS_PER_ROW) * 16;
      int64_t row = m_block + r;
      int64_t col = k_base + kv;
      if (row < M && col < K) {
        cp_async_16(&smem_A[r][kv], &A[row * K + col]);
      } else {
        *reinterpret_cast<uint4*>(&smem_A[r][kv]) = make_uint4(0, 0, 0, 0);
      }
    }
    for (int idx = tid; idx < TOTAL_B_VECS; idx += num_threads) {
      int c = idx / VECS_PER_ROW;
      int kv = (idx % VECS_PER_ROW) * 16;
      int64_t n_row = n_block + c;
      int64_t col = k_base + kv;
      if (n_row < N && col < K) {
        cp_async_16(&smem_B[c][kv], &B[n_row * K + col]);
      } else {
        *reinterpret_cast<uint4*>(&smem_B[c][kv]) = make_uint4(0, 0, 0, 0);
      }
    }
    cp_async_commit();
  } else {
    constexpr int TOTAL_A = BM * BK;
    constexpr int TOTAL_B = BN * BK;
    const uint8_t* A_u8 = reinterpret_cast<const uint8_t*>(A);
    const uint8_t* B_u8 = reinterpret_cast<const uint8_t*>(B);
    for (int idx = tid; idx < TOTAL_A; idx += num_threads) {
      int r = idx / BK;
      int k = idx % BK;
      int64_t row = m_block + r;
      int64_t col = k_base + k;
      smem_A[r][k] = (row < M && col < K) ? A_u8[row * K + col] : 0;
    }
    for (int idx = tid; idx < TOTAL_B; idx += num_threads) {
      int c = idx / BK;
      int k = idx % BK;
      int64_t n_row = n_block + c;
      int64_t col = k_base + k;
      smem_B[c][k] = (n_row < N && col < K) ? B_u8[n_row * K + col] : 0;
    }
  }

  const int64_t k_blk_base = k_base / 32;
  for (int idx = tid; idx < BM * K_BLKS_STAGE; idx += num_threads) {
    int r = idx / K_BLKS_STAGE;
    int kb = idx % K_BLKS_STAGE;
    smem_SFA[r][kb] = decode_e8m0(read_sf(SFA, m_block + r, k_blk_base + kb, M, num_k_blks, sf_layout));
  }
  for (int idx = tid; idx < BN * K_BLKS_STAGE; idx += num_threads) {
    int c = idx / K_BLKS_STAGE;
    int kb = idx % K_BLKS_STAGE;
    smem_SFB[c][kb] = decode_e8m0(read_sf(SFB, n_block + c, k_blk_base + kb, N, num_k_blks, sf_layout));
  }
}

template <bool ALIGNED_16B>
__global__ void laser_cutlass_sm120_tc_mxfp8_smallm_kernel(
    const __nv_fp8_e4m3* __restrict__ A,
    const __nv_fp8_e4m3* __restrict__ B,
    const uint8_t* __restrict__ SFA,
    const uint8_t* __restrict__ SFB,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    void* __restrict__ out_ptr,
    uint8_t* __restrict__ out_sf,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    int epilogue,
    int quantize_out,
    int sf_layout,
    int has_bias,
    int has_residual) {
  constexpr int BM = 16;
  constexpr int BN = 32;
  constexpr int BK = 64;
  constexpr int SA_STRIDE = BK + 16;
  constexpr int SB_STRIDE = BK + 16;

  __shared__ union {
    struct {
      uint8_t A[2][BM][SA_STRIDE];
      uint8_t B[2][BN][SB_STRIDE];
      float SFA[2][BM][BK / 32];
      float SFB[2][BN][BK / 32];
    } ab;
    float c_reduce[2][BM][BN + 1];
  } smem;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int t = lane & 3;

  const int warp_k = warp_id >> 1;  // 0..1 -> 32-elem K block
  const int warp_n = warp_id & 1;   // 0..1 -> 16 cols
  const int warp_n_off = warp_n * 16;
  const int k_blk_start = warp_k * 32;

  const int64_t n_block = static_cast<int64_t>(blockIdx.x) * BN;
  const int64_t m_block = static_cast<int64_t>(blockIdx.y) * BM;
  pdl_wait();
  if (m_block >= M || n_block >= N) {
    pdl_trigger();
    return;
  }

  const int64_t num_k_blks = (K + 31) / 32;
  const int64_t num_k_tiles = (K + BK - 1) / BK;

  float acc[2][4];
  acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
  acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

  int stage = 0;
  load_mxfp8_tiles<BM, BN, BK, ALIGNED_16B>(
      A, B, SFA, SFB,
      smem.ab.A[0], smem.ab.B[0], smem.ab.SFA[0], smem.ab.SFB[0],
      m_block, n_block, 0, M, N, K, num_k_blks, sf_layout, tid, 128);
  if constexpr (ALIGNED_16B) {
    cp_async_wait<0>();
  }
  __syncthreads();

  for (int64_t kt = 0; kt < num_k_tiles; ++kt) {
    const int next_stage = stage ^ 1;
    if (kt + 1 < num_k_tiles) {
      load_mxfp8_tiles<BM, BN, BK, ALIGNED_16B>(
          A, B, SFA, SFB,
          smem.ab.A[next_stage], smem.ab.B[next_stage], smem.ab.SFA[next_stage], smem.ab.SFB[next_stage],
          m_block, n_block, (kt + 1) * BK, M, N, K, num_k_blks, sf_layout, tid, 128);
    }

    float blk_acc[2][4];
    blk_acc[0][0] = blk_acc[0][1] = blk_acc[0][2] = blk_acc[0][3] = 0.0f;
    blk_acc[1][0] = blk_acc[1][1] = blk_acc[1][2] = blk_acc[1][3] = 0.0f;

#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int k0 = k_blk_start + sub * 16;
      const uint32_t a0 = fp8x2_to_bf16x2_u32(&smem.ab.A[stage][grp][k0 + t * 2]);
      const uint32_t a1 = fp8x2_to_bf16x2_u32(&smem.ab.A[stage][grp + 8][k0 + t * 2]);
      const uint32_t a2 = fp8x2_to_bf16x2_u32(&smem.ab.A[stage][grp][k0 + t * 2 + 8]);
      const uint32_t a3 = fp8x2_to_bf16x2_u32(&smem.ab.A[stage][grp + 8][k0 + t * 2 + 8]);

#pragma unroll
      for (int wn = 0; wn < 2; ++wn) {
        const int n0 = warp_n_off + wn * 8;
        const uint32_t b0 = fp8x2_to_bf16x2_u32(&smem.ab.B[stage][n0 + grp][k0 + t * 2]);
        const uint32_t b1 = fp8x2_to_bf16x2_u32(&smem.ab.B[stage][n0 + grp][k0 + t * 2 + 8]);
        mma_m16n8k16_bf16_f32(
            blk_acc[wn][0], blk_acc[wn][1], blk_acc[wn][2], blk_acc[wn][3],
            a0, a1, a2, a3, b0, b1,
            blk_acc[wn][0], blk_acc[wn][1], blk_acc[wn][2], blk_acc[wn][3]);
      }
    }

    const float sfa_top = smem.ab.SFA[stage][grp][warp_k];
    const float sfa_bot = smem.ab.SFA[stage][grp + 8][warp_k];
#pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
      const int n0 = warp_n_off + wn * 8 + t * 2;
      const float sfb_e = smem.ab.SFB[stage][n0][warp_k];
      const float sfb_o = smem.ab.SFB[stage][n0 + 1][warp_k];
      acc[wn][0] += blk_acc[wn][0] * (sfa_top * sfb_e);
      acc[wn][1] += blk_acc[wn][1] * (sfa_top * sfb_o);
      acc[wn][2] += blk_acc[wn][2] * (sfa_bot * sfb_e);
      acc[wn][3] += blk_acc[wn][3] * (sfa_bot * sfb_o);
    }

    if (kt + 1 < num_k_tiles) {
      if constexpr (ALIGNED_16B) {
        cp_async_wait<0>();
      }
      stage = next_stage;
    }
    __syncthreads();
  }

  for (int wn = 0; wn < 2; ++wn) {
    const int n0 = warp_n_off + wn * 8 + t * 2;
    smem.c_reduce[warp_k][grp][n0] = acc[wn][0];
    smem.c_reduce[warp_k][grp][n0 + 1] = acc[wn][1];
    smem.c_reduce[warp_k][grp + 8][n0] = acc[wn][2];
    smem.c_reduce[warp_k][grp + 8][n0 + 1] = acc[wn][3];
  }
  __syncthreads();

  for (int idx = tid; idx < BM * BN; idx += 128) {
    const int r = idx / BN;
    const int c = idx % BN;
    const int64_t row = m_block + r;
    const int64_t col = n_block + c;
    if (row < M && col < N) {
      float val = (smem.c_reduce[0][r][c] + smem.c_reduce[1][r][c]) * alpha;
      if (has_bias && bias != nullptr) {
        val += __bfloat162float(bias[col]);
      }
      val = apply_pointwise_epilogue(val, epilogue);
      if (epilogue == LASER_EPILOGUE_RESIDUAL_ADD && has_residual && residual != nullptr) {
        val += __bfloat162float(residual[row * N + col]);
      }
      if (quantize_out) {
        smem.c_reduce[0][r][c] = val;
      } else {
        static_cast<__nv_bfloat16*>(out_ptr)[row * N + col] = __float2bfloat16_rn(val);
      }
    } else if (quantize_out) {
      smem.c_reduce[0][r][c] = 0.0f;
    }
  }
  if (quantize_out) {
    __syncthreads();
    const int64_t num_n_blks = (N + 31) / 32;
    const int64_t n_blk = blockIdx.x;
    for (int r = warp_id; r < BM; r += 4) {
      const int64_t row = m_block + r;
      const int64_t col = n_block + lane;
      float v = (row < M && col < N) ? smem.c_reduce[0][r][lane] : 0.0f;
      float amax = fabsf(v);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      }
      const uint8_t e8m0 = encode_e8m0_ceil(amax);
      const float inv_scale = 1.0f / decode_e8m0(e8m0);
      if (row < M && lane == 0 && out_sf != nullptr && n_blk < num_n_blks) {
        const int64_t sf_idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                                 ? sf_swizzled_128x4_idx(row, n_blk, num_n_blks)
                                 : sf_linear_idx(row, n_blk, num_n_blks);
        out_sf[sf_idx] = e8m0;
      }
      if (row < M && col < N) {
        static_cast<__nv_fp8_e4m3*>(out_ptr)[row * N + col] = __nv_fp8_e4m3(v * inv_scale);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

template <int BM, int BN, int BK, bool ALIGNED_16B>
__global__ void laser_cutlass_sm120_tc_mxfp8_kernel(
    const __nv_fp8_e4m3* __restrict__ A,
    const __nv_fp8_e4m3* __restrict__ B,
    const uint8_t* __restrict__ SFA,
    const uint8_t* __restrict__ SFB,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    void* __restrict__ out_ptr,
    uint8_t* __restrict__ out_sf,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    int epilogue,
    int quantize_out,
    int sf_layout,
    int has_bias,
    int has_residual) {
  constexpr int SA_STRIDE = BK + 16;
  constexpr int SB_STRIDE = BK + 16;
  constexpr int WARP_M = BM / 2;
  constexpr int WARP_N = BN / 2;
  constexpr int WM_TILES = WARP_M / 16;
  constexpr int WN_TILES = WARP_N / 8;
  constexpr int K_BLKS_STAGE = BK / 32;

  __shared__ union {
    struct {
      uint8_t A[2][BM][SA_STRIDE];
      uint8_t B[2][BN][SB_STRIDE];
      float SFA[2][BM][K_BLKS_STAGE];
      float SFB[2][BN][K_BLKS_STAGE];
    } ab;
    float c_epi[BM][BN + 1];
  } smem;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int t = lane & 3;

  const int wm_id = warp_id >> 1;
  const int wn_id = warp_id & 1;
  const int warp_m_off = wm_id * WARP_M;
  const int warp_n_off = wn_id * WARP_N;

  const int64_t n_block = static_cast<int64_t>(blockIdx.x) * BN;
  const int64_t m_block = static_cast<int64_t>(blockIdx.y) * BM;
  pdl_wait();
  if (m_block >= M || n_block >= N) {
    pdl_trigger();
    return;
  }

  const int64_t num_k_blks = (K + 31) / 32;
  const int64_t num_k_tiles = (K + BK - 1) / BK;

  float acc[WM_TILES][WN_TILES][4];
#pragma unroll
  for (int wm = 0; wm < WM_TILES; ++wm) {
#pragma unroll
    for (int wn = 0; wn < WN_TILES; ++wn) {
      acc[wm][wn][0] = acc[wm][wn][1] = acc[wm][wn][2] = acc[wm][wn][3] = 0.0f;
    }
  }

  int stage = 0;
  load_mxfp8_tiles<BM, BN, BK, ALIGNED_16B>(
      A, B, SFA, SFB,
      smem.ab.A[0], smem.ab.B[0], smem.ab.SFA[0], smem.ab.SFB[0],
      m_block, n_block, 0, M, N, K, num_k_blks, sf_layout, tid, 128);
  if constexpr (ALIGNED_16B) {
    cp_async_wait<0>();
  }
  __syncthreads();

  for (int64_t kt = 0; kt < num_k_tiles; ++kt) {
    const int next_stage = stage ^ 1;
    if (kt + 1 < num_k_tiles) {
      load_mxfp8_tiles<BM, BN, BK, ALIGNED_16B>(
          A, B, SFA, SFB,
          smem.ab.A[next_stage], smem.ab.B[next_stage], smem.ab.SFA[next_stage], smem.ab.SFB[next_stage],
          m_block, n_block, (kt + 1) * BK, M, N, K, num_k_blks, sf_layout, tid, 128);
    }

#pragma unroll
    for (int kb = 0; kb < K_BLKS_STAGE; ++kb) {
      float blk_acc[WM_TILES][WN_TILES][4];
#pragma unroll
      for (int wm = 0; wm < WM_TILES; ++wm) {
#pragma unroll
        for (int wn = 0; wn < WN_TILES; ++wn) {
          blk_acc[wm][wn][0] = blk_acc[wm][wn][1] = blk_acc[wm][wn][2] = blk_acc[wm][wn][3] = 0.0f;
        }
      }

#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int k0 = kb * 32 + sub * 16;
        uint32_t a_reg[WM_TILES][4];
#pragma unroll
        for (int wm = 0; wm < WM_TILES; ++wm) {
          const int m0 = warp_m_off + wm * 16;
          a_reg[wm][0] = fp8x2_to_bf16x2_u32(&smem.ab.A[stage][m0 + grp][k0 + t * 2]);
          a_reg[wm][1] = fp8x2_to_bf16x2_u32(&smem.ab.A[stage][m0 + grp + 8][k0 + t * 2]);
          a_reg[wm][2] = fp8x2_to_bf16x2_u32(&smem.ab.A[stage][m0 + grp][k0 + t * 2 + 8]);
          a_reg[wm][3] = fp8x2_to_bf16x2_u32(&smem.ab.A[stage][m0 + grp + 8][k0 + t * 2 + 8]);
        }

#pragma unroll
        for (int wn = 0; wn < WN_TILES; ++wn) {
          const int n0 = warp_n_off + wn * 8;
          const uint32_t b0 = fp8x2_to_bf16x2_u32(&smem.ab.B[stage][n0 + grp][k0 + t * 2]);
          const uint32_t b1 = fp8x2_to_bf16x2_u32(&smem.ab.B[stage][n0 + grp][k0 + t * 2 + 8]);
#pragma unroll
          for (int wm = 0; wm < WM_TILES; ++wm) {
            mma_m16n8k16_bf16_f32(
                blk_acc[wm][wn][0], blk_acc[wm][wn][1], blk_acc[wm][wn][2], blk_acc[wm][wn][3],
                a_reg[wm][0], a_reg[wm][1], a_reg[wm][2], a_reg[wm][3],
                b0, b1,
                blk_acc[wm][wn][0], blk_acc[wm][wn][1], blk_acc[wm][wn][2], blk_acc[wm][wn][3]);
          }
        }
      }

#pragma unroll
      for (int wm = 0; wm < WM_TILES; ++wm) {
        const int m0 = warp_m_off + wm * 16;
        const float sfa_top = smem.ab.SFA[stage][m0 + grp][kb];
        const float sfa_bot = smem.ab.SFA[stage][m0 + grp + 8][kb];
#pragma unroll
        for (int wn = 0; wn < WN_TILES; ++wn) {
          const int n0 = warp_n_off + wn * 8 + t * 2;
          const float sfb_e = smem.ab.SFB[stage][n0][kb];
          const float sfb_o = smem.ab.SFB[stage][n0 + 1][kb];
          acc[wm][wn][0] += blk_acc[wm][wn][0] * (sfa_top * sfb_e);
          acc[wm][wn][1] += blk_acc[wm][wn][1] * (sfa_top * sfb_o);
          acc[wm][wn][2] += blk_acc[wm][wn][2] * (sfa_bot * sfb_e);
          acc[wm][wn][3] += blk_acc[wm][wn][3] * (sfa_bot * sfb_o);
        }
      }
    }

    if (kt + 1 < num_k_tiles) {
      if constexpr (ALIGNED_16B) {
        cp_async_wait<0>();
      }
      stage = next_stage;
    }
    __syncthreads();
  }

  auto eval_elem = [&](int64_t r, int64_t c, float val) -> float {
    val *= alpha;
    if (has_bias && bias != nullptr) {
      val += __bfloat162float(bias[c]);
    }
    val = apply_pointwise_epilogue(val, epilogue);
    if (epilogue == LASER_EPILOGUE_RESIDUAL_ADD && has_residual && residual != nullptr) {
      val += __bfloat162float(residual[r * N + c]);
    }
    return val;
  };

  if (quantize_out) {
    __syncthreads();
#pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {
      const int lr0 = warp_m_off + wm * 16 + grp;
      const int lr1 = lr0 + 8;
      const int64_t r0 = m_block + lr0;
      const int64_t r1 = m_block + lr1;
#pragma unroll
      for (int wn = 0; wn < WN_TILES; ++wn) {
        const int lc0 = warp_n_off + wn * 8 + t * 2;
        const int64_t c0 = n_block + lc0;
        smem.c_epi[lr0][lc0] = (r0 < M && c0 < N) ? eval_elem(r0, c0, acc[wm][wn][0]) : 0.0f;
        smem.c_epi[lr0][lc0 + 1] = (r0 < M && (c0 + 1) < N) ? eval_elem(r0, c0 + 1, acc[wm][wn][1]) : 0.0f;
        smem.c_epi[lr1][lc0] = (r1 < M && c0 < N) ? eval_elem(r1, c0, acc[wm][wn][2]) : 0.0f;
        smem.c_epi[lr1][lc0 + 1] = (r1 < M && (c0 + 1) < N) ? eval_elem(r1, c0 + 1, acc[wm][wn][3]) : 0.0f;
      }
    }
    __syncthreads();
    const int64_t num_n_blks = (N + 31) / 32;
    constexpr int GROUPS_PER_ROW = BN / 32;
    for (int gid = warp_id; gid < BM * GROUPS_PER_ROW; gid += 4) {
      const int lr = gid / GROUPS_PER_ROW;
      const int g = gid % GROUPS_PER_ROW;
      const int lc = g * 32 + lane;
      const int64_t row = m_block + lr;
      const int64_t col = n_block + lc;
      const int64_t n_blk = col / 32;
      float v = (row < M && col < N) ? smem.c_epi[lr][lc] : 0.0f;
      float amax = fabsf(v);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      }
      const uint8_t e8m0 = encode_e8m0_ceil(amax);
      const float inv_scale = 1.0f / decode_e8m0(e8m0);
      if (row < M && lane == 0 && out_sf != nullptr && n_blk < num_n_blks) {
        const int64_t sf_idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                                 ? sf_swizzled_128x4_idx(row, n_blk, num_n_blks)
                                 : sf_linear_idx(row, n_blk, num_n_blks);
        out_sf[sf_idx] = e8m0;
      }
      if (row < M && col < N) {
        static_cast<__nv_fp8_e4m3*>(out_ptr)[row * N + col] = __nv_fp8_e4m3(v * inv_scale);
      }
    }
  } else {
    auto* out_bf16 = static_cast<__nv_bfloat16*>(out_ptr);
#pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {
      const int64_t r0 = m_block + warp_m_off + wm * 16 + grp;
      const int64_t r1 = r0 + 8;
#pragma unroll
      for (int wn = 0; wn < WN_TILES; ++wn) {
        const int64_t c0 = n_block + warp_n_off + wn * 8 + t * 2;
        if (r0 < M && c0 < N) out_bf16[r0 * N + c0] = __float2bfloat16_rn(eval_elem(r0, c0, acc[wm][wn][0]));
        if (r0 < M && (c0 + 1) < N) out_bf16[r0 * N + c0 + 1] = __float2bfloat16_rn(eval_elem(r0, c0 + 1, acc[wm][wn][1]));
        if (r1 < M && c0 < N) out_bf16[r1 * N + c0] = __float2bfloat16_rn(eval_elem(r1, c0, acc[wm][wn][2]));
        if (r1 < M && (c0 + 1) < N) out_bf16[r1 * N + c0 + 1] = __float2bfloat16_rn(eval_elem(r1, c0 + 1, acc[wm][wn][3]));
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

// ============================================================================
// (c) Fused AdaLN(x, shift, scale) -> GateUp SwiGLU TensorCore Kernel (Small-M)
// ============================================================================
template <bool kApplyNorm, bool kVec16 = false>
__global__ void laser_cutlass_sm120_adaln_swiglu_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_gate_up,  // [2 * N, K]
    const __nv_bfloat16* __restrict__ shift,      // [M, K] or [K]
    const __nv_bfloat16* __restrict__ scale,      // [M, K] or [K]
    const __nv_bfloat16* __restrict__ norm_w,     // [K] optional
    const __nv_bfloat16* __restrict__ bias,       // [2 * N] optional
    __nv_bfloat16* __restrict__ out_bf16,         // [M, N]
    int64_t M,
    int64_t N,
    int64_t K,
    float eps,
    int per_row_mod,
    int has_bias) {
  constexpr int BM = 16;
  constexpr int BN = 32;
  constexpr int BK = 64;
  constexpr int SA_STRIDE = BK + 8;
  constexpr int SB_STRIDE = BK + 8;
  constexpr int WN_TILES = BN / 8;

  __shared__ union {
    struct {
      __nv_bfloat16 A[BM][SA_STRIDE];
      __nv_bfloat16 Bg[BN][SB_STRIDE];
      __nv_bfloat16 Bu[BN][SB_STRIDE];
    } ab;
    struct {
      float gate[4][BM][BN + 1];
      float up[4][BM][BN + 1];
    } c;
  } smem;
  __shared__ float s_mu[BM];
  __shared__ float s_inv_std[BM];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int t = lane & 3;

  const int64_t n_block = static_cast<int64_t>(blockIdx.x) * BN;
  const int64_t m_block = static_cast<int64_t>(blockIdx.y) * BM;
  pdl_wait();
  if (m_block >= M || n_block >= N) {
    pdl_trigger();
    return;
  }

  if constexpr (kApplyNorm) {
    const int r = tid >> 3;
    const int lane_r = tid & 7;
    const int64_t row = m_block + r;
    float sum = 0.0f;
    float sq_sum = 0.0f;
    if (row < M) {
      const __nv_bfloat16* x_row = x + row * K;
      for (int64_t k = lane_r; k < K; k += 8) {
        float v = __bfloat162float(__ldg(&x_row[k]));
        sum += v;
        sq_sum += v * v;
      }
    }
    sum += __shfl_xor_sync(0xffffffff, sum, 4);
    sum += __shfl_xor_sync(0xffffffff, sum, 2);
    sum += __shfl_xor_sync(0xffffffff, sum, 1);
    sq_sum += __shfl_xor_sync(0xffffffff, sq_sum, 4);
    sq_sum += __shfl_xor_sync(0xffffffff, sq_sum, 2);
    sq_sum += __shfl_xor_sync(0xffffffff, sq_sum, 1);
    if (lane_r == 0) {
      float inv_k = 1.0f / static_cast<float>(K);
      float mu = sum * inv_k;
      float var = fmaxf(0.0f, sq_sum * inv_k - mu * mu);
      s_mu[r] = mu;
      s_inv_std[r] = rsqrtf(var + eps);
    }
    __syncthreads();
  }

  float acc_g[WN_TILES][4];
  float acc_u[WN_TILES][4];
#pragma unroll
  for (int wn = 0; wn < WN_TILES; ++wn) {
    acc_g[wn][0] = acc_g[wn][1] = acc_g[wn][2] = acc_g[wn][3] = 0.0f;
    acc_u[wn][0] = acc_u[wn][1] = acc_u[wn][2] = acc_u[wn][3] = 0.0f;
  }

  const __nv_bfloat16* W_gate = w_gate_up;
  const __nv_bfloat16* W_up = w_gate_up + N * K;
  const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.0f);

  for (int64_t k_base = 0; k_base < K; k_base += BK) {
    if constexpr (kVec16 && !kApplyNorm) {
      constexpr int kVecCols = BK / 8;
      {
        const int r = tid / kVecCols;
        const int kv = (tid % kVecCols) * 8;
        const int64_t row = m_block + r;
        const int64_t col = k_base + kv;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (row < M && col < K) {
          v = *reinterpret_cast<const uint4*>(&x[row * K + col]);
        }
        *reinterpret_cast<uint4*>(&smem.ab.A[r][kv]) = v;
      }
      for (int idx = tid; idx < BN * kVecCols; idx += 128) {
        const int c = idx / kVecCols;
        const int kv = (idx % kVecCols) * 8;
        const int64_t n_row = n_block + c;
        const int64_t col = k_base + kv;
        uint4 vg = make_uint4(0u, 0u, 0u, 0u);
        uint4 vu = make_uint4(0u, 0u, 0u, 0u);
        if (n_row < N && col < K) {
          vg = *reinterpret_cast<const uint4*>(&W_gate[n_row * K + col]);
          vu = *reinterpret_cast<const uint4*>(&W_up[n_row * K + col]);
        }
        *reinterpret_cast<uint4*>(&smem.ab.Bg[c][kv]) = vg;
        *reinterpret_cast<uint4*>(&smem.ab.Bu[c][kv]) = vu;
      }
    } else {
      for (int idx = tid; idx < BM * BK; idx += 128) {
        const int r = idx / BK;
        const int k = idx % BK;
        const int64_t row = m_block + r;
        const int64_t col = k_base + k;
        if (row < M && col < K) {
          if constexpr (kApplyNorm) {
            float xv = __bfloat162float(x[row * K + col]);
            float nw = (norm_w != nullptr) ? __bfloat162float(__ldg(&norm_w[col])) : 1.0f;
            int64_t mod_idx = per_row_mod ? (row * K + col) : col;
            float sc = (scale != nullptr) ? __bfloat162float(__ldg(&scale[mod_idx])) : 0.0f;
            float sh = (shift != nullptr) ? __bfloat162float(__ldg(&shift[mod_idx])) : 0.0f;
            float h = ((xv - s_mu[r]) * s_inv_std[r] * nw) * (1.0f + sc) + sh;
            smem.ab.A[r][k] = __float2bfloat16_rn(h);
          } else {
            smem.ab.A[r][k] = x[row * K + col];
          }
        } else {
          smem.ab.A[r][k] = zero_bf16;
        }
      }

      if constexpr (kVec16) {
        constexpr int kVecCols = BK / 8;
        for (int idx = tid; idx < BN * kVecCols; idx += 128) {
          const int c = idx / kVecCols;
          const int kv = (idx % kVecCols) * 8;
          const int64_t n_row = n_block + c;
          const int64_t col = k_base + kv;
          uint4 vg = make_uint4(0u, 0u, 0u, 0u);
          uint4 vu = make_uint4(0u, 0u, 0u, 0u);
          if (n_row < N && col < K) {
            vg = *reinterpret_cast<const uint4*>(&W_gate[n_row * K + col]);
            vu = *reinterpret_cast<const uint4*>(&W_up[n_row * K + col]);
          }
          *reinterpret_cast<uint4*>(&smem.ab.Bg[c][kv]) = vg;
          *reinterpret_cast<uint4*>(&smem.ab.Bu[c][kv]) = vu;
        }
      } else {
        for (int idx = tid; idx < BN * BK; idx += 128) {
          const int c = idx / BK;
          const int k = idx % BK;
          const int64_t n_row = n_block + c;
          const int64_t col = k_base + k;
          if (n_row < N && col < K) {
            smem.ab.Bg[c][k] = W_gate[n_row * K + col];
            smem.ab.Bu[c][k] = W_up[n_row * K + col];
          } else {
            smem.ab.Bg[c][k] = zero_bf16;
            smem.ab.Bu[c][k] = zero_bf16;
          }
        }
      }
    }
    __syncthreads();

    const int k0 = warp_id * 16;
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.ab.A[grp][k0 + t * 2]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.ab.A[grp + 8][k0 + t * 2]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.ab.A[grp][k0 + t * 2 + 8]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.ab.A[grp + 8][k0 + t * 2 + 8]);

#pragma unroll
    for (int wn = 0; wn < WN_TILES; ++wn) {
      const int n0 = wn * 8;
      const uint32_t bg0 = *reinterpret_cast<const uint32_t*>(&smem.ab.Bg[n0 + grp][k0 + t * 2]);
      const uint32_t bg1 = *reinterpret_cast<const uint32_t*>(&smem.ab.Bg[n0 + grp][k0 + t * 2 + 8]);
      mma_m16n8k16_bf16_f32(
          acc_g[wn][0], acc_g[wn][1], acc_g[wn][2], acc_g[wn][3],
          a0, a1, a2, a3, bg0, bg1,
          acc_g[wn][0], acc_g[wn][1], acc_g[wn][2], acc_g[wn][3]);

      const uint32_t bu0 = *reinterpret_cast<const uint32_t*>(&smem.ab.Bu[n0 + grp][k0 + t * 2]);
      const uint32_t bu1 = *reinterpret_cast<const uint32_t*>(&smem.ab.Bu[n0 + grp][k0 + t * 2 + 8]);
      mma_m16n8k16_bf16_f32(
          acc_u[wn][0], acc_u[wn][1], acc_u[wn][2], acc_u[wn][3],
          a0, a1, a2, a3, bu0, bu1,
          acc_u[wn][0], acc_u[wn][1], acc_u[wn][2], acc_u[wn][3]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int wn = 0; wn < WN_TILES; ++wn) {
    const int n0 = wn * 8 + t * 2;
    smem.c.gate[warp_id][grp][n0] = acc_g[wn][0];
    smem.c.gate[warp_id][grp][n0 + 1] = acc_g[wn][1];
    smem.c.gate[warp_id][grp + 8][n0] = acc_g[wn][2];
    smem.c.gate[warp_id][grp + 8][n0 + 1] = acc_g[wn][3];

    smem.c.up[warp_id][grp][n0] = acc_u[wn][0];
    smem.c.up[warp_id][grp][n0 + 1] = acc_u[wn][1];
    smem.c.up[warp_id][grp + 8][n0] = acc_u[wn][2];
    smem.c.up[warp_id][grp + 8][n0 + 1] = acc_u[wn][3];
  }
  __syncthreads();

  for (int idx = tid; idx < BM * BN; idx += 128) {
    const int r = idx / BN;
    const int c = idx % BN;
    const int64_t row = m_block + r;
    const int64_t col = n_block + c;
    if (row < M && col < N) {
      float g = smem.c.gate[0][r][c] + smem.c.gate[1][r][c] +
                smem.c.gate[2][r][c] + smem.c.gate[3][r][c];
      float u = smem.c.up[0][r][c] + smem.c.up[1][r][c] +
                smem.c.up[2][r][c] + smem.c.up[3][r][c];
      if (has_bias && bias != nullptr) {
        g += __bfloat162float(bias[col]);
        u += __bfloat162float(bias[N + col]);
      }
      float silu_g = g / (1.0f + expf(-g));
      out_bf16[row * N + col] = __float2bfloat16_rn(silu_g * u);
    }
  }
  __syncthreads();
  pdl_trigger();
}

// ============================================================================
// Fast warp-shuffle RMSNorm + 1x32 MXFP8 quantize epilogue helpers
// ============================================================================
__global__ void rmsnorm_row_fast_kernel(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ dst,
    int64_t M,
    int64_t N,
    float eps) {
  __shared__ float s_warp[8];
  pdl_wait();
  const int64_t row = blockIdx.x;
  if (row >= M) {
    pdl_trigger();
    return;
  }

  float sq_sum = 0.0f;
  for (int64_t col = threadIdx.x; col < N; col += blockDim.x) {
    float v = __bfloat162float(src[row * N + col]);
    sq_sum += v * v;
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sq_sum += __shfl_xor_sync(0xffffffff, sq_sum, offset);
  }
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) s_warp[warp_id] = sq_sum;
  __syncthreads();

  float total_sq = (threadIdx.x < (blockDim.x >> 5)) ? s_warp[threadIdx.x] : 0.0f;
  if (warp_id == 0) {
    for (int offset = 4; offset > 0; offset >>= 1) {
      total_sq += __shfl_xor_sync(0xffffffff, total_sq, offset);
    }
    if (lane == 0) s_warp[0] = rsqrtf(total_sq / static_cast<float>(N) + eps);
  }
  __syncthreads();

  const float inv_rms = s_warp[0];
  for (int64_t col = threadIdx.x; col < N; col += blockDim.x) {
    float v = __bfloat162float(src[row * N + col]) * inv_rms;
    if (norm_w != nullptr) {
      v *= __bfloat162float(__ldg(&norm_w[col]));
    }
    dst[row * N + col] = __float2bfloat16_rn(v);
  }
  __syncthreads();
  pdl_trigger();
}

__device__ __forceinline__ uint8_t encode_e8m0_int8_ceil(float amax) {
  if (amax <= 0.0f) return 127u;
  float target = amax * (1.0f / 127.0f);
  if (target < 1.17549435e-38f) target = 1.17549435e-38f;
  const uint32_t bits = __float_as_uint(target);
  uint32_t exp_b = (bits >> 23) & 0xffu;
  if ((bits & 0x7fffffu) != 0u && exp_b < 254u) exp_b += 1u;
  if (exp_b > 254u) exp_b = 254u;
  return static_cast<uint8_t>(exp_b);
}

__device__ __forceinline__ float decode_e8m0_u8(uint8_t e8m0) {
  return exp2f(static_cast<float>(static_cast<int>(e8m0) - 127));
}

template <bool SF_IS_E8M0>
__global__ void __launch_bounds__(256) quantize_int8_1x32_vec_kernel(
    const __nv_bfloat16* __restrict__ src,
    int8_t* __restrict__ dst_i8,
    void* __restrict__ dst_sf,
    int64_t M,
    int64_t K,
    int sf_layout) {
  pdl_wait();
  const int64_t num_k_blks = K >> 5;
  const int64_t total_blks = M * num_k_blks;
  const int64_t tid_global = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t blk_idx = tid_global >> 2;
  const bool live = (blk_idx < total_blks);

  const int sub = threadIdx.x & 3;
  const int64_t safe_blk = live ? blk_idx : 0;
  const int64_t row = safe_blk / num_k_blks;
  const int64_t k_blk = safe_blk - row * num_k_blks;
  const int64_t offset = row * K + (k_blk << 5) + (sub << 3);

  uint4 raw = make_uint4(0u, 0u, 0u, 0u);
  if (live) {
    raw = *reinterpret_cast<const uint4*>(src + offset);
  }
  const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float vals[8];
  float local_max = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f2 = __bfloat1622float2(p2[i]);
    vals[2 * i] = f2.x;
    vals[2 * i + 1] = f2.y;
    local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
  }

  local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
  local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));

  uint8_t sc_e8m0 = 127u;
  __nv_bfloat16 sc_bf16 = __float2bfloat16_rn(0.0f);
  float inv_scale = 0.0f;
  if constexpr (SF_IS_E8M0) {
    sc_e8m0 = encode_e8m0_int8_ceil(local_max);
    const float sc_f = decode_e8m0_u8(sc_e8m0);
    inv_scale = (local_max > 0.0f && sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
  } else {
    sc_bf16 = __float2bfloat16_rn(local_max * (1.0f / 127.0f));
    const float sc_f = __bfloat162float(sc_bf16);
    inv_scale = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
  }

  if (live) {
    int8_t q_bytes[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float qf = fminf(127.0f, fmaxf(-127.0f, vals[i] * inv_scale));
      q_bytes[i] = static_cast<int8_t>(__float2int_rn(qf));
    }
    *reinterpret_cast<uint2*>(dst_i8 + offset) = *reinterpret_cast<const uint2*>(q_bytes);
    if (sub == 0) {
      const int64_t sf_idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                               ? sf_swizzled_128x4_idx(row, k_blk, num_k_blks)
                               : sf_linear_idx(row, k_blk, num_k_blks);
      if constexpr (SF_IS_E8M0) {
        static_cast<uint8_t*>(dst_sf)[sf_idx] = sc_e8m0;
      } else {
        static_cast<__nv_bfloat16*>(dst_sf)[sf_idx] = sc_bf16;
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

template <bool SF_IS_E8M0>
__global__ void quantize_int8_1x32_fast_kernel(
    const __nv_bfloat16* __restrict__ src,
    int8_t* __restrict__ dst_i8,
    void* __restrict__ dst_sf,
    int64_t M,
    int64_t K,
    int sf_layout) {
  pdl_wait();
  const int64_t num_k_blks = (K + 31) / 32;
  const int64_t total_blks = M * num_k_blks;
  const int64_t blk_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (blk_idx < total_blks) {
    const int64_t row = blk_idx / num_k_blks;
    const int64_t k_blk = blk_idx % num_k_blks;
    const int64_t k_start = k_blk * 32;

    float vals[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int64_t col = k_start + i;
      const float v = (col < K) ? __bfloat162float(src[row * K + col]) : 0.0f;
      vals[i] = v;
      amax = fmaxf(amax, fabsf(v));
    }

    float inv_scale = 0.0f;
    const int64_t sf_idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                             ? sf_swizzled_128x4_idx(row, k_blk, num_k_blks)
                             : sf_linear_idx(row, k_blk, num_k_blks);
    if constexpr (SF_IS_E8M0) {
      const uint8_t e8m0 = encode_e8m0_int8_ceil(amax);
      const float sc_f = decode_e8m0_u8(e8m0);
      inv_scale = (amax > 0.0f && sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
      static_cast<uint8_t*>(dst_sf)[sf_idx] = e8m0;
    } else {
      const __nv_bfloat16 sc_bf = __float2bfloat16_rn(amax * (1.0f / 127.0f));
      const float sc_f = __bfloat162float(sc_bf);
      inv_scale = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
      static_cast<__nv_bfloat16*>(dst_sf)[sf_idx] = sc_bf;
    }

#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int64_t col = k_start + i;
      if (col < K) {
        const float qf = fminf(127.0f, fmaxf(-127.0f, vals[i] * inv_scale));
        dst_i8[row * K + col] = static_cast<int8_t>(__float2int_rn(qf));
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

__global__ void __launch_bounds__(256) quantize_mxfp8_1x32_vec_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_fp8_e4m3* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sf,
    int64_t M,
    int64_t K,
    int sf_layout) {
#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  const int64_t num_k_blks = K >> 5;
  const int64_t total_blks = M * num_k_blks;
  const int64_t tid_global = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t blk_idx = tid_global >> 2;
  const bool live = (blk_idx < total_blks);

  const int sub = threadIdx.x & 3;
  const int64_t safe_blk = live ? blk_idx : 0;
  const int64_t row = safe_blk / num_k_blks;
  const int64_t k_blk = safe_blk - row * num_k_blks;
  const int64_t offset = row * K + (k_blk << 5) + (sub << 3);

  uint4 raw = make_uint4(0u, 0u, 0u, 0u);
  if (live) {
    raw = *reinterpret_cast<const uint4*>(src + offset);
  }
  const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float vals[8];
  float local_max = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f2 = __bfloat1622float2(p2[i]);
    vals[2 * i] = f2.x;
    vals[2 * i + 1] = f2.y;
    local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
  }

  local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
  local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));

  const uint8_t e8m0 = encode_e8m0_ceil(local_max);
  const float inv_scale = 1.0f / decode_e8m0(e8m0);

  if (live) {
    uint8_t fp8_bytes[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const __nv_fp8_e4m3 q(vals[i] * inv_scale);
      fp8_bytes[i] = *reinterpret_cast<const uint8_t*>(&q);
    }
    *reinterpret_cast<uint2*>(dst_fp8 + offset) = *reinterpret_cast<const uint2*>(fp8_bytes);
    if (sub == 0) {
      const int64_t sf_idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                               ? sf_swizzled_128x4_idx(row, k_blk, num_k_blks)
                               : sf_linear_idx(row, k_blk, num_k_blks);
      dst_sf[sf_idx] = e8m0;
    }
  }
  // Block-scaled MMA consumes the whole 128-row scale tile. Padding rows must
  // carry the neutral E8M0 exponent even when M is a partial tile. Leaving
  // them untouched leaks a previous arena occupant into the hardware scale
  // operand and can produce non-finite results in an otherwise finite GEMM.
  if (blockIdx.x == 0 && sf_layout == LASER_SF_SWIZZLED_128X4) {
    const int64_t padded_rows = ((M + 127) / 128) * 128;
    const int64_t padded_total = padded_rows * num_k_blks;
    const int64_t live_total = M * num_k_blks;
    for (int64_t p = threadIdx.x; p < padded_total; p += blockDim.x) {
      if (p >= live_total) {
        const int64_t pr = p / num_k_blks;
        const int64_t pk = p - pr * num_k_blks;
        dst_sf[sf_swizzled_128x4_idx(pr, pk, num_k_blks)] = 127;
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

__global__ void quantize_mxfp8_1x32_fast_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_fp8_e4m3* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sf,
    int64_t M,
    int64_t K,
    int sf_layout) {
  pdl_wait();
  const int64_t num_k_blks = (K + 31) / 32;
  const int64_t total_blks = M * num_k_blks;
  const int64_t blk_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (blk_idx < total_blks) {
    const int64_t row = blk_idx / num_k_blks;
    const int64_t k_blk = blk_idx % num_k_blks;
    const int64_t k_start = k_blk * 32;

    float vals[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int64_t col = k_start + i;
      float v = (col < K) ? __bfloat162float(src[row * K + col]) : 0.0f;
      vals[i] = v;
      amax = fmaxf(amax, fabsf(v));
    }

    const uint8_t e8m0 = encode_e8m0_ceil(amax);
    const float inv_scale = 1.0f / decode_e8m0(e8m0);
    const int64_t sf_idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                             ? sf_swizzled_128x4_idx(row, k_blk, num_k_blks)
                             : sf_linear_idx(row, k_blk, num_k_blks);
    dst_sf[sf_idx] = e8m0;

#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int64_t col = k_start + i;
      if (col < K) {
        dst_fp8[row * K + col] = __nv_fp8_e4m3(vals[i] * inv_scale);
      }
    }
  }
  if (blockIdx.x == 0 && sf_layout == LASER_SF_SWIZZLED_128X4) {
    const int64_t padded_rows = ((M + 127) / 128) * 128;
    const int64_t padded_total = padded_rows * num_k_blks;
    const int64_t live_total = M * num_k_blks;
    for (int64_t p = threadIdx.x; p < padded_total; p += blockDim.x) {
      if (p >= live_total) {
        const int64_t pr = p / num_k_blks;
        const int64_t pk = p - pr * num_k_blks;
        dst_sf[sf_swizzled_128x4_idx(pr, pk, num_k_blks)] = 127;
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

// Zero-allocation fused GEMM + RMSNorm + 1x32 MXFP8 quantize epilogue kernel (1 CTA per row)
__global__ void cutlass_sm120_gemm_rmsnorm_quantize_row_kernel(
    const void* __restrict__ a_ptr,
    const void* __restrict__ b_ptr,
    const uint8_t* __restrict__ sfa_ptr,
    const uint8_t* __restrict__ sfb_ptr,
    const __nv_bfloat16* __restrict__ bias_ptr,
    const __nv_bfloat16* __restrict__ norm_w_ptr,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    float eps,
    int mxfp8_inputs,
    int sf_layout,
    int has_bias) {
  pdl_wait();
  const int64_t row = blockIdx.x;
  if (row >= M) {
    pdl_trigger();
    return;
  }

  __shared__ float s_warp_sq[8];
  __shared__ float s_a_tile[256];
  __shared__ float s_inv_rms;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int64_t num_k_blks = (K + 31) / 32;
  const int64_t num_n_blks = (N + 31) / 32;

  auto compute_col = [&](int64_t col) -> float {
    float acc = 0.0f;
    for (int64_t k_base = 0; k_base < K; k_base += 256) {
      const int chunk_k = static_cast<int>(min(static_cast<int64_t>(256), K - k_base));
      for (int i = tid; i < chunk_k; i += blockDim.x) {
        if (mxfp8_inputs) {
          const int64_t kb = (k_base + i) / 32;
          const float sa = decode_e8m0(read_sf(sfa_ptr, row, kb, M, num_k_blks, sf_layout));
          s_a_tile[i] = static_cast<float>(static_cast<const __nv_fp8_e4m3*>(a_ptr)[row * K + k_base + i]) * sa;
        } else {
          s_a_tile[i] = __bfloat162float(static_cast<const __nv_bfloat16*>(a_ptr)[row * K + k_base + i]);
        }
      }
      __syncthreads();

      if (col < N) {
        if (mxfp8_inputs) {
          const auto* b_fp8 = static_cast<const __nv_fp8_e4m3*>(b_ptr);
          for (int i = 0; i < chunk_k; i += 32) {
            const int64_t kb = (k_base + i) / 32;
            const float sb = decode_e8m0(read_sf(sfb_ptr, col, kb, N, num_k_blks, sf_layout));
            float sub_dot = 0.0f;
            const int sub_len = min(32, chunk_k - i);
            for (int j = 0; j < sub_len; ++j) {
              sub_dot += s_a_tile[i + j] * static_cast<float>(b_fp8[col * K + k_base + i + j]);
            }
            acc += sub_dot * sb;
          }
        } else {
          const auto* b_bf16 = static_cast<const __nv_bfloat16*>(b_ptr);
          for (int i = 0; i < chunk_k; ++i) {
            acc += s_a_tile[i] * __bfloat162float(b_bf16[col * K + k_base + i]);
          }
        }
      }
      __syncthreads();
    }
    float v = acc * alpha;
    if (has_bias && bias_ptr != nullptr && col < N) {
      v += __bfloat162float(bias_ptr[col]);
    }
    return v;
  };

  float sq_sum = 0.0f;
  for (int64_t n_blk_base = 0; n_blk_base < num_n_blks; n_blk_base += 8) {
    const int64_t n_blk = n_blk_base + warp_id;
    const int64_t col = n_blk * 32 + lane;
    const float v = compute_col(col);
    if (col < N) {
      sq_sum += v * v;
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, offset);
  }
  if (lane == 0) s_warp_sq[warp_id] = sq_sum;
  __syncthreads();

  if (warp_id == 0) {
    float total_sq = (lane < 8) ? s_warp_sq[lane] : 0.0f;
    for (int offset = 4; offset > 0; offset >>= 1) {
      total_sq += __shfl_xor_sync(0xffffffffu, total_sq, offset);
    }
    if (lane == 0) {
      s_inv_rms = rsqrtf(total_sq / static_cast<float>(N) + eps);
    }
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;

  for (int64_t n_blk_base = 0; n_blk_base < num_n_blks; n_blk_base += 8) {
    const int64_t n_blk = n_blk_base + warp_id;
    const int64_t col = n_blk * 32 + lane;
    float v = compute_col(col);
    if (col < N) {
      v *= inv_rms;
      if (norm_w_ptr != nullptr) {
        v *= __bfloat162float(norm_w_ptr[col]);
      }
    } else {
      v = 0.0f;
    }

    float amax = (col < N) ? fabsf(v) : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    if (n_blk < num_n_blks) {
      const uint8_t e8m0 = encode_e8m0_ceil(amax);
      const float inv_scale = 1.0f / decode_e8m0(e8m0);
      if (lane == 0 && out_sf != nullptr) {
        const int64_t sf_idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                                 ? sf_swizzled_128x4_idx(row, n_blk, num_n_blks)
                                 : sf_linear_idx(row, n_blk, num_n_blks);
        out_sf[sf_idx] = e8m0;
      }
      if (col < N) {
        out_fp8[row * N + col] = __nv_fp8_e4m3(v * inv_scale);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

// ============================================================================
// (d) SM120a Block-Scaled NVFP4 (1x16 E2M1 + UE4M3) CuTe TensorCore GEMM
// ============================================================================
// During parameter initialization, minimize error over neighboring *stored*
// E4M3 scales. The ceiling scale is always included. Smaller values allow
// bounded clipping of isolated outliers, larger ones can move the block away
// from a poorly placed codebook transition. Unquantized values never leave
// the registers and this search is not repeated on dynamic activations.
__device__ __forceinline__ uint8_t refine_weight_scale(
    const float (&v)[8], uint8_t initial) {
  float best = CUDART_INF_F;
  int selected = initial;
  // One FP8 exponent interval above, half an interval below the ceiling.
#pragma unroll 1
  for (int delta = -4; delta <= 8; ++delta) {
    const int code = max(1, min(126, static_cast<int>(initial) + delta));
    const float scale = decode_ue4m3_sm120(static_cast<uint8_t>(code));
    const float inv = __frcp_rn(scale);
    float error = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float a = fabsf(v[j]);
      const float t = a * inv;
      const float q = t < 0.25f ? 0.f : t < 0.75f ? 0.5f : t < 1.25f ? 1.f
                    : t < 1.75f ? 1.5f : t < 2.5f ? 2.f : t < 3.5f ? 3.f
                    : t < 5.f ? 4.f : 6.f;
      float residual = fmaf(q, scale, -a);
      error = fmaf(residual, residual, error);
    }
    error += __shfl_xor_sync(0xffffffffu, error, 1);
    if (error < best) { best = error; selected = code; }
  }
  return static_cast<uint8_t>(selected);
}

__global__ void __launch_bounds__(256) quantize_nvfp4_1x16_vec_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_sf,
    int64_t M,
    int64_t K,
    float inv_global_scale,
    int sf_layout, bool is_weight) {
#if __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
#endif
  const int64_t num_k_blks = K >> 4;
  const int64_t total_blks = M * num_k_blks;
  const int64_t tid_global = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t blk_idx = tid_global >> 1;
  const bool live = (blk_idx < total_blks);

  const int sub = threadIdx.x & 1;
  const int64_t safe_blk = live ? blk_idx : 0;
  const int64_t row = safe_blk / num_k_blks;
  const int64_t k_blk = safe_blk - row * num_k_blks;
  const int64_t offset = row * K + (k_blk << 4) + (sub << 3);

  uint4 raw = make_uint4(0u, 0u, 0u, 0u);
  if (live) {
    raw = *reinterpret_cast<const uint4*>(src + offset);
  }
  const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float vals[8];
  float local_max = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f2 = __bfloat1622float2(p2[i]);
    const float v0 = f2.x * inv_global_scale;
    const float v1 = f2.y * inv_global_scale;
    vals[2 * i] = v0;
    vals[2 * i + 1] = v1;
    local_max = fmaxf(local_max, fmaxf(fabsf(v0), fabsf(v1)));
  }

  local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));
  uint8_t ue4m3 = encode_ue4m3_ceil_sm120(fmaxf(local_max / 6.0f, 1e-6f));
  if (is_weight) ue4m3 = refine_weight_scale(vals, ue4m3);
  const float inv_scale = 1.0f / fmaxf(decode_ue4m3_sm120(ue4m3), 1e-8f);

  if (live) {
    uint32_t packed = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t nib = static_cast<uint32_t>(encode_e2m1_sm120(vals[i] * inv_scale)) & 0xFu;
      packed |= (nib << (i * 4));
    }
    *reinterpret_cast<uint32_t*>(dst_fp4 + (offset >> 1)) = packed;
    if (sub == 0) {
      const int64_t sf_idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                               ? sf_swizzled_128x4_idx(row, k_blk, num_k_blks)
                               : sf_linear_idx(row, k_blk, num_k_blks);
      dst_sf[sf_idx] = ue4m3;
    }
  }
  __syncthreads();
  pdl_trigger();
}

__global__ void quantize_nvfp4_1x16_fast_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_sf,
    int64_t M,
    int64_t K,
    float inv_global_scale,
    int sf_layout) {
  pdl_wait();
  const int64_t num_k_blks = (K + 15) / 16;
  const int64_t total_blks = M * num_k_blks;
  const int64_t blk_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (blk_idx < total_blks) {
    const int64_t row = blk_idx / num_k_blks;
    const int64_t k_blk = blk_idx % num_k_blks;
    const int64_t k_start = k_blk * 16;

    float vals[16];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int64_t col = k_start + i;
      float v = (col < K) ? __bfloat162float(src[row * K + col]) * inv_global_scale : 0.0f;
      vals[i] = v;
      amax = fmaxf(amax, fabsf(v));
    }

    const uint8_t ue4m3 = encode_ue4m3_ceil_sm120(fmaxf(amax / 6.0f, 1e-6f));
    const float inv_scale = 1.0f / fmaxf(decode_ue4m3_sm120(ue4m3), 1e-8f);
    const int64_t sf_idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                             ? sf_swizzled_128x4_idx(row, k_blk, num_k_blks)
                             : sf_linear_idx(row, k_blk, num_k_blks);
    dst_sf[sf_idx] = ue4m3;

    const int64_t packed_k = (K + 1) / 2;
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
      const int64_t col = k_start + i;
      if (col < K) {
        const uint8_t lo = encode_e2m1_sm120(vals[i] * inv_scale);
        const uint8_t hi = (col + 1 < K) ? encode_e2m1_sm120(vals[i + 1] * inv_scale) : 0u;
        dst_fp4[row * packed_k + (col >> 1)] = static_cast<uint8_t>((hi << 4) | (lo & 0xFu));
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

template <int BM, int BN>
__global__ void laser_cutlass_sm120_tc_nvfp4_kernel(
    const uint8_t* __restrict__ A_fp4,
    const uint8_t* __restrict__ B_fp4,
    const uint8_t* __restrict__ SFA,
    const uint8_t* __restrict__ SFB,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    void* __restrict__ out_ptr,
    uint8_t* __restrict__ out_sf,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    int epilogue,
    int quantize_out,
    int sf_layout,
    int has_bias,
    int has_residual) {
  // 2x2 warps (128 threads): each warp computes WM_TILES x WN_TILES of 16x8x64 SM120 NVFP4 MMA
  constexpr int BK = 64;
  constexpr int PACKED_BK = BK / 2;  // 32 bytes per row
  constexpr int SF_K_BLKS = BK / 16; // 4 scale factors per row
  constexpr int WARP_M = BM / 2;
  constexpr int WARP_N = BN / 2;
  constexpr int WM_TILES = WARP_M / 16;
  constexpr int WN_TILES = WARP_N / 8;

  using Nvfp4Atom = cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS<
      cutlass::float_e2m1_t,
      cutlass::float_e2m1_t,
      float,
      cutlass::float_ue4m3_t,
      16>;

  __shared__ union {
    struct {
      uint8_t A[BM][PACKED_BK];
      uint8_t B[BN][PACKED_BK];
      uint8_t SFA[BM][SF_K_BLKS];
      uint8_t SFB[BN][SF_K_BLKS];
    } ab;
    float c_epi[BM][BN + 1];
  } smem;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int t0 = lane & 3;
  const int t1 = lane >> 2;
  const int sfa_row_in_atom = (lane & 1) * 8 + (lane >> 2);
  const int sfb_col_in_atom = lane >> 2;

  const int wm_id = warp_id >> 1;
  const int wn_id = warp_id & 1;
  const int warp_m_off = wm_id * WARP_M;
  const int warp_n_off = wn_id * WARP_N;

  const int64_t n_block = static_cast<int64_t>(blockIdx.x) * BN;
  const int64_t m_block = static_cast<int64_t>(blockIdx.y) * BM;
  pdl_wait();
  if (m_block >= M || n_block >= N) {
    pdl_trigger();
    return;
  }

  const int64_t packed_k = (K + 1) / 2;
  const int64_t num_k_blks = (K + 15) / 16;
  const int64_t num_k_tiles = (K + BK - 1) / BK;

  float acc[WM_TILES][WN_TILES][4];
#pragma unroll
  for (int wm = 0; wm < WM_TILES; ++wm) {
#pragma unroll
    for (int wn = 0; wn < WN_TILES; ++wn) {
      acc[wm][wn][0] = acc[wm][wn][1] = acc[wm][wn][2] = acc[wm][wn][3] = 0.0f;
    }
  }

  for (int64_t kt = 0; kt < num_k_tiles; ++kt) {
    const int64_t k_byte_base = kt * PACKED_BK;
    const int64_t k_blk_base = kt * SF_K_BLKS;

    for (int idx = tid; idx < BM * PACKED_BK; idx += 128) {
      const int r = idx / PACKED_BK;
      const int kb = idx % PACKED_BK;
      const int64_t row = m_block + r;
      smem.ab.A[r][kb] = (row < M && (k_byte_base + kb) < packed_k)
                             ? A_fp4[row * packed_k + k_byte_base + kb]
                             : 0u;
    }
    for (int idx = tid; idx < BN * PACKED_BK; idx += 128) {
      const int c = idx / PACKED_BK;
      const int kb = idx % PACKED_BK;
      const int64_t col = n_block + c;
      smem.ab.B[c][kb] = (col < N && (k_byte_base + kb) < packed_k)
                             ? B_fp4[col * packed_k + k_byte_base + kb]
                             : 0u;
    }
    for (int idx = tid; idx < BM * SF_K_BLKS; idx += 128) {
      const int r = idx / SF_K_BLKS;
      const int g = idx % SF_K_BLKS;
      smem.ab.SFA[r][g] = read_sf_nvfp4(SFA, m_block + r, k_blk_base + g, M, num_k_blks, sf_layout);
    }
    for (int idx = tid; idx < BN * SF_K_BLKS; idx += 128) {
      const int c = idx / SF_K_BLKS;
      const int g = idx % SF_K_BLKS;
      smem.ab.SFB[c][g] = read_sf_nvfp4(SFB, n_block + c, k_blk_base + g, N, num_k_blks, sf_layout);
    }
    __syncthreads();

#pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {
      const int m0 = warp_m_off + wm * 16;
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
      uint32_t a_reg[4] = {0, 0, 0, 0};
#pragma unroll
      for (int r_idx = 0; r_idx < 4; ++r_idx) {
        const int v1 = r_idx & 1;
        const int v2 = (r_idx >> 1) & 1;
        uint32_t reg = 0;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
          const int off = t0 * 128 + t1 + b * 16 + v1 * 8 + v2 * 512;
          const int m = off % 16;
          const int k = off / 16;
          const uint8_t packed_byte = smem.ab.A[m0 + m][k >> 1];
          const uint8_t nib = (k & 1) ? (packed_byte >> 4) : (packed_byte & 0xFu);
          reg |= static_cast<uint32_t>(nib) << (b * 4);
        }
        a_reg[r_idx] = reg;
      }

      uint32_t sfa_reg = 0;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        sfa_reg |= static_cast<uint32_t>(smem.ab.SFA[m0 + sfa_row_in_atom][g]) << (g * 8);
      }

#pragma unroll
      for (int wn = 0; wn < WN_TILES; ++wn) {
        const int n0 = warp_n_off + wn * 8;
        uint32_t b_reg[2] = {0, 0};
#pragma unroll
        for (int r_idx = 0; r_idx < 2; ++r_idx) {
          uint32_t reg = 0;
#pragma unroll
          for (int b = 0; b < 8; ++b) {
            const int off = t0 * 64 + t1 + b * 8 + r_idx * 256;
            const int n = off % 8;
            const int k = off / 8;
            const uint8_t packed_byte = smem.ab.B[n0 + n][k >> 1];
            const uint8_t nib = (k & 1) ? (packed_byte >> 4) : (packed_byte & 0xFu);
            reg |= static_cast<uint32_t>(nib) << (b * 4);
          }
          b_reg[r_idx] = reg;
        }

        uint32_t sfb_reg = 0;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          sfb_reg |= static_cast<uint32_t>(smem.ab.SFB[n0 + sfb_col_in_atom][g]) << (g * 8);
        }

        Nvfp4Atom::fma(
            acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
            a_reg[0], a_reg[1], a_reg[2], a_reg[3],
            b_reg[0], b_reg[1],
            acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
            sfa_reg, sfb_reg);
      }
#else
      for (int wn = 0; wn < WN_TILES; ++wn) {
        const int n0 = warp_n_off + wn * 8;
        for (int g = 0; g < 4; ++g) {
          const float sa0 = decode_ue4m3_sm120(smem.ab.SFA[m0 + t1][g]);
          const float sa1 = decode_ue4m3_sm120(smem.ab.SFA[m0 + t1 + 8][g]);
          const float sb0 = decode_ue4m3_sm120(smem.ab.SFB[n0 + t0 * 2][g]);
          const float sb1 = decode_ue4m3_sm120(smem.ab.SFB[n0 + t0 * 2 + 1][g]);
          float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
          for (int kk = 0; kk < 16; ++kk) {
            const int k = g * 16 + kk;
            const uint8_t pa0 = smem.ab.A[m0 + t1][k >> 1];
            const uint8_t pa1 = smem.ab.A[m0 + t1 + 8][k >> 1];
            const uint8_t pb0 = smem.ab.B[n0 + t0 * 2][k >> 1];
            const uint8_t pb1 = smem.ab.B[n0 + t0 * 2 + 1][k >> 1];
            const float va0 = decode_e2m1_sm120((k & 1) ? (pa0 >> 4) : (pa0 & 0xFu));
            const float va1 = decode_e2m1_sm120((k & 1) ? (pa1 >> 4) : (pa1 & 0xFu));
            const float vb0 = decode_e2m1_sm120((k & 1) ? (pb0 >> 4) : (pb0 & 0xFu));
            const float vb1 = decode_e2m1_sm120((k & 1) ? (pb1 >> 4) : (pb1 & 0xFu));
            d00 += va0 * vb0; d01 += va0 * vb1;
            d10 += va1 * vb0; d11 += va1 * vb1;
          }
          acc[wm][wn][0] += d00 * (sa0 * sb0);
          acc[wm][wn][1] += d01 * (sa0 * sb1);
          acc[wm][wn][2] += d10 * (sa1 * sb0);
          acc[wm][wn][3] += d11 * (sa1 * sb1);
        }
      }
#endif
    }
    __syncthreads();
  }

  auto eval_elem = [&](int64_t r, int64_t c, float val) -> float {
    val *= alpha;
    if (has_bias && bias != nullptr) {
      val += __bfloat162float(bias[c]);
    }
    val = apply_pointwise_epilogue(val, epilogue);
    if (epilogue == LASER_EPILOGUE_RESIDUAL_ADD && has_residual && residual != nullptr) {
      val += __bfloat162float(residual[r * N + c]);
    }
    return val;
  };

  if (quantize_out) {
    __syncthreads();
#pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {
      const int lr0 = warp_m_off + wm * 16 + t1;
      const int lr1 = lr0 + 8;
      const int64_t r0 = m_block + lr0;
      const int64_t r1 = m_block + lr1;
#pragma unroll
      for (int wn = 0; wn < WN_TILES; ++wn) {
        const int lc0 = warp_n_off + wn * 8 + t0 * 2;
        const int64_t c0 = n_block + lc0;
        smem.c_epi[lr0][lc0] = (r0 < M && c0 < N) ? eval_elem(r0, c0, acc[wm][wn][0]) : 0.0f;
        smem.c_epi[lr0][lc0 + 1] = (r0 < M && (c0 + 1) < N) ? eval_elem(r0, c0 + 1, acc[wm][wn][1]) : 0.0f;
        smem.c_epi[lr1][lc0] = (r1 < M && c0 < N) ? eval_elem(r1, c0, acc[wm][wn][2]) : 0.0f;
        smem.c_epi[lr1][lc0 + 1] = (r1 < M && (c0 + 1) < N) ? eval_elem(r1, c0 + 1, acc[wm][wn][3]) : 0.0f;
      }
    }
    __syncthreads();
    const int64_t num_n_blks = (N + 31) / 32;
    constexpr int GROUPS_PER_ROW = BN / 32;
    for (int gid = warp_id; gid < BM * GROUPS_PER_ROW; gid += 4) {
      const int lr = gid / GROUPS_PER_ROW;
      const int g = gid % GROUPS_PER_ROW;
      const int lc = g * 32 + lane;
      const int64_t row = m_block + lr;
      const int64_t col = n_block + lc;
      const int64_t n_blk = col / 32;
      float v = (row < M && col < N) ? smem.c_epi[lr][lc] : 0.0f;
      float amax = fabsf(v);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      }
      const uint8_t e8m0 = encode_e8m0_ceil(amax);
      const float inv_scale = 1.0f / decode_e8m0(e8m0);
      if (row < M && lane == 0 && out_sf != nullptr && n_blk < num_n_blks) {
        const int64_t sf_idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                                 ? sf_swizzled_128x4_idx(row, n_blk, num_n_blks)
                                 : sf_linear_idx(row, n_blk, num_n_blks);
        out_sf[sf_idx] = e8m0;
      }
      if (row < M && col < N) {
        static_cast<__nv_fp8_e4m3*>(out_ptr)[row * N + col] = __nv_fp8_e4m3(v * inv_scale);
      }
    }
  } else {
    auto* out_bf16 = static_cast<__nv_bfloat16*>(out_ptr);
#pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {
      const int64_t r0 = m_block + warp_m_off + wm * 16 + t1;
      const int64_t r1 = r0 + 8;
#pragma unroll
      for (int wn = 0; wn < WN_TILES; ++wn) {
        const int64_t c0 = n_block + warp_n_off + wn * 8 + t0 * 2;
        if (r0 < M && c0 < N) out_bf16[r0 * N + c0] = __float2bfloat16_rn(eval_elem(r0, c0, acc[wm][wn][0]));
        if (r0 < M && (c0 + 1) < N) out_bf16[r0 * N + c0 + 1] = __float2bfloat16_rn(eval_elem(r0, c0 + 1, acc[wm][wn][1]));
        if (r1 < M && c0 < N) out_bf16[r1 * N + c0] = __float2bfloat16_rn(eval_elem(r1, c0, acc[wm][wn][2]));
        if (r1 < M && (c0 + 1) < N) out_bf16[r1 * N + c0 + 1] = __float2bfloat16_rn(eval_elem(r1, c0 + 1, acc[wm][wn][3]));
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

// ============================================================================
// (e) SM120a INT8 / FP8 TensorCore Uncovered GEMM + Dequant Epilogue
// ============================================================================
template <int BM, int BN, int BK, bool IS_INT8>
__global__ void laser_cutlass_sm120_tc_i8_fp8_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const float* __restrict__ SA,
    const float* __restrict__ SB,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out_bf16,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    int epilogue,
    int has_bias,
    int has_residual) {
  constexpr int WARP_M = BM / 2;
  constexpr int WARP_N = BN / 2;
  constexpr int WM_TILES = WARP_M / 16;
  constexpr int WN_TILES = WARP_N / 8;
  constexpr int K_STEPS = BK / 32;

  __shared__ uint8_t smem_A[BM][BK + 16];
  __shared__ uint8_t smem_B[BN][BK + 16];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int t = lane & 3;

  const int wm_id = warp_id >> 1;
  const int wn_id = warp_id & 1;
  const int warp_m_off = wm_id * WARP_M;
  const int warp_n_off = wn_id * WARP_N;

  const int64_t n_block = static_cast<int64_t>(blockIdx.x) * BN;
  const int64_t m_block = static_cast<int64_t>(blockIdx.y) * BM;
  pdl_wait();
  if (m_block >= M || n_block >= N) {
    pdl_trigger();
    return;
  }

  int32_t acc_i32[WM_TILES][WN_TILES][4];
  float acc_f32[WM_TILES][WN_TILES][4];
#pragma unroll
  for (int wm = 0; wm < WM_TILES; ++wm) {
#pragma unroll
    for (int wn = 0; wn < WN_TILES; ++wn) {
      for (int i = 0; i < 4; ++i) {
        acc_i32[wm][wn][i] = 0;
        acc_f32[wm][wn][i] = 0.0f;
      }
    }
  }

  for (int64_t k_base = 0; k_base < K; k_base += BK) {
    for (int idx = tid; idx < BM * BK; idx += 128) {
      const int r = idx / BK;
      const int k = idx % BK;
      const int64_t row = m_block + r;
      smem_A[r][k] = (row < M && (k_base + k) < K) ? A[row * K + k_base + k] : 0u;
    }
    for (int idx = tid; idx < BN * BK; idx += 128) {
      const int c = idx / BK;
      const int k = idx % BK;
      const int64_t col = n_block + c;
      smem_B[c][k] = (col < N && (k_base + k) < K) ? B[col * K + k_base + k] : 0u;
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < K_STEPS; ++ks) {
      const int k0 = ks * 32;
      uint32_t a_reg[WM_TILES][4];
#pragma unroll
      for (int wm = 0; wm < WM_TILES; ++wm) {
        const int m0 = warp_m_off + wm * 16;
        a_reg[wm][0] = *reinterpret_cast<const uint32_t*>(&smem_A[m0 + grp][k0 + t * 4]);
        a_reg[wm][1] = *reinterpret_cast<const uint32_t*>(&smem_A[m0 + grp + 8][k0 + t * 4]);
        a_reg[wm][2] = *reinterpret_cast<const uint32_t*>(&smem_A[m0 + grp][k0 + t * 4 + 16]);
        a_reg[wm][3] = *reinterpret_cast<const uint32_t*>(&smem_A[m0 + grp + 8][k0 + t * 4 + 16]);
      }

#pragma unroll
      for (int wn = 0; wn < WN_TILES; ++wn) {
        const int n0 = warp_n_off + wn * 8;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_B[n0 + grp][k0 + t * 4]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_B[n0 + grp][k0 + t * 4 + 16]);
#pragma unroll
        for (int wm = 0; wm < WM_TILES; ++wm) {
          if constexpr (IS_INT8) {
            mma_m16n8k32_s8_s32(
                acc_i32[wm][wn][0], acc_i32[wm][wn][1], acc_i32[wm][wn][2], acc_i32[wm][wn][3],
                a_reg[wm][0], a_reg[wm][1], a_reg[wm][2], a_reg[wm][3],
                b0, b1,
                acc_i32[wm][wn][0], acc_i32[wm][wn][1], acc_i32[wm][wn][2], acc_i32[wm][wn][3]);
          } else {
            mma_m16n8k32_e4m3_f32(
                acc_f32[wm][wn][0], acc_f32[wm][wn][1], acc_f32[wm][wn][2], acc_f32[wm][wn][3],
                a_reg[wm][0], a_reg[wm][1], a_reg[wm][2], a_reg[wm][3],
                b0, b1,
                acc_f32[wm][wn][0], acc_f32[wm][wn][1], acc_f32[wm][wn][2], acc_f32[wm][wn][3]);
          }
        }
      }
    }
    __syncthreads();
  }

  auto store_elem = [&](int64_t r, int64_t c, float raw) {
    if (r >= M || c >= N) return;
    const float sa = (SA != nullptr) ? SA[r] : 1.0f;
    const float sb = (SB != nullptr) ? SB[c] : 1.0f;
    float val = raw * sa * sb * alpha;
    if (has_bias && bias != nullptr) {
      val += __bfloat162float(bias[c]);
    }
    val = apply_pointwise_epilogue(val, epilogue);
    if (epilogue == LASER_EPILOGUE_RESIDUAL_ADD && has_residual && residual != nullptr) {
      val += __bfloat162float(residual[r * N + c]);
    }
    out_bf16[r * N + c] = __float2bfloat16_rn(val);
  };

#pragma unroll
  for (int wm = 0; wm < WM_TILES; ++wm) {
    const int64_t r0 = m_block + warp_m_off + wm * 16 + grp;
    const int64_t r1 = r0 + 8;
#pragma unroll
    for (int wn = 0; wn < WN_TILES; ++wn) {
      const int64_t c0 = n_block + warp_n_off + wn * 8 + t * 2;
      if constexpr (IS_INT8) {
        store_elem(r0, c0, static_cast<float>(acc_i32[wm][wn][0]));
        store_elem(r0, c0 + 1, static_cast<float>(acc_i32[wm][wn][1]));
        store_elem(r1, c0, static_cast<float>(acc_i32[wm][wn][2]));
        store_elem(r1, c0 + 1, static_cast<float>(acc_i32[wm][wn][3]));
      } else {
        store_elem(r0, c0, acc_f32[wm][wn][0]);
        store_elem(r0, c0 + 1, acc_f32[wm][wn][1]);
        store_elem(r1, c0, acc_f32[wm][wn][2]);
        store_elem(r1, c0 + 1, acc_f32[wm][wn][3]);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

struct Fp4OutWsState {
  std::once_flag init_once;
  void* ws = nullptr;
  float* norm_one = nullptr;
  bool ready = false;
};

Fp4OutWsState& fp4out_ws() {
  static Fp4OutWsState s;
  return s;
}

bool ensure_fp4out_ws(cudaStream_t stream) {
  auto& st = fp4out_ws();
  if (st.ready) return true;
  auto do_init = [&st]() {
    std::call_once(st.init_once, [&st]() {
      constexpr size_t kWsBytes = 16ULL * 1024 * 1024;
      if (cudaMalloc(&st.ws, kWsBytes) == cudaSuccess &&
          cudaMalloc(&st.norm_one, sizeof(float)) == cudaSuccess) {
        const float one = 1.0f;
        cudaMemcpy(st.norm_one, &one, sizeof(float), cudaMemcpyHostToDevice);
        st.ready = true;
      } else {
        if (st.ws) cudaFree(st.ws);
        if (st.norm_one) cudaFree(st.norm_one);
        st.ws = nullptr;
        st.norm_one = nullptr;
        st.ready = false;
      }
    });
  };
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamGetCaptureInfo(stream, &cap, nullptr) == cudaSuccess) {
    if (cap == cudaStreamCaptureStatusNone) {
      do_init();
    } else if (cap == cudaStreamCaptureStatusActive) {
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) {
        do_init();
        (void)cudaThreadExchangeStreamCaptureMode(&mode);
      } else {
        cudaGetLastError();
      }
    }
  }
  return st.ready;
}

template <template <class> class ActivationFn>
cudaError_t launch_cutlass_nvfp4_fp4out_tpl(
    const void* A_packed, const void* B_packed,
    const void* SFA, const void* SFB,
    const void* bias_bf16,
    void* D_packed, void* SFD,
    int M, int N, int K, float alpha, int enable_pdl, cudaStream_t stream) {
  using namespace cute;
  using ElementA = cutlass::float_e2m1_t;
  using ElementB = cutlass::float_e2m1_t;
  using ElementC = cutlass::bfloat16_t;
  using ElementD = cutlass::float_e2m1_t;
  using ElementSFD = cutlass::float_ue4m3_t;
  using ElementBias = cutlass::bfloat16_t;
  using ElementAccumulator = float;
  using ElementCompute = float;
  using ElementSF = cutlass::float_ue4m3_t;

  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutC = cutlass::layout::ColumnMajor;
  using LayoutD = cutlass::layout::RowMajor;
  using LayoutSFDTag = cutlass::layout::RowMajor;

  using ElementPairA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
  using ElementPairB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;

  constexpr int AlignmentA = 16 * 8 / cutlass::sizeof_bits<ElementA>::value;
  constexpr int AlignmentB = 16 * 8 / cutlass::sizeof_bits<ElementB>::value;
  constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
  constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

  using TileShape = Shape<_128, _128, _256>;
  using ClusterShape = Shape<_1, _1, _1>;
  using Sm1xxBlkScaledConfig = cutlass::detail::Sm1xxBlockScaledConfig<16>;
  constexpr int OutputSFVectorSize = 16;

  using FusionOperation = cutlass::epilogue::fusion::LinCombPerColBiasEltActBlockScaleFactor<
      ActivationFn,
      OutputSFVectorSize,
      ElementD,
      ElementCompute,
      ElementSFD,
      LayoutSFDTag,
      ElementBias>;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp,
      TileShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAccumulator, ElementCompute,
      ElementC, LayoutC, AlignmentC,
      ElementD, LayoutD, AlignmentD,
      cutlass::epilogue::collective::EpilogueScheduleAuto,
      FusionOperation>::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp,
      ElementPairA, LayoutA, AlignmentA,
      ElementPairB, LayoutB, AlignmentB,
      ElementAccumulator,
      TileShape, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<
          static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
      cutlass::gemm::KernelTmaWarpSpecializedPingpong>::CollectiveOp;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue,
      cutlass::gemm::PersistentScheduler>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  if (!ensure_fp4out_ws(stream)) return cudaErrorMemoryAllocation;

  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;
  StrideA strA = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(M, K, 1));
  StrideB strB = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(N, K, 1));
  StrideC strC = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(M, N, 1));
  StrideD strD = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(M, N, 1));

  auto problem_MNKL = cute::make_shape(M, N, K, 1);
  auto layout_SFA = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(problem_MNKL);
  auto layout_SFB = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(problem_MNKL);

  using ArrayElementA = typename Gemm::GemmKernel::CollectiveMainloop::ArrayElementA;
  using ArrayElementB = typename Gemm::GemmKernel::CollectiveMainloop::ArrayElementB;

  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {M, N, K, 1},
      {
          reinterpret_cast<ArrayElementA const*>(A_packed), strA,
          reinterpret_cast<ArrayElementB const*>(B_packed), strB,
          reinterpret_cast<ElementSF const*>(SFA), layout_SFA,
          reinterpret_cast<ElementSF const*>(SFB), layout_SFB
      },
      {
          {alpha, 0.0f},
          nullptr, strC,
          reinterpret_cast<ElementD*>(D_packed), strD
      }
  };
  args.epilogue.thread.bias_ptr = reinterpret_cast<ElementBias const*>(bias_bf16);
  args.epilogue.thread.block_scale_factor_ptr = reinterpret_cast<ElementSFD*>(SFD);
  args.epilogue.thread.norm_constant_ptr = fp4out_ws().norm_one;

  Gemm gemm;
  size_t ws_size = Gemm::get_workspace_size(args);
  if (ws_size > 16ULL * 1024 * 1024) return cudaErrorMemoryAllocation;
  if (gemm.can_implement(args) != cutlass::Status::kSuccess) return cudaErrorNotSupported;
  if (gemm.initialize(args, fp4out_ws().ws, stream) != cutlass::Status::kSuccess) {
    return cudaErrorInvalidValue;
  }
  if (gemm.run(stream, nullptr, enable_pdl != 0) != cutlass::Status::kSuccess) {
    return cudaErrorUnknown;
  }
  return cudaSuccess;
}

}  // namespace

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
    cudaStream_t stream) {
  const int64_t M = meta.M;
  const int64_t N = meta.N;
  const int64_t K = meta.K;

  if (N == 0 && M > 0 && K > 0) {
    const float inv_gs = (meta.global_scale > 0.0f) ? (1.0f / meta.global_scale) : 1.0f;
    const uintptr_t src_addr = reinterpret_cast<uintptr_t>(a_ptr);
    const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(out_ptr);
    if ((K & 15) == 0 && (src_addr & 15) == 0 && (dst_addr & 3) == 0) {
      const int64_t num_k_blks = K >> 4;
      const int64_t total_threads = M * num_k_blks * 2;
      constexpr int threads = 256;
      const int blocks = static_cast<int>((total_threads + threads - 1) / threads);
      return launch_with_pdl(
          quantize_nvfp4_1x16_vec_kernel, dim3(blocks), dim3(threads), 0, stream, meta.use_pdl,
          static_cast<const __nv_bfloat16*>(a_ptr),
          static_cast<uint8_t*>(out_ptr),
          static_cast<uint8_t*>(out_sf_ptr),
          M, K, inv_gs, meta.sf_layout, meta.op_kind == 1);
    }
    const int64_t num_k_blks = (K + 15) / 16;
    const int64_t total_blks = M * num_k_blks;
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total_blks + threads - 1) / threads);
    return launch_with_pdl(
        quantize_nvfp4_1x16_fast_kernel, dim3(blocks), dim3(threads), 0, stream, meta.use_pdl,
        static_cast<const __nv_bfloat16*>(a_ptr),
        static_cast<uint8_t*>(out_ptr),
        static_cast<uint8_t*>(out_sf_ptr),
        M, K, inv_gs, meta.sf_layout);
  }

  if (M <= 0 || N <= 0 || K <= 0) {
    return cudaErrorInvalidValue;
  }

  if (try_cublaslt_matmul_sm120(
          a_ptr, b_ptr, sfa_ptr, sfb_ptr, bias_ptr, residual_or_norm_w_ptr,
          out_ptr, meta, stream)) {
    return cudaGetLastError();
  }
  if (sfa_ptr == nullptr && sfb_ptr != nullptr &&
      (meta.epilogue == LASER_EPILOGUE_NONE || meta.epilogue == LASER_EPILOGUE_RESIDUAL_ADD ||
       meta.epilogue == LASER_EPILOGUE_GELU || meta.epilogue == LASER_EPILOGUE_SILU)) {
    const float eff_alpha = meta.alpha * ((meta.global_scale > 0.0f) ? meta.global_scale : 1.0f);
    if (laser_curated_w4a16_skinny_epi_sm120(
            a_ptr, b_ptr, sfb_ptr,
            (meta.has_bias ? bias_ptr : nullptr),
            (meta.has_residual ? residual_or_norm_w_ptr : nullptr),
            out_ptr, M, N, K, eff_alpha, meta.sf_layout, meta.epilogue, meta.use_pdl,
            static_cast<void*>(stream)) == cudaSuccess) {
      return cudaSuccess;
    }
  }
  if (sfa_ptr == nullptr || sfb_ptr == nullptr) {
    return cudaErrorInvalidValue;
  }

  if (M > 64 && meta.quantize_out == LASER_PRECISION_NVFP4 && out_sf_ptr != nullptr &&
      meta.sf_layout == LASER_SF_SWIZZLED_128X4 && meta.has_residual == 0 &&
      (N & 31) == 0 && (K & 63) == 0 &&
      (meta.epilogue == LASER_EPILOGUE_GELU || meta.epilogue == LASER_EPILOGUE_SILU ||
       meta.epilogue == LASER_EPILOGUE_NONE)) {
    const float eff_a = (meta.alpha != 0.0f ? meta.alpha : 1.0f) *
                        ((meta.global_scale > 0.0f) ? meta.global_scale : 1.0f);
    if (laser_cutlass_nvfp4_gelu_fp4out_sm120(
            a_ptr, b_ptr, sfa_ptr, sfb_ptr,
            meta.has_bias ? bias_ptr : nullptr,
            out_ptr, out_sf_ptr, M, N, K, eff_a, meta.epilogue,
            meta.use_pdl, static_cast<void*>(stream)) == 0) {
      return cudaSuccess;
    }
  }

  const int pointwise_epi = (meta.epilogue == LASER_EPILOGUE_RMSNORM) ? LASER_EPILOGUE_NONE : meta.epilogue;
  const float effective_alpha = meta.alpha * ((meta.global_scale > 0.0f) ? meta.global_scale : 1.0f);
  dim3 block(128);
  cudaError_t status = cudaSuccess;
  if (M <= 32) {
    dim3 grid(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>((M + 31) / 32));
    status = launch_with_pdl(
        laser_cutlass_sm120_tc_nvfp4_kernel<32, 32>,
        grid, block, 0, stream, meta.use_pdl,
        static_cast<const uint8_t*>(a_ptr),
        static_cast<const uint8_t*>(b_ptr),
        static_cast<const uint8_t*>(sfa_ptr),
        static_cast<const uint8_t*>(sfb_ptr),
        static_cast<const __nv_bfloat16*>(bias_ptr),
        static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr),
        out_ptr,
        static_cast<uint8_t*>(out_sf_ptr),
        M, N, K, effective_alpha, pointwise_epi, meta.quantize_out,
        meta.sf_layout, meta.has_bias, meta.has_residual);
  } else {
    dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
    status = launch_with_pdl(
        laser_cutlass_sm120_tc_nvfp4_kernel<64, 64>,
        grid, block, 0, stream, meta.use_pdl,
        static_cast<const uint8_t*>(a_ptr),
        static_cast<const uint8_t*>(b_ptr),
        static_cast<const uint8_t*>(sfa_ptr),
        static_cast<const uint8_t*>(sfb_ptr),
        static_cast<const __nv_bfloat16*>(bias_ptr),
        static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr),
        out_ptr,
        static_cast<uint8_t*>(out_sf_ptr),
        M, N, K, effective_alpha, pointwise_epi, meta.quantize_out,
        meta.sf_layout, meta.has_bias, meta.has_residual);
  }

  if (status != cudaSuccess) return status;

  if (meta.epilogue == LASER_EPILOGUE_RMSNORM) {
    constexpr int norm_threads = 256;
    status = launch_with_pdl(
        rmsnorm_row_fast_kernel,
        dim3(static_cast<unsigned>(M)), dim3(norm_threads), 0, stream, meta.use_pdl,
        static_cast<const __nv_bfloat16*>(out_ptr),
        static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr),
        static_cast<__nv_bfloat16*>(out_ptr),
        M, N, meta.eps);
  }
  return status;
}

cudaError_t launch_cutlass_sm120_int8_gemm(
    const void* a_ptr,
    const void* b_ptr,
    const void* sa_ptr,
    const void* sb_ptr,
    const void* bias_ptr,
    const void* residual_or_norm_w_ptr,
    void* out_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream) {
  const int64_t M = meta.M;
  const int64_t N = meta.N;
  const int64_t K = meta.K;
  if (M <= 0 || N <= 0 || K <= 0) {
    return cudaErrorInvalidValue;
  }

  if (try_cublaslt_matmul_sm120(
          a_ptr, b_ptr, sa_ptr, sb_ptr, bias_ptr, residual_or_norm_w_ptr,
          out_ptr, meta, stream)) {
    return cudaGetLastError();
  }

  const int pointwise_epi = (meta.epilogue == LASER_EPILOGUE_RMSNORM) ? LASER_EPILOGUE_NONE : meta.epilogue;
  dim3 block(128);
  dim3 grid(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>((M + 31) / 32));
  cudaError_t status = cudaSuccess;
  if (meta.precision_mode == LASER_PRECISION_FP8) {
    status = launch_with_pdl(
        laser_cutlass_sm120_tc_i8_fp8_kernel<32, 32, 64, false>,
        grid, block, 0, stream, meta.use_pdl,
        static_cast<const uint8_t*>(a_ptr),
        static_cast<const uint8_t*>(b_ptr),
        static_cast<const float*>(sa_ptr),
        static_cast<const float*>(sb_ptr),
        static_cast<const __nv_bfloat16*>(bias_ptr),
        static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr),
        static_cast<__nv_bfloat16*>(out_ptr),
        M, N, K, meta.alpha, pointwise_epi, meta.has_bias, meta.has_residual);
  } else {
    status = launch_with_pdl(
        laser_cutlass_sm120_tc_i8_fp8_kernel<32, 32, 64, true>,
        grid, block, 0, stream, meta.use_pdl,
        static_cast<const uint8_t*>(a_ptr),
        static_cast<const uint8_t*>(b_ptr),
        static_cast<const float*>(sa_ptr),
        static_cast<const float*>(sb_ptr),
        static_cast<const __nv_bfloat16*>(bias_ptr),
        static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr),
        static_cast<__nv_bfloat16*>(out_ptr),
        M, N, K, meta.alpha, pointwise_epi, meta.has_bias, meta.has_residual);
  }

  if (status != cudaSuccess) return status;

  if (meta.epilogue == LASER_EPILOGUE_RMSNORM) {
    constexpr int norm_threads = 256;
    status = launch_with_pdl(
        rmsnorm_row_fast_kernel,
        dim3(static_cast<unsigned>(M)), dim3(norm_threads), 0, stream, meta.use_pdl,
        static_cast<const __nv_bfloat16*>(out_ptr),
        static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr),
        static_cast<__nv_bfloat16*>(out_ptr),
        M, N, meta.eps);
  }
  return status;
}

cudaError_t launch_cutlass_sm120_adaln_swiglu(
    const void* x_ptr,
    const void* w_gate_up_ptr,
    const void* shift_ptr,
    const void* scale_ptr,
    const void* norm_w_ptr,
    const void* bias_ptr,
    void* out_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream) {
  const int64_t M = meta.M;
  const int64_t N = meta.N;
  const int64_t K = meta.K;
  if (M <= 0 || N <= 0 || K <= 0) {
    return cudaErrorInvalidValue;
  }
  dim3 block(128);
  dim3 grid(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>((M + 15) / 16));
  const bool apply_norm = !(shift_ptr == nullptr && scale_ptr == nullptr && norm_w_ptr == nullptr &&
                            meta.has_norm_w == 0 && meta.has_ada_shift == 0 && meta.has_ada_scale == 0);
  const bool vec16 = ((K & 7) == 0) &&
                     ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(w_gate_up_ptr) & 15u) == 0u) &&
                     (((static_cast<size_t>(N) * K * sizeof(__nv_bfloat16)) & 15u) == 0u);
  if (apply_norm) {
    return launch_with_pdl(
        vec16 ? laser_cutlass_sm120_adaln_swiglu_kernel<true, true>
              : laser_cutlass_sm120_adaln_swiglu_kernel<true, false>,
        grid, block, 0, stream, meta.use_pdl,
        static_cast<const __nv_bfloat16*>(x_ptr),
        static_cast<const __nv_bfloat16*>(w_gate_up_ptr),
        static_cast<const __nv_bfloat16*>(shift_ptr),
        static_cast<const __nv_bfloat16*>(scale_ptr),
        static_cast<const __nv_bfloat16*>(norm_w_ptr),
        static_cast<const __nv_bfloat16*>(bias_ptr),
        static_cast<__nv_bfloat16*>(out_ptr),
        M, N, K, meta.eps, meta.has_residual, meta.has_bias);
  }
  return launch_with_pdl(
      vec16 ? laser_cutlass_sm120_adaln_swiglu_kernel<false, true>
            : laser_cutlass_sm120_adaln_swiglu_kernel<false, false>,
      grid, block, 0, stream, meta.use_pdl,
      static_cast<const __nv_bfloat16*>(x_ptr),
      static_cast<const __nv_bfloat16*>(w_gate_up_ptr),
      static_cast<const __nv_bfloat16*>(shift_ptr),
      static_cast<const __nv_bfloat16*>(scale_ptr),
      static_cast<const __nv_bfloat16*>(norm_w_ptr),
      static_cast<const __nv_bfloat16*>(bias_ptr),
      static_cast<__nv_bfloat16*>(out_ptr),
      M, N, K, meta.eps, meta.has_residual, meta.has_bias);
}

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
    cudaStream_t stream) {
  if (meta.precision_mode == LASER_PRECISION_NVFP4) {
    return launch_cutlass_sm120_nvfp4_gemm(
        a_ptr, b_ptr, sfa_ptr, sfb_ptr, bias_ptr, residual_or_norm_w_ptr,
        out_ptr, out_sf_ptr, meta, stream);
  }
  if (meta.precision_mode == LASER_PRECISION_INT8 && meta.N > 0 &&
      (meta.mxfp8_inputs != 0 || sfa_ptr != nullptr)) {
    return launch_cutlass_sm120_int8_gemm(
        a_ptr, b_ptr, sfa_ptr, sfb_ptr, bias_ptr, residual_or_norm_w_ptr,
        out_ptr, meta, stream);
  }
  if (meta.precision_mode == LASER_PRECISION_FP8 && meta.N > 0) {
    return launch_cutlass_sm120_int8_gemm(
        a_ptr, b_ptr, sfa_ptr, sfb_ptr, bias_ptr, residual_or_norm_w_ptr,
        out_ptr, meta, stream);
  }

  const int64_t M = meta.M;
  const int64_t N = meta.N;
  const int64_t K = meta.K;

  if (N == 0 && M > 0 && K > 0) {
    if (meta.precision_mode == LASER_PRECISION_INT8) {
      const int sf_is_e8m0 = (meta.op_kind == 2 || meta.dtype_out == LASER_DTYPE_E8M0) ? 1 : 0;
      return static_cast<cudaError_t>(laser_quantize_int8_b32_sm120(
          a_ptr, out_ptr, out_sf_ptr, M, K, sf_is_e8m0, meta.sf_layout, meta.use_pdl,
          static_cast<void*>(stream)));
    }
    const uintptr_t src_addr = reinterpret_cast<uintptr_t>(a_ptr);
    const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(out_ptr);
    if ((K & 31) == 0 && (src_addr & 15) == 0 && (dst_addr & 7) == 0) {
      const int64_t num_k_blks = K >> 5;
      const int64_t total_threads = M * num_k_blks * 4;
      constexpr int threads = 256;
      const int blocks = static_cast<int>((total_threads + threads - 1) / threads);
      return launch_with_pdl(
          quantize_mxfp8_1x32_vec_kernel, dim3(blocks), dim3(threads), 0, stream, meta.use_pdl,
          static_cast<const __nv_bfloat16*>(a_ptr),
          static_cast<__nv_fp8_e4m3*>(out_ptr),
          static_cast<uint8_t*>(out_sf_ptr),
          M, K, meta.sf_layout);
    }
    const int64_t num_k_blks = (K + 31) / 32;
    const int64_t total_blks = M * num_k_blks;
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total_blks + threads - 1) / threads);
    return launch_with_pdl(
        quantize_mxfp8_1x32_fast_kernel, dim3(blocks), dim3(threads), 0, stream, meta.use_pdl,
        static_cast<const __nv_bfloat16*>(a_ptr),
        static_cast<__nv_fp8_e4m3*>(out_ptr),
        static_cast<uint8_t*>(out_sf_ptr),
        M, K, meta.sf_layout);
  }

  if (meta.tile_config == 3) {
    return launch_cutlass_sm120_adaln_swiglu(
        a_ptr, b_ptr, sfa_ptr, sfb_ptr, residual_or_norm_w_ptr, bias_ptr, out_ptr, meta, stream);
  }

  if (M <= 0 || N <= 0 || K <= 0) {
    return cudaErrorInvalidValue;
  }

  // Zero cudaMallocAsync: fused RMSNorm + quantize_out runs directly in-CTA
  if (meta.epilogue == LASER_EPILOGUE_RMSNORM && meta.quantize_out) {
    return launch_with_pdl(
        cutlass_sm120_gemm_rmsnorm_quantize_row_kernel,
        dim3(static_cast<unsigned>(M)), dim3(256), 0, stream, meta.use_pdl,
        a_ptr, b_ptr,
        static_cast<const uint8_t*>(sfa_ptr),
        static_cast<const uint8_t*>(sfb_ptr),
        static_cast<const __nv_bfloat16*>(bias_ptr),
        static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr),
        static_cast<__nv_fp8_e4m3*>(out_ptr),
        static_cast<uint8_t*>(out_sf_ptr),
        M, N, K, meta.alpha, meta.eps, meta.mxfp8_inputs, meta.sf_layout, meta.has_bias);
  }

  // An explicit W8A8 skinny command has its own ABI and cost. Ordinary MX
  // projections must not silently re-enter it based on the row count.
  if (try_cublaslt_matmul_sm120(
          a_ptr, b_ptr, sfa_ptr, sfb_ptr, bias_ptr, residual_or_norm_w_ptr,
          out_ptr, meta, stream)) {
    return cudaGetLastError();
  }

  const int pointwise_epi = (meta.epilogue == LASER_EPILOGUE_RMSNORM) ? LASER_EPILOGUE_NONE : meta.epilogue;
  const uintptr_t a_addr = reinterpret_cast<uintptr_t>(a_ptr);
  const uintptr_t b_addr = reinterpret_cast<uintptr_t>(b_ptr);
  auto* out_sf = static_cast<uint8_t*>(out_sf_ptr);

  cudaError_t status = cudaSuccess;
  if (meta.precision_mode == LASER_PRECISION_INT8 && !meta.mxfp8_inputs && sfa_ptr == nullptr) {
    if (sfb_ptr == nullptr && meta.op_kind != 3) {
      return cudaErrorInvalidValue;
    }
    const int w_fmt =
        (meta.block_size == 0 && meta.op_kind == 3)
            ? LASER_W8_FMT_INT8
            : ((meta.op_kind == 2) ? LASER_W8_FMT_INT8_B32_E8M0 : LASER_W8_FMT_INT8_B32);
    const float alpha_v = (meta.alpha != 0.0f) ? meta.alpha : 1.0f;
    const void* res_arg =
        (meta.epilogue == LASER_EPILOGUE_RMSNORM) ? nullptr
        : (meta.has_residual ? residual_or_norm_w_ptr : nullptr);
    status = static_cast<cudaError_t>(laser_curated_w8a16_skinny_epi_sm120(
        a_ptr, b_ptr, sfb_ptr,
        (meta.has_bias ? bias_ptr : nullptr),
        res_arg,
        out_ptr, M, N, K, w_fmt, alpha_v,
        meta.sf_layout, pointwise_epi, meta.use_pdl, static_cast<void*>(stream)));
    if (status != cudaSuccess) return status;
    if (meta.epilogue == LASER_EPILOGUE_RMSNORM) {
      constexpr int norm_threads = 256;
      status = launch_with_pdl(
          rmsnorm_row_fast_kernel,
          dim3(static_cast<unsigned>(M)), dim3(norm_threads), 0, stream, meta.use_pdl,
          static_cast<const __nv_bfloat16*>(out_ptr),
          static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr),
          static_cast<__nv_bfloat16*>(out_ptr),
          M, N, meta.eps);
    }
    return status;
  }

  if (meta.precision_mode == LASER_PRECISION_MXFP8 && !meta.mxfp8_inputs) {
    if (sfb_ptr != nullptr &&
        (meta.epilogue == LASER_EPILOGUE_NONE || meta.epilogue == LASER_EPILOGUE_RESIDUAL_ADD ||
         meta.epilogue == LASER_EPILOGUE_GELU || meta.epilogue == LASER_EPILOGUE_SILU)) {
      const float alpha_v = (meta.alpha != 0.0f) ? meta.alpha : 1.0f;
      if (laser_curated_w8a16_skinny_epi_sm120(
              a_ptr, b_ptr, sfb_ptr,
              (meta.has_bias ? bias_ptr : nullptr),
              (meta.has_residual ? residual_or_norm_w_ptr : nullptr),
              out_ptr, M, N, K, LASER_W8_FMT_MXFP8, alpha_v,
              meta.sf_layout, meta.epilogue, meta.use_pdl, static_cast<void*>(stream)) == cudaSuccess) {
        return cudaSuccess;
      }
    }
    return cudaErrorInvalidValue;
  }
  if (meta.mxfp8_inputs) {
    const bool aligned_16b = (K % 16 == 0) && ((a_addr & 15) == 0) && ((b_addr & 15) == 0);
    const auto* a_fp8 = static_cast<const __nv_fp8_e4m3*>(a_ptr);
    const auto* b_fp8 = static_cast<const __nv_fp8_e4m3*>(b_ptr);
    const auto* sfa = static_cast<const uint8_t*>(sfa_ptr);
    const auto* sfb = static_cast<const uint8_t*>(sfb_ptr);
    const auto* bias = static_cast<const __nv_bfloat16*>(bias_ptr);
    const auto* res = static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr);

    dim3 block(128);
    if (M <= 16) {
      dim3 grid(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>((M + 15) / 16));
      if (aligned_16b) {
        status = launch_with_pdl(
            laser_cutlass_sm120_tc_mxfp8_smallm_kernel<true>,
            grid, block, 0, stream, meta.use_pdl,
            a_fp8, b_fp8, sfa, sfb, bias, res, out_ptr, out_sf,
            M, N, K, meta.alpha, pointwise_epi, meta.quantize_out, meta.sf_layout, meta.has_bias, meta.has_residual);
      } else {
        status = launch_with_pdl(
            laser_cutlass_sm120_tc_mxfp8_smallm_kernel<false>,
            grid, block, 0, stream, meta.use_pdl,
            a_fp8, b_fp8, sfa, sfb, bias, res, out_ptr, out_sf,
            M, N, K, meta.alpha, pointwise_epi, meta.quantize_out, meta.sf_layout, meta.has_bias, meta.has_residual);
      }
    } else if (M <= 64) {
      dim3 grid(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>((M + 31) / 32));
      if (aligned_16b) {
        status = launch_with_pdl(
            laser_cutlass_sm120_tc_mxfp8_kernel<32, 32, 64, true>,
            grid, block, 0, stream, meta.use_pdl,
            a_fp8, b_fp8, sfa, sfb, bias, res, out_ptr, out_sf,
            M, N, K, meta.alpha, pointwise_epi, meta.quantize_out, meta.sf_layout, meta.has_bias, meta.has_residual);
      } else {
        status = launch_with_pdl(
            laser_cutlass_sm120_tc_mxfp8_kernel<32, 32, 64, false>,
            grid, block, 0, stream, meta.use_pdl,
            a_fp8, b_fp8, sfa, sfb, bias, res, out_ptr, out_sf,
            M, N, K, meta.alpha, pointwise_epi, meta.quantize_out, meta.sf_layout, meta.has_bias, meta.has_residual);
      }
    } else {
      dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
      if (aligned_16b) {
        status = launch_with_pdl(
            laser_cutlass_sm120_tc_mxfp8_kernel<64, 64, 64, true>,
            grid, block, 0, stream, meta.use_pdl,
            a_fp8, b_fp8, sfa, sfb, bias, res, out_ptr, out_sf,
            M, N, K, meta.alpha, pointwise_epi, meta.quantize_out, meta.sf_layout, meta.has_bias, meta.has_residual);
      } else {
        status = launch_with_pdl(
            laser_cutlass_sm120_tc_mxfp8_kernel<64, 64, 64, false>,
            grid, block, 0, stream, meta.use_pdl,
            a_fp8, b_fp8, sfa, sfb, bias, res, out_ptr, out_sf,
            M, N, K, meta.alpha, pointwise_epi, meta.quantize_out, meta.sf_layout, meta.has_bias, meta.has_residual);
      }
    }
  } else {
    const bool aligned_16b = (K % 8 == 0) && ((a_addr & 15) == 0) && ((b_addr & 15) == 0);
    const auto* a_bf16 = static_cast<const __nv_bfloat16*>(a_ptr);
    const auto* b_bf16 = static_cast<const __nv_bfloat16*>(b_ptr);
    const auto* bias = static_cast<const __nv_bfloat16*>(bias_ptr);
    const auto* res = static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr);

    dim3 block(128);
    if (M <= 16) {
      dim3 grid(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>((M + 15) / 16));
      if (aligned_16b) {
        status = launch_with_pdl(
            laser_cutlass_sm120_tc_gemm_bf16_smallm_kernel<true>,
            grid, block, 0, stream, meta.use_pdl,
            a_bf16, b_bf16, bias, res, out_ptr, out_sf,
            M, N, K, meta.alpha, pointwise_epi, meta.quantize_out, meta.sf_layout, meta.has_bias, meta.has_residual);
      } else {
        status = launch_with_pdl(
            laser_cutlass_sm120_tc_gemm_bf16_smallm_kernel<false>,
            grid, block, 0, stream, meta.use_pdl,
            a_bf16, b_bf16, bias, res, out_ptr, out_sf,
            M, N, K, meta.alpha, pointwise_epi, meta.quantize_out, meta.sf_layout, meta.has_bias, meta.has_residual);
      }
    } else if (M <= 64) {
      dim3 grid(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>((M + 31) / 32));
      if (aligned_16b) {
        status = launch_with_pdl(
            laser_cutlass_sm120_tc_gemm_bf16_kernel<32, 32, 64, true>,
            grid, block, 0, stream, meta.use_pdl,
            a_bf16, b_bf16, bias, res, out_ptr, out_sf,
            M, N, K, meta.alpha, pointwise_epi, meta.quantize_out, meta.sf_layout, meta.has_bias, meta.has_residual);
      } else {
        status = launch_with_pdl(
            laser_cutlass_sm120_tc_gemm_bf16_kernel<32, 32, 64, false>,
            grid, block, 0, stream, meta.use_pdl,
            a_bf16, b_bf16, bias, res, out_ptr, out_sf,
            M, N, K, meta.alpha, pointwise_epi, meta.quantize_out, meta.sf_layout, meta.has_bias, meta.has_residual);
      }
    } else {
      dim3 grid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 63) / 64));
      if (aligned_16b) {
        status = launch_with_pdl(
            laser_cutlass_sm120_tc_gemm_bf16_kernel<64, 128, 32, true>,
            grid, block, 0, stream, meta.use_pdl,
            a_bf16, b_bf16, bias, res, out_ptr, out_sf,
            M, N, K, meta.alpha, pointwise_epi, meta.quantize_out, meta.sf_layout, meta.has_bias, meta.has_residual);
      } else {
        status = launch_with_pdl(
            laser_cutlass_sm120_tc_gemm_bf16_kernel<64, 128, 32, false>,
            grid, block, 0, stream, meta.use_pdl,
            a_bf16, b_bf16, bias, res, out_ptr, out_sf,
            M, N, K, meta.alpha, pointwise_epi, meta.quantize_out, meta.sf_layout, meta.has_bias, meta.has_residual);
      }
    }
  }

  if (status != cudaSuccess) return status;

  if (meta.epilogue == LASER_EPILOGUE_RMSNORM) {
    constexpr int norm_threads = 256;
    status = launch_with_pdl(
        rmsnorm_row_fast_kernel,
        dim3(static_cast<unsigned>(M)), dim3(norm_threads), 0, stream, meta.use_pdl,
        static_cast<const __nv_bfloat16*>(out_ptr),
        static_cast<const __nv_bfloat16*>(residual_or_norm_w_ptr),
        static_cast<__nv_bfloat16*>(out_ptr),
        M, N, meta.eps);
  }
  return status;
}

}  // namespace laser_hal

extern "C" int laser_quantize_int8_b32_sm120(
    const void* w_bf16,
    void* out_int8,
    void* out_sf,
    int64_t N,
    int64_t K,
    int sf_is_e8m0,
    int sf_layout,
    int enable_pdl,
    void* stream) {
  using namespace laser_hal;
  if (!w_bf16 || !out_int8 || !out_sf || N <= 0 || K <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const uintptr_t src_addr = reinterpret_cast<uintptr_t>(w_bf16);
  const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(out_int8);
  if ((K & 31) == 0 && (src_addr & 15) == 0 && (dst_addr & 7) == 0) {
    const int64_t num_k_blks = K >> 5;
    const int64_t total_threads = N * num_k_blks * 4;
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total_threads + threads - 1) / threads);
    if (sf_is_e8m0) {
      return static_cast<int>(launch_with_pdl(
          quantize_int8_1x32_vec_kernel<true>, dim3(blocks), dim3(threads), 0, st, enable_pdl,
          static_cast<const __nv_bfloat16*>(w_bf16),
          static_cast<int8_t*>(out_int8), out_sf, N, K, sf_layout));
    }
    return static_cast<int>(launch_with_pdl(
        quantize_int8_1x32_vec_kernel<false>, dim3(blocks), dim3(threads), 0, st, enable_pdl,
        static_cast<const __nv_bfloat16*>(w_bf16),
        static_cast<int8_t*>(out_int8), out_sf, N, K, sf_layout));
  }
  const int64_t num_k_blks = (K + 31) / 32;
  const int64_t total_blks = N * num_k_blks;
  constexpr int threads = 256;
  const int blocks = static_cast<int>((total_blks + threads - 1) / threads);
  if (sf_is_e8m0) {
    return static_cast<int>(launch_with_pdl(
        quantize_int8_1x32_fast_kernel<true>, dim3(blocks), dim3(threads), 0, st, enable_pdl,
        static_cast<const __nv_bfloat16*>(w_bf16),
        static_cast<int8_t*>(out_int8), out_sf, N, K, sf_layout));
  }
  return static_cast<int>(launch_with_pdl(
      quantize_int8_1x32_fast_kernel<false>, dim3(blocks), dim3(threads), 0, st, enable_pdl,
      static_cast<const __nv_bfloat16*>(w_bf16),
      static_cast<int8_t*>(out_int8), out_sf, N, K, sf_layout));
}

extern "C" int laser_cutlass_nvfp4_gelu_fp4out_sm120(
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
    void* stream) {
  using namespace laser_hal;
  if (!a_packed || !b_packed || !sfa || !sfb || !d_packed || !sfd ||
      M < 1 || N < 32 || K < 64 || (N & 31) != 0 || (K & 63) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const float eff_alpha = (alpha != 0.0f) ? alpha : 1.0f;
  if (epilogue == LASER_EPILOGUE_GELU) {
    return static_cast<int>(launch_cutlass_nvfp4_fp4out_tpl<cutlass::epilogue::thread::GELU_taylor>(
        a_packed, b_packed, sfa, sfb, bias_bf16, d_packed, sfd,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        eff_alpha, enable_pdl, st));
  }
  if (epilogue == LASER_EPILOGUE_SILU) {
    return static_cast<int>(launch_cutlass_nvfp4_fp4out_tpl<cutlass::epilogue::thread::SiLu>(
        a_packed, b_packed, sfa, sfb, bias_bf16, d_packed, sfd,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        eff_alpha, enable_pdl, st));
  }
  if (epilogue == LASER_EPILOGUE_NONE) {
    return static_cast<int>(launch_cutlass_nvfp4_fp4out_tpl<cutlass::epilogue::thread::Identity>(
        a_packed, b_packed, sfa, sfb, bias_bf16, d_packed, sfd,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        eff_alpha, enable_pdl, st));
  }
  return static_cast<int>(cudaErrorInvalidValue);
}
