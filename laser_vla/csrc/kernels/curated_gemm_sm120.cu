// SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
// ATTRIBUTION: source_repo=https://github.com/LiangSu8899/FlashRT.git commit=a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004 file=csrc/kernels/w4a16_gemm_sm120.cu;csrc/kernels/w4a16_mrows_edge_sm120.cu;csrc/kernels/fp4_w4a4_mma_cksplit_sm120.cu;csrc/kernels/fp4_w4a4_mma_warpsplit_sm120.cu;csrc/kernels/bf16_matvec_sm120.cu;csrc/gemm/fp4/nvfp4_skinny_common.cuh;csrc/kernels/fused_sm120/fused_nvfp4_product.cuh symbol=w4a16_gemm_sm120_bf16;w4a16_mrows_edge_sm120_bf16;fp4_w4a4_mma_cksplit_bf16out;fp4_w4a4_mma_sm120_warpsplit_bf16out;bf16_matvec_sm120_bf16;mma_nvf4;pre_pdl_weight_prefetch;residual_ada_norm_kernel;gate_gelu_kernel license=Apache-2.0
// ATTRIBUTION: source_repo=https://github.com/X-Square-Robot/xinfer.git commit=e516c5ea7ed9f7c2ffe284034223de67c0d307ca file=xinfer/ops/backends/cuda/src/gemm/sm120/smallm_bf16_sm120.cu;xinfer/ops/backends/cuda/src/gemm/sm120/streamk_bf16_sm120.cu;xinfer/ops/backends/cuda/src/gemm/sm120/tile_mxfp8_sm120.cu symbol=smallm_bf16_sm120;smallm_kernel;gemm_streamk_bf16_sm120;tile_mxfp8_kernel license=Apache-2.0
// ATTRIBUTION: source_repo=https://github.com/NVIDIA/cutlass.git commit=da5e086dab31d63815acafdac9a9c5893b1c69e2 file=cutlass/include/cute/arch/mma_sm120.hpp;cutlass/include/cutlass/gemm/threadblock/threadblock_swizzle_streamk.h symbol=cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS;cutlass::gemm::threadblock::ThreadblockSwizzleStreamK license=BSD-3-Clause

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>

#include "cutlass/cutlass.h"
#include "cutlass/bfloat16.h"
#include "cutlass/functional.h"
#include "cutlass/numeric_types.h"
#include "cute/arch/mma_sm120.hpp"
#include "cutlass/arch/mma_sm80.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle_streamk.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"

#include "laser_curated_sm120.h"
#include "laser_pdl_helper.cuh"

namespace laser_hal {
namespace curated_gemm {
namespace {

constexpr int kSmCountDefault = 82;
constexpr size_t kPartialsWsBytes = 64ULL * 1024 * 1024;
constexpr size_t kStreamkPartialsBytes = 16ULL * 1024 * 1024;
constexpr size_t kStreamkBarrierBytes = 4ULL * 1024 * 1024;

struct GemmWorkspaceState {
  std::once_flag init_once;
  float* partials = nullptr;
  uint8_t* sk_partials = nullptr;
  uint8_t* sk_barriers = nullptr;
  int sm_count = kSmCountDefault;
  bool ready = false;
};

GemmWorkspaceState& ws_state() {
  static GemmWorkspaceState s;
  return s;
}

void init_ws_impl(int device_id) {
  auto& st = ws_state();
  std::call_once(st.init_once, [device_id, &st]() {
    int dev = device_id;
    if (dev < 0) {
      if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    } else {
      (void)cudaSetDevice(dev);
    }
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
      st.sm_count = sms;
    }
    if (cudaMalloc(&st.partials, kPartialsWsBytes) == cudaSuccess &&
        cudaMalloc(&st.sk_partials, kStreamkPartialsBytes) == cudaSuccess &&
        cudaMalloc(&st.sk_barriers, kStreamkBarrierBytes) == cudaSuccess) {
      cudaMemset(st.sk_barriers, 0, kStreamkBarrierBytes);
      st.ready = true;
    } else {
      if (st.partials) cudaFree(st.partials);
      if (st.sk_partials) cudaFree(st.sk_partials);
      if (st.sk_barriers) cudaFree(st.sk_barriers);
      st.partials = nullptr;
      st.sk_partials = nullptr;
      st.sk_barriers = nullptr;
      st.ready = false;
    }
  });
}

inline bool ensure_ws_ready(cudaStream_t stream) {
  auto& st = ws_state();
  if (st.ready) return true;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamGetCaptureInfo(stream, &cap, nullptr) == cudaSuccess) {
    if (cap == cudaStreamCaptureStatusNone) {
      init_ws_impl(-1);
    } else if (cap == cudaStreamCaptureStatusActive) {
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) {
        init_ws_impl(-1);
        (void)cudaThreadExchangeStreamCaptureMode(&mode);
      } else {
        cudaGetLastError();
      }
    }
  }
  return st.ready;
}

inline int get_sm_count() {
  return ws_state().sm_count;
}

// ============================================================================
// Common Device Helpers & PTX Primitives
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

__device__ __forceinline__ uint8_t read_sf_any(
    const uint8_t* __restrict__ sf,
    int64_t row,
    int64_t k_blk,
    int64_t num_k_blks,
    int sf_layout) {
  const int64_t idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                          ? sf_swizzled_128x4_idx(row, k_blk, num_k_blks)
                          : sf_linear_idx(row, k_blk, num_k_blks);
  return __ldg(sf + idx);
}

__device__ __forceinline__ float decode_ue4m3(uint8_t byte) {
  const int e = (byte >> 3) & 0xF;
  const int m = byte & 0x7;
  if (e == 0) return ldexpf(static_cast<float>(m) * 0.125f, -6);
  return ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
}

__device__ __forceinline__ float decode_e8m0(uint8_t s) {
  return (s == 255) ? 0.0f : exp2f(static_cast<float>(static_cast<int>(s) - 127));
}

__device__ __forceinline__ uint8_t amax_to_e8m0_ceil(float amax) {
  if (amax <= 0.0f) return 127;
  float target = amax / 448.0f;
  if (target < 1.17549435e-38f) target = 1.17549435e-38f;
  uint32_t bits = __float_as_uint(target);
  uint32_t exp_b = (bits >> 23) & 0xffu;
  if ((bits & 0x7fffffu) != 0 && exp_b < 254u) exp_b += 1u;
  if (exp_b > 254u) exp_b = 254u;
  return static_cast<uint8_t>(exp_b);
}

__device__ __forceinline__ float decode_e2m1_f32(uint8_t nib) {
  const float mag_lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float v = mag_lut[nib & 7u];
  return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ uint32_t e2m1x2_bf16x2_scaled(uint32_t byte, float scale) {
  const __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1);
  const float2 hf = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const __nv_bfloat162 bv = __floats2bfloat162_rn(hf.x * scale, hf.y * scale);
  return *reinterpret_cast<const uint32_t*>(&bv);
}

__device__ __forceinline__ uint32_t i8x2_bf16x2(uint32_t word, int byte_off) {
  const int lo = static_cast<int8_t>((word >> (8 * byte_off)) & 0xff);
  const int hi = static_cast<int8_t>((word >> (8 * byte_off + 8)) & 0xff);
  const __nv_bfloat162 v = __floats2bfloat162_rn(static_cast<float>(lo), static_cast<float>(hi));
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t i8x2_bf16x2_scaled(uint32_t word, int byte_off, float scale) {
  const int lo = static_cast<int8_t>((word >> (8 * byte_off)) & 0xff);
  const int hi = static_cast<int8_t>((word >> (8 * byte_off + 8)) & 0xff);
  const __nv_bfloat162 v =
      __floats2bfloat162_rn(static_cast<float>(lo) * scale, static_cast<float>(hi) * scale);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t e4m3x2_bf16x2_scaled(uint32_t word, int byte_off, float scale) {
  const uint8_t b0 = static_cast<uint8_t>((word >> (8 * byte_off)) & 0xffu);
  const uint8_t b1 = static_cast<uint8_t>((word >> (8 * byte_off + 8)) & 0xffu);
  const float f0 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&b0)) * scale;
  const float f1 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&b1)) * scale;
  const __nv_bfloat162 v = __floats2bfloat162_rn(f0, f1);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint8_t ldg_noalloc_u8(const void* p) {
  uint32_t v;
  asm volatile("ld.global.L1::no_allocate.u8 %0, [%1];\n" : "=r"(v) : "l"(p));
  return static_cast<uint8_t>(v);
}

__device__ __forceinline__ uint32_t ldg_noalloc_u16(const void* p) {
  unsigned short v;
  asm volatile("ld.global.L1::no_allocate.u16 %0, [%1];\n" : "=h"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 ldg_noalloc_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t ldg_noalloc_u32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.L1::no_allocate.u32 %0, [%1];\n"
               : "=r"(v)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint8_t read_sf_any_noalloc(
    const uint8_t* __restrict__ sf,
    int64_t row,
    int64_t k_blk,
    int64_t num_k_blks,
    int sf_layout) {
  const int64_t idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                          ? sf_swizzled_128x4_idx(row, k_blk, num_k_blks)
                          : sf_linear_idx(row, k_blk, num_k_blks);
  return ldg_noalloc_u8(sf + idx);
}

__device__ __forceinline__ uint16_t read_sf_u16_any(
    const uint16_t* __restrict__ sf,
    int64_t row,
    int64_t k_blk,
    int64_t num_k_blks,
    int sf_layout) {
  const int64_t idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                          ? sf_swizzled_128x4_idx(row, k_blk, num_k_blks)
                          : sf_linear_idx(row, k_blk, num_k_blks);
  return __ldg(sf + idx);
}

__device__ __forceinline__ uint16_t read_sf_u16_any_noalloc(
    const uint16_t* __restrict__ sf,
    int64_t row,
    int64_t k_blk,
    int64_t num_k_blks,
    int sf_layout) {
  const int64_t idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                          ? sf_swizzled_128x4_idx(row, k_blk, num_k_blks)
                          : sf_linear_idx(row, k_blk, num_k_blks);
  return static_cast<uint16_t>(ldg_noalloc_u16(sf + idx));
}

template <int W_FMT>
__device__ __forceinline__ uint16_t read_w8_bscale_noalloc(
    const void* __restrict__ sf,
    int64_t row,
    int64_t k_blk,
    int64_t num_k_blks,
    int sf_layout) {
  if constexpr (W_FMT == LASER_W8_FMT_MXFP8 || W_FMT == LASER_W8_FMT_INT8_B32_E8M0) {
    return static_cast<uint16_t>(
        read_sf_any_noalloc(static_cast<const uint8_t*>(sf), row, k_blk, num_k_blks, sf_layout));
  } else if constexpr (W_FMT == LASER_W8_FMT_INT8_B32) {
    return read_sf_u16_any_noalloc(static_cast<const uint16_t*>(sf), row, k_blk, num_k_blks, sf_layout);
  } else {
    return 0u;
  }
}

template <int W_FMT>
__device__ __forceinline__ float decode_w8_bscale(uint16_t raw) {
  if constexpr (W_FMT == LASER_W8_FMT_MXFP8 || W_FMT == LASER_W8_FMT_INT8_B32_E8M0) {
    return decode_e8m0(static_cast<uint8_t>(raw));
  } else if constexpr (W_FMT == LASER_W8_FMT_INT8_B32) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw));
  } else {
    return 1.0f;
  }
}

__device__ __forceinline__ float apply_skinny_epi(float v, int epi) {
  if (epi == LASER_EPILOGUE_GELU) {
    return 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
  }
  if (epi == LASER_EPILOGUE_SILU) {
    return v / (1.0f + expf(-v));
  }
  return v;
}

__device__ __forceinline__ uint32_t ldg_u16(const void* p) {
  unsigned short v;
  asm volatile("ld.global.nc.u16 %0, [%1];\n" : "=h"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid = true) {
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  if (valid) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" ::"r"(d), "l"(src));
  } else {
    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
  }
}

__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 4;\n" ::"r"(d), "l"(src));
}

__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void mma_bf16(
    float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_e4m3(
    float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile(
      "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ void mma_mxfp8_ue8m0(
    float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint8_t sfa, uint8_t sfb) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
  const uint16_t z = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(static_cast<uint32_t>(sfa)), "h"(z), "h"(z),
        "r"(static_cast<uint32_t>(sfb)), "h"(z), "h"(z));
#else
  (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
  __trap();
#endif
}

__device__ __forceinline__ void mma_nvf4(
    float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
  const uint16_t z = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
#else
  (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
  __trap();
#endif
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// Single-launch SM120 cluster DSMEM Split-K epilogue: all S = gridDim.y split CTAs
// exchange FP32 accumulators via DSMEM in fixed split order (0..S-1), eliminating
// global partials traffic and any separate reduce_partials kernel launch.
template <int kRows, int BN>
__device__ __forceinline__ void cluster_dsmem_reduce_bf16_epilogue(
    float* __restrict__ red,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out_bf16,
    float alpha,
    int m_base,
    int M,
    int N,
    int epilogue = LASER_EPILOGUE_NONE) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int kRld = BN + 8;
  constexpr int kPairsPerRow = BN / 2;
  const int split = static_cast<int>(blockIdx.y);
  const int S = static_cast<int>(gridDim.y);
  const int rows_here = min(kRows, M - m_base);
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
  const int total_pairs = rows_here * kPairsPerRow;
  const int per_cta = (total_pairs + S - 1) / S;
  const int pair_begin = split * per_cta;
  const int pair_end = min(total_pairs, pair_begin + per_cta);
  const int n_cta = static_cast<int>(blockIdx.x) * BN;
  for (int p = pair_begin + threadIdx.x; p < pair_end; p += 128) {
    const int r = p / kPairsPerRow;
    const int col_local = (p % kPairsPerRow) * 2;
    const int gm = m_base + r;
    const int gn = n_cta + col_local;
    float2 u[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      if (q < S) {
        u[q] = *reinterpret_cast<const float2*>(
            cluster.map_shared_rank(red + r * kRld + col_local, q));
      }
    }
    float s0 = u[0].x;
    float s1 = u[0].y;
#pragma unroll
    for (int q = 1; q < 8; ++q) {
      if (q < S) {
        s0 += u[q].x;
        s1 += u[q].y;
      }
    }
    s0 *= alpha;
    s1 *= alpha;
    if (bias != nullptr) {
      const float2 bv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + gn));
      s0 += bv.x;
      s1 += bv.y;
    }
    if (residual != nullptr) {
      const float2 rv = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(gm) * N + gn));
      s0 += rv.x;
      s1 += rv.y;
    }
    if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
      s0 = apply_skinny_epi(s0, epilogue);
      s1 = apply_skinny_epi(s1, epilogue);
    }
    *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(gm) * N + gn) = pack_bf16x2(s0, s1);
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
#else
  (void)red; (void)bias; (void)residual; (void)out_bf16; (void)alpha; (void)m_base; (void)M; (void)N; (void)epilogue;
  __trap();
#endif
}

// ============================================================================
// 1. Skinny W4A16 & W8A16 Kernels (1 <= M <= 64) with PDL + Cluster/Split-K Epilogue
// ============================================================================

constexpr size_t skinny_smem_bytes(int rows, int bn, int kc, int mode, int kc_sub = 0) {
  const int eff_kc = (kc_sub > 0 && kc_sub < kc) ? kc_sub : kc;
  const size_t sa = static_cast<size_t>(rows) * (eff_kc + 8) * sizeof(__nv_bfloat16);
  const size_t red = static_cast<size_t>(rows) * (bn + 8) * sizeof(float);
  return (mode == 2 && red > sa) ? red : sa;
}

template <typename KernelT, typename... Args>
inline cudaError_t launch_skinny_smem(
    KernelT* fn, dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
    int enable_pdl, Args... args) {
  if (smem > 49152) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
  }
  return laser_hal::launch_with_pdl(fn, grid, block, smem, stream, enable_pdl, args...);
}

// kMode: 0 = DIRECT_OUT (splits==1), 1 = GLOBAL_PARTIALS (splits>8), 2 = CLUSTER_DSMEM (2<=splits<=8)
template <int kRows, int BN, int KC, int kMode>
__device__ __forceinline__ void w4a16_skinny_body(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ sf,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    float* __restrict__ partials,
    __nv_bfloat16* __restrict__ out_bf16,
    float alpha,
    int sf_layout,
    int M,
    int N,
    int K,
    int epilogue = LASER_EPILOGUE_NONE) {
  constexpr int kWarps = 4;
  constexpr int kMt = kRows / 16;
  constexpr int kTiles = BN / (kWarps * 8);
  constexpr int kBlocks = KC / 128;
  constexpr int kLd = KC + 8;
  constexpr int kRld = BN + 8;
  extern __shared__ __align__(16) uint8_t smem_buf[];
  __nv_bfloat16* sa = reinterpret_cast<__nv_bfloat16*>(smem_buf);

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_cta = blockIdx.x * BN;
  const int split = blockIdx.y;
  const int m_base = blockIdx.z * kRows;
  const int k_cta = split * KC;
  const int num_k_blks = K >> 4;
  const int num_k_tiles = (num_k_blks + 3) >> 2;

  // Hoist static weight and block-scale loads BEFORE pdl_wait() to overlap DRAM fetch with predecessor
  uint4 wreg[kTiles][kBlocks];
  uint32_t sreg[kTiles][kBlocks];
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    const int n = n_cta + (warp * kTiles + j) * 8 + g;
    const uint8_t* wr = W + static_cast<size_t>(n) * (K >> 1) + ((k_cta + 32 * t) >> 1);
    const int k_blk0 = (k_cta + 32 * t) >> 4;
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
      wreg[j][b] = ldg_noalloc_u4(wr + 64 * b);
      const int kb = k_blk0 + 8 * b;
      if (sf_layout == LASER_SF_LINEAR) {
        sreg[j][b] = ldg_noalloc_u16(sf + static_cast<size_t>(n) * num_k_blks + kb);
      } else {
        const int64_t tile_m = n >> 7;
        const int64_t m_inner = n & 31;
        const int64_t m_quad = (n >> 5) & 3;
        const int64_t tile_k = kb >> 2;
        const int64_t k_inner = kb & 3;
        const int64_t s0 = (tile_m * num_k_tiles + tile_k) * 512 + (m_inner * 16 + m_quad * 4 + k_inner);
        const uint8_t b0 = ldg_noalloc_u8(sf + s0);
        const uint8_t b1 = ldg_noalloc_u8(sf + s0 + 1);
        sreg[j][b] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8);
      }
    }
  }

  pdl_wait();
  for (int i = threadIdx.x; i < kRows * (KC / 8); i += kWarps * 32) {
    const int r = i / (KC / 8);
    const int c = (i % (KC / 8)) * 8;
    const int gm = m_base + r;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (gm < M) {
      v = *reinterpret_cast<const uint4*>(A + static_cast<size_t>(gm) * K + k_cta + c);
    }
    *reinterpret_cast<uint4*>(sa + r * kLd + c) = v;
  }
  __syncthreads();

  float acc[kTiles][kMt][4];
#pragma unroll
  for (int j = 0; j < kTiles; ++j)
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[j][mt][e] = 0.0f;

#pragma unroll
  for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        const uint32_t w0 = h ? wreg[j][b].z : wreg[j][b].x;
        const uint32_t w1 = h ? wreg[j][b].w : wreg[j][b].y;
        const float sc = decode_ue4m3(static_cast<uint8_t>((sreg[j][b] >> (8 * h)) & 0xffu));
        uint32_t b0[4], b1[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const uint32_t word = (s < 2) ? w0 : w1;
          b0[s] = e2m1x2_bf16x2_scaled((word >> (16 * (s & 1))) & 0xffu, sc);
          b1[s] = e2m1x2_bf16x2_scaled((word >> (16 * (s & 1) + 8)) & 0xffu, sc);
        }
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          uint32_t ar[2][8];
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            const __nv_bfloat16* p = sa + (g + 8 * (2 * mt + rr)) * kLd + 128 * b + 32 * t + 16 * h;
            const uint4 v0 = *reinterpret_cast<const uint4*>(p);
            const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
            ar[rr][0] = v0.x; ar[rr][1] = v0.y; ar[rr][2] = v0.z; ar[rr][3] = v0.w;
            ar[rr][4] = v1.x; ar[rr][5] = v1.y; ar[rr][6] = v1.z; ar[rr][7] = v1.w;
          }
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            mma_bf16(acc[j][mt],
                     ar[0][2 * s], ar[1][2 * s],
                     ar[0][2 * s + 1], ar[1][2 * s + 1],
                     b0[s], b1[s]);
          }
        }
      }
    }
  }

  if constexpr (kMode == 0) {
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int n = n_cta + (warp * kTiles + j) * 8 + 2 * t;
      float b0 = 0.0f, b1 = 0.0f;
      if (bias != nullptr) {
        const float2 bv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + n));
        b0 = bv.x; b1 = bv.y;
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const int r0 = m_base + 16 * mt + g;
        const int r1 = r0 + 8;
        if (r0 < M) {
          float v0 = acc[j][mt][0] * alpha + b0;
          float v1 = acc[j][mt][1] * alpha + b1;
          if (residual != nullptr) {
            const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r0) * N + n));
            v0 += rv.x; v1 += rv.y;
          }
          if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
            v0 = apply_skinny_epi(v0, epilogue);
            v1 = apply_skinny_epi(v1, epilogue);
          }
          *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r0) * N + n) = pack_bf16x2(v0, v1);
        }
        if (r1 < M) {
          float v0 = acc[j][mt][2] * alpha + b0;
          float v1 = acc[j][mt][3] * alpha + b1;
          if (residual != nullptr) {
            const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r1) * N + n));
            v0 += rv.x; v1 += rv.y;
          }
          if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
            v0 = apply_skinny_epi(v0, epilogue);
            v1 = apply_skinny_epi(v1, epilogue);
          }
          *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r1) * N + n) = pack_bf16x2(v0, v1);
        }
      }
    }
    __syncthreads();
  } else if constexpr (kMode == 2) {
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem_buf);
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int col_local = (warp * kTiles + j) * 8 + 2 * t;
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const int r0_local = 16 * mt + g;
        const int r1_local = r0_local + 8;
        if (m_base + r0_local < M) {
          *reinterpret_cast<float2*>(red + r0_local * kRld + col_local) =
              make_float2(acc[j][mt][0], acc[j][mt][1]);
        }
        if (m_base + r1_local < M) {
          *reinterpret_cast<float2*>(red + r1_local * kRld + col_local) =
              make_float2(acc[j][mt][2], acc[j][mt][3]);
        }
      }
    }
    cluster_dsmem_reduce_bf16_epilogue<kRows, BN>(
        red, bias, residual, out_bf16, alpha, m_base, M, N, epilogue);
  } else {
    float* out = partials + static_cast<size_t>(split) * M * N;
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int n = n_cta + (warp * kTiles + j) * 8 + 2 * t;
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const int r0 = m_base + 16 * mt + g;
        const int r1 = r0 + 8;
        if (r0 < M) {
          *reinterpret_cast<float2*>(out + static_cast<size_t>(r0) * N + n) =
              make_float2(acc[j][mt][0], acc[j][mt][1]);
        }
        if (r1 < M) {
          *reinterpret_cast<float2*>(out + static_cast<size_t>(r1) * N + n) =
              make_float2(acc[j][mt][2], acc[j][mt][3]);
        }
      }
    }
    __syncthreads();
  }
  pdl_trigger();
}

template <int kRows, int BN, int KC, int kMode>
__global__ void __launch_bounds__(128) w4a16_skinny_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ sf,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    float* __restrict__ partials,
    __nv_bfloat16* __restrict__ out_bf16,
    float alpha,
    int sf_layout,
    int M,
    int N,
    int K,
    int epilogue = LASER_EPILOGUE_NONE) {
  w4a16_skinny_body<kRows, BN, KC, kMode>(
      A, W, sf, bias, residual, partials, out_bf16, alpha, sf_layout, M, N, K, epilogue);
}

template <int kRows, int BN, int KC, int kS>
__global__ void __launch_bounds__(128) __cluster_dims__(1, kS, 1) w4a16_skinny_cluster_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ sf,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    float* __restrict__ partials,
    __nv_bfloat16* __restrict__ out_bf16,
    float alpha,
    int sf_layout,
    int M,
    int N,
    int K,
    int epilogue = LASER_EPILOGUE_NONE) {
  w4a16_skinny_body<kRows, BN, KC, 2>(
      A, W, sf, bias, residual, partials, out_bf16, alpha, sf_layout, M, N, K, epilogue);
}

template <int kRows, int BN, int KC, int W_FMT, int kMode, int kKcSub = KC>
__device__ __forceinline__ void w8a16_skinny_body(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ scale_or_sfb,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    float* __restrict__ partials,
    __nv_bfloat16* __restrict__ out_bf16,
    float alpha,
    int sf_layout,
    int M,
    int N,
    int K,
    int epilogue = LASER_EPILOGUE_NONE) {
  constexpr int kWarps = 4;
  constexpr int kMt = kRows / 16;
  constexpr int kTiles = BN / (kWarps * 8);
  constexpr int kSubKc = (kKcSub > 0 && kKcSub < KC) ? kKcSub : KC;
  constexpr int kSubs = KC / kSubKc;
  constexpr int kBlocks = kSubKc / 64;
  constexpr int kLd = kSubKc + 8;
  constexpr int kRld = BN + 8;
  extern __shared__ __align__(16) uint8_t smem_buf[];
  __nv_bfloat16* sa = reinterpret_cast<__nv_bfloat16*>(smem_buf);

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_cta = blockIdx.x * BN;
  const int split = blockIdx.y;
  const int m_base = blockIdx.z * kRows;
  const int k_cta = split * KC;
  const int num_k_blks = K >> 5;  // 1x32 blocks

  auto load_w_sub = [&](int k_sub_base, uint4 (&wr_out)[kTiles][kBlocks], uint16_t (&sr_out)[kTiles][kBlocks]) {
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int n = n_cta + (warp * kTiles + j) * 8 + g;
      const uint8_t* wr = W + static_cast<size_t>(n) * K + k_sub_base + 16 * t;
#pragma unroll
      for (int b = 0; b < kBlocks; ++b) {
        wr_out[j][b] = ldg_noalloc_u4(wr + 64 * b);
        if constexpr (W_FMT == LASER_W8_FMT_MXFP8 || W_FMT == LASER_W8_FMT_INT8_B32 ||
                      W_FMT == LASER_W8_FMT_INT8_B32_E8M0) {
          const int kb = (k_sub_base + 64 * b + 16 * t) >> 5;
          sr_out[j][b] = read_w8_bscale_noalloc<W_FMT>(scale_or_sfb, n, kb, num_k_blks, sf_layout);
        }
      }
    }
  };

  // Hoist sub-chunk 0 static weight and scale loads BEFORE pdl_wait()
  uint4 wreg[kTiles][kBlocks];
  uint16_t sreg[kTiles][kBlocks];
  load_w_sub(k_cta, wreg, sreg);

  pdl_wait();

  float acc[kTiles][kMt][4];
#pragma unroll
  for (int j = 0; j < kTiles; ++j)
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[j][mt][e] = 0.0f;

#pragma unroll
  for (int sub = 0; sub < kSubs; ++sub) {
    const int k_sub = k_cta + sub * kSubKc;
    for (int i = threadIdx.x; i < kRows * (kSubKc / 8); i += kWarps * 32) {
      const int r = i / (kSubKc / 8);
      const int c = (i % (kSubKc / 8)) * 8;
      const int gm = m_base + r;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gm < M) {
        v = *reinterpret_cast<const uint4*>(A + static_cast<size_t>(gm) * K + k_sub + c);
      }
      *reinterpret_cast<uint4*>(sa + r * kLd + c) = v;
    }
    __syncthreads();

    uint4 wreg_nxt[kTiles][kBlocks];
    uint16_t sreg_nxt[kTiles][kBlocks];
    if (sub + 1 < kSubs) {
      load_w_sub(k_sub + kSubKc, wreg_nxt, sreg_nxt);
    }

#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        const uint32_t wv[4] = {wreg[j][b].x, wreg[j][b].y, wreg[j][b].z, wreg[j][b].w};
        const float sc = decode_w8_bscale<W_FMT>(sreg[j][b]);
        uint32_t b0[4], b1[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          if constexpr (W_FMT == LASER_W8_FMT_INT8) {
            b0[s] = i8x2_bf16x2(wv[s], 0);
            b1[s] = i8x2_bf16x2(wv[s], 2);
          } else if constexpr (W_FMT == LASER_W8_FMT_INT8_B32 || W_FMT == LASER_W8_FMT_INT8_B32_E8M0) {
            b0[s] = i8x2_bf16x2_scaled(wv[s], 0, sc);
            b1[s] = i8x2_bf16x2_scaled(wv[s], 2, sc);
          } else {
            b0[s] = e4m3x2_bf16x2_scaled(wv[s], 0, sc);
            b1[s] = e4m3x2_bf16x2_scaled(wv[s], 2, sc);
          }
        }
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          uint32_t ar[2][8];
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            const __nv_bfloat16* p = sa + (g + 8 * (2 * mt + rr)) * kLd + 64 * b + 16 * t;
            const uint4 v0 = *reinterpret_cast<const uint4*>(p);
            const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
            ar[rr][0] = v0.x; ar[rr][1] = v0.y; ar[rr][2] = v0.z; ar[rr][3] = v0.w;
            ar[rr][4] = v1.x; ar[rr][5] = v1.y; ar[rr][6] = v1.z; ar[rr][7] = v1.w;
          }
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            mma_bf16(acc[j][mt],
                     ar[0][2 * s], ar[1][2 * s],
                     ar[0][2 * s + 1], ar[1][2 * s + 1],
                     b0[s], b1[s]);
          }
        }
      }
    }
    if (sub + 1 < kSubs) {
#pragma unroll
      for (int j = 0; j < kTiles; ++j)
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
          wreg[j][b] = wreg_nxt[j][b];
          sreg[j][b] = sreg_nxt[j][b];
        }
      __syncthreads();
    }
  }

  const float* per_ch_s =
      ((W_FMT == LASER_W8_FMT_INT8 || W_FMT == LASER_W8_FMT_FP8) && scale_or_sfb != nullptr)
          ? static_cast<const float*>(scale_or_sfb)
          : nullptr;
  if constexpr (kMode == 0) {
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int n = n_cta + (warp * kTiles + j) * 8 + 2 * t;
      const float s0 = (per_ch_s ? per_ch_s[n] : 1.0f) * alpha;
      const float s1 = (per_ch_s ? per_ch_s[n + 1] : 1.0f) * alpha;
      float b0 = 0.0f, b1 = 0.0f;
      if (bias != nullptr) {
        const float2 bv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + n));
        b0 = bv.x; b1 = bv.y;
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const int r0 = m_base + 16 * mt + g;
        const int r1 = r0 + 8;
        if (r0 < M) {
          float v0 = acc[j][mt][0] * s0 + b0;
          float v1 = acc[j][mt][1] * s1 + b1;
          if (residual != nullptr) {
            const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r0) * N + n));
            v0 += rv.x; v1 += rv.y;
          }
          if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
            v0 = apply_skinny_epi(v0, epilogue);
            v1 = apply_skinny_epi(v1, epilogue);
          }
          *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r0) * N + n) = pack_bf16x2(v0, v1);
        }
        if (r1 < M) {
          float v0 = acc[j][mt][2] * s0 + b0;
          float v1 = acc[j][mt][3] * s1 + b1;
          if (residual != nullptr) {
            const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r1) * N + n));
            v0 += rv.x; v1 += rv.y;
          }
          if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
            v0 = apply_skinny_epi(v0, epilogue);
            v1 = apply_skinny_epi(v1, epilogue);
          }
          *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r1) * N + n) = pack_bf16x2(v0, v1);
        }
      }
    }
    __syncthreads();
  } else if constexpr (kMode == 2) {
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem_buf);
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int col_local = (warp * kTiles + j) * 8 + 2 * t;
      const int n = n_cta + col_local;
      const float s0 = per_ch_s ? per_ch_s[n] : 1.0f;
      const float s1 = per_ch_s ? per_ch_s[n + 1] : 1.0f;
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const int r0_local = 16 * mt + g;
        const int r1_local = r0_local + 8;
        if (m_base + r0_local < M) {
          *reinterpret_cast<float2*>(red + r0_local * kRld + col_local) =
              make_float2(acc[j][mt][0] * s0, acc[j][mt][1] * s1);
        }
        if (m_base + r1_local < M) {
          *reinterpret_cast<float2*>(red + r1_local * kRld + col_local) =
              make_float2(acc[j][mt][2] * s0, acc[j][mt][3] * s1);
        }
      }
    }
    cluster_dsmem_reduce_bf16_epilogue<kRows, BN>(
        red, bias, residual, out_bf16, alpha, m_base, M, N, epilogue);
  } else {
    float* out = partials + static_cast<size_t>(split) * M * N;
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int n = n_cta + (warp * kTiles + j) * 8 + 2 * t;
      const float s0 = per_ch_s ? per_ch_s[n] : 1.0f;
      const float s1 = per_ch_s ? per_ch_s[n + 1] : 1.0f;
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const int r0 = m_base + 16 * mt + g;
        const int r1 = r0 + 8;
        if (r0 < M) {
          *reinterpret_cast<float2*>(out + static_cast<size_t>(r0) * N + n) =
              make_float2(acc[j][mt][0] * s0, acc[j][mt][1] * s1);
        }
        if (r1 < M) {
          *reinterpret_cast<float2*>(out + static_cast<size_t>(r1) * N + n) =
              make_float2(acc[j][mt][2] * s0, acc[j][mt][3] * s1);
        }
      }
    }
    __syncthreads();
  }
  pdl_trigger();
}

template <int kRows, int BN, int KC, int W_FMT, int kMode, int kKcSub = KC>
__global__ void __launch_bounds__(128) w8a16_skinny_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ scale_or_sfb,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    float* __restrict__ partials,
    __nv_bfloat16* __restrict__ out_bf16,
    float alpha,
    int sf_layout,
    int M,
    int N,
    int K,
    int epilogue = LASER_EPILOGUE_NONE) {
  w8a16_skinny_body<kRows, BN, KC, W_FMT, kMode, kKcSub>(
      A, W, scale_or_sfb, bias, residual, partials, out_bf16, alpha, sf_layout, M, N, K, epilogue);
}

template <int kRows, int BN, int KC, int W_FMT, int kS, int kKcSub = KC>
__global__ void __launch_bounds__(128) __cluster_dims__(1, kS, 1) w8a16_skinny_cluster_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ scale_or_sfb,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    float* __restrict__ partials,
    __nv_bfloat16* __restrict__ out_bf16,
    float alpha,
    int sf_layout,
    int M,
    int N,
    int K,
    int epilogue = LASER_EPILOGUE_NONE) {
  w8a16_skinny_body<kRows, BN, KC, W_FMT, 2, kKcSub>(
      A, W, scale_or_sfb, bias, residual, partials, out_bf16, alpha, sf_layout, M, N, K, epilogue);
}

template <int kRows, int BN, int KC, int kMode>
__device__ __forceinline__ void bf16_skinny_body(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    float* __restrict__ partials,
    __nv_bfloat16* __restrict__ out_bf16,
    float alpha,
    int M,
    int N,
    int K,
    int epilogue = LASER_EPILOGUE_NONE) {
  constexpr int kWarps = 4;
  constexpr int kMt = kRows / 16;
  constexpr int kTiles = BN / (kWarps * 8);
  constexpr int kBlocks = KC / 64;
  constexpr int kLd = KC + 8;
  constexpr int kRld = BN + 8;
  extern __shared__ __align__(16) uint8_t smem_buf[];
  __nv_bfloat16* sa = reinterpret_cast<__nv_bfloat16*>(smem_buf);

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_cta = blockIdx.x * BN;
  const int split = blockIdx.y;
  const int m_base = blockIdx.z * kRows;
  const int k_cta = split * KC;

  // Hoist static weight loads BEFORE pdl_wait()
  uint4 wreg0[kTiles][kBlocks];
  uint4 wreg1[kTiles][kBlocks];
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    const int n = n_cta + (warp * kTiles + j) * 8 + g;
    const __nv_bfloat16* wr = W + static_cast<size_t>(n) * K + k_cta + 16 * t;
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
      wreg0[j][b] = ldg_noalloc_u4(wr + 64 * b);
      wreg1[j][b] = ldg_noalloc_u4(wr + 64 * b + 8);
    }
  }

  pdl_wait();

  for (int i = threadIdx.x; i < kRows * (KC / 8); i += kWarps * 32) {
    const int r = i / (KC / 8);
    const int c = (i % (KC / 8)) * 8;
    const int gm = m_base + r;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (gm < M) {
      v = *reinterpret_cast<const uint4*>(A + static_cast<size_t>(gm) * K + k_cta + c);
    }
    *reinterpret_cast<uint4*>(sa + r * kLd + c) = v;
  }
  __syncthreads();

  float acc[kTiles][kMt][4];
#pragma unroll
  for (int j = 0; j < kTiles; ++j)
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[j][mt][e] = 0.0f;

#pragma unroll
  for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const uint32_t bw[8] = {
          wreg0[j][b].x, wreg0[j][b].y, wreg0[j][b].z, wreg0[j][b].w,
          wreg1[j][b].x, wreg1[j][b].y, wreg1[j][b].z, wreg1[j][b].w};
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        uint32_t ar[2][8];
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const __nv_bfloat16* p = sa + (g + 8 * (2 * mt + rr)) * kLd + 64 * b + 16 * t;
          const uint4 v0 = *reinterpret_cast<const uint4*>(p);
          const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
          ar[rr][0] = v0.x; ar[rr][1] = v0.y; ar[rr][2] = v0.z; ar[rr][3] = v0.w;
          ar[rr][4] = v1.x; ar[rr][5] = v1.y; ar[rr][6] = v1.z; ar[rr][7] = v1.w;
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          mma_bf16(acc[j][mt],
                   ar[0][2 * s], ar[1][2 * s],
                   ar[0][2 * s + 1], ar[1][2 * s + 1],
                   bw[2 * s], bw[2 * s + 1]);
        }
      }
    }
  }

  if constexpr (kMode == 0) {
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int n = n_cta + (warp * kTiles + j) * 8 + 2 * t;
      float b0 = 0.0f, b1 = 0.0f;
      if (bias != nullptr) {
        const float2 bv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + n));
        b0 = bv.x; b1 = bv.y;
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const int r0 = m_base + 16 * mt + g;
        const int r1 = r0 + 8;
        if (r0 < M) {
          float v0 = acc[j][mt][0] * alpha + b0;
          float v1 = acc[j][mt][1] * alpha + b1;
          if (residual != nullptr) {
            const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r0) * N + n));
            v0 += rv.x; v1 += rv.y;
          }
          if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
            v0 = apply_skinny_epi(v0, epilogue);
            v1 = apply_skinny_epi(v1, epilogue);
          }
          *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r0) * N + n) = pack_bf16x2(v0, v1);
        }
        if (r1 < M) {
          float v0 = acc[j][mt][2] * alpha + b0;
          float v1 = acc[j][mt][3] * alpha + b1;
          if (residual != nullptr) {
            const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r1) * N + n));
            v0 += rv.x; v1 += rv.y;
          }
          if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
            v0 = apply_skinny_epi(v0, epilogue);
            v1 = apply_skinny_epi(v1, epilogue);
          }
          *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r1) * N + n) = pack_bf16x2(v0, v1);
        }
      }
    }
    __syncthreads();
  } else if constexpr (kMode == 2) {
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem_buf);
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int col_local = (warp * kTiles + j) * 8 + 2 * t;
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const int r0_local = 16 * mt + g;
        const int r1_local = r0_local + 8;
        if (m_base + r0_local < M) {
          *reinterpret_cast<float2*>(red + r0_local * kRld + col_local) =
              make_float2(acc[j][mt][0], acc[j][mt][1]);
        }
        if (m_base + r1_local < M) {
          *reinterpret_cast<float2*>(red + r1_local * kRld + col_local) =
              make_float2(acc[j][mt][2], acc[j][mt][3]);
        }
      }
    }
    cluster_dsmem_reduce_bf16_epilogue<kRows, BN>(
        red, bias, residual, out_bf16, alpha, m_base, M, N, epilogue);
  } else {
    float* out = partials + static_cast<size_t>(split) * M * N;
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int n = n_cta + (warp * kTiles + j) * 8 + 2 * t;
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const int r0 = m_base + 16 * mt + g;
        const int r1 = r0 + 8;
        if (r0 < M) {
          *reinterpret_cast<float2*>(out + static_cast<size_t>(r0) * N + n) =
              make_float2(acc[j][mt][0], acc[j][mt][1]);
        }
        if (r1 < M) {
          *reinterpret_cast<float2*>(out + static_cast<size_t>(r1) * N + n) =
              make_float2(acc[j][mt][2], acc[j][mt][3]);
        }
      }
    }
    __syncthreads();
  }
  pdl_trigger();
}

template <int kRows, int BN, int KC, int kMode>
__global__ void __launch_bounds__(128) bf16_skinny_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    float* __restrict__ partials,
    __nv_bfloat16* __restrict__ out_bf16,
    float alpha,
    int M,
    int N,
    int K) {
  bf16_skinny_body<kRows, BN, KC, kMode>(
      A, W, bias, residual, partials, out_bf16, alpha, M, N, K);
}

template <int kRows, int BN, int KC, int kS>
__global__ void __launch_bounds__(128) __cluster_dims__(1, kS, 1) bf16_skinny_cluster_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    float* __restrict__ partials,
    __nv_bfloat16* __restrict__ out_bf16,
    float alpha,
    int M,
    int N,
    int K) {
  bf16_skinny_body<kRows, BN, KC, 2>(
      A, W, bias, residual, partials, out_bf16, alpha, M, N, K);
}

// xinfer smallm_bf16_sm120 style cp.async chunk-32 + Cluster DSMEM kernel for W[N, K]
// (avoids register spill at BN=64, KC=512..1024 and supports MT=32 cleanly).
template <int MT, int BN, int KW, int S>
__global__ void __launch_bounds__(128) __cluster_dims__(1, S, 1) bf16_smallm_cp_cluster_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    float alpha,
    int M,
    int N,
    int K) {
  static_assert(S >= 2 && S <= 8, "split");
  constexpr int kWarps = 4;
  constexpr int kChunk = 32;
  constexpr int Kc = KW * kWarps;
  constexpr int XLD = Kc + 8;
  constexpr int WLD = Kc + 8;
  constexpr int MA = MT / 16;
  constexpr int NA = BN / 8;
  constexpr int NC = KW / kChunk;
  constexpr int RLD = BN + 8;
  static_assert(KW % kChunk == 0, "chunks");

  extern __shared__ __align__(16) unsigned char smem_raw[];
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw);       // [MT][XLD]
  __nv_bfloat16* ws = xs + MT * XLD;                                   // [BN][WLD]
  constexpr bool kRedAliased = (kWarps * MT * RLD * 4) <= (MT * XLD * 2 + BN * WLD * 2);
  float* red = reinterpret_cast<float*>(kRedAliased ? smem_raw : reinterpret_cast<unsigned char*>(ws + BN * WLD));

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n0 = blockIdx.x * BN, k0 = blockIdx.y * Kc;
  const int m_base = static_cast<int>(blockIdx.z) * MT;
  const int m_here = min(MT, M - m_base);
  const int xc0 = warp * KW;

  // Stage static W[N, K] before pdl_wait() (group per chunk); wait and load X after pdl_wait().
  const __nv_bfloat16* wp = w + static_cast<size_t>(n0) * K + k0 + xc0;
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    for (int i = lane; i < BN * (kChunk / 8); i += 32) {
      const int nn = i / (kChunk / 8);
      const int ck = c * kChunk + (i % (kChunk / 8)) * 8;
      cp_async16(ws + nn * WLD + xc0 + ck, wp + static_cast<size_t>(nn) * K + ck, (n0 + nn) < N);
    }
    cp_commit();
  }

  pdl_wait();

  const __nv_bfloat16* xp = x + static_cast<size_t>(m_base) * K + k0 + xc0;
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    for (int i = lane; i < MT * (kChunk / 8); i += 32) {
      const int mm = i / (kChunk / 8);
      const int ck = c * kChunk + (i % (kChunk / 8)) * 8;
      cp_async16(xs + mm * XLD + xc0 + ck, xp + static_cast<size_t>(mm) * K + ck, mm < m_here);
    }
    cp_commit();
  }

  float acc[NA][MA][4];
#pragma unroll
  for (int b = 0; b < NA; ++b)
#pragma unroll
    for (int a = 0; a < MA; ++a)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[b][a][e] = 0.0f;

  // Wait until this warp's activation chunk c (and earlier weight chunk) has landed.
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    switch (NC - 1 - c) {
      case 0: cp_wait<0>(); break;
      case 1: cp_wait<1>(); break;
      case 2: cp_wait<2>(); break;
      case 3: cp_wait<3>(); break;
      case 4: cp_wait<4>(); break;
      case 5: cp_wait<5>(); break;
      case 6: cp_wait<6>(); break;
      default: cp_wait<7>(); break;
    }
    __syncwarp();
#pragma unroll
    for (int kk = c * kChunk; kk < (c + 1) * kChunk; kk += 16) {
      uint32_t af[MA][4];
#pragma unroll
      for (int a = 0; a < MA; ++a) {
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(
            xs + (a * 16 + (lane & 15)) * XLD + xc0 + kk + (lane >> 4) * 8));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(af[a][0]), "=r"(af[a][1]), "=r"(af[a][2]), "=r"(af[a][3]) : "r"(addr));
      }
#pragma unroll
      for (int b = 0; b < NA; b += 2) {
        const uint32_t baddr = static_cast<uint32_t>(__cvta_generic_to_shared(
            ws + (b * 8 + (lane & 7) + ((lane >> 4) << 3)) * WLD + xc0 + kk + ((lane >> 3) & 1) * 8));
        uint32_t bf[4];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(bf[0]), "=r"(bf[1]), "=r"(bf[2]), "=r"(bf[3]) : "r"(baddr));
#pragma unroll
        for (int a = 0; a < MA; ++a) {
          mma_bf16(acc[b][a], af[a][0], af[a][1], af[a][2], af[a][3], bf[0], bf[1]);
          mma_bf16(acc[b + 1][a], af[a][0], af[a][1], af[a][2], af[a][3], bf[2], bf[3]);
        }
      }
    }
  }

  __syncthreads();
  float* rw = red + warp * MT * RLD;
#pragma unroll
  for (int a = 0; a < MA; ++a)
#pragma unroll
    for (int b = 0; b < NA; ++b) {
      const int row = a * 16 + (lane >> 2);
      const int col = b * 8 + (lane & 3) * 2;
      *reinterpret_cast<float2*>(rw + row * RLD + col) = make_float2(acc[b][a][0], acc[b][a][1]);
      *reinterpret_cast<float2*>(rw + (row + 8) * RLD + col) = make_float2(acc[b][a][2], acc[b][a][3]);
    }
  __syncthreads();
  for (int i = tid * 4; i < m_here * BN; i += kWarps * 32 * 4) {
    const int e = (i / BN) * RLD + i % BN;
    float4 v = *reinterpret_cast<const float4*>(red + e);
#pragma unroll
    for (int q = 1; q < kWarps; ++q) {
      const float4 u = *reinterpret_cast<const float4*>(red + q * MT * RLD + e);
      v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
    }
    *reinterpret_cast<float4*>(red + e) = v;
  }
  cluster_dsmem_reduce_bf16_epilogue<MT, BN>(
      red, bias, residual, out, alpha, m_base, M, N, LASER_EPILOGUE_NONE);
  pdl_trigger();
}

// 1-kernel Cluster DSMEM BF16 Gate+Up -> SwiGLU/GeGLU ([Wg; Wu] [2H, K] -> [M, H])
template <int MT, int BN, int KW, int S>
__global__ void __launch_bounds__(128) __cluster_dims__(1, S, 1) bf16_smallm_glu_cluster_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_2hk,
    const __nv_bfloat16* __restrict__ bias_2h,
    __nv_bfloat16* __restrict__ out,
    float alpha,
    int M,
    int H,
    int K,
    int is_geglu) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  static_assert(S >= 2 && S <= 8, "split");
  constexpr int kWarps = 4;
  constexpr int kChunk = 32;
  constexpr int Kc = KW * kWarps;
  constexpr int XLD = Kc + 8;
  constexpr int WLD = Kc + 8;
  constexpr int MA = MT / 16;
  constexpr int NA = BN / 8;
  constexpr int NC = KW / kChunk;
  constexpr int RLD = BN + 8;
  static_assert(KW % kChunk == 0, "chunks");

  extern __shared__ __align__(16) unsigned char smem_raw[];
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw);       // [MT][XLD]
  __nv_bfloat16* ws = xs + MT * XLD;                                   // [BN][WLD]
  constexpr size_t kRedOneBytes = static_cast<size_t>(kWarps) * MT * RLD * sizeof(float);
  constexpr bool kRedAliased = (2 * kRedOneBytes) <= (MT * XLD * 2 + BN * WLD * 2);
  float* red_g = reinterpret_cast<float*>(kRedAliased ? smem_raw : reinterpret_cast<unsigned char*>(ws + BN * WLD));
  float* red_u = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(red_g) + kRedOneBytes);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n0 = blockIdx.x * BN, k0 = blockIdx.y * Kc;
  const int m_base = static_cast<int>(blockIdx.z) * MT;
  const int m_here = min(MT, M - m_base);
  const int xc0 = warp * KW;

  // Stage W_gate[n0..n0+BN, k0..k0+Kc] before pdl_wait()
  const __nv_bfloat16* wgp = w_2hk + static_cast<size_t>(n0) * K + k0 + xc0;
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    for (int i = lane; i < BN * (kChunk / 8); i += 32) {
      const int nn = i / (kChunk / 8);
      const int ck = c * kChunk + (i % (kChunk / 8)) * 8;
      cp_async16(ws + nn * WLD + xc0 + ck, wgp + static_cast<size_t>(nn) * K + ck, (n0 + nn) < H);
    }
    cp_commit();
  }

  pdl_wait();

  const __nv_bfloat16* xp = x + static_cast<size_t>(m_base) * K + k0 + xc0;
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    for (int i = lane; i < MT * (kChunk / 8); i += 32) {
      const int mm = i / (kChunk / 8);
      const int ck = c * kChunk + (i % (kChunk / 8)) * 8;
      cp_async16(xs + mm * XLD + xc0 + ck, xp + static_cast<size_t>(mm) * K + ck, mm < m_here);
    }
    cp_commit();
  }

  float acc_g[NA][MA][4];
  float acc_u[NA][MA][4];
#pragma unroll
  for (int b = 0; b < NA; ++b)
#pragma unroll
    for (int a = 0; a < MA; ++a)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        acc_g[b][a][e] = 0.0f;
        acc_u[b][a][e] = 0.0f;
      }

#pragma unroll
  for (int c = 0; c < NC; ++c) {
    switch (NC - 1 - c) {
      case 0: cp_wait<0>(); break;
      case 1: cp_wait<1>(); break;
      case 2: cp_wait<2>(); break;
      case 3: cp_wait<3>(); break;
      case 4: cp_wait<4>(); break;
      case 5: cp_wait<5>(); break;
      case 6: cp_wait<6>(); break;
      default: cp_wait<7>(); break;
    }
    __syncwarp();
#pragma unroll
    for (int kk = c * kChunk; kk < (c + 1) * kChunk; kk += 16) {
      uint32_t af[MA][4];
#pragma unroll
      for (int a = 0; a < MA; ++a) {
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(
            xs + (a * 16 + (lane & 15)) * XLD + xc0 + kk + (lane >> 4) * 8));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(af[a][0]), "=r"(af[a][1]), "=r"(af[a][2]), "=r"(af[a][3]) : "r"(addr));
      }
#pragma unroll
      for (int b = 0; b < NA; b += 2) {
        const uint32_t baddr = static_cast<uint32_t>(__cvta_generic_to_shared(
            ws + (b * 8 + (lane & 7) + ((lane >> 4) << 3)) * WLD + xc0 + kk + ((lane >> 3) & 1) * 8));
        uint32_t bf[4];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(bf[0]), "=r"(bf[1]), "=r"(bf[2]), "=r"(bf[3]) : "r"(baddr));
#pragma unroll
        for (int a = 0; a < MA; ++a) {
          mma_bf16(acc_g[b][a], af[a][0], af[a][1], af[a][2], af[a][3], bf[0], bf[1]);
          mma_bf16(acc_g[b + 1][a], af[a][0], af[a][1], af[a][2], af[a][3], bf[2], bf[3]);
        }
      }
    }
  }

  __syncthreads();
  // Now reuse ws for W_up[H+n0..H+n0+BN, k0..k0+Kc] while xs stays resident
  const __nv_bfloat16* wup = w_2hk + static_cast<size_t>(H + n0) * K + k0 + xc0;
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    for (int i = lane; i < BN * (kChunk / 8); i += 32) {
      const int nn = i / (kChunk / 8);
      const int ck = c * kChunk + (i % (kChunk / 8)) * 8;
      cp_async16(ws + nn * WLD + xc0 + ck, wup + static_cast<size_t>(nn) * K + ck, (n0 + nn) < H);
    }
    cp_commit();
  }
#pragma unroll
  for (int c = 0; c < NC; ++c) {
    switch (NC - 1 - c) {
      case 0: cp_wait<0>(); break;
      case 1: cp_wait<1>(); break;
      case 2: cp_wait<2>(); break;
      case 3: cp_wait<3>(); break;
      case 4: cp_wait<4>(); break;
      case 5: cp_wait<5>(); break;
      case 6: cp_wait<6>(); break;
      default: cp_wait<7>(); break;
    }
    __syncwarp();
#pragma unroll
    for (int kk = c * kChunk; kk < (c + 1) * kChunk; kk += 16) {
      uint32_t af[MA][4];
#pragma unroll
      for (int a = 0; a < MA; ++a) {
        const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(
            xs + (a * 16 + (lane & 15)) * XLD + xc0 + kk + (lane >> 4) * 8));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(af[a][0]), "=r"(af[a][1]), "=r"(af[a][2]), "=r"(af[a][3]) : "r"(addr));
      }
#pragma unroll
      for (int b = 0; b < NA; b += 2) {
        const uint32_t baddr = static_cast<uint32_t>(__cvta_generic_to_shared(
            ws + (b * 8 + (lane & 7) + ((lane >> 4) << 3)) * WLD + xc0 + kk + ((lane >> 3) & 1) * 8));
        uint32_t bf[4];
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(bf[0]), "=r"(bf[1]), "=r"(bf[2]), "=r"(bf[3]) : "r"(baddr));
#pragma unroll
        for (int a = 0; a < MA; ++a) {
          mma_bf16(acc_u[b][a], af[a][0], af[a][1], af[a][2], af[a][3], bf[0], bf[1]);
          mma_bf16(acc_u[b + 1][a], af[a][0], af[a][1], af[a][2], af[a][3], bf[2], bf[3]);
        }
      }
    }
  }

  __syncthreads();
  float* rwg = red_g + warp * MT * RLD;
  float* rwu = red_u + warp * MT * RLD;
#pragma unroll
  for (int a = 0; a < MA; ++a)
#pragma unroll
    for (int b = 0; b < NA; ++b) {
      const int row = a * 16 + (lane >> 2);
      const int col = b * 8 + (lane & 3) * 2;
      *reinterpret_cast<float2*>(rwg + row * RLD + col) = make_float2(acc_g[b][a][0], acc_g[b][a][1]);
      *reinterpret_cast<float2*>(rwg + (row + 8) * RLD + col) = make_float2(acc_g[b][a][2], acc_g[b][a][3]);
      *reinterpret_cast<float2*>(rwu + row * RLD + col) = make_float2(acc_u[b][a][0], acc_u[b][a][1]);
      *reinterpret_cast<float2*>(rwu + (row + 8) * RLD + col) = make_float2(acc_u[b][a][2], acc_u[b][a][3]);
    }
  __syncthreads();
  for (int i = tid * 4; i < m_here * BN; i += kWarps * 32 * 4) {
    const int e = (i / BN) * RLD + i % BN;
    float4 vg = *reinterpret_cast<const float4*>(red_g + e);
    float4 vu = *reinterpret_cast<const float4*>(red_u + e);
#pragma unroll
    for (int q = 1; q < kWarps; ++q) {
      const float4 ug = *reinterpret_cast<const float4*>(red_g + q * MT * RLD + e);
      const float4 uu = *reinterpret_cast<const float4*>(red_u + q * MT * RLD + e);
      vg.x += ug.x; vg.y += ug.y; vg.z += ug.z; vg.w += ug.w;
      vu.x += uu.x; vu.y += uu.y; vu.z += uu.z; vu.w += uu.w;
    }
    *reinterpret_cast<float4*>(red_g + e) = vg;
    *reinterpret_cast<float4*>(red_u + e) = vu;
  }

  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
  constexpr int kPairsPerRow = BN / 2;
  const int split = static_cast<int>(blockIdx.y);
  const int total_pairs = m_here * kPairsPerRow;
  const int per_cta = (total_pairs + S - 1) / S;
  const int pair_begin = split * per_cta;
  const int pair_end = min(total_pairs, pair_begin + per_cta);
  const int epi = is_geglu ? LASER_EPILOGUE_GELU : LASER_EPILOGUE_SILU;
  for (int p = pair_begin + tid; p < pair_end; p += 128) {
    const int r = p / kPairsPerRow;
    const int col_local = (p % kPairsPerRow) * 2;
    const int gm = m_base + r;
    const int gn = n0 + col_local;
    float2 gsum = make_float2(0.0f, 0.0f);
    float2 usum = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int q = 0; q < S; ++q) {
      const float2 pg = *reinterpret_cast<const float2*>(
          cluster.map_shared_rank(red_g + r * RLD + col_local, q));
      const float2 pu = *reinterpret_cast<const float2*>(
          cluster.map_shared_rank(red_u + r * RLD + col_local, q));
      gsum.x += pg.x; gsum.y += pg.y;
      usum.x += pu.x; usum.y += pu.y;
    }
    gsum.x *= alpha; gsum.y *= alpha;
    usum.x *= alpha; usum.y *= alpha;
    if (bias_2h != nullptr) {
      const float2 bg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias_2h + gn));
      const float2 bu = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias_2h + H + gn));
      gsum.x += bg.x; gsum.y += bg.y;
      usum.x += bu.x; usum.y += bu.y;
    }
    const float y0 = apply_skinny_epi(gsum.x, epi) * usum.x;
    const float y1 = apply_skinny_epi(gsum.y, epi) * usum.y;
    *reinterpret_cast<uint32_t*>(out + static_cast<size_t>(gm) * H + gn) = pack_bf16x2(y0, y1);
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
  pdl_trigger();
#else
  (void)x; (void)w_2hk; (void)bias_2h; (void)out; (void)alpha; (void)M; (void)H; (void)K; (void)is_geglu;
  __trap();
#endif
}

__global__ void __launch_bounds__(256) reduce_partials_bf16_epilogue_kernel(
    const float* __restrict__ partials,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int splits,
    int M,
    int N,
    float alpha,
    int epilogue = LASER_EPILOGUE_NONE) {
  pdl_wait();
  const size_t total_pairs = (static_cast<size_t>(M) * N) >> 1;
  const size_t elem_stride = static_cast<size_t>(M) * N;
  const int half_n = N >> 1;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_pairs;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    float2 sum = make_float2(0.0f, 0.0f);
    for (int s = 0; s < splits; ++s) {
      const float2 p = *reinterpret_cast<const float2*>(partials + s * elem_stride + 2 * idx);
      sum.x += p.x;
      sum.y += p.y;
    }
    sum.x *= alpha;
    sum.y *= alpha;
    if (bias != nullptr) {
      const int col_pair = static_cast<int>(idx % half_n);
      const float2 bv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + col_pair * 2));
      sum.x += bv.x;
      sum.y += bv.y;
    }
    if (residual != nullptr) {
      const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + 2 * idx));
      sum.x += rv.x;
      sum.y += rv.y;
    }
    if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
      sum.x = apply_skinny_epi(sum.x, epilogue);
      sum.y = apply_skinny_epi(sum.y, epilogue);
    }
    *reinterpret_cast<uint32_t*>(out + 2 * idx) = pack_bf16x2(sum.x, sum.y);
  }
  __syncthreads();
  pdl_trigger();
}

// Fused K-split consumer: [Gate | Up] -> SwiGLU / GeGLU -> BF16 [M, H] (H = N / 2)
__global__ void __launch_bounds__(256) reduce_partials_glu_bf16_kernel(
    const float* __restrict__ partials,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int splits,
    int M,
    int N,
    float alpha,
    int is_geglu) {
  pdl_wait();
  const int H = N >> 1;
  const int half_h = H >> 1;
  const size_t total_pairs = (static_cast<size_t>(M) * H) >> 1;
  const size_t elem_stride = static_cast<size_t>(M) * N;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_pairs;
       idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const int row = static_cast<int>(idx / half_h);
    const int col_pair = static_cast<int>(idx % half_h);
    const size_t g_pair_off = static_cast<size_t>(row) * (N >> 1) + col_pair;
    const size_t u_pair_off = g_pair_off + half_h;
    float2 g = make_float2(0.0f, 0.0f);
    float2 u = make_float2(0.0f, 0.0f);
    for (int s = 0; s < splits; ++s) {
      const float* ps = partials + s * elem_stride;
      const float2 pg = *reinterpret_cast<const float2*>(ps + 2 * g_pair_off);
      const float2 pu = *reinterpret_cast<const float2*>(ps + 2 * u_pair_off);
      g.x += pg.x; g.y += pg.y;
      u.x += pu.x; u.y += pu.y;
    }
    g.x *= alpha; g.y *= alpha;
    u.x *= alpha; u.y *= alpha;
    if (bias != nullptr) {
      const float2 bg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + col_pair * 2));
      const float2 bu = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + H + col_pair * 2));
      g.x += bg.x; g.y += bg.y;
      u.x += bu.x; u.y += bu.y;
    }
    const int epi = is_geglu ? LASER_EPILOGUE_GELU : LASER_EPILOGUE_SILU;
    const float y0 = apply_skinny_epi(g.x, epi) * u.x;
    const float y1 = apply_skinny_epi(g.y, epi) * u.y;
    *reinterpret_cast<uint32_t*>(out + 2 * idx) = pack_bf16x2(y0, y1);
  }
  __syncthreads();
  pdl_trigger();
}

// Fused K-split consumer: [Gate | Up] -> SwiGLU / GeGLU -> MXFP8 [M, H] + scale
__global__ void __launch_bounds__(256) reduce_partials_glu_mxfp8_kernel(
    const float* __restrict__ partials,
    const __nv_bfloat16* __restrict__ bias,
    __nv_fp8_e4m3* __restrict__ out_fp8,
    uint8_t* __restrict__ out_scale,
    int splits,
    int M,
    int N,
    float alpha,
    int is_geglu,
    int sf_layout) {
  pdl_wait();
  const int H = N >> 1;
  const int k_blks = H >> 5;
  const int total_blks = M * k_blks;
  const int warp_gid = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (warp_gid < total_blks) {
    const int row = warp_gid / k_blks;
    const int kb = warp_gid % k_blks;
    const int col = kb * 32 + lane;
    const size_t elem_stride = static_cast<size_t>(M) * N;
    const size_t g_cell = static_cast<size_t>(row) * N + col;
    const size_t u_cell = g_cell + H;
    float g = 0.0f;
    float u = 0.0f;
    for (int s = 0; s < splits; ++s) {
      const float* ps = partials + s * elem_stride;
      g += ps[g_cell];
      u += ps[u_cell];
    }
    g *= alpha;
    u *= alpha;
    if (bias != nullptr) {
      g += __bfloat162float(bias[col]);
      u += __bfloat162float(bias[H + col]);
    }
    const int epi = is_geglu ? LASER_EPILOGUE_GELU : LASER_EPILOGUE_SILU;
    const float y = apply_skinny_epi(g, epi) * u;
    float amax = fabsf(y);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const uint8_t u8 = amax_to_e8m0_ceil(amax);
    const float inv_sc = 1.0f / decode_e8m0(u8);
    out_fp8[static_cast<size_t>(row) * H + col] =
        __nv_fp8_e4m3(fminf(fmaxf(y * inv_sc, -448.0f), 448.0f));
    if (lane == 0) {
      const int64_t sf_idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                                 ? sf_swizzled_128x4_idx(row, kb, k_blks)
                                 : sf_linear_idx(row, kb, k_blks);
      out_scale[sf_idx] = u8;
    }
  }
  __syncthreads();
  pdl_trigger();
}

// Fused K-split consumer: [GEMM] (+ bias) (* res_gate + residual) -> RMSNorm (+ AdaScale/Shift) -> BF16 / MXFP8
__global__ void __launch_bounds__(256) reduce_partials_res_norm_kernel(
    const float* __restrict__ partials,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ res_gate,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ ada_scale,
    const __nv_bfloat16* __restrict__ ada_shift,
    __nv_bfloat16* __restrict__ res_out,
    void* __restrict__ norm_out,
    uint8_t* __restrict__ out_scale,
    int splits,
    int M,
    int N,
    float alpha,
    float eps,
    int ada_add_one,
    int ada_broadcast,
    int64_t ada_stride,
    int quant_out,
    int sf_layout) {
  constexpr int kMaxPasses = 24;  // Supports up to N = 6144
  __shared__ float warp_sq[8];

  const int row = static_cast<int>(blockIdx.x);
  if (row >= M) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_passes = (N + 255) >> 8;
  const size_t elem_stride = static_cast<size_t>(M) * N;
  const int64_t cond_stride = (ada_stride > N) ? ada_stride : N;
  const int64_t cond_base = ada_broadcast ? 0 : (static_cast<int64_t>(row) * cond_stride);

  // Prefetch static norm_w before pdl_wait()
  float nw_reg[kMaxPasses];
#pragma unroll
  for (int p = 0; p < kMaxPasses; ++p) {
    if (p < n_passes) {
      const int col = p * 256 + tid;
      nw_reg[p] = (norm_w != nullptr && col < N) ? __bfloat162float(__ldg(norm_w + col)) : 1.0f;
    } else {
      nw_reg[p] = 1.0f;
    }
  }

  pdl_wait();

  float r_val[kMaxPasses];
  float sq = 0.0f;
#pragma unroll
  for (int p = 0; p < kMaxPasses; ++p) {
    if (p < n_passes) {
      const int col = p * 256 + tid;
      if (col < N) {
        const size_t cell = static_cast<size_t>(row) * N + col;
        float sum = 0.0f;
        for (int s = 0; s < splits; ++s) {
          sum += partials[s * elem_stride + cell];
        }
        sum *= alpha;
        if (bias != nullptr) sum += __bfloat162float(bias[col]);
        if (res_gate != nullptr) sum *= __bfloat162float(res_gate[cond_base + col]);
        if (residual != nullptr) sum += __bfloat162float(residual[cell]);
        const __nv_bfloat16 r_bf = __float2bfloat16_rn(sum);
        if (res_out != nullptr) res_out[cell] = r_bf;
        const float rv = __bfloat162float(r_bf);
        r_val[p] = rv;
        sq = fmaf(rv, rv, sq);
      } else {
        r_val[p] = 0.0f;
      }
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off);
  }
  if (lane == 0) warp_sq[warp] = sq;
  __syncthreads();

  float tot_sq = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) tot_sq += warp_sq[w];
  const float inv_rms = rsqrtf(tot_sq / static_cast<float>(N) + eps);
  const int k_blks = N >> 5;

#pragma unroll
  for (int p = 0; p < kMaxPasses; ++p) {
    if (p < n_passes) {
      const int col = p * 256 + tid;
      if (col < N) {
        float y = r_val[p] * inv_rms * nw_reg[p];
        if (ada_scale != nullptr) {
          const float sc = __bfloat162float(ada_scale[cond_base + col]);
          y *= (ada_add_one ? (1.0f + sc) : sc);
        }
        if (ada_shift != nullptr) {
          y += __bfloat162float(ada_shift[cond_base + col]);
        }
        const size_t cell = static_cast<size_t>(row) * N + col;
        if (quant_out == LASER_PRECISION_MXFP8 && out_scale != nullptr) {
          float amax = fabsf(y);
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
          }
          const uint8_t u8 = amax_to_e8m0_ceil(amax);
          const float inv_sc = 1.0f / decode_e8m0(u8);
          static_cast<__nv_fp8_e4m3*>(norm_out)[cell] =
              __nv_fp8_e4m3(fminf(fmaxf(y * inv_sc, -448.0f), 448.0f));
          if (lane == 0) {
            const int kb = col >> 5;
            const int64_t sf_idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                                       ? sf_swizzled_128x4_idx(row, kb, k_blks)
                                       : sf_linear_idx(row, kb, k_blks);
            out_scale[sf_idx] = u8;
          }
        } else {
          static_cast<__nv_bfloat16*>(norm_out)[cell] = __float2bfloat16_rn(y);
        }
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

// Vectorized 512-thread float4 + uint2 Res+RMSNorm/AdaRMS consumer (1-3 passes for N <= 6144)
template <int kVecPasses>
__global__ void __launch_bounds__(512) reduce_partials_res_norm_vec_kernel(
    const float* __restrict__ partials,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ res_gate,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ ada_scale,
    const __nv_bfloat16* __restrict__ ada_shift,
    __nv_bfloat16* __restrict__ res_out,
    void* __restrict__ norm_out,
    uint8_t* __restrict__ out_scale,
    int splits,
    int M,
    int N,
    float alpha,
    float eps,
    int ada_add_one,
    int ada_broadcast,
    int64_t ada_stride,
    int quant_out,
    int sf_layout) {
  __shared__ float warp_sq[16];
  const int row = static_cast<int>(blockIdx.x);
  if (row >= M) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_u4 = N >> 2;
  const size_t elem_stride_u4 = (static_cast<size_t>(M) * N) >> 2;
  const size_t row_u4 = (static_cast<size_t>(row) * N) >> 2;
  const int64_t cond_stride_u4 = ((ada_stride > N) ? ada_stride : N) >> 2;
  const int64_t cond_base_u4 = ada_broadcast ? 0 : (static_cast<int64_t>(row) * cond_stride_u4);

  const float4* part4 = reinterpret_cast<const float4*>(partials);
  const uint2* bias2 = reinterpret_cast<const uint2*>(bias);
  const uint2* res2 = reinterpret_cast<const uint2*>(residual);
  const uint2* rg2 = reinterpret_cast<const uint2*>(res_gate);
  const uint2* nw2 = reinterpret_cast<const uint2*>(norm_w);
  const uint2* asc2 = reinterpret_cast<const uint2*>(ada_scale);
  const uint2* ash2 = reinterpret_cast<const uint2*>(ada_shift);
  uint2* res_out2 = reinterpret_cast<uint2*>(res_out);

  uint2 nw_reg[kVecPasses];
#pragma unroll
  for (int p = 0; p < kVecPasses; ++p) {
    const int c4 = p * 512 + tid;
    if (norm_w != nullptr && c4 < n_u4) {
      nw_reg[p] = __ldg(nw2 + c4);
    } else {
      const uint32_t one = pack_bf16x2(1.0f, 1.0f);
      nw_reg[p] = make_uint2(one, one);
    }
  }

  pdl_wait();

  float4 r_val[kVecPasses];
  float sq = 0.0f;
#pragma unroll
  for (int p = 0; p < kVecPasses; ++p) {
    const int c4 = p * 512 + tid;
    if (c4 < n_u4) {
      float4 s4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (int s = 0; s < splits; ++s) {
        const float4 pv = part4[s * elem_stride_u4 + row_u4 + c4];
        s4.x += pv.x; s4.y += pv.y; s4.z += pv.z; s4.w += pv.w;
      }
      s4.x *= alpha; s4.y *= alpha; s4.z *= alpha; s4.w *= alpha;
      if (bias2 != nullptr) {
        const uint2 bv = bias2[c4];
        const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
        const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
        s4.x += b0.x; s4.y += b0.y; s4.z += b1.x; s4.w += b1.y;
      }
      if (rg2 != nullptr) {
        const uint2 gv = rg2[cond_base_u4 + c4];
        const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
        const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
        s4.x *= g0.x; s4.y *= g0.y; s4.z *= g1.x; s4.w *= g1.y;
      }
      if (res2 != nullptr) {
        const uint2 rv = res2[row_u4 + c4];
        const float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.x));
        const float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv.y));
        s4.x += r0.x; s4.y += r0.y; s4.z += r1.x; s4.w += r1.y;
      }
      const uint2 r_packed = make_uint2(pack_bf16x2(s4.x, s4.y), pack_bf16x2(s4.z, s4.w));
      if (res_out2 != nullptr) res_out2[row_u4 + c4] = r_packed;
      const float2 rf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r_packed.x));
      const float2 rf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r_packed.y));
      r_val[p] = make_float4(rf0.x, rf0.y, rf1.x, rf1.y);
      sq = fmaf(rf0.x, rf0.x, fmaf(rf0.y, rf0.y, fmaf(rf1.x, rf1.x, fmaf(rf1.y, rf1.y, sq))));
    } else {
      r_val[p] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
  if (lane == 0) warp_sq[warp] = sq;
  __syncthreads();

  float tot_sq = 0.0f;
  if (warp == 0 && lane < 16) tot_sq = warp_sq[lane];
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) tot_sq += __shfl_xor_sync(0xffffffffu, tot_sq, off);
  if (warp == 0 && lane == 0) warp_sq[0] = rsqrtf(tot_sq / static_cast<float>(N) + eps);
  __syncthreads();
  const float inv_rms = warp_sq[0];
  const int k_blks = N >> 5;

#pragma unroll
  for (int p = 0; p < kVecPasses; ++p) {
    const int c4 = p * 512 + tid;
    if (c4 < n_u4) {
      const float2 nw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw_reg[p].x));
      const float2 nw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw_reg[p].y));
      float4 y = make_float4(
          r_val[p].x * inv_rms * nw0.x, r_val[p].y * inv_rms * nw0.y,
          r_val[p].z * inv_rms * nw1.x, r_val[p].w * inv_rms * nw1.y);
      if (asc2 != nullptr) {
        const uint2 av = asc2[cond_base_u4 + c4];
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.y));
        const float m0 = ada_add_one ? (1.0f + a0.x) : a0.x;
        const float m1 = ada_add_one ? (1.0f + a0.y) : a0.y;
        const float m2 = ada_add_one ? (1.0f + a1.x) : a1.x;
        const float m3 = ada_add_one ? (1.0f + a1.y) : a1.y;
        y.x *= m0; y.y *= m1; y.z *= m2; y.w *= m3;
      }
      if (ash2 != nullptr) {
        const uint2 sv = ash2[cond_base_u4 + c4];
        const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
        const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
        y.x += s0.x; y.y += s0.y; y.z += s1.x; y.w += s1.y;
      }
      if (quant_out == LASER_PRECISION_MXFP8 && out_scale != nullptr) {
        float amax = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const uint8_t u8 = amax_to_e8m0_ceil(amax);
        const float inv_sc = 1.0f / decode_e8m0(u8);
        const __nv_fp8_e4m3 f0(fminf(fmaxf(y.x * inv_sc, -448.0f), 448.0f));
        const __nv_fp8_e4m3 f1(fminf(fmaxf(y.y * inv_sc, -448.0f), 448.0f));
        const __nv_fp8_e4m3 f2(fminf(fmaxf(y.z * inv_sc, -448.0f), 448.0f));
        const __nv_fp8_e4m3 f3(fminf(fmaxf(y.w * inv_sc, -448.0f), 448.0f));
        const uint32_t pk = static_cast<uint32_t>(f0.__x) |
                            (static_cast<uint32_t>(f1.__x) << 8) |
                            (static_cast<uint32_t>(f2.__x) << 16) |
                            (static_cast<uint32_t>(f3.__x) << 24);
        reinterpret_cast<uint32_t*>(norm_out)[row_u4 + c4] = pk;
        if ((lane & 7) == 0) {
          const int kb = c4 >> 3;
          const int64_t sf_idx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                                     ? sf_swizzled_128x4_idx(row, kb, k_blks)
                                     : sf_linear_idx(row, kb, k_blks);
          out_scale[sf_idx] = u8;
        }
      } else {
        reinterpret_cast<uint2*>(norm_out)[row_u4 + c4] =
            make_uint2(pack_bf16x2(y.x, y.y), pack_bf16x2(y.z, y.w));
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

// Single-kernel 1 <= M <= 64 W8A8 MXFP8 TensorCore Skinny Kernel (mma.m16n8k32.ue8m0 + Cluster DSMEM)
template <int kRows, int BN, int KC, int kMode>
__device__ __forceinline__ void w8a8_mxfp8_skinny_body(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ SFA,
    const uint8_t* __restrict__ SFB,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    float* __restrict__ partials,
    __nv_bfloat16* __restrict__ out_bf16,
    float alpha,
    int sf_layout,
    int epilogue,
    int M,
    int N,
    int K) {
  constexpr int kWarps = 4;
  constexpr int kMt = kRows / 16;
  constexpr int kTiles = BN / (kWarps * 8);
  constexpr int kBlocks = KC / 64;
  constexpr int kLd = KC + 16;
  constexpr int kSld = (KC / 32) + 4;
  constexpr int kRld = BN + 8;
  constexpr size_t kSaBytes = (static_cast<size_t>(kRows) * kLd + 15ULL) & ~15ULL;
  constexpr size_t kSsaBytes = static_cast<size_t>(kRows) * kSld;
  constexpr size_t kInBytes = kSaBytes + kSsaBytes;
  constexpr size_t kRedBytes = static_cast<size_t>(kRows) * kRld * sizeof(float);
  constexpr size_t kBufBytes = (kMode == 2 && kRedBytes > kInBytes) ? kRedBytes : kInBytes;
  __shared__ __align__(16) uint8_t smem_buf[kBufBytes];
  uint8_t* sa = smem_buf;
  uint8_t* ssa = smem_buf + kSaBytes;

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int t = lane & 3;
  const int g = lane >> 2;
  const int sau = (lane & 1) * 8 + g;
  const int n_cta = blockIdx.x * BN;
  const int split = blockIdx.y;
  const int m_base = blockIdx.z * kRows;
  const int k_cta = split * KC;
  const int num_k_blks = K >> 5;
  const int kb0 = k_cta >> 5;

  // Hoist static B weights and SFB block scales BEFORE pdl_wait()
  uint32_t b0_reg[kTiles][kBlocks][2];
  uint32_t b1_reg[kTiles][kBlocks][2];
  uint8_t sfb_reg[kTiles][kBlocks][2];
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    const int n = n_cta + (warp * kTiles + j) * 8 + g;
    const uint8_t* wr = B + static_cast<size_t>(n) * K + k_cta + 4 * t;
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
      const uint8_t* wbk = wr + 64 * b;
      b0_reg[j][b][0] = ldg_noalloc_u32(wbk);
      b1_reg[j][b][0] = ldg_noalloc_u32(wbk + 16);
      b0_reg[j][b][1] = ldg_noalloc_u32(wbk + 32);
      b1_reg[j][b][1] = ldg_noalloc_u32(wbk + 48);
      sfb_reg[j][b][0] = read_sf_any_noalloc(SFB, n, kb0 + 2 * b, num_k_blks, sf_layout);
      sfb_reg[j][b][1] = read_sf_any_noalloc(SFB, n, kb0 + 2 * b + 1, num_k_blks, sf_layout);
    }
  }

  pdl_wait();

  for (int i = threadIdx.x; i < kRows * (KC / 16); i += kWarps * 32) {
    const int r = i / (KC / 16);
    const int c = (i % (KC / 16)) * 16;
    const int gm = m_base + r;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (gm < M) {
      v = *reinterpret_cast<const uint4*>(A + static_cast<size_t>(gm) * K + k_cta + c);
    }
    *reinterpret_cast<uint4*>(sa + r * kLd + c) = v;
  }
  constexpr int kSfCols = KC / 32;
  for (int q = threadIdx.x; q < kRows * kSfCols; q += kWarps * 32) {
    const int r = q / kSfCols;
    const int k_rel = q % kSfCols;
    const int gm = m_base + r;
    ssa[r * kSld + k_rel] =
        (gm < M) ? read_sf_any(SFA, gm, kb0 + k_rel, num_k_blks, sf_layout) : 127u;
  }
  __syncthreads();

  float acc[kTiles][kMt][4];
#pragma unroll
  for (int j = 0; j < kTiles; ++j)
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[j][mt][e] = 0.0f;

#pragma unroll
  for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const uint8_t* ra = sa + (mt * 16 + g) * kLd + 64 * b + 32 * s + 4 * t;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(ra);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(ra + 8 * kLd);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(ra + 16);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(ra + 8 * kLd + 16);
        const uint8_t sfa = ssa[(mt * 16 + sau) * kSld + 2 * b + s];
#pragma unroll
        for (int j = 0; j < kTiles; ++j) {
          mma_mxfp8_ue8m0(acc[j][mt], a0, a1, a2, a3,
                          b0_reg[j][b][s], b1_reg[j][b][s],
                          sfa, sfb_reg[j][b][s]);
        }
      }
    }
  }

  if constexpr (kMode == 0) {
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int n = n_cta + (warp * kTiles + j) * 8 + 2 * t;
      float b0 = 0.0f, b1 = 0.0f;
      if (bias != nullptr) {
        const float2 bv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + n));
        b0 = bv.x; b1 = bv.y;
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const int r0 = m_base + 16 * mt + g;
        const int r1 = r0 + 8;
        if (r0 < M) {
          float v0 = acc[j][mt][0] * alpha + b0;
          float v1 = acc[j][mt][1] * alpha + b1;
          if (residual != nullptr) {
            const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r0) * N + n));
            v0 += rv.x; v1 += rv.y;
          }
          if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
            v0 = apply_skinny_epi(v0, epilogue);
            v1 = apply_skinny_epi(v1, epilogue);
          }
          *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r0) * N + n) = pack_bf16x2(v0, v1);
        }
        if (r1 < M) {
          float v0 = acc[j][mt][2] * alpha + b0;
          float v1 = acc[j][mt][3] * alpha + b1;
          if (residual != nullptr) {
            const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r1) * N + n));
            v0 += rv.x; v1 += rv.y;
          }
          if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
            v0 = apply_skinny_epi(v0, epilogue);
            v1 = apply_skinny_epi(v1, epilogue);
          }
          *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r1) * N + n) = pack_bf16x2(v0, v1);
        }
      }
    }
    __syncthreads();
  } else if constexpr (kMode == 2) {
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem_buf);
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int col_local = (warp * kTiles + j) * 8 + 2 * t;
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const int r0_local = 16 * mt + g;
        const int r1_local = r0_local + 8;
        if (m_base + r0_local < M) {
          *reinterpret_cast<float2*>(red + r0_local * kRld + col_local) =
              make_float2(acc[j][mt][0], acc[j][mt][1]);
        }
        if (m_base + r1_local < M) {
          *reinterpret_cast<float2*>(red + r1_local * kRld + col_local) =
              make_float2(acc[j][mt][2], acc[j][mt][3]);
        }
      }
    }
    cluster_dsmem_reduce_bf16_epilogue<kRows, BN>(
        red, bias, residual, out_bf16, alpha, m_base, M, N, epilogue);
  } else {
    float* out = partials + static_cast<size_t>(split) * M * N;
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int n = n_cta + (warp * kTiles + j) * 8 + 2 * t;
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const int r0 = m_base + 16 * mt + g;
        const int r1 = r0 + 8;
        if (r0 < M) {
          *reinterpret_cast<float2*>(out + static_cast<size_t>(r0) * N + n) =
              make_float2(acc[j][mt][0], acc[j][mt][1]);
        }
        if (r1 < M) {
          *reinterpret_cast<float2*>(out + static_cast<size_t>(r1) * N + n) =
              make_float2(acc[j][mt][2], acc[j][mt][3]);
        }
      }
    }
    __syncthreads();
  }
  pdl_trigger();
}

template <int kRows, int BN, int KC, int kMode>
__global__ void __launch_bounds__(128) w8a8_mxfp8_skinny_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ SFA,
    const uint8_t* __restrict__ SFB,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    float* __restrict__ partials,
    __nv_bfloat16* __restrict__ out_bf16,
    float alpha,
    int sf_layout,
    int epilogue,
    int M,
    int N,
    int K) {
  w8a8_mxfp8_skinny_body<kRows, BN, KC, kMode>(
      A, B, SFA, SFB, bias, residual, partials, out_bf16, alpha, sf_layout, epilogue, M, N, K);
}

template <int kRows, int BN, int KC, int kS>
__global__ void __launch_bounds__(128) __cluster_dims__(1, kS, 1) w8a8_mxfp8_skinny_cluster_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ SFA,
    const uint8_t* __restrict__ SFB,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    float* __restrict__ partials,
    __nv_bfloat16* __restrict__ out_bf16,
    float alpha,
    int sf_layout,
    int epilogue,
    int M,
    int N,
    int K) {
  w8a8_mxfp8_skinny_body<kRows, BN, KC, 2>(
      A, B, SFA, SFB, bias, residual, partials, out_bf16, alpha, sf_layout, epilogue, M, N, K);
}

// General W4A16 fallback for unaligned K/N (M <= 64, K % 16 == 0)
__global__ void __launch_bounds__(128) w4a16_skinny_fallback_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ SFB,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K, float alpha, int sf_layout, int epilogue) {
  pdl_wait();
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (n < N) {
    const int num_k_blks = (K + 15) / 16;
    const int k_half = (K + 1) / 2;
    const uint8_t* w_row = W + static_cast<size_t>(n) * k_half;
    const float b_val = bias ? __bfloat162float(bias[n]) : 0.0f;

    for (int m = 0; m < M; ++m) {
      const __nv_bfloat16* a_row = A + static_cast<size_t>(m) * K;
      float acc = 0.0f;
      for (int k_blk = lane; k_blk < num_k_blks; k_blk += 32) {
        const float sc = decode_ue4m3(read_sf_any(SFB, n, k_blk, num_k_blks, sf_layout));
        const int k0 = k_blk * 16;
        float sub = 0.0f;
        for (int i = 0; i < 16; i += 2) {
          const int col = k0 + i;
          if (col < K) {
            const uint8_t byte = w_row[col >> 1];
            const float w0 = decode_e2m1_f32(byte & 0xFu);
            const float a0 = __bfloat162float(a_row[col]);
            sub = fmaf(a0, w0, sub);
            if (col + 1 < K) {
              const float w1 = decode_e2m1_f32(byte >> 4);
              const float a1 = __bfloat162float(a_row[col + 1]);
              sub = fmaf(a1, w1, sub);
            }
          }
        }
        acc = fmaf(sub, sc, acc);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
      }
      if (lane == 0) {
        float v = acc * alpha + b_val;
        if (residual != nullptr) {
          v += __bfloat162float(residual[static_cast<size_t>(m) * N + n]);
        }
        if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
          v = apply_skinny_epi(v, epilogue);
        }
        out[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(v);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

// General W8A16 fallback for unaligned K/N (M <= 64)
__global__ void __launch_bounds__(128) w8a16_skinny_fallback_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ scale_or_sfb,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K, int w_fmt, float alpha, int sf_layout, int epilogue) {
  pdl_wait();
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (n < N) {
    const int num_k_blks = (K + 31) / 32;
    const uint8_t* w_row = W + static_cast<size_t>(n) * K;
    const float b_val = bias ? __bfloat162float(bias[n]) : 0.0f;
    const bool is_per_ch = (w_fmt == LASER_W8_FMT_INT8 || w_fmt == LASER_W8_FMT_FP8);
    const float w_ch_scale = (is_per_ch && scale_or_sfb != nullptr)
                                 ? static_cast<const float*>(scale_or_sfb)[n]
                                 : 1.0f;

    for (int m = 0; m < M; ++m) {
      const __nv_bfloat16* a_row = A + static_cast<size_t>(m) * K;
      float acc = 0.0f;
      for (int k = lane; k < K; k += 32) {
        float wv;
        if (w_fmt == LASER_W8_FMT_INT8) {
          wv = static_cast<float>(reinterpret_cast<const int8_t*>(w_row)[k]) * w_ch_scale;
        } else if (w_fmt == LASER_W8_FMT_INT8_B32) {
          const uint16_t raw_sc = read_sf_u16_any(static_cast<const uint16_t*>(scale_or_sfb), n, k >> 5, num_k_blks, sf_layout);
          const float sc = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw_sc));
          wv = static_cast<float>(reinterpret_cast<const int8_t*>(w_row)[k]) * sc;
        } else if (w_fmt == LASER_W8_FMT_INT8_B32_E8M0) {
          const float sc = decode_e8m0(read_sf_any(static_cast<const uint8_t*>(scale_or_sfb), n, k >> 5, num_k_blks, sf_layout));
          wv = static_cast<float>(reinterpret_cast<const int8_t*>(w_row)[k]) * sc;
        } else if (w_fmt == LASER_W8_FMT_MXFP8) {
          const uint8_t fb = w_row[k];
          const float fw = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&fb));
          const float sc = decode_e8m0(read_sf_any(static_cast<const uint8_t*>(scale_or_sfb), n, k >> 5, num_k_blks, sf_layout));
          wv = fw * sc;
        } else {
          const uint8_t fb = w_row[k];
          wv = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&fb)) * w_ch_scale;
        }
        acc = fmaf(__bfloat162float(a_row[k]), wv, acc);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
      }
      if (lane == 0) {
        float v = acc * alpha + b_val;
        if (residual != nullptr) {
          v += __bfloat162float(residual[static_cast<size_t>(m) * N + n]);
        }
        if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
          v = apply_skinny_epi(v, epilogue);
        }
        out[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(v);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

// ============================================================================
// 2. 82-SM Stream-K BF16 Kernel (CUTLASS 2.x SM80 TensorOp + Visitor Epilogue)
// ============================================================================

using SkElem = cutlass::bfloat16_t;
using SkTile = cutlass::gemm::GemmShape<64, 128, 32>;
using SkWarp = cutlass::gemm::GemmShape<32, 64, 32>;
constexpr int kSkStages = 3;
constexpr int kSkAlign = 8;
constexpr int kSkOcc = 1;
constexpr int kSkEpiStages = 2;
constexpr auto kSkRound = cutlass::FloatRoundStyle::round_to_nearest;

namespace ev = cutlass::epilogue::threadblock;
using SkThreadMap = ev::OutputTileThreadLayout<SkTile, SkWarp, SkElem, kSkAlign, kSkEpiStages>;
using SkRowStride = cute::Stride<cute::_0, cute::_1, int32_t>;
using SkMatStride = cute::Stride<int64_t, cute::_1, int64_t>;
using SkPlus = ev::VisitorCompute<cutlass::plus, float, float, kSkRound>;
using SkStore = ev::VisitorAuxStore<SkThreadMap, SkElem, kSkRound, SkMatStride>;
using SkAccBias = ev::Sm80EVT<SkPlus, ev::VisitorAccFetch, ev::VisitorRowBroadcast<SkThreadMap, SkElem, SkRowStride>>;

template <bool HAS_RES>
struct StreamkVariant {
  using Callbacks = std::conditional_t<
      HAS_RES,
      ev::Sm80EVT<SkStore, ev::Sm80EVT<SkPlus, SkAccBias, ev::VisitorAuxLoad<SkThreadMap, SkElem, SkMatStride>>>,
      ev::Sm80EVT<SkStore, SkAccBias>>;
  using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      SkElem, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, kSkAlign,
      SkElem, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, kSkAlign,
      SkElem, cutlass::layout::RowMajor, kSkAlign, float, float, cutlass::arch::OpClassTensorOp,
      cutlass::arch::Sm80, SkTile, SkWarp, cutlass::gemm::GemmShape<16, 8, 16>, Callbacks,
      cutlass::gemm::threadblock::ThreadblockSwizzleStreamK, kSkStages, cutlass::arch::OpMultiplyAdd, kSkEpiStages>::GemmKernel;
  struct Params : Kernel::Params {
    using Kernel::Params::Params;
    using Kernel::Params::get_barrier_workspace_size;
    using Kernel::Params::get_partials_workspace_size;
  };

  static typename Kernel::Arguments MakeArgs(
      int m, int n, int k, const void* a, const void* w, const void* bias, const void* residual, void* out) {
    const int64_t mn = int64_t{m} * n;
    typename SkAccBias::Arguments acc_bias{
        {}, {static_cast<const SkElem*>(bias), SkElem(0), {cute::_0{}, cute::_1{}, int32_t(n)}}, {}};
    typename SkStore::Arguments store{static_cast<SkElem*>(out), {int64_t(n), cute::_1{}, mn}};
    typename Callbacks::Arguments callbacks;
    if constexpr (HAS_RES) {
      callbacks = {{acc_bias,
                    {static_cast<SkElem*>(const_cast<void*>(residual)), SkElem(0), {int64_t(n), cute::_1{}, mn}},
                    {}},
                   store};
    } else {
      callbacks = {acc_bias, store};
    }
    return typename Kernel::Arguments(
        cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k}, 1, callbacks, a, w,
        nullptr, nullptr, int64_t{m} * k, int64_t{n} * k, 0, 0, k, k, 0, 0, -1);
  }

  static cudaError_t Launch(
      int m, int n, int k, const void* a, const void* w, const void* bias, const void* residual, void* out,
      int enable_pdl, cudaStream_t stream) {
    if (!ensure_ws_ready(stream)) return cudaErrorMemoryAllocation;
    auto& st = ws_state();
    Params params(MakeArgs(m, n, k, a, w, bias, residual, out), st.sm_count, kSkOcc);
    const size_t p_sz = params.get_partials_workspace_size();
    const size_t b_sz = params.get_barrier_workspace_size();
    if (p_sz > kStreamkPartialsBytes || b_sz > kStreamkBarrierBytes) {
      return cudaErrorInvalidValue;
    }
    params.partials_workspace = (p_sz > 0) ? st.sk_partials : nullptr;
    params.barrier_workspace = (b_sz > 0) ? st.sk_barriers : nullptr;

    constexpr int smem = static_cast<int>(sizeof(typename Kernel::SharedStorage));
    if constexpr (smem >= (48 << 10)) {
      cudaFuncSetAttribute(cutlass::Kernel2<Kernel>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    }
    return launch_with_pdl(
        cutlass::Kernel2<Kernel>,
        params.get_grid_dims(),
        dim3(Kernel::kThreadCount, 1, 1),
        smem,
        stream,
        enable_pdl,
        static_cast<typename Kernel::Params&>(params));
  }
};

// Generic BF16 fallback for unaligned shapes
__global__ void __launch_bounds__(256) bf16_gemm_fallback_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K, float alpha) {
  pdl_wait();
  const int col = blockIdx.x * 16 + (threadIdx.x & 15);
  const int row = blockIdx.y * 16 + (threadIdx.x >> 4);
  if (row < M && col < N) {
    const __nv_bfloat16* ar = A + static_cast<size_t>(row) * K;
    const __nv_bfloat16* br = B + static_cast<size_t>(col) * K;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
      acc = fmaf(__bfloat162float(ar[k]), __bfloat162float(br[k]), acc);
    }
    float v = acc * alpha;
    if (bias != nullptr) v += __bfloat162float(bias[col]);
    if (residual != nullptr) v += __bfloat162float(residual[static_cast<size_t>(row) * N + col]);
    out[static_cast<size_t>(row) * N + col] = __float2bfloat16_rn(v);
  }
  __syncthreads();
  pdl_trigger();
}

// ============================================================================
// 3. NVFP4 W4A4 Kernels: cksplit (M <= 48), warpsplit (M == 1), 96x128 (M > 48)
// ============================================================================

constexpr int kCkMpad = 48;

__device__ __forceinline__ uint32_t fa_fp4(const uint8_t* s, int t0, int t1, int r) {
  const int ro = ((r & 1) ? (t1 + 8) : t1) * 32;
  return *reinterpret_cast<const uint32_t*>(s + ro + t0 * 4 + ((r >> 1) & 1) * 16);
}
__device__ __forceinline__ uint32_t fb_fp4(const uint8_t* s, int t0, int t1, int r) {
  return *reinterpret_cast<const uint32_t*>(s + t1 * 32 + t0 * 4 + r * 16);
}
__device__ __forceinline__ uint32_t fsa_fp4(const uint8_t* p, int u) {
  return *reinterpret_cast<const uint32_t*>(p + u * 4);
}

template <int COLS, int KG, int STAGES>
__global__ void fp4_cksplit_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ SFA,
    const uint8_t* __restrict__ SFB,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ D,
    float alpha,
    int M,
    int N,
    int K) {
  constexpr int CT = COLS / 8;
  constexpr int WARPS = CT * KG;
  __shared__ uint8_t sA[KG][STAGES][kCkMpad * 32];
  __shared__ uint8_t sSFA[KG][STAGES][kCkMpad * 4];
  __shared__ uint8_t sB[WARPS][STAGES][8 * 32];
  __shared__ uint8_t sSFB[WARPS][STAGES][8 * 4];
  __shared__ float s_red[KG][kCkMpad][COLS];

  pdl_wait();

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ct = warp % CT;
  const int kg = warp / CT;
  const int my_n = blockIdx.x * COLS + ct * 8;

  const int t0 = lane & 3;
  const int t1 = lane >> 2;
  const int sau = (lane & 1) * 8 + (lane >> 2);
  const int sbu = lane >> 2;

  const int KI = K / 64;
  const int KIw = KI / KG;
  const int kt0 = kg * KIw;
  const int KH = K / 2;
  const int ncs = (K / 16 + 3) / 4;
  const int MT = (M + 15) >> 4;

  for (int i = tid; i < KG * STAGES * (kCkMpad - M); i += blockDim.x) {
    int rem = i;
    int row = M + rem % (kCkMpad - M);
    rem /= (kCkMpad - M);
    int st = rem % STAGES;
    int g = rem / STAGES;
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    reinterpret_cast<uint4*>(sA[g][st] + row * 32)[0] = z;
    reinterpret_cast<uint4*>(sA[g][st] + row * 32)[1] = z;
    *reinterpret_cast<uint32_t*>(sSFA[g][st] + row * 4) = 0u;
  }

  const int base = kg * (CT * 32);
  const int local = tid - base;
  const int nthr = CT * 32;

  auto ld = [&](int st, int kt) {
    const int bo = kt * 32;
    for (int i = local; i < M * 2; i += nthr) {
      int row = i >> 1;
      int half = i & 1;
      cp_async16(sA[kg][st] + row * 32 + half * 16, A + static_cast<size_t>(row) * KH + bo + half * 16);
    }
    for (int r = local; r < M; r += nthr) {
      int off = kt * 512 + (r & 31) * 16 + ((r >> 5) & 3) * 4;
      cp_async4(sSFA[kg][st] + r * 4, SFA + off);
    }
    if (lane < 16) {
      int col = lane >> 1;
      int half = lane & 1;
      cp_async16(sB[warp][st] + col * 32 + half * 16, B + static_cast<size_t>(my_n + col) * KH + bo + half * 16);
    }
    if (lane < 8) {
      int col = my_n + lane;
      int rb = col >> 7;
      int ri = col & 127;
      int si = rb * ncs + kt;
      int ib = (ri & 31) * 16 + ((ri >> 5) & 3) * 4;
      cp_async4(sSFB[warp][st] + lane * 4, SFB + static_cast<size_t>(si) * 512 + ib);
    }
  };

  float c[3][4] = {};

#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < KIw) ld(st, kt0 + st);
    cp_commit();
  }
  for (int j = 0; j < KIw; ++j) {
    int cb = j % STAGES;
    cp_wait<STAGES - 2>();
    __syncthreads();
    int nxt = j + STAGES - 1;
    if (nxt < KIw) {
      ld(nxt % STAGES, kt0 + nxt);
      cp_commit();
    }
    uint32_t b0 = fb_fp4(sB[warp][cb], t0, t1, 0);
    uint32_t b1 = fb_fp4(sB[warp][cb], t0, t1, 1);
    uint32_t sfb = fsa_fp4(sSFB[warp][cb], sbu);
#pragma unroll
    for (int mt = 0; mt < 3; ++mt) {
      if (mt >= MT) break;
      const uint8_t* a = sA[kg][cb] + mt * 16 * 32;
      uint32_t a0 = fa_fp4(a, t0, t1, 0), a1 = fa_fp4(a, t0, t1, 1);
      uint32_t a2 = fa_fp4(a, t0, t1, 2), a3 = fa_fp4(a, t0, t1, 3);
      uint32_t sfa = fsa_fp4(sSFA[kg][cb] + mt * 16 * 4, sau);
      mma_nvf4(c[mt], a0, a1, a2, a3, b0, b1, sfa, sfb);
    }
  }

  const int q = lane >> 2;
  const int r = lane & 3;
  const int c0 = ct * 8 + r * 2;
#pragma unroll
  for (int mt = 0; mt < 3; ++mt) {
    if (mt >= MT) break;
    int row0 = mt * 16 + q;
    int row1 = row0 + 8;
    s_red[kg][row0][c0] = c[mt][0];
    s_red[kg][row0][c0 + 1] = c[mt][1];
    s_red[kg][row1][c0] = c[mt][2];
    s_red[kg][row1][c0 + 1] = c[mt][3];
  }
  __syncthreads();

  if (warp == 0) {
    for (int idx = lane; idx < M * COLS; idx += 32) {
      int row = idx / COLS;
      int col = idx % COLS;
      float acc = 0.0f;
#pragma unroll
      for (int g = 0; g < KG; ++g) acc += s_red[g][row][col];
      int gcol = blockIdx.x * COLS + col;
      if (gcol < N) {
        float v = acc * alpha;
        if (bias != nullptr) v += __bfloat162float(bias[gcol]);
        if (residual != nullptr) v += __bfloat162float(residual[static_cast<size_t>(row) * N + gcol]);
        D[static_cast<size_t>(row) * N + gcol] = __float2bfloat16_rn(v);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

template <int STAGES, int WARPS>
__global__ void fp4_warpsplit_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ SFA,
    const uint8_t* __restrict__ SFB,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ D,
    float alpha,
    int N,
    int K) {
  __shared__ uint8_t sA[WARPS][STAGES][16 * 32];
  __shared__ uint8_t sSFA[WARPS][STAGES][16 * 4];
  __shared__ uint8_t sB[WARPS][STAGES][8 * 32];
  __shared__ uint8_t sSFB[WARPS][STAGES][8 * 4];
  __shared__ float s_red[WARPS][8];

  pdl_wait();

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int my_n = blockIdx.x * 8;
  const int KI = K / 64;
  const int KIw = KI / WARPS;
  const int kt0 = warp * KIw;
  const int KH = K / 2;
  const int ncs = (K / 16 + 3) / 4;
  const int t0 = lane & 3;
  const int t1 = lane >> 2;
  const int sau = (lane & 1) * 8 + (lane >> 2);
  const int sbu = lane >> 2;
  float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  uint8_t (*mA)[16 * 32] = sA[warp];
  uint8_t (*mSFA)[16 * 4] = sSFA[warp];
  uint8_t (*mB)[8 * 32] = sB[warp];
  uint8_t (*mSFB)[8 * 4] = sSFB[warp];

  if (lane >= 1 && lane < 16) {
#pragma unroll
    for (int st = 0; st < STAGES; ++st) {
      int4* av = reinterpret_cast<int4*>(mA[st]);
      int4 z{0, 0, 0, 0};
      av[lane * 2] = z;
      av[lane * 2 + 1] = z;
    }
    if (lane < 4) {
      for (int st = 0; st < STAGES; ++st) {
        for (int i = 4 + lane; i < 64; i += 4) mSFA[st][i] = 0;
      }
    }
  }
  auto ld = [&](int bf, int kt) {
    const int bo = kt * 32;
    if (lane < 8) cp_async4(mA[bf] + lane * 4, A + bo + lane * 4);
    if (lane == 0) cp_async4(mSFA[bf], SFA + kt * 512);
    for (int cc = 0; cc < 2; ++cc) {
      int ch = lane + cc * 32;
      int col = ch >> 3;
      int off = ch & 7;
      cp_async4(mB[bf] + ch * 4, B + static_cast<size_t>(my_n + col) * KH + bo + off * 4);
    }
    if (lane < 8) {
      int col = my_n + lane;
      int rb = col >> 7;
      int ri = col & 127;
      int si = rb * ncs + kt;
      int ib = (ri & 31) * 16 + ((ri >> 5) & 3) * 4;
      cp_async4(mSFB[bf] + lane * 4, SFB + static_cast<size_t>(si) * 512 + ib);
    }
  };
#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < KIw) ld(st, kt0 + st);
    cp_commit();
  }
  for (int j = 0; j < KIw; ++j) {
    int cb = j % STAGES;
    int jp = j + STAGES - 1;
    if (jp < KIw) ld(jp % STAGES, kt0 + jp);
    cp_commit();
    cp_wait<STAGES - 1>();
    __syncwarp();
    uint32_t a0 = fa_fp4(mA[cb], t0, t1, 0), a1 = fa_fp4(mA[cb], t0, t1, 1);
    uint32_t a2 = fa_fp4(mA[cb], t0, t1, 2), a3 = fa_fp4(mA[cb], t0, t1, 3);
    uint32_t b0 = fb_fp4(mB[cb], t0, t1, 0), b1 = fb_fp4(mB[cb], t0, t1, 1);
    uint32_t sfa = fsa_fp4(mSFA[cb], sau), sfb = fsa_fp4(mSFB[cb], sbu);
    mma_nvf4(c, a0, a1, a2, a3, b0, b1, sfa, sfb);
  }
  const int q = lane >> 2;
  const int r = lane & 3;
  if (q == 0) {
    s_red[warp][r * 2] = c[0];
    s_red[warp][r * 2 + 1] = c[1];
  }
  __syncthreads();
  if (warp == 0 && lane < 8) {
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) acc += s_red[w][lane];
    const int col = my_n + lane;
    if (col < N) {
      float v = acc * alpha;
      if (bias != nullptr) v += __bfloat162float(bias[col]);
      if (residual != nullptr) v += __bfloat162float(residual[col]);
      D[col] = __float2bfloat16_rn(v);
    }
  }
  __syncthreads();
  pdl_trigger();
}

// 96x128 double-buffered NVFP4 W4A4 MMA kernel (supports linear or 128x4 swizzled SF)
template <int ROWS, int BN>
__global__ void __launch_bounds__(256, 2) nvfp4_w4a4_tiled_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ SFA,
    const uint8_t* __restrict__ SFB,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ D,
    int M,
    int N,
    int K,
    float alpha,
    int sf_layout) {
  constexpr int NW = 8;
  constexpr int THREADS = NW * 32;
  constexpr int MT = ROWS / 16;
  constexpr int NT = BN / 8;
  constexpr int NTW = NT / NW;
  constexpr int ASTR = 64 + 16;  // 128 K elements = 64 bytes + pad
  constexpr int BSTR = 64 + 16;
  constexpr int SSTR = 8 + 4;    // 8 SF bytes (128 K / 16) + pad

  __shared__ __align__(16) uint8_t sA[2][ROWS * ASTR];
  __shared__ __align__(16) uint8_t sB[2][BN * BSTR];
  __shared__ __align__(16) uint8_t sSA[2][ROWS * SSTR];
  __shared__ __align__(16) uint8_t sSB[2][BN * SSTR];

  pdl_wait();

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int t0 = lane & 3;
  const int t1 = lane >> 2;
  const int sau = (lane & 1) * 8 + (lane >> 2);
  const int sbu = lane >> 2;

  const int n0 = blockIdx.x * BN;
  const int m0 = blockIdx.y * ROWS;
  const int num_k_blks = K >> 4;
  const int k_half = K >> 1;
  const int kch = K / 128;

  auto stage = [&](int c, int buf) {
    uint8_t* Ab = sA[buf];
    uint8_t* Bb = sB[buf];
    uint8_t* SAb = sSA[buf];
    uint8_t* SBb = sSB[buf];

    for (int cid = tid; cid < ROWS * 4; cid += THREADS) {
      const int row = cid >> 2;
      const int part = cid & 3;
      const int gr = m0 + row;
      const bool ok = (gr < M);
      cp_async16(Ab + row * ASTR + part * 16,
                 A + static_cast<size_t>(ok ? gr : 0) * k_half + c * 64 + part * 16, ok);
    }
    for (int cid = tid; cid < BN * 4; cid += THREADS) {
      const int col = cid >> 2;
      const int part = cid & 3;
      const int gc = n0 + col;
      const bool ok = (gc < N);
      cp_async16(Bb + col * BSTR + part * 16,
                 B + static_cast<size_t>(ok ? gc : 0) * k_half + c * 64 + part * 16, ok);
    }
    for (int q = tid; q < ROWS * 8; q += THREADS) {
      const int row = q >> 3;
      const int s = q & 7;
      const int gr = m0 + row;
      SAb[row * SSTR + s] = (gr < M) ? read_sf_any(SFA, gr, 8 * c + s, num_k_blks, sf_layout) : 0;
    }
    for (int q = tid; q < BN * 8; q += THREADS) {
      const int col = q >> 3;
      const int s = q & 7;
      const int gc = n0 + col;
      SBb[col * SSTR + s] = (gc < N) ? read_sf_any(SFB, gc, 8 * c + s, num_k_blks, sf_layout) : 0;
    }
  };

  stage(0, 0);
  cp_commit();

  float acc[MT][NTW][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int t = 0; t < NTW; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[mt][t][i] = 0.0f;

  for (int c = 0; c < kch; ++c) {
    const int cur = c & 1;
    const int nxt = cur ^ 1;
    if (c + 1 < kch) {
      stage(c + 1, nxt);
      cp_commit();
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();

    const uint8_t* Ab = sA[cur];
    const uint8_t* Bb = sB[cur];
    const uint8_t* SAb = sSA[cur];
    const uint8_t* SBb = sSB[cur];

#pragma unroll
    for (int s = 0; s < 2; ++s) {
      uint32_t b0[NTW], b1[NTW], sfb[NTW];
#pragma unroll
      for (int t = 0; t < NTW; ++t) {
        const int lc = (warp * NTW + t) * 8 + t1;
        const uint8_t* rb = Bb + lc * BSTR + s * 32 + t0 * 4;
        b0[t] = *reinterpret_cast<const uint32_t*>(rb);
        b1[t] = *reinterpret_cast<const uint32_t*>(rb + 16);
        sfb[t] = *reinterpret_cast<const uint32_t*>(SBb + ((warp * NTW + t) * 8 + sbu) * SSTR + s * 4);
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint8_t* ra = Ab + (mt * 16 + t1) * ASTR + s * 32 + t0 * 4;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(ra);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(ra + 8 * ASTR);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(ra + 16);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(ra + 8 * ASTR + 16);
        const uint32_t sfa = *reinterpret_cast<const uint32_t*>(SAb + (mt * 16 + sau) * SSTR + s * 4);
#pragma unroll
        for (int t = 0; t < NTW; ++t) {
          mma_nvf4(acc[mt][t], a0, a1, a2, a3, b0[t], b1[t], sfa, sfb[t]);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int t = 0; t < NTW; ++t) {
      const int col = n0 + (warp * NTW + t) * 8 + 2 * t0;
      if (col >= N) continue;
      float bv0 = 0.0f, bv1 = 0.0f;
      if (bias != nullptr) {
        const float2 bv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + col));
        bv0 = bv.x; bv1 = bv.y;
      }
      const int row0 = m0 + mt * 16 + t1;
      const int row1 = row0 + 8;
      if (row0 < M) {
        float v0 = acc[mt][t][0] * alpha + bv0;
        float v1 = acc[mt][t][1] * alpha + bv1;
        if (residual != nullptr) {
          const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(row0) * N + col));
          v0 += rv.x; v1 += rv.y;
        }
        *reinterpret_cast<uint32_t*>(D + static_cast<size_t>(row0) * N + col) = pack_bf16x2(v0, v1);
      }
      if (row1 < M) {
        float v0 = acc[mt][t][2] * alpha + bv0;
        float v1 = acc[mt][t][3] * alpha + bv1;
        if (residual != nullptr) {
          const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(row1) * N + col));
          v0 += rv.x; v1 += rv.y;
        }
        *reinterpret_cast<uint32_t*>(D + static_cast<size_t>(row1) * N + col) = pack_bf16x2(v0, v1);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

// ============================================================================
// 4. MXFP8 (W8A8, 1x32 UE8M0) & FP8 (W8A8) Tiled MMA Kernels (64x128 / 128x128)
// ============================================================================

template <int BM, int BN, bool USE_MX_SCALE>
__global__ void __launch_bounds__(256, 2) fp8_mxfp8_tiled_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ SFA,
    const uint8_t* __restrict__ SFB,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ D,
    int M,
    int N,
    int K,
    float alpha,
    int sf_layout) {
  constexpr int NW = 8;
  constexpr int WM = 2;
  constexpr int WN = 4;
  constexpr int ROW_WARP = BM / WM;
  constexpr int COL_WARP = BN / WN;
  constexpr int MT = ROW_WARP / 16;
  constexpr int NT = COL_WARP / 8;
  constexpr int BK = 64;
  constexpr int ASTR = BK + 16;
  constexpr int BSTR = BK + 16;
  constexpr int SSTR = 2 + 2;

  __shared__ __align__(16) uint8_t sA[2][BM * ASTR];
  __shared__ __align__(16) uint8_t sB[2][BN * BSTR];
  __shared__ __align__(16) uint8_t sSA[2][BM * SSTR];
  __shared__ __align__(16) uint8_t sSB[2][BN * SSTR];

  pdl_wait();

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp / WN;
  const int wn = warp % WN;
  const int t0 = lane & 3;
  const int t1 = lane >> 2;
  const int sau = (lane & 1) * 8 + (lane >> 2);
  const int sbu = lane >> 2;

  const int m0 = blockIdx.y * BM;
  const int n0 = blockIdx.x * BN;
  const int kch = K / BK;
  const int num_k_blks = K >> 5;

  auto stage = [&](int c, int buf) {
    uint8_t* Ab = sA[buf];
    uint8_t* Bb = sB[buf];
    for (int cid = tid; cid < BM * 4; cid += NW * 32) {
      const int row = cid >> 2;
      const int part = cid & 3;
      const int gr = m0 + row;
      const bool ok = (gr < M);
      cp_async16(Ab + row * ASTR + part * 16,
                 A + static_cast<size_t>(ok ? gr : 0) * K + c * BK + part * 16, ok);
    }
    for (int cid = tid; cid < BN * 4; cid += NW * 32) {
      const int col = cid >> 2;
      const int part = cid & 3;
      const int gc = n0 + col;
      const bool ok = (gc < N);
      cp_async16(Bb + col * BSTR + part * 16,
                 B + static_cast<size_t>(ok ? gc : 0) * K + c * BK + part * 16, ok);
    }
    if constexpr (USE_MX_SCALE) {
      uint8_t* SAb = sSA[buf];
      uint8_t* SBb = sSB[buf];
      for (int q = tid; q < BM * 2; q += NW * 32) {
        const int row = q >> 1;
        const int s = q & 1;
        const int gr = m0 + row;
        SAb[row * SSTR + s] = (gr < M) ? read_sf_any(SFA, gr, 2 * c + s, num_k_blks, sf_layout) : 127;
      }
      for (int q = tid; q < BN * 2; q += NW * 32) {
        const int col = q >> 1;
        const int s = q & 1;
        const int gc = n0 + col;
        SBb[col * SSTR + s] = (gc < N) ? read_sf_any(SFB, gc, 2 * c + s, num_k_blks, sf_layout) : 127;
      }
    }
  };

  stage(0, 0);
  cp_commit();

  float acc[MT][NT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;

  for (int c = 0; c < kch; ++c) {
    const int cur = c & 1;
    const int nxt = cur ^ 1;
    if (c + 1 < kch) {
      stage(c + 1, nxt);
      cp_commit();
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncthreads();

    const uint8_t* Ab = sA[cur];
    const uint8_t* Bb = sB[cur];
    const uint8_t* SAb = sSA[cur];
    const uint8_t* SBb = sSB[cur];

#pragma unroll
    for (int s = 0; s < 2; ++s) {
      uint32_t b0[NT], b1[NT];
      uint8_t sfb[NT];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int lc = wn * COL_WARP + nt * 8 + t1;
        const uint8_t* rb = Bb + lc * BSTR + s * 32 + t0 * 4;
        b0[nt] = *reinterpret_cast<const uint32_t*>(rb);
        b1[nt] = *reinterpret_cast<const uint32_t*>(rb + 16);
        if constexpr (USE_MX_SCALE) {
          sfb[nt] = SBb[(wn * COL_WARP + nt * 8 + sbu) * SSTR + s];
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int lr = wm * ROW_WARP + mt * 16;
        const uint8_t* ra = Ab + (lr + t1) * ASTR + s * 32 + t0 * 4;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(ra);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(ra + 8 * ASTR);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(ra + 16);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(ra + 8 * ASTR + 16);
        uint8_t sfa = 127;
        if constexpr (USE_MX_SCALE) {
          sfa = SAb[(lr + sau) * SSTR + s];
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if constexpr (USE_MX_SCALE) {
            mma_mxfp8_ue8m0(acc[mt][nt], a0, a1, a2, a3, b0[nt], b1[nt], sfa, sfb[nt]);
          } else {
            mma_e4m3(acc[mt][nt], a0, a1, a2, a3, b0[nt], b1[nt]);
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int col = n0 + wn * COL_WARP + nt * 8 + 2 * t0;
      if (col >= N) continue;
      float bv0 = 0.0f, bv1 = 0.0f;
      if (bias != nullptr) {
        const float2 bv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + col));
        bv0 = bv.x; bv1 = bv.y;
      }
      const int row0 = m0 + wm * ROW_WARP + mt * 16 + t1;
      const int row1 = row0 + 8;
      if (row0 < M) {
        float v0 = acc[mt][nt][0] * alpha + bv0;
        float v1 = acc[mt][nt][1] * alpha + bv1;
        if (residual != nullptr) {
          const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(row0) * N + col));
          v0 += rv.x; v1 += rv.y;
        }
        *reinterpret_cast<uint32_t*>(D + static_cast<size_t>(row0) * N + col) = pack_bf16x2(v0, v1);
      }
      if (row1 < M) {
        float v0 = acc[mt][nt][2] * alpha + bv0;
        float v1 = acc[mt][nt][3] * alpha + bv1;
        if (residual != nullptr) {
          const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(row1) * N + col));
          v0 += rv.x; v1 += rv.y;
        }
        *reinterpret_cast<uint32_t*>(D + static_cast<size_t>(row1) * N + col) = pack_bf16x2(v0, v1);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

// General W4A4 NVFP4 fallback for unaligned K or M
__global__ void __launch_bounds__(256) nvfp4_w4a4_fallback_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ SFA,
    const uint8_t* __restrict__ SFB,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ D,
    int M, int N, int K, float alpha, int sf_layout) {
  pdl_wait();
  const int col = blockIdx.x * 16 + (threadIdx.x & 15);
  const int row = blockIdx.y * 16 + (threadIdx.x >> 4);
  if (row < M && col < N) {
    const int num_k_blks = (K + 15) / 16;
    const int kh = (K + 1) / 2;
    const uint8_t* ar = A + static_cast<size_t>(row) * kh;
    const uint8_t* br = B + static_cast<size_t>(col) * kh;
    float acc = 0.0f;
    for (int blk = 0; blk < num_k_blks; ++blk) {
      const float sa = decode_ue4m3(read_sf_any(SFA, row, blk, num_k_blks, sf_layout));
      const float sb = decode_ue4m3(read_sf_any(SFB, col, blk, num_k_blks, sf_layout));
      float sub = 0.0f;
      for (int i = 0; i < 16; i += 2) {
        const int k = blk * 16 + i;
        if (k < K) {
          const uint8_t ba = ar[k >> 1];
          const uint8_t bb = br[k >> 1];
          sub = fmaf(decode_e2m1_f32(ba & 0xFu), decode_e2m1_f32(bb & 0xFu), sub);
          if (k + 1 < K) {
            sub = fmaf(decode_e2m1_f32(ba >> 4), decode_e2m1_f32(bb >> 4), sub);
          }
        }
      }
      acc = fmaf(sub, sa * sb, acc);
    }
    float v = acc * alpha;
    if (bias != nullptr) v += __bfloat162float(bias[col]);
    if (residual != nullptr) v += __bfloat162float(residual[static_cast<size_t>(row) * N + col]);
    D[static_cast<size_t>(row) * N + col] = __float2bfloat16_rn(v);
  }
  __syncthreads();
  pdl_trigger();
}

// General FP8/MXFP8 fallback for unaligned K or N
__global__ void __launch_bounds__(256) fp8_mxfp8_fallback_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ SFA,
    const uint8_t* __restrict__ SFB,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ D,
    int M, int N, int K, float alpha, int sf_layout, bool use_mx) {
  pdl_wait();
  const int col = blockIdx.x * 16 + (threadIdx.x & 15);
  const int row = blockIdx.y * 16 + (threadIdx.x >> 4);
  if (row < M && col < N) {
    const int num_k_blks = (K + 31) / 32;
    const uint8_t* ar = A + static_cast<size_t>(row) * K;
    const uint8_t* br = B + static_cast<size_t>(col) * K;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
      const float fa = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&ar[k]));
      const float fb = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&br[k]));
      float sc = 1.0f;
      if (use_mx && SFA != nullptr && SFB != nullptr) {
        sc = decode_e8m0(read_sf_any(SFA, row, k >> 5, num_k_blks, sf_layout)) *
             decode_e8m0(read_sf_any(SFB, col, k >> 5, num_k_blks, sf_layout));
      }
      acc = fmaf(fa * fb, sc, acc);
    }
    float v = acc * alpha;
    if (bias != nullptr) v += __bfloat162float(bias[col]);
    if (residual != nullptr) v += __bfloat162float(residual[static_cast<size_t>(row) * N + col]);
    D[static_cast<size_t>(row) * N + col] = __float2bfloat16_rn(v);
  }
  __syncthreads();
  pdl_trigger();
}

// ============================================================================
// Launchers & Wave-Balanced Dispatchers
// ============================================================================

void pick_skinny_cfg(
    int64_t M, int64_t N, int64_t K, int sm_count,
    const int (*cfgs)[2], int num_cfgs, int* out_bn, int* out_kc,
    int max_kc = 512, bool prefer_cluster = true) {
  const int row_tile = (M <= 16) ? 16 : ((M <= 32) ? 32 : ((M <= 48) ? 48 : 64));
  const int m_slices = static_cast<int>((M + row_tile - 1) / row_tile);
  int best_bn = 0;
  int best_kc = 0;
  double best_score = -1.0;

  for (int i = 0; i < num_cfgs; ++i) {
    const int bn = cfgs[i][0];
    const int kc = cfgs[i][1];
    if (kc > max_kc) continue;
    if ((N % bn) != 0 || (K % kc) != 0) continue;
    const int splits = static_cast<int>(K / kc);
    const size_t p_bytes = static_cast<size_t>(splits) * M * N * sizeof(float);
    if ((!prefer_cluster || splits > 8) && p_bytes > kPartialsWsBytes) continue;

    const int ctas = static_cast<int>(N / bn) * splits * m_slices;
    const int waves = (ctas + sm_count - 1) / sm_count;
    const double wave_occ = static_cast<double>(ctas) / static_cast<double>(waves * sm_count);
    // Strongly prefer 1-kernel execution (splits==1 direct or Cluster DSMEM S<=8 for M<=16, S<=4 for M>16)
    // and KC=512 (low register pressure vs KC=1024, half the split-K reduction vs KC=256).
    const int cl_max = (M <= 48) ? 8 : 4;
    double score = wave_occ * 100.0;
    if (ctas >= sm_count) score += 20.0;
    if (prefer_cluster) {
      if (splits == 1) score += 45.0;
      else if (splits >= 2 && splits <= cl_max) score += 35.0;
    }
    if (kc == 512) score += 8.0;
    if (bn >= 64 && ctas >= sm_count) score += 1.5;
    score -= 6.0 * static_cast<double>(splits);
    if (score > best_score) {
      best_score = score;
      best_bn = bn;
      best_kc = kc;
    }
  }
  *out_bn = best_bn;
  *out_kc = best_kc;
}

template <int BN, int KC>
cudaError_t launch_w4a16_skinny_impl(
    const __nv_bfloat16* A, const uint8_t* W, const uint8_t* sf,
    const __nv_bfloat16* bias, const __nv_bfloat16* residual,
    __nv_bfloat16* out, int M, int N, int K, float alpha, int sf_layout,
    int epilogue, int enable_pdl, cudaStream_t stream) {
  const int splits = K / KC;
  const int row_tile = (M <= 16) ? 16 : ((M <= 32) ? 32 : ((M <= 48) ? 48 : 64));
  const int m_slices = (M + row_tile - 1) / row_tile;
  const dim3 grid(N / BN, splits, m_slices);
  const dim3 block(128);
  if (splits == 1) {
#define LAUNCH_W4_D(R_C)                                                                               \
    do {                                                                                                \
      const size_t sm = skinny_smem_bytes(R_C, BN, KC, 0);                                              \
      return launch_skinny_smem(                                                                        \
          w4a16_skinny_kernel<R_C, BN, KC, 0>, grid, block, sm, stream, enable_pdl,                     \
          A, W, sf, bias, residual, nullptr, out, alpha, sf_layout, M, N, K, epilogue);                 \
    } while (0)
    if (row_tile == 16) LAUNCH_W4_D(16);
    if constexpr (KC <= 512 || KC == 1024) {
      if (row_tile == 48) LAUNCH_W4_D(48);
    }
    if constexpr (KC <= 512) {
      if (row_tile == 32) LAUNCH_W4_D(32);
      if (row_tile == 64) LAUNCH_W4_D(64);
    }
#undef LAUNCH_W4_D
    return cudaErrorInvalidValue;
  }
  const int w4_cl_max = (row_tile <= 48) ? 8 : 4;
  if (splits >= 2 && splits <= w4_cl_max) {
#define LAUNCH_W4_CL(S_CONST)                                                                           \
    do {                                                                                                \
      if (row_tile == 16) {                                                                             \
        const size_t sm = skinny_smem_bytes(16, BN, KC, 2);                                             \
        return launch_skinny_smem(                                                                      \
            w4a16_skinny_cluster_kernel<16, BN, KC, S_CONST>, grid, block, sm, stream, enable_pdl,      \
            A, W, sf, bias, residual, nullptr, out, alpha, sf_layout, M, N, K, epilogue);               \
      }                                                                                                 \
      if constexpr (KC <= 512 || KC == 1024) {                                                          \
        if (row_tile == 48) {                                                                           \
          const size_t sm = skinny_smem_bytes(48, BN, KC, 2);                                           \
          return launch_skinny_smem(                                                                    \
              w4a16_skinny_cluster_kernel<48, BN, KC, S_CONST>, grid, block, sm, stream, enable_pdl,    \
              A, W, sf, bias, residual, nullptr, out, alpha, sf_layout, M, N, K, epilogue);             \
        }                                                                                               \
      }                                                                                                 \
      if constexpr (KC <= 512) {                                                                        \
        if (row_tile == 32) {                                                                           \
          const size_t sm = skinny_smem_bytes(32, BN, KC, 2);                                           \
          return launch_skinny_smem(                                                                    \
              w4a16_skinny_cluster_kernel<32, BN, KC, S_CONST>, grid, block, sm, stream, enable_pdl,    \
              A, W, sf, bias, residual, nullptr, out, alpha, sf_layout, M, N, K, epilogue);             \
        }                                                                                               \
        if (row_tile == 64) {                                                                           \
          const size_t sm = skinny_smem_bytes(64, BN, KC, 2);                                           \
          return launch_skinny_smem(                                                                    \
              w4a16_skinny_cluster_kernel<64, BN, KC, S_CONST>, grid, block, sm, stream, enable_pdl,    \
              A, W, sf, bias, residual, nullptr, out, alpha, sf_layout, M, N, K, epilogue);             \
        }                                                                                               \
      }                                                                                                 \
      return cudaErrorInvalidValue;                                                                     \
    } while (0)
    switch (splits) {
      case 2: LAUNCH_W4_CL(2);
      case 3: LAUNCH_W4_CL(3);
      case 4: LAUNCH_W4_CL(4);
      case 5: LAUNCH_W4_CL(5);
      case 6: LAUNCH_W4_CL(6);
      case 7: LAUNCH_W4_CL(7);
      case 8: LAUNCH_W4_CL(8);
      default: break;
    }
#undef LAUNCH_W4_CL
  }
  if (!ensure_ws_ready(stream)) return cudaErrorMemoryAllocation;
  float* partials = ws_state().partials;
  cudaError_t err = cudaErrorInvalidValue;
#define LAUNCH_W4_P(R_C)                                                                               \
  err = launch_skinny_smem(                                                                             \
      w4a16_skinny_kernel<R_C, BN, KC, 1>, grid, block, skinny_smem_bytes(R_C, BN, KC, 1),              \
      stream, enable_pdl, A, W, sf, nullptr, nullptr, partials, nullptr, alpha, sf_layout,              \
      M, N, K, epilogue)
  if (row_tile == 16) {
    LAUNCH_W4_P(16);
  } else if (row_tile == 48) {
    if constexpr (KC <= 512 || KC == 1024) {
      LAUNCH_W4_P(48);
    }
  } else if constexpr (KC <= 512) {
    if (row_tile == 32) LAUNCH_W4_P(32);
    else if (row_tile == 64) LAUNCH_W4_P(64);
  }
#undef LAUNCH_W4_P
  if (err != cudaSuccess) return err;
  const size_t pairs = (static_cast<size_t>(M) * N) >> 1;
  const int r_blocks = static_cast<int>(std::min<size_t>((pairs + 255) / 256, 4096));
  return launch_with_pdl(
      reduce_partials_bf16_epilogue_kernel, dim3(r_blocks), dim3(256), 0, stream, enable_pdl,
      partials, bias, residual, out, splits, M, N, alpha, epilogue);
}

template <int BN, int KC, int W_FMT>
cudaError_t launch_w8a16_skinny_impl(
    const __nv_bfloat16* A, const uint8_t* W, const void* scale_or_sfb,
    const __nv_bfloat16* bias, const __nv_bfloat16* residual,
    __nv_bfloat16* out, int M, int N, int K, float alpha, int sf_layout,
    int epilogue, int enable_pdl, cudaStream_t stream) {
  const int splits = K / KC;
  const int row_tile = (M <= 16) ? 16 : ((M <= 32) ? 32 : ((M <= 48) ? 48 : 64));
  const int m_slices = (M + row_tile - 1) / row_tile;
  const dim3 grid(N / BN, splits, m_slices);
  const dim3 block(128);
  if (splits == 1) {
#define LAUNCH_W8_D(R_C)                                                                               \
    do {                                                                                                \
      const size_t sm = skinny_smem_bytes(R_C, BN, KC, 0);                                              \
      return launch_skinny_smem(                                                                        \
          w8a16_skinny_kernel<R_C, BN, KC, W_FMT, 0>, grid, block, sm, stream, enable_pdl,              \
          A, W, scale_or_sfb, bias, residual, nullptr, out, alpha, sf_layout, M, N, K, epilogue);       \
    } while (0)
    if (row_tile == 16) LAUNCH_W8_D(16);
    if constexpr (KC <= 512 || KC == 1024) {
      if (row_tile == 48) {
        constexpr int kSub48 = (KC >= 512) ? 256 : KC;
        const size_t sm = skinny_smem_bytes(48, BN, KC, 0, kSub48);
        return launch_skinny_smem(
            w8a16_skinny_kernel<48, BN, KC, W_FMT, 0, kSub48>, grid, block, sm, stream, enable_pdl,
            A, W, scale_or_sfb, bias, residual, nullptr, out, alpha, sf_layout, M, N, K, epilogue);
      }
    }
    if constexpr (KC <= 512) {
      if (row_tile == 32) LAUNCH_W8_D(32);
      if (row_tile == 64) LAUNCH_W8_D(64);
    }
#undef LAUNCH_W8_D
    return cudaErrorInvalidValue;
  }
  const int w8_cl_max = (row_tile <= 48) ? 8 : 4;
  const bool w8_blk_fmt = (W_FMT == LASER_W8_FMT_MXFP8 ||
                           W_FMT == LASER_W8_FMT_INT8_B32 ||
                           W_FMT == LASER_W8_FMT_INT8_B32_E8M0);
  const bool w8_cl_ok = w8_blk_fmt
      ? (splits >= 2 && splits <= w8_cl_max)
      : (splits == 2 || splits == 4 || (row_tile <= 48 && splits == 8));
  if (w8_cl_ok) {
#define LAUNCH_W8_CL(S_CONST)                                                                           \
    do {                                                                                                \
      if (row_tile == 16) {                                                                             \
        const size_t sm = skinny_smem_bytes(16, BN, KC, 2);                                             \
        return launch_skinny_smem(                                                                      \
            w8a16_skinny_cluster_kernel<16, BN, KC, W_FMT, S_CONST>, grid, block, sm, stream, enable_pdl,\
            A, W, scale_or_sfb, bias, residual, nullptr, out, alpha, sf_layout, M, N, K, epilogue);     \
      }                                                                                                 \
      if constexpr (KC <= 512 || KC == 1024) {                                                          \
        if (row_tile == 48) {                                                                           \
          constexpr int kSub48 = (KC >= 512) ? 256 : KC;                                                \
          const size_t sm = skinny_smem_bytes(48, BN, KC, 2, kSub48);                                   \
          return launch_skinny_smem(                                                                    \
              w8a16_skinny_cluster_kernel<48, BN, KC, W_FMT, S_CONST, kSub48>, grid, block, sm, stream, \
              enable_pdl, A, W, scale_or_sfb, bias, residual, nullptr, out, alpha, sf_layout,           \
              M, N, K, epilogue);                                                                       \
        }                                                                                               \
      }                                                                                                 \
      if constexpr (KC <= 512) {                                                                        \
        if (row_tile == 32) {                                                                           \
          const size_t sm = skinny_smem_bytes(32, BN, KC, 2);                                           \
          return launch_skinny_smem(                                                                    \
              w8a16_skinny_cluster_kernel<32, BN, KC, W_FMT, S_CONST>, grid, block, sm, stream, enable_pdl,\
              A, W, scale_or_sfb, bias, residual, nullptr, out, alpha, sf_layout, M, N, K, epilogue);   \
        }                                                                                               \
        if (row_tile == 64) {                                                                           \
          const size_t sm = skinny_smem_bytes(64, BN, KC, 2);                                           \
          return launch_skinny_smem(                                                                    \
              w8a16_skinny_cluster_kernel<64, BN, KC, W_FMT, S_CONST>, grid, block, sm, stream, enable_pdl,\
              A, W, scale_or_sfb, bias, residual, nullptr, out, alpha, sf_layout, M, N, K, epilogue);   \
        }                                                                                               \
      }                                                                                                 \
      return cudaErrorInvalidValue;                                                                     \
    } while (0)
    if constexpr (W_FMT == LASER_W8_FMT_MXFP8 || W_FMT == LASER_W8_FMT_INT8_B32 ||
                  W_FMT == LASER_W8_FMT_INT8_B32_E8M0) {
      switch (splits) {
        case 2: LAUNCH_W8_CL(2);
        case 3: LAUNCH_W8_CL(3);
        case 4: LAUNCH_W8_CL(4);
        case 5: LAUNCH_W8_CL(5);
        case 6: LAUNCH_W8_CL(6);
        case 7: LAUNCH_W8_CL(7);
        case 8: LAUNCH_W8_CL(8);
        default: break;
      }
    } else {
      switch (splits) {
        case 2: LAUNCH_W8_CL(2);
        case 4: LAUNCH_W8_CL(4);
        case 8: LAUNCH_W8_CL(8);
        default: break;
      }
    }
#undef LAUNCH_W8_CL
  }
  if (!ensure_ws_ready(stream)) return cudaErrorMemoryAllocation;
  float* partials = ws_state().partials;
  cudaError_t err = cudaErrorInvalidValue;
#define LAUNCH_W8_P(R_C)                                                                               \
  err = launch_skinny_smem(                                                                             \
      w8a16_skinny_kernel<R_C, BN, KC, W_FMT, 1>, grid, block, skinny_smem_bytes(R_C, BN, KC, 1),       \
      stream, enable_pdl, A, W, scale_or_sfb, nullptr, nullptr, partials, nullptr, alpha, sf_layout,    \
      M, N, K, epilogue)
  if (row_tile == 16) {
    LAUNCH_W8_P(16);
  } else if (row_tile == 48) {
    if constexpr (KC <= 512 || KC == 1024) {
      constexpr int kSub48 = (KC >= 512) ? 256 : KC;
      err = launch_skinny_smem(
          w8a16_skinny_kernel<48, BN, KC, W_FMT, 1, kSub48>, grid, block,
          skinny_smem_bytes(48, BN, KC, 1, kSub48), stream, enable_pdl,
          A, W, scale_or_sfb, nullptr, nullptr, partials, nullptr, alpha, sf_layout, M, N, K, epilogue);
    }
  } else if constexpr (KC <= 512) {
    if (row_tile == 32) LAUNCH_W8_P(32);
    else if (row_tile == 64) LAUNCH_W8_P(64);
  }
#undef LAUNCH_W8_P
  if (err != cudaSuccess) return err;
  const size_t pairs = (static_cast<size_t>(M) * N) >> 1;
  const int r_blocks = static_cast<int>(std::min<size_t>((pairs + 255) / 256, 4096));
  return launch_with_pdl(
      reduce_partials_bf16_epilogue_kernel, dim3(r_blocks), dim3(256), 0, stream, enable_pdl,
      partials, bias, residual, out, splits, M, N, alpha, epilogue);
}

template <int BN, int KC>
cudaError_t launch_bf16_skinny_impl(
    const __nv_bfloat16* A, const __nv_bfloat16* W,
    const __nv_bfloat16* bias, const __nv_bfloat16* residual,
    __nv_bfloat16* out, int M, int N, int K, float alpha,
    int enable_pdl, cudaStream_t stream) {
  const int splits = K / KC;
  const int row_tile = (M <= 16) ? 16 : ((M <= 32) ? 32 : ((M <= 48) ? 48 : 64));
  const int m_slices = (M + row_tile - 1) / row_tile;
  const dim3 grid(N / BN, splits, m_slices);
  const dim3 block(128);
  if (splits == 1) {
#define LAUNCH_BF_D(R_C)                                                                               \
    return launch_skinny_smem(                                                                          \
        bf16_skinny_kernel<R_C, BN, KC, 0>, grid, block, skinny_smem_bytes(R_C, BN, KC, 0),             \
        stream, enable_pdl, A, W, bias, residual, nullptr, out, alpha, M, N, K)
    if (row_tile == 16) LAUNCH_BF_D(16);
    if (row_tile == 32) LAUNCH_BF_D(32);
    if (row_tile == 48) LAUNCH_BF_D(48);
    LAUNCH_BF_D(64);
#undef LAUNCH_BF_D
  }
  const int bf_cl_max = (row_tile <= 48) ? 8 : 4;
  if (splits >= 2 && splits <= bf_cl_max) {
#define LAUNCH_BF_CL(S_CONST)                                                                           \
    do {                                                                                                \
      if (row_tile == 16)                                                                               \
        return launch_skinny_smem(                                                                      \
            bf16_skinny_cluster_kernel<16, BN, KC, S_CONST>, grid, block,                               \
            skinny_smem_bytes(16, BN, KC, 2), stream, enable_pdl,                                       \
            A, W, bias, residual, nullptr, out, alpha, M, N, K);                                        \
      if (row_tile == 32)                                                                               \
        return launch_skinny_smem(                                                                      \
            bf16_skinny_cluster_kernel<32, BN, KC, S_CONST>, grid, block,                               \
            skinny_smem_bytes(32, BN, KC, 2), stream, enable_pdl,                                       \
            A, W, bias, residual, nullptr, out, alpha, M, N, K);                                        \
      if (row_tile == 48)                                                                               \
        return launch_skinny_smem(                                                                      \
            bf16_skinny_cluster_kernel<48, BN, KC, S_CONST>, grid, block,                               \
            skinny_smem_bytes(48, BN, KC, 2), stream, enable_pdl,                                       \
            A, W, bias, residual, nullptr, out, alpha, M, N, K);                                        \
      return launch_skinny_smem(                                                                        \
          bf16_skinny_cluster_kernel<64, BN, KC, S_CONST>, grid, block,                                 \
          skinny_smem_bytes(64, BN, KC, 2), stream, enable_pdl,                                         \
          A, W, bias, residual, nullptr, out, alpha, M, N, K);                                          \
    } while (0)
    switch (splits) {
      case 2: LAUNCH_BF_CL(2);
      case 3: LAUNCH_BF_CL(3);
      case 4: LAUNCH_BF_CL(4);
      case 5: LAUNCH_BF_CL(5);
      case 6: LAUNCH_BF_CL(6);
      case 7: LAUNCH_BF_CL(7);
      case 8: LAUNCH_BF_CL(8);
      default: break;
    }
#undef LAUNCH_BF_CL
  }
  if (!ensure_ws_ready(stream)) return cudaErrorMemoryAllocation;
  float* partials = ws_state().partials;
  cudaError_t err = cudaErrorInvalidValue;
#define LAUNCH_BF_P(R_C)                                                                               \
  err = launch_skinny_smem(                                                                             \
      bf16_skinny_kernel<R_C, BN, KC, 1>, grid, block, skinny_smem_bytes(R_C, BN, KC, 1),              \
      stream, enable_pdl, A, W, nullptr, nullptr, partials, nullptr, alpha, M, N, K)
  if (row_tile == 16) LAUNCH_BF_P(16);
  else if (row_tile == 32) LAUNCH_BF_P(32);
  else if (row_tile == 48) LAUNCH_BF_P(48);
  else LAUNCH_BF_P(64);
#undef LAUNCH_BF_P
  if (err != cudaSuccess) return err;
  const size_t pairs = (static_cast<size_t>(M) * N) >> 1;
  const int r_blocks = static_cast<int>(std::min<size_t>((pairs + 255) / 256, 4096));
  return launch_with_pdl(
      reduce_partials_bf16_epilogue_kernel, dim3(r_blocks), dim3(256), 0, stream, enable_pdl,
      partials, bias, residual, out, splits, M, N, alpha, LASER_EPILOGUE_NONE);
}

cudaError_t launch_bf16_streamk_or_fallback(
    const void* a_ptr, const void* b_ptr, const void* bias_bf16, const void* residual_bf16,
    void* out_bf16, int64_t M, int64_t N, int64_t K, float alpha, int enable_pdl, cudaStream_t stream) {
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(a_ptr) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(b_ptr) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u) &&
      (bias_bf16 == nullptr || (reinterpret_cast<uintptr_t>(bias_bf16) & 15u) == 0u) &&
      (residual_bf16 == nullptr || (reinterpret_cast<uintptr_t>(residual_bf16) & 15u) == 0u);
  if (aligned16 && (N % 8) == 0 && (K % 8) == 0 && fabsf(alpha - 1.0f) < 1e-6f) {
    cudaError_t err = (residual_bf16 != nullptr)
                          ? StreamkVariant<true>::Launch(
                                static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                                a_ptr, b_ptr, bias_bf16, residual_bf16, out_bf16, enable_pdl, stream)
                          : StreamkVariant<false>::Launch(
                                static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                                a_ptr, b_ptr, bias_bf16, nullptr, out_bf16, enable_pdl, stream);
    if (err == cudaSuccess) return cudaSuccess;
  }
  const dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + 15) / 16));
  return launch_with_pdl(
      bf16_gemm_fallback_kernel, grid, dim3(256), 0, stream, enable_pdl,
      static_cast<const __nv_bfloat16*>(a_ptr),
      static_cast<const __nv_bfloat16*>(b_ptr),
      static_cast<const __nv_bfloat16*>(bias_bf16),
      static_cast<const __nv_bfloat16*>(residual_bf16),
      static_cast<__nv_bfloat16*>(out_bf16),
      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), alpha);
}

cudaError_t launch_nvfp4_gemm_impl(
    const void* a_ptr, const void* b_ptr, const void* sfa_ptr, const void* sfb_ptr,
    const void* bias_bf16, const void* residual_bf16, void* out_bf16,
    int64_t M, int64_t N, int64_t K, int sf_layout, float alpha, int enable_pdl, cudaStream_t stream) {
  // Weight-only W4A16 when sfa_ptr == nullptr (any M >= 1)
  if (sfa_ptr == nullptr) {
    return static_cast<cudaError_t>(laser_curated_w4a16_skinny_sm120(
        a_ptr, b_ptr, sfb_ptr, bias_bf16, residual_bf16, out_bf16,
        M, N, K, alpha, sf_layout, enable_pdl, static_cast<void*>(stream)));
  }

  const auto* A = static_cast<const uint8_t*>(a_ptr);
  const auto* B = static_cast<const uint8_t*>(b_ptr);
  const auto* SFA = static_cast<const uint8_t*>(sfa_ptr);
  const auto* SFB = static_cast<const uint8_t*>(sfb_ptr);
  const auto* bias = static_cast<const __nv_bfloat16*>(bias_bf16);
  const auto* res = static_cast<const __nv_bfloat16*>(residual_bf16);
  auto* D = static_cast<__nv_bfloat16*>(out_bf16);

  // M == 1 warpsplit path (single-CTA intra-block warp reduction)
  if (M == 1 && sf_layout == LASER_SF_SWIZZLED_128X4 && (N % 8) == 0 && (K % 64) == 0) {
    const int ki = static_cast<int>(K / 64);
    if ((ki % 4) == 0) {
      return launch_with_pdl(
          fp4_warpsplit_kernel<3, 4>, dim3(static_cast<unsigned>(N / 8)), dim3(4 * 32), 0,
          stream, enable_pdl, A, B, SFA, SFB, bias, res, D, alpha, static_cast<int>(N), static_cast<int>(K));
    }
    if ((ki % 2) == 0) {
      return launch_with_pdl(
          fp4_warpsplit_kernel<3, 2>, dim3(static_cast<unsigned>(N / 8)), dim3(2 * 32), 0,
          stream, enable_pdl, A, B, SFA, SFB, bias, res, D, alpha, static_cast<int>(N), static_cast<int>(K));
    }
  }

  // M <= 48 cksplit path (intra-CTA K-group split)
  if (M <= kCkMpad && sf_layout == LASER_SF_SWIZZLED_128X4 && (K % 64) == 0) {
    const int ki = static_cast<int>(K / 64);
    if ((N % 32) == 0 && (ki % 4) == 0) {
      return launch_with_pdl(
          fp4_cksplit_kernel<32, 4, 2>, dim3(static_cast<unsigned>(N / 32)), dim3((32 / 8) * 4 * 32), 0,
          stream, enable_pdl, A, B, SFA, SFB, bias, res, D, alpha,
          static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
    }
    if ((N % 64) == 0 && (ki % 2) == 0) {
      return launch_with_pdl(
          fp4_cksplit_kernel<64, 2, 3>, dim3(static_cast<unsigned>(N / 64)), dim3((64 / 8) * 2 * 32), 0,
          stream, enable_pdl, A, B, SFA, SFB, bias, res, D, alpha,
          static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
    }
    if ((N % 32) == 0 && (ki % 2) == 0) {
      return launch_with_pdl(
          fp4_cksplit_kernel<32, 2, 3>, dim3(static_cast<unsigned>(N / 32)), dim3((32 / 8) * 2 * 32), 0,
          stream, enable_pdl, A, B, SFA, SFB, bias, res, D, alpha,
          static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
    }
  }

  // General M: 96x128 or 64x128 wave-balanced W4A4 MMA
  if ((K % 128) == 0 && (N % 8) == 0) {
    const int sm = get_sm_count();
    const int ctas_64 = static_cast<int>((N + 127) / 128) * static_cast<int>((M + 63) / 64);
    const int ctas_96 = static_cast<int>((N + 127) / 128) * static_cast<int>((M + 95) / 96);
    if (M <= 256 && ctas_64 <= sm * 2 && ctas_64 > ctas_96) {
      const dim3 grid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 63) / 64));
      return launch_with_pdl(
          nvfp4_w4a4_tiled_kernel<64, 128>, grid, dim3(256), 0, stream, enable_pdl,
          A, B, SFA, SFB, bias, res, D, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
          alpha, sf_layout);
    }
    const dim3 grid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 95) / 96));
    return launch_with_pdl(
        nvfp4_w4a4_tiled_kernel<96, 128>, grid, dim3(256), 0, stream, enable_pdl,
        A, B, SFA, SFB, bias, res, D, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
        alpha, sf_layout);
  }

  const dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + 15) / 16));
  return launch_with_pdl(
      nvfp4_w4a4_fallback_kernel, grid, dim3(256), 0, stream, enable_pdl,
      A, B, SFA, SFB, bias, res, D,
      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), alpha, sf_layout);
}

cudaError_t launch_fp8_mxfp8_gemm_impl(
    const void* a_ptr, const void* b_ptr, const void* sfa_ptr, const void* sfb_ptr,
    const void* bias_bf16, const void* residual_bf16, void* out_bf16,
    int64_t M, int64_t N, int64_t K, int precision_mode, int sf_layout, float alpha,
    int enable_pdl, cudaStream_t stream) {
  const bool is_mx = (precision_mode == LASER_PRECISION_MXFP8);
  // Weight-only MXFP8/FP8 when sfa_ptr == nullptr (any M >= 1)
  if (is_mx && sfa_ptr == nullptr) {
    return static_cast<cudaError_t>(laser_curated_w8a16_skinny_sm120(
        a_ptr, b_ptr, sfb_ptr, bias_bf16, residual_bf16, out_bf16,
        M, N, K, LASER_W8_FMT_MXFP8, alpha, sf_layout, enable_pdl, static_cast<void*>(stream)));
  }
  if (is_mx && M >= 1 && M <= 64 && sfa_ptr != nullptr && sfb_ptr != nullptr) {
    if (laser_curated_w8a8_skinny_sm120(
            a_ptr, b_ptr, sfa_ptr, sfb_ptr, bias_bf16, residual_bf16, out_bf16,
            M, N, K, alpha, sf_layout, LASER_EPILOGUE_NONE, enable_pdl,
            static_cast<void*>(stream)) == cudaSuccess) {
      return cudaSuccess;
    }
  }

  const auto* A = static_cast<const uint8_t*>(a_ptr);
  const auto* B = static_cast<const uint8_t*>(b_ptr);
  const auto* SFA = static_cast<const uint8_t*>(sfa_ptr);
  const auto* SFB = static_cast<const uint8_t*>(sfb_ptr);
  const auto* bias = static_cast<const __nv_bfloat16*>(bias_bf16);
  const auto* res = static_cast<const __nv_bfloat16*>(residual_bf16);
  auto* D = static_cast<__nv_bfloat16*>(out_bf16);

  if ((K % 64) == 0 && (N % 8) == 0 && (!is_mx || (SFA != nullptr && SFB != nullptr))) {
    const bool use_64x128 = (M <= 256);
    if (use_64x128) {
      const dim3 grid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 63) / 64));
      if (is_mx) {
        return launch_with_pdl(
            fp8_mxfp8_tiled_kernel<64, 128, true>, grid, dim3(256), 0, stream, enable_pdl,
            A, B, SFA, SFB, bias, res, D, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
            alpha, sf_layout);
      } else {
        return launch_with_pdl(
            fp8_mxfp8_tiled_kernel<64, 128, false>, grid, dim3(256), 0, stream, enable_pdl,
            A, B, SFA, SFB, bias, res, D, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
            alpha, sf_layout);
      }
    } else {
      const dim3 grid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 127) / 128));
      if (is_mx) {
        return launch_with_pdl(
            fp8_mxfp8_tiled_kernel<128, 128, true>, grid, dim3(256), 0, stream, enable_pdl,
            A, B, SFA, SFB, bias, res, D, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
            alpha, sf_layout);
      } else {
        return launch_with_pdl(
            fp8_mxfp8_tiled_kernel<128, 128, false>, grid, dim3(256), 0, stream, enable_pdl,
            A, B, SFA, SFB, bias, res, D, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
            alpha, sf_layout);
      }
    }
  }

  const dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + 15) / 16));
  return launch_with_pdl(
      fp8_mxfp8_fallback_kernel, grid, dim3(256), 0, stream, enable_pdl,
      A, B, SFA, SFB, bias, res, D,
      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), alpha, sf_layout, is_mx);
}

template <int BN, int BK>
__global__ void __launch_bounds__(128) w4a16_kloop_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ sf,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out_bf16,
    float alpha,
    int sf_layout,
    int M,
    int N,
    int K,
    int epilogue = LASER_EPILOGUE_NONE) {
  constexpr int kWarps = 4;
  constexpr int kRows = 32;
  constexpr int kTiles = BN / (kWarps * 8);
  constexpr int kLd = BK + 8;
  __shared__ __align__(16) __nv_bfloat16 sa[kRows * kLd];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_cta = blockIdx.x * BN;
  const int m_base = blockIdx.y * kRows;
  const int num_k_blks = K >> 4;
  const int num_k_tiles = (num_k_blks + 3) >> 2;

  // Preload iteration-0 weight & block-scale tiles BEFORE pdl_wait()
  uint4 wreg[kTiles];
  uint32_t sreg[kTiles];
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    const int n = n_cta + (warp * kTiles + j) * 8 + g;
    const uint8_t* wr = W + static_cast<size_t>(n) * (K >> 1) + ((32 * t) >> 1);
    wreg[j] = ldg_noalloc_u4(wr);
    const int kb = (32 * t) >> 4;
    if (sf_layout == LASER_SF_LINEAR) {
      sreg[j] = ldg_u16(sf + static_cast<size_t>(n) * num_k_blks + kb);
    } else {
      const int64_t tile_m = n >> 7;
      const int64_t m_inner = n & 31;
      const int64_t m_quad = (n >> 5) & 3;
      const int64_t tile_k = kb >> 2;
      const int64_t k_inner = kb & 3;
      const int64_t s0 = (tile_m * num_k_tiles + tile_k) * 512 + (m_inner * 16 + m_quad * 4 + k_inner);
      const uint8_t b0 = __ldg(sf + s0);
      const uint8_t b1 = __ldg(sf + s0 + 1);
      sreg[j] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8);
    }
  }

  pdl_wait();

  float acc[kTiles][2][4];
#pragma unroll
  for (int j = 0; j < kTiles; ++j)
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[j][mt][e] = 0.0f;

  for (int k_cta = 0; k_cta < K; k_cta += BK) {
    if (k_cta > 0) {
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        const int n = n_cta + (warp * kTiles + j) * 8 + g;
        const uint8_t* wr = W + static_cast<size_t>(n) * (K >> 1) + ((k_cta + 32 * t) >> 1);
        wreg[j] = ldg_noalloc_u4(wr);
        const int kb = (k_cta + 32 * t) >> 4;
        if (sf_layout == LASER_SF_LINEAR) {
          sreg[j] = ldg_u16(sf + static_cast<size_t>(n) * num_k_blks + kb);
        } else {
          const int64_t tile_m = n >> 7;
          const int64_t m_inner = n & 31;
          const int64_t m_quad = (n >> 5) & 3;
          const int64_t tile_k = kb >> 2;
          const int64_t k_inner = kb & 3;
          const int64_t s0 = (tile_m * num_k_tiles + tile_k) * 512 + (m_inner * 16 + m_quad * 4 + k_inner);
          const uint8_t b0 = __ldg(sf + s0);
          const uint8_t b1 = __ldg(sf + s0 + 1);
          sreg[j] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8);
        }
      }
    }
    for (int i = threadIdx.x; i < kRows * (BK / 8); i += kWarps * 32) {
      const int r = i / (BK / 8);
      const int c = (i % (BK / 8)) * 8;
      const int gm = m_base + r;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gm < M) {
        v = *reinterpret_cast<const uint4*>(A + static_cast<size_t>(gm) * K + k_cta + c);
      }
      *reinterpret_cast<uint4*>(sa + r * kLd + c) = v;
    }
    __syncthreads();

#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ar[4][8];
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const __nv_bfloat16* p = sa + (g + 8 * rr) * kLd + 32 * t + 16 * h;
        const uint4 v0 = *reinterpret_cast<const uint4*>(p);
        const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
        ar[rr][0] = v0.x; ar[rr][1] = v0.y; ar[rr][2] = v0.z; ar[rr][3] = v0.w;
        ar[rr][4] = v1.x; ar[rr][5] = v1.y; ar[rr][6] = v1.z; ar[rr][7] = v1.w;
      }
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        const uint32_t w0 = h ? wreg[j].z : wreg[j].x;
        const uint32_t w1 = h ? wreg[j].w : wreg[j].y;
        const float sc = decode_ue4m3(static_cast<uint8_t>((sreg[j] >> (8 * h)) & 0xffu));
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const uint32_t word = (s < 2) ? w0 : w1;
          const uint32_t b0 = e2m1x2_bf16x2_scaled((word >> (16 * (s & 1))) & 0xffu, sc);
          const uint32_t b1 = e2m1x2_bf16x2_scaled((word >> (16 * (s & 1) + 8)) & 0xffu, sc);
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            mma_bf16(acc[j][mt],
                     ar[2 * mt][2 * s], ar[2 * mt + 1][2 * s],
                     ar[2 * mt][2 * s + 1], ar[2 * mt + 1][2 * s + 1],
                     b0, b1);
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    const int n = n_cta + (warp * kTiles + j) * 8 + 2 * t;
    float b0 = 0.0f, b1 = 0.0f;
    if (bias != nullptr) {
      const float2 bv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + n));
      b0 = bv.x; b1 = bv.y;
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int r0 = m_base + 16 * mt + g;
      const int r1 = r0 + 8;
      if (r0 < M) {
        float v0 = acc[j][mt][0] * alpha + b0;
        float v1 = acc[j][mt][1] * alpha + b1;
        if (residual != nullptr) {
          const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r0) * N + n));
          v0 += rv.x; v1 += rv.y;
        }
        if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
          v0 = apply_skinny_epi(v0, epilogue);
          v1 = apply_skinny_epi(v1, epilogue);
        }
        *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r0) * N + n) = pack_bf16x2(v0, v1);
      }
      if (r1 < M) {
        float v0 = acc[j][mt][2] * alpha + b0;
        float v1 = acc[j][mt][3] * alpha + b1;
        if (residual != nullptr) {
          const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r1) * N + n));
          v0 += rv.x; v1 += rv.y;
        }
        if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
          v0 = apply_skinny_epi(v0, epilogue);
          v1 = apply_skinny_epi(v1, epilogue);
        }
        *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r1) * N + n) = pack_bf16x2(v0, v1);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

template <int BN, int BK, int W_FMT>
__global__ void __launch_bounds__(128) w8a16_kloop_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ scale_or_sfb,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out_bf16,
    float alpha,
    int sf_layout,
    int M,
    int N,
    int K,
    int epilogue = LASER_EPILOGUE_NONE) {
  constexpr int kWarps = 4;
  constexpr int kRows = 32;
  constexpr int kTiles = BN / (kWarps * 8);
  constexpr int kLd = BK + 8;
  __shared__ __align__(16) __nv_bfloat16 sa[kRows * kLd];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_cta = blockIdx.x * BN;
  const int m_base = blockIdx.y * kRows;
  const int num_k_blks = K >> 5;

  // Preload iteration-0 weight & scale tiles BEFORE pdl_wait()
  uint4 wreg[kTiles];
  uint16_t sreg[kTiles];
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    const int n = n_cta + (warp * kTiles + j) * 8 + g;
    const uint8_t* wr = W + static_cast<size_t>(n) * K + 16 * t;
    wreg[j] = ldg_noalloc_u4(wr);
    if constexpr (W_FMT == LASER_W8_FMT_MXFP8 || W_FMT == LASER_W8_FMT_INT8_B32 ||
                  W_FMT == LASER_W8_FMT_INT8_B32_E8M0) {
      const int kb = (16 * t) >> 5;
      sreg[j] = read_w8_bscale_noalloc<W_FMT>(scale_or_sfb, n, kb, num_k_blks, sf_layout);
    }
  }

  pdl_wait();

  float acc[kTiles][2][4];
#pragma unroll
  for (int j = 0; j < kTiles; ++j)
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[j][mt][e] = 0.0f;

  for (int k_cta = 0; k_cta < K; k_cta += BK) {
    if (k_cta > 0) {
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        const int n = n_cta + (warp * kTiles + j) * 8 + g;
        const uint8_t* wr = W + static_cast<size_t>(n) * K + k_cta + 16 * t;
        wreg[j] = ldg_noalloc_u4(wr);
        if constexpr (W_FMT == LASER_W8_FMT_MXFP8 || W_FMT == LASER_W8_FMT_INT8_B32 ||
                      W_FMT == LASER_W8_FMT_INT8_B32_E8M0) {
          const int kb = (k_cta + 16 * t) >> 5;
          sreg[j] = read_w8_bscale_noalloc<W_FMT>(scale_or_sfb, n, kb, num_k_blks, sf_layout);
        }
      }
    }
    for (int i = threadIdx.x; i < kRows * (BK / 8); i += kWarps * 32) {
      const int r = i / (BK / 8);
      const int c = (i % (BK / 8)) * 8;
      const int gm = m_base + r;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gm < M) {
        v = *reinterpret_cast<const uint4*>(A + static_cast<size_t>(gm) * K + k_cta + c);
      }
      *reinterpret_cast<uint4*>(sa + r * kLd + c) = v;
    }
    __syncthreads();

    uint32_t ar[4][8];
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const __nv_bfloat16* p = sa + (g + 8 * rr) * kLd + 16 * t;
      const uint4 v0 = *reinterpret_cast<const uint4*>(p);
      const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
      ar[rr][0] = v0.x; ar[rr][1] = v0.y; ar[rr][2] = v0.z; ar[rr][3] = v0.w;
      ar[rr][4] = v1.x; ar[rr][5] = v1.y; ar[rr][6] = v1.z; ar[rr][7] = v1.w;
    }
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const uint32_t wv[4] = {wreg[j].x, wreg[j].y, wreg[j].z, wreg[j].w};
      const float sc = decode_w8_bscale<W_FMT>(sreg[j]);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t b0, b1;
        if constexpr (W_FMT == LASER_W8_FMT_INT8) {
          b0 = i8x2_bf16x2(wv[s], 0);
          b1 = i8x2_bf16x2(wv[s], 2);
        } else if constexpr (W_FMT == LASER_W8_FMT_INT8_B32 || W_FMT == LASER_W8_FMT_INT8_B32_E8M0) {
          b0 = i8x2_bf16x2_scaled(wv[s], 0, sc);
          b1 = i8x2_bf16x2_scaled(wv[s], 2, sc);
        } else {
          b0 = e4m3x2_bf16x2_scaled(wv[s], 0, sc);
          b1 = e4m3x2_bf16x2_scaled(wv[s], 2, sc);
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma_bf16(acc[j][mt],
                   ar[2 * mt][2 * s], ar[2 * mt + 1][2 * s],
                   ar[2 * mt][2 * s + 1], ar[2 * mt + 1][2 * s + 1],
                   b0, b1);
        }
      }
    }
    __syncthreads();
  }

  const float* per_ch_s =
      ((W_FMT == LASER_W8_FMT_INT8 || W_FMT == LASER_W8_FMT_FP8) && scale_or_sfb != nullptr)
          ? static_cast<const float*>(scale_or_sfb)
          : nullptr;
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    const int n = n_cta + (warp * kTiles + j) * 8 + 2 * t;
    const float s0 = (per_ch_s ? per_ch_s[n] : 1.0f) * alpha;
    const float s1 = (per_ch_s ? per_ch_s[n + 1] : 1.0f) * alpha;
    float b0 = 0.0f, b1 = 0.0f;
    if (bias != nullptr) {
      const float2 bv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + n));
      b0 = bv.x; b1 = bv.y;
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int r0 = m_base + 16 * mt + g;
      const int r1 = r0 + 8;
      if (r0 < M) {
        float v0 = acc[j][mt][0] * s0 + b0;
        float v1 = acc[j][mt][1] * s1 + b1;
        if (residual != nullptr) {
          const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r0) * N + n));
          v0 += rv.x; v1 += rv.y;
        }
        if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
          v0 = apply_skinny_epi(v0, epilogue);
          v1 = apply_skinny_epi(v1, epilogue);
        }
        *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r0) * N + n) = pack_bf16x2(v0, v1);
      }
      if (r1 < M) {
        float v0 = acc[j][mt][2] * s0 + b0;
        float v1 = acc[j][mt][3] * s1 + b1;
        if (residual != nullptr) {
          const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r1) * N + n));
          v0 += rv.x; v1 += rv.y;
        }
        if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
          v0 = apply_skinny_epi(v0, epilogue);
          v1 = apply_skinny_epi(v1, epilogue);
        }
        *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r1) * N + n) = pack_bf16x2(v0, v1);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

__device__ __forceinline__ void cp_async_zfill_16(void* smem_dst, const void* gmem_src, bool pred) {
  const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  const int src_bytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst_addr), "l"(gmem_src), "r"(src_bytes));
}

template <int BN, int BK>
__global__ void __launch_bounds__(256) w4a16_kloop64_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ sf,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out_bf16,
    float alpha,
    int sf_layout,
    int M,
    int N,
    int K,
    int epilogue = LASER_EPILOGUE_NONE) {
  constexpr int kNW = 4;
  constexpr int kRows = 64;
  constexpr int kTiles = BN / (kNW * 8);
  constexpr int kLd = BK + 8;
  __shared__ __align__(16) __nv_bfloat16 sa[2][kRows * kLd];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int m_half = warp >> 2;  // 0 or 1 -> 32 rows each
  const int n_warp = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_cta = blockIdx.x * BN;
  const int m_base = blockIdx.y * kRows;
  const int m_warp_base = m_base + m_half * 32;
  const int num_k_blks = K >> 4;
  const int num_k_tiles = (num_k_blks + 3) >> 2;

  auto load_w_tile = [&](int k_base, uint4 w_out[kTiles], uint32_t sf_out[kTiles]) {
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int n = n_cta + (n_warp * kTiles + j) * 8 + g;
      const uint8_t* wr = W + static_cast<size_t>(n) * (K >> 1) + ((k_base + 32 * t) >> 1);
      w_out[j] = ldg_noalloc_u4(wr);
      const int kb = (k_base + 32 * t) >> 4;
      if (sf_layout == LASER_SF_LINEAR) {
        sf_out[j] = ldg_u16(sf + static_cast<size_t>(n) * num_k_blks + kb);
      } else {
        const int64_t tile_m = n >> 7;
        const int64_t m_inner = n & 31;
        const int64_t m_quad = (n >> 5) & 3;
        const int64_t tile_k = kb >> 2;
        const int64_t k_inner = kb & 3;
        const int64_t s0 = (tile_m * num_k_tiles + tile_k) * 512 + (m_inner * 16 + m_quad * 4 + k_inner);
        const uint8_t b0 = __ldg(sf + s0);
        const uint8_t b1 = __ldg(sf + s0 + 1);
        sf_out[j] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 8);
      }
    }
  };

  auto issue_a_stage = [&](int stage, int k_base) {
    constexpr int kVecsPerRow = BK / 8;
    constexpr int kTotalVecs = kRows * kVecsPerRow;
#pragma unroll
    for (int idx = threadIdx.x; idx < kTotalVecs; idx += 256) {
      const int r = idx / kVecsPerRow;
      const int c = (idx % kVecsPerRow) * 8;
      const int gm = m_base + r;
      const bool valid = (gm < M);
      cp_async_zfill_16(
          sa[stage] + r * kLd + c,
          valid ? (A + static_cast<size_t>(gm) * K + k_base + c) : A,
          valid);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  // Preload iter-0 weight & scale tiles BEFORE pdl_wait()
  uint4 wreg[kTiles];
  uint32_t sreg[kTiles];
  load_w_tile(0, wreg, sreg);

  pdl_wait();

  issue_a_stage(0, 0);
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();

  float acc[kTiles][2][4];
#pragma unroll
  for (int j = 0; j < kTiles; ++j)
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[j][mt][e] = 0.0f;

  int stage = 0;
  for (int k_cta = 0; k_cta < K; k_cta += BK) {
    uint4 wreg_next[kTiles];
    uint32_t sreg_next[kTiles];
    const bool has_next = (k_cta + BK < K);
    if (has_next) {
      issue_a_stage(stage ^ 1, k_cta + BK);
      load_w_tile(k_cta + BK, wreg_next, sreg_next);
    }

#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ar[4][8];
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const __nv_bfloat16* p = sa[stage] + (m_half * 32 + g + 8 * rr) * kLd + 32 * t + 16 * h;
        const uint4 v0 = *reinterpret_cast<const uint4*>(p);
        const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
        ar[rr][0] = v0.x; ar[rr][1] = v0.y; ar[rr][2] = v0.z; ar[rr][3] = v0.w;
        ar[rr][4] = v1.x; ar[rr][5] = v1.y; ar[rr][6] = v1.z; ar[rr][7] = v1.w;
      }
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        const uint32_t w0 = h ? wreg[j].z : wreg[j].x;
        const uint32_t w1 = h ? wreg[j].w : wreg[j].y;
        const float sc = decode_ue4m3(static_cast<uint8_t>((sreg[j] >> (8 * h)) & 0xffu));
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const uint32_t word = (s < 2) ? w0 : w1;
          const uint32_t b0 = e2m1x2_bf16x2_scaled((word >> (16 * (s & 1))) & 0xffu, sc);
          const uint32_t b1 = e2m1x2_bf16x2_scaled((word >> (16 * (s & 1) + 8)) & 0xffu, sc);
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            mma_bf16(acc[j][mt],
                     ar[2 * mt][2 * s], ar[2 * mt + 1][2 * s],
                     ar[2 * mt][2 * s + 1], ar[2 * mt + 1][2 * s + 1],
                     b0, b1);
          }
        }
      }
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 0;\n" ::);
      __syncthreads();
      stage ^= 1;
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        wreg[j] = wreg_next[j];
        sreg[j] = sreg_next[j];
      }
    }
  }

#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    const int n = n_cta + (n_warp * kTiles + j) * 8 + 2 * t;
    float b0 = 0.0f, b1 = 0.0f;
    if (bias != nullptr) {
      const float2 bv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + n));
      b0 = bv.x; b1 = bv.y;
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int r0 = m_warp_base + 16 * mt + g;
      const int r1 = r0 + 8;
      if (r0 < M) {
        float v0 = acc[j][mt][0] * alpha + b0;
        float v1 = acc[j][mt][1] * alpha + b1;
        if (residual != nullptr) {
          const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r0) * N + n));
          v0 += rv.x; v1 += rv.y;
        }
        if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
          v0 = apply_skinny_epi(v0, epilogue);
          v1 = apply_skinny_epi(v1, epilogue);
        }
        *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r0) * N + n) = pack_bf16x2(v0, v1);
      }
      if (r1 < M) {
        float v0 = acc[j][mt][2] * alpha + b0;
        float v1 = acc[j][mt][3] * alpha + b1;
        if (residual != nullptr) {
          const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r1) * N + n));
          v0 += rv.x; v1 += rv.y;
        }
        if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
          v0 = apply_skinny_epi(v0, epilogue);
          v1 = apply_skinny_epi(v1, epilogue);
        }
        *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r1) * N + n) = pack_bf16x2(v0, v1);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

template <int BN, int BK, int W_FMT>
__global__ void __launch_bounds__(256) w8a16_kloop64_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ scale_or_sfb,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out_bf16,
    float alpha,
    int sf_layout,
    int M,
    int N,
    int K,
    int epilogue = LASER_EPILOGUE_NONE) {
  constexpr int kNW = 4;
  constexpr int kRows = 64;
  constexpr int kTiles = BN / (kNW * 8);
  constexpr int kLd = BK + 8;
  __shared__ __align__(16) __nv_bfloat16 sa[2][kRows * kLd];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int m_half = warp >> 2;
  const int n_warp = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_cta = blockIdx.x * BN;
  const int m_base = blockIdx.y * kRows;
  const int m_warp_base = m_base + m_half * 32;
  const int num_k_blks = K >> 5;

  auto load_w_tile = [&](int k_base, uint4 w_out[kTiles], uint16_t sf_out[kTiles]) {
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int n = n_cta + (n_warp * kTiles + j) * 8 + g;
      const uint8_t* wr = W + static_cast<size_t>(n) * K + k_base + 16 * t;
      w_out[j] = ldg_noalloc_u4(wr);
      if constexpr (W_FMT == LASER_W8_FMT_MXFP8 || W_FMT == LASER_W8_FMT_INT8_B32 ||
                    W_FMT == LASER_W8_FMT_INT8_B32_E8M0) {
        const int kb = (k_base + 16 * t) >> 5;
        sf_out[j] = read_w8_bscale_noalloc<W_FMT>(scale_or_sfb, n, kb, num_k_blks, sf_layout);
      }
    }
  };

  auto issue_a_stage = [&](int stage, int k_base) {
    constexpr int kVecsPerRow = BK / 8;
    constexpr int kTotalVecs = kRows * kVecsPerRow;
#pragma unroll
    for (int idx = threadIdx.x; idx < kTotalVecs; idx += 256) {
      const int r = idx / kVecsPerRow;
      const int c = (idx % kVecsPerRow) * 8;
      const int gm = m_base + r;
      const bool valid = (gm < M);
      cp_async_zfill_16(
          sa[stage] + r * kLd + c,
          valid ? (A + static_cast<size_t>(gm) * K + k_base + c) : A,
          valid);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  // Preload iter-0 weight & scale tiles BEFORE pdl_wait()
  uint4 wreg[kTiles];
  uint16_t sreg[kTiles];
  load_w_tile(0, wreg, sreg);

  pdl_wait();

  issue_a_stage(0, 0);
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();

  float acc[kTiles][2][4];
#pragma unroll
  for (int j = 0; j < kTiles; ++j)
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[j][mt][e] = 0.0f;

  int stage = 0;
  for (int k_cta = 0; k_cta < K; k_cta += BK) {
    uint4 wreg_next[kTiles];
    uint16_t sreg_next[kTiles];
    const bool has_next = (k_cta + BK < K);
    if (has_next) {
      issue_a_stage(stage ^ 1, k_cta + BK);
      load_w_tile(k_cta + BK, wreg_next, sreg_next);
    }

    uint32_t ar[4][8];
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const __nv_bfloat16* p = sa[stage] + (m_half * 32 + g + 8 * rr) * kLd + 16 * t;
      const uint4 v0 = *reinterpret_cast<const uint4*>(p);
      const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
      ar[rr][0] = v0.x; ar[rr][1] = v0.y; ar[rr][2] = v0.z; ar[rr][3] = v0.w;
      ar[rr][4] = v1.x; ar[rr][5] = v1.y; ar[rr][6] = v1.z; ar[rr][7] = v1.w;
    }
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const uint32_t wv[4] = {wreg[j].x, wreg[j].y, wreg[j].z, wreg[j].w};
      const float sc = decode_w8_bscale<W_FMT>(sreg[j]);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t b0, b1;
        if constexpr (W_FMT == LASER_W8_FMT_INT8) {
          b0 = i8x2_bf16x2(wv[s], 0);
          b1 = i8x2_bf16x2(wv[s], 2);
        } else if constexpr (W_FMT == LASER_W8_FMT_INT8_B32 || W_FMT == LASER_W8_FMT_INT8_B32_E8M0) {
          b0 = i8x2_bf16x2_scaled(wv[s], 0, sc);
          b1 = i8x2_bf16x2_scaled(wv[s], 2, sc);
        } else {
          b0 = e4m3x2_bf16x2_scaled(wv[s], 0, sc);
          b1 = e4m3x2_bf16x2_scaled(wv[s], 2, sc);
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          mma_bf16(acc[j][mt],
                   ar[2 * mt][2 * s], ar[2 * mt + 1][2 * s],
                   ar[2 * mt][2 * s + 1], ar[2 * mt + 1][2 * s + 1],
                   b0, b1);
        }
      }
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 0;\n" ::);
      __syncthreads();
      stage ^= 1;
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        wreg[j] = wreg_next[j];
        sreg[j] = sreg_next[j];
      }
    }
  }

  const float* per_ch_s =
      ((W_FMT == LASER_W8_FMT_INT8 || W_FMT == LASER_W8_FMT_FP8) && scale_or_sfb != nullptr)
          ? static_cast<const float*>(scale_or_sfb)
          : nullptr;
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    const int n = n_cta + (n_warp * kTiles + j) * 8 + 2 * t;
    const float s0 = (per_ch_s ? per_ch_s[n] : 1.0f) * alpha;
    const float s1 = (per_ch_s ? per_ch_s[n + 1] : 1.0f) * alpha;
    float b0 = 0.0f, b1 = 0.0f;
    if (bias != nullptr) {
      const float2 bv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + n));
      b0 = bv.x; b1 = bv.y;
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int r0 = m_warp_base + 16 * mt + g;
      const int r1 = r0 + 8;
      if (r0 < M) {
        float v0 = acc[j][mt][0] * s0 + b0;
        float v1 = acc[j][mt][1] * s1 + b1;
        if (residual != nullptr) {
          const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r0) * N + n));
          v0 += rv.x; v1 += rv.y;
        }
        if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
          v0 = apply_skinny_epi(v0, epilogue);
          v1 = apply_skinny_epi(v1, epilogue);
        }
        *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r0) * N + n) = pack_bf16x2(v0, v1);
      }
      if (r1 < M) {
        float v0 = acc[j][mt][2] * s0 + b0;
        float v1 = acc[j][mt][3] * s1 + b1;
        if (residual != nullptr) {
          const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r1) * N + n));
          v0 += rv.x; v1 += rv.y;
        }
        if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
          v0 = apply_skinny_epi(v0, epilogue);
          v1 = apply_skinny_epi(v1, epilogue);
        }
        *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r1) * N + n) = pack_bf16x2(v0, v1);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_dst, const void* gmem_src) {
  const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst_addr), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_dst, const void* gmem_src) {
  const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst_addr), "l"(gmem_src));
}

template <int BM, int BN, int BK, bool SF_IS_E8M0, int SPLIT_K>
__global__ void __launch_bounds__(256) w8a16_int8_b32_fast_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ scale_or_sfb,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ partials,
    float alpha,
    int sf_layout,
    int M,
    int N,
    int K,
    int epilogue) {
  static_assert(BK == 64 && (BN == 64 || BN == 128) && (BM == 32 || BM == 64) && SPLIT_K >= 1);
  constexpr int kStages = 2;
  constexpr int kNW = 4;
  constexpr int kHalfRows = BM / 2;
  constexpr int kMt = kHalfRows / 16;
  constexpr int kTiles = BN / (kNW * 8);
  constexpr int kALd = BK + 8;
  constexpr int kBLd = BK + 16;
  constexpr size_t kSaStage = static_cast<size_t>(BM) * kALd;
  constexpr size_t kSbStage = static_cast<size_t>(BN) * kBLd;
  constexpr size_t kSsfStage = static_cast<size_t>(BN) * 2;
  extern __shared__ __align__(16) uint8_t dyn_smem[];
  __nv_bfloat16* sa_all = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
  uint8_t* sb_all = dyn_smem + kStages * kSaStage * sizeof(__nv_bfloat16);
  uint16_t* ssf_all = reinterpret_cast<uint16_t*>(sb_all + kStages * kSbStage);

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int m_half = warp >> 2;
  const int n_warp = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_cta = blockIdx.x * BN;
  const int m_base = blockIdx.y * BM;
  const int split_id = blockIdx.z;
  const int m_warp_base = m_base + m_half * kHalfRows;
  const int num_k_blks = K >> 5;
  const int total_k_tiles = K >> 6;
  const int tiles_per_split = (total_k_tiles + SPLIT_K - 1) / SPLIT_K;
  const int t0 = split_id * tiles_per_split;
  const int t1 = (t0 + tiles_per_split < total_k_tiles) ? (t0 + tiles_per_split) : total_k_tiles;

  pdl_wait();
  if (t0 >= t1) {
    pdl_trigger();
    return;
  }

  auto issue_stage = [&](int stage, int k_base) {
    __nv_bfloat16* sa_s = sa_all + stage * kSaStage;
    uint8_t* sb_s = sb_all + stage * kSbStage;
    uint16_t* ssf_s = ssf_all + stage * kSsfStage;
    constexpr int kAVecs = BM * (BK / 8);
#pragma unroll
    for (int idx = threadIdx.x; idx < kAVecs; idx += 256) {
      const int r = idx >> 3;
      const int c = (idx & 7) << 3;
      const int gm = m_base + r;
      const bool valid = (gm < M);
      cp_async_zfill_16(
          sa_s + r * kALd + c,
          valid ? (A + static_cast<size_t>(gm) * K + k_base + c) : A,
          valid);
    }
    constexpr int kWVecs = BN * (BK / 16);
#pragma unroll
    for (int idx = threadIdx.x; idx < kWVecs; idx += 256) {
      const int rn = idx >> 2;
      const int ck = (idx & 3) << 4;
      cp_async_ca_16(
          sb_s + rn * kBLd + ck,
          W + static_cast<size_t>(n_cta + rn) * K + k_base + ck);
    }
    if constexpr (!SF_IS_E8M0) {
      if (sf_layout == LASER_SF_LINEAR) {
        if (threadIdx.x < BN) {
          const uint16_t* sf_src =
              static_cast<const uint16_t*>(scale_or_sfb) +
              static_cast<size_t>(n_cta + threadIdx.x) * num_k_blks + (k_base >> 5);
          cp_async_ca_4(ssf_s + threadIdx.x * 2, sf_src);
        }
      } else {
        if (threadIdx.x < BN * 2) {
          const int rn = threadIdx.x >> 1;
          const int kb = (k_base >> 5) + (threadIdx.x & 1);
          ssf_s[threadIdx.x] = read_sf_u16_any(
              static_cast<const uint16_t*>(scale_or_sfb), n_cta + rn, kb, num_k_blks, sf_layout);
        }
      }
    } else {
      if (threadIdx.x < BN * 2) {
        const int rn = threadIdx.x >> 1;
        const int kb = (k_base >> 5) + (threadIdx.x & 1);
        ssf_s[threadIdx.x] = static_cast<uint16_t>(
            read_sf_any(static_cast<const uint8_t*>(scale_or_sfb), n_cta + rn, kb, num_k_blks, sf_layout));
      }
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };

  float acc[kTiles][kMt][4];
#pragma unroll
  for (int j = 0; j < kTiles; ++j)
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[j][mt][q] = 0.0f;

  issue_stage(0, t0 * BK);
  for (int kt = t0; kt < t1; ++kt) {
    const int cur = (kt - t0) & 1;
    if (kt + 1 < t1) {
      issue_stage(cur ^ 1, (kt + 1) * BK);
      asm volatile("cp.async.wait_group 1;\n" ::);
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::);
    }
    __syncthreads();

    const __nv_bfloat16* sa_cur = sa_all + cur * kSaStage;
    const uint8_t* sb_cur = sb_all + cur * kSbStage;
    const uint16_t* ssf_cur = ssf_all + cur * kSsfStage;

#pragma unroll
    for (int k_sub = 0; k_sub < 4; ++k_sub) {
      uint32_t ar[kMt][4];
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const int row_a = m_half * kHalfRows + mt * 16 + (lane & 15);
        const int col_a = k_sub * 16 + ((lane >> 4) * 8);
        const uint32_t smem_a = static_cast<uint32_t>(
            __cvta_generic_to_shared(sa_cur + row_a * kALd + col_a));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(ar[mt][0]), "=r"(ar[mt][1]), "=r"(ar[mt][2]), "=r"(ar[mt][3])
                     : "r"(smem_a));
      }
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        const int n_local = (n_warp * kTiles + j) * 8 + g;
        const uint16_t raw_sc = ssf_cur[n_local * 2 + (k_sub >> 1)];
        uint16_t sc_u16;
        if constexpr (SF_IS_E8M0) {
          const uint32_t e = raw_sc & 0xFFu;
          sc_u16 = (e == 255u) ? uint16_t(0) : static_cast<uint16_t>(e << 7);
        } else {
          sc_u16 = raw_sc;
        }
        const __nv_bfloat162 sc_bf2 =
            __bfloat162bfloat162(*reinterpret_cast<const __nv_bfloat16*>(&sc_u16));
        const uint8_t* w_ptr = sb_cur + n_local * kBLd + k_sub * 16 + 2 * t;
        const uint16_t w_lo = *reinterpret_cast<const uint16_t*>(w_ptr);
        const uint16_t w_hi = *reinterpret_cast<const uint16_t*>(w_ptr + 8);
        const uint32_t lo_u = static_cast<uint32_t>(w_lo & 0x00FFu) |
                              (static_cast<uint32_t>(w_lo & 0xFF00u) << 8);
        const uint32_t hi_u = static_cast<uint32_t>(w_hi & 0x00FFu) |
                              (static_cast<uint32_t>(w_hi & 0xFF00u) << 8);
        const uint32_t mag01 = (lo_u & 0x007F007Fu) | 0x43004300u;
        const uint32_t sgn01 = (lo_u & 0x00800080u) | 0x43004300u;
        const uint32_t mag23 = (hi_u & 0x007F007Fu) | 0x43004300u;
        const uint32_t sgn23 = (hi_u & 0x00800080u) | 0x43004300u;
        const __nv_bfloat162 bf01 = __hmul2(
            __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&mag01),
                    *reinterpret_cast<const __nv_bfloat162*>(&sgn01)),
            sc_bf2);
        const __nv_bfloat162 bf23 = __hmul2(
            __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&mag23),
                    *reinterpret_cast<const __nv_bfloat162*>(&sgn23)),
            sc_bf2);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bf01);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bf23);
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          mma_bf16(acc[j][mt], ar[mt][0], ar[mt][1], ar[mt][2], ar[mt][3], b0, b1);
        }
      }
    }
    __syncthreads();
  }

  if constexpr (SPLIT_K > 1) {
    const size_t elem_stride = static_cast<size_t>(M) * N;
    float* p_out = partials + static_cast<size_t>(split_id) * elem_stride;
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int n = n_cta + (n_warp * kTiles + j) * 8 + 2 * t;
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const int r0 = m_warp_base + 16 * mt + g;
        const int r1 = r0 + 8;
        if (r0 < M) {
          *reinterpret_cast<float2*>(p_out + static_cast<size_t>(r0) * N + n) =
              make_float2(acc[j][mt][0], acc[j][mt][1]);
        }
        if (r1 < M) {
          *reinterpret_cast<float2*>(p_out + static_cast<size_t>(r1) * N + n) =
              make_float2(acc[j][mt][2], acc[j][mt][3]);
        }
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int n = n_cta + (n_warp * kTiles + j) * 8 + 2 * t;
      float b0 = 0.0f, b1 = 0.0f;
      if (bias != nullptr) {
        const float2 bv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + n));
        b0 = bv.x; b1 = bv.y;
      }
#pragma unroll
      for (int mt = 0; mt < kMt; ++mt) {
        const int r0 = m_warp_base + 16 * mt + g;
        const int r1 = r0 + 8;
        if (r0 < M) {
          float v0 = acc[j][mt][0] * alpha + b0;
          float v1 = acc[j][mt][1] * alpha + b1;
          if (residual != nullptr) {
            const float2 rv = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r0) * N + n));
            v0 += rv.x; v1 += rv.y;
          }
          if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
            v0 = apply_skinny_epi(v0, epilogue);
            v1 = apply_skinny_epi(v1, epilogue);
          }
          *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r0) * N + n) =
              pack_bf16x2(v0, v1);
        }
        if (r1 < M) {
          float v0 = acc[j][mt][2] * alpha + b0;
          float v1 = acc[j][mt][3] * alpha + b1;
          if (residual != nullptr) {
            const float2 rv = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r1) * N + n));
            v0 += rv.x; v1 += rv.y;
          }
          if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
            v0 = apply_skinny_epi(v0, epilogue);
            v1 = apply_skinny_epi(v1, epilogue);
          }
          *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r1) * N + n) =
              pack_bf16x2(v0, v1);
        }
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

template <int BM_V, int BN_V, bool E8_V, int SK_V>
inline int launch_w8a16_int8_b32_fast_impl(
    const __nv_bfloat16* A,
    const uint8_t* W,
    const void* scale_or_sfb,
    const __nv_bfloat16* bias,
    const __nv_bfloat16* res,
    __nv_bfloat16* out,
    float alpha,
    int sf_layout,
    int64_t M,
    int64_t N,
    int64_t K,
    int epilogue,
    int enable_pdl,
    cudaStream_t st) {
  constexpr size_t kSmem =
      2ULL * ((static_cast<size_t>(BM_V) * (64 + 8) * 2ULL) +
              (static_cast<size_t>(BN_V) * (64 + 16)) +
              (static_cast<size_t>(BN_V) * 2ULL * 2ULL));
  if (kSmem > 48ULL * 1024ULL) {
    cudaFuncSetAttribute(
        w8a16_int8_b32_fast_kernel<BM_V, BN_V, 64, E8_V, SK_V>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmem));
  }
  float* partials = (SK_V > 1) ? ws_state().partials : nullptr;
  const int gy = static_cast<int>((M + BM_V - 1) / BM_V);
  cudaError_t err = laser_hal::launch_with_pdl(
      w8a16_int8_b32_fast_kernel<BM_V, BN_V, 64, E8_V, SK_V>,
      dim3(static_cast<unsigned>(N / BN_V), static_cast<unsigned>(gy), static_cast<unsigned>(SK_V)),
      dim3(256), kSmem, st, enable_pdl,
      A, W, scale_or_sfb, bias, res, out, partials, alpha, sf_layout,
      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), epilogue);
  if (err != cudaSuccess || SK_V == 1) return static_cast<int>(err);
  const size_t pairs = (static_cast<size_t>(M) * static_cast<size_t>(N)) >> 1;
  const int r_blocks = static_cast<int>(std::min<size_t>((pairs + 255) / 256, 4096));
  return static_cast<int>(laser_hal::launch_with_pdl(
      reduce_partials_bf16_epilogue_kernel, dim3(r_blocks), dim3(256), 0, st, enable_pdl,
      partials, bias, res, out, SK_V, static_cast<int>(M), static_cast<int>(N), alpha, epilogue));
}

template <int BM, int BN, int BK, bool SF_IS_E8M0>
__global__ void __launch_bounds__(256) w8a16_int8_b32_tiled_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ W,
    const void* __restrict__ scale_or_sfb,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out_bf16,
    float alpha,
    int sf_layout,
    int M,
    int N,
    int K,
    int epilogue = LASER_EPILOGUE_NONE) {
  static_assert(BK == 64 && BN == 64 && (BM == 32 || BM == 64));
  constexpr int kNW = 4;
  constexpr int kHalfRows = BM / 2;
  constexpr int kMt = kHalfRows / 16;
  constexpr int kTiles = BN / (kNW * 8);
  constexpr int kALd = BK + 8;
  constexpr int kBLd = BK + 16;
  __shared__ __align__(16) __nv_bfloat16 sa[2][BM * kALd];
  __shared__ __align__(16) uint8_t sb[2][BN * kBLd];
  __shared__ __align__(16) uint16_t ssf[2][BN * 2];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int m_half = warp >> 2;
  const int n_warp = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_cta = blockIdx.x * BN;
  const int m_base = blockIdx.y * BM;
  const int m_warp_base = m_base + m_half * kHalfRows;
  const int num_k_blks = K >> 5;

  auto issue_a_stage = [&](int stage, int k_base) {
    constexpr int kVecsPerRow = BK / 8;
    constexpr int kTotalVecs = BM * kVecsPerRow;
#pragma unroll
    for (int idx = threadIdx.x; idx < kTotalVecs; idx += 256) {
      const int r = idx / kVecsPerRow;
      const int c = (idx % kVecsPerRow) * 8;
      const int gm = m_base + r;
      const bool valid = (gm < M);
      cp_async_zfill_16(
          sa[stage] + r * kALd + c,
          valid ? (A + static_cast<size_t>(gm) * K + k_base + c) : A,
          valid);
    }
  };

  auto issue_b_stage = [&](int stage, int k_base) {
    // 64 rows * (64 B / 16 B) = 256 vectors -> 1 vector per thread
    const int r = threadIdx.x >> 2;
    const int c = (threadIdx.x & 3) * 16;
    cp_async_ca_16(
        sb[stage] + r * kBLd + c,
        W + static_cast<size_t>(n_cta + r) * K + k_base + c);
  };

  auto load_sf_stage = [&](int stage, int k_base) {
    if (threadIdx.x < BN * 2) {
      const int rn = threadIdx.x >> 1;
      const int kb = (k_base >> 5) + (threadIdx.x & 1);
      if constexpr (SF_IS_E8M0) {
        ssf[stage][threadIdx.x] = static_cast<uint16_t>(
            read_sf_any(static_cast<const uint8_t*>(scale_or_sfb), n_cta + rn, kb, num_k_blks, sf_layout));
      } else {
        ssf[stage][threadIdx.x] =
            read_sf_u16_any(static_cast<const uint16_t*>(scale_or_sfb), n_cta + rn, kb, num_k_blks, sf_layout);
      }
    }
  };

  // Preload iter-0 static weights & block scales BEFORE pdl_wait()
  issue_b_stage(0, 0);
  asm volatile("cp.async.commit_group;\n" ::);
  load_sf_stage(0, 0);

  pdl_wait();

  issue_a_stage(0, 0);
  asm volatile("cp.async.commit_group;\n" ::);
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();

  float acc[kTiles][kMt][4];
#pragma unroll
  for (int j = 0; j < kTiles; ++j)
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[j][mt][e] = 0.0f;

  int stage = 0;
  for (int k_cta = 0; k_cta < K; k_cta += BK) {
    const bool has_next = (k_cta + BK < K);
    if (has_next) {
      issue_a_stage(stage ^ 1, k_cta + BK);
      issue_b_stage(stage ^ 1, k_cta + BK);
      asm volatile("cp.async.commit_group;\n" ::);
      load_sf_stage(stage ^ 1, k_cta + BK);
    }

    uint32_t ar[2 * kMt][8];
#pragma unroll
    for (int rr = 0; rr < 2 * kMt; ++rr) {
      const __nv_bfloat16* p = sa[stage] + (m_half * kHalfRows + g + 8 * rr) * kALd + 16 * t;
      const uint4 v0 = *reinterpret_cast<const uint4*>(p);
      const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
      ar[rr][0] = v0.x; ar[rr][1] = v0.y; ar[rr][2] = v0.z; ar[rr][3] = v0.w;
      ar[rr][4] = v1.x; ar[rr][5] = v1.y; ar[rr][6] = v1.z; ar[rr][7] = v1.w;
    }
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const int n_local = (n_warp * kTiles + j) * 8 + g;
      const uint4 wv4 = *reinterpret_cast<const uint4*>(sb[stage] + n_local * kBLd + 16 * t);
      const uint16_t raw_sc = ssf[stage][n_local * 2 + (t >> 1)];
      const float sc = SF_IS_E8M0
          ? decode_e8m0(static_cast<uint8_t>(raw_sc))
          : __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw_sc));
      const uint32_t wv[4] = {wv4.x, wv4.y, wv4.z, wv4.w};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t b0 = i8x2_bf16x2_scaled(wv[s], 0, sc);
        const uint32_t b1 = i8x2_bf16x2_scaled(wv[s], 2, sc);
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) {
          mma_bf16(acc[j][mt],
                   ar[2 * mt][2 * s], ar[2 * mt + 1][2 * s],
                   ar[2 * mt][2 * s + 1], ar[2 * mt + 1][2 * s + 1],
                   b0, b1);
        }
      }
    }

    if (has_next) {
      asm volatile("cp.async.wait_group 0;\n" ::);
      __syncthreads();
      stage ^= 1;
    }
  }

#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    const int n = n_cta + (n_warp * kTiles + j) * 8 + 2 * t;
    float b0 = 0.0f, b1 = 0.0f;
    if (bias != nullptr) {
      const float2 bv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + n));
      b0 = bv.x; b1 = bv.y;
    }
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const int r0 = m_warp_base + 16 * mt + g;
      const int r1 = r0 + 8;
      if (r0 < M) {
        float v0 = acc[j][mt][0] * alpha + b0;
        float v1 = acc[j][mt][1] * alpha + b1;
        if (residual != nullptr) {
          const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r0) * N + n));
          v0 += rv.x; v1 += rv.y;
        }
        if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
          v0 = apply_skinny_epi(v0, epilogue);
          v1 = apply_skinny_epi(v1, epilogue);
        }
        *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r0) * N + n) = pack_bf16x2(v0, v1);
      }
      if (r1 < M) {
        float v0 = acc[j][mt][2] * alpha + b0;
        float v1 = acc[j][mt][3] * alpha + b1;
        if (residual != nullptr) {
          const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(residual + static_cast<size_t>(r1) * N + n));
          v0 += rv.x; v1 += rv.y;
        }
        if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD) {
          v0 = apply_skinny_epi(v0, epilogue);
          v1 = apply_skinny_epi(v1, epilogue);
        }
        *reinterpret_cast<uint32_t*>(out_bf16 + static_cast<size_t>(r1) * N + n) = pack_bf16x2(v0, v1);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

template <int BN, int KC>
cudaError_t launch_w8a8_skinny_impl(
    const uint8_t* A, const uint8_t* B, const uint8_t* SFA, const uint8_t* SFB,
    const __nv_bfloat16* bias, const __nv_bfloat16* residual,
    __nv_bfloat16* out, int M, int N, int K, float alpha, int sf_layout, int epilogue,
    int enable_pdl, cudaStream_t stream) {
  const int splits = K / KC;
  const bool small_m = (M <= 16) || (M <= 48 && K >= 4096 && N <= 2048);
  const int m_slices = small_m ? ((M + 15) / 16) : ((M + 31) / 32);
  const dim3 grid(N / BN, splits, m_slices);
  const dim3 block(128);
  if (splits == 1) {
    if (small_m) {
      return laser_hal::launch_with_pdl(
          w8a8_mxfp8_skinny_kernel<16, BN, KC, 0>, grid, block, 0, stream, enable_pdl,
          A, B, SFA, SFB, bias, residual, nullptr, out, alpha, sf_layout, epilogue, M, N, K);
    }
    return laser_hal::launch_with_pdl(
        w8a8_mxfp8_skinny_kernel<32, BN, KC, 0>, grid, block, 0, stream, enable_pdl,
        A, B, SFA, SFB, bias, residual, nullptr, out, alpha, sf_layout, epilogue, M, N, K);
  }
  const int w8a8_cl_max = small_m ? 8 : 4;
  if (splits >= 2 && splits <= w8a8_cl_max) {
#define LAUNCH_W8A8_CL(S_CONST)                                                                           \
    do {                                                                                                  \
      if (small_m) {                                                                                      \
        return laser_hal::launch_with_pdl(                                                                \
            w8a8_mxfp8_skinny_cluster_kernel<16, BN, KC, S_CONST>,                                        \
            grid, block, 0, stream, enable_pdl,                                                           \
            A, B, SFA, SFB, bias, residual, nullptr, out, alpha, sf_layout, epilogue, M, N, K);           \
      }                                                                                                   \
      return laser_hal::launch_with_pdl(                                                                  \
          w8a8_mxfp8_skinny_cluster_kernel<32, BN, KC, S_CONST>,                                          \
          grid, block, 0, stream, enable_pdl,                                                             \
          A, B, SFA, SFB, bias, residual, nullptr, out, alpha, sf_layout, epilogue, M, N, K);             \
    } while (0)
    switch (splits) {
      case 2: LAUNCH_W8A8_CL(2);
      case 3: LAUNCH_W8A8_CL(3);
      case 4: LAUNCH_W8A8_CL(4);
      case 5: LAUNCH_W8A8_CL(5);
      case 6: LAUNCH_W8A8_CL(6);
      case 7: LAUNCH_W8A8_CL(7);
      case 8: LAUNCH_W8A8_CL(8);
      default: break;
    }
#undef LAUNCH_W8A8_CL
  }
  if (!ensure_ws_ready(stream)) return cudaErrorMemoryAllocation;
  float* partials = ws_state().partials;
  cudaError_t err = small_m
      ? laser_hal::launch_with_pdl(
            w8a8_mxfp8_skinny_kernel<16, BN, KC, 1>, grid, block, 0, stream, enable_pdl,
            A, B, SFA, SFB, nullptr, nullptr, partials, nullptr, alpha, sf_layout, epilogue, M, N, K)
      : laser_hal::launch_with_pdl(
            w8a8_mxfp8_skinny_kernel<32, BN, KC, 1>, grid, block, 0, stream, enable_pdl,
            A, B, SFA, SFB, nullptr, nullptr, partials, nullptr, alpha, sf_layout, epilogue, M, N, K);
  if (err != cudaSuccess) return err;
  const size_t pairs = (static_cast<size_t>(M) * N) >> 1;
  const int r_blocks = static_cast<int>(std::min<size_t>((pairs + 255) / 256, 4096));
  return laser_hal::launch_with_pdl(
      reduce_partials_bf16_epilogue_kernel,
      dim3(r_blocks), dim3(256), 0, stream, enable_pdl,
      partials, bias, residual, out, splits, M, N, alpha, epilogue);
}

}  // namespace
}  // namespace curated_gemm
}  // namespace laser_hal

extern "C" {

void laser_curated_init_workspaces(int device_id) {
  laser_hal::curated_gemm::init_ws_impl(device_id);
  laser_curated_init_attn_gdn_workspaces(device_id);
}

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
    void* stream) {
  using namespace laser_hal::curated_gemm;
  if (!a_bf16 || !w_fp4 || !sfb || !out_bf16 || M < 1 || N < 1 || K < 1) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  static const int kW4Cfgs[][2] = {{32, 256}, {32, 512}, {64, 256}, {64, 512}, {128, 256}, {32, 1024}};
  int bn = 0, kc = 0;
  const bool aligned_fast =
      ((reinterpret_cast<uintptr_t>(a_bf16) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(w_fp4) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(out_bf16) & 3) == 0) &&
      (bias_bf16 == nullptr || (reinterpret_cast<uintptr_t>(bias_bf16) & 3) == 0) &&
      (residual_bf16 == nullptr || (reinterpret_cast<uintptr_t>(residual_bf16) & 3) == 0);
  const auto* A = static_cast<const __nv_bfloat16*>(a_bf16);
  const auto* W = static_cast<const uint8_t*>(w_fp4);
  const auto* SF = static_cast<const uint8_t*>(sfb);
  const auto* bias = static_cast<const __nv_bfloat16*>(bias_bf16);
  const auto* res = static_cast<const __nv_bfloat16*>(residual_bf16);
  auto* out = static_cast<__nv_bfloat16*>(out_bf16);

  if (M > 64) {
    if (aligned_fast && (K % 128) == 0 && (N % 32) == 0) {
      const int sm_cnt = get_sm_count();
      const int m64_tiles = static_cast<int>((M + 63) / 64);
      if ((N % 64) == 0 && m64_tiles * static_cast<int>(N / 64) >= sm_cnt) {
        return static_cast<int>(laser_hal::launch_with_pdl(
            w4a16_kloop64_kernel<64, 128>,
            dim3(static_cast<unsigned>(N / 64), static_cast<unsigned>(m64_tiles)),
            dim3(256), 0, st, enable_pdl,
            A, W, SF, bias, res, out, alpha, sf_layout,
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), epilogue));
      }
      const int m_tiles = static_cast<int>((M + 31) / 32);
      const bool use_bn64 = ((N % 64) == 0) && (m_tiles * static_cast<int>(N / 64) >= sm_cnt);
      if (use_bn64) {
        return static_cast<int>(laser_hal::launch_with_pdl(
            w4a16_kloop_kernel<64, 128>,
            dim3(static_cast<unsigned>(N / 64), static_cast<unsigned>(m_tiles)),
            dim3(128), 0, st, enable_pdl,
            A, W, SF, bias, res, out, alpha, sf_layout,
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), epilogue));
      }
      return static_cast<int>(laser_hal::launch_with_pdl(
          w4a16_kloop_kernel<32, 128>,
          dim3(static_cast<unsigned>(N / 32), static_cast<unsigned>(m_tiles)),
          dim3(128), 0, st, enable_pdl,
          A, W, SF, bias, res, out, alpha, sf_layout,
          static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), epilogue));
    }
  } else if (aligned_fast && (K % 128) == 0 && (N % 32) == 0 && (N % 2) == 0) {
    pick_skinny_cfg(M, N, K, get_sm_count(), kW4Cfgs, 6, &bn, &kc, 512);
  }

  if (bn == 32 && kc == 256) return static_cast<int>(launch_w4a16_skinny_impl<32, 256>(A, W, SF, bias, res, out, M, N, K, alpha, sf_layout, epilogue, enable_pdl, st));
  if (bn == 32 && kc == 512) return static_cast<int>(launch_w4a16_skinny_impl<32, 512>(A, W, SF, bias, res, out, M, N, K, alpha, sf_layout, epilogue, enable_pdl, st));
  if (bn == 64 && kc == 256) return static_cast<int>(launch_w4a16_skinny_impl<64, 256>(A, W, SF, bias, res, out, M, N, K, alpha, sf_layout, epilogue, enable_pdl, st));
  if (bn == 64 && kc == 512) return static_cast<int>(launch_w4a16_skinny_impl<64, 512>(A, W, SF, bias, res, out, M, N, K, alpha, sf_layout, epilogue, enable_pdl, st));
  if (bn == 128 && kc == 256) return static_cast<int>(launch_w4a16_skinny_impl<128, 256>(A, W, SF, bias, res, out, M, N, K, alpha, sf_layout, epilogue, enable_pdl, st));
  if (bn == 32 && kc == 1024) return static_cast<int>(launch_w4a16_skinny_impl<32, 1024>(A, W, SF, bias, res, out, M, N, K, alpha, sf_layout, epilogue, enable_pdl, st));

  return static_cast<int>(laser_hal::launch_with_pdl(
      w4a16_skinny_fallback_kernel,
      dim3(static_cast<unsigned>((N + 3) / 4)),
      dim3(128),
      0,
      st,
      enable_pdl,
      A, W, SF, bias, res, out,
      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), alpha, sf_layout, epilogue));
}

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
    void* stream) {
  return laser_curated_w4a16_skinny_epi_sm120(
      a_bf16, w_fp4, sfb, bias_bf16, residual_bf16, out_bf16,
      M, N, K, alpha, sf_layout, LASER_EPILOGUE_NONE, enable_pdl, stream);
}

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
    void* stream) {
  using namespace laser_hal::curated_gemm;
  if (!a_bf16 || !w_q8 || !out_bf16 || M < 1 || N < 1 || K < 1) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if ((w_fmt == LASER_W8_FMT_MXFP8 || w_fmt == LASER_W8_FMT_INT8_B32 ||
       w_fmt == LASER_W8_FMT_INT8_B32_E8M0) &&
      !scale_or_sfb) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  static const int kW8Cfgs[][2] = {
      {32, 128}, {32, 256}, {32, 512}, {64, 256}, {64, 512}, {128, 256}, {32, 1024}};
  int bn = 0, kc = 0;
  const bool aligned_fast =
      ((reinterpret_cast<uintptr_t>(a_bf16) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(w_q8) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(out_bf16) & 3) == 0) &&
      (bias_bf16 == nullptr || (reinterpret_cast<uintptr_t>(bias_bf16) & 3) == 0) &&
      (residual_bf16 == nullptr || (reinterpret_cast<uintptr_t>(residual_bf16) & 3) == 0);
  const auto* A = static_cast<const __nv_bfloat16*>(a_bf16);
  const auto* W = static_cast<const uint8_t*>(w_q8);
  const auto* bias = static_cast<const __nv_bfloat16*>(bias_bf16);
  const auto* res = static_cast<const __nv_bfloat16*>(residual_bf16);
  auto* out = static_cast<__nv_bfloat16*>(out_bf16);

  if (M > 64) {
    if (aligned_fast && (K % 64) == 0 && (N % 32) == 0) {
      const int sm_cnt = get_sm_count();
      const int m64_tiles = static_cast<int>((M + 63) / 64);
      const int m_tiles = static_cast<int>((M + 31) / 32);
      if ((w_fmt == LASER_W8_FMT_INT8_B32 || w_fmt == LASER_W8_FMT_INT8_B32_E8M0) && (N % 64) == 0) {
        if (laser_curated_w8a16_int8_b32_tma_sm120(
                a_bf16, w_q8, scale_or_sfb, bias_bf16, residual_bf16, out_bf16,
                M, N, K, w_fmt, alpha, sf_layout, epilogue, enable_pdl, stream) == static_cast<int>(cudaSuccess)) {
          return 0;
        }
        const bool is_e8m0 = (w_fmt == LASER_W8_FMT_INT8_B32_E8M0);
        const bool sf_aligned4 = ((reinterpret_cast<uintptr_t>(scale_or_sfb) & 3) == 0);
        if (sf_aligned4) {
          const bool prefer_bm32 = (M <= 128) || (m64_tiles * static_cast<int>(N / 64) < sm_cnt);
          const int best_bn = (!prefer_bm32 && (N % 128) == 0 && (m64_tiles * static_cast<int>(N / 128) >= sm_cnt)) ? 128 : 64;
          const int cur_mtiles = prefer_bm32 ? m_tiles : m64_tiles;
          const int base_ctas = cur_mtiles * static_cast<int>(N / best_bn);
          const int total_k_tiles = static_cast<int>(K / 64);
          int split_k = 1;
          if (base_ctas <= sm_cnt && total_k_tiles >= 16 &&
              ensure_ws_ready(st) &&
              static_cast<size_t>(M) * static_cast<size_t>(N) * 4ULL * sizeof(float) <= kPartialsWsBytes) {
            if (base_ctas * 4 <= sm_cnt * 3 && total_k_tiles >= 32) split_k = 4;
            else if (base_ctas * 2 <= sm_cnt * 3) split_k = 2;
          }
          if (split_k == 1 && base_ctas <= sm_cnt * 2 && K >= 2048 &&
              ensure_ws_ready(st) &&
              static_cast<size_t>(M) * static_cast<size_t>(N) * 2ULL * sizeof(float) <= kPartialsWsBytes) {
            split_k = 2;
          }
#define LAUNCH_INT8_FAST(BM_V, BN_V, E8_V, SK_V)                                            \
  launch_w8a16_int8_b32_fast_impl<BM_V, BN_V, E8_V, SK_V>(                                 \
      A, W, scale_or_sfb, bias, res, out, alpha, sf_layout, M, N, K, epilogue, enable_pdl, st)
          if (is_e8m0) {
            if (prefer_bm32) {
              if (split_k == 1) return LAUNCH_INT8_FAST(32, 64, true, 1);
              if (split_k == 2) return LAUNCH_INT8_FAST(32, 64, true, 2);
              return LAUNCH_INT8_FAST(32, 64, true, 4);
            }
            if (best_bn == 128) {
              if (split_k == 1) return LAUNCH_INT8_FAST(64, 128, true, 1);
              if (split_k == 2) return LAUNCH_INT8_FAST(64, 128, true, 2);
              return LAUNCH_INT8_FAST(64, 128, true, 4);
            }
            if (split_k == 1) return LAUNCH_INT8_FAST(64, 64, true, 1);
            if (split_k == 2) return LAUNCH_INT8_FAST(64, 64, true, 2);
            return LAUNCH_INT8_FAST(64, 64, true, 4);
          } else {
            if (prefer_bm32) {
              if (split_k == 1) return LAUNCH_INT8_FAST(32, 64, false, 1);
              if (split_k == 2) return LAUNCH_INT8_FAST(32, 64, false, 2);
              return LAUNCH_INT8_FAST(32, 64, false, 4);
            }
            if (best_bn == 128) {
              if (split_k == 1) return LAUNCH_INT8_FAST(64, 128, false, 1);
              if (split_k == 2) return LAUNCH_INT8_FAST(64, 128, false, 2);
              return LAUNCH_INT8_FAST(64, 128, false, 4);
            }
            if (split_k == 1) return LAUNCH_INT8_FAST(64, 64, false, 1);
            if (split_k == 2) return LAUNCH_INT8_FAST(64, 64, false, 2);
            return LAUNCH_INT8_FAST(64, 64, false, 4);
          }
#undef LAUNCH_INT8_FAST
        }
        const bool prefer_bm32 = (M <= 160) || (m64_tiles * static_cast<int>(N / 64) < sm_cnt);
        if (prefer_bm32) {
          if (is_e8m0) {
            return static_cast<int>(laser_hal::launch_with_pdl(
                w8a16_int8_b32_tiled_kernel<32, 64, 64, true>,
                dim3(static_cast<unsigned>(N / 64), static_cast<unsigned>(m_tiles)),
                dim3(256), 0, st, enable_pdl,
                A, W, scale_or_sfb, bias, res, out, alpha, sf_layout,
                static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), epilogue));
          }
          return static_cast<int>(laser_hal::launch_with_pdl(
              w8a16_int8_b32_tiled_kernel<32, 64, 64, false>,
              dim3(static_cast<unsigned>(N / 64), static_cast<unsigned>(m_tiles)),
              dim3(256), 0, st, enable_pdl,
              A, W, scale_or_sfb, bias, res, out, alpha, sf_layout,
              static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), epilogue));
        }
        if (is_e8m0) {
          return static_cast<int>(laser_hal::launch_with_pdl(
              w8a16_int8_b32_tiled_kernel<64, 64, 64, true>,
              dim3(static_cast<unsigned>(N / 64), static_cast<unsigned>(m64_tiles)),
              dim3(256), 0, st, enable_pdl,
              A, W, scale_or_sfb, bias, res, out, alpha, sf_layout,
              static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), epilogue));
        }
        return static_cast<int>(laser_hal::launch_with_pdl(
            w8a16_int8_b32_tiled_kernel<64, 64, 64, false>,
            dim3(static_cast<unsigned>(N / 64), static_cast<unsigned>(m64_tiles)),
            dim3(256), 0, st, enable_pdl,
            A, W, scale_or_sfb, bias, res, out, alpha, sf_layout,
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), epilogue));
      }
      const bool use_k64 = ((N % 64) == 0) && (m64_tiles * static_cast<int>(N / 64) >= sm_cnt);
      const bool use_bn64 = ((N % 64) == 0) && (m_tiles * static_cast<int>(N / 64) >= sm_cnt);
      auto launch_kloop_fmt = [&](auto fmt_const) -> int {
        constexpr int FMT_V = decltype(fmt_const)::value;
        if (use_k64) {
          return static_cast<int>(laser_hal::launch_with_pdl(
              w8a16_kloop64_kernel<64, 64, FMT_V>,
              dim3(static_cast<unsigned>(N / 64), static_cast<unsigned>(m64_tiles)),
              dim3(256), 0, st, enable_pdl,
              A, W, scale_or_sfb, bias, res, out, alpha, sf_layout,
              static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), epilogue));
        }
        if (use_bn64) {
          return static_cast<int>(laser_hal::launch_with_pdl(
              w8a16_kloop_kernel<64, 64, FMT_V>,
              dim3(static_cast<unsigned>(N / 64), static_cast<unsigned>(m_tiles)),
              dim3(128), 0, st, enable_pdl,
              A, W, scale_or_sfb, bias, res, out, alpha, sf_layout,
              static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), epilogue));
        }
        return static_cast<int>(laser_hal::launch_with_pdl(
            w8a16_kloop_kernel<32, 64, FMT_V>,
            dim3(static_cast<unsigned>(N / 32), static_cast<unsigned>(m_tiles)),
            dim3(128), 0, st, enable_pdl,
            A, W, scale_or_sfb, bias, res, out, alpha, sf_layout,
            static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), epilogue));
      };
      if (w_fmt == LASER_W8_FMT_INT8) return launch_kloop_fmt(std::integral_constant<int, LASER_W8_FMT_INT8>{});
      if (w_fmt == LASER_W8_FMT_MXFP8) return launch_kloop_fmt(std::integral_constant<int, LASER_W8_FMT_MXFP8>{});
      if (w_fmt == LASER_W8_FMT_FP8) return launch_kloop_fmt(std::integral_constant<int, LASER_W8_FMT_FP8>{});
      if (w_fmt == LASER_W8_FMT_INT8_B32) return launch_kloop_fmt(std::integral_constant<int, LASER_W8_FMT_INT8_B32>{});
      if (w_fmt == LASER_W8_FMT_INT8_B32_E8M0) return launch_kloop_fmt(std::integral_constant<int, LASER_W8_FMT_INT8_B32_E8M0>{});
    }
  } else if (aligned_fast && (K % 64) == 0 && (N % 32) == 0) {
    const int max_kc_w8 =
        (M > 32 && M <= 48 && K > 4096 && (K % 1024) == 0 && (K / 1024) <= 8) ? 1024 : 512;
    pick_skinny_cfg(M, N, K, get_sm_count(), kW8Cfgs, 7, &bn, &kc, max_kc_w8);
  }

#define DISPATCH_W8(FMT_CONST)                                                                                         \
  do {                                                                                                                 \
    if (bn == 32 && kc == 128)                                                                                         \
      return static_cast<int>(launch_w8a16_skinny_impl<32, 128, FMT_CONST>(A, W, scale_or_sfb, bias, res, out, M, N, K, alpha, sf_layout, epilogue, enable_pdl, st)); \
    if (bn == 32 && kc == 256)                                                                                         \
      return static_cast<int>(launch_w8a16_skinny_impl<32, 256, FMT_CONST>(A, W, scale_or_sfb, bias, res, out, M, N, K, alpha, sf_layout, epilogue, enable_pdl, st)); \
    if (bn == 32 && kc == 512)                                                                                         \
      return static_cast<int>(launch_w8a16_skinny_impl<32, 512, FMT_CONST>(A, W, scale_or_sfb, bias, res, out, M, N, K, alpha, sf_layout, epilogue, enable_pdl, st)); \
    if (bn == 64 && kc == 256)                                                                                         \
      return static_cast<int>(launch_w8a16_skinny_impl<64, 256, FMT_CONST>(A, W, scale_or_sfb, bias, res, out, M, N, K, alpha, sf_layout, epilogue, enable_pdl, st)); \
    if (bn == 64 && kc == 512)                                                                                         \
      return static_cast<int>(launch_w8a16_skinny_impl<64, 512, FMT_CONST>(A, W, scale_or_sfb, bias, res, out, M, N, K, alpha, sf_layout, epilogue, enable_pdl, st)); \
    if (bn == 128 && kc == 256)                                                                                        \
      return static_cast<int>(launch_w8a16_skinny_impl<128, 256, FMT_CONST>(A, W, scale_or_sfb, bias, res, out, M, N, K, alpha, sf_layout, epilogue, enable_pdl, st)); \
    if (bn == 32 && kc == 1024)                                                                                        \
      return static_cast<int>(launch_w8a16_skinny_impl<32, 1024, FMT_CONST>(A, W, scale_or_sfb, bias, res, out, M, N, K, alpha, sf_layout, epilogue, enable_pdl, st)); \
  } while (0)

  if (w_fmt == LASER_W8_FMT_INT8) DISPATCH_W8(LASER_W8_FMT_INT8);
  else if (w_fmt == LASER_W8_FMT_MXFP8) DISPATCH_W8(LASER_W8_FMT_MXFP8);
  else if (w_fmt == LASER_W8_FMT_FP8) DISPATCH_W8(LASER_W8_FMT_FP8);
  else if (w_fmt == LASER_W8_FMT_INT8_B32) DISPATCH_W8(LASER_W8_FMT_INT8_B32);
  else if (w_fmt == LASER_W8_FMT_INT8_B32_E8M0) DISPATCH_W8(LASER_W8_FMT_INT8_B32_E8M0);
#undef DISPATCH_W8

  return static_cast<int>(laser_hal::launch_with_pdl(
      w8a16_skinny_fallback_kernel,
      dim3(static_cast<unsigned>((N + 3) / 4)),
      dim3(128),
      0,
      st,
      enable_pdl,
      A, W, scale_or_sfb, bias, res, out,
      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), w_fmt, alpha, sf_layout, epilogue));
}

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
    void* stream) {
  return laser_curated_w8a16_skinny_epi_sm120(
      a_bf16, w_q8, scale_or_sfb, bias_bf16, residual_bf16, out_bf16,
      M, N, K, w_fmt, alpha, sf_layout, LASER_EPILOGUE_NONE, enable_pdl, stream);
}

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
    void* stream) {
  using namespace laser_hal::curated_gemm;
  if (!a_bf16 || !w_bf16 || !out_bf16 || M < 1 || M > 64 || N < 32 || K < 128 ||
      (N % 32) != 0 || (K % 128) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const bool aligned_fast =
      ((reinterpret_cast<uintptr_t>(a_bf16) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(w_bf16) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(out_bf16) & 3) == 0) &&
      (bias_bf16 == nullptr || (reinterpret_cast<uintptr_t>(bias_bf16) & 3) == 0) &&
      (residual_bf16 == nullptr || (reinterpret_cast<uintptr_t>(residual_bf16) & 3) == 0);
  if (!aligned_fast) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (M <= 32) {
    // Prefer xinfer smallm cp.async Cluster DSMEM path when BN=64 & KC=512 (or K=2048/1024/4096)
    // to eliminate register spill and handle MT=32 cleanly.
    int s_cl = (K >= 2048) ? ((K >= 4096) ? 8 : 4) : 2;
    if ((K % 512) == 0 && K >= 1024 && K <= 4096) {
      s_cl = static_cast<int>(K / 512);
    }
    const int kw = static_cast<int>(K / (s_cl * 4));
    int bn_sm = ((N % 64) == 0 && (N > 1024 || M > 16)) ? 64 : 32;
    const int mt_sm = (M > 16 && N >= 2560) ? 32 : 16;
    auto calc_sm_sm = [&](int b_try) -> size_t {
      const size_t xb = static_cast<size_t>(mt_sm) * (kw * 4 + 8) * 2;
      const size_t wb = static_cast<size_t>(b_try) * (kw * 4 + 8) * 2;
      const size_t rb = static_cast<size_t>(4) * mt_sm * (b_try + 8) * 4;
      return (rb <= xb + wb) ? (xb + wb) : (xb + wb + rb);
    };
    size_t smem_sm = calc_sm_sm(bn_sm);
    if (smem_sm > 96 * 1024 && bn_sm == 64 && (N % 32) == 0) {
      bn_sm = 32;
      smem_sm = calc_sm_sm(bn_sm);
    }
    if ((K % (s_cl * 4)) == 0 && (kw == 64 || kw == 128) && smem_sm <= 96 * 1024) {
      const dim3 g_sm(static_cast<unsigned>(N / bn_sm), static_cast<unsigned>(s_cl),
                      static_cast<unsigned>((M + mt_sm - 1) / mt_sm));
      auto launch_sm_cl = [&](auto* k_fn) -> int {
        if (smem_sm > 48 * 1024) {
          cudaFuncSetAttribute(k_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_sm));
        }
        return static_cast<int>(laser_hal::launch_with_pdl(
            k_fn, g_sm, dim3(128), smem_sm, st, enable_pdl,
            static_cast<const __nv_bfloat16*>(a_bf16),
            static_cast<const __nv_bfloat16*>(w_bf16),
            static_cast<const __nv_bfloat16*>(bias_bf16),
            static_cast<const __nv_bfloat16*>(residual_bf16),
            static_cast<__nv_bfloat16*>(out_bf16),
            alpha, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K)));
      };
#define DISPATCH_CP_CL(MT_V, BN_V, KW_V)                                                      \
      if (mt_sm == (MT_V) && bn_sm == (BN_V) && kw == (KW_V)) {                               \
        switch (s_cl) {                                                                       \
          case 2: return launch_sm_cl(bf16_smallm_cp_cluster_kernel<MT_V, BN_V, KW_V, 2>);    \
          case 3: return launch_sm_cl(bf16_smallm_cp_cluster_kernel<MT_V, BN_V, KW_V, 3>);    \
          case 4: return launch_sm_cl(bf16_smallm_cp_cluster_kernel<MT_V, BN_V, KW_V, 4>);    \
          case 5: return launch_sm_cl(bf16_smallm_cp_cluster_kernel<MT_V, BN_V, KW_V, 5>);    \
          case 6: return launch_sm_cl(bf16_smallm_cp_cluster_kernel<MT_V, BN_V, KW_V, 6>);    \
          case 7: return launch_sm_cl(bf16_smallm_cp_cluster_kernel<MT_V, BN_V, KW_V, 7>);    \
          case 8: return launch_sm_cl(bf16_smallm_cp_cluster_kernel<MT_V, BN_V, KW_V, 8>);    \
          default: break;                                                                     \
        }                                                                                     \
      }
      DISPATCH_CP_CL(16, 64, 128)
      DISPATCH_CP_CL(16, 32, 128)
      DISPATCH_CP_CL(32, 32, 128)
      if (mt_sm == 32 && bn_sm == 64 && kw == 128 && s_cl == 2) return launch_sm_cl(bf16_smallm_cp_cluster_kernel<32, 64, 128, 2>);
      if (mt_sm == 32 && bn_sm == 64 && kw == 128 && s_cl == 4) return launch_sm_cl(bf16_smallm_cp_cluster_kernel<32, 64, 128, 4>);
      if (mt_sm == 32 && bn_sm == 64 && kw == 64 && s_cl == 2) return launch_sm_cl(bf16_smallm_cp_cluster_kernel<32, 64, 64, 2>);
#undef DISPATCH_CP_CL
    }
  }
  static const int kBf16Cfgs[][2] = {{32, 128}, {32, 256}, {64, 128}, {64, 256}, {32, 512}};
  int bn = 0, kc = 0;
  pick_skinny_cfg(M, N, K, get_sm_count(), kBf16Cfgs, 5, &bn, &kc, 512);
  const auto* A = static_cast<const __nv_bfloat16*>(a_bf16);
  const auto* W = static_cast<const __nv_bfloat16*>(w_bf16);
  const auto* bias = static_cast<const __nv_bfloat16*>(bias_bf16);
  const auto* res = static_cast<const __nv_bfloat16*>(residual_bf16);
  auto* out = static_cast<__nv_bfloat16*>(out_bf16);
  if (bn == 32 && kc == 128) return static_cast<int>(launch_bf16_skinny_impl<32, 128>(A, W, bias, res, out, M, N, K, alpha, enable_pdl, st));
  if (bn == 32 && kc == 256) return static_cast<int>(launch_bf16_skinny_impl<32, 256>(A, W, bias, res, out, M, N, K, alpha, enable_pdl, st));
  if (bn == 64 && kc == 128) return static_cast<int>(launch_bf16_skinny_impl<64, 128>(A, W, bias, res, out, M, N, K, alpha, enable_pdl, st));
  if (bn == 64 && kc == 256) return static_cast<int>(launch_bf16_skinny_impl<64, 256>(A, W, bias, res, out, M, N, K, alpha, enable_pdl, st));
  if (bn == 32 && kc == 512) return static_cast<int>(launch_bf16_skinny_impl<32, 512>(A, W, bias, res, out, M, N, K, alpha, enable_pdl, st));
  return static_cast<int>(cudaErrorInvalidValue);
}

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
    void* stream) {
  using namespace laser_hal::curated_gemm;
  if (!a_ptr || !b_ptr || !out_bf16 || M < 1 || N < 1 || K < 1) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (precision_mode == LASER_PRECISION_NVFP4) {
    return static_cast<int>(launch_nvfp4_gemm_impl(
        a_ptr, b_ptr, sfa_ptr, sfb_ptr, bias_bf16, residual_bf16, out_bf16,
        M, N, K, sf_layout, alpha, enable_pdl, st));
  }
  if (precision_mode == LASER_PRECISION_MXFP8 || precision_mode == LASER_PRECISION_FP8) {
    return static_cast<int>(launch_fp8_mxfp8_gemm_impl(
        a_ptr, b_ptr, sfa_ptr, sfb_ptr, bias_bf16, residual_bf16, out_bf16,
        M, N, K, precision_mode, sf_layout, alpha, enable_pdl, st));
  }
  if (precision_mode == LASER_PRECISION_INT8 && sfa_ptr == nullptr && sfb_ptr != nullptr) {
    return laser_curated_w8a16_skinny_sm120(
        a_ptr, b_ptr, sfb_ptr, bias_bf16, residual_bf16, out_bf16,
        M, N, K, LASER_W8_FMT_INT8_B32, alpha, sf_layout, enable_pdl, stream);
  }
  return static_cast<int>(launch_bf16_streamk_or_fallback(
      a_ptr, b_ptr, bias_bf16, residual_bf16, out_bf16, M, N, K, alpha, enable_pdl, st));
}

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
    void* stream) {
  using namespace laser_hal::curated_gemm;
  if (!a_ptr || !b_ptr || !out_bf16 || M < 1 || N < 1 || K < 1) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (precision_mode == LASER_PRECISION_NVFP4) {
    return static_cast<int>(launch_nvfp4_gemm_impl(
        a_ptr, b_ptr, sfa_ptr, sfb_ptr, bias_bf16, residual_bf16, out_bf16,
        M, N, K, sf_layout, alpha, enable_pdl, st));
  }
  if (precision_mode == LASER_PRECISION_MXFP8 || precision_mode == LASER_PRECISION_FP8) {
    return static_cast<int>(launch_fp8_mxfp8_gemm_impl(
        a_ptr, b_ptr, sfa_ptr, sfb_ptr, bias_bf16, residual_bf16, out_bf16,
        M, N, K, precision_mode, sf_layout, alpha, enable_pdl, st));
  }
  if (precision_mode == LASER_PRECISION_INT8 && sfa_ptr == nullptr && sfb_ptr != nullptr) {
    return laser_curated_w8a16_skinny_sm120(
        a_ptr, b_ptr, sfb_ptr, bias_bf16, residual_bf16, out_bf16,
        M, N, K, LASER_W8_FMT_INT8_B32, alpha, sf_layout, enable_pdl, stream);
  }
  return static_cast<int>(launch_bf16_streamk_or_fallback(
      a_ptr, b_ptr, bias_bf16, residual_bf16, out_bf16, M, N, K, alpha, enable_pdl, st));
}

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
    void* stream) {
  using namespace laser_hal::curated_gemm;
  if (!a_fp8 || !b_fp8 || !sfa || !sfb || !out_bf16 || M < 1 || M > 64 ||
      N < 32 || K < 64 || (N % 32) != 0 || (K % 64) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD &&
      epilogue != LASER_EPILOGUE_GELU && epilogue != LASER_EPILOGUE_SILU) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const bool aligned_fast =
      ((reinterpret_cast<uintptr_t>(a_fp8) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(b_fp8) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(out_bf16) & 3) == 0) &&
      (bias_bf16 == nullptr || (reinterpret_cast<uintptr_t>(bias_bf16) & 3) == 0) &&
      (residual_bf16 == nullptr || (reinterpret_cast<uintptr_t>(residual_bf16) & 3) == 0);
  if (!aligned_fast) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  static const int kW8A8Cfgs[][2] = {
      {32, 64}, {32, 128}, {32, 256}, {32, 512}, {64, 128}, {64, 256}, {64, 512}, {128, 256}, {32, 1024}};
  int bn = 0, kc = 0;
  pick_skinny_cfg(M, N, K, get_sm_count(), kW8A8Cfgs, 9, &bn, &kc, 512);
  const auto* A = static_cast<const uint8_t*>(a_fp8);
  const auto* B = static_cast<const uint8_t*>(b_fp8);
  const auto* SFA = static_cast<const uint8_t*>(sfa);
  const auto* SFB = static_cast<const uint8_t*>(sfb);
  const auto* bias = static_cast<const __nv_bfloat16*>(bias_bf16);
  const auto* res = static_cast<const __nv_bfloat16*>(residual_bf16);
  auto* out = static_cast<__nv_bfloat16*>(out_bf16);
  const int m_i = static_cast<int>(M);
  const int n_i = static_cast<int>(N);
  const int k_i = static_cast<int>(K);
  if (bn == 32 && kc == 64) return static_cast<int>(launch_w8a8_skinny_impl<32, 64>(A, B, SFA, SFB, bias, res, out, m_i, n_i, k_i, alpha, sf_layout, epilogue, enable_pdl, st));
  if (bn == 32 && kc == 128) return static_cast<int>(launch_w8a8_skinny_impl<32, 128>(A, B, SFA, SFB, bias, res, out, m_i, n_i, k_i, alpha, sf_layout, epilogue, enable_pdl, st));
  if (bn == 32 && kc == 256) return static_cast<int>(launch_w8a8_skinny_impl<32, 256>(A, B, SFA, SFB, bias, res, out, m_i, n_i, k_i, alpha, sf_layout, epilogue, enable_pdl, st));
  if (bn == 32 && kc == 512) return static_cast<int>(launch_w8a8_skinny_impl<32, 512>(A, B, SFA, SFB, bias, res, out, m_i, n_i, k_i, alpha, sf_layout, epilogue, enable_pdl, st));
  if (bn == 64 && kc == 128) return static_cast<int>(launch_w8a8_skinny_impl<64, 128>(A, B, SFA, SFB, bias, res, out, m_i, n_i, k_i, alpha, sf_layout, epilogue, enable_pdl, st));
  if (bn == 64 && kc == 256) return static_cast<int>(launch_w8a8_skinny_impl<64, 256>(A, B, SFA, SFB, bias, res, out, m_i, n_i, k_i, alpha, sf_layout, epilogue, enable_pdl, st));
  if (bn == 64 && kc == 512) return static_cast<int>(launch_w8a8_skinny_impl<64, 512>(A, B, SFA, SFB, bias, res, out, m_i, n_i, k_i, alpha, sf_layout, epilogue, enable_pdl, st));
  if (bn == 128 && kc == 256) return static_cast<int>(launch_w8a8_skinny_impl<128, 256>(A, B, SFA, SFB, bias, res, out, m_i, n_i, k_i, alpha, sf_layout, epilogue, enable_pdl, st));
  if (bn == 32 && kc == 1024) return static_cast<int>(launch_w8a8_skinny_impl<32, 1024>(A, B, SFA, SFB, bias, res, out, m_i, n_i, k_i, alpha, sf_layout, epilogue, enable_pdl, st));
  return static_cast<int>(cudaErrorInvalidValue);
}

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
    void* stream) {
  using namespace laser_hal::curated_gemm;
  if (!a_ptr || !b_ptr || !epi_desc || !epi_desc->out || M < 1 || M > 64 || N < 32 || K < 64) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const int epi = epi_desc->epilogue;
  const bool is_glu = (epi == LASER_EPILOGUE_SWIGLU || epi == LASER_EPILOGUE_GEGLU);
  const bool is_res_norm = (epi == LASER_EPILOGUE_RMSNORM ||
                            epi == LASER_EPILOGUE_RES_RMSNORM ||
                            epi == LASER_EPILOGUE_RES_ADARMS);
  if (!is_glu && !is_res_norm) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (is_glu && ((N % 64) != 0)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (is_res_norm && ((N % 32) != 0 || N > 6144)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const bool quant_mx = (epi_desc->quantize_out == LASER_PRECISION_MXFP8);
  if (epi_desc->quantize_out != 0 && !quant_mx) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (quant_mx && !epi_desc->out_scale) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const bool aligned_ptrs =
      ((reinterpret_cast<uintptr_t>(a_ptr) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(b_ptr) & 15) == 0) &&
      (epi_desc->bias == nullptr || (reinterpret_cast<uintptr_t>(epi_desc->bias) & 3) == 0);
  if (!aligned_ptrs || (N % 32) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }

  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (!ensure_ws_ready(st)) return static_cast<int>(cudaErrorMemoryAllocation);
  float* partials = ws_state().partials;

  const int prec = epi_desc->precision_mode;
  const bool is_w8a8 = (prec == LASER_PRECISION_MXFP8 && epi_desc->mxfp8_inputs != 0);
  const bool is_w8a16 = ((prec == LASER_PRECISION_MXFP8 || prec == LASER_PRECISION_INT8) &&
                         epi_desc->mxfp8_inputs == 0);
  const bool is_w8_int8_b32 = (prec == LASER_PRECISION_INT8 && epi_desc->mxfp8_inputs == 0);
  const bool is_w4a16 = (prec == LASER_PRECISION_NVFP4 && epi_desc->mxfp8_inputs == 0);
  const bool is_bf16 = (prec == LASER_PRECISION_BF16);
  if (!is_w8a8 && !is_w8a16 && !is_w4a16 && !is_bf16) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if ((is_w8a16 || is_w4a16) && !sfb_ptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (is_w8a8 && (!sfa_ptr || !sfb_ptr)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }

  const int m_i = static_cast<int>(M);
  const int n_i = static_cast<int>(N);
  const int k_i = static_cast<int>(K);

  if (is_bf16 && is_glu && !quant_mx && M <= 32 && (N % 64) == 0 && (K % 256) == 0 &&
      (reinterpret_cast<uintptr_t>(epi_desc->out) & 3) == 0) {
    const int H_i = n_i >> 1;
    int s_cl = (k_i >= 4096) ? 8 : ((k_i >= 2048) ? 4 : 2);
    if ((k_i % 512) == 0 && k_i >= 1024 && k_i <= 4096) {
      s_cl = k_i / 512;
    }
    const int kw = k_i / (s_cl * 4);
    int bn_sm = ((H_i % 64) == 0 && (H_i > 1024 || M > 16)) ? 64 : 32;
    const int mt_sm = (M > 16 && H_i >= 2048) ? 32 : 16;
    auto calc_glu_sm = [&](int b_try) -> size_t {
      const size_t xb = static_cast<size_t>(mt_sm) * (kw * 4 + 8) * 2;
      const size_t wb = static_cast<size_t>(b_try) * (kw * 4 + 8) * 2;
      const size_t rb = static_cast<size_t>(2) * 4 * mt_sm * (b_try + 8) * 4;
      return (rb <= xb + wb) ? (xb + wb) : (xb + wb + rb);
    };
    size_t smem_sm = calc_glu_sm(bn_sm);
    if (smem_sm > 96 * 1024 && bn_sm == 64 && (H_i % 32) == 0) {
      bn_sm = 32;
      smem_sm = calc_glu_sm(bn_sm);
    }
    if ((k_i % (s_cl * 4)) == 0 && (kw == 64 || kw == 128) && smem_sm <= 96 * 1024) {
      const dim3 g_sm(static_cast<unsigned>(H_i / bn_sm), static_cast<unsigned>(s_cl),
                      static_cast<unsigned>((m_i + mt_sm - 1) / mt_sm));
      const int is_geglu = (epi == LASER_EPILOGUE_GEGLU) ? 1 : 0;
      const auto* A = static_cast<const __nv_bfloat16*>(a_ptr);
      const auto* W = static_cast<const __nv_bfloat16*>(b_ptr);
      const auto* bias_p = (epi_desc->has_bias && epi_desc->bias)
                               ? static_cast<const __nv_bfloat16*>(epi_desc->bias) : nullptr;
      const float eff_alpha = (epi_desc->alpha != 0.0f) ? epi_desc->alpha : 1.0f;
      auto launch_glu_cl = [&](auto* k_fn) -> int {
        if (smem_sm > 48 * 1024) {
          cudaFuncSetAttribute(k_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_sm));
        }
        return static_cast<int>(laser_hal::launch_with_pdl(
            k_fn, g_sm, dim3(128), smem_sm, st, enable_pdl,
            A, W, bias_p, static_cast<__nv_bfloat16*>(epi_desc->out),
            eff_alpha, m_i, H_i, k_i, is_geglu));
      };
#define DISPATCH_GLU_CL(MT_V, BN_V, KW_V)                                                      \
      if (mt_sm == (MT_V) && bn_sm == (BN_V) && kw == (KW_V)) {                                \
        switch (s_cl) {                                                                        \
          case 2: return launch_glu_cl(bf16_smallm_glu_cluster_kernel<MT_V, BN_V, KW_V, 2>);   \
          case 3: return launch_glu_cl(bf16_smallm_glu_cluster_kernel<MT_V, BN_V, KW_V, 3>);   \
          case 4: return launch_glu_cl(bf16_smallm_glu_cluster_kernel<MT_V, BN_V, KW_V, 4>);   \
          case 5: return launch_glu_cl(bf16_smallm_glu_cluster_kernel<MT_V, BN_V, KW_V, 5>);   \
          case 6: return launch_glu_cl(bf16_smallm_glu_cluster_kernel<MT_V, BN_V, KW_V, 6>);   \
          case 7: return launch_glu_cl(bf16_smallm_glu_cluster_kernel<MT_V, BN_V, KW_V, 7>);   \
          case 8: return launch_glu_cl(bf16_smallm_glu_cluster_kernel<MT_V, BN_V, KW_V, 8>);   \
          default: break;                                                                      \
        }                                                                                      \
      }
      DISPATCH_GLU_CL(16, 64, 128)
      DISPATCH_GLU_CL(16, 32, 128)
      DISPATCH_GLU_CL(32, 32, 128)
      if (mt_sm == 32 && bn_sm == 64 && kw == 128 && s_cl == 2) return launch_glu_cl(bf16_smallm_glu_cluster_kernel<32, 64, 128, 2>);
      if (mt_sm == 32 && bn_sm == 64 && kw == 128 && s_cl == 4) return launch_glu_cl(bf16_smallm_glu_cluster_kernel<32, 64, 128, 4>);
      if (mt_sm == 32 && bn_sm == 64 && kw == 64 && s_cl == 2) return launch_glu_cl(bf16_smallm_glu_cluster_kernel<32, 64, 64, 2>);
      if (mt_sm == 16 && bn_sm == 32 && kw == 64 && s_cl == 2) return launch_glu_cl(bf16_smallm_glu_cluster_kernel<16, 32, 64, 2>);
#undef DISPATCH_GLU_CL
    }
  }

  int bn = 0, kc = 0;
  if (is_w4a16) {
    if ((K % 128) != 0) return static_cast<int>(cudaErrorInvalidValue);
    static const int kW4Cfgs[][2] = {{32, 256}, {32, 512}, {64, 256}, {64, 512}, {128, 256}};
    pick_skinny_cfg(M, N, K, get_sm_count(), kW4Cfgs, 5, &bn, &kc, 512, false);
  } else if (is_w8a16) {
    if ((K % 64) != 0) return static_cast<int>(cudaErrorInvalidValue);
    static const int kW8Cfgs[][2] = {
        {32, 128}, {32, 256}, {32, 512}, {64, 256}, {64, 512}, {128, 256}, {32, 1024}};
    const int max_kc_w8 =
        (M > 32 && M <= 48 && K > 4096 && (K % 1024) == 0 && (K / 1024) <= 8) ? 1024 : 512;
    pick_skinny_cfg(M, N, K, get_sm_count(), kW8Cfgs, 7, &bn, &kc, max_kc_w8, false);
  } else if (is_w8a8) {
    if ((K % 64) != 0) return static_cast<int>(cudaErrorInvalidValue);
    static const int kW8A8Cfgs[][2] = {
        {32, 64}, {32, 128}, {32, 256}, {32, 512}, {64, 128}, {64, 256}, {64, 512}, {128, 256}};
    pick_skinny_cfg(M, N, K, get_sm_count(), kW8A8Cfgs, 8, &bn, &kc, 512, false);
  } else {
    if ((K % 128) != 0) return static_cast<int>(cudaErrorInvalidValue);
    static const int kBf16Cfgs[][2] = {{32, 128}, {32, 256}, {64, 128}, {64, 256}, {32, 512}, {64, 512}};
    pick_skinny_cfg(M, N, K, get_sm_count(), kBf16Cfgs, 6, &bn, &kc, 512, false);
  }
  if (bn == 0 || kc == 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }

  const int splits = k_i / kc;
  const int row_tile = (m_i <= 16) ? 16 : ((m_i <= 32) ? 32 : ((m_i <= 48) ? 48 : 64));
  const int m_slices = (m_i + row_tile - 1) / row_tile;
  const dim3 grid(n_i / bn, splits, m_slices);
  const dim3 block(128);
  const float eff_alpha =
      ((epi_desc->alpha != 0.0f) ? epi_desc->alpha : 1.0f) *
      (is_w4a16 && epi_desc->global_scale > 0.0f ? epi_desc->global_scale : 1.0f);

  cudaError_t err = cudaErrorInvalidValue;
  if (is_w4a16) {
    const auto* A = static_cast<const __nv_bfloat16*>(a_ptr);
    const auto* W = static_cast<const uint8_t*>(b_ptr);
    const auto* SF = static_cast<const uint8_t*>(sfb_ptr);
#define LAUNCH_W4_P(BN_C, KC_C)                                                                      \
    if (bn == (BN_C) && kc == (KC_C)) {                                                              \
      if (row_tile == 16) {                                                                          \
        err = launch_skinny_smem(                                                                    \
            w4a16_skinny_kernel<16, BN_C, KC_C, 1>, grid, block,                                     \
            skinny_smem_bytes(16, BN_C, KC_C, 1), st, enable_pdl,                                    \
            A, W, SF, nullptr, nullptr, partials, nullptr, eff_alpha, epi_desc->sf_layout,           \
            m_i, n_i, k_i, LASER_EPILOGUE_NONE);                                                     \
      } else if (row_tile == 32) {                                                                   \
        err = launch_skinny_smem(                                                                    \
            w4a16_skinny_kernel<32, BN_C, KC_C, 1>, grid, block,                                     \
            skinny_smem_bytes(32, BN_C, KC_C, 1), st, enable_pdl,                                    \
            A, W, SF, nullptr, nullptr, partials, nullptr, eff_alpha, epi_desc->sf_layout,           \
            m_i, n_i, k_i, LASER_EPILOGUE_NONE);                                                     \
      } else if (row_tile == 48) {                                                                   \
        err = launch_skinny_smem(                                                                    \
            w4a16_skinny_kernel<48, BN_C, KC_C, 1>, grid, block,                                     \
            skinny_smem_bytes(48, BN_C, KC_C, 1), st, enable_pdl,                                    \
            A, W, SF, nullptr, nullptr, partials, nullptr, eff_alpha, epi_desc->sf_layout,           \
            m_i, n_i, k_i, LASER_EPILOGUE_NONE);                                                     \
      } else {                                                                                       \
        err = launch_skinny_smem(                                                                    \
            w4a16_skinny_kernel<64, BN_C, KC_C, 1>, grid, block,                                     \
            skinny_smem_bytes(64, BN_C, KC_C, 1), st, enable_pdl,                                    \
            A, W, SF, nullptr, nullptr, partials, nullptr, eff_alpha, epi_desc->sf_layout,           \
            m_i, n_i, k_i, LASER_EPILOGUE_NONE);                                                     \
      }                                                                                              \
    }
    LAUNCH_W4_P(32, 256)
    else LAUNCH_W4_P(32, 512)
    else LAUNCH_W4_P(64, 256)
    else LAUNCH_W4_P(64, 512)
    else LAUNCH_W4_P(128, 256)
#undef LAUNCH_W4_P
  } else if (is_w8a16) {
    const auto* A = static_cast<const __nv_bfloat16*>(a_ptr);
    const auto* W = static_cast<const uint8_t*>(b_ptr);
#define LAUNCH_W8_P(BN_C, KC_C, FMT_C)                                                               \
    if (bn == (BN_C) && kc == (KC_C)) {                                                              \
      if (row_tile == 16) {                                                                          \
        err = launch_skinny_smem(                                                                    \
            w8a16_skinny_kernel<16, BN_C, KC_C, FMT_C, 1>, grid, block,                              \
            skinny_smem_bytes(16, BN_C, KC_C, 1), st,                                                \
            enable_pdl, A, W, sfb_ptr, nullptr, nullptr, partials, nullptr, eff_alpha,               \
            epi_desc->sf_layout, m_i, n_i, k_i, LASER_EPILOGUE_NONE);                                \
      } else if (row_tile == 32) {                                                                   \
        err = launch_skinny_smem(                                                                    \
            w8a16_skinny_kernel<32, BN_C, KC_C, FMT_C, 1>, grid, block,                              \
            skinny_smem_bytes(32, BN_C, KC_C, 1), st,                                                \
            enable_pdl, A, W, sfb_ptr, nullptr, nullptr, partials, nullptr, eff_alpha,               \
            epi_desc->sf_layout, m_i, n_i, k_i, LASER_EPILOGUE_NONE);                                \
      } else if (row_tile == 48) {                                                                   \
        constexpr int kSub48 = ((KC_C) >= 512) ? 256 : (KC_C);                                       \
        err = launch_skinny_smem(                                                                    \
            w8a16_skinny_kernel<48, BN_C, KC_C, FMT_C, 1, kSub48>, grid, block,                      \
            skinny_smem_bytes(48, BN_C, KC_C, 1, kSub48), st,                                        \
            enable_pdl, A, W, sfb_ptr, nullptr, nullptr, partials, nullptr, eff_alpha,               \
            epi_desc->sf_layout, m_i, n_i, k_i, LASER_EPILOGUE_NONE);                                \
      } else {                                                                                       \
        if constexpr ((KC_C) <= 512) {                                                               \
          err = launch_skinny_smem(                                                                  \
              w8a16_skinny_kernel<64, BN_C, KC_C, FMT_C, 1>, grid, block,                            \
              skinny_smem_bytes(64, BN_C, KC_C, 1), st,                                              \
              enable_pdl, A, W, sfb_ptr, nullptr, nullptr, partials, nullptr, eff_alpha,             \
              epi_desc->sf_layout, m_i, n_i, k_i, LASER_EPILOGUE_NONE);                              \
        }                                                                                            \
      }                                                                                              \
    }
    if (is_w8_int8_b32) {
      LAUNCH_W8_P(32, 128, LASER_W8_FMT_INT8_B32)
      else LAUNCH_W8_P(32, 256, LASER_W8_FMT_INT8_B32)
      else LAUNCH_W8_P(32, 512, LASER_W8_FMT_INT8_B32)
      else LAUNCH_W8_P(64, 256, LASER_W8_FMT_INT8_B32)
      else LAUNCH_W8_P(64, 512, LASER_W8_FMT_INT8_B32)
      else LAUNCH_W8_P(128, 256, LASER_W8_FMT_INT8_B32)
      else LAUNCH_W8_P(32, 1024, LASER_W8_FMT_INT8_B32)
    } else {
      LAUNCH_W8_P(32, 128, LASER_W8_FMT_MXFP8)
      else LAUNCH_W8_P(32, 256, LASER_W8_FMT_MXFP8)
      else LAUNCH_W8_P(32, 512, LASER_W8_FMT_MXFP8)
      else LAUNCH_W8_P(64, 256, LASER_W8_FMT_MXFP8)
      else LAUNCH_W8_P(64, 512, LASER_W8_FMT_MXFP8)
      else LAUNCH_W8_P(128, 256, LASER_W8_FMT_MXFP8)
      else LAUNCH_W8_P(32, 1024, LASER_W8_FMT_MXFP8)
    }
#undef LAUNCH_W8_P
  } else if (is_w8a8) {
    const bool small_m = (M <= 16);
    const auto* A = static_cast<const uint8_t*>(a_ptr);
    const auto* B = static_cast<const uint8_t*>(b_ptr);
    const auto* SFA = static_cast<const uint8_t*>(sfa_ptr);
    const auto* SFB = static_cast<const uint8_t*>(sfb_ptr);
#define LAUNCH_W8A8_P(BN_C, KC_C)                                                                    \
    if (bn == (BN_C) && kc == (KC_C)) {                                                              \
      if (small_m) {                                                                                 \
        err = laser_hal::launch_with_pdl(                                                            \
            w8a8_mxfp8_skinny_kernel<16, BN_C, KC_C, 1>, grid, block, 0, st, enable_pdl,             \
            A, B, SFA, SFB, nullptr, nullptr, partials, nullptr, eff_alpha, epi_desc->sf_layout,     \
            LASER_EPILOGUE_NONE, m_i, n_i, k_i);                                                     \
      } else {                                                                                       \
        err = laser_hal::launch_with_pdl(                                                            \
            w8a8_mxfp8_skinny_kernel<32, BN_C, KC_C, 1>, grid, block, 0, st, enable_pdl,             \
            A, B, SFA, SFB, nullptr, nullptr, partials, nullptr, eff_alpha, epi_desc->sf_layout,     \
            LASER_EPILOGUE_NONE, m_i, n_i, k_i);                                                     \
      }                                                                                              \
    }
    LAUNCH_W8A8_P(32, 64)
    else LAUNCH_W8A8_P(32, 128)
    else LAUNCH_W8A8_P(32, 256)
    else LAUNCH_W8A8_P(32, 512)
    else LAUNCH_W8A8_P(64, 128)
    else LAUNCH_W8A8_P(64, 256)
    else LAUNCH_W8A8_P(64, 512)
    else LAUNCH_W8A8_P(128, 256)
#undef LAUNCH_W8A8_P
  } else {
    const auto* A = static_cast<const __nv_bfloat16*>(a_ptr);
    const auto* W = static_cast<const __nv_bfloat16*>(b_ptr);
#define LAUNCH_BF_P(BN_C, KC_C)                                                                      \
    if (bn == (BN_C) && kc == (KC_C)) {                                                              \
      if (row_tile == 16) {                                                                          \
        err = launch_skinny_smem(                                                                    \
            bf16_skinny_kernel<16, BN_C, KC_C, 1>, grid, block,                                      \
            skinny_smem_bytes(16, BN_C, KC_C, 1), st, enable_pdl,                                    \
            A, W, nullptr, nullptr, partials, nullptr, eff_alpha, m_i, n_i, k_i);                    \
      } else if (row_tile == 32) {                                                                   \
        err = launch_skinny_smem(                                                                    \
            bf16_skinny_kernel<32, BN_C, KC_C, 1>, grid, block,                                      \
            skinny_smem_bytes(32, BN_C, KC_C, 1), st, enable_pdl,                                    \
            A, W, nullptr, nullptr, partials, nullptr, eff_alpha, m_i, n_i, k_i);                    \
      } else if (row_tile == 48) {                                                                   \
        err = launch_skinny_smem(                                                                    \
            bf16_skinny_kernel<48, BN_C, KC_C, 1>, grid, block,                                      \
            skinny_smem_bytes(48, BN_C, KC_C, 1), st, enable_pdl,                                    \
            A, W, nullptr, nullptr, partials, nullptr, eff_alpha, m_i, n_i, k_i);                    \
      } else {                                                                                       \
        err = launch_skinny_smem(                                                                    \
            bf16_skinny_kernel<64, BN_C, KC_C, 1>, grid, block,                                      \
            skinny_smem_bytes(64, BN_C, KC_C, 1), st, enable_pdl,                                    \
            A, W, nullptr, nullptr, partials, nullptr, eff_alpha, m_i, n_i, k_i);                    \
      }                                                                                              \
    }
    LAUNCH_BF_P(32, 128)
    else LAUNCH_BF_P(32, 256)
    else LAUNCH_BF_P(64, 128)
    else LAUNCH_BF_P(64, 256)
    else LAUNCH_BF_P(32, 512)
    else LAUNCH_BF_P(64, 512)
#undef LAUNCH_BF_P
  }

  if (err != cudaSuccess) return static_cast<int>(err);

  const auto* bias_p = (epi_desc->has_bias && epi_desc->bias)
                           ? static_cast<const __nv_bfloat16*>(epi_desc->bias)
                           : nullptr;
  if (is_glu) {
    const int is_geglu = (epi == LASER_EPILOGUE_GEGLU) ? 1 : 0;
    const int H = n_i >> 1;
    if (quant_mx) {
      const int total_blks = m_i * (H >> 5);
      const int r_blocks = (total_blks + 7) / 8;
      return static_cast<int>(laser_hal::launch_with_pdl(
          reduce_partials_glu_mxfp8_kernel, dim3(r_blocks), dim3(256), 0, st, enable_pdl,
          partials, bias_p,
          static_cast<__nv_fp8_e4m3*>(epi_desc->out),
          static_cast<uint8_t*>(epi_desc->out_scale),
          splits, m_i, n_i, eff_alpha, is_geglu, epi_desc->sf_layout));
    }
    if ((reinterpret_cast<uintptr_t>(epi_desc->out) & 3) != 0) {
      return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t pairs = (static_cast<size_t>(m_i) * H) >> 1;
    const int r_blocks = static_cast<int>(std::min<size_t>((pairs + 255) / 256, 4096));
    return static_cast<int>(laser_hal::launch_with_pdl(
        reduce_partials_glu_bf16_kernel, dim3(r_blocks), dim3(256), 0, st, enable_pdl,
        partials, bias_p, static_cast<__nv_bfloat16*>(epi_desc->out),
        splits, m_i, n_i, eff_alpha, is_geglu));
  }

  // RES_RMSNORM / RES_ADARMS / RMSNORM
  const float eps = (epi_desc->eps > 0.0f) ? epi_desc->eps : 1e-6f;
  const auto* res_p = (epi_desc->has_residual && epi_desc->residual)
                          ? static_cast<const __nv_bfloat16*>(epi_desc->residual)
                          : nullptr;
  const auto* rg_p = (epi_desc->has_res_gate && epi_desc->res_gate)
                         ? static_cast<const __nv_bfloat16*>(epi_desc->res_gate)
                         : nullptr;
  const auto* nw_p = (epi_desc->has_norm_w && epi_desc->norm_w)
                         ? static_cast<const __nv_bfloat16*>(epi_desc->norm_w)
                         : nullptr;
  const auto* sc_p = (epi_desc->has_ada_scale && epi_desc->ada_scale)
                         ? static_cast<const __nv_bfloat16*>(epi_desc->ada_scale)
                         : nullptr;
  const auto* sh_p = (epi_desc->has_ada_shift && epi_desc->ada_shift)
                         ? static_cast<const __nv_bfloat16*>(epi_desc->ada_shift)
                         : nullptr;
  const int64_t cond_stride = (epi_desc->ada_stride > n_i) ? epi_desc->ada_stride : n_i;
  const bool vec_rn_ok =
      ((n_i & 31) == 0) && (n_i <= 6144) &&
      ((reinterpret_cast<uintptr_t>(partials) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(epi_desc->out) & 7) == 0) &&
      (bias_p == nullptr || (reinterpret_cast<uintptr_t>(bias_p) & 7) == 0) &&
      (res_p == nullptr || (reinterpret_cast<uintptr_t>(res_p) & 7) == 0) &&
      (rg_p == nullptr || ((reinterpret_cast<uintptr_t>(rg_p) & 7) == 0 && (cond_stride & 3) == 0)) &&
      (nw_p == nullptr || (reinterpret_cast<uintptr_t>(nw_p) & 7) == 0) &&
      (sc_p == nullptr || ((reinterpret_cast<uintptr_t>(sc_p) & 7) == 0 && (cond_stride & 3) == 0)) &&
      (sh_p == nullptr || ((reinterpret_cast<uintptr_t>(sh_p) & 7) == 0 && (cond_stride & 3) == 0)) &&
      (epi_desc->res_out == nullptr || (reinterpret_cast<uintptr_t>(epi_desc->res_out) & 7) == 0);
  if (vec_rn_ok) {
    if (n_i <= 2048) {
      return static_cast<int>(laser_hal::launch_with_pdl(
          reduce_partials_res_norm_vec_kernel<1>, dim3(static_cast<unsigned>(m_i)), dim3(512),
          0, st, enable_pdl,
          partials, bias_p, res_p, rg_p, nw_p, sc_p, sh_p,
          static_cast<__nv_bfloat16*>(epi_desc->res_out),
          epi_desc->out,
          static_cast<uint8_t*>(epi_desc->out_scale),
          splits, m_i, n_i, eff_alpha, eps,
          epi_desc->ada_add_one, epi_desc->ada_broadcast, epi_desc->ada_stride,
          epi_desc->quantize_out, epi_desc->sf_layout));
    }
    if (n_i <= 4096) {
      return static_cast<int>(laser_hal::launch_with_pdl(
          reduce_partials_res_norm_vec_kernel<2>, dim3(static_cast<unsigned>(m_i)), dim3(512),
          0, st, enable_pdl,
          partials, bias_p, res_p, rg_p, nw_p, sc_p, sh_p,
          static_cast<__nv_bfloat16*>(epi_desc->res_out),
          epi_desc->out,
          static_cast<uint8_t*>(epi_desc->out_scale),
          splits, m_i, n_i, eff_alpha, eps,
          epi_desc->ada_add_one, epi_desc->ada_broadcast, epi_desc->ada_stride,
          epi_desc->quantize_out, epi_desc->sf_layout));
    }
    return static_cast<int>(laser_hal::launch_with_pdl(
        reduce_partials_res_norm_vec_kernel<3>, dim3(static_cast<unsigned>(m_i)), dim3(512),
        0, st, enable_pdl,
        partials, bias_p, res_p, rg_p, nw_p, sc_p, sh_p,
        static_cast<__nv_bfloat16*>(epi_desc->res_out),
        epi_desc->out,
        static_cast<uint8_t*>(epi_desc->out_scale),
        splits, m_i, n_i, eff_alpha, eps,
        epi_desc->ada_add_one, epi_desc->ada_broadcast, epi_desc->ada_stride,
        epi_desc->quantize_out, epi_desc->sf_layout));
  }
  return static_cast<int>(laser_hal::launch_with_pdl(
      reduce_partials_res_norm_kernel, dim3(static_cast<unsigned>(m_i)), dim3(256),
      0, st, enable_pdl,
      partials, bias_p, res_p, rg_p, nw_p, sc_p, sh_p,
      static_cast<__nv_bfloat16*>(epi_desc->res_out),
      epi_desc->out,
      static_cast<uint8_t*>(epi_desc->out_scale),
      splits, m_i, n_i, eff_alpha, eps,
      epi_desc->ada_add_one, epi_desc->ada_broadcast, epi_desc->ada_stride,
      epi_desc->quantize_out, epi_desc->sf_layout));
}

}  // extern "C"
