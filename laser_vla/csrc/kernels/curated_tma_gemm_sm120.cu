// SPDX-License-Identifier: Apache-2.0
// ATTRIBUTION: source_repo=https://github.com/X-Square-Robot/xinfer.git commit=e516c5ea7ed9f7c2ffe284034223de67c0d307ca file=xinfer/ops/backends/cuda/src/gemm/sm120/tma_streamk_glu_bf16_sm120.cu;xinfer/ops/backends/cuda/src/gemm/sm120/tile_mxfp8_sm120.cu;xinfer/ops/backends/cuda/src/gemm/sm120/tile_mxfp8_sm120_common.cuh;xinfer/ops/backends/cuda/src/gemm/sm120/tile_nvfp4_sm120.cu;xinfer/ops/backends/cuda/src/gemm/sm120/tile_nvfp4_sm120_common.cuh;xinfer/ops/backends/cuda/src/quant/nvfp4_quant_utils.cuh symbol=tma_streamk_glu_bf16_sm120;tma_streamk_glu_kernel;tile_mxfp8_kernel;residual_kernel;tile_nvfp4_128_kernel;tile_nvfp4_256_kernel;pack_e2m1x8_div license=Apache-2.0

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <type_traits>

#include "laser_curated_sm120.h"
#include "laser_pdl_helper.cuh"

namespace laser_hal {
namespace curated_tma {
namespace {

constexpr uint64_t kWaitNs = 20000ULL;
constexpr size_t kStreamkGluWsBytes = 32ULL * 1024 * 1024;
constexpr size_t kStreamkGluFlagsBytes = 4ULL * 1024 * 1024;

using TensorMapEncodeFn = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline TensorMapEncodeFn get_tma_encode_fn() {
  static TensorMapEncodeFn fn = []() -> TensorMapEncodeFn {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) != cudaSuccess ||
        q != cudaDriverEntryPointSuccess || p == nullptr) {
      return nullptr;
    }
    return reinterpret_cast<TensorMapEncodeFn>(p);
  }();
  return fn;
}

struct TmaScratchState {
  std::once_flag init_once;
  void* glu_ws = nullptr;
  void* glu_flags = nullptr;
  int sm_count = 82;
  bool ready = false;
};

inline TmaScratchState& tma_ws() {
  static TmaScratchState s;
  return s;
}

inline void init_tma_ws(int device_id) {
  auto& st = tma_ws();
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
    if (cudaMalloc(&st.glu_ws, kStreamkGluWsBytes) == cudaSuccess &&
        cudaMalloc(&st.glu_flags, kStreamkGluFlagsBytes) == cudaSuccess) {
      cudaMemset(st.glu_flags, 0, kStreamkGluFlagsBytes);
      st.ready = true;
    } else {
      if (st.glu_ws) cudaFree(st.glu_ws);
      if (st.glu_flags) cudaFree(st.glu_flags);
      st.glu_ws = nullptr;
      st.glu_flags = nullptr;
      st.ready = false;
    }
  });
}

inline bool ensure_tma_ws(cudaStream_t stream) {
  auto& st = tma_ws();
  if (st.ready) return true;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamGetCaptureInfo(stream, &cap, nullptr) == cudaSuccess) {
    if (cap == cudaStreamCaptureStatusNone) {
      init_tma_ws(-1);
    } else if (cap == cudaStreamCaptureStatusActive) {
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) {
        init_tma_ws(-1);
        (void)cudaThreadExchangeStreamCaptureMode(&mode);
      } else {
        cudaGetLastError();
      }
    }
  }
  return st.ready;
}

__device__ __forceinline__ uint32_t su32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}

__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes));
}

__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar));
}

__device__ __forceinline__ void mbar_wait_parity(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n"
      "WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      " @!p bra WAIT_%=;\n}\n" ::"r"(bar), "r"(parity));
}

__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t done;
  asm volatile(
      "{\n .reg .pred p;\n"
      " mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n"
      " selp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  return done != 0;
}

__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t done;
  asm volatile(
      "{\n .reg .pred p;\n"
      " mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n"
      " selp.u32 %0, 1, 0, p;\n}\n"
      : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  return done != 0;
}

__device__ __forceinline__ void arrive_elect(uint32_t bar) {
  asm volatile(
      "{\n .reg .pred p;\n"
      " elect.sync _|p, 0xffffffff;\n"
      " @p mbarrier.arrive.shared.b64 _, [%0];\n}\n"
      ::"r"(bar) : "memory");
}

__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, uint32_t bar, int x, int y) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
      ::"r"(su32(dst)), "l"(map), "r"(bar), "r"(x), "r"(y) : "memory");
}

__device__ __forceinline__ void tma_store_2d(const CUtensorMap* map, const void* src, int x, int y) {
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];"
      ::"l"(map), "r"(su32(src)), "r"(x), "r"(y) : "memory");
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <int kBlock>
__device__ __forceinline__ void mma_mxfp8(
    float* d, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t a_scale, uint32_t b_scale) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(a_scale),
        "h"(static_cast<uint16_t>(kBlock)), "h"(static_cast<uint16_t>(0)),
        "r"(b_scale), "h"(static_cast<uint16_t>(kBlock)), "h"(static_cast<uint16_t>(0)));
#else
  (void)d; (void)a; (void)b0; (void)b1; (void)a_scale; (void)b_scale;
  __trap();
#endif
}

__device__ __forceinline__ uint32_t load_s32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr));
  return v;
}

__device__ __forceinline__ void load_s128(uint32_t addr, uint32_t* v) {
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(addr));
}

__device__ __forceinline__ uint32_t to_e4m3x4(float a, float b, float c, float d) {
  uint32_t r;
  asm("{\n .reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      " mov.b32 %0, {lo, hi};\n}\n" : "=r"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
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

__device__ __forceinline__ int64_t sf_swizzled_128x4_idx(int64_t row, int64_t k_blk, int64_t num_k_blks) {
  const int64_t num_k_tiles = (num_k_blks + 3) >> 2;
  const int64_t tile_m = row >> 7;
  const int64_t tile_k = k_blk >> 2;
  const int64_t m_inner = row & 31;
  const int64_t m_quad = (row >> 5) & 3;
  const int64_t k_inner = k_blk & 3;
  return (tile_m * num_k_tiles + tile_k) * 512 + (m_inner * 16 + m_quad * 4 + k_inner);
}

__device__ __forceinline__ float rb(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ float apply_glu_act(float g, float u, int is_geglu) {
  if (is_geglu) {
    float th;
    asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(g * fmaf(0.035677408f, g * g, 0.79788456f)));
    return 0.5f * g * (1.0f + th) * u;
  }
  return __fdividef(g, 1.0f + __expf(-g)) * u;
}

// ============================================================================
// 1. xinfer TMA Stream-K BF16 GateUp + GLU (SwiGLU / GeGLU) + Mid-M Tile Fallback
// ============================================================================

constexpr int kGluBNO = 64, kGluBN = 2 * kGluBNO;
constexpr int kGluMmaWarps = 8, kGluWM = 2, kGluWN = 4;
constexpr int kGluNI = 4;
constexpr int kGluThreads = (kGluMmaWarps + 1) * 32;

struct GluStreamkParams {
  float4* part;
  int* flags;
  const __nv_bfloat16* bias;
  int M, F, K, tiles_m, tiles, kt, G;
  int R, tail0, T, ntail, is_geglu;
};

__device__ __forceinline__ int ld_acquire_s32(const int* a) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ int ld_relaxed_s32(const int* a) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ unsigned long long gtimer_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ int wait_bits_ns(const int* f, int need) {
  int v = ld_acquire_s32(f);
  if ((v & need) != need) {
    const unsigned long long t0 = gtimer_ns();
    do {
      __nanosleep(64);
      v = ld_acquire_s32(f);
    } while ((v & need) != need && (gtimer_ns() - t0) < kWaitNs);
  }
  return v;
}
__device__ __forceinline__ void red_add_s32(int* a, int v) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" ::"l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ int atom_add_acq_rel_s32(int* a, int v) {
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(a), "r"(v) : "memory");
  return old;
}

template <int kMI>
struct GluFragK {
  uint32_t a[kMI][4];
  uint32_t b[kGluNI][2];
};

template <int kBM, int kBK, int kStages>
struct GluSmem {
  static constexpr int kAStage = kBM * kBK * 2;
  static constexpr int kBStage = kGluBN * kBK * 2;
  static constexpr int kOutBytes = kBM * kGluBNO * 2;
  alignas(1024) uint8_t a[kStages][kAStage];
  alignas(1024) uint8_t b[kStages][kBStage];
  alignas(1024) uint8_t out[kOutBytes];
  alignas(8) uint64_t full[kStages];
  alignas(8) uint64_t empty[kStages];
};

__device__ __forceinline__ void glu_seg_of(
    const GluStreamkParams& p, int it0, int it1, int v, int& t, int& lt, int& kb, int& ke) {
  const int VA = p.R * p.kt;
  if (v < VA) {
    t = (v / p.kt) * p.G + blockIdx.x;
    lt = -1;
    kb = 0;
    ke = p.kt;
  } else {
    const int it = it0 + (v - VA);
    lt = it / p.kt;
    kb = it - lt * p.kt;
    t = p.tail0 + lt;
    ke = min((lt + 1) * p.kt, it1) - lt * p.kt;
  }
}

template <int kBM, int kBK, int kStages>
__global__ void __launch_bounds__(kGluThreads, 1) tma_streamk_glu_kernel(
    const __grid_constant__ CUtensorMap mapA,
    const __grid_constant__ CUtensorMap mapB,
    const __grid_constant__ CUtensorMap mapD,
    const GluStreamkParams p) {
  static_assert(kBK == 32 || kBK == 64, "kBK");
  constexpr int kKK = kBK / 16;
  constexpr int kRowBytes = kBK * 2;
  constexpr int kWTM = kBM / kGluWM;
  constexpr int kMI = kWTM / 16;
  constexpr int kGluPart4 = kMI * kGluNI;
  using SmemT = GluSmem<kBM, kBK, kStages>;
  constexpr int kAStage = SmemT::kAStage;
  constexpr int kBStage = SmemT::kBStage;
  constexpr int kStageBytes = kAStage + kBStage;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  SmemT& s = *reinterpret_cast<SmemT*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int it0 = static_cast<int>(static_cast<long long>(blockIdx.x) * p.T / p.G);
  const int it1 = static_cast<int>(static_cast<long long>(blockIdx.x + 1) * p.T / p.G);
  const int total = p.R * p.kt + (it1 - it0);

  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&mapA));
    asm volatile("prefetch.tensormap [%0];" ::"l"(&mapB));
    for (int i = 0; i < kStages; ++i) {
      mbar_init(su32(&s.full[i]), 1);
      mbar_init(su32(&s.empty[i]), kGluMmaWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();
  pdl_wait();

  if (warp == kGluMmaWarps) {
    if (lane == 0) {
      int g = 0;
      for (int v = 0; v < total;) {
        int t, lt, kb, ke;
        glu_seg_of(p, it0, it1, v, t, lt, kb, ke);
        const int tm = t % p.tiles_m;
        const int tn = t / p.tiles_m;
        for (; kb < ke; ++kb, ++g, ++v) {
          const int st = g % kStages;
          if (g >= kStages) mbar_wait_parity(su32(&s.empty[st]), ((g / kStages) - 1) & 1);
          mbar_expect_tx(su32(&s.full[st]), kStageBytes);
          tma_load_2d(s.a[st], &mapA, su32(&s.full[st]), kb * kBK, tm * kBM);
          tma_load_2d(s.b[st], &mapB, su32(&s.full[st]), kb * kBK, tn * kGluBNO);
          tma_load_2d(s.b[st] + kGluBNO * kRowBytes, &mapB, su32(&s.full[st]), kb * kBK, p.F + tn * kGluBNO);
        }
      }
    }
    return;
  }

  const int wm = warp / kGluWN;
  const int wn = warp % kGluWN;
  float acc[kMI][kGluNI][4];
  int g = 0;
  const int rowA = wm * kWTM + (lane & 15);
  const int rowB = wn * 16 + (lane & 7) + ((lane >> 4) << 3);
  uint32_t xa[kKK], xb[kKK];
#pragma unroll
  for (int kk = 0; kk < kKK; ++kk) {
    if constexpr (kBK == 64) {
      xa[kk] = rowA * 128 + (((kk * 2 + (lane >> 4)) ^ (rowA & 7)) << 4);
      xb[kk] = rowB * 128 + (((kk * 2 + ((lane >> 3) & 1)) ^ (rowB & 7)) << 4);
    } else {
      xa[kk] = rowA * 64 + (((kk * 2 + (lane >> 4)) ^ ((rowA >> 1) & 3)) << 4);
      xb[kk] = rowB * 64 + (((kk * 2 + ((lane >> 3) & 1)) ^ ((rowB >> 1) & 3)) << 4);
    }
  }
  const uint32_t sa0 = su32(s.a[0]);
  const uint32_t sb0 = su32(s.b[0]);
  GluFragK<kMI> f0, f1;

  auto load_k = [&](GluFragK<kMI>& f, int st, int kk) {
    const uint32_t a = sa0 + st * kAStage + xa[kk];
    const uint32_t b = sb0 + st * kBStage + xb[kk];
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi) ldsm_x4(a + mi * 16 * kRowBytes, f.a[mi][0], f.a[mi][1], f.a[mi][2], f.a[mi][3]);
    ldsm_x4(b, f.b[0][0], f.b[0][1], f.b[1][0], f.b[1][1]);
    ldsm_x4(b + kGluBNO * kRowBytes, f.b[2][0], f.b[2][1], f.b[3][0], f.b[3][1]);
  };
  auto step = [&](bool has_next) {
    const int st = g % kStages;
#pragma unroll
    for (int kk = 0; kk < kKK; ++kk) {
      GluFragK<kMI>& cur = (kk & 1) ? f1 : f0;
      GluFragK<kMI>& nxt = (kk & 1) ? f0 : f1;
      if (kk + 1 < kKK) {
        load_k(nxt, st, kk + 1);
      } else if (has_next) {
        const int st2 = (g + 1) % kStages;
        mbar_wait_parity(su32(&s.full[st2]), ((g + 1) / kStages) & 1);
        load_k(nxt, st2, 0);
      }
#pragma unroll
      for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
        for (int ni = 0; ni < kGluNI; ++ni) mma16816(acc[mi][ni], cur.a[mi], cur.b[ni]);
    }
    if (lane == 0) mbar_arrive(su32(&s.empty[st]));
    ++g;
  };
  const uint32_t so = su32(s.out);
  auto epilogue = [&](int tm, int tn) {
    const uint32_t wo = so + warp * (kWTM * 32);
    if (lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    __syncwarp();
    float bg[2][2], bu[2][2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c0 = tn * kGluBNO + wn * 16 + j * 8 + (lane & 3) * 2;
      if (p.bias != nullptr) {
        const float2 fg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p.bias + c0));
        const float2 fu = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p.bias + p.F + c0));
        bg[j][0] = fg.x; bg[j][1] = fg.y;
        bu[j][0] = fu.x; bu[j][1] = fu.y;
      } else {
        bg[j][0] = bg[j][1] = bu[j][0] = bu[j][1] = 0.0f;
      }
    }
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = mi * 16 + h * 8 + (lane >> 2);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float g0 = rb(acc[mi][j][2 * h] + bg[j][0]);
          const float u0 = rb(acc[mi][2 + j][2 * h] + bu[j][0]);
          const float g1 = rb(acc[mi][j][2 * h + 1] + bg[j][1]);
          const float u1 = rb(acc[mi][2 + j][2 * h + 1] + bu[j][1]);
          const __nv_bfloat162 o = __floats2bfloat162_rn(
              apply_glu_act(g0, u0, p.is_geglu),
              apply_glu_act(g1, u1, p.is_geglu));
          const uint32_t addr = wo + r * 32 + ((j ^ ((r >> 2) & 1)) << 4) + (lane & 3) * 4;
          asm volatile("st.shared.b32 [%0], %1;" ::"r"(addr), "r"(*reinterpret_cast<const uint32_t*>(&o)) : "memory");
        }
      }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) tma_store_2d(&mapD, s.out + warp * (kWTM * 32), tn * kGluBNO + wn * 16, tm * kBM + wm * kWTM);
  };

  for (int v = 0; v < total;) {
    int t, lt, kb, ke;
    glu_seg_of(p, it0, it1, v, t, lt, kb, ke);
    const int tm = t % p.tiles_m;
    const int tn = t / p.tiles_m;
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
      for (int ni = 0; ni < kGluNI; ++ni)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[mi][ni][r] = 0.0f;
    const int n = ke - kb;
    {
      const int st = g % kStages;
      mbar_wait_parity(su32(&s.full[st]), (g / kStages) & 1);
      load_k(f0, st, 0);
#pragma unroll 1
      for (int i = 0; i < n; ++i) step(i + 1 < n);
    }
    v += n;
    if (kb > 0) {
      float4* dst = p.part + static_cast<size_t>(lt * kGluMmaWarps + warp) * (kGluPart4 * 32) + lane;
#pragma unroll
      for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
        for (int ni = 0; ni < kGluNI; ++ni) {
          __stcg(dst + (mi * kGluNI + ni) * 32,
                 make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]));
        }
      __threadfence();
      __syncwarp();
      if (lane == 0) red_add_s32(&p.flags[lt * kGluMmaWarps + warp], 1);
      continue;
    }
    if (ke < p.kt) {
      int* fl = &p.flags[lt * kGluMmaWarps + warp];
      const int ready = (lane == 0) ? (wait_bits_ns(fl, 1) & 1) : 0;
      const bool got = __shfl_sync(0xffffffffu, ready, 0) != 0;
      __syncwarp();
      if (!got) {
        float4* mine = p.part + (static_cast<size_t>(p.ntail + lt) * kGluMmaWarps + warp) * (kGluPart4 * 32) + lane;
#pragma unroll
        for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
          for (int ni = 0; ni < kGluNI; ++ni) {
            __stcg(mine + (mi * kGluNI + ni) * 32,
                   make_float4(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]));
          }
        __threadfence();
        __syncwarp();
        const int old = (lane == 0) ? atom_add_acq_rel_s32(fl, 2) : 0;
        if ((__shfl_sync(0xffffffffu, old, 0) & 1) == 0) continue;
        __syncwarp();
      }
      const float4* src = p.part + static_cast<size_t>(lt * kGluMmaWarps + warp) * (kGluPart4 * 32) + lane;
#pragma unroll
      for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
        for (int ni = 0; ni < kGluNI; ++ni) {
          const float4 q = __ldcg(src + (mi * kGluNI + ni) * 32);
          acc[mi][ni][0] += q.x; acc[mi][ni][1] += q.y;
          acc[mi][ni][2] += q.z; acc[mi][ni][3] += q.w;
        }
      __syncwarp();
      if (lane == 0) *fl = 0;
    }
    epilogue(tm, tn);
  }
  if (it1 > it0 && (it0 % p.kt)) {
    const int lt = it0 / p.kt;
    int* fl = &p.flags[lt * kGluMmaWarps + warp];
    const int seen = (lane == 0) ? ld_relaxed_s32(fl) : 0;
    if (__shfl_sync(0xffffffffu, seen, 0) == 3) {
      __threadfence();
      __syncwarp();
      const float4* a = p.part + (static_cast<size_t>(p.ntail + lt) * kGluMmaWarps + warp) * (kGluPart4 * 32) + lane;
      const float4* b = p.part + (static_cast<size_t>(lt) * kGluMmaWarps + warp) * (kGluPart4 * 32) + lane;
#pragma unroll
      for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
        for (int ni = 0; ni < kGluNI; ++ni) {
          const float4 x = __ldcg(a + (mi * kGluNI + ni) * 32);
          const float4 y = __ldcg(b + (mi * kGluNI + ni) * 32);
          acc[mi][ni][0] = x.x + y.x; acc[mi][ni][1] = x.y + y.y;
          acc[mi][ni][2] = x.z + y.z; acc[mi][ni][3] = x.w + y.w;
        }
      __syncwarp();
      if (lane == 0) *fl = 0;
      const int t = p.tail0 + lt;
      epilogue(t % p.tiles_m, t / p.tiles_m);
    }
  }
  if (lane == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  __syncthreads();
  pdl_trigger();
}

// Mid/Small-M (when Stream-K tile count < sm_count) 64x64x32 raw [Wg; Wu] GateUp+GLU BF16 kernel
__global__ void __launch_bounds__(128, 2) gateup_glu_bf16_midm_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int M, int H, int K, int is_geglu) {
  constexpr int kBM = 64;
  constexpr int kBH = 32;
  constexpr int kBK = 32;
  constexpr int kALd = kBK + 8;
  constexpr int kBLd = kBK + 8;
  __shared__ __align__(16) __nv_bfloat16 sA[2][kBM * kALd];
  __shared__ __align__(16) __nv_bfloat16 sG[2][kBH * kBLd];
  __shared__ __align__(16) __nv_bfloat16 sU[2][kBH * kBLd];

  const int h0 = blockIdx.x * kBH;
  const int m0 = blockIdx.y * kBM;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  auto cp16 = [](void* dst, const void* src, bool valid) {
    if (valid) {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(su32(dst)), "l"(src));
    } else {
      *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
  };
  auto load_b = [&](int k0, int buf) {
    for (int i = tid; i < kBH * (kBK / 8); i += 128) {
      const int r = i / (kBK / 8);
      const int c = (i % (kBK / 8)) * 8;
      const int gh = h0 + r;
      const bool ok = (gh < H) && (k0 + c < K);
      cp16(sG[buf] + r * kBLd + c, W + static_cast<size_t>(gh) * K + k0 + c, ok);
      cp16(sU[buf] + r * kBLd + c, W + static_cast<size_t>(H + gh) * K + k0 + c, ok);
    }
  };
  auto load_a = [&](int k0, int buf) {
    for (int i = tid; i < kBM * (kBK / 8); i += 128) {
      const int r = i / (kBK / 8);
      const int c = (i % (kBK / 8)) * 8;
      const int gm = m0 + r;
      const bool ok = (gm < M) && (k0 + c < K);
      cp16(sA[buf] + r * kALd + c, A + static_cast<size_t>(gm) * K + k0 + c, ok);
    }
  };

  load_b(0, 0);
  asm volatile("cp.async.commit_group;\n" ::);
  pdl_wait();
  load_a(0, 0);
  asm volatile("cp.async.commit_group;\n" ::);

  float accG[2][4][4] = {};
  float accU[2][4][4] = {};
  const int k_steps = (K + kBK - 1) / kBK;
  for (int ks = 0; ks < k_steps; ++ks) {
    const int cur = ks & 1;
    const int nxt = cur ^ 1;
    if (ks + 1 < k_steps) {
      load_b((ks + 1) * kBK, nxt);
      load_a((ks + 1) * kBK, nxt);
      asm volatile("cp.async.commit_group;\n" ::);
      asm volatile("cp.async.wait_group 1;\n" ::);
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::);
    }
    __syncthreads();
    const int wr = (warp >> 1) * 32;
    const int wc = (warp & 1) * 16;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t af[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        ldsm_x4(su32(sA[cur] + (wr + mi * 16 + (lane & 15)) * kALd + kk * 16 + (lane >> 4) * 8),
                af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
      }
      uint32_t bg[4], bu[4];
      ldsm_x4(su32(sG[cur] + (wc + (lane & 7) + ((lane >> 4) << 3)) * kBLd + kk * 16 + ((lane >> 3) & 1) * 8),
              bg[0], bg[1], bg[2], bg[3]);
      ldsm_x4(su32(sU[cur] + (wc + (lane & 7) + ((lane >> 4) << 3)) * kBLd + kk * 16 + ((lane >> 3) & 1) * 8),
              bu[0], bu[1], bu[2], bu[3]);
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        mma16816(accG[mi][0], af[mi], bg);
        mma16816(accG[mi][1], af[mi], bg + 2);
        mma16816(accU[mi][0], af[mi], bu);
        mma16816(accU[mi][1], af[mi], bu + 2);
      }
    }
    __syncthreads();
  }

  const int g = lane >> 2;
  const int t = lane & 3;
  const int wr = (warp >> 1) * 32;
  const int wc = (warp & 1) * 16;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int col = h0 + wc + j * 8 + 2 * t;
    if (col >= H) continue;
    float bg0 = 0.0f, bg1 = 0.0f, bu0 = 0.0f, bu1 = 0.0f;
    if (bias != nullptr) {
      const float2 fg = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + col));
      const float2 fu = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + H + col));
      bg0 = fg.x; bg1 = fg.y; bu0 = fu.x; bu1 = fu.y;
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r0 = m0 + wr + mi * 16 + g;
      const int r1 = r0 + 8;
      if (r0 < M) {
        const float y0 = apply_glu_act(rb(accG[mi][j][0] + bg0), rb(accU[mi][j][0] + bu0), is_geglu);
        const float y1 = apply_glu_act(rb(accG[mi][j][1] + bg1), rb(accU[mi][j][1] + bu1), is_geglu);
        const __nv_bfloat162 pv = __floats2bfloat162_rn(y0, y1);
        *reinterpret_cast<uint32_t*>(out + static_cast<size_t>(r0) * H + col) =
            *reinterpret_cast<const uint32_t*>(&pv);
      }
      if (r1 < M) {
        const float y0 = apply_glu_act(rb(accG[mi][j][2] + bg0), rb(accU[mi][j][2] + bu0), is_geglu);
        const float y1 = apply_glu_act(rb(accG[mi][j][3] + bg1), rb(accU[mi][j][3] + bu1), is_geglu);
        const __nv_bfloat162 pv = __floats2bfloat162_rn(y0, y1);
        *reinterpret_cast<uint32_t*>(out + static_cast<size_t>(r1) * H + col) =
            *reinterpret_cast<const uint32_t*>(&pv);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

// ============================================================================
// 2. xinfer tile_mxfp8_sm120 (nk_tile256 + gelu_quant128 / qkv_rope / residual)
// ============================================================================

constexpr int kMxBN = 256, kMxBK = 64, kMxWarps = 8, kMxThreads = kMxWarps * 32;
constexpr int kMxWBytes = kMxBN * kMxBK, kMxWBlock = kMxWBytes + 1024;
constexpr int kMxStages = 3, kMxMaxRows16 = 10, kMxMaxSteps = 16;

template <int MI, int kOdd>
struct MxLayout {
  static constexpr int kBM = 32 * MI - 16 * kOdd;
  static constexpr int kHalf = 16 * MI;
  static constexpr int kABytes = kBM * kMxBK;
  static constexpr int kStageBytes = (kABytes + kMxWBlock + 1023) / 1024 * 1024;
  static constexpr int kOffW = kABytes, kOffWScale = kABytes + kMxWBytes;
  static constexpr int kOffBars = kMxStages * kStageBytes;
  static constexpr int kOffAScale = kOffBars + 1024;
  static constexpr int kOffAmax = kOffAScale + 2 * (kMxMaxSteps / 2) * 512;
  static constexpr int kSmemBytes = kOffAmax + 2 * kBM * 4 * 4;
};

enum MxEpiMode { kMxGeluQuant128 = 0, kMxQkvRope = 1, kMxPlainBf16 = 2 };

struct MxTileParams {
  const uint8_t* a_scale;
  const uint8_t* w;
  const __nv_bfloat16* bias;
  const __nv_bfloat16* residual;
  uint8_t* out;
  uint32_t* q_scale;
  const float4* rope;
  int m, n, tiles_m, row_blocks, steps, rope_cols;
};

__device__ __forceinline__ void mx_refill(
    bool elect, uint32_t stage, uint32_t bar, const CUtensorMap* map_a,
    int ax, int ay, uint32_t w_dst, const void* w_src, uint32_t w_bytes, uint32_t total_bytes) {
  if (elect) {
    asm volatile(
        "{\n .reg .pred p;\n elect.sync _|p, 0xffffffff;\n"
        " @p mbarrier.arrive.expect_tx.shared.b64 _, [%1], %8;\n"
        " @p cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%2, {%3, %4}], [%1];\n"
        " @p cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%5], [%6], %7, [%1];\n}\n"
        ::"r"(stage), "r"(bar), "l"(map_a), "r"(ax), "r"(ay),
          "r"(w_dst), "l"(w_src), "r"(w_bytes), "r"(total_bytes) : "memory");
  } else {
    asm volatile(
        "mbarrier.arrive.expect_tx.shared.b64 _, [%1], %8;\n"
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%2, {%3, %4}], [%1];\n"
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%5], [%6], %7, [%1];\n"
        ::"r"(stage), "r"(bar), "l"(map_a), "r"(ax), "r"(ay),
          "r"(w_dst), "l"(w_src), "r"(w_bytes), "r"(total_bytes) : "memory");
  }
}

__device__ __forceinline__ void mx_bulk_pair(
    uint32_t bar, uint32_t d0, const void* s0, uint32_t d1, const void* s1, uint32_t bytes) {
  asm volatile(
      "mbarrier.arrive.expect_tx.shared.b64 _, [%0], %6;\n"
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%1], [%2], %5, [%0];\n"
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%3], [%4], %5, [%0];\n"
      ::"r"(bar), "r"(d0), "l"(s0), "r"(d1), "l"(s1), "r"(bytes), "r"(2 * bytes) : "memory");
}

template <int MI, int kOdd, int kEpilogue>
__global__ void __launch_bounds__(kMxThreads, 1) tile_mxfp8_kernel(
    const __grid_constant__ CUtensorMap map_a, const MxTileParams p) {
  using L = MxLayout<MI, kOdd>;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t ring = su32(smem);
  const uint32_t full = ring + L::kOffBars;
  const uint32_t empty = full + 8 * kMxStages;
  const uint32_t a_scale_bar = empty + 8 * kMxStages;
  const uint32_t a_scale = ring + L::kOffAScale;
  float* amax = reinterpret_cast<float*>(smem + L::kOffAmax);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x;
  const int nt = tile / p.tiles_m;
  const int mt = tile - nt * p.tiles_m;
  const int row0 = mt * L::kBM;
  const uint32_t a_scale_block = (p.steps / 2) * 512;

  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&map_a));
    for (int s = 0; s < kMxStages; ++s) {
      mbar_init(full + 8 * s, 1);
      mbar_init(empty + 8 * s, kMxWarps);
    }
    mbar_init(a_scale_bar, 1);
    mbar_init(a_scale_bar + 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_wait();

  auto issue = [&](int n, bool elect) {
    const uint32_t stage = ring + static_cast<uint32_t>(n % kMxStages) * L::kStageBytes;
    const uint32_t w_bytes = (n & 1) ? kMxWBytes : kMxWBlock;
    mx_refill(elect, stage, full + 8 * (n % kMxStages), &map_a, n * kMxBK, row0,
              stage + L::kOffW, p.w + (static_cast<size_t>(nt) * p.steps + n) * kMxWBlock,
              w_bytes, L::kABytes + w_bytes);
  };
  if (threadIdx.x == 0) {
    const int rb0 = row0 >> 7;
    const int rb1 = min(rb0 + 1, p.row_blocks - 1);
    const uint8_t* s0 = p.a_scale + static_cast<size_t>(rb0) * a_scale_block;
    const uint8_t* s1 = p.a_scale + static_cast<size_t>(rb1) * a_scale_block;
    issue(0, false);
    mx_bulk_pair(a_scale_bar, a_scale, s0, a_scale + a_scale_block, s1, 512);
    while (!mbar_try(full, 0)) {}
    for (int n = 1; n < kMxStages && n < p.steps; ++n) issue(n, false);
    if (p.steps > 2) {
      mx_bulk_pair(a_scale_bar + 8, a_scale + 512, s0 + 512,
                   a_scale + a_scale_block + 512, s1 + 512, a_scale_block - 512);
    }
  }

  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int j8 = lane >> 3;
  const int r8 = lane & 7;
  const int a_row = (j8 & 1) * 8 + r8;
  const int a_c = j8 >> 1;
  const int w_row = (j8 >> 1) * 8 + r8;
  const int w_c = j8 & 1;
  uint32_t a_off[2], w_off[2];
  for (int h = 0; h < 2; ++h) {
    a_off[h] = (L::kHalf * wm + a_row) * 64 + (((2 * h + a_c) ^ ((a_row >> 1) & 3)) << 4);
    w_off[h] = L::kOffW + (32 * wn + w_row) * 64 + (((2 * h + w_c) ^ ((w_row >> 1) & 3)) << 4);
  }
  const int a_scale_row = (row0 & 127) + L::kHalf * wm + g + 8 * (lane & 1);
  const uint32_t w_scale_off = L::kOffWScale + (wn * 8 + g) * 32;

  float acc[MI][8][4];
#pragma unroll
  for (int i = 0; i < MI * 32; ++i) (&acc[0][0][0])[i] = 0.0f;
  uint32_t sa[MI], sw[8];
  int pend = (warp >= kMxStages) ? warp : (warp + 8);
  int pend_q = pend / 3;
  int pend_r = pend - 3 * pend_q;

  auto step = [&](int it, int stage_index, uint32_t phase, auto parity_tag, auto frag_tag) {
    constexpr int kParity = std::decay_t<decltype(parity_tag)>::value;
    constexpr int kFrags = std::decay_t<decltype(frag_tag)>::value;
    const uint32_t base = ring + stage_index * L::kStageBytes;
    auto refill_due = [&]() {
      return pend <= it + 2 && pend < p.steps && mbar_test(empty + 8 * pend_r, (pend_q - 1) & 1);
    };
    auto advance = [&]() {
      pend += 8;
      pend_r += 2;
      pend_q += 2;
      if (pend_r >= 3) { pend_r -= 3; ++pend_q; }
    };
    if (refill_due()) { issue(pend, true); advance(); }
    while (true) {
      if (refill_due()) {
        if (lane == 0) issue(pend, false);
        advance();
      }
      if (mbar_try(full + 8 * stage_index, phase)) break;
    }
    if (!kParity) {
      if (it == 2) {
        while (!mbar_try(a_scale_bar + 8, 0)) {}
      }
#pragma unroll
      for (int mi = 0; mi < kFrags; ++mi) {
        const int r = a_scale_row + 16 * mi;
        sa[mi] = load_s32(a_scale + (r >> 7) * a_scale_block + (it >> 1) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4);
      }
      load_s128(base + w_scale_off, sw);
      load_s128(base + w_scale_off + 16, sw + 4);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t a[MI][4], b[4][4];
#pragma unroll
      for (int mi = 0; mi < kFrags; ++mi) ldsm_x4(base + a_off[h] + 1024 * mi, a[mi][0], a[mi][1], a[mi][2], a[mi][3]);
#pragma unroll
      for (int q = 0; q < 4; ++q) ldsm_x4(base + w_off[h] + ((q >> 1) * 128 + (q & 1) * 16) * 64, b[q][0], b[q][1], b[q][2], b[q][3]);
      if (h == 1) {
        __syncwarp();
        arrive_elect(empty + 8 * stage_index);
      }
#pragma unroll
      for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int mi = 0; mi < kFrags; ++mi)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            float* d = acc[mi][2 * q + j];
            const uint32_t b0 = b[q][2 * j], b1 = b[q][2 * j + 1];
            if (kParity == 0 && h == 0) mma_mxfp8<0>(d, a[mi], b0, b1, sa[mi], sw[2 * q + j]);
            if (kParity == 0 && h == 1) mma_mxfp8<1>(d, a[mi], b0, b1, sa[mi], sw[2 * q + j]);
            if (kParity == 1 && h == 0) mma_mxfp8<2>(d, a[mi], b0, b1, sa[mi], sw[2 * q + j]);
            if (kParity == 1 && h == 1) mma_mxfp8<3>(d, a[mi], b0, b1, sa[mi], sw[2 * q + j]);
          }
    }
  };

  auto gelu_quant128 = [&](auto frag_tag) {
    constexpr int kFrags = std::decay_t<decltype(frag_tag)>::value;
    float bias[2][8];
#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
      if (p.bias != nullptr) {
        const uint4 raw = *reinterpret_cast<const uint4*>(p.bias + nt * kMxBN + grp * 128 + 32 * wn + 8 * t4);
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(pairs[i]);
          bias[grp][2 * i] = f.x; bias[grp][2 * i + 1] = f.y;
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) bias[grp][i] = 0.0f;
      }
    }
#pragma unroll
    for (int mi = 0; mi < kFrags; ++mi) {
      float v[2][2][8];
#pragma unroll
      for (int grp = 0; grp < 2; ++grp)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float m = 0.0f;
#pragma unroll
          for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const float x = acc[mi][4 * grp + n][2 * h + j] + bias[grp][2 * n + j];
              float th;
              asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(x * fmaf(0.035677408f, x * x, 0.79788456f)));
              const float y2 = fmaf(x, th, x);
              v[grp][h][2 * n + j] = y2;
              m = fmaxf(m, fabsf(y2));
            }
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
          if (t4 == 0) amax[(grp * L::kBM + L::kHalf * wm + 16 * mi + g + 8 * h) * 4 + wn] = m;
        }
      if (wm == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
      else asm volatile("bar.sync 2, 128;" ::: "memory");
#pragma unroll
      for (int grp = 0; grp < 2; ++grp)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = L::kHalf * wm + 16 * mi + g + 8 * h;
          const int row = row0 + r;
          const float4 mm = *reinterpret_cast<const float4*>(amax + 4 * (grp * L::kBM + r));
          const uint8_t e = amax_to_e8m0_ceil(0.5f * fmaxf(fmaxf(mm.x, mm.y), fmaxf(mm.z, mm.w)));
          const float inv = __uint_as_float(static_cast<uint32_t>(max(253 - static_cast<int>(e), 1)) << 23);
          const float* x = v[grp][h];
          const uint2 packed = make_uint2(
              to_e4m3x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv),
              to_e4m3x4(x[4] * inv, x[5] * inv, x[6] * inv, x[7] * inv));
          if (row < p.m) {
            *reinterpret_cast<uint2*>(p.out + static_cast<size_t>(row) * p.n + nt * kMxBN + grp * 128 + 32 * wn + 8 * t4) = packed;
            if (wn == 0 && t4 == 0 && p.q_scale != nullptr) {
              p.q_scale[sf_swizzled_128x4_idx(row, 4 * (2 * nt + grp), p.n / 32) / 4] = 0x01010101u * e;
            }
          }
        }
    }
  };

  auto qkv_rope = [&](auto frag_tag) {
    constexpr int kFrags = std::decay_t<decltype(frag_tag)>::value;
    __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(p.out);
    const int pair0 = 16 * (wn & 1) + 4 * t4;
    float4 table[MI][2][2];
    if (nt * kMxBN < p.rope_cols && p.rope != nullptr) {
#pragma unroll
      for (int mi = 0; mi < kFrags; ++mi)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = min(row0 + L::kHalf * wm + 16 * mi + g + 8 * h, p.m - 1);
          table[mi][h][0] = __ldg(p.rope + static_cast<size_t>(pair0 >> 1) * p.m + row);
          table[mi][h][1] = __ldg(p.rope + static_cast<size_t>((pair0 >> 1) + 1) * p.m + row);
        }
    }
#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
      const int col0 = nt * kMxBN + grp * 128;
      if (col0 < p.rope_cols && p.rope != nullptr) {
        const int col = col0 + 64 * (wn >> 1) + pair0;
        float b1[4] = {}, b2[4] = {};
        if (p.bias != nullptr) {
          const uint2 r1 = *reinterpret_cast<const uint2*>(p.bias + col);
          const uint2 r2 = *reinterpret_cast<const uint2*>(p.bias + col + 32);
          const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
          const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const float2 f1 = __bfloat1622float2(p1[i]), f2 = __bfloat1622float2(p2[i]);
            b1[2 * i] = f1.x; b1[2 * i + 1] = f1.y; b2[2 * i] = f2.x; b2[2 * i + 1] = f2.y;
          }
        }
#pragma unroll
        for (int mi = 0; mi < kFrags; ++mi)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int row = row0 + L::kHalf * wm + 16 * mi + g + 8 * h;
            if (row >= p.m) continue;
            const float4 t0 = table[mi][h][0], t1 = table[mi][h][1];
            const float cs[4][2] = {{t0.x, t0.y}, {t0.z, t0.w}, {t1.x, t1.y}, {t1.z, t1.w}};
            uint32_t w1[2], w2[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              const float2 y1 = __bfloat1622float2(__floats2bfloat162_rn(
                  acc[mi][4 * grp + i][2 * h] + b1[2 * i],
                  acc[mi][4 * grp + i][2 * h + 1] + b1[2 * i + 1]));
              const float2 y2 = __bfloat1622float2(__floats2bfloat162_rn(
                  acc[mi][4 * grp + 2 + i][2 * h] + b2[2 * i],
                  acc[mi][4 * grp + 2 + i][2 * h + 1] + b2[2 * i + 1]));
              const float* c0 = cs[2 * i];
              const float* c1 = cs[2 * i + 1];
              const __nv_bfloat162 q1 = __floats2bfloat162_rn(
                  fmaf(y1.x, c0[0], -__fmul_rn(y2.x, c0[1])),
                  fmaf(y1.y, c1[0], -__fmul_rn(y2.y, c1[1])));
              const __nv_bfloat162 q2 = __floats2bfloat162_rn(
                  fmaf(y1.x, c0[1], __fmul_rn(y2.x, c0[0])),
                  fmaf(y1.y, c1[1], __fmul_rn(y2.y, c1[0])));
              w1[i] = *reinterpret_cast<const uint32_t*>(&q1);
              w2[i] = *reinterpret_cast<const uint32_t*>(&q2);
            }
            *reinterpret_cast<uint2*>(out + static_cast<size_t>(row) * p.n + col) = make_uint2(w1[0], w1[1]);
            *reinterpret_cast<uint2*>(out + static_cast<size_t>(row) * p.n + col + 32) = make_uint2(w2[0], w2[1]);
          }
      } else {
        const int col = col0 + 32 * wn + 8 * t4;
        float bf[8] = {};
        if (p.bias != nullptr) {
          const uint4 raw = *reinterpret_cast<const uint4*>(p.bias + col);
          const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
          for (int n = 0; n < 4; ++n) {
            const float2 f = __bfloat1622float2(pairs[n]);
            bf[2 * n] = f.x; bf[2 * n + 1] = f.y;
          }
        }
#pragma unroll
        for (int mi = 0; mi < kFrags; ++mi)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int row = row0 + L::kHalf * wm + 16 * mi + g + 8 * h;
            uint4 packed;
            uint32_t* words = reinterpret_cast<uint32_t*>(&packed);
#pragma unroll
            for (int n = 0; n < 4; ++n) {
              const __nv_bfloat162 y = __floats2bfloat162_rn(
                  acc[mi][4 * grp + n][2 * h] + bf[2 * n],
                  acc[mi][4 * grp + n][2 * h + 1] + bf[2 * n + 1]);
              words[n] = *reinterpret_cast<const uint32_t*>(&y);
            }
            if (row < p.m) *reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * p.n + col) = packed;
          }
      }
    }
  };

  while (!mbar_try(a_scale_bar, 0)) {}
  using Long = std::integral_constant<int, MI>;
  using Short = std::integral_constant<int, MI - kOdd>;
  using Even = std::integral_constant<int, 0>;
  using Odd = std::integral_constant<int, 1>;
  const bool short_half = kOdd && (wm == 1);
  int stage_index = 0;
  uint32_t phase = 0;
  auto next_stage = [&]() {
    if (++stage_index == kMxStages) { stage_index = 0; phase ^= 1u; }
  };
#pragma unroll 1
  for (int it = 0; it < p.steps; it += 2) {
    if (short_half) step(it, stage_index, phase, Even{}, Short{});
    else step(it, stage_index, phase, Even{}, Long{});
    next_stage();
    if (short_half) step(it + 1, stage_index, phase, Odd{}, Short{});
    else step(it + 1, stage_index, phase, Odd{}, Long{});
    next_stage();
  }
  if constexpr (kEpilogue == kMxGeluQuant128) {
    if (short_half) gelu_quant128(Short{}); else gelu_quant128(Long{});
  } else {
    if (short_half) qkv_rope(Short{}); else qkv_rope(Long{});
  }
  __syncthreads();
  pdl_trigger();
}

// 128-column Residual (+ bias) TMA MXFP8 engine (any K % 128 == 0, N % 128 == 0)
constexpr int kMxResStages = 4, kMxResThreads = kMxThreads + 32;
template <int MI, int kOdd>
struct MxResLayout {
  static constexpr int kBM = 32 * MI - 16 * kOdd, kHalf = 16 * MI;
  static constexpr int kABytes = kBM * kMxBK;
  static constexpr int kOffAScale = kABytes, kOffW = kABytes + 1024, kOffWScale = kOffW + kMxWBytes / 2;
  static constexpr int kStageBytes = (kOffWScale + 1024 + 1023) / 1024 * 1024;
  static constexpr int kOffBars = kMxResStages * kStageBytes;
  static constexpr int kSmemBytes = kOffBars + 1024;
};

template <int MI, int kOdd>
__global__ void __launch_bounds__(kMxResThreads, 1) tile_mxfp8_residual_kernel(
    const __grid_constant__ CUtensorMap map_a, const MxTileParams p) {
  using L = MxResLayout<MI, kOdd>;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t ring = su32(smem), full = ring + L::kOffBars, empty = full + 8 * kMxResStages;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tile = blockIdx.x, nt = tile / p.tiles_m, mt = tile - nt * p.tiles_m, grp = nt & 1;
  const int row0 = mt * L::kBM;

  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&map_a));
    for (int s = 0; s < kMxResStages; ++s) {
      mbar_init(full + 8 * s, 1);
      mbar_init(empty + 8 * s, kMxWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_wait();

  if (warp == kMxWarps) {
    if (lane != 0) return;
    const int rb0 = row0 >> 7, rb1 = min(rb0 + 1, p.row_blocks - 1);
    const size_t a_scale_block = static_cast<size_t>(p.steps / 2) * 512;
    const uint8_t* w = p.w + static_cast<size_t>(nt >> 1) * p.steps * kMxWBlock;
#pragma unroll 1
    for (int n = 0; n < p.steps; ++n) {
      const int s = n % kMxResStages;
      const uint32_t stage = ring + static_cast<uint32_t>(s) * L::kStageBytes, bar = full + 8 * s;
      if (n >= kMxResStages) {
        while (!mbar_try(empty + 8 * s, ((n / kMxResStages) - 1) & 1)) {}
      } else if (n == 1) {
        while (!mbar_try(full, 0)) {}
      }
      const uint8_t* block = w + static_cast<size_t>(n) * kMxWBlock;
      const bool scales = !(n & 1);
      asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;"
                   ::"r"(bar), "r"(L::kABytes + kMxWBytes / 2 + (scales ? 2048 : 0)) : "memory");
      asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(stage), "l"(&map_a), "r"(n * kMxBK), "r"(row0), "r"(bar) : "memory");
      const uint32_t w_bytes = kMxWBytes / 2 + (scales && grp ? 1024 : 0);
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   ::"r"(stage + L::kOffW), "l"(block + grp * (kMxWBytes / 2)), "r"(w_bytes), "r"(bar) : "memory");
      if (scales) {
        if (!grp) {
          asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 1024, [%2];"
                       ::"r"(stage + L::kOffWScale), "l"(block + kMxWBytes), "r"(bar) : "memory");
        }
        const uint8_t* s0 = p.a_scale + rb0 * a_scale_block + (n >> 1) * 512;
        const uint8_t* s1 = p.a_scale + rb1 * a_scale_block + (n >> 1) * 512;
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 512, [%2];\n"
                     "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%3], [%4], 512, [%2];"
                     ::"r"(stage + L::kOffAScale), "l"(s0), "r"(bar),
                       "r"(stage + L::kOffAScale + 512), "l"(s1) : "memory");
      }
    }
    return;
  }

  const int wm = warp >> 2, wn = warp & 3;
  const int g = lane >> 2, t4 = lane & 3, j8 = lane >> 3, r8 = lane & 7;
  const int a_row = (j8 & 1) * 8 + r8, a_c = j8 >> 1, w_row = (j8 >> 1) * 8 + r8, w_c = j8 & 1;
  uint32_t a_off[2], w_off[2];
  for (int h = 0; h < 2; ++h) {
    a_off[h] = (L::kHalf * wm + a_row) * 64 + (((2 * h + a_c) ^ ((a_row >> 1) & 3)) << 4);
    w_off[h] = L::kOffW + (32 * wn + w_row) * 64 + (((2 * h + w_c) ^ ((w_row >> 1) & 3)) << 4);
  }
  const int a_scale_row = (row0 & 127) + L::kHalf * wm + g + 8 * (lane & 1);
  const uint32_t w_scale_off = L::kOffWScale + (wn * 8 + g) * 32 + 16 * grp;

  float acc[MI][4][4];
#pragma unroll
  for (int i = 0; i < MI * 16; ++i) (&acc[0][0][0])[i] = 0.0f;
  uint32_t sa[MI], sw[4];

  auto step = [&](int stage_index, uint32_t phase, auto parity_tag, auto frag_tag) {
    constexpr int kParity = std::decay_t<decltype(parity_tag)>::value;
    constexpr int kFrags = std::decay_t<decltype(frag_tag)>::value;
    const uint32_t base = ring + stage_index * L::kStageBytes;
    while (!mbar_try(full + 8 * stage_index, phase)) {}
    if (!kParity) {
#pragma unroll
      for (int mi = 0; mi < kFrags; ++mi) {
        const int r = a_scale_row + 16 * mi;
        sa[mi] = load_s32(base + L::kOffAScale + (r >> 7) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4);
      }
      load_s128(base + w_scale_off, sw);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t a[MI][4], b[2][4];
#pragma unroll
      for (int mi = 0; mi < kFrags; ++mi) ldsm_x4(base + a_off[h] + 1024 * mi, a[mi][0], a[mi][1], a[mi][2], a[mi][3]);
#pragma unroll
      for (int q = 0; q < 2; ++q) ldsm_x4(base + w_off[h] + q * 16 * 64, b[q][0], b[q][1], b[q][2], b[q][3]);
      if (h == 1) { __syncwarp(); arrive_elect(empty + 8 * stage_index); }
#pragma unroll
      for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int mi = 0; mi < kFrags; ++mi)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            float* d = acc[mi][2 * q + j];
            const uint32_t b0 = b[q][2 * j], b1 = b[q][2 * j + 1];
            if (kParity == 0 && h == 0) mma_mxfp8<0>(d, a[mi], b0, b1, sa[mi], sw[2 * q + j]);
            if (kParity == 0 && h == 1) mma_mxfp8<1>(d, a[mi], b0, b1, sa[mi], sw[2 * q + j]);
            if (kParity == 1 && h == 0) mma_mxfp8<2>(d, a[mi], b0, b1, sa[mi], sw[2 * q + j]);
            if (kParity == 1 && h == 1) mma_mxfp8<3>(d, a[mi], b0, b1, sa[mi], sw[2 * q + j]);
          }
    }
  };

  auto epilogue = [&](auto frag_tag) {
    constexpr int kFrags = std::decay_t<decltype(frag_tag)>::value;
    __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(p.out);
    const int col = nt * 128 + 32 * wn + 8 * t4;
    float fb_a[4] = {}, fb_b[4] = {};
    if (p.bias != nullptr) {
      const uint4 bias_raw = *reinterpret_cast<const uint4*>(p.bias + col);
      const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bias_raw);
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const float2 f = __bfloat1622float2(bp[n]);
        fb_a[n] = f.x; fb_b[n] = f.y;
      }
    }
    uint4 res[MI][2];
    if (p.residual != nullptr) {
#pragma unroll
      for (int mi = 0; mi < kFrags; ++mi)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = min(row0 + L::kHalf * wm + 16 * mi + g + 8 * h, p.m - 1);
          res[mi][h] = *reinterpret_cast<const uint4*>(p.residual + static_cast<size_t>(row) * p.n + col);
        }
    }
#pragma unroll
    for (int mi = 0; mi < kFrags; ++mi)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = row0 + L::kHalf * wm + 16 * mi + g + 8 * h;
        const __nv_bfloat162* r = reinterpret_cast<const __nv_bfloat162*>(&res[mi][h]);
        uint4 packed;
        uint32_t* words = reinterpret_cast<uint32_t*>(&packed);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const float2 y = __bfloat1622float2(__floats2bfloat162_rn(
              acc[mi][n][2 * h] + fb_a[n], acc[mi][n][2 * h + 1] + fb_b[n]));
          if (p.residual != nullptr) {
            const float2 fr = __bfloat1622float2(r[n]);
            const __nv_bfloat162 o = __floats2bfloat162_rn(y.x + fr.x, y.y + fr.y);
            words[n] = *reinterpret_cast<const uint32_t*>(&o);
          } else {
            const __nv_bfloat162 o = __floats2bfloat162_rn(y.x, y.y);
            words[n] = *reinterpret_cast<const uint32_t*>(&o);
          }
        }
        if (row < p.m) *reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * p.n + col) = packed;
      }
  };

  using Long = std::integral_constant<int, MI>;
  using Short = std::integral_constant<int, MI - kOdd>;
  using Even = std::integral_constant<int, 0>;
  using Odd = std::integral_constant<int, 1>;
  const bool short_half = kOdd && (wm == 1);
  int stage_index = 0;
  uint32_t phase = 0;
  auto next_stage = [&]() {
    if (++stage_index == kMxResStages) { stage_index = 0; phase ^= 1u; }
  };
#pragma unroll 1
  for (int it = 0; it < p.steps; it += 2) {
    if (short_half) step(stage_index, phase, Even{}, Short{}); else step(stage_index, phase, Even{}, Long{});
    next_stage();
    if (short_half) step(stage_index, phase, Odd{}, Short{}); else step(stage_index, phase, Odd{}, Long{});
    next_stage();
  }
  if (short_half) epilogue(Short{}); else epilogue(Long{});
  __syncthreads();
  pdl_trigger();
}

// Offline/init packer: row-major W[N, K] + SFB[N, K/32] -> nk_tile256 [N/256][K/64][256*64 + 1024]
__global__ void __launch_bounds__(256) pack_mxfp8_nk_tile256_kernel(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ sfb,
    int src_sf_layout,
    uint8_t* __restrict__ packed_out,
    int N,
    int K,
    int rope_cols) {
  const int nt = static_cast<int>(blockIdx.x);
  const int ks = static_cast<int>(blockIdx.y);
  const int steps = K / kMxBK;
  const int tid = threadIdx.x;
  uint8_t* blk = packed_out + (static_cast<size_t>(nt) * steps + ks) * kMxWBlock;
  const int num_k_blks = K >> 5;

  // Pack 256 x 64 data bytes (4 chunks of 16 bytes per row = 1024 16B ops)
  for (int i = tid; i < kMxBN * 4; i += 256) {
    const int row_in_256 = i >> 2;
    const int ch = i & 3;
    const int grp = row_in_256 >> 7;
    const int r = row_in_256 & 127;
    const int wn = r >> 5;
    const int nf = (r >> 3) & 3;
    const int t = (r >> 1) & 3;
    const int j = r & 1;
    const int col0 = nt * kMxBN + grp * 128;
    const int perm_r = (col0 < rope_cols)
        ? (64 * (wn >> 1) + 32 * (nf >> 1) + 16 * (wn & 1) + 4 * t + 2 * (nf & 1) + j)
        : (32 * wn + 8 * t + 2 * nf + j);
    const int src_row = col0 + perm_r;
    const int sw_ch = ch ^ ((row_in_256 >> 1) & 3);
    const uint4 v = *reinterpret_cast<const uint4*>(
        w_fp8 + static_cast<size_t>(src_row) * K + ks * kMxBK + ch * 16);
    *reinterpret_cast<uint4*>(blk + row_in_256 * kMxBK + sw_ch * 16) = v;
  }

  // Pack 1024B E8M0 scales on even K-steps (2 x 64 = 128B per step) -> [wn 4][g 8][nf 8][4 k_blk]
  // Layout matches LoadShared128 at (wn * 8 + g) * 32 + 16 * grp: each wn,g,nf holds 4 scales (ks, ks+1 -> 4x32B)
  if ((ks & 1) == 0) {
    for (int i = tid; i < 256; i += 256) {
      const int wn = i >> 6;
      const int g = (i >> 3) & 7;
      const int nf = i & 7;
      const int grp = nf >> 2;
      const int col0 = nt * kMxBN + grp * 128;
      // Row inside 128: matches 32*wn + 8*(nf&3) + g
      const int r = 32 * wn + 8 * (nf & 3) + g;
      const int rn = r >> 5;
      const int rnf = (r >> 3) & 3;
      const int rt = (r >> 1) & 3;
      const int rj = r & 1;
      const int perm_r = (col0 < rope_cols)
          ? (64 * (rn >> 1) + 32 * (rnf >> 1) + 16 * (rn & 1) + 4 * rt + 2 * (rnf & 1) + rj)
          : (32 * rn + 8 * rt + 2 * rnf + rj);
      const int src_row = col0 + perm_r;
      const int kb_base = ks * 2;
      uint8_t s4[4];
      for (int q = 0; q < 4; ++q) {
        const int kb = kb_base + q;
        const int64_t idx = (src_sf_layout == LASER_SF_SWIZZLED_128X4)
            ? sf_swizzled_128x4_idx(src_row, kb, num_k_blks)
            : (static_cast<int64_t>(src_row) * num_k_blks + kb);
        s4[q] = sfb[idx];
      }
      uint32_t packed4 = static_cast<uint32_t>(s4[0]) | (static_cast<uint32_t>(s4[1]) << 8) |
                         (static_cast<uint32_t>(s4[2]) << 16) | (static_cast<uint32_t>(s4[3]) << 24);
      *reinterpret_cast<uint32_t*>(blk + kMxWBytes + ((wn * 8 + g) * 8 + nf) * 4) = packed4;
    }
  } else {
    // Odd steps share the preceding scale tile. The reserved bytes remain
    // part of the packed ABI and must not leak a prior arena occupant.
    static_assert(kMxWBlock - kMxWBytes == 256 * sizeof(uint32_t));
    reinterpret_cast<uint32_t*>(blk + kMxWBytes)[tid] = 0;
  }
}

template <int kRows16 = 1>
cudaError_t launch_mx_tile_epi(
    int rows16, int epi_kind, const CUtensorMap& map_a, const MxTileParams& p,
    int grid, int device, int enable_pdl, cudaStream_t stream) {
  if (rows16 != kRows16) {
    if constexpr (kRows16 < kMxMaxRows16) {
      return launch_mx_tile_epi<kRows16 + 1>(rows16, epi_kind, map_a, p, grid, device, enable_pdl, stream);
    }
    return cudaErrorInvalidValue;
  }
  constexpr int MI = (kRows16 + 1) / 2;
  constexpr int kOdd = kRows16 % 2;
  using L = MxLayout<MI, kOdd>;
  static bool attr_g[64] = {};
  static bool attr_r[64] = {};
  const int dev_i = (device >= 0 && device < 64) ? device : 0;
  if (epi_kind == kMxGeluQuant128) {
    if (!attr_g[dev_i]) {
      cudaFuncSetAttribute(tile_mxfp8_kernel<MI, kOdd, kMxGeluQuant128>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, L::kSmemBytes);
      attr_g[dev_i] = true;
    }
    return laser_hal::launch_with_pdl(
        tile_mxfp8_kernel<MI, kOdd, kMxGeluQuant128>, dim3(grid), dim3(kMxThreads),
        L::kSmemBytes, stream, enable_pdl, map_a, p);
  }
  if (!attr_r[dev_i]) {
    cudaFuncSetAttribute(tile_mxfp8_kernel<MI, kOdd, kMxQkvRope>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, L::kSmemBytes);
    attr_r[dev_i] = true;
  }
  return laser_hal::launch_with_pdl(
      tile_mxfp8_kernel<MI, kOdd, kMxQkvRope>, dim3(grid), dim3(kMxThreads),
      L::kSmemBytes, stream, enable_pdl, map_a, p);
}

template <int kRows16 = 1>
cudaError_t launch_mx_residual(
    int rows16, const CUtensorMap& map_a, const MxTileParams& p,
    int grid, int device, int enable_pdl, cudaStream_t stream) {
  if (rows16 != kRows16) {
    if constexpr (kRows16 < kMxMaxRows16) {
      return launch_mx_residual<kRows16 + 1>(rows16, map_a, p, grid, device, enable_pdl, stream);
    }
    return cudaErrorInvalidValue;
  }
  constexpr int MI = (kRows16 + 1) / 2;
  constexpr int kOdd = kRows16 % 2;
  using L = MxResLayout<MI, kOdd>;
  static bool attr[64] = {};
  const int dev_i = (device >= 0 && device < 64) ? device : 0;
  if (!attr[dev_i]) {
    cudaFuncSetAttribute(tile_mxfp8_residual_kernel<MI, kOdd>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, L::kSmemBytes);
    attr[dev_i] = true;
  }
  return laser_hal::launch_with_pdl(
      tile_mxfp8_residual_kernel<MI, kOdd>, dim3(grid), dim3(kMxResThreads),
      L::kSmemBytes, stream, enable_pdl, map_a, p);
}

inline CUtensorMap encode_2d_map(
    TensorMapEncodeFn fn, const void* ptr, CUtensorMapDataType dtype,
    uint64_t rows, uint64_t cols, uint32_t box_cols, uint32_t box_rows,
    CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2p) {
  CUtensorMap m{};
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * (dtype == CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 ? 2ULL : 1ULL)};
  cuuint32_t box[2] = {box_cols, box_rows};
  cuuint32_t elem[2] = {1u, 1u};
  fn(&m, dtype, 2, const_cast<void*>(ptr), dims, strides, box, elem,
     CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return m;
}

// ============================================================================
// 3. xinfer tile_nvfp4_sm120 (nk_tile128 + nk_tile256 + GluSiluQuant)
// ============================================================================

constexpr int kFp4BK = 128;
constexpr int kFp4BKBytes = 64;
constexpr int kFp4Warps = 8;
constexpr int kFp4Threads = kFp4Warps * 32;
constexpr int kFp4LoaderThreads = kFp4Threads + 32;
constexpr int kFp4Stages128 = 4;
constexpr int kFp4Stages256 = 3;
constexpr int kFp4MaxRows128 = 10;
constexpr int kFp4MaxRows256 = 8;

constexpr int kFp4BN128 = 128;
constexpr int kFp4WBytes128 = kFp4BN128 * kFp4BKBytes;          // 8192 B
constexpr int kFp4WScaleBytes128 = 1024;
constexpr int kFp4WBlock128 = kFp4WBytes128 + kFp4WScaleBytes128;  // 9216 B

constexpr int kFp4BN256 = 256;
constexpr int kFp4WBytes256 = kFp4BN256 * kFp4BKBytes;          // 16384 B
constexpr int kFp4WScaleBytes256 = 2048;
constexpr int kFp4WBlock256 = kFp4WBytes256 + kFp4WScaleBytes256;  // 18432 B

constexpr float kFp4MinScale = 1.0f / 64.0f;

__device__ __forceinline__ void mma_nvfp4(
    float* d, const uint32_t* a, uint32_t b0, uint32_t b1,
    uint32_t a_scale, uint32_t b_scale) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "r"(a_scale), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)),
        "r"(b_scale), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)));
#else
  (void)d; (void)a; (void)b0; (void)b1; (void)a_scale; (void)b_scale;
  __trap();
#endif
}

__device__ __forceinline__ uint8_t fp4_e2m1_code(float v) {
  float a = fabsf(v);
  if (a > 6.0f) a = 6.0f;
  uint8_t mag = 0;
  if (a > 5.0f) mag = 7;
  else if (a >= 3.5f) mag = 6;
  else if (a > 2.5f) mag = 5;
  else if (a >= 1.75f) mag = 4;
  else if (a > 1.25f) mag = 3;
  else if (a >= 0.75f) mag = 2;
  else if (a > 0.25f) mag = 1;
  return static_cast<uint8_t>(mag | (signbit(v) ? 8u : 0u));
}

__device__ __forceinline__ uint32_t fp4_pack_e2m1x8_div(const float* v, float decode) {
  const float inv = __frcp_rn(decode);
  uint32_t word = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    word |= (static_cast<uint32_t>(fp4_e2m1_code(v[i] * inv)) << (4 * i));
  }
  return word;
}

__device__ __forceinline__ float fp4_gelu_tanh(float x) {
  float th;
  asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(x * fmaf(0.035677408f, x * x, 0.79788456f)));
  return 0.5f * fmaf(x, th, x);
}

__device__ __forceinline__ float fp4_gelu_erf(float x) {
  return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
}

template <int MI, int kOdd>
struct Fp4Layout128 {
  static constexpr int kBM = 32 * MI - 16 * kOdd;
  static constexpr int kHalf = 16 * MI;
  static constexpr int kABytes = kBM * kFp4BKBytes;
  static constexpr int kOffAScale = kABytes;
  static constexpr int kOffW = kOffAScale + 2048;
  static constexpr int kOffWScale = kOffW + kFp4WBytes128;
  static constexpr int kStageBytes = (kOffWScale + kFp4WScaleBytes128 + 1023) / 1024 * 1024;
  static constexpr int kOffBars = kFp4Stages128 * kStageBytes;
  static constexpr int kSmemBytes = kOffBars + 1024;
};

template <int MI, int kOdd>
struct Fp4Layout256 {
  static constexpr int kBM = 32 * MI - 16 * kOdd;
  static constexpr int kHalf = 16 * MI;
  static constexpr int kABytes = kBM * kFp4BKBytes;
  static constexpr int kOffAScale = kABytes;
  static constexpr int kOffW = kOffAScale + 2048;
  static constexpr int kOffWScale = kOffW + kFp4WBytes256;
  static constexpr int kStageBytes = (kOffWScale + kFp4WScaleBytes256 + 1023) / 1024 * 1024;
  static constexpr int kOffBars = kFp4Stages256 * kStageBytes;
  static constexpr int kSmemBytes = kOffBars + 1024;
};

enum Fp4Epi256 {
  kFp4Plain = 0,
  kFp4GeluTanh = 1,
  kFp4GeluTanhQuant = 2,
  kFp4Gelu = 3,
  kFp4GeluQuant = 4,
  kFp4QkvRope = 5,
  kFp4GluSiluQuant = 6,
};

struct Fp4TileParams {
  const uint8_t* a_scale;
  const uint8_t* w;
  const __nv_bfloat16* bias;
  const __nv_bfloat16* residual;
  uint8_t* out;
  uint8_t* q_scale;
  const float4* rope;
  float alpha0, alpha1, alpha2;
  int n0, n1;
  int m, n, tiles_m, row_blocks, steps, rope_cols;
};

template <int MI, int kOdd>
__global__ void __launch_bounds__(kFp4LoaderThreads, 1) tile_nvfp4_128_kernel(
    const __grid_constant__ CUtensorMap map_a, const Fp4TileParams p) {
  using L = Fp4Layout128<MI, kOdd>;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t ring = su32(smem);
  const uint32_t full = ring + L::kOffBars;
  const uint32_t empty = full + 8 * kFp4Stages128;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x;
  const int nt = tile / p.tiles_m;
  const int mt = tile - nt * p.tiles_m;
  const int row0 = mt * L::kBM;

  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&map_a));
    for (int s = 0; s < kFp4Stages128; ++s) {
      mbar_init(full + 8 * s, 1);
      mbar_init(empty + 8 * s, kFp4Warps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_wait();

  if (warp == kFp4Warps) {
    if (lane != 0) return;
    const int rb0 = row0 >> 7;
    const int rb1 = min(rb0 + 1, p.row_blocks - 1);
    const size_t a_scale_row_stride = static_cast<size_t>(p.steps) * 1024;
    const uint8_t* w_base = p.w + static_cast<size_t>(nt) * p.steps * kFp4WBlock128;
#pragma unroll 1
    for (int n = 0; n < p.steps; ++n) {
      const int s = n % kFp4Stages128;
      const uint32_t stage = ring + static_cast<uint32_t>(s) * L::kStageBytes;
      const uint32_t bar = full + 8 * s;
      if (n >= kFp4Stages128) {
        while (!mbar_try(empty + 8 * s, ((n / kFp4Stages128) - 1) & 1)) {}
      } else if (n == 1) {
        while (!mbar_try(full, 0)) {}
      }
      const uint8_t* w_src = w_base + static_cast<size_t>(n) * kFp4WBlock128;
      const uint8_t* s0 = p.a_scale + static_cast<size_t>(rb0) * a_scale_row_stride + static_cast<size_t>(n) * 1024;
      const uint8_t* s1 = p.a_scale + static_cast<size_t>(rb1) * a_scale_row_stride + static_cast<size_t>(n) * 1024;
      asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;"
                   ::"r"(bar), "r"(L::kABytes + kFp4WBlock128 + 2048) : "memory");
      asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(stage), "l"(&map_a), "r"(n * kFp4BKBytes), "r"(row0), "r"(bar) : "memory");
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   ::"r"(stage + L::kOffW), "l"(w_src), "r"(kFp4WBlock128), "r"(bar) : "memory");
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 1024, [%2];\n"
                   "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%3], [%4], 1024, [%2];"
                   ::"r"(stage + L::kOffAScale), "l"(s0), "r"(bar),
                     "r"(stage + L::kOffAScale + 1024), "l"(s1) : "memory");
    }
    return;
  }

  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int j8 = lane >> 3;
  const int r8 = lane & 7;
  const int a_row = (j8 & 1) * 8 + r8;
  const int a_c = j8 >> 1;
  const int w_row = (j8 >> 1) * 8 + r8;
  const int w_c = j8 & 1;
  uint32_t a_off[2], w_off[2];
  for (int h = 0; h < 2; ++h) {
    a_off[h] = (L::kHalf * wm + a_row) * 64 + (((2 * h + a_c) ^ ((a_row >> 1) & 3)) << 4);
    w_off[h] = L::kOffW + (32 * wn + w_row) * 64 + (((2 * h + w_c) ^ ((w_row >> 1) & 3)) << 4);
  }
  const int a_scale_row = (row0 & 127) + L::kHalf * wm + g + 8 * (lane & 1);
  const uint32_t w_scale_off = L::kOffWScale + (wn * 8 + g) * 16;

  float acc[MI][4][4];
#pragma unroll
  for (int i = 0; i < MI * 16; ++i) (&acc[0][0][0])[i] = 0.0f;

  auto step = [&](int stage_index, uint32_t phase, auto frag_tag) {
    constexpr int kFrags = std::decay_t<decltype(frag_tag)>::value;
    const uint32_t base = ring + static_cast<uint32_t>(stage_index) * L::kStageBytes;
    while (!mbar_try(full + 8 * stage_index, phase)) {}
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t sa[MI], sw[4];
      uint32_t a[MI][4], b[2][4];
#pragma unroll
      for (int mi = 0; mi < kFrags; ++mi) {
        const int r = a_scale_row + 16 * mi;
        sa[mi] = load_s32(base + L::kOffAScale + (r >> 7) * 1024 + h * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4);
        ldsm_x4(base + a_off[h] + 1024 * mi, a[mi][0], a[mi][1], a[mi][2], a[mi][3]);
      }
      load_s128(base + w_scale_off + h * 512, sw);
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        ldsm_x4(base + w_off[h] + q * 16 * 64, b[q][0], b[q][1], b[q][2], b[q][3]);
      }
      if (h == 1) {
        __syncwarp();
        arrive_elect(empty + 8 * stage_index);
      }
#pragma unroll
      for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int mi = 0; mi < kFrags; ++mi)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            mma_nvfp4(acc[mi][2 * q + j], a[mi], b[q][2 * j], b[q][2 * j + 1], sa[mi], sw[2 * q + j]);
          }
    }
  };

  auto epilogue = [&](auto frag_tag) {
    constexpr int kFrags = std::decay_t<decltype(frag_tag)>::value;
    __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(p.out);
    const int col = nt * 128 + 32 * wn + 8 * t4;
    const float alpha = (col < p.n0) ? p.alpha0 : (col < p.n1) ? p.alpha1 : p.alpha2;
    uint4 bias_raw = make_uint4(0u, 0u, 0u, 0u);
    if (p.bias != nullptr) bias_raw = *reinterpret_cast<const uint4*>(p.bias + col);
    const __nv_bfloat162* bias = reinterpret_cast<const __nv_bfloat162*>(&bias_raw);

    uint4 res[MI][2];
    if (p.residual != nullptr) {
#pragma unroll
      for (int mi = 0; mi < kFrags; ++mi)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = min(row0 + L::kHalf * wm + 16 * mi + g + 8 * h, p.m - 1);
          res[mi][h] = *reinterpret_cast<const uint4*>(p.residual + static_cast<size_t>(row) * p.n + col);
        }
    }
#pragma unroll
    for (int mi = 0; mi < kFrags; ++mi)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = row0 + L::kHalf * wm + 16 * mi + g + 8 * h;
        const __nv_bfloat162* r = reinterpret_cast<const __nv_bfloat162*>(&res[mi][h]);
        uint4 packed;
        uint32_t* words = reinterpret_cast<uint32_t*>(&packed);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const float2 fb = __bfloat1622float2(bias[n]);
          __nv_bfloat162 y = __floats2bfloat162_rn(
              fmaf(acc[mi][n][2 * h], alpha, fb.x),
              fmaf(acc[mi][n][2 * h + 1], alpha, fb.y));
          if (p.residual != nullptr) {
            const float2 fy = __bfloat1622float2(y), fr = __bfloat1622float2(r[n]);
            y = __floats2bfloat162_rn(fy.x + fr.x, fy.y + fr.y);
          }
          words[n] = *reinterpret_cast<const uint32_t*>(&y);
        }
        if (row < p.m) *reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * p.n + col) = packed;
      }
  };

  using Long = std::integral_constant<int, MI>;
  using Short = std::integral_constant<int, MI - kOdd>;
  const bool short_half = kOdd && wm == 1;
  int stage_index = 0;
  uint32_t phase = 0;
#pragma unroll 1
  for (int it = 0; it < p.steps; ++it) {
    if (short_half) step(stage_index, phase, Short{});
    else step(stage_index, phase, Long{});
    if (++stage_index == kFp4Stages128) { stage_index = 0; phase ^= 1u; }
  }
  if (short_half) epilogue(Short{});
  else epilogue(Long{});
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  if (threadIdx.x == 0) {
    pdl_trigger();
  }
}

template <int MI, int kOdd, int kEpilogue>
__global__ void __launch_bounds__(kFp4LoaderThreads, 1) tile_nvfp4_256_kernel(
    const __grid_constant__ CUtensorMap map_a, const Fp4TileParams p) {
  using L = Fp4Layout256<MI, kOdd>;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t ring = su32(smem);
  const uint32_t full = ring + L::kOffBars;
  const uint32_t empty = full + 8 * kFp4Stages256;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x;
  const int nt = tile / p.tiles_m;
  const int mt = tile - nt * p.tiles_m;
  const int row0 = mt * L::kBM;

  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&map_a));
    for (int s = 0; s < kFp4Stages256; ++s) {
      mbar_init(full + 8 * s, 1);
      mbar_init(empty + 8 * s, kFp4Warps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_wait();

  if (warp == kFp4Warps) {
    if (lane != 0) return;
    const int rb0 = row0 >> 7;
    const int rb1 = min(rb0 + 1, p.row_blocks - 1);
    const size_t a_scale_row_stride = static_cast<size_t>(p.steps) * 1024;
    const uint8_t* w_base = p.w + static_cast<size_t>(nt) * p.steps * kFp4WBlock256;
#pragma unroll 1
    for (int n = 0; n < p.steps; ++n) {
      const int s = n % kFp4Stages256;
      const uint32_t stage = ring + static_cast<uint32_t>(s) * L::kStageBytes;
      const uint32_t bar = full + 8 * s;
      if (n >= kFp4Stages256) {
        while (!mbar_try(empty + 8 * s, ((n / kFp4Stages256) - 1) & 1)) {}
      } else if (n == 1) {
        while (!mbar_try(full, 0)) {}
      }
      const uint8_t* w_src = w_base + static_cast<size_t>(n) * kFp4WBlock256;
      const uint8_t* s0 = p.a_scale + static_cast<size_t>(rb0) * a_scale_row_stride + static_cast<size_t>(n) * 1024;
      const uint8_t* s1 = p.a_scale + static_cast<size_t>(rb1) * a_scale_row_stride + static_cast<size_t>(n) * 1024;
      asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;"
                   ::"r"(bar), "r"(L::kABytes + kFp4WBlock256 + 2048) : "memory");
      asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(stage), "l"(&map_a), "r"(n * kFp4BKBytes), "r"(row0), "r"(bar) : "memory");
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   ::"r"(stage + L::kOffW), "l"(w_src), "r"(kFp4WBlock256), "r"(bar) : "memory");
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], 1024, [%2];\n"
                   "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%3], [%4], 1024, [%2];"
                   ::"r"(stage + L::kOffAScale), "l"(s0), "r"(bar),
                     "r"(stage + L::kOffAScale + 1024), "l"(s1) : "memory");
    }
    return;
  }

  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int j8 = lane >> 3;
  const int r8 = lane & 7;
  const int a_row = (j8 & 1) * 8 + r8;
  const int a_c = j8 >> 1;
  const int w_row = (j8 >> 1) * 8 + r8;
  const int w_c = j8 & 1;
  uint32_t a_off[2], w_off[2];
  for (int h = 0; h < 2; ++h) {
    a_off[h] = (L::kHalf * wm + a_row) * 64 + (((2 * h + a_c) ^ ((a_row >> 1) & 3)) << 4);
    w_off[h] = L::kOffW + (32 * wn + w_row) * 64 + (((2 * h + w_c) ^ ((w_row >> 1) & 3)) << 4);
  }
  const int a_scale_row = (row0 & 127) + L::kHalf * wm + g + 8 * (lane & 1);
  const uint32_t w_scale_off = L::kOffWScale + (wn * 8 + g) * 16;

  float acc[MI][8][4];
#pragma unroll
  for (int i = 0; i < MI * 32; ++i) (&acc[0][0][0])[i] = 0.0f;

  auto step = [&](int stage_index, uint32_t phase, auto frag_tag) {
    constexpr int kFrags = std::decay_t<decltype(frag_tag)>::value;
    const uint32_t base = ring + static_cast<uint32_t>(stage_index) * L::kStageBytes;
    while (!mbar_try(full + 8 * stage_index, phase)) {}
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t sa[MI], sw[4];
      uint32_t a[MI][4], b[2][4];
#pragma unroll
      for (int mi = 0; mi < kFrags; ++mi) {
        const int r = a_scale_row + 16 * mi;
        sa[mi] = load_s32(base + L::kOffAScale + (r >> 7) * 1024 + h * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4);
        ldsm_x4(base + a_off[h] + 1024 * mi, a[mi][0], a[mi][1], a[mi][2], a[mi][3]);
      }
      load_s128(base + w_scale_off + h * 512, sw);
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        ldsm_x4(base + w_off[h] + q * 16 * 64, b[q][0], b[q][1], b[q][2], b[q][3]);
      }
#pragma unroll
      for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int mi = 0; mi < kFrags; ++mi)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            mma_nvfp4(acc[mi][2 * q + j], a[mi], b[q][2 * j], b[q][2 * j + 1], sa[mi], sw[2 * q + j]);
          }
      load_s128(base + w_scale_off + 1024 + h * 512, sw);
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        ldsm_x4(base + w_off[h] + (128 + q * 16) * 64, b[q][0], b[q][1], b[q][2], b[q][3]);
      }
      if (h == 1) {
        __syncwarp();
        arrive_elect(empty + 8 * stage_index);
      }
#pragma unroll
      for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int mi = 0; mi < kFrags; ++mi)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            mma_nvfp4(acc[mi][4 + 2 * q + j], a[mi], b[q][2 * j], b[q][2 * j + 1], sa[mi], sw[2 * q + j]);
          }
    }
  };

  auto epilogue_act_or_quant = [&](auto frag_tag) {
    constexpr int kFrags = std::decay_t<decltype(frag_tag)>::value;
    constexpr bool kQuant = (kEpilogue == kFp4GeluTanhQuant || kEpilogue == kFp4GeluQuant);
    constexpr bool kUseTanh = (kEpilogue == kFp4GeluTanh || kEpilogue == kFp4GeluTanhQuant);
    [[maybe_unused]] constexpr bool kUseErf = (kEpilogue == kFp4Gelu || kEpilogue == kFp4GeluQuant);
    [[maybe_unused]] const int scale_col_blocks = (p.n / 16) / 4;

#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
      float bias[8];
      if (p.bias != nullptr) {
        const uint4 raw = *reinterpret_cast<const uint4*>(p.bias + nt * kFp4BN256 + grp * 128 + 32 * wn + 8 * t4);
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(pairs[i]);
          bias[2 * i] = f.x; bias[2 * i + 1] = f.y;
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) bias[i] = 0.0f;
      }
#pragma unroll
      for (int mi = 0; mi < kFrags; ++mi) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = row0 + L::kHalf * wm + 16 * mi + g + 8 * h;
          [[maybe_unused]] float v[8];
          uint32_t bf16_words[4];
#pragma unroll
          for (int n = 0; n < 4; ++n) {
            const __nv_bfloat162 y = __floats2bfloat162_rn(
                fmaf(acc[mi][4 * grp + n][2 * h], p.alpha0, bias[2 * n]),
                fmaf(acc[mi][4 * grp + n][2 * h + 1], p.alpha0, bias[2 * n + 1]));
            if constexpr (kUseTanh) {
              const float2 fy = __bfloat1622float2(y);
              const __nv_bfloat162 ay = __floats2bfloat162_rn(fp4_gelu_tanh(fy.x), fp4_gelu_tanh(fy.y));
              bf16_words[n] = *reinterpret_cast<const uint32_t*>(&ay);
              if constexpr (kQuant) {
                const float2 fay = __bfloat1622float2(ay);
                v[2 * n] = fay.x; v[2 * n + 1] = fay.y;
              }
            } else if constexpr (kUseErf) {
              const float2 fy = __bfloat1622float2(y);
              const __nv_bfloat162 ay = __floats2bfloat162_rn(fp4_gelu_erf(fy.x), fp4_gelu_erf(fy.y));
              bf16_words[n] = *reinterpret_cast<const uint32_t*>(&ay);
              if constexpr (kQuant) {
                const float2 fay = __bfloat1622float2(ay);
                v[2 * n] = fay.x; v[2 * n + 1] = fay.y;
              }
            } else {
              bf16_words[n] = *reinterpret_cast<const uint32_t*>(&y);
              if constexpr (kQuant) {
                const float2 fy = __bfloat1622float2(y);
                v[2 * n] = fy.x; v[2 * n + 1] = fy.y;
              }
            }
          }
          if constexpr (kQuant) {
            float mx = fabsf(v[0]);
#pragma unroll
            for (int k = 1; k < 8; ++k) mx = fmaxf(mx, fabsf(v[k]));
            const float amax = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            const __nv_fp8_e4m3 sc_fp8(fminf(448.0f, fmaxf(kFp4MinScale, amax * (1.0f / 6.0f))));
            const uint32_t qword = fp4_pack_e2m1x8_div(v, static_cast<float>(sc_fp8));
            if (row < p.m) {
              *reinterpret_cast<uint32_t*>(
                  p.out + static_cast<size_t>(row) * (p.n / 2) + nt * 128 + grp * 64 + wn * 16 + t4 * 4) = qword;
              if ((t4 & 1) == 0) {
                p.q_scale[sf_swizzled_128x4_idx(row, nt * 16 + grp * 8 + wn * 2 + (t4 >> 1), scale_col_blocks * 4)] = sc_fp8.__x;
              }
            }
          } else {
            if (row < p.m) {
              *reinterpret_cast<uint4*>(
                  reinterpret_cast<__nv_bfloat16*>(p.out) + static_cast<size_t>(row) * p.n +
                  nt * kFp4BN256 + grp * 128 + 32 * wn + 8 * t4) =
                  make_uint4(bf16_words[0], bf16_words[1], bf16_words[2], bf16_words[3]);
            }
          }
        }
      }
    }
    if constexpr (kQuant) {
      if (mt == p.tiles_m - 1) {
        const int padded_rows = ((p.m + 127) / 128) * 128;
        if (p.m < padded_rows) {
          const int pad_rows = padded_rows - p.m;
          for (int idx = threadIdx.x; idx < pad_rows * 16; idx += kFp4Warps * 32) {
            const int r = p.m + (idx >> 4);
            const int b = nt * 16 + (idx & 15);
            p.q_scale[sf_swizzled_128x4_idx(r, b, scale_col_blocks * 4)] = 0u;
          }
        }
      }
    }
  };

  auto epilogue_qkv_rope = [&](auto frag_tag) {
    constexpr int kFrags = std::decay_t<decltype(frag_tag)>::value;
    __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(p.out);
    const int pair0 = 16 * (wn & 1) + 4 * t4;
#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
      const int col0 = nt * kFp4BN256 + grp * 128;
      if (col0 < p.rope_cols && p.rope != nullptr) {
        const int col = col0 + 64 * (wn >> 1) + pair0;
        float b1[4] = {0, 0, 0, 0}, b2[4] = {0, 0, 0, 0};
        if (p.bias != nullptr) {
          const uint2 r1 = *reinterpret_cast<const uint2*>(p.bias + col);
          const uint2 r2 = *reinterpret_cast<const uint2*>(p.bias + col + 32);
          const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
          const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const float2 f1 = __bfloat1622float2(p1[i]), f2 = __bfloat1622float2(p2[i]);
            b1[2 * i] = f1.x; b1[2 * i + 1] = f1.y; b2[2 * i] = f2.x; b2[2 * i + 1] = f2.y;
          }
        }
#pragma unroll
        for (int mi = 0; mi < kFrags; ++mi)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int row = row0 + L::kHalf * wm + 16 * mi + g + 8 * h;
            if (row >= p.m) continue;
            const float4 t0 = __ldg(p.rope + static_cast<size_t>(pair0 >> 1) * p.m + row);
            const float4 t1 = __ldg(p.rope + static_cast<size_t>((pair0 >> 1) + 1) * p.m + row);
            const float cs[4][2] = {{t0.x, t0.y}, {t0.z, t0.w}, {t1.x, t1.y}, {t1.z, t1.w}};
            uint32_t w1[2], w2[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              const float2 y1 = __bfloat1622float2(__floats2bfloat162_rn(
                  fmaf(acc[mi][4 * grp + i][2 * h], p.alpha0, b1[2 * i]),
                  fmaf(acc[mi][4 * grp + i][2 * h + 1], p.alpha0, b1[2 * i + 1])));
              const float2 y2 = __bfloat1622float2(__floats2bfloat162_rn(
                  fmaf(acc[mi][4 * grp + 2 + i][2 * h], p.alpha0, b2[2 * i]),
                  fmaf(acc[mi][4 * grp + 2 + i][2 * h + 1], p.alpha0, b2[2 * i + 1])));
              const float* c0 = cs[2 * i];
              const float* c1 = cs[2 * i + 1];
              const __nv_bfloat162 q1 = __floats2bfloat162_rn(
                  fmaf(y1.x, c0[0], -__fmul_rn(y2.x, c0[1])),
                  fmaf(y1.y, c1[0], -__fmul_rn(y2.y, c1[1])));
              const __nv_bfloat162 q2 = __floats2bfloat162_rn(
                  fmaf(y1.x, c0[1], __fmul_rn(y2.x, c0[0])),
                  fmaf(y1.y, c1[1], __fmul_rn(y2.y, c1[0])));
              w1[i] = *reinterpret_cast<const uint32_t*>(&q1);
              w2[i] = *reinterpret_cast<const uint32_t*>(&q2);
            }
            *reinterpret_cast<uint2*>(out + static_cast<size_t>(row) * p.n + col) = make_uint2(w1[0], w1[1]);
            *reinterpret_cast<uint2*>(out + static_cast<size_t>(row) * p.n + col + 32) = make_uint2(w2[0], w2[1]);
          }
      } else {
        const int col = col0 + 32 * wn + 8 * t4;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (p.bias != nullptr) raw = *reinterpret_cast<const uint4*>(p.bias + col);
        const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int mi = 0; mi < kFrags; ++mi)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int row = row0 + L::kHalf * wm + 16 * mi + g + 8 * h;
            uint4 packed;
            uint32_t* words = reinterpret_cast<uint32_t*>(&packed);
#pragma unroll
            for (int n = 0; n < 4; ++n) {
              const float2 f = __bfloat1622float2(pairs[n]);
              const __nv_bfloat162 y = __floats2bfloat162_rn(
                  fmaf(acc[mi][4 * grp + n][2 * h], p.alpha0, f.x),
                  fmaf(acc[mi][4 * grp + n][2 * h + 1], p.alpha0, f.y));
              words[n] = *reinterpret_cast<const uint32_t*>(&y);
            }
            if (row < p.m) *reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * p.n + col) = packed;
          }
      }
    }
  };

  auto epilogue_glu_silu_quant = [&](auto frag_tag) {
    constexpr int kFrags = std::decay_t<decltype(frag_tag)>::value;
    const int scale_col_blocks = (p.n / 16) / 4;
#pragma unroll
    for (int mi = 0; mi < kFrags; ++mi) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int row = row0 + L::kHalf * wm + 16 * mi + g + 8 * h;
        float v[8];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const float2 fg = __bfloat1622float2(__floats2bfloat162_rn(
              acc[mi][n][2 * h] * p.alpha0, acc[mi][n][2 * h + 1] * p.alpha0));
          const float2 fu = __bfloat1622float2(__floats2bfloat162_rn(
              acc[mi][4 + n][2 * h] * p.alpha0, acc[mi][4 + n][2 * h + 1] * p.alpha0));
          const float sg0 = (fg.x / (1.0f + __expf(-fg.x))) * fu.x;
          const float sg1 = (fg.y / (1.0f + __expf(-fg.y))) * fu.y;
          const float2 fy = __bfloat1622float2(__floats2bfloat162_rn(sg0, sg1));
          v[2 * n] = fy.x; v[2 * n + 1] = fy.y;
        }
        float mx = fabsf(v[0]);
#pragma unroll
        for (int k = 1; k < 8; ++k) mx = fmaxf(mx, fabsf(v[k]));
        const float amax = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        const __nv_fp8_e4m3 sc_fp8(fminf(448.0f, fmaxf(kFp4MinScale, amax * (1.0f / 6.0f))));
        const uint32_t qword = fp4_pack_e2m1x8_div(v, static_cast<float>(sc_fp8));
        if (row < p.m) {
          *reinterpret_cast<uint32_t*>(
              p.out + static_cast<size_t>(row) * (p.n / 2) + nt * 64 + wn * 16 + t4 * 4) = qword;
          if ((t4 & 1) == 0) {
            p.q_scale[sf_swizzled_128x4_idx(row, nt * 8 + wn * 2 + (t4 >> 1), scale_col_blocks * 4)] = sc_fp8.__x;
          }
        }
      }
    }
    if (mt == p.tiles_m - 1) {
      const int padded_rows = ((p.m + 127) / 128) * 128;
      if (p.m < padded_rows) {
        const int pad_rows = padded_rows - p.m;
        for (int idx = threadIdx.x; idx < pad_rows * 8; idx += kFp4Warps * 32) {
          const int r = p.m + (idx >> 3);
          const int b = nt * 8 + (idx & 7);
          p.q_scale[sf_swizzled_128x4_idx(r, b, scale_col_blocks * 4)] = 0u;
        }
      }
    }
  };

  using Long = std::integral_constant<int, MI>;
  using Short = std::integral_constant<int, MI - kOdd>;
  const bool short_half = kOdd && wm == 1;
  int stage_index = 0;
  uint32_t phase = 0;
#pragma unroll 1
  for (int it = 0; it < p.steps; ++it) {
    if (short_half) step(stage_index, phase, Short{});
    else step(stage_index, phase, Long{});
    if (++stage_index == kFp4Stages256) { stage_index = 0; phase ^= 1u; }
  }
  if constexpr (kEpilogue == kFp4QkvRope) {
    if (short_half) epilogue_qkv_rope(Short{});
    else epilogue_qkv_rope(Long{});
  } else if constexpr (kEpilogue == kFp4GluSiluQuant) {
    if (short_half) epilogue_glu_silu_quant(Short{});
    else epilogue_glu_silu_quant(Long{});
  } else {
    if (short_half) epilogue_act_or_quant(Short{});
    else epilogue_act_or_quant(Long{});
  }
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  if (threadIdx.x == 0) {
    pdl_trigger();
  }
}

// Offline/init packer: row-major NVFP4 W[N, K/2] + SFB[N, K/16] -> nk_tile128 or nk_tile256 or glu_nk_tile256
template <int kTileCols, int kIsGlu>
__global__ void __launch_bounds__(256) pack_nvfp4_nk_tile_kernel(
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ sfb,
    int src_sf_layout,
    uint8_t* __restrict__ packed_out,
    int N,
    int K,
    int rope_cols) {
  const int nt = static_cast<int>(blockIdx.x);
  const int ks = static_cast<int>(blockIdx.y);
  const int steps = K / kFp4BK;
  const int tid = threadIdx.x;
  const int k_half = K >> 1;
  const int num_k_blks = K >> 4;
  constexpr int kBlockBytes = (kTileCols == 128) ? kFp4WBlock128 : kFp4WBlock256;
  constexpr int kGroups = (kTileCols == 128) ? 1 : 2;
  uint8_t* blk = packed_out + (static_cast<size_t>(nt) * steps + ks) * kBlockBytes;
  const int H = N >> 1;

#pragma unroll
  for (int grp = 0; grp < kGroups; ++grp) {
    const int base_row = kIsGlu ? (grp * H + nt * 128) : (nt * kTileCols + grp * 128);
    uint8_t* w_dst = blk + grp * kFp4WBytes128;
    uint8_t* s_dst = blk + kGroups * kFp4WBytes128 + grp * kFp4WScaleBytes128;

    // 128 rows * 4 chunks of 16B = 512 uint4 stores
    for (int i = tid; i < 512; i += 256) {
      const int r = i >> 2;
      const int ch = i & 3;
      const int wn = r >> 5;
      const int nf = (r >> 3) & 3;
      const int t = (r >> 1) & 3;
      const int j = r & 1;
      const int perm_r = (!kIsGlu && base_row < rope_cols)
          ? (64 * (wn >> 1) + 32 * (nf >> 1) + 16 * (wn & 1) + 4 * t + 2 * (nf & 1) + j)
          : (32 * wn + 8 * t + 2 * nf + j);
      const int src_row = base_row + perm_r;
      const int sw_ch = ch ^ ((r >> 1) & 3);
      const uint4 v = *reinterpret_cast<const uint4*>(
          w_fp4 + static_cast<size_t>(src_row) * k_half + ks * kFp4BKBytes + ch * 16);
      *reinterpret_cast<uint4*>(w_dst + r * kFp4BKBytes + sw_ch * 16) = v;
    }

    // 256 uint32_t scale words: 2 halves * 128 (wn*32 + g*4 + nf)
    {
      const int h = tid >> 7;
      const int idx128 = tid & 127;
      const int wn = idx128 >> 5;
      const int g = (idx128 >> 2) & 7;
      const int nf = idx128 & 3;
      const int r = 32 * wn + 8 * nf + g;
      const int rn = r >> 5;
      const int rnf = (r >> 3) & 3;
      const int rt = (r >> 1) & 3;
      const int rj = r & 1;
      const int perm_r = (!kIsGlu && base_row < rope_cols)
          ? (64 * (rn >> 1) + 32 * (rnf >> 1) + 16 * (rn & 1) + 4 * rt + 2 * (rnf & 1) + rj)
          : (32 * rn + 8 * rt + 2 * rnf + rj);
      const int src_row = base_row + perm_r;
      const int kb_base = ks * 8 + h * 4;
      uint8_t s4[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int kb = kb_base + q;
        const int64_t idx = (src_sf_layout == LASER_SF_SWIZZLED_128X4)
            ? sf_swizzled_128x4_idx(src_row, kb, num_k_blks)
            : (static_cast<int64_t>(src_row) * num_k_blks + kb);
        s4[q] = sfb[idx];
      }
      const uint32_t packed4 =
          static_cast<uint32_t>(s4[0]) | (static_cast<uint32_t>(s4[1]) << 8) |
          (static_cast<uint32_t>(s4[2]) << 16) | (static_cast<uint32_t>(s4[3]) << 24);
      *reinterpret_cast<uint32_t*>(s_dst + h * 512 + idx128 * 4) = packed4;
    }
  }
}

inline int pick_fp4_rows16_128(int64_t m, int64_t n_tiles, int sms) {
  int best = 0;
  for (int r = 1; r <= kFp4MaxRows128; ++r) {
    const int64_t tiles = ((m + 16 * r - 1) / (16 * r)) * n_tiles;
    if (tiles > sms) continue;
    if (best == 0) best = r;
    if (m <= 192) {
      if (tiles * 100 >= static_cast<int64_t>(sms) * 75) return r;
      return best;
    }
    const int share = (r <= 3) ? 48 : ((r == 4) ? 62 : ((r <= 6) ? 76 : 100));
    if (tiles * 100 <= static_cast<int64_t>(sms) * share) return r;
  }
  return best;
}

inline int pick_fp4_rows16_256(int64_t m, int64_t n_tiles, int sms) {
  if (m <= 192) {
    if (n_tiles <= sms / 2) {
      int best = 0;
      for (int r = 4; r <= 6; ++r) {
        const int64_t tiles = ((m + 16 * r - 1) / (16 * r)) * n_tiles;
        if (tiles <= sms) best = r;
      }
      if (best != 0) return best;
    }
    if (n_tiles <= sms) return 4;
  }
  int best = 0;
  for (int r = 1; r <= kFp4MaxRows256; ++r) {
    const int64_t tiles = ((m + 16 * r - 1) / (16 * r)) * n_tiles;
    if (tiles > sms) continue;
    if (best == 0) best = r;
    const int share = (r <= 3) ? 48 : ((r == 4) ? 62 : ((r <= 6) ? 76 : 100));
    if (tiles * 100 <= static_cast<int64_t>(sms) * share) return r;
  }
  return best;
}

template <int kRows16 = 1>
cudaError_t launch_fp4_128(
    int rows16, const CUtensorMap& map_a, const Fp4TileParams& p,
    int grid, int device, int enable_pdl, cudaStream_t stream) {
  if (rows16 != kRows16) {
    if constexpr (kRows16 < kFp4MaxRows128) {
      return launch_fp4_128<kRows16 + 1>(rows16, map_a, p, grid, device, enable_pdl, stream);
    }
    return cudaErrorInvalidValue;
  }
  constexpr int MI = (kRows16 + 1) / 2;
  constexpr int kOdd = kRows16 % 2;
  using L = Fp4Layout128<MI, kOdd>;
  static bool attr[64] = {};
  const int dev_i = (device >= 0 && device < 64) ? device : 0;
  if (!attr[dev_i]) {
    cudaFuncSetAttribute(tile_nvfp4_128_kernel<MI, kOdd>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, L::kSmemBytes);
    attr[dev_i] = true;
  }
  return laser_hal::launch_with_pdl(
      tile_nvfp4_128_kernel<MI, kOdd>, dim3(grid), dim3(kFp4LoaderThreads),
      L::kSmemBytes, stream, enable_pdl, map_a, p);
}

template <int kEpi, int kRows16 = 1>
cudaError_t launch_fp4_256(
    int rows16, const CUtensorMap& map_a, const Fp4TileParams& p,
    int grid, int device, int enable_pdl, cudaStream_t stream) {
  if (rows16 != kRows16) {
    if constexpr (kRows16 < kFp4MaxRows256) {
      return launch_fp4_256<kEpi, kRows16 + 1>(rows16, map_a, p, grid, device, enable_pdl, stream);
    }
    return cudaErrorInvalidValue;
  }
  constexpr int MI = (kRows16 + 1) / 2;
  constexpr int kOdd = kRows16 % 2;
  using L = Fp4Layout256<MI, kOdd>;
  static bool attr[64] = {};
  const int dev_i = (device >= 0 && device < 64) ? device : 0;
  if (!attr[dev_i]) {
    cudaFuncSetAttribute(tile_nvfp4_256_kernel<MI, kOdd, kEpi>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, L::kSmemBytes);
    attr[dev_i] = true;
  }
  return laser_hal::launch_with_pdl(
      tile_nvfp4_256_kernel<MI, kOdd, kEpi>, dim3(grid), dim3(kFp4LoaderThreads),
      L::kSmemBytes, stream, enable_pdl, map_a, p);
}

// ============================================================================
// 4. Warp-Specialized TMA+MMA INT8 1x32 Block-Scaled W8A16 Engine (M >= 65)
// ============================================================================

struct Int8B32TmaParams {
  const __nv_bfloat16* bias;
  const __nv_bfloat16* residual;
  __nv_bfloat16* out;
  float alpha;
  int M;
  int N;
  int K;
  int tiles_m;
  int epilogue;
};

template <int kBM, int kBN, int kStages, bool kSfE8M0>
struct Int8TmaLayout {
  static constexpr int kBK = 64;
  static constexpr int kABytes = kBM * kBK * 2;
  static constexpr int kWBytes = kBN * kBK;
  static constexpr int kSfStep = kSfE8M0 ? 8 : 4;
  static constexpr int kSfBytes = kBN * 16;
  static constexpr int kStageBytes = (kABytes + kWBytes + 1023) & ~1023;
  static constexpr int kOffSf = kStages * kStageBytes;
  static constexpr int kOffBars = (kOffSf + 2 * kSfBytes + 1023) & ~1023;
  static constexpr int kSmemBytes = kOffBars + 1024;
  static constexpr int kWarpsM = 2;
  static constexpr int kWarpsN = kBN / 32;
  static constexpr int kMmaWarps = kWarpsM * kWarpsN;
  static constexpr int kThreads = (kMmaWarps + 1) * 32;
  static constexpr int kMT = kBM / (kWarpsM * 16);
  static constexpr int kNT = 4;
};

__device__ __forceinline__ uint16_t load_s16(uint32_t addr) {
  uint16_t v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(addr));
  return v;
}

__device__ __forceinline__ __nv_bfloat162 u32_to_bf2(uint32_t v) {
  return *reinterpret_cast<const __nv_bfloat162*>(&v);
}

__device__ __forceinline__ float int8_tma_apply_epi(float v, int epi) {
  if (epi == LASER_EPILOGUE_GELU) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kGeluCoeff = 0.044715f;
    float th;
    asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(kSqrt2OverPi * (v + kGeluCoeff * v * v * v)));
    return 0.5f * v * (1.0f + th);
  }
  if (epi == LASER_EPILOGUE_SILU) {
    return __fdividef(v, 1.0f + __expf(-v));
  }
  return v;
}

template <int kBM, int kBN, int kStages, bool kSfE8M0>
__global__ void __launch_bounds__(Int8TmaLayout<kBM, kBN, kStages, kSfE8M0>::kThreads, 1)
w8a16_int8_b32_tma_kernel(
    const __grid_constant__ CUtensorMap map_a,
    const __grid_constant__ CUtensorMap map_w,
    const __grid_constant__ CUtensorMap map_sf,
    const Int8B32TmaParams p) {
  using L = Int8TmaLayout<kBM, kBN, kStages, kSfE8M0>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t base_smem = su32(smem_raw);
  const uint32_t full = base_smem + L::kOffBars;
  const uint32_t empty = full + 8 * kStages;
  const uint32_t sf_smem_base = base_smem + L::kOffSf;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = static_cast<int>(blockIdx.x);
  const int tn = tile / p.tiles_m;
  const int mt = tile - tn * p.tiles_m;
  const int m0 = mt * kBM;
  const int n0 = tn * kBN;

  if (threadIdx.x == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&map_a));
    asm volatile("prefetch.tensormap [%0];" ::"l"(&map_w));
    asm volatile("prefetch.tensormap [%0];" ::"l"(&map_sf));
    for (int s = 0; s < kStages; ++s) {
      mbar_init(full + 8 * s, 1);
      mbar_init(empty + 8 * s, L::kMmaWarps);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  pdl_wait();

  const int kch = p.K >> 6;
  if (warp == L::kMmaWarps) {
    if (lane != 0) return;
#pragma unroll 1
    for (int c = 0; c < kch; ++c) {
      const int s = c % kStages;
      if (c >= kStages) {
        mbar_wait_parity(empty + 8 * s, ((c / kStages) - 1) & 1);
      }
      const uint32_t bar = full + 8 * s;
      const bool load_sf = ((c & (L::kSfStep - 1)) == 0);
      const uint32_t tx_bytes = L::kABytes + L::kWBytes + (load_sf ? L::kSfBytes : 0);
      mbar_expect_tx(bar, tx_bytes);
      uint8_t* stage_ptr = smem_raw + static_cast<size_t>(s) * L::kStageBytes;
      tma_load_2d(stage_ptr, &map_a, bar, c * 64, m0);
      tma_load_2d(stage_ptr + L::kABytes, &map_w, bar, c * 64, n0);
      if (load_sf) {
        const int sf_buf = (c / L::kSfStep) & 1;
        tma_load_2d(smem_raw + L::kOffSf + sf_buf * L::kSfBytes, &map_sf, bar, c << 1, n0);
      }
    }
    return;
  }

  const int wm = warp / L::kWarpsN;
  const int wn = warp % L::kWarpsN;
  const int t4 = lane & 3;
  const int g = lane >> 2;
  const int rowA_base = wm * (L::kMT * 16) + (lane & 15);

  uint32_t xa[L::kMT][4];
#pragma unroll
  for (int mi = 0; mi < L::kMT; ++mi) {
    const int r = rowA_base + mi * 16;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      xa[mi][kk] = static_cast<uint32_t>(r * 128 + (((kk * 2 + (lane >> 4)) ^ (r & 7)) << 4));
    }
  }
  uint32_t xb[L::kNT][4];
#pragma unroll
  for (int nt = 0; nt < L::kNT; ++nt) {
    const int r = wn * 32 + nt * 8 + g;
    const uint32_t swz = (r >> 1) & 3;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      xb[nt][kk] = static_cast<uint32_t>(L::kABytes + r * 64 + ((kk ^ swz) << 4) + t4 * 2);
    }
  }
  const uint32_t sf_row_base = static_cast<uint32_t>((wn * 32 + g) * 16);

  float acc[L::kMT][L::kNT][4];
#pragma unroll
  for (int mi = 0; mi < L::kMT; ++mi)
#pragma unroll
    for (int nt = 0; nt < L::kNT; ++nt)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[mi][nt][i] = 0.0f;

#pragma unroll 1
  for (int c = 0; c < kch; ++c) {
    const int s = c % kStages;
    const uint32_t phase = static_cast<uint32_t>(c / kStages) & 1u;
    const uint32_t stage = base_smem + static_cast<uint32_t>(s) * L::kStageBytes;
    const uint32_t sf_base = sf_smem_base + static_cast<uint32_t>((c / L::kSfStep) & 1) * L::kSfBytes;
    const int sf_in_buf = c & (L::kSfStep - 1);

    mbar_wait_parity(full + 8 * s, phase);

    __nv_bfloat162 sc0[L::kNT], sc1[L::kNT];
#pragma unroll
    for (int nt = 0; nt < L::kNT; ++nt) {
      if constexpr (kSfE8M0) {
        const uint16_t raw = load_s16(sf_base + sf_row_base + static_cast<uint32_t>(nt * 128 + sf_in_buf * 2));
        const uint32_t e0 = raw & 0xFFu;
        const uint32_t e1 = raw >> 8;
        const uint32_t h0 = (e0 == 0u) ? 0x0040u : (e0 << 7);
        const uint32_t h1 = (e1 == 0u) ? 0x0040u : (e1 << 7);
        sc0[nt] = u32_to_bf2(h0 | (h0 << 16));
        sc1[nt] = u32_to_bf2(h1 | (h1 << 16));
      } else {
        const uint32_t raw = load_s32(sf_base + sf_row_base + static_cast<uint32_t>(nt * 128 + sf_in_buf * 4));
        sc0[nt] = u32_to_bf2(__byte_perm(raw, raw, 0x1010u));
        sc1[nt] = u32_to_bf2(__byte_perm(raw, raw, 0x3232u));
      }
    }

#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t af[L::kMT][4];
#pragma unroll
      for (int mi = 0; mi < L::kMT; ++mi) {
        ldsm_x4(stage + xa[mi][kk], af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
      }
      uint32_t bf[L::kNT][2];
#pragma unroll
      for (int nt = 0; nt < L::kNT; ++nt) {
        const uint16_t w0 = load_s16(stage + xb[nt][kk]);
        const uint16_t w1 = load_s16(stage + xb[nt][kk] + 8);
        const uint32_t packed = static_cast<uint32_t>(w0) | (static_cast<uint32_t>(w1) << 16);
        const uint32_t p0 = __byte_perm(packed, 0x4300u, 0x5150u);
        const uint32_t p1 = __byte_perm(packed, 0x4300u, 0x5352u);
        const __nv_bfloat162 sc = (kk < 2) ? sc0[nt] : sc1[nt];
        const __nv_bfloat162 d0 = __hmul2(
            __hsub2(u32_to_bf2(p0 & 0xFF7FFF7Fu), u32_to_bf2(p0 & 0xFF80FF80u)), sc);
        const __nv_bfloat162 d1 = __hmul2(
            __hsub2(u32_to_bf2(p1 & 0xFF7FFF7Fu), u32_to_bf2(p1 & 0xFF80FF80u)), sc);
        bf[nt][0] = *reinterpret_cast<const uint32_t*>(&d0);
        bf[nt][1] = *reinterpret_cast<const uint32_t*>(&d1);
      }
      if (kk == 3) {
        __syncwarp();
        arrive_elect(empty + 8 * s);
      }
#pragma unroll
      for (int mi = 0; mi < L::kMT; ++mi) {
#pragma unroll
        for (int nt = 0; nt < L::kNT; ++nt) {
          mma16816(acc[mi][nt], af[mi], bf[nt]);
        }
      }
    }
  }

  float b0[L::kNT], b1[L::kNT];
#pragma unroll
  for (int nt = 0; nt < L::kNT; ++nt) {
    const int col = n0 + wn * 32 + nt * 8 + t4 * 2;
    if (p.bias != nullptr) {
      const float2 bv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p.bias + col));
      b0[nt] = bv.x;
      b1[nt] = bv.y;
    } else {
      b0[nt] = 0.0f;
      b1[nt] = 0.0f;
    }
  }

  const bool do_epi = (p.epilogue != LASER_EPILOGUE_NONE && p.epilogue != LASER_EPILOGUE_RESIDUAL_ADD);
#pragma unroll
  for (int mi = 0; mi < L::kMT; ++mi) {
    const int r0 = m0 + wm * (L::kMT * 16) + mi * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < L::kNT; ++nt) {
      const int col = n0 + wn * 32 + nt * 8 + t4 * 2;
      if (r0 < p.M) {
        const size_t off0 = static_cast<size_t>(r0) * p.N + col;
        float v0 = acc[mi][nt][0] * p.alpha + b0[nt];
        float v1 = acc[mi][nt][1] * p.alpha + b1[nt];
        if (p.residual != nullptr) {
          const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p.residual + off0));
          v0 += rv.x;
          v1 += rv.y;
        }
        if (do_epi) {
          v0 = int8_tma_apply_epi(v0, p.epilogue);
          v1 = int8_tma_apply_epi(v1, p.epilogue);
        }
        *reinterpret_cast<__nv_bfloat162*>(p.out + off0) = __floats2bfloat162_rn(v0, v1);
      }
      if (r1 < p.M) {
        const size_t off1 = static_cast<size_t>(r1) * p.N + col;
        float v2 = acc[mi][nt][2] * p.alpha + b0[nt];
        float v3 = acc[mi][nt][3] * p.alpha + b1[nt];
        if (p.residual != nullptr) {
          const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p.residual + off1));
          v2 += rv.x;
          v3 += rv.y;
        }
        if (do_epi) {
          v2 = int8_tma_apply_epi(v2, p.epilogue);
          v3 = int8_tma_apply_epi(v3, p.epilogue);
        }
        *reinterpret_cast<__nv_bfloat162*>(p.out + off1) = __floats2bfloat162_rn(v2, v3);
      }
    }
  }

  asm volatile("bar.sync 1, %0;\n" :: "n"(L::kMmaWarps * 32) : "memory");
  if (threadIdx.x == 0) {
    pdl_trigger();
  }
}

template <int kBM, int kBN, int kStages, bool kSfE8M0>
cudaError_t launch_int8_b32_tma_cfg(
    const CUtensorMap& map_a, const CUtensorMap& map_w, const CUtensorMap& map_sf,
    const Int8B32TmaParams& p, int grid, int device, int enable_pdl, cudaStream_t stream) {
  using L = Int8TmaLayout<kBM, kBN, kStages, kSfE8M0>;
  static bool attr[64] = {};
  const int dev_i = (device >= 0 && device < 64) ? device : 0;
  if (!attr[dev_i]) {
    cudaFuncSetAttribute(
        w8a16_int8_b32_tma_kernel<kBM, kBN, kStages, kSfE8M0>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, L::kSmemBytes);
    attr[dev_i] = true;
  }
  return laser_hal::launch_with_pdl(
      w8a16_int8_b32_tma_kernel<kBM, kBN, kStages, kSfE8M0>,
      dim3(grid), dim3(L::kThreads), L::kSmemBytes, stream, enable_pdl,
      map_a, map_w, map_sf, p);
}

}  // namespace
}  // namespace curated_tma
}  // namespace laser_hal

extern "C" {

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
    void* stream) {
  using namespace laser_hal::curated_tma;
  if (!a_bf16 || !w_2n_k_bf16 || !out_bf16 || M < 1 || H_out < 1 || K < 1) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (epilogue != LASER_EPILOGUE_SWIGLU && epilogue != LASER_EPILOGUE_GEGLU) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const int is_geglu = (epilogue == LASER_EPILOGUE_GEGLU) ? 1 : 0;
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  auto fn = get_tma_encode_fn();
  const bool ptrs_ok =
      ((reinterpret_cast<uintptr_t>(a_bf16) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(w_2n_k_bf16) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);

  if (fn != nullptr && ptrs_ok && (H_out % kGluBNO) == 0 && (K % 32) == 0 && ensure_tma_ws(st)) {
    const int sms = tma_ws().sm_count;
    auto launch_glu_cfg = [&](auto bm_c, auto bk_c, auto st_c) -> int {
      constexpr int kBM = decltype(bm_c)::value;
      constexpr int kBK = decltype(bk_c)::value;
      constexpr int kStages = decltype(st_c)::value;
      constexpr int kWTM = kBM / kGluWM;
      constexpr int kMI = kWTM / 16;
      constexpr size_t kPartBytes = static_cast<size_t>(kGluMmaWarps) * (kMI * kGluNI) * 32 * 16;
      if ((K % kBK) != 0) return -1;
      const int kt = static_cast<int>(K / kBK);
      const int tiles_m = static_cast<int>((M + kBM - 1) / kBM);
      const int tiles = tiles_m * static_cast<int>(H_out / kGluBNO);
      const int R = std::max(0, tiles / sms - 1);
      const int tail0 = R * sms;
      const int T = (tiles - tail0) * kt;
      const int ntail = std::max(tiles - tail0, 1);
      const size_t need_ws = static_cast<size_t>(2) * ntail * kPartBytes;
      const size_t need_fl = static_cast<size_t>(ntail) * kGluMmaWarps * 4;
      if (T <= 0 || (T / sms) < kt || need_ws > kStreamkGluWsBytes || need_fl > kStreamkGluFlagsBytes) {
        return -1;
      }
      GluStreamkParams p{};
      p.part = static_cast<float4*>(tma_ws().glu_ws);
      p.flags = static_cast<int*>(tma_ws().glu_flags);
      p.bias = static_cast<const __nv_bfloat16*>(bias_2n_bf16);
      p.M = static_cast<int>(M);
      p.F = static_cast<int>(H_out);
      p.K = static_cast<int>(K);
      p.tiles_m = tiles_m;
      p.tiles = tiles;
      p.kt = kt;
      p.G = sms;
      p.R = R;
      p.tail0 = tail0;
      p.T = T;
      p.ntail = ntail;
      p.is_geglu = is_geglu;
      constexpr CUtensorMapSwizzle kSwz = (kBK == 64) ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
      const CUtensorMap mA = encode_2d_map(
          fn, a_bf16, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, static_cast<uint64_t>(M), static_cast<uint64_t>(K),
          kBK, kBM, kSwz, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
      const CUtensorMap mB = encode_2d_map(
          fn, w_2n_k_bf16, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, static_cast<uint64_t>(2 * H_out), static_cast<uint64_t>(K),
          kBK, kGluBNO, kSwz, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
      const CUtensorMap mD = encode_2d_map(
          fn, out_bf16, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, static_cast<uint64_t>(M), static_cast<uint64_t>(H_out),
          16, kWTM, CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
      const int smem = static_cast<int>(sizeof(GluSmem<kBM, kBK, kStages>)) + 1024;
      cudaFuncSetAttribute(tma_streamk_glu_kernel<kBM, kBK, kStages>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      return static_cast<int>(laser_hal::launch_with_pdl(
          tma_streamk_glu_kernel<kBM, kBK, kStages>, dim3(sms), dim3(kGluThreads), smem, st, enable_pdl,
          mA, mB, mD, p));
    };
    int rc = -1;
    if (M <= 128 && (K % 64) == 0) {
      rc = launch_glu_cfg(std::integral_constant<int, 128>{}, std::integral_constant<int, 64>{}, std::integral_constant<int, 2>{});
    } else if ((K % 64) == 0 && (H_out * K * 4ULL) <= 32ULL * 1024ULL * 1024ULL && ((M + 159) / 160) > 1) {
      rc = launch_glu_cfg(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{}, std::integral_constant<int, 3>{});
    } else if ((K % 64) == 0) {
      rc = launch_glu_cfg(std::integral_constant<int, 160>{}, std::integral_constant<int, 64>{}, std::integral_constant<int, 2>{});
    }
    if (rc < 0) {
      rc = launch_glu_cfg(std::integral_constant<int, 160>{}, std::integral_constant<int, 32>{}, std::integral_constant<int, 4>{});
    }
    if (rc >= 0) return rc;
  }

  // Fallback for aligned [2*H, K] BF16 mid-M when tiles < sm_count
  if (ptrs_ok && (H_out % 32) == 0 && (K % 32) == 0) {
    const dim3 grid(static_cast<unsigned>((H_out + 31) / 32), static_cast<unsigned>((M + 63) / 64));
    return static_cast<int>(laser_hal::launch_with_pdl(
        gateup_glu_bf16_midm_kernel, grid, dim3(128), 0, st, enable_pdl,
        static_cast<const __nv_bfloat16*>(a_bf16),
        static_cast<const __nv_bfloat16*>(w_2n_k_bf16),
        static_cast<const __nv_bfloat16*>(bias_2n_bf16),
        static_cast<__nv_bfloat16*>(out_bf16),
        static_cast<int>(M), static_cast<int>(H_out), static_cast<int>(K), is_geglu));
  }
  return static_cast<int>(cudaErrorInvalidValue);
}

int laser_pack_mxfp8_nk_tile256_sm120(
    const void* w_fp8,
    const void* sfb,
    int src_sf_layout,
    void* packed_out,
    int64_t N,
    int64_t K,
    int rope_cols,
    void* stream) {
  using namespace laser_hal::curated_tma;
  if (!w_fp8 || !sfb || !packed_out || N < 256 || K < 128 || (N % 256) != 0 || (K % 128) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const dim3 grid(static_cast<unsigned>(N / kMxBN), static_cast<unsigned>(K / kMxBK));
  pack_mxfp8_nk_tile256_kernel<<<grid, dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint8_t*>(w_fp8),
      static_cast<const uint8_t*>(sfb),
      src_sf_layout,
      static_cast<uint8_t*>(packed_out),
      static_cast<int>(N), static_cast<int>(K), rope_cols);
  return static_cast<int>(cudaGetLastError());
}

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
    void* stream) {
  using namespace laser_hal::curated_tma;
  if (!a_fp8 || !sfa_swizzled || !w_packed_nk256 || !out_ptr || M < 1 || N < 128 || K < 128) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (sf_layout != LASER_SF_NK_TILE256 || (N % 128) != 0 || (K % 128) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  auto fn = get_tma_encode_fn();
  if (fn == nullptr) return static_cast<int>(cudaErrorNotSupported);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  ensure_tma_ws(st);
  const int sms = tma_ws().sm_count;
  int dev = 0;
  cudaGetDevice(&dev);

  const bool is_gelu_q = (epilogue == LASER_EPILOGUE_GELU && quantize_out == LASER_PRECISION_MXFP8);
  const bool is_qkv_rope = (rope_pairs4 != nullptr && rope_cols > 0);
  const bool can_tile_256 = (is_gelu_q || is_qkv_rope) && ((N % 256) == 0) && (K <= 1024);

  if (can_tile_256) {
    int rows16 = 0;
    for (int r = 1; r <= kMxMaxRows16; ++r) {
      if (((M + 16 * r - 1) / (16 * r)) * (N / kMxBN) <= sms) {
        rows16 = r;
        break;
      }
    }
    if (rows16 > 0) {
      const int bm = rows16 * 16;
      const int tiles_m = static_cast<int>((M + bm - 1) / bm);
      const int grid = tiles_m * static_cast<int>(N / kMxBN);
      const CUtensorMap map_a = encode_2d_map(
          fn, a_fp8, CU_TENSOR_MAP_DATA_TYPE_UINT8, static_cast<uint64_t>(M), static_cast<uint64_t>(K),
          kMxBK, static_cast<uint32_t>(bm), CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
      MxTileParams p{};
      p.a_scale = static_cast<const uint8_t*>(sfa_swizzled);
      p.w = static_cast<const uint8_t*>(w_packed_nk256);
      p.bias = static_cast<const __nv_bfloat16*>(bias_bf16);
      p.residual = static_cast<const __nv_bfloat16*>(residual_bf16);
      p.out = static_cast<uint8_t*>(out_ptr);
      p.q_scale = static_cast<uint32_t*>(out_scale);
      p.rope = reinterpret_cast<const float4*>(rope_pairs4);
      p.m = static_cast<int>(M);
      p.n = static_cast<int>(N);
      p.tiles_m = tiles_m;
      p.row_blocks = static_cast<int>((M + 127) >> 7);
      p.steps = static_cast<int>(K / kMxBK);
      p.rope_cols = rope_cols;
      return static_cast<int>(launch_mx_tile_epi(
          rows16, is_gelu_q ? kMxGeluQuant128 : kMxQkvRope, map_a, p, grid, dev, enable_pdl, st));
    }
  }

  // Residual / plain BF16 output on 128-column tiles (any K % 128 == 0, N % 128 == 0)
  if ((N % 256) == 0 && quantize_out == 0 &&
      (epilogue == LASER_EPILOGUE_NONE || epilogue == LASER_EPILOGUE_RESIDUAL_ADD)) {
    int rows16 = 0;
    int fits = 0;
    for (int r = 1; r <= kMxMaxRows16; ++r) {
      const int64_t tiles = ((M + 16 * r - 1) / (16 * r)) * (N / 128);
      if (tiles > sms) continue;
      if (fits == 0) fits = r;
      const int share = (r <= 3) ? 48 : ((r == 4) ? 62 : ((r <= 6) ? 76 : 100));
      if (tiles * 100 <= static_cast<int64_t>(sms) * share) {
        rows16 = r;
        break;
      }
    }
    if (rows16 == 0) rows16 = fits;
    if (rows16 > 0) {
      const int bm = rows16 * 16;
      const int tiles_m = static_cast<int>((M + bm - 1) / bm);
      const int grid = tiles_m * static_cast<int>(N / 128);
      const CUtensorMap map_a = encode_2d_map(
          fn, a_fp8, CU_TENSOR_MAP_DATA_TYPE_UINT8, static_cast<uint64_t>(M), static_cast<uint64_t>(K),
          kMxBK, static_cast<uint32_t>(bm), CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
      MxTileParams p{};
      p.a_scale = static_cast<const uint8_t*>(sfa_swizzled);
      p.w = static_cast<const uint8_t*>(w_packed_nk256);
      p.bias = static_cast<const __nv_bfloat16*>(bias_bf16);
      p.residual = static_cast<const __nv_bfloat16*>(residual_bf16);
      p.out = static_cast<uint8_t*>(out_ptr);
      p.m = static_cast<int>(M);
      p.n = static_cast<int>(N);
      p.tiles_m = tiles_m;
      p.row_blocks = static_cast<int>((M + 127) >> 7);
      p.steps = static_cast<int>(K / kMxBK);
      return static_cast<int>(launch_mx_residual(
          rows16, map_a, p, grid, dev, enable_pdl, st));
    }
  }
  return static_cast<int>(cudaErrorInvalidValue);
}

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
    void* stream) {
  using namespace laser_hal::curated_tma;
  if (!w_fp4 || !sfb || !packed_out || N < 128 || K < 128 || (K % kFp4BK) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (is_glu != 0) {
    const int64_t H = N >> 1;
    if ((N & 1) != 0 || H < 128 || (H % 128) != 0) {
      return static_cast<int>(cudaErrorInvalidValue);
    }
    const dim3 grid(static_cast<unsigned>(H / 128), static_cast<unsigned>(K / kFp4BK));
    pack_nvfp4_nk_tile_kernel<256, 1><<<grid, dim3(256), 0, st>>>(
        static_cast<const uint8_t*>(w_fp4), static_cast<const uint8_t*>(sfb),
        src_sf_layout, static_cast<uint8_t*>(packed_out),
        static_cast<int>(N), static_cast<int>(K), 0);
    return static_cast<int>(cudaGetLastError());
  }
  if (tile_cols == 256) {
    if ((N % 256) != 0) return static_cast<int>(cudaErrorInvalidValue);
    const dim3 grid(static_cast<unsigned>(N / 256), static_cast<unsigned>(K / kFp4BK));
    pack_nvfp4_nk_tile_kernel<256, 0><<<grid, dim3(256), 0, st>>>(
        static_cast<const uint8_t*>(w_fp4), static_cast<const uint8_t*>(sfb),
        src_sf_layout, static_cast<uint8_t*>(packed_out),
        static_cast<int>(N), static_cast<int>(K), rope_cols);
    return static_cast<int>(cudaGetLastError());
  }
  if (tile_cols == 128 || tile_cols == 0) {
    if ((N % 128) != 0) return static_cast<int>(cudaErrorInvalidValue);
    const dim3 grid(static_cast<unsigned>(N / 128), static_cast<unsigned>(K / kFp4BK));
    pack_nvfp4_nk_tile_kernel<128, 0><<<grid, dim3(256), 0, st>>>(
        static_cast<const uint8_t*>(w_fp4), static_cast<const uint8_t*>(sfb),
        src_sf_layout, static_cast<uint8_t*>(packed_out),
        static_cast<int>(N), static_cast<int>(K), rope_cols);
    return static_cast<int>(cudaGetLastError());
  }
  return static_cast<int>(cudaErrorInvalidValue);
}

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
    void* stream) {
  using namespace laser_hal::curated_tma;
  if (!a_fp4 || !sfa_swizzled || !w_packed_nk || !out_ptr || M < 1 || N < 128 || K < 128 ||
      (K % kFp4BK) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if ((reinterpret_cast<uintptr_t>(a_fp4) & 15) != 0 ||
      (reinterpret_cast<uintptr_t>(sfa_swizzled) & 15) != 0 ||
      (reinterpret_cast<uintptr_t>(w_packed_nk) & 15) != 0 ||
      (bias_bf16 != nullptr && (reinterpret_cast<uintptr_t>(bias_bf16) & 15) != 0)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  auto fn = get_tma_encode_fn();
  if (fn == nullptr) return static_cast<int>(cudaErrorNotSupported);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  ensure_tma_ws(st);
  const int sms = tma_ws().sm_count;
  int dev = 0;
  cudaGetDevice(&dev);

  const bool is_glu = (epilogue == LASER_EPILOGUE_SWIGLU);
  const bool quant_nv = (quantize_out == LASER_PRECISION_NVFP4);
  const int eff_tile =
      (tile_cols == 128 || tile_cols == 256)
          ? tile_cols
          : ((sf_layout == LASER_SF_NK_TILE128) ? 128 : 256);

  const float a0 = (alpha0 != 0.0f) ? alpha0 : 1.0f;
  const float a1 = (alpha1 != 0.0f) ? alpha1 : a0;
  const float a2 = (alpha2 != 0.0f) ? alpha2 : a0;

  // 256-column engine: kPlain, kGeluTanh/kGelu, kGelu*Quant, kQkvRope, kGluSiluQuant
  const int64_t n_out = is_glu ? (N >> 1) : N;
  const int64_t w_n = is_glu ? N : n_out;
  if (eff_tile == 256 && (w_n % 256) == 0 && epilogue != LASER_EPILOGUE_RESIDUAL_ADD &&
      residual_bf16 == nullptr) {
    int epi256 = -1;
    if (is_glu && quant_nv) epi256 = kFp4GluSiluQuant;
    else if (rope_pairs4 != nullptr && rope_cols > 0 && (rope_cols % 128) == 0 && !quant_nv) epi256 = kFp4QkvRope;
    else if (epilogue == LASER_EPILOGUE_GELU && quant_nv) epi256 = gelu_erf ? kFp4GeluQuant : kFp4GeluTanhQuant;
    else if (epilogue == LASER_EPILOGUE_GELU && !quant_nv) epi256 = gelu_erf ? kFp4Gelu : kFp4GeluTanh;
    else if (epilogue == LASER_EPILOGUE_NONE && !quant_nv) epi256 = kFp4Plain;

    if (epi256 >= 0) {
      if (quant_nv && (!out_scale || (reinterpret_cast<uintptr_t>(out_ptr) & 3) != 0)) {
        return static_cast<int>(cudaErrorInvalidValue);
      }
      if (!quant_nv && (reinterpret_cast<uintptr_t>(out_ptr) & 15) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
      }
      const int64_t grid_n = w_n / kFp4BN256;
      const int rows16 = pick_fp4_rows16_256(M, grid_n, sms);
      if (rows16 > 0) {
        const int bm = rows16 * 16;
        const int tiles_m = static_cast<int>((M + bm - 1) / bm);
        const int grid = tiles_m * static_cast<int>(grid_n);
        const CUtensorMap map_a = encode_2d_map(
            fn, a_fp4, CU_TENSOR_MAP_DATA_TYPE_UINT8, static_cast<uint64_t>(M),
            static_cast<uint64_t>(K >> 1), kFp4BKBytes, static_cast<uint32_t>(bm),
            CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
        Fp4TileParams p{};
        p.a_scale = static_cast<const uint8_t*>(sfa_swizzled);
        p.w = static_cast<const uint8_t*>(w_packed_nk);
        p.bias = static_cast<const __nv_bfloat16*>(bias_bf16);
        p.out = static_cast<uint8_t*>(out_ptr);
        p.q_scale = static_cast<uint8_t*>(out_scale);
        p.rope = reinterpret_cast<const float4*>(rope_pairs4);
        p.alpha0 = a0;
        p.m = static_cast<int>(M);
        p.n = static_cast<int>(n_out);
        p.tiles_m = tiles_m;
        p.row_blocks = static_cast<int>((M + 127) >> 7);
        p.steps = static_cast<int>(K / kFp4BK);
        p.rope_cols = rope_cols;
        switch (epi256) {
          case kFp4Plain:        return static_cast<int>(launch_fp4_256<kFp4Plain>(rows16, map_a, p, grid, dev, enable_pdl, st));
          case kFp4GeluTanh:     return static_cast<int>(launch_fp4_256<kFp4GeluTanh>(rows16, map_a, p, grid, dev, enable_pdl, st));
          case kFp4GeluTanhQuant:return static_cast<int>(launch_fp4_256<kFp4GeluTanhQuant>(rows16, map_a, p, grid, dev, enable_pdl, st));
          case kFp4Gelu:         return static_cast<int>(launch_fp4_256<kFp4Gelu>(rows16, map_a, p, grid, dev, enable_pdl, st));
          case kFp4GeluQuant:    return static_cast<int>(launch_fp4_256<kFp4GeluQuant>(rows16, map_a, p, grid, dev, enable_pdl, st));
          case kFp4QkvRope:      return static_cast<int>(launch_fp4_256<kFp4QkvRope>(rows16, map_a, p, grid, dev, enable_pdl, st));
          case kFp4GluSiluQuant: return static_cast<int>(launch_fp4_256<kFp4GluSiluQuant>(rows16, map_a, p, grid, dev, enable_pdl, st));
          default: break;
        }
      }
    }
  }

  // 128-column engine: BF16 output (+ bias + optional residual + optional 3-segment alpha for QKV)
  if ((eff_tile == 128 || sf_layout == LASER_SF_NK_TILE128) && !quant_nv && !is_glu &&
      (N % 128) == 0 && (epilogue == LASER_EPILOGUE_NONE || epilogue == LASER_EPILOGUE_RESIDUAL_ADD) &&
      (reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0 &&
      (residual_bf16 == nullptr || (reinterpret_cast<uintptr_t>(residual_bf16) & 15) == 0)) {
    const int64_t grid_n = N / kFp4BN128;
    const int rows16 = pick_fp4_rows16_128(M, grid_n, sms);
    if (rows16 > 0) {
      const int bm = rows16 * 16;
      const int tiles_m = static_cast<int>((M + bm - 1) / bm);
      const int grid = tiles_m * static_cast<int>(grid_n);
      const CUtensorMap map_a = encode_2d_map(
          fn, a_fp4, CU_TENSOR_MAP_DATA_TYPE_UINT8, static_cast<uint64_t>(M),
          static_cast<uint64_t>(K >> 1), kFp4BKBytes, static_cast<uint32_t>(bm),
          CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
      Fp4TileParams p{};
      p.a_scale = static_cast<const uint8_t*>(sfa_swizzled);
      p.w = static_cast<const uint8_t*>(w_packed_nk);
      p.bias = static_cast<const __nv_bfloat16*>(bias_bf16);
      p.residual = static_cast<const __nv_bfloat16*>(residual_bf16);
      p.out = static_cast<uint8_t*>(out_ptr);
      p.alpha0 = a0;
      p.alpha1 = a1;
      p.alpha2 = a2;
      p.n0 = (n0 > 0) ? n0 : static_cast<int>(N);
      p.n1 = (n1 > 0) ? n1 : static_cast<int>(N);
      p.m = static_cast<int>(M);
      p.n = static_cast<int>(N);
      p.tiles_m = tiles_m;
      p.row_blocks = static_cast<int>((M + 127) >> 7);
      p.steps = static_cast<int>(K / kFp4BK);
      return static_cast<int>(launch_fp4_128(rows16, map_a, p, grid, dev, enable_pdl, st));
    }
  }

  return static_cast<int>(cudaErrorInvalidValue);
}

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
    void* stream) {
  using namespace laser_hal::curated_tma;
  if (!a_bf16 || !w_int8 || !scale_or_sfb || !out_bf16 || M <= 0 || N <= 0 || K <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (sf_layout != LASER_SF_LINEAR) {
    return static_cast<int>(cudaErrorNotSupported);
  }
  const bool is_e8m0 = (w_fmt == LASER_W8_FMT_INT8_B32_E8M0);
  if (w_fmt != LASER_W8_FMT_INT8_B32 && !is_e8m0) {
    return static_cast<int>(cudaErrorNotSupported);
  }
  if (epilogue != LASER_EPILOGUE_NONE && epilogue != LASER_EPILOGUE_RESIDUAL_ADD &&
      epilogue != LASER_EPILOGUE_GELU && epilogue != LASER_EPILOGUE_SILU) {
    return static_cast<int>(cudaErrorNotSupported);
  }
  if ((N % 64) != 0 || (K % (is_e8m0 ? 512 : 256)) != 0) {
    return static_cast<int>(cudaErrorNotSupported);
  }
  if ((reinterpret_cast<uintptr_t>(a_bf16) & 15) != 0 ||
      (reinterpret_cast<uintptr_t>(w_int8) & 15) != 0 ||
      (reinterpret_cast<uintptr_t>(scale_or_sfb) & 15) != 0 ||
      (reinterpret_cast<uintptr_t>(out_bf16) & 3) != 0 ||
      (bias_bf16 != nullptr && (reinterpret_cast<uintptr_t>(bias_bf16) & 3) != 0) ||
      (residual_bf16 != nullptr && (reinterpret_cast<uintptr_t>(residual_bf16) & 3) != 0)) {
    return static_cast<int>(cudaErrorNotSupported);
  }
  auto fn = get_tma_encode_fn();
  if (!fn) {
    return static_cast<int>(cudaErrorNotSupported);
  }

  cudaStream_t st = static_cast<cudaStream_t>(stream);
  (void)ensure_tma_ws(st);
  const int sms = tma_ws().sm_count > 0 ? tma_ws().sm_count : 82;
  int dev = 0;
  (void)cudaGetDevice(&dev);

  const int m32 = static_cast<int>((M + 31) / 32);
  const int m64 = static_cast<int>((M + 63) / 64);
  const int n64 = static_cast<int>(N / 64);
  const int n128 = static_cast<int>(N / 128);

  // Tile heuristic tuned for SM120 82-SM wave balance and L2 reuse:
  // - Large M & large grid (>= 2*SM at BM=64, BN=128): (64, 128) minimizes A & W traffic
  // - Small/tail-sensitive M=130 or narrow N=2048: (32, 64) fills 2-3 CTAs/SM without tail wave
  // - Otherwise (64, 64) gives 2 CTAs/SM with 2x M reuse of dequantized W
  int pick_bm = 64;
  int pick_bn = 64;
  if ((N % 128) == 0 && M >= 160 && m64 * n128 >= sms * 2) {
    pick_bm = 64;
    pick_bn = 128;
  } else {
    const int ctas64 = m64 * n64;
    const int ctas32 = m32 * n64;
    const bool m64_tail_bad = (M % 64 > 0 && M % 64 <= 24) && (ctas64 <= sms * 2);
    if (ctas64 < sms || m64_tail_bad || (M <= 160 && ctas32 >= sms * 2 && (ctas32 % sms <= 16 || ctas32 <= sms * 3))) {
      pick_bm = 32;
      pick_bn = 64;
    }
  }

  const int tiles_m = (pick_bm == 32) ? m32 : m64;
  const int tiles_n = (pick_bn == 128) ? n128 : n64;
  const int grid = tiles_m * tiles_n;

  const CUtensorMap map_a = encode_2d_map(
      fn, a_bf16, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, static_cast<uint64_t>(M), static_cast<uint64_t>(K),
      64u, static_cast<uint32_t>(pick_bm), CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
  const CUtensorMap map_w = encode_2d_map(
      fn, w_int8, CU_TENSOR_MAP_DATA_TYPE_UINT8, static_cast<uint64_t>(N), static_cast<uint64_t>(K),
      64u, static_cast<uint32_t>(pick_bn), CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
  const CUtensorMap map_sf = encode_2d_map(
      fn, scale_or_sfb,
      is_e8m0 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      static_cast<uint64_t>(N), static_cast<uint64_t>(K >> 5),
      is_e8m0 ? 16u : 8u, static_cast<uint32_t>(pick_bn),
      CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);

  Int8B32TmaParams p{};
  p.bias = static_cast<const __nv_bfloat16*>(bias_bf16);
  p.residual = static_cast<const __nv_bfloat16*>(residual_bf16);
  p.out = static_cast<__nv_bfloat16*>(out_bf16);
  p.alpha = alpha;
  p.M = static_cast<int>(M);
  p.N = static_cast<int>(N);
  p.K = static_cast<int>(K);
  p.tiles_m = tiles_m;
  p.epilogue = epilogue;

  if (is_e8m0) {
    if (pick_bm == 32) {
      return static_cast<int>(launch_int8_b32_tma_cfg<32, 64, 3, true>(
          map_a, map_w, map_sf, p, grid, dev, enable_pdl, st));
    }
    if (pick_bn == 128) {
      return static_cast<int>(launch_int8_b32_tma_cfg<64, 128, 3, true>(
          map_a, map_w, map_sf, p, grid, dev, enable_pdl, st));
    }
    return static_cast<int>(launch_int8_b32_tma_cfg<64, 64, 3, true>(
        map_a, map_w, map_sf, p, grid, dev, enable_pdl, st));
  } else {
    if (pick_bm == 32) {
      return static_cast<int>(launch_int8_b32_tma_cfg<32, 64, 3, false>(
          map_a, map_w, map_sf, p, grid, dev, enable_pdl, st));
    }
    if (pick_bn == 128) {
      return static_cast<int>(launch_int8_b32_tma_cfg<64, 128, 3, false>(
          map_a, map_w, map_sf, p, grid, dev, enable_pdl, st));
    }
    return static_cast<int>(launch_int8_b32_tma_cfg<64, 64, 3, false>(
        map_a, map_w, map_sf, p, grid, dev, enable_pdl, st));
  }
}

}  // extern "C"
