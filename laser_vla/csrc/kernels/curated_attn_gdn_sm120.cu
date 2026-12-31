// SPDX-License-Identifier: Apache-2.0 AND MIT
// ATTRIBUTION: source_repo=https://github.com/X-Square-Robot/xinfer.git commit=e516c5ea7ed9f7c2ffe284034223de67c0d307ca file=xinfer/ops/backends/cuda/src/attention/attention_kvcache_splitkv.cu;xinfer/ops/backends/cuda/src/attention/attention_kvcache_splitkv.cuh;xinfer/ops/backends/cuda/src/gated_delta_rule/gated_delta_rule_prefill_chunk32.cu;xinfer/ops/backends/cuda/src/gated_delta_rule/chunk32_kernels.cuh symbol=launch_attention_kvcache_splitkv;splitkv_partial_kernel;splitkv_finalize_kernel;LaunchChunk32;prep_kernel;state_kernel;out_kernel license=Apache-2.0
// ATTRIBUTION: source_repo=https://github.com/LiangSu8899/FlashRT.git commit=a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004 file=csrc/attention/fmha_fp8_causal_gqa_sm120.cu;csrc/kernels/linear_attention/gated_delta_wy_bf16_mma_fla.cu;csrc/kernels/causal_conv1d_rows_edge.cu;csrc/kernels/fused_sm120/fused_nvfp4_product.cuh;csrc/hybrid_sm120/vit_attn72.cu symbol=fmha_fp8_kernel;chunk_h_kernel;causal_conv1d_fwd_kernel;cluster_splitkv_attn;vit_attn72_kernel;attn_qkv license=Apache-2.0

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>

#include "laser_curated_sm120.h"
#include "laser_pdl_helper.cuh"

namespace laser_hal {
namespace curated_attn_gdn {
namespace {

constexpr size_t kAttnScratchBytes = 64ULL * 1024 * 1024;
constexpr size_t kGdnScratchBytes = 64ULL * 1024 * 1024;
constexpr int kSmCountDefault = 82;

struct AttnGdnScratchState {
  std::once_flag init_once;
  void* attn_ws = nullptr;
  void* gdn_ws = nullptr;
  int sm_count = kSmCountDefault;
  bool ready = false;
};

AttnGdnScratchState& ws_state() {
  static AttnGdnScratchState s;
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
    if (cudaMalloc(&st.attn_ws, kAttnScratchBytes) == cudaSuccess &&
        cudaMalloc(&st.gdn_ws, kGdnScratchBytes) == cudaSuccess) {
      cudaMemset(st.attn_ws, 0, kAttnScratchBytes);
      st.ready = true;
    } else {
      if (st.attn_ws) cudaFree(st.attn_ws);
      if (st.gdn_ws) cudaFree(st.gdn_ws);
      st.attn_ws = nullptr;
      st.gdn_ws = nullptr;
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

// ============================================================================
// Common Device Helpers (PTX MMA, ldmatrix, cp.async, Swizzle, Quantize)
// ============================================================================

__device__ __forceinline__ uint32_t su32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async16_ca(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(su32(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a));
}

__device__ __forceinline__ void ldsm2t(uint32_t& r0, uint32_t& r1, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(a));
}

__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_fp8_k32(
    float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL)
  asm volatile(
      "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float fexp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float fexp(float x) {
  return fexp2(x * 1.4426950408889634f);
}

__device__ __forceinline__ float rsqrt_approx(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float silu_fast(float x) {
  return __fdividef(x, 1.0f + fexp(-x));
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

// ============================================================================
// 1. 82-SM Split-KV Small-M Attention (1 <= q_len <= 64, head_dim 64/128/256)
// ============================================================================

struct SplitKvLaunchDesc {
  const __nv_bfloat16* q;
  __nv_bfloat16* k_cache;
  __nv_bfloat16* v_cache;
  const __nv_bfloat16* k_cache2;
  const __nv_bfloat16* v_cache2;
  const __nv_bfloat16* k_new;
  const __nv_bfloat16* v_new;
  const int32_t* prefix_len;
  float* ws_o;
  float2* ws_ml;
  void* out;
  uint8_t* out_scale;
  int B, M, L, Hq, Hkv, G, D;
  int causal, window_size, nchunk, sub_chunks, out_quant, layout_bhsd;
  int kv_seg0_len, rg_rows;
  int64_t q_sb, q_sm, q_sh;
  int64_t k_sb, k_sr, k_sh;
  int64_t k2_sb, k2_sr, k2_sh;
  int64_t kn_sb, kn_sm, kn_sh;
  float scale_log2;
};

template <int D>
__device__ __forceinline__ uint32_t swz_d(int row, int unit) {
  constexpr int U = D / 8;
  int swz_u = 0;
  if constexpr ((U & (U - 1)) == 0) {
    swz_u = unit ^ (row & 7);
  } else if constexpr (U >= 8) {
    swz_u = (unit < 8) ? (unit ^ (row & 7)) : (8 + ((unit - 8) ^ (row & ((U - 8) - 1))));
  } else {
    swz_u = (unit < 4) ? (unit ^ (row & 3)) : (4 + ((unit - 4) ^ (row & 1)));
  }
  return static_cast<uint32_t>(row * (D * 2) + (swz_u << 4));
}

template <int D, int CHUNK, bool kClusterSingle>
__device__ __forceinline__ void splitkv_partial_mma_body(const SplitKvLaunchDesc p) {
  // 4 warps (128 threads); each warp handles 16 packed (token, head-in-group) rows -> up to 64 rows/CTA.
  constexpr int kWarps = 4;
  constexpr int kThreads = kWarps * 32;
  constexpr int U = D / 8;  // 16B units per row
  constexpr int RS = kThreads / U;

  extern __shared__ __align__(128) uint8_t splitkv_smem[];
  const int rows = p.G * p.M;
  const int chunk = blockIdx.x;
  const int h = blockIdx.y % p.Hkv;
  const int rg = blockIdx.y / p.Hkv;
  const int b = blockIdx.z;
  const int row0 = rg * p.rg_rows;
  const int rows_here = min(p.rg_rows, rows - row0);
  const int rows_pad = (rows_here + 15) & ~15;

  const uint32_t sQ = su32(splitkv_smem);
  const uint32_t sK = sQ + static_cast<uint32_t>(rows_pad * D * 2);
  const uint32_t sV = sK + static_cast<uint32_t>(CHUNK * D * 2);

  const int tid = threadIdx.x;
  const int cu = tid % U;
  const int rr = tid / U;

  pdl_wait();

  const int prefix = (p.prefix_len != nullptr) ? p.prefix_len[b] : ((p.k_new != nullptr) ? (p.L - p.M) : p.L);
  const int total_keys = (p.k_new != nullptr) ? min(p.L, prefix + p.M) : min(p.L, prefix);

  if (!kClusterSingle && (chunk * p.sub_chunks * CHUNK) >= total_keys) {
    const int64_t part = (static_cast<int64_t>(b) * p.Hkv + h) * p.nchunk + chunk;
    for (int r = tid; r < rows_here; r += kThreads) {
      p.ws_ml[part * rows + row0 + r] = make_float2(-CUDART_INF_F, 0.0f);
    }
    __syncthreads();
    pdl_trigger();
    return;
  }

  // Load Q [row0..row0+rows_here] once across all sub-chunks
  {
    const __nv_bfloat16* qbase = p.q + b * p.q_sb + static_cast<int64_t>(h) * p.G * p.q_sh + cu * 8;
    int r = rr;
    for (; r < rows_here; r += RS) {
      const int R = row0 + r;
      const int tok = R / p.G;
      const int g_idx = R % p.G;
      cp_async16(sQ + swz_d<D>(r, cu), qbase + static_cast<int64_t>(tok) * p.q_sm + g_idx * p.q_sh);
    }
    for (; r < rows_pad; r += RS) {
      *reinterpret_cast<uint4*>(splitkv_smem + (sQ - su32(splitkv_smem)) + swz_d<D>(r, cu)) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qr0 = warp * 16;
  const bool warp_active = (qr0 < rows_here);

  constexpr int kKs = D / 16;
  constexpr int kNtS = CHUNK / 8;
  constexpr int kNtO = D / 8;

  const int g_lane = lane >> 2;
  const int t_lane = lane & 3;

  float O[kNtO][4];
#pragma unroll
  for (int n = 0; n < kNtO; ++n) O[n][0] = O[n][1] = O[n][2] = O[n][3] = 0.0f;
  float mx0_acc = -CUDART_INF_F;
  float mx1_acc = -CUDART_INF_F;
  float l0_acc = 0.0f;
  float l1_acc = 0.0f;

  __nv_bfloat16* const kc = p.k_cache + b * p.k_sb + h * p.k_sh;
  __nv_bfloat16* const vc = p.v_cache + b * p.k_sb + h * p.k_sh;
  const int64_t kstep = static_cast<int64_t>(RS) * p.k_sr;
  const int q_base_pos = (p.k_new != nullptr) ? prefix : max(0, total_keys - p.M);

  for (int sub = 0; sub < p.sub_chunks; ++sub) {
    const int u0 = (chunk * p.sub_chunks + sub) * CHUNK;
    if (u0 >= total_keys) break;

    const int nk = min(CHUNK, total_keys - u0);
    const int npre = min(max(prefix - u0, 0), nk);
    const int seg0_end = (p.k_cache2 != nullptr) ? min(npre, max(p.kv_seg0_len - u0, 0)) : npre;

    // Load prefix + suffix K
    {
      const __nv_bfloat16* src = kc + static_cast<int64_t>(u0 + rr) * p.k_sr + cu * 8;
      for (int r = rr; r < seg0_end; r += RS, src += kstep) {
        cp_async16(sK + swz_d<D>(r, cu), src);
      }
      if (p.k_cache2 != nullptr && seg0_end < npre) {
        const __nv_bfloat16* const kc2 = p.k_cache2 + b * p.k2_sb + h * p.k2_sh;
        const int seg1_u0 = u0 + seg0_end - p.kv_seg0_len;
        const __nv_bfloat16* src2 = kc2 + static_cast<int64_t>(seg1_u0 + rr) * p.k2_sr + cu * 8;
        const int64_t k2step = static_cast<int64_t>(RS) * p.k2_sr;
        for (int r = seg0_end + rr; r < npre; r += RS, src2 += k2step) {
          cp_async16(sK + swz_d<D>(r, cu), src2);
        }
      }
    }
    const int nsuf = nk - npre;
    const int t0 = u0 + npre - prefix;
    if (p.k_new == nullptr) {
      const __nv_bfloat16* src = kc + static_cast<int64_t>(prefix + t0 + rr) * p.k_sr + cu * 8;
      for (int r = rr; r < nsuf; r += RS, src += kstep) {
        cp_async16(sK + swz_d<D>(npre + r, cu), src);
      }
    }
    cp_commit();

    // Load prefix + suffix V
    {
      const __nv_bfloat16* src = vc + static_cast<int64_t>(u0 + rr) * p.k_sr + cu * 8;
      for (int r = rr; r < seg0_end; r += RS, src += kstep) {
        cp_async16(sV + swz_d<D>(r, cu), src);
      }
      if (p.v_cache2 != nullptr && seg0_end < npre) {
        const __nv_bfloat16* const vc2 = p.v_cache2 + b * p.k2_sb + h * p.k2_sh;
        const int seg1_u0 = u0 + seg0_end - p.kv_seg0_len;
        const __nv_bfloat16* src2 = vc2 + static_cast<int64_t>(seg1_u0 + rr) * p.k2_sr + cu * 8;
        const int64_t k2step = static_cast<int64_t>(RS) * p.k2_sr;
        for (int r = seg0_end + rr; r < npre; r += RS, src2 += k2step) {
          cp_async16(sV + swz_d<D>(r, cu), src2);
        }
      }
    }
    if (p.k_new == nullptr) {
      const __nv_bfloat16* src = vc + static_cast<int64_t>(prefix + t0 + rr) * p.k_sr + cu * 8;
      for (int r = rr; r < nsuf; r += RS, src += kstep) {
        cp_async16(sV + swz_d<D>(npre + r, cu), src);
      }
    } else {
      const __nv_bfloat16* kn = p.k_new + b * p.kn_sb + h * p.kn_sh + static_cast<int64_t>(t0 + rr) * p.kn_sm + cu * 8;
      const __nv_bfloat16* vn = p.v_new + b * p.kn_sb + h * p.kn_sh + static_cast<int64_t>(t0 + rr) * p.kn_sm + cu * 8;
      __nv_bfloat16* kcw = kc + static_cast<int64_t>(prefix + t0 + rr) * p.k_sr + cu * 8;
      __nv_bfloat16* vcw = vc + static_cast<int64_t>(prefix + t0 + rr) * p.k_sr + cu * 8;
      const int64_t knstep = static_cast<int64_t>(RS) * p.kn_sm;
      for (int r = rr; r < nsuf; r += RS, kn += knstep, vn += knstep, kcw += kstep, vcw += kstep) {
        const uint4 kv = *reinterpret_cast<const uint4*>(kn);
        const uint4 vv = *reinterpret_cast<const uint4*>(vn);
        if (rg == 0) {
          *reinterpret_cast<uint4*>(kcw) = kv;
          *reinterpret_cast<uint4*>(vcw) = vv;
        }
        *reinterpret_cast<uint4*>(splitkv_smem + (sK - su32(splitkv_smem)) + swz_d<D>(npre + r, cu)) = kv;
        *reinterpret_cast<uint4*>(splitkv_smem + (sV - su32(splitkv_smem)) + swz_d<D>(npre + r, cu)) = vv;
      }
    }
    cp_commit();

    for (int r = nk + rr; r < CHUNK; r += RS) {
      *reinterpret_cast<uint4*>(splitkv_smem + (sK - su32(splitkv_smem)) + swz_d<D>(r, cu)) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(splitkv_smem + (sV - su32(splitkv_smem)) + swz_d<D>(r, cu)) = make_uint4(0u, 0u, 0u, 0u);
    }

    cp_wait<1>();
    __syncthreads();

    uint32_t P[CHUNK / 16][4];
    if (warp_active) {
      // Compute S = Q @ K^T via m16n8k16
      float S[kNtS][4];
#pragma unroll
      for (int n = 0; n < kNtS; ++n) S[n][0] = S[n][1] = S[n][2] = S[n][3] = 0.0f;

#pragma unroll
      for (int ks = 0; ks < kKs; ++ks) {
        uint32_t a[4];
        ldsm4(a, sQ + swz_d<D>(qr0 + (lane & 15), 2 * ks + (lane >> 4)));
#pragma unroll
        for (int n = 0; n < kNtS; n += 2) {
          uint32_t b[4];
          ldsm4(b, sK + swz_d<D>(n * 8 + (lane & 7) + (((lane >> 4) & 1) << 3), 2 * ks + ((lane >> 3) & 1)));
          mma16816(S[n], a, b[0], b[1]);
          mma16816(S[n + 1], a, b[2], b[3]);
        }
      }

      // Masking & Online Softmax (in log2 domain)
      const int gr0 = row0 + qr0 + g_lane;
      const int gr1 = gr0 + 8;
      const int qpos0 = p.causal ? (q_base_pos + (gr0 / p.G)) : total_keys;
      const int qpos1 = p.causal ? (q_base_pos + (gr1 / p.G)) : total_keys;
      const int min_k0 = (p.window_size > 0 && p.causal) ? max(0, qpos0 - p.window_size + 1) : 0;
      const int min_k1 = (p.window_size > 0 && p.causal) ? max(0, qpos1 - p.window_size + 1) : 0;

      float mx0_sub = -CUDART_INF_F;
      float mx1_sub = -CUDART_INF_F;
#pragma unroll
      for (int n = 0; n < kNtS; ++n) {
        const int k0 = u0 + n * 8 + 2 * t_lane;
        const int k1 = k0 + 1;
        const bool v00 = (k0 < u0 + nk) && (!p.causal || (k0 <= qpos0 && k0 >= min_k0));
        const bool v01 = (k1 < u0 + nk) && (!p.causal || (k1 <= qpos0 && k1 >= min_k0));
        const bool v10 = (k0 < u0 + nk) && (!p.causal || (k0 <= qpos1 && k0 >= min_k1));
        const bool v11 = (k1 < u0 + nk) && (!p.causal || (k1 <= qpos1 && k1 >= min_k1));
        S[n][0] = v00 ? S[n][0] * p.scale_log2 : -CUDART_INF_F;
        S[n][1] = v01 ? S[n][1] * p.scale_log2 : -CUDART_INF_F;
        S[n][2] = v10 ? S[n][2] * p.scale_log2 : -CUDART_INF_F;
        S[n][3] = v11 ? S[n][3] * p.scale_log2 : -CUDART_INF_F;
        mx0_sub = fmaxf(mx0_sub, fmaxf(S[n][0], S[n][1]));
        mx1_sub = fmaxf(mx1_sub, fmaxf(S[n][2], S[n][3]));
      }
      mx0_sub = fmaxf(mx0_sub, __shfl_xor_sync(0xffffffffu, mx0_sub, 1));
      mx0_sub = fmaxf(mx0_sub, __shfl_xor_sync(0xffffffffu, mx0_sub, 2));
      mx1_sub = fmaxf(mx1_sub, __shfl_xor_sync(0xffffffffu, mx1_sub, 1));
      mx1_sub = fmaxf(mx1_sub, __shfl_xor_sync(0xffffffffu, mx1_sub, 2));

      const float mx0_new = fmaxf(mx0_acc, mx0_sub);
      const float mx1_new = fmaxf(mx1_acc, mx1_sub);

      float l0_sub = 0.0f, l1_sub = 0.0f;
#pragma unroll
      for (int n = 0; n < kNtS; ++n) {
        const float p0 = (mx0_new > -1e30f) ? fexp2(S[n][0] - mx0_new) : 0.0f;
        const float p1 = (mx0_new > -1e30f) ? fexp2(S[n][1] - mx0_new) : 0.0f;
        const float p2 = (mx1_new > -1e30f) ? fexp2(S[n][2] - mx1_new) : 0.0f;
        const float p3 = (mx1_new > -1e30f) ? fexp2(S[n][3] - mx1_new) : 0.0f;
        l0_sub += p0 + p1;
        l1_sub += p2 + p3;
        P[n >> 1][(n & 1) * 2 + 0] = pack_bf16(p0, p1);
        P[n >> 1][(n & 1) * 2 + 1] = pack_bf16(p2, p3);
      }
      l0_sub += __shfl_xor_sync(0xffffffffu, l0_sub, 1);
      l0_sub += __shfl_xor_sync(0xffffffffu, l0_sub, 2);
      l1_sub += __shfl_xor_sync(0xffffffffu, l1_sub, 1);
      l1_sub += __shfl_xor_sync(0xffffffffu, l1_sub, 2);

      if (sub > 0) {
        const float a0 = (l0_acc > 0.0f && mx0_new > -1e30f) ? fexp2(mx0_acc - mx0_new) : 0.0f;
        const float a1 = (l1_acc > 0.0f && mx1_new > -1e30f) ? fexp2(mx1_acc - mx1_new) : 0.0f;
        l0_acc = l0_acc * a0 + l0_sub;
        l1_acc = l1_acc * a1 + l1_sub;
#pragma unroll
        for (int n = 0; n < kNtO; ++n) {
          O[n][0] *= a0; O[n][1] *= a0;
          O[n][2] *= a1; O[n][3] *= a1;
        }
      } else {
        l0_acc = l0_sub;
        l1_acc = l1_sub;
      }
      mx0_acc = mx0_new;
      mx1_acc = mx1_new;
    }

    cp_wait<0>();
    __syncthreads();

    if (warp_active) {
#pragma unroll
      for (int ks = 0; ks < CHUNK / 16; ++ks) {
#pragma unroll
        for (int n = 0; n < kNtO; n += 2) {
          uint32_t b[4];
          ldsm4t(b, sV + swz_d<D>(ks * 16 + (lane & 7) + (((lane >> 3) & 1) << 3), n + (lane >> 4)));
          mma16816(O[n], P[ks], b[0], b[1]);
          mma16816(O[n + 1], P[ks], b[2], b[3]);
        }
      }
    }

    if (sub + 1 < p.sub_chunks) {
      __syncthreads();
    }
  }

  if constexpr (!kClusterSingle) {
    if (warp_active) {
      const int64_t part = (static_cast<int64_t>(b) * p.Hkv + h) * p.nchunk + chunk;
      float* wo = p.ws_o + part * rows * D;
      const int r0_out = row0 + qr0 + g_lane;
      const int r1_out = r0_out + 8;

      if (r0_out < row0 + rows_here) {
#pragma unroll
        for (int n = 0; n < kNtO; ++n) {
          *reinterpret_cast<float2*>(wo + static_cast<int64_t>(r0_out) * D + n * 8 + 2 * t_lane) =
              make_float2(O[n][0], O[n][1]);
        }
        if (t_lane == 0) p.ws_ml[part * rows + r0_out] = make_float2(mx0_acc, l0_acc);
      }
      if (r1_out < row0 + rows_here) {
#pragma unroll
        for (int n = 0; n < kNtO; ++n) {
          *reinterpret_cast<float2*>(wo + static_cast<int64_t>(r1_out) * D + n * 8 + 2 * t_lane) =
              make_float2(O[n][2], O[n][3]);
        }
        if (t_lane == 0) p.ws_ml[part * rows + r1_out] = make_float2(mx1_acc, l1_acc);
      }
    }
    __syncthreads();
    pdl_trigger();
    return;
  }

  // kClusterSingle == true: direct single-kernel output (nchunk == 1) or Cluster DSMEM combine (2..8 CTAs)
  if (p.nchunk == 1) {
    if (warp_active) {
      const float inv0 = (l0_acc > 0.0f) ? (1.0f / l0_acc) : 0.0f;
      const float inv1 = (l1_acc > 0.0f) ? (1.0f / l1_acc) : 0.0f;
      auto* out_bf16 = static_cast<__nv_bfloat16*>(p.out);
      const int r0_local = qr0 + g_lane;
      const int r1_local = r0_local + 8;
      if (r0_local < rows_here) {
        const int R = row0 + r0_local;
        const int tok = R / p.G;
        const int qh = h * p.G + (R % p.G);
        const int64_t out_base = p.layout_bhsd
            ? ((static_cast<int64_t>(b) * p.Hq + qh) * p.M + tok) * D
            : ((static_cast<int64_t>(b) * p.M + tok) * p.Hq + qh) * D;
#pragma unroll
        for (int n = 0; n < kNtO; ++n) {
          const __nv_bfloat162 bv = __floats2bfloat162_rn(O[n][0] * inv0, O[n][1] * inv0);
          *reinterpret_cast<uint32_t*>(out_bf16 + out_base + n * 8 + 2 * t_lane) =
              *reinterpret_cast<const uint32_t*>(&bv);
        }
      }
      if (r1_local < rows_here) {
        const int R = row0 + r1_local;
        const int tok = R / p.G;
        const int qh = h * p.G + (R % p.G);
        const int64_t out_base = p.layout_bhsd
            ? ((static_cast<int64_t>(b) * p.Hq + qh) * p.M + tok) * D
            : ((static_cast<int64_t>(b) * p.M + tok) * p.Hq + qh) * D;
#pragma unroll
        for (int n = 0; n < kNtO; ++n) {
          const __nv_bfloat162 bv = __floats2bfloat162_rn(O[n][2] * inv1, O[n][3] * inv1);
          *reinterpret_cast<uint32_t*>(out_bf16 + out_base + n * 8 + 2 * t_lane) =
              *reinterpret_cast<const uint32_t*>(&bv);
        }
      }
    }
    __syncthreads();
    pdl_trigger();
    return;
  }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  __syncthreads();
  float* sO = reinterpret_cast<float*>(splitkv_smem);
  float2* sML = reinterpret_cast<float2*>(sO + static_cast<size_t>(rows_here) * D);
  float* sW = reinterpret_cast<float*>(sML + rows_here);
  if (warp_active) {
    const int r0_local = qr0 + g_lane;
    const int r1_local = r0_local + 8;
    if (r0_local < rows_here) {
#pragma unroll
      for (int n = 0; n < kNtO; ++n) {
        *reinterpret_cast<float2*>(sO + static_cast<size_t>(r0_local) * D + n * 8 + 2 * t_lane) =
            make_float2(O[n][0], O[n][1]);
      }
      if (t_lane == 0) sML[r0_local] = make_float2(mx0_acc, l0_acc);
    }
    if (r1_local < rows_here) {
#pragma unroll
      for (int n = 0; n < kNtO; ++n) {
        *reinterpret_cast<float2*>(sO + static_cast<size_t>(r1_local) * D + n * 8 + 2 * t_lane) =
            make_float2(O[n][2], O[n][3]);
      }
      if (t_lane == 0) sML[r1_local] = make_float2(mx1_acc, l1_acc);
    }
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
  if (tid < rows_here) {
    float ml_x[8], ml_y[8];
    float Mmax = -CUDART_INF_F;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      if (c < p.nchunk) {
        const float2* peer_ml = static_cast<const float2*>(cluster.map_shared_rank(sML, c));
        const float2 ml = peer_ml[tid];
        ml_x[c] = ml.x;
        ml_y[c] = ml.y;
        if (ml.y > 0.0f) Mmax = fmaxf(Mmax, ml.x);
      } else {
        ml_x[c] = -CUDART_INF_F;
        ml_y[c] = 0.0f;
      }
    }
    float Lsum = 0.0f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      float w = 0.0f;
      if (c < p.nchunk && ml_y[c] > 0.0f) {
        w = fexp2(ml_x[c] - Mmax);
        Lsum += w * ml_y[c];
      }
      sW[tid * 9 + c] = w;
    }
    sW[tid * 9 + 8] = (Lsum > 0.0f) ? (1.0f / Lsum) : 0.0f;
  }
  __syncthreads();
  constexpr int kPairsD = D / 2;
  const int total_pairs = rows_here * kPairsD;
  const int per_cta = (total_pairs + p.nchunk - 1) / p.nchunk;
  const int p_begin = chunk * per_cta;
  const int p_end = min(total_pairs, p_begin + per_cta);
  auto* out_bf16 = static_cast<__nv_bfloat16*>(p.out);
  for (int idx = p_begin + tid; idx < p_end; idx += kThreads) {
    const int r = idx / kPairsD;
    const int d = (idx % kPairsD) * 2;
    const float inv = sW[r * 9 + 8];
    float2 sum = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      if (c < p.nchunk && sW[r * 9 + c] > 0.0f) {
        const float w = sW[r * 9 + c];
        const float* peer_o = static_cast<const float*>(cluster.map_shared_rank(sO, c));
        const float2 vo = *reinterpret_cast<const float2*>(peer_o + static_cast<size_t>(r) * D + d);
        sum.x += w * vo.x;
        sum.y += w * vo.y;
      }
    }
    const int R = row0 + r;
    const int tok = R / p.G;
    const int qh = h * p.G + (R % p.G);
    const int64_t out_base = p.layout_bhsd
        ? ((static_cast<int64_t>(b) * p.Hq + qh) * p.M + tok) * D
        : ((static_cast<int64_t>(b) * p.M + tok) * p.Hq + qh) * D;
    const __nv_bfloat162 bv = __floats2bfloat162_rn(sum.x * inv, sum.y * inv);
    *reinterpret_cast<uint32_t*>(out_bf16 + out_base + d) = *reinterpret_cast<const uint32_t*>(&bv);
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
  pdl_trigger();
#else
  __trap();
#endif
}

template <int D, int CHUNK>
__global__ void __launch_bounds__(128) splitkv_partial_mma_kernel(const SplitKvLaunchDesc p) {
  splitkv_partial_mma_body<D, CHUNK, false>(p);
}

template <int D, int CHUNK>
__global__ void __launch_bounds__(128) splitkv_single_mma_kernel(const SplitKvLaunchDesc p) {
  splitkv_partial_mma_body<D, CHUNK, true>(p);
}

template <int D, int CHUNK, int kClusterX>
__global__ void __launch_bounds__(128) __cluster_dims__(kClusterX, 1, 1) splitkv_cluster_mma_kernel(const SplitKvLaunchDesc p) {
  splitkv_partial_mma_body<D, CHUNK, true>(p);
}

// 1 warp per row block on SM120 -> spreads merge across all 82 SMs
template <int D>
__global__ void __launch_bounds__(256) cluster_splitkv_qkv_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ rope,
    const __nv_bfloat16* __restrict__ rope_sin,
    __nv_bfloat16* __restrict__ K_cache,
    __nv_bfloat16* __restrict__ V_cache,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ partials,
    const int32_t* __restrict__ seqused,
    int B, int rows, int Hq, int Hkv, int kv_len, int prefix_len, int kv_stride,
    float scale, int sub, int causal, int layout_bhsd,
    int rotate_half, int cos_sin_full_dim, int cos_sin_is_batched, int write_kv_cache) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  constexpr int kThreads = 256;
  constexpr int kKb = 64;
  constexpr int kMaxSub = 4;
  constexpr int kMaxCtas = 8;
  constexpr int kQg = D / 32;
  constexpr int kHalfQg = kQg / 2;
  constexpr int half = D / 2;
  constexpr int kVStride = D * 2 + 16;
  constexpr int kQWords = kQg * 2 * 4 * 32;
  constexpr int kPWords = 8 * 2 * 32;
  constexpr int kStatWords = 2 * 8 * 16;
  constexpr int kWStride = kMaxCtas + 1;
  constexpr int kWWords = 16 * kWStride;
  constexpr int kPartial = 16 * D + 32;
  constexpr int kNtO = D / 8;

  extern __shared__ __align__(16) uint32_t qkv_split_smem[];
  uint32_t* sQ = qkv_split_smem;
  float* stat = reinterpret_cast<float*>(sQ + kQWords);
  float* sW = stat + kStatWords;
  uint32_t* sP = reinterpret_cast<uint32_t*>(sW + kWWords);
  uint8_t* sV = reinterpret_cast<uint8_t*>(sP + sub * kPWords);

  pdl_wait();

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, h = lane >> 2, l = lane & 3;
  const int G = Hq / Hkv;
  const int queries = rows * G;
  const int q0 = static_cast<int>(blockIdx.x) * 16;
  const int ctas = static_cast<int>(gridDim.y);
  const int kvh = static_cast<int>(blockIdx.z) % Hkv;
  const int b = static_cast<int>(blockIdx.z) / Hkv;
  const int key0 = static_cast<int>(blockIdx.y) * sub * kKb;
  const int qkv_dim = (Hq + 2 * Hkv) * D;
  const int prefix = min(seqused ? seqused[b] : prefix_len, kv_len);
  const int valid = min(prefix + rows, kv_len);

  const __nv_bfloat16* qkv_b = qkv + static_cast<size_t>(b) * rows * qkv_dim;
  const __nv_bfloat16* rope_b = rope + static_cast<size_t>(b) * rows * D;
  __nv_bfloat16* kb_ptr = K_cache + (layout_bhsd
      ? (static_cast<size_t>(b) * Hkv + kvh) * kv_stride * D
      : (static_cast<size_t>(b) * kv_stride * Hkv + kvh) * D);
  __nv_bfloat16* vb_ptr = V_cache + (layout_bhsd
      ? (static_cast<size_t>(b) * Hkv + kvh) * kv_stride * D
      : (static_cast<size_t>(b) * kv_stride * Hkv + kvh) * D);
  const int64_t kv_step = layout_bhsd ? D : static_cast<int64_t>(Hkv) * D;

  auto rope_pair = [](uint32_t x, uint32_t w) -> uint32_t {
    const float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x));
    const float2 cs = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
    const __nv_bfloat162 r = __halves2bfloat162(
        __float2bfloat16(xv.x * cs.x - xv.y * cs.y),
        __float2bfloat16(xv.y * cs.x + xv.x * cs.y));
    return *reinterpret_cast<const uint32_t*>(&r);
  };
  auto rope_chunk = [&](const __nv_bfloat16* xp, const __nv_bfloat16* wp) -> uint4 {
    const uint4 xv = *reinterpret_cast<const uint4*>(xp);
    const uint4 wv = *reinterpret_cast<const uint4*>(wp);
    return make_uint4(rope_pair(xv.x, wv.x), rope_pair(xv.y, wv.y),
                      rope_pair(xv.z, wv.z), rope_pair(xv.w, wv.w));
  };
  auto rot_half_vec = [&](const __nv_bfloat16* x_lo_p, const __nv_bfloat16* x_hi_p,
                          int row_pos, int d_off, uint4& out_lo, uint4& out_hi) {
    const int64_t cs_row = cos_sin_is_batched ? (static_cast<int64_t>(b) * rows + row_pos) : row_pos;
    const __nv_bfloat16* c_ptr;
    const __nv_bfloat16* s_ptr;
    if (rope_sin != nullptr) {
      const int64_t cs_stride = cos_sin_full_dim ? D : half;
      c_ptr = rope + cs_row * cs_stride;
      s_ptr = rope_sin + cs_row * cs_stride;
    } else if (cos_sin_full_dim) {
      c_ptr = rope + cs_row * (2 * D);
      s_ptr = c_ptr + D;
    } else {
      c_ptr = rope + cs_row * D;
      s_ptr = c_ptr + half;
    }
    const uint4 xlo4 = *reinterpret_cast<const uint4*>(x_lo_p);
    const uint4 xhi4 = *reinterpret_cast<const uint4*>(x_hi_p);
    const uint4 clo4 = *reinterpret_cast<const uint4*>(c_ptr + d_off);
    const uint4 slo4 = *reinterpret_cast<const uint4*>(s_ptr + d_off);
    const uint4 chi4 = cos_sin_full_dim ? *reinterpret_cast<const uint4*>(c_ptr + half + d_off) : clo4;
    const uint4 shi4 = cos_sin_full_dim ? *reinterpret_cast<const uint4*>(s_ptr + half + d_off) : slo4;
    auto rot2 = [](uint32_t xl, uint32_t xh, uint32_t cl, uint32_t sl,
                   uint32_t ch, uint32_t sh, uint32_t& ol, uint32_t& oh) {
      const float2 fl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xl));
      const float2 fh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xh));
      const float2 fcl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cl));
      const float2 fsl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sl));
      const float2 fch = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ch));
      const float2 fsh = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sh));
      const __nv_bfloat162 rl = __floats2bfloat162_rn(fl.x * fcl.x - fh.x * fsl.x, fl.y * fcl.y - fh.y * fsl.y);
      const __nv_bfloat162 rh = __floats2bfloat162_rn(fh.x * fch.x + fl.x * fsh.x, fh.y * fch.y + fl.y * fsh.y);
      ol = *reinterpret_cast<const uint32_t*>(&rl);
      oh = *reinterpret_cast<const uint32_t*>(&rh);
    };
    rot2(xlo4.x, xhi4.x, clo4.x, slo4.x, chi4.x, shi4.x, out_lo.x, out_hi.x);
    rot2(xlo4.y, xhi4.y, clo4.y, slo4.y, chi4.y, shi4.y, out_lo.y, out_hi.y);
    rot2(xlo4.z, xhi4.z, clo4.z, slo4.z, chi4.z, shi4.z, out_lo.z, out_hi.z);
    rot2(xlo4.w, xhi4.w, clo4.w, slo4.w, chi4.w, shi4.w, out_lo.w, out_hi.w);
  };

  for (int c = tid; c < sub * kKb * (D / 8); c += kThreads) {
    const int row = c / (D / 8), col = c % (D / 8);
    const int key = key0 + row;
    const bool ok = key < valid;
    if (ok && key >= prefix) {
      const __nv_bfloat16* vsrc = qkv_b + static_cast<size_t>(key - prefix) * qkv_dim + (Hq + Hkv + kvh) * D + col * 8;
      const uint4 vv = *reinterpret_cast<const uint4*>(vsrc);
      *reinterpret_cast<uint4*>(sV + row * kVStride + col * 16) = vv;
      if (write_kv_cache && blockIdx.x == 0) {
        *reinterpret_cast<uint4*>(vb_ptr + static_cast<int64_t>(key) * kv_step + col * 8) = vv;
      }
    } else {
      const __nv_bfloat16* vsrc = vb_ptr + static_cast<int64_t>(ok ? key : 0) * kv_step + col * 8;
      const uint32_t dst_s = su32(sV + row * kVStride + col * 16);
      const int nbytes = ok ? 16 : 0;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst_s), "l"(vsrc), "r"(nbytes));
    }
  }
  cp_commit();

  if (rotate_half) {
    for (int c = tid; c < 16 * kHalfQg * 4; c += kThreads) {
      const int ll = c & 3;
      const int g = (c >> 2) % kHalfQg;
      const int r = (c >> 2) / kHalfQg;
      uint4 vlo = make_uint4(0u, 0u, 0u, 0u);
      uint4 vhi = make_uint4(0u, 0u, 0u, 0u);
      if (q0 + r < queries) {
        const int row = (q0 + r) / G, qh = kvh * G + ((q0 + r) % G);
        const int d_off = g * 32 + ll * 8;
        const __nv_bfloat16* qsrc = qkv_b + static_cast<size_t>(row) * qkv_dim + qh * D;
        rot_half_vec(qsrc + d_off, qsrc + half + d_off, row, d_off, vlo, vhi);
      }
      const int hi = r >> 3;
      uint32_t* blo = sQ + g * 256 + (r & 7) * 4 + ll;
      blo[(0 + hi) * 32] = vlo.x; blo[(2 + hi) * 32] = vlo.y;
      blo[(4 + hi) * 32] = vlo.z; blo[(6 + hi) * 32] = vlo.w;
      uint32_t* bhi = sQ + (g + kHalfQg) * 256 + (r & 7) * 4 + ll;
      bhi[(0 + hi) * 32] = vhi.x; bhi[(2 + hi) * 32] = vhi.y;
      bhi[(4 + hi) * 32] = vhi.z; bhi[(6 + hi) * 32] = vhi.w;
    }
  } else {
    for (int c = tid; c < 16 * kQg * 4; c += kThreads) {
      const int ll = c & 3;
      const int g = (c >> 2) % kQg;
      const int r = (c >> 2) / kQg;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (q0 + r < queries) {
        const int row = (q0 + r) / G, qh = kvh * G + ((q0 + r) % G);
        v = rope_chunk(qkv_b + static_cast<size_t>(row) * qkv_dim + qh * D + g * 32 + ll * 8,
                       rope_b + static_cast<size_t>(row) * D + g * 32 + ll * 8);
      }
      uint32_t* base = sQ + g * 256 + (r & 7) * 4 + ll;
      const int hi = r >> 3;
      base[(0 + hi) * 32] = v.x;
      base[(2 + hi) * 32] = v.y;
      base[(4 + hi) * 32] = v.z;
      base[(6 + hi) * 32] = v.w;
    }
  }
  __syncthreads();

  float sc[kMaxSub][4];
  float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
#pragma unroll
  for (int s = 0; s < kMaxSub; ++s) {
#pragma unroll
    for (int i = 0; i < 4; ++i) sc[s][i] = 0.0f;
    if (s < sub) {
      const int kbase = key0 + s * kKb + warp * 8;
      uint4 kf[kQg];
      if (rotate_half) {
#pragma unroll
        for (int g = 0; g < kHalfQg; ++g) {
          kf[g] = make_uint4(0u, 0u, 0u, 0u);
          kf[g + kHalfQg] = make_uint4(0u, 0u, 0u, 0u);
          const int key = kbase + h;
          const int d_off = g * 32 + l * 8;
          if (key >= prefix && key < valid) {
            const __nv_bfloat16* ksrc = qkv_b + static_cast<size_t>(key - prefix) * qkv_dim + (Hq + kvh) * D;
            rot_half_vec(ksrc + d_off, ksrc + half + d_off, key - prefix, d_off, kf[g], kf[g + kHalfQg]);
            if (write_kv_cache && blockIdx.x == 0) {
              *reinterpret_cast<uint4*>(kb_ptr + static_cast<int64_t>(key) * kv_step + d_off) = kf[g];
              *reinterpret_cast<uint4*>(kb_ptr + static_cast<int64_t>(key) * kv_step + half + d_off) = kf[g + kHalfQg];
            }
          } else if (key < valid) {
            kf[g] = *reinterpret_cast<const uint4*>(kb_ptr + static_cast<int64_t>(key) * kv_step + d_off);
            kf[g + kHalfQg] = *reinterpret_cast<const uint4*>(kb_ptr + static_cast<int64_t>(key) * kv_step + half + d_off);
          }
        }
      } else {
#pragma unroll
        for (int g = 0; g < kQg; ++g) {
          kf[g] = make_uint4(0u, 0u, 0u, 0u);
          const int key = kbase + h;
          if (key >= prefix && key < valid) {
            kf[g] = rope_chunk(
                qkv_b + static_cast<size_t>(key - prefix) * qkv_dim + (Hq + kvh) * D + g * 32 + l * 8,
                rope_b + static_cast<size_t>(key - prefix) * D + g * 32 + l * 8);
            if (write_kv_cache && blockIdx.x == 0) {
              *reinterpret_cast<uint4*>(kb_ptr + static_cast<int64_t>(key) * kv_step + g * 32 + l * 8) = kf[g];
            }
          } else if (key < valid) {
            kf[g] = *reinterpret_cast<const uint4*>(kb_ptr + static_cast<int64_t>(key) * kv_step + g * 32 + l * 8);
          }
        }
      }
#pragma unroll
      for (int g = 0; g < kQg; ++g) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const uint32_t* f = sQ + g * 256 + j * 128 + lane;
          const uint32_t af[4] = {f[0], f[32], f[64], f[96]};
          mma16816(sc[s], af, j == 0 ? kf[g].x : kf[g].z, j == 0 ? kf[g].y : kf[g].w);
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) sc[s][i] *= scale;
      const int kr0 = prefix + (q0 + h) / G;
      const int kr1 = prefix + (q0 + h + 8) / G;
      const int kk0 = kbase + 2 * l;
      const int kk1 = kk0 + 1;
      if (kk0 < valid && (!causal || kk0 <= kr0)) m0 = fmaxf(m0, sc[s][0]); else sc[s][0] = -CUDART_INF_F;
      if (kk1 < valid && (!causal || kk1 <= kr0)) m0 = fmaxf(m0, sc[s][1]); else sc[s][1] = -CUDART_INF_F;
      if (kk0 < valid && (!causal || kk0 <= kr1)) m1 = fmaxf(m1, sc[s][2]); else sc[s][2] = -CUDART_INF_F;
      if (kk1 < valid && (!causal || kk1 <= kr1)) m1 = fmaxf(m1, sc[s][3]); else sc[s][3] = -CUDART_INF_F;
    }
  }
  m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
  m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
  m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
  m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
  if (l == 0) { stat[warp * 16 + h] = m0; stat[warp * 16 + h + 8] = m1; }
  __syncthreads();
  m0 = stat[h]; m1 = stat[h + 8];
#pragma unroll
  for (int w = 1; w < 8; ++w) { m0 = fmaxf(m0, stat[w * 16 + h]); m1 = fmaxf(m1, stat[w * 16 + h + 8]); }

  float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
  for (int s = 0; s < kMaxSub; ++s) {
    if (s < sub) {
      const float p0 = (m0 > -1e30f && sc[s][0] > -1e30f) ? expf(sc[s][0] - m0) : 0.0f;
      const float p1 = (m0 > -1e30f && sc[s][1] > -1e30f) ? expf(sc[s][1] - m0) : 0.0f;
      const float p2 = (m1 > -1e30f && sc[s][2] > -1e30f) ? expf(sc[s][2] - m1) : 0.0f;
      const float p3 = (m1 > -1e30f && sc[s][3] > -1e30f) ? expf(sc[s][3] - m1) : 0.0f;
      sP[s * kPWords + warp * 64 + lane] = pack_bf16(p0, p1);
      sP[s * kPWords + warp * 64 + 32 + lane] = pack_bf16(p2, p3);
      s0 += p0 + p1;
      s1 += p2 + p3;
    }
  }
  s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
  float* sums = stat + 8 * 16;
  if (l == 0) { sums[warp * 16 + h] = s0; sums[warp * 16 + h + 8] = s1; }
  cp_wait<0>();
  __syncthreads();
  s0 = sums[h]; s1 = sums[h + 8];
#pragma unroll
  for (int w = 1; w < 8; ++w) { s0 += sums[w * 16 + h]; s1 += sums[w * 16 + h + 8]; }

  float acc[kNtO / 8][4];
#pragma unroll
  for (int j = 0; j < kNtO / 8; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
#pragma unroll
  for (int s = 0; s < kMaxSub; ++s) {
    if (s < sub) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const uint32_t* p = sP + s * kPWords + (2 * ks) * 64 + lane;
        const uint32_t a0 = p[0], a1 = p[32], a2 = p[64], a3 = p[96];
#pragma unroll
        for (int j = 0; j < kNtO / 8; ++j) {
          const uint32_t addr = su32(sV + (s * kKb + ks * 16 + (lane & 15)) * kVStride + (warp * (kNtO / 8) + j) * 16);
          uint32_t b0, b1;
          ldsm2t(b0, b1, addr);
          const uint32_t af[4] = {a0, a1, a2, a3};
          mma16816(acc[j], af, b0, b1);
        }
      }
    }
  }

  const size_t tile_stride = static_cast<size_t>(gridDim.z * gridDim.x) * ctas * kPartial;
  const size_t tile_idx = (static_cast<size_t>(blockIdx.z) * gridDim.x + blockIdx.x) * ctas;
  (void)tile_stride;
  float* tile = partials + tile_idx * kPartial;
  float* part = tile + static_cast<size_t>(blockIdx.y) * kPartial;
#pragma unroll
  for (int j = 0; j < kNtO / 8; ++j) {
    const int dim = (warp * (kNtO / 8) + j) * 8 + 2 * l;
    *reinterpret_cast<float2*>(part + h * D + dim) = make_float2(acc[j][0], acc[j][1]);
    *reinterpret_cast<float2*>(part + (h + 8) * D + dim) = make_float2(acc[j][2], acc[j][3]);
  }
  if (warp == 0 && l == 0) {
    part[16 * D + h] = m0; part[16 * D + h + 8] = m1;
    part[16 * D + 16 + h] = s0; part[16 * D + 16 + h + 8] = s1;
  }

  __threadfence();
  cooperative_groups::this_cluster().sync();

  if (tid < 16) {
    float mb[kMaxCtas];
    float top = -CUDART_INF_F;
#pragma unroll
    for (int b_i = 0; b_i < kMaxCtas; ++b_i) {
      mb[b_i] = (b_i < ctas) ? tile[b_i * kPartial + 16 * D + tid] : -CUDART_INF_F;
      top = fmaxf(top, mb[b_i]);
    }
    float denom = 0.0f;
#pragma unroll
    for (int b_i = 0; b_i < kMaxCtas; ++b_i) {
      float w = 0.0f;
      if (b_i < ctas && mb[b_i] > -1e30f) {
        w = expf(mb[b_i] - top);
        denom += w * tile[b_i * kPartial + 16 * D + 16 + tid];
      }
      sW[tid * kWStride + b_i] = w;
    }
    sW[tid * kWStride + kMaxCtas] = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  }
  __syncthreads();

  for (int i = tid * ctas + static_cast<int>(blockIdx.y); i < 16 * (D / 4); i += kThreads * ctas) {
    const int r = i / (D / 4), d = (i % (D / 4)) * 4;
    if (q0 + r >= queries) continue;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
    for (int b_i = 0; b_i < kMaxCtas; ++b_i) {
      if (b_i < ctas) {
        const float w = sW[r * kWStride + b_i];
        const float4 v = *reinterpret_cast<const float4*>(tile + b_i * kPartial + r * D + d);
        o0 += w * v.x; o1 += w * v.y; o2 += w * v.z; o3 += w * v.w;
      }
    }
    const float inv = sW[r * kWStride + kMaxCtas];
    const int tok = (q0 + r) / G, qh = kvh * G + ((q0 + r) % G);
    const int64_t out_base = layout_bhsd
        ? ((static_cast<int64_t>(b) * Hq + qh) * rows + tok) * D
        : ((static_cast<int64_t>(b) * rows + tok) * Hq + qh) * D;
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(O + out_base + d);
    dst[0] = __floats2bfloat162_rn(o0 * inv, o1 * inv);
    dst[1] = __floats2bfloat162_rn(o2 * inv, o3 * inv);
  }
  pdl_trigger();
#else
  (void)qkv; (void)rope; (void)rope_sin; (void)K_cache; (void)V_cache; (void)O; (void)partials; (void)seqused;
  (void)B; (void)rows; (void)Hq; (void)Hkv; (void)kv_len; (void)prefix_len; (void)kv_stride;
  (void)scale; (void)sub; (void)causal; (void)layout_bhsd;
  (void)rotate_half; (void)cos_sin_full_dim; (void)cos_sin_is_batched; (void)write_kv_cache;
  __trap();
#endif
}

template <int D>
__global__ void __launch_bounds__(32) splitkv_finalize_kernel(
    const SplitKvLaunchDesc p, int layout_bhsd) {
  pdl_wait();
  const int idx = blockIdx.x;
  const int rows = p.G * p.M;
  const int total_rows = p.B * p.Hkv * rows;
  if (idx >= total_rows) {
    pdl_trigger();
    return;
  }
  const int lane = threadIdx.x & 31;
  const int R = idx % rows;
  const int tmp = idx / rows;
  const int h = tmp % p.Hkv;
  const int b = tmp / p.Hkv;
  const int tok = R / p.G;
  const int g = R % p.G;
  const int qh = h * p.G + g;

  const int64_t part0 = (static_cast<int64_t>(b) * p.Hkv + h) * p.nchunk;
  float Mmax = -CUDART_INF_F;
  for (int c = 0; c < p.nchunk; ++c) {
    const float2 ml = p.ws_ml[(part0 + c) * rows + R];
    if (ml.y > 0.0f) Mmax = fmaxf(Mmax, ml.x);
  }

  constexpr int kPass = D / 32;
  float acc[kPass];
#pragma unroll
  for (int i = 0; i < kPass; ++i) acc[i] = 0.0f;
  float Lsum = 0.0f;
  for (int c = 0; c < p.nchunk; ++c) {
    const float2 ml = p.ws_ml[(part0 + c) * rows + R];
    if (ml.y > 0.0f) {
      const float scale = fexp2(ml.x - Mmax);
      Lsum += scale * ml.y;
      const float* po = p.ws_o + ((part0 + c) * rows + R) * D;
#pragma unroll
      for (int i = 0; i < kPass; ++i) {
        acc[i] += scale * po[i * 32 + lane];
      }
    }
  }
  const float inv = (Lsum > 0.0f) ? (1.0f / Lsum) : 0.0f;
#pragma unroll
  for (int i = 0; i < kPass; ++i) acc[i] *= inv;

  if (p.out_quant == LASER_PRECISION_MXFP8 && p.out_scale != nullptr) {
    // 1x32 E8M0 per warp (32 lanes = 1 block of 32) or kPass blocks
    const int64_t out_row = static_cast<int64_t>(b) * p.M + tok;
    const int64_t out_col0 = static_cast<int64_t>(qh) * D;
    const int64_t num_k_blks = (static_cast<int64_t>(p.Hq) * D) >> 5;
    auto* out_fp8 = static_cast<__nv_fp8_e4m3*>(p.out);
    if constexpr (kPass == 1) {
      // D=32 not used, D=64->2, D=128->4, D=256->8
    }
    // Each pass i covers elements [i*32 .. i*32+31] -> exact 1x32 MXFP8 block!
#pragma unroll
    for (int i = 0; i < kPass; ++i) {
      float amax = fabsf(acc[i]);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      const uint8_t e8 = amax_to_e8m0_ceil(amax);
      const float inv_s = 1.0f / exp2f(static_cast<float>(static_cast<int>(e8) - 127));
      const float qv = fminf(fmaxf(acc[i] * inv_s, -448.0f), 448.0f);
      out_fp8[out_row * (p.Hq * D) + out_col0 + i * 32 + lane] = __nv_fp8_e4m3(qv);
      if (lane == 0) {
        const int64_t k_blk = (out_col0 >> 5) + i;
        p.out_scale[out_row * num_k_blks + k_blk] = e8;
      }
    }
  } else {
    auto* out_bf16 = static_cast<__nv_bfloat16*>(p.out);
    const int64_t out_base = layout_bhsd
                                 ? ((static_cast<int64_t>(b) * p.Hq + qh) * p.M + tok) * D
                                 : ((static_cast<int64_t>(b) * p.M + tok) * p.Hq + qh) * D;
#pragma unroll
    for (int i = 0; i < kPass; ++i) {
      out_bf16[out_base + i * 32 + lane] = __float2bfloat16_rn(acc[i]);
    }
  }
  __syncthreads();
  pdl_trigger();
}

// ============================================================================
// 2. Prefill / ViT Attention (head_dim=72 native + general BF16 + FP8 Causal GQA)
// ============================================================================

__global__ void __launch_bounds__(128, 2) vit_d72_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ o,
    int L, int H, int64_t qkv_row_stride, int64_t head_stride, int64_t batch_stride,
    float scale) {
  constexpr int kHD = 72;
  constexpr int kHDP = 88;
  constexpr int kHPV = 72;
  constexpr int kBM = 128;
  constexpr int kBN = 64;
  constexpr int kWarps = 4;
  constexpr int kThreads = kWarps * 32;
  constexpr int kMI = 2;
  constexpr int kNDP = kBN + 8;
  constexpr int kNDI = 9;
  constexpr int kNNI = kBN / 8;
  constexpr int kNKI = kHDP / 16;
  constexpr int kNKK = kBN / 16;

  extern __shared__ __align__(16) __nv_bfloat16 vit_smem[];
  __nv_bfloat16* Qs = vit_smem;
  __nv_bfloat16* Ks = Qs + kBM * kHDP;
  __nv_bfloat16* Vraw = Ks + kBN * kHDP;
  __nv_bfloat16* Vt = Qs;  // aliases Q after prologue

  const int z = blockIdx.z;
  const int head = blockIdx.y;
  const int qt = blockIdx.x;
  const int q_base = qt * kBM;

  const size_t base = static_cast<size_t>(z) * batch_stride + static_cast<size_t>(head) * head_stride;
  const __nv_bfloat16* qp = q + base;
  const __nv_bfloat16* kp = k + base;
  const __nv_bfloat16* vp = v + base;
  __nv_bfloat16* op = o + base;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tt = lane & 3;

  pdl_wait();

  for (int i = tid; i < kBM * (kHDP - kHD); i += kThreads) {
    Qs[(i / (kHDP - kHD)) * kHDP + kHD + (i % (kHDP - kHD))] = __float2bfloat16(0.0f);
  }
  for (int i = tid; i < kBN * (kHDP - kHD); i += kThreads) {
    Ks[(i / (kHDP - kHD)) * kHDP + kHD + (i % (kHDP - kHD))] = __float2bfloat16(0.0f);
  }

  auto load_rows = [&](__nv_bfloat16* dst, const __nv_bfloat16* src, int row0, int nrows, int dst_stride) {
    constexpr int kChunks = kHD * 2 / 16;  // 9
    for (int idx = tid; idx < nrows * kChunks; idx += kThreads) {
      const int r = idx / kChunks;
      const int c = idx % kChunks;
      const int gr = row0 + r;
      const int sr = (gr < L) ? gr : (L - 1);
      cp_async16_ca(dst + r * dst_stride + c * 8, src + static_cast<size_t>(sr) * qkv_row_stride + c * 8);
    }
  };

  load_rows(Qs, qp, q_base, kBM, kHDP);
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  const int qrow0 = warp * 32;
  uint32_t qreg[kMI][kNKI][4];
#pragma unroll
  for (int mi = 0; mi < kMI; ++mi) {
#pragma unroll
    for (int ks = 0; ks < kNKI; ++ks) {
      const int ko = ks * 16;
      const int r0 = qrow0 + mi * 16 + g;
      const int r1 = r0 + 8;
      qreg[mi][ks][0] = *reinterpret_cast<const uint32_t*>(&Qs[r0 * kHDP + ko + 2 * tt]);
      qreg[mi][ks][1] = *reinterpret_cast<const uint32_t*>(&Qs[r1 * kHDP + ko + 2 * tt]);
      qreg[mi][ks][2] = *reinterpret_cast<const uint32_t*>(&Qs[r0 * kHDP + ko + 8 + 2 * tt]);
      qreg[mi][ks][3] = *reinterpret_cast<const uint32_t*>(&Qs[r1 * kHDP + ko + 8 + 2 * tt]);
    }
  }
  __syncthreads();

  float Oc[kMI][kNDI][4];
  float mi0[kMI], mi1[kMI], li0[kMI], li1[kMI];
#pragma unroll
  for (int mi = 0; mi < kMI; ++mi) {
    mi0[mi] = mi1[mi] = -1e30f;
    li0[mi] = li1[mi] = 0.0f;
#pragma unroll
    for (int nd = 0; nd < kNDI; ++nd) Oc[mi][nd][0] = Oc[mi][nd][1] = Oc[mi][nd][2] = Oc[mi][nd][3] = 0.0f;
  }

  const int n_tiles = (L + kBN - 1) / kBN;
  for (int kv = 0; kv < n_tiles; ++kv) {
    load_rows(Ks, kp, kv * kBN, kBN, kHDP);
    load_rows(Vraw, vp, kv * kBN, kBN, kHPV);
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    const int npair = (kBN / 2) * (kHD / 2);
    for (int idx = tid; idx < npair; idx += kThreads) {
      const int kp2 = idx / (kHD / 2);
      const int dp2 = idx % (kHD / 2);
      const int k0 = kp2 * 2;
      const int d0 = dp2 * 2;
      const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&Vraw[k0 * kHPV + d0]);
      const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&Vraw[(k0 + 1) * kHPV + d0]);
      const uint32_t o0 = (u0 & 0xFFFFu) | ((u1 & 0xFFFFu) << 16);
      const uint32_t o1 = (u0 >> 16) | (u1 & 0xFFFF0000u);
      *reinterpret_cast<uint32_t*>(&Vt[(d0 + 0) * kNDP + k0]) = o0;
      *reinterpret_cast<uint32_t*>(&Vt[(d0 + 1) * kNDP + k0]) = o1;
    }
    __syncthreads();

    float C[kMI][kNNI][4];
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
      for (int nb = 0; nb < kNNI; ++nb) C[mi][nb][0] = C[mi][nb][1] = C[mi][nb][2] = C[mi][nb][3] = 0.0f;

#pragma unroll
    for (int ks = 0; ks < kNKI; ++ks) {
#pragma unroll
      for (int nb = 0; nb < kNNI; ++nb) {
        const int n = nb * 8;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Ks[(n + g) * kHDP + ks * 16 + 2 * tt]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Ks[(n + g) * kHDP + ks * 16 + 8 + 2 * tt]);
#pragma unroll
        for (int mi = 0; mi < kMI; ++mi) {
          mma16816(C[mi][nb], qreg[mi][ks], b0, b1);
        }
      }
    }

    if (kv == n_tiles - 1 && (L % kBN) != 0) {
      const int lim = L - kv * kBN;
#pragma unroll
      for (int nb = 0; nb < kNNI; ++nb) {
        const int c0 = nb * 8 + 2 * tt;
        const int c1 = c0 + 1;
#pragma unroll
        for (int mi = 0; mi < kMI; ++mi) {
          if (c0 >= lim) { C[mi][nb][0] = -1e30f; C[mi][nb][2] = -1e30f; }
          if (c1 >= lim) { C[mi][nb][1] = -1e30f; C[mi][nb][3] = -1e30f; }
        }
      }
    }

#pragma unroll
    for (int mi = 0; mi < kMI; ++mi) {
      float mt0 = -1e30f, mt1 = -1e30f;
#pragma unroll
      for (int nb = 0; nb < kNNI; ++nb) {
        mt0 = fmaxf(mt0, fmaxf(C[mi][nb][0], C[mi][nb][1]));
        mt1 = fmaxf(mt1, fmaxf(C[mi][nb][2], C[mi][nb][3]));
      }
      mt0 *= scale;
      mt1 *= scale;
      mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
      mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
      const float mn0 = fmaxf(mi0[mi], mt0);
      const float mn1 = fmaxf(mi1[mi], mt1);
      const float corr0 = __expf(mi0[mi] - mn0);
      const float corr1 = __expf(mi1[mi] - mn1);
      float lt0 = 0.0f, lt1 = 0.0f;
#pragma unroll
      for (int nb = 0; nb < kNNI; ++nb) {
        C[mi][nb][0] = __expf(C[mi][nb][0] * scale - mn0);
        C[mi][nb][1] = __expf(C[mi][nb][1] * scale - mn0);
        lt0 += C[mi][nb][0] + C[mi][nb][1];
        C[mi][nb][2] = __expf(C[mi][nb][2] * scale - mn1);
        C[mi][nb][3] = __expf(C[mi][nb][3] * scale - mn1);
        lt1 += C[mi][nb][2] + C[mi][nb][3];
      }
      lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1);
      lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
      lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1);
      lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
      li0[mi] = li0[mi] * corr0 + lt0;
      li1[mi] = li1[mi] * corr1 + lt1;
      mi0[mi] = mn0;
      mi1[mi] = mn1;
#pragma unroll
      for (int nd = 0; nd < kNDI; ++nd) {
        Oc[mi][nd][0] *= corr0; Oc[mi][nd][1] *= corr0;
        Oc[mi][nd][2] *= corr1; Oc[mi][nd][3] *= corr1;
      }
    }

#pragma unroll
    for (int kb = 0; kb < kNKK; ++kb) {
      const int ko = kb * 16;
      uint32_t b0[kNDI], b1[kNDI];
#pragma unroll
      for (int nd = 0; nd < kNDI; ++nd) {
        const int n = nd * 8 + g;
        b0[nd] = *reinterpret_cast<const uint32_t*>(&Vt[n * kNDP + ko + 2 * tt]);
        b1[nd] = *reinterpret_cast<const uint32_t*>(&Vt[n * kNDP + ko + 8 + 2 * tt]);
      }
#pragma unroll
      for (int mi = 0; mi < kMI; ++mi) {
        const uint32_t a[4] = {
            pack_bf16(C[mi][2 * kb][0], C[mi][2 * kb][1]),
            pack_bf16(C[mi][2 * kb][2], C[mi][2 * kb][3]),
            pack_bf16(C[mi][2 * kb + 1][0], C[mi][2 * kb + 1][1]),
            pack_bf16(C[mi][2 * kb + 1][2], C[mi][2 * kb + 1][3])};
#pragma unroll
        for (int nd = 0; nd < kNDI; ++nd) {
          mma16816(Oc[mi][nd], a, b0[nd], b1[nd]);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < kMI; ++mi) {
    const float inv0 = 1.0f / li0[mi];
    const float inv1 = 1.0f / li1[mi];
    const int r0 = q_base + qrow0 + mi * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int nd = 0; nd < kNDI; ++nd) {
      const int col = nd * 8 + 2 * tt;
      if (r0 < L) {
        *reinterpret_cast<uint32_t*>(&op[static_cast<size_t>(r0) * qkv_row_stride + col]) =
            pack_bf16(Oc[mi][nd][0] * inv0, Oc[mi][nd][1] * inv0);
      }
      if (r1 < L) {
        *reinterpret_cast<uint32_t*>(&op[static_cast<size_t>(r1) * qkv_row_stride + col]) =
            pack_bf16(Oc[mi][nd][2] * inv1, Oc[mi][nd][3] * inv1);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

// Persistent Stream-K head_dim=72 non-causal ViT attention (kLd=88, kKT=64, kQT=64, FP16 P@V)
struct Vit72StreamkDesc {
  const __nv_bfloat16* q;
  const __nv_bfloat16* k;
  const __nv_bfloat16* v;
  void* out;
  const float* fp8_scale;
  int batch, L, H, qtiles, ktiles, units, share;
  int64_t row_stride, head_stride, batch_stride;
  float scale_log2;
  float* o_part;
  float* ml_part;
  int* counters;
};

__global__ void __launch_bounds__(128, 2) vit_attn72_streamk_kernel(
    const __grid_constant__ Vit72StreamkDesc p, int out_is_fp8) {
  constexpr int kHd = 72, kLd = 88, kKT = 64, kThr = 128, kQT = 64;
  constexpr int kNO = kHd / 8;
  constexpr size_t kSmV = static_cast<size_t>(kKT) * kLd * 2 * 2;
  constexpr int kVChunks = kKT * (kHd / 8), kVPer = (kVChunks + kThr - 1) / kThr;

  extern __shared__ __align__(16) uint8_t smem[];
  __nv_bfloat16* sK = reinterpret_cast<__nv_bfloat16*>(smem);
  __half* sV = reinterpret_cast<__half*>(sK + kKT * kLd);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
  const int c = blockIdx.x, share = p.share;

  pdl_wait();

  for (int i = tid; i < kKT * (kLd - kHd); i += kThr) {
    const int r = i / (kLd - kHd), cc = kHd + i % (kLd - kHd);
    sK[r * kLd + cc] = __float2bfloat16(0.0f);
  }
  auto bf16_to_h2 = [](uint32_t w) -> uint32_t {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
    const __half2 h = __floats2half2_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&h);
  };
  auto mma_f16 = [](uint32_t cc[2], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(cc[0]), "+r"(cc[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  };

  int u = c * share;
  const int u_end = min(u + share, p.units);
  while (u < u_end) {
    const int item = u / p.ktiles, t_begin = u % p.ktiles;
    const int t_end = min(p.ktiles, t_begin + (u_end - u));
    const int img = item / (p.H * p.qtiles), rem = item % (p.H * p.qtiles);
    const int head = rem / p.qtiles, qt = rem % p.qtiles;
    const size_t base = static_cast<size_t>(img) * p.batch_stride + static_cast<size_t>(head) * p.head_stride;
    const __nv_bfloat16* qp = p.q + base;
    const __nv_bfloat16* kp = p.k + base;
    const __nv_bfloat16* vp = p.v + base;
    const int r0 = qt * kQT + warp * 16;
    const int ra = r0 + g, rb = r0 + g + 8;
    __syncthreads();

    auto load_k = [&](int t) {
      for (int e = tid; e < kKT * (kHd / 8); e += kThr) {
        const int r = e / (kHd / 8), c8 = (e % (kHd / 8)) * 8, key = t * kKT + r;
        if (key < p.L) cp_async16(su32(sK + r * kLd + c8), kp + static_cast<size_t>(key) * p.row_stride + c8);
        else *reinterpret_cast<uint4*>(sK + r * kLd + c8) = make_uint4(0u, 0u, 0u, 0u);
      }
    };
    uint4 vreg[kVPer];
    auto load_v = [&](int t) {
#pragma unroll
      for (int i = 0; i < kVPer; ++i) {
        const int e = tid + i * kThr, r = e / (kHd / 8), c8 = (e % (kHd / 8)) * 8, key = t * kKT + r;
        vreg[i] = (e < kVChunks && key < p.L)
                      ? *reinterpret_cast<const uint4*>(vp + static_cast<size_t>(key) * p.row_stride + c8)
                      : make_uint4(0u, 0u, 0u, 0u);
      }
    };
    auto store_v = [&]() {
#pragma unroll
      for (int i = 0; i < kVPer; ++i) {
        const int e = tid + i * kThr, r = e / (kHd / 8), c8 = (e % (kHd / 8)) * 8;
        if (e < kVChunks) {
          const uint32_t w[4] = {vreg[i].x, vreg[i].y, vreg[i].z, vreg[i].w};
          uint4 y;
          uint32_t* yy = reinterpret_cast<uint32_t*>(&y);
#pragma unroll
          for (int q_i = 0; q_i < 4; ++q_i) yy[q_i] = bf16_to_h2(w[q_i]);
          *reinterpret_cast<uint4*>(sV + r * kLd + c8) = y;
        }
      }
    };

    uint32_t qa[5][4];
    {
      const bool va = ra < p.L, vb = rb < p.L;
      const __nv_bfloat16* q0 = qp + static_cast<size_t>(va ? ra : 0) * p.row_stride + 2 * tq;
      const __nv_bfloat16* q1 = qp + static_cast<size_t>(vb ? rb : 0) * p.row_stride + 2 * tq;
#pragma unroll
      for (int ks = 0; ks < 5; ++ks) {
        const int d0 = ks * 16, d1 = ks * 16 + 8;
        qa[ks][0] = va ? *reinterpret_cast<const uint32_t*>(q0 + d0) : 0u;
        qa[ks][1] = vb ? *reinterpret_cast<const uint32_t*>(q1 + d0) : 0u;
        qa[ks][2] = (va && d1 < kHd) ? *reinterpret_cast<const uint32_t*>(q0 + d1) : 0u;
        qa[ks][3] = (vb && d1 < kHd) ? *reinterpret_cast<const uint32_t*>(q1 + d1) : 0u;
      }
    }
    load_k(t_begin);
    cp_commit();
    float o[kNO][4];
#pragma unroll
    for (int n = 0; n < kNO; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;

    for (int t = t_begin; t < t_end; ++t) {
      cp_wait<0>();
      __syncthreads();
      load_v(t);
      float s[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
      for (int ks = 0; ks < 5; ++ks) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t b_f[4];
          ldsm4(b_f, su32(sK + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * kLd + ks * 16 + ((lane >> 3) & 1) * 8));
          mma16816(s[2 * np], qa[ks], b_f[0], b_f[1]);
          mma16816(s[2 * np + 1], qa[ks], b_f[2], b_f[3]);
        }
      }
      const int k0 = t * kKT;
      const bool edge = (k0 + kKT > p.L);
      float mx0 = -CUDART_INF_F, mx1 = -CUDART_INF_F;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          float x = s[nt][e] * p.scale_log2;
          if (edge && k0 + nt * 8 + 2 * tq + (e & 1) >= p.L) x = -CUDART_INF_F;
          s[nt][e] = x;
          if (e < 2) mx0 = fmaxf(mx0, x);
          else mx1 = fmaxf(mx1, x);
        }
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      const float n0 = fmaxf(m0, mx0), n1 = fmaxf(m1, mx1);
      const float a0 = (m0 > -1e30f) ? exp2f(m0 - n0) : 0.0f;
      const float a1 = (m1 > -1e30f) ? exp2f(m1 - n1) : 0.0f;
      m0 = n0; m1 = n1;
      float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        s[nt][0] = exp2f(s[nt][0] - n0);
        s[nt][1] = exp2f(s[nt][1] - n0);
        s[nt][2] = exp2f(s[nt][2] - n1);
        s[nt][3] = exp2f(s[nt][3] - n1);
        sum0 += s[nt][0] + s[nt][1];
        sum1 += s[nt][2] + s[nt][3];
      }
      l0 = l0 * a0 + sum0;
      l1 = l1 * a1 + sum1;
#pragma unroll
      for (int n = 0; n < kNO; ++n) { o[n][0] *= a0; o[n][1] *= a0; o[n][2] *= a1; o[n][3] *= a1; }
      uint32_t pa[4][4];
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        auto h2 = [](float x, float y) -> uint32_t {
          const __half2 v = __floats2half2_rn(x, y);
          return *reinterpret_cast<const uint32_t*>(&v);
        };
        pa[kk][0] = h2(s[2 * kk][0], s[2 * kk][1]);
        pa[kk][1] = h2(s[2 * kk][2], s[2 * kk][3]);
        pa[kk][2] = h2(s[2 * kk + 1][0], s[2 * kk + 1][1]);
        pa[kk][3] = h2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
      }
      store_v();
      __syncthreads();
      if (t + 1 < t_end) load_k(t + 1);
      cp_commit();
      uint32_t ch[kNO][2];
#pragma unroll
      for (int n = 0; n < kNO; ++n) ch[n][0] = ch[n][1] = 0u;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t b_f[4];
          ldsm4t(b_f, su32(sV + (kk * 16 + (lane & 15)) * kLd + np * 16 + (lane >> 4) * 8));
          mma_f16(ch[2 * np], pa[kk], b_f[0], b_f[1]);
          mma_f16(ch[2 * np + 1], pa[kk], b_f[2], b_f[3]);
        }
        uint32_t b0, b1;
        ldsm2t(b0, b1, su32(sV + (kk * 16 + (lane & 15)) * kLd + 64));
        mma_f16(ch[8], pa[kk], b0, b1);
      }
#pragma unroll
      for (int n = 0; n < kNO; ++n) {
        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&ch[n][0]));
        const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&ch[n][1]));
        o[n][0] += lo.x; o[n][1] += lo.y;
        o[n][2] += hi.x; o[n][3] += hi.y;
      }
    }
    cp_wait<0>();
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);

    auto write_rows = [&](float i0, float i1) {
      const bool wa = ra < p.L, wb = rb < p.L;
      const size_t obase = static_cast<size_t>(img) * p.batch_stride + static_cast<size_t>(head) * p.head_stride;
      if (out_is_fp8 && p.fp8_scale != nullptr) {
        const float qi = 1.0f / p.fp8_scale[0];
        auto* q8 = static_cast<__nv_fp8_e4m3*>(p.out) + obase;
#pragma unroll
        for (int n = 0; n < kNO; ++n) {
          const int d = n * 8 + 2 * tq;
          const __nv_bfloat162 b0 = __floats2bfloat162_rn(o[n][0] * i0, o[n][1] * i0);
          const __nv_bfloat162 b1 = __floats2bfloat162_rn(o[n][2] * i1, o[n][3] * i1);
          if (wa) {
            uint8_t fp[2] = {__nv_fp8_e4m3(fminf(fmaxf(__low2float(b0) * qi, -448.f), 448.f)).__x,
                             __nv_fp8_e4m3(fminf(fmaxf(__high2float(b0) * qi, -448.f), 448.f)).__x};
            *reinterpret_cast<uint16_t*>(q8 + static_cast<size_t>(ra) * p.row_stride + d) =
                *reinterpret_cast<uint16_t*>(fp);
          }
          if (wb) {
            uint8_t fp[2] = {__nv_fp8_e4m3(fminf(fmaxf(__low2float(b1) * qi, -448.f), 448.f)).__x,
                             __nv_fp8_e4m3(fminf(fmaxf(__high2float(b1) * qi, -448.f), 448.f)).__x};
            *reinterpret_cast<uint16_t*>(q8 + static_cast<size_t>(rb) * p.row_stride + d) =
                *reinterpret_cast<uint16_t*>(fp);
          }
        }
      } else {
        auto* op = static_cast<__nv_bfloat16*>(p.out) + obase;
#pragma unroll
        for (int n = 0; n < kNO; ++n) {
          const int d = n * 8 + 2 * tq;
          if (wa) *reinterpret_cast<uint32_t*>(op + static_cast<size_t>(ra) * p.row_stride + d) = pack_bf16(o[n][0] * i0, o[n][1] * i0);
          if (wb) *reinterpret_cast<uint32_t*>(op + static_cast<size_t>(rb) * p.row_stride + d) = pack_bf16(o[n][2] * i1, o[n][3] * i1);
        }
      }
    };

    if (t_begin == 0 && t_end == p.ktiles) {
      write_rows(1.0f / l0, 1.0f / l1);
    } else {
      const int its = item * p.ktiles;
      const int first_c = its / share, last_c = (its + p.ktiles - 1) / share;
      const size_t sl = static_cast<size_t>(c) * 2 + (c * share >= its ? 0 : 1);
      const size_t j0 = sl * kQT + warp * 16 + g, j1 = j0 + 8;
#pragma unroll
      for (int n = 0; n < kNO; ++n) {
        const int d = n * 8 + 2 * tq;
        *reinterpret_cast<float2*>(p.o_part + j0 * kHd + d) = make_float2(o[n][0], o[n][1]);
        *reinterpret_cast<float2*>(p.o_part + j1 * kHd + d) = make_float2(o[n][2], o[n][3]);
      }
      if (tq == 0) {
        *reinterpret_cast<float2*>(p.ml_part + j0 * 2) = make_float2(m0, l0);
        *reinterpret_cast<float2*>(p.ml_part + j1 * 2) = make_float2(m1, l1);
      }
      __threadfence();
      __syncthreads();
      int* flag = reinterpret_cast<int*>(smem + kSmV);
      if (tid == 0) *flag = (atomicAdd(p.counters + item, 1) == (last_c - first_c));
      __syncthreads();
      if (*flag) {
        __threadfence();
        float M0 = -CUDART_INF_F, M1 = -CUDART_INF_F;
        for (int cc = first_c; cc <= last_c; ++cc) {
          const size_t s2 = static_cast<size_t>(cc) * 2 + (cc * share >= its ? 0 : 1);
          const size_t i0_ = s2 * kQT + warp * 16 + g, i1_ = i0_ + 8;
          M0 = fmaxf(M0, __ldcg(p.ml_part + i0_ * 2));
          M1 = fmaxf(M1, __ldcg(p.ml_part + i1_ * 2));
        }
        float L0 = 0.0f, L1 = 0.0f;
#pragma unroll
        for (int n = 0; n < kNO; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
        for (int cc = first_c; cc <= last_c; ++cc) {
          const size_t s2 = static_cast<size_t>(cc) * 2 + (cc * share >= its ? 0 : 1);
          const size_t i0_ = s2 * kQT + warp * 16 + g, i1_ = i0_ + 8;
          const float wa_ = exp2f(__ldcg(p.ml_part + i0_ * 2) - M0);
          const float wb_ = exp2f(__ldcg(p.ml_part + i1_ * 2) - M1);
          L0 += wa_ * __ldcg(p.ml_part + i0_ * 2 + 1);
          L1 += wb_ * __ldcg(p.ml_part + i1_ * 2 + 1);
#pragma unroll
          for (int n = 0; n < kNO; ++n) {
            const float2 x = __ldcg(reinterpret_cast<const float2*>(p.o_part + i0_ * kHd + n * 8 + 2 * tq));
            const float2 y = __ldcg(reinterpret_cast<const float2*>(p.o_part + i1_ * kHd + n * 8 + 2 * tq));
            o[n][0] += wa_ * x.x; o[n][1] += wa_ * x.y;
            o[n][2] += wb_ * y.x; o[n][3] += wb_ * y.y;
          }
        }
        write_rows(1.0f / L0, 1.0f / L1);
        if (tid == 0) p.counters[item] = 0;
      }
    }
    u += t_end - t_begin;
  }
  __syncthreads();
  pdl_trigger();
}

// Upgraded FP8 Causal GQA FlashAttention (QT=128, KT=64, 8 warps, LPT, BSHD/BHSD, optional Fp4Out)
template <bool Fp4Out>
__global__ void __launch_bounds__(256, 1) fmha_fp8_causal_gqa_128_kernel(
    const __nv_fp8_e4m3* __restrict__ Q,
    const __nv_fp8_e4m3* __restrict__ K,
    const __nv_fp8_e4m3* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    uint8_t* __restrict__ o_fp4,
    uint8_t* __restrict__ o_sf,
    float scale,
    int L,
    int Hq,
    int Hkv,
    int layout_bhsd) {
  constexpr int QT = 128, KT = 64, WARPS = 8;
  constexpr int kHeadDim = 128, kDBlk = 16, kNBlk = 8, kVtPad = KT + 8, kXor = 3;
  constexpr float kPScale = 64.0f;

  extern __shared__ __align__(16) uint8_t fmha_smem[];
  uint8_t* Qs = fmha_smem;
  uint8_t* Ks0 = Qs + QT * kHeadDim;
  uint8_t* Ks1 = Ks0 + KT * kHeadDim;
  uint8_t* Vt = Ks1 + KT * kHeadDim;
  uint8_t* Vraw = Vt + kHeadDim * kVtPad;

  const int b = blockIdx.z;
  const int head = blockIdx.x;
  const int qt = gridDim.y - 1 - blockIdx.y;
  const int kvh = head / (Hq / Hkv);
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, g = lane >> 2, tt = lane & 3;
  const int q_base = qt * QT;

  pdl_wait();

  const int64_t q_row_s = layout_bhsd ? kHeadDim : static_cast<int64_t>(Hq) * kHeadDim;
  const int64_t q_head_s = layout_bhsd ? static_cast<int64_t>(L) * kHeadDim : kHeadDim;
  const int64_t k_row_s = layout_bhsd ? kHeadDim : static_cast<int64_t>(Hkv) * kHeadDim;
  const int64_t k_head_s = layout_bhsd ? static_cast<int64_t>(L) * kHeadDim : kHeadDim;

  const uint8_t* Qb = reinterpret_cast<const uint8_t*>(Q) + static_cast<size_t>(b) * L * Hq * kHeadDim + static_cast<size_t>(head) * q_head_s;
  const uint8_t* Kb = reinterpret_cast<const uint8_t*>(K) + static_cast<size_t>(b) * L * Hkv * kHeadDim + static_cast<size_t>(kvh) * k_head_s;
  const uint8_t* Vb = reinterpret_cast<const uint8_t*>(V) + static_cast<size_t>(b) * L * Hkv * kHeadDim + static_cast<size_t>(kvh) * k_head_s;

  auto sw = [](int row, int col) -> int {
    return row * kHeadDim + (((col >> 4) ^ (row & 7)) << 4) + (col & 15);
  };

  for (int j = t; j < QT * kHeadDim / 16; j += WARPS * 32) {
    const int r = j / (kHeadDim / 16), c = j % (kHeadDim / 16);
    const int gr = (q_base + r) < L ? (q_base + r) : (L - 1);
    reinterpret_cast<uint4*>(Qs)[r * (kHeadDim / 16) + (c ^ (r & 7))] =
        *reinterpret_cast<const uint4*>(&Qb[static_cast<size_t>(gr) * q_row_s + c * 16]);
  }

  const int qrow0 = warp * 16;
  float Oc[kDBlk][4] = {};
  float mi0 = -1e30f, mi1 = -1e30f, li0 = 0.0f, li1 = 0.0f;

  auto load_raw = [&](int kv) {
    const int kb = kv * KT;
    uint8_t* Kbuf = (kv & 1) ? Ks1 : Ks0;
    for (int j = t; j < KT * kHeadDim / 16; j += WARPS * 32) {
      const int k = j / (kHeadDim / 16), c = j % (kHeadDim / 16);
      const int gk = (kb + k) < L ? (kb + k) : (L - 1);
      cp_async16_ca(&Kbuf[k * kHeadDim + ((c ^ (k & 7)) << 4)], &Kb[static_cast<size_t>(gk) * k_row_s + c * 16]);
      cp_async16_ca(&Vraw[k * kHeadDim + c * 16], &Vb[static_cast<size_t>(gk) * k_row_s + c * 16]);
    }
  };
  auto stage_v = [&]() {
    for (int j = t; j < (KT / 4) * (kHeadDim / 4); j += WARPS * 32) {
      const int sg = j / (kHeadDim / 4), dt = j % (kHeadDim / 4), s0 = sg * 4, d0 = dt * 4;
      const int q = sg & 7, ka = (s0 & ~31) + 16 * (q >> 2) + 2 * (q & 3);
      const uint32_t r0 = *reinterpret_cast<const uint32_t*>(&Vraw[(ka + 0) * kHeadDim + d0]);
      const uint32_t r1 = *reinterpret_cast<const uint32_t*>(&Vraw[(ka + 1) * kHeadDim + d0]);
      const uint32_t r2 = *reinterpret_cast<const uint32_t*>(&Vraw[(ka + 8) * kHeadDim + d0]);
      const uint32_t r3 = *reinterpret_cast<const uint32_t*>(&Vraw[(ka + 9) * kHeadDim + d0]);
      *reinterpret_cast<uint32_t*>(&Vt[(d0 + 0) * kVtPad + ((((s0 >> 4) ^ ((d0 + 0) & kXor)) << 4) + (s0 & 15))]) =
          (r0 & 0xFF) | ((r1 & 0xFF) << 8) | ((r2 & 0xFF) << 16) | ((r3 & 0xFF) << 24);
      *reinterpret_cast<uint32_t*>(&Vt[(d0 + 1) * kVtPad + ((((s0 >> 4) ^ ((d0 + 1) & kXor)) << 4) + (s0 & 15))]) =
          ((r0 >> 8) & 0xFF) | (((r1 >> 8) & 0xFF) << 8) | (((r2 >> 8) & 0xFF) << 16) | (((r3 >> 8) & 0xFF) << 24);
      *reinterpret_cast<uint32_t*>(&Vt[(d0 + 2) * kVtPad + ((((s0 >> 4) ^ ((d0 + 2) & kXor)) << 4) + (s0 & 15))]) =
          ((r0 >> 16) & 0xFF) | (((r1 >> 16) & 0xFF) << 8) | (((r2 >> 16) & 0xFF) << 16) | (((r3 >> 16) & 0xFF) << 24);
      *reinterpret_cast<uint32_t*>(&Vt[(d0 + 3) * kVtPad + ((((s0 >> 4) ^ ((d0 + 3) & kXor)) << 4) + (s0 & 15))]) =
          ((r0 >> 24) & 0xFF) | (((r1 >> 24) & 0xFF) << 8) | (((r2 >> 24) & 0xFF) << 16) | (((r3 >> 24) & 0xFF) << 24);
    }
  };

  load_raw(0);
  cp_commit();
  const int max_kv = min(2 * qt + 1, (L + KT - 1) / KT - 1);
  for (int kv = 0; kv <= max_kv; ++kv) {
    cp_wait<0>();
    __syncthreads();
    float C[kNBlk][4] = {};
#pragma unroll
    for (int ks = 0; ks < kHeadDim / 32; ++ks) {
      const int ko = ks * 32;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[sw(qrow0 + g, ko + tt * 4)]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[sw(qrow0 + g + 8, ko + tt * 4)]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[sw(qrow0 + g, ko + 16 + tt * 4)]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[sw(qrow0 + g + 8, ko + 16 + tt * 4)]);
#pragma unroll
      for (int nb = 0; nb < kNBlk; ++nb) {
        const int n = nb * 8;
        const uint8_t* Kbuf = (kv & 1) ? Ks1 : Ks0;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Kbuf[sw(n + g, ko + tt * 4)]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Kbuf[sw(n + g, ko + 16 + tt * 4)]);
        mma_fp8_k32(C[nb], a0, a1, a2, a3, b0, b1);
      }
    }
    const int kb = kv * KT;
    if (kb + KT > q_base + qrow0) {
      const int gr0 = q_base + qrow0 + g, gr1 = gr0 + 8;
#pragma unroll
      for (int nb = 0; nb < kNBlk; ++nb) {
        const int c0 = kb + nb * 8 + 2 * tt, c1 = c0 + 1;
        if (c0 >= L || c0 > gr0) C[nb][0] = -1e30f;
        if (c1 >= L || c1 > gr0) C[nb][1] = -1e30f;
        if (c0 >= L || c0 > gr1) C[nb][2] = -1e30f;
        if (c1 >= L || c1 > gr1) C[nb][3] = -1e30f;
      }
    }
    stage_v();
    __syncthreads();
    if (kv + 1 <= max_kv) { load_raw(kv + 1); cp_commit(); }

    float mt0 = -1e30f, mt1 = -1e30f;
#pragma unroll
    for (int nb = 0; nb < kNBlk; ++nb) {
      mt0 = fmaxf(mt0, fmaxf(C[nb][0], C[nb][1]));
      mt1 = fmaxf(mt1, fmaxf(C[nb][2], C[nb][3]));
    }
    mt0 *= scale; mt1 *= scale;
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
    const float mn0 = fmaxf(mi0, mt0), mn1 = fmaxf(mi1, mt1);
    const float corr0 = __expf(mi0 - mn0), corr1 = __expf(mi1 - mn1);
    float lt0 = 0.0f, lt1 = 0.0f;
#pragma unroll
    for (int nb = 0; nb < kNBlk; ++nb) {
      C[nb][0] = __expf(C[nb][0] * scale - mn0); C[nb][1] = __expf(C[nb][1] * scale - mn0);
      lt0 += C[nb][0] + C[nb][1];
      C[nb][2] = __expf(C[nb][2] * scale - mn1); C[nb][3] = __expf(C[nb][3] * scale - mn1);
      lt1 += C[nb][2] + C[nb][3];
    }
    lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1); lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
    lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1); lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
    li0 = li0 * corr0 + lt0; li1 = li1 * corr1 + lt1;
    mi0 = mn0; mi1 = mn1;
#pragma unroll
    for (int nb = 0; nb < kDBlk; ++nb) {
      Oc[nb][0] *= corr0; Oc[nb][1] *= corr0; Oc[nb][2] *= corr1; Oc[nb][3] *= corr1;
    }
    auto pk4 = [&](float x0, float x1, float x2, float x3) -> uint32_t {
      return static_cast<uint32_t>(__nv_fp8_e4m3(x0 * kPScale).__x) |
             (static_cast<uint32_t>(__nv_fp8_e4m3(x1 * kPScale).__x) << 8) |
             (static_cast<uint32_t>(__nv_fp8_e4m3(x2 * kPScale).__x) << 16) |
             (static_cast<uint32_t>(__nv_fp8_e4m3(x3 * kPScale).__x) << 24);
    };
#pragma unroll
    for (int ks = 0; ks < KT / 32; ++ks) {
      const int ko = ks * 32, t0 = 4 * ks;
      const uint32_t a0 = pk4(C[t0 + 0][0], C[t0 + 0][1], C[t0 + 1][0], C[t0 + 1][1]);
      const uint32_t a1 = pk4(C[t0 + 0][2], C[t0 + 0][3], C[t0 + 1][2], C[t0 + 1][3]);
      const uint32_t a2 = pk4(C[t0 + 2][0], C[t0 + 2][1], C[t0 + 3][0], C[t0 + 3][1]);
      const uint32_t a3 = pk4(C[t0 + 2][2], C[t0 + 2][3], C[t0 + 3][2], C[t0 + 3][3]);
#pragma unroll
      for (int nb = 0; nb < kDBlk; ++nb) {
        const int d = nb * 8 + g;
        const int b0s = (((ko + tt * 4) >> 4) ^ (d & kXor)) << 4;
        const int b1s = (((ko + 16 + tt * 4) >> 4) ^ (d & kXor)) << 4;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Vt[d * kVtPad + b0s + tt * 4]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Vt[d * kVtPad + b1s + tt * 4]);
        mma_fp8_k32(Oc[nb], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  const float inv0 = (li0 > 0.0f) ? (1.0f / (li0 * kPScale)) : 0.0f;
  const float inv1 = (li1 > 0.0f) ? (1.0f / (li1 * kPScale)) : 0.0f;
  const int r0 = q_base + qrow0 + g, r1 = r0 + 8;

  if constexpr (Fp4Out) {
    // Emit NVFP4 packed e2m1 [B*L, Hq*128/2] + 128x4 swizzled ue4m3 scale factors
    auto e2m1 = [](float v) -> uint8_t {
      const float a = fabsf(v);
      const uint8_t s = (v < 0.0f) ? 0x8u : 0x0u;
      const uint8_t m = static_cast<uint8_t>((a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) +
                                             (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) + (a >= 5.0f));
      return s | m;
    };
    auto ue4m3_ceil = [](float v) -> uint8_t {
      if (v <= 0.0f) return 0u;
      if (v > 240.0f) return 0xFEu;
      const uint32_t bits = __float_as_uint(v);
      const int fexp = ((bits >> 23) & 0xFF) - 127;
      const uint32_t frac = bits & 0x7FFFFFu;
      int ue = fexp + 7;
      if (ue <= 0) {
        int m = static_cast<int>(ceilf(v * 512.0f));
        return static_cast<uint8_t>(min(max(m, 1), 8));
      }
      if (ue >= 15) return 0xFEu;
      int m = static_cast<int>(frac >> 20);
      if (frac & 0xFFFFFu) ++m;
      if (m >= 8) { m = 0; ++ue; }
      return (ue >= 15) ? 0xFEu : static_cast<uint8_t>((ue << 3) | m);
    };
    auto ue4m3_val = [](uint8_t v) -> float {
      const int e = (v >> 3) & 0xF, m = v & 0x7;
      return (e == 0) ? ldexpf(static_cast<float>(m) * 0.125f, -6)
                      : ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
    };
    const int64_t row0_g = static_cast<int64_t>(b) * L + r0;
    const int64_t row1_g = row0_g + 8;
    const int64_t num_k_blks = (static_cast<int64_t>(Hq) * kHeadDim) >> 4;
    const int64_t num_k_tiles = (num_k_blks + 3) >> 2;
    auto swz16 = [&](int64_t r, int64_t kb) -> int64_t {
      return ((r >> 7) * num_k_tiles + (kb >> 2)) * 512 + ((r & 31) * 16 + (((r >> 5) & 3) * 4) + (kb & 3));
    };
    for (int grp = 0; grp < kHeadDim / 16; ++grp) {
      const int nb0 = grp * 2, nb1 = grp * 2 + 1;
      const float2 f0a = __bfloat1622float2(__floats2bfloat162_rn(Oc[nb0][0] * inv0, Oc[nb0][1] * inv0));
      const float2 f0b = __bfloat1622float2(__floats2bfloat162_rn(Oc[nb1][0] * inv0, Oc[nb1][1] * inv0));
      const float2 f1a = __bfloat1622float2(__floats2bfloat162_rn(Oc[nb0][2] * inv1, Oc[nb0][3] * inv1));
      const float2 f1b = __bfloat1622float2(__floats2bfloat162_rn(Oc[nb1][2] * inv1, Oc[nb1][3] * inv1));
      float mx0 = fmaxf(fmaxf(fabsf(f0a.x), fabsf(f0a.y)), fmaxf(fabsf(f0b.x), fabsf(f0b.y)));
      float mx1 = fmaxf(fmaxf(fabsf(f1a.x), fabsf(f1a.y)), fmaxf(fabsf(f1b.x), fabsf(f1b.y)));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      const uint8_t u0 = ue4m3_ceil(mx0 / 6.0f), u1 = ue4m3_ceil(mx1 / 6.0f);
      const float s0_v = ue4m3_val(u0), s1_v = ue4m3_val(u1);
      const float invs0 = (s0_v > 0.0f) ? (1.0f / s0_v) : 0.0f;
      const float invs1 = (s1_v > 0.0f) ? (1.0f / s1_v) : 0.0f;
      if (r0 < L) {
        const uint8_t p0 = e2m1(f0a.x * invs0) | (e2m1(f0a.y * invs0) << 4);
        const uint8_t p1 = e2m1(f0b.x * invs0) | (e2m1(f0b.y * invs0) << 4);
        const int64_t out_off = row0_g * ((static_cast<int64_t>(Hq) * kHeadDim) >> 1) +
                                (static_cast<int64_t>(head) * kHeadDim + grp * 16) / 2;
        o_fp4[out_off + tt] = p0;
        o_fp4[out_off + 4 + tt] = p1;
        if (tt == 0 && o_sf != nullptr) {
          o_sf[swz16(row0_g, static_cast<int64_t>(head) * (kHeadDim / 16) + grp)] = u0;
        }
      }
      if (r1 < L) {
        const uint8_t p0 = e2m1(f1a.x * invs1) | (e2m1(f1a.y * invs1) << 4);
        const uint8_t p1 = e2m1(f1b.x * invs1) | (e2m1(f1b.y * invs1) << 4);
        const int64_t out_off = row1_g * ((static_cast<int64_t>(Hq) * kHeadDim) >> 1) +
                                (static_cast<int64_t>(head) * kHeadDim + grp * 16) / 2;
        o_fp4[out_off + tt] = p0;
        o_fp4[out_off + 4 + tt] = p1;
        if (tt == 0 && o_sf != nullptr) {
          o_sf[swz16(row1_g, static_cast<int64_t>(head) * (kHeadDim / 16) + grp)] = u1;
        }
      }
    }
  } else {
    __nv_bfloat16* Ob = O + static_cast<size_t>(b) * L * Hq * kHeadDim + static_cast<size_t>(head) * q_head_s;
#pragma unroll
    for (int nb = 0; nb < kDBlk; ++nb) {
      const int col = nb * 8 + 2 * tt;
      if (r0 < L) *reinterpret_cast<uint32_t*>(&Ob[static_cast<size_t>(r0) * q_row_s + col]) = pack_bf16(Oc[nb][0] * inv0, Oc[nb][1] * inv0);
      if (r1 < L) *reinterpret_cast<uint32_t*>(&Ob[static_cast<size_t>(r1) * q_row_s + col]) = pack_bf16(Oc[nb][2] * inv1, Oc[nb][3] * inv1);
    }
  }
  __syncthreads();
  pdl_trigger();
}

// FP8 Causal GQA FlashAttention (head_dim=128, BSHD, LPT heavy-first CTA schedule)
template <int QT, int KT>
__global__ void __launch_bounds__(128, 2) fmha_fp8_causal_gqa_kernel(
    const __nv_fp8_e4m3* __restrict__ Q,
    const __nv_fp8_e4m3* __restrict__ K,
    const __nv_fp8_e4m3* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    float scale,
    int L,
    int Hq,
    int Hkv) {
  constexpr int kHeadDim = 128;
  constexpr int kDBlk = kHeadDim / 8;
  constexpr float kPScale = 64.0f;
  constexpr int kThreads = 128;  // 4 warps -> 64 Q rows per CTA
  constexpr int kNBlk = KT / 8;
  constexpr int kVtPad = KT + 8;
  constexpr int kXor = KT / 16 - 1;

  __shared__ __align__(16) uint8_t Qs[QT * kHeadDim];
  __shared__ __align__(16) uint8_t Ks[2][KT * kHeadDim];
  __shared__ __align__(16) uint8_t Vt[kHeadDim * kVtPad];
  __shared__ __align__(16) uint8_t Vraw[KT * kHeadDim];

  const int b = blockIdx.z;
  const int head = blockIdx.x;
  const int qt = gridDim.y - 1 - blockIdx.y;  // LPT heavy-first
  const int kvh = head / (Hq / Hkv);
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int g = lane >> 2;
  const int tt = lane & 3;
  const int q_base = qt * QT;

  pdl_wait();

  const uint8_t* Qb = reinterpret_cast<const uint8_t*>(Q) + static_cast<size_t>(b) * L * Hq * kHeadDim;
  const uint8_t* Kb = reinterpret_cast<const uint8_t*>(K) + static_cast<size_t>(b) * L * Hkv * kHeadDim;
  const uint8_t* Vb = reinterpret_cast<const uint8_t*>(V) + static_cast<size_t>(b) * L * Hkv * kHeadDim;
  __nv_bfloat16* Ob = O + static_cast<size_t>(b) * L * Hq * kHeadDim;

  auto sw = [](int row, int col) -> int {
    return row * kHeadDim + (((col >> 4) ^ (row & 7)) << 4) + (col & 15);
  };

  for (int j = t; j < QT * kHeadDim / 16; j += kThreads) {
    const int r = j / (kHeadDim / 16);
    const int c = j % (kHeadDim / 16);
    const int gr = (q_base + r) < L ? (q_base + r) : (L - 1);
    reinterpret_cast<uint4*>(Qs)[r * (kHeadDim / 16) + (c ^ (r & 7))] =
        *reinterpret_cast<const uint4*>(&Qb[static_cast<size_t>(gr) * Hq * kHeadDim + head * kHeadDim + c * 16]);
  }

  const int qrow0 = warp * 16;
  float Oc[kDBlk][4];
  float mi0 = -1e30f, mi1 = -1e30f, li0 = 0.0f, li1 = 0.0f;
#pragma unroll
  for (int nb = 0; nb < kDBlk; ++nb) Oc[nb][0] = Oc[nb][1] = Oc[nb][2] = Oc[nb][3] = 0.0f;

  auto load_raw = [&](int kv) {
    const int kb = kv * KT;
    const int buf = kv & 1;
    for (int j = t; j < KT * kHeadDim / 16; j += kThreads) {
      const int k = j / (kHeadDim / 16);
      const int c = j % (kHeadDim / 16);
      const int gk = (kb + k) < L ? (kb + k) : (L - 1);
      cp_async16_ca(&Ks[buf][k * kHeadDim + ((c ^ (k & 7)) << 4)],
                    &Kb[static_cast<size_t>(gk) * Hkv * kHeadDim + kvh * kHeadDim + c * 16]);
      cp_async16_ca(&Vraw[k * kHeadDim + c * 16],
                    &Vb[static_cast<size_t>(gk) * Hkv * kHeadDim + kvh * kHeadDim + c * 16]);
    }
  };

  auto stage_v = [&]() {
    for (int j = t; j < (KT / 4) * (kHeadDim / 4); j += kThreads) {
      const int sg = j / (kHeadDim / 4);
      const int dt = j % (kHeadDim / 4);
      const int s0 = sg * 4;
      const int d0 = dt * 4;
      const int q = sg & 7;
      const int ka = (s0 & ~31) + 16 * (q >> 2) + 2 * (q & 3);
      const uint32_t r0 = *reinterpret_cast<const uint32_t*>(&Vraw[(ka + 0) * kHeadDim + d0]);
      const uint32_t r1 = *reinterpret_cast<const uint32_t*>(&Vraw[(ka + 1) * kHeadDim + d0]);
      const uint32_t r2 = *reinterpret_cast<const uint32_t*>(&Vraw[(ka + 8) * kHeadDim + d0]);
      const uint32_t r3 = *reinterpret_cast<const uint32_t*>(&Vraw[(ka + 9) * kHeadDim + d0]);
      const uint32_t c0 = (r0 & 0xFF) | ((r1 & 0xFF) << 8) | ((r2 & 0xFF) << 16) | ((r3 & 0xFF) << 24);
      const uint32_t c1 = ((r0 >> 8) & 0xFF) | (((r1 >> 8) & 0xFF) << 8) | (((r2 >> 8) & 0xFF) << 16) | (((r3 >> 8) & 0xFF) << 24);
      const uint32_t c2 = ((r0 >> 16) & 0xFF) | (((r1 >> 16) & 0xFF) << 8) | (((r2 >> 16) & 0xFF) << 16) | (((r3 >> 16) & 0xFF) << 24);
      const uint32_t c3 = ((r0 >> 24) & 0xFF) | (((r1 >> 24) & 0xFF) << 8) | (((r2 >> 24) & 0xFF) << 16) | (((r3 >> 24) & 0xFF) << 24);
      *reinterpret_cast<uint32_t*>(&Vt[(d0 + 0) * kVtPad + ((((s0 >> 4) ^ ((d0 + 0) & kXor)) << 4) + (s0 & 15))]) = c0;
      *reinterpret_cast<uint32_t*>(&Vt[(d0 + 1) * kVtPad + ((((s0 >> 4) ^ ((d0 + 1) & kXor)) << 4) + (s0 & 15))]) = c1;
      *reinterpret_cast<uint32_t*>(&Vt[(d0 + 2) * kVtPad + ((((s0 >> 4) ^ ((d0 + 2) & kXor)) << 4) + (s0 & 15))]) = c2;
      *reinterpret_cast<uint32_t*>(&Vt[(d0 + 3) * kVtPad + ((((s0 >> 4) ^ ((d0 + 3) & kXor)) << 4) + (s0 & 15))]) = c3;
    }
  };

  load_raw(0);
  cp_commit();
  for (int kv = 0; kv <= qt; ++kv) {
    cp_wait<0>();
    __syncthreads();

    float C[kNBlk][4];
#pragma unroll
    for (int nb = 0; nb < kNBlk; ++nb) C[nb][0] = C[nb][1] = C[nb][2] = C[nb][3] = 0.0f;

#pragma unroll
    for (int ks = 0; ks < kHeadDim / 32; ++ks) {
      const int ko = ks * 32;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[sw(qrow0 + g, ko + tt * 4)]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[sw(qrow0 + g + 8, ko + tt * 4)]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[sw(qrow0 + g, ko + 16 + tt * 4)]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[sw(qrow0 + g + 8, ko + 16 + tt * 4)]);
#pragma unroll
      for (int nb = 0; nb < kNBlk; ++nb) {
        const int n = nb * 8;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Ks[kv & 1][sw(n + g, ko + tt * 4)]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Ks[kv & 1][sw(n + g, ko + 16 + tt * 4)]);
        mma_fp8_k32(C[nb], a0, a1, a2, a3, b0, b1);
      }
    }

    if (kv == qt) {
      const int gr0 = qrow0 + g;
      const int gr1 = gr0 + 8;
      const int lim = L - q_base;
#pragma unroll
      for (int nb = 0; nb < kNBlk; ++nb) {
        const int c0 = nb * 8 + 2 * tt;
        const int c1 = c0 + 1;
        if (c0 >= lim || c0 > gr0) C[nb][0] = -1e30f;
        if (c1 >= lim || c1 > gr0) C[nb][1] = -1e30f;
        if (c0 >= lim || c0 > gr1) C[nb][2] = -1e30f;
        if (c1 >= lim || c1 > gr1) C[nb][3] = -1e30f;
      }
    }

    stage_v();
    __syncthreads();
    if (kv + 1 <= qt) {
      load_raw(kv + 1);
      cp_commit();
    }

    float mt0 = -1e30f, mt1 = -1e30f;
#pragma unroll
    for (int nb = 0; nb < kNBlk; ++nb) {
      mt0 = fmaxf(mt0, fmaxf(C[nb][0], C[nb][1]));
      mt1 = fmaxf(mt1, fmaxf(C[nb][2], C[nb][3]));
    }
    mt0 *= scale;
    mt1 *= scale;
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
    const float mn0 = fmaxf(mi0, mt0);
    const float mn1 = fmaxf(mi1, mt1);
    const float corr0 = __expf(mi0 - mn0);
    const float corr1 = __expf(mi1 - mn1);
    float lt0 = 0.0f, lt1 = 0.0f;
#pragma unroll
    for (int nb = 0; nb < kNBlk; ++nb) {
      C[nb][0] = __expf(C[nb][0] * scale - mn0);
      C[nb][1] = __expf(C[nb][1] * scale - mn0);
      lt0 += C[nb][0] + C[nb][1];
      C[nb][2] = __expf(C[nb][2] * scale - mn1);
      C[nb][3] = __expf(C[nb][3] * scale - mn1);
      lt1 += C[nb][2] + C[nb][3];
    }
    lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1);
    lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
    lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1);
    lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
    li0 = li0 * corr0 + lt0;
    li1 = li1 * corr1 + lt1;
    mi0 = mn0;
    mi1 = mn1;
#pragma unroll
    for (int nb = 0; nb < kDBlk; ++nb) {
      Oc[nb][0] *= corr0; Oc[nb][1] *= corr0;
      Oc[nb][2] *= corr1; Oc[nb][3] *= corr1;
    }

    auto pk4 = [&](float x0, float x1, float x2, float x3) -> uint32_t {
      return static_cast<uint32_t>(__nv_fp8_e4m3(x0 * kPScale).__x) |
             (static_cast<uint32_t>(__nv_fp8_e4m3(x1 * kPScale).__x) << 8) |
             (static_cast<uint32_t>(__nv_fp8_e4m3(x2 * kPScale).__x) << 16) |
             (static_cast<uint32_t>(__nv_fp8_e4m3(x3 * kPScale).__x) << 24);
    };

#pragma unroll
    for (int ks = 0; ks < KT / 32; ++ks) {
      const int ko = ks * 32;
      const int t0 = 4 * ks;
      const uint32_t a0 = pk4(C[t0 + 0][0], C[t0 + 0][1], C[t0 + 1][0], C[t0 + 1][1]);
      const uint32_t a1 = pk4(C[t0 + 0][2], C[t0 + 0][3], C[t0 + 1][2], C[t0 + 1][3]);
      const uint32_t a2 = pk4(C[t0 + 2][0], C[t0 + 2][1], C[t0 + 3][0], C[t0 + 3][1]);
      const uint32_t a3 = pk4(C[t0 + 2][2], C[t0 + 2][3], C[t0 + 3][2], C[t0 + 3][3]);
#pragma unroll
      for (int nb = 0; nb < kDBlk; ++nb) {
        const int d = nb * 8 + g;
        const int b0s = (((ko + tt * 4) >> 4) ^ (d & kXor)) << 4;
        const int b1s = (((ko + 16 + tt * 4) >> 4) ^ (d & kXor)) << 4;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Vt[d * kVtPad + b0s + (tt * 4)]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Vt[d * kVtPad + b1s + (tt * 4)]);
        mma_fp8_k32(Oc[nb], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  const float inv0 = 1.0f / (li0 * kPScale);
  const float inv1 = 1.0f / (li1 * kPScale);
  const int r0 = q_base + qrow0 + g;
  const int r1 = r0 + 8;
#pragma unroll
  for (int nb = 0; nb < kDBlk; ++nb) {
    const int col = nb * 8 + 2 * tt;
    if (r0 < L) {
      *reinterpret_cast<uint32_t*>(&Ob[static_cast<size_t>(r0) * Hq * kHeadDim + head * kHeadDim + col]) =
          pack_bf16(Oc[nb][0] * inv0, Oc[nb][1] * inv0);
    }
    if (r1 < L) {
      *reinterpret_cast<uint32_t*>(&Ob[static_cast<size_t>(r1) * Hq * kHeadDim + head * kHeadDim + col]) =
          pack_bf16(Oc[nb][2] * inv1, Oc[nb][3] * inv1);
    }
  }
  __syncthreads();
  pdl_trigger();
}

// General BF16 Prefill / Cross / Causal GQA Attention (any D <= 256, BSHD or BHSD)
template <int D, bool CAUSAL>
__global__ void __launch_bounds__((D == 256) ? 64 : 128) prefill_bf16_mma_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    int B, int Lq, int Lkv, int Hq, int Hkv, float scale_log2, int layout_bhsd) {
  constexpr int kBM = (D == 256) ? 32 : 64;
  constexpr int kBN = (D == 256) ? 32 : 64;
  constexpr int kWarps = kBM / 16;
  constexpr int kThreads = kWarps * 32;
  constexpr int kKs = D / 16;
  constexpr int kNtS = kBN / 8;
  constexpr int kNtO = D / 8;
  constexpr int U = D / 8;
  constexpr int RS = kThreads / U;

  extern __shared__ __align__(128) uint8_t prefill_smem[];
  const uint32_t sQ = su32(prefill_smem);
  const uint32_t sK = sQ + kBM * D * 2;
  const uint32_t sV = sK + kBN * D * 2;

  const int b = blockIdx.z;
  const int head = blockIdx.y;
  const int qt = CAUSAL ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x;
  const int kvh = head / (Hq / Hkv);
  const int q_base = qt * kBM;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tt = lane & 3;
  const int cu = tid % U;
  const int rr = tid / U;

  pdl_wait();

  const int64_t q_row_stride = layout_bhsd ? D : static_cast<int64_t>(Hq) * D;
  const int64_t q_head_stride = layout_bhsd ? static_cast<int64_t>(Lq) * D : D;
  const int64_t q_batch_stride = static_cast<int64_t>(Lq) * Hq * D;

  const int64_t kv_row_stride = layout_bhsd ? D : static_cast<int64_t>(Hkv) * D;
  const int64_t kv_head_stride = layout_bhsd ? static_cast<int64_t>(Lkv) * D : D;
  const int64_t kv_batch_stride = static_cast<int64_t>(Lkv) * Hkv * D;

  const __nv_bfloat16* qp = Q + static_cast<int64_t>(b) * q_batch_stride + static_cast<int64_t>(head) * q_head_stride + cu * 8;
  const __nv_bfloat16* kp = K + static_cast<int64_t>(b) * kv_batch_stride + static_cast<int64_t>(kvh) * kv_head_stride + cu * 8;
  const __nv_bfloat16* vp = V + static_cast<int64_t>(b) * kv_batch_stride + static_cast<int64_t>(kvh) * kv_head_stride + cu * 8;
  __nv_bfloat16* op = O + static_cast<int64_t>(b) * q_batch_stride + static_cast<int64_t>(head) * q_head_stride;

  if (rr < RS) {
    for (int r = rr; r < kBM; r += RS) {
      const int gr = min(q_base + r, Lq - 1);
      cp_async16(sQ + swz_d<D>(r, cu), qp + static_cast<int64_t>(gr) * q_row_stride);
    }
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  const int qr0 = warp * 16;
  const int q_kv_offset = CAUSAL ? max(0, Lkv - Lq) : 0;
  const int max_kv_tiles = CAUSAL ? min((Lkv + kBN - 1) / kBN, ((q_kv_offset + q_base + kBM - 1) / kBN) + 1)
                                  : ((Lkv + kBN - 1) / kBN);

  float Oacc[kNtO][4];
#pragma unroll
  for (int n = 0; n < kNtO; ++n) Oacc[n][0] = Oacc[n][1] = Oacc[n][2] = Oacc[n][3] = 0.0f;
  float mi0 = -CUDART_INF_F, mi1 = -CUDART_INF_F, li0 = 0.0f, li1 = 0.0f;

  for (int kv = 0; kv < max_kv_tiles; ++kv) {
    const int kb = kv * kBN;
    const int nk = min(kBN, Lkv - kb);
    if (rr < RS) {
      for (int r = rr; r < nk; r += RS) {
        cp_async16(sK + swz_d<D>(r, cu), kp + static_cast<int64_t>(kb + r) * kv_row_stride);
        cp_async16(sV + swz_d<D>(r, cu), vp + static_cast<int64_t>(kb + r) * kv_row_stride);
      }
      for (int r = nk + rr; r < kBN; r += RS) {
        *reinterpret_cast<uint4*>(prefill_smem + (sK - su32(prefill_smem)) + swz_d<D>(r, cu)) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(prefill_smem + (sV - su32(prefill_smem)) + swz_d<D>(r, cu)) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    float S[kNtS][4];
#pragma unroll
    for (int n = 0; n < kNtS; ++n) S[n][0] = S[n][1] = S[n][2] = S[n][3] = 0.0f;
#pragma unroll
    for (int ks = 0; ks < kKs; ++ks) {
      uint32_t a[4];
      ldsm4(a, sQ + swz_d<D>(qr0 + (lane & 15), 2 * ks + (lane >> 4)));
#pragma unroll
      for (int n = 0; n < kNtS; n += 2) {
        uint32_t b[4];
        ldsm4(b, sK + swz_d<D>(n * 8 + (lane & 7) + (((lane >> 4) & 1) << 3), 2 * ks + ((lane >> 3) & 1)));
        mma16816(S[n], a, b[0], b[1]);
        mma16816(S[n + 1], a, b[2], b[3]);
      }
    }

    const int gr0 = q_kv_offset + q_base + qr0 + g;
    const int gr1 = gr0 + 8;
    float mt0 = -CUDART_INF_F, mt1 = -CUDART_INF_F;
#pragma unroll
    for (int n = 0; n < kNtS; ++n) {
      const int c0 = kb + n * 8 + 2 * tt;
      const int c1 = c0 + 1;
      const bool v00 = (c0 < Lkv) && (!CAUSAL || c0 <= gr0);
      const bool v01 = (c1 < Lkv) && (!CAUSAL || c1 <= gr0);
      const bool v10 = (c0 < Lkv) && (!CAUSAL || c0 <= gr1);
      const bool v11 = (c1 < Lkv) && (!CAUSAL || c1 <= gr1);
      S[n][0] = v00 ? S[n][0] * scale_log2 : -CUDART_INF_F;
      S[n][1] = v01 ? S[n][1] * scale_log2 : -CUDART_INF_F;
      S[n][2] = v10 ? S[n][2] * scale_log2 : -CUDART_INF_F;
      S[n][3] = v11 ? S[n][3] * scale_log2 : -CUDART_INF_F;
      mt0 = fmaxf(mt0, fmaxf(S[n][0], S[n][1]));
      mt1 = fmaxf(mt1, fmaxf(S[n][2], S[n][3]));
    }
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));

    const float mn0 = fmaxf(mi0, mt0);
    const float mn1 = fmaxf(mi1, mt1);
    const float corr0 = (mi0 > -1e30f) ? exp2f(mi0 - mn0) : 0.0f;
    const float corr1 = (mi1 > -1e30f) ? exp2f(mi1 - mn1) : 0.0f;
    float lt0 = 0.0f, lt1 = 0.0f;
    uint32_t P_hi[kBN / 16][4];
    uint32_t P_lo[kBN / 16][4];
#pragma unroll
    for (int n = 0; n < kNtS; ++n) {
      const float p0 = (mn0 > -1e30f) ? exp2f(S[n][0] - mn0) : 0.0f;
      const float p1 = (mn0 > -1e30f) ? exp2f(S[n][1] - mn0) : 0.0f;
      const float p2 = (mn1 > -1e30f) ? exp2f(S[n][2] - mn1) : 0.0f;
      const float p3 = (mn1 > -1e30f) ? exp2f(S[n][3] - mn1) : 0.0f;
      lt0 += p0 + p1;
      lt1 += p2 + p3;
      const __nv_bfloat162 h01 = __floats2bfloat162_rn(p0, p1);
      const __nv_bfloat162 h23 = __floats2bfloat162_rn(p2, p3);
      P_hi[n >> 1][(n & 1) * 2 + 0] = *reinterpret_cast<const uint32_t*>(&h01);
      P_hi[n >> 1][(n & 1) * 2 + 1] = *reinterpret_cast<const uint32_t*>(&h23);
      P_lo[n >> 1][(n & 1) * 2 + 0] =
          pack_bf16(p0 - __bfloat162float(h01.x), p1 - __bfloat162float(h01.y));
      P_lo[n >> 1][(n & 1) * 2 + 1] =
          pack_bf16(p2 - __bfloat162float(h23.x), p3 - __bfloat162float(h23.y));
    }
    lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1);
    lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
    lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1);
    lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
    li0 = li0 * corr0 + lt0;
    li1 = li1 * corr1 + lt1;
    mi0 = mn0;
    mi1 = mn1;
#pragma unroll
    for (int n = 0; n < kNtO; ++n) {
      Oacc[n][0] *= corr0; Oacc[n][1] *= corr0;
      Oacc[n][2] *= corr1; Oacc[n][3] *= corr1;
    }

#pragma unroll
    for (int ks = 0; ks < kBN / 16; ++ks) {
#pragma unroll
      for (int n = 0; n < kNtO; n += 2) {
        uint32_t b[4];
        ldsm4t(b, sV + swz_d<D>(ks * 16 + (lane & 7) + (((lane >> 3) & 1) << 3), n + (lane >> 4)));
        mma16816(Oacc[n], P_hi[ks], b[0], b[1]);
        mma16816(Oacc[n + 1], P_hi[ks], b[2], b[3]);
        mma16816(Oacc[n], P_lo[ks], b[0], b[1]);
        mma16816(Oacc[n + 1], P_lo[ks], b[2], b[3]);
      }
    }
    __syncthreads();
  }

  const float inv0 = (li0 > 0.0f) ? (1.0f / li0) : 0.0f;
  const float inv1 = (li1 > 0.0f) ? (1.0f / li1) : 0.0f;
  const int r0 = q_base + qr0 + g;
  const int r1 = r0 + 8;
#pragma unroll
  for (int n = 0; n < kNtO; ++n) {
    const int col = n * 8 + 2 * tt;
    if (r0 < Lq) {
      *reinterpret_cast<uint32_t*>(op + static_cast<int64_t>(r0) * q_row_stride + col) =
          pack_bf16(Oacc[n][0] * inv0, Oacc[n][1] * inv0);
    }
    if (r1 < Lq) {
      *reinterpret_cast<uint32_t*>(op + static_cast<int64_t>(r1) * q_row_stride + col) =
          pack_bf16(Oacc[n][2] * inv1, Oacc[n][3] * inv1);
    }
  }
  __syncthreads();
  pdl_trigger();
}

// ============================================================================
// 3. Chunk-32 WY Tensor-Core Gated DeltaNet (3-Stage PDL Chain, D=128)
// ============================================================================

constexpr int kGdnBt = 32;
constexpr int kGdnD = 128;

__device__ __forceinline__ int sw256(int row, int ch) { return row * 256 + ((ch ^ (row & 7)) << 4); }
__device__ __forceinline__ int sw64(int row, int ch) { return row * 64 + ((ch ^ ((row >> 1) & 3)) << 4); }

__device__ __forceinline__ void gdn_frag_a_split(const float* P, int lane, uint32_t* hi, uint32_t* lo) {
  const int gq = lane >> 2;
  const int q = lane & 3;
  const float2 v[4] = {
      *reinterpret_cast<const float2*>(P + gq * 16 + 2 * q),
      *reinterpret_cast<const float2*>(P + (gq + 8) * 16 + 2 * q),
      *reinterpret_cast<const float2*>(P + gq * 16 + 2 * q + 8),
      *reinterpret_cast<const float2*>(P + (gq + 8) * 16 + 2 * q + 8)};
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(v[r].x, v[r].y);
    hi[r] = *reinterpret_cast<const uint32_t*>(&h);
    lo[r] = pack_bf16(v[r].x - __bfloat162float(h.x), v[r].y - __bfloat162float(h.y));
  }
}

__device__ __forceinline__ void gdn_frag_b_split(const float* P, int nt, int lane, uint32_t* hi, uint32_t* lo) {
  const int gq = lane >> 2;
  const int q = lane & 3;
  const int n = 8 * nt + gq;
  const float v[4] = {P[(2 * q) * 16 + n], P[(2 * q + 1) * 16 + n], P[(2 * q + 8) * 16 + n], P[(2 * q + 9) * 16 + n]};
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(v[2 * r], v[2 * r + 1]);
    hi[r] = *reinterpret_cast<const uint32_t*>(&h);
    lo[r] = pack_bf16(v[2 * r] - __bfloat162float(h.x), v[2 * r + 1] - __bfloat162float(h.y));
  }
}

__device__ __forceinline__ void gdn_mma3_16(float (*acc)[4], const float* A, const float* B, int lane) {
  uint32_t ah[4], al[4];
  gdn_frag_a_split(A, lane, ah, al);
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    uint32_t bh[2], bl[2];
    gdn_frag_b_split(B, nt, lane, bh, bl);
    mma16816(acc[nt], al, bh[0], bh[1]);
    mma16816(acc[nt], ah, bl[0], bl[1]);
    mma16816(acc[nt], ah, bh[0], bh[1]);
  }
}

// Stage 1: per (chunk, batch, v-head) -> q_norm, k_norm, w, u, g_cum (Chunk-32 WY)
__global__ void __launch_bounds__(128, 2) gdn_c32_prep_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const void* __restrict__ g_ptr,
    const void* __restrict__ beta_ptr,
    __nv_bfloat16* __restrict__ q_norm_out,
    __nv_bfloat16* __restrict__ k_norm_out,
    __nv_bfloat16* __restrict__ w_out,
    __nv_bfloat16* __restrict__ u_out,
    float* __restrict__ g_cum_out,
    int B, int S, int Tp, int NT, int Hk, int Hv,
    float scale, int use_qk_l2norm, int use_g, int use_beta_sigmoid, int g_is_bf16) {
  // 4 warps = 128 threads; smem: sQ(8K) + sK(8K) + sV(8K) + sU(4K) + Af(3*1K) + Tf(3*1K) + Xs(1K) + sBeta/sGc(256)
  __shared__ __align__(128) uint8_t sK[8192];
  __shared__ __align__(128) uint8_t sV[8192];
  __shared__ __align__(128) uint8_t sU[4096];
  __shared__ __align__(16) float Af[3 * 256];
  __shared__ __align__(16) float Tf[3 * 256];
  __shared__ __align__(16) float Xs[256];
  __shared__ float sBeta[32];
  __shared__ float sGc[32];

  const int n = blockIdx.x;
  const int b = blockIdx.y;
  const int hv = blockIdx.z;
  const int hk = hv / (Hv / Hk);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gq = lane >> 2;
  const int q_lane = lane & 3;
  const int t0 = n * kGdnBt;

  pdl_wait();

  // Warp 0 computes beta & inclusive g_cumsum
  if (warp == 0) {
    const int tr = t0 + lane;
    float beta = 1.0f;
    float gv = 0.0f;
    if (tr < S) {
      const int64_t idx = (static_cast<int64_t>(b) * S + tr) * Hv + hv;
      if (beta_ptr != nullptr) {
        beta = g_is_bf16
                   ? __bfloat162float(static_cast<const __nv_bfloat16*>(beta_ptr)[idx])
                   : static_cast<const float*>(beta_ptr)[idx];
        if (use_beta_sigmoid) beta = __fdividef(1.0f, 1.0f + fexp(-beta));
      }
      if (use_g && g_ptr != nullptr) {
        gv = g_is_bf16
                 ? __bfloat162float(static_cast<const __nv_bfloat16*>(g_ptr)[idx])
                 : static_cast<const float*>(g_ptr)[idx];
      }
    }
    float incl = gv;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const float y = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += y;
    }
    sBeta[lane] = beta;
    sGc[lane] = incl;
    g_cum_out[(static_cast<int64_t>(b) * Hv + hv) * Tp + t0 + lane] = incl;
  }

  // Load, L2-normalize Q & K, load V (each warp handles 8 rows; 32 lanes * 4 channels = 128 channels/row)
  for (int r = warp; r < kGdnBt; r += 4) {
    const int tr = t0 + r;
    const int c4 = lane * 4;
    float qv[4] = {0.f, 0.f, 0.f, 0.f};
    float kv[4] = {0.f, 0.f, 0.f, 0.f};
    float vv[4] = {0.f, 0.f, 0.f, 0.f};
    if (tr < S) {
      const int64_t qk_off = ((static_cast<int64_t>(b) * S + tr) * Hk + hk) * kGdnD + c4;
      const int64_t v_off = ((static_cast<int64_t>(b) * S + tr) * Hv + hv) * kGdnD + c4;
      const uint2 qraw = *reinterpret_cast<const uint2*>(q + qk_off);
      const uint2 kraw = *reinterpret_cast<const uint2*>(k + qk_off);
      const uint2 vraw = *reinterpret_cast<const uint2*>(v + v_off);
      const float2 q0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qraw.x));
      const float2 q1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qraw.y));
      const float2 k0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kraw.x));
      const float2 k1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kraw.y));
      const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vraw.x));
      const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vraw.y));
      qv[0] = q0.x; qv[1] = q0.y; qv[2] = q1.x; qv[3] = q1.y;
      kv[0] = k0.x; kv[1] = k0.y; kv[2] = k1.x; kv[3] = k1.y;
      vv[0] = v0.x; vv[1] = v0.y; vv[2] = v1.x; vv[3] = v1.y;
    }
    if (use_qk_l2norm) {
      float qss = qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3];
      float kss = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3];
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        qss += __shfl_xor_sync(0xffffffffu, qss, o);
        kss += __shfl_xor_sync(0xffffffffu, kss, o);
      }
      const float qr = rsqrt_approx(qss + 1e-6f);
      const float kr = rsqrt_approx(kss + 1e-6f);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        qv[e] *= qr;
        kv[e] *= kr;
      }
    }
    const uint2 qpk = make_uint2(pack_bf16(qv[0] * scale, qv[1] * scale), pack_bf16(qv[2] * scale, qv[3] * scale));
    const uint2 kpk = make_uint2(pack_bf16(kv[0], kv[1]), pack_bf16(kv[2], kv[3]));
    const uint2 vpk = make_uint2(pack_bf16(vv[0], vv[1]), pack_bf16(vv[2], vv[3]));
    *reinterpret_cast<uint2*>(q_norm_out + ((static_cast<int64_t>(b) * Hv + hv) * Tp + t0 + r) * kGdnD + c4) = qpk;
    *reinterpret_cast<uint2*>(k_norm_out + ((static_cast<int64_t>(b) * Hv + hv) * Tp + t0 + r) * kGdnD + c4) = kpk;
    *reinterpret_cast<uint2*>(sK + sw256(r, c4 >> 3) + (c4 & 4) * 2) = kpk;
    *reinterpret_cast<uint2*>(sV + sw256(r, c4 >> 3) + (c4 & 4) * 2) = vpk;
  }
  __syncthreads();

  // G_kk lower-triangular 3 blocks (warp 0: (0,0), warp 1: (1,0), warp 2: (1,1))
  if (warp < 3) {
    const int r = (warp > 0) ? 1 : 0;
    const int p = (warp == 2) ? 1 : 0;
    float acc[2][4] = {};
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      uint32_t a[4], b_frag[4];
      ldsm4(a, su32(sK + sw256(16 * r + (lane & 15), 2 * kk + (lane >> 4))));
      ldsm4(b_frag, su32(sK + sw256(16 * p + (lane & 7) + ((lane >> 4) << 3), 2 * kk + ((lane >> 3) & 1))));
      mma16816(acc[0], a, b_frag[0], b_frag[1]);
      mma16816(acc[1], a, b_frag[2], b_frag[3]);
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = 16 * r + gq + (e >> 1) * 8;
        const int j = 16 * p + 8 * nt + 2 * q_lane + (e & 1);
        Af[warp * 256 + (i & 15) * 16 + (j & 15)] =
            (i > j) ? (acc[nt][e] * fexp(sGc[i] - sGc[j]) * sBeta[i]) : 0.0f;
      }
    }
  }
  __syncthreads();

  // Forward substitution on diagonal 16x16 blocks (0 and 2)
  if (tid < 32) {
    const int blk_idx = (tid >> 4) ? 2 : 0;
    const int j = tid & 15;
    const float* A = Af + blk_idx * 256;
    float tv[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      float acc = 0.0f;
#pragma unroll
      for (int k_i = 0; k_i < i; ++k_i) acc = fmaf(A[i * 16 + k_i], tv[k_i], acc);
      tv[i] = (i > j) ? -acc : ((i == j) ? 1.0f : 0.0f);
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) Tf[blk_idx * 256 + i * 16 + j] = tv[i];
  }
  __syncthreads();

  // Off-diagonal block T[1][0] = -T[1][1] * A[1][0] * T[0][0] via 3x BF16 MMA
  if (warp == 0) {
    float x_acc[2][4] = {};
    gdn_mma3_16(x_acc, Af + 1 * 256, Tf + 0 * 256, lane);
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      *reinterpret_cast<float2*>(Xs + gq * 16 + 8 * nt + 2 * q_lane) = make_float2(x_acc[nt][0], x_acc[nt][1]);
      *reinterpret_cast<float2*>(Xs + (gq + 8) * 16 + 8 * nt + 2 * q_lane) = make_float2(x_acc[nt][2], x_acc[nt][3]);
    }
    __syncwarp();
    float y_acc[2][4] = {};
    gdn_mma3_16(y_acc, Tf + 2 * 256, Xs, lane);
    float* dst = Tf + 1 * 256;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      *reinterpret_cast<float2*>(dst + gq * 16 + 8 * nt + 2 * q_lane) = make_float2(-y_acc[nt][0], -y_acc[nt][1]);
      *reinterpret_cast<float2*>(dst + (gq + 8) * 16 + 8 * nt + 2 * q_lane) = make_float2(-y_acc[nt][2], -y_acc[nt][3]);
    }
  }
  __syncthreads();

  // Materialize Tw / Tu [2][32][32] in sU
  for (int idx = tid; idx < 2 * 32 * 16; idx += 128) {
    const int isu = idx >> 9;
    const int i = (idx >> 4) & 31;
    const int jc = 2 * (idx & 15);
    float t0v = 0.0f, t1v = 0.0f;
    if (jc <= i) {
      const int bi = i >> 4;
      const int bj = jc >> 4;
      const int blk = bi * (bi + 1) / 2 + bj;
      const float* t = Tf + blk * 256 + (i & 15) * 16 + (jc & 15);
      t0v = t[0];
      t1v = (jc + 1 <= i) ? t[1] : 0.0f;
    }
    float sb0 = sBeta[jc];
    float sb1 = sBeta[jc + 1];
    if (!isu) {
      sb0 *= fexp(sGc[jc]);
      sb1 *= fexp(sGc[jc + 1]);
    }
    *reinterpret_cast<uint32_t*>(sU + isu * 2048 + sw64(i, jc >> 3) + (jc & 7) * 2) =
        pack_bf16(t0v * sb0, t1v * sb1);
  }
  __syncthreads();

  // Compute w = Tw @ K and u = Tu @ V (4 warps: warp 0,1 -> w rows 0..15 / 16..31; warp 2,3 -> u rows 0..15 / 16..31)
  {
    const int isu = warp >> 1;
    const int rb = warp & 1;
    const uint8_t* tile = sU + isu * 2048;
    const uint8_t* Bb = isu ? sV : sK;
    float acc[16][4] = {};
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      if (kk > rb) break;
      uint32_t a[4];
      ldsm4(a, su32(tile + sw64(16 * rb + (lane & 15), 2 * kk + (lane >> 4))));
#pragma unroll
      for (int pp = 0; pp < 8; ++pp) {
        uint32_t b_frag[4];
        ldsm4t(b_frag, su32(Bb + sw256(16 * kk + (lane & 7) + (((lane >> 3) & 1) << 3), 2 * pp + (lane >> 4))));
        mma16816(acc[2 * pp], a, b_frag[0], b_frag[1]);
        mma16816(acc[2 * pp + 1], a, b_frag[2], b_frag[3]);
      }
    }
    __nv_bfloat16* dst = (isu ? u_out : w_out) + ((static_cast<int64_t>(b) * Hv + hv) * Tp + t0 + 16 * rb) * kGdnD;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      *reinterpret_cast<uint32_t*>(dst + static_cast<int64_t>(gq) * kGdnD + 8 * j + 2 * q_lane) =
          pack_bf16(acc[j][0], acc[j][1]);
      *reinterpret_cast<uint32_t*>(dst + static_cast<int64_t>(gq + 8) * kGdnD + 8 * j + 2 * q_lane) =
          pack_bf16(acc[j][2], acc[j][3]);
    }
  }
  __syncthreads();
  pdl_trigger();
}

// Stage 2: state recurrence across chunks (grid: (B, Hv, 8), each CTA owns 16 dv cols)
__global__ void __launch_bounds__(128, 2) gdn_c32_state_kernel(
    const __nv_bfloat16* __restrict__ k_norm,
    const __nv_bfloat16* __restrict__ w_in,
    const __nv_bfloat16* __restrict__ u_in,
    const float* __restrict__ g_cum,
    const float* __restrict__ h0_fp32,
    __nv_bfloat16* __restrict__ h_chunks_bf16,
    __nv_bfloat16* __restrict__ v_new_T_bf16,
    float* __restrict__ ht_fp32,
    int B, int S, int Tp, int NT, int Hv, int store_final_state) {
  constexpr int kDvSlice = 16;
  __shared__ __align__(128) uint8_t sW[8192];
  __shared__ __align__(128) uint8_t sK[8192];
  __shared__ __align__(128) uint8_t sU[2048];
  __shared__ __align__(16) float sG[32];
  __shared__ __align__(16) uint4 XH[8][32];
  __shared__ __align__(16) uint2 XV[2][32][2];
  __shared__ __align__(16) uint32_t XN[16][16];

  const int b = blockIdx.x;
  const int hv = blockIdx.y;
  const int s_dv = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gq = lane >> 2;
  const int q = lane & 3;
  const int dvb = s_dv * kDvSlice;
  const int dv0 = dvb + gq;

  pdl_wait();

  float hacc[4][4] = {};
  if (h0_fp32 != nullptr) {
    const float* h0p = h0_fp32 + (static_cast<int64_t>(b) * Hv + hv) * kGdnD * kGdnD;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int dk0 = 32 * warp + 8 * j + 2 * q;
      hacc[j][0] = h0p[dk0 * kGdnD + dv0];
      hacc[j][1] = h0p[(dk0 + 1) * kGdnD + dv0];
      hacc[j][2] = h0p[dk0 * kGdnD + dv0 + 8];
      hacc[j][3] = h0p[(dk0 + 1) * kGdnD + dv0 + 8];
    }
  }

  for (int n = 0; n < NT; ++n) {
    const int t0 = n * kGdnBt;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int c = tid + 128 * k;
      const int row = c >> 4;
      const int ch = c & 15;
      cp_async16(su32(sW + sw256(row, ch)), w_in + ((static_cast<int64_t>(b) * Hv + hv) * Tp + t0 + row) * kGdnD + ch * 8);
      cp_async16(su32(sK + sw256(row, ch)), k_norm + ((static_cast<int64_t>(b) * Hv + hv) * Tp + t0 + row) * kGdnD + ch * 8);
    }
    if (tid < 64) {
      const int row = tid >> 1;
      const int cc = tid & 1;
      cp_async16(su32(sU + sw64(row, cc)), u_in + ((static_cast<int64_t>(b) * Hv + hv) * Tp + t0 + row) * kGdnD + dvb + 8 * cc);
    }
    if (tid < 8) {
      cp_async16(su32(sG + tid * 4), g_cum + (static_cast<int64_t>(b) * Hv + hv) * Tp + t0 + tid * 4);
    }
    cp_commit();

    // Store pre-chunk state hacc -> XH & h_chunks_bf16
    uint32_t a0[4], a1[4];
    a0[0] = pack_bf16(hacc[0][0], hacc[0][1]); a0[1] = pack_bf16(hacc[0][2], hacc[0][3]);
    a0[2] = pack_bf16(hacc[1][0], hacc[1][1]); a0[3] = pack_bf16(hacc[1][2], hacc[1][3]);
    a1[0] = pack_bf16(hacc[2][0], hacc[2][1]); a1[1] = pack_bf16(hacc[2][2], hacc[2][3]);
    a1[2] = pack_bf16(hacc[3][0], hacc[3][1]); a1[3] = pack_bf16(hacc[3][2], hacc[3][3]);
    XH[2 * warp][lane] = make_uint4(a0[0], a0[1], a0[2], a0[3]);
    XH[2 * warp + 1][lane] = make_uint4(a1[0], a1[1], a1[2], a1[3]);

    __nv_bfloat16* hp = h_chunks_bf16 + (((static_cast<int64_t>(b) * Hv + hv) * NT + n) * kGdnD + dv0) * kGdnD + 32 * warp;
    auto st_pair = [&](__nv_bfloat16* row_ptr, uint32_t x, uint32_t y) {
      const uint32_t r = __shfl_xor_sync(0xffffffffu, (q & 1) ? x : y, 1);
      const uint2 v = (q & 1) ? make_uint2(r, y) : make_uint2(x, r);
      *reinterpret_cast<uint2*>(row_ptr + (q & 1) * 8 + (q >> 1) * 4) = v;
    };
    st_pair(hp, a0[0], a0[2]);
    st_pair(hp + 8 * kGdnD, a0[1], a0[3]);
    st_pair(hp + 16, a1[0], a1[2]);
    st_pair(hp + 8 * kGdnD + 16, a1[1], a1[3]);

    cp_wait<0>();
    __syncthreads();

    // P = h^T @ w^T
    float P[4] = {}, P2[4] = {};
#pragma unroll
    for (int k2 = 0; k2 < 4; ++k2) {
      uint32_t b_frag[4];
      ldsm4(b_frag, su32(sW + sw256(8 * warp + (lane & 7), 4 * k2 + (lane >> 3))));
      const uint4 av0 = XH[2 * k2][lane];
      const uint4 av1 = XH[2 * k2 + 1][lane];
      const uint32_t fa0[4] = {av0.x, av0.y, av0.z, av0.w};
      const uint32_t fa1[4] = {av1.x, av1.y, av1.z, av1.w};
      mma16816(P, fa0, b_frag[0], b_frag[1]);
      mma16816(P2, fa1, b_frag[2], b_frag[3]);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) P[e] += P2[e];

    const int valid_end = min(kGdnBt, S - t0);
    const float gl = sG[max(0, valid_end - 1)];
    float v[4];
    const int tA = 8 * warp + 2 * q;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int t = tA + (e & 1);
      const int dvl = gq + 8 * (e >> 1);
      const float u = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(sU + sw64(t, dvl >> 3) + (dvl & 7) * 2));
      v[e] = (t < valid_end) ? (u - P[e]) : 0.0f;
    }
    const float e0 = (tA < valid_end) ? fexp(gl - sG[tA]) : 0.0f;
    const float e1 = (tA + 1 < valid_end) ? fexp(gl - sG[tA + 1]) : 0.0f;
    XV[warp >> 1][lane][warp & 1] = make_uint2(pack_bf16(v[0] * e0, v[1] * e1), pack_bf16(v[2] * e0, v[3] * e1));
    XN[gq][4 * warp + q] = pack_bf16(v[0], v[1]);
    XN[gq + 8][4 * warp + q] = pack_bf16(v[2], v[3]);
    __syncthreads();

    // Write v_new_T [B, Hv, D, Tp]
    {
      const int r = 4 * warp + (lane >> 3);
      const int c = lane & 7;
      *reinterpret_cast<uint2*>(v_new_T_bf16 + ((static_cast<int64_t>(b) * Hv + hv) * kGdnD + dvb + r) * Tp + t0 + 4 * c) =
          *reinterpret_cast<const uint2*>(&XN[r][2 * c]);
    }

    const float dl = fexp(gl);
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) hacc[j][e] *= dl;

#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const uint2 lo = XV[kk][lane][0];
      const uint2 hi = XV[kk][lane][1];
      const uint32_t a[4] = {lo.x, lo.y, hi.x, hi.y};
#pragma unroll
      for (int pp = 0; pp < 2; ++pp) {
        uint32_t b_frag[4];
        ldsm4t(b_frag, su32(sK + sw256(16 * kk + (lane & 7) + (((lane >> 3) & 1) << 3), 4 * warp + 2 * pp + (lane >> 4))));
        mma16816(hacc[2 * pp], a, b_frag[0], b_frag[1]);
        mma16816(hacc[2 * pp + 1], a, b_frag[2], b_frag[3]);
      }
    }
    __syncthreads();
  }

  if (store_final_state && ht_fp32 != nullptr) {
    float* htp = ht_fp32 + (static_cast<int64_t>(b) * Hv + hv) * kGdnD * kGdnD;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int dk0 = 32 * warp + 8 * j + 2 * q;
      htp[dk0 * kGdnD + dv0] = hacc[j][0];
      htp[(dk0 + 1) * kGdnD + dv0] = hacc[j][1];
      htp[dk0 * kGdnD + dv0 + 8] = hacc[j][2];
      htp[(dk0 + 1) * kGdnD + dv0 + 8] = hacc[j][3];
    }
  }
  __syncthreads();
  pdl_trigger();
}

// Stage 3: o = (q * exp(gc)) @ h_chunk + (Gqk * decay * causal) @ v_new (grid: (NT, B, Hv), 256 threads)
__global__ void __launch_bounds__(256, 2) gdn_c32_out_kernel(
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm,
    const __nv_bfloat16* __restrict__ h_chunks_bf16,
    const __nv_bfloat16* __restrict__ v_new_T_bf16,
    const float* __restrict__ g_cum,
    __nv_bfloat16* __restrict__ out,
    int B, int S, int Tp, int NT, int Hv) {
  __shared__ __align__(128) uint8_t sQ[8192];
  __shared__ __align__(128) uint8_t sK[8192];
  __shared__ __align__(128) uint8_t sSR[2][8192];
  __shared__ __align__(128) uint8_t sVN[8192];
  __shared__ __align__(16) float sGK[32 * 32];
  __shared__ __align__(16) float sG[32];

  const int n = blockIdx.x;
  const int b = blockIdx.y;
  const int hv = blockIdx.z;
  const int t0 = n * kGdnBt;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int rb = warp >> 2;
  const int qd = warp & 3;
  const int gq = lane >> 2;
  const int q = lane & 3;

  pdl_wait();

  const __nv_bfloat16* qs = q_norm + ((static_cast<int64_t>(b) * Hv + hv) * Tp + t0) * kGdnD;
  const __nv_bfloat16* ks = k_norm + ((static_cast<int64_t>(b) * Hv + hv) * Tp + t0) * kGdnD;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int cc = tid + 256 * k;
    const int row = cc >> 4;
    const int ch = cc & 15;
    cp_async16(su32(sQ + sw256(row, ch)), qs + static_cast<int64_t>(row) * kGdnD + ch * 8);
    cp_async16(su32(sK + sw256(row, ch)), ks + static_cast<int64_t>(row) * kGdnD + ch * 8);
  }
  if (tid < 8) {
    cp_async16(su32(sG + tid * 4), g_cum + (static_cast<int64_t>(b) * Hv + hv) * Tp + t0 + tid * 4);
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  uint32_t qA[8][4];
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    ldsm4(qA[kk], su32(sQ + sw256(16 * rb + (lane & 15), 2 * kk + (lane >> 4))));
  }

  const int row0 = 16 * rb + gq;
  const int row1 = row0 + 8;
#pragma unroll
  for (int jj = 0; jj < 2; ++jj) {
    const int jt = qd + 4 * jj;
    if (jt <= 2 * rb + 1) {
      float acc[4] = {};
#pragma unroll
      for (int k2 = 0; k2 < 4; ++k2) {
        uint32_t b_frag[4];
        ldsm4(b_frag, su32(sK + sw256(8 * jt + (lane & 7), 4 * k2 + (lane >> 3))));
        mma16816(acc, qA[2 * k2], b_frag[0], b_frag[1]);
        mma16816(acc, qA[2 * k2 + 1], b_frag[2], b_frag[3]);
      }
      *reinterpret_cast<float2*>(sGK + row0 * 32 + 8 * jt + 2 * q) = make_float2(acc[0], acc[1]);
      *reinterpret_cast<float2*>(sGK + row1 * 32 + 8 * jt + 2 * q) = make_float2(acc[2], acc[3]);
    }
  }

  const int64_t soff = (((static_cast<int64_t>(b) * Hv + hv) * NT + n) * kGdnD) * kGdnD;
  auto load_piece = [&](uint8_t* dst, int i) {
    const __nv_bfloat16* src = h_chunks_bf16 + soff + 32 * i;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int cc = tid + 256 * k;
      const int row = cc >> 2;
      const int ch = cc & 3;
      cp_async16(su32(dst + sw64(row, ch)), src + static_cast<int64_t>(row) * kGdnD + ch * 8);
    }
  };
  load_piece(sSR[0], 0);
  cp_commit();
  load_piece(sSR[1], 1);
  cp_commit();
  {
    const __nv_bfloat16* src = v_new_T_bf16 + (static_cast<int64_t>(b) * Hv + hv) * kGdnD * Tp + t0;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int cc = tid + 256 * k;
      const int row = cc >> 2;
      const int ch = cc & 3;
      cp_async16(su32(sVN + sw64(row, ch)), src + static_cast<int64_t>(row) * Tp + ch * 8);
    }
    cp_commit();
  }

  float o[4][4] = {};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (i < 2) cp_wait<2>();
    else if (i == 2) cp_wait<1>();
    else cp_wait<0>();
    __syncthreads();
    const uint8_t* piece = sSR[i & 1];
#pragma unroll
    for (int jp = 0; jp < 2; ++jp) {
      uint32_t b_frag[4], c_frag[4];
      ldsm4(b_frag, su32(piece + sw64(32 * qd + 16 * jp + (lane & 7) + ((lane >> 4) << 3), (lane >> 3) & 1)));
      ldsm4(c_frag, su32(piece + sw64(32 * qd + 16 * jp + (lane & 7) + ((lane >> 4) << 3), 2 + ((lane >> 3) & 1))));
      mma16816(o[2 * jp], qA[2 * i], b_frag[0], b_frag[1]);
      mma16816(o[2 * jp + 1], qA[2 * i], b_frag[2], b_frag[3]);
      mma16816(o[2 * jp], qA[2 * i + 1], c_frag[0], c_frag[1]);
      mma16816(o[2 * jp + 1], qA[2 * i + 1], c_frag[2], c_frag[3]);
    }
    if (i < 2) {
      __syncthreads();
      load_piece(sSR[i], i + 2);
      cp_commit();
    }
  }

  const float e0 = fexp(sG[row0]);
  const float e1 = fexp(sG[row1]);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    o[j][0] *= e0; o[j][1] *= e0;
    o[j][2] *= e1; o[j][3] *= e1;
  }

#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    if (kk > rb) break;
    uint32_t pA[4];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int j0 = 16 * kk + 8 * hf + 2 * q;
      float x[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = (e < 2) ? row0 : row1;
        const int j = j0 + (e & 1);
        x[e] = (i >= j) ? (sGK[i * 32 + j] * fexp(sG[i] - sG[j])) : 0.0f;
      }
      pA[2 * hf] = pack_bf16(x[0], x[1]);
      pA[2 * hf + 1] = pack_bf16(x[2], x[3]);
    }
#pragma unroll
    for (int jp = 0; jp < 2; ++jp) {
      uint32_t b_frag[4];
      ldsm4(b_frag, su32(sVN + sw64(32 * qd + 16 * jp + (lane & 7) + ((lane >> 4) << 3), 2 * kk + ((lane >> 3) & 1))));
      mma16816(o[2 * jp], pA, b_frag[0], b_frag[1]);
      mma16816(o[2 * jp + 1], pA, b_frag[2], b_frag[3]);
    }
  }

  const int tr0 = t0 + row0;
  const int tr1 = t0 + row1;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int col = 32 * qd + 8 * j + 2 * q;
    if (tr0 < S) {
      *reinterpret_cast<uint32_t*>(out + ((static_cast<int64_t>(b) * S + tr0) * Hv + hv) * kGdnD + col) =
          pack_bf16(o[j][0], o[j][1]);
    }
    if (tr1 < S) {
      *reinterpret_cast<uint32_t*>(out + ((static_cast<int64_t>(b) * S + tr1) * Hv + hv) * kGdnD + col) =
          pack_bf16(o[j][2], o[j][3]);
    }
  }
  __syncthreads();
  pdl_trigger();
}

// Recurrent fallback for S == 1 decode or D_k / D_v != 128
__global__ void __launch_bounds__(256) gdn_recurrent_fallback_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const void* __restrict__ g_ptr,
    const void* __restrict__ beta_ptr,
    const float* __restrict__ h0_fp32,
    __nv_bfloat16* __restrict__ o,
    float* __restrict__ ht_fp32,
    int B, int S, int Hk, int Hv, int Dk, int Dv,
    float scale, int use_qk_l2norm, int use_g, int use_beta_sigmoid, int store_final, int g_is_bf16) {
  extern __shared__ float gdn_rec_sm[];
  float* sk = gdn_rec_sm;
  float* sq = gdn_rec_sm + Dk;

  const int b = blockIdx.x;
  const int hv = blockIdx.y;
  const int hk = hv / (Hv / Hk);
  const int dv = threadIdx.x;
  const bool valid_dv = (dv < Dv);

  pdl_wait();

  float state[256];  // up to Dk <= 256
  const float* h0 = h0_fp32 ? (h0_fp32 + (static_cast<int64_t>(b) * Hv + hv) * Dk * Dv) : nullptr;
  for (int i = 0; i < Dk; ++i) {
    state[i] = (valid_dv && h0) ? h0[i * Dv + dv] : 0.0f;
  }

  for (int t = 0; t < S; ++t) {
    const int64_t qk_off = ((static_cast<int64_t>(b) * S + t) * Hk + hk) * Dk;
    for (int i = threadIdx.x; i < Dk; i += blockDim.x) {
      sq[i] = __bfloat162float(q[qk_off + i]);
      sk[i] = __bfloat162float(k[qk_off + i]);
    }
    __syncthreads();

    if (use_qk_l2norm && threadIdx.x < 32) {
      float qss = 0.0f, kss = 0.0f;
      for (int i = threadIdx.x; i < Dk; i += 32) {
        qss += sq[i] * sq[i];
        kss += sk[i] * sk[i];
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        qss += __shfl_xor_sync(0xffffffffu, qss, off);
        kss += __shfl_xor_sync(0xffffffffu, kss, off);
      }
      const float qr = rsqrtf(qss + 1e-6f);
      const float kr = rsqrtf(kss + 1e-6f);
      for (int i = threadIdx.x; i < Dk; i += 32) {
        sq[i] *= qr;
        sk[i] *= kr;
      }
    }
    __syncthreads();

    const int64_t gb_off = (static_cast<int64_t>(b) * S + t) * Hv + hv;
    float gv = 0.0f;
    if (use_g && g_ptr != nullptr) {
      gv = g_is_bf16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(g_ptr)[gb_off])
                     : static_cast<const float*>(g_ptr)[gb_off];
    }
    float beta = 1.0f;
    if (beta_ptr != nullptr) {
      beta = g_is_bf16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(beta_ptr)[gb_off])
                       : static_cast<const float*>(beta_ptr)[gb_off];
      if (use_beta_sigmoid) beta = 1.0f / (1.0f + expf(-beta));
    }

    if (valid_dv) {
      const float decay = expf(gv);
      float pred = 0.0f;
      for (int i = 0; i < Dk; ++i) {
        state[i] *= decay;
        pred = fmaf(state[i], sk[i], pred);
      }
      const int64_t vo_off = ((static_cast<int64_t>(b) * S + t) * Hv + hv) * Dv + dv;
      const float vv = __bfloat162float(v[vo_off]);
      const float delta = (vv - pred) * beta;
      float out_v = 0.0f;
      for (int i = 0; i < Dk; ++i) {
        state[i] = fmaf(sk[i], delta, state[i]);
        out_v = fmaf(state[i], sq[i] * scale, out_v);
      }
      o[vo_off] = __float2bfloat16_rn(out_v);
    }
    __syncthreads();
  }

  if (store_final && ht_fp32 != nullptr && valid_dv) {
    float* ht = ht_fp32 + (static_cast<int64_t>(b) * Hv + hv) * Dk * Dv;
    for (int i = 0; i < Dk; ++i) {
      ht[i * Dv + dv] = state[i];
    }
  }
  __syncthreads();
  pdl_trigger();
}

// ============================================================================
// 4. Dual-Mode 1D Causal Depthwise Conv1d + SiLU
// ============================================================================

constexpr int kMaxConvK = 8;

__global__ void __launch_bounds__(256) causal_conv1d_fwd_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int B, int S, int C, int k, int apply_silu) {
  pdl_wait();
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int s = blockIdx.y;
  const int b = blockIdx.z;
  if (c < C) {
    float wv[kMaxConvK];
#pragma unroll
    for (int i = 0; i < kMaxConvK; ++i) {
      wv[i] = (i < k) ? __bfloat162float(w[static_cast<int64_t>(c) * k + i]) : 0.0f;
    }
    float acc = bias ? __bfloat162float(bias[c]) : 0.0f;
#pragma unroll
    for (int i = 0; i < kMaxConvK; ++i) {
      if (i < k) {
        const int t = s + i - (k - 1);
        if (t >= 0) {
          acc = fmaf(__bfloat162float(x[(static_cast<int64_t>(b) * S + t) * C + c]), wv[i], acc);
        }
      }
    }
    if (apply_silu) acc = silu_fast(acc);
    out[(static_cast<int64_t>(b) * S + s) * C + c] = __float2bfloat16_rn(acc);
  }
  __syncthreads();
  pdl_trigger();
}

__global__ void __launch_bounds__(256) causal_conv1d_state_update_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ state,
    int B, int S, int C, int k, int apply_silu) {
  pdl_wait();
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int b = blockIdx.y;
  if (c < C) {
    const int sk = k - 1;
    const int64_t state_base = (static_cast<int64_t>(b) * C + c) * sk;
    float wv[kMaxConvK], sv[kMaxConvK];
#pragma unroll
    for (int i = 0; i < kMaxConvK; ++i) {
      wv[i] = (i < k) ? __bfloat162float(w[static_cast<int64_t>(c) * k + i]) : 0.0f;
      sv[i] = (i < sk) ? __bfloat162float(state[state_base + i]) : 0.0f;
    }
    const float b_val = bias ? __bfloat162float(bias[c]) : 0.0f;
    for (int s = 0; s < S; ++s) {
      const float xv = __bfloat162float(x[(static_cast<int64_t>(b) * S + s) * C + c]);
      float acc = b_val;
#pragma unroll
      for (int i = 0; i < kMaxConvK; ++i) {
        if (i < sk) acc = fmaf(sv[i], wv[i], acc);
      }
      acc = fmaf(xv, wv[sk], acc);
      if (apply_silu) acc = silu_fast(acc);
      out[(static_cast<int64_t>(b) * S + s) * C + c] = __float2bfloat16_rn(acc);
#pragma unroll
      for (int i = 0; i < kMaxConvK - 1; ++i) {
        if (i < sk - 1) sv[i] = sv[i + 1];
      }
      if (sk >= 1) sv[sk - 1] = xv;
    }
#pragma unroll
    for (int i = 0; i < kMaxConvK; ++i) {
      if (i < sk) state[state_base + i] = __float2bfloat16_rn(sv[i]);
    }
  }
  __syncthreads();
  pdl_trigger();
}

}  // namespace
}  // namespace curated_attn_gdn
}  // namespace laser_hal

extern "C" {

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
    void* stream) {
  using namespace laser_hal::curated_attn_gdn;
  if (!q_bf16 || !k_cache_bf16 || !v_cache_bf16 || !out_ptr) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (batch < 1 || q_len < 1 || q_len > 64 || kv_len < 1 || kv_heads < 1 || (q_heads % kv_heads) != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const bool two_seg = (k_cache2_bf16 != nullptr || v_cache2_bf16 != nullptr);
  if (two_seg) {
    if (!k_cache2_bf16 || !v_cache2_bf16 || k_new_bf16 != nullptr || v_new_bf16 != nullptr ||
        prefix_len_dev != nullptr || kv_seg0_len < 0 || kv_seg0_len > kv_len) {
      return static_cast<int>(cudaErrorInvalidValue);
    }
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (!ensure_ws_ready(st)) return static_cast<int>(cudaErrorMemoryAllocation);

  const int G = q_heads / kv_heads;
  const int rows = G * q_len;
  const int sm_count = ws_state().sm_count;

  int rg_rows = 64;
  int row_groups = (rows + rg_rows - 1) / rg_rows;
  int chunk = 64;
  if ((kv_len + 31) / 32 * batch * kv_heads * row_groups <= sm_count * 4) {
    chunk = 32;
  }
  if (head_dim == 256 && chunk == 64 && (rows * 2 + 2 * 64 * 256 * 2) > 96 * 1024) {
    chunk = 32;
  }

  // Short/mid single-chunk & small-split cluster path (nchunk <= 4, sub=1;
  // 2-kernel splitkv_partial+finalize avoids cluster co-scheduling contention on 82 SMs when nchunk > 4).
  int cluster_sub = 1;
  int cluster_nchunk = (kv_len + chunk - 1) / chunk;

  const int nchunk = (kv_len + chunk - 1) / chunk;
  const size_t o_bytes = static_cast<size_t>(batch) * kv_heads * nchunk * rows * head_dim * sizeof(float);
  const size_t ml_bytes = static_cast<size_t>(batch) * kv_heads * nchunk * rows * sizeof(float2);
  if (o_bytes + ml_bytes + 256 > kAttnScratchBytes) {
    chunk = 128;
  }
  const int final_nchunk = (kv_len + chunk - 1) / chunk;
  const size_t final_o_bytes = ((static_cast<size_t>(batch) * kv_heads * final_nchunk * rows * head_dim * sizeof(float) + 255) / 256) * 256;
  const size_t final_ml_bytes = static_cast<size_t>(batch) * kv_heads * final_nchunk * rows * sizeof(float2);
  if (final_o_bytes + final_ml_bytes > kAttnScratchBytes) {
    return static_cast<int>(cudaErrorMemoryAllocation);
  }

  const int64_t eff_kv_stride = (kv_stride > 0) ? kv_stride : (two_seg ? max(1, kv_seg0_len) : kv_len);
  const int kv_seg1_len = max(1, kv_len - kv_seg0_len);
  const int64_t eff_kv2_stride = (kv2_stride > 0) ? kv2_stride : kv_seg1_len;

  const float s_val = (softmax_scale > 0.0f) ? softmax_scale : (1.0f / sqrtf(static_cast<float>(head_dim)));
  SplitKvLaunchDesc d{};
  d.q = static_cast<const __nv_bfloat16*>(q_bf16);
  d.k_cache = static_cast<__nv_bfloat16*>(k_cache_bf16);
  d.v_cache = static_cast<__nv_bfloat16*>(v_cache_bf16);
  d.k_cache2 = two_seg ? static_cast<const __nv_bfloat16*>(k_cache2_bf16) : nullptr;
  d.v_cache2 = two_seg ? static_cast<const __nv_bfloat16*>(v_cache2_bf16) : nullptr;
  d.k_new = static_cast<const __nv_bfloat16*>(k_new_bf16);
  d.v_new = static_cast<const __nv_bfloat16*>(v_new_bf16);
  d.prefix_len = prefix_len_dev;
  d.ws_o = static_cast<float*>(ws_state().attn_ws);
  d.ws_ml = reinterpret_cast<float2*>(static_cast<uint8_t*>(ws_state().attn_ws) + final_o_bytes);
  d.out = out_ptr;
  d.out_scale = static_cast<uint8_t*>(out_scale);
  d.B = batch;
  d.M = q_len;
  d.L = kv_len;
  d.Hq = q_heads;
  d.Hkv = kv_heads;
  d.G = G;
  d.D = head_dim;
  d.causal = causal;
  d.window_size = window_size;
  d.nchunk = final_nchunk;
  d.out_quant = out_quant_mode;
  d.kv_seg0_len = two_seg ? kv_seg0_len : 0;
  d.scale_log2 = s_val * 1.4426950408889634f;

  if (layout_bhsd) {
    d.q_sh = static_cast<int64_t>(q_len) * head_dim;
    d.q_sm = head_dim;
    d.q_sb = static_cast<int64_t>(q_heads) * d.q_sh;
    d.k_sh = eff_kv_stride * head_dim;
    d.k_sr = head_dim;
    d.k_sb = static_cast<int64_t>(kv_heads) * d.k_sh;
    d.k2_sh = eff_kv2_stride * head_dim;
    d.k2_sr = head_dim;
    d.k2_sb = static_cast<int64_t>(kv_heads) * d.k2_sh;
    d.kn_sh = static_cast<int64_t>(q_len) * head_dim;
    d.kn_sm = head_dim;
    d.kn_sb = static_cast<int64_t>(kv_heads) * d.kn_sh;
  } else {
    d.q_sh = head_dim;
    d.q_sm = static_cast<int64_t>(q_heads) * head_dim;
    d.q_sb = static_cast<int64_t>(q_len) * d.q_sm;
    d.k_sh = head_dim;
    d.k_sr = static_cast<int64_t>(kv_heads) * head_dim;
    d.k_sb = eff_kv_stride * d.k_sr;
    d.k2_sh = head_dim;
    d.k2_sr = static_cast<int64_t>(kv_heads) * head_dim;
    d.k2_sb = eff_kv2_stride * d.k2_sr;
    d.kn_sh = head_dim;
    d.kn_sm = static_cast<int64_t>(kv_heads) * head_dim;
    d.kn_sb = static_cast<int64_t>(q_len) * d.kn_sm;
  }

  const int max_rows_here = min(rg_rows, rows);
  const int rows_pad = (max_rows_here + 15) & ~15;
  const size_t smem_qk = static_cast<size_t>(rows_pad + 2 * chunk) * head_dim * 2;
  const size_t smem_ds = static_cast<size_t>(max_rows_here) * (head_dim + 11) * sizeof(float);
  const bool try_cluster_single =
      (out_quant_mode == LASER_PRECISION_BF16) && (smem_ds <= 96 * 1024);
  if (cluster_sub == 1) cluster_nchunk = final_nchunk;
  const bool use_cluster_single =
      try_cluster_single && (cluster_nchunk >= 1 && cluster_nchunk <= 4) &&
      (smem_qk <= 96 * 1024);

  if (use_cluster_single) {
    d.sub_chunks = cluster_sub;
    d.nchunk = cluster_nchunk;
    d.rg_rows = rg_rows;
  } else {
    d.sub_chunks = 1;
    d.nchunk = final_nchunk;
    d.rg_rows = 64;
    row_groups = (rows + 63) / 64;
  }
  d.layout_bhsd = layout_bhsd;

  const size_t smem = use_cluster_single ? std::max(smem_qk, smem_ds) : smem_qk;
  const dim3 grid(d.nchunk, kv_heads * row_groups, batch);
  const dim3 block(128);

  cudaError_t err = cudaSuccess;
#define LAUNCH_SPLITKV(D_CONST, CHUNK_CONST)                                                                 \
  do {                                                                                                       \
    if (use_cluster_single) {                                                                                \
      if (d.nchunk == 1) {                                                                                   \
        auto* k_fn = splitkv_single_mma_kernel<D_CONST, CHUNK_CONST>;                                        \
        if (smem > 48 * 1024) {                                                                              \
          cudaFuncSetAttribute(k_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));   \
        }                                                                                                    \
        return static_cast<int>(laser_hal::launch_with_pdl(                                                  \
            k_fn, grid, block, smem, st, enable_pdl, d));                                                    \
      }                                                                                                      \
      auto launch_cl = [&](auto* k_fn) -> int {                                                              \
        if (smem > 48 * 1024) {                                                                              \
          cudaFuncSetAttribute(k_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));   \
        }                                                                                                    \
        return static_cast<int>(laser_hal::launch_with_pdl(                                                  \
            k_fn, grid, block, smem, st, enable_pdl, d));                                                    \
      };                                                                                                     \
      switch (d.nchunk) {                                                                                    \
        case 2: return launch_cl(splitkv_cluster_mma_kernel<D_CONST, CHUNK_CONST, 2>);                       \
        case 3: return launch_cl(splitkv_cluster_mma_kernel<D_CONST, CHUNK_CONST, 3>);                       \
        case 4: return launch_cl(splitkv_cluster_mma_kernel<D_CONST, CHUNK_CONST, 4>);                       \
        case 5: return launch_cl(splitkv_cluster_mma_kernel<D_CONST, CHUNK_CONST, 5>);                       \
        case 6: return launch_cl(splitkv_cluster_mma_kernel<D_CONST, CHUNK_CONST, 6>);                       \
        case 7: return launch_cl(splitkv_cluster_mma_kernel<D_CONST, CHUNK_CONST, 7>);                       \
        case 8: return launch_cl(splitkv_cluster_mma_kernel<D_CONST, CHUNK_CONST, 8>);                       \
        default: break;                                                                                      \
      }                                                                                                      \
    }                                                                                                        \
    auto* k_fn = splitkv_partial_mma_kernel<D_CONST, CHUNK_CONST>;                                           \
    if (smem > 48 * 1024) {                                                                                  \
      cudaFuncSetAttribute(k_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));       \
    }                                                                                                        \
    err = laser_hal::launch_with_pdl(k_fn, grid, block, smem, st, enable_pdl, d);                            \
    if (err != cudaSuccess) return static_cast<int>(err);                                                    \
    return static_cast<int>(laser_hal::launch_with_pdl(                                                      \
        splitkv_finalize_kernel<D_CONST>, dim3(batch * kv_heads * rows), dim3(32), 0, st, enable_pdl, d, layout_bhsd)); \
  } while (0)

  if (head_dim == 64) {
    if (chunk == 32) LAUNCH_SPLITKV(64, 32);
    else if (chunk == 64) LAUNCH_SPLITKV(64, 64);
    else LAUNCH_SPLITKV(64, 128);
  } else if (head_dim == 128) {
    if (chunk == 32) LAUNCH_SPLITKV(128, 32);
    else if (chunk == 64) LAUNCH_SPLITKV(128, 64);
    else LAUNCH_SPLITKV(128, 128);
  } else {
    if (chunk == 32) LAUNCH_SPLITKV(256, 32);
    else if (chunk == 64) LAUNCH_SPLITKV(256, 64);
    else LAUNCH_SPLITKV(256, 128);
  }
#undef LAUNCH_SPLITKV
}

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
    void* stream) {
  return laser_curated_splitkv_attn_ring_sm120(
      q_bf16, k_cache_bf16, v_cache_bf16, k_new_bf16, v_new_bf16, prefix_len_dev,
      out_ptr, out_scale, batch, q_len, kv_len, q_heads, kv_heads, head_dim,
      kv_len, nullptr, nullptr, 0, 0,
      causal, window_size, softmax_scale, layout_bhsd, out_quant_mode,
      enable_pdl, stream);
}

int laser_curated_splitkv_attn_qkv_ex2_sm120(
    const void* qkv_bf16,
    const void* rope_cos_or_packed_bf16,
    const void* rope_sin_bf16,
    void* k_cache_bf16,
    void* v_cache_bf16,
    const int32_t* prefix_len_dev,
    void* out_ptr,
    void* /*out_scale*/,
    int batch,
    int q_len,
    int kv_len,
    int prefix_len,
    int q_heads,
    int kv_heads,
    int head_dim,
    int kv_stride,
    int causal,
    int /*window_size*/,
    float softmax_scale,
    int layout_bhsd,
    int out_quant_mode,
    int rotate_half,
    int cos_sin_full_dim,
    int cos_sin_is_batched,
    int write_kv_cache,
    int enable_pdl,
    void* stream) {
  using namespace laser_hal::curated_attn_gdn;
  if (!qkv_bf16 || !rope_cos_or_packed_bf16 || !k_cache_bf16 || !v_cache_bf16 || !out_ptr ||
      batch < 1 || q_len < 1 || kv_len < 1 || kv_heads < 1 || (q_heads % kv_heads) != 0 ||
      out_quant_mode != LASER_PRECISION_BF16) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const int max_sub = (head_dim == 256) ? 2 : 4;
  int sub = 0, ctas = 0;
  for (int s = 1; s <= max_sub; ++s) {
    const int c = (kv_len + s * 64 - 1) / (s * 64);
    if (c <= 8) { sub = s; ctas = c; break; }
  }
  if (sub == 0 || ctas < 1) return static_cast<int>(cudaErrorInvalidValue);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (!ensure_ws_ready(st)) return static_cast<int>(cudaErrorMemoryAllocation);

  const int G = q_heads / kv_heads;
  const int queries = q_len * G;
  const int qtiles = (queries + 15) / 16;
  const size_t q_words = (head_dim / 32) * 2 * 4 * 32;
  const size_t p_words = 8 * 2 * 32;
  const size_t stat_words = 2 * 8 * 16;
  const size_t w_words = 16 * 9;
  const size_t v_stride = head_dim * 2 + 16;
  const size_t smem = (q_words + stat_words + w_words + sub * p_words) * 4 + static_cast<size_t>(sub) * 64 * v_stride;
  const size_t partial_floats = static_cast<size_t>(batch * kv_heads) * qtiles * ctas * (16 * head_dim + 32);
  if (smem > 96 * 1024 || partial_floats * sizeof(float) > kAttnScratchBytes) {
    return static_cast<int>(cudaErrorInvalidValue);
  }

  const int eff_kv_stride =
      (kv_stride > 0) ? kv_stride : ((!write_kv_cache && prefix_len > 0) ? prefix_len : kv_len);
  const float s_val = (softmax_scale > 0.0f) ? softmax_scale : (1.0f / sqrtf(static_cast<float>(head_dim)));
  const dim3 grid(qtiles, ctas, batch * kv_heads);
  const dim3 block(256);

  auto launch_qkv_d = [&](auto d_const) -> int {
    constexpr int D_C = decltype(d_const)::value;
    auto* k_fn = cluster_splitkv_qkv_kernel<D_C>;
    if (smem > 48 * 1024) {
      cudaFuncSetAttribute(k_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    }
    cudaLaunchConfig_t lc = {};
    lc.gridDim = grid;
    lc.blockDim = block;
    lc.dynamicSmemBytes = smem;
    lc.stream = st;
    cudaLaunchAttribute attrs[2];
    int n_attrs = 0;
    if (ctas > 1) {
      attrs[n_attrs].id = cudaLaunchAttributeClusterDimension;
      attrs[n_attrs].val.clusterDim = {1u, static_cast<unsigned>(ctas), 1u};
      ++n_attrs;
    }
    if (enable_pdl) {
      attrs[n_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attrs[n_attrs].val.programmaticStreamSerializationAllowed = 1;
      ++n_attrs;
    }
    lc.attrs = attrs;
    lc.numAttrs = n_attrs;
    return static_cast<int>(cudaLaunchKernelEx(
        &lc, k_fn,
        static_cast<const __nv_bfloat16*>(qkv_bf16),
        static_cast<const __nv_bfloat16*>(rope_cos_or_packed_bf16),
        static_cast<const __nv_bfloat16*>(rope_sin_bf16),
        static_cast<__nv_bfloat16*>(k_cache_bf16),
        static_cast<__nv_bfloat16*>(v_cache_bf16),
        static_cast<__nv_bfloat16*>(out_ptr),
        static_cast<float*>(ws_state().attn_ws),
        prefix_len_dev,
        batch, q_len, q_heads, kv_heads, kv_len, prefix_len, eff_kv_stride,
        s_val, sub, causal, layout_bhsd,
        rotate_half, cos_sin_full_dim, cos_sin_is_batched, write_kv_cache));
  };
  if (head_dim == 64) return launch_qkv_d(std::integral_constant<int, 64>{});
  if (head_dim == 128) return launch_qkv_d(std::integral_constant<int, 128>{});
  return launch_qkv_d(std::integral_constant<int, 256>{});
}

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
    void* stream) {
  const int write_kv_cache = (kv_stride > 0 && kv_stride < kv_len) ? 0 : 1;
  return laser_curated_splitkv_attn_qkv_ex2_sm120(
      qkv_bf16, rope_cos_or_packed_bf16, rope_sin_bf16, k_cache_bf16, v_cache_bf16,
      prefix_len_dev, out_ptr, out_scale, batch, q_len, kv_len, prefix_len,
      q_heads, kv_heads, head_dim, kv_stride, causal, window_size, softmax_scale,
      layout_bhsd, out_quant_mode, rotate_half, cos_sin_full_dim, cos_sin_is_batched,
      write_kv_cache, enable_pdl, stream);
}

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
    void* stream) {
  return laser_curated_splitkv_attn_qkv_ex_sm120(
      qkv_bf16, rope_cos_sin_bf16, nullptr, k_cache_bf16, v_cache_bf16,
      prefix_len_dev, out_ptr, out_scale, batch, q_len, kv_len, prefix_len,
      q_heads, kv_heads, head_dim, kv_stride, causal, window_size,
      softmax_scale, layout_bhsd, out_quant_mode,
      0, 0, 1, enable_pdl, stream);
}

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
    void* stream) {
  using namespace laser_hal::curated_attn_gdn;
  if (!q_ptr || !k_ptr || !v_ptr || !out_ptr || batch < 1 || q_len < 1 || kv_len < 1) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const float s_val = (softmax_scale > 0.0f) ? softmax_scale : (1.0f / sqrtf(static_cast<float>(head_dim)));

  if (attn_mode == LASER_ATTN_CROSS && q_len <= 64 &&
      (head_dim == 64 || head_dim == 128 || head_dim == 256)) {
    return laser_curated_splitkv_attn_sm120(
        q_ptr, const_cast<void*>(k_ptr), const_cast<void*>(v_ptr), nullptr, nullptr, nullptr,
        out_ptr, out_sf, batch, q_len, kv_len, q_heads, kv_heads, head_dim,
        0, 0, s_val, layout_bhsd, out_quant_mode, enable_pdl, stream);
  }

  // Dedicated head_dim == 72 non-causal ViT attention: Persistent Stream-K (FP16 P@V + optional FP8 out)
  if (attn_mode == LASER_ATTN_NONCAUSAL_VIT && head_dim == 72 && q_len == kv_len && q_heads == kv_heads &&
      precision_mode == LASER_PRECISION_BF16) {
    const int64_t row_stride = layout_bhsd ? 72 : static_cast<int64_t>(q_heads) * 72;
    const int64_t head_stride = layout_bhsd ? static_cast<int64_t>(q_len) * 72 : 72;
    const int64_t batch_stride = static_cast<int64_t>(q_len) * q_heads * 72;
    if (ensure_ws_ready(st)) {
      const int qtiles = (q_len + 63) / 64;
      const int ktiles = (q_len + 63) / 64;
      const int units = batch * q_heads * qtiles * ktiles;
      const int max_blocks = 2 * ws_state().sm_count;
      const int nb0 = std::min(max_blocks, std::max(1, units));
      const int share = (units + nb0 - 1) / nb0;
      const int nb = (units + share - 1) / share;
      const size_t o_bytes = ((static_cast<size_t>(nb) * 2 * 64 * 72 * sizeof(float) + 255) / 256) * 256;
      const size_t ml_bytes = ((static_cast<size_t>(nb) * 2 * 64 * 2 * sizeof(float) + 255) / 256) * 256;
      const size_t cnt_bytes = static_cast<size_t>(batch) * q_heads * qtiles * sizeof(int);
      if (o_bytes + ml_bytes + cnt_bytes <= kAttnScratchBytes) {
        auto* ws_b = static_cast<uint8_t*>(ws_state().attn_ws);
        Vit72StreamkDesc desc{};
        desc.q = static_cast<const __nv_bfloat16*>(q_ptr);
        desc.k = static_cast<const __nv_bfloat16*>(k_ptr);
        desc.v = static_cast<const __nv_bfloat16*>(v_ptr);
        desc.out = out_ptr;
        desc.fp8_scale = static_cast<const float*>(out_sf);
        desc.batch = batch;
        desc.L = q_len;
        desc.H = q_heads;
        desc.qtiles = qtiles;
        desc.ktiles = ktiles;
        desc.units = units;
        desc.share = share;
        desc.row_stride = row_stride;
        desc.head_stride = head_stride;
        desc.batch_stride = batch_stride;
        desc.scale_log2 = s_val * 1.4426950408889634f;
        desc.o_part = reinterpret_cast<float*>(ws_b);
        desc.ml_part = reinterpret_cast<float*>(ws_b + o_bytes);
        desc.counters = reinterpret_cast<int*>(ws_b + o_bytes + ml_bytes);
        const int is_fp8_out = (out_quant_mode == LASER_PRECISION_FP8 && out_sf != nullptr) ? 1 : 0;
        constexpr size_t kSkSmem = static_cast<size_t>(64) * 88 * 2 * 2 + 16;
        return static_cast<int>(laser_hal::launch_with_pdl(
            vit_attn72_streamk_kernel, dim3(nb), dim3(128), kSkSmem, st, enable_pdl,
            desc, is_fp8_out));
      }
    }
    if (out_quant_mode == LASER_PRECISION_BF16) {
      const size_t smem = (128 * 88 + 64 * 88 + 64 * 72) * sizeof(__nv_bfloat16);
      const dim3 grid((q_len + 127) / 128, q_heads, batch);
      return static_cast<int>(laser_hal::launch_with_pdl(
          vit_d72_bf16_kernel, grid, dim3(128), smem, st, enable_pdl,
          static_cast<const __nv_bfloat16*>(q_ptr),
          static_cast<const __nv_bfloat16*>(k_ptr),
          static_cast<const __nv_bfloat16*>(v_ptr),
          static_cast<__nv_bfloat16*>(out_ptr),
          q_len, q_heads, row_stride, head_stride, batch_stride, s_val));
    }
  }

  // Upgraded FP8 causal GQA FlashAttention (head_dim == 128, 128x64 8-warp + optional Fp4Out)
  if (attn_mode == LASER_ATTN_CAUSAL_GQA && precision_mode == LASER_PRECISION_FP8 &&
      head_dim == 128 && q_len == kv_len && (q_heads % kv_heads) == 0) {
    constexpr size_t kFmhaSmem = 128 * 128 + 2 * 64 * 128 + 128 * (64 + 8) + 64 * 128;
    if (out_quant_mode == LASER_PRECISION_NVFP4 && !layout_bhsd && out_sf != nullptr) {
      const dim3 grid128(q_heads, (q_len + 127) / 128, batch);
      auto* k_fn = fmha_fp8_causal_gqa_128_kernel<true>;
      cudaFuncSetAttribute(k_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kFmhaSmem));
      return static_cast<int>(laser_hal::launch_with_pdl(
          k_fn, grid128, dim3(256), kFmhaSmem, st, enable_pdl,
          static_cast<const __nv_fp8_e4m3*>(q_ptr),
          static_cast<const __nv_fp8_e4m3*>(k_ptr),
          static_cast<const __nv_fp8_e4m3*>(v_ptr),
          nullptr,
          static_cast<uint8_t*>(out_ptr),
          static_cast<uint8_t*>(out_sf),
          s_val, q_len, q_heads, kv_heads, layout_bhsd));
    }
    if (out_quant_mode == LASER_PRECISION_BF16) {
      const dim3 grid128(q_heads, (q_len + 127) / 128, batch);
      auto* k_fn = fmha_fp8_causal_gqa_128_kernel<false>;
      cudaFuncSetAttribute(k_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kFmhaSmem));
      return static_cast<int>(laser_hal::launch_with_pdl(
          k_fn, grid128, dim3(256), kFmhaSmem, st, enable_pdl,
          static_cast<const __nv_fp8_e4m3*>(q_ptr),
          static_cast<const __nv_fp8_e4m3*>(k_ptr),
          static_cast<const __nv_fp8_e4m3*>(v_ptr),
          static_cast<__nv_bfloat16*>(out_ptr),
          nullptr, nullptr,
          s_val, q_len, q_heads, kv_heads, layout_bhsd));
    }
  }

  // General BF16 prefill / causal GQA / cross attention (D in {64, 128, 256})
  const float scale_log2 = s_val * 1.4426950408889634f;
  const bool is_causal = (attn_mode == LASER_ATTN_CAUSAL_GQA);
  const int kBM = (head_dim == 256) ? 32 : 64;
  const int kBN = (head_dim == 256) ? 32 : 64;
  const int kThreads = (kBM / 16) * 32;
  const dim3 grid((q_len + kBM - 1) / kBM, q_heads, batch);
  const size_t smem = static_cast<size_t>(kBM + 2 * kBN) * head_dim * sizeof(__nv_bfloat16);

#define LAUNCH_PREFILL(D_CONST, CAUSAL_CONST)                                                               \
  do {                                                                                                      \
    auto* k_fn = prefill_bf16_mma_kernel<D_CONST, CAUSAL_CONST>;                                            \
    if (smem > 48 * 1024) {                                                                                 \
      cudaFuncSetAttribute(k_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));      \
    }                                                                                                       \
    return static_cast<int>(laser_hal::launch_with_pdl(                                                     \
        k_fn, grid, dim3(kThreads), smem, st, enable_pdl,                                                   \
        static_cast<const __nv_bfloat16*>(q_ptr),                                                           \
        static_cast<const __nv_bfloat16*>(k_ptr),                                                           \
        static_cast<const __nv_bfloat16*>(v_ptr),                                                           \
        static_cast<__nv_bfloat16*>(out_ptr),                                                               \
        batch, q_len, kv_len, q_heads, kv_heads, scale_log2, layout_bhsd));                                 \
  } while (0)

  if (head_dim == 48) {
    if (is_causal) LAUNCH_PREFILL(48, true);
    else LAUNCH_PREFILL(48, false);
  } else if (head_dim == 64) {
    if (is_causal) LAUNCH_PREFILL(64, true);
    else LAUNCH_PREFILL(64, false);
  } else if (head_dim == 80) {
    if (is_causal) LAUNCH_PREFILL(80, true);
    else LAUNCH_PREFILL(80, false);
  } else if (head_dim == 128) {
    if (is_causal) LAUNCH_PREFILL(128, true);
    else LAUNCH_PREFILL(128, false);
  } else if (head_dim == 256) {
    if (is_causal) LAUNCH_PREFILL(256, true);
    else LAUNCH_PREFILL(256, false);
  }
#undef LAUNCH_PREFILL
  return static_cast<int>(cudaErrorInvalidValue);
}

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
    void* stream) {
  return laser_curated_prefill_attn_ex_sm120(
      q_ptr, k_ptr, v_ptr, out_ptr, out_sf, batch, q_len, kv_len, q_heads, kv_heads,
      head_dim, attn_mode, precision_mode, LASER_PRECISION_BF16, softmax_scale,
      layout_bhsd, enable_pdl, stream);
}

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
    void* stream) {
  using namespace laser_hal::curated_attn_gdn;
  if (!q_bf16 || !k_bf16 || !v_bf16 || !o_bf16 || batch < 1 ||
      seq_len < 1 || h_k < 1 || h_v < 1 || h_v > 65535 || h_v % h_k ||
      d_k < 1 || d_k > 256 || d_v < 1 || d_v > 256) {
    // The recurrent implementation keeps Dk entries in each thread and
    // assigns one thread per value column. Its grid.y is the value head.
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const float s_val = (scale > 0.0f) ? scale : (1.0f / sqrtf(static_cast<float>(d_k)));

  if (seq_len > 1 && d_k == kGdnD && d_v == kGdnD && ensure_ws_ready(st)) {
    const int NT = 1 + (seq_len - 1) / kGdnBt;
    const size_t padded = static_cast<size_t>(NT) * kGdnBt;
    // The chunk algorithm is separable along B. Budget each sequence in
    // the fixed arena, leaving Q/K/V and the optional gate/state tensors in
    // their original, *unpadded* external layouts. A final partial batch
    // uses the same arena offsets and no additional capture-time storage.
    auto align256 = [](size_t x) -> size_t { return (x + 255ULL) & ~255ULL; };
    const size_t seq_bytes = padded * h_v * kGdnD * sizeof(__nv_bfloat16);
    const size_t gate_bytes = align256(padded * h_v * sizeof(float));
    const size_t chunk_bytes = static_cast<size_t>(NT) * h_v * kGdnD * kGdnD * sizeof(__nv_bfloat16);
    const size_t bytes_per_batch = 5 * seq_bytes + gate_bytes + chunk_bytes;
    const int capacity = std::min(batch, static_cast<int>(kGdnScratchBytes / bytes_per_batch));
    if (capacity > 0) {
      const int Tp = static_cast<int>(padded);
      auto* base = static_cast<uint8_t*>(ws_state().gdn_ws);
      const size_t plane = capacity * seq_bytes;
      auto* q_n = reinterpret_cast<__nv_bfloat16*>(base);
      auto* k_n = reinterpret_cast<__nv_bfloat16*>(base + plane);
      auto* w_b = reinterpret_cast<__nv_bfloat16*>(base + 2 * plane);
      auto* u_b = reinterpret_cast<__nv_bfloat16*>(base + 3 * plane);
      auto* vn_b = reinterpret_cast<__nv_bfloat16*>(base + 4 * plane);
      auto* gc_f = reinterpret_cast<float*>(base + 5 * plane);
      auto* hc_b = reinterpret_cast<__nv_bfloat16*>(base + 5 * plane + capacity * gate_bytes);
      for (int first = 0; first < batch;) {
        const int count = std::min(capacity, batch - first);
        const size_t rows = static_cast<size_t>(first) * seq_len;
        const size_t qk = rows * h_k * d_k, vo = rows * h_v * d_v;
        const size_t state = static_cast<size_t>(first) * h_v * d_k * d_v;
        const size_t gate = rows * h_v * (g_is_bf16 ? sizeof(__nv_bfloat16) : sizeof(float));
        auto advanceGate = [gate](const void* ptr) -> const void* {
          return ptr ? static_cast<const uint8_t*>(ptr) + gate : nullptr;
        };
        // All three stages use the same stream and wait on their predecessor
        // before touching the workspace, including between successive tiles.
        cudaError_t err = laser_hal::launch_with_pdl(
            gdn_c32_prep_kernel, dim3(NT, count, h_v), dim3(128), 0, st, enable_pdl,
            static_cast<const __nv_bfloat16*>(q_bf16) + qk,
            static_cast<const __nv_bfloat16*>(k_bf16) + qk,
            static_cast<const __nv_bfloat16*>(v_bf16) + vo,
            advanceGate(g_ptr), advanceGate(beta_ptr), q_n, k_n, w_b, u_b, gc_f,
            count, seq_len, Tp, NT, h_k, h_v, s_val,
            use_qk_l2norm, use_g, use_beta_sigmoid, g_is_bf16);
        if (err != cudaSuccess) return static_cast<int>(err);
        err = laser_hal::launch_with_pdl(
            gdn_c32_state_kernel, dim3(count, h_v, 8), dim3(128), 0, st, enable_pdl,
            k_n, w_b, u_b, gc_f,
            h0_fp32 ? static_cast<const float*>(h0_fp32) + state : nullptr,
            hc_b, vn_b, ht_fp32 ? static_cast<float*>(ht_fp32) + state : nullptr,
            count, seq_len, Tp, NT, h_v, store_final_state);
        if (err != cudaSuccess) return static_cast<int>(err);
        err = laser_hal::launch_with_pdl(
            gdn_c32_out_kernel, dim3(NT, count, h_v), dim3(256), 0, st, enable_pdl,
            q_n, k_n, hc_b, vn_b, gc_f, static_cast<__nv_bfloat16*>(o_bf16) + vo,
            count, seq_len, Tp, NT, h_v);
        if (err != cudaSuccess) return static_cast<int>(err);
        first += count;
      }
      return static_cast<int>(cudaSuccess);
    }
  }

  int threads = 32;
  while (threads < d_v && threads < 256) threads <<= 1;
  const size_t smem = static_cast<size_t>(2 * d_k) * sizeof(float);
  return static_cast<int>(laser_hal::launch_with_pdl(
      gdn_recurrent_fallback_kernel, dim3(batch, h_v), dim3(threads), smem, st, enable_pdl,
      static_cast<const __nv_bfloat16*>(q_bf16),
      static_cast<const __nv_bfloat16*>(k_bf16),
      static_cast<const __nv_bfloat16*>(v_bf16),
      g_ptr, beta_ptr, static_cast<const float*>(h0_fp32),
      static_cast<__nv_bfloat16*>(o_bf16),
      static_cast<float*>(ht_fp32),
      batch, seq_len, h_k, h_v, d_k, d_v, s_val,
      use_qk_l2norm, use_g, use_beta_sigmoid, store_final_state, g_is_bf16));
}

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
    void* stream) {
  using namespace laser_hal::curated_attn_gdn;
  if (!x_bf16 || !weight_bf16 || !out_bf16 || batch < 1 || seq_len < 1 || channels < 1 ||
      kernel_size < 1 || kernel_size > kMaxConvK) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int blocks_c = (channels + 255) / 256;
  if (state_bf16 != nullptr) {
    return static_cast<int>(laser_hal::launch_with_pdl(
        causal_conv1d_state_update_kernel,
        dim3(blocks_c, batch), dim3(256), 0, st, enable_pdl,
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const __nv_bfloat16*>(weight_bf16),
        static_cast<const __nv_bfloat16*>(bias_bf16),
        static_cast<__nv_bfloat16*>(out_bf16),
        static_cast<__nv_bfloat16*>(state_bf16),
        batch, seq_len, channels, kernel_size, apply_silu));
  }
  return static_cast<int>(laser_hal::launch_with_pdl(
      causal_conv1d_fwd_kernel,
      dim3(blocks_c, seq_len, batch), dim3(256), 0, st, enable_pdl,
      static_cast<const __nv_bfloat16*>(x_bf16),
      static_cast<const __nv_bfloat16*>(weight_bf16),
      static_cast<const __nv_bfloat16*>(bias_bf16),
      static_cast<__nv_bfloat16*>(out_bf16),
      batch, seq_len, channels, kernel_size, apply_silu));
}

void laser_curated_init_attn_gdn_workspaces(int device_id) {
  laser_hal::curated_attn_gdn::init_ws_impl(device_id);
}

}  // extern "C"
