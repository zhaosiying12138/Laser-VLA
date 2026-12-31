// SPDX-License-Identifier: Apache-2.0
// ATTRIBUTION: source_repo=laser-vla-local commit=phase2-sm120 file=csrc/kernels/action_megakernel_pdl.cu symbol=laser_action_megakernel_pdl_sm120 license=Apache-2.0
// ATTRIBUTION: source_repo=laser-vla-local commit=phase2-sm120 file=csrc/kernels/action_megakernel_pdl.cu symbol=launch_laser_action_loop_sm120;action_loop_persistent_kernel license=Apache-2.0
// ATTRIBUTION: source_repo=https://github.com/LiangSu8899/FlashRT.git commit=a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004 file=csrc/kernels/pdl_launch.cuh;csrc/kernels/megakernel/action_ffn_megakernel_v6t_sm120.cu;csrc/kernels/nvfp4_skinny_common.cuh symbol=flash_rt::pdl::launch;pdl_trigger;pdl_wait;action_ffn_v6t;mega_kernel;ldg_pre8;ld32_poll license=Apache-2.0
// ATTRIBUTION: source_repo=https://github.com/LiangSu8899/FlashRT.git commit=a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004 file=csrc/kernels/nvfp4_skinny_common.cuh symbol=mega_kernel;ldg_pre8;ld32_poll license=Apache-2.0

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#include "laser_curated_sm120.h"
#include "laser_pdl_helper.cuh"
#include "laser_sm120_kernels.h"

namespace laser_hal {

namespace {

constexpr int kMaxDevices = 16;
constexpr size_t kDefaultMegaScratchBytes = 32ULL * 1024ULL * 1024ULL;
constexpr size_t kFallbackMegaScratchBytes = 8ULL * 1024ULL * 1024ULL;

struct DeviceMegaState {
  int sm_count = 0;
  void* scratch_ptr = nullptr;
  size_t scratch_bytes = 0;
  bool scratch_ready = false;
};

std::mutex g_mega_mu;
DeviceMegaState g_dev_state[kMaxDevices];

inline int resolve_device_id(int device_id) {
  int dev = device_id;
  if (dev < 0) {
    if (cudaGetDevice(&dev) != cudaSuccess) {
      dev = 0;
    }
  }
  if (dev < 0 || dev >= kMaxDevices) {
    dev = 0;
  }
  return dev;
}

inline size_t align256(size_t v) {
  return (v + 255ULL) & ~255ULL;
}

__device__ __forceinline__ float apply_act(float x, uint32_t act_kind) {
  if (act_kind == LASER_EPILOGUE_GELU) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
  } else if (act_kind == LASER_EPILOGUE_SILU) {
    return x / (1.0f + expf(-x));
  }
  return x;
}

__device__ __forceinline__ float apply_glu_act(float gate, uint32_t act_kind) {
  if (act_kind == LASER_EPILOGUE_GELU) {
    return 0.5f * gate * (1.0f + tanhf(0.7978845608028654f * (gate + 0.044715f * gate * gate * gate)));
  }
  return gate / (1.0f + expf(-gate));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ uint32_t pack_bf16x2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
  const uint32_t u0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&lo));
  const uint32_t u1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi));
  return u0 | (u1 << 16);
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float d[4],
    const uint32_t a[4],
    const uint32_t b[2],
    const float c[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ float warp_dot_bf16_row(
    const float* __restrict__ vec_f,
    const __nv_bfloat16* __restrict__ row_ptr,
    int dim,
    int lane) {
  float acc = 0.0f;
  const bool aligned_16 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15) == 0);
  const int dim8 = aligned_16 ? (dim & ~7) : 0;
  if (aligned_16 && dim8 > 0) {
    const uint4* __restrict__ r4 = reinterpret_cast<const uint4*>(row_ptr);
    const int n4 = dim8 >> 3;
    for (int i = lane; i < n4; i += 32) {
      const uint4 pack = __ldg(&r4[i]);
      const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pack);
      const int base = i << 3;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 w2 = __bfloat1622float2(p2[j]);
        acc += vec_f[base + j * 2] * w2.x + vec_f[base + j * 2 + 1] * w2.y;
      }
    }
  }
  const int dim2 = dim & ~1;
  if (dim8 < dim2 && ((reinterpret_cast<uintptr_t>(row_ptr) & 3) == 0)) {
    const __nv_bfloat162* __restrict__ r2 = reinterpret_cast<const __nv_bfloat162*>(row_ptr);
    for (int i = (dim8 >> 1) + lane; i < (dim2 >> 1); i += 32) {
      const float2 w2 = __bfloat1622float2(__ldg(&r2[i]));
      const int base = i << 1;
      acc += vec_f[base] * w2.x + vec_f[base + 1] * w2.y;
    }
    for (int d = dim2 + lane; d < dim; d += 32) {
      acc += vec_f[d] * __bfloat162float(__ldg(&row_ptr[d]));
    }
  } else {
    for (int d = dim8 + lane; d < dim; d += 32) {
      acc += vec_f[d] * __bfloat162float(__ldg(&row_ptr[d]));
    }
  }
  return warp_reduce_sum(acc);
}

__device__ __forceinline__ float warp_dot_bf16_bf16_row(
    const __nv_bfloat16* __restrict__ vec_b,
    const __nv_bfloat16* __restrict__ row_ptr,
    int dim,
    int lane) {
  float acc = 0.0f;
  const bool aligned_16 =
      ((reinterpret_cast<uintptr_t>(vec_b) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(row_ptr) & 15) == 0);
  const int dim8 = aligned_16 ? (dim & ~7) : 0;
  if (aligned_16 && dim8 > 0) {
    const uint4* __restrict__ a4 = reinterpret_cast<const uint4*>(vec_b);
    const uint4* __restrict__ b4 = reinterpret_cast<const uint4*>(row_ptr);
    const int n4 = dim8 >> 3;
    for (int i = lane; i < n4; i += 32) {
      const uint4 pa = __ldg(&a4[i]);
      const uint4 pb = __ldg(&b4[i]);
      const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&pa);
      const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&pb);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fa = __bfloat1622float2(a2[j]);
        const float2 fb = __bfloat1622float2(b2[j]);
        acc += fa.x * fb.x + fa.y * fb.y;
      }
    }
  }
  for (int d = dim8 + lane; d < dim; d += 32) {
    acc += __bfloat162float(__ldg(&vec_b[d])) * __bfloat162float(__ldg(&row_ptr[d]));
  }
  return warp_reduce_sum(acc);
}

__device__ __forceinline__ void grid_barrier(
    uint32_t* __restrict__ cnt_ptr,
    uint32_t* __restrict__ sense_ptr,
    uint32_t num_ctas,
    uint32_t& local_sense) {
  if (num_ctas <= 1u) {
    __syncthreads();
    return;
  }
  __syncthreads();
  const uint32_t next_sense = local_sense ^ 1u;
  if (threadIdx.x == 0) {
    __threadfence();
    const uint32_t old = atomicAdd(cnt_ptr, 1u);
    if (old == num_ctas - 1u) {
      *reinterpret_cast<volatile uint32_t*>(cnt_ptr) = 0u;
      __threadfence();
      *reinterpret_cast<volatile uint32_t*>(sense_ptr) = next_sense;
    } else {
      while (*reinterpret_cast<volatile uint32_t*>(sense_ptr) != next_sense) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __nanosleep(16);
#endif
      }
    }
  }
  __syncthreads();
  local_sense = next_sense;
}

// Persistent multi-CTA SM120 TensorCore Action MegaKernel with AdaRMS/AdaLN + SwiGLU/GeGLU + PDL
__global__ void action_megakernel_persistent_pdl_exec_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ cond_in,
    const ActionStepDesc* __restrict__ step_descs,
    __nv_bfloat16* __restrict__ x_out,
    float* __restrict__ g_x,
    __nv_bfloat16* __restrict__ g_normed,
    __nv_bfloat16* __restrict__ g_ffn,
    uint32_t* __restrict__ barrier_cnt,
    uint32_t* __restrict__ barrier_sense,
    int batch,
    int hidden_dim,
    int ffn_dim,
    int total_descs) {
  pdl_wait();

  const int num_ctas = gridDim.x;
  const int cta = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int num_warps = blockDim.x >> 5;
  const int group_id = lane >> 2;
  const int t4 = lane & 3;
  uint32_t local_sense = 0u;

  __shared__ __nv_bfloat16 s_A[16][72];
  __shared__ __nv_bfloat16 s_B[64][72];
  __shared__ float s_gate[16][36];
  __shared__ float s_reduce[32];

  const int64_t total_x = static_cast<int64_t>(batch) * hidden_dim;
  const int64_t global_tid = static_cast<int64_t>(cta) * blockDim.x + tid;
  const int64_t global_stride = static_cast<int64_t>(num_ctas) * blockDim.x;
  for (int64_t i = global_tid; i < total_x; i += global_stride) {
    g_x[i] = __bfloat162float(__ldg(&x_in[i]));
  }
  grid_barrier(barrier_cnt, barrier_sense, static_cast<uint32_t>(num_ctas), local_sense);

  const int m_tiles = (batch + 15) / 16;

  for (int idx = 0; idx < total_descs; ++idx) {
    const ActionStepDesc desc = step_descs[idx];
    const bool is_glu = (desc.reserved & 1u) != 0u;
    const bool broadcast_cond = (desc.reserved & 2u) != 0u;
    const bool has_ada = (desc.reserved & 12u) != 0u;
    const bool has_res_gate = (desc.reserved & 8u) != 0u;
    const int cond_stride = has_res_gate ? (3 * hidden_dim) : (has_ada ? (2 * hidden_dim) : hidden_dim);

    const __nv_bfloat16* norm_w = reinterpret_cast<const __nv_bfloat16*>(desc.norm_w_ptr);
    const __nv_bfloat16* w_in = reinterpret_cast<const __nv_bfloat16*>(desc.w_in_ptr);
    const __nv_bfloat16* bias = reinterpret_cast<const __nv_bfloat16*>(desc.bias_ptr);
    const __nv_bfloat16* w_out = reinterpret_cast<const __nv_bfloat16*>(desc.w_out_ptr);

    // Stage 1: Row-wise RMSNorm (+ optional AdaRMS/AdaLN scale/shift or additive cond)
    for (int b = cta; b < batch; b += num_ctas) {
      const float* row_x = g_x + static_cast<int64_t>(b) * hidden_dim;
      __nv_bfloat16* row_out = g_normed + static_cast<int64_t>(b) * hidden_dim;
      const __nv_bfloat16* row_cond =
          (cond_in != nullptr) ? (cond_in + static_cast<int64_t>(broadcast_cond ? 0 : b) * cond_stride)
                               : nullptr;

      float sq_sum = 0.0f;
      for (int d = tid; d < hidden_dim; d += blockDim.x) {
        float v = row_x[d];
        if (!has_ada && row_cond != nullptr) {
          v += __bfloat162float(__ldg(&row_cond[d]));
        }
        sq_sum += v * v;
      }
      sq_sum = warp_reduce_sum(sq_sum);
      if (lane == 0) s_reduce[warp_id] = sq_sum;
      __syncthreads();

      float total_sq = (tid < num_warps) ? s_reduce[tid] : 0.0f;
      if (warp_id == 0) {
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0) {
          s_reduce[0] = rsqrtf(total_sq / static_cast<float>(hidden_dim) + desc.eps);
        }
      }
      __syncthreads();

      const float inv_rms = s_reduce[0];
      for (int d = tid; d < hidden_dim; d += blockDim.x) {
        float v = row_x[d];
        if (!has_ada && row_cond != nullptr) {
          v += __bfloat162float(__ldg(&row_cond[d]));
        }
        const float nw = (norm_w != nullptr) ? __bfloat162float(__ldg(&norm_w[d])) : 1.0f;
        float out_v = v * inv_rms * nw;
        if (has_ada && row_cond != nullptr) {
          const float ada_scale = __bfloat162float(__ldg(&row_cond[d]));
          const float ada_shift = __bfloat162float(__ldg(&row_cond[hidden_dim + d]));
          out_v = out_v * (1.0f + ada_scale) + ada_shift;
        }
        row_out[d] = __float2bfloat16_rn(out_v);
      }
      __syncthreads();
    }
    grid_barrier(barrier_cnt, barrier_sense, static_cast<uint32_t>(num_ctas), local_sense);

    // Stage 2 + Stage 3: Projection layers
    if (w_out != nullptr) {
      // Stage 2: Up projection [batch, hidden_dim] -> g_ffn [batch, ffn_dim]
      if (batch >= 8) {
        if (is_glu) {
          const int n_tiles = (ffn_dim + 31) / 32;
          const int total_tiles = m_tiles * n_tiles;
          const __nv_bfloat16* w_up = w_in + static_cast<int64_t>(ffn_dim) * hidden_dim;
          const __nv_bfloat16* bias_up = (bias != nullptr) ? (bias + ffn_dim) : nullptr;
          for (int tile = cta; tile < total_tiles; tile += num_ctas) {
            const int m0 = (tile / n_tiles) * 16;
            const int n0 = (tile % n_tiles) * 32;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const bool is_up_warp = (warp_id >= 4);
            const int n_local = (warp_id & 3) * 8;
            const int b_smem_base = is_up_warp ? (32 + n_local) : n_local;

            for (int k0 = 0; k0 < hidden_dim; k0 += 64) {
              for (int idx_a = tid; idx_a < 16 * 64; idx_a += blockDim.x) {
                const int r = idx_a >> 6;
                const int c = idx_a & 63;
                const int gm = m0 + r;
                const int gk = k0 + c;
                s_A[r][c] = (gm < batch && gk < hidden_dim)
                                ? g_normed[static_cast<int64_t>(gm) * hidden_dim + gk]
                                : __float2bfloat16(0.0f);
              }
              for (int idx_b = tid; idx_b < 64 * 64; idx_b += blockDim.x) {
                const int rn = idx_b >> 6;
                const int ck = idx_b & 63;
                const int gn = n0 + (rn & 31);
                const int gk = k0 + ck;
                const __nv_bfloat16* w_src = (rn < 32) ? w_in : w_up;
                s_B[rn][ck] = (gn < ffn_dim && gk < hidden_dim)
                                  ? __ldg(&w_src[static_cast<int64_t>(gn) * hidden_dim + gk])
                                  : __float2bfloat16(0.0f);
              }
              __syncthreads();

#pragma unroll
              for (int ks = 0; ks < 64; ks += 16) {
                if (k0 + ks >= hidden_dim) break;
                uint32_t ra[4];
                uint32_t rb[2];
                ra[0] = pack_bf16x2(s_A[group_id][ks + t4 * 2], s_A[group_id][ks + t4 * 2 + 1]);
                ra[1] = pack_bf16x2(s_A[group_id + 8][ks + t4 * 2], s_A[group_id + 8][ks + t4 * 2 + 1]);
                ra[2] = pack_bf16x2(s_A[group_id][ks + 8 + t4 * 2], s_A[group_id][ks + 8 + t4 * 2 + 1]);
                ra[3] = pack_bf16x2(s_A[group_id + 8][ks + 8 + t4 * 2], s_A[group_id + 8][ks + 8 + t4 * 2 + 1]);
                rb[0] = pack_bf16x2(s_B[b_smem_base + group_id][ks + t4 * 2],
                                    s_B[b_smem_base + group_id][ks + t4 * 2 + 1]);
                rb[1] = pack_bf16x2(s_B[b_smem_base + group_id][ks + 8 + t4 * 2],
                                    s_B[b_smem_base + group_id][ks + 8 + t4 * 2 + 1]);
                mma_m16n8k16_bf16_f32(acc, ra, rb, acc);
              }
              __syncthreads();
            }

            if (!is_up_warp) {
              const int c0 = n_local + t4 * 2;
              const int c1 = c0 + 1;
              const float b0 = (bias != nullptr && n0 + c0 < ffn_dim) ? __bfloat162float(__ldg(&bias[n0 + c0])) : 0.0f;
              const float b1 = (bias != nullptr && n0 + c1 < ffn_dim) ? __bfloat162float(__ldg(&bias[n0 + c1])) : 0.0f;
              s_gate[group_id][c0] = acc[0] + b0;
              s_gate[group_id][c1] = acc[1] + b1;
              s_gate[group_id + 8][c0] = acc[2] + b0;
              s_gate[group_id + 8][c1] = acc[3] + b1;
            }
            __syncthreads();
            if (is_up_warp) {
              const int c0 = n_local + t4 * 2;
              const int c1 = c0 + 1;
              const int gn0 = n0 + c0;
              const int gn1 = n0 + c1;
              const float bu0 = (bias_up != nullptr && gn0 < ffn_dim) ? __bfloat162float(__ldg(&bias_up[gn0])) : 0.0f;
              const float bu1 = (bias_up != nullptr && gn1 < ffn_dim) ? __bfloat162float(__ldg(&bias_up[gn1])) : 0.0f;
              if (m0 + group_id < batch) {
                if (gn0 < ffn_dim) {
                  g_ffn[static_cast<int64_t>(m0 + group_id) * ffn_dim + gn0] =
                      __float2bfloat16_rn(apply_glu_act(s_gate[group_id][c0], desc.act_kind) * (acc[0] + bu0));
                }
                if (gn1 < ffn_dim) {
                  g_ffn[static_cast<int64_t>(m0 + group_id) * ffn_dim + gn1] =
                      __float2bfloat16_rn(apply_glu_act(s_gate[group_id][c1], desc.act_kind) * (acc[1] + bu1));
                }
              }
              if (m0 + group_id + 8 < batch) {
                if (gn0 < ffn_dim) {
                  g_ffn[static_cast<int64_t>(m0 + group_id + 8) * ffn_dim + gn0] =
                      __float2bfloat16_rn(apply_glu_act(s_gate[group_id + 8][c0], desc.act_kind) * (acc[2] + bu0));
                }
                if (gn1 < ffn_dim) {
                  g_ffn[static_cast<int64_t>(m0 + group_id + 8) * ffn_dim + gn1] =
                      __float2bfloat16_rn(apply_glu_act(s_gate[group_id + 8][c1], desc.act_kind) * (acc[3] + bu1));
                }
              }
            }
            __syncthreads();
          }
        } else {
          const int n_tiles = (ffn_dim + 63) / 64;
          const int total_tiles = m_tiles * n_tiles;
          for (int tile = cta; tile < total_tiles; tile += num_ctas) {
            const int m0 = (tile / n_tiles) * 16;
            const int n0 = (tile % n_tiles) * 64;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int n_local = warp_id * 8;

            for (int k0 = 0; k0 < hidden_dim; k0 += 64) {
              for (int idx_a = tid; idx_a < 16 * 64; idx_a += blockDim.x) {
                const int r = idx_a >> 6;
                const int c = idx_a & 63;
                const int gm = m0 + r;
                const int gk = k0 + c;
                s_A[r][c] = (gm < batch && gk < hidden_dim)
                                ? g_normed[static_cast<int64_t>(gm) * hidden_dim + gk]
                                : __float2bfloat16(0.0f);
              }
              for (int idx_b = tid; idx_b < 64 * 64; idx_b += blockDim.x) {
                const int rn = idx_b >> 6;
                const int ck = idx_b & 63;
                const int gn = n0 + rn;
                const int gk = k0 + ck;
                s_B[rn][ck] = (gn < ffn_dim && gk < hidden_dim)
                                  ? __ldg(&w_in[static_cast<int64_t>(gn) * hidden_dim + gk])
                                  : __float2bfloat16(0.0f);
              }
              __syncthreads();

#pragma unroll
              for (int ks = 0; ks < 64; ks += 16) {
                if (k0 + ks >= hidden_dim) break;
                uint32_t ra[4];
                uint32_t rb[2];
                ra[0] = pack_bf16x2(s_A[group_id][ks + t4 * 2], s_A[group_id][ks + t4 * 2 + 1]);
                ra[1] = pack_bf16x2(s_A[group_id + 8][ks + t4 * 2], s_A[group_id + 8][ks + t4 * 2 + 1]);
                ra[2] = pack_bf16x2(s_A[group_id][ks + 8 + t4 * 2], s_A[group_id][ks + 8 + t4 * 2 + 1]);
                ra[3] = pack_bf16x2(s_A[group_id + 8][ks + 8 + t4 * 2], s_A[group_id + 8][ks + 8 + t4 * 2 + 1]);
                rb[0] = pack_bf16x2(s_B[n_local + group_id][ks + t4 * 2],
                                    s_B[n_local + group_id][ks + t4 * 2 + 1]);
                rb[1] = pack_bf16x2(s_B[n_local + group_id][ks + 8 + t4 * 2],
                                    s_B[n_local + group_id][ks + 8 + t4 * 2 + 1]);
                mma_m16n8k16_bf16_f32(acc, ra, rb, acc);
              }
              __syncthreads();
            }

            const int gn0 = n0 + n_local + t4 * 2;
            const int gn1 = gn0 + 1;
            const float b0 = (bias != nullptr && gn0 < ffn_dim) ? __bfloat162float(__ldg(&bias[gn0])) : 0.0f;
            const float b1 = (bias != nullptr && gn1 < ffn_dim) ? __bfloat162float(__ldg(&bias[gn1])) : 0.0f;
            if (m0 + group_id < batch) {
              if (gn0 < ffn_dim) {
                g_ffn[static_cast<int64_t>(m0 + group_id) * ffn_dim + gn0] =
                    __float2bfloat16_rn(apply_act(acc[0] + b0, desc.act_kind));
              }
              if (gn1 < ffn_dim) {
                g_ffn[static_cast<int64_t>(m0 + group_id) * ffn_dim + gn1] =
                    __float2bfloat16_rn(apply_act(acc[1] + b1, desc.act_kind));
              }
            }
            if (m0 + group_id + 8 < batch) {
              if (gn0 < ffn_dim) {
                g_ffn[static_cast<int64_t>(m0 + group_id + 8) * ffn_dim + gn0] =
                    __float2bfloat16_rn(apply_act(acc[2] + b0, desc.act_kind));
              }
              if (gn1 < ffn_dim) {
                g_ffn[static_cast<int64_t>(m0 + group_id + 8) * ffn_dim + gn1] =
                    __float2bfloat16_rn(apply_act(acc[3] + b1, desc.act_kind));
              }
            }
          }
        }
      } else {
        // Small-M (< 8): all warps across all CTAs parallelize output columns
        const __nv_bfloat16* w_up = is_glu ? (w_in + static_cast<int64_t>(ffn_dim) * hidden_dim) : nullptr;
        const __nv_bfloat16* bias_up = (is_glu && bias != nullptr) ? (bias + ffn_dim) : nullptr;
        const int64_t warp_global = static_cast<int64_t>(cta) * num_warps + warp_id;
        const int64_t warp_stride = static_cast<int64_t>(num_ctas) * num_warps;
        for (int64_t f = warp_global; f < ffn_dim; f += warp_stride) {
          const __nv_bfloat16* row_g = w_in + f * hidden_dim;
          const __nv_bfloat16* row_u = is_glu ? (w_up + f * hidden_dim) : nullptr;
          const float bg = (bias != nullptr) ? __bfloat162float(__ldg(&bias[f])) : 0.0f;
          const float bu = (bias_up != nullptr) ? __bfloat162float(__ldg(&bias_up[f])) : 0.0f;
          for (int b = 0; b < batch; ++b) {
            const __nv_bfloat16* norm_row = g_normed + static_cast<int64_t>(b) * hidden_dim;
            float g_val = warp_dot_bf16_bf16_row(norm_row, row_g, hidden_dim, lane) + bg;
            if (is_glu) {
              float u_val = warp_dot_bf16_bf16_row(norm_row, row_u, hidden_dim, lane) + bu;
              if (lane == 0) {
                g_ffn[static_cast<int64_t>(b) * ffn_dim + f] =
                    __float2bfloat16_rn(apply_glu_act(g_val, desc.act_kind) * u_val);
              }
            } else {
              if (lane == 0) {
                g_ffn[static_cast<int64_t>(b) * ffn_dim + f] =
                    __float2bfloat16_rn(apply_act(g_val, desc.act_kind));
              }
            }
          }
        }
      }
      grid_barrier(barrier_cnt, barrier_sense, static_cast<uint32_t>(num_ctas), local_sense);

      // Stage 3: Down projection g_ffn [batch, ffn_dim] -> g_x [batch, hidden_dim] += dt * (gate *) out
      if (batch >= 8) {
        const int n_tiles = (hidden_dim + 63) / 64;
        const int total_tiles = m_tiles * n_tiles;
        for (int tile = cta; tile < total_tiles; tile += num_ctas) {
          const int m0 = (tile / n_tiles) * 16;
          const int n0 = (tile % n_tiles) * 64;
          float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          const int n_local = warp_id * 8;

          for (int k0 = 0; k0 < ffn_dim; k0 += 64) {
            for (int idx_a = tid; idx_a < 16 * 64; idx_a += blockDim.x) {
              const int r = idx_a >> 6;
              const int c = idx_a & 63;
              const int gm = m0 + r;
              const int gk = k0 + c;
              s_A[r][c] = (gm < batch && gk < ffn_dim)
                              ? g_ffn[static_cast<int64_t>(gm) * ffn_dim + gk]
                              : __float2bfloat16(0.0f);
            }
            for (int idx_b = tid; idx_b < 64 * 64; idx_b += blockDim.x) {
              const int rn = idx_b >> 6;
              const int ck = idx_b & 63;
              const int gn = n0 + rn;
              const int gk = k0 + ck;
              s_B[rn][ck] = (gn < hidden_dim && gk < ffn_dim)
                                ? __ldg(&w_out[static_cast<int64_t>(gn) * ffn_dim + gk])
                                : __float2bfloat16(0.0f);
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
              if (k0 + ks >= ffn_dim) break;
              uint32_t ra[4];
              uint32_t rb[2];
              ra[0] = pack_bf16x2(s_A[group_id][ks + t4 * 2], s_A[group_id][ks + t4 * 2 + 1]);
              ra[1] = pack_bf16x2(s_A[group_id + 8][ks + t4 * 2], s_A[group_id + 8][ks + t4 * 2 + 1]);
              ra[2] = pack_bf16x2(s_A[group_id][ks + 8 + t4 * 2], s_A[group_id][ks + 8 + t4 * 2 + 1]);
              ra[3] = pack_bf16x2(s_A[group_id + 8][ks + 8 + t4 * 2], s_A[group_id + 8][ks + 8 + t4 * 2 + 1]);
              rb[0] = pack_bf16x2(s_B[n_local + group_id][ks + t4 * 2],
                                  s_B[n_local + group_id][ks + t4 * 2 + 1]);
              rb[1] = pack_bf16x2(s_B[n_local + group_id][ks + 8 + t4 * 2],
                                  s_B[n_local + group_id][ks + 8 + t4 * 2 + 1]);
              mma_m16n8k16_bf16_f32(acc, ra, rb, acc);
            }
            __syncthreads();
          }

          const int gn0 = n0 + n_local + t4 * 2;
          const int gn1 = gn0 + 1;
          auto update_elem = [&](int r_row, int col, float val) {
            if (r_row < batch && col < hidden_dim) {
              float g = 1.0f;
              if (has_res_gate && cond_in != nullptr) {
                const int64_t cb = broadcast_cond ? 0 : r_row;
                g = __bfloat162float(__ldg(&cond_in[cb * cond_stride + 2 * hidden_dim + col]));
              }
              g_x[static_cast<int64_t>(r_row) * hidden_dim + col] += desc.dt * g * val;
            }
          };
          update_elem(m0 + group_id, gn0, acc[0]);
          update_elem(m0 + group_id, gn1, acc[1]);
          update_elem(m0 + group_id + 8, gn0, acc[2]);
          update_elem(m0 + group_id + 8, gn1, acc[3]);
        }
      } else {
        const int64_t warp_global = static_cast<int64_t>(cta) * num_warps + warp_id;
        const int64_t warp_stride = static_cast<int64_t>(num_ctas) * num_warps;
        for (int64_t d = warp_global; d < hidden_dim; d += warp_stride) {
          const __nv_bfloat16* row_ptr = w_out + d * ffn_dim;
          for (int b = 0; b < batch; ++b) {
            float acc = warp_dot_bf16_bf16_row(
                g_ffn + static_cast<int64_t>(b) * ffn_dim, row_ptr, ffn_dim, lane);
            if (lane == 0) {
              float g = 1.0f;
              if (has_res_gate && cond_in != nullptr) {
                const int64_t cb = broadcast_cond ? 0 : b;
                g = __bfloat162float(__ldg(&cond_in[cb * cond_stride + 2 * hidden_dim + d]));
              }
              g_x[static_cast<int64_t>(b) * hidden_dim + d] += desc.dt * g * acc;
            }
          }
        }
      }
    } else if (w_in != nullptr) {
      // Single-projection step [hidden_dim, hidden_dim] -> write temporary to g_ffn, then update g_x
      if (batch >= 8) {
        const int n_tiles = (hidden_dim + 63) / 64;
        const int total_tiles = m_tiles * n_tiles;
        for (int tile = cta; tile < total_tiles; tile += num_ctas) {
          const int m0 = (tile / n_tiles) * 16;
          const int n0 = (tile % n_tiles) * 64;
          float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          const int n_local = warp_id * 8;

          for (int k0 = 0; k0 < hidden_dim; k0 += 64) {
            for (int idx_a = tid; idx_a < 16 * 64; idx_a += blockDim.x) {
              const int r = idx_a >> 6;
              const int c = idx_a & 63;
              const int gm = m0 + r;
              const int gk = k0 + c;
              s_A[r][c] = (gm < batch && gk < hidden_dim)
                              ? g_normed[static_cast<int64_t>(gm) * hidden_dim + gk]
                              : __float2bfloat16(0.0f);
            }
            for (int idx_b = tid; idx_b < 64 * 64; idx_b += blockDim.x) {
              const int rn = idx_b >> 6;
              const int ck = idx_b & 63;
              const int gn = n0 + rn;
              const int gk = k0 + ck;
              s_B[rn][ck] = (gn < hidden_dim && gk < hidden_dim)
                                ? __ldg(&w_in[static_cast<int64_t>(gn) * hidden_dim + gk])
                                : __float2bfloat16(0.0f);
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
              if (k0 + ks >= hidden_dim) break;
              uint32_t ra[4];
              uint32_t rb[2];
              ra[0] = pack_bf16x2(s_A[group_id][ks + t4 * 2], s_A[group_id][ks + t4 * 2 + 1]);
              ra[1] = pack_bf16x2(s_A[group_id + 8][ks + t4 * 2], s_A[group_id + 8][ks + t4 * 2 + 1]);
              ra[2] = pack_bf16x2(s_A[group_id][ks + 8 + t4 * 2], s_A[group_id][ks + 8 + t4 * 2 + 1]);
              ra[3] = pack_bf16x2(s_A[group_id + 8][ks + 8 + t4 * 2], s_A[group_id + 8][ks + 8 + t4 * 2 + 1]);
              rb[0] = pack_bf16x2(s_B[n_local + group_id][ks + t4 * 2],
                                  s_B[n_local + group_id][ks + t4 * 2 + 1]);
              rb[1] = pack_bf16x2(s_B[n_local + group_id][ks + 8 + t4 * 2],
                                  s_B[n_local + group_id][ks + 8 + t4 * 2 + 1]);
              mma_m16n8k16_bf16_f32(acc, ra, rb, acc);
            }
            __syncthreads();
          }

          const int gn0 = n0 + n_local + t4 * 2;
          const int gn1 = gn0 + 1;
          const float b0 = (bias != nullptr && gn0 < hidden_dim) ? __bfloat162float(__ldg(&bias[gn0])) : 0.0f;
          const float b1 = (bias != nullptr && gn1 < hidden_dim) ? __bfloat162float(__ldg(&bias[gn1])) : 0.0f;
          auto update_single = [&](int r_row, int col, float val, float b_val) {
            if (r_row < batch && col < hidden_dim) {
              float g = 1.0f;
              if (has_res_gate && cond_in != nullptr) {
                const int64_t cb = broadcast_cond ? 0 : r_row;
                g = __bfloat162float(__ldg(&cond_in[cb * cond_stride + 2 * hidden_dim + col]));
              }
              g_x[static_cast<int64_t>(r_row) * hidden_dim + col] +=
                  desc.dt * g * apply_act(val + b_val, desc.act_kind);
            }
          };
          update_single(m0 + group_id, gn0, acc[0], b0);
          update_single(m0 + group_id, gn1, acc[1], b1);
          update_single(m0 + group_id + 8, gn0, acc[2], b0);
          update_single(m0 + group_id + 8, gn1, acc[3], b1);
        }
      } else {
        const int64_t warp_global = static_cast<int64_t>(cta) * num_warps + warp_id;
        const int64_t warp_stride = static_cast<int64_t>(num_ctas) * num_warps;
        for (int64_t d = warp_global; d < hidden_dim; d += warp_stride) {
          const __nv_bfloat16* row_ptr = w_in + d * hidden_dim;
          const float bv = (bias != nullptr) ? __bfloat162float(__ldg(&bias[d])) : 0.0f;
          for (int b = 0; b < batch; ++b) {
            float acc = warp_dot_bf16_bf16_row(
                g_normed + static_cast<int64_t>(b) * hidden_dim, row_ptr, hidden_dim, lane);
            if (lane == 0) {
              float g = 1.0f;
              if (has_res_gate && cond_in != nullptr) {
                const int64_t cb = broadcast_cond ? 0 : b;
                g = __bfloat162float(__ldg(&cond_in[cb * cond_stride + 2 * hidden_dim + d]));
              }
              g_x[static_cast<int64_t>(b) * hidden_dim + d] +=
                  desc.dt * g * apply_act(acc + bv, desc.act_kind);
            }
          }
        }
      }
    }
    grid_barrier(barrier_cnt, barrier_sense, static_cast<uint32_t>(num_ctas), local_sense);
  }

  for (int64_t i = global_tid; i < total_x; i += global_stride) {
    x_out[i] = __float2bfloat16_rn(g_x[i]);
  }
  if (local_sense != 0u) {
    grid_barrier(barrier_cnt, barrier_sense, static_cast<uint32_t>(num_ctas), local_sense);
  }
  __syncthreads();
  if (tid == 0) {
    pdl_trigger();
  }
}

// Single-CTA-per-batch fallback (used only when scratch isn't initialized or state exceeds scratch)
__global__ void action_megakernel_pdl_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ cond_in,
    const ActionStepDesc* __restrict__ step_descs,
    __nv_bfloat16* __restrict__ x_out,
    int batch,
    int hidden_dim,
    int ffn_dim,
    int num_steps,
    int num_layers) {
  pdl_wait();

  const int b = blockIdx.x;
  if (b >= batch) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int num_warps = blockDim.x >> 5;

  extern __shared__ float smem[];
  float* s_x = smem;
  float* s_normed = smem + hidden_dim;
  float* s_ffn = smem + 2 * hidden_dim;
  float* s_reduce = smem + 2 * hidden_dim + ffn_dim;

  for (int d = tid; d < hidden_dim; d += blockDim.x) {
    s_x[d] = __bfloat162float(x_in[b * hidden_dim + d]);
  }
  __syncthreads();

  const int total_descs = num_steps * num_layers;
  for (int idx = 0; idx < total_descs; ++idx) {
    const ActionStepDesc desc = step_descs[idx];
    const bool is_glu = (desc.reserved & 1u) != 0u;
    const bool broadcast_cond = (desc.reserved & 2u) != 0u;
    const bool has_ada = (desc.reserved & 12u) != 0u;
    const bool has_res_gate = (desc.reserved & 8u) != 0u;
    const int cond_stride = has_res_gate ? (3 * hidden_dim) : (has_ada ? (2 * hidden_dim) : hidden_dim);
    const __nv_bfloat16* row_cond =
        (cond_in != nullptr) ? (cond_in + static_cast<int64_t>(broadcast_cond ? 0 : b) * cond_stride)
                             : nullptr;

    float sq_sum = 0.0f;
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
      float combined = s_x[d];
      if (!has_ada && row_cond != nullptr) {
        combined += __bfloat162float(__ldg(&row_cond[d]));
      }
      s_normed[d] = combined;
      sq_sum += combined * combined;
    }
    sq_sum = warp_reduce_sum(sq_sum);
    if (lane == 0) {
      s_reduce[warp_id] = sq_sum;
    }
    __syncthreads();
    float total_sq = (tid < num_warps) ? s_reduce[tid] : 0.0f;
    if (warp_id == 0) {
      total_sq = warp_reduce_sum(total_sq);
      if (lane == 0) {
        s_reduce[0] = rsqrtf(total_sq / static_cast<float>(hidden_dim) + desc.eps);
      }
    }
    __syncthreads();
    const float inv_rms = s_reduce[0];
    const __nv_bfloat16* norm_w = reinterpret_cast<const __nv_bfloat16*>(desc.norm_w_ptr);
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
      const float nw = (norm_w != nullptr) ? __bfloat162float(norm_w[d]) : 1.0f;
      float v = s_normed[d] * inv_rms * nw;
      if (has_ada && row_cond != nullptr) {
        const float sc = __bfloat162float(__ldg(&row_cond[d]));
        const float sh = __bfloat162float(__ldg(&row_cond[hidden_dim + d]));
        v = v * (1.0f + sc) + sh;
      }
      s_normed[d] = v;
    }
    __syncthreads();

    const __nv_bfloat16* w_in = reinterpret_cast<const __nv_bfloat16*>(desc.w_in_ptr);
    const __nv_bfloat16* bias = reinterpret_cast<const __nv_bfloat16*>(desc.bias_ptr);
    const __nv_bfloat16* w_out = reinterpret_cast<const __nv_bfloat16*>(desc.w_out_ptr);

    if (w_out != nullptr) {
      const __nv_bfloat16* w_up = is_glu ? (w_in + static_cast<int64_t>(ffn_dim) * hidden_dim) : nullptr;
      const __nv_bfloat16* bias_up = (is_glu && bias != nullptr) ? (bias + ffn_dim) : nullptr;
      for (int f = warp_id; f < ffn_dim; f += num_warps) {
        const __nv_bfloat16* row_ptr = w_in + static_cast<int64_t>(f) * hidden_dim;
        float acc = warp_dot_bf16_row(s_normed, row_ptr, hidden_dim, lane);
        if (is_glu) {
          float acc_u = warp_dot_bf16_row(s_normed, w_up + static_cast<int64_t>(f) * hidden_dim, hidden_dim, lane);
          if (lane == 0) {
            if (bias != nullptr) acc += __bfloat162float(__ldg(&bias[f]));
            if (bias_up != nullptr) acc_u += __bfloat162float(__ldg(&bias_up[f]));
            s_ffn[f] = apply_glu_act(acc, desc.act_kind) * acc_u;
          }
        } else {
          if (lane == 0) {
            if (bias != nullptr) acc += __bfloat162float(__ldg(&bias[f]));
            s_ffn[f] = apply_act(acc, desc.act_kind);
          }
        }
      }
      __syncthreads();

      for (int d = warp_id; d < hidden_dim; d += num_warps) {
        const __nv_bfloat16* row_ptr = w_out + static_cast<int64_t>(d) * ffn_dim;
        float acc = warp_dot_bf16_row(s_ffn, row_ptr, ffn_dim, lane);
        if (lane == 0) {
          const float rg = (has_res_gate && row_cond != nullptr)
                               ? __bfloat162float(__ldg(&row_cond[2 * hidden_dim + d]))
                               : 1.0f;
          s_x[d] += desc.dt * rg * acc;
        }
      }
    } else if (w_in != nullptr) {
      for (int d = warp_id; d < hidden_dim; d += num_warps) {
        const __nv_bfloat16* row_ptr = w_in + static_cast<int64_t>(d) * hidden_dim;
        float acc = warp_dot_bf16_row(s_normed, row_ptr, hidden_dim, lane);
        if (lane == 0) {
          if (bias != nullptr) acc += __bfloat162float(__ldg(&bias[d]));
          s_ffn[d] = apply_act(acc, desc.act_kind);
        }
      }
      __syncthreads();
      for (int d = tid; d < hidden_dim; d += blockDim.x) {
        const float rg = (has_res_gate && row_cond != nullptr)
                             ? __bfloat162float(__ldg(&row_cond[2 * hidden_dim + d]))
                             : 1.0f;
        s_x[d] += desc.dt * rg * s_ffn[d];
      }
    }
    __syncthreads();
  }

  for (int d = tid; d < hidden_dim; d += blockDim.x) {
    x_out[b * hidden_dim + d] = __float2bfloat16_rn(s_x[d]);
  }
  __syncthreads();
  if (tid == 0) {
    pdl_trigger();
  }
}

}  // namespace

int cached_sm_count(int device_id) {
  const int dev = resolve_device_id(device_id);
  std::lock_guard<std::mutex> lock(g_mega_mu);
  if (g_dev_state[dev].sm_count <= 0) {
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
      g_dev_state[dev].sm_count = sms;
    } else {
      g_dev_state[dev].sm_count = 1;
    }
  }
  return g_dev_state[dev].sm_count;
}

void init_action_megakernel_scratch(int device_id) {
  const int dev = resolve_device_id(device_id);
  (void)cached_sm_count(dev);
  std::lock_guard<std::mutex> lock(g_mega_mu);
  DeviceMegaState& st = g_dev_state[dev];
  if (st.scratch_ready && st.scratch_ptr != nullptr) {
    return;
  }
  void* ptr = nullptr;
  size_t bytes = kDefaultMegaScratchBytes;
  if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
    ptr = nullptr;
    bytes = kFallbackMegaScratchBytes;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
      ptr = nullptr;
      bytes = 0;
    }
  }
  if (ptr != nullptr) {
    cudaMemset(ptr, 0, 256);
    st.scratch_ptr = ptr;
    st.scratch_bytes = bytes;
    st.scratch_ready = true;
  }
}

cudaError_t launch_laser_action_megakernel_pdl_sm120(
    const void* x_in_ptr,
    const void* cond_ptr,
    const ActionStepDesc* step_descs_dev,
    void* x_out_ptr,
    void* /*workspace_ptr*/,
    const KernelShapeMeta& meta,
    cudaStream_t stream) {
  if (meta.batch <= 0 || meta.hidden_dim <= 0 || meta.num_steps <= 0 || meta.num_layers <= 0) {
    return cudaErrorInvalidValue;
  }
  const int ffn_dim = (meta.ffn_dim > 0) ? meta.ffn_dim : meta.hidden_dim;
  const int total_descs = meta.num_steps * meta.num_layers;

  int dev = 0;
  cudaGetDevice(&dev);
  dev = resolve_device_id(dev);
  const int sm_count = cached_sm_count(dev);

  void* scratch_ptr = nullptr;
  size_t scratch_bytes = 0;
  {
    std::lock_guard<std::mutex> lock(g_mega_mu);
    scratch_ptr = g_dev_state[dev].scratch_ptr;
    scratch_bytes = g_dev_state[dev].scratch_bytes;
  }

  if (scratch_ptr == nullptr) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status == cudaStreamCaptureStatusNone) {
      init_action_megakernel_scratch(dev);
      std::lock_guard<std::mutex> lock(g_mega_mu);
      scratch_ptr = g_dev_state[dev].scratch_ptr;
      scratch_bytes = g_dev_state[dev].scratch_bytes;
    }
  }

  const size_t x_bytes = align256(static_cast<size_t>(meta.batch) * meta.hidden_dim * sizeof(float));
  const size_t normed_bytes = align256(static_cast<size_t>(meta.batch) * meta.hidden_dim * sizeof(__nv_bfloat16));
  const size_t ffn_bytes = align256(static_cast<size_t>(meta.batch) * ffn_dim * sizeof(__nv_bfloat16));
  const size_t needed_bytes = 256ULL + x_bytes + normed_bytes + ffn_bytes;

  if (scratch_ptr != nullptr && needed_bytes <= scratch_bytes) {
    auto* base = static_cast<uint8_t*>(scratch_ptr);
    auto* barrier_cnt = reinterpret_cast<uint32_t*>(base);
    auto* barrier_sense = reinterpret_cast<uint32_t*>(base + 128);
    auto* g_x = reinterpret_cast<float*>(base + 256);
    auto* g_normed = reinterpret_cast<__nv_bfloat16*>(base + 256 + x_bytes);
    auto* g_ffn = reinterpret_cast<__nv_bfloat16*>(base + 256 + x_bytes + normed_bytes);

    constexpr int threads = 256;
    const int m_tiles = (meta.batch >= 8) ? ((meta.batch + 15) / 16) : 1;
    const int max_n_tiles = std::max((ffn_dim + 31) / 32, (meta.hidden_dim + 31) / 32);
    const int work_ctas = (meta.batch >= 8)
                              ? std::max<int>(meta.batch, m_tiles * max_n_tiles)
                              : std::max<int>(meta.batch, (std::max(ffn_dim, meta.hidden_dim) + 7) / 8);

    int max_active_blocks = 1;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_active_blocks, action_megakernel_persistent_pdl_exec_kernel, threads, 0) != cudaSuccess ||
        max_active_blocks <= 0) {
      max_active_blocks = 1;
    }
    const int resident_cap = std::max(1, sm_count * max_active_blocks);
    const int num_ctas = std::min(resident_cap, std::max(1, work_ctas));

    return launch_with_pdl(
        action_megakernel_persistent_pdl_exec_kernel,
        dim3(static_cast<unsigned>(num_ctas)), dim3(threads), 0, stream, meta.use_pdl,
        static_cast<const __nv_bfloat16*>(x_in_ptr),
        static_cast<const __nv_bfloat16*>(cond_ptr),
        step_descs_dev,
        static_cast<__nv_bfloat16*>(x_out_ptr),
        g_x, g_normed, g_ffn, barrier_cnt, barrier_sense,
        meta.batch, meta.hidden_dim, ffn_dim, total_descs);
  }

  constexpr int threads = 256;
  const size_t smem_bytes = static_cast<size_t>(2 * meta.hidden_dim + ffn_dim + threads) * sizeof(float);
  return launch_with_pdl(
      action_megakernel_pdl_kernel,
      dim3(static_cast<unsigned>(meta.batch)), dim3(threads), smem_bytes, stream, meta.use_pdl,
      static_cast<const __nv_bfloat16*>(x_in_ptr),
      static_cast<const __nv_bfloat16*>(cond_ptr),
      step_descs_dev,
      static_cast<__nv_bfloat16*>(x_out_ptr),
      meta.batch, meta.hidden_dim, ffn_dim, meta.num_steps, meta.num_layers);
}

namespace {
__global__ void l2_prefetch_touch_kernel(const uint8_t* __restrict__ ptr, size_t bytes) {
  const size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 128ULL;
  if (idx < bytes) {
    const uint8_t* p = ptr + idx;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
  }
}
}  // namespace

cudaError_t launch_l2_prefetch_touch(
    const void* dev_ptr,
    size_t bytes,
    cudaStream_t stream) {
  if (dev_ptr == nullptr || bytes == 0) return cudaSuccess;
  const size_t lines = (bytes + 127ULL) / 128ULL;
  constexpr int threads = 256;
  const unsigned blocks = static_cast<unsigned>(std::min<size_t>((lines + threads - 1) / threads, 65535ULL));
  l2_prefetch_touch_kernel<<<blocks, threads, 0, stream>>>(
      static_cast<const uint8_t*>(dev_ptr), bytes);
  return cudaGetLastError();
}

// ============================================================================
// Flat 7-Opcode Bytecode-Driven ActionLoop Persistent Kernel (SM120)
// ============================================================================

namespace action_loop_detail {

static_assert(sizeof(ActionPtrRef) == 16, "ActionPtrRef must be 16 bytes");
static_assert(sizeof(ActionOpDesc) == 192, "ActionOpDesc must be 192 bytes");

__device__ __forceinline__ void* resolve_ref(const ActionPtrTable& tbl, const ActionPtrRef& r) {
  if (r.slot == LASER_ACTION_SLOT_NULL || r.slot >= LASER_ACTION_MAX_SLOTS) return nullptr;
  const uint64_t base = tbl.ptrs[r.slot];
  if (base == 0ULL) return nullptr;
  return reinterpret_cast<void*>(base + r.byte_offset);
}

__device__ __forceinline__ const void* resolve_cref(const ActionPtrTable& tbl, const ActionPtrRef& r) {
  return resolve_ref(tbl, r);
}

__device__ __forceinline__ uint32_t pack_bf16x2_u32(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float decode_e8m0(uint8_t u) {
  uint32_t bits = static_cast<uint32_t>(u) << 23;
  return __uint_as_float(bits);
}

__device__ __forceinline__ float decode_ue4m3(uint8_t u) {
  if (u == 0 || u == 0x7fu || u == 0xffu) return 0.0f;
  uint32_t e = (u >> 3) & 0xfu;
  uint32_t m = u & 0x7u;
  uint32_t fp32_e = (e == 0) ? 120u : (e + 120u);
  if (e == 0) {
    return ldexpf(static_cast<float>(m) / 8.0f, -6);
  }
  uint32_t bits = (fp32_e << 23) | (m << 20);
  return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t e2m1x2_bf16x2_scaled(uint8_t packed2, float scale) {
  auto dec_nibble = [&](uint8_t nib) -> float {
    const uint8_t s = (nib >> 3) & 1u;
    const uint8_t e = (nib >> 1) & 3u;
    const uint8_t m = nib & 1u;
    float v = 0.0f;
    if (e == 0) v = m ? 0.5f : 0.0f;
    else if (e == 1) v = m ? 1.5f : 1.0f;
    else if (e == 2) v = m ? 3.0f : 2.0f;
    else v = m ? 6.0f : 4.0f;
    return s ? -v : v;
  };
  return pack_bf16x2_u32(dec_nibble(packed2 & 0xfu) * scale, dec_nibble((packed2 >> 4) & 0xfu) * scale);
}

__device__ __forceinline__ uint32_t e4m3x2_bf16x2_scaled(uint32_t w, int byte_off, float scale) {
  const uint8_t b0 = static_cast<uint8_t>((w >> (8 * byte_off)) & 0xffu);
  const uint8_t b1 = static_cast<uint8_t>((w >> (8 * (byte_off + 1))) & 0xffu);
  const float f0 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&b0)) * scale;
  const float f1 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&b1)) * scale;
  return pack_bf16x2_u32(f0, f1);
}

__device__ __forceinline__ uint32_t i8x2_bf16x2(uint32_t w, int byte_off) {
  const int8_t b0 = static_cast<int8_t>((w >> (8 * byte_off)) & 0xffu);
  const int8_t b1 = static_cast<int8_t>((w >> (8 * (byte_off + 1))) & 0xffu);
  return pack_bf16x2_u32(static_cast<float>(b0), static_cast<float>(b1));
}

__device__ __forceinline__ uint8_t read_sf_any(
    const uint8_t* __restrict__ sf, int m, int kb, int num_k_blks, int sf_layout) {
  if (sf_layout == LASER_SF_LINEAR) {
    return __ldg(&sf[static_cast<size_t>(m) * num_k_blks + kb]);
  }
  const int64_t num_k_tiles = (num_k_blks + 3) >> 2;
  const int64_t tile_m = m >> 7;
  const int64_t m_inner = m & 31;
  const int64_t m_quad = (m >> 5) & 3;
  const int64_t tile_k = kb >> 2;
  const int64_t k_inner = kb & 3;
  const int64_t idx = (tile_m * num_k_tiles + tile_k) * 512 + (m_inner * 16 + m_quad * 4 + k_inner);
  return __ldg(&sf[idx]);
}

__device__ __forceinline__ uint8_t float_to_e8m0_ceil(float amax) {
  const float s = fmaxf(amax / 448.0f, 1e-30f);
  const uint32_t u = __float_as_uint(s);
  uint32_t exp = (u + 0x007fffffu) >> 23;
  if (exp > 254u) exp = 254u;
  return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ uint8_t float_to_ue4m3_ceil(float amax) {
  const float s = fmaxf(amax / 6.0f, 1e-12f);
  uint8_t best = 1u;
  for (int i = 1; i < 127; ++i) {
    if (decode_ue4m3(static_cast<uint8_t>(i)) >= s) {
      best = static_cast<uint8_t>(i);
      break;
    }
  }
  return best;
}

__device__ __forceinline__ uint8_t quant_e2m1_nibble(float v) {
  const uint8_t sign = (v < 0.0f) ? 8u : 0u;
  const float av = fabsf(v);
  uint8_t mag = 0u;
  if (av >= 5.0f) mag = 7u;       // 6.0
  else if (av >= 3.5f) mag = 6u;  // 4.0
  else if (av >= 2.5f) mag = 5u;  // 3.0
  else if (av >= 1.75f) mag = 4u; // 2.0
  else if (av >= 1.25f) mag = 3u; // 1.5
  else if (av >= 0.75f) mag = 2u; // 1.0
  else if (av >= 0.25f) mag = 1u; // 0.5
  return static_cast<uint8_t>(sign | mag);
}

__device__ __forceinline__ float apply_glu_fn(float gate, uint32_t kind) {
  if (kind == LASER_ACT_GLU_GEGLU || kind == LASER_ACT_GLU_GELU) {
    return 0.5f * gate * (1.0f + tanhf(0.7978845608028654f * (gate + 0.044715f * gate * gate * gate)));
  }
  if (kind == LASER_ACT_GLU_RELU) {
    return fmaxf(gate, 0.0f);
  }
  return gate / (1.0f + expf(-gate));
}

__device__ __forceinline__ float apply_gemm_epi(float v, uint32_t epi) {
  if (epi == LASER_EPILOGUE_GELU) {
    return 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
  } else if (epi == LASER_EPILOGUE_SILU) {
    return v / (1.0f + expf(-v));
  } else if (epi == 5u) {
    return fmaxf(v, 0.0f);
  }
  return v;
}

// Persistent SM120 7-opcode bytecode kernel (128 threads/CTA, ~10KB SMEM for high occupancy)
union ActionLoopSmem {
  struct {
    __nv_bfloat16 sa[32 * 72];
    float s_red[32];
  } gemm;
  struct {
    __nv_bfloat16 s_kv[32 * 264];
    float s_m[4][32];
    float s_l[4][32];
    float s_red[32];
  } attn;
  struct {
    float s_red0[32];
    float s_red1[32];
  } norm;
};

__device__ void exec_norm_ada(
    const ActionOpDesc& op, const ActionPtrTable& tbl,
    ActionLoopSmem& smem, int cta, int num_ctas) {
  const int M = static_cast<int>(op.d0);
  const int K = static_cast<int>(op.d1);
  const int norm_kind = static_cast<int>(op.d2);  // 0=RMS, 1=LN
  const int quant_mode = static_cast<int>(op.d3); // 0=none, 1=MXFP8, 2=NVFP4
  const int dtype_in = static_cast<int>(op.aux[0]);
  const int dtype_out = static_cast<int>(op.aux[1]);
  const int sf_layout = static_cast<int>(op.aux[2]);
  const bool has_norm_w = (op.flags & 1u) != 0u;
  const bool has_residual = (op.flags & 2u) != 0u;
  const bool has_ada_scale = (op.flags & 4u) != 0u;
  const bool has_ada_shift = (op.flags & 8u) != 0u;
  const bool ada_add_one = (op.flags & 16u) != 0u;
  const bool ada_broadcast = (op.flags & 32u) != 0u;
  const bool has_res_gate = (op.flags & 64u) != 0u;

  const void* x_ptr = resolve_cref(tbl, op.in[0]);
  const void* nw_ptr = has_norm_w ? resolve_cref(tbl, op.in[1]) : nullptr;
  const void* res_in_ptr = has_residual ? resolve_cref(tbl, op.in[2]) : nullptr;
  const void* sc_ptr = has_ada_scale ? resolve_cref(tbl, op.in[3]) : nullptr;
  const void* sh_ptr = has_ada_shift ? resolve_cref(tbl, op.in[4]) : nullptr;
  const void* rg_ptr = has_res_gate ? resolve_cref(tbl, op.in[5]) : nullptr;
  void* out_ptr = resolve_ref(tbl, op.out[0]);
  uint8_t* out_sf_ptr = static_cast<uint8_t*>(resolve_ref(tbl, op.out[1]));
  void* res_out_ptr = resolve_ref(tbl, op.out[2]);
  if (!x_ptr || !out_ptr || M <= 0 || K <= 0) return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  constexpr int kWarps = 4;

  auto read_elem = [&](const void* p, int dtype, int64_t idx) -> float {
    if (dtype == LASER_DTYPE_FP32) return __ldg(&static_cast<const float*>(p)[idx]);
    return __bfloat162float(__ldg(&static_cast<const __nv_bfloat16*>(p)[idx]));
  };
  auto write_elem = [&](void* p, int dtype, int64_t idx, float v) {
    if (dtype == LASER_DTYPE_FP32) static_cast<float*>(p)[idx] = v;
    else static_cast<__nv_bfloat16*>(p)[idx] = __float2bfloat16_rn(v);
  };

  for (int row = cta; row < M; row += num_ctas) {
    const int64_t row_off = static_cast<int64_t>(row) * K;
    const int64_t cond_row = ada_broadcast ? 0LL : static_cast<int64_t>(row);
    const int64_t cond_off = cond_row * K;

    float sum = 0.0f;
    float sq_sum = 0.0f;
    for (int d = tid; d < K; d += 128) {
      float x = read_elem(x_ptr, dtype_in, row_off + d);
      if (has_residual && res_in_ptr != nullptr) {
        if (has_res_gate && rg_ptr != nullptr) {
          const float g = read_elem(rg_ptr, LASER_DTYPE_BF16, cond_off + d);
          x = x * g + read_elem(res_in_ptr, dtype_in, row_off + d);
        } else {
          x += read_elem(res_in_ptr, dtype_in, row_off + d);
        }
        if (res_out_ptr != nullptr) {
          write_elem(res_out_ptr, dtype_in, row_off + d, x);
        }
      }
      if (norm_kind == 1) sum += x;
      sq_sum += x * x;
    }
    if (norm_kind == 1) {
      sum = warp_reduce_sum(sum);
      if (lane == 0) smem.norm.s_red0[warp_id] = sum;
    }
    sq_sum = warp_reduce_sum(sq_sum);
    if (lane == 0) smem.norm.s_red1[warp_id] = sq_sum;
    __syncthreads();

    if (warp_id == 0) {
      float m = (norm_kind == 1 && lane < kWarps) ? smem.norm.s_red0[lane] : 0.0f;
      float s2 = (lane < kWarps) ? smem.norm.s_red1[lane] : 0.0f;
      if (norm_kind == 1) m = warp_reduce_sum(m) / static_cast<float>(K);
      s2 = warp_reduce_sum(s2) / static_cast<float>(K);
      const float var = (norm_kind == 1) ? fmaxf(s2 - m * m, 0.0f) : s2;
      if (lane == 0) {
        smem.norm.s_red0[0] = m;
        smem.norm.s_red1[0] = rsqrtf(var + op.f0);
      }
    }
    __syncthreads();

    const float mean = (norm_kind == 1) ? smem.norm.s_red0[0] : 0.0f;
    const float inv_std = smem.norm.s_red1[0];

    if (quant_mode == 0) {
      for (int d = tid; d < K; d += 128) {
        float x = read_elem(x_ptr, dtype_in, row_off + d);
        if (has_residual && res_in_ptr != nullptr) {
          if (has_res_gate && rg_ptr != nullptr) {
            x = x * read_elem(rg_ptr, LASER_DTYPE_BF16, cond_off + d) +
                read_elem(res_in_ptr, dtype_in, row_off + d);
          } else {
            x += read_elem(res_in_ptr, dtype_in, row_off + d);
          }
        }
        float v = (x - mean) * inv_std;
        if (has_norm_w && nw_ptr != nullptr) {
          v *= read_elem(nw_ptr, LASER_DTYPE_BF16, d);
        }
        if (has_ada_scale && sc_ptr != nullptr) {
          const float sc = read_elem(sc_ptr, LASER_DTYPE_BF16, cond_off + d);
          v *= (ada_add_one ? (1.0f + sc) : sc);
        }
        if (has_ada_shift && sh_ptr != nullptr) {
          v += read_elem(sh_ptr, LASER_DTYPE_BF16, cond_off + d);
        }
        write_elem(out_ptr, dtype_out, row_off + d, v);
      }
    } else if (quant_mode == LASER_PRECISION_MXFP8 && out_sf_ptr != nullptr) {
      const int num_k_blks = K >> 5;
      const int num_k_tiles = (num_k_blks + 3) >> 2;
      auto* q_out = static_cast<uint8_t*>(out_ptr);
      for (int kb = warp_id; kb < num_k_blks; kb += kWarps) {
        const int d = (kb << 5) + lane;
        float x = read_elem(x_ptr, dtype_in, row_off + d);
        if (has_residual && res_in_ptr != nullptr) {
          if (has_res_gate && rg_ptr != nullptr) {
            x = x * read_elem(rg_ptr, LASER_DTYPE_BF16, cond_off + d) +
                read_elem(res_in_ptr, dtype_in, row_off + d);
          } else {
            x += read_elem(res_in_ptr, dtype_in, row_off + d);
          }
        }
        float v = (x - mean) * inv_std;
        if (has_norm_w && nw_ptr != nullptr) v *= read_elem(nw_ptr, LASER_DTYPE_BF16, d);
        if (has_ada_scale && sc_ptr != nullptr) {
          const float sc = read_elem(sc_ptr, LASER_DTYPE_BF16, cond_off + d);
          v *= (ada_add_one ? (1.0f + sc) : sc);
        }
        if (has_ada_shift && sh_ptr != nullptr) v += read_elem(sh_ptr, LASER_DTYPE_BF16, cond_off + d);
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const uint8_t e8 = float_to_e8m0_ceil(amax);
        const float inv_s = 1.0f / decode_e8m0(e8);
        const __nv_fp8_e4m3 qv(v * inv_s);
        q_out[row_off + d] = *reinterpret_cast<const uint8_t*>(&qv);
        if (lane == 0) {
          if (sf_layout == LASER_SF_LINEAR) {
            out_sf_ptr[static_cast<int64_t>(row) * num_k_blks + kb] = e8;
          } else {
            const int64_t idx = ((static_cast<int64_t>(row) >> 7) * num_k_tiles + (kb >> 2)) * 512 +
                                ((row & 31) * 16 + ((row >> 5) & 3) * 4 + (kb & 3));
            out_sf_ptr[idx] = e8;
          }
        }
      }
    } else if (quant_mode == LASER_PRECISION_NVFP4 && out_sf_ptr != nullptr) {
      const int num_k_blks = K >> 4;
      const int num_k_tiles = (num_k_blks + 3) >> 2;
      auto* q_out = static_cast<uint8_t*>(out_ptr);
      const float inv_gs = (op.f1 > 0.0f) ? (1.0f / op.f1) : 1.0f;
      for (int kb = tid; kb < num_k_blks; kb += 128) {
        float vals[16];
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) {
          const int d = (kb << 4) + i;
          float x = read_elem(x_ptr, dtype_in, row_off + d);
          if (has_residual && res_in_ptr != nullptr) {
            if (has_res_gate && rg_ptr != nullptr) {
              x = x * read_elem(rg_ptr, LASER_DTYPE_BF16, cond_off + d) +
                  read_elem(res_in_ptr, dtype_in, row_off + d);
            } else {
              x += read_elem(res_in_ptr, dtype_in, row_off + d);
            }
          }
          float v = (x - mean) * inv_std;
          if (has_norm_w && nw_ptr != nullptr) v *= read_elem(nw_ptr, LASER_DTYPE_BF16, d);
          if (has_ada_scale && sc_ptr != nullptr) {
            const float sc = read_elem(sc_ptr, LASER_DTYPE_BF16, cond_off + d);
            v *= (ada_add_one ? (1.0f + sc) : sc);
          }
          if (has_ada_shift && sh_ptr != nullptr) v += read_elem(sh_ptr, LASER_DTYPE_BF16, cond_off + d);
          vals[i] = v * inv_gs;
          amax = fmaxf(amax, fabsf(vals[i]));
        }
        const uint8_t sf = float_to_ue4m3_ceil(amax);
        const float inv_s = 1.0f / decode_ue4m3(sf);
        for (int i = 0; i < 8; ++i) {
          const uint8_t lo = quant_e2m1_nibble(vals[2 * i] * inv_s);
          const uint8_t hi = quant_e2m1_nibble(vals[2 * i + 1] * inv_s);
          q_out[static_cast<int64_t>(row) * (K >> 1) + (kb << 3) + i] = static_cast<uint8_t>(lo | (hi << 4));
        }
        if (sf_layout == LASER_SF_LINEAR) {
          out_sf_ptr[static_cast<int64_t>(row) * num_k_blks + kb] = sf;
        } else {
          const int64_t idx = ((static_cast<int64_t>(row) >> 7) * num_k_tiles + (kb >> 2)) * 512 +
                              ((row & 31) * 16 + ((row >> 5) & 3) * 4 + (kb & 3));
          out_sf_ptr[idx] = sf;
        }
      }
    }
    __syncthreads();
  }
}

__device__ void exec_gemm_skinny(
    const ActionOpDesc& op, const ActionPtrTable& tbl,
    ActionLoopSmem& smem, float* partials, size_t max_partial_floats,
    uint32_t* barrier_cnt, uint32_t* barrier_sense, uint32_t& local_sense,
    int cta, int num_ctas) {
  const int M = static_cast<int>(op.d0);
  const int N = static_cast<int>(op.d1);
  const int K = static_cast<int>(op.d2);
  const int prec = static_cast<int>(op.d3);
  const uint32_t epi = op.aux[0];
  const int sf_layout = static_cast<int>(op.aux[1]);
  const int dtype_out = static_cast<int>(op.aux[2]);
  const int bias_dtype = static_cast<int>(op.aux[3]);
  const float alpha = op.f0;

  const __nv_bfloat16* A = static_cast<const __nv_bfloat16*>(resolve_cref(tbl, op.in[0]));
  const void* W = resolve_cref(tbl, op.in[1]);
  const void* sf_w = resolve_cref(tbl, op.in[2]);
  const void* bias = resolve_cref(tbl, op.in[3]);
  const __nv_bfloat16* res = static_cast<const __nv_bfloat16*>(resolve_cref(tbl, op.in[4]));
  void* out = resolve_ref(tbl, op.out[0]);
  if (!A || !W || !out || M <= 0 || N <= 0 || K <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const bool a_bf16 = ((reinterpret_cast<uintptr_t>(A) & 15) == 0);
  const bool w_aligned = ((reinterpret_cast<uintptr_t>(W) & 15) == 0);
  const bool out_aligned = ((reinterpret_cast<uintptr_t>(out) & 3) == 0);
  const bool tc_ok =
      a_bf16 && w_aligned && out_aligned && (M <= 64) && ((N & 31) == 0) &&
      ((prec == LASER_PRECISION_NVFP4) ? ((K & 127) == 0 && sf_w != nullptr)
                                       : ((K & 63) == 0 && (prec != LASER_PRECISION_MXFP8 || sf_w != nullptr)));

  if (!tc_ok) {
    // Generic exact fallback for arbitrary unaligned shapes or M > 64
    const int64_t total_pairs = static_cast<int64_t>(M) * N;
    const int64_t global_warp = static_cast<int64_t>(cta) * 4 + warp;
    const int64_t warp_stride = static_cast<int64_t>(num_ctas) * 4;
    const float* per_ch_s = (prec == LASER_PRECISION_FP8 || prec == LASER_PRECISION_INT8)
                                ? static_cast<const float*>(sf_w)
                                : nullptr;
    const int num_k_blks_mx = K >> 5;
    const int num_k_blks_nv = K >> 4;
    for (int64_t idx = global_warp; idx < total_pairs; idx += warp_stride) {
      const int m = static_cast<int>(idx / N);
      const int n = static_cast<int>(idx % N);
      const __nv_bfloat16* ar = A + static_cast<int64_t>(m) * K;
      float acc = 0.0f;
      if (prec == LASER_PRECISION_BF16) {
        const __nv_bfloat16* br = static_cast<const __nv_bfloat16*>(W) + static_cast<int64_t>(n) * K;
        acc = warp_dot_bf16_bf16_row(ar, br, K, lane);
      } else if (prec == LASER_PRECISION_NVFP4 && sf_w != nullptr) {
        const uint8_t* br = static_cast<const uint8_t*>(W) + static_cast<int64_t>(n) * (K >> 1);
        const uint8_t* sfb = static_cast<const uint8_t*>(sf_w);
        for (int k = lane * 2; k < K; k += 64) {
          const float sc = decode_ue4m3(read_sf_any(sfb, n, k >> 4, num_k_blks_nv, sf_layout));
          const uint8_t pk = __ldg(&br[k >> 1]);
          const uint32_t u = e2m1x2_bf16x2_scaled(pk, sc);
          const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&u);
          const float2 bf = __bfloat1622float2(b2);
          acc += __bfloat162float(__ldg(&ar[k])) * bf.x + __bfloat162float(__ldg(&ar[k + 1])) * bf.y;
        }
        acc = warp_reduce_sum(acc);
      } else {
        const uint8_t* br = static_cast<const uint8_t*>(W) + static_cast<int64_t>(n) * K;
        const uint8_t* sfb = (prec == LASER_PRECISION_MXFP8) ? static_cast<const uint8_t*>(sf_w) : nullptr;
        for (int k = lane; k < K; k += 32) {
          float wv = 0.0f;
          if (prec == LASER_PRECISION_INT8) {
            wv = static_cast<float>(static_cast<int8_t>(__ldg(&br[k])));
          } else {
            const uint8_t b = __ldg(&br[k]);
            wv = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&b));
            if (sfb != nullptr) wv *= decode_e8m0(read_sf_any(sfb, n, k >> 5, num_k_blks_mx, sf_layout));
          }
          acc += __bfloat162float(__ldg(&ar[k])) * wv;
        }
        acc = warp_reduce_sum(acc);
      }
      if (lane == 0) {
        float v = acc * alpha * (per_ch_s ? __ldg(&per_ch_s[n]) : 1.0f);
        if (bias != nullptr) {
          v += (bias_dtype == LASER_DTYPE_FP32)
                   ? __ldg(&static_cast<const float*>(bias)[n])
                   : __bfloat162float(__ldg(&static_cast<const __nv_bfloat16*>(bias)[n]));
        }
        if (res != nullptr) v += __bfloat162float(__ldg(&res[static_cast<int64_t>(m) * N + n]));
        v = apply_gemm_epi(v, epi);
        if (dtype_out == LASER_DTYPE_FP32) {
          static_cast<float*>(out)[static_cast<int64_t>(m) * N + n] = v;
        } else {
          static_cast<__nv_bfloat16*>(out)[static_cast<int64_t>(m) * N + n] = __float2bfloat16_rn(v);
        }
      }
    }
    return;
  }

  constexpr int kBN = 32;  // 4 warps * 8 cols = 32 cols
  constexpr int kBK = 64;
  constexpr int kLd = kBK + 8;
  const int kRows = (M <= 16) ? 16 : 32;
  const int m_slices = (M <= 16) ? 1 : 2;
  const int n_tiles = N / kBN;

  // Choose deterministic split-K factor that fits scratch partials and balances 82+ SMs
  const int k_unit = (prec == LASER_PRECISION_NVFP4) ? 128 : 64;
  const size_t mn = static_cast<size_t>(M) * static_cast<size_t>(N);
  const int max_s = (partials && mn > 0 && max_partial_floats >= 2 * mn)
                        ? static_cast<int>(std::min<size_t>(4ULL, max_partial_floats / mn))
                        : 1;
  int splits = 1;
  if (m_slices * n_tiles < num_ctas && K >= 512) {
    for (int s = max_s; s >= 2; --s) {
      if ((K % (s * k_unit)) == 0 && (K / s) >= 256) {
        splits = s;
        break;
      }
    }
  }
  const int k_per_split = K / splits;
  const int total_tiles = m_slices * n_tiles * splits;

  const int num_k_blks_nv = K >> 4;
  const int num_k_blks_mx = K >> 5;
  const float* per_ch_s = (prec == LASER_PRECISION_FP8 || prec == LASER_PRECISION_INT8)
                              ? static_cast<const float*>(sf_w)
                              : nullptr;

  auto write_final = [&](int r, int n, float v0, float v1) {
    const float s0 = (per_ch_s ? __ldg(&per_ch_s[n]) : 1.0f) * alpha;
    const float s1 = (per_ch_s ? __ldg(&per_ch_s[n + 1]) : 1.0f) * alpha;
    float b0 = 0.0f, b1 = 0.0f;
    if (bias != nullptr) {
      if (bias_dtype == LASER_DTYPE_FP32) {
        b0 = __ldg(&static_cast<const float*>(bias)[n]);
        b1 = __ldg(&static_cast<const float*>(bias)[n + 1]);
      } else {
        const float2 bv = __bfloat1622float2(__ldg(&reinterpret_cast<const __nv_bfloat162*>(bias)[n >> 1]));
        b0 = bv.x; b1 = bv.y;
      }
    }
    float o0 = v0 * s0 + b0;
    float o1 = v1 * s1 + b1;
    if (res != nullptr) {
      const float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(res + static_cast<size_t>(r) * N + n));
      o0 += rv.x; o1 += rv.y;
    }
    o0 = apply_gemm_epi(o0, epi);
    o1 = apply_gemm_epi(o1, epi);
    if (dtype_out == LASER_DTYPE_FP32) {
      float* fp = static_cast<float*>(out) + static_cast<size_t>(r) * N + n;
      fp[0] = o0; fp[1] = o1;
    } else {
      *reinterpret_cast<uint32_t*>(static_cast<__nv_bfloat16*>(out) + static_cast<size_t>(r) * N + n) =
          pack_bf16x2_u32(o0, o1);
    }
  };

  for (int tile = cta; tile < total_tiles; tile += num_ctas) {
    const int n_tile = tile % n_tiles;
    const int tmp = tile / n_tiles;
    const int split_id = tmp % splits;
    const int m_slice = tmp / splits;
    const int m_base = m_slice * kRows;
    const int n_cta = n_tile * kBN;
    const int k_start = split_id * k_per_split;
    const int k_end = k_start + k_per_split;

    float acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    const int n_w = n_cta + warp * 8 + g;

    for (int k_cta = k_start; k_cta < k_end; k_cta += kBK) {
      // Load BM x 64 A tile
      const int vecs = kRows * (kBK / 8);
      for (int i = tid; i < vecs; i += 128) {
        const int r = i >> 3;
        const int c = (i & 7) << 3;
        const int gm = m_base + r;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gm < M) v = *reinterpret_cast<const uint4*>(A + static_cast<size_t>(gm) * K + k_cta + c);
        *reinterpret_cast<uint4*>(smem.gemm.sa + r * kLd + c) = v;
      }
      __syncthreads();

      uint32_t ar[4][8];
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        if (kRows == 16 && rr >= 2) break;
        const __nv_bfloat16* p = smem.gemm.sa + (g + 8 * rr) * kLd + 16 * t;
        const uint4 v0 = *reinterpret_cast<const uint4*>(p);
        const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
        ar[rr][0] = v0.x; ar[rr][1] = v0.y; ar[rr][2] = v0.z; ar[rr][3] = v0.w;
        ar[rr][4] = v1.x; ar[rr][5] = v1.y; ar[rr][6] = v1.z; ar[rr][7] = v1.w;
      }

      if (prec == LASER_PRECISION_BF16) {
        const __nv_bfloat16* wr = static_cast<const __nv_bfloat16*>(W) + static_cast<size_t>(n_w) * K + k_cta + 16 * t;
        const uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(wr));
        const uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(wr + 8));
        const uint32_t ws[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const uint32_t b0 = ws[2 * s];
          const uint32_t b1 = ws[2 * s + 1];
          for (int mt = 0; mt < (kRows == 16 ? 1 : 2); ++mt) {
            const float c_in[4] = {acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]};
            const uint32_t aa[4] = {ar[2 * mt][2 * s], ar[2 * mt + 1][2 * s], ar[2 * mt][2 * s + 1], ar[2 * mt + 1][2 * s + 1]};
            const uint32_t bb[2] = {b0, b1};
            mma_m16n8k16_bf16_f32(acc[mt], aa, bb, c_in);
          }
        }
      } else if (prec == LASER_PRECISION_NVFP4) {
        // kBK=64 -> 32 bytes/row; 4 lanes along t each load 8 bytes (uint2)
        const uint8_t* wr = static_cast<const uint8_t*>(W) + static_cast<size_t>(n_w) * (K >> 1) + ((k_cta + 16 * t) >> 1);
        const uint2 wv = *reinterpret_cast<const uint2*>(__builtin_assume_aligned(wr, 8));
        const int kb = (k_cta + 16 * t) >> 4;
        const float sc = decode_ue4m3(read_sf_any(static_cast<const uint8_t*>(sf_w), n_w, kb, num_k_blks_nv, sf_layout));
        const uint32_t ws[2] = {wv.x, wv.y};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const uint32_t word = ws[s >> 1];
          const uint32_t b0 = e2m1x2_bf16x2_scaled((word >> (16 * (s & 1))) & 0xffu, sc);
          const uint32_t b1 = e2m1x2_bf16x2_scaled((word >> (16 * (s & 1) + 8)) & 0xffu, sc);
          for (int mt = 0; mt < (kRows == 16 ? 1 : 2); ++mt) {
            const float c_in[4] = {acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]};
            const uint32_t aa[4] = {ar[2 * mt][2 * s], ar[2 * mt + 1][2 * s], ar[2 * mt][2 * s + 1], ar[2 * mt + 1][2 * s + 1]};
            const uint32_t bb[2] = {b0, b1};
            mma_m16n8k16_bf16_f32(acc[mt], aa, bb, c_in);
          }
        }
      } else {
        const uint8_t* wr = static_cast<const uint8_t*>(W) + static_cast<size_t>(n_w) * K + k_cta + 16 * t;
        const uint4 wv4 = __ldg(reinterpret_cast<const uint4*>(wr));
        const uint32_t ws[4] = {wv4.x, wv4.y, wv4.z, wv4.w};
        float sc = 1.0f;
        if (prec == LASER_PRECISION_MXFP8) {
          const int kb = (k_cta + 16 * t) >> 5;
          sc = decode_e8m0(read_sf_any(static_cast<const uint8_t*>(sf_w), n_w, kb, num_k_blks_mx, sf_layout));
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const uint32_t b0 = (prec == LASER_PRECISION_INT8) ? i8x2_bf16x2(ws[s], 0) : e4m3x2_bf16x2_scaled(ws[s], 0, sc);
          const uint32_t b1 = (prec == LASER_PRECISION_INT8) ? i8x2_bf16x2(ws[s], 2) : e4m3x2_bf16x2_scaled(ws[s], 2, sc);
          for (int mt = 0; mt < (kRows == 16 ? 1 : 2); ++mt) {
            const float c_in[4] = {acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]};
            const uint32_t aa[4] = {ar[2 * mt][2 * s], ar[2 * mt + 1][2 * s], ar[2 * mt][2 * s + 1], ar[2 * mt + 1][2 * s + 1]};
            const uint32_t bb[2] = {b0, b1};
            mma_m16n8k16_bf16_f32(acc[mt], aa, bb, c_in);
          }
        }
      }
      __syncthreads();
    }

    const int n_out = n_cta + warp * 8 + 2 * t;
    const int max_mt = (kRows == 16) ? 1 : 2;
    for (int mt = 0; mt < max_mt; ++mt) {
      const int r0 = m_base + 16 * mt + g;
      const int r1 = r0 + 8;
      if (splits == 1) {
        if (r0 < M) write_final(r0, n_out, acc[mt][0], acc[mt][1]);
        if (r1 < M) write_final(r1, n_out, acc[mt][2], acc[mt][3]);
      } else {
        float* dst_base = partials + static_cast<size_t>(split_id) * mn;
        if (r0 < M) {
          dst_base[static_cast<size_t>(r0) * N + n_out] = acc[mt][0];
          dst_base[static_cast<size_t>(r0) * N + n_out + 1] = acc[mt][1];
        }
        if (r1 < M) {
          dst_base[static_cast<size_t>(r1) * N + n_out] = acc[mt][2];
          dst_base[static_cast<size_t>(r1) * N + n_out + 1] = acc[mt][3];
        }
      }
    }
  }

  if (splits > 1) {
    grid_barrier(barrier_cnt, barrier_sense, static_cast<uint32_t>(num_ctas), local_sense);
    const size_t pairs = mn >> 1;
    const size_t global_tid = static_cast<size_t>(cta) * 128 + tid;
    const size_t stride = static_cast<size_t>(num_ctas) * 128;
    for (size_t i = global_tid; i < pairs; i += stride) {
      const size_t elem = i << 1;
      const int r = static_cast<int>(elem / N);
      const int n = static_cast<int>(elem % N);
      float s0 = 0.0f, s1 = 0.0f;
      for (int sp = 0; sp < splits; ++sp) {
        s0 += partials[static_cast<size_t>(sp) * mn + elem];
        s1 += partials[static_cast<size_t>(sp) * mn + elem + 1];
      }
      write_final(r, n, s0, s1);
    }
  }
}

__device__ void exec_qkv_rope_split(
    const ActionOpDesc& op, const ActionPtrTable& tbl, int cta, int num_ctas) {
  const int M = static_cast<int>(op.d0);
  const int qh = static_cast<int>(op.d1);
  const int kvh = static_cast<int>(op.d2);
  const int D = static_cast<int>(op.d3);
  const int d_rot = (op.aux[0] > 0) ? static_cast<int>(op.aux[0]) : D;
  const bool interleaved = (op.aux[1] != 0u);
  const bool bhsd = (op.aux[2] != 0u);
  const int total_h = qh + 2 * kvh;
  const int qkv_stride = (op.aux[3] > 0) ? static_cast<int>(op.aux[3]) : (total_h * D);
  const bool has_q_norm = (op.flags & 1u) != 0u;
  const bool has_k_norm = (op.flags & 2u) != 0u;
  const bool has_rope = (op.flags & 4u) != 0u;

  const __nv_bfloat16* qkv = static_cast<const __nv_bfloat16*>(resolve_cref(tbl, op.in[0]));
  const __nv_bfloat16* cos_p = has_rope ? static_cast<const __nv_bfloat16*>(resolve_cref(tbl, op.in[1])) : nullptr;
  const __nv_bfloat16* sin_p = has_rope ? static_cast<const __nv_bfloat16*>(resolve_cref(tbl, op.in[2])) : nullptr;
  const __nv_bfloat16* qnw = has_q_norm ? static_cast<const __nv_bfloat16*>(resolve_cref(tbl, op.in[3])) : nullptr;
  const __nv_bfloat16* knw = has_k_norm ? static_cast<const __nv_bfloat16*>(resolve_cref(tbl, op.in[4])) : nullptr;
  __nv_bfloat16* q_out = static_cast<__nv_bfloat16*>(resolve_ref(tbl, op.out[0]));
  __nv_bfloat16* k_out = static_cast<__nv_bfloat16*>(resolve_ref(tbl, op.out[1]));
  __nv_bfloat16* v_out = static_cast<__nv_bfloat16*>(resolve_ref(tbl, op.out[2]));
  if (!qkv || !q_out || !k_out || !v_out || M <= 0 || D <= 0) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t total_jobs = static_cast<int64_t>(M) * total_h;
  const int64_t g_warp = static_cast<int64_t>(cta) * 4 + warp;
  const int64_t w_stride = static_cast<int64_t>(num_ctas) * 4;
  const int half_rot = d_rot >> 1;

  for (int64_t job = g_warp; job < total_jobs; job += w_stride) {
    const int m = static_cast<int>(job / total_h);
    const int h = static_cast<int>(job % total_h);
    const __nv_bfloat16* src = qkv + static_cast<int64_t>(m) * qkv_stride + static_cast<int64_t>(h) * D;

    const bool is_q = (h < qh);
    const bool is_k = (!is_q && h < qh + kvh);
    const int out_h = is_q ? h : (is_k ? (h - qh) : (h - qh - kvh));
    const int head_cnt = is_q ? qh : kvh;
    __nv_bfloat16* dst_base = is_q ? q_out : (is_k ? k_out : v_out);
    __nv_bfloat16* dst = bhsd ? (dst_base + (static_cast<int64_t>(out_h) * M + m) * D)
                              : (dst_base + (static_cast<int64_t>(m) * head_cnt + out_h) * D);

    const bool do_norm = (is_q && has_q_norm && qnw != nullptr) || (is_k && has_k_norm && knw != nullptr);
    const __nv_bfloat16* nw = is_q ? qnw : knw;
    float inv_rms = 1.0f;
    if (do_norm) {
      float sq = 0.0f;
      for (int d = lane; d < D; d += 32) {
        const float x = __bfloat162float(__ldg(&src[d]));
        sq += x * x;
      }
      sq = warp_reduce_sum(sq);
      inv_rms = rsqrtf(sq / static_cast<float>(D) + op.f0);
    }

    auto read_normed = [&](int d) -> float {
      float x = __bfloat162float(__ldg(&src[d]));
      if (do_norm) x *= inv_rms * __bfloat162float(__ldg(&nw[d]));
      return x;
    };

    if ((is_q || is_k) && has_rope && cos_p != nullptr && d_rot > 0) {
      const int cos_row_stride = (sin_p == nullptr) ? d_rot : half_rot;
      const int64_t r_off = static_cast<int64_t>(m) * cos_row_stride;
      for (int i = lane; i < half_rot; i += 32) {
        const float c = __bfloat162float(__ldg(&cos_p[r_off + (sin_p == nullptr ? (interleaved ? 2 * i : i) : i)]));
        const float s = (sin_p != nullptr)
                            ? __bfloat162float(__ldg(&sin_p[static_cast<int64_t>(m) * half_rot + i]))
                            : __bfloat162float(__ldg(&cos_p[r_off + (interleaved ? (2 * i + 1) : (half_rot + i))]));
        if (interleaved) {
          const float x0 = read_normed(2 * i);
          const float x1 = read_normed(2 * i + 1);
          dst[2 * i] = __float2bfloat16_rn(x0 * c - x1 * s);
          dst[2 * i + 1] = __float2bfloat16_rn(x0 * s + x1 * c);
        } else {
          const float x0 = read_normed(i);
          const float x1 = read_normed(i + half_rot);
          dst[i] = __float2bfloat16_rn(x0 * c - x1 * s);
          dst[i + half_rot] = __float2bfloat16_rn(x1 * c + x0 * s);
        }
      }
      for (int d = d_rot + lane; d < D; d += 32) {
        dst[d] = __float2bfloat16_rn(read_normed(d));
      }
    } else {
      for (int d = lane; d < D; d += 32) {
        dst[d] = __float2bfloat16_rn(read_normed(d));
      }
    }
  }
}

__device__ void exec_attn_splitkv(
    const ActionOpDesc& op, const ActionPtrTable& tbl,
    ActionLoopSmem& smem, float* partials, size_t max_partial_floats,
    uint32_t* barrier_cnt, uint32_t* barrier_sense, uint32_t& local_sense,
    int cta, int num_ctas) {
  const int Q_tok = static_cast<int>(op.d0);
  const int KV_tok = static_cast<int>(op.d1);
  const int qh = static_cast<int>(op.d2);
  const int kvh = static_cast<int>(op.d3);
  const int D = static_cast<int>(op.aux[0]);
  const int seg0_len = (op.aux[1] > 0) ? static_cast<int>(op.aux[1]) : KV_tok;
  const int kv_stride = (op.aux[2] > 0) ? static_cast<int>(op.aux[2]) : KV_tok;
  const int kv2_stride = (op.aux[3] > 0) ? static_cast<int>(op.aux[3]) : (KV_tok - seg0_len);
  const bool causal = (op.flags & 1u) != 0u;
  const bool bhsd = (op.flags & 2u) != 0u;
  const bool use_ring = (op.flags & 4u) != 0u;
  const float scale = (op.f0 > 0.0f) ? op.f0 : rsqrtf(static_cast<float>(D));

  const __nv_bfloat16* Q = static_cast<const __nv_bfloat16*>(resolve_cref(tbl, op.in[0]));
  const __nv_bfloat16* K0 = static_cast<const __nv_bfloat16*>(resolve_cref(tbl, op.in[1]));
  const __nv_bfloat16* V0 = static_cast<const __nv_bfloat16*>(resolve_cref(tbl, op.in[2]));
  const __nv_bfloat16* K1 = use_ring ? static_cast<const __nv_bfloat16*>(resolve_cref(tbl, op.in[3])) : nullptr;
  const __nv_bfloat16* V1 = use_ring ? static_cast<const __nv_bfloat16*>(resolve_cref(tbl, op.in[4])) : nullptr;
  __nv_bfloat16* O = static_cast<__nv_bfloat16*>(resolve_ref(tbl, op.out[0]));
  if (!Q || !K0 || !V0 || !O || Q_tok <= 0 || KV_tok <= 0 || D <= 0 || D > 256) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gqa = (qh + kvh - 1) / kvh;
  const int per_kvh_queries = Q_tok * gqa;
  const int q_groups_per_kvh = (per_kvh_queries + 3) >> 2;  // 4 queries per CTA sharing KV SMEM!
  const int total_q = Q_tok * qh;
  const int stride_d = D + 8;

  const size_t per_split_floats = static_cast<size_t>(total_q) * static_cast<size_t>(D + 2);
  const int max_s = (partials && per_split_floats > 0 && max_partial_floats >= 2 * per_split_floats)
                        ? static_cast<int>(std::min<size_t>(16ULL, max_partial_floats / per_split_floats))
                        : 1;
  int splits = 1;
  const int base_work = kvh * q_groups_per_kvh;
  if (KV_tok >= 64 && base_work < num_ctas && max_s >= 2) {
    splits = std::min(max_s, std::max(1, (num_ctas + base_work - 1) / base_work));
    splits = std::min(splits, (KV_tok + 31) / 32);
  }
  const int kv_per_split = (KV_tok + splits - 1) / splits;
  const int total_tasks = base_work * splits;

  auto get_q_ptr = [&](int qm, int q_h) -> const __nv_bfloat16* {
    return bhsd ? (Q + (static_cast<int64_t>(q_h) * Q_tok + qm) * D)
                : (Q + (static_cast<int64_t>(qm) * qh + q_h) * D);
  };
  auto get_kv_ptr = [&](const __nv_bfloat16* p0, const __nv_bfloat16* p1, int kh, int kv_idx) -> const __nv_bfloat16* {
    if (use_ring && p1 != nullptr && kv_idx >= seg0_len) {
      const int idx1 = kv_idx - seg0_len;
      return bhsd ? (p1 + (static_cast<int64_t>(kh) * kv2_stride + idx1) * D)
                  : (p1 + (static_cast<int64_t>(idx1) * kvh + kh) * D);
    }
    return bhsd ? (p0 + (static_cast<int64_t>(kh) * kv_stride + kv_idx) * D)
                : (p0 + (static_cast<int64_t>(kv_idx) * kvh + kh) * D);
  };

  const int kTileKv = 32;  // 32 * 264 * 2 = 16,896 bytes (reused for K then V!)
  for (int task = cta; task < total_tasks; task += num_ctas) {
    const int sp = task % splits;
    const int tmp = task / splits;
    const int qg = tmp % q_groups_per_kvh;
    const int kh = tmp / q_groups_per_kvh;

    const int q_local_idx = qg * 4 + warp;
    const bool q_valid = (q_local_idx < per_kvh_queries);
    const int qm = q_valid ? (q_local_idx / gqa) : 0;
    const int q_h = q_valid ? (kh * gqa + (q_local_idx % gqa)) : 0;
    const bool h_valid = q_valid && (q_h < qh);
    const int q_causal_lim = causal ? (KV_tok - Q_tok + qm) : KV_tok;

    float q_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (h_valid) {
      const __nv_bfloat16* qp = get_q_ptr(qm, q_h);
      for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        if (d < D) q_reg[i] = __bfloat162float(__ldg(&qp[d]));
      }
    }
    float m_run = -1e30f;
    float l_run = 0.0f;

    const int kv_beg = sp * kv_per_split;
    const int kv_end = std::min(KV_tok, kv_beg + kv_per_split);

    for (int t0 = kv_beg; t0 < kv_end; t0 += kTileKv) {
      const int cur_len = std::min(kTileKv, kv_end - t0);
      // 1) Load K tile into smem.attn.s_kv
      for (int k_rel = warp; k_rel < cur_len; k_rel += 4) {
        const __nv_bfloat16* kp = get_kv_ptr(K0, K1, kh, t0 + k_rel);
        __nv_bfloat16* dst = smem.attn.s_kv + k_rel * stride_d;
        for (int d = lane; d < D; d += 32) dst[d] = __ldg(&kp[d]);
      }
      __syncthreads();

      // 2) Compute scores + online softmax weights for each warp's Q
      float max_tile = m_run;
      float p_tile[32];
      for (int k_rel = 0; k_rel < cur_len; ++k_rel) {
        float sc = -1e30f;
        if (h_valid && (!causal || (t0 + k_rel) <= q_causal_lim)) {
          const __nv_bfloat16* ks = smem.attn.s_kv + k_rel * stride_d;
          float acc = 0.0f;
          for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            if (d < D) acc += q_reg[i] * __bfloat162float(ks[d]);
          }
          sc = warp_reduce_sum(acc) * scale;
        }
        p_tile[k_rel] = sc;
        max_tile = fmaxf(max_tile, sc);
      }
      const float alpha_m = expf(m_run - max_tile);
      float l_tile = 0.0f;
      for (int k_rel = 0; k_rel < cur_len; ++k_rel) {
        const float w = (p_tile[k_rel] > -1e20f) ? expf(p_tile[k_rel] - max_tile) : 0.0f;
        p_tile[k_rel] = w;
        l_tile += w;
      }
      for (int i = 0; i < 8; ++i) o_reg[i] *= alpha_m;
      m_run = max_tile;
      l_run = l_run * alpha_m + l_tile;
      __syncthreads();

      // 3) Overwrite smem.attn.s_kv with V tile
      for (int k_rel = warp; k_rel < cur_len; k_rel += 4) {
        const __nv_bfloat16* vp = get_kv_ptr(V0, V1, kh, t0 + k_rel);
        __nv_bfloat16* dst = smem.attn.s_kv + k_rel * stride_d;
        for (int d = lane; d < D; d += 32) dst[d] = __ldg(&vp[d]);
      }
      __syncthreads();

      // 4) Accumulate P * V in FP32
      if (h_valid) {
        for (int k_rel = 0; k_rel < cur_len; ++k_rel) {
          const float w = p_tile[k_rel];
          if (w == 0.0f) continue;
          const __nv_bfloat16* vs = smem.attn.s_kv + k_rel * stride_d;
          for (int i = 0; i < 8; ++i) {
            const int d = lane + i * 32;
            if (d < D) o_reg[i] = fmaf(w, __bfloat162float(vs[d]), o_reg[i]);
          }
        }
      }
      __syncthreads();
    }

    if (h_valid) {
      if (splits == 1) {
        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        __nv_bfloat16* op_dst = bhsd ? (O + (static_cast<int64_t>(q_h) * Q_tok + qm) * D)
                                     : (O + (static_cast<int64_t>(qm) * qh + q_h) * D);
        for (int i = 0; i < 8; ++i) {
          const int d = lane + i * 32;
          if (d < D) op_dst[d] = __float2bfloat16_rn(o_reg[i] * inv_l);
        }
      } else {
        const int flat_q = qm * qh + q_h;
        float* dst = partials + static_cast<size_t>(sp) * per_split_floats +
                     static_cast<size_t>(flat_q) * (D + 2);
        for (int i = 0; i < 8; ++i) {
          const int d = lane + i * 32;
          if (d < D) dst[d] = o_reg[i];
        }
        if (lane == 0) {
          dst[D] = m_run;
          dst[D + 1] = l_run;
        }
      }
    }
  }

  if (splits > 1) {
    grid_barrier(barrier_cnt, barrier_sense, static_cast<uint32_t>(num_ctas), local_sense);
    const int64_t g_warp = static_cast<int64_t>(cta) * 4 + warp;
    const int64_t w_stride = static_cast<int64_t>(num_ctas) * 4;
    for (int64_t flat_q = g_warp; flat_q < total_q; flat_q += w_stride) {
      const int qm = static_cast<int>(flat_q / qh);
      const int q_h = static_cast<int>(flat_q % qh);
      float m_max = -1e30f;
      for (int sp = 0; sp < splits; ++sp) {
        const float* src = partials + static_cast<size_t>(sp) * per_split_floats +
                           static_cast<size_t>(flat_q) * (D + 2);
        m_max = fmaxf(m_max, src[D]);
      }
      float l_tot = 0.0f;
      float o_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (int sp = 0; sp < splits; ++sp) {
        const float* src = partials + static_cast<size_t>(sp) * per_split_floats +
                           static_cast<size_t>(flat_q) * (D + 2);
        const float l_sp = src[D + 1];
        if (l_sp <= 0.0f) continue;
        const float w = expf(src[D] - m_max);
        l_tot += l_sp * w;
        for (int i = 0; i < 8; ++i) {
          const int d = lane + i * 32;
          if (d < D) o_acc[i] = fmaf(w, src[d], o_acc[i]);
        }
      }
      const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
      __nv_bfloat16* op_dst = bhsd ? (O + (static_cast<int64_t>(q_h) * Q_tok + qm) * D)
                                   : (O + (static_cast<int64_t>(qm) * qh + q_h) * D);
      for (int i = 0; i < 8; ++i) {
        const int d = lane + i * 32;
        if (d < D) op_dst[d] = __float2bfloat16_rn(o_acc[i] * inv_l);
      }
    }
  }
}

__device__ void exec_act_glu(
    const ActionOpDesc& op, const ActionPtrTable& tbl, int cta, int num_ctas) {
  const int M = static_cast<int>(op.d0);
  const int N = static_cast<int>(op.d1);
  const uint32_t act_kind = op.d2;
  const int quant_mode = static_cast<int>(op.d3);
  const int sf_layout = static_cast<int>(op.aux[0]);
  const int in_stride = (op.aux[1] > 0) ? static_cast<int>(op.aux[1])
                                          : ((act_kind <= LASER_ACT_GLU_GEGLU) ? (2 * N) : N);
  const int up_off = (op.aux[2] > 0) ? static_cast<int>(op.aux[2]) : N;
  const bool interleaved = (op.flags & 1u) != 0u;
  const bool has_bias = (op.flags & 2u) != 0u;
  const bool is_glu = (act_kind == LASER_ACT_GLU_SWIGLU || act_kind == LASER_ACT_GLU_GEGLU);

  const __nv_bfloat16* in0 = static_cast<const __nv_bfloat16*>(resolve_cref(tbl, op.in[0]));
  const __nv_bfloat16* in1 = static_cast<const __nv_bfloat16*>(resolve_cref(tbl, op.in[1]));
  const __nv_bfloat16* bias = has_bias ? static_cast<const __nv_bfloat16*>(resolve_cref(tbl, op.in[2])) : nullptr;
  void* out = resolve_ref(tbl, op.out[0]);
  uint8_t* out_sf = static_cast<uint8_t*>(resolve_ref(tbl, op.out[1]));
  if (!in0 || !out || M <= 0 || N <= 0) return;

  auto eval_elem = [&](int r, int c) -> float {
    float g = 0.0f;
    if (is_glu) {
      float u = 0.0f;
      if (in1 != nullptr) {
        g = __bfloat162float(__ldg(&in0[static_cast<int64_t>(r) * N + c]));
        u = __bfloat162float(__ldg(&in1[static_cast<int64_t>(r) * N + c]));
      } else if (interleaved) {
        g = __bfloat162float(__ldg(&in0[static_cast<int64_t>(r) * in_stride + 2 * c]));
        u = __bfloat162float(__ldg(&in0[static_cast<int64_t>(r) * in_stride + 2 * c + 1]));
      } else {
        g = __bfloat162float(__ldg(&in0[static_cast<int64_t>(r) * in_stride + c]));
        u = __bfloat162float(__ldg(&in0[static_cast<int64_t>(r) * in_stride + up_off + c]));
      }
      if (bias != nullptr) {
        g += __bfloat162float(__ldg(&bias[c]));
        u += __bfloat162float(__ldg(&bias[up_off + c]));
      }
      return apply_glu_fn(g, act_kind) * u;
    } else {
      g = __bfloat162float(__ldg(&in0[static_cast<int64_t>(r) * in_stride + c]));
      if (bias != nullptr) g += __bfloat162float(__ldg(&bias[c]));
      return apply_glu_fn(g, act_kind);
    }
  };

  if (quant_mode == 0) {
    auto* dst = static_cast<__nv_bfloat16*>(out);
    const int64_t total = static_cast<int64_t>(M) * N;
    const int64_t gtid = static_cast<int64_t>(cta) * 128 + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(num_ctas) * 128;
    for (int64_t i = gtid; i < total; i += stride) {
      const int r = static_cast<int>(i / N);
      const int c = static_cast<int>(i % N);
      dst[i] = __float2bfloat16_rn(eval_elem(r, c));
    }
  } else if (quant_mode == LASER_PRECISION_MXFP8 && out_sf != nullptr) {
    const int num_k_blks = N >> 5;
    const int num_k_tiles = (num_k_blks + 3) >> 2;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_blks = static_cast<int64_t>(M) * num_k_blks;
    const int64_t gwarp = static_cast<int64_t>(cta) * 4 + warp;
    const int64_t wstride = static_cast<int64_t>(num_ctas) * 4;
    auto* q_out = static_cast<uint8_t*>(out);
    for (int64_t b = gwarp; b < total_blks; b += wstride) {
      const int r = static_cast<int>(b / num_k_blks);
      const int kb = static_cast<int>(b % num_k_blks);
      const int c = (kb << 5) + lane;
      const float v = eval_elem(r, c);
      float amax = fabsf(v);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      const uint8_t e8 = float_to_e8m0_ceil(amax);
      const __nv_fp8_e4m3 qv(v / decode_e8m0(e8));
      q_out[static_cast<int64_t>(r) * N + c] = *reinterpret_cast<const uint8_t*>(&qv);
      if (lane == 0) {
        if (sf_layout == LASER_SF_LINEAR) out_sf[b] = e8;
        else out_sf[((static_cast<int64_t>(r) >> 7) * num_k_tiles + (kb >> 2)) * 512 +
                    ((r & 31) * 16 + ((r >> 5) & 3) * 4 + (kb & 3))] = e8;
      }
    }
  } else if (quant_mode == LASER_PRECISION_NVFP4 && out_sf != nullptr) {
    const int num_k_blks = N >> 4;
    const int num_k_tiles = (num_k_blks + 3) >> 2;
    const float inv_gs = (op.f0 > 0.0f) ? (1.0f / op.f0) : 1.0f;
    const int64_t total_blks = static_cast<int64_t>(M) * num_k_blks;
    const int64_t gtid = static_cast<int64_t>(cta) * 128 + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(num_ctas) * 128;
    auto* q_out = static_cast<uint8_t*>(out);
    for (int64_t b = gtid; b < total_blks; b += stride) {
      const int r = static_cast<int>(b / num_k_blks);
      const int kb = static_cast<int>(b % num_k_blks);
      float vals[16];
      float amax = 0.0f;
      for (int i = 0; i < 16; ++i) {
        vals[i] = eval_elem(r, (kb << 4) + i) * inv_gs;
        amax = fmaxf(amax, fabsf(vals[i]));
      }
      const uint8_t sf = float_to_ue4m3_ceil(amax);
      const float inv_s = 1.0f / decode_ue4m3(sf);
      for (int i = 0; i < 8; ++i) {
        q_out[static_cast<int64_t>(r) * (N >> 1) + (kb << 3) + i] =
            static_cast<uint8_t>(quant_e2m1_nibble(vals[2 * i] * inv_s) |
                                 (quant_e2m1_nibble(vals[2 * i + 1] * inv_s) << 4));
      }
      if (sf_layout == LASER_SF_LINEAR) out_sf[b] = sf;
      else out_sf[((static_cast<int64_t>(r) >> 7) * num_k_tiles + (kb >> 2)) * 512 +
                  ((r & 31) * 16 + ((r >> 5) & 3) * 4 + (kb & 3))] = sf;
    }
  }
}

__device__ void exec_elem_or_slice(
    const ActionOpDesc& op, const ActionPtrTable& tbl, int cta, int num_ctas) {
  const int M = static_cast<int>(op.d0);
  const int K = static_cast<int>(op.d1);
  const int sub_op = static_cast<int>(op.d2);
  const int bcast = static_cast<int>(op.d3);
  const int s0 = (op.aux[0] > 0) ? static_cast<int>(op.aux[0]) : K;
  const int s1 = (op.aux[1] > 0) ? static_cast<int>(op.aux[1]) : K;
  const int s_out = (op.aux[2] > 0) ? static_cast<int>(op.aux[2]) : K;
  const int dtype_in = static_cast<int>(op.aux[3]);

  const void* x_ptr = resolve_cref(tbl, op.in[0]);
  const void* y_ptr = resolve_cref(tbl, op.in[1]);
  void* z_ptr = resolve_ref(tbl, op.out[0]);
  if (!x_ptr || !z_ptr || M <= 0 || K <= 0) return;

  const int64_t total = static_cast<int64_t>(M) * K;
  const int64_t gtid = static_cast<int64_t>(cta) * 128 + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(num_ctas) * 128;

  for (int64_t i = gtid; i < total; i += stride) {
    const int r = static_cast<int>(i / K);
    const int c = static_cast<int>(i % K);
    const int64_t off0 = static_cast<int64_t>(r) * s0 + c;
    const int64_t off_z = static_cast<int64_t>(r) * s_out + c;

    if (sub_op == LASER_ACT_SUB_BF16_TO_F32) {
      static_cast<float*>(z_ptr)[off_z] = __bfloat162float(__ldg(&static_cast<const __nv_bfloat16*>(x_ptr)[off0]));
      continue;
    }
    if (sub_op == LASER_ACT_SUB_F32_TO_BF16) {
      static_cast<__nv_bfloat16*>(z_ptr)[off_z] = __float2bfloat16_rn(__ldg(&static_cast<const float*>(x_ptr)[off0]));
      continue;
    }

    const float xv = (dtype_in == LASER_DTYPE_FP32)
                         ? __ldg(&static_cast<const float*>(x_ptr)[off0])
                         : __bfloat162float(__ldg(&static_cast<const __nv_bfloat16*>(x_ptr)[off0]));
    float out_v = xv;
    if (sub_op == LASER_ACT_SUB_AFFINE) {
      out_v = xv * op.f0 + op.f1;
    } else if (sub_op != LASER_ACT_SUB_COPY && y_ptr != nullptr) {
      const int yr = (bcast == 1) ? 0 : r;
      const int yc = (bcast == 2) ? 0 : c;
      const int64_t off1 = static_cast<int64_t>(yr) * s1 + yc;
      const float yv = (dtype_in == LASER_DTYPE_FP32)
                           ? __ldg(&static_cast<const float*>(y_ptr)[off1])
                           : __bfloat162float(__ldg(&static_cast<const __nv_bfloat16*>(y_ptr)[off1]));
      if (sub_op == LASER_ACT_SUB_AXPBY) out_v = op.f0 * xv + op.f1 * yv;
      else if (sub_op == LASER_ACT_SUB_MUL) out_v = xv * yv;
      else if (sub_op == LASER_ACT_SUB_ADD) out_v = xv + yv;
    }
    if (dtype_in == LASER_DTYPE_FP32) static_cast<float*>(z_ptr)[off_z] = out_v;
    else static_cast<__nv_bfloat16*>(z_ptr)[off_z] = __float2bfloat16_rn(out_v);
  }
}

__device__ void exec_gather_step(
    const ActionOpDesc& op, const ActionPtrTable& tbl, int cta, int num_ctas) {
  const int64_t count = static_cast<int64_t>(op.d0);
  int64_t step_idx = static_cast<int64_t>(op.d1);
  const int64_t step_stride = (op.d2 > 0) ? static_cast<int64_t>(op.d2) : count;
  const int elem_bytes = (op.d3 == 4u) ? 4 : 2;
  const void* tbl_ptr = resolve_cref(tbl, op.in[0]);
  const void* idx_ptr = resolve_cref(tbl, op.in[1]);
  void* out_ptr = resolve_ref(tbl, op.out[0]);
  if (!tbl_ptr || !out_ptr || count <= 0) return;

  if (idx_ptr != nullptr) {
    step_idx = ((op.flags & 1u) != 0u) ? static_cast<int64_t>(__ldg(static_cast<const int64_t*>(idx_ptr)))
                                       : static_cast<int64_t>(__ldg(static_cast<const int32_t*>(idx_ptr)));
  }
  if (op.aux[0] > 0 && step_idx >= static_cast<int64_t>(op.aux[0])) {
    step_idx = static_cast<int64_t>(op.aux[0]) - 1;
  }
  if (step_idx < 0) step_idx = 0;

  const int64_t gtid = static_cast<int64_t>(cta) * 128 + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(num_ctas) * 128;
  const int64_t base_off = step_idx * step_stride;
  if (elem_bytes == 4) {
    const auto* src = static_cast<const uint32_t*>(tbl_ptr) + base_off;
    auto* dst = static_cast<uint32_t*>(out_ptr);
    for (int64_t i = gtid; i < count; i += stride) dst[i] = __ldg(&src[i]);
  } else {
    const auto* src = static_cast<const uint16_t*>(tbl_ptr) + base_off;
    auto* dst = static_cast<uint16_t*>(out_ptr);
    for (int64_t i = gtid; i < count; i += stride) dst[i] = __ldg(&src[i]);
  }
}

__global__ void __launch_bounds__(128) action_loop_persistent_kernel(
    const ActionOpDesc* __restrict__ ops,
    uint32_t num_ops,
    ActionPtrTable tbl) {
  pdl_wait();

  const int cta = blockIdx.x;
  const int num_ctas = gridDim.x;
  uint8_t* scratch = reinterpret_cast<uint8_t*>(tbl.ptrs[LASER_ACTION_SLOT_SCRATCH]);
  uint32_t* barrier_cnt = reinterpret_cast<uint32_t*>(scratch);
  uint32_t* barrier_sense = reinterpret_cast<uint32_t*>(scratch + 128);
  float* partials = reinterpret_cast<float*>(scratch + 256);
  const size_t max_partial_floats =
      (tbl.scratch_bytes > 256ULL) ? ((tbl.scratch_bytes - 256ULL) / sizeof(float)) : 0ULL;

  __shared__ __align__(16) ActionLoopSmem smem;
  uint32_t local_sense = 0u;

  for (uint32_t pc = 0; pc < num_ops; ++pc) {
    const ActionOpDesc op = ops[pc];
    switch (op.opcode) {
      case LASER_ACT_OP_NORM_ADA:
        exec_norm_ada(op, tbl, smem, cta, num_ctas);
        break;
      case LASER_ACT_OP_GEMM_SKINNY:
        exec_gemm_skinny(op, tbl, smem, partials, max_partial_floats,
                         barrier_cnt, barrier_sense, local_sense, cta, num_ctas);
        break;
      case LASER_ACT_OP_QKV_ROPE_SPLIT:
        exec_qkv_rope_split(op, tbl, cta, num_ctas);
        break;
      case LASER_ACT_OP_ATTN_SPLITKV:
        exec_attn_splitkv(op, tbl, smem, partials, max_partial_floats,
                          barrier_cnt, barrier_sense, local_sense, cta, num_ctas);
        break;
      case LASER_ACT_OP_ACT_GLU:
        exec_act_glu(op, tbl, cta, num_ctas);
        break;
      case LASER_ACT_OP_ELEM_OR_SLICE:
        exec_elem_or_slice(op, tbl, cta, num_ctas);
        break;
      case LASER_ACT_OP_GATHER_STEP:
        exec_gather_step(op, tbl, cta, num_ctas);
        break;
      default:
        break;
    }
    grid_barrier(barrier_cnt, barrier_sense, static_cast<uint32_t>(num_ctas), local_sense);
  }

  // Ensure barrier sense returns to 0 for next CUDA Graph replay without cudaMemset
  if (local_sense != 0u) {
    grid_barrier(barrier_cnt, barrier_sense, static_cast<uint32_t>(num_ctas), local_sense);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    pdl_trigger();
  }
}

}  // namespace action_loop_detail

cudaError_t launch_laser_action_loop_sm120(
    const ActionOpDesc* ops_dev,
    uint32_t num_ops,
    const ActionPtrTable& ptr_table,
    const KernelShapeMeta& meta,
    cudaStream_t stream) {
  if (ops_dev == nullptr || num_ops == 0u) {
    return cudaErrorInvalidValue;
  }
  int dev = 0;
  cudaGetDevice(&dev);
  dev = resolve_device_id(dev);
  const int sm_count = cached_sm_count(dev);

  ActionPtrTable tbl = ptr_table;
  if (tbl.ptrs[LASER_ACTION_SLOT_BYTECODE] == 0ULL) {
    tbl.ptrs[LASER_ACTION_SLOT_BYTECODE] = reinterpret_cast<uint64_t>(ops_dev);
  }
  if (tbl.ptrs[LASER_ACTION_SLOT_SCRATCH] == 0ULL) {
    void* scratch_ptr = nullptr;
    size_t scratch_bytes = 0;
    {
      std::lock_guard<std::mutex> lock(g_mega_mu);
      scratch_ptr = g_dev_state[dev].scratch_ptr;
      scratch_bytes = g_dev_state[dev].scratch_bytes;
    }
    if (scratch_ptr == nullptr) {
      cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
          cap_status == cudaStreamCaptureStatusNone) {
        init_action_megakernel_scratch(dev);
        std::lock_guard<std::mutex> lock(g_mega_mu);
        scratch_ptr = g_dev_state[dev].scratch_ptr;
        scratch_bytes = g_dev_state[dev].scratch_bytes;
      }
    }
    if (scratch_ptr == nullptr || scratch_bytes < 512ULL) {
      return cudaErrorMemoryAllocation;
    }
    tbl.ptrs[LASER_ACTION_SLOT_SCRATCH] = reinterpret_cast<uint64_t>(scratch_ptr);
    tbl.scratch_bytes = scratch_bytes;
  } else if (tbl.scratch_bytes < 512ULL) {
    tbl.scratch_bytes = 512ULL;
  }

  constexpr int kThreads = 128;
  int max_active_blocks = 1;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &max_active_blocks, action_loop_detail::action_loop_persistent_kernel, kThreads, 0) != cudaSuccess ||
      max_active_blocks <= 0) {
    max_active_blocks = 1;
  }
  const int resident_cap = std::max(1, sm_count * max_active_blocks);
  const int target_ctas = std::min(resident_cap, std::max(sm_count, sm_count * 2));

  return launch_with_pdl(
      action_loop_detail::action_loop_persistent_kernel,
      dim3(static_cast<unsigned>(target_ctas)),
      dim3(kThreads),
      0,
      stream,
      meta.use_pdl,
      ops_dev,
      num_ops,
      tbl);
}

// ============================================================================
// Generalized Cooperative Multi-Step Persistent Action Decoder (SM120a)
// ============================================================================
namespace coop_action_detail {

constexpr int kThreads = 256;
constexpr int kMaxLayers = 64;
constexpr int kMaxSplitsKv = 12;
constexpr int kKch = 64;
constexpr int kDownSplits = 4;
constexpr size_t kSmemBytes = 49152;
constexpr uint32_t kSpinLimit = 1u << 21;

enum CoopCounter {
  C_ROWS = 0, C_QKV, C_SPLIT, C_COMBINE, C_O, C_GU, C_DOWN, C_EXIT, C_COUNT
};
constexpr int kCStride = 1024;  // 4 KiB per counter

struct CoopLayerDev {
  const uint8_t* w_qkv; const uint8_t* sf_qkv;
  const uint8_t* w_o; const uint8_t* sf_o;
  const uint8_t* w_gu; const uint8_t* sf_gu;
  const uint8_t* w_down; const uint8_t* sf_down;
  const __nv_bfloat16* norm1_w; const __nv_bfloat16* norm2_w;
  const __nv_bfloat16* b_qkv; const __nv_bfloat16* b_o;
  const __nv_bfloat16* b_gu; const __nv_bfloat16* b_down;
  __nv_bfloat16* k_write; __nv_bfloat16* v_write;
  const __nv_bfloat16* k_base; const __nv_bfloat16* v_base;
  float alpha_qkv, alpha_o, alpha_gu, alpha_down;
  float inv_gs_qkv, inv_gs_o, inv_gs_gu, inv_gs_down;
};

struct CoopParams {
  uint32_t* cnt;
  uint32_t* err;
  const CoopLayerDev* layers_tbl;
  const uint16_t* remap;
  __nv_bfloat16* noise_or_x;
  __nv_bfloat16* action_out;
  const __nv_bfloat16* w_in; const __nv_bfloat16* b_in;
  const __nv_bfloat16* w_out; const __nv_bfloat16* b_out;
  const __nv_bfloat16* final_norm_w;
  const __nv_bfloat16* rope;
  const __nv_bfloat16* style_attn;
  const __nv_bfloat16* style_ffn;
  const __nv_bfloat16* style_final;
  const int32_t* seqused;
  uint8_t* act;       // [M, act_rs]
  uint8_t* act_sf;    // [M, sf_rs]
  uint8_t* act_large; // [M, al_rs]
  uint8_t* act_sf_large;
  uint8_t* act_o;     // [M, ao_rs]
  uint8_t* act_o_sf;
  float* o_part;      // [2, M, D]
  float* down_part;   // [kDownSplits, M, D]
  __nv_bfloat16* Q;   // [M, Hq, Dh]
  float* attn_scratch;
  int M, steps, layers, D, H_ffn, Hq, Hkv, Dh, in_dim, out_dim, kv_len, prefix_len;
  int act_kind, precision_mode, act_is_bf16, sf_layout, ada_add_one, ada_broadcast, rope_interleaved, is_euler, splits_kv;
  uint32_t act_rs, sf_rs, al_rs, sl_rs, ao_rs, so_rs;
  int e_rows, e_q, e_gu, e_o, e_down, e_split, grid;
  int nq_tiles, ngu_tiles, no_tiles, nd_tiles, ncomb_tiles;
  float dt, attn_scale, eps;
};

__device__ __forceinline__ void coop_red_add(uint32_t* p, uint32_t v) {
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t coop_ld_poll(const void* p) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.L1::no_allocate.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 coop_ldg_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

__device__ __forceinline__ uint2 coop_ldg_u2(const void* p) {
  uint2 v;
  asm volatile("ld.global.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n"
               : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t coop_ldg_u32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.L1::no_allocate.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t* coop_cnt(const CoopParams& p, int c) {
  return p.cnt + c * kCStride;
}

__device__ __forceinline__ void coop_wait_ge(
    const CoopParams& p, int c, uint32_t target, int tid, uint32_t& limit) {
  if (tid == 0) {
    const uint32_t* cnt = coop_cnt(p, c);
    uint32_t spins = 0;
    for (;;) {
      if (coop_ld_poll(cnt) >= target) {
        [[maybe_unused]] uint32_t v;
        asm volatile("ld.global.acquire.gpu.u32 %0, [%1];\n" : "=r"(v) : "l"(cnt) : "memory");
        break;
      }
      if (++spins > limit) {
        if (limit != 0u) {
          limit = 0u;
          coop_red_add(p.err, 1u);
        }
        break;
      }
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void coop_done(const CoopParams& p, int c, int tid) {
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    coop_red_add(coop_cnt(p, c), 1u);
  }
}

__device__ __forceinline__ uint8_t coop_ue4m3_ceil(float v) {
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
}

__device__ __forceinline__ float coop_ue4m3_val(uint8_t v) {
  const int e = (v >> 3) & 0xF, m = v & 0x7;
  return (e == 0) ? ldexpf(static_cast<float>(m) * 0.125f, -6)
                  : ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
}

__device__ __forceinline__ uint8_t coop_e2m1(float v) {
  const float a = fabsf(v);
  const uint8_t s = (v < 0.0f) ? 0x8u : 0x0u;
  const uint8_t m = static_cast<uint8_t>((a >= 0.25f) + (a >= 0.75f) + (a >= 1.25f) +
                                         (a >= 1.75f) + (a >= 2.5f) + (a >= 3.5f) + (a >= 5.0f));
  return s | m;
}

__device__ __forceinline__ uint8_t coop_e8m0_ceil(float amax) {
  if (amax <= 0.0f) return 127u;
  float t = amax / 448.0f;
  if (t < 1.17549435e-38f) t = 1.17549435e-38f;
  const uint32_t bits = __float_as_uint(t);
  uint32_t exp_b = (bits >> 23) & 0xFFu;
  if ((bits & 0x7FFFFFu) != 0u && exp_b < 254u) ++exp_b;
  if (exp_b > 254u) exp_b = 254u;
  return static_cast<uint8_t>(exp_b);
}

__device__ __forceinline__ float coop_e8m0_val(uint8_t s) {
  return (s == 255) ? 0.0f : exp2f(static_cast<float>(static_cast<int>(s) - 127));
}

__device__ __forceinline__ int64_t coop_sf_off(int64_t row, int64_t kb, int64_t num_kb, int sf_layout) {
  if (sf_layout == LASER_SF_SWIZZLED_128X4) {
    const int64_t nkt = (num_kb + 3) >> 2;
    return ((row >> 7) * nkt + (kb >> 2)) * 512 +
           ((row & 31) * 16 + (((row >> 5) & 3) * 4) + (kb & 3));
  }
  return row * num_kb + kb;
}

__device__ __forceinline__ void coop_quantize_row(
    const float* x_vals, uint8_t* dst, uint8_t* dst_sf,
    int row, int dim, float inv_gs, int prec, int sf_layout, int tid) {
  if (prec == LASER_PRECISION_NVFP4) {
    // Each thread holds 4 elements -> 16 threads? No: 4 elems/tid, 4 tids = 16-elem block!
    const int lane4 = tid & 3;
    const int blk = tid >> 2;
    const int num_kb = dim >> 4;
    for (int base_t = 0; base_t < (dim >> 2); base_t += blockDim.x) {
      const int idx = base_t + tid;
      if (idx < (dim >> 2)) {
        const float v0 = x_vals[idx * 4 + 0] * inv_gs;
        const float v1 = x_vals[idx * 4 + 1] * inv_gs;
        const float v2 = x_vals[idx * 4 + 2] * inv_gs;
        const float v3 = x_vals[idx * 4 + 3] * inv_gs;
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const uint8_t sc = coop_ue4m3_ceil(amax * (1.0f / 6.0f));
        const float d = coop_ue4m3_val(sc);
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const uint8_t b0 = coop_e2m1(v0 * inv) | (coop_e2m1(v1 * inv) << 4);
        const uint8_t b1 = coop_e2m1(v2 * inv) | (coop_e2m1(v3 * inv) << 4);
        dst[idx * 2 + 0] = b0;
        dst[idx * 2 + 1] = b1;
        if ((idx & 3) == 0 && dst_sf != nullptr) {
          dst_sf[idx >> 2] = sc;
        }
      }
    }
    (void)lane4; (void)blk; (void)num_kb; (void)row; (void)sf_layout;
  } else if (prec == LASER_PRECISION_MXFP8) {
    for (int col = tid; col < dim; col += blockDim.x) {
      const float v = x_vals[col];
      float amax = fabsf(v);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
      const uint8_t sc = coop_e8m0_ceil(amax);
      const float inv = 1.0f / coop_e8m0_val(sc);
      reinterpret_cast<__nv_fp8_e4m3*>(dst)[col] = __nv_fp8_e4m3(fminf(fmaxf(v * inv, -448.0f), 448.0f));
      if ((col & 31) == 0 && dst_sf != nullptr) {
        dst_sf[col >> 5] = sc;
      }
    }
  } else {
    for (int col = tid; col < dim; col += blockDim.x) {
      reinterpret_cast<__nv_bfloat16*>(dst)[col] = __float2bfloat16_rn(x_vals[col]);
    }
  }
}

__device__ __forceinline__ float coop_decode_e2m1(uint8_t nib) {
  const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float v = lut[nib & 7u];
  return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ uint8_t ldg_u8_ro(
    const uint8_t* sf, int row, int kb, int num_kb, int sf_layout) {
  if (sf == nullptr) return 127u;
  return *reinterpret_cast<const uint8_t*>(sf + coop_sf_off(row, kb, num_kb, sf_layout));
}

__device__ __forceinline__ void coop_load_act_row_f32_ksub(
    const CoopParams& p, const uint8_t* a_row_base, const uint8_t* sf_row_base,
    int k_start, int k_sub, int act_prec, float* s_act, int tid) {
  const int prec = act_prec;
  if (prec == LASER_PRECISION_NVFP4) {
    const int i0 = k_start >> 1;
    const int n_bytes = k_sub >> 1;
    for (int i = tid; i < n_bytes; i += blockDim.x) {
      const uint8_t byte = a_row_base[i0 + i];
      const uint8_t sc_b = sf_row_base[(k_start + 2 * i) >> 4];
      const float sc = coop_ue4m3_val(sc_b);
      s_act[2 * i + 0] = coop_decode_e2m1(byte & 0xFu) * sc;
      s_act[2 * i + 1] = coop_decode_e2m1(byte >> 4) * sc;
    }
  } else if (prec == LASER_PRECISION_MXFP8) {
    for (int col = tid; col < k_sub; col += blockDim.x) {
      const __nv_fp8_e4m3 qv = reinterpret_cast<const __nv_fp8_e4m3*>(a_row_base)[k_start + col];
      const uint8_t sc_b = sf_row_base[(k_start + col) >> 5];
      s_act[col] = static_cast<float>(qv) * coop_e8m0_val(sc_b);
    }
  } else {
    const __nv_bfloat16* bf = reinterpret_cast<const __nv_bfloat16*>(a_row_base) + k_start;
    for (int col = tid; col < k_sub; col += blockDim.x) {
      s_act[col] = __bfloat162float(bf[col]);
    }
  }
}

__device__ __forceinline__ void coop_load_act_row_f32(
    const CoopParams& p, const uint8_t* a_row, const uint8_t* sf_row, int /*row*/, int K,
    int act_prec, float* s_act, int tid) {
  coop_load_act_row_f32_ksub(p, a_row, sf_row, 0, K, act_prec, s_act, tid);
}

__device__ __forceinline__ float coop_gemm_elem_col_dot_ksub(
    const float* s_act, const uint8_t* W, const uint8_t* SFB,
    int col, int k_start, int k_sub, int k_total,
    int prec, int sf_layout, int warp, int lane) {
  float acc = 0.0f;
  if (prec == LASER_PRECISION_NVFP4) {
    const uint8_t* wr = W + static_cast<size_t>(col) * (k_total >> 1) + (k_start >> 1);
    const int num_kb = k_total >> 4;
    const int kb0 = k_start >> 4;
    const int kb_sub = k_sub >> 4;
    for (int kb = lane; kb < kb_sub; kb += 32) {
      const uint2 w8 = coop_ldg_u2(wr + kb * 8);
      const float sc = coop_ue4m3_val(SFB ? SFB[coop_sf_off(col, kb0 + kb, num_kb, sf_layout)] : 0x38u);
      const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&w8);
      float sub = 0.0f;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float a0 = s_act[kb * 16 + 2 * q + 0];
        const float a1 = s_act[kb * 16 + 2 * q + 1];
        const float w0 = coop_decode_e2m1(bytes[q] & 0xFu);
        const float w1 = coop_decode_e2m1(bytes[q] >> 4);
        sub = fmaf(a0, w0, fmaf(a1, w1, sub));
      }
      acc = fmaf(sub, sc, acc);
    }
  } else if (prec == LASER_PRECISION_MXFP8) {
    const uint8_t* wr = W + static_cast<size_t>(col) * k_total + k_start;
    const int num_kb = k_total >> 5;
    const int kb0 = k_start >> 5;
    const int kb_sub = k_sub >> 5;
    for (int kb = lane; kb < kb_sub; kb += 32) {
      const uint4 w0 = coop_ldg_u4(wr + kb * 32);
      const uint4 w1 = coop_ldg_u4(wr + kb * 32 + 16);
      const float sc = coop_e8m0_val(SFB ? SFB[coop_sf_off(col, kb0 + kb, num_kb, sf_layout)] : 127u);
      const uint8_t* b0 = reinterpret_cast<const uint8_t*>(&w0);
      const uint8_t* b1 = reinterpret_cast<const uint8_t*>(&w1);
      float sub = 0.0f;
#pragma unroll
      for (int q = 0; q < 16; ++q) {
        const float fp0 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&b0[q]));
        const float fp1 = static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&b1[q]));
        sub = fmaf(s_act[kb * 32 + q], fp0, fmaf(s_act[kb * 32 + 16 + q], fp1, sub));
      }
      acc = fmaf(sub, sc, acc);
    }
  } else {
    const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(W) + static_cast<size_t>(col) * k_total + k_start;
    for (int k8 = lane; k8 < (k_sub >> 3); k8 += 32) {
      const uint4 wv = coop_ldg_u4(wr + k8 * 8);
      const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 f = __bfloat1622float2(p2[q]);
        acc = fmaf(s_act[k8 * 8 + 2 * q], f.x, fmaf(s_act[k8 * 8 + 2 * q + 1], f.y, acc));
      }
    }
  }
  (void)warp;
  return warp_reduce_sum(acc);
}

__device__ __forceinline__ float coop_gemm_elem_col_dot(
    const float* s_act, const uint8_t* W, const uint8_t* SFB, int col, int K,
    int prec, int sf_layout, int warp, int lane) {
  return coop_gemm_elem_col_dot_ksub(s_act, W, SFB, col, 0, K, K, prec, sf_layout, warp, lane);
}

__device__ void pool_rows(const CoopParams& p, int row, uint8_t* smem_raw) {
  uint32_t limit = kSpinLimit;
  const int tid = threadIdx.x;
  const int D = p.D;
  float* s_x = reinterpret_cast<float*>(smem_raw);
  float* s_gate = s_x + D;
  float* s_norm = s_gate + D;
  float* s_warp = s_norm + max(D, 256);
  float* s_state = s_warp + 32;

  const int total_ops = p.steps * p.layers;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (p.noise_or_x != nullptr) {
    const __nv_bfloat16* x0_row = p.noise_or_x + static_cast<size_t>(row) * p.in_dim;
    for (int col = tid; col < p.in_dim; col += kThreads) {
      s_state[col] = __bfloat162float(x0_row[col]);
    }
    __syncthreads();
  }

  for (int step = 0; step < p.steps; ++step) {
    // 1) Initial step input projection / load from persistent x_state
    if (p.w_in != nullptr) {
      for (int col = tid; col < D; col += kThreads) {
        float sum = (p.b_in != nullptr) ? __bfloat162float(p.b_in[col]) : 0.0f;
        const __nv_bfloat16* wrow = p.w_in + static_cast<size_t>(col) * p.in_dim;
        for (int k = 0; k < p.in_dim; ++k) {
          sum = fmaf(s_state[k], __bfloat162float(wrow[k]), sum);
        }
        s_x[col] = sum;
      }
    } else {
      for (int col = tid; col < D; col += kThreads) {
        s_x[col] = s_state[col];
      }
    }
    __syncthreads();

    for (int l = 0; l < p.layers; ++l) {
      const int op_idx = step * p.layers + l;
      const CoopLayerDev& L = p.layers_tbl[l];

      // Norm 1 (+ optional Ada scale/shift/gate)
      float sq = 0.0f;
      for (int col = tid; col < D; col += kThreads) {
        const float xv = s_x[col];
        sq = fmaf(xv, xv, sq);
      }
      sq = warp_reduce_sum(sq);
      if (lane == 0) s_warp[warp] = sq;
      __syncthreads();
      float tot_sq = 0.0f;
      if (warp == 0 && lane < 8) tot_sq = s_warp[lane];
      for (int o = 4; o > 0; o >>= 1) tot_sq += __shfl_xor_sync(0xffffffffu, tot_sq, o);
      if (warp == 0 && lane == 0) s_warp[0] = rsqrtf(tot_sq / static_cast<float>(D) + p.eps);
      __syncthreads();
      const float inv_rms1 = s_warp[0];

      const size_t st_idx1 = (p.ada_broadcast == 2)
                                 ? static_cast<size_t>(step)
                                 : ((p.ada_broadcast == 1)
                                        ? static_cast<size_t>(op_idx)
                                        : (static_cast<size_t>(op_idx) * p.M + row));
      const __nv_bfloat16* st1 = (p.style_attn != nullptr)
          ? (p.style_attn + st_idx1 * (3 * D))
          : nullptr;
      for (int col = tid; col < D; col += kThreads) {
        float y = s_x[col] * inv_rms1 * (L.norm1_w ? __bfloat162float(L.norm1_w[col]) : 1.0f);
        if (st1 != nullptr) {
          const float sc = __bfloat162float(st1[col]);
          y *= (p.ada_add_one ? (1.0f + sc) : sc);
          y += __bfloat162float(st1[D + col]);
          s_gate[col] = __bfloat162float(st1[2 * D + col]);
        } else {
          s_gate[col] = 1.0f;
        }
        s_norm[col] = y;
      }
      __syncthreads();
      coop_quantize_row(
          s_norm, p.act + static_cast<size_t>(row) * p.act_rs,
          p.act_sf + static_cast<size_t>(row) * p.sf_rs,
          row, D, L.inv_gs_qkv,
          p.act_is_bf16 ? LASER_PRECISION_BF16 : p.precision_mode, p.sf_layout, tid);
      coop_done(p, C_ROWS, tid);

      // Wait for O-projection
      const uint32_t o_target = static_cast<uint32_t>((op_idx + 1) * p.no_tiles);
      coop_wait_ge(p, C_O, o_target, tid, limit);
      for (int col = tid; col < D; col += kThreads) {
        const float o_val = p.o_part[static_cast<size_t>(row) * D + col] +
                            p.o_part[static_cast<size_t>(p.M + row) * D + col];
        s_x[col] += o_val * s_gate[col];
      }
      __syncthreads();

      // Norm 2 (+ optional Ada scale/shift/gate)
      float sq2 = 0.0f;
      for (int col = tid; col < D; col += kThreads) {
        const float xv = s_x[col];
        sq2 = fmaf(xv, xv, sq2);
      }
      sq2 = warp_reduce_sum(sq2);
      if (lane == 0) s_warp[warp] = sq2;
      __syncthreads();
      float tot_sq2 = 0.0f;
      if (warp == 0 && lane < 8) tot_sq2 = s_warp[lane];
      for (int o = 4; o > 0; o >>= 1) tot_sq2 += __shfl_xor_sync(0xffffffffu, tot_sq2, o);
      if (warp == 0 && lane == 0) s_warp[0] = rsqrtf(tot_sq2 / static_cast<float>(D) + p.eps);
      __syncthreads();
      const float inv_rms2 = s_warp[0];

      const size_t st_idx2 = (p.ada_broadcast == 2)
                                 ? static_cast<size_t>(step)
                                 : ((p.ada_broadcast == 1)
                                        ? static_cast<size_t>(op_idx)
                                        : (static_cast<size_t>(op_idx) * p.M + row));
      const __nv_bfloat16* st2 = (p.style_ffn != nullptr)
          ? (p.style_ffn + st_idx2 * (3 * D))
          : nullptr;
      for (int col = tid; col < D; col += kThreads) {
        float y = s_x[col] * inv_rms2 * (L.norm2_w ? __bfloat162float(L.norm2_w[col]) : 1.0f);
        if (st2 != nullptr) {
          const float sc = __bfloat162float(st2[col]);
          y *= (p.ada_add_one ? (1.0f + sc) : sc);
          y += __bfloat162float(st2[D + col]);
          s_gate[col] = __bfloat162float(st2[2 * D + col]);
        } else {
          s_gate[col] = 1.0f;
        }
        s_norm[col] = y;
      }
      __syncthreads();
      coop_quantize_row(
          s_norm, p.act + static_cast<size_t>(row) * p.act_rs,
          p.act_sf + static_cast<size_t>(row) * p.sf_rs,
          row, D, L.inv_gs_gu,
          p.act_is_bf16 ? LASER_PRECISION_BF16 : p.precision_mode, p.sf_layout, tid);
      coop_done(p, C_ROWS, tid);

      // Wait for Down-projection
      const uint32_t d_target = static_cast<uint32_t>((op_idx + 1) * p.nd_tiles * kDownSplits);
      coop_wait_ge(p, C_DOWN, d_target, tid, limit);
      for (int col = tid; col < D; col += kThreads) {
        float ds = 0.0f;
        for (int sp = 0; sp < kDownSplits; ++sp) {
          ds += p.down_part[(static_cast<size_t>(sp) * p.M + row) * D + col];
        }
        s_x[col] += ds * s_gate[col];
      }
      __syncthreads();
    }

    // Final norm + out projection / Euler step
    float sqf = 0.0f;
    for (int col = tid; col < D; col += kThreads) sqf = fmaf(s_x[col], s_x[col], sqf);
    sqf = warp_reduce_sum(sqf);
    if (lane == 0) s_warp[warp] = sqf;
    __syncthreads();
    float tot_sqf = 0.0f;
    if (warp == 0 && lane < 8) tot_sqf = s_warp[lane];
    for (int o = 4; o > 0; o >>= 1) tot_sqf += __shfl_xor_sync(0xffffffffu, tot_sqf, o);
    if (warp == 0 && lane == 0) s_warp[0] = rsqrtf(tot_sqf / static_cast<float>(D) + p.eps);
    __syncthreads();
    const float inv_rmsf = s_warp[0];

    const size_t st_idxf = (p.ada_broadcast != 0)
                               ? static_cast<size_t>(step)
                               : (static_cast<size_t>(step) * p.M + row);
    const __nv_bfloat16* stf = (p.style_final != nullptr)
        ? (p.style_final + st_idxf * (2 * D))
        : nullptr;
    for (int col = tid; col < D; col += kThreads) {
      float y = s_x[col] * inv_rmsf * (p.final_norm_w ? __bfloat162float(p.final_norm_w[col]) : 1.0f);
      if (stf != nullptr) {
        const float sc = __bfloat162float(stf[col]);
        y *= (p.ada_add_one ? (1.0f + sc) : sc);
        y += __bfloat162float(stf[D + col]);
      }
      s_norm[col] = y;
    }
    __syncthreads();

    if (p.w_out != nullptr) {
      for (int oc = warp; oc < p.out_dim; oc += 8) {
        float acc = 0.0f;
        const __nv_bfloat16* wr = p.w_out + static_cast<size_t>(oc) * D;
        for (int col = lane; col < D; col += 32) {
          acc = fmaf(s_norm[col], __bfloat162float(wr[col]), acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
          float v = acc + (p.b_out ? __bfloat162float(p.b_out[oc]) : 0.0f);
          __nv_bfloat16* dst = p.action_out + static_cast<size_t>(row) * p.out_dim + oc;
          if (p.is_euler) {
            const float x_next = s_state[oc] + p.dt * v;
            if (oc < p.in_dim) {
              s_state[oc] = x_next;
            }
            v = x_next;
          }
          *dst = __float2bfloat16_rn(v);
        }
      }
    } else if (p.action_out != nullptr) {
      for (int col = tid; col < D; col += kThreads) {
        float v = s_norm[col];
        __nv_bfloat16* dst = p.action_out + static_cast<size_t>(row) * D + col;
        if (p.is_euler) {
          const float x_next = s_state[col] + p.dt * v;
          if (col < p.in_dim) {
            s_state[col] = x_next;
          }
          v = x_next;
        }
        *dst = __float2bfloat16_rn(v);
      }
    }
    __syncthreads();
  }
  (void)total_ops;
}

__device__ void pool_qkv(const CoopParams& p, int tile_q, uint8_t* smem_raw) {
  uint32_t limit = kSpinLimit;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float* s_act = reinterpret_cast<float*>(smem_raw);
  const int n_heads_total = p.Hq + 2 * p.Hkv;
  const int half_d = p.Dh >> 1;
  const int act_prec = p.act_is_bf16 ? LASER_PRECISION_BF16 : p.precision_mode;
  const int T = p.steps * p.layers;

  for (int n = 0; n < T; ++n) {
    const CoopLayerDev& L = p.layers_tbl[n % p.layers];
    const uint32_t row_done = static_cast<uint32_t>(p.M * (2 * n + 1));
    coop_wait_ge(p, C_ROWS, row_done, tid, limit);
    const int prefix = min(p.seqused ? p.seqused[0] : p.prefix_len, p.kv_len);
    for (int m = 0; m < p.M; ++m) {
      coop_load_act_row_f32(
          p, p.act + static_cast<size_t>(m) * p.act_rs,
          p.act_sf + static_cast<size_t>(m) * p.sf_rs, m, p.D, act_prec, s_act, tid);
      __syncthreads();
      for (int head_idx = tile_q; head_idx < n_heads_total; head_idx += p.nq_tiles) {
        const int c0 = head_idx * p.Dh;
        for (int d = warp; d < p.Dh; d += 8) {
          const int col = c0 + d;
          float dot = coop_gemm_elem_col_dot(
              s_act, L.w_qkv, L.sf_qkv, col, p.D, p.precision_mode, p.sf_layout, warp, lane);
          if (lane == 0) {
            float y = dot * L.alpha_qkv + (L.b_qkv ? __bfloat162float(L.b_qkv[col]) : 0.0f);
            if (head_idx < p.Hq) {
              p.Q[static_cast<size_t>(m) * p.Hq * p.Dh + col] = __float2bfloat16_rn(y);
            } else if (head_idx < p.Hq + p.Hkv) {
              const int kh = head_idx - p.Hq;
              if (L.k_write) L.k_write[(static_cast<size_t>(prefix + m) * p.Hkv + kh) * p.Dh + d] = __float2bfloat16_rn(y);
            } else {
              const int kh = head_idx - (p.Hq + p.Hkv);
              if (L.v_write) L.v_write[(static_cast<size_t>(prefix + m) * p.Hkv + kh) * p.Dh + d] = __float2bfloat16_rn(y);
            }
          }
        }
        __syncthreads();
        if (p.rope != nullptr && head_idx < (p.Hq + p.Hkv)) {
          __nv_bfloat16* head_ptr = (head_idx < p.Hq)
              ? (p.Q + (static_cast<size_t>(m) * p.Hq + head_idx) * p.Dh)
              : (L.k_write ? (L.k_write + (static_cast<size_t>(prefix + m) * p.Hkv + (head_idx - p.Hq)) * p.Dh) : nullptr);
          if (head_ptr != nullptr) {
            const __nv_bfloat16* rp = p.rope + static_cast<size_t>(m) * p.Dh;
            for (int k = tid; k < half_d; k += kThreads) {
              if (p.rope_interleaved != 0) {
                const float c_v = __bfloat162float(rp[2 * k]);
                const float s_v = __bfloat162float(rp[2 * k + 1]);
                const float x0 = __bfloat162float(head_ptr[2 * k]);
                const float x1 = __bfloat162float(head_ptr[2 * k + 1]);
                head_ptr[2 * k] = __float2bfloat16_rn(x0 * c_v - x1 * s_v);
                head_ptr[2 * k + 1] = __float2bfloat16_rn(x0 * s_v + x1 * c_v);
              } else {
                const float c_v = __bfloat162float(rp[k]);
                const float s_v = __bfloat162float(rp[half_d + k]);
                const float x0 = __bfloat162float(head_ptr[k]);
                const float x1 = __bfloat162float(head_ptr[half_d + k]);
                head_ptr[k] = __float2bfloat16_rn(x0 * c_v - x1 * s_v);
                head_ptr[half_d + k] = __float2bfloat16_rn(x1 * c_v + x0 * s_v);
              }
            }
            __syncthreads();
          }
        }
      }
    }
    coop_done(p, C_QKV, tid);
  }
}

__device__ void pool_split(const CoopParams& p, int idx_sp) {
  uint32_t limit = kSpinLimit;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int sp = idx_sp % p.splits_kv;
  const int kh = idx_sp / p.splits_kv;
  const int T = p.steps * p.layers;
  const int G = p.Hq / p.Hkv;
  const int mr = p.M * G;
  const int part_sz = 2 * mr + mr * p.Dh;
  const int k0 = sp * kKch;

  for (int n = 0; n < T; ++n) {
    const CoopLayerDev& L = p.layers_tbl[n % p.layers];
    coop_wait_ge(p, C_QKV, static_cast<uint32_t>((n + 1) * p.nq_tiles), tid, limit);
    const int valid = min(p.kv_len, (p.seqused ? p.seqused[0] : p.prefix_len) + p.M);
    float* part = p.attn_scratch + (static_cast<size_t>(kh) * p.splits_kv + sp) * part_sz;
    for (int r_idx = warp; r_idx < mr; r_idx += 8) {
      const int m = r_idx / G;
      const int qh = kh * G + (r_idx % G);
      const __nv_bfloat16* qp = p.Q + (static_cast<size_t>(m) * p.Hq + qh) * p.Dh;
      float s_arr[2] = {-1e30f, -1e30f};
      int k_idx[2] = {k0 + lane * 2, k0 + lane * 2 + 1};
      for (int p_i = 0; p_i < 2; ++p_i) {
        if (k_idx[p_i] < valid) {
          const __nv_bfloat16* kp = L.k_base + (static_cast<size_t>(k_idx[p_i]) * p.Hkv + kh) * p.Dh;
          float d_acc = 0.0f;
          for (int d = 0; d < p.Dh; ++d) {
            d_acc = fmaf(__bfloat162float(qp[d]), __bfloat162float(kp[d]), d_acc);
          }
          s_arr[p_i] = d_acc * p.attn_scale;
        }
      }
      float mx = fmaxf(s_arr[0], s_arr[1]);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      const float e0 = (s_arr[0] > -1e29f) ? __expf(s_arr[0] - mx) : 0.0f;
      const float e1 = (s_arr[1] > -1e29f) ? __expf(s_arr[1] - mx) : 0.0f;
      float ls = e0 + e1;
      ls = warp_reduce_sum(ls);
      for (int d = lane; d < p.Dh; d += 32) {
        float ov = 0.0f;
        for (int ki = 0; ki < kKch; ++ki) {
          if (k0 + ki < valid) {
            const float kv_v = __bfloat162float(
                L.v_base[(static_cast<size_t>(k0 + ki) * p.Hkv + kh) * p.Dh + d]);
            const int src_l = ki >> 1;
            const float w_l = __shfl_sync(0xffffffffu, (ki & 1) ? e1 : e0, src_l);
            ov = fmaf(w_l, kv_v, ov);
          }
        }
        part[2 * mr + r_idx * p.Dh + d] = ov;
      }
      if (lane == 0) {
        part[r_idx] = mx;
        part[mr + r_idx] = ls;
      }
    }
    coop_done(p, C_SPLIT, tid);
  }
}

__device__ void pool_combine(const CoopParams& p, int x) {
  uint32_t limit = kSpinLimit;
  const int tid = threadIdx.x, sub = tid >> 7, t7 = tid & 127;
  const int T = p.steps * p.layers;
  const uint32_t round = static_cast<uint32_t>(p.Hkv * p.splits_kv);
  const int G = p.Hq / p.Hkv;
  const int mr = p.M * G;
  const int part_sz = 2 * mr + mr * p.Dh;
  const int total_tiles = p.M * p.Hq;
  const bool quant_o_nvfp4 = (!p.act_is_bf16 && p.precision_mode == LASER_PRECISION_NVFP4);

  for (int n = 0; n < T; ++n) {
    const CoopLayerDev& L = p.layers_tbl[n % p.layers];
    coop_wait_ge(p, C_SPLIT, round * (n + 1), tid, limit);
    for (int iter_base = x * 2; iter_base < total_tiles; iter_base += p.ncomb_tiles * 2) {
      const int tile = iter_base + sub;
      const int m = tile % p.M, qh = tile / p.M;
      if (tile < total_tiles) {
        const int kh = qh / G, r_in_k = m * G + (qh % G);
        const float* base = p.attn_scratch + static_cast<size_t>(kh) * p.splits_kv * part_sz;
        float mx = -1e30f;
        for (int s = 0; s < p.splits_kv; ++s) mx = fmaxf(mx, base[s * part_sz + r_in_k]);
        float l_tot = 0.0f;
        float w_s[kMaxSplitsKv];
        for (int s = 0; s < p.splits_kv; ++s) {
          const float ms = base[s * part_sz + r_in_k];
          const float w = (ms > -1e29f) ? __expf(ms - mx) : 0.0f;
          w_s[s] = w;
          l_tot += w * base[s * part_sz + mr + r_in_k];
        }
        const float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        for (int d = t7; d < p.Dh; d += 128) {
          float ov = 0.0f;
          for (int s = 0; s < p.splits_kv; ++s) {
            ov = fmaf(w_s[s], base[s * part_sz + 2 * mr + r_in_k * p.Dh + d], ov);
          }
          const float bv = __bfloat162float(__float2bfloat16_rn(ov * inv));
          p.Q[(static_cast<size_t>(m) * p.Hq + qh) * p.Dh + d] = __float2bfloat16_rn(bv);
        }
      }
      __syncthreads();
      if (tile < total_tiles && quant_o_nvfp4) {
        for (int b16 = t7 >> 2; b16 < (p.Dh >> 4); b16 += 32) {
          const int lane4 = t7 & 3;
          const __nv_bfloat16* src = p.Q + (static_cast<size_t>(m) * p.Hq + qh) * p.Dh + b16 * 16 + lane4 * 4;
          const float v0 = __bfloat162float(src[0]) * L.inv_gs_o;
          const float v1 = __bfloat162float(src[1]) * L.inv_gs_o;
          const float v2 = __bfloat162float(src[2]) * L.inv_gs_o;
          const float v3 = __bfloat162float(src[3]) * L.inv_gs_o;
          float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
          const uint8_t sc = coop_ue4m3_ceil(amax * (1.0f / 6.0f));
          const float dv = coop_ue4m3_val(sc);
          const float qinv = (dv > 0.0f) ? (1.0f / dv) : 0.0f;
          const int dst_b = (qh * p.Dh + b16 * 16) / 2 + lane4 * 2;
          p.act_o[static_cast<size_t>(m) * p.ao_rs + dst_b + 0] =
              coop_e2m1(v0 * qinv) | (coop_e2m1(v1 * qinv) << 4);
          p.act_o[static_cast<size_t>(m) * p.ao_rs + dst_b + 1] =
              coop_e2m1(v2 * qinv) | (coop_e2m1(v3 * qinv) << 4);
          if (lane4 == 0) {
            p.act_o_sf[static_cast<size_t>(m) * p.so_rs + qh * (p.Dh >> 4) + b16] = sc;
          }
        }
      }
      __syncthreads();
    }
    coop_done(p, C_COMBINE, tid);
  }
}

__device__ void pool_o(const CoopParams& p, int tile_o, uint8_t* smem_raw) {
  uint32_t limit = kSpinLimit;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float* s_act = reinterpret_cast<float*>(smem_raw);
  const int half_slot = tile_o & 1;
  const int n_block = tile_o >> 1;
  const int n_cols = (p.D + p.no_tiles / 2 - 1) / (p.no_tiles / 2);
  const int c0 = n_block * n_cols;
  const int T = p.steps * p.layers;
  const uint32_t c_round = static_cast<uint32_t>(p.ncomb_tiles);
  const int k_total = p.Hq * p.Dh;
  const int k_half = k_total >> 1;
  const int k_start = half_slot * k_half;
  const bool act_o_nvfp4 = (!p.act_is_bf16 && p.precision_mode == LASER_PRECISION_NVFP4);

  for (int n = 0; n < T; ++n) {
    const CoopLayerDev& L = p.layers_tbl[n % p.layers];
    coop_wait_ge(p, C_COMBINE, c_round * (n + 1), tid, limit);
    for (int m = 0; m < p.M; ++m) {
      if (act_o_nvfp4) {
        for (int i = tid; i < (k_half >> 1); i += kThreads) {
          const uint8_t b = p.act_o[static_cast<size_t>(m) * p.ao_rs + (k_start >> 1) + i];
          const int kb = (k_start + 2 * i) >> 4;
          const uint8_t sc_b = p.act_o_sf[static_cast<size_t>(m) * p.so_rs + kb];
          const float sc = coop_ue4m3_val(sc_b);
          s_act[2 * i + 0] = coop_decode_e2m1(b & 0xFu) * sc;
          s_act[2 * i + 1] = coop_decode_e2m1(b >> 4) * sc;
        }
      } else {
        const __nv_bfloat16* qp = p.Q + static_cast<size_t>(m) * k_total + k_start;
        for (int col = tid; col < k_half; col += kThreads) s_act[col] = __bfloat162float(qp[col]);
      }
      __syncthreads();
      for (int c = warp; c < n_cols; c += 8) {
        const int col = c0 + c;
        if (col >= p.D) break;
        const float acc = coop_gemm_elem_col_dot_ksub(
            s_act, L.w_o, L.sf_o, col, k_start, k_half, k_total,
            p.precision_mode, p.sf_layout, warp, lane);
        if (lane == 0) {
          float v = acc * L.alpha_o;
          if (half_slot == 0 && L.b_o != nullptr) v += __bfloat162float(L.b_o[col]);
          p.o_part[(static_cast<size_t>(half_slot) * p.M + m) * p.D + col] = v;
        }
      }
      __syncthreads();
    }
    coop_done(p, C_O, tid);
  }
}

__device__ void pool_gu(const CoopParams& p, int tile_gu, uint8_t* smem_raw) {
  uint32_t limit = kSpinLimit;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float* s_act = reinterpret_cast<float*>(smem_raw);
  const int act_prec = p.act_is_bf16 ? LASER_PRECISION_BF16 : p.precision_mode;
  const int T = p.steps * p.layers;

  for (int n = 0; n < T; ++n) {
    const CoopLayerDev& L = p.layers_tbl[n % p.layers];
    coop_wait_ge(p, C_ROWS, static_cast<uint32_t>(p.M * (2 * n + 2)), tid, limit);
    for (int m = 0; m < p.M; ++m) {
      coop_load_act_row_f32(
          p, p.act + static_cast<size_t>(m) * p.act_rs,
          p.act_sf + static_cast<size_t>(m) * p.sf_rs, m, p.D, act_prec, s_act, tid);
      __syncthreads();
      for (int c0 = tile_gu * 64; c0 < p.H_ffn; c0 += p.ngu_tiles * 64) {
        for (int c = warp; c < 64; c += 8) {
          const int col = c0 + c;
          if (col >= p.H_ffn) break;
          const float g_dot = coop_gemm_elem_col_dot(
              s_act, L.w_gu, L.sf_gu, col, p.D, p.precision_mode, p.sf_layout, warp, lane);
          const float u_dot = coop_gemm_elem_col_dot(
              s_act, L.w_gu, L.sf_gu, p.H_ffn + col, p.D, p.precision_mode, p.sf_layout, warp, lane);
          if (lane == 0) {
            const float gv = g_dot * L.alpha_gu + (L.b_gu ? __bfloat162float(L.b_gu[col]) : 0.0f);
            const float uv = u_dot * L.alpha_gu + (L.b_gu ? __bfloat162float(L.b_gu[p.H_ffn + col]) : 0.0f);
            const float y = apply_glu_act(gv, static_cast<uint32_t>(p.act_kind == 0 ? LASER_EPILOGUE_GELU : LASER_EPILOGUE_SILU)) * uv;
            if (act_prec == LASER_PRECISION_BF16) {
              reinterpret_cast<__nv_bfloat16*>(p.act_large + static_cast<size_t>(m) * p.al_rs)[col] =
                  __float2bfloat16_rn(y);
            } else {
              s_act[p.D + c] = y;
            }
          }
        }
        __syncthreads();
        if (act_prec != LASER_PRECISION_BF16 && tid < 64 && c0 + tid < p.H_ffn) {
          const float yv = s_act[p.D + tid];
          if (act_prec == LASER_PRECISION_NVFP4) {
            const int grp = tid >> 4;
            const float inv_v = yv * L.inv_gs_down;
            float amax = fabsf(inv_v);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const uint8_t sc = coop_ue4m3_ceil(amax * (1.0f / 6.0f));
            const float dv = coop_ue4m3_val(sc);
            const float qinv = (dv > 0.0f) ? (1.0f / dv) : 0.0f;
            const uint8_t nib = coop_e2m1(inv_v * qinv);
            const uint8_t partner = __shfl_xor_sync(0xffffffffu, nib, 1);
            if ((tid & 1) == 0) {
              p.act_large[static_cast<size_t>(m) * p.al_rs + (c0 + tid) / 2] = nib | (partner << 4);
            }
            if ((tid & 15) == 0) {
              p.act_sf_large[static_cast<size_t>(m) * p.sl_rs + ((c0 + grp * 16) >> 4)] = sc;
            }
          } else {
            float amax = fabsf(yv);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const uint8_t sc = coop_e8m0_ceil(amax);
            const float qinv = 1.0f / coop_e8m0_val(sc);
            reinterpret_cast<__nv_fp8_e4m3*>(p.act_large + static_cast<size_t>(m) * p.al_rs)[c0 + tid] =
                __nv_fp8_e4m3(fminf(fmaxf(yv * qinv, -448.0f), 448.0f));
            if ((tid & 31) == 0) {
              p.act_sf_large[static_cast<size_t>(m) * p.sl_rs + ((c0 + tid) >> 5)] = sc;
            }
          }
        }
        __syncthreads();
      }
    }
    coop_done(p, C_GU, tid);
  }
}

__device__ void pool_down(const CoopParams& p, int tile_down, uint8_t* smem_raw) {
  uint32_t limit = kSpinLimit;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float* s_act = reinterpret_cast<float*>(smem_raw);
  const int act_prec = p.act_is_bf16 ? LASER_PRECISION_BF16 : p.precision_mode;
  const int sp = tile_down % kDownSplits;
  const int nb = tile_down / kDownSplits;
  const int k_per_sp = p.H_ffn / kDownSplits;
  const int k0 = sp * k_per_sp;
  const int T = p.steps * p.layers;

  for (int n = 0; n < T; ++n) {
    const CoopLayerDev& L = p.layers_tbl[n % p.layers];
    coop_wait_ge(p, C_GU, static_cast<uint32_t>((n + 1) * p.ngu_tiles), tid, limit);
    for (int m = 0; m < p.M; ++m) {
      coop_load_act_row_f32_ksub(
          p, p.act_large + static_cast<size_t>(m) * p.al_rs,
          p.act_sf_large + static_cast<size_t>(m) * p.sl_rs,
          k0, k_per_sp, act_prec, s_act, tid);
      __syncthreads();
      for (int c0 = nb * 32; c0 < p.D; c0 += p.nd_tiles * 32) {
        for (int c = warp; c < 32; c += 8) {
          const int col = c0 + c;
          if (col >= p.D) break;
          const float acc = coop_gemm_elem_col_dot_ksub(
              s_act, L.w_down, L.sf_down, col, k0, k_per_sp, p.H_ffn,
              p.precision_mode, p.sf_layout, warp, lane);
          if (lane == 0) {
            float v = acc * L.alpha_down;
            if (sp == 0 && L.b_down != nullptr) v += __bfloat162float(L.b_down[col]);
            p.down_part[(static_cast<size_t>(sp) * p.M + m) * p.D + col] = v;
          }
        }
      }
      __syncthreads();
    }
    coop_done(p, C_DOWN, tid);
  }
}

__global__ void __launch_bounds__(kThreads, 2) coop_action_decoder_kernel(const CoopParams p) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  pdl_wait();
  const int cta = static_cast<int>(p.remap[blockIdx.x]);
  if (cta < p.e_rows) pool_rows(p, cta, smem_raw);
  else if (cta < p.e_q) pool_qkv(p, cta - p.e_rows, smem_raw);
  else if (cta < p.e_gu) pool_gu(p, cta - p.e_q, smem_raw);
  else if (cta < p.e_o) pool_o(p, cta - p.e_gu, smem_raw);
  else if (cta < p.e_down) pool_down(p, cta - p.e_o, smem_raw);
  else if (cta < p.e_split) pool_split(p, cta - p.e_down);
  else pool_combine(p, cta - p.e_split);

  // Self-reset counters for CUDA Graph repeatability
  coop_done(p, C_EXIT, threadIdx.x);
  if (cta == 0) {
    uint32_t lim = kSpinLimit;
    coop_wait_ge(p, C_EXIT, static_cast<uint32_t>(p.grid), threadIdx.x, lim);
    if (threadIdx.x < C_COUNT) {
      *coop_cnt(p, threadIdx.x) = 0u;
    }
    if (threadIdx.x == 0) *p.err = 0u;
  }
  __syncthreads();
  pdl_trigger();
}

struct CoopCachedLayers {
  std::vector<uint8_t> key;
  CoopLayerDev* dev_ptr = nullptr;
};
struct CoopCachedRemap {
  std::vector<uint16_t> key;
  uint16_t* dev_ptr = nullptr;
};
struct CoopCacheState {
  std::mutex mu;
  cudaStream_t aux_stream = nullptr;
  std::vector<CoopCachedLayers> layers_entries;
  std::vector<CoopCachedRemap> remap_entries;
  uint8_t* arena = nullptr;
  size_t arena_bytes = 0;
  size_t arena_zeroed = 0;
};

CoopCacheState& coop_cache() {
  static CoopCacheState s;
  return s;
}

const char* pool_order(int M) {
  static const char* const orders[17] = {
      "",
      "ogrdqsc", "ogrdqsc", "ogrdqsc", "ogrdqsc", "ogrdqsc", "ogrdqsc", "ogrdqsc", "ogrdqsc",
      "ogdrqsc", "qogdrcs", "rgdoqsc", "drgqosc", "drgqosc", "drgqosc", "dgrqosc", "dgrqosc"
  };
  return (M >= 1 && M <= 16) ? orders[M] : "ogrdqsc";
}

}  // namespace coop_action_detail

}  // namespace laser_hal

extern "C" int laser_coop_action_decoder_sm120(
    const LaserCoopActionConfigC* cfg,
    int enable_pdl,
    void* stream) {
  using namespace laser_hal::coop_action_detail;
  if (!cfg || (!cfg->host_layers && cfg->dev_layers == 0) || cfg->M < 1 || cfg->M > 16 ||
      cfg->steps < 1 || cfg->layers < 1 || cfg->layers > kMaxLayers ||
      cfg->hidden_dim < 64 || (cfg->hidden_dim & 63) != 0 ||
      cfg->ffn_dim < 64 || (cfg->ffn_dim & 63) != 0 ||
      cfg->q_heads < 1 || cfg->kv_heads < 1 || (cfg->q_heads % cfg->kv_heads) != 0 ||
      (cfg->head_dim != 64 && cfg->head_dim != 128 && cfg->head_dim != 256) ||
      cfg->kv_len < cfg->M || cfg->kv_len > kKch * kMaxSplitsKv) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  int dev = 0;
  cudaGetDevice(&dev);
  auto& cache = coop_cache();
  std::lock_guard<std::mutex> lk(cache.mu);
  auto run_relaxed = [](auto&& fn) {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const bool swapped = (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
    fn();
    if (swapped) (void)cudaThreadExchangeStreamCaptureMode(&mode);
  };

  cudaDeviceProp prop{};
  cudaError_t prop_err = cudaSuccess;
  run_relaxed([&]() { prop_err = cudaGetDeviceProperties(&prop, dev); });
  if (prop_err != cudaSuccess) return static_cast<int>(prop_err);
  if (!prop.cooperativeLaunch) return static_cast<int>(cudaErrorNotSupported);

  const size_t rows_smem =
      (static_cast<size_t>(cfg->hidden_dim) * 2 + std::max<int>(cfg->hidden_dim, 256) + 32 +
       std::max<int>(cfg->in_dim, cfg->out_dim)) *
      sizeof(float);
  const size_t gu_smem = (static_cast<size_t>(cfg->hidden_dim) + 64) * sizeof(float);
  const size_t down_smem = static_cast<size_t>(cfg->ffn_dim / kDownSplits) * sizeof(float);
  size_t smem_bytes = std::max<size_t>({rows_smem, gu_smem, down_smem, 4096ULL});
  smem_bytes = std::min<size_t>(kSmemBytes, (smem_bytes + 255ULL) & ~255ULL);
  if (smem_bytes < std::max(rows_smem, gu_smem)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }

  if (smem_bytes > 49152) smem_bytes = 49152;
  int per_sm = 0;
  cudaError_t occ_err = cudaSuccess;
  run_relaxed([&]() {
    cudaFuncSetAttribute(coop_action_decoder_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(smem_bytes));
    occ_err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &per_sm, coop_action_decoder_kernel, kThreads, smem_bytes);
  });
  if (occ_err != cudaSuccess || per_sm <= 0) {
    return static_cast<int>(cudaErrorLaunchFailure);
  }
  const int hw_cap = per_sm * prop.multiProcessorCount;
  const int budget = std::min(160, hw_cap);

  const int splits_kv = (cfg->kv_len + kKch - 1) / kKch;
  const int e_rows = cfg->M;
  const int nsplit = cfg->kv_heads * splits_kv;
  int nq = cfg->q_heads + 2 * cfg->kv_heads;
  int ngu = (cfg->ffn_dim + 63) / 64;
  int no_blk = (cfg->hidden_dim + 31) / 32;
  int nd = (cfg->hidden_dim + 31) / 32;
  int ncomb = std::max(1, (cfg->M * cfg->q_heads + 1) / 2);

  auto calc_grid = [&]() -> int {
    return e_rows + nq + ngu + (no_blk * 2) + (nd * kDownSplits) + nsplit + ncomb;
  };
  if (calc_grid() > budget) {
    nq = std::min(nq, 24);
    ngu = std::min(ngu, 32);
    no_blk = std::min(no_blk, 16);
    nd = std::min(nd, 8);
    ncomb = std::min(ncomb, 12);
    while (calc_grid() > budget && (nd > 4 || ngu > 8 || nq > 8 || no_blk > 4 || ncomb > 4)) {
      if (calc_grid() > budget && ngu > 8) ngu = std::max(8, (ngu * 3) / 4);
      if (calc_grid() > budget && nq > 8) nq = std::max(8, (nq * 3) / 4);
      if (calc_grid() > budget && no_blk > 4) no_blk = std::max(4, (no_blk * 3) / 4);
      if (calc_grid() > budget && nd > 4) nd = std::max(4, nd - 1);
      if (calc_grid() > budget && ncomb > 4) ncomb = std::max(4, ncomb - 2);
    }
  }
  const int no = no_blk * 2;
  const int e_q = e_rows + nq;
  const int e_gu = e_q + ngu;
  const int e_o = e_gu + no;
  const int e_down = e_o + nd * kDownSplits;
  const int e_split = e_down + nsplit;
  const int grid = e_split + ncomb;
  if (grid > hw_cap) {
    return static_cast<int>(cudaErrorLaunchFailure);
  }

  const uint32_t act_rs = std::max<uint32_t>(1024u, static_cast<uint32_t>(cfg->hidden_dim * 2));
  const uint32_t sf_rs = std::max<uint32_t>(512u, static_cast<uint32_t>(cfg->hidden_dim));
  const uint32_t al_rs = static_cast<uint32_t>(cfg->ffn_dim * 2);
  const uint32_t sl_rs = static_cast<uint32_t>(cfg->ffn_dim);
  const uint32_t qd = static_cast<uint32_t>(cfg->q_heads * cfg->head_dim);
  const uint32_t ao_rs = std::max<uint32_t>(1024u, qd * 2);
  const uint32_t so_rs = std::max<uint32_t>(512u, qd);

  const size_t cnt_bytes = static_cast<size_t>(C_COUNT) * kCStride * 4;
  const size_t act_bytes = static_cast<size_t>(cfg->M) * act_rs;
  const size_t sf_bytes = static_cast<size_t>(cfg->M) * sf_rs;
  const size_t al_bytes = static_cast<size_t>(cfg->M) * al_rs;
  const size_t sl_bytes = static_cast<size_t>(cfg->M) * sl_rs;
  const size_t ao_bytes = static_cast<size_t>(cfg->M) * ao_rs;
  const size_t so_bytes = static_cast<size_t>(cfg->M) * so_rs;
  const size_t opart_bytes = static_cast<size_t>(2) * cfg->M * cfg->hidden_dim * sizeof(float);
  const size_t dpart_bytes = static_cast<size_t>(kDownSplits) * cfg->M * cfg->hidden_dim * sizeof(float);
  const size_t q_bytes = static_cast<size_t>(cfg->M) * qd * sizeof(__nv_bfloat16);
  const size_t mr = static_cast<size_t>(cfg->M) * (cfg->q_heads / cfg->kv_heads);
  const size_t attn_bytes = static_cast<size_t>(cfg->kv_heads) * splits_kv * (2 * mr + mr * cfg->head_dim) * sizeof(float);
  const size_t need_arena = 2ULL * 1024 * 1024 + cnt_bytes + 4096 + act_bytes + sf_bytes +
                            al_bytes + sl_bytes + ao_bytes + so_bytes + opart_bytes +
                            dpart_bytes + q_bytes + attn_bytes + 65536;

  if (!cache.aux_stream) {
    run_relaxed([&]() { (void)cudaStreamCreateWithFlags(&cache.aux_stream, cudaStreamNonBlocking); });
  }
  if (cache.arena_bytes < need_arena) {
    run_relaxed([&]() {
      if (cache.arena) cudaFree(cache.arena);
      cudaMalloc(&cache.arena, need_arena);
      cache.arena_bytes = need_arena;
      cache.arena_zeroed = 0;
    });
  }

  uint8_t* base = reinterpret_cast<uint8_t*>(
      (reinterpret_cast<uintptr_t>(cache.arena) + (2ULL * 1024 * 1024 - 1)) &
      ~static_cast<uintptr_t>(2ULL * 1024 * 1024 - 1));
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (cache.arena_zeroed < cnt_bytes + 256) {
    run_relaxed([&]() {
      cudaMemsetAsync(base, 0, cnt_bytes + 256, cache.aux_stream);
      cudaStreamSynchronize(cache.aux_stream);
      cache.arena_zeroed = cnt_bytes + 256;
    });
  }

  CoopParams p{};
  size_t off = 0;
  auto alloc_off = [&](size_t sz) -> uint8_t* {
    off = (off + 255ULL) & ~255ULL;
    uint8_t* res = base + off;
    off += sz;
    return res;
  };
  p.cnt = reinterpret_cast<uint32_t*>(alloc_off(cnt_bytes));
  p.err = reinterpret_cast<uint32_t*>(alloc_off(256));
  p.act = alloc_off(act_bytes);
  p.act_sf = alloc_off(sf_bytes);
  p.act_large = alloc_off(al_bytes);
  p.act_sf_large = alloc_off(sl_bytes);
  p.act_o = alloc_off(ao_bytes);
  p.act_o_sf = alloc_off(so_bytes);
  p.o_part = reinterpret_cast<float*>(alloc_off(opart_bytes));
  p.down_part = reinterpret_cast<float*>(alloc_off(dpart_bytes));
  p.Q = reinterpret_cast<__nv_bfloat16*>(alloc_off(q_bytes));
  p.attn_scratch = reinterpret_cast<float*>(alloc_off(attn_bytes));

  if (cfg->host_layers != nullptr) {
    std::vector<CoopLayerDev> h_layers(cfg->layers);
    for (int l = 0; l < cfg->layers; ++l) {
      const auto& src = cfg->host_layers[l];
      auto& dst = h_layers[l];
      dst.w_qkv = reinterpret_cast<const uint8_t*>(src.w_qkv);
      dst.sf_qkv = reinterpret_cast<const uint8_t*>(src.sf_qkv);
      dst.w_o = reinterpret_cast<const uint8_t*>(src.w_o);
      dst.sf_o = reinterpret_cast<const uint8_t*>(src.sf_o);
      dst.w_gu = reinterpret_cast<const uint8_t*>(src.w_gu);
      dst.sf_gu = reinterpret_cast<const uint8_t*>(src.sf_gu);
      dst.w_down = reinterpret_cast<const uint8_t*>(src.w_down);
      dst.sf_down = reinterpret_cast<const uint8_t*>(src.sf_down);
      dst.norm1_w = reinterpret_cast<const __nv_bfloat16*>(src.norm1_w);
      dst.norm2_w = reinterpret_cast<const __nv_bfloat16*>(src.norm2_w);
      dst.b_qkv = reinterpret_cast<const __nv_bfloat16*>(src.b_qkv);
      dst.b_o = reinterpret_cast<const __nv_bfloat16*>(src.b_o);
      dst.b_gu = reinterpret_cast<const __nv_bfloat16*>(src.b_gu);
      dst.b_down = reinterpret_cast<const __nv_bfloat16*>(src.b_down);
      dst.k_write = reinterpret_cast<__nv_bfloat16*>(src.k_write);
      dst.v_write = reinterpret_cast<__nv_bfloat16*>(src.v_write);
      dst.k_base = reinterpret_cast<const __nv_bfloat16*>(src.k_base);
      dst.v_base = reinterpret_cast<const __nv_bfloat16*>(src.v_base);
      dst.alpha_qkv = (src.alpha_qkv != 0.0f) ? src.alpha_qkv : 1.0f;
      dst.alpha_o = (src.alpha_o != 0.0f) ? src.alpha_o : 1.0f;
      dst.alpha_gu = (src.alpha_gu != 0.0f) ? src.alpha_gu : 1.0f;
      dst.alpha_down = (src.alpha_down != 0.0f) ? src.alpha_down : 1.0f;
      dst.inv_gs_qkv = (src.inv_gs_qkv != 0.0f) ? src.inv_gs_qkv : 1.0f;
      dst.inv_gs_o = (src.inv_gs_o != 0.0f) ? src.inv_gs_o : 1.0f;
      dst.inv_gs_gu = (src.inv_gs_gu != 0.0f) ? src.inv_gs_gu : 1.0f;
      dst.inv_gs_down = (src.inv_gs_down != 0.0f) ? src.inv_gs_down : 1.0f;
    }
    const size_t lbytes = sizeof(CoopLayerDev) * static_cast<size_t>(cfg->layers);
    std::vector<uint8_t> key(lbytes);
    std::memcpy(key.data(), h_layers.data(), lbytes);
    CoopLayerDev* cached_l = nullptr;
    for (const auto& e : cache.layers_entries) {
      if (e.key == key) { cached_l = e.dev_ptr; break; }
    }
    if (cached_l == nullptr) {
      run_relaxed([&]() {
        if (cudaMalloc(&cached_l, lbytes) == cudaSuccess) {
          cudaMemcpyAsync(cached_l, key.data(), lbytes, cudaMemcpyHostToDevice, cache.aux_stream);
          cudaStreamSynchronize(cache.aux_stream);
          cache.layers_entries.push_back({std::move(key), cached_l});
        }
      });
    }
    p.layers_tbl = cached_l;
  } else {
    p.layers_tbl = reinterpret_cast<const CoopLayerDev*>(cfg->dev_layers);
  }

  std::vector<uint16_t> remap_h(grid);
  int idx = 0;
  for (const char* c = pool_order(cfg->M); *c; ++c) {
    int v = 0, end = 0;
    switch (*c) {
      case 'r': v = 0; end = e_rows; break;
      case 'q': v = e_rows; end = e_q; break;
      case 'g': v = e_q; end = e_gu; break;
      case 'o': v = e_gu; end = e_o; break;
      case 'd': v = e_o; end = e_down; break;
      case 's': v = e_down; end = e_split; break;
      default: v = e_split; end = grid; break;
    }
    while (v < end && idx < grid) remap_h[idx++] = static_cast<uint16_t>(v++);
  }
  while (idx < grid) { remap_h[idx] = static_cast<uint16_t>(idx); ++idx; }
  uint16_t* cached_remap = nullptr;
  for (const auto& e : cache.remap_entries) {
    if (e.key == remap_h) { cached_remap = e.dev_ptr; break; }
  }
  if (cached_remap == nullptr) {
    run_relaxed([&]() {
      const size_t rbytes = sizeof(uint16_t) * static_cast<size_t>(grid);
      if (cudaMalloc(&cached_remap, rbytes) == cudaSuccess) {
        cudaMemcpyAsync(cached_remap, remap_h.data(), rbytes, cudaMemcpyHostToDevice, cache.aux_stream);
        cudaStreamSynchronize(cache.aux_stream);
        cache.remap_entries.push_back({std::move(remap_h), cached_remap});
      }
    });
  }

  p.remap = cached_remap;
  p.noise_or_x = reinterpret_cast<__nv_bfloat16*>(cfg->noise_or_x);
  p.action_out = reinterpret_cast<__nv_bfloat16*>(cfg->action_out);
  p.w_in = reinterpret_cast<const __nv_bfloat16*>(cfg->w_in);
  p.b_in = reinterpret_cast<const __nv_bfloat16*>(cfg->b_in);
  p.w_out = reinterpret_cast<const __nv_bfloat16*>(cfg->w_out);
  p.b_out = reinterpret_cast<const __nv_bfloat16*>(cfg->b_out);
  p.final_norm_w = reinterpret_cast<const __nv_bfloat16*>(cfg->final_norm_w);
  p.rope = reinterpret_cast<const __nv_bfloat16*>(cfg->rope);
  p.style_attn = reinterpret_cast<const __nv_bfloat16*>(cfg->style_attn);
  p.style_ffn = reinterpret_cast<const __nv_bfloat16*>(cfg->style_ffn);
  p.style_final = reinterpret_cast<const __nv_bfloat16*>(cfg->style_final);
  p.seqused = reinterpret_cast<const int32_t*>(cfg->seqused);
  p.M = cfg->M; p.steps = cfg->steps; p.layers = cfg->layers;
  p.D = cfg->hidden_dim; p.H_ffn = cfg->ffn_dim;
  p.Hq = cfg->q_heads; p.Hkv = cfg->kv_heads; p.Dh = cfg->head_dim;
  p.in_dim = cfg->in_dim; p.out_dim = cfg->out_dim;
  p.kv_len = cfg->kv_len; p.prefix_len = cfg->prefix_len;
  p.act_kind = cfg->act_kind; p.precision_mode = cfg->precision_mode;
  p.act_is_bf16 = cfg->act_is_bf16;
  p.sf_layout = cfg->sf_layout; p.ada_add_one = cfg->ada_add_one;
  p.ada_broadcast = cfg->ada_broadcast; p.rope_interleaved = cfg->rope_interleaved;
  p.is_euler = cfg->is_euler; p.splits_kv = splits_kv;
  p.act_rs = act_rs; p.sf_rs = sf_rs; p.al_rs = al_rs; p.sl_rs = sl_rs;
  p.ao_rs = ao_rs; p.so_rs = so_rs;
  p.e_rows = e_rows; p.e_q = e_q; p.e_gu = e_gu; p.e_o = e_o;
  p.e_down = e_down; p.e_split = e_split; p.grid = grid;
  p.nq_tiles = nq; p.ngu_tiles = ngu; p.no_tiles = no; p.nd_tiles = nd; p.ncomb_tiles = ncomb;
  p.dt = cfg->dt; p.attn_scale = cfg->attn_scale;
  p.eps = (cfg->eps > 0.0f) ? cfg->eps : 1e-6f;

  cudaLaunchAttribute attrs[2];
  int n_attrs = 0;
  attrs[n_attrs].id = cudaLaunchAttributeCooperative;
  attrs[n_attrs].val.cooperative = 1;
  ++n_attrs;
  if (enable_pdl) {
    attrs[n_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[n_attrs].val.programmaticStreamSerializationAllowed = 1;
    ++n_attrs;
  }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(static_cast<unsigned>(grid));
  lc.blockDim = dim3(kThreads);
  lc.dynamicSmemBytes = smem_bytes;
  lc.stream = st;
  lc.attrs = attrs;
  lc.numAttrs = n_attrs;
  void* args[] = {&p};
  return static_cast<int>(cudaLaunchKernelExC(&lc, reinterpret_cast<const void*>(coop_action_decoder_kernel), args));
}
