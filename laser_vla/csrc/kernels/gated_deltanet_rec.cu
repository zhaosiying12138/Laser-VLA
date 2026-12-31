// SPDX-License-Identifier: MIT
// ATTRIBUTION: source_repo=https://github.com/fla-org/flash-linear-attention.git commit=07ca1e49ef6ca76a7f0dbc8d5ad040ab59434c38 file=fla/ops/gated_delta_rule/fused_recurrent.py;fla/ops/gated_delta_rule/chunk.py symbol=fused_recurrent_gated_delta_rule;fused_recurrent_gated_delta_rule_fwd_kernel;chunk_gated_delta_rule license=MIT

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <mutex>

#include "laser_pdl_helper.cuh"
#include "laser_sm120_kernels.h"

namespace laser_hal {

namespace {

__device__ __forceinline__ float gd_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ void load_bf16_vec_to_smem(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int n,
    int tid,
    int stride) {
  const bool aligned4 = ((reinterpret_cast<uintptr_t>(src) & 3) == 0);
  const int n2 = aligned4 ? (n >> 1) : 0;
  if (n2 > 0) {
    const __nv_bfloat162* __restrict__ src2 = reinterpret_cast<const __nv_bfloat162*>(src);
    for (int i = tid; i < n2; i += stride) {
      const float2 v2 = __bfloat1622float2(__ldg(&src2[i]));
      dst[i * 2] = v2.x;
      dst[i * 2 + 1] = v2.y;
    }
  }
  for (int i = n2 * 2 + tid; i < n; i += stride) {
    dst[i] = __bfloat162float(__ldg(&src[i]));
  }
}

__device__ __forceinline__ void load_norm_qk_step(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    float* s_q,
    float* s_k,
    float* s_reduce,
    int b,
    int t,
    int seq_len,
    int h_k,
    int hk,
    int d_k,
    float scale,
    int use_qk_l2norm) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int num_warps = blockDim.x >> 5;
  const int64_t qk_off = (static_cast<int64_t>(b * seq_len + t) * h_k + hk) * d_k;

  load_bf16_vec_to_smem(q + qk_off, s_q, d_k, tid, blockDim.x);
  load_bf16_vec_to_smem(k + qk_off, s_k, d_k, tid, blockDim.x);
  __syncthreads();

  if (use_qk_l2norm) {
    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (int i = tid; i < d_k; i += blockDim.x) {
      q_sq += s_q[i] * s_q[i];
      k_sq += s_k[i] * s_k[i];
    }
    q_sq = gd_warp_sum(q_sq);
    k_sq = gd_warp_sum(k_sq);
    if (lane == 0) {
      s_reduce[warp_id] = q_sq;
      s_reduce[num_warps + warp_id] = k_sq;
    }
    __syncthreads();
    if (tid == 0) {
      float tot_q = 0.0f;
      float tot_k = 0.0f;
      for (int w = 0; w < num_warps; ++w) {
        tot_q += s_reduce[w];
        tot_k += s_reduce[num_warps + w];
      }
      s_reduce[0] = rsqrtf(tot_q + 1e-6f) * scale;
      s_reduce[1] = rsqrtf(tot_k + 1e-6f);
    }
    __syncthreads();
    const float q_mul = s_reduce[0];
    const float k_mul = s_reduce[1];
    for (int i = tid; i < d_k; i += blockDim.x) {
      s_q[i] *= q_mul;
      s_k[i] *= k_mul;
    }
  } else {
    for (int i = tid; i < d_k; i += blockDim.x) {
      s_q[i] *= scale;
    }
  }
  __syncthreads();
}

__global__ void gated_deltanet_fused_recurrent_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ h0,
    __nv_bfloat16* __restrict__ o,
    float* __restrict__ ht,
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
    int store_final_state) {
  const int b = blockIdx.x;
  const int hv = blockIdx.y;
  pdl_wait();
  if (b >= batch || hv >= h_v) {
    pdl_trigger();
    return;
  }

  const int hk = hv / (h_v / h_k);
  const int tid = threadIdx.x;
  const int state_base = (b * h_v + hv) * d_k * d_v;

  extern __shared__ float smem[];
  float* s_q = smem;                   // [d_k]
  float* s_k = smem + d_k;             // [d_k]
  float* s_reduce = smem + 2 * d_k;    // [blockDim.x]

  constexpr int MAX_DK = 256;
  if (d_k > MAX_DK) {
    pdl_trigger();
    return;
  }

  if (d_v <= static_cast<int>(blockDim.x)) {
    // Fast single-pass register-resident state across all time steps; s_q/s_k loaded once per t
    float state_col[MAX_DK];
    const int col = tid;
    const bool active = (col < d_v);
    if (active) {
      if (h0 != nullptr) {
        for (int i = 0; i < d_k; ++i) {
          state_col[i] = h0[state_base + i * d_v + col];
        }
      } else {
        for (int i = 0; i < d_k; ++i) {
          state_col[i] = 0.0f;
        }
      }
    }

    for (int t = 0; t < seq_len; ++t) {
      load_norm_qk_step(
          q, k, s_q, s_k, s_reduce, b, t, seq_len, h_k, hk, d_k, scale, use_qk_l2norm);

      if (active) {
        const int64_t hv_step_off = static_cast<int64_t>(b * seq_len + t) * h_v + hv;
        const float decay = (use_g && g != nullptr) ? expf(g[hv_step_off]) : 1.0f;
        float beta_val = (beta != nullptr) ? beta[hv_step_off] : 1.0f;
        if (use_beta_sigmoid) {
          beta_val = 1.0f / (1.0f + expf(-beta_val));
        }
        const float v_val = __bfloat162float(v[hv_step_off * d_v + col]);

        float k_dot_s = 0.0f;
        for (int i = 0; i < d_k; ++i) {
          state_col[i] *= decay;
          k_dot_s += state_col[i] * s_k[i];
        }
        const float v_delta = beta_val * (v_val - k_dot_s);
        float o_val = 0.0f;
        for (int i = 0; i < d_k; ++i) {
          state_col[i] += s_k[i] * v_delta;
          o_val += state_col[i] * s_q[i];
        }
        o[hv_step_off * d_v + col] = __float2bfloat16_rn(o_val);
      }
      __syncthreads();
    }

    if (active && store_final_state && ht != nullptr) {
      for (int i = 0; i < d_k; ++i) {
        ht[state_base + i * d_v + col] = state_col[i];
      }
    }
  } else if (ht != nullptr) {
    // Large d_v > blockDim.x with state buffer: load s_q/s_k once per time step t outside col_base
    for (int t = 0; t < seq_len; ++t) {
      load_norm_qk_step(
          q, k, s_q, s_k, s_reduce, b, t, seq_len, h_k, hk, d_k, scale, use_qk_l2norm);

      const int64_t hv_step_off = static_cast<int64_t>(b * seq_len + t) * h_v + hv;
      const float decay = (use_g && g != nullptr) ? expf(g[hv_step_off]) : 1.0f;
      float beta_val = (beta != nullptr) ? beta[hv_step_off] : 1.0f;
      if (use_beta_sigmoid) {
        beta_val = 1.0f / (1.0f + expf(-beta_val));
      }

      for (int col_base = 0; col_base < d_v; col_base += blockDim.x) {
        const int col = col_base + tid;
        if (col < d_v) {
          const float* src_state = (t == 0) ? h0 : ht;
          const float v_val = __bfloat162float(v[hv_step_off * d_v + col]);
          float k_dot_s = 0.0f;
          for (int i = 0; i < d_k; ++i) {
            float s_val = (src_state != nullptr) ? src_state[state_base + i * d_v + col] : 0.0f;
            s_val *= decay;
            ht[state_base + i * d_v + col] = s_val;
            k_dot_s += s_val * s_k[i];
          }
          const float v_delta = beta_val * (v_val - k_dot_s);
          float o_val = 0.0f;
          for (int i = 0; i < d_k; ++i) {
            float s_val = ht[state_base + i * d_v + col] + s_k[i] * v_delta;
            ht[state_base + i * d_v + col] = s_val;
            o_val += s_val * s_q[i];
          }
          o[hv_step_off * d_v + col] = __float2bfloat16_rn(o_val);
        }
      }
      __syncthreads();
    }
  } else {
    // Large d_v > blockDim.x without external ht buffer: uniform col_base loop with unconditional barriers
    for (int col_base = 0; col_base < d_v; col_base += blockDim.x) {
      const int col = col_base + tid;
      const bool active = (col < d_v);
      float state_col[MAX_DK];
      if (active) {
        if (h0 != nullptr) {
          for (int i = 0; i < d_k; ++i) {
            state_col[i] = h0[state_base + i * d_v + col];
          }
        } else {
          for (int i = 0; i < d_k; ++i) {
            state_col[i] = 0.0f;
          }
        }
      }

      for (int t = 0; t < seq_len; ++t) {
        load_norm_qk_step(
            q, k, s_q, s_k, s_reduce, b, t, seq_len, h_k, hk, d_k, scale, use_qk_l2norm);

        if (active) {
          const int64_t hv_step_off = static_cast<int64_t>(b * seq_len + t) * h_v + hv;
          const float decay = (use_g && g != nullptr) ? expf(g[hv_step_off]) : 1.0f;
          float beta_val = (beta != nullptr) ? beta[hv_step_off] : 1.0f;
          if (use_beta_sigmoid) {
            beta_val = 1.0f / (1.0f + expf(-beta_val));
          }
          const float v_val = __bfloat162float(v[hv_step_off * d_v + col]);

          float k_dot_s = 0.0f;
          for (int i = 0; i < d_k; ++i) {
            state_col[i] *= decay;
            k_dot_s += state_col[i] * s_k[i];
          }
          const float v_delta = beta_val * (v_val - k_dot_s);
          float o_val = 0.0f;
          for (int i = 0; i < d_k; ++i) {
            state_col[i] += s_k[i] * v_delta;
            o_val += state_col[i] * s_q[i];
          }
          o[hv_step_off * d_v + col] = __float2bfloat16_rn(o_val);
        }
        __syncthreads();
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

template <int CHUNK, int DV_TILE>
__global__ void gated_deltanet_chunked_tiled_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ h0,
    __nv_bfloat16* __restrict__ o,
    float* __restrict__ ht,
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
    int store_final_state) {
  const int b = blockIdx.x;
  const int hv = blockIdx.y;
  const int v_tile = blockIdx.z;
  const int v_base = v_tile * DV_TILE;
  pdl_wait();
  if (b >= batch || hv >= h_v || v_base >= d_v) {
    pdl_trigger();
    return;
  }

  const int hk = hv / (h_v / h_k);
  const int tid = threadIdx.x;  // 128 threads: tx = tid & 7 (0..7), ty = tid >> 3 (0..15)
  const int tx = tid & (DV_TILE - 1);
  const int ty = tid >> 3;
  constexpr int TY_ROWS = 16;
  constexpr int MAX_DK_SLICE = 8;  // d_k <= 128 => ceil(128/16) = 8 registers/thread!
  const int col = v_base + tx;
  const bool col_valid = (col < d_v);
  const int state_base = (b * h_v + hv) * d_k * d_v;

  extern __shared__ float smem[];
  float* s_q = smem;                                       // [CHUNK * d_k], reused for s_W
  float* s_k = s_q + CHUNK * d_k;                          // [CHUNK * d_k]
  float* s_qk = s_k + CHUNK * d_k;                         // [CHUNK * CHUNK]
  float* s_T = s_qk + CHUNK * CHUNK;                       // [CHUNK * CHUNK], first holds s_A
  float* s_vtile = s_T + CHUNK * CHUNK;                    // [CHUNK * DV_TILE]
  float* s_o_inter = s_vtile + CHUNK * DV_TILE;            // [CHUNK * DV_TILE]
  float* s_red = s_o_inter + CHUNK * DV_TILE;              // [8 * TY_ROWS * DV_TILE]
  float* s_gcum = s_red + 8 * TY_ROWS * DV_TILE;           // [CHUNK]
  float* s_beta = s_gcum + CHUNK;                          // [CHUNK]
  float* s_wscale = s_beta + CHUNK;                        // [CHUNK]

  const int dk_slices = (d_k + TY_ROWS - 1) / TY_ROWS;
  if (dk_slices > MAX_DK_SLICE) return;

  float state_reg[MAX_DK_SLICE];
#pragma unroll
  for (int s = 0; s < MAX_DK_SLICE; ++s) {
    const int d = ty + s * TY_ROWS;
    if (col_valid && d < d_k && h0 != nullptr) {
      state_reg[s] = h0[state_base + d * d_v + col];
    } else {
      state_reg[s] = 0.0f;
    }
  }

  for (int t0 = 0; t0 < seq_len; t0 += CHUNK) {
    const int chunk_len = min(CHUNK, seq_len - t0);

    // 1. Load & L2-normalize chunk Q, K, and cooperatively load V tile, g_cum, beta
    for (int idx = tid; idx < chunk_len * d_k; idx += blockDim.x) {
      const int c = idx / d_k;
      const int d = idx % d_k;
      const int64_t qk_off = (static_cast<int64_t>(b * seq_len + (t0 + c)) * h_k + hk) * d_k + d;
      s_q[idx] = __bfloat162float(__ldg(&q[qk_off]));
      s_k[idx] = __bfloat162float(__ldg(&k[qk_off]));
    }
    for (int idx = tid; idx < chunk_len * DV_TILE; idx += blockDim.x) {
      const int c = idx / DV_TILE;
      const int cx = idx % DV_TILE;
      const int gcol = v_base + cx;
      if (gcol < d_v) {
        const int64_t hv_off = static_cast<int64_t>(b * seq_len + (t0 + c)) * h_v + hv;
        s_vtile[idx] = __bfloat162float(__ldg(&v[hv_off * d_v + gcol]));
      } else {
        s_vtile[idx] = 0.0f;
      }
    }
    if (tid == 0) {
      float run_g = 0.0f;
      for (int c = 0; c < chunk_len; ++c) {
        const int64_t hv_off = static_cast<int64_t>(b * seq_len + (t0 + c)) * h_v + hv;
        run_g += (use_g && g != nullptr) ? g[hv_off] : 0.0f;
        s_gcum[c] = run_g;
        float bval = (beta != nullptr) ? beta[hv_off] : 1.0f;
        if (use_beta_sigmoid) bval = 1.0f / (1.0f + expf(-bval));
        s_beta[c] = bval;
        s_wscale[c] = bval * expf(run_g);
      }
    }
    __syncthreads();

    if (use_qk_l2norm) {
      const int warp_id = tid >> 5;
      const int lane = tid & 31;
      const int num_warps = blockDim.x >> 5;
      for (int c = warp_id; c < chunk_len; c += num_warps) {
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (int d = lane; d < d_k; d += 32) {
          const float qv = s_q[c * d_k + d];
          const float kv = s_k[c * d_k + d];
          q_sq += qv * qv;
          k_sq += kv * kv;
        }
        const float q_mul = rsqrtf(gd_warp_sum(q_sq) + 1e-6f) * scale;
        const float k_mul = rsqrtf(gd_warp_sum(k_sq) + 1e-6f);
        for (int d = lane; d < d_k; d += 32) {
          s_q[c * d_k + d] *= q_mul;
          s_k[c * d_k + d] *= k_mul;
        }
      }
    } else {
      for (int idx = tid; idx < chunk_len * d_k; idx += blockDim.x) {
        s_q[idx] *= scale;
      }
    }
    __syncthreads();

    // 2. Inter-chunk query projection s_o_inter[c][tx] = exp(g_cum[c]) * (q_c^T state_col)
    for (int c0 = 0; c0 < chunk_len; c0 += 8) {
      const int rem = min(8, chunk_len - c0);
      for (int m = 0; m < rem; ++m) {
        const float* q_row = s_q + (c0 + m) * d_k;
        float dot = 0.0f;
#pragma unroll
        for (int s = 0; s < MAX_DK_SLICE; ++s) {
          const int d = ty + s * TY_ROWS;
          if (d < d_k) dot += q_row[d] * state_reg[s];
        }
        s_red[(m * TY_ROWS + ty) * DV_TILE + tx] = dot;
      }
      __syncthreads();
      if (tid < rem * DV_TILE) {
        const int m = tid / DV_TILE;
        const int cx = tid % DV_TILE;
        float tot = 0.0f;
#pragma unroll
        for (int r = 0; r < TY_ROWS; ++r) {
          tot += s_red[(m * TY_ROWS + r) * DV_TILE + cx];
        }
        s_o_inter[(c0 + m) * DV_TILE + cx] = expf(s_gcum[c0 + m]) * tot;
      }
      __syncthreads();
    }

    // 3. Intra-chunk Gram matrices s_qk and s_A
    for (int ij = tid; ij < chunk_len * chunk_len; ij += blockDim.x) {
      const int i = ij / chunk_len;
      const int j = ij % chunk_len;
      if (j <= i) {
        float qk_dot = 0.0f;
        const float* qi = s_q + i * d_k;
        const float* kj = s_k + j * d_k;
        for (int d = 0; d < d_k; ++d) {
          qk_dot += qi[d] * kj[d];
        }
        const float dg = expf(s_gcum[i] - s_gcum[j]);
        s_qk[i * CHUNK + j] = qk_dot * dg;
        if (j < i) {
          float kk_dot = 0.0f;
          const float* ki = s_k + i * d_k;
          for (int d = 0; d < d_k; ++d) {
            kk_dot += ki[d] * kj[d];
          }
          s_T[i * CHUNK + j] = s_beta[i] * dg * kk_dot;
        } else {
          s_T[i * CHUNK + j] = 1.0f;
        }
      } else {
        s_qk[i * CHUNK + j] = 0.0f;
        s_T[i * CHUNK + j] = 0.0f;
      }
    }
    __syncthreads();

    // 4. Lower-triangular forward substitution T = (I + A)^{-1} in 1 warp
    if (tid < 32) {
      const int j = tid;
      for (int i = 1; i < chunk_len; ++i) {
        float val = (j == i) ? 1.0f : ((j < chunk_len) ? s_T[i * CHUNK + j] : 0.0f);
        if (j < i) {
          float sum = 0.0f;
          for (int m = j; m < i; ++m) {
            sum -= s_T[i * CHUNK + m] * s_T[m * CHUNK + j];
          }
          val = sum;
        }
        __syncwarp();
        if (j < i) {
          s_T[i * CHUNK + j] = val;
        }
        __syncwarp();
      }
    }
    __syncthreads();

    // 5. Overwrite s_q with s_W = s_T @ diag(s_wscale) @ s_k
    for (int idx = tid; idx < chunk_len * d_k; idx += blockDim.x) {
      const int i = idx / d_k;
      const int d = idx % d_k;
      float w_val = 0.0f;
      for (int j = 0; j <= i; ++j) {
        w_val += s_T[i * CHUNK + j] * s_wscale[j] * s_k[j * d_k + d];
      }
      s_q[idx] = w_val;
    }
    __syncthreads();

    // 6a. Solve u_solved = T @ (beta * V_tile) into s_red[0 .. chunk_len * DV_TILE)
    for (int idx = tid; idx < chunk_len * DV_TILE; idx += blockDim.x) {
      const int i = idx / DV_TILE;
      const int cx = idx % DV_TILE;
      float u_solved = 0.0f;
      for (int j = 0; j <= i; ++j) {
        u_solved += s_T[i * CHUNK + j] * (s_beta[j] * s_vtile[j * DV_TILE + cx]);
      }
      s_red[idx] = u_solved;
    }
    __syncthreads();
    for (int idx = tid; idx < chunk_len * DV_TILE; idx += blockDim.x) {
      s_vtile[idx] = s_red[idx];
    }
    __syncthreads();

    // 6b. Subtract w_dot_s = s_W @ state from s_vtile -> s_vtile now holds v_new
    for (int c0 = 0; c0 < chunk_len; c0 += 8) {
      const int rem = min(8, chunk_len - c0);
      for (int m = 0; m < rem; ++m) {
        const float* wi = s_q + (c0 + m) * d_k;
        float dot = 0.0f;
#pragma unroll
        for (int s = 0; s < MAX_DK_SLICE; ++s) {
          const int d = ty + s * TY_ROWS;
          if (d < d_k) dot += wi[d] * state_reg[s];
        }
        s_red[(m * TY_ROWS + ty) * DV_TILE + tx] = dot;
      }
      __syncthreads();
      if (tid < rem * DV_TILE) {
        const int m = tid / DV_TILE;
        const int cx = tid % DV_TILE;
        float w_dot_s = 0.0f;
#pragma unroll
        for (int r = 0; r < TY_ROWS; ++r) {
          w_dot_s += s_red[(m * TY_ROWS + r) * DV_TILE + cx];
        }
        s_vtile[(c0 + m) * DV_TILE + cx] -= w_dot_s;
      }
      __syncthreads();
    }

    // 6c. Write output o = s_o_inter + s_qk @ v_new
    for (int idx = tid; idx < chunk_len * DV_TILE; idx += blockDim.x) {
      const int i = idx / DV_TILE;
      const int cx = idx % DV_TILE;
      const int gcol = v_base + cx;
      if (gcol < d_v) {
        float o_val = s_o_inter[idx];
        for (int j = 0; j <= i; ++j) {
          o_val += s_qk[i * CHUNK + j] * s_vtile[j * DV_TILE + cx];
        }
        const int64_t hv_off = static_cast<int64_t>(b * seq_len + (t0 + i)) * h_v + hv;
        o[hv_off * d_v + gcol] = __float2bfloat16_rn(o_val);
      }
    }
    __syncthreads();

    // 6d. Scale v_new in-place by exp(g_end - g_cum[i]) and update state_reg[s]
    const float g_end = s_gcum[chunk_len - 1];
    const float chunk_decay = expf(g_end);
    for (int idx = tid; idx < chunk_len * DV_TILE; idx += blockDim.x) {
      const int i = idx / DV_TILE;
      s_vtile[idx] *= expf(g_end - s_gcum[i]);
    }
    __syncthreads();

    if (col_valid) {
#pragma unroll
      for (int s = 0; s < MAX_DK_SLICE; ++s) {
        const int d = ty + s * TY_ROWS;
        if (d < d_k) {
          float acc = state_reg[s] * chunk_decay;
          for (int i = 0; i < chunk_len; ++i) {
            acc += s_k[i * d_k + d] * s_vtile[i * DV_TILE + tx];
          }
          state_reg[s] = acc;
        }
      }
    }
    __syncthreads();
  }

  if (col_valid && store_final_state && ht != nullptr) {
#pragma unroll
    for (int s = 0; s < MAX_DK_SLICE; ++s) {
      const int d = ty + s * TY_ROWS;
      if (d < d_k) {
        ht[state_base + d * d_v + col] = state_reg[s];
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

constexpr size_t kGdnScratchBytes = 32ULL * 1024ULL * 1024ULL;

struct GdnScratchState {
  std::once_flag init_once;
  void* ptr = nullptr;
  bool ready = false;
};

GdnScratchState& gdn_scratch_state() {
  static GdnScratchState st;
  return st;
}

template <int CHUNK>
__global__ void gdn_stage1_chunk_prep_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ q_norm_out,
    float* __restrict__ k_norm_out,
    float* __restrict__ w_out,
    float* __restrict__ u_out,
    float* __restrict__ qk_out,
    float* __restrict__ g_cum_out,
    int batch,
    int seq_len,
    int num_chunks,
    int h_k,
    int h_v,
    int d_k,
    int d_v,
    float scale,
    int use_qk_l2norm,
    int use_g,
    int use_beta_sigmoid) {
  const int c_idx = blockIdx.x;
  const int b = blockIdx.y;
  const int hv = blockIdx.z;
  const int t0 = c_idx * CHUNK;
  pdl_wait();
  if (b >= batch || hv >= h_v || t0 >= seq_len) {
    pdl_trigger();
    return;
  }

  const int chunk_len = min(CHUNK, seq_len - t0);
  const int gqa_rep = h_v / h_k;
  const int hk = hv / gqa_rep;
  const bool is_head_leader = ((hv % gqa_rep) == 0);
  const int tid = threadIdx.x;

  const int dk_pad = d_k + 8;
  const int dv_pad = d_v + 8;
  const int k_stride = (dk_pad > dv_pad) ? dk_pad : dv_pad;
  constexpr int CHUNK_PAD = CHUNK + 8;

  extern __shared__ float smem[];
  float* s_q = smem;                                 // [CHUNK * k_stride], also holds s_v for U
  float* s_k = s_q + CHUNK * k_stride;               // [CHUNK * dk_pad]
  float* s_qk = s_k + CHUNK * dk_pad;                // [CHUNK * CHUNK_PAD]
  float* s_T = s_qk + CHUNK * CHUNK_PAD;             // [CHUNK * CHUNK_PAD]
  float* s_gcum = s_T + CHUNK * CHUNK_PAD;           // [CHUNK]
  float* s_beta = s_gcum + CHUNK;                    // [CHUNK]
  float* s_wscale = s_beta + CHUNK;                  // [CHUNK]

  // 1. Load Q, K [chunk_len, d_k] + g_cum, beta
  for (int idx = tid; idx < chunk_len * d_k; idx += blockDim.x) {
    const int c = idx / d_k;
    const int d = idx - c * d_k;
    const int64_t qk_off = (static_cast<int64_t>(b * seq_len + (t0 + c)) * h_k + hk) * d_k + d;
    s_q[c * k_stride + d] = __bfloat162float(__ldg(&q[qk_off]));
    s_k[c * dk_pad + d] = __bfloat162float(__ldg(&k[qk_off]));
  }
  if (tid == 0) {
    float run_g = 0.0f;
    for (int c = 0; c < chunk_len; ++c) {
      const int64_t hv_off = static_cast<int64_t>(b * seq_len + (t0 + c)) * h_v + hv;
      run_g += (use_g && g != nullptr) ? g[hv_off] : 0.0f;
      s_gcum[c] = run_g;
      g_cum_out[hv_off] = run_g;
      float bv = (beta != nullptr) ? beta[hv_off] : 1.0f;
      if (use_beta_sigmoid) bv = 1.0f / (1.0f + expf(-bv));
      s_beta[c] = bv;
      s_wscale[c] = bv * expf(run_g);
    }
  }
  __syncthreads();

  // 2. L2-norm Q, K and emit q_norm, k_norm
  if (use_qk_l2norm) {
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_warps = blockDim.x >> 5;
    for (int c = warp_id; c < chunk_len; c += num_warps) {
      float q_sq = 0.0f;
      float k_sq = 0.0f;
      for (int d = lane; d < d_k; d += 32) {
        const float qv = s_q[c * k_stride + d];
        const float kv = s_k[c * dk_pad + d];
        q_sq += qv * qv;
        k_sq += kv * kv;
      }
      const float q_mul = rsqrtf(gd_warp_sum(q_sq) + 1e-6f) * scale;
      const float k_mul = rsqrtf(gd_warp_sum(k_sq) + 1e-6f);
      for (int d = lane; d < d_k; d += 32) {
        const float qn = s_q[c * k_stride + d] * q_mul;
        const float kn = s_k[c * dk_pad + d] * k_mul;
        s_q[c * k_stride + d] = qn;
        s_k[c * dk_pad + d] = kn;
        if (is_head_leader) {
          const int64_t qk_off = (static_cast<int64_t>(b * seq_len + (t0 + c)) * h_k + hk) * d_k + d;
          q_norm_out[qk_off] = qn;
          k_norm_out[qk_off] = kn;
        }
      }
    }
  } else {
    for (int idx = tid; idx < chunk_len * d_k; idx += blockDim.x) {
      const int c = idx / d_k;
      const int d = idx - c * d_k;
      const float qn = s_q[c * k_stride + d] * scale;
      s_q[c * k_stride + d] = qn;
      if (is_head_leader) {
        const int64_t qk_off = (static_cast<int64_t>(b * seq_len + (t0 + c)) * h_k + hk) * d_k + d;
        q_norm_out[qk_off] = qn;
        k_norm_out[qk_off] = s_k[c * dk_pad + d];
      }
    }
  }
  __syncthreads();

  // 3. Intra-chunk QK^T and A = lower(beta * dg * K K^T)
  for (int ij = tid; ij < CHUNK * CHUNK; ij += blockDim.x) {
    const int i = ij / CHUNK;
    const int j = ij & (CHUNK - 1);
    float qk_val = 0.0f;
    float t_val = 0.0f;
    if (i < chunk_len && j <= i) {
      float qkd = 0.0f;
      float kkd = 0.0f;
      const float* qi = s_q + i * k_stride;
      const float* ki = s_k + i * dk_pad;
      const float* kj = s_k + j * dk_pad;
      for (int d = 0; d < d_k; ++d) {
        qkd += qi[d] * kj[d];
        if (j < i) kkd += ki[d] * kj[d];
      }
      const float dg = expf(s_gcum[i] - s_gcum[j]);
      qk_val = qkd * dg;
      t_val = (j < i) ? (s_beta[i] * dg * kkd) : 1.0f;
    }
    s_qk[i * CHUNK_PAD + j] = qk_val;
    s_T[i * CHUNK_PAD + j] = t_val;
  }
  __syncthreads();

  // 4. Invert T = (I + A)^{-1} on CHUNK x CHUNK (16x16) in 1 warp (conflict-free!)
  if (tid < 32) {
    const int j = tid;
    for (int i = 1; i < chunk_len; ++i) {
      float val = (j == i) ? 1.0f : ((j < chunk_len) ? s_T[i * CHUNK_PAD + j] : 0.0f);
      if (j < i) {
        float sum = 0.0f;
        for (int m = j; m < i; ++m) {
          sum -= s_T[i * CHUNK_PAD + m] * s_T[m * CHUNK_PAD + j];
        }
        val = sum;
      }
      __syncwarp();
      if (j < i) s_T[i * CHUNK_PAD + j] = val;
      __syncwarp();
    }
  }
  __syncthreads();

  // 5. Write qk_out and W = s_T @ diag(s_wscale) @ s_k -> w_out
  const int64_t qk_chunk_base = (static_cast<int64_t>(b * num_chunks + c_idx) * h_v + hv) * CHUNK * CHUNK;
  for (int ij = tid; ij < CHUNK * CHUNK; ij += blockDim.x) {
    const int i = ij / CHUNK;
    const int j = ij & (CHUNK - 1);
    qk_out[qk_chunk_base + ij] = s_qk[i * CHUNK_PAD + j];
  }
  for (int idx = tid; idx < chunk_len * d_k; idx += blockDim.x) {
    const int i = idx / d_k;
    const int d = idx - i * d_k;
    float w_val = 0.0f;
    for (int j = 0; j <= i; ++j) {
      w_val += s_T[i * CHUNK_PAD + j] * s_wscale[j] * s_k[j * dk_pad + d];
    }
    const int64_t w_off = (static_cast<int64_t>(b * seq_len + (t0 + i)) * h_v + hv) * d_k + d;
    w_out[w_off] = w_val;
  }
  __syncthreads();

  // 6. Load beta * V into s_q (reused) and compute U = s_T @ (beta * V) -> u_out
  for (int idx = tid; idx < chunk_len * d_v; idx += blockDim.x) {
    const int c = idx / d_v;
    const int d = idx - c * d_v;
    const int64_t v_off = (static_cast<int64_t>(b * seq_len + (t0 + c)) * h_v + hv) * d_v + d;
    s_q[c * k_stride + d] = s_beta[c] * __bfloat162float(__ldg(&v[v_off]));
  }
  __syncthreads();
  for (int idx = tid; idx < chunk_len * d_v; idx += blockDim.x) {
    const int i = idx / d_v;
    const int d = idx - i * d_v;
    float u_val = 0.0f;
    for (int j = 0; j <= i; ++j) {
      u_val += s_T[i * CHUNK_PAD + j] * s_q[j * k_stride + d];
    }
    const int64_t u_off = (static_cast<int64_t>(b * seq_len + (t0 + i)) * h_v + hv) * d_v + d;
    u_out[u_off] = u_val;
  }
  __syncthreads();
  pdl_trigger();
}

template <int CHUNK, int DV_TILE>
__global__ void gdn_stage2_state_scan_kernel(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ w_buf,
    const float* __restrict__ u_buf,
    const float* __restrict__ qk_buf,
    const float* __restrict__ g_cum,
    const float* __restrict__ h0,
    __nv_bfloat16* __restrict__ o,
    float* __restrict__ ht,
    int batch,
    int seq_len,
    int num_chunks,
    int h_k,
    int h_v,
    int d_k,
    int d_v,
    int store_final_state) {
  pdl_wait();
  const int b = blockIdx.x;
  const int hv = blockIdx.y;
  const int v_base = blockIdx.z * DV_TILE;
  if (b >= batch || hv >= h_v || v_base >= d_v) {
    pdl_trigger();
    return;
  }

  const int hk = hv / (h_v / h_k);
  const int tid = threadIdx.x;  // 128 threads: tx=0..7, ty=0..15
  const int tx = tid & (DV_TILE - 1);
  const int ty = tid >> 3;
  constexpr int TY_ROWS = 16;
  constexpr int MAX_DK_SLICE = 8;
  const int col = v_base + tx;
  const bool col_valid = (col < d_v);
  const int state_base = (b * h_v + hv) * d_k * d_v;

  const int dk_pad = d_k + 8;
  constexpr int CHUNK_PAD = CHUNK + 8;

  extern __shared__ float smem[];
  float* s_q = smem;                                       // [CHUNK * dk_pad]
  float* s_k = s_q + CHUNK * dk_pad;                       // [CHUNK * dk_pad]
  float* s_w = s_k + CHUNK * dk_pad;                       // [CHUNK * dk_pad]
  float* s_u = s_w + CHUNK * dk_pad;                       // [CHUNK * DV_TILE] (also v_new)
  float* s_qk = s_u + CHUNK * DV_TILE;                     // [CHUNK * CHUNK_PAD]
  float* s_o_inter = s_qk + CHUNK * CHUNK_PAD;             // [CHUNK * DV_TILE]
  float* s_red_q = s_o_inter + CHUNK * DV_TILE;            // [8 * TY_ROWS * DV_TILE]
  float* s_red_w = s_red_q + 8 * TY_ROWS * DV_TILE;        // [8 * TY_ROWS * DV_TILE]
  float* s_gcum = s_red_w + 8 * TY_ROWS * DV_TILE;         // [CHUNK]

  float state_reg[MAX_DK_SLICE];
#pragma unroll
  for (int s = 0; s < MAX_DK_SLICE; ++s) {
    const int d = ty + s * TY_ROWS;
    if (col_valid && d < d_k && h0 != nullptr) {
      state_reg[s] = h0[state_base + d * d_v + col];
    } else {
      state_reg[s] = 0.0f;
    }
  }

  for (int c_idx = 0; c_idx < num_chunks; ++c_idx) {
    const int t0 = c_idx * CHUNK;
    const int chunk_len = min(CHUNK, seq_len - t0);

    // 1. Load precomputed q_norm, k_norm, w_buf, u_buf, qk_buf, g_cum
    if ((d_k & 3) == 0) {
      const int d4 = d_k >> 2;
      for (int idx4 = tid; idx4 < chunk_len * d4; idx4 += blockDim.x) {
        const int c = idx4 / d4;
        const int d = (idx4 - c * d4) << 2;
        const int64_t qk_off = (static_cast<int64_t>(b * seq_len + (t0 + c)) * h_k + hk) * d_k + d;
        const int64_t w_off = (static_cast<int64_t>(b * seq_len + (t0 + c)) * h_v + hv) * d_k + d;
        const float4 qv = *reinterpret_cast<const float4*>(q_norm + qk_off);
        const float4 kv = *reinterpret_cast<const float4*>(k_norm + qk_off);
        const float4 wv = *reinterpret_cast<const float4*>(w_buf + w_off);
        *reinterpret_cast<float4*>(s_q + c * dk_pad + d) = qv;
        *reinterpret_cast<float4*>(s_k + c * dk_pad + d) = kv;
        *reinterpret_cast<float4*>(s_w + c * dk_pad + d) = wv;
      }
    } else {
      for (int idx = tid; idx < chunk_len * d_k; idx += blockDim.x) {
        const int c = idx / d_k;
        const int d = idx - c * d_k;
        const int64_t qk_off = (static_cast<int64_t>(b * seq_len + (t0 + c)) * h_k + hk) * d_k + d;
        const int64_t w_off = (static_cast<int64_t>(b * seq_len + (t0 + c)) * h_v + hv) * d_k + d;
        s_q[c * dk_pad + d] = q_norm[qk_off];
        s_k[c * dk_pad + d] = k_norm[qk_off];
        s_w[c * dk_pad + d] = w_buf[w_off];
      }
    }
    for (int idx = tid; idx < chunk_len * DV_TILE; idx += blockDim.x) {
      const int c = idx / DV_TILE;
      const int cx = idx & (DV_TILE - 1);
      const int gcol = v_base + cx;
      if (gcol < d_v) {
        const int64_t u_off = (static_cast<int64_t>(b * seq_len + (t0 + c)) * h_v + hv) * d_v + gcol;
        s_u[idx] = u_buf[u_off];
      } else {
        s_u[idx] = 0.0f;
      }
    }
    const int64_t qk_chunk_base = (static_cast<int64_t>(b * num_chunks + c_idx) * h_v + hv) * CHUNK * CHUNK;
    for (int ij = tid; ij < CHUNK * CHUNK; ij += blockDim.x) {
      const int i = ij / CHUNK;
      const int j = ij & (CHUNK - 1);
      s_qk[i * CHUNK_PAD + j] = qk_buf[qk_chunk_base + ij];
    }
    if (tid < chunk_len) {
      const int64_t hv_off = static_cast<int64_t>(b * seq_len + (t0 + tid)) * h_v + hv;
      s_gcum[tid] = g_cum[hv_off];
    }
    __syncthreads();

    // 2. Fused Q @ State (o_inter) and W @ State (v_new = u - w_dot_s)
    for (int c0 = 0; c0 < chunk_len; c0 += 8) {
      const int rem = min(8, chunk_len - c0);
      for (int m = 0; m < rem; ++m) {
        const float* qr = s_q + (c0 + m) * dk_pad;
        const float* wr = s_w + (c0 + m) * dk_pad;
        float dq = 0.0f;
        float dw = 0.0f;
#pragma unroll
        for (int s = 0; s < MAX_DK_SLICE; ++s) {
          const int d = ty + s * TY_ROWS;
          if (d < d_k) {
            dq += qr[d] * state_reg[s];
            dw += wr[d] * state_reg[s];
          }
        }
        s_red_q[(m * TY_ROWS + ty) * DV_TILE + tx] = dq;
        s_red_w[(m * TY_ROWS + ty) * DV_TILE + tx] = dw;
      }
      __syncthreads();
      if (tid < rem * DV_TILE) {
        const int m = tid / DV_TILE;
        const int cx = tid & (DV_TILE - 1);
        float tot_q = 0.0f;
        float tot_w = 0.0f;
#pragma unroll
        for (int r = 0; r < TY_ROWS; ++r) {
          tot_q += s_red_q[(m * TY_ROWS + r) * DV_TILE + cx];
          tot_w += s_red_w[(m * TY_ROWS + r) * DV_TILE + cx];
        }
        const int c = c0 + m;
        s_o_inter[c * DV_TILE + cx] = expf(s_gcum[c]) * tot_q;
        s_u[c * DV_TILE + cx] -= tot_w;  // s_u now holds v_new
      }
      __syncthreads();
    }

    // 3. Emit o = o_inter + s_qk @ v_new, scale v_new for state update, and update state_reg
    const float g_end = s_gcum[chunk_len - 1];
    const float chunk_decay = expf(g_end);
    for (int idx = tid; idx < chunk_len * DV_TILE; idx += blockDim.x) {
      const int i = idx / DV_TILE;
      const int cx = idx & (DV_TILE - 1);
      const int gcol = v_base + cx;
      if (gcol < d_v) {
        float o_val = s_o_inter[idx];
        for (int j = 0; j <= i; ++j) {
          o_val += s_qk[i * CHUNK_PAD + j] * s_u[j * DV_TILE + cx];
        }
        const int64_t hv_off = static_cast<int64_t>(b * seq_len + (t0 + i)) * h_v + hv;
        o[hv_off * d_v + gcol] = __float2bfloat16_rn(o_val);
      }
    }
    for (int idx = tid; idx < chunk_len * DV_TILE; idx += blockDim.x) {
      const int i = idx / DV_TILE;
      s_u[idx] *= expf(g_end - s_gcum[i]);
    }
    __syncthreads();

    if (col_valid) {
#pragma unroll
      for (int s = 0; s < MAX_DK_SLICE; ++s) {
        const int d = ty + s * TY_ROWS;
        if (d < d_k) {
          float acc = state_reg[s] * chunk_decay;
          for (int i = 0; i < chunk_len; ++i) {
            acc += s_k[i * dk_pad + d] * s_u[i * DV_TILE + tx];
          }
          state_reg[s] = acc;
        }
      }
    }
    __syncthreads();
  }

  if (col_valid && store_final_state && ht != nullptr) {
#pragma unroll
    for (int s = 0; s < MAX_DK_SLICE; ++s) {
      const int d = ty + s * TY_ROWS;
      if (d < d_k) {
        ht[state_base + d * d_v + col] = state_reg[s];
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

__device__ __forceinline__ uint32_t gdn_su32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint32_t gdn_pk_bf2(float a, float b) {
  __nv_bfloat162 x = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&x);
}
__device__ __forceinline__ void gdn_ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(gdn_su32(p)));
}
__device__ __forceinline__ void gdn_ldsm_x4_t(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(gdn_su32(p)));
}
__device__ __forceinline__ void gdn_mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(128) gdn_stage2_mma16_kernel(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ w_buf,
    const float* __restrict__ u_buf,
    const float* __restrict__ qk_buf,
    const float* __restrict__ g_cum,
    const float* __restrict__ h0,
    __nv_bfloat16* __restrict__ o,
    float* __restrict__ ht,
    int batch,
    int seq_len,
    int num_chunks,
    int h_k,
    int h_v,
    int d_k,
    int d_v,
    int store_final_state) {
  pdl_wait();
  constexpr int CHUNK = 16;
  constexpr int DV_TILE = 16;
  constexpr int DK_PAD = 136;
  constexpr int CHUNK_PAD = 24;

  const int b = blockIdx.x;
  const int hv = blockIdx.y;
  const int v_base = blockIdx.z * DV_TILE;
  if (b >= batch || hv >= h_v || v_base >= d_v) {
    pdl_trigger();
    return;
  }

  const int hk = hv / (h_v / h_k);
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r_lo = lane >> 2;
  const int c_lo = (lane & 3) * 2;
  const int state_base = (b * h_v + hv) * d_k * d_v;

  __shared__ __nv_bfloat16 s_q[CHUNK][DK_PAD];
  __shared__ __nv_bfloat16 s_wk[CHUNK][DK_PAD];
  __shared__ __nv_bfloat16 s_vnew[DV_TILE][CHUNK_PAD];
  __shared__ float s_u[CHUNK][DV_TILE + 4];
  __shared__ float s_qk[CHUNK][CHUNK + 4];
  __shared__ float s_red[4][DV_TILE][CHUNK + 4];
  __shared__ float s_gcum[CHUNK];

  float h[2][2][4];
#pragma unroll
  for (int k2 = 0; k2 < 2; ++k2) {
#pragma unroll
    for (int n2 = 0; n2 < 2; ++n2) {
      const int dv0 = v_base + r_lo;
      const int dk0 = warp * 32 + k2 * 16 + n2 * 8 + c_lo;
      if (h0 != nullptr && dk0 + 1 < d_k) {
        h[k2][n2][0] = (dv0 < d_v) ? h0[state_base + dk0 * d_v + dv0] : 0.f;
        h[k2][n2][1] = (dv0 < d_v) ? h0[state_base + (dk0 + 1) * d_v + dv0] : 0.f;
        h[k2][n2][2] = (dv0 + 8 < d_v) ? h0[state_base + dk0 * d_v + dv0 + 8] : 0.f;
        h[k2][n2][3] = (dv0 + 8 < d_v) ? h0[state_base + (dk0 + 1) * d_v + dv0 + 8] : 0.f;
      } else {
        h[k2][n2][0] = h[k2][n2][1] = h[k2][n2][2] = h[k2][n2][3] = 0.f;
      }
    }
  }

  const int d4 = d_k >> 2;
  for (int c_idx = 0; c_idx < num_chunks; ++c_idx) {
    const int t0 = c_idx * CHUNK;
    const int chunk_len = min(CHUNK, seq_len - t0);

    for (int idx4 = tid; idx4 < CHUNK * d4; idx4 += 128) {
      const int c = idx4 / d4;
      const int d = (idx4 - c * d4) << 2;
      if (c < chunk_len) {
        const int64_t q_off = (static_cast<int64_t>(b * seq_len + (t0 + c)) * h_k + hk) * d_k + d;
        const int64_t w_off = (static_cast<int64_t>(b * seq_len + (t0 + c)) * h_v + hv) * d_k + d;
        const float4 qv = *reinterpret_cast<const float4*>(q_norm + q_off);
        const float4 wv = *reinterpret_cast<const float4*>(w_buf + w_off);
        *reinterpret_cast<__nv_bfloat162*>(&s_q[c][d]) = __floats2bfloat162_rn(qv.x, qv.y);
        *reinterpret_cast<__nv_bfloat162*>(&s_q[c][d + 2]) = __floats2bfloat162_rn(qv.z, qv.w);
        *reinterpret_cast<__nv_bfloat162*>(&s_wk[c][d]) = __floats2bfloat162_rn(wv.x, wv.y);
        *reinterpret_cast<__nv_bfloat162*>(&s_wk[c][d + 2]) = __floats2bfloat162_rn(wv.z, wv.w);
      } else {
        *reinterpret_cast<uint2*>(&s_q[c][d]) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&s_wk[c][d]) = make_uint2(0u, 0u);
      }
    }
    for (int idx = tid; idx < chunk_len * DV_TILE; idx += 128) {
      const int c = idx >> 4;
      const int cx = idx & 15;
      const int gcol = v_base + cx;
      s_u[c][cx] = (gcol < d_v) ? u_buf[(static_cast<int64_t>(b * seq_len + (t0 + c)) * h_v + hv) * d_v + gcol] : 0.f;
    }
    const int64_t qk_chunk_base = (static_cast<int64_t>(b * num_chunks + c_idx) * h_v + hv) * CHUNK * CHUNK;
    for (int ij = tid; ij < CHUNK * CHUNK; ij += 128) {
      s_qk[ij >> 4][ij & 15] = qk_buf[qk_chunk_base + ij];
    }
    if (tid < chunk_len) {
      s_gcum[tid] = g_cum[static_cast<int64_t>(b * seq_len + (t0 + tid)) * h_v + hv];
    }
    __syncthreads();

    uint32_t a_s[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      a_s[k2][0] = gdn_pk_bf2(h[k2][0][0], h[k2][0][1]);
      a_s[k2][1] = gdn_pk_bf2(h[k2][0][2], h[k2][0][3]);
      a_s[k2][2] = gdn_pk_bf2(h[k2][1][0], h[k2][1][1]);
      a_s[k2][3] = gdn_pk_bf2(h[k2][1][2], h[k2][1][3]);
    }

    float pw0[4] = {}, pw1[4] = {};
    float pq0[4] = {}, pq1[4] = {};
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      const int dk_base = warp * 32 + k2 * 16;
      uint32_t bw[4], bq[4];
      gdn_ldsm_x4(bw, &s_wk[lane & 15][dk_base + ((lane >> 4) << 3)]);
      gdn_mma16816(pw0, a_s[k2], bw[0], bw[2]);
      gdn_mma16816(pw1, a_s[k2], bw[1], bw[3]);

      gdn_ldsm_x4(bq, &s_q[lane & 15][dk_base + ((lane >> 4) << 3)]);
      gdn_mma16816(pq0, a_s[k2], bq[0], bq[2]);
      gdn_mma16816(pq1, a_s[k2], bq[1], bq[3]);
    }
    *reinterpret_cast<float2*>(&s_red[warp][r_lo][c_lo]) = make_float2(pw0[0], pw0[1]);
    *reinterpret_cast<float2*>(&s_red[warp][r_lo + 8][c_lo]) = make_float2(pw0[2], pw0[3]);
    *reinterpret_cast<float2*>(&s_red[warp][r_lo][8 + c_lo]) = make_float2(pw1[0], pw1[1]);
    *reinterpret_cast<float2*>(&s_red[warp][r_lo + 8][8 + c_lo]) = make_float2(pw1[2], pw1[3]);
    __syncthreads();

    for (int idx = tid; idx < chunk_len * DV_TILE; idx += 128) {
      const int t = idx >> 4;
      const int dvx = idx & 15;
      s_u[t][dvx] -= (s_red[0][dvx][t] + s_red[1][dvx][t] + s_red[2][dvx][t] + s_red[3][dvx][t]);
    }
    __syncthreads();

    *reinterpret_cast<float2*>(&s_red[warp][r_lo][c_lo]) = make_float2(pq0[0], pq0[1]);
    *reinterpret_cast<float2*>(&s_red[warp][r_lo + 8][c_lo]) = make_float2(pq0[2], pq0[3]);
    *reinterpret_cast<float2*>(&s_red[warp][r_lo][8 + c_lo]) = make_float2(pq1[0], pq1[1]);
    *reinterpret_cast<float2*>(&s_red[warp][r_lo + 8][8 + c_lo]) = make_float2(pq1[2], pq1[3]);
    for (int idx4 = tid; idx4 < CHUNK * d4; idx4 += 128) {
      const int c = idx4 / d4;
      const int d = (idx4 - c * d4) << 2;
      if (c < chunk_len) {
        const int64_t k_off = (static_cast<int64_t>(b * seq_len + (t0 + c)) * h_k + hk) * d_k + d;
        const float4 kv = *reinterpret_cast<const float4*>(k_norm + k_off);
        *reinterpret_cast<__nv_bfloat162*>(&s_wk[c][d]) = __floats2bfloat162_rn(kv.x, kv.y);
        *reinterpret_cast<__nv_bfloat162*>(&s_wk[c][d + 2]) = __floats2bfloat162_rn(kv.z, kv.w);
      } else {
        *reinterpret_cast<uint2*>(&s_wk[c][d]) = make_uint2(0u, 0u);
      }
    }
    __syncthreads();

    const float g_end = s_gcum[chunk_len - 1];
    const float chunk_decay = expf(g_end);
    for (int idx = tid; idx < CHUNK * DV_TILE; idx += 128) {
      const int i = idx >> 4;
      const int dvx = idx & 15;
      if (i < chunk_len) {
        const int gcol = v_base + dvx;
        if (gcol < d_v) {
          const float tot_q = s_red[0][dvx][i] + s_red[1][dvx][i] + s_red[2][dvx][i] + s_red[3][dvx][i];
          float o_val = expf(s_gcum[i]) * tot_q;
          for (int j = 0; j <= i; ++j) {
            o_val += s_qk[i][j] * s_u[j][dvx];
          }
          o[(static_cast<int64_t>(b * seq_len + (t0 + i)) * h_v + hv) * d_v + gcol] = __float2bfloat16_rn(o_val);
        }
        s_vnew[dvx][i] = __float2bfloat16_rn(s_u[i][dvx] * expf(g_end - s_gcum[i]));
      } else {
        s_vnew[dvx][i] = __float2bfloat16_rn(0.0f);
      }
    }
    __syncthreads();

#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
#pragma unroll
      for (int n2 = 0; n2 < 2; ++n2) {
#pragma unroll
        for (int e = 0; e < 4; ++e) h[k2][n2][e] *= chunk_decay;
      }
    }
    uint32_t av[4];
    gdn_ldsm_x4(av, &s_vnew[lane & 15][(lane >> 4) << 3]);
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      const int dk_base = warp * 32 + k2 * 16;
      uint32_t bk[4];
      gdn_ldsm_x4_t(bk, &s_wk[lane & 15][dk_base + ((lane >> 4) << 3)]);
      gdn_mma16816(h[k2][0], av, bk[0], bk[1]);
      gdn_mma16816(h[k2][1], av, bk[2], bk[3]);
    }
    __syncthreads();
  }

  if (store_final_state && ht != nullptr) {
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
#pragma unroll
      for (int n2 = 0; n2 < 2; ++n2) {
        const int dv0 = v_base + r_lo;
        const int dk0 = warp * 32 + k2 * 16 + n2 * 8 + c_lo;
        if (dk0 + 1 < d_k) {
          if (dv0 < d_v) {
            ht[state_base + dk0 * d_v + dv0] = h[k2][n2][0];
            ht[state_base + (dk0 + 1) * d_v + dv0] = h[k2][n2][1];
          }
          if (dv0 + 8 < d_v) {
            ht[state_base + dk0 * d_v + dv0 + 8] = h[k2][n2][2];
            ht[state_base + (dk0 + 1) * d_v + dv0 + 8] = h[k2][n2][3];
          }
        }
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

}  // namespace

void init_gdn_scratch_workspace(int device_id) {
  auto& st = gdn_scratch_state();
  std::call_once(st.init_once, [device_id, &st]() {
    if (device_id >= 0) (void)cudaSetDevice(device_id);
    if (cudaMalloc(&st.ptr, kGdnScratchBytes) == cudaSuccess) {
      st.ready = true;
    } else {
      st.ptr = nullptr;
    }
  });
}

cudaError_t launch_laser_gated_deltanet_rec_sm120(
    const void* q_ptr,
    const void* k_ptr,
    const void* v_ptr,
    const void* g_ptr,
    const void* beta_ptr,
    const void* h0_ptr,
    void* o_ptr,
    void* ht_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream) {
  if (meta.batch <= 0 || meta.seq_len <= 0 || meta.h_k <= 0 || meta.h_v <= 0 ||
      (meta.h_v % meta.h_k) != 0 || meta.d_k <= 0 || meta.d_v <= 0 || meta.d_k > 256) {
    return cudaErrorInvalidValue;
  }

  const float scale = (meta.scale > 0.0f) ? meta.scale : (1.0f / sqrtf(static_cast<float>(meta.d_k)));

  if (meta.seq_len > 32 && meta.d_k <= 128 && meta.d_v <= 128) {
    constexpr int CHUNK = 16;
    constexpr int DV_TILE = 8;
    constexpr int TY_ROWS = 16;
    constexpr int threads = 128;
    const int num_chunks = (meta.seq_len + CHUNK - 1) / CHUNK;

    auto align256 = [](size_t x) -> size_t { return (x + 255ULL) & ~255ULL; };
    const size_t qk_norm_elems = static_cast<size_t>(meta.batch) * meta.seq_len * meta.h_k * meta.d_k;
    const size_t w_elems = static_cast<size_t>(meta.batch) * meta.seq_len * meta.h_v * meta.d_k;
    const size_t u_elems = static_cast<size_t>(meta.batch) * meta.seq_len * meta.h_v * meta.d_v;
    const size_t qk_buf_elems = static_cast<size_t>(meta.batch) * num_chunks * meta.h_v * CHUNK * CHUNK;
    const size_t g_elems = static_cast<size_t>(meta.batch) * meta.seq_len * meta.h_v;

    const size_t off_qn = 0;
    const size_t off_kn = align256(off_qn + qk_norm_elems * sizeof(float));
    const size_t off_w = align256(off_kn + qk_norm_elems * sizeof(float));
    const size_t off_u = align256(off_w + w_elems * sizeof(float));
    const size_t off_qk = align256(off_u + u_elems * sizeof(float));
    const size_t off_g = align256(off_qk + qk_buf_elems * sizeof(float));
    const size_t total_scratch = align256(off_g + g_elems * sizeof(float));

    auto& gdn_st = gdn_scratch_state();
    if (!gdn_st.ready) {
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      if (cudaStreamGetCaptureInfo(stream, &cap, nullptr) == cudaSuccess &&
          cap == cudaStreamCaptureStatusNone) {
        init_gdn_scratch_workspace(0);
      }
    }

    if (gdn_st.ready && gdn_st.ptr != nullptr && total_scratch <= kGdnScratchBytes) {
      auto* base = static_cast<char*>(gdn_st.ptr);
      float* q_norm_ptr = reinterpret_cast<float*>(base + off_qn);
      float* k_norm_ptr = reinterpret_cast<float*>(base + off_kn);
      float* w_ptr = reinterpret_cast<float*>(base + off_w);
      float* u_ptr = reinterpret_cast<float*>(base + off_u);
      float* qk_ptr = reinterpret_cast<float*>(base + off_qk);
      float* g_cum_ptr = reinterpret_cast<float*>(base + off_g);

      const int dk_pad = meta.d_k + 8;
      const int dv_pad = meta.d_v + 8;
      const int k_stride = (dk_pad > dv_pad) ? dk_pad : dv_pad;
      constexpr int CHUNK_PAD = CHUNK + 8;

      dim3 grid1(num_chunks, meta.batch, meta.h_v);
      const size_t smem1 =
          static_cast<size_t>(CHUNK * k_stride + CHUNK * dk_pad + 2 * CHUNK * CHUNK_PAD + 3 * CHUNK) *
          sizeof(float);
      cudaError_t err = launch_with_pdl(
          gdn_stage1_chunk_prep_kernel<CHUNK>, grid1, dim3(threads), smem1, stream, meta.use_pdl,
          static_cast<const __nv_bfloat16*>(q_ptr),
          static_cast<const __nv_bfloat16*>(k_ptr),
          static_cast<const __nv_bfloat16*>(v_ptr),
          static_cast<const float*>(g_ptr),
          static_cast<const float*>(beta_ptr),
          q_norm_ptr, k_norm_ptr, w_ptr, u_ptr, qk_ptr, g_cum_ptr,
          meta.batch, meta.seq_len, num_chunks, meta.h_k, meta.h_v, meta.d_k, meta.d_v,
          scale, meta.use_qk_l2norm, meta.use_g, meta.use_beta_sigmoid);
      if (err != cudaSuccess) return err;

      if (meta.d_k == 128) {
        dim3 grid_mma(meta.batch, meta.h_v, (meta.d_v + 15) / 16);
        return launch_with_pdl(
            gdn_stage2_mma16_kernel, grid_mma, dim3(threads), 0, stream, meta.use_pdl,
            q_norm_ptr, k_norm_ptr, w_ptr, u_ptr, qk_ptr, g_cum_ptr,
            static_cast<const float*>(h0_ptr),
            static_cast<__nv_bfloat16*>(o_ptr),
            static_cast<float*>(ht_ptr),
            meta.batch, meta.seq_len, num_chunks, meta.h_k, meta.h_v, meta.d_k, meta.d_v,
            meta.store_final_state);
      }

      dim3 grid2(meta.batch, meta.h_v, (meta.d_v + DV_TILE - 1) / DV_TILE);
      const size_t smem2 =
          static_cast<size_t>(3 * CHUNK * dk_pad + 2 * CHUNK * DV_TILE + CHUNK * CHUNK_PAD +
                              16 * TY_ROWS * DV_TILE + CHUNK) *
          sizeof(float);
      return launch_with_pdl(
          gdn_stage2_state_scan_kernel<CHUNK, DV_TILE>, grid2, dim3(threads), smem2, stream, meta.use_pdl,
          q_norm_ptr, k_norm_ptr, w_ptr, u_ptr, qk_ptr, g_cum_ptr,
          static_cast<const float*>(h0_ptr),
          static_cast<__nv_bfloat16*>(o_ptr),
          static_cast<float*>(ht_ptr),
          meta.batch, meta.seq_len, num_chunks, meta.h_k, meta.h_v, meta.d_k, meta.d_v,
          meta.store_final_state);
    }
  }

  if (meta.seq_len > 32 && meta.d_k <= 128) {
    constexpr int CHUNK = 32;
    constexpr int DV_TILE = 8;
    constexpr int TY_ROWS = 16;
    constexpr int threads = 128;
    dim3 grid(meta.batch, meta.h_v, (meta.d_v + DV_TILE - 1) / DV_TILE);
    const size_t chunk_smem_bytes =
        static_cast<size_t>(2 * CHUNK * meta.d_k + 2 * CHUNK * CHUNK +
                            2 * CHUNK * DV_TILE + 8 * TY_ROWS * DV_TILE + 3 * CHUNK) *
        sizeof(float);
    return launch_with_pdl(
        gated_deltanet_chunked_tiled_kernel<CHUNK, DV_TILE>,
        grid, dim3(threads), chunk_smem_bytes, stream, meta.use_pdl,
        static_cast<const __nv_bfloat16*>(q_ptr),
        static_cast<const __nv_bfloat16*>(k_ptr),
        static_cast<const __nv_bfloat16*>(v_ptr),
        static_cast<const float*>(g_ptr),
        static_cast<const float*>(beta_ptr),
        static_cast<const float*>(h0_ptr),
        static_cast<__nv_bfloat16*>(o_ptr),
        static_cast<float*>(ht_ptr),
        meta.batch, meta.seq_len, meta.h_k, meta.h_v, meta.d_k, meta.d_v,
        scale, meta.use_qk_l2norm, meta.use_g, meta.use_beta_sigmoid, meta.store_final_state);
  }

  int threads = 32;
  while (threads < meta.d_v && threads < 256) {
    threads <<= 1;
  }
  dim3 grid(meta.batch, meta.h_v);
  const size_t smem_bytes = static_cast<size_t>(2 * meta.d_k + threads) * sizeof(float);

  return launch_with_pdl(
      gated_deltanet_fused_recurrent_kernel,
      grid, dim3(threads), smem_bytes, stream, meta.use_pdl,
      static_cast<const __nv_bfloat16*>(q_ptr),
      static_cast<const __nv_bfloat16*>(k_ptr),
      static_cast<const __nv_bfloat16*>(v_ptr),
      static_cast<const float*>(g_ptr),
      static_cast<const float*>(beta_ptr),
      static_cast<const float*>(h0_ptr),
      static_cast<__nv_bfloat16*>(o_ptr),
      static_cast<float*>(ht_ptr),
      meta.batch, meta.seq_len, meta.h_k, meta.h_v, meta.d_k, meta.d_v,
      scale, meta.use_qk_l2norm, meta.use_g, meta.use_beta_sigmoid, meta.store_final_state);
}

}  // namespace laser_hal
