// SPDX-License-Identifier: Apache-2.0
// ATTRIBUTION: source_repo=https://github.com/infinigence/ApxInf.git commit=b6f0d9036d7383aa87540570a4cd50ca27c15d4d file=crates/apxinf-cuda-new/native/kernels/custom/attention.cuh symbol=apxinf::attention::kernels::segmented_attention_kernel license=Apache-2.0
// ATTRIBUTION: source_repo=https://github.com/infinigence/ApxInf.git commit=b6f0d9036d7383aa87540570a4cd50ca27c15d4d file=crates/apxinf-cuda-new/native/kernels/custom/attention.cuh symbol=apxinf::attention::kernels::attention_scores_softmax license=Apache-2.0
// ATTRIBUTION: source_repo=https://github.com/infinigence/ApxInf.git commit=b6f0d9036d7383aa87540570a4cd50ca27c15d4d file=crates/apxinf-cuda-new/native/kernels/custom/attention.cuh symbol=apxinf::attention::kernels::launch_segmented_attention license=Apache-2.0

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>
#include <mutex>

#include "attention.cuh"
#include "laser_pdl_helper.cuh"
#include "laser_sm120_kernels.h"

namespace laser_hal {

namespace {

template <class T>
__device__ inline float attn_to_float(T v) {
  return apxinf::attention::kernels::to_float(v);
}

template <class T>
__device__ inline T attn_from_float(float v) {
  return apxinf::attention::kernels::from_float<T>(v);
}

template <class T>
__device__ inline float2 load_pair_f32(const T* p) {
  return make_float2(attn_to_float(p[0]), attn_to_float(p[1]));
}

template <>
__device__ inline float2 load_pair_f32<__nv_bfloat16>(const __nv_bfloat16* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 3) == 0) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
  }
  return make_float2(__bfloat162float(p[0]), __bfloat162float(p[1]));
}

template <>
__device__ inline float2 load_pair_f32<__half>(const __half* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 3) == 0) {
    return __half22float2(*reinterpret_cast<const __half2*>(p));
  }
  return make_float2(__half2float(p[0]), __half2float(p[1]));
}

__device__ inline float warp_sum_32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

template <class T>
__device__ inline void resolve_kv_ptrs(
    int kv_pos,
    const T* __restrict__ key,
    const T* __restrict__ value,
    const T* __restrict__ key2,
    const T* __restrict__ value2,
    int kv_seg0_len,
    int kv2_stride,
    const RingSegmentDesc* __restrict__ ring_segments,
    int num_ring_segments,
    int kv_base_idx,
    int batch_or_seg,
    int kv_stride,
    int kv_head,
    int kv_heads,
    int head_dim,
    int use_bhsd,
    const T*& k_vec,
    const T*& v_vec) {
  if (key2 != nullptr && value2 != nullptr && kv_seg0_len > 0) {
    const bool in_seg0 = (kv_pos < kv_seg0_len);
    const T* k_src = in_seg0 ? key : key2;
    const T* v_src = in_seg0 ? value : value2;
    const int pos_seg = in_seg0 ? kv_pos : (kv_pos - kv_seg0_len);
    const int st_seg = in_seg0 ? kv_stride : kv2_stride;
    const int64_t kv_idx = use_bhsd
        ? (((static_cast<int64_t>(batch_or_seg) * kv_heads + kv_head) * st_seg + pos_seg) * head_dim)
        : ((static_cast<int64_t>(batch_or_seg * st_seg + pos_seg) * kv_heads + kv_head) * head_dim);
    k_vec = k_src + kv_idx;
    v_vec = v_src + kv_idx;
    return;
  }
  if (ring_segments != nullptr && num_ring_segments > 0) {
    int rem = kv_pos;
    for (int s = 0; s < num_ring_segments; ++s) {
      const int cnt = static_cast<int>(ring_segments[s].token_count);
      if (rem < cnt) {
        const uint32_t phys_tok = ring_segments[s].start_token + static_cast<uint32_t>(rem);
        if (key != nullptr && value != nullptr) {
          const int64_t kv_elem_off = use_bhsd
              ? (((static_cast<int64_t>(batch_or_seg) * kv_heads + kv_head) * kv_stride + phys_tok) * head_dim)
              : ((static_cast<int64_t>(kv_base_idx + phys_tok) * kv_heads + kv_head) * head_dim);
          k_vec = key + kv_elem_off;
          v_vec = value + kv_elem_off;
        } else {
          const T* seg_base = reinterpret_cast<const T*>(ring_segments[s].device_ptr);
          const int64_t kv_elem_offset = (static_cast<int64_t>(rem) * kv_heads + kv_head) * head_dim;
          k_vec = seg_base + kv_elem_offset;
          v_vec = seg_base + static_cast<int64_t>(cnt) * kv_heads * head_dim + kv_elem_offset;
        }
        return;
      }
      rem -= cnt;
    }
  }
  const int64_t kv_idx = use_bhsd
      ? (((static_cast<int64_t>(batch_or_seg) * kv_heads + kv_head) * kv_stride + kv_pos) * head_dim)
      : ((static_cast<int64_t>(kv_base_idx + kv_pos) * kv_heads + kv_head) * head_dim);
  k_vec = key + kv_idx;
  v_vec = value + kv_idx;
}

// Multi-warp Flash-Decoding & Split-KV online-softmax kernel supporting:
// - Fast register-resident 4-warp split-KV (head_dim <= 256, zero inner-loop barriers, vectorized loads)
// - Standard batched GQA (q_heads % kv_heads == 0) in BSHD or BHSD (layout_bhsd=1)
// - Variable-length segmented attention via cu_seqlens
// - Causal / sliding-window / banded masks
// - MultiSegmentRing non-contiguous KV segments (RingSegmentDesc[])
template <class T>
__global__ void flash_attn_online_softmax_kernel(
    const T* __restrict__ query,
    const T* __restrict__ key,
    const T* __restrict__ value,
    const T* __restrict__ key2,
    const T* __restrict__ value2,
    int kv_seg0_len,
    int kv2_stride,
    const uint32_t* __restrict__ cu_seqlens,
    const RingSegmentDesc* __restrict__ ring_segments,
    int num_ring_segments,
    T* __restrict__ output,
    int batch,
    int q_tokens,
    int kv_tokens,
    int kv_stride,
    int q_heads,
    int kv_heads,
    int head_dim,
    int segments,
    int causal,
    int window_size,
    int banded_width,
    int layout_bhsd,
    float scale) {
  const int q_head = blockIdx.y;
  const int q_local = blockIdx.x;
  const int batch_or_seg = blockIdx.z;
  pdl_wait();

  const int gqa_group = q_heads / kv_heads;
  const int kv_head = q_head / gqa_group;

  int q_global_idx = 0;
  int kv_base_idx = 0;
  int active_kv_len = kv_tokens;
  int q_len_this = q_tokens;

  if (cu_seqlens != nullptr && segments > 0) {
    if (batch_or_seg >= segments) {
      pdl_trigger();
      return;
    }
    const int begin = static_cast<int>(cu_seqlens[batch_or_seg]);
    const int end = static_cast<int>(cu_seqlens[batch_or_seg + 1]);
    q_len_this = end - begin;
    if (q_local >= q_len_this) {
      pdl_trigger();
      return;
    }
    q_global_idx = begin + q_local;
    kv_base_idx = begin;
    active_kv_len = q_len_this;
  } else {
    if (batch_or_seg >= batch || q_local >= q_tokens) {
      pdl_trigger();
      return;
    }
    q_global_idx = batch_or_seg * q_tokens + q_local;
    kv_base_idx = batch_or_seg * kv_stride;
  }

  // If MultiSegmentRing descriptors are active (and not 2-seg direct), total KV length is sum of segment token counts
  int ring_total_kv = 0;
  if (!(key2 != nullptr && value2 != nullptr && kv_seg0_len > 0) &&
      ring_segments != nullptr && num_ring_segments > 0) {
    for (int s = 0; s < num_ring_segments; ++s) {
      ring_total_kv += static_cast<int>(ring_segments[s].token_count);
    }
    active_kv_len = ring_total_kv;
  }

  // Causal/window/banded range bounds over [0, active_kv_len)
  const int query_pos = (cu_seqlens != nullptr) ? q_local : (active_kv_len - q_len_this + q_local);
  int kv_begin = 0;
  int kv_end = active_kv_len;
  if (causal) {
    kv_end = min(kv_end, query_pos + 1);
  }
  if (window_size > 0) {
    kv_begin = max(kv_begin, query_pos - window_size + 1);
  }
  if (banded_width > 0) {
    kv_begin = max(kv_begin, query_pos - banded_width);
    kv_end = min(kv_end, query_pos + banded_width + 1);
  }

  const bool use_bhsd = (layout_bhsd != 0) && !(cu_seqlens != nullptr && segments > 0);
  const T* q_ptr = use_bhsd
      ? (query + (((static_cast<int64_t>(batch_or_seg) * q_heads + q_head) * q_tokens + q_local) * head_dim))
      : (query + (static_cast<int64_t>(q_global_idx) * q_heads + q_head) * head_dim);
  T* o_ptr = use_bhsd
      ? (output + (((static_cast<int64_t>(batch_or_seg) * q_heads + q_head) * q_tokens + q_local) * head_dim))
      : (output + (static_cast<int64_t>(q_global_idx) * q_heads + q_head) * head_dim);

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  constexpr int NUM_WARPS = 4;  // blockDim.x == 128

  extern __shared__ float smem[];

  if (head_dim <= 256) {
    // Fast 4-warp split-KV path: Q and O accumulators live completely in registers.
    // smem layout: s_m[4], s_l[4], s_warp_acc[4 * head_dim]
    float q_reg[8];
    float acc_reg[8];
    const int n_pairs = (head_dim + 1) >> 1;
    const bool even_dim = ((head_dim & 1) == 0);

#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int p_idx = lane + k * 32;
      if (even_dim && p_idx < n_pairs) {
        float2 q2 = load_pair_f32<T>(q_ptr + (p_idx << 1));
        q_reg[k * 2] = q2.x;
        q_reg[k * 2 + 1] = q2.y;
      } else {
        const int d0 = p_idx * 2;
        const int d1 = d0 + 1;
        q_reg[k * 2] = (d0 < head_dim) ? attn_to_float(q_ptr[d0]) : 0.0f;
        q_reg[k * 2 + 1] = (d1 < head_dim) ? attn_to_float(q_ptr[d1]) : 0.0f;
      }
      acc_reg[k * 2] = 0.0f;
      acc_reg[k * 2 + 1] = 0.0f;
    }

    float m_w = -CUDART_INF_F;
    float l_w = 0.0f;

    for (int kv_pos = kv_begin + warp_id; kv_pos < kv_end; kv_pos += NUM_WARPS) {
      const T* k_vec = nullptr;
      const T* v_vec = nullptr;
      resolve_kv_ptrs(
          kv_pos, key, value, key2, value2, kv_seg0_len, kv2_stride,
          ring_segments, num_ring_segments,
          kv_base_idx, batch_or_seg, kv_stride, kv_head, kv_heads, head_dim, use_bhsd ? 1 : 0,
          k_vec, v_vec);

      float dot = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int p_idx = lane + k * 32;
        if (even_dim && p_idx < n_pairs) {
          float2 k2 = load_pair_f32<T>(k_vec + (p_idx << 1));
          dot += q_reg[k * 2] * k2.x + q_reg[k * 2 + 1] * k2.y;
        } else {
          const int d0 = p_idx * 2;
          const int d1 = d0 + 1;
          if (d0 < head_dim) dot += q_reg[k * 2] * attn_to_float(k_vec[d0]);
          if (d1 < head_dim) dot += q_reg[k * 2 + 1] * attn_to_float(k_vec[d1]);
        }
      }
      const float score = warp_sum_32(dot) * scale;
      const float m_new = fmaxf(m_w, score);
      const float alpha = (m_w == -CUDART_INF_F) ? 0.0f : expf(m_w - m_new);
      const float p = expf(score - m_new);
      l_w = l_w * alpha + p;
      m_w = m_new;

#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int p_idx = lane + k * 32;
        if (even_dim && p_idx < n_pairs) {
          float2 v2 = load_pair_f32<T>(v_vec + (p_idx << 1));
          acc_reg[k * 2] = acc_reg[k * 2] * alpha + p * v2.x;
          acc_reg[k * 2 + 1] = acc_reg[k * 2 + 1] * alpha + p * v2.y;
        } else {
          const int d0 = p_idx * 2;
          const int d1 = d0 + 1;
          if (d0 < head_dim) acc_reg[k * 2] = acc_reg[k * 2] * alpha + p * attn_to_float(v_vec[d0]);
          if (d1 < head_dim) acc_reg[k * 2 + 1] = acc_reg[k * 2 + 1] * alpha + p * attn_to_float(v_vec[d1]);
        }
      }
    }

    float* s_m = smem;
    float* s_l = smem + NUM_WARPS;
    float* s_wacc = smem + 2 * NUM_WARPS;  // [NUM_WARPS, head_dim]
    if (lane == 0) {
      s_m[warp_id] = m_w;
      s_l[warp_id] = l_w;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int p_idx = lane + k * 32;
      const int d0 = p_idx * 2;
      const int d1 = d0 + 1;
      if (d0 < head_dim) s_wacc[warp_id * head_dim + d0] = acc_reg[k * 2];
      if (d1 < head_dim) s_wacc[warp_id * head_dim + d1] = acc_reg[k * 2 + 1];
    }
    __syncthreads();

    float m_max = -CUDART_INF_F;
#pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
      m_max = fmaxf(m_max, s_m[w]);
    }
    float w_scale[NUM_WARPS];
    float l_tot = 0.0f;
#pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
      const float ws = (s_m[w] == -CUDART_INF_F) ? 0.0f : expf(s_m[w] - m_max);
      w_scale[w] = ws;
      l_tot += s_l[w] * ws;
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
      float out_v = 0.0f;
#pragma unroll
      for (int w = 0; w < NUM_WARPS; ++w) {
        out_v += s_wacc[w * head_dim + d] * w_scale[w];
      }
      o_ptr[d] = attn_from_float<T>(out_v * inv_l);
    }
    __syncthreads();
    pdl_trigger();
    return;
  }

  // General fallback for head_dim > 256 (warp-reduced without shared reduction barrier loop)
  float* s_q = smem;                        // [head_dim]
  float* s_acc = smem + head_dim;           // [head_dim]
  float* s_reduce = smem + 2 * head_dim;    // [NUM_WARPS + 1]

  for (int d = tid; d < head_dim; d += blockDim.x) {
    s_q[d] = attn_to_float(q_ptr[d]);
    s_acc[d] = 0.0f;
  }
  __syncthreads();

  float m_running = -CUDART_INF_F;
  float l_running = 0.0f;

  for (int kv_pos = kv_begin; kv_pos < kv_end; ++kv_pos) {
    const T* k_vec = nullptr;
    const T* v_vec = nullptr;
    resolve_kv_ptrs(
        kv_pos, key, value, key2, value2, kv_seg0_len, kv2_stride,
        ring_segments, num_ring_segments,
        kv_base_idx, batch_or_seg, kv_stride, kv_head, kv_heads, head_dim,
        use_bhsd ? 1 : 0, k_vec, v_vec);

    float partial = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
      partial += s_q[d] * attn_to_float(k_vec[d]);
    }
    partial = warp_sum_32(partial);
    if (lane == 0) {
      s_reduce[warp_id] = partial;
    }
    __syncthreads();
    if (tid == 0) {
      float sum = s_reduce[0] + s_reduce[1] + s_reduce[2] + s_reduce[3];
      s_reduce[NUM_WARPS] = sum * scale;
    }
    __syncthreads();

    const float score = s_reduce[NUM_WARPS];
    const float m_new = fmaxf(m_running, score);
    const float alpha = (m_running == -CUDART_INF_F) ? 0.0f : expf(m_running - m_new);
    const float p = expf(score - m_new);
    l_running = l_running * alpha + p;
    m_running = m_new;

    for (int d = tid; d < head_dim; d += blockDim.x) {
      s_acc[d] = s_acc[d] * alpha + p * attn_to_float(v_vec[d]);
    }
    __syncthreads();
  }

  const float inv_l = (l_running > 0.0f) ? (1.0f / l_running) : 0.0f;
  for (int d = tid; d < head_dim; d += blockDim.x) {
    o_ptr[d] = attn_from_float<T>(s_acc[d] * inv_l);
  }
  __syncthreads();
  pdl_trigger();
}

template <class T, int BQ, int BKV, bool kTwoSeg = false>
__global__ void flash_attn_qtiled_smem_kernel(
    const T* __restrict__ query,
    const T* __restrict__ key,
    const T* __restrict__ value,
    const T* __restrict__ key2,
    const T* __restrict__ value2,
    int kv_seg0_len,
    int kv2_stride,
    T* __restrict__ output,
    int batch,
    int q_tokens,
    int kv_tokens,
    int kv_stride,
    int q_heads,
    int kv_heads,
    int head_dim,
    int causal,
    int window_size,
    int banded_width,
    int layout_bhsd,
    float scale) {
  // BQ == 16: 4 warps (blockDim.x == 128), 4 Q rows per warp.
  const int q_block_base = blockIdx.x * BQ;
  const int q_head = blockIdx.y;
  const int b = blockIdx.z;
  pdl_wait();
  if (b >= batch || q_head >= q_heads || q_block_base >= q_tokens) {
    pdl_trigger();
    return;
  }

  const int gqa_group = q_heads / kv_heads;
  const int kv_head = q_head / gqa_group;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  constexpr int ROWS_PER_WARP = BQ / 4;  // 4

  float q_reg[ROWS_PER_WARP][4];
  float acc_reg[ROWS_PER_WARP][4];
  float m_w[ROWS_PER_WARP];
  float l_w[ROWS_PER_WARP];

#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int qr = q_block_base + warp_id * ROWS_PER_WARP + r;
    m_w[r] = -CUDART_INF_F;
    l_w[r] = 0.0f;
    const T* q_ptr = nullptr;
    if (qr < q_tokens) {
      q_ptr = layout_bhsd
          ? (query + (((static_cast<int64_t>(b) * q_heads + q_head) * q_tokens + qr) * head_dim))
          : (query + ((static_cast<int64_t>(b) * q_tokens + qr) * q_heads + q_head) * head_dim);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int d = lane + k * 32;
      q_reg[r][k] = (q_ptr != nullptr && d < head_dim) ? attn_to_float(q_ptr[d]) : 0.0f;
      acc_reg[r][k] = 0.0f;
    }
  }

  const int q_last = min(q_tokens - 1, q_block_base + BQ - 1);
  const int q_pos_min = (kv_tokens - q_tokens) + q_block_base;
  const int q_pos_max = (kv_tokens - q_tokens) + q_last;

  int blk_kv_begin = 0;
  int blk_kv_end = kv_tokens;
  if (causal) {
    blk_kv_end = min(blk_kv_end, q_pos_max + 1);
  }
  if (window_size > 0) {
    blk_kv_begin = max(blk_kv_begin, q_pos_min - window_size + 1);
  }
  if (banded_width > 0) {
    blk_kv_begin = max(blk_kv_begin, q_pos_min - banded_width);
    blk_kv_end = min(blk_kv_end, q_pos_max + banded_width + 1);
  }

  extern __shared__ unsigned char smem_raw[];
  T* s_K = reinterpret_cast<T*>(smem_raw);
  T* s_V = s_K + BKV * head_dim;

  const bool even_vec = ((head_dim & 1) == 0) &&
                        ((reinterpret_cast<uintptr_t>(key) & 3) == 0) &&
                        ((reinterpret_cast<uintptr_t>(value) & 3) == 0) &&
                        (!kTwoSeg || (((reinterpret_cast<uintptr_t>(key2) & 3) == 0) &&
                                      ((reinterpret_cast<uintptr_t>(value2) & 3) == 0)));

  for (int kv_tile = blk_kv_begin; kv_tile < blk_kv_end; kv_tile += BKV) {
    const int tile_len = min(BKV, blk_kv_end - kv_tile);
    const int total_elems = tile_len * head_dim;
    if (even_vec) {
      const int total_pairs = total_elems >> 1;
      for (int p = tid; p < total_pairs; p += blockDim.x) {
        const int elem = p << 1;
        const int j = elem / head_dim;
        const int d = elem - j * head_dim;
        const int kv_pos = kv_tile + j;
        const bool in_seg0 = (!kTwoSeg || kv_pos < kv_seg0_len);
        const T* k_src = in_seg0 ? key : key2;
        const T* v_src = in_seg0 ? value : value2;
        const int pos_seg = in_seg0 ? kv_pos : (kv_pos - kv_seg0_len);
        const int st_seg = in_seg0 ? kv_stride : kv2_stride;
        const int64_t kv_off = layout_bhsd
            ? (((static_cast<int64_t>(b) * kv_heads + kv_head) * st_seg + pos_seg) * head_dim + d)
            : ((static_cast<int64_t>(b * st_seg + pos_seg) * kv_heads + kv_head) * head_dim + d);
        *reinterpret_cast<uint32_t*>(s_K + elem) = *reinterpret_cast<const uint32_t*>(k_src + kv_off);
        *reinterpret_cast<uint32_t*>(s_V + elem) = *reinterpret_cast<const uint32_t*>(v_src + kv_off);
      }
    } else {
      for (int elem = tid; elem < total_elems; elem += blockDim.x) {
        const int j = elem / head_dim;
        const int d = elem - j * head_dim;
        const int kv_pos = kv_tile + j;
        const bool in_seg0 = (!kTwoSeg || kv_pos < kv_seg0_len);
        const T* k_src = in_seg0 ? key : key2;
        const T* v_src = in_seg0 ? value : value2;
        const int pos_seg = in_seg0 ? kv_pos : (kv_pos - kv_seg0_len);
        const int st_seg = in_seg0 ? kv_stride : kv2_stride;
        const int64_t kv_off = layout_bhsd
            ? (((static_cast<int64_t>(b) * kv_heads + kv_head) * st_seg + pos_seg) * head_dim + d)
            : ((static_cast<int64_t>(b * st_seg + pos_seg) * kv_heads + kv_head) * head_dim + d);
        s_K[elem] = k_src[kv_off];
        s_V[elem] = v_src[kv_off];
      }
    }
    __syncthreads();

    for (int j = 0; j < tile_len; ++j) {
      const int kv_pos = kv_tile + j;
      const T* k_row = s_K + j * head_dim;
      const T* v_row = s_V + j * head_dim;
      float k_reg[4];
      float v_reg[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int d = lane + k * 32;
        if (d < head_dim) {
          k_reg[k] = attn_to_float(k_row[d]);
          v_reg[k] = attn_to_float(v_row[d]);
        } else {
          k_reg[k] = 0.0f;
          v_reg[k] = 0.0f;
        }
      }

#pragma unroll
      for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int qr = q_block_base + warp_id * ROWS_PER_WARP + r;
        const int q_pos = (kv_tokens - q_tokens) + qr;
        const bool valid =
            (qr < q_tokens) &&
            (!causal || kv_pos <= q_pos) &&
            (window_size <= 0 || kv_pos >= q_pos - window_size + 1) &&
            (banded_width <= 0 || (kv_pos >= q_pos - banded_width && kv_pos <= q_pos + banded_width));
        float dot = q_reg[r][0] * k_reg[0] + q_reg[r][1] * k_reg[1] +
                    q_reg[r][2] * k_reg[2] + q_reg[r][3] * k_reg[3];
        const float score = warp_sum_32(dot) * scale;
        if (valid) {
          const float m_new = fmaxf(m_w[r], score);
          const float alpha = (m_w[r] == -CUDART_INF_F) ? 0.0f : expf(m_w[r] - m_new);
          const float p = expf(score - m_new);
          l_w[r] = l_w[r] * alpha + p;
          m_w[r] = m_new;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            acc_reg[r][k] = acc_reg[r][k] * alpha + p * v_reg[k];
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < ROWS_PER_WARP; ++r) {
    const int qr = q_block_base + warp_id * ROWS_PER_WARP + r;
    if (qr < q_tokens) {
      T* o_ptr = layout_bhsd
          ? (output + (((static_cast<int64_t>(b) * q_heads + q_head) * q_tokens + qr) * head_dim))
          : (output + ((static_cast<int64_t>(b) * q_tokens + qr) * q_heads + q_head) * head_dim);
      const float inv_l = (l_w[r] > 0.0f) ? (1.0f / l_w[r]) : 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int d = lane + k * 32;
        if (d < head_dim) {
          o_ptr[d] = attn_from_float<T>(acc_reg[r][k] * inv_l);
        }
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

__device__ __forceinline__ uint32_t pack_bf16_u32(__nv_bfloat16 a, __nv_bfloat16 b) {
  const uint16_t lo = *reinterpret_cast<const uint16_t*>(&a);
  const uint16_t hi = *reinterpret_cast<const uint16_t*>(&b);
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ uint32_t pack_f32x2_to_bf16_u32(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b[0]), "r"(b[1]),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

template <int BQ, int BKV, int MAX_D8, bool Q_IN_SMEM, bool kTwoSeg = false>
__global__ void flash_attn_mma_bf16_kernel(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    const __nv_bfloat16* __restrict__ key2,
    const __nv_bfloat16* __restrict__ value2,
    int kv_seg0_len,
    int kv2_stride,
    __nv_bfloat16* __restrict__ output,
    int batch,
    int q_tokens,
    int kv_tokens,
    int kv_stride,
    int q_heads,
    int kv_heads,
    int head_dim,
    int causal,
    int window_size,
    int banded_width,
    int layout_bhsd,
    float scale) {
  // TensorCore mma.sync.m16n8k16 BF16 FlashAttention-2 (BQ in {16, 32, 64}, BKV in {16, 32}, head_dim % 8 == 0).
  const int q_block_base = blockIdx.x * BQ;
  const int q_head = blockIdx.y;
  const int b = blockIdx.z;
  pdl_wait();
  if (b >= batch || q_head >= q_heads || q_block_base >= q_tokens) {
    pdl_trigger();
    return;
  }

  const int gqa_group = q_heads / kv_heads;
  const int kv_head = q_head / gqa_group;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int group = lane >> 2;  // 0..7
  const int t_in_g = lane & 3;  // 0..3

  const int q_warp_base = q_block_base + warp_id * 16;
  const int qr0 = q_warp_base + group;
  const int qr1 = q_warp_base + group + 8;

  constexpr int MAX_K16 = MAX_D8 / 2;
  constexpr int JB_TILES = BKV / 8;
  constexpr int J16_STEPS = BKV / 16;
  const int aligned_hd = (head_dim + 15) & ~15;
  const int num_k16 = aligned_hd >> 4;
  const int num_d8 = head_dim >> 3;
  const int hd_pad = aligned_hd + 8;  // bank-conflict-free stride (multiple of 8 bf16, odd-multiple of 16B)

  extern __shared__ unsigned char smem_raw[];
  __nv_bfloat16* s_Q = reinterpret_cast<__nv_bfloat16*>(smem_raw);
  __nv_bfloat16* s_K = Q_IN_SMEM ? (s_Q + BQ * hd_pad) : s_Q;
  __nv_bfloat16* s_V = s_K + BKV * hd_pad;

  uint32_t q_frag[Q_IN_SMEM ? 1 : MAX_K16][4];
  if constexpr (Q_IN_SMEM) {
    const int aligned_pairs = aligned_hd >> 1;
    const int total_q_pairs = BQ * aligned_pairs;
    for (int p = tid; p < total_q_pairs; p += blockDim.x) {
      const int r = p / aligned_pairs;
      const int d = (p - r * aligned_pairs) << 1;
      const int q_row = q_block_base + r;
      if (q_row < q_tokens && d < head_dim) {
        const int64_t q_off = layout_bhsd
            ? ((((static_cast<int64_t>(b) * q_heads + q_head) * q_tokens + q_row) * head_dim) + d)
            : (((static_cast<int64_t>(b) * q_tokens + q_row) * q_heads + q_head) * head_dim + d);
        *reinterpret_cast<uint32_t*>(s_Q + r * hd_pad + d) =
            *reinterpret_cast<const uint32_t*>(query + q_off);
      } else {
        *reinterpret_cast<uint32_t*>(s_Q + r * hd_pad + d) = 0u;
      }
    }
    __syncthreads();
  } else {
    const __nv_bfloat16* q_ptr0 = nullptr;
    const __nv_bfloat16* q_ptr1 = nullptr;
    if (qr0 < q_tokens) {
      q_ptr0 = layout_bhsd
          ? (query + (((static_cast<int64_t>(b) * q_heads + q_head) * q_tokens + qr0) * head_dim))
          : (query + ((static_cast<int64_t>(b) * q_tokens + qr0) * q_heads + q_head) * head_dim);
    }
    if (qr1 < q_tokens) {
      q_ptr1 = layout_bhsd
          ? (query + (((static_cast<int64_t>(b) * q_heads + q_head) * q_tokens + qr1) * head_dim))
          : (query + ((static_cast<int64_t>(b) * q_tokens + qr1) * q_heads + q_head) * head_dim);
    }
#pragma unroll
    for (int k16 = 0; k16 < MAX_K16; ++k16) {
      if (k16 < num_k16) {
        const int c0 = k16 * 16 + t_in_g * 2;
        const int c1 = c0 + 8;
        q_frag[k16][0] = (q_ptr0 && c0 < head_dim) ? *reinterpret_cast<const uint32_t*>(q_ptr0 + c0) : 0u;
        q_frag[k16][1] = (q_ptr1 && c0 < head_dim) ? *reinterpret_cast<const uint32_t*>(q_ptr1 + c0) : 0u;
        q_frag[k16][2] = (q_ptr0 && c1 < head_dim) ? *reinterpret_cast<const uint32_t*>(q_ptr0 + c1) : 0u;
        q_frag[k16][3] = (q_ptr1 && c1 < head_dim) ? *reinterpret_cast<const uint32_t*>(q_ptr1 + c1) : 0u;
      } else {
        q_frag[k16][0] = q_frag[k16][1] = q_frag[k16][2] = q_frag[k16][3] = 0u;
      }
    }
  }

  float o_acc[MAX_D8][4];
#pragma unroll
  for (int d8 = 0; d8 < MAX_D8; ++d8) {
    o_acc[d8][0] = o_acc[d8][1] = o_acc[d8][2] = o_acc[d8][3] = 0.0f;
  }
  float m_row0 = -CUDART_INF_F;
  float m_row1 = -CUDART_INF_F;
  float l_row0 = 0.0f;
  float l_row1 = 0.0f;

  const int q_last = min(q_tokens - 1, q_block_base + BQ - 1);
  const int q_pos_min = (kv_tokens - q_tokens) + q_block_base;
  const int q_pos_max = (kv_tokens - q_tokens) + q_last;

  int blk_kv_begin = 0;
  int blk_kv_end = kv_tokens;
  if (causal) {
    blk_kv_end = min(blk_kv_end, q_pos_max + 1);
  }
  if (window_size > 0) {
    blk_kv_begin = max(blk_kv_begin, q_pos_min - window_size + 1);
  }
  if (banded_width > 0) {
    blk_kv_begin = max(blk_kv_begin, q_pos_min - banded_width);
    blk_kv_end = min(blk_kv_end, q_pos_max + banded_width + 1);
  }

  const int q_pos0 = (kv_tokens - q_tokens) + qr0;
  const int q_pos1 = (kv_tokens - q_tokens) + qr1;
  const bool warp_active = (q_warp_base < q_tokens);
  const bool row0_in_q = (qr0 < q_tokens);
  const bool row1_in_q = (qr1 < q_tokens);
  const int aligned_pairs = aligned_hd >> 1;
  const int total_kv_pairs = BKV * aligned_pairs;

  for (int kv_tile = blk_kv_begin; kv_tile < blk_kv_end; kv_tile += BKV) {
    const int tile_len = min(BKV, blk_kv_end - kv_tile);
    for (int p = tid; p < total_kv_pairs; p += blockDim.x) {
      const int j = p / aligned_pairs;
      const int d = (p - j * aligned_pairs) << 1;
      if (j < tile_len && d < head_dim) {
        const int kv_pos = kv_tile + j;
        const bool in_seg0 = (!kTwoSeg || kv_pos < kv_seg0_len);
        const __nv_bfloat16* k_src = in_seg0 ? key : key2;
        const __nv_bfloat16* v_src = in_seg0 ? value : value2;
        const int pos_seg = in_seg0 ? kv_pos : (kv_pos - kv_seg0_len);
        const int st_seg = in_seg0 ? kv_stride : kv2_stride;
        const int64_t kv_off = layout_bhsd
            ? (((static_cast<int64_t>(b) * kv_heads + kv_head) * st_seg + pos_seg) * head_dim + d)
            : ((static_cast<int64_t>(b * st_seg + pos_seg) * kv_heads + kv_head) * head_dim + d);
        *reinterpret_cast<uint32_t*>(s_K + j * hd_pad + d) =
            *reinterpret_cast<const uint32_t*>(k_src + kv_off);
        *reinterpret_cast<uint32_t*>(s_V + j * hd_pad + d) =
            *reinterpret_cast<const uint32_t*>(v_src + kv_off);
      } else {
        *reinterpret_cast<uint32_t*>(s_K + j * hd_pad + d) = 0u;
        *reinterpret_cast<uint32_t*>(s_V + j * hd_pad + d) = 0u;
      }
    }
    __syncthreads();

    if (warp_active) {
      // 1. Compute S_tile [16 x BKV] = Q_warp [16 x aligned_hd] @ s_K [BKV x aligned_hd]^T
      float s_acc[JB_TILES][4];
#pragma unroll
      for (int jb = 0; jb < JB_TILES; ++jb) {
        s_acc[jb][0] = s_acc[jb][1] = s_acc[jb][2] = s_acc[jb][3] = 0.0f;
      }
#pragma unroll
      for (int k16 = 0; k16 < MAX_K16; ++k16) {
        if (k16 < num_k16) {
          const int c0 = k16 * 16 + t_in_g * 2;
          uint32_t qa[4];
          if constexpr (Q_IN_SMEM) {
            const int sq_r0 = warp_id * 16 + group;
            const int sq_r1 = sq_r0 + 8;
            qa[0] = *reinterpret_cast<const uint32_t*>(s_Q + sq_r0 * hd_pad + c0);
            qa[1] = *reinterpret_cast<const uint32_t*>(s_Q + sq_r1 * hd_pad + c0);
            qa[2] = *reinterpret_cast<const uint32_t*>(s_Q + sq_r0 * hd_pad + c0 + 8);
            qa[3] = *reinterpret_cast<const uint32_t*>(s_Q + sq_r1 * hd_pad + c0 + 8);
          } else {
            qa[0] = q_frag[k16][0];
            qa[1] = q_frag[k16][1];
            qa[2] = q_frag[k16][2];
            qa[3] = q_frag[k16][3];
          }
#pragma unroll
          for (int jb = 0; jb < JB_TILES; ++jb) {
            const int k_row = jb * 8 + group;
            uint32_t b_frag[2];
            b_frag[0] = *reinterpret_cast<const uint32_t*>(s_K + k_row * hd_pad + c0);
            b_frag[1] = *reinterpret_cast<const uint32_t*>(s_K + k_row * hd_pad + c0 + 8);
            mma_m16n8k16_bf16(s_acc[jb], qa, b_frag, s_acc[jb]);
          }
        }
      }

      // 2. Scale & mask S_tile in registers
      float rmax0 = -CUDART_INF_F;
      float rmax1 = -CUDART_INF_F;
#pragma unroll
      for (int jb = 0; jb < JB_TILES; ++jb) {
        const int kv_c0 = kv_tile + jb * 8 + t_in_g * 2;
        const int kv_c1 = kv_c0 + 1;
        const bool in_tile0 = ((jb * 8 + t_in_g * 2) < tile_len);
        const bool in_tile1 = ((jb * 8 + t_in_g * 2 + 1) < tile_len);
        const bool v00 = row0_in_q && in_tile0 &&
            (!causal || kv_c0 <= q_pos0) &&
            (window_size <= 0 || kv_c0 >= q_pos0 - window_size + 1) &&
            (banded_width <= 0 || (kv_c0 >= q_pos0 - banded_width && kv_c0 <= q_pos0 + banded_width));
        const bool v01 = row0_in_q && in_tile1 &&
            (!causal || kv_c1 <= q_pos0) &&
            (window_size <= 0 || kv_c1 >= q_pos0 - window_size + 1) &&
            (banded_width <= 0 || (kv_c1 >= q_pos0 - banded_width && kv_c1 <= q_pos0 + banded_width));
        const bool v10 = row1_in_q && in_tile0 &&
            (!causal || kv_c0 <= q_pos1) &&
            (window_size <= 0 || kv_c0 >= q_pos1 - window_size + 1) &&
            (banded_width <= 0 || (kv_c0 >= q_pos1 - banded_width && kv_c0 <= q_pos1 + banded_width));
        const bool v11 = row1_in_q && in_tile1 &&
            (!causal || kv_c1 <= q_pos1) &&
            (window_size <= 0 || kv_c1 >= q_pos1 - window_size + 1) &&
            (banded_width <= 0 || (kv_c1 >= q_pos1 - banded_width && kv_c1 <= q_pos1 + banded_width));

        s_acc[jb][0] = v00 ? (s_acc[jb][0] * scale) : -CUDART_INF_F;
        s_acc[jb][1] = v01 ? (s_acc[jb][1] * scale) : -CUDART_INF_F;
        s_acc[jb][2] = v10 ? (s_acc[jb][2] * scale) : -CUDART_INF_F;
        s_acc[jb][3] = v11 ? (s_acc[jb][3] * scale) : -CUDART_INF_F;
        rmax0 = fmaxf(rmax0, fmaxf(s_acc[jb][0], s_acc[jb][1]));
        rmax1 = fmaxf(rmax1, fmaxf(s_acc[jb][2], s_acc[jb][3]));
      }

      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

      const float m_new0 = fmaxf(m_row0, rmax0);
      const float m_new1 = fmaxf(m_row1, rmax1);
      const bool active0 = (m_new0 > -1e30f);
      const bool active1 = (m_new1 > -1e30f);
      const float alpha0 = (m_row0 > -1e30f) ? expf(m_row0 - m_new0) : 0.0f;
      const float alpha1 = (m_row1 > -1e30f) ? expf(m_row1 - m_new1) : 0.0f;

      float rsum0 = 0.0f;
      float rsum1 = 0.0f;
      float p_val[JB_TILES][4];
#pragma unroll
      for (int jb = 0; jb < JB_TILES; ++jb) {
        p_val[jb][0] = (active0 && s_acc[jb][0] > -1e30f) ? expf(s_acc[jb][0] - m_new0) : 0.0f;
        p_val[jb][1] = (active0 && s_acc[jb][1] > -1e30f) ? expf(s_acc[jb][1] - m_new0) : 0.0f;
        p_val[jb][2] = (active1 && s_acc[jb][2] > -1e30f) ? expf(s_acc[jb][2] - m_new1) : 0.0f;
        p_val[jb][3] = (active1 && s_acc[jb][3] > -1e30f) ? expf(s_acc[jb][3] - m_new1) : 0.0f;
        rsum0 += p_val[jb][0] + p_val[jb][1];
        rsum1 += p_val[jb][2] + p_val[jb][3];
      }
      rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
      rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
      rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
      rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);

      if (active0) {
        l_row0 = l_row0 * alpha0 + rsum0;
        m_row0 = m_new0;
      }
      if (active1) {
        l_row1 = l_row1 * alpha1 + rsum1;
        m_row1 = m_new1;
      }

#pragma unroll
      for (int d8 = 0; d8 < MAX_D8; ++d8) {
        if (d8 < num_d8) {
          o_acc[d8][0] *= alpha0;
          o_acc[d8][1] *= alpha0;
          o_acc[d8][2] *= alpha1;
          o_acc[d8][3] *= alpha1;
        }
      }

      // 3. Accumulate O_acc += P_tile @ s_V via 2-term BF16 decomposition mma.sync.m16n8k16
      uint32_t p_hi[J16_STEPS][4];
      uint32_t p_lo[J16_STEPS][4];
#pragma unroll
      for (int j16 = 0; j16 < J16_STEPS; ++j16) {
        const float a0 = p_val[j16 * 2 + 0][0], a1 = p_val[j16 * 2 + 0][1];
        const float a2 = p_val[j16 * 2 + 0][2], a3 = p_val[j16 * 2 + 0][3];
        const float b0 = p_val[j16 * 2 + 1][0], b1 = p_val[j16 * 2 + 1][1];
        const float b2 = p_val[j16 * 2 + 1][2], b3 = p_val[j16 * 2 + 1][3];
        const __nv_bfloat162 ha = __floats2bfloat162_rn(a0, a1);
        const __nv_bfloat162 hb = __floats2bfloat162_rn(a2, a3);
        const __nv_bfloat162 hc = __floats2bfloat162_rn(b0, b1);
        const __nv_bfloat162 hd = __floats2bfloat162_rn(b2, b3);
        p_hi[j16][0] = *reinterpret_cast<const uint32_t*>(&ha);
        p_hi[j16][1] = *reinterpret_cast<const uint32_t*>(&hb);
        p_hi[j16][2] = *reinterpret_cast<const uint32_t*>(&hc);
        p_hi[j16][3] = *reinterpret_cast<const uint32_t*>(&hd);
        p_lo[j16][0] = pack_f32x2_to_bf16_u32(a0 - __bfloat162float(ha.x), a1 - __bfloat162float(ha.y));
        p_lo[j16][1] = pack_f32x2_to_bf16_u32(a2 - __bfloat162float(hb.x), a3 - __bfloat162float(hb.y));
        p_lo[j16][2] = pack_f32x2_to_bf16_u32(b0 - __bfloat162float(hc.x), b1 - __bfloat162float(hc.y));
        p_lo[j16][3] = pack_f32x2_to_bf16_u32(b2 - __bfloat162float(hd.x), b3 - __bfloat162float(hd.y));
      }

#pragma unroll
      for (int d8 = 0; d8 < MAX_D8; ++d8) {
        if (d8 < num_d8) {
          const int d_col = d8 * 8 + group;
#pragma unroll
          for (int j16 = 0; j16 < J16_STEPS; ++j16) {
            const int r0 = j16 * 16 + t_in_g * 2;
            const int r1 = r0 + 8;
            uint32_t v_frag[2];
            v_frag[0] = pack_bf16_u32(s_V[r0 * hd_pad + d_col], s_V[(r0 + 1) * hd_pad + d_col]);
            v_frag[1] = pack_bf16_u32(s_V[r1 * hd_pad + d_col], s_V[(r1 + 1) * hd_pad + d_col]);
            mma_m16n8k16_bf16(o_acc[d8], p_hi[j16], v_frag, o_acc[d8]);
            mma_m16n8k16_bf16(o_acc[d8], p_lo[j16], v_frag, o_acc[d8]);
          }
        }
      }
    }
    __syncthreads();
  }

  // 4. Write normalized output directly from MMA accumulators
  const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
  const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
  if (row0_in_q) {
    __nv_bfloat16* o_ptr0 = layout_bhsd
        ? (output + (((static_cast<int64_t>(b) * q_heads + q_head) * q_tokens + qr0) * head_dim))
        : (output + ((static_cast<int64_t>(b) * q_tokens + qr0) * q_heads + q_head) * head_dim);
#pragma unroll
    for (int d8 = 0; d8 < MAX_D8; ++d8) {
      if (d8 < num_d8) {
        const int c = d8 * 8 + t_in_g * 2;
        *reinterpret_cast<uint32_t*>(o_ptr0 + c) =
            pack_f32x2_to_bf16_u32(o_acc[d8][0] * inv_l0, o_acc[d8][1] * inv_l0);
      }
    }
  }
  if (row1_in_q) {
    __nv_bfloat16* o_ptr1 = layout_bhsd
        ? (output + (((static_cast<int64_t>(b) * q_heads + q_head) * q_tokens + qr1) * head_dim))
        : (output + ((static_cast<int64_t>(b) * q_tokens + qr1) * q_heads + q_head) * head_dim);
#pragma unroll
    for (int d8 = 0; d8 < MAX_D8; ++d8) {
      if (d8 < num_d8) {
        const int c = d8 * 8 + t_in_g * 2;
        *reinterpret_cast<uint32_t*>(o_ptr1 + c) =
            pack_f32x2_to_bf16_u32(o_acc[d8][2] * inv_l1, o_acc[d8][3] * inv_l1);
      }
    }
  }
  __syncthreads();
  pdl_trigger();
}

constexpr size_t kFlashSplitKvScratchFloats = 9437184;  // 36 MiB static device scratch
std::mutex g_flash_scratch_mu;
float* g_flash_splitkv_scratch = nullptr;

template <int BQ, bool kTwoSeg = false>
__global__ void flash_attn_split_kv_vec_bf16_kernel(
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    const __nv_bfloat16* __restrict__ key2,
    const __nv_bfloat16* __restrict__ value2,
    int kv_seg0_len,
    int kv2_stride,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int batch,
    int q_tokens,
    int kv_tokens,
    int kv_stride,
    int q_heads,
    int kv_heads,
    int head_dim,
    int split_k,
    int causal,
    int window_size,
    int banded_width,
    int layout_bhsd,
    float scale) {
  const int q_base = blockIdx.x * BQ;
  const int q_head = blockIdx.y;
  const int bz = blockIdx.z;
  const int b = bz / split_k;
  const int s = bz % split_k;
  pdl_wait();
  if (b >= batch || q_head >= q_heads || q_base >= q_tokens) {
    pdl_trigger();
    return;
  }

  const int gqa_group = q_heads / kv_heads;
  const int kv_head = q_head / gqa_group;
  const int tid = threadIdx.x;  // 0..127
  const int warp_id = tid >> 5;  // 0..3
  const int lane = tid & 31;     // 0..31
  const int q_cnt = min(BQ, q_tokens - q_base);
  const bool active_lane = (lane * 8 < head_dim);

  __shared__ __nv_bfloat16 s_Q[BQ][256];
  __shared__ float s_wo[4][256];
  __shared__ float s_wm[4];
  __shared__ float s_wl[4];

  // Cooperative load Q[q_base .. q_base + q_cnt - 1, head_dim] into s_Q via uint4
  for (int q = warp_id; q < q_cnt; q += 4) {
    if (active_lane) {
      const int qr = q_base + q;
      const int64_t q_off = layout_bhsd
          ? ((((static_cast<int64_t>(b) * q_heads + q_head) * q_tokens + qr) * head_dim) + lane * 8)
          : (((static_cast<int64_t>(b) * q_tokens + qr) * q_heads + q_head) * head_dim + lane * 8);
      *reinterpret_cast<uint4*>(&s_Q[q][lane * 8]) =
          *reinterpret_cast<const uint4*>(query + q_off);
    }
  }
  __syncthreads();

  float wm[BQ];
  float wl[BQ];
  float wo[BQ][8];
  int q_pos[BQ];
#pragma unroll
  for (int q = 0; q < BQ; ++q) {
    wm[q] = -CUDART_INF_F;
    wl[q] = 0.0f;
    q_pos[q] = (kv_tokens - q_tokens) + (q_base + q);
#pragma unroll
    for (int i = 0; i < 8; ++i) wo[q][i] = 0.0f;
  }

  const int chunk = (kv_tokens + split_k - 1) / split_k;
  const int kv_begin = s * chunk;
  const int kv_end = min(kv_tokens, kv_begin + chunk);

  for (int kv_pos = kv_begin + warp_id; kv_pos < kv_end; kv_pos += 4) {
    float kf[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float vf[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (active_lane) {
      const bool in_seg0 = (!kTwoSeg || kv_pos < kv_seg0_len);
      const __nv_bfloat16* k_src = in_seg0 ? key : key2;
      const __nv_bfloat16* v_src = in_seg0 ? value : value2;
      const int pos_seg = in_seg0 ? kv_pos : (kv_pos - kv_seg0_len);
      const int st_seg = in_seg0 ? kv_stride : kv2_stride;
      const int64_t kv_off = layout_bhsd
          ? ((((static_cast<int64_t>(b) * kv_heads + kv_head) * st_seg + pos_seg) * head_dim) + lane * 8)
          : (((static_cast<int64_t>(b * st_seg + pos_seg) * kv_heads + kv_head) * head_dim) + lane * 8);
      const uint4 ku = *reinterpret_cast<const uint4*>(k_src + kv_off);
      const uint4 vu = *reinterpret_cast<const uint4*>(v_src + kv_off);
      const auto* k2 = reinterpret_cast<const __nv_bfloat162*>(&ku);
      const auto* v2 = reinterpret_cast<const __nv_bfloat162*>(&vu);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 kp = __bfloat1622float2(k2[i]);
        const float2 vp = __bfloat1622float2(v2[i]);
        kf[i * 2 + 0] = kp.x;
        kf[i * 2 + 1] = kp.y;
        vf[i * 2 + 0] = vp.x;
        vf[i * 2 + 1] = vp.y;
      }
    }

#pragma unroll
    for (int q = 0; q < BQ; ++q) {
      if (q < q_cnt) {
        const int qp = q_pos[q];
        const bool valid = (!causal || kv_pos <= qp) &&
            (window_size <= 0 || kv_pos >= qp - window_size + 1) &&
            (banded_width <= 0 || (kv_pos >= qp - banded_width && kv_pos <= qp + banded_width));
        if (valid) {
          float dot = 0.0f;
          if (active_lane) {
            const uint4 qu = *reinterpret_cast<const uint4*>(&s_Q[q][lane * 8]);
            const auto* q2 = reinterpret_cast<const __nv_bfloat162*>(&qu);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 qp2 = __bfloat1622float2(q2[i]);
              dot += qp2.x * kf[i * 2 + 0] + qp2.y * kf[i * 2 + 1];
            }
          }
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
          }
          const float sc = dot * scale;
          const float m_new = fmaxf(wm[q], sc);
          const float alpha = (wm[q] > -1e30f) ? expf(wm[q] - m_new) : 0.0f;
          const float p = expf(sc - m_new);
          wl[q] = wl[q] * alpha + p;
          wm[q] = m_new;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            wo[q][i] = wo[q][i] * alpha + p * vf[i];
          }
        }
      }
    }
  }

  for (int q = 0; q < q_cnt; ++q) {
    if (lane == 0) {
      s_wm[warp_id] = wm[q];
      s_wl[warp_id] = wl[q];
    }
    if (active_lane) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        s_wo[warp_id][lane * 8 + i] = wo[q][i];
      }
    }
    __syncthreads();
    if (warp_id == 0) {
      float m_blk = -CUDART_INF_F;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        m_blk = fmaxf(m_blk, s_wm[w]);
      }
      float l_blk = 0.0f;
      float w_exp[4];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        w_exp[w] = (s_wm[w] > -1e30f) ? expf(s_wm[w] - m_blk) : 0.0f;
        l_blk += s_wl[w] * w_exp[w];
      }
      const int64_t meta_idx =
          (((static_cast<int64_t>(b) * q_heads + q_head) * split_k + s) * q_tokens + (q_base + q));
      if (lane == 0) {
        partial_m[meta_idx] = m_blk;
        partial_l[meta_idx] = l_blk;
      }
      if (active_lane) {
        float4 out4a = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 out4b = make_float4(0.f, 0.f, 0.f, 0.f);
        const int c = lane * 8;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const float sw = w_exp[w];
          out4a.x += s_wo[w][c + 0] * sw;
          out4a.y += s_wo[w][c + 1] * sw;
          out4a.z += s_wo[w][c + 2] * sw;
          out4a.w += s_wo[w][c + 3] * sw;
          out4b.x += s_wo[w][c + 4] * sw;
          out4b.y += s_wo[w][c + 5] * sw;
          out4b.z += s_wo[w][c + 6] * sw;
          out4b.w += s_wo[w][c + 7] * sw;
        }
        float* dst = partial_o + meta_idx * head_dim + c;
        *reinterpret_cast<float4*>(dst) = out4a;
        *reinterpret_cast<float4*>(dst + 4) = out4b;
      }
    }
    __syncthreads();
  }
  pdl_trigger();
}

__global__ void flash_attn_split_kv_merge_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ output,
    int batch,
    int q_tokens,
    int q_heads,
    int head_dim,
    int split_k,
    int layout_bhsd) {
  const int qr = blockIdx.x;
  const int q_head = blockIdx.y;
  const int b = blockIdx.z;
  const int lane = threadIdx.x;  // 0..31
  pdl_wait();
  if (b >= batch || q_head >= q_heads || qr >= q_tokens) {
    pdl_trigger();
    return;
  }
  const bool active_lane = (lane * 8 < head_dim);

  float m_tot = -CUDART_INF_F;
  float l_tot = 0.0f;
  float4 acc_a = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 acc_b = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int s = 0; s < split_k; ++s) {
    const int64_t meta_idx =
        (((static_cast<int64_t>(b) * q_heads + q_head) * split_k + s) * q_tokens + qr);
    const float ms = partial_m[meta_idx];
    const float ls = partial_l[meta_idx];
    if (ls <= 0.0f || ms <= -1e30f) continue;

    const float m_new = fmaxf(m_tot, ms);
    const float alpha = (m_tot > -1e30f) ? expf(m_tot - m_new) : 0.0f;
    const float w_scale = expf(ms - m_new);
    l_tot = l_tot * alpha + ls * w_scale;
    m_tot = m_new;

    if (active_lane) {
      const float* src = partial_o + meta_idx * head_dim + lane * 8;
      const float4 oa = *reinterpret_cast<const float4*>(src);
      const float4 ob = *reinterpret_cast<const float4*>(src + 4);
      acc_a.x = acc_a.x * alpha + oa.x * w_scale;
      acc_a.y = acc_a.y * alpha + oa.y * w_scale;
      acc_a.z = acc_a.z * alpha + oa.z * w_scale;
      acc_a.w = acc_a.w * alpha + oa.w * w_scale;
      acc_b.x = acc_b.x * alpha + ob.x * w_scale;
      acc_b.y = acc_b.y * alpha + ob.y * w_scale;
      acc_b.z = acc_b.z * alpha + ob.z * w_scale;
      acc_b.w = acc_b.w * alpha + ob.w * w_scale;
    }
  }

  if (active_lane) {
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    uint4 out_u4;
    auto* o2 = reinterpret_cast<__nv_bfloat162*>(&out_u4);
    o2[0] = __floats2bfloat162_rn(acc_a.x * inv_l, acc_a.y * inv_l);
    o2[1] = __floats2bfloat162_rn(acc_a.z * inv_l, acc_a.w * inv_l);
    o2[2] = __floats2bfloat162_rn(acc_b.x * inv_l, acc_b.y * inv_l);
    o2[3] = __floats2bfloat162_rn(acc_b.z * inv_l, acc_b.w * inv_l);
    const int64_t o_off = layout_bhsd
        ? ((((static_cast<int64_t>(b) * q_heads + q_head) * q_tokens + qr) * head_dim) + lane * 8)
        : (((static_cast<int64_t>(b) * q_tokens + qr) * q_heads + q_head) * head_dim + lane * 8);
    *reinterpret_cast<uint4*>(output + o_off) = out_u4;
  }
  __syncthreads();
  pdl_trigger();
}

}  // namespace

void init_flash_splitkv_scratch(int device_id) {
  std::lock_guard<std::mutex> lock(g_flash_scratch_mu);
  if (g_flash_splitkv_scratch == nullptr) {
    cudaSetDevice(device_id);
    if (cudaMalloc(&g_flash_splitkv_scratch, kFlashSplitKvScratchFloats * sizeof(float)) != cudaSuccess) {
      g_flash_splitkv_scratch = nullptr;
    }
  }
}

cudaError_t launch_apxinf_segmented_attn_l0(
    const void* query,
    const void* key,
    const void* value,
    const uint32_t* offsets,
    void* output,
    int segments,
    int max_segment_tokens,
    int total_tokens,
    int heads,
    int head_dim,
    float scale,
    int is_bf16,
    cudaStream_t stream) {
  if (is_bf16) {
    return apxinf::attention::kernels::launch_segmented_attention<__nv_bfloat16>(
        query, key, value, offsets, output,
        segments, max_segment_tokens, total_tokens, heads, head_dim, scale, stream);
  }
  return apxinf::attention::kernels::launch_segmented_attention<__half>(
      query, key, value, offsets, output,
      segments, max_segment_tokens, total_tokens, heads, head_dim, scale, stream);
}

cudaError_t launch_laser_flash_attn_split_kv_sm120(
    const void* query,
    const void* key,
    const void* value,
    const uint32_t* cu_seqlens,
    const RingSegmentDesc* ring_segments,
    int num_ring_segments,
    void* output,
    int batch,
    int q_tokens,
    int kv_tokens,
    int kv_stride,
    int q_heads,
    int kv_heads,
    int head_dim,
    int segments,
    int causal,
    int window_size,
    int banded_width,
    float scale,
    int is_bf16,
    cudaStream_t stream,
    int layout_bhsd,
    int use_pdl,
    const void* key2,
    const void* value2,
    int kv_seg0_len,
    int kv2_stride) {
  if (q_heads <= 0 || kv_heads <= 0 || (q_heads % kv_heads) != 0 || head_dim <= 0) {
    return cudaErrorInvalidValue;
  }
  const bool two_seg =
      (key2 != nullptr && value2 != nullptr &&
       kv_seg0_len > 0 && kv_tokens >= kv_seg0_len);
  const int actual_stride =
      (kv_stride > 0) ? kv_stride : (two_seg ? kv_seg0_len : kv_tokens);
  const int actual_stride2 =
      (kv2_stride > 0) ? kv2_stride : (two_seg ? (kv_tokens - kv_seg0_len) : 0);
  const bool has_legacy_ring = (!two_seg && ring_segments != nullptr && num_ring_segments > 0);
  constexpr int threads = 128;

  // Split-KV vectorized Flash-Decoding path for short-Q / cross-attention / decode (q_tokens < 40, kv_tokens >= 64).
  if (is_bf16 && cu_seqlens == nullptr && !has_legacy_ring &&
      q_tokens > 0 && q_tokens < 40 && kv_tokens >= 64 && head_dim <= 256 && (head_dim % 8) == 0 && batch > 0 &&
      ((reinterpret_cast<uintptr_t>(query) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(key) & 15) == 0) &&
      ((reinterpret_cast<uintptr_t>(value) & 15) == 0) &&
      (!two_seg || (((reinterpret_cast<uintptr_t>(key2) & 15) == 0) &&
                    ((reinterpret_cast<uintptr_t>(value2) & 15) == 0))) &&
      ((reinterpret_cast<uintptr_t>(output) & 15) == 0)) {
    if (g_flash_splitkv_scratch == nullptr) {
      cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
        init_flash_splitkv_scratch(0);
      }
    }
    if (g_flash_splitkv_scratch != nullptr) {
      int split_k = std::min(16, std::max(1, (kv_tokens + 31) / 32));
      const int64_t base_rows = static_cast<int64_t>(batch) * q_heads * q_tokens;
      while (split_k > 1 &&
             base_rows * split_k * static_cast<int64_t>(head_dim + 2) >
                 static_cast<int64_t>(kFlashSplitKvScratchFloats)) {
        split_k >>= 1;
      }
      if (split_k >= 2) {
        constexpr int BQ = 8;
        const int64_t total_rows = base_rows * split_k;
        float* partial_o = g_flash_splitkv_scratch;
        float* partial_m = partial_o + total_rows * head_dim;
        float* partial_l = partial_m + total_rows;
        dim3 sk_grid((q_tokens + BQ - 1) / BQ, q_heads, batch * split_k);
        cudaError_t sk_err = cudaSuccess;
        if (two_seg) {
          sk_err = launch_with_pdl(
              flash_attn_split_kv_vec_bf16_kernel<BQ, true>, sk_grid, dim3(128), 0, stream, use_pdl,
              static_cast<const __nv_bfloat16*>(query),
              static_cast<const __nv_bfloat16*>(key),
              static_cast<const __nv_bfloat16*>(value),
              static_cast<const __nv_bfloat16*>(key2),
              static_cast<const __nv_bfloat16*>(value2),
              kv_seg0_len, actual_stride2,
              partial_o, partial_m, partial_l,
              batch, q_tokens, kv_tokens, actual_stride, q_heads, kv_heads, head_dim,
              split_k, causal, window_size, banded_width, layout_bhsd, scale);
        } else {
          sk_err = launch_with_pdl(
              flash_attn_split_kv_vec_bf16_kernel<BQ, false>, sk_grid, dim3(128), 0, stream, use_pdl,
              static_cast<const __nv_bfloat16*>(query),
              static_cast<const __nv_bfloat16*>(key),
              static_cast<const __nv_bfloat16*>(value),
              nullptr, nullptr, 0, 0,
              partial_o, partial_m, partial_l,
              batch, q_tokens, kv_tokens, actual_stride, q_heads, kv_heads, head_dim,
              split_k, causal, window_size, banded_width, layout_bhsd, scale);
        }
        if (sk_err != cudaSuccess) return sk_err;
        dim3 m_grid(q_tokens, q_heads, batch);
        return launch_with_pdl(
            flash_attn_split_kv_merge_kernel, m_grid, dim3(32), 0, stream, use_pdl,
            partial_o, partial_m, partial_l,
            static_cast<__nv_bfloat16*>(output),
            batch, q_tokens, q_heads, head_dim, split_k, layout_bhsd);
      }
    }
  }

  // TensorCore mma.sync.m16n8k16 FlashAttention-2 path for BF16 prefill/ViT (q_tokens >= 40, head_dim % 8 == 0, <= 256).
  if (is_bf16 && cu_seqlens == nullptr && !has_legacy_ring &&
      q_tokens >= 40 && head_dim <= 256 && (head_dim % 8) == 0 && batch > 0 &&
      ((reinterpret_cast<uintptr_t>(query) & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(key) & 3) == 0) &&
      ((reinterpret_cast<uintptr_t>(value) & 3) == 0) &&
      (!two_seg || (((reinterpret_cast<uintptr_t>(key2) & 3) == 0) &&
                    ((reinterpret_cast<uintptr_t>(value2) & 3) == 0))) &&
      ((reinterpret_cast<uintptr_t>(output) & 3) == 0)) {
    const int aligned_hd = (head_dim + 15) & ~15;
    const int hd_pad = aligned_hd + 8;
    const auto* k2p = static_cast<const __nv_bfloat16*>(key2);
    const auto* v2p = static_cast<const __nv_bfloat16*>(value2);
    if (head_dim <= 128) {
      constexpr int BKV = 32;
      const size_t msmem_bytes = static_cast<size_t>(2 * BKV * hd_pad) * sizeof(__nv_bfloat16);
      if (q_tokens <= 48) {
        constexpr int BQ = 48;
        dim3 mgrid((q_tokens + BQ - 1) / BQ, q_heads, batch);
        if (two_seg) {
          return launch_with_pdl(
              flash_attn_mma_bf16_kernel<BQ, BKV, 16, false, true>, mgrid, dim3(96), msmem_bytes, stream, use_pdl,
              static_cast<const __nv_bfloat16*>(query),
              static_cast<const __nv_bfloat16*>(key),
              static_cast<const __nv_bfloat16*>(value),
              k2p, v2p, kv_seg0_len, actual_stride2,
              static_cast<__nv_bfloat16*>(output),
              batch, q_tokens, kv_tokens, actual_stride, q_heads, kv_heads, head_dim,
              causal, window_size, banded_width, layout_bhsd, scale);
        }
        return launch_with_pdl(
            flash_attn_mma_bf16_kernel<BQ, BKV, 16, false, false>, mgrid, dim3(96), msmem_bytes, stream, use_pdl,
            static_cast<const __nv_bfloat16*>(query),
            static_cast<const __nv_bfloat16*>(key),
            static_cast<const __nv_bfloat16*>(value),
            nullptr, nullptr, 0, 0,
            static_cast<__nv_bfloat16*>(output),
            batch, q_tokens, kv_tokens, actual_stride, q_heads, kv_heads, head_dim,
            causal, window_size, banded_width, layout_bhsd, scale);
      }
      constexpr int BQ = 64;
      dim3 mgrid((q_tokens + BQ - 1) / BQ, q_heads, batch);
      if (two_seg) {
        return launch_with_pdl(
            flash_attn_mma_bf16_kernel<BQ, BKV, 16, false, true>, mgrid, dim3(128), msmem_bytes, stream, use_pdl,
            static_cast<const __nv_bfloat16*>(query),
            static_cast<const __nv_bfloat16*>(key),
            static_cast<const __nv_bfloat16*>(value),
            k2p, v2p, kv_seg0_len, actual_stride2,
            static_cast<__nv_bfloat16*>(output),
            batch, q_tokens, kv_tokens, actual_stride, q_heads, kv_heads, head_dim,
            causal, window_size, banded_width, layout_bhsd, scale);
      }
      return launch_with_pdl(
          flash_attn_mma_bf16_kernel<BQ, BKV, 16, false, false>, mgrid, dim3(128), msmem_bytes, stream, use_pdl,
          static_cast<const __nv_bfloat16*>(query),
          static_cast<const __nv_bfloat16*>(key),
          static_cast<const __nv_bfloat16*>(value),
          nullptr, nullptr, 0, 0,
          static_cast<__nv_bfloat16*>(output),
          batch, q_tokens, kv_tokens, actual_stride, q_heads, kv_heads, head_dim,
          causal, window_size, banded_width, layout_bhsd, scale);
    } else {
      constexpr int BQ = 64;
      constexpr int BKV = 32;
      dim3 mgrid((q_tokens + BQ - 1) / BQ, q_heads, batch);
      const size_t msmem_bytes = static_cast<size_t>(2 * BKV * hd_pad) * sizeof(__nv_bfloat16);
      if (two_seg) {
        return launch_with_pdl(
            flash_attn_mma_bf16_kernel<BQ, BKV, 32, false, true>, mgrid, dim3(128), msmem_bytes, stream, use_pdl,
            static_cast<const __nv_bfloat16*>(query),
            static_cast<const __nv_bfloat16*>(key),
            static_cast<const __nv_bfloat16*>(value),
            k2p, v2p, kv_seg0_len, actual_stride2,
            static_cast<__nv_bfloat16*>(output),
            batch, q_tokens, kv_tokens, actual_stride, q_heads, kv_heads, head_dim,
            causal, window_size, banded_width, layout_bhsd, scale);
      }
      return launch_with_pdl(
          flash_attn_mma_bf16_kernel<BQ, BKV, 32, false, false>, mgrid, dim3(128), msmem_bytes, stream, use_pdl,
          static_cast<const __nv_bfloat16*>(query),
          static_cast<const __nv_bfloat16*>(key),
          static_cast<const __nv_bfloat16*>(value),
          nullptr, nullptr, 0, 0,
          static_cast<__nv_bfloat16*>(output),
          batch, q_tokens, kv_tokens, actual_stride, q_heads, kv_heads, head_dim,
          causal, window_size, banded_width, layout_bhsd, scale);
    }
  }

  // Fast Q-tiled SMEM FlashAttention-2 path for prefill / ViT sequences (q_tokens >= 16, head_dim <= 128).
  if (cu_seqlens == nullptr && !has_legacy_ring &&
      q_tokens >= 16 && head_dim <= 128 && batch > 0) {
    constexpr int BQ = 16;
    constexpr int BKV = 32;
    dim3 qgrid((q_tokens + BQ - 1) / BQ, q_heads, batch);
    const size_t qsmem_bytes = static_cast<size_t>(2 * BKV * head_dim) * sizeof(__nv_bfloat16);
    if (is_bf16) {
      if (two_seg) {
        return launch_with_pdl(
            flash_attn_qtiled_smem_kernel<__nv_bfloat16, BQ, BKV, true>,
            qgrid, threads, qsmem_bytes, stream, use_pdl,
            static_cast<const __nv_bfloat16*>(query),
            static_cast<const __nv_bfloat16*>(key),
            static_cast<const __nv_bfloat16*>(value),
            static_cast<const __nv_bfloat16*>(key2),
            static_cast<const __nv_bfloat16*>(value2),
            kv_seg0_len, actual_stride2,
            static_cast<__nv_bfloat16*>(output),
            batch, q_tokens, kv_tokens, actual_stride, q_heads, kv_heads, head_dim,
            causal, window_size, banded_width, layout_bhsd, scale);
      } else {
        return launch_with_pdl(
            flash_attn_qtiled_smem_kernel<__nv_bfloat16, BQ, BKV, false>,
            qgrid, threads, qsmem_bytes, stream, use_pdl,
            static_cast<const __nv_bfloat16*>(query),
            static_cast<const __nv_bfloat16*>(key),
            static_cast<const __nv_bfloat16*>(value),
            nullptr, nullptr, 0, 0,
            static_cast<__nv_bfloat16*>(output),
            batch, q_tokens, kv_tokens, actual_stride, q_heads, kv_heads, head_dim,
            causal, window_size, banded_width, layout_bhsd, scale);
      }
    } else {
      if (two_seg) {
        return launch_with_pdl(
            flash_attn_qtiled_smem_kernel<__half, BQ, BKV, true>,
            qgrid, threads, qsmem_bytes, stream, use_pdl,
            static_cast<const __half*>(query),
            static_cast<const __half*>(key),
            static_cast<const __half*>(value),
            static_cast<const __half*>(key2),
            static_cast<const __half*>(value2),
            kv_seg0_len, actual_stride2,
            static_cast<__half*>(output),
            batch, q_tokens, kv_tokens, actual_stride, q_heads, kv_heads, head_dim,
            causal, window_size, banded_width, layout_bhsd, scale);
      } else {
        return launch_with_pdl(
            flash_attn_qtiled_smem_kernel<__half, BQ, BKV, false>,
            qgrid, threads, qsmem_bytes, stream, use_pdl,
            static_cast<const __half*>(query),
            static_cast<const __half*>(key),
            static_cast<const __half*>(value),
            nullptr, nullptr, 0, 0,
            static_cast<__half*>(output),
            batch, q_tokens, kv_tokens, actual_stride, q_heads, kv_heads, head_dim,
            causal, window_size, banded_width, layout_bhsd, scale);
      }
    }
  }

  const int grid_z = (cu_seqlens != nullptr && segments > 0) ? segments : batch;
  const size_t smem_floats = (head_dim <= 256)
                                 ? static_cast<size_t>(8 + 4 * head_dim)
                                 : static_cast<size_t>(2 * head_dim + 8);
  const size_t smem_bytes = smem_floats * sizeof(float);
  dim3 grid(q_tokens, q_heads, grid_z);

  if (is_bf16) {
    return launch_with_pdl(
        flash_attn_online_softmax_kernel<__nv_bfloat16>,
        grid, threads, smem_bytes, stream, use_pdl,
        static_cast<const __nv_bfloat16*>(query),
        static_cast<const __nv_bfloat16*>(key),
        static_cast<const __nv_bfloat16*>(value),
        static_cast<const __nv_bfloat16*>(key2),
        static_cast<const __nv_bfloat16*>(value2),
        two_seg ? kv_seg0_len : 0, actual_stride2,
        cu_seqlens, ring_segments, num_ring_segments,
        static_cast<__nv_bfloat16*>(output),
        batch, q_tokens, kv_tokens, actual_stride, q_heads, kv_heads, head_dim,
        segments, causal, window_size, banded_width, layout_bhsd, scale);
  } else {
    return launch_with_pdl(
        flash_attn_online_softmax_kernel<__half>,
        grid, threads, smem_bytes, stream, use_pdl,
        static_cast<const __half*>(query),
        static_cast<const __half*>(key),
        static_cast<const __half*>(value),
        static_cast<const __half*>(key2),
        static_cast<const __half*>(value2),
        two_seg ? kv_seg0_len : 0, actual_stride2,
        cu_seqlens, ring_segments, num_ring_segments,
        static_cast<__half*>(output),
        batch, q_tokens, kv_tokens, actual_stride, q_heads, kv_heads, head_dim,
        segments, causal, window_size, banded_width, layout_bhsd, scale);
  }
}

}  // namespace laser_hal
