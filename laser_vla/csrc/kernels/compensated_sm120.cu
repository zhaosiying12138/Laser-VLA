// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0
// ATTRIBUTION: source_repo=laser-vla-local commit=compensated-bf16-v1 file=csrc/kernels/compensated_sm120.cu symbol=laser_pair_norm_sm120;laser_pair_gemm_sm120;laser_pair_gelu_sm120;laser_pair_rope_sm120;laser_pair_attention_sm120 license=Apache-2.0
// Original SM120 compensated BF16 operations. All matrix products use BF16
// inputs and FP32 accumulators. A pair retains the rounding residual of an
// activation, without re-encoding or duplicating the learned weights.

#include "laser_compensated.h"
#include "laser_pdl_helper.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>

namespace laser_hal {
namespace {
using Bf = __nv_bfloat16;

__device__ __forceinline__ void split(float x, Bf* hi, Bf* lo, int64_t idx) {
  Bf h = __float2bfloat16_rn(x);
  hi[idx] = h;
  lo[idx] = __float2bfloat16_rn(x - __bfloat162float(h));
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int k = 16; k; k /= 2) x += __shfl_xor_sync(0xffffffffu, x, k);
  return x;
}

// A second pass over centered values avoids loss of significance for narrow
// distributions with a large common offset. The carry is never rounded to BF16.
__global__ void pair_norm(const float* x, const float* res, const Bf* gamma,
                          const Bf* beta, Bf* hi, Bf* lo, float* sum,
                          int cols, float eps) {
  pdl_wait();
  __shared__ float partial[8];
  const int t = threadIdx.x;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
  float value = 0;
  for (int j = t; j < cols; j += 256) {
    const float z = x[base + j] + (res ? res[base + j] : 0.f);
    if (sum) sum[base + j] = z;
    value += z;
  }
  value = warp_sum(value);
  if (!(t & 31)) partial[t >> 5] = value;
  __syncthreads();
  const float mean = warp_sum((t & 31) < 8 ? partial[t & 31] : 0.f) / cols;
  __syncthreads();
  value = 0;
  for (int j = t; j < cols; j += 256) {
    const float v = x[base + j] + (res ? res[base + j] : 0.f) - mean;
    value = fmaf(v, v, value);
  }
  value = warp_sum(value);
  if (!(t & 31)) partial[t >> 5] = value;
  __syncthreads();
  const float inv = rsqrtf(warp_sum((t & 31) < 8 ? partial[t & 31] : 0.f) / cols + eps);
  for (int j = t; j < cols; j += 256) {
    const float v = x[base + j] + (res ? res[base + j] : 0.f) - mean;
    split(fmaf(v * inv, __bfloat162float(gamma[j]), __bfloat162float(beta[j])),
          hi, lo, base + j);
  }
  __syncthreads();
  pdl_trigger();
}

__global__ void pair_gelu(const float* x, Bf* hi, Bf* lo, int64_t count) {
  pdl_wait();
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float v = x[i];
    float arg = 0.7978845608028654f * fmaf(0.044715f * v * v, v, v);
    split((0.5f * v) * (1.f + tanhf(arg)), hi, lo, i);
  }
  __syncthreads();
  pdl_trigger();
}

// Pack [B,S,3,H,D] into a pair of [3,B,H,Sp,D] planes. The V submatrix
// is transposed per head, so all right MMA operands use column-major K.
__global__ void pair_rope(const float* qkv, const Bf* cosine, const Bf* sine,
                          Bf* packed, int B, int S, int H, int D, int Sp) {
  pdl_wait();
  __shared__ float sv[16][65];
  const int h = blockIdx.z % H, b = blockIdx.z / H;
  const int tile = blockIdx.x * 16, col = blockIdx.y * 32;
  const int d = col + threadIdx.x, half = D / 2;
  const int64_t mat = static_cast<int64_t>(Sp) * D;
  const int64_t plane = mat * B * H;
  Bf* hi = packed + blockIdx.z * mat;
  Bf* lo = hi + 3 * plane;
  for (int r = threadIdx.y; r < 16; r += 8) {
    const int s = tile + r;
    if (d < half) {
      const bool live = s < S;
      const int64_t cs = static_cast<int64_t>(s) * half + d;
      const float c = live ? __bfloat162float(cosine[cs]) : 0.f;
      const float u = live ? __bfloat162float(sine[cs]) : 0.f;
      const int64_t base = ((static_cast<int64_t>(b) * S + s) * 3 * H + h) * D + d;
#pragma unroll
      for (int branch = 0; branch < 2; ++branch) {
        const int64_t in = base + branch * H * D;
        const float a = live ? qkv[in] : 0.f, z = live ? qkv[in + half] : 0.f;
        const int64_t out = branch * plane + static_cast<int64_t>(s) * D + d;
        split(fmaf(a, c, -z * u), hi, lo, out);
        split(fmaf(z, c, a * u), hi, lo, out + half);
      }
      sv[r][threadIdx.x] = live ? qkv[base + 2 * H * D] : 0.f;
      sv[r][threadIdx.x + 32] = live ? qkv[base + 2 * H * D + half] : 0.f;
    }
  }
  __syncthreads();
  const int t = threadIdx.y * 32 + threadIdx.x;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = (t >> 4) + j * 16;
    const int f = col + (c & 31);
    if (f < half) {
      const int row = f + (c >= 32 ? half : 0);
      const int64_t out = 2 * plane + static_cast<int64_t>(row) * Sp + tile + (t & 15);
      split(sv[t & 15][c], hi, lo, out);
    }
  }
  __syncthreads();
  pdl_trigger();
}

__device__ __forceinline__ uint32_t pack2(float a, float b) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(a)) |
         (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16);
}
__device__ __forceinline__ uint32_t load2(const Bf* p) {
  return *reinterpret_cast<const uint32_t*>(p);
}
__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void paired_mma(float* c, const uint32_t* ah,
                                          const uint32_t* al, const Bf* bh,
                                          const Bf* bl) {
  uint32_t b0 = load2(bh), b1 = load2(bh + 8);
  // The omitted low-low term is second order in BF16 unit roundoff.
  mma(c, al, b0, b1);
  mma(c, ah, load2(bl), load2(bl + 8));
  mma(c, ah, b0, b1);
}
__device__ __forceinline__ float quad_max(float a) {
  a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
  return fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
}
__device__ __forceinline__ float quad_sum(float a) {
  a += __shfl_xor_sync(0xffffffffu, a, 1);
  return a + __shfl_xor_sync(0xffffffffu, a, 2);
}

// One warp owns 16 queries by at most 64 output columns. Additional column
// tiles are independent. Online normalization does not materialize S x S.
__global__ void pair_attention(const Bf* packed, Bf* high, Bf* low,
                               int B, int S, int H, int D, int Sp, float scale) {
  pdl_wait();
  const int row = threadIdx.x >> 2, k2 = (threadIdx.x & 3) * 2;
  const int q = blockIdx.x * 16 + row, first = blockIdx.y * 64;
  const int h = blockIdx.z % H, b = blockIdx.z / H;
  const int64_t mat = static_cast<int64_t>(Sp) * D;
  const int64_t plane = mat * B * H, stride = 3 * plane;
  const Bf* qm = packed + mat * blockIdx.z;
  const Bf* km = qm + plane;
  const Bf* vm = km + plane;
  float acc[8][4] = {};
  float peak[2] = {-CUDART_INF_F, -CUDART_INF_F}, z[2] = {};
  for (int tile = 0; tile < S; tile += 16) {
    float scores[2][4] = {};
    for (int k = 0; k < D; k += 16) {
      const Bf* qp = qm + static_cast<int64_t>(q) * D + k + k2;
      uint32_t a[4], al[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col = (j & 1) * 8 * D + (j >> 1) * 8;
        a[j] = load2(qp + col);
        al[j] = load2(qp + stride + col);
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const Bf* kp = km + static_cast<int64_t>(tile + row + j * 8) * D + k + k2;
        paired_mma(scores[j], a, al, kp, kp + stride);
      }
    }
    uint32_t p[4], pl[4];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float s[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int token = tile + k2 + (j >> 1) * 8 + (j & 1);
        s[j] = token < S ? scores[j >> 1][2 * r + (j & 1)] * scale : -CUDART_INF_F;
      }
      const float next = quad_max(fmaxf(peak[r], fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]))));
      const float corr = __expf(peak[r] - next);
      peak[r] = next;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc[j][2 * r] *= corr;
        acc[j][2 * r + 1] *= corr;
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) s[j] = __expf(s[j] - next);
      z[r] = fmaf(corr, z[r], quad_sum((s[0] + s[1]) + (s[2] + s[3])));
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float x = s[j * 2], y = s[j * 2 + 1];
        const auto v = __floats2bfloat162_rn(x, y);
        const float2 rounded = __bfloat1622float2(v);
        p[j * 2 + r] = pack2(x, y);
        pl[j * 2 + r] = pack2(x - rounded.x, y - rounded.y);
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (first + 8 * j < D) {
        const Bf* vp = vm + static_cast<int64_t>(first + j * 8 + row) * Sp + tile + k2;
        paired_mma(acc[j], p, pl, vp, vp + stride);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (first + j * 8 >= D) continue;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      if (q + r * 8 >= S) continue;
      const int64_t ix = ((static_cast<int64_t>(b) * S + q + r * 8) * H + h) * D + first + j * 8 + k2;
      split(acc[j][2 * r] / z[r], high, low, ix);
      split(acc[j][2 * r + 1] / z[r], high, low, ix + 1);
    }
  }
  __syncwarp();
  pdl_trigger();
}
}  // namespace

cudaError_t launch_pair_norm(const KernelShapeMeta& m, const void* x, const void* residual,
                             const void* gamma, const void* beta, void* hi, void* lo,
                             void* sum, cudaStream_t st) {
  if (!x || !gamma || !beta || !hi || !lo || m.M <= 0 || m.M > INT32_MAX ||
      m.K <= 0 || m.K > INT32_MAX || m.eps < 0 || (m.has_residual && !residual))
    return cudaErrorInvalidValue;
  return launch_with_pdl(pair_norm, dim3(m.M), dim3(256), 0, st, m.use_pdl,
                         static_cast<const float*>(x), static_cast<const float*>(residual),
                         static_cast<const Bf*>(gamma), static_cast<const Bf*>(beta),
                         static_cast<Bf*>(hi), static_cast<Bf*>(lo), static_cast<float*>(sum),
                         static_cast<int>(m.K), m.eps);
}

cudaError_t launch_pair_gemm(const KernelShapeMeta& m, const void* hi, const void* lo,
                             const void* weight, const void* bias, void* out, cudaStream_t st) {
  if (!hi || !lo || !weight || !out || m.M <= 0 || m.N <= 0 || m.K <= 0 ||
      m.K % 4 || (m.has_bias && !bias)) return cudaErrorInvalidValue;
  // Reuse the same BF16 weight binding in both products. C and D alias only
  // in the second cuBLASLt operation, with identical FP32 matrix descriptors.
  KernelShapeMeta op{};
  op.M = m.M; op.N = m.N; op.K = m.K;
  op.dtype_out = LASER_DTYPE_FP32;
  op.has_bias = bias != nullptr;
  op.use_pdl = 0;
  if (!try_cublaslt_matmul_sm120(hi, weight, nullptr, nullptr, bias, nullptr, out, op, st))
    return cudaErrorNotSupported;
  op.has_bias = 0;
  op.has_residual = 1;
  op.epilogue = LASER_EPILOGUE_RESIDUAL_ADD;
  if (!try_cublaslt_matmul_sm120(lo, weight, nullptr, nullptr, nullptr, out, out, op, st))
    return cudaErrorNotSupported;
  return cudaGetLastError();
}

cudaError_t launch_pair_gelu(const KernelShapeMeta& m, const void* x, void* hi, void* lo,
                             cudaStream_t st) {
  if (!x || !hi || !lo || m.M <= 0 || m.N <= 0 || m.M > (INT64_MAX - 255) / m.N)
    return cudaErrorInvalidValue;
  int64_t count = m.M * m.N;
  return launch_with_pdl(pair_gelu, dim3(std::min<int64_t>(65535, (count + 255) / 256)),
                         dim3(256), 0, st, m.use_pdl, static_cast<const float*>(x),
                         static_cast<Bf*>(hi), static_cast<Bf*>(lo), count);
}

static bool pair_layout_valid(const KernelShapeMeta& m) {
  return m.batch > 0 && m.q_heads > 0 && m.q_heads == m.kv_heads &&
         m.batch <= 65535 / m.q_heads && m.head_dim > 0 && m.head_dim % 16 == 0 &&
         m.head_dim <= 65535 * 64 && m.q_heads <= INT32_MAX / 3 / m.head_dim &&
         m.q_tokens > 0 && m.q_tokens <= INT32_MAX - 15 && m.kv_tokens == m.q_tokens &&
         m.layout_bhsd == 0 && m.causal == 0;
}

cudaError_t launch_pair_rope(const KernelShapeMeta& m, const void* qkv, const void* cosine,
                             const void* sine, void* packed, cudaStream_t st) {
  if (!qkv || !cosine || !sine || !packed || !pair_layout_valid(m)) return cudaErrorInvalidValue;
  const int sp = (m.q_tokens + 15) & ~15;
  return launch_with_pdl(pair_rope, dim3(sp / 16, (m.head_dim + 63) / 64, m.batch * m.q_heads),
                         dim3(32, 8), 0, st, m.use_pdl, static_cast<const float*>(qkv),
                         static_cast<const Bf*>(cosine), static_cast<const Bf*>(sine),
                         static_cast<Bf*>(packed), m.batch, m.q_tokens, m.q_heads, m.head_dim, sp);
}

cudaError_t launch_pair_attention(const KernelShapeMeta& m, const void* packed, void* hi,
                                  void* lo, cudaStream_t st) {
  if (!packed || !hi || !lo || !pair_layout_valid(m) || !std::isfinite(m.scale))
    return cudaErrorInvalidValue;
  const int sp = (m.q_tokens + 15) & ~15;
  return launch_with_pdl(pair_attention, dim3(sp / 16, (m.head_dim + 63) / 64, m.batch * m.q_heads),
                         dim3(32), 0, st, m.use_pdl, static_cast<const Bf*>(packed),
                         static_cast<Bf*>(hi), static_cast<Bf*>(lo), m.batch, m.q_tokens,
                         m.q_heads, m.head_dim, sp, m.scale);
}

}  // namespace laser_hal
