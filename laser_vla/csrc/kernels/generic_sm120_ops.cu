// SPDX-License-Identifier: Apache-2.0
// ATTRIBUTION: source_repo=laser-vla-local commit=phase2-sm120 file=csrc/kernels/generic_sm120_ops.cu symbol=laser_patch_conv_sm120 license=Apache-2.0
// ATTRIBUTION: source_repo=laser-vla-local commit=phase2-sm120 file=csrc/kernels/generic_sm120_ops.cu symbol=laser_gather_embed_sm120;laser_transpose_nd_sm120;laser_slice_insert_pad_sm120;laser_elem_generic_sm120;laser_reduce_generic_sm120 license=Apache-2.0

#include "laser_generic_ops.h"
#include "laser_pdl_helper.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <math.h>
#include <mutex>
#include <stdexcept>
#include <type_traits>

namespace laser_hal {
namespace {

constexpr size_t kPatchIm2colWsBytes = 32ULL * 1024 * 1024;

struct GenericWsState {
  std::once_flag init_once;
  void* patch_im2col_ws = nullptr;
  bool ready = false;
};

GenericWsState& generic_ws_state() {
  static GenericWsState s;
  return s;
}

void init_generic_ws_impl(int device_id) {
  auto& st = generic_ws_state();
  std::call_once(st.init_once, [device_id, &st]() {
    int dev = device_id;
    if (dev >= 0) {
      (void)cudaSetDevice(dev);
    }
    if (cudaMalloc(&st.patch_im2col_ws, kPatchIm2colWsBytes) == cudaSuccess) {
      (void)cudaMemset(st.patch_im2col_ws, 0, kPatchIm2colWsBytes);
      st.ready = true;
    } else {
      st.patch_im2col_ws = nullptr;
      st.ready = false;
      (void)cudaGetLastError();
    }
  });
}

inline bool ensure_generic_ws_ready(cudaStream_t stream) {
  auto& st = generic_ws_state();
  if (st.ready) return true;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamGetCaptureInfo(stream, &cap, nullptr) == cudaSuccess) {
    if (cap == cudaStreamCaptureStatusNone) {
      init_generic_ws_impl(-1);
    } else if (cap == cudaStreamCaptureStatusActive) {
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) {
        init_generic_ws_impl(-1);
        (void)cudaThreadExchangeStreamCaptureMode(&mode);
      } else {
        (void)cudaGetLastError();
      }
    }
  }
  return st.ready;
}

template <bool kIsChw>
__global__ void patch_im2col_bf16_kernel(
    const __nv_bfloat16* __restrict__ input_ptr,
    __nv_bfloat16* __restrict__ im2col_out,
    int32_t in_c,
    int32_t in_t, int32_t in_h, int32_t in_w,
    int32_t out_t, int32_t out_h, int32_t out_w,
    int32_t kt, int32_t kh, int32_t kw,
    int32_t st, int32_t sh, int32_t sw,
    int32_t K_patch,
    int32_t K_pad) {
#if __CUDA_ARCH__ >= 900
  pdl_wait();
#endif
  const int32_t n_patches = out_t * out_h * out_w;
  const int32_t patch_global = blockIdx.x;
  const int32_t b = patch_global / n_patches;
  const int32_t p = patch_global % n_patches;
  const int32_t ot = p / (out_h * out_w);
  const int32_t rem = p % (out_h * out_w);
  const int32_t oh = rem / out_w;
  const int32_t ow = rem % out_w;

  const int32_t t0 = ot * st;
  const int32_t h0 = oh * sh;
  const int32_t w0 = ow * sw;
  const int64_t in_hw = static_cast<int64_t>(in_h) * in_w;
  const int64_t in_thw = static_cast<int64_t>(in_t) * in_hw;
  const int32_t khw = kh * kw;
  const int32_t k_spatial = kt * khw;
  __nv_bfloat16* dst = im2col_out + static_cast<int64_t>(patch_global) * K_pad;
  const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.0f);

  for (int32_t k = threadIdx.x; k < K_pad; k += blockDim.x) {
    __nv_bfloat16 v = zero_bf16;
    if (k < K_patch) {
      int32_t ic, kr;
      if constexpr (kIsChw) {
        ic = k / k_spatial;
        kr = k % k_spatial;
      } else {
        kr = k / in_c;
        ic = k % in_c;
      }
      const int32_t dt = kr / khw;
      const int32_t hw_r = kr % khw;
      const int32_t dh = hw_r / kw;
      const int32_t dw = hw_r % kw;
      const int32_t it = t0 + dt;
      const int32_t ih = h0 + dh;
      const int32_t iw = w0 + dw;
      if (it < in_t && ih < in_h && iw < in_w) {
        const int64_t idx = kIsChw
            ? (((static_cast<int64_t>(b) * in_c + ic) * in_thw) +
               (static_cast<int64_t>(it) * in_hw + static_cast<int64_t>(ih) * in_w + iw))
            : ((((static_cast<int64_t>(b) * in_t + it) * in_h + ih) * in_w + iw) * in_c + ic);
        v = input_ptr[idx];
      }
    }
    dst[k] = v;
  }
  __syncthreads();
#if __CUDA_ARCH__ >= 900
  pdl_trigger();
#endif
}

__global__ void pad_bf16_rows_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int32_t rows,
    int32_t K_src,
    int32_t K_pad) {
#if __CUDA_ARCH__ >= 900
  pdl_wait();
#endif
  const int64_t total = static_cast<int64_t>(rows) * K_pad;
  const __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int32_t r = static_cast<int32_t>(idx / K_pad);
    const int32_t c = static_cast<int32_t>(idx % K_pad);
    dst[idx] = (c < K_src) ? src[static_cast<int64_t>(r) * K_src + c] : z;
  }
  __syncthreads();
#if __CUDA_ARCH__ >= 900
  pdl_trigger();
#endif
}

template <bool kOutNchw, bool kOutF32>
__global__ void patch_conv_post_kernel(
    const void* __restrict__ gemm_in,
    const void* __restrict__ bias_ptr,
    const void* __restrict__ pos_add_ptr,
    void* __restrict__ out_ptr,
    int32_t B,
    int32_t n_patches,
    int32_t out_c) {
#if __CUDA_ARCH__ >= 900
  pdl_wait();
#endif
  // Preserve the accumulator precision of a requested FP32 convolution.
  using Accum = std::conditional_t<kOutF32, float, __nv_bfloat16>;
  auto* data = static_cast<const Accum*>(gemm_in);
  if constexpr (!kOutNchw) {
    const int64_t total = static_cast<int64_t>(B) * n_patches * out_c;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
      const int32_t oc = static_cast<int32_t>(idx % out_c);
      float v = static_cast<float>(data[idx]);
      if (bias_ptr != nullptr) {
        v += kOutF32 ? static_cast<const float*>(bias_ptr)[oc]
                     : __bfloat162float(static_cast<const __nv_bfloat16*>(bias_ptr)[oc]);
      }
      if (pos_add_ptr != nullptr) {
        v += kOutF32 ? static_cast<const float*>(pos_add_ptr)[idx]
                     : __bfloat162float(static_cast<const __nv_bfloat16*>(pos_add_ptr)[idx]);
      }
      if constexpr (kOutF32) {
        static_cast<float*>(out_ptr)[idx] = v;
      } else {
        static_cast<__nv_bfloat16*>(out_ptr)[idx] = __float2bfloat16_rn(v);
      }
    }
  } else {
    __shared__ Accum tile[32][33];
    const int32_t b = static_cast<int32_t>(blockIdx.z);
    const int32_t oc_base = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t p_base = static_cast<int32_t>(blockIdx.y) * 32;
    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t ty = static_cast<int32_t>(threadIdx.y);

#pragma unroll
    for (int r = 0; r < 32; r += 8) {
      const int32_t p = p_base + ty + r;
      const int32_t oc = oc_base + tx;
      if (p < n_patches && oc < out_c) {
        tile[ty + r][tx] =
            data[(static_cast<int64_t>(b) * n_patches + p) * out_c + oc];
      }
    }
    __syncthreads();

#pragma unroll
    for (int r = 0; r < 32; r += 8) {
      const int32_t oc = oc_base + ty + r;
      const int32_t p = p_base + tx;
      if (oc < out_c && p < n_patches) {
        float v = static_cast<float>(tile[tx][ty + r]);
        if (bias_ptr != nullptr) {
          v += kOutF32 ? static_cast<const float*>(bias_ptr)[oc]
                       : __bfloat162float(static_cast<const __nv_bfloat16*>(bias_ptr)[oc]);
        }
        const int64_t out_idx = (static_cast<int64_t>(b) * out_c + oc) * n_patches + p;
        if (pos_add_ptr != nullptr) {
          v += kOutF32 ? static_cast<const float*>(pos_add_ptr)[out_idx]
                       : __bfloat162float(static_cast<const __nv_bfloat16*>(pos_add_ptr)[out_idx]);
        }
        if constexpr (kOutF32) {
          static_cast<float*>(out_ptr)[out_idx] = v;
        } else {
          static_cast<__nv_bfloat16*>(out_ptr)[out_idx] = __float2bfloat16_rn(v);
        }
      }
    }
  }
  __syncthreads();
#if __CUDA_ARCH__ >= 900
  pdl_trigger();
#endif
}

__device__ __forceinline__ float load_as_float(const void* ptr, int64_t idx, int32_t dtype) {
  switch (dtype) {
    case LASER_DTYPE_FP32:
      return reinterpret_cast<const float*>(ptr)[idx];
    case LASER_DTYPE_BF16:
      return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    case LASER_DTYPE_FP16:
      return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    case LASER_DTYPE_UINT8:
      return static_cast<float>(reinterpret_cast<const uint8_t*>(ptr)[idx]);
    case LASER_DTYPE_INT8:
      return static_cast<float>(reinterpret_cast<const int8_t*>(ptr)[idx]);
    case LASER_DTYPE_INT32:
      return static_cast<float>(reinterpret_cast<const int32_t*>(ptr)[idx]);
    case LASER_DTYPE_INT64:
      return static_cast<float>(reinterpret_cast<const int64_t*>(ptr)[idx]);
    default:
      return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
  }
}

__device__ __forceinline__ void store_from_float(void* ptr, int64_t idx, float v, int32_t dtype) {
  switch (dtype) {
    case LASER_DTYPE_FP32:
      reinterpret_cast<float*>(ptr)[idx] = v;
      break;
    case LASER_DTYPE_BF16:
      reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16_rn(v);
      break;
    case LASER_DTYPE_FP16:
      reinterpret_cast<__half*>(ptr)[idx] = __float2half_rn(v);
      break;
    case LASER_DTYPE_UINT8: {
      float cl = fminf(fmaxf(v, 0.0f), 255.0f);
      reinterpret_cast<uint8_t*>(ptr)[idx] = static_cast<uint8_t>(llrintf(cl));
      break;
    }
    case LASER_DTYPE_INT8: {
      float cl = fminf(fmaxf(v, -128.0f), 127.0f);
      reinterpret_cast<int8_t*>(ptr)[idx] = static_cast<int8_t>(llrintf(cl));
      break;
    }
    case LASER_DTYPE_INT32:
      reinterpret_cast<int32_t*>(ptr)[idx] = static_cast<int32_t>(llrintf(v));
      break;
    case LASER_DTYPE_INT64:
      reinterpret_cast<int64_t*>(ptr)[idx] = static_cast<int64_t>(llrintf(v));
      break;
    default:
      reinterpret_cast<__nv_bfloat16*>(ptr)[idx] = __float2bfloat16_rn(v);
      break;
  }
}

__device__ __forceinline__ uint64_t load_bits_as_u64(const void* ptr, int64_t idx, int32_t dtype) {
  switch (dtype) {
    case LASER_DTYPE_FP32:
    case LASER_DTYPE_INT32:
      return static_cast<uint64_t>(reinterpret_cast<const uint32_t*>(ptr)[idx]);
    case LASER_DTYPE_BF16:
    case LASER_DTYPE_FP16:
      return static_cast<uint64_t>(reinterpret_cast<const uint16_t*>(ptr)[idx]);
    case LASER_DTYPE_UINT8:
    case LASER_DTYPE_INT8:
      return static_cast<uint64_t>(reinterpret_cast<const uint8_t*>(ptr)[idx]);
    case LASER_DTYPE_INT64:
      return reinterpret_cast<const uint64_t*>(ptr)[idx];
    default:
      return static_cast<uint64_t>(reinterpret_cast<const uint16_t*>(ptr)[idx]);
  }
}

__device__ __forceinline__ void store_u64_bits(void* ptr, int64_t idx, uint64_t bits, int32_t dtype) {
  switch (dtype) {
    case LASER_DTYPE_FP32:
    case LASER_DTYPE_INT32:
      reinterpret_cast<uint32_t*>(ptr)[idx] = static_cast<uint32_t>(bits);
      break;
    case LASER_DTYPE_BF16:
    case LASER_DTYPE_FP16:
      reinterpret_cast<uint16_t*>(ptr)[idx] = static_cast<uint16_t>(bits);
      break;
    case LASER_DTYPE_UINT8:
    case LASER_DTYPE_INT8:
      reinterpret_cast<uint8_t*>(ptr)[idx] = static_cast<uint8_t>(bits);
      break;
    case LASER_DTYPE_INT64:
      reinterpret_cast<uint64_t*>(ptr)[idx] = bits;
      break;
    default:
      reinterpret_cast<uint16_t*>(ptr)[idx] = static_cast<uint16_t>(bits);
      break;
  }
}

inline int32_t dtype_bytes(int32_t dtype) {
  switch (dtype) {
    case LASER_DTYPE_FP32:
    case LASER_DTYPE_INT32:
      return 4;
    case LASER_DTYPE_BF16:
    case LASER_DTYPE_FP16:
      return 2;
    case LASER_DTYPE_UINT8:
    case LASER_DTYPE_INT8:
    case LASER_DTYPE_FP8_E4M3:
      return 1;
    case LASER_DTYPE_INT64:
      return 8;
    default:
      return 2;
  }
}

inline bool is_aligned_16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 0xF) == 0;
}

inline bool is_aligned_4(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 0x3) == 0;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
  }
  return val;
}

// =============================================================================
// 1. Patch Conv2D / Conv3D (and strided spatial Conv)
// =============================================================================
// Grid: (B * n_patches, (out_c + 3) / 4), Block: 128 threads (4 warps, 1 oc/warp)
// Caches one input patch [K_patch] into dynamic shared memory when K_patch <= 8192.
template <bool kUseSmemPatch, bool kIsBf16Fast>
__global__ void patch_conv_warp_kernel(
    const void* __restrict__ input_ptr,
    const void* __restrict__ weight_ptr,
    const void* __restrict__ bias_ptr,
    const void* __restrict__ pos_add_ptr,
    void* __restrict__ out_ptr,
    int32_t B, int32_t in_c, int32_t out_c,
    int32_t in_t, int32_t in_h, int32_t in_w,
    int32_t out_t, int32_t out_h, int32_t out_w,
    int32_t kt, int32_t kh, int32_t kw,
    int32_t st, int32_t sh, int32_t sw,
    int32_t is_chw, int32_t out_nchw,
    int32_t dtype_in, int32_t dtype_out) {
#if __CUDA_ARCH__ >= 900
  pdl_wait();
#endif
  extern __shared__ float smem_patch[];

  const int32_t n_patches = out_t * out_h * out_w;
  const int32_t patch_global = blockIdx.x;
  const int32_t b = patch_global / n_patches;
  const int32_t p = patch_global % n_patches;
  const int32_t ot = p / (out_h * out_w);
  const int32_t rem = p % (out_h * out_w);
  const int32_t oh = rem / out_w;
  const int32_t ow = rem % out_w;

  const int32_t K_patch = in_c * kt * kh * kw;
  const int32_t tid = threadIdx.x;
  const int32_t warp_id = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t t0 = ot * st;
  const int32_t h0 = oh * sh;
  const int32_t w0 = ow * sw;

  if constexpr (kUseSmemPatch) {
    const int64_t in_hw = static_cast<int64_t>(in_h) * in_w;
    const int64_t in_thw = static_cast<int64_t>(in_t) * in_hw;
    const int32_t k_spatial = kt * kh * kw;
    for (int32_t k = tid; k < K_patch; k += blockDim.x) {
      int32_t ic, dt, dh, dw;
      if (is_chw) {
        ic = k / k_spatial;
        int32_t kr = k % k_spatial;
        dt = kr / (kh * kw);
        int32_t hw_r = kr % (kh * kw);
        dh = hw_r / kw;
        dw = hw_r % kw;
      } else {
        int32_t kr = k / in_c;
        ic = k % in_c;
        dt = kr / (kh * kw);
        int32_t hw_r = kr % (kh * kw);
        dh = hw_r / kw;
        dw = hw_r % kw;
      }
      const int32_t it = t0 + dt;
      const int32_t ih = h0 + dh;
      const int32_t iw = w0 + dw;
      float v = 0.0f;
      if (it < in_t && ih < in_h && iw < in_w) {
        int64_t idx = is_chw
            ? (((static_cast<int64_t>(b) * in_c + ic) * in_thw) +
               (static_cast<int64_t>(it) * in_hw + static_cast<int64_t>(ih) * in_w + iw))
            : ((((static_cast<int64_t>(b) * in_t + it) * in_h + ih) * in_w + iw) * in_c + ic);
        v = kIsBf16Fast
            ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(input_ptr)[idx])
            : load_as_float(input_ptr, idx, dtype_in);
      }
      smem_patch[k] = v;
    }
    __syncthreads();
  }

  const int32_t oc = blockIdx.y * 4 + warp_id;
  if (oc < out_c) {
    float acc = 0.0f;
    const int64_t w_base = static_cast<int64_t>(oc) * K_patch;

    if constexpr (kUseSmemPatch && kIsBf16Fast) {
      const __nv_bfloat16* w_row = reinterpret_cast<const __nv_bfloat16*>(weight_ptr) + w_base;
      const int32_t k_vec8 = K_patch & ~7;
      if ((reinterpret_cast<uintptr_t>(w_row) & 0xF) == 0) {
        for (int32_t k = lane * 8; k < k_vec8; k += 256) {
          uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
          const __nv_bfloat162* wb2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            float2 wf = __bfloat1622float2(wb2[i]);
            acc += wf.x * smem_patch[k + i * 2] + wf.y * smem_patch[k + i * 2 + 1];
          }
        }
        for (int32_t k = k_vec8 + lane; k < K_patch; k += 32) {
          acc += __bfloat162float(w_row[k]) * smem_patch[k];
        }
      } else {
        for (int32_t k = lane; k < K_patch; k += 32) {
          acc += __bfloat162float(w_row[k]) * smem_patch[k];
        }
      }
    } else if constexpr (kUseSmemPatch) {
      for (int32_t k = lane; k < K_patch; k += 32) {
        acc += load_as_float(weight_ptr, w_base + k, dtype_in) * smem_patch[k];
      }
    } else {
      const int64_t in_hw = static_cast<int64_t>(in_h) * in_w;
      const int64_t in_thw = static_cast<int64_t>(in_t) * in_hw;
      const int32_t k_spatial = kt * kh * kw;
      for (int32_t k = lane; k < K_patch; k += 32) {
        int32_t ic, dt, dh, dw;
        if (is_chw) {
          ic = k / k_spatial;
          int32_t kr = k % k_spatial;
          dt = kr / (kh * kw);
          int32_t hw_r = kr % (kh * kw);
          dh = hw_r / kw;
          dw = hw_r % kw;
        } else {
          int32_t kr = k / in_c;
          ic = k % in_c;
          dt = kr / (kh * kw);
          int32_t hw_r = kr % (kh * kw);
          dh = hw_r / kw;
          dw = hw_r % kw;
        }
        const int32_t it = t0 + dt;
        const int32_t ih = h0 + dh;
        const int32_t iw = w0 + dw;
        if (it < in_t && ih < in_h && iw < in_w) {
          int64_t idx = is_chw
              ? (((static_cast<int64_t>(b) * in_c + ic) * in_thw) +
                 (static_cast<int64_t>(it) * in_hw + static_cast<int64_t>(ih) * in_w + iw))
              : ((((static_cast<int64_t>(b) * in_t + it) * in_h + ih) * in_w + iw) * in_c + ic);
          acc += load_as_float(input_ptr, idx, dtype_in) *
                 load_as_float(weight_ptr, w_base + k, dtype_in);
        }
      }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
      if (bias_ptr) {
        acc += load_as_float(bias_ptr, oc, dtype_out);
      }
      int64_t out_idx = out_nchw
          ? ((static_cast<int64_t>(b) * out_c + oc) * n_patches + p)
          : ((static_cast<int64_t>(b) * n_patches + p) * out_c + oc);
      if (pos_add_ptr) {
        acc += load_as_float(pos_add_ptr, out_idx, dtype_out);
      }
      store_from_float(out_ptr, out_idx, acc, dtype_out);
    }
  }
  __syncthreads();
#if __CUDA_ARCH__ >= 900
  pdl_trigger();
#endif
}

// =============================================================================
// 2. Gather / Embedding lookup (indices != nullptr OR strided/cyclic)
// =============================================================================
__global__ void gather_embed_vec16_kernel(
    const uint4* __restrict__ table_u4,
    const void* __restrict__ indices_ptr,
    uint4* __restrict__ out_u4,
    int64_t M, int64_t row_u4, int64_t N,
    int32_t idx_dtype, int64_t idx_stride, int64_t idx_offset) {
#if __CUDA_ARCH__ >= 900
  pdl_wait();
#endif
  const int64_t total_u4 = M * row_u4;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total_u4;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t m = i / row_u4;
    const int64_t col = i % row_u4;
    int64_t src_row = 0;
    if (indices_ptr) {
      src_row = (idx_dtype == LASER_DTYPE_INT32)
          ? static_cast<int64_t>(reinterpret_cast<const int32_t*>(indices_ptr)[m])
          : reinterpret_cast<const int64_t*>(indices_ptr)[m];
    } else {
      src_row = idx_offset + m * idx_stride;
    }
    if (src_row < 0) src_row = 0;
    if (src_row >= N) src_row = src_row % N;
    out_u4[i] = table_u4[src_row * row_u4 + col];
  }
  __syncthreads();
#if __CUDA_ARCH__ >= 900
  pdl_trigger();
#endif
}

__global__ void gather_embed_scalar_kernel(
    const void* __restrict__ table_ptr,
    const void* __restrict__ indices_ptr,
    void* __restrict__ out_ptr,
    int64_t M, int64_t K, int64_t N,
    int32_t dtype_in, int32_t dtype_out, int32_t idx_dtype,
    int64_t idx_stride, int64_t idx_offset) {
#if __CUDA_ARCH__ >= 900
  pdl_wait();
#endif
  const int64_t total = M * K;
  const bool same_dtype = (dtype_in == dtype_out);
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t m = i / K;
    const int64_t col = i % K;
    int64_t src_row = 0;
    if (indices_ptr) {
      src_row = (idx_dtype == LASER_DTYPE_INT32)
          ? static_cast<int64_t>(reinterpret_cast<const int32_t*>(indices_ptr)[m])
          : reinterpret_cast<const int64_t*>(indices_ptr)[m];
    } else {
      src_row = idx_offset + m * idx_stride;
    }
    if (src_row < 0) src_row = 0;
    if (src_row >= N) src_row = src_row % N;
    const int64_t src_idx = src_row * K + col;
    if (same_dtype) {
      store_u64_bits(out_ptr, i, load_bits_as_u64(table_ptr, src_idx, dtype_in), dtype_out);
    } else {
      store_from_float(out_ptr, i, load_as_float(table_ptr, src_idx, dtype_in), dtype_out);
    }
  }
  __syncthreads();
#if __CUDA_ARCH__ >= 900
  pdl_trigger();
#endif
}

// =============================================================================
// 3. Generic N-D Transpose (+ optional bias broadcast on last output dim)
// =============================================================================
struct NdDesc6 {
  int32_t ndim;
  int64_t dims[6];
  int64_t dst_dims[6];
  int64_t src_strides[6];
  int64_t dst_strides[6];
  int64_t src_stride_for_dst_dim[6];
  int64_t total_elems;
};

__global__ void transpose_2d_tiled_u16_kernel(
    const uint16_t* __restrict__ src,
    const void* __restrict__ bias,
    uint16_t* __restrict__ dst,
    int64_t rows, int64_t cols, int32_t dtype_out) {
#if __CUDA_ARCH__ >= 900
  pdl_wait();
#endif
  __shared__ uint16_t tile[32][33];
  int64_t x = static_cast<int64_t>(blockIdx.x) * 32 + threadIdx.x;
  int64_t y = static_cast<int64_t>(blockIdx.y) * 32 + threadIdx.y;
  if (x < cols && y < rows) {
    tile[threadIdx.y][threadIdx.x] = src[y * cols + x];
  }
  __syncthreads();
  int64_t ox = static_cast<int64_t>(blockIdx.y) * 32 + threadIdx.x;
  int64_t oy = static_cast<int64_t>(blockIdx.x) * 32 + threadIdx.y;
  if (ox < rows && oy < cols) {
    uint16_t bits = tile[threadIdx.x][threadIdx.y];
    if (bias) {
      float v = (dtype_out == LASER_DTYPE_FP16)
          ? __half2float(*reinterpret_cast<const __half*>(&bits))
          : __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
      v += load_as_float(bias, ox, dtype_out);
      store_from_float(dst, oy * rows + ox, v, dtype_out);
    } else {
      dst[oy * rows + ox] = bits;
    }
  }
  __syncthreads();
#if __CUDA_ARCH__ >= 900
  pdl_trigger();
#endif
}

__global__ void transpose_nd_vec16_inner_kernel(
    const uint4* __restrict__ src_u4,
    uint4* __restrict__ dst_u4,
    NdDesc6 desc,
    int64_t inner_u4) {
#if __CUDA_ARCH__ >= 900
  pdl_wait();
#endif
  const int64_t outer_elems = desc.total_elems / desc.dst_dims[desc.ndim - 1];
  const int64_t total_u4 = outer_elems * inner_u4;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_u4;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t outer = idx / inner_u4;
    const int64_t u4_col = idx % inner_u4;
    int64_t rem = outer * desc.dst_dims[desc.ndim - 1];
    int64_t src_elem = 0;
    #pragma unroll
    for (int d = 0; d < 6; ++d) {
      if (d < desc.ndim - 1) {
        int64_t c = rem / desc.dst_strides[d];
        rem %= desc.dst_strides[d];
        src_elem += c * desc.src_stride_for_dst_dim[d];
      }
    }
    const int64_t src_u4_base = src_elem / (desc.dst_dims[desc.ndim - 1] / inner_u4);
    dst_u4[idx] = src_u4[src_u4_base + u4_col];
  }
  __syncthreads();
#if __CUDA_ARCH__ >= 900
  pdl_trigger();
#endif
}

__global__ void transpose_nd_scalar_kernel(
    const void* __restrict__ src,
    const void* __restrict__ bias,
    void* __restrict__ dst,
    NdDesc6 desc,
    int32_t dtype_in, int32_t dtype_out) {
#if __CUDA_ARCH__ >= 900
  pdl_wait();
#endif
  const bool same_dtype = (dtype_in == dtype_out) && (bias == nullptr);
  const int64_t last_dst_dim = desc.dst_dims[desc.ndim - 1];
  for (int64_t dst_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       dst_idx < desc.total_elems;
       dst_idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int64_t rem = dst_idx;
    int64_t src_idx = 0;
    #pragma unroll
    for (int d = 0; d < 6; ++d) {
      if (d < desc.ndim) {
        int64_t c = rem / desc.dst_strides[d];
        rem %= desc.dst_strides[d];
        src_idx += c * desc.src_stride_for_dst_dim[d];
      }
    }
    if (same_dtype) {
      store_u64_bits(dst, dst_idx, load_bits_as_u64(src, src_idx, dtype_in), dtype_out);
    } else {
      float v = load_as_float(src, src_idx, dtype_in);
      if (bias) {
        v += load_as_float(bias, dst_idx % last_dst_dim, dtype_out);
      }
      store_from_float(dst, dst_idx, v, dtype_out);
    }
  }
  __syncthreads();
#if __CUDA_ARCH__ >= 900
  pdl_trigger();
#endif
}

// =============================================================================
// 4. Slice / Insert / Pad / Concat
// =============================================================================
struct SliceNd6 {
  int32_t ndim;
  int64_t dst_dims[6];
  int64_t sub_dims[6];
  int64_t offsets[6];
  int64_t dst_strides[6];
  int64_t sub_strides[6];
  int64_t total_dst;
  int64_t total_sub;
};

__global__ void slice_extract_vec16_kernel(
    const uint4* __restrict__ src_u4,
    uint4* __restrict__ dst_u4,
    SliceNd6 s,
    int64_t src_inner_u4,
    int64_t dst_inner_u4,
    int64_t off_inner_u4) {
#if __CUDA_ARCH__ >= 900
  pdl_wait();
#endif
  const int64_t total_u4 = (s.total_sub / s.sub_dims[s.ndim - 1]) * dst_inner_u4;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_u4;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t outer = idx / dst_inner_u4;
    const int64_t col_u4 = idx % dst_inner_u4;
    int64_t rem = outer * s.sub_dims[s.ndim - 1];
    int64_t src_row_base = 0;
    #pragma unroll
    for (int d = 0; d < 6; ++d) {
      if (d < s.ndim - 1) {
        int64_t c = rem / s.sub_strides[d];
        rem %= s.sub_strides[d];
        src_row_base += (c + s.offsets[d]) * (s.dst_strides[d] / s.dst_dims[s.ndim - 1]);
      }
    }
    dst_u4[idx] = src_u4[src_row_base * src_inner_u4 + off_inner_u4 + col_u4];
  }
  __syncthreads();
#if __CUDA_ARCH__ >= 900
  pdl_trigger();
#endif
}

__global__ void slice_extract_scalar_kernel(
    const void* __restrict__ src,
    void* __restrict__ dst,
    SliceNd6 s,
    int32_t dtype) {
#if __CUDA_ARCH__ >= 900
  pdl_wait();
#endif
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < s.total_sub;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int64_t rem = idx;
    int64_t src_idx = 0;
    #pragma unroll
    for (int d = 0; d < 6; ++d) {
      if (d < s.ndim) {
        int64_t c = rem / s.sub_strides[d];
        rem %= s.sub_strides[d];
        src_idx += (c + s.offsets[d]) * s.dst_strides[d];
      }
    }
    store_u64_bits(dst, idx, load_bits_as_u64(src, src_idx, dtype), dtype);
  }
  __syncthreads();
#if __CUDA_ARCH__ >= 900
  pdl_trigger();
#endif
}

__device__ __forceinline__ uint32_t make_pad_u32(float pad_val, int32_t dtype) {
  if (pad_val == 0.0f) return 0u;
  switch (dtype) {
    case LASER_DTYPE_FP32:
      return __float_as_uint(pad_val);
    case LASER_DTYPE_INT32:
      return static_cast<uint32_t>(static_cast<int32_t>(llrintf(pad_val)));
    case LASER_DTYPE_BF16: {
      __nv_bfloat16 h = __float2bfloat16_rn(pad_val);
      uint16_t u = *reinterpret_cast<const uint16_t*>(&h);
      return static_cast<uint32_t>(u) | (static_cast<uint32_t>(u) << 16);
    }
    case LASER_DTYPE_FP16: {
      __half h = __float2half_rn(pad_val);
      uint16_t u = *reinterpret_cast<const uint16_t*>(&h);
      return static_cast<uint32_t>(u) | (static_cast<uint32_t>(u) << 16);
    }
    case LASER_DTYPE_UINT8: {
      uint32_t b = static_cast<uint32_t>(static_cast<uint8_t>(llrintf(fminf(fmaxf(pad_val, 0.0f), 255.0f))));
      return b | (b << 8) | (b << 16) | (b << 24);
    }
    case LASER_DTYPE_INT8: {
      uint32_t b = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(llrintf(fminf(fmaxf(pad_val, -128.0f), 127.0f)))));
      return b | (b << 8) | (b << 16) | (b << 24);
    }
    default: {
      __nv_bfloat16 h = __float2bfloat16_rn(pad_val);
      uint16_t u = *reinterpret_cast<const uint16_t*>(&h);
      return static_cast<uint32_t>(u) | (static_cast<uint32_t>(u) << 16);
    }
  }
}

template <typename VecT>
__device__ __forceinline__ VecT make_pad_vec(float pad_val, int32_t dtype) {
  const uint32_t w = make_pad_u32(pad_val, dtype);
  if constexpr (sizeof(VecT) == 16) {
    return make_uint4(w, w, w, w);
  } else {
    return w;
  }
}

template <typename VecT>
__global__ void slice_insert_or_pad_vec_kernel(
    const VecT* __restrict__ base_v,
    const VecT* __restrict__ upd_v,
    VecT* __restrict__ dst_v,
    SliceNd6 s,
    int64_t dst_inner_v,
    int64_t sub_inner_v,
    int64_t off_inner_v,
    float pad_val,
    int32_t dtype,
    bool in_place_upd_only) {
#if __CUDA_ARCH__ >= 900
  pdl_wait();
#endif
  const VecT pad_vec = make_pad_vec<VecT>(pad_val, dtype);
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  if (in_place_upd_only) {
    const int64_t total_v = (s.total_sub / s.sub_dims[s.ndim - 1]) * sub_inner_v;
    for (int64_t idx = tid; idx < total_v; idx += stride) {
      const int64_t outer = (s.ndim == 1) ? 0 : (idx / sub_inner_v);
      const int64_t col_v = (s.ndim == 1) ? idx : (idx % sub_inner_v);
      int64_t dst_row_base = 0;
      if (s.ndim > 1) {
        int64_t rem = outer * s.sub_dims[s.ndim - 1];
        #pragma unroll
        for (int d = 0; d < 6; ++d) {
          if (d < s.ndim - 1) {
            const int64_t c = rem / s.sub_strides[d];
            rem %= s.sub_strides[d];
            dst_row_base += (c + s.offsets[d]) * (s.dst_strides[d] / s.dst_dims[s.ndim - 1]);
          }
        }
      }
      dst_v[dst_row_base * dst_inner_v + off_inner_v + col_v] = upd_v[idx];
    }
  } else {
    const int64_t total_v = (s.total_dst / s.dst_dims[s.ndim - 1]) * dst_inner_v;
    const bool full_inner = (off_inner_v == 0 && sub_inner_v == dst_inner_v);
    for (int64_t idx = tid; idx < total_v; idx += stride) {
      const int64_t outer = (s.ndim == 1) ? 0 : (idx / dst_inner_v);
      const int64_t col_v = (s.ndim == 1) ? idx : (idx % dst_inner_v);
      bool in_sub = full_inner || (col_v >= off_inner_v && col_v < off_inner_v + sub_inner_v);
      int64_t upd_row_base = 0;
      if (in_sub && s.ndim > 1) {
        int64_t rem = outer * s.dst_dims[s.ndim - 1];
        #pragma unroll
        for (int d = 0; d < 6; ++d) {
          if (d < s.ndim - 1) {
            const int64_t c = rem / s.dst_strides[d];
            rem %= s.dst_strides[d];
            const int64_t sc = c - s.offsets[d];
            if (sc < 0 || sc >= s.sub_dims[d]) {
              in_sub = false;
              break;
            }
            upd_row_base += sc * (s.sub_strides[d] / s.sub_dims[s.ndim - 1]);
          }
        }
      }
      if (in_sub) {
        dst_v[idx] = upd_v[upd_row_base * sub_inner_v + (col_v - off_inner_v)];
      } else if (base_v != nullptr) {
        dst_v[idx] = base_v[idx];
      } else {
        dst_v[idx] = pad_vec;
      }
    }
  }
  __syncthreads();
#if __CUDA_ARCH__ >= 900
  pdl_trigger();
#endif
}

__global__ void slice_insert_or_pad_kernel(
    const void* __restrict__ base_ptr,  // nullptr when op == PAD
    const void* __restrict__ upd_ptr,
    void* __restrict__ dst_ptr,
    SliceNd6 s,
    float pad_val,
    int32_t dtype,
    bool in_place_upd_only) {
#if __CUDA_ARCH__ >= 900
  pdl_wait();
#endif
  if (in_place_upd_only) {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < s.total_sub;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
      int64_t rem = idx;
      int64_t dst_idx = 0;
      #pragma unroll
      for (int d = 0; d < 6; ++d) {
        if (d < s.ndim) {
          int64_t c = rem / s.sub_strides[d];
          rem %= s.sub_strides[d];
          dst_idx += (c + s.offsets[d]) * s.dst_strides[d];
        }
      }
      store_u64_bits(dst_ptr, dst_idx, load_bits_as_u64(upd_ptr, idx, dtype), dtype);
    }
  } else {
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < s.total_dst;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
      int64_t rem = idx;
      int64_t upd_idx = 0;
      bool in_sub = true;
      #pragma unroll
      for (int d = 0; d < 6; ++d) {
        if (d < s.ndim) {
          int64_t c = rem / s.dst_strides[d];
          rem %= s.dst_strides[d];
          int64_t sc = c - s.offsets[d];
          if (sc < 0 || sc >= s.sub_dims[d]) {
            in_sub = false;
          } else {
            upd_idx += sc * s.sub_strides[d];
          }
        }
      }
      if (in_sub) {
        store_u64_bits(dst_ptr, idx, load_bits_as_u64(upd_ptr, upd_idx, dtype), dtype);
      } else if (base_ptr) {
        store_u64_bits(dst_ptr, idx, load_bits_as_u64(base_ptr, idx, dtype), dtype);
      } else {
        store_from_float(dst_ptr, idx, pad_val, dtype);
      }
    }
  }
  __syncthreads();
#if __CUDA_ARCH__ >= 900
  pdl_trigger();
#endif
}

struct ConcatInputs6 {
  const void* ptrs[6];
  int64_t axis_offsets[6];
  int64_t axis_lens[6];
  int32_t num_inputs;
  int32_t axis;
  int32_t ndim;
  int64_t dst_dims[6];
  int64_t dst_strides[6];
  int64_t total_dst;
};

__global__ void slice_concat_kernel(ConcatInputs6 c, void* __restrict__ dst_ptr, int32_t dtype) {
#if __CUDA_ARCH__ >= 900
  pdl_wait();
#endif
  const int64_t outer_stride = (c.axis == 0) ? c.total_dst : c.dst_strides[c.axis - 1];
  const int64_t inner_stride = c.dst_strides[c.axis];

  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < c.total_dst;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t outer = idx / outer_stride;
    const int64_t rem = idx % outer_stride;
    const int64_t axis_c = rem / inner_stride;
    const int64_t inner = rem % inner_stride;

    int32_t which = 0;
    for (int32_t i = 0; i < c.num_inputs; ++i) {
      if (axis_c >= c.axis_offsets[i] &&
          axis_c < c.axis_offsets[i] + c.axis_lens[i]) {
        which = i;
        break;
      }
    }
    const int64_t local_axis = axis_c - c.axis_offsets[which];
    const int64_t src_idx =
        (outer * c.axis_lens[which] + local_axis) * inner_stride + inner;
    store_u64_bits(dst_ptr, idx, load_bits_as_u64(c.ptrs[which], src_idx, dtype), dtype);
  }
  __syncthreads();
#if __CUDA_ARCH__ >= 900
  pdl_trigger();
#endif
}

// =============================================================================
// 5. Generic Elementwise (uint4 vectorized BF16/FP32 fast path + ND fallback)
// =============================================================================
__device__ __forceinline__ float eval_elem_op(
    int32_t op, int32_t nin, float a, float b, float c, float alpha, float beta) {
  switch (op) {
    case LASER_ELEM_ADD:         return a + b;
    case LASER_ELEM_SUB:         return a - b;
    case LASER_ELEM_MUL:         return a * b;
    case LASER_ELEM_DIV:         return (b == 0.0f) ? 0.0f : (a / b);
    case LASER_ELEM_NEG:         return -a;
    case LASER_ELEM_EXP:         return expf(a);
    case LASER_ELEM_LOG1P:       return log1pf(a);
    case LASER_ELEM_ABS:         return fabsf(a);
    case LASER_ELEM_SOFTPLUS:    return (a > 20.0f) ? a : log1pf(expf(a));
    case LASER_ELEM_NEG_SOFTPLUS:return -((a > 20.0f) ? a : log1pf(expf(a)));
    case LASER_ELEM_SILU:        return a / (1.0f + expf(-a));
    case LASER_ELEM_GELU:        return 0.5f * a * (1.0f + erff(a * 0.7071067811865475f));
    case LASER_ELEM_SIGMOID:     return 1.0f / (1.0f + expf(-a));
    case LASER_ELEM_TANH:        return tanhf(a);
    case LASER_ELEM_RSQRT:       return rsqrtf(fmaxf(a, 1e-12f));
    case LASER_ELEM_CAST:        return a;
    case LASER_ELEM_ONE_PLUS:    return (nin >= 2) ? ((1.0f + a) * b) : (1.0f + a);
    case LASER_ELEM_MUL_SIGMOID: return (nin >= 2) ? (a / (1.0f + expf(-b))) : (a / (1.0f + expf(-a)));
    case LASER_ELEM_EULER: {
      if (nin >= 3) return a + c * b;
      return a + alpha * b;
    }
    case LASER_ELEM_AFFINE:      return alpha * a + beta;
    case LASER_ELEM_LINEAR2: {
      float out = alpha * a + ((nin >= 2) ? beta * b : 0.0f);
      if (nin >= 3) out += c;
      return out;
    }
    case LASER_ELEM_AXPBY:
      return alpha * a + ((nin >= 2) ? beta * b : 0.0f);
    default:                     return a;
  }
}

__global__ void elem_generic_bf16_vec8_kernel(
    const uint4* __restrict__ a_u4,
    const uint4* __restrict__ b_u4,
    const uint4* __restrict__ c_u4,
    uint4* __restrict__ out_u4,
    int64_t M, int64_t K_u4,
    int32_t op, int32_t nin, int32_t bcast, float alpha, float beta) {
#if __CUDA_ARCH__ >= 900
  pdl_wait();
#endif
  const int64_t total_u4 = M * K_u4;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_u4;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t m = idx / K_u4;
    const int64_t k = idx % K_u4;

    // Column broadcast has only M scalars. Do not issue a vector load at
    // the expanded output index even if the scalar will replace it below.
    uint4 va{};
    if (bcast != 5) va = a_u4[bcast == 4 ? k : idx];
    uint4 vb{};
    if (b_u4 && nin >= 2) {
      if (bcast == 1) vb = b_u4[k];
      else if (bcast == 0 || bcast == 4 || bcast == 5) vb = b_u4[idx];
    }
    uint4 vc{};
    if (c_u4 && nin >= 3) {
      vc = c_u4[idx];
    }

    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&va);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&vb);
    const __nv_bfloat162* pc = reinterpret_cast<const __nv_bfloat162*>(&vc);
    uint4 vout;
    __nv_bfloat162* pout = reinterpret_cast<__nv_bfloat162*>(&vout);

    float a_col = 0.0f, b_col = 0.0f, b_scalar = 0.0f;
    if (bcast == 2 && b_u4 && nin >= 2) {
      b_col = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(b_u4)[m]);
    } else if (bcast == 3 && b_u4 && nin >= 2) {
      b_scalar = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(b_u4)[0]);
    } else if (bcast == 5) {
      a_col = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(a_u4)[m]);
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 fa = (bcast == 5) ? make_float2(a_col, a_col) : __bfloat1622float2(pa[i]);
      float2 fb;
      if (bcast == 2) fb = make_float2(b_col, b_col);
      else if (bcast == 3) fb = make_float2(b_scalar, b_scalar);
      else fb = (nin >= 2) ? __bfloat1622float2(pb[i]) : make_float2(0.0f, 0.0f);
      float2 fc = (c_u4 && nin >= 3) ? __bfloat1622float2(pc[i]) : make_float2(0.0f, 0.0f);
      float o0 = eval_elem_op(op, nin, fa.x, fb.x, fc.x, alpha, beta);
      float o1 = eval_elem_op(op, nin, fa.y, fb.y, fc.y, alpha, beta);
      pout[i] = __floats2bfloat162_rn(o0, o1);
    }
    out_u4[idx] = vout;
  }
  __syncthreads();
#if __CUDA_ARCH__ >= 900
  pdl_trigger();
#endif
}

__global__ void elem_generic_scalar_kernel(
    const void* __restrict__ a_ptr,
    const void* __restrict__ b_ptr,
    const void* __restrict__ c_ptr,
    void* __restrict__ out_ptr,
    int64_t M, int64_t K,
    int32_t op, int32_t nin, int32_t bcast,
    float alpha, float beta,
    int32_t dtype_in, int32_t dtype_out,
    SliceNd6 nd) {
#if __CUDA_ARCH__ >= 900
  pdl_wait();
#endif
  const int64_t total = M * K;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t m = idx / K;
    const int64_t k = idx % K;

    int64_t a_idx = idx;
    if (bcast == 4) a_idx = k;
    else if (bcast == 5) a_idx = m;

    int64_t b_idx = idx;
    if (bcast == 1) b_idx = k;
    else if (bcast == 2) b_idx = m;
    else if (bcast == 3) b_idx = 0;
    else if (bcast == 6 && nd.ndim > 0) {
      int64_t rem = idx;
      b_idx = 0;
      #pragma unroll
      for (int d = 0; d < 6; ++d) {
        if (d < nd.ndim) {
          int64_t c = rem / nd.dst_strides[d];
          rem %= nd.dst_strides[d];
          if (nd.sub_dims[d] > 1) {
            b_idx += c * nd.sub_strides[d];
          }
        }
      }
    }

    float va = load_as_float(a_ptr, a_idx, dtype_in);
    float vb = (b_ptr && nin >= 2) ? load_as_float(b_ptr, b_idx, dtype_in) : 0.0f;
    float vc = (c_ptr && nin >= 3) ? load_as_float(c_ptr, idx, dtype_in) : 0.0f;
    float vo = eval_elem_op(op, nin, va, vb, vc, alpha, beta);
    store_from_float(out_ptr, idx, vo, dtype_out);
  }
  __syncthreads();
#if __CUDA_ARCH__ >= 900
  pdl_trigger();
#endif
}

// =============================================================================
// 6. Generic Rowwise Reductions (Sum / Max / Mean / SumSq / Softmax / RMSNorm / LayerNorm)
// =============================================================================
template <bool kPermuteOut>
__global__ void reduce_generic_row_kernel(
    const void* __restrict__ x_ptr,
    const void* __restrict__ w_ptr,
    const void* __restrict__ b_ptr,
    void* __restrict__ out_ptr,
    int64_t M, int64_t K,
    int32_t op, float eps,
    int32_t has_w, int32_t has_b, int32_t ada_add_one,
    int32_t dtype_in, int32_t dtype_out,
    NdDesc6 perm_desc) {
#if __CUDA_ARCH__ >= 900
  pdl_wait();
#endif
  __shared__ float s_red[8];
  const int64_t m = blockIdx.x;
  if (m >= M) {
#if __CUDA_ARCH__ >= 900
    pdl_trigger();
#endif
    return;
  }

  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t num_warps = blockDim.x >> 5;
  const int64_t row_base = m * K;

  if (op == LASER_REDUCE_SUM || op == LASER_REDUCE_MEAN || op == LASER_REDUCE_SUM_SQ) {
    float acc = 0.0f;
    for (int64_t k = tid; k < K; k += blockDim.x) {
      float v = load_as_float(x_ptr, row_base + k, dtype_in);
      acc += (op == LASER_REDUCE_SUM_SQ) ? (v * v) : v;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < num_warps) ? s_red[lane] : 0.0f;
      tot = warp_reduce_sum(tot);
      if (lane == 0) {
        if (op == LASER_REDUCE_MEAN) tot /= static_cast<float>(K);
        store_from_float(out_ptr, m, tot, dtype_out);
      }
    }
  } else if (op == LASER_REDUCE_MAX) {
    float mx = -1e38f;
    for (int64_t k = tid; k < K; k += blockDim.x) {
      mx = fmaxf(mx, load_as_float(x_ptr, row_base + k, dtype_in));
    }
    mx = warp_reduce_max(mx);
    if (lane == 0) s_red[warp] = mx;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < num_warps) ? s_red[lane] : -1e38f;
      tot = warp_reduce_max(tot);
      if (lane == 0) {
        store_from_float(out_ptr, m, tot, dtype_out);
      }
    }
  } else if (op == LASER_REDUCE_SOFTMAX) {
    float mx = -1e38f;
    for (int64_t k = tid; k < K; k += blockDim.x) {
      mx = fmaxf(mx, load_as_float(x_ptr, row_base + k, dtype_in));
    }
    mx = warp_reduce_max(mx);
    if (lane == 0) s_red[warp] = mx;
    __syncthreads();
    __shared__ float s_max, s_sum;
    if (warp == 0) {
      float tot = (lane < num_warps) ? s_red[lane] : -1e38f;
      tot = warp_reduce_max(tot);
      if (lane == 0) s_max = tot;
    }
    __syncthreads();
    const float row_max = s_max;

    float esum = 0.0f;
    for (int64_t k = tid; k < K; k += blockDim.x) {
      esum += expf(load_as_float(x_ptr, row_base + k, dtype_in) - row_max);
    }
    esum = warp_reduce_sum(esum);
    if (lane == 0) s_red[warp] = esum;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < num_warps) ? s_red[lane] : 0.0f;
      tot = warp_reduce_sum(tot);
      if (lane == 0) s_sum = tot;
    }
    __syncthreads();
    const float inv_sum = 1.0f / fmaxf(s_sum, 1e-20f);

    for (int64_t k = tid; k < K; k += blockDim.x) {
      float p = expf(load_as_float(x_ptr, row_base + k, dtype_in) - row_max) * inv_sum;
      int64_t dst_idx = row_base + k;
      if constexpr (kPermuteOut) {
        int64_t rem = dst_idx;
        int64_t p_idx = 0;
        #pragma unroll
        for (int d = 0; d < 6; ++d) {
          if (d < perm_desc.ndim) {
            int64_t c = rem / perm_desc.src_strides[d];
            rem %= perm_desc.src_strides[d];
            p_idx += c * perm_desc.src_stride_for_dst_dim[d];
          }
        }
        dst_idx = p_idx;
      }
      store_from_float(out_ptr, dst_idx, p, dtype_out);
    }
  } else {
    // RMSNORM (5) or LAYERNORM (6)
    __shared__ float s_mean, s_inv;
    float mean = 0.0f;
    if (op == LASER_REDUCE_LAYERNORM) {
      float sum = 0.0f;
      for (int64_t k = tid; k < K; k += blockDim.x) {
        sum += load_as_float(x_ptr, row_base + k, dtype_in);
      }
      sum = warp_reduce_sum(sum);
      if (lane == 0) s_red[warp] = sum;
      __syncthreads();
      if (warp == 0) {
        float tot = (lane < num_warps) ? s_red[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_mean = tot / static_cast<float>(K);
      }
      __syncthreads();
      mean = s_mean;
    }

    float sq = 0.0f;
    for (int64_t k = tid; k < K; k += blockDim.x) {
      float v = load_as_float(x_ptr, row_base + k, dtype_in) - mean;
      sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
      float tot = (lane < num_warps) ? s_red[lane] : 0.0f;
      tot = warp_reduce_sum(tot);
      if (lane == 0) s_inv = rsqrtf(tot / static_cast<float>(K) + eps);
    }
    __syncthreads();
    const float inv = s_inv;

    for (int64_t k = tid; k < K; k += blockDim.x) {
      float v = (load_as_float(x_ptr, row_base + k, dtype_in) - mean) * inv;
      if (has_w && w_ptr) {
        float w = load_as_float(w_ptr, k, dtype_in);
        v *= (ada_add_one ? (1.0f + w) : w);
      }
      if (has_b && b_ptr) {
        v += load_as_float(b_ptr, k, dtype_in);
      }
      store_from_float(out_ptr, row_base + k, v, dtype_out);
    }
  }
  __syncthreads();
#if __CUDA_ARCH__ >= 900
  pdl_trigger();
#endif
}

inline NdDesc6 make_nd_desc(const KernelShapeMeta& meta) {
  NdDesc6 d{};
  d.ndim = (meta.ndim > 0 && meta.ndim <= 6) ? meta.ndim : 1;
  d.total_elems = 1;
  for (int i = 0; i < d.ndim; ++i) {
    d.dims[i] = (meta.dims[i] > 0) ? meta.dims[i] : 1;
    d.total_elems *= d.dims[i];
  }
  d.src_strides[d.ndim - 1] = 1;
  for (int i = d.ndim - 2; i >= 0; --i) {
    d.src_strides[i] = d.src_strides[i + 1] * d.dims[i + 1];
  }
  for (int i = 0; i < d.ndim; ++i) {
    int p = meta.perm[i];
    if (p < 0 || p >= d.ndim) p = i;
    d.dst_dims[i] = d.dims[p];
    d.src_stride_for_dst_dim[i] = d.src_strides[p];
  }
  d.dst_strides[d.ndim - 1] = 1;
  for (int i = d.ndim - 2; i >= 0; --i) {
    d.dst_strides[i] = d.dst_strides[i + 1] * d.dst_dims[i + 1];
  }
  return d;
}

}  // namespace

cudaError_t launch_laser_patch_conv_sm120(
    const void* input_ptr,
    const void* weight_ptr,
    const void* bias_ptr,
    const void* pos_add_ptr,
    void* out_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream) {
  if (!input_ptr || !weight_ptr || !out_ptr) return cudaErrorInvalidValue;
  const int32_t B = (meta.batch > 0) ? static_cast<int32_t>(meta.batch) : 1;
  const int32_t in_c = (meta.in_c > 0) ? meta.in_c : 3;
  const int32_t out_c = (meta.out_c > 0) ? meta.out_c : ((meta.N > 0) ? static_cast<int32_t>(meta.N) : meta.hidden_dim);
  const int32_t in_t = (meta.in_t > 0) ? meta.in_t : 1;
  const int32_t in_h = (meta.in_h > 0) ? meta.in_h : 1;
  const int32_t in_w = (meta.in_w > 0) ? meta.in_w : 1;
  const int32_t kt = (meta.kt > 0) ? meta.kt : 1;
  const int32_t kh = (meta.kh > 0) ? meta.kh : ((meta.patch_size > 0) ? meta.patch_size : 1);
  const int32_t kw = (meta.kw > 0) ? meta.kw : ((meta.patch_size > 0) ? meta.patch_size : 1);
  const int32_t out_t = std::max(1, in_t / kt);
  const int32_t out_h = (meta.out_h > 0) ? meta.out_h : std::max(1, in_h / kh);
  const int32_t out_w = (meta.out_w > 0) ? meta.out_w : std::max(1, in_w / kw);
  const int32_t st = kt;
  const int32_t sh = (out_h > 0 && out_h != in_h) ? std::max(1, in_h / out_h) : kh;
  const int32_t sw = (out_w > 0 && out_w != in_w) ? std::max(1, in_w / out_w) : kw;

  const int32_t dtype_in = (meta.dtype_in >= 0) ? meta.dtype_in : LASER_DTYPE_BF16;
  const int32_t dtype_out = (meta.dtype_out >= 0) ? meta.dtype_out : dtype_in;
  const int32_t K_patch = in_c * kt * kh * kw;
  const int32_t K_pad = (K_patch + 15) & ~15;
  const bool need_k_pad = (K_pad != K_patch);
  const int32_t n_patches = out_t * out_h * out_w;
  const int64_t M_patches = static_cast<int64_t>(B) * n_patches;
  const size_t im2col_bytes = static_cast<size_t>(M_patches) * K_pad * sizeof(__nv_bfloat16);

  // Fast im2col (padded to K%16==0 for TensorCore) + cuBLASLt GEMM path for BF16 inputs
  const size_t wpad_off = (im2col_bytes + 255ULL) & ~255ULL;
  const size_t wpad_bytes = need_k_pad ? (static_cast<size_t>(out_c) * K_pad * sizeof(__nv_bfloat16)) : 0ULL;
  const size_t gemm_off = (wpad_off + wpad_bytes + 255ULL) & ~255ULL;
  const size_t gemm_bytes = static_cast<size_t>(M_patches) * out_c *
      (dtype_out == LASER_DTYPE_FP32 ? sizeof(float) : sizeof(__nv_bfloat16));
  const bool direct_nhwc = (meta.out_nchw == 0 &&
                            (dtype_out == LASER_DTYPE_BF16 || (!bias_ptr && !pos_add_ptr)) &&
                            (wpad_off + wpad_bytes) <= kPatchIm2colWsBytes);
  const bool direct_nchw_b1 = (meta.out_nchw != 0 && B == 1 && bias_ptr == nullptr &&
                               pos_add_ptr == nullptr &&
                               (n_patches & 3) == 0 && (wpad_off + wpad_bytes) <= kPatchIm2colWsBytes);
  const bool scratch_post = (!direct_nhwc && !direct_nchw_b1 &&
                             (gemm_off + gemm_bytes) <= kPatchIm2colWsBytes);

  if (dtype_in == LASER_DTYPE_BF16 &&
      (dtype_out == LASER_DTYPE_BF16 || dtype_out == LASER_DTYPE_FP32) &&
      K_patch > 0 && (out_c & 3) == 0 &&
      im2col_bytes > 0 && (direct_nhwc || direct_nchw_b1 || scratch_post) &&
      ensure_generic_ws_ready(stream)) {
    void* ws_ptr = generic_ws_state().patch_im2col_ws;
    cudaError_t ierr = cudaSuccess;
    const dim3 igrid(static_cast<unsigned>(M_patches));
    const dim3 iblock(256);
    if (meta.is_chw) {
      ierr = launch_with_pdl(
          patch_im2col_bf16_kernel<true>, igrid, iblock, 0, stream, meta.use_pdl,
          static_cast<const __nv_bfloat16*>(input_ptr),
          static_cast<__nv_bfloat16*>(ws_ptr),
          in_c, in_t, in_h, in_w, out_t, out_h, out_w,
          kt, kh, kw, st, sh, sw, K_patch, K_pad);
    } else {
      ierr = launch_with_pdl(
          patch_im2col_bf16_kernel<false>, igrid, iblock, 0, stream, meta.use_pdl,
          static_cast<const __nv_bfloat16*>(input_ptr),
          static_cast<__nv_bfloat16*>(ws_ptr),
          in_c, in_t, in_h, in_w, out_t, out_h, out_w,
          kt, kh, kw, st, sh, sw, K_patch, K_pad);
    }
    const void* w_gemm_ptr = weight_ptr;
    if (ierr == cudaSuccess && need_k_pad) {
      auto* w_pad_dst = reinterpret_cast<__nv_bfloat16*>(static_cast<uint8_t*>(ws_ptr) + wpad_off);
      const int64_t total_w = static_cast<int64_t>(out_c) * K_pad;
      const dim3 wgrid(static_cast<unsigned>(std::min<int64_t>((total_w + 255) / 256, 65535)));
      ierr = launch_with_pdl(
          pad_bf16_rows_kernel, wgrid, dim3(256), 0, stream, meta.use_pdl,
          static_cast<const __nv_bfloat16*>(weight_ptr), w_pad_dst, out_c, K_patch, K_pad);
      w_gemm_ptr = w_pad_dst;
    }
    if (ierr == cudaSuccess) {
      if (direct_nhwc) {
        KernelShapeMeta gemm_meta{};
        gemm_meta.M = M_patches;
        gemm_meta.N = out_c;
        gemm_meta.K = K_pad;
        gemm_meta.alpha = 1.0f;
        gemm_meta.precision_mode = LASER_PRECISION_BF16;
        gemm_meta.dtype_out = dtype_out;
        gemm_meta.has_bias = (bias_ptr != nullptr) ? 1 : 0;
        gemm_meta.has_residual = (pos_add_ptr != nullptr) ? 1 : 0;
        gemm_meta.epilogue = (pos_add_ptr != nullptr) ? LASER_EPILOGUE_RESIDUAL_ADD : LASER_EPILOGUE_NONE;
        gemm_meta.use_pdl = meta.use_pdl;
        if (try_cublaslt_matmul_sm120(
                ws_ptr, w_gemm_ptr, nullptr, nullptr, bias_ptr, pos_add_ptr,
                out_ptr, gemm_meta, stream)) {
          return cudaGetLastError();
        }
      } else if (direct_nchw_b1) {
        KernelShapeMeta gemm_meta{};
        gemm_meta.M = out_c;
        gemm_meta.N = n_patches;
        gemm_meta.K = K_pad;
        gemm_meta.alpha = 1.0f;
        gemm_meta.precision_mode = LASER_PRECISION_BF16;
        gemm_meta.dtype_out = dtype_out;
        gemm_meta.epilogue = LASER_EPILOGUE_NONE;
        gemm_meta.use_pdl = meta.use_pdl;
        if (try_cublaslt_matmul_sm120(
                w_gemm_ptr, ws_ptr, nullptr, nullptr, nullptr, nullptr,
                out_ptr, gemm_meta, stream)) {
          return cudaGetLastError();
        }
      } else {
        void* gemm_ws = static_cast<uint8_t*>(ws_ptr) + gemm_off;
        KernelShapeMeta gemm_meta{};
        gemm_meta.M = M_patches;
        gemm_meta.N = out_c;
        gemm_meta.K = K_pad;
        gemm_meta.alpha = 1.0f;
        gemm_meta.precision_mode = LASER_PRECISION_BF16;
        gemm_meta.dtype_out = dtype_out;
        gemm_meta.epilogue = LASER_EPILOGUE_NONE;
        gemm_meta.use_pdl = meta.use_pdl;
        if (try_cublaslt_matmul_sm120(
                ws_ptr, w_gemm_ptr, nullptr, nullptr, nullptr, nullptr,
                gemm_ws, gemm_meta, stream)) {
          const bool out_f32 = (dtype_out == LASER_DTYPE_FP32);
          if (meta.out_nchw != 0) {
            dim3 pgrid(static_cast<unsigned>((out_c + 31) / 32),
                       static_cast<unsigned>((n_patches + 31) / 32),
                       static_cast<unsigned>(B));
            dim3 pblock(32, 8);
            if (out_f32) {
              return launch_with_pdl(
                  patch_conv_post_kernel<true, true>, pgrid, pblock, 0, stream, meta.use_pdl,
                  gemm_ws, bias_ptr, pos_add_ptr, out_ptr, B, n_patches, out_c);
            }
            return launch_with_pdl(
                patch_conv_post_kernel<true, false>, pgrid, pblock, 0, stream, meta.use_pdl,
                gemm_ws, bias_ptr, pos_add_ptr, out_ptr, B, n_patches, out_c);
          } else {
            const int64_t total = M_patches * out_c;
            dim3 pblock(256);
            dim3 pgrid(static_cast<unsigned>(std::min<int64_t>((total + 255) / 256, 65535)));
            return launch_with_pdl(
                patch_conv_post_kernel<false, true>, pgrid, pblock, 0, stream, meta.use_pdl,
                gemm_ws, bias_ptr, pos_add_ptr, out_ptr, B, n_patches, out_c);
          }
        }
      }
    }
  }

  dim3 grid(static_cast<unsigned>(B * n_patches), static_cast<unsigned>((out_c + 3) / 4));
  dim3 block(128);
  const bool use_smem = (K_patch <= 8192);
  const size_t smem_bytes = use_smem ? (static_cast<size_t>(K_patch) * sizeof(float)) : 0;
  const bool bf16_fast = (dtype_in == LASER_DTYPE_BF16);

  if (use_smem && bf16_fast) {
    return launch_with_pdl(
        patch_conv_warp_kernel<true, true>, grid, block, smem_bytes, stream, meta.use_pdl,
        input_ptr, weight_ptr, bias_ptr, pos_add_ptr, out_ptr,
        B, in_c, out_c, in_t, in_h, in_w, out_t, out_h, out_w,
        kt, kh, kw, st, sh, sw, meta.is_chw, meta.out_nchw, dtype_in, dtype_out);
  } else if (use_smem) {
    return launch_with_pdl(
        patch_conv_warp_kernel<true, false>, grid, block, smem_bytes, stream, meta.use_pdl,
        input_ptr, weight_ptr, bias_ptr, pos_add_ptr, out_ptr,
        B, in_c, out_c, in_t, in_h, in_w, out_t, out_h, out_w,
        kt, kh, kw, st, sh, sw, meta.is_chw, meta.out_nchw, dtype_in, dtype_out);
  } else {
    return launch_with_pdl(
        patch_conv_warp_kernel<false, false>, grid, block, 0, stream, meta.use_pdl,
        input_ptr, weight_ptr, bias_ptr, pos_add_ptr, out_ptr,
        B, in_c, out_c, in_t, in_h, in_w, out_t, out_h, out_w,
        kt, kh, kw, st, sh, sw, meta.is_chw, meta.out_nchw, dtype_in, dtype_out);
  }
}

cudaError_t launch_laser_gather_embed_sm120(
    const void* table_ptr,
    const void* indices_ptr,
    void* out_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream) {
  if (!table_ptr || !out_ptr) return cudaErrorInvalidValue;
  const int64_t M = (meta.M > 0) ? meta.M : 1;
  const int64_t K = (meta.K > 0) ? meta.K : 1;
  const int64_t N = (meta.N > 0) ? meta.N : 1;
  const int32_t dtype_in = (meta.dtype_in >= 0) ? meta.dtype_in : LASER_DTYPE_BF16;
  const int32_t dtype_out = (meta.dtype_out >= 0) ? meta.dtype_out : dtype_in;
  const int32_t idx_dtype = (meta.idx_dtype >= 0) ? meta.idx_dtype : LASER_DTYPE_INT32;
  const int64_t idx_stride = (meta.sub_dims[0] > 0)
                                 ? meta.sub_dims[0]
                                 : ((meta.kv_seq_stride > 0) ? meta.kv_seq_stride : 1);
  const int64_t idx_offset = (meta.offsets[0] > 0)
                                 ? meta.offsets[0]
                                 : ((meta.kv_seq_offset > 0) ? meta.kv_seq_offset : 0);

  const int32_t eb = dtype_bytes(dtype_in);
  const int64_t row_bytes = K * eb;
  if (dtype_in == dtype_out && (row_bytes & 15) == 0 &&
      is_aligned_16(table_ptr) && is_aligned_16(out_ptr)) {
    const int64_t row_u4 = row_bytes >> 4;
    const int64_t total_u4 = M * row_u4;
    dim3 block(256);
    dim3 grid(static_cast<unsigned>(std::min<int64_t>((total_u4 + 255) / 256, 65535)));
    return launch_with_pdl(
        gather_embed_vec16_kernel, grid, block, 0, stream, meta.use_pdl,
        reinterpret_cast<const uint4*>(table_ptr), indices_ptr,
        reinterpret_cast<uint4*>(out_ptr),
        M, row_u4, N, idx_dtype, idx_stride, idx_offset);
  }

  const int64_t total = M * K;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>(std::min<int64_t>((total + 255) / 256, 65535)));
  return launch_with_pdl(
      gather_embed_scalar_kernel, grid, block, 0, stream, meta.use_pdl,
      table_ptr, indices_ptr, out_ptr, M, K, N,
      dtype_in, dtype_out, idx_dtype, idx_stride, idx_offset);
}

cudaError_t launch_laser_transpose_nd_sm120(
    const void* src_ptr,
    const void* bias_ptr,
    void* dst_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream) {
  if (!src_ptr || !dst_ptr) return cudaErrorInvalidValue;
  NdDesc6 desc = make_nd_desc(meta);
  const int32_t dtype_in = (meta.dtype_in >= 0) ? meta.dtype_in : LASER_DTYPE_BF16;
  const int32_t dtype_out = (meta.dtype_out >= 0) ? meta.dtype_out : dtype_in;

  if (desc.ndim == 2 && meta.perm[0] == 1 && meta.perm[1] == 0 &&
      dtype_in == dtype_out && dtype_bytes(dtype_in) == 2) {
    dim3 block(32, 32);
    dim3 grid(static_cast<unsigned>((desc.dims[1] + 31) / 32),
              static_cast<unsigned>((desc.dims[0] + 31) / 32));
    return launch_with_pdl(
        transpose_2d_tiled_u16_kernel, grid, block, 0, stream, meta.use_pdl,
        reinterpret_cast<const uint16_t*>(src_ptr),
        bias_ptr,
        reinterpret_cast<uint16_t*>(dst_ptr),
        desc.dims[0], desc.dims[1], dtype_out);
  }

  const int32_t eb = dtype_bytes(dtype_in);
  const int64_t last_dst_bytes = desc.dst_dims[desc.ndim - 1] * eb;
  if (desc.ndim >= 2 && meta.perm[desc.ndim - 1] == desc.ndim - 1 &&
      !bias_ptr && dtype_in == dtype_out && (last_dst_bytes & 15) == 0 &&
      is_aligned_16(src_ptr) && is_aligned_16(dst_ptr)) {
    const int64_t inner_u4 = last_dst_bytes >> 4;
    const int64_t total_u4 = (desc.total_elems / desc.dst_dims[desc.ndim - 1]) * inner_u4;
    dim3 block(256);
    dim3 grid(static_cast<unsigned>(std::min<int64_t>((total_u4 + 255) / 256, 65535)));
    return launch_with_pdl(
        transpose_nd_vec16_inner_kernel, grid, block, 0, stream, meta.use_pdl,
        reinterpret_cast<const uint4*>(src_ptr),
        reinterpret_cast<uint4*>(dst_ptr),
        desc, inner_u4);
  }

  dim3 block(256);
  dim3 grid(static_cast<unsigned>(std::min<int64_t>((desc.total_elems + 255) / 256, 65535)));
  return launch_with_pdl(
      transpose_nd_scalar_kernel, grid, block, 0, stream, meta.use_pdl,
      src_ptr, bias_ptr, dst_ptr, desc, dtype_in, dtype_out);
}

cudaError_t launch_laser_slice_insert_pad_sm120(
    const void* const* inputs,
    size_t num_inputs_sz,
    void* dst_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream) {
  const int32_t num_inputs = static_cast<int32_t>(num_inputs_sz);
  if (!inputs || num_inputs < 1 || !dst_ptr) return cudaErrorInvalidValue;
  const int32_t dtype = (meta.dtype_in >= 0) ? meta.dtype_in : LASER_DTYPE_BF16;

  if (meta.op_kind == LASER_SLICE_CONCAT) {
    ConcatInputs6 c{};
    c.num_inputs = std::min(num_inputs, 6);
    c.ndim = (meta.ndim > 0 && meta.ndim <= 6) ? meta.ndim : 1;
    c.axis = (meta.concat_axis >= 0 && meta.concat_axis < c.ndim) ? meta.concat_axis : 0;
    c.total_dst = 1;
    for (int i = 0; i < c.ndim; ++i) {
      c.dst_dims[i] = (meta.dims[i] > 0) ? meta.dims[i] : 1;
      c.total_dst *= c.dst_dims[i];
    }
    c.dst_strides[c.ndim - 1] = 1;
    for (int i = c.ndim - 2; i >= 0; --i) {
      c.dst_strides[i] = c.dst_strides[i + 1] * c.dst_dims[i + 1];
    }
    int64_t sum_sub = 0;
    for (int i = 0; i < c.num_inputs; ++i) {
      c.ptrs[i] = inputs[i];
      sum_sub += (meta.sub_dims[i] > 0) ? meta.sub_dims[i] : 0;
    }
    int64_t running = 0;
    if (sum_sub == c.dst_dims[c.axis]) {
      for (int i = 0; i < c.num_inputs; ++i) {
        c.axis_offsets[i] = running;
        c.axis_lens[i] = meta.sub_dims[i];
        running += c.axis_lens[i];
      }
    } else if (c.num_inputs == 2 && meta.sub_dims[c.axis] > 0 && meta.sub_dims[c.axis] < c.dst_dims[c.axis]) {
      c.axis_offsets[0] = 0;
      c.axis_lens[0] = meta.sub_dims[c.axis];
      c.axis_offsets[1] = c.axis_lens[0];
      c.axis_lens[1] = c.dst_dims[c.axis] - c.axis_lens[0];
    } else {
      const int64_t each = c.dst_dims[c.axis] / c.num_inputs;
      for (int i = 0; i < c.num_inputs; ++i) {
        c.axis_offsets[i] = i * each;
        c.axis_lens[i] = (i == c.num_inputs - 1) ? (c.dst_dims[c.axis] - i * each) : each;
      }
    }
    dim3 block(256);
    dim3 grid(static_cast<unsigned>(std::min<int64_t>((c.total_dst + 255) / 256, 65535)));
    return launch_with_pdl(
        slice_concat_kernel, grid, block, 0, stream, meta.use_pdl, c, dst_ptr, dtype);
  }

  SliceNd6 s{};
  s.ndim = (meta.ndim > 0 && meta.ndim <= 6) ? meta.ndim : 1;
  s.total_dst = 1;
  s.total_sub = 1;
  for (int i = 0; i < s.ndim; ++i) {
    s.dst_dims[i] = (meta.dims[i] > 0) ? meta.dims[i] : 1;
    s.sub_dims[i] = (meta.sub_dims[i] > 0) ? meta.sub_dims[i] : s.dst_dims[i];
    s.offsets[i] = (meta.offsets[i] >= 0) ? meta.offsets[i] : 0;
    s.total_dst *= s.dst_dims[i];
    s.total_sub *= s.sub_dims[i];
  }
  s.dst_strides[s.ndim - 1] = 1;
  s.sub_strides[s.ndim - 1] = 1;
  for (int i = s.ndim - 2; i >= 0; --i) {
    s.dst_strides[i] = s.dst_strides[i + 1] * s.dst_dims[i + 1];
    s.sub_strides[i] = s.sub_strides[i + 1] * s.sub_dims[i + 1];
  }

  if (meta.op_kind == LASER_SLICE_EXTRACT) {
    const int32_t eb = dtype_bytes(dtype);
    const int64_t sub_last_b = s.sub_dims[s.ndim - 1] * eb;
    const int64_t dst_last_b = s.dst_dims[s.ndim - 1] * eb;
    const int64_t off_last_b = s.offsets[s.ndim - 1] * eb;
    if ((sub_last_b & 15) == 0 && (dst_last_b & 15) == 0 && (off_last_b & 15) == 0 &&
        is_aligned_16(inputs[0]) && is_aligned_16(dst_ptr)) {
      const int64_t src_u4 = dst_last_b >> 4;
      const int64_t dst_u4 = sub_last_b >> 4;
      const int64_t off_u4 = off_last_b >> 4;
      const int64_t total_u4 = (s.total_sub / s.sub_dims[s.ndim - 1]) * dst_u4;
      dim3 block(256);
      dim3 grid(static_cast<unsigned>(std::min<int64_t>((total_u4 + 255) / 256, 65535)));
      return launch_with_pdl(
          slice_extract_vec16_kernel, grid, block, 0, stream, meta.use_pdl,
          reinterpret_cast<const uint4*>(inputs[0]),
          reinterpret_cast<uint4*>(dst_ptr),
          s, src_u4, dst_u4, off_u4);
    }
    dim3 block(256);
    dim3 grid(static_cast<unsigned>(std::min<int64_t>((s.total_sub + 255) / 256, 65535)));
    return launch_with_pdl(
        slice_extract_scalar_kernel, grid, block, 0, stream, meta.use_pdl,
        inputs[0], dst_ptr, s, dtype);
  }

  // INSERT (1) or PAD (2)
  const bool is_pad = (meta.op_kind == LASER_SLICE_PAD);
  const void* base_ptr = (!is_pad && num_inputs >= 2) ? inputs[0] : nullptr;
  const void* upd_ptr = (!is_pad && num_inputs >= 2) ? inputs[1] : inputs[0];
  const bool in_place = (!is_pad && base_ptr == dst_ptr);
  const int32_t eb = dtype_bytes(dtype);
  const int64_t dst_last_b = s.dst_dims[s.ndim - 1] * eb;
  const int64_t sub_last_b = s.sub_dims[s.ndim - 1] * eb;
  const int64_t off_last_b = s.offsets[s.ndim - 1] * eb;
  const bool pad_packable =
      (dtype != LASER_DTYPE_INT64 || meta.scalar_b == 0.0f) &&
      (dtype != LASER_DTYPE_FP8_E4M3 || meta.scalar_b == 0.0f);

  if ((dst_last_b & 15) == 0 && (sub_last_b & 15) == 0 && (off_last_b & 15) == 0 &&
      is_aligned_16(upd_ptr) && is_aligned_16(dst_ptr) &&
      (!base_ptr || is_aligned_16(base_ptr)) && (in_place || base_ptr || pad_packable)) {
    const int64_t dst_u4 = dst_last_b >> 4;
    const int64_t sub_u4 = sub_last_b >> 4;
    const int64_t off_u4 = off_last_b >> 4;
    const int64_t work_u4 = in_place
        ? ((s.total_sub / s.sub_dims[s.ndim - 1]) * sub_u4)
        : ((s.total_dst / s.dst_dims[s.ndim - 1]) * dst_u4);
    dim3 block(256);
    dim3 grid(static_cast<unsigned>(std::min<int64_t>(std::max<int64_t>(1, (work_u4 + 255) / 256), 65535)));
    return launch_with_pdl(
        slice_insert_or_pad_vec_kernel<uint4>, grid, block, 0, stream, meta.use_pdl,
        reinterpret_cast<const uint4*>(base_ptr),
        reinterpret_cast<const uint4*>(upd_ptr),
        reinterpret_cast<uint4*>(dst_ptr),
        s, dst_u4, sub_u4, off_u4, meta.scalar_b, dtype, in_place);
  }
  if ((dst_last_b & 3) == 0 && (sub_last_b & 3) == 0 && (off_last_b & 3) == 0 &&
      is_aligned_4(upd_ptr) && is_aligned_4(dst_ptr) &&
      (!base_ptr || is_aligned_4(base_ptr)) && (in_place || base_ptr || pad_packable)) {
    const int64_t dst_u32 = dst_last_b >> 2;
    const int64_t sub_u32 = sub_last_b >> 2;
    const int64_t off_u32 = off_last_b >> 2;
    const int64_t work_u32 = in_place
        ? ((s.total_sub / s.sub_dims[s.ndim - 1]) * sub_u32)
        : ((s.total_dst / s.dst_dims[s.ndim - 1]) * dst_u32);
    dim3 block(256);
    dim3 grid(static_cast<unsigned>(std::min<int64_t>(std::max<int64_t>(1, (work_u32 + 255) / 256), 65535)));
    return launch_with_pdl(
        slice_insert_or_pad_vec_kernel<uint32_t>, grid, block, 0, stream, meta.use_pdl,
        reinterpret_cast<const uint32_t*>(base_ptr),
        reinterpret_cast<const uint32_t*>(upd_ptr),
        reinterpret_cast<uint32_t*>(dst_ptr),
        s, dst_u32, sub_u32, off_u32, meta.scalar_b, dtype, in_place);
  }

  const int64_t work = in_place ? s.total_sub : s.total_dst;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>(std::min<int64_t>((work + 255) / 256, 65535)));
  return launch_with_pdl(
      slice_insert_or_pad_kernel, grid, block, 0, stream, meta.use_pdl,
      base_ptr, upd_ptr, dst_ptr, s, meta.scalar_b, dtype, in_place);
}

cudaError_t launch_laser_elem_generic_sm120(
    const void* const* inputs,
    size_t num_inputs_sz,
    void* out_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream) {
  const int32_t num_inputs = static_cast<int32_t>(num_inputs_sz);
  if (!inputs || num_inputs < 1 || !out_ptr) return cudaErrorInvalidValue;
  const int64_t M = (meta.M > 0) ? meta.M : 1;
  const int64_t K = (meta.K > 0) ? meta.K : 1;
  const int32_t dtype_in = (meta.dtype_in >= 0) ? meta.dtype_in : LASER_DTYPE_BF16;
  const int32_t dtype_out = (meta.dtype_out >= 0) ? meta.dtype_out : dtype_in;
  const void* a_ptr = inputs[0];
  const void* b_ptr = (num_inputs >= 2) ? inputs[1] : nullptr;
  const void* c_ptr = (num_inputs >= 3) ? inputs[2] : nullptr;

  if (dtype_in == LASER_DTYPE_BF16 && dtype_out == LASER_DTYPE_BF16 &&
      meta.bcast_mode < 6 &&
      (K & 7) == 0 && is_aligned_16(a_ptr) && is_aligned_16(out_ptr) &&
      (!b_ptr || meta.bcast_mode == 2 || meta.bcast_mode == 3 || is_aligned_16(b_ptr)) &&
      (!c_ptr || is_aligned_16(c_ptr))) {
    const int64_t K_u4 = K >> 3;
    const int64_t total_u4 = M * K_u4;
    dim3 block(256);
    dim3 grid(static_cast<unsigned>(std::min<int64_t>((total_u4 + 255) / 256, 65535)));
    return launch_with_pdl(
        elem_generic_bf16_vec8_kernel, grid, block, 0, stream, meta.use_pdl,
        reinterpret_cast<const uint4*>(a_ptr),
        reinterpret_cast<const uint4*>(b_ptr),
        reinterpret_cast<const uint4*>(c_ptr),
        reinterpret_cast<uint4*>(out_ptr),
        M, K_u4, meta.op_kind, num_inputs, meta.bcast_mode, meta.alpha, meta.scalar_b);
  }

  SliceNd6 nd{};
  if (meta.bcast_mode == 6 && meta.ndim > 0 && meta.ndim <= 6) {
    nd.ndim = meta.ndim;
    for (int i = 0; i < nd.ndim; ++i) {
      nd.dst_dims[i] = (meta.dims[i] > 0) ? meta.dims[i] : 1;
      nd.sub_dims[i] = (meta.sub_dims[i] > 0) ? meta.sub_dims[i] : 1;
    }
    nd.dst_strides[nd.ndim - 1] = 1;
    nd.sub_strides[nd.ndim - 1] = 1;
    for (int i = nd.ndim - 2; i >= 0; --i) {
      nd.dst_strides[i] = nd.dst_strides[i + 1] * nd.dst_dims[i + 1];
      nd.sub_strides[i] = nd.sub_strides[i + 1] * nd.sub_dims[i + 1];
    }
  }
  const int64_t total = M * K;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>(std::min<int64_t>((total + 255) / 256, 65535)));
  return launch_with_pdl(
      elem_generic_scalar_kernel, grid, block, 0, stream, meta.use_pdl,
      a_ptr, b_ptr, c_ptr, out_ptr,
      M, K, meta.op_kind, num_inputs, meta.bcast_mode, meta.alpha, meta.scalar_b,
      dtype_in, dtype_out, nd);
}

cudaError_t launch_laser_reduce_generic_sm120(
    const void* const* inputs,
    size_t num_inputs_sz,
    void* out_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream) {
  const int32_t num_inputs = static_cast<int32_t>(num_inputs_sz);
  if (!inputs || num_inputs < 1 || !out_ptr) return cudaErrorInvalidValue;
  const int64_t M = (meta.M > 0) ? meta.M : 1;
  const int64_t K = (meta.K > 0) ? meta.K : 1;
  const int32_t dtype_in = (meta.dtype_in >= 0) ? meta.dtype_in : LASER_DTYPE_BF16;
  const int32_t dtype_out = (meta.dtype_out >= 0) ? meta.dtype_out : dtype_in;
  const float eps = (meta.eps > 0.0f) ? meta.eps : 1e-6f;
  int idx = 1;
  const void* w_ptr = (meta.has_norm_w != 0 && idx < num_inputs) ? inputs[idx++] : nullptr;
  const void* b_ptr = (meta.has_bias != 0 && idx < num_inputs) ? inputs[idx++] : nullptr;

  bool has_perm = false;
  if (meta.ndim > 1 && meta.ndim <= 6) {
    for (int i = 0; i < meta.ndim; ++i) {
      if (meta.perm[i] != i) has_perm = true;
    }
  }
  NdDesc6 perm_desc{};
  if (has_perm) {
    perm_desc = make_nd_desc(meta);
    // Also convert perm_desc for src -> dst scatter: perm_desc.src_stride_for_dst_dim[d]
    // already equals dst_strides for dim d? No, we need dst stride for src dim d!
    for (int s_dim = 0; s_dim < perm_desc.ndim; ++s_dim) {
      for (int d_dim = 0; d_dim < perm_desc.ndim; ++d_dim) {
        int p = meta.perm[d_dim];
        if (p == s_dim) {
          perm_desc.src_stride_for_dst_dim[s_dim] = perm_desc.dst_strides[d_dim];
        }
      }
    }
  }

  int threads = 256;
  if (K <= 32) threads = 32;
  else if (K <= 64) threads = 64;
  else if (K <= 128) threads = 128;
  dim3 block(static_cast<unsigned>(threads));
  dim3 grid(static_cast<unsigned>(M));

  if (has_perm) {
    return launch_with_pdl(
        reduce_generic_row_kernel<true>, grid, block, 0, stream, meta.use_pdl,
        inputs[0], w_ptr, b_ptr, out_ptr, M, K, meta.op_kind, eps,
        meta.has_norm_w, meta.has_bias, meta.ada_add_one, dtype_in, dtype_out, perm_desc);
  }
  return launch_with_pdl(
      reduce_generic_row_kernel<false>, grid, block, 0, stream, meta.use_pdl,
      inputs[0], w_ptr, b_ptr, out_ptr, M, K, meta.op_kind, eps,
      meta.has_norm_w, meta.has_bias, meta.ada_add_one, dtype_in, dtype_out, perm_desc);
}

void init_generic_sm120_workspaces(int device_id) {
  init_generic_ws_impl(device_id);
}

}  // namespace laser_hal
