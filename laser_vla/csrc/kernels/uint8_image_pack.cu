// SPDX-License-Identifier: Apache-2.0
// ATTRIBUTION: source_repo=laser-vla-local commit=phase2-sm120 file=csrc/kernels/uint8_image_pack.cu symbol=laser_uint8_image_pack_sm120 license=Apache-2.0

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "laser_sm120_kernels.h"

namespace laser_hal {

namespace {

__device__ inline float load_rgb_pixel(
    const uint8_t* img,
    int b,
    int y,
    int x,
    int c,
    int in_h,
    int in_w,
    int is_chw) {
  y = max(0, min(y, in_h - 1));
  x = max(0, min(x, in_w - 1));
  int64_t idx = 0;
  if (is_chw) {
    idx = ((static_cast<int64_t>(b) * 3 + c) * in_h + y) * in_w + x;
  } else {
    idx = ((static_cast<int64_t>(b) * in_h + y) * in_w + x) * 3 + c;
  }
  return static_cast<float>(img[idx]);
}

template <typename OutT>
__device__ inline OutT pack_out_cast(float v);

template <>
__device__ inline __nv_bfloat16 pack_out_cast<__nv_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

template <>
__device__ inline __nv_fp8_e4m3 pack_out_cast<__nv_fp8_e4m3>(float v) {
  return __nv_fp8_e4m3(v);
}

template <typename OutT>
__global__ void uint8_image_pack_kernel(
    const uint8_t* __restrict__ img,
    OutT* __restrict__ out,
    int batch,
    int in_h,
    int in_w,
    int out_h,
    int out_w,
    int patch_size,
    int is_chw,
    float mean0,
    float mean1,
    float mean2,
    float inv_std0,
    float inv_std1,
    float inv_std2) {
  const int grid_h = out_h / patch_size;
  const int grid_w = out_w / patch_size;
  const int num_patches = grid_h * grid_w;
  const int patch_dim = 3 * patch_size * patch_size;
  const int64_t total_elems = static_cast<int64_t>(batch) * num_patches * patch_dim;

  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;

  const int within_patch = static_cast<int>(idx % patch_dim);
  const int patch_idx = static_cast<int>((idx / patch_dim) % num_patches);
  const int b = static_cast<int>(idx / (static_cast<int64_t>(num_patches) * patch_dim));

  const int c = within_patch / (patch_size * patch_size);
  const int rem = within_patch % (patch_size * patch_size);
  const int py = rem / patch_size;
  const int px = rem % patch_size;

  const int ph = patch_idx / grid_w;
  const int pw = patch_idx % grid_w;

  const int dst_y = ph * patch_size + py;
  const int dst_x = pw * patch_size + px;

  // Bilinear resize matching align_corners=False
  const float scale_y = static_cast<float>(in_h) / static_cast<float>(out_h);
  const float scale_x = static_cast<float>(in_w) / static_cast<float>(out_w);
  float fy = (static_cast<float>(dst_y) + 0.5f) * scale_y - 0.5f;
  float fx = (static_cast<float>(dst_x) + 0.5f) * scale_x - 0.5f;
  fy = fmaxf(0.0f, fminf(fy, static_cast<float>(in_h - 1)));
  fx = fmaxf(0.0f, fminf(fx, static_cast<float>(in_w - 1)));

  const int y0 = static_cast<int>(floorf(fy));
  const int x0 = static_cast<int>(floorf(fx));
  const int y1 = min(y0 + 1, in_h - 1);
  const int x1 = min(x0 + 1, in_w - 1);
  const float wy = fy - static_cast<float>(y0);
  const float wx = fx - static_cast<float>(x0);

  const float p00 = load_rgb_pixel(img, b, y0, x0, c, in_h, in_w, is_chw);
  const float p01 = load_rgb_pixel(img, b, y0, x1, c, in_h, in_w, is_chw);
  const float p10 = load_rgb_pixel(img, b, y1, x0, c, in_h, in_w, is_chw);
  const float p11 = load_rgb_pixel(img, b, y1, x1, c, in_h, in_w, is_chw);

  const float interp = (1.0f - wy) * ((1.0f - wx) * p00 + wx * p01) +
                       wy * ((1.0f - wx) * p10 + wx * p11);

  const float mean = (c == 0) ? mean0 : ((c == 1) ? mean1 : mean2);
  const float inv_std = (c == 0) ? inv_std0 : ((c == 1) ? inv_std1 : inv_std2);
  const float norm_val = ((interp / 255.0f) - mean) * inv_std;

  out[idx] = pack_out_cast<OutT>(norm_val);
}

}  // namespace

cudaError_t launch_laser_uint8_image_pack_sm120(
    const uint8_t* img_ptr,
    void* out_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream) {
  if (meta.batch <= 0 || meta.in_h <= 0 || meta.in_w <= 0 ||
      meta.out_h <= 0 || meta.out_w <= 0 || meta.patch_size <= 0 ||
      (meta.out_h % meta.patch_size) != 0 || (meta.out_w % meta.patch_size) != 0) {
    return cudaErrorInvalidValue;
  }

  const int grid_h = meta.out_h / meta.patch_size;
  const int grid_w = meta.out_w / meta.patch_size;
  const int64_t total_elems =
      static_cast<int64_t>(meta.batch) * grid_h * grid_w * 3 * meta.patch_size * meta.patch_size;

  constexpr int threads = 256;
  const int blocks = static_cast<int>((total_elems + threads - 1) / threads);

  if (meta.out_dtype == LASER_DTYPE_FP8_E4M3) {
    uint8_image_pack_kernel<__nv_fp8_e4m3><<<blocks, threads, 0, stream>>>(
        img_ptr,
        static_cast<__nv_fp8_e4m3*>(out_ptr),
        meta.batch, meta.in_h, meta.in_w, meta.out_h, meta.out_w,
        meta.patch_size, meta.is_chw,
        meta.mean[0], meta.mean[1], meta.mean[2],
        meta.inv_std[0], meta.inv_std[1], meta.inv_std[2]);
  } else {
    uint8_image_pack_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
        img_ptr,
        static_cast<__nv_bfloat16*>(out_ptr),
        meta.batch, meta.in_h, meta.in_w, meta.out_h, meta.out_w,
        meta.patch_size, meta.is_chw,
        meta.mean[0], meta.mean[1], meta.mean[2],
        meta.inv_std[0], meta.inv_std[1], meta.inv_std[2]);
  }
  return cudaGetLastError();
}

}  // namespace laser_hal
