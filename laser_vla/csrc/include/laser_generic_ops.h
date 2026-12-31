// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#include "laser_sm120_kernels.h"

namespace laser_hal {

enum LaserElemOpKind : int32_t {
  LASER_ELEM_ADD = 0,
  LASER_ELEM_SUB = 1,
  LASER_ELEM_MUL = 2,
  LASER_ELEM_DIV = 3,
  LASER_ELEM_NEG = 4,
  LASER_ELEM_EXP = 5,
  LASER_ELEM_LOG1P = 6,
  LASER_ELEM_ABS = 7,
  LASER_ELEM_SOFTPLUS = 8,
  LASER_ELEM_NEG_SOFTPLUS = 9,
  LASER_ELEM_SILU = 10,
  LASER_ELEM_GELU = 11,
  LASER_ELEM_SIGMOID = 12,
  LASER_ELEM_TANH = 13,
  LASER_ELEM_RSQRT = 14,
  LASER_ELEM_CAST = 15,
  LASER_ELEM_ONE_PLUS = 16,
  LASER_ELEM_MUL_SIGMOID = 17,
  LASER_ELEM_EULER = 18,
  LASER_ELEM_AFFINE = 19,
  LASER_ELEM_LINEAR2 = 20,
  LASER_ELEM_AXPBY = 21,
};

enum LaserReduceOpKind : int32_t {
  LASER_REDUCE_SUM = 0,
  LASER_REDUCE_MAX = 1,
  LASER_REDUCE_MEAN = 2,
  LASER_REDUCE_SUM_SQ = 3,
  LASER_REDUCE_SOFTMAX = 4,
  LASER_REDUCE_RMSNORM = 5,
  LASER_REDUCE_LAYERNORM = 6,
};

enum LaserSliceOpKind : int32_t {
  LASER_SLICE_EXTRACT = 0,
  LASER_SLICE_INSERT = 1,
  LASER_SLICE_PAD = 2,
  LASER_SLICE_CONCAT = 3,
};

void init_generic_sm120_workspaces(int device_id);

cudaError_t launch_laser_patch_conv_sm120(
    const void* input_ptr,
    const void* weight_ptr,
    const void* bias_ptr,
    const void* pos_add_ptr,
    void* out_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream);

cudaError_t launch_laser_gather_embed_sm120(
    const void* table_ptr,
    const void* indices_ptr,
    void* out_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream);

cudaError_t launch_laser_transpose_nd_sm120(
    const void* src_ptr,
    const void* bias_ptr,
    void* dst_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream);

cudaError_t launch_laser_slice_insert_pad_sm120(
    const void* const* inputs,
    size_t num_inputs,
    void* dst_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream);

cudaError_t launch_laser_elem_generic_sm120(
    const void* const* inputs,
    size_t num_inputs,
    void* out_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream);

cudaError_t launch_laser_reduce_generic_sm120(
    const void* const* inputs,
    size_t num_inputs,
    void* out_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream);

}  // namespace laser_hal
