// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "laser_sm120_kernels.h"

namespace laser_hal {

// Each pair encodes a real value as hi + lo. The two tensors are separate
// bindings, so neither the allocator nor the command ABI assumes adjacency.
cudaError_t launch_pair_norm(const KernelShapeMeta&, const void* x, const void* residual,
                             const void* gamma, const void* beta, void* hi, void* lo,
                             void* sum, cudaStream_t);
cudaError_t launch_pair_gemm(const KernelShapeMeta&, const void* hi, const void* lo,
                             const void* weight, const void* bias, void* out, cudaStream_t);
cudaError_t launch_pair_gelu(const KernelShapeMeta&, const void* x, void* hi, void* lo,
                             cudaStream_t);
cudaError_t launch_pair_rope(const KernelShapeMeta&, const void* qkv, const void* cosine,
                             const void* sine, void* packed, cudaStream_t);
cudaError_t launch_pair_attention(const KernelShapeMeta&, const void* packed, void* hi,
                                  void* lo, cudaStream_t);

}  // namespace laser_hal
