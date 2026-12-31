// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "laser_sm120_kernels.h"

namespace laser_hal {
// Direct binding for a priced library implementation, without re-routing to
// a different kernel on the host. The caller must check the return value.
bool launch_vendor_matmul_sm120(
    const void* a_ptr,
    const void* b_ptr,
    const void* sfa_ptr,
    const void* sfb_ptr,
    const void* bias_ptr,
    const void* residual_or_norm_w_ptr,
    void* out_ptr,
    const KernelShapeMeta& meta,
    cudaStream_t stream);
}  // namespace laser_hal
