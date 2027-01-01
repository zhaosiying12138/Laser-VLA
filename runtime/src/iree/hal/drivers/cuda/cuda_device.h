// Copyright 2023 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVERS_CUDA_CUDA_DEVICE_H_
#define IREE_HAL_DRIVERS_CUDA_CUDA_DEVICE_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/cuda/api.h"
#include "iree/hal/drivers/cuda/cuda_dynamic_symbols.h"
#include "iree/hal/drivers/cuda/nccl_dynamic_symbols.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Creates a device that owns and manages its own CUcontext.
iree_status_t iree_hal_cuda_device_create(
    iree_hal_driver_t* driver, iree_string_view_t identifier,
    const iree_hal_cuda_device_params_t* params,
    const iree_hal_cuda_dynamic_symbols_t* symbols,
    const iree_hal_cuda_nccl_dynamic_symbols_t* nccl_symbols, CUdevice device,
    const iree_hal_device_create_params_t* create_params,
    iree_allocator_t host_allocator, iree_hal_device_t** out_device);

// Creates a CUDA stream-backed command buffer using resources from the the
// given |base_device|.
iree_status_t iree_hal_cuda_device_create_stream_command_buffer(
    iree_hal_device_t* base_device, iree_hal_command_buffer_mode_t mode,
    iree_hal_command_category_t command_categories,
    iree_host_size_t binding_capacity,
    iree_hal_command_buffer_t** out_command_buffer);

// Returns the CUDA context bound to the given |device| if it is a CUDA device
// and otherwise returns NULL.
//
// WARNING: this API is unsafe and unstable. HAL devices may have any number of
// contexts and the context may be in use on other threads.
CUcontext iree_hal_cuda_device_context(iree_hal_device_t* device);

// Returns the dynamic symbol table from the |device| if it is a CUDA device
// and otherwise returns NULL.
//
// WARNING: the symbols are only valid for as long as the device is. Hosting
// libraries and applications should prefer to either link against CUDA
// themselves or maintain their own dynamic linking support: the IREE runtime
// only provides the symbols required by the HAL driver and not the entirety of
// the API.
const iree_hal_cuda_dynamic_symbols_t* iree_hal_cuda_device_dynamic_symbols(
    iree_hal_device_t* device);

// Whole-invocation CUDA Graph capture API for zero-overhead steady-state replay.
iree_status_t iree_hal_cuda_device_capture_begin(iree_hal_device_t* device);
// Optional read-only observation of the captured graph while its context is
// current. The observer must not retain or modify the borrowed graph.
typedef iree_status_t (*iree_hal_cuda_graph_inspector_t)(CUgraph graph,
                                                          void* user_data);
iree_status_t iree_hal_cuda_device_capture_end_inspect(
    iree_hal_device_t* device, CUgraphExec* out_graph_exec,
    iree_hal_cuda_graph_inspector_t inspect, void* user_data);
iree_status_t iree_hal_cuda_device_capture_end(iree_hal_device_t* device,
                                               CUgraphExec* out_graph_exec);
iree_status_t iree_hal_cuda_device_capture_launch(iree_hal_device_t* device,
                                                  CUgraphExec graph_exec,
                                                  bool sync_stream);
void iree_hal_cuda_device_capture_destroy(iree_hal_device_t* device,
                                          CUgraphExec graph_exec);
bool iree_hal_cuda_device_is_capturing(iree_hal_device_t* device);
CUstream iree_hal_cuda_device_dispatch_stream(iree_hal_device_t* device);

// Tracks native IREE LLVMGPU hal.command_buffer.dispatch invocations (which
// exclude @laser_hal custom dispatches) for zero-PTX regression gates.
void iree_hal_cuda_reset_llvmgpu_dispatch_count(void);
void iree_hal_cuda_record_llvmgpu_dispatch(void);
uint64_t iree_hal_cuda_llvmgpu_dispatch_count(void);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVERS_CUDA_CUDA_DEVICE_H_
