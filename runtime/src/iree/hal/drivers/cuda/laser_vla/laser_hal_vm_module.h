// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVERS_CUDA_LASER_VLA_LASER_HAL_VM_MODULE_H_
#define IREE_HAL_DRIVERS_CUDA_LASER_VLA_LASER_HAL_VM_MODULE_H_

#include <stddef.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "iree/vm/api.h"
#include "laser_hal_c_api.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Shared mutable binding populated by the host runner once the CUDA HAL device
// is resolved and before the VM context instantiates module state.
// All handles are borrowed when owned_by_module == 0.
typedef struct iree_laser_hal_binding_t {
  int32_t device_id;
  laser_hal_runtime_handle_t runtime;
  laser_static_arenas_handle_t arenas;
  const LaserExternalSchedulerHookC* scheduler_hook;
  // Optional path to ExecutionPlan JSON carrying kernel metadata entries.
  const char* plan_json_path;
  // Populated by module calls for lightweight diagnostics.
  uint64_t dispatch_count;
  uint64_t arena_bind_count;
  uint64_t prefetch_count;
  uint64_t event_sync_count;
  uint64_t state_op_count;
} iree_laser_hal_binding_t;

// Initializes |out_binding| with default zeroed values.
static inline void iree_laser_hal_binding_initialize(
    iree_laser_hal_binding_t* out_binding) {
  if (!out_binding) return;
  out_binding->device_id = 0;
  out_binding->runtime = NULL;
  out_binding->arenas = NULL;
  out_binding->scheduler_hook = NULL;
  out_binding->plan_json_path = NULL;
  out_binding->dispatch_count = 0;
  out_binding->arena_bind_count = 0;
  out_binding->prefetch_count = 0;
  out_binding->event_sync_count = 0;
  out_binding->state_op_count = 0;
}

// Creates the native VM module `laser_hal` implementing every `vm.import` in
// `Dialect/LaserVLA/IR/laser_hal.imports.mlir`:
//   - custom_dispatch(device, channel_id, kernel_id, enable_pdl,
//                     grid_xyz, block_xyz, shared_mem_bytes, buffers...)
//   - arena_bind(device, arena_kind, offset_bytes, size_bytes) -> !hal.buffer
//   - l2_prefetch(device, buffer, bytes, channel_id)
//   - state_alloc(device, layout_kind, window_len, elem_bytes) -> i64
//   - state_commit(state_handle, step_id, t_commit)
//   - state_rollback(state_handle, step_id)
//   - state_retire(state_handle, t_retire)
//   - event_sync(device, src_channel, dst_channel, event_id)
//
// If |binding| is NULL, each VM context lazily allocates its own internal
// HalRuntime and leaves StaticArenas empty until externally provided.
// All hot-path calls avoid cudaDeviceSynchronize, cudaStreamSynchronize, and
// cudaMalloc so they remain CUDA Graph capture-safe.
iree_status_t iree_laser_hal_module_create(iree_vm_instance_t* instance,
                                           iree_laser_hal_binding_t* binding,
                                           iree_allocator_t host_allocator,
                                           iree_vm_module_t** out_module);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVERS_CUDA_LASER_VLA_LASER_HAL_VM_MODULE_H_
