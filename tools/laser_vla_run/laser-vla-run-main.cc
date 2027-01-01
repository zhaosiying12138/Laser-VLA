// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Pure C++ whole-graph `.vmfb` + `.irpa` + ExecutionPlan JSON runner for
// Laser-VLA. Zero Python and zero PyTorch on the inference hot path.

#include <cuda_runtime.h>
#include <time.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/base/internal/json.h"
#include "iree/base/tooling/flags.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/cuda/cuda_device.h"
#include "iree/hal/drivers/cuda/laser_vla/laser_hal_vm_module.h"
#include "iree/io/file_contents.h"
#include "iree/modules/hal/types.h"
#include "iree/tooling/context_util.h"
#include "iree/tooling/device_util.h"
#include "iree/tooling/function_io.h"
#include "iree/tooling/function_util.h"
#include "iree/tooling/process_results.h"
#include "iree/vm/api.h"
#include "iree/vm/bytecode/module.h"
#include "laser_hal_c_api.h"

IREE_FLAG(string, function, "",
          "Exported function in the .vmfb module to execute (auto-selected if "
          "only one exported function exists).");

IREE_FLAG_LIST(
    string, input,
    "Input scalar or buffer spec (matches iree-run-module format).");

IREE_FLAG(string, plan_json, "",
          "Optional path to compiler-emitted ExecutionPlan JSON supplying "
          "StaticArenas sizing, VRAM budget, and kernel metadata.");

IREE_FLAG(int64_t, batch_size, 1,
          "Static batch size B=N encoded in the compiled .vmfb.");

IREE_FLAG(int32_t, warmup, 10, "Number of unmeasured warmup iterations.");

IREE_FLAG(int32_t, iters, 50,
          "Number of timed steady-state iterations.");

IREE_FLAG(string, json_out, "",
          "Optional output path for JSON latency/VRAM/runtime report.");

IREE_FLAG(double, periodic_tick_ms, 0.0,
          "If > 0, paces steady-state iterations on a monotonic periodic tick "
          "using clock_nanosleep (zero busy-spin) and measures wake jitter.");

IREE_FLAG(int64_t, vram_budget_bytes, 0,
          "VRAM budget in bytes for BudgetBroker (0 = auto-query device).");

IREE_FLAG(int64_t, arena_constant_bytes, 0,
          "Override ConstantBank size in bytes.");
IREE_FLAG(bool, arena_alloc_constant_bank, false,
          "Allocate ConstantBank GPU slab from ExecutionPlan JSON even when "
          "weights are loaded by IREE's parameter provider.");
IREE_FLAG(int64_t, arena_transient_bytes, 0,
          "Override TransientArena size in bytes.");
IREE_FLAG(int64_t, arena_shared_bytes, 0,
          "Override MultiReaderSlot size in bytes.");
IREE_FLAG(int64_t, arena_session_bytes, 0,
          "Override per-bank SessionArena size in bytes (double-buffered 2x).");

IREE_FLAG(bool, fail_on_steady_alloc, true,
          "Return non-zero exit status if steady_state_malloc_count > 0.");

IREE_FLAG(bool, verify_runtime_selftest, false,
          "Run C++ runtime self-tests (StaticArenas, SteadyStateAllocGuard, "
          "MirroredRingBuffer O(1) rollback, ZeroCopyChannel StaleSeqError/"
          "BusBackpressureError, HalRuntime 4-channel async overlap, "
          "ExternalSchedulerHook, and provenance checks) and exit.");

IREE_FLAG(bool, print_outputs, false,
          "Print/check outputs using iree_tooling_process_results.");

IREE_FLAG(bool, sync_after_iter, true,
          "Wait on finish fences / CUDA channels at the end of each iteration "
          "so wall timing reflects full device completion.");

IREE_FLAG(bool, whole_graph_capture, true,
          "Capture the full model invocation into a single reusable CUgraphExec "
          "on the final warmup iteration for minimal steady-state launch "
          "overhead.");

IREE_FLAG(bool, enable_zero_copy_bus_check, false,
          "Exercise a ZeroCopyChannel lease handoff outside steady-state "
          "kernels to validate bus framing alongside module execution.");

IREE_FLAG(bool, verify_bit_exact, false,
          "Require two uncaptured invocations, two graph replays and the final "
          "measured output to match byte-for-byte. Copies are outside timing.");
IREE_FLAG(bool, quiet, false, "Suppress verbose stdout summary lines.");

IREE_FLAG(int32_t, cuda_device_id, 0,
          "CUDA device index used for StaticArenas/HalRuntime.");

namespace {

// Only executed outside the timed interval. Always copy to independent host
// storage: distinct VM list entries can still refer to the same arena span.
using ResultSnapshot = std::vector<std::vector<uint8_t>>;
static iree_status_t SnapshotOutputs(iree_hal_device_t* device,
                                     iree_vm_list_t* outputs,
                                     ResultSnapshot* dst) {
  const auto size = iree_vm_list_size(outputs);
  if (!size) return iree_make_status(IREE_STATUS_FAILED_PRECONDITION, "no results to verify");
  dst->resize(size);
  for (iree_host_size_t i = 0; i < size; ++i) {
    iree_vm_variant_t value = iree_vm_variant_empty();
    IREE_RETURN_IF_ERROR(iree_vm_list_get_variant_assign(outputs, i, &value));
    if (!iree_vm_variant_is_ref(value) || !iree_hal_buffer_view_isa(value.ref))
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "expected tensor output");
    auto* view = iree_hal_buffer_view_deref(value.ref);
    auto& bytes = dst->at(i);
    bytes.resize(iree_hal_buffer_view_byte_length(view));
    if (bytes.empty()) return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "empty output");
    IREE_RETURN_IF_ERROR(iree_hal_device_transfer_d2h(
        device, iree_hal_buffer_view_buffer(view), 0, bytes.data(), bytes.size(),
        IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout()));
  }
  return iree_ok_status();
}

struct GraphStats {
  uint64_t kernels = 0, copies = 0, allocations = 0, frees = 0, host_calls = 0;
};

static iree_status_t InspectGraph(CUgraph graph, void* user_data) {
  auto& stats = *static_cast<GraphStats*>(user_data);
  cudaGraph_t g = reinterpret_cast<cudaGraph_t>(graph);
  size_t n = 0;
  if (cudaGraphGetNodes(g, nullptr, &n) != cudaSuccess)
    return iree_make_status(IREE_STATUS_INTERNAL, "cannot count CUDA graph nodes");
  std::vector<cudaGraphNode_t> nodes(n);
  if (cudaGraphGetNodes(g, nodes.data(), &n) != cudaSuccess)
    return iree_make_status(IREE_STATUS_INTERNAL, "cannot enumerate CUDA graph nodes");
  for (auto node : nodes) {
    cudaGraphNodeType type;
    if (cudaGraphNodeGetType(node, &type) != cudaSuccess)
      return iree_make_status(IREE_STATUS_INTERNAL, "cannot inspect CUDA graph node");
    switch (type) {
      case cudaGraphNodeTypeKernel: ++stats.kernels; break;
      case cudaGraphNodeTypeMemcpy: ++stats.copies; break;
      case cudaGraphNodeTypeMemAlloc: ++stats.allocations; break;
      case cudaGraphNodeTypeMemFree: ++stats.frees; break;
      case cudaGraphNodeTypeHost: ++stats.host_calls; break;
      case cudaGraphNodeTypeGraph: {
        cudaGraph_t child = nullptr;
        if (cudaGraphChildGraphNodeGetGraph(node, &child) != cudaSuccess)
          return iree_make_status(IREE_STATUS_INTERNAL, "cannot inspect child CUDA graph");
        IREE_RETURN_IF_ERROR(InspectGraph(reinterpret_cast<CUgraph>(child), &stats));
        break;
      }
      default: break;
    }
  }
  return iree_ok_status();
}

static const char kUsage[] =
    "Laser-VLA pure C++ .vmfb + .irpa + ExecutionPlan runner.\n"
    "\n"
    "Examples:\n"
    "  laser-vla-run --verify_runtime_selftest --json_out=selftest.json\n"
    "  laser-vla-run --device=cuda://0 --module=model.vmfb \\\n"
    "    --parameters=model=model.irpa --plan_json=plan.json \\\n"
    "    --function=main --input=1x3x224x224xbf16=@img.bin \\\n"
    "    --warmup=10 --iters=50 --json_out=bench.json\n";

struct SchedulerHookTelemetry {
  uint64_t admission_checks = 0;
  uint64_t session_swaps = 0;
  uint64_t telemetry_slices = 0;
  bool force_reject_admission = false;
};

int OnAdmissionCheck(void* user_data, size_t requested_bytes,
                     size_t budget_bytes) {
  auto* tel = static_cast<SchedulerHookTelemetry*>(user_data);
  if (tel) {
    ++tel->admission_checks;
    if (tel->force_reject_admission) return 0;
  }
  return (requested_bytes <= budget_bytes) ? 1 : 0;
}

void OnSessionSwap(void* user_data, int /*new_bank*/) {
  auto* tel = static_cast<SchedulerHookTelemetry*>(user_data);
  if (tel) ++tel->session_swaps;
}

void OnTelemetrySlice(void* user_data, const LaserResourceSliceC* /*slice*/) {
  auto* tel = static_cast<SchedulerHookTelemetry*>(user_data);
  if (tel) ++tel->telemetry_slices;
}

struct PlanArenaConfig {
  size_t constant_bytes = 0;
  size_t transient_bytes = 0;
  size_t shared_bytes = 0;
  size_t session_bytes = 0;
  size_t vram_budget_bytes = 0;
  bool loaded = false;
};

void TryLookupSize(iree_string_view_t obj, iree_string_view_t key,
                   size_t* out) {
  int64_t v = 0;
  iree_status_t st = iree_json_try_lookup_int64(obj, key, -1, &v);
  if (iree_status_is_ok(st) && v >= 0) {
    *out = static_cast<size_t>(v);
  } else if (!iree_status_is_ok(st)) {
    iree_status_ignore(st);
  }
}

void ParseExecutionPlanJson(const char* path, PlanArenaConfig* out_cfg) {
  if (!path || !path[0]) return;
  std::ifstream ifs(path);
  if (!ifs.is_open()) return;
  std::stringstream ss;
  ss << ifs.rdbuf();
  const std::string text = ss.str();
  const iree_string_view_t root =
      iree_make_string_view(text.data(), text.size());

  TryLookupSize(root, IREE_SV("vram_budget_bytes"),
                &out_cfg->vram_budget_bytes);

  iree_string_view_t arenas_obj = iree_string_view_empty();
  iree_status_t st =
      iree_json_try_lookup_object_value(root, IREE_SV("arenas"), &arenas_obj);
  if (iree_status_is_ok(st) && !iree_string_view_is_empty(arenas_obj)) {
    TryLookupSize(arenas_obj, IREE_SV("constant_bytes"),
                  &out_cfg->constant_bytes);
    TryLookupSize(arenas_obj, IREE_SV("constant_bank_bytes"),
                  &out_cfg->constant_bytes);
    TryLookupSize(arenas_obj, IREE_SV("ConstantBank"),
                  &out_cfg->constant_bytes);
    TryLookupSize(arenas_obj, IREE_SV("transient_bytes"),
                  &out_cfg->transient_bytes);
    TryLookupSize(arenas_obj, IREE_SV("transient_arena_bytes"),
                  &out_cfg->transient_bytes);
    TryLookupSize(arenas_obj, IREE_SV("TransientArena"),
                  &out_cfg->transient_bytes);
    TryLookupSize(arenas_obj, IREE_SV("shared_bytes"), &out_cfg->shared_bytes);
    TryLookupSize(arenas_obj, IREE_SV("multi_reader_slot_bytes"),
                  &out_cfg->shared_bytes);
    TryLookupSize(arenas_obj, IREE_SV("MultiReaderSlot"),
                  &out_cfg->shared_bytes);
    TryLookupSize(arenas_obj, IREE_SV("session_bytes"),
                  &out_cfg->session_bytes);
    TryLookupSize(arenas_obj, IREE_SV("session_arena_bytes"),
                  &out_cfg->session_bytes);
    TryLookupSize(arenas_obj, IREE_SV("SessionArena"), &out_cfg->session_bytes);
    TryLookupSize(arenas_obj, IREE_SV("vram_budget_bytes"),
                  &out_cfg->vram_budget_bytes);
  } else if (!iree_status_is_ok(st)) {
    iree_status_ignore(st);
  }
  out_cfg->loaded = true;
}

double Percentile(std::vector<double> values, double p) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const double rank = (p / 100.0) * static_cast<double>(values.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(rank));
  const size_t hi = std::min(lo + 1, values.size() - 1);
  const double frac = rank - static_cast<double>(lo);
  return values[lo] * (1.0 - frac) + values[hi] * frac;
}

std::string EscapeJsonString(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '\\' || c == '"') {
      out.push_back('\\');
      out.push_back(c);
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else {
      out.push_back(c);
    }
  }
  return out;
}

void SleepUntilMonotonicNs(int64_t target_ns) {
  struct timespec ts {};
  ts.tv_sec = static_cast<time_t>(target_ns / 1000000000LL);
  ts.tv_nsec = static_cast<long>(target_ns % 1000000000LL);
  while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) ==
         EINTR) {
  }
}

int64_t NowMonotonicNs() {
  struct timespec ts {};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<int64_t>(ts.tv_sec) * 1000000000LL +
         static_cast<int64_t>(ts.tv_nsec);
}

bool QueryCudaVramMib(double* out_used_mib, double* out_total_mib) {
  size_t free_b = 0;
  size_t total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (out_used_mib) {
    *out_used_mib =
        static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
  }
  if (out_total_mib) {
    *out_total_mib = static_cast<double>(total_b) / (1024.0 * 1024.0);
  }
  return true;
}

struct DepCheckState {
  bool uses_laser_hal = false;
  bool uses_hal = false;
};

iree_status_t DepCheckCallback(void* user_data,
                               const iree_vm_module_dependency_t* dep) {
  auto* st = static_cast<DepCheckState*>(user_data);
  if (iree_string_view_equal(dep->name, IREE_SV("laser_hal"))) {
    st->uses_laser_hal = true;
  } else if (iree_string_view_equal(dep->name, IREE_SV("hal"))) {
    st->uses_hal = true;
  }
  return iree_ok_status();
}

int RunSelfTest() {
  bool ok = true;
  auto expect = [&](bool cond, const char* msg) {
    if (!cond) {
      fprintf(stderr, "SELFTEST FAIL: %s\n", msg);
      ok = false;
    }
  };

  int device_count = 0;
  const cudaError_t dev_err = cudaGetDeviceCount(&device_count);
  const bool has_cuda = (dev_err == cudaSuccess && device_count > 0);
  if (dev_err != cudaSuccess) cudaGetLastError();
  expect(has_cuda, "CUDA GPU required for runtime selftest");

  bool budget_ok = false;
  bool guard_ok = false;
  bool hook_ok = false;
  bool ring_ok = false;
  bool bus_ok = false;
  bool hal_4ch_ok = false;
  bool cuda_graph_ok = false;
  bool prov_ok = false;
  size_t prov_count = 0;
  size_t prov_verified = 0;
  uint64_t steady_allocs = 0;

  // 1. BudgetBroker + StaticArenas + SteadyStateAllocGuard +
  // ExternalSchedulerHook
  if (has_cuda) {
    expect(laser_budget_validate(1024, 2048) == LASER_STATUS_OK,
           "budget validate accept");
    expect(laser_budget_validate(4096, 2048) == LASER_STATUS_CAPACITY_ERROR,
           "budget validate reject");
    budget_ok = ok;

    laser_static_arenas_handle_t arenas = nullptr;
    expect(laser_static_arenas_create(FLAG_cuda_device_id, &arenas) ==
               LASER_STATUS_OK,
           "static_arenas_create");
    if (arenas) {
      SchedulerHookTelemetry tel{};
      LaserExternalSchedulerHookC hook{};
      hook.user_data = &tel;
      hook.on_admission_check = OnAdmissionCheck;
      hook.on_session_swap = OnSessionSwap;
      hook.on_telemetry_slice = OnTelemetrySlice;
      laser_static_arenas_set_scheduler_hook(arenas, &hook);

      tel.force_reject_admission = true;
      expect(laser_static_arenas_allocate(arenas, 4096, 4096, 4096, 4096,
                                          65536) == LASER_STATUS_CAPACITY_ERROR,
             "hook admission rejection");
      tel.force_reject_admission = false;

      expect(laser_static_arenas_allocate(arenas, 4096, 8192, 4096, 4096,
                                          65536) == LASER_STATUS_OK,
             "static_arenas_allocate");
      uint64_t bank0 = 0;
      uint64_t bank1 = 0;
      laser_static_arenas_base_ptr(arenas, 3, &bank0);
      laser_static_arenas_swap_session(arenas);
      laser_static_arenas_base_ptr(arenas, 3, &bank1);
      expect(bank0 != 0 && bank1 != 0 && bank0 != bank1,
             "double-buffered SessionArena bank swap");
      LaserResourceSliceC slice{"compute", "des_simulated", 0.0, 1.0, 1.0f,
                                500.0f};
      laser_scheduler_hook_emit_slice(&hook, &slice);
      hook_ok = (tel.admission_checks >= 2 && tel.session_swaps == 1 &&
                 tel.telemetry_slices == 1);
      expect(hook_ok, "ExternalSchedulerHook callbacks");

      laser_static_arenas_set_steady_state_guard(arenas, 1);
      steady_allocs = laser_static_arenas_steady_state_malloc_count(arenas);
      expect(steady_allocs == 0, "steady_state_malloc_count starts at 0");
      const int viol_rc = laser_static_arenas_record_alloc_violation(arenas, 64);
      expect(viol_rc == LASER_STATUS_STEADY_STATE_ALLOC_VIOLATION,
             "SteadyStateAllocGuard traps alloc violation");
      expect(laser_static_arenas_steady_state_malloc_count(arenas) == 1,
             "SteadyStateAllocGuard increments count");
      laser_static_arenas_set_steady_state_guard(arenas, 0);
      guard_ok = (steady_allocs == 0 &&
                  viol_rc == LASER_STATUS_STEADY_STATE_ALLOC_VIOLATION);

      laser_static_arenas_destroy(arenas);
    }

    // 2. MirroredRingBuffer O(1) rollback + wraparound MultiSegmentRing
    laser_mirrored_ring_handle_t ring = nullptr;
    expect(laser_mirrored_ring_create(4, 16, 0, &ring) == LASER_STATUS_OK,
           "mirrored_ring_create");
    if (ring) {
      std::vector<uint8_t> init_data(3 * 16, 0x11);
      std::vector<uint8_t> bad_data(2 * 16, 0xEE);
      std::vector<uint8_t> wrap_data(3 * 16, 0x22);
      expect(laser_mirrored_ring_stage_write(
                 ring, reinterpret_cast<uint64_t>(init_data.data()), 3, 0) ==
                 LASER_STATUS_OK,
             "ring stage initial");
      expect(laser_mirrored_ring_commit(ring, 1) == LASER_STATUS_OK,
             "ring commit 1");
      uint64_t step0 = 0, total0 = 0;
      size_t head0 = 0, tail0 = 0, valid0 = 0;
      laser_mirrored_ring_meta(ring, &step0, &head0, &tail0, &valid0, &total0);

      expect(laser_mirrored_ring_stage_write(
                 ring, reinterpret_cast<uint64_t>(bad_data.data()), 2, 0) ==
                 LASER_STATUS_OK,
             "ring stage rollback candidate");
      expect(laser_mirrored_ring_rollback(ring) == LASER_STATUS_OK,
             "ring rollback");
      uint64_t step1 = 0, total1 = 0;
      size_t head1 = 0, tail1 = 0, valid1 = 0;
      laser_mirrored_ring_meta(ring, &step1, &head1, &tail1, &valid1, &total1);
      expect(step0 == step1 && head0 == head1 && tail0 == tail1 &&
                 valid0 == valid1 && total0 == total1,
             "MirroredRingBuffer O(1) rollback preserves meta");

      expect(laser_mirrored_ring_stage_write(
                 ring, reinterpret_cast<uint64_t>(wrap_data.data()), 3, 0) ==
                 LASER_STATUS_OK,
             "ring stage wrap");
      expect(laser_mirrored_ring_commit(ring, 2) == LASER_STATUS_OK,
             "ring commit wrap");
      RingSegmentDesc segs[4]{};
      size_t seg_count = 0;
      laser_mirrored_ring_segments(ring, segs, 4, &seg_count);
      uint64_t contig = 0;
      laser_mirrored_ring_contiguous_ptr(ring, &contig);
      ring_ok = (seg_count == 2 && contig != 0 && step0 == step1 &&
                 tail0 == tail1 && total0 == total1);
      expect(ring_ok, "MultiSegmentRing split after wrap");
      laser_mirrored_ring_destroy(ring);
    }

    // 3. ZeroCopyChannel FIFO backpressure + StaleSeqError + latest mode
    laser_zero_copy_channel_handle_t fifo = nullptr;
    expect(laser_zero_copy_channel_create(2, 64, /*latest_mode=*/0,
                                          /*use_device_mem=*/0,
                                          &fifo) == LASER_STATUS_OK,
           "zero_copy_channel fifo create");
    if (fifo) {
      BusEnvelopeC env{};
      uint64_t ptr = 0;
      expect(laser_zero_copy_channel_acquire_write(fifo, 1, &env, &ptr) ==
                 LASER_STATUS_OK,
             "fifo write 1");
      expect(laser_zero_copy_channel_publish(fifo, env.slot_idx, 1, 16) ==
                 LASER_STATUS_OK,
             "fifo publish 1");
      expect(laser_zero_copy_channel_acquire_write(fifo, 2, &env, &ptr) ==
                 LASER_STATUS_OK,
             "fifo write 2");
      expect(laser_zero_copy_channel_publish(fifo, env.slot_idx, 2, 16) ==
                 LASER_STATUS_OK,
             "fifo publish 2");
      const int bp_rc =
          laser_zero_copy_channel_acquire_write(fifo, 3, &env, &ptr);
      expect(bp_rc == LASER_STATUS_BACKPRESSURE_ERROR,
             "ZeroCopyChannel FIFO triggers BusBackpressureError");
      const int stale_w_rc =
          laser_zero_copy_channel_acquire_write(fifo, 1, &env, &ptr);
      expect(stale_w_rc == LASER_STATUS_STALE_SEQ_ERROR,
             "ZeroCopyChannel write triggers StaleSeqError");
      const int stale_r_rc =
          laser_zero_copy_channel_acquire_read(fifo, 10, &env, &ptr);
      expect(stale_r_rc == LASER_STATUS_STALE_SEQ_ERROR,
             "ZeroCopyChannel read triggers StaleSeqError");
      expect(laser_zero_copy_channel_acquire_read(fifo, 1, &env, &ptr) ==
                 LASER_STATUS_OK,
             "fifo read 1");
      laser_zero_copy_channel_release_read(fifo, env.slot_idx);
      bus_ok = (bp_rc == LASER_STATUS_BACKPRESSURE_ERROR &&
                stale_w_rc == LASER_STATUS_STALE_SEQ_ERROR &&
                stale_r_rc == LASER_STATUS_STALE_SEQ_ERROR);
      laser_zero_copy_channel_destroy(fifo);
    }

    laser_zero_copy_channel_handle_t latest = nullptr;
    expect(laser_zero_copy_channel_create(2, 64, /*latest_mode=*/1,
                                          /*use_device_mem=*/0,
                                          &latest) == LASER_STATUS_OK,
           "zero_copy_channel latest create");
    if (latest) {
      BusEnvelopeC env{};
      uint64_t ptr = 0;
      for (uint64_t s = 1; s <= 4; ++s) {
        expect(laser_zero_copy_channel_acquire_write(latest, s, &env, &ptr) ==
                   LASER_STATUS_OK,
               "latest write");
        expect(laser_zero_copy_channel_publish(latest, env.slot_idx, s, 8) ==
                   LASER_STATUS_OK,
               "latest publish");
      }
      expect(laser_zero_copy_channel_acquire_read(latest, 4, &env, &ptr) ==
                     LASER_STATUS_OK &&
                 env.seq_id == 4,
             "latest mode reads newest seq");
      laser_zero_copy_channel_release_read(latest, env.slot_idx);
      laser_zero_copy_channel_destroy(latest);
    }

    // 4. 4-channel HalRuntime async overlap + L2 prefetch
    laser_hal_runtime_handle_t rt = nullptr;
    expect(laser_hal_runtime_create(FLAG_cuda_device_id, &rt) ==
               LASER_STATUS_OK,
           "hal_runtime_create");
    if (rt) {
      uint64_t streams[4]{};
      bool distinct = true;
      for (int c = 0; c < 4; ++c) {
        expect(laser_hal_runtime_stream(rt, c, &streams[c]) == LASER_STATUS_OK,
               "hal_runtime_stream");
        for (int j = 0; j < c; ++j) {
          if (streams[c] == streams[j]) distinct = false;
        }
      }
      expect(distinct, "4 HAL channel streams are distinct");
      expect(laser_hal_runtime_record_event(rt, 0, 1) == LASER_STATUS_OK &&
                 laser_hal_runtime_wait_event(rt, 1, 1) == LASER_STATUS_OK &&
                 laser_hal_runtime_record_event(rt, 1, 2) == LASER_STATUS_OK &&
                 laser_hal_runtime_wait_event(rt, 2, 2) == LASER_STATUS_OK &&
                 laser_hal_runtime_record_event(rt, 2, 3) == LASER_STATUS_OK &&
                 laser_hal_runtime_wait_event(rt, 3, 3) == LASER_STATUS_OK &&
                 laser_hal_runtime_sync_all(rt) == LASER_STATUS_OK,
             "4-channel event chain sync");
      hal_4ch_ok = distinct;

      // 4b. CUDA Graph capture safety check for laser_hal_dispatch_sm120
      void* d_img = nullptr;
      void* d_out = nullptr;
      if (cudaMalloc(&d_img, 16 * 16 * 3) == cudaSuccess &&
          cudaMalloc(&d_out, 16 * 16 * 3 * 2) == cudaSuccess) {
        cudaStream_t cap_stream =
            reinterpret_cast<cudaStream_t>(streams[2]);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        LaserKernelShapeMetaC img_meta{};
        laser_kernel_shape_meta_init(&img_meta);
        img_meta.batch = 1;
        img_meta.in_h = 16;
        img_meta.in_w = 16;
        img_meta.out_h = 16;
        img_meta.out_w = 16;
        img_meta.patch_size = 16;
        img_meta.out_dtype = LASER_DTYPE_BF16;
        const uint64_t in_arr[1] = {reinterpret_cast<uint64_t>(d_img)};
        const uint64_t out_arr[1] = {reinterpret_cast<uint64_t>(d_out)};
        if (cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeRelaxed) ==
            cudaSuccess) {
          const int disp_rc = laser_hal_dispatch_sm120(
              "laser_uint8_image_pack_sm120", in_arr, 1, out_arr, 1, &img_meta,
              streams[2]);
          if (cudaStreamEndCapture(cap_stream, &graph) == cudaSuccess &&
              disp_rc == LASER_STATUS_OK && graph != nullptr &&
              cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0) ==
                  cudaSuccess) {
            if (cudaGraphLaunch(graph_exec, cap_stream) == cudaSuccess &&
                cudaStreamSynchronize(cap_stream) == cudaSuccess) {
              cuda_graph_ok = true;
            }
          }
          if (graph_exec) cudaGraphExecDestroy(graph_exec);
          if (graph) cudaGraphDestroy(graph);
        }
      } else {
        cudaGetLastError();
      }
      if (d_img) cudaFree(d_img);
      if (d_out) cudaFree(d_out);
      expect(cuda_graph_ok, "CUDA Graph capture-safe SM120 dispatch");

      laser_hal_runtime_destroy(rt);
    }

    // 5. Kernel provenance & attribution header verification
    KernelProvenanceC provs[64]{};
    expect(laser_hal_list_provenance(provs, 64, &prov_count) == LASER_STATUS_OK,
           "list_provenance");
    for (size_t i = 0; i < std::min<size_t>(prov_count, 64); ++i) {
      if (provs[i].attribution_header_verified) ++prov_verified;
    }
    prov_ok = (prov_count >= 10 && prov_verified == prov_count);
    expect(prov_ok, "all provenance entries have verified attribution headers");
  }

  if (FLAG_json_out && FLAG_json_out[0]) {
    std::ofstream ofs(FLAG_json_out);
    ofs << "{\n"
        << "  \"mode\": \"runtime_selftest\",\n"
        << "  \"status\": \"" << (ok ? "PASS" : "FAIL") << "\",\n"
        << "  \"has_cuda\": " << (has_cuda ? "true" : "false") << ",\n"
        << "  \"budget_ok\": " << (budget_ok ? "true" : "false") << ",\n"
        << "  \"steady_state_guard_ok\": " << (guard_ok ? "true" : "false")
        << ",\n"
        << "  \"scheduler_hook_ok\": " << (hook_ok ? "true" : "false") << ",\n"
        << "  \"mirrored_ring_ok\": " << (ring_ok ? "true" : "false") << ",\n"
        << "  \"zero_copy_bus_ok\": " << (bus_ok ? "true" : "false") << ",\n"
        << "  \"hal_4ch_ok\": " << (hal_4ch_ok ? "true" : "false") << ",\n"
        << "  \"cuda_graph_ok\": " << (cuda_graph_ok ? "true" : "false") << ",\n"
        << "  \"provenance_count\": " << prov_count << ",\n"
        << "  \"provenance_verified\": " << prov_verified << ",\n"
        << "  \"provenance_ok\": " << (prov_ok ? "true" : "false") << "\n"
        << "}\n";
  }

  if (!FLAG_quiet) {
    printf(
        "laser-vla-run selftest: %s (budget=%d guard=%d hook=%d ring=%d "
        "bus=%d hal4ch=%d prov=%zu/%zu)\n",
        ok ? "PASS" : "FAIL", budget_ok, guard_ok, hook_ok, ring_ok, bus_ok,
        hal_4ch_ok, prov_verified, prov_count);
  }
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

iree_status_t RunModule(iree_allocator_t host_allocator, int* out_exit_code) {
  *out_exit_code = EXIT_SUCCESS;
  const int64_t cold_start_begin_ns = NowMonotonicNs();

  iree_vm_instance_t* instance = nullptr;
  IREE_RETURN_IF_ERROR(iree_tooling_create_instance(host_allocator, &instance));

  PlanArenaConfig plan_cfg{};
  ParseExecutionPlanJson(FLAG_plan_json, &plan_cfg);
  if (FLAG_arena_constant_bytes > 0) {
    plan_cfg.constant_bytes = static_cast<size_t>(FLAG_arena_constant_bytes);
  } else if (!FLAG_arena_alloc_constant_bank) {
    // IREE's parameter provider already allocates .irpa weights on device.
    plan_cfg.constant_bytes = 0;
  }
  if (FLAG_arena_transient_bytes > 0) {
    plan_cfg.transient_bytes = static_cast<size_t>(FLAG_arena_transient_bytes);
  }
  if (FLAG_arena_shared_bytes > 0) {
    plan_cfg.shared_bytes = static_cast<size_t>(FLAG_arena_shared_bytes);
  }
  if (FLAG_arena_session_bytes > 0) {
    plan_cfg.session_bytes = static_cast<size_t>(FLAG_arena_session_bytes);
  }
  if (FLAG_vram_budget_bytes > 0) {
    plan_cfg.vram_budget_bytes = static_cast<size_t>(FLAG_vram_budget_bytes);
  }

  // Load user modules from --module= flags.
  iree_tooling_module_list_t user_modules;
  iree_tooling_module_list_initialize(&user_modules);
  iree_status_t status = iree_tooling_load_modules_from_flags(
      instance, host_allocator, &user_modules);

  iree_vm_module_t* main_module =
      iree_tooling_module_list_back(&user_modules);
  if (iree_status_is_ok(status) && !main_module) {
    status = iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "no .vmfb specified; pass --module=model.vmfb or "
        "--verify_runtime_selftest");
  }

  DepCheckState deps{};
  if (iree_status_is_ok(status)) {
    status = iree_vm_module_enumerate_dependencies(main_module,
                                                   DepCheckCallback, &deps);
  }

  // Prepare shared laser_hal binding BEFORE resolving dependencies so the
  // native module satisfies `vm.import @laser_hal.*` directly inside the VM
  // context while receiving runner-owned HalRuntime and StaticArenas handles.
  SchedulerHookTelemetry sched_tel{};
  LaserExternalSchedulerHookC sched_hook{};
  sched_hook.user_data = &sched_tel;
  sched_hook.on_admission_check = OnAdmissionCheck;
  sched_hook.on_session_swap = OnSessionSwap;
  sched_hook.on_telemetry_slice = OnTelemetrySlice;

  iree_laser_hal_binding_t binding{};
  iree_laser_hal_binding_initialize(&binding);
  binding.device_id = FLAG_cuda_device_id;
  binding.scheduler_hook = &sched_hook;
  if (FLAG_plan_json && FLAG_plan_json[0]) {
    binding.plan_json_path = FLAG_plan_json;
  }

  iree_vm_module_t* laser_hal_module = nullptr;
  iree_tooling_module_list_t resolved_modules;
  iree_tooling_module_list_initialize(&resolved_modules);
  if (iree_status_is_ok(status)) {
    status = iree_laser_hal_module_create(instance, &binding, host_allocator,
                                          &laser_hal_module);
  }
  if (iree_status_is_ok(status)) {
    // Register laser_hal first: it has zero imports and satisfies any
    // bytecode module importing @laser_hal.* while remaining harmless for
    // stock IREE .vmfb modules.
    status = iree_tooling_module_list_push_back(&resolved_modules,
                                                laser_hal_module);
  }
  iree_vm_module_release(laser_hal_module);

  iree_hal_device_list_t* device_list = nullptr;
  iree_hal_allocator_t* device_allocator = nullptr;
  if (iree_status_is_ok(status)) {
    status = iree_tooling_resolve_modules(
        instance, user_modules.count, user_modules.values,
        IREE_SV("cuda"), host_allocator, &resolved_modules, &device_list,
        &device_allocator, /*out_replay_recorder=*/nullptr);
  }

  iree_hal_device_t* device =
      device_list ? iree_hal_device_list_at(device_list, 0) : nullptr;
  const bool has_cuda_device =
      (device != nullptr && iree_hal_cuda_device_context(device) != nullptr);

  laser_hal_runtime_handle_t hal_rt = nullptr;
  laser_static_arenas_handle_t arenas = nullptr;
  double total_vram_mib = 0.0;
  double peak_vram_mib = 0.0;
  if (iree_status_is_ok(status) && has_cuda_device) {
    int rc = laser_hal_runtime_create(FLAG_cuda_device_id, &hal_rt);
    if (rc != LASER_STATUS_OK) {
      status = iree_make_status(IREE_STATUS_INTERNAL,
                                "laser_hal_runtime_create failed: %s",
                                laser_hal_last_error());
    }
    if (iree_status_is_ok(status)) {
      rc = laser_static_arenas_create(FLAG_cuda_device_id, &arenas);
      if (rc != LASER_STATUS_OK) {
        status = iree_make_status(IREE_STATUS_INTERNAL,
                                  "laser_static_arenas_create failed: %s",
                                  laser_hal_last_error());
      }
    }
    if (iree_status_is_ok(status)) {
      laser_static_arenas_set_scheduler_hook(arenas, &sched_hook);
      size_t budget = plan_cfg.vram_budget_bytes;
      double used_mib = 0.0;
      if (QueryCudaVramMib(&used_mib, &total_vram_mib)) {
        peak_vram_mib = std::max(peak_vram_mib, used_mib);
        if (budget == 0) {
          budget = static_cast<size_t>(total_vram_mib * 1024.0 * 1024.0);
        }
      }
      const size_t total_req =
          plan_cfg.constant_bytes + plan_cfg.transient_bytes +
          plan_cfg.shared_bytes + (plan_cfg.session_bytes * 2);
      if (total_req > 0) {
        rc = laser_static_arenas_allocate(
            arenas, plan_cfg.constant_bytes, plan_cfg.transient_bytes,
            plan_cfg.shared_bytes, plan_cfg.session_bytes, budget);
        if (rc != LASER_STATUS_OK) {
          status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                    "laser_static_arenas_allocate failed: %s",
                                    laser_hal_last_error());
        }
      }
    }
    binding.runtime = hal_rt;
    binding.arenas = arenas;
  }

  iree_vm_context_t* context = nullptr;
  if (iree_status_is_ok(status)) {
    status = iree_vm_context_create_with_modules(
        instance, IREE_VM_CONTEXT_FLAG_NONE, resolved_modules.count,
        resolved_modules.values, host_allocator, &context);
  }
  iree_tooling_module_list_reset(&resolved_modules);

  iree_vm_function_t function = {0};
  if (iree_status_is_ok(status)) {
    if (strlen(FLAG_function) == 0) {
      status =
          iree_tooling_find_single_exported_function(main_module, &function);
    } else {
      status = iree_vm_module_lookup_function_by_name(
          main_module, IREE_VM_FUNCTION_LINKAGE_EXPORT,
          iree_make_cstring_view(FLAG_function), &function);
    }
  }
  iree_tooling_module_list_reset(&user_modules);

  iree_string_view_t arguments_cconv = iree_string_view_empty();
  iree_string_view_t results_cconv = iree_string_view_empty();
  if (iree_status_is_ok(status)) {
    iree_vm_function_signature_t sig = iree_vm_function_signature(&function);
    status = iree_vm_function_call_get_cconv_fragments(&sig, &arguments_cconv,
                                                       &results_cconv);
  }

  iree_vm_list_t* inputs = nullptr;
  if (iree_status_is_ok(status)) {
    status = iree_tooling_parse_variants(arguments_cconv, FLAG_input_list(),
                                         device, device_allocator,
                                         host_allocator, &inputs);
  }

  iree_vm_list_t* outputs = nullptr;
  if (iree_status_is_ok(status)) {
    status = iree_vm_list_create(iree_vm_make_undefined_type_def(), 16,
                                 host_allocator, &outputs);
  }

  const double cold_start_ms =
      static_cast<double>(NowMonotonicNs() - cold_start_begin_ns) / 1e6;

  auto run_once = [&](bool keep_outputs) -> iree_status_t {
    iree_vm_list_t* call_inputs = nullptr;
    iree_status_t s = iree_vm_list_create(
        iree_vm_make_undefined_type_def(),
        iree_vm_list_size(inputs) + 2, host_allocator, &call_inputs);
    for (iree_host_size_t i = 0;
         iree_status_is_ok(s) && i < iree_vm_list_size(inputs); ++i) {
      iree_vm_variant_t v = iree_vm_variant_empty();
      s = iree_vm_list_get_variant_assign(inputs, i, &v);
      if (iree_status_is_ok(s)) {
        s = iree_vm_list_push_variant_retain(call_inputs, &v);
      }
    }
    iree_hal_fence_t* finish_fence = nullptr;
    if (iree_status_is_ok(s)) {
      s = iree_tooling_append_async_fences(call_inputs, function, device,
                                           /*wait_fence=*/nullptr,
                                           &finish_fence);
    }
    if (iree_status_is_ok(s)) {
      iree_vm_list_clear(outputs);
      s = iree_vm_invoke(context, function, IREE_VM_INVOCATION_FLAG_NONE,
                         /*policy=*/nullptr, call_inputs, outputs,
                         host_allocator);
    }
    const bool capturing_now =
        has_cuda_device && iree_hal_cuda_device_is_capturing(device);
    if (iree_status_is_ok(s) && FLAG_sync_after_iter && !capturing_now) {
      if (finish_fence) {
        s = iree_hal_fence_wait(finish_fence, iree_infinite_timeout(),
                                IREE_ASYNC_WAIT_FLAG_NONE);
      }
      if (iree_status_is_ok(s) && hal_rt) {
        const int rc = laser_hal_runtime_sync_all(hal_rt);
        if (rc != LASER_STATUS_OK) {
          s = iree_make_status(IREE_STATUS_INTERNAL,
                               "laser_hal_runtime_sync_all failed: %s",
                               laser_hal_last_error());
        }
      }
    }
    iree_hal_fence_release(finish_fence);
    iree_vm_list_release(call_inputs);
    if (!keep_outputs && iree_status_is_ok(s)) {
      iree_vm_list_clear(outputs);
    }
    return s;
  };

  // Optional ZeroCopyChannel framing check before steady-state loop.
  if (iree_status_is_ok(status) && FLAG_enable_zero_copy_bus_check) {
    laser_zero_copy_channel_handle_t ch = nullptr;
    int rc = laser_zero_copy_channel_create(4, 256, 1, 0, &ch);
    if (rc == LASER_STATUS_OK) {
      BusEnvelopeC env{};
      uint64_t ptr = 0;
      rc = laser_zero_copy_channel_acquire_write(ch, 1, &env, &ptr);
      if (rc == LASER_STATUS_OK) {
        rc = laser_zero_copy_channel_publish(ch, env.slot_idx, 1, 16);
      }
      if (rc == LASER_STATUS_OK) {
        rc = laser_zero_copy_channel_acquire_read(ch, 1, &env, &ptr);
        if (rc == LASER_STATUS_OK) {
          laser_zero_copy_channel_release_read(ch, env.slot_idx);
        }
      }
      laser_zero_copy_channel_destroy(ch);
    }
    if (rc != LASER_STATUS_OK) {
      status = iree_make_status(IREE_STATUS_INTERNAL,
                                "ZeroCopyChannel check failed: %s",
                                laser_hal_last_error());
    }
  }

  GraphStats graph_stats;
  ResultSnapshot reference;
  unsigned verified_invocations = 0;
  auto verify_result = [&]() -> iree_status_t {
    ResultSnapshot current;
    IREE_RETURN_IF_ERROR(SnapshotOutputs(device, outputs, &current));
    if (verified_invocations == 0) {
      reference = std::move(current);
    } else if (current != reference) {
      return iree_make_status(IREE_STATUS_DATA_LOSS,
                              "output mismatch at verification invocation %u",
                              verified_invocations + 1);
    }
    ++verified_invocations;
    return iree_ok_status();
  };
  if (iree_status_is_ok(status) && FLAG_verify_bit_exact) {
    if (!has_cuda_device || !FLAG_whole_graph_capture || !FLAG_sync_after_iter ||
        FLAG_warmup < 1 || FLAG_iters < 1) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
          "verification requires synchronous whole-graph timing with positive warmup and iterations");
    }
    for (int i = 0; i < 2 && iree_status_is_ok(status); ++i) {
      status = run_once(/*keep_outputs=*/true);
      if (iree_status_is_ok(status)) status = verify_result();
    }
  }

  // Warmup iterations (plus optional whole-invocation CUDA Graph capture).
  CUgraphExec whole_graph_exec = nullptr;
  uint64_t capture_hal_dispatches = 0;
  uint64_t llvmgpu_ptx_dispatches = 0;
  bool has_exact_dispatch_counts = false;
  if (iree_status_is_ok(status) && FLAG_whole_graph_capture && has_cuda_device &&
      FLAG_warmup > 0) {
    const int32_t pre_capture_warmups = std::max<int32_t>(1, FLAG_warmup - 1);
    for (int32_t i = 0; iree_status_is_ok(status) && i < pre_capture_warmups;
         ++i) {
      status = run_once(/*keep_outputs=*/false);
    }
    if (iree_status_is_ok(status) && hal_rt) {
      laser_hal_runtime_sync_all(hal_rt);
    }
    if (iree_status_is_ok(status)) {
      iree_status_t cap_st = iree_hal_cuda_device_capture_begin(device);
      if (iree_status_is_ok(cap_st)) {
        const uint64_t cap_hal_start = binding.dispatch_count;
        iree_hal_cuda_reset_llvmgpu_dispatch_count();
        laser_hal_reset_kernel_hit_counts();
        cap_st = run_once(/*keep_outputs=*/true);
        iree_status_t end_st =
            iree_hal_cuda_device_capture_end_inspect(
                device, &whole_graph_exec, InspectGraph, &graph_stats);
        iree_status_t launch_st = iree_ok_status();
        if (iree_status_is_ok(cap_st) && iree_status_is_ok(end_st) &&
            whole_graph_exec != nullptr) {
          capture_hal_dispatches = binding.dispatch_count - cap_hal_start;
          llvmgpu_ptx_dispatches = iree_hal_cuda_llvmgpu_dispatch_count();
          has_exact_dispatch_counts = true;
          // Execute the captured graph twice (verifying graphs with pool
          // MemAlloc nodes can re-launch safely) before steady-state timing.
          launch_st = iree_hal_cuda_device_capture_launch(
              device, whole_graph_exec, /*sync_stream=*/true);
          if (iree_status_is_ok(launch_st) && FLAG_verify_bit_exact)
            launch_st = verify_result();
          if (iree_status_is_ok(launch_st)) {
            launch_st = iree_hal_cuda_device_capture_launch(
                device, whole_graph_exec, /*sync_stream=*/true);
          }
          if (iree_status_is_ok(launch_st) && FLAG_verify_bit_exact)
            launch_st = verify_result();
        }
        if (!iree_status_is_ok(cap_st) || !iree_status_is_ok(end_st) ||
            !iree_status_is_ok(launch_st) || whole_graph_exec == nullptr) {
          if (!FLAG_quiet) {
            fprintf(stderr,
                    "laser-vla-run: whole_graph_capture fallback to stream/per-op "
                    "mode\n");
          }
          if (!iree_status_is_ok(cap_st)) iree_status_ignore(cap_st);
          if (!iree_status_is_ok(end_st)) iree_status_ignore(end_st);
          if (!iree_status_is_ok(launch_st)) iree_status_ignore(launch_st);
          if (whole_graph_exec != nullptr) {
            iree_hal_cuda_device_capture_destroy(device, whole_graph_exec);
            whole_graph_exec = nullptr;
          }
          iree_vm_list_clear(outputs);
        }
      } else {
        if (!FLAG_quiet) {
          fprintf(stderr,
                  "laser-vla-run: capture_begin skipped, using stream/per-op "
                  "mode\n");
        }
        iree_status_ignore(cap_st);
      }
    }
  } else {
    for (int32_t i = 0; iree_status_is_ok(status) && i < FLAG_warmup; ++i) {
      status = run_once(/*keep_outputs=*/false);
    }
    if (iree_status_is_ok(status) && hal_rt) {
      laser_hal_runtime_sync_all(hal_rt);
    }
  }

  if (iree_status_is_ok(status) && FLAG_verify_bit_exact &&
      (!whole_graph_exec || verified_invocations != 4 || !graph_stats.kernels)) {
    status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
        "graph capture or output verification failed (verified %u invocations)",
        verified_invocations);
  }
  // Steady-state measurement with SteadyStateAllocGuard engaged.
  uint64_t steady_state_malloc_count = 0;
  std::vector<double> latencies_ms;
  std::vector<double> wake_jitter_us;
  const int32_t iters = std::max<int32_t>(1, FLAG_iters);
  latencies_ms.reserve(static_cast<size_t>(iters));
  if (FLAG_periodic_tick_ms > 0.0) {
    wake_jitter_us.reserve(static_cast<size_t>(iters));
  }

  if (iree_status_is_ok(status) && arenas) {
    laser_static_arenas_set_steady_state_guard(arenas, 1);
  }

  const int64_t tick_period_ns =
      (FLAG_periodic_tick_ms > 0.0)
          ? static_cast<int64_t>(FLAG_periodic_tick_ms * 1e6)
          : 0;
  int64_t next_tick_ns = NowMonotonicNs();

  const bool measure_loop_dispatches =
      has_cuda_device && whole_graph_exec == nullptr;
  const uint64_t loop_hal_start = binding.dispatch_count;
  if (measure_loop_dispatches) {
    iree_hal_cuda_reset_llvmgpu_dispatch_count();
    laser_hal_reset_kernel_hit_counts();
  }

  for (int32_t i = 0; iree_status_is_ok(status) && i < iters; ++i) {
    if (tick_period_ns > 0) {
      next_tick_ns += tick_period_ns;
      SleepUntilMonotonicNs(next_tick_ns);
      const int64_t woke_ns = NowMonotonicNs();
      wake_jitter_us.push_back(
          static_cast<double>(std::max<int64_t>(0, woke_ns - next_tick_ns)) /
          1000.0);
    }
    const int64_t t0 = NowMonotonicNs();
    if (whole_graph_exec != nullptr) {
      status = iree_hal_cuda_device_capture_launch(device, whole_graph_exec,
                                                   FLAG_sync_after_iter);
    } else {
      const bool keep_out = (FLAG_print_outputs && i + 1 == iters);
      status = run_once(keep_out);
    }
    const int64_t t1 = NowMonotonicNs();
    latencies_ms.push_back(static_cast<double>(t1 - t0) / 1e6);

    if (has_cuda_device) {
      double used_mib = 0.0;
      if (QueryCudaVramMib(&used_mib, nullptr)) {
        peak_vram_mib = std::max(peak_vram_mib, used_mib);
      }
    }
  }

  if (measure_loop_dispatches) {
    const uint64_t denom = static_cast<uint64_t>(std::max<int32_t>(1, iters));
    capture_hal_dispatches = (binding.dispatch_count - loop_hal_start) / denom;
    // Never truncate a partial fallback to zero when executions differ.
    llvmgpu_ptx_dispatches = (iree_hal_cuda_llvmgpu_dispatch_count() + denom - 1) / denom;
    has_exact_dispatch_counts = true;
  }

  if (arenas) {
    steady_state_malloc_count =
        laser_static_arenas_steady_state_malloc_count(arenas);
    laser_static_arenas_set_steady_state_guard(arenas, 0);
  }

  if (whole_graph_exec) steady_state_malloc_count += graph_stats.allocations;
  if (iree_status_is_ok(status) && FLAG_verify_bit_exact) status = verify_result();
  if (iree_status_is_ok(status) && FLAG_print_outputs) {
    if (device != nullptr) {
      if ((whole_graph_exec != nullptr && !FLAG_sync_after_iter) ||
          whole_graph_exec == nullptr) {
        cudaStreamSynchronize(iree_hal_cuda_device_dispatch_stream(device));
      }
      if (hal_rt != nullptr) {
        laser_hal_runtime_sync_all(hal_rt);
      }
      iree_hal_buffer_params_t target_params;
      std::memset(&target_params, 0, sizeof(target_params));
      target_params.usage =
          IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_MAPPING;
      target_params.access = IREE_HAL_MEMORY_ACCESS_ALL;
      target_params.type = IREE_HAL_MEMORY_TYPE_HOST_LOCAL |
                           IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE;
      target_params.queue_affinity = IREE_HAL_QUEUE_AFFINITY_ANY;
      target_params.min_alignment = 0;
      status = iree_tooling_transfer_variants(
          outputs, device, device_allocator, target_params,
          /*wait_fence=*/nullptr, /*signal_fence=*/nullptr);
    }
    if (iree_status_is_ok(status)) {
      status = iree_tooling_process_results_and_print(
          device, results_cconv, outputs, host_allocator, out_exit_code);
    }
  }

  size_t prov_count = 0;
  laser_hal_list_provenance(nullptr, 0, &prov_count);

  const uint64_t per_iter_laser_dispatches =
      has_exact_dispatch_counts ? capture_hal_dispatches : binding.dispatch_count;
  const uint64_t total_dispatches =
      per_iter_laser_dispatches + llvmgpu_ptx_dispatches;
  // Calibrated directly from artifacts/dispatch_knee_sm120.json (sm_120 RTX 5090):
  // pure CUgraphExec node tax is 0.355 us/node (PDL on) vs 0.652 us/node (PDL off);
  // LLVMGPU fallback breaks PDL chain and adds wave-drain tax (~0.93 us/node).
  const double per_node_us =
      (std::getenv("LASER_CUDA_USE_STREAMS") != nullptr) ? 0.652 : 0.355;
  const double estimated_dispatch_overhead_ms =
      static_cast<double>(per_iter_laser_dispatches) * (per_node_us * 1e-3) +
      static_cast<double>(llvmgpu_ptx_dispatches) * 0.000932;

  if (iree_status_is_ok(status)) {
    const double p50 = Percentile(latencies_ms, 50.0);
    const double p90 = Percentile(latencies_ms, 90.0);
    const double p95 = Percentile(latencies_ms, 95.0);
    const double p99 = Percentile(latencies_ms, 99.0);
    const double min_ms =
        *std::min_element(latencies_ms.begin(), latencies_ms.end());
    const double max_ms =
        *std::max_element(latencies_ms.begin(), latencies_ms.end());
    const double mean_ms =
        std::accumulate(latencies_ms.begin(), latencies_ms.end(), 0.0) /
        static_cast<double>(latencies_ms.size());
    const double p95_jitter_us =
        wake_jitter_us.empty() ? 0.0 : Percentile(wake_jitter_us, 95.0);
    const double max_jitter_us =
        wake_jitter_us.empty()
            ? 0.0
            : *std::max_element(wake_jitter_us.begin(), wake_jitter_us.end());

    if (FLAG_json_out && FLAG_json_out[0]) {
      std::string hit_counts_json = "{}";
      size_t needed = laser_hal_format_kernel_hit_counts_json(nullptr, 0);
      if (needed > 0) {
        std::string buf(needed + 1, '\0');
        laser_hal_format_kernel_hit_counts_json(buf.data(), buf.size());
        hit_counts_json.assign(buf.c_str());
      }
      std::ofstream ofs(FLAG_json_out);
      ofs << "{\n"
          << "  \"status\": \"OK\",\n"
          << "  \"function\": \""
          << EscapeJsonString(FLAG_function ? FLAG_function : "") << "\",\n"
          << "  \"batch_size\": " << FLAG_batch_size << ",\n"
          << "  \"warmup\": " << FLAG_warmup << ",\n"
          << "  \"iters\": " << iters << ",\n"
          << "  \"cold_start_ms\": " << cold_start_ms << ",\n"
          << "  \"p50_ms\": " << p50 << ",\n"
          << "  \"p90_ms\": " << p90 << ",\n"
          << "  \"p95_ms\": " << p95 << ",\n"
          << "  \"p99_ms\": " << p99 << ",\n"
          << "  \"min_ms\": " << min_ms << ",\n"
          << "  \"max_ms\": " << max_ms << ",\n"
          << "  \"mean_ms\": " << mean_ms << ",\n"
          << "  \"periodic_tick_ms\": " << FLAG_periodic_tick_ms << ",\n"
          << "  \"p95_wake_jitter_us\": " << p95_jitter_us << ",\n"
          << "  \"max_wake_jitter_us\": " << max_jitter_us << ",\n"
          << "  \"peak_vram_mib\": " << peak_vram_mib << ",\n"
          << "  \"total_vram_mib\": " << total_vram_mib << ",\n"
          << "  \"steady_state_malloc_count\": " << steady_state_malloc_count
          << ",\n"
          << "  \"uses_laser_hal_module\": "
          << (deps.uses_laser_hal ? "true" : "false") << ",\n"
          << "  \"whole_graph_captured\": "
          << (whole_graph_exec != nullptr ? "true" : "false") << ",\n"
          << "  \"provenance_count\": " << prov_count << ",\n"
          << "  \"total_dispatches\": " << total_dispatches << ",\n"
          << "  \"iree_llvmgpu_ptx_dispatches\": " << llvmgpu_ptx_dispatches
          << ",\n"
          << "  \"estimated_dispatch_overhead_ms\": "
          << estimated_dispatch_overhead_ms << ",\n"
          << "  \"laser_hal_counts\": {\n"
          << "    \"dispatches\": " << binding.dispatch_count << ",\n"
          << "    \"arena_binds\": " << binding.arena_bind_count << ",\n"
          << "    \"prefetches\": " << binding.prefetch_count << ",\n"
          << "    \"event_syncs\": " << binding.event_sync_count << ",\n"
          << "    \"state_ops\": " << binding.state_op_count << "\n"
          << "  },\n"
          << "  \"arena_bytes\": {\n"
          << "    \"constant\": " << plan_cfg.constant_bytes << ",\n"
          << "    \"transient\": " << plan_cfg.transient_bytes << ",\n"
          << "    \"shared\": " << plan_cfg.shared_bytes << ",\n"
          << "    \"session\": " << plan_cfg.session_bytes << "\n"
          << "  },\n"
          << "  \"scheduler_hook\": {\n"
          << "    \"admission_checks\": " << sched_tel.admission_checks
          << ",\n"
          << "    \"session_swaps\": " << sched_tel.session_swaps << ",\n"
          << "    \"telemetry_slices\": " << sched_tel.telemetry_slices
          << "\n"
          << "  },\n"
          << "  \"verified_invocations\": " << verified_invocations << ",\n"
          << "  \"bit_exact_verified\": " << (verified_invocations == 5 ? "true" : "false") << ",\n"
          << "  \"graph_kernel_nodes\": " << graph_stats.kernels << ",\n"
          << "  \"graph_copy_nodes\": " << graph_stats.copies << ",\n"
          << "  \"graph_alloc_nodes\": " << graph_stats.allocations << ",\n"
          << "  \"graph_free_nodes\": " << graph_stats.frees << ",\n"
          << "  \"graph_host_nodes\": " << graph_stats.host_calls << ",\n"
          << "  \"samples_ms\": [";
      for (size_t i = 0; i < latencies_ms.size(); ++i)
        ofs << (i ? "," : "") << latencies_ms[i];
      ofs << "],\n"
          << "  \"kernel_hit_counts\": " << hit_counts_json << "\n"
          << "}\n";
    }

    if (!FLAG_quiet) {
      printf(
          "laser-vla-run: B=%lld p50=%.3fms p90=%.3fms p95=%.3fms p99=%.3fms "
          "peak_vram=%.1fMiB steady_alloc=%llu dispatches=%llu "
          "llvmgpu_dispatches=%llu uses_laser_hal=%d whole_graph=%d\n",
          static_cast<long long>(FLAG_batch_size), p50, p90, p95, p99,
          peak_vram_mib, static_cast<unsigned long long>(steady_state_malloc_count),
          static_cast<unsigned long long>(binding.dispatch_count),
          static_cast<unsigned long long>(llvmgpu_ptx_dispatches),
          deps.uses_laser_hal ? 1 : 0,
          whole_graph_exec != nullptr ? 1 : 0);
    }
    if (FLAG_fail_on_steady_alloc && steady_state_malloc_count > 0) {
      status = iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "steady_state_malloc_count=%llu > 0",
          static_cast<unsigned long long>(steady_state_malloc_count));
    }
  }

  iree_vm_list_release(outputs);
  iree_vm_list_release(inputs);
  if (whole_graph_exec != nullptr) {
    iree_hal_cuda_device_capture_destroy(device, whole_graph_exec);
    whole_graph_exec = nullptr;
  }
  iree_vm_context_release(context);
  if (arenas) {
    laser_static_arenas_destroy(arenas);
  }
  if (hal_rt) {
    laser_hal_runtime_destroy(hal_rt);
  }
  iree_hal_allocator_release(device_allocator);
  iree_hal_device_list_free(device_list);
  iree_vm_instance_release(instance);
  return status;
}

}  // namespace

int main(int argc, char** argv) {
  // Always default to CUDA Graph command buffers (--cuda_use_streams=false)
  // unless --cuda_use_streams is explicitly specified. In graph mode,
  // @laser_hal.cmd_dispatch attaches ChildGraphNodes in exact command-buffer
  // order alongside IREE dispatches, ensuring deterministic ordering both in
  // per-op graph replay and inside --whole_graph_capture.
  bool has_cuda_streams_flag = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--cuda_use_streams", 18) == 0 ||
        std::strncmp(argv[i], "-cuda_use_streams", 17) == 0) {
      has_cuda_streams_flag = true;
      if (std::strcmp(argv[i], "--cuda_use_streams=false") != 0 &&
          std::strcmp(argv[i], "-cuda_use_streams=false") != 0) {
        setenv("LASER_CUDA_USE_STREAMS", "1", 1);
      }
    }
  }
  std::vector<char*> patched_argv;
  static char kDefaultCudaGraphFlag[] = "--cuda_use_streams=false";
  int eff_argc = argc;
  char** eff_argv = argv;
  if (!has_cuda_streams_flag) {
    patched_argv.reserve(static_cast<size_t>(argc) + 2);
    for (int i = 0; i < argc; ++i) {
      patched_argv.push_back(argv[i]);
    }
    patched_argv.push_back(kDefaultCudaGraphFlag);
    patched_argv.push_back(nullptr);
    eff_argc = argc + 1;
    eff_argv = patched_argv.data();
  }

  iree_flags_set_usage("laser-vla-run", kUsage);
  iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_DEFAULT, &eff_argc, &eff_argv);

  if (FLAG_verify_runtime_selftest) {
    return RunSelfTest();
  }

  int exit_code = EXIT_SUCCESS;
  iree_status_t status = RunModule(iree_allocator_system(), &exit_code);
  if (!iree_status_is_ok(status)) {
    iree_status_fprint(stderr, status);
    iree_status_free(status);
    return EXIT_FAILURE;
  }
  return exit_code;
}
