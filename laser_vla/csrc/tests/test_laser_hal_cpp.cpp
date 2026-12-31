// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "laser_compensated.h"
#include "laser_curated_sm120.h"
#include "laser_generic_ops.h"
#include "laser_hal_abi.h"
#include "laser_hal_c_api.h"
#include "laser_runtime.h"

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                     \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
      ++g_failures;                                                           \
    }                                                                         \
  } while (0)

#define EXPECT_EQ(a, b)                                                       \
  do {                                                                        \
    const auto _va = (a);                                                     \
    const auto _vb = (b);                                                     \
    if (!(_va == _vb)) {                                                      \
      std::fprintf(stderr, "FAIL %s:%d: %s != %s\n", __FILE__, __LINE__, #a,  \
                   #b);                                                       \
      ++g_failures;                                                           \
    }                                                                         \
  } while (0)

struct HookTelemetry {
  int admission_calls = 0;
  int swap_calls = 0;
  int last_bank = -1;
  int slice_calls = 0;
  bool force_reject = false;
  std::string last_resource;
};

int hook_on_admission(void* user_data, size_t req_bytes, size_t budget_bytes) {
  auto* t = static_cast<HookTelemetry*>(user_data);
  ++t->admission_calls;
  if (t->force_reject) return 0;
  return (req_bytes <= budget_bytes) ? 1 : 0;
}

void hook_on_swap(void* user_data, int new_bank) {
  auto* t = static_cast<HookTelemetry*>(user_data);
  ++t->swap_calls;
  t->last_bank = new_bank;
}

void hook_on_slice(void* user_data, const LaserResourceSliceC* slice) {
  auto* t = static_cast<HookTelemetry*>(user_data);
  ++t->slice_calls;
  if (slice && slice->resource_id) {
    t->last_resource = slice->resource_id;
  }
}

// CPU-only interval packing model check (mirrors StaticArenaPacker 256B alignment)
struct CpuIntervalReq {
  int64_t first_use;
  int64_t last_use;
  int64_t size_bytes;
};

int64_t cpu_pack_intervals(std::vector<CpuIntervalReq> reqs) {
  auto align256 = [](int64_t x) { return ((x + 255) / 256) * 256; };
  std::sort(reqs.begin(), reqs.end(), [](const auto& a, const auto& b) {
    if (a.first_use != b.first_use) return a.first_use < b.first_use;
    return a.size_bytes > b.size_bytes;
  });
  struct Placed {
    int64_t off, end, first, last;
  };
  std::vector<Placed> placed;
  int64_t peak = 0;
  for (const auto& r : reqs) {
    int64_t sz = align256(r.size_bytes);
    std::vector<std::pair<int64_t, int64_t>> busy;
    for (const auto& p : placed) {
      if (!(p.last < r.first_use || r.last_use < p.first)) {
        busy.push_back({p.off, p.end});
      }
    }
    std::sort(busy.begin(), busy.end());
    int64_t off = 0;
    for (const auto& b : busy) {
      off = align256(off);
      if (off + sz <= b.first) break;
      off = std::max(off, b.second);
    }
    off = align256(off);
    placed.push_back({off, off + sz, r.first_use, r.last_use});
    peak = std::max(peak, off + sz);
  }
  return peak;
}

void test_cpu_budget_and_scheduler_hooks() {
  // C++ BudgetBroker
  laser_hal::BudgetBroker::validate_budget(4096, 8192);
  bool caught_cap = false;
  try {
    laser_hal::BudgetBroker::validate_budget(16384, 8192);
  } catch (const laser_hal::CapacityError&) {
    caught_cap = true;
  }
  EXPECT_TRUE(caught_cap);

  // C ABI BudgetBroker
  EXPECT_EQ(laser_budget_validate(1024, 2048), LASER_STATUS_OK);
  EXPECT_EQ(laser_budget_validate(4096, 2048), LASER_STATUS_CAPACITY_ERROR);

  // ExternalSchedulerHook + StaticArenas host-side checks (zero CUDA calls)
  laser_static_arenas_handle_t arenas = nullptr;
  EXPECT_EQ(laser_static_arenas_create(0, &arenas), LASER_STATUS_OK);
  EXPECT_TRUE(arenas != nullptr);

  HookTelemetry tel{};
  LaserExternalSchedulerHookC hook{};
  hook.user_data = &tel;
  hook.on_admission_check = hook_on_admission;
  hook.on_session_swap = hook_on_swap;
  hook.on_telemetry_slice = hook_on_slice;

  EXPECT_EQ(laser_static_arenas_set_scheduler_hook(arenas, &hook), LASER_STATUS_OK);
  tel.force_reject = true;
  EXPECT_EQ(laser_static_arenas_allocate(arenas, 1024, 1024, 1024, 1024, 65536),
            LASER_STATUS_CAPACITY_ERROR);
  EXPECT_EQ(tel.admission_calls, 1);

  tel.force_reject = false;
  // Exceeds VRAM budget -> rejected by BudgetBroker before any CUDA call
  EXPECT_EQ(laser_static_arenas_allocate(arenas, 4096, 4096, 4096, 4096, 8192),
            LASER_STATUS_CAPACITY_ERROR);
  EXPECT_EQ(tel.admission_calls, 2);

  // Double-buffered SessionArena bank toggle notification
  EXPECT_EQ(laser_static_arenas_active_session_bank(arenas), 0);
  EXPECT_EQ(laser_static_arenas_swap_session(arenas), LASER_STATUS_OK);
  EXPECT_EQ(laser_static_arenas_active_session_bank(arenas), 1);
  EXPECT_EQ(tel.swap_calls, 1);
  EXPECT_EQ(tel.last_bank, 1);

  LaserResourceSliceC slice{"hal_ch_action_sm120", "des_simulated", 1.0, 2.5, 1.0f, 700.0f};
  laser_scheduler_hook_emit_slice(&hook, &slice);
  EXPECT_EQ(tel.slice_calls, 1);
  EXPECT_EQ(tel.last_resource, std::string("hal_ch_action_sm120"));

  // SteadyStateAllocGuard host-side trap
  EXPECT_EQ(laser_static_arenas_set_steady_state_guard(arenas, 1), LASER_STATUS_OK);
  EXPECT_EQ(laser_static_arenas_steady_state_malloc_count(arenas), 0ULL);
  EXPECT_EQ(laser_static_arenas_record_alloc_violation(arenas, 128),
            LASER_STATUS_STEADY_STATE_ALLOC_VIOLATION);
  EXPECT_EQ(laser_static_arenas_steady_state_malloc_count(arenas), 1ULL);
  EXPECT_EQ(laser_static_arenas_set_steady_state_guard(arenas, 0), LASER_STATUS_OK);

  // StaticArenas DLPack view error check on unallocated arena (no CUDA call)
  laser_hal::StaticArenas cpp_arenas(0);
  bool caught_unalloc = false;
  try {
    (void)cpp_arenas.create_dlpack_managed_tensor("transient", 0, {1, 16}, "bf16");
  } catch (const laser_hal::CapacityError&) {
    caught_unalloc = true;
  }
  EXPECT_TRUE(caught_unalloc);

  laser_static_arenas_destroy(arenas);
}

void test_cpu_static_bus_wire_and_intervals() {
  // StaticBusWire transitive / vector-clock deduplication per (src, dst, epoch)
  std::vector<laser_hal::StaticBusWire> wires = {
      {0, 1, 0, 2},
      {0, 1, 0, 5},
      {0, 1, 0, 3},
      {1, 2, 0, 4},
      {0, 1, 1, 7},
  };
  auto pruned = laser_hal::StaticBusWire::prune_redundant(wires);
  EXPECT_EQ(pruned.size(), size_t(3));
  uint64_t vc_01_e0 = 0;
  for (const auto& w : pruned) {
    if (w.src_stage() == 0 && w.dst_stage() == 1 && w.epoch_id() == 0) {
      vc_01_e0 = w.vector_clock();
    }
  }
  EXPECT_EQ(vc_01_e0, uint64_t(5));

  // Interval packing reuses non-overlapping buffers ([0,1] + [2,3] -> 512 bytes, not 1024)
  int64_t peak_reused = cpu_pack_intervals({
      {0, 1, 500},
      {2, 3, 500},
  });
  EXPECT_EQ(peak_reused, int64_t(512));

  // Overlapping intervals [0,2] and [1,3] cannot alias -> 1024 bytes
  int64_t peak_overlap = cpu_pack_intervals({
      {0, 2, 500},
      {1, 3, 500},
  });
  EXPECT_EQ(peak_overlap, int64_t(1024));
}

void test_cpu_abi_defaults_and_provenance() {
  LaserKernelShapeMetaC meta{};
  laser_kernel_shape_meta_init(&meta);
  EXPECT_EQ(meta.precision_mode, LASER_PRECISION_BF16);
  EXPECT_EQ(meta.use_pdl, 0);  // Tier-1 Fair default: PDL off
  EXPECT_EQ(meta.batch, 1);

  size_t count = 0;
  KernelProvenanceC prov[64]{};
  EXPECT_EQ(laser_hal_list_provenance(prov, 64, &count), LASER_STATUS_OK);
  EXPECT_TRUE(count >= 10);
  bool has_act_q = false;
  bool has_norm_ada_q = false;
  bool has_cublaslt = false;
  for (size_t i = 0; i < count; ++i) {
    EXPECT_TRUE(prov[i].kernel_id != nullptr && std::strlen(prov[i].kernel_id) > 0);
    EXPECT_TRUE(prov[i].commit_or_version != nullptr && std::strlen(prov[i].commit_or_version) > 0);
    EXPECT_EQ(prov[i].attribution_header_verified, 1);
    if (std::strcmp(prov[i].kernel_id, "laser_fused_act_quant_sm120") == 0) has_act_q = true;
    if (std::strcmp(prov[i].kernel_id, "laser_fused_norm_ada_quant_sm120") == 0) has_norm_ada_q = true;
    if (std::strcmp(prov[i].kernel_id, "cublaslt_bf16_tc") == 0) has_cublaslt = true;
  }
  EXPECT_TRUE(has_act_q);
  EXPECT_TRUE(has_norm_ada_q);
  EXPECT_TRUE(has_cublaslt);
}

void test_cuda_mirrored_ring_buffer() {
  laser_hal::MirroredRingBuffer ring(/*window_len=*/4, /*elem_bytes=*/16);
  std::vector<uint8_t> step1(3 * 16, 0x1A);
  std::vector<uint8_t> bad_step(2 * 16, 0xEE);
  std::vector<uint8_t> step2(3 * 16, 0x2B);

  // Commit 3 elements: head=0, tail=3, valid=3
  ring.stage_write(reinterpret_cast<uintptr_t>(step1.data()), 3);
  EXPECT_TRUE(ring.has_staged());
  ring.commit(1);
  EXPECT_TRUE(!ring.has_staged());
  auto m1 = ring.committed_meta();
  EXPECT_EQ(m1.step_id, uint64_t(1));
  EXPECT_EQ(m1.head, size_t(0));
  EXPECT_EQ(m1.tail, size_t(3));
  EXPECT_EQ(m1.valid_len, size_t(3));
  EXPECT_EQ(m1.total_written, uint64_t(3));

  // StagedCommit + O(1) rollback leaves committed metadata untouched
  ring.stage_write(reinterpret_cast<uintptr_t>(bad_step.data()), 2);
  EXPECT_TRUE(ring.has_staged());
  ring.rollback();
  EXPECT_TRUE(!ring.has_staged());
  auto m1_after = ring.committed_meta();
  EXPECT_EQ(m1_after.step_id, m1.step_id);
  EXPECT_EQ(m1_after.head, m1.head);
  EXPECT_EQ(m1_after.tail, m1.tail);
  EXPECT_EQ(m1_after.valid_len, m1.valid_len);
  EXPECT_EQ(m1_after.total_written, m1.total_written);

  // Wrap around window_len=4: total=6 -> tail=2, head=2, valid_len=4
  ring.stage_write(reinterpret_cast<uintptr_t>(step2.data()), 3);
  ring.commit(2);
  auto m2 = ring.committed_meta();
  EXPECT_EQ(m2.step_id, uint64_t(2));
  EXPECT_EQ(m2.total_written, uint64_t(6));
  EXPECT_EQ(m2.valid_len, size_t(4));
  EXPECT_EQ(m2.tail, size_t(2));
  EXPECT_EQ(m2.head, size_t(2));

  // MultiSegmentRing yields 2 wrapped segments ([2..4) and [0..2))
  auto segs = ring.segment_descriptors();
  EXPECT_EQ(segs.size(), size_t(2));
  EXPECT_EQ(segs[0].start_token, uint32_t(2));
  EXPECT_EQ(segs[0].token_count, uint32_t(2));
  EXPECT_EQ(segs[1].start_token, uint32_t(0));
  EXPECT_EQ(segs[1].token_count, uint32_t(2));

  // Contiguous 2xW mirrored pointer starts at head=2 and holds [step1[2], step2[0..2]]
  uintptr_t contig = ring.contiguous_read_ptr();
  EXPECT_EQ(contig, ring.device_ptr() + 2 * 16);
  std::vector<uint8_t> host_read(4 * 16, 0);
  EXPECT_EQ(cudaMemcpy(host_read.data(), reinterpret_cast<const void*>(contig),
                       4 * 16, cudaMemcpyDeviceToHost),
            cudaSuccess);
  EXPECT_EQ(host_read[0], uint8_t(0x1A));
  EXPECT_EQ(host_read[16], uint8_t(0x2B));
  EXPECT_EQ(host_read[3 * 16], uint8_t(0x2B));
}

void test_cuda_zero_copy_channel() {
  // 1. FIFO mode: consume_fifo, BusBackpressureError, StaleSeqError
  laser_hal::ZeroCopyChannel fifo(/*capacity=*/2, /*slot_bytes=*/64, "fifo", false);
  auto w1 = fifo.acquire_write_lease(10);
  fifo.write_bytes(w1, "frame-10");
  fifo.publish(w1);

  auto w2 = fifo.acquire_write_lease(20);
  fifo.write_bytes(w2, "frame-20");
  fifo.publish(w2);
  EXPECT_EQ(fifo.unread_count(), size_t(2));

  bool caught_bp = false;
  try {
    (void)fifo.acquire_write_lease(30);
  } catch (const laser_hal::BusBackpressureError&) {
    caught_bp = true;
  }
  EXPECT_TRUE(caught_bp);

  bool caught_stale_w = false;
  try {
    (void)fifo.acquire_write_lease(20);
  } catch (const laser_hal::StaleSeqError&) {
    caught_stale_w = true;
  }
  EXPECT_TRUE(caught_stale_w);

  bool caught_stale_r = false;
  try {
    (void)fifo.acquire_read_lease(99);
  } catch (const laser_hal::StaleSeqError&) {
    caught_stale_r = true;
  }
  EXPECT_TRUE(caught_stale_r);

  auto r1 = fifo.acquire_read_lease(10);
  EXPECT_EQ(r1.seq_id, uint64_t(10));
  EXPECT_EQ(fifo.read_bytes(r1), std::string("frame-10"));
  fifo.release_read_lease(r1);

  auto r2 = fifo.acquire_read_lease(10);
  EXPECT_EQ(r2.seq_id, uint64_t(20));
  EXPECT_EQ(fifo.read_bytes(r2), std::string("frame-20"));
  fifo.release_read_lease(r2);
  EXPECT_EQ(fifo.unread_count(), size_t(0));

  // 2. Latest mode: consume_latest drops older frames cleanly
  laser_hal::ZeroCopyChannel latest(/*capacity=*/2, /*slot_bytes=*/64, "latest", false);
  for (uint64_t s = 1; s <= 5; ++s) {
    auto w = latest.acquire_write_lease(s);
    latest.write_bytes(w, "latest-" + std::to_string(s));
    latest.publish(w);
  }
  auto rl = latest.acquire_read_lease(4);
  EXPECT_EQ(rl.seq_id, uint64_t(5));
  EXPECT_EQ(latest.read_bytes(rl), std::string("latest-5"));
  latest.release_read_lease(rl);
}

void test_cuda_static_arenas_and_hal_runtime() {
  laser_hal::StaticArenas arenas(0);
  arenas.allocate(4096, 8192, 4096, 4096, 65536);
  uintptr_t bank0 = arenas.arena_base_ptr("session");
  arenas.swap_session_buffers();
  uintptr_t bank1 = arenas.arena_base_ptr("session");
  EXPECT_TRUE(bank0 != 0 && bank1 != 0 && bank0 != bank1);

  LaserDLManagedTensor* dl =
      arenas.create_dlpack_managed_tensor("transient", 256, {4, 16}, "bf16");
  EXPECT_TRUE(dl != nullptr);
  EXPECT_EQ(dl->dl_tensor.device.device_type, 2);
  EXPECT_EQ(dl->dl_tensor.ndim, 2);
  EXPECT_EQ(dl->dl_tensor.byte_offset, uint64_t(256));
  dl->deleter(dl);

  arenas.enable_steady_state_guard(true);
  EXPECT_EQ(arenas.steady_state_malloc_count(), uint64_t(0));
  bool caught_guard = false;
  try {
    arenas.allocate(1024, 1024, 1024, 1024, 65536);
  } catch (const std::runtime_error&) {
    caught_guard = true;
  }
  EXPECT_TRUE(caught_guard);
  EXPECT_EQ(arenas.steady_state_malloc_count(), uint64_t(1));
  arenas.enable_steady_state_guard(false);

  // 4-channel HalRuntime + CUDA Graph capture-safe dispatch
  laser_hal::HalRuntime rt(0);
  rt.record_event(laser_hal::HAL_CH_IO, 1);
  rt.wait_event(laser_hal::HAL_CH_DECODE, 1);
  rt.record_event(laser_hal::HAL_CH_DECODE, 2);
  rt.wait_event(laser_hal::HAL_CH_COMPUTE, 2);
  rt.record_event(laser_hal::HAL_CH_COMPUTE, 3);
  rt.wait_event(laser_hal::HAL_CH_ACTION, 3);
  rt.sync_all();

  void* d_in = nullptr;
  void* d_out = nullptr;
  EXPECT_EQ(cudaMalloc(&d_in, 16 * 16 * 3), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&d_out, 16 * 16 * 3 * 2), cudaSuccess);
  cudaStream_t st = rt.cuda_stream(laser_hal::HAL_CH_COMPUTE);
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  LaserKernelShapeMetaC meta{};
  laser_kernel_shape_meta_init(&meta);
  meta.batch = 1;
  meta.in_h = 16;
  meta.in_w = 16;
  meta.out_h = 16;
  meta.out_w = 16;
  meta.patch_size = 16;
  meta.out_dtype = LASER_DTYPE_BF16;
  uint64_t ins[1] = {reinterpret_cast<uint64_t>(d_in)};
  uint64_t outs[1] = {reinterpret_cast<uint64_t>(d_out)};
  EXPECT_EQ(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed), cudaSuccess);
  EXPECT_EQ(laser_hal_dispatch_sm120("laser_uint8_image_pack_sm120", ins, 1, outs,
                                     1, &meta, reinterpret_cast<uint64_t>(st)),
            LASER_STATUS_OK);
  EXPECT_EQ(cudaStreamEndCapture(st, &graph), cudaSuccess);
  EXPECT_EQ(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0),
            cudaSuccess);
  EXPECT_EQ(cudaGraphLaunch(graph_exec, st), cudaSuccess);
  EXPECT_EQ(cudaStreamSynchronize(st), cudaSuccess);
  if (graph_exec) cudaGraphExecDestroy(graph_exec);
  if (graph) cudaGraphDestroy(graph);
  if (d_in) cudaFree(d_in);
  if (d_out) cudaFree(d_out);
}

inline uint16_t f32_to_bf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

inline double compute_cos_and_check_nans(const std::vector<float>& ref,
                                         const std::vector<float>& got,
                                         int* out_nans) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  int nans = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(got[i])) {
      ++nans;
      continue;
    }
    const double r = static_cast<double>(ref[i]);
    const double g = static_cast<double>(got[i]);
    dot += r * g;
    na += r * r;
    nb += g * g;
  }
  if (out_nans) *out_nans = nans;
  if (na == 0.0 || nb == 0.0) return 0.0;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

inline float deterministic_val(size_t idx, float scale = 0.25f) {
  uint32_t x = static_cast<uint32_t>(idx * 747796405u + 2891336453u);
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  x = (x >> 22u) ^ x;
  return (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

void test_cuda_curated_prefill_gqa_bhsd() {
  struct Cfg {
    int B, L, Hq, Hkv, D, causal, bhsd;
  } cfgs[] = {
      {1, 130, 16, 8, 128, 1, 1},
      {2, 196, 16, 16, 64, 0, 0},
  };
  for (const auto& c : cfgs) {
    const size_t q_elems = static_cast<size_t>(c.B) * c.L * c.Hq * c.D;
    const size_t kv_elems = static_cast<size_t>(c.B) * c.L * c.Hkv * c.D;
    std::vector<uint16_t> hq(q_elems), hk(kv_elems), hv(kv_elems), ho(q_elems);
    for (size_t i = 0; i < q_elems; ++i) hq[i] = f32_to_bf16(deterministic_val(i + 1, 0.5f));
    for (size_t i = 0; i < kv_elems; ++i) {
      hk[i] = f32_to_bf16(deterministic_val(i + 100001, 0.5f));
      hv[i] = f32_to_bf16(deterministic_val(i + 200001, 0.5f));
    }

    auto q_idx = [&](int b, int h, int s, int d) -> size_t {
      return c.bhsd
          ? (((static_cast<size_t>(b) * c.Hq + h) * c.L + s) * c.D + d)
          : (((static_cast<size_t>(b) * c.L + s) * c.Hq + h) * c.D + d);
    };
    auto kv_idx = [&](int b, int hkv, int s, int d) -> size_t {
      return c.bhsd
          ? (((static_cast<size_t>(b) * c.Hkv + hkv) * c.L + s) * c.D + d)
          : (((static_cast<size_t>(b) * c.L + s) * c.Hkv + hkv) * c.D + d);
    };

    const float scale = 1.0f / std::sqrt(static_cast<float>(c.D));
    const int G = c.Hq / c.Hkv;
    std::vector<float> ref(q_elems, 0.0f);
    for (int b = 0; b < c.B; ++b) {
      for (int h = 0; h < c.Hq; ++h) {
        const int hkv = h / G;
        for (int qs = 0; qs < c.L; ++qs) {
          const int kmax = c.causal ? (qs + 1) : c.L;
          std::vector<float> scores(kmax);
          float mx = -1e30f;
          for (int ks = 0; ks < kmax; ++ks) {
            float dot = 0.0f;
            for (int d = 0; d < c.D; ++d) {
              dot += bf16_to_f32(hq[q_idx(b, h, qs, d)]) *
                     bf16_to_f32(hk[kv_idx(b, hkv, ks, d)]);
            }
            scores[ks] = dot * scale;
            mx = std::max(mx, scores[ks]);
          }
          float sum_p = 0.0f;
          for (int ks = 0; ks < kmax; ++ks) {
            scores[ks] = std::exp(scores[ks] - mx);
            sum_p += scores[ks];
          }
          const float inv_l = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
          for (int d = 0; d < c.D; ++d) {
            float acc = 0.0f;
            for (int ks = 0; ks < kmax; ++ks) {
              acc += scores[ks] * bf16_to_f32(hv[kv_idx(b, hkv, ks, d)]);
            }
            ref[q_idx(b, h, qs, d)] = acc * inv_l;
          }
        }
      }
    }

    void *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
    EXPECT_EQ(cudaMalloc(&dq, q_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dk, kv_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dv, kv_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout, q_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dq, hq.data(), q_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dk, hk.data(), kv_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dv, hv.data(), kv_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC meta{};
    laser_kernel_shape_meta_init(&meta);
    meta.batch = c.B;
    meta.q_tokens = c.L;
    meta.kv_tokens = c.L;
    meta.kv_stride = c.L;
    meta.q_heads = c.Hq;
    meta.kv_heads = c.Hkv;
    meta.head_dim = c.D;
    meta.scale = scale;
    meta.is_bf16 = 1;
    meta.causal = c.causal;
    meta.layout_bhsd = c.bhsd;
    meta.use_pdl = 1;

    uint64_t ins[3] = {reinterpret_cast<uint64_t>(dq),
                       reinterpret_cast<uint64_t>(dk),
                       reinterpret_cast<uint64_t>(dv)};
    uint64_t outs[1] = {reinterpret_cast<uint64_t>(dout)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_prefill_attn_sm120",
                                       ins, 3, outs, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho.data(), dout, q_elems * 2, cudaMemcpyDeviceToHost), cudaSuccess);

    std::vector<float> got(q_elems);
    for (size_t i = 0; i < q_elems; ++i) got[i] = bf16_to_f32(ho[i]);
    int nans = 0;
    const double cos = compute_cos_and_check_nans(ref, got, &nans);
    std::printf("  prefill_attn(B=%d,L=%d,Hq=%d,Hkv=%d,D=%d,causal=%d,bhsd=%d): cos=%.6f nans=%d\n",
                c.B, c.L, c.Hq, c.Hkv, c.D, c.causal, c.bhsd, cos, nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos >= 0.9999);

    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(dout);
  }
}

void test_cuda_ring_splitkv_attn() {
  const int B = 1, M = 16, L = 240, seg0 = 180, seg1 = 60, Hq = 16, Hkv = 2, D = 128;
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  const size_t q_elems = static_cast<size_t>(B) * M * Hq * D;
  const size_t k0_elems = static_cast<size_t>(B) * seg0 * Hkv * D;
  const size_t k1_elems = static_cast<size_t>(B) * seg1 * Hkv * D;

  std::vector<uint16_t> hq(q_elems), hk0(k0_elems), hv0(k0_elems), hk1(k1_elems), hv1(k1_elems), ho(q_elems);
  for (size_t i = 0; i < q_elems; ++i) hq[i] = f32_to_bf16(deterministic_val(i + 7, 0.4f));
  for (size_t i = 0; i < k0_elems; ++i) {
    hk0[i] = f32_to_bf16(deterministic_val(i + 30001, 0.4f));
    hv0[i] = f32_to_bf16(deterministic_val(i + 60001, 0.4f));
  }
  for (size_t i = 0; i < k1_elems; ++i) {
    hk1[i] = f32_to_bf16(deterministic_val(i + 90001, 0.4f));
    hv1[i] = f32_to_bf16(deterministic_val(i + 120001, 0.4f));
  }

  auto load_kv = [&](const std::vector<uint16_t>& s0, const std::vector<uint16_t>& s1,
                     int pos, int hkv, int d) -> float {
    if (pos < seg0) {
      return bf16_to_f32(s0[(static_cast<size_t>(pos) * Hkv + hkv) * D + d]);
    }
    return bf16_to_f32(s1[(static_cast<size_t>(pos - seg0) * Hkv + hkv) * D + d]);
  };

  const int G = Hq / Hkv;
  std::vector<float> ref(q_elems, 0.0f);
  for (int h = 0; h < Hq; ++h) {
    const int hkv = h / G;
    for (int qs = 0; qs < M; ++qs) {
      const int qpos = (L - M) + qs;
      std::vector<float> scores(qpos + 1);
      float mx = -1e30f;
      for (int ks = 0; ks <= qpos; ++ks) {
        float dot = 0.0f;
        for (int d = 0; d < D; ++d) {
          dot += bf16_to_f32(hq[(static_cast<size_t>(qs) * Hq + h) * D + d]) *
                 load_kv(hk0, hk1, ks, hkv, d);
        }
        scores[ks] = dot * scale;
        mx = std::max(mx, scores[ks]);
      }
      float sum_p = 0.0f;
      for (int ks = 0; ks <= qpos; ++ks) {
        scores[ks] = std::exp(scores[ks] - mx);
        sum_p += scores[ks];
      }
      for (int d = 0; d < D; ++d) {
        float acc = 0.0f;
        for (int ks = 0; ks <= qpos; ++ks) {
          acc += scores[ks] * load_kv(hv0, hv1, ks, hkv, d);
        }
        ref[(static_cast<size_t>(qs) * Hq + h) * D + d] = acc / sum_p;
      }
    }
  }

  void *dq = nullptr, *dk0 = nullptr, *dv0 = nullptr, *dk1 = nullptr, *dv1 = nullptr, *dout = nullptr;
  EXPECT_EQ(cudaMalloc(&dq, q_elems * 2), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&dk0, k0_elems * 2), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&dv0, k0_elems * 2), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&dk1, k1_elems * 2), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&dv1, k1_elems * 2), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&dout, q_elems * 2), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(dq, hq.data(), q_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(dk0, hk0.data(), k0_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(dv0, hv0.data(), k0_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(dk1, hk1.data(), k1_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(dv1, hv1.data(), k1_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);

  LaserKernelShapeMetaC meta{};
  laser_kernel_shape_meta_init(&meta);
  meta.batch = B;
  meta.q_tokens = M;
  meta.kv_tokens = L;
  meta.kv_stride = seg0;
  meta.q_heads = Hq;
  meta.kv_heads = Hkv;
  meta.head_dim = D;
  meta.causal = 1;
  meta.scale = scale;
  meta.is_bf16 = 1;
  meta.layout_bhsd = 0;
  meta.use_ring_segments = 1;
  meta.segments = 2;
  meta.kv_seq_offset = seg0;
  meta.kv_seq_stride = seg1;
  meta.use_pdl = 1;

  uint64_t ins[5] = {reinterpret_cast<uint64_t>(dq),
                     reinterpret_cast<uint64_t>(dk0),
                     reinterpret_cast<uint64_t>(dv0),
                     reinterpret_cast<uint64_t>(dk1),
                     reinterpret_cast<uint64_t>(dv1)};
  uint64_t outs[1] = {reinterpret_cast<uint64_t>(dout)};
  EXPECT_EQ(laser_hal_dispatch_sm120("laser_flash_attn_split_kv_sm120",
                                     ins, 5, outs, 1, &meta, 0),
            LASER_STATUS_OK);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(ho.data(), dout, q_elems * 2, cudaMemcpyDeviceToHost), cudaSuccess);

  std::vector<float> got(q_elems);
  for (size_t i = 0; i < q_elems; ++i) got[i] = bf16_to_f32(ho[i]);
  int nans = 0;
  const double cos = compute_cos_and_check_nans(ref, got, &nans);
  std::printf("  ring_splitkv_attn(M=%d,L=%d,seg0=%d,seg1=%d,causal=1,bshd): cos=%.6f nans=%d\n",
              M, L, seg0, seg1, cos, nans);
  EXPECT_EQ(nans, 0);
  EXPECT_TRUE(cos >= 0.9999);

  cudaFree(dq);
  cudaFree(dk0);
  cudaFree(dv0);
  cudaFree(dk1);
  cudaFree(dv1);
  cudaFree(dout);
}

void test_cuda_curated_res_norm_and_patch_conv() {
  // 1) curated_res_norm_quant with has_residual=1, residual_out=nullptr, res_gate, ada_scale, ada_shift
  {
    const int64_t M = 40, K = 1536;
    const float eps = 1e-6f;
    std::vector<uint16_t> hx(M * K), hr(M * K), hrg(K), hw(K), hsc(K), hsh(K), hy(M * K);
    for (int64_t i = 0; i < M * K; ++i) {
      hx[i] = f32_to_bf16(deterministic_val(i + 11, 0.5f));
      hr[i] = f32_to_bf16(deterministic_val(i + 22001, 0.5f));
    }
    for (int64_t c = 0; c < K; ++c) {
      hrg[c] = f32_to_bf16(0.5f + deterministic_val(c + 501, 0.2f));
      hw[c] = f32_to_bf16(1.0f + deterministic_val(c + 1501, 0.2f));
      hsc[c] = f32_to_bf16(0.2f + deterministic_val(c + 2501, 0.2f));
      hsh[c] = f32_to_bf16(deterministic_val(c + 3501, 0.2f));
    }
    std::vector<float> ref(M * K);
    for (int64_t m = 0; m < M; ++m) {
      float sq = 0.0f;
      std::vector<float> h(K);
      for (int64_t c = 0; c < K; ++c) {
        const float xv = bf16_to_f32(hx[m * K + c]) +
                         bf16_to_f32(hr[m * K + c]) * bf16_to_f32(hrg[c]);
        h[c] = xv;
        sq += xv * xv;
      }
      const float inv_rms = 1.0f / std::sqrt(sq / static_cast<float>(K) + eps);
      for (int64_t c = 0; c < K; ++c) {
        ref[m * K + c] = h[c] * inv_rms * bf16_to_f32(hw[c]) * bf16_to_f32(hsc[c]) + bf16_to_f32(hsh[c]);
      }
    }

    void *dx = nullptr, *dr = nullptr, *drg = nullptr, *dw = nullptr, *dsc = nullptr, *dsh = nullptr, *dy = nullptr;
    EXPECT_EQ(cudaMalloc(&dx, M * K * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dr, M * K * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&drg, K * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dw, K * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsc, K * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsh, K * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dy, M * K * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dx, hx.data(), M * K * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dr, hr.data(), M * K * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(drg, hrg.data(), K * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dw, hw.data(), K * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsc, hsc.data(), K * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsh, hsh.data(), K * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC meta{};
    laser_kernel_shape_meta_init(&meta);
    meta.M = M;
    meta.K = K;
    meta.eps = eps;
    meta.has_residual = 1;
    meta.has_res_gate = 1;
    meta.has_norm_w = 1;
    meta.has_ada_scale = 1;
    meta.has_ada_shift = 1;
    meta.ada_add_one = 0;
    meta.ada_broadcast = 1;
    meta.seq_len = M;
    meta.precision_mode = LASER_PRECISION_BF16;
    meta.use_pdl = 1;

    uint64_t ins[6] = {reinterpret_cast<uint64_t>(dx), reinterpret_cast<uint64_t>(dr),
                       reinterpret_cast<uint64_t>(drg), reinterpret_cast<uint64_t>(dw),
                       reinterpret_cast<uint64_t>(dsc), reinterpret_cast<uint64_t>(dsh)};
    uint64_t outs[1] = {reinterpret_cast<uint64_t>(dy)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_res_norm_quant_sm120",
                                       ins, 6, outs, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(hy.data(), dy, M * K * 2, cudaMemcpyDeviceToHost), cudaSuccess);

    std::vector<float> got(M * K);
    for (int64_t i = 0; i < M * K; ++i) got[i] = bf16_to_f32(hy[i]);
    int nans = 0;
    const double cos = compute_cos_and_check_nans(ref, got, &nans);
    std::printf("  curated_res_norm_quant(M=40,K=1536,no_res_out,ada_add_one=0): cos=%.6f nans=%d\n",
                cos, nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos >= 0.9999);

    cudaFree(dx);
    cudaFree(dr);
    cudaFree(drg);
    cudaFree(dw);
    cudaFree(dsc);
    cudaFree(dsh);
    cudaFree(dy);
  }

  // 2) patch_conv_sm120 im2col+cuBLASLt path (B=2, C=3, OC=1024, T=2, H=224, W=224, kt=2, kh=16, kw=16, is_chw=1, out_nchw=0)
  {
    const int B = 2, C = 3, OC = 1024, T = 2, H = 224, W = 224, kt = 2, kh = 16, kw = 16;
    const int OT = T / kt, OH = H / kh, OW = W / kw, n_patches = OT * OH * OW;
    const int K_patch = C * kt * kh * kw;
    const size_t in_elems = static_cast<size_t>(B) * C * T * H * W;
    const size_t w_elems = static_cast<size_t>(OC) * K_patch;
    const size_t out_elems = static_cast<size_t>(B) * n_patches * OC;

    std::vector<uint16_t> hin(in_elems), hw(w_elems), hb(OC), hpos(out_elems), ho(out_elems);
    for (size_t i = 0; i < in_elems; ++i) hin[i] = f32_to_bf16(deterministic_val(i + 3, 0.3f));
    for (size_t i = 0; i < w_elems; ++i) hw[i] = f32_to_bf16(deterministic_val(i + 50003, 0.1f));
    for (int i = 0; i < OC; ++i) hb[i] = f32_to_bf16(deterministic_val(i + 90003, 0.2f));
    for (size_t i = 0; i < out_elems; ++i) hpos[i] = f32_to_bf16(deterministic_val(i + 110003, 0.2f));

    // Spot-check first 4 patches and last 4 patches across all OC on CPU
    std::vector<int> check_patches = {0, 1, n_patches - 1, B * n_patches - 1};
    std::vector<float> ref_sub(check_patches.size() * OC, 0.0f);
    for (size_t pi = 0; pi < check_patches.size(); ++pi) {
      const int pg = check_patches[pi];
      const int b = pg / n_patches;
      const int p = pg % n_patches;
      const int oh = p / OW, ow = p % OW;
      for (int oc = 0; oc < OC; ++oc) {
        float acc = 0.0f;
        for (int ic = 0; ic < C; ++ic) {
          for (int dt = 0; dt < kt; ++dt) {
            for (int dh = 0; dh < kh; ++dh) {
              for (int dw = 0; dw < kw; ++dw) {
                const size_t in_idx = ((static_cast<size_t>(b) * C + ic) * T * H * W) +
                                      (static_cast<size_t>(dt) * H * W +
                                       static_cast<size_t>(oh * kh + dh) * W + (ow * kw + dw));
                const size_t w_idx = static_cast<size_t>(oc) * K_patch +
                                     ((ic * kt + dt) * kh + dh) * kw + dw;
                acc += bf16_to_f32(hin[in_idx]) * bf16_to_f32(hw[w_idx]);
              }
            }
          }
        }
        const size_t out_idx = static_cast<size_t>(pg) * OC + oc;
        ref_sub[pi * OC + oc] = acc + bf16_to_f32(hb[oc]) + bf16_to_f32(hpos[out_idx]);
      }
    }

    void *din = nullptr, *dw = nullptr, *db = nullptr, *dpos = nullptr, *dout = nullptr;
    EXPECT_EQ(cudaMalloc(&din, in_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dw, w_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&db, OC * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dpos, out_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout, out_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(din, hin.data(), in_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dw, hw.data(), w_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(db, hb.data(), OC * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dpos, hpos.data(), out_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC meta{};
    laser_kernel_shape_meta_init(&meta);
    meta.batch = B;
    meta.in_c = C;
    meta.out_c = OC;
    meta.in_t = T;
    meta.in_h = H;
    meta.in_w = W;
    meta.kt = kt;
    meta.kh = kh;
    meta.kw = kw;
    meta.out_h = OH;
    meta.out_w = OW;
    meta.is_chw = 1;
    meta.out_nchw = 0;
    meta.has_bias = 1;
    meta.has_residual = 1;
    meta.dtype_in = LASER_DTYPE_BF16;
    meta.dtype_out = LASER_DTYPE_BF16;
    meta.use_pdl = 1;

    uint64_t ins[4] = {reinterpret_cast<uint64_t>(din), reinterpret_cast<uint64_t>(dw),
                       reinterpret_cast<uint64_t>(db), reinterpret_cast<uint64_t>(dpos)};
    uint64_t outs[1] = {reinterpret_cast<uint64_t>(dout)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_patch_conv_sm120",
                                       ins, 4, outs, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho.data(), dout, out_elems * 2, cudaMemcpyDeviceToHost), cudaSuccess);

    std::vector<float> got_sub(check_patches.size() * OC);
    for (size_t pi = 0; pi < check_patches.size(); ++pi) {
      const int pg = check_patches[pi];
      for (int oc = 0; oc < OC; ++oc) {
        got_sub[pi * OC + oc] = bf16_to_f32(ho[static_cast<size_t>(pg) * OC + oc]);
      }
    }
    int nans = 0;
    const double cos = compute_cos_and_check_nans(ref_sub, got_sub, &nans);
    std::printf("  patch_conv_im2col_cublaslt(B=2,C=3,OC=1024,T=2,H=224,W=224): cos=%.6f nans=%d\n",
                cos, nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos >= 0.9999);

    cudaFree(din);
    cudaFree(dw);
    cudaFree(db);
    cudaFree(dpos);
    cudaFree(dout);
  }
}

void test_cuda_skinny_w8a16_w4a16_pdl() {
  for (int M : {1, 32}) {
    const int64_t N = 2048, K = 2048;
    std::vector<uint16_t> ha(M * K), ho(M * N);
    for (size_t i = 0; i < ha.size(); ++i) ha[i] = f32_to_bf16(deterministic_val(i + 17, 0.25f));
    // W8A16 MXFP8 with uniform FP8=1.0 (0x38) and E8M0=127 (scale=1.0)
    std::vector<uint8_t> hw8(N * K, 0x38u), hsf8(N * (K / 32), 127u);
    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
      float row_sum = 0.0f;
      for (int64_t k = 0; k < K; ++k) row_sum += bf16_to_f32(ha[m * K + k]);
      for (int64_t n = 0; n < N; ++n) ref[m * N + n] = row_sum;
    }

    void *da = nullptr, *dw8 = nullptr, *dsf8 = nullptr, *dout = nullptr;
    EXPECT_EQ(cudaMalloc(&da, M * K * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dw8, N * K), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsf8, N * (K / 32)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout, M * N * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(da, ha.data(), M * K * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dw8, hw8.data(), N * K, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsf8, hsf8.data(), N * (K / 32), cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC meta{};
    laser_kernel_shape_meta_init(&meta);
    meta.M = M;
    meta.N = N;
    meta.K = K;
    meta.precision_mode = LASER_PRECISION_MXFP8;
    meta.sf_layout = LASER_SF_LINEAR;
    meta.mxfp8_inputs = 0;
    meta.use_pdl = 1;

    uint64_t ins[3] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(dw8),
                       reinterpret_cast<uint64_t>(dsf8)};
    uint64_t outs[1] = {reinterpret_cast<uint64_t>(dout)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_w8a16_skinny_sm120",
                                       ins, 3, outs, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho.data(), dout, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    std::vector<float> got(M * N);
    for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(ho[i]);
    int nans = 0;
    const double cos = compute_cos_and_check_nans(ref, got, &nans);
    std::printf("  w8a16_skinny(M=%d,N=2048,K=2048,pdl=1): cos=%.6f nans=%d\n", M, cos, nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos >= 0.999);

    // W4A16 NVFP4 with uniform nibble=2 (float +1.0, byte 0x22) and UE4M3=0x38 (scale=1.0)
    std::vector<uint8_t> hw4(N * (K / 2), 0x22u), hsf4(N * (K / 16), 0x38u);
    void *dw4 = nullptr, *dsf4 = nullptr;
    EXPECT_EQ(cudaMalloc(&dw4, hw4.size()), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsf4, hsf4.size()), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dw4, hw4.data(), hw4.size(), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsf4, hsf4.data(), hsf4.size(), cudaMemcpyHostToDevice), cudaSuccess);
    meta.precision_mode = LASER_PRECISION_NVFP4;
    uint64_t ins4[3] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(dw4),
                        reinterpret_cast<uint64_t>(dsf4)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_w4a16_skinny_sm120",
                                       ins4, 3, outs, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho.data(), dout, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(ho[i]);
    nans = 0;
    const double cos4 = compute_cos_and_check_nans(ref, got, &nans);
    std::printf("  w4a16_skinny(M=%d,N=2048,K=2048,pdl=1): cos=%.6f nans=%d\n", M, cos4, nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos4 >= 0.999);

    cudaFree(da);
    cudaFree(dw8);
    cudaFree(dsf8);
    cudaFree(dw4);
    cudaFree(dsf4);
    cudaFree(dout);
  }
}

void test_cuda_m16_mma_mtiling_1_to_64() {
  std::printf("[CUDA] test_cuda_m16_mma_mtiling_1_to_64...\n");
  const int m_vals[] = {1, 13, 16, 40, 64};
  const int N = 256;
  const int K = 256;

  // Prepare deterministic B_bf16 [N, K], B_fp8 [N, K], SFB_mx [N, K/32], B_fp4 [N, K/2], SFB_fp4 [N, K/16]
  std::vector<uint16_t> hb_bf16(N * K);
  for (int n = 0; n < N; ++n) {
    for (int k = 0; k < K; ++k) {
      const float v = 0.05f * std::sin(0.11f * static_cast<float>(n) + 0.07f * static_cast<float>(k));
      hb_bf16[static_cast<size_t>(n) * K + k] = f32_to_bf16(v);
    }
  }
  // W8A16: byte 0x38 = FP8 E4M3 1.0f (sign=0, exp=7, man=0 -> 1.0), scale E8M0=127 (1.0f)
  std::vector<uint8_t> hb_fp8(N * K, 0x38u);
  std::vector<uint8_t> hsf_mx(N * (K / 32), 127u);
  // W4A16: nibble=2 (+1.0f, byte 0x22), UE4M3=0x38 (1.0f), with global_scale=2.0f
  std::vector<uint8_t> hb_fp4(N * (K / 2), 0x22u);
  std::vector<uint8_t> hsf_fp4(N * (K / 16), 0x38u);

  void *db_bf16 = nullptr, *db_fp8 = nullptr, *dsf_mx = nullptr, *db_fp4 = nullptr, *dsf_fp4 = nullptr;
  EXPECT_EQ(cudaMalloc(&db_bf16, hb_bf16.size() * 2), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&db_fp8, hb_fp8.size()), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&dsf_mx, hsf_mx.size()), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&db_fp4, hb_fp4.size()), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&dsf_fp4, hsf_fp4.size()), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(db_bf16, hb_bf16.data(), hb_bf16.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(db_fp8, hb_fp8.data(), hb_fp8.size(), cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(dsf_mx, hsf_mx.data(), hsf_mx.size(), cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(db_fp4, hb_fp4.data(), hb_fp4.size(), cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(dsf_fp4, hsf_fp4.data(), hsf_fp4.size(), cudaMemcpyHostToDevice), cudaSuccess);

  for (int M : m_vals) {
    // Allocate +16 BF16 elements so we can test both 16B-aligned and 2B-unaligned (da + 2B) fallback
    std::vector<uint16_t> ha((M * K) + 16, 0u);
    for (int m = 0; m < M; ++m) {
      for (int k = 0; k < K; ++k) {
        const float v = 0.25f * std::cos(0.13f * static_cast<float>(m) - 0.05f * static_cast<float>(k));
        ha[static_cast<size_t>(m) * K + k] = f32_to_bf16(v);
      }
    }
    std::vector<float> ref_bf16(M * N, 0.0f);
    std::vector<float> ref_w_ones(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float s_bf = 0.0f, s_one = 0.0f;
        for (int k = 0; k < K; ++k) {
          const float av = bf16_to_f32(ha[static_cast<size_t>(m) * K + k]);
          s_bf += av * bf16_to_f32(hb_bf16[static_cast<size_t>(n) * K + k]);
          s_one += av;
        }
        ref_bf16[static_cast<size_t>(m) * N + n] = s_bf;
        ref_w_ones[static_cast<size_t>(m) * N + n] = s_one;
      }
    }

    void *da = nullptr, *dout1 = nullptr, *dout2 = nullptr;
    EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout1, static_cast<size_t>(M * N + 16) * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout2, static_cast<size_t>(M * N + 16) * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    std::vector<uint16_t> ho1(M * N), ho2(M * N);
    std::vector<float> got(M * N);

    // 1) BF16 TensorCore m16_mma_bf16 (run1 == run2 + cosine)
    {
      LaserKernelShapeMetaC meta{};
      laser_kernel_shape_meta_init(&meta);
      meta.M = M;
      meta.N = N;
      meta.K = K;
      meta.precision_mode = LASER_PRECISION_BF16;
      meta.use_pdl = 1;
      uint64_t ins[2] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db_bf16)};
      uint64_t o1[1] = {reinterpret_cast<uint64_t>(dout1)};
      uint64_t o2[1] = {reinterpret_cast<uint64_t>(dout2)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, 2, o1, 1, &meta, 0),
                LASER_STATUS_OK);
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, 2, o2, 1, &meta, 0),
                LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho2.data(), dout2, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), M * N * 2) == 0);
      for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(ho1[i]);
      int nans = 0;
      const double cos = compute_cos_and_check_nans(ref_bf16, got, &nans);
      EXPECT_EQ(nans, 0);
      EXPECT_TRUE(cos >= 0.999);
    }

    // 2) W8A16 MXFP8 via laser_curated_w8a16_skinny_sm120 (M=13..64 hits m16_mma_w8a16_mxfp8_kernel)
    {
      LaserKernelShapeMetaC meta{};
      laser_kernel_shape_meta_init(&meta);
      meta.M = M;
      meta.N = N;
      meta.K = K;
      meta.precision_mode = LASER_PRECISION_MXFP8;
      meta.sf_layout = LASER_SF_LINEAR;
      meta.use_pdl = 1;
      uint64_t ins[3] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db_fp8),
                         reinterpret_cast<uint64_t>(dsf_mx)};
      uint64_t o1[1] = {reinterpret_cast<uint64_t>(dout1)};
      uint64_t o2[1] = {reinterpret_cast<uint64_t>(dout2)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_w8a16_skinny_sm120", ins, 3, o1, 1, &meta, 0),
                LASER_STATUS_OK);
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_w8a16_skinny_sm120", ins, 3, o2, 1, &meta, 0),
                LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho2.data(), dout2, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), M * N * 2) == 0);
      for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(ho1[i]);
      int nans = 0;
      const double cos = compute_cos_and_check_nans(ref_w_ones, got, &nans);
      EXPECT_EQ(nans, 0);
      EXPECT_TRUE(cos >= 0.999);
    }

    // 3) W4A16 NVFP4 via laser_curated_w4a16_skinny_sm120 with global_scale=2.0f
    {
      LaserKernelShapeMetaC meta{};
      laser_kernel_shape_meta_init(&meta);
      meta.M = M;
      meta.N = N;
      meta.K = K;
      meta.precision_mode = LASER_PRECISION_NVFP4;
      meta.sf_layout = LASER_SF_LINEAR;
      meta.global_scale = 2.0f;
      meta.use_pdl = 1;
      uint64_t ins[3] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db_fp4),
                         reinterpret_cast<uint64_t>(dsf_fp4)};
      uint64_t o1[1] = {reinterpret_cast<uint64_t>(dout1)};
      uint64_t o2[1] = {reinterpret_cast<uint64_t>(dout2)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_w4a16_skinny_sm120", ins, 3, o1, 1, &meta, 0),
                LASER_STATUS_OK);
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_w4a16_skinny_sm120", ins, 3, o2, 1, &meta, 0),
                LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho2.data(), dout2, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), M * N * 2) == 0);
      std::vector<float> ref_scaled(ref_w_ones.size());
      float max_abs = 0.0f;
      for (size_t i = 0; i < got.size(); ++i) {
        got[i] = bf16_to_f32(ho1[i]);
        ref_scaled[i] = ref_w_ones[i] * 2.0f;
        max_abs = std::max(max_abs, std::fabs(got[i] - ref_scaled[i]));
      }
      int nans = 0;
      const double cos = compute_cos_and_check_nans(ref_scaled, got, &nans);
      EXPECT_EQ(nans, 0);
      EXPECT_TRUE(cos >= 0.999);
      EXPECT_TRUE(max_abs < 0.25f);
    }

    // 4) Unaligned A (+2B offset) fallback test for M=40 (verifies no misaligned address fault)
    if (M == 40) {
      void* da_unaligned = static_cast<uint8_t*>(da) + 2;
      std::vector<uint16_t> ha_shift(M * K + 1, 0u);
      for (int i = 0; i < M * K; ++i) ha_shift[i + 1] = ha[i];
      EXPECT_EQ(cudaMemcpy(da, ha_shift.data(), ha_shift.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      LaserKernelShapeMetaC meta{};
      laser_kernel_shape_meta_init(&meta);
      meta.M = M;
      meta.N = N;
      meta.K = K;
      meta.precision_mode = LASER_PRECISION_MXFP8;
      meta.sf_layout = LASER_SF_LINEAR;
      meta.use_pdl = 1;
      uint64_t ins[3] = {reinterpret_cast<uint64_t>(da_unaligned), reinterpret_cast<uint64_t>(db_fp8),
                         reinterpret_cast<uint64_t>(dsf_mx)};
      uint64_t o1[1] = {reinterpret_cast<uint64_t>(dout1)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_w8a16_skinny_sm120", ins, 3, o1, 1, &meta, 0),
                LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(ho1[i]);
      int nans = 0;
      const double cos = compute_cos_and_check_nans(ref_w_ones, got, &nans);
      EXPECT_EQ(nans, 0);
      EXPECT_TRUE(cos >= 0.999);
    }

    cudaFree(da);
    cudaFree(dout1);
    cudaFree(dout2);
  }

  cudaFree(db_bf16);
  cudaFree(db_fp8);
  cudaFree(dsf_mx);
  cudaFree(db_fp4);
  cudaFree(dsf_fp4);
  std::printf("  m16_mma M-tiling (1..64 BF16/W8A16/W4A16 + unaligned fallback) PASSED\n");
}

void test_cuda_pdl_multistage_chains() {
  std::printf("[CUDA] test_cuda_pdl_multistage_chains...\n");

  // Chain A: fused_qkv_rope_split -> flash_attn_split_kv (pdl=1 vs pdl=0)
  {
    const int B = 1, S = 40, Hq = 32, Hkv = 32, D = 48;
    const size_t qkv_elems = static_cast<size_t>(B) * S * (Hq + 2 * Hkv) * D;
    const size_t q_elems = static_cast<size_t>(B) * Hq * S * D;
    const size_t cs_elems = static_cast<size_t>(S) * (D / 2);
    std::vector<uint16_t> hqkv(qkv_elems), hcos(cs_elems), hsin(cs_elems), hbias((Hq + 2 * Hkv) * D);
    for (size_t i = 0; i < qkv_elems; ++i) {
      hqkv[i] = f32_to_bf16(0.2f * std::sin(0.017f * static_cast<float>(i)));
    }
    for (size_t i = 0; i < hbias.size(); ++i) {
      hbias[i] = f32_to_bf16(0.03f * std::cos(0.05f * static_cast<float>(i)));
    }
    for (int s = 0; s < S; ++s) {
      for (int d = 0; d < D / 2; ++d) {
        const float ang = 0.03f * static_cast<float>(s) / std::pow(10000.0f, 2.0f * d / D);
        hcos[s * (D / 2) + d] = f32_to_bf16(std::cos(ang));
        hsin[s * (D / 2) + d] = f32_to_bf16(std::sin(ang));
      }
    }
    void *dqkv = nullptr, *dcos = nullptr, *dsin = nullptr, *dbias = nullptr;
    void *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout0 = nullptr, *dout1 = nullptr;
    EXPECT_EQ(cudaMalloc(&dqkv, qkv_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dcos, cs_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsin, cs_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dbias, hbias.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dq, q_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dk, q_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dv, q_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout0, q_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout1, q_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dqkv, hqkv.data(), qkv_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dcos, hcos.data(), cs_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsin, hsin.data(), cs_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), hbias.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    auto run_chain = [&](int pdl, void* dout) {
      EXPECT_EQ(cudaMemset(dq, 0x7f, q_elems * 2), cudaSuccess);
      EXPECT_EQ(cudaMemset(dk, 0x7f, q_elems * 2), cudaSuccess);
      EXPECT_EQ(cudaMemset(dv, 0x7f, q_elems * 2), cudaSuccess);
      LaserKernelShapeMetaC rm{};
      laser_kernel_shape_meta_init(&rm);
      rm.batch = B;
      rm.seq_len = S;
      rm.q_heads = Hq;
      rm.kv_heads = Hkv;
      rm.head_dim = D;
      rm.d_rot = D;
      rm.has_bias = 1;
      rm.layout_bhsd = 1;
      rm.use_pdl = pdl;
      uint64_t r_ins[4] = {reinterpret_cast<uint64_t>(dqkv), reinterpret_cast<uint64_t>(dcos),
                           reinterpret_cast<uint64_t>(dsin), reinterpret_cast<uint64_t>(dbias)};
      uint64_t r_outs[3] = {reinterpret_cast<uint64_t>(dq), reinterpret_cast<uint64_t>(dk),
                            reinterpret_cast<uint64_t>(dv)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_fused_qkv_rope_split_sm120", r_ins, 4, r_outs, 3, &rm, 0),
                LASER_STATUS_OK);

      LaserKernelShapeMetaC am{};
      laser_kernel_shape_meta_init(&am);
      am.batch = B;
      am.q_tokens = S;
      am.kv_tokens = S;
      am.kv_stride = S;
      am.q_heads = Hq;
      am.kv_heads = Hkv;
      am.head_dim = D;
      am.scale = 1.0f / std::sqrt(static_cast<float>(D));
      am.is_bf16 = 1;
      am.causal = 0;
      am.layout_bhsd = 1;
      am.use_pdl = pdl;
      uint64_t a_ins[3] = {reinterpret_cast<uint64_t>(dq), reinterpret_cast<uint64_t>(dk),
                           reinterpret_cast<uint64_t>(dv)};
      uint64_t a_outs[1] = {reinterpret_cast<uint64_t>(dout)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_flash_attn_split_kv_sm120", a_ins, 3, a_outs, 1, &am, 0),
                LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    };

    run_chain(0, dout0);
    run_chain(1, dout1);
    std::vector<uint16_t> ho0(q_elems), ho1(q_elems), ho2(q_elems);
    EXPECT_EQ(cudaMemcpy(ho0.data(), dout0, q_elems * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, q_elems * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    run_chain(1, dout0);
    EXPECT_EQ(cudaMemcpy(ho2.data(), dout0, q_elems * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), q_elems * 2) == 0);
    std::vector<float> f0(q_elems), f1(q_elems);
    for (size_t i = 0; i < q_elems; ++i) {
      f0[i] = bf16_to_f32(ho0[i]);
      f1[i] = bf16_to_f32(ho1[i]);
    }
    int nans = 0;
    const double cos = compute_cos_and_check_nans(f0, f1, &nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos >= 0.9999);

    cudaFree(dqkv); cudaFree(dcos); cudaFree(dsin); cudaFree(dbias);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout0); cudaFree(dout1);
  }

  // Chain B: fused_layernorm_quant (MXFP8 swizzled_128x4) -> mxfp8_epilogue_gemm (pdl=1 vs pdl=0)
  // Plus Chain C: fused_act_quant (SiLU*up -> MXFP8 swizzled_128x4) -> mxfp8_epilogue_gemm
  {
    const int M = 40, N = 256, K = 256;
    const size_t x_elems = static_cast<size_t>(M) * K;
    const size_t sf_k_tiles = ((K / 32) + 3) / 4;
    const size_t sf_m_tiles = (M + 127) / 128;
    const size_t sfa_bytes = sf_m_tiles * sf_k_tiles * 512;
    const size_t sfb_bytes = ((N + 127) / 128) * sf_k_tiles * 512;

    std::vector<uint16_t> hx(x_elems), hup(x_elems), hgamma(K), hbeta(K);
    for (size_t i = 0; i < x_elems; ++i) {
      hx[i] = f32_to_bf16(0.35f * std::sin(0.023f * static_cast<float>(i)));
      hup[i] = f32_to_bf16(0.45f * std::cos(0.019f * static_cast<float>(i)));
    }
    for (int k = 0; k < K; ++k) {
      hgamma[k] = f32_to_bf16(1.0f + 0.05f * std::sin(0.1f * static_cast<float>(k)));
      hbeta[k] = f32_to_bf16(0.02f * std::cos(0.07f * static_cast<float>(k)));
    }
    // B_fp8 = 0x38 (1.0f), SFB = 127 (1.0f)
    std::vector<uint8_t> hb_fp8(N * K, 0x38u);
    std::vector<uint8_t> hsfb(sfb_bytes, 127u);

    void *dx = nullptr, *dup = nullptr, *dgamma = nullptr, *dbeta = nullptr;
    void *daq = nullptr, *dsfa = nullptr, *db = nullptr, *dsfb = nullptr;
    void *dout0 = nullptr, *dout1 = nullptr;
    EXPECT_EQ(cudaMalloc(&dx, x_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dup, x_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dgamma, K * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dbeta, K * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&daq, x_elems), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsfa, sfa_bytes), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&db, hb_fp8.size()), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsfb, sfb_bytes), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout0, M * N * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout1, M * N * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dx, hx.data(), x_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dup, hup.data(), x_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dgamma, hgamma.data(), K * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dbeta, hbeta.data(), K * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(db, hb_fp8.data(), hb_fp8.size(), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsfb, hsfb.data(), sfb_bytes, cudaMemcpyHostToDevice), cudaSuccess);

    auto run_ln_gemm = [&](int pdl, void* dout) {
      EXPECT_EQ(cudaMemset(daq, 0x7f, x_elems), cudaSuccess);   // poison FP8 NaN bytes before producer
      EXPECT_EQ(cudaMemset(dsfa, 0xff, sfa_bytes), cudaSuccess);
      LaserKernelShapeMetaC nm{};
      laser_kernel_shape_meta_init(&nm);
      nm.M = M;
      nm.K = K;
      nm.eps = 1e-5f;
      nm.has_norm_w = 1;
      nm.has_bias = 1;
      nm.precision_mode = LASER_PRECISION_MXFP8;
      nm.sf_layout = LASER_SF_SWIZZLED_128X4;
      nm.use_pdl = pdl;
      uint64_t n_ins[3] = {reinterpret_cast<uint64_t>(dx), reinterpret_cast<uint64_t>(dgamma),
                           reinterpret_cast<uint64_t>(dbeta)};
      uint64_t n_outs[2] = {reinterpret_cast<uint64_t>(daq), reinterpret_cast<uint64_t>(dsfa)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_fused_layernorm_quant_sm120", n_ins, 3, n_outs, 2, &nm, 0),
                LASER_STATUS_OK);

      LaserKernelShapeMetaC gm{};
      laser_kernel_shape_meta_init(&gm);
      gm.M = M;
      gm.N = N;
      gm.K = K;
      gm.mxfp8_inputs = 1;
      gm.precision_mode = LASER_PRECISION_MXFP8;
      gm.sf_layout = LASER_SF_SWIZZLED_128X4;
      gm.use_pdl = pdl;
      uint64_t g_ins[4] = {reinterpret_cast<uint64_t>(daq), reinterpret_cast<uint64_t>(db),
                           reinterpret_cast<uint64_t>(dsfa), reinterpret_cast<uint64_t>(dsfb)};
      uint64_t g_outs[1] = {reinterpret_cast<uint64_t>(dout)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_mxfp8_epilogue_gemm_sm120", g_ins, 4, g_outs, 1, &gm, 0),
                LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    };

    run_ln_gemm(0, dout0);
    run_ln_gemm(1, dout1);
    std::vector<uint16_t> ho0(M * N), ho1(M * N), ho2(M * N);
    EXPECT_EQ(cudaMemcpy(ho0.data(), dout0, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    run_ln_gemm(1, dout0);
    EXPECT_EQ(cudaMemcpy(ho2.data(), dout0, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), M * N * 2) == 0);
    std::vector<float> f0(M * N), f1(M * N);
    for (size_t i = 0; i < f0.size(); ++i) {
      f0[i] = bf16_to_f32(ho0[i]);
      f1[i] = bf16_to_f32(ho1[i]);
    }
    int nans = 0;
    const double cos_ln = compute_cos_and_check_nans(f0, f1, &nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos_ln >= 0.9999);

    auto run_act_gemm = [&](int pdl, void* dout) {
      EXPECT_EQ(cudaMemset(daq, 0x7f, x_elems), cudaSuccess);
      EXPECT_EQ(cudaMemset(dsfa, 0xff, sfa_bytes), cudaSuccess);
      LaserKernelShapeMetaC am{};
      laser_kernel_shape_meta_init(&am);
      am.M = M;
      am.N = K;
      am.act_kind = 0;
      am.precision_mode = LASER_PRECISION_MXFP8;
      am.sf_layout = LASER_SF_SWIZZLED_128X4;
      am.use_pdl = pdl;
      uint64_t a_ins[2] = {reinterpret_cast<uint64_t>(dx), reinterpret_cast<uint64_t>(dup)};
      uint64_t a_outs[2] = {reinterpret_cast<uint64_t>(daq), reinterpret_cast<uint64_t>(dsfa)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_fused_act_quant_sm120", a_ins, 2, a_outs, 2, &am, 0),
                LASER_STATUS_OK);

      LaserKernelShapeMetaC gm{};
      laser_kernel_shape_meta_init(&gm);
      gm.M = M;
      gm.N = N;
      gm.K = K;
      gm.mxfp8_inputs = 1;
      gm.precision_mode = LASER_PRECISION_MXFP8;
      gm.sf_layout = LASER_SF_SWIZZLED_128X4;
      gm.use_pdl = pdl;
      uint64_t g_ins[4] = {reinterpret_cast<uint64_t>(daq), reinterpret_cast<uint64_t>(db),
                           reinterpret_cast<uint64_t>(dsfa), reinterpret_cast<uint64_t>(dsfb)};
      uint64_t g_outs[1] = {reinterpret_cast<uint64_t>(dout)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_mxfp8_epilogue_gemm_sm120", g_ins, 4, g_outs, 1, &gm, 0),
                LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    };

    run_act_gemm(0, dout0);
    run_act_gemm(1, dout1);
    EXPECT_EQ(cudaMemcpy(ho0.data(), dout0, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    for (size_t i = 0; i < f0.size(); ++i) {
      f0[i] = bf16_to_f32(ho0[i]);
      f1[i] = bf16_to_f32(ho1[i]);
    }
    nans = 0;
    const double cos_act = compute_cos_and_check_nans(f0, f1, &nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos_act >= 0.9999);

    cudaFree(dx); cudaFree(dup); cudaFree(dgamma); cudaFree(dbeta);
    cudaFree(daq); cudaFree(dsfa); cudaFree(db); cudaFree(dsfb);
    cudaFree(dout0); cudaFree(dout1);
  }
  std::printf("  PDL multi-stage chains (QKV+RoPE->Attn, LN+Quant->MXFP8, Act+Quant->MXFP8) PASSED\n");
}

void test_cuda_shortq_d48_and_nonaligned_gemm_determinism() {
  std::printf("[CUDA] test_cuda_shortq_d48_and_nonaligned_gemm_determinism...\n");

  // 1) FlashAttention head_dim=48, Q=40, KV in {40, 130}, bhsd in {0, 1}, causal in {0, 1}
  struct AttnCase {
    int Q, KV, Hq, Hkv, D, causal, bhsd;
  };
  const AttnCase cases[] = {
      {40, 40, 32, 32, 48, 0, 1},
      {40, 40, 32, 32, 48, 1, 0},
      {40, 130, 32, 32, 48, 0, 1},
      {40, 130, 32, 8, 48, 0, 0},
  };
  for (const auto& c : cases) {
    const int B = 1;
    const size_t q_elems = static_cast<size_t>(B) * c.Hq * c.Q * c.D;
    const size_t kv_elems = static_cast<size_t>(B) * c.Hkv * c.KV * c.D;
    std::vector<uint16_t> hq(q_elems), hk(kv_elems), hv(kv_elems);
    for (size_t i = 0; i < q_elems; ++i) hq[i] = f32_to_bf16(0.25f * std::sin(0.031f * i));
    for (size_t i = 0; i < kv_elems; ++i) {
      hk[i] = f32_to_bf16(0.25f * std::cos(0.029f * i));
      hv[i] = f32_to_bf16(0.20f * std::sin(0.041f * i));
    }
    auto q_idx = [&](int b, int h, int s, int d) -> size_t {
      return c.bhsd ? (((static_cast<size_t>(b) * c.Hq + h) * c.Q + s) * c.D + d)
                    : (((static_cast<size_t>(b) * c.Q + s) * c.Hq + h) * c.D + d);
    };
    auto kv_idx = [&](int b, int hkv, int s, int d) -> size_t {
      return c.bhsd ? (((static_cast<size_t>(b) * c.Hkv + hkv) * c.KV + s) * c.D + d)
                    : (((static_cast<size_t>(b) * c.KV + s) * c.Hkv + hkv) * c.D + d);
    };
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.D));
    const int G = c.Hq / c.Hkv;
    std::vector<float> ref(q_elems, 0.0f);
    for (int b = 0; b < B; ++b) {
      for (int h = 0; h < c.Hq; ++h) {
        const int hkv = h / G;
        for (int qs = 0; qs < c.Q; ++qs) {
          const int q_pos = (c.KV - c.Q) + qs;
          const int kmax = c.causal ? std::min(c.KV, q_pos + 1) : c.KV;
          std::vector<float> sc(kmax);
          float mx = -1e30f;
          for (int ks = 0; ks < kmax; ++ks) {
            float dot = 0.0f;
            for (int d = 0; d < c.D; ++d) {
              dot += bf16_to_f32(hq[q_idx(b, h, qs, d)]) * bf16_to_f32(hk[kv_idx(b, hkv, ks, d)]);
            }
            sc[ks] = dot * scale;
            mx = std::max(mx, sc[ks]);
          }
          float sum_p = 0.0f;
          for (int ks = 0; ks < kmax; ++ks) {
            sc[ks] = std::exp(sc[ks] - mx);
            sum_p += sc[ks];
          }
          const float inv_l = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
          for (int d = 0; d < c.D; ++d) {
            float acc = 0.0f;
            for (int ks = 0; ks < kmax; ++ks) acc += sc[ks] * bf16_to_f32(hv[kv_idx(b, hkv, ks, d)]);
            ref[q_idx(b, h, qs, d)] = acc * inv_l;
          }
        }
      }
    }

    void *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout1 = nullptr, *dout2 = nullptr;
    EXPECT_EQ(cudaMalloc(&dq, q_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dk, kv_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dv, kv_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout1, q_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout2, q_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dq, hq.data(), q_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dk, hk.data(), kv_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dv, hv.data(), kv_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC meta{};
    laser_kernel_shape_meta_init(&meta);
    meta.batch = B;
    meta.q_tokens = c.Q;
    meta.kv_tokens = c.KV;
    meta.kv_stride = c.KV;
    meta.q_heads = c.Hq;
    meta.kv_heads = c.Hkv;
    meta.head_dim = c.D;
    meta.scale = scale;
    meta.is_bf16 = 1;
    meta.causal = c.causal;
    meta.layout_bhsd = c.bhsd;
    meta.use_pdl = 1;

    uint64_t ins[3] = {reinterpret_cast<uint64_t>(dq), reinterpret_cast<uint64_t>(dk),
                       reinterpret_cast<uint64_t>(dv)};
    uint64_t o1[1] = {reinterpret_cast<uint64_t>(dout1)};
    uint64_t o2[1] = {reinterpret_cast<uint64_t>(dout2)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_flash_attn_split_kv_sm120", ins, 3, o1, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_flash_attn_split_kv_sm120", ins, 3, o2, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> ho1(q_elems), ho2(q_elems);
    EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, q_elems * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho2.data(), dout2, q_elems * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), q_elems * 2) == 0);
    std::vector<float> got(q_elems);
    for (size_t i = 0; i < q_elems; ++i) got[i] = bf16_to_f32(ho1[i]);
    int nans = 0;
    const double cos = compute_cos_and_check_nans(ref, got, &nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos >= 0.999);

    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout1); cudaFree(dout2);
  }

  // 2) Non-16-aligned GEMM shapes (M=40, K=132, N=132 / N=1536) and (M=40, K=1024, N=132) + multi-stream run1 == run2
  struct GemmShape { int M, N, K; };
  const GemmShape gshapes[] = {{40, 132, 132}, {40, 1536, 132}, {40, 132, 1024}};
  for (const auto& g : gshapes) {
    std::vector<uint16_t> ha(g.M * g.K), hb(g.N * g.K);
    for (size_t i = 0; i < ha.size(); ++i) ha[i] = f32_to_bf16(0.15f * std::sin(0.021f * i));
    for (size_t i = 0; i < hb.size(); ++i) hb[i] = f32_to_bf16(0.15f * std::cos(0.017f * i));
    std::vector<float> ref(g.M * g.N, 0.0f);
    for (int m = 0; m < g.M; ++m) {
      for (int n = 0; n < g.N; ++n) {
        float acc = 0.0f;
        for (int k = 0; k < g.K; ++k) {
          acc += bf16_to_f32(ha[static_cast<size_t>(m) * g.K + k]) *
                 bf16_to_f32(hb[static_cast<size_t>(n) * g.K + k]);
        }
        ref[static_cast<size_t>(m) * g.N + n] = acc;
      }
    }
    void *da = nullptr, *db = nullptr, *dout1 = nullptr, *dout2 = nullptr;
    EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&db, hb.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout1, static_cast<size_t>(g.M) * g.N * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout2, static_cast<size_t>(g.M) * g.N * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC meta{};
    laser_kernel_shape_meta_init(&meta);
    meta.M = g.M;
    meta.N = g.N;
    meta.K = g.K;
    meta.precision_mode = LASER_PRECISION_BF16;
    meta.use_pdl = 1;
    uint64_t ins[2] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db)};
    uint64_t o1[1] = {reinterpret_cast<uint64_t>(dout1)};
    uint64_t o2[1] = {reinterpret_cast<uint64_t>(dout2)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, 2, o1, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, 2, o2, 1, &meta, 1),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> ho1(g.M * g.N), ho2(g.M * g.N);
    EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, g.M * g.N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho2.data(), dout2, g.M * g.N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), g.M * g.N * 2) == 0);
    std::vector<float> got(g.M * g.N);
    for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(ho1[i]);
    int nans = 0;
    const double cos = compute_cos_and_check_nans(ref, got, &nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos >= 0.999);

    cudaFree(da); cudaFree(db); cudaFree(dout1); cudaFree(dout2);
  }
  std::printf("  short-Q D=48 attention & non-16-aligned GEMM determinism PASSED\n");
}

void test_cuda_bf16_nobias_residual_and_fusion_hooks() {
  // 1) BF16 GEMM with has_bias=0, has_residual=1, epilogue=RESIDUAL_ADD (m16_mma_bf16_bk_kernel + hal_runtime indexing)
  {
    const int M = 40, N = 256, K = 256;
    std::vector<uint16_t> ha(M * K), hb(N * K), hres(M * N);
    for (size_t i = 0; i < ha.size(); ++i) ha[i] = f32_to_bf16(0.25f * std::sin(0.019f * i));
    for (size_t i = 0; i < hb.size(); ++i) hb[i] = f32_to_bf16(0.25f * std::cos(0.013f * i));
    for (size_t i = 0; i < hres.size(); ++i) hres[i] = f32_to_bf16(0.5f + 0.1f * std::sin(0.031f * i));

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
          acc += bf16_to_f32(ha[static_cast<size_t>(m) * K + k]) *
                 bf16_to_f32(hb[static_cast<size_t>(n) * K + k]);
        }
        ref[static_cast<size_t>(m) * N + n] = acc + bf16_to_f32(hres[static_cast<size_t>(m) * N + n]);
      }
    }

    void *da = nullptr, *db = nullptr, *dres = nullptr, *dout = nullptr;
    EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&db, hb.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dres, hres.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout, hres.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dres, hres.data(), hres.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC meta{};
    laser_kernel_shape_meta_init(&meta);
    meta.M = M;
    meta.N = N;
    meta.K = K;
    meta.precision_mode = LASER_PRECISION_BF16;
    meta.epilogue = LASER_EPILOGUE_RESIDUAL_ADD;
    meta.has_bias = 0;
    meta.has_residual = 1;
    meta.use_pdl = 1;
    uint64_t ins[3] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db),
                       reinterpret_cast<uint64_t>(dres)};
    uint64_t outs[1] = {reinterpret_cast<uint64_t>(dout)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, 3, outs, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> ho(M * N);
    EXPECT_EQ(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    std::vector<float> got(M * N);
    for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(ho[i]);
    int nans = 0;
    const double cos = compute_cos_and_check_nans(ref, got, &nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos >= 0.999);
    cudaFree(da); cudaFree(db); cudaFree(dres); cudaFree(dout);
  }

  // 2) tile_config=3 Gate+Up->SwiGLU with has_norm=0, has_ada=0 (inputs=[x, w_gate_up])
  {
    const int M = 16, N = 64, K = 128;
    std::vector<uint16_t> hx(M * K), hw(2 * N * K);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16(0.2f * std::sin(0.025f * i));
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = f32_to_bf16(0.2f * std::cos(0.017f * i));

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float g = 0.0f, u = 0.0f;
        for (int k = 0; k < K; ++k) {
          const float xv = bf16_to_f32(hx[static_cast<size_t>(m) * K + k]);
          g += xv * bf16_to_f32(hw[static_cast<size_t>(n) * K + k]);
          u += xv * bf16_to_f32(hw[static_cast<size_t>(N + n) * K + k]);
        }
        const float sg = g / (1.0f + std::exp(-g));
        ref[static_cast<size_t>(m) * N + n] = sg * u;
      }
    }

    void *dx = nullptr, *dw = nullptr, *dout = nullptr;
    EXPECT_EQ(cudaMalloc(&dx, hx.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dw, hw.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout, ref.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC meta{};
    laser_kernel_shape_meta_init(&meta);
    meta.M = M;
    meta.N = N;
    meta.K = K;
    meta.tile_config = 3;
    meta.has_norm_w = 0;
    meta.has_ada_shift = 0;
    meta.has_ada_scale = 0;
    meta.precision_mode = LASER_PRECISION_BF16;
    meta.use_pdl = 1;
    uint64_t ins[2] = {reinterpret_cast<uint64_t>(dx), reinterpret_cast<uint64_t>(dw)};
    uint64_t outs[1] = {reinterpret_cast<uint64_t>(dout)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, 2, outs, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> ho(M * N);
    EXPECT_EQ(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    std::vector<float> got(M * N);
    for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(ho[i]);
    int nans = 0;
    const double cos = compute_cos_and_check_nans(ref, got, &nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos >= 0.999);
    cudaFree(dx); cudaFree(dw); cudaFree(dout);
  }

  // 3) LASER_ELEM_AXPBY (op=axpby: alpha * x + beta * y)
  {
    const int M = 16, K = 128;
    std::vector<uint16_t> hx(M * K), hy(M * K);
    std::vector<float> ref(M * K);
    const float alpha = 0.25f, beta = -0.75f;
    for (int i = 0; i < M * K; ++i) {
      hx[i] = f32_to_bf16(0.5f * std::sin(0.03f * i));
      hy[i] = f32_to_bf16(0.4f * std::cos(0.02f * i));
      ref[i] = alpha * bf16_to_f32(hx[i]) + beta * bf16_to_f32(hy[i]);
    }
    void *dx = nullptr, *dy = nullptr, *dout = nullptr;
    EXPECT_EQ(cudaMalloc(&dx, hx.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dy, hy.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout, ref.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dy, hy.data(), hy.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC meta{};
    laser_kernel_shape_meta_init(&meta);
    meta.M = M;
    meta.K = K;
    meta.op_kind = laser_hal::LASER_ELEM_AXPBY;
    meta.alpha = alpha;
    meta.scalar_b = beta;
    meta.dtype_in = LASER_DTYPE_BF16;
    meta.dtype_out = LASER_DTYPE_BF16;
    meta.use_pdl = 1;
    uint64_t ins[2] = {reinterpret_cast<uint64_t>(dx), reinterpret_cast<uint64_t>(dy)};
    uint64_t outs[1] = {reinterpret_cast<uint64_t>(dout)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_elem_generic_sm120", ins, 2, outs, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> ho(M * K);
    EXPECT_EQ(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    std::vector<float> got(M * K);
    for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(ho[i]);
    int nans = 0;
    const double cos = compute_cos_and_check_nans(ref, got, &nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos >= 0.9999);
    cudaFree(dx); cudaFree(dy); cudaFree(dout);
  }
  std::printf("  BF16 no-bias residual GEMM, tile_config=3 no-norm SwiGLU, and axpby PASSED\n");
}

void test_cuda_perf_hotspots_correctness_and_det() {
  // 1) patch_conv out_nchw=1, dtype_out=FP32 with bias + pos_add (im2col + cublasLt + post kernel)
  {
    const int B = 2, C = 3, OC = 64, H = 28, W = 28, P = 14;
    const int OH = H / P, OW = W / P, NP = OH * OW, K = C * P * P;
    std::vector<uint16_t> hin(B * C * H * W), hw(OC * K);
    std::vector<float> hbias(OC), hpos(B * OC * NP), ref(B * OC * NP, 0.0f);
    for (size_t i = 0; i < hin.size(); ++i) hin[i] = f32_to_bf16(0.2f * std::sin(0.013f * i));
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = f32_to_bf16(0.15f * std::cos(0.017f * i));
    for (int oc = 0; oc < OC; ++oc) hbias[oc] = 0.05f * std::sin(0.1f * oc);
    for (size_t i = 0; i < hpos.size(); ++i) hpos[i] = 0.03f * std::cos(0.07f * i);

    for (int b = 0; b < B; ++b) {
      for (int oc = 0; oc < OC; ++oc) {
        for (int oh = 0; oh < OH; ++oh) {
          for (int ow = 0; ow < OW; ++ow) {
            float acc = hbias[oc];
            for (int ic = 0; ic < C; ++ic) {
              for (int dh = 0; dh < P; ++dh) {
                for (int dw = 0; dw < P; ++dw) {
                  const int ih = oh * P + dh, iw = ow * P + dw;
                  const int in_idx = ((b * C + ic) * H + ih) * W + iw;
                  const int w_idx = (oc * C + ic) * (P * P) + dh * P + dw;
                  acc += bf16_to_f32(hin[in_idx]) * bf16_to_f32(hw[w_idx]);
                }
              }
            }
            const int out_idx = (b * OC + oc) * NP + oh * OW + ow;
            ref[out_idx] = acc + hpos[out_idx];
          }
        }
      }
    }

    void *din = nullptr, *dw = nullptr, *dbias = nullptr, *dpos = nullptr, *dout = nullptr;
    EXPECT_EQ(cudaMalloc(&din, hin.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dw, hw.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dbias, hbias.size() * 4), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dpos, hpos.size() * 4), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout, ref.size() * 4), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(din, hin.data(), hin.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), hbias.size() * 4, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dpos, hpos.data(), hpos.size() * 4, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC meta{};
    laser_kernel_shape_meta_init(&meta);
    meta.batch = B;
    meta.in_c = C;
    meta.out_c = OC;
    meta.in_h = H;
    meta.in_w = W;
    meta.kt = 1;
    meta.kh = P;
    meta.kw = P;
    meta.out_h = OH;
    meta.out_w = OW;
    meta.is_chw = 1;
    meta.out_nchw = 1;
    meta.has_bias = 1;
    meta.has_residual = 1;
    meta.dtype_in = LASER_DTYPE_BF16;
    meta.dtype_out = LASER_DTYPE_FP32;
    meta.use_pdl = 1;
    uint64_t ins[4] = {reinterpret_cast<uint64_t>(din), reinterpret_cast<uint64_t>(dw),
                       reinterpret_cast<uint64_t>(dbias), reinterpret_cast<uint64_t>(dpos)};
    uint64_t outs[1] = {reinterpret_cast<uint64_t>(dout)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_patch_conv_sm120", ins, 4, outs, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> got(ref.size());
    EXPECT_EQ(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost), cudaSuccess);
    int nans = 0;
    const double cos = compute_cos_and_check_nans(ref, got, &nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos >= 0.9999);
    cudaFree(din); cudaFree(dw); cudaFree(dbias); cudaFree(dpos); cudaFree(dout);
  }

  // 2) curated_prefill_attn_sm120 head_dim=256 causal + splitkv D=256 single-kernel arrival reset
  {
    const int B = 1, Hq = 8, Hkv = 1, D = 256;
    const int Qp = 96;
    std::vector<uint16_t> hq(B * Qp * Hq * D), hk(B * Qp * Hkv * D), hv(B * Qp * Hkv * D);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = f32_to_bf16(0.25f * std::sin(0.011f * i));
    for (size_t i = 0; i < hk.size(); ++i) hk[i] = f32_to_bf16(0.25f * std::cos(0.017f * i));
    for (size_t i = 0; i < hv.size(); ++i) hv[i] = f32_to_bf16(0.25f * std::sin(0.023f * i));

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<float> ref_p(B * Qp * Hq * D, 0.0f);
    for (int q = 0; q < Qp; ++q) {
      for (int h = 0; h < Hq; ++h) {
        float mx = -1e30f;
        std::vector<float> sc(q + 1);
        for (int k = 0; k <= q; ++k) {
          float s = 0.0f;
          for (int d = 0; d < D; ++d) {
            s += bf16_to_f32(hq[(q * Hq + h) * D + d]) * bf16_to_f32(hk[k * D + d]);
          }
          sc[k] = s * scale;
          mx = std::max(mx, sc[k]);
        }
        float l = 0.0f;
        for (int k = 0; k <= q; ++k) { sc[k] = std::exp(sc[k] - mx); l += sc[k]; }
        for (int d = 0; d < D; ++d) {
          float o = 0.0f;
          for (int k = 0; k <= q; ++k) o += sc[k] * bf16_to_f32(hv[k * D + d]);
          ref_p[(q * Hq + h) * D + d] = o / l;
        }
      }
    }

    void *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
    EXPECT_EQ(cudaMalloc(&dq, hq.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dk, hk.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dv, hv.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout, ref_p.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC meta{};
    laser_kernel_shape_meta_init(&meta);
    meta.batch = B; meta.q_tokens = Qp; meta.kv_tokens = Qp;
    meta.q_heads = Hq; meta.kv_heads = Hkv; meta.head_dim = D;
    meta.causal = 1; meta.is_bf16 = 1; meta.layout_bhsd = 0; meta.use_pdl = 1;
    uint64_t ins[3] = {reinterpret_cast<uint64_t>(dq), reinterpret_cast<uint64_t>(dk),
                       reinterpret_cast<uint64_t>(dv)};
    uint64_t outs[1] = {reinterpret_cast<uint64_t>(dout)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_flash_attn_split_kv_sm120", ins, 3, outs, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> ho(ref_p.size());
    EXPECT_EQ(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    std::vector<float> got(ref_p.size());
    for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(ho[i]);
    int nans = 0;
    const double cos = compute_cos_and_check_nans(ref_p, got, &nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos >= 0.9999);

    // Split-KV decode D=256 (q=10, kv=256, nchunk > 1) run twice to verify arrive_cnt reset + bit-exact det
    const int Qd = 10, Kvd = 256;
    std::vector<uint16_t> hqd(Qd * Hq * D), hkd(Kvd * Hkv * D), hvd(Kvd * Hkv * D);
    for (size_t i = 0; i < hqd.size(); ++i) hqd[i] = f32_to_bf16(0.2f * std::sin(0.015f * i));
    for (size_t i = 0; i < hkd.size(); ++i) hkd[i] = f32_to_bf16(0.2f * std::cos(0.019f * i));
    for (size_t i = 0; i < hvd.size(); ++i) hvd[i] = f32_to_bf16(0.2f * std::sin(0.029f * i));
    std::vector<float> ref_d(Qd * Hq * D, 0.0f);
    for (int q = 0; q < Qd; ++q) {
      for (int h = 0; h < Hq; ++h) {
        float mx = -1e30f;
        std::vector<float> sc(Kvd);
        for (int k = 0; k < Kvd; ++k) {
          float s = 0.0f;
          for (int d = 0; d < D; ++d) s += bf16_to_f32(hqd[(q * Hq + h) * D + d]) * bf16_to_f32(hkd[k * D + d]);
          sc[k] = s * scale;
          mx = std::max(mx, sc[k]);
        }
        float l = 0.0f;
        for (int k = 0; k < Kvd; ++k) { sc[k] = std::exp(sc[k] - mx); l += sc[k]; }
        for (int d = 0; d < D; ++d) {
          float o = 0.0f;
          for (int k = 0; k < Kvd; ++k) o += sc[k] * bf16_to_f32(hvd[k * D + d]);
          ref_d[(q * Hq + h) * D + d] = o / l;
        }
      }
    }
    void *dq2 = nullptr, *dk2 = nullptr, *dv2 = nullptr, *do1 = nullptr, *do2 = nullptr;
    EXPECT_EQ(cudaMalloc(&dq2, hqd.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dk2, hkd.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dv2, hvd.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do1, ref_d.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do2, ref_d.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dq2, hqd.data(), hqd.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dk2, hkd.data(), hkd.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dv2, hvd.data(), hvd.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC md{};
    laser_kernel_shape_meta_init(&md);
    md.batch = B; md.q_tokens = Qd; md.kv_tokens = Kvd;
    md.q_heads = Hq; md.kv_heads = Hkv; md.head_dim = D;
    md.causal = 0; md.is_bf16 = 1; md.layout_bhsd = 0; md.use_pdl = 1;
    uint64_t ins2[3] = {reinterpret_cast<uint64_t>(dq2), reinterpret_cast<uint64_t>(dk2),
                        reinterpret_cast<uint64_t>(dv2)};
    uint64_t o2a[1] = {reinterpret_cast<uint64_t>(do1)};
    uint64_t o2b[1] = {reinterpret_cast<uint64_t>(do2)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_flash_attn_split_kv_sm120", ins2, 3, o2a, 1, &md, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_flash_attn_split_kv_sm120", ins2, 3, o2b, 1, &md, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> hd1(ref_d.size()), hd2(ref_d.size());
    EXPECT_EQ(cudaMemcpy(hd1.data(), do1, hd1.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(hd2.data(), do2, hd2.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(hd1.data(), hd2.data(), hd1.size() * 2) == 0);
    std::vector<float> gd(ref_d.size());
    for (size_t i = 0; i < gd.size(); ++i) gd[i] = bf16_to_f32(hd1[i]);
    int nans_d = 0;
    const double cos_d = compute_cos_and_check_nans(ref_d, gd, &nans_d);
    EXPECT_EQ(nans_d, 0);
    EXPECT_TRUE(cos_d >= 0.9999);

    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
    cudaFree(dq2); cudaFree(dk2); cudaFree(dv2); cudaFree(do1); cudaFree(do2);
  }

  // 3) Split-K BF16 skinny kernel (M=10, N=256, K=256) with bias + residual
  {
    const int M = 10, N = 256, K = 256;
    std::vector<uint16_t> ha(M * K), hb(N * K), hbias(N), hres(M * N);
    for (size_t i = 0; i < ha.size(); ++i) ha[i] = f32_to_bf16(0.2f * std::sin(0.017f * i));
    for (size_t i = 0; i < hb.size(); ++i) hb[i] = f32_to_bf16(0.2f * std::cos(0.013f * i));
    for (int n = 0; n < N; ++n) hbias[n] = f32_to_bf16(0.05f * std::sin(0.09f * n));
    for (size_t i = 0; i < hres.size(); ++i) hres[i] = f32_to_bf16(0.1f * std::cos(0.021f * i));
    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float acc = bf16_to_f32(hbias[n]) + bf16_to_f32(hres[m * N + n]);
        for (int k = 0; k < K; ++k) acc += bf16_to_f32(ha[m * K + k]) * bf16_to_f32(hb[n * K + k]);
        ref[m * N + n] = acc;
      }
    }
    void *da = nullptr, *db = nullptr, *dbias = nullptr, *dres = nullptr, *dout = nullptr;
    EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&db, hb.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dbias, hbias.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dres, hres.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout, ref.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), hbias.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dres, hres.data(), hres.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC meta{};
    laser_kernel_shape_meta_init(&meta);
    meta.M = M; meta.N = N; meta.K = K;
    meta.precision_mode = LASER_PRECISION_BF16;
    meta.epilogue = LASER_EPILOGUE_RESIDUAL_ADD;
    meta.has_bias = 1; meta.has_residual = 1; meta.use_pdl = 1;
    uint64_t ins[4] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db),
                       reinterpret_cast<uint64_t>(dbias), reinterpret_cast<uint64_t>(dres)};
    uint64_t outs[1] = {reinterpret_cast<uint64_t>(dout)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, 4, outs, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> ho(M * N);
    EXPECT_EQ(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    std::vector<float> got(M * N);
    for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(ho[i]);
    int nans = 0;
    const double cos = compute_cos_and_check_nans(ref, got, &nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos >= 0.9999);
    cudaFree(da); cudaFree(db); cudaFree(dbias); cudaFree(dres); cudaFree(dout);
  }

  // 4) M > 64 (M=130) W8A16 (MXFP8) & W4A16 (NVFP4) with sfa=nullptr via uncovered & curated dispatch
  {
    const int M = 130, N = 256, K = 256;
    std::vector<uint16_t> ha(M * K);
    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
      float row_sum = 0.0f;
      for (int k = 0; k < K; ++k) {
        const float v = 0.25f * std::sin(0.07f * static_cast<float>(m) + 0.03f * static_cast<float>(k));
        ha[static_cast<size_t>(m) * K + k] = f32_to_bf16(v);
        row_sum += bf16_to_f32(ha[static_cast<size_t>(m) * K + k]);
      }
      for (int n = 0; n < N; ++n) ref[static_cast<size_t>(m) * N + n] = row_sum;
    }
    std::vector<uint8_t> hb_fp8(N * K, 0x38u);
    std::vector<uint8_t> hsf_mx(N * (K / 32), 127u);
    std::vector<uint8_t> hb_fp4(N * (K / 2), 0x22u);
    std::vector<uint8_t> hsf_fp4(N * (K / 16), 0x38u);

    void *da = nullptr, *db_fp8 = nullptr, *dsf_mx = nullptr, *db_fp4 = nullptr, *dsf_fp4 = nullptr;
    void *dout1 = nullptr, *dout2 = nullptr;
    EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&db_fp8, hb_fp8.size()), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsf_mx, hsf_mx.size()), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&db_fp4, hb_fp4.size()), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsf_fp4, hsf_fp4.size()), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout1, M * N * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout2, M * N * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(db_fp8, hb_fp8.data(), hb_fp8.size(), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsf_mx, hsf_mx.data(), hsf_mx.size(), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(db_fp4, hb_fp4.data(), hb_fp4.size(), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsf_fp4, hsf_fp4.data(), hsf_fp4.size(), cudaMemcpyHostToDevice), cudaSuccess);

    std::vector<uint16_t> ho1(M * N), ho2(M * N);
    std::vector<float> got(M * N);

    // 4a) W8A16 M=130 via uncovered_gemm (sfa=nullptr) and curated_w8a16_skinny
    for (const char* kid : {"laser_cutlass_sm120_uncovered_gemm", "laser_curated_w8a16_skinny_sm120"}) {
      LaserKernelShapeMetaC meta{};
      laser_kernel_shape_meta_init(&meta);
      meta.M = M; meta.N = N; meta.K = K;
      meta.precision_mode = LASER_PRECISION_MXFP8;
      meta.sf_layout = LASER_SF_LINEAR;
      meta.use_pdl = 1;
      uint64_t ins[3] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db_fp8),
                         reinterpret_cast<uint64_t>(dsf_mx)};
      uint64_t o1[1] = {reinterpret_cast<uint64_t>(dout1)};
      uint64_t o2[1] = {reinterpret_cast<uint64_t>(dout2)};
      EXPECT_EQ(laser_hal_dispatch_sm120(kid, ins, 3, o1, 1, &meta, 0), LASER_STATUS_OK);
      EXPECT_EQ(laser_hal_dispatch_sm120(kid, ins, 3, o2, 1, &meta, 0), LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho2.data(), dout2, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), M * N * 2) == 0);
      for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(ho1[i]);
      int nans = 0;
      const double cos = compute_cos_and_check_nans(ref, got, &nans);
      EXPECT_EQ(nans, 0);
      EXPECT_TRUE(cos >= 0.999);
    }

    // 4b) W4A16 M=130 via uncovered_gemm (sfa=nullptr) and curated_w4a16_skinny (BF16 TensorCore)
    std::vector<float> ref_scaled(M * N);
    for (size_t i = 0; i < ref.size(); ++i) ref_scaled[i] = ref[i] * 2.0f;
    for (const char* kid : {"laser_cutlass_sm120_uncovered_gemm", "laser_curated_w4a16_skinny_sm120"}) {
      LaserKernelShapeMetaC meta{};
      laser_kernel_shape_meta_init(&meta);
      meta.M = M; meta.N = N; meta.K = K;
      meta.precision_mode = LASER_PRECISION_NVFP4;
      meta.block_size = 16;
      meta.global_scale = 2.0f;
      meta.sf_layout = LASER_SF_LINEAR;
      meta.use_pdl = 1;
      uint64_t ins[3] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db_fp4),
                         reinterpret_cast<uint64_t>(dsf_fp4)};
      uint64_t o1[1] = {reinterpret_cast<uint64_t>(dout1)};
      uint64_t o2[1] = {reinterpret_cast<uint64_t>(dout2)};
      EXPECT_EQ(laser_hal_dispatch_sm120(kid, ins, 3, o1, 1, &meta, 0), LASER_STATUS_OK);
      EXPECT_EQ(laser_hal_dispatch_sm120(kid, ins, 3, o2, 1, &meta, 0), LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho2.data(), dout2, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), M * N * 2) == 0);
      for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(ho1[i]);
      int nans = 0;
      const double cos = compute_cos_and_check_nans(ref_scaled, got, &nans);
      EXPECT_EQ(nans, 0);
      EXPECT_TRUE(cos >= 0.999);
    }

    cudaFree(da); cudaFree(db_fp8); cudaFree(dsf_mx); cudaFree(db_fp4); cudaFree(dsf_fp4);
    cudaFree(dout1); cudaFree(dout2);
  }

  // 5) FP32 residual / output path (cublasLt BF16->FP32 + fused LayerNorm FP32 residual)
  {
    const int M = 64, K = 1152, N = 1152;
    std::vector<uint16_t> ha(M * K), hb(N * K), hgamma(K), hbeta(K);
    std::vector<float> hres(M * N);
    for (size_t i = 0; i < ha.size(); ++i) ha[i] = f32_to_bf16(0.15f * std::sin(0.013f * i));
    for (size_t i = 0; i < hb.size(); ++i) hb[i] = f32_to_bf16(0.12f * std::cos(0.019f * i));
    for (int k = 0; k < K; ++k) {
      hgamma[k] = f32_to_bf16(1.0f + 0.05f * std::sin(0.03f * k));
      hbeta[k] = f32_to_bf16(0.02f * std::cos(0.07f * k));
    }
    for (size_t i = 0; i < hres.size(); ++i) hres[i] = 0.5f * std::sin(0.011f * i);

    std::vector<float> ref_gemm(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float acc = hres[static_cast<size_t>(m) * N + n];
        for (int k = 0; k < K; ++k) {
          acc += bf16_to_f32(ha[static_cast<size_t>(m) * K + k]) *
                 bf16_to_f32(hb[static_cast<size_t>(n) * K + k]);
        }
        ref_gemm[static_cast<size_t>(m) * N + n] = acc;
      }
    }

    void *da = nullptr, *db = nullptr, *dres = nullptr, *dout = nullptr;
    void *dgamma = nullptr, *dbeta = nullptr, *dres_out = nullptr, *dln_y = nullptr;
    EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&db, hb.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dres, hres.size() * 4), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout, hres.size() * 4), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dgamma, hgamma.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dbeta, hbeta.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dres_out, hres.size() * 4), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dln_y, hres.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dres, hres.data(), hres.size() * 4, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dgamma, hgamma.data(), hgamma.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dbeta, hbeta.data(), hbeta.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC gmeta{};
    laser_kernel_shape_meta_init(&gmeta);
    gmeta.M = M; gmeta.N = N; gmeta.K = K;
    gmeta.precision_mode = LASER_PRECISION_BF16;
    gmeta.epilogue = LASER_EPILOGUE_RESIDUAL_ADD;
    gmeta.has_residual = 1;
    gmeta.dtype_out = LASER_DTYPE_FP32;
    gmeta.use_pdl = 1;
    uint64_t gins[3] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db),
                        reinterpret_cast<uint64_t>(dres)};
    uint64_t gouts[1] = {reinterpret_cast<uint64_t>(dout)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", gins, 3, gouts, 1, &gmeta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> got_gemm(M * N);
    EXPECT_EQ(cudaMemcpy(got_gemm.data(), dout, got_gemm.size() * 4, cudaMemcpyDeviceToHost), cudaSuccess);
    int nans = 0;
    const double cos_gemm = compute_cos_and_check_nans(ref_gemm, got_gemm, &nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos_gemm >= 0.9999);

    // Fused LayerNorm with FP32 residual & FP32 residual_out -> BF16 y_out
    std::vector<float> ref_ro(M * K), ref_y(M * K);
    for (int m = 0; m < M; ++m) {
      float sum = 0.0f;
      for (int k = 0; k < K; ++k) {
        const float v = bf16_to_f32(ha[static_cast<size_t>(m) * K + k]) +
                        hres[static_cast<size_t>(m) * K + k];
        ref_ro[static_cast<size_t>(m) * K + k] = v;
        sum += v;
      }
      const float mean = sum / static_cast<float>(K);
      float var = 0.0f;
      for (int k = 0; k < K; ++k) {
        const float d = ref_ro[static_cast<size_t>(m) * K + k] - mean;
        var += d * d;
      }
      const float inv_std = 1.0f / std::sqrt(var / static_cast<float>(K) + 1e-6f);
      for (int k = 0; k < K; ++k) {
        ref_y[static_cast<size_t>(m) * K + k] =
            ((ref_ro[static_cast<size_t>(m) * K + k] - mean) * inv_std) *
                bf16_to_f32(hgamma[k]) +
            bf16_to_f32(hbeta[k]);
      }
    }
    LaserKernelShapeMetaC nmeta{};
    laser_kernel_shape_meta_init(&nmeta);
    nmeta.M = M; nmeta.K = K;
    nmeta.tile_config = 1;
    nmeta.has_residual = 1;
    nmeta.has_norm_w = 1;
    nmeta.has_bias = 1;
    nmeta.eps = 1e-6f;
    nmeta.precision_mode = LASER_PRECISION_BF16;
    nmeta.dtype_out = LASER_DTYPE_FP32;
    nmeta.use_pdl = 1;
    uint64_t nins[4] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(dres),
                        reinterpret_cast<uint64_t>(dgamma), reinterpret_cast<uint64_t>(dbeta)};
    uint64_t nouts[2] = {reinterpret_cast<uint64_t>(dln_y), reinterpret_cast<uint64_t>(dres_out)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_fused_norm_ada_quant_sm120", nins, 4, nouts, 2, &nmeta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> got_ro(M * K), got_y(M * K);
    std::vector<uint16_t> ho_y(M * K);
    EXPECT_EQ(cudaMemcpy(got_ro.data(), dres_out, got_ro.size() * 4, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho_y.data(), dln_y, ho_y.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    for (size_t i = 0; i < got_y.size(); ++i) got_y[i] = bf16_to_f32(ho_y[i]);
    const double cos_ro = compute_cos_and_check_nans(ref_ro, got_ro, &nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos_ro >= 0.9999);
    const double cos_ln = compute_cos_and_check_nans(ref_y, got_y, &nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos_ln >= 0.9999);

    cudaFree(da); cudaFree(db); cudaFree(dres); cudaFree(dout);
    cudaFree(dgamma); cudaFree(dbeta); cudaFree(dres_out); cudaFree(dln_y);
  }

  // 6) Cluster Split-KV D=256 correctness, determinism & latency check (q=1, kv=544, qh=8, kvh=1, d=256)
  {
    const int B = 1, Q = 1, KV = 544, Hq = 8, Hkv = 1, D = 256;
    std::vector<uint16_t> hq(B * Q * Hq * D), hk(B * KV * Hkv * D), hv(B * KV * Hkv * D);
    for (size_t i = 0; i < hq.size(); ++i) hq[i] = f32_to_bf16(0.2f * std::sin(0.011f * i));
    for (size_t i = 0; i < hk.size(); ++i) hk[i] = f32_to_bf16(0.2f * std::cos(0.017f * i));
    for (size_t i = 0; i < hv.size(); ++i) hv[i] = f32_to_bf16(0.2f * std::sin(0.023f * i));
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<float> ref(B * Q * Hq * D, 0.0f);
    for (int h = 0; h < Hq; ++h) {
      float mx = -1e30f;
      std::vector<float> sc(KV);
      for (int k = 0; k < KV; ++k) {
        float s = 0.0f;
        for (int d = 0; d < D; ++d) s += bf16_to_f32(hq[h * D + d]) * bf16_to_f32(hk[k * D + d]);
        sc[k] = s * scale;
        mx = std::max(mx, sc[k]);
      }
      float l = 0.0f;
      for (int k = 0; k < KV; ++k) { sc[k] = std::exp(sc[k] - mx); l += sc[k]; }
      for (int d = 0; d < D; ++d) {
        float o = 0.0f;
        for (int k = 0; k < KV; ++k) o += sc[k] * bf16_to_f32(hv[k * D + d]);
        ref[h * D + d] = o / l;
      }
    }

    void *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr, *dout2 = nullptr;
    EXPECT_EQ(cudaMalloc(&dq, hq.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dk, hk.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dv, hv.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout, hq.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout2, hq.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC meta{};
    laser_kernel_shape_meta_init(&meta);
    meta.batch = B; meta.q_tokens = Q; meta.kv_tokens = KV;
    meta.q_heads = Hq; meta.kv_heads = Hkv; meta.head_dim = D;
    meta.layout_bhsd = 0; meta.causal = 0; meta.use_pdl = 1;
    uint64_t ins[3] = {reinterpret_cast<uint64_t>(dq), reinterpret_cast<uint64_t>(dk),
                       reinterpret_cast<uint64_t>(dv)};
    uint64_t outs[1] = {reinterpret_cast<uint64_t>(dout)};
    uint64_t outs2[1] = {reinterpret_cast<uint64_t>(dout2)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_flash_attn_split_kv_sm120", ins, 3, outs, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_flash_attn_split_kv_sm120", ins, 3, outs2, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> ho1(hq.size()), ho2(hq.size());
    EXPECT_EQ(cudaMemcpy(ho1.data(), dout, ho1.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho2.data(), dout2, ho2.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), ho1.size() * 2) == 0);
    std::vector<float> got(hq.size());
    for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(ho1[i]);
    int nans = 0;
    const double cos = compute_cos_and_check_nans(ref, got, &nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos >= 0.9999);

    for (int i = 0; i < 10; ++i) {
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_flash_attn_split_kv_sm120", ins, 3, outs, 1, &meta, 0),
                LASER_STATUS_OK);
    }
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    cudaEvent_t ev0, ev1;
    EXPECT_EQ(cudaEventCreate(&ev0), cudaSuccess);
    EXPECT_EQ(cudaEventCreate(&ev1), cudaSuccess);
    EXPECT_EQ(cudaEventRecord(ev0, 0), cudaSuccess);
    for (int i = 0; i < 100; ++i) {
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_flash_attn_split_kv_sm120", ins, 3, outs, 1, &meta, 0),
                LASER_STATUS_OK);
    }
    EXPECT_EQ(cudaEventRecord(ev1, 0), cudaSuccess);
    EXPECT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
    float ms = 0.0f;
    EXPECT_EQ(cudaEventElapsedTime(&ms, ev0, ev1), cudaSuccess);
    const float us_per_call = (ms * 1000.0f) / 100.0f;
    std::printf("  [bench] splitkv (q=1, kv=544, qh=8, kvh=1, d=256): %.2f us/call\n", us_per_call);
    EXPECT_TRUE(us_per_call < 35.0f);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout); cudaFree(dout2);
  }

  // 7) patch_conv K_patch=588 (non-16-aligned 3*14*14) im2col+pad+cublasLt correctness & det
  {
    const int B = 2, C = 3, OC = 64, H = 28, W = 28, P = 14;
    const int OH = H / P, OW = W / P, NP = OH * OW, K_patch = C * P * P;
    std::vector<uint16_t> hin(B * C * H * W), hw(OC * K_patch), hbias(OC);
    for (size_t i = 0; i < hin.size(); ++i) hin[i] = f32_to_bf16(0.25f * std::sin(0.013f * i));
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = f32_to_bf16(0.15f * std::cos(0.019f * i));
    for (int oc = 0; oc < OC; ++oc) hbias[oc] = f32_to_bf16(0.05f * std::sin(0.07f * oc));

    std::vector<float> ref(B * NP * OC, 0.0f);
    for (int b = 0; b < B; ++b) {
      for (int oh = 0; oh < OH; ++oh) {
        for (int ow = 0; ow < OW; ++ow) {
          for (int oc = 0; oc < OC; ++oc) {
            float acc = bf16_to_f32(hbias[oc]);
            for (int c = 0; c < C; ++c) {
              for (int kh_i = 0; kh_i < P; ++kh_i) {
                for (int kw_i = 0; kw_i < P; ++kw_i) {
                  const int ih = oh * P + kh_i;
                  const int iw = ow * P + kw_i;
                  const int in_idx = ((b * C + c) * H + ih) * W + iw;
                  const int k_idx = (c * P + kh_i) * P + kw_i;
                  acc += bf16_to_f32(hin[in_idx]) * bf16_to_f32(hw[oc * K_patch + k_idx]);
                }
              }
            }
            ref[((b * NP + oh * OW + ow) * OC) + oc] = acc;
          }
        }
      }
    }

    void *din = nullptr, *dw = nullptr, *dbias = nullptr, *dout1 = nullptr, *dout2 = nullptr;
    EXPECT_EQ(cudaMalloc(&din, hin.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dw, hw.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dbias, hbias.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout1, ref.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout2, ref.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(din, hin.data(), hin.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), hbias.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC meta{};
    laser_kernel_shape_meta_init(&meta);
    meta.batch = B; meta.in_c = C; meta.out_c = OC;
    meta.in_h = H; meta.in_w = W; meta.kt = 1; meta.kh = P; meta.kw = P;
    meta.out_h = OH; meta.out_w = OW;
    meta.is_chw = 1; meta.out_nchw = 0; meta.has_bias = 1;
    meta.dtype_in = LASER_DTYPE_BF16; meta.dtype_out = LASER_DTYPE_BF16; meta.use_pdl = 1;
    uint64_t ins[3] = {reinterpret_cast<uint64_t>(din), reinterpret_cast<uint64_t>(dw),
                       reinterpret_cast<uint64_t>(dbias)};
    uint64_t o1[1] = {reinterpret_cast<uint64_t>(dout1)};
    uint64_t o2[1] = {reinterpret_cast<uint64_t>(dout2)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_patch_conv_sm120", ins, 3, o1, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_patch_conv_sm120", ins, 3, o2, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> ho1(ref.size()), ho2(ref.size());
    EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, ho1.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho2.data(), dout2, ho2.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), ho1.size() * 2) == 0);
    std::vector<float> got(ref.size());
    for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(ho1[i]);
    int nans = 0;
    const double cos = compute_cos_and_check_nans(ref, got, &nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos >= 0.9999);
    cudaFree(din); cudaFree(dw); cudaFree(dbias); cudaFree(dout1); cudaFree(dout2);
  }

  // 8) Cluster DSMEM Split-K BF16 skinny (M=16, N=1024, K=2048) via uncovered dispatch
  {
    const int M = 16, N = 1024, K = 2048;
    std::vector<uint16_t> ha(M * K), hb(N * K), hbias(N), hres(M * N);
    for (size_t i = 0; i < ha.size(); ++i) ha[i] = f32_to_bf16(0.15f * std::sin(0.013f * i));
    for (size_t i = 0; i < hb.size(); ++i) hb[i] = f32_to_bf16(0.12f * std::cos(0.017f * i));
    for (int n = 0; n < N; ++n) hbias[n] = f32_to_bf16(0.04f * std::sin(0.09f * n));
    for (size_t i = 0; i < hres.size(); ++i) hres[i] = f32_to_bf16(0.1f * std::cos(0.021f * i));
    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float acc = bf16_to_f32(hbias[n]) + bf16_to_f32(hres[m * N + n]);
        for (int k = 0; k < K; ++k) acc += bf16_to_f32(ha[m * K + k]) * bf16_to_f32(hb[n * K + k]);
        ref[m * N + n] = acc;
      }
    }
    void *da = nullptr, *db = nullptr, *dbias = nullptr, *dres = nullptr, *dout1 = nullptr, *dout2 = nullptr;
    EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&db, hb.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dbias, hbias.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dres, hres.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout1, ref.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout2, ref.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), hbias.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dres, hres.data(), hres.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC meta{};
    laser_kernel_shape_meta_init(&meta);
    meta.M = M; meta.N = N; meta.K = K;
    meta.precision_mode = LASER_PRECISION_BF16;
    meta.epilogue = LASER_EPILOGUE_RESIDUAL_ADD;
    meta.has_bias = 1; meta.has_residual = 1; meta.use_pdl = 1;
    uint64_t ins[4] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db),
                       reinterpret_cast<uint64_t>(dbias), reinterpret_cast<uint64_t>(dres)};
    uint64_t o1[1] = {reinterpret_cast<uint64_t>(dout1)};
    uint64_t o2[1] = {reinterpret_cast<uint64_t>(dout2)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, 4, o1, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, 4, o2, 1, &meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> ho1(M * N), ho2(M * N);
    EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, ho1.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho2.data(), dout2, ho2.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), ho1.size() * 2) == 0);
    std::vector<float> got(M * N);
    for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(ho1[i]);
    int nans = 0;
    const double cos = compute_cos_and_check_nans(ref, got, &nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos >= 0.9999);
    cudaFree(da); cudaFree(db); cudaFree(dbias); cudaFree(dres); cudaFree(dout1); cudaFree(dout2);
  }

  // 9) M=130, N=2048, K=2048 W4A16 & W8A16 cp.async kloop64 correctness, det & latency
  {
    const int M = 130, N = 2048, K = 2048;
    std::vector<uint16_t> ha(M * K);
    for (size_t i = 0; i < ha.size(); ++i) ha[i] = f32_to_bf16(0.05f * std::sin(0.013f * i));
    std::vector<uint8_t> hw4(N * (K / 2), 0x22u), hsf4(N * (K / 16), 0x38u);
    std::vector<uint8_t> hw8(N * K, 0x38u), hsf8(N * (K / 32), 127u);
    for (int n = 0; n < N; ++n) {
      if (n & 1) {
        std::fill(hw4.begin() + static_cast<size_t>(n) * (K / 2),
                  hw4.begin() + static_cast<size_t>(n + 1) * (K / 2), 0xaau);
        std::fill(hw8.begin() + static_cast<size_t>(n) * K,
                  hw8.begin() + static_cast<size_t>(n + 1) * K, 0xb8u);
      }
    }
    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
      float row_sum = 0.0f;
      for (int k = 0; k < K; ++k) row_sum += bf16_to_f32(ha[m * K + k]);
      for (int n = 0; n < N; ++n) ref[m * N + n] = (n & 1) ? -row_sum : row_sum;
    }

    void *da = nullptr, *dw4 = nullptr, *dsf4 = nullptr, *dw8 = nullptr, *dsf8 = nullptr, *do1 = nullptr, *do2 = nullptr;
    EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dw4, hw4.size()), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsf4, hsf4.size()), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dw8, hw8.size()), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsf8, hsf8.size()), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do1, ref.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do2, ref.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dw4, hw4.data(), hw4.size(), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsf4, hsf4.data(), hsf4.size(), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dw8, hw8.data(), hw8.size(), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsf8, hsf8.data(), hsf8.size(), cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC meta{};
    laser_kernel_shape_meta_init(&meta);
    meta.M = M; meta.N = N; meta.K = K;
    meta.sf_layout = LASER_SF_LINEAR; meta.mxfp8_inputs = 0; meta.use_pdl = 1;

    for (int mode : {LASER_PRECISION_NVFP4, LASER_PRECISION_MXFP8}) {
      meta.precision_mode = mode;
      const char* kid = (mode == LASER_PRECISION_NVFP4) ? "laser_curated_w4a16_skinny_sm120"
                                                        : "laser_curated_w8a16_skinny_sm120";
      uint64_t ins[3] = {reinterpret_cast<uint64_t>(da),
                         reinterpret_cast<uint64_t>(mode == LASER_PRECISION_NVFP4 ? dw4 : dw8),
                         reinterpret_cast<uint64_t>(mode == LASER_PRECISION_NVFP4 ? dsf4 : dsf8)};
      uint64_t o1[1] = {reinterpret_cast<uint64_t>(do1)};
      uint64_t o2[1] = {reinterpret_cast<uint64_t>(do2)};
      EXPECT_EQ(laser_hal_dispatch_sm120(kid, ins, 3, o1, 1, &meta, 0), LASER_STATUS_OK);
      EXPECT_EQ(laser_hal_dispatch_sm120(kid, ins, 3, o2, 1, &meta, 0), LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<uint16_t> ho1(M * N), ho2(M * N);
      EXPECT_EQ(cudaMemcpy(ho1.data(), do1, ho1.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho2.data(), do2, ho2.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), ho1.size() * 2) == 0);
      std::vector<float> got(M * N);
      for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(ho1[i]);
      int nans = 0;
      const double cos = compute_cos_and_check_nans(ref, got, &nans);
      EXPECT_EQ(nans, 0);
      EXPECT_TRUE(cos >= 0.9999);

      for (int i = 0; i < 5; ++i) EXPECT_EQ(laser_hal_dispatch_sm120(kid, ins, 3, o1, 1, &meta, 0), LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      cudaEvent_t ev0, ev1;
      EXPECT_EQ(cudaEventCreate(&ev0), cudaSuccess);
      EXPECT_EQ(cudaEventCreate(&ev1), cudaSuccess);
      EXPECT_EQ(cudaEventRecord(ev0, 0), cudaSuccess);
      for (int i = 0; i < 50; ++i) EXPECT_EQ(laser_hal_dispatch_sm120(kid, ins, 3, o1, 1, &meta, 0), LASER_STATUS_OK);
      EXPECT_EQ(cudaEventRecord(ev1, 0), cudaSuccess);
      EXPECT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
      float ms = 0.0f;
      EXPECT_EQ(cudaEventElapsedTime(&ms, ev0, ev1), cudaSuccess);
      std::printf("  [bench] M=130 N=2048 K=2048 kloop64 (%s): %.2f us/call (cos=%.6f)\n",
                  mode == LASER_PRECISION_NVFP4 ? "W4A16" : "W8A16", (ms * 1000.0f) / 50.0f, cos);
      cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }
    cudaFree(da); cudaFree(dw4); cudaFree(dsf4); cudaFree(dw8); cudaFree(dsf8); cudaFree(do1); cudaFree(do2);
  }
  std::printf("  perf hotspots (patch_conv NCHW/FP32, D=256 prefill, splitkv, M>64 W8A16/W4A16, FP32 res, BF16 skinny) PASSED\n");
}

void test_cuda_action_loop_and_graph_determinism() {
  std::printf("[CUDA] test_cuda_action_loop_and_graph_determinism...\n");
  // End-to-end 7-opcode bytecode test:
  // GATHER_STEP -> NORM_ADA(RMS) -> GEMM_SKINNY(W4A16 QKV) -> QKV_ROPE_SPLIT ->
  // ATTN_SPLITKV(2-seg ring) -> GEMM_SKINNY(W8A16 O) -> NORM_ADA(LN) ->
  // GEMM_SKINNY(BF16 GateUp) -> ACT_GLU(SwiGLU) -> GEMM_SKINNY(BF16 Down) -> ELEM(AXPBY)
  const int M = 10, D_hid = 128, Hq = 4, Hkv = 1, Dh = 32, FFN = 256;
  const int QKV_N = (Hq + 2 * Hkv) * Dh;  // 192 -> 32-aligned!
  const int KV_seg0 = 32, KV_seg1 = 16, KV_tot = KV_seg0 + KV_seg1;

  auto make_ref_ptr = [](uint16_t slot, uint64_t off = 0ULL) -> ActionPtrRef {
    ActionPtrRef r{};
    r.slot = slot;
    r.byte_offset = off;
    return r;
  };
  const ActionPtrRef NULL_REF = make_ref_ptr(LASER_ACTION_SLOT_NULL, 0ULL);

  // Inputs mapped to slots:
  // IN+0 (slot 2): x [M, D_hid] BF16
  // IN+1 (slot 3): cond_table [2, 2*D_hid] BF16 (2 steps)
  // IN+2 (slot 4): norm_w [D_hid] BF16
  // IN+3 (slot 5): w_qkv [QKV_N, D_hid/2] NVFP4 + sf_qkv via IN+4 (slot 6)
  // IN+5 (slot 7): cos [M, Dh/2], IN+6 (slot 8): sin [M, Dh/2], IN+7 (slot 9): q_norm_w [Dh]
  // IN+8 (slot 10): k_cache0 [KV_seg0, Hkv, Dh], IN+9 (slot 11): v_cache0 [KV_seg0, Hkv, Dh]
  // IN+10 (slot 12): w_o [D_hid, Hq*Dh] MXFP8, IN+11 (slot 13): sf_o
  // IN+12 (slot 14): w_gu [2*FFN, D_hid] BF16, IN+13 (slot 15): w_down [D_hid, FFN] BF16
  // Scratch arena layout inside OUT+1 (slot 259, 4 MiB) or internal workspace:
  // Put intermediate activations inside OUT+1 (arena scratch) at offsets >= 2 MiB (away from [0..256B] barriers & partials)!
  constexpr uint64_t kActBase = 2ULL * 1024ULL * 1024ULL;
  const uint64_t off_cond_step = kActBase + 0ULL;                  // [2*D_hid] BF16 = 512B
  const uint64_t off_norm1     = kActBase + 4096ULL;               // [M, D_hid] BF16 = 2560B
  const uint64_t off_qkv       = kActBase + 16384ULL;              // [M, QKV_N] BF16 = 3840B
  const uint64_t off_q         = kActBase + 32768ULL;              // [M, Hq, Dh] BF16 = 2560B
  const uint64_t off_k1        = kActBase + 49152ULL;              // [M, Hkv, Dh] BF16 = 640B -> wait seg1=16 (>=M)
  const uint64_t off_v1        = kActBase + 65536ULL;              // [KV_seg1, Hkv, Dh] BF16
  const uint64_t off_attn_o    = kActBase + 81920ULL;              // [M, Hq*Dh] BF16 = 2560B
  const uint64_t off_o_res     = kActBase + 98304ULL;              // [M, D_hid] BF16 = 2560B
  const uint64_t off_norm2     = kActBase + 114688ULL;             // [M, D_hid] BF16
  const uint64_t off_gu        = kActBase + 131072ULL;             // [M, 2*FFN] BF16 = 10240B
  const uint64_t off_glu       = kActBase + 163840ULL;             // [M, FFN] BF16 = 5120B
  const uint64_t off_down      = kActBase + 196608ULL;             // [M, D_hid] BF16 = 2560B

  std::vector<uint16_t> hx(M * D_hid), hcond_tbl(2 * 2 * D_hid), hnw(D_hid), hqnw(Dh);
  std::vector<uint16_t> hcos(M * (Dh / 2)), hsin(M * (Dh / 2)), hk0(KV_seg0 * Hkv * Dh), hv0(KV_seg0 * Hkv * Dh);
  std::vector<uint16_t> hgu(2 * FFN * D_hid), hdown(D_hid * FFN);
  std::vector<uint8_t> hw_qkv(QKV_N * (D_hid / 2), 0x22u), hsf_qkv(QKV_N * (D_hid / 16), 0x38u);
  std::vector<uint8_t> hw_o(D_hid * (Hq * Dh), 0x38u), hsf_o(D_hid * ((Hq * Dh) / 32), 127u);
  for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16(0.25f * std::sin(0.031f * i));
  for (size_t i = 0; i < hcond_tbl.size(); ++i) hcond_tbl[i] = f32_to_bf16(0.15f * std::cos(0.019f * i));
  for (int i = 0; i < D_hid; ++i) hnw[i] = f32_to_bf16(1.0f + 0.05f * std::sin(0.11f * i));
  for (int i = 0; i < Dh; ++i) hqnw[i] = f32_to_bf16(1.0f + 0.04f * std::cos(0.13f * i));
  for (size_t i = 0; i < hcos.size(); ++i) {
    const float a = 0.02f * static_cast<float>(i);
    hcos[i] = f32_to_bf16(std::cos(a));
    hsin[i] = f32_to_bf16(std::sin(a));
  }
  for (size_t i = 0; i < hk0.size(); ++i) {
    hk0[i] = f32_to_bf16(0.2f * std::sin(0.023f * i));
    hv0[i] = f32_to_bf16(0.2f * std::cos(0.029f * i));
  }
  for (size_t i = 0; i < hgu.size(); ++i) hgu[i] = f32_to_bf16(0.08f * std::sin(0.017f * i));
  for (size_t i = 0; i < hdown.size(); ++i) hdown[i] = f32_to_bf16(0.07f * std::cos(0.013f * i));
  for (int n = 0; n < QKV_N; ++n) {
    if (n & 1) std::fill(hw_qkv.begin() + static_cast<size_t>(n) * (D_hid / 2),
                         hw_qkv.begin() + static_cast<size_t>(n + 1) * (D_hid / 2), 0xaau);
  }
  for (int n = 0; n < D_hid; ++n) {
    if (n & 1) std::fill(hw_o.begin() + static_cast<size_t>(n) * (Hq * Dh),
                         hw_o.begin() + static_cast<size_t>(n + 1) * (Hq * Dh), 0xb8u);
  }

  // Build CPU golden reference executing the exact 11 bytecode ops!
  auto ref_f = [&](uint16_t u) { return bf16_to_f32(u); };
  auto ref_q = [&](float x) { return bf16_to_f32(f32_to_bf16(x)); };
  std::vector<float> r_cond(2 * D_hid), r_norm1(M * D_hid), r_qkv(M * QKV_N);
  for (int i = 0; i < 2 * D_hid; ++i) r_cond[i] = ref_f(hcond_tbl[2 * D_hid + i]);  // step_idx = 1
  for (int m = 0; m < M; ++m) {
    float sq = 0.0f;
    for (int d = 0; d < D_hid; ++d) { float v = ref_f(hx[m * D_hid + d]); sq += v * v; }
    float inv = 1.0f / std::sqrt(sq / D_hid + 1e-6f);
    for (int d = 0; d < D_hid; ++d) {
      float v = ref_f(hx[m * D_hid + d]) * inv * ref_f(hnw[d]) * (1.0f + r_cond[d]) + r_cond[D_hid + d];
      r_norm1[m * D_hid + d] = ref_q(v);
    }
  }
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < QKV_N; ++n) {
      float s = 0.0f;
      for (int k = 0; k < D_hid; ++k) s += r_norm1[m * D_hid + k] * ((n & 1) ? -1.0f : 1.0f);
      r_qkv[m * QKV_N + n] = ref_q(s);
    }
  }
  std::vector<float> r_q(M * Hq * Dh), r_k1(KV_seg1 * Hkv * Dh, 0.0f), r_v1(KV_seg1 * Hkv * Dh, 0.0f);
  for (int m = 0; m < M; ++m) {
    for (int h = 0; h < Hq + 2 * Hkv; ++h) {
      const float* src = &r_qkv[m * QKV_N + h * Dh];
      bool is_q = (h < Hq), is_k = (h >= Hq && h < Hq + Hkv);
      float inv = 1.0f;
      if (is_q) {
        float sq = 0.0f;
        for (int d = 0; d < Dh; ++d) sq += src[d] * src[d];
        inv = 1.0f / std::sqrt(sq / Dh + 1e-6f);
      }
      auto rd = [&](int d) { return is_q ? (src[d] * inv * ref_f(hqnw[d])) : src[d]; };
      float* dst = is_q ? &r_q[(m * Hq + h) * Dh] : (is_k ? &r_k1[m * Hkv * Dh] : &r_v1[m * Hkv * Dh]);
      if (is_q || is_k) {
        for (int i = 0; i < Dh / 2; ++i) {
          float c = ref_f(hcos[m * (Dh / 2) + i]), s = ref_f(hsin[m * (Dh / 2) + i]);
          float x0 = rd(i), x1 = rd(i + Dh / 2);
          dst[i] = ref_q(x0 * c - x1 * s);
          dst[i + Dh / 2] = ref_q(x1 * c + x0 * s);
        }
      } else {
        for (int d = 0; d < Dh; ++d) dst[d] = ref_q(rd(d));
      }
    }
  }
  std::vector<float> r_attn(M * Hq * Dh, 0.0f);
  const float ascale = 1.0f / std::sqrt(static_cast<float>(Dh));
  for (int m = 0; m < M; ++m) {
    for (int h = 0; h < Hq; ++h) {
      std::vector<float> sc(KV_tot);
      float mx = -1e30f;
      for (int kv = 0; kv < KV_tot; ++kv) {
        float dot = 0.0f;
        for (int d = 0; d < Dh; ++d) {
          float kv_v = (kv < KV_seg0) ? ref_f(hk0[kv * Dh + d]) : r_k1[(kv - KV_seg0) * Dh + d];
          dot += r_q[(m * Hq + h) * Dh + d] * kv_v;
        }
        sc[kv] = dot * ascale;
        mx = std::max(mx, sc[kv]);
      }
      float ls = 0.0f;
      for (int kv = 0; kv < KV_tot; ++kv) { sc[kv] = std::exp(sc[kv] - mx); ls += sc[kv]; }
      for (int d = 0; d < Dh; ++d) {
        float acc = 0.0f;
        for (int kv = 0; kv < KV_tot; ++kv) {
          float vv = (kv < KV_seg0) ? ref_f(hv0[kv * Dh + d]) : r_v1[(kv - KV_seg0) * Dh + d];
          acc += sc[kv] * vv;
        }
        r_attn[(m * Hq + h) * Dh + d] = ref_q(acc / ls);
      }
    }
  }
  std::vector<float> r_ores(M * D_hid), r_norm2(M * D_hid), r_gu(M * 2 * FFN), r_glu(M * FFN), r_down(M * D_hid), ref_out(M * D_hid);
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < D_hid; ++n) {
      float s = 0.0f;
      for (int k = 0; k < Hq * Dh; ++k) s += r_attn[m * Hq * Dh + k] * ((n & 1) ? -1.0f : 1.0f);
      r_ores[m * D_hid + n] = ref_q(s + ref_f(hx[m * D_hid + n]));
    }
    float mean = 0.0f, sq = 0.0f;
    for (int d = 0; d < D_hid; ++d) { float v = r_ores[m * D_hid + d]; mean += v; sq += v * v; }
    mean /= D_hid;
    float var = std::max(0.0f, sq / D_hid - mean * mean);
    float inv = 1.0f / std::sqrt(var + 1e-6f);
    for (int d = 0; d < D_hid; ++d) {
      float v = (r_ores[m * D_hid + d] - mean) * inv * r_cond[d] + r_cond[D_hid + d];
      r_norm2[m * D_hid + d] = ref_q(v);
    }
    for (int n = 0; n < 2 * FFN; ++n) {
      float s = 0.0f;
      for (int k = 0; k < D_hid; ++k) s += r_norm2[m * D_hid + k] * ref_f(hgu[n * D_hid + k]);
      r_gu[m * 2 * FFN + n] = ref_q(s);
    }
    for (int n = 0; n < FFN; ++n) {
      float g = r_gu[m * 2 * FFN + n], u = r_gu[m * 2 * FFN + FFN + n];
      r_glu[m * FFN + n] = ref_q((g / (1.0f + std::exp(-g))) * u);
    }
    for (int n = 0; n < D_hid; ++n) {
      float s = 0.0f;
      for (int k = 0; k < FFN; ++k) s += r_glu[m * FFN + k] * ref_f(hdown[n * FFN + k]);
      r_down[m * D_hid + n] = ref_q(s);
      ref_out[m * D_hid + n] = ref_q(r_ores[m * D_hid + n] + 0.1f * r_down[m * D_hid + n]);
    }
  }

  std::vector<ActionOpDesc> ops(11);
  std::memset(ops.data(), 0, ops.size() * sizeof(ActionOpDesc));
  auto init_op = [&](ActionOpDesc& o, uint32_t code) {
    o.opcode = code;
    for (int i = 0; i < 6; ++i) o.in[i] = NULL_REF;
    for (int i = 0; i < 3; ++i) o.out[i] = NULL_REF;
  };
  // 0: GATHER_STEP (step_idx=1 from IN+1 -> scratch off_cond_step)
  init_op(ops[0], LASER_ACT_OP_GATHER_STEP);
  ops[0].d0 = 2 * D_hid; ops[0].d1 = 1; ops[0].d2 = 2 * D_hid; ops[0].d3 = 2; ops[0].aux[0] = 2;
  ops[0].in[0] = make_ref_ptr(LASER_ACTION_SLOT_IN_BASE + 1);
  ops[0].out[0] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_cond_step);
  // 1: NORM_ADA (RMSNorm, ada_add_one=1, ada_broadcast=1)
  init_op(ops[1], LASER_ACT_OP_NORM_ADA);
  ops[1].d0 = M; ops[1].d1 = D_hid; ops[1].d2 = 0; ops[1].flags = 1u | 4u | 8u | 16u | 32u;
  ops[1].aux[0] = LASER_DTYPE_BF16; ops[1].aux[1] = LASER_DTYPE_BF16; ops[1].f0 = 1e-6f;
  ops[1].in[0] = make_ref_ptr(LASER_ACTION_SLOT_IN_BASE + 0);
  ops[1].in[1] = make_ref_ptr(LASER_ACTION_SLOT_IN_BASE + 2);
  ops[1].in[3] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_cond_step);
  ops[1].in[4] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_cond_step + D_hid * 2ULL);
  ops[1].out[0] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_norm1);
  // 2: GEMM_SKINNY (W4A16 QKV)
  init_op(ops[2], LASER_ACT_OP_GEMM_SKINNY);
  ops[2].d0 = M; ops[2].d1 = QKV_N; ops[2].d2 = D_hid; ops[2].d3 = LASER_PRECISION_NVFP4;
  ops[2].aux[0] = LASER_EPILOGUE_NONE; ops[2].aux[1] = LASER_SF_LINEAR; ops[2].aux[2] = LASER_DTYPE_BF16; ops[2].f0 = 1.0f;
  ops[2].in[0] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_norm1);
  ops[2].in[1] = make_ref_ptr(LASER_ACTION_SLOT_IN_BASE + 3);
  ops[2].in[2] = make_ref_ptr(LASER_ACTION_SLOT_IN_BASE + 4);
  ops[2].out[0] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_qkv);
  // 3: QKV_ROPE_SPLIT (qk_norm=q_only, rope=1)
  init_op(ops[3], LASER_ACT_OP_QKV_ROPE_SPLIT);
  ops[3].d0 = M; ops[3].d1 = Hq; ops[3].d2 = Hkv; ops[3].d3 = Dh;
  ops[3].aux[0] = Dh; ops[3].flags = 1u | 4u; ops[3].f0 = 1e-6f;
  ops[3].in[0] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_qkv);
  ops[3].in[1] = make_ref_ptr(LASER_ACTION_SLOT_IN_BASE + 5);
  ops[3].in[2] = make_ref_ptr(LASER_ACTION_SLOT_IN_BASE + 6);
  ops[3].in[3] = make_ref_ptr(LASER_ACTION_SLOT_IN_BASE + 7);
  ops[3].out[0] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_q);
  ops[3].out[1] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_k1);
  ops[3].out[2] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_v1);
  // 4: ATTN_SPLITKV (2-segment ring)
  init_op(ops[4], LASER_ACT_OP_ATTN_SPLITKV);
  ops[4].d0 = M; ops[4].d1 = KV_tot; ops[4].d2 = Hq; ops[4].d3 = Hkv;
  ops[4].aux[0] = Dh; ops[4].aux[1] = KV_seg0; ops[4].flags = 4u; ops[4].f0 = 0.0f;
  ops[4].in[0] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_q);
  ops[4].in[1] = make_ref_ptr(LASER_ACTION_SLOT_IN_BASE + 8);
  ops[4].in[2] = make_ref_ptr(LASER_ACTION_SLOT_IN_BASE + 9);
  ops[4].in[3] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_k1);
  ops[4].in[4] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_v1);
  ops[4].out[0] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_attn_o);
  // 5: GEMM_SKINNY (W8A16 O + residual x)
  init_op(ops[5], LASER_ACT_OP_GEMM_SKINNY);
  ops[5].d0 = M; ops[5].d1 = D_hid; ops[5].d2 = Hq * Dh; ops[5].d3 = LASER_PRECISION_MXFP8;
  ops[5].aux[0] = LASER_EPILOGUE_RESIDUAL_ADD; ops[5].aux[1] = LASER_SF_LINEAR; ops[5].aux[2] = LASER_DTYPE_BF16; ops[5].f0 = 1.0f;
  ops[5].in[0] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_attn_o);
  ops[5].in[1] = make_ref_ptr(LASER_ACTION_SLOT_IN_BASE + 10);
  ops[5].in[2] = make_ref_ptr(LASER_ACTION_SLOT_IN_BASE + 11);
  ops[5].in[4] = make_ref_ptr(LASER_ACTION_SLOT_IN_BASE + 0);
  ops[5].out[0] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_o_res);
  // 6: NORM_ADA (LayerNorm, no norm_w, ada_add_one=0, ada_broadcast=1)
  init_op(ops[6], LASER_ACT_OP_NORM_ADA);
  ops[6].d0 = M; ops[6].d1 = D_hid; ops[6].d2 = 1; ops[6].flags = 4u | 8u | 32u;
  ops[6].aux[0] = LASER_DTYPE_BF16; ops[6].aux[1] = LASER_DTYPE_BF16; ops[6].f0 = 1e-6f;
  ops[6].in[0] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_o_res);
  ops[6].in[3] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_cond_step);
  ops[6].in[4] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_cond_step + D_hid * 2ULL);
  ops[6].out[0] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_norm2);
  // 7: GEMM_SKINNY (BF16 Gate+Up)
  init_op(ops[7], LASER_ACT_OP_GEMM_SKINNY);
  ops[7].d0 = M; ops[7].d1 = 2 * FFN; ops[7].d2 = D_hid; ops[7].d3 = LASER_PRECISION_BF16;
  ops[7].aux[0] = LASER_EPILOGUE_NONE; ops[7].aux[2] = LASER_DTYPE_BF16; ops[7].f0 = 1.0f;
  ops[7].in[0] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_norm2);
  ops[7].in[1] = make_ref_ptr(LASER_ACTION_SLOT_IN_BASE + 12);
  ops[7].out[0] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_gu);
  // 8: ACT_GLU (SwiGLU)
  init_op(ops[8], LASER_ACT_OP_ACT_GLU);
  ops[8].d0 = M; ops[8].d1 = FFN; ops[8].d2 = LASER_ACT_GLU_SWIGLU; ops[8].aux[1] = 2 * FFN; ops[8].aux[2] = FFN;
  ops[8].in[0] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_gu);
  ops[8].out[0] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_glu);
  // 9: GEMM_SKINNY (BF16 Down)
  init_op(ops[9], LASER_ACT_OP_GEMM_SKINNY);
  ops[9].d0 = M; ops[9].d1 = D_hid; ops[9].d2 = FFN; ops[9].d3 = LASER_PRECISION_BF16;
  ops[9].aux[0] = LASER_EPILOGUE_NONE; ops[9].aux[2] = LASER_DTYPE_BF16; ops[9].f0 = 1.0f;
  ops[9].in[0] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_glu);
  ops[9].in[1] = make_ref_ptr(LASER_ACTION_SLOT_IN_BASE + 13);
  ops[9].out[0] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_down);
  // 10: ELEM_OR_SLICE (AXPBY 1.0 * o_res + 0.1 * down -> OUT+0)
  init_op(ops[10], LASER_ACT_OP_ELEM_OR_SLICE);
  ops[10].d0 = M; ops[10].d1 = D_hid; ops[10].d2 = LASER_ACT_SUB_AXPBY; ops[10].aux[3] = LASER_DTYPE_BF16;
  ops[10].f0 = 1.0f; ops[10].f1 = 0.1f;
  ops[10].in[0] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_o_res);
  ops[10].in[1] = make_ref_ptr(LASER_ACTION_SLOT_SCRATCH, off_down);
  ops[10].out[0] = make_ref_ptr(LASER_ACTION_SLOT_OUT_BASE + 0, 0ULL);

  auto alloc_up = [&](const void* src, size_t bytes) -> void* {
    void* d = nullptr;
    EXPECT_EQ(cudaMalloc(&d, bytes), cudaSuccess);
    if (src) EXPECT_EQ(cudaMemcpy(d, src, bytes, cudaMemcpyHostToDevice), cudaSuccess);
    return d;
  };
  void* d_ops = alloc_up(ops.data(), ops.size() * sizeof(ActionOpDesc));
  void* d_x = alloc_up(hx.data(), hx.size() * 2);
  void* d_ct = alloc_up(hcond_tbl.data(), hcond_tbl.size() * 2);
  void* d_nw = alloc_up(hnw.data(), hnw.size() * 2);
  void* d_wqkv = alloc_up(hw_qkv.data(), hw_qkv.size());
  void* d_sfqkv = alloc_up(hsf_qkv.data(), hsf_qkv.size());
  void* d_cos = alloc_up(hcos.data(), hcos.size() * 2);
  void* d_sin = alloc_up(hsin.data(), hsin.size() * 2);
  void* d_qnw = alloc_up(hqnw.data(), hqnw.size() * 2);
  void* d_k0 = alloc_up(hk0.data(), hk0.size() * 2);
  void* d_v0 = alloc_up(hv0.data(), hv0.size() * 2);
  void* d_wo = alloc_up(hw_o.data(), hw_o.size());
  void* d_sfo = alloc_up(hsf_o.data(), hsf_o.size());
  void* d_gu = alloc_up(hgu.data(), hgu.size() * 2);
  void* d_down = alloc_up(hdown.data(), hdown.size() * 2);
  void* d_out1 = alloc_up(nullptr, M * D_hid * 2);
  void* d_out2 = alloc_up(nullptr, M * D_hid * 2);
  void* d_scratch = alloc_up(nullptr, 4ULL * 1024ULL * 1024ULL);
  EXPECT_EQ(cudaMemset(d_scratch, 0, 256), cudaSuccess);

  uint64_t ins[15] = {
      reinterpret_cast<uint64_t>(d_ops), reinterpret_cast<uint64_t>(d_x),
      reinterpret_cast<uint64_t>(d_ct), reinterpret_cast<uint64_t>(d_nw),
      reinterpret_cast<uint64_t>(d_wqkv), reinterpret_cast<uint64_t>(d_sfqkv),
      reinterpret_cast<uint64_t>(d_cos), reinterpret_cast<uint64_t>(d_sin),
      reinterpret_cast<uint64_t>(d_qnw), reinterpret_cast<uint64_t>(d_k0),
      reinterpret_cast<uint64_t>(d_v0), reinterpret_cast<uint64_t>(d_wo),
      reinterpret_cast<uint64_t>(d_sfo), reinterpret_cast<uint64_t>(d_gu),
      reinterpret_cast<uint64_t>(d_down),
  };
  uint64_t outs1[2] = {reinterpret_cast<uint64_t>(d_out1), reinterpret_cast<uint64_t>(d_scratch)};
  uint64_t outs2[2] = {reinterpret_cast<uint64_t>(d_out2), reinterpret_cast<uint64_t>(d_scratch)};

  LaserKernelShapeMetaC meta{};
  laser_kernel_shape_meta_init(&meta);
  meta.dims[0] = 11;
  meta.dims[1] = 4LL * 1024LL * 1024LL;
  meta.tile_config = 1;  // use last output as scratch arena
  meta.use_pdl = 1;

  EXPECT_EQ(laser_hal_dispatch_sm120("laser_action_loop_sm120", ins, 15, outs1, 2, &meta, 0), LASER_STATUS_OK);
  EXPECT_EQ(laser_hal_dispatch_sm120("laser_action_loop_sm120", ins, 15, outs2, 2, &meta, 0), LASER_STATUS_OK);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  std::vector<uint16_t> ho1(M * D_hid), ho2(M * D_hid);
  EXPECT_EQ(cudaMemcpy(ho1.data(), d_out1, ho1.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(ho2.data(), d_out2, ho2.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), ho1.size() * 2) == 0);
  std::vector<float> got(M * D_hid);
  for (size_t i = 0; i < got.size(); ++i) got[i] = ref_f(ho1[i]);
  int nans = 0;
  const double cos = compute_cos_and_check_nans(ref_out, got, &nans);
  std::printf("  ActionLoop 7-opcode eager: cos=%.6f nans=%d det=1\n", cos, nans);
  EXPECT_EQ(nans, 0);
  EXPECT_TRUE(cos >= 0.999);

  // CUDA Graph capture + double replay determinism test
  cudaStream_t cap_stream = nullptr;
  EXPECT_EQ(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking), cudaSuccess);
  EXPECT_EQ(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal), cudaSuccess);
  EXPECT_EQ(laser_hal_dispatch_sm120("laser_action_loop_sm120", ins, 15, outs1, 2, &meta,
                                     reinterpret_cast<uint64_t>(cap_stream)),
            LASER_STATUS_OK);
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;
  EXPECT_EQ(cudaStreamEndCapture(cap_stream, &graph), cudaSuccess);
  EXPECT_EQ(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), cudaSuccess);
  EXPECT_EQ(cudaMemset(d_out1, 0, M * D_hid * 2), cudaSuccess);
  EXPECT_EQ(cudaGraphLaunch(graph_exec, cap_stream), cudaSuccess);
  EXPECT_EQ(cudaStreamSynchronize(cap_stream), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(ho2.data(), d_out1, ho2.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), ho1.size() * 2) == 0);
  // Second replay (verifies barrier sense resets cleanly between graph launches without cudaMemset!)
  EXPECT_EQ(cudaMemset(d_out1, 0, M * D_hid * 2), cudaSuccess);
  EXPECT_EQ(cudaGraphLaunch(graph_exec, cap_stream), cudaSuccess);
  EXPECT_EQ(cudaStreamSynchronize(cap_stream), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(ho2.data(), d_out1, ho2.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), ho1.size() * 2) == 0);
  std::printf("  ActionLoop CUDA Graph capture & double-replay determinism PASSED\n");

  // Standalone BF16 GEMM_SKINNY tc_ok == true (N%32==0, K%64==0, M=10, N=128, K=256) parity check
  {
    ActionOpDesc bf_op{};
    bf_op.opcode = LASER_ACT_OP_GEMM_SKINNY;
    bf_op.d0 = M; bf_op.d1 = D_hid; bf_op.d2 = FFN; bf_op.d3 = LASER_PRECISION_BF16;
    bf_op.aux[0] = LASER_EPILOGUE_NONE; bf_op.aux[2] = LASER_DTYPE_BF16; bf_op.f0 = 1.0f;
    for (int i = 0; i < 6; ++i) bf_op.in[i] = NULL_REF;
    for (int i = 0; i < 3; ++i) bf_op.out[i] = NULL_REF;
    bf_op.in[0] = make_ref_ptr(LASER_ACTION_SLOT_IN_BASE + 0);   // d_gu_in [M, FFN] -> reuse d_v0? use d_k0 [32*32=1024] wait let's alloc exact
    bf_op.in[1] = make_ref_ptr(LASER_ACTION_SLOT_IN_BASE + 1);   // d_down [D_hid, FFN]
    bf_op.out[0] = make_ref_ptr(LASER_ACTION_SLOT_OUT_BASE + 0);
    std::vector<uint16_t> hbf_in(M * FFN);
    for (size_t i = 0; i < hbf_in.size(); ++i) hbf_in[i] = f32_to_bf16(0.25f * std::sin(0.041f * i));
    std::vector<float> bf_ref(M * D_hid, 0.0f);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < D_hid; ++n) {
        float s = 0.0f;
        for (int k = 0; k < FFN; ++k) s += ref_f(hbf_in[m * FFN + k]) * ref_f(hdown[n * FFN + k]);
        bf_ref[m * D_hid + n] = s;
      }
    }
    void* d_bf_op = alloc_up(&bf_op, sizeof(ActionOpDesc));
    void* d_bf_in = alloc_up(hbf_in.data(), hbf_in.size() * 2);
    uint64_t bf_ins[3] = {reinterpret_cast<uint64_t>(d_bf_op), reinterpret_cast<uint64_t>(d_bf_in),
                          reinterpret_cast<uint64_t>(d_down)};
    uint64_t bf_outs[1] = {reinterpret_cast<uint64_t>(d_out1)};
    LaserKernelShapeMetaC bf_meta{};
    laser_kernel_shape_meta_init(&bf_meta);
    bf_meta.dims[0] = 1; bf_meta.use_pdl = 1;
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_action_loop_sm120", bf_ins, 3, bf_outs, 1, &bf_meta, 0),
              LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho1.data(), d_out1, ho1.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    std::vector<float> bf_got(M * D_hid);
    for (size_t i = 0; i < bf_got.size(); ++i) bf_got[i] = ref_f(ho1[i]);
    int bf_nans = 0;
    const double bf_cos = compute_cos_and_check_nans(bf_ref, bf_got, &bf_nans);
    std::printf("  ActionLoop standalone BF16 GEMM (M=%d,N=%d,K=%d): cos=%.6f nans=%d\n", M, D_hid, FFN, bf_cos, bf_nans);
    EXPECT_EQ(bf_nans, 0);
    EXPECT_TRUE(bf_cos >= 0.9999);
    cudaFree(d_bf_op); cudaFree(d_bf_in);
  }

  cudaGraphExecDestroy(graph_exec); cudaGraphDestroy(graph); cudaStreamDestroy(cap_stream);
  cudaFree(d_ops); cudaFree(d_x); cudaFree(d_ct); cudaFree(d_nw);
  cudaFree(d_wqkv); cudaFree(d_sfqkv); cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_qnw);
  cudaFree(d_k0); cudaFree(d_v0); cudaFree(d_wo); cudaFree(d_sfo);
  cudaFree(d_gu); cudaFree(d_down); cudaFree(d_out1); cudaFree(d_out2); cudaFree(d_scratch);
}

void test_cuda_w8a8_mxfp8_skinny_vs_cublaslt() {
  std::printf("[CUDA] test_cuda_w8a8_mxfp8_skinny_vs_cublaslt...\n");
  auto swizzle_idx = [](int64_t row, int64_t kb, int64_t num_k_blks) -> int64_t {
    const int64_t num_k_tiles = (num_k_blks + 3) >> 2;
    return ((row >> 7) * num_k_tiles + (kb >> 2)) * 512 +
           ((row & 31) * 16 + ((row >> 5) & 3) * 4 + (kb & 3));
  };
  auto quant_e8m0 = [](int d_idx) -> uint8_t {
    // 126 (0.5), 127 (1.0), 128 (2.0)
    return static_cast<uint8_t>(126 + (d_idx % 3));
  };
  auto scale_e8m0 = [](uint8_t u) -> float {
    return std::ldexp(1.0f, static_cast<int>(u) - 127);
  };
  // Use exact power-of-2 / 0.5 E4M3 encodings: 0x38 (+1.0), 0xb8 (-1.0), 0x30 (+0.5), 0xb0 (-0.5)
  const uint8_t fp8_lut[4] = {0x38u, 0xb0u, 0x30u, 0xb8u};
  const float fp8_val[4] = {1.0f, -0.5f, 0.5f, -1.0f};

  for (int sf_layout : {LASER_SF_LINEAR, LASER_SF_SWIZZLED_128X4}) {
    for (int M : {10, 16, 40}) {
      const int N = 1024, K = 2048;
      const int k_blks = K / 32;
      const int64_t sf_a_sz = (sf_layout == LASER_SF_LINEAR)
                                  ? (static_cast<int64_t>(M) * k_blks)
                                  : (((M + 127) / 128) * ((k_blks + 3) / 4) * 512LL);
      const int64_t sf_b_sz = (sf_layout == LASER_SF_LINEAR)
                                  ? (static_cast<int64_t>(N) * k_blks)
                                  : (((N + 127) / 128) * ((k_blks + 3) / 4) * 512LL);
      std::vector<uint8_t> ha(M * K), hb(N * K), hsfa(sf_a_sz, 127u), hsfb(sf_b_sz, 127u);
      std::vector<uint16_t> hbias(N), hres(M * N);
      for (int m = 0; m < M; ++m) {
        for (int kb = 0; kb < k_blks; ++kb) {
          const uint8_t s = quant_e8m0(m + kb);
          const int64_t idx = (sf_layout == LASER_SF_LINEAR)
                                  ? (static_cast<int64_t>(m) * k_blks + kb)
                                  : swizzle_idx(m, kb, k_blks);
          hsfa[idx] = s;
        }
        for (int k = 0; k < K; ++k) ha[m * K + k] = fp8_lut[(m * 7 + k * 3) & 3];
      }
      for (int n = 0; n < N; ++n) {
        hbias[n] = f32_to_bf16(0.05f * std::sin(0.07f * n));
        for (int kb = 0; kb < k_blks; ++kb) {
          const uint8_t s = quant_e8m0(n + 2 * kb);
          const int64_t idx = (sf_layout == LASER_SF_LINEAR)
                                  ? (static_cast<int64_t>(n) * k_blks + kb)
                                  : swizzle_idx(n, kb, k_blks);
          hsfb[idx] = s;
        }
        for (int k = 0; k < K; ++k) hb[n * K + k] = fp8_lut[(n * 5 + k * 11) & 3];
      }
      for (size_t i = 0; i < hres.size(); ++i) hres[i] = f32_to_bf16(0.2f * std::cos(0.019f * i));

      void *da = nullptr, *db = nullptr, *dsfa = nullptr, *dsfb = nullptr;
      void *dbias = nullptr, *dres = nullptr, *dout1 = nullptr, *dout2 = nullptr, *dref = nullptr;
      EXPECT_EQ(cudaMalloc(&da, ha.size()), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&db, hb.size()), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dsfa, hsfa.size()), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dsfb, hsfb.size()), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dbias, hbias.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dres, hres.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dout1, M * N * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dout2, M * N * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dref, M * N * 2), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size(), cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(db, hb.data(), hb.size(), cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dsfa, hsfa.data(), hsfa.size(), cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dsfb, hsfb.data(), hsfb.size(), cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), hbias.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dres, hres.data(), hres.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

      for (int epi : {LASER_EPILOGUE_NONE, LASER_EPILOGUE_RESIDUAL_ADD, LASER_EPILOGUE_GELU, LASER_EPILOGUE_SILU}) {
        LaserKernelShapeMetaC mc{};
        laser_kernel_shape_meta_init(&mc);
        mc.M = M; mc.N = N; mc.K = K;
        mc.precision_mode = LASER_PRECISION_MXFP8;
        mc.mxfp8_inputs = 1;
        mc.sf_layout = sf_layout;
        mc.epilogue = epi;
        mc.has_bias = 1;
        mc.has_residual = (epi == LASER_EPILOGUE_RESIDUAL_ADD) ? 1 : 0;
        mc.use_pdl = 1;

        uint64_t ins[6] = {
            reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db),
            reinterpret_cast<uint64_t>(dsfa), reinterpret_cast<uint64_t>(dsfb),
            reinterpret_cast<uint64_t>(dbias), reinterpret_cast<uint64_t>(dres)};
        const size_t n_in = (epi == LASER_EPILOGUE_RESIDUAL_ADD) ? 6 : 5;
        uint64_t o1[1] = {reinterpret_cast<uint64_t>(dout1)};
        uint64_t o2[1] = {reinterpret_cast<uint64_t>(dout2)};

        EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_w8a8_skinny_sm120", ins, n_in, o1, 1, &mc, 0),
                  LASER_STATUS_OK);
        EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_w8a8_skinny_sm120", ins, n_in, o2, 1, &mc, 0),
                  LASER_STATUS_OK);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<uint16_t> ho1(M * N), ho2(M * N);
        EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, ho1.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(ho2.data(), dout2, ho2.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), ho1.size() * 2) == 0);

        std::vector<float> ref(M * N), got(M * N);
        if (sf_layout == LASER_SF_SWIZZLED_128X4 && epi != LASER_EPILOGUE_RESIDUAL_ADD && epi != LASER_EPILOGUE_SILU) {
          // Compare directly against cublasLt MXFP8 (which natively takes 128x4 swizzled scales + bias + NONE/GELU)
          laser_hal::KernelShapeMeta meta{};
          meta.M = M; meta.N = N; meta.K = K;
          meta.precision_mode = LASER_PRECISION_MXFP8;
          meta.mxfp8_inputs = 1;
          meta.sf_layout = sf_layout;
          meta.epilogue = epi;
          meta.has_bias = 1;
          meta.has_residual = 0;
          meta.alpha = 1.0f;
          meta.use_pdl = 1;
          EXPECT_TRUE(laser_hal::try_cublaslt_matmul_sm120(da, db, dsfa, dsfb, dbias, nullptr, dref, meta, 0));
          EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
          std::vector<uint16_t> href(M * N);
          EXPECT_EQ(cudaMemcpy(href.data(), dref, href.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
          for (size_t i = 0; i < got.size(); ++i) {
            ref[i] = bf16_to_f32(href[i]);
            got[i] = bf16_to_f32(ho1[i]);
          }
        } else {
          for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
              float acc = 0.0f;
              for (int kb = 0; kb < k_blks; ++kb) {
                const int64_t ia = (sf_layout == LASER_SF_LINEAR) ? (static_cast<int64_t>(m) * k_blks + kb) : swizzle_idx(m, kb, k_blks);
                const int64_t ib = (sf_layout == LASER_SF_LINEAR) ? (static_cast<int64_t>(n) * k_blks + kb) : swizzle_idx(n, kb, k_blks);
                const float sc = scale_e8m0(hsfa[ia]) * scale_e8m0(hsfb[ib]);
                float blk_sum = 0.0f;
                for (int kk = 0; kk < 32; ++kk) {
                  const int k = kb * 32 + kk;
                  blk_sum += fp8_val[(m * 7 + k * 3) & 3] * fp8_val[(n * 5 + k * 11) & 3];
                }
                acc += blk_sum * sc;
              }
              float v = acc + bf16_to_f32(hbias[n]);
              if (epi == LASER_EPILOGUE_RESIDUAL_ADD) v += bf16_to_f32(hres[m * N + n]);
              else if (epi == LASER_EPILOGUE_GELU) v = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
              else if (epi == LASER_EPILOGUE_SILU) v = v / (1.0f + std::exp(-v));
              ref[m * N + n] = v;
              got[m * N + n] = bf16_to_f32(ho1[m * N + n]);
            }
          }
        }
        int nans = 0;
        const double cos = compute_cos_and_check_nans(ref, got, &nans);
        EXPECT_EQ(nans, 0);
        EXPECT_TRUE(cos >= 0.9999);
      }

      if (sf_layout == LASER_SF_SWIZZLED_128X4 && M == 16) {
        LaserKernelShapeMetaC mc{};
        laser_kernel_shape_meta_init(&mc);
        mc.M = M; mc.N = N; mc.K = K;
        mc.precision_mode = LASER_PRECISION_MXFP8; mc.mxfp8_inputs = 1;
        mc.sf_layout = sf_layout; mc.epilogue = LASER_EPILOGUE_NONE; mc.use_pdl = 1;
        uint64_t ins[4] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db),
                           reinterpret_cast<uint64_t>(dsfa), reinterpret_cast<uint64_t>(dsfb)};
        uint64_t o1[1] = {reinterpret_cast<uint64_t>(dout1)};
        for (int i = 0; i < 10; ++i) EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_w8a8_skinny_sm120", ins, 4, o1, 1, &mc, 0), LASER_STATUS_OK);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        cudaEvent_t ev0, ev1;
        EXPECT_EQ(cudaEventCreate(&ev0), cudaSuccess);
        EXPECT_EQ(cudaEventCreate(&ev1), cudaSuccess);
        EXPECT_EQ(cudaEventRecord(ev0, 0), cudaSuccess);
        for (int i = 0; i < 100; ++i) EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_w8a8_skinny_sm120", ins, 4, o1, 1, &mc, 0), LASER_STATUS_OK);
        EXPECT_EQ(cudaEventRecord(ev1, 0), cudaSuccess);
        EXPECT_EQ(cudaEventSynchronize(ev1), cudaSuccess);
        float ms = 0.0f;
        EXPECT_EQ(cudaEventElapsedTime(&ms, ev0, ev1), cudaSuccess);
        std::printf("  [bench] M=16 N=1024 K=2048 w8a8_skinny (Cluster DSMEM): %.2f us/call\n", (ms * 1000.0f) / 100.0f);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
      }

      cudaFree(da); cudaFree(db); cudaFree(dsfa); cudaFree(dsfb);
      cudaFree(dbias); cudaFree(dres); cudaFree(dout1); cudaFree(dout2); cudaFree(dref);
    }
  }
  std::printf("  w8a8_mxfp8_skinny (M=10/16/40, LINEAR+128x4, NONE/RES/GELU/SILU vs cublasLt) PASSED\n");
}

void test_cuda_zero_copy_ada_and_epilogue_cluster_k4096() {
  std::printf("[CUDA] test_cuda_zero_copy_ada_and_epilogue_cluster_k4096...\n");
  auto swizzle_idx = [](int64_t row, int64_t kb, int64_t num_k_blks) -> int64_t {
    const int64_t num_k_tiles = (num_k_blks + 3) >> 2;
    return ((row >> 7) * num_k_tiles + (kb >> 2)) * 512 +
           ((row & 31) * 16 + ((row >> 5) & 3) * 4 + (kb & 3));
  };

  // 1) Zero-copy offsets[0..2] + dims[0] on laser_fused_norm_ada_quant_sm120
  for (int bcast : {1, 0}) {
    const int64_t M = (bcast == 1) ? 10 : 16;
    const int64_t K = 128;
    const int64_t W_PACK = (bcast == 1) ? (6 * K) : (3 * K);
    const int64_t M_cond = (bcast == 1) ? 1 : M;
    const int64_t off_rg = (bcast == 1) ? (5 * K) : 0;
    const int64_t off_sc = (bcast == 1) ? (2 * K) : K;
    const int64_t off_sh = (bcast == 1) ? (4 * K) : (2 * K);

    std::vector<uint16_t> hx(M * K), hres(M * K), hnw(K), hpack(M_cond * W_PACK);
    std::vector<uint16_t> hrg_sep(M_cond * K), hsc_sep(M_cond * K), hsh_sep(M_cond * K);
    for (int64_t i = 0; i < M * K; ++i) {
      hx[i] = f32_to_bf16(0.4f * std::sin(0.031f * i));
      hres[i] = f32_to_bf16(0.25f * std::cos(0.017f * i));
    }
    for (int64_t k = 0; k < K; ++k) hnw[k] = f32_to_bf16(1.0f + 0.1f * std::sin(0.05f * k));
    for (int64_t m = 0; m < M_cond; ++m) {
      for (int64_t k = 0; k < K; ++k) {
        const uint16_t v_rg = f32_to_bf16(0.8f + 0.1f * std::cos(0.02f * (m * K + k)));
        const uint16_t v_sc = f32_to_bf16(0.15f * std::sin(0.03f * (m * K + k)));
        const uint16_t v_sh = f32_to_bf16(-0.1f * std::cos(0.04f * (m * K + k)));
        hrg_sep[m * K + k] = v_rg;
        hsc_sep[m * K + k] = v_sc;
        hsh_sep[m * K + k] = v_sh;
        hpack[m * W_PACK + off_rg + k] = v_rg;
        hpack[m * W_PACK + off_sc + k] = v_sc;
        hpack[m * W_PACK + off_sh + k] = v_sh;
      }
    }
    void *dx = nullptr, *dres = nullptr, *dnw = nullptr, *dpack = nullptr;
    void *drg_s = nullptr, *dsc_s = nullptr, *dsh_s = nullptr;
    void *dy1 = nullptr, *dy2 = nullptr, *dy_ref = nullptr;
    void *drout1 = nullptr, *drout2 = nullptr, *drout_ref = nullptr;
    EXPECT_EQ(cudaMalloc(&dx, hx.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dres, hres.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dnw, hnw.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dpack, hpack.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&drg_s, hrg_sep.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsc_s, hsc_sep.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsh_s, hsh_sep.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dy1, M * K * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dy2, M * K * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dy_ref, M * K * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&drout1, M * K * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&drout2, M * K * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&drout_ref, M * K * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dres, hres.data(), hres.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dnw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dpack, hpack.data(), hpack.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(drg_s, hrg_sep.data(), hrg_sep.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsc_s, hsc_sep.data(), hsc_sep.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsh_s, hsh_sep.data(), hsh_sep.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC m_ref{};
    laser_kernel_shape_meta_init(&m_ref);
    m_ref.M = M; m_ref.K = K; m_ref.eps = 1e-6f;
    m_ref.has_residual = 1; m_ref.has_res_gate = 1; m_ref.has_norm_w = 1;
    m_ref.has_ada_scale = 1; m_ref.has_ada_shift = 1;
    m_ref.ada_add_one = 1; m_ref.ada_broadcast = bcast; m_ref.seq_len = M;
    m_ref.precision_mode = LASER_PRECISION_BF16; m_ref.use_pdl = 1;
    uint64_t in_ref[6] = {reinterpret_cast<uint64_t>(dx), reinterpret_cast<uint64_t>(dres),
                          reinterpret_cast<uint64_t>(drg_s), reinterpret_cast<uint64_t>(dnw),
                          reinterpret_cast<uint64_t>(dsc_s), reinterpret_cast<uint64_t>(dsh_s)};
    uint64_t out_ref[2] = {reinterpret_cast<uint64_t>(dy_ref), reinterpret_cast<uint64_t>(drout_ref)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_fused_norm_ada_quant_sm120", in_ref, 6, out_ref, 2, &m_ref, 0), LASER_STATUS_OK);

    LaserKernelShapeMetaC m_zc = m_ref;
    m_zc.offsets[0] = off_sc;
    m_zc.offsets[1] = off_sh;
    m_zc.offsets[2] = off_rg;
    m_zc.dims[0] = W_PACK;
    uint64_t in_zc[6] = {reinterpret_cast<uint64_t>(dx), reinterpret_cast<uint64_t>(dres),
                         reinterpret_cast<uint64_t>(dpack), reinterpret_cast<uint64_t>(dnw),
                         reinterpret_cast<uint64_t>(dpack), reinterpret_cast<uint64_t>(dpack)};
    uint64_t out1[2] = {reinterpret_cast<uint64_t>(dy1), reinterpret_cast<uint64_t>(drout1)};
    uint64_t out2[2] = {reinterpret_cast<uint64_t>(dy2), reinterpret_cast<uint64_t>(drout2)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_fused_norm_ada_quant_sm120", in_zc, 6, out1, 2, &m_zc, 0), LASER_STATUS_OK);
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_fused_norm_ada_quant_sm120", in_zc, 6, out2, 2, &m_zc, 0), LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> hy1(M * K), hy2(M * K), hyref(M * K), hr1(M * K), hrref(M * K);
    EXPECT_EQ(cudaMemcpy(hy1.data(), dy1, M * K * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(hy2.data(), dy2, M * K * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(hyref.data(), dy_ref, M * K * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(hr1.data(), drout1, M * K * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(hrref.data(), drout_ref, M * K * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(hy1.data(), hy2.data(), hy1.size() * 2) == 0);
    EXPECT_TRUE(std::memcmp(hy1.data(), hyref.data(), hy1.size() * 2) == 0);
    EXPECT_TRUE(std::memcmp(hr1.data(), hrref.data(), hr1.size() * 2) == 0);

    cudaFree(dx); cudaFree(dres); cudaFree(dnw); cudaFree(dpack);
    cudaFree(drg_s); cudaFree(dsc_s); cudaFree(dsh_s);
    cudaFree(dy1); cudaFree(dy2); cudaFree(dy_ref);
    cudaFree(drout1); cudaFree(drout2); cudaFree(drout_ref);
  }

  // 2) K=4096 (KC=1024 Cluster S=4), M=40 K=6144 kloop, and M=40 N=6144 K=1536 GELU/SILU
  struct GemmCase { int M, N, K, epi; };
  const GemmCase cases[] = {
      {10, 1024, 4096, LASER_EPILOGUE_NONE},
      {40, 1536, 6144, LASER_EPILOGUE_NONE},
      {40, 6144, 1536, LASER_EPILOGUE_GELU},
      {40, 6144, 1536, LASER_EPILOGUE_SILU},
  };
  for (const auto& tc : cases) {
    const int M = tc.M, N = tc.N, K = tc.K;
    std::vector<uint16_t> ha(M * K), hbias(N);
    std::vector<float> ha_f(M * K);
    const float a_vals[4] = {0.25f, -0.5f, 0.5f, -0.25f};
    for (int m = 0; m < M; ++m) {
      for (int k = 0; k < K; ++k) {
        const float v = a_vals[(m * 3 + k) & 3];
        ha_f[m * K + k] = v;
        ha[m * K + k] = f32_to_bf16(v);
      }
    }
    for (int n = 0; n < N; ++n) hbias[n] = f32_to_bf16(0.05f * std::sin(0.02f * n));

    // W8A16 MXFP8
    {
      const int k_blks = K / 32;
      const int64_t sfb_sz = ((N + 127) / 128) * ((k_blks + 3) / 4) * 512LL;
      std::vector<uint8_t> hb(N * K), hsfb(sfb_sz, 127u);
      const uint8_t fp8_lut[4] = {0x38u, 0xb0u, 0x30u, 0xb8u};
      const float fp8_val[4] = {1.0f, -0.5f, 0.5f, -1.0f};
      for (int n = 0; n < N; ++n) {
        for (int kb = 0; kb < k_blks; ++kb) {
          hsfb[swizzle_idx(n, kb, k_blks)] = static_cast<uint8_t>(126 + ((n + kb) % 2));
        }
        for (int k = 0; k < K; ++k) hb[n * K + k] = fp8_lut[(n * 5 + k) & 3];
      }
      void *da = nullptr, *db = nullptr, *dsfb = nullptr, *dbias = nullptr, *dout1 = nullptr, *dout2 = nullptr;
      EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&db, hb.size()), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dsfb, hsfb.size()), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dbias, hbias.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dout1, M * N * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dout2, M * N * 2), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(db, hb.data(), hb.size(), cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dsfb, hsfb.data(), hsfb.size(), cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), hbias.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

      LaserKernelShapeMetaC mc{};
      laser_kernel_shape_meta_init(&mc);
      mc.M = M; mc.N = N; mc.K = K;
      mc.precision_mode = LASER_PRECISION_MXFP8; mc.mxfp8_inputs = 0;
      mc.has_bias = 1; mc.sf_layout = LASER_SF_SWIZZLED_128X4;
      mc.epilogue = tc.epi; mc.use_pdl = 1;
      uint64_t ins[4] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db),
                         reinterpret_cast<uint64_t>(dsfb), reinterpret_cast<uint64_t>(dbias)};
      uint64_t o1[1] = {reinterpret_cast<uint64_t>(dout1)};
      uint64_t o2[1] = {reinterpret_cast<uint64_t>(dout2)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, 4, o1, 1, &mc, 0), LASER_STATUS_OK);
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, 4, o2, 1, &mc, 0), LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      std::vector<uint16_t> ho1(M * N), ho2(M * N);
      EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho2.data(), dout2, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), ho1.size() * 2) == 0);

      // Verify sampled rows against analytical float reference
      std::vector<float> ref, got;
      for (int m : {0, M - 1}) {
        for (int n = 0; n < N; n += 17) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) {
            const float sc = ((n + (k >> 5)) % 2 == 0) ? 0.5f : 1.0f;
            acc += ha_f[m * K + k] * (fp8_val[(n * 5 + k) & 3] * sc);
          }
          float v = static_cast<float>(acc) + bf16_to_f32(hbias[n]);
          if (tc.epi == LASER_EPILOGUE_GELU) v = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
          else if (tc.epi == LASER_EPILOGUE_SILU) v = v / (1.0f + std::exp(-v));
          ref.push_back(v);
          got.push_back(bf16_to_f32(ho1[m * N + n]));
        }
      }
      int nans = 0;
      const double cos = compute_cos_and_check_nans(ref, got, &nans);
      EXPECT_EQ(nans, 0);
      EXPECT_TRUE(cos >= 0.9999);
      cudaFree(da); cudaFree(db); cudaFree(dsfb); cudaFree(dbias); cudaFree(dout1); cudaFree(dout2);
    }

    // W4A16 NVFP4
    {
      const int k_blks = K / 16;
      const int64_t sfb_sz = ((N + 127) / 128) * ((k_blks + 3) / 4) * 512LL;
      std::vector<uint8_t> hb(N * (K / 2)), hsfb(sfb_sz, 0x38u);
      // NVFP4 E2M1 codes: 0x2=+1.0, 0xa=-1.0, 0x1=+0.5, 0x9=-0.5
      const uint8_t fp4_code[4] = {0x2u, 0x9u, 0x1u, 0xau};
      const float fp4_val[4] = {1.0f, -0.5f, 0.5f, -1.0f};
      for (int n = 0; n < N; ++n) {
        for (int kb = 0; kb < k_blks; ++kb) {
          // UE4M3 0x38 = 1.0, 0x30 = 0.5
          hsfb[swizzle_idx(n, kb, k_blks)] = ((n + kb) % 2 == 0) ? 0x30u : 0x38u;
        }
        for (int kp = 0; kp < K / 2; ++kp) {
          const uint8_t lo = fp4_code[(n * 5 + 2 * kp) & 3];
          const uint8_t hi = fp4_code[(n * 5 + 2 * kp + 1) & 3];
          hb[n * (K / 2) + kp] = static_cast<uint8_t>(lo | (hi << 4));
        }
      }
      void *da = nullptr, *db = nullptr, *dsfb = nullptr, *dbias = nullptr, *dout1 = nullptr, *dout2 = nullptr;
      EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&db, hb.size()), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dsfb, hsfb.size()), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dbias, hbias.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dout1, M * N * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dout2, M * N * 2), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(db, hb.data(), hb.size(), cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dsfb, hsfb.data(), hsfb.size(), cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), hbias.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

      LaserKernelShapeMetaC mc{};
      laser_kernel_shape_meta_init(&mc);
      mc.M = M; mc.N = N; mc.K = K;
      mc.precision_mode = LASER_PRECISION_NVFP4; mc.mxfp8_inputs = 0;
      mc.has_bias = 1; mc.sf_layout = LASER_SF_SWIZZLED_128X4;
      mc.epilogue = tc.epi; mc.use_pdl = 1;
      uint64_t ins[4] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db),
                         reinterpret_cast<uint64_t>(dsfb), reinterpret_cast<uint64_t>(dbias)};
      uint64_t o1[1] = {reinterpret_cast<uint64_t>(dout1)};
      uint64_t o2[1] = {reinterpret_cast<uint64_t>(dout2)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, 4, o1, 1, &mc, 0), LASER_STATUS_OK);
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, 4, o2, 1, &mc, 0), LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      std::vector<uint16_t> ho1(M * N), ho2(M * N);
      EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho2.data(), dout2, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), ho1.size() * 2) == 0);

      std::vector<float> ref, got;
      for (int m : {0, M - 1}) {
        for (int n = 0; n < N; n += 17) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) {
            const float sc = ((n + (k >> 4)) % 2 == 0) ? 0.5f : 1.0f;
            acc += ha_f[m * K + k] * (fp4_val[(n * 5 + k) & 3] * sc);
          }
          float v = static_cast<float>(acc) + bf16_to_f32(hbias[n]);
          if (tc.epi == LASER_EPILOGUE_GELU) v = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
          else if (tc.epi == LASER_EPILOGUE_SILU) v = v / (1.0f + std::exp(-v));
          ref.push_back(v);
          got.push_back(bf16_to_f32(ho1[m * N + n]));
        }
      }
      int nans = 0;
      const double cos = compute_cos_and_check_nans(ref, got, &nans);
      EXPECT_EQ(nans, 0);
      EXPECT_TRUE(cos >= 0.9999);
      cudaFree(da); cudaFree(db); cudaFree(dsfb); cudaFree(dbias); cudaFree(dout1); cudaFree(dout2);
    }
  }

  // 3) BF16 N=4096 skinny dispatch
  {
    const int M = 16, N = 4096, K = 2048;
    std::vector<uint16_t> ha(M * K), hb(N * K);
    const float lut[4] = {0.25f, -0.5f, 0.5f, -0.25f};
    for (int i = 0; i < M * K; ++i) ha[i] = f32_to_bf16(lut[i & 3]);
    for (int i = 0; i < N * K; ++i) hb[i] = f32_to_bf16(lut[(i * 3) & 3]);
    void *da = nullptr, *db = nullptr, *dout1 = nullptr, *dout2 = nullptr;
    EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&db, hb.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout1, M * N * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout2, M * N * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    LaserKernelShapeMetaC mc{};
    laser_kernel_shape_meta_init(&mc);
    mc.M = M; mc.N = N; mc.K = K;
    mc.precision_mode = LASER_PRECISION_BF16; mc.use_pdl = 1;
    uint64_t ins[2] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db)};
    uint64_t o1[1] = {reinterpret_cast<uint64_t>(dout1)};
    uint64_t o2[1] = {reinterpret_cast<uint64_t>(dout2)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, 2, o1, 1, &mc, 0), LASER_STATUS_OK);
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, 2, o2, 1, &mc, 0), LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> ho1(M * N), ho2(M * N);
    EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho2.data(), dout2, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), ho1.size() * 2) == 0);
    std::vector<float> ref, got;
    for (int m : {0, M - 1}) {
      for (int n = 0; n < N; n += 64) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
          acc += lut[(m * K + k) & 3] * lut[((n * K + k) * 3) & 3];
        }
        ref.push_back(static_cast<float>(acc));
        got.push_back(bf16_to_f32(ho1[m * N + n]));
      }
    }
    int nans = 0;
    const double cos = compute_cos_and_check_nans(ref, got, &nans);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos >= 0.9999);
    cudaFree(da); cudaFree(db); cudaFree(dout1); cudaFree(dout2);
  }

  std::printf("  zero-copy ada offsets + K=4096 cluster + GELU/SILU + BF16 N=4096 PASSED\n");
}

void test_cuda_fused_skinny_glu_and_res_norm() {
  std::printf("[CUDA] test_cuda_fused_skinny_glu_and_res_norm...\n");
  auto swizzle_idx = [](int64_t row, int64_t kb, int64_t num_k_blks) -> int64_t {
    const int64_t num_k_tiles = (num_k_blks + 3) >> 2;
    return ((row >> 7) * num_k_tiles + (kb >> 2)) * 512 +
           ((row & 31) * 16 + ((row >> 5) & 3) * 4 + (kb & 3));
  };
  auto decode_e8m0_host = [](uint8_t s) -> float {
    return (s == 255) ? 0.0f : std::ldexp(1.0f, static_cast<int>(s) - 127);
  };
  auto decode_fp8_host = [](uint8_t b) -> float {
    // Handles exact test codes: 0x38(+1), 0xb8(-1), 0x30(+0.5), 0xb0(-0.5) or general FP8 via CUDA/fallback
    if (b == 0x38u) return 1.0f;
    if (b == 0xb8u) return -1.0f;
    if (b == 0x30u) return 0.5f;
    if (b == 0xb0u) return -0.5f;
    int sign = (b >> 7) & 1;
    int exp = (b >> 3) & 0xf;
    int man = b & 0x7;
    float v = (exp == 0) ? std::ldexp(static_cast<float>(man) / 8.0f, -6)
                         : std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
    return sign ? -v : v;
  };
  const uint8_t fp8_lut[4] = {0x38u, 0xb0u, 0x30u, 0xb8u};
  const float fp8_val[4] = {1.0f, -0.5f, 0.5f, -1.0f};
  const uint8_t fp4_code[4] = {0x2u, 0x9u, 0x1u, 0xau};
  const float fp4_val[4] = {1.0f, -0.5f, 0.5f, -1.0f};
  const float a_lut[4] = {0.25f, -0.5f, 0.5f, -0.25f};

  // 1) Fused GateUp + SwiGLU / GeGLU across BF16, W8A16, W4A16, W8A8 & quantize_out = NONE / MXFP8
  for (int prec : {int(LASER_PRECISION_BF16), int(LASER_PRECISION_MXFP8), int(LASER_PRECISION_NVFP4), 99 /*W8A8*/}) {
    const bool is_w8a8 = (prec == 99);
    const int eff_prec = is_w8a8 ? LASER_PRECISION_MXFP8 : prec;
    const int M = (prec == LASER_PRECISION_NVFP4) ? 10 : 16;
    const int H = 1024;
    const int N = 2 * H;  // packed [Gate | Up]
    const int K = 1024;
    for (int epi : {int(LASER_EPILOGUE_SWIGLU), int(LASER_EPILOGUE_GEGLU)}) {
      for (int qout : {0, int(LASER_PRECISION_MXFP8)}) {
        std::vector<uint16_t> ha_bf(M * K), hb_bf(N * K), hbias(N);
        std::vector<uint8_t> ha_q(M * K), hb_q(N * (prec == LASER_PRECISION_NVFP4 ? K / 2 : K));
        std::vector<float> ha_f(M * K);
        for (int m = 0; m < M; ++m) {
          for (int k = 0; k < K; ++k) {
            if (is_w8a8) {
              ha_q[m * K + k] = fp8_lut[(m * 3 + k) & 3];
              ha_f[m * K + k] = fp8_val[(m * 3 + k) & 3];
            } else {
              ha_f[m * K + k] = a_lut[(m * 3 + k) & 3];
              ha_bf[m * K + k] = f32_to_bf16(ha_f[m * K + k]);
            }
          }
        }
        const int kb_w = (prec == LASER_PRECISION_NVFP4) ? (K / 16) : (K / 32);
        const int64_t sfb_sz = ((N + 127) / 128) * ((kb_w + 3) / 4) * 512LL;
        std::vector<uint8_t> hsfb(sfb_sz, (prec == LASER_PRECISION_NVFP4) ? 0x38u : 127u);
        std::vector<uint8_t> hsfa(((M + 127) / 128) * ((kb_w + 3) / 4) * 512LL, 127u);
        for (int n = 0; n < N; ++n) {
          hbias[n] = f32_to_bf16(0.05f * std::sin(0.013f * n));
          if (prec == LASER_PRECISION_BF16) {
            for (int k = 0; k < K; ++k) hb_bf[n * K + k] = f32_to_bf16(a_lut[(n * 5 + k) & 3]);
          } else if (prec == LASER_PRECISION_NVFP4) {
            for (int kp = 0; kp < K / 2; ++kp) {
              hb_q[n * (K / 2) + kp] = static_cast<uint8_t>(
                  fp4_code[(n * 5 + 2 * kp) & 3] | (fp4_code[(n * 5 + 2 * kp + 1) & 3] << 4));
            }
          } else {
            for (int k = 0; k < K; ++k) hb_q[n * K + k] = fp8_lut[(n * 5 + k) & 3];
          }
        }

        void *da = nullptr, *db = nullptr, *dsfa = nullptr, *dsfb = nullptr, *dbias = nullptr;
        void *do1 = nullptr, *do2 = nullptr, *dsc1 = nullptr, *dsc2 = nullptr;
        EXPECT_EQ(cudaMalloc(&da, is_w8a8 ? ha_q.size() : ha_bf.size() * 2), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&db, (prec == LASER_PRECISION_BF16) ? hb_bf.size() * 2 : hb_q.size()), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&dsfa, hsfa.size()), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&dsfb, hsfb.size()), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&dbias, hbias.size() * 2), cudaSuccess);
        const size_t out_bytes = (qout == LASER_PRECISION_MXFP8) ? (M * H) : (M * H * 2);
        const int kb_out = H / 32;
        const size_t sc_bytes = ((M + 127) / 128) * ((kb_out + 3) / 4) * 512ULL;
        EXPECT_EQ(cudaMalloc(&do1, out_bytes), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&do2, out_bytes), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&dsc1, sc_bytes), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&dsc2, sc_bytes), cudaSuccess);
        EXPECT_EQ(cudaMemset(dsc1, 0, sc_bytes), cudaSuccess);
        EXPECT_EQ(cudaMemset(dsc2, 0, sc_bytes), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(da, is_w8a8 ? static_cast<const void*>(ha_q.data()) : ha_bf.data(),
                             is_w8a8 ? ha_q.size() : ha_bf.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(db, (prec == LASER_PRECISION_BF16) ? static_cast<const void*>(hb_bf.data()) : hb_q.data(),
                             (prec == LASER_PRECISION_BF16) ? hb_bf.size() * 2 : hb_q.size(), cudaMemcpyHostToDevice), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(dsfa, hsfa.data(), hsfa.size(), cudaMemcpyHostToDevice), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(dsfb, hsfb.data(), hsfb.size(), cudaMemcpyHostToDevice), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), hbias.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

        LaserKernelShapeMetaC mc{};
        laser_kernel_shape_meta_init(&mc);
        mc.M = M; mc.N = N; mc.K = K;
        mc.precision_mode = eff_prec;
        mc.mxfp8_inputs = is_w8a8 ? 1 : 0;
        mc.quantize_out = qout;
        mc.sf_layout = LASER_SF_SWIZZLED_128X4;
        mc.has_bias = 1;
        mc.epilogue = epi;
        mc.use_pdl = 1;

        uint64_t ins[5]{};
        size_t n_in = 0;
        ins[n_in++] = reinterpret_cast<uint64_t>(da);
        ins[n_in++] = reinterpret_cast<uint64_t>(db);
        if (is_w8a8) ins[n_in++] = reinterpret_cast<uint64_t>(dsfa);
        if (prec != LASER_PRECISION_BF16) ins[n_in++] = reinterpret_cast<uint64_t>(dsfb);
        ins[n_in++] = reinterpret_cast<uint64_t>(dbias);
        uint64_t o1[2] = {reinterpret_cast<uint64_t>(do1), reinterpret_cast<uint64_t>(dsc1)};
        uint64_t o2[2] = {reinterpret_cast<uint64_t>(do2), reinterpret_cast<uint64_t>(dsc2)};
        const size_t n_out = (qout == LASER_PRECISION_MXFP8) ? 2 : 1;
        EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, n_in, o1, n_out, &mc, 0), LASER_STATUS_OK);
        EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, n_in, o2, n_out, &mc, 0), LASER_STATUS_OK);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<uint8_t> ho1(out_bytes), ho2(out_bytes), hsc1(sc_bytes), hsc2(sc_bytes);
        EXPECT_EQ(cudaMemcpy(ho1.data(), do1, out_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(ho2.data(), do2, out_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), out_bytes) == 0);
        if (qout == LASER_PRECISION_MXFP8) {
          EXPECT_EQ(cudaMemcpy(hsc1.data(), dsc1, sc_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
          EXPECT_EQ(cudaMemcpy(hsc2.data(), dsc2, sc_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
          EXPECT_TRUE(std::memcmp(hsc1.data(), hsc2.data(), sc_bytes) == 0);
        }

        std::vector<float> ref, got;
        for (int m : {0, M - 1}) {
          for (int h = 0; h < H; h += 13) {
            double ag = 0.0, au = 0.0;
            for (int k = 0; k < K; ++k) {
              const float wg = (prec == LASER_PRECISION_BF16) ? a_lut[(h * 5 + k) & 3]
                             : (prec == LASER_PRECISION_NVFP4 ? fp4_val[(h * 5 + k) & 3] : fp8_val[(h * 5 + k) & 3]);
              const float wu = (prec == LASER_PRECISION_BF16) ? a_lut[((h + H) * 5 + k) & 3]
                             : (prec == LASER_PRECISION_NVFP4 ? fp4_val[((h + H) * 5 + k) & 3] : fp8_val[((h + H) * 5 + k) & 3]);
              ag += ha_f[m * K + k] * wg;
              au += ha_f[m * K + k] * wu;
            }
            const float gv = static_cast<float>(ag) + bf16_to_f32(hbias[h]);
            const float uv = static_cast<float>(au) + bf16_to_f32(hbias[h + H]);
            const float act = (epi == LASER_EPILOGUE_GEGLU)
                ? (0.5f * gv * (1.0f + std::tanh(0.7978845608028654f * (gv + 0.044715f * gv * gv * gv))))
                : (gv / (1.0f + std::exp(-gv)));
            ref.push_back(act * uv);
            if (qout == LASER_PRECISION_MXFP8) {
              const float sc = decode_e8m0_host(hsc1[swizzle_idx(m, h >> 5, kb_out)]);
              got.push_back(decode_fp8_host(ho1[m * H + h]) * sc);
            } else {
              const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ho1.data());
              got.push_back(bf16_to_f32(p16[m * H + h]));
            }
          }
        }
        int nans = 0;
        const double cos = compute_cos_and_check_nans(ref, got, &nans);
        EXPECT_EQ(nans, 0);
        EXPECT_TRUE(cos >= 0.999);

        cudaFree(da); cudaFree(db); cudaFree(dsfa); cudaFree(dsfb); cudaFree(dbias);
        cudaFree(do1); cudaFree(do2); cudaFree(dsc1); cudaFree(dsc2);
      }
    }
  }

  // 2) Fused Residual + RMSNorm (+ ResGate + AdaScale/Shift + zero-copy offsets + MXFP8 out)
  for (int prec : {LASER_PRECISION_BF16, LASER_PRECISION_MXFP8, LASER_PRECISION_NVFP4}) {
    const int M = (prec == LASER_PRECISION_NVFP4) ? 10 : 16;
    const int N = 1024;
    const int K = 1024;
    for (int qout : {0, int(LASER_PRECISION_MXFP8)}) {
      std::vector<uint16_t> ha_bf(M * K), hb_bf(N * K), hbias(N), hres(M * N), hnw(N);
      std::vector<uint16_t> hpack(M * 3 * N);  // per-row [res_gate, ada_scale, ada_shift]
      std::vector<uint8_t> hb_q(N * (prec == LASER_PRECISION_NVFP4 ? K / 2 : K));
      std::vector<float> ha_f(M * K);
      for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
          ha_f[m * K + k] = a_lut[(m * 3 + k) & 3];
          ha_bf[m * K + k] = f32_to_bf16(ha_f[m * K + k]);
        }
        for (int n = 0; n < N; ++n) {
          hres[m * N + n] = f32_to_bf16(0.3f * std::cos(0.019f * (m * N + n)));
          hpack[m * 3 * N + n] = f32_to_bf16(0.9f + 0.1f * std::sin(0.01f * (m * N + n)));        // res_gate at off 0
          hpack[m * 3 * N + N + n] = f32_to_bf16(0.15f * std::cos(0.02f * (m * N + n)));         // ada_scale at off N
          hpack[m * 3 * N + 2 * N + n] = f32_to_bf16(-0.08f * std::sin(0.03f * (m * N + n)));    // ada_shift at off 2N
        }
      }
      const int kb_w = (prec == LASER_PRECISION_NVFP4) ? (K / 16) : (K / 32);
      const int64_t sfb_sz = ((N + 127) / 128) * ((kb_w + 3) / 4) * 512LL;
      std::vector<uint8_t> hsfb(sfb_sz, (prec == LASER_PRECISION_NVFP4) ? 0x38u : 127u);
      for (int n = 0; n < N; ++n) {
        hbias[n] = f32_to_bf16(0.05f * std::sin(0.011f * n));
        hnw[n] = f32_to_bf16(1.0f + 0.1f * std::sin(0.007f * n));
        if (prec == LASER_PRECISION_BF16) {
          for (int k = 0; k < K; ++k) hb_bf[n * K + k] = f32_to_bf16(a_lut[(n * 5 + k) & 3]);
        } else if (prec == LASER_PRECISION_NVFP4) {
          for (int kp = 0; kp < K / 2; ++kp) {
            hb_q[n * (K / 2) + kp] = static_cast<uint8_t>(
                fp4_code[(n * 5 + 2 * kp) & 3] | (fp4_code[(n * 5 + 2 * kp + 1) & 3] << 4));
          }
        } else {
          for (int k = 0; k < K; ++k) hb_q[n * K + k] = fp8_lut[(n * 5 + k) & 3];
        }
      }

      void *da = nullptr, *db = nullptr, *dsfb = nullptr, *dbias = nullptr;
      void *dres = nullptr, *dpack = nullptr, *dnw = nullptr;
      void *do1 = nullptr, *do2 = nullptr, *dsc1 = nullptr, *dsc2 = nullptr, *dro1 = nullptr, *dro2 = nullptr;
      EXPECT_EQ(cudaMalloc(&da, ha_bf.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&db, (prec == LASER_PRECISION_BF16) ? hb_bf.size() * 2 : hb_q.size()), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dsfb, hsfb.size()), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dbias, hbias.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dres, hres.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dpack, hpack.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dnw, hnw.size() * 2), cudaSuccess);
      const size_t out_bytes = (qout == LASER_PRECISION_MXFP8) ? (M * N) : (M * N * 2);
      const int kb_out = N / 32;
      const size_t sc_bytes = ((M + 127) / 128) * ((kb_out + 3) / 4) * 512ULL;
      EXPECT_EQ(cudaMalloc(&do1, out_bytes), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&do2, out_bytes), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dsc1, sc_bytes), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dsc2, sc_bytes), cudaSuccess);
      EXPECT_EQ(cudaMemset(dsc1, 0, sc_bytes), cudaSuccess);
      EXPECT_EQ(cudaMemset(dsc2, 0, sc_bytes), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dro1, M * N * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dro2, M * N * 2), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(da, ha_bf.data(), ha_bf.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(db, (prec == LASER_PRECISION_BF16) ? static_cast<const void*>(hb_bf.data()) : hb_q.data(),
                           (prec == LASER_PRECISION_BF16) ? hb_bf.size() * 2 : hb_q.size(), cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dsfb, hsfb.data(), hsfb.size(), cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), hbias.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dres, hres.data(), hres.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dpack, hpack.data(), hpack.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dnw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

      LaserKernelShapeMetaC mc{};
      laser_kernel_shape_meta_init(&mc);
      mc.M = M; mc.N = N; mc.K = K;
      mc.precision_mode = prec;
      mc.quantize_out = qout;
      mc.sf_layout = LASER_SF_SWIZZLED_128X4;
      mc.epilogue = LASER_EPILOGUE_RES_ADARMS;
      mc.has_bias = 1; mc.has_residual = 1; mc.has_res_gate = 1; mc.has_norm_w = 1;
      mc.has_ada_scale = 1; mc.has_ada_shift = 1;
      mc.ada_add_one = 1; mc.ada_broadcast = 0; mc.eps = 1e-6f;
      mc.offsets[0] = N;       // ada_scale
      mc.offsets[1] = 2 * N;   // ada_shift
      mc.offsets[2] = 0;       // res_gate
      mc.dims[0] = 3 * N;      // parent row stride
      mc.use_pdl = 1;

      uint64_t ins[9]{};
      size_t n_in = 0;
      ins[n_in++] = reinterpret_cast<uint64_t>(da);
      ins[n_in++] = reinterpret_cast<uint64_t>(db);
      if (prec != LASER_PRECISION_BF16) ins[n_in++] = reinterpret_cast<uint64_t>(dsfb);
      ins[n_in++] = reinterpret_cast<uint64_t>(dbias);
      ins[n_in++] = reinterpret_cast<uint64_t>(dres);
      ins[n_in++] = reinterpret_cast<uint64_t>(dpack);
      ins[n_in++] = reinterpret_cast<uint64_t>(dnw);
      ins[n_in++] = reinterpret_cast<uint64_t>(dpack);
      ins[n_in++] = reinterpret_cast<uint64_t>(dpack);

      uint64_t o1[3]{}, o2[3]{};
      size_t n_out = 0;
      o1[0] = reinterpret_cast<uint64_t>(do1);
      o2[0] = reinterpret_cast<uint64_t>(do2);
      if (qout == LASER_PRECISION_MXFP8) {
        o1[1] = reinterpret_cast<uint64_t>(dsc1);
        o2[1] = reinterpret_cast<uint64_t>(dsc2);
        o1[2] = reinterpret_cast<uint64_t>(dro1);
        o2[2] = reinterpret_cast<uint64_t>(dro2);
        n_out = 3;
      } else {
        o1[1] = reinterpret_cast<uint64_t>(dro1);
        o2[1] = reinterpret_cast<uint64_t>(dro2);
        n_out = 2;
      }
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, n_in, o1, n_out, &mc, 0), LASER_STATUS_OK);
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, n_in, o2, n_out, &mc, 0), LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      std::vector<uint8_t> ho1(out_bytes), ho2(out_bytes), hsc1(sc_bytes), hsc2(sc_bytes);
      std::vector<uint16_t> hro1(M * N), hro2(M * N);
      EXPECT_EQ(cudaMemcpy(ho1.data(), do1, out_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho2.data(), do2, out_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(hro1.data(), dro1, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(hro2.data(), dro2, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), out_bytes) == 0);
      EXPECT_TRUE(std::memcmp(hro1.data(), hro2.data(), M * N * 2) == 0);

      if (qout == LASER_PRECISION_MXFP8) {
        EXPECT_EQ(cudaMemcpy(hsc1.data(), dsc1, sc_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(hsc2.data(), dsc2, sc_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_TRUE(std::memcmp(hsc1.data(), hsc2.data(), sc_bytes) == 0);
      }

      std::vector<float> ref_n, got_n, ref_r, got_r;
      for (int m : {0, M - 1}) {
        double sq = 0.0;
        std::vector<float> row_rv(N);
        for (int n = 0; n < N; ++n) {
          double acc = 0.0;
          for (int k = 0; k < K; ++k) {
            const float wv = (prec == LASER_PRECISION_BF16) ? a_lut[(n * 5 + k) & 3]
                           : (prec == LASER_PRECISION_NVFP4 ? fp4_val[(n * 5 + k) & 3] : fp8_val[(n * 5 + k) & 3]);
            acc += ha_f[m * K + k] * wv;
          }
          const float gv = static_cast<float>(acc) + bf16_to_f32(hbias[n]);
          const float rg = bf16_to_f32(hpack[m * 3 * N + n]);
          const float rv = bf16_to_f32(hres[m * N + n]) + gv * rg;
          row_rv[n] = rv;
          sq += static_cast<double>(rv) * rv;
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / N) + 1e-6f);
        for (int n = 0; n < N; n += 13) {
          const float y = row_rv[n] * inv_rms * bf16_to_f32(hnw[n]) *
                                (1.0f + bf16_to_f32(hpack[m * 3 * N + N + n])) +
                            bf16_to_f32(hpack[m * 3 * N + 2 * N + n]);
          ref_r.push_back(row_rv[n]);
          got_r.push_back(bf16_to_f32(hro1[m * N + n]));
          ref_n.push_back(y);
          if (qout == LASER_PRECISION_MXFP8) {
            const float sc = decode_e8m0_host(hsc1[swizzle_idx(m, n >> 5, kb_out)]);
            got_n.push_back(decode_fp8_host(ho1[m * N + n]) * sc);
          } else {
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ho1.data());
            got_n.push_back(bf16_to_f32(p16[m * N + n]));
          }
        }
      }
      int nans_r = 0, nans_n = 0;
      EXPECT_TRUE(compute_cos_and_check_nans(ref_r, got_r, &nans_r) >= 0.9999);
      EXPECT_EQ(nans_r, 0);
      EXPECT_TRUE(compute_cos_and_check_nans(ref_n, got_n, &nans_n) >= 0.999);
      EXPECT_EQ(nans_n, 0);

      cudaFree(da); cudaFree(db); cudaFree(dsfb); cudaFree(dbias);
      cudaFree(dres); cudaFree(dpack); cudaFree(dnw);
      cudaFree(do1); cudaFree(do2); cudaFree(dsc1); cudaFree(dsc2); cudaFree(dro1); cudaFree(dro2);
    }
  }

  std::printf("  fused skinny SWIGLU/GEGLU + RES_ADARMS (BF16/W8A16/W4A16/W8A8, BF16+MXFP8 out) PASSED\n");
}

void test_cuda_phase1_sota_ports() {
  std::printf("[CUDA] test_cuda_phase1_sota_ports...\n");

  auto fp8_e4m3_to_f32 = [](uint8_t b) -> float {
    const int sign = (b >> 7) & 1;
    const int exp = (b >> 3) & 0xF;
    const int man = b & 0x7;
    if (exp == 0xF && man == 0x7) return std::nanf("");
    const float v = (exp == 0) ? std::ldexp(static_cast<float>(man) / 8.0f, -6)
                               : std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
    return sign ? -v : v;
  };

  const uint8_t fp8_lut[4] = {0x38u /*1.0*/, 0xBCu /*-1.5*/, 0x34u /*0.75*/, 0xB4u /*-0.75*/};
  const float fp8_val[4] = {1.0f, -1.5f, 0.75f, -0.75f};
  const uint8_t fp4_code[4] = {0x2u /*1.0*/, 0xBu /*-1.5*/, 0x1u /*0.5*/, 0x9u /*-0.5*/};

  // 1) xinfer smallm_bf16_sm120 (M=16/32, N=2560, K=1024)
  for (int M : {16, 32}) {
    const int N = 2560, K = 1024;
    std::vector<uint16_t> ha(M * K), hb(N * K), hbias(N), ho1(M * N), ho2(M * N);
    for (int i = 0; i < M * K; ++i) ha[i] = f32_to_bf16(0.25f * std::sin(0.017f * i));
    for (int i = 0; i < N * K; ++i) hb[i] = f32_to_bf16(0.25f * std::cos(0.011f * i));
    for (int i = 0; i < N; ++i) hbias[i] = f32_to_bf16(0.05f * std::sin(0.03f * i));
    void *da = nullptr, *db = nullptr, *dbias = nullptr, *do1 = nullptr, *do2 = nullptr;
    EXPECT_EQ(cudaMalloc(&da, M * K * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&db, N * K * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dbias, N * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do1, M * N * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do2, M * N * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(da, ha.data(), M * K * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(db, hb.data(), N * K * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), N * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC mc{};
    laser_kernel_shape_meta_init(&mc);
    mc.M = M; mc.N = N; mc.K = K;
    mc.precision_mode = LASER_PRECISION_BF16;
    mc.has_bias = 1;
    mc.use_pdl = 1;
    uint64_t ins[3] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db), reinterpret_cast<uint64_t>(dbias)};
    uint64_t o1[1] = {reinterpret_cast<uint64_t>(do1)};
    uint64_t o2[1] = {reinterpret_cast<uint64_t>(do2)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, 3, o1, 1, &mc, 0), LASER_STATUS_OK);
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, 3, o2, 1, &mc, 0), LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho1.data(), do1, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho2.data(), do2, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), M * N * 2) == 0);
    std::vector<float> ref, got;
    for (int m : {0, M - 1}) {
      for (int n = 0; n < N; n += 17) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += bf16_to_f32(ha[m * K + k]) * bf16_to_f32(hb[n * K + k]);
        ref.push_back(static_cast<float>(acc) + bf16_to_f32(hbias[n]));
        got.push_back(bf16_to_f32(ho1[m * N + n]));
      }
    }
    int nans = 0;
    EXPECT_TRUE(compute_cos_and_check_nans(ref, got, &nans) >= 0.9999);
    EXPECT_EQ(nans, 0);
    cudaFree(da); cudaFree(db); cudaFree(dbias); cudaFree(do1); cudaFree(do2);
  }

  // 2) BF16 GateUp+GLU (M=128 mid-M tile + M=512 persistent Stream-K TMA, SWIGLU & GEGLU)
  for (int M : {128, 512}) {
    const int H = 1024, K = 512;
    for (int epi : {int(LASER_EPILOGUE_SWIGLU), int(LASER_EPILOGUE_GEGLU)}) {
      std::vector<uint16_t> ha(M * K), hb(2 * H * K), hbias(2 * H), ho1(M * H), ho2(M * H);
      for (int i = 0; i < M * K; ++i) ha[i] = f32_to_bf16(0.25f * std::sin(0.013f * i));
      for (int i = 0; i < 2 * H * K; ++i) hb[i] = f32_to_bf16(0.25f * std::cos(0.019f * i));
      for (int i = 0; i < 2 * H; ++i) hbias[i] = f32_to_bf16(0.03f * std::sin(0.023f * i));
      void *da = nullptr, *db = nullptr, *dbias = nullptr, *do1 = nullptr, *do2 = nullptr;
      EXPECT_EQ(cudaMalloc(&da, M * K * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&db, 2 * H * K * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dbias, 2 * H * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&do1, M * H * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&do2, M * H * 2), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(da, ha.data(), M * K * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(db, hb.data(), 2 * H * K * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), 2 * H * 2, cudaMemcpyHostToDevice), cudaSuccess);

      LaserKernelShapeMetaC mc{};
      laser_kernel_shape_meta_init(&mc);
      mc.M = M; mc.N = 2 * H; mc.K = K; mc.hidden_dim = H;
      mc.precision_mode = LASER_PRECISION_BF16;
      mc.has_bias = 1; mc.epilogue = epi; mc.use_pdl = 1;
      uint64_t ins[3] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db), reinterpret_cast<uint64_t>(dbias)};
      uint64_t o1[1] = {reinterpret_cast<uint64_t>(do1)};
      uint64_t o2[1] = {reinterpret_cast<uint64_t>(do2)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_tma_streamk_glu_bf16_sm120", ins, 3, o1, 1, &mc, 0), LASER_STATUS_OK);
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_tma_streamk_glu_bf16_sm120", ins, 3, o2, 1, &mc, 0), LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho1.data(), do1, M * H * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho2.data(), do2, M * H * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), M * H * 2) == 0);
      std::vector<float> ref, got;
      for (int m : {0, M / 2, M - 1}) {
        for (int h = 0; h < H; h += 19) {
          double ag = 0.0, au = 0.0;
          for (int k = 0; k < K; ++k) {
            ag += bf16_to_f32(ha[m * K + k]) * bf16_to_f32(hb[h * K + k]);
            au += bf16_to_f32(ha[m * K + k]) * bf16_to_f32(hb[(H + h) * K + k]);
          }
          const float gv = static_cast<float>(ag) + bf16_to_f32(hbias[h]);
          const float uv = static_cast<float>(au) + bf16_to_f32(hbias[H + h]);
          const float act = (epi == LASER_EPILOGUE_GEGLU)
              ? (0.5f * gv * (1.0f + std::tanh(0.7978845608028654f * (gv + 0.044715f * gv * gv * gv))))
              : (gv / (1.0f + std::exp(-gv)));
          ref.push_back(act * uv);
          got.push_back(bf16_to_f32(ho1[m * H + h]));
        }
      }
      int nans = 0;
      EXPECT_TRUE(compute_cos_and_check_nans(ref, got, &nans) >= 0.999);
      EXPECT_EQ(nans, 0);
      cudaFree(da); cudaFree(db); cudaFree(dbias); cudaFree(do1); cudaFree(do2);
    }
  }

  // 3) xinfer tile_mxfp8_sm120 (pack nk_tile256 -> gelu_quant128 & residual)
  {
    const int M = 64, N = 256, K = 256;
    const int kb = K / 32;
    const size_t sfa_sz = ((M + 127) / 128) * ((kb + 3) / 4) * 512ULL;
    const size_t sfb_sz = ((N + 127) / 128) * ((kb + 3) / 4) * 512ULL;
    const size_t w_pk_sz = static_cast<size_t>(N / 256) * (K / 64) * (256 * 64 + 1024);
    std::vector<uint8_t> ha(M * K), hb(N * K), hsfa(sfa_sz, 127u), hsfb(sfb_sz, 127u);
    std::vector<uint16_t> hbias(N), hres(M * N);
    for (int m = 0; m < M; ++m)
      for (int k = 0; k < K; ++k) ha[m * K + k] = fp8_lut[(m + k) & 3];
    for (int n = 0; n < N; ++n) {
      hbias[n] = f32_to_bf16(0.05f * std::sin(0.021f * n));
      for (int k = 0; k < K; ++k) hb[n * K + k] = fp8_lut[(n * 3 + k) & 3];
    }
    for (int i = 0; i < M * N; ++i) hres[i] = f32_to_bf16(0.1f * std::cos(0.011f * i));

    void *da = nullptr, *db = nullptr, *dsfa = nullptr, *dsfb = nullptr, *dw_pk = nullptr, *dbias = nullptr, *dres = nullptr;
    void *do1 = nullptr, *do2 = nullptr, *dsc1 = nullptr, *dsc2 = nullptr;
    EXPECT_EQ(cudaMalloc(&da, M * K), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&db, N * K), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsfa, sfa_sz), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsfb, sfb_sz), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dw_pk, w_pk_sz), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dbias, N * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dres, M * N * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do1, M * N * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do2, M * N * 2), cudaSuccess);
    const size_t sc_out_sz = ((M + 127) / 128) * (((N / 32) + 3) / 4) * 512ULL;
    EXPECT_EQ(cudaMalloc(&dsc1, sc_out_sz), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsc2, sc_out_sz), cudaSuccess);
    EXPECT_EQ(cudaMemset(dsc1, 0, sc_out_sz), cudaSuccess);
    EXPECT_EQ(cudaMemset(dsc2, 0, sc_out_sz), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(da, ha.data(), M * K, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(db, hb.data(), N * K, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsfa, hsfa.data(), sfa_sz, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsfb, hsfb.data(), sfb_sz, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), N * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dres, hres.data(), M * N * 2, cudaMemcpyHostToDevice), cudaSuccess);

    EXPECT_EQ(laser_pack_mxfp8_nk_tile256_sm120(db, dsfb, LASER_SF_SWIZZLED_128X4, dw_pk, N, K, 0, 0), 0);

    // 3a) gelu_quant128
    LaserKernelShapeMetaC mc{};
    laser_kernel_shape_meta_init(&mc);
    mc.M = M; mc.N = N; mc.K = K;
    mc.precision_mode = LASER_PRECISION_MXFP8;
    mc.mxfp8_inputs = 1;
    mc.sf_layout = LASER_SF_NK_TILE256;
    mc.has_bias = 1;
    mc.epilogue = LASER_EPILOGUE_GELU;
    mc.quantize_out = LASER_PRECISION_MXFP8;
    mc.use_pdl = 1;
    uint64_t ins[4] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(dw_pk),
                       reinterpret_cast<uint64_t>(dsfa), reinterpret_cast<uint64_t>(dbias)};
    uint64_t o1[2] = {reinterpret_cast<uint64_t>(do1), reinterpret_cast<uint64_t>(dsc1)};
    uint64_t o2[2] = {reinterpret_cast<uint64_t>(do2), reinterpret_cast<uint64_t>(dsc2)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_tile_mxfp8_sm120", ins, 4, o1, 2, &mc, 0), LASER_STATUS_OK);
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_tile_mxfp8_sm120", ins, 4, o2, 2, &mc, 0), LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint8_t> ho1(M * N), ho2(M * N), hsc1(sc_out_sz), hsc2(sc_out_sz);
    EXPECT_EQ(cudaMemcpy(ho1.data(), do1, M * N, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho2.data(), do2, M * N, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(hsc1.data(), dsc1, sc_out_sz, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(hsc2.data(), dsc2, sc_out_sz, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), M * N) == 0);
    EXPECT_TRUE(std::memcmp(hsc1.data(), hsc2.data(), sc_out_sz) == 0);

    std::vector<float> ref_g, got_g;
    for (int m = 0; m < M; m += 7) {
      for (int n = 0; n < N; n += 11) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += fp8_val[(m + k) & 3] * fp8_val[(n * 3 + k) & 3];
        const float x = static_cast<float>(acc) + bf16_to_f32(hbias[n]);
        ref_g.push_back(0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))));
        const int kb_o = n / 32;
        const int nkt = ((N / 32) + 3) / 4;
        const size_t sidx = ((m / 128) * nkt + (kb_o / 4)) * 512ULL + (m & 31) * 16 + ((m >> 5) & 3) * 4 + (kb_o & 3);
        const float sc = std::ldexp(1.0f, static_cast<int>(hsc1[sidx]) - 127);
        got_g.push_back(fp8_e4m3_to_f32(ho1[m * N + n]) * sc);
      }
    }
    int nans = 0;
    EXPECT_TRUE(compute_cos_and_check_nans(ref_g, got_g, &nans) >= 0.999);
    EXPECT_EQ(nans, 0);

    // 3b) residual_kernel
    mc.epilogue = LASER_EPILOGUE_RESIDUAL_ADD;
    mc.quantize_out = 0;
    mc.has_residual = 1;
    uint64_t ins_r[5] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(dw_pk),
                         reinterpret_cast<uint64_t>(dsfa), reinterpret_cast<uint64_t>(dbias),
                         reinterpret_cast<uint64_t>(dres)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_tile_mxfp8_sm120", ins_r, 5, o1, 1, &mc, 0), LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> hro(M * N);
    EXPECT_EQ(cudaMemcpy(hro.data(), do1, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    std::vector<float> ref_r, got_r;
    for (int m = 0; m < M; m += 7) {
      for (int n = 0; n < N; n += 11) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += fp8_val[(m + k) & 3] * fp8_val[(n * 3 + k) & 3];
        ref_r.push_back(static_cast<float>(acc) + bf16_to_f32(hbias[n]) + bf16_to_f32(hres[m * N + n]));
        got_r.push_back(bf16_to_f32(hro[m * N + n]));
      }
    }
    EXPECT_TRUE(compute_cos_and_check_nans(ref_r, got_r, &nans) >= 0.9999);
    EXPECT_EQ(nans, 0);

    cudaFree(da); cudaFree(db); cudaFree(dsfa); cudaFree(dsfb); cudaFree(dw_pk);
    cudaFree(dbias); cudaFree(dres); cudaFree(do1); cudaFree(do2); cudaFree(dsc1); cudaFree(dsc2);
  }

  // 4) Cluster Split-KV FROM_QKV + D=72 Stream-K ViT + FP8 128x64 Causal GQA
  {
    const int M = 8, L_kv = 544, prefix = 536, Hq = 8, Hkv = 1, D = 256;
    const int qkv_cols = (Hq + 2 * Hkv) * D;
    std::vector<uint16_t> hqkv(M * qkv_cols), hrope(M * D), hk(L_kv * Hkv * D), hv(L_kv * Hkv * D);
    for (int i = 0; i < M * qkv_cols; ++i) hqkv[i] = f32_to_bf16(0.2f * std::sin(0.017f * i));
    for (int i = 0; i < M * D; i += 2) {
      const float ang = 0.01f * (i / 2);
      hrope[i] = f32_to_bf16(std::cos(ang));
      hrope[i + 1] = f32_to_bf16(std::sin(ang));
    }
    for (int i = 0; i < L_kv * Hkv * D; ++i) {
      hk[i] = f32_to_bf16(0.2f * std::cos(0.013f * i));
      hv[i] = f32_to_bf16(0.2f * std::sin(0.019f * i));
    }
    void *dqkv = nullptr, *drope = nullptr, *dk = nullptr, *dv = nullptr, *do1 = nullptr, *do2 = nullptr;
    EXPECT_EQ(cudaMalloc(&dqkv, hqkv.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&drope, hrope.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dk, hk.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dv, hv.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do1, M * Hq * D * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do2, M * Hq * D * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dqkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(drope, hrope.data(), hrope.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    const float sc = 1.0f / std::sqrt(static_cast<float>(D));
    EXPECT_EQ(laser_curated_splitkv_attn_qkv_sm120(
                  dqkv, drope, dk, dv, nullptr, do1, nullptr,
                  1, M, L_kv, prefix, Hq, Hkv, D, L_kv, 1, 0, sc, 0, LASER_PRECISION_BF16, 1, 0), 0);
    EXPECT_EQ(laser_curated_splitkv_attn_qkv_sm120(
                  dqkv, drope, dk, dv, nullptr, do2, nullptr,
                  1, M, L_kv, prefix, Hq, Hkv, D, L_kv, 1, 0, sc, 0, LASER_PRECISION_BF16, 1, 0), 0);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> ho1(M * Hq * D), ho2(M * Hq * D);
    EXPECT_EQ(cudaMemcpy(ho1.data(), do1, ho1.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho2.data(), do2, ho2.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), ho1.size() * 2) == 0);
    cudaFree(dqkv); cudaFree(drope); cudaFree(dk); cudaFree(dv); cudaFree(do1); cudaFree(do2);
  }

  // 5) Persistent Stream-K vit_attn72 & fmha_fp8_128 (BF16 + Fp4Out)
  {
    const int L = 256, H = 16, D = 72;
    std::vector<uint16_t> hq(L * H * D), hk(L * H * D), hv(L * H * D), ho1(L * H * D);
    for (int i = 0; i < L * H * D; ++i) {
      hq[i] = f32_to_bf16(0.25f * std::sin(0.01f * i));
      hk[i] = f32_to_bf16(0.25f * std::cos(0.02f * i));
      hv[i] = f32_to_bf16(0.25f * std::sin(0.03f * i));
    }
    void *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
    EXPECT_EQ(cudaMalloc(&dq, hq.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dk, hk.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dv, hv.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout, ho1.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(laser_curated_prefill_attn_ex_sm120(
                  dq, dk, dv, dout, nullptr, 1, L, L, H, H, D,
                  LASER_ATTN_NONCAUSAL_VIT, LASER_PRECISION_BF16, LASER_PRECISION_BF16,
                  1.0f / std::sqrt(72.0f), 0, 1, 0), 0);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho1.data(), dout, ho1.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    int nans = 0;
    for (uint16_t b16 : ho1) {
      if (!std::isfinite(bf16_to_f32(b16))) ++nans;
    }
    EXPECT_EQ(nans, 0);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);

    const int Lf = 256, Hqf = 16, Hkvf = 4, Df = 128;
    std::vector<uint8_t> hqf(Lf * Hqf * Df, fp8_lut[0]), hkf(Lf * Hkvf * Df, fp8_lut[0]), hvf(Lf * Hkvf * Df, fp8_lut[2]);
    void *dqf = nullptr, *dkf = nullptr, *dvf = nullptr, *dof = nullptr, *dsf = nullptr;
    EXPECT_EQ(cudaMalloc(&dqf, hqf.size()), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dkf, hkf.size()), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dvf, hvf.size()), cudaSuccess);
    const size_t fp4_bytes = Lf * (Hqf * Df / 2);
    const size_t sf_bytes = ((Lf + 127) / 128) * (((Hqf * Df / 16) + 3) / 4) * 512ULL;
    EXPECT_EQ(cudaMalloc(&dof, fp4_bytes), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsf, sf_bytes), cudaSuccess);
    EXPECT_EQ(cudaMemset(dsf, 0, sf_bytes), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dqf, hqf.data(), hqf.size(), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dkf, hkf.data(), hkf.size(), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dvf, hvf.data(), hvf.size(), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(laser_curated_prefill_attn_ex_sm120(
                  dqf, dkf, dvf, dof, dsf, 1, Lf, Lf, Hqf, Hkvf, Df,
                  LASER_ATTN_CAUSAL_GQA, LASER_PRECISION_FP8, LASER_PRECISION_NVFP4,
                  1.0f / std::sqrt(128.0f), 0, 1, 0), 0);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    cudaFree(dqf); cudaFree(dkf); cudaFree(dvf); cudaFree(dof); cudaFree(dsf);
  }

  // 6) CUTLASS SM120a NVFP4 bias+GELU -> FP4 out (M=128, N=256, K=256)
  {
    const int M = 128, N = 256, K = 256;
    const size_t a_sz = M * (K / 2), b_sz = N * (K / 2);
    const size_t sf_a = ((M + 127) / 128) * (((K / 16) + 3) / 4) * 512ULL;
    const size_t sf_b = ((N + 127) / 128) * (((K / 16) + 3) / 4) * 512ULL;
    const size_t d_sz = M * (N / 2);
    const size_t sf_d = ((M + 127) / 128) * (((N / 16) + 3) / 4) * 512ULL;
    std::vector<uint8_t> ha(a_sz), hb(b_sz), hsfa(sf_a, 0x38u), hsfb(sf_b, 0x38u);
    std::vector<uint16_t> hbias(N);
    for (size_t i = 0; i < a_sz; ++i) ha[i] = fp4_code[i & 3] | (fp4_code[(i + 1) & 3] << 4);
    for (size_t i = 0; i < b_sz; ++i) hb[i] = fp4_code[(i * 3) & 3] | (fp4_code[(i * 3 + 1) & 3] << 4);
    for (int n = 0; n < N; ++n) hbias[n] = f32_to_bf16(0.05f);
    void *da = nullptr, *db = nullptr, *dsfa = nullptr, *dsfb = nullptr, *dbias = nullptr;
    void *do1 = nullptr, *do2 = nullptr, *ds1 = nullptr, *ds2 = nullptr;
    EXPECT_EQ(cudaMalloc(&da, a_sz), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&db, b_sz), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsfa, sf_a), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsfb, sf_b), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dbias, N * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do1, d_sz), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do2, d_sz), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&ds1, sf_d), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&ds2, sf_d), cudaSuccess);
    EXPECT_EQ(cudaMemset(ds1, 0, sf_d), cudaSuccess);
    EXPECT_EQ(cudaMemset(ds2, 0, sf_d), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(da, ha.data(), a_sz, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(db, hb.data(), b_sz, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsfa, hsfa.data(), sf_a, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsfb, hsfb.data(), sf_b, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), N * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(laser_cutlass_nvfp4_gelu_fp4out_sm120(
                  da, db, dsfa, dsfb, dbias, do1, ds1, M, N, K, 1.0f, LASER_EPILOGUE_GELU, 1, 0), 0);
    EXPECT_EQ(laser_cutlass_nvfp4_gelu_fp4out_sm120(
                  da, db, dsfa, dsfb, dbias, do2, ds2, M, N, K, 1.0f, LASER_EPILOGUE_GELU, 1, 0), 0);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint8_t> ho1(d_sz), ho2(d_sz), hsd1(sf_d), hsd2(sf_d);
    EXPECT_EQ(cudaMemcpy(ho1.data(), do1, d_sz, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho2.data(), do2, d_sz, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(hsd1.data(), ds1, sf_d, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(hsd2.data(), ds2, sf_d, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), d_sz) == 0);
    EXPECT_TRUE(std::memcmp(hsd1.data(), hsd2.data(), sf_d) == 0);
    cudaFree(da); cudaFree(db); cudaFree(dsfa); cudaFree(dsfb); cudaFree(dbias);
    cudaFree(do1); cudaFree(do2); cudaFree(ds1); cudaFree(ds2);
  }

  // 7) Generalized Cooperative Action Decoder (M=4, steps=2, layers=2, D=256, H_ffn=512, BF16 + dev_layers)
  {
    const int M = 4, steps = 2, layers = 2, D = 256, Hffn = 512, Hq = 4, Hkv = 1, Dh = 64, kv_len = 32;
    const int n_qkv = (Hq + 2 * Hkv) * Dh;
    std::vector<uint16_t> hx(M * D, f32_to_bf16(0.5f)), hwin(D * D, f32_to_bf16(0.01f)),
        hwout(D * D, f32_to_bf16(0.01f)), hnw(D, f32_to_bf16(1.0f));
    std::vector<uint16_t> hqkv_w(n_qkv * D, f32_to_bf16(0.02f)), ho_w(D * Hq * Dh, f32_to_bf16(0.02f)),
        hgu_w(2 * Hffn * D, f32_to_bf16(0.02f)), hdn_w(D * Hffn, f32_to_bf16(0.02f)),
        hk(kv_len * Hkv * Dh, f32_to_bf16(0.1f)), hv(kv_len * Hkv * Dh, f32_to_bf16(0.1f));
    void *dx = nullptr, *dout1 = nullptr, *dout2 = nullptr, *dwin = nullptr, *dwout = nullptr, *dnw = nullptr;
    void *dqkvw = nullptr, *dow = nullptr, *dguw = nullptr, *ddnw = nullptr, *dk = nullptr, *dv = nullptr, *dlayers = nullptr;
    EXPECT_EQ(cudaMalloc(&dx, hx.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout1, hx.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout2, hx.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dwin, hwin.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dwout, hwout.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dnw, hnw.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dqkvw, hqkv_w.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dow, ho_w.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dguw, hgu_w.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&ddnw, hdn_w.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dk, hk.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dv, hv.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dlayers, sizeof(LaserCoopActionLayerC) * layers), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dwin, hwin.data(), hwin.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dwout, hwout.data(), hwout.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dnw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dqkvw, hqkv_w.data(), hqkv_w.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dow, ho_w.data(), ho_w.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dguw, hgu_w.data(), hgu_w.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ddnw, hdn_w.data(), hdn_w.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    std::vector<LaserCoopActionLayerC> h_l(layers);
    for (int l = 0; l < layers; ++l) {
      h_l[l].w_qkv = reinterpret_cast<uint64_t>(dqkvw);
      h_l[l].w_o = reinterpret_cast<uint64_t>(dow);
      h_l[l].w_gu = reinterpret_cast<uint64_t>(dguw);
      h_l[l].w_down = reinterpret_cast<uint64_t>(ddnw);
      h_l[l].norm1_w = reinterpret_cast<uint64_t>(dnw);
      h_l[l].norm2_w = reinterpret_cast<uint64_t>(dnw);
      h_l[l].k_write = reinterpret_cast<uint64_t>(dk);
      h_l[l].v_write = reinterpret_cast<uint64_t>(dv);
      h_l[l].k_base = reinterpret_cast<uint64_t>(dk);
      h_l[l].v_base = reinterpret_cast<uint64_t>(dv);
      h_l[l].alpha_qkv = h_l[l].alpha_o = h_l[l].alpha_gu = h_l[l].alpha_down = 1.0f;
      h_l[l].inv_gs_qkv = h_l[l].inv_gs_o = h_l[l].inv_gs_gu = h_l[l].inv_gs_down = 1.0f;
    }
    EXPECT_EQ(cudaMemcpy(dlayers, h_l.data(), sizeof(LaserCoopActionLayerC) * layers, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC mc{};
    laser_kernel_shape_meta_init(&mc);
    mc.M = M; mc.num_steps = steps; mc.num_layers = layers;
    mc.hidden_dim = D; mc.N = Hffn; mc.K = D; mc.out_c = D;
    mc.q_heads = Hq; mc.kv_heads = Hkv; mc.head_dim = Dh;
    mc.kv_tokens = kv_len; mc.kv_seq_offset = kv_len - M;
    mc.precision_mode = LASER_PRECISION_BF16;
    mc.use_pdl = 1;
    uint64_t ins[7] = {
        reinterpret_cast<uint64_t>(dlayers), reinterpret_cast<uint64_t>(dx),
        reinterpret_cast<uint64_t>(dwin), 0ULL,
        reinterpret_cast<uint64_t>(dwout), 0ULL,
        reinterpret_cast<uint64_t>(dnw)
    };
    uint64_t o1[1] = {reinterpret_cast<uint64_t>(dout1)};
    uint64_t o2[1] = {reinterpret_cast<uint64_t>(dout2)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_coop_action_decoder_sm120", ins, 7, o1, 1, &mc, 0), LASER_STATUS_OK);
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_coop_action_decoder_sm120", ins, 7, o2, 1, &mc, 0), LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> ho1(M * D), ho2(M * D);
    EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, M * D * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho2.data(), dout2, M * D * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), M * D * 2) == 0);
    int nans = 0;
    for (uint16_t v : ho1) {
      if (!std::isfinite(bf16_to_f32(v))) ++nans;
    }
    EXPECT_EQ(nans, 0);
    cudaFree(dx); cudaFree(dout1); cudaFree(dout2); cudaFree(dwin); cudaFree(dwout); cudaFree(dnw);
    cudaFree(dqkvw); cudaFree(dow); cudaFree(dguw); cudaFree(ddnw); cudaFree(dk); cudaFree(dv); cudaFree(dlayers);
  }

  std::printf("  Phase-1 SOTA ports (smallm_bf16, tma_streamk_glu, tile_mxfp8, splitkv_qkv, vit72_streamk, fmha_fp8_128, fp4out, coop_action) PASSED\n");
}

void test_cuda_v23_nsys_hotspots() {
  std::printf("[CUDA] test_cuda_v23_nsys_hotspots...\n");

  // 1) Vectorized slice_insert_or_pad_vec16 (PAD + INSERT, BF16 & FP32, bit-exact vs scalar ref)
  {
    const int64_t B = 2, S = 16, K = 128, off_s = 4, sub_s = 8, off_k = 16, sub_k = 64;
    const int64_t dst_elems = B * S * K;
    const int64_t sub_elems = B * sub_s * sub_k;
    std::vector<uint16_t> hupd(sub_elems), hbase(dst_elems), ho1(dst_elems), ho2(dst_elems);
    for (int64_t i = 0; i < sub_elems; ++i) hupd[i] = f32_to_bf16(0.5f * std::sin(0.01f * i) + 0.25f);
    for (int64_t i = 0; i < dst_elems; ++i) hbase[i] = f32_to_bf16(-0.125f * std::cos(0.013f * i));

    void *dupd = nullptr, *dbase = nullptr, *do1 = nullptr, *do2 = nullptr;
    EXPECT_EQ(cudaMalloc(&dupd, sub_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dbase, dst_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do1, dst_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do2, dst_elems * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dupd, hupd.data(), sub_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dbase, hbase.data(), dst_elems * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC mc{};
    laser_kernel_shape_meta_init(&mc);
    mc.op_kind = laser_hal::LASER_SLICE_PAD;
    mc.dtype_in = LASER_DTYPE_BF16;
    mc.scalar_b = -1.5f;
    mc.ndim = 3;
    mc.dims[0] = B; mc.dims[1] = S; mc.dims[2] = K;
    mc.sub_dims[0] = B; mc.sub_dims[1] = sub_s; mc.sub_dims[2] = sub_k;
    mc.offsets[0] = 0; mc.offsets[1] = off_s; mc.offsets[2] = off_k;
    mc.use_pdl = 1;
    uint64_t ins_pad[1] = {reinterpret_cast<uint64_t>(dupd)};
    uint64_t o1[1] = {reinterpret_cast<uint64_t>(do1)};
    uint64_t o2[1] = {reinterpret_cast<uint64_t>(do2)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_slice_insert_pad_sm120", ins_pad, 1, o1, 1, &mc, 0), LASER_STATUS_OK);
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_slice_insert_pad_sm120", ins_pad, 1, o2, 1, &mc, 0), LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho1.data(), do1, dst_elems * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho2.data(), do2, dst_elems * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), dst_elems * 2) == 0);
    const uint16_t pad_b16 = f32_to_bf16(-1.5f);
    for (int64_t b = 0; b < B; ++b) {
      for (int64_t s = 0; s < S; ++s) {
        for (int64_t k = 0; k < K; ++k) {
          const bool inside = (s >= off_s && s < off_s + sub_s && k >= off_k && k < off_k + sub_k);
          const uint16_t exp = inside
              ? hupd[(b * sub_s + (s - off_s)) * sub_k + (k - off_k)]
              : pad_b16;
          EXPECT_EQ(ho1[(b * S + s) * K + k], exp);
        }
      }
    }

    // Out-of-place INSERT
    mc.op_kind = laser_hal::LASER_SLICE_INSERT;
    uint64_t ins_put[2] = {reinterpret_cast<uint64_t>(dbase), reinterpret_cast<uint64_t>(dupd)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_slice_insert_pad_sm120", ins_put, 2, o1, 1, &mc, 0), LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho1.data(), do1, dst_elems * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    for (int64_t b = 0; b < B; ++b) {
      for (int64_t s = 0; s < S; ++s) {
        for (int64_t k = 0; k < K; ++k) {
          const bool inside = (s >= off_s && s < off_s + sub_s && k >= off_k && k < off_k + sub_k);
          const uint16_t exp = inside
              ? hupd[(b * sub_s + (s - off_s)) * sub_k + (k - off_k)]
              : hbase[(b * S + s) * K + k];
          EXPECT_EQ(ho1[(b * S + s) * K + k], exp);
        }
      }
    }
    cudaFree(dupd); cudaFree(dbase); cudaFree(do1); cudaFree(do2);
  }

  // 2) cublasLt BF16 GELU_BIAS (SM120 nvjet + vectorized gelu_inplace_bf16_vec8 fallback, det & parity)
  {
    const int M = 196, N = 512, K = 256;
    std::vector<uint16_t> ha(M * K), hb(N * K), hbias(N), ho1(M * N), ho2(M * N);
    for (int i = 0; i < M * K; ++i) ha[i] = f32_to_bf16(0.25f * std::sin(0.017f * i));
    for (int i = 0; i < N * K; ++i) hb[i] = f32_to_bf16(0.25f * std::cos(0.013f * i));
    for (int i = 0; i < N; ++i) hbias[i] = f32_to_bf16(0.05f * std::sin(0.029f * i));
    void *da = nullptr, *db = nullptr, *dbias = nullptr, *do1 = nullptr, *do2 = nullptr;
    EXPECT_EQ(cudaMalloc(&da, M * K * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&db, N * K * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dbias, N * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do1, M * N * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do2, M * N * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(da, ha.data(), M * K * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(db, hb.data(), N * K * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), N * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC mc{};
    laser_kernel_shape_meta_init(&mc);
    mc.M = M; mc.N = N; mc.K = K;
    mc.precision_mode = LASER_PRECISION_BF16;
    mc.has_bias = 1;
    mc.epilogue = LASER_EPILOGUE_GELU;
    mc.use_pdl = 1;
    uint64_t ins[3] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db), reinterpret_cast<uint64_t>(dbias)};
    uint64_t o1[1] = {reinterpret_cast<uint64_t>(do1)};
    uint64_t o2[1] = {reinterpret_cast<uint64_t>(do2)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, 3, o1, 1, &mc, 0), LASER_STATUS_OK);
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, 3, o2, 1, &mc, 0), LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho1.data(), do1, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho2.data(), do2, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), M * N * 2) == 0);
    std::vector<float> ref, got;
    for (int m : {0, 97, M - 1}) {
      for (int n = 0; n < N; n += 13) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += bf16_to_f32(ha[m * K + k]) * bf16_to_f32(hb[n * K + k]);
        const float x = static_cast<float>(acc) + bf16_to_f32(hbias[n]);
        ref.push_back(0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))));
        got.push_back(bf16_to_f32(ho1[m * N + n]));
      }
    }
    int nans = 0;
    EXPECT_TRUE(compute_cos_and_check_nans(ref, got, &nans) >= 0.9999);
    EXPECT_EQ(nans, 0);
    cudaFree(da); cudaFree(db); cudaFree(dbias); cudaFree(do1); cudaFree(do2);
  }

  // 3) coop_action_decoder 82-SM Laptop Residency (M=10, D=1024, Hffn=4096, Hq=8, Hkv=1, Dh=256, kv=544) in W8A16!
  {
    const int M = 10, steps = 1, layers = 1, D = 1024, Hffn = 4096, Hq = 8, Hkv = 1, Dh = 256, kv_len = 544;
    const int n_qkv = (Hq + 2 * Hkv) * Dh;
    const int n_sf_d = D / 32, n_sf_h = Hffn / 32, n_sf_o = (Hq * Dh) / 32;
    std::vector<uint16_t> hx(M * D, f32_to_bf16(0.15f)), hnw(D, f32_to_bf16(1.0f));
    std::vector<uint16_t> hk(kv_len * Hkv * Dh, f32_to_bf16(0.05f)), hv(kv_len * Hkv * Dh, f32_to_bf16(0.05f));
    void *dx = nullptr, *dout1 = nullptr, *dout2 = nullptr, *dnw = nullptr;
    void *dqkvw = nullptr, *dqkvsf = nullptr, *dow = nullptr, *dosf = nullptr;
    void *dguw = nullptr, *dgusf = nullptr, *ddnw = nullptr, *ddnsf = nullptr;
    void *dk = nullptr, *dv = nullptr, *dlayers = nullptr;
    EXPECT_EQ(cudaMalloc(&dx, hx.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout1, hx.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout2, hx.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dnw, hnw.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dqkvw, n_qkv * D), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dqkvsf, n_qkv * n_sf_d), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dow, D * Hq * Dh), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dosf, D * n_sf_o), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dguw, 2 * Hffn * D), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dgusf, 2 * Hffn * n_sf_d), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&ddnw, D * Hffn), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&ddnsf, D * n_sf_h), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dk, hk.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dv, hv.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dlayers, sizeof(LaserCoopActionLayerC) * layers), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dnw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemset(dqkvw, 0x30, n_qkv * D), cudaSuccess);
    EXPECT_EQ(cudaMemset(dqkvsf, 125, n_qkv * n_sf_d), cudaSuccess);
    EXPECT_EQ(cudaMemset(dow, 0x30, D * Hq * Dh), cudaSuccess);
    EXPECT_EQ(cudaMemset(dosf, 125, D * n_sf_o), cudaSuccess);
    EXPECT_EQ(cudaMemset(dguw, 0x30, 2 * Hffn * D), cudaSuccess);
    EXPECT_EQ(cudaMemset(dgusf, 125, 2 * Hffn * n_sf_d), cudaSuccess);
    EXPECT_EQ(cudaMemset(ddnw, 0x30, D * Hffn), cudaSuccess);
    EXPECT_EQ(cudaMemset(ddnsf, 125, D * n_sf_h), cudaSuccess);

    LaserCoopActionLayerC h_l{};
    h_l.w_qkv = reinterpret_cast<uint64_t>(dqkvw); h_l.sf_qkv = reinterpret_cast<uint64_t>(dqkvsf);
    h_l.w_o = reinterpret_cast<uint64_t>(dow); h_l.sf_o = reinterpret_cast<uint64_t>(dosf);
    h_l.w_gu = reinterpret_cast<uint64_t>(dguw); h_l.sf_gu = reinterpret_cast<uint64_t>(dgusf);
    h_l.w_down = reinterpret_cast<uint64_t>(ddnw); h_l.sf_down = reinterpret_cast<uint64_t>(ddnsf);
    h_l.norm1_w = reinterpret_cast<uint64_t>(dnw);
    h_l.norm2_w = reinterpret_cast<uint64_t>(dnw);
    h_l.k_write = reinterpret_cast<uint64_t>(dk); h_l.v_write = reinterpret_cast<uint64_t>(dv);
    h_l.k_base = reinterpret_cast<uint64_t>(dk); h_l.v_base = reinterpret_cast<uint64_t>(dv);
    h_l.alpha_qkv = h_l.alpha_o = h_l.alpha_gu = h_l.alpha_down = 1.0f;
    h_l.inv_gs_qkv = h_l.inv_gs_o = h_l.inv_gs_gu = h_l.inv_gs_down = 1.0f;
    EXPECT_EQ(cudaMemcpy(dlayers, &h_l, sizeof(LaserCoopActionLayerC), cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC mc{};
    laser_kernel_shape_meta_init(&mc);
    mc.M = M; mc.num_steps = steps; mc.num_layers = layers;
    mc.hidden_dim = D; mc.N = Hffn; mc.K = D; mc.out_c = D;
    mc.q_heads = Hq; mc.kv_heads = Hkv; mc.head_dim = Dh;
    mc.kv_tokens = kv_len; mc.kv_seq_offset = kv_len - M;
    mc.precision_mode = LASER_PRECISION_MXFP8;
    mc.mxfp8_inputs = 0;  // W8A16!
    mc.sf_layout = LASER_SF_LINEAR;
    mc.act_kind = 1;
    mc.use_pdl = 1;
    uint64_t ins[7] = {
        reinterpret_cast<uint64_t>(dlayers), reinterpret_cast<uint64_t>(dx),
        0ULL, 0ULL, 0ULL, 0ULL, reinterpret_cast<uint64_t>(dnw)
    };
    uint64_t o1[1] = {reinterpret_cast<uint64_t>(dout1)};
    uint64_t o2[1] = {reinterpret_cast<uint64_t>(dout2)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_coop_action_decoder_sm120", ins, 7, o1, 1, &mc, 0), LASER_STATUS_OK);
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_coop_action_decoder_sm120", ins, 7, o2, 1, &mc, 0), LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // Also verify flat MLIR inputs[...] mode + CUDA Graph capture/double-replay determinism
    mc.op_kind = 1;
    mc.has_norm_w = 1;
    uint64_t flat_ins[14] = {
        reinterpret_cast<uint64_t>(dx), reinterpret_cast<uint64_t>(dnw),
        reinterpret_cast<uint64_t>(dqkvw), reinterpret_cast<uint64_t>(dqkvsf),
        reinterpret_cast<uint64_t>(dow), reinterpret_cast<uint64_t>(dosf),
        reinterpret_cast<uint64_t>(dguw), reinterpret_cast<uint64_t>(dgusf),
        reinterpret_cast<uint64_t>(ddnw), reinterpret_cast<uint64_t>(ddnsf),
        reinterpret_cast<uint64_t>(dnw), reinterpret_cast<uint64_t>(dnw),
        reinterpret_cast<uint64_t>(dk), reinterpret_cast<uint64_t>(dv)
    };
    cudaStream_t cap_s = nullptr;
    EXPECT_EQ(cudaStreamCreate(&cap_s), cudaSuccess);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    EXPECT_EQ(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeGlobal), cudaSuccess);
    const int cap_rc = laser_hal_dispatch_sm120("laser_coop_action_decoder_sm120", flat_ins, 14, o2, 1, &mc, reinterpret_cast<uint64_t>(cap_s));
    if (cap_rc != LASER_STATUS_OK) {
      std::fprintf(stderr, "coop flat capture err: %s\n", laser_hal_last_error());
    }
    EXPECT_EQ(cap_rc, LASER_STATUS_OK);
    EXPECT_EQ(cudaStreamEndCapture(cap_s, &graph), cudaSuccess);
    if (graph != nullptr) {
      EXPECT_EQ(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0), cudaSuccess);
    }
    std::vector<uint16_t> ho1(M * D), ho2(M * D), ho_g1(M * D);
    EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, M * D * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    if (gexec != nullptr) {
      EXPECT_EQ(cudaGraphLaunch(gexec, cap_s), cudaSuccess);
      EXPECT_EQ(cudaStreamSynchronize(cap_s), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho_g1.data(), dout2, M * D * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaGraphLaunch(gexec, cap_s), cudaSuccess);
      EXPECT_EQ(cudaStreamSynchronize(cap_s), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho2.data(), dout2, M * D * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_TRUE(std::memcmp(ho1.data(), ho_g1.data(), M * D * 2) == 0);
      EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), M * D * 2) == 0);
      cudaGraphExecDestroy(gexec);
    }
    if (graph != nullptr) cudaGraphDestroy(graph);
    cudaStreamDestroy(cap_s);
    int nans = 0;
    for (uint16_t v : ho1) {
      if (!std::isfinite(bf16_to_f32(v))) ++nans;
    }
    EXPECT_EQ(nans, 0);
    cudaFree(dx); cudaFree(dout1); cudaFree(dout2); cudaFree(dnw);
    cudaFree(dqkvw); cudaFree(dqkvsf); cudaFree(dow); cudaFree(dosf);
    cudaFree(dguw); cudaFree(dgusf); cudaFree(ddnw); cudaFree(ddnsf);
    cudaFree(dk); cudaFree(dv); cudaFree(dlayers);
  }

  // 4) HAL pack-only laser_pack_mxfp8_nk_tile256_sm120 (both M=N,N=0 tile_mxfp8 & M=0,N=N pack HAL)
  {
    const int N = 256, K = 128;
    const size_t sfb_sz = ((N + 127) / 128) * (((K / 32) + 3) / 4) * 512ULL;
    const size_t pk_sz = (N / 16) * (K / 32) * 544ULL;
    std::vector<uint8_t> hw(N * K, 0x38u), hsfb(sfb_sz, 127u), hp1(pk_sz), hp2(pk_sz);
    void *dw = nullptr, *dsfb = nullptr, *dp1 = nullptr, *dp2 = nullptr;
    EXPECT_EQ(cudaMalloc(&dw, hw.size()), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsfb, sfb_sz), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dp1, pk_sz), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dp2, pk_sz), cudaSuccess);
    EXPECT_EQ(cudaMemset(dp1, 0x55, pk_sz), cudaSuccess);
    EXPECT_EQ(cudaMemset(dp2, 0xaa, pk_sz), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsfb, hsfb.data(), sfb_sz, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC mc{};
    laser_kernel_shape_meta_init(&mc);
    mc.M = N; mc.N = 0; mc.K = K;
    mc.sf_layout = LASER_SF_NK_TILE256;
    mc.use_pdl = 1;
    uint64_t ins[2] = {reinterpret_cast<uint64_t>(dw), reinterpret_cast<uint64_t>(dsfb)};
    uint64_t o1[1] = {reinterpret_cast<uint64_t>(dp1)};
    uint64_t o2[1] = {reinterpret_cast<uint64_t>(dp2)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_tile_mxfp8_sm120", ins, 2, o1, 1, &mc, 0), LASER_STATUS_OK);
    mc.M = 0; mc.N = N;
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_pack_mxfp8_nk_tile256_sm120", ins, 2, o2, 1, &mc, 0), LASER_STATUS_OK);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(hp1.data(), dp1, pk_sz, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(hp2.data(), dp2, pk_sz, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(hp1.data(), hp2.data(), pk_sz) == 0);
    EXPECT_TRUE(std::all_of(hp1.end() - 1024, hp1.end(), [](uint8_t x) { return x == 0; }));
    cudaFree(dw); cudaFree(dsfb); cudaFree(dp1); cudaFree(dp2);
  }

  // 5) 1-kernel Cluster BF16 GateUp+GLU (M=16, N=4096 -> H=2048, K=1024) + vectorized RES_ADARMS (M=40, N=1536, K=1536)
  {
    const int M = 16, H = 2048, N = 2 * H, K = 1024;
    for (int epi : {int(LASER_EPILOGUE_SWIGLU), int(LASER_EPILOGUE_GEGLU)}) {
      std::vector<uint16_t> ha(M * K), hb(N * K), hbias(N), ho1(M * H), ho2(M * H);
      for (int i = 0; i < M * K; ++i) ha[i] = f32_to_bf16(0.2f * std::sin(0.017f * i));
      for (int i = 0; i < N * K; ++i) hb[i] = f32_to_bf16(0.15f * std::cos(0.011f * i));
      for (int i = 0; i < N; ++i) hbias[i] = f32_to_bf16(0.05f * std::sin(0.019f * i));
      void *da = nullptr, *db = nullptr, *dbias = nullptr, *do1 = nullptr, *do2 = nullptr;
      EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&db, hb.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dbias, hbias.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&do1, M * H * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&do2, M * H * 2), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), hbias.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

      LaserSkinnyFusedEpilogueC desc{};
      desc.precision_mode = LASER_PRECISION_BF16;
      desc.epilogue = epi;
      desc.has_bias = 1;
      desc.bias = dbias;
      desc.alpha = 1.0f;
      desc.out = do1;
      EXPECT_EQ(laser_curated_skinny_fused_sm120(da, db, nullptr, nullptr, M, N, K, &desc, 1, 0), 0);
      // Verify HAL laser_curated_bf16_skinny_sm120|epi=swiglu/geglu produces bit-identical output
      LaserKernelShapeMetaC bmc{};
      laser_kernel_shape_meta_init(&bmc);
      bmc.M = M; bmc.N = N; bmc.K = K;
      bmc.precision_mode = LASER_PRECISION_BF16;
      bmc.epilogue = epi; bmc.has_bias = 1; bmc.use_pdl = 1;
      uint64_t bins[3] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db), reinterpret_cast<uint64_t>(dbias)};
      uint64_t bo2[1] = {reinterpret_cast<uint64_t>(do2)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_bf16_skinny_sm120", bins, 3, bo2, 1, &bmc, 0), LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho1.data(), do1, M * H * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho2.data(), do2, M * H * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), M * H * 2) == 0);
      std::vector<float> ref, got;
      for (int m : {0, 8, M - 1}) {
        for (int h = 0; h < H; h += 67) {
          double ag = 0.0, au = 0.0;
          for (int k = 0; k < K; ++k) {
            const float av = bf16_to_f32(ha[m * K + k]);
            ag += av * bf16_to_f32(hb[h * K + k]);
            au += av * bf16_to_f32(hb[(H + h) * K + k]);
          }
          const float gv = static_cast<float>(ag) + bf16_to_f32(hbias[h]);
          const float uv = static_cast<float>(au) + bf16_to_f32(hbias[H + h]);
          const float act = (epi == LASER_EPILOGUE_GEGLU)
              ? (0.5f * gv * (1.0f + std::tanh(0.7978845608028654f * (gv + 0.044715f * gv * gv * gv))))
              : (gv / (1.0f + std::exp(-gv)));
          ref.push_back(act * uv);
          got.push_back(bf16_to_f32(ho1[m * H + h]));
        }
      }
      int nans = 0;
      EXPECT_TRUE(compute_cos_and_check_nans(ref, got, &nans) >= 0.9999);
      EXPECT_EQ(nans, 0);
      cudaFree(da); cudaFree(db); cudaFree(dbias); cudaFree(do1); cudaFree(do2);
    }

    // Vectorized RES_ADARMS (M=40, N=1536, K=1536, W8A16 MXFP8)
    const int MR = 40, NR = 1536, KR = 1536;
    std::vector<uint16_t> ha(MR * KR), hres(MR * NR), hnw(NR), hsc(MR * NR), hsh(MR * NR), hbias(NR);
    for (int i = 0; i < MR * KR; ++i) ha[i] = f32_to_bf16(0.2f * std::sin(0.011f * i));
    for (int i = 0; i < MR * NR; ++i) {
      hres[i] = f32_to_bf16(0.3f * std::cos(0.013f * i));
      hsc[i] = f32_to_bf16(0.1f * std::sin(0.017f * i));
      hsh[i] = f32_to_bf16(0.05f * std::cos(0.019f * i));
    }
    for (int n = 0; n < NR; ++n) {
      hnw[n] = f32_to_bf16(1.0f + 0.05f * std::sin(0.023f * n));
      hbias[n] = f32_to_bf16(0.02f * std::cos(0.029f * n));
    }
    void *da = nullptr, *db = nullptr, *dsfb = nullptr, *dres = nullptr, *dnw = nullptr, *dsc = nullptr, *dsh = nullptr, *dbias = nullptr;
    void *do1 = nullptr, *do2 = nullptr, *dro1 = nullptr, *dro2 = nullptr;
    EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&db, NR * KR), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsfb, NR * (KR / 32)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dres, hres.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dnw, hnw.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsc, hsc.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsh, hsh.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dbias, hbias.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do1, MR * NR * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do2, MR * NR * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dro1, MR * NR * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dro2, MR * NR * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemset(db, 0x38, NR * KR), cudaSuccess);
    EXPECT_EQ(cudaMemset(dsfb, 127, NR * (KR / 32)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dres, hres.data(), hres.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dnw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsc, hsc.data(), hsc.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsh, hsh.data(), hsh.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), hbias.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserSkinnyFusedEpilogueC rdesc{};
    rdesc.precision_mode = LASER_PRECISION_MXFP8;
    rdesc.mxfp8_inputs = 0;
    rdesc.sf_layout = LASER_SF_LINEAR;
    rdesc.epilogue = LASER_EPILOGUE_RES_ADARMS;
    rdesc.has_bias = 1; rdesc.bias = dbias;
    rdesc.has_residual = 1; rdesc.residual = dres;
    rdesc.has_norm_w = 1; rdesc.norm_w = dnw;
    rdesc.has_ada_scale = 1; rdesc.ada_scale = dsc;
    rdesc.has_ada_shift = 1; rdesc.ada_shift = dsh;
    rdesc.ada_add_one = 1; rdesc.eps = 1e-6f; rdesc.alpha = 1.0f;
    rdesc.res_out = dro1; rdesc.out = do1;
    EXPECT_EQ(laser_curated_skinny_fused_sm120(da, db, nullptr, dsfb, MR, NR, KR, &rdesc, 1, 0), 0);
    rdesc.res_out = dro2; rdesc.out = do2;
    EXPECT_EQ(laser_curated_skinny_fused_sm120(da, db, nullptr, dsfb, MR, NR, KR, &rdesc, 1, 0), 0);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> ho1(MR * NR), ho2(MR * NR), hro1(MR * NR), hro2(MR * NR);
    EXPECT_EQ(cudaMemcpy(ho1.data(), do1, MR * NR * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho2.data(), do2, MR * NR * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(hro1.data(), dro1, MR * NR * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(hro2.data(), dro2, MR * NR * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), MR * NR * 2) == 0);
    EXPECT_TRUE(std::memcmp(hro1.data(), hro2.data(), MR * NR * 2) == 0);
    std::vector<float> ref_n, got_n;
    for (int m : {0, 19, MR - 1}) {
      double ksum = 0.0;
      for (int k = 0; k < KR; ++k) ksum += bf16_to_f32(ha[m * KR + k]);
      double sq = 0.0;
      std::vector<float> rvec(NR);
      for (int n = 0; n < NR; ++n) {
        rvec[n] = bf16_to_f32(f32_to_bf16(static_cast<float>(ksum) + bf16_to_f32(hbias[n]) + bf16_to_f32(hres[m * NR + n])));
        sq += static_cast<double>(rvec[n]) * rvec[n];
      }
      const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / NR) + 1e-6f);
      for (int n = 0; n < NR; n += 31) {
        const float y = rvec[n] * inv_rms * bf16_to_f32(hnw[n]) * (1.0f + bf16_to_f32(hsc[m * NR + n])) + bf16_to_f32(hsh[m * NR + n]);
        ref_n.push_back(y);
        got_n.push_back(bf16_to_f32(ho1[m * NR + n]));
      }
    }
    int nans = 0;
    EXPECT_TRUE(compute_cos_and_check_nans(ref_n, got_n, &nans) >= 0.9999);
    EXPECT_EQ(nans, 0);
    cudaFree(da); cudaFree(db); cudaFree(dsfb); cudaFree(dres); cudaFree(dnw);
    cudaFree(dsc); cudaFree(dsh); cudaFree(dbias); cudaFree(do1); cudaFree(do2); cudaFree(dro1); cudaFree(dro2);
  }

  std::printf("  v23 nsys hotspots (slice vec16, cublasLt no-cutlass80, coop W8A16 82-SM, pack HAL, BF16 GLU cluster, vec res_norm) PASSED\n");
}

void test_cuda_phase3_int8_b32_tile_nvfp4_and_coop() {
  std::printf("[CUDA] test_cuda_phase3_int8_b32_tile_nvfp4_and_coop...\n");
  auto swizzle_idx = [](int64_t row, int64_t kb, int64_t num_k_blks) -> int64_t {
    const int64_t num_k_tiles = (num_k_blks + 3) >> 2;
    return ((row >> 7) * num_k_tiles + (kb >> 2)) * 512 +
           ((row & 31) * 16 + ((row >> 5) & 3) * 4 + (kb & 3));
  };
  auto decode_e8m0 = [](uint8_t s) -> float {
    return (s == 255) ? 0.0f : std::ldexp(1.0f, static_cast<int>(s) - 127);
  };
  auto decode_ue4m3 = [](uint8_t b) -> float {
    const int e = (b >> 3) & 0xF;
    const int m = b & 0x7;
    if (e == 0) return std::ldexp(static_cast<float>(m) * 0.125f, -6);
    return std::ldexp(1.0f + static_cast<float>(m) * 0.125f, e - 7);
  };
  auto decode_e2m1 = [](uint8_t nib) -> float {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kLut[nib & 7u];
    return (nib & 8u) ? -v : v;
  };

  // 1) INT8_b32 offline quantizer (BF16 + E8M0 scales) & W8A16 M=40 skinny + M=130/256 tiled GEMM
  {
    const int64_t N = 256, K = 256;
    const int64_t num_k_blks = K / 32;
    const int64_t sw_rows = ((N + 127) / 128) * 128;
    const int64_t sw_k = ((num_k_blks + 3) / 4) * 4;
    std::vector<uint16_t> hw(N * K);
    for (int64_t i = 0; i < N * K; ++i) {
      hw[i] = f32_to_bf16(0.8f * std::sin(0.013f * i) + 0.3f * std::cos(0.037f * i));
    }
    void *dw = nullptr, *dq1 = nullptr, *dq2 = nullptr, *dsf1 = nullptr, *dsf2 = nullptr;
    EXPECT_EQ(cudaMalloc(&dw, hw.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dq1, N * K), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dq2, N * K), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsf1, sw_rows * sw_k * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsf2, sw_rows * sw_k * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    for (int sf_e8m0 : {0, 1}) {
      for (int sf_layout : {LASER_SF_LINEAR, LASER_SF_SWIZZLED_128X4}) {
        LaserKernelShapeMetaC qm{};
        laser_kernel_shape_meta_init(&qm);
        qm.M = N; qm.N = 0; qm.K = K;
        qm.precision_mode = LASER_PRECISION_INT8;
        qm.op_kind = sf_e8m0 ? 2 : 0;
        qm.dtype_out = sf_e8m0 ? LASER_DTYPE_E8M0 : LASER_DTYPE_BF16;
        qm.sf_layout = sf_layout;
        qm.use_pdl = 1;
        uint64_t qins[1] = {reinterpret_cast<uint64_t>(dw)};
        uint64_t qo1[2] = {reinterpret_cast<uint64_t>(dq1), reinterpret_cast<uint64_t>(dsf1)};
        uint64_t qo2[2] = {reinterpret_cast<uint64_t>(dq2), reinterpret_cast<uint64_t>(dsf2)};
        EXPECT_EQ(laser_hal_dispatch_sm120("laser_quantize_int8_b32_sm120", qins, 1, qo1, 2, &qm, 0),
                  LASER_STATUS_OK);
        EXPECT_EQ(laser_hal_dispatch_sm120("laser_quantize_int8_b32_sm120", qins, 1, qo2, 2, &qm, 0),
                  LASER_STATUS_OK);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<int8_t> hq1(N * K), hq2(N * K);
        std::vector<uint8_t> hsf1(sw_rows * sw_k * (sf_e8m0 ? 1 : 2));
        std::vector<uint8_t> hsf2(hsf1.size());
        EXPECT_EQ(cudaMemcpy(hq1.data(), dq1, hq1.size(), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(hq2.data(), dq2, hq2.size(), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(hsf1.data(), dsf1, hsf1.size(), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(hsf2.data(), dsf2, hsf2.size(), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_TRUE(std::memcmp(hq1.data(), hq2.data(), hq1.size()) == 0);

        std::vector<float> ref_w(N * K), dec_w(N * K);
        for (int64_t r = 0; r < N; ++r) {
          for (int64_t kb = 0; kb < num_k_blks; ++kb) {
            const int64_t sidx = (sf_layout == LASER_SF_SWIZZLED_128X4)
                                     ? swizzle_idx(r, kb, num_k_blks)
                                     : (r * num_k_blks + kb);
            const float sc = sf_e8m0
                ? decode_e8m0(hsf1[sidx])
                : bf16_to_f32(reinterpret_cast<const uint16_t*>(hsf1.data())[sidx]);
            for (int kk = 0; kk < 32; ++kk) {
              const int64_t idx = r * K + kb * 32 + kk;
              ref_w[idx] = bf16_to_f32(hw[idx]);
              dec_w[idx] = static_cast<float>(hq1[idx]) * sc;
            }
          }
        }
        int nans = 0;
        const double cos_q = compute_cos_and_check_nans(ref_w, dec_w, &nans);
        EXPECT_EQ(nans, 0);
        EXPECT_TRUE(cos_q >= (sf_e8m0 ? 0.998 : 0.9998));

        // Test W8A16 INT8_b32 GEMM at M=40 (skinny) and M=130 (BM=32 tiled) and M=256 (BM=64 tiled)
        for (int64_t M : {int64_t(40), int64_t(130), int64_t(256)}) {
          for (int epi : {LASER_EPILOGUE_NONE, LASER_EPILOGUE_RESIDUAL_ADD, LASER_EPILOGUE_GELU}) {
            if (M > 64 && epi == LASER_EPILOGUE_RESIDUAL_ADD && sf_e8m0 == 1) continue;
            std::vector<uint16_t> ha(M * K), hbias(N), hres(M * N);
            for (int64_t i = 0; i < M * K; ++i) ha[i] = f32_to_bf16(0.25f * std::cos(0.019f * i));
            for (int64_t i = 0; i < N; ++i) hbias[i] = f32_to_bf16(0.05f * std::sin(0.07f * i));
            for (int64_t i = 0; i < M * N; ++i) hres[i] = f32_to_bf16(0.1f * std::sin(0.023f * i));

            void *da = nullptr, *dbias = nullptr, *dres = nullptr, *do1 = nullptr, *do2 = nullptr;
            EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
            EXPECT_EQ(cudaMalloc(&dbias, hbias.size() * 2), cudaSuccess);
            EXPECT_EQ(cudaMalloc(&dres, hres.size() * 2), cudaSuccess);
            EXPECT_EQ(cudaMalloc(&do1, M * N * 2), cudaSuccess);
            EXPECT_EQ(cudaMalloc(&do2, M * N * 2), cudaSuccess);
            EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
            EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), hbias.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
            EXPECT_EQ(cudaMemcpy(dres, hres.data(), hres.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

            LaserKernelShapeMetaC gm{};
            laser_kernel_shape_meta_init(&gm);
            gm.M = M; gm.N = N; gm.K = K;
            gm.precision_mode = LASER_PRECISION_INT8;
            gm.mxfp8_inputs = 0;
            gm.block_size = 32;
            gm.op_kind = sf_e8m0 ? 2 : 0;
            gm.sf_layout = sf_layout;
            gm.epilogue = epi;
            gm.has_bias = 1;
            gm.has_residual = (epi == LASER_EPILOGUE_RESIDUAL_ADD) ? 1 : 0;
            gm.alpha = 1.0f;
            gm.use_pdl = 1;
            uint64_t gins[5] = {
                reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(dq1),
                reinterpret_cast<uint64_t>(dsf1), reinterpret_cast<uint64_t>(dbias),
                reinterpret_cast<uint64_t>(dres)};
            const uint32_t nin = (gm.has_residual != 0) ? 5u : 4u;
            uint64_t go1[1] = {reinterpret_cast<uint64_t>(do1)};
            uint64_t go2[1] = {reinterpret_cast<uint64_t>(do2)};
            EXPECT_EQ(laser_hal_dispatch_sm120("laser_mxfp8_epilogue_gemm_sm120", gins, nin, go1, 1, &gm, 0),
                      LASER_STATUS_OK);
            EXPECT_EQ(laser_hal_dispatch_sm120("laser_mxfp8_epilogue_gemm_sm120", gins, nin, go2, 1, &gm, 0),
                      LASER_STATUS_OK);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            std::vector<uint16_t> ho1(M * N), ho2(M * N);
            EXPECT_EQ(cudaMemcpy(ho1.data(), do1, ho1.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
            EXPECT_EQ(cudaMemcpy(ho2.data(), do2, ho2.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
            EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), ho1.size() * 2) == 0);

            std::vector<float> ref_y, got_y;
            for (int64_t r : {int64_t(0), M / 2, M - 1}) {
              for (int64_t c = 0; c < N; c += 19) {
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                  acc += static_cast<double>(bf16_to_f32(ha[r * K + k])) *
                         static_cast<double>(dec_w[c * K + k]);
                }
                float v = static_cast<float>(acc) + bf16_to_f32(hbias[c]);
                if (epi == LASER_EPILOGUE_RESIDUAL_ADD) v += bf16_to_f32(hres[r * N + c]);
                else if (epi == LASER_EPILOGUE_GELU) v = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
                ref_y.push_back(v);
                got_y.push_back(bf16_to_f32(ho1[r * N + c]));
              }
            }
            int g_nans = 0;
            const double cos_g = compute_cos_and_check_nans(ref_y, got_y, &g_nans);
            EXPECT_EQ(g_nans, 0);
            EXPECT_TRUE(cos_g >= 0.999);
            cudaFree(da); cudaFree(dbias); cudaFree(dres); cudaFree(do1); cudaFree(do2);
          }
        }
      }
    }
    cudaFree(dw); cudaFree(dq1); cudaFree(dq2); cudaFree(dsf1); cudaFree(dsf2);
  }

  // 2) xinfer tile_nvfp4_sm120 (128-col plain/residual + 256-col GeluTanhQuant + GluSiluQuant) & pack HAL
  {
    const int64_t M = 160, N = 256, K = 256;
    const int64_t pad_m = ((M + 127) / 128) * 128;
    const int64_t k_blks = K / 16;
    const int64_t sw_k = ((k_blks + 3) / 4) * 4;
    std::vector<uint16_t> ha_bf(M * K), hbias(N), hres(M * N);
    std::vector<uint8_t> hw_q(N * (K / 2)), hw_sf(N * sw_k, 0x38u);  // 0x38 = 1.0 in UE4M3
    for (int64_t i = 0; i < M * K; ++i) ha_bf[i] = f32_to_bf16(0.5f * std::sin(0.017f * i));
    for (int64_t i = 0; i < N; ++i) hbias[i] = f32_to_bf16(0.05f * std::cos(0.031f * i));
    for (int64_t i = 0; i < M * N; ++i) hres[i] = f32_to_bf16(0.15f * std::sin(0.011f * i));
    // Valid E2M1 codes 0..7 (0, 0.5, 1, 1.5, 2, 3, 4, 6) + sign
    for (int64_t i = 0; i < N * (K / 2); ++i) {
      const uint8_t lo = static_cast<uint8_t>((i * 3) & 0xFu);
      const uint8_t hi = static_cast<uint8_t>(((i * 5 + 1) & 0xFu));
      hw_q[i] = lo | (hi << 4);
    }
    for (int64_t r = 0; r < N; ++r) {
      for (int64_t kb = 0; kb < k_blks; ++kb) {
        // 0x30 (0.5), 0x38 (1.0), 0x3C (1.5)
        static const uint8_t c_sc[3] = {0x30u, 0x38u, 0x3Cu};
        hw_sf[swizzle_idx(r, kb, k_blks)] = c_sc[(r + kb) % 3];
      }
    }

    void *da_bf = nullptr, *da_q = nullptr, *da_sf = nullptr;
    void *dw_q = nullptr, *dw_sf = nullptr, *dw_pk128 = nullptr, *dw_pk256 = nullptr, *dw_pkglu = nullptr;
    void *dbias = nullptr, *dres = nullptr, *do1 = nullptr, *do2 = nullptr, *dosf = nullptr;
    EXPECT_EQ(cudaMalloc(&da_bf, ha_bf.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&da_q, M * (K / 2)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&da_sf, pad_m * sw_k), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dw_q, hw_q.size()), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dw_sf, hw_sf.size()), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dw_pk128, (N / 128) * (K / 128) * 9216), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dw_pk256, (N / 256) * (K / 128) * 18432), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dw_pkglu, ((N / 2) / 128) * (K / 128) * 18432), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dbias, hbias.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dres, hres.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do1, M * N * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do2, M * N * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dosf, pad_m * sw_k), cudaSuccess);

    EXPECT_EQ(cudaMemcpy(da_bf, ha_bf.data(), ha_bf.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dw_q, hw_q.data(), hw_q.size(), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dw_sf, hw_sf.data(), hw_sf.size(), cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), hbias.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dres, hres.data(), hres.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    // Quantize A via laser_fused_act_quant_sm120 (NVFP4 + SWIZZLED_128X4, tests __frcp_rn + pad zeroing)
    LaserKernelShapeMetaC am{};
    laser_kernel_shape_meta_init(&am);
    am.M = M; am.K = K;
    am.act_kind = 1;
    am.precision_mode = LASER_PRECISION_NVFP4;
    am.sf_layout = LASER_SF_SWIZZLED_128X4;
    am.global_scale = 1.0f;
    am.use_pdl = 1;
    uint64_t ains[1] = {reinterpret_cast<uint64_t>(da_bf)};
    uint64_t aouts[2] = {reinterpret_cast<uint64_t>(da_q), reinterpret_cast<uint64_t>(da_sf)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_fused_act_quant_sm120", ains, 1, aouts, 2, &am, 0),
              LASER_STATUS_OK);

    // Pack weights into nk_tile128, nk_tile256, and glu_nk_tile256
    {
      LaserKernelShapeMetaC pm{};
      laser_kernel_shape_meta_init(&pm);
      pm.M = N; pm.N = 0; pm.K = K;
      pm.precision_mode = LASER_PRECISION_NVFP4;
      pm.sf_layout = LASER_SF_NK_TILE128;
      uint64_t pins[2] = {reinterpret_cast<uint64_t>(dw_q), reinterpret_cast<uint64_t>(dw_sf)};
      uint64_t po128[1] = {reinterpret_cast<uint64_t>(dw_pk128)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_pack_nvfp4_nk_tile_sm120", pins, 2, po128, 1, &pm, 0),
                LASER_STATUS_OK);
      pm.sf_layout = LASER_SF_NK_TILE256;
      uint64_t po256[1] = {reinterpret_cast<uint64_t>(dw_pk256)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_tile_nvfp4_sm120", pins, 2, po256, 1, &pm, 0),
                LASER_STATUS_OK);
      pm.epilogue = LASER_EPILOGUE_SWIGLU;
      uint64_t poglu[1] = {reinterpret_cast<uint64_t>(dw_pkglu)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_pack_nvfp4_nk_tile_sm120", pins, 2, poglu, 1, &pm, 0),
                LASER_STATUS_OK);
    }
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint8_t> ha_q(M * (K / 2)), ha_sf(pad_m * sw_k);
    EXPECT_EQ(cudaMemcpy(ha_q.data(), da_q, ha_q.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ha_sf.data(), da_sf, ha_sf.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    for (int64_t r = M; r < pad_m; ++r) {
      for (int64_t kb = 0; kb < k_blks; ++kb) {
        EXPECT_EQ(ha_sf[swizzle_idx(r, kb, k_blks)], 0u);
      }
    }

    auto deq_a = [&](int64_t r, int64_t k) -> float {
      const uint8_t b = ha_q[r * (K / 2) + (k >> 1)];
      const float v = decode_e2m1((k & 1) ? (b >> 4) : (b & 0xFu));
      return v * decode_ue4m3(ha_sf[swizzle_idx(r, k >> 4, k_blks)]);
    };
    auto deq_w = [&](int64_t r, int64_t k) -> float {
      const uint8_t b = hw_q[r * (K / 2) + (k >> 1)];
      const float v = decode_e2m1((k & 1) ? (b >> 4) : (b & 0xFu));
      return v * decode_ue4m3(hw_sf[swizzle_idx(r, k >> 4, k_blks)]);
    };

    // 2a) tile_nvfp4_128: kPlain + bias + residual
    {
      LaserKernelShapeMetaC tm{};
      laser_kernel_shape_meta_init(&tm);
      tm.M = M; tm.N = N; tm.K = K;
      tm.precision_mode = LASER_PRECISION_NVFP4; tm.mxfp8_inputs = 1;
      tm.sf_layout = LASER_SF_NK_TILE128;
      tm.epilogue = LASER_EPILOGUE_RESIDUAL_ADD;
      tm.has_bias = 1; tm.has_residual = 1; tm.alpha = 1.0f; tm.use_pdl = 1;
      uint64_t tins[5] = {reinterpret_cast<uint64_t>(da_q), reinterpret_cast<uint64_t>(dw_pk128),
                          reinterpret_cast<uint64_t>(da_sf), reinterpret_cast<uint64_t>(dbias),
                          reinterpret_cast<uint64_t>(dres)};
      uint64_t to1[1] = {reinterpret_cast<uint64_t>(do1)};
      uint64_t to2[1] = {reinterpret_cast<uint64_t>(do2)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_tile_nvfp4_sm120", tins, 5, to1, 1, &tm, 0),
                LASER_STATUS_OK);
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_tile_nvfp4_sm120", tins, 5, to2, 1, &tm, 0),
                LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<uint16_t> ho1(M * N), ho2(M * N);
      EXPECT_EQ(cudaMemcpy(ho1.data(), do1, ho1.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho2.data(), do2, ho2.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), ho1.size() * 2) == 0);
      std::vector<float> ref, got;
      for (int64_t r : {int64_t(0), int64_t(79), M - 1}) {
        for (int64_t c = 0; c < N; c += 17) {
          double acc = 0.0;
          for (int64_t k = 0; k < K; ++k) acc += static_cast<double>(deq_a(r, k)) * deq_w(c, k);
          ref.push_back(static_cast<float>(acc) + bf16_to_f32(hbias[c]) + bf16_to_f32(hres[r * N + c]));
          got.push_back(bf16_to_f32(ho1[r * N + c]));
        }
      }
      int nans = 0;
      EXPECT_TRUE(compute_cos_and_check_nans(ref, got, &nans) >= 0.9999);
      EXPECT_EQ(nans, 0);
    }

    // 2b) tile_nvfp4_256: GeluTanhQuant -> packed NVFP4 + swizzled scales
    {
      LaserKernelShapeMetaC tm{};
      laser_kernel_shape_meta_init(&tm);
      tm.M = M; tm.N = N; tm.K = K;
      tm.precision_mode = LASER_PRECISION_NVFP4; tm.mxfp8_inputs = 1;
      tm.sf_layout = LASER_SF_NK_TILE256;
      tm.epilogue = LASER_EPILOGUE_GELU; tm.quantize_out = LASER_PRECISION_NVFP4;
      tm.has_bias = 1; tm.alpha = 1.0f; tm.use_pdl = 1;
      uint64_t tins[4] = {reinterpret_cast<uint64_t>(da_q), reinterpret_cast<uint64_t>(dw_pk256),
                          reinterpret_cast<uint64_t>(da_sf), reinterpret_cast<uint64_t>(dbias)};
      uint64_t to1[2] = {reinterpret_cast<uint64_t>(do1), reinterpret_cast<uint64_t>(dosf)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_tile_nvfp4_sm120", tins, 4, to1, 2, &tm, 0),
                LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<uint8_t> hqo(M * (N / 2)), hqsf(pad_m * sw_k);
      EXPECT_EQ(cudaMemcpy(hqo.data(), do1, hqo.size(), cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(hqsf.data(), dosf, hqsf.size(), cudaMemcpyDeviceToHost), cudaSuccess);
      std::vector<float> ref, got;
      for (int64_t r : {int64_t(0), int64_t(127), M - 1}) {
        for (int64_t c = 0; c < N; c += 13) {
          double acc = 0.0;
          for (int64_t k = 0; k < K; ++k) acc += static_cast<double>(deq_a(r, k)) * deq_w(c, k);
          const float v = static_cast<float>(acc) + bf16_to_f32(hbias[c]);
          ref.push_back(0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v))));
          const uint8_t qb = hqo[r * (N / 2) + (c >> 1)];
          const float qv = decode_e2m1((c & 1) ? (qb >> 4) : (qb & 0xFu)) *
                           decode_ue4m3(hqsf[swizzle_idx(r, c >> 4, N / 16)]);
          got.push_back(qv);
        }
      }
      int nans = 0;
      EXPECT_TRUE(compute_cos_and_check_nans(ref, got, &nans) >= 0.995);
      EXPECT_EQ(nans, 0);
    }

    // 2c) tile_nvfp4_256: GluSiluQuant -> [M, (N/2)/2] packed NVFP4
    {
      const int64_t H = N / 2;
      LaserKernelShapeMetaC tm{};
      laser_kernel_shape_meta_init(&tm);
      tm.M = M; tm.N = N; tm.K = K;
      tm.precision_mode = LASER_PRECISION_NVFP4; tm.mxfp8_inputs = 1;
      tm.sf_layout = LASER_SF_NK_TILE256;
      tm.epilogue = LASER_EPILOGUE_SWIGLU; tm.quantize_out = LASER_PRECISION_NVFP4;
      tm.alpha = 1.0f; tm.use_pdl = 1;
      uint64_t tins[3] = {reinterpret_cast<uint64_t>(da_q), reinterpret_cast<uint64_t>(dw_pkglu),
                          reinterpret_cast<uint64_t>(da_sf)};
      uint64_t to1[2] = {reinterpret_cast<uint64_t>(do1), reinterpret_cast<uint64_t>(dosf)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_tile_nvfp4_sm120", tins, 3, to1, 2, &tm, 0),
                LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<uint8_t> hqo(M * (H / 2)), hqsf(pad_m * (((H / 16 + 3) / 4) * 4));
      EXPECT_EQ(cudaMemcpy(hqo.data(), do1, hqo.size(), cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(hqsf.data(), dosf, hqsf.size(), cudaMemcpyDeviceToHost), cudaSuccess);
      std::vector<float> ref, got;
      for (int64_t r : {int64_t(0), int64_t(64), M - 1}) {
        for (int64_t c = 0; c < H; c += 11) {
          double ag = 0.0, au = 0.0;
          for (int64_t k = 0; k < K; ++k) {
            const float ax = deq_a(r, k);
            ag += static_cast<double>(ax) * deq_w(c, k);
            au += static_cast<double>(ax) * deq_w(H + c, k);
          }
          const float fg = static_cast<float>(ag);
          ref.push_back((fg / (1.0f + std::exp(-fg))) * static_cast<float>(au));
          const uint8_t qb = hqo[r * (H / 2) + (c >> 1)];
          got.push_back(decode_e2m1((c & 1) ? (qb >> 4) : (qb & 0xFu)) *
                        decode_ue4m3(hqsf[swizzle_idx(r, c >> 4, H / 16)]));
        }
      }
      int nans = 0;
      EXPECT_TRUE(compute_cos_and_check_nans(ref, got, &nans) >= 0.995);
      EXPECT_EQ(nans, 0);
    }

    cudaFree(da_bf); cudaFree(da_q); cudaFree(da_sf);
    cudaFree(dw_q); cudaFree(dw_sf); cudaFree(dw_pk128); cudaFree(dw_pk256); cudaFree(dw_pkglu);
    cudaFree(dbias); cudaFree(dres); cudaFree(do1); cudaFree(do2); cudaFree(dosf);
  }

  // 3) CoopActionDecoder Euler multi-step state + rotate-half RoPE + ada_broadcast=1 determinism
  {
    const int M = 2, steps = 2, layers = 1, D = 64, H_ffn = 128, Hq = 2, Hkv = 1, Dh = 64;
    const int in_dim = 16, out_dim = 16, kv_len = 4;
    const int qkv_n = (Hq + 2 * Hkv) * Dh;
    std::vector<uint16_t> hx0(M * in_dim), hwin(D * in_dim), hwout(out_dim * D);
    std::vector<uint16_t> hst1(steps * layers * 3 * D), hst2(steps * layers * 3 * D), hstf(steps * 2 * D);
    std::vector<uint16_t> hrope(M * Dh), hqkv(qkv_n * D), ho(D * Hq * Dh), hgu(2 * H_ffn * D), hdown(D * H_ffn);
    std::vector<uint16_t> hnw(D), hkv_c(kv_len * Hkv * Dh);
    for (size_t i = 0; i < hx0.size(); ++i) hx0[i] = f32_to_bf16(0.4f * std::sin(0.21f * i));
    for (size_t i = 0; i < hwin.size(); ++i) hwin[i] = f32_to_bf16(0.05f * std::cos(0.13f * i));
    for (size_t i = 0; i < hwout.size(); ++i) hwout[i] = f32_to_bf16(0.05f * std::sin(0.17f * i));
    for (size_t i = 0; i < hst1.size(); ++i) {
      hst1[i] = f32_to_bf16(0.1f * std::sin(0.03f * i));
      hst2[i] = f32_to_bf16(0.1f * std::cos(0.04f * i));
    }
    for (size_t i = 0; i < hstf.size(); ++i) hstf[i] = f32_to_bf16(0.1f * std::sin(0.05f * i));
    for (int m = 0; m < M; ++m) {
      for (int k = 0; k < Dh / 2; ++k) {
        const float th = 0.05f * (m + 1) * (k + 1);
        hrope[m * Dh + k] = f32_to_bf16(std::cos(th));
        hrope[m * Dh + Dh / 2 + k] = f32_to_bf16(std::sin(th));
      }
    }
    for (size_t i = 0; i < hqkv.size(); ++i) hqkv[i] = f32_to_bf16(0.04f * std::sin(0.09f * i));
    for (size_t i = 0; i < ho.size(); ++i) ho[i] = f32_to_bf16(0.04f * std::cos(0.11f * i));
    for (size_t i = 0; i < hgu.size(); ++i) hgu[i] = f32_to_bf16(0.04f * std::sin(0.07f * i));
    for (size_t i = 0; i < hdown.size(); ++i) hdown[i] = f32_to_bf16(0.04f * std::cos(0.06f * i));
    for (size_t i = 0; i < hnw.size(); ++i) hnw[i] = f32_to_bf16(1.0f);
    for (size_t i = 0; i < hkv_c.size(); ++i) hkv_c[i] = f32_to_bf16(0.1f * std::sin(0.19f * i));

    auto alloc_cp = [](void** d, const std::vector<uint16_t>& h) {
      EXPECT_EQ(cudaMalloc(d, h.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(*d, h.data(), h.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    };
    void *dx = nullptr, *dwin = nullptr, *dwout = nullptr, *dst1 = nullptr, *dst2 = nullptr, *dstf = nullptr;
    void *drope = nullptr, *dqkv = nullptr, *do_w = nullptr, *dgu = nullptr, *ddown = nullptr, *dnw = nullptr;
    void *dkc = nullptr, *dvc = nullptr, *dout1 = nullptr, *dout2 = nullptr;
    alloc_cp(&dx, hx0); alloc_cp(&dwin, hwin); alloc_cp(&dwout, hwout);
    alloc_cp(&dst1, hst1); alloc_cp(&dst2, hst2); alloc_cp(&dstf, hstf);
    alloc_cp(&drope, hrope); alloc_cp(&dqkv, hqkv); alloc_cp(&do_w, ho);
    alloc_cp(&dgu, hgu); alloc_cp(&ddown, hdown); alloc_cp(&dnw, hnw);
    alloc_cp(&dkc, hkv_c); alloc_cp(&dvc, hkv_c);
    EXPECT_EQ(cudaMalloc(&dout1, M * out_dim * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout2, M * out_dim * 2), cudaSuccess);

    LaserCoopActionLayerC layer{};
    layer.w_qkv = reinterpret_cast<uint64_t>(dqkv);
    layer.w_o = reinterpret_cast<uint64_t>(do_w);
    layer.w_gu = reinterpret_cast<uint64_t>(dgu);
    layer.w_down = reinterpret_cast<uint64_t>(ddown);
    layer.norm1_w = reinterpret_cast<uint64_t>(dnw);
    layer.norm2_w = reinterpret_cast<uint64_t>(dnw);
    layer.k_base = reinterpret_cast<uint64_t>(dkc);
    layer.v_base = reinterpret_cast<uint64_t>(dvc);
    layer.k_write = layer.k_base;
    layer.v_write = layer.v_base;
    layer.alpha_qkv = layer.alpha_o = layer.alpha_gu = layer.alpha_down = 1.0f;
    layer.inv_gs_qkv = layer.inv_gs_o = layer.inv_gs_gu = layer.inv_gs_down = 1.0f;

    LaserCoopActionConfigC cfg{};
    cfg.M = M; cfg.steps = steps; cfg.layers = layers;
    cfg.hidden_dim = D; cfg.ffn_dim = H_ffn;
    cfg.q_heads = Hq; cfg.kv_heads = Hkv; cfg.head_dim = Dh;
    cfg.in_dim = in_dim; cfg.out_dim = out_dim;
    cfg.kv_len = kv_len; cfg.prefix_len = kv_len - M;
    cfg.act_kind = 1; cfg.precision_mode = LASER_PRECISION_BF16;
    cfg.act_is_bf16 = 0; cfg.sf_layout = LASER_SF_LINEAR;
    cfg.ada_add_one = 1; cfg.ada_broadcast = 1; cfg.rope_interleaved = 0;
    cfg.is_euler = 1; cfg.dt = 0.5f;
    cfg.attn_scale = 1.0f / std::sqrt(static_cast<float>(Dh));
    cfg.eps = 1e-6f;
    cfg.noise_or_x = reinterpret_cast<uint64_t>(dx);
    cfg.w_in = reinterpret_cast<uint64_t>(dwin);
    cfg.w_out = reinterpret_cast<uint64_t>(dwout);
    cfg.final_norm_w = reinterpret_cast<uint64_t>(dnw);
    cfg.rope = reinterpret_cast<uint64_t>(drope);
    cfg.style_attn = reinterpret_cast<uint64_t>(dst1);
    cfg.style_ffn = reinterpret_cast<uint64_t>(dst2);
    cfg.style_final = reinterpret_cast<uint64_t>(dstf);
    cfg.host_layers = &layer;

    cfg.action_out = reinterpret_cast<uint64_t>(dout1);
    EXPECT_EQ(laser_coop_action_decoder_sm120(&cfg, 1, 0), 0);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // Check noise_or_x was NOT mutated, then run again and verify bit-identical determinism
    std::vector<uint16_t> hx_after(M * in_dim);
    EXPECT_EQ(cudaMemcpy(hx_after.data(), dx, hx_after.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(hx0.data(), hx_after.data(), hx0.size() * 2) == 0);

    cfg.action_out = reinterpret_cast<uint64_t>(dout2);
    EXPECT_EQ(laser_coop_action_decoder_sm120(&cfg, 1, 0), 0);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> ho1(M * out_dim), ho2(M * out_dim);
    EXPECT_EQ(cudaMemcpy(ho1.data(), dout1, ho1.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho2.data(), dout2, ho2.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), ho1.size() * 2) == 0);
    for (uint16_t v : ho1) {
      EXPECT_TRUE(std::isfinite(bf16_to_f32(v)));
    }

    cudaFree(dx); cudaFree(dwin); cudaFree(dwout); cudaFree(dst1); cudaFree(dst2); cudaFree(dstf);
    cudaFree(drope); cudaFree(dqkv); cudaFree(do_w); cudaFree(dgu); cudaFree(ddown); cudaFree(dnw);
    cudaFree(dkc); cudaFree(dvc); cudaFree(dout1); cudaFree(dout2);
  }

  // 4) Regression diagnostics: slice_insert_pad multi-dim/1D shapes, cublasLt GELU_BIAS, INT8_b32 via laser_curated_w8a16_skinny_sm120
  {
    // 4a) 1D insert/pad, in-place insert, 2D bf16/f32 pad/insert, 3D insert & extract (multi-shape)
    {
      const int64_t N1 = 4608, S1 = 1536, OFF1 = 1536;
      std::vector<uint16_t> hb(N1), hu(S1), ho1(N1);
      for (int64_t i = 0; i < N1; ++i) hb[i] = f32_to_bf16(0.1f * std::sin(0.01f * i));
      for (int64_t i = 0; i < S1; ++i) hu[i] = f32_to_bf16(-0.3f * std::cos(0.02f * i));
      void *db = nullptr, *du = nullptr, *do1 = nullptr;
      EXPECT_EQ(cudaMalloc(&db, N1 * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&du, S1 * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&do1, N1 * 2), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(db, hb.data(), N1 * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(du, hu.data(), S1 * 2, cudaMemcpyHostToDevice), cudaSuccess);

      // 1D PAD
      LaserKernelShapeMetaC m1{};
      laser_kernel_shape_meta_init(&m1);
      m1.op_kind = laser_hal::LASER_SLICE_PAD;
      m1.dtype_in = LASER_DTYPE_BF16;
      m1.scalar_b = 0.0f;
      m1.ndim = 1;
      m1.dims[0] = N1; m1.sub_dims[0] = S1; m1.offsets[0] = 0;
      uint64_t inp_pad[1] = {reinterpret_cast<uint64_t>(du)};
      uint64_t out_arr[1] = {reinterpret_cast<uint64_t>(do1)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_slice_insert_pad_sm120", inp_pad, 1, out_arr, 1, &m1, 0), LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho1.data(), do1, N1 * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      for (int64_t i = 0; i < N1; ++i) {
        EXPECT_EQ(ho1[i], (i < S1) ? hu[i] : uint16_t(0));
      }

      // 1D in-place INSERT at off=1536
      m1.op_kind = laser_hal::LASER_SLICE_INSERT;
      m1.offsets[0] = OFF1;
      uint64_t inp_ins[2] = {reinterpret_cast<uint64_t>(do1), reinterpret_cast<uint64_t>(du)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_slice_insert_pad_sm120", inp_ins, 2, out_arr, 1, &m1, 0), LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho1.data(), do1, N1 * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      for (int64_t i = 0; i < N1; ++i) {
        const uint16_t exp = (i < S1) ? hu[i] : ((i >= OFF1 && i < OFF1 + S1) ? hu[i - OFF1] : uint16_t(0));
        EXPECT_EQ(ho1[i], exp);
      }

      // 2D BF16 PAD + INSERT (4608x1536 <- 1536x1536 at 1536x0)
      {
        const int64_t R2 = 4608, SR2 = 1536, C2 = 1536;
        std::vector<uint16_t> h2u(SR2 * C2), h2o(R2 * C2);
        for (size_t i = 0; i < h2u.size(); ++i) h2u[i] = f32_to_bf16(0.25f * std::sin(0.0017f * i));
        void *d2u = nullptr, *d2o = nullptr;
        EXPECT_EQ(cudaMalloc(&d2u, h2u.size() * 2), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d2o, h2o.size() * 2), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(d2u, h2u.data(), h2u.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
        LaserKernelShapeMetaC m2{};
        laser_kernel_shape_meta_init(&m2);
        m2.op_kind = laser_hal::LASER_SLICE_PAD;
        m2.dtype_in = LASER_DTYPE_BF16;
        m2.ndim = 2;
        m2.dims[0] = R2; m2.dims[1] = C2;
        m2.sub_dims[0] = SR2; m2.sub_dims[1] = C2;
        m2.offsets[0] = 0; m2.offsets[1] = 0;
        uint64_t i2p[1] = {reinterpret_cast<uint64_t>(d2u)};
        uint64_t o2p[1] = {reinterpret_cast<uint64_t>(d2o)};
        EXPECT_EQ(laser_hal_dispatch_sm120("laser_slice_insert_pad_sm120", i2p, 1, o2p, 1, &m2, 0), LASER_STATUS_OK);
        m2.op_kind = laser_hal::LASER_SLICE_INSERT;
        m2.offsets[0] = SR2; m2.offsets[1] = 0;
        uint64_t i2i[2] = {reinterpret_cast<uint64_t>(d2o), reinterpret_cast<uint64_t>(d2u)};
        EXPECT_EQ(laser_hal_dispatch_sm120("laser_slice_insert_pad_sm120", i2i, 2, o2p, 1, &m2, 0), LASER_STATUS_OK);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(h2o.data(), d2o, h2o.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
        for (int64_t r = 0; r < R2; r += 31) {
          for (int64_t c = 0; c < C2; c += 29) {
            const uint16_t exp = (r < 2 * SR2) ? h2u[(r % SR2) * C2 + c] : uint16_t(0);
            EXPECT_EQ(h2o[r * C2 + c], exp);
          }
        }
        cudaFree(d2u); cudaFree(d2o);
      }

      // 2D FP32 PAD + INSERT (1x1536 <- 1x768 at 0x0 then 0x768)
      {
        const int64_t C2 = 1536, SC2 = 768;
        std::vector<float> hfu(SC2), hfo(C2);
        for (int64_t i = 0; i < SC2; ++i) hfu[i] = 0.5f * std::cos(0.013f * i);
        void *dfu = nullptr, *dfo = nullptr;
        EXPECT_EQ(cudaMalloc(&dfu, SC2 * 4), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&dfo, C2 * 4), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(dfu, hfu.data(), SC2 * 4, cudaMemcpyHostToDevice), cudaSuccess);
        LaserKernelShapeMetaC mf{};
        laser_kernel_shape_meta_init(&mf);
        mf.op_kind = laser_hal::LASER_SLICE_PAD;
        mf.dtype_in = LASER_DTYPE_FP32;
        mf.ndim = 2;
        mf.dims[0] = 1; mf.dims[1] = C2;
        mf.sub_dims[0] = 1; mf.sub_dims[1] = SC2;
        mf.offsets[0] = 0; mf.offsets[1] = 0;
        uint64_t ifp[1] = {reinterpret_cast<uint64_t>(dfu)};
        uint64_t ofp[1] = {reinterpret_cast<uint64_t>(dfo)};
        EXPECT_EQ(laser_hal_dispatch_sm120("laser_slice_insert_pad_sm120", ifp, 1, ofp, 1, &mf, 0), LASER_STATUS_OK);
        mf.op_kind = laser_hal::LASER_SLICE_INSERT;
        mf.offsets[1] = SC2;
        uint64_t ifi[2] = {reinterpret_cast<uint64_t>(dfo), reinterpret_cast<uint64_t>(dfu)};
        EXPECT_EQ(laser_hal_dispatch_sm120("laser_slice_insert_pad_sm120", ifi, 2, ofp, 1, &mf, 0), LASER_STATUS_OK);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(hfo.data(), dfo, C2 * 4, cudaMemcpyDeviceToHost), cudaSuccess);
        for (int64_t c = 0; c < C2; ++c) {
          EXPECT_EQ(hfo[c], hfu[c % SC2]);
        }
        cudaFree(dfu); cudaFree(dfo);
      }

      // 3D INSERT (1x130x2048 <- 1x32x2048 at 0x98x0) + 3D EXTRACT (32x1024x132 -> 1x1024x132)
      {
        const int64_t D0 = 1, D1 = 130, D2 = 2048, SD1 = 32;
        std::vector<uint16_t> h3b(D1 * D2), h3u(SD1 * D2), h3o(D1 * D2);
        for (size_t i = 0; i < h3b.size(); ++i) h3b[i] = f32_to_bf16(0.2f * std::sin(0.003f * i));
        for (size_t i = 0; i < h3u.size(); ++i) h3u[i] = f32_to_bf16(-0.4f * std::cos(0.005f * i));
        void *d3b = nullptr, *d3u = nullptr, *d3o = nullptr;
        EXPECT_EQ(cudaMalloc(&d3b, h3b.size() * 2), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d3u, h3u.size() * 2), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&d3o, h3o.size() * 2), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(d3b, h3b.data(), h3b.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(d3u, h3u.data(), h3u.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
        LaserKernelShapeMetaC m3{};
        laser_kernel_shape_meta_init(&m3);
        m3.op_kind = laser_hal::LASER_SLICE_INSERT;
        m3.dtype_in = LASER_DTYPE_BF16;
        m3.ndim = 3;
        m3.dims[0] = D0; m3.dims[1] = D1; m3.dims[2] = D2;
        m3.sub_dims[0] = D0; m3.sub_dims[1] = SD1; m3.sub_dims[2] = D2;
        m3.offsets[0] = 0; m3.offsets[1] = 98; m3.offsets[2] = 0;
        uint64_t i3[2] = {reinterpret_cast<uint64_t>(d3b), reinterpret_cast<uint64_t>(d3u)};
        uint64_t o3[1] = {reinterpret_cast<uint64_t>(d3o)};
        EXPECT_EQ(laser_hal_dispatch_sm120("laser_slice_insert_pad_sm120", i3, 2, o3, 1, &m3, 0), LASER_STATUS_OK);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(h3o.data(), d3o, h3o.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
        for (int64_t s = 0; s < D1; ++s) {
          for (int64_t k = 0; k < D2; k += 17) {
            const uint16_t exp = (s >= 98) ? h3u[(s - 98) * D2 + k] : h3b[s * D2 + k];
            EXPECT_EQ(h3o[s * D2 + k], exp);
          }
        }
        cudaFree(d3b); cudaFree(d3u); cudaFree(d3o);
      }
      {
        const int64_t E0 = 4, E1 = 128, E2 = 132;
        std::vector<uint16_t> hei(E0 * E1 * E2), heo(E1 * E2);
        for (size_t i = 0; i < hei.size(); ++i) hei[i] = f32_to_bf16(0.3f * std::sin(0.011f * i));
        void *dei = nullptr, *deo = nullptr;
        EXPECT_EQ(cudaMalloc(&dei, hei.size() * 2), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&deo, heo.size() * 2), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(dei, hei.data(), hei.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
        LaserKernelShapeMetaC me{};
        laser_kernel_shape_meta_init(&me);
        me.op_kind = laser_hal::LASER_SLICE_EXTRACT;
        me.dtype_in = LASER_DTYPE_BF16;
        me.ndim = 3;
        me.dims[0] = E0; me.dims[1] = E1; me.dims[2] = E2;
        me.sub_dims[0] = 1; me.sub_dims[1] = E1; me.sub_dims[2] = E2;
        me.offsets[0] = 2; me.offsets[1] = 0; me.offsets[2] = 0;
        uint64_t ie[1] = {reinterpret_cast<uint64_t>(dei)};
        uint64_t oe[1] = {reinterpret_cast<uint64_t>(deo)};
        EXPECT_EQ(laser_hal_dispatch_sm120("laser_slice_insert_pad_sm120", ie, 1, oe, 1, &me, 0), LASER_STATUS_OK);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(heo.data(), deo, heo.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
        for (size_t i = 0; i < heo.size(); ++i) {
          EXPECT_EQ(heo[i], hei[2 * E1 * E2 + i]);
        }
        cudaFree(dei); cudaFree(deo);
      }
      cudaFree(db); cudaFree(du); cudaFree(do1);
    }

    // 4b) cublasLt BF16 GELU_BIAS + plain BIAS + M=40 res_adarms on representative shapes
    for (auto shp : std::vector<std::tuple<int64_t, int64_t, int64_t, int, int>>{
             {392, 4096, 1024, 1, LASER_EPILOGUE_GELU},
             {98, 4096, 4096, 1, LASER_EPILOGUE_GELU},
             {40, 6144, 1536, 1, LASER_EPILOGUE_GELU},
             {392, 1024, 4096, 1, LASER_EPILOGUE_NONE},
             {392, 3072, 1024, 1, LASER_EPILOGUE_NONE},
             {130, 2048, 6144, 0, LASER_EPILOGUE_NONE}}) {
      const int64_t M = std::get<0>(shp), N = std::get<1>(shp), K = std::get<2>(shp);
      const int has_b = std::get<3>(shp), epi = std::get<4>(shp);
      std::vector<uint16_t> ha(M * K), hb(N * K), hbias(N), ho(M * N);
      for (int64_t i = 0; i < M * K; ++i) ha[i] = f32_to_bf16(0.55f * std::sin(0.017f * i));
      for (int64_t i = 0; i < N * K; ++i) hb[i] = f32_to_bf16(0.25f * std::cos(0.013f * i));
      for (int64_t i = 0; i < N; ++i) hbias[i] = f32_to_bf16(0.15f * std::sin(0.029f * i));
      void *da = nullptr, *db = nullptr, *dbias = nullptr, *dout = nullptr;
      EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&db, hb.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dbias, hbias.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dout, ho.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), hbias.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      LaserKernelShapeMetaC mc{};
      laser_kernel_shape_meta_init(&mc);
      mc.M = M; mc.N = N; mc.K = K;
      mc.precision_mode = LASER_PRECISION_BF16;
      mc.has_bias = has_b;
      mc.epilogue = epi;
      mc.use_pdl = 1;
      uint64_t ins[3] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(db), reinterpret_cast<uint64_t>(dbias)};
      uint64_t out_arr[1] = {reinterpret_cast<uint64_t>(dout)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", ins, has_b ? 3u : 2u, out_arr, 1, &mc, 0), LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      std::vector<float> ref, got;
      for (int64_t m : {int64_t(0), M / 2, M - 1}) {
        for (int64_t n = 0; n < N; n += 29) {
          double acc = 0.0;
          for (int64_t k = 0; k < K; ++k) acc += bf16_to_f32(ha[m * K + k]) * bf16_to_f32(hb[n * K + k]);
          float x = static_cast<float>(acc) + (has_b ? bf16_to_f32(hbias[n]) : 0.0f);
          if (epi == LASER_EPILOGUE_GELU) {
            x = 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
          }
          ref.push_back(x);
          got.push_back(bf16_to_f32(ho[m * N + n]));
        }
      }
      int nans = 0;
      const double c = compute_cos_and_check_nans(ref, got, &nans);
      std::printf("  cublasLt BF16 M=%lld N=%lld K=%lld bias=%d epi=%d cos=%.6f\n",
                  (long long)M, (long long)N, (long long)K, has_b, epi, c);
      EXPECT_EQ(nans, 0);
      EXPECT_TRUE(c >= 0.9995);
      cudaFree(da); cudaFree(db); cudaFree(dbias); cudaFree(dout);
    }

    // 4c) INT8_b32 via laser_curated_w8a16_skinny_sm120 on M=130,392,98 + timing vs BF16
    struct Int8Case { int64_t M, N, K; int has_bias, epi; };
    const std::vector<Int8Case> cases = {
        {130, 2048, 2048, 0, LASER_EPILOGUE_NONE},
        {130, 12288, 2048, 0, LASER_EPILOGUE_NONE},
        {130, 2048, 6144, 0, LASER_EPILOGUE_NONE},
        {392, 4096, 1024, 1, LASER_EPILOGUE_GELU},
        {98, 4096, 4096, 1, LASER_EPILOGUE_GELU},
    };
    for (const auto& tc : cases) {
      const int64_t M = tc.M, N = tc.N, K = tc.K;
      const int64_t num_k_blks = K / 32;
      std::vector<uint16_t> ha(M * K), hw(N * K), hbias(N), ho(M * N);
      for (int64_t i = 0; i < M * K; ++i) ha[i] = f32_to_bf16(0.25f * std::sin(0.011f * (i % 997)));
      for (int64_t i = 0; i < N * K; ++i) {
        float wv = 0.5f * std::cos(0.017f * (i % 1021));
        if ((i % 257) == 7) wv = -12.5f;
        if (((i >> 5) % 19) == 5) wv = 0.0f;
        hw[i] = f32_to_bf16(wv);
      }
      for (int64_t i = 0; i < N; ++i) hbias[i] = f32_to_bf16(0.05f * std::sin(0.023f * i));

      void *da = nullptr, *dw = nullptr, *dq = nullptr, *dsf = nullptr, *dbias = nullptr, *dout = nullptr;
      EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dw, hw.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dq, N * K), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dsf, N * num_k_blks * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dbias, hbias.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dout, M * N * 2), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), hbias.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

      LaserKernelShapeMetaC qm{};
      laser_kernel_shape_meta_init(&qm);
      qm.M = N; qm.N = 0; qm.K = K;
      qm.precision_mode = LASER_PRECISION_INT8;
      qm.op_kind = 0;
      qm.dtype_out = LASER_DTYPE_BF16;
      qm.sf_layout = LASER_SF_LINEAR;
      qm.use_pdl = 1;
      uint64_t qins[1] = {reinterpret_cast<uint64_t>(dw)};
      uint64_t qouts[2] = {reinterpret_cast<uint64_t>(dq), reinterpret_cast<uint64_t>(dsf)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_quantize_int8_b32_sm120", qins, 1, qouts, 2, &qm, 0), LASER_STATUS_OK);

      LaserKernelShapeMetaC gm{};
      laser_kernel_shape_meta_init(&gm);
      gm.M = M; gm.N = N; gm.K = K;
      gm.precision_mode = LASER_PRECISION_INT8;
      gm.block_size = 32;
      gm.mxfp8_inputs = 0;
      gm.sf_layout = LASER_SF_LINEAR;
      gm.has_bias = tc.has_bias;
      gm.epilogue = tc.epi;
      gm.alpha = 1.0f;
      gm.use_pdl = 1;
      uint64_t gins[4] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(dq),
                          reinterpret_cast<uint64_t>(dsf), reinterpret_cast<uint64_t>(dbias)};
      uint32_t nin = tc.has_bias ? 4u : 3u;
      uint64_t gouts[1] = {reinterpret_cast<uint64_t>(dout)};
      EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_w8a16_skinny_sm120", gins, nin, gouts, 1, &gm, 0), LASER_STATUS_OK);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(ho.data(), dout, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);

      std::vector<int8_t> hq(N * K);
      std::vector<uint16_t> hsf(N * num_k_blks);
      EXPECT_EQ(cudaMemcpy(hq.data(), dq, hq.size(), cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(hsf.data(), dsf, hsf.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);

      std::vector<float> ref, got;
      for (int64_t r : {int64_t(0), M / 2, M - 1}) {
        for (int64_t c = 0; c < N; c += 193) {
          double acc = 0.0;
          for (int64_t k = 0; k < K; ++k) {
            const float sc = bf16_to_f32(hsf[c * num_k_blks + (k >> 5)]);
            acc += static_cast<double>(bf16_to_f32(ha[r * K + k])) * (static_cast<double>(hq[c * K + k]) * sc);
          }
          float v = static_cast<float>(acc) + (tc.has_bias ? bf16_to_f32(hbias[c]) : 0.0f);
          if (tc.epi == LASER_EPILOGUE_GELU) {
            v = 0.5f * v * (1.0f + std::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
          }
          ref.push_back(v);
          got.push_back(bf16_to_f32(ho[r * N + c]));
        }
      }
      int nans = 0;
      const double cg = compute_cos_and_check_nans(ref, got, &nans);

      // Quick latency comparison vs cublasLt BF16
      cudaEvent_t e0, e1;
      cudaEventCreate(&e0); cudaEventCreate(&e1);
      for (int it = 0; it < 5; ++it) {
        laser_hal_dispatch_sm120("laser_curated_w8a16_skinny_sm120", gins, nin, gouts, 1, &gm, 0);
      }
      cudaEventRecord(e0, 0);
      for (int it = 0; it < 20; ++it) {
        laser_hal_dispatch_sm120("laser_curated_w8a16_skinny_sm120", gins, nin, gouts, 1, &gm, 0);
      }
      cudaEventRecord(e1, 0);
      cudaEventSynchronize(e1);
      float ms_int8 = 0.0f;
      cudaEventElapsedTime(&ms_int8, e0, e1);

      LaserKernelShapeMetaC bm{};
      laser_kernel_shape_meta_init(&bm);
      bm.M = M; bm.N = N; bm.K = K;
      bm.precision_mode = LASER_PRECISION_BF16;
      bm.has_bias = tc.has_bias;
      bm.epilogue = tc.epi;
      bm.use_pdl = 1;
      uint64_t bins[3] = {reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(dw), reinterpret_cast<uint64_t>(dbias)};
      uint32_t bnin = tc.has_bias ? 3u : 2u;
      for (int it = 0; it < 5; ++it) {
        laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", bins, bnin, gouts, 1, &bm, 0);
      }
      cudaEventRecord(e0, 0);
      for (int it = 0; it < 20; ++it) {
        laser_hal_dispatch_sm120("laser_cutlass_sm120_uncovered_gemm", bins, bnin, gouts, 1, &bm, 0);
      }
      cudaEventRecord(e1, 0);
      cudaEventSynchronize(e1);
      float ms_bf16 = 0.0f;
      cudaEventElapsedTime(&ms_bf16, e0, e1);
      cudaEventDestroy(e0); cudaEventDestroy(e1);

      std::printf("  INT8_b32 M=%lld N=%lld K=%lld bias=%d epi=%d cos=%.6f int8_us=%.2f bf16_us=%.2f\n",
                  (long long)M, (long long)N, (long long)K, tc.has_bias, tc.epi, cg,
                  (ms_int8 / 20.0f) * 1000.0f, (ms_bf16 / 20.0f) * 1000.0f);
      EXPECT_EQ(nans, 0);
      EXPECT_TRUE(cg >= 0.999);
      cudaFree(da); cudaFree(dw); cudaFree(dq); cudaFree(dsf); cudaFree(dbias); cudaFree(dout);
    }
  }

  std::printf("  Phase 3 (INT8_b32 quant+GEMM, tile_nvfp4_sm120, coop Euler/RoPE/Ada) PASSED\n");
}

void test_cuda_batch_a_skinny_mt_gelu_rope_glu() {
  std::printf("[CUDA] test_cuda_batch_a_skinny_mt_gelu_rope_glu...\n");

  // 1) 17 <= M <= 64 single-m_slice (kRows=48/64) W8A16 / W4A16 / BF16 correctness & M=40 bench
  {
    struct Case { int64_t M, N, K; int epi; };
    const Case cases[] = {
        {40, 1536, 6144, LASER_EPILOGUE_NONE},
        {40, 6144, 1536, LASER_EPILOGUE_GELU},
        {48, 2048, 2048, LASER_EPILOGUE_RESIDUAL_ADD},
        {64, 1024, 2048, LASER_EPILOGUE_SILU},
    };
    for (const auto& tc : cases) {
      const int64_t M = tc.M, N = tc.N, K = tc.K;
      std::vector<uint16_t> ha(M * K), hw_bf16(N * K), hbias(N), hres(M * N);
      for (int64_t i = 0; i < M * K; ++i) ha[i] = f32_to_bf16(0.25f * std::sin(0.013f * i));
      for (int64_t i = 0; i < N * K; ++i) hw_bf16[i] = f32_to_bf16(0.25f * std::cos(0.017f * i));
      for (int64_t i = 0; i < N; ++i) hbias[i] = f32_to_bf16(0.05f * std::sin(0.03f * i));
      for (int64_t i = 0; i < M * N; ++i) hres[i] = f32_to_bf16(0.1f * std::cos(0.02f * i));

      void *da = nullptr, *dw_bf16 = nullptr, *dw_q = nullptr, *dsf = nullptr;
      void *dbias = nullptr, *dres = nullptr, *do1 = nullptr, *do2 = nullptr;
      EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dw_bf16, hw_bf16.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dw_q, N * K), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dsf, (N + 128) * (K / 16 + 16)), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dbias, N * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dres, M * N * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&do1, M * N * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&do2, M * N * 2), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dw_bf16, hw_bf16.data(), hw_bf16.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dbias, hbias.data(), N * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dres, hres.data(), M * N * 2, cudaMemcpyHostToDevice), cudaSuccess);

      // Deterministic quantized weights: MXFP8 (E4M3 + E8M0) and NVFP4 (E2M1 + UE4M3)
      std::vector<uint8_t> hq8(N * K), hsf8(N * (K / 32));
      std::vector<float> hw8_ref(N * K);
      static const uint8_t fp8_codes[4] = {0x38, 0x30, 0xb8, 0x40}; // 1.0, 0.5, -1.0, 2.0
      static const float fp8_vals[4] = {1.0f, 0.5f, -1.0f, 2.0f};
      for (int64_t r = 0; r < N; ++r) {
        for (int64_t kb = 0; kb < K / 32; ++kb) {
          const uint8_t e8 = static_cast<uint8_t>(126 + ((r + kb) & 1));
          const float sc = (e8 == 127) ? 1.0f : 0.5f;
          hsf8[r * (K / 32) + kb] = e8;
          for (int64_t kk = 0; kk < 32; ++kk) {
            const int sel = static_cast<int>((r * 3 + kb * 5 + kk) & 3);
            hq8[r * K + kb * 32 + kk] = fp8_codes[sel];
            hw8_ref[r * K + kb * 32 + kk] = fp8_vals[sel] * sc;
          }
        }
      }
      std::vector<uint16_t> hw8_bf16(N * K);
      for (int64_t i = 0; i < N * K; ++i) hw8_bf16[i] = f32_to_bf16(hw8_ref[i]);
      EXPECT_EQ(cudaMemcpy(dw_bf16, hw8_bf16.data(), hw8_bf16.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dw_q, hq8.data(), hq8.size(), cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dsf, hsf8.data(), hsf8.size(), cudaMemcpyHostToDevice), cudaSuccess);

      // Exact BF16 reference via cublasLt on dequantized W8 weights
      LaserKernelShapeMetaC rm{};
      laser_kernel_shape_meta_init(&rm);
      rm.M = M; rm.N = N; rm.K = K;
      rm.precision_mode = LASER_PRECISION_BF16;
      rm.has_bias = 1;
      rm.has_residual = (tc.epi == LASER_EPILOGUE_RESIDUAL_ADD) ? 1 : 0;
      rm.epilogue = tc.epi;
      rm.use_pdl = 1;
      uint64_t rins[4] = {
          reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(dw_bf16),
          reinterpret_cast<uint64_t>(dbias), reinterpret_cast<uint64_t>(dres)};
      uint64_t ro1[1] = {reinterpret_cast<uint64_t>(do1)};
      uint64_t ro2[1] = {reinterpret_cast<uint64_t>(do2)};
      EXPECT_EQ(laser_hal_dispatch_sm120(
                    "laser_cutlass_sm120_uncovered_gemm", rins, rm.has_residual ? 4u : 3u, ro1, 1, &rm, 0),
                0);

      // Verify BF16 skinny (kRows=48/64, m_slices=1) when epi is NONE/RESIDUAL_ADD
      if (tc.epi == LASER_EPILOGUE_NONE || tc.epi == LASER_EPILOGUE_RESIDUAL_ADD) {
        EXPECT_EQ(laser_hal_dispatch_sm120(
                      "laser_curated_bf16_skinny_sm120", rins, rm.has_residual ? 4u : 3u, ro2, 1, &rm, 0),
                  0);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<uint16_t> h1b(M * N), h2b(M * N);
        EXPECT_EQ(cudaMemcpy(h1b.data(), do1, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(cudaMemcpy(h2b.data(), do2, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
        std::vector<float> f1b(M * N), f2b(M * N);
        for (int64_t i = 0; i < M * N; ++i) {
          f1b[i] = bf16_to_f32(h1b[i]);
          f2b[i] = bf16_to_f32(h2b[i]);
        }
        int nans_bf = 0;
        double cos_bf = compute_cos_and_check_nans(f1b, f2b, &nans_bf);
        EXPECT_EQ(nans_bf, 0);
        EXPECT_TRUE(cos_bf >= 0.9999);
      }

      // W8A16 MXFP8 single-m_slice test
      LaserKernelShapeMetaC wm{};
      laser_kernel_shape_meta_init(&wm);
      wm.M = M; wm.N = N; wm.K = K;
      wm.precision_mode = LASER_PRECISION_MXFP8;
      wm.sf_layout = LASER_SF_LINEAR;
      wm.has_bias = 1;
      wm.has_residual = rm.has_residual;
      wm.epilogue = tc.epi;
      wm.use_pdl = 1;
      uint64_t wins[5] = {
          reinterpret_cast<uint64_t>(da), reinterpret_cast<uint64_t>(dw_q),
          reinterpret_cast<uint64_t>(dsf), reinterpret_cast<uint64_t>(dbias),
          reinterpret_cast<uint64_t>(dres)};
      EXPECT_EQ(laser_hal_dispatch_sm120(
                    "laser_curated_w8a16_skinny_sm120", wins, wm.has_residual ? 5u : 4u, ro2, 1, &wm, 0),
                0);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      std::vector<uint16_t> h1(M * N), h2(M * N);
      EXPECT_EQ(cudaMemcpy(h1.data(), do1, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(h2.data(), do2, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      std::vector<float> f1(M * N), f2(M * N);
      for (int64_t i = 0; i < M * N; ++i) {
        f1[i] = bf16_to_f32(h1[i]);
        f2[i] = bf16_to_f32(h2[i]);
      }
      int nans = 0;
      double cos_w8 = compute_cos_and_check_nans(f1, f2, &nans);
      EXPECT_EQ(nans, 0);
      EXPECT_TRUE(cos_w8 >= 0.9999);

      // Deterministic W4A16 NVFP4 (E2M1 + UE4M3) and exact BF16 reference
      std::vector<uint8_t> hq4(N * (K / 2)), hsf4(N * (K / 16));
      std::vector<uint16_t> hw4_bf16(N * K);
      static const uint8_t fp4_nib[4] = {0x2, 0x1, 0xa, 0x3}; // 1.0, 0.5, -1.0, 1.5
      static const float fp4_val[4] = {1.0f, 0.5f, -1.0f, 1.5f};
      for (int64_t r = 0; r < N; ++r) {
        for (int64_t kb = 0; kb < K / 16; ++kb) {
          const uint8_t ue = ((r + kb) & 1) ? 0x38u : 0x30u; // 1.0 or 0.5
          const float sc = ((r + kb) & 1) ? 1.0f : 0.5f;
          hsf4[r * (K / 16) + kb] = ue;
          for (int64_t kk = 0; kk < 16; kk += 2) {
            const int s0 = static_cast<int>((r * 3 + kb * 5 + kk) & 3);
            const int s1 = static_cast<int>((r * 3 + kb * 5 + kk + 1) & 3);
            hq4[r * (K / 2) + (kb * 16 + kk) / 2] = fp4_nib[s0] | (fp4_nib[s1] << 4);
            hw4_bf16[r * K + kb * 16 + kk] = f32_to_bf16(fp4_val[s0] * sc);
            hw4_bf16[r * K + kb * 16 + kk + 1] = f32_to_bf16(fp4_val[s1] * sc);
          }
        }
      }
      EXPECT_EQ(cudaMemcpy(dw_bf16, hw4_bf16.data(), hw4_bf16.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dw_q, hq4.data(), hq4.size(), cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dsf, hsf4.data(), hsf4.size(), cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(laser_hal_dispatch_sm120(
                    "laser_cutlass_sm120_uncovered_gemm", rins, rm.has_residual ? 4u : 3u, ro1, 1, &rm, 0),
                0);
      wm.precision_mode = LASER_PRECISION_NVFP4;
      wm.global_scale = 1.0f;
      EXPECT_EQ(laser_hal_dispatch_sm120(
                    "laser_curated_w4a16_skinny_sm120", wins, wm.has_residual ? 5u : 4u, ro2, 1, &wm, 0),
                0);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(h1.data(), do1, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(h2.data(), do2, M * N * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      for (int64_t i = 0; i < M * N; ++i) {
        f1[i] = bf16_to_f32(h1[i]);
        f2[i] = bf16_to_f32(h2[i]);
      }
      double cos_w4 = compute_cos_and_check_nans(f1, f2, &nans);
      EXPECT_EQ(nans, 0);
      EXPECT_TRUE(cos_w4 >= 0.9999);

      if (M == 40) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int it = 0; it < 5; ++it) {
          laser_hal_dispatch_sm120("laser_curated_w4a16_skinny_sm120", wins, 4u, ro2, 1, &wm, 0);
        }
        cudaEventRecord(e0, 0);
        for (int it = 0; it < 20; ++it) {
          laser_hal_dispatch_sm120("laser_curated_w4a16_skinny_sm120", wins, 4u, ro2, 1, &wm, 0);
        }
        cudaEventRecord(e1, 0);
        cudaEventSynchronize(e1);
        float ms_w4 = 0.0f;
        cudaEventElapsedTime(&ms_w4, e0, e1);
        wm.precision_mode = LASER_PRECISION_MXFP8;
        for (int it = 0; it < 5; ++it) {
          laser_hal_dispatch_sm120("laser_curated_w8a16_skinny_sm120", wins, 4u, ro2, 1, &wm, 0);
        }
        cudaEventRecord(e0, 0);
        for (int it = 0; it < 20; ++it) {
          laser_hal_dispatch_sm120("laser_curated_w8a16_skinny_sm120", wins, 4u, ro2, 1, &wm, 0);
        }
        cudaEventRecord(e1, 0);
        cudaEventSynchronize(e1);
        float ms_w8 = 0.0f;
        cudaEventElapsedTime(&ms_w8, e0, e1);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        std::printf("  [bench] M=40 N=%lld K=%lld epi=%d: w8a16=%.2f us, w4a16=%.2f us (cos_w8=%.5f cos_w4=%.5f)\n",
                    (long long)N, (long long)K, tc.epi,
                    (ms_w8 / 20.0f) * 1000.0f, (ms_w4 / 20.0f) * 1000.0f, cos_w8, cos_w4);
      }

      cudaFree(da); cudaFree(dw_bf16); cudaFree(dw_q); cudaFree(dsf);
      cudaFree(dbias); cudaFree(dres); cudaFree(do1); cudaFree(do2);
    }
  }

  // 2) cluster_splitkv_qkv_kernel rotate_half parity vs fused_qkv_rope_split + splitkv_attn
  for (int D : {128, 256}) {
    const int B = 1, M = 8, L_kv = 256, prefix = 248, Hq = 8, Hkv = 1;
    const int half = D / 2;
    const int qkv_cols = (Hq + 2 * Hkv) * D;
    std::vector<uint16_t> hqkv(M * qkv_cols), hcos(M * half), hsin(M * half), hpacked(M * D);
    std::vector<uint16_t> hk(L_kv * Hkv * D), hv(L_kv * Hkv * D);
    for (int i = 0; i < M * qkv_cols; ++i) hqkv[i] = f32_to_bf16(0.25f * std::sin(0.017f * i));
    for (int i = 0; i < M * half; ++i) {
      const float ang = 0.013f * i;
      hcos[i] = f32_to_bf16(std::cos(ang));
      hsin[i] = f32_to_bf16(std::sin(ang));
    }
    for (int m = 0; m < M; ++m) {
      std::memcpy(hpacked.data() + m * D, hcos.data() + m * half, half * 2);
      std::memcpy(hpacked.data() + m * D + half, hsin.data() + m * half, half * 2);
    }
    for (int i = 0; i < L_kv * Hkv * D; ++i) {
      hk[i] = f32_to_bf16(0.2f * std::cos(0.011f * i));
      hv[i] = f32_to_bf16(0.2f * std::sin(0.019f * i));
    }
    void *dqkv = nullptr, *dcos = nullptr, *dsin = nullptr, *dpacked = nullptr;
    void *dk_ref = nullptr, *dv_ref = nullptr, *dq_ref = nullptr, *do_ref = nullptr;
    void *dk_pk = nullptr, *dv_pk = nullptr, *do_pk = nullptr;
    void *dk_sep = nullptr, *dv_sep = nullptr, *do_sep = nullptr;
    EXPECT_EQ(cudaMalloc(&dqkv, hqkv.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dcos, hcos.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsin, hsin.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dpacked, hpacked.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dq_ref, M * Hq * D * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dk_ref, hk.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dv_ref, hv.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do_ref, M * Hq * D * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dk_pk, hk.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dv_pk, hv.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do_pk, M * Hq * D * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dk_sep, hk.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dv_sep, hv.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do_sep, M * Hq * D * 2), cudaSuccess);

    EXPECT_EQ(cudaMemcpy(dqkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dcos, hcos.data(), hcos.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsin, hsin.data(), hsin.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dpacked, hpacked.data(), hpacked.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    for (void* p : {dk_ref, dk_pk, dk_sep}) {
      EXPECT_EQ(cudaMemcpy(p, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    }
    for (void* p : {dv_ref, dv_pk, dv_sep}) {
      EXPECT_EQ(cudaMemcpy(p, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    }

    // Reference: fused_qkv_rope_split -> splitkv_attn
    LaserKernelShapeMetaC rm{};
    laser_kernel_shape_meta_init(&rm);
    rm.batch = B; rm.seq_len = M; rm.q_tokens = M;
    rm.q_heads = Hq; rm.kv_heads = Hkv; rm.head_dim = D;
    rm.layout_bhsd = 0;
    rm.kv_seq_offset = prefix;
    rm.kv_seq_stride = L_kv;
    rm.has_qk_norm = 0;
    rm.use_pdl = 1;
    uint64_t rins[3] = {reinterpret_cast<uint64_t>(dqkv), reinterpret_cast<uint64_t>(dcos), reinterpret_cast<uint64_t>(dsin)};
    uint64_t routs[3] = {reinterpret_cast<uint64_t>(dq_ref), reinterpret_cast<uint64_t>(dk_ref), reinterpret_cast<uint64_t>(dv_ref)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_fused_qkv_rope_split_sm120", rins, 3, routs, 3, &rm, 0), 0);

    const float sc = 1.0f / std::sqrt(static_cast<float>(D));
    LaserKernelShapeMetaC am{};
    laser_kernel_shape_meta_init(&am);
    am.batch = B; am.q_tokens = M; am.kv_tokens = L_kv; am.kv_stride = L_kv;
    am.q_heads = Hq; am.kv_heads = Hkv; am.head_dim = D;
    am.causal = 1; am.layout_bhsd = 0; am.scale = sc; am.precision_mode = LASER_PRECISION_BF16; am.use_pdl = 1;
    uint64_t ains[3] = {reinterpret_cast<uint64_t>(dq_ref), reinterpret_cast<uint64_t>(dk_ref), reinterpret_cast<uint64_t>(dv_ref)};
    uint64_t aouts[1] = {reinterpret_cast<uint64_t>(do_ref)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_splitkv_attn_sm120", ains, 3, aouts, 1, &am, 0), 0);

    // Packed rotate_half (op_kind=1, bcast_mode=1)
    am.op_kind = 1; am.bcast_mode = 1; am.kv_seq_offset = prefix;
    uint64_t pins[4] = {reinterpret_cast<uint64_t>(dqkv), reinterpret_cast<uint64_t>(dpacked), reinterpret_cast<uint64_t>(dk_pk), reinterpret_cast<uint64_t>(dv_pk)};
    uint64_t pouts[1] = {reinterpret_cast<uint64_t>(do_pk)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_splitkv_attn_sm120", pins, 4, pouts, 1, &am, 0), 0);

    // Separate cos/sin rotate_half (op_kind=2, bcast_mode=1)
    am.op_kind = 2; am.bcast_mode = 1;
    uint64_t sins[5] = {reinterpret_cast<uint64_t>(dqkv), reinterpret_cast<uint64_t>(dcos), reinterpret_cast<uint64_t>(dsin), reinterpret_cast<uint64_t>(dk_sep), reinterpret_cast<uint64_t>(dv_sep)};
    uint64_t souts[1] = {reinterpret_cast<uint64_t>(do_sep)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_splitkv_attn_sm120", sins, 5, souts, 1, &am, 0), 0);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> ho_ref(M * Hq * D), ho_pk(M * Hq * D), ho_sep(M * Hq * D);
    EXPECT_EQ(cudaMemcpy(ho_ref.data(), do_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho_pk.data(), do_pk, ho_pk.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho_sep.data(), do_sep, ho_sep.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(ho_pk.data(), ho_sep.data(), ho_pk.size() * 2) == 0);
    std::vector<float> fref(M * Hq * D), fpk(M * Hq * D);
    for (int i = 0; i < M * Hq * D; ++i) {
      fref[i] = bf16_to_f32(ho_ref[i]);
      fpk[i] = bf16_to_f32(ho_pk[i]);
    }
    int nans = 0;
    double c = compute_cos_and_check_nans(fref, fpk, &nans);
    std::printf("  splitkv_qkv rotate_half D=%d cos=%.6f\n", D, c);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(c >= 0.9995);

    cudaFree(dqkv); cudaFree(dcos); cudaFree(dsin); cudaFree(dpacked);
    cudaFree(dq_ref); cudaFree(dk_ref); cudaFree(dv_ref); cudaFree(do_ref);
    cudaFree(dk_pk); cudaFree(dv_pk); cudaFree(do_pk);
    cudaFree(dk_sep); cudaFree(dv_sep); cudaFree(do_sep);
  }

  // 3) tma_streamk_glu_bf16 benchmark on target Gate+Up->GLU shapes
  {
    struct GluShape { int64_t M, H, K; };
    for (const auto& gs : {GluShape{160, 11008, 2048}, GluShape{392, 3456, 1280}, GluShape{544, 16384, 2048}}) {
      std::vector<uint16_t> ha(gs.M * gs.K), hw(2 * gs.H * gs.K);
      for (int64_t i = 0; i < gs.M * gs.K; ++i) ha[i] = f32_to_bf16(0.25f * std::sin(0.01f * i));
      for (int64_t i = 0; i < 2 * gs.H * gs.K; ++i) hw[i] = f32_to_bf16(0.25f * std::cos(0.011f * (i % 8192)));
      void *da = nullptr, *dw = nullptr, *dout = nullptr;
      EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dw, hw.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dout, gs.M * gs.H * 2), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

      cudaEvent_t e0, e1;
      cudaEventCreate(&e0); cudaEventCreate(&e1);
      for (int it = 0; it < 3; ++it) {
        EXPECT_EQ(laser_curated_tma_streamk_glu_bf16_sm120(
                      da, dw, nullptr, dout, gs.M, gs.H, gs.K, LASER_EPILOGUE_SWIGLU, 1, 0),
                  0);
      }
      cudaEventRecord(e0, 0);
      for (int it = 0; it < 15; ++it) {
        laser_curated_tma_streamk_glu_bf16_sm120(
            da, dw, nullptr, dout, gs.M, gs.H, gs.K, LASER_EPILOGUE_SWIGLU, 1, 0);
      }
      cudaEventRecord(e1, 0);
      cudaEventSynchronize(e1);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, e0, e1);
      cudaEventDestroy(e0); cudaEventDestroy(e1);
      std::printf("  [bench] tma_streamk_glu (%lld, %lld, %lld): %.2f us/call\n",
                  (long long)gs.M, (long long)gs.H, (long long)gs.K, (ms / 15.0f) * 1000.0f);
      cudaFree(da); cudaFree(dw); cudaFree(dout);
    }
  }

  // 4) S<=8 BF16 skinny (M=16, K=3072) & S<=8 Cluster Split-KV (D=128 kv=256, D=256 kv=544)
  {
    const int64_t M = 16, N = 2048, K = 3072;
    std::vector<uint16_t> ha(M * K), hw(N * K);
    std::vector<float> href(M * N, 0.0f);
    for (int64_t i = 0; i < M * K; ++i) ha[i] = f32_to_bf16(0.25f * std::sin(0.013f * i));
    for (int64_t i = 0; i < N * K; ++i) hw[i] = f32_to_bf16(0.25f * std::cos(0.017f * (i % 4096)));
    for (int64_t m = 0; m < M; ++m) {
      for (int64_t n = 0; n < std::min<int64_t>(N, 64); ++n) {
        double acc = 0.0;
        for (int64_t k = 0; k < K; ++k) {
          acc += static_cast<double>(bf16_to_f32(ha[m * K + k])) * bf16_to_f32(hw[n * K + k]);
        }
        href[m * N + n] = static_cast<float>(acc);
      }
    }
    void *da = nullptr, *dw = nullptr, *dout = nullptr;
    EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dw, hw.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout, M * N * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int it = 0; it < 3; ++it) {
      EXPECT_EQ(laser_curated_bf16_skinny_sm120(da, dw, nullptr, nullptr, dout, M, N, K, 1.0f, 1, 0), 0);
    }
    cudaEventRecord(e0, 0);
    for (int it = 0; it < 20; ++it) {
      laser_curated_bf16_skinny_sm120(da, dw, nullptr, nullptr, dout, M, N, K, 1.0f, 1, 0);
    }
    cudaEventRecord(e1, 0);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    std::vector<uint16_t> ho(M * N);
    EXPECT_EQ(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    std::vector<float> fref(M * 64), fout(M * 64);
    for (int64_t m = 0; m < M; ++m) {
      for (int64_t n = 0; n < 64; ++n) {
        fref[m * 64 + n] = href[m * N + n];
        fout[m * 64 + n] = bf16_to_f32(ho[m * N + n]);
      }
    }
    int nans = 0;
    double c = compute_cos_and_check_nans(fref, fout, &nans);
    std::printf("  [bench] bf16_skinny (16, 2048, 3072): %.2f us/call (cos=%.6f)\n", (ms / 20.0f) * 1000.0f, c);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(c >= 0.9999);
    cudaFree(da); cudaFree(dw); cudaFree(dout);
  }
  {
    struct SplitCfg { int Hq, Hkv, L, D; };
    for (const auto& scfg : {SplitCfg{16, 2, 256, 128}, SplitCfg{8, 1, 544, 256}}) {
      const int B = 1, M = 1, Hq = scfg.Hq, Hkv = scfg.Hkv, L = scfg.L, D = scfg.D;
      const int G = Hq / Hkv;
      std::vector<uint16_t> hq(Hq * D), hk(Hkv * L * D), hv(Hkv * L * D);
      for (size_t i = 0; i < hq.size(); ++i) hq[i] = f32_to_bf16(0.3f * std::sin(0.011f * i));
      for (size_t i = 0; i < hk.size(); ++i) hk[i] = f32_to_bf16(0.3f * std::cos(0.007f * (i % 4096)));
      for (size_t i = 0; i < hv.size(); ++i) hv[i] = f32_to_bf16(0.3f * std::sin(0.019f * (i % 4096)));
      const float scale = 1.0f / std::sqrt(static_cast<float>(D));
      std::vector<float> href(Hq * D, 0.0f);
      for (int qh = 0; qh < Hq; ++qh) {
        const int kvh = qh / G;
        std::vector<float> scores(L);
        float mx = -1e30f;
        for (int k = 0; k < L; ++k) {
          double dot = 0.0;
          for (int d = 0; d < D; ++d) {
            dot += static_cast<double>(bf16_to_f32(hq[qh * D + d])) *
                   bf16_to_f32(hk[(kvh * L + k) * D + d]);
          }
          scores[k] = static_cast<float>(dot) * scale;
          if (scores[k] > mx) mx = scores[k];
        }
        double denom = 0.0;
        for (int k = 0; k < L; ++k) {
          scores[k] = std::exp(scores[k] - mx);
          denom += scores[k];
        }
        for (int d = 0; d < D; ++d) {
          double acc = 0.0;
          for (int k = 0; k < L; ++k) {
            acc += (scores[k] / denom) * bf16_to_f32(hv[(kvh * L + k) * D + d]);
          }
          href[qh * D + d] = static_cast<float>(acc);
        }
      }
      void *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
      EXPECT_EQ(cudaMalloc(&dq, hq.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dk, hk.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dv, hv.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMalloc(&dout, hq.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
      cudaEvent_t e0, e1;
      cudaEventCreate(&e0); cudaEventCreate(&e1);
      for (int it = 0; it < 3; ++it) {
        EXPECT_EQ(laser_curated_splitkv_attn_sm120(
                      dq, dk, dv, nullptr, nullptr, nullptr, dout, nullptr,
                      B, M, L, Hq, Hkv, D, 0, 0, scale, 1, LASER_PRECISION_BF16, 1, 0),
                  0);
      }
      cudaEventRecord(e0, 0);
      for (int it = 0; it < 20; ++it) {
        laser_curated_splitkv_attn_sm120(
            dq, dk, dv, nullptr, nullptr, nullptr, dout, nullptr,
            B, M, L, Hq, Hkv, D, 0, 0, scale, 1, LASER_PRECISION_BF16, 1, 0);
      }
      cudaEventRecord(e1, 0);
      cudaEventSynchronize(e1);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, e0, e1);
      cudaEventDestroy(e0); cudaEventDestroy(e1);
      std::vector<uint16_t> ho(Hq * D);
      EXPECT_EQ(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      std::vector<float> fout(Hq * D);
      for (size_t i = 0; i < fout.size(); ++i) fout[i] = bf16_to_f32(ho[i]);
      int nans = 0;
      double c = compute_cos_and_check_nans(href, fout, &nans);
      std::printf("  [bench] splitkv cluster (Hq=%d, Hkv=%d, L=%d, D=%d): %.2f us/call (cos=%.6f)\n",
                  Hq, Hkv, L, D, (ms / 20.0f) * 1000.0f, c);
      EXPECT_EQ(nans, 0);
      EXPECT_TRUE(c >= 0.9999);
      cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
    }
  }

  std::printf("  Batch-A (kRows=48/64 skinny, rotate_half splitkv_qkv, tma_streamk_glu) PASSED\n");
}

void test_cuda_splitkv_op3_and_smallm_s3567_and_m40_sub() {
  std::printf("[CUDA] test_cuda_splitkv_op3_and_smallm_s3567_and_m40_sub...\n");
  // 1) splitkv FROM_QKV op_kind=3 (no_kv_write on read-only [B,Hkv,prefix,D] cache, kvTokens > qTokens)
  struct QkvCase { int M, L_kv, prefix, Hq, Hkv, D, causal, layout_bhsd; };
  for (const auto& qc : {
           QkvCase{10, 544, 534, 8, 1, 256, 0, 1},
           QkvCase{10, 544, 534, 8, 1, 256, 1, 0},
           QkvCase{16, 256, 240, 16, 2, 128, 1, 1},
       }) {
    const int B = 1, M = qc.M, L_kv = qc.L_kv, prefix = qc.prefix;
    const int Hq = qc.Hq, Hkv = qc.Hkv, D = qc.D, half = D / 2;
    const int qkv_dim = (Hq + 2 * Hkv) * D;
    std::vector<uint16_t> hqkv(M * qkv_dim), hcos(M * half), hsin(M * half);
    std::vector<uint16_t> hk_full(L_kv * Hkv * D), hv_full(L_kv * Hkv * D);
    for (size_t i = 0; i < hqkv.size(); ++i) hqkv[i] = f32_to_bf16(0.25f * std::sin(0.011f * (i % 4096)));
    for (int m = 0; m < M; ++m) {
      for (int d = 0; d < half; ++d) {
        const float ang = 0.03f * (m + 1) * (d + 1) / static_cast<float>(half);
        hcos[m * half + d] = f32_to_bf16(std::cos(ang));
        hsin[m * half + d] = f32_to_bf16(std::sin(ang));
      }
    }
    for (size_t i = 0; i < hk_full.size(); ++i) {
      hk_full[i] = f32_to_bf16(0.2f * std::cos(0.013f * (i % 4096)));
      hv_full[i] = f32_to_bf16(0.2f * std::sin(0.017f * (i % 4096)));
    }
    // Extract [prefix, ...] slice for read-only prefix cache test
    std::vector<uint16_t> hk_ro(prefix * Hkv * D), hv_ro(prefix * Hkv * D);
    if (qc.layout_bhsd) {
      for (int h = 0; h < Hkv; ++h) {
        std::memcpy(hk_ro.data() + h * prefix * D, hk_full.data() + h * L_kv * D, prefix * D * 2);
        std::memcpy(hv_ro.data() + h * prefix * D, hv_full.data() + h * L_kv * D, prefix * D * 2);
      }
    } else {
      std::memcpy(hk_ro.data(), hk_full.data(), prefix * Hkv * D * 2);
      std::memcpy(hv_ro.data(), hv_full.data(), prefix * Hkv * D * 2);
    }

    void *dqkv = nullptr, *dcos = nullptr, *dsin = nullptr;
    void *dq_ref = nullptr, *dk_ref = nullptr, *dv_ref = nullptr, *do_ref = nullptr;
    void *dk_ro = nullptr, *dv_ro = nullptr, *do_ro1 = nullptr, *do_ro2 = nullptr;
    EXPECT_EQ(cudaMalloc(&dqkv, hqkv.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dcos, hcos.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dsin, hsin.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dq_ref, M * Hq * D * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dk_ref, hk_full.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dv_ref, hv_full.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do_ref, M * Hq * D * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dk_ro, hk_ro.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dv_ro, hv_ro.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do_ro1, M * Hq * D * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&do_ro2, M * Hq * D * 2), cudaSuccess);

    EXPECT_EQ(cudaMemcpy(dqkv, hqkv.data(), hqkv.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dcos, hcos.data(), hcos.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dsin, hsin.data(), hsin.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dk_ref, hk_full.data(), hk_full.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dv_ref, hv_full.data(), hv_full.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dk_ro, hk_ro.data(), hk_ro.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dv_ro, hv_ro.data(), hv_ro.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserKernelShapeMetaC rm{};
    laser_kernel_shape_meta_init(&rm);
    rm.batch = B; rm.seq_len = M; rm.q_tokens = M;
    rm.q_heads = Hq; rm.kv_heads = Hkv; rm.head_dim = D;
    rm.layout_bhsd = qc.layout_bhsd; rm.kv_seq_offset = prefix; rm.kv_seq_stride = L_kv;
    rm.has_qk_norm = 0; rm.use_pdl = 1;
    uint64_t rins[3] = {reinterpret_cast<uint64_t>(dqkv), reinterpret_cast<uint64_t>(dcos), reinterpret_cast<uint64_t>(dsin)};
    uint64_t routs[3] = {reinterpret_cast<uint64_t>(dq_ref), reinterpret_cast<uint64_t>(dk_ref), reinterpret_cast<uint64_t>(dv_ref)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_fused_qkv_rope_split_sm120", rins, 3, routs, 3, &rm, 0), 0);

    const float sc = 1.0f / std::sqrt(static_cast<float>(D));
    LaserKernelShapeMetaC am{};
    laser_kernel_shape_meta_init(&am);
    am.batch = B; am.q_tokens = M; am.kv_tokens = L_kv; am.kv_stride = L_kv;
    am.q_heads = Hq; am.kv_heads = Hkv; am.head_dim = D;
    am.causal = qc.causal; am.layout_bhsd = qc.layout_bhsd; am.scale = sc;
    am.precision_mode = LASER_PRECISION_BF16; am.use_pdl = 1;
    uint64_t ains[3] = {reinterpret_cast<uint64_t>(dq_ref), reinterpret_cast<uint64_t>(dk_ref), reinterpret_cast<uint64_t>(dv_ref)};
    uint64_t aouts[1] = {reinterpret_cast<uint64_t>(do_ref)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_splitkv_attn_sm120", ains, 3, aouts, 1, &am, 0), 0);

    // op_kind=3: separate cos/sin rotate_half + read-only [prefix] cache (kv_stride=prefix)
    am.op_kind = 3; am.bcast_mode = 1; am.kv_seq_offset = prefix; am.kv_stride = prefix;
    uint64_t ro_ins[5] = {reinterpret_cast<uint64_t>(dqkv), reinterpret_cast<uint64_t>(dcos), reinterpret_cast<uint64_t>(dsin), reinterpret_cast<uint64_t>(dk_ro), reinterpret_cast<uint64_t>(dv_ro)};
    uint64_t ro_outs1[1] = {reinterpret_cast<uint64_t>(do_ro1)};
    uint64_t ro_outs2[1] = {reinterpret_cast<uint64_t>(do_ro2)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_splitkv_attn_sm120", ro_ins, 5, ro_outs1, 1, &am, 0), 0);
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_curated_splitkv_attn_sm120", ro_ins, 5, ro_outs2, 1, &am, 0), 0);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<uint16_t> ho_ref(M * Hq * D), ho1(M * Hq * D), ho2(M * Hq * D);
    std::vector<uint16_t> hk_after(hk_ro.size()), hv_after(hv_ro.size());
    EXPECT_EQ(cudaMemcpy(ho_ref.data(), do_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho1.data(), do_ro1, ho1.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(ho2.data(), do_ro2, ho2.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(hk_after.data(), dk_ro, hk_ro.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(hv_after.data(), dv_ro, hv_ro.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::memcmp(ho1.data(), ho2.data(), ho1.size() * 2) == 0);
    EXPECT_TRUE(std::memcmp(hk_ro.data(), hk_after.data(), hk_ro.size() * 2) == 0);
    EXPECT_TRUE(std::memcmp(hv_ro.data(), hv_after.data(), hv_ro.size() * 2) == 0);
    std::vector<float> fref(M * Hq * D), fgot(M * Hq * D);
    for (size_t i = 0; i < fref.size(); ++i) {
      fref[i] = bf16_to_f32(ho_ref[i]);
      fgot[i] = bf16_to_f32(ho1[i]);
    }
    int nans = 0;
    double cos = compute_cos_and_check_nans(fref, fgot, &nans);
    std::printf("  splitkv op_kind=3 (M=%d, L=%d, pre=%d, D=%d, causal=%d, bhsd=%d) cos=%.6f\n",
                M, L_kv, prefix, D, qc.causal, qc.layout_bhsd, cos);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos >= 0.9995);

    cudaFree(dqkv); cudaFree(dcos); cudaFree(dsin);
    cudaFree(dq_ref); cudaFree(dk_ref); cudaFree(dv_ref); cudaFree(do_ref);
    cudaFree(dk_ro); cudaFree(dv_ro); cudaFree(do_ro1); cudaFree(do_ro2);
  }

  // 2) bf16_smallm_glu_cluster_kernel S=3,5,6,7 (K=1536,2560,3072,3584)
  for (const int64_t K : {int64_t(1536), int64_t(2560), int64_t(3072), int64_t(3584)}) {
    const int64_t M = 16, H = 512, N = 2 * H;
    std::vector<uint16_t> ha(M * K), hw(N * K);
    for (size_t i = 0; i < ha.size(); ++i) ha[i] = f32_to_bf16(0.25f * std::sin(0.013f * i));
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = f32_to_bf16(0.25f * std::cos(0.019f * (i % 4096)));
    std::vector<float> href(M * 64, 0.0f);
    for (int64_t m = 0; m < M; ++m) {
      for (int64_t h = 0; h < 64; ++h) {
        double g = 0.0, u = 0.0;
        for (int64_t k = 0; k < K; ++k) {
          float a = bf16_to_f32(ha[m * K + k]);
          g += static_cast<double>(a) * bf16_to_f32(hw[h * K + k]);
          u += static_cast<double>(a) * bf16_to_f32(hw[(H + h) * K + k]);
        }
        float gf = static_cast<float>(g), uf = static_cast<float>(u);
        href[m * 64 + h] = (gf / (1.0f + std::exp(-gf))) * uf;
      }
    }
    void *da = nullptr, *dw = nullptr, *dout = nullptr;
    EXPECT_EQ(cudaMalloc(&da, ha.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dw, hw.size() * 2), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout, M * H * 2), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);

    LaserSkinnyFusedEpilogueC fdesc{};
    fdesc.precision_mode = LASER_PRECISION_BF16;
    fdesc.epilogue = LASER_EPILOGUE_SWIGLU;
    fdesc.alpha = 1.0f;
    fdesc.out = dout;
    EXPECT_EQ(laser_curated_skinny_fused_sm120(da, dw, nullptr, nullptr, M, N, K, &fdesc, 1, 0), 0);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> ho(M * H);
    EXPECT_EQ(cudaMemcpy(ho.data(), dout, ho.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    std::vector<float> fout(M * 64);
    for (int64_t m = 0; m < M; ++m)
      for (int64_t h = 0; h < 64; ++h) fout[m * 64 + h] = bf16_to_f32(ho[m * H + h]);
    int nans = 0;
    double cos = compute_cos_and_check_nans(href, fout, &nans);
    std::printf("  bf16_smallm_glu K=%lld (S=%lld) cos=%.6f\n", (long long)K, (long long)(K / 512), cos);
    EXPECT_EQ(nans, 0);
    EXPECT_TRUE(cos >= 0.9999);
    cudaFree(da); cudaFree(dw); cudaFree(dout);
  }
  std::printf("  splitkv op_kind=3 + smallm S=3,5,6,7 GLU PASSED\n");
}

void test_cuda_broadcast_column() {
  constexpr int M = 11, K = 72;
  std::vector<uint16_t> col(M), output(M * K);
  for (int i = 0; i < M; ++i) col[i] = f32_to_bf16(i * 0.125f - 0.5f);
  void *in = nullptr, *out = nullptr;
  EXPECT_EQ(cudaMalloc(&in, M * 2), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&out, M * K * 2), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(in, col.data(), M * 2, cudaMemcpyHostToDevice), cudaSuccess);
  LaserKernelShapeMetaC meta{};
  laser_kernel_shape_meta_init(&meta);
  meta.M = M; meta.K = K;
  meta.op_kind = laser_hal::LASER_ELEM_CAST;
  meta.bcast_mode = 5;
  meta.dtype_in = meta.dtype_out = LASER_DTYPE_BF16;
  uint64_t ins[] = {reinterpret_cast<uint64_t>(in)};
  uint64_t outs[] = {reinterpret_cast<uint64_t>(out)};
  EXPECT_EQ(laser_hal_dispatch_sm120("laser_elem_generic_sm120", ins, 1, outs, 1, &meta, 0), LASER_STATUS_OK);
  EXPECT_EQ(cudaMemcpy(output.data(), out, output.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
  for (int i = 0; i < M * K; ++i) EXPECT_EQ(output[i], col[i / K]);
  cudaFree(in); cudaFree(out);
}

void test_cuda_chunk_workspace_reuse() {
  // The full batch requires more than 64 MiB. Test unequal Q/K and V heads,
  // non-aligned sequence lengths, both gate types and non-null state tensors.
  constexpr int B = 7, S = 355, Hk = 4, Hv = 12, D = 128;
  constexpr size_t qStride = S * Hk * D, vStride = S * Hv * D;
  constexpr size_t gateStride = S * Hv, stateStride = Hv * D * D;
  auto alloc = [](size_t bytes) {
    void* ptr = nullptr;
    EXPECT_EQ(cudaMalloc(&ptr, bytes), cudaSuccess);
    return ptr;
  };
  auto data = [&](size_t count, int seed) {
    std::vector<uint16_t> host(count);
    for (size_t i = 0; i < count; ++i) {
      host[i] = f32_to_bf16((static_cast<int>((seed * i + i / 157) % 251) - 125) / 512.f);
    }
    auto* p = static_cast<uint16_t*>(alloc(count * 2));
    EXPECT_EQ(cudaMemcpy(p, host.data(), count * 2, cudaMemcpyHostToDevice), cudaSuccess);
    return p;
  };
  auto* q = data(B * qStride, 11);
  auto* k = data(B * qStride, 73);
  auto* v = data(B * vStride, 67);
  auto* o = static_cast<uint16_t*>(alloc(B * vStride * 2));
  auto* h0 = static_cast<float*>(alloc(B * stateStride * 4));
  auto* ht = static_cast<float*>(alloc(B * stateStride * 4));
  std::vector<float> state(B * stateStride);
  for (size_t i = 0; i < state.size(); ++i) state[i] = ((i * 13) % 17) / 128.f;
  EXPECT_EQ(cudaMemcpy(h0, state.data(), state.size() * 4, cudaMemcpyHostToDevice), cudaSuccess);
  for (int bf : {0, 1}) {
    auto gates = [&](int seed) {
      std::vector<float> values(B * gateStride);
      std::vector<uint16_t> packed(B * gateStride);
      for (size_t i = 0; i < values.size(); ++i) {
        values[i] = -static_cast<float>((seed * i) % 53) / 512.f;
        packed[i] = f32_to_bf16(values[i]);
      }
      const size_t size = values.size() * (bf ? 2 : 4);
      auto* ptr = static_cast<uint8_t*>(alloc(size));
      const void* host = bf ? static_cast<void*>(packed.data()) : static_cast<void*>(values.data());
      EXPECT_EQ(cudaMemcpy(ptr, host, size, cudaMemcpyHostToDevice), cudaSuccess);
      return ptr;
    };
    auto* g = gates(19);
    auto* beta = gates(31);
    auto run = [&](int first, int count, int pdl) {
      const size_t off = first * gateStride * (bf ? 2 : 4);
      EXPECT_EQ(laser_curated_gdn_chunk32_sm120(
          q + first * qStride, k + first * qStride, v + first * vStride,
          g + off, beta + off, h0 + first * stateStride, o + first * vStride,
          ht + first * stateStride, count, S, Hk, Hv, D, D, 0.f, 1, 1, 1, 1,
          bf, pdl, nullptr), 0);
    };
    for (int i = 0; i < B; ++i) run(i, 1, 0);
    std::vector<uint16_t> ref(B * vStride), got(ref.size());
    std::vector<float> refState(B * stateStride);
    EXPECT_EQ(cudaMemcpy(ref.data(), o, ref.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(refState.data(), ht, state.size() * 4, cudaMemcpyDeviceToHost), cudaSuccess);
    for (int pdl : {0, 1}) {
      EXPECT_EQ(cudaMemset(o, 0xff, got.size() * 2), cudaSuccess);
      EXPECT_EQ(cudaMemset(ht, 0xff, state.size() * 4), cudaSuccess);
      run(0, B, pdl);
      EXPECT_EQ(cudaMemcpy(got.data(), o, got.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(state.data(), ht, state.size() * 4, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_TRUE(ref == got);
      EXPECT_TRUE(std::memcmp(refState.data(), state.data(), state.size() * 4) == 0);
      EXPECT_TRUE(std::all_of(state.begin(), state.end(), [](float f) { return std::isfinite(f); }));
    }
    cudaFree(g); cudaFree(beta);
  }
  cudaFree(q); cudaFree(k); cudaFree(v); cudaFree(o); cudaFree(h0); cudaFree(ht);
}

void test_cuda_compensated_bf16() {
  // A partial final query tile, a partial output fragment, and multiple heads.
  constexpr int B = 2, H = 3, S = 19;
  auto upload = [](const void* data, size_t bytes) {
    void* p = nullptr;
    EXPECT_EQ(cudaMalloc(&p, bytes), cudaSuccess);
    if (data) EXPECT_EQ(cudaMemcpy(p, data, bytes, cudaMemcpyHostToDevice), cudaSuccess);
    return p;
  };
  for (int D : {48, 64, 80}) {
    const int Sp = (S + 15) & ~15;
    const int count = B * H * S * D, half = D / 2;
    std::vector<float> qkv(count * 3), ref(count);
    std::vector<uint16_t> cos(S * half), sin(S * half), hi(count), lo(count);
    for (int i = 0; i < count * 3; ++i)
      qkv[i] = 0.7f * std::sin(0.193f * i) + 0.31f * std::cos(0.0022f * i);
    for (int i = 0; i < S * half; ++i) {
      cos[i] = f32_to_bf16(std::cos(0.017f * i));
      sin[i] = f32_to_bf16(std::sin(0.017f * i));
    }
    const float scale = 1.f / std::sqrt(static_cast<float>(D));
    for (int b = 0; b < B; ++b) for (int h = 0; h < H; ++h) {
      auto rotated = [&](int s, int branch, int d) {
        const int f = d % half, base = (((b * S + s) * 3 + branch) * H + h) * D + f;
        const float c = bf16_to_f32(cos[s * half + f]), r = bf16_to_f32(sin[s * half + f]);
        return d < half ? qkv[base] * c - qkv[base + half] * r
                        : qkv[base + half] * c + qkv[base] * r;
      };
      for (int s = 0; s < S; ++s) {
        double scores[S] = {}, z = 0;
        for (int t = 0; t < S; ++t) {
          for (int d = 0; d < D; ++d) scores[t] += rotated(s, 0, d) * rotated(t, 1, d);
          scores[t] = std::exp(scores[t] * scale);
          z += scores[t];
        }
        for (int d = 0; d < D; ++d) {
          double v = 0;
          for (int t = 0; t < S; ++t)
            v += scores[t] * qkv[(((b * S + t) * 3 + 2) * H + h) * D + d];
          ref[((b * S + s) * H + h) * D + d] = static_cast<float>(v / z);
        }
      }
    }
    auto* x = upload(qkv.data(), qkv.size() * 4);
    auto* c = upload(cos.data(), cos.size() * 2);
    auto* u = upload(sin.data(), sin.size() * 2);
    auto* pack = upload(nullptr, 6 * B * H * Sp * D * 2);
    auto* a = upload(nullptr, count * 2);
    auto* l = upload(nullptr, count * 2);
    laser_hal::KernelShapeMeta m{};
    m.batch = B; m.q_heads = m.kv_heads = H; m.q_tokens = m.kv_tokens = S;
    m.head_dim = D; m.scale = scale; m.layout_bhsd = 0;
    std::vector<uint16_t> hi0, lo0;
    for (int pdl : {0, 1}) {
      m.use_pdl = pdl;
      EXPECT_EQ(laser_hal::launch_pair_rope(m, x, c, u, pack, nullptr), cudaSuccess);
      EXPECT_EQ(laser_hal::launch_pair_attention(m, pack, a, l, nullptr), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(hi.data(), a, count * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      EXPECT_EQ(cudaMemcpy(lo.data(), l, count * 2, cudaMemcpyDeviceToHost), cudaSuccess);
      float worst = 0;
      for (int i = 0; i < count; ++i) {
        const float delta = std::abs(bf16_to_f32(hi[i]) + bf16_to_f32(lo[i]) - ref[i]);
        if (!std::isfinite(delta)) { worst = INFINITY; break; }
        worst = std::max(worst, delta);
      }
      std::printf("  Compensated BF16 attention D=%d PDL=%d max error %.8g\n", D, pdl, worst);
      EXPECT_TRUE(worst < 0.00015f);
      if (pdl) { EXPECT_TRUE(hi == hi0); EXPECT_TRUE(lo == lo0); }
      else { hi0 = hi; lo0 = lo; }
    }
    cudaFree(x); cudaFree(c); cudaFree(u); cudaFree(pack); cudaFree(a); cudaFree(l);
  }
  constexpr int M = 13, K = 192, N = 96;
  std::vector<float> x(M * K), residual(M * K), sum(M * K), got(M * N);
  std::vector<uint16_t> gamma(K), beta(K), weight(N * K), bias(N), hi(M * N), lo(M * N);
  for (int i = 0; i < M * K; ++i) {
    x[i] = std::sin(0.011f * i); residual[i] = 0.18f * std::cos(i * 0.14f);
  }
  for (int i = 0; i < K; ++i) {
    gamma[i] = f32_to_bf16(0.81f + 0.08f * std::cos(0.54f * i));
    beta[i] = f32_to_bf16(0.11f * std::cos(0.37f * i));
  }
  for (int i = 0; i < N * K; ++i) weight[i] = f32_to_bf16(0.039f * std::sin(0.231f * i));
  for (int j = 0; j < N; ++j) bias[j] = f32_to_bf16(0.12f * std::cos(0.4f * j));
  auto* dx = upload(x.data(), x.size() * 4); auto* dr = upload(residual.data(), x.size() * 4);
  auto* dg = upload(gamma.data(), K * 2); auto* db = upload(beta.data(), K * 2);
  auto* da = upload(nullptr, x.size() * 2); auto* dl = upload(nullptr, x.size() * 2);
  auto* ds = upload(nullptr, x.size() * 4); auto* dw = upload(weight.data(), weight.size() * 2);
  auto* dbias = upload(bias.data(), N * 2); auto* dy = upload(nullptr, got.size() * 4);
  laser_hal::KernelShapeMeta meta{};
  meta.M = M; meta.N = N; meta.K = K; meta.has_residual = 1; meta.has_bias = 1; meta.eps = 1.e-5f;
  EXPECT_EQ(laser_hal::launch_pair_norm(meta, dx, dr, dg, db, da, dl, ds, nullptr), cudaSuccess);
  EXPECT_EQ(laser_hal::launch_pair_gemm(meta, da, dl, dw, dbias, dy, nullptr), cudaSuccess);
  EXPECT_EQ(laser_hal::launch_pair_gelu(meta, dy, da, dl, nullptr), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(sum.data(), ds, sum.size() * 4, cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(hi.data(), da, hi.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(lo.data(), dl, lo.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
  float worst = 0;
  for (int m = 0; m < M; ++m) {
    double mean = 0, var = 0;
    for (int k = 0; k < K; ++k) {
      int i = m * K + k;
      EXPECT_EQ(sum[i], x[i] + residual[i]);
      mean += sum[i] / double(K);
    }
    for (int k = 0; k < K; ++k) var += std::pow(sum[m * K + k] - mean, 2.) / K;
    for (int n = 0; n < N; ++n) {
      double v = bf16_to_f32(bias[n]);
      for (int k = 0; k < K; ++k) {
        double h = (sum[m * K + k] - mean) / std::sqrt(var + meta.eps);
        v += (h * bf16_to_f32(gamma[k]) + bf16_to_f32(beta[k])) * bf16_to_f32(weight[n * K + k]);
      }
      const int i = m * N + n;
      const float y = 0.5 * v * (1. + std::tanh(0.7978845608 * (v + 0.044715 * v * v * v)));
      const float gelu = bf16_to_f32(hi[i]) + bf16_to_f32(lo[i]);
      if (!std::isfinite(got[i]) || !std::isfinite(gelu)) worst = INFINITY;
      worst = std::max(worst, std::max(std::abs(gelu - y), std::abs(got[i] - float(v))));
    }
  }
  std::printf("  Compensated BF16 projection + GELU max error %.8g\n", worst);
  EXPECT_TRUE(worst < 0.0001f);
  for (void* p : {dx, dr, dg, db, da, dl, ds, dw, dbias, dy}) cudaFree(p);
}

void test_cuda_weight_scale_search() {
  constexpr int M = 19, K = 256;
  const int blocks = M * K / 16;
  std::vector<uint16_t> src(M * K);
  for (int i = 0; i < M * K; ++i) {
    const float amplitude = std::ldexp(1.f, (i / 16) % 9 - 10);
    src[i] = f32_to_bf16(amplitude * std::sin(0.191f * i) * (i % 37 == 0 ? 3.5f : 1.f));
  }
  void *x = nullptr, *q = nullptr, *s = nullptr;
  EXPECT_EQ(cudaMalloc(&x, M * K * 2), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&q, M * K / 2), cudaSuccess);
  EXPECT_EQ(cudaMalloc(&s, blocks), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(x, src.data(), src.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
  std::vector<uint8_t> bytes(M * K / 2), scales(blocks);
  std::vector<double> base(blocks);
  int wins = 0;
  for (int search : {0, 1}) {
    LaserKernelShapeMetaC meta{};
    laser_kernel_shape_meta_init(&meta);
    meta.M = M; meta.N = 0; meta.K = K;
    meta.op_kind = search; meta.sf_layout = LASER_SF_LINEAR; meta.global_scale = 0.0625f;
    uint64_t ins[] = {reinterpret_cast<uint64_t>(x)};
    uint64_t outs[] = {reinterpret_cast<uint64_t>(q), reinterpret_cast<uint64_t>(s)};
    EXPECT_EQ(laser_hal_dispatch_sm120("laser_nvfp4_epilogue_gemm_sm120", ins, 1, outs, 2, &meta, 0), LASER_STATUS_OK);
    EXPECT_EQ(cudaMemcpy(bytes.data(), q, bytes.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(scales.data(), s, scales.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    for (int g = 0; g < blocks; ++g) {
      int e = scales[g] >> 3, m = scales[g] & 7;
      float scale = meta.global_scale * (e == 0 ? m / 512.f : std::ldexp(1.f + m / 8.f, e - 7));
      double err = 0;
      for (int j = 0; j < 16; ++j) {
        int i = g * 16 + j, code = (bytes[i / 2] >> (4 * (i & 1))) & 15;
        const float table[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        double diff = bf16_to_f32(src[i]) - (code >= 8 ? -scale : scale) * table[code & 7];
        err += diff * diff;
      }
      if (search) {
        EXPECT_TRUE(err <= base[g] + 1e-9);
        if (err < base[g]) ++wins;
      } else base[g] = err;
    }
  }
  EXPECT_TRUE(wins > 0);
  cudaFree(x); cudaFree(q); cudaFree(s);
}

}  // namespace

int main(int argc, char** argv) {
  bool run_cuda = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--run-cuda") == 0) {
      run_cuda = true;
    } else if (std::strcmp(argv[i], "--help") == 0) {
      std::printf("Usage: %s [--run-cuda]\n", argv[0]);
      return 0;
    }
  }

  test_cpu_budget_and_scheduler_hooks();
  test_cpu_static_bus_wire_and_intervals();
  test_cpu_abi_defaults_and_provenance();

  if (run_cuda) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
      std::fprintf(stderr, "FAIL: --run-cuda requested but no CUDA device available\n");
      return 1;
    }
    test_cuda_broadcast_column();
    test_cuda_chunk_workspace_reuse();
    test_cuda_compensated_bf16();
    test_cuda_weight_scale_search();
    test_cuda_mirrored_ring_buffer();
    test_cuda_zero_copy_channel();
    test_cuda_static_arenas_and_hal_runtime();
    test_cuda_curated_prefill_gqa_bhsd();
    test_cuda_ring_splitkv_attn();
    test_cuda_curated_res_norm_and_patch_conv();
    test_cuda_skinny_w8a16_w4a16_pdl();
    test_cuda_m16_mma_mtiling_1_to_64();
    test_cuda_pdl_multistage_chains();
    test_cuda_shortq_d48_and_nonaligned_gemm_determinism();
    test_cuda_bf16_nobias_residual_and_fusion_hooks();
    test_cuda_perf_hotspots_correctness_and_det();
    test_cuda_action_loop_and_graph_determinism();
    test_cuda_w8a8_mxfp8_skinny_vs_cublaslt();
    test_cuda_zero_copy_ada_and_epilogue_cluster_k4096();
    test_cuda_fused_skinny_glu_and_res_norm();
    test_cuda_phase1_sota_ports();
    test_cuda_v23_nsys_hotspots();
    test_cuda_phase3_int8_b32_tile_nvfp4_and_coop();
    test_cuda_batch_a_skinny_mt_gelu_rope_glu();
    test_cuda_splitkv_op3_and_smallm_s3567_and_m40_sub();
  }

  if (g_failures > 0) {
    std::fprintf(stderr, "test_laser_hal_cpp FAILED (%d failure(s), run_cuda=%d)\n",
                 g_failures, run_cuda ? 1 : 0);
    return 1;
  }
  std::printf("test_laser_hal_cpp PASSED (run_cuda=%d)\n", run_cuda ? 1 : 0);
  return 0;
}
