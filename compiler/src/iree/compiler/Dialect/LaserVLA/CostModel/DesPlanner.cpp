// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/CostModel/DesPlanner.h"

#include <algorithm>
#include <unordered_map>

namespace mlir::iree_compiler::IREE::LaserVLA {

static const char *laneResourceName(LaneKind lane) {
  switch (lane) {
  case LaneKind::IO:
    return "hal_ch_io_dma";
  case LaneKind::Decode:
    return "hal_ch_decode_nvdec";
  case LaneKind::Compute:
    return "hal_ch_compute_sm120";
  case LaneKind::Action:
    return "hal_ch_action_sm120";
  }
  return "hal_ch_compute_sm120";
}

DesPlanSummary DesPlanner::simulateSingle(llvm::ArrayRef<DesNodeSpec> nodes,
                                          int32_t chunkC, int32_t prefetchLead,
                                          bool pingpong) const {
  DesPlanSummary summary;
  summary.chunk_c = chunkC;
  summary.prefetch_lead = prefetchLead;
  summary.pingpong_session = pingpong;

  std::array<double, 4> laneFreeUs{0.0, 0.0, 0.0, 0.0};
  double smGpuFreeUs = 0.0;
  std::array<std::array<int32_t, 4>, 4> laneClock{};
  std::unordered_map<int32_t, size_t> idToIdx;
  for (size_t i = 0; i < nodes.size(); ++i) {
    idToIdx[nodes[i].node_id] = i;
  }

  summary.nodes.resize(nodes.size());
  llvm::SmallVector<BusWireRecord> rawWires;

  for (size_t i = 0; i < nodes.size(); ++i) {
    const auto &n = nodes[i];
    int laneIdx = static_cast<int>(n.lane);
    double earliest = laneFreeUs[laneIdx];
    bool isSmLane =
        (n.lane == LaneKind::Compute || n.lane == LaneKind::Action);
    if (isSmLane) {
      earliest = std::max(earliest, smGpuFreeUs);
    }
    std::array<int32_t, 4> vc = laneClock[laneIdx];

    for (int32_t depId : n.deps) {
      auto it = idToIdx.find(depId);
      if (it == idToIdx.end()) {
        continue;
      }
      const auto &depSched = summary.nodes[it->second];
      // A prefetch hint does not constitute a completion fence. The owning
      // producer must have published its result before a RAW consumer starts.
      earliest = std::max(earliest, depSched.t_ready_us);
      for (int c = 0; c < 4; ++c) {
        vc[c] = std::max(vc[c], depSched.vector_clock[c]);
      }

      if (depSched.lane != n.lane) {
        BusWireRecord w;
        w.src_node = depSched.node_id;
        w.dst_node = n.node_id;
        w.epoch_id = std::max(0, n.step);
        w.vector_clock = depSched.vector_clock;
        rawWires.push_back(w);
      }
    }

    ++vc[laneIdx];
    laneClock[laneIdx] = vc;

    double dur = std::max(0.1, n.duration_us);
    double endUs = earliest + dur;
    laneFreeUs[laneIdx] = endUs;
    if (isSmLane) {
      smGpuFreeUs = endUs;
    }

    ScheduledNodeResult res;
    res.node_id = n.node_id;
    res.name = n.name;
    res.lane = n.lane;
    res.t_start_us = earliest;
    res.t_ready_us = endUs;
    res.t_retire_us = endUs;
    res.vector_clock = vc;
    res.kernel_id = n.kernel_id;
    summary.nodes[i] = res;

    ResourceSliceRecord slice;
    slice.resource_id = laneResourceName(n.lane);
    slice.phase = "des_simulated";
    slice.t_start_us = earliest;
    slice.t_end_us = endUs;
    slice.unit_share = 1.0;
    slice.bw_gbs = dur > 0.0 ? (static_cast<double>(n.bytes) / (dur * 1e3)) : 0.0;
    summary.slices.push_back(std::move(slice));
  }

  // Update t_retire(u) = max_{r in R(u)} t_done(r)
  for (size_t i = 0; i < nodes.size(); ++i) {
    for (int32_t depId : nodes[i].deps) {
      auto it = idToIdx.find(depId);
      if (it != idToIdx.end()) {
        summary.nodes[it->second].t_retire_us = std::max(
            summary.nodes[it->second].t_retire_us, summary.nodes[i].t_ready_us);
      }
    }
  }

  summary.total_makespan_us =
      *std::max_element(laneFreeUs.begin(), laneFreeUs.end());
  summary.bus_wires = pruneRedundantWires(rawWires, summary.nodes);
  return summary;
}

llvm::SmallVector<BusWireRecord> DesPlanner::pruneRedundantWires(
    llvm::ArrayRef<BusWireRecord> wires,
    llvm::ArrayRef<ScheduledNodeResult> scheduled) {
  std::unordered_map<int32_t, std::array<int32_t, 4>> nodeVc;
  std::unordered_map<int32_t, LaneKind> nodeLane;
  for (const auto &s : scheduled) {
    nodeVc[s.node_id] = s.vector_clock;
    nodeLane[s.node_id] = s.lane;
  }

  auto laneIndex = [](LaneKind l) -> int {
    switch (l) {
      case LaneKind::IO:
        return 0;
      case LaneKind::Decode:
        return 1;
      case LaneKind::Compute:
        return 2;
      case LaneKind::Action:
        return 3;
    }
    return 2;
  };

  llvm::SmallVector<BusWireRecord> out(wires.begin(), wires.end());
  // A cross-lane wire (u -> v) is transitively dominated if another unpruned
  // wire (u' -> v') reaching the same destination lane at or before v (either
  // v' == v with u' != u, or v' strictly precedes v on the in-order stream)
  // already has vector_clock[c] >= vector_clock(u)[c] for all lanes c.
  for (size_t i = 0; i < out.size(); ++i) {
    auto dstItI = nodeLane.find(out[i].dst_node);
    auto dstVcItI = nodeVc.find(out[i].dst_node);
    if (dstItI == nodeLane.end() || dstVcItI == nodeVc.end()) {
      continue;
    }
    int dLane = laneIndex(dstItI->second);
    int32_t dClockI = dstVcItI->second[dLane];
    for (size_t j = 0; j < out.size(); ++j) {
      if (i == j || out[j].pruned) {
        continue;
      }
      auto dstItJ = nodeLane.find(out[j].dst_node);
      auto dstVcItJ = nodeVc.find(out[j].dst_node);
      if (dstItJ == nodeLane.end() || dstVcItJ == nodeVc.end()) {
        continue;
      }
      if (dstItJ->second != dstItI->second) {
        continue;
      }
      if (out[i].dst_node == out[j].dst_node) {
        if (out[i].src_node == out[j].src_node) {
          continue;
        }
      } else if (dstVcItJ->second[dLane] >= dClockI) {
        continue;
      }
      bool dominated = true;
      for (int c = 0; c < 4; ++c) {
        if (out[j].vector_clock[c] < out[i].vector_clock[c]) {
          dominated = false;
          break;
        }
      }
      if (dominated) {
        out[i].pruned = true;
        break;
      }
    }
  }
  return out;
}

DesPlanSummary DesPlanner::plan(llvm::ArrayRef<DesNodeSpec> nodes,
                                bool allowPingPong) const {
  // With one logical frame and no independent prefetch requests, all
  // chunk/lead/ping-pong combinations have exactly the same schedule.
  // Do not simulate identical traces or issue a speculative RAW credit.
  (void)allowPingPong;
  return simulateSingle(nodes, 1, 0, false);
}

} // namespace mlir::iree_compiler::IREE::LaserVLA
