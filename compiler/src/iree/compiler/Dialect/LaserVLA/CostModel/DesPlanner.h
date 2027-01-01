// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_DIALECT_LASERVLA_COSTMODEL_DESPLANNER_H_
#define IREE_COMPILER_DIALECT_LASERVLA_COSTMODEL_DESPLANNER_H_

#include "iree/compiler/Dialect/LaserVLA/CostModel/BlackwellCostModel.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "llvm/ADT/SmallVector.h"

#include <array>
#include <cstdint>
#include <string>

namespace mlir::iree_compiler::IREE::LaserVLA {

struct DesNodeSpec {
  int32_t node_id = 0;
  std::string name;
  LaneKind lane = LaneKind::Compute;
  int32_t session = 0;
  int32_t frame = 0;
  int32_t step = -1;
  int32_t loop = 0;
  double duration_us = 1.0;
  int64_t bytes = 0;
  std::string kernel_id = "iree_stock_linalg_sm120";
  llvm::SmallVector<int32_t, 4> deps;
};

struct ScheduledNodeResult {
  int32_t node_id = 0;
  std::string name;
  LaneKind lane = LaneKind::Compute;
  double t_start_us = 0.0;
  double t_ready_us = 0.0;
  double t_retire_us = 0.0;
  std::array<int32_t, 4> vector_clock{0, 0, 0, 0};
  std::string kernel_id;
};

struct BusWireRecord {
  int32_t src_node = 0;
  int32_t dst_node = 0;
  int32_t epoch_id = 0;
  std::array<int32_t, 4> vector_clock{0, 0, 0, 0};
  bool pruned = false;
};

struct ResourceSliceRecord {
  std::string resource_id;
  std::string phase = "des_simulated";
  double t_start_us = 0.0;
  double t_end_us = 0.0;
  double unit_share = 1.0;
  double bw_gbs = 0.0;
};

struct DesPlanSummary {
  int32_t chunk_c = 1;
  int32_t prefetch_lead = 1;
  bool pingpong_session = true;
  double total_makespan_us = 0.0;
  llvm::SmallVector<ScheduledNodeResult> nodes;
  llvm::SmallVector<BusWireRecord> bus_wires;
  llvm::SmallVector<ResourceSliceRecord> slices;
};

class DesPlanner {
public:
  explicit DesPlanner(const GpuModel &gpu = GpuModel()) : gpu_(gpu) {}

  /// Schedule a single logical frame with four lanes and prune redundant
  /// cross-lane dependencies using the inherited vector clocks.
  DesPlanSummary plan(llvm::ArrayRef<DesNodeSpec> nodes,
                      bool allowPingPong = true) const;

  // An already submitted schedule has no alternative prefetch order.
  DesPlanSummary planSubmitted(llvm::ArrayRef<DesNodeSpec> nodes) const {
    return simulateSingle(nodes, 1, 0, false);
  }

  static llvm::SmallVector<BusWireRecord>
  pruneRedundantWires(llvm::ArrayRef<BusWireRecord> wires,
                        llvm::ArrayRef<ScheduledNodeResult> scheduled);

private:
  DesPlanSummary simulateSingle(llvm::ArrayRef<DesNodeSpec> nodes,
                                int32_t chunkC, int32_t prefetchLead,
                                bool pingpong) const;

  GpuModel gpu_;
};

} // namespace mlir::iree_compiler::IREE::LaserVLA

#endif // IREE_COMPILER_DIALECT_LASERVLA_COSTMODEL_DESPLANNER_H_
