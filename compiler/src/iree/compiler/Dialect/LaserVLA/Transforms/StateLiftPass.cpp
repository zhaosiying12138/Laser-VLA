// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAOps.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::IREE::LaserVLA {

#define GEN_PASS_DEF_STATELIFTPASS
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h.inc"

namespace {

static bool isLinearRecurrenceOp(Operation *op) {
  auto genOp = dyn_cast<linalg::GenericOp>(op);
  if (!genOp) {
    return false;
  }
  bool hasExp = false;
  genOp.getRegion().walk([&](math::ExpOp) { hasExp = true; });
  if (!hasExp) {
    return false;
  }
  // Linear recurrence state S_t typically has rank >= 4 [B, H, Dk, Dv]
  for (Value res : op->getResults()) {
    if (auto rt = dyn_cast<RankedTensorType>(res.getType())) {
      if (rt.getRank() == 4 && rt.getDimSize(2) >= 32 && rt.getDimSize(3) >= 32) {
        return true;
      }
    }
  }
  return false;
}

struct StateLiftPass : public impl::StateLiftPassBase<StateLiftPass> {
  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    if (moduleOp->hasAttr("iree.consteval")) return;
    MLIRContext *ctx = &getContext();
    OpBuilder builder(ctx);

    int64_t stateRegionsLifted = 0;

    // 1. Lift loop-carried iter_args in scf.for / scf.while /
    //    vla.iterative_solver_loop as MirroredRingBuffer state regions.
    moduleOp.walk([&](LoopLikeOpInterface loop) {
      auto regionIterArgs = loop.getRegionIterArgs();
      if (regionIterArgs.empty()) {
        return;
      }
      loop->setAttr("laser.state_layout",
                    State::RingLayoutKindAttr::get(
                        ctx, RingLayoutKind::MirroredRingBuffer));
      loop->setAttr("laser.state_hazards",
                    builder.getStrArrayAttr({"RAW", "WAR", "WAW"}));
      loop->setAttr("laser.state_window_len",
                    builder.getI64IntegerAttr(2));
      stateRegionsLifted += static_cast<int64_t>(regionIterArgs.size());
    });

    // 2. Identify linear-recurrence state matrices (e.g. gated delta rule
    //    recurrent state S_t) and mark as MultiSegmentRing / MirroredRingBuffer.
    moduleOp.walk([&](Operation *op) {
      if (isLinearRecurrenceOp(op)) {
        op->setAttr("laser.op_role",
                    builder.getStringAttr("LinearRecurrence"));
        op->setAttr("laser.state_layout",
                    State::RingLayoutKindAttr::get(
                        ctx, RingLayoutKind::MirroredRingBuffer));
        op->setAttr("laser.state_hazards",
                    builder.getStrArrayAttr({"RAW", "WAR", "WAW"}));
        stateRegionsLifted++;
      }
      if (isa<State::AllocRegionOp>(op)) {
        stateRegionsLifted++;
      }
    });

    moduleOp->setAttr("laser.state_regions_lifted",
                      builder.getI64IntegerAttr(stateRegionsLifted));
  }
};

} // namespace
} // namespace mlir::iree_compiler::IREE::LaserVLA
