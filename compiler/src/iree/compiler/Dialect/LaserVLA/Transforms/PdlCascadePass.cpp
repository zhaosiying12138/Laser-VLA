// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/CostModel/BlackwellCostModel.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAOps.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

#include <algorithm>
#include <cstdint>

namespace mlir::iree_compiler::IREE::LaserVLA {

#define GEN_PASS_DEF_PDLCASCADEPASS
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h.inc"

namespace {

static int64_t estimateOpCtas(Operation *op) {
  if (auto customOp = dyn_cast<HAL::CustomDispatchOp>(op)) {
    ArrayRef<int32_t> grid = customOp.getGridXyz();
    if (!grid.empty()) {
      int64_t total = 1;
      for (int32_t g : grid) {
        total *= std::max<int64_t>(1, g);
      }
      return total;
    }
    if (customOp.getNumResults() > 0) {
      if (auto rt = dyn_cast<RankedTensorType>(customOp.getResult(0).getType())) {
        if (rt.hasStaticShape() && rt.getRank() >= 2) {
          int64_t rows = rt.getDimSize(0);
          if (rt.getRank() >= 3) {
            rows *= rt.getDimSize(1);
          }
          return (rows + 31) / 32;
        }
      }
    }
    return 1;
  }

  int64_t m = -1;
  int64_t n = -1;
  int64_t tileM = 64;
  int64_t tileN = 64;
  op->walk([&](Operation *inner) {
    if (m > 0 && n > 0) {
      return;
    }
    if (auto mm = dyn_cast<linalg::MatmulOp>(inner)) {
      auto lhs = dyn_cast<RankedTensorType>(mm.getInputs()[0].getType());
      auto rhs = dyn_cast<RankedTensorType>(mm.getInputs()[1].getType());
      if (lhs && rhs && lhs.hasStaticShape() && rhs.hasStaticShape() &&
          lhs.getRank() >= 2 && rhs.getRank() >= 2) {
        m = lhs.getDimSize(0);
        n = rhs.getDimSize(1);
      }
    } else if (auto bmm = dyn_cast<linalg::BatchMatmulOp>(inner)) {
      auto lhs = dyn_cast<RankedTensorType>(bmm.getInputs()[0].getType());
      auto rhs = dyn_cast<RankedTensorType>(bmm.getInputs()[1].getType());
      if (lhs && rhs && lhs.hasStaticShape() && rhs.hasStaticShape() &&
          lhs.getRank() >= 3 && rhs.getRank() >= 3) {
        m = lhs.getDimSize(0) * lhs.getDimSize(1);
        n = rhs.getDimSize(2);
      }
    }
  });
  if (m > 0 && n > 0) {
    return ((m + tileM - 1) / tileM) * ((n + tileN - 1) / tileN);
  }
  if (op->getNumResults() > 0) {
    if (auto rt = dyn_cast<RankedTensorType>(op->getResult(0).getType())) {
      if (rt.hasStaticShape() && rt.getRank() >= 2) {
        int64_t rows = rt.getDimSize(0);
        if (rt.getRank() >= 3) {
          rows *= rt.getDimSize(1);
        }
        return (rows + 31) / 32;
      }
    }
  }
  return 1;
}

struct PdlCascadePass : public impl::PdlCascadePassBase<PdlCascadePass> {
  using PdlCascadePassBase::PdlCascadePassBase;

  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    if (moduleOp->hasAttr("iree.consteval")) return;
    MLIRContext *ctx = &getContext();
    OpBuilder builder(ctx);

    GpuModel gpu = GpuModel::fromSpecStringOrPath(gpuSpec);
    int64_t saturateCtas = 2 * std::max<int64_t>(1, gpu.sm_count);

    int64_t pdlEdges = 0;
    int64_t suppressedEdges = 0;

    moduleOp.walk([&](Block *block) {
      int64_t prevCtas = 0;
      for (Operation &op : *block) {
        if (isa<HAL::CustomDispatchOp, Sched::StageRegionOp,
                Sched::MegaKernelRegionOp>(&op)) {
          int64_t curCtas = estimateOpCtas(&op);
          // Per-edge wave-tail heuristic: suppress PDL when the predecessor
          // already saturates > 2 * sm_count CTAs.
          bool edgeEnablePdl = enablePdl && (prevCtas <= saturateCtas);
          if (enablePdl && !edgeEnablePdl) {
            suppressedEdges++;
          }
          if (auto customOp = dyn_cast<HAL::CustomDispatchOp>(&op)) {
            customOp.setEnablePdl(edgeEnablePdl);
          } else {
            op.setAttr("laser.enable_pdl", builder.getBoolAttr(edgeEnablePdl));
            // Propagate edge decision to inner ops so unwrapping retains it.
            op.walk([&](Operation *inner) {
              if (inner != &op &&
                  (inner->hasAttr("laser.selected_candidate") ||
                   isa<linalg::MatmulOp, linalg::BatchMatmulOp>(inner))) {
                inner->setAttr("laser.enable_pdl",
                               builder.getBoolAttr(edgeEnablePdl));
              }
            });
          }
          if (edgeEnablePdl) {
            pdlEdges++;
          }
          prevCtas = curCtas;
        } else if (auto cascade = dyn_cast<Sched::PdlCascadeOp>(&op)) {
          bool edgeEnablePdl = enablePdl && (prevCtas <= saturateCtas);
          cascade.setEnabled(edgeEnablePdl);
          if (edgeEnablePdl) {
            pdlEdges++;
          }
        }
      }
    });

    moduleOp->setAttr("laser.pdl_enabled", builder.getBoolAttr(enablePdl));
    moduleOp->setAttr("laser.pdl_cascade_edges",
                      builder.getI64IntegerAttr(pdlEdges));
    moduleOp->setAttr("laser.pdl_suppressed_edges",
                      builder.getI64IntegerAttr(suppressedEdges));
  }
};

} // namespace
} // namespace mlir::iree_compiler::IREE::LaserVLA
