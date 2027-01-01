// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAOps.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::IREE::LaserVLA {

#define GEN_PASS_DEF_STAGEFUSIONPASS
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h.inc"

namespace {

static bool isComputeDenseOp(Operation *op) {
  return isa<linalg::MatmulOp, linalg::BatchMatmulOp,
             linalg::Conv2DNchwFchwOp, IREE::LinalgExt::AttentionOp>(op);
}

static bool isHardBoundaryOp(Operation *op) {
  if (op->hasTrait<OpTrait::IsTerminator>()) {
    return true;
  }
  if (op->getNumRegions() > 0 &&
      !isa<linalg::LinalgOp, IREE::LinalgExt::AttentionOp>(op)) {
    return true;
  }
  if (op->hasAttr("laser.state_layout") || op->hasAttr("laser.constant_folded")) {
    return true;
  }
  if (isa<IREE::Util::GlobalLoadOp, IREE::Util::GlobalStoreOp,
          arith::ConstantOp, tensor::EmptyOp, linalg::FillOp>(op)) {
    return true;
  }
  StringRef name = op->getName().getStringRef();
  if (name.starts_with("hal.") || name.starts_with("laser_state.") ||
      name.starts_with("laser_hal.") || name.starts_with("laser_sched.") ||
      name.starts_with("util.") || name.starts_with("cf.")) {
    return true;
  }
  if (auto role = op->getAttrOfType<StringAttr>("laser.op_role")) {
    if (role.getValue() == "ImagePack" || role.getValue() == "LinearRecurrence") {
      return true;
    }
  }
  return false;
}

static bool satisfiesFusionPreconditions(Operation *op) {
  if (isHardBoundaryOp(op)) {
    return false;
  }
  if (!mlir::isMemoryEffectFree(op)) {
    return false;
  }
  if (op->getNumResults() == 0) {
    return false;
  }
  for (Type t : op->getResultTypes()) {
    if (!isa<RankedTensorType>(t)) {
      return false;
    }
  }
  return true;
}

static LaneKind getOpLane(Operation *op) {
  if (auto laneAttr = op->getAttrOfType<Sched::LaneKindAttr>("laser.lane")) {
    return laneAttr.getValue();
  }
  return LaneKind::Compute;
}

static int32_t getOpStep(Operation *op) {
  if (auto ep = op->getAttrOfType<Sched::LogicalEpochAttr>("laser.epoch")) {
    return ep.getStep();
  }
  return -1;
}

struct StageFusionPass : public impl::StageFusionPassBase<StageFusionPass> {
  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    if (moduleOp->hasAttr("iree.consteval")) return;
    MLIRContext *ctx = &getContext();
    OpBuilder builder(ctx);

    int64_t stagesCreated = 0;
    int64_t escapedValuesPromoted = 0;

    moduleOp.walk([&](Operation *fnOp) {
      if (!isa<func::FuncOp, IREE::Util::FuncOp>(fnOp)) {
        return;
      }
      for (Region &reg : fnOp->getRegions()) {
        for (Block &block : reg) {
          SmallVector<Operation *> ops;
          for (Operation &op : block) {
            ops.push_back(&op);
          }

          size_t idx = 0;
          int64_t origCounter = 0;
          while (idx < ops.size()) {
            Operation *first = ops[idx];
            if (!satisfiesFusionPreconditions(first)) {
              idx++;
              continue;
            }

            LaneKind stageLane = getOpLane(first);
            int32_t stageStep = getOpStep(first);
            int denseCount = isComputeDenseOp(first) ? 1 : 0;

            SmallVector<Operation *> group;
            group.push_back(first);
            size_t end = idx + 1;
            while (end < ops.size()) {
              Operation *cand = ops[end];
              if (!satisfiesFusionPreconditions(cand)) {
                break;
              }
              if (getOpLane(cand) != stageLane || getOpStep(cand) != stageStep) {
                break;
              }
              int nextDense = denseCount + (isComputeDenseOp(cand) ? 1 : 0);
              if (nextDense > 1) {
                break;
              }
              denseCount = nextDense;
              group.push_back(cand);
              end++;
            }

            // Only materialize StageRegionOp when group has a compute-dense op
            // or >= 2 fusible ops.
            if (denseCount == 0 && group.size() < 2) {
              idx = end;
              continue;
            }

            llvm::SmallPtrSet<Operation *, 16> groupSet(group.begin(),
                                                        group.end());
            SmallVector<Value> yieldValues;
            SmallVector<Type> resultTypes;
            SmallVector<std::pair<Value, size_t>> escapedToIdx;

            for (Operation *gOp : group) {
              for (Value res : gOp->getResults()) {
                bool hasExternalUse = false;
                for (Operation *user : res.getUsers()) {
                  if (!groupSet.contains(user)) {
                    hasExternalUse = true;
                    break;
                  }
                }
                if (hasExternalUse) {
                  escapedToIdx.push_back({res, yieldValues.size()});
                  yieldValues.push_back(res);
                  resultTypes.push_back(res.getType());
                }
              }
            }

            if (escapedToIdx.size() > 1) {
              escapedValuesPromoted +=
                  static_cast<int64_t>(escapedToIdx.size() - 1);
            }

            std::string stageId = "stage_" + std::to_string(stagesCreated++);
            SmallVector<Attribute> origOpIdAttrs;
            auto laneAttr = Sched::LaneKindAttr::get(ctx, stageLane);
            for (Operation *gOp : group) {
              std::string origId = "orig_" + std::to_string(origCounter++);
              gOp->setAttr("laser.orig_op_id", builder.getStringAttr(origId));
              gOp->setAttr("laser.fused_stage_id",
                           builder.getStringAttr(stageId));
              gOp->setAttr("laser.lane", laneAttr);
              origOpIdAttrs.push_back(builder.getStringAttr(origId));
            }

            builder.setInsertionPoint(group.front());
            auto epochAttr =
                group.front()->getAttrOfType<Sched::LogicalEpochAttr>(
                    "laser.epoch");
            auto stageOp = Sched::StageRegionOp::create(
                builder, group.front()->getLoc(), resultTypes,
                builder.getStringAttr(stageId),
                laneAttr, epochAttr,
                builder.getArrayAttr(origOpIdAttrs),
                /*candidates=*/nullptr, /*selected_candidate=*/nullptr,
                /*resource_slice=*/nullptr);

            // The quantization analysis sees flat linalg SSA before fusion.
            // Preserve the primary operation's domain on its enclosing stage.
            for (Operation *inner : group) {
              if (!isa<linalg::MatmulOp, linalg::BatchMatmulOp,
                       IREE::LinalgExt::AttentionOp>(inner) &&
                  !isBatchedContractionGenericOp(inner)) continue;
              if (auto domain = inner->getAttr("laser.quant_domain"))
                stageOp->setAttr("laser.quant_domain", domain);
              break;
            }
            Block *stageBlock = &stageOp.getBody().emplaceBlock();
            for (Operation *gOp : group) {
              gOp->moveBefore(stageBlock, stageBlock->end());
            }
            builder.setInsertionPointToEnd(stageBlock);
            Sched::YieldOp::create(builder, stageOp.getLoc(), yieldValues);

            for (auto [origVal, resIdx] : escapedToIdx) {
              Value replacement = stageOp.getResult(resIdx);
              origVal.replaceUsesWithIf(replacement, [&](OpOperand &use) {
                return !stageOp->isAncestor(use.getOwner());
              });
            }
            if (escapedToIdx.size() > 1) {
              stageOp->setAttr("laser.escape_promoted_count",
                               builder.getI64IntegerAttr(escapedToIdx.size()));
            }

            idx = end;
          }
        }
      }
    });

    moduleOp->setAttr("laser.stages_formed",
                      builder.getI64IntegerAttr(stagesCreated));
    moduleOp->setAttr("laser.escape_values_promoted",
                      builder.getI64IntegerAttr(escapedValuesPromoted));
  }
};

} // namespace
} // namespace mlir::iree_compiler::IREE::LaserVLA
