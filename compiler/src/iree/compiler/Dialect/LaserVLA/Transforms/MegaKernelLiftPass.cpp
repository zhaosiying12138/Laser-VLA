// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/CostModel/BlackwellCostModel.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAOps.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::IREE::LaserVLA {

#define GEN_PASS_DEF_MEGAKERNELLIFTPASS
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h.inc"

namespace {

static int64_t getStageWorkingSet(Sched::StageRegionOp stage) {
  if (auto cand = stage.getSelectedKernelCandidate()) {
    return cand->getWSetBytes();
  }
  return 0;
}

static int64_t getStageRowsM(Sched::StageRegionOp stage) {
  int64_t m = -1;
  stage.walk([&](Operation *op) {
    if (m > 0) {
      return;
    }
    if (auto mm = dyn_cast<linalg::MatmulOp>(op)) {
      if (auto rt = dyn_cast<RankedTensorType>(mm.getInputs()[0].getType())) {
        if (rt.hasStaticShape() && rt.getRank() >= 2) {
          m = rt.getDimSize(0);
        }
      }
    } else if (auto bmm = dyn_cast<linalg::BatchMatmulOp>(op)) {
      if (auto rt = dyn_cast<RankedTensorType>(bmm.getInputs()[0].getType())) {
        if (rt.hasStaticShape() && rt.getRank() >= 3) {
          m = rt.getDimSize(0) * rt.getDimSize(1);
        }
      }
    }
  });
  if (m > 0) {
    return m;
  }
  if (stage.getNumResults() > 0) {
    if (auto rt = dyn_cast<RankedTensorType>(stage.getResult(0).getType())) {
      if (rt.hasStaticShape()) {
        if (rt.getRank() == 2) {
          return rt.getDimSize(0);
        }
        if (rt.getRank() >= 3) {
          return rt.getDimSize(0) * rt.getDimSize(1);
        }
      }
    }
  }
  return -1;
}

static double getStagePredictedUs(Sched::StageRegionOp stage) {
  if (auto cand = stage.getSelectedKernelCandidate()) {
    if (auto flt = cand->getEstLatencyUs()) {
      return flt.getValueAsDouble();
    }
  }
  return 0.0;
}

static bool isSmallStageEligible(Sched::StageRegionOp stage, int64_t l2Usable,
                                 int64_t &outWSet, int64_t &outM) {
  outWSet = getStageWorkingSet(stage);
  outM = getStageRowsM(stage);
  if (outWSet <= 0 || outWSet > l2Usable) {
    return false;
  }
  if (stage.getLane() == LaneKind::Action) {
    return true;
  }
  return outM > 0 && outM <= 64;
}

static bool isTrivialGlueBetweenStages(Operation *op) {
  if (isa<arith::ConstantOp, tensor::EmptyOp, linalg::FillOp,
          IREE::Util::GlobalLoadOp, tensor::CollapseShapeOp,
          tensor::ExpandShapeOp, tensor::ExtractSliceOp,
          tensor::InsertSliceOp, tensor::ConcatOp, tensor::CastOp,
          linalg::TransposeOp>(op)) {
    return true;
  }
  if (auto gen = dyn_cast<linalg::GenericOp>(op)) {
    return gen.getNumReductionLoops() == 0;
  }
  return false;
}

struct MegaKernelLiftPass
    : public impl::MegaKernelLiftPassBase<MegaKernelLiftPass> {
  using MegaKernelLiftPassBase::MegaKernelLiftPassBase;

  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    if (moduleOp->hasAttr("iree.consteval")) return;
    MLIRContext *ctx = &getContext();
    OpBuilder builder(ctx);

    GpuModel gpu = GpuModel::fromSpecStringOrPath(gpuSpec);
    int64_t l2Usable = gpu.l2UsableBytes();
    int64_t megaRegionsCreated = 0;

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
          while (idx < ops.size()) {
            auto firstStage = dyn_cast<Sched::StageRegionOp>(ops[idx]);
            int64_t wSet = 0;
            int64_t firstM = -1;
            if (!firstStage ||
                !isSmallStageEligible(firstStage, l2Usable, wSet, firstM)) {
              idx++;
              continue;
            }
            LaneKind clusterLane = firstStage.getLane();

            SmallVector<Operation *> clusterOps;
            SmallVector<Sched::StageRegionOp> stageCluster;
            clusterOps.push_back(firstStage);
            stageCluster.push_back(firstStage);
            int64_t totalWSet = wSet;
            double totalStageUs = getStagePredictedUs(firstStage);
            size_t end = idx + 1;
            size_t lastStageEnd = end;
            while (end < ops.size()) {
              if (auto nextStage = dyn_cast<Sched::StageRegionOp>(ops[end])) {
                int64_t nextW = 0;
                int64_t nextM = -1;
                if (!isSmallStageEligible(nextStage, l2Usable, nextW, nextM)) {
                  break;
                }
                if (nextStage.getLane() != clusterLane &&
                    (nextM <= 0 || nextM > 64)) {
                  break;
                }
                if (totalWSet + nextW > l2Usable) {
                  break;
                }
                totalWSet += nextW;
                totalStageUs += getStagePredictedUs(nextStage);
                clusterOps.push_back(nextStage);
                stageCluster.push_back(nextStage);
                end++;
                lastStageEnd = end;
              } else if (isTrivialGlueBetweenStages(ops[end])) {
                clusterOps.push_back(ops[end]);
                end++;
              } else {
                break;
              }
            }
            // Trim trailing glue ops after the last StageRegionOp
            while (end > lastStageEnd) {
              clusterOps.pop_back();
              end--;
            }

            if (stageCluster.size() < 2) {
              idx = end;
              continue;
            }

            llvm::SmallPtrSet<Operation *, 32> clusterSet(clusterOps.begin(),
                                                            clusterOps.end());

            SmallVector<Value> yieldValues;
            SmallVector<Type> resultTypes;
            SmallVector<std::pair<Value, size_t>> escaped;
            for (Operation *cOp : clusterOps) {
              for (Value res : cOp->getResults()) {
                bool external = false;
                for (Operation *u : res.getUsers()) {
                  if (!clusterSet.contains(u)) {
                    external = true;
                    break;
                  }
                }
                if (external) {
                  escaped.push_back({res, yieldValues.size()});
                  yieldValues.push_back(res);
                  resultTypes.push_back(res.getType());
                }
              }
            }

            std::string regId =
                "megakernel_" + std::to_string(megaRegionsCreated++);
            builder.setInsertionPoint(firstStage);
            auto megaOp = Sched::MegaKernelRegionOp::create(
                builder, firstStage->getLoc(), resultTypes,
                builder.getStringAttr(regId),
                builder.getI64IntegerAttr(totalWSet),
                builder.getI32IntegerAttr(
                    static_cast<int32_t>(stageCluster.size())),
                builder.getI32IntegerAttr(4),
                builder.getBoolAttr(true),
                firstStage.getEpochAttr(),
                /*candidates=*/nullptr, /*selected_candidate=*/nullptr);
            megaOp->setAttr(
                "laser.selected_kernel_id",
                builder.getStringAttr("laser_action_megakernel_pdl_sm120"));
            if (totalStageUs > 0.0) {
              megaOp->setAttr("laser.stages_predicted_us",
                              builder.getF64FloatAttr(totalStageUs));
            }

            Block *megaBlock = &megaOp.getBody().emplaceBlock();
            for (Operation *cOp : clusterOps) {
              cOp->moveBefore(megaBlock, megaBlock->end());
            }
            builder.setInsertionPointToEnd(megaBlock);
            Sched::YieldOp::create(builder, megaOp.getLoc(), yieldValues);

            for (auto [origVal, rIdx] : escaped) {
              Value rep = megaOp.getResult(rIdx);
              origVal.replaceUsesWithIf(rep, [&](OpOperand &use) {
                return !megaOp->isAncestor(use.getOwner());
              });
            }
            idx = end;
          }
        }
      }
    });

    moduleOp->setAttr("laser.megakernels_lifted",
                      builder.getI64IntegerAttr(megaRegionsCreated));
  }
};

} // namespace
} // namespace mlir::iree_compiler::IREE::LaserVLA
