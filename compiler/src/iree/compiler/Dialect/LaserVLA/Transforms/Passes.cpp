// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"

namespace mlir::iree_compiler::IREE::LaserVLA {

int64_t getUnbakedBatchScale(mlir::ModuleOp moduleOp, int64_t batchSize) {
  if (batchSize <= 1 || !moduleOp) {
    return 1;
  }
  bool hasBakedBatch = false;
  moduleOp.walk([&](Operation *op) {
    if (hasBakedBatch) return;
    if (op->getName().getStringRef() == "hal.tensor.import") {
      for (Type rt : op->getResultTypes()) {
        if (auto ty = dyn_cast<RankedTensorType>(rt)) {
          if (ty.hasStaticShape() && ty.getRank() >= 2 &&
              ty.getDimSize(0) >= batchSize &&
              (ty.getDimSize(0) % batchSize) == 0) {
            hasBakedBatch = true;
            return;
          }
        }
      }
    }
  });
  if (!hasBakedBatch) {
    for (Operation &op : moduleOp.getBody()->getOperations()) {
      if (auto fn = dyn_cast<FunctionOpInterface>(op)) {
        for (Type argTy : fn.getArgumentTypes()) {
          if (auto ty = dyn_cast<RankedTensorType>(argTy)) {
            if (ty.hasStaticShape() && ty.getRank() >= 2 &&
                ty.getDimSize(0) >= batchSize &&
                (ty.getDimSize(0) % batchSize) == 0) {
              hasBakedBatch = true;
              break;
            }
          }
        }
      }
      if (hasBakedBatch) break;
    }
  }
  return hasBakedBatch ? 1 : batchSize;
}

bool isBatchedContractionGenericOp(Operation *op, int64_t *outB, int64_t *outS,
                                   int64_t *outN, int64_t *outK,
                                   bool *outIsRank3, bool requireBf16) {
  auto gen = dyn_cast<linalg::GenericOp>(op);
  if (!gen || gen.getNumDpsInputs() != 2 || gen.getNumDpsInits() != 1) {
    return false;
  }
  auto iterTypes = gen.getIteratorTypesArray();
  auto maps = gen.getIndexingMapsArray();
  if (maps.size() != 3) {
    return false;
  }
  MLIRContext *ctx = gen.getContext();
  bool isRank3 = false;
  if (iterTypes.size() == 4 &&
      iterTypes[0] == utils::IteratorType::parallel &&
      iterTypes[1] == utils::IteratorType::parallel &&
      iterTypes[2] == utils::IteratorType::parallel &&
      iterTypes[3] == utils::IteratorType::reduction) {
    auto d0 = getAffineDimExpr(0, ctx);
    auto d1 = getAffineDimExpr(1, ctx);
    auto d2 = getAffineDimExpr(2, ctx);
    auto d3 = getAffineDimExpr(3, ctx);
    if (maps[0] != AffineMap::get(4, 0, {d0, d1, d3}, ctx) ||
        maps[1] != AffineMap::get(4, 0, {d2, d3}, ctx) ||
        maps[2] != AffineMap::get(4, 0, {d0, d1, d2}, ctx)) {
      return false;
    }
    isRank3 = true;
  } else if (iterTypes.size() == 3 &&
             iterTypes[0] == utils::IteratorType::parallel &&
             iterTypes[1] == utils::IteratorType::parallel &&
             iterTypes[2] == utils::IteratorType::reduction) {
    auto d0 = getAffineDimExpr(0, ctx);
    auto d1 = getAffineDimExpr(1, ctx);
    auto d2 = getAffineDimExpr(2, ctx);
    if (maps[0] != AffineMap::get(3, 0, {d0, d2}, ctx) ||
        maps[1] != AffineMap::get(3, 0, {d1, d2}, ctx) ||
        maps[2] != AffineMap::get(3, 0, {d0, d1}, ctx)) {
      return false;
    }
    isRank3 = false;
  } else {
    return false;
  }
  auto aTy =
      dyn_cast<RankedTensorType>(gen.getDpsInputOperand(0)->get().getType());
  auto bTy =
      dyn_cast<RankedTensorType>(gen.getDpsInputOperand(1)->get().getType());
  int64_t expectedARank = isRank3 ? 3 : 2;
  if (!aTy || !bTy || !aTy.hasStaticShape() || !bTy.hasStaticShape() ||
      aTy.getRank() != expectedARank || bTy.getRank() != 2) {
    return false;
  }
  if (requireBf16 &&
      (!aTy.getElementType().isBF16() || !bTy.getElementType().isBF16())) {
    return false;
  }
  bool hasMul = false, hasAdd = false;
  for (Operation &inner : gen.getRegion().front()) {
    if (isa<arith::MulFOp>(&inner)) {
      hasMul = true;
    } else if (isa<arith::AddFOp>(&inner)) {
      hasAdd = true;
    } else if (requireBf16 && !isa<arith::ExtFOp, linalg::YieldOp>(&inner)) {
      return false;
    }
  }
  if (!hasMul || !hasAdd) {
    return false;
  }
  if (outB) *outB = std::max<int64_t>(1, isRank3 ? aTy.getDimSize(0) : 1);
  if (outS) *outS = std::max<int64_t>(1, isRank3 ? aTy.getDimSize(1) : aTy.getDimSize(0));
  if (outK) *outK = std::max<int64_t>(1, isRank3 ? aTy.getDimSize(2) : aTy.getDimSize(1));
  if (outN) *outN = std::max<int64_t>(1, bTy.getDimSize(0));
  if (outIsRank3) *outIsRank3 = isRank3;
  return true;
}

namespace {
#define GEN_PASS_REGISTRATION
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h.inc"
} // namespace

void buildLaserVLAPreGlobalOptPipeline(OpPassManager &passManager,
                                       const LaserVLAPipelineOptions &options) {
  {
    VlaStructureLiftPassOptions opts;
    opts.batchSize = options.batchSize;
    opts.strictCompleteness = options.strictCompleteness;
    passManager.addPass(createVlaStructureLiftPass(opts));
  }
  passManager.addPass(createLaserConstantFoldPass());
}

void buildLaserVLAOptimizationPipeline(OpPassManager &passManager,
                                       const LaserVLAPipelineOptions &options) {
  {
    VlaStructureLiftPassOptions opts;
    opts.batchSize = options.batchSize;
    opts.strictCompleteness = options.strictCompleteness;
    passManager.addPass(createVlaStructureLiftPass(opts));
  }
  passManager.addPass(createLicmVlaPass());
  passManager.addPass(mlir::createCSEPass());
  {
    VlaStructureLiftPassOptions opts;
    opts.batchSize = options.batchSize;
    opts.strictCompleteness = options.strictCompleteness;
    passManager.addPass(createVlaStructureLiftPass(opts));
  }
  passManager.addPass(createStateLiftPass());
  {
    QuantDomainPassOptions opts;
    opts.quantTier = options.quantTier;
    opts.mxfp8MinM = options.mxfp8MinM;
    opts.batchSize = options.batchSize;
    passManager.addPass(createQuantDomainPass(opts));
  }
  passManager.addPass(createStageFusionPass());
  {
    KernelCandidateSearchPassOptions opts;
    opts.quantTier = options.quantTier;
    opts.mxfp8MinM = options.mxfp8MinM;
    opts.batchSize = options.batchSize;
    opts.enablePdl = options.enablePdl;
    opts.gpuSpec = options.gpuSpecPath;
    passManager.addPass(createKernelCandidateSearchPass(opts));
  }
  {
    MegaKernelLiftPassOptions opts;
    opts.gpuSpec = options.gpuSpecPath;
    passManager.addPass(createMegaKernelLiftPass(opts));
  }
  {
    OuterDesPlannerPassOptions opts;
    opts.gpuSpec = options.gpuSpecPath;
    opts.batchSize = options.batchSize;
    passManager.addPass(createOuterDesPlannerPass(opts));
  }
  {
    FormalVerifierPassOptions opts;
    opts.gpuSpec = options.gpuSpecPath;
    passManager.addPass(createFormalVerifierPass(opts));
  }
  {
    PdlCascadePassOptions opts;
    opts.enablePdl = options.enablePdl;
    opts.gpuSpec = options.gpuSpecPath;
    passManager.addPass(createPdlCascadePass(opts));
  }
  {
    LowerLaserHalPassOptions opts;
    opts.planOutPath = options.planOutPath;
    opts.quantTier = options.quantTier;
    opts.mxfp8MinM = options.mxfp8MinM;
    opts.enablePdl = options.enablePdl;
    opts.batchSize = options.batchSize;
    opts.gpuSpec = options.gpuSpecPath;
    opts.unwrapRegions = true;
    opts.forbidLlvmgpuPtx = options.forbidLlvmgpuPtx;
    opts.actionLoop = options.actionLoop;
    passManager.addPass(createLowerLaserHalPass(opts));
  }
}

void buildLaserVLAPlanningPipeline(OpPassManager &passManager,
                                   const LaserVLAPipelineOptions &options) {
  passManager.addPass(createLaserOrderFlowInitsPass());
  // Formal verification check before Stream lowering; ensures any Flow-level
  // invariants remain satisfied.
  FormalVerifierPassOptions opts;
  opts.gpuSpec = options.gpuSpecPath;
  passManager.addPass(createFormalVerifierPass(opts));
}

void buildLaserVLAPreHalPassPipeline(OpPassManager &passManager,
                                     const LaserVLAPipelineOptions &options) {
  (void)options;
  passManager.addPass(createLaserPrepareStreamCmdPass());
}

void buildLaserVLAHalPassPipeline(OpPassManager &passManager,
                                  const LaserVLAPipelineOptions &options) {
  LaserHalCmdRewritePassOptions opts;
  opts.forbidLlvmgpuPtx = options.forbidLlvmgpuPtx;
  // Forward private output buffers while allocation identities are explicit.
  passManager.addPass(createLaserHalCmdRewritePass(opts));
  LaserArenaEmplacePassOptions arena;
  arena.planOutPath = options.planOutPath;
  arena.quantTier = options.quantTier;
  arena.batchSize = options.batchSize;
  arena.enablePdl = options.enablePdl;
  arena.gpuSpec = options.gpuSpecPath;
  passManager.addPass(createLaserArenaEmplacePass(arena));
}

void buildLaserVLAMidLevelPassPipeline(OpPassManager &passManager,
                                       const LaserVLAPipelineOptions &options) {
  buildLaserVLAPreGlobalOptPipeline(passManager, options);
  buildLaserVLAOptimizationPipeline(passManager, options);
}

void registerLaserVLAPasses() {
  registerPasses();
  PassPipelineRegistration<> midPipeline(
      "iree-laser-vla-pipeline",
      "Runs the full Laser-VLA mid-level optimization, DES planning, and verification pipeline.",
      [](OpPassManager &pm) {
        LaserVLAPipelineOptions opts;
        buildLaserVLAMidLevelPassPipeline(pm, opts);
      });
}

} // namespace mlir::iree_compiler::IREE::LaserVLA
