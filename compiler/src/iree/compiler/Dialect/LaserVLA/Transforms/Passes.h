// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_DIALECT_LASERVLA_TRANSFORMS_PASSES_H_
#define IREE_COMPILER_DIALECT_LASERVLA_TRANSFORMS_PASSES_H_

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

#include <cstdint>
#include <string>

namespace mlir::iree_compiler::IREE::LaserVLA {

struct LaserVLAPipelineOptions {
  bool enable = false;
  bool enablePdl = false;
  std::string quantTier = "mxfp8";
  int64_t mxfp8MinM = 64;
  int64_t batchSize = 1;
  std::string gpuSpecPath = "";
  std::string planOutPath = "";
  bool strictCompleteness = false;
  bool forbidLlvmgpuPtx = false;
  bool actionLoop = false;
};

#define GEN_PASS_DECL
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h.inc"

/// Phase 1 (Pre-GlobalOptimization): Structure lifting & constant folding.
void buildLaserVLAPreGlobalOptPipeline(OpPassManager &passManager,
                                       const LaserVLAPipelineOptions &options);

/// Phase 2 (Pre-DispatchCreation): Mid-level Laser-VLA optimization pipeline.
void buildLaserVLAOptimizationPipeline(OpPassManager &passManager,
                                       const LaserVLAPipelineOptions &options);

/// Combined mid-level pipeline (Phases 1 + 2) for laser-vla-opt.
void buildLaserVLAMidLevelPassPipeline(OpPassManager &passManager,
                                       const LaserVLAPipelineOptions &options);

/// Registers all Laser-VLA passes and pipelines.
void registerLaserVLAPasses();

bool isBatchedContractionGenericOp(Operation *op, int64_t *outB = nullptr,
                                   int64_t *outS = nullptr,
                                   int64_t *outN = nullptr,
                                   int64_t *outK = nullptr,
                                   bool *outIsRank3 = nullptr,
                                   bool requireBf16 = false);

int64_t getUnbakedBatchScale(mlir::ModuleOp moduleOp, int64_t batchSize);

} // namespace mlir::iree_compiler::IREE::LaserVLA

#endif // IREE_COMPILER_DIALECT_LASERVLA_TRANSFORMS_PASSES_H_
