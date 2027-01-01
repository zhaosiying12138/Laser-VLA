// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"

namespace mlir::iree_compiler::IREE::LaserVLA {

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
}

void registerLaserVLAPasses() {
  registerPasses();
}

} // namespace mlir::iree_compiler::IREE::LaserVLA
