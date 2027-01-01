// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/CostModel/BlackwellCostModel.h"
#include "iree/compiler/Dialect/LaserVLA/CostModel/FormalVerifier.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::IREE::LaserVLA {

#define GEN_PASS_DEF_FORMALVERIFIERPASS
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h.inc"

namespace {

struct FormalVerifierPass
    : public impl::FormalVerifierPassBase<FormalVerifierPass> {
  using FormalVerifierPassBase::FormalVerifierPassBase;

  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    OpBuilder builder(&getContext());
    if (moduleOp->hasAttr("iree.consteval")) {
      moduleOp->setAttr("laser.verifier_passed", builder.getBoolAttr(true));
      return;
    }

    GpuModel gpu = GpuModel::fromSpecStringOrPath(gpuSpec);
    VerifierReport report = FormalVerifier::verify(
        moduleOp, gpu.vram_budget_bytes, /*emitDiagnostics=*/true);

    moduleOp->setAttr("laser.verifier_passed",
                      builder.getBoolAttr(report.passed));
    moduleOp->setAttr("laser.gate_memory_budget",
                      builder.getBoolAttr(report.gate1_memory_budget));
    moduleOp->setAttr("laser.gate_raw_causality",
                      builder.getBoolAttr(report.gate2_raw_causality));
    moduleOp->setAttr("laser.gate_war_waw_safety",
                      builder.getBoolAttr(report.gate3_war_waw_safety));
    moduleOp->setAttr("laser.gate_acyclicity",
                      builder.getBoolAttr(report.gate4_acyclicity));

    if (!report.passed) {
      signalPassFailure();
    }
  }
};

} // namespace
} // namespace mlir::iree_compiler::IREE::LaserVLA
