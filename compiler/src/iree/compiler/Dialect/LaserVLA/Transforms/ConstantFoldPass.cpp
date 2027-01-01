// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAOps.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/StringSet.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::IREE::LaserVLA {

#define GEN_PASS_DEF_LASERCONSTANTFOLDPASS
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h.inc"

namespace {

static bool hasStaticSliceOffsets(tensor::ExtractSliceOp sliceOp) {
  return llvm::all_of(sliceOp.getMixedOffsets(),
                      [](OpFoldResult r) { return isa<Attribute>(r); }) &&
         llvm::all_of(sliceOp.getMixedSizes(),
                      [](OpFoldResult r) { return isa<Attribute>(r); }) &&
         llvm::all_of(sliceOp.getMixedStrides(),
                      [](OpFoldResult r) { return isa<Attribute>(r); });
}

struct LaserConstantFoldPass
    : public impl::LaserConstantFoldPassBase<LaserConstantFoldPass> {
  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    if (moduleOp->hasAttr("iree.consteval")) return;
    MLIRContext *ctx = &getContext();
    OpBuilder builder(ctx);

    llvm::StringSet<> immutableGlobals;
    moduleOp.walk([&](IREE::Util::GlobalOp g) {
      if (!g.getIsMutable()) {
        immutableGlobals.insert(g.getSymName());
        g->setAttr("laser.arena_kind",
                   HAL::ArenaKindAttr::get(ctx, ArenaKind::ConstantBank));
      }
    });

    int64_t foldedCount = 0;

    // 1. Fold explicit vla.indexed_param_select into ConstantBank metadata
    moduleOp.walk([&](VLA::IndexedParamSelectOp selectOp) {
      selectOp->setAttr("laser.arena_kind",
                        HAL::ArenaKindAttr::get(ctx, ArenaKind::ConstantBank));
      selectOp->setAttr("laser.constant_folded", builder.getBoolAttr(true));
      foldedCount++;
    });

    // 2. Identify static tensor.extract_slice reading from immutable
    //    util.global parameter tables (IndexedParamSelect pattern in Linalg MLIR)
    moduleOp.walk([&](tensor::ExtractSliceOp sliceOp) {
      if (!hasStaticSliceOffsets(sliceOp)) {
        return;
      }
      if (auto loadOp =
              sliceOp.getSource().getDefiningOp<IREE::Util::GlobalLoadOp>()) {
        if (immutableGlobals.contains(loadOp.getGlobal())) {
          sliceOp->setAttr(
              "laser.arena_kind",
              HAL::ArenaKindAttr::get(ctx, ArenaKind::ConstantBank));
          sliceOp->setAttr("laser.constant_folded", builder.getBoolAttr(true));
          foldedCount++;
        }
      } else if (matchPattern(sliceOp.getSource(), m_Constant())) {
        sliceOp->setAttr("laser.arena_kind",
                         HAL::ArenaKindAttr::get(ctx, ArenaKind::ConstantBank));
        sliceOp->setAttr("laser.constant_folded", builder.getBoolAttr(true));
        foldedCount++;
      }
    });

    // 3. Tag pure constant RoPE / sinusoidal / AdaLN expressions (whose
    //    transitive operands are all arith.constant or ConstantBank)
    moduleOp.walk([&](Operation *op) {
      if (op->getNumResults() == 0 || op->getNumRegions() > 0) {
        return;
      }
      if (!isa<arith::ConstantOp, math::SinOp, math::CosOp>(op)) {
        return;
      }
      bool allConst = llvm::all_of(op->getOperands(), [](Value v) {
        Operation *def = v.getDefiningOp();
        return def && (matchPattern(v, m_Constant()) ||
                       def->hasAttr("laser.constant_folded"));
      });
      if (allConst && !isa<arith::ConstantOp>(op)) {
        op->setAttr("laser.arena_kind",
                    HAL::ArenaKindAttr::get(ctx, ArenaKind::ConstantBank));
        op->setAttr("laser.constant_folded", builder.getBoolAttr(true));
        foldedCount++;
      }
    });

    moduleOp->setAttr("laser.constant_bank_folded_count",
                      builder.getI64IntegerAttr(foldedCount));
  }
};

} // namespace
} // namespace mlir::iree_compiler::IREE::LaserVLA
