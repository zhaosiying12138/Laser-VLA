// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef IREE_COMPILER_DIALECT_LASERVLA_TRANSFORMS_FLOWPRECISION_H_
#define IREE_COMPILER_DIALECT_LASERVLA_TRANSFORMS_FLOWPRECISION_H_

#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/LaserVLA/CostModel/BlackwellCostModel.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir::iree_compiler::IREE::LaserVLA {
using FlowEmitter = llvm::function_ref<IREE::Flow::CallOp(
    IREE::Flow::CallOp, StringRef, ValueRange, TypeRange)>;

void optimizeFlowPrecision(ModuleOp module, const GpuModel &gpu, bool enablePdl,
                           FlowEmitter emit, bool allowCompensation = true);
} // namespace mlir::iree_compiler::IREE::LaserVLA
#endif
