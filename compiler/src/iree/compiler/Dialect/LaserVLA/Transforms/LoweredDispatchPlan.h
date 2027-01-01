// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_DIALECT_LASERVLA_TRANSFORMS_LOWEREDDISPATCHPLAN_H_
#define IREE_COMPILER_DIALECT_LASERVLA_TRANSFORMS_LOWEREDDISPATCHPLAN_H_

#include "iree/compiler/Dialect/LaserVLA/CostModel/BlackwellCostModel.h"
#include "llvm/Support/JSON.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir::iree_compiler::IREE::LaserVLA {

// Price live HAL commands after arena placement, with their physical kernel, precision
// and loop multiplicity. Preserve the scheduling view if no such calls exist.
LogicalResult planLoweredDispatches(mlir::ModuleOp moduleOp, const GpuModel &gpu,
                                    llvm::json::Array &predictedSlices);

LogicalResult emitSubmittedPlan(mlir::ModuleOp moduleOp, StringRef path,
                                  StringRef tier, bool pdl, int64_t batch,
                                  StringRef gpuSpec);

} // namespace mlir::iree_compiler::IREE::LaserVLA

#endif // IREE_COMPILER_DIALECT_LASERVLA_TRANSFORMS_LOWEREDDISPATCHPLAN_H_
