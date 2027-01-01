// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_DIALECT_LASERVLA_IR_LASERVLADIALECT_H_
#define IREE_COMPILER_DIALECT_LASERVLA_IR_LASERVLADIALECT_H_

#include "mlir/IR/Dialect.h"

#include "iree/compiler/Dialect/LaserVLA/IR/VlaDialect.h.inc"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserSchedDialect.h.inc"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserStateDialect.h.inc"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserHalDialect.h.inc"

namespace mlir::iree_compiler::IREE::LaserVLA {

/// Registers all 4 Laser-VLA dialects and external OpInterface models
/// (for linalg, iree_linalg_ext, scf, tensor, flow, stream, hal ops).
void registerLaserVLADialects(DialectRegistry &registry);

/// Estimates the byte size of a statically-shaped RankedTensorType.
int64_t estimateTensorTypeBytes(Type t);

} // namespace mlir::iree_compiler::IREE::LaserVLA

#endif // IREE_COMPILER_DIALECT_LASERVLA_IR_LASERVLADIALECT_H_
