// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_DIALECT_LASERVLA_TRANSFORMS_STATICFLOW_H_
#define IREE_COMPILER_DIALECT_LASERVLA_TRANSFORMS_STATICFLOW_H_

#include "mlir/IR/BuiltinOps.h"

#include <cstdint>

namespace mlir::iree_compiler::IREE::LaserVLA {

/// Remove redundant tensor layout and solver work after the final Flow rewrites.
void optimizeStaticFlow(mlir::ModuleOp moduleOp);

/// After unrolling, materialize immutable subgraphs in the shared initializer.
void hoistStaticCommands(mlir::ModuleOp moduleOp);

} // namespace mlir::iree_compiler::IREE::LaserVLA

#endif // IREE_COMPILER_DIALECT_LASERVLA_TRANSFORMS_STATICFLOW_H_
