// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_DIALECT_LASERVLA_IR_LASERVLATYPES_H_
#define IREE_COMPILER_DIALECT_LASERVLA_IR_LASERVLATYPES_H_

#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLADialect.h"
#include "mlir/IR/Types.h"

#define GET_TYPEDEF_CLASSES
#include "iree/compiler/Dialect/LaserVLA/IR/LaserStateTypes.h.inc"

#define GET_TYPEDEF_CLASSES
#include "iree/compiler/Dialect/LaserVLA/IR/LaserHalTypes.h.inc"

#endif // IREE_COMPILER_DIALECT_LASERVLA_IR_LASERVLATYPES_H_
