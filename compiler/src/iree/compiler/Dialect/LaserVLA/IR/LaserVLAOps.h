// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_DIALECT_LASERVLA_IR_LASERVLAOPS_H_
#define IREE_COMPILER_DIALECT_LASERVLA_IR_LASERVLAOPS_H_

#include "iree/compiler/Dialect/LaserVLA/IR/LaserInterfaces.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLADialect.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLATypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "iree/compiler/Dialect/LaserVLA/IR/VlaOps.h.inc"

#define GET_OP_CLASSES
#include "iree/compiler/Dialect/LaserVLA/IR/LaserSchedOps.h.inc"

#define GET_OP_CLASSES
#include "iree/compiler/Dialect/LaserVLA/IR/LaserStateOps.h.inc"

#define GET_OP_CLASSES
#include "iree/compiler/Dialect/LaserVLA/IR/LaserHalOps.h.inc"

#endif // IREE_COMPILER_DIALECT_LASERVLA_IR_LASERVLAOPS_H_
