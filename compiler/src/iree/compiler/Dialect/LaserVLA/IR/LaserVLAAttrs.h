// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_DIALECT_LASERVLA_IR_LASERVLAATTRS_H_
#define IREE_COMPILER_DIALECT_LASERVLA_IR_LASERVLAATTRS_H_

#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLADialect.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"

#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAEnums.h.inc"

namespace mlir::iree_compiler::IREE::LaserVLA {
using VLA::EpilogueKind;
using VLA::IntegratorKind;
using Sched::LaneKind;
using State::HazardKind;
using State::RingLayoutKind;
using HAL::ArenaKind;
using HAL::ExecModeKind;
} // namespace mlir::iree_compiler::IREE::LaserVLA

#define GET_ATTRDEF_CLASSES
#include "iree/compiler/Dialect/LaserVLA/IR/VlaAttrs.h.inc"

#define GET_ATTRDEF_CLASSES
#include "iree/compiler/Dialect/LaserVLA/IR/LaserSchedAttrs.h.inc"

#define GET_ATTRDEF_CLASSES
#include "iree/compiler/Dialect/LaserVLA/IR/LaserStateAttrs.h.inc"

#define GET_ATTRDEF_CLASSES
#include "iree/compiler/Dialect/LaserVLA/IR/LaserHalAttrs.h.inc"

#endif // IREE_COMPILER_DIALECT_LASERVLA_IR_LASERVLAATTRS_H_
