// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLADialect.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAOps.h"
#include "llvm/ADT/TypeSwitch.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/Transforms/InliningUtils.h"

#include "iree/compiler/Dialect/LaserVLA/IR/LaserSchedDialect.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "iree/compiler/Dialect/LaserVLA/IR/LaserSchedAttrs.cpp.inc"

namespace mlir::iree_compiler::IREE::LaserVLA::Sched {

namespace {
struct LaserSchedInlinerInterface : public DialectInlinerInterface {
  using DialectInlinerInterface::DialectInlinerInterface;
  bool isLegalToInline(Operation *, Operation *, bool) const final {
    return true;
  }
  bool isLegalToInline(Region *, Region *, bool, IRMapping &) const final {
    return true;
  }
  bool isLegalToInline(Operation *, Region *, bool, IRMapping &) const final {
    return true;
  }
};
} // namespace

void LaserSchedDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "iree/compiler/Dialect/LaserVLA/IR/LaserSchedAttrs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "iree/compiler/Dialect/LaserVLA/IR/LaserSchedOps.cpp.inc"
      >();
  addInterfaces<LaserSchedInlinerInterface>();
}

} // namespace mlir::iree_compiler::IREE::LaserVLA::Sched
