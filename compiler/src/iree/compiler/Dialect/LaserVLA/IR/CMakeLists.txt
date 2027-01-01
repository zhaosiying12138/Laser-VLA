# Copyright 2026 The Laser-VLA Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

iree_add_all_subdirs()

iree_c_embed_data(
  NAME
    laser_hal_imports
  SRCS
    "laser_hal.imports.mlir"
  C_FILE_OUTPUT
    "laser_hal.imports.c"
  H_FILE_OUTPUT
    "laser_hal.imports.h"
  IDENTIFIER
    "iree_laser_hal_imports"
  FLATTEN
  PUBLIC
)

iree_tablegen_library(
  NAME
    LaserVLAEnumsGen
  TD_FILE
    "LaserVLAAttrs.td"
  OUTS
    --gen-enum-decls --dialect=vla LaserVLAEnums.h.inc
    --gen-enum-defs --dialect=vla LaserVLAEnums.cpp.inc
)

iree_tablegen_library(
  NAME
    LaserVLAInterfacesGen
  TD_FILE
    "LaserInterfaces.td"
  OUTS
    --gen-op-interface-decls LaserInterfaces.h.inc
    --gen-op-interface-defs LaserInterfaces.cpp.inc
)

iree_tablegen_library(
  NAME
    VlaAttrsGen
  TD_FILE
    "LaserVLAAttrs.td"
  OUTS
    --gen-attrdef-decls --attrdefs-dialect=vla VlaAttrs.h.inc
    --gen-attrdef-defs --attrdefs-dialect=vla VlaAttrs.cpp.inc
)

iree_tablegen_library(
  NAME
    LaserSchedAttrsGen
  TD_FILE
    "LaserVLAAttrs.td"
  OUTS
    --gen-attrdef-decls --attrdefs-dialect=laser_sched LaserSchedAttrs.h.inc
    --gen-attrdef-defs --attrdefs-dialect=laser_sched LaserSchedAttrs.cpp.inc
)

iree_tablegen_library(
  NAME
    LaserStateAttrsGen
  TD_FILE
    "LaserVLAAttrs.td"
  OUTS
    --gen-attrdef-decls --attrdefs-dialect=laser_state LaserStateAttrs.h.inc
    --gen-attrdef-defs --attrdefs-dialect=laser_state LaserStateAttrs.cpp.inc
)

iree_tablegen_library(
  NAME
    LaserHalAttrsGen
  TD_FILE
    "LaserVLAAttrs.td"
  OUTS
    --gen-attrdef-decls --attrdefs-dialect=laser_hal LaserHalAttrs.h.inc
    --gen-attrdef-defs --attrdefs-dialect=laser_hal LaserHalAttrs.cpp.inc
)

iree_tablegen_library(
  NAME
    LaserStateTypesGen
  TD_FILE
    "LaserVLATypes.td"
  OUTS
    --gen-typedef-decls --typedefs-dialect=laser_state LaserStateTypes.h.inc
    --gen-typedef-defs --typedefs-dialect=laser_state LaserStateTypes.cpp.inc
)

iree_tablegen_library(
  NAME
    LaserHalTypesGen
  TD_FILE
    "LaserVLATypes.td"
  OUTS
    --gen-typedef-decls --typedefs-dialect=laser_hal LaserHalTypes.h.inc
    --gen-typedef-defs --typedefs-dialect=laser_hal LaserHalTypes.cpp.inc
)

iree_tablegen_library(
  NAME
    VlaOpsIncGen
  TD_FILE
    "VlaOps.td"
  OUTS
    --gen-op-decls VlaOps.h.inc
    --gen-op-defs VlaOps.cpp.inc
    --dialect=vla --gen-dialect-decls VlaDialect.h.inc
    --dialect=vla --gen-dialect-defs VlaDialect.cpp.inc
)

iree_tablegen_library(
  NAME
    LaserSchedOpsIncGen
  TD_FILE
    "LaserSchedOps.td"
  OUTS
    --gen-op-decls LaserSchedOps.h.inc
    --gen-op-defs LaserSchedOps.cpp.inc
    --dialect=laser_sched --gen-dialect-decls LaserSchedDialect.h.inc
    --dialect=laser_sched --gen-dialect-defs LaserSchedDialect.cpp.inc
)

iree_tablegen_library(
  NAME
    LaserStateOpsIncGen
  TD_FILE
    "LaserStateOps.td"
  OUTS
    --gen-op-decls LaserStateOps.h.inc
    --gen-op-defs LaserStateOps.cpp.inc
    --dialect=laser_state --gen-dialect-decls LaserStateDialect.h.inc
    --dialect=laser_state --gen-dialect-defs LaserStateDialect.cpp.inc
)

iree_tablegen_library(
  NAME
    LaserHalOpsIncGen
  TD_FILE
    "LaserHalOps.td"
  OUTS
    --gen-op-decls LaserHalOps.h.inc
    --gen-op-defs LaserHalOps.cpp.inc
    --dialect=laser_hal --gen-dialect-decls LaserHalDialect.h.inc
    --dialect=laser_hal --gen-dialect-defs LaserHalDialect.cpp.inc
)

iree_cc_library(
  NAME
    IR
  HDRS
    "LaserInterfaces.h"
    "LaserInterfaces.h.inc"
    "LaserVLAAttrs.h"
    "LaserVLADialect.h"
    "LaserVLAEnums.h.inc"
    "LaserVLAOps.h"
    "LaserVLATypes.h"
    "VlaAttrs.h.inc"
    "VlaDialect.h.inc"
    "VlaOps.h.inc"
    "LaserSchedAttrs.h.inc"
    "LaserSchedDialect.h.inc"
    "LaserSchedOps.h.inc"
    "LaserStateAttrs.h.inc"
    "LaserStateDialect.h.inc"
    "LaserStateOps.h.inc"
    "LaserStateTypes.h.inc"
    "LaserHalAttrs.h.inc"
    "LaserHalDialect.h.inc"
    "LaserHalOps.h.inc"
    "LaserHalTypes.h.inc"
  TEXTUAL_HDRS
    "LaserInterfaces.cpp.inc"
    "LaserVLAEnums.cpp.inc"
    "VlaAttrs.cpp.inc"
    "VlaDialect.cpp.inc"
    "VlaOps.cpp.inc"
    "LaserSchedAttrs.cpp.inc"
    "LaserSchedDialect.cpp.inc"
    "LaserSchedOps.cpp.inc"
    "LaserStateAttrs.cpp.inc"
    "LaserStateDialect.cpp.inc"
    "LaserStateOps.cpp.inc"
    "LaserStateTypes.cpp.inc"
    "LaserHalAttrs.cpp.inc"
    "LaserHalDialect.cpp.inc"
    "LaserHalOps.cpp.inc"
    "LaserHalTypes.cpp.inc"
  SRCS
    "LaserHalDialect.cpp"
    "LaserSchedDialect.cpp"
    "LaserStateDialect.cpp"
    "LaserVLAAttrs.cpp"
    "LaserVLADialect.cpp"
    "LaserVLAOps.cpp"
    "VlaDialect.cpp"
  DEPS
    ::LaserHalAttrsGen
    ::LaserHalOpsIncGen
    ::LaserHalTypesGen
    ::LaserSchedAttrsGen
    ::LaserSchedOpsIncGen
    ::LaserStateAttrsGen
    ::LaserStateOpsIncGen
    ::LaserStateTypesGen
    ::LaserVLAEnumsGen
    ::LaserVLAInterfacesGen
    ::VlaAttrsGen
    ::VlaOpsIncGen
    ::laser_hal_imports
    LLVMSupport
    MLIRArithDialect
    MLIRControlFlowInterfaces
    MLIRFuncDialect
    MLIRIR
    MLIRInferTypeOpInterface
    MLIRLinalgDialect
    MLIRLoopLikeInterface
    MLIRParser
    MLIRSCFDialect
    MLIRSideEffectInterfaces
    MLIRSupport
    MLIRTensorDialect
    MLIRTransformUtils
    iree::compiler::Dialect::Flow::IR
    iree::compiler::Dialect::HAL::IR
    iree::compiler::Dialect::LinalgExt::IR
    iree::compiler::Dialect::Stream::IR
    iree::compiler::Dialect::VM::Conversion
    iree::compiler::Dialect::VM::IR
  PUBLIC
)
