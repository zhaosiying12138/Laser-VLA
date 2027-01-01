# Copyright 2026 The Laser-VLA Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

iree_tablegen_library(
  NAME
    PassesIncGen
  TD_FILE
    "Passes.td"
  OUTS
    --gen-pass-decls Passes.h.inc
)

iree_cc_library(
  NAME
    Transforms
  HDRS
    "Passes.h"
    "StaticFlow.h"
    "FlowPrecision.h"
    "Passes.h.inc"
  SRCS
    "ConstantFoldPass.cpp"
    "FlowPrecision.cpp"
    "LicmVlaPass.cpp"
    "Passes.cpp"
    "QuantDomainPass.cpp"
    "StageFusionPass.cpp"
    "StateLiftPass.cpp"
    "VlaStructureLiftPass.cpp"
  DEPS
    ::PassesIncGen
    LLVMSupport
    MLIRAnalysis
    MLIRArithDialect
    MLIRControlFlowDialect
    MLIRFuncDialect
    MLIRIR
    MLIRLinalgDialect
    MLIRLoopLikeInterface
    MLIRMathDialect
    MLIRPass
    MLIRSCFDialect
    MLIRSideEffectInterfaces
    MLIRSupport
    MLIRTensorDialect
    MLIRTransformUtils
    MLIRTransforms
    iree::compiler::Dialect::Flow::IR
    iree::compiler::Dialect::HAL::IR
    iree::compiler::Dialect::LaserVLA::CostModel
    iree::compiler::Dialect::LaserVLA::IR
    iree::compiler::Dialect::LinalgExt::IR
    iree::compiler::Dialect::Stream::IR
    iree::compiler::Dialect::Util::IR
    iree::compiler::Dialect::VM::IR
  PUBLIC
)
