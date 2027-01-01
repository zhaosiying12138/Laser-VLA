# Copyright 2026 The Laser-VLA Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

iree_cc_library(
  NAME
    CostModel
  HDRS
    "BlackwellCostModel.h"
    "BlackwellTileModel.h"
    "KernelProvenanceRegistry.h"
  SRCS
    "BlackwellCostModel.cpp"
    "KernelProvenanceRegistry.cpp"
  DEPS
    LLVMSupport
    MLIRIR
    MLIRSupport
    iree::compiler::Dialect::LaserVLA::IR
  PUBLIC
)
