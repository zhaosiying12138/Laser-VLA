# Copyright 2026 The Laser-VLA Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

iree_cc_library(
  NAME
    CostModel
  HDRS
    "BlackwellCostModel.h"
    "BlackwellTileModel.h"
    "DesPlanner.h"
    "FormalVerifier.h"
    "KernelProvenanceRegistry.h"
    "StaticArenaPacker.h"
  SRCS
    "BlackwellCostModel.cpp"
    "DesPlanner.cpp"
    "FormalVerifier.cpp"
    "KernelProvenanceRegistry.cpp"
    "StaticArenaPacker.cpp"
  DEPS
    LLVMSupport
    MLIRIR
    MLIRSupport
    iree::compiler::Dialect::LaserVLA::IR
  PUBLIC
)
