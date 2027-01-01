// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_DIALECT_LASERVLA_PASSES
#define IREE_DIALECT_LASERVLA_PASSES

include "mlir/Pass/PassBase.td"

def VlaStructureLiftPass :
    Pass<"laser-vla-structure-lift", "mlir::ModuleOp"> {
  let summary = "Lifts iterative solver loops and unrolled solver stage chains, tags Timely (s,t,k,l) epochs, and checks static completeness.";
  let options = [
    Option<"batchSize", "batch-size", "int64_t", "1",
           "Static multi-robot batch size B=N.">,
    Option<"strictCompleteness", "strict-completeness", "bool", "false",
           "Fail if untracked dynamic control flow is found inside solver regions.">,
  ];
  let dependentDialects = [
    "IREE::LaserVLA::VLA::VlaDialect",
    "IREE::LaserVLA::Sched::LaserSchedDialect",
    "IREE::LaserVLA::HAL::LaserHalDialect",
  ];
}

def LaserConstantFoldPass :
    Pass<"laser-vla-constant-fold", "mlir::ModuleOp"> {
  let summary = "Folds static IndexedParamSelect, RoPE tables, and constant AdaLN branches into ConstantBank globals.";
  let dependentDialects = [
    "IREE::LaserVLA::VLA::VlaDialect",
    "IREE::LaserVLA::HAL::LaserHalDialect",
    "IREE::Util::UtilDialect",
  ];
}

def LicmVlaPass :
    Pass<"laser-vla-licm", "mlir::ModuleOp"> {
  let summary = "True C++ SSA/region LICM over scf/vla loops and unrolled repeated solver stages via structural CSE and DominanceInfo.";
  let dependentDialects = [
    "IREE::LaserVLA::VLA::VlaDialect",
    "IREE::LaserVLA::Sched::LaserSchedDialect",
    "IREE::LaserVLA::HAL::LaserHalDialect",
  ];
}

def StateLiftPass :
    Pass<"laser-vla-state-lift", "mlir::ModuleOp"> {
  let summary = "Lifts loop-carried and recurrent states into laser_state regions with RAW/WAR/WAW hazard metadata.";
  let dependentDialects = [
    "IREE::LaserVLA::State::LaserStateDialect",
    "IREE::LaserVLA::Sched::LaserSchedDialect",
  ];
}

def StageFusionPass :
    Pass<"laser-vla-stage-fusion", "mlir::ModuleOp"> {
  let summary = "Forms laser_sched.stage_region ops obeying 5 preconditions, 4 hard boundaries, escape-value promotion, and bidirectional provenance.";
  let dependentDialects = [
    "IREE::LaserVLA::Sched::LaserSchedDialect",
    "IREE::LaserVLA::HAL::LaserHalDialect",
  ];
}

def QuantDomainPass :
    Pass<"laser-vla-quant-domain", "mlir::ModuleOp"> {
  let summary = "Assigns BF16/MXFP8/NVFP4 quantization domains using algebraic OpContract and (M,N,K) sensitivity gating.";
  let options = [
    Option<"quantTier", "quant-tier", "std::string", "\"mxfp8\"",
           "Quantization tier: bf16 | mxfp8 | nvfp4_mixed.">,
    Option<"mxfp8MinM", "mxfp8-min-m", "int64_t", "64",
           "Minimum effective M*B threshold for MXFP8 1x32 selection.">,
    Option<"batchSize", "batch-size", "int64_t", "1",
           "Static batch size B=N.">,
  ];
  let dependentDialects = [
    "IREE::LaserVLA::VLA::VlaDialect",
  ];
}

#endif // IREE_DIALECT_LASERVLA_PASSES
