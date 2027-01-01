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

def KernelCandidateSearchPass :
    Pass<"laser-vla-kernel-search", "mlir::ModuleOp"> {
  let summary = "Evaluates SM120 BlackwellCostModel across multi-engine provenance registry and prunes to <= 3 Pareto candidates per subgraph.";
  let options = [
    Option<"quantTier", "quant-tier", "std::string", "\"mxfp8\"",
           "Quantization tier: bf16 | mxfp8 | nvfp4_mixed.">,
    Option<"mxfp8MinM", "mxfp8-min-m", "int64_t", "64",
           "Minimum effective M*B for MXFP8.">,
    Option<"batchSize", "batch-size", "int64_t", "1",
           "Static batch size B=N.">,
    Option<"enablePdl", "enable-pdl", "bool", "false",
           "Include PDL overlap in candidate scoring.">,
    Option<"gpuSpec", "gpu-spec", "std::string", "\"\"",
           "GPU spec preset or JSON path.">,
  ];
  let dependentDialects = [
    "IREE::LaserVLA::HAL::LaserHalDialect",
  ];
}

def MegaKernelLiftPass :
    Pass<"laser-vla-megakernel-lift", "mlir::ModuleOp"> {
  let summary = "Lifts consecutive small-W_set <= L2_usable solver stages into laser_sched.mega_kernel_region.";
  let options = [
    Option<"gpuSpec", "gpu-spec", "std::string", "\"\"",
           "GPU spec preset or JSON path.">,
  ];
  let dependentDialects = [
    "IREE::LaserVLA::Sched::LaserSchedDialect",
  ];
}

def OuterDesPlannerPass :
    Pass<"laser-vla-outer-des-planner", "mlir::ModuleOp"> {
  let summary = "4-channel DES planner + interval-graph StaticArenaPacker + BudgetBroker + vector-clock StaticBusWire pruning.";
  let options = [
    Option<"gpuSpec", "gpu-spec", "std::string", "\"\"",
           "GPU spec preset or JSON path.">,
    Option<"batchSize", "batch-size", "int64_t", "1",
           "Static batch size B=N.">,
  ];
  let dependentDialects = [
    "IREE::LaserVLA::Sched::LaserSchedDialect",
    "IREE::LaserVLA::HAL::LaserHalDialect",
  ];
}

def FormalVerifierPass :
    Pass<"laser-vla-formal-verifier", "mlir::ModuleOp"> {
  let summary = "Runs 4 formal verification gates trapping CE-1..CE-5 with fail-fast diagnostics.";
  let options = [
    Option<"gpuSpec", "gpu-spec", "std::string", "\"\"",
           "GPU spec preset or JSON path.">,
  ];
}

#endif // IREE_DIALECT_LASERVLA_PASSES
