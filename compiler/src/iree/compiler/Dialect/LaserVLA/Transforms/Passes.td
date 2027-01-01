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

def PdlCascadePass :
    Pass<"laser-vla-pdl-cascade", "mlir::ModuleOp"> {
  let summary = "Orthogonal SM120 Programmatic Dependent Launch cascade pass.";
  let options = [
    Option<"enablePdl", "enable-pdl", "bool", "false",
           "Enable PDL cascade edges (Tier-2 Full-Stack).">,
    Option<"gpuSpec", "gpu-spec", "std::string", "\"\"",
           "GPU spec preset or JSON path.">,
  ];
  let dependentDialects = [
    "IREE::LaserVLA::Sched::LaserSchedDialect",
    "IREE::LaserVLA::HAL::LaserHalDialect",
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

def LowerLaserHalPass :
    Pass<"laser-vla-lower-hal", "mlir::ModuleOp"> {
  let summary = "Splits Laser-VLA lowering (Path A hal.executable.source / IREE codegen vs Path B vm.import) and emits ExecutionPlan JSON.";
  let options = [
    Option<"planOutPath", "plan-out", "std::string", "\"\"",
           "Output file path for ExecutionPlan JSON.">,
    Option<"quantTier", "quant-tier", "std::string", "\"mxfp8\"",
           "Quantization tier recorded in ExecutionPlan.">,
    Option<"mxfp8MinM", "mxfp8-min-m", "int64_t", "64",
           "Minimum M*B threshold for MXFP8 GEMM dispatch.">,
    Option<"enablePdl", "enable-pdl", "bool", "false",
           "Whether PDL is enabled in ExecutionPlan.">,
    Option<"batchSize", "batch-size", "int64_t", "1",
           "Static batch size B=N.">,
    Option<"gpuSpec", "gpu-spec", "std::string", "\"\"",
           "GPU spec preset or JSON path.">,
    Option<"unwrapRegions", "unwrap-regions", "bool", "true",
           "Unwrap stage_region/mega_kernel_region back to standard tensor/linalg ops for IREE Flow/Stream/HAL codegen.">,
    Option<"forbidLlvmgpuPtx", "forbid-llvmgpu-ptx", "bool", "false",
           "Fail loudly if any compute op targeting LLVMGPU PTX survives lowering.">,
    Option<"actionLoop", "action-loop", "bool", "false",
           "Lower qualifying iterative small-M scf.for loops into laser_action_loop_sm120.">,
  ];
  let dependentDialects = [
    "IREE::Flow::FlowDialect",
    "IREE::HAL::HALDialect",
    "IREE::VM::VMDialect",
    "mlir::linalg::LinalgDialect",
    "mlir::tensor::TensorDialect",
  ];
}

def LaserOrderFlowInitsPass :
    Pass<"laser-vla-order-flow-inits", "mlir::ModuleOp"> {
  let summary = "Orders @__laser_hal_cmd_* weight-hoisting initializers after independent flow initializers before Stream lowering.";
  let dependentDialects = [
    "IREE::Flow::FlowDialect",
    "IREE::Util::UtilDialect",
  ];
}

def LaserPrepareStreamCmdPass :
    Pass<"laser-vla-prepare-stream-cmd", "mlir::ModuleOp"> {
  let summary = "Marks stream.cmd.execute regions carrying @__laser_hal_cmd_* calls as one-shot direct-buffer CUDA graph command buffers.";
  let dependentDialects = [
    "IREE::Stream::StreamDialect",
  ];
}

def LaserHalCmdRewritePass :
    Pass<"laser-vla-rewrite-hal-cmds", "mlir::ModuleOp"> {
  let summary = "Rewrites util.call @__laser_hal_cmd_* inside HAL command buffers into laser_hal.cmd_dispatch for @laser_hal.cmd_dispatch VM lowering.";
  let options = [
    Option<"forbidLlvmgpuPtx", "forbid-llvmgpu-ptx", "bool", "false",
           "Fail compilation loudly if any IREE hal.executable (LLVMGPU PTX) survives.">,
  ];
  let dependentDialects = [
    "IREE::LaserVLA::HAL::LaserHalDialect",
    "IREE::HAL::HALDialect",
    "IREE::Util::UtilDialect",
  ];
}

def LaserArenaEmplacePass :
    Pass<"laser-vla-emplace-arenas", "mlir::ModuleOp"> {
  let summary = "Replaces steady-state hal.device.queue.alloca/dealloca with pre-allocated StaticArena subspans + queue barriers (0 runtime mallocs).";
  let options = [
    Option<"planOutPath", "plan-out", "std::string", "\"\"",
           "Output file path for ExecutionPlan JSON.">,
    Option<"quantTier", "quant-tier", "std::string", "\"mxfp8\"",
           "Quantization tier recorded in ExecutionPlan.">,
    Option<"enablePdl", "enable-pdl", "bool", "false",
           "Whether PDL is enabled in ExecutionPlan.">,
    Option<"batchSize", "batch-size", "int64_t", "1",
           "Static batch size B=N.">,
    Option<"gpuSpec", "gpu-spec", "std::string", "\"\"",
           "GPU spec preset or JSON path.">,
  ];
  let dependentDialects = [
    "IREE::HAL::HALDialect",
    "IREE::Util::UtilDialect",
  ];
}

#endif // IREE_DIALECT_LASERVLA_PASSES
