// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_DIALECT_LASERVLA_INTERFACES
#define IREE_DIALECT_LASERVLA_INTERFACES

include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// 1. VlaOpContractInterface
//===----------------------------------------------------------------------===//

def VlaOpContractInterface : OpInterface<"VlaOpContractInterface"> {
  let cppNamespace = "::mlir::iree_compiler::IREE::LaserVLA";
  let description = [{
    Algebraic and numerical contract interface for VLA operations (GEMM,
    Attention, LinearRecurrence, Norm, Elementwise, ImagePack, Integrators).
  }];

  let methods = [
    InterfaceMethod<
      "Returns the algebraic role of this operation.",
      "::mlir::iree_compiler::IREE::LaserVLA::OpRoleKind", "getOpRole", (ins)
    >,
    InterfaceMethod<
      "Returns true if this operation requires FP32 accumulation.",
      "bool", "requiresFp32Accum", (ins), /*methodBody=*/"",
      /*defaultImplementation=*/"return true;"
    >,
    InterfaceMethod<
      "Returns true if reduction order must be deterministic.",
      "bool", "isReductionDeterministic", (ins), /*methodBody=*/"",
      /*defaultImplementation=*/"return false;"
    >,
    InterfaceMethod<
      "Returns allowed quantization domain attributes for this operation.",
      "::llvm::SmallVector<::mlir::iree_compiler::IREE::LaserVLA::VLA::QuantDomainAttr>",
      "getAllowedQuantDomains", (ins)
    >,
    InterfaceMethod<
      "Returns estimated active memory footprint (inputs + weights + outputs) in bytes.",
      "int64_t", "getMemoryFootprintBytes", (ins)
    >,
  ];
}

//===----------------------------------------------------------------------===//
// 2. LaserSchedulableOpInterface
//===----------------------------------------------------------------------===//

def LaserSchedulableOpInterface : OpInterface<"LaserSchedulableOpInterface"> {
  let cppNamespace = "::mlir::iree_compiler::IREE::LaserVLA";
  let description = [{
    Timely-Dataflow logical epoch and 4-channel lane scheduling interface.
  }];

  let methods = [
    InterfaceMethod<
      "Returns the LogicalEpochAttr attached to this op, or nullptr.",
      "::mlir::iree_compiler::IREE::LaserVLA::Sched::LogicalEpochAttr",
      "getLogicalEpoch", (ins)
    >,
    InterfaceMethod<
      "Sets the LogicalEpochAttr on this op.",
      "void", "setLogicalEpoch",
      (ins "::mlir::iree_compiler::IREE::LaserVLA::Sched::LogicalEpochAttr":$epoch)
    >,
    InterfaceMethod<
      "Returns the assigned HAL lane kind (IO | Decode | Compute | Action).",
      "::mlir::iree_compiler::IREE::LaserVLA::LaneKind", "getLaneKind", (ins)
    >,
    InterfaceMethod<
      "Returns true if this op is invariant across iterative solver steps.",
      "bool", "isLoopInvariantInSolver", (ins)
    >,
    InterfaceMethod<
      "Returns L2/DMA prefetch lead steps (>= 0).",
      "int32_t", "getPrefetchLeadSteps", (ins), /*methodBody=*/"",
      /*defaultImplementation=*/"return 0;"
    >,
    InterfaceMethod<
      "Returns stream chunking factor C in {1, 2, 4}.",
      "int32_t", "getChunkFactor", (ins), /*methodBody=*/"",
      /*defaultImplementation=*/"return 1;"
    >,
  ];
}

//===----------------------------------------------------------------------===//
// 3. LaserStateHazardOpInterface
//===----------------------------------------------------------------------===//

def LaserStateHazardOpInterface : OpInterface<"LaserStateHazardOpInterface"> {
  let cppNamespace = "::mlir::iree_compiler::IREE::LaserVLA";
  let description = [{
    Persistent state region hazard ordering (RAW / WAR / WAW, commit/retire).
  }];

  let methods = [
    InterfaceMethod<
      "Returns state region SSA values read by this operation.",
      "::llvm::SmallVector<::mlir::Value>", "getStateRegionsRead", (ins)
    >,
    InterfaceMethod<
      "Returns state region SSA values written by this operation.",
      "::llvm::SmallVector<::mlir::Value>", "getStateRegionsWritten", (ins)
    >,
    InterfaceMethod<
      "Returns primary memory hazard class (RAW | WAR | WAW).",
      "::mlir::iree_compiler::IREE::LaserVLA::HazardKind", "getHazardKind", (ins)
    >,
    InterfaceMethod<
      "Returns logical commit epoch timestamp (>= 0).",
      "int64_t", "getCommitEpoch", (ins), /*methodBody=*/"",
      /*defaultImplementation=*/"return 0;"
    >,
    InterfaceMethod<
      "Returns logical retire epoch timestamp (>= 0).",
      "int64_t", "getRetireEpoch", (ins), /*methodBody=*/"",
      /*defaultImplementation=*/"return 0;"
    >,
  ];
}

//===----------------------------------------------------------------------===//
// 4. LaserHalKernelCandidateInterface
//===----------------------------------------------------------------------===//

def LaserHalKernelCandidateInterface : OpInterface<"LaserHalKernelCandidateInterface"> {
  let cppNamespace = "::mlir::iree_compiler::IREE::LaserVLA";
  let description = [{
    SM120 microkernel candidate enumeration and Pareto selection binding.
  }];

  let methods = [
    InterfaceMethod<
      "Returns Pareto-optimal KernelCandidateAttr entries for this op.",
      "::llvm::SmallVector<::mlir::iree_compiler::IREE::LaserVLA::HAL::KernelCandidateAttr>",
      "getKernelCandidates", (ins)
    >,
    InterfaceMethod<
      "Returns the selected KernelCandidateAttr, or std::nullopt if unselected.",
      "::std::optional<::mlir::iree_compiler::IREE::LaserVLA::HAL::KernelCandidateAttr>",
      "getSelectedKernelCandidate", (ins)
    >,
    InterfaceMethod<
      "Binds the winning KernelCandidateAttr onto this op.",
      "void", "setSelectedCandidate",
      (ins "::mlir::iree_compiler::IREE::LaserVLA::HAL::KernelCandidateAttr":$candidate)
    >,
  ];
}

#endif // IREE_DIALECT_LASERVLA_INTERFACES
