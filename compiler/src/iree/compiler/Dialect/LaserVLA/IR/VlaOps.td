// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_DIALECT_LASERVLA_VLA_OPS
#define IREE_DIALECT_LASERVLA_VLA_OPS

include "iree/compiler/Dialect/LaserVLA/IR/LaserVLABase.td"
include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.td"
include "iree/compiler/Dialect/LaserVLA/IR/LaserInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/LoopLikeInterface.td"

//===----------------------------------------------------------------------===//
// vla.iterative_solver_loop
//===----------------------------------------------------------------------===//

def Vla_IterativeSolverLoopOp : Vla_Op<"iterative_solver_loop", [
    AttrSizedOperandSegments,
    SingleBlockImplicitTerminator<"IREE::LaserVLA::VLA::YieldOp">,
    DeclareOpInterfaceMethods<LoopLikeOpInterface, [
      "isDefinedOutsideOfLoop",
      "getLoopRegions",
      "getLoopInductionVars",
      "getLoopLowerBounds",
      "getLoopUpperBounds",
      "getLoopSteps",
      "getInitsMutable",
      "getRegionIterArgs",
      "getLoopResults",
      "getYieldedValuesMutable",
      "getStaticTripCount",
    ]>,
    DeclareOpInterfaceMethods<VlaOpContractInterface>,
    DeclareOpInterfaceMethods<LaserSchedulableOpInterface>,
  ]> {
  let summary = "Iterative ODE / flow-matching solver loop with explicit invariant and variant inputs.";
  let description = [{
    Represents K iterative denoising or flow-matching ODE steps using either
    `euler` or `midpoint` integration. Distinguishes loop-invariant prefix
    context operands from step-variant state iter_args so LicmVlaPass and
    StateLiftPass operate purely on structural SSA contracts.
  }];

  let arguments = (ins
    I64Attr:$num_steps,
    F32Attr:$dt,
    IntegratorKindAttr:$integrator,
    Variadic<AnyType>:$invariants,
    Variadic<AnyType>:$init_args,
    OptionalAttr<LogicalEpochAttr>:$epoch
  );
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{
    `steps` `=` $num_steps `,` `dt` `=` $dt `,` `integrator` `=` $integrator
    (`invariants` `(` $invariants^ `:` type($invariants) `)`)?
    (`init` `(` $init_args^ `:` type($init_args) `)`)?
    $body
    prop-dict attr-dict-with-keyword
    (`:` type($results)^)?
  }];

  let hasVerifier = 1;
}

def Vla_YieldOp : Vla_Op<"yield", [
    HasParent<"IREE::LaserVLA::VLA::IterativeSolverLoopOp">,
    Pure,
    ReturnLike,
    Terminator,
  ]> {
  let summary = "Terminator for vla.iterative_solver_loop.";
  let arguments = (ins Variadic<AnyType>:$operands);
  let builders = [OpBuilder<(ins), [{ build($_builder, $_state, ::mlir::ValueRange{}); }]>];
  let assemblyFormat = "($operands^ `:` type($operands))? attr-dict";
}

//===----------------------------------------------------------------------===//
// vla.indexed_param_select
//===----------------------------------------------------------------------===//

def Vla_IndexedParamSelectOp : Vla_Op<"indexed_param_select", [
    Pure,
    DeclareOpInterfaceMethods<VlaOpContractInterface>,
  ]> {
  let summary = "Static compile-time lookup into a parameter table.";
  let description = [{
    Selects a slice along axis 0 from an immutable parameter table using a
    compile-time constant index. Folded into ConstantBank by LaserConstantFoldPass.
  }];

  let arguments = (ins
    AnyRankedTensor:$table,
    I64Attr:$index
  );
  let results = (outs AnyRankedTensor:$result);

  let assemblyFormat = [{
    $table `[` $index `]` attr-dict `:` type($table) `->` type($result)
  }];
}

//===----------------------------------------------------------------------===//
// vla.quant_cast
//===----------------------------------------------------------------------===//

def Vla_QuantCastOp : Vla_Op<"quant_cast", [
    Pure,
    DeclareOpInterfaceMethods<VlaOpContractInterface>,
  ]> {
  let summary = "Typed quantization domain transition (e.g., BF16 <-> MXFP8/NVFP4).";
  let arguments = (ins
    AnyRankedTensor:$input,
    QuantDomainAttr:$src_domain,
    QuantDomainAttr:$dst_domain
  );
  let results = (outs AnyRankedTensor:$result);

  let assemblyFormat = [{
    $input `:` type($input) `->` type($result)
    `from` $src_domain `to` $dst_domain attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// vla.epilogue_fuse
//===----------------------------------------------------------------------===//

def Vla_EpilogueFuseOp : Vla_Op<"epilogue_fuse", [
    Pure,
    DeclareOpInterfaceMethods<VlaOpContractInterface>,
    DeclareOpInterfaceMethods<LaserHalKernelCandidateInterface>,
  ]> {
  let summary = "Producer-side epilogue binding (GEMM/Norm + Activation + Quant).";
  let arguments = (ins
    AnyRankedTensor:$input,
    Optional<AnyRankedTensor>:$aux,
    QuantDomainAttr:$quant_domain,
    EpilogueKindAttr:$epilogue,
    OptionalAttr<ArrayAttr>:$candidates,
    OptionalAttr<KernelCandidateAttr>:$selected_candidate
  );
  let results = (outs AnyRankedTensor:$result);

  let assemblyFormat = [{
    $input (`,` $aux^ `:` type($aux))? `:` type($input) `->` type($result)
    `domain` $quant_domain `epilogue` $epilogue
    prop-dict attr-dict
  }];
}

#endif // IREE_DIALECT_LASERVLA_VLA_OPS
