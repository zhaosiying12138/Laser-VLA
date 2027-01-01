// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_DIALECT_LASERVLA_HAL_OPS
#define IREE_DIALECT_LASERVLA_HAL_OPS

include "iree/compiler/Dialect/LaserVLA/IR/LaserVLABase.td"
include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.td"
include "iree/compiler/Dialect/LaserVLA/IR/LaserVLATypes.td"
include "iree/compiler/Dialect/LaserVLA/IR/LaserInterfaces.td"

//===----------------------------------------------------------------------===//
// laser_hal.custom_dispatch
//===----------------------------------------------------------------------===//

def LaserHal_CustomDispatchOp : LaserHal_Op<"custom_dispatch", [
    AttrSizedOperandSegments,
    DeclareOpInterfaceMethods<LaserSchedulableOpInterface>,
    DeclareOpInterfaceMethods<LaserHalKernelCandidateInterface>,
  ]> {
  let summary = "SM120 custom kernel dispatch carrying provenance, launch hints, and PDL flag.";
  let description = [{
    Lowered via LowerLaserHalPass along two clean ABI paths:
      - Path A (exec_mode == device_only): lowers to LLVMGPU hal.executable.source +
        hal.command_buffer.dispatch.
      - Path B (exec_mode == host_assisted | megakernel): lowers via
        VMConversionDialectInterface to vm.import @laser_hal.custom_dispatch.
  }];

  let arguments = (ins
    StrAttr:$kernel_id,
    KernelProvenanceAttr:$provenance,
    ExecModeKindAttr:$exec_mode,
    QuantDomainAttr:$quant_domain,
    LaneKindAttr:$lane,
    DenseI32ArrayAttr:$grid_xyz,
    DenseI32ArrayAttr:$block_xyz,
    I32Attr:$shared_mem_bytes,
    BoolAttr:$enable_pdl,
    OptionalAttr<LogicalEpochAttr>:$epoch,
    OptionalAttr<ArrayAttr>:$candidates,
    OptionalAttr<KernelCandidateAttr>:$selected_candidate,
    Variadic<AnyType>:$inputs,
    Variadic<AnyType>:$outputs
  );
  let results = (outs Variadic<AnyType>:$results);

  let assemblyFormat = [{
    $kernel_id
    (`ins` `(` $inputs^ `:` type($inputs) `)`)?
    (`outs` `(` $outputs^ `:` type($outputs) `)`)?
    (`->` type($results)^)?
    `mode` `=` $exec_mode `lane` `=` $lane `pdl` `=` $enable_pdl
    prop-dict attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// laser_hal.arena_bind
//===----------------------------------------------------------------------===//

def LaserHal_ArenaBindOp : LaserHal_Op<"arena_bind", []> {
  let summary = "Binds an ArenaSlice inside ConstantBank/TransientArena/MultiReaderSlot/SessionArena.";
  let arguments = (ins
    StrAttr:$buffer_name,
    ArenaKindAttr:$arena_kind,
    I64Attr:$offset_bytes,
    I64Attr:$size_bytes,
    I64Attr:$alignment
  );
  let results = (outs ArenaSliceType:$slice);

  let assemblyFormat = [{
    $buffer_name `->` type($slice)
    `kind` `=` $arena_kind `offset` `=` $offset_bytes
    `size` `=` $size_bytes `align` `=` $alignment
    attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// laser_hal.l2_prefetch
//===----------------------------------------------------------------------===//

def LaserHal_L2PrefetchOp : LaserHal_Op<"l2_prefetch", []> {
  let summary = "Asynchronous L2 cache prefetch on HAL_CH_IO or HAL_CH_DECODE.";
  let arguments = (ins
    AnyType:$buffer_or_tensor,
    I64Attr:$bytes,
    LaneKindAttr:$lane,
    I32Attr:$lead_steps
  );
  let results = (outs);

  let assemblyFormat = [{
    $buffer_or_tensor `:` type($buffer_or_tensor)
    `bytes` `=` $bytes `lane` `=` $lane `lead` `=` $lead_steps
    attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// laser_hal.cmd_dispatch
//===----------------------------------------------------------------------===//

def LaserHal_CmdDispatchOp : LaserHal_Op<"cmd_dispatch", [
    AttrSizedOperandSegments,
  ]> {
  let summary = "HAL command-buffer recorded SM120 dispatch lowered to @laser_hal.cmd_dispatch.";
  let arguments = (ins
    AnyType:$command_buffer,
    I32Attr:$channel_id,
    StrAttr:$kernel_spec,
    I32Attr:$enable_pdl,
    I32Attr:$num_inputs,
    I32Attr:$num_outputs,
    Variadic<AnyType>:$binding_buffers,
    Variadic<Index>:$binding_offsets,
    Variadic<Index>:$binding_lengths
  );
  let results = (outs);

  let assemblyFormat = [{
    $kernel_spec `cmd` `(` $command_buffer `:` type($command_buffer) `)`
    `ch` `=` $channel_id `pdl` `=` $enable_pdl
    `ins` `=` $num_inputs `outs` `=` $num_outputs
    (`bufs` `(` $binding_buffers^ `:` type($binding_buffers) `)`)?
    (`offs` `(` $binding_offsets^ `)`)?
    (`lens` `(` $binding_lengths^ `)`)?
    prop-dict attr-dict
  }];
}

#endif // IREE_DIALECT_LASERVLA_HAL_OPS
