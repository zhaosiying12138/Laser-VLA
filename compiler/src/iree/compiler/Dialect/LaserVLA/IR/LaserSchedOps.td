// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_DIALECT_LASERVLA_SCHED_OPS
#define IREE_DIALECT_LASERVLA_SCHED_OPS

include "iree/compiler/Dialect/LaserVLA/IR/LaserVLABase.td"
include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.td"
include "iree/compiler/Dialect/LaserVLA/IR/LaserInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"

//===----------------------------------------------------------------------===//
// laser_sched.stage_region
//===----------------------------------------------------------------------===//

def LaserSched_StageRegionOp : LaserSched_Op<"stage_region", [
    SingleBlockImplicitTerminator<"IREE::LaserVLA::Sched::YieldOp">,
    DeclareOpInterfaceMethods<LaserSchedulableOpInterface>,
    DeclareOpInterfaceMethods<LaserHalKernelCandidateInterface>,
  ]> {
  let summary = "Fused compute stage region with promoted escape-value results.";
  let description = [{
    Encapsulates a fused subgraph obeying the 5 fusion preconditions and 4 hard
    boundaries. Intermediate values with external consumers are promoted as
    explicit region yield results allocated in TransientArena. Maintains
    bidirectional provenance (orig_op_ids <-> stage_id).
  }];

  let arguments = (ins
    StrAttr:$stage_id,
    LaneKindAttr:$lane,
    OptionalAttr<LogicalEpochAttr>:$epoch,
    OptionalAttr<ArrayAttr>:$orig_op_ids,
    OptionalAttr<ArrayAttr>:$candidates,
    OptionalAttr<KernelCandidateAttr>:$selected_candidate,
    OptionalAttr<ResourceSliceAttr>:$resource_slice
  );
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{
    $stage_id `lane` `=` $lane
    $body
    prop-dict attr-dict-with-keyword
    `:` type($results)
  }];
}

//===----------------------------------------------------------------------===//
// laser_sched.mega_kernel_region
//===----------------------------------------------------------------------===//

def LaserSched_MegaKernelRegionOp : LaserSched_Op<"mega_kernel_region", [
    SingleBlockImplicitTerminator<"IREE::LaserVLA::Sched::YieldOp">,
    DeclareOpInterfaceMethods<LaserSchedulableOpInterface>,
    DeclareOpInterfaceMethods<LaserHalKernelCandidateInterface>,
  ]> {
  let summary = "Persistent descriptor-ring megakernel region fitting inside L2_usable.";
  let description = [{
    Lifts consecutive solver stages whose active working set W_set <= L2_usable
    into a persistent descriptor-ring region with 4-bank SRAM reuse and
    flush+ack -> Mailbox -> bypass L1 barrier markers.
  }];

  let arguments = (ins
    StrAttr:$region_id,
    I64Attr:$working_set_bytes,
    I32Attr:$num_steps,
    I32Attr:$sram_banks,
    BoolAttr:$bypass_l1_mailbox,
    OptionalAttr<LogicalEpochAttr>:$epoch,
    OptionalAttr<ArrayAttr>:$candidates,
    OptionalAttr<KernelCandidateAttr>:$selected_candidate
  );
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{
    $region_id `w_set` `=` $working_set_bytes `,` `steps` `=` $num_steps
    $body
    prop-dict attr-dict-with-keyword
    `:` type($results)
  }];
}

def LaserSched_YieldOp : LaserSched_Op<"yield", [
    Pure,
    ReturnLike,
    Terminator,
  ]> {
  let summary = "Terminator for laser_sched.stage_region and laser_sched.mega_kernel_region.";
  let arguments = (ins Variadic<AnyType>:$operands);
  let builders = [OpBuilder<(ins), [{ build($_builder, $_state, ::mlir::ValueRange{}); }]>];
  let assemblyFormat = "($operands^ `:` type($operands))? attr-dict";
}

//===----------------------------------------------------------------------===//
// laser_sched.event_edge
//===----------------------------------------------------------------------===//

def LaserSched_EventEdgeOp : LaserSched_Op<"event_edge", []> {
  let summary = "Cross-lane port-level t_ready(port) synchronization token.";
  let arguments = (ins
    StrAttr:$src_stage,
    StrAttr:$dst_stage,
    LaneKindAttr:$src_lane,
    LaneKindAttr:$dst_lane,
    F64Attr:$t_ready_us,
    F64Attr:$t_start_us,
    I32Attr:$event_id
  );
  let results = (outs I1:$token);

  let assemblyFormat = [{
    $src_stage `(` $src_lane `)` `->` $dst_stage `(` $dst_lane `)`
    `ready` `=` $t_ready_us `start` `=` $t_start_us `event` `=` $event_id
    `->` type($token) attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// laser_sched.static_bus_wire
//===----------------------------------------------------------------------===//

def LaserSched_StaticBusWireOp : LaserSched_Op<"static_bus_wire", []> {
  let summary = "Vector-clock-tagged cross-lane bus wire (pruned by transitive reduction).";
  let arguments = (ins
    I32Attr:$src_stage_id,
    I32Attr:$dst_stage_id,
    I32Attr:$epoch_id,
    DenseI32ArrayAttr:$vector_clock,
    BoolAttr:$pruned
  );
  let results = (outs I1:$wire_token);

  let assemblyFormat = [{
    $src_stage_id `->` $dst_stage_id `epoch` `=` $epoch_id
    `vc` `=` $vector_clock `pruned` `=` $pruned
    `->` type($wire_token) attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// laser_sched.pdl_cascade
//===----------------------------------------------------------------------===//

def LaserSched_PdlCascadeOp : LaserSched_Op<"pdl_cascade", []> {
  let summary = "Orthogonal SM120 Programmatic Dependent Launch cascade edge.";
  let arguments = (ins
    StrAttr:$producer_dispatch,
    StrAttr:$consumer_dispatch,
    I32Attr:$channel_id,
    BoolAttr:$enabled
  );
  let results = (outs I1:$pdl_token);

  let assemblyFormat = [{
    $producer_dispatch `->` $consumer_dispatch `channel` `=` $channel_id
    `enabled` `=` $enabled `->` type($pdl_token) attr-dict
  }];
}

#endif // IREE_DIALECT_LASERVLA_SCHED_OPS
