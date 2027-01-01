// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_DIALECT_LASERVLA_STATE_OPS
#define IREE_DIALECT_LASERVLA_STATE_OPS

include "iree/compiler/Dialect/LaserVLA/IR/LaserVLABase.td"
include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.td"
include "iree/compiler/Dialect/LaserVLA/IR/LaserVLATypes.td"
include "iree/compiler/Dialect/LaserVLA/IR/LaserInterfaces.td"

//===----------------------------------------------------------------------===//
// laser_state.alloc_region
//===----------------------------------------------------------------------===//

def LaserState_AllocRegionOp : LaserState_Op<"alloc_region", [
    DeclareOpInterfaceMethods<LaserStateHazardOpInterface>,
  ]> {
  let summary = "Allocates a persistent state region (MirroredRingBuffer or MultiSegmentRing).";
  let arguments = (ins
    StrAttr:$region_name,
    RingLayoutKindAttr:$layout,
    I64Attr:$window_len,
    I64Attr:$elem_bytes
  );
  let results = (outs StateRegionType:$region);

  let assemblyFormat = [{
    $region_name `layout` `=` $layout `window` `=` $window_len `elem_bytes` `=` $elem_bytes
    `->` type($region) attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// laser_state.read_view
//===----------------------------------------------------------------------===//

def LaserState_ReadViewOp : LaserState_Op<"read_view", [
    DeclareOpInterfaceMethods<LaserStateHazardOpInterface>,
  ]> {
  let summary = "Reads a contiguous view from a persistent state region (RAW hazard).";
  let arguments = (ins
    StateRegionType:$region,
    I64Attr:$epoch_step,
    HazardKindAttr:$hazard
  );
  let results = (outs AnyRankedTensor:$view);

  let assemblyFormat = [{
    $region `:` type($region) `->` type($view)
    `step` `=` $epoch_step `hazard` `=` $hazard attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// laser_state.staged_write
//===----------------------------------------------------------------------===//

def LaserState_StagedWriteOp : LaserState_Op<"staged_write", [
    DeclareOpInterfaceMethods<LaserStateHazardOpInterface>,
  ]> {
  let summary = "Stages a write into a MirroredRingBuffer shadow cell before commit (WAR/WAW).";
  let arguments = (ins
    StateRegionType:$region,
    AnyRankedTensor:$value,
    I64Attr:$epoch_step,
    HazardKindAttr:$hazard
  );
  let results = (outs StateRegionType:$updated_region);

  let assemblyFormat = [{
    $value `into` $region `:` type($value) `,` type($region) `->` type($updated_region)
    `step` `=` $epoch_step `hazard` `=` $hazard attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// laser_state.commit
//===----------------------------------------------------------------------===//

def LaserState_CommitOp : LaserState_Op<"commit", [
    DeclareOpInterfaceMethods<LaserStateHazardOpInterface, ["getCommitEpoch"]>,
  ]> {
  let summary = "Atomically commits StepMetaCell pointer at t_commit.";
  let arguments = (ins
    StateRegionType:$region,
    I64Attr:$step_id,
    I64Attr:$t_commit
  );
  let results = (outs StateRegionType:$committed_region);

  let assemblyFormat = [{
    $region `:` type($region) `->` type($committed_region)
    `step_id` `=` $step_id `t_commit` `=` $t_commit attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// laser_state.rollback
//===----------------------------------------------------------------------===//

def LaserState_RollbackOp : LaserState_Op<"rollback", [
    DeclareOpInterfaceMethods<LaserStateHazardOpInterface>,
  ]> {
  let summary = "O(1) rollback of an uncommitted StagedCommit on a MirroredRingBuffer.";
  let arguments = (ins
    StateRegionType:$region,
    I64Attr:$step_id
  );
  let results = (outs StateRegionType:$restored_region);

  let assemblyFormat = [{
    $region `:` type($region) `->` type($restored_region)
    `step_id` `=` $step_id attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// laser_state.retire
//===----------------------------------------------------------------------===//

def LaserState_RetireOp : LaserState_Op<"retire", [
    DeclareOpInterfaceMethods<LaserStateHazardOpInterface, ["getRetireEpoch"]>,
  ]> {
  let summary = "Marks t_retire >= max_{r in R(u)} t_done(r) so the slot can be overwritten.";
  let arguments = (ins
    StateRegionType:$region,
    I64Attr:$t_retire
  );
  let results = (outs);

  let assemblyFormat = [{
    $region `:` type($region) `t_retire` `=` $t_retire attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// laser_state.ring_segments
//===----------------------------------------------------------------------===//

def LaserState_RingSegmentsOp : LaserState_Op<"ring_segments", [
    DeclareOpInterfaceMethods<LaserStateHazardOpInterface>,
  ]> {
  let summary = "Extracts RingSegmentDesc physical segment descriptors for zero-copy split attention.";
  let arguments = (ins
    StateRegionType:$region,
    I32Attr:$max_segments
  );
  let results = (outs AnyRankedTensor:$segment_descs);

  let assemblyFormat = [{
    $region `:` type($region) `->` type($segment_descs)
    `max_segments` `=` $max_segments attr-dict
  }];
}

#endif // IREE_DIALECT_LASERVLA_STATE_OPS
