// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_DIALECT_LASERVLA_BASE
#define IREE_DIALECT_LASERVLA_BASE

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Four Cooperating Laser-VLA Dialects:
//   1. vla          (VlaDialect)
//   2. laser_sched  (LaserSchedDialect)
//   3. laser_state  (LaserStateDialect)
//   4. laser_hal    (LaserHalDialect)
//===----------------------------------------------------------------------===//

def Vla_Dialect : Dialect {
  let name = "vla";
  let cppNamespace = "::mlir::iree_compiler::IREE::LaserVLA::VLA";
  let summary = "High-level unified Vision-Language-Action structural dialect.";
  let description = [{
    Defines high-level algebraic and iterative solver loop abstractions
    (iterative ODE/flow-matching loops, static parameter indexing, typed
    quantization domain transitions, and producer-side epilogue fusion).
  }];
  let useDefaultAttributePrinterParser = 1;
}

def LaserSched_Dialect : Dialect {
  let name = "laser_sched";
  let cppNamespace = "::mlir::iree_compiler::IREE::LaserVLA::Sched";
  let summary = "Timely-Dataflow 4-lane scheduling and fusion dialect.";
  let description = [{
    Represents Timely-Dataflow logical epochs (s, t, k, l), 4-channel lane
    assignments (IO | Decode | Compute | Action), fused stage regions,
    port-level event edges, vector-clock static bus wires, persistent
    megakernel regions, and orthogonal PDL cascades.
  }];
  let useDefaultAttributePrinterParser = 1;
}

def LaserState_Dialect : Dialect {
  let name = "laser_state";
  let cppNamespace = "::mlir::iree_compiler::IREE::LaserVLA::State";
  let summary = "Persistent state, mirrored ring, and hazard dialect.";
  let description = [{
    Represents persistent state regions, mirrored ring buffers (2xW with
    StepMetaCell/StagedCommit), multi-segment rings, and explicit RAW/WAR/WAW
    hazard ordering primitives.
  }];
  let useDefaultAttributePrinterParser = 1;
  let useDefaultTypePrinterParser = 1;
}

def LaserHal_Dialect : Dialect {
  let name = "laser_hal";
  let cppNamespace = "::mlir::iree_compiler::IREE::LaserVLA::HAL";
  let summary = "SM120 HAL dispatch, static arena, and provenance dialect.";
  let description = [{
    Represents SM120 custom kernel dispatches, static arena slab bindings
    (ConstantBank, TransientArena, MultiReaderSlot, SessionArena), async L2
    cache prefetch, and cross-framework kernel provenance metadata.
  }];
  let useDefaultAttributePrinterParser = 1;
  let useDefaultTypePrinterParser = 1;
}

//===----------------------------------------------------------------------===//
// Base Op / Attr / Type Classes
//===----------------------------------------------------------------------===//

class Vla_Op<string mnemonic, list<Trait> traits = []> :
    Op<Vla_Dialect, mnemonic, traits>;

class LaserSched_Op<string mnemonic, list<Trait> traits = []> :
    Op<LaserSched_Dialect, mnemonic, traits>;

class LaserState_Op<string mnemonic, list<Trait> traits = []> :
    Op<LaserState_Dialect, mnemonic, traits>;

class LaserHal_Op<string mnemonic, list<Trait> traits = []> :
    Op<LaserHal_Dialect, mnemonic, traits>;

#endif // IREE_DIALECT_LASERVLA_BASE
