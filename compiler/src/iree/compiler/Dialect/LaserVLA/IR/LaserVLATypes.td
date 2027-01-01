// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_DIALECT_LASERVLA_TYPES
#define IREE_DIALECT_LASERVLA_TYPES

include "iree/compiler/Dialect/LaserVLA/IR/LaserVLABase.td"
include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.td"

//===----------------------------------------------------------------------===//
// laser_state Types
//===----------------------------------------------------------------------===//

def StateRegionType : TypeDef<LaserState_Dialect, "StateRegion"> {
  let mnemonic = "region";
  let summary = "Persistent state region with static shape, element type, ring layout, and window.";
  let parameters = (ins
    ArrayRefParameter<"int64_t">:$shape,
    "Type":$elementType,
    "::mlir::iree_compiler::IREE::LaserVLA::State::RingLayoutKind":$layout,
    "int64_t":$window_len
  );
  let assemblyFormat = "`<` `[` $shape `]` `,` $elementType `,` $layout `,` `window` `=` $window_len `>`";
}

//===----------------------------------------------------------------------===//
// laser_hal Types
//===----------------------------------------------------------------------===//

def ArenaSliceType : TypeDef<LaserHal_Dialect, "ArenaSlice"> {
  let mnemonic = "arena_slice";
  let summary = "Statically packed slice within a pre-allocated VRAM arena slab.";
  let parameters = (ins
    "::mlir::iree_compiler::IREE::LaserVLA::HAL::ArenaKind":$arena_kind,
    "int64_t":$offset_bytes,
    "int64_t":$size_bytes,
    "int64_t":$alignment
  );
  let assemblyFormat = "`<` $arena_kind `,` `offset` `=` $offset_bytes `,` `size` `=` $size_bytes `,` `align` `=` $alignment `>`";
}

#endif // IREE_DIALECT_LASERVLA_TYPES
