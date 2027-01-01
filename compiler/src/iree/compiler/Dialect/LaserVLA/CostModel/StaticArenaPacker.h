// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_DIALECT_LASERVLA_COSTMODEL_STATICARENAPACKER_H_
#define IREE_COMPILER_DIALECT_LASERVLA_COSTMODEL_STATICARENAPACKER_H_

#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/Operation.h"

#include <cstdint>
#include <string>

namespace mlir::iree_compiler::IREE::LaserVLA {

struct ArenaAllocationReq {
  std::string buffer_name;
  ArenaKind arena_kind = ArenaKind::TransientArena;
  int64_t size_bytes = 0;
  int64_t alignment = 256;
  int64_t first_use = 0;
  int64_t last_use = 0;
};

struct PackedArenaEntry {
  std::string buffer_name;
  ArenaKind arena_kind = ArenaKind::TransientArena;
  int64_t offset_bytes = 0;
  int64_t size_bytes = 0;
  int64_t alignment = 256;
  int64_t first_use = 0;
  int64_t last_use = 0;
};

struct ArenaPackResult {
  int64_t constant_bank_bytes = 0;
  int64_t transient_arena_bytes = 0;
  int64_t multi_reader_slot_bytes = 0;
  int64_t session_arena_bytes = 0;
  int64_t peak_vram_bytes = 0;
  llvm::SmallVector<PackedArenaEntry> entries;
};

class BudgetBroker {
public:
  static LogicalResult validateBudget(int64_t peakVramBytes,
                                      int64_t vramBudgetBytes,
                                      Operation *diagnosticOp = nullptr);
};

class StaticArenaPacker {
public:
  /// Interval-graph [first_use, last_use] greedy first-fit packing with
  /// 256-byte alignment across all 4 StaticArenas.
  static ArenaPackResult pack(llvm::ArrayRef<ArenaAllocationReq> reqs,
                              bool doubleBufferSession = true);
};

} // namespace mlir::iree_compiler::IREE::LaserVLA

#endif // IREE_COMPILER_DIALECT_LASERVLA_COSTMODEL_STATICARENAPACKER_H_
