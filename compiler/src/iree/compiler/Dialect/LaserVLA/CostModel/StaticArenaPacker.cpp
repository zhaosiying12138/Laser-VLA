// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/CostModel/StaticArenaPacker.h"

#include <algorithm>

namespace mlir::iree_compiler::IREE::LaserVLA {

static int64_t alignUp(int64_t val, int64_t align) {
  int64_t a = std::max<int64_t>(256, align);
  return ((val + a - 1) / a) * a;
}

LogicalResult BudgetBroker::validateBudget(int64_t peakVramBytes,
                                           int64_t vramBudgetBytes,
                                           Operation *diagnosticOp) {
  if (peakVramBytes > vramBudgetBytes) {
    if (diagnosticOp) {
      diagnosticOp->emitError()
          << "CapacityError (CE-1): PeakVRAM (" << peakVramBytes
          << " bytes) exceeds vram_budget_bytes (" << vramBudgetBytes
          << " bytes)";
    }
    return failure();
  }
  return success();
}

ArenaPackResult StaticArenaPacker::pack(llvm::ArrayRef<ArenaAllocationReq> reqs,
                                        bool doubleBufferSession) {
  ArenaPackResult out;
  llvm::SmallVector<ArenaAllocationReq> transients;
  llvm::SmallVector<ArenaAllocationReq> multiReaders;

  for (const auto &r : reqs) {
    int64_t sz = alignUp(std::max<int64_t>(0, r.size_bytes), r.alignment);
    if (sz == 0) {
      continue;
    }
    if (r.arena_kind == ArenaKind::TransientArena) {
      transients.push_back(r);
      continue;
    }
    if (r.arena_kind == ArenaKind::MultiReaderSlot) {
      multiReaders.push_back(r);
      continue;
    }
    PackedArenaEntry entry;
    entry.buffer_name = r.buffer_name;
    entry.arena_kind = r.arena_kind;
    entry.size_bytes = sz;
    entry.alignment = std::max<int64_t>(256, r.alignment);
    entry.first_use = r.first_use;
    entry.last_use = r.last_use;

    if (r.arena_kind == ArenaKind::ConstantBank) {
      entry.offset_bytes = out.constant_bank_bytes;
      out.constant_bank_bytes += sz;
    } else if (r.arena_kind == ArenaKind::SessionArena) {
      entry.offset_bytes = out.session_arena_bytes;
      out.session_arena_bytes += sz;
    }
    out.entries.push_back(std::move(entry));
  }

  auto packIntervalGroup = [&](llvm::SmallVector<ArenaAllocationReq> &items,
                               ArenaKind kind, int64_t &outPeakBytes) {
    std::sort(items.begin(), items.end(),
              [](const ArenaAllocationReq &a, const ArenaAllocationReq &b) {
                if (a.first_use != b.first_use) {
                  return a.first_use < b.first_use;
                }
                return a.size_bytes > b.size_bytes;
              });

    struct ExactInterval {
      int64_t offset;
      int64_t end;
      int64_t first_use;
      int64_t last_use;
    };
    llvm::SmallVector<ExactInterval> exactPlaced;

    for (const auto &r : items) {
      int64_t align = std::max<int64_t>(256, r.alignment);
      int64_t sz = alignUp(r.size_bytes, align);

      llvm::SmallVector<std::pair<int64_t, int64_t>> busy;
      for (const auto &p : exactPlaced) {
        if (!(p.last_use < r.first_use || r.last_use < p.first_use)) {
          busy.push_back({p.offset, p.end});
        }
      }
      std::sort(busy.begin(), busy.end());

      int64_t candidateOffset = 0;
      for (const auto &b : busy) {
        int64_t aligned = alignUp(candidateOffset, align);
        if (aligned + sz <= b.first) {
          candidateOffset = aligned;
          break;
        }
        candidateOffset = std::max(candidateOffset, b.second);
      }
      candidateOffset = alignUp(candidateOffset, align);
      exactPlaced.push_back(
          {candidateOffset, candidateOffset + sz, r.first_use, r.last_use});
      outPeakBytes = std::max(outPeakBytes, candidateOffset + sz);

      PackedArenaEntry entry;
      entry.buffer_name = r.buffer_name;
      entry.arena_kind = kind;
      entry.offset_bytes = candidateOffset;
      entry.size_bytes = sz;
      entry.alignment = align;
      entry.first_use = r.first_use;
      entry.last_use = r.last_use;
      out.entries.push_back(std::move(entry));
    }
  };

  packIntervalGroup(transients, ArenaKind::TransientArena,
                    out.transient_arena_bytes);
  packIntervalGroup(multiReaders, ArenaKind::MultiReaderSlot,
                    out.multi_reader_slot_bytes);

  if (doubleBufferSession) {
    out.session_arena_bytes *= 2;
  }

  out.peak_vram_bytes = out.constant_bank_bytes + out.transient_arena_bytes +
                        out.multi_reader_slot_bytes + out.session_arena_bytes;
  return out;
}

} // namespace mlir::iree_compiler::IREE::LaserVLA
