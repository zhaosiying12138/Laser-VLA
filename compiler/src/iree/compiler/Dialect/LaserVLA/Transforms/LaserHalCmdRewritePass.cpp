// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLADialect.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAOps.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringMap.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::IREE::LaserVLA {

#define GEN_PASS_DEF_LASERHALCMDREWRITEPASS
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h.inc"

namespace {

struct CmdFuncMeta {
  std::string kernelSpec;
  int32_t channelId = 2; // HAL_CH_COMPUTE
  int32_t enablePdl = 0;
  int32_t numInputs = 0;
  int32_t numOutputs = 0;
  IREE::Util::FuncOp funcOp;
};

// Stream materializes transient host-call results into external storage. While
// the allocations still have distinct SSA identities, prove the temporary has
// no reads other than the matched copies. Stream may reuse a single allocation
// for many independent commands; validate *every* user before changing any.
using CopyOp = IREE::HAL::CommandBufferCopyBufferOp;
using AllocaOp = IREE::HAL::DeviceQueueAllocaOp;
using BarrierOp = IREE::HAL::CommandBufferExecutionBarrierOp;

struct OutputTransfer {
  HAL::CmdDispatchOp dispatch;
  unsigned binding;
  CopyOp copy;
  int64_t start;
  int64_t len;
};

struct DispatchForwardGroup {
  HAL::CmdDispatchOp dispatch;
  BarrierOp afterBarrier;
  Value dst;
  SmallVector<OutputTransfer, 2> transfers;
};

static int64_t constantSize(Value v) {
  APInt x;
  return matchPattern(v, m_ConstantInt(&x)) ? x.getSExtValue() : -1;
}

static bool validDestination(Value src, Value dst, HAL::CmdDispatchOp dispatch) {
  auto a = src.getDefiningOp<AllocaOp>();
  auto b = dst.getDefiningOp<AllocaOp>();
  if (!a || !b || a.getDevice() != b.getDevice() ||
      a.getBufferUsage() != b.getBufferUsage() ||
      a.getMemoryTypes() != b.getMemoryTypes() ||
      b->getBlock() != dispatch->getBlock() || !b->isBeforeInBlock(dispatch) ||
      llvm::is_contained(dispatch.getBindingBuffers(), dst))
    return false;
  // Earlier aliases (including subspans and indirect bindings) can invalidate
  // the proof even if the base allocation doesn't occur in the input list.
  for (Operation *user : dst.getUsers()) {
    if (user->getBlock() != dispatch->getBlock()) return false;
    if (dispatch->isBeforeInBlock(user)) continue;
    if (!isa<HAL::CmdDispatchOp, CopyOp>(user)) return false;
  }
  return true;
}

static void subtractRange(SmallVectorImpl<std::pair<int64_t, int64_t>> &ranges,
                          int64_t covStart, int64_t covLen) {
  if (covLen <= 0 || covStart < 0) return;
  int64_t covEnd = covStart + covLen;
  SmallVector<std::pair<int64_t, int64_t>, 4> next;
  for (auto [s, e] : ranges) {
    if (covEnd <= s || covStart >= e) {
      next.push_back({s, e});
    } else {
      if (covStart > s) next.push_back({s, covStart});
      if (covEnd < e) next.push_back({covEnd, e});
    }
  }
  ranges.assign(next.begin(), next.end());
}

static int64_t forwardPrivateResults(ModuleOp module) {
  llvm::DenseMap<Value, SmallVector<DispatchForwardGroup, 2>> bySource;
  SmallVector<Value, 16> sourceOrder;
  module.walk([&](HAL::CmdDispatchOp dispatch) {
    if (dispatch->getParentOfType<IREE::Util::InitializerOp>()) return;
    auto buffers = dispatch.getBindingBuffers();
    auto offsets = dispatch.getBindingOffsets();
    auto lengths = dispatch.getBindingLengths();
    unsigned first = dispatch.getNumInputs();
    if (offsets.size() != buffers.size() || lengths.size() != buffers.size() ||
        first > buffers.size() || dispatch.getNumOutputs() != buffers.size() - first)
      return;
    // Accept just the contiguous block of copies between two identical HAL
    // barriers. Deleting the second empty barrier preserves the dependency.
    auto before = dyn_cast_or_null<BarrierOp>(dispatch->getNextNode());
    if (!before || before.getCommandBuffer() != dispatch.getCommandBuffer()) return;
    Operation *next = before->getNextNode();
    SmallVector<CopyOp> copies;
    while (auto copy = dyn_cast_or_null<CopyOp>(next)) {
      if (copy.getCommandBuffer() != dispatch.getCommandBuffer() ||
          copy.getFlags() != IREE::HAL::CopyFlagBitfield::None) return;
      copies.push_back(copy);
      next = next->getNextNode();
    }
    auto after = dyn_cast_or_null<BarrierOp>(next);
    if (copies.empty() || !after || after.getCommandBuffer() != before.getCommandBuffer() ||
        before->getAttrDictionary() != after->getAttrDictionary() ||
        copies.size() != buffers.size() - first) return;
    // A single temporary and a single distinct destination, with identical
    // ranges, covers both ordinary and packed multi-output dispatches.
    Value src = copies.front().getSourceBuffer();
    Value dst = copies.front().getTargetBuffer();
    if (!validDestination(src, dst, dispatch) ||
        llvm::is_contained(buffers.take_front(first), src)) return;
    const int64_t srcSize = constantSize(src.getDefiningOp<AllocaOp>().getResultSize());
    const int64_t dstSize = constantSize(dst.getDefiningOp<AllocaOp>().getResultSize());
    if (srcSize <= 0 || dstSize <= 0) return;
    SmallVector<OutputTransfer, 2> matches;
    for (unsigned i = first; i < buffers.size(); ++i) {
      if (buffers[i] != src) return;
      const int64_t start = constantSize(offsets[i]);
      const int64_t len = constantSize(lengths[i]);
      if (start < 0 || len <= 0 || start > std::min(srcSize, dstSize) - len) return;
      for (unsigned j = first; j < i; ++j) {
        const int64_t other = constantSize(offsets[j]);
        if (start < other + constantSize(lengths[j]) && other < start + len) return;
      }
      auto match = llvm::find_if(copies, [&](CopyOp copy) {
        return copy.getSourceBuffer() == src && copy.getTargetBuffer() == dst &&
               copy.getSourceOffset() == offsets[i] && copy.getTargetOffset() == offsets[i] &&
               copy.getLength() == lengths[i];
      });
      if (match == copies.end()) return;
      matches.push_back({dispatch, i, *match, start, len});
    }
    if (!bySource.count(src)) sourceOrder.push_back(src);
    bySource[src].push_back({dispatch, after, dst, std::move(matches)});
  });

  int64_t forwarded = 0;
  llvm::SmallDenseSet<Value, 16> forwardedSources;
  llvm::SmallDenseSet<Value, 16> forwardedTargets;
  for (Value src : sourceOrder) {
    if (forwardedTargets.contains(src)) continue;
    auto &groups = bySource[src];
    Block *blk = src.getDefiningOp()->getBlock();
    bool allInBlock = llvm::all_of(src.getUsers(), [&](Operation *user) {
      return user->getBlock() == blk &&
             isa<HAL::CmdDispatchOp, CopyOp, IREE::HAL::DeviceQueueDeallocaOp>(user);
    });
    if (!allInBlock) continue;

    llvm::SmallDenseSet<Operation *, 8> covered;
    for (const auto &g : groups) {
      covered.insert(g.dispatch);
      for (const auto &x : g.transfers) covered.insert(x.copy);
    }
    bool allCovered = llvm::all_of(src.getUsers(), [&](Operation *user) {
      return covered.contains(user) || isa<IREE::HAL::DeviceQueueDeallocaOp>(user);
    });

    auto applyGroup = [&](DispatchForwardGroup &g) {
      for (auto &x : g.transfers) {
        x.dispatch.getBindingBuffersMutable().slice(x.binding, 1).assign(g.dst);
        x.copy.erase();
        ++forwarded;
      }
      g.afterBarrier.erase();
      forwardedSources.insert(src);
      forwardedTargets.insert(g.dst);
    };

    if (allCovered) {
      bool dstSafe = llvm::all_of(groups, [&](const DispatchForwardGroup &g) {
        return !forwardedSources.contains(g.dst);
      });
      if (dstSafe) {
        for (auto &g : groups) applyGroup(g);
        continue;
      }
    }

    // Per-window kill-before-use check in reverse block order: if src is
    // overwritten (by an unforwarded writer) or deallocated before any read,
    // this dispatch can write directly into dst without disturbing other
    // independent reuses of the same temporary AllocaOp.
    llvm::SmallDenseSet<Operation *, 8> forwardedDispatches;
    for (auto it = groups.rbegin(); it != groups.rend(); ++it) {
      auto &g = *it;
      if (g.dispatch->getBlock() != blk || forwardedSources.contains(g.dst))
        continue;
      SmallVector<std::pair<int64_t, int64_t>, 4> liveRanges;
      for (const auto &x : g.transfers)
        liveRanges.push_back({x.start, x.start + x.len});
      bool safe = true;
      for (Operation *cur = g.afterBarrier->getNextNode();
           cur && !liveRanges.empty(); cur = cur->getNextNode()) {
        if (auto dealloc = dyn_cast<IREE::HAL::DeviceQueueDeallocaOp>(cur)) {
          if (dealloc.getBuffer() == src) {
            liveRanges.clear();
            break;
          }
        } else if (auto copy = dyn_cast<CopyOp>(cur)) {
          if (copy.getSourceBuffer() == src) {
            safe = false;
            break;
          }
          if (copy.getTargetBuffer() == src) {
            subtractRange(liveRanges, constantSize(copy.getTargetOffset()),
                          constantSize(copy.getLength()));
          }
        } else if (auto d2 = dyn_cast<HAL::CmdDispatchOp>(cur)) {
          auto bufs = d2.getBindingBuffers();
          unsigned nin = d2.getNumInputs();
          if (llvm::is_contained(bufs.take_front(nin), src)) {
            safe = false;
            break;
          }
          if (!forwardedDispatches.contains(d2)) {
            auto offs = d2.getBindingOffsets();
            auto lens = d2.getBindingLengths();
            for (unsigned i = nin; i < bufs.size(); ++i) {
              if (bufs[i] == src)
                subtractRange(liveRanges, constantSize(offs[i]),
                              constantSize(lens[i]));
            }
          }
        }
      }
      if (safe && liveRanges.empty()) {
        forwardedDispatches.insert(g.dispatch);
        applyGroup(g);
      }
    }
  }
  return forwarded;
}

struct LaserHalCmdRewritePass
    : public impl::LaserHalCmdRewritePassBase<LaserHalCmdRewritePass> {
  using LaserHalCmdRewritePassBase::LaserHalCmdRewritePassBase;

  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    OpBuilder builder(&getContext());
    if (moduleOp->hasAttr("iree.consteval")) {
      moduleOp->setAttr("laser.hal_cmd_dispatches",
                        builder.getI64IntegerAttr(0));
      moduleOp->setAttr("laser.iree_llvmgpu_ptx_dispatches",
                        builder.getI64IntegerAttr(0));
      return;
    }

    llvm::StringMap<CmdFuncMeta> cmdMetaMap;
    for (auto funcOp : moduleOp.getOps<IREE::Util::FuncOp>()) {
      StringRef name = funcOp.getSymName();
      if (!name.starts_with("__laser_hal_cmd_")) {
        continue;
      }
      CmdFuncMeta meta;
      meta.funcOp = funcOp;
      if (auto spec = funcOp->getAttrOfType<StringAttr>("laser_hal.kernel_spec")) {
        meta.kernelSpec = spec.getValue().str();
      } else {
        meta.kernelSpec = name.str();
      }
      if (auto ch = funcOp->getAttrOfType<IntegerAttr>("laser_hal.channel_id")) {
        meta.channelId = static_cast<int32_t>(ch.getInt());
      }
      if (auto pdl = funcOp->getAttrOfType<IntegerAttr>("laser_hal.enable_pdl")) {
        meta.enablePdl = static_cast<int32_t>(pdl.getInt());
      }
      if (auto nin = funcOp->getAttrOfType<IntegerAttr>("laser_hal.num_inputs")) {
        meta.numInputs = static_cast<int32_t>(nin.getInt());
      }
      if (auto nout =
              funcOp->getAttrOfType<IntegerAttr>("laser_hal.num_outputs")) {
        meta.numOutputs = static_cast<int32_t>(nout.getInt());
      }
      cmdMetaMap[name] = std::move(meta);
    }

    int64_t rewrittenCalls = 0;
    if (!cmdMetaMap.empty()) {
      SmallVector<IREE::Util::CallOp> callsToRewrite;
      moduleOp.walk([&](IREE::Util::CallOp callOp) {
        if (cmdMetaMap.count(callOp.getCallee())) {
          callsToRewrite.push_back(callOp);
        }
      });

      for (IREE::Util::CallOp callOp : callsToRewrite) {
        auto it = cmdMetaMap.find(callOp.getCallee());
        if (it == cmdMetaMap.end()) {
          continue;
        }
        const CmdFuncMeta &meta = it->second;
        ValueRange operands = callOp.getOperands();
        if (operands.empty() || ((operands.size() - 1) % 4) != 0) {
          callOp.emitError(
              "unexpected operand layout on @__laser_hal_cmd_* call");
          signalPassFailure();
          return;
        }
        Value cmdBuf = operands[0];
        SmallVector<Value> buffers;
        SmallVector<Value> offsets;
        SmallVector<Value> lengths;
        for (size_t i = 1; i < operands.size(); i += 4) {
          buffers.push_back(operands[i + 1]);
          offsets.push_back(operands[i + 2]);
          lengths.push_back(operands[i + 3]);
        }

        builder.setInsertionPoint(callOp);
        HAL::CmdDispatchOp::create(
            builder, callOp.getLoc(), cmdBuf,
            builder.getI32IntegerAttr(meta.channelId),
            builder.getStringAttr(meta.kernelSpec),
            builder.getI32IntegerAttr(meta.enablePdl),
            builder.getI32IntegerAttr(meta.numInputs),
            builder.getI32IntegerAttr(meta.numOutputs), buffers, offsets,
            lengths);
        callOp.erase();
        rewrittenCalls++;
      }

      for (auto &kv : cmdMetaMap) {
        if (kv.second.funcOp && kv.second.funcOp->use_empty()) {
          kv.second.funcOp->erase();
        }
      }
    }

    moduleOp->setAttr("laser.forwarded_output_copies",
                      builder.getI64IntegerAttr(forwardPrivateResults(moduleOp)));
    int64_t ptxExecCount = 0;
    int64_t ptxInitExecCount = 0;
    std::string ptxNames;
    for (auto execOp : moduleOp.getOps<IREE::HAL::ExecutableOp>()) {
      bool usedInRuntime = false;
      if (auto uses = SymbolTable::getSymbolUses(execOp, moduleOp)) {
        for (const SymbolTable::SymbolUse &use : *uses) {
          if (!use.getUser()->getParentOfType<IREE::Util::InitializerOp>()) {
            usedInRuntime = true;
            break;
          }
        }
      } else {
        usedInRuntime = true;
      }
      if (usedInRuntime) {
        ptxExecCount++;
        if (!ptxNames.empty()) ptxNames += ", ";
        ptxNames += "@" + execOp.getSymName().str();
      } else {
        ptxInitExecCount++;
      }
    }
    moduleOp->setAttr("laser.hal_cmd_dispatches",
                      builder.getI64IntegerAttr(rewrittenCalls));
    moduleOp->setAttr("laser.iree_llvmgpu_ptx_dispatches",
                      builder.getI64IntegerAttr(ptxExecCount + ptxInitExecCount));
    moduleOp->setAttr("laser.iree_llvmgpu_ptx_init_execs",
                      builder.getI64IntegerAttr(ptxInitExecCount));

    if (forbidLlvmgpuPtx && (ptxExecCount + ptxInitExecCount) > 0) {
      moduleOp.emitError()
          << "forbid-llvmgpu-ptx violation: "
          << (ptxExecCount + ptxInitExecCount)
          << " IREE LLVMGPU PTX hal.executable(s) survived lowering: ["
          << ptxNames << "]";
      signalPassFailure();
    }
  }
};

} // namespace
} // namespace mlir::iree_compiler::IREE::LaserVLA
