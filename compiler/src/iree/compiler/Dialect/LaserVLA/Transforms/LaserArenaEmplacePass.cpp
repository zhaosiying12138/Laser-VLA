// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALTypes.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/LoweredDispatchPlan.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/BitVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Pass/Pass.h"

#include <algorithm>
#include <limits>

namespace mlir::iree_compiler::IREE::LaserVLA {

#define GEN_PASS_DEF_LASERARENAEMPLACEPASS
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h.inc"

namespace {

static int64_t align256(int64_t val) { return ((val + 255) / 256) * 256; }

struct LaserArenaEmplacePass
    : public impl::LaserArenaEmplacePassBase<LaserArenaEmplacePass> {
  using LaserArenaEmplacePassBase::LaserArenaEmplacePassBase;
  void finishPlan(ModuleOp moduleOp) {
    if (!planOutPath.empty() && failed(emitSubmittedPlan(moduleOp, planOutPath, quantTier,
                                                        enablePdl, batchSize, gpuSpec)))
      signalPassFailure();
  }
  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    if (moduleOp->hasAttr("iree.consteval")) return;
    MLIRContext *ctx = &getContext();
    OpBuilder builder(ctx);

    // Inspect HAL steady-state hal.device.queue.alloca / dealloca ops inside
    // public/private functions (not initializers). Replace them with subspans
    // of a single module-level StaticArena buffer allocated once at init.
    SmallVector<IREE::HAL::DeviceQueueAllocaOp> allocas;
    SmallVector<IREE::HAL::DeviceQueueDeallocaOp> deallocas;
    moduleOp.walk([&](IREE::Util::FuncOp funcOp) {
      funcOp.walk([&](IREE::HAL::DeviceQueueAllocaOp op) {
        allocas.push_back(op);
      });
    });

    // A forwarded temporary may retain only a deallocation. Preserve both
    // queue edges, but reserve no physical arena space for a dead buffer.
    for (auto alloc : allocas) {
      if (!llvm::all_of(alloc.getResult().getUsers(), [](Operation *op) {
            return isa<IREE::HAL::DeviceQueueDeallocaOp>(op);
          })) continue;
      for (Operation *op : llvm::make_early_inc_range(alloc.getResult().getUsers())) {
        auto dealloc = cast<IREE::HAL::DeviceQueueDeallocaOp>(op);
        builder.setInsertionPoint(dealloc);
        IREE::HAL::DeviceQueueBarrierOp::create(
            builder, dealloc.getLoc(), dealloc.getDevice(), dealloc.getQueueAffinity(),
            dealloc.getWaitFence(), dealloc.getSignalFence(),
            IREE::HAL::ExecuteFlagBitfield::None);
        dealloc.erase();
      }
      builder.setInsertionPoint(alloc);
      IREE::HAL::DeviceQueueBarrierOp::create(
          builder, alloc.getLoc(), alloc.getDevice(), alloc.getQueueAffinity(),
          alloc.getWaitFence(), alloc.getSignalFence(),
          IREE::HAL::ExecuteFlagBitfield::None);
      alloc.erase();
    }
    allocas.clear();
    moduleOp.walk([&](IREE::Util::FuncOp fn) {
      fn.walk([&](IREE::HAL::DeviceQueueAllocaOp op) { allocas.push_back(op); });
      fn.walk([&](IREE::HAL::DeviceQueueDeallocaOp op) { deallocas.push_back(op); });
    });
    if (allocas.empty() && deallocas.empty()) {
      moduleOp->setAttr("laser.steady_state_malloc_count",
                        builder.getI64IntegerAttr(0));
      finishPlan(moduleOp);
      return;
    }

    // A dynamic allocation cannot be replaced by an offset into a fixed
    // arena. Never erase its deallocation and report a zero-allocation plan.
    for (auto alloc : allocas) {
      APInt size;
      if (!matchPattern(alloc.getResultSize(), m_ConstantInt(&size)) ||
          size.isNegative() || size.getSExtValue() > INT64_MAX - 255) {
        alloc.emitError("static arena requires a bounded constant allocation size");
        signalPassFailure();
        return;
      }
    }
    for (auto dealloc : deallocas) {
      if (!dealloc.getBuffer().getDefiningOp<IREE::HAL::DeviceQueueAllocaOp>()) {
        dealloc.emitError("cannot prove ownership of deallocated arena buffer");
        signalPassFailure();
        return;
      }
    }
    int64_t linearArenaBytes = 0;
    int64_t totalArenaBytes = 0;

    struct PlacedArenaSlot {
      IREE::HAL::DeviceQueueAllocaOp allocaOp;
      int64_t offset = 0;
      int64_t alignedSz = 0;
      int64_t firstGpuOrd = 0;
      int64_t lastGpuOrd = std::numeric_limits<int64_t>::max();
      SmallVector<Value> gpuWaitFences;
      SmallVector<Value> doneFences;
      bool reusableAfterEnd = false;
    };

    SmallVector<std::pair<IREE::HAL::DeviceQueueAllocaOp, int64_t>>
        staticAllocas;

    // Pack steady-state allocas per Util::FuncOp with greedy interval-graph
    // offset reuse guarded by both program order and HAL fence causality.
    int64_t funcBaseOffset = 0;
    moduleOp.walk([&](IREE::Util::FuncOp funcOp) {
      SmallVector<IREE::HAL::DeviceQueueAllocaOp> funcAllocas;
      llvm::DenseMap<Operation *, int64_t> opOrder;
      llvm::DenseMap<Value, SmallVector<Value>> fenceAdj;
      llvm::DenseMap<Value, int32_t> fenceId;
      int64_t ord = 0;

      auto getFenceId = [&](Value f) -> int32_t {
        auto [it, inserted] =
            fenceId.try_emplace(f, static_cast<int32_t>(fenceId.size()));
        return it->second;
      };
      auto addFenceEdge = [&](Value src, Value dst) {
        if (src && dst && src != dst) {
          (void)getFenceId(src);
          (void)getFenceId(dst);
          fenceAdj[src].push_back(dst);
        }
      };

      funcOp.walk<WalkOrder::PreOrder>([&](Operation *op) {
        opOrder[op] = ord++;
        if (auto a = dyn_cast<IREE::HAL::DeviceQueueAllocaOp>(op)) {
          funcAllocas.push_back(a);
          addFenceEdge(a.getWaitFence(), a.getSignalFence());
        } else if (auto d = dyn_cast<IREE::HAL::DeviceQueueDeallocaOp>(op)) {
          addFenceEdge(d.getWaitFence(), d.getSignalFence());
        } else if (auto b = dyn_cast<IREE::HAL::DeviceQueueBarrierOp>(op)) {
          addFenceEdge(b.getWaitFence(), b.getSignalFence());
        } else if (auto e = dyn_cast<IREE::HAL::DeviceQueueExecuteOp>(op)) {
          addFenceEdge(e.getWaitFence(), e.getSignalFence());
        } else if (auto ei =
                       dyn_cast<IREE::HAL::DeviceQueueExecuteIndirectOp>(op)) {
          addFenceEdge(ei.getWaitFence(), ei.getSignalFence());
        } else if (auto c = dyn_cast<IREE::HAL::DeviceQueueCopyOp>(op)) {
          addFenceEdge(c.getWaitFence(), c.getSignalFence());
        } else if (auto f = dyn_cast<IREE::HAL::DeviceQueueFillOp>(op)) {
          addFenceEdge(f.getWaitFence(), f.getSignalFence());
        } else if (auto r = dyn_cast<IREE::HAL::DeviceQueueReadOp>(op)) {
          addFenceEdge(r.getWaitFence(), r.getSignalFence());
        } else if (auto w = dyn_cast<IREE::HAL::DeviceQueueWriteOp>(op)) {
          addFenceEdge(w.getWaitFence(), w.getSignalFence());
        } else if (auto j = dyn_cast<IREE::HAL::FenceJoinOp>(op)) {
          for (Value f : j.getFences()) {
            addFenceEdge(f, j.getResult());
          }
        }
      });

      const size_t numFences = fenceId.size();
      llvm::DenseMap<Value, llvm::BitVector> reachCache;
      auto getReachableSet = [&](Value src) -> const llvm::BitVector & {
        auto it = reachCache.find(src);
        if (it != reachCache.end()) return it->second;
        llvm::BitVector bits(numFences);
        auto srcIt = fenceId.find(src);
        if (srcIt != fenceId.end()) {
          bits.set(srcIt->second);
          SmallVector<Value> worklist{src};
          while (!worklist.empty()) {
            Value cur = worklist.pop_back_val();
            auto adjIt = fenceAdj.find(cur);
            if (adjIt == fenceAdj.end()) continue;
            for (Value nxt : adjIt->second) {
              int32_t id = fenceId[nxt];
              if (!bits.test(id)) {
                bits.set(id);
                worklist.push_back(nxt);
              }
            }
          }
        }
        return reachCache.try_emplace(src, std::move(bits)).first->second;
      };

      auto reachesFence = [&](Value src, Value dst) -> bool {
        if (!src || !dst) return false;
        if (src == dst) return true;
        auto idIt = fenceId.find(dst);
        if (idIt == fenceId.end()) return false;
        return getReachableSet(src).test(idIt->second);
      };

      SmallVector<PlacedArenaSlot> slots;
      for (auto allocaOp : funcAllocas) {
        APInt sz;
        if (!matchPattern(allocaOp.getResultSize(), m_ConstantInt(&sz))) {
          continue;
        }
        int64_t alignedSz = align256(std::max<int64_t>(1, sz.getSExtValue()));
        linearArenaBytes += alignedSz;

        PlacedArenaSlot info;
        info.allocaOp = allocaOp;
        info.alignedSz = alignedSz;
        info.firstGpuOrd = std::numeric_limits<int64_t>::max();
        info.lastGpuOrd = opOrder[allocaOp];

        bool escapes = (allocaOp->getParentOfType<LoopLikeOpInterface>() !=
                        nullptr);
        bool hasDealloca = false;

        // Transitively trace buffer values & command buffers consuming them.
        llvm::DenseSet<Value> seenVals;
        SmallVector<Value> valQueue{allocaOp.getResult()};
        seenVals.insert(allocaOp.getResult());

        auto recordGpuQueueOp = [&](Operation *qOp, Value wFence, Value sFence,
                                    bool isDealloca) {
          int64_t qOrd = opOrder[qOp];
          if (qOp->getParentOfType<LoopLikeOpInterface>() != nullptr) {
            escapes = true;
          }
          info.firstGpuOrd = std::min(info.firstGpuOrd, qOrd);
          info.lastGpuOrd = std::max(info.lastGpuOrd, qOrd);
          if (wFence) info.gpuWaitFences.push_back(wFence);
          if (isDealloca) {
            hasDealloca = true;
            if (sFence) info.doneFences.push_back(sFence);
          }
        };

        while (!valQueue.empty()) {
          Value v = valQueue.pop_back_val();
          for (Operation *u : v.getUsers()) {
            if (isa<IREE::Util::ReturnOp, IREE::Util::GlobalStoreOp,
                    IREE::HAL::BufferViewCreateOp>(u)) {
              escapes = true;
            } else if (auto d =
                           dyn_cast<IREE::HAL::DeviceQueueDeallocaOp>(u)) {
              recordGpuQueueOp(u, d.getWaitFence(), d.getSignalFence(), true);
            } else if (auto e = dyn_cast<IREE::HAL::DeviceQueueExecuteOp>(u)) {
              recordGpuQueueOp(u, e.getWaitFence(), e.getSignalFence(), false);
            } else if (auto ei =
                           dyn_cast<IREE::HAL::DeviceQueueExecuteIndirectOp>(
                               u)) {
              recordGpuQueueOp(u, ei.getWaitFence(), ei.getSignalFence(),
                               false);
            } else if (auto c = dyn_cast<IREE::HAL::DeviceQueueCopyOp>(u)) {
              recordGpuQueueOp(u, c.getWaitFence(), c.getSignalFence(), false);
            } else if (auto f = dyn_cast<IREE::HAL::DeviceQueueFillOp>(u)) {
              recordGpuQueueOp(u, f.getWaitFence(), f.getSignalFence(), false);
            } else if (auto r = dyn_cast<IREE::HAL::DeviceQueueReadOp>(u)) {
              recordGpuQueueOp(u, r.getWaitFence(), r.getSignalFence(), false);
            } else if (auto w = dyn_cast<IREE::HAL::DeviceQueueWriteOp>(u)) {
              recordGpuQueueOp(u, w.getWaitFence(), w.getSignalFence(), false);
            } else if (isa<IREE::HAL::BufferSubspanOp>(u)) {
              for (Value res : u->getResults()) {
                if (seenVals.insert(res).second) valQueue.push_back(res);
              }
            } else {
              // Follow command_buffer operands if this op records into a cmdBuf.
              for (Value opnd : u->getOperands()) {
                if (isa<IREE::HAL::CommandBufferType>(opnd.getType())) {
                  if (seenVals.insert(opnd).second) valQueue.push_back(opnd);
                }
              }
              for (Value res : u->getResults()) {
                if (isa<IREE::HAL::BufferType>(res.getType()) &&
                    seenVals.insert(res).second) {
                  valQueue.push_back(res);
                }
              }
            }
          }
        }

        if (info.firstGpuOrd == std::numeric_limits<int64_t>::max()) {
          info.firstGpuOrd = opOrder[allocaOp];
        }
        if (info.gpuWaitFences.empty() && allocaOp.getWaitFence()) {
          info.gpuWaitFences.push_back(allocaOp.getWaitFence());
        }
        if (escapes || !hasDealloca || info.doneFences.empty()) {
          info.lastGpuOrd = std::numeric_limits<int64_t>::max();
          info.reusableAfterEnd = false;
        } else {
          info.reusableAfterEnd = true;
        }
        slots.push_back(std::move(info));
      }

      llvm::sort(slots, [](const PlacedArenaSlot &a,
                           const PlacedArenaSlot &b) {
        if (a.firstGpuOrd != b.firstGpuOrd) {
          return a.firstGpuOrd < b.firstGpuOrd;
        }
        return a.alignedSz > b.alignedSz;
      });

      int64_t funcPeakBytes = 0;
      SmallVector<PlacedArenaSlot> placed;
      for (PlacedArenaSlot &cur : slots) {
        SmallVector<std::pair<int64_t, int64_t>> blocked;
        for (const PlacedArenaSlot &p : placed) {
          bool strictlyAfter = false;
          if (p.reusableAfterEnd && p.lastGpuOrd < cur.firstGpuOrd) {
            bool allWaitReachable = true;
            for (Value pf : p.doneFences) {
              for (Value cf : cur.gpuWaitFences) {
                if (!reachesFence(pf, cf)) {
                  allWaitReachable = false;
                  break;
                }
              }
              if (!allWaitReachable) break;
            }
            strictlyAfter = allWaitReachable;
          }
          if (!strictlyAfter) {
            blocked.push_back({p.offset, p.offset + p.alignedSz});
          }
        }
        llvm::sort(blocked);
        int64_t cand = 0;
        for (auto [bStart, bEnd] : blocked) {
          if (cand + cur.alignedSz <= bStart) {
            break;
          }
          if (cand < bEnd) {
            cand = align256(bEnd);
          }
        }
        cur.offset = cand;
        funcPeakBytes = std::max(funcPeakBytes, cand + cur.alignedSz);
        placed.push_back(cur);
        staticAllocas.push_back({cur.allocaOp, funcBaseOffset + cur.offset});
      }
      funcBaseOffset += align256(funcPeakBytes);
    });
    totalArenaBytes = funcBaseOffset;

    if (staticAllocas.empty() || totalArenaBytes <= 0) {
      moduleOp->setAttr("laser.steady_state_malloc_count",
                        builder.getI64IntegerAttr(0));
      finishPlan(moduleOp);
      return;
    }

    // Create module-level immutable StaticTransientArena global + initializer
    // that allocates the entire TransientArena slab ONCE at module init.
    std::string arenaGlobalName = "__laser_static_transient_arena";
    auto bufferTy = IREE::HAL::BufferType::get(ctx);
    builder.setInsertionPointToStart(moduleOp.getBody());
    auto globalOp = IREE::Util::GlobalOp::create(
        builder, moduleOp.getLoc(), arenaGlobalName, /*isMutable=*/false,
        bufferTy);
    globalOp.setPrivate();

    auto initOp = IREE::Util::InitializerOp::create(builder, moduleOp.getLoc());
    Block *initBlock = initOp.addEntryBlock();
    builder.setInsertionPointToStart(initBlock);
    Location loc = moduleOp.getLoc();
    Value devZero = arith::ConstantIndexOp::create(builder, loc, 0);
    Value dev = IREE::HAL::DevicesGetOp::create(
        builder, loc, IREE::HAL::DeviceType::get(ctx), devZero);
    Value allocator =
        IREE::HAL::DeviceAllocatorOp::create(builder, loc, dev).getResult();
    Value queueAffinity = arith::ConstantIntOp::create(builder, loc, -1, 64);
    auto memType = IREE::HAL::MemoryTypeBitfield::DeviceVisible |
                   IREE::HAL::MemoryTypeBitfield::DeviceLocal;
    auto bufUsage = IREE::HAL::BufferUsageBitfield::TransferSource |
                    IREE::HAL::BufferUsageBitfield::TransferTarget |
                    IREE::HAL::BufferUsageBitfield::DispatchStorageRead |
                    IREE::HAL::BufferUsageBitfield::DispatchStorageWrite;
    Value memTypeVal = IREE::HAL::MemoryTypeOp::create(
        builder, loc, builder.getI32Type(), memType);
    Value usageVal = IREE::HAL::BufferUsageOp::create(
        builder, loc, builder.getI32Type(), bufUsage);
    Value arenaSizeVal =
        arith::ConstantIndexOp::create(builder, loc, totalArenaBytes);
    Value arenaBuf = IREE::HAL::AllocatorAllocateOp::create(
        builder, loc, bufferTy, allocator, queueAffinity, memTypeVal, usageVal,
        arenaSizeVal);
    globalOp.createStoreOp(loc, arenaBuf, builder);
    IREE::Util::ReturnOp::create(builder, loc);

    // Replace each steady-state hal.device.queue.alloca with:
    //   hal.buffer.subspan + hal.device.queue.barrier
    for (auto [allocaOp, offset] : staticAllocas) {
      builder.setInsertionPoint(allocaOp);
      Location opLoc = allocaOp.getLoc();
      Value arenaLoad =
          globalOp.createLoadOp(opLoc, builder).getLoadedGlobalValue();
      Value offsetVal = arith::ConstantIndexOp::create(builder, opLoc, offset);
      Value subspan = IREE::HAL::BufferSubspanOp::create(
          builder, opLoc, bufferTy, arenaLoad, offsetVal,
          allocaOp.getResultSize());
      IREE::HAL::DeviceQueueBarrierOp::create(
          builder, opLoc, allocaOp.getDevice(), allocaOp.getQueueAffinity(),
          allocaOp.getWaitFence(), allocaOp.getSignalFence(),
          IREE::HAL::ExecuteFlagBitfield::None);
      allocaOp.replaceAllUsesWith(subspan);
      allocaOp.erase();
    }

    // Replace every hal.device.queue.dealloca with hal.device.queue.barrier
    for (auto deallocaOp : deallocas) {
      builder.setInsertionPoint(deallocaOp);
      IREE::HAL::DeviceQueueBarrierOp::create(
          builder, deallocaOp.getLoc(), deallocaOp.getDevice(),
          deallocaOp.getQueueAffinity(), deallocaOp.getWaitFence(),
          deallocaOp.getSignalFence(), IREE::HAL::ExecuteFlagBitfield::None);
      deallocaOp.erase();
    }

    moduleOp->setAttr("laser.emplaced_linear_arena_bytes",
                      builder.getI64IntegerAttr(linearArenaBytes));
    moduleOp->setAttr("laser.emplaced_static_arena_bytes",
                      builder.getI64IntegerAttr(totalArenaBytes));
    moduleOp->setAttr("laser.steady_state_malloc_count",
                      builder.getI64IntegerAttr(0));
    finishPlan(moduleOp);
  }
};

} // namespace
} // namespace mlir::iree_compiler::IREE::LaserVLA
