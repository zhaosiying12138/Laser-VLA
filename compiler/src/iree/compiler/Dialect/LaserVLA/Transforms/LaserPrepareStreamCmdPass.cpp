// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/StaticFlow.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/Stream/IR/StreamDialect.h"
#include "iree/compiler/Dialect/Stream/IR/StreamOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/DenseSet.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::IREE::LaserVLA {

#define GEN_PASS_DEF_LASERORDERFLOWINITSPASS
#define GEN_PASS_DEF_LASERPREPARESTREAMCMDPASS
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h.inc"

namespace {

struct LaserOrderFlowInitsPass
    : public impl::LaserOrderFlowInitsPassBase<LaserOrderFlowInitsPass> {
  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    if (moduleOp->hasAttr("iree.consteval")) return;
    struct InitInfo {
      IREE::Util::InitializerOp op;
      bool hasLaserCmd = false;
      llvm::DenseSet<StringRef> storedGlobals;
      llvm::DenseSet<StringRef> loadedGlobals;
    };
    SmallVector<InitInfo> infos;
    for (Operation &op : moduleOp.getBody()->getOperations()) {
      auto initOp = dyn_cast<IREE::Util::InitializerOp>(&op);
      if (!initOp) continue;
      InitInfo info;
      info.op = initOp;
      initOp.walk([&](Operation *inner) {
        if (auto callOp = dyn_cast<mlir::CallOpInterface>(inner)) {
          if (auto sym = dyn_cast<SymbolRefAttr>(callOp.getCallableForCallee())) {
            if (sym.getRootReference().getValue().starts_with("__laser_hal_cmd_")) {
              info.hasLaserCmd = true;
            }
          }
        }
        if (auto storeOp = dyn_cast<IREE::Util::GlobalStoreOpInterface>(inner)) {
          info.storedGlobals.insert(storeOp.getGlobalName());
        } else if (auto loadOp =
                       dyn_cast<IREE::Util::GlobalLoadOpInterface>(inner)) {
          info.loadedGlobals.insert(loadOp.getGlobalName());
        }
      });
      infos.push_back(std::move(info));
    }

    // Move each @__laser_hal_cmd_* initializer after subsequent independent
    // non-laser initializers so Stream's SimplifyGlobalAccesses forwards all
    // parameter loads cleanly before ScheduleExecution partitions async calls.
    for (int64_t i = static_cast<int64_t>(infos.size()) - 1; i >= 0; --i) {
      if (!infos[i].hasLaserCmd) continue;
      Operation *anchor = nullptr;
      for (size_t j = static_cast<size_t>(i) + 1; j < infos.size(); ++j) {
        bool conflict = false;
        for (StringRef g : infos[i].storedGlobals) {
          if (infos[j].loadedGlobals.contains(g)) {
            conflict = true;
            break;
          }
        }
        for (StringRef g : infos[i].loadedGlobals) {
          if (infos[j].storedGlobals.contains(g)) {
            conflict = true;
            break;
          }
        }
        if (conflict) break;
        if (!infos[j].hasLaserCmd) {
          anchor = infos[j].op.getOperation();
        }
      }
      if (anchor) {
        infos[i].op->moveAfter(anchor);
      }
    }

    // Unroll scf.for loops with large command chains (> 16 flow.call ops) after
    // LowerLaserHalPass has emitted formal metrics and ExecutionPlan JSON, so
    // upstream IREE Stream ElideTimepoints (DFX::Solver maxIterations=32) never
    // overflows on long loop-carried timepoint dependency rings.
    SmallVector<scf::ForOp> longLoops;
    moduleOp.walk([&](scf::ForOp loop) {
      if (loop->getParentOfType<IREE::Util::InitializerOp>()) return;
      APInt lbInt, ubInt, stepInt;
      if (!matchPattern(loop.getLowerBound(), m_ConstantInt(&lbInt)) ||
          !matchPattern(loop.getUpperBound(), m_ConstantInt(&ubInt)) ||
          !matchPattern(loop.getStep(), m_ConstantInt(&stepInt)) ||
          stepInt.sle(0) || ubInt.sle(lbInt)) {
        return;
      }
      int64_t trips =
          (ubInt.getSExtValue() - lbInt.getSExtValue() +
           stepInt.getSExtValue() - 1) /
          stepInt.getSExtValue();
      if (trips < 2 || trips > 32) return;
      int64_t flowCallCount = 0;
      loop.getBody()->walk([&](IREE::Flow::CallOp) { flowCallCount++; });
      if (flowCallCount > 16) {
        longLoops.push_back(loop);
      }
    });
    for (scf::ForOp loop : longLoops) {
      int64_t lb = 0, ub = 0, step = 1;
      APInt aLb, aUb, aStep;
      (void)matchPattern(loop.getLowerBound(), m_ConstantInt(&aLb));
      (void)matchPattern(loop.getUpperBound(), m_ConstantInt(&aUb));
      (void)matchPattern(loop.getStep(), m_ConstantInt(&aStep));
      lb = aLb.getSExtValue();
      ub = aUb.getSExtValue();
      step = aStep.getSExtValue();

      OpBuilder builder(loop);
      Location loc = loop.getLoc();
      SmallVector<Value> curIterVals(loop.getInitArgs().begin(),
                                     loop.getInitArgs().end());
      Block *body = loop.getBody();
      auto yieldOp = cast<scf::YieldOp>(body->getTerminator());

      for (int64_t ivVal = lb; ivVal < ub; ivVal += step) {
        IRMapping map;
        map.map(loop.getInductionVar(),
                arith::ConstantIndexOp::create(builder, loc, ivVal));
        for (size_t i = 0; i < curIterVals.size(); ++i) {
          map.map(loop.getRegionIterArg(i), curIterVals[i]);
        }
        for (Operation &inner : body->without_terminator()) {
          builder.clone(inner, map);
        }
        SmallVector<Value> nextVals;
        nextVals.reserve(curIterVals.size());
        for (Value yv : yieldOp.getOperands()) {
          nextVals.push_back(map.lookupOrDefault(yv));
        }
        curIterVals = std::move(nextVals);
      }
      for (size_t i = 0; i < loop.getNumResults(); ++i) {
        loop.getResult(i).replaceAllUsesWith(curIterVals[i]);
      }
      loop.erase();
    }
    hoistStaticCommands(moduleOp);
  }
};

struct LaserPrepareStreamCmdPass
    : public impl::LaserPrepareStreamCmdPassBase<LaserPrepareStreamCmdPass> {
  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    if (moduleOp->hasAttr("iree.consteval")) return;
    moduleOp.walk([&](IREE::Stream::CmdExecuteOp executeOp) {
      bool hasLaserCmd = false;
      executeOp.getBody().walk([&](IREE::Stream::CmdCallOp callOp) {
        if (callOp.getCallee().starts_with("__laser_hal_cmd_")) {
          hasLaserCmd = true;
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      });
      if (hasLaserCmd) {
        // Ensure StreamToHAL produces binding_capacity == 0 (direct !hal.buffer
        // arguments and CUDA graph command buffer rather than deferred/indirect
        // null bindings).
        executeOp.setOnce(true);
      }
    });
  }
};

} // namespace
} // namespace mlir::iree_compiler::IREE::LaserVLA
