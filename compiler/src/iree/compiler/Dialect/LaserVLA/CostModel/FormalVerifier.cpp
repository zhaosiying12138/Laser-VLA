// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/CostModel/FormalVerifier.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringMap.h"

#include <queue>
#include <unordered_map>
#include <unordered_set>

namespace mlir::iree_compiler::IREE::LaserVLA {

VerifierReport FormalVerifier::verify(mlir::ModuleOp moduleOp,
                                      int64_t defaultVramBudgetBytes,
                                      bool emitDiagnostics) {
  VerifierReport report;

  int64_t vramBudget = defaultVramBudgetBytes;
  if (auto budgetAttr =
          moduleOp->getAttrOfType<IntegerAttr>("laser.vram_budget_bytes")) {
    vramBudget = budgetAttr.getInt();
  }
  report.vram_budget_bytes = vramBudget;

  // -------------------------------------------------------------------------
  // Gate 1: Memory Budget (traps CE-1 transient/multi-frame OOM)
  // -------------------------------------------------------------------------
  int64_t peakVram = 0;
  if (auto peakAttr =
          moduleOp->getAttrOfType<IntegerAttr>("laser.peak_vram_bytes")) {
    peakVram = std::max(peakVram, peakAttr.getInt());
  }
  int64_t sumArenaBind = 0;
  moduleOp.walk([&](HAL::ArenaBindOp bindOp) {
    sumArenaBind = std::max(
        sumArenaBind,
        static_cast<int64_t>(bindOp.getOffsetBytes() + bindOp.getSizeBytes()));
  });
  peakVram = std::max(peakVram, sumArenaBind);
  report.peak_vram_bytes = peakVram;

  if (peakVram > vramBudget) {
    report.gate1_memory_budget = false;
    report.passed = false;
    std::string msg = "CE-1 MemoryBudget violation: peak_vram_bytes (" +
                      std::to_string(peakVram) + ") > vram_budget_bytes (" +
                      std::to_string(vramBudget) + ")";
    report.violations.push_back(msg);
    if (emitDiagnostics) {
      moduleOp.emitError(msg);
    }
  }

  // -------------------------------------------------------------------------
  // Gate 2: RAW Causality (traps CE-2 premature read bypassing EventEdge)
  // -------------------------------------------------------------------------
  llvm::StringMap<std::pair<double, double>> stageTimes;
  moduleOp.walk([&](Sched::StageRegionOp stageOp) {
    if (auto slice = stageOp.getResourceSliceAttr()) {
      stageTimes[stageOp.getStageId()] = {
          slice.getTStartUs().getValueAsDouble(),
          slice.getTEndUs().getValueAsDouble()};
    }
  });

  moduleOp.walk([&](Sched::EventEdgeOp edgeOp) {
    double tReady = edgeOp.getTReadyUs().convertToDouble();
    double tStart = edgeOp.getTStartUs().convertToDouble();
    if (tStart + 1e-9 < tReady) {
      report.gate2_raw_causality = false;
      report.passed = false;
      std::string msg = "CE-2 RAW Causality violation on EventEdge " +
                        edgeOp.getSrcStage().str() + " -> " +
                        edgeOp.getDstStage().str() + ": t_start (" +
                        std::to_string(tStart) + " us) < t_ready (" +
                        std::to_string(tReady) + " us)";
      report.violations.push_back(msg);
      if (emitDiagnostics) {
        edgeOp.emitError(msg);
      }
    }
  });

  // Check state read_view before commit on same region within same step:
  // If a ReadViewOp reads a region produced directly by an uncommitted
  // StagedWriteOp (without an intervening CommitOp) or with epoch_step < 0.
  moduleOp.walk([&](State::ReadViewOp readOp) {
    if (readOp.getEpochStep() < 0) {
      report.gate2_raw_causality = false;
      report.passed = false;
      std::string msg = "CE-2 RAW Causality violation: negative epoch_step (" +
                        std::to_string(readOp.getEpochStep()) + ")";
      report.violations.push_back(msg);
      if (emitDiagnostics) {
        readOp.emitError(msg);
      }
    }
    if (isa_and_nonnull<State::StagedWriteOp>(
            readOp.getRegion().getDefiningOp())) {
      report.gate2_raw_causality = false;
      report.passed = false;
      std::string msg =
          "CE-2 RAW Causality violation: laser_state.read_view reads an "
          "uncommitted staged_write region (missing laser_state.commit)";
      report.violations.push_back(msg);
      if (emitDiagnostics) {
        readOp.emitError(msg);
      }
    }
  });

  // -------------------------------------------------------------------------
  // Gate 3: WAR/WAW Slot Safety (traps CE-3 overwrite before t_retire & CE-5
  // ping-pong / ring wrap collision)
  // -------------------------------------------------------------------------
  llvm::DenseMap<Value, int64_t> maxRetireByRegion;
  llvm::DenseMap<Value, int64_t> writeCountByRegion;

  auto resolveRootRegion = [](Value v) -> Value {
    while (Operation *def = v.getDefiningOp()) {
      if (auto sw = dyn_cast<State::StagedWriteOp>(def)) {
        v = sw.getRegion();
      } else if (auto cm = dyn_cast<State::CommitOp>(def)) {
        v = cm.getRegion();
      } else if (auto rb = dyn_cast<State::RollbackOp>(def)) {
        v = rb.getRegion();
      } else {
        break;
      }
    }
    return v;
  };

  moduleOp.walk([&](State::RetireOp retireOp) {
    Value root = resolveRootRegion(retireOp.getRegion());
    int64_t tRet = retireOp.getTRetire();
    auto it = maxRetireByRegion.find(root);
    if (it == maxRetireByRegion.end()) {
      maxRetireByRegion[root] = tRet;
    } else {
      it->second = std::max(it->second, tRet);
    }
  });

  moduleOp.walk([&](State::StagedWriteOp writeOp) {
    Value root = resolveRootRegion(writeOp.getRegion());
    writeCountByRegion[root] += 1;
    if (auto allocOp =
            dyn_cast_or_null<State::AllocRegionOp>(root.getDefiningOp())) {
      int64_t winLen = allocOp.getWindowLen();
      if (winLen > 0 && writeCountByRegion[root] > winLen) {
        // Check if enough retires occurred before excess writes
        if (!maxRetireByRegion.count(root)) {
          report.gate3_war_waw_safety = false;
          report.passed = false;
          std::string msg =
              "CE-5 Ring/Ping-Pong wrap collision on region '" +
              allocOp.getRegionName().str() + "': " +
              std::to_string(writeCountByRegion[root]) +
              " writes exceed window_len=" + std::to_string(winLen) +
              " without retire";
          report.violations.push_back(msg);
          if (emitDiagnostics) {
            writeOp.emitError(msg);
          }
        }
      }
    }
  });

  moduleOp.walk([&](State::CommitOp commitOp) {
    Value root = resolveRootRegion(commitOp.getRegion());
    int64_t tCommit = commitOp.getTCommit();
    auto it = maxRetireByRegion.find(root);
    if (it != maxRetireByRegion.end() && tCommit < it->second) {
      report.gate3_war_waw_safety = false;
      report.passed = false;
      std::string msg =
          "CE-3 WAR/WAW Slot Safety violation: laser_state.commit t_commit (" +
          std::to_string(tCommit) + ") < t_retire (" +
          std::to_string(it->second) + ")";
      report.violations.push_back(msg);
      if (emitDiagnostics) {
        commitOp.emitError(msg);
      }
    }
  });

  // Also trap explicit ping-pong slot collision metadata if present
  moduleOp.walk([&](Operation *op) {
    if (auto pingPongErr = op->getAttrOfType<BoolAttr>("laser.slot_collision")) {
      if (pingPongErr.getValue()) {
        report.gate3_war_waw_safety = false;
        report.passed = false;
        std::string msg =
            "CE-5 Ping-Pong slot collision detected on operation";
        report.violations.push_back(msg);
        if (emitDiagnostics) {
          op->emitError(msg);
        }
      }
    }
  });

  // -------------------------------------------------------------------------
  // Gate 4: Acyclicity (traps CE-4 cross-lane / cross-frame deadlock cycles)
  // -------------------------------------------------------------------------
  std::unordered_map<std::string, int> nameToNode;
  std::vector<std::string> nodeNames;
  auto getNode = [&](const std::string &name) -> int {
    auto it = nameToNode.find(name);
    if (it != nameToNode.end()) {
      return it->second;
    }
    int id = static_cast<int>(nodeNames.size());
    nameToNode[name] = id;
    nodeNames.push_back(name);
    return id;
  };

  std::vector<std::pair<int, int>> edges;
  // Program order per lane within each function
  moduleOp.walk([&](Block *block) {
    std::unordered_map<int, int> lastNodeInLane;
    for (Operation &op : *block) {
      if (auto stageOp = dyn_cast<Sched::StageRegionOp>(&op)) {
        int id = getNode("stage:" + stageOp.getStageId().str());
        int lane = static_cast<int>(stageOp.getLane());
        if (lastNodeInLane.count(lane)) {
          edges.push_back({lastNodeInLane[lane], id});
        }
        lastNodeInLane[lane] = id;
      }
    }
  });

  moduleOp.walk([&](Sched::EventEdgeOp edgeOp) {
    int u = getNode("stage:" + edgeOp.getSrcStage().str());
    int v = getNode("stage:" + edgeOp.getDstStage().str());
    edges.push_back({u, v});
  });

  moduleOp.walk([&](Sched::StaticBusWireOp wireOp) {
    if (!wireOp.getPruned()) {
      int u = getNode("wire:" + std::to_string(wireOp.getSrcStageId()));
      int v = getNode("wire:" + std::to_string(wireOp.getDstStageId()));
      edges.push_back({u, v});
    }
  });

  // Topological sort (Kahn's algorithm)
  int nNodes = static_cast<int>(nodeNames.size());
  if (nNodes > 0 && !edges.empty()) {
    std::vector<std::vector<int>> adj(nNodes);
    std::vector<int> indeg(nNodes, 0);
    for (auto [u, v] : edges) {
      adj[u].push_back(v);
      indeg[v]++;
    }
    std::queue<int> q;
    for (int i = 0; i < nNodes; ++i) {
      if (indeg[i] == 0) {
        q.push(i);
      }
    }
    int visited = 0;
    while (!q.empty()) {
      int u = q.front();
      q.pop();
      visited++;
      for (int v : adj[u]) {
        if (--indeg[v] == 0) {
          q.push(v);
        }
      }
    }
    if (visited < nNodes) {
      report.gate4_acyclicity = false;
      report.passed = false;
      std::string cycleNodes;
      for (int i = 0; i < nNodes; ++i) {
        if (indeg[i] > 0) {
          if (!cycleNodes.empty()) {
            cycleNodes += ", ";
          }
          cycleNodes += nodeNames[i];
        }
      }
      std::string msg =
          "CE-4 Schedule Acyclicity violation: deadlock cycle involving [" +
          cycleNodes + "]";
      report.violations.push_back(msg);
      if (emitDiagnostics) {
        moduleOp.emitError(msg);
      }
    }
  }

  // Gate 5: Post-lowering Algebraic & Fusion Completeness (when LowerLaserHalPass
  // has populated post-lowering metrics).
  if (auto unfusedAttr =
          moduleOp->getAttrOfType<IntegerAttr>("laser.unfused_beneficial_ops")) {
    int64_t unfused = unfusedAttr.getInt();
    int64_t unhoisted = 0;
    if (auto a =
            moduleOp->getAttrOfType<IntegerAttr>("laser.unhoisted_invariant_ops")) {
      unhoisted = a.getInt();
    }
    int64_t redCopies = 0;
    if (auto a = moduleOp->getAttrOfType<IntegerAttr>(
            "laser.redundant_view_copy_dispatches")) {
      redCopies = a.getInt();
    }
    if (unfused > 0 || unhoisted > 0 || redCopies > 0) {
      report.gate5_completeness = false;
      report.passed = false;
      std::string diag;
      if (auto d = moduleOp->getAttrOfType<StringAttr>(
              "laser.completeness_violations")) {
        diag = d.getValue().str();
      }
      std::string msg =
          "CE-5 Algebraic Completeness violation: unfused_beneficial_ops=" +
          std::to_string(unfused) + ", unhoisted_invariant_ops=" +
          std::to_string(unhoisted) + ", redundant_view_copy_dispatches=" +
          std::to_string(redCopies) + (diag.empty() ? "" : (" [" + diag + "]"));
      report.violations.push_back(msg);
      if (emitDiagnostics) {
        moduleOp.emitError(msg);
      }
    }
  }

  return report;
}

} // namespace mlir::iree_compiler::IREE::LaserVLA
