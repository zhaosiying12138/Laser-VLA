// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/CostModel/BlackwellCostModel.h"
#include "iree/compiler/Dialect/LaserVLA/CostModel/DesPlanner.h"
#include "iree/compiler/Dialect/LaserVLA/CostModel/KernelProvenanceRegistry.h"
#include "iree/compiler/Dialect/LaserVLA/CostModel/BlackwellTileModel.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/LoweredDispatchPlan.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/IR/Matchers.h"
#include "iree/compiler/Dialect/LaserVLA/CostModel/StaticArenaPacker.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLADialect.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAOps.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::IREE::LaserVLA {

#define GEN_PASS_DEF_OUTERDESPLANNERPASS
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h.inc"

namespace {

struct OuterDesPlannerPass
    : public impl::OuterDesPlannerPassBase<OuterDesPlannerPass> {
  using OuterDesPlannerPassBase::OuterDesPlannerPassBase;

  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    if (moduleOp->hasAttr("iree.consteval")) return;
    MLIRContext *ctx = &getContext();
    OpBuilder builder(ctx);

    GpuModel gpu = GpuModel::fromSpecStringOrPath(gpuSpec);
    BlackwellCostModel costModel(gpu);

    SmallVector<DesNodeSpec> desNodes;
    llvm::DenseMap<Operation *, int32_t> opToNodeId;
    int32_t nextNodeId = 0;

    // Collect compute/stage/megakernel/custom_dispatch/state ops (walking
    // inside loops while treating StageRegionOp/MegaKernelRegionOp atomically)
    // for 4-channel DES simulation.
    moduleOp.walk([&](Operation *fnOp) {
      if (!isa<func::FuncOp, IREE::Util::FuncOp>(fnOp)) {
        return;
      }
      SmallVector<Operation *> orderedCandidates;
      std::function<void(Block *)> collectBlock = [&](Block *b) {
        for (Operation &op : *b) {
          bool isNode = isa<Sched::StageRegionOp, Sched::MegaKernelRegionOp,
                            HAL::CustomDispatchOp, State::AllocRegionOp,
                            State::CommitOp>(op) ||
                        op.hasAttr("laser.selected_candidate") ||
                        op.getName().getStringRef().starts_with(
                            "hal.tensor.import");
          if (isNode) {
            orderedCandidates.push_back(&op);
            continue;
          }
          if (isa<scf::ForOp, VLA::IterativeSolverLoopOp>(&op)) {
            for (Region &r : op.getRegions()) {
              for (Block &ib : r) {
                collectBlock(&ib);
              }
            }
          }
        }
      };
      for (Region &reg : fnOp->getRegions()) {
        for (Block &block : reg) {
          collectBlock(&block);
        }
      }

      for (Operation *opPtr : orderedCandidates) {
        Operation &op = *opPtr;
        DesNodeSpec spec;
        spec.node_id = nextNodeId++;
        spec.name = op.getName().getStringRef().str() + "_" +
                    std::to_string(spec.node_id);
        if (auto laneAttr =
                op.getAttrOfType<Sched::LaneKindAttr>("laser.lane")) {
          spec.lane = laneAttr.getValue();
        } else if (auto st = dyn_cast<Sched::StageRegionOp>(&op)) {
          spec.lane = st.getLane();
        } else if (isa<Sched::MegaKernelRegionOp>(&op)) {
          spec.lane = LaneKind::Action;
        } else if (auto cd = dyn_cast<HAL::CustomDispatchOp>(&op)) {
          spec.lane = cd.getLane();
        }

        if (auto ep = op.getAttrOfType<Sched::LogicalEpochAttr>("laser.epoch")) {
          spec.session = ep.getSession();
          spec.frame = ep.getFrame();
          spec.step = ep.getStep();
          spec.loop = ep.getLoop();
        }

        int64_t loopScale = 1;
        if (auto parentFor = op.getParentOfType<scf::ForOp>()) {
          if (auto sa = parentFor->getAttrOfType<IntegerAttr>(
                  "laser.solver_loop_steps")) {
            loopScale = std::max<int64_t>(1, sa.getInt());
          }
        } else if (auto parentSolver =
                       op.getParentOfType<VLA::IterativeSolverLoopOp>()) {
          loopScale = std::max<int64_t>(
              1, static_cast<int64_t>(parentSolver.getNumSteps()));
        }

        if (auto cand =
                op.getAttrOfType<HAL::KernelCandidateAttr>(
                    "laser.selected_candidate")) {
          spec.duration_us =
              loopScale * cand.getEstLatencyUs().getValueAsDouble();
          spec.bytes = loopScale * cand.getEstBwBytes();
          spec.kernel_id = cand.getKernelId().str();
        } else if (auto mega = dyn_cast<Sched::MegaKernelRegionOp>(&op)) {
          double sumDur = 0.0;
          int64_t sumBytes = 0;
          int64_t innerStages = 0;
          double launchSavedPerStage =
              std::max(0.0, gpu.tau_node_us - gpu.tau_desc_us);
          for (Operation &inner : mega.getBody().front()) {
            if (auto st = dyn_cast<Sched::StageRegionOp>(&inner)) {
              if (auto ic = st.getSelectedKernelCandidate()) {
                double d = ic->getEstLatencyUs().getValueAsDouble();
                if (innerStages > 0) {
                  d = std::max(gpu.tau_desc_us, d - launchSavedPerStage);
                }
                sumDur += d;
                sumBytes += ic->getEstBwBytes();
                innerStages++;
              }
            }
          }
          spec.duration_us =
              loopScale * ((innerStages > 0) ? sumDur : gpu.tau_node_us);
          spec.bytes = loopScale * sumBytes;
          spec.kernel_id = "laser_action_megakernel_pdl_sm120";
        } else {
          spec.duration_us = loopScale * gpu.tau_node_us;
          for (Value r : op.getResults()) {
            spec.bytes += loopScale * estimateTensorTypeBytes(r.getType());
          }
        }

        // Record SSA data dependencies (including external operands captured
        // inside StageRegionOp / MegaKernelRegionOp bodies).
        SmallVector<Value> extOperands;
        if (isa<Sched::StageRegionOp, Sched::MegaKernelRegionOp>(&op)) {
          op.walk([&](Operation *inner) {
            for (Value operand : inner->getOperands()) {
              if (Operation *def = operand.getDefiningOp()) {
                if (!op.isAncestor(def)) {
                  extOperands.push_back(operand);
                }
              } else if (auto ba = dyn_cast<BlockArgument>(operand)) {
                Operation *ownerOp = ba.getOwner()->getParentOp();
                if (ownerOp && !op.isAncestor(ownerOp)) {
                  extOperands.push_back(operand);
                }
              }
            }
          });
        } else {
          for (Value operand : op.getOperands()) {
            extOperands.push_back(operand);
          }
        }

        llvm::SmallDenseSet<int32_t, 8> seenDeps;
        for (Value operand : extOperands) {
          SmallVector<Value> wl{operand};
          llvm::SmallPtrSet<Operation *, 32> visited;
          llvm::SmallPtrSet<Value, 16> visitedArgs;
          while (!wl.empty()) {
            Value curVal = wl.pop_back_val();
            if (auto ba = dyn_cast<BlockArgument>(curVal)) {
              if (!visitedArgs.insert(curVal).second) {
                continue;
              }
              if (auto forOp =
                      dyn_cast_or_null<scf::ForOp>(ba.getOwner()->getParentOp())) {
                unsigned argNo = ba.getArgNumber();
                if (argNo >= forOp.getNumInductionVars()) {
                  unsigned initIdx = argNo - forOp.getNumInductionVars();
                  if (initIdx < forOp.getInits().size()) {
                    wl.push_back(forOp.getInits()[initIdx]);
                  }
                }
              }
              continue;
            }
            Operation *def = curVal.getDefiningOp();
            if (!def || !visited.insert(def).second) {
              continue;
            }
            // Check def itself or an enclosing Stage/MegaKernel region.
            Operation *nodeOwner = def;
            while (nodeOwner && !opToNodeId.count(nodeOwner)) {
              if (isa<func::FuncOp, IREE::Util::FuncOp, mlir::ModuleOp>(
                      nodeOwner)) {
                nodeOwner = nullptr;
                break;
              }
              nodeOwner = nodeOwner->getParentOp();
            }
            if (nodeOwner && nodeOwner != &op) {
              int32_t depId = opToNodeId[nodeOwner];
              if (seenDeps.insert(depId).second) {
                spec.deps.push_back(depId);
              }
              continue;
            }
            for (Value dOp : def->getOperands()) {
              wl.push_back(dOp);
            }
          }
        }

        opToNodeId[&op] = spec.node_id;
        desNodes.push_back(std::move(spec));
      }
    });

    DesPlanner planner(gpu);
    DesPlanSummary plan = planner.plan(desNodes, /*allowPingPong=*/true);

    // Attach DES ResourceSliceAttr back to scheduled ops
    for (const auto &[opPtr, nId] : opToNodeId) {
      if (nId >= 0 && static_cast<size_t>(nId) < plan.nodes.size()) {
        const auto &sched = plan.nodes[nId];
        auto f64Ty = builder.getF64Type();
        auto sliceAttr = Sched::ResourceSliceAttr::get(
            ctx,
            sched.lane == LaneKind::IO
                ? "hal_ch_io_dma"
                : (sched.lane == LaneKind::Decode
                       ? "hal_ch_decode_nvdec"
                       : (sched.lane == LaneKind::Action ? "hal_ch_action_sm120"
                                                         : "hal_ch_compute_sm120")),
            "des_simulated", FloatAttr::get(f64Ty, sched.t_start_us),
            FloatAttr::get(f64Ty, sched.t_ready_us),
            FloatAttr::get(f64Ty, 1.0),
            FloatAttr::get(f64Ty,
                           sched.t_ready_us > sched.t_start_us ? 400.0 : 0.0));
        opPtr->setAttr("laser.resource_slice", sliceAttr);
        if (auto stageOp = dyn_cast<Sched::StageRegionOp>(opPtr)) {
          stageOp.setResourceSliceAttr(sliceAttr);
        }
        opPtr->setAttr("laser.vector_clock",
                       builder.getDenseI32ArrayAttr(sched.vector_clock));
      }
    }

    // Collect interval lifetimes for StaticArenaPacker
    llvm::SmallVector<ArenaAllocationReq> arenaReqs;
    int64_t timeIdx = 0;
    llvm::DenseMap<Value, int64_t> defTime;
    llvm::DenseMap<Value, int64_t> lastUseTime;

    moduleOp.walk([&](IREE::Util::GlobalOp g) {
      // Do not double-count GlobalOptimization hoisted alias copies on top of
      // the backing parameter / model globals.
      if (g.getSymName().starts_with("__hoisted_tensor_")) {
        return;
      }
      int64_t sz = estimateTensorTypeBytes(g.getType());
      if (sz > 0) {
        ArenaAllocationReq req;
        req.buffer_name = g.getSymName().str();
        req.arena_kind = ArenaKind::ConstantBank;
        req.size_bytes = sz;
        req.first_use = 0;
        req.last_use = 1000000;
        arenaReqs.push_back(std::move(req));
      }
    });

    moduleOp.walk([&](Operation *fnOp) {
      if (!isa<func::FuncOp, IREE::Util::FuncOp>(fnOp)) {
        return;
      }
      for (Region &reg : fnOp->getRegions()) {
        for (Block &block : reg) {
          for (Operation &op : block) {
            int64_t curT = timeIdx++;
            for (Value opr : op.getOperands()) {
              lastUseTime[opr] = curT;
            }
            if (isa<IREE::Util::GlobalLoadOp>(op) ||
                op.getName().getStringRef().starts_with("tensor.empty") ||
                op.getName().getStringRef().starts_with("arith.constant")) {
              continue;
            }
            for (Value res : op.getResults()) {
              if (isa<RankedTensorType>(res.getType())) {
                defTime[res] = curT;
                lastUseTime[res] = curT;
              }
            }
          }
        }
      }
    });

    int64_t bufIdx = 0;
    int64_t unbakedBatch = getUnbakedBatchScale(moduleOp, batchSize);
    for (const auto &[val, firstT] : defTime) {
      int64_t sz = estimateTensorTypeBytes(val.getType()) * unbakedBatch;
      if (sz <= 0) {
        continue;
      }
      ArenaKind kind = ArenaKind::TransientArena;
      if (Operation *def = val.getDefiningOp()) {
        if (auto ak = def->getAttrOfType<HAL::ArenaKindAttr>("laser.arena_kind")) {
          kind = ak.getValue();
        }
      }
      ArenaAllocationReq req;
      req.buffer_name = "buf_" + std::to_string(bufIdx++);
      req.arena_kind = kind;
      req.size_bytes = sz;
      req.first_use = firstT;
      req.last_use = lastUseTime.lookup(val);
      arenaReqs.push_back(std::move(req));
    }

    ArenaPackResult packed = StaticArenaPacker::pack(
        arenaReqs, /*doubleBufferSession=*/plan.pingpong_session);

    // BudgetBroker check (also verified by FormalVerifierPass)
    if (failed(BudgetBroker::validateBudget(packed.peak_vram_bytes,
                                            gpu.vram_budget_bytes, moduleOp))) {
      signalPassFailure();
      return;
    }

    int64_t prunedWires = 0;
    for (const auto &w : plan.bus_wires) {
      if (w.pruned) {
        prunedWires++;
      }
    }

    moduleOp->setAttr("laser.des_makespan_us",
                      builder.getF64FloatAttr(plan.total_makespan_us));
    moduleOp->setAttr("laser.des_chunk_c",
                      builder.getI32IntegerAttr(plan.chunk_c));
    moduleOp->setAttr("laser.des_prefetch_lead",
                      builder.getI32IntegerAttr(plan.prefetch_lead));
    moduleOp->setAttr("laser.des_pingpong",
                      builder.getBoolAttr(plan.pingpong_session));
    moduleOp->setAttr("laser.bus_wires_total",
                      builder.getI64IntegerAttr(plan.bus_wires.size()));
    moduleOp->setAttr("laser.bus_wires_pruned",
                      builder.getI64IntegerAttr(prunedWires));
    moduleOp->setAttr("laser.constant_bank_bytes",
                      builder.getI64IntegerAttr(packed.constant_bank_bytes));
    moduleOp->setAttr("laser.transient_arena_bytes",
                      builder.getI64IntegerAttr(packed.transient_arena_bytes));
    moduleOp->setAttr("laser.multi_reader_slot_bytes",
                      builder.getI64IntegerAttr(packed.multi_reader_slot_bytes));
    moduleOp->setAttr("laser.session_arena_bytes",
                      builder.getI64IntegerAttr(packed.session_arena_bytes));
    moduleOp->setAttr("laser.peak_vram_bytes",
                      builder.getI64IntegerAttr(packed.peak_vram_bytes));
    moduleOp->setAttr("laser.vram_budget_bytes",
                      builder.getI64IntegerAttr(gpu.vram_budget_bytes));
  }
};

} // namespace

namespace {

static StringRef descriptorField(StringRef spec, StringRef key) {
  StringRef s = spec.split('|').second;
  while (!s.empty()) {
    auto [part, rest] = s.split(',');
    auto [name, val] = part.split('=');
    if (name == key) return val;
    s = rest;
  }
  return {};
}

static int64_t descriptorInt(StringRef spec, StringRef key, int64_t fallback = 0) {
  int64_t value;
  return descriptorField(spec, key).getAsInteger(10, value) ? fallback : value;
}

static int64_t staticInteger(Value v) {
  APInt integer;
  return matchPattern(v, m_ConstantInt(&integer)) ? integer.getSExtValue() : -1;
}

struct SubmittedOp {
  StringRef spec;
  OpCostInput input;
  LaneKind lane = LaneKind::Compute;
  bool copy = false;
  int64_t weightBytes = 0;
  std::pair<Value, int64_t> weightId;
  OpCostEstimate estimate;
};

static ElemFmt parseFormat(StringRef name) {
  return llvm::StringSwitch<ElemFmt>(name)
      .Case("nvfp4", ElemFmt::NVFP4).Case("mxfp8", ElemFmt::MXFP8)
      .Case("fp8", ElemFmt::FP8).Case("int8", ElemFmt::INT8)
      .Case("f32", ElemFmt::FP32).Default(ElemFmt::BF16);
}

static SubmittedOp describeCommand(HAL::CmdDispatchOp cmd,
                                    const KernelProvenanceRegistry &registry,
                                    const GpuModel &gpu) {
  SubmittedOp row;
  StringRef spec = row.spec = cmd.getKernelSpec();
  OpCostInput &in = row.input;
  StringRef id = in.kernel_id = spec.split('|').first;
  auto attr = [&](StringRef name, int64_t fallback = 0) {
    return descriptorInt(spec, name, fallback);
  };
  auto token = [&](StringRef name) { return descriptorField(spec, name); };
  row.lane = static_cast<LaneKind>(std::min<uint32_t>(3, cmd.getChannelId()));
  for (auto [i, length] : llvm::enumerate(cmd.getBindingLengths())) {
    const int64_t bytes = std::max<int64_t>(0, staticInteger(length));
    if (i < cmd.getNumInputs()) in.input_bytes += bytes;
    else in.output_bytes += bytes;
  }
  in.M = attr("M", 1); in.N = attr("N", 1); in.K = attr("K", 1);
  in.batch = attr("batch", 1);
  in.has_residual = attr("has_residual");
  in.has_bias = attr("has_bias");
  in.quantize_output = !token("quant_out").empty() && token("quant_out") != "0";
  in.out_f32 = token("dtype_out") == "f32";
  in.fmt = parseFormat(token("prec").empty() ? token("precision") : token("prec"));
  in.enable_pdl = cmd.getEnablePdl() != 0;
  in.causal = attr("causal");
  in.has_mask = attr("window_size") || attr("banded_width");
  in.seq_steps = attr("q_tokens", attr("seq_len", 1));
  in.kv_heads = attr("kv_heads", 1);
  // Segments are disjoint KV storage ranges, not split reduction partitions.
  in.split_count = attr("split_count");
  in.epilogue = llvm::StringSwitch<EpilogueKind>(token("epi"))
      .Case("gelu", EpilogueKind::GELU).Case("geglu", EpilogueKind::GELU)
      .Case("silu", EpilogueKind::SILU).Case("swiglu", EpilogueKind::SILU)
      .Case("residual_add", EpilogueKind::RESIDUAL_ADD)
      .Default(EpilogueKind::NONE);
  const bool lowActivation = attr("mxfp8_in", (in.fmt == ElemFmt::NVFP4)) != 0;
  in.role = OpRoleKind::Elementwise;
  for (const auto &kernel : registry.entries()) {
    if (kernel.kernel_id != id) continue;
    if (kernel.supported_role == OpRoleKind::GEMM) {
      if (kernel.preferred_fmt != in.fmt && in.fmt != ElemFmt::INT8) continue;
      if ((id == "laser_mxfp8_epilogue_gemm_sm120" ||
           id == "laser_nvfp4_epilogue_gemm_sm120") &&
          kernel.needs_act_quant != lowActivation) continue;
      if (id == "laser_curated_tile_nvfp4_sm120" &&
          (token("sf") == "nk_tile128") != (kernel.tile_n == 128)) continue;
    }
    in.role = kernel.supported_role;
    in.tile_m = kernel.tile_m; in.tile_n = kernel.tile_n; in.tile_k = kernel.tile_k;
    in.tc_efficiency = kernel.tc_efficiency;
    in.is_split_k = kernel.is_split_k;
    in.is_stream_k = kernel.is_stream_k;
    in.is_warp_split = kernel.is_warp_split;
    in.exec_mode = kernel.exec_mode;
    in.enable_pdl &= kernel.supports_pdl;
    in.weight_fmt = in.fmt;
    in.act_fmt = kernel.act_fmt;
    break;
  }
  if (in.role == OpRoleKind::GEMM && in.N == 0) {
    // Quantize-only command. Its cost is charged here, not again at GEMM.
    in.role = OpRoleKind::Elementwise;
  } else if (in.role == OpRoleKind::GEMM) {
    in.has_split_fmt = true;
    in.needs_act_quant = false;
    if (id.starts_with("laser_curated_tile_")) {
      const bool mx = in.fmt == ElemFmt::MXFP8;
      if (mx) in.tile_n = 128;
      in.tile_m = 16 * laser::sm120::BlackwellTileModel::rows16(
          in.M, in.N / in.tile_n, in.tile_n, in.tile_n == 256 ? 8 : 10,
          gpu.sm_count, mx ? 8 : 4);
    } else if (id == "cublaslt_bf16_tc" ||
               id == "laser_mxfp8_epilogue_gemm_sm120" ||
               id == "laser_nvfp4_epilogue_gemm_sm120") {
      in.tile_m = std::min<int64_t>(in.tile_m, llvm::alignTo(in.M, 16));
      in.tile_n = std::min<int64_t>(in.tile_n, llvm::alignTo(in.N, 16));
    }
    unsigned weight = id == "laser_pair_gemm_sm120" ? 2 : 1;
    if (weight < cmd.getNumInputs()) {
      row.weightBytes = std::max<int64_t>(0, staticInteger(cmd.getBindingLengths()[weight]));
      row.weightId = {cmd.getBindingBuffers()[weight], staticInteger(cmd.getBindingOffsets()[weight])};
    }
  } else if (in.role == OpRoleKind::Attention || id == "laser_pair_rope_sm120") {
    in.M = in.seq_steps * attr("q_heads", 1);
    in.N = attr("kv_tokens", in.seq_steps);
    in.K = attr("head_dim", 1);
  } else if (in.role == OpRoleKind::LinearRecurrence) {
    in.kv_heads = attr("h_v", 1);
    in.M = in.seq_steps * in.kv_heads;
    in.N = attr("d_v", 1); in.K = attr("d_k", 1);
    in.is_linear_recurrence = true;
  } else if (id == "laser_patch_conv_sm120") {
    in.M = attr("out_h", 1) * attr("out_w", 1);
    in.N = attr("out_c", 1);
    in.K = attr("in_c", 1) * attr("kt", 1) * attr("kh", 1) * attr("kw", 1);
  }
  return row;
}

// At HAL the long solver loops have normally been unrolled. Preserve the
// order of any residual static loops instead of multiplying each node's time
// before scheduling (which corrupts both dependencies and reuse distances).
static LogicalResult collectSubmissions(Block &block, SmallVectorImpl<SubmittedOp> &rows,
                                         const KernelProvenanceRegistry &registry,
                                         const GpuModel &gpu) {
  for (Operation &op : block) {
    if (auto cmd = dyn_cast<HAL::CmdDispatchOp>(op)) {
      rows.push_back(describeCommand(cmd, registry, gpu));
      continue;
    }
    Value length;
    if (auto copy = dyn_cast<IREE::HAL::CommandBufferCopyBufferOp>(op)) length = copy.getLength();
    if (auto copy = dyn_cast<IREE::HAL::DeviceQueueCopyOp>(op)) length = copy.getLength();
    if (length) {
      const int64_t bytes = staticInteger(length);
      if (bytes < 0) return op.emitError("cannot price a dynamic transfer");
      if (bytes == 0) continue;
      SubmittedOp row;
      row.copy = true;
      row.spec = row.input.kernel_id = "hal.copy_buffer";
      row.input.role = OpRoleKind::Elementwise;
      row.input.input_bytes = row.input.output_bytes = bytes;
      row.lane = LaneKind::IO;
      rows.push_back(row);
      continue;
    }
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      int64_t lb = staticInteger(loop.getLowerBound()), ub = staticInteger(loop.getUpperBound());
      int64_t step = staticInteger(loop.getStep());
      if (lb < 0 || ub < 0 || step <= 0) return op.emitError("cannot price dynamic trip count");
      for (int64_t i = lb; i < ub; i += step) {
        if (failed(collectSubmissions(*loop.getBody(), rows, registry, gpu))) return failure();
      }
    }
  }
  return success();
}
} // namespace

LogicalResult planLoweredDispatches(ModuleOp module, const GpuModel &gpu,
                                    llvm::json::Array &slices) {
  KernelProvenanceRegistry registry;
  SmallVector<SubmittedOp, 0> rows;
  for (auto fn : module.getOps<IREE::Util::FuncOp>()) {
    for (Block &block : fn.getBody())
      if (failed(collectSubmissions(block, rows, registry, gpu))) return failure();
  }
  if (rows.empty()) return success();
  BlackwellCostModel model(gpu);
  // Record the byte distance to the previous use of the same parameter
  // subrange, including the wrap from one steady-state invocation to the next.
  llvm::DenseMap<std::pair<Value, int64_t>, int64_t> previous;
  int64_t cursor = 0;
  for (auto &row : rows) {
    if (!row.weightBytes) continue;
    previous[row.weightId] = cursor;
    cursor += row.weightBytes;
  }
  int64_t dispatches = 0, copies = 0, copyBytes = 0, pdlCount = 0;
  SmallVector<DesNodeSpec> work;
  for (auto &row : rows) {
    auto &in = row.input;
    if (row.weightBytes) {
      in.weight_reuse_bytes = cursor - previous.lookup(row.weightId);
      previous[row.weightId] = cursor;
      cursor += row.weightBytes;
    }
    if (row.copy) {
      ++copies;
      copyBytes += in.input_bytes;
    } else {
      ++dispatches;
      pdlCount += in.enable_pdl;
    }
    row.estimate = model.estimateOp(in);
    DesNodeSpec node;
    node.node_id = work.size();
    node.kernel_id = in.kernel_id.str();
    node.lane = row.lane;
    node.duration_us = row.estimate.latency_us;
    node.bytes = row.estimate.effective_bytes;
    // Current graph replay submits on a single CUDA stream. Cross-channel
    // edges remain ordered; tail overlap is accounted for exactly once.
    if (!work.empty()) node.deps.push_back(node.node_id - 1);
    work.push_back(std::move(node));
  }
  auto plan = DesPlanner(gpu).planSubmitted(work);
  slices.clear();
  for (auto [i, row] : llvm::enumerate(rows)) {
    const auto &s = plan.slices[i];
    const auto &in = row.input;
    auto &est = row.estimate;
    llvm::json::Object obj;
    obj["op"] = row.copy ? "hal.command_buffer.copy_buffer" : "laser_hal.cmd_dispatch";
    obj["kernel_id"] = in.kernel_id.str();
    obj["spec"] = row.spec.str();
    obj["resource_id"] = s.resource_id;
    obj["phase"] = "submitted";
    obj["t_start_us"] = s.t_start_us;
    obj["t_end_us"] = s.t_end_us;
    obj["unit_share"] = s.unit_share;
    obj["bw_gbs"] = s.bw_gbs;
    obj["compute_us"] = est.compute_us;
    obj["memory_us"] = est.memory_us;
    obj["launch_us"] = est.launch_us;
    obj["effective_bytes"] = est.effective_bytes;
    obj["bytes_in"] = in.input_bytes;
    obj["bytes_out"] = in.output_bytes;
    obj["weight_reuse_bytes"] = in.weight_reuse_bytes;
    obj["pdl"] = in.enable_pdl;
    slices.push_back(std::move(obj));
  }
  Builder b(module.getContext());
  if (auto old = module->getAttr("laser.des_makespan_us"))
    module->setAttr("laser.des_scheduling_makespan_us", old);
  module->setAttr("laser.des_makespan_us", b.getF64FloatAttr(plan.total_makespan_us));
  module->setAttr("laser.des_dynamic_dispatches", b.getI64IntegerAttr(dispatches));
  module->setAttr("laser.des_pdl_dispatches", b.getI64IntegerAttr(pdlCount));
  module->setAttr("laser.des_copies", b.getI64IntegerAttr(copies));
  module->setAttr("laser.des_copy_bytes", b.getI64IntegerAttr(copyBytes));
  return success();
}

} // namespace mlir::iree_compiler::IREE::LaserVLA
