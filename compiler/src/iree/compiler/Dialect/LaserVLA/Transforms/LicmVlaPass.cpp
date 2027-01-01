// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLADialect.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAOps.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/StaticFlow.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::IREE::LaserVLA {

#define GEN_PASS_DEF_LICMVLAPASS
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h.inc"

namespace {

static bool isEffectFreeOrImmutableGlobalLoad(
    Operation *op, const llvm::StringSet<> &immutableGlobals) {
  if (auto loadOp = dyn_cast<IREE::Util::GlobalLoadOp>(op)) {
    return immutableGlobals.contains(loadOp.getGlobal());
  }
  return mlir::isMemoryEffectFree(op);
}

static bool isHoistableOutOfLoop(Operation *op, LoopLikeOpInterface loop,
                                 const llvm::StringSet<> &immutableGlobals) {
  if (op->hasTrait<OpTrait::IsTerminator>() || op->getNumRegions() > 0) {
    return false;
  }
  if (!isEffectFreeOrImmutableGlobalLoad(op, immutableGlobals)) {
    return false;
  }
  for (Value operand : op->getOperands()) {
    if (!loop.isDefinedOutsideOfLoop(operand)) {
      return false;
    }
  }
  return true;
}

static std::string buildStructuralKey(Operation *op,
                                      llvm::DenseMap<Value, std::string> &valId) {
  std::string key;
  llvm::raw_string_ostream os(key);
  os << op->getName().getStringRef() << "(";
  for (Value v : op->getOperands()) {
    auto it = valId.find(v);
    if (it != valId.end()) {
      os << it->second;
    } else {
      os << "@" << reinterpret_cast<uintptr_t>(v.getAsOpaquePointer()) << ":";
      v.getType().print(os);
    }
    os << ",";
  }
  os << ")->";
  for (Type t : op->getResultTypes()) {
    t.print(os);
    os << ";";
  }
  // Include all inherent/dialect attributes (excluding laser.* metadata).
  for (NamedAttribute attr : op->getAttrs()) {
    if (attr.getName().getValue().starts_with("laser.")) {
      continue;
    }
    os << "[" << attr.getName().getValue() << "=";
    attr.getValue().print(os);
    os << "]";
  }
  // Include nested region structure (e.g. linalg.generic / matmul body)
  // so distinct elementwise bodies with identical operand types never alias.
  for (Region &reg : op->getRegions()) {
    os << "{";
    for (Block &blk : reg) {
      llvm::DenseMap<Value, unsigned> argIdx;
      for (BlockArgument arg : blk.getArguments()) {
        argIdx[arg] = arg.getArgNumber();
      }
      for (Operation &inner : blk) {
        os << inner.getName().getStringRef() << "(";
        for (Value iv : inner.getOperands()) {
          if (auto ait = argIdx.find(iv); ait != argIdx.end()) {
            os << "%arg" << ait->second;
          } else if (Operation *def = iv.getDefiningOp();
                     def && def->getBlock() == &blk) {
            os << "%op" << reinterpret_cast<uintptr_t>(def);
          } else {
            os << "%ext" << reinterpret_cast<uintptr_t>(iv.getAsOpaquePointer());
          }
          os << ",";
        }
        os << ")";
        for (NamedAttribute ia : inner.getAttrs()) {
          os << ia.getName().getValue() << "=";
          ia.getValue().print(os);
        }
        os << ";";
      }
    }
    os << "}";
  }
  return key;
}

struct LicmVlaPass : public impl::LicmVlaPassBase<LicmVlaPass> {
  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    if (moduleOp->hasAttr("iree.consteval")) return;
    MLIRContext *ctx = &getContext();
    OpBuilder builder(ctx);

    llvm::StringSet<> immutableGlobals;
    moduleOp.walk([&](IREE::Util::GlobalOp g) {
      if (!g.getIsMutable()) {
        immutableGlobals.insert(g.getSymName());
      }
    });

    int64_t hoistedOpsCount = 0;
    int64_t dedupedUnrolledCount = 0;

    // -----------------------------------------------------------------------
    // Path A: True C++ SSA/Region LICM over LoopLikeOpInterface (scf.for,
    // scf.while, vla.iterative_solver_loop) using DominanceInfo + SideEffects.
    // -----------------------------------------------------------------------
    moduleOp.walk([&](LoopLikeOpInterface loop) {
      bool changed = true;
      while (changed) {
        changed = false;
        SmallVector<Operation *> toHoist;
        for (Region *region : loop.getLoopRegions()) {
          for (Block &block : *region) {
            for (Operation &op : block) {
              if (isHoistableOutOfLoop(&op, loop, immutableGlobals)) {
                toHoist.push_back(&op);
              }
            }
          }
        }
        for (Operation *op : toHoist) {
          loop.moveOutOfLoop(op);
          op->setAttr("laser.licm_hoisted", builder.getBoolAttr(true));
          op->setAttr("laser.arena_kind",
                      HAL::ArenaKindAttr::get(ctx, ArenaKind::MultiReaderSlot));
          if (auto ep = op->getAttrOfType<Sched::LogicalEpochAttr>("laser.epoch")) {
            op->setAttr("laser.epoch",
                        Sched::LogicalEpochAttr::get(ctx, ep.getSession(),
                                                     ep.getFrame(), -1, 0));
          }
          hoistedOpsCount++;
          changed = true;
        }
      }
    });

    // -----------------------------------------------------------------------
    // Path B: Unrolled repeated solver stage LICM + structural CSE.
    // Hoists step-invariant weight/prefix subgraphs & invariant conditioning
    // projections out of step >= 0 stages and deduplicates identical invariant
    // computations across unrolled steps.
    // -----------------------------------------------------------------------
    moduleOp.walk([&](Operation *fnOp) {
      if (!isa<func::FuncOp, IREE::Util::FuncOp>(fnOp)) {
        return;
      }
      DominanceInfo domInfo(fnOp);
      llvm::DenseMap<Value, std::string> valKey;
      llvm::StringMap<Operation *> canonicalByKey;
      int64_t nextCanonicalId = 0;
      Operation *firstStepZeroOp = nullptr;

      for (Region &reg : fnOp->getRegions()) {
        for (Block &block : reg) {
          for (Operation &op : block) {
            if (!firstStepZeroOp) {
              if (auto ep = op.getAttrOfType<Sched::LogicalEpochAttr>("laser.epoch")) {
                if (ep.getStep() >= 0) {
                  firstStepZeroOp = &op;
                }
              }
            }
          }
        }
      }

      // If GlobalOptimization replaced/cloned solver ops without laser.epoch,
      // re-detect the first repeated contraction anchor.
      if (!firstStepZeroOp) {
        fnOp->walk([&](IREE::Util::GlobalLoadOp loadOp) {
          if (firstStepZeroOp) {
            return;
          }
          SmallVector<Operation *> matmulUses;
          SmallVector<Value> wl{loadOp.getResult()};
          llvm::SmallPtrSet<Operation *, 16> seen;
          while (!wl.empty()) {
            Value v = wl.pop_back_val();
            for (Operation *user : v.getUsers()) {
              if (!seen.insert(user).second) {
                continue;
              }
              if (isa<linalg::MatmulOp, linalg::BatchMatmulOp>(user)) {
                matmulUses.push_back(user);
              } else if (isa<linalg::TransposeOp, tensor::CollapseShapeOp,
                             tensor::ExpandShapeOp, linalg::GenericOp>(user) &&
                         user->getNumOperands() <= 2) {
                for (Value r : user->getResults()) {
                  wl.push_back(r);
                }
              }
            }
          }
          if (matmulUses.size() >= 2) {
            std::sort(matmulUses.begin(), matmulUses.end(),
                      [](Operation *a, Operation *b) {
                        if (a->getBlock() == b->getBlock()) {
                          return a->isBeforeInBlock(b);
                        }
                        return a < b;
                      });
            firstStepZeroOp = matmulUses.front();
            for (size_t k = 0; k < matmulUses.size(); ++k) {
              matmulUses[k]->setAttr(
                  "laser.epoch",
                  Sched::LogicalEpochAttr::get(ctx, 0, 0,
                                               static_cast<int32_t>(k), 0));
              matmulUses[k]->setAttr(
                  "laser.lane",
                  Sched::LaneKindAttr::get(ctx, LaneKind::Action));
            }
          }
        });
      }

      SmallVector<Operation *> opsToErase;
      for (Region &reg : fnOp->getRegions()) {
        for (Block &block : reg) {
          bool passedStepZero = false;
          int32_t activeActionStep = -1;
          for (Operation &op : llvm::make_early_inc_range(block)) {
            if (&op == firstStepZeroOp) {
              passedStepZero = true;
            }
            if (op.hasTrait<OpTrait::IsTerminator>()) {
              continue;
            }
            if (op.getNumRegions() > 0 &&
                !isa<linalg::LinalgOp, IREE::LinalgExt::AttentionOp>(op)) {
              continue;
            }
            if (passedStepZero) {
              if (auto stepEp =
                      op.getAttrOfType<Sched::LogicalEpochAttr>(
                          "laser.epoch")) {
                if (stepEp.getStep() >= 0) {
                  activeActionStep = stepEp.getStep();
                  if (!op.hasAttr("laser.lane")) {
                    op.setAttr("laser.lane",
                               Sched::LaneKindAttr::get(ctx, LaneKind::Action));
                  }
                }
              }
            }
            if (!isEffectFreeOrImmutableGlobalLoad(&op, immutableGlobals)) {
              continue;
            }
            if (isa<tensor::EmptyOp, arith::ConstantOp>(op)) {
              continue;
            }
            auto ep = op.getAttrOfType<Sched::LogicalEpochAttr>("laser.epoch");
            bool inUnrolledStep = (ep && ep.getStep() >= 0) ||
                                  (firstStepZeroOp && passedStepZero &&
                                   block.getParentOp() == fnOp);
            bool operandsInvariant =
                llvm::all_of(op.getOperands(), [&](Value v) {
                  Operation *def = v.getDefiningOp();
                  if (!def) {
                    // Function block args are loop-invariant prefix/inputs.
                    return inUnrolledStep &&
                           v.getParentRegion()->getParentOp() == fnOp;
                  }
                  if (isa<arith::ConstantOp, tensor::EmptyOp>(def)) {
                    return true;
                  }
                  if (firstStepZeroOp &&
                      def->getBlock() == firstStepZeroOp->getBlock() &&
                      def->isBeforeInBlock(firstStepZeroOp)) {
                    return true;
                  }
                  if (auto defEp =
                          def->getAttrOfType<Sched::LogicalEpochAttr>(
                              "laser.epoch")) {
                    if (defEp.getStep() < 0) {
                      return true;
                    }
                  }
                  return valKey.count(v) > 0;
                });

            if (!operandsInvariant) {
              if (inUnrolledStep && activeActionStep >= 0 &&
                  !isa<IREE::Util::GlobalLoadOp>(op)) {
                if (!op.hasAttr("laser.lane")) {
                  op.setAttr("laser.lane",
                             Sched::LaneKindAttr::get(ctx, LaneKind::Action));
                }
                if (!ep) {
                  op.setAttr("laser.epoch",
                             Sched::LogicalEpochAttr::get(ctx, 0, 0,
                                                          activeActionStep, 0));
                }
              }
              continue;
            }

            std::string key = buildStructuralKey(&op, valKey);
            auto it = canonicalByKey.find(key);
            if (it != canonicalByKey.end() &&
                it->second->getNumResults() == op.getNumResults() &&
                domInfo.dominates(it->second, &op)) {
              bool typesMatch = true;
              for (auto [r1, r2] : llvm::zip(it->second->getResultTypes(),
                                             op.getResultTypes())) {
                if (r1 != r2) {
                  typesMatch = false;
                  break;
                }
              }
              if (typesMatch) {
                op.replaceAllUsesWith(it->second->getResults());
                it->second->setAttr(
                    "laser.arena_kind",
                    HAL::ArenaKindAttr::get(ctx, ArenaKind::MultiReaderSlot));
                opsToErase.push_back(&op);
                dedupedUnrolledCount++;
                continue;
              }
            }

            canonicalByKey[key] = &op;
            for (Value res : op.getResults()) {
              valKey[res] = "v" + std::to_string(nextCanonicalId++);
            }

            if (inUnrolledStep && firstStepZeroOp && &op != firstStepZeroOp &&
                op.getBlock() == firstStepZeroOp->getBlock()) {
              // Hoist any invariant arith.constant / tensor.empty operand
              // defined after firstStepZeroOp so dominance holds.
              bool canMove = llvm::all_of(op.getOperands(), [&](Value v) {
                if (domInfo.properlyDominates(v, firstStepZeroOp)) {
                  return true;
                }
                Operation *def = v.getDefiningOp();
                return def && def->getBlock() == firstStepZeroOp->getBlock() &&
                       isa<arith::ConstantOp, tensor::EmptyOp>(def);
              });
              if (canMove) {
                for (Value v : op.getOperands()) {
                  if (!domInfo.properlyDominates(v, firstStepZeroOp)) {
                    if (Operation *def = v.getDefiningOp()) {
                      def->moveBefore(firstStepZeroOp);
                    }
                  }
                }
                op.moveBefore(firstStepZeroOp);
                op.setAttr("laser.licm_hoisted", builder.getBoolAttr(true));
                op.setAttr("laser.epoch",
                           Sched::LogicalEpochAttr::get(ctx, 0, 0, -1, 0));
                op.setAttr("laser.arena_kind",
                           HAL::ArenaKindAttr::get(ctx,
                                                   ArenaKind::MultiReaderSlot));
                hoistedOpsCount++;
              }
            }
          }
        }
      }

      for (Operation *op : opsToErase) {
        op->erase();
      }
    });

    moduleOp->setAttr("laser.licm_hoisted_ops",
                      builder.getI64IntegerAttr(hoistedOpsCount));
    moduleOp->setAttr("laser.licm_deduped_unrolled_ops",
                      builder.getI64IntegerAttr(dedupedUnrolledCount));
  }
};

// Flow calls are opaque to generic MLIR DCE. Their properties are carried by
// the declaration, and the kernel ABI can also include cache writes. Only
// recognize call families that write exclusively into untied SSA results.
struct StaticFlowCleanup {
  // The parser spells untied results as [-1, ...]. The builder may omit the
  // attribute entirely. Reject actual in-place writes in either representation.
  static bool hasTies(Operation *op) {
    auto ties = op->getAttrOfType<ArrayAttr>("tied_operands");
    return ties && llvm::any_of(ties, [](Attribute attr) {
      auto index = dyn_cast<IntegerAttr>(attr);
      return !index || index.getInt() != -1;
    });
  }

  explicit StaticFlowCleanup(ModuleOp module) : module(module) {
    for (auto fn : module.getOps<IREE::Flow::FuncOp>()) {
      if (fn.getSymName().starts_with("__laser_hal_cmd_") && fn.isPrivate() &&
          fn->hasAttr("nosideeffects") && !hasTies(fn) &&
          fn->hasAttrOfType<StringAttr>("laser_hal.kernel_spec")) {
        declarations[fn.getSymName()] = fn;
      }
    }
  }

  StringRef spec(IREE::Flow::CallOp call) const {
    if (!call || hasTies(call) || !call.getNumResults()) {
      return {};
    }
    auto fn = declarations.lookup(call.getCallee());
    if (!fn) return {};
    return fn->getAttrOfType<StringAttr>("laser_hal.kernel_spec").getValue();
  }

  static bool isView(Operation *op) {
    return isa<IREE::Flow::TensorReshapeOp, IREE::Flow::TensorBitCastOp,
               tensor::ExpandShapeOp, tensor::CollapseShapeOp>(op);
  }

  static bool isPureHelper(StringRef kernel) {
    return kernel == "laser_fused_qkv_rope_split_sm120" ||
           kernel == "laser_patch_conv_sm120" ||
           kernel == "laser_reduce_generic_sm120" ||
           kernel == "laser_transpose_nd_sm120" ||
           kernel == "laser_slice_insert_pad_sm120" ||
           kernel == "laser_gather_embed_sm120" ||
           kernel == "laser_elem_generic_sm120";
  }

  static bool parseList(StringRef text, SmallVectorImpl<int64_t> &list) {
    SmallVector<StringRef> parts;
    text.split(parts, 'x');
    for (StringRef part : parts) {
      int64_t dim;
      if (part.getAsInteger(10, dim)) return false;
      list.push_back(dim);
    }
    return true;
  }

  // Require a lossless, operand-free permutation. A same-shape transpose of
  // equal-length axes is *not* evidence that the permutation is the identity.
  bool permutation(IREE::Flow::CallOp op, SmallVectorImpl<int64_t> &perm) const {
    StringRef text = spec(op);
    if (!text.consume_front("laser_transpose_nd_sm120|") ||
        op.getNumOperands() != 1 || op.getNumResults() != 1) {
      return false;
    }
    auto src = dyn_cast<RankedTensorType>(op.getOperand(0).getType());
    auto dst = dyn_cast<RankedTensorType>(op.getResult(0).getType());
    if (!src || !dst || !src.hasStaticShape() || !dst.hasStaticShape() ||
        src.getRank() != dst.getRank() || src.getElementType() != dst.getElementType() ||
        src.getEncoding() || dst.getEncoding()) {
      return false;
    }
    SmallVector<StringRef> fields;
    text.split(fields, ',');
    if (fields.size() != 5) return false;
    int64_t rank = -1;
    SmallVector<int64_t> shape;
    StringRef inType, outType;
    for (StringRef field : fields) {
      auto [key, value] = field.split('=');
      if (key == "nd") {
        if (value.getAsInteger(10, rank)) return false;
      } else if (key == "shape") {
        if (!parseList(value, shape)) return false;
      } else if (key == "perm") {
        if (!parseList(value, perm)) return false;
      } else if (key == "dtype_in") {
        inType = value;
      } else if (key == "dtype_out") {
        outType = value;
      } else {
        return false;
      }
    }
    if (rank != src.getRank() || src.getShape() != ArrayRef<int64_t>(shape) ||
        perm.size() != shape.size() || inType.empty() || inType != outType) {
      return false;
    }
    SmallVector<bool> seen(perm.size(), false);
    for (auto [i, axis] : llvm::enumerate(perm)) {
      if (axis < 0 || axis >= rank || seen[axis] ||
          src.getDimSize(axis) != dst.getDimSize(i)) {
        return false;
      }
      seen[axis] = true;
    }
    return true;
  }

  void foldIdentityPermutations() {
    module.walk([&](IREE::Flow::CallOp tail) {
      if (tail.use_empty()) return;
      SmallVector<int64_t> composed;
      IREE::Flow::CallOp cur = tail;
      while (cur) {
        SmallVector<int64_t> perm;
        if (!permutation(cur, perm)) return;
        if (composed.empty()) {
          composed = std::move(perm);
        } else {
          for (int64_t &axis : composed) axis = perm[axis];
        }
        Value src = cur.getOperand(0);
        if (src.getType() == tail.getResult(0).getType() &&
            llvm::all_of(llvm::enumerate(composed), [](auto pair) {
              return static_cast<int64_t>(pair.index()) == pair.value();
            })) {
          tail.getResult(0).replaceAllUsesWith(src);
          ++foldedPermutations;
          return;
        }
        cur = src.getDefiningOp<IREE::Flow::CallOp>();
      }
    });
  }

  void eraseDeadHelpers() {
    // Reverse SSA order removes arbitrary-length dead chains. A shared
    // intermediate survives as long as at least one consumer remains.
    SmallVector<Operation *> candidates;
    module.walk([&](Operation *op) {
      if (isView(op)) {
        candidates.push_back(op);
      } else if (auto call = dyn_cast<IREE::Flow::CallOp>(op)) {
        if (isPureHelper(spec(call).split('|').first)) candidates.push_back(op);
      }
    });
    for (Operation *op : llvm::reverse(candidates)) {
      if (!op->use_empty()) continue;
      erasedCalls += isa<IREE::Flow::CallOp>(op);
      op->erase();
    }
  }

  void run() {
    foldIdentityPermutations();
    eraseDeadHelpers();
    OpBuilder b(module.getContext());
    module->setAttr("laser.identity_permutation_chains",
                    b.getI64IntegerAttr(foldedPermutations));
    module->setAttr("laser.dead_helper_calls", b.getI64IntegerAttr(erasedCalls));
  }

  ModuleOp module;
  llvm::StringMap<IREE::Flow::FuncOp> declarations;
  int64_t foldedPermutations = 0;
  int64_t erasedCalls = 0;
};

} // namespace

void optimizeStaticFlow(ModuleOp moduleOp) {
  StaticFlowCleanup(moduleOp).run();
}

// Stream preparation expands long static loops. At that point a time index
// formerly carried by scf.for can become a constant data-flow chain. Hoist
// only pure, untied computations with a complete immutable operand proof.
// A value that depends on an image, action, state, or function argument is
// deliberately excluded, even if all shapes and weights are static.
void hoistStaticCommands(ModuleOp module) {
  StaticFlowCleanup cleanup(module);
  IREE::Util::InitializerOp init;
  for (auto candidate : module.getOps<IREE::Util::InitializerOp>()) {
    if (candidate->hasAttr("laser.hoisted_init")) {
      if (init) return;
      init = candidate;
    }
  }
  if (!init || !llvm::hasSingleElement(init.getBody())) return;
  Block &body = init.getBody().front();
  llvm::StringMap<Value> initialized;
  llvm::DenseSet<StringRef> unsafe;
  module.walk([&](IREE::Util::GlobalStoreOp st) {
    if (st->getBlock() != &body || !initialized.try_emplace(st.getGlobal(), st.getValue()).second)
      unsafe.insert(st.getGlobal());
  });
  llvm::StringMap<IREE::Util::GlobalOp> globals;
  for (auto global : module.getOps<IREE::Util::GlobalOp>()) {
    if (!global.getIsMutable() && global.isPrivate() && !unsafe.contains(global.getSymName()) &&
        isa<RankedTensorType>(global.getType()))
      globals[global.getSymName()] = global;
  }
  auto isEligible = [&](IREE::Flow::CallOp call) {
    StringRef key = cleanup.spec(call).split('|').first;
    return StaticFlowCleanup::isPureHelper(key) || key == "cublaslt_bf16_tc" ||
           key == "laser_cutlass_sm120_uncovered_gemm" || key == "xinfer_smallm_tma_gemm_sm120" ||
           key == "laser_mxfp8_epilogue_gemm_sm120" || key == "laser_nvfp4_epilogue_gemm_sm120" ||
           key == "laser_curated_bf16_skinny_sm120" || key == "laser_curated_w8a16_skinny_sm120" ||
           key == "laser_curated_w4a16_skinny_sm120" || key == "laser_curated_w8a8_skinny_sm120" ||
           key == "laser_curated_tile_mxfp8_sm120" || key == "laser_curated_tile_nvfp4_sm120" ||
           key == "laser_fused_act_quant_sm120";
  };
  int64_t count = 0, persistentBytes = 0, globalId = 0;
  OpBuilder ib(body.getTerminator());
  OpBuilder mb(init);
  llvm::DenseMap<std::pair<Type, Attribute>, Value> constants;
  for (Operation &op : body.without_terminator()) {
    if (auto c = dyn_cast<IREE::Flow::TensorConstantOp>(op))
      constants[{c.getType(), c.getValueAttr()}] = c.getResult();
  }
  auto peak = module->getAttrOfType<IntegerAttr>("laser.peak_vram_bytes");
  auto budget = module->getAttrOfType<IntegerAttr>("laser.vram_budget_bytes");
  for (auto fn : module.getOps<IREE::Util::FuncOp>()) {
    // Never speculate work from a conditional region or across a device change.
    if (!llvm::hasSingleElement(fn.getBody())) continue;
    if (auto device = fn->getAttr("stream.affinity.default"))
      if (device != init->getAttr("stream.affinity.default")) continue;
    Block &block = fn.getBody().front();
    llvm::DenseSet<Operation *> eligible;
    SmallVector<Operation *> order;
    for (Operation &op : block.without_terminator()) {
      if (!op.getNumResults() || op.getNumRegions()) continue;
      if (auto load = dyn_cast<IREE::Util::GlobalLoadOp>(op)) {
        auto g = globals.lookup(load.getGlobal());
        if (!g || g.getType() != load.getType()) continue;
        if (auto defined = initialized.lookup(load.getGlobal())) {
          if (defined.getType() != g.getType()) continue;
        } else if (!isa_and_nonnull<TypedAttr>(g.getInitialValueAttr())) {
          continue;
        }
      } else if (auto call = dyn_cast<IREE::Flow::CallOp>(op)) {
        if (!isEligible(call) || !llvm::all_of(op.getResultTypes(), [](Type t) {
              auto ty = dyn_cast<RankedTensorType>(t);
              return ty && ty.hasStaticShape() && !ty.getEncoding();
            })) continue;
      } else if (!StaticFlowCleanup::isView(&op) &&
                 !isa<arith::ConstantOp, IREE::Flow::TensorConstantOp,
                      IREE::Flow::TensorSplatOp>(&op)) {
        continue;
      }
      if (!llvm::all_of(op.getOperands(), [&](Value v) {
            return eligible.contains(v.getDefiningOp());
          })) continue;
      order.push_back(&op);
      eligible.insert(&op);
    }

    // Views on the cut remain in the function. Several different views of
    // one immutable result must share the same persistent allocation.
    llvm::DenseSet<Value> escapes;
    llvm::DenseSet<Operation *> needed;
    int64_t addedBytes = 0;
    for (Operation *op : llvm::reverse(order)) {
      bool view = StaticFlowCleanup::isView(op);
      if (view || isa<IREE::Flow::CallOp>(op)) {
        for (Value v : op->getResults()) {
          if (!escapes.contains(v) && llvm::all_of(v.getUsers(), [&](Operation *u) {
                return eligible.contains(u);
              })) continue;
          if (view) {
            escapes.insert(op->getOperand(0));
          } else {
            escapes.insert(v);
            needed.insert(op);
            addedBytes += llvm::alignTo(estimateTensorTypeBytes(v.getType()), 256);
          }
        }
      }
      if (needed.contains(op)) {
        for (Value v : op->getOperands()) needed.insert(v.getDefiningOp());
      }
    }
    if (needed.empty() || (peak && budget &&
        addedBytes > budget.getInt() - peak.getInt() - persistentBytes)) continue;
    persistentBytes += addedBytes;
    IRMapping mapping;
    for (Operation *op : order) {
      if (!needed.contains(op)) continue;
      if (auto load = dyn_cast<IREE::Util::GlobalLoadOp>(op)) {
        // Forward initialized values, including packed weights. Do not issue
        // a global load before Stream has materialized the parameter store.
        Value value = initialized.lookup(load.getGlobal());
        if (!value) {
          auto g = globals.lookup(load.getGlobal());
          auto attr = cast<TypedAttr>(g.getInitialValueAttr());
          auto &param = constants[{g.getType(), attr}];
          if (!param) param = IREE::Flow::TensorConstantOp::create(
              ib, load.getLoc(), g.getType(), attr).getResult();
          value = param;
        }
        mapping.map(load.getResult(), value);
      } else {
        ib.clone(*op, mapping);
        count += isa<IREE::Flow::CallOp>(op);
      }
    }
    for (Operation *op : order) {
      if (!isa<IREE::Flow::CallOp>(op)) continue;
      OpBuilder rb(op);
      for (Value v : op->getResults()) {
        if (!escapes.contains(v)) continue;
        std::string name;
        do { name = "__laser_invariant_" + std::to_string(globalId++); }
        while (module.lookupSymbol(name));
        auto global = IREE::Util::GlobalOp::create(mb, op->getLoc(), name, false, v.getType());
        SymbolTable::setSymbolVisibility(global, SymbolTable::Visibility::Private);
        global.createStoreOp(op->getLoc(), mapping.lookup(v), ib);
        auto load = global.createLoadOp(op->getLoc(), rb);
        load.setGlobalImmutable(true);
        v.replaceAllUsesWith(load.getLoadedGlobalValue());
      }
    }
    for (Operation *op : llvm::reverse(order)) {
      if (op->use_empty()) op->erase();
    }
  }

  Builder b(module.getContext());
  module->setAttr("laser.static_hoisted_calls", b.getI64IntegerAttr(count));
  module->setAttr("laser.static_hoisted_bytes", b.getI64IntegerAttr(persistentBytes));
  if (persistentBytes) {
    for (StringRef key : {"laser.constant_bank_bytes", "laser.peak_vram_bytes"}) {
      if (auto size = module->getAttrOfType<IntegerAttr>(key))
        module->setAttr(key, b.getI64IntegerAttr(size.getInt() + persistentBytes));
    }
  }
}

} // namespace mlir::iree_compiler::IREE::LaserVLA
