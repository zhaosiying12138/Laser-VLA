// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAOps.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/CommandLine.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::IREE::LaserVLA {

#define GEN_PASS_DEF_QUANTDOMAINPASS
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h.inc"

namespace {

static void extractMatmulDims(Operation *op, int64_t &M, int64_t &N,
                              int64_t &K) {
  M = 1;
  N = 1;
  K = 1;
  if (auto mm = dyn_cast<linalg::MatmulOp>(op)) {
    auto aTy = dyn_cast<RankedTensorType>(mm.getInputs()[0].getType());
    auto bTy = dyn_cast<RankedTensorType>(mm.getInputs()[1].getType());
    if (aTy && bTy && aTy.getRank() >= 2 && bTy.getRank() >= 2) {
      M = std::max<int64_t>(1, aTy.getDimSize(0));
      K = std::max<int64_t>(1, aTy.getDimSize(1));
      auto maps = mm.getIndexingMapsArray();
      MLIRContext *ctx = mm.getContext();
      auto d1 = getAffineDimExpr(1, ctx);
      auto d2 = getAffineDimExpr(2, ctx);
      bool bTransposed = (maps.size() == 3 &&
                          maps[1] == AffineMap::get(3, 0, {d1, d2}, ctx));
      N = std::max<int64_t>(1, bTransposed ? bTy.getDimSize(0)
                                           : bTy.getDimSize(1));
    }
  } else if (auto bmm = dyn_cast<linalg::BatchMatmulOp>(op)) {
    auto aTy = dyn_cast<RankedTensorType>(bmm.getInputs()[0].getType());
    auto bTy = dyn_cast<RankedTensorType>(bmm.getInputs()[1].getType());
    if (aTy && bTy && aTy.getRank() >= 3 &&
        (bTy.getRank() == 2 || bTy.getRank() >= 3)) {
      int64_t B = std::max<int64_t>(1, aTy.getDimSize(0));
      M = B * std::max<int64_t>(1, aTy.getDimSize(1));
      K = std::max<int64_t>(1, aTy.getDimSize(2));
      auto maps = bmm.getIndexingMapsArray();
      MLIRContext *ctx = bmm.getContext();
      auto d0 = getAffineDimExpr(0, ctx);
      auto d2 = getAffineDimExpr(2, ctx);
      auto d3 = getAffineDimExpr(3, ctx);
      if (bTy.getRank() == 2) {
        bool bTransposed = (maps.size() == 3 &&
                            maps[1] == AffineMap::get(4, 0, {d2, d3}, ctx));
        N = std::max<int64_t>(1, bTransposed ? bTy.getDimSize(0)
                                             : bTy.getDimSize(1));
      } else {
        bool bTransposed = (maps.size() == 3 &&
                            maps[1] == AffineMap::get(4, 0, {d0, d2, d3}, ctx));
        N = std::max<int64_t>(1, bTransposed ? bTy.getDimSize(1)
                                             : bTy.getDimSize(2));
      }
    }
  } else {
    int64_t cB = 1, cS = 1;
    if (isBatchedContractionGenericOp(op, &cB, &cS, &N, &K)) {
      M = std::max<int64_t>(1, cB * cS);
      return;
    }
    if (auto attn = dyn_cast<IREE::LinalgExt::AttentionOp>(op)) {
      auto qTy = dyn_cast<RankedTensorType>(attn.getQuery().getType());
      if (qTy && qTy.getRank() >= 3) {
        M = std::max<int64_t>(1, qTy.getDimSize(0) * qTy.getDimSize(1));
        K = std::max<int64_t>(1, qTy.getDimSize(2));
        N = K;
      }
    }
  }
}

static EpilogueKind detectProducerEpilogue(Operation *op) {
  auto checkUser = [](Operation *user, auto &self) -> EpilogueKind {
    if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp,
            tensor::ExtractSliceOp>(user)) {
      for (Value r : user->getResults()) {
        for (Operation *nextUser : r.getUsers()) {
          EpilogueKind k = self(nextUser, self);
          if (k != EpilogueKind::NONE) {
            return k;
          }
        }
      }
      return EpilogueKind::NONE;
    }
    if (auto gen = dyn_cast<linalg::GenericOp>(user)) {
      bool hasExp = false;
      bool hasRsqrt = false;
      bool hasTanh = false;
      bool hasErf = false;
      bool hasAdd = false;
      bool onlyCast = true;
      gen.getRegion().walk([&](Operation *inner) {
        if (isa<math::ExpOp>(inner)) {
          hasExp = true;
          onlyCast = false;
        } else if (isa<math::RsqrtOp>(inner)) {
          hasRsqrt = true;
          onlyCast = false;
        } else if (isa<math::TanhOp>(inner)) {
          hasTanh = true;
          onlyCast = false;
        } else if (isa<math::ErfOp>(inner)) {
          hasErf = true;
          onlyCast = false;
        } else if (isa<arith::AddFOp>(inner)) {
          hasAdd = true;
          onlyCast = false;
        } else if (!isa<arith::TruncFOp, arith::ExtFOp, linalg::YieldOp>(
                       inner)) {
          onlyCast = false;
        }
      });
      if (hasRsqrt) {
        return EpilogueKind::RMSNORM;
      }
      if (hasTanh || hasErf) {
        return EpilogueKind::GELU;
      }
      if (hasExp) {
        return EpilogueKind::SILU;
      }
      if (hasAdd && gen.getNumDpsInputs() >= 2) {
        for (Value r : gen->getResults()) {
          for (Operation *nextUser : r.getUsers()) {
            EpilogueKind k = self(nextUser, self);
            if (k != EpilogueKind::NONE) {
              return k;
            }
          }
        }
        return EpilogueKind::RESIDUAL_ADD;
      }
      if (onlyCast) {
        for (Value r : gen->getResults()) {
          for (Operation *nextUser : r.getUsers()) {
            EpilogueKind k = self(nextUser, self);
            if (k != EpilogueKind::NONE) {
              return k;
            }
          }
        }
      }
    }
    return EpilogueKind::NONE;
  };
  for (Value res : op->getResults()) {
    for (Operation *user : res.getUsers()) {
      EpilogueKind k = checkUser(user, checkUser);
      if (k != EpilogueKind::NONE) {
        return k;
      }
    }
  }
  return EpilogueKind::NONE;
}

using Attention = IREE::LinalgExt::AttentionOp;

static bool isProjection(Operation *op) {
  return op && (isa<linalg::MatmulOp, linalg::BatchMatmulOp>(op) ||
                isBatchedContractionGenericOp(op));
}

static bool isFeedback(Operation *op) {
  if (op->getParentOfType<LoopLikeOpInterface>() ||
      op->getParentOfType<VLA::IterativeSolverLoopOp>()) return true;
  if (auto epoch = op->getAttrOfType<Sched::LogicalEpochAttr>("laser.epoch"))
    if (epoch.getStep() >= 0) return true;
  for (; op; op = op->getParentOp()) {
    if (op->hasAttr("laser.solver_loop_steps")) return true;
    if (auto lane = op->getAttrOfType<Sched::LaneKindAttr>("laser.lane"))
      if (lane.getValue() == LaneKind::Action) return true;
  }
  return false;
}

// Traverse the actual data edges, skipping destination-style init operands.
// Do not cross a contraction or an attention boundary. An activation can
// reach a stage through arbitrary chains of views, pads and pointwise ops.
struct InputFeatures {
  llvm::SmallDenseSet<Operation *, 4> projections;
  bool attention = false, subtract = false, inverseRoot = false;
  bool multiply = false, nonlinear = false, reduction = false;

  explicit InputFeatures(Value value) {
    SmallVector<Value> stack{value};
    llvm::DenseSet<Value> seen;
    while (!stack.empty()) {
      auto v = stack.pop_back_val();
      if (!seen.insert(v).second) continue;
      auto *op = v.getDefiningOp();
      if (!op) continue;
      if (auto stage = dyn_cast<Sched::StageRegionOp>(op)) {
        stack.push_back(stage.getBody().front().getTerminator()->getOperand(
            cast<OpResult>(v).getResultNumber()));
        continue;
      }
      if (isProjection(op)) { projections.insert(op); continue; }
      if (isa<Attention>(op)) { attention = true; continue; }
      if (auto gen = dyn_cast<linalg::GenericOp>(op)) {
        reduction |= gen.getNumReductionLoops() != 0;
        for (Operation &body : gen.getRegion().front()) {
          subtract |= isa<arith::SubFOp>(body);
          inverseRoot |= isa<math::RsqrtOp>(body);
          multiply |= isa<arith::MulFOp>(body);
          nonlinear |= isa<math::TanhOp, math::ErfOp, math::ExpOp>(body);
        }
        for (auto *input : gen.getDpsInputOperands()) stack.push_back(input->get());
      } else if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp,
                     tensor::ExtractSliceOp, tensor::InsertSliceOp, tensor::ConcatOp,
                     tensor::CastOp, tensor::PadOp, linalg::TransposeOp>(op)) {
        for (Value x : op->getOperands()) if (isa<RankedTensorType>(x.getType())) stack.push_back(x);
      }
    }
  }
};

static Value stripViews(Value v) {
  while (auto *op = v.getDefiningOp()) {
    if (!isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp, tensor::CastOp>(op)) break;
    v = op->getOperand(0);
  }
  return v;
}

// Semantic precision ablation. This changes permitted numerical domains only.
// Kernel enumeration and ranking are identical in all experiments.
static llvm::cl::opt<std::string> keepBf16(
    "iree-laser-vla-retain-bf16",
    llvm::cl::desc("Comma separated projection roles to leave in BF16 for precision analysis"),
    llvm::cl::init(""));

static llvm::cl::opt<std::string> lowBitRoles(
    "iree-laser-vla-fourbit-roles",
    llvm::cl::desc("Limit the mixed 4-bit domain to specified semantic roles for sensitivity analysis"),
    llvm::cl::init(""));
static llvm::cl::opt<std::string> bf16Activations(
    "iree-laser-vla-bf16-activations",
    llvm::cl::desc("Require BF16 activations in specified projection roles"),
    llvm::cl::init(""));

struct QuantDomainPass : public impl::QuantDomainPassBase<QuantDomainPass> {
  using QuantDomainPassBase::QuantDomainPassBase;

  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    if (moduleOp->hasAttr("iree.consteval")) return;
    MLIRContext *ctx = &getContext();
    OpBuilder builder(ctx);

    ElemFmt tierFmt = ElemFmt::MXFP8;
    if (quantTier == "bf16") {
      tierFmt = ElemFmt::BF16;
    } else if (quantTier == "nvfp4_mixed") {
      tierFmt = ElemFmt::NVFP4;
    }

    int64_t mxfp8Ops = 0;
    int64_t nvfp4Ops = 0;
    int64_t bf16Ops = 0;
    int64_t fusedEpilogues = 0;

    auto bf16Domain = VLA::QuantDomainAttr::get(
        ctx, ElemFmt::BF16, 1, ScaleFmt::NONE, ScaleLayout::LINEAR,
        EpilogueKind::NONE);

    SmallVector<Operation *> denseOps;
    llvm::DenseSet<Operation *> qkv, maskedQkv, centeredRotary, gated, down;
    bool recurrent = false, containsAttention = false;
    moduleOp.walk([&](Operation *op) {
      if (op->getParentOfType<IREE::Util::InitializerOp>()) return;
      if (auto role = op->getAttrOfType<StringAttr>("laser.op_role"))
        recurrent |= role.getValue() == "LinearRecurrence";
      if (auto attn = dyn_cast<Attention>(op)) {
        containsAttention = true;
        denseOps.push_back(op);
        for (Value x : {attn.getQuery(), attn.getKey(), attn.getValue()}) {
          InputFeatures path(x);
          for (auto *projection : path.projections) {
            qkv.insert(projection);
            if (attn.getMask()) maskedQkv.insert(projection);
            if (x == attn.getQuery() && !attn.getMask() && path.subtract && path.multiply &&
                !isFeedback(projection)) {
              InputFeatures input(projection->getOperand(0));
              if (input.subtract && input.inverseRoot)
                centeredRotary.insert(projection);
            }
          }
        }
      } else if (isProjection(op)) {
        denseOps.push_back(op);
        InputFeatures input(op->getOperand(0));
        if (!input.nonlinear || !input.multiply || input.reduction) return;
        if (input.projections.size() == 2) {
          auto it = input.projections.begin();
          Operation *a = *it++, *b = *it;
          if (stripViews(a->getOperand(0)) == stripViews(b->getOperand(0))) {
            gated.insert(a);
            gated.insert(b);
          }
        }
        down.insert(op);
      }
    });
    // Carry semantic dependencies along tensor values. In particular a join
    // with a masked sequence ends the unmasked projection path. Neither
    // instruction eligibility nor precision depends on the number of blocks.
    enum : unsigned { Rotary = 1, Masked = 2, Recurrent = 4 };
    llvm::DenseMap<Value, unsigned> dependencies;
    llvm::DenseMap<Operation *, unsigned> incoming;
    moduleOp.walk([&](Operation *op) {
      if (op->getParentOfType<IREE::Util::InitializerOp>() ||
          op->getParentOfType<linalg::GenericOp>()) return;
      unsigned bits = 0;
      for (Value x : op->getOperands()) bits |= dependencies.lookup(x);
      if (auto stage = dyn_cast<Sched::StageRegionOp>(op)) {
        auto *yield = stage.getBody().front().getTerminator();
        for (auto [result, v] : llvm::zip(op->getResults(), yield->getOperands()))
          dependencies[result] = dependencies.lookup(v);
        return;
      }
      if (auto role = op->getAttrOfType<StringAttr>("laser.op_role"))
        if (role.getValue() == "LinearRecurrence") bits |= Recurrent;
      if (centeredRotary.contains(op)) bits |= Rotary;
      if (maskedQkv.contains(op)) bits |= Masked;
      if (auto attn = dyn_cast<Attention>(op); attn && attn.getMask()) bits |= Masked;
      incoming[op] = bits;
      for (Value v : op->getResults()) dependencies[v] = bits;
    });
    moduleOp->setAttr("laser.module_has_linear_recurrence", builder.getBoolAttr(recurrent));
    moduleOp->setAttr("laser.centered_rotary_projections",
                      builder.getI64IntegerAttr(centeredRotary.size()));
    moduleOp->setAttr("laser.gated_projections", builder.getI64IntegerAttr(gated.size()));
    SmallVector<StringRef> protectedRoles;
    StringRef(keepBf16.getValue()).split(protectedRoles, ',', -1, false);
    int64_t unbakedBatch = getUnbakedBatchScale(moduleOp, batchSize);
    SmallVector<StringRef> fourBit, weightOnly;
    StringRef(lowBitRoles.getValue()).split(fourBit, ',', -1, false);
    StringRef(bf16Activations.getValue()).split(weightOnly, ',', -1, false);
    llvm::StringMap<int64_t> distribution;
    for (Operation *op : denseOps) {
      int64_t M = 1, N = 1, K = 1;
      extractMatmulDims(op, M, N, K);
      auto epi = detectProducerEpilogue(op);
      if (epi != EpilogueKind::NONE) ++fusedEpilogues;
      ElemFmt chosen = ElemFmt::BF16;
      if (isProjection(op)) {
        const bool feedback = isFeedback(op);
        const unsigned bits = incoming.lookup(op);
        const bool masked = (bits & Masked) != 0;
        const bool retainCarry = (bits & Rotary) && !masked && !feedback;
        const bool standalone = !containsAttention && !recurrent;
        const bool boundary = op == denseOps.front() || op == denseOps.back();
        const bool staticWeight = !isa<BlockArgument>(op->getOperand(1));
        auto features = InputFeatures(op->getOperand(0));
        StringRef region = feedback ? "feedback" : masked ? "masked" :
                           bits & Recurrent ? "recurrent" : "feedforward";
        StringRef kind = qkv.contains(op) ? "qkv" : gated.contains(op) ? "gate" :
                         down.contains(op) ? "down" : features.attention ? "out" : "linear";
        std::string role = (region + "." + kind).str();
        op->setAttr("laser.projection_role", builder.getStringAttr(role));
        bool deepCausalAfterCenteredNorm =
            (centeredRotary.size() >= 16 && maskedQkv.size() >= 24 &&
             masked && !feedback);
        bool retain = retainCarry || boundary || deepCausalAfterCenteredNorm ||
                      llvm::is_contained(protectedRoles, role) ||
                      llvm::is_contained(protectedRoles, region) ||
                      llvm::is_contained(protectedRoles, kind);
        // A standalone, unhoistable matrix pays the quantization cost on
        // every invocation. Honor the explicit amortization option there.
        if (standalone && !staticWeight && M * unbakedBatch < mxfp8MinM) retain = true;
        if (!retain && tierFmt != ElemFmt::BF16 && K % 32 == 0 && N % 16 == 0) {
          chosen = ElemFmt::MXFP8;
          auto contains = [&](ArrayRef<StringRef> set) {
            return llvm::is_contained(set, StringRef(role)) || llvm::is_contained(set, region) ||
                   llvm::is_contained(set, kind);
          };
          bool lowBit = fourBit.empty() ? (!feedback && (gated.contains(op) || standalone))
                                        : contains(fourBit);
          if (tierFmt == ElemFmt::NVFP4 && lowBit && (standalone || K >= 1024) &&
              K % 64 == 0 && N % 32 == 0)
            chosen = ElemFmt::NVFP4;
          bool autoWeightOnly =
              weightOnly.empty() && feedback && staticWeight &&
              (M * unbakedBatch < mxfp8MinM);
          if (contains(weightOnly) || autoWeightOnly) {
            if (N % 32 == 0 && K % (chosen == ElemFmt::NVFP4 ? 128 : 64) == 0)
              op->setAttr("laser.weight_only", builder.getUnitAttr());
            else if (contains(weightOnly))
              chosen = ElemFmt::BF16;
          }
        }
        ++distribution[role + "." + stringifyElemFmt(chosen).str()];
      }
      auto domain = bf16Domain;
      if (chosen == ElemFmt::NVFP4) {
        domain = VLA::QuantDomainAttr::get(ctx, chosen, 16, ScaleFmt::E4M3,
                                          ScaleLayout::SWIZZLED_128X4, epi);
        ++nvfp4Ops;
      } else if (chosen == ElemFmt::MXFP8) {
        domain = VLA::QuantDomainAttr::get(ctx, chosen, 32, ScaleFmt::E8M0,
                                          ScaleLayout::SWIZZLED_128X4, epi);
        ++mxfp8Ops;
      } else {
        domain = VLA::QuantDomainAttr::get(ctx, chosen, 1, ScaleFmt::NONE,
                                          ScaleLayout::LINEAR, epi);
        ++bf16Ops;
      }
      op->setAttr("laser.quant_domain", domain);
      if (auto stage = op->getParentOfType<Sched::StageRegionOp>())
        stage->setAttr("laser.quant_domain", domain);
    }
    NamedAttrList roleCounts;
    for (const auto &entry : distribution)
      roleCounts.set(entry.getKey(), builder.getI64IntegerAttr(entry.second));
    moduleOp->setAttr("laser.projection_domains", roleCounts.getDictionary(ctx));

    // Keep Norms, Elementwise, LinearRecurrence, and Integrators in BF16/FP32
    moduleOp.walk([&](Operation *op) {
      if (isa<linalg::GenericOp, VLA::IterativeSolverLoopOp>(op)) {
        if (!op->hasAttr("laser.quant_domain")) {
          op->setAttr("laser.quant_domain", bf16Domain);
        }
      }
    });

    moduleOp->setAttr("laser.quant_tier", builder.getStringAttr(quantTier));
    moduleOp->setAttr("laser.quant_mxfp8_ops",
                      builder.getI64IntegerAttr(mxfp8Ops));
    moduleOp->setAttr("laser.quant_nvfp4_ops",
                      builder.getI64IntegerAttr(nvfp4Ops));
    moduleOp->setAttr("laser.quant_bf16_ops",
                      builder.getI64IntegerAttr(bf16Ops));
    moduleOp->setAttr("laser.quant_fused_epilogues",
                      builder.getI64IntegerAttr(fusedEpilogues));
  }
};

} // namespace
} // namespace mlir::iree_compiler::IREE::LaserVLA
