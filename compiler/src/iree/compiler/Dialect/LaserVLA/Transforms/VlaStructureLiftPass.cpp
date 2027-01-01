// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAOps.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringMap.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::IREE::LaserVLA {

#define GEN_PASS_DEF_VLASTRUCTURELIFTPASS
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h.inc"

namespace {

static bool isImagePackConv(linalg::Conv2DNchwFchwOp convOp) {
  auto inputTy = dyn_cast<RankedTensorType>(convOp.getInputs()[0].getType());
  if (!inputTy || inputTy.getRank() != 4) {
    return false;
  }
  // 3-channel RGB image patch embedding with spatial dim >= 56
  return inputTy.getDimSize(1) <= 4 && inputTy.getDimSize(2) >= 56;
}

static Value stripShapeReshapes(Value v) {
  while (Operation *def = v.getDefiningOp()) {
    if (auto col = dyn_cast<tensor::CollapseShapeOp>(def)) {
      v = col.getSrc();
    } else if (auto exp = dyn_cast<tensor::ExpandShapeOp>(def)) {
      v = exp.getSrc();
    } else {
      break;
    }
  }
  return v;
}

static bool isGenericOpContaining(Operation *op, StringRef innerOpName) {
  auto gen = dyn_cast_or_null<linalg::GenericOp>(op);
  if (!gen || gen.getNumReductionLoops() != 0) {
    return false;
  }
  bool found = false;
  for (Operation &inner : gen.getRegion().front()) {
    if (inner.getName().getStringRef() == innerOpName) {
      found = true;
    }
  }
  return found;
}

static Value unwrapExtfToBf16(Value v) {
  auto gen = dyn_cast_or_null<linalg::GenericOp>(v.getDefiningOp());
  if (!gen || gen.getNumDpsInputs() != 1 || gen.getNumReductionLoops() != 0) {
    return {};
  }
  bool hasExtf = false;
  for (Operation &inner : gen.getRegion().front()) {
    if (isa<arith::ExtFOp>(inner)) {
      hasExtf = true;
    } else if (!isa<linalg::YieldOp>(inner)) {
      return {};
    }
  }
  if (!hasExtf) {
    return {};
  }
  Value src = gen.getDpsInputOperand(0)->get();
  auto srcTy = dyn_cast<RankedTensorType>(src.getType());
  if (srcTy && srcTy.getElementType().isBF16()) {
    return src;
  }
  return {};
}

static Value unwrapExpToPreExpF32(Value v) {
  auto gen = dyn_cast_or_null<linalg::GenericOp>(v.getDefiningOp());
  if (!gen || gen.getNumDpsInputs() != 1 || gen.getNumReductionLoops() != 0) {
    return {};
  }
  bool hasExp = false;
  for (Operation &inner : gen.getRegion().front()) {
    if (isa<math::ExpOp>(inner)) {
      hasExp = true;
    } else if (!isa<linalg::YieldOp>(inner)) {
      return {};
    }
  }
  if (!hasExp) {
    return {};
  }
  Value src = gen.getDpsInputOperand(0)->get();
  auto srcTy = dyn_cast<RankedTensorType>(src.getType());
  if (srcTy && srcTy.getElementType().isF32()) {
    return src;
  }
  return {};
}

// Optionally unwraps sigmoid(b_raw_f32): divf(1.0, addf(1.0, exp(negf(x))))
static Value unwrapSigmoidToRawF32(Value v, bool &didUnwrap) {
  didUnwrap = false;
  auto gen = dyn_cast_or_null<linalg::GenericOp>(v.getDefiningOp());
  if (!gen || gen.getNumDpsInputs() != 1 || gen.getNumReductionLoops() != 0) {
    return v;
  }
  bool hasNeg = false, hasExp = false, hasAdd = false, hasDiv = false;
  for (Operation &inner : gen.getRegion().front()) {
    if (isa<arith::NegFOp>(inner)) {
      hasNeg = true;
    } else if (isa<math::ExpOp>(inner)) {
      hasExp = true;
    } else if (isa<arith::AddFOp>(inner)) {
      hasAdd = true;
    } else if (isa<arith::DivFOp>(inner)) {
      hasDiv = true;
    } else if (!isa<linalg::YieldOp>(inner)) {
      return v;
    }
  }
  if (!(hasNeg && hasExp && hasAdd && hasDiv)) {
    return v;
  }
  Value src = gen.getDpsInputOperand(0)->get();
  auto srcTy = dyn_cast<RankedTensorType>(src.getType());
  if (srcTy && srcTy.getElementType().isF32() && srcTy.getShape() ==
      cast<RankedTensorType>(v.getType()).getShape()) {
    didUnwrap = true;
    return src;
  }
  return v;
}

// Optionally unwraps L2-norm (+ optional scalar scale) on [B, T, H, D] bf16
// back to the raw pre-L2-norm projection tensor.
static Value unwrapOptionalQkL2Norm(Value normVal, bool &didUnwrap) {
  didUnwrap = false;
  Value cur = normVal;
  // Optional scalar multiply: mulf(%x, cst)
  if (auto mulGen = dyn_cast_or_null<linalg::GenericOp>(cur.getDefiningOp())) {
    if (mulGen.getNumDpsInputs() == 1 && mulGen.getNumReductionLoops() == 0 &&
        isGenericOpContaining(mulGen, "arith.mulf")) {
      cur = mulGen.getDpsInputOperand(0)->get();
    }
  }
  // Div by broadcasted L2 norm: divf(%raw, %norm_bcast)
  auto divGen = dyn_cast_or_null<linalg::GenericOp>(cur.getDefiningOp());
  if (!divGen || divGen.getNumDpsInputs() != 2 ||
      divGen.getNumReductionLoops() != 0 ||
      !isGenericOpContaining(divGen, "arith.divf")) {
    return normVal;
  }
  Value raw = divGen.getDpsInputOperand(0)->get();
  Value denom = divGen.getDpsInputOperand(1)->get();
  // Verify denom traces back to a reduction over raw (L2 norm).
  bool tracesToRaw = false;
  SmallVector<Value> wl{denom};
  llvm::SmallPtrSet<Operation *, 16> seen;
  for (int steps = 0; steps < 12 && !wl.empty(); ++steps) {
    Value x = wl.pop_back_val();
    if (x == raw) {
      tracesToRaw = true;
      break;
    }
    if (Operation *def = x.getDefiningOp()) {
      if (!seen.insert(def).second) {
        continue;
      }
      if (auto col = dyn_cast<tensor::CollapseShapeOp>(def)) {
        wl.push_back(col.getSrc());
      } else if (auto lg = dyn_cast<linalg::GenericOp>(def)) {
        for (OpOperand *in : lg.getDpsInputOperands()) {
          wl.push_back(in->get());
        }
      }
    }
  }
  if (!tracesToRaw || raw.getType() != normVal.getType()) {
    return normVal;
  }
  didUnwrap = true;
  return raw;
}

static bool matchSliceStep(Value v, int64_t expectedStep, Value &outSource) {
  Value base = stripShapeReshapes(v);
  auto sliceOp = dyn_cast_or_null<tensor::ExtractSliceOp>(base.getDefiningOp());
  if (!sliceOp) {
    return false;
  }
  auto offsets = sliceOp.getStaticOffsets();
  auto sizes = sliceOp.getStaticSizes();
  if (offsets.size() < 3 || sizes.size() < 3 || sizes[1] != 1 ||
      offsets[1] != expectedStep) {
    return false;
  }
  outSource = sliceOp.getSource();
  return true;
}

static bool traceUnrolledLinearRecurrence(
    tensor::ConcatOp concatOp, Value &outQ, Value &outK, Value &outV,
    Value &outG, Value &outBeta, int64_t &batch, int64_t &seqLen,
    int64_t &hK, int64_t &hV, int64_t &dK, int64_t &dV,
    bool &outUseBetaSigmoid) {
  if (concatOp.getDim() != 1 || concatOp.getInputs().size() < 4) {
    return false;
  }
  auto outTy = dyn_cast<RankedTensorType>(concatOp.getResult().getType());
  if (!outTy || !outTy.hasStaticShape() || outTy.getRank() != 4 ||
      !outTy.getElementType().isBF16()) {
    return false;
  }
  batch = outTy.getDimSize(0);
  seqLen = outTy.getDimSize(1);
  hV = outTy.getDimSize(2);
  dV = outTy.getDimSize(3);
  if (seqLen != static_cast<int64_t>(concatOp.getInputs().size()) ||
      batch <= 0 || hV <= 0 || dV <= 0 || dV > 256) {
    return false;
  }

  auto extractStepMatmul = [](Value stepOut, int64_t expectedT,
                              linalg::BatchMatmulOp &outMatmul,
                              Value &outQSeq) -> bool {
    Value v = stepOut;
    if (auto exp = dyn_cast_or_null<tensor::ExpandShapeOp>(v.getDefiningOp())) {
      v = exp.getSrc();
    }
    if (auto truncGen =
            dyn_cast_or_null<linalg::GenericOp>(v.getDefiningOp())) {
      if (isGenericOpContaining(truncGen, "arith.truncf") &&
          truncGen.getNumDpsInputs() == 1) {
        v = truncGen.getDpsInputOperand(0)->get();
      }
    }
    v = stripShapeReshapes(v);
    auto bmm = dyn_cast_or_null<linalg::BatchMatmulOp>(v.getDefiningOp());
    if (!bmm) {
      return false;
    }
    if (!matchSliceStep(bmm.getInputs()[0], expectedT, outQSeq)) {
      return false;
    }
    outMatmul = bmm;
    return true;
  };

  linalg::BatchMatmulOp mm0;
  Value qSeqF32;
  if (!extractStepMatmul(concatOp.getInputs()[0], 0, mm0, qSeqF32)) {
    return false;
  }

  // Inspect state update S_0 = addf(decayed_S0, outer_prod(k_0, delta_0))
  Value s0Val = stripShapeReshapes(mm0.getInputs()[1]);
  auto sAdd0 = dyn_cast_or_null<linalg::GenericOp>(s0Val.getDefiningOp());
  if (!sAdd0 || sAdd0.getNumDpsInputs() != 2 ||
      !isGenericOpContaining(sAdd0, "arith.addf")) {
    return false;
  }
  Value decayedS0 = sAdd0.getDpsInputOperand(0)->get();
  Value outerProd0 = sAdd0.getDpsInputOperand(1)->get();

  auto decayMul0 =
      dyn_cast_or_null<linalg::GenericOp>(decayedS0.getDefiningOp());
  if (!decayMul0 || decayMul0.getNumDpsInputs() != 2 ||
      !isGenericOpContaining(decayMul0, "arith.mulf")) {
    return false;
  }
  // Verify initial state before t=0 is zero constant.
  Value initState = decayMul0.getDpsInputOperand(0)->get();
  if (!matchPattern(initState, m_Constant())) {
    return false;
  }
  Value gSeqExp;
  if (!matchSliceStep(decayMul0.getDpsInputOperand(1)->get(), 0, gSeqExp)) {
    return false;
  }

  auto outerMul0 =
      dyn_cast_or_null<linalg::GenericOp>(outerProd0.getDefiningOp());
  if (!outerMul0 || outerMul0.getNumDpsInputs() != 2 ||
      !isGenericOpContaining(outerMul0, "arith.mulf")) {
    return false;
  }
  Value kSeqF32;
  if (!matchSliceStep(outerMul0.getDpsInputOperand(0)->get(), 0, kSeqF32)) {
    return false;
  }
  auto betaMul0 = dyn_cast_or_null<linalg::GenericOp>(
      stripShapeReshapes(outerMul0.getDpsInputOperand(1)->get())
          .getDefiningOp());
  if (!betaMul0 || betaMul0.getNumDpsInputs() != 2 ||
      !isGenericOpContaining(betaMul0, "arith.mulf")) {
    return false;
  }
  Value betaSeq;
  if (!matchSliceStep(betaMul0.getDpsInputOperand(0)->get(), 0, betaSeq)) {
    return false;
  }
  auto vSub0 = dyn_cast_or_null<linalg::GenericOp>(
      betaMul0.getDpsInputOperand(1)->get().getDefiningOp());
  if (!vSub0 || vSub0.getNumDpsInputs() != 2 ||
      !isGenericOpContaining(vSub0, "arith.subf")) {
    return false;
  }
  Value vSeqF32;
  if (!matchSliceStep(vSub0.getDpsInputOperand(0)->get(), 0, vSeqF32)) {
    return false;
  }

  // Verify every subsequent step t = 1..T-1 slices q_seq_f32 at [0, t, ...]
  // and step 1 consumes S_0.
  for (int64_t t = 1; t < seqLen; ++t) {
    linalg::BatchMatmulOp mmt;
    Value qtSeq;
    if (!extractStepMatmul(concatOp.getInputs()[t], t, mmt, qtSeq) ||
        qtSeq != qSeqF32) {
      return false;
    }
    if (t == 1) {
      Value s1Val = stripShapeReshapes(mmt.getInputs()[1]);
      auto sAdd1 = dyn_cast_or_null<linalg::GenericOp>(s1Val.getDefiningOp());
      if (!sAdd1 || sAdd1.getNumDpsInputs() != 2) {
        return false;
      }
      auto decayMul1 = dyn_cast_or_null<linalg::GenericOp>(
          sAdd1.getDpsInputOperand(0)->get().getDefiningOp());
      if (!decayMul1 || decayMul1.getDpsInputOperand(0)->get() != s0Val) {
        return false;
      }
    }
  }

  // Unwrap sequence inputs to match SM120 fused recurrent ABI:
  //   q, k, v: bf16 [B, T, H, D]; g, beta: f32 [B, T, H].
  Value qBf16 = unwrapExtfToBf16(qSeqF32);
  Value kBf16 = unwrapExtfToBf16(kSeqF32);
  Value vBf16 = unwrapExtfToBf16(vSeqF32);
  Value gPreExp = unwrapExpToPreExpF32(gSeqExp);
  if (!qBf16 || !kBf16 || !vBf16 || !gPreExp) {
    return false;
  }

  bool qUnwrapped = false;
  bool kUnwrapped = false;
  Value qRaw = unwrapOptionalQkL2Norm(qBf16, qUnwrapped);
  Value kRaw = unwrapOptionalQkL2Norm(kBf16, kUnwrapped);
  if (qUnwrapped != kUnwrapped) {
    return false;
  }
  bool betaSigmoidUnwrapped = false;
  Value betaIn = unwrapSigmoidToRawF32(betaSeq, betaSigmoidUnwrapped);

  auto qTy = dyn_cast<RankedTensorType>(qRaw.getType());
  auto kTy = dyn_cast<RankedTensorType>(kRaw.getType());
  auto vTy = dyn_cast<RankedTensorType>(vBf16.getType());
  auto gTy = dyn_cast<RankedTensorType>(gPreExp.getType());
  auto bTy = dyn_cast<RankedTensorType>(betaIn.getType());
  if (!qTy || !kTy || !vTy || !gTy || !bTy || qTy.getRank() != 4 ||
      kTy.getRank() != 4 || vTy.getRank() != 4 || gTy.getRank() != 3 ||
      bTy.getRank() != 3) {
    return false;
  }
  if (qTy.getDimSize(0) != batch || qTy.getDimSize(1) != seqLen ||
      kTy.getShape() != qTy.getShape() ||
      vTy.getDimSize(2) != hV || vTy.getDimSize(3) != dV ||
      gTy.getDimSize(2) != hV || bTy.getDimSize(2) != hV ||
      !gTy.getElementType().isF32() || !bTy.getElementType().isF32()) {
    return false;
  }
  hK = qTy.getDimSize(2);
  dK = qTy.getDimSize(3);
  if (hK <= 0 || dK <= 0 || dK > 256 || (hV % hK) != 0) {
    return false;
  }

  outQ = qRaw;
  outK = kRaw;
  outV = vBf16;
  outG = gPreExp;
  outBeta = betaIn;
  outUseBetaSigmoid = betaSigmoidUnwrapped;
  return true;
}

static int64_t liftUnrolledLinearRecurrences(mlir::ModuleOp moduleOp) {
  MLIRContext *ctx = moduleOp.getContext();
  OpBuilder builder(ctx);
  int64_t liftedCount = 0;

  SmallVector<tensor::ConcatOp> concats;
  moduleOp.walk([&](tensor::ConcatOp c) { concats.push_back(c); });

  for (tensor::ConcatOp concatOp : concats) {
    Value q, k, v, g, beta;
    int64_t batch = 0, seqLen = 0, hK = 0, hV = 0, dK = 0, dV = 0;
    bool useBetaSigmoid = false;
    if (!traceUnrolledLinearRecurrence(concatOp, q, k, v, g, beta, batch,
                                       seqLen, hK, hV, dK, dV,
                                       useBetaSigmoid)) {
      continue;
    }

    builder.setInsertionPoint(concatOp);
    Location loc = concatOp.getLoc();
    auto prov = HAL::KernelProvenanceAttr::get(
        ctx, "laser_gated_deltanet_rec_sm120", "adapted_pattern",
        "https://github.com/fla-org/flash-linear-attention.git",
        "07ca1e49ef6ca76a7f0dbc8d5ad040ab59434c38",
        "fla/ops/gated_delta_rule/fused_recurrent.py;fla/ops/gated_delta_rule/chunk.py",
        "fused_recurrent_gated_delta_rule;fused_recurrent_gated_delta_rule_fwd_kernel;chunk_gated_delta_rule",
        "MIT");
    auto qd = VLA::QuantDomainAttr::get(ctx, ElemFmt::BF16, 1, ScaleFmt::NONE,
                                        ScaleLayout::LINEAR,
                                        VLA::EpilogueKind::NONE);
    auto lane = Sched::LaneKindAttr::get(ctx, LaneKind::Compute);
    auto epoch = Sched::LogicalEpochAttr::get(ctx, 0, 0, -1, 0);
    auto dispatchOp = HAL::CustomDispatchOp::create(
        builder, loc, TypeRange{concatOp.getResult().getType()},
        builder.getStringAttr("laser_gated_deltanet_rec_sm120"), prov,
        HAL::ExecModeKindAttr::get(ctx, ExecModeKind::host_assisted), qd, lane,
        builder.getDenseI32ArrayAttr(
            {static_cast<int32_t>(batch), static_cast<int32_t>(hV), 1}),
        builder.getDenseI32ArrayAttr({64, 1, 1}),
        builder.getI32IntegerAttr(static_cast<int32_t>((2 * dK + 64) * 4)),
        builder.getBoolAttr(false), epoch,
        /*candidates=*/ArrayAttr{}, /*selected_candidate=*/nullptr,
        ValueRange{q, k, v, g, beta}, ValueRange{});
    dispatchOp->setAttr("laser.op_role",
                        builder.getStringAttr("LinearRecurrence"));
    dispatchOp->setAttr("laser.gdn_batch", builder.getI64IntegerAttr(batch));
    dispatchOp->setAttr("laser.gdn_seq_len", builder.getI64IntegerAttr(seqLen));
    dispatchOp->setAttr("laser.gdn_h_k", builder.getI64IntegerAttr(hK));
    dispatchOp->setAttr("laser.gdn_h_v", builder.getI64IntegerAttr(hV));
    dispatchOp->setAttr("laser.gdn_d_k", builder.getI64IntegerAttr(dK));
    dispatchOp->setAttr("laser.gdn_d_v", builder.getI64IntegerAttr(dV));
    dispatchOp->setAttr("laser.gdn_use_beta_sigmoid",
                        builder.getBoolAttr(useBetaSigmoid));
    dispatchOp->setAttr("laser.gdn_use_g", builder.getBoolAttr(true));
    dispatchOp->setAttr("laser.gdn_use_qk_l2norm", builder.getBoolAttr(true));

    Block *parentBlock = concatOp->getBlock();
    concatOp.getResult().replaceAllUsesWith(dispatchOp.getResult(0));
    concatOp.erase();

    // Clean up now-dead pure unrolled recurrent step ops in reverse order.
    bool changed = true;
    while (changed) {
      changed = false;
      for (Operation &op : llvm::make_early_inc_range(llvm::reverse(*parentBlock))) {
        if (&op == dispatchOp.getOperation() ||
            op.hasTrait<OpTrait::IsTerminator>()) {
          continue;
        }
        if (op.use_empty() && mlir::isMemoryEffectFree(&op)) {
          op.erase();
          changed = true;
        }
      }
    }
    liftedCount++;
  }
  return liftedCount;
}

static bool isContractionCandidate(Operation *op) {
  if (isa<linalg::MatmulOp, linalg::BatchMatmulOp>(op)) {
    return true;
  }
  if (auto gen = dyn_cast<linalg::GenericOp>(op)) {
    return gen.getNumReductionLoops() > 0 && gen.getNumDpsInputs() >= 2;
  }
  return false;
}

static bool isPureInvariantSetupCandidate(
    Operation *op, Operation *step1Bound,
    const llvm::DenseMap<Operation *, int64_t> &opIdx,
    const llvm::SmallPtrSetImpl<Operation *> &invariantSkipped,
    const llvm::SmallPtrSetImpl<Operation *> &matchedS0,
    bool allowContractions = false) {
  if (!op || op->hasTrait<OpTrait::IsTerminator>()) {
    return false;
  }
  if (isa<scf::ForOp, scf::IfOp, VLA::IterativeSolverLoopOp,
          HAL::CustomDispatchOp, func::ReturnOp, IREE::Util::ReturnOp>(op)) {
    return false;
  }
  if (!(mlir::isMemoryEffectFree(op) || isa<IREE::Util::GlobalLoadOp>(op))) {
    return false;
  }
  if (!allowContractions && isContractionCandidate(op)) {
    return false;
  }
  // Never skip an op that depends on anything matched in S[0].
  for (Value operand : op->getOperands()) {
    if (Operation *def = operand.getDefiningOp()) {
      if (matchedS0.contains(def)) {
        return false;
      }
    }
  }
  for (Region &reg : op->getRegions()) {
    bool badCapture = false;
    reg.walk([&](Operation *inner) {
      for (Value v : inner->getOperands()) {
        if (Operation *def = v.getDefiningOp()) {
          if (def->getBlock() == op->getBlock() && matchedS0.contains(def)) {
            badCapture = true;
          }
        }
      }
    });
    if (badCapture) {
      return false;
    }
  }
  // Skip if any result transitively feeds an op at/after step1Bound (or an
  // already-skipped invariant setup op) purely through effect-free/load ops
  // without depending on matchedS0.
  int64_t boundIdx = opIdx.lookup(step1Bound);
  SmallVector<Operation *> wl{op};
  llvm::SmallPtrSet<Operation *, 32> visited;
  while (!wl.empty()) {
    Operation *cur = wl.pop_back_val();
    if (!visited.insert(cur).second) {
      continue;
    }
    for (Value res : cur->getResults()) {
      for (Operation *user : res.getUsers()) {
        if (invariantSkipped.contains(user)) {
          return true;
        }
        auto it = opIdx.find(user);
        if (it != opIdx.end() && it->second >= boundIdx) {
          return true;
        }
        if (user->getBlock() == op->getBlock() && !matchedS0.contains(user) &&
            (mlir::isMemoryEffectFree(user) ||
             isa<IREE::Util::GlobalLoadOp>(user))) {
          wl.push_back(user);
        }
      }
    }
  }
  return false;
}

static bool sameGenericBodyStructure(
    linalg::GenericOp a, linalg::GenericOp b,
    SmallVectorImpl<std::pair<Value, Value>> *capturedCsts = nullptr) {
  if (a->getNumRegions() != 1 || b->getNumRegions() != 1) {
    return false;
  }
  Block &blkA = a.getRegion().front();
  Block &blkB = b.getRegion().front();
  if (blkA.getNumArguments() != blkB.getNumArguments()) {
    return false;
  }
  llvm::DenseMap<Value, Value> valMap;
  for (auto [argA, argB] : llvm::zip(blkA.getArguments(), blkB.getArguments())) {
    if (argA.getType() != argB.getType()) {
      return false;
    }
    valMap[argA] = argB;
  }
  auto &opsA = blkA.getOperations();
  auto &opsB = blkB.getOperations();
  if (opsA.size() != opsB.size()) {
    return false;
  }
  for (auto [opA, opB] : llvm::zip(opsA, opsB)) {
    if (opA.getName() != opB.getName() ||
        opA.getNumOperands() != opB.getNumOperands() ||
        opA.getNumResults() != opB.getNumResults() ||
        opA.getResultTypes() != opB.getResultTypes() ||
        opA.getAttrDictionary() != opB.getAttrDictionary() ||
        opA.getNumRegions() != 0 || opB.getNumRegions() != 0) {
      return false;
    }
    for (auto [oA, oB] : llvm::zip(opA.getOperands(), opB.getOperands())) {
      if (oA.getType() != oB.getType()) {
        return false;
      }
      auto it = valMap.find(oA);
      if (it != valMap.end()) {
        if (it->second != oB) {
          return false;
        }
      } else {
        // External capture into linalg.generic body.
        Operation *defA = oA.getDefiningOp();
        Operation *defB = oB.getDefiningOp();
        if (oA == oB) {
          continue;
        }
        if (defA && defB && isa<arith::ConstantOp>(defA) &&
            isa<arith::ConstantOp>(defB) &&
            (oA.getType().isF32() || oA.getType().isBF16() ||
             oA.getType().isF16() || oA.getType().isInteger(32) ||
             oA.getType().isInteger(64))) {
          if (capturedCsts) {
            capturedCsts->push_back({oA, oB});
          }
          continue;
        }
        return false;
      }
    }
    for (auto [rA, rB] : llvm::zip(opA.getResults(), opB.getResults())) {
      valMap[rA] = rB;
    }
  }
  return true;
}

static bool sameStepOpStructure(
    Operation *a, Operation *b,
    SmallVectorImpl<std::pair<Value, Value>> *capturedCsts = nullptr) {
  if (!a || !b || a == b) {
    return false;
  }
  if (a->getName() != b->getName() ||
      a->getNumOperands() != b->getNumOperands() ||
      a->getNumResults() != b->getNumResults() ||
      a->getOperandTypes() != b->getOperandTypes() ||
      a->getResultTypes() != b->getResultTypes() ||
      a->getNumRegions() != b->getNumRegions()) {
    return false;
  }
  if (a->hasTrait<OpTrait::IsTerminator>() ||
      isa<scf::ForOp, scf::IfOp, VLA::IterativeSolverLoopOp,
          HAL::CustomDispatchOp, IREE::Util::GlobalStoreOp, IREE::Util::CallOp,
          func::CallOp>(a) ||
      a->getName().getStringRef().starts_with("hal.")) {
    return false;
  }
  if (auto glA = dyn_cast<IREE::Util::GlobalLoadOp>(a)) {
    auto glB = cast<IREE::Util::GlobalLoadOp>(b);
    auto mod = a->getParentOfType<mlir::ModuleOp>();
    auto gA = mod ? mod.lookupSymbol<IREE::Util::GlobalOp>(glA.getGlobal())
                  : nullptr;
    auto gB = mod ? mod.lookupSymbol<IREE::Util::GlobalOp>(glB.getGlobal())
                  : nullptr;
    return gA && gB && !gA.getIsMutable() && !gB.getIsMutable() &&
           isa<RankedTensorType>(glA.getResult().getType()) &&
           glA.getResult().getType() == glB.getResult().getType();
  }
  if (auto cstA = dyn_cast<arith::ConstantOp>(a)) {
    auto cstB = cast<arith::ConstantOp>(b);
    if (cstA.getValue() == cstB.getValue()) {
      return true;
    }
    Type ty = cstA.getType();
    return ty.isF32() || ty.isBF16() || ty.isF16() || ty.isInteger(32) ||
           ty.isInteger(64) || isa<RankedTensorType>(ty);
  }
  // Compare attributes ignoring loc / laser annotations.
  auto isIgnoredAttr = [](StringRef name) {
    return name == "laser.epoch" || name == "laser.lane" ||
           name == "laser.solver_loop_steps";
  };
  SmallVector<NamedAttribute> attrsA, attrsB;
  for (NamedAttribute na : a->getAttrs()) {
    if (!isIgnoredAttr(na.getName().strref())) {
      attrsA.push_back(na);
    }
  }
  for (NamedAttribute nb : b->getAttrs()) {
    if (!isIgnoredAttr(nb.getName().strref())) {
      attrsB.push_back(nb);
    }
  }
  if (attrsA != attrsB) {
    return false;
  }
  if (a->getNumRegions() == 0) {
    return true;
  }
  if (auto genA = dyn_cast<linalg::GenericOp>(a)) {
    return sameGenericBodyStructure(genA, cast<linalg::GenericOp>(b),
                                    capturedCsts);
  }
  // Structured linalg ops (matmul, batch_matmul, transpose, fill) & AttentionOp
  if (a->getNumRegions() == 1 &&
      isa<linalg::LinalgOp, IREE::LinalgExt::AttentionOp>(a)) {
    Block &blkA = a->getRegion(0).front();
    Block &blkB = b->getRegion(0).front();
    return blkA.getNumArguments() == blkB.getNumArguments() &&
           blkA.getOperations().size() == blkB.getOperations().size();
  }
  return false;
}

static int64_t rerollUnrolledIterativeSteps(Operation *fnOp,
                                            OpBuilder &builder) {
  if (isa<IREE::Util::InitializerOp>(fnOp) || fnOp->getNumRegions() != 1 ||
      !fnOp->getRegion(0).hasOneBlock()) {
    return 0;
  }
  Block &block = fnOp->getRegion(0).front();
  int64_t maxStepsRerolled = 0;

  for (int passIter = 0; passIter < 8; ++passIter) {
    llvm::DenseMap<Operation *, int64_t> opIdx;
    int64_t idx = 0;
    for (Operation &op : block) {
      opIdx[&op] = idx++;
    }

    // Collect contraction uses grouped by operand-1 (RHS / weight).
    llvm::DenseMap<Value, SmallVector<Operation *>> rhsUses;
    SmallVector<Value> rhsOrder;
    for (Operation &op : block) {
      if (!isContractionCandidate(&op) || op.getNumOperands() < 2) {
        continue;
      }
      Value rhs = op.getOperand(1);
      if (rhs.getDefiningOp<tensor::EmptyOp>()) {
        continue;
      }
      auto &vec = rhsUses[rhs];
      if (vec.empty()) {
        rhsOrder.push_back(rhs);
      }
      vec.push_back(&op);
    }

    struct AnchorCand {
      int64_t span;
      int64_t firstIdx;
      SmallVector<Operation *> anchors;
    };
    SmallVector<AnchorCand> candidates;
    for (Value rhs : rhsOrder) {
      const auto &uses = rhsUses[rhs];
      int64_t K = static_cast<int64_t>(uses.size());
      if (K < 2 || K > 64) {
        continue;
      }
      int64_t firstIdx = opIdx[uses.front()];
      int64_t lastIdx = opIdx[uses.back()];
      if (lastIdx - firstIdx < 8 * (K - 1)) {
        continue;
      }
      candidates.push_back({lastIdx - firstIdx, firstIdx, uses});
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const AnchorCand &a, const AnchorCand &b) {
                if (a.span != b.span) {
                  return a.span > b.span;
                }
                return a.firstIdx < b.firstIdx;
              });

    bool didReroll = false;
    for (const AnchorCand &cand : candidates) {
      int64_t K = static_cast<int64_t>(cand.anchors.size());
      const auto &A = cand.anchors;
      // Sanity check step spacing on k >= 1.
      if (K >= 3) {
        int64_t refGap = opIdx[A[2]] - opIdx[A[1]];
        if (refGap < 4 || (opIdx[A[1]] - opIdx[A[0]]) < refGap / 2) {
          continue;
        }
        bool gapOk = true;
        for (int64_t k = 2; k + 1 < K; ++k) {
          int64_t gk = opIdx[A[k + 1]] - opIdx[A[k]];
          if (std::abs(gk - refGap) > std::max<int64_t>(8, refGap / 5)) {
            gapOk = false;
            break;
          }
        }
        if (!gapOk) {
          continue;
        }
      }

      SmallVector<SmallVector<Operation *>> prefix(K);
      llvm::SmallPtrSet<Operation *, 32> invariantSkipped0;
      llvm::SmallPtrSet<Operation *, 32> matchedS0;
      matchedS0.insert(A[0]);

      SmallVector<Operation *> bCur(K);
      for (int64_t k = 0; k < K; ++k) {
        bCur[k] = A[k]->getPrevNode();
      }
      int64_t maxBack =
          (K >= 3) ? (opIdx[A[2]] - opIdx[A[1]]) : (opIdx[A[1]] - opIdx[A[0]]);
      while (static_cast<int64_t>(prefix[1].size()) < maxBack) {
        bool allValid = true;
        for (int64_t k = 0; k < K; ++k) {
          if (!bCur[k] || (k > 0 && bCur[k] == A[k - 1])) {
            allValid = false;
            break;
          }
        }
        if (!allValid) {
          break;
        }
        // Skip interleaved invariant setup ops in step 0 when steps 1..K-1
        // agree.
        bool tailAgree = true;
        for (int64_t k = 2; k < K; ++k) {
          if (!sameStepOpStructure(bCur[1], bCur[k])) {
            tailAgree = false;
            break;
          }
        }
        if (!tailAgree) {
          break;
        }
        SmallVector<Operation *> backSkips;
        while (bCur[0] && !sameStepOpStructure(bCur[0], bCur[1]) &&
               isPureInvariantSetupCandidate(bCur[0], A[1], opIdx,
                                             invariantSkipped0, matchedS0)) {
          invariantSkipped0.insert(bCur[0]);
          backSkips.push_back(bCur[0]);
          bCur[0] = bCur[0]->getPrevNode();
        }
        if (!bCur[0] || !sameStepOpStructure(bCur[0], bCur[1])) {
          for (Operation *sk : backSkips) {
            invariantSkipped0.erase(sk);
          }
          break;
        }
        for (int64_t k = 0; k < K; ++k) {
          prefix[k].push_back(bCur[k]);
          bCur[k] = bCur[k]->getPrevNode();
        }
        matchedS0.insert(prefix[0].back());
      }

      SmallVector<SmallVector<Operation *>> steps(K);
      for (int64_t k = 0; k < K; ++k) {
        for (auto it = prefix[k].rbegin(); it != prefix[k].rend(); ++it) {
          steps[k].push_back(*it);
        }
        steps[k].push_back(A[k]);
      }

      SmallVector<Operation *> startOp(K);
      for (int64_t k = 0; k < K; ++k) {
        startOp[k] = steps[k].front();
      }

      // Forward lock-step match from A[k]->getNextNode() until step 1 reaches
      // startOp[2] (for K >= 3) or step 0 reaches startOp[1] (for K == 2).
      SmallVector<Operation *> fCur(K);
      for (int64_t k = 0; k < K; ++k) {
        fCur[k] = A[k]->getNextNode();
      }
      bool forwardComplete = false;
      while (true) {
        if (K >= 3 && fCur[1] == startOp[2]) {
          forwardComplete = true;
          break;
        }
        if (K == 2 && fCur[0] == startOp[1]) {
          forwardComplete = true;
          break;
        }
        bool allValid = true;
        for (int64_t k = 0; k < K; ++k) {
          if (!fCur[k] || fCur[k]->hasTrait<OpTrait::IsTerminator>() ||
              (k + 1 < K && fCur[k] == startOp[k + 1])) {
            allValid = false;
            break;
          }
        }
        if (!allValid) {
          break;
        }
        bool restAgree = true;
        for (int64_t k = 2; k < K; ++k) {
          if (!sameStepOpStructure(fCur[1], fCur[k])) {
            restAgree = false;
            break;
          }
        }
        if (!restAgree) {
          break;
        }
        SmallVector<Operation *> fwdSkips;
        while (fCur[0] && fCur[0] != startOp[1] &&
               !sameStepOpStructure(fCur[0], fCur[1]) &&
               isPureInvariantSetupCandidate(fCur[0], startOp[1], opIdx,
                                             invariantSkipped0, matchedS0,
                                             /*allowContractions=*/true)) {
          invariantSkipped0.insert(fCur[0]);
          fwdSkips.push_back(fCur[0]);
          fCur[0] = fCur[0]->getNextNode();
        }
        if (!fCur[0] || fCur[0] == startOp[1] ||
            !sameStepOpStructure(fCur[0], fCur[1])) {
          for (Operation *sk : fwdSkips) {
            invariantSkipped0.erase(sk);
          }
          break;
        }
        for (int64_t k = 0; k < K; ++k) {
          steps[k].push_back(fCur[k]);
          fCur[k] = fCur[k]->getNextNode();
        }
        matchedS0.insert(steps[0].back());
      }

      if (!forwardComplete || steps[0].size() < 4) {
        continue;
      }

      size_t bodySize = steps[0].size();
      llvm::DenseMap<Operation *, std::pair<int64_t, size_t>> opLocMap;
      for (int64_t k = 0; k < K; ++k) {
        if (steps[k].size() != bodySize) {
          forwardComplete = false;
          break;
        }
        for (size_t i = 0; i < bodySize; ++i) {
          opLocMap[steps[k][i]] = {k, i};
        }
      }
      if (!forwardComplete) {
        continue;
      }

      // Check that no step k < K-1 op has external users after step K-1 or
      // outside S[k+1]. Also collect final outputs from step K-1 used after
      // step K-1.
      int64_t endLastIdx = opIdx[steps[K - 1].back()];
      int64_t start0Idx = opIdx[startOp[0]];
      SmallVector<std::pair<size_t, unsigned>> iterOutSpecs;
      llvm::DenseMap<std::pair<size_t, unsigned>, size_t> outSpecToIterIdx;
      bool validUses = true;
      for (int64_t k = 0; k < K && validUses; ++k) {
        for (size_t i = 0; i < bodySize && validUses; ++i) {
          Operation *op = steps[k][i];
          for (unsigned r = 0; r < op->getNumResults(); ++r) {
            Value res = op->getResult(r);
            for (Operation *user : res.getUsers()) {
              auto it = opLocMap.find(user);
              if (it != opLocMap.end()) {
                int64_t uk = it->second.first;
                if (uk == k) {
                  continue;
                }
                if (uk == k + 1) {
                  continue; // candidate recurrence carried to step k+1
                }
                validUses = false;
                break;
              }
              // External user outside matched steps: only allowed if k == K-1
              // and user is after step K-1.
              auto uIdxIt = opIdx.find(user);
              if (k != K - 1 || uIdxIt == opIdx.end() ||
                  uIdxIt->second <= endLastIdx) {
                validUses = false;
                break;
              }
            }
          }
        }
      }
      if (!validUses) {
        continue;
      }

      // Classify every operand (and captured scalar constant in linalg.generic)
      // of steps[*][i] across all k = 0..K-1.
      enum class OperandKind {
        Internal,
        Invariant,
        Recurrence,
        StepScalarCstTable,
        StepTensorCstTable
      };
      struct OperandPlan {
        OperandKind kind;
        size_t internalOpIdx = 0;
        unsigned internalResIdx = 0;
        Value invariantVal;
        size_t iterArgIdx = 0;
        SmallVector<Value> perStepVals;
      };
      // Key: (localOpIdx, operandOrCaptureSlot) -> OperandPlan
      // Use direct parallel vectors per op: operandPlans[i][p], plus
      // capturePlans[i] for captured external constants in linalg.generic.
      SmallVector<SmallVector<OperandPlan>> operandPlans(bodySize);
      struct CaptureEntry {
        Value step0Val;
        SmallVector<Value> perStepVals;
        bool isConstantFoldableFill = false;
      };
      SmallVector<SmallVector<CaptureEntry>> capturePlans(bodySize);

      auto getRecurrenceIterArg = [&](size_t srcOp, unsigned srcRes,
                                      Value initVal) -> size_t {
        std::pair<size_t, unsigned> key{srcOp, srcRes};
        auto it = outSpecToIterIdx.find(key);
        if (it != outSpecToIterIdx.end()) {
          return it->second;
        }
        size_t idx = iterOutSpecs.size();
        iterOutSpecs.push_back(key);
        outSpecToIterIdx[key] = idx;
        (void)initVal;
        return idx;
      };
      SmallVector<Value> iterInits;

      bool planOk = true;
      for (size_t i = 0; i < bodySize && planOk; ++i) {
        Operation *op0 = steps[0][i];
        unsigned numOps = op0->getNumOperands();
        operandPlans[i].resize(numOps);
        for (unsigned p = 0; p < numOps && planOk; ++p) {
          OperandPlan &pl = operandPlans[i][p];
          Value v0 = op0->getOperand(p);
          Operation *def0 = v0.getDefiningOp();
          auto loc0It = def0 ? opLocMap.find(def0) : opLocMap.end();
          if (loc0It != opLocMap.end() && loc0It->second.first == 0) {
            size_t sOp = loc0It->second.second;
            unsigned sRes = cast<OpResult>(v0).getResultNumber();
            bool ok = true;
            for (int64_t k = 1; k < K; ++k) {
              Value vk = steps[k][i]->getOperand(p);
              if (vk != steps[k][sOp]->getResult(sRes)) {
                ok = false;
                break;
              }
            }
            if (!ok) {
              planOk = false;
              break;
            }
            pl.kind = OperandKind::Internal;
            pl.internalOpIdx = sOp;
            pl.internalResIdx = sRes;
            continue;
          }
          // Check loop-invariant (same Value across all K steps, defined
          // before startOp[0] or in invariantSkipped0).
          bool allSame = true;
          for (int64_t k = 1; k < K; ++k) {
            if (steps[k][i]->getOperand(p) != v0) {
              allSame = false;
              break;
            }
          }
          if (allSame) {
            if (def0 && def0->getBlock() == &block &&
                opIdx[def0] >= start0Idx && !invariantSkipped0.contains(def0)) {
              planOk = false;
              break;
            }
            pl.kind = OperandKind::Invariant;
            pl.invariantVal = v0;
            continue;
          }
          // Check recurrence: v0 external (before start0 or invariantSkipped0),
          // and for k >= 1, vk == steps[k-1][srcOp]->getResult(srcRes).
          Value v1 = steps[1][i]->getOperand(p);
          Operation *def1 = v1.getDefiningOp();
          auto loc1It = def1 ? opLocMap.find(def1) : opLocMap.end();
          if (loc1It != opLocMap.end() && loc1It->second.first == 0) {
            size_t srcOp = loc1It->second.second;
            unsigned srcRes = cast<OpResult>(v1).getResultNumber();
            bool recOk = (!def0 || def0->getBlock() != &block ||
                          opIdx[def0] < start0Idx ||
                          invariantSkipped0.contains(def0));
            for (int64_t k = 1; k < K && recOk; ++k) {
              if (steps[k][i]->getOperand(p) !=
                  steps[k - 1][srcOp]->getResult(srcRes)) {
                recOk = false;
              }
            }
            if (recOk) {
              auto existingIt = outSpecToIterIdx.find({srcOp, srcRes});
              size_t argIdx = 0;
              if (existingIt != outSpecToIterIdx.end()) {
                argIdx = existingIt->second;
                if (iterInits[argIdx] != v0) {
                  planOk = false;
                  break;
                }
              } else {
                argIdx = getRecurrenceIterArg(srcOp, srcRes, v0);
                iterInits.push_back(v0);
              }
              pl.kind = OperandKind::Recurrence;
              pl.iterArgIdx = argIdx;
              continue;
            }
          }
          // Check step-varying arith.constant operand.
          bool allCsts = true;
          SmallVector<Value> vals(K);
          for (int64_t k = 0; k < K; ++k) {
            Value vk = steps[k][i]->getOperand(p);
            vals[k] = vk;
            if (!vk.getDefiningOp<arith::ConstantOp>()) {
              allCsts = false;
              break;
            }
          }
          if (allCsts) {
            Type ty = v0.getType();
            if (isa<RankedTensorType>(ty)) {
              pl.kind = OperandKind::StepTensorCstTable;
              pl.perStepVals = std::move(vals);
              continue;
            }
            if (ty.isF32() || ty.isBF16() || ty.isF16() || ty.isInteger(32) ||
                ty.isInteger(64)) {
              pl.kind = OperandKind::StepScalarCstTable;
              pl.perStepVals = std::move(vals);
              continue;
            }
          }
          planOk = false;
        }
        if (!planOk) {
          break;
        }
        if (auto gen0 = dyn_cast<linalg::GenericOp>(op0)) {
          SmallVector<std::pair<Value, Value>> csts01;
          if (!sameGenericBodyStructure(gen0, cast<linalg::GenericOp>(steps[1][i]),
                                        &csts01)) {
            planOk = false;
            break;
          }
          // Deduplicate step0 captured constants preserving order.
          llvm::DenseSet<Value> seenCst;
          for (auto &[c0, _] : csts01) {
            if (!seenCst.insert(c0).second) {
              continue;
            }
            CaptureEntry ce;
            ce.step0Val = c0;
            ce.perStepVals.push_back(c0);
            for (int64_t k = 1; k < K; ++k) {
              SmallVector<std::pair<Value, Value>> csts0k;
              if (!sameGenericBodyStructure(
                      gen0, cast<linalg::GenericOp>(steps[k][i]), &csts0k)) {
                planOk = false;
                break;
              }
              Value matchK;
              for (auto &[a, b] : csts0k) {
                if (a == c0) {
                  matchK = b;
                  break;
                }
              }
              if (!matchK) {
                planOk = false;
                break;
              }
              ce.perStepVals.push_back(matchK);
            }
            if (!planOk) {
              break;
            }
            capturePlans[i].push_back(std::move(ce));
          }
        }
      }
      if (!planOk || iterInits.empty()) {
        continue;
      }

      // Check if any step K-1 op result used after endLastIdx isn't in
      // iterOutSpecs yet. Only yield outputs that aren't produced by trivial
      // invariant values; if step K-1 exports a final op not feeding step k+1,
      // add it as an iter_arg initialized to an empty tensor of matching type.
      SmallVector<std::pair<Value, Value>> postLoopReplacements;
      for (size_t i = 0; i < bodySize && planOk; ++i) {
        Operation *opLast = steps[K - 1][i];
        for (unsigned r = 0; r < opLast->getNumResults(); ++r) {
          Value resLast = opLast->getResult(r);
          bool hasPostUse = false;
          for (Operation *user : resLast.getUsers()) {
            auto uIt = opIdx.find(user);
            if (uIt != opIdx.end() && uIt->second > endLastIdx) {
              hasPostUse = true;
              break;
            }
          }
          if (!hasPostUse) {
            continue;
          }
          auto it = outSpecToIterIdx.find({i, r});
          if (it == outSpecToIterIdx.end()) {
            auto rTy = dyn_cast<RankedTensorType>(resLast.getType());
            if (!rTy) {
              planOk = false;
              break;
            }
            size_t newIdx = iterOutSpecs.size();
            iterOutSpecs.push_back({i, r});
            outSpecToIterIdx[{i, r}] = newIdx;
            // Placeholder nullptr init -> will allocate tensor.empty outside.
            iterInits.push_back(nullptr);
          }
        }
      }
      if (!planOk) {
        continue;
      }

      // Build packed constant tables & empty inits before startOp[0], and move
      // invariantSkipped0 ops immediately before startOp[0] preserving order.
      SmallVector<Operation *> skippedOrdered;
      for (Operation *op : invariantSkipped0) {
        skippedOrdered.push_back(op);
      }
      std::sort(skippedOrdered.begin(), skippedOrdered.end(),
                [&](Operation *a, Operation *b) {
                  return opIdx[a] < opIdx[b];
                });
      for (Operation *sk : skippedOrdered) {
        if (opIdx[sk] > opIdx[startOp[0]]) {
          sk->moveBefore(startOp[0]);
        }
      }

      builder.setInsertionPoint(startOp[0]);
      Location loc = startOp[0]->getLoc();

      for (size_t a = 0; a < iterInits.size(); ++a) {
        if (!iterInits[a]) {
          auto rTy = cast<RankedTensorType>(
              steps[0][iterOutSpecs[a].first]
                  ->getResult(iterOutSpecs[a].second)
                  .getType());
          iterInits[a] = tensor::EmptyOp::create(
              builder, loc, rTy.getShape(), rTy.getElementType());
        }
      }

      // Helper to pack scalar or tensor constant list into dense<[K, ...]>
      auto buildPackedConstantTable =
          [&](ArrayRef<Value> vals) -> Value {
        Type baseTy = vals[0].getType();
        if (auto rTy = dyn_cast<RankedTensorType>(baseTy)) {
          SmallVector<int64_t> tblShape{K};
          tblShape.append(rTy.getShape().begin(), rTy.getShape().end());
          auto tblTy = RankedTensorType::get(tblShape, rTy.getElementType());
          if (rTy.getElementType().isInteger(32) ||
              rTy.getElementType().isInteger(64)) {
            SmallVector<APInt> allInts;
            for (Value v : vals) {
              auto attr = cast<DenseElementsAttr>(
                  v.getDefiningOp<arith::ConstantOp>().getValue());
              for (const APInt &x : attr.getValues<APInt>()) {
                allInts.push_back(x);
              }
            }
            return arith::ConstantOp::create(
                builder, loc, DenseElementsAttr::get(tblTy, allInts));
          }
          SmallVector<APFloat> allFloats;
          for (Value v : vals) {
            auto attr = cast<DenseElementsAttr>(
                v.getDefiningOp<arith::ConstantOp>().getValue());
            for (const APFloat &x : attr.getValues<APFloat>()) {
              allFloats.push_back(x);
            }
          }
          return arith::ConstantOp::create(
              builder, loc, DenseElementsAttr::get(tblTy, allFloats));
        }
        auto tblTy = RankedTensorType::get({K}, baseTy);
        if (baseTy.isInteger(32) || baseTy.isInteger(64)) {
          SmallVector<APInt> allInts;
          for (Value v : vals) {
            allInts.push_back(cast<IntegerAttr>(
                v.getDefiningOp<arith::ConstantOp>().getValue()).getValue());
          }
          return arith::ConstantOp::create(
              builder, loc, DenseElementsAttr::get(tblTy, allInts));
        }
        SmallVector<APFloat> allFloats;
        for (Value v : vals) {
          allFloats.push_back(cast<FloatAttr>(
              v.getDefiningOp<arith::ConstantOp>().getValue()).getValue());
        }
        return arith::ConstantOp::create(
            builder, loc, DenseElementsAttr::get(tblTy, allFloats));
      };

      // Pre-create constant tables and immutable global-load tables before loop.
      SmallVector<SmallVector<Value>> operandTables(bodySize);
      SmallVector<SmallVector<Value>> captureTables(bodySize);
      SmallVector<Value> globalLoadTables(bodySize);
      SmallVector<bool> globalLoadSameSym(bodySize, false);
      for (size_t i = 0; i < bodySize; ++i) {
        if (auto gl0 = dyn_cast<IREE::Util::GlobalLoadOp>(steps[0][i])) {
          bool allSameSym = true;
          for (int64_t k = 1; k < K; ++k) {
            if (cast<IREE::Util::GlobalLoadOp>(steps[k][i]).getGlobal() !=
                gl0.getGlobal()) {
              allSameSym = false;
              break;
            }
          }
          if (allSameSym) {
            globalLoadSameSym[i] = true;
            globalLoadTables[i] = builder.clone(*gl0)->getResult(0);
          } else {
            auto rTy = cast<RankedTensorType>(gl0.getResult().getType());
            SmallVector<int64_t> oneShape{1};
            oneShape.append(rTy.getShape().begin(), rTy.getShape().end());
            auto oneTy = RankedTensorType::get(oneShape, rTy.getElementType());
            SmallVector<ReassociationIndices> expRe;
            if (rTy.getRank() > 0) {
              expRe.push_back({0, 1});
              for (int64_t d = 1; d < rTy.getRank(); ++d) {
                expRe.push_back({d + 1});
              }
            }
            SmallVector<Value> expLoads;
            expLoads.reserve(K);
            for (int64_t k = 0; k < K; ++k) {
              Value lk = builder.clone(*steps[k][i])->getResult(0);
              expLoads.push_back(tensor::ExpandShapeOp::create(
                                     builder, loc, oneTy, lk, expRe)
                                     .getResult());
            }
            globalLoadTables[i] =
                tensor::ConcatOp::create(builder, loc, 0, expLoads).getResult();
          }
        }
        operandTables[i].resize(operandPlans[i].size());
        for (size_t p = 0; p < operandPlans[i].size(); ++p) {
          if (operandPlans[i][p].kind == OperandKind::StepTensorCstTable ||
              operandPlans[i][p].kind == OperandKind::StepScalarCstTable) {
            operandTables[i][p] =
                buildPackedConstantTable(operandPlans[i][p].perStepVals);
          }
        }
        captureTables[i].resize(capturePlans[i].size());
        for (size_t c = 0; c < capturePlans[i].size(); ++c) {
          captureTables[i][c] =
              buildPackedConstantTable(capturePlans[i][c].perStepVals);
        }
      }

      Value c0 = arith::ConstantIndexOp::create(builder, loc, 0);
      Value cK = arith::ConstantIndexOp::create(builder, loc, K);
      Value c1 = arith::ConstantIndexOp::create(builder, loc, 1);
      auto forOp = scf::ForOp::create(builder, loc, c0, cK, c1, iterInits);
      forOp->setAttr("laser.solver_loop_steps",
                     builder.getI64IntegerAttr(K));
      forOp->setAttr("laser.epoch",
                     Sched::LogicalEpochAttr::get(builder.getContext(), 0, 0,
                                                  0, 0));
      forOp->setAttr("laser.lane",
                     Sched::LaneKindAttr::get(builder.getContext(),
                                              LaneKind::Action));

      OpBuilder bodyBuilder(forOp.getBody(), forOp.getBody()->begin());
      Value iv = forOp.getInductionVar();
      SmallVector<SmallVector<Value>> clonedResults(bodySize);

      for (size_t i = 0; i < bodySize; ++i) {
        Operation *srcOp = steps[0][i];
        Location opLoc = srcOp->getLoc();

        if (globalLoadTables[i]) {
          if (globalLoadSameSym[i]) {
            clonedResults[i].push_back(globalLoadTables[i]);
          } else {
            auto origTy = cast<RankedTensorType>(srcOp->getResult(0).getType());
            SmallVector<int64_t> sliceShape{1};
            sliceShape.append(origTy.getShape().begin(),
                              origTy.getShape().end());
            auto sliceTy =
                RankedTensorType::get(sliceShape, origTy.getElementType());
            SmallVector<OpFoldResult> offs{iv};
            SmallVector<OpFoldResult> sizes{bodyBuilder.getIndexAttr(1)};
            SmallVector<OpFoldResult> strides{bodyBuilder.getIndexAttr(1)};
            for (int64_t d : origTy.getShape()) {
              offs.push_back(bodyBuilder.getIndexAttr(0));
              sizes.push_back(bodyBuilder.getIndexAttr(d));
              strides.push_back(bodyBuilder.getIndexAttr(1));
            }
            Value sl = tensor::ExtractSliceOp::create(
                bodyBuilder, opLoc, sliceTy, globalLoadTables[i], offs, sizes,
                strides);
            SmallVector<ReassociationIndices> reassoc;
            if (origTy.getRank() > 0) {
              reassoc.push_back({0, 1});
              for (int64_t r = 1; r < origTy.getRank(); ++r) {
                reassoc.push_back({r + 1});
              }
            }
            clonedResults[i].push_back(tensor::CollapseShapeOp::create(
                bodyBuilder, opLoc, origTy, sl, reassoc));
          }
          continue;
        }

        // Check if srcOp is a tensor<1xT> scalar-constant fill linalg.generic
        // capturing a step-varying scalar constant (e.g. timestep t_k).
        auto gen0 = dyn_cast<linalg::GenericOp>(srcOp);
        if (gen0 && capturePlans[i].size() == 1) {
          Block &gb = gen0.getRegion().front();
          if (gb.getOperations().size() == 1) {
            if (auto yld = dyn_cast<linalg::YieldOp>(gb.front())) {
              if (yld.getNumOperands() == 1 &&
                  yld.getOperand(0) == capturePlans[i][0].step0Val) {
                auto outTy = dyn_cast<RankedTensorType>(
                    gen0.getResult(0).getType());
                if (outTy && outTy.getNumElements() == 1 &&
                    outTy.getRank() == 1) {
                  Value tbl = captureTables[i][0];
                  Value sliced = tensor::ExtractSliceOp::create(
                      bodyBuilder, opLoc, outTy, tbl,
                      SmallVector<OpFoldResult>{iv},
                      SmallVector<OpFoldResult>{bodyBuilder.getIndexAttr(1)},
                      SmallVector<OpFoldResult>{bodyBuilder.getIndexAttr(1)});
                  clonedResults[i].push_back(sliced);
                  continue;
                }
              }
            }
          }
        }

        IRMapping mapping;
        SmallVector<Value> newOperands;
        newOperands.reserve(srcOp->getNumOperands());
        for (size_t p = 0; p < operandPlans[i].size(); ++p) {
          const OperandPlan &pl = operandPlans[i][p];
          Value mapped;
          switch (pl.kind) {
          case OperandKind::Internal:
            mapped = clonedResults[pl.internalOpIdx][pl.internalResIdx];
            break;
          case OperandKind::Invariant:
            mapped = pl.invariantVal;
            break;
          case OperandKind::Recurrence:
            mapped = forOp.getRegionIterArg(pl.iterArgIdx);
            break;
          case OperandKind::StepTensorCstTable: {
            Value tbl = operandTables[i][p];
            auto origTy = cast<RankedTensorType>(srcOp->getOperand(p).getType());
            SmallVector<int64_t> sliceShape{1};
            sliceShape.append(origTy.getShape().begin(),
                              origTy.getShape().end());
            auto sliceTy =
                RankedTensorType::get(sliceShape, origTy.getElementType());
            SmallVector<OpFoldResult> offs{iv};
            SmallVector<OpFoldResult> sizes{bodyBuilder.getIndexAttr(1)};
            SmallVector<OpFoldResult> strides{bodyBuilder.getIndexAttr(1)};
            for (int64_t d : origTy.getShape()) {
              offs.push_back(bodyBuilder.getIndexAttr(0));
              sizes.push_back(bodyBuilder.getIndexAttr(d));
              strides.push_back(bodyBuilder.getIndexAttr(1));
            }
            Value sl = tensor::ExtractSliceOp::create(
                bodyBuilder, opLoc, sliceTy, tbl, offs, sizes, strides);
            if (origTy.getRank() == 0) {
              SmallVector<ReassociationIndices> reassoc;
              mapped = tensor::CollapseShapeOp::create(
                  bodyBuilder, opLoc, origTy, sl, reassoc);
            } else {
              SmallVector<ReassociationIndices> reassoc;
              reassoc.push_back({0, 1});
              for (int64_t r = 1; r < origTy.getRank(); ++r) {
                reassoc.push_back({r + 1});
              }
              mapped = tensor::CollapseShapeOp::create(
                  bodyBuilder, opLoc, origTy, sl, reassoc);
            }
            break;
          }
          case OperandKind::StepScalarCstTable: {
            Value tbl = operandTables[i][p];
            mapped = tensor::ExtractOp::create(bodyBuilder, opLoc, tbl,
                                               ValueRange{iv});
            break;
          }
          }
          mapping.map(srcOp->getOperand(p), mapped);
          newOperands.push_back(mapped);
        }

        if (gen0 && !capturePlans[i].empty()) {
          // Append sliced 1-elem constant tensors to ins and rewrite body.
          SmallVector<Value> extraIns;
          for (size_t c = 0; c < capturePlans[i].size(); ++c) {
            Value tbl = captureTables[i][c];
            Type elemTy = capturePlans[i][c].step0Val.getType();
            auto sliceTy = RankedTensorType::get({1}, elemTy);
            Value sl = tensor::ExtractSliceOp::create(
                bodyBuilder, opLoc, sliceTy, tbl,
                SmallVector<OpFoldResult>{iv},
                SmallVector<OpFoldResult>{bodyBuilder.getIndexAttr(1)},
                SmallVector<OpFoldResult>{bodyBuilder.getIndexAttr(1)});
            extraIns.push_back(sl);
          }
          unsigned origNumIns = gen0.getNumDpsInputs();
          SmallVector<Value> ins(newOperands.begin(),
                                 newOperands.begin() + origNumIns);
          SmallVector<Value> outs(newOperands.begin() + origNumIns,
                                  newOperands.end());
          ins.append(extraIns.begin(), extraIns.end());
          SmallVector<AffineMap> maps = gen0.getIndexingMapsArray();
          unsigned numLoops = gen0.getNumLoops();
          AffineExpr c0Expr = bodyBuilder.getAffineConstantExpr(0);
          AffineMap scalarBcastMap =
              AffineMap::get(numLoops, 0, c0Expr, bodyBuilder.getContext());
          SmallVector<AffineMap> newMaps;
          newMaps.append(maps.begin(), maps.begin() + origNumIns);
          for (size_t c = 0; c < extraIns.size(); ++c) {
            newMaps.push_back(scalarBcastMap);
          }
          newMaps.append(maps.begin() + origNumIns, maps.end());
          auto newGen = linalg::GenericOp::create(
              bodyBuilder, opLoc, gen0.getResultTypes(), ins, outs, newMaps,
              gen0.getIteratorTypesArray(),
              [&](OpBuilder &nb, Location bLoc, ValueRange bArgs) {
                IRMapping bMap;
                Block &origB = gen0.getRegion().front();
                for (unsigned k = 0; k < origNumIns; ++k) {
                  bMap.map(origB.getArgument(k), bArgs[k]);
                }
                for (size_t c = 0; c < capturePlans[i].size(); ++c) {
                  bMap.map(capturePlans[i][c].step0Val,
                           bArgs[origNumIns + c]);
                }
                unsigned numOuts = origB.getNumArguments() - origNumIns;
                for (unsigned k = 0; k < numOuts; ++k) {
                  bMap.map(origB.getArgument(origNumIns + k),
                           bArgs[origNumIns + extraIns.size() + k]);
                }
                for (Operation &inner : origB) {
                  nb.clone(inner, bMap);
                }
              });
          newGen->setAttr("laser.epoch",
                          Sched::LogicalEpochAttr::get(builder.getContext(),
                                                       0, 0, 0, 0));
          newGen->setAttr("laser.lane",
                          Sched::LaneKindAttr::get(builder.getContext(),
                                                   LaneKind::Action));
          for (Value res : newGen->getResults()) {
            clonedResults[i].push_back(res);
          }
          continue;
        }

        Operation *cloned = bodyBuilder.clone(*srcOp, mapping);
        cloned->setAttr("laser.epoch",
                        Sched::LogicalEpochAttr::get(builder.getContext(), 0,
                                                     0, 0, 0));
        cloned->setAttr("laser.lane",
                        Sched::LaneKindAttr::get(builder.getContext(),
                                                 LaneKind::Action));
        for (Value res : cloned->getResults()) {
          clonedResults[i].push_back(res);
        }
      }

      SmallVector<Value> yieldVals;
      yieldVals.reserve(iterOutSpecs.size());
      for (auto &[sOp, sRes] : iterOutSpecs) {
        yieldVals.push_back(clonedResults[sOp][sRes]);
      }
      scf::YieldOp::create(bodyBuilder, loc, yieldVals);

      // Replace external post-loop uses of step K-1 outputs with scf.for
      // results, then erase steps K-1..0 in reverse order.
      for (size_t a = 0; a < iterOutSpecs.size(); ++a) {
        Value origLast =
            steps[K - 1][iterOutSpecs[a].first]
                ->getResult(iterOutSpecs[a].second);
        origLast.replaceUsesWithIf(forOp.getResult(a), [&](OpOperand &use) {
          auto uIt = opIdx.find(use.getOwner());
          return uIt != opIdx.end() && uIt->second > endLastIdx;
        });
      }
      for (int64_t k = K - 1; k >= 0; --k) {
        for (size_t i = bodySize; i-- > 0;) {
          steps[k][i]->erase();
        }
      }

      maxStepsRerolled = std::max(maxStepsRerolled, K);
      didReroll = true;
      break;
    }
    if (!didReroll) {
      break;
    }
  }
  return maxStepsRerolled;
}

struct VlaStructureLiftPass
    : public impl::VlaStructureLiftPassBase<VlaStructureLiftPass> {
  using VlaStructureLiftPassBase::VlaStructureLiftPassBase;

  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    if (moduleOp->hasAttr("iree.consteval")) return;
    MLIRContext *ctx = &getContext();
    OpBuilder builder(ctx);

    bool staticComplete = true;
    int64_t totalLoopsLifted = 0;
    int64_t unrolledStepsDetected = 0;
    int64_t linearRecurrencesLifted = liftUnrolledLinearRecurrences(moduleOp);

    // 0. Re-roll unrolled iterative solver step chains into scf.for before
    //    QuantDomainPass and GlobalOptimization so step-size weights/cache
    //    stay hoisted and action steps stay in high-precision MXFP8.
    moduleOp.walk([&](Operation *fnOp) {
      if (isa<func::FuncOp, IREE::Util::FuncOp>(fnOp)) {
        int64_t rerolled = rerollUnrolledIterativeSteps(fnOp, builder);
        unrolledStepsDetected = std::max(unrolledStepsDetected, rerolled);
      }
    });

    // 1. Canonicalize scf.for loops with constant bounds and tensor iter_args
    //    into vla.iterative_solver_loop when marked or iterative-solver-shaped.
    SmallVector<scf::ForOp> candidateLoops;
    moduleOp.walk([&](scf::ForOp forOp) {
      if (!forOp.getInitArgs().empty() &&
          llvm::all_of(forOp.getInitArgs().getTypes(),
                       [](Type t) { return isa<RankedTensorType>(t); })) {
        if (forOp->hasAttr("laser.solver_loop") ||
            forOp.getInitArgs().size() <= 4) {
          candidateLoops.push_back(forOp);
        }
      }
    });

    for (scf::ForOp forOp : candidateLoops) {
      APInt lb, ub, step;
      if (!matchPattern(forOp.getLowerBound(), m_ConstantInt(&lb)) ||
          !matchPattern(forOp.getUpperBound(), m_ConstantInt(&ub)) ||
          !matchPattern(forOp.getStep(), m_ConstantInt(&step)) ||
          step.sle(0)) {
        continue;
      }
      int64_t trips = (ub.getSExtValue() - lb.getSExtValue() +
                       step.getSExtValue() - 1) /
                      step.getSExtValue();
      if (trips <= 1 || trips > 64) {
        continue;
      }
      // Only lift if body contains compute (linalg / attention / solver)
      bool hasCompute = false;
      forOp.getBody()->walk([&](Operation *inner) {
        if (isa<linalg::LinalgOp, IREE::LinalgExt::AttentionOp>(inner)) {
          hasCompute = true;
        }
      });
      if (!hasCompute) {
        continue;
      }
      // Tag scf.for with Timely epoch metadata (preserve scf.for for IREE
      // compatibility while recording lifted solver metadata)
      forOp->setAttr("laser.solver_loop_steps",
                     builder.getI64IntegerAttr(trips));
      auto actionEpoch = Sched::LogicalEpochAttr::get(ctx, 0, 0, 0, 0);
      auto actionLane = Sched::LaneKindAttr::get(ctx, LaneKind::Action);
      forOp->setAttr("laser.epoch", actionEpoch);
      forOp->setAttr("laser.lane", actionLane);
      forOp.getBody()->walk([&](Operation *inner) {
        if (!inner->hasTrait<OpTrait::IsTerminator>()) {
          inner->setAttr("laser.epoch", actionEpoch);
          inner->setAttr("laser.lane", actionLane);
        }
      });
      totalLoopsLifted++;
    }

    // 2. Tag unrolled repeated solver stage chains in functions by analyzing
    //    weight global reuse multiplicity across contractions (model-agnostic).
    moduleOp.walk([&](Operation *fnOp) {
      if (!isa<func::FuncOp, IREE::Util::FuncOp>(fnOp)) {
        return;
      }
      llvm::StringMap<SmallVector<Operation *>> globalLoadOccurrences;
      fnOp->walk([&](IREE::Util::GlobalLoadOp loadOp) {
        globalLoadOccurrences[loadOp.getGlobal()].push_back(loadOp);
      });

      // Find weight-global chains feeding >= 2 distinct Matmul/BatchMatmul
      // consumers (model-agnostic detection of unrolled iterative solver steps
      // even when iree-turbine CSE'd the util.global.load itself).
      SmallVector<Operation *> primarySolverStepAnchors;
      fnOp->walk([&](IREE::Util::GlobalLoadOp loadOp) {
        SmallVector<Operation *> matmulUses;
        SmallVector<Value> worklist{loadOp.getResult()};
        llvm::SmallPtrSet<Operation *, 16> visited;
        while (!worklist.empty()) {
          Value v = worklist.pop_back_val();
          for (Operation *user : v.getUsers()) {
            if (!visited.insert(user).second) {
              continue;
            }
            if (isa<linalg::MatmulOp, linalg::BatchMatmulOp>(user)) {
              if (!user->getParentOfType<scf::ForOp>()) {
                matmulUses.push_back(user);
              }
            } else if (isa<linalg::TransposeOp, tensor::CollapseShapeOp,
                           tensor::ExpandShapeOp>(user) ||
                       (isa<linalg::GenericOp>(user) &&
                        cast<linalg::GenericOp>(user).getNumReductionLoops() == 0 &&
                        user->getNumOperands() <= 2)) {
              for (Value r : user->getResults()) {
                worklist.push_back(r);
              }
            }
          }
        }
        if (matmulUses.size() >= 2 &&
            matmulUses.size() > primarySolverStepAnchors.size()) {
          primarySolverStepAnchors = std::move(matmulUses);
        }
      });

      int64_t maxMultiplicity =
          static_cast<int64_t>(primarySolverStepAnchors.size());
      for (const auto &kv : globalLoadOccurrences) {
        int64_t count = static_cast<int64_t>(kv.second.size());
        if (count >= 2 && count > maxMultiplicity) {
          maxMultiplicity = count;
          primarySolverStepAnchors = kv.second;
        }
      }

      if (maxMultiplicity >= 2) {
        unrolledStepsDetected = std::max(unrolledStepsDetected, maxMultiplicity);
      }

      // Sort anchors by block order and map each occurrence to step k = 0..K-1.
      llvm::DenseMap<Operation *, int32_t> loadStepMarker;
      if (primarySolverStepAnchors.size() >= 2) {
        std::sort(primarySolverStepAnchors.begin(),
                  primarySolverStepAnchors.end(),
                  [](Operation *a, Operation *b) {
                    if (a->getBlock() == b->getBlock()) {
                      return a->isBeforeInBlock(b);
                    }
                    return a < b;
                  });
        for (size_t k = 0; k < primarySolverStepAnchors.size(); ++k) {
          loadStepMarker[primarySolverStepAnchors[k]] =
              static_cast<int32_t>(k);
        }
      }

      int32_t currentStep = -1;
      for (Region &reg : fnOp->getRegions()) {
        for (Block &block : reg) {
          for (Operation &op : block) {
            if (auto it = loadStepMarker.find(&op);
                it != loadStepMarker.end()) {
              currentStep = it->second;
            }
            // Check static completeness for dynamic control flow
            if (auto ifOp = dyn_cast<scf::IfOp>(&op)) {
              if (!matchPattern(ifOp.getCondition(), m_Constant())) {
                staticComplete = false;
              }
            }
            if (auto condBr = dyn_cast<cf::CondBranchOp>(&op)) {
              if (!matchPattern(condBr.getCondition(), m_Constant())) {
                staticComplete = false;
              }
            }

            LaneKind lane =
                (currentStep >= 0) ? LaneKind::Action : LaneKind::Compute;
            if (auto convOp = dyn_cast<linalg::Conv2DNchwFchwOp>(&op)) {
              if (isImagePackConv(convOp)) {
                lane = LaneKind::Decode;
                op.setAttr("laser.op_role",
                           builder.getStringAttr("ImagePack"));
              }
            } else if (op.getName().getStringRef().starts_with("hal.tensor.import")) {
              lane = LaneKind::IO;
            }
            if (op.hasAttr("laser.solver_loop_steps") ||
                op.hasAttr("laser.licm_hoisted")) {
              continue;
            }
            op.setAttr("laser.epoch",
                       Sched::LogicalEpochAttr::get(ctx, 0, 0, currentStep, 0));
            op.setAttr("laser.lane", Sched::LaneKindAttr::get(ctx, lane));
          }
        }
      }
    });

    if (auto prevSteps =
            moduleOp->getAttrOfType<IntegerAttr>("laser.unrolled_solver_steps")) {
      unrolledStepsDetected =
          std::max(unrolledStepsDetected, prevSteps.getInt());
    }
    if (auto prevRec = moduleOp->getAttrOfType<IntegerAttr>(
            "laser.linear_recurrences_lifted")) {
      linearRecurrencesLifted =
          std::max(linearRecurrencesLifted, prevRec.getInt());
    }
    moduleOp->setAttr("laser.static_complete",
                      builder.getBoolAttr(staticComplete));
    moduleOp->setAttr("laser.batch_size",
                      builder.getI64IntegerAttr(batchSize));
    moduleOp->setAttr("laser.solver_loops_lifted",
                      builder.getI64IntegerAttr(totalLoopsLifted));
    moduleOp->setAttr("laser.unrolled_solver_steps",
                      builder.getI64IntegerAttr(unrolledStepsDetected));
    moduleOp->setAttr("laser.linear_recurrences_lifted",
                      builder.getI64IntegerAttr(linearRecurrencesLifted));

    if (strictCompleteness && !staticComplete) {
      moduleOp.emitError(
          "VlaStructureLiftPass: untracked dynamic control flow violates "
          "static completeness");
      signalPassFailure();
    }
  }
};

} // namespace
} // namespace mlir::iree_compiler::IREE::LaserVLA
