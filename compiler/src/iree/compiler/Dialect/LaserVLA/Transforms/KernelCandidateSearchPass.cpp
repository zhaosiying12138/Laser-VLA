// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/CostModel/BlackwellCostModel.h"
#include "iree/compiler/Dialect/LaserVLA/CostModel/KernelProvenanceRegistry.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserInterfaces.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAOps.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/StringSet.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

namespace mlir::iree_compiler::IREE::LaserVLA {

#define GEN_PASS_DEF_KERNELCANDIDATESEARCHPASS
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h.inc"

namespace {

static void inferStageShapeAndRole(Operation *op, OpRoleKind &role, int64_t &M,
                                   int64_t &N, int64_t &K, int64_t &auxOpCount,
                                   int64_t &auxTensorBytes, int64_t &seqSteps,
                                   int64_t &kvHeads) {
  role = OpRoleKind::Elementwise;
  M = 1;
  N = 1;
  K = 1;
  auxOpCount = 0;
  auxTensorBytes = 0;
  seqSteps = 1;
  kvHeads = 0;
  auto inspectLeaf = [&](Operation *leaf) {
    if (auto mm = dyn_cast<linalg::MatmulOp>(leaf)) {
      role = OpRoleKind::GEMM;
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
      return true;
    }
    if (auto bmm = dyn_cast<linalg::BatchMatmulOp>(leaf)) {
      role = OpRoleKind::GEMM;
      auto aTy = dyn_cast<RankedTensorType>(bmm.getInputs()[0].getType());
      auto bTy = dyn_cast<RankedTensorType>(bmm.getInputs()[1].getType());
      if (aTy && bTy && aTy.getRank() >= 3 &&
          (bTy.getRank() == 2 || bTy.getRank() >= 3)) {
        M = std::max<int64_t>(1, aTy.getDimSize(0) * aTy.getDimSize(1));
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
      return true;
    }
    {
      int64_t cB = 1, cS = 1;
      if (isBatchedContractionGenericOp(leaf, &cB, &cS, &N, &K)) {
        M = std::max<int64_t>(1, cB * cS);
        role = OpRoleKind::GEMM;
        return true;
      }
    }
    if (auto attn = dyn_cast<IREE::LinalgExt::AttentionOp>(leaf)) {
      role = OpRoleKind::Attention;
      auto qTy = dyn_cast<RankedTensorType>(attn.getQuery().getType());
      auto kTy = dyn_cast<RankedTensorType>(attn.getKey().getType());
      if (qTy && kTy && (qTy.getRank() == 3 || qTy.getRank() == 4) &&
          kTy.getRank() == qTy.getRank()) {
        bool isRank4 = (qTy.getRank() == 4);
        bool kTransposed = false;
        auto maps = attn.getIndexingMapsArray();
        if (maps.size() >= 2) {
          AffineMap kMap = maps[1];
          if (!isRank4 && kMap.getNumResults() == 3 &&
              kMap.getDimPosition(1) == 3 && kMap.getDimPosition(2) == 4) {
            kTransposed = true;
          } else if (isRank4 && kMap.getNumResults() == 4 &&
                     kMap.getDimPosition(2) == 4 && kMap.getDimPosition(3) == 5) {
            kTransposed = true;
          }
        }
        int64_t batch = isRank4 ? std::max<int64_t>(1, qTy.getDimSize(0)) : 1;
        int64_t qH = std::max<int64_t>(1, isRank4 ? qTy.getDimSize(1) : qTy.getDimSize(0));
        int64_t qLen = std::max<int64_t>(1, isRank4 ? qTy.getDimSize(2) : qTy.getDimSize(1));
        int64_t headD = std::max<int64_t>(1, isRank4 ? qTy.getDimSize(3) : qTy.getDimSize(2));
        int64_t kvH = std::max<int64_t>(1, isRank4 ? kTy.getDimSize(1) : kTy.getDimSize(0));
        int64_t kD1 = isRank4 ? kTy.getDimSize(2) : kTy.getDimSize(1);
        int64_t kD2 = isRank4 ? kTy.getDimSize(3) : kTy.getDimSize(2);
        int64_t kvLen = std::max<int64_t>(1, kTransposed ? kD2 : kD1);
        M = batch * qH * qLen;
        N = kvLen;
        K = headD;
        seqSteps = qLen;
        kvHeads = batch * kvH;
      }
      return true;
    }
    if (auto conv = dyn_cast<linalg::Conv2DNchwFchwOp>(leaf)) {
      if (auto r = conv->getAttrOfType<StringAttr>("laser.op_role");
          r && r.getValue() == "ImagePack") {
        role = OpRoleKind::ImagePack;
      } else {
        role = OpRoleKind::GEMM;
      }
      auto outTy = dyn_cast<RankedTensorType>(conv.getResult(0).getType());
      if (outTy && outTy.getRank() == 4) {
        M = std::max<int64_t>(1, outTy.getDimSize(0) * outTy.getDimSize(2) *
                                     outTy.getDimSize(3));
        N = std::max<int64_t>(1, outTy.getDimSize(1));
        K = 3 * 16 * 16;
      }
      return true;
    }
    if (auto r = leaf->getAttrOfType<StringAttr>("laser.op_role")) {
      if (r.getValue() == "LinearRecurrence") {
        role = OpRoleKind::LinearRecurrence;
        int64_t gdnB = 1, gdnSeq = 1, gdnHV = 1, gdnDK = 64, gdnDV = 64;
        if (auto a = leaf->getAttrOfType<IntegerAttr>("laser.gdn_batch"))
          gdnB = std::max<int64_t>(1, a.getInt());
        if (auto a = leaf->getAttrOfType<IntegerAttr>("laser.gdn_seq_len"))
          gdnSeq = std::max<int64_t>(1, a.getInt());
        if (auto a = leaf->getAttrOfType<IntegerAttr>("laser.gdn_h_v"))
          gdnHV = std::max<int64_t>(1, a.getInt());
        if (auto a = leaf->getAttrOfType<IntegerAttr>("laser.gdn_d_k"))
          gdnDK = std::max<int64_t>(1, a.getInt());
        if (auto a = leaf->getAttrOfType<IntegerAttr>("laser.gdn_d_v"))
          gdnDV = std::max<int64_t>(1, a.getInt());
        M = gdnB * gdnSeq * gdnHV;
        N = gdnDV;
        K = gdnDK;
        seqSteps = gdnSeq;
        kvHeads = gdnB * gdnHV;
        return true;
      }
    }
    return false;
  };

  if (auto stage = dyn_cast<Sched::StageRegionOp>(op)) {
    Operation *primaryLeaf = nullptr;
    for (Operation &inner : stage.getBody().front()) {
      if (!primaryLeaf && inspectLeaf(&inner)) {
        primaryLeaf = &inner;
        continue;
      }
      if (isa<linalg::LinalgOp, IREE::LinalgExt::AttentionOp>(&inner)) {
        auxOpCount++;
        for (Type rt : inner.getResultTypes()) {
          auxTensorBytes =
              std::max(auxTensorBytes, estimateTensorTypeBytes(rt));
        }
      }
    }
    if (!primaryLeaf) {
      for (Type rt : stage.getResultTypes()) {
        auxTensorBytes = std::max(auxTensorBytes, estimateTensorTypeBytes(rt));
      }
    }
  } else {
    inspectLeaf(op);
  }
}

struct KernelCandidateSearchPass
    : public impl::KernelCandidateSearchPassBase<KernelCandidateSearchPass> {
  using KernelCandidateSearchPassBase::KernelCandidateSearchPassBase;

  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    if (moduleOp->hasAttr("iree.consteval")) return;
    MLIRContext *ctx = &getContext();
    OpBuilder builder(ctx);

    GpuModel gpu = GpuModel::fromSpecStringOrPath(gpuSpec);
    BlackwellCostModel costModel(gpu);
    KernelProvenanceRegistry registry;

    ElemFmt tierFmt = ElemFmt::MXFP8;
    if (quantTier == "bf16") {
      tierFmt = ElemFmt::BF16;
    } else if (quantTier == "nvfp4_mixed") {
      tierFmt = ElemFmt::NVFP4;
    }

    int64_t totalConstantBytes = 0;
    moduleOp.walk([&](IREE::Util::GlobalOp g) {
      if (g.getSymName().starts_with("__hoisted_tensor_")) {
        return;
      }
      totalConstantBytes += estimateTensorTypeBytes(g.getType());
    });
    int64_t unbakedBatch = getUnbakedBatchScale(moduleOp, batchSize);

    int64_t opsSearched = 0;
    SmallVector<Attribute> provenanceList;
    llvm::StringSet<> seenProvenanceIds;

    auto processTarget = [&](Operation *op) {
      OpRoleKind role;
      int64_t M, N, K, auxOpCount, auxTensorBytes, seqSteps, kvHeads;
      inferStageShapeAndRole(op, role, M, N, K, auxOpCount, auxTensorBytes,
                             seqSteps, kvHeads);

      ElemFmt opTargetFmt = tierFmt;
      EpilogueKind epi = EpilogueKind::NONE;
      if (auto qd = op->getAttrOfType<VLA::QuantDomainAttr>("laser.quant_domain")) {
        opTargetFmt = qd.getElemFmt();
        epi = qd.getEpilogue();
      }

      auto cands = registry.selectParetoCandidates(
          costModel, role, M, N, K, unbakedBatch,
          opTargetFmt, epi, enablePdl, mxfp8MinM, /*maxKeep=*/3,
          totalConstantBytes, auxOpCount, auxTensorBytes, seqSteps, kvHeads);
      if (cands.empty()) {
        return;
      }

      SmallVector<Attribute> candAttrs;
      for (const auto &c : cands) {
        candAttrs.push_back(c.toAttr(ctx));
        if (seenProvenanceIds.insert(c.provenance.kernel_id).second) {
          provenanceList.push_back(c.toProvenanceAttr(ctx));
        }
      }
      op->setAttr("laser.candidates", builder.getArrayAttr(candAttrs));
      op->setAttr("laser.selected_candidate", cands.front().toAttr(ctx));
      auto selKernelAttr =
          builder.getStringAttr(cands.front().provenance.kernel_id);
      auto selActFmtAttr = builder.getI32IntegerAttr(
          static_cast<int32_t>(cands.front().act_fmt));
      auto selNeedsActQuantAttr =
          builder.getBoolAttr(cands.front().needs_act_quant);
      op->setAttr("laser.selected_kernel_id", selKernelAttr);
      op->setAttr("laser.selected_act_fmt", selActFmtAttr);
      op->setAttr("laser.selected_needs_act_quant", selNeedsActQuantAttr);

      if (auto stage = dyn_cast<Sched::StageRegionOp>(op)) {
        for (Operation &inner : stage.getBody().front()) {
          if (isa<linalg::MatmulOp, linalg::BatchMatmulOp,
                  linalg::Conv2DNchwFchwOp,
                  IREE::LinalgExt::AttentionOp>(&inner) ||
              isBatchedContractionGenericOp(&inner)) {
            inner.setAttr("laser.selected_kernel_id", selKernelAttr);
            inner.setAttr("laser.selected_act_fmt", selActFmtAttr);
            inner.setAttr("laser.selected_needs_act_quant",
                          selNeedsActQuantAttr);
            inner.setAttr("laser.selected_candidate",
                          cands.front().toAttr(ctx));
          }
        }
      }

      if (auto candIface = dyn_cast<LaserHalKernelCandidateInterface>(op)) {
        candIface.setSelectedCandidate(cands.front().toAttr(ctx));
      }
      opsSearched++;
    };

    moduleOp.walk([&](Operation *op) {
      if (isa<Sched::StageRegionOp, HAL::CustomDispatchOp,
              VLA::EpilogueFuseOp>(op)) {
        processTarget(op);
      } else if (!op->getParentOfType<Sched::StageRegionOp>() &&
                 (isa<linalg::MatmulOp, linalg::BatchMatmulOp,
                      linalg::Conv2DNchwFchwOp,
                      IREE::LinalgExt::AttentionOp>(op) ||
                  isBatchedContractionGenericOp(op))) {
        processTarget(op);
      }
    });

    moduleOp->setAttr("laser.kernel_search_ops",
                      builder.getI64IntegerAttr(opsSearched));
    moduleOp->setAttr("laser.kernel_provenance_table",
                      builder.getArrayAttr(provenanceList));
  }
};

} // namespace
} // namespace mlir::iree_compiler::IREE::LaserVLA
