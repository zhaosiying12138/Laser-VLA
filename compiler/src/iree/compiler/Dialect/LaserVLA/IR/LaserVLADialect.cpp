// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLADialect.h"

#include "iree/compiler/Dialect/LaserVLA/IR/LaserInterfaces.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAOps.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtDialect.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"

namespace mlir::iree_compiler::IREE::LaserVLA {

int64_t estimateTensorTypeBytes(Type t) {
  auto rt = dyn_cast<RankedTensorType>(t);
  if (!rt || !rt.hasStaticShape()) {
    return 0;
  }
  int64_t bits =
      rt.getElementType().isIntOrFloat() ? rt.getElementTypeBitWidth() : 16;
  return (rt.getNumElements() * bits + 7) / 8;
}

namespace {

static int64_t getOpFootprint(Operation *op) {
  int64_t total = 0;
  for (Value v : op->getOperands()) {
    total += estimateTensorTypeBytes(v.getType());
  }
  for (Value v : op->getResults()) {
    total += estimateTensorTypeBytes(v.getType());
  }
  return total;
}

template <typename OpTy, OpRoleKind Role>
struct LinalgContractModel
    : public VlaOpContractInterface::ExternalModel<
          LinalgContractModel<OpTy, Role>, OpTy> {
  OpRoleKind getOpRole(Operation *op) const {
    if constexpr (std::is_same_v<OpTy, linalg::GenericOp>) {
      auto gen = cast<linalg::GenericOp>(op);
      if (gen.getNumReductionLoops() > 0) {
        return OpRoleKind::Norm;
      }
      return OpRoleKind::Elementwise;
    }
    return Role;
  }

  SmallVector<VLA::QuantDomainAttr>
  getAllowedQuantDomains(Operation *op) const {
    auto *ctx = op->getContext();
    SmallVector<VLA::QuantDomainAttr> domains;
    domains.push_back(VLA::QuantDomainAttr::get(
        ctx, ElemFmt::BF16, 1, ScaleFmt::NONE, ScaleLayout::LINEAR,
        EpilogueKind::NONE));
    if (Role == OpRoleKind::GEMM || Role == OpRoleKind::Attention) {
      domains.push_back(VLA::QuantDomainAttr::get(
          ctx, ElemFmt::MXFP8, 32, ScaleFmt::E8M0,
          ScaleLayout::SWIZZLED_128X4, EpilogueKind::NONE));
      domains.push_back(VLA::QuantDomainAttr::get(
          ctx, ElemFmt::NVFP4, 16, ScaleFmt::E4M3,
          ScaleLayout::SWIZZLED_128X4, EpilogueKind::NONE));
    }
    return domains;
  }

  int64_t getMemoryFootprintBytes(Operation *op) const {
    return getOpFootprint(op);
  }
};

template <typename OpTy>
struct GenericSchedulableModel
    : public LaserSchedulableOpInterface::ExternalModel<
          GenericSchedulableModel<OpTy>, OpTy> {
  Sched::LogicalEpochAttr getLogicalEpoch(Operation *op) const {
    return op->getAttrOfType<Sched::LogicalEpochAttr>("laser.epoch");
  }
  void setLogicalEpoch(Operation *op, Sched::LogicalEpochAttr epoch) const {
    op->setAttr("laser.epoch", epoch);
  }
  LaneKind getLaneKind(Operation *op) const {
    if (auto laneAttr = op->getAttrOfType<Sched::LaneKindAttr>("laser.lane")) {
      return laneAttr.getValue();
    }
    return LaneKind::Compute;
  }
  bool isLoopInvariantInSolver(Operation *op) const {
    if (auto ep = getLogicalEpoch(op)) {
      return ep.getStep() < 0;
    }
    return false;
  }
};

} // namespace

void registerLaserVLADialects(DialectRegistry &registry) {
  registry.insert<VLA::VlaDialect, Sched::LaserSchedDialect,
                  State::LaserStateDialect, HAL::LaserHalDialect>();

  registry.addExtension(+[](MLIRContext *ctx, linalg::LinalgDialect *dialect) {
    linalg::MatmulOp::attachInterface<
        LinalgContractModel<linalg::MatmulOp, OpRoleKind::GEMM>>(*ctx);
    linalg::BatchMatmulOp::attachInterface<
        LinalgContractModel<linalg::BatchMatmulOp, OpRoleKind::GEMM>>(*ctx);
    linalg::Conv2DNchwFchwOp::attachInterface<
        LinalgContractModel<linalg::Conv2DNchwFchwOp, OpRoleKind::GEMM>>(*ctx);
    linalg::GenericOp::attachInterface<
        LinalgContractModel<linalg::GenericOp, OpRoleKind::Elementwise>>(*ctx);

    linalg::MatmulOp::attachInterface<
        GenericSchedulableModel<linalg::MatmulOp>>(*ctx);
    linalg::BatchMatmulOp::attachInterface<
        GenericSchedulableModel<linalg::BatchMatmulOp>>(*ctx);
    linalg::Conv2DNchwFchwOp::attachInterface<
        GenericSchedulableModel<linalg::Conv2DNchwFchwOp>>(*ctx);
    linalg::GenericOp::attachInterface<
        GenericSchedulableModel<linalg::GenericOp>>(*ctx);
  });

  registry.addExtension(
      +[](MLIRContext *ctx, IREE::LinalgExt::IREELinalgExtDialect *dialect) {
        IREE::LinalgExt::AttentionOp::attachInterface<LinalgContractModel<
            IREE::LinalgExt::AttentionOp, OpRoleKind::Attention>>(*ctx);
        IREE::LinalgExt::AttentionOp::attachInterface<
            GenericSchedulableModel<IREE::LinalgExt::AttentionOp>>(*ctx);
      });
}

} // namespace mlir::iree_compiler::IREE::LaserVLA
