// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpImplementation.h"

#include "iree/compiler/Dialect/LaserVLA/IR/LaserInterfaces.cpp.inc"

namespace mlir::iree_compiler::IREE::LaserVLA::VLA {

LogicalResult IterativeSolverLoopOp::verify() {
  if (getNumSteps() <= 0) {
    return emitOpError("num_steps must be > 0");
  }
  Block &body = getBody().front();
  size_t expectedArgs = getInvariants().size() + getInitArgs().size();
  if (body.getNumArguments() != expectedArgs) {
    return emitOpError("body block argument count (")
           << body.getNumArguments() << ") must equal invariants + init_args ("
           << expectedArgs << ")";
  }
  if (getResults().size() != getInitArgs().size()) {
    return emitOpError("result count must equal init_args count");
  }
  auto yieldOp = dyn_cast<YieldOp>(body.getTerminator());
  if (!yieldOp) {
    return emitOpError("body must terminate with vla.yield");
  }
  if (yieldOp.getOperands().size() != getInitArgs().size()) {
    return emitOpError("vla.yield operand count must equal init_args count");
  }
  return success();
}

bool IterativeSolverLoopOp::isDefinedOutsideOfLoop(Value value) {
  return !getBody().isAncestor(value.getParentRegion());
}

SmallVector<Region *> IterativeSolverLoopOp::getLoopRegions() {
  return {&getBody()};
}

std::optional<SmallVector<Value>> IterativeSolverLoopOp::getLoopInductionVars() {
  return SmallVector<Value>{};
}

std::optional<SmallVector<OpFoldResult>>
IterativeSolverLoopOp::getLoopLowerBounds() {
  OpBuilder b(getContext());
  return SmallVector<OpFoldResult>{b.getIndexAttr(0)};
}

std::optional<SmallVector<OpFoldResult>>
IterativeSolverLoopOp::getLoopUpperBounds() {
  OpBuilder b(getContext());
  return SmallVector<OpFoldResult>{b.getIndexAttr(getNumSteps())};
}

std::optional<SmallVector<OpFoldResult>> IterativeSolverLoopOp::getLoopSteps() {
  OpBuilder b(getContext());
  return SmallVector<OpFoldResult>{b.getIndexAttr(1)};
}

MutableArrayRef<OpOperand> IterativeSolverLoopOp::getInitsMutable() {
  return getInitArgsMutable();
}

Block::BlockArgListType IterativeSolverLoopOp::getRegionIterArgs() {
  return getBody().front().getArguments().drop_front(getInvariants().size());
}

std::optional<ResultRange> IterativeSolverLoopOp::getLoopResults() {
  return getResults();
}

std::optional<MutableArrayRef<OpOperand>>
IterativeSolverLoopOp::getYieldedValuesMutable() {
  auto yieldOp = cast<YieldOp>(getBody().front().getTerminator());
  return yieldOp.getOperandsMutable();
}

std::optional<APInt> IterativeSolverLoopOp::getStaticTripCount() {
  return APInt(64, static_cast<uint64_t>(getNumSteps()));
}

OpRoleKind IterativeSolverLoopOp::getOpRole() {
  return OpRoleKind::Integrators;
}

SmallVector<QuantDomainAttr> IterativeSolverLoopOp::getAllowedQuantDomains() {
  auto *ctx = getContext();
  return {QuantDomainAttr::get(ctx, ElemFmt::BF16, 1, ScaleFmt::NONE,
                               ScaleLayout::LINEAR, EpilogueKind::NONE)};
}

int64_t IterativeSolverLoopOp::getMemoryFootprintBytes() {
  int64_t bytes = 0;
  for (Value v : getInvariants()) {
    bytes += estimateTensorTypeBytes(v.getType());
  }
  for (Value v : getInitArgs()) {
    bytes += estimateTensorTypeBytes(v.getType());
  }
  return bytes;
}

Sched::LogicalEpochAttr IterativeSolverLoopOp::getLogicalEpoch() {
  return getEpochAttr();
}

void IterativeSolverLoopOp::setLogicalEpoch(Sched::LogicalEpochAttr epoch) {
  setEpochAttr(epoch);
}

LaneKind IterativeSolverLoopOp::getLaneKind() { return LaneKind::Action; }

bool IterativeSolverLoopOp::isLoopInvariantInSolver() { return false; }

OpRoleKind IndexedParamSelectOp::getOpRole() {
  return OpRoleKind::Elementwise;
}

SmallVector<QuantDomainAttr> IndexedParamSelectOp::getAllowedQuantDomains() {
  auto *ctx = getContext();
  return {QuantDomainAttr::get(ctx, ElemFmt::BF16, 1, ScaleFmt::NONE,
                               ScaleLayout::LINEAR, EpilogueKind::NONE)};
}

int64_t IndexedParamSelectOp::getMemoryFootprintBytes() {
  return estimateTensorTypeBytes(getResult().getType());
}

OpRoleKind QuantCastOp::getOpRole() { return OpRoleKind::Elementwise; }

SmallVector<QuantDomainAttr> QuantCastOp::getAllowedQuantDomains() {
  return {getSrcDomain(), getDstDomain()};
}

int64_t QuantCastOp::getMemoryFootprintBytes() {
  return estimateTensorTypeBytes(getInput().getType()) +
         estimateTensorTypeBytes(getResult().getType());
}

OpRoleKind EpilogueFuseOp::getOpRole() { return OpRoleKind::GEMM; }

SmallVector<QuantDomainAttr> EpilogueFuseOp::getAllowedQuantDomains() {
  return {getQuantDomain()};
}

int64_t EpilogueFuseOp::getMemoryFootprintBytes() {
  return estimateTensorTypeBytes(getInput().getType()) +
         estimateTensorTypeBytes(getResult().getType());
}

SmallVector<HAL::KernelCandidateAttr> EpilogueFuseOp::getKernelCandidates() {
  SmallVector<HAL::KernelCandidateAttr> out;
  if (auto arr = getCandidatesAttr()) {
    for (Attribute a : arr) {
      if (auto c = dyn_cast<HAL::KernelCandidateAttr>(a)) {
        out.push_back(c);
      }
    }
  }
  return out;
}

std::optional<HAL::KernelCandidateAttr>
EpilogueFuseOp::getSelectedKernelCandidate() {
  if (auto c = getSelectedCandidateAttr()) {
    return c;
  }
  return std::nullopt;
}

void EpilogueFuseOp::setSelectedCandidate(HAL::KernelCandidateAttr candidate) {
  setSelectedCandidateAttr(candidate);
}

} // namespace mlir::iree_compiler::IREE::LaserVLA::VLA

namespace mlir::iree_compiler::IREE::LaserVLA::Sched {

LogicalEpochAttr StageRegionOp::getLogicalEpoch() { return getEpochAttr(); }

void StageRegionOp::setLogicalEpoch(LogicalEpochAttr epoch) {
  setEpochAttr(epoch);
}

LaneKind StageRegionOp::getLaneKind() { return getLane(); }

bool StageRegionOp::isLoopInvariantInSolver() {
  if (auto ep = getEpochAttr()) {
    return ep.getStep() < 0;
  }
  return false;
}

SmallVector<HAL::KernelCandidateAttr> StageRegionOp::getKernelCandidates() {
  SmallVector<HAL::KernelCandidateAttr> out;
  if (auto arr = getCandidatesAttr()) {
    for (Attribute a : arr) {
      if (auto c = dyn_cast<HAL::KernelCandidateAttr>(a)) {
        out.push_back(c);
      }
    }
  }
  return out;
}

std::optional<HAL::KernelCandidateAttr>
StageRegionOp::getSelectedKernelCandidate() {
  if (auto c = getSelectedCandidateAttr()) {
    return c;
  }
  return std::nullopt;
}

void StageRegionOp::setSelectedCandidate(HAL::KernelCandidateAttr candidate) {
  setSelectedCandidateAttr(candidate);
}

LogicalEpochAttr MegaKernelRegionOp::getLogicalEpoch() {
  return getEpochAttr();
}

void MegaKernelRegionOp::setLogicalEpoch(LogicalEpochAttr epoch) {
  setEpochAttr(epoch);
}

LaneKind MegaKernelRegionOp::getLaneKind() { return LaneKind::Action; }

bool MegaKernelRegionOp::isLoopInvariantInSolver() { return false; }

SmallVector<HAL::KernelCandidateAttr>
MegaKernelRegionOp::getKernelCandidates() {
  SmallVector<HAL::KernelCandidateAttr> out;
  if (auto arr = getCandidatesAttr()) {
    for (Attribute a : arr) {
      if (auto c = dyn_cast<HAL::KernelCandidateAttr>(a)) {
        out.push_back(c);
      }
    }
  }
  return out;
}

std::optional<HAL::KernelCandidateAttr>
MegaKernelRegionOp::getSelectedKernelCandidate() {
  if (auto c = getSelectedCandidateAttr()) {
    return c;
  }
  return std::nullopt;
}

void MegaKernelRegionOp::setSelectedCandidate(
    HAL::KernelCandidateAttr candidate) {
  setSelectedCandidateAttr(candidate);
}

} // namespace mlir::iree_compiler::IREE::LaserVLA::Sched

namespace mlir::iree_compiler::IREE::LaserVLA::State {

SmallVector<Value> AllocRegionOp::getStateRegionsRead() { return {}; }
SmallVector<Value> AllocRegionOp::getStateRegionsWritten() {
  return {getRegion()};
}
HazardKind AllocRegionOp::getHazardKind() { return HazardKind::WAW; }

SmallVector<Value> ReadViewOp::getStateRegionsRead() { return {getRegion()}; }
SmallVector<Value> ReadViewOp::getStateRegionsWritten() { return {}; }
HazardKind ReadViewOp::getHazardKind() { return getHazard(); }

SmallVector<Value> StagedWriteOp::getStateRegionsRead() { return {}; }
SmallVector<Value> StagedWriteOp::getStateRegionsWritten() {
  return {getRegion()};
}
HazardKind StagedWriteOp::getHazardKind() { return getHazard(); }

SmallVector<Value> CommitOp::getStateRegionsRead() { return {}; }
SmallVector<Value> CommitOp::getStateRegionsWritten() { return {getRegion()}; }
HazardKind CommitOp::getHazardKind() { return HazardKind::WAW; }
int64_t CommitOp::getCommitEpoch() { return getTCommit(); }

SmallVector<Value> RollbackOp::getStateRegionsRead() { return {}; }
SmallVector<Value> RollbackOp::getStateRegionsWritten() {
  return {getRegion()};
}
HazardKind RollbackOp::getHazardKind() { return HazardKind::WAW; }

SmallVector<Value> RetireOp::getStateRegionsRead() { return {getRegion()}; }
SmallVector<Value> RetireOp::getStateRegionsWritten() { return {}; }
HazardKind RetireOp::getHazardKind() { return HazardKind::WAR; }
int64_t RetireOp::getRetireEpoch() { return getTRetire(); }

SmallVector<Value> RingSegmentsOp::getStateRegionsRead() {
  return {getRegion()};
}
SmallVector<Value> RingSegmentsOp::getStateRegionsWritten() { return {}; }
HazardKind RingSegmentsOp::getHazardKind() { return HazardKind::RAW; }

} // namespace mlir::iree_compiler::IREE::LaserVLA::State

namespace mlir::iree_compiler::IREE::LaserVLA::HAL {

Sched::LogicalEpochAttr CustomDispatchOp::getLogicalEpoch() {
  return getEpochAttr();
}

void CustomDispatchOp::setLogicalEpoch(Sched::LogicalEpochAttr epoch) {
  setEpochAttr(epoch);
}

LaneKind CustomDispatchOp::getLaneKind() { return getLane(); }

bool CustomDispatchOp::isLoopInvariantInSolver() {
  if (auto ep = getEpochAttr()) {
    return ep.getStep() < 0;
  }
  return false;
}

SmallVector<KernelCandidateAttr> CustomDispatchOp::getKernelCandidates() {
  SmallVector<KernelCandidateAttr> out;
  if (auto arr = getCandidatesAttr()) {
    for (Attribute a : arr) {
      if (auto c = dyn_cast<KernelCandidateAttr>(a)) {
        out.push_back(c);
      }
    }
  }
  return out;
}

std::optional<KernelCandidateAttr>
CustomDispatchOp::getSelectedKernelCandidate() {
  if (auto c = getSelectedCandidateAttr()) {
    return c;
  }
  return std::nullopt;
}

void CustomDispatchOp::setSelectedCandidate(KernelCandidateAttr candidate) {
  setSelectedCandidateAttr(candidate);
}

} // namespace mlir::iree_compiler::IREE::LaserVLA::HAL

#define GET_OP_CLASSES
#include "iree/compiler/Dialect/LaserVLA/IR/VlaOps.cpp.inc"

#define GET_OP_CLASSES
#include "iree/compiler/Dialect/LaserVLA/IR/LaserSchedOps.cpp.inc"

#define GET_OP_CLASSES
#include "iree/compiler/Dialect/LaserVLA/IR/LaserStateOps.cpp.inc"

#define GET_OP_CLASSES
#include "iree/compiler/Dialect/LaserVLA/IR/LaserHalOps.cpp.inc"
