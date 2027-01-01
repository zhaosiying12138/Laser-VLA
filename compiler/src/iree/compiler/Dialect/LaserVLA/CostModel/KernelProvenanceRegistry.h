// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_DIALECT_LASERVLA_COSTMODEL_KERNELPROVENANCEREGISTRY_H_
#define IREE_COMPILER_DIALECT_LASERVLA_COSTMODEL_KERNELPROVENANCEREGISTRY_H_

#include "iree/compiler/Dialect/LaserVLA/CostModel/BlackwellCostModel.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "llvm/ADT/SmallVector.h"

#include <string>

namespace mlir::iree_compiler::IREE::LaserVLA {

// Physical tensor contracts are part of eligibility. A projection consuming
// two BF16 components cannot bind a single-plane activation by accident.
enum class KernelABI { Standard, PairNorm, PairGemm, PairGelu, PairRope, PairAttention };

struct CandidateContract {
  bool can_pack = true;
  bool weight_only = false;
  bool prequantized = false;
  bool has_bias = false;
  bool has_residual = false;
  bool causal = false;
};

struct KernelProvenanceEntry {
  std::string kernel_id;
  std::string origin_kind;
  std::string source_repo;
  std::string commit_or_version;
  std::string source_file;
  std::string original_symbol;
  std::string license;
  OpRoleKind supported_role;
  ElemFmt preferred_fmt;
  ExecModeKind exec_mode;
  int64_t min_m = 1;
  int64_t max_m = 1LL << 30;
  int64_t k_align = 1;
  bool supports_epilogue = false;
  bool supports_pdl = true;
  // Hardware tile & precision-split geometry for BlackwellCostModel
  ElemFmt weight_fmt = ElemFmt::BF16;
  ElemFmt act_fmt = ElemFmt::BF16;
  int64_t tile_m = 64;
  int64_t tile_n = 64;
  int64_t tile_k = 64;
  bool is_split_k = false;
  bool is_stream_k = false;
  bool is_warp_split = false;
  double tc_efficiency = 0.33;
  bool needs_act_quant = false;
  KernelABI abi = KernelABI::Standard;
};

struct CandidateResult {
  KernelProvenanceEntry provenance;
  ElemFmt fmt = ElemFmt::BF16;
  ElemFmt act_fmt = ElemFmt::BF16;
  bool needs_act_quant = false;
  int32_t block_size = 1;
  ScaleFmt scale_fmt = ScaleFmt::NONE;
  ScaleLayout sf_layout = ScaleLayout::LINEAR;
  EpilogueKind epilogue = EpilogueKind::NONE;
  double est_latency_us = 0.0;
  int64_t est_bw_bytes = 0;
  int64_t est_vram_bytes = 0;
  int64_t w_set_bytes = 0;

  HAL::KernelCandidateAttr toAttr(MLIRContext *ctx) const;
  HAL::KernelProvenanceAttr toProvenanceAttr(MLIRContext *ctx) const;
};

class KernelProvenanceRegistry {
public:
  KernelProvenanceRegistry();

  const llvm::SmallVector<KernelProvenanceEntry, 16> &entries() const {
    return entries_;
  }

  /// Enumerates legal SM120 candidates, scores them with BlackwellCostModel,
  /// and applies 2D Pareto pruning on (est_vram_bytes, est_latency_us) keeping
  /// at most `max_keep` (default 3) non-dominated candidates.
  llvm::SmallVector<CandidateResult, 3> selectParetoCandidates(
      const BlackwellCostModel &costModel, OpRoleKind role, int64_t M,
      int64_t N, int64_t K, int64_t batch, ElemFmt targetFmt,
      EpilogueKind epilogue, bool enablePdl, int64_t mxfp8MinM = 64,
      size_t maxKeep = 3, int64_t totalConstantBytes = 0,
      int64_t auxOpCount = 0, int64_t auxTensorBytes = 0,
      int64_t seqSteps = 1, int64_t kvHeads = 0,
      bool includeDominated = false,
      KernelABI abi = KernelABI::Standard,
      CandidateContract contract = {}) const;

private:
  llvm::SmallVector<KernelProvenanceEntry, 16> entries_;
};

} // namespace mlir::iree_compiler::IREE::LaserVLA

#endif // IREE_COMPILER_DIALECT_LASERVLA_COSTMODEL_KERNELPROVENANCEREGISTRY_H_
