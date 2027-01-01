// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_DIALECT_LASERVLA_COSTMODEL_BLACKWELLCOSTMODEL_H_
#define IREE_COMPILER_DIALECT_LASERVLA_COSTMODEL_BLACKWELLCOSTMODEL_H_

#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <string>

namespace mlir::iree_compiler::IREE::LaserVLA {

struct GpuModel {
  std::string arch = "sm_120";
  std::string sku = "RTX-5090-Laptop";
  int32_t sm_count = 82;
  int64_t l2_cache_bytes = 64LL * 1024 * 1024;
  double l2_usable_ratio = 0.75;
  double dram_bw_gbs = 896.0;
  double l2_bw_gbs = 2900.0;
  double pcie_bw_gbs = 25.0;
  int64_t vram_budget_bytes = 24463LL * 1024 * 1024;
  double peak_tc_bf16_tflops = 209.5;
  double peak_tc_fp8_tflops = 419.0;
  double peak_tc_mxfp8_tflops = 419.0;
  double peak_tc_nvfp4_tflops = 838.0;
  double peak_tc_int8_tflops = 419.0;
  double eta_tc = 0.33;
  int64_t smem_bytes_per_sm = 100 * 1024;
  int32_t resident_ctas = 2;
  double simt_tops = 21.0;
  double tc_issue_ratio = 0.64;
  double dram_efficiency = 0.85;
  double dram_latency_us = 0.42;
  double copy_launch_us = 1.05;
  int64_t gdn_scratch_bytes = 64LL << 20;
  double tau_node_us = 0.745;
  double tau_pdl_us = 0.352;
  double tau_desc_us = 0.25;
  // Serialized CUDA Graph dispatch step overhead above empty null-kernel launch
  // (parameter marshaling, grid launch & barrier coherence, cf. dispatch_knee_sm120).
  double graph_dispatch_overhead_us = 1.56;

  int64_t l2UsableBytes() const {
    return static_cast<int64_t>(static_cast<double>(l2_cache_bytes) *
                                l2_usable_ratio);
  }
  double peakTflops(ElemFmt fmt) const;
  double bytesPerElem(ElemFmt fmt) const;

  static GpuModel fromSpecStringOrPath(llvm::StringRef spec);
};

struct OpCostInput {
  OpRoleKind role = OpRoleKind::GEMM;
  int64_t M = 1;
  int64_t N = 1;
  int64_t K = 1;
  int64_t batch = 1;
  ElemFmt fmt = ElemFmt::BF16;
  bool has_split_fmt = false;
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
  EpilogueKind epilogue = EpilogueKind::NONE;
  ExecModeKind exec_mode = ExecModeKind::device_only;
  int64_t w_set_bytes = 0;
  int64_t total_constant_bytes = 0;
  int64_t aux_op_count = 0;
  int64_t aux_tensor_bytes = 0;
  int64_t seq_steps = 1;
  int64_t kv_heads = 0;
  bool enable_pdl = false;
  bool is_linear_recurrence = false;
  // Optional execution properties for a concrete kernel or post-fusion command.
  // The registry owns the string while estimating a candidate. Do not retain
  // this view beyond the estimate.
  llvm::StringRef kernel_id;
  int64_t input_bytes = 0;
  int64_t output_bytes = 0;
  int64_t weight_reuse_bytes = 0;
  bool causal = false;
  bool has_bias = false;
  bool has_residual = false;
  bool quantize_output = false;
  int64_t split_count = 0;  // Zero requests coverage-based split selection.
  bool shared_weights = true;
  bool is_simt = false;
  bool has_mask = false;
  bool out_f32 = false;
};

struct OpCostEstimate {
  double latency_us = 0.0;
  double compute_us = 0.0;
  double memory_us = 0.0;
  double launch_us = 0.0;
  double effective_bw_gbs = 0.0;
  int64_t effective_bytes = 0;
  bool hits_l2_cliff = false;
  bool epilogue_hidden = false;
};

class BlackwellCostModel {
public:
  explicit BlackwellCostModel(const GpuModel &gpu = GpuModel()) : gpu_(gpu) {}

  const GpuModel &gpu() const { return gpu_; }
  OpCostEstimate estimateOp(const OpCostInput &in) const;

private:
  GpuModel gpu_;
};

} // namespace mlir::iree_compiler::IREE::LaserVLA

#endif // IREE_COMPILER_DIALECT_LASERVLA_COSTMODEL_BLACKWELLCOSTMODEL_H_
