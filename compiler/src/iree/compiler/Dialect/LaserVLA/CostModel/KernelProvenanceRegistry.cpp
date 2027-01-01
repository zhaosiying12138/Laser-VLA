// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/CostModel/KernelProvenanceRegistry.h"
#include "iree/compiler/Dialect/LaserVLA/CostModel/BlackwellTileModel.h"
#include "mlir/IR/Builders.h"

#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <cmath>

namespace mlir::iree_compiler::IREE::LaserVLA {

KernelProvenanceRegistry::KernelProvenanceRegistry() {
  // Ordered with exact 1:1 MANIFEST.json kernel_id provenance and real SM120
  // hardware tile/split/quant geometry (zero iree_stock_linalg_sm120 fallback).
  entries_ = {
      {"apxinf_segmented_attn_l0",
       "reused_kernel",
       "https://github.com/infinigence/ApxInf.git",
       "b6f0d9036d7383aa87540570a4cd50ca27c15d4d",
       "crates/apxinf-cuda-new/native/kernels/custom/attention.cuh",
       "apxinf::attention::kernels::segmented_attention_kernel",
       "Apache-2.0",
       OpRoleKind::Attention,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       1, 65536, 8, false, true,
       ElemFmt::BF16, ElemFmt::BF16, 64, 64, 128, true, false, false, 0.88, false},
      {"laser_flash_attn_split_kv_sm120",
       "adapted_pattern",
       "https://github.com/infinigence/ApxInf.git",
       "b6f0d9036d7383aa87540570a4cd50ca27c15d4d",
       "crates/apxinf-cuda-new/native/kernels/custom/attention.cuh",
       "apxinf::attention::kernels::attention_scores_softmax",
       "Apache-2.0",
       OpRoleKind::Attention,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       1, 65536, 8, false, true,
       ElemFmt::BF16, ElemFmt::BF16, 128, 64, 72, false, false, false, 0.92, false},
      // Skinny W8A16 (MXFP8 weights + BF16 activations, no dynamic act quant)
      {"laser_mxfp8_epilogue_gemm_sm120",
       "adapted_pattern",
       "https://github.com/infinigence/ApxInf.git",
       "b6f0d9036d7383aa87540570a4cd50ca27c15d4d",
       "crates/apxinf-cuda-new/native/kernels/custom/gemm.cuh;crates/apxinf-cuda-new/native/kernels/custom/nvfp4_weight_gemv.cu",
       "finish;dequantize_i8_bf16;nvfp4_a16_blackwell_gemv_bf16",
       "Apache-2.0",
       OpRoleKind::GEMM,
       ElemFmt::MXFP8,
       ExecModeKind::host_assisted,
       1, 64, 32, true, true,
       ElemFmt::MXFP8, ElemFmt::BF16, 16, 64, 256, false, false, false, 0.90, false},
      // W8A8 MXFP8 MMA (large M > 64, cublasLt)
      {"laser_mxfp8_epilogue_gemm_sm120",
       "adapted_pattern",
       "https://github.com/infinigence/ApxInf.git",
       "b6f0d9036d7383aa87540570a4cd50ca27c15d4d",
       "crates/apxinf-cuda-new/native/kernels/custom/gemm.cuh;crates/apxinf-cuda-new/native/kernels/custom/nvfp4_weight_gemv.cu",
       "finish;dequantize_i8_bf16;nvfp4_a16_blackwell_gemv_bf16",
       "Apache-2.0",
       OpRoleKind::GEMM,
       ElemFmt::MXFP8,
       ExecModeKind::host_assisted,
       65, 1LL << 24, 32, true, true,
       ElemFmt::MXFP8, ElemFmt::MXFP8, 64, 128, 64, false, true, false, 0.95, true},
      // Skinny W4A16 (NVFP4 weights + BF16 activations, single-kernel m16_mma_w4a16 for 13..64)
      {"laser_nvfp4_epilogue_gemm_sm120",
       "adapted_pattern",
       "https://github.com/LiangSu8899/FlashRT.git",
       "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
       "csrc/kernels/fp4_w4a4_mma_sm120.cu;csrc/conv/motus/motus_bf16_rms_silu_quant_nvfp4_sm120.cu",
       "fp32_to_e2m1;fp32_to_ue4m3_ceil;SM120_16x8x64_TN_VS",
       "Apache-2.0",
       OpRoleKind::GEMM,
       ElemFmt::NVFP4,
       ExecModeKind::host_assisted,
       1, 64, 16, true, true,
       ElemFmt::NVFP4, ElemFmt::BF16, 16, 64, 256, false, false, false, 0.90, false},
      // W4A4 NVFP4 MMA (large M >= 65)
      {"laser_nvfp4_epilogue_gemm_sm120",
       "adapted_pattern",
       "https://github.com/LiangSu8899/FlashRT.git",
       "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
       "csrc/kernels/fp4_w4a4_mma_sm120.cu;csrc/conv/motus/motus_bf16_rms_silu_quant_nvfp4_sm120.cu",
       "fp32_to_e2m1;fp32_to_ue4m3_ceil;SM120_16x8x64_TN_VS",
       "Apache-2.0",
       OpRoleKind::GEMM,
       ElemFmt::NVFP4,
       ExecModeKind::host_assisted,
       65, 1LL << 24, 32, true, true,
       ElemFmt::NVFP4, ElemFmt::NVFP4, 96, 128, 128, false, false, true, 0.96, true},
      {"laser_cutlass_sm120_uncovered_gemm",
       "adapted_pattern",
       "https://github.com/NVIDIA/cutlass.git",
       "da5e086dab31d63815acafdac9a9c5893b1c69e2",
       "cutlass/include/cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp;cutlass/include/cute/arch/mma_sm120.hpp",
       "cutlass::gemm::collective::CollectiveMma;cute::SM120_16x8x32_TN;cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS",
       "BSD-3-Clause",
       OpRoleKind::GEMM,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       1, 1LL << 24, 1, true, true,
       ElemFmt::BF16, ElemFmt::BF16, 64, 128, 32, false, true, false, 0.90, false},
      {"xinfer_smallm_tma_gemm_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/gemm_sm120.py;xinfer/ops/backends/cuda/src/gemm/sm120/tile_mxfp8_sm120.cu",
       "smallm_bf16_sm120;streamk_bf16_sm120;tile_mxfp8_kernel",
       "Apache-2.0",
       OpRoleKind::GEMM,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       1, 16, 16, true, true,
       ElemFmt::BF16, ElemFmt::BF16, 16, 64, 64, true, false, false, 0.86, false},
      // FlashRT curated Skinny W4A16 (NVFP4 weights + BF16 activations, Cluster DSMEM for 1 <= M <= 64)
      {"laser_curated_w4a16_skinny_sm120",
       "adapted_pattern",
       "https://github.com/LiangSu8899/FlashRT.git",
       "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
       "csrc/kernels/w4a16_gemm_sm120.cu;csrc/kernels/w4a16_mrows_edge_sm120.cu;csrc/kernels/fp4_w4a4_mma_cksplit_sm120.cu;csrc/kernels/fp4_w4a4_mma_warpsplit_sm120.cu;csrc/kernels/bf16_matvec_sm120.cu;csrc/gemm/fp4/nvfp4_skinny_common.cuh",
       "w4a16_gemm_sm120_bf16;w4a16_mrows_edge_sm120_bf16;fp4_w4a4_mma_cksplit_bf16out;fp4_w4a4_mma_sm120_warpsplit_bf16out;bf16_matvec_sm120_bf16;mma_nvf4",
       "Apache-2.0",
       OpRoleKind::GEMM,
       ElemFmt::NVFP4,
       ExecModeKind::host_assisted,
       1, 64, 64, true, true,
       ElemFmt::NVFP4, ElemFmt::BF16, 16, 64, 256, true, false, false, 0.94, false},
      // Curated Skinny W8A16 (MXFP8 weights + BF16 activations, Cluster DSMEM for 1 <= M <= 64)
      {"laser_curated_w8a16_skinny_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/src/gemm/sm120/tile_mxfp8_sm120.cu",
       "tile_mxfp8_kernel;launch_curated_w8a16_skinny_sm120",
       "Apache-2.0",
       OpRoleKind::GEMM,
       ElemFmt::MXFP8,
       ExecModeKind::host_assisted,
       1, 64, 32, true, true,
       ElemFmt::MXFP8, ElemFmt::BF16, 16, 64, 256, true, false, false, 0.94, false},
      // Curated Skinny BF16 (Cluster DSMEM Split-K BF16 GEMM, 1 <= M <= 32)
      {"laser_curated_bf16_skinny_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/src/gemm/sm120/smallm_bf16_sm120.cu",
       "smallm_bf16_sm120;smallm_kernel",
       "Apache-2.0",
       OpRoleKind::GEMM,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       1, 32, 128, true, true,
       ElemFmt::BF16, ElemFmt::BF16, 16, 64, 256, true, false, false, 0.94, false},
      // Curated Skinny W8A8 (MXFP8 weights + MXFP8 activations, 1 <= M <= 64)
      {"laser_curated_w8a8_skinny_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/src/gemm/sm120/tile_mxfp8_sm120.cu",
       "tile_mxfp8_kernel",
       "Apache-2.0",
       OpRoleKind::GEMM,
       ElemFmt::MXFP8,
       ExecModeKind::host_assisted,
       1, 64, 64, true, true,
       ElemFmt::MXFP8, ElemFmt::MXFP8, 16, 64, 256, true, false, false, 0.80, true},
      // Curated Stream-K GateUp+GLU BF16 (M >= 65)
      {"laser_tma_streamk_glu_bf16_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/src/gemm/sm120/tma_streamk_glu_bf16_sm120.cu",
       "tma_streamk_glu_bf16_sm120;tma_streamk_glu_kernel",
       "Apache-2.0",
       OpRoleKind::GEMM,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       65, 1LL << 24, 32, true, true,
       ElemFmt::BF16, ElemFmt::BF16, 160, 64, 32, false, true, false, 0.94, false},
      // Curated Tile MXFP8 TMA GEMM (nk_tile256 offline packed, zero workspace)
      {"laser_curated_tile_mxfp8_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/src/gemm/sm120/tile_mxfp8_sm120.cu;xinfer/ops/backends/cuda/src/gemm/sm120/tile_mxfp8_sm120_common.cuh",
       "tile_mxfp8_kernel;residual_kernel",
       "Apache-2.0",
       OpRoleKind::GEMM,
       ElemFmt::MXFP8,
       ExecModeKind::host_assisted,
       16, 1LL << 24, 128, true, true,
       ElemFmt::MXFP8, ElemFmt::MXFP8, 16, 256, 128, false, false, false, 0.95, true},
      // Curated Tile MXFP8 Weight Packer (nk_tile256 init-time helper)
      {"laser_pack_mxfp8_nk_tile256_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/src/gemm/sm120/tile_mxfp8_sm120.cu;xinfer/ops/backends/cuda/src/gemm/sm120/tile_mxfp8_sm120_common.cuh",
       "tile_mxfp8_kernel",
       "Apache-2.0",
       OpRoleKind::Elementwise,
       ElemFmt::MXFP8,
       ExecModeKind::host_assisted,
       0, 0, 128, false, true,
       ElemFmt::MXFP8, ElemFmt::MXFP8, 16, 256, 128, false, false, false, 0.0, false},
      // Curated Tile NVFP4 TMA GEMM (nk_tile128/nk_tile256 offline packed, zero workspace)
      {"laser_curated_tile_nvfp4_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/src/gemm/sm120/tile_nvfp4_sm120.cu;xinfer/ops/backends/cuda/src/gemm/sm120/tile_nvfp4_sm120_common.cuh",
       "tile_nvfp4_128_kernel;tile_nvfp4_256_kernel",
       "Apache-2.0",
       OpRoleKind::GEMM,
       ElemFmt::NVFP4,
       ExecModeKind::host_assisted,
       1, 1LL << 24, 128, true, true,
       ElemFmt::NVFP4, ElemFmt::NVFP4, 16, 128, 128, false, false, false, 0.96, true},
      {"laser_curated_tile_nvfp4_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/src/gemm/sm120/tile_nvfp4_sm120.cu;xinfer/ops/backends/cuda/src/gemm/sm120/tile_nvfp4_sm120_common.cuh",
       "tile_nvfp4_128_kernel;tile_nvfp4_256_kernel",
       "Apache-2.0",
       OpRoleKind::GEMM,
       ElemFmt::NVFP4,
       ExecModeKind::host_assisted,
       1, 1LL << 24, 128, true, true,
       ElemFmt::NVFP4, ElemFmt::NVFP4, 16, 256, 128, false, false, false, 0.96, true},
      // Curated Tile NVFP4 Weight Packer (nk_tile128/nk_tile256 init-time helper)
      {"laser_pack_nvfp4_nk_tile_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/src/gemm/sm120/tile_nvfp4_sm120.cu;xinfer/ops/backends/cuda/src/gemm/sm120/tile_nvfp4_sm120_common.cuh",
       "tile_nvfp4_128_kernel;tile_nvfp4_256_kernel",
       "Apache-2.0",
       OpRoleKind::Elementwise,
       ElemFmt::NVFP4,
       ExecModeKind::host_assisted,
       0, 0, 128, false, true,
       ElemFmt::NVFP4, ElemFmt::NVFP4, 16, 128, 128, false, false, false, 0.0, false},
      // Phase-3 INT8 1x32 Block-Scaled Weight Quantizer (init-time helper)
      {"laser_quantize_int8_b32_sm120",
       "original_laser_vla",
       "laser-vla-local",
       "phase3-sm120",
       "csrc/kernels/cutlass_sm120_uncovered.cu",
       "laser_quantize_int8_b32_sm120",
       "Apache-2.0",
       OpRoleKind::Elementwise,
       ElemFmt::INT8,
       ExecModeKind::host_assisted,
       0, 0, 32, false, true,
       ElemFmt::BF16, ElemFmt::INT8, 1, 32, 32, false, false, false, 0.0, false},
      // CUTLASS SM120a NVFP4 GEMM + Bias + GELU + FP4 Quant Out (M >= 65)
      {"laser_cutlass_nvfp4_gelu_fp4out_sm120",
       "adapted_pattern",
       "https://github.com/LiangSu8899/FlashRT.git",
       "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
       "csrc/gemm/fp4/cutlass_nvfp4_gemm_bias_gelu_fp4out_sm120.cu",
       "fp4_w4a16_gemm_bias_gelu_fp4out_sm120",
       "Apache-2.0",
       OpRoleKind::GEMM,
       ElemFmt::NVFP4,
       ExecModeKind::host_assisted,
       65, 1LL << 24, 32, true, true,
       ElemFmt::NVFP4, ElemFmt::NVFP4, 128, 128, 256, false, false, false, 0.96, true},
      // FlashRT Cooperative Action Decoder Megakernel (M <= 16 iterative loops)
      {"laser_coop_action_decoder_sm120",
       "adapted_pattern",
       "https://github.com/LiangSu8899/FlashRT.git",
       "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
       "csrc/kernels/nvfp4_skinny_common.cuh",
       "mega_kernel;ldg_pre8;ld32_poll",
       "Apache-2.0",
       OpRoleKind::Integrators,
       ElemFmt::NVFP4,
       ExecModeKind::megakernel,
       1, 16, 64, true, true,
       ElemFmt::NVFP4, ElemFmt::NVFP4, 16, 64, 128, true, false, false, 0.95, false},
      // Curated Mid-M GEMM (65 <= M <= 256, non-TMA fallback ranked below cublasLt)
      {"laser_curated_midm_gemm_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/src/gemm/sm120/streamk_bf16_sm120.cu",
       "gemm_streamk_bf16_sm120",
       "Apache-2.0",
       OpRoleKind::GEMM,
       ElemFmt::NVFP4,
       ExecModeKind::host_assisted,
       65, 256, 64, false, true,
       ElemFmt::NVFP4, ElemFmt::NVFP4, 64, 128, 64, false, true, false, 0.80, true},
      {"laser_curated_midm_gemm_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/src/gemm/sm120/streamk_bf16_sm120.cu",
       "gemm_streamk_bf16_sm120",
       "Apache-2.0",
       OpRoleKind::GEMM,
       ElemFmt::MXFP8,
       ExecModeKind::host_assisted,
       65, 256, 64, false, true,
       ElemFmt::MXFP8, ElemFmt::MXFP8, 64, 128, 64, false, true, false, 0.78, true},
      // Curated Large-M GEMM (M > 256, ranked below cublasLt)
      {"laser_curated_largem_gemm_sm120",
       "adapted_pattern",
       "https://github.com/LiangSu8899/FlashRT.git",
       "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
       "csrc/kernels/fp4_w4a4_mma_cksplit_sm120.cu;csrc/kernels/fp4_w4a4_mma_warpsplit_sm120.cu",
       "fp4_w4a4_mma_cksplit_bf16out;fp4_w4a4_mma_sm120_warpsplit_bf16out",
       "Apache-2.0",
       OpRoleKind::GEMM,
       ElemFmt::NVFP4,
       ExecModeKind::host_assisted,
       257, 1LL << 24, 64, false, true,
       ElemFmt::NVFP4, ElemFmt::NVFP4, 96, 128, 128, false, false, true, 0.82, true},
      {"laser_curated_largem_gemm_sm120",
       "adapted_pattern",
       "https://github.com/LiangSu8899/FlashRT.git",
       "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
       "csrc/kernels/fp4_w4a4_mma_cksplit_sm120.cu;csrc/kernels/fp4_w4a4_mma_warpsplit_sm120.cu",
       "fp4_w4a4_mma_cksplit_bf16out;fp4_w4a4_mma_sm120_warpsplit_bf16out",
       "Apache-2.0",
       OpRoleKind::GEMM,
       ElemFmt::MXFP8,
       ExecModeKind::host_assisted,
       257, 1LL << 24, 64, false, true,
       ElemFmt::MXFP8, ElemFmt::MXFP8, 128, 128, 64, false, false, false, 0.78, true},
      // Curated Split-KV Attention (short Q <= 64, 82-SM wave-balanced)
      {"laser_curated_splitkv_attn_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/src/attention/attention_kvcache_splitkv.cu;xinfer/ops/backends/cuda/src/attention/attention_kvcache_splitkv.cuh;xinfer/ops/backends/cuda/src/gated_delta_rule/gated_delta_rule_prefill_chunk32.cu;xinfer/ops/backends/cuda/src/gated_delta_rule/chunk32_kernels.cuh",
       "launch_attention_kvcache_splitkv;splitkv_partial_kernel;splitkv_finalize_kernel;LaunchChunk32;prep_kernel;state_kernel;out_kernel",
       "Apache-2.0",
       OpRoleKind::Attention,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       1, 64, 8, true, true,
       ElemFmt::BF16, ElemFmt::BF16, 64, 64, 128, true, false, false, 0.88, false},
      // Curated Prefill / ViT Attention (Q > 64)
      {"laser_curated_prefill_attn_sm120",
       "adapted_pattern",
       "https://github.com/LiangSu8899/FlashRT.git",
       "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
       "csrc/attention/fmha_fp8_causal_gqa_sm120.cu",
       "fmha_fp8_kernel",
       "Apache-2.0",
       OpRoleKind::Attention,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       65, 65536, 8, false, true,
       ElemFmt::BF16, ElemFmt::BF16, 128, 64, 72, false, false, false, 0.93, false},
      // Curated Chunk-32 WY Tensor-Core GDN
      {"laser_curated_gdn_chunk32_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/src/gated_delta_rule/gated_delta_rule_prefill_chunk32.cu;xinfer/ops/backends/cuda/src/gated_delta_rule/chunk32_kernels.cuh",
       "LaunchChunk32;prep_kernel;state_kernel;out_kernel",
       "Apache-2.0",
       OpRoleKind::LinearRecurrence,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       64, 65536, 1, false, true,
       ElemFmt::BF16, ElemFmt::BF16, 32, 128, 128, false, false, false, 0.90, false},
      // Curated Causal Conv1d
      {"laser_curated_causal_conv1d_sm120",
       "adapted_pattern",
       "https://github.com/LiangSu8899/FlashRT.git",
       "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
       "csrc/kernels/causal_conv1d_rows_edge.cu",
       "causal_conv1d_fwd_kernel",
       "Apache-2.0",
       OpRoleKind::ImagePack,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       1, 65536, 1, true, true,
       ElemFmt::BF16, ElemFmt::BF16, 1, 256, 4, false, false, false, 0.85, false},
      // Curated GeGLU Epilogue Quant
      {"laser_curated_geglu_quant_sm120",
       "adapted_pattern",
       "https://github.com/LiangSu8899/FlashRT.git",
       "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
       "csrc/kernels/silu_mul_to_nvfp4_swizzled.cu;csrc/quantize/gelu_mul_quant_nvfp4_swizzled.cu;csrc/kernels/fp4_swiglu_compact_sm120.cu;csrc/kernels/ada_norm_periodic_style.cu;csrc/gemm/fp4/nvfp4_skinny_common.cuh",
       "silu_mul_to_nvfp4_swizzled_kernel;gelu_mul_quant_nvfp4_kernel;swiglu_even_col_compact_v2_kernel;ada_rms_norm_style_kernel;e2m1x4",
       "Apache-2.0",
       OpRoleKind::Elementwise,
       ElemFmt::NVFP4,
       ExecModeKind::host_assisted,
       1, 1LL << 24, 16, true, true,
       ElemFmt::BF16, ElemFmt::NVFP4, 1, 2048, 16, false, false, false, 0.90, false},
      // Curated SwiGLU Epilogue Quant
      {"laser_curated_swiglu_quant_sm120",
       "adapted_pattern",
       "https://github.com/LiangSu8899/FlashRT.git",
       "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
       "csrc/kernels/silu_mul_to_nvfp4_swizzled.cu;csrc/kernels/fp4_swiglu_compact_sm120.cu",
       "silu_mul_to_nvfp4_swizzled_kernel;swiglu_even_col_compact_v2_kernel;launch_curated_swiglu_quant_sm120",
       "Apache-2.0",
       OpRoleKind::Elementwise,
       ElemFmt::NVFP4,
       ExecModeKind::host_assisted,
       1, 1LL << 24, 16, true, true,
       ElemFmt::BF16, ElemFmt::NVFP4, 1, 2048, 16, false, false, false, 0.90, false},
      // Curated Residual Norm + Quant (RMS / 1+W / LayerNorm / AdaNorm)
      {"laser_curated_res_norm_quant_sm120",
       "adapted_pattern",
       "https://github.com/LiangSu8899/FlashRT.git",
       "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
       "csrc/kernels/ada_norm_periodic_style.cu",
       "ada_rms_norm_style_kernel;launch_curated_res_norm_quant_sm120",
       "Apache-2.0",
       OpRoleKind::Norm,
       ElemFmt::MXFP8,
       ExecModeKind::host_assisted,
       1, 1LL << 24, 16, true, true,
       ElemFmt::BF16, ElemFmt::MXFP8, 1, 256, 16, false, false, false, 0.90, false},
      // Curated Euler Step Integrator
      {"laser_curated_euler_step_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/src/denoise_output/denoise_output_euler_kernel.cu",
       "denoise_output::Launch;tail_kernel",
       "Apache-2.0",
       OpRoleKind::Integrators,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       1, 65536, 8, true, true,
       ElemFmt::BF16, ElemFmt::BF16, 8, 8, 1024, false, false, false, 0.88, false},
      {"laser_pair_norm_sm120", "original_laser_vla", "laser-vla-local",
       "compensated-bf16-v1", "csrc/kernels/compensated_sm120.cu",
       "laser_pair_norm_sm120", "Apache-2.0", OpRoleKind::Norm,
       ElemFmt::BF16, ExecModeKind::host_assisted,
       1, 1LL << 30, 1, false, true,
       ElemFmt::BF16, ElemFmt::BF16, 64, 128, 64, false, false, false,
       0.70, false, KernelABI::PairNorm},
      {"laser_pair_gemm_sm120", "original_laser_vla", "laser-vla-local",
       "compensated-bf16-v1", "csrc/kernels/compensated_sm120.cu",
       "laser_pair_gemm_sm120", "Apache-2.0", OpRoleKind::GEMM,
       ElemFmt::BF16, ExecModeKind::host_assisted,
       1, 1LL << 30, 4, false, false,
       ElemFmt::BF16, ElemFmt::BF16, 64, 128, 64, false, false, false,
       0.70, false, KernelABI::PairGemm},
      {"laser_pair_gelu_sm120", "original_laser_vla", "laser-vla-local",
       "compensated-bf16-v1", "csrc/kernels/compensated_sm120.cu",
       "laser_pair_gelu_sm120", "Apache-2.0", OpRoleKind::Elementwise,
       ElemFmt::BF16, ExecModeKind::host_assisted,
       1, 1LL << 30, 1, false, true,
       ElemFmt::BF16, ElemFmt::BF16, 64, 128, 64, false, false, false,
       0.70, false, KernelABI::PairGelu},
      {"laser_pair_rope_sm120", "original_laser_vla", "laser-vla-local",
       "compensated-bf16-v1", "csrc/kernels/compensated_sm120.cu",
       "laser_pair_rope_sm120", "Apache-2.0", OpRoleKind::Elementwise,
       ElemFmt::BF16, ExecModeKind::host_assisted,
       1, 1LL << 30, 16, false, true,
       ElemFmt::BF16, ElemFmt::BF16, 64, 128, 64, false, false, false,
       0.70, false, KernelABI::PairRope},
      {"laser_pair_attention_sm120", "original_laser_vla", "laser-vla-local",
       "compensated-bf16-v1", "csrc/kernels/compensated_sm120.cu",
       "laser_pair_attention_sm120", "Apache-2.0", OpRoleKind::Attention,
       ElemFmt::BF16, ExecModeKind::host_assisted,
       1, 1LL << 30, 16, false, true,
       ElemFmt::BF16, ElemFmt::BF16, 16, 64, 16, false, false, false,
       0.70, false, KernelABI::PairAttention},
      // Tier-2 Patch Conv2D/3D SM120
      {"laser_patch_conv_sm120",
       "original_laser_vla",
       "laser-vla-local",
       "phase2-sm120",
       "csrc/kernels/generic_sm120_ops.cu",
       "laser_patch_conv_sm120",
       "Apache-2.0",
       OpRoleKind::ImagePack,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       1, 65536, 1, true, true,
       ElemFmt::BF16, ElemFmt::BF16, 16, 64, 64, false, false, false, 0.85, false},
      // Tier-2 Gather/Embed SM120
      {"laser_gather_embed_sm120",
       "original_laser_vla",
       "laser-vla-local",
       "phase2-sm120",
       "csrc/kernels/generic_sm120_ops.cu",
       "laser_gather_embed_sm120",
       "Apache-2.0",
       OpRoleKind::Elementwise,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       1, 1LL << 24, 1, true, true,
       ElemFmt::BF16, ElemFmt::BF16, 1, 256, 8, false, false, false, 0.85, false},
      // Tier-2 ND Transpose SM120
      {"laser_transpose_nd_sm120",
       "original_laser_vla",
       "laser-vla-local",
       "phase2-sm120",
       "csrc/kernels/generic_sm120_ops.cu",
       "laser_transpose_nd_sm120",
       "Apache-2.0",
       OpRoleKind::Elementwise,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       1, 1LL << 24, 1, true, true,
       ElemFmt::BF16, ElemFmt::BF16, 1, 256, 8, false, false, false, 0.85, false},
      // Tier-2 Slice/Insert/Pad SM120
      {"laser_slice_insert_pad_sm120",
       "original_laser_vla",
       "laser-vla-local",
       "phase2-sm120",
       "csrc/kernels/generic_sm120_ops.cu",
       "laser_slice_insert_pad_sm120",
       "Apache-2.0",
       OpRoleKind::Elementwise,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       1, 1LL << 24, 1, true, true,
       ElemFmt::BF16, ElemFmt::BF16, 1, 256, 8, false, false, false, 0.85, false},
      // Tier-2 Generic Elementwise SM120
      {"laser_elem_generic_sm120",
       "original_laser_vla",
       "laser-vla-local",
       "phase2-sm120",
       "csrc/kernels/generic_sm120_ops.cu",
       "laser_elem_generic_sm120",
       "Apache-2.0",
       OpRoleKind::Elementwise,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       1, 1LL << 24, 1, true, true,
       ElemFmt::BF16, ElemFmt::BF16, 1, 256, 8, false, false, false, 0.85, false},
      // Tier-2 Generic Reduction SM120
      {"laser_reduce_generic_sm120",
       "original_laser_vla",
       "laser-vla-local",
       "phase2-sm120",
       "csrc/kernels/generic_sm120_ops.cu",
       "laser_reduce_generic_sm120",
       "Apache-2.0",
       OpRoleKind::Norm,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       1, 1LL << 24, 1, true, true,
       ElemFmt::BF16, ElemFmt::BF16, 1, 256, 8, false, false, false, 0.85, false},
      {"cublaslt_bf16_tc",
       "vendor_library",
       "https://developer.nvidia.com/cublas",
       "cuda-13.3",
       "cublasLt.h",
       "cublasLtMatmul",
       "NVIDIA-EULA",
       OpRoleKind::GEMM,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       17,
       1LL << 24,
       4,
       true,
       false,
       ElemFmt::BF16, ElemFmt::BF16, 64, 128, 32, false, true, false, 0.92, false},
      {"laser_gated_deltanet_rec_sm120",
       "adapted_pattern",
       "https://github.com/fla-org/flash-linear-attention.git",
       "07ca1e49ef6ca76a7f0dbc8d5ad040ab59434c38",
       "fla/ops/gated_delta_rule/fused_recurrent.py;fla/ops/gated_delta_rule/chunk.py",
       "fused_recurrent_gated_delta_rule;fused_recurrent_gated_delta_rule_fwd_kernel;chunk_gated_delta_rule",
       "MIT",
       OpRoleKind::LinearRecurrence,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       1, 63, 1, false, true,
       ElemFmt::BF16, ElemFmt::BF16, 1, 128, 128, false, false, false, 0.65, false},
      {"laser_action_megakernel_pdl_sm120",
       "original_laser_vla",
       "laser-vla-local",
       "phase2-sm120",
       "csrc/kernels/action_megakernel_pdl.cu",
       "laser_action_megakernel_pdl_sm120",
       "Apache-2.0",
       OpRoleKind::Integrators,
       ElemFmt::BF16,
       ExecModeKind::megakernel,
       1,
       128,
       1,
       true,
       true},
      {"laser_action_loop_sm120",
       "original_laser_vla",
       "laser-vla-local",
       "phase2-sm120",
       "csrc/kernels/action_megakernel_pdl.cu",
       "launch_laser_action_loop_sm120;action_loop_persistent_kernel",
       "Apache-2.0",
       OpRoleKind::Integrators,
       ElemFmt::BF16,
       ExecModeKind::megakernel,
       1,
       64,
       1,
       true,
       true},
      {"flashrt_pdl_fused_step_sm120",
       "adapted_pattern",
       "https://github.com/LiangSu8899/FlashRT.git",
       "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
       "csrc/kernels/pdl_launch.cuh;csrc/kernels/megakernel/action_ffn_megakernel_v6t_sm120.cu",
       "flash_rt::pdl::launch;pdl_trigger;pdl_wait;action_ffn_v6t",
       "Apache-2.0",
       OpRoleKind::Integrators,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       1,
       128,
       1,
       true,
       true},
      {"laser_uint8_image_pack_sm120",
       "original_laser_vla",
       "laser-vla-local",
       "phase2-sm120",
       "csrc/kernels/uint8_image_pack.cu",
       "laser_uint8_image_pack_sm120",
       "Apache-2.0",
       OpRoleKind::ImagePack,
       ElemFmt::BF16,
       ExecModeKind::device_only,
       1,
       65536,
       1,
       false,
       false},
      {"laser_fused_residual_rmsnorm_quant_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/src/norm/rmsnorm_quant_mxfp8_vec16.cuh",
       "rmsnorm_quant_mxfp8_vec16_kernel",
       "Apache-2.0",
       OpRoleKind::Norm,
       ElemFmt::MXFP8,
       ExecModeKind::host_assisted,
       1,
       1LL << 24,
       1,
       true,
       true},
      {"laser_fused_layernorm_quant_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/src/norm/layernorm_rowreg_bf16.cuh",
       "layernorm_rowreg_bf16_kernel",
       "Apache-2.0",
       OpRoleKind::Norm,
       ElemFmt::MXFP8,
       ExecModeKind::host_assisted,
       1,
       1LL << 24,
       1,
       true,
       true},
      {"laser_fused_silu_mul_quant_sm120",
       "adapted_pattern",
       "https://github.com/LiangSu8899/FlashRT.git",
       "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
       "csrc/kernels/quantize.cu;csrc/kernels/nvfp4_convert.cuh",
       "float_to_ue4m3_ceil;float2_to_fp4_e2m1x2_exact",
       "Apache-2.0",
       OpRoleKind::Elementwise,
       ElemFmt::MXFP8,
       ExecModeKind::host_assisted,
       1,
       1LL << 24,
       1,
       true,
       true},
      {"laser_fused_gelu_quant_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/src/norm/bf16_vector.cuh;xinfer/ops/backends/cuda/src/quant/mxfp8_format_core.cuh",
       "unpack_bf16x8;pack_bf16x2;scale_offset",
       "Apache-2.0",
       OpRoleKind::Elementwise,
       ElemFmt::MXFP8,
       ExecModeKind::host_assisted,
       1,
       1LL << 24,
       1,
       true,
       true},
      {"laser_fused_act_quant_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/src/norm/bf16_vector.cuh;xinfer/ops/backends/cuda/src/quant/mxfp8_format_core.cuh",
       "unpack_bf16x8;pack_bf16x2;scale_offset",
       "Apache-2.0",
       OpRoleKind::Elementwise,
       ElemFmt::MXFP8,
       ExecModeKind::host_assisted,
       1,
       1LL << 24,
       1,
       true,
       true},
      {"laser_fused_norm_ada_quant_sm120",
       "adapted_pattern",
       "https://github.com/X-Square-Robot/xinfer.git",
       "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
       "xinfer/ops/backends/cuda/src/norm/layernorm_rowreg_bf16.cuh",
       "layernorm_rowreg_bf16_kernel",
       "Apache-2.0",
       OpRoleKind::Norm,
       ElemFmt::MXFP8,
       ExecModeKind::host_assisted,
       1,
       1LL << 24,
       1,
       true,
       true},
      {"laser_fused_qkv_rope_split_sm120",
       "adapted_pattern",
       "https://github.com/LiangSu8899/FlashRT.git",
       "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
       "csrc/kernels/qk_norm_rope_rotate_half_bf16.cu",
       "qk_norm_rope_rotate_half_bf16_kernel",
       "Apache-2.0",
       OpRoleKind::Elementwise,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       1,
       1LL << 24,
       2,
       false,
       true},
      {"iree_stock_linalg_sm120",
       "iree_stock",
       "https://github.com/iree-org/iree.git",
       "28336c8bc0d7a3f0136eaf2afacf04693f84ca13",
       "iree/compiler/Dialect/HAL",
       "linalg_matmul_sm120",
       "Apache-2.0",
       OpRoleKind::GEMM,
       ElemFmt::BF16,
       ExecModeKind::host_assisted,
       1,
       1LL << 24,
       4,
       false,
       false},
  };
}

HAL::KernelCandidateAttr CandidateResult::toAttr(MLIRContext *ctx) const {
  auto qd = VLA::QuantDomainAttr::get(ctx, fmt, block_size, scale_fmt,
                                      sf_layout, epilogue);
  auto latAttr = FloatAttr::get(Builder(ctx).getF64Type(), est_latency_us);
  return HAL::KernelCandidateAttr::get(
      ctx, provenance.kernel_id, provenance.kernel_id, qd, epilogue,
      provenance.exec_mode, latAttr, est_bw_bytes, est_vram_bytes,
      w_set_bytes);
}

HAL::KernelProvenanceAttr
CandidateResult::toProvenanceAttr(MLIRContext *ctx) const {
  return HAL::KernelProvenanceAttr::get(
      ctx, provenance.kernel_id, provenance.origin_kind, provenance.source_repo,
      provenance.commit_or_version, provenance.source_file,
      provenance.original_symbol, provenance.license);
}

llvm::SmallVector<CandidateResult, 3>
KernelProvenanceRegistry::selectParetoCandidates(
    const BlackwellCostModel &costModel, OpRoleKind role, int64_t M, int64_t N,
    int64_t K, int64_t batch, ElemFmt targetFmt, EpilogueKind epilogue,
    bool enablePdl, int64_t mxfp8MinM, size_t maxKeep,
    int64_t totalConstantBytes, int64_t auxOpCount, int64_t auxTensorBytes,
    int64_t seqSteps, int64_t kvHeads, bool includeDominated,
    KernelABI abi, CandidateContract contract) const {
  (void)mxfp8MinM;  // legacy precision policy, never an ISA predicate
  llvm::SmallVector<CandidateResult, 8> legal;
  int64_t effM = M * std::max<int64_t>(1, batch);

  for (const auto &entry : entries_) {
    // Native SM120 dispatch only (iree_stock_linalg_sm120 is disallowed on
    // the Laser-VLA path). For generic/unrecognized subgraphs, allow BF16
    // native SM120 elementwise/norm/gemm primitives without stock fallback.
    if (entry.kernel_id == "iree_stock_linalg_sm120") {
      continue;
    }
    // These contracts take a pair of independently bound BF16 tensors.
    // A single activation buffer cannot satisfy that ABI.
    if (entry.abi != abi) continue;
    if (entry.supported_role != role) {
      continue;
    }
    if (K % entry.k_align != 0 || M <= 0 || N <= 0 || K <= 0 || batch <= 0)
      continue;
    const StringRef id = entry.kernel_id;
    const bool packedMx = id == "laser_curated_tile_mxfp8_sm120";
    const bool packedNv = id == "laser_curated_tile_nvfp4_sm120";
    ElemFmt candFmt = entry.preferred_fmt;
    if (role == OpRoleKind::GEMM && abi == KernelABI::Standard) {
      // A target precision is a numerical constraint, not a license to time
      // a higher precision under a lower precision label. Enumerate both
      // weight-only and native block-scaled paths when the contract allows.
      if (id == "laser_curated_w8a16_skinny_sm120" && targetFmt == ElemFmt::INT8)
        candFmt = ElemFmt::INT8;
      if (candFmt != targetFmt) continue;
      if (contract.weight_only && entry.act_fmt != ElemFmt::BF16) continue;
      if (contract.prequantized && entry.act_fmt == ElemFmt::BF16) continue;
      if ((packedMx || packedNv) && !contract.can_pack) continue;
      if (packedMx && (N % 256 || K % 128 ||
                       (epilogue != EpilogueKind::NONE && epilogue != EpilogueKind::RESIDUAL_ADD)))
        continue;
      if (packedNv && ((contract.has_residual && entry.tile_n != 128) || N % entry.tile_n || K % 128 ||
                       (epilogue != EpilogueKind::NONE && epilogue != EpilogueKind::RESIDUAL_ADD &&
                        !(epilogue == EpilogueKind::GELU && entry.tile_n == 256)))) continue;
      // Special signatures have additional bindings, output dimensions or
      // layout requirements that a plain projection does not supply.
      if (id == "laser_tma_streamk_glu_bf16_sm120" ||
          id == "laser_cutlass_nvfp4_gelu_fp4out_sm120") continue;
      // These legacy aliases call the same implementation as the canonical
      // entry and therefore do not constitute independent alternatives.
      if (id == "xinfer_smallm_tma_gemm_sm120" || id == "laser_curated_largem_gemm_sm120") continue;
      if ((id == "laser_mxfp8_epilogue_gemm_sm120" ||
           id == "laser_nvfp4_epilogue_gemm_sm120") && entry.act_fmt == ElemFmt::BF16) continue;
      if (id == "laser_curated_midm_gemm_sm120" &&
          (epilogue != EpilogueKind::NONE || N % 64 || K % 64)) continue;
      if (id == "laser_curated_bf16_skinny_sm120" &&
          (effM > 64 || N % 32 || K % 128 ||
           (epilogue != EpilogueKind::NONE && epilogue != EpilogueKind::RESIDUAL_ADD))) continue;
      if (id == "laser_curated_w8a8_skinny_sm120" &&
          (effM > 64 || N % 32 || K % 64 || epilogue == EpilogueKind::RMSNORM)) continue;
      if (id == "laser_curated_w8a16_skinny_sm120" &&
          (N % 32 || K % 64 || epilogue == EpilogueKind::RMSNORM)) continue;
      if (id == "laser_curated_w4a16_skinny_sm120" &&
          (N % 32 || K % 128 || epilogue == EpilogueKind::RMSNORM)) continue;
      if (id == "cublaslt_bf16_tc" && (K % 4 || epilogue == EpilogueKind::RMSNORM)) continue;
      if (id == "laser_mxfp8_epilogue_gemm_sm120" && (K % 32 || N % 16)) continue;
      if (id == "laser_nvfp4_epilogue_gemm_sm120" && (K % 32 || N % 16)) continue;
    } else if (abi == KernelABI::Standard) {
      if (entry.min_m == 0 && entry.max_m == 0) continue; // initialization-only packer
      if (candFmt == ElemFmt::MXFP8 &&
          (targetFmt == ElemFmt::BF16 || targetFmt == ElemFmt::INT8)) continue;
      if (candFmt == ElemFmt::NVFP4 && targetFmt != ElemFmt::NVFP4) continue;
      if (candFmt == ElemFmt::INT8 && targetFmt != ElemFmt::INT8) continue;
    }

    OpCostInput in;
    in.kernel_id = entry.kernel_id;
    in.role = role;
    in.M = M;
    in.N = N;
    in.K = K;
    in.batch = batch;
    in.fmt = candFmt;
    in.has_split_fmt = (role == OpRoleKind::GEMM);
    in.weight_fmt = (candFmt == ElemFmt::INT8) ? ElemFmt::INT8 : entry.weight_fmt;
    in.act_fmt = entry.act_fmt;
    in.tile_m = entry.tile_m;
    in.tile_n = entry.tile_n;
    in.tile_k = entry.tile_k;
    if (packedMx || packedNv) {
      // The MXFP8 NK256 format is consumed by two independent 128-column
      // CTAs for plain/residual output. Tile size and storage layout differ.
      in.tile_n = packedMx ? 128 : entry.tile_n;
      in.tile_m = 16 * laser::sm120::BlackwellTileModel::rows16(
          effM, N / in.tile_n, in.tile_n, in.tile_n == 256 ? 8 : 10,
          costModel.gpu().sm_count, packedMx ? 8 : 4);
    }
    in.is_split_k = entry.is_split_k;
    if (id == "cublaslt_bf16_tc" || id == "laser_mxfp8_epilogue_gemm_sm120" ||
        id == "laser_nvfp4_epilogue_gemm_sm120") {
      // The library can repartition the problem along K for a sparse grid.
      in.tile_m = std::min<int64_t>(entry.tile_m, llvm::alignTo(effM, 16));
      in.tile_n = std::min<int64_t>(entry.tile_n, llvm::alignTo(N, 16));
    }
    in.has_bias = contract.has_bias;
    in.has_residual = contract.has_residual;
    in.causal = contract.causal;
    in.is_stream_k = entry.is_stream_k;
    in.is_warp_split = entry.is_warp_split;
    in.tc_efficiency = entry.tc_efficiency;
    in.needs_act_quant = entry.needs_act_quant && !contract.prequantized;
    in.epilogue = entry.supports_epilogue ? epilogue : EpilogueKind::NONE;
    in.exec_mode = entry.exec_mode;
    in.enable_pdl = enablePdl && entry.supports_pdl;
    in.is_linear_recurrence = (role == OpRoleKind::LinearRecurrence);
    in.total_constant_bytes = totalConstantBytes;
    in.aux_op_count = auxOpCount;
    in.aux_tensor_bytes = auxTensorBytes;
    in.seq_steps = seqSteps;
    in.kv_heads = kvHeads;

    OpCostEstimate est = costModel.estimateOp(in);

    CandidateResult res;
    res.provenance = entry;
    res.provenance.tile_m = in.tile_m;
    res.fmt = candFmt;
    res.act_fmt = entry.act_fmt;
    res.needs_act_quant = entry.needs_act_quant;
    if (candFmt == ElemFmt::MXFP8) {
      res.block_size = 32;
      res.scale_fmt = ScaleFmt::E8M0;
      res.sf_layout = ScaleLayout::SWIZZLED_128X4;
    } else if (candFmt == ElemFmt::NVFP4) {
      res.block_size = 16;
      res.scale_fmt = ScaleFmt::E4M3;
      res.sf_layout = ScaleLayout::SWIZZLED_128X4;
    }
    res.epilogue = in.epilogue;
    res.est_latency_us = est.latency_us;
    res.est_bw_bytes = est.effective_bytes;
    res.w_set_bytes = est.effective_bytes;
    // Linear weights are shared over the flattened batch. Account for the
    // actual BF16 result and a separately materialized activation only once.
    double bytes = static_cast<double>(batch) * M * N * 2.0 +
                   static_cast<double>(K) * N * costModel.gpu().bytesPerElem(candFmt);
    if (in.needs_act_quant)
      bytes += static_cast<double>(batch) * M * K * costModel.gpu().bytesPerElem(in.act_fmt);
    res.est_vram_bytes = static_cast<int64_t>(std::ceil(bytes));
    legal.push_back(std::move(res));
  }

  // Sort by latency ascending, then VRAM ascending.
  std::sort(legal.begin(), legal.end(),
            [](const CandidateResult &a, const CandidateResult &b) {
              if (a.est_latency_us != b.est_latency_us) {
                return a.est_latency_us < b.est_latency_us;
              }
              if (a.est_vram_bytes != b.est_vram_bytes) return a.est_vram_bytes < b.est_vram_bytes;
              return a.provenance.kernel_id < b.provenance.kernel_id;
            });

  if (includeDominated) return {legal.begin(), legal.end()};

  // 2D Pareto frontier pruning on (est_vram_bytes, est_latency_us) <= maxKeep.
  llvm::SmallVector<CandidateResult, 3> pareto;
  int64_t bestVramSeen = INT64_MAX;
  for (const auto &cand : legal) {
    if (cand.est_vram_bytes < bestVramSeen || pareto.empty()) {
      pareto.push_back(cand);
      bestVramSeen = std::min(bestVramSeen, cand.est_vram_bytes);
      if (pareto.size() >= maxKeep) {
        break;
      }
    }
  }
  return pareto;
}

} // namespace mlir::iree_compiler::IREE::LaserVLA
