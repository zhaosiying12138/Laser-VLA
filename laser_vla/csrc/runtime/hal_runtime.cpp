#include "laser_compensated.h"
#include "laser_curated_sm120.h"
#include "laser_fused_ops.h"
#include "laser_generic_ops.h"
#include "laser_runtime.h"
#include "laser_sm120_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace laser_hal {

namespace {

std::mutex& hit_mu() {
  static std::mutex m;
  return m;
}

std::unordered_map<std::string, uint64_t>& hit_map() {
  static std::unordered_map<std::string, uint64_t> m;
  return m;
}

inline void record_kernel_hit(const char* effective_id) {
  if (!effective_id || !effective_id[0]) return;
  std::lock_guard<std::mutex> lock(hit_mu());
  hit_map()[effective_id] += 1;
}

inline void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

}  // namespace

HalRuntime::HalRuntime(int device_id) : device_id_(device_id) {
  check_cuda(cudaSetDevice(device_id_), "cudaSetDevice");
  for (int i = 0; i < HAL_NUM_CHANNELS; ++i) {
    check_cuda(cudaStreamCreateWithFlags(&streams_[i], cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
  }
  // Pre-allocate common event slots 0..63 so steady-state never allocates events
  for (int id = 0; id < 64; ++id) {
    cudaEvent_t ev = nullptr;
    check_cuda(cudaEventCreate(&ev), "cudaEventCreate");
    events_[id] = ev;
  }
  init_cublaslt_workspace(device_id_);
  init_gdn_scratch_workspace(device_id_);
  init_flash_splitkv_scratch(device_id_);
  init_action_megakernel_scratch(device_id_);
  init_generic_sm120_workspaces(device_id_);
  init_curated_sm120_workspaces(device_id_);
}

HalRuntime::~HalRuntime() {
  cudaSetDevice(device_id_);
  for (auto& kv : events_) {
    if (kv.second != nullptr) {
      cudaEventDestroy(kv.second);
    }
  }
  events_.clear();
  for (int i = 0; i < HAL_NUM_CHANNELS; ++i) {
    if (streams_[i] != nullptr) {
      cudaStreamDestroy(streams_[i]);
      streams_[i] = nullptr;
    }
  }
}

void HalRuntime::ensure_event(int event_id) {
  if (events_.find(event_id) == events_.end()) {
    cudaEvent_t ev = nullptr;
    check_cuda(cudaEventCreate(&ev), "cudaEventCreate");
    events_[event_id] = ev;
  }
}

uintptr_t HalRuntime::stream_handle(int channel) const {
  if (channel < 0 || channel >= HAL_NUM_CHANNELS) {
    throw std::out_of_range("Invalid HAL channel index");
  }
  return reinterpret_cast<uintptr_t>(streams_[channel]);
}

cudaStream_t HalRuntime::cuda_stream(int channel) const {
  if (channel < 0 || channel >= HAL_NUM_CHANNELS) {
    throw std::out_of_range("Invalid HAL channel index");
  }
  return streams_[channel];
}

void HalRuntime::record_event(int channel, int event_id) {
  if (channel < 0 || channel >= HAL_NUM_CHANNELS) {
    throw std::out_of_range("Invalid HAL channel index");
  }
  std::lock_guard<std::mutex> lock(mu_);
  ensure_event(event_id);
  check_cuda(cudaEventRecord(events_[event_id], streams_[channel]), "cudaEventRecord");
  event_channels_[event_id] = channel;
}

void HalRuntime::wait_event(int wait_channel, int event_id) {
  if (wait_channel < 0 || wait_channel >= HAL_NUM_CHANNELS) {
    throw std::out_of_range("Invalid HAL wait_channel index");
  }
  std::lock_guard<std::mutex> lock(mu_);
  auto it = events_.find(event_id);
  if (it == events_.end()) {
    throw std::invalid_argument("Unknown event_id in wait_event");
  }
  check_cuda(cudaStreamWaitEvent(streams_[wait_channel], it->second, 0), "cudaStreamWaitEvent");
}

void HalRuntime::sync_channel(int channel) {
  if (channel < 0 || channel >= HAL_NUM_CHANNELS) {
    throw std::out_of_range("Invalid HAL channel index");
  }
  check_cuda(cudaStreamSynchronize(streams_[channel]), "cudaStreamSynchronize");
}

void HalRuntime::sync_all() {
  for (int i = 0; i < HAL_NUM_CHANNELS; ++i) {
    check_cuda(cudaStreamSynchronize(streams_[i]), "cudaStreamSynchronize");
  }
}

void HalRuntime::prefetch_l2_async(uintptr_t dev_ptr, size_t bytes, int channel) {
  if (dev_ptr == 0 || bytes == 0) return;
  cudaStream_t st = cuda_stream(channel);
  const void* ptr = reinterpret_cast<const void*>(dev_ptr);

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const cudaError_t cap_err = cudaStreamIsCapturing(st, &cap_status);
  if (cap_err == cudaSuccess && cap_status == cudaStreamCaptureStatusNone) {
    cudaPointerAttributes attrs{};
    cudaError_t attr_err = cudaPointerGetAttributes(&attrs, ptr);
    if (attr_err == cudaSuccess && attrs.type == cudaMemoryTypeManaged) {
      cudaMemLocation loc{};
      loc.type = cudaMemLocationTypeDevice;
      loc.id = device_id_;
      cudaError_t err = cudaMemPrefetchAsync(ptr, bytes, loc, 0, st);
      if (err == cudaSuccess) return;
    } else {
      cudaGetLastError();  // clear if any
    }
  } else if (cap_err != cudaSuccess) {
    cudaGetLastError();
  }

  check_cuda(launch_l2_prefetch_touch(ptr, bytes, st), "launch_l2_prefetch_touch");
}

namespace {

std::string resolve_csrc_dir() {
  std::string f(__FILE__);
  const std::string suffix = "/runtime/hal_runtime.cpp";
  if (f.size() > suffix.size() && f.compare(f.size() - suffix.size(), suffix.size(), suffix) == 0) {
    return f.substr(0, f.size() - suffix.size());
  }
  return "csrc";
}

bool match_attr_token(const std::string& tok, const std::string& expected) {
  if (tok.empty() || expected.empty()) return false;
  return expected.find(tok) != std::string::npos || tok.find(expected) != std::string::npos;
}

int verify_cu_attribution_header(
    const std::string& local_rel_path,
    const std::string& kernel_id,
    const std::string& origin_kind,
    const std::string& source_repo,
    const std::string& commit_or_version,
    const std::string& source_file,
    const std::string& original_symbol,
    const std::string& license) {
  if (origin_kind == "vendor_library" && local_rel_path.empty()) {
    return (!source_repo.empty() && !source_file.empty() &&
            !original_symbol.empty() && !license.empty()) ? 1 : 0;
  }
  const std::string full_path = resolve_csrc_dir() + "/" + local_rel_path;
  std::ifstream ifs(full_path);
  if (!ifs.is_open()) {
    return 0;
  }

  std::string line;
  int line_no = 0;
  if (origin_kind == "original_laser_vla" || origin_kind == "iree_stock") {
    while (std::getline(ifs, line) && line_no < 200) {
      ++line_no;
      if (line.find("SPDX-License-Identifier") != std::string::npos ||
          line.find(kernel_id) != std::string::npos ||
          line.find(original_symbol) != std::string::npos) {
        return 1;
      }
    }
    return 0;
  }

  while (std::getline(ifs, line) && line_no < 120) {
    ++line_no;
    auto pos = line.find("ATTRIBUTION:");
    if (pos == std::string::npos) continue;
    std::string body = line.substr(pos + 12);
    std::istringstream iss(body);
    std::string token;
    std::string repo, commit, file_tok, sym_tok, lic_tok;
    while (iss >> token) {
      auto eq = token.find('=');
      if (eq == std::string::npos) continue;
      std::string k = token.substr(0, eq);
      std::string v = token.substr(eq + 1);
      if (k == "source_repo") repo = v;
      else if (k == "commit") commit = v;
      else if (k == "file") file_tok = v;
      else if (k == "symbol") sym_tok = v;
      else if (k == "license") lic_tok = v;
    }
    if (repo == source_repo &&
        commit == commit_or_version &&
        match_attr_token(file_tok, source_file) &&
        match_attr_token(sym_tok, original_symbol) &&
        match_attr_token(lic_tok, license)) {
      return 1;
    }
  }
  return 0;
}

}  // namespace

std::vector<KernelProvenanceC> list_sm120_kernel_provenance() {
  struct EntrySpec {
    const char* kernel_id;
    const char* origin_kind;
    const char* source_repo;
    const char* commit_or_version;
    const char* source_file;
    const char* original_symbol;
    const char* authors_or_org;
    const char* license;
    const char* local_rel_path;
  };
  static const EntrySpec kSpecs[] = {
      {
          "apxinf_segmented_attn_l0",
          "reused_kernel",
          "https://github.com/infinigence/ApxInf.git",
          "b6f0d9036d7383aa87540570a4cd50ca27c15d4d",
          "crates/apxinf-cuda-new/native/kernels/custom/attention.cuh",
          "apxinf::attention::kernels::segmented_attention_kernel",
          "ApxInf Contributors (Infinigence)",
          "Apache-2.0",
          "kernels/flash_attn_split_kv.cu",
      },
      {
          "laser_flash_attn_split_kv_sm120",
          "adapted_pattern",
          "https://github.com/infinigence/ApxInf.git",
          "b6f0d9036d7383aa87540570a4cd50ca27c15d4d",
          "crates/apxinf-cuda-new/native/kernels/custom/attention.cuh",
          "apxinf::attention::kernels::attention_scores_softmax",
          "ApxInf Contributors (Infinigence); Laser-VLA Authors",
          "Apache-2.0",
          "kernels/flash_attn_split_kv.cu",
      },
      {
          "laser_mxfp8_epilogue_gemm_sm120",
          "adapted_pattern",
          "https://github.com/infinigence/ApxInf.git",
          "b6f0d9036d7383aa87540570a4cd50ca27c15d4d",
          "crates/apxinf-cuda-new/native/kernels/custom/gemm.cuh;crates/apxinf-cuda-new/native/kernels/custom/nvfp4_weight_gemv.cu",
          "finish;dequantize_i8_bf16;nvfp4_a16_blackwell_gemv_bf16",
          "ApxInf Contributors (Infinigence); Laser-VLA Authors",
          "Apache-2.0",
          "kernels/mxfp8_epilogue_gemm.cu",
      },
      {
          "laser_nvfp4_epilogue_gemm_sm120",
          "adapted_pattern",
          "https://github.com/LiangSu8899/FlashRT.git",
          "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
          "csrc/kernels/fp4_w4a4_mma_sm120.cu;csrc/conv/motus/motus_bf16_rms_silu_quant_nvfp4_sm120.cu",
          "fp32_to_e2m1;fp32_to_ue4m3_ceil;SM120_16x8x64_TN_VS",
          "FlashRT Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/mxfp8_epilogue_gemm.cu",
      },
      {
          "laser_cutlass_sm120_uncovered_gemm",
          "adapted_pattern",
          "https://github.com/NVIDIA/cutlass.git",
          "da5e086dab31d63815acafdac9a9c5893b1c69e2",
          "cutlass/include/cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp;cutlass/include/cute/arch/mma_sm120.hpp",
          "cutlass::gemm::collective::CollectiveMma;cute::SM120_16x8x32_TN;cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS",
          "NVIDIA CUTLASS Contributors; Laser-VLA Authors",
          "BSD-3-Clause",
          "kernels/cutlass_sm120_uncovered.cu",
      },
      {
          "xinfer_smallm_tma_gemm_sm120",
          "adapted_pattern",
          "https://github.com/X-Square-Robot/xinfer.git",
          "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
          "xinfer/ops/backends/cuda/gemm_sm120.py;xinfer/ops/backends/cuda/src/gemm/sm120/tile_mxfp8_sm120.cu",
          "smallm_bf16_sm120;streamk_bf16_sm120;tile_mxfp8_kernel",
          "X-Square-Robot xinfer Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/mxfp8_epilogue_gemm.cu",
      },
      {
          "laser_gated_deltanet_rec_sm120",
          "adapted_pattern",
          "https://github.com/fla-org/flash-linear-attention.git",
          "07ca1e49ef6ca76a7f0dbc8d5ad040ab59434c38",
          "fla/ops/gated_delta_rule/fused_recurrent.py",
          "fused_recurrent_gated_delta_rule;fused_recurrent_gated_delta_rule_fwd_kernel",
          "Flash Linear Attention Contributors; Laser-VLA Authors",
          "MIT",
          "kernels/gated_deltanet_rec.cu",
      },
      {
          "laser_action_megakernel_pdl_sm120",
          "original_laser_vla",
          "laser-vla-local",
          "phase2-sm120",
          "csrc/kernels/action_megakernel_pdl.cu",
          "laser_action_megakernel_pdl_sm120",
          "Laser-VLA Authors",
          "Apache-2.0",
          "kernels/action_megakernel_pdl.cu",
      },
      {
          "laser_action_loop_sm120",
          "original_laser_vla",
          "laser-vla-local",
          "phase2-sm120",
          "csrc/kernels/action_megakernel_pdl.cu",
          "launch_laser_action_loop_sm120;action_loop_persistent_kernel",
          "Laser-VLA Authors",
          "Apache-2.0",
          "kernels/action_megakernel_pdl.cu",
      },
      {
          "flashrt_pdl_fused_step_sm120",
          "adapted_pattern",
          "https://github.com/LiangSu8899/FlashRT.git",
          "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
          "csrc/kernels/pdl_launch.cuh;csrc/kernels/megakernel/action_ffn_megakernel_v6t_sm120.cu",
          "flash_rt::pdl::launch;pdl_trigger;pdl_wait;action_ffn_v6t",
          "FlashRT Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/action_megakernel_pdl.cu",
      },
      {
          "laser_uint8_image_pack_sm120",
          "original_laser_vla",
          "laser-vla-local",
          "phase2-sm120",
          "csrc/kernels/uint8_image_pack.cu",
          "laser_uint8_image_pack_sm120",
          "Laser-VLA Authors",
          "Apache-2.0",
          "kernels/uint8_image_pack.cu",
      },
      {
          "laser_fused_residual_rmsnorm_quant_sm120",
          "adapted_pattern",
          "https://github.com/X-Square-Robot/xinfer.git",
          "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
          "xinfer/ops/backends/cuda/src/norm/rmsnorm_quant_mxfp8_vec16.cuh",
          "rmsnorm_quant_mxfp8_vec16_kernel",
          "X-Square-Robot xinfer Contributors; FlashRT Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/fused_sm120_ops.cu",
      },
      {
          "laser_fused_layernorm_quant_sm120",
          "adapted_pattern",
          "https://github.com/X-Square-Robot/xinfer.git",
          "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
          "xinfer/ops/backends/cuda/src/norm/layernorm_rowreg_bf16.cuh",
          "layernorm_rowreg_bf16_kernel",
          "X-Square-Robot xinfer Contributors; FlashRT Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/fused_sm120_ops.cu",
      },
      {
          "laser_fused_silu_mul_quant_sm120",
          "adapted_pattern",
          "https://github.com/LiangSu8899/FlashRT.git",
          "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
          "csrc/kernels/nvfp4_convert.cuh",
          "float_to_ue4m3_ceil;float2_to_fp4_e2m1x2_exact",
          "FlashRT Contributors; X-Square-Robot xinfer Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/fused_sm120_ops.cu",
      },
      {
          "laser_fused_gelu_quant_sm120",
          "adapted_pattern",
          "https://github.com/X-Square-Robot/xinfer.git",
          "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
          "xinfer/ops/backends/cuda/src/norm/bf16_vector.cuh;xinfer/ops/backends/cuda/src/quant/mxfp8_format_core.cuh",
          "unpack_bf16x8;pack_bf16x2;scale_offset",
          "X-Square-Robot xinfer Contributors; FlashRT Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/fused_sm120_ops.cu",
      },
      {
          "laser_fused_act_quant_sm120",
          "adapted_pattern",
          "https://github.com/X-Square-Robot/xinfer.git",
          "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
          "xinfer/ops/backends/cuda/src/norm/bf16_vector.cuh;xinfer/ops/backends/cuda/src/quant/mxfp8_format_core.cuh",
          "unpack_bf16x8;pack_bf16x2;scale_offset",
          "X-Square-Robot xinfer Contributors; FlashRT Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/fused_sm120_ops.cu",
      },
      {
          "laser_fused_norm_ada_quant_sm120",
          "adapted_pattern",
          "https://github.com/X-Square-Robot/xinfer.git",
          "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
          "xinfer/ops/backends/cuda/src/norm/layernorm_rowreg_bf16.cuh",
          "layernorm_rowreg_bf16_kernel",
          "X-Square-Robot xinfer Contributors; FlashRT Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/fused_sm120_ops.cu",
      },
      {
          "cublaslt_bf16_tc",
          "vendor_library",
          "https://developer.nvidia.com/cublas",
          "cuda-13.3",
          "cublasLt.h",
          "cublasLtMatmul",
          "NVIDIA Corporation",
          "NVIDIA-EULA",
          "",
      },
      {
          "laser_fused_qkv_rope_split_sm120",
          "adapted_pattern",
          "https://github.com/LiangSu8899/FlashRT.git",
          "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
          "csrc/kernels/qk_norm_rope_rotate_half_bf16.cu",
          "qk_norm_rope_rotate_half_bf16_kernel",
          "FlashRT Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/fused_sm120_ops.cu",
      },
      {
          "laser_pair_norm_sm120", "original_laser_vla", "laser-vla-local",
          "compensated-bf16-v1", "csrc/kernels/compensated_sm120.cu",
          "laser_pair_norm_sm120", "Laser-VLA Authors", "Apache-2.0",
          "kernels/compensated_sm120.cu",
      },
      {
          "laser_pair_gemm_sm120", "original_laser_vla", "laser-vla-local",
          "compensated-bf16-v1", "csrc/kernels/compensated_sm120.cu",
          "laser_pair_gemm_sm120", "Laser-VLA Authors", "Apache-2.0",
          "kernels/compensated_sm120.cu",
      },
      {
          "laser_pair_gelu_sm120", "original_laser_vla", "laser-vla-local",
          "compensated-bf16-v1", "csrc/kernels/compensated_sm120.cu",
          "laser_pair_gelu_sm120", "Laser-VLA Authors", "Apache-2.0",
          "kernels/compensated_sm120.cu",
      },
      {
          "laser_pair_rope_sm120", "original_laser_vla", "laser-vla-local",
          "compensated-bf16-v1", "csrc/kernels/compensated_sm120.cu",
          "laser_pair_rope_sm120", "Laser-VLA Authors", "Apache-2.0",
          "kernels/compensated_sm120.cu",
      },
      {
          "laser_pair_attention_sm120", "original_laser_vla", "laser-vla-local",
          "compensated-bf16-v1", "csrc/kernels/compensated_sm120.cu",
          "laser_pair_attention_sm120", "Laser-VLA Authors", "Apache-2.0",
          "kernels/compensated_sm120.cu",
      },
      {
          "laser_patch_conv_sm120",
          "original_laser_vla",
          "laser-vla-local",
          "phase2-sm120",
          "csrc/kernels/generic_sm120_ops.cu",
          "laser_patch_conv_sm120",
          "Laser-VLA Authors",
          "Apache-2.0",
          "kernels/generic_sm120_ops.cu",
      },
      {
          "laser_gather_embed_sm120",
          "original_laser_vla",
          "laser-vla-local",
          "phase2-sm120",
          "csrc/kernels/generic_sm120_ops.cu",
          "laser_gather_embed_sm120",
          "Laser-VLA Authors",
          "Apache-2.0",
          "kernels/generic_sm120_ops.cu",
      },
      {
          "laser_transpose_nd_sm120",
          "original_laser_vla",
          "laser-vla-local",
          "phase2-sm120",
          "csrc/kernels/generic_sm120_ops.cu",
          "laser_transpose_nd_sm120",
          "Laser-VLA Authors",
          "Apache-2.0",
          "kernels/generic_sm120_ops.cu",
      },
      {
          "laser_slice_insert_pad_sm120",
          "original_laser_vla",
          "laser-vla-local",
          "phase2-sm120",
          "csrc/kernels/generic_sm120_ops.cu",
          "laser_slice_insert_pad_sm120",
          "Laser-VLA Authors",
          "Apache-2.0",
          "kernels/generic_sm120_ops.cu",
      },
      {
          "laser_elem_generic_sm120",
          "original_laser_vla",
          "laser-vla-local",
          "phase2-sm120",
          "csrc/kernels/generic_sm120_ops.cu",
          "laser_elem_generic_sm120",
          "Laser-VLA Authors",
          "Apache-2.0",
          "kernels/generic_sm120_ops.cu",
      },
      {
          "laser_reduce_generic_sm120",
          "original_laser_vla",
          "laser-vla-local",
          "phase2-sm120",
          "csrc/kernels/generic_sm120_ops.cu",
          "laser_reduce_generic_sm120",
          "Laser-VLA Authors",
          "Apache-2.0",
          "kernels/generic_sm120_ops.cu",
      },
      {
          "laser_curated_w4a16_skinny_sm120",
          "adapted_pattern",
          "https://github.com/LiangSu8899/FlashRT.git",
          "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
          "csrc/kernels/w4a16_gemm_sm120.cu;csrc/kernels/w4a16_mrows_edge_sm120.cu",
          "w4a16_gemm_sm120_bf16;w4a16_mrows_edge_sm120_bf16",
          "FlashRT Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/curated_gemm_sm120.cu",
      },
      {
          "laser_curated_w8a16_skinny_sm120",
          "adapted_pattern",
          "https://github.com/X-Square-Robot/xinfer.git",
          "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
          "xinfer/ops/backends/cuda/src/gemm/sm120/tile_mxfp8_sm120.cu",
          "tile_mxfp8_kernel",
          "X-Square-Robot xinfer Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/curated_gemm_sm120.cu",
      },
      {
          "laser_curated_bf16_skinny_sm120",
          "adapted_pattern",
          "https://github.com/X-Square-Robot/xinfer.git",
          "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
          "xinfer/ops/backends/cuda/src/gemm/sm120/smallm_bf16_sm120.cu",
          "smallm_bf16_sm120;smallm_kernel",
          "X-Square-Robot xinfer Contributors; FlashRT Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/curated_gemm_sm120.cu",
      },
      {
          "laser_curated_w8a8_skinny_sm120",
          "adapted_pattern",
          "https://github.com/X-Square-Robot/xinfer.git",
          "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
          "xinfer/ops/backends/cuda/src/gemm/sm120/tile_mxfp8_sm120.cu",
          "tile_mxfp8_kernel",
          "X-Square-Robot xinfer Contributors; FlashRT Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/curated_gemm_sm120.cu",
      },
      {
          "laser_curated_midm_gemm_sm120",
          "adapted_pattern",
          "https://github.com/X-Square-Robot/xinfer.git",
          "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
          "xinfer/ops/backends/cuda/src/gemm/sm120/streamk_bf16_sm120.cu",
          "gemm_streamk_bf16_sm120",
          "X-Square-Robot xinfer Contributors; FlashRT Contributors; NVIDIA CUTLASS Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/curated_gemm_sm120.cu",
      },
      {
          "laser_curated_largem_gemm_sm120",
          "adapted_pattern",
          "https://github.com/LiangSu8899/FlashRT.git",
          "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
          "csrc/kernels/fp4_w4a4_mma_cksplit_sm120.cu;csrc/kernels/fp4_w4a4_mma_warpsplit_sm120.cu",
          "fp4_w4a4_mma_cksplit_bf16out;fp4_w4a4_mma_sm120_warpsplit_bf16out",
          "FlashRT Contributors; X-Square-Robot xinfer Contributors; NVIDIA CUTLASS Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/curated_gemm_sm120.cu",
      },
      {
          "laser_curated_splitkv_attn_sm120",
          "adapted_pattern",
          "https://github.com/X-Square-Robot/xinfer.git",
          "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
          "xinfer/ops/backends/cuda/src/attention/attention_kvcache_splitkv.cu",
          "launch_attention_kvcache_splitkv;splitkv_partial_kernel;splitkv_finalize_kernel",
          "X-Square-Robot xinfer Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/curated_attn_gdn_sm120.cu",
      },
      {
          "laser_curated_prefill_attn_sm120",
          "adapted_pattern",
          "https://github.com/LiangSu8899/FlashRT.git",
          "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
          "csrc/attention/fmha_fp8_causal_gqa_sm120.cu",
          "fmha_fp8_kernel",
          "FlashRT Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/curated_attn_gdn_sm120.cu",
      },
      {
          "laser_curated_gdn_chunk32_sm120",
          "adapted_pattern",
          "https://github.com/X-Square-Robot/xinfer.git",
          "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
          "xinfer/ops/backends/cuda/src/gated_delta_rule/gated_delta_rule_prefill_chunk32.cu",
          "LaunchChunk32;prep_kernel;state_kernel;out_kernel",
          "X-Square-Robot xinfer Contributors; FlashRT Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/curated_attn_gdn_sm120.cu",
      },
      {
          "laser_curated_causal_conv1d_sm120",
          "adapted_pattern",
          "https://github.com/LiangSu8899/FlashRT.git",
          "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
          "csrc/kernels/causal_conv1d_rows_edge.cu",
          "causal_conv1d_fwd_kernel",
          "FlashRT Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/curated_attn_gdn_sm120.cu",
      },
      {
          "laser_curated_geglu_quant_sm120",
          "adapted_pattern",
          "https://github.com/LiangSu8899/FlashRT.git",
          "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
          "csrc/quantize/gelu_mul_quant_nvfp4_swizzled.cu",
          "gelu_mul_quant_nvfp4_kernel",
          "FlashRT Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/curated_epilogue_sm120.cu",
      },
      {
          "laser_curated_swiglu_quant_sm120",
          "adapted_pattern",
          "https://github.com/LiangSu8899/FlashRT.git",
          "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
          "csrc/kernels/silu_mul_to_nvfp4_swizzled.cu",
          "silu_mul_to_nvfp4_swizzled_kernel",
          "FlashRT Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/curated_epilogue_sm120.cu",
      },
      {
          "laser_curated_res_norm_quant_sm120",
          "adapted_pattern",
          "https://github.com/LiangSu8899/FlashRT.git",
          "a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004",
          "csrc/kernels/ada_norm_periodic_style.cu",
          "ada_rms_norm_style_kernel",
          "FlashRT Contributors; X-Square-Robot xinfer Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/curated_epilogue_sm120.cu",
      },
      {
          "laser_curated_euler_step_sm120",
          "adapted_pattern",
          "https://github.com/X-Square-Robot/xinfer.git",
          "e516c5ea7ed9f7c2ffe284034223de67c0d307ca",
          "xinfer/ops/backends/cuda/src/denoise_output/denoise_output_euler_kernel.cu",
          "denoise_output::Launch;tail_kernel",
          "X-Square-Robot xinfer Contributors; Laser-VLA Authors",
          "Apache-2.0",
          "kernels/curated_epilogue_sm120.cu",
      },
  };

  std::vector<KernelProvenanceC> out;
  out.reserve(sizeof(kSpecs) / sizeof(kSpecs[0]));
  for (const auto& s : kSpecs) {
    const int verified = verify_cu_attribution_header(
        s.local_rel_path,
        s.kernel_id,
        s.origin_kind,
        s.source_repo,
        s.commit_or_version,
        s.source_file,
        s.original_symbol,
        s.license);
    out.push_back(KernelProvenanceC{
        s.kernel_id,
        s.origin_kind,
        s.source_repo,
        s.commit_or_version,
        s.source_file,
        s.original_symbol,
        s.authors_or_org,
        s.license,
        verified,
    });
  }
  return out;
}

void dispatch_sm120_kernel(
    const std::string& kernel_id,
    const std::vector<uintptr_t>& inputs,
    const std::vector<uintptr_t>& outputs,
    const KernelShapeMeta& meta,
    uintptr_t stream_ptr) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  auto get_in = [&](size_t idx) -> const void* {
    return (idx < inputs.size() && inputs[idx] != 0) ? reinterpret_cast<const void*>(inputs[idx]) : nullptr;
  };
  auto get_out = [&](size_t idx) -> void* {
    return (idx < outputs.size() && outputs[idx] != 0) ? reinterpret_cast<void*>(outputs[idx]) : nullptr;
  };

  cudaError_t err = cudaSuccess;
  const char* effective_hit = kernel_id.c_str();
  if (kernel_id == "laser_pair_norm_sm120") {
    const size_t r = meta.has_residual ? 1 : 0;
    if (inputs.size() != 3 + r || outputs.size() != 2 + r)
      throw std::invalid_argument("invalid compensated normalization bindings");
    err = launch_pair_norm(meta, get_in(0), r ? get_in(1) : nullptr, get_in(1 + r),
                           get_in(2 + r), get_out(0), get_out(1), get_out(2), stream);
  } else if (kernel_id == "laser_pair_gemm_sm120") {
    if (inputs.size() != (meta.has_bias ? 4u : 3u) || outputs.size() != 1)
      throw std::invalid_argument("invalid compensated projection bindings");
    err = launch_pair_gemm(meta, get_in(0), get_in(1), get_in(2), get_in(3), get_out(0), stream);
  } else if (kernel_id == "laser_pair_gelu_sm120") {
    err = launch_pair_gelu(meta, get_in(0), get_out(0), get_out(1), stream);
  } else if (kernel_id == "laser_pair_rope_sm120") {
    err = launch_pair_rope(meta, get_in(0), get_in(1), get_in(2), get_out(0), stream);
  } else if (kernel_id == "laser_pair_attention_sm120") {
    err = launch_pair_attention(meta, get_in(0), get_out(0), get_out(1), stream);
  } else if (kernel_id == "apxinf_segmented_attn_l0") {
    if (inputs.size() < 4 || outputs.empty()) {
      throw std::invalid_argument("apxinf_segmented_attn_l0 requires 4 inputs (q,k,v,offsets) and 1 output");
    }
    const float scale = (meta.scale > 0.0f) ? meta.scale : (1.0f / std::sqrt(static_cast<float>(meta.head_dim)));
    err = launch_apxinf_segmented_attn_l0(
        get_in(0), get_in(1), get_in(2),
        static_cast<const uint32_t*>(get_in(3)),
        get_out(0),
        meta.segments, meta.max_segment_tokens, meta.q_tokens,
        meta.q_heads, meta.head_dim, scale, meta.is_bf16, stream);
  } else if (kernel_id == "laser_flash_attn_split_kv_sm120") {
    if (inputs.size() < 3 || outputs.empty()) {
      throw std::invalid_argument("laser_flash_attn_split_kv_sm120 requires >=3 inputs (q,k,v) and 1 output");
    }
    const float scale = (meta.scale > 0.0f) ? meta.scale : (1.0f / std::sqrt(static_cast<float>(meta.head_dim)));
    const int kv_heads = (meta.kv_heads > 0) ? meta.kv_heads : meta.q_heads;
    const int layout_bhsd = (meta.layout_bhsd >= 0) ? meta.layout_bhsd : 0;
    const bool direct_two_seg = (meta.use_ring_segments != 0 && meta.segments == 2 &&
                                 meta.kv_seq_offset > 0 && inputs.size() >= 5);
    const uint32_t* cu_seqlens = direct_two_seg ? nullptr : static_cast<const uint32_t*>(get_in(3));
    const RingSegmentDesc* ring_segs = direct_two_seg ? nullptr : static_cast<const RingSegmentDesc*>(get_in(4));
    const int num_ring_segs = direct_two_seg ? 0 : meta.use_ring_segments;
    const void* key2 = direct_two_seg ? get_in(3) : nullptr;
    const void* value2 = direct_two_seg ? get_in(4) : nullptr;
    const int kv_seg0_len = direct_two_seg ? meta.kv_seq_offset : 0;
    const int kv2_stride = direct_two_seg ? meta.kv_seq_stride : 0;
    const bool kv_contiguous = (meta.kv_stride <= 0 || meta.kv_stride == meta.kv_tokens);
    const bool single_seg_or_ring =
        (meta.use_ring_segments == 0 && meta.segments <= 1) || direct_two_seg;
    if (single_seg_or_ring && meta.banded_width <= 0 &&
        meta.is_bf16 != 0 && meta.q_tokens <= 64 &&
        (meta.head_dim == 64 || meta.head_dim == 128 || meta.head_dim == 256) &&
        (meta.window_size == 0 || meta.causal != 0)) {
      effective_hit = "laser_curated_splitkv_attn_sm120";
      err = launch_curated_splitkv_attn_ring_sm120(
          get_in(0), const_cast<void*>(get_in(1)), const_cast<void*>(get_in(2)),
          nullptr, nullptr, nullptr, get_out(0), nullptr,
          meta.batch, meta.q_tokens, meta.kv_tokens,
          meta.q_heads, kv_heads, meta.head_dim,
          meta.kv_stride, key2, value2, kv_seg0_len, kv2_stride,
          meta.causal, meta.window_size, scale, layout_bhsd,
          LASER_PRECISION_BF16, meta.use_pdl, stream);
    } else if (meta.use_ring_segments == 0 && meta.segments <= 1 && meta.banded_width <= 0 &&
               meta.is_bf16 != 0 && kv_contiguous && meta.window_size == 0 &&
               (meta.q_heads % kv_heads) == 0 &&
               (meta.head_dim == 48 || meta.head_dim == 80) &&
               (meta.q_tokens > 64 || meta.kv_tokens > 64)) {
      effective_hit = "laser_curated_prefill_attn_sm120";
      err = launch_curated_prefill_attn_sm120(
          get_in(0), get_in(1), get_in(2), get_out(0), nullptr,
          meta.batch, meta.q_tokens, meta.kv_tokens,
          meta.q_heads, kv_heads, meta.head_dim,
          (meta.causal != 0) ? LASER_ATTN_CAUSAL_GQA : LASER_ATTN_NONCAUSAL_VIT,
          LASER_PRECISION_BF16, scale, layout_bhsd, meta.use_pdl, stream);
    } else if (meta.use_ring_segments == 0 && meta.segments <= 1 && meta.banded_width <= 0 &&
               meta.is_bf16 != 0 && kv_contiguous && meta.q_tokens > 64 &&
               meta.causal == 0 && meta.q_tokens == meta.kv_tokens &&
               meta.q_heads == kv_heads &&
               (meta.head_dim == 48 || meta.head_dim == 64 || meta.head_dim == 72 ||
                meta.head_dim == 80 || meta.head_dim == 128 || meta.head_dim == 256)) {
      effective_hit = "laser_curated_prefill_attn_sm120";
      err = launch_curated_prefill_attn_sm120(
          get_in(0), get_in(1), get_in(2), get_out(0), nullptr,
          meta.batch, meta.q_tokens, meta.kv_tokens,
          meta.q_heads, kv_heads, meta.head_dim,
          LASER_ATTN_NONCAUSAL_VIT, LASER_PRECISION_BF16,
          scale, layout_bhsd, meta.use_pdl, stream);
    } else if (meta.use_ring_segments == 0 && meta.segments <= 1 && meta.banded_width <= 0 &&
               meta.is_bf16 != 0 && kv_contiguous && meta.q_tokens > 64 &&
               meta.causal != 0 &&
               (meta.head_dim == 48 || meta.head_dim == 64 || meta.head_dim == 80 ||
                meta.head_dim == 128 || meta.head_dim == 256)) {
      effective_hit = "laser_curated_prefill_attn_sm120";
      err = launch_curated_prefill_attn_sm120(
          get_in(0), get_in(1), get_in(2), get_out(0), nullptr,
          meta.batch, meta.q_tokens, meta.kv_tokens,
          meta.q_heads, kv_heads, meta.head_dim,
          LASER_ATTN_CAUSAL_GQA, LASER_PRECISION_BF16,
          scale, layout_bhsd, meta.use_pdl, stream);
    } else {
      err = launch_laser_flash_attn_split_kv_sm120(
          get_in(0), get_in(1), get_in(2),
          cu_seqlens, ring_segs, num_ring_segs,
          get_out(0),
          meta.batch, meta.q_tokens, meta.kv_tokens, meta.kv_stride,
          meta.q_heads, kv_heads, meta.head_dim, meta.segments,
          meta.causal, meta.window_size, meta.banded_width, scale, meta.is_bf16, stream,
          layout_bhsd, meta.use_pdl,
          key2, value2, kv_seg0_len, kv2_stride);
    }
  } else if (kernel_id == "laser_cutlass_sm120_uncovered_gemm" ||
             kernel_id == "laser_mxfp8_epilogue_gemm_sm120" ||
             kernel_id == "laser_nvfp4_epilogue_gemm_sm120" ||
             kernel_id == "laser_curated_w8a8_skinny_sm120" ||
             kernel_id == "xinfer_smallm_tma_gemm_sm120") {
    if (inputs.empty() || outputs.empty()) {
      throw std::invalid_argument(kernel_id + " requires inputs and outputs");
    }
    KernelShapeMeta gemm_meta = meta;
    if (kernel_id == "xinfer_smallm_tma_gemm_sm120" && gemm_meta.tile_config == 0) {
      gemm_meta.tile_config = (gemm_meta.M <= 32) ? 1 : 2;  // 1=smallm, 2=streamk
    }
    if (kernel_id == "laser_curated_w8a8_skinny_sm120") {
      gemm_meta.precision_mode = LASER_PRECISION_MXFP8;
      gemm_meta.mxfp8_inputs = 1;
      gemm_meta.block_size = 32;
    }
    if (kernel_id == "laser_nvfp4_epilogue_gemm_sm120") {
      gemm_meta.precision_mode = LASER_PRECISION_NVFP4;
      gemm_meta.block_size = 16;
    }
    if (gemm_meta.N == 0) {
      // Quantize-only mode: inputs=[src], outputs=[out_quant, out_sf]
      err = launch_cutlass_sm120_uncovered_gemm(
          get_in(0), nullptr, nullptr, nullptr, nullptr, nullptr,
          get_out(0), get_out(1), gemm_meta, stream);
    } else if (gemm_meta.tile_config == 3) {
      // Fused [AdaLN(x, shift, scale) ->] GateUp SwiGLU mode:
      // With norm/ada (inputs.size() >= 4): [x, w_gate_up, shift, scale, (norm_w), (bias)]
      // Without norm/ada (has_norm=0, has_ada=0, inputs.size() <= 3): [x, w_gate_up, (bias)]
      const bool no_norm_ada =
          (inputs.size() <= 3 && gemm_meta.has_norm_w == 0 &&
           gemm_meta.has_ada_shift == 0 && gemm_meta.has_ada_scale == 0);
      const void* sh_p = no_norm_ada ? nullptr : get_in(2);
      const void* sc_p = no_norm_ada ? nullptr : get_in(3);
      const void* nw_p = no_norm_ada ? nullptr : get_in(4);
      const void* bias_p =
          no_norm_ada ? (gemm_meta.has_bias ? get_in(2) : nullptr) : get_in(5);
      err = launch_cutlass_sm120_adaln_swiglu(
          get_in(0), get_in(1), sh_p, sc_p, nw_p, bias_p,
          get_out(0), gemm_meta, stream);
    } else if ((gemm_meta.epilogue == LASER_EPILOGUE_SWIGLU ||
                gemm_meta.epilogue == LASER_EPILOGUE_GEGLU ||
                gemm_meta.epilogue == LASER_EPILOGUE_RES_RMSNORM ||
                gemm_meta.epilogue == LASER_EPILOGUE_RES_ADARMS ||
                (gemm_meta.epilogue == LASER_EPILOGUE_RMSNORM && gemm_meta.M <= 64)) &&
               gemm_meta.M >= 1 && gemm_meta.M <= 64 &&
               gemm_meta.dtype_out != LASER_DTYPE_FP32) {
      if (gemm_meta.mxfp8_inputs && gemm_meta.precision_mode == LASER_PRECISION_BF16) {
        gemm_meta.precision_mode = LASER_PRECISION_MXFP8;
      }
      const bool is_bf16 = (gemm_meta.precision_mode == LASER_PRECISION_BF16);
      const bool is_w8a8 = (gemm_meta.precision_mode == LASER_PRECISION_MXFP8 && gemm_meta.mxfp8_inputs != 0);
      const bool is_w_only = (!is_bf16 && !is_w8a8);
      const size_t base_in = is_bf16 ? 2u : (is_w_only ? 3u : 4u);
      const void* sfa_p = is_w8a8 ? get_in(2) : nullptr;
      const void* sfb_p = is_bf16 ? nullptr : (is_w_only ? get_in(2) : get_in(3));
      const bool is_glu = (gemm_meta.epilogue == LASER_EPILOGUE_SWIGLU ||
                           gemm_meta.epilogue == LASER_EPILOGUE_GEGLU);
      size_t idx = base_in;
      const void* bias_p = (gemm_meta.has_bias != 0 && idx < inputs.size()) ? get_in(idx++) : nullptr;
      const void* res_p = (gemm_meta.has_residual != 0 && idx < inputs.size()) ? get_in(idx++) : nullptr;
      const void* rg_p = (gemm_meta.has_res_gate != 0 && idx < inputs.size())
                             ? (static_cast<const uint16_t*>(get_in(idx++)) + gemm_meta.offsets[2])
                             : nullptr;
      const bool legacy_rmsnorm_w =
          (gemm_meta.epilogue == LASER_EPILOGUE_RMSNORM && gemm_meta.has_norm_w == 0 &&
           gemm_meta.has_residual == 0 && idx < inputs.size());
      const void* nw_p = ((gemm_meta.has_norm_w != 0 || legacy_rmsnorm_w) && idx < inputs.size())
                             ? get_in(idx++)
                             : nullptr;
      const void* asc_p = (gemm_meta.has_ada_scale != 0 && idx < inputs.size())
                              ? (static_cast<const uint16_t*>(get_in(idx++)) + gemm_meta.offsets[0])
                              : nullptr;
      const void* ash_p = (gemm_meta.has_ada_shift != 0 && idx < inputs.size())
                              ? (static_cast<const uint16_t*>(get_in(idx++)) + gemm_meta.offsets[1])
                              : nullptr;
      const bool quant_mx = (gemm_meta.quantize_out == LASER_PRECISION_MXFP8);
      LaserSkinnyFusedEpilogueC fdesc{};
      fdesc.precision_mode = gemm_meta.precision_mode;
      fdesc.mxfp8_inputs = gemm_meta.mxfp8_inputs;
      fdesc.epilogue = gemm_meta.epilogue;
      fdesc.quantize_out = gemm_meta.quantize_out;
      fdesc.sf_layout = gemm_meta.sf_layout;
      fdesc.has_bias = (bias_p != nullptr) ? 1 : 0;
      fdesc.has_residual = (res_p != nullptr) ? 1 : 0;
      fdesc.has_res_gate = (rg_p != nullptr) ? 1 : 0;
      fdesc.has_norm_w = (nw_p != nullptr) ? 1 : 0;
      fdesc.has_ada_scale = (asc_p != nullptr) ? 1 : 0;
      fdesc.has_ada_shift = (ash_p != nullptr) ? 1 : 0;
      fdesc.ada_add_one = gemm_meta.ada_add_one;
      fdesc.ada_broadcast = gemm_meta.ada_broadcast;
      fdesc.ada_stride = (gemm_meta.dims[0] > gemm_meta.N) ? gemm_meta.dims[0] : 0;
      fdesc.alpha = (gemm_meta.alpha != 0.0f) ? gemm_meta.alpha : 1.0f;
      fdesc.global_scale = (gemm_meta.global_scale > 0.0f) ? gemm_meta.global_scale : 1.0f;
      fdesc.eps = (gemm_meta.eps > 0.0f) ? gemm_meta.eps : 1e-6f;
      fdesc.bias = bias_p;
      fdesc.residual = res_p;
      fdesc.res_gate = rg_p;
      fdesc.norm_w = nw_p;
      fdesc.ada_scale = asc_p;
      fdesc.ada_shift = ash_p;
      fdesc.out = get_out(0);
      fdesc.out_scale = quant_mx ? get_out(1) : nullptr;
      fdesc.res_out = is_glu ? nullptr
                             : (quant_mx ? (outputs.size() >= 3 ? get_out(2) : nullptr)
                                         : (outputs.size() >= 2 ? get_out(1) : nullptr));
      err = launch_curated_skinny_fused_sm120(
          get_in(0), get_in(1), sfa_p, sfb_p,
          gemm_meta.M, gemm_meta.N, gemm_meta.K, fdesc, gemm_meta.use_pdl, stream);
      if (err != cudaSuccess && gemm_meta.epilogue == LASER_EPILOGUE_RMSNORM) {
        err = launch_cutlass_sm120_uncovered_gemm(
            get_in(0), get_in(1), sfa_p, sfb_p, bias_p, nw_p,
            get_out(0), quant_mx ? get_out(1) : nullptr, gemm_meta, stream);
      }
    } else if (gemm_meta.mxfp8_inputs ||
               gemm_meta.precision_mode == LASER_PRECISION_MXFP8 ||
               gemm_meta.precision_mode == LASER_PRECISION_NVFP4 ||
               gemm_meta.precision_mode == LASER_PRECISION_INT8 ||
               gemm_meta.precision_mode == LASER_PRECISION_FP8) {
      if (gemm_meta.mxfp8_inputs && gemm_meta.precision_mode == LASER_PRECISION_BF16) {
        gemm_meta.precision_mode = LASER_PRECISION_MXFP8;
      }
      const bool has_bias_f = (gemm_meta.has_bias != 0);
      const bool has_res_f =
          (gemm_meta.has_residual != 0 || gemm_meta.epilogue == LASER_EPILOGUE_RMSNORM);
      const size_t w_only_expected =
          3u + (has_bias_f ? 1u : 0u) + (has_res_f ? 1u : 0u);
      const bool is_weight_only_quant =
          (gemm_meta.mxfp8_inputs == 0) &&
          ((gemm_meta.precision_mode == LASER_PRECISION_MXFP8) ||
           (gemm_meta.precision_mode == LASER_PRECISION_INT8 &&
            inputs.size() == w_only_expected) ||
           (gemm_meta.precision_mode == LASER_PRECISION_NVFP4 &&
            inputs.size() == w_only_expected));
      if (is_weight_only_quant) {
        // W8A16 MXFP8/INT8_b32 / W4A16 NVFP4: inputs=[A_bf16, B_q, SFB, (bias), (residual_or_norm)]
        const void* sfb_p = get_in(2);
        const void* bias_p = has_bias_f ? get_in(3) : nullptr;
        const void* res_p = has_res_f ? get_in(3u + (has_bias_f ? 1u : 0u)) : nullptr;
        const float alpha_v = (gemm_meta.alpha != 0.0f) ? gemm_meta.alpha : 1.0f;
        const float gs_v = (gemm_meta.global_scale > 0.0f) ? gemm_meta.global_scale : 1.0f;
        const bool skinny_epi_ok =
            (gemm_meta.epilogue == LASER_EPILOGUE_NONE ||
             gemm_meta.epilogue == LASER_EPILOGUE_RESIDUAL_ADD ||
             gemm_meta.epilogue == LASER_EPILOGUE_GELU ||
             gemm_meta.epilogue == LASER_EPILOGUE_SILU);
        const bool aligned_fast_ptrs =
            ((reinterpret_cast<uintptr_t>(get_in(0)) & 15) == 0) &&
            ((reinterpret_cast<uintptr_t>(get_in(1)) & 15) == 0) &&
            ((reinterpret_cast<uintptr_t>(get_out(0)) & 3) == 0) &&
            (bias_p == nullptr || (reinterpret_cast<uintptr_t>(bias_p) & 3) == 0) &&
            (res_p == nullptr || (reinterpret_cast<uintptr_t>(res_p) & 3) == 0);
        const bool can_skinny_w4 =
            (gemm_meta.dtype_out != LASER_DTYPE_FP32 &&
             gemm_meta.precision_mode == LASER_PRECISION_NVFP4 &&
             gemm_meta.M >= 1 &&
             skinny_epi_ok && aligned_fast_ptrs &&
             (gemm_meta.N & 31) == 0 && (gemm_meta.K & 127) == 0);
        const bool can_skinny_w8 =
            (gemm_meta.dtype_out != LASER_DTYPE_FP32 &&
             (gemm_meta.precision_mode == LASER_PRECISION_MXFP8 ||
              gemm_meta.precision_mode == LASER_PRECISION_INT8) &&
             gemm_meta.M >= 1 &&
             skinny_epi_ok && aligned_fast_ptrs &&
             (gemm_meta.N & 31) == 0 && (gemm_meta.K & 127) == 0);
        const bool m16_tc_shape =
            (gemm_meta.M > 8 && gemm_meta.M <= 64 &&
             gemm_meta.N >= 64 && gemm_meta.K >= 256 &&
             (gemm_meta.K & 63) == 0 && (gemm_meta.N & 15) == 0 &&
             ((reinterpret_cast<uintptr_t>(get_in(0)) & 15) == 0) &&
             ((reinterpret_cast<uintptr_t>(get_in(1)) & 15) == 0));
        if (gemm_meta.dtype_out != LASER_DTYPE_FP32 &&
            gemm_meta.precision_mode == LASER_PRECISION_NVFP4 &&
            gemm_meta.M >= 1 &&
            (gemm_meta.N & 7) == 0 && (gemm_meta.K & 63) == 0 &&
            skinny_epi_ok && (can_skinny_w4 || !m16_tc_shape)) {
          effective_hit = "laser_curated_w4a16_skinny_sm120";
          err = launch_curated_w4a16_skinny_epi_sm120(
              get_in(0), get_in(1), sfb_p, bias_p, res_p, get_out(0),
              gemm_meta.M, gemm_meta.N, gemm_meta.K,
              alpha_v * gs_v, gemm_meta.sf_layout, gemm_meta.epilogue,
              gemm_meta.use_pdl, stream);
        } else if (gemm_meta.dtype_out != LASER_DTYPE_FP32 &&
                   gemm_meta.precision_mode == LASER_PRECISION_INT8 &&
                   gemm_meta.M >= 1 && (gemm_meta.K & 31) == 0 &&
                   skinny_epi_ok) {
          const int w_fmt =
              (gemm_meta.block_size == 0 && gemm_meta.op_kind == 3)
                  ? LASER_W8_FMT_INT8
                  : ((gemm_meta.op_kind == 2) ? LASER_W8_FMT_INT8_B32_E8M0
                                              : LASER_W8_FMT_INT8_B32);
          effective_hit = "laser_curated_w8a16_skinny_sm120";
          err = launch_curated_w8a16_skinny_epi_sm120(
              get_in(0), get_in(1), sfb_p, bias_p, res_p, get_out(0),
              gemm_meta.M, gemm_meta.N, gemm_meta.K,
              w_fmt, alpha_v, gemm_meta.sf_layout, gemm_meta.epilogue,
              gemm_meta.use_pdl, stream);
        } else if (gemm_meta.dtype_out != LASER_DTYPE_FP32 &&
                   gemm_meta.precision_mode == LASER_PRECISION_MXFP8 &&
                   gemm_meta.M >= 1 &&
                   (gemm_meta.K & 31) == 0 &&
                   skinny_epi_ok && (can_skinny_w8 || !m16_tc_shape)) {
          effective_hit = "laser_curated_w8a16_skinny_sm120";
          err = launch_curated_w8a16_skinny_epi_sm120(
              get_in(0), get_in(1), sfb_p, bias_p, res_p, get_out(0),
              gemm_meta.M, gemm_meta.N, gemm_meta.K,
              LASER_W8_FMT_MXFP8, alpha_v, gemm_meta.sf_layout, gemm_meta.epilogue,
              gemm_meta.use_pdl, stream);
        } else {
          err = launch_cutlass_sm120_uncovered_gemm(
              get_in(0), get_in(1), nullptr, sfb_p, bias_p, res_p,
              get_out(0), get_out(1), gemm_meta, stream);
        }
      } else {
        // inputs=[A_q, B_q, SFA, SFB, (bias), (residual_or_norm)]
        const void* bias_p =
            has_bias_f ? get_in(4) : ((inputs.size() >= 6) ? get_in(4) : nullptr);
        const void* res_p =
            (has_res_f && !has_bias_f && inputs.size() == 5)
                ? get_in(4)
                : get_in(5);
        const bool w8a8_epi_ok =
            (gemm_meta.epilogue == LASER_EPILOGUE_NONE ||
             gemm_meta.epilogue == LASER_EPILOGUE_RESIDUAL_ADD ||
             gemm_meta.epilogue == LASER_EPILOGUE_GELU ||
             gemm_meta.epilogue == LASER_EPILOGUE_SILU);
        const bool w8a8_aligned =
            ((reinterpret_cast<uintptr_t>(get_in(0)) & 15) == 0) &&
            ((reinterpret_cast<uintptr_t>(get_in(1)) & 15) == 0) &&
            ((reinterpret_cast<uintptr_t>(get_out(0)) & 3) == 0) &&
            (!has_bias_f || bias_p == nullptr || (reinterpret_cast<uintptr_t>(bias_p) & 3) == 0) &&
            (!has_res_f || res_p == nullptr || (reinterpret_cast<uintptr_t>(res_p) & 3) == 0);
        if (gemm_meta.precision_mode == LASER_PRECISION_NVFP4 &&
            gemm_meta.mxfp8_inputs != 0 &&
            (gemm_meta.sf_layout == LASER_SF_NK_TILE128 ||
             gemm_meta.sf_layout == LASER_SF_NK_TILE256) &&
            gemm_meta.dtype_out != LASER_DTYPE_FP32) {
          effective_hit = "laser_curated_tile_nvfp4_sm120";
          const int tcols = (gemm_meta.sf_layout == LASER_SF_NK_TILE128) ? 128 : 256;
          const float* rope_p = (gemm_meta.dims[0] > 0 && inputs.size() >= 6)
                                    ? static_cast<const float*>(get_in(5))
                                    : nullptr;
          const float a0 = (gemm_meta.alpha != 0.0f ? gemm_meta.alpha : 1.0f) *
                           ((gemm_meta.global_scale > 0.0f) ? gemm_meta.global_scale : 1.0f);
          const float a1 = (gemm_meta.scale > 0.0f) ? gemm_meta.scale : a0;
          const float a2 = (gemm_meta.dt > 0.0f) ? gemm_meta.dt : a0;
          err = static_cast<cudaError_t>(laser_curated_tile_nvfp4_sm120(
              get_in(0), get_in(2), get_in(1),
              has_bias_f ? bias_p : nullptr,
              has_res_f ? res_p : nullptr,
              rope_p, get_out(0), (outputs.size() >= 2 ? get_out(1) : nullptr),
              gemm_meta.M, gemm_meta.N, gemm_meta.K, tcols,
              static_cast<int>(gemm_meta.dims[0]), (gemm_meta.op_kind == 1 ? 1 : 0),
              a0, a1, a2, static_cast<int>(gemm_meta.dims[1]), static_cast<int>(gemm_meta.dims[2]),
              gemm_meta.epilogue, gemm_meta.quantize_out, gemm_meta.sf_layout,
              gemm_meta.use_pdl, stream));
        } else if (gemm_meta.precision_mode == LASER_PRECISION_MXFP8 &&
            gemm_meta.mxfp8_inputs != 0 &&
            gemm_meta.sf_layout == LASER_SF_NK_TILE256 &&
            gemm_meta.dtype_out != LASER_DTYPE_FP32) {
          effective_hit = "laser_curated_tile_mxfp8_sm120";
          const float* rope_p = (gemm_meta.dims[0] > 0 && inputs.size() >= 6)
                                    ? static_cast<const float*>(get_in(5))
                                    : nullptr;
          err = static_cast<cudaError_t>(laser_curated_tile_mxfp8_sm120(
              get_in(0), get_in(2), get_in(1),
              has_bias_f ? bias_p : nullptr,
              has_res_f ? res_p : nullptr,
              rope_p, get_out(0), (outputs.size() >= 2 ? get_out(1) : nullptr),
              gemm_meta.M, gemm_meta.N, gemm_meta.K, static_cast<int>(gemm_meta.dims[0]),
              gemm_meta.epilogue, gemm_meta.quantize_out, LASER_SF_NK_TILE256,
              gemm_meta.use_pdl, stream));
        } else if (gemm_meta.precision_mode == LASER_PRECISION_MXFP8 &&
            gemm_meta.mxfp8_inputs != 0 &&
            gemm_meta.quantize_out == 0 &&
            gemm_meta.dtype_out != LASER_DTYPE_FP32 &&
            gemm_meta.M >= 1 && gemm_meta.M <= 64 &&
            gemm_meta.N >= 32 && (gemm_meta.N & 31) == 0 &&
            gemm_meta.K >= 64 && (gemm_meta.K & 63) == 0 &&
            w8a8_epi_ok && w8a8_aligned) {
          const float alpha_v = (gemm_meta.alpha != 0.0f) ? gemm_meta.alpha : 1.0f;
          effective_hit = "laser_curated_w8a8_skinny_sm120";
          err = static_cast<cudaError_t>(laser_curated_w8a8_skinny_sm120(
              get_in(0), get_in(1), get_in(2), get_in(3),
              has_bias_f ? bias_p : nullptr,
              has_res_f ? res_p : nullptr,
              get_out(0), gemm_meta.M, gemm_meta.N, gemm_meta.K,
              alpha_v, gemm_meta.sf_layout, gemm_meta.epilogue,
              gemm_meta.use_pdl, stream));
        } else {
          err = launch_cutlass_sm120_uncovered_gemm(
              get_in(0), get_in(1), get_in(2), get_in(3), bias_p, res_p,
              get_out(0), get_out(1), gemm_meta, stream);
        }
      }
    } else {
      // inputs=[A_bf16, B_bf16, (bias), (residual_or_norm)]
      const bool has_bias_f = (gemm_meta.has_bias != 0);
      const bool has_res_f =
          (gemm_meta.has_residual != 0 || gemm_meta.epilogue == LASER_EPILOGUE_RMSNORM);
      const void* bias_p = has_bias_f ? get_in(2) : nullptr;
      const void* res_p = has_res_f ? get_in(2u + (has_bias_f ? 1u : 0u)) : nullptr;
      const float alpha_v = (gemm_meta.alpha != 0.0f) ? gemm_meta.alpha : 1.0f;
      const bool bf16_epi_ok =
          (gemm_meta.epilogue == LASER_EPILOGUE_NONE ||
           gemm_meta.epilogue == LASER_EPILOGUE_RESIDUAL_ADD);
      const bool bf16_skinny_aligned =
          ((reinterpret_cast<uintptr_t>(get_in(0)) & 15) == 0) &&
          ((reinterpret_cast<uintptr_t>(get_in(1)) & 15) == 0) &&
          ((reinterpret_cast<uintptr_t>(get_out(0)) & 3) == 0) &&
          (bias_p == nullptr || (reinterpret_cast<uintptr_t>(bias_p) & 3) == 0) &&
          (res_p == nullptr || (reinterpret_cast<uintptr_t>(res_p) & 3) == 0);
      if (gemm_meta.quantize_out == 0 && gemm_meta.dtype_out != LASER_DTYPE_FP32 &&
          gemm_meta.M >= 1 && gemm_meta.M <= 32 &&
          gemm_meta.N >= 32 && gemm_meta.N <= 16384 &&
          gemm_meta.K >= 128 && gemm_meta.K <= 4096 &&
          (gemm_meta.N & 31) == 0 && (gemm_meta.K & 127) == 0 &&
          bf16_epi_ok && bf16_skinny_aligned) {
        effective_hit = "laser_curated_bf16_skinny_sm120";
        err = launch_curated_bf16_skinny_sm120(
            get_in(0), get_in(1), bias_p, res_p, get_out(0),
            gemm_meta.M, gemm_meta.N, gemm_meta.K, alpha_v, gemm_meta.use_pdl, stream);
      } else if (gemm_meta.quantize_out == 0 && gemm_meta.dtype_out != LASER_DTYPE_FP32 &&
                 gemm_meta.M >= 1 && gemm_meta.M <= 32 &&
                 (gemm_meta.epilogue == LASER_EPILOGUE_SWIGLU || gemm_meta.epilogue == LASER_EPILOGUE_GEGLU) &&
                 (gemm_meta.N & 63) == 0 && (gemm_meta.K & 255) == 0 &&
                 bf16_skinny_aligned && gemm_meta.has_residual == 0) {
        effective_hit = "laser_curated_bf16_skinny_sm120";
        LaserSkinnyFusedEpilogueC fdesc{};
        fdesc.precision_mode = LASER_PRECISION_BF16;
        fdesc.epilogue = gemm_meta.epilogue;
        fdesc.has_bias = has_bias_f ? 1 : 0;
        fdesc.alpha = alpha_v;
        fdesc.bias = bias_p;
        fdesc.out = get_out(0);
        err = launch_curated_skinny_fused_sm120(
            get_in(0), get_in(1), nullptr, nullptr,
            gemm_meta.M, gemm_meta.N, gemm_meta.K, fdesc, gemm_meta.use_pdl, stream);
      } else if (gemm_meta.quantize_out == 0 && gemm_meta.dtype_out != LASER_DTYPE_FP32 &&
                 gemm_meta.M > 64 &&
                 (gemm_meta.epilogue == LASER_EPILOGUE_SWIGLU || gemm_meta.epilogue == LASER_EPILOGUE_GEGLU) &&
                 (gemm_meta.N & 63) == 0 && (gemm_meta.K & 31) == 0 &&
                 std::fabs(alpha_v - 1.0f) < 1e-6f && gemm_meta.has_residual == 0) {
        effective_hit = "laser_tma_streamk_glu_bf16_sm120";
        err = static_cast<cudaError_t>(laser_curated_tma_streamk_glu_bf16_sm120(
            get_in(0), get_in(1), bias_p, get_out(0),
            gemm_meta.M, gemm_meta.N / 2, gemm_meta.K,
            gemm_meta.epilogue, gemm_meta.use_pdl, stream));
      } else {
        err = launch_cutlass_sm120_uncovered_gemm(
            get_in(0), get_in(1), nullptr, nullptr, bias_p, res_p,
            get_out(0), get_out(1), gemm_meta, stream);
      }
    }
  } else if (kernel_id == "laser_gated_deltanet_rec_sm120") {
    if (inputs.size() < 3 || outputs.empty()) {
      throw std::invalid_argument("laser_gated_deltanet_rec_sm120 requires >=3 inputs (q,k,v) and >=1 output");
    }
    if (meta.seq_len > 1 && meta.d_k == 128 && meta.d_v == 128 && inputs.size() >= 5) {
      effective_hit = "laser_curated_gdn_chunk32_sm120";
      const float gdn_scale =
          (meta.scale > 0.0f) ? meta.scale : (1.0f / std::sqrt(static_cast<float>(meta.d_k)));
      err = launch_curated_gdn_chunk32_sm120(
          get_in(0), get_in(1), get_in(2), get_in(3), get_in(4), get_in(5),
          get_out(0), get_out(1),
          static_cast<int>(meta.batch), meta.seq_len, meta.h_k, meta.h_v,
          meta.d_k, meta.d_v, gdn_scale, meta.use_qk_l2norm, meta.use_g,
          meta.use_beta_sigmoid, meta.store_final_state, 0, meta.use_pdl, stream);
    } else {
      err = launch_laser_gated_deltanet_rec_sm120(
          get_in(0), get_in(1), get_in(2), get_in(3), get_in(4), get_in(5),
          get_out(0), get_out(1), meta, stream);
    }
  } else if (kernel_id == "laser_action_megakernel_pdl_sm120" || kernel_id == "flashrt_pdl_fused_step_sm120") {
    if (inputs.size() < 3 || outputs.empty()) {
      throw std::invalid_argument(kernel_id + " requires 3 inputs (x_in, cond, step_descs) and >=1 output");
    }
    err = launch_laser_action_megakernel_pdl_sm120(
        get_in(0), get_in(1),
        static_cast<const ActionStepDesc*>(get_in(2)),
        get_out(0), get_out(1), meta, stream);
  } else if (kernel_id == "laser_action_loop_sm120") {
    if (inputs.empty() || outputs.empty()) {
      throw std::invalid_argument("laser_action_loop_sm120 requires >=1 input (bytecode_buf) and >=1 output");
    }
    const uint32_t num_ops = (meta.dims[0] > 0)
                                 ? static_cast<uint32_t>(meta.dims[0])
                                 : static_cast<uint32_t>(std::max(1, meta.num_layers) * std::max(1, meta.num_steps));
    ActionPtrTable tbl{};
    tbl.ptrs[LASER_ACTION_SLOT_BYTECODE] = static_cast<uint64_t>(inputs[0]);
    const bool last_out_is_scratch = (meta.tile_config == 1 && outputs.size() > 1);
    const size_t n_in = std::min<size_t>(inputs.size() - 1, 256);
    const size_t n_out = std::min<size_t>(last_out_is_scratch ? (outputs.size() - 1) : outputs.size(), 30);
    for (size_t i = 0; i < n_in; ++i) {
      tbl.ptrs[LASER_ACTION_SLOT_IN_BASE + i] = static_cast<uint64_t>(inputs[1 + i]);
    }
    for (size_t o = 0; o < n_out; ++o) {
      tbl.ptrs[LASER_ACTION_SLOT_OUT_BASE + o] = static_cast<uint64_t>(outputs[o]);
    }
    if (last_out_is_scratch) {
      tbl.ptrs[LASER_ACTION_SLOT_SCRATCH] = static_cast<uint64_t>(outputs.back());
      tbl.scratch_bytes = (meta.dims[1] > 0) ? static_cast<uint64_t>(meta.dims[1]) : (32ULL * 1024ULL * 1024ULL);
    }
    tbl.num_inputs = static_cast<uint32_t>(n_in);
    tbl.num_outputs = static_cast<uint32_t>(n_out);
    err = launch_laser_action_loop_sm120(
        static_cast<const ActionOpDesc*>(get_in(0)),
        num_ops, tbl, meta, stream);
  } else if (kernel_id == "laser_uint8_image_pack_sm120") {
    if (inputs.empty() || outputs.empty()) {
      throw std::invalid_argument("laser_uint8_image_pack_sm120 requires 1 input and 1 output");
    }
    err = launch_laser_uint8_image_pack_sm120(
        static_cast<const uint8_t*>(get_in(0)),
        get_out(0), meta, stream);
  } else if (kernel_id == "laser_fused_residual_rmsnorm_quant_sm120" ||
             kernel_id == "laser_fused_layernorm_quant_sm120" ||
             kernel_id == "laser_fused_norm_ada_quant_sm120") {
    const bool has_res = (meta.has_residual != 0);
    const bool has_rg = (meta.has_res_gate != 0);
    const bool has_nw = (meta.has_norm_w != 0);
    const bool has_beta = (meta.has_bias != 0);
    const bool has_sc = (meta.has_ada_scale != 0);
    const bool has_sh = (meta.has_ada_shift != 0);
    const int is_ln = (kernel_id == "laser_fused_layernorm_quant_sm120" ||
                       meta.tile_config == 1 || has_beta) ? 1 : 0;
    const size_t min_in = 1u + (has_res ? 1u : 0u) + (has_rg ? 1u : 0u) +
                          (has_nw ? 1u : 0u) + (has_beta ? 1u : 0u) +
                          (has_sc ? 1u : 0u) + (has_sh ? 1u : 0u);
    if (inputs.size() < min_in || outputs.empty()) {
      throw std::invalid_argument(kernel_id + " invalid input/output count");
    }
    size_t idx = 0;
    const void* x_p = get_in(idx++);
    const void* res_p = has_res ? get_in(idx++) : nullptr;
    const void* rg_p = has_rg ? static_cast<const uint16_t*>(get_in(idx++)) + meta.offsets[2] : nullptr;
    const void* gamma_p = has_nw ? get_in(idx++) : nullptr;
    const void* beta_p = has_beta ? get_in(idx++) : nullptr;
    const void* ada_sc_p = has_sc ? static_cast<const uint16_t*>(get_in(idx++)) + meta.offsets[0] : nullptr;
    const void* ada_sh_p = has_sh ? static_cast<const uint16_t*>(get_in(idx++)) + meta.offsets[1] : nullptr;
    const bool is_q = (meta.precision_mode == LASER_PRECISION_MXFP8 ||
                       meta.precision_mode == LASER_PRECISION_NVFP4);
    void* y_p = get_out(0);
    void* sc_p = is_q ? get_out(1) : nullptr;
    void* res_out_p = is_q ? get_out(2) : get_out(1);
    const float eps = (meta.eps > 0.0f) ? meta.eps : 1e-6f;
    const float gs = (meta.global_scale > 0.0f) ? meta.global_scale : 1.0f;
    const int64_t seq_len = (meta.seq_len > 0) ? meta.seq_len : meta.q_tokens;
    const int res_is_f32 = (meta.dtype_out == LASER_DTYPE_FP32) ? 1 : 0;
    const int x_is_f32 = (meta.dtype_in == LASER_DTYPE_FP32) ? 1 : 0;
    const int64_t ada_stride = (meta.dims[0] > meta.K) ? meta.dims[0] : 0;
    err = launch_fused_norm_ada_quant_sm120(
        x_p, res_p, rg_p, gamma_p, beta_p, ada_sc_p, ada_sh_p,
        res_out_p, y_p, sc_p,
        meta.M, meta.K, eps, is_ln, meta.ada_add_one, meta.ada_broadcast, seq_len,
        meta.precision_mode, meta.sf_layout, gs, meta.use_pdl, stream,
        res_is_f32, x_is_f32, ada_stride);
  } else if (kernel_id == "laser_fused_act_quant_sm120") {
    if (inputs.empty() || outputs.empty()) {
      throw std::invalid_argument("laser_fused_act_quant_sm120 requires >=1 input and >=1 output");
    }
    const bool is_q = (meta.precision_mode == LASER_PRECISION_MXFP8 ||
                       meta.precision_mode == LASER_PRECISION_NVFP4);
    const int64_t n_dim = (meta.N > 0) ? meta.N : meta.K;
    const float gs = (meta.global_scale > 0.0f) ? meta.global_scale : 1.0f;
    const void* up_p = (inputs.size() >= 2) ? get_in(1) : nullptr;
    if (meta.act_kind == 0) {
      err = launch_fused_silu_mul_quant_sm120(
          get_in(0), up_p, get_out(0), (is_q ? get_out(1) : nullptr),
          meta.M, n_dim, meta.precision_mode, meta.sf_layout, gs, meta.use_pdl, stream);
    } else {
      const int is_geglu = (meta.act_kind == 2 || meta.tile_config != 0) ? 1 : 0;
      err = launch_fused_gelu_quant_sm120(
          get_in(0), up_p, get_out(0), (is_q ? get_out(1) : nullptr),
          meta.M, n_dim, is_geglu, meta.precision_mode, meta.sf_layout, gs, meta.use_pdl, stream);
    }
  } else if (kernel_id == "laser_fused_silu_mul_quant_sm120") {
    if (inputs.empty() || outputs.empty()) {
      throw std::invalid_argument("laser_fused_silu_mul_quant_sm120 requires >=1 input and >=1 output");
    }
    const bool is_q = (meta.precision_mode == LASER_PRECISION_MXFP8 ||
                       meta.precision_mode == LASER_PRECISION_NVFP4);
    const int64_t n_dim = (meta.N > 0) ? meta.N : meta.K;
    const float gs = (meta.global_scale > 0.0f) ? meta.global_scale : 1.0f;
    err = launch_fused_silu_mul_quant_sm120(
        get_in(0), (inputs.size() >= 2 ? get_in(1) : nullptr),
        get_out(0), (is_q ? get_out(1) : nullptr),
        meta.M, n_dim, meta.precision_mode, meta.sf_layout, gs, meta.use_pdl, stream);
  } else if (kernel_id == "laser_fused_gelu_quant_sm120") {
    if (inputs.empty() || outputs.empty()) {
      throw std::invalid_argument("laser_fused_gelu_quant_sm120 requires >=1 input and >=1 output");
    }
    const bool is_q = (meta.precision_mode == LASER_PRECISION_MXFP8 ||
                       meta.precision_mode == LASER_PRECISION_NVFP4);
    const int64_t n_dim = (meta.N > 0) ? meta.N : meta.K;
    const float gs = (meta.global_scale > 0.0f) ? meta.global_scale : 1.0f;
    err = launch_fused_gelu_quant_sm120(
        get_in(0), (inputs.size() >= 2 ? get_in(1) : nullptr),
        get_out(0), (is_q ? get_out(1) : nullptr),
        meta.M, n_dim, meta.tile_config, meta.precision_mode, meta.sf_layout, gs, meta.use_pdl, stream);
  } else if (kernel_id == "laser_fused_qkv_rope_split_sm120") {
    if (inputs.size() < 3 || outputs.size() < 3) {
      throw std::invalid_argument("laser_fused_qkv_rope_split_sm120 requires >=3 inputs and 3 outputs");
    }
    const int64_t B = (meta.batch > 0) ? meta.batch : 1;
    const int64_t S = (meta.seq_len > 0) ? meta.seq_len : meta.q_tokens;
    const int cos_sin_is_batched = (meta.causal & 1);
    const int cos_sin_full_dim = ((meta.causal >> 1) & 1);
    const float eps = (meta.eps > 0.0f) ? meta.eps : 1e-6f;
    const bool has_bias = (meta.has_bias != 0);
    const bool has_qk = (meta.has_qk_norm > 0) ||
                        (meta.has_qk_norm < 0 && inputs.size() >= (5u + (has_bias ? 1u : 0u)));
    size_t idx = 3;
    const void* q_norm_w = has_qk ? get_in(idx++) : nullptr;
    const void* k_norm_w = has_qk ? get_in(idx++) : nullptr;
    const void* qkv_bias = has_bias ? get_in(idx++) : nullptr;
    const int layout_bhsd = (meta.layout_bhsd >= 0) ? meta.layout_bhsd : 1;
    err = launch_fused_qkv_rope_split_sm120(
        get_in(0), get_in(1), get_in(2), q_norm_w, k_norm_w,
        get_out(0), get_out(1), get_out(2),
        B, S, meta.q_heads, meta.kv_heads, meta.head_dim,
        cos_sin_is_batched, cos_sin_full_dim, eps, meta.use_pdl, stream,
        meta.d_rot, qkv_bias, layout_bhsd, meta.kv_seq_offset, meta.kv_seq_stride);
  } else if (kernel_id == "laser_patch_conv_sm120") {
    if (inputs.size() < 2 || outputs.empty()) {
      throw std::invalid_argument("laser_patch_conv_sm120 requires >=2 inputs and 1 output");
    }
    size_t idx = 2;
    const void* bias_p = (meta.has_bias != 0 && idx < inputs.size()) ? get_in(idx++) : nullptr;
    const void* pos_p = (meta.has_residual != 0 && idx < inputs.size()) ? get_in(idx++) : nullptr;
    err = launch_laser_patch_conv_sm120(
        get_in(0), get_in(1), bias_p, pos_p, get_out(0), meta, stream);
  } else if (kernel_id == "laser_gather_embed_sm120") {
    if (inputs.empty() || outputs.empty()) {
      throw std::invalid_argument("laser_gather_embed_sm120 requires >=1 input and 1 output");
    }
    const void* idx_p = (inputs.size() >= 2) ? get_in(1) : nullptr;
    err = launch_laser_gather_embed_sm120(
        get_in(0), idx_p, get_out(0), meta, stream);
  } else if (kernel_id == "laser_transpose_nd_sm120") {
    if (inputs.empty() || outputs.empty()) {
      throw std::invalid_argument("laser_transpose_nd_sm120 requires >=1 input and 1 output");
    }
    const void* bias_p = ((meta.has_bias != 0 || inputs.size() >= 2) && inputs.size() >= 2)
                             ? get_in(1)
                             : nullptr;
    err = launch_laser_transpose_nd_sm120(
        get_in(0), bias_p, get_out(0), meta, stream);
  } else if (kernel_id == "laser_slice_insert_pad_sm120") {
    if (inputs.empty() || outputs.empty()) {
      throw std::invalid_argument("laser_slice_insert_pad_sm120 requires >=1 input and 1 output");
    }
    std::vector<const void*> in_ptrs(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) in_ptrs[i] = get_in(i);
    err = launch_laser_slice_insert_pad_sm120(
        in_ptrs.data(), in_ptrs.size(), get_out(0), meta, stream);
  } else if (kernel_id == "laser_elem_generic_sm120") {
    if (inputs.empty() || outputs.empty()) {
      throw std::invalid_argument("laser_elem_generic_sm120 requires >=1 input and 1 output");
    }
    std::vector<const void*> in_ptrs(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) in_ptrs[i] = get_in(i);
    err = launch_laser_elem_generic_sm120(
        in_ptrs.data(), in_ptrs.size(), get_out(0), meta, stream);
  } else if (kernel_id == "laser_reduce_generic_sm120") {
    if (inputs.empty() || outputs.empty()) {
      throw std::invalid_argument("laser_reduce_generic_sm120 requires >=1 input and 1 output");
    }
    std::vector<const void*> in_ptrs(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) in_ptrs[i] = get_in(i);
    err = launch_laser_reduce_generic_sm120(
        in_ptrs.data(), in_ptrs.size(), get_out(0), meta, stream);
  } else if (kernel_id == "laser_curated_w4a16_skinny_sm120") {
    const bool hb = (meta.has_bias != 0);
    const float alpha_v = (meta.alpha != 0.0f ? meta.alpha : 1.0f);
    const float gs_v = (meta.global_scale > 0.0f ? meta.global_scale : 1.0f);
    const bool is_fused_w4 =
        (meta.epilogue == LASER_EPILOGUE_SWIGLU || meta.epilogue == LASER_EPILOGUE_GEGLU ||
         meta.epilogue == LASER_EPILOGUE_RES_RMSNORM || meta.epilogue == LASER_EPILOGUE_RES_ADARMS ||
         (meta.epilogue == LASER_EPILOGUE_RMSNORM && meta.M <= 64));
    if (is_fused_w4 && meta.M >= 1 && meta.M <= 64 && meta.dtype_out != LASER_DTYPE_FP32) {
      size_t idx = 3;
      const void* bias_p = (hb && idx < inputs.size()) ? get_in(idx++) : nullptr;
      const void* res_p = (meta.has_residual != 0 && idx < inputs.size()) ? get_in(idx++) : nullptr;
      const void* rg_p = (meta.has_res_gate != 0 && idx < inputs.size())
                             ? (static_cast<const uint16_t*>(get_in(idx++)) + meta.offsets[2])
                             : nullptr;
      const bool leg_rmsnw = (meta.epilogue == LASER_EPILOGUE_RMSNORM && meta.has_norm_w == 0 &&
                              meta.has_residual == 0 && idx < inputs.size());
      const void* nw_p = ((meta.has_norm_w != 0 || leg_rmsnw) && idx < inputs.size()) ? get_in(idx++) : nullptr;
      const void* asc_p = (meta.has_ada_scale != 0 && idx < inputs.size())
                              ? (static_cast<const uint16_t*>(get_in(idx++)) + meta.offsets[0])
                              : nullptr;
      const void* ash_p = (meta.has_ada_shift != 0 && idx < inputs.size())
                              ? (static_cast<const uint16_t*>(get_in(idx++)) + meta.offsets[1])
                              : nullptr;
      const bool quant_mx = (meta.quantize_out == LASER_PRECISION_MXFP8);
      const bool is_glu = (meta.epilogue == LASER_EPILOGUE_SWIGLU || meta.epilogue == LASER_EPILOGUE_GEGLU);
      LaserSkinnyFusedEpilogueC fdesc{};
      fdesc.precision_mode = LASER_PRECISION_NVFP4;
      fdesc.mxfp8_inputs = 0;
      fdesc.epilogue = meta.epilogue;
      fdesc.quantize_out = meta.quantize_out;
      fdesc.sf_layout = meta.sf_layout;
      fdesc.has_bias = (bias_p != nullptr) ? 1 : 0;
      fdesc.has_residual = (res_p != nullptr) ? 1 : 0;
      fdesc.has_res_gate = (rg_p != nullptr) ? 1 : 0;
      fdesc.has_norm_w = (nw_p != nullptr) ? 1 : 0;
      fdesc.has_ada_scale = (asc_p != nullptr) ? 1 : 0;
      fdesc.has_ada_shift = (ash_p != nullptr) ? 1 : 0;
      fdesc.ada_add_one = meta.ada_add_one;
      fdesc.ada_broadcast = meta.ada_broadcast;
      fdesc.ada_stride = (meta.dims[0] > meta.N) ? meta.dims[0] : 0;
      fdesc.alpha = alpha_v;
      fdesc.global_scale = gs_v;
      fdesc.eps = (meta.eps > 0.0f) ? meta.eps : 1e-6f;
      fdesc.bias = bias_p;
      fdesc.residual = res_p;
      fdesc.res_gate = rg_p;
      fdesc.norm_w = nw_p;
      fdesc.ada_scale = asc_p;
      fdesc.ada_shift = ash_p;
      fdesc.out = get_out(0);
      fdesc.out_scale = quant_mx ? get_out(1) : nullptr;
      fdesc.res_out = is_glu ? nullptr
                             : (quant_mx ? (outputs.size() >= 3 ? get_out(2) : nullptr)
                                         : (outputs.size() >= 2 ? get_out(1) : nullptr));
      err = launch_curated_skinny_fused_sm120(
          get_in(0), get_in(1), nullptr, get_in(2),
          meta.M, meta.N, meta.K, fdesc, meta.use_pdl, stream);
    } else {
    const void* bias_p = hb ? get_in(3) : nullptr;
    const void* res_p = (meta.has_residual != 0) ? get_in(hb ? 4 : 3) : nullptr;
    const bool skinny_epi_ok =
        (meta.epilogue == LASER_EPILOGUE_NONE ||
         meta.epilogue == LASER_EPILOGUE_RESIDUAL_ADD ||
         meta.epilogue == LASER_EPILOGUE_GELU ||
         meta.epilogue == LASER_EPILOGUE_SILU);
    const bool aligned_fast_ptrs =
        ((reinterpret_cast<uintptr_t>(get_in(0)) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(get_in(1)) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(get_out(0)) & 3) == 0) &&
        (bias_p == nullptr || (reinterpret_cast<uintptr_t>(bias_p) & 3) == 0) &&
        (res_p == nullptr || (reinterpret_cast<uintptr_t>(res_p) & 3) == 0);
    const bool can_skinny_w4 =
        (meta.dtype_out != LASER_DTYPE_FP32 &&
         meta.M >= 1 && skinny_epi_ok && aligned_fast_ptrs &&
         (meta.N & 31) == 0 && (meta.K & 127) == 0);
    const bool prefer_m16_w4a16 =
        (!can_skinny_w4 && meta.M > 8 && meta.M <= 64 &&
         meta.N >= 64 && meta.K >= 256 && (meta.K & 63) == 0 && (meta.N & 15) == 0 &&
         skinny_epi_ok &&
         ((reinterpret_cast<uintptr_t>(get_in(0)) & 15) == 0) &&
         ((reinterpret_cast<uintptr_t>(get_in(1)) & 15) == 0));
    if (prefer_m16_w4a16) {
      KernelShapeMeta gemm_meta = meta;
      gemm_meta.precision_mode = LASER_PRECISION_NVFP4;
      gemm_meta.mxfp8_inputs = 0;
      gemm_meta.block_size = 16;
      gemm_meta.alpha = alpha_v;
      gemm_meta.global_scale = gs_v;
      effective_hit = "laser_nvfp4_epilogue_gemm_sm120";
      err = launch_cutlass_sm120_uncovered_gemm(
          get_in(0), get_in(1), nullptr, get_in(2), bias_p, res_p,
          get_out(0), nullptr, gemm_meta, stream);
    } else {
      err = launch_curated_w4a16_skinny_epi_sm120(
          get_in(0), get_in(1), get_in(2), bias_p, res_p, get_out(0),
          meta.M, meta.N, meta.K, alpha_v * gs_v,
          meta.sf_layout, meta.epilogue, meta.use_pdl, stream);
    }
    }
  } else if (kernel_id == "laser_curated_w8a16_skinny_sm120") {
    const bool hb = (meta.has_bias != 0);
    const int w_fmt = (meta.precision_mode == LASER_PRECISION_INT8)
        ? ((meta.block_size == 0 && meta.op_kind == 3)
               ? LASER_W8_FMT_INT8
               : ((meta.op_kind == 2) ? LASER_W8_FMT_INT8_B32_E8M0 : LASER_W8_FMT_INT8_B32))
        : ((meta.precision_mode == LASER_PRECISION_FP8) ? LASER_W8_FMT_FP8 : LASER_W8_FMT_MXFP8);
    const bool is_fused_w8 =
        ((w_fmt == LASER_W8_FMT_MXFP8 || w_fmt == LASER_W8_FMT_INT8_B32) &&
         (meta.epilogue == LASER_EPILOGUE_SWIGLU || meta.epilogue == LASER_EPILOGUE_GEGLU ||
          meta.epilogue == LASER_EPILOGUE_RES_RMSNORM || meta.epilogue == LASER_EPILOGUE_RES_ADARMS ||
          (meta.epilogue == LASER_EPILOGUE_RMSNORM && meta.M <= 64)));
    if (is_fused_w8 && meta.M >= 1 && meta.M <= 64 && meta.dtype_out != LASER_DTYPE_FP32) {
      size_t idx = 3;
      const void* bias_p = (hb && idx < inputs.size()) ? get_in(idx++) : nullptr;
      const void* res_p = (meta.has_residual != 0 && idx < inputs.size()) ? get_in(idx++) : nullptr;
      const void* rg_p = (meta.has_res_gate != 0 && idx < inputs.size())
                             ? (static_cast<const uint16_t*>(get_in(idx++)) + meta.offsets[2])
                             : nullptr;
      const bool leg_rmsnw = (meta.epilogue == LASER_EPILOGUE_RMSNORM && meta.has_norm_w == 0 &&
                              meta.has_residual == 0 && idx < inputs.size());
      const void* nw_p = ((meta.has_norm_w != 0 || leg_rmsnw) && idx < inputs.size()) ? get_in(idx++) : nullptr;
      const void* asc_p = (meta.has_ada_scale != 0 && idx < inputs.size())
                              ? (static_cast<const uint16_t*>(get_in(idx++)) + meta.offsets[0])
                              : nullptr;
      const void* ash_p = (meta.has_ada_shift != 0 && idx < inputs.size())
                              ? (static_cast<const uint16_t*>(get_in(idx++)) + meta.offsets[1])
                              : nullptr;
      const bool quant_mx = (meta.quantize_out == LASER_PRECISION_MXFP8);
      const bool is_glu = (meta.epilogue == LASER_EPILOGUE_SWIGLU || meta.epilogue == LASER_EPILOGUE_GEGLU);
      LaserSkinnyFusedEpilogueC fdesc{};
      fdesc.precision_mode = LASER_PRECISION_MXFP8;
      fdesc.mxfp8_inputs = 0;
      fdesc.epilogue = meta.epilogue;
      fdesc.quantize_out = meta.quantize_out;
      fdesc.sf_layout = meta.sf_layout;
      fdesc.has_bias = (bias_p != nullptr) ? 1 : 0;
      fdesc.has_residual = (res_p != nullptr) ? 1 : 0;
      fdesc.has_res_gate = (rg_p != nullptr) ? 1 : 0;
      fdesc.has_norm_w = (nw_p != nullptr) ? 1 : 0;
      fdesc.has_ada_scale = (asc_p != nullptr) ? 1 : 0;
      fdesc.has_ada_shift = (ash_p != nullptr) ? 1 : 0;
      fdesc.ada_add_one = meta.ada_add_one;
      fdesc.ada_broadcast = meta.ada_broadcast;
      fdesc.ada_stride = (meta.dims[0] > meta.N) ? meta.dims[0] : 0;
      fdesc.alpha = (meta.alpha != 0.0f ? meta.alpha : 1.0f);
      fdesc.global_scale = 1.0f;
      fdesc.eps = (meta.eps > 0.0f) ? meta.eps : 1e-6f;
      fdesc.bias = bias_p;
      fdesc.residual = res_p;
      fdesc.res_gate = rg_p;
      fdesc.norm_w = nw_p;
      fdesc.ada_scale = asc_p;
      fdesc.ada_shift = ash_p;
      fdesc.out = get_out(0);
      fdesc.out_scale = quant_mx ? get_out(1) : nullptr;
      fdesc.res_out = is_glu ? nullptr
                             : (quant_mx ? (outputs.size() >= 3 ? get_out(2) : nullptr)
                                         : (outputs.size() >= 2 ? get_out(1) : nullptr));
      err = launch_curated_skinny_fused_sm120(
          get_in(0), get_in(1), nullptr, get_in(2),
          meta.M, meta.N, meta.K, fdesc, meta.use_pdl, stream);
    } else {
    const void* bias_p = hb ? get_in(3) : nullptr;
    const void* res_p = (meta.has_residual != 0) ? get_in(hb ? 4 : 3) : nullptr;
    const bool skinny_epi_ok =
        (meta.epilogue == LASER_EPILOGUE_NONE ||
         meta.epilogue == LASER_EPILOGUE_RESIDUAL_ADD ||
         meta.epilogue == LASER_EPILOGUE_GELU ||
         meta.epilogue == LASER_EPILOGUE_SILU);
    const bool aligned_fast_ptrs =
        ((reinterpret_cast<uintptr_t>(get_in(0)) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(get_in(1)) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(get_out(0)) & 3) == 0) &&
        (bias_p == nullptr || (reinterpret_cast<uintptr_t>(bias_p) & 3) == 0) &&
        (res_p == nullptr || (reinterpret_cast<uintptr_t>(res_p) & 3) == 0);
    const bool can_skinny_w8 =
        (meta.dtype_out != LASER_DTYPE_FP32 &&
         w_fmt == LASER_W8_FMT_MXFP8 && meta.M >= 1 &&
         skinny_epi_ok && aligned_fast_ptrs &&
         (meta.N & 31) == 0 && (meta.K & 127) == 0);
    const bool prefer_m16_w8a16 =
        (!can_skinny_w8 && w_fmt == LASER_W8_FMT_MXFP8 && meta.M > 8 && meta.M <= 64 &&
         meta.N >= 64 && meta.K >= 256 && (meta.K & 63) == 0 && (meta.N & 15) == 0 &&
         skinny_epi_ok &&
         ((reinterpret_cast<uintptr_t>(get_in(0)) & 15) == 0) &&
         ((reinterpret_cast<uintptr_t>(get_in(1)) & 15) == 0));
    if (prefer_m16_w8a16) {
      KernelShapeMeta gemm_meta = meta;
      gemm_meta.precision_mode = LASER_PRECISION_MXFP8;
      gemm_meta.mxfp8_inputs = 0;
      gemm_meta.block_size = 32;
      if (gemm_meta.alpha == 0.0f) gemm_meta.alpha = 1.0f;
      effective_hit = "laser_mxfp8_epilogue_gemm_sm120";
      err = launch_cutlass_sm120_uncovered_gemm(
          get_in(0), get_in(1), nullptr, get_in(2), bias_p, res_p,
          get_out(0), nullptr, gemm_meta, stream);
    } else {
      err = launch_curated_w8a16_skinny_epi_sm120(
          get_in(0), get_in(1), get_in(2), bias_p, res_p, get_out(0),
          meta.M, meta.N, meta.K, w_fmt, (meta.alpha != 0.0f ? meta.alpha : 1.0f),
          meta.sf_layout, meta.epilogue, meta.use_pdl, stream);
    }
    }
  } else if (kernel_id == "laser_curated_bf16_skinny_sm120") {
    const bool hb = (meta.has_bias != 0);
    const float alpha_v = (meta.alpha != 0.0f ? meta.alpha : 1.0f);
    const bool is_fused_bf16 =
        (meta.epilogue == LASER_EPILOGUE_SWIGLU || meta.epilogue == LASER_EPILOGUE_GEGLU ||
         meta.epilogue == LASER_EPILOGUE_RES_RMSNORM || meta.epilogue == LASER_EPILOGUE_RES_ADARMS ||
         (meta.epilogue == LASER_EPILOGUE_RMSNORM && meta.M <= 64));
    if (is_fused_bf16 && meta.M >= 1 && meta.M <= 64 && meta.dtype_out != LASER_DTYPE_FP32) {
      size_t idx = 2;
      const void* bias_p = (hb && idx < inputs.size()) ? get_in(idx++) : nullptr;
      const void* res_p = (meta.has_residual != 0 && idx < inputs.size()) ? get_in(idx++) : nullptr;
      const void* rg_p = (meta.has_res_gate != 0 && idx < inputs.size())
                             ? (static_cast<const uint16_t*>(get_in(idx++)) + meta.offsets[2])
                             : nullptr;
      const bool leg_rmsnw = (meta.epilogue == LASER_EPILOGUE_RMSNORM && meta.has_norm_w == 0 &&
                              meta.has_residual == 0 && idx < inputs.size());
      const void* nw_p = ((meta.has_norm_w != 0 || leg_rmsnw) && idx < inputs.size()) ? get_in(idx++) : nullptr;
      const void* asc_p = (meta.has_ada_scale != 0 && idx < inputs.size())
                              ? (static_cast<const uint16_t*>(get_in(idx++)) + meta.offsets[0])
                              : nullptr;
      const void* ash_p = (meta.has_ada_shift != 0 && idx < inputs.size())
                              ? (static_cast<const uint16_t*>(get_in(idx++)) + meta.offsets[1])
                              : nullptr;
      const bool quant_mx = (meta.quantize_out == LASER_PRECISION_MXFP8);
      const bool is_glu = (meta.epilogue == LASER_EPILOGUE_SWIGLU || meta.epilogue == LASER_EPILOGUE_GEGLU);
      LaserSkinnyFusedEpilogueC fdesc{};
      fdesc.precision_mode = LASER_PRECISION_BF16;
      fdesc.mxfp8_inputs = 0;
      fdesc.epilogue = meta.epilogue;
      fdesc.quantize_out = meta.quantize_out;
      fdesc.sf_layout = meta.sf_layout;
      fdesc.has_bias = (bias_p != nullptr) ? 1 : 0;
      fdesc.has_residual = (res_p != nullptr) ? 1 : 0;
      fdesc.has_res_gate = (rg_p != nullptr) ? 1 : 0;
      fdesc.has_norm_w = (nw_p != nullptr) ? 1 : 0;
      fdesc.has_ada_scale = (asc_p != nullptr) ? 1 : 0;
      fdesc.has_ada_shift = (ash_p != nullptr) ? 1 : 0;
      fdesc.ada_add_one = meta.ada_add_one;
      fdesc.ada_broadcast = meta.ada_broadcast;
      fdesc.ada_stride = (meta.dims[0] > meta.N) ? meta.dims[0] : 0;
      fdesc.alpha = alpha_v;
      fdesc.global_scale = 1.0f;
      fdesc.eps = (meta.eps > 0.0f) ? meta.eps : 1e-6f;
      fdesc.bias = bias_p;
      fdesc.residual = res_p;
      fdesc.res_gate = rg_p;
      fdesc.norm_w = nw_p;
      fdesc.ada_scale = asc_p;
      fdesc.ada_shift = ash_p;
      fdesc.out = get_out(0);
      fdesc.out_scale = quant_mx ? get_out(1) : nullptr;
      fdesc.res_out = is_glu ? nullptr
                             : (quant_mx ? (outputs.size() >= 3 ? get_out(2) : nullptr)
                                         : (outputs.size() >= 2 ? get_out(1) : nullptr));
      err = launch_curated_skinny_fused_sm120(
          get_in(0), get_in(1), nullptr, nullptr,
          meta.M, meta.N, meta.K, fdesc, meta.use_pdl, stream);
    } else {
      const void* bias_p = hb ? get_in(2) : nullptr;
      const void* res_p = (meta.has_residual != 0) ? get_in(hb ? 3 : 2) : nullptr;
      err = launch_curated_bf16_skinny_sm120(
          get_in(0), get_in(1), bias_p, res_p, get_out(0),
          meta.M, meta.N, meta.K, alpha_v, meta.use_pdl, stream);
    }
  } else if (kernel_id == "laser_curated_midm_gemm_sm120" ||
             kernel_id == "laser_curated_largem_gemm_sm120") {
    const bool hb = (meta.has_bias != 0);
    const bool is_bf16 = (meta.precision_mode == LASER_PRECISION_BF16);
    const bool is_w_only = (!is_bf16 && meta.mxfp8_inputs == 0 &&
                            (meta.precision_mode == LASER_PRECISION_MXFP8 ||
                             meta.precision_mode == LASER_PRECISION_NVFP4 ||
                             meta.precision_mode == LASER_PRECISION_INT8));
    const void* sfa_p = (is_bf16 || is_w_only) ? nullptr : get_in(2);
    const void* sfb_p = is_bf16 ? nullptr : (is_w_only ? get_in(2) : get_in(3));
    const size_t opt_base = is_bf16 ? 2u : (is_w_only ? 3u : 4u);
    const float alpha_v = (meta.alpha != 0.0f) ? meta.alpha : 1.0f;
    const bool is_fused_skinny_epi =
        (meta.epilogue == LASER_EPILOGUE_SWIGLU || meta.epilogue == LASER_EPILOGUE_GEGLU ||
         meta.epilogue == LASER_EPILOGUE_RES_RMSNORM || meta.epilogue == LASER_EPILOGUE_RES_ADARMS ||
         (meta.epilogue == LASER_EPILOGUE_RMSNORM && meta.M <= 64));
    if (is_fused_skinny_epi && meta.M >= 1 && meta.M <= 64 && meta.dtype_out != LASER_DTYPE_FP32) {
      size_t idx = opt_base;
      const void* bias_p = (hb && idx < inputs.size()) ? get_in(idx++) : nullptr;
      const void* res_p = (meta.has_residual != 0 && idx < inputs.size()) ? get_in(idx++) : nullptr;
      const void* rg_p = (meta.has_res_gate != 0 && idx < inputs.size())
                             ? (static_cast<const uint16_t*>(get_in(idx++)) + meta.offsets[2])
                             : nullptr;
      const bool legacy_rmsnorm_w =
          (meta.epilogue == LASER_EPILOGUE_RMSNORM && meta.has_norm_w == 0 &&
           meta.has_residual == 0 && idx < inputs.size());
      const void* nw_p = ((meta.has_norm_w != 0 || legacy_rmsnorm_w) && idx < inputs.size())
                             ? get_in(idx++)
                             : nullptr;
      const void* asc_p = (meta.has_ada_scale != 0 && idx < inputs.size())
                              ? (static_cast<const uint16_t*>(get_in(idx++)) + meta.offsets[0])
                              : nullptr;
      const void* ash_p = (meta.has_ada_shift != 0 && idx < inputs.size())
                              ? (static_cast<const uint16_t*>(get_in(idx++)) + meta.offsets[1])
                              : nullptr;
      const bool quant_mx = (meta.quantize_out == LASER_PRECISION_MXFP8);
      const bool is_glu = (meta.epilogue == LASER_EPILOGUE_SWIGLU || meta.epilogue == LASER_EPILOGUE_GEGLU);
      LaserSkinnyFusedEpilogueC fdesc{};
      fdesc.precision_mode = meta.precision_mode;
      fdesc.mxfp8_inputs = is_w_only ? 0 : meta.mxfp8_inputs;
      fdesc.epilogue = meta.epilogue;
      fdesc.quantize_out = meta.quantize_out;
      fdesc.sf_layout = meta.sf_layout;
      fdesc.has_bias = (bias_p != nullptr) ? 1 : 0;
      fdesc.has_residual = (res_p != nullptr) ? 1 : 0;
      fdesc.has_res_gate = (rg_p != nullptr) ? 1 : 0;
      fdesc.has_norm_w = (nw_p != nullptr) ? 1 : 0;
      fdesc.has_ada_scale = (asc_p != nullptr) ? 1 : 0;
      fdesc.has_ada_shift = (ash_p != nullptr) ? 1 : 0;
      fdesc.ada_add_one = meta.ada_add_one;
      fdesc.ada_broadcast = meta.ada_broadcast;
      fdesc.ada_stride = (meta.dims[0] > meta.N) ? meta.dims[0] : 0;
      fdesc.alpha = alpha_v;
      fdesc.global_scale = (meta.global_scale > 0.0f) ? meta.global_scale : 1.0f;
      fdesc.eps = (meta.eps > 0.0f) ? meta.eps : 1e-6f;
      fdesc.bias = bias_p;
      fdesc.residual = res_p;
      fdesc.res_gate = rg_p;
      fdesc.norm_w = nw_p;
      fdesc.ada_scale = asc_p;
      fdesc.ada_shift = ash_p;
      fdesc.out = get_out(0);
      fdesc.out_scale = quant_mx ? get_out(1) : nullptr;
      fdesc.res_out = is_glu ? nullptr
                             : (quant_mx ? (outputs.size() >= 3 ? get_out(2) : nullptr)
                                         : (outputs.size() >= 2 ? get_out(1) : nullptr));
      err = launch_curated_skinny_fused_sm120(
          get_in(0), get_in(1), sfa_p, sfb_p,
          meta.M, meta.N, meta.K, fdesc, meta.use_pdl, stream);
    } else {
      const void* bias_p = hb ? get_in(opt_base) : nullptr;
      const void* res_p = (meta.has_residual != 0) ? get_in(opt_base + (hb ? 1u : 0u)) : nullptr;
      const bool unit_alpha = (std::fabs(alpha_v - 1.0f) < 1e-6f);
      const bool needs_uncovered_epi =
          (meta.epilogue == LASER_EPILOGUE_GELU || meta.epilogue == LASER_EPILOGUE_SILU ||
           meta.epilogue == LASER_EPILOGUE_RMSNORM || meta.dtype_out == LASER_DTYPE_FP32);
      const bool defer_cublaslt_mx =
          (meta.precision_mode == LASER_PRECISION_MXFP8 && !is_w_only && meta.M > 64 &&
           inputs.size() >= 4 && sfa_p != nullptr && sfb_p != nullptr &&
           unit_alpha && meta.epilogue != LASER_EPILOGUE_RMSNORM);
      const bool defer_cublaslt_bf16 =
          (is_bf16 && (meta.M > 32 || needs_uncovered_epi ||
                       meta.N < 32 || meta.K < 128 || meta.K > 4096 ||
                       (meta.N & 31) != 0 || (meta.K & 127) != 0));
      if (meta.precision_mode == LASER_PRECISION_INT8 && is_w_only &&
          meta.dtype_out != LASER_DTYPE_FP32 &&
          (meta.epilogue == LASER_EPILOGUE_NONE || meta.epilogue == LASER_EPILOGUE_RESIDUAL_ADD ||
           meta.epilogue == LASER_EPILOGUE_GELU || meta.epilogue == LASER_EPILOGUE_SILU)) {
        const int w_fmt =
            (meta.block_size == 0 && meta.op_kind == 3)
                ? LASER_W8_FMT_INT8
                : ((meta.op_kind == 2) ? LASER_W8_FMT_INT8_B32_E8M0 : LASER_W8_FMT_INT8_B32);
        effective_hit = "laser_curated_w8a16_skinny_sm120";
        err = launch_curated_w8a16_skinny_epi_sm120(
            get_in(0), get_in(1), sfb_p, bias_p, res_p, get_out(0),
            meta.M, meta.N, meta.K, w_fmt, alpha_v, meta.sf_layout,
            meta.epilogue, meta.use_pdl, stream);
      } else if (needs_uncovered_epi || defer_cublaslt_mx || defer_cublaslt_bf16) {
        KernelShapeMeta gemm_meta = meta;
        gemm_meta.alpha = alpha_v;
        gemm_meta.mxfp8_inputs = (!is_bf16 && !is_w_only) ? 1 : 0;
        gemm_meta.block_size = (meta.precision_mode == LASER_PRECISION_NVFP4) ? 16 : 32;
        effective_hit = defer_cublaslt_mx
            ? "laser_mxfp8_epilogue_gemm_sm120"
            : "laser_cutlass_sm120_uncovered_gemm";
        err = launch_cutlass_sm120_uncovered_gemm(
            get_in(0), get_in(1), sfa_p, sfb_p, bias_p, res_p,
            get_out(0), nullptr, gemm_meta, stream);
      } else if (is_bf16 && meta.M <= 32) {
        effective_hit = "laser_curated_bf16_skinny_sm120";
        err = launch_curated_bf16_skinny_sm120(
            get_in(0), get_in(1), bias_p, res_p, get_out(0),
            meta.M, meta.N, meta.K, alpha_v, meta.use_pdl, stream);
      } else if (kernel_id == "laser_curated_midm_gemm_sm120") {
        err = launch_curated_midm_gemm_sm120(
            get_in(0), get_in(1), sfa_p, sfb_p, bias_p, res_p,
            get_out(0), meta.M, meta.N, meta.K,
            meta.precision_mode, meta.sf_layout, alpha_v, meta.use_pdl, stream);
      } else {
        err = launch_curated_largem_gemm_sm120(
            get_in(0), get_in(1), sfa_p, sfb_p, bias_p, res_p,
            get_out(0), meta.M, meta.N, meta.K,
            meta.precision_mode, meta.sf_layout, alpha_v, meta.use_pdl, stream);
      }
    }
  } else if (kernel_id == "laser_curated_splitkv_attn_sm120") {
    const float sc = (meta.scale > 0.0f) ? meta.scale : (1.0f / std::sqrt(static_cast<float>(meta.head_dim)));
    const int kvh = (meta.kv_heads > 0) ? meta.kv_heads : meta.q_heads;
    const int lb = (meta.layout_bhsd >= 0) ? meta.layout_bhsd : 0;
    const bool from_qkv = ((meta.op_kind == 1 || meta.op_kind == 2 || meta.op_kind == 3) && inputs.size() >= 4);
    const bool direct_two_seg = (!from_qkv && meta.use_ring_segments != 0 && meta.segments == 2 &&
                                 meta.kv_seq_offset > 0 && inputs.size() >= 5);
    if (from_qkv) {
      const int prefix_len = (meta.kv_seq_offset > 0) ? meta.kv_seq_offset : std::max(0, meta.kv_tokens - meta.q_tokens);
      const bool sep_cos_sin = ((meta.op_kind == 2 || meta.op_kind == 3) && inputs.size() >= 5);
      const int rotate_half = (meta.bcast_mode != 0 || meta.dims[4] != 0 || sep_cos_sin) ? 1 : 0;
      const int cos_sin_full_dim = (meta.dims[5] != 0) ? 1 : 0;
      const int cos_sin_is_batched = (meta.dims[3] != 0 || (meta.batch > 1 && !sep_cos_sin)) ? 1 : 0;
      const int write_kv_cache =
          (meta.op_kind == 3 || (meta.kv_stride > 0 && meta.kv_stride < meta.kv_tokens)) ? 0 : 1;
      const void* rope_a = get_in(1);
      const void* rope_b = sep_cos_sin ? get_in(2) : nullptr;
      void* k_cache = const_cast<void*>(get_in(sep_cos_sin ? 3 : 2));
      void* v_cache = const_cast<void*>(get_in(sep_cos_sin ? 4 : 3));
      const int32_t* pdev = sep_cos_sin
          ? (inputs.size() >= 6 ? static_cast<const int32_t*>(get_in(5)) : nullptr)
          : (inputs.size() >= 5 ? static_cast<const int32_t*>(get_in(4)) : nullptr);
      err = static_cast<cudaError_t>(laser_curated_splitkv_attn_qkv_ex2_sm120(
          get_in(0), rope_a, rope_b, k_cache, v_cache, pdev,
          get_out(0), get_out(1),
          meta.batch, meta.q_tokens, meta.kv_tokens, prefix_len, meta.q_heads, kvh, meta.head_dim,
          meta.kv_stride, meta.causal, meta.window_size, sc, lb, meta.precision_mode,
          rotate_half, cos_sin_full_dim, cos_sin_is_batched, write_kv_cache, meta.use_pdl, stream));
    } else if (direct_two_seg) {
      err = launch_curated_splitkv_attn_ring_sm120(
          get_in(0), const_cast<void*>(get_in(1)), const_cast<void*>(get_in(2)),
          nullptr, nullptr, nullptr,
          get_out(0), get_out(1),
          meta.batch, meta.q_tokens, meta.kv_tokens, meta.q_heads, kvh, meta.head_dim,
          meta.kv_stride, get_in(3), get_in(4), meta.kv_seq_offset, meta.kv_seq_stride,
          meta.causal, meta.window_size, sc, lb, meta.precision_mode, meta.use_pdl, stream);
    } else {
      err = launch_curated_splitkv_attn_ring_sm120(
          get_in(0), const_cast<void*>(get_in(1)), const_cast<void*>(get_in(2)),
          (inputs.size() >= 5 ? get_in(3) : nullptr),
          (inputs.size() >= 5 ? get_in(4) : nullptr),
          (inputs.size() >= 6 ? static_cast<const int32_t*>(get_in(5)) : nullptr),
          get_out(0), get_out(1),
          meta.batch, meta.q_tokens, meta.kv_tokens, meta.q_heads, kvh, meta.head_dim,
          meta.kv_stride, nullptr, nullptr, 0, 0,
          meta.causal, meta.window_size, sc, lb, meta.precision_mode, meta.use_pdl, stream);
    }
  } else if (kernel_id == "laser_curated_prefill_attn_sm120") {
    const float sc = (meta.scale > 0.0f) ? meta.scale : (1.0f / std::sqrt(static_cast<float>(meta.head_dim)));
    const int kvh = (meta.kv_heads > 0) ? meta.kv_heads : meta.q_heads;
    const int lb = (meta.layout_bhsd >= 0) ? meta.layout_bhsd : 0;
    const int amode = (meta.op_kind > 0) ? meta.op_kind : (meta.causal ? LASER_ATTN_CAUSAL_GQA : LASER_ATTN_NONCAUSAL_VIT);
    err = static_cast<cudaError_t>(laser_curated_prefill_attn_ex_sm120(
        get_in(0), get_in(1), get_in(2), get_out(0), get_out(1),
        meta.batch, meta.q_tokens, meta.kv_tokens, meta.q_heads, kvh, meta.head_dim,
        amode, meta.precision_mode, meta.quantize_out, sc, lb, meta.use_pdl, stream));
  } else if (kernel_id == "laser_curated_gdn_chunk32_sm120") {
    const float gsc = (meta.scale > 0.0f) ? meta.scale : (1.0f / std::sqrt(static_cast<float>(meta.d_k)));
    err = launch_curated_gdn_chunk32_sm120(
        get_in(0), get_in(1), get_in(2), get_in(3), get_in(4), get_in(5),
        get_out(0), get_out(1),
        static_cast<int>(meta.batch), meta.seq_len, meta.h_k, meta.h_v,
        meta.d_k, meta.d_v, gsc, meta.use_qk_l2norm, meta.use_g,
        meta.use_beta_sigmoid, meta.store_final_state,
        /*g_is_bf16=*/0,  // decay gate g is always F32 (same as the rec->chunk32 route)
        meta.use_pdl, stream);
  } else if (kernel_id == "laser_curated_causal_conv1d_sm120") {
    const int ch = (meta.out_c > 0) ? meta.out_c : ((meta.K > 0) ? static_cast<int>(meta.K) : meta.hidden_dim);
    const int ks = (meta.kw > 0) ? meta.kw : 4;
    const void* bias_p = (meta.has_bias != 0) ? get_in(2) : nullptr;
    void* state_p = (outputs.size() >= 2) ? get_out(1) : nullptr;
    err = launch_curated_causal_conv1d_sm120(
        get_in(0), get_in(1), bias_p, get_out(0), state_p,
        static_cast<int>(meta.batch), (meta.seq_len > 0 ? meta.seq_len : 1),
        ch, ks, (meta.act_kind == 0 ? 1 : 0), meta.use_pdl, stream);
  } else if (kernel_id == "laser_curated_geglu_quant_sm120") {
    const int64_t n_dim = (meta.N > 0) ? meta.N : meta.K;
    const float gs = (meta.global_scale > 0.0f) ? meta.global_scale : 1.0f;
    err = launch_curated_geglu_quant_sm120(
        get_in(0), (inputs.size() >= 2 ? get_in(1) : nullptr),
        static_cast<const float*>(inputs.size() >= 3 ? get_in(2) : nullptr),
        get_out(0), get_out(1), meta.M, n_dim,
        (meta.act_kind == 2 || meta.tile_config != 0) ? 1 : 0,
        meta.precision_mode, meta.sf_layout, gs, meta.use_pdl, stream);
  } else if (kernel_id == "laser_curated_swiglu_quant_sm120") {
    const int64_t n_dim = (meta.N > 0) ? meta.N : meta.K;
    const float gs = (meta.global_scale > 0.0f) ? meta.global_scale : 1.0f;
    err = launch_curated_swiglu_quant_sm120(
        get_in(0), (inputs.size() >= 2 ? get_in(1) : nullptr),
        get_out(0), get_out(1), meta.M, n_dim,
        (meta.op_kind == 1 ? 1 : 0),
        meta.precision_mode, meta.sf_layout, gs, meta.use_pdl, stream);
  } else if (kernel_id == "laser_curated_res_norm_quant_sm120") {
    const bool has_res = (meta.has_residual != 0);
    const bool has_rg = (meta.has_res_gate != 0);
    const bool has_nw = (meta.has_norm_w != 0);
    const bool has_beta = (meta.has_bias != 0);
    const bool has_sc = (meta.has_ada_scale != 0);
    const bool has_sh = (meta.has_ada_shift != 0);
    size_t idx = 0;
    void* x_p = const_cast<void*>(get_in(idx++));
    const void* res_p = has_res ? get_in(idx++) : nullptr;
    const void* rg_p = has_rg ? static_cast<const uint16_t*>(get_in(idx++)) + meta.offsets[2] : nullptr;
    const void* gw_p = has_nw ? get_in(idx++) : nullptr;
    const void* bt_p = has_beta ? get_in(idx++) : nullptr;
    const void* asc_p = has_sc ? static_cast<const uint16_t*>(get_in(idx++)) + meta.offsets[0] : nullptr;
    const void* ash_p = has_sh ? static_cast<const uint16_t*>(get_in(idx++)) + meta.offsets[1] : nullptr;
    const int nmode = (meta.op_kind > 0) ? meta.op_kind : (has_beta ? LASER_NORM_LAYERNORM : LASER_NORM_RMS);
    const bool is_q = (meta.precision_mode == LASER_PRECISION_MXFP8 || meta.precision_mode == LASER_PRECISION_NVFP4 || meta.precision_mode == LASER_PRECISION_FP8);
    err = launch_curated_res_norm_quant_sm120(
        x_p, res_p, rg_p, gw_p, bt_p, asc_p, ash_p,
        (is_q ? get_out(2) : get_out(1)), get_out(0), (is_q ? get_out(1) : nullptr),
        meta.M, meta.K, nmode, (meta.eps > 0.0f ? meta.eps : 1e-6f),
        meta.ada_add_one, meta.ada_broadcast, (meta.seq_len > 0 ? meta.seq_len : meta.q_tokens),
        (meta.dtype_in == LASER_DTYPE_FP32 ? 1 : 0),
        meta.precision_mode, meta.sf_layout, (meta.global_scale > 0.0f ? meta.global_scale : 1.0f),
        meta.use_pdl, stream);
  } else if (kernel_id == "laser_curated_euler_step_sm120") {
    size_t idx = 0;
    const void* h_p = get_in(idx++);
    const void* w_p = get_in(idx++);
    const void* b_p = (meta.has_bias != 0) ? get_in(idx++) : nullptr;
    const void* nw_p = (meta.has_norm_w != 0) ? get_in(idx++) : nullptr;
    const void* sh_p = (meta.has_ada_shift != 0) ? get_in(idx++) : nullptr;
    const float* x_p = static_cast<const float*>(get_in(idx++));
    err = launch_curated_euler_step_sm120(
        h_p, w_p, b_p, nw_p, sh_p, x_p, static_cast<float*>(get_out(0)),
        nullptr, nullptr, nullptr, nullptr, nullptr,
        static_cast<int>(meta.batch), (meta.seq_len > 0 ? meta.seq_len : 1),
        static_cast<int>(meta.N), static_cast<int>(meta.K),
        meta.op_kind, (meta.eps > 0.0f ? meta.eps : 1e-6f),
        meta.dt, nullptr, 1, 1, 1, 0, meta.use_pdl, stream);
  } else if (kernel_id == "laser_tma_streamk_glu_bf16_sm120") {
    if (inputs.size() < 2 || outputs.empty()) {
      throw std::invalid_argument("laser_tma_streamk_glu_bf16_sm120 requires >=2 inputs (x, w_2n_k) and 1 output");
    }
    const void* bias_p = (meta.has_bias != 0 && inputs.size() >= 3) ? get_in(2) : nullptr;
    const int epi = (meta.epilogue == LASER_EPILOGUE_GEGLU) ? LASER_EPILOGUE_GEGLU : LASER_EPILOGUE_SWIGLU;
    const int64_t h_out = (meta.hidden_dim > 0 && meta.hidden_dim * 2 == meta.N) ? meta.hidden_dim : (meta.N / 2);
    err = static_cast<cudaError_t>(laser_curated_tma_streamk_glu_bf16_sm120(
        get_in(0), get_in(1), bias_p, get_out(0),
        meta.M, h_out, meta.K, epi, meta.use_pdl, stream));
  } else if (kernel_id == "laser_curated_tile_mxfp8_sm120") {
    const int64_t pack_n = (meta.N == 0 && meta.M > 0) ? meta.M : ((meta.M == 0 && meta.N > 0) ? meta.N : 0);
    if (pack_n > 0 && meta.K > 0 && (meta.N == 0 || meta.M == 0)) {
      if (inputs.size() < 2 || outputs.empty()) {
        throw std::invalid_argument("laser_curated_tile_mxfp8_sm120 pack mode requires 2 inputs (w_fp8_nk, sfb) and 1 output");
      }
      const int src_sf = (meta.sf_layout == LASER_SF_NK_TILE256)
                             ? ((meta.op_kind == 1) ? LASER_SF_LINEAR : LASER_SF_SWIZZLED_128X4)
                             : meta.sf_layout;
      err = static_cast<cudaError_t>(laser_pack_mxfp8_nk_tile256_sm120(
          get_in(0), get_in(1), src_sf, get_out(0), pack_n, meta.K,
          static_cast<int>(meta.dims[0]), stream));
    } else {
      // inputs=[a_fp8, w_nk256, sfa_swizzled, (bias), (residual_or_rope)]
      if (inputs.size() < 3 || outputs.empty()) {
        throw std::invalid_argument("laser_curated_tile_mxfp8_sm120 requires >=3 inputs (a, w_nk256, sfa) and >=1 output");
      }
      size_t idx = 3;
      const void* bias_p = (meta.has_bias != 0 && idx < inputs.size()) ? get_in(idx++) : nullptr;
      const void* res_p = (meta.has_residual != 0 && idx < inputs.size()) ? get_in(idx++) : nullptr;
      const float* rope_p = (meta.dims[0] > 0 && idx < inputs.size()) ? static_cast<const float*>(get_in(idx++)) : nullptr;
      err = static_cast<cudaError_t>(laser_curated_tile_mxfp8_sm120(
          get_in(0), get_in(2), get_in(1), bias_p, res_p, rope_p,
          get_out(0), (outputs.size() >= 2 ? get_out(1) : nullptr),
          meta.M, meta.N, meta.K, static_cast<int>(meta.dims[0]),
          meta.epilogue, meta.quantize_out, LASER_SF_NK_TILE256, meta.use_pdl, stream));
    }
  } else if (kernel_id == "laser_pack_mxfp8_nk_tile256_sm120") {
    if (inputs.size() < 2 || outputs.empty()) {
      throw std::invalid_argument("laser_pack_mxfp8_nk_tile256_sm120 requires 2 inputs (w_fp8_nk, sfb) and 1 output");
    }
    const int64_t pack_n = (meta.N > 0) ? meta.N : meta.M;
    const int src_sf = (meta.sf_layout == LASER_SF_NK_TILE256)
                           ? ((meta.op_kind == 1) ? LASER_SF_LINEAR : LASER_SF_SWIZZLED_128X4)
                           : meta.sf_layout;
    err = static_cast<cudaError_t>(laser_pack_mxfp8_nk_tile256_sm120(
        get_in(0), get_in(1), src_sf, get_out(0), pack_n, meta.K,
        static_cast<int>(meta.dims[0]), stream));
  } else if (kernel_id == "laser_pack_nvfp4_nk_tile_sm120") {
    if (inputs.size() < 2 || outputs.empty()) {
      throw std::invalid_argument("laser_pack_nvfp4_nk_tile_sm120 requires 2 inputs (w_fp4_nk, sfb) and 1 output");
    }
    const int64_t pack_n = (meta.N > 0) ? meta.N : meta.M;
    const int src_sf = (meta.sf_layout == LASER_SF_NK_TILE128 || meta.sf_layout == LASER_SF_NK_TILE256)
                           ? ((meta.op_kind == 1) ? LASER_SF_LINEAR : LASER_SF_SWIZZLED_128X4)
                           : meta.sf_layout;
    const int tcols = (meta.sf_layout == LASER_SF_NK_TILE128 || meta.tile_config == 128) ? 128 : 256;
    const int is_glu = (meta.epilogue == LASER_EPILOGUE_SWIGLU) ? 1 : 0;
    err = static_cast<cudaError_t>(laser_pack_nvfp4_nk_tile_sm120(
        get_in(0), get_in(1), src_sf, get_out(0), pack_n, meta.K,
        tcols, is_glu, static_cast<int>(meta.dims[0]), stream));
  } else if (kernel_id == "laser_curated_tile_nvfp4_sm120") {
    const int64_t pack_n = (meta.N == 0 && meta.M > 0) ? meta.M : ((meta.M == 0 && meta.N > 0) ? meta.N : 0);
    const int tcols = (meta.sf_layout == LASER_SF_NK_TILE128 || meta.tile_config == 128) ? 128 : 256;
    if (pack_n > 0 && meta.K > 0 && (meta.N == 0 || meta.M == 0)) {
      if (inputs.size() < 2 || outputs.empty()) {
        throw std::invalid_argument("laser_curated_tile_nvfp4_sm120 pack mode requires 2 inputs (w_fp4_nk, sfb) and 1 output");
      }
      const int src_sf = (meta.sf_layout == LASER_SF_NK_TILE128 || meta.sf_layout == LASER_SF_NK_TILE256)
                             ? ((meta.op_kind == 1) ? LASER_SF_LINEAR : LASER_SF_SWIZZLED_128X4)
                             : meta.sf_layout;
      const int is_glu = (meta.epilogue == LASER_EPILOGUE_SWIGLU) ? 1 : 0;
      err = static_cast<cudaError_t>(laser_pack_nvfp4_nk_tile_sm120(
          get_in(0), get_in(1), src_sf, get_out(0), pack_n, meta.K,
          tcols, is_glu, static_cast<int>(meta.dims[0]), stream));
    } else {
      // inputs=[a_fp4, w_nk, sfa_swizzled, (bias), (residual), (rope_pairs4)]
      if (inputs.size() < 3 || outputs.empty()) {
        throw std::invalid_argument("laser_curated_tile_nvfp4_sm120 requires >=3 inputs (a, w_nk, sfa) and >=1 output");
      }
      size_t idx = 3;
      const void* bias_p = (meta.has_bias != 0 && idx < inputs.size()) ? get_in(idx++) : nullptr;
      const void* res_p = (meta.has_residual != 0 && idx < inputs.size()) ? get_in(idx++) : nullptr;
      const float* rope_p = (meta.dims[0] > 0 && idx < inputs.size()) ? static_cast<const float*>(get_in(idx++)) : nullptr;
      const float a0 = (meta.alpha != 0.0f ? meta.alpha : 1.0f) *
                       ((meta.global_scale > 0.0f) ? meta.global_scale : 1.0f);
      const float a1 = (meta.scale > 0.0f) ? meta.scale : a0;
      const float a2 = (meta.dt > 0.0f) ? meta.dt : a0;
      err = static_cast<cudaError_t>(laser_curated_tile_nvfp4_sm120(
          get_in(0), get_in(2), get_in(1), bias_p, res_p, rope_p,
          get_out(0), (outputs.size() >= 2 ? get_out(1) : nullptr),
          meta.M, meta.N, meta.K, tcols, static_cast<int>(meta.dims[0]),
          (meta.op_kind == 1 ? 1 : 0), a0, a1, a2,
          static_cast<int>(meta.dims[1]), static_cast<int>(meta.dims[2]),
          meta.epilogue, meta.quantize_out,
          (tcols == 128 ? LASER_SF_NK_TILE128 : LASER_SF_NK_TILE256), meta.use_pdl, stream));
    }
  } else if (kernel_id == "laser_quantize_int8_b32_sm120") {
    if (inputs.empty() || outputs.size() < 2) {
      throw std::invalid_argument("laser_quantize_int8_b32_sm120 requires 1 input (w_bf16) and 2 outputs (out_int8, out_sf)");
    }
    const int64_t q_rows = (meta.N > 0) ? meta.N : meta.M;
    const int sf_is_e8m0 = (meta.op_kind == 2 || meta.dtype_out == LASER_DTYPE_E8M0) ? 1 : 0;
    err = static_cast<cudaError_t>(laser_quantize_int8_b32_sm120(
        get_in(0), get_out(0), get_out(1), q_rows, meta.K,
        sf_is_e8m0, meta.sf_layout, meta.use_pdl, stream));
  } else if (kernel_id == "laser_cutlass_nvfp4_gelu_fp4out_sm120") {
    if (inputs.size() < 4 || outputs.size() < 2) {
      throw std::invalid_argument("laser_cutlass_nvfp4_gelu_fp4out_sm120 requires >=4 inputs and 2 outputs (d_fp4, sfd)");
    }
    const void* bias_p = (meta.has_bias != 0 && inputs.size() >= 5) ? get_in(4) : nullptr;
    const float alpha_v = (meta.alpha != 0.0f ? meta.alpha : 1.0f) *
                          ((meta.global_scale > 0.0f) ? meta.global_scale : 1.0f);
    err = static_cast<cudaError_t>(laser_cutlass_nvfp4_gelu_fp4out_sm120(
        get_in(0), get_in(1), get_in(2), get_in(3), bias_p,
        get_out(0), get_out(1),
        meta.M, meta.N, meta.K, alpha_v,
        (meta.epilogue != 0 ? meta.epilogue : LASER_EPILOGUE_GELU), meta.use_pdl, stream));
  } else if (kernel_id == "laser_coop_action_decoder_sm120") {
    if (inputs.empty() || outputs.empty()) {
      throw std::invalid_argument("laser_coop_action_decoder_sm120 requires >=1 input and 1 output");
    }
    LaserCoopActionConfigC cfg{};
    cfg.M = static_cast<int32_t>(meta.M > 0 ? meta.M : meta.q_tokens);
    cfg.steps = std::max(1, meta.num_steps);
    cfg.layers = std::max(1, meta.num_layers);
    cfg.hidden_dim = meta.hidden_dim;
    cfg.ffn_dim = static_cast<int32_t>(meta.N > 0 ? meta.N : meta.hidden_dim * 4);
    cfg.q_heads = std::max(1, meta.q_heads);
    cfg.kv_heads = std::max(1, (meta.kv_heads > 0) ? meta.kv_heads : meta.q_heads);
    cfg.head_dim = (meta.head_dim > 0) ? meta.head_dim : 256;
    cfg.in_dim = static_cast<int32_t>(meta.K > 0 ? meta.K : cfg.hidden_dim);
    cfg.out_dim = (meta.out_c > 0) ? meta.out_c : cfg.in_dim;
    cfg.kv_len = std::max(cfg.M, meta.kv_tokens);
    cfg.prefix_len = (meta.kv_seq_offset > 0) ? meta.kv_seq_offset : std::max(0, cfg.kv_len - cfg.M);
    cfg.act_kind = meta.act_kind;
    cfg.precision_mode = meta.precision_mode;
    cfg.act_is_bf16 = (meta.precision_mode != LASER_PRECISION_BF16 && meta.mxfp8_inputs == 0) ? 1 : 0;
    cfg.sf_layout = meta.sf_layout;
    cfg.ada_add_one = meta.ada_add_one;
    cfg.ada_broadcast = meta.ada_broadcast;
    cfg.rope_interleaved = (meta.bcast_mode != 0 || meta.dims[4] != 0) ? 1 : 0;
    cfg.is_euler = (meta.tile_config != 0) ? 1 : 0;
    cfg.dt = meta.dt;
    cfg.attn_scale = (meta.scale > 0.0f) ? meta.scale : (1.0f / std::sqrt(static_cast<float>(cfg.head_dim)));
    cfg.eps = (meta.eps > 0.0f) ? meta.eps : 1e-6f;
    cfg.action_out = outputs[0];

    const bool flat_mlir_mode = (meta.op_kind == 1 || inputs.size() > 12);
    std::vector<LaserCoopActionLayerC> assembled_layers;
    if (flat_mlir_mode) {
      size_t idx = 0;
      cfg.noise_or_x = inputs[idx++];
      auto opt_in = [&]() -> uint64_t {
        if (idx >= inputs.size()) {
          throw std::invalid_argument("laser_coop_action_decoder_sm120 flat mode input underflow");
        }
        return inputs[idx++];
      };
      if (meta.dims[0] >= 1) cfg.w_in = opt_in();
      if (meta.dims[0] >= 2) cfg.b_in = opt_in();
      if (meta.dims[1] >= 1) cfg.w_out = opt_in();
      if (meta.dims[1] >= 2) cfg.b_out = opt_in();
      if (meta.has_norm_w != 0) cfg.final_norm_w = opt_in();
      if (meta.dims[2] != 0) cfg.rope = opt_in();
      if (meta.has_ada_scale != 0) cfg.style_attn = opt_in();
      if (meta.has_ada_shift != 0) cfg.style_ffn = opt_in();
      if (meta.has_res_gate != 0) cfg.style_final = opt_in();
      if (meta.dims[3] != 0) cfg.seqused = opt_in();

      const bool has_sf = (cfg.precision_mode != LASER_PRECISION_BF16);
      const float alpha_u = (meta.alpha != 0.0f) ? meta.alpha : 1.0f;
      const float inv_gs_u = (meta.global_scale > 0.0f) ? (1.0f / meta.global_scale) : 1.0f;
      assembled_layers.resize(static_cast<size_t>(cfg.layers));
      for (int l = 0; l < cfg.layers; ++l) {
        auto& L = assembled_layers[static_cast<size_t>(l)];
        L.w_qkv = opt_in();
        L.sf_qkv = has_sf ? opt_in() : 0;
        L.b_qkv = (meta.has_bias & 1) ? opt_in() : 0;
        L.w_o = opt_in();
        L.sf_o = has_sf ? opt_in() : 0;
        L.b_o = (meta.has_bias & 2) ? opt_in() : 0;
        L.w_gu = opt_in();
        L.sf_gu = has_sf ? opt_in() : 0;
        L.b_gu = (meta.has_bias & 4) ? opt_in() : 0;
        L.w_down = opt_in();
        L.sf_down = has_sf ? opt_in() : 0;
        L.b_down = (meta.has_bias & 8) ? opt_in() : 0;
        L.norm1_w = (meta.has_norm_w != 0) ? opt_in() : 0;
        L.norm2_w = (meta.has_norm_w != 0) ? opt_in() : 0;
        L.k_base = opt_in();
        L.v_base = opt_in();
        if (meta.segments >= 2) {
          L.k_write = opt_in();
          L.v_write = opt_in();
        } else {
          L.k_write = L.k_base;
          L.v_write = L.v_base;
        }
        L.alpha_qkv = L.alpha_o = L.alpha_gu = L.alpha_down = alpha_u;
        L.inv_gs_qkv = L.inv_gs_o = L.inv_gs_gu = L.inv_gs_down = inv_gs_u;
      }
      cfg.dev_layers = 0;
      cfg.host_layers = assembled_layers.data();
    } else {
      if (inputs.size() < 2) {
        throw std::invalid_argument("laser_coop_action_decoder_sm120 dev_layers mode requires >=2 inputs");
      }
      cfg.noise_or_x = inputs[1];
      cfg.w_in = (inputs.size() >= 3) ? inputs[2] : 0;
      cfg.b_in = (inputs.size() >= 4) ? inputs[3] : 0;
      cfg.w_out = (inputs.size() >= 5) ? inputs[4] : 0;
      cfg.b_out = (inputs.size() >= 6) ? inputs[5] : 0;
      cfg.final_norm_w = (inputs.size() >= 7) ? inputs[6] : 0;
      cfg.rope = (inputs.size() >= 8) ? inputs[7] : 0;
      cfg.style_attn = (inputs.size() >= 9) ? inputs[8] : 0;
      cfg.style_ffn = (inputs.size() >= 10) ? inputs[9] : 0;
      cfg.style_final = (inputs.size() >= 11) ? inputs[10] : 0;
      cfg.seqused = (inputs.size() >= 12) ? inputs[11] : 0;
      cfg.dev_layers = inputs[0];
      cfg.host_layers = nullptr;
    }
    err = static_cast<cudaError_t>(laser_coop_action_decoder_sm120(&cfg, meta.use_pdl, stream));
  } else {
    throw std::invalid_argument("Unknown SM120 kernel_id: " + kernel_id);
  }

  check_cuda(err, ("dispatch_sm120_kernel(" + kernel_id + ")").c_str());
  record_kernel_hit(effective_hit);
}

void reset_sm120_kernel_hit_counts() {
  std::lock_guard<std::mutex> lock(hit_mu());
  hit_map().clear();
}

std::string format_sm120_kernel_hit_counts_json() {
  std::vector<std::pair<std::string, uint64_t>> items;
  {
    std::lock_guard<std::mutex> lock(hit_mu());
    items.assign(hit_map().begin(), hit_map().end());
  }
  std::sort(items.begin(), items.end(),
            [](const auto& a, const auto& b) {
              return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
            });
  std::ostringstream oss;
  oss << "{";
  for (size_t i = 0; i < items.size(); ++i) {
    if (i > 0) oss << ", ";
    oss << "\"" << items[i].first << "\": " << items[i].second;
  }
  oss << "}";
  return oss.str();
}

}  // namespace laser_hal
