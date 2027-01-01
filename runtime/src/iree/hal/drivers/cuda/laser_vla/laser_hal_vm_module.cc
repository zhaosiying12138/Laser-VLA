// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/drivers/cuda/laser_vla/laser_hal_vm_module.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "iree/base/api.h"
#include "iree/base/internal/json.h"
#include "iree/base/internal/span.h"
#include "iree/base/status_cc.h"
#include "iree/hal/api.h"
#include "iree/hal/drivers/cuda/cuda_buffer.h"
#include "iree/hal/drivers/cuda/cuda_device.h"
#include "iree/hal/drivers/cuda/graph_command_buffer.h"
#include "iree/hal/drivers/cuda/stream_command_buffer.h"
#include "iree/modules/hal/types.h"
#include "iree/vm/buffer.h"
#include "iree/vm/native_module_cc.h"

namespace {

using namespace iree;

constexpr int32_t kNumHalChannels = 4;
constexpr size_t kMaxDispatchInputs = 1024;
constexpr size_t kMaxDispatchOutputs = 31;

struct RegisteredKernelMeta {
  LaserKernelShapeMetaC meta{};
  int32_t num_inputs = -1;
  int32_t num_outputs = -1;
  bool has_mxfp8_in_override = false;
};

iree_status_t MakeLaserErrorStatus(int code, const char* op_name) {
  iree_status_code_t iree_code = IREE_STATUS_INTERNAL;
  switch (code) {
    case LASER_STATUS_INVALID_ARGUMENT:
      iree_code = IREE_STATUS_INVALID_ARGUMENT;
      break;
    case LASER_STATUS_CAPACITY_ERROR:
      iree_code = IREE_STATUS_RESOURCE_EXHAUSTED;
      break;
    case LASER_STATUS_STALE_SEQ_ERROR:
      iree_code = IREE_STATUS_OUT_OF_RANGE;
      break;
    case LASER_STATUS_BACKPRESSURE_ERROR:
      iree_code = IREE_STATUS_RESOURCE_EXHAUSTED;
      break;
    case LASER_STATUS_STEADY_STATE_ALLOC_VIOLATION:
      iree_code = IREE_STATUS_FAILED_PRECONDITION;
      break;
    case LASER_STATUS_CUDA_ERROR:
      iree_code = IREE_STATUS_INTERNAL;
      break;
    default:
      iree_code = IREE_STATUS_INTERNAL;
      break;
  }
  const char* detail = laser_hal_last_error();
  return iree_make_status(iree_code, "laser_hal.%s failed (%d): %s", op_name,
                          code, (detail && detail[0]) ? detail : "unknown");
}

bool ParseInt64Strict(std::string_view sv, int64_t* out) {
  if (sv.empty()) return false;
  std::string tmp(sv);
  char* end = nullptr;
  errno = 0;
  long long v = std::strtoll(tmp.c_str(), &end, 10);
  if (errno != 0 || end != tmp.c_str() + tmp.size()) return false;
  *out = static_cast<int64_t>(v);
  return true;
}

bool ParseFloatStrict(std::string_view sv, float* out) {
  if (sv.empty()) return false;
  std::string tmp(sv);
  char* end = nullptr;
  errno = 0;
  float v = std::strtof(tmp.c_str(), &end);
  if (errno != 0 || end != tmp.c_str() + tmp.size()) return false;
  *out = v;
  return true;
}

int32_t ParsePrecisionToken(std::string_view v) {
  if (v == "mxfp8" || v == "MXFP8" || v == "1") return LASER_PRECISION_MXFP8;
  if (v == "nvfp4" || v == "NVFP4" || v == "2") return LASER_PRECISION_NVFP4;
  if (v == "int8" || v == "INT8" || v == "3") return LASER_PRECISION_INT8;
  if (v == "fp8" || v == "FP8" || v == "4") return LASER_PRECISION_FP8;
  return LASER_PRECISION_BF16;
}

int32_t ParseEpilogueToken(std::string_view v) {
  if (v == "gelu" || v == "GELU" || v == "1") return LASER_EPILOGUE_GELU;
  if (v == "silu" || v == "SILU" || v == "2") return LASER_EPILOGUE_SILU;
  if (v == "rmsnorm" || v == "RMSNORM" || v == "3") {
    return LASER_EPILOGUE_RMSNORM;
  }
  if (v == "residual_add" || v == "RESIDUAL_ADD" || v == "4") {
    return LASER_EPILOGUE_RESIDUAL_ADD;
  }
  if (v == "swiglu" || v == "SWIGLU" || v == "5") {
    return LASER_EPILOGUE_SWIGLU;
  }
  if (v == "geglu" || v == "GEGLU" || v == "6") {
    return LASER_EPILOGUE_GEGLU;
  }
  if (v == "res_rmsnorm" || v == "RES_RMSNORM" || v == "7") {
    return LASER_EPILOGUE_RES_RMSNORM;
  }
  if (v == "res_adarms" || v == "RES_ADARMS" || v == "8") {
    return LASER_EPILOGUE_RES_ADARMS;
  }
  return LASER_EPILOGUE_NONE;
}

int32_t ParseSfLayoutToken(std::string_view v) {
  if (v == "swizzled" || v == "SWIZZLED_128X4" || v == "swizzled_128x4" ||
      v == "1") {
    return LASER_SF_SWIZZLED_128X4;
  }
  if (v == "nk_tile256" || v == "NK_TILE256" || v == "2") {
    return LASER_SF_NK_TILE256;
  }
  if (v == "nk_tile128" || v == "NK_TILE128" || v == "3") {
    return LASER_SF_NK_TILE128;
  }
  return LASER_SF_LINEAR;
}

int32_t ParseDtypeToken(std::string_view v) {
  int64_t iv = 0;
  if (ParseInt64Strict(v, &iv)) return static_cast<int32_t>(iv);
  if (v == "f32" || v == "fp32" || v == "FP32") return LASER_DTYPE_FP32;
  if (v == "f16" || v == "fp16" || v == "FP16") return LASER_DTYPE_FP16;
  if (v == "bf16" || v == "BF16") return LASER_DTYPE_BF16;
  if (v == "fp8" || v == "f8" || v == "fp8_e4m3") return LASER_DTYPE_FP8_E4M3;
  if (v == "u8" || v == "uint8" || v == "UINT8") return LASER_DTYPE_UINT8;
  if (v == "i32" || v == "int32" || v == "INT32") return LASER_DTYPE_INT32;
  if (v == "i8" || v == "int8" || v == "INT8") return LASER_DTYPE_INT8;
  if (v == "e8m0" || v == "E8M0") return LASER_DTYPE_E8M0;
  if (v == "i64" || v == "int64" || v == "INT64") return LASER_DTYPE_INT64;
  return LASER_DTYPE_BF16;
}

int32_t ParseGenericOpToken(std::string_view v) {
  int64_t iv = 0;
  if (ParseInt64Strict(v, &iv)) return static_cast<int32_t>(iv);
  // Elementwise ops
  if (v == "add") return 0;
  if (v == "sub") return 1;
  if (v == "mul") return 2;
  if (v == "div") return 3;
  if (v == "neg") return 4;
  if (v == "exp") return 5;
  if (v == "log1p") return 6;
  if (v == "abs") return 7;
  if (v == "softplus") return 8;
  if (v == "neg_softplus") return 9;
  if (v == "silu") return 10;
  if (v == "gelu") return 11;
  if (v == "sigmoid") return 12;
  if (v == "tanh") return 13;
  if (v == "rsqrt") return 14;
  if (v == "cast") return 15;
  if (v == "one_plus") return 16;
  if (v == "mul_sigmoid") return 17;
  if (v == "euler") return 18;
  if (v == "affine") return 19;
  if (v == "linear2") return 20;
  if (v == "axpby") return 21;
  // Reduction ops
  if (v == "sum") return 0;
  if (v == "max") return 1;
  if (v == "mean") return 2;
  if (v == "sum_sq") return 3;
  if (v == "softmax") return 4;
  if (v == "rmsnorm") return 5;
  if (v == "layernorm") return 6;
  // Slice / pad / concat ops
  if (v == "extract" || v == "extract_slice") return 0;
  if (v == "insert" || v == "insert_slice") return 1;
  if (v == "pad") return 2;
  if (v == "concat") return 3;
  // Attention / custom sub-modes
  if (v == "from_qkv" || v == "FROM_QKV") return 1;
  if (v == "flat" || v == "FLAT" || v == "1") return 1;
  if (v == "gelu_erf" || v == "GELU_ERF" || v == "erf") return 1;
  if (v == "e8m0" || v == "E8M0" || v == "2") return 2;
  if (v == "3") return 3;
  return 0;
}

template <typename T>
void ParseDelimitedInts(std::string_view v, T* dst, int max_count, int32_t* out_count) {
  int count = 0;
  size_t pos = 0;
  while (pos < v.size() && count < max_count) {
    size_t next = v.find_first_of("x_:", pos);
    std::string_view tok =
        (next == std::string_view::npos) ? v.substr(pos) : v.substr(pos, next - pos);
    int64_t iv = 0;
    if (ParseInt64Strict(tok, &iv)) {
      dst[count++] = static_cast<T>(iv);
    }
    if (next == std::string_view::npos) break;
    pos = next + 1;
  }
  if (out_count && count > 0) *out_count = count;
}

void ApplyKeyValueMeta(std::string_view key, std::string_view val,
                       RegisteredKernelMeta* entry) {
  LaserKernelShapeMetaC* m = &entry->meta;
  int64_t iv = 0;
  float fv = 0.0f;
  if (key == "M" && ParseInt64Strict(val, &iv)) {
    m->M = iv;
  } else if (key == "N" && ParseInt64Strict(val, &iv)) {
    m->N = iv;
  } else if (key == "K" && ParseInt64Strict(val, &iv)) {
    m->K = iv;
  } else if (key == "nin" && ParseInt64Strict(val, &iv)) {
    entry->num_inputs = static_cast<int32_t>(iv);
  } else if (key == "nout" && ParseInt64Strict(val, &iv)) {
    entry->num_outputs = static_cast<int32_t>(iv);
  } else if (key == "prec" || key == "precision") {
    m->precision_mode = ParsePrecisionToken(val);
    if (m->precision_mode == LASER_PRECISION_NVFP4) m->block_size = 16;
    if (m->precision_mode == LASER_PRECISION_MXFP8) {
      m->block_size = 32;
      if (!entry->has_mxfp8_in_override) {
        m->mxfp8_inputs = 1;
      }
    }
  } else if (key == "epi" || key == "epilogue") {
    m->epilogue = ParseEpilogueToken(val);
  } else if (key == "sf" || key == "sf_layout") {
    m->sf_layout = ParseSfLayoutToken(val);
  } else if (key == "quant_out") {
    if (ParseInt64Strict(val, &iv)) {
      m->quantize_out = static_cast<int32_t>(iv);
    } else if (val == "mxfp8" || val == "MXFP8") {
      m->quantize_out = LASER_PRECISION_MXFP8;
    } else if (val == "nvfp4" || val == "NVFP4") {
      m->quantize_out = LASER_PRECISION_NVFP4;
    } else if (val == "fp8" || val == "FP8") {
      m->quantize_out = LASER_PRECISION_FP8;
    } else if (val == "bf16" || val == "BF16") {
      m->quantize_out = LASER_PRECISION_BF16;
    }
  } else if ((key == "mxfp8_in" || key == "mxfp8_inputs") &&
             ParseInt64Strict(val, &iv)) {
    m->mxfp8_inputs = static_cast<int32_t>(iv);
    entry->has_mxfp8_in_override = true;
  } else if (key == "alpha" && ParseFloatStrict(val, &fv)) {
    m->alpha = fv;
  } else if (key == "eps" && ParseFloatStrict(val, &fv)) {
    m->eps = fv;
  } else if (key == "has_bias" && ParseInt64Strict(val, &iv)) {
    m->has_bias = static_cast<int32_t>(iv);
  } else if (key == "has_residual" && ParseInt64Strict(val, &iv)) {
    m->has_residual = static_cast<int32_t>(iv);
  } else if ((key == "tile_config" || key == "is_geglu") &&
             ParseInt64Strict(val, &iv)) {
    m->tile_config = static_cast<int32_t>(iv);
  } else if (key == "block_size" && ParseInt64Strict(val, &iv)) {
    m->block_size = static_cast<int32_t>(iv);
  } else if (key == "global_scale" && ParseFloatStrict(val, &fv)) {
    m->global_scale = fv;
  } else if (key == "batch" && ParseInt64Strict(val, &iv)) {
    m->batch = static_cast<int32_t>(iv);
  } else if (key == "q_tokens" && ParseInt64Strict(val, &iv)) {
    m->q_tokens = static_cast<int32_t>(iv);
  } else if (key == "kv_tokens" && ParseInt64Strict(val, &iv)) {
    m->kv_tokens = static_cast<int32_t>(iv);
  } else if (key == "kv_stride" && ParseInt64Strict(val, &iv)) {
    m->kv_stride = static_cast<int32_t>(iv);
  } else if (key == "q_heads" && ParseInt64Strict(val, &iv)) {
    m->q_heads = static_cast<int32_t>(iv);
  } else if (key == "kv_heads" && ParseInt64Strict(val, &iv)) {
    m->kv_heads = static_cast<int32_t>(iv);
  } else if (key == "head_dim" && ParseInt64Strict(val, &iv)) {
    m->head_dim = static_cast<int32_t>(iv);
  } else if (key == "segments" && ParseInt64Strict(val, &iv)) {
    m->segments = static_cast<int32_t>(iv);
  } else if (key == "max_seg_tokens" && ParseInt64Strict(val, &iv)) {
    m->max_segment_tokens = static_cast<int32_t>(iv);
  } else if (key == "causal" && ParseInt64Strict(val, &iv)) {
    m->causal = static_cast<int32_t>(iv);
  } else if (key == "window_size" && ParseInt64Strict(val, &iv)) {
    m->window_size = static_cast<int32_t>(iv);
  } else if (key == "banded_width" && ParseInt64Strict(val, &iv)) {
    m->banded_width = static_cast<int32_t>(iv);
  } else if (key == "scale" && ParseFloatStrict(val, &fv)) {
    m->scale = fv;
  } else if (key == "is_bf16" && ParseInt64Strict(val, &iv)) {
    m->is_bf16 = static_cast<int32_t>(iv);
  } else if (key == "use_ring_segments" && ParseInt64Strict(val, &iv)) {
    m->use_ring_segments = static_cast<int32_t>(iv);
  } else if (key == "seq_len" && ParseInt64Strict(val, &iv)) {
    m->seq_len = static_cast<int32_t>(iv);
  } else if (key == "h_k" && ParseInt64Strict(val, &iv)) {
    m->h_k = static_cast<int32_t>(iv);
  } else if (key == "h_v" && ParseInt64Strict(val, &iv)) {
    m->h_v = static_cast<int32_t>(iv);
  } else if (key == "d_k" && ParseInt64Strict(val, &iv)) {
    m->d_k = static_cast<int32_t>(iv);
  } else if (key == "d_v" && ParseInt64Strict(val, &iv)) {
    m->d_v = static_cast<int32_t>(iv);
  } else if (key == "hidden_dim" && ParseInt64Strict(val, &iv)) {
    m->hidden_dim = static_cast<int32_t>(iv);
  } else if (key == "ffn_dim" && ParseInt64Strict(val, &iv)) {
    m->ffn_dim = static_cast<int32_t>(iv);
  } else if (key == "num_steps" && ParseInt64Strict(val, &iv)) {
    m->num_steps = static_cast<int32_t>(iv);
  } else if (key == "num_layers" && ParseInt64Strict(val, &iv)) {
    m->num_layers = static_cast<int32_t>(iv);
  } else if (key == "dt" && ParseFloatStrict(val, &fv)) {
    m->dt = fv;
  } else if (key == "in_h" && ParseInt64Strict(val, &iv)) {
    m->in_h = static_cast<int32_t>(iv);
  } else if (key == "in_w" && ParseInt64Strict(val, &iv)) {
    m->in_w = static_cast<int32_t>(iv);
  } else if (key == "out_h" && ParseInt64Strict(val, &iv)) {
    m->out_h = static_cast<int32_t>(iv);
  } else if (key == "out_w" && ParseInt64Strict(val, &iv)) {
    m->out_w = static_cast<int32_t>(iv);
  } else if (key == "patch_size" && ParseInt64Strict(val, &iv)) {
    m->patch_size = static_cast<int32_t>(iv);
  } else if (key == "is_chw" && ParseInt64Strict(val, &iv)) {
    m->is_chw = static_cast<int32_t>(iv);
  } else if (key == "out_dtype" && ParseInt64Strict(val, &iv)) {
    m->out_dtype = static_cast<int32_t>(iv);
  } else if ((key == "bhsd" || key == "layout_bhsd") &&
             ParseInt64Strict(val, &iv)) {
    m->layout_bhsd = static_cast<int32_t>(iv);
  } else if (key == "d_rot" && ParseInt64Strict(val, &iv)) {
    m->d_rot = static_cast<int32_t>(iv);
  } else if (key == "kv_seq_offset" && ParseInt64Strict(val, &iv)) {
    m->kv_seq_offset = static_cast<int32_t>(iv);
  } else if (key == "kv_seq_stride" && ParseInt64Strict(val, &iv)) {
    m->kv_seq_stride = static_cast<int32_t>(iv);
  } else if (key == "has_res_gate" && ParseInt64Strict(val, &iv)) {
    m->has_res_gate = static_cast<int32_t>(iv);
  } else if (key == "has_norm_w" && ParseInt64Strict(val, &iv)) {
    m->has_norm_w = static_cast<int32_t>(iv);
  } else if (key == "has_ada_scale" && ParseInt64Strict(val, &iv)) {
    m->has_ada_scale = static_cast<int32_t>(iv);
  } else if (key == "has_ada_shift" && ParseInt64Strict(val, &iv)) {
    m->has_ada_shift = static_cast<int32_t>(iv);
  } else if (key == "ada_add_one" && ParseInt64Strict(val, &iv)) {
    m->ada_add_one = static_cast<int32_t>(iv);
  } else if (key == "ada_broadcast" && ParseInt64Strict(val, &iv)) {
    m->ada_broadcast = static_cast<int32_t>(iv);
  } else if (key == "has_qk_norm" && ParseInt64Strict(val, &iv)) {
    m->has_qk_norm = static_cast<int32_t>(iv);
  } else if (key == "use_qk_l2norm" && ParseInt64Strict(val, &iv)) {
    m->use_qk_l2norm = static_cast<int32_t>(iv);
  } else if (key == "use_g" && ParseInt64Strict(val, &iv)) {
    m->use_g = static_cast<int32_t>(iv);
  } else if (key == "use_beta_sigmoid" && ParseInt64Strict(val, &iv)) {
    m->use_beta_sigmoid = static_cast<int32_t>(iv);
  } else if (key == "store_final_state" && ParseInt64Strict(val, &iv)) {
    m->store_final_state = static_cast<int32_t>(iv);
  } else if (key == "use_pdl" && ParseInt64Strict(val, &iv)) {
    m->use_pdl = static_cast<int32_t>(iv);
  } else if (key == "op" || key == "op_kind") {
    m->op_kind = ParseGenericOpToken(val);
  } else if ((key == "nd" || key == "ndim") && ParseInt64Strict(val, &iv)) {
    m->ndim = static_cast<int32_t>(iv);
  } else if (key == "dtype_in") {
    m->dtype_in = ParseDtypeToken(val);
  } else if (key == "dtype_out") {
    m->dtype_out = ParseDtypeToken(val);
  } else if (key == "idx_dtype") {
    m->idx_dtype = ParseDtypeToken(val);
  } else if ((key == "bcast" || key == "bcast_mode") && ParseInt64Strict(val, &iv)) {
    m->bcast_mode = static_cast<int32_t>(iv);
  } else if ((key == "axis" || key == "concat_axis") && ParseInt64Strict(val, &iv)) {
    m->concat_axis = static_cast<int32_t>(iv);
  } else if (key == "out_nchw" && ParseInt64Strict(val, &iv)) {
    m->out_nchw = static_cast<int32_t>(iv);
  } else if (key == "in_c" && ParseInt64Strict(val, &iv)) {
    m->in_c = static_cast<int32_t>(iv);
  } else if (key == "out_c" && ParseInt64Strict(val, &iv)) {
    m->out_c = static_cast<int32_t>(iv);
  } else if (key == "in_t" && ParseInt64Strict(val, &iv)) {
    m->in_t = static_cast<int32_t>(iv);
  } else if (key == "kt" && ParseInt64Strict(val, &iv)) {
    m->kt = static_cast<int32_t>(iv);
  } else if (key == "kh" && ParseInt64Strict(val, &iv)) {
    m->kh = static_cast<int32_t>(iv);
  } else if (key == "kw" && ParseInt64Strict(val, &iv)) {
    m->kw = static_cast<int32_t>(iv);
  } else if ((key == "beta" || key == "pad_val" || key == "scalar_b") &&
             ParseFloatStrict(val, &fv)) {
    m->scalar_b = fv;
  } else if (key == "shape") {
    ParseDelimitedInts(val, m->dims, 6, m->ndim > 0 ? nullptr : &m->ndim);
  } else if (key == "sub_shape") {
    ParseDelimitedInts(val, m->sub_dims, 6, nullptr);
  } else if (key == "off" || key == "offsets") {
    ParseDelimitedInts(val, m->offsets, 6, nullptr);
  } else if (key == "perm") {
    ParseDelimitedInts(val, m->perm, 6, m->ndim > 0 ? nullptr : &m->ndim);
  } else if (key == "act_kind" || key == "act_type") {
    if (ParseInt64Strict(val, &iv)) {
      m->act_kind = static_cast<int32_t>(iv);
    } else if (val == "silu" || val == "swiglu" || val == "silu_mul") {
      m->act_kind = 0;
    } else if (val == "gelu") {
      m->act_kind = 1;
    } else if (val == "geglu") {
      m->act_kind = 2;
    }
  }
}

void ParseInlineKernelSpec(std::string_view full_spec,
                           std::string* out_kernel_id,
                           RegisteredKernelMeta* out_entry) {
  const size_t sep = full_spec.find('|');
  if (sep == std::string_view::npos) {
    out_kernel_id->assign(full_spec.data(), full_spec.size());
    return;
  }
  out_kernel_id->assign(full_spec.data(), sep);
  std::string_view tail = full_spec.substr(sep + 1);
  while (!tail.empty()) {
    const size_t comma = tail.find(',');
    const std::string_view pair =
        (comma == std::string_view::npos) ? tail : tail.substr(0, comma);
    const size_t eq = pair.find('=');
    if (eq != std::string_view::npos) {
      ApplyKeyValueMeta(pair.substr(0, eq), pair.substr(eq + 1), out_entry);
    }
    if (comma == std::string_view::npos) break;
    tail.remove_prefix(comma + 1);
  }
}

uint64_t ExtractCudaDevicePtr(iree_hal_buffer_t* buffer) {
  if (!buffer) return 0;
  iree_hal_buffer_t* alloc_buf = iree_hal_buffer_allocated_buffer(buffer);
  const CUdeviceptr base =
      iree_hal_cuda_buffer_device_pointer(alloc_buf ? alloc_buf : buffer);
  const iree_device_size_t offset = iree_hal_buffer_byte_offset(buffer);
  return static_cast<uint64_t>(base) + static_cast<uint64_t>(offset);
}

void TryLoadPlanKernelMetas(
    const char* plan_json_path,
    std::unordered_map<std::string, RegisteredKernelMeta>* out_map) {
  if (!plan_json_path || !plan_json_path[0]) return;
  std::ifstream ifs(plan_json_path);
  if (!ifs.is_open()) return;
  std::stringstream ss;
  ss << ifs.rdbuf();
  const std::string text = ss.str();
  const iree_string_view_t root = iree_make_string_view(text.data(), text.size());

  iree_string_view_t metas_arr = iree_string_view_empty();
  iree_status_t st = iree_json_try_lookup_object_value(
      root, IREE_SV("kernel_metas"), &metas_arr);
  if (!iree_status_is_ok(st)) {
    iree_status_ignore(st);
    return;
  }
  if (iree_string_view_is_empty(metas_arr)) return;

  auto visitor = [](void* user_data, iree_host_size_t /*index*/,
                    iree_string_view_t item) -> iree_status_t {
    auto* map = static_cast<
        std::unordered_map<std::string, RegisteredKernelMeta>*>(user_data);
    iree_string_view_t id_sv = iree_string_view_empty();
    IREE_RETURN_IF_ERROR(
        iree_json_lookup_object_value(item, IREE_SV("kernel_id"), &id_sv));
    RegisteredKernelMeta entry{};
    laser_kernel_shape_meta_init(&entry.meta);
    auto field_visitor = [](void* ud, iree_string_view_t k,
                            iree_string_view_t v) -> iree_status_t {
      ApplyKeyValueMeta(std::string_view(k.data, k.size),
                        std::string_view(v.data, v.size),
                        static_cast<RegisteredKernelMeta*>(ud));
      return iree_ok_status();
    };
    iree_status_t es = iree_json_enumerate_object(item, field_visitor, &entry);
    if (!iree_status_is_ok(es)) {
      iree_status_ignore(es);
    }
    map->insert_or_assign(std::string(id_sv.data, id_sv.size), entry);
    return iree_ok_status();
  };
  st = iree_json_enumerate_array(metas_arr, visitor, out_map);
  if (!iree_status_is_ok(st)) {
    iree_status_ignore(st);
  }
}

class LaserHalModuleState final {
 public:
  LaserHalModuleState(iree_allocator_t host_allocator,
                      iree_laser_hal_binding_t* binding)
      : host_allocator_(host_allocator), binding_(binding) {
    if (binding_ && binding_->plan_json_path) {
      TryLoadPlanKernelMetas(binding_->plan_json_path, &kernel_metas_);
    }
  }

  ~LaserHalModuleState() {
    if (owned_runtime_ != nullptr) {
      laser_hal_runtime_destroy(owned_runtime_);
      owned_runtime_ = nullptr;
    }
  }

  // Matches:
  // vm.import private @cmd_dispatch(
  //   %cmd_buffer : !vm.ref<!hal.command_buffer>,
  //   %channel_id : i32,
  //   %kernel_id : !vm.buffer,
  //   %enable_pdl : i32,
  //   %num_inputs : i32,
  //   %num_outputs : i32,
  //   %bindings : tuple<!vm.ref<!hal.buffer>, i64, i64>...
  // )
  Status CmdDispatch(
      iree_hal_command_buffer_t* cmd_buffer, int32_t channel_id,
      iree_vm_buffer_t* kernel_id_buf, int32_t enable_pdl,
      int32_t num_inputs, int32_t num_outputs,
      iree::span<
          const std::tuple<vm::ref<iree_hal_buffer_t>, int64_t, int64_t>>
          bindings) {
    if (!cmd_buffer) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "laser_hal.cmd_dispatch null cmd_buffer");
    }
    if (channel_id < 0 || channel_id >= kNumHalChannels) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "laser_hal.cmd_dispatch invalid channel_id %d",
                              channel_id);
    }
    if (!kernel_id_buf) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "laser_hal.cmd_dispatch null kernel_id");
    }
    if (num_inputs < 0 || num_outputs < 0 ||
        static_cast<size_t>(num_inputs) > kMaxDispatchInputs ||
        static_cast<size_t>(num_outputs) > kMaxDispatchOutputs ||
        static_cast<size_t>(num_inputs + num_outputs) > bindings.size()) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "laser_hal.cmd_dispatch invalid binding counts nin=%d nout=%d "
          "total=%zu",
          num_inputs, num_outputs, bindings.size());
    }

    const CachedKernelSpec& cached = ResolveKernelSpec(kernel_id_buf);
    LaserKernelShapeMetaC meta = cached.entry.meta;
    meta.use_pdl = (enable_pdl != 0) ? 1 : 0;

    struct CmdDispatchPayload {
      const char* kernel_id;
      const uint64_t* in_ptrs;
      size_t num_inputs;
      const uint64_t* out_ptrs;
      size_t num_outputs;
      const LaserKernelShapeMetaC* meta;
    };

    std::array<uint64_t, 16> small_in_ptrs{};
    std::array<uint64_t, 8> small_out_ptrs{};
    std::array<iree_hal_buffer_t*, 24> small_retained_bufs{};
    std::vector<uint64_t> large_in_ptrs;
    std::vector<uint64_t> large_out_ptrs;
    std::vector<iree_hal_buffer_t*> large_retained_bufs;

    const size_t nin = static_cast<size_t>(num_inputs);
    const size_t nout = static_cast<size_t>(num_outputs);
    uint64_t* in_ptrs_ptr = small_in_ptrs.data();
    uint64_t* out_ptrs_ptr = small_out_ptrs.data();
    iree_hal_buffer_t** retained_bufs_ptr = small_retained_bufs.data();
    if (nin > small_in_ptrs.size()) {
      large_in_ptrs.resize(nin, 0);
      in_ptrs_ptr = large_in_ptrs.data();
    }
    if (nout > small_out_ptrs.size()) {
      large_out_ptrs.resize(nout, 0);
      out_ptrs_ptr = large_out_ptrs.data();
    }
    if (nin + nout > small_retained_bufs.size()) {
      large_retained_bufs.resize(nin + nout, nullptr);
      retained_bufs_ptr = large_retained_bufs.data();
    }
    size_t retained_count = 0;

    for (size_t i = 0; i < nin; ++i) {
      iree_hal_buffer_t* buf = std::get<0>(bindings[i]).get();
      const int64_t offset = std::get<1>(bindings[i]);
      in_ptrs_ptr[i] =
          buf ? (ExtractCudaDevicePtr(buf) + static_cast<uint64_t>(offset)) : 0;
      if (buf) retained_bufs_ptr[retained_count++] = buf;
    }
    for (size_t i = 0; i < nout; ++i) {
      iree_hal_buffer_t* buf = std::get<0>(bindings[nin + i]).get();
      const int64_t offset = std::get<1>(bindings[nin + i]);
      out_ptrs_ptr[i] =
          buf ? (ExtractCudaDevicePtr(buf) + static_cast<uint64_t>(offset)) : 0;
      if (buf) retained_bufs_ptr[retained_count++] = buf;
    }

    CmdDispatchPayload payload{
        cached.kernel_id.c_str(), in_ptrs_ptr, nin,
        out_ptrs_ptr,             nout,        &meta,
    };
    auto callback = [](CUstream stream, void* user_data) -> iree_status_t {
      const auto* p = static_cast<const CmdDispatchPayload*>(user_data);
      const int rc = laser_hal_dispatch_sm120(
          p->kernel_id, p->in_ptrs, p->num_inputs, p->out_ptrs, p->num_outputs,
          p->meta, reinterpret_cast<uint64_t>(stream));
      if (rc != LASER_STATUS_OK) {
        return MakeLaserErrorStatus(rc, "cmd_dispatch");
      }
      return iree_ok_status();
    };

    if (iree_hal_cuda_graph_command_buffer_isa(cmd_buffer)) {
      IREE_RETURN_IF_ERROR(iree_hal_cuda_graph_command_buffer_exec_custom(
          cmd_buffer, callback, &payload, retained_count,
          retained_bufs_ptr));
    } else if (iree_hal_cuda_stream_command_buffer_isa(cmd_buffer)) {
      IREE_RETURN_IF_ERROR(iree_hal_cuda_stream_command_buffer_exec_custom(
          cmd_buffer, callback, &payload, retained_count,
          retained_bufs_ptr));
    } else {
      laser_hal_runtime_handle_t rt = nullptr;
      IREE_RETURN_IF_ERROR(EnsureRuntime(&rt));
      if (last_fallback_channel_ >= 0 && last_fallback_channel_ != channel_id) {
        int sync_rc =
            laser_hal_runtime_record_event(rt, last_fallback_channel_, 0);
        if (sync_rc != LASER_STATUS_OK) {
          return MakeLaserErrorStatus(sync_rc, "cmd_dispatch.record_event");
        }
        sync_rc = laser_hal_runtime_wait_event(rt, channel_id, 0);
        if (sync_rc != LASER_STATUS_OK) {
          return MakeLaserErrorStatus(sync_rc, "cmd_dispatch.wait_event");
        }
        if (binding_) ++binding_->event_sync_count;
      }
      uint64_t stream_handle = 0;
      int rc = laser_hal_runtime_stream(rt, channel_id, &stream_handle);
      if (rc != LASER_STATUS_OK) {
        return MakeLaserErrorStatus(rc, "cmd_dispatch.stream");
      }
      rc = laser_hal_dispatch_sm120(cached.kernel_id.c_str(), in_ptrs_ptr,
                                    nin, out_ptrs_ptr, nout, &meta,
                                    stream_handle);
      if (rc != LASER_STATUS_OK) {
        return MakeLaserErrorStatus(rc, "cmd_dispatch.fallback");
      }
      last_fallback_channel_ = channel_id;
    }

    if (binding_) ++binding_->dispatch_count;
    return OkStatus();
  }

  // Matches:
  // vm.import private @arena_bind(
  //   %device : !vm.ref<!hal.device>,
  //   %arena_kind : i32,
  //   %offset_bytes : i64,
  //   %size_bytes : i64
  // ) -> !vm.ref<!hal.buffer>
  StatusOr<vm::ref<iree_hal_buffer_t>> ArenaBind(iree_hal_device_t* device,
                                                   int32_t arena_kind,
                                                   int64_t offset_bytes,
                                                   int64_t size_bytes) {
    IREE_RETURN_IF_ERROR(ValidateCudaDevice(device));
    if (!binding_ || !binding_->arenas) {
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "laser_hal.arena_bind requires pre-allocated StaticArenas");
    }
    if (offset_bytes < 0 || size_bytes <= 0) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "laser_hal.arena_bind invalid range offset=%" PRId64
          " size=%" PRId64,
          offset_bytes, size_bytes);
    }

    uint64_t base_ptr = 0;
    size_t cap_bytes = 0;
    int rc = laser_static_arenas_base_ptr(binding_->arenas, arena_kind,
                                          &base_ptr);
    if (rc != LASER_STATUS_OK || base_ptr == 0) {
      return MakeLaserErrorStatus(rc != LASER_STATUS_OK
                                      ? rc
                                      : LASER_STATUS_CAPACITY_ERROR,
                                  "arena_bind.base_ptr");
    }
    rc = laser_static_arenas_capacity_bytes(binding_->arenas, arena_kind,
                                            &cap_bytes);
    if (rc != LASER_STATUS_OK) {
      return MakeLaserErrorStatus(rc, "arena_bind.capacity_bytes");
    }
    if (static_cast<uint64_t>(offset_bytes) +
            static_cast<uint64_t>(size_bytes) >
        static_cast<uint64_t>(cap_bytes)) {
      return iree_make_status(
          IREE_STATUS_OUT_OF_RANGE,
          "laser_hal.arena_bind range [%" PRId64 ", %" PRId64
          ") exceeds arena %d capacity %zu",
          offset_bytes, offset_bytes + size_bytes, arena_kind, cap_bytes);
    }

    iree_hal_buffer_placement_t placement = iree_hal_buffer_placement_undefined();
    placement.device = device;
    placement.queue_affinity = IREE_HAL_QUEUE_AFFINITY_ANY;
    placement.flags = IREE_HAL_BUFFER_PLACEMENT_FLAG_INDETERMINATE_LIFETIME;

    iree_hal_buffer_t* raw_buf = nullptr;
    IREE_RETURN_IF_ERROR(iree_hal_cuda_buffer_wrap(
        placement, IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
        IREE_HAL_MEMORY_ACCESS_ALL, IREE_HAL_BUFFER_USAGE_DEFAULT,
        static_cast<iree_device_size_t>(cap_bytes),
        static_cast<iree_device_size_t>(offset_bytes),
        static_cast<iree_device_size_t>(size_bytes),
        IREE_HAL_CUDA_BUFFER_TYPE_EXTERNAL, static_cast<CUdeviceptr>(base_ptr),
        /*host_ptr=*/nullptr, iree_hal_buffer_release_callback_null(),
        host_allocator_, &raw_buf));

    if (binding_) ++binding_->arena_bind_count;
    return vm::assign_ref(raw_buf);
  }

  // Matches:
  // vm.import private @l2_prefetch(
  //   %device : !vm.ref<!hal.device>,
  //   %buffer : !vm.ref<!hal.buffer>,
  //   %bytes : i64,
  //   %channel_id : i32
  // )
  Status L2Prefetch(iree_hal_device_t* device, iree_hal_buffer_t* buffer,
                    int64_t bytes, int32_t channel_id) {
    IREE_RETURN_IF_ERROR(ValidateCudaDevice(device));
    if (!buffer) return OkStatus();
    if (channel_id < 0 || channel_id >= kNumHalChannels) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "laser_hal.l2_prefetch invalid channel_id %d",
                              channel_id);
    }

    laser_hal_runtime_handle_t rt = nullptr;
    IREE_RETURN_IF_ERROR(EnsureRuntime(&rt));

    const uint64_t ptr = ExtractCudaDevicePtr(buffer);
    const size_t buf_len =
        static_cast<size_t>(iree_hal_buffer_byte_length(buffer));
    const size_t prefetch_bytes =
        (bytes > 0) ? std::min(static_cast<size_t>(bytes), buf_len) : buf_len;
    const int rc = laser_hal_runtime_prefetch_l2_async(
        rt, ptr, prefetch_bytes, channel_id);
    if (rc != LASER_STATUS_OK) {
      return MakeLaserErrorStatus(rc, "l2_prefetch");
    }
    if (binding_) ++binding_->prefetch_count;
    return OkStatus();
  }

 private:
  iree_status_t ValidateCudaDevice(iree_hal_device_t* device) const {
    if (!device) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "laser_hal requires a non-null CUDA HAL device");
    }
    if (!iree_hal_cuda_device_context(device)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "laser_hal requires an iree_hal_cuda device context");
    }
    return iree_ok_status();
  }

  iree_status_t EnsureRuntime(laser_hal_runtime_handle_t* out_rt) {
    if (binding_ && binding_->runtime) {
      *out_rt = binding_->runtime;
      return iree_ok_status();
    }
    if (!owned_runtime_) {
      const int32_t device_id = binding_ ? binding_->device_id : 0;
      const int rc = laser_hal_runtime_create(device_id, &owned_runtime_);
      if (rc != LASER_STATUS_OK) {
        return MakeLaserErrorStatus(rc, "runtime_create");
      }
    }
    *out_rt = owned_runtime_;
    return iree_ok_status();
  }

  struct CachedKernelSpec {
    std::string kernel_id;
    RegisteredKernelMeta entry;
  };

  const CachedKernelSpec& ResolveKernelSpec(iree_vm_buffer_t* kernel_id_buf) {
    const iree_string_view_t spec_sv = iree_vm_buffer_as_string(kernel_id_buf);
    spec_key_scratch_.assign(spec_sv.data, spec_sv.size);
    auto it = parsed_spec_cache_.find(spec_key_scratch_);
    if (it != parsed_spec_cache_.end()) {
      return it->second;
    }
    CachedKernelSpec cached;
    laser_kernel_shape_meta_init(&cached.entry.meta);
    ParseInlineKernelSpec(std::string_view(spec_sv.data, spec_sv.size),
                          &cached.kernel_id, &cached.entry);
    auto meta_it = kernel_metas_.find(cached.kernel_id);
    if (meta_it != kernel_metas_.end() &&
        spec_sv.size == cached.kernel_id.size()) {
      cached.entry = meta_it->second;
    }
    auto [inserted, _] =
        parsed_spec_cache_.emplace(spec_key_scratch_, std::move(cached));
    return inserted->second;
  }

  iree_allocator_t host_allocator_;
  iree_laser_hal_binding_t* binding_;
  laser_hal_runtime_handle_t owned_runtime_ = nullptr;
  int32_t last_fallback_channel_ = -1;
  std::unordered_map<std::string, RegisteredKernelMeta> kernel_metas_;
  std::unordered_map<std::string, CachedKernelSpec> parsed_spec_cache_;
  std::string spec_key_scratch_;
};

static const vm::NativeFunction<LaserHalModuleState> kLaserHalFunctions[] = {
    vm::MakeNativeFunction("cmd_dispatch", &LaserHalModuleState::CmdDispatch),
    vm::MakeNativeFunction("arena_bind", &LaserHalModuleState::ArenaBind),
    vm::MakeNativeFunction("l2_prefetch", &LaserHalModuleState::L2Prefetch),
};

class LaserHalModule final : public vm::NativeModule<LaserHalModuleState> {
 public:
  LaserHalModule(iree_vm_instance_t* instance, iree_allocator_t host_allocator,
                 iree_laser_hal_binding_t* binding)
      : vm::NativeModule<LaserHalModuleState>(
            "laser_hal", /*version=*/0, instance, host_allocator,
            iree::span<const vm::NativeFunction<LaserHalModuleState>>(
                kLaserHalFunctions)),
        binding_(binding) {}

  StatusOr<std::unique_ptr<LaserHalModuleState>> CreateState(
      iree_allocator_t host_allocator) override {
    return std::make_unique<LaserHalModuleState>(host_allocator, binding_);
  }

  StatusOr<std::unique_ptr<LaserHalModuleState>> ForkState(
      LaserHalModuleState* /*parent_state*/,
      iree_allocator_t host_allocator) override {
    return CreateState(host_allocator);
  }

 private:
  iree_laser_hal_binding_t* binding_;
};

}  // namespace

extern "C" iree_status_t iree_laser_hal_module_create(
    iree_vm_instance_t* instance, iree_laser_hal_binding_t* binding,
    iree_allocator_t host_allocator, iree_vm_module_t** out_module) {
  IREE_ASSERT_ARGUMENT(instance);
  IREE_ASSERT_ARGUMENT(out_module);
  auto module =
      std::make_unique<LaserHalModule>(instance, host_allocator, binding);
  *out_module = module.release()->interface();
  return iree_ok_status();
}
