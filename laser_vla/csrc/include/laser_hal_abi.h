#pragma once

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
extern "C" {
#else
#include <stddef.h>
#include <stdint.h>
#endif

typedef enum LaserDtype {
  LASER_DTYPE_FP32 = 0,
  LASER_DTYPE_FP16 = 1,
  LASER_DTYPE_BF16 = 2,
  LASER_DTYPE_FP8_E4M3 = 3,
  LASER_DTYPE_UINT8 = 4,
  LASER_DTYPE_INT32 = 5,
  LASER_DTYPE_E8M0 = 6,
  LASER_DTYPE_FP4_E2M1 = 7,
  LASER_DTYPE_INT8 = 8,
  LASER_DTYPE_UE4M3 = 9,
  LASER_DTYPE_INT64 = 10
} LaserDtype;

typedef enum LaserPrecisionMode {
  LASER_PRECISION_BF16 = 0,
  LASER_PRECISION_MXFP8 = 1,
  LASER_PRECISION_NVFP4 = 2,
  LASER_PRECISION_INT8 = 3,
  LASER_PRECISION_FP8 = 4
} LaserPrecisionMode;

typedef enum LaserEpilogueKind {
  LASER_EPILOGUE_NONE = 0,
  LASER_EPILOGUE_GELU = 1,
  LASER_EPILOGUE_SILU = 2,
  LASER_EPILOGUE_RMSNORM = 3,
  LASER_EPILOGUE_RESIDUAL_ADD = 4,
  LASER_EPILOGUE_SWIGLU = 5,
  LASER_EPILOGUE_GEGLU = 6,
  LASER_EPILOGUE_RES_RMSNORM = 7,
  LASER_EPILOGUE_RES_ADARMS = 8
} LaserEpilogueKind;

typedef enum LaserScaleLayout {
  LASER_SF_LINEAR = 0,
  LASER_SF_SWIZZLED_128X4 = 1,
  LASER_SF_NK_TILE256 = 2,
  LASER_SF_NK_TILE128 = 3
} LaserScaleLayout;

typedef struct KernelProvenanceC {
  const char* kernel_id;
  const char* origin_kind;
  const char* source_repo;
  const char* commit_or_version;
  const char* source_file;
  const char* original_symbol;
  const char* authors_or_org;
  const char* license;
  int attribution_header_verified;
} KernelProvenanceC;

typedef struct LaserTensorDesc {
  uint64_t data_ptr;
  int32_t ndim;
  int64_t shape[8];
  int64_t stride[8];
  int32_t dtype;
} LaserTensorDesc;

typedef struct LaunchConfig {
  uint32_t grid_x;
  uint32_t grid_y;
  uint32_t grid_z;
  uint32_t block_x;
  uint32_t block_y;
  uint32_t block_z;
  uint32_t shared_mem_bytes;
  int32_t enable_pdl;
  int32_t channel_id;
} LaunchConfig;

typedef struct BusEnvelopeC {
  uint64_t seq_id;
  uint64_t timestamp_ns;
  uint64_t payload_bytes;
  uint32_t slot_idx;
  uint32_t valid;
} BusEnvelopeC;

typedef struct ArenaSlab {
  int32_t kind;  // 0=constant, 1=transient, 2=shared, 3=session
  uint64_t base_ptr;
  uint64_t capacity_bytes;
  uint64_t used_bytes;
  int32_t device_id;
  int32_t host_pinned;
} ArenaSlab;

typedef struct RingSegmentDesc {
  uint64_t device_ptr;
  uint64_t elem_bytes;
  uint32_t segment_id;
  uint32_t start_token;
  uint32_t token_count;
  uint32_t reserved;
} RingSegmentDesc;

typedef struct ActionStepDesc {
  uint64_t w_in_ptr;
  uint64_t w_out_ptr;
  uint64_t norm_w_ptr;
  uint64_t bias_ptr;
  uint32_t step_idx;
  uint32_t layer_count;
  float dt;
  float eps;
  uint32_t act_kind;  // 0=none, 1=gelu, 2=silu
  uint32_t reserved;
} ActionStepDesc;

// Flat 7-opcode ActionLoop Bytecode ABI (shared between compiler & SM120 runtime)
#define LASER_ACTION_MAX_SLOTS 288u
#define LASER_ACTION_SLOT_BYTECODE 0u
#define LASER_ACTION_SLOT_SCRATCH 1u
#define LASER_ACTION_SLOT_IN_BASE 2u    /* inputs[1 + i] -> slot 2 + i (max 256) */
#define LASER_ACTION_SLOT_OUT_BASE 258u /* outputs[o]    -> slot 258 + o (max 30) */
#define LASER_ACTION_SLOT_NULL 0xFFFFu

typedef enum LaserActionOpcode {
  LASER_ACT_OP_NORM_ADA = 0,
  LASER_ACT_OP_GEMM_SKINNY = 1,
  LASER_ACT_OP_QKV_ROPE_SPLIT = 2,
  LASER_ACT_OP_ATTN_SPLITKV = 3,
  LASER_ACT_OP_ACT_GLU = 4,
  LASER_ACT_OP_ELEM_OR_SLICE = 5,
  LASER_ACT_OP_GATHER_STEP = 6
} LaserActionOpcode;

typedef enum LaserActionSubOp {
  LASER_ACT_SUB_COPY = 0,
  LASER_ACT_SUB_AXPBY = 1,
  LASER_ACT_SUB_MUL = 2,
  LASER_ACT_SUB_ADD = 3,
  LASER_ACT_SUB_AFFINE = 4,
  LASER_ACT_SUB_BF16_TO_F32 = 5,
  LASER_ACT_SUB_F32_TO_BF16 = 6
} LaserActionSubOp;

typedef enum LaserActionGluKind {
  LASER_ACT_GLU_SWIGLU = 0,
  LASER_ACT_GLU_GEGLU = 1,
  LASER_ACT_GLU_GELU = 2,
  LASER_ACT_GLU_SILU = 3,
  LASER_ACT_GLU_RELU = 4
} LaserActionGluKind;

typedef struct ActionPtrRef {
  uint64_t byte_offset;
  uint16_t slot;
  uint16_t flags;
  uint32_t reserved;
} ActionPtrRef;

typedef struct ActionOpDesc {
  uint32_t opcode;  // LaserActionOpcode
  uint32_t flags;
  uint32_t d0;
  uint32_t d1;
  uint32_t d2;
  uint32_t d3;
  float f0;
  float f1;
  uint32_t aux[4];
  ActionPtrRef in[6];
  ActionPtrRef out[3];
} ActionOpDesc;  // 192 bytes

typedef struct ActionPtrTable {
  uint64_t ptrs[LASER_ACTION_MAX_SLOTS];
  uint32_t num_inputs;
  uint32_t num_outputs;
  uint64_t scratch_bytes;
} ActionPtrTable;

// Self-contained DLPack ABI structs matching DLPack >= 1.0 / PyTorch / IREE
typedef struct LaserDLDevice {
  int32_t device_type;
  int32_t device_id;
} LaserDLDevice;

typedef struct LaserDLDataType {
  uint8_t code;
  uint8_t bits;
  uint16_t lanes;
} LaserDLDataType;

typedef struct LaserDLTensor {
  void* data;
  LaserDLDevice device;
  int32_t ndim;
  LaserDLDataType dtype;
  int64_t* shape;
  int64_t* strides;
  uint64_t byte_offset;
} LaserDLTensor;

typedef struct LaserDLManagedTensor {
  LaserDLTensor dl_tensor;
  void* manager_ctx;
  void (*deleter)(struct LaserDLManagedTensor* self);
} LaserDLManagedTensor;

#ifdef __cplusplus
}
#endif
