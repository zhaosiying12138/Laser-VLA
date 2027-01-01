// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_DIALECT_LASERVLA_ATTRS
#define IREE_DIALECT_LASERVLA_ATTRS

include "iree/compiler/Dialect/LaserVLA/IR/LaserVLABase.td"

//===----------------------------------------------------------------------===//
// Enums
//===----------------------------------------------------------------------===//

class LaserVLA_I32Enum<string ns, string name, string summary, list<I32EnumAttrCase> cases>
    : I32EnumAttr<name, summary, cases> {
  let cppNamespace = ns;
  let genSpecializedAttr = 0;
}

def ElemFmt_BF16  : I32EnumAttrCase<"BF16", 0>;
def ElemFmt_FP8   : I32EnumAttrCase<"FP8", 1>;
def ElemFmt_MXFP8 : I32EnumAttrCase<"MXFP8", 2>;
def ElemFmt_NVFP4 : I32EnumAttrCase<"NVFP4", 3>;
def ElemFmt_INT8  : I32EnumAttrCase<"INT8", 4>;
def ElemFmt_FP32  : I32EnumAttrCase<"FP32", 5>;
def ElemFmt_FP16  : I32EnumAttrCase<"FP16", 6>;

def ElemFmtEnum : LaserVLA_I32Enum<
    "::mlir::iree_compiler::IREE::LaserVLA",
    "ElemFmt", "Element quantization format", [
  ElemFmt_BF16, ElemFmt_FP8, ElemFmt_MXFP8, ElemFmt_NVFP4,
  ElemFmt_INT8, ElemFmt_FP32, ElemFmt_FP16
]>;

def ScaleFmt_NONE : I32EnumAttrCase<"NONE", 0>;
def ScaleFmt_E8M0 : I32EnumAttrCase<"E8M0", 1>;
def ScaleFmt_E4M3 : I32EnumAttrCase<"E4M3", 2>;

def ScaleFmtEnum : LaserVLA_I32Enum<
    "::mlir::iree_compiler::IREE::LaserVLA",
    "ScaleFmt", "Block scale factor format", [
  ScaleFmt_NONE, ScaleFmt_E8M0, ScaleFmt_E4M3
]>;

def ScaleLayout_LINEAR         : I32EnumAttrCase<"LINEAR", 0>;
def ScaleLayout_SWIZZLED_128X4 : I32EnumAttrCase<"SWIZZLED_128X4", 1>;

def ScaleLayoutEnum : LaserVLA_I32Enum<
    "::mlir::iree_compiler::IREE::LaserVLA",
    "ScaleLayout", "Scale factor memory layout", [
  ScaleLayout_LINEAR, ScaleLayout_SWIZZLED_128X4
]>;

def OpRole_GEMM             : I32EnumAttrCase<"GEMM", 0>;
def OpRole_Attention        : I32EnumAttrCase<"Attention", 1>;
def OpRole_LinearRecurrence : I32EnumAttrCase<"LinearRecurrence", 2>;
def OpRole_Norm             : I32EnumAttrCase<"Norm", 3>;
def OpRole_Elementwise      : I32EnumAttrCase<"Elementwise", 4>;
def OpRole_ImagePack        : I32EnumAttrCase<"ImagePack", 5>;
def OpRole_Integrators      : I32EnumAttrCase<"Integrators", 6>;

def OpRoleKindEnum : LaserVLA_I32Enum<
    "::mlir::iree_compiler::IREE::LaserVLA",
    "OpRoleKind", "Algebraic operator role", [
  OpRole_GEMM, OpRole_Attention, OpRole_LinearRecurrence,
  OpRole_Norm, OpRole_Elementwise, OpRole_ImagePack, OpRole_Integrators
]>;

def Epilogue_NONE         : I32EnumAttrCase<"NONE", 0>;
def Epilogue_GELU         : I32EnumAttrCase<"GELU", 1>;
def Epilogue_SILU         : I32EnumAttrCase<"SILU", 2>;
def Epilogue_RMSNORM      : I32EnumAttrCase<"RMSNORM", 3>;
def Epilogue_RESIDUAL_ADD : I32EnumAttrCase<"RESIDUAL_ADD", 4>;

def EpilogueKindEnum : LaserVLA_I32Enum<
    "::mlir::iree_compiler::IREE::LaserVLA::VLA",
    "EpilogueKind", "Fused epilogue kind", [
  Epilogue_NONE, Epilogue_GELU, Epilogue_SILU,
  Epilogue_RMSNORM, Epilogue_RESIDUAL_ADD
]>;

def Integrator_Euler    : I32EnumAttrCase<"euler", 0>;
def Integrator_Midpoint : I32EnumAttrCase<"midpoint", 1>;

def IntegratorKindEnum : LaserVLA_I32Enum<
    "::mlir::iree_compiler::IREE::LaserVLA::VLA",
    "IntegratorKind", "ODE solver integrator", [
  Integrator_Euler, Integrator_Midpoint
]>;

// Matches HAL_CH_IO=0, HAL_CH_DECODE=1, HAL_CH_COMPUTE=2, HAL_CH_ACTION=3
def Lane_IO      : I32EnumAttrCase<"IO", 0>;
def Lane_Decode  : I32EnumAttrCase<"Decode", 1>;
def Lane_Compute : I32EnumAttrCase<"Compute", 2>;
def Lane_Action  : I32EnumAttrCase<"Action", 3>;

def LaneKindEnum : LaserVLA_I32Enum<
    "::mlir::iree_compiler::IREE::LaserVLA::Sched",
    "LaneKind", "4-channel HAL execution lane", [
  Lane_IO, Lane_Decode, Lane_Compute, Lane_Action
]>;

def RingLayout_MirroredRingBuffer : I32EnumAttrCase<"MirroredRingBuffer", 0>;
def RingLayout_MultiSegmentRing   : I32EnumAttrCase<"MultiSegmentRing", 1>;

def RingLayoutKindEnum : LaserVLA_I32Enum<
    "::mlir::iree_compiler::IREE::LaserVLA::State",
    "RingLayoutKind", "Persistent state ring layout", [
  RingLayout_MirroredRingBuffer, RingLayout_MultiSegmentRing
]>;

def Hazard_RAW : I32EnumAttrCase<"RAW", 0>;
def Hazard_WAR : I32EnumAttrCase<"WAR", 1>;
def Hazard_WAW : I32EnumAttrCase<"WAW", 2>;

def HazardKindEnum : LaserVLA_I32Enum<
    "::mlir::iree_compiler::IREE::LaserVLA::State",
    "HazardKind", "State memory hazard class", [
  Hazard_RAW, Hazard_WAR, Hazard_WAW
]>;

def Arena_ConstantBank    : I32EnumAttrCase<"ConstantBank", 0>;
def Arena_TransientArena  : I32EnumAttrCase<"TransientArena", 1>;
def Arena_MultiReaderSlot : I32EnumAttrCase<"MultiReaderSlot", 2>;
def Arena_SessionArena    : I32EnumAttrCase<"SessionArena", 3>;

def ArenaKindEnum : LaserVLA_I32Enum<
    "::mlir::iree_compiler::IREE::LaserVLA::HAL",
    "ArenaKind", "Static VRAM arena slab kind", [
  Arena_ConstantBank, Arena_TransientArena, Arena_MultiReaderSlot, Arena_SessionArena
]>;

def ExecMode_DeviceOnly   : I32EnumAttrCase<"device_only", 0>;
def ExecMode_HostAssisted : I32EnumAttrCase<"host_assisted", 1>;
def ExecMode_Megakernel   : I32EnumAttrCase<"megakernel", 2>;

def ExecModeKindEnum : LaserVLA_I32Enum<
    "::mlir::iree_compiler::IREE::LaserVLA::HAL",
    "ExecModeKind", "HAL lowering execution mode", [
  ExecMode_DeviceOnly, ExecMode_HostAssisted, ExecMode_Megakernel
]>;

//===----------------------------------------------------------------------===//
// vla Dialect Attributes
//===----------------------------------------------------------------------===//

def EpilogueKindAttr : EnumAttr<Vla_Dialect, EpilogueKindEnum, "epilogue"> {
  let assemblyFormat = "$value";
}

def IntegratorKindAttr : EnumAttr<Vla_Dialect, IntegratorKindEnum, "integrator"> {
  let assemblyFormat = "$value";
}

def QuantDomainAttr : AttrDef<Vla_Dialect, "QuantDomain"> {
  let mnemonic = "quant_domain";
  let summary = "Quantization domain specification (format, block size, scales, epilogue).";
  let parameters = (ins
    "::mlir::iree_compiler::IREE::LaserVLA::ElemFmt":$elem_fmt,
    "int32_t":$block_size,
    "::mlir::iree_compiler::IREE::LaserVLA::ScaleFmt":$scale_fmt,
    "::mlir::iree_compiler::IREE::LaserVLA::ScaleLayout":$sf_layout,
    "::mlir::iree_compiler::IREE::LaserVLA::VLA::EpilogueKind":$epilogue
  );
  let assemblyFormat = "`<` `elem_fmt` `=` $elem_fmt `,` `block_size` `=` $block_size `,` `scale_fmt` `=` $scale_fmt `,` `sf_layout` `=` $sf_layout `,` `epilogue` `=` $epilogue `>`";
}

//===----------------------------------------------------------------------===//
// laser_sched Dialect Attributes
//===----------------------------------------------------------------------===//

def LaneKindAttr : EnumAttr<LaserSched_Dialect, LaneKindEnum, "lane"> {
  let assemblyFormat = "`<` $value `>`";
}

def LogicalEpochAttr : AttrDef<LaserSched_Dialect, "LogicalEpoch"> {
  let mnemonic = "epoch";
  let summary = "Timely-Dataflow 4D logical epoch (session, frame, step, loop).";
  let parameters = (ins
    "int32_t":$session,
    "int32_t":$frame,
    "int32_t":$step,
    "int32_t":$loop
  );
  let assemblyFormat = "`<` `session` `=` $session `,` `frame` `=` $frame `,` `step` `=` $step `,` `loop` `=` $loop `>`";
}

def ResourceSliceAttr : AttrDef<LaserSched_Dialect, "ResourceSlice"> {
  let mnemonic = "resource_slice";
  let summary = "DES-predicted or profiled hardware resource reservation slice.";
  let parameters = (ins
    StringRefParameter<"resource identifier">:$resource_id,
    StringRefParameter<"planning phase (static_est | des_simulated | profiled)">:$phase,
    "FloatAttr":$t_start_us,
    "FloatAttr":$t_end_us,
    "FloatAttr":$unit_share,
    "FloatAttr":$bw_gbs
  );
  let assemblyFormat = "`<` `resource_id` `=` $resource_id `,` `phase` `=` $phase `,` `t_start_us` `=` $t_start_us `,` `t_end_us` `=` $t_end_us `,` `unit_share` `=` $unit_share `,` `bw_gbs` `=` $bw_gbs `>`";
}

//===----------------------------------------------------------------------===//
// laser_state Dialect Attributes
//===----------------------------------------------------------------------===//

def RingLayoutKindAttr : EnumAttr<LaserState_Dialect, RingLayoutKindEnum, "ring_layout"> {
  let assemblyFormat = "`<` $value `>`";
}

def HazardKindAttr : EnumAttr<LaserState_Dialect, HazardKindEnum, "hazard_kind"> {
  let assemblyFormat = "$value";
}

//===----------------------------------------------------------------------===//
// laser_hal Dialect Attributes
//===----------------------------------------------------------------------===//

def ArenaKindAttr : EnumAttr<LaserHal_Dialect, ArenaKindEnum, "arena_kind"> {
  let assemblyFormat = "`<` $value `>`";
}

def ExecModeKindAttr : EnumAttr<LaserHal_Dialect, ExecModeKindEnum, "exec_mode"> {
  let assemblyFormat = "$value";
}

def KernelProvenanceAttr : AttrDef<LaserHal_Dialect, "KernelProvenance"> {
  let mnemonic = "provenance";
  let summary = "Cross-framework microkernel attribution & provenance record.";
  let parameters = (ins
    StringRefParameter<"kernel_id">:$kernel_id,
    StringRefParameter<"origin_kind">:$origin_kind,
    StringRefParameter<"source_repo">:$source_repo,
    StringRefParameter<"commit_or_version">:$commit_or_version,
    StringRefParameter<"source_file">:$source_file,
    StringRefParameter<"original_symbol">:$original_symbol,
    StringRefParameter<"license">:$license
  );
  let assemblyFormat = "`<` `kernel_id` `=` $kernel_id `,` `origin_kind` `=` $origin_kind `,` `source_repo` `=` $source_repo `,` `commit_or_version` `=` $commit_or_version `,` `source_file` `=` $source_file `,` `original_symbol` `=` $original_symbol `,` `license` `=` $license `>`";
}

def KernelCandidateAttr : AttrDef<LaserHal_Dialect, "KernelCandidate"> {
  let mnemonic = "candidate";
  let summary = "Pareto-pruned SM120 kernel candidate with analytical cost estimates.";
  let parameters = (ins
    StringRefParameter<"kernel_id">:$kernel_id,
    StringRefParameter<"provenance_id">:$provenance_id,
    "::mlir::iree_compiler::IREE::LaserVLA::VLA::QuantDomainAttr":$quant_domain,
    "::mlir::iree_compiler::IREE::LaserVLA::VLA::EpilogueKind":$epilogue_kind,
    "::mlir::iree_compiler::IREE::LaserVLA::HAL::ExecModeKind":$exec_mode,
    "FloatAttr":$est_latency_us,
    "int64_t":$est_bw_bytes,
    "int64_t":$est_vram_bytes,
    "int64_t":$w_set_bytes
  );
  let assemblyFormat = "`<` `kernel_id` `=` $kernel_id `,` `provenance_id` `=` $provenance_id `,` `quant_domain` `=` $quant_domain `,` `epilogue_kind` `=` $epilogue_kind `,` `exec_mode` `=` $exec_mode `,` `est_latency_us` `=` $est_latency_us `,` `est_bw_bytes` `=` $est_bw_bytes `,` `est_vram_bytes` `=` $est_vram_bytes `,` `w_set_bytes` `=` $w_set_bytes `>`";
}

#endif // IREE_DIALECT_LASERVLA_ATTRS
