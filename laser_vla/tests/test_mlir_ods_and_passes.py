"""Black-box acceptance tests for Laser-VLA MLIR ODS dialects and C++ passes."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LASER_VLA_OPT = REPO_ROOT / "build" / "iree" / "tools" / "laser_vla_opt" / "laser-vla-opt"
MLIR_ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "mlir"


def _run_opt(mlir_text: str, args: list[str], tmp_path: Path, name: str = "in.mlir") -> subprocess.CompletedProcess[str]:
    assert LASER_VLA_OPT.is_file(), f"Missing laser-vla-opt at {LASER_VLA_OPT}"
    in_path = tmp_path / name
    in_path.write_text(mlir_text, encoding="utf-8")
    return subprocess.run(
        [str(LASER_VLA_OPT), str(in_path), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_show_dialects_contains_all_four_laser_vla_dialects() -> None:
    proc = subprocess.run(
        [str(LASER_VLA_OPT), "--show-dialects"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for dialect in ("vla", "laser_sched", "laser_state", "laser_hal"):
        assert re.search(rf"\b{dialect}\b", proc.stdout), f"Missing dialect {dialect!r} in --show-dialects"


def test_ods_generic_roundtrip_all_four_dialects(tmp_path: Path) -> None:
    ods_mlir = """
module {
  func.func @ods_roundtrip(
      %inv: tensor<1x16xbf16>,
      %init: tensor<1x16xbf16>,
      %tbl: tensor<8x16xbf16>,
      %x: tensor<256x512xbf16>,
      %y: tensor<256x512xbf16>,
      %state_val: tensor<1x16xbf16>) -> (tensor<1x16xbf16>, tensor<256x512xbf16>) {
    %sel = vla.indexed_param_select %tbl[2] : tensor<8x16xbf16> -> tensor<1x16xbf16>
    %qc = vla.quant_cast %x : tensor<256x512xbf16> -> tensor<256x512xbf16>
      from #vla.quant_domain<elem_fmt = BF16, block_size = 1, scale_fmt = NONE, sf_layout = LINEAR, epilogue = NONE>
      to #vla.quant_domain<elem_fmt = MXFP8, block_size = 32, scale_fmt = E8M0, sf_layout = SWIZZLED_128X4, epilogue = SILU>
    %epi = vla.epilogue_fuse %qc : tensor<256x512xbf16> -> tensor<256x512xbf16>
      domain #vla.quant_domain<elem_fmt = MXFP8, block_size = 32, scale_fmt = E8M0, sf_layout = SWIZZLED_128X4, epilogue = SILU>
      epilogue SILU
    %loop_res = vla.iterative_solver_loop steps = 4, dt = 2.500000e-01, integrator = midpoint
      invariants (%inv : tensor<1x16xbf16>)
      init (%init : tensor<1x16xbf16>) {
    ^bb0(%b_inv: tensor<1x16xbf16>, %b_state: tensor<1x16xbf16>):
      vla.yield %b_state : tensor<1x16xbf16>
    } <{epoch = #laser_sched.epoch<session = 0, frame = 0, step = 0, loop = 0>}> : tensor<1x16xbf16>

    %stage_res = laser_sched.stage_region "stage_0" lane = <Compute> {
      laser_sched.yield %epi : tensor<256x512xbf16>
    } : tensor<256x512xbf16>
    %mega_res = laser_sched.mega_kernel_region "mega_0" w_set = 1048576, steps = 4 {
      laser_sched.yield %loop_res : tensor<1x16xbf16>
    } <{bypass_l1_mailbox = true, sram_banks = 4 : i32}> : tensor<1x16xbf16>
    %ev = laser_sched.event_edge "stage_0" (<Compute>) -> "mega_0" (<Action>) ready = 1.000000e+01 start = 1.200000e+01 event = 1 -> i1
    %wire = laser_sched.static_bus_wire 0 -> 1 epoch = 0 vc = [1, 0, 0, 0] pruned = false -> i1
    %pdl = laser_sched.pdl_cascade "stage_0" -> "mega_0" channel = 3 enabled = true -> i1

    %reg = laser_state.alloc_region "kv_ring" layout = <MirroredRingBuffer> window = 4 elem_bytes = 512 -> !laser_state.region<[4, 16], bf16, MirroredRingBuffer, window = 4>
    %reg_w = laser_state.staged_write %state_val into %reg : tensor<1x16xbf16>, !laser_state.region<[4, 16], bf16, MirroredRingBuffer, window = 4> -> !laser_state.region<[4, 16], bf16, MirroredRingBuffer, window = 4> step = 1 hazard = WAR
    %reg_c = laser_state.commit %reg_w : !laser_state.region<[4, 16], bf16, MirroredRingBuffer, window = 4> -> !laser_state.region<[4, 16], bf16, MirroredRingBuffer, window = 4> step_id = 1 t_commit = 10
    %rv = laser_state.read_view %reg_c : !laser_state.region<[4, 16], bf16, MirroredRingBuffer, window = 4> -> tensor<1x16xbf16> step = 1 hazard = RAW
    %segs = laser_state.ring_segments %reg_c : !laser_state.region<[4, 16], bf16, MirroredRingBuffer, window = 4> -> tensor<2x4xi64> max_segments = 2
    %reg_rb = laser_state.rollback %reg_c : !laser_state.region<[4, 16], bf16, MirroredRingBuffer, window = 4> -> !laser_state.region<[4, 16], bf16, MirroredRingBuffer, window = 4> step_id = 2
    laser_state.retire %reg_rb : !laser_state.region<[4, 16], bf16, MirroredRingBuffer, window = 4> t_retire = 12

    %slice = laser_hal.arena_bind "act_buf" -> !laser_hal.arena_slice<TransientArena, offset = 0, size = 4096, align = 256> kind = <TransientArena> offset = 0 size = 4096 align = 256
    laser_hal.l2_prefetch %y : tensor<256x512xbf16> bytes = 262144 lane = <IO> lead = 1
    %cd = laser_hal.custom_dispatch "laser_uint8_image_pack_sm120" ins(%y : tensor<256x512xbf16>) -> tensor<256x512xbf16> mode = device_only lane = <Decode> pdl = false <{
      block_xyz = array<i32: 128, 1, 1>,
      grid_xyz = array<i32: 16, 1, 1>,
      provenance = #laser_hal.provenance<kernel_id = "laser_uint8_image_pack_sm120", origin_kind = "original_laser_vla", source_repo = "laser-vla-local", commit_or_version = "phase2-sm120", source_file = "csrc/kernels/uint8_image_pack.cu", original_symbol = "laser_uint8_image_pack_sm120", license = "Apache-2.0">,
      quant_domain = #vla.quant_domain<elem_fmt = BF16, block_size = 1, scale_fmt = NONE, sf_layout = LINEAR, epilogue = NONE>,
      shared_mem_bytes = 0 : i32
    }>
    return %mega_res, %cd : tensor<1x16xbf16>, tensor<256x512xbf16>
  }
}
"""
    generic_proc = _run_opt(ods_mlir, ["--mlir-print-op-generic"], tmp_path, "ods.mlir")
    assert generic_proc.returncode == 0, generic_proc.stderr
    assert '"vla.iterative_solver_loop"' in generic_proc.stdout
    assert '"laser_sched.stage_region"' in generic_proc.stdout
    assert '"laser_state.alloc_region"' in generic_proc.stdout
    assert '"laser_hal.custom_dispatch"' in generic_proc.stdout

    pretty_proc = _run_opt(generic_proc.stdout, [], tmp_path, "ods_generic.mlir")
    assert pretty_proc.returncode == 0, pretty_proc.stderr
    for op_name in (
        "vla.indexed_param_select",
        "vla.quant_cast",
        "vla.epilogue_fuse",
        "vla.iterative_solver_loop",
        "laser_sched.stage_region",
        "laser_sched.mega_kernel_region",
        "laser_sched.event_edge",
        "laser_sched.static_bus_wire",
        "laser_sched.pdl_cascade",
        "laser_state.alloc_region",
        "laser_state.staged_write",
        "laser_state.commit",
        "laser_state.read_view",
        "laser_state.ring_segments",
        "laser_state.rollback",
        "laser_state.retire",
        "laser_hal.arena_bind",
        "laser_hal.l2_prefetch",
        "laser_hal.custom_dispatch",
    ):
        assert op_name in pretty_proc.stdout


def test_licm_pass_hoists_loop_invariant_and_dedups_unrolled_stages(tmp_path: Path) -> None:
    mlir_src = """
module {
  util.global private @prefix_w = dense<1.0> : tensor<16x16xbf16>
  func.func @licm_test(%a: tensor<16x16xbf16>, %f0: f32, %f1: f32, %init: tensor<16x16xbf16>) -> (tensor<16x16xbf16>, f32, tensor<8x16xbf16>, tensor<8x16xbf16>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %loop_out, %loop_scalar = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %init, %sacc = %f0) -> (tensor<16x16xbf16>, f32) {
      %inv_add = arith.addf %f0, %f1 : f32
      %inv_slice = tensor.extract_slice %a[0, 0] [16, 16] [1, 1] : tensor<16x16xbf16> to tensor<16x16xbf16>
      %next_s = arith.addf %sacc, %inv_add : f32
      scf.yield %inv_slice, %next_s : tensor<16x16xbf16>, f32
    }
    %w0 = util.global.load @prefix_w {laser.epoch = #laser_sched.epoch<session = 0, frame = 0, step = 0, loop = 0>} : tensor<16x16xbf16>
    %s0 = tensor.extract_slice %w0[0, 0] [8, 16] [1, 1] {laser.epoch = #laser_sched.epoch<session = 0, frame = 0, step = 0, loop = 0>} : tensor<16x16xbf16> to tensor<8x16xbf16>
    %w1 = util.global.load @prefix_w {laser.epoch = #laser_sched.epoch<session = 0, frame = 0, step = 1, loop = 0>} : tensor<16x16xbf16>
    %s1 = tensor.extract_slice %w1[0, 0] [8, 16] [1, 1] {laser.epoch = #laser_sched.epoch<session = 0, frame = 0, step = 1, loop = 0>} : tensor<16x16xbf16> to tensor<8x16xbf16>
    return %loop_out, %loop_scalar, %s0, %s1 : tensor<16x16xbf16>, f32, tensor<8x16xbf16>, tensor<8x16xbf16>
  }
}
"""
    proc = _run_opt(mlir_src, ["--laser-vla-licm"], tmp_path, "licm.mlir")
    assert proc.returncode == 0, proc.stderr
    assert "laser.licm_hoisted = true" in proc.stdout
    assert re.search(r"laser\.licm_hoisted_ops = [1-9]\d*", proc.stdout)
    assert re.search(r"laser\.licm_deduped_unrolled_ops = [1-9]\d*", proc.stdout)
    assert "MultiReaderSlot" in proc.stdout


def test_state_lift_and_stage_fusion_escape_promotion(tmp_path: Path) -> None:
    mlir_src = """
module {
  func.func @state_and_fusion(%x: tensor<2x8x16xbf16>, %s_init: tensor<1x4x32x32xbf16>) -> (tensor<1x8x16xbf16>, tensor<8x16xbf16>, tensor<1x4x32x32xbf16>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %loop_s = scf.for %i = %c0 to %c4 step %c1 iter_args(%st = %s_init) -> (tensor<1x4x32x32xbf16>) {
      %next_s = linalg.generic {
        indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
        iterator_types = ["parallel", "parallel", "parallel", "parallel"]
      } ins(%st : tensor<1x4x32x32xbf16>) outs(%st : tensor<1x4x32x32xbf16>) {
      ^bb0(%in: bf16, %out: bf16):
        %f = arith.extf %in : bf16 to f32
        %e = math.exp %f : f32
        %b = arith.truncf %e : f32 to bf16
        linalg.yield %b : bf16
      } -> tensor<1x4x32x32xbf16>
      scf.yield %next_s : tensor<1x4x32x32xbf16>
    }
    %h_slice = tensor.extract_slice %x[0, 0, 0] [1, 8, 16] [1, 1, 1] : tensor<2x8x16xbf16> to tensor<1x8x16xbf16>
    %h_flat = tensor.collapse_shape %h_slice [[0, 1], [2]] : tensor<1x8x16xbf16> into tensor<8x16xbf16>
    return %h_slice, %h_flat, %loop_s : tensor<1x8x16xbf16>, tensor<8x16xbf16>, tensor<1x4x32x32xbf16>
  }
}
"""
    proc = _run_opt(mlir_src, ["--laser-vla-state-lift", "--laser-vla-stage-fusion"], tmp_path, "state_fusion.mlir")
    assert proc.returncode == 0, proc.stderr
    assert "MirroredRingBuffer" in proc.stdout
    assert 'laser.state_hazards = ["RAW", "WAR", "WAW"]' in proc.stdout
    assert "laser_sched.stage_region" in proc.stdout
    assert re.search(r"laser\.escape_values_promoted = [1-9]\d*", proc.stdout)
    assert "laser.orig_op_id" in proc.stdout
    assert "laser.fused_stage_id" in proc.stdout


def test_quant_domain_sensitivity_and_tiers(tmp_path: Path) -> None:
    mlir_src = """
module {
  func.func @quant_tiers(
      %h0: tensor<256x512xbf16>, %w0: tensor<512x512xbf16>, %o0: tensor<256x512xbf16>,
      %h1: tensor<256x512xbf16>, %w1: tensor<512x512xbf16>, %o1: tensor<256x512xbf16>,
      %hs: tensor<16x512xbf16>, %ws: tensor<512x512xbf16>, %os: tensor<16x512xbf16>,
      %h2: tensor<256x512xbf16>, %w2: tensor<512x32xbf16>, %o2: tensor<256x32xbf16>)
      -> (tensor<256x512xbf16>, tensor<256x512xbf16>, tensor<16x512xbf16>, tensor<256x32xbf16>) {
    %r0 = linalg.matmul ins(%h0, %w0 : tensor<256x512xbf16>, tensor<512x512xbf16>) outs(%o0 : tensor<256x512xbf16>) -> tensor<256x512xbf16>
    %r1 = linalg.matmul ins(%h1, %w1 : tensor<256x512xbf16>, tensor<512x512xbf16>) outs(%o1 : tensor<256x512xbf16>) -> tensor<256x512xbf16>
    %rs = linalg.matmul ins(%hs, %ws : tensor<16x512xbf16>, tensor<512x512xbf16>) outs(%os : tensor<16x512xbf16>) -> tensor<16x512xbf16>
    %r2 = linalg.matmul ins(%h2, %w2 : tensor<256x512xbf16>, tensor<512x32xbf16>) outs(%o2 : tensor<256x32xbf16>) -> tensor<256x32xbf16>
    return %r0, %r1, %rs, %r2 : tensor<256x512xbf16>, tensor<256x512xbf16>, tensor<16x512xbf16>, tensor<256x32xbf16>
  }
}
"""
    mxfp8_proc = _run_opt(
        mlir_src,
        ["--laser-vla-quant-domain=quant-tier=mxfp8 mxfp8-min-m=192 batch-size=1"],
        tmp_path,
        "q_mxfp8.mlir",
    )
    assert mxfp8_proc.returncode == 0, mxfp8_proc.stderr
    assert "elem_fmt = MXFP8, block_size = 32, scale_fmt = E8M0, sf_layout = SWIZZLED_128X4" in mxfp8_proc.stdout
    assert "laser.quant_mxfp8_ops = 1" in mxfp8_proc.stdout
    # First head, last head (N=32 < 64), and small-M (M=16 < 192) remain BF16
    assert mxfp8_proc.stdout.count("elem_fmt = BF16, block_size = 1") == 3
    assert mxfp8_proc.stdout.count("elem_fmt = MXFP8, block_size = 32") == 1

    nvfp4_proc = _run_opt(
        mlir_src,
        ["--laser-vla-quant-domain=quant-tier=nvfp4_mixed mxfp8-min-m=192 batch-size=1"],
        tmp_path,
        "q_nvfp4.mlir",
    )
    assert nvfp4_proc.returncode == 0, nvfp4_proc.stderr
    assert "elem_fmt = NVFP4, block_size = 16, scale_fmt = E4M3, sf_layout = SWIZZLED_128X4" in nvfp4_proc.stdout
    assert "laser.quant_nvfp4_ops = 1" in nvfp4_proc.stdout


def test_lower_laser_hal_abi_split(tmp_path: Path) -> None:
    mlir_src = """
module {
  func.func @abi_split(%x: tensor<256x512xbf16>) -> tensor<256x512xbf16> {
    %a = laser_hal.custom_dispatch "laser_uint8_image_pack_sm120" ins(%x : tensor<256x512xbf16>) -> tensor<256x512xbf16> mode = device_only lane = <Decode> pdl = false <{
      block_xyz = array<i32: 128, 1, 1>,
      grid_xyz = array<i32: 16, 1, 1>,
      provenance = #laser_hal.provenance<kernel_id = "laser_uint8_image_pack_sm120", origin_kind = "original_laser_vla", source_repo = "laser-vla-local", commit_or_version = "phase2-sm120", source_file = "csrc/kernels/uint8_image_pack.cu", original_symbol = "laser_uint8_image_pack_sm120", license = "Apache-2.0">,
      quant_domain = #vla.quant_domain<elem_fmt = BF16, block_size = 1, scale_fmt = NONE, sf_layout = LINEAR, epilogue = NONE>,
      shared_mem_bytes = 0 : i32
    }>
    %b = laser_hal.custom_dispatch "laser_mxfp8_epilogue_gemm_sm120" ins(%a : tensor<256x512xbf16>) -> tensor<256x512xbf16> mode = host_assisted lane = <Compute> pdl = false <{
      block_xyz = array<i32: 128, 1, 1>,
      grid_xyz = array<i32: 16, 1, 1>,
      provenance = #laser_hal.provenance<kernel_id = "laser_mxfp8_epilogue_gemm_sm120", origin_kind = "adapted_pattern", source_repo = "https://github.com/infinigence/ApxInf.git", commit_or_version = "b6f0d9036d7383aa87540570a4cd50ca27c15d4d", source_file = "crates/apxinf-cuda-new/native/kernels/custom/gemm.cuh", original_symbol = "finish", license = "Apache-2.0">,
      quant_domain = #vla.quant_domain<elem_fmt = MXFP8, block_size = 32, scale_fmt = E8M0, sf_layout = SWIZZLED_128X4, epilogue = NONE>,
      shared_mem_bytes = 0 : i32
    }>
    return %b : tensor<256x512xbf16>
  }
}
"""
    plan_out = tmp_path / "abi_plan.json"
    proc = _run_opt(
        mlir_src,
        [f"--laser-vla-lower-hal=unwrap-regions=false plan-out={plan_out}"],
        tmp_path,
        "abi.mlir",
    )
    assert proc.returncode == 0, proc.stderr
    assert 'laser.hal_abi_path = "hal_executable_source"' in proc.stdout
    assert 'laser.hal_abi_path = "vm_import_laser_hal"' in proc.stdout
    assert "laser.hal_path_a_count = 1" in proc.stdout
    assert "laser.hal_path_b_count = 1" in proc.stdout
    assert plan_out.is_file()
    plan = json.loads(plan_out.read_text(encoding="utf-8"))
    assert plan["schema_version"] == "2.0"


@pytest.mark.parametrize(
    "mlir_name",
    [
        "synthetic_fifth_compact_B1.linalg.mlir",
        "gr00t_compact_B1.linalg.mlir",
        "pi_0_5_compact_B1.linalg.mlir",
        "wall_oss_0_5_compact_B1.linalg.mlir",
        "wall_oss_1_0_nano_compact_B1.linalg.mlir",
    ],
)
def test_individual_and_full_passes_on_real_exported_linalg_mlir(tmp_path: Path, mlir_name: str) -> None:
    src = MLIR_ARTIFACTS_DIR / mlir_name
    assert src.is_file(), f"Missing exported linalg MLIR artifact: {src}"

    plan_out = tmp_path / f"{mlir_name}.plan.json"
    proc = subprocess.run(
        [
            str(LASER_VLA_OPT),
            str(src),
            "--laser-vla-structure-lift",
            "--laser-vla-constant-fold",
            "--laser-vla-licm",
            "--laser-vla-state-lift",
            "--laser-vla-stage-fusion",
            "--laser-vla-quant-domain=quant-tier=mxfp8 mxfp8-min-m=192 batch-size=1",
            "--laser-vla-kernel-search=quant-tier=mxfp8 mxfp8-min-m=192 batch-size=1",
            "--laser-vla-megakernel-lift",
            "--laser-vla-outer-des-planner",
            "--laser-vla-formal-verifier",
            "--laser-vla-pdl-cascade=enable-pdl=false",
            f"--laser-vla-lower-hal=plan-out={plan_out} unwrap-regions=true",
            "-o",
            str(tmp_path / f"{mlir_name}.out.mlir"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Pass pipeline failed on {mlir_name}:\n{proc.stderr}"
    plan = json.loads(plan_out.read_text(encoding="utf-8"))
    assert plan["verifier_cert"]["passed"] is True
    assert plan["arenas"]["steady_state_malloc_count"] == 0
    assert plan["des_summary"]["stages_formed"] > 0
    assert plan["des_summary"]["makespan_us"] > 0.0
