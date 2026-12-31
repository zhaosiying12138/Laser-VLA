"""Black-box acceptance tests for BlackwellCostModel Pareto pruning, 4-ch DES, and FormalVerifier (CE-1..CE-5)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LASER_VLA_OPT = REPO_ROOT / "build" / "iree" / "tools" / "laser_vla_opt" / "laser-vla-opt"
SAMPLE_LINALG = REPO_ROOT / "artifacts" / "mlir" / "synthetic_fifth_compact_B1.linalg.mlir"


def _run_opt(mlir_text: str, args: list[str], tmp_path: Path, name: str) -> subprocess.CompletedProcess[str]:
    assert LASER_VLA_OPT.is_file(), f"Missing laser-vla-opt at {LASER_VLA_OPT}"
    in_path = tmp_path / name
    in_path.write_text(mlir_text, encoding="utf-8")
    return subprocess.run(
        [str(LASER_VLA_OPT), str(in_path), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_kernel_candidate_search_pareto_prunes_to_at_most_3(tmp_path: Path) -> None:
    mlir_src = """
module {
  func.func @pareto_check(%a: tensor<256x512xbf16>, %b: tensor<512x512xbf16>, %o: tensor<256x512xbf16>) -> tensor<256x512xbf16> {
    %r = linalg.matmul ins(%a, %b : tensor<256x512xbf16>, tensor<512x512xbf16>) outs(%o : tensor<256x512xbf16>) -> tensor<256x512xbf16>
    return %r : tensor<256x512xbf16>
  }
}
"""
    proc = _run_opt(
        mlir_src,
        [
            "--laser-vla-stage-fusion",
            "--laser-vla-quant-domain=quant-tier=mxfp8 mxfp8-min-m=192 batch-size=1",
            "--laser-vla-kernel-search=quant-tier=mxfp8 mxfp8-min-m=192 batch-size=1",
        ],
        tmp_path,
        "pareto.mlir",
    )
    assert proc.returncode == 0, proc.stderr
    cand_matches = re.findall(r"laser\.candidates = \[([^\]]*)\]", proc.stdout)
    assert cand_matches, "Expected laser.candidates attribute from KernelCandidateSearchPass"
    for cand_list in cand_matches:
        count = cand_list.count("#laser_hal.candidate<")
        assert 1 <= count <= 3, f"Expected 1..3 Pareto candidates, got {count} in: {cand_list}"
    assert "laser.selected_candidate" in proc.stdout
    assert "laser.kernel_provenance_table" in proc.stdout


def test_outer_des_planner_4_channels_bus_pruning_and_zero_malloc(tmp_path: Path) -> None:
    assert SAMPLE_LINALG.is_file(), f"Missing {SAMPLE_LINALG}"
    iree_compile = REPO_ROOT / "build" / "iree" / "tools" / "iree-compile"
    assert iree_compile.is_file(), f"Missing {iree_compile}"

    # Verify full 4-channel DES + StaticBusWire transitive reduction on real compiled graph
    plan_out = tmp_path / "des_compile_plan.json"
    comp_proc = subprocess.run(
        [
            str(iree_compile),
            str(SAMPLE_LINALG),
            "--iree-hal-target-device=cuda",
            "--iree-cuda-target=sm_120",
            "--iree-laser-vla-enable",
            f"--iree-laser-vla-plan-out={plan_out}",
            "--compile-to=hal",
            "-o",
            str(tmp_path / "des_hal.mlir"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp_proc.returncode == 0, comp_proc.stderr
    plan = json.loads(plan_out.read_text(encoding="utf-8"))

    des = plan["des_summary"]
    assert des["makespan_us"] > 0.0
    assert des["bus_wires_total"] > 0
    assert des["bus_wires_pruned"] > 0, "Expected StaticBusWire transitive reduction to prune redundant wires"
    assert des["bus_wires_pruned"] <= des["bus_wires_total"]

    arenas = plan["arenas"]
    assert arenas["steady_state_malloc_count"] == 0
    assert arenas["peak_vram_bytes"] > 0
    assert arenas["peak_vram_bytes"] <= arenas["vram_budget_bytes"]

    resources = {s["resource_id"] for s in plan["predicted_slices"]}
    assert "hal_ch_io_dma" in resources
    assert "hal_ch_compute_sm120" in resources
    assert "hal_ch_action_sm120" in resources
    assert resources <= {
        "hal_ch_io_dma",
        "hal_ch_decode_nvdec",
        "hal_ch_compute_sm120",
        "hal_ch_action_sm120",
    }

    # Also verify all 4 lanes + transitive wire pruning via laser-vla-opt directly
    four_lane_mlir = """
module {
  func.func @four_lanes(%x: tensor<16x16xbf16>) -> tensor<16x16xbf16> {
    %s0 = laser_sched.stage_region "io_0" lane = <IO> {
      laser_sched.yield %x : tensor<16x16xbf16>
    } : tensor<16x16xbf16>
    %s1 = laser_sched.stage_region "io_1" lane = <IO> {
      laser_sched.yield %s0 : tensor<16x16xbf16>
    } : tensor<16x16xbf16>
    %s2 = laser_sched.stage_region "dec_0" lane = <Decode> {
      laser_sched.yield %s1 : tensor<16x16xbf16>
    } : tensor<16x16xbf16>
    %s3 = laser_sched.stage_region "cmp_0" lane = <Compute> {
      laser_sched.yield %s2 : tensor<16x16xbf16>
    } : tensor<16x16xbf16>
    %s4 = laser_sched.stage_region "act_0" lane = <Action> {
      laser_sched.yield %s3 : tensor<16x16xbf16>
    } : tensor<16x16xbf16>
    %s5 = laser_sched.stage_region "act_1" lane = <Action> {
      laser_sched.yield %s0 : tensor<16x16xbf16>
    } : tensor<16x16xbf16>
    %s6 = laser_sched.stage_region "act_join" lane = <Action> {
      laser_sched.yield %s4 : tensor<16x16xbf16>
    } : tensor<16x16xbf16>
    return %s6 : tensor<16x16xbf16>
  }
}
"""
    four_plan_out = tmp_path / "four_lanes_plan.json"
    p4 = _run_opt(
        four_lane_mlir,
        [
            "--laser-vla-outer-des-planner",
            f"--laser-vla-lower-hal=plan-out={four_plan_out} unwrap-regions=false",
        ],
        tmp_path,
        "four_lanes.mlir",
    )
    assert p4.returncode == 0, p4.stderr
    four_plan = json.loads(four_plan_out.read_text(encoding="utf-8"))
    four_res = {s["resource_id"] for s in four_plan["predicted_slices"]}
    assert four_res == {
        "hal_ch_io_dma",
        "hal_ch_decode_nvdec",
        "hal_ch_compute_sm120",
        "hal_ch_action_sm120",
    }


def test_laser_arena_emplace_replaces_hal_queue_allocas(tmp_path: Path) -> None:
    hal_mlir = """
module {
  util.func public @steady_fn(%dev: !hal.device, %wait: !hal.fence, %sig: !hal.fence, %pool: i64) -> !hal.buffer {
    %aff = arith.constant -1 : i64
    %sz = arith.constant 4096 : index
    %mem = hal.memory_type<"DeviceVisible|DeviceLocal"> : i32
    %use = hal.buffer_usage<"DispatchStorageRead|DispatchStorageWrite"> : i32
    %buf = hal.device.queue.alloca<%dev : !hal.device> affinity(%aff) wait(%wait) signal(%sig) pool(%pool) type(%mem) usage(%use) flags("None") : !hal.buffer{%sz}
    hal.device.queue.dealloca<%dev : !hal.device> affinity(%aff) wait(%sig) signal(%wait) buffer(%buf : !hal.buffer) flags("None")
    util.return %buf : !hal.buffer
  }
}
"""
    proc = _run_opt(hal_mlir, ["--laser-vla-emplace-arenas"], tmp_path, "emplace.mlir")
    assert proc.returncode == 0, proc.stderr
    assert "hal.device.queue.alloca" not in proc.stdout
    assert "hal.device.queue.dealloca" not in proc.stdout
    assert "hal.buffer.subspan" in proc.stdout
    assert "hal.device.queue.barrier" in proc.stdout
    assert "laser.steady_state_malloc_count = 0" in proc.stdout


def test_formal_verifier_passes_valid_ir(tmp_path: Path) -> None:
    valid_mlir = """
module attributes {laser.peak_vram_bytes = 1048576 : i64, laser.vram_budget_bytes = 4194304 : i64} {
  func.func @valid(%x: tensor<1x16xbf16>) -> tensor<1x16xbf16> {
    %s0 = laser_sched.stage_region "s0" lane = <Compute> {
      laser_sched.yield %x : tensor<1x16xbf16>
    } : tensor<1x16xbf16>
    %s1 = laser_sched.stage_region "s1" lane = <Action> {
      laser_sched.yield %s0 : tensor<1x16xbf16>
    } : tensor<1x16xbf16>
    %ev = laser_sched.event_edge "s0" (<Compute>) -> "s1" (<Action>) ready = 5.000000e+00 start = 6.000000e+00 event = 1 -> i1
    %r0 = laser_state.alloc_region "ring" layout = <MirroredRingBuffer> window = 2 elem_bytes = 32 -> !laser_state.region<[2, 16], bf16, MirroredRingBuffer, window = 2>
    %w0 = laser_state.staged_write %x into %r0 : tensor<1x16xbf16>, !laser_state.region<[2, 16], bf16, MirroredRingBuffer, window = 2> -> !laser_state.region<[2, 16], bf16, MirroredRingBuffer, window = 2> step = 0 hazard = WAR
    %c0 = laser_state.commit %w0 : !laser_state.region<[2, 16], bf16, MirroredRingBuffer, window = 2> -> !laser_state.region<[2, 16], bf16, MirroredRingBuffer, window = 2> step_id = 0 t_commit = 10
    %rv = laser_state.read_view %c0 : !laser_state.region<[2, 16], bf16, MirroredRingBuffer, window = 2> -> tensor<1x16xbf16> step = 0 hazard = RAW
    laser_state.retire %c0 : !laser_state.region<[2, 16], bf16, MirroredRingBuffer, window = 2> t_retire = 8
    return %rv : tensor<1x16xbf16>
  }
}
"""
    proc = _run_opt(valid_mlir, ["--laser-vla-formal-verifier"], tmp_path, "valid_verifier.mlir")
    assert proc.returncode == 0, proc.stderr
    assert "laser.verifier_passed = true" in proc.stdout


@pytest.mark.parametrize(
    ("ce_name", "expected_diag", "mlir_src"),
    [
        (
            "CE-1",
            "CE-1 MemoryBudget violation",
            """
module attributes {laser.peak_vram_bytes = 30000000000 : i64, laser.vram_budget_bytes = 25651314688 : i64} {
  func.func @ce1() { return }
}
""",
        ),
        (
            "CE-2-event-edge",
            "CE-2 RAW Causality violation",
            """
module {
  func.func @ce2() {
    %ev = laser_sched.event_edge "src" (<Compute>) -> "dst" (<Action>) ready = 1.500000e+01 start = 1.000000e+01 event = 1 -> i1
    return
  }
}
""",
        ),
        (
            "CE-2-uncommitted-read",
            "CE-2 RAW Causality violation",
            """
module {
  func.func @ce2_state(%x: tensor<1x16xbf16>) -> tensor<1x16xbf16> {
    %r0 = laser_state.alloc_region "ring" layout = <MirroredRingBuffer> window = 2 elem_bytes = 32 -> !laser_state.region<[2, 16], bf16, MirroredRingBuffer, window = 2>
    %w0 = laser_state.staged_write %x into %r0 : tensor<1x16xbf16>, !laser_state.region<[2, 16], bf16, MirroredRingBuffer, window = 2> -> !laser_state.region<[2, 16], bf16, MirroredRingBuffer, window = 2> step = 0 hazard = WAR
    %rv = laser_state.read_view %w0 : !laser_state.region<[2, 16], bf16, MirroredRingBuffer, window = 2> -> tensor<1x16xbf16> step = 0 hazard = RAW
    return %rv : tensor<1x16xbf16>
  }
}
""",
        ),
        (
            "CE-3",
            "CE-3 WAR/WAW Slot Safety violation",
            """
module {
  func.func @ce3(%x: tensor<1x16xbf16>) {
    %r0 = laser_state.alloc_region "ring" layout = <MirroredRingBuffer> window = 2 elem_bytes = 32 -> !laser_state.region<[2, 16], bf16, MirroredRingBuffer, window = 2>
    %w0 = laser_state.staged_write %x into %r0 : tensor<1x16xbf16>, !laser_state.region<[2, 16], bf16, MirroredRingBuffer, window = 2> -> !laser_state.region<[2, 16], bf16, MirroredRingBuffer, window = 2> step = 0 hazard = WAR
    %c0 = laser_state.commit %w0 : !laser_state.region<[2, 16], bf16, MirroredRingBuffer, window = 2> -> !laser_state.region<[2, 16], bf16, MirroredRingBuffer, window = 2> step_id = 0 t_commit = 5
    laser_state.retire %c0 : !laser_state.region<[2, 16], bf16, MirroredRingBuffer, window = 2> t_retire = 10
    return
  }
}
""",
        ),
        (
            "CE-4",
            "CE-4 Schedule Acyclicity violation",
            """
module {
  func.func @ce4(%x: tensor<1x16xbf16>) -> tensor<1x16xbf16> {
    %a = laser_sched.stage_region "stage_a" lane = <Compute> {
      laser_sched.yield %x : tensor<1x16xbf16>
    } : tensor<1x16xbf16>
    %b = laser_sched.stage_region "stage_b" lane = <Action> {
      laser_sched.yield %a : tensor<1x16xbf16>
    } : tensor<1x16xbf16>
    %e1 = laser_sched.event_edge "stage_a" (<Compute>) -> "stage_b" (<Action>) ready = 1.000000e+00 start = 2.000000e+00 event = 1 -> i1
    %e2 = laser_sched.event_edge "stage_b" (<Action>) -> "stage_a" (<Compute>) ready = 3.000000e+00 start = 4.000000e+00 event = 2 -> i1
    return %b : tensor<1x16xbf16>
  }
}
""",
        ),
        (
            "CE-5",
            "CE-5 Ring/Ping-Pong wrap collision",
            """
module {
  func.func @ce5(%x: tensor<1x16xbf16>) {
    %r0 = laser_state.alloc_region "ring" layout = <MirroredRingBuffer> window = 1 elem_bytes = 32 -> !laser_state.region<[1, 16], bf16, MirroredRingBuffer, window = 1>
    %w0 = laser_state.staged_write %x into %r0 : tensor<1x16xbf16>, !laser_state.region<[1, 16], bf16, MirroredRingBuffer, window = 1> -> !laser_state.region<[1, 16], bf16, MirroredRingBuffer, window = 1> step = 0 hazard = WAR
    %w1 = laser_state.staged_write %x into %w0 : tensor<1x16xbf16>, !laser_state.region<[1, 16], bf16, MirroredRingBuffer, window = 1> -> !laser_state.region<[1, 16], bf16, MirroredRingBuffer, window = 1> step = 1 hazard = WAR
    return
  }
}
""",
        ),
    ],
)
def test_formal_verifier_traps_all_5_counterexamples(
    tmp_path: Path, ce_name: str, expected_diag: str, mlir_src: str
) -> None:
    proc = _run_opt(mlir_src, ["--laser-vla-formal-verifier"], tmp_path, f"{ce_name}.mlir")
    assert proc.returncode != 0, f"FormalVerifier unexpectedly passed on {ce_name}"
    assert expected_diag in proc.stderr, (
        f"Expected diagnostic {expected_diag!r} for {ce_name}, got:\n{proc.stderr}"
    )
