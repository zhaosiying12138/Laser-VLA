"""Black-box acceptance tests for pure C++ HAL runtime, StaticArenas, MirroredRingBuffer, ZeroCopyChannel, and laser-vla-run."""

from __future__ import annotations

import json
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CPP_HAL_TEST_BIN = REPO_ROOT / "build" / "csrc" / "tests" / "test_laser_hal_cpp"
LASER_VLA_RUN = REPO_ROOT / "build" / "iree" / "tools" / "laser-vla-run"
IREE_COMPILE = REPO_ROOT / "build" / "iree" / "tools" / "iree-compile"
SAMPLE_LINALG = REPO_ROOT / "artifacts" / "mlir" / "synthetic_fifth_compact_B1.linalg.mlir"


def test_cpp_hal_unit_tests_cpu() -> None:
    assert CPP_HAL_TEST_BIN.is_file(), (
        f"Missing C++ HAL test binary at {CPP_HAL_TEST_BIN}; build target test_laser_hal_cpp first."
    )
    proc = subprocess.run(
        [str(CPP_HAL_TEST_BIN)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"test_laser_hal_cpp (CPU) failed:\n{proc.stdout}\n{proc.stderr}"
    assert "test_laser_hal_cpp PASSED (run_cuda=0)" in proc.stdout


def test_laser_vla_run_cli_help_cpu() -> None:
    assert LASER_VLA_RUN.is_file(), f"Missing laser-vla-run at {LASER_VLA_RUN}"
    proc = subprocess.run(
        [str(LASER_VLA_RUN), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "verify_runtime_selftest" in proc.stdout
    assert "plan_json" in proc.stdout


@pytest.mark.gpu
def test_cpp_hal_unit_tests_cuda() -> None:
    assert CPP_HAL_TEST_BIN.is_file(), f"Missing C++ HAL test binary at {CPP_HAL_TEST_BIN}"
    proc = subprocess.run(
        [str(CPP_HAL_TEST_BIN), "--run-cuda"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"test_laser_hal_cpp --run-cuda failed:\n{proc.stdout}\n{proc.stderr}"
    assert "test_laser_hal_cpp PASSED (run_cuda=1)" in proc.stdout
    assert "m16_mma M-tiling (1..64 BF16/W8A16/W4A16 + unaligned fallback) PASSED" in proc.stdout
    assert "PDL multi-stage chains (QKV+RoPE->Attn, LN+Quant->MXFP8, Act+Quant->MXFP8) PASSED" in proc.stdout
    assert "short-Q D=48 attention & non-16-aligned GEMM determinism PASSED" in proc.stdout
    assert "BF16 no-bias residual GEMM, tile_config=3 no-norm SwiGLU, and axpby PASSED" in proc.stdout
    assert "perf hotspots (patch_conv NCHW/FP32, D=256 prefill, splitkv, M>64 W8A16/W4A16, FP32 res, BF16 skinny) PASSED" in proc.stdout


@pytest.mark.gpu
def test_laser_vla_run_runtime_selftest_cuda(tmp_path: Path) -> None:
    assert LASER_VLA_RUN.is_file(), f"Missing laser-vla-run at {LASER_VLA_RUN}"
    json_out = tmp_path / "selftest.json"
    proc = subprocess.run(
        [
            str(LASER_VLA_RUN),
            "--verify_runtime_selftest",
            f"--json_out={json_out}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"laser-vla-run --verify_runtime_selftest failed:\n{proc.stdout}\n{proc.stderr}"
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["status"] == "PASS"
    assert report["has_cuda"] is True
    assert report["budget_ok"] is True
    assert report["steady_state_guard_ok"] is True
    assert report["scheduler_hook_ok"] is True
    assert report["mirrored_ring_ok"] is True
    assert report["zero_copy_bus_ok"] is True
    assert report["hal_4ch_ok"] is True
    assert report["cuda_graph_ok"] is True
    assert report["provenance_ok"] is True


@pytest.mark.gpu
def test_vmfb_cuda_graph_execution_zero_steady_malloc(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import export_vla_mlir as evm

    assert IREE_COMPILE.is_file()
    assert LASER_VLA_RUN.is_file()

    exp_dir = tmp_path / "exp"
    rec = evm.export_one(
        model_id="synthetic-fifth",
        compact=True,
        batch_size=1,
        formats="both",
        out_dir=exp_dir,
        save_params=True,
        dynamic_batch=False,
        verify_eager=True,
        verify_iree=False,
    )
    linalg_path = Path(rec["files"]["linalg_mlir"])
    irpa_path = Path(rec["files"]["irpa"])
    vmfb_path = tmp_path / "syn5.vmfb"
    plan_path = tmp_path / "syn5_plan.json"

    comp = subprocess.run(
        [
            str(IREE_COMPILE),
            str(linalg_path),
            "--iree-hal-target-device=cuda",
            "--iree-cuda-target=sm_120",
            "--iree-laser-vla-enable",
            f"--iree-laser-vla-plan-out={plan_path}",
            "-o",
            str(vmfb_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, f"iree-compile failed:\n{comp.stderr}"
    assert vmfb_path.is_file() and plan_path.is_file()

    # Build deterministic binary input files matching SyntheticDualFlowVLA inputs
    sys.path.insert(0, str(REPO_ROOT / "python"))
    from laser_vla_models import build_model_adapter

    bundle = build_model_adapter("synthetic-fifth", compact=True, batch_size=1)
    import torch

    in_flags: list[str] = []
    for name in bundle.input_order:
        t = bundle.sample_inputs[name].detach().cpu().contiguous()
        bin_path = tmp_path / f"{name}.bin"
        if t.dtype == torch.bfloat16:
            bin_path.write_bytes(t.view(torch.uint16).numpy().tobytes())
            dt_str = "bf16"
        elif str(t.dtype) == "torch.int64":
            bin_path.write_bytes(t.numpy().astype(np.int64).tobytes())
            dt_str = "i64"
        else:
            bin_path.write_bytes(t.numpy().tobytes())
            dt_str = "f32"
        shape_str = "x".join(str(d) for d in t.shape)
        in_flags.append(f"--input={shape_str}x{dt_str}=@{bin_path}")

    bench_json = tmp_path / "run_bench.json"
    run_proc = subprocess.run(
        [
            str(LASER_VLA_RUN),
            "--device=cuda://0",
            "--cuda_use_streams=false",
            f"--module={vmfb_path}",
            f"--parameters=model={irpa_path}",
            f"--plan_json={plan_path}",
            "--function=main",
            *in_flags,
            "--warmup=2",
            "--iters=5",
            "--enable_zero_copy_bus_check=true",
            "--fail_on_steady_alloc=true",
            f"--json_out={bench_json}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_proc.returncode == 0, f"laser-vla-run failed:\n{run_proc.stdout}\n{run_proc.stderr}"
    rep = json.loads(bench_json.read_text(encoding="utf-8"))
    assert rep["status"] == "OK"
    assert rep["steady_state_malloc_count"] == 0
    assert rep["peak_vram_mib"] <= 24463.0
