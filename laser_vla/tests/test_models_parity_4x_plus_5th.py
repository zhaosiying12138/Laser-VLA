"""Black-box acceptance tests for all 4+1 pure-PyTorch VLA models, MLIR export, IREE compilation, and numerical parity."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "python" / "laser_vla_models"
MLIR_DIR = REPO_ROOT / "artifacts" / "mlir"
IREE_COMPILE = REPO_ROOT / "build" / "iree" / "tools" / "iree-compile"
LASER_VLA_RUN = REPO_ROOT / "build" / "iree" / "tools" / "laser-vla-run"

BENCHMARK_JSON = REPO_ROOT / "artifacts" / "benchmark_sm120.json"
CORE_FOUR_MODELS = (
    "wall-oss-0.5",
    "wall-oss-1.0-nano",
    "gr00t",
    "pi-0.5",
)
PARITY_MIN_COS = 0.995

FORBIDDEN_COMPILER_PREFIXES = (
    "laser_vla_core",
    "laser_vla_capture",
    "laser_vla_mlir",
    "laser_vla_planner",
    "laser_vla_runtime",
    "laser_vla_eval",
)

ALL_FIVE_MODELS = (
    "wall-oss-0.5",
    "wall-oss-1.0-nano",
    "gr00t",
    "pi-0.5",
    "synthetic-fifth",
)


def _model_stem(model_id: str) -> str:
    return model_id.replace("-", "_").replace(".", "_")


def test_pure_pytorch_models_have_zero_compiler_imports() -> None:
    py_files = sorted(MODELS_DIR.glob("*.py"))
    assert len(py_files) >= 7
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(FORBIDDEN_COMPILER_PREFIXES), (
                        f"{py_file.name} imports forbidden compiler package {alias.name!r}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(FORBIDDEN_COMPILER_PREFIXES), (
                    f"{py_file.name} imports from forbidden compiler package {node.module!r}"
                )


def test_synthetic_fifth_export_and_llvm_cpu_stage1_parity(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import export_vla_mlir as evm

    rec = evm.export_one(
        model_id="synthetic-fifth",
        compact=True,
        batch_size=1,
        formats="both",
        out_dir=tmp_path / "mlir",
        save_params=True,
        dynamic_batch=False,
        verify_eager=True,
        verify_iree=True,
    )
    parity = rec["iree_parity"]
    assert parity is not None
    assert parity["shape_match"] is True
    assert parity["cosine_sim"] >= 0.9999, f"Stage-1 llvm-cpu parity too low: {parity}"


@pytest.mark.parametrize("model_id", ALL_FIVE_MODELS)
def test_exported_mlir_exists_and_compiles_with_laser_vla_enable_cpu(tmp_path: Path, model_id: str) -> None:
    stem = f"{_model_stem(model_id)}_compact_B1"
    linalg_path = MLIR_DIR / f"{stem}.linalg.mlir"
    assert linalg_path.is_file(), f"Missing exported linalg MLIR for {model_id}: {linalg_path}"
    assert IREE_COMPILE.is_file(), f"Missing iree-compile at {IREE_COMPILE}"

    plan_path = tmp_path / f"{stem}_plan.json"
    hal_path = tmp_path / f"{stem}_hal.mlir"
    proc = subprocess.run(
        [
            str(IREE_COMPILE),
            str(linalg_path),
            "--iree-hal-target-device=cuda",
            "--iree-cuda-target=sm_120",
            "--iree-laser-vla-enable",
            "--iree-laser-vla-forbid-llvmgpu-ptx=true",
            f"--iree-laser-vla-plan-out={plan_path}",
            "--compile-to=hal",
            "-o",
            str(hal_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"iree-compile failed for {model_id}:\n{proc.stderr}"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["verifier_cert"]["passed"] is True
    assert plan["arenas"]["steady_state_malloc_count"] == 0


def _load_npy_as_f32_torch(npy_path: Path) -> tuple[np.ndarray, torch.Tensor]:
    arr = np.load(npy_path)
    if str(arr.dtype) == "bfloat16":
        t = torch.from_numpy(arr.view(np.uint16).copy()).view(torch.bfloat16).to(torch.float32)
    else:
        t = torch.from_numpy(arr.copy()).to(torch.float32)
    return arr, t


@pytest.mark.gpu
@pytest.mark.parametrize("model_id", ALL_FIVE_MODELS)
@pytest.mark.parametrize("quant_tier", ["bf16", "mxfp8", "nvfp4_mixed"])
def test_stage1_and_stage2_cuda_parity_via_iree_and_laser_vla_run(
    tmp_path: Path, model_id: str, quant_tier: str
) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    sys.path.insert(0, str(REPO_ROOT / "python"))
    import export_vla_mlir as evm
    from laser_vla_models import build_model_adapter

    assert IREE_COMPILE.is_file()
    assert LASER_VLA_RUN.is_file()

    bundle = build_model_adapter(model_id, compact=True, batch_size=1)
    # Prepare native-dtype inputs for VMFB execution before casting module to FP32 for ground truth.
    np_args = [evm._tensor_to_numpy_for_iree(arg) for arg in bundle.sample_args]
    in_flags: list[str] = []
    for name in (bundle.input_order or tuple(bundle.sample_inputs.keys())):
        t = bundle.sample_inputs[name].detach().cpu().contiguous()
        bin_path = tmp_path / f"{name}.bin"
        if t.dtype == torch.bfloat16:
            bin_path.write_bytes(t.view(torch.uint16).numpy().tobytes())
            dt_str = "bf16"
        elif t.dtype == torch.int64:
            bin_path.write_bytes(t.numpy().astype(np.int64).tobytes())
            dt_str = "i64"
        elif t.dtype == torch.int32:
            bin_path.write_bytes(t.numpy().astype(np.int32).tobytes())
            dt_str = "i32"
        elif t.dtype == torch.float16:
            bin_path.write_bytes(t.view(torch.uint16).numpy().tobytes())
            dt_str = "f16"
        elif t.dtype == torch.uint8:
            bin_path.write_bytes(t.numpy().astype(np.uint8).tobytes())
            dt_str = "ui8"
        else:
            bin_path.write_bytes(t.float().numpy().tobytes())
            dt_str = "f32"
        in_flags.append(f"--input={'x'.join(str(d) for d in t.shape)}x{dt_str}=@{bin_path}")

    # True FP32 ground truth: cast module and only floating-point inputs (never stale BF16 caches).
    fp32_args = tuple(a.float() if a.is_floating_point() else a for a in bundle.sample_args)
    fp32_module = bundle.module.float()
    with torch.no_grad():
        eager_ref = fp32_module(*fp32_args).detach().cpu().to(torch.float32)

    rec = evm.export_one(
        model_id=model_id,
        compact=True,
        batch_size=1,
        formats="both",
        out_dir=tmp_path / "exp",
        save_params=True,
        dynamic_batch=False,
        verify_eager=True,
        verify_iree=False,
    )
    linalg_path = Path(rec["files"]["linalg_mlir"])
    irpa_path = Path(rec["files"]["irpa"])
    vmfb_path = tmp_path / f"{_model_stem(model_id)}_{quant_tier}.vmfb"
    plan_path = tmp_path / f"{_model_stem(model_id)}_{quant_tier}_plan.json"

    comp = subprocess.run(
        [
            str(IREE_COMPILE),
            str(linalg_path),
            "--iree-hal-target-device=cuda",
            "--iree-cuda-target=sm_120",
            "--iree-laser-vla-enable",
            "--iree-laser-vla-forbid-llvmgpu-ptx=true",
            f"--iree-laser-vla-quant-tier={quant_tier}",
            f"--iree-laser-vla-plan-out={plan_path}",
            "-o",
            str(vmfb_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, f"iree-compile failed for {model_id} ({quant_tier}):\n{comp.stderr}"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["verifier_cert"]["passed"] is True
    assert plan.get("iree_llvmgpu_ptx_dispatches", 0) == 0
    assert plan.get("unfused_beneficial_ops", 0) == 0

    # Verify numerical parity using IREE CUDA runtime against true FP32 ground truth
    import iree.runtime as ireert

    cfg = ireert.Config("cuda")
    vmm = ireert.VmModule.mmap(cfg.vm_instance, str(vmfb_path))
    p_idx = ireert.ParameterIndex()
    p_idx.load(str(irpa_path))
    p_mod = ireert.create_io_parameters_module(cfg.vm_instance, p_idx.create_provider("model"))
    ctx = ireert.SystemContext(config=cfg)
    ctx.add_vm_modules([p_mod, vmm])
    fn = ctx.modules.module["main"]

    res = fn(*np_args)
    out_t = evm._iree_array_to_torch(res.to_host()).to(torch.float32)

    assert tuple(out_t.shape) == tuple(eager_ref.shape)
    assert torch.isfinite(out_t).all()
    cos = float(torch.nn.functional.cosine_similarity(out_t.flatten(), eager_ref.flatten(), dim=0).item())
    assert cos >= PARITY_MIN_COS, f"{model_id} ({quant_tier}) IREE parity cosine {cos:.6f} < {PARITY_MIN_COS}"

    # Verify pure C++ laser-vla-run parity against FP32 ground truth, 0 steady-state mallocs, and run1 == run2 determinism
    out1_npy = tmp_path / f"{_model_stem(model_id)}_{quant_tier}_run1.npy"
    out2_npy = tmp_path / f"{_model_stem(model_id)}_{quant_tier}_run2.npy"
    run1_json = tmp_path / f"{_model_stem(model_id)}_{quant_tier}_run1.json"
    run2_json = tmp_path / f"{_model_stem(model_id)}_{quant_tier}_run2.json"

    for idx, (out_npy, json_out, warmup) in enumerate(((out1_npy, run1_json, 1), (out2_npy, run2_json, 0)), start=1):
        run_proc = subprocess.run(
            [
                str(LASER_VLA_RUN),
                "--device=cuda://0",
                f"--module={vmfb_path}",
                f"--parameters=model={irpa_path}",
                f"--plan_json={plan_path}",
                "--function=main",
                *in_flags,
                f"--warmup={warmup}",
                "--iters=1",
                "--cuda_use_streams=true",
                f"--whole_graph_capture={str(bool(warmup)).lower()}",
                f"--verify_bit_exact={str(bool(warmup)).lower()}",
                "--fail_on_steady_alloc=true",
                "--print_outputs=true",
                f"--output=@{out_npy}",
                f"--json_out={json_out}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert run_proc.returncode == 0, f"laser-vla-run pass {idx} failed:\n{run_proc.stdout}\n{run_proc.stderr}"
        run_rep = json.loads(json_out.read_text(encoding="utf-8"))
        if warmup:
            assert run_rep["whole_graph_captured"] is True
            assert run_rep["verified_invocations"] == 5
            assert run_rep["bit_exact_verified"] is True
            assert run_rep["graph_kernel_nodes"] > 0
            assert run_rep["graph_alloc_nodes"] == run_rep["graph_free_nodes"] == 0
        else:
            assert run_rep["whole_graph_captured"] is False
        assert run_rep["steady_state_malloc_count"] == 0

    arr1, hal_out1 = _load_npy_as_f32_torch(out1_npy)
    arr2, _ = _load_npy_as_f32_torch(out2_npy)
    assert arr1.shape == arr2.shape and arr1.dtype == arr2.dtype
    assert np.array_equal(arr1, arr2), f"{model_id} ({quant_tier}) laser-vla-run non-deterministic: run1 != run2"
    assert tuple(hal_out1.shape) == tuple(eager_ref.shape)
    assert torch.isfinite(hal_out1).all()
    hal_cos = float(torch.nn.functional.cosine_similarity(hal_out1.flatten(), eager_ref.flatten(), dim=0).item())
    assert hal_cos >= PARITY_MIN_COS, (
        f"{model_id} ({quant_tier}) laser-vla-run FP32 parity cosine {hal_cos:.6f} < {PARITY_MIN_COS}"
    )


@pytest.mark.benchmark
def test_benchmark_sm120_parity_and_determinism_all_models_and_precisions() -> None:
    assert BENCHMARK_JSON.is_file(), f"Missing benchmark artifact: {BENCHMARK_JSON}"
    bench = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))
    by_model = {r["model_id"]: r for r in bench.get("measured_local_sm120", [])}
    fifth = bench.get("unseen_fifth_model")
    assert fifth is not None and fifth.get("model_id") == "synthetic-fifth", (
        "benchmark_sm120.json must include unseen_fifth_model ('synthetic-fifth')"
    )

    records_to_check = [by_model[mid] for mid in CORE_FOUR_MODELS if mid in by_model]
    assert len(records_to_check) == len(CORE_FOUR_MODELS), (
        f"Missing core models in {BENCHMARK_JSON}: {set(CORE_FOUR_MODELS) - set(by_model)}"
    )
    records_to_check.append(fifth)

    for rec in records_to_check:
        mid = rec["model_id"]
        sweep = rec.get("precision_sweep", {})
        assert sweep, f"{mid}: missing precision_sweep in {BENCHMARK_JSON}"

        evaluated_precisions = {
            str(entry.get("quant_tier", "")).lower()
            for entry in sweep.values()
        }
        # wall-oss-0.5 is evaluated strictly in BF16 (1:1 with xinfer BF16-only & Stock IREE BF16)
        req_precs = ("bf16",) if mid == "wall-oss-0.5" else ("bf16", "mxfp8", "nvfp4_mixed")
        for req_prec in req_precs:
            assert req_prec in evaluated_precisions, (
                f"{mid}: precision_sweep missing {req_prec!r}; got {sorted(evaluated_precisions)}"
            )

        for tag, entry in sweep.items():
            assert entry.get("deterministic_run1_eq_run2") is True, (
                f"{mid} ({tag}): deterministic_run1_eq_run2 must be True, got {entry.get('deterministic_run1_eq_run2')!r}"
            )
            parity = entry.get("parity", {})
            assert parity.get("shape_match") is True, f"{mid} ({tag}): parity shape mismatch"
            assert parity.get("finite") is True, f"{mid} ({tag}): parity output non-finite"
            ref_dtype = parity.get("reference_dtype") or parity.get("parity_reference_dtype")
            if ref_dtype is not None:
                assert "fp32" in str(ref_dtype).lower(), (
                    f"{mid} ({tag}): parity reference must be FP32 ground truth, got {ref_dtype!r}"
                )
            cos = parity.get("cosine_sim")
            assert cos is not None and float(cos) >= PARITY_MIN_COS, (
                f"{mid} ({tag}): parity cosine {cos!r} < {PARITY_MIN_COS}"
            )

        for summary_key in ("laser_vla_fair_matched_pdl_off", "laser_vla_full_sota"):
            sub = rec[summary_key]
            assert sub.get("deterministic_run1_eq_run2") is True, (
                f"{mid} ({summary_key}): deterministic_run1_eq_run2 must be True"
            )
            parity = sub.get("parity", {})
            assert parity.get("shape_match") is True and parity.get("finite") is True
            assert float(parity["cosine_sim"]) >= PARITY_MIN_COS, (
                f"{mid} ({summary_key}): parity cosine {parity.get('cosine_sim')} < {PARITY_MIN_COS}"
            )
