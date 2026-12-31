#!/usr/bin/env python3
"""Export pure-PyTorch VLA models to real MLIR (torch & linalg/iree_input) via iree-turbine.

Example usage:
  "${TURBINE_PYTHON:-python}" scripts/export_vla_mlir.py \
      --models all --scale compact --batch-sizes 1 4 --formats both --verify-eager

  "${TURBINE_PYTHON:-python}" scripts/export_vla_mlir.py \
      --models all --scale both --batch-sizes 1 4 --formats both --verify-eager --verify-iree
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SRC = REPO_ROOT / "python"
if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))

from laser_vla_models import ALL_MODEL_IDS, build_model_adapter, release_cuda_memory  # noqa: E402

_MLIR_OP_RE = re.compile(
    r'^\s*(?:%[a-zA-Z0-9_$.]+(?::\d+)?(?:,\s*%[a-zA-Z0-9_$.]+(?::\d+)?)*\s*=\s*)?'
    r'(?:"([a-zA-Z_][\w]*\.[a-zA-Z0-9_.]+)"|([a-zA-Z_][\w]*\.[a-zA-Z0-9_.]+))'
    r'(?:\s|\(|<|\{|$)'
)


def count_mlir_ops(mlir_text: str) -> dict[str, int]:
    """Compute op-name histogram across every operation line in an MLIR module."""
    counts: Counter[str] = Counter()
    for line in mlir_text.splitlines():
        m = _MLIR_OP_RE.match(line)
        if m:
            op_name = m.group(1) or m.group(2)
            counts[op_name] += 1
    return dict(counts.most_common())


def summarize_dialects(op_hist: dict[str, int]) -> dict[str, int]:
    dialects: Counter[str] = Counter()
    for op_name, cnt in op_hist.items():
        dialects[op_name.split(".", 1)[0]] += cnt
    return dict(dialects.most_common())


def _safe_stem(model_id: str, scale_tag: str, batch_size: int, dynamic_batch: bool = False) -> str:
    clean_id = model_id.replace("-", "_").replace(".", "_")
    b_tag = "Bdyn" if dynamic_batch else f"B{batch_size}"
    return f"{clean_id}_{scale_tag}_{b_tag}"


def _tensor_to_numpy_for_iree(t: torch.Tensor):
    t_cpu = t.detach().cpu().contiguous()
    if t_cpu.dtype == torch.bfloat16:
        import ml_dtypes

        return t_cpu.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
    return t_cpu.numpy()


def _iree_array_to_torch(arr) -> torch.Tensor:
    if str(arr.dtype) == "bfloat16":
        import numpy as np

        return torch.from_numpy(np.asarray(arr).view(np.uint16).copy()).view(torch.bfloat16)
    return torch.from_numpy(arr.copy())


def verify_iree_cpu_parity(
    torch_mlir_text: str,
    module: torch.nn.Module,
    sample_args: tuple[torch.Tensor, ...],
    eager_ref: torch.Tensor,
    stem: str,
) -> dict[str, Any]:
    """Compile exported MLIR to llvm-cpu VMFB and verify numerical parity against eager PyTorch."""
    import tempfile
    import iree.compiler.tools as ict
    import iree.runtime as ireert
    from iree.turbine.aot.params import save_module_parameters

    with tempfile.TemporaryDirectory(prefix=f"laser_vla_{stem}_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        params_base = tmp_dir / f"{stem}.weights"
        save_module_parameters(params_base, module)
        irpa_path = params_base.with_suffix(".weights.irpa")

        vmfb_bytes = ict.compile_str(
            torch_mlir_text,
            target_backends=["llvm-cpu"],
            extra_args=["--iree-input-type=torch", "--iree-llvmcpu-target-cpu=host"],
        )

        config = ireert.Config("local-task")
        vmm = ireert.VmModule.copy_buffer(config.vm_instance, vmfb_bytes)
        param_provider = ireert.ParameterIndex()
        param_provider.load(str(irpa_path))
        param_module = ireert.create_io_parameters_module(
            config.vm_instance, param_provider.create_provider("model")
        )
        ctx = ireert.SystemContext(config=config)
        ctx.add_vm_modules([param_module, vmm])
        fn = ctx.modules.module["main"]

        np_args = [_tensor_to_numpy_for_iree(arg) for arg in sample_args]
        res = fn(*np_args)
        iree_arr = res.to_host()
        iree_tensor = _iree_array_to_torch(iree_arr).to(dtype=torch.float32)
        irpa_bytes = irpa_path.stat().st_size

    ref_f = eager_ref.detach().cpu().to(dtype=torch.float32)
    abs_diff = (iree_tensor - ref_f).abs()
    max_abs = float(abs_diff.max().item())
    mean_abs = float(abs_diff.mean().item())
    denom = ref_f.abs().clamp_min(1e-3)
    max_rel = float((abs_diff / denom).max().item())
    cos_sim = float(
        torch.nn.functional.cosine_similarity(iree_tensor.flatten(), ref_f.flatten(), dim=0).item()
    )
    return {
        "backend": "llvm-cpu",
        "shape_match": tuple(iree_tensor.shape) == tuple(ref_f.shape),
        "max_abs_err": max_abs,
        "mean_abs_err": mean_abs,
        "max_rel_err": max_rel,
        "cosine_sim": cos_sim,
        "irpa_bytes": irpa_bytes,
        "vmfb_bytes": len(vmfb_bytes),
    }


def export_one(
    model_id: str,
    compact: bool,
    batch_size: int,
    formats: str,
    out_dir: Path,
    save_params: bool,
    dynamic_batch: bool,
    verify_eager: bool,
    verify_iree: bool,
) -> dict[str, Any]:
    import iree.compiler.tools as ict
    import iree.turbine.aot as aot

    scale_tag = "compact" if compact else "full"
    trace_batch = max(2, batch_size) if dynamic_batch else batch_size
    stem = _safe_stem(model_id, scale_tag, batch_size, dynamic_batch=dynamic_batch)

    t0 = time.time()
    bundle = build_model_adapter(model_id, compact=compact, batch_size=trace_batch)
    build_s = time.time() - t0
    sample_args = bundle.sample_args

    eager_ref: torch.Tensor | None = None
    eager_s = 0.0
    if verify_eager or verify_iree:
        t_eag = time.time()
        with torch.no_grad():
            eager_ref = bundle.module(*sample_args)
        eager_s = time.time() - t_eag
        expected_shape = (trace_batch, bundle.horizon, bundle.action_dim)
        if tuple(eager_ref.shape) != expected_shape:
            raise AssertionError(f"{stem}: expected {expected_shape}, got {tuple(eager_ref.shape)}")
        if not torch.isfinite(eager_ref).all():
            raise AssertionError(f"{stem}: non-finite values in eager PyTorch output")

    aot.externalize_module_parameters(bundle.module)

    dyn_shapes = bundle.torch_dynamic_shapes() if dynamic_batch else None
    t_exp = time.time()
    exported = aot.export(bundle.module, *sample_args, dynamic_shapes=dyn_shapes)
    exported.verify()
    export_s = time.time() - t_exp

    torch_mlir = str(exported.mlir_module)
    torch_ops = count_mlir_ops(torch_mlir)

    out_dir.mkdir(parents=True, exist_ok=True)
    files_written: dict[str, str] = {}

    if formats in ("torch", "both"):
        torch_path = out_dir / f"{stem}.torch.mlir"
        exported.save_mlir(torch_path)
        files_written["torch_mlir"] = str(torch_path)

    linalg_ops: dict[str, int] = {}
    lower_s = 0.0
    if formats in ("linalg", "iree_input", "both"):
        t_low = time.time()
        linalg_bytes = ict.compile_str(
            torch_mlir,
            extra_args=["--compile-to=input", "--iree-input-type=torch"],
        )
        lower_s = time.time() - t_low
        linalg_text = linalg_bytes.decode("utf-8")
        linalg_ops = count_mlir_ops(linalg_text)
        linalg_path = out_dir / f"{stem}.linalg.mlir"
        linalg_path.write_text(linalg_text, encoding="utf-8")
        files_written["linalg_mlir"] = str(linalg_path)

    if save_params:
        params_base = out_dir / f"{stem}.weights"
        aot.save_module_parameters(params_base, bundle.module)
        files_written["irpa"] = str(params_base.with_suffix(".weights.irpa"))

    iree_parity: dict[str, Any] | None = None
    if verify_iree and eager_ref is not None:
        iree_parity = verify_iree_cpu_parity(
            torch_mlir_text=torch_mlir,
            module=bundle.module,
            sample_args=sample_args,
            eager_ref=eager_ref,
            stem=stem,
        )

    del bundle
    release_cuda_memory()
    gc.collect()

    return {
        "model_id": model_id,
        "scale": scale_tag,
        "batch_size": batch_size,
        "dynamic_batch": dynamic_batch,
        "stem": stem,
        "files": files_written,
        "timings_s": {
            "build": round(build_s, 3),
            "eager": round(eager_s, 3),
            "export_torch_mlir": round(export_s, 3),
            "lower_linalg_mlir": round(lower_s, 3),
        },
        "torch_mlir_lines": len(torch_mlir.splitlines()),
        "torch_mlir_bytes": len(torch_mlir.encode("utf-8")),
        "torch_dialects": summarize_dialects(torch_ops),
        "torch_top_ops": dict(list(torch_ops.items())[:25]),
        "linalg_dialects": summarize_dialects(linalg_ops),
        "linalg_top_ops": dict(list(linalg_ops.items())[:30]),
        "eager_output_shape": list(eager_ref.shape) if eager_ref is not None else None,
        "iree_parity": iree_parity,
    }


def save_model_irpa(model_id: str, compact: bool, irpa_dir: Path) -> Path:
    """Save batch-independent externalized model parameters to <irpa_dir>/<clean_id>_<scale>.irpa."""
    import iree.turbine.aot as aot

    scale_tag = "compact" if compact else "full"
    clean_id = model_id.replace("-", "_").replace(".", "_")
    irpa_dir.mkdir(parents=True, exist_ok=True)
    irpa_path = irpa_dir / f"{clean_id}_{scale_tag}.irpa"
    bundle = build_model_adapter(model_id, compact=compact, batch_size=1)
    aot.externalize_module_parameters(bundle.module)
    aot.save_module_parameters(irpa_path, bundle.module)
    del bundle
    release_cuda_memory()
    gc.collect()
    return irpa_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Export pure-PyTorch VLA models to real MLIR via iree-turbine.")
    ap.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        choices=[*ALL_MODEL_IDS, "all"],
        help="Model IDs to export (or 'all' for all registered models).",
    )
    ap.add_argument(
        "--scale",
        choices=["compact", "full", "both"],
        default="compact",
        help="Model layer scale to export.",
    )
    ap.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1],
        help="Batch sizes to export (e.g., 1 4).",
    )
    ap.add_argument(
        "--formats",
        choices=["torch", "linalg", "iree_input", "both"],
        default="both",
        help="MLIR format(s) to emit.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "mlir",
        help="Output directory for exported .mlir files.",
    )
    ap.add_argument("--save-params", action="store_true", help="Also write .weights.irpa parameter archive in --out-dir.")
    ap.add_argument("--irpa-dir", type=Path, default=None, help="Directory to write batch-independent <model>_<scale>.irpa archives.")
    ap.add_argument("--irpa-only", action="store_true", help="Only export .irpa parameter archives (skip MLIR export).")
    ap.add_argument("--dynamic-batch", action="store_true", help="Export with symbolic dynamic batch dimension.")
    ap.add_argument("--verify-eager", action="store_true", help="Run eager PyTorch forward pass and check finiteness/shape.")
    ap.add_argument("--verify-iree", action="store_true", help="Compile to llvm-cpu and check numerical parity vs eager PyTorch.")
    ap.add_argument("--summary-json", type=Path, default=None, help="Optional path to write JSON summary report.")
    args = ap.parse_args()

    model_ids = list(ALL_MODEL_IDS) if "all" in args.models else list(dict.fromkeys(args.models))
    scales = [True, False] if args.scale == "both" else [args.scale == "compact"]

    results: list[dict[str, Any]] = []
    for mid in model_ids:
        for is_compact in scales:
            if args.irpa_dir is not None:
                t_irpa = time.time()
                irpa_path = save_model_irpa(mid, compact=is_compact, irpa_dir=args.irpa_dir)
                print(
                    f"[export_vla_mlir] Saved IRPA: {irpa_path} "
                    f"({irpa_path.stat().st_size} bytes in {time.time() - t_irpa:.2f}s)",
                    flush=True,
                )
            if args.irpa_only:
                continue
            for bsz in args.batch_sizes:
                print(
                    f"[export_vla_mlir] Exporting model={mid} scale={'compact' if is_compact else 'full'} "
                    f"B={bsz} dynamic={args.dynamic_batch} ...",
                    flush=True,
                )
                rec = export_one(
                    model_id=mid,
                    compact=is_compact,
                    batch_size=bsz,
                    formats=args.formats,
                    out_dir=args.out_dir,
                    save_params=args.save_params,
                    dynamic_batch=args.dynamic_batch,
                    verify_eager=args.verify_eager,
                    verify_iree=args.verify_iree,
                )
                results.append(rec)
                print(
                    f"  -> files={list(rec['files'].values())} "
                    f"export={rec['timings_s']['export_torch_mlir']}s "
                    f"lower={rec['timings_s']['lower_linalg_mlir']}s",
                    flush=True,
                )
                print(f"  -> torch dialects: {rec['torch_dialects']}", flush=True)
                if rec["linalg_dialects"]:
                    print(f"  -> linalg dialects: {rec['linalg_dialects']}", flush=True)
                if rec["iree_parity"] is not None:
                    print(f"  -> iree parity: {rec['iree_parity']}", flush=True)

    if results or args.summary_json is not None:
        summary_path = args.summary_json or (args.out_dir / "export_summary.json")
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[export_vla_mlir] Summary written to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
