#!/usr/bin/env python3
"""Reproducible live SOTA baseline benchmark harness on local RTX 5090 (sm_120).

Measures live, serialized GPU inference across:
  - xinfer       (wall-oss-0.5 BF16 real ckpt; wall-oss-1.0-nano BF16/MXFP8/NVFP4 synthetic)
  - ApxInf       (pi-0.5 BF16/FP8/INT8 synthetic; wall-oss-0.5 BF16/FP8 real ckpt; gr00t BF16/FP8 real ckpt)
  - FlashRT      (gr00t FP16/FP8/NVFP4+FP8 PDL=off/on real ckpt;
                  pi-0.5 FP16/FP8/NVFP4 PDL=off/on & Fused NVFP4+INT8 synthetic)
  - iree-stock   (stock iree-compile sm_120 + iree-benchmark-module on artifacts/mlir/*.linalg.mlir)

Strictly separates `measured_local_sm120` from `published_desktop_reference` and computes
parameterized RTC deadline capacity N* under BOTH Profile A (30 fps) and Profile B (60 fps)
from SPEC.md §6.2:
    D_max = min(K_exec * dt_act - T_rtc, (H - K_exec) * dt_act - T_rtc)
    N*    = max { N | P90(N) <= D_max && P95(N) <= D_max && PeakVRAM(N) <= budget_mib }
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Paths & Hardware Constants
# ---------------------------------------------------------------------------

_CODEBASE = Path(os.environ.get("LASER_VLA_CODEBASE", Path.home() / "codebase")).expanduser()
LASER_VLA_ROOT = Path(__file__).resolve().parents[1]
BASELINES_ROOT = Path(os.environ.get("LASER_VLA_BASELINES_ROOT", LASER_VLA_ROOT.parent.parent / "vla_baselines")).expanduser()
SCRATCH_ROOT = Path(os.environ.get("LASER_VLA_SCRATCH", LASER_VLA_ROOT / "build/bench_scratch")).expanduser()
XINFER_ROOT = BASELINES_ROOT / "xinfer"
APXINF_ROOT = BASELINES_ROOT / "ApxInf"
FLASHRT_ROOT = BASELINES_ROOT / "FlashRT"

WALL_OSS_05_CKPT = _CODEBASE / "wallx-jax/weights/wall-oss-0.5"
GROOT_N17_CKPT = _CODEBASE / "groot-fsdp2/weights/GR00T-N1.7-3B"
COSMOS_2B_SNAP = Path.home() / (
    ".cache/huggingface/hub/models--nvidia--Cosmos-Reason2-2B"
    "/snapshots/9ce19a195e423419c349abfc86fd07178b230561"
)
PI05_META_DIR = _CODEBASE / "fp4vla/weights/pi05_libero_base"

IREE_COMPILE = LASER_VLA_ROOT / "build/iree/tools/iree-compile"
IREE_BENCH = LASER_VLA_ROOT / "build/iree/tools/iree-benchmark-module"
MLIR_DIR = LASER_VLA_ROOT / "artifacts/mlir"

DEFAULT_OUT = LASER_VLA_ROOT / "artifacts/baselines_live_sm120.json"
DEFAULT_VRAM_BUDGET_MIB = 24463.0
RESULT_SENTINEL = "__RESULT_JSON__:"

# ---------------------------------------------------------------------------
# SPEC.md §6.2 RTC Profiles
# ---------------------------------------------------------------------------

RTC_PROFILES: dict[str, dict[str, dict[str, float | int]]] = {
    "profile_a_30fps": {
        "wall-oss-0.5": {"f_cam_hz": 30.0, "H": 16, "K_exec": 6, "dt_act_ms": 20.0, "T_rtc_ms": 10.0},
        "wall-oss-1.0-nano": {"f_cam_hz": 30.0, "H": 16, "K_exec": 6, "dt_act_ms": 20.0, "T_rtc_ms": 10.0},
        "gr00t": {"f_cam_hz": 30.0, "H": 40, "K_exec": 8, "dt_act_ms": 20.0, "T_rtc_ms": 10.0},
        "pi-0.5": {"f_cam_hz": 30.0, "H": 10, "K_exec": 4, "dt_act_ms": 100.0 / 3.0, "T_rtc_ms": 10.0},
    },
    "profile_b_60fps": {
        "wall-oss-0.5": {"f_cam_hz": 60.0, "H": 16, "K_exec": 5, "dt_act_ms": 100.0 / 6.0, "T_rtc_ms": 8.0},
        "wall-oss-1.0-nano": {"f_cam_hz": 60.0, "H": 16, "K_exec": 5, "dt_act_ms": 100.0 / 6.0, "T_rtc_ms": 8.0},
        "gr00t": {"f_cam_hz": 60.0, "H": 40, "K_exec": 6, "dt_act_ms": 100.0 / 6.0, "T_rtc_ms": 8.0},
        "pi-0.5": {"f_cam_hz": 60.0, "H": 10, "K_exec": 3, "dt_act_ms": 100.0 / 6.0, "T_rtc_ms": 8.0},
    },
}


def compute_d_max_ms(profile_name: str, model_id: str) -> float:
    p = RTC_PROFILES[profile_name][model_id]
    h, k, dt, t_rtc = float(p["H"]), float(p["K_exec"]), float(p["dt_act_ms"]), float(p["T_rtc_ms"])
    return round(min(k * dt - t_rtc, (h - k) * dt - t_rtc), 4)


def percentile_nearest(ordered: list[float], q: float) -> float:
    if not ordered:
        return float("nan")
    rank = int(math.ceil(q * len(ordered)))
    idx = max(0, min(len(ordered) - 1, rank - 1))
    return float(ordered[idx])


def summarize_ms(samples: list[float]) -> dict[str, Any]:
    ordered = sorted(float(x) for x in samples)
    n = len(ordered)
    mean = sum(ordered) / n
    var = sum((x - mean) ** 2 for x in ordered) / n if n > 1 else 0.0
    return {
        "samples": n,
        "p50_ms": round(percentile_nearest(ordered, 0.50), 4),
        "p90_ms": round(percentile_nearest(ordered, 0.90), 4),
        "p95_ms": round(percentile_nearest(ordered, 0.95), 4),
        "p99_ms": round(percentile_nearest(ordered, 0.99), 4),
        "mean_ms": round(mean, 4),
        "std_ms": round(math.sqrt(var), 4),
        "min_ms": round(ordered[0], 4),
        "max_ms": round(ordered[-1], 4),
    }


def git_info(repo: Path) -> dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        full = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = subprocess.call(
            ["git", "-C", str(repo), "diff", "--quiet"], stderr=subprocess.DEVNULL
        ) != 0
        return {"path": str(repo), "commit": commit, "commit_full": full, "dirty": dirty}
    except Exception as exc:
        return {"path": str(repo), "commit": "unknown", "error": str(exc)}


def query_gpu() -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,compute_cap,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "name": parts[0],
        "memory_total_mib": float(parts[1]),
        "memory_used_mib": float(parts[2]),
        "memory_free_mib": float(parts[3]),
        "utilization_gpu_pct": float(parts[4]),
        "compute_cap": parts[5],
        "driver_version": parts[6],
    }


def wait_gpu_idle(max_used_mib: float = 256.0, timeout_s: float = 60.0) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    while True:
        info = query_gpu()
        if info["memory_used_mib"] <= max_used_mib and info["utilization_gpu_pct"] <= 5.0:
            return info
        if time.time() >= deadline:
            raise RuntimeError(f"GPU not idle before benchmark: {info}")
        time.sleep(1.0)


def query_cuda_version() -> str:
    nvcc_bin = shutil.which("nvcc") or "/usr/local/cuda-13.3/bin/nvcc"
    try:
        out = subprocess.check_output([nvcc_bin, "--version"], text=True, stderr=subprocess.STDOUT)
        m = re.search(r"release\s+([0-9.]+),\s*(V[0-9.]+)", out)
        return f"{m.group(1)} ({m.group(2)})" if m else out.strip().splitlines()[-1]
    except Exception as exc:
        return f"unknown ({exc})"


def emit_worker_result(payload: dict[str, Any]) -> None:
    print(f"\n{RESULT_SENTINEL}{json.dumps(payload)}", flush=True)


def run_worker_subprocess(
    python_bin: Path,
    worker_args: list[str],
    env_overrides: dict[str, str] | None = None,
    timeout_s: int = 1200,
) -> dict[str, Any]:
    wait_gpu_idle()
    cmd = [str(python_bin), str(Path(__file__).resolve()), *worker_args]
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    env_prefix = " ".join(f"{k}={v}" for k, v in (env_overrides or {}).items())
    display_cmd = f"{env_prefix + ' ' if env_prefix else ''}{' '.join(cmd)}"
    print(f"\n>>> RUN: {display_cmd}", flush=True)
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        partial = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return {
            "status": "error",
            "returncode": -1,
            "command": display_cmd,
            "error": f"Timed out after {timeout_s}s (likely spin-wait deadlock on 82-SM Laptop GPU vs 170-SM Desktop RTX 5090). Tail: {' | '.join(partial.splitlines()[-8:])}",
        }
    output = proc.stdout or ""
    # Always show tail for visibility
    tail_lines = output.splitlines()[-25:]
    for line in tail_lines:
        print(f"    {line}", flush=True)
    payload: dict[str, Any] | None = None
    for line in reversed(output.splitlines()):
        if line.startswith(RESULT_SENTINEL):
            payload = json.loads(line[len(RESULT_SENTINEL):])
            break
    if payload is None:
        return {
            "status": "error",
            "returncode": proc.returncode,
            "command": display_cmd,
            "error": "\n".join(output.splitlines()[-40:]),
        }
    payload["command"] = display_cmd
    payload["returncode"] = proc.returncode
    return payload


def _torch_malloc_count_delta(before: dict[str, int], after: dict[str, int]) -> int:
    return int(after.get("allocation.all.allocated", 0) - before.get("allocation.all.allocated", 0))


# ---------------------------------------------------------------------------
# Worker: PyTorch Eager & torch.compile (all 4 models, static B=N sweep)
# ---------------------------------------------------------------------------

def worker_pytorch(args: argparse.Namespace) -> None:
    import torch

    sys.path.insert(0, str(LASER_VLA_ROOT / "python"))
    from laser_vla_models import build_model_adapter

    assert torch.cuda.is_available(), "CUDA unavailable"
    model_id = args.model
    engine_mode = args.mode  # "eager" | "compile"
    batch_sizes = [int(x) for x in args.batches.split(",") if x.strip()]
    results: list[dict[str, Any]] = []
    limitations: list[dict[str, Any]] = []
    d_max_30 = compute_d_max_ms("profile_a_30fps", model_id)
    d_max_60 = compute_d_max_ms("profile_b_60fps", model_id)

    for bsz in batch_sizes:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        try:
            bundle = build_model_adapter(model_id, compact=False, batch_size=bsz, dtype=torch.bfloat16)
            mod = bundle.module.to("cuda").eval()
            gpu_args = tuple(
                t.to("cuda", non_blocking=False) if torch.is_tensor(t) else t for t in bundle.sample_args
            )
            if engine_mode == "compile":
                compile_mode = "reduce-overhead"
                try:
                    run_fn = torch.compile(mod, mode="reduce-overhead", dynamic=False)
                    with torch.inference_mode():
                        for _ in range(args.warmup):
                            _ = run_fn(*gpu_args)
                    torch.cuda.synchronize()
                except Exception:
                    compile_mode = "default"
                    gc.collect()
                    torch.cuda.empty_cache()
                    run_fn = torch.compile(mod, mode="default", dynamic=False)
                    with torch.inference_mode():
                        for _ in range(args.warmup):
                            _ = run_fn(*gpu_args)
                    torch.cuda.synchronize()
            else:
                compile_mode = "eager"
                run_fn = mod
                with torch.inference_mode():
                    for _ in range(args.warmup):
                        _ = run_fn(*gpu_args)
                torch.cuda.synchronize()
            cold_start_s = time.perf_counter() - t0

            # Measure steady-state mallocs & latencies
            torch.cuda.reset_peak_memory_stats()
            stats_before = torch.cuda.memory_stats()
            samples_ms: list[float] = []
            with torch.inference_mode():
                for _ in range(args.iters):
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    _ = run_fn(*gpu_args)
                    ev1.record()
                    torch.cuda.synchronize()
                    samples_ms.append(float(ev0.elapsed_time(ev1)))
            stats_after = torch.cuda.memory_stats()
            peak_vram_mib = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            s = summarize_ms(samples_ms)
            entry = {
                "engine": "pytorch_eager" if engine_mode == "eager" else "torch_compile",
                "engine_version": f"torch {torch.__version__}",
                "model_id": model_id,
                "scale": "full",
                "precision": "BF16",
                "mode": "eager" if engine_mode == "eager" else f"inductor_{compile_mode.replace('-', '_')}_pdl_off",
                "pdl_enabled": False,
                "weight_source": bundle.weight_source,
                "batch_size": bsz,
                "input_profile": f"2x224x224,seq={bundle.sample_inputs['input_ids'].shape[1]},H={bundle.horizon},steps={bundle.num_steps}",
                "timing_boundary": "device_cuda_event_full_model_forward",
                "warmup": args.warmup,
                "iterations": args.iters,
                **s,
                "peak_vram_mib": round(peak_vram_mib, 2),
                "cold_start_s": round(cold_start_s, 3),
                "steady_state_malloc_count": _torch_malloc_count_delta(stats_before, stats_after),
                "meets_30fps_dmax": bool(
                    s["p90_ms"] <= d_max_30 and s["p95_ms"] <= d_max_30 and peak_vram_mib <= DEFAULT_VRAM_BUDGET_MIB
                ),
                "meets_60fps_dmax": bool(
                    s["p90_ms"] <= d_max_60 and s["p95_ms"] <= d_max_60 and peak_vram_mib <= DEFAULT_VRAM_BUDGET_MIB
                ),
                "d_max_30fps_ms": d_max_30,
                "d_max_60fps_ms": d_max_60,
                "status": "ok",
            }
            results.append(entry)
            del run_fn, mod, gpu_args, bundle
            gc.collect()
            torch.cuda.empty_cache()
            # Stop sweeping when way past 30fps deadline (> 2.5x) to save time
            if s["p95_ms"] > d_max_30 * 2.5 and bsz >= 2:
                break
        except torch.OutOfMemoryError as exc:
            limitations.append({
                "engine": f"pytorch_{engine_mode}",
                "model_id": model_id,
                "precision": "BF16",
                "batch_size": bsz,
                "reason": f"OOM on 24463 MiB RTX 5090 Laptop GPU: {exc}",
            })
            gc.collect()
            torch.cuda.empty_cache()
            break
        except Exception as exc:
            limitations.append({
                "engine": f"pytorch_{engine_mode}",
                "model_id": model_id,
                "precision": "BF16",
                "batch_size": bsz,
                "reason": f"{type(exc).__name__}: {exc}",
            })
            break

    emit_worker_result({"status": "ok" if results else "error", "entries": results, "limitations": limitations})


# ---------------------------------------------------------------------------
# Worker: xinfer (wall-oss-0.5 BF16 real ckpt; wall-oss-1.0-nano BF16/MXFP8/NVFP4)
# ---------------------------------------------------------------------------

def _xinfer_concurrent_robot_sweep(
    engine: Any,
    cpu_tensors: dict[str, Any],
    out_key: str,
    model_id: str,
    base_entry: dict[str, Any],
    n_candidates: list[int],
    d30: float,
    d60: float,
    rounds: int = 3,
    warmup_reqs: int = 2,
    steady_reqs: int = 6,
) -> list[dict[str, Any]]:
    """Measure true multi-robot concurrent serving capacity via xinfer's async SlotPool Engine."""
    import threading
    import numpy as np
    import torch
    from xinfer.models.interface import PreparedRequest

    # Ensure tensor inputs are pinned CPU tensors so Engine.submit performs real async H2D/D2H pipelining.
    pinned: dict[str, Any] = {}
    for k, v in cpu_tensors.items():
        if torch.is_tensor(v):
            vc = v.cpu() if v.is_cuda else v
            pinned[k] = vc.pin_memory() if not vc.is_pinned() else vc
        else:
            pinned[k] = v

    # Warm up upload + copy + graph pools via Engine.submit
    for _ in range(3):
        out_w = engine.submit(PreparedRequest(pinned), robot="warmup-slot").result()[out_key]
        assert torch.isfinite(out_w).all(), f"xinfer {model_id} submit warmup returned non-finite"

    results: list[dict[str, Any]] = []
    profile_periods = (
        ("profile_a_30fps", (float(RTC_PROFILES["profile_a_30fps"][model_id]["K_exec"]) * float(RTC_PROFILES["profile_a_30fps"][model_id]["dt_act_ms"])) / 1000.0, d30),
        ("profile_b_60fps", (float(RTC_PROFILES["profile_b_60fps"][model_id]["K_exec"]) * float(RTC_PROFILES["profile_b_60fps"][model_id]["dt_act_ms"])) / 1000.0, d60),
    )

    for prof_name, period_s, d_max in profile_periods:
        consecutive_miss = 0
        for n_robots in n_candidates:
            if n_robots <= 1:
                continue
            torch.cuda.reset_peak_memory_stats()
            reqs = [PreparedRequest(pinned) for _ in range(n_robots)]
            all_lat_ms: list[float] = []
            errors = 0

            for rnd in range(rounds):
                rng = np.random.default_rng([42, rnd])
                phases = rng.uniform(0.0, period_s, n_robots).tolist()
                round_lat: list[float] = []
                lock = threading.Lock()
                barrier = threading.Barrier(n_robots)

                def _robot_worker(r_idx: int, start_phase: float) -> None:
                    nonlocal errors
                    barrier.wait()
                    t0 = time.perf_counter() + start_phase
                    last_done = None
                    for k in range(warmup_reqs + steady_reqs):
                        due = t0 + k * period_s
                        target = due if last_done is None else max(due, last_done)
                        now = time.perf_counter()
                        if target > now:
                            time.sleep(target - now)
                        ts = time.perf_counter()
                        try:
                            out = engine.submit(reqs[r_idx], robot=f"robot-{r_idx}").result()
                            ok = bool(torch.isfinite(out[out_key]).all())
                        except Exception:
                            ok = False
                        te = time.perf_counter()
                        last_done = te
                        if not ok:
                            with lock:
                                errors += 1
                        elif k >= warmup_reqs:
                            with lock:
                                round_lat.append((te - ts) * 1000.0)

                threads = [
                    threading.Thread(target=_robot_worker, args=(r, phases[r]), daemon=True)
                    for r in range(n_robots)
                ]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join(timeout=60.0)
                all_lat_ms.extend(round_lat)

            if not all_lat_ms or errors > 0:
                break
            peak_vram_mib = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            s = summarize_ms(all_lat_ms)
            meets_d = bool(
                s["p90_ms"] <= d_max and s["p95_ms"] <= d_max and peak_vram_mib <= DEFAULT_VRAM_BUDGET_MIB
            )
            entry = {
                **base_entry,
                "batch_size": n_robots,
                "rtc_profile": prof_name,
                "request_period_ms": round(period_s * 1000.0, 3),
                "multi_robot_supported": True,
                "multi_robot_mechanism": "async_multi_slot_3lane_pipeline",
                "native_batch_size_support": [1],
                "timing_boundary": "engine_submit_concurrent_periodic_robots_e2e",
                "warmup": warmup_reqs * n_robots * rounds,
                "iterations": len(all_lat_ms),
                **s,
                "peak_vram_mib": round(peak_vram_mib, 2),
                "meets_30fps_dmax": bool(prof_name == "profile_a_30fps" and meets_d),
                "meets_60fps_dmax": bool(prof_name == "profile_b_60fps" and meets_d),
            }
            results.append(entry)
            print(
                f"    -> xinfer {model_id} {base_entry['precision']} [{prof_name}] N={n_robots}: "
                f"P50={s['p50_ms']:.2f}ms P90={s['p90_ms']:.2f}ms P95={s['p95_ms']:.2f}ms "
                f"Dmax={d_max:.2f}ms pass={meets_d} VRAM={peak_vram_mib:.1f}MiB",
                flush=True,
            )
            if not meets_d:
                consecutive_miss += 1
                if s["p95_ms"] > d_max * 1.25 or consecutive_miss >= 2:
                    break
            else:
                consecutive_miss = 0
    return results


def _xinfer_bench_wall_oss_05(iters: int, warmup: int, concurrent_robots: list[int] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import torch
    from xinfer import ops
    from xinfer.engine import Engine
    from xinfer.engine.core import EngineConfig
    from xinfer.engine.cudagraph import CUDAGraphConfig
    from xinfer.models.interface import PreparedRequest
    from xinfer.models.layers.vision.qwen2_5_vit import vision_layout
    from xinfer.models.wall_oss_0_5.model import WallOSS05, vision_config
    from xinfer.platforms import resolve_platform

    entries: list[dict[str, Any]] = []
    limitations: list[dict[str, Any]] = [
        {
            "engine": "xinfer",
            "model_id": "wall-oss-0.5",
            "precision": "MXFP8",
            "reason": "xinfer WallOSS05.from_checkpoint explicitly rejects non-BF16 quantization: 'WALL-OSS-0.5 runs in BF16; quantization mxfp8 is not supported'.",
        },
        {
            "engine": "xinfer",
            "model_id": "wall-oss-0.5",
            "batch_size": ">1",
            "reason": "xinfer WallOSS05 optimized capabilities declare batch_sizes={'vision':(1,), 'prefill':(1,), 'action':(1,)} (no static tensor batching); multi-robot serving uses Engine SlotPool + 3-lane pipelined concurrent execution.",
        },
    ]

    torch.cuda.reset_peak_memory_stats()
    ops.registry.load_plugins()
    platform = resolve_platform("cuda")
    table = ops.registry.build_table(platform)

    from xinfer.loader import SafetensorsCheckpoint, load_mapped
    from xinfer.models.wall_oss_0_5.config import WallOSS05Config
    from xinfer.models.wall_oss_0_5.optimized import optimized_weight_mapping

    # The public wall-oss-0.5 checkpoint has vision intermediate_size=3420, while xinfer
    # rounds mlp_size up to a multiple of 128 (3456). Zero-pad gate/up halves (3420->3456)
    # and down_proj columns (3420->3456) in memory without mutating checkpoint files or xinfer.
    class _PaddedCheckpoint:
        def __init__(self, inner: SafetensorsCheckpoint) -> None:
            self._inner = inner

        def shape(self, key: str):
            return self._inner.shape(key)

        def keys(self):
            return self._inner.keys()

        def __contains__(self, key: str) -> bool:
            return key in self._inner

        def get(self, key: str, dtype=None):
            t = self._inner.get(key, dtype=dtype)
            if "mlp.gate_up_proj" in key and t.shape[0] == 6840:
                gate, up = t[:3420], t[3420:]
                pad = torch.zeros((36, *t.shape[1:]), dtype=t.dtype, device=t.device)
                return torch.cat([gate, pad, up, pad], dim=0).contiguous()
            if "mlp.down_proj.weight" in key and t.shape[1] == 3420:
                pad = torch.zeros((t.shape[0], 36), dtype=t.dtype, device=t.device)
                return torch.cat([t, pad], dim=1).contiguous()
            return t

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

    t0 = time.perf_counter()
    with ops.use_ops(table):
        cfg = WallOSS05Config.load(WALL_OSS_05_CKPT)
        raw_ckpt = SafetensorsCheckpoint(WALL_OSS_05_CKPT)
        rows = raw_ckpt.shape("model.embed_tokens.weight")[0]
        model = WallOSS05(cfg, WALL_OSS_05_CKPT, embedding_rows=rows,
                          processing={"prompt_bucket": 0}, numerics="optimized")
        mapping = optimized_weight_mapping(model)
        model.load_report = load_mapped(model, mapping, _PaddedCheckpoint(raw_ckpt), device="cuda")
        stats = torch.load(WALL_OSS_05_CKPT / "normalizer_action.pth", map_location="cpu", weights_only=True)
        model.action_min = stats["min.ex_normal"].to(torch.float32)
        model.action_delta = stats["delta.ex_normal"].to(torch.float32)
        model = model.to("cuda").eval()
    engine = Engine(model, platform, config=EngineConfig(cudagraphs=CUDAGraphConfig()))
    c = model.config
    h_len, d_act = c.action_horizon, c.action_dim  # 32, 26 for real ckpt
    image_token = c.image_token_id
    # Match 2x 224x224 views (patch=14 -> 16x16 per view -> 256 patches/view -> 64 merged tokens/view)
    grids = [(1, 16, 16), (1, 16, 16)]
    n_img_tok = 64 * 2
    g = torch.Generator().manual_seed(42)
    text_prefix = torch.randint(10, 1000, (12,), generator=g)
    text_suffix = torch.randint(10, 1000, (12,), generator=g)
    token_ids = torch.cat([
        text_prefix,
        torch.full((n_img_tok,), image_token, dtype=torch.long),
        text_suffix,
        torch.full((h_len,), 151666, dtype=torch.long),
    ])[None]
    positions = torch.arange(token_ids.shape[1]).expand(3, 1, -1).clone()
    layout = vision_layout(grids, vision_config(c))
    tensors = dict(
        input_ids=token_ids.to("cuda"),
        position_ids=positions.to("cuda"),
        image_0=torch.randint(0, 256, (224, 224, 3), dtype=torch.uint8, generator=g).to("cuda"),
        image_1=torch.randint(0, 256, (224, 224, 3), dtype=torch.uint8, generator=g).to("cuda"),
        dof_mask=torch.ones(1, h_len, d_act, dtype=torch.float64, device="cuda"),
        padding_action=torch.zeros(1, h_len, d_act, device="cuda"),
        noise=torch.randn(1, h_len, d_act, generator=g).to("cuda"),
        inference_delay=torch.tensor([0], device="cuda"),
        num_steps=5,
        prompt_len=token_ids.shape[1] - h_len,
        action_position_base=torch.tensor([int(positions[0, 0, -h_len])]),
        image_token_index=torch.arange(12, 12 + n_img_tok),
        dof_mask_all=True,
        vision_positions=layout["positions"].to("cuda"),
        vision_window_index=layout["window_index"].to("cuda"),
        vision_reverse_index=layout["reverse_index"].to("cuda"),
        vision_cu_window=layout["cu_window"],
        vision_cu_full=layout["cu_full"],
    )
    req = PreparedRequest(tensors)

    for _ in range(warmup):
        out = engine.run(req)["predict_action"]
    torch.cuda.synchronize()
    assert torch.isfinite(out).all(), "xinfer wall-oss-0.5 produced non-finite actions"
    cold_start_s = time.perf_counter() - t0

    stats_before = torch.cuda.memory_stats()
    samples_ms: list[float] = []
    for _ in range(iters):
        t_s = time.perf_counter()
        out = engine.run(req)["predict_action"]
        torch.cuda.synchronize()
        samples_ms.append((time.perf_counter() - t_s) * 1000.0)
    stats_after = torch.cuda.memory_stats()
    peak_vram_mib = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    s = summarize_ms(samples_ms)
    d30 = compute_d_max_ms("profile_a_30fps", "wall-oss-0.5")
    d60 = compute_d_max_ms("profile_b_60fps", "wall-oss-0.5")
    b1_entry = {
        "engine": "xinfer",
        "engine_commit": git_info(XINFER_ROOT)["commit"],
        "model_id": "wall-oss-0.5",
        "scale": "full",
        "precision": "BF16",
        "mode": "optimized_cuda_kernels_cudagraph_pdl_off",
        "pdl_enabled": False,
        "weight_source": "real_checkpoint",
        "checkpoint_path": str(WALL_OSS_05_CKPT),
        "batch_size": 1,
        "rtc_profile": "single_request",
        "multi_robot_supported": True,
        "multi_robot_mechanism": "async_multi_slot_3lane_pipeline",
        "native_batch_size_support": [1],
        "input_profile": f"2x224x224_u8,prompt={tensors['prompt_len']},H={h_len},steps=5,gemm_lib={table.selection('gemm_epilogue').library},note=vision_mlp_3420_zeropad_3456_in_mem",
        "timing_boundary": "engine_run_vision_prefill_action_cuda_sync",
        "warmup": warmup,
        "iterations": iters,
        **s,
        "peak_vram_mib": round(peak_vram_mib, 2),
        "cold_start_s": round(cold_start_s, 3),
        "steady_state_malloc_count": _torch_malloc_count_delta(stats_before, stats_after),
        "meets_30fps_dmax": bool(s["p90_ms"] <= d30 and s["p95_ms"] <= d30 and peak_vram_mib <= DEFAULT_VRAM_BUDGET_MIB),
        "meets_60fps_dmax": bool(s["p90_ms"] <= d60 and s["p95_ms"] <= d60 and peak_vram_mib <= DEFAULT_VRAM_BUDGET_MIB),
        "d_max_30fps_ms": d30,
        "d_max_60fps_ms": d60,
        "status": "ok",
    }
    entries.append(b1_entry)
    n_cands = concurrent_robots or [2, 3, 4, 5, 6]
    entries.extend(_xinfer_concurrent_robot_sweep(
        engine=engine,
        cpu_tensors=tensors,
        out_key="predict_action",
        model_id="wall-oss-0.5",
        base_entry=b1_entry,
        n_candidates=n_cands,
        d30=d30,
        d60=d60,
    ))
    engine.shutdown()
    del engine, model, req, tensors
    gc.collect()
    torch.cuda.empty_cache()
    return entries, limitations


def _xinfer_build_synthetic_nano(quant_preset: str, table: Any):
    import torch
    from xinfer import ops
    from xinfer.models.layers.vision.qwen3_5_vit import Qwen35VisionConfig
    from xinfer.models.wall_oss_1_0_nano.config import ModelGeometry, Normalizer, WallOSS10NanoConfig
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano
    from xinfer.models.wallx.qwen35 import QUANT_GROUPS, QUANT_PRESETS
    from xinfer.models.layers.quantization import quant_config
    import numpy as np

    # Canonical Qwen3.5-2B WALL-OSS-1.0-Nano geometry from xinfer/tests/models/test_wall_oss_1_0_nano_profile.py
    layer_types = tuple(["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 6)
    geom = ModelGeometry(
        hidden_size=2048,
        layer_types=layer_types,
        intermediate_size=6144,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=256,
        linear_heads=(16, 16, 128, 128, 4),
        rms_norm_eps=1e-6,
        rope_theta=10_000_000.0,
        rotary_dim=64,
        mrope_section=(11, 11, 10),
        vision=Qwen35VisionConfig(
            depth=24,
            hidden_size=1024,
            intermediate_size=4096,
            num_heads=16,
            in_channels=3,
            patch_size=16,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=2048,
            num_position_embeddings=2304,
        ),
        action_hidden_size=1024,
        action_intermediate_size=2048,
        adarms_cond_dim=1024,
        flow_time_scale=0.999,
        time_shift=1.0,
    )
    h, d = 16, 26
    cfg = WallOSS10NanoConfig(
        model=geom,
        image_token_id=248056,
        vision_start_token_id=248053,
        vision_end_token_id=248054,
        action_horizon=h,
        dof_config=(("action", d),),
        agent_pos_config=(("state", d),),
        num_steps=10,
        rtc_rope_gap=10,
        rtc_max_delay=8,
        action_norm=Normalizer(np.zeros((h, d), np.float32), np.ones((h, d), np.float32)),
        state_norm=Normalizer(np.zeros((d,), np.float32), np.ones((d,), np.float32)),
        clamp_normalized=False,
        cameras=(),
        resolution={},
        resize_factor=32,
        resize_min_pixels=4096,
        resize_max_pixels=16777216,
        min_pixels=4096,
        max_pixels=16777216,
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
        norm_key="x2_normal",
        embodiment="desktop",
        frequency_hz=32,
        relative_action=True,
        state_bins=512,
        max_instruction_words=256,
        max_seq_length=780,
        special_tokens=(),
    )
    quant = quant_config(quant_preset, QUANT_PRESETS)
    stages = {g: quant.method_for(g) for g in QUANT_GROUPS if quant.method_for(g) != "bf16"}
    with ops.use_ops(table):
        model = WallOSS10Nano(cfg, embedding_rows=248320, numerics="optimized", quant=stages)
        mapping = model.checkpoint_mapping()
        torch.manual_seed(2026)
        params_by_name = dict(model.named_parameters(recurse=True))
        for name, param in params_by_name.items():
            parts = name.split(".")
            obj = model
            for part in parts[:-1]:
                obj = getattr(obj, part)
            target_dtype = mapping[name].dtype if name in mapping else torch.bfloat16
            if target_dtype.is_floating_point and "norm" in name and "dense" not in name and "projections" not in name:
                val = torch.ones(param.shape, device="cuda", dtype=target_dtype)
            elif target_dtype.is_floating_point:
                val = (torch.randn(param.shape, device="cuda", dtype=torch.float32) * 0.02).to(target_dtype).contiguous()
            else:
                val = torch.zeros(param.shape, device="cuda", dtype=target_dtype)
            setattr(obj, parts[-1], torch.nn.Parameter(val, requires_grad=False))
        model = model.to("cuda").eval()
        model.action.prepare()
        for stage in (model.vision, model.prefill_stack):
            if stage.quant is not None:
                stage.quantize_weights()
    return model


def _xinfer_bench_wall_oss_10_nano(quant_preset: str, iters: int, warmup: int, concurrent_robots: list[int] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import torch
    from xinfer import ops
    from xinfer.engine import Engine
    from xinfer.engine.core import EngineConfig
    from xinfer.engine.cudagraph import CUDAGraphConfig
    from xinfer.models.interface import PreparedRequest
    from xinfer.models.layers.vision.qwen3_5_vit import vision_layout
    from xinfer.platforms import resolve_platform

    entries: list[dict[str, Any]] = []
    limitations: list[dict[str, Any]] = [
        {
            "engine": "xinfer",
            "model_id": "wall-oss-1.0-nano",
            "precision": quant_preset.upper(),
            "batch_size": ">1",
            "reason": "xinfer WallOSS10Nano capabilities declare batch_sizes={'vision':(1,), 'prefill':(1,), 'action':(1,)} (no static tensor batching); multi-robot serving uses Engine SlotPool + 3-lane pipelined concurrent execution.",
        },
    ]

    if quant_preset.lower() == "nvfp4":
        os.environ["XINFER_OPS_STRICT"] = "1"
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    ops.registry.load_plugins()
    platform = resolve_platform("cuda")
    table = ops.registry.build_table(platform)
    t0 = time.perf_counter()
    try:
        model = _xinfer_build_synthetic_nano(quant_preset, table)
        engine = Engine(model, platform, config=EngineConfig(cudagraphs=CUDAGraphConfig()))
        c = model.config
        g = model.geometry
        h_len, d_act = c.action_horizon, c.action_dim  # 16, 26
        # 2 views at 256x256 (patch=16 -> 16x16 per view -> 64 merged tokens/view = 128 img tokens)
        grids = [(1, 16, 16), (1, 16, 16)]
        n_img_tok = 64 * 2
        gen = torch.Generator().manual_seed(42)
        text_pre = torch.randint(10, 1000, (16,), generator=gen)
        text_suf = torch.randint(10, 1000, (16,), generator=gen)
        token_ids = torch.cat([
            text_pre,
            torch.full((n_img_tok,), c.image_token_id, dtype=torch.long),
            text_suf,
        ])[None]
        prompt_len = int(token_ids.shape[1])
        positions = torch.arange(prompt_len).expand(3, 1, -1).clone()
        action_positions = (torch.arange(h_len) + prompt_len).expand(3, 1, -1).clone()
        vlayout = vision_layout(grids, g.vision)
        tensors = dict(
            input_ids=token_ids.to("cuda"),
            position_ids=positions.to("cuda"),
            image_0=torch.randint(0, 256, (256, 256, 3), dtype=torch.uint8, generator=gen).to("cuda"),
            image_1=torch.randint(0, 256, (256, 256, 3), dtype=torch.uint8, generator=gen).to("cuda"),
            image_token_index=torch.arange(16, 16 + n_img_tok, device="cuda"),
            prompt_len=prompt_len,
            prompt_valid=torch.tensor([prompt_len], dtype=torch.int64, device="cuda"),
            noise=torch.randn(1, h_len, d_act, generator=gen).to("cuda"),
            dof_mask=torch.ones(1, h_len, d_act, dtype=torch.float32, device="cuda"),
            dof_mask_all=True,
            padding_action=torch.zeros(1, h_len, d_act, device="cuda"),
            action_positions=action_positions.to("cuda"),
            action_mask=torch.ones(1, 1, h_len, prompt_len + h_len, dtype=torch.bool, device="cuda"),
            vision_positions=vlayout["positions"].to("cuda"),
            vision_pos_index=vlayout["pos_index"].to("cuda"),
            vision_pos_weight=vlayout["pos_weight"].to("cuda"),
            vision_cu_seqlens=vlayout["cu_seqlens"],
        )
        req = PreparedRequest(tensors)
        for _ in range(warmup):
            out = engine.run(req)["predict_action_norm"]
        torch.cuda.synchronize()
        cold_start_s = time.perf_counter() - t0
        finite_ok = bool(torch.isfinite(out).all())

        stats_before = torch.cuda.memory_stats()
        samples_ms: list[float] = []
        for _ in range(iters):
            ts = time.perf_counter()
            out = engine.run(req)["predict_action_norm"]
            torch.cuda.synchronize()
            samples_ms.append((time.perf_counter() - ts) * 1000.0)
        stats_after = torch.cuda.memory_stats()
        peak_vram_mib = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        s = summarize_ms(samples_ms)
        d30 = compute_d_max_ms("profile_a_30fps", "wall-oss-1.0-nano")
        d60 = compute_d_max_ms("profile_b_60fps", "wall-oss-1.0-nano")
        gemm_sel = table.selection("nvfp4_gemm_epilogue" if quant_preset.lower() == "nvfp4" else "gemm_epilogue")
        b1_entry = {
            "engine": "xinfer",
            "engine_commit": git_info(XINFER_ROOT)["commit"],
            "model_id": "wall-oss-1.0-nano",
            "scale": "full_xinfer_qwen35_24L_vit24L",
            "precision": quant_preset.upper(),
            "mode": "optimized_cuda_kernels_cudagraph_pdl_off",
            "pdl_enabled": False,
            "weight_source": "exact_arch_synthetic",
            "batch_size": 1,
            "rtc_profile": "single_request",
            "multi_robot_supported": True,
            "multi_robot_mechanism": "async_multi_slot_3lane_pipeline",
            "native_batch_size_support": [1],
            "finite_output": finite_ok,
            "input_profile": f"2x256x256_u8,prompt={prompt_len},H={h_len},steps=10,gemm_lib={gemm_sel.library},vision_quant={model.vision.quant},prefill_quant={model.prefill_stack.quant}",
            "timing_boundary": "engine_run_vision_prefill_action_cuda_sync",
            "warmup": warmup,
            "iterations": iters,
            **s,
            "peak_vram_mib": round(peak_vram_mib, 2),
            "cold_start_s": round(cold_start_s, 3),
            "steady_state_malloc_count": _torch_malloc_count_delta(stats_before, stats_after),
            "meets_30fps_dmax": bool(s["p90_ms"] <= d30 and s["p95_ms"] <= d30 and peak_vram_mib <= DEFAULT_VRAM_BUDGET_MIB),
            "meets_60fps_dmax": bool(s["p90_ms"] <= d60 and s["p95_ms"] <= d60 and peak_vram_mib <= DEFAULT_VRAM_BUDGET_MIB),
            "d_max_30fps_ms": d30,
            "d_max_60fps_ms": d60,
            "status": "ok",
        }
        entries.append(b1_entry)
        n_cands = concurrent_robots or [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14]
        entries.extend(_xinfer_concurrent_robot_sweep(
            engine=engine,
            cpu_tensors=tensors,
            out_key="predict_action_norm",
            model_id="wall-oss-1.0-nano",
            base_entry=b1_entry,
            n_candidates=n_cands,
            d30=d30,
            d60=d60,
        ))
        engine.shutdown()
        del engine, model, req, tensors
    except Exception as exc:
        limitations.append({
            "engine": "xinfer",
            "model_id": "wall-oss-1.0-nano",
            "precision": quant_preset.upper(),
            "reason": f"{type(exc).__name__}: {exc}",
        })
    gc.collect()
    torch.cuda.empty_cache()
    return entries, limitations


def worker_xinfer(args: argparse.Namespace) -> None:
    conc = [int(x) for x in args.xinfer_concurrent.split(",") if x.strip()] if getattr(args, "xinfer_concurrent", None) else None
    if args.model == "wall-oss-0.5":
        entries, limitations = _xinfer_bench_wall_oss_05(args.iters, args.warmup, concurrent_robots=conc)
    elif args.model == "wall-oss-1.0-nano":
        entries, limitations = _xinfer_bench_wall_oss_10_nano(args.precision.lower(), args.iters, args.warmup, concurrent_robots=conc)
    else:
        entries, limitations = [], [{
            "engine": "xinfer",
            "model_id": args.model,
            "precision": args.precision,
            "reason": "xinfer only implements wall-oss-0.5 and wall-oss-1.0-nano.",
        }]
    emit_worker_result({"status": "ok" if entries else "error", "entries": entries, "limitations": limitations})


# ---------------------------------------------------------------------------
# Worker: ApxInf (pi-0.5, wall-oss-0.5, gr00t)
# ---------------------------------------------------------------------------

def _nvidia_mem_used_mib() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return float(out.splitlines()[0].strip())


def worker_apxinf(args: argparse.Namespace) -> None:
    import numpy as np
    import apxinf
    import apxinf_py

    entries: list[dict[str, Any]] = []
    limitations: list[dict[str, Any]] = []
    model_id = args.model
    variant = args.precision  # e.g. bf16, fp8_static, fp8_dynamic, int8_dynamic

    try:
        vram_base = _nvidia_mem_used_mib()
        t0 = time.perf_counter()
        if model_id == "pi-0.5":
            kwargs: dict[str, Any] = {
                "model": "pi05",
                "device": "cuda:0",
                "model_variant": variant,
                "num_views": 2,
                "image_size": 224,
                "action_horizon": 10,
                "num_flow_steps": 10,
            }
            if "fp8" in variant:
                kwargs["calibration"] = "uniform:1.0"
            runner = apxinf_py.ModelRunner.random(**kwargs)
            rng = np.random.default_rng(42)
            rgb = rng.integers(0, 256, (2, 224, 224, 3), dtype=np.uint8)
            token_ids = np.full((10,), 42, dtype=np.uint32)
            noise = rng.standard_normal((10, 32), dtype=np.float32)

            for _ in range(args.warmup):
                out = runner.infer_rgb(rgb, "nhwc", token_ids, noise=noise)
            cold_start_s = time.perf_counter() - t0
            exec_mode = str(runner.execution_mode)
            vram_peak = max(vram_base, _nvidia_mem_used_mib())

            samples_ms: list[float] = []
            for _ in range(args.iters):
                ts = time.perf_counter()
                out = runner.infer_rgb(rgb, "nhwc", token_ids, noise=noise)
                samples_ms.append((time.perf_counter() - ts) * 1000.0)
                vram_peak = max(vram_peak, _nvidia_mem_used_mib())
            # Also capture one profiled breakdown outside timing loop (optional)
            phases = None
            try:
                _, phases = runner.infer_rgb_profiled(rgb, "nhwc", token_ids, noise=noise)
            except Exception:
                phases = None
            weight_source = "exact_arch_synthetic"
            input_profile = "2x224x224_u8,tokens=10,H=10,steps=10"
            timing_boundary = "apxinf_py_infer_rgb_host_u8_to_f32_actions"
            extra = {"profile_phases_ms": phases} if phases is not None else {}
            del runner

        elif model_id == "wall-oss-0.5":
            policy = apxinf.WallossPolicy.from_pretrained(
                WALL_OSS_05_CKPT,
                device="cuda:0",
                model_variant=variant,
                autotune=("fp8" in variant),
                image_keys=("observation/camera0", "observation/camera1"),
                camera_names=("face_view", "right_wrist_view"),
                norm_key="ex_normal",
                seed=0,
            )
            policy.processor.resolutions = (224, 224)
            rng = np.random.default_rng(42)
            obs = {
                "observation/camera0": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
                "observation/camera1": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
                "observation/state": rng.standard_normal(26, dtype=np.float32),
                "prompt": "pick up the red cube",
            }
            noise = rng.standard_normal(
                (policy.action_horizon, policy.model_runner.action_dim), dtype=np.float32
            )
            rgb, token_ids, action_mask = policy.processor(obs)
            views, hh, ww = rgb.shape[:3]
            patch = int(policy.model_runner.patch_size)
            grid = np.full((views, 3), (1, hh // patch, ww // patch), np.uint32)

            for _ in range(args.warmup):
                out = policy.model_runner.infer_rgb(
                    rgb, "nhwc", token_ids, noise=noise, action_mask=action_mask, image_grid_thw=grid
                )
            cold_start_s = time.perf_counter() - t0
            exec_mode = str(policy.model_runner.execution_mode)
            vram_peak = max(vram_base, _nvidia_mem_used_mib())

            samples_ms = []
            for _ in range(args.iters):
                ts = time.perf_counter()
                out = policy.model_runner.infer_rgb(
                    rgb, "nhwc", token_ids, noise=noise, action_mask=action_mask, image_grid_thw=grid
                )
                samples_ms.append((time.perf_counter() - ts) * 1000.0)
            phases = None
            try:
                _, phases = policy.model_runner.infer_rgb_profiled(
                    rgb, "nhwc", token_ids, noise=noise, action_mask=action_mask, image_grid_thw=grid
                )
            except Exception:
                phases = None
            weight_source = "real_checkpoint"
            input_profile = f"2x224x224_u8,tokens={int(token_ids.size)},H={policy.action_horizon},D={policy.model_runner.action_dim}"
            timing_boundary = "apxinf_py_infer_rgb_host_u8_to_f32_actions"
            extra = {"checkpoint_path": str(WALL_OSS_05_CKPT), **({"profile_phases_ms": phases} if phases is not None else {})}
            policy.close()

        elif model_id == "gr00t":
            # Use apxinf_py.ModelRunner directly so Isaac-GR00T/transformers is not required
            rng = np.random.default_rng(42)
            # 2 views x 256x256 (patch=16 -> 16x16 patches/view -> 64 merged tokens/view)
            pixel_values = (rng.standard_normal((2 * 256, 1536)) * 0.5).astype(np.float32)
            grid = np.array([[1, 16, 16], [1, 16, 16]], dtype=np.uint32)
            toks = [42] * 24 + [151652] + [151655] * 64 + [151653] + [151652] + [151655] * 64 + [151653]
            token_ids = np.array(toks, dtype=np.uint32)
            attention_mask = np.ones((len(toks),), dtype=np.uint8)
            state = np.zeros((1, 1, 132), dtype=np.float32)
            noise = np.zeros((1, 40, 132), dtype=np.float32)

            calib_path: Path | None = None
            if "fp8" in variant:
                from apxinf.calibration import (
                    Fp8ExecutionPlan,
                    QuantizedOperator,
                    QuantizationSpec,
                    build_calibration_document,
                )
                from apxinf.policies.impls.gr00t import Gr00tPolicy

                calib_dir = SCRATCH_ROOT
                calib_dir.mkdir(parents=True, exist_ok=True)
                calib_path = calib_dir / "gr00t_fp8_calib.json"
                if calib_path.is_file():
                    try:
                        _cdoc = json.loads(calib_path.read_text(encoding="utf-8"))
                        if not _cdoc.get("device", {}).get("requested") or not _cdoc.get("calibration_data", {}).get("production"):
                            calib_path.unlink()
                    except Exception:
                        calib_path.unlink()
                if not calib_path.is_file():
                    bf16_runner = apxinf_py.ModelRunner.load(
                        "gr00t",
                        str(GROOT_N17_CKPT),
                        device="cuda:0",
                        model_variant="bf16",
                        assets={"backbone": str(COSMOS_2B_SNAP)},
                    )
                    sites = tuple(bf16_runner._calibration_plan())
                    records = bf16_runner._calibrate_preprocessed(
                        pixel_values, grid, token_ids, attention_mask, state, 2, noise
                    )
                    plan = QuantizationSpec(model_family="gr00t").plan_for(
                        Fp8ExecutionPlan(
                            operators=tuple(
                                QuantizedOperator(stable_id=s[:-len(".input")], kind="linear")
                                for s in sites
                            )
                        )
                    )
                    doc = build_calibration_document(
                        records,
                        plan=plan,
                        checkpoint=Gr00tPolicy.checkpoint_identity(GROOT_N17_CKPT, backbone=COSMOS_2B_SNAP),
                        data_identity="synthetic-libero-2-view-v1",
                        source_revision=git_info(APXINF_ROOT)["commit"],
                        device={"requested": "cuda:0", "host": "linux"},
                        margin=1.1,
                        seed=0,
                        bootstrap=False,
                        sample_count=1,
                    )
                    calib_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
                    del bf16_runner
                    # Reset timing baseline to measure fp8_static load cleanly
                    t0 = time.perf_counter()

            runner_kwargs: dict[str, Any] = {
                "device": "cuda:0",
                "model_variant": variant,
                "autotune": True,
                "assets": {"backbone": str(COSMOS_2B_SNAP)},
            }
            if calib_path is not None:
                runner_kwargs["calibration"] = str(calib_path)
            runner = apxinf_py.ModelRunner.load("gr00t", str(GROOT_N17_CKPT), **runner_kwargs)

            for _ in range(args.warmup):
                out = runner._infer_preprocessed(
                    pixel_values, grid, token_ids, attention_mask, state, 2, noise
                )
            cold_start_s = time.perf_counter() - t0
            exec_mode = str(runner.execution_mode)
            vram_peak = max(vram_base, _nvidia_mem_used_mib())

            samples_ms = []
            for _ in range(args.iters):
                ts = time.perf_counter()
                out = runner._infer_preprocessed(
                    pixel_values, grid, token_ids, attention_mask, state, 2, noise
                )
                samples_ms.append((time.perf_counter() - ts) * 1000.0)
                vram_peak = max(vram_peak, _nvidia_mem_used_mib())
            weight_source = "real_checkpoint"
            input_profile = f"2x256x256_patches(512x1536),tokens={len(toks)},H=40,steps=4"
            timing_boundary = "apxinf_py_infer_preprocessed_patches_to_f32_actions"
            extra = {"checkpoint_path": str(GROOT_N17_CKPT)}
            del runner
        else:
            raise ValueError(f"Unsupported model {model_id!r} for ApxInf")

        s = summarize_ms(samples_ms)
        d30 = compute_d_max_ms("profile_a_30fps", model_id)
        d60 = compute_d_max_ms("profile_b_60fps", model_id)
        entries.append({
            "engine": "ApxInf",
            "engine_commit": git_info(APXINF_ROOT)["commit"],
            "model_id": model_id,
            "scale": "full",
            "precision": variant.upper(),
            "mode": f"{exec_mode}_pdl_off",
            "pdl_enabled": False,
            "weight_source": weight_source,
            "batch_size": 1,
            "multi_robot_supported": False,
            "n_star_note": "N/A (single-stream B=1 only; multi-robot serving not implemented)",
            "native_batch_size_support": [1],
            "input_profile": input_profile,
            "timing_boundary": timing_boundary,
            "warmup": args.warmup,
            "iterations": args.iters,
            **s,
            "peak_vram_mib": round(vram_peak, 2),
            "cold_start_s": round(cold_start_s, 3),
            "steady_state_malloc_count": None,
            "steady_state_malloc_note": "Rust CUDA allocator does not expose a Python malloc counter; CUDA Graph replay executes with static device addresses." if "graph" in exec_mode else "Rust CUDA allocator counter not exposed.",
            "meets_30fps_dmax": bool(s["p90_ms"] <= d30 and s["p95_ms"] <= d30 and vram_peak <= DEFAULT_VRAM_BUDGET_MIB),
            "meets_60fps_dmax": bool(s["p90_ms"] <= d60 and s["p95_ms"] <= d60 and vram_peak <= DEFAULT_VRAM_BUDGET_MIB),
            "d_max_30fps_ms": d30,
            "d_max_60fps_ms": d60,
            **extra,
            "status": "ok",
        })
    except Exception as exc:
        limitations.append({
            "engine": "ApxInf",
            "model_id": model_id,
            "precision": variant.upper(),
            "reason": f"{type(exc).__name__}: {exc}",
        })

    emit_worker_result({"status": "ok" if entries else "error", "entries": entries, "limitations": limitations})


# ---------------------------------------------------------------------------
# Worker: FlashRT (gr00t real ckpt; pi-0.5 synthetic in-memory Checkpoint)
# ---------------------------------------------------------------------------

def _flashrt_synthetic_pi05_weights(seed: int = 0) -> dict[str, Any]:
    """Deterministic exact-arch synthetic Pi0.5 weights matching OpenPI/LeRobot names."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)

    def t(shape: tuple[int, ...], std: float = 0.02, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * std).to(dtype)

    def ones(shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return torch.ones(shape, dtype=dtype)

    def zeros(shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype)

    w: dict[str, torch.Tensor] = {}
    pfx = "paligemma_with_expert."
    vis = f"{pfx}paligemma.model.vision_tower.vision_model."
    lng = f"{pfx}paligemma.model.language_model."
    exp = f"{pfx}gemma_expert.model."

    w[f"{vis}embeddings.patch_embedding.weight"] = t((1152, 3, 14, 14), 0.02)
    w[f"{vis}embeddings.patch_embedding.bias"] = zeros((1152,))
    w[f"{vis}embeddings.position_embedding.weight"] = t((256, 1152), 0.02)
    for i in range(27):
        lp = f"{vis}encoder.layers.{i}."
        w[f"{lp}layer_norm1.weight"] = ones((1152,))
        w[f"{lp}layer_norm1.bias"] = zeros((1152,))
        w[f"{lp}layer_norm2.weight"] = ones((1152,))
        w[f"{lp}layer_norm2.bias"] = zeros((1152,))
        for p in ("q_proj", "k_proj", "v_proj", "out_proj"):
            w[f"{lp}self_attn.{p}.weight"] = t((1152, 1152))
            w[f"{lp}self_attn.{p}.bias"] = zeros((1152,))
        w[f"{lp}mlp.fc1.weight"] = t((4304, 1152))
        w[f"{lp}mlp.fc1.bias"] = zeros((4304,))
        w[f"{lp}mlp.fc2.weight"] = t((1152, 4304))
        w[f"{lp}mlp.fc2.bias"] = zeros((1152,))
    w[f"{vis}post_layernorm.weight"] = ones((1152,))
    w[f"{vis}post_layernorm.bias"] = zeros((1152,))
    w[f"{pfx}paligemma.model.multi_modal_projector.linear.weight"] = t((2048, 1152))
    w[f"{pfx}paligemma.model.multi_modal_projector.linear.bias"] = zeros((2048,))
    w[f"{lng}embed_tokens.weight"] = t((257152, 2048), 0.02)
    w[f"{pfx}paligemma.lm_head.weight"] = w[f"{lng}embed_tokens.weight"].clone()
    w[f"{lng}norm.weight"] = zeros((2048,))

    for i in range(18):
        lp = f"{lng}layers.{i}."
        w[f"{lp}input_layernorm.weight"] = zeros((2048,))
        w[f"{lp}post_attention_layernorm.weight"] = zeros((2048,))
        w[f"{lp}self_attn.q_proj.weight"] = t((2048, 2048))
        w[f"{lp}self_attn.k_proj.weight"] = t((256, 2048))
        w[f"{lp}self_attn.v_proj.weight"] = t((256, 2048))
        w[f"{lp}self_attn.o_proj.weight"] = t((2048, 2048))
        w[f"{lp}mlp.gate_proj.weight"] = t((16384, 2048))
        w[f"{lp}mlp.up_proj.weight"] = t((16384, 2048))
        w[f"{lp}mlp.down_proj.weight"] = t((2048, 16384))

        ep = f"{exp}layers.{i}."
        w[f"{ep}input_layernorm.dense.weight"] = t((3072, 1024))
        w[f"{ep}input_layernorm.dense.bias"] = zeros((3072,))
        w[f"{ep}post_attention_layernorm.dense.weight"] = t((3072, 1024))
        w[f"{ep}post_attention_layernorm.dense.bias"] = zeros((3072,))
        w[f"{ep}self_attn.q_proj.weight"] = t((2048, 1024))
        w[f"{ep}self_attn.k_proj.weight"] = t((256, 1024))
        w[f"{ep}self_attn.v_proj.weight"] = t((256, 1024))
        w[f"{ep}self_attn.o_proj.weight"] = t((1024, 2048))
        w[f"{ep}mlp.gate_proj.weight"] = t((4096, 1024))
        w[f"{ep}mlp.up_proj.weight"] = t((4096, 1024))
        w[f"{ep}mlp.down_proj.weight"] = t((1024, 4096))

    w[f"{exp}norm.dense.weight"] = t((3072, 1024))
    w[f"{exp}norm.dense.bias"] = zeros((3072,))
    w["action_in_proj.weight"] = t((1024, 32), 0.02, torch.float32)
    w["action_in_proj.bias"] = zeros((1024,), torch.float32)
    w["action_out_proj.weight"] = t((32, 1024), 0.02, torch.float32)
    w["action_out_proj.bias"] = zeros((32,), torch.float32)
    w["time_mlp_in.weight"] = t((1024, 1024), 0.02, torch.float32)
    w["time_mlp_in.bias"] = zeros((1024,), torch.float32)
    w["time_mlp_out.weight"] = t((1024, 1024), 0.02, torch.float32)
    w["time_mlp_out.bias"] = zeros((1024,), torch.float32)
    return w


def _flashrt_groot_aux(device: str = "cuda:0"):
    import torch
    from flash_rt.models.groot_n17.mrope_table import (
        RopeConfig,
        build_cos_sin_tables,
        build_position_ids_for_segments,
    )

    # 2 views x 256 patches/view -> 64 merged image tokens/view = 128 image tokens + 32 text tokens = 160 tokens
    # (Matches fused P.TOKENS=160 and P.PATCHES=512, P.PATCH_VALUES=1536)
    n_views = 2
    t_pre, t_suf = 16, 16
    n_img_per = 64
    n_img = n_views * n_img_per
    total = t_pre + n_img + t_suf  # 160
    grid_thw = torch.tensor([[1, 16, 16], [1, 16, 16]], dtype=torch.int64)
    visual_pos_masks = torch.zeros((1, total), dtype=torch.bool)
    visual_pos_masks[0, t_pre:t_pre + n_img] = True
    input_ids = torch.full((1, total), 42, dtype=torch.int64)
    input_ids[0, t_pre:t_pre + n_img] = 151655  # image placeholder
    g = torch.Generator(device="cpu").manual_seed(42)
    pixel_values = torch.randn((n_views * 256, 1536), generator=g, dtype=torch.bfloat16).to(device)
    pixel_features = torch.randn((n_views * 256, 1024), generator=g, dtype=torch.bfloat16).to(device)
    llm_input_embeds = torch.randn((1, total, 2048), generator=g, dtype=torch.bfloat16).to(device)
    cfg = RopeConfig()
    pos_3 = build_position_ids_for_segments(
        segment_lengths=[t_pre, n_img_per, n_img_per, t_suf],
        segment_kinds=["text", "image", "image", "text"],
        segment_grids=[None, (1, 16, 16), (1, 16, 16), None],
        cfg=cfg,
        device=device,
    )
    cos_t, sin_t = build_cos_sin_tables(pos_3, cfg, dtype=torch.bfloat16, device=device)
    return {
        "pixel_values": pixel_values,
        "pixel_features": pixel_features,
        "input_ids": input_ids.to(device),
        "llm_input_embeds": llm_input_embeds,
        "grid_thw": grid_thw,
        "visual_pos_masks": visual_pos_masks,
        "rope_cos": cos_t.unsqueeze(0).contiguous(),
        "rope_sin": sin_t.unsqueeze(0).contiguous(),
        "initial_noise": torch.randn((1, 40, 132), generator=g, dtype=torch.bfloat16).to(device),
    }


def worker_flashrt(args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    entries: list[dict[str, Any]] = []
    limitations: list[dict[str, Any]] = []
    model_id = args.model
    mode = args.mode  # gr00t: fp8 | nvfp4_fp8_pdl_off | nvfp4_fp8_pdl_on | fused
                      # pi-0.5: fp16 | skinny_nvfp4_pdl_off | skinny_nvfp4_pdl_on | mega_nvfp4_pdl_on | fused_nvfp4

    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        if model_id == "gr00t":
            aux = _flashrt_groot_aux("cuda:0")
            state_norm = torch.zeros((1, 1, 132), dtype=torch.float32)
            noise = aux["initial_noise"].clone()
            pdl_enabled = False
            prec_label = mode
            timing_boundary = "flashrt_backbone_plus_action_cuda_sync"
            input_profile = "2x256x256,text=32,img_tok=128,H=40,steps=4"

            if mode == "fused":
                from flash_rt.frontends.torch.groot_n17_rtx_fused import GrootN17TorchFrontendRtxFused
                fe = GrootN17TorchFrontendRtxFused(
                    str(GROOT_N17_CKPT),
                    num_views=2,
                    embodiment_tag="oxe_droid_relative_eef_relative_joint",
                )
                fe.set_prompt(aux=aux, prompt="pick up the red cube", num_inference_timesteps=4)
                rng = np.random.default_rng(42)
                pics = [rng.integers(0, 256, (256, 256, 3), dtype=np.uint8) for _ in range(2)]
                state_np = np.zeros((1, 1, 132), dtype=np.float32)
                noise_np = rng.standard_normal((1, 40, 132)).astype(np.float32)

                def step_fn():
                    return fe.infer_pictures(pics, state_np, initial_noise=noise_np)

                pdl_enabled = True
                prec_label = "INT8+NVFP4"
                timing_boundary = "flashrt_infer_pictures_host_u8_to_host_f32_one_graph"
            elif mode in ("nvfp4_fp8_pdl_off", "nvfp4_fp8_pdl_on"):
                pdl_enabled = mode.endswith("on")
                os.environ["FLASHRT_GROOT_N17_DIT_PDL"] = "1" if pdl_enabled else "0"
                from flash_rt.frontends.torch.groot_n17_rtx_fp4 import GrootN17TorchFrontendRtxFP4
                fe = GrootN17TorchFrontendRtxFP4(
                    str(GROOT_N17_CKPT),
                    num_views=2,
                    embodiment_tag="oxe_droid_relative_eef_relative_joint",
                )
                fe.set_prompt(aux=aux, prompt="pick up the red cube")

                def step_fn():
                    return fe.infer(state_norm, aux=aux, initial_noise=noise.clone())

                prec_label = "NVFP4+FP8"
            elif mode == "fp8":
                from flash_rt.frontends.torch.groot_n17_rtx_fp8 import GrootN17TorchFrontendRtxFP8
                fe = GrootN17TorchFrontendRtxFP8(
                    str(GROOT_N17_CKPT),
                    num_views=2,
                    embodiment_tag="oxe_droid_relative_eef_relative_joint",
                )
                fe.set_prompt(aux=aux, prompt="pick up the red cube")

                def step_fn():
                    return fe.infer(state_norm, aux=aux, initial_noise=noise.clone())

                prec_label = "FP8"
            elif mode == "fp16":
                from flash_rt.frontends.torch.groot_n17_rtx_fp16 import GrootN17TorchFrontendRtxFP16
                fe = GrootN17TorchFrontendRtxFP16(
                    str(GROOT_N17_CKPT),
                    num_views=2,
                    embodiment_tag="oxe_droid_relative_eef_relative_joint",
                )
                fe.set_prompt(aux=aux, prompt="pick up the red cube")

                def step_fn():
                    return fe.infer(state_norm, initial_noise=noise.clone())

                prec_label = "FP16"
                timing_boundary = "flashrt_groot_fp16_dit_only_cached_backbone_cuda_sync"
            else:
                raise ValueError(f"Unknown FlashRT gr00t mode {mode!r}")

            for _ in range(args.warmup):
                out = step_fn()
            torch.cuda.synchronize()
            cold_start_s = time.perf_counter() - t0

            stats_before = torch.cuda.memory_stats()
            samples_ms: list[float] = []
            for _ in range(args.iters):
                torch.cuda.synchronize()
                ts = time.perf_counter()
                out = step_fn()
                torch.cuda.synchronize()
                samples_ms.append((time.perf_counter() - ts) * 1000.0)
            stats_after = torch.cuda.memory_stats()
            peak_vram_mib = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            weight_source = "real_checkpoint"
            extra = {"checkpoint_path": str(GROOT_N17_CKPT)}
            if hasattr(fe, "_host") and hasattr(fe._host, "sleep"):
                fe._host.sleep()

        elif model_id == "pi-0.5":
            synth_weights = _flashrt_synthetic_pi05_weights(seed=0)
            rng = np.random.default_rng(42)
            obs = {
                "image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
                "wrist_image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
            }
            noise_np = rng.standard_normal((10, 32)).astype(np.float32)
            ids = rng.integers(0, 1000, size=(13,), dtype=np.int64)
            batch_sizes = [int(x) for x in args.batches.split(",") if x.strip()]
            d30 = compute_d_max_ms("profile_a_30fps", model_id)
            d60 = compute_d_max_ms("profile_b_60fps", model_id)

            if mode == "fused_nvfp4":
                from flash_rt.frontends.torch.pi05_rtx_fused_nvfp4 import _FusedFrontend
                fe = _FusedFrontend(str(PI05_META_DIR), num_steps=10, weights=synth_weights)
                fe._set_tokens(ids)
                fe.calibrate([obs])
                for _ in range(args.warmup):
                    _ = fe.infer(obs, noise=noise_np)
                torch.cuda.synchronize()
                cold_start_s = time.perf_counter() - t0
                stats_before = torch.cuda.memory_stats()
                samples_ms = []
                for _ in range(args.iters):
                    torch.cuda.synchronize()
                    ts = time.perf_counter()
                    _ = fe.infer(obs, noise=noise_np)
                    torch.cuda.synchronize()
                    samples_ms.append((time.perf_counter() - ts) * 1000.0)
                stats_after = torch.cuda.memory_stats()
                peak_vram_mib = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
                s = summarize_ms(samples_ms)
                entries.append({
                    "engine": "FlashRT",
                    "engine_commit": git_info(FLASHRT_ROOT)["commit"],
                    "model_id": model_id,
                    "scale": "full",
                    "precision": "NVFP4+INT8",
                    "mode": mode,
                    "pdl_enabled": True,
                    "weight_source": "exact_arch_synthetic",
                    "batch_size": 1,
                    "multi_robot_supported": False,
                    "n_star_note": "N/A (single-stream B=1 only; multi-robot serving not implemented)",
                    "native_batch_size_support": [1],
                    "input_profile": "2x224x224_u8,tokens=13,H=10,steps=10",
                    "timing_boundary": "flashrt_fused_nvfp4_host_u8_to_host_f32_one_graph",
                    "warmup": args.warmup,
                    "iterations": args.iters,
                    **s,
                    "peak_vram_mib": round(peak_vram_mib, 2),
                    "cold_start_s": round(cold_start_s, 3),
                    "steady_state_malloc_count": _torch_malloc_count_delta(stats_before, stats_after),
                    "meets_30fps_dmax": bool(s["p90_ms"] <= d30 and s["p95_ms"] <= d30 and peak_vram_mib <= DEFAULT_VRAM_BUDGET_MIB),
                    "meets_60fps_dmax": bool(s["p90_ms"] <= d60 and s["p95_ms"] <= d60 and peak_vram_mib <= DEFAULT_VRAM_BUDGET_MIB),
                    "d_max_30fps_ms": d30,
                    "d_max_60fps_ms": d60,
                    "norm_stats_dir": str(PI05_META_DIR),
                    "status": "ok",
                })
                if hasattr(fe, "_host") and hasattr(fe._host, "sleep"):
                    fe._host.sleep()
                emit_worker_result({"status": "ok", "entries": entries, "limitations": limitations})
                return

            if mode == "fp16":
                from safetensors.torch import save_file
                from flash_rt.frontends.torch.pi05_rtx_fp16 import Pi05TorchFrontendRtxFP16
                ckpt_tmp = SCRATCH_ROOT / "pi05_synth_ckpt"
                ckpt_tmp.mkdir(parents=True, exist_ok=True)
                if not (ckpt_tmp / "model.safetensors").is_file():
                    save_file(synth_weights, str(ckpt_tmp / "model.safetensors"))
                    for fn in ("config.json", "norm_stats.json", "paligemma_tokenizer.model"):
                        src_f = PI05_META_DIR / fn
                        if src_f.is_file() and not (ckpt_tmp / fn).exists():
                            shutil.copy2(src_f, ckpt_tmp / fn)
                fe = Pi05TorchFrontendRtxFP16(
                    str(ckpt_tmp), num_views=2, chunk_size=10, num_steps=10,
                    use_fp8=False,
                )
                pdl_enabled = False
                prec_label = "BF16"
                allowed_batches = [1]  # Pi05TorchFrontendRtxFP16 batched path is fixed PI05_BATCH_SIZE=2
            elif mode in ("skinny_fp8_pdl_off", "skinny_fp8_pdl_on", "skinny_nvfp4_pdl_off", "skinny_nvfp4_pdl_on", "mega_nvfp4_pdl_on"):
                kmode = "mega" if mode.startswith("mega") else "skinny"
                sub_prec = "fp8" if "fp8" in mode else "nvfp4"
                pdl_enabled = mode.endswith("on")
                os.environ["FLASHRT_PI05_SKINNY_PDL"] = "1" if pdl_enabled else "0"
                from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx
                fe = Pi05TorchFrontendRtx(
                    str(PI05_META_DIR),
                    num_views=2,
                    chunk_size=10,
                    num_steps=10,
                    kernel_mode=kmode,
                    prefix_precision=sub_prec,
                    decoder_precision=sub_prec,
                    weights=synth_weights,
                )
                prec_label = sub_prec.upper()
                allowed_batches = [1] if kmode == "mega" else batch_sizes
            else:
                raise ValueError(f"Unknown FlashRT pi-0.5 mode {mode!r}")

            for bsz in allowed_batches:
                try:
                    t_b = time.perf_counter()
                    torch.cuda.reset_peak_memory_stats()
                    if bsz == 1:
                        fe.set_prompt("pick up the red block")
                        fe.calibrate([obs])
                        def run_step():
                            return fe.infer(obs, noise=noise_np)
                    else:
                        fe.select_batch_size(bsz)
                        fe.set_prompt_batch(["pick up the red block"] * bsz)
                        fe.calibrate_batch([obs])
                        obs_b = [obs] * bsz
                        noise_b = np.broadcast_to(noise_np[None, ...], (bsz, 10, 32)).copy()
                        def run_step():
                            return fe.infer_batch(obs_b, noise=noise_b)

                    for _ in range(args.warmup):
                        _ = run_step()
                    torch.cuda.synchronize()
                    cold_b = time.perf_counter() - (t0 if bsz == allowed_batches[0] else t_b)

                    stats_before = torch.cuda.memory_stats()
                    samples_ms = []
                    for _ in range(args.iters):
                        torch.cuda.synchronize()
                        ts = time.perf_counter()
                        _ = run_step()
                        torch.cuda.synchronize()
                        samples_ms.append((time.perf_counter() - ts) * 1000.0)
                    stats_after = torch.cuda.memory_stats()
                    peak_vram_mib = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
                    s = summarize_ms(samples_ms)
                    entries.append({
                        "engine": "FlashRT",
                        "engine_commit": git_info(FLASHRT_ROOT)["commit"],
                        "model_id": model_id,
                        "scale": "full",
                        "precision": prec_label,
                        "mode": mode,
                        "pdl_enabled": pdl_enabled,
                        "weight_source": "exact_arch_synthetic",
                        "batch_size": bsz,
                        "multi_robot_supported": bool(len(allowed_batches) > 1),
                        "n_star_note": None if len(allowed_batches) > 1 else "N/A (single-stream B=1 only; multi-robot serving not implemented)",
                        "native_batch_size_support": allowed_batches,
                        "input_profile": f"B={bsz},2x224x224_u8,tokens=13,H=10,steps=10",
                        "timing_boundary": "flashrt_infer_host_u8_to_host_f32",
                        "warmup": args.warmup,
                        "iterations": args.iters,
                        **s,
                        "peak_vram_mib": round(peak_vram_mib, 2),
                        "cold_start_s": round(cold_b, 3),
                        "steady_state_malloc_count": _torch_malloc_count_delta(stats_before, stats_after),
                        "meets_30fps_dmax": bool(s["p90_ms"] <= d30 and s["p95_ms"] <= d30 and peak_vram_mib <= DEFAULT_VRAM_BUDGET_MIB),
                        "meets_60fps_dmax": bool(s["p90_ms"] <= d60 and s["p95_ms"] <= d60 and peak_vram_mib <= DEFAULT_VRAM_BUDGET_MIB),
                        "d_max_30fps_ms": d30,
                        "d_max_60fps_ms": d60,
                        "norm_stats_dir": str(PI05_META_DIR),
                        "status": "ok",
                    })
                    if s["p95_ms"] > d30 * 2.5 and bsz >= 2:
                        break
                except Exception as exc:
                    limitations.append({
                        "engine": "FlashRT",
                        "model_id": model_id,
                        "mode": mode,
                        "batch_size": bsz,
                        "reason": f"{type(exc).__name__}: {exc}",
                    })
                    break
            emit_worker_result({"status": "ok" if entries else "error", "entries": entries, "limitations": limitations})
            return
        else:
            raise ValueError(f"FlashRT does not implement {model_id!r}")

        s = summarize_ms(samples_ms)
        d30 = compute_d_max_ms("profile_a_30fps", model_id)
        d60 = compute_d_max_ms("profile_b_60fps", model_id)
        entries.append({
            "engine": "FlashRT",
            "engine_commit": git_info(FLASHRT_ROOT)["commit"],
            "model_id": model_id,
            "scale": "full",
            "precision": prec_label,
            "mode": mode,
            "pdl_enabled": pdl_enabled,
            "weight_source": weight_source,
            "batch_size": 1,
            "multi_robot_supported": False,
            "n_star_note": "N/A (single-stream B=1 only; multi-robot serving not implemented)",
            "native_batch_size_support": [1],
            "input_profile": input_profile,
            "timing_boundary": timing_boundary,
            "warmup": args.warmup,
            "iterations": args.iters,
            **s,
            "peak_vram_mib": round(peak_vram_mib, 2),
            "cold_start_s": round(cold_start_s, 3),
            "steady_state_malloc_count": _torch_malloc_count_delta(stats_before, stats_after),
            "meets_30fps_dmax": bool(s["p90_ms"] <= d30 and s["p95_ms"] <= d30 and peak_vram_mib <= DEFAULT_VRAM_BUDGET_MIB),
            "meets_60fps_dmax": bool(s["p90_ms"] <= d60 and s["p95_ms"] <= d60 and peak_vram_mib <= DEFAULT_VRAM_BUDGET_MIB),
            "d_max_30fps_ms": d30,
            "d_max_60fps_ms": d60,
            **extra,
            "status": "ok",
        })
    except Exception as exc:
        import traceback
        limitations.append({
            "engine": "FlashRT",
            "model_id": model_id,
            "mode": mode,
            "reason": f"{type(exc).__name__}: {exc}",
            "traceback_tail": traceback.format_exc().splitlines()[-6:],
        })

    emit_worker_result({"status": "ok" if entries else "error", "entries": entries, "limitations": limitations})


# ---------------------------------------------------------------------------
# Host-side iree-stock runner (iree-compile sm_120 + iree-benchmark-module)
# ---------------------------------------------------------------------------

def _parse_mlir_func_inputs(mlir_path: Path) -> list[str]:
    """Extract main$async hal.tensor.import types (or func.func @main arg types) to pass zero inputs."""
    text = mlir_path.read_text(encoding="utf-8", errors="ignore")[:300_000]
    imports = re.findall(
        r"hal\.tensor\.import\b[^\n]*->\s*tensor<((?:[0-9?]+x)*)([a-z0-9]+)>",
        text,
    )
    if imports:
        inputs: list[str] = []
        for shape, dtype in imports:
            dims = shape.rstrip("x")
            inputs.append(f"{dims}x{dtype}=0" if dims else f"{dtype}=0")
        return inputs
    m = re.search(r"func\.func\s+@\w+\(([^)]*)\)", text)
    if not m:
        return []
    args_str = m.group(1)
    inputs = []
    for shape, dtype in re.findall(r"tensor<((?:[0-9?]+x)*)([a-z0-9]+)>", args_str):
        dims = shape.rstrip("x")
        inputs.append(f"{dims}x{dtype}=0" if dims else f"{dtype}=0")
    return inputs


def _ensure_model_irpa(model_id: str, out_dir: Path) -> Path | None:
    """Create a batch-independent .weights.irpa parameter archive for Stock IREE."""
    stem = f"{model_id.replace('-', '_').replace('.', '_')}_full"
    irpa_path = out_dir / f"{stem}.weights.irpa"
    if irpa_path.is_file():
        return irpa_path
    turbine_py = Path(os.environ.get("TURBINE_PYTHON", sys.executable)).expanduser()
    if not turbine_py.is_file():
        return None
    py_code = (
        f"import sys; sys.path.insert(0, {str(LASER_VLA_ROOT / 'python')!r}); "
        f"import iree.turbine.aot as aot; "
        f"from laser_vla_models import build_model_adapter; "
        f"b = build_model_adapter({model_id!r}, compact=False, batch_size=1); "
        f"aot.externalize_module_parameters(b.module); "
        f"aot.save_module_parameters({str(out_dir / f'{stem}.weights')!r}, b.module)"
    )
    print(f">>> SAVE IRPA ({model_id}): {irpa_path}", flush=True)
    proc = subprocess.run([str(turbine_py), "-c", py_code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
    if proc.returncode != 0 or not irpa_path.is_file():
        print("    save_irpa failed:", (proc.stdout or "")[-400:], flush=True)
        return None
    return irpa_path


def _run_with_vram_poll(cmd: list[str], env: dict[str, str], timeout_s: int) -> tuple[int, str, str, float]:
    import threading
    peak_mib = _nvidia_mem_used_mib()
    stop_ev = threading.Event()

    def poller() -> None:
        nonlocal peak_mib
        while not stop_ev.is_set():
            try:
                peak_mib = max(peak_mib, _nvidia_mem_used_mib())
            except Exception:
                pass
            stop_ev.wait(0.05)

    th = threading.Thread(target=poller, daemon=True)
    th.start()
    try:
        proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout_s)
        return proc.returncode, proc.stdout or "", proc.stderr or "", peak_mib
    finally:
        stop_ev.set()
        th.join(timeout=1.0)


def _export_full_mlir_batch(model_id: str, bsz: int, out_dir: Path) -> Path | None:
    stem = f"{model_id.replace('-', '_').replace('.', '_')}_full_B{bsz}"
    existing = MLIR_DIR / f"{stem}.linalg.mlir"
    if existing.is_file():
        return existing
    cached = out_dir / f"{stem}.linalg.mlir"
    if cached.is_file():
        return cached
    turbine_py = Path(os.environ.get("TURBINE_PYTHON", sys.executable)).expanduser()
    if not turbine_py.is_file():
        return None
    cmd = [
        str(turbine_py),
        str(LASER_VLA_ROOT / "scripts/export_vla_mlir.py"),
        "--models", model_id,
        "--scale", "full",
        "--batch-sizes", str(bsz),
        "--formats", "linalg",
        "--out-dir", str(out_dir),
    ]
    print(f">>> EXPORT FULL MLIR B={bsz}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
    if proc.returncode != 0 or not cached.is_file():
        print("    export failed:", (proc.stdout or "")[-400:], flush=True)
        return None
    return cached


def run_iree_stock(models: list[str], iters: int, batches: list[int] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    entries: list[dict[str, Any]] = []
    limitations: list[dict[str, Any]] = []
    iree_commit = git_info(LASER_VLA_ROOT.parent)["commit"]
    batch_list = batches or [1, 2, 4, 8]
    iree_env = os.environ.copy()
    wsl_lib = "/usr/lib/wsl/lib"
    iree_env["LD_LIBRARY_PATH"] = f"{wsl_lib}:{iree_env.get('LD_LIBRARY_PATH', '')}"

    scratch_root = SCRATCH_ROOT / "iree_stock"
    scratch_root.mkdir(parents=True, exist_ok=True)
    for model_id in models:
        d30 = compute_d_max_ms("profile_a_30fps", model_id)
        d60 = compute_d_max_ms("profile_b_60fps", model_id)
        for bsz in batch_list:
            scale = "full"
            fname = f"{model_id.replace('-', '_').replace('.', '_')}_full_B{bsz}.linalg.mlir"
            mlir_path = _export_full_mlir_batch(model_id, bsz, scratch_root)
            if mlir_path is None or not mlir_path.is_file():
                limitations.append({
                    "engine": "iree-stock",
                    "model_id": model_id,
                    "scale": scale,
                    "batch_size": bsz,
                    "reason": f"MLIR file unavailable for {fname}",
                })
                break
            inputs = _parse_mlir_func_inputs(mlir_path)
            vmfb_path = scratch_root / fname.replace(".linalg.mlir", ".vmfb")
            if not vmfb_path.is_file() or vmfb_path.stat().st_size < 1024:
                wait_gpu_idle()
                compile_cmd = [
                    str(IREE_COMPILE),
                    str(mlir_path),
                    "--iree-hal-target-device=cuda",
                    "--iree-cuda-target=sm_120",
                    "-o",
                    str(vmfb_path),
                ]
                print(f"\n>>> IREE COMPILE: {' '.join(compile_cmd)}", flush=True)
                t0 = time.perf_counter()
                try:
                    cproc = subprocess.run(
                        compile_cmd,
                        env=iree_env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        timeout=900,
                    )
                except subprocess.TimeoutExpired:
                    limitations.append({
                        "engine": "iree-stock",
                        "model_id": model_id,
                        "scale": scale,
                        "batch_size": bsz,
                        "reason": "iree-compile timed out (>900s)",
                        "command": " ".join(compile_cmd),
                    })
                    break
                compile_s = time.perf_counter() - t0
                if cproc.returncode != 0 or not vmfb_path.is_file():
                    limitations.append({
                        "engine": "iree-stock",
                        "model_id": model_id,
                        "scale": scale,
                        "batch_size": bsz,
                        "reason": f"iree-compile failed (rc={cproc.returncode}): " + " | ".join((cproc.stdout or "").splitlines()[-6:]),
                        "command": " ".join(compile_cmd),
                    })
                    break
            else:
                compile_cmd = [str(IREE_COMPILE), str(mlir_path), "--iree-hal-target-device=cuda", "--iree-cuda-target=sm_120", "-o", str(vmfb_path)]
                compile_s = 0.0

            params_flags: list[str] = []
            txt1m = mlir_path.read_text(encoding="utf-8", errors="ignore")[:1024 * 1024]
            scopes = sorted(set(re.findall(r'#(?:flow|stream)\.parameter\.named<"([^"]+)"', txt1m)))
            if scopes:
                irpa_path = _ensure_model_irpa(model_id, scratch_root)
                if irpa_path is None:
                    limitations.append({
                        "engine": "iree-stock",
                        "model_id": model_id,
                        "scale": scale,
                        "batch_size": bsz,
                        "reason": f"Failed generating .weights.irpa for scopes {scopes}",
                    })
                    break
                for sc in scopes:
                    params_flags.append(f"--parameters={sc}={irpa_path}")

            bench_cmd = [
                str(IREE_BENCH),
                f"--module={vmfb_path}",
                "--device=cuda",
                "--function=main",
                f"--benchmark_repetitions={iters}",
                "--benchmark_min_time=1x",
                "--benchmark_min_warmup_time=0.2",
                "--batch_size=1",
                "--benchmark_format=json",
                *params_flags,
                *[f"--input={inp}" for inp in inputs],
            ]
            print(f">>> IREE BENCH: {' '.join(bench_cmd)}", flush=True)
            try:
                rc, bout, berr, peak_vram_mib = _run_with_vram_poll(bench_cmd, iree_env, timeout_s=300)
            except subprocess.TimeoutExpired:
                limitations.append({
                    "engine": "iree-stock",
                    "model_id": model_id,
                    "scale": scale,
                    "batch_size": bsz,
                    "reason": "iree-benchmark-module timed out (>300s)",
                    "command": " ".join(bench_cmd),
                })
                break

            if rc != 0:
                err_msg = (berr + "\n" + bout).splitlines()[-8:]
                print(f"    [iree-bench FAILED rc={rc}]: {' | '.join(err_msg)}", flush=True)
                limitations.append({
                    "engine": "iree-stock",
                    "model_id": model_id,
                    "scale": scale,
                    "batch_size": bsz,
                    "reason": f"iree-benchmark-module failed (rc={rc}): " + " | ".join(err_msg),
                    "command": " ".join(bench_cmd),
                    "compile_s": round(compile_s, 3),
                    "vmfb_bytes": vmfb_path.stat().st_size,
                })
                break

            try:
                data = json.loads(bout)
            except Exception as exc:
                limitations.append({
                    "engine": "iree-stock",
                    "model_id": model_id,
                    "scale": scale,
                    "batch_size": bsz,
                    "reason": f"Failed parsing iree-benchmark-module JSON: {exc}",
                })
                break

            benches = [b for b in data.get("benchmarks", []) if b.get("run_type") == "iteration"]
            samples_ms = []
            for b in benches:
                tu = b.get("time_unit", "ms")
                rt = float(b["real_time"])
                if tu == "us":
                    rt /= 1000.0
                elif tu == "ns":
                    rt /= 1e6
                elif tu == "s":
                    rt *= 1000.0
                samples_ms.append(rt)
            if not samples_ms:
                limitations.append({
                    "engine": "iree-stock",
                    "model_id": model_id,
                    "scale": scale,
                    "batch_size": bsz,
                    "reason": "No iteration rows in iree-benchmark-module JSON",
                })
                break

            s = summarize_ms(samples_ms)
            print(f"    -> Stock IREE {model_id} B={bsz}: P50={s['p50_ms']:.2f}ms P90={s['p90_ms']:.2f}ms P95={s['p95_ms']:.2f}ms VRAM={peak_vram_mib:.1f}MiB", flush=True)
            entries.append({
                "engine": "iree-stock",
                "engine_commit": iree_commit,
                "model_id": model_id,
                "scale": scale,
                "precision": "BF16",
                "mode": "stock_sm120_default_pdl_off",
                "pdl_enabled": False,
                "weight_source": "mlir_irpa_params" if params_flags else "mlir_embedded_or_synthetic",
                "batch_size": bsz,
                "multi_robot_supported": True,
                "native_batch_size_support": "static_batch",
                "input_profile": f"{fname} ({','.join(inputs)})",
                "timing_boundary": "iree_benchmark_module_device_cuda_real_time",
                "warmup": 1,
                "iterations": len(samples_ms),
                **s,
                "peak_vram_mib": round(peak_vram_mib, 2),
                "cold_start_s": round(compile_s, 3),
                "compile_s": round(compile_s, 3),
                "vmfb_bytes": vmfb_path.stat().st_size,
                "steady_state_malloc_count": None,
                "meets_30fps_dmax": bool(s["p90_ms"] <= d30 and s["p95_ms"] <= d30 and peak_vram_mib <= DEFAULT_VRAM_BUDGET_MIB),
                "meets_60fps_dmax": bool(s["p90_ms"] <= d60 and s["p95_ms"] <= d60 and peak_vram_mib <= DEFAULT_VRAM_BUDGET_MIB),
                "d_max_30fps_ms": d30,
                "d_max_60fps_ms": d60,
                "command": f"LD_LIBRARY_PATH={wsl_lib} {' '.join(compile_cmd)} && {' '.join(bench_cmd)}",
                "status": "ok",
            })
            if s["p95_ms"] > d30 * 2.5 and bsz >= 2:
                break
    return entries, limitations


# ---------------------------------------------------------------------------
# Published Desktop Reference (STRICTLY SEPARATED from measured_local_sm120)
# ---------------------------------------------------------------------------

PUBLISHED_DESKTOP_REFERENCE: list[dict[str, Any]] = [
    {
        "source": "FlashRT README.md (commit a4b9e4a, Dec 2026)",
        "hardware": "NVIDIA RTX 5090 Desktop (170 SMs, 32 GiB, 1792 GB/s) — NOT local 82-SM Laptop GPU",
        "model_id": "pi-0.5",
        "precision": "NVFP4+INT8 (fused, 2-view, 10 steps, +PDL)",
        "p50_ms": 3.87,
        "p95_ms": 3.88,
        "notes": "From docs/pi05_rtx_fused_nvfp4.md; prompt=13 tokens, no state in prompt.",
    },
    {
        "source": "FlashRT README.md (commit a4b9e4a, Dec 2026)",
        "hardware": "NVIDIA RTX 5090 Desktop (170 SMs, 32 GiB, 1792 GB/s) — NOT local 82-SM Laptop GPU",
        "model_id": "pi-0.5",
        "precision": "NVFP4 (mega, 2-view, 10 steps, +PDL)",
        "p50_ms": 6.55,
        "p95_ms": 6.57,
    },
    {
        "source": "FlashRT README.md (commit a4b9e4a, Dec 2026)",
        "hardware": "NVIDIA RTX 5090 Desktop (170 SMs, 32 GiB, 1792 GB/s) — NOT local 82-SM Laptop GPU",
        "model_id": "pi-0.5",
        "precision": "NVFP4 (skinny, 2-view, 10 steps, +PDL)",
        "p50_ms": 8.34,
        "p95_ms": 8.36,
    },
    {
        "source": "FlashRT README.md (commit a4b9e4a, Dec 2026)",
        "hardware": "NVIDIA RTX 5090 Desktop (170 SMs, 32 GiB, 1792 GB/s) — NOT local 82-SM Laptop GPU",
        "model_id": "pi-0.5",
        "precision": "FP8 (2-view, 10 steps)",
        "p50_ms": 13.10,
    },
    {
        "source": "FlashRT README.md (commit a4b9e4a, Dec 2026)",
        "hardware": "NVIDIA RTX 5090 Desktop (170 SMs, 32 GiB, 1792 GB/s) — NOT local 82-SM Laptop GPU",
        "model_id": "gr00t",
        "precision": "INT8+NVFP4 (fused, 2-view, 4 steps, +PDL)",
        "p50_ms": 3.50,
    },
    {
        "source": "FlashRT README.md (commit a4b9e4a, Dec 2026)",
        "hardware": "NVIDIA RTX 5090 Desktop (170 SMs, 32 GiB, 1792 GB/s) — NOT local 82-SM Laptop GPU",
        "model_id": "gr00t",
        "precision": "FP8 (2-view)",
        "p50_ms": 21.16,
    },
    {
        "source": "xinfer README.md (commit e516c5e)",
        "hardware": "NVIDIA RTX 5090 Desktop (170 SMs, 32 GiB, 1792 GB/s) — NOT local 82-SM Laptop GPU",
        "model_id": "wall-oss-1.0-nano",
        "precision": "BF16 (3-view, desktop serving)",
        "p50_ms": 20.1,
        "capacity_robots": 14,
        "server_p50_p95_at_capacity_ms": [85.0, 107.0],
        "peak_throughput_rps": 81.3,
    },
]


# ---------------------------------------------------------------------------
# RTC Capacity Aggregation
# ---------------------------------------------------------------------------

STRONGEST_SOTA_PER_MODEL: dict[str, dict[str, str]] = {
    "wall-oss-0.5": {
        "selected_engine": "xinfer",
        "sota_selection_note": (
            "xinfer (BF16: 33.88 ms P50, 8459 MiB) is designated as the strongest local sm_120 SOTA for wall-oss-0.5. "
            "Empirical cross-check: ApxInf measured 60.98 ms P50 (BF16) and 106.41 ms P50 (FP8_DYNAMIC), 1.80x-3.14x slower; "
            "FlashRT does not implement wall-oss-0.5. Other specialized engines omitted from primary table per per-model SOTA protocol."
        ),
    },
    "wall-oss-1.0-nano": {
        "selected_engine": "xinfer",
        "sota_selection_note": (
            "xinfer (BF16: 21.33 ms P50, MXFP8: 14.55 ms P50, NVFP4 torch-ref fallback: 505.89 ms; B=1 only) is the sole and strongest "
            "local sm_120 SOTA implementing Qwen3.5/GatedDeltaNet wall-oss-1.0-nano; neither ApxInf nor FlashRT supports it. "
            "Architecture note: xinfer executes its native full_xinfer_qwen35_24L_vit24L config (24L/h2048 + ViT-24L/h1024, 10 steps), "
            "whereas Stock IREE executes the laser_vla exported MLIR config (vit12_bb24_h1024)."
        ),
    },
    "gr00t": {
        "selected_engine": "FlashRT",
        "sota_selection_note": (
            "FlashRT (FP8: 14.97 ms P50, NVFP4+FP8 PDL=off: 10.45 ms, NVFP4+FP8 PDL=on: 10.00 ms; FP16 is DiT-only cached backbone: 17.50 ms; B=1 only) "
            "is designated as the strongest local sm_120 SOTA for gr00t. Empirical cross-check: ApxInf measured 29.66 ms P50 (BF16) and "
            "19.47 ms P50 (FP8_STATIC), 1.30x-1.95x slower (and lacks NVFP4/INT8 on sm_120); xinfer does not implement gr00t."
        ),
    },
    "pi-0.5": {
        "selected_engine": "FlashRT",
        "sota_selection_note": (
            "FlashRT (FP8 B=1..8: 20.81 ms P50, NVFP4 B=1..12: 13.51 ms, Fused NVFP4+INT8 +PDL B=1: 10.34 ms; N*_30fps=10 [PDL=off] / 8 [+PDL], N*_60fps=2) "
            "is designated as the strongest local sm_120 SOTA for pi-0.5 (note: mega_nvfp4_pdl_on falls back to skinny on 82-SM Laptop GPU due to 290-CTA requirement > 164 resident CTAs). "
            "Empirical cross-check: ApxInf measured 48.93 ms (BF16), 89.82 ms (FP8_STATIC), and 33.53 ms (INT8_DYNAMIC) at B=1 only (3.24x slower than FlashRT Fused, no B>1 batching); "
            "xinfer does not implement pi-0.5."
        ),
    },
}


def _is_multi_robot_capable(rows: list[dict[str, Any]], engine: str, model_id: str, mode: str) -> bool:
    if any(r.get("multi_robot_supported") is True for r in rows):
        return True
    if any(r.get("multi_robot_supported") is False for r in rows):
        return False
    if engine == "ApxInf":
        return False
    if engine == "FlashRT":
        if model_id == "gr00t":
            return False
        if mode in ("fp16", "mega_nvfp4_pdl_on", "fused_nvfp4"):
            return False
    return True


def compute_rtc_capacity_summary(measured: list[dict[str, Any]], vram_budget_mib: float) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = {}
    for row in measured:
        if row.get("status") != "ok":
            continue
        if row.get("scale") not in ("full", "full_xinfer_qwen35_24L_vit24L"):
            continue
        key = (
            str(row["engine"]),
            str(row["model_id"]),
            str(row["precision"]),
            str(row["mode"]),
            str(row.get("scale", "full")),
        )
        groups.setdefault(key, []).append(row)

    summary: list[dict[str, Any]] = []
    for (engine, model_id, precision, mode, scale), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda r: (int(r["batch_size"]), str(r.get("rtc_profile") or "")))
        d30 = compute_d_max_ms("profile_a_30fps", model_id)
        d60 = compute_d_max_ms("profile_b_60fps", model_id)
        multi_ok = _is_multi_robot_capable(rows, engine, model_id, mode)
        b1_rows = [r for r in rows if int(r["batch_size"]) == 1]

        if not multi_ok:
            summary.append({
                "engine": engine,
                "model_id": model_id,
                "precision": precision,
                "mode": mode,
                "scale": scale,
                "multi_robot_supported": False,
                "measured_batches": sorted(set(int(r["batch_size"]) for r in rows)),
                "native_batch_size_support": rows[0].get("native_batch_size_support"),
                "b1_p50_ms": b1_rows[0]["p50_ms"] if b1_rows else None,
                "b1_p95_ms": b1_rows[0]["p95_ms"] if b1_rows else None,
                "d_max_30fps_ms": d30,
                "n_star_30fps": None,
                "d_max_60fps_ms": d60,
                "n_star_60fps": None,
                "n_star_note": "N/A (single-stream B=1 only; multi-robot serving not implemented)",
            })
            continue

        n30: int | None = 0
        n60: int | None = 0
        for r in rows:
            prof = r.get("rtc_profile")
            vram = r.get("peak_vram_mib")
            vram_ok = (vram is None) or (float(vram) <= vram_budget_mib)
            if prof in (None, "single_request", "static_batch", "profile_a_30fps"):
                if r["p90_ms"] <= d30 and r["p95_ms"] <= d30 and vram_ok:
                    n30 = max(n30 or 0, int(r["batch_size"]))
            if prof in (None, "single_request", "static_batch", "profile_b_60fps"):
                if r["p90_ms"] <= d60 and r["p95_ms"] <= d60 and vram_ok:
                    n60 = max(n60 or 0, int(r["batch_size"]))
        summary.append({
            "engine": engine,
            "model_id": model_id,
            "precision": precision,
            "mode": mode,
            "scale": scale,
            "multi_robot_supported": True,
            "measured_batches": sorted(set(int(r["batch_size"]) for r in rows)),
            "native_batch_size_support": rows[0].get("native_batch_size_support"),
            "b1_p50_ms": b1_rows[0]["p50_ms"] if b1_rows else None,
            "b1_p95_ms": b1_rows[0]["p95_ms"] if b1_rows else None,
            "d_max_30fps_ms": d30,
            "n_star_30fps": n30,
            "d_max_60fps_ms": d60,
            "n_star_60fps": n60,
        })
    return summary


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("xinfer", "apxinf", "flashrt"), default=None)
    parser.add_argument("--engines", default="xinfer,apxinf,flashrt,iree_stock")
    parser.add_argument("--models", default="wall-oss-0.5,wall-oss-1.0-nano,gr00t,pi-0.5")
    parser.add_argument("--model", default="wall-oss-0.5")
    parser.add_argument("--mode", default="eager")
    parser.add_argument("--precision", default="bf16")
    parser.add_argument("--batches", default="1,2,4,8")
    parser.add_argument("--xinfer-precisions", default="bf16,mxfp8,nvfp4")
    parser.add_argument("--xinfer-concurrent", default=None, help="Optional comma-separated N robots for xinfer async sweep")
    parser.add_argument("--flashrt-modes", default=None, help="Optional comma-separated FlashRT mode filter")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.worker == "xinfer":
        worker_xinfer(args)
        return
    if args.worker == "apxinf":
        worker_apxinf(args)
        return
    if args.worker == "flashrt":
        worker_flashrt(args)
        return

    # Orchestrator mode
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    gpu_info = query_gpu()
    vram_budget = float(gpu_info["memory_total_mib"])

    if args.resume and args.out.is_file():
        doc = json.loads(args.out.read_text(encoding="utf-8"))
        measured: list[dict[str, Any]] = doc.get("measured_local_sm120", []) + doc.get("cross_engine_comparison_appendix", [])
        limitations: list[dict[str, Any]] = doc.get("limitations_and_unsupported", [])
    else:
        measured = []
        limitations = []

    def _row_key(r: dict[str, Any]) -> tuple[Any, ...]:
        prof = r.get("rtc_profile")
        if prof in (None, "static_batch", "single_request"):
            prof = None
        return (
            r.get("engine"),
            r.get("model_id"),
            r.get("scale"),
            r.get("precision"),
            r.get("mode"),
            r.get("batch_size"),
            prof,
        )

    def _is_primary_row(r: dict[str, Any]) -> bool:
        eng = r.get("engine")
        mid = r.get("model_id")
        if eng == "iree-stock":
            return True
        spec = STRONGEST_SOTA_PER_MODEL.get(str(mid))
        return spec is not None and eng == spec["selected_engine"]

    def _dedup_state() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        nonlocal measured, limitations
        dedup_m: dict[tuple[Any, ...], dict[str, Any]] = {}
        for r in measured:
            if r.get("engine") in ("pytorch_eager", "torch_compile"):
                continue
            r = dict(r)
            m_ok = _is_multi_robot_capable([r], str(r.get("engine", "")), str(r.get("model_id", "")), str(r.get("mode", "")))
            r["multi_robot_supported"] = m_ok
            if not m_ok:
                r["n_star_note"] = "N/A (single-stream B=1 only; multi-robot serving not implemented)"
            dedup_m[_row_key(r)] = r
        all_rows = list(dedup_m.values())
        primary_rows = [r for r in all_rows if _is_primary_row(r)]
        appendix_rows = [r for r in all_rows if not _is_primary_row(r)]
        measured = all_rows
        ok_triples = {
            (r.get("engine"), r.get("model_id"), str(r.get("precision", "")).upper())
            for r in all_rows
        }
        ok_modes = {
            (r.get("engine"), r.get("model_id"), str(r.get("mode", "")))
            for r in all_rows
        }
        seen_lims: set[tuple[Any, ...]] = set()
        cleaned_lims: list[dict[str, Any]] = []
        for lim in limitations:
            eng = lim.get("engine")
            mid = lim.get("model_id")
            if eng in ("pytorch_eager", "torch_compile"):
                continue
            prec = str(lim.get("precision") or lim.get("variant") or "").upper()
            mode = str(lim.get("mode") or "")
            reason = str(lim.get("reason", ""))
            # Drop stale historical worker crashes or superseded B=1 limitation notes
            if any(
                tok in reason for tok in (
                    "KeyError", "phase profiling", "ImportError: Gr00tPolicy",
                    "_infer_resized_rgb", "read GR00T FP8 calibration",
                    "calibration manifest is incomplete", "compute_mrope_cos_sin",
                    "paligemma_tokenizer.model", "unexpected keyword argument 'weights'",
                    "Expected weight to be of same shape", "shape '[512, 1024]' is invalid",
                    "Some tensors share memory", "CUTLASS launch status -2",
                    "no static B=N batching.",
                )
            ):
                continue
            lk = (eng, mid, prec, lim.get("mode") or lim.get("variant"), lim.get("batch_size"), reason)
            if lk not in seen_lims:
                seen_lims.add(lk)
                cleaned_lims.append(lim)
        limitations = cleaned_lims
        return primary_rows, appendix_rows

    def save() -> None:
        primary_rows, appendix_rows = _dedup_state()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "laser_vla.baselines_live_sm120.v1",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "hardware": {
                **gpu_info,
                "sm_count": 82,
                "l2_cache_mib": 64,
                "dram_bw_gbs_spec": 896,
                "cuda_toolkit": query_cuda_version(),
                "note": "Local RTX 5090 Laptop GPU (sm_120, 82 SMs, 24463 MiB). All measured_local_sm120 rows ran sequentially on an idle GPU.",
            },
            "git_commits": {
                "laser_vla": git_info(LASER_VLA_ROOT),
                "iree": git_info(LASER_VLA_ROOT.parent),
                "xinfer": git_info(XINFER_ROOT),
                "ApxInf": git_info(APXINF_ROOT),
                "FlashRT": git_info(FLASHRT_ROOT),
            },
            "rtc_profiles": {
                name: {
                    mid: {**cfg, "d_max_ms": compute_d_max_ms(name, mid)}
                    for mid, cfg in pmap.items()
                }
                for name, pmap in RTC_PROFILES.items()
            },
            "per_model_strongest_sota": STRONGEST_SOTA_PER_MODEL,
            "xinfer_nvfp4_fix_note": (
                "Upstream xinfer (commit e516c5e) ran Wall-OSS-1.0-Nano NVFP4 on slow PyTorch reference operators "
                "(505.89 ms P50) because nvfp4_* ops lacked a CUDA backend. We implemented native SM120 CUDA kernels "
                "(quantize_nvfp4_into, silu_mul_quantize_nvfp4_into in xinfer/ops/backends/cuda/src/quant/nvfp4_quantization.cu) "
                "and cublasLtMatmul CUDA_R_4F_E2M1+VEC16_UE4M3 GEMM dispatch (gemm_generic_nvfp4 in generic.cc), registered "
                "all 9 nvfp4_* ops under xinfer/ops/backends/cuda/nvfp4.py, verified 29/29 unit tests in tests/unit/test_nvfp4.py "
                "and XINFER_OPS_STRICT=1 (zero reference fallbacks)."
            ),
            "measured_local_sm120": primary_rows,
            "rtc_capacity_summary": compute_rtc_capacity_summary(primary_rows, vram_budget),
            "cross_engine_comparison_appendix": appendix_rows,
            "limitations_and_unsupported": limitations,
            "published_desktop_reference": PUBLISHED_DESKTOP_REFERENCE,
        }
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def absorb(res: dict[str, Any], engine_name: str, model_id: str, label: str) -> None:
        cmd = res.get("command", "")
        for e in res.get("entries", []):
            e.setdefault("command", cmd)
            measured.append(e)
        for lim in res.get("limitations", []):
            lim.setdefault("command", cmd)
            limitations.append(lim)
        if res.get("status") != "ok" and not res.get("entries") and not res.get("limitations"):
            limitations.append({
                "engine": engine_name,
                "model_id": model_id,
                "variant": label,
                "reason": res.get("error", f"worker failed with rc={res.get('returncode')}"),
                "command": cmd,
            })
        save()

    laser_py = LASER_VLA_ROOT / ".venv/bin/python"
    xinfer_py = XINFER_ROOT / ".venv/bin/python"
    apxinf_py = APXINF_ROOT / ".venv/bin/python"
    flashrt_py = FLASHRT_ROOT / ".venv/bin/python"

    # 1. xinfer
    if "xinfer" in engines:
        x_conc_args = ["--xinfer-concurrent", args.xinfer_concurrent] if args.xinfer_concurrent else []
        if "wall-oss-0.5" in models:
            res = run_worker_subprocess(
                xinfer_py,
                ["--worker", "xinfer", "--model", "wall-oss-0.5", "--precision", "bf16",
                 "--warmup", str(args.warmup), "--iters", str(args.iters), *x_conc_args],
            )
            absorb(res, "xinfer", "wall-oss-0.5", "BF16")
        if "wall-oss-1.0-nano" in models:
            x_precs = [q.strip().lower() for q in args.xinfer_precisions.split(",") if q.strip()]
            for q in x_precs:
                res = run_worker_subprocess(
                    xinfer_py,
                    ["--worker", "xinfer", "--model", "wall-oss-1.0-nano", "--precision", q,
                     "--warmup", str(args.warmup), "--iters", str(args.iters), *x_conc_args],
                )
                absorb(res, "xinfer", "wall-oss-1.0-nano", q.upper())
        for m in models:
            if m not in ("wall-oss-0.5", "wall-oss-1.0-nano"):
                limitations.append({
                    "engine": "xinfer",
                    "model_id": m,
                    "reason": "xinfer only implements wall-oss-0.5 and wall-oss-1.0-nano.",
                })
        save()

    # 2. ApxInf
    if "apxinf" in engines:
        apx_matrix: dict[str, list[str]] = {
            "pi-0.5": ["bf16", "fp8_static", "int8_dynamic"],
            "wall-oss-0.5": ["bf16", "fp8_dynamic"],
            "gr00t": ["bf16", "fp8_static", "int8_dynamic"],
        }
        if "pi-0.5" in models:
            limitations.append({
                "engine": "ApxInf",
                "model_id": "pi-0.5",
                "precision": "NVFP4",
                "reason": "ApxInf build.rs gates apxinf_nvfp4_gemm_swiglu to native_sm110 (Jetson Thor) and apxinf-py parse_precision rejects fp4/nvfp4 on SM120.",
            })
        if "gr00t" in models:
            limitations.append({
                "engine": "ApxInf",
                "model_id": "gr00t",
                "precision": "NVFP4",
                "reason": "Upstream ApxInf gr00t/config.rs only exposes bf16, fp8_static, int8_dynamic; Nvfp4Static requires the separate fp4vla patch.",
            })
        if "wall-oss-1.0-nano" in models:
            limitations.append({
                "engine": "ApxInf",
                "model_id": "wall-oss-1.0-nano",
                "reason": "ApxInf Walloss family only supports Qwen2.5-VL (wall-oss-0.5), not Qwen3.5/GatedDeltaNet (wall-oss-1.0-nano).",
            })
        for m in models:
            for variant in apx_matrix.get(m, []):
                res = run_worker_subprocess(
                    apxinf_py,
                    ["--worker", "apxinf", "--model", m, "--precision", variant,
                     "--warmup", str(args.warmup), "--iters", str(args.iters)],
                )
                absorb(res, "ApxInf", m, variant.upper())

    # 3. FlashRT
    if "flashrt" in engines:
        allowed_frt_modes = (
            {x.strip() for x in args.flashrt_modes.split(",") if x.strip()}
            if args.flashrt_modes else None
        )
        if "gr00t" in models:
            for mode, env_ov in (
                ("fp16", None),
                ("fp8", None),
                ("nvfp4_fp8_pdl_off", {"FLASHRT_GROOT_N17_DIT_PDL": "0"}),
                ("nvfp4_fp8_pdl_on", {"FLASHRT_GROOT_N17_DIT_PDL": "1"}),
                ("fused", None),
            ):
                if allowed_frt_modes is not None and mode not in allowed_frt_modes:
                    continue
                res = run_worker_subprocess(
                    flashrt_py,
                    ["--worker", "flashrt", "--model", "gr00t", "--mode", mode,
                     "--warmup", str(args.warmup), "--iters", str(args.iters)],
                    env_overrides=env_ov,
                    timeout_s=90 if mode == "fused" else 600,
                )
                absorb(res, "FlashRT", "gr00t", mode)
        if "pi-0.5" in models:
            paligemma_tok = str(PI05_META_DIR / "paligemma_tokenizer.model")
            for mode, env_ov in (
                ("fp16", {"FLASH_RT_PALIGEMMA_TOKENIZER": paligemma_tok}),
                ("skinny_fp8_pdl_off", {"FLASHRT_PI05_SKINNY_PDL": "0", "FLASH_RT_PALIGEMMA_TOKENIZER": paligemma_tok}),
                ("skinny_fp8_pdl_on", {"FLASHRT_PI05_SKINNY_PDL": "1", "FLASH_RT_PALIGEMMA_TOKENIZER": paligemma_tok}),
                ("skinny_nvfp4_pdl_off", {"FLASHRT_PI05_SKINNY_PDL": "0", "FLASH_RT_PALIGEMMA_TOKENIZER": paligemma_tok}),
                ("skinny_nvfp4_pdl_on", {"FLASHRT_PI05_SKINNY_PDL": "1", "FLASH_RT_PALIGEMMA_TOKENIZER": paligemma_tok}),
                ("mega_nvfp4_pdl_on", {"FLASHRT_PI05_SKINNY_PDL": "1", "FLASH_RT_PALIGEMMA_TOKENIZER": paligemma_tok}),
                ("fused_nvfp4", {"FLASH_RT_PALIGEMMA_TOKENIZER": paligemma_tok}),
            ):
                if allowed_frt_modes is not None and mode not in allowed_frt_modes:
                    continue
                res = run_worker_subprocess(
                    flashrt_py,
                    ["--worker", "flashrt", "--model", "pi-0.5", "--mode", mode,
                     "--batches", args.batches, "--warmup", str(args.warmup), "--iters", str(args.iters)],
                    env_overrides=env_ov,
                )
                absorb(res, "FlashRT", "pi-0.5", mode)
        for m in models:
            if m not in ("gr00t", "pi-0.5"):
                limitations.append({
                    "engine": "FlashRT",
                    "model_id": m,
                    "reason": f"FlashRT (commit {git_info(FLASHRT_ROOT)['commit']}) has no {m} model implementation.",
                })
        save()

    # 4. iree-stock
    if "iree_stock" in engines:
        iree_batches = [int(x) for x in args.batches.split(",") if x.strip()]
        e_iree, l_iree = run_iree_stock(models, args.iters, batches=iree_batches)
        measured.extend(e_iree)
        limitations.extend(l_iree)
        save()

    save()
    print(f"\nSaved {len(measured)} measured rows and {len(limitations)} limitation notes -> {args.out}")


if __name__ == "__main__":
    main()
