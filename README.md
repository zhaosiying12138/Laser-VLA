# Laser-VLA

[English](README.md) | [中文](README_zh.md)

**Laser-VLA** compiles vision-language-action models into CUDA graphs for NVIDIA Blackwell (`sm_120a`). The PyTorch frontends export MLIR and parameter archives. The IREE compiler plans precision, scheduling and memory allocation, and the C++ runner executes the resulting `.vmfb` without Python in the inference loop.

This repository contains the modified IREE sources directly. Start with the [build instructions](#6-reproducible-build-verification--model-commands) or inspect the [LaserVLA dialects](compiler/src/iree/compiler/Dialect/LaserVLA/), [CUDA HAL](runtime/src/iree/hal/drivers/cuda/laser_vla/) and [model adapters](laser_vla/python/laser_vla_models/). Project commands run from `laser_vla/`. The [upstream IREE README](README.iree.md) covers the underlying compiler.

---

## Table of Contents

- [1. Project Definition & Problem Statement](#1-project-definition--problem-statement)
- [2. Supported Models & Weight Provenance](#2-supported-models--weight-provenance)
- [3. C++ IREE Architecture & Core Invariants](#3-c-iree-architecture--core-invariants)
- [4. Cross-Framework Microkernel Normalization, Native CUTLASS SM120a & Attribution](#4-cross-framework-microkernel-normalization-native-cutlass-sm120a--attribution)
- [5. End-to-End Pure-PyTorch Walkthrough (`wall-oss-1.0-nano`)](#5-end-to-end-pure-pytorch-walkthrough-wall-oss-10-nano)
- [6. Reproducible Build, Verification & Model Commands](#6-reproducible-build-verification--model-commands)
- [7. Benchmark Methodology & SOTA Results](#7-benchmark-methodology--sota-results)
- [8. Physical Gap Diagnosis & Future Optimization Roadmap](#8-physical-gap-diagnosis--future-optimization-roadmap)
- [9. Related Work & Cross-Paradigm Positioning](#9-related-work--cross-paradigm-positioning)

---

## 1. Project Definition & Problem Statement

Real-time robotic Vision-Language-Action (VLA) policies—spanning Mixture-of-Transformers dual experts (`wall-oss-0.5`), hybrid linear-recurrence/attention backbones (`wall-oss-1.0-nano` with `GatedDeltaNet`), DiT action heads (`gr00t`), and SigLIP+Gemma dual-expert flow-matching models (`pi-0.5`)—expose two fundamental bottlenecks in existing inference stacks:

1. **Severe Intra-Request Phase Transition & Persistent State**: Within a single control tick, execution swings from large-token, compute-bound ViT encoding and VLM prefix prefill (`M = 256..3072`) to a small-token, latency-bound `K`-step iterative Action ODE/denoising solver (`M = 10..40`, `K = 4..10`). Meanwhile, recurrent `GatedDeltaNet` state matrices $S_t$ and Real-Time Chunking (RTC) action/KV windows require `RAW`/`WAR`/`WAW` hazard tracking and $O(1)$ rollback without triggering dynamic `cudaMalloc` or graph-recapture stalls.
2. **Hardcoded Per-Model Dispatch in Specialized Engines**: Existing specialized engines (`xinfer`, `ApxInf`, `FlashRT`) achieve low latency by hardcoding operator fusion tuples, offline shape-bucket lookup tables (`SHAPES`), hardware-specific L2 prefetch budgets (`sm == 110`), and per-model C++/CUDA execution graphs. Supporting a new VLA architecture or migrating across GPU SKUs (such as 82-SM Laptop RTX 5090 vs. 170-SM Desktop RTX 5090) forces manual kernel and graph rewrites.

Laser-VLA replaces per-model runtime engineering with an **C++ MLIR compiler and deterministic CUDA HAL runtime** driven by algebraic contracts, an analytical `sm_120` Roofline + 4-channel Discrete-Event Simulator (DES), interval-graph static memory packing, and formal safety verification.

---

## 2. Supported Models & Weight Provenance

All pure-PyTorch frontends live in `python/laser_vla_models/` with zero compiler/runtime imports and explicit `weight_source` provenance:

| Model ID | Architecture Summary | Precision Tiers | `weight_source` | Real Weights / Config Source |
| :--- | :--- | :--- | :--- | :--- |
| **`wall-oss-0.5`** | Qwen2.5-VL ViT + 36L MoT Dual-Expert (`h=2048` Prefix + `h=1024` Action, `H=16/32`) | `BF16` (strict same-precision comparison vs `xinfer` BF16-only & `Stock IREE` BF16) | `real_checkpoint` | Real safetensors checkpoint + action normalizers (`wall-oss-0.5`) |
| **`wall-oss-1.0-nano`** | Qwen3.5 Segmented ViT + `2×2` SpatialMerge + `24L` Hybrid (`GatedDeltaNet` + every-4th `Qwen3.5 Gated FullAttn`) + AdaRMS Action Expert (`H=16`) | `BF16`, regime-gated `MXFP8 1×32` / `NVFP4` | `exact_arch_synthetic` | Exact Qwen3.5 Hybrid pure-PyTorch module (`wall_oss_10_nano.py`) |
| **`gr00t`** (`N1.7`) | Cosmos-Reason2-2B ViT + Merger + 28L Backbone (`h=2048`, `8Q/2KV`) + DiT Cross-Attn Action Head (`H=40`) | `BF16`, regime-gated `MXFP8 1×32` / `NVFP4` mixed | `hybrid_real_backbone_synthetic_head` | Real `Cosmos-Reason2-2B` safetensors backbone + `Gr00t` DiT head (`gr00t_n17.py`) |
| **`pi-0.5`** | SigLIP `27L` (`h=1152`) + Gemma-2B `18L` (`8Q/1KV`, `d=256`, `GeGLU`) + Gemma-300M `18L` AdaRMS Action Expert (`H=10`) | `BF16`, regime-gated `MXFP8 1×32` / `NVFP4` mixed | `exact_arch_synthetic` | Exact SigLIP+Gemma dual-expert pure-PyTorch module (`pi05.py`) |

*(An unseen 5th pure-PyTorch model, `synthetic-fifth` / `SyntheticDualFlowVLA` in `python/laser_vla_models/synthetic_fifth.py`, is compiled and verified end-to-end as a zero-specialization generalization gate.)*

---

## 3. C++ IREE Architecture & Core Invariants

### 3.1 C++ MLIR Dialects, Passes, Cost Model & CUDA HAL Layout

```text
Pure-PyTorch Frontends (python/laser_vla_models/) ──[iree-turbine / export_vla_mlir.py]──► .torch.mlir + .irpa
        │
        ▼
IREE C++ Compiler (compiler/src/iree/compiler/Dialect/LaserVLA/ + Pipelines/)
  ├── IR/ (TableGen ODS): 4 dialects (vla, laser_sched, laser_state, laser_hal)
  │                       4 OpInterfaces (VlaOpContract, LaserSchedulable, LaserStateHazard, LaserHalCandidate)
  ├── Transforms/:        VlaStructureLiftPass, LaserConstantFoldPass, LicmVlaPass, StateLiftPass,
  │                       StageFusionPass, QuantDomainPass, KernelCandidateSearchPass, MegaKernelLiftPass,
  │                       OuterDesPlannerPass, FormalVerifierPass, PdlCascadePass, LowerLaserHalPass,
  │                       LaserPrepareStreamCmdPass, LaserArenaEmplacePass, LaserHalCmdRewritePass
  └── CostModel/:         BlackwellCostModel (sm_120 Roofline + L2 cliff), KernelProvenanceRegistry,
                          DesPlanner (4-channel DES + vector-clock pruning), StaticArenaPacker, FormalVerifier
        │
        ▼  iree-compile --iree-laser-vla-enable=true  (CLI debug tool: laser-vla-opt)
Whole-Graph .vmfb + .irpa + ExecutionPlan JSON
        │
        ▼  Pure C++ Runtime (tools/laser_vla_run/ + hal/drivers/cuda/laser_vla/ + csrc/)
  ├── Path A (device_only):      LLVMGPU hal.executable.source -> hal.command_buffer.dispatch
  ├── Path B (host_assisted):    vm.import @laser_hal.* -> iree_laser_hal_module -> liblaser_hal_sm120.so
  └── Deterministic Execution:   4-ch HalRuntime (IO/Decode/Compute/Action), StaticArenas (cudaMalloc=0),
                                 MirroredRingBuffer (O(1) rollback), ZeroCopyChannel, CUgraphExec capture
```

![Laser-VLA Layered Compiler Architecture](laser_vla/assets/vla_layered_compiler.svg)

### 3.2 Source layout and history

The compiler branch starts from [IREE `28336c8bc0d7`](https://github.com/iree-org/iree/commit/28336c8bc0d7a3f0136eaf2afacf04693f84ca13). Its 11 commits cover the following components in development order. The repository root holds the IREE source tree. The `laser_vla/` directory contains the standalone HAL library, PyTorch adapters, tests and measurements.

| Commit | Scope |
| --- | --- |
| [`59fddfa21d`](https://github.com/zhaosiying12138/Laser-VLA/commit/59fddfa21dc32e2f5ae35b1bfa25d19604a76665) | 4-level MLIR dialects (vla, laser_state, laser_sched, laser_hal), ODS interfaces & VM imports |
| [`97a9798156`](https://github.com/zhaosiying12138/Laser-VLA/commit/97a9798156f03ebae96bf4853690e7b9a00bf9e0) | VlaStructureLiftPass & LaserConstantFoldPass (GDN recurrence, ODE loop & ConstantBank folding) |
| [`dd2f77e663`](https://github.com/zhaosiying12138/Laser-VLA/commit/dd2f77e663540d63192d7e441ec20ea899f8baf2) | LicmVlaPass & StaticFlow (cross-step structural-hash LICM & post-unroll Flow hoisting) |
| [`8dcf3ea72f`](https://github.com/zhaosiying12138/Laser-VLA/commit/8dcf3ea72f2ccde1ad11cc328ada0072ae9c4ff6) | StateLiftPass (MirroredRingBuffer/MultiReaderSlot state promotion & RAW/WAR/WAW hazards) |
| [`0f88179471`](https://github.com/zhaosiying12138/Laser-VLA/commit/0f88179471e7dee16f11747e6f38b3f30d3add71) | StageFusionPass (spatial stage_region partitioning & escape-value promotion) |
| [`5c04f4d441`](https://github.com/zhaosiying12138/Laser-VLA/commit/5c04f4d441979e3cd880ee33be18b59d3bf9f1b4) | QuantDomainPass & FlowPrecision (sensitivity-gated BF16/MXFP8/NVFP4 & compensated Flow precision) |
| [`35a3260723`](https://github.com/zhaosiying12138/Laser-VLA/commit/35a3260723498739df10da5bd1874f1816dca761) | BlackwellCostModel, KernelProvenanceRegistry, KernelCandidateSearchPass & MegaKernelLiftPass |
| [`bfecc0abde`](https://github.com/zhaosiying12138/Laser-VLA/commit/bfecc0abde0a40518f2b59e42edb42d3e82fd34e) | OuterDesPlannerPass, DesPlanner, StaticArenaPacker & FormalVerifierPass (4-Ch DES, 256B packing, 5-gate CE-1..5) |
| [`f0a696ba41`](https://github.com/zhaosiying12138/Laser-VLA/commit/f0a696ba418e76166f9cfb7577598317a9b513d4) | PdlCascadePass & LowerLaserHalPass (sibling/QKV-RoPE-AdaRMS fusion, SM120 PDL & zero-PTX lowering) |
| [`82507d7fdb`](https://github.com/zhaosiying12138/Laser-VLA/commit/82507d7fdb767a12f0a79d87e8816ba811737462) | LaserPrepareStreamCmdPass, LaserArenaEmplacePass & LaserHalCmdRewritePass (0-malloc static arena & VM bridge) |
| [`a61e6f54f7`](https://github.com/zhaosiying12138/Laser-VLA/commit/a61e6f54f75723999dc8b6ad6f44f5d870f9a05d) | CUDA HAL flat CUgraphExec + PDL runtime, Pipelines/Options, HALOpFolders & laser-vla-{opt,run} |

### 3.3 Strict Zero Model-Specific Compiler Invariant

- **Automated AST + Regex Gate (`scripts/verify_model_agnostic.py`)**: Scans every `.py`, `.c/.cpp/.cc/.cu/.h/.cuh`, `.mlir`, and `.td` file under `Dialect/LaserVLA/`, `Pipelines/`, `Tools/`, `hal/drivers/cuda/laser_vla/`, `tools/laser_vla_opt/`, `tools/laser_vla_run/`, `csrc/`, `scripts/export_vla_mlir.py`, and `python/laser_vla_models/common.py`. Zero model checkpoint tokens (`wall_oss`, `gr00t`, `pi05`, `nano`, `cosmos`, `siglip`, `gemma`, `qwen`, `deepstack`, etc.) or per-model dispatch branches are permitted anywhere in the compiler, planner, or runtime.
- **Analytical `CUgraphExec + PDL` Dispatch-Knee & Collapse Budgets**: Sweeping graph size `N = 1..10,000` on RTX 5090 Laptop `sm_120` (`artifacts/dispatch_knee_sm120.json`) measures per-node graph launch cost `tau_node = 0.652..2.361 us` (`PDL=off`) and `tau_pdl = 0.355..1.998 us` (`PDL=on`), establishing a `300..1,200`-node sweet spot and a `1,500`-dispatch knee. Generic C++ loop re-rolling (`VlaStructureLiftPass`), QKV+RoPE+Split / GQA / Action fusion (`LowerLaserHalPass`), and Tier-2 elementwise/slice/transpose fusion keep all models strictly within budget (`pi-0.5 <= 1,200`, `wall-oss-0.5 <= 1,150`, `wall-oss-1.0-nano <= 1,000`, `gr00t <= 850`) with `iree_llvmgpu_ptx_dispatches == 0` and `unfused_beneficial_ops == 0`.

![Laser-VLA Unified IR Abstraction](laser_vla/assets/vla_unified_ir.svg)

---

## 4. Cross-Framework Microkernel Normalization, Native CUTLASS SM120a & Attribution

Rather than locking each model to a single engine's dispatch heuristics, Laser-VLA strips all model-name and hardcoded `SHAPES` lookup logic from high-performance SM120 microkernels across **`ApxInf`**, **`xinfer`**, **`FlashRT`**, **`FLA`**, **`NVIDIA CUTLASS`**, and **`cuBLASLt`**, normalizing them inside `KernelProvenanceRegistry.cpp` + `csrc/third_party_attr/MANIFEST.json`. For uncovered small/medium-`M` shapes (`1 <= M <= 64`, including `13 <= M <= 64` Tensor Core `m16n8k16` M-tiling across `m16_mma_*` kernels and `hal_runtime.cpp` routing) and fused patterns (`AdaLN -> SwiGLU`, QKV+RoPE+Split, residual-norm-quant) where stock LLVMGPU codegen falls short, `csrc/kernels/cutlass_sm120_uncovered.cu` and `csrc/kernels/mxfp8_epilogue_gemm.cu` provide native `sm_120a` `cute::SM120_16x8x32_TN` / `SM120_16x8x64_TN_VS` CUTLASS and Tensor Core kernels evaluated on the exact same 2D Pareto frontier (`<= 3` candidates per subgraph on `(est_vram_bytes, est_latency_us)`). Every `launch_with_pdl(..., enable_pdl=1)` kernel guards input reads with `pdl_wait()` (`cudaGridDependencySynchronize()`) and signals downstream completion via `pdl_trigger()` (`cudaTriggerProgrammaticLaunchCompletion()`), while deterministic `cublasLt` heuristics and atomic-free reductions guarantee `run1 == run2` bitwise repeatability.

The table summarizes recorded sources. For complete entries, licensing and limitations on source attribution, see the [kernel manifest](laser_vla/csrc/third_party_attr/MANIFEST.json) and [third-party notices](THIRD_PARTY_NOTICES.md).

| `kernel_id` | Origin Kind | Upstream repository and recorded revision | Original File & Symbol(s) | Local Backing File | License |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `apxinf_segmented_attn_l0` | `reused_kernel` | [`infinigence/ApxInf`](https://github.com/infinigence/ApxInf.git) (`b6f0d9036d73`) | `crates/apxinf-cuda-new/native/kernels/custom/attention.cuh` (`segmented_attention_kernel`) | `csrc/kernels/flash_attn_split_kv.cu` | Apache-2.0 |
| `laser_flash_attn_split_kv_sm120` | `adapted_pattern` | [`infinigence/ApxInf`](https://github.com/infinigence/ApxInf.git) (`b6f0d9036d73`) | `crates/apxinf-cuda-new/native/kernels/custom/attention.cuh` (`attention_scores_softmax`) | `csrc/kernels/flash_attn_split_kv.cu` | Apache-2.0 |
| `laser_mxfp8_epilogue_gemm_sm120` | `adapted_pattern` | [`infinigence/ApxInf`](https://github.com/infinigence/ApxInf.git) (`b6f0d9036d73`) | `custom/gemm.cuh;nvfp4_weight_gemv.cu` (`finish;dequantize_i8_bf16`) | `csrc/kernels/mxfp8_epilogue_gemm.cu` | Apache-2.0 |
| `laser_nvfp4_epilogue_gemm_sm120` | `adapted_pattern` | [`LiangSu8899/FlashRT`](https://github.com/LiangSu8899/FlashRT.git) (`a4b9e4aa5938`) + [`NVIDIA/cutlass`](https://github.com/NVIDIA/cutlass.git) (`da5e086dab31`) | `fp4_w4a4_mma_sm120.cu;motus_bf16_rms_silu_quant_nvfp4_sm120.cu` (`fp32_to_e2m1;SM120_16x8x64_TN_VS`) | `csrc/kernels/mxfp8_epilogue_gemm.cu` | Apache-2.0 / BSD-3-Clause |
| `laser_cutlass_sm120_uncovered_gemm` | `adapted_pattern` | [`NVIDIA/cutlass`](https://github.com/NVIDIA/cutlass.git) (`da5e086dab31`) | `sm120_blockscaled_mma_tma.hpp;cute/arch/mma_sm120.hpp` (`CollectiveMma;SM120_16x8x32_TN`) | `csrc/kernels/cutlass_sm120_uncovered.cu` | BSD-3-Clause |
| `xinfer_smallm_tma_gemm_sm120` | `adapted_pattern` | [`X-Square-Robot/xinfer`](https://github.com/X-Square-Robot/xinfer.git) (`e516c5ea7ed9`) | `gemm_sm120.py;tile_mxfp8_sm120.cu` (`smallm_bf16_sm120;streamk_bf16_sm120`) | `csrc/kernels/mxfp8_epilogue_gemm.cu` | Apache-2.0 |
| `cublaslt_bf16_tc` | `vendor_library` | `NVIDIA cuBLASLt` (`cuda-13.3`) | `cublasLt.h` (`cublasLtMatmul`) | Vendor library baseline | NVIDIA-EULA |
| `laser_gated_deltanet_rec_sm120` | `adapted_pattern` | [`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention.git) (`07ca1e49ef6c`) | `fla/ops/gated_delta_rule/{fused_recurrent,chunk}.py` | `csrc/kernels/gated_deltanet_rec.cu` | MIT |
| `flashrt_pdl_fused_step_sm120` | `adapted_pattern` | [`LiangSu8899/FlashRT`](https://github.com/LiangSu8899/FlashRT.git) (`a4b9e4aa5938`) | `csrc/kernels/pdl_launch.cuh;action_ffn_megakernel_v6t_sm120.cu` | `csrc/kernels/action_megakernel_pdl.cu` | Apache-2.0 |
| `laser_action_megakernel_pdl_sm120` | `original_laser_vla` | `laser-vla-local` (`phase2-sm120`) | `csrc/kernels/action_megakernel_pdl.cu` | `csrc/kernels/action_megakernel_pdl.cu` | Apache-2.0 |
| `laser_uint8_image_pack_sm120` | `original_laser_vla` | `laser-vla-local` (`phase2-sm120`) | `csrc/kernels/uint8_image_pack.cu` | `csrc/kernels/uint8_image_pack.cu` | Apache-2.0 |
| `iree_stock_linalg_sm120` | `iree_stock` | [`iree-org/iree`](https://github.com/iree-org/iree.git) (`28336c8bc0d7`) | `iree/compiler/Dialect/HAL` (`linalg_matmul_sm120`) | Stock IREE codegen path | Apache-2.0 |

![Cross-Engine Microkernel Normalization & SM120 Pareto Frontier](laser_vla/assets/bench_pareto_frontier.svg)

---

## 5. End-to-End Pure-PyTorch Walkthrough (`wall-oss-1.0-nano`)

Model authors write clean, standard PyTorch without CUDA stream tags, manual buffer offsets, or compiler pragmas. In `python/laser_vla_models/wall_oss_10_nano.py`, `WallOss10NanoModule` combines three groups of layers:

1. **`_SegmentedViTBlock` (24L full / 2L compact)** with `Conv2d` patch embedding, 2D RoPE, SDPA, and tanh-GELU MLP, followed by `2×2` spatial merge (`merger_proj`).
2. **24-Layer Qwen3.5 Hybrid Backbone**:
   - **18× `_GatedDeltaNetBlock`** (layers where `(idx + 1) % 4 != 0`): L2-normalized `q, k`, log-decay `g = -softplus(g_proj(h))`, update gate `beta = sigmoid(b_proj(h))`, and recurrent matrix state `S_t`.
   - **6× `_Qwen35GatedFullAttnBlock`** (every 4th layer): QK-RMSNorm, `8Q/2KV` GQA, partial RoPE (`64`), sigmoid `attn_gate`, and SwiGLU FFN, exporting `(k, v)` prefix caches.
3. **`_AdaRMSActionBlock` Iterative Euler Flow Solver (`H=16`, `action_dim=26`)**: skips DeltaNet layers and attends directly to the 6 exported `full_attn` prefix KV pairs across denoising steps.

![wall-oss-1.0-nano Pure-PyTorch to End-to-End Compilation Graph](laser_vla/assets/vla_nano_compute_graph.svg)

### Step-by-Step Pure-PyTorch → MLIR → C++ `iree-compile` → C++ `laser-vla-run` Execution

Build the tools in section 6 first. The example uses the full synthetic model at batch size 1. Run it from `laser_vla/` with `TURBINE_PYTHON` set to the Python executable used for export.

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:${PWD}/build:${LD_LIBRARY_PATH:-}

mkdir -p build/nano
PYTHONPATH=python "$TURBINE_PYTHON" - <<'PY'
from pathlib import Path
import torch
from laser_vla_models import build_model_adapter

bundle = build_model_adapter("wall-oss-1.0-nano", compact=False, batch_size=1)
for name in bundle.input_order:
    x = bundle.sample_inputs[name].detach().cpu().contiguous()
    if x.dtype == torch.bfloat16:
        x = x.view(torch.uint16)
    (Path("build/nano") / f"{name}.bin").write_bytes(x.numpy().tobytes())
PY

# 1. Export pure-PyTorch wall-oss-1.0-nano to MLIR + externalized .irpa parameters via iree-turbine
"$TURBINE_PYTHON" scripts/export_vla_mlir.py \
  --models wall-oss-1.0-nano --scale full --batch-sizes 1 --formats both \
  --out-dir artifacts/mlir --irpa-dir artifacts/irpa --verify-eager --verify-iree

# 2. (Optional) Inspect Laser-VLA C++ MLIR passes standalone with laser-vla-opt
./build/iree/tools/laser_vla_opt/laser-vla-opt artifacts/mlir/wall_oss_1_0_nano_full_B1.linalg.mlir \
  --laser-vla-stage-fusion -o build/nano/wall_oss_nano_opt.mlir

# 3. Compile whole-graph .vmfb + ExecutionPlan JSON via modified C++ iree-compile
./build/iree/tools/iree-compile artifacts/mlir/wall_oss_1_0_nano_full_B1.linalg.mlir \
  --iree-hal-target-device=cuda \
  --iree-cuda-target=sm_120 \
  --iree-input-type=none \
  --iree-laser-vla-enable=true \
  --iree-laser-vla-quant-tier=mxfp8 \
  --iree-laser-vla-mxfp8-min-m=192 \
  --iree-laser-vla-pdl=false \
  --iree-laser-vla-batch-size=1 \
  --iree-laser-vla-plan-out=build/nano/wall_oss_nano_plan.json \
  -o build/nano/wall_oss_nano_B1.vmfb

# 4. Execute whole-graph .vmfb + .irpa in pure C++ laser-vla-run (steady_state_malloc_count == 0)
./build/iree/tools/laser-vla-run \
  --device=cuda://0 \
  --module=build/nano/wall_oss_nano_B1.vmfb \
  --parameters=model=artifacts/irpa/wall_oss_1_0_nano_full.irpa \
  --plan_json=build/nano/wall_oss_nano_plan.json \
  --function=main \
  --input=3x3x224x224xbf16=@build/nano/pixel_values.bin \
  --input=1x32xi64=@build/nano/input_ids.bin \
  --input=1x16x26xbf16=@build/nano/init_noise.bin \
  --warmup=10 --iters=50 --whole_graph_capture=true \
  --json_out=build/nano/wall_oss_nano_run.json
```

*(Note: `--iree-input-type=torch` is used when compiling `.torch.mlir` directly; `--iree-input-type=none` is used when feeding the already-legalized `.linalg.mlir`. Inside the compiler, `VlaStructureLiftPass` generically lifts unrolled `GatedDeltaNet` recurrences and iterative solver steps, `LicmVlaPass` hoists ViT + 24L prefix KV caches into `MultiReaderSlot`, `QuantDomainPass` expands `w4a4Ok` (`N >= K`, `min(N, K) >= 1024`) while retaining iterative small-M solver projections in `MXFP8` for `cos >= 0.995` against true FP32 `bundle.module.float()`, and `LowerLaserHalPass` fuses GQA/RoPE/Action blocks with `iree_llvmgpu_ptx_dispatches == 0`.)*

---

## 6. Reproducible Build, Verification & Model Commands

### Step 1: Hardware & Environment Prerequisites

- **Verified GPU**: NVIDIA GeForce RTX 5090 Laptop GPU (`sm_120`, 82 SMs, 64 MiB L2, `24,463 MiB` GDDR7, `896 GB/s`), CUDA Toolkit `13.3` (`V13.3.73`), Driver `610.74`.
- **Toolchain**: `clang-21` / `clang++-21`, `nvcc` 13.3, `cmake >= 3.24`, `ninja`, `lld`, `ccache`, Python 3.12 (`.venv` for runtime/tests + `TURBINE_PYTHON` for `iree-turbine`).

The HAL needs ApxInf custom kernels and CUTLASS headers, including the CUTLASS utility headers. Set `APXINF_CUSTOM_INC` and `CUTLASS_INC` to those directories. The commands assume the ApxInf checkout is beside the Laser-VLA repository under `vla_baselines/ApxInf/`. Change `LASER_VLA_BASELINES_ROOT` for a different location.

The `dev` extra installs the basic Python test dependencies. Model export also needs PyTorch, `iree-turbine`, the IREE Python compiler and runtime, and the model dependencies. Point `TURBINE_PYTHON` to an interpreter with those packages. Real checkpoints and generated MLIR, IRPA and VMFB files are external inputs.

```bash
git clone https://github.com/zhaosiying12138/Laser-VLA.git
cd Laser-VLA
git submodule update --init --depth 1 third_party/{benchmark,flatcc,llvm-project,stablehlo,torch-mlir}
cd laser_vla
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
export TURBINE_PYTHON="${TURBINE_PYTHON:-$PWD/.venv/bin/python}"
export LASER_VLA_BASELINES_ROOT="${LASER_VLA_BASELINES_ROOT:-$PWD/../../vla_baselines}"
KERNELS="$LASER_VLA_BASELINES_ROOT/ApxInf/crates/apxinf-cuda-new/native/kernels"
export APXINF_CUSTOM_INC="${APXINF_CUSTOM_INC:-$KERNELS/custom}"
export CUTLASS_INC="${CUTLASS_INC:-$KERNELS/cutlass/include}"
```

### Step 2: Build Pure C++ SM120a HAL (`liblaser_hal_sm120.so`) & IREE Compiler/Runtime

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:${PWD}/build:${LD_LIBRARY_PATH:-}

# 1. Build pure C++/CUDA SM120a HAL library + C++ unit test binary
CMAKE_BUILD_PARALLEL_LEVEL=4 MAX_JOBS=4 APXINF_NVCC_PARALLELISM=4 CARGO_BUILD_JOBS=4 \
  bash scripts/build_hal.sh -DLASER_BUILD_TESTS=OFF \
    -DAPXINF_CUSTOM_INC="$APXINF_CUSTOM_INC" -DCUTLASS_INC="$CUTLASS_INC"
cmake -S . -B build/cmake_tmp -DLASER_BUILD_TESTS=ON
CMAKE_BUILD_PARALLEL_LEVEL=4 MAX_JOBS=4 \
  cmake --build build/cmake_tmp --target test_laser_hal_cpp -j 4

# 2. Configure & build C++ IREE + LaserVLA dialects, passes, laser-vla-opt & laser-vla-run
cmake -G Ninja -S .. -B build/iree \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/clang-21 \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++-21 \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld" \
  -DCMAKE_SHARED_LINKER_FLAGS="-fuse-ld=lld" \
  -DLLVM_PARALLEL_LINK_JOBS=2 \
  -DLLVM_TARGETS_TO_BUILD="X86;NVPTX" \
  -DIREE_TARGET_BACKEND_DEFAULTS=OFF \
  -DIREE_TARGET_BACKEND_CUDA=ON \
  -DIREE_TARGET_BACKEND_LLVM_CPU=ON \
  -DIREE_HAL_DRIVER_DEFAULTS=OFF \
  -DIREE_HAL_DRIVER_CUDA=ON \
  -DIREE_HAL_DRIVER_LOCAL_TASK=ON \
  -DIREE_HAL_DRIVER_LOCAL_SYNC=ON \
  -DIREE_INPUT_STABLEHLO=OFF \
  -DIREE_INPUT_TORCH=ON \
  -DIREE_CUDA_LIBDEVICE_PATH=/usr/local/cuda-13.3/nvvm/libdevice/libdevice.10.bc \
  -DIREE_BUILD_COMPILER=ON \
  -DIREE_BUILD_TESTS=OFF \
  -DIREE_BUILD_BENCHMARKS=ON \
  -DIREE_BUILD_SAMPLES=OFF \
  -DIREE_BUILD_PYTHON_BINDINGS=OFF \
  -DIREE_ENABLE_LLD=ON \
  -DLASER_VLA_CSRC_DIR="${PWD}/csrc" \
  -DLASER_VLA_HAL_LIB="${PWD}/build/liblaser_hal_sm120.so" \
  -DCUDAToolkit_ROOT=/usr/local/cuda-13.3

CMAKE_BUILD_PARALLEL_LEVEL=4 cmake --build build/iree \
  --target iree-compile iree-opt iree-run-module iree-benchmark-module laser-vla-opt laser-vla-run -j 4
```

### Step 3: Run Model-Agnostic, C++ HAL & Pytest Verification Gates

The full suite requires CUDA, the compiled tools, the matching weights and exported model inputs. The documentation and model-agnostic checks can run independently.

```bash
# 1. Verify zero model-specific tokens or branches in C++ compiler, HAL, and csrc/
.venv/bin/python scripts/verify_model_agnostic.py

# 2. Check both READMEs and the linked SVG assets
.venv/bin/python -m pytest -q tests/test_public_docs.py

# 3. Run C++ HAL & runtime unit tests + laser-vla-run internal selftest
./build/csrc/tests/test_laser_hal_cpp
./build/iree/tools/laser-vla-run --verify_runtime_selftest --json_out=artifacts/runtime_selftest.json

# 4. Run full pytest acceptance suite (ODS, passes, provenance, DES/Verifier, 4+1 parity, docs)
LD_LIBRARY_PATH=/usr/lib/wsl/lib:${PWD}/build:${LD_LIBRARY_PATH:-} .venv/bin/pytest -q
```

### Step 4: Export & Benchmark All 4+1 Models + SOTA Baselines

For live benchmark comparisons, make the `xinfer`, `FlashRT` and `ApxInf` checkouts available under `LASER_VLA_BASELINES_ROOT`. Set `LASER_VLA_CODEBASE` to the local model directory layout used by `scripts/bench_live_baselines.py` and `LASER_VLA_SCRATCH` to a writable scratch directory. The scripts below replace local benchmark JSON and chart files.

```bash
# 1. Export all 4+1 pure-PyTorch models (compact + full, B=1) & .irpa archives
"$TURBINE_PYTHON" scripts/export_vla_mlir.py \
  --models all --scale both --batch-sizes 1 --formats both \
  --out-dir artifacts/mlir --irpa-dir artifacts/irpa --verify-eager --verify-iree

# 2. Measure live local sm_120 SOTA baselines (xinfer, ApxInf, FlashRT, Stock IREE)
.venv/bin/python scripts/bench_live_baselines.py --out artifacts/baselines_live_sm120.json

# 3. Run Laser-VLA RTX 5090 benchmarks (Tier-1 Fair PDL=off & Tier-2 Full-Stack +PDL) & ablations
.venv/bin/python scripts/run_rtx5090_benchmarks.py --mode both --out artifacts/benchmark_sm120.json
.venv/bin/python scripts/run_pre_post_ablations.py --out artifacts/ablation_results.json

# 4. Regenerate SVG comparison charts from finalized JSON artifacts
.venv/bin/python scripts/generate_bench_svgs.py \
  --bench artifacts/benchmark_sm120.json \
  --ablation artifacts/ablation_results.json \
  --pareto artifacts/pareto_microkernel_sweep.json \
  --out-dir assets --strict
```

---

## 7. Benchmark Methodology & SOTA Results

### 7.1 Baseline selection and comparison tiers

The benchmark harness uses Stock IREE as its compiler baseline. It selects the strongest eligible specialized engine for each model and precision. Ineligible modes are omitted. The comparison includes `xinfer` on both Wall-OSS models and `ApxInf` and `FlashRT` on `gr00t` and `pi-0.5`. For `wall-oss-0.5`, the tested `xinfer` entry point `WallOSS05.from_checkpoint` is BF16-only.

Compiler generality and monolithic kernels involve different tradeoffs. Laser-VLA shares optimization passes across all model adapters. Specialized engines can exploit fixed shapes or model-specific fusion. The timing data below includes cases where each approach is faster.

- **Tier 1** disables programmatic dependent launch (`PDL=OFF`) and records a baseline selected by precision family.
- **Tier 2** enables PDL in Laser-VLA and records the full configuration. Mixed quantization can vary across engines, and the two `gr00t` tiers use different precision settings.
- The parity harness compares outputs with a floating-point reference and checks repeated runs. The target cosine similarity is `0.995`.

![Controlled Fair Mechanism Comparison (PDL=OFF)](laser_vla/assets/bench_fair_matched_sota.svg)
![Full-Stack Ultimate SOTA Comparison (+PDL)](laser_vla/assets/bench_fullstack_sota.svg)

### 7.2 Parameterized Real-Robot RTC Deadline (`D_max`) & `30 fps` / `60 fps` `N*` Capacity

The Real-Time Chunking (RTC) deadline $D_{\max}$ depends on the camera rate $f_{\mathrm{cam}}$, action horizon $H$, steps executed per request $K_{\mathrm{exec}}$, control period $\Delta t_{\mathrm{act}}$ and RTC reserve $T_{\mathrm{rtc}}$. The shorter of the two time windows sets the deadline.

```math
D_{\max}(f_{\mathrm{cam}}, H, K_{\mathrm{exec}}, T_{\mathrm{rtc}}, \Delta t_{\mathrm{act}}) = \min\left(
  K_{\mathrm{exec}} \cdot \Delta t_{\mathrm{act}} - T_{\mathrm{rtc}},
  \;(H - K_{\mathrm{exec}}) \cdot \Delta t_{\mathrm{act}} - T_{\mathrm{rtc}}
\right)
```

The capacity $N^{\ast}$ is the largest positive number of robots for which both tail latencies meet the deadline and peak GPU memory stays within the 24,463 MiB budget.

```math
N^{\ast} = \max\left\{
  N \in \mathbb{Z}^{+} \;\middle|\;
  \begin{aligned}
    P_{90}(N) &\le D_{\max} \\
    P_{95}(N) &\le D_{\max} \\
    \mathrm{PeakVRAM}(N) &\le 24{,}463\,\mathrm{MiB}
  \end{aligned}
\right\}
```

- **Profile A — `30 fps` (`f_cam = 30.0 Hz`, `T_rtc = 10.0 ms`)**: `D_max = 110.00 ms` (`wall-oss-0.5` / `wall-oss-1.0-nano`), `150.00 ms` (`gr00t`), `123.33 ms` (`pi-0.5`).
- **Profile B — `60 fps` (`f_cam = 60.0 Hz`, `T_rtc = 8.0 ms`)**: `D_max = 75.33 ms` (`wall-oss-0.5` / `wall-oss-1.0-nano`), `92.00 ms` (`gr00t`), `42.00 ms` (`pi-0.5`).

Laser-VLA uses a static batch size `B = N`. The asynchronous `xinfer` engine uses multiple slots. For single-stream modes of `FlashRT` and `ApxInf`, capacity is **N/A (single-stream B=1 only)**.

![Parameterized RTC D_max & P90/P95 Multi-Robot Capacity N*](laser_vla/assets/bench_rtc_n_star_capacity.svg)

### 7.3 Recorded B=1 results on the RTX 5090 Laptop GPU

The table reports the **December 31, 2026** snapshot in [benchmark_sm120.json](laser_vla/artifacts/benchmark_sm120.json). Each latency cell gives Laser-VLA P50 / P90 / P95 in milliseconds, followed by the selected baseline P50 in parentheses. `N*` is Laser-VLA capacity at 30 / 60 fps. These historical measurements predate subsequent source changes.

| Model | Reference | Tier 1, PDL off (ms) | Tier 2, PDL on (ms) | N* | Tier 2 cosine |
| --- | --- | --- | --- | --- | --- |
| `wall-oss-0.5` | xinfer | `bf16` 33.03 / 33.70 / 33.78 (37.70) | `bf16` 32.93 / 33.37 / 33.58 (37.70) | 2 / 2 | 0.999990 |
| `wall-oss-1.0-nano` | xinfer | `nvfp4_mixed` 12.40 / 12.55 / 12.55 (13.56) | `nvfp4_mixed` 12.42 / 12.59 / 12.61 (13.56) | 8 / 4 | 0.995340 |
| `gr00t` | FlashRT | `mxfp8` 19.30 / 20.61 / 21.41 (14.97) | `nvfp4_mixed` 19.30 / 20.78 / 21.46 (10.00) | 1 / 1 | 0.995069 |
| `pi-0.5` | FlashRT | `nvfp4_mixed` 27.97 / 28.34 / 28.58 (14.71) | `nvfp4_mixed` 26.79 / 27.19 / 27.23 (10.34) | 2 / 1 | 0.996590 |

The [live baseline records](laser_vla/artifacts/baselines_live_sm120.json) give additional BF16 P50 values in milliseconds.

| Model | Stock IREE BF16 | ApxInf BF16 |
| --- | ---: | ---: |
| `wall-oss-0.5` | 109.51 | — |
| `wall-oss-1.0-nano` | 135.24 | — |
| `gr00t` | 75.34 | 27.09 |
| `pi-0.5` | 178.64 | 49.28 |

The four Tier 2 records report zero steady-state allocations. Their DES prediction error ranges from 18.665% to 29.678%. See the [ablation results](laser_vla/artifacts/ablation_results.json), [cross-paradigm measurements](laser_vla/artifacts/cross_paradigm_sm120.json) and [kernel sweep](laser_vla/artifacts/pareto_microkernel_sweep.json) for configuration details and measurement boundaries.

![5-Step Quantified Ablation Waterfall](laser_vla/assets/bench_ablation_waterfall.svg)
![Stage Breakdown & Peak VRAM](laser_vla/assets/bench_stage_breakdown_vram.svg)

---

## 8. Physical Gap Diagnosis & Future Optimization Roadmap

The measurements motivate further work on kernel launch overhead, staging and memory traffic.

1. Reduce intermediate writes between `hal.command_buffer.dispatch` operations and imported HAL commands.
2. Fuse residual addition, RMS normalization and quantization where data dependencies permit.
3. Adapt persistent-grid size and tile selection to the available SM count and L2 capacity.
4. Explore native LLVMGPU lowering for SM120 warp-level `mma.sync.aligned.kind::mxf4nvf4.block_scale` with TMA transfers through shared memory. Ports from `ThorInfer` need different kernels for SM120 because its target architecture supports `tcgen05` and tensor memory.

---

## 9. Related Work & Cross-Paradigm Positioning

The specialized engines compared here include `FlashRT-PAI` (arXiv:2610.24349), `xinfer` and `ApxInf`. The [cross-paradigm data](laser_vla/artifacts/cross_paradigm_sm120.json) also covers other execution environments. Each entry records its engine, model, precision and measurement status. Check the timing boundaries and input configurations before comparing results.

---

## License & Acknowledgments

Laser-VLA is released under the [GNU General Public License, version 3 or later](LICENSE) (`GPL-3.0-or-later`). Existing file-level licenses and copyright notices remain in effect. See the [IREE license and LLVM exceptions](LICENSES/IREE.txt) and [third-party notices](THIRD_PARTY_NOTICES.md) for the terms and attributions of the included components.
