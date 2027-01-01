# Laser-VLA

[English](README.md) | [中文](README_zh.md)

**Laser-VLA** 将视觉–语言–动作模型编译为面向 NVIDIA Blackwell（`sm_120a`）的 CUDA 执行图。PyTorch 前端导出 MLIR 和参数归档，IREE 编译器负责精度选择、任务调度和内存分配，C++ 运行时执行生成的 `.vmfb`，推理循环无需 Python。

本仓库直接包含改动后的 IREE 源码。可从[构建说明](#6-可复现编译验证与模型运行命令)开始，也可查看 [LaserVLA 方言](compiler/src/iree/compiler/Dialect/LaserVLA/)、[CUDA HAL](runtime/src/iree/hal/drivers/cuda/laser_vla/) 和[模型适配器](laser_vla/python/laser_vla_models/)。项目命令在 `laser_vla/` 目录下执行。IREE 基础架构见[上游说明](README.iree.md)。

---

## 目录

- [1. 项目定义与核心问题](#1-项目定义与核心问题)
- [2. 支持模型与权重来源声明](#2-支持模型与权重来源声明)
- [3. C++ IREE 架构与核心不变量](#3-c-iree-架构与核心不变量)
- [4. 跨框架微算子归一化、原生 CUTLASS SM120a 与来源说明](#4-跨框架微算子归一化原生-cutlass-sm120a-与来源说明)
- [5. 纯 PyTorch 端到端编译实战（`wall-oss-1.0-nano`）](#5-纯-pytorch-端到端编译实战wall-oss-10-nano)
- [6. 可复现编译、验证与模型运行命令](#6-可复现编译验证与模型运行命令)
- [7. 评测方法论与 SOTA 实验结果](#7-评测方法论与-sota-实验结果)
- [8. 物理差距诊断与下一阶段演进路线图](#8-物理差距诊断与下一阶段演进路线图)
- [9. 相关工作与跨范式定位](#9-相关工作与跨范式定位)

---

## 1. 项目定义与核心问题

实时机器人 VLA 策略涵盖 MoT 双专家（`wall-oss-0.5`）、线性递归与全注意力混合骨干（搭载 `GatedDeltaNet` 的 `wall-oss-1.0-nano`）、DiT 动作头（`gr00t`）以及 SigLIP+Gemma 双专家流匹配模型（`pi-0.5`）。现有推理栈在这些负载上面临两类根本瓶颈：

1. **单请求内的剧烈计算相变与持久状态**：同一次控制周期内，模型先执行大 Token 算力受限的 ViT 视觉编码与 VLM Prefix 预填充（`M = 256..3072`），紧接着进入小 Token 延迟受限的 `K` 步迭代 Action ODE 求解循环（`M = 10..40`，`K = 4..10`）。同时，`GatedDeltaNet` 递归矩阵状态 $S_t$ 与实时分块（RTC）动作/KV 滑窗要求精确的 `RAW`/`WAR`/`WAW` 冒险隔离与 $O(1)$ 回滚，且绝不能在稳态期触发 `cudaMalloc` 或重捕获停顿。
2. **专用引擎中的逐模型硬编码分派**：既有专用引擎（`xinfer`、`ApxInf`、`FlashRT`）的高性能往往建立在逐模型硬编码之上——包括融合元组、离线 `SHAPES` 查找字典、绑定特定架构的 L2 预取配额（`sm == 110`）以及手工连线的 C++/CUDA 计算图。每新增一种 VLA 拓扑或跨 GPU SKU 迁移（如 82-SM Laptop RTX 5090 对比 170-SM Desktop RTX 5090），都不得不重写大量内核与分派代码。

Laser-VLA 用**嵌入 IREE 源码树的正统 C++ MLIR 编译器与确定性 CUDA HAL 运行时**取代逐模型手工规则，依托代数特征接口、Blackwell `sm_120` Roofline + 四通道离散事件仿真（DES）、区间图静态内存装箱以及四门禁形式化验证器，自动求取全局最优执行计划。

---

## 2. 支持模型与权重来源声明

全部纯 PyTorch 模型前端均位于 `python/laser_vla_models/`，零编译器/运行时依赖，并显式标注 `weight_source`：

| 模型 ID | 架构摘要 | 精度层级 | `weight_source` | 实际权重与配置来源 |
| :--- | :--- | :--- | :--- | :--- |
| **`wall-oss-0.5`** | Qwen2.5-VL ViT + 36 层 MoT 双专家（`h=2048` Prefix + `h=1024` Action，`H=16/32`） | `BF16`（严格同精度对比 `xinfer` 仅支持 BF16 与 `Stock IREE` BF16） | `real_checkpoint` | 真实 safetensors 权重 + 动作归一化器（`wall-oss-0.5`） |
| **`wall-oss-1.0-nano`** | Qwen3.5 分段 ViT + `2×2` SpatialMerge + `24L` 混合骨干（`GatedDeltaNet` + 每 4 层 `Qwen3.5 Gated FullAttn`）+ AdaRMS 动作专家（`H=16`） | `BF16`、区间门控 `MXFP8 1×32` / `NVFP4` | `exact_arch_synthetic` | 精确 Qwen3.5 混合架构纯 PyTorch 模型（`wall_oss_10_nano.py`） |
| **`gr00t`**（`N1.7`） | Cosmos-Reason2-2B ViT + Merger + 28 层骨干（`h=2048`，`8Q/2KV`）+ DiT 交叉注意力动作头（`H=40`） | `BF16`、区间门控 `MXFP8 1×32` / `NVFP4` 混合 | `hybrid_real_backbone_synthetic_head` | 真实 `Cosmos-Reason2-2B` safetensors 主干 + `Gr00t` DiT 动作头（`gr00t_n17.py`） |
| **`pi-0.5`** | SigLIP `27L`（`h=1152`）+ Gemma-2B `18L`（`8Q/1KV`，`d=256`，`GeGLU`）+ Gemma-300M `18L` AdaRMS 动作专家（`H=10`） | `BF16`、区间门控 `MXFP8 1×32` / `NVFP4` 混合 | `exact_arch_synthetic` | 精确 SigLIP+Gemma 双专家纯 PyTorch 模型（`pi05.py`） |

*（仓库另包含第 5 个未参与设计的纯 PyTorch 黑盒模型 `synthetic-fifth` / `SyntheticDualFlowVLA`，用于端到端验证编译器零特化泛化能力。）*

---

## 3. C++ IREE 架构与核心不变量

### 3.1 C++ MLIR 方言、Pass 管线、代价模型与 CUDA HAL

```text
纯 PyTorch 模型前端 (python/laser_vla_models/) ──[iree-turbine / export_vla_mlir.py]──► .torch.mlir + .irpa
        │
        ▼
IREE C++ 编译器 (compiler/src/iree/compiler/Dialect/LaserVLA/ + Pipelines/)
  ├── IR/ (TableGen ODS): 4 个协同方言 (vla, laser_sched, laser_state, laser_hal)
  │                       4 个 OpInterface (VlaOpContract, LaserSchedulable, LaserStateHazard, LaserHalCandidate)
  ├── Transforms/:        VlaStructureLiftPass, LaserConstantFoldPass, LicmVlaPass, StateLiftPass,
  │                       StageFusionPass, QuantDomainPass, KernelCandidateSearchPass, MegaKernelLiftPass,
  │                       OuterDesPlannerPass, FormalVerifierPass, PdlCascadePass, LowerLaserHalPass,
  │                       LaserPrepareStreamCmdPass, LaserArenaEmplacePass, LaserHalCmdRewritePass
  └── CostModel/:         BlackwellCostModel (sm_120 Roofline + L2 悬崖), KernelProvenanceRegistry,
                          DesPlanner (四通道 DES + 向量时钟裁剪), StaticArenaPacker, FormalVerifier
        │
        ▼  iree-compile --iree-laser-vla-enable=true  (独立 Pass 调试工具: laser-vla-opt)
整图 .vmfb + .irpa + ExecutionPlan JSON
        │
        ▼  纯 C++ 运行时 (tools/laser_vla_run/ + hal/drivers/cuda/laser_vla/ + csrc/)
  ├── Path A (device_only):      LLVMGPU hal.executable.source -> hal.command_buffer.dispatch
  ├── Path B (host_assisted):    vm.import @laser_hal.* -> iree_laser_hal_module -> liblaser_hal_sm120.so
  └── 确定性执行引擎:              4 通道 HalRuntime (IO/Decode/Compute/Action), StaticArenas (cudaMalloc=0),
                                 MirroredRingBuffer (O(1) 回滚), ZeroCopyChannel, 整图 CUgraphExec 捕获
```

![Laser-VLA 分层编译器架构](laser_vla/assets/vla_layered_compiler.svg)

### 3.2 源码布局与提交历史

编译器以 [IREE `28336c8bc0d7`](https://github.com/iree-org/iree/commit/28336c8bc0d7a3f0136eaf2afacf04693f84ca13) 为基线。11 个提交按开发顺序覆盖以下组件。仓库根目录是 IREE 源码树，`laser_vla/` 包含独立的 HAL 库、PyTorch 适配器、测试和实测数据。

| 提交 | 改动内容 |
| --- | --- |
| [`59fddfa21d`](https://github.com/zhaosiying12138/Laser-VLA/commit/59fddfa21dc32e2f5ae35b1bfa25d19604a76665) | MLIR 方言、ODS 接口和 VM 导入 |
| [`97a9798156`](https://github.com/zhaosiying12138/Laser-VLA/commit/97a9798156f03ebae96bf4853690e7b9a00bf9e0) | 结构提升和常量折叠 |
| [`dd2f77e663`](https://github.com/zhaosiying12138/Laser-VLA/commit/dd2f77e663540d63192d7e441ec20ea899f8baf2) | 循环不变量外提和 Flow 优化 |
| [`8dcf3ea72f`](https://github.com/zhaosiying12138/Laser-VLA/commit/8dcf3ea72f2ccde1ad11cc328ada0072ae9c4ff6) | 持久状态与读写依赖跟踪 |
| [`0f88179471`](https://github.com/zhaosiying12138/Laser-VLA/commit/0f88179471e7dee16f11747e6f38b3f30d3add71) | 阶段划分与融合 |
| [`5c04f4d441`](https://github.com/zhaosiying12138/Laser-VLA/commit/5c04f4d441979e3cd880ee33be18b59d3bf9f1b4) | 量化域和精度选择 |
| [`35a3260723`](https://github.com/zhaosiying12138/Laser-VLA/commit/35a3260723498739df10da5bd1874f1816dca761) | 代价模型、内核搜索及融合 |
| [`bfecc0abde`](https://github.com/zhaosiying12138/Laser-VLA/commit/bfecc0abde0a40518f2b59e42edb42d3e82fd34e) | DES 调度、静态内存池和验证 |
| [`f0a696ba41`](https://github.com/zhaosiying12138/Laser-VLA/commit/f0a696ba418e76166f9cfb7577598317a9b513d4) | PDL 和 HAL 降级 |
| [`82507d7fdb`](https://github.com/zhaosiying12138/Laser-VLA/commit/82507d7fdb767a12f0a79d87e8816ba811737462) | Stream 和 HAL 命令重写 |
| [`a61e6f54f7`](https://github.com/zhaosiying12138/Laser-VLA/commit/a61e6f54f75723999dc8b6ad6f44f5d870f9a05d) | CUDA 运行时、编译选项及命令行工具 |

### 3.3 严格零模型特化编译器不变量

- **自动化 AST + 正则门禁（`scripts/verify_model_agnostic.py`）**：扫描 `Dialect/LaserVLA/`、`Pipelines/`、`Tools/`、`hal/drivers/cuda/laser_vla/`、`tools/laser_vla_opt/`、`tools/laser_vla_run/`、`csrc/`、`scripts/export_vla_mlir.py` 及 `python/laser_vla_models/common.py` 下的全部源文件。严禁出现任何模型检查点名称（`wall_oss`、`gr00t`、`pi05`、`nano`、`cosmos`、`siglip`、`gemma`、`qwen`、`deepstack` 等）或按模型名分支的逻辑。
- **解析 `CUgraphExec + PDL` 派发拐点物理边界与预算控制**：在 RTX 5090 Laptop `sm_120` 上对图节点数 `N = 1..10,000` 执行全范围实测扫描（`artifacts/dispatch_knee_sm120.json`），测得单节点发射开销为 `tau_node = 0.652..2.361 us`（`PDL=off`）与 `tau_pdl = 0.355..1.998 us`（`PDL=on`），明确确立 `300..1,200` 节点的黄金甜点区间与 `1,500` 节点拐点阈值。借助通用 C++ 展开循环重折叠（`VlaStructureLiftPass`）、QKV+RoPE+Split / GQA / Action 融合（`LowerLaserHalPass`）及 Tier-2 逐元素/切片/转置融合，全模型均收敛至预算上限之内（`pi-0.5 <= 1,200`、`wall-oss-0.5 <= 1,150`、`wall-oss-1.0-nano <= 1,000`、`gr00t <= 850`），且满足 `iree_llvmgpu_ptx_dispatches == 0` 与 `unfused_beneficial_ops == 0`。

![Laser-VLA 统一 IR 抽象](laser_vla/assets/vla_unified_ir.svg)

---

## 4. 跨框架微算子归一化、原生 CUTLASS SM120a 与来源说明

Laser-VLA 从 **`ApxInf`**、**`xinfer`**、**`FlashRT`**、**`FLA`**、**`NVIDIA CUTLASS`** 与 **`cuBLASLt`** 提取高性能 SM120 微算子，剥离其中全部模型名与离线 `SHAPES` 查找表，统一注册至 `KernelProvenanceRegistry.cpp` 与 `csrc/third_party_attr/MANIFEST.json`。对于复用内核与上游 LLVMGPU 代码生成未最优覆盖的小中批量形状（涵盖 `1 <= M <= 64` 尤其是 `13 <= M <= 64` 区间的 `m16_mma_*` Tensor Core `m16n8k16` 16 行 M-Tiling 与 `hal_runtime.cpp` 精确路由）及融合模式（如 `AdaLN -> SwiGLU`、QKV+RoPE+Split、残差-归一化-量化融合），`csrc/kernels/cutlass_sm120_uncovered.cu` 与 `csrc/kernels/mxfp8_epilogue_gemm.cu` 提供了原生 `sm_120a` `cute::SM120_16x8x32_TN` / `SM120_16x8x64_TN_VS` CUTLASS 与 Tensor Core 核函数，与跨框架核函数在同一二维帕累托前沿（每子图 `<= 3` 候选）上竞争选型。所有通过 `launch_with_pdl(..., enable_pdl=1)` 启动的内核均在读取前驱输出前调用 `pdl_wait()`（`cudaGridDependencySynchronize()`），并在输出就绪后调用 `pdl_trigger()`（`cudaTriggerProgrammaticLaunchCompletion()`）；配合确定性 `cublasLt` 启发式缓存与无原子争用归约，确保 `run1 == run2` 比特级可重复执行。

下表列出部分内核的来源记录。完整条目、许可和来源核对限制见[内核清单](laser_vla/csrc/third_party_attr/MANIFEST.json)和[第三方声明](THIRD_PARTY_NOTICES.md)。

| `kernel_id` | 溯源类别 | 上游仓库与记录版本 | 原始文件与符号 | 本地实现文件 | 开源协议 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `apxinf_segmented_attn_l0` | `reused_kernel` | [`infinigence/ApxInf`](https://github.com/infinigence/ApxInf.git) (`b6f0d9036d73`) | `crates/apxinf-cuda-new/native/kernels/custom/attention.cuh` (`segmented_attention_kernel`) | `csrc/kernels/flash_attn_split_kv.cu` | Apache-2.0 |
| `laser_flash_attn_split_kv_sm120` | `adapted_pattern` | [`infinigence/ApxInf`](https://github.com/infinigence/ApxInf.git) (`b6f0d9036d73`) | `crates/apxinf-cuda-new/native/kernels/custom/attention.cuh` (`attention_scores_softmax`) | `csrc/kernels/flash_attn_split_kv.cu` | Apache-2.0 |
| `laser_mxfp8_epilogue_gemm_sm120` | `adapted_pattern` | [`infinigence/ApxInf`](https://github.com/infinigence/ApxInf.git) (`b6f0d9036d73`) | `custom/gemm.cuh;nvfp4_weight_gemv.cu` (`finish;dequantize_i8_bf16`) | `csrc/kernels/mxfp8_epilogue_gemm.cu` | Apache-2.0 |
| `laser_nvfp4_epilogue_gemm_sm120` | `adapted_pattern` | [`LiangSu8899/FlashRT`](https://github.com/LiangSu8899/FlashRT.git) (`a4b9e4aa5938`) + [`NVIDIA/cutlass`](https://github.com/NVIDIA/cutlass.git) (`da5e086dab31`) | `fp4_w4a4_mma_sm120.cu;motus_bf16_rms_silu_quant_nvfp4_sm120.cu` (`fp32_to_e2m1;SM120_16x8x64_TN_VS`) | `csrc/kernels/mxfp8_epilogue_gemm.cu` | Apache-2.0 / BSD-3-Clause |
| `laser_cutlass_sm120_uncovered_gemm` | `adapted_pattern` | [`NVIDIA/cutlass`](https://github.com/NVIDIA/cutlass.git) (`da5e086dab31`) | `sm120_blockscaled_mma_tma.hpp;cute/arch/mma_sm120.hpp` (`CollectiveMma;SM120_16x8x32_TN`) | `csrc/kernels/cutlass_sm120_uncovered.cu` | BSD-3-Clause |
| `xinfer_smallm_tma_gemm_sm120` | `adapted_pattern` | [`X-Square-Robot/xinfer`](https://github.com/X-Square-Robot/xinfer.git) (`e516c5ea7ed9`) | `gemm_sm120.py;tile_mxfp8_sm120.cu` (`smallm_bf16_sm120;streamk_bf16_sm120`) | `csrc/kernels/mxfp8_epilogue_gemm.cu` | Apache-2.0 |
| `cublaslt_bf16_tc` | `vendor_library` | `NVIDIA cuBLASLt` (`cuda-13.3`) | `cublasLt.h` (`cublasLtMatmul`) | 厂商库调度基线 | NVIDIA-EULA |
| `laser_gated_deltanet_rec_sm120` | `adapted_pattern` | [`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention.git) (`07ca1e49ef6c`) | `fla/ops/gated_delta_rule/{fused_recurrent,chunk}.py` | `csrc/kernels/gated_deltanet_rec.cu` | MIT |
| `flashrt_pdl_fused_step_sm120` | `adapted_pattern` | [`LiangSu8899/FlashRT`](https://github.com/LiangSu8899/FlashRT.git) (`a4b9e4aa5938`) | `csrc/kernels/pdl_launch.cuh;action_ffn_megakernel_v6t_sm120.cu` | `csrc/kernels/action_megakernel_pdl.cu` | Apache-2.0 |
| `laser_action_megakernel_pdl_sm120` | `original_laser_vla` | `laser-vla-local` (`phase2-sm120`) | `csrc/kernels/action_megakernel_pdl.cu` | `csrc/kernels/action_megakernel_pdl.cu` | Apache-2.0 |
| `laser_uint8_image_pack_sm120` | `original_laser_vla` | `laser-vla-local` (`phase2-sm120`) | `csrc/kernels/uint8_image_pack.cu` | `csrc/kernels/uint8_image_pack.cu` | Apache-2.0 |
| `iree_stock_linalg_sm120` | `iree_stock` | [`iree-org/iree`](https://github.com/iree-org/iree.git) (`28336c8bc0d7`) | `iree/compiler/Dialect/HAL` (`linalg_matmul_sm120`) | IREE 默认代码生成路径 | Apache-2.0 |

![跨引擎微算子归一化与 SM120 Pareto 前沿](laser_vla/assets/bench_pareto_frontier.svg)

---

## 5. 纯 PyTorch 端到端编译实战（`wall-oss-1.0-nano`）

模型作者只需编写**标准、地道的纯 PyTorch 代码**，无需嵌入任何流标记、内存偏移或编译提示。以 `python/laser_vla_models/wall_oss_10_nano.py` 中的 `WallOss10NanoModule` 为例：

1. **`_SegmentedViTBlock`（24 层完整规模 / 2 层精简规模）**：`Conv2d` Patch 嵌入 + 2D RoPE + SDPA + tanh-GELU MLP，接 `2×2` 空间归并（`merger_proj`）。
2. **24 层 Qwen3.5 混合主干**：
   - **18 层 `_GatedDeltaNetBlock`**（`(idx + 1) % 4 != 0`）：L2 归一化 `q, k`、对数衰减 `g = -softplus(g_proj(h))`、更新门 `beta = sigmoid(b_proj(h))` 与线性递归状态矩阵 `S_t`。
   - **6 层 `_Qwen35GatedFullAttnBlock`**（每 4 层 1 层）：QK-RMSNorm、`8Q/2KV` GQA、部分 RoPE（`64`）、Sigmoid 输出门控与 SwiGLU FFN，导出 `(k, v)` Prefix 缓存。
3. **`_AdaRMSActionBlock` 欧拉流匹配动作求解器（`H=16`，`action_dim=26`）**：跳过 DeltaNet 层，直接交叉读取 6 层 `full_attn` 导出的 Prefix KV 执行迭代去噪。

![wall-oss-1.0-nano 纯 PyTorch 计算图与端到端编译映射](laser_vla/assets/vla_nano_compute_graph.svg)

### 端到端执行流程：纯 PyTorch → MLIR → C++ `iree-compile` → C++ `laser-vla-run`

请先按第 6 节构建工具。示例使用完整规模的合成模型，批量大小为 1。在 `laser_vla/` 下运行，并将 `TURBINE_PYTHON` 设为导出环境中的 Python 可执行文件。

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

# 1. 通过 iree-turbine 将纯 PyTorch wall-oss-1.0-nano 导出为 MLIR 与外部化 .irpa 参数归档
"$TURBINE_PYTHON" scripts/export_vla_mlir.py \
  --models wall-oss-1.0-nano --scale full --batch-sizes 1 --formats both \
  --out-dir artifacts/mlir --irpa-dir artifacts/irpa --verify-eager --verify-iree

# 2. （可选）使用 laser-vla-opt 独立检查 Laser-VLA C++ MLIR 优化 Pass
./build/iree/tools/laser_vla_opt/laser-vla-opt artifacts/mlir/wall_oss_1_0_nano_full_B1.linalg.mlir \
  --laser-vla-stage-fusion -o build/nano/wall_oss_nano_opt.mlir

# 3. 使用修改后的 C++ iree-compile 整图编译生成 .vmfb 与 ExecutionPlan JSON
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

# 4. 在纯 C++ laser-vla-run 中整图执行 .vmfb + .irpa（steady_state_malloc_count == 0）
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

*（注：若直接编译 `.torch.mlir` 请传入 `--iree-input-type=torch`；若输入已完成前置规范化的 `.linalg.mlir` 则传入 `--iree-input-type=none`。在编译管线内部，`VlaStructureLiftPass` 通用提升展开的 `GatedDeltaNet` 线性递归与迭代求解步，`LicmVlaPass` 将 ViT 与 24 层 Prefix KV 缓存外提至 `MultiReaderSlot`，`QuantDomainPass` 将 `w4a4Ok` 扩展至 `N >= K` 且 `min(N, K) >= 1024` 并让迭代多步小 `M` 敏感投影驻留 `MXFP8`（确保相对真值 FP32 `bundle.module.float()` 达到 `cos >= 0.995`），`LowerLaserHalPass` 通用融合 GQA/RoPE/Action 算子并保证 `iree_llvmgpu_ptx_dispatches == 0`。）*

---

## 6. 可复现编译、验证与模型运行命令

### 第一步：硬件与工具链环境

- **实测 GPU**：NVIDIA GeForce RTX 5090 Laptop GPU（`sm_120`，82 SMs，64 MiB L2，`24,463 MiB` GDDR7，`896 GB/s`），CUDA Toolkit `13.3`（`V13.3.73`），Driver `610.74`。
- **编译器工具链**：`clang-21` / `clang++-21`、`nvcc` 13.3、`cmake >= 3.24`、`ninja`、`lld`、`ccache`、Python 3.12（`.venv` 负责测试与基准驱动，`TURBINE_PYTHON` 提供 `iree-turbine`）。

HAL 需要 ApxInf 自定义内核头文件和 CUTLASS 头文件，包括 CUTLASS 的工具头文件。`APXINF_CUSTOM_INC` 和 `CUTLASS_INC` 分别指向这两个头文件目录。示例假设仓库同级存在 `vla_baselines/ApxInf/`，可通过 `LASER_VLA_BASELINES_ROOT` 指定其他位置。

`dev` 依赖组只安装基础测试依赖。模型导出还需要 PyTorch、`iree-turbine`、IREE Python 编译器和运行时，以及对应模型的依赖。将 `TURBINE_PYTHON` 指向装好这些依赖的解释器。真实权重需另行准备，MLIR、IRPA 和 VMFB 文件需在本地生成。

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

### 第二步：编译纯 C++ SM120a HAL（`liblaser_hal_sm120.so`）与 IREE 编译器/运行时

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:${PWD}/build:${LD_LIBRARY_PATH:-}

# 1. 编译纯 C++/CUDA SM120a HAL 库与 C++ 单元测试程序
CMAKE_BUILD_PARALLEL_LEVEL=4 MAX_JOBS=4 APXINF_NVCC_PARALLELISM=4 CARGO_BUILD_JOBS=4 \
  bash scripts/build_hal.sh -DLASER_BUILD_TESTS=OFF \
    -DAPXINF_CUSTOM_INC="$APXINF_CUSTOM_INC" -DCUTLASS_INC="$CUTLASS_INC"
cmake -S . -B build/cmake_tmp -DLASER_BUILD_TESTS=ON
CMAKE_BUILD_PARALLEL_LEVEL=4 MAX_JOBS=4 \
  cmake --build build/cmake_tmp --target test_laser_hal_cpp -j 4

# 2. 配置并编译C++ IREE + LaserVLA 方言、Pass、laser-vla-opt 与 laser-vla-run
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

### 第三步：运行零特化门禁、C++ HAL 测试与全套 Pytest 验收

完整测试依赖 CUDA、已编译的工具、对应权重和导出模型输入。文档检查和模型无关性检查可独立运行。

```bash
# 1. 校验 C++ 编译器、HAL 与 csrc/ 中零模型特化词元或分支
.venv/bin/python scripts/verify_model_agnostic.py

# 2. 检查双语 README 和 SVG 配图
.venv/bin/python -m pytest -q tests/test_public_docs.py

# 3. 运行 C++ HAL 单元测试与 laser-vla-run 内置确定性自检
./build/csrc/tests/test_laser_hal_cpp
./build/iree/tools/laser-vla-run --verify_runtime_selftest --json_out=artifacts/runtime_selftest.json

# 4. 运行完整 pytest 验收测试集（ODS、Pass、溯源、DES/Verifier、4+1 模型对齐、文档门禁）
LD_LIBRARY_PATH=/usr/lib/wsl/lib:${PWD}/build:${LD_LIBRARY_PATH:-} .venv/bin/pytest -q
```

### 第四步：导出、实测基线与生成完整 RTX 5090 基准图表

要运行实测对比，请在 `LASER_VLA_BASELINES_ROOT` 下准备 `xinfer`、`FlashRT` 和 `ApxInf` 源码。根据 `scripts/bench_live_baselines.py` 使用的模型目录结构配置 `LASER_VLA_CODEBASE`，并将 `LASER_VLA_SCRATCH` 指向可写临时目录。下列脚本会覆盖本地基准 JSON 和图表。

```bash
# 1. 导出全部 4+1 纯 PyTorch 模型 MLIR 与 .irpa 参数归档
"$TURBINE_PYTHON" scripts/export_vla_mlir.py \
  --models all --scale both --batch-sizes 1 --formats both \
  --out-dir artifacts/mlir --irpa-dir artifacts/irpa --verify-eager --verify-iree

# 2. 串行实测本地 sm_120 最强专用 SOTA 基线与 Stock IREE
.venv/bin/python scripts/bench_live_baselines.py --out artifacts/baselines_live_sm120.json

# 3. 运行 Laser-VLA RTX 5090 双模式基准（Fair PDL=off 与 Full +PDL）与消融矩阵
.venv/bin/python scripts/run_rtx5090_benchmarks.py --mode both --out artifacts/benchmark_sm120.json
.venv/bin/python scripts/run_pre_post_ablations.py --out artifacts/ablation_results.json

# 4. 严格依据最终 JSON 产物重绘基准对比 SVG 图表
.venv/bin/python scripts/generate_bench_svgs.py \
  --bench artifacts/benchmark_sm120.json \
  --ablation artifacts/ablation_results.json \
  --pareto artifacts/pareto_microkernel_sweep.json \
  --out-dir assets --strict
```

---

## 7. 评测方法论与 SOTA 实验结果

### 7.1 精简 SOTA 对标准则与双层公平性协议

基准脚本以 Stock IREE 为编译器基线，针对每个模型和精度选择适用的最强专用引擎，省略不适用的模式。两个 Wall-OSS 模型采用 `xinfer`，`gr00t` 和 `pi-0.5` 采用 `ApxInf` 和 `FlashRT`。对 `wall-oss-0.5`，本次采用的 `xinfer` 入口 `WallOSS05.from_checkpoint` 仅支持 BF16。

通用编译器泛化能力与逐模型硬连线单体引擎各有取舍。Laser-VLA 在多个模型间共享优化流程，专用引擎可针对固定形状和特定模型融合算子。下表中两种路线各有更快的场景。

- **Tier 1** 关闭程序化依赖发射（`PDL=OFF`），按精度类别记录对应基线。
- **Tier 2** 在 Laser-VLA 中启用 PDL，记录完整配置。各引擎的混合量化策略可能不同，`gr00t` 两档结果的精度也不同。
- 数值测试将输出与浮点参考结果比较，并检查重复执行的一致性。余弦相似度目标为 `0.995`。

![同约束公平机制对比 (PDL=OFF)](laser_vla/assets/bench_fair_matched_sota.svg)
![全栈极限 SOTA 对比 (+PDL)](laser_vla/assets/bench_fullstack_sota.svg)

### 7.2 真机参数化 RTC 截止时间（`D_max`）与 `30 fps` / `60 fps` 容量 `N*`

实时分块控制（RTC）的截止时间 $D_{\max}$ 取决于相机频率 $f_{\mathrm{cam}}$、动作视野 $H$、每次请求执行的步数 $K_{\mathrm{exec}}$、控制周期 $\Delta t_{\mathrm{act}}$ 和 RTC 通信预留时间 $T_{\mathrm{rtc}}$。两个时间窗口中较短的一个决定截止时间。

```math
D_{\max}(f_{\mathrm{cam}}, H, K_{\mathrm{exec}}, T_{\mathrm{rtc}}, \Delta t_{\mathrm{act}}) = \min\left(
  K_{\mathrm{exec}} \cdot \Delta t_{\mathrm{act}} - T_{\mathrm{rtc}},
  \;(H - K_{\mathrm{exec}}) \cdot \Delta t_{\mathrm{act}} - T_{\mathrm{rtc}}
\right)
```

并发容量 $N^{\ast}$ 是同时满足 P90 和 P95 延迟约束，且峰值显存不超过 24,463 MiB 的最大机器人数量。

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

- **Profile A — 标准 `30 fps`（`f_cam = 30.0 Hz`, `T_rtc = 10.0 ms`）**：`D_max = 110.00 ms`（`wall-oss-0.5` / `wall-oss-1.0-nano`）、`150.00 ms`（`gr00t`）、`123.33 ms`（`pi-0.5`）。
- **Profile B — 生产级 `60 fps`（`f_cam = 60.0 Hz`, `T_rtc = 8.0 ms`）**：`D_max = 75.33 ms`（`wall-oss-0.5` / `wall-oss-1.0-nano`）、`92.00 ms`（`gr00t`）、`42.00 ms`（`pi-0.5`）。

Laser-VLA 采用静态批量 `B = N`，异步 `xinfer` 引擎采用多个并发槽位。`FlashRT` 和 `ApxInf` 的单路模式标为 **N/A（仅单路 B=1）**。

![真机参数化 RTC D_max 与 P90/P95 多机容量 N*](laser_vla/assets/bench_rtc_n_star_capacity.svg)

### 7.3 RTX 5090 Laptop GPU 上的 B=1 记录

下表取自 **2026 年 12 月 31 日** 的 [benchmark_sm120.json](laser_vla/artifacts/benchmark_sm120.json)。每个延迟单元格依次列出 Laser-VLA 的 P50 / P90 / P95，括号内为对应基线的 P50，单位均为毫秒。`N*` 表示 Laser-VLA 在 30 / 60 fps 下的并发容量。这组历史数据早于后续源码改动。

| 模型 | 对比引擎 | Tier 1，关闭 PDL（毫秒） | Tier 2，开启 PDL（毫秒） | N* | Tier 2 余弦相似度 |
| --- | --- | --- | --- | --- | --- |
| `wall-oss-0.5` | xinfer | `bf16` 33.03 / 33.70 / 33.78 (37.70) | `bf16` 32.93 / 33.37 / 33.58 (37.70) | 2 / 2 | 0.999990 |
| `wall-oss-1.0-nano` | xinfer | `nvfp4_mixed` 12.40 / 12.55 / 12.55 (13.56) | `nvfp4_mixed` 12.42 / 12.59 / 12.61 (13.56) | 8 / 4 | 0.995340 |
| `gr00t` | FlashRT | `mxfp8` 19.30 / 20.61 / 21.41 (14.97) | `nvfp4_mixed` 19.30 / 20.78 / 21.46 (10.00) | 1 / 1 | 0.995069 |
| `pi-0.5` | FlashRT | `nvfp4_mixed` 27.97 / 28.34 / 28.58 (14.71) | `nvfp4_mixed` 26.79 / 27.19 / 27.23 (10.34) | 2 / 1 | 0.996590 |

[实测基线记录](laser_vla/artifacts/baselines_live_sm120.json)还提供以下 BF16 P50 延迟，单位为毫秒。

| 模型 | Stock IREE BF16 | ApxInf BF16 |
| --- | ---: | ---: |
| `wall-oss-0.5` | 109.51 | — |
| `wall-oss-1.0-nano` | 135.24 | — |
| `gr00t` | 75.34 | 27.09 |
| `pi-0.5` | 178.64 | 49.28 |

四个模型的 Tier 2 记录均显示稳态内存分配次数为零，DES 预测误差为 18.665% 至 29.678%。具体配置及测量范围见[消融结果](laser_vla/artifacts/ablation_results.json)、[跨范式测量](laser_vla/artifacts/cross_paradigm_sm120.json)和[内核扫描结果](laser_vla/artifacts/pareto_microkernel_sweep.json)。

![五步量化消融瀑布](laser_vla/assets/bench_ablation_waterfall.svg)
![分阶段耗时拆解与峰值显存](laser_vla/assets/bench_stage_breakdown_vram.svg)

---

## 8. 物理差距诊断与下一阶段演进路线图

实测结果提示可从内核启动、阶段划分和存储访问三个方面继续优化。

1. 减少 `hal.command_buffer.dispatch` 与外部 HAL 命令之间的中间写回。
2. 在数据依赖允许时融合残差相加、RMS 归一化和量化。
3. 根据可用 SM 数量和 L2 容量选择常驻网格大小和分块方式。
4. 在 LLVMGPU 中直接生成适用于 SM120 的 warp 级 `mma.sync.aligned.kind::mxf4nvf4.block_scale` 及共享内存 TMA 传输。`ThorInfer` 的目标架构支持 `tcgen05` 和张量内存，迁移到 SM120 需要调整相应内核。

---

## 9. 相关工作与跨范式定位

所比较的专用引擎包括 `FlashRT-PAI`（arXiv:2610.24349）、`xinfer` 和 `ApxInf`。[跨范式数据](laser_vla/artifacts/cross_paradigm_sm120.json)还列出其他执行环境。每条记录包含引擎、模型、精度和测量状态，比较前需核对计时范围及输入配置。

---

## 开源许可与致谢

Laser-VLA 采用 [GNU 通用公共许可证第 3 版或更高版本](LICENSE)（`GPL-3.0-or-later`）。已有文件的许可和版权声明继续有效。各组件的许可与署名详见 [IREE 许可证及 LLVM 例外条款](LICENSES/IREE.txt)和[第三方声明](THIRD_PARTY_NOTICES.md)。
