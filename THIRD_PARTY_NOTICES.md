# Laser-VLA licensing and acknowledgments

Laser-VLA as a whole is distributed under the [GNU General Public License](LICENSE), version 3 or, at your option, any later version (`GPL-3.0-or-later`). This is also the default for new Laser-VLA contributions unless a file specifies different terms. Existing license headers, exceptions, copyright notices and third-party terms continue to apply to their respective files and components.

## Compiler and runtime

This source tree extends [IREE at `28336c8bc0d7`](https://github.com/iree-org/iree/tree/28336c8bc0d7a3f0136eaf2afacf04693f84ca13) with Laser-VLA dialects, compiler passes, CUDA HAL support and command-line tools. The [original IREE license](LICENSES/IREE.txt) includes the Apache License 2.0, LLVM exceptions and a separate statement on artwork. Retain the applicable per-file terms, including `Apache-2.0 WITH LLVM-exception`. IREE dependencies and submodules carry their own notices.

## Kernel sources

The [kernel manifest](laser_vla/csrc/third_party_attr/MANIFEST.json) records source paths, symbols, revisions and the relationship between upstream code and Laser-VLA kernels. Local paths beginning with `csrc/` in that manifest are relative to `laser_vla/`. The `ATTRIBUTION` lines in the [CUDA sources](laser_vla/csrc/kernels/) identify individual adaptations. Files with an `AND` expression in their SPDX header carry both sets of terms.

| Component and recorded revision | Use in Laser-VLA | License and notices |
| --- | --- | --- |
| [ApxInf](https://github.com/infinigence/ApxInf/tree/b6f0d9036d7383aa87540570a4cd50ca27c15d4d) | Segmented attention and low-precision GEMM patterns | [Apache-2.0](LICENSES/Apache-2.0.txt) · [NOTICE](LICENSES/ApxInf-NOTICE.txt) |
| [FlashRT](https://github.com/LiangSu8899/FlashRT/tree/a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004) | Attention, GEMM, quantization and dependent launch patterns | [Apache-2.0](LICENSES/Apache-2.0.txt) · [NOTICE](LICENSES/FlashRT-NOTICE.txt) |
| [xinfer](https://github.com/X-Square-Robot/xinfer/tree/e516c5ea7ed9f7c2ffe284034223de67c0d307ca) | Tiled GEMM, attention and normalization patterns | [Apache-2.0](LICENSES/Apache-2.0.txt) · [NOTICE](LICENSES/xinfer-NOTICE.txt) |
| [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass/tree/da5e086dab31d63815acafdac9a9c5893b1c69e2) | C++ and CUDA block-scaled GEMM and MMA patterns | [BSD-3-Clause and upstream scope](LICENSES/CUTLASS.txt) |
| [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention/tree/07ca1e49ef6ca76a7f0dbc8d5ad040ab59434c38) | Gated delta recurrence | [MIT](LICENSES/Flash-Linear-Attention.txt) |

The [NVFP4 GEMV source in ApxInf](https://github.com/infinigence/ApxInf/blob/b6f0d9036d7383aa87540570a4cd50ca27c15d4d/crates/apxinf-cuda-new/native/kernels/custom/nvfp4_weight_gemv.cu) credits TensorRT-Edge-LLM and carries the notice “Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.” under Apache-2.0. The upstream NOTICE files above are reproduced in full and also describe components outside the Laser-VLA kernels.

### Source revision notes

- FlashRT places `nvfp4_skinny_common.cuh` in [`csrc/gemm/fp4/`](https://github.com/LiangSu8899/FlashRT/blob/a4b9e4aa59388bc4370d0e2ef0f0f3bfefa08004/csrc/gemm/fp4/nvfp4_skinny_common.cuh) at the recorded revision. Some historical attribution lines instead use `csrc/kernels/`.
- The recorded xinfer revision identifies the baseline repository. Four names in the kernel metadata refer to local extensions absent from that revision, so their exact upstream provenance cannot be verified from that commit. These names are `tile_nvfp4_sm120.cu`, `tile_nvfp4_sm120_common.cuh`, `nvfp4_norm_quant.cu` and `nvfp4_quant_utils.cuh`.

## External dependencies

NVIDIA CUDA Toolkit and cuBLASLt are external dependencies. Obtain them separately under NVIDIA’s applicable terms. The `NVIDIA-EULA` entry in the manifest records a vendor library call. Model weights, external benchmark engines and their datasets are also subject to their providers’ terms.
