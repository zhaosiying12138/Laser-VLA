#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"

mkdir -p "${BUILD_DIR}"
rm -rf "${BUILD_DIR}/cmake_tmp"

CMAKE_GENERATOR_ARGS=()
if command -v ninja >/dev/null 2>&1; then
  CMAKE_GENERATOR_ARGS=(-G Ninja)
fi

cmake "${CMAKE_GENERATOR_ARGS[@]}" \
  -S "${ROOT_DIR}" \
  -B "${BUILD_DIR}/cmake_tmp" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/clang-21 \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++-21 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/clang-21 \
  -DCMAKE_CUDA_ARCHITECTURES=120a \
  "$@"

cmake --build "${BUILD_DIR}/cmake_tmp" -j"${CMAKE_BUILD_PARALLEL_LEVEL:-4}" --target laser_hal_sm120

echo "Built pure C++ SM120a HAL library in ${BUILD_DIR}:"
ls -la "${BUILD_DIR}"/*.so
