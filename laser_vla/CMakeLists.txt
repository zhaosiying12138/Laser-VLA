cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_C_COMPILER)
  set(CMAKE_C_COMPILER "/usr/bin/clang-21" CACHE FILEPATH "" FORCE)
endif()
if(NOT DEFINED CMAKE_CXX_COMPILER)
  set(CMAKE_CXX_COMPILER "/usr/bin/clang++-21" CACHE FILEPATH "" FORCE)
endif()
if(NOT DEFINED CMAKE_CUDA_COMPILER)
  set(CMAKE_CUDA_COMPILER "/usr/local/cuda-13.3/bin/nvcc" CACHE FILEPATH "" FORCE)
endif()
if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER)
  set(CMAKE_CUDA_HOST_COMPILER "/usr/bin/clang-21" CACHE FILEPATH "" FORCE)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "120a" CACHE STRING "" FORCE)
endif()

project(laser_hal_sm120 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(CUDAToolkit REQUIRED)

set(APXINF_CUSTOM_INC
  "${CMAKE_CURRENT_SOURCE_DIR}/../../vla_baselines/ApxInf/crates/apxinf-cuda-new/native/kernels/custom"
  CACHE PATH "Path to ApxInf custom CUDA kernel headers"
)

set(_DEFAULT_CUTLASS_INC
  "${CMAKE_CURRENT_SOURCE_DIR}/../../vla_baselines/ApxInf/crates/apxinf-cuda-new/native/kernels/cutlass/include"
)
if(NOT EXISTS "${_DEFAULT_CUTLASS_INC}")
  set(_DEFAULT_CUTLASS_INC "${CMAKE_CURRENT_SOURCE_DIR}/../../vla_baselines/FlashRT/third_party/cutlass/include")
endif()
set(CUTLASS_INC
  "${_DEFAULT_CUTLASS_INC}"
  CACHE PATH "Path to CUTLASS include directory"
)

set(LASER_BUILD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/build")

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/csrc/CMakeLists.txt")
  add_subdirectory(csrc)
endif()

set(LASER_CUDA_KERNELS
  csrc/kernels/mxfp8_epilogue_gemm.cu
  csrc/kernels/cutlass_sm120_uncovered.cu
  csrc/kernels/flash_attn_split_kv.cu
  csrc/kernels/gated_deltanet_rec.cu
  csrc/kernels/action_megakernel_pdl.cu
  csrc/kernels/uint8_image_pack.cu
  csrc/kernels/curated_gemm_sm120.cu
  csrc/kernels/curated_attn_gdn_sm120.cu
  csrc/kernels/curated_epilogue_sm120.cu
)

set(LASER_RUNTIME_SRCS
  csrc/runtime/hal_runtime.cpp
  csrc/runtime/mirrored_ring.cpp
  csrc/runtime/static_arenas.cpp
  csrc/runtime/data_bus.cpp
)

add_library(laser_hal_sm120 SHARED
  ${LASER_CUDA_KERNELS}
  ${LASER_RUNTIME_SRCS}
)

target_include_directories(laser_hal_sm120
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/include"
  PRIVATE
    "${APXINF_CUSTOM_INC}"
    "${CUTLASS_INC}"
    "${CUDAToolkit_INCLUDE_DIRS}"
)

set_target_properties(laser_hal_sm120 PROPERTIES
  CUDA_ARCHITECTURES "120a"
  CUDA_SEPARABLE_COMPILATION OFF
  LIBRARY_OUTPUT_DIRECTORY "${LASER_BUILD_DIR}"
  RUNTIME_OUTPUT_DIRECTORY "${LASER_BUILD_DIR}"
  BUILD_RPATH "$ORIGIN"
  INSTALL_RPATH "$ORIGIN"
)

target_compile_options(laser_hal_sm120 PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3;--use_fast_math;--expt-relaxed-constexpr;-ccbin=/usr/bin/clang-21>
  $<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra>
)

target_link_libraries(laser_hal_sm120 PUBLIC CUDA::cudart)
