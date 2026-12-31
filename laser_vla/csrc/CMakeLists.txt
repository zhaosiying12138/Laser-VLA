cmake_minimum_required(VERSION 3.24)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(laser_hal_c_api_standalone LANGUAGES CXX CUDA)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  find_package(CUDAToolkit REQUIRED)
endif()

set(_LASER_ARCHIVE_OUT "${CMAKE_BINARY_DIR}")
if(DEFINED LASER_BUILD_DIR)
  set(_LASER_ARCHIVE_OUT "${LASER_BUILD_DIR}")
endif()

add_library(laser_hal_c_api STATIC
  runtime/laser_hal_c_api.cpp
)

target_include_directories(laser_hal_c_api
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CUDAToolkit_INCLUDE_DIRS}"
)

target_compile_options(laser_hal_c_api PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra>
)

set_target_properties(laser_hal_c_api PROPERTIES
  ARCHIVE_OUTPUT_DIRECTORY "${_LASER_ARCHIVE_OUT}"
  POSITION_INDEPENDENT_CODE ON
)

option(LASER_BUILD_TESTS "Build Laser-VLA C++ HAL tests when csrc/tests exists" ON)
if(LASER_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
  add_subdirectory(tests)
endif()

if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}"
    CALL target_include_directories laser_hal_sm120 PRIVATE
      "${CUTLASS_INC}/../tools/util/include")
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}"
    CALL target_sources laser_hal_sm120 PRIVATE
      "${CMAKE_SOURCE_DIR}/csrc/kernels/compensated_sm120.cu"
      "${CMAKE_SOURCE_DIR}/csrc/kernels/fused_sm120_ops.cu"
      "${CMAKE_SOURCE_DIR}/csrc/kernels/generic_sm120_ops.cu"
      "${CMAKE_SOURCE_DIR}/csrc/kernels/curated_tma_gemm_sm120.cu")
  cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}"
    CALL target_link_libraries laser_hal_sm120 PUBLIC CUDA::cublasLt)
endif()
