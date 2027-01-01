# Copyright 2026 The Laser-VLA Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

if(NOT IREE_HAL_DRIVER_CUDA)
  return()
endif()
if(NOT LASER_VLA_CSRC_DIR)
  get_filename_component(LASER_VLA_CSRC_DIR
    "${CMAKE_CURRENT_LIST_DIR}/../../../../../../../../csrc" ABSOLUTE)
endif()
if(NOT LASER_VLA_HAL_LIB)
  get_filename_component(LASER_VLA_HAL_LIB
    "${CMAKE_CURRENT_LIST_DIR}/../../../../../../../../build/liblaser_hal_sm120.so" ABSOLUTE)
endif()
if(NOT EXISTS "${LASER_VLA_CSRC_DIR}/include/laser_hal_c_api.h")
  message(WARNING "LASER_VLA_CSRC_DIR missing include/laser_hal_c_api.h: ${LASER_VLA_CSRC_DIR}")
  return()
endif()
if(NOT EXISTS "${LASER_VLA_HAL_LIB}")
  message(WARNING "LASER_VLA_HAL_LIB missing: ${LASER_VLA_HAL_LIB}")
  return()
endif()

find_package(CUDAToolkit REQUIRED)

# Compile the C API bridge separately WITHOUT IREE_DEFAULT_COPTS because
# iree_copts.cmake sets -fno-exceptions while laser_hal_c_api.cpp catches
# C++ exceptions from liblaser_hal_sm120.so and translates them to status codes.
add_library(laser_hal_c_api_iree STATIC
  "${LASER_VLA_CSRC_DIR}/runtime/laser_hal_c_api.cpp"
)
target_include_directories(laser_hal_c_api_iree
  PUBLIC
    "${LASER_VLA_CSRC_DIR}/include"
  PRIVATE
    "${CUDAToolkit_INCLUDE_DIRS}"
)
target_compile_features(laser_hal_c_api_iree PUBLIC cxx_std_17)
target_compile_options(laser_hal_c_api_iree PRIVATE -O3 -fexceptions -Wall -Wextra)
set_target_properties(laser_hal_c_api_iree PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)
target_link_libraries(laser_hal_c_api_iree PUBLIC "${LASER_VLA_HAL_LIB}" CUDA::cudart)

add_library(iree_hal_drivers_cuda_laser_vla STATIC
  "laser_hal_vm_module.h"
  "laser_hal_vm_module.cc"
)
add_library(iree::hal::drivers::cuda::laser_vla ALIAS iree_hal_drivers_cuda_laser_vla)

target_include_directories(iree_hal_drivers_cuda_laser_vla
  PUBLIC
    "${IREE_SOURCE_DIR}/runtime/src"
    "${LASER_VLA_CSRC_DIR}/include"
  PRIVATE
    "${CUDAToolkit_INCLUDE_DIRS}"
)

target_compile_features(iree_hal_drivers_cuda_laser_vla PUBLIC cxx_std_17)
set_target_properties(iree_hal_drivers_cuda_laser_vla PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)

target_compile_options(iree_hal_drivers_cuda_laser_vla PRIVATE
  ${IREE_DEFAULT_COPTS}
)

target_link_libraries(iree_hal_drivers_cuda_laser_vla
  PUBLIC
    iree::base
    iree::base::internal::json
    iree::hal
    iree::hal::drivers::cuda
    iree::modules::hal::types
    iree::vm
    laser_hal_c_api_iree
)
