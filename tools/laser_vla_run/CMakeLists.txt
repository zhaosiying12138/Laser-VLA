# Copyright 2026 The Laser-VLA Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

if(NOT IREE_ENABLE_THREADING OR NOT IREE_HAL_DRIVER_CUDA)
  return()
endif()
if(NOT LASER_VLA_CSRC_DIR)
  get_filename_component(LASER_VLA_CSRC_DIR
    "${CMAKE_CURRENT_LIST_DIR}/../../../../csrc" ABSOLUTE)
endif()
if(NOT LASER_VLA_HAL_LIB)
  get_filename_component(LASER_VLA_HAL_LIB
    "${CMAKE_CURRENT_LIST_DIR}/../../../../build/liblaser_hal_sm120.so" ABSOLUTE)
endif()
if(NOT EXISTS "${LASER_VLA_CSRC_DIR}/include/laser_hal_c_api.h" OR NOT EXISTS "${LASER_VLA_HAL_LIB}")
  return()
endif()

find_package(CUDAToolkit REQUIRED)

add_executable(laser-vla-run
  "laser-vla-run-main.cc"
)

target_compile_features(laser-vla-run PRIVATE cxx_std_17)
target_compile_options(laser-vla-run PRIVATE ${IREE_DEFAULT_COPTS})

target_include_directories(laser-vla-run PRIVATE
  "${IREE_SOURCE_DIR}/runtime/src"
  "${IREE_BINARY_DIR}/runtime/src"
  "${LASER_VLA_CSRC_DIR}/include"
  "${CUDAToolkit_INCLUDE_DIRS}"
)

get_filename_component(_LASER_HAL_LIB_DIR "${LASER_VLA_HAL_LIB}" DIRECTORY)
set_target_properties(laser-vla-run PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${IREE_BINARY_DIR}/tools"
  BUILD_RPATH "$ORIGIN;${_LASER_HAL_LIB_DIR}"
  INSTALL_RPATH "$ORIGIN;${_LASER_HAL_LIB_DIR}"
)

target_link_libraries(laser-vla-run PRIVATE
  iree::base
  iree::base::internal::json
  iree::base::tooling::flags
  iree::hal
  iree::hal::drivers::cuda
  iree::hal::drivers::cuda::laser_vla
  iree::io::file_handle
  iree::modules::hal::types
  iree::tooling::context_util
  iree::tooling::device_util
  iree::tooling::function_io
  iree::tooling::function_util
  iree::tooling::process_results
  iree::vm
  iree::vm::bytecode::module
  "${LASER_VLA_HAL_LIB}"
  CUDA::cudart
)
