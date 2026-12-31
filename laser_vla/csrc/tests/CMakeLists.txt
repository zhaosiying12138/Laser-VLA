cmake_minimum_required(VERSION 3.24)

set(_LASER_TEST_OUT "${CMAKE_BINARY_DIR}/csrc/tests")
if(DEFINED LASER_BUILD_DIR)
  set(_LASER_TEST_OUT "${LASER_BUILD_DIR}/csrc/tests")
endif()

add_executable(test_laser_hal_cpp
  test_laser_hal_cpp.cpp
)

target_include_directories(test_laser_hal_cpp PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/../include"
  "${CUDAToolkit_INCLUDE_DIRS}"
)

if(TARGET laser_hal_sm120)
  target_link_libraries(test_laser_hal_cpp PRIVATE
    laser_hal_c_api
    laser_hal_sm120
    CUDA::cudart
  )
else()
  find_library(LASER_HAL_SM120_LIB
    NAMES laser_hal_sm120
    PATHS "${_LASER_ARCHIVE_OUT}" "${CMAKE_BINARY_DIR}"
    NO_DEFAULT_PATH
  )
  target_link_libraries(test_laser_hal_cpp PRIVATE
    laser_hal_c_api
    "${LASER_HAL_SM120_LIB}"
    CUDA::cudart
  )
endif()

target_compile_options(test_laser_hal_cpp PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O2;-Wall;-Wextra>
)

set_target_properties(test_laser_hal_cpp PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${_LASER_TEST_OUT}"
  BUILD_RPATH "${_LASER_ARCHIVE_OUT};$ORIGIN;$ORIGIN/../.."
  INSTALL_RPATH "${_LASER_ARCHIVE_OUT};$ORIGIN;$ORIGIN/../.."
)

add_executable(bench_dispatch_knee
  bench_dispatch_knee.cu
)

target_include_directories(bench_dispatch_knee PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/../include"
  "${CUDAToolkit_INCLUDE_DIRS}"
)

target_link_libraries(bench_dispatch_knee PRIVATE
  CUDA::cudart
)

set_target_properties(bench_dispatch_knee PROPERTIES
  LINKER_LANGUAGE CXX
  RUNTIME_OUTPUT_DIRECTORY "${_LASER_TEST_OUT}"
)

add_executable(bench_kernel_candidates bench_kernel_candidates.cpp)
target_include_directories(bench_kernel_candidates PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/../include" "${CUDAToolkit_INCLUDE_DIRS}")
target_link_libraries(bench_kernel_candidates PRIVATE laser_hal_sm120 CUDA::cudart CUDA::cuda_driver)
target_compile_options(bench_kernel_candidates PRIVATE -O3 -Wall -Wextra)
set_target_properties(bench_kernel_candidates PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${_LASER_TEST_OUT}"
  BUILD_RPATH "${_LASER_ARCHIVE_OUT};$ORIGIN;$ORIGIN/../.."
  INSTALL_RPATH "${_LASER_ARCHIVE_OUT};$ORIGIN;$ORIGIN/../..")
