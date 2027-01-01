# Copyright 2026 The Laser-VLA Authors
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

if(IREE_BUILD_COMPILER)
  iree_cc_binary(
    NAME
      laser-vla-opt
    SRCS
      "laser-vla-opt-main.cc"
    DEPS
      iree::compiler::bindings::c::headers
      iree::compiler::API::Impl
      iree::compiler::Dialect::LaserVLA::CostModel
      iree::compiler::Dialect::HAL::IR::HALDialect
    DATA
      ${IREE_LLD_TARGET}
    HOSTONLY
    SETUP_INSTALL_RPATH
    INSTALL_COMPONENT IREETools-Compiler
  )
endif()
