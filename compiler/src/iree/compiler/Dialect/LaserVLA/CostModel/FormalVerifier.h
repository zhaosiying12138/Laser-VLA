// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_COMPILER_DIALECT_LASERVLA_COSTMODEL_FORMALVERIFIER_H_
#define IREE_COMPILER_DIALECT_LASERVLA_COSTMODEL_FORMALVERIFIER_H_

#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <string>
#include <vector>

namespace mlir::iree_compiler::IREE::LaserVLA {

struct VerifierReport {
  bool passed = true;
  bool gate1_memory_budget = true;
  bool gate2_raw_causality = true;
  bool gate3_war_waw_safety = true;
  bool gate4_acyclicity = true;
  bool gate5_completeness = true;
  int64_t peak_vram_bytes = 0;
  int64_t vram_budget_bytes = 0;
  std::vector<std::string> violations;
};

class FormalVerifier {
public:
  /// Runs all 4 formal verification gates over `moduleOp`, trapping CE-1..CE-5.
  /// Emits MLIR error diagnostics on `moduleOp` or offending ops on failure.
  static VerifierReport verify(mlir::ModuleOp moduleOp,
                               int64_t defaultVramBudgetBytes,
                               bool emitDiagnostics = true);
};

} // namespace mlir::iree_compiler::IREE::LaserVLA

#endif // IREE_COMPILER_DIALECT_LASERVLA_COSTMODEL_FORMALVERIFIER_H_
