// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Main entry point for laser-vla-opt, exposing all MLIR, IREE, and Laser-VLA
// ODS dialects (vla, laser_sched, laser_state, laser_hal) and C++ passes.

#include "iree/compiler/Dialect/LaserVLA/CostModel/KernelProvenanceRegistry.h"
#include "iree/compiler/tool_entry_points_api.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

namespace {
using namespace mlir::iree_compiler::IREE::LaserVLA;

// Diagnostic only. The benchmark needs the losing alternatives too. Ask the
// same registry as KernelCandidateSearchPass before and after Pareto pruning,
// so the harness never has to infer eligibility, tile sizes or a winner.
int reportRanking() {
  auto input = llvm::MemoryBuffer::getSTDIN();
  if (!input) {
    llvm::errs() << input.getError().message() << '\n';
    return 1;
  }
  auto parsed = llvm::json::parse((*input)->getBuffer());
  if (!parsed) {
    llvm::errs() << llvm::toString(parsed.takeError()) << '\n';
    return 1;
  }
  const auto *spec = parsed->getAsObject();
  if (!spec) {
    llvm::errs() << "--laser-vla-rank requires a JSON object on stdin\n";
    return 1;
  }
  auto role = symbolizeOpRoleKind(spec->getString("role").value_or(""));
  auto fmt = symbolizeElemFmt(spec->getString("format").value_or(""));
  auto epi = VLA::symbolizeEpilogueKind(
      spec->getString("epilogue").value_or("NONE"));
  auto m = spec->getInteger("M").value_or(0);
  auto n = spec->getInteger("N").value_or(0);
  auto k = spec->getInteger("K").value_or(0);
  auto batch = spec->getInteger("batch").value_or(1);
  auto seq = spec->getInteger("seq_steps").value_or(1);
  auto kvHeads = spec->getInteger("kv_heads").value_or(0);
  auto constants = spec->getInteger("total_constant_bytes").value_or(0);
  auto pdl = spec->getBoolean("pdl").value_or(false);
  if (!role || !fmt || !epi || m < 1 || n < 1 || k < 1 || batch < 1 ||
      seq < 1 || kvHeads < 0 || constants < 0 || m > INT32_MAX / batch ||
      n > INT32_MAX || k > INT32_MAX || seq > m || kvHeads > m ||
      static_cast<double>(m) * batch * n * k > static_cast<double>(INT64_MAX) / 16.0) {
    llvm::errs() << "Invalid operator, format, epilogue or dimensions\n";
    return 1;
  }
  BlackwellCostModel costModel;
  KernelProvenanceRegistry registry;
  auto rank = [&](bool all) {
    return registry.selectParetoCandidates(
        costModel, *role, m, n, k, batch, *fmt, *epi, pdl,
        /*mxfp8MinM=*/0, /*maxKeep=*/3, constants, /*auxOpCount=*/0,
        /*auxTensorBytes=*/0, seq, kvHeads, /*includeDominated=*/all);
  };
  auto selected = rank(false);
  llvm::json::Array rows;
  for (const auto &c : rank(true)) {
    const auto &kernel = c.provenance;
    bool retained = llvm::any_of(selected, [&](const auto &s) {
      return s.provenance.kernel_id == kernel.kernel_id && s.fmt == c.fmt &&
             s.act_fmt == c.act_fmt && s.epilogue == c.epilogue &&
             s.provenance.tile_n == kernel.tile_n && s.provenance.tile_m == kernel.tile_m;
    });
    rows.emplace_back(llvm::json::Object{
        {"kernel_id", kernel.kernel_id},
        {"weight_fmt", stringifyElemFmt(c.fmt)},
        {"act_fmt", stringifyElemFmt(c.act_fmt)},
        {"epilogue", VLA::stringifyEpilogueKind(c.epilogue)},
        {"pdl", pdl && kernel.supports_pdl},
        {"tile", llvm::json::Array{kernel.tile_m, kernel.tile_n, kernel.tile_k}},
        {"split_k", kernel.is_split_k},
        {"stream_k", kernel.is_stream_k},
        {"needs_act_quant", c.needs_act_quant},
        {"est_latency_us", c.est_latency_us},
        {"est_vram_bytes", c.est_vram_bytes},
        {"est_bw_bytes", c.est_bw_bytes},
        {"retained", retained},
    });
  }
  llvm::json::Object report{{"operator", *parsed},
                            {"sm_count", costModel.gpu().sm_count},
                            {"l2_bytes", costModel.gpu().l2_cache_bytes},
                            {"candidates", std::move(rows)}};
  llvm::outs() << llvm::json::Value(std::move(report)) << '\n';
  return 0;
}
} // namespace

int main(int argc, char **argv) {
  if (argc == 2 && llvm::StringRef(argv[1]) == "--laser-vla-rank") {
    return reportRanking();
  }
  return ireeOptRunMain(argc, argv);
}
