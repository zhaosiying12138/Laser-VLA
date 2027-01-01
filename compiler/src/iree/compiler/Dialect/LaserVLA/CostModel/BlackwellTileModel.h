// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef IREE_COMPILER_DIALECT_LASERVLA_COSTMODEL_BLACKWELLTILEMODEL_H_
#define IREE_COMPILER_DIALECT_LASERVLA_COSTMODEL_BLACKWELLTILEMODEL_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

// This part of BlackwellCostModel has no dependencies on LLVM. The legacy
// direct CUDA ABI and the MLIR candidate registry instantiate the same model.
namespace laser::sm120 {
struct BlackwellTileModel {
  // Independent tiled CTAs are allowed to span any number of waves. Estimate
  // each wave's duration with the slower of staged operand fetch and MMA.
  // The inner dimension factors out when comparing tiles for a fixed command.
  static int rows16(int64_t rows, int64_t columnTiles, int width, int maxRows,
                    int smCount, int bits) {
    if (rows < 1 || columnTiles < 1 || smCount < 1) return 0;
    int best = 0;
    double fastest = std::numeric_limits<double>::infinity();
    for (int r = 1; r <= maxRows; ++r) {
      const int height = r * 16;
      const double ctas = static_cast<double>(1 + (rows - 1) / height) * columnTiles;
      const double waves = std::ceil(ctas / smCount);
      const double bytes = (height + width) * (bits / 8. + (bits == 4 ? 1. / 16. : 1. / 32.));
      const double operations = 2. * height * width;
      const double ridge = (bits == 4 ? 838. : 419.) / 4.8;
      const double issue = std::max(bytes, operations / ridge);
      const double time = issue * (0.65 * waves + 0.35 * ctas / smCount);
      if (time < fastest) { fastest = time; best = r; }
    }
    return best;
  }
};
} // namespace laser::sm120
#endif
