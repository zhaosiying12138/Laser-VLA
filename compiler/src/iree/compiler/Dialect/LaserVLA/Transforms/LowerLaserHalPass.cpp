// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/Flow/IR/FlowDialect.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/LaserVLA/CostModel/BlackwellCostModel.h"
#include "iree/compiler/Dialect/LaserVLA/CostModel/KernelProvenanceRegistry.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAAttrs.h"
#include "iree/compiler/Dialect/LaserVLA/IR/LaserVLAOps.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/LoweredDispatchPlan.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/StaticFlow.h"
#include "iree/compiler/Dialect/LaserVLA/Transforms/FlowPrecision.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "iree/compiler/Dialect/VM/IR/VMDialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

#include <charconv>
#include <cmath>
#include <numeric>
#include <tuple>

namespace mlir::iree_compiler::IREE::LaserVLA {

#define GEN_PASS_DEF_LOWERLASERHALPASS
#include "iree/compiler/Dialect/LaserVLA/Transforms/Passes.h.inc"

namespace {

static llvm::cl::opt<bool> clEnableCoopActionDecoder(
    "iree-laser-vla-coop-action",
    llvm::cl::desc("Lower qualifying multi-step small-M iterative decoder "
                   "loops to laser_coop_action_decoder_sm120"),
    llvm::cl::init(false));

static int32_t laneToChannelId(LaneKind lane) {
  switch (lane) {
  case LaneKind::IO:
    return 0; // HAL_CH_IO
  case LaneKind::Decode:
    return 1; // HAL_CH_DECODE
  case LaneKind::Compute:
    return 2; // HAL_CH_COMPUTE
  case LaneKind::Action:
    return 3; // HAL_CH_ACTION
  }
  return 2;
}

static void unwrapRegionToParent(Operation *regionOp, Region &region,
                                 ValueRange yieldOperands,
                                 Operation *terminator) {
  Block &innerBlock = region.front();
  SmallVector<Operation *> toMove;
  for (Operation &innerOp : innerBlock) {
    if (&innerOp != terminator) {
      toMove.push_back(&innerOp);
    }
  }
  for (Operation *innerOp : toMove) {
    innerOp->moveBefore(regionOp);
  }
  for (auto [res, yVal] : llvm::zip(regionOp->getResults(), yieldOperands)) {
    res.replaceAllUsesWith(yVal);
  }
  regionOp->erase();
}

// The command ABI consumes IEEE binary32. Fixed six-decimal formatting loses
// small normalization constants and can even round a non-zero epsilon to zero.
static std::string encodeF32(double value) {
  char buffer[64];
  auto text = std::to_chars(buffer, buffer + sizeof(buffer), static_cast<float>(value));
  assert(text.ec == std::errc{});
  return {buffer, text.ptr};
}

static int64_t parseSpecIntVal(StringRef spec, StringRef key, int64_t defVal) {
  size_t pos = spec.find(key);
  while (pos != StringRef::npos) {
    if (pos == 0 || spec[pos - 1] == '|' || spec[pos - 1] == ',') {
      StringRef tail = spec.drop_front(pos + key.size());
      size_t comma = tail.find(',');
      if (comma != StringRef::npos) tail = tail.take_front(comma);
      int64_t val = defVal;
      if (!tail.consumeInteger(10, val)) return val;
      return defVal;
    }
    pos = spec.find(key, pos + 1);
  }
  return defVal;
}

static int64_t estimateFlowSpecCtas(StringRef spec) {
  int64_t m = parseSpecIntVal(spec, "M=", -1);
  int64_t n = parseSpecIntVal(spec, "N=", -1);
  if (m > 0 && n > 0) return ((m + 63) / 64) * ((n + 63) / 64);
  int64_t batch = std::max<int64_t>(1, parseSpecIntVal(spec, "batch=", 1));
  int64_t qHeads = parseSpecIntVal(spec, "q_heads=", -1);
  int64_t qTok = parseSpecIntVal(spec, "q_tokens=", -1);
  if (qHeads > 0 && qTok > 0) return batch * qHeads * ((qTok + 15) / 16);
  if (m > 0) return (m + 31) / 32;
  return 1;
}

static IREE::Flow::CallOp emitFlowCmdCall(
    mlir::ModuleOp moduleOp, Operation *insertBefore, OpBuilder &builder,
    Location loc, StringRef kernelSpec, int32_t channelId, bool enablePdl,
    ValueRange inputs, TypeRange resultTypes, int64_t &cmdCounter) {
  bool effectivePdl = enablePdl;
  if (insertBefore) {
    if (auto pdlAttr = insertBefore->getAttrOfType<BoolAttr>("laser.enable_pdl")) {
      if (!pdlAttr.getValue()) {
        effectivePdl = false;
      }
    }
    if (insertBefore->getParentOfType<IREE::Util::InitializerOp>()) {
      effectivePdl = false;
    }
    if (effectivePdl) {
      int64_t smCount = 170;
      if (auto sc = moduleOp->getAttrOfType<IntegerAttr>("laser.gpu_sm_count")) {
        smCount = std::max<int64_t>(1, sc.getInt());
      }
      if (Operation *prev = insertBefore->getPrevNode()) {
        while (prev && !isa<IREE::Flow::CallOp>(prev)) {
          if (isa<linalg::LinalgOp, IREE::LinalgExt::AttentionOp>(prev)) {
            prev = nullptr;
            break;
          }
          prev = prev->getPrevNode();
        }
        if (auto prevCall = dyn_cast_or_null<IREE::Flow::CallOp>(prev)) {
          if (auto prevFn = moduleOp.lookupSymbol<IREE::Flow::FuncOp>(
                  prevCall.getCallee())) {
            if (auto prevSpec = prevFn->getAttrOfType<StringAttr>(
                    "laser_hal.kernel_spec")) {
              if (estimateFlowSpecCtas(prevSpec.getValue()) > 2 * smCount) {
                effectivePdl = false;
              }
            }
          }
        }
      }
    }
  }
  std::string symName = "__laser_hal_cmd_" + std::to_string(cmdCounter++);
  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(moduleOp.getBody());
    SmallVector<Type> argTypes(inputs.getTypes().begin(),
                               inputs.getTypes().end());
    SmallVector<Type> resTypes(resultTypes.begin(), resultTypes.end());
    auto funcType = builder.getFunctionType(argTypes, resTypes);
    auto flowFunc = IREE::Flow::FuncOp::create(
        builder, loc, symName, funcType, /*tiedOperands=*/ArrayAttr{});
    flowFunc.setPrivate();
    flowFunc->setAttr("nosideeffects", builder.getUnitAttr());
    flowFunc->setAttr("laser_hal.kernel_spec",
                      builder.getStringAttr(kernelSpec));
    flowFunc->setAttr("laser_hal.channel_id",
                      builder.getI32IntegerAttr(channelId));
    flowFunc->setAttr("laser_hal.enable_pdl",
                      builder.getI32IntegerAttr(effectivePdl ? 1 : 0));
    flowFunc->setAttr(
        "laser_hal.num_inputs",
        builder.getI32IntegerAttr(static_cast<int32_t>(argTypes.size())));
    flowFunc->setAttr(
        "laser_hal.num_outputs",
        builder.getI32IntegerAttr(static_cast<int32_t>(resTypes.size())));
  }

  OpBuilder::InsertionGuard callGuard(builder);
  if (insertBefore) {
    builder.setInsertionPoint(insertBefore);
  }
  return IREE::Flow::CallOp::create(
      builder, loc, SymbolRefAttr::get(builder.getContext(), symName),
      resultTypes, /*resultDims=*/ValueRange{}, inputs,
      /*argumentDims=*/ValueRange{}, /*tiedOperands=*/ArrayAttr{});
}

static Value collapseRank3BatchTo2D(OpBuilder &builder, Location loc,
                                    Value val) {
  auto ty = dyn_cast<RankedTensorType>(val.getType());
  if (!ty || ty.getRank() != 3) {
    return val;
  }
  auto outTy = RankedTensorType::get(
      {ty.getDimSize(0) * ty.getDimSize(1), ty.getDimSize(2)},
      ty.getElementType());
  SmallVector<ReassociationIndices> reassoc = {{0, 1}, {2}};
  return tensor::CollapseShapeOp::create(builder, loc, outTy, val, reassoc)
      .getResult();
}

static Value expand2DToRank3Batch(OpBuilder &builder, Location loc, Value val,
                                  int64_t batch) {
  auto ty = dyn_cast<RankedTensorType>(val.getType());
  if (!ty || ty.getRank() != 2 || batch <= 0 ||
      (ty.getDimSize(0) % batch != 0)) {
    return val;
  }
  int64_t seq = ty.getDimSize(0) / batch;
  auto outTy = RankedTensorType::get({batch, seq, ty.getDimSize(1)},
                                     ty.getElementType());
  SmallVector<ReassociationIndices> reassoc = {{0, 1}, {2}};
  return tensor::ExpandShapeOp::create(builder, loc, outTy, val, reassoc)
      .getResult();
}

static bool isBatchedContractionGeneric(Operation *op, int64_t *outB = nullptr,
                                        int64_t *outS = nullptr,
                                        int64_t *outN = nullptr,
                                        int64_t *outK = nullptr,
                                        bool *outIsRank3 = nullptr) {
  return isBatchedContractionGenericOp(op, outB, outS, outN, outK, outIsRank3,
                                       /*requireBf16=*/true);
}

// If `bVal` has shape <B, K, N> with B > 1 and comes from a pure batch-broadcast
// linalg.generic, unwraps to the batch-invariant <K, N> (or <1, K, N>) source.
static Value unwrapBatchInvariantB(OpBuilder &builder, Location loc,
                                   Value bVal, int64_t batch, int64_t K,
                                   int64_t N) {
  auto bcast = dyn_cast_or_null<linalg::GenericOp>(bVal.getDefiningOp());
  if (!bcast || bcast.getNumDpsInputs() != 1 ||
      bcast.getNumReductionLoops() != 0) {
    return Value{};
  }
  bool onlyYield = llvm::all_of(
      bcast.getRegion().front(),
      [](Operation &op) { return isa<linalg::YieldOp>(op); });
  if (!onlyYield) {
    return Value{};
  }
  Value src = bcast.getDpsInputOperand(0)->get();
  auto srcTy = dyn_cast<RankedTensorType>(src.getType());
  auto maps = bcast.getIndexingMapsArray();
  if (!srcTy || maps.size() != 2 || !maps[1].isIdentity()) {
    return Value{};
  }
  MLIRContext *ctx = bcast.getContext();
  auto d1 = getAffineDimExpr(1, ctx);
  auto d2 = getAffineDimExpr(2, ctx);
  if (srcTy.getRank() == 2 && srcTy.getDimSize(0) == K &&
      srcTy.getDimSize(1) == N) {
    if (maps[0] == AffineMap::get(3, 0, {d1, d2}, ctx)) {
      return src;
    }
  } else if (srcTy.getRank() == 3 && srcTy.getDimSize(0) == 1 &&
             srcTy.getDimSize(1) == K && srcTy.getDimSize(2) == N) {
    auto c0 = getAffineConstantExpr(0, ctx);
    if (maps[0] == AffineMap::get(3, 0, {c0, d1, d2}, ctx)) {
      return src;
    }
  }
  return Value{};
}

// Prepares B in [N, K] row-major layout as required by SM120 GEMM kernels.
static Value prepareGemmBMatrixNK(OpBuilder &builder, Location loc, Value bVal,
                                  int64_t K, int64_t N) {
  // Trace broadcast [K, N] -> [B, K, N] if present.
  Value cur = bVal;
  if (auto bcast = dyn_cast_or_null<linalg::GenericOp>(cur.getDefiningOp())) {
    if (bcast.getNumDpsInputs() == 1 && bcast.getNumReductionLoops() == 0) {
      auto inTy =
          dyn_cast<RankedTensorType>(bcast.getDpsInputOperand(0)->get().getType());
      if (inTy && inTy.getRank() == 2 && inTy.getDimSize(0) == K &&
          inTy.getDimSize(1) == N) {
        bool onlyYield = llvm::all_of(
            bcast.getRegion().front(),
            [](Operation &op) { return isa<linalg::YieldOp>(op); });
        if (onlyYield) {
          cur = bcast.getDpsInputOperand(0)->get();
        }
      }
    }
  }
  // If cur is a [1, 0] transpose of [N, K], reuse [N, K] directly.
  if (auto tr = dyn_cast_or_null<linalg::TransposeOp>(cur.getDefiningOp())) {
    ArrayRef<int64_t> perm = tr.getPermutation();
    if (perm.size() == 2 && perm[0] == 1 && perm[1] == 0) {
      auto srcTy = dyn_cast<RankedTensorType>(tr.getInput().getType());
      if (srcTy && srcTy.getRank() == 2 && srcTy.getDimSize(0) == N &&
          srcTy.getDimSize(1) == K) {
        return tr.getInput();
      }
    }
  }
  Value b2d = collapseRank3BatchTo2D(builder, loc, cur);
  auto b2dTy = cast<RankedTensorType>(b2d.getType());
  auto nkTy = RankedTensorType::get({N, K}, b2dTy.getElementType());
  Value empty = tensor::EmptyOp::create(builder, loc, nkTy.getShape(),
                                        nkTy.getElementType());
  return linalg::TransposeOp::create(builder, loc, b2d, empty,
                                     ArrayRef<int64_t>{1, 0})
      .getResult()[0];
}

static bool isPureTruncF32ToBF16(linalg::GenericOp gen) {
  if (!gen || gen.getNumDpsInputs() != 1 || gen.getNumReductionLoops() != 0) {
    return false;
  }
  bool hasTrunc = false;
  for (Operation &inner : gen.getRegion().front()) {
    if (isa<arith::TruncFOp>(inner)) {
      hasTrunc = true;
    } else if (!isa<linalg::YieldOp>(inner)) {
      return false;
    }
  }
  auto outTy = dyn_cast<RankedTensorType>(gen.getResult(0).getType());
  return hasTrunc && outTy && outTy.getElementType().isBF16();
}

static bool is1DBiasAdd(linalg::GenericOp gen, Value expectedInput,
                        int64_t N, Value &outBias) {
  if (!gen || gen.getNumDpsInputs() != 2 || gen.getNumReductionLoops() != 0) {
    return false;
  }
  Value in0 = gen.getDpsInputOperand(0)->get();
  Value in1 = gen.getDpsInputOperand(1)->get();
  Value biasCand;
  if (in0 == expectedInput) {
    biasCand = in1;
  } else if (in1 == expectedInput) {
    biasCand = in0;
  } else {
    return false;
  }
  auto bTy = dyn_cast<RankedTensorType>(biasCand.getType());
  if (!bTy || !bTy.getElementType().isBF16() || !bTy.hasStaticShape() ||
      bTy.getRank() < 1 || bTy.getNumElements() != N) {
    return false;
  }
  if (bTy.getDimSize(bTy.getRank() - 1) != N) {
    // Allow trailing multi-dim bias (e.g. [H, D] where H*D == N) mapped
    // strictly ascending to the trailing dimensions of expectedInput.
    auto eTy = dyn_cast<RankedTensorType>(expectedInput.getType());
    auto maps = gen.getIndexingMapsArray();
    unsigned biasIdx = (in0 == expectedInput) ? 1u : 0u;
    if (!eTy || maps.size() != 3 || !maps[2].isIdentity() ||
        maps[biasIdx].getNumResults() != static_cast<unsigned>(bTy.getRank())) {
      return false;
    }
    int rOut = eTy.getRank();
    int rBias = bTy.getRank();
    if (rOut <= rBias) return false;
    for (int i = 0; i < rBias; ++i) {
      auto de = dyn_cast<AffineDimExpr>(maps[biasIdx].getResult(i));
      int expectedPos = rOut - rBias + i;
      if (!de || static_cast<int>(de.getPosition()) != expectedPos ||
          bTy.getDimSize(i) != eTy.getDimSize(expectedPos)) {
        return false;
      }
    }
  }
  bool hasAdd = false;
  for (Operation &inner : gen.getRegion().front()) {
    if (isa<arith::AddFOp>(inner)) {
      hasAdd = true;
    } else if (!isa<linalg::YieldOp>(inner)) {
      return false;
    }
  }
  if (!hasAdd) {
    return false;
  }
  outBias = biasCand;
  return true;
}

static bool matchSiluAfter(Value x, Operation *&outSigOp,
                           Operation *&outMulOp) {
  // Match: sig = sigmoid(x), out = mulf(sig, x) with no other uses of x/sig.
  SmallVector<Operation *> users(x.getUsers().begin(), x.getUsers().end());
  if (users.size() != 2) {
    return false;
  }
  linalg::GenericOp sigGen = nullptr;
  linalg::GenericOp mulGen = nullptr;
  for (Operation *u : users) {
    auto g = dyn_cast<linalg::GenericOp>(u);
    if (!g || g.getNumReductionLoops() != 0) {
      return false;
    }
    if (g.getNumDpsInputs() == 1) {
      sigGen = g;
    } else if (g.getNumDpsInputs() == 2) {
      mulGen = g;
    }
  }
  if (!sigGen || !mulGen || !sigGen->hasOneUse() ||
      *sigGen->getUsers().begin() != mulGen.getOperation()) {
    return false;
  }
  // Check sigGen body computes 1 / (1 + exp(-in))
  bool hasNeg = false, hasExp = false, hasAdd = false, hasDiv = false;
  for (Operation &inner : sigGen.getRegion().front()) {
    if (isa<arith::NegFOp>(inner)) {
      hasNeg = true;
    } else if (isa<math::ExpOp>(inner)) {
      hasExp = true;
    } else if (isa<arith::AddFOp>(inner)) {
      hasAdd = true;
    } else if (isa<arith::DivFOp>(inner)) {
      hasDiv = true;
    } else if (!isa<linalg::YieldOp>(inner)) {
      return false;
    }
  }
  if (!(hasNeg && hasExp && hasAdd && hasDiv)) {
    return false;
  }
  // Check mulGen computes mulf(sig, x)
  Value m0 = mulGen.getDpsInputOperand(0)->get();
  Value m1 = mulGen.getDpsInputOperand(1)->get();
  if (!((m0 == sigGen.getResult(0) && m1 == x) ||
        (m1 == sigGen.getResult(0) && m0 == x))) {
    return false;
  }
  bool hasMul = false;
  for (Operation &inner : mulGen.getRegion().front()) {
    if (isa<arith::MulFOp>(inner)) {
      hasMul = true;
    } else if (!isa<linalg::YieldOp>(inner)) {
      return false;
    }
  }
  if (!hasMul) {
    return false;
  }
  outSigOp = sigGen;
  outMulOp = mulGen;
  return true;
}

static bool matchGeluAfter(Value x, Operation *&outGeluOp,
                           bool *outIsErf = nullptr) {
  if (!x.hasOneUse()) {
    return false;
  }
  auto gen = dyn_cast<linalg::GenericOp>(*x.getUsers().begin());
  if (!gen || gen.getNumDpsInputs() != 1 || gen.getNumReductionLoops() != 0 ||
      gen.getDpsInputOperand(0)->get() != x) {
    return false;
  }
  bool hasTanhOrErf = false;
  bool hasErf = false;
  bool hasMul = false;
  for (Operation &inner : gen.getRegion().front()) {
    if (isa<math::ErfOp>(inner)) {
      hasTanhOrErf = true;
      hasErf = true;
    } else if (isa<math::TanhOp>(inner)) {
      hasTanhOrErf = true;
    } else if (isa<arith::MulFOp>(inner)) {
      hasMul = true;
    } else if (!isa<math::FPowIOp, arith::AddFOp, arith::DivFOp,
                    arith::ExtFOp, arith::TruncFOp, linalg::YieldOp>(inner)) {
      return false;
    }
  }
  if (!hasTanhOrErf || !hasMul) {
    return false;
  }
  if (outIsErf) *outIsErf = hasErf;
  outGeluOp = gen;
  return true;
}

enum class WeightCacheMode : uint8_t {
  BF16_NK = 0,
  MXFP8_NK = 1,
  NVFP4_NK = 2,
  MXFP8_TILE256 = 3,
  INT8_B32 = 4,
  NVFP4_TILE128 = 5,
  NVFP4_TILE256 = 6,
};

// Sibling fusion, weight padding, and activation folding change the physical
// problem after stage search. Re-rank the new ABI with the same model used for
// the initial search rather than carrying a stale tile or precision decision.
static CandidateResult chooseProjection(const BlackwellCostModel &cost,
                                        int64_t m, int64_t n, int64_t k,
                                        ElemFmt format, StringRef epilogue,
                                        bool pdl, bool allowPacking,
                                        bool weightOnly, bool hasBias) {
  static const KernelProvenanceRegistry registry;
  CandidateContract contract;
  contract.can_pack = allowPacking;
  contract.has_bias = hasBias;
  contract.weight_only = weightOnly;
  auto ep = epilogue == "gelu" ? EpilogueKind::GELU :
            epilogue == "silu" ? EpilogueKind::SILU : EpilogueKind::NONE;
  auto rank = [&](ElemFmt fmt) {
    return registry.selectParetoCandidates(
        cost, OpRoleKind::GEMM, m, n, k, 1, fmt, ep, pdl,
        /*mxfp8MinM=*/0, /*maxKeep=*/1, /*totalConstantBytes=*/0,
        0, 0, 1, 0, false, KernelABI::Standard, contract);
  };
  auto result = rank(format);
  if (result.empty() && format != ElemFmt::BF16) result = rank(ElemFmt::BF16);
  assert(!result.empty() && "missing general projection implementation");
  return result.front();
}

struct WeightHoister {
  mlir::ModuleOp moduleOp;
  int64_t &cmdCounter;
  int64_t globalCounter = 0;
  IREE::Util::InitializerOp sharedInitOp;
  Operation *sharedRetOp = nullptr;
  BlackwellCostModel cost;

  bool indexed = false;
  llvm::StringSet<> initializerStoredGlobals;
  struct ResolvedGlobal {
    Value srcValue;
    bool isNK = false;
  };
  llvm::StringMap<ResolvedGlobal> hoistedSourceMap;

  llvm::StringMap<Value> sharedInitValues;

  struct CachedGlobals {
    IREE::Util::GlobalOp wGlobal;
    IREE::Util::GlobalOp sfGlobal;
  };
  // Key: (canonical source Value, WeightCacheMode, N, K)
  llvm::DenseMap<std::tuple<Value, uint8_t, int64_t, int64_t>, CachedGlobals>
      cache;

  void ensureIndexed() {
    if (indexed) {
      return;
    }
    indexed = true;
    moduleOp.walk([&](IREE::Util::GlobalStoreOp storeOp) {
      initializerStoredGlobals.insert(storeOp.getGlobal());
    });
    for (Operation &op : moduleOp.getBody()->getOperations()) {
      auto initOp = dyn_cast<IREE::Util::InitializerOp>(&op);
      if (!initOp || initOp == sharedInitOp ||
          initOp.getBody().empty()) {
        continue;
      }
      for (Operation &inner : initOp.getBody().front()) {
        auto storeOp = dyn_cast<IREE::Util::GlobalStoreOp>(&inner);
        if (!storeOp) {
          continue;
        }
        Value cur = storeOp.getValue();
        bool isTransposed = false;
        bool ok = true;
        for (int hop = 0; hop < 8; ++hop) {
          Operation *defOp = cur.getDefiningOp();
          if (!defOp) {
            ok = false;
            break;
          }
          if (isa<IREE::Flow::TensorConstantOp, arith::ConstantOp>(defOp)) {
            break;
          }
          if (auto loadOp = dyn_cast<IREE::Util::GlobalLoadOp>(defOp)) {
            if (initializerStoredGlobals.contains(loadOp.getGlobal())) {
              ok = false;
            }
            break;
          }
          if (auto exp = dyn_cast<tensor::ExpandShapeOp>(defOp)) {
            cur = exp.getSrc();
          } else if (auto col = dyn_cast<tensor::CollapseShapeOp>(defOp)) {
            cur = col.getSrc();
          } else if (auto tr = dyn_cast<linalg::TransposeOp>(defOp)) {
            ArrayRef<int64_t> perm = tr.getPermutation();
            if (perm.size() == 2 && perm[0] == 1 && perm[1] == 0) {
              isTransposed = !isTransposed;
              cur = tr.getInput();
            } else if (perm.size() == 3 && perm[0] == 0 && perm[1] == 2 &&
                       perm[2] == 1) {
              isTransposed = !isTransposed;
              cur = tr.getInput();
            } else {
              ok = false;
              break;
            }
          } else if (auto gen = dyn_cast<linalg::GenericOp>(defOp)) {
            if (gen.getNumDpsInputs() != 1 ||
                gen.getNumReductionLoops() != 0 ||
                !llvm::all_of(gen.getRegion().front(), [](Operation &o) {
                  return isa<linalg::YieldOp>(o);
                })) {
              ok = false;
              break;
            }
            auto maps = gen.getIndexingMapsArray();
            if (maps.size() != 2 ||
                (!maps[1].isIdentity() && !maps[0].isIdentity())) {
              ok = false;
              break;
            }
            MLIRContext *ctx = gen.getContext();
            auto d0 = getAffineDimExpr(0, ctx);
            auto d1 = getAffineDimExpr(1, ctx);
            if (maps[0].getNumDims() == 3) {
              auto d2 = getAffineDimExpr(2, ctx);
              AffineMap nonId = maps[1].isIdentity() ? maps[0] : maps[1];
              if (nonId == AffineMap::get(3, 0, {d2, d0, d1}, ctx) ||
                  nonId == AffineMap::get(3, 0, {d0, d2, d1}, ctx)) {
                isTransposed = !isTransposed;
                cur = gen.getDpsInputOperand(0)->get();
              } else if (nonId.isIdentity()) {
                cur = gen.getDpsInputOperand(0)->get();
              } else {
                ok = false;
                break;
              }
            } else if (maps[0].getNumDims() == 2) {
              AffineMap nonId = maps[1].isIdentity() ? maps[0] : maps[1];
              if (nonId == AffineMap::get(2, 0, {d1, d0}, ctx)) {
                isTransposed = !isTransposed;
                cur = gen.getDpsInputOperand(0)->get();
              } else if (nonId.isIdentity()) {
                cur = gen.getDpsInputOperand(0)->get();
              } else {
                ok = false;
                break;
              }
            } else {
              ok = false;
              break;
            }
          } else {
            ok = false;
            break;
          }
        }
        if (ok && cur.getDefiningOp() &&
            isa<IREE::Flow::TensorConstantOp, arith::ConstantOp,
                IREE::Util::GlobalLoadOp>(cur.getDefiningOp())) {
          hoistedSourceMap[storeOp.getGlobal()] = {cur, isTransposed};
        }
      }
    }
  }

  // If `bVal` loads a `@__hoisted_tensor_*` global that merely transposes a
  // read-only `[N, K]` parameter/constant leaf in an existing initializer,
  // clones that `[N, K]` leaf directly at `builder`'s insertion point.
  Value tryResolveToLocalNK(OpBuilder &builder, Location loc, Value bVal,
                            int64_t K, int64_t N, bool &inOutAlreadyNK) {
    ensureIndexed();
    if (inOutAlreadyNK) {
      return bVal;
    }
    Value probe = bVal;
    if (auto col = dyn_cast_or_null<tensor::CollapseShapeOp>(
            probe.getDefiningOp())) {
      probe = col.getSrc();
    }
    auto loadOp = dyn_cast_or_null<IREE::Util::GlobalLoadOp>(probe.getDefiningOp());
    if (!loadOp) {
      return bVal;
    }
    auto it = hoistedSourceMap.find(loadOp.getGlobal());
    if (it == hoistedSourceMap.end() || !it->second.isNK) {
      return bVal;
    }
    auto srcTy = dyn_cast<RankedTensorType>(it->second.srcValue.getType());
    if (!srcTy || srcTy.getRank() != 2 || srcTy.getDimSize(0) != N ||
        srcTy.getDimSize(1) != K || !srcTy.getElementType().isBF16()) {
      return bVal;
    }
    Operation *cloned = builder.clone(*it->second.srcValue.getDefiningOp());
    if (auto clonedLoad = dyn_cast<IREE::Util::GlobalLoadOp>(cloned)) {
      clonedLoad.setGlobalImmutable(true);
    }
    inOutAlreadyNK = true;
    return cloned->getResult(0);
  }

  bool collectStaticChain(Value v, Block *funcEntryBlock,
                          SmallVectorImpl<Operation *> &orderedOps,
                          DenseSet<Operation *> &visited) {
    ensureIndexed();
    (void)funcEntryBlock;
    Operation *defOp = v.getDefiningOp();
    if (!defOp) {
      return false;
    }
    if (visited.contains(defOp)) {
      return true;
    }
    if (auto loadOp = dyn_cast<IREE::Util::GlobalLoadOp>(defOp)) {
      if (initializerStoredGlobals.contains(loadOp.getGlobal())) {
        // Never emit a cross-initializer load of a global populated by another
        // util.initializer; hoisted parameter transposes are resolved via
        // hoistedSourceMap below before collectStaticChain is called.
        return false;
      }
      auto g = moduleOp.lookupSymbol<IREE::Util::GlobalOp>(loadOp.getGlobal());
      if (!g || g.getIsMutable() || !g.getInitialValueAttr() ||
          !isa<TypedAttr>(g.getInitialValueAttr())) {
        return false;
      }
      visited.insert(defOp);
      orderedOps.push_back(defOp);
      return true;
    }
    bool allowed = false;
    if (isa<IREE::Flow::TensorConstantOp, arith::ConstantOp, tensor::EmptyOp,
            tensor::CollapseShapeOp, tensor::ExpandShapeOp,
            tensor::ConcatOp, tensor::PadOp, tensor::InsertSliceOp,
            linalg::FillOp, linalg::TransposeOp>(defOp)) {
      allowed = true;
    } else if (auto gen = dyn_cast<linalg::GenericOp>(defOp)) {
      allowed = (gen.getNumDpsInputs() == 1 &&
                 gen.getNumReductionLoops() == 0 &&
                 llvm::all_of(gen.getRegion().front(), [](Operation &inner) {
                   return isa<linalg::YieldOp>(inner);
                 }));
    }
    if (!allowed) {
      return false;
    }
    for (Value operand : defOp->getOperands()) {
      if (!collectStaticChain(operand, funcEntryBlock, orderedOps, visited)) {
        return false;
      }
    }
    visited.insert(defOp);
    orderedOps.push_back(defOp);
    return true;
  }

  // Attempts to materialize (and cache) `bVal` as immutable pre-quantized
  // globals inside a SINGLE module-level `util.initializer` placed strictly
  // AFTER all existing `util.initializer`s (right before the first function).
  // Only used for quantized tiers (MXFP8/NVFP4).
  bool getOrHoistWeight(Operation *topFuncOp, OpBuilder &mainBuilder,
                        Location loc, Value bVal, bool bAlreadyNK, int64_t K,
                        int64_t N, WeightCacheMode mode, int32_t channelId,
                        bool enablePdl, Value &outW, Value &outSF,
                        int64_t paddedK = 0) {
    int64_t effK = (paddedK > K) ? paddedK : K;
    if (mode == WeightCacheMode::BF16_NK && effK == K) {
      return false;
    }
    ensureIndexed();

    // If `bVal` loads `@__hoisted_tensor_*`, resolve straight through to the
    // read-only `#flow.parameter.named` / `@__auto.*` source (`[N, K]`),
    // completely avoiding cross-initializer GlobalLoad dependencies!
    Value canonicalKey = bVal;
    Operation *resolvedInitLeaf = nullptr;
    bool resolvedAlreadyNK = bAlreadyNK;
    {
      Value probe = bVal;
      if (!bAlreadyNK) {
        if (auto col = dyn_cast_or_null<tensor::CollapseShapeOp>(
                probe.getDefiningOp())) {
          probe = col.getSrc();
        }
      }
      if (auto loadOp =
              dyn_cast_or_null<IREE::Util::GlobalLoadOp>(probe.getDefiningOp())) {
        auto sIt = sharedInitValues.find(loadOp.getGlobal());
        if (sIt != sharedInitValues.end()) {
          auto srcTy = dyn_cast<RankedTensorType>(sIt->second.getType());
          if (srcTy && srcTy.getRank() == 2 && srcTy.getDimSize(0) == N &&
              srcTy.getDimSize(1) == K && srcTy.getElementType().isBF16()) {
            Value initBNK = sIt->second;
            auto key =
                std::make_tuple(initBNK, static_cast<uint8_t>(mode), N, effK);
            auto cacheIt = cache.find(key);
            if (cacheIt != cache.end()) {
              auto wLoad = cacheIt->second.wGlobal.createLoadOp(loc, mainBuilder);
              wLoad.setGlobalImmutable(true);
              outW = wLoad.getLoadedGlobalValue();
              if (cacheIt->second.sfGlobal) {
                auto sfLoad =
                    cacheIt->second.sfGlobal.createLoadOp(loc, mainBuilder);
                sfLoad.setGlobalImmutable(true);
                outSF = sfLoad.getLoadedGlobalValue();
              }
              return true;
            }
            NamedAttrList dialectAttrs;
            ensureSharedInit(topFuncOp, loc, dialectAttrs);
            OpBuilder modBuilder(sharedInitOp);
            OpBuilder initBuilder(sharedRetOp);
            if (effK > K) {
              Value zero = arith::ConstantOp::create(
                  initBuilder, loc,
                  initBuilder.getZeroAttr(initBuilder.getBF16Type()));
              Value emptyPad =
                  tensor::EmptyOp::create(initBuilder, loc,
                                          ArrayRef<int64_t>{N, effK},
                                          initBuilder.getBF16Type())
                      .getResult();
              Value filledPad =
                  linalg::FillOp::create(initBuilder, loc, zero, emptyPad)
                      .getResult(0);
              initBNK = tensor::InsertSliceOp::create(
                            initBuilder, loc, initBNK, filledPad,
                            ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(0),
                                                   initBuilder.getIndexAttr(0)},
                            ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(N),
                                                   initBuilder.getIndexAttr(K)},
                            ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(1),
                                                   initBuilder.getIndexAttr(1)})
                            .getResult();
            }
            auto mkG = [&](StringRef pfx, Value v) -> IREE::Util::GlobalOp {
              std::string sym;
              do {
                sym = (pfx + Twine(globalCounter++)).str();
              } while (moduleOp.lookupSymbol(sym));
              auto gOp = IREE::Util::GlobalOp::create(
                  modBuilder, loc, sym, /*isMutable=*/false, v.getType());
              SymbolTable::setSymbolVisibility(
                  gOp, SymbolTable::Visibility::Private);
              gOp->setDialectAttrs(dialectAttrs);
              gOp.createStoreOp(loc, v, initBuilder);
              return gOp;
            };
            CachedGlobals entry;
            auto i8Ty = initBuilder.getI8Type();
            if (mode == WeightCacheMode::BF16_NK) {
              entry.wGlobal = mkG("__laser_wpad_bf16_", initBNK);
            } else if (mode == WeightCacheMode::MXFP8_NK) {
              int64_t numKBlks = effK / 32;
              int64_t numKTiles = (numKBlks + 3) / 4;
              int64_t sfbBytes = ((N + 127) / 128) * numKTiles * 512;
              std::string qBSpec = "laser_mxfp8_epilogue_gemm_sm120|M=" +
                                   std::to_string(N) + ",N=0,K=" +
                                   std::to_string(effK) + ",sf=swizzled_128x4";
              auto qBCall = emitFlowCmdCall(
                  moduleOp, sharedRetOp, initBuilder, loc, qBSpec, channelId,
                  enablePdl, ValueRange{initBNK},
                  TypeRange{RankedTensorType::get({N, effK}, i8Ty),
                            RankedTensorType::get({sfbBytes}, i8Ty)},
                  cmdCounter);
              entry.wGlobal = mkG("__laser_wq_mxfp8_", qBCall.getResult(0));
              entry.sfGlobal = mkG("__laser_wsf_mxfp8_", qBCall.getResult(1));
            } else if (mode == WeightCacheMode::MXFP8_TILE256) {
              int64_t numKBlks = effK / 32;
              int64_t numKTiles = (numKBlks + 3) / 4;
              int64_t sfbBytes = ((N + 127) / 128) * numKTiles * 512;
              std::string qBSpec = "laser_mxfp8_epilogue_gemm_sm120|M=" +
                                   std::to_string(N) + ",N=0,K=" +
                                   std::to_string(effK) + ",sf=swizzled_128x4";
              auto qBCall = emitFlowCmdCall(
                  moduleOp, sharedRetOp, initBuilder, loc, qBSpec, channelId,
                  enablePdl, ValueRange{initBNK},
                  TypeRange{RankedTensorType::get({N, effK}, i8Ty),
                            RankedTensorType::get({sfbBytes}, i8Ty)},
                  cmdCounter);
              int64_t packedBytes = (N / 16) * (effK / 32) * 544;
              std::string packSpec =
                  "laser_curated_tile_mxfp8_sm120|M=" + std::to_string(N) +
                  ",N=0,K=" + std::to_string(effK) + ",sf=nk_tile256";
              auto packCall = emitFlowCmdCall(
                  moduleOp, sharedRetOp, initBuilder, loc, packSpec, channelId,
                  enablePdl,
                  ValueRange{qBCall.getResult(0), qBCall.getResult(1)},
                  TypeRange{RankedTensorType::get({packedBytes}, i8Ty)},
                  cmdCounter);
              entry.wGlobal = mkG("__laser_wq_nk256_", packCall.getResult(0));
            } else if (mode == WeightCacheMode::INT8_B32) {
              std::string qBSpec = "laser_quantize_int8_b32_sm120|M=" +
                                   std::to_string(N) + ",N=0,K=" +
                                   std::to_string(effK) + ",sf=linear,op_kind=0";
              auto qBCall = emitFlowCmdCall(
                  moduleOp, sharedRetOp, initBuilder, loc, qBSpec, channelId,
                  enablePdl, ValueRange{initBNK},
                  TypeRange{RankedTensorType::get({N, effK}, i8Ty),
                            RankedTensorType::get({N, effK / 32},
                                                  initBuilder.getBF16Type())},
                  cmdCounter);
              entry.wGlobal = mkG("__laser_wq_int8_", qBCall.getResult(0));
              entry.sfGlobal = mkG("__laser_wsf_int8_", qBCall.getResult(1));
            } else if (mode == WeightCacheMode::NVFP4_TILE128 ||
                       mode == WeightCacheMode::NVFP4_TILE256) {
              int64_t packedK = (effK + 1) / 2;
              int64_t numKBlks16 = (effK + 15) / 16;
              int64_t numKTiles16 = (numKBlks16 + 3) / 4;
              int64_t sfbBytes = ((N + 127) / 128) * numKTiles16 * 512;
              std::string qBSpec = "laser_nvfp4_epilogue_gemm_sm120|M=" +
                                   std::to_string(N) + ",N=0,K=" +
                                   std::to_string(effK) +
                                   ",prec=nvfp4,sf=swizzled_128x4";
              auto qBCall = emitFlowCmdCall(
                  moduleOp, sharedRetOp, initBuilder, loc, qBSpec, channelId,
                  enablePdl, ValueRange{initBNK},
                  TypeRange{RankedTensorType::get({N, packedK}, i8Ty),
                            RankedTensorType::get({sfbBytes}, i8Ty)},
                  cmdCounter);
              bool isT128 = (mode == WeightCacheMode::NVFP4_TILE128);
              int64_t packedBytes = isT128
                                        ? ((N / 128) * (effK / 128) * 9216)
                                        : ((N / 256) * (effK / 128) * 18432);
              std::string packSpec =
                  "laser_pack_nvfp4_nk_tile_sm120|M=" + std::to_string(N) +
                  ",N=0,K=" + std::to_string(effK) +
                  (isT128 ? ",sf=nk_tile128" : ",sf=nk_tile256");
              auto packCall = emitFlowCmdCall(
                  moduleOp, sharedRetOp, initBuilder, loc, packSpec, channelId,
                  enablePdl,
                  ValueRange{qBCall.getResult(0), qBCall.getResult(1)},
                  TypeRange{RankedTensorType::get({packedBytes}, i8Ty)},
                  cmdCounter);
              entry.wGlobal = mkG(
                  isT128 ? "__laser_wq_nvfp4_t128_" : "__laser_wq_nvfp4_t256_",
                  packCall.getResult(0));
            } else {
              int64_t packedK = (effK + 1) / 2;
              int64_t numKBlks16 = (effK + 15) / 16;
              int64_t numKTiles16 = (numKBlks16 + 3) / 4;
              int64_t sfbBytes = ((N + 127) / 128) * numKTiles16 * 512;
              std::string qBSpec = "laser_nvfp4_epilogue_gemm_sm120|M=" +
                                   std::to_string(N) + ",N=0,K=" +
                                   std::to_string(effK) +
                                   ",prec=nvfp4,sf=swizzled_128x4";
              auto qBCall = emitFlowCmdCall(
                  moduleOp, sharedRetOp, initBuilder, loc, qBSpec, channelId,
                  enablePdl, ValueRange{initBNK},
                  TypeRange{RankedTensorType::get({N, packedK}, i8Ty),
                            RankedTensorType::get({sfbBytes}, i8Ty)},
                  cmdCounter);
              entry.wGlobal = mkG("__laser_wq_nvfp4_", qBCall.getResult(0));
              entry.sfGlobal = mkG("__laser_wsf_nvfp4_", qBCall.getResult(1));
            }
            cache[key] = entry;
            auto wLoad = entry.wGlobal.createLoadOp(loc, mainBuilder);
            wLoad.setGlobalImmutable(true);
            outW = wLoad.getLoadedGlobalValue();
            if (entry.sfGlobal) {
              auto sfLoad = entry.sfGlobal.createLoadOp(loc, mainBuilder);
              sfLoad.setGlobalImmutable(true);
              outSF = sfLoad.getLoadedGlobalValue();
            }
            return true;
          }
        }
        auto hIt = hoistedSourceMap.find(loadOp.getGlobal());
        if (hIt != hoistedSourceMap.end() &&
            hIt->second.isNK == !bAlreadyNK) {
          auto srcTy = dyn_cast<RankedTensorType>(hIt->second.srcValue.getType());
          if (srcTy && srcTy.getRank() == 2 && srcTy.getDimSize(0) == N &&
              srcTy.getDimSize(1) == K && srcTy.getElementType().isBF16()) {
            resolvedInitLeaf = hIt->second.srcValue.getDefiningOp();
            canonicalKey = hIt->second.srcValue;
            resolvedAlreadyNK = true;
          }
        }
      }
    }

    SmallVector<Operation *> orderedOps;
    if (!resolvedInitLeaf) {
      if (!topFuncOp || topFuncOp->getNumRegions() == 0 ||
          topFuncOp->getRegion(0).empty()) {
        return false;
      }
      Block *entryBlock = &topFuncOp->getRegion(0).front();
      DenseSet<Operation *> visited;
      if (!collectStaticChain(bVal, entryBlock, orderedOps, visited)) {
        return false;
      }
    }

    auto key =
        std::make_tuple(canonicalKey, static_cast<uint8_t>(mode), N, effK);
    auto it = cache.find(key);
    if (it != cache.end()) {
      auto wLoad = it->second.wGlobal.createLoadOp(loc, mainBuilder);
      wLoad.setGlobalImmutable(true);
      outW = wLoad.getLoadedGlobalValue();
      if (it->second.sfGlobal) {
        auto sfLoad = it->second.sfGlobal.createLoadOp(loc, mainBuilder);
        sfLoad.setGlobalImmutable(true);
        outSF = sfLoad.getLoadedGlobalValue();
      }
      return true;
    }

    NamedAttrList dialectAttrs;
    IREE::Util::HoistableAttrInterface::gatherHoistableAttrs(topFuncOp,
                                                             dialectAttrs);

    if (!sharedInitOp) {
      // Insert strictly AFTER the last existing util.global / util.initializer
      // in moduleOp (note: flow.func declarations may sit at the top of
      // moduleOp, so scanning to the last GlobalOp/InitializerOp ensures every
      // hoisted weight global is both declared and initialized beforehand).
      Operation *lastGlobalOrInit = nullptr;
      for (Operation &op : moduleOp.getBody()->getOperations()) {
        if (isa<IREE::Util::GlobalOp, IREE::Util::InitializerOp>(&op)) {
          lastGlobalOrInit = &op;
        }
      }
      OpBuilder anchorBuilder(moduleOp.getContext());
      if (lastGlobalOrInit) {
        anchorBuilder.setInsertionPointAfter(lastGlobalOrInit);
      } else {
        anchorBuilder.setInsertionPointToStart(moduleOp.getBody());
      }
      sharedInitOp = IREE::Util::InitializerOp::create(anchorBuilder, loc);
      sharedInitOp->setDialectAttrs(dialectAttrs);
      sharedInitOp->setAttr("laser.hoisted_init",
                            anchorBuilder.getUnitAttr());
      OpBuilder retBuilder =
          OpBuilder::atBlockEnd(sharedInitOp.addEntryBlock());
      sharedRetOp = IREE::Util::ReturnOp::create(retBuilder, loc);
    }

    OpBuilder modBuilder(sharedInitOp);
    OpBuilder initBuilder(sharedRetOp);

    // Materialize parameter/constant globals directly as flow.tensor.constant
    // inside `sharedInitOp` instead of `util.global.load @__auto.*`, because
    // Stream::PackConstants emits `util.global.store @__auto.*` AFTER
    // `stream.cmd.execute` in combined initializers.
    auto materializeOpInInit = [&](Operation *srcOp,
                                   IRMapping *mapping) -> Value {
      if (auto loadOp = dyn_cast<IREE::Util::GlobalLoadOp>(srcOp)) {
        auto g = moduleOp.lookupSymbol<IREE::Util::GlobalOp>(loadOp.getGlobal());
        if (g && g.getInitialValueAttr() &&
            isa<TypedAttr>(g.getInitialValueAttr())) {
          auto cst = IREE::Flow::TensorConstantOp::create(
              initBuilder, loc, g.getType(),
              cast<TypedAttr>(g.getInitialValueAttr()));
          if (mapping) {
            mapping->map(loadOp.getResult(), cst.getResult());
          }
          return cst.getResult();
        }
      }
      Operation *cloned =
          mapping ? srcOp->clone(*mapping) : initBuilder.clone(*srcOp);
      if (mapping) {
        initBuilder.insert(cloned);
      }
      return cloned->getNumResults() > 0 ? cloned->getResult(0) : Value{};
    };

    Value clonedB;
    if (resolvedInitLeaf) {
      clonedB = materializeOpInInit(resolvedInitLeaf, nullptr);
    } else {
      IRMapping mapping;
      for (Operation *srcOp : orderedOps) {
        (void)materializeOpInInit(srcOp, &mapping);
      }
      clonedB = mapping.lookup(bVal);
    }

    Value initBNK = resolvedAlreadyNK
                        ? clonedB
                        : prepareGemmBMatrixNK(initBuilder, loc, clonedB, K, N);
    if (effK > K) {
      Value zero = arith::ConstantOp::create(
          initBuilder, loc, initBuilder.getZeroAttr(initBuilder.getBF16Type()));
      Value emptyPad = tensor::EmptyOp::create(
          initBuilder, loc, ArrayRef<int64_t>{N, effK},
          initBuilder.getBF16Type());
      Value filledPad =
          linalg::FillOp::create(initBuilder, loc, zero, emptyPad).getResult(0);
      SmallVector<OpFoldResult> offs{initBuilder.getIndexAttr(0),
                                     initBuilder.getIndexAttr(0)};
      SmallVector<OpFoldResult> sizes{initBuilder.getIndexAttr(N),
                                      initBuilder.getIndexAttr(K)};
      SmallVector<OpFoldResult> strides{initBuilder.getIndexAttr(1),
                                        initBuilder.getIndexAttr(1)};
      initBNK = tensor::InsertSliceOp::create(initBuilder, loc, initBNK,
                                              filledPad, offs, sizes, strides)
                    .getResult();
    }

    auto makeGlobal = [&](StringRef prefix, Value valToStore)
        -> IREE::Util::GlobalOp {
      std::string symName;
      do {
        symName = (prefix + Twine(globalCounter++)).str();
      } while (moduleOp.lookupSymbol(symName));
      auto gOp = IREE::Util::GlobalOp::create(
          modBuilder, loc, symName, /*isMutable=*/false, valToStore.getType());
      SymbolTable::setSymbolVisibility(gOp, SymbolTable::Visibility::Private);
      gOp->setDialectAttrs(dialectAttrs);
      gOp.createStoreOp(loc, valToStore, initBuilder);
      return gOp;
    };

    CachedGlobals entry;
    auto i8Ty = initBuilder.getI8Type();
    if (mode == WeightCacheMode::BF16_NK) {
      entry.wGlobal = makeGlobal("__laser_wpad_bf16_", initBNK);
    } else if (mode == WeightCacheMode::MXFP8_NK) {
      int64_t numKBlks = effK / 32;
      int64_t numKTiles = (numKBlks + 3) / 4;
      int64_t sfbBytes = ((N + 127) / 128) * numKTiles * 512;
      auto bFp8Ty = RankedTensorType::get({N, effK}, i8Ty);
      auto sfbTy = RankedTensorType::get({sfbBytes}, i8Ty);
      std::string qBSpec = "laser_mxfp8_epilogue_gemm_sm120|M=" +
                           std::to_string(N) + ",N=0,K=" + std::to_string(effK) +
                           ",sf=swizzled_128x4";
      auto qBCall = emitFlowCmdCall(
          moduleOp, sharedRetOp, initBuilder, loc, qBSpec, channelId,
          enablePdl, ValueRange{initBNK}, TypeRange{bFp8Ty, sfbTy}, cmdCounter);
      entry.wGlobal = makeGlobal("__laser_wq_mxfp8_", qBCall.getResult(0));
      entry.sfGlobal = makeGlobal("__laser_wsf_mxfp8_", qBCall.getResult(1));
    } else if (mode == WeightCacheMode::MXFP8_TILE256) {
      int64_t numKBlks = effK / 32;
      int64_t numKTiles = (numKBlks + 3) / 4;
      int64_t sfbBytes = ((N + 127) / 128) * numKTiles * 512;
      auto bFp8Ty = RankedTensorType::get({N, effK}, i8Ty);
      auto sfbTy = RankedTensorType::get({sfbBytes}, i8Ty);
      std::string qBSpec = "laser_mxfp8_epilogue_gemm_sm120|M=" +
                           std::to_string(N) + ",N=0,K=" + std::to_string(effK) +
                           ",sf=swizzled_128x4";
      auto qBCall = emitFlowCmdCall(
          moduleOp, sharedRetOp, initBuilder, loc, qBSpec, channelId,
          enablePdl, ValueRange{initBNK}, TypeRange{bFp8Ty, sfbTy}, cmdCounter);
      int64_t packedBytes = (N / 16) * (effK / 32) * 544;
      auto packedTy = RankedTensorType::get({packedBytes}, i8Ty);
      std::string packSpec = "laser_curated_tile_mxfp8_sm120|M=" +
                             std::to_string(N) + ",N=0,K=" +
                             std::to_string(effK) + ",sf=nk_tile256";
      auto packCall = emitFlowCmdCall(
          moduleOp, sharedRetOp, initBuilder, loc, packSpec, channelId,
          enablePdl, ValueRange{qBCall.getResult(0), qBCall.getResult(1)},
          TypeRange{packedTy}, cmdCounter);
      entry.wGlobal = makeGlobal("__laser_wq_nk256_", packCall.getResult(0));
    } else if (mode == WeightCacheMode::INT8_B32) {
      auto bInt8Ty = RankedTensorType::get({N, effK}, i8Ty);
      auto sfbTy =
          RankedTensorType::get({N, effK / 32}, initBuilder.getBF16Type());
      std::string qBSpec = "laser_quantize_int8_b32_sm120|M=" +
                           std::to_string(N) + ",N=0,K=" +
                           std::to_string(effK) + ",sf=linear,op_kind=0";
      auto qBCall = emitFlowCmdCall(
          moduleOp, sharedRetOp, initBuilder, loc, qBSpec, channelId,
          enablePdl, ValueRange{initBNK}, TypeRange{bInt8Ty, sfbTy}, cmdCounter);
      entry.wGlobal = makeGlobal("__laser_wq_int8_", qBCall.getResult(0));
      entry.sfGlobal = makeGlobal("__laser_wsf_int8_", qBCall.getResult(1));
    } else if (mode == WeightCacheMode::NVFP4_TILE128 ||
               mode == WeightCacheMode::NVFP4_TILE256) {
      int64_t packedK = (effK + 1) / 2;
      int64_t numKBlks16 = (effK + 15) / 16;
      int64_t numKTiles16 = (numKBlks16 + 3) / 4;
      int64_t sfbBytes = ((N + 127) / 128) * numKTiles16 * 512;
      auto bFp4Ty = RankedTensorType::get({N, packedK}, i8Ty);
      auto sfbTy = RankedTensorType::get({sfbBytes}, i8Ty);
      std::string qBSpec = "laser_nvfp4_epilogue_gemm_sm120|M=" +
                           std::to_string(N) + ",N=0,K=" + std::to_string(effK) +
                           ",prec=nvfp4,sf=swizzled_128x4";
      auto qBCall = emitFlowCmdCall(
          moduleOp, sharedRetOp, initBuilder, loc, qBSpec, channelId,
          enablePdl, ValueRange{initBNK}, TypeRange{bFp4Ty, sfbTy}, cmdCounter);
      bool isT128 = (mode == WeightCacheMode::NVFP4_TILE128);
      int64_t packedBytes = isT128 ? ((N / 128) * (effK / 128) * 9216)
                                   : ((N / 256) * (effK / 128) * 18432);
      auto packedTy = RankedTensorType::get({packedBytes}, i8Ty);
      std::string packSpec =
          "laser_pack_nvfp4_nk_tile_sm120|M=" + std::to_string(N) +
          ",N=0,K=" + std::to_string(effK) +
          (isT128 ? ",sf=nk_tile128" : ",sf=nk_tile256");
      auto packCall = emitFlowCmdCall(
          moduleOp, sharedRetOp, initBuilder, loc, packSpec, channelId,
          enablePdl, ValueRange{qBCall.getResult(0), qBCall.getResult(1)},
          TypeRange{packedTy}, cmdCounter);
      entry.wGlobal = makeGlobal(
          isT128 ? "__laser_wq_nvfp4_t128_" : "__laser_wq_nvfp4_t256_",
          packCall.getResult(0));
    } else {
      int64_t packedK = (effK + 1) / 2;
      int64_t numKBlks16 = (effK + 15) / 16;
      int64_t numKTiles16 = (numKBlks16 + 3) / 4;
      int64_t sfbBytes = ((N + 127) / 128) * numKTiles16 * 512;
      auto bFp4Ty = RankedTensorType::get({N, packedK}, i8Ty);
      auto sfbTy = RankedTensorType::get({sfbBytes}, i8Ty);
      std::string qBSpec = "laser_nvfp4_epilogue_gemm_sm120|M=" +
                           std::to_string(N) + ",N=0,K=" + std::to_string(effK) +
                           ",prec=nvfp4,sf=swizzled_128x4";
      auto qBCall = emitFlowCmdCall(
          moduleOp, sharedRetOp, initBuilder, loc, qBSpec, channelId,
          enablePdl, ValueRange{initBNK}, TypeRange{bFp4Ty, sfbTy}, cmdCounter);
      entry.wGlobal = makeGlobal("__laser_wq_nvfp4_", qBCall.getResult(0));
      entry.sfGlobal = makeGlobal("__laser_wsf_nvfp4_", qBCall.getResult(1));
    }

    cache[key] = entry;

    auto wLoad = entry.wGlobal.createLoadOp(loc, mainBuilder);
    wLoad.setGlobalImmutable(true);
    outW = wLoad.getLoadedGlobalValue();
    if (entry.sfGlobal) {
      auto sfLoad = entry.sfGlobal.createLoadOp(loc, mainBuilder);
      sfLoad.setGlobalImmutable(true);
      outSF = sfLoad.getLoadedGlobalValue();
    }
    return true;
  }

  // Checks if `bVal` can be resolved/materialized inside `sharedInitOp` as a
  // static `[N, K]` BF16 weight (without creating any runtime dependency on
  // mutable globals). Does not mutate IR.
  bool canHoistStaticWeight(Operation *topFuncOp, Value bVal, bool bAlreadyNK,
                            int64_t K, int64_t N) {
    ensureIndexed();
    Value probe = bVal;
    if (!bAlreadyNK) {
      if (auto col = dyn_cast_or_null<tensor::CollapseShapeOp>(
              probe.getDefiningOp())) {
        probe = col.getSrc();
      }
    }
    if (auto loadOp =
            dyn_cast_or_null<IREE::Util::GlobalLoadOp>(probe.getDefiningOp())) {
      if (auto sIt = sharedInitValues.find(loadOp.getGlobal());
          sIt != sharedInitValues.end()) {
        auto srcTy = dyn_cast<RankedTensorType>(sIt->second.getType());
        if (srcTy && srcTy.getRank() == 2 && srcTy.getDimSize(0) == N &&
            srcTy.getDimSize(1) == K && srcTy.getElementType().isBF16()) {
          return true;
        }
      }
      auto hIt = hoistedSourceMap.find(loadOp.getGlobal());
      if (hIt != hoistedSourceMap.end() && hIt->second.isNK == !bAlreadyNK) {
        auto srcTy = dyn_cast<RankedTensorType>(hIt->second.srcValue.getType());
        if (srcTy && srcTy.getRank() == 2 && srcTy.getDimSize(0) == N &&
            srcTy.getDimSize(1) == K && srcTy.getElementType().isBF16()) {
          return true;
        }
      }
    }
    if (!topFuncOp || topFuncOp->getNumRegions() == 0 ||
        topFuncOp->getRegion(0).empty()) {
      return false;
    }
    Block *entryBlock = &topFuncOp->getRegion(0).front();
    SmallVector<Operation *> orderedOps;
    DenseSet<Operation *> visited;
    return collectStaticChain(bVal, entryBlock, orderedOps, visited);
  }

  // Materializes a single `[N, K]` BF16 weight inside `initBuilder` (part of
  // `sharedInitOp`), resolving through `@__hoisted_tensor_*` if applicable.
  Value materializeNKInInit(Operation *topFuncOp, OpBuilder &initBuilder,
                            Location loc, Value bVal, bool bAlreadyNK,
                            int64_t K, int64_t N) {
    ensureIndexed();
    Operation *resolvedInitLeaf = nullptr;
    bool resolvedAlreadyNK = bAlreadyNK;
    {
      Value probe = bVal;
      if (!bAlreadyNK) {
        if (auto col = dyn_cast_or_null<tensor::CollapseShapeOp>(
                probe.getDefiningOp())) {
          probe = col.getSrc();
        }
      }
      if (auto loadOp =
              dyn_cast_or_null<IREE::Util::GlobalLoadOp>(probe.getDefiningOp())) {
        auto sIt = sharedInitValues.find(loadOp.getGlobal());
        if (sIt != sharedInitValues.end()) {
          auto srcTy = dyn_cast<RankedTensorType>(sIt->second.getType());
          if (srcTy && srcTy.getRank() == 2 && srcTy.getDimSize(0) == N &&
              srcTy.getDimSize(1) == K && srcTy.getElementType().isBF16()) {
            return sIt->second;
          }
        }
        auto hIt = hoistedSourceMap.find(loadOp.getGlobal());
        if (hIt != hoistedSourceMap.end() &&
            hIt->second.isNK == !bAlreadyNK) {
          auto srcTy =
              dyn_cast<RankedTensorType>(hIt->second.srcValue.getType());
          if (srcTy && srcTy.getRank() == 2 && srcTy.getDimSize(0) == N &&
              srcTy.getDimSize(1) == K && srcTy.getElementType().isBF16()) {
            resolvedInitLeaf = hIt->second.srcValue.getDefiningOp();
            resolvedAlreadyNK = true;
          }
        }
      }
    }

    auto materializeOpInInit = [&](Operation *srcOp,
                                   IRMapping *mapping) -> Value {
      if (auto loadOp = dyn_cast<IREE::Util::GlobalLoadOp>(srcOp)) {
        auto g = moduleOp.lookupSymbol<IREE::Util::GlobalOp>(loadOp.getGlobal());
        if (g && g.getInitialValueAttr() &&
            isa<TypedAttr>(g.getInitialValueAttr())) {
          auto cst = IREE::Flow::TensorConstantOp::create(
              initBuilder, loc, g.getType(),
              cast<TypedAttr>(g.getInitialValueAttr()));
          if (mapping) {
            mapping->map(loadOp.getResult(), cst.getResult());
          }
          return cst.getResult();
        }
      }
      Operation *cloned =
          mapping ? srcOp->clone(*mapping) : initBuilder.clone(*srcOp);
      if (mapping) {
        initBuilder.insert(cloned);
      }
      return cloned->getNumResults() > 0 ? cloned->getResult(0) : Value{};
    };

    Value clonedB;
    if (resolvedInitLeaf) {
      clonedB = materializeOpInInit(resolvedInitLeaf, nullptr);
    } else {
      Block *entryBlock = &topFuncOp->getRegion(0).front();
      SmallVector<Operation *> orderedOps;
      DenseSet<Operation *> visited;
      if (!collectStaticChain(bVal, entryBlock, orderedOps, visited)) {
        return Value{};
      }
      IRMapping mapping;
      for (Operation *srcOp : orderedOps) {
        (void)materializeOpInInit(srcOp, &mapping);
      }
      clonedB = mapping.lookup(bVal);
    }
    return resolvedAlreadyNK
               ? clonedB
               : prepareGemmBMatrixNK(initBuilder, loc, clonedB, K, N);
  }

  void ensureSharedInit(Operation *topFuncOp, Location loc,
                        NamedAttrList &dialectAttrs) {
    IREE::Util::HoistableAttrInterface::gatherHoistableAttrs(topFuncOp,
                                                             dialectAttrs);
    if (!sharedInitOp) {
      Operation *lastGlobalOrInit = nullptr;
      for (Operation &op : moduleOp.getBody()->getOperations()) {
        if (isa<IREE::Util::GlobalOp, IREE::Util::InitializerOp>(&op)) {
          lastGlobalOrInit = &op;
        }
      }
      OpBuilder anchorBuilder(moduleOp.getContext());
      if (lastGlobalOrInit) {
        anchorBuilder.setInsertionPointAfter(lastGlobalOrInit);
      } else {
        anchorBuilder.setInsertionPointToStart(moduleOp.getBody());
      }
      sharedInitOp = IREE::Util::InitializerOp::create(anchorBuilder, loc);
      sharedInitOp->setDialectAttrs(dialectAttrs);
      sharedInitOp->setAttr("laser.hoisted_init",
                            anchorBuilder.getUnitAttr());
      OpBuilder retBuilder =
          OpBuilder::atBlockEnd(sharedInitOp.addEntryBlock());
      sharedRetOp = IREE::Util::ReturnOp::create(retBuilder, loc);
    }
  }

  // Concatenates sibling static weights [N_i, K] along dim 0 inside
  // `sharedInitOp` into [N_tot, K], optionally quantizing once in `@__init`,
  // and loads the immutable global(s) at `mainBuilder`.
  bool getOrHoistConcatWeights(Operation *topFuncOp, OpBuilder &mainBuilder,
                               Location loc, ArrayRef<Value> bVals,
                               ArrayRef<bool> bAlreadyNKs,
                               ArrayRef<int64_t> nSizes, int64_t K,
                               WeightCacheMode mode, int32_t channelId,
                               bool enablePdl, Value &outW, Value &outSF,
                               ArrayRef<Value> biasVals = {},
                               Value *outConcatBias = nullptr,
                               int64_t padTotalN = 0) {
    if (bVals.size() != nSizes.size() || bVals.size() != bAlreadyNKs.size() ||
        bVals.empty()) {
      return false;
    }
    int64_t totalN = 0;
    for (size_t i = 0; i < bVals.size(); ++i) {
      if (!canHoistStaticWeight(topFuncOp, bVals[i], bAlreadyNKs[i], K,
                                nSizes[i])) {
        return false;
      }
      totalN += nSizes[i];
    }
    if (!biasVals.empty()) {
      if (biasVals.size() != bVals.size()) return false;
      Block *entryBlock = &topFuncOp->getRegion(0).front();
      for (Value bv : biasVals) {
        SmallVector<Operation *> tmpOps;
        DenseSet<Operation *> tmpVisited;
        if (!bv || !collectStaticChain(bv, entryBlock, tmpOps, tmpVisited)) {
          return false;
        }
      }
    }

    NamedAttrList dialectAttrs;
    ensureSharedInit(topFuncOp, loc, dialectAttrs);
    OpBuilder modBuilder(sharedInitOp);
    OpBuilder initBuilder(sharedRetOp);

    auto makeGlobal = [&](StringRef prefix, Value valToStore)
        -> IREE::Util::GlobalOp {
      std::string symName;
      do {
        symName = (prefix + Twine(globalCounter++)).str();
      } while (moduleOp.lookupSymbol(symName));
      auto gOp = IREE::Util::GlobalOp::create(
          modBuilder, loc, symName, /*isMutable=*/false, valToStore.getType());
      SymbolTable::setSymbolVisibility(gOp, SymbolTable::Visibility::Private);
      gOp->setDialectAttrs(dialectAttrs);
      gOp.createStoreOp(loc, valToStore, initBuilder);
      return gOp;
    };

    int64_t effTotalN =
        (mode == WeightCacheMode::BF16_NK && padTotalN > totalN) ? padTotalN
                                                                 : totalN;
    auto bf16Ty = initBuilder.getBF16Type();
    Value catNK =
        tensor::EmptyOp::create(initBuilder, loc,
                                ArrayRef<int64_t>{effTotalN, K}, bf16Ty)
            .getResult();
    if (effTotalN > totalN) {
      Value zero = arith::ConstantOp::create(
          initBuilder, loc, initBuilder.getZeroAttr(bf16Ty));
      catNK = linalg::FillOp::create(initBuilder, loc, zero, catNK).getResult(0);
    }
    int64_t rowOff = 0;
    for (size_t i = 0; i < bVals.size(); ++i) {
      Value bNK = materializeNKInInit(topFuncOp, initBuilder, loc, bVals[i],
                                      bAlreadyNKs[i], K, nSizes[i]);
      if (!bNK) return false;
      SmallVector<OpFoldResult> offs{initBuilder.getIndexAttr(rowOff),
                                     initBuilder.getIndexAttr(0)};
      SmallVector<OpFoldResult> sizes{initBuilder.getIndexAttr(nSizes[i]),
                                      initBuilder.getIndexAttr(K)};
      SmallVector<OpFoldResult> strides{initBuilder.getIndexAttr(1),
                                        initBuilder.getIndexAttr(1)};
      catNK = tensor::InsertSliceOp::create(initBuilder, loc, bNK, catNK, offs,
                                            sizes, strides)
                  .getResult();
      rowOff += nSizes[i];
    }

    auto i8Ty = initBuilder.getI8Type();
    if (mode == WeightCacheMode::BF16_NK) {
      auto wGlob = makeGlobal("__laser_wcat_bf16_", catNK);
      auto wLoad = wGlob.createLoadOp(loc, mainBuilder);
      wLoad.setGlobalImmutable(true);
      outW = wLoad.getLoadedGlobalValue();
      outSF = Value{};
    } else if (mode == WeightCacheMode::MXFP8_NK) {
      int64_t numKBlks = K / 32;
      int64_t numKTiles = (numKBlks + 3) / 4;
      int64_t sfbBytes = ((totalN + 127) / 128) * numKTiles * 512;
      auto bFp8Ty = RankedTensorType::get({totalN, K}, i8Ty);
      auto sfbTy = RankedTensorType::get({sfbBytes}, i8Ty);
      std::string qBSpec = "laser_mxfp8_epilogue_gemm_sm120|M=" +
                           std::to_string(totalN) + ",N=0,K=" +
                           std::to_string(K) + ",sf=swizzled_128x4";
      auto qBCall = emitFlowCmdCall(moduleOp, sharedRetOp, initBuilder, loc,
                                    qBSpec, channelId, enablePdl,
                                    ValueRange{catNK}, TypeRange{bFp8Ty, sfbTy},
                                    cmdCounter);
      auto wGlob = makeGlobal("__laser_wcat_mxfp8_", qBCall.getResult(0));
      auto sfGlob = makeGlobal("__laser_wsfcat_mxfp8_", qBCall.getResult(1));
      auto wLoad = wGlob.createLoadOp(loc, mainBuilder);
      wLoad.setGlobalImmutable(true);
      outW = wLoad.getLoadedGlobalValue();
      auto sfLoad = sfGlob.createLoadOp(loc, mainBuilder);
      sfLoad.setGlobalImmutable(true);
      outSF = sfLoad.getLoadedGlobalValue();
    } else if (mode == WeightCacheMode::INT8_B32) {
      auto bInt8Ty = RankedTensorType::get({totalN, K}, i8Ty);
      auto sfbTy =
          RankedTensorType::get({totalN, K / 32}, initBuilder.getBF16Type());
      std::string qBSpec = "laser_quantize_int8_b32_sm120|M=" +
                           std::to_string(totalN) + ",N=0,K=" +
                           std::to_string(K) + ",sf=linear,op_kind=0";
      auto qBCall = emitFlowCmdCall(moduleOp, sharedRetOp, initBuilder, loc,
                                    qBSpec, channelId, enablePdl,
                                    ValueRange{catNK}, TypeRange{bInt8Ty, sfbTy},
                                    cmdCounter);
      auto wGlob = makeGlobal("__laser_wcat_int8_", qBCall.getResult(0));
      auto sfGlob = makeGlobal("__laser_wsfcat_int8_", qBCall.getResult(1));
      auto wLoad = wGlob.createLoadOp(loc, mainBuilder);
      wLoad.setGlobalImmutable(true);
      outW = wLoad.getLoadedGlobalValue();
      auto sfLoad = sfGlob.createLoadOp(loc, mainBuilder);
      sfLoad.setGlobalImmutable(true);
      outSF = sfLoad.getLoadedGlobalValue();
    } else {
      int64_t packedK = (K + 1) / 2;
      int64_t numKBlks16 = (K + 15) / 16;
      int64_t numKTiles16 = (numKBlks16 + 3) / 4;
      int64_t sfbBytes = ((totalN + 127) / 128) * numKTiles16 * 512;
      auto bFp4Ty = RankedTensorType::get({totalN, packedK}, i8Ty);
      auto sfbTy = RankedTensorType::get({sfbBytes}, i8Ty);
      std::string qBSpec = "laser_nvfp4_epilogue_gemm_sm120|M=" +
                           std::to_string(totalN) + ",N=0,K=" +
                           std::to_string(K) + ",prec=nvfp4,sf=swizzled_128x4";
      auto qBCall = emitFlowCmdCall(moduleOp, sharedRetOp, initBuilder, loc,
                                    qBSpec, channelId, enablePdl,
                                    ValueRange{catNK}, TypeRange{bFp4Ty, sfbTy},
                                    cmdCounter);
      auto wGlob = makeGlobal("__laser_wcat_nvfp4_", qBCall.getResult(0));
      auto sfGlob = makeGlobal("__laser_wsfcat_nvfp4_", qBCall.getResult(1));
      auto wLoad = wGlob.createLoadOp(loc, mainBuilder);
      wLoad.setGlobalImmutable(true);
      outW = wLoad.getLoadedGlobalValue();
      auto sfLoad = sfGlob.createLoadOp(loc, mainBuilder);
      sfLoad.setGlobalImmutable(true);
      outSF = sfLoad.getLoadedGlobalValue();
    }

    if (outConcatBias && !biasVals.empty()) {
      Block *entryBlock = &topFuncOp->getRegion(0).front();
      Value catBias =
          tensor::EmptyOp::create(initBuilder, loc,
                                  ArrayRef<int64_t>{effTotalN}, bf16Ty)
              .getResult();
      if (effTotalN > totalN) {
        Value zero = arith::ConstantOp::create(
            initBuilder, loc, initBuilder.getZeroAttr(bf16Ty));
        catBias =
            linalg::FillOp::create(initBuilder, loc, zero, catBias).getResult(0);
      }
      int64_t bOff = 0;
      for (size_t i = 0; i < biasVals.size(); ++i) {
        SmallVector<Operation *> ops;
        DenseSet<Operation *> visited;
        collectStaticChain(biasVals[i], entryBlock, ops, visited);
        IRMapping mapping;
        for (Operation *srcOp : ops) {
          if (auto loadOp = dyn_cast<IREE::Util::GlobalLoadOp>(srcOp)) {
            auto g =
                moduleOp.lookupSymbol<IREE::Util::GlobalOp>(loadOp.getGlobal());
            if (g && g.getInitialValueAttr() &&
                isa<TypedAttr>(g.getInitialValueAttr())) {
              auto cst = IREE::Flow::TensorConstantOp::create(
                  initBuilder, loc, g.getType(),
                  cast<TypedAttr>(g.getInitialValueAttr()));
              mapping.map(loadOp.getResult(), cst.getResult());
              continue;
            }
          }
          Operation *cloned = srcOp->clone(mapping);
          initBuilder.insert(cloned);
        }
        Value b1d = mapping.lookup(biasVals[i]);
        auto bTy = cast<RankedTensorType>(b1d.getType());
        if (bTy.getRank() > 1) {
          SmallVector<ReassociationIndices> reassoc(1);
          for (int64_t d = 0; d < bTy.getRank(); ++d) reassoc[0].push_back(d);
          b1d = tensor::CollapseShapeOp::create(
                    initBuilder, loc, RankedTensorType::get({nSizes[i]}, bf16Ty),
                    b1d, reassoc)
                    .getResult();
        }
        SmallVector<OpFoldResult> offs{initBuilder.getIndexAttr(bOff)};
        SmallVector<OpFoldResult> sizes{initBuilder.getIndexAttr(nSizes[i])};
        SmallVector<OpFoldResult> strides{initBuilder.getIndexAttr(1)};
        catBias = tensor::InsertSliceOp::create(initBuilder, loc, b1d, catBias,
                                                offs, sizes, strides)
                      .getResult();
        bOff += nSizes[i];
      }
      auto bGlob = makeGlobal("__laser_bcat_bf16_", catBias);
      auto bLoad = bGlob.createLoadOp(loc, mainBuilder);
      bLoad.setGlobalImmutable(true);
      *outConcatBias = bLoad.getLoadedGlobalValue();
    }
    return true;
  }
};

// Strips trivial rank-reshaping collapse/expand ops on activations so sibling
// GEMMs sharing the same underlying tensor hit the same quantized cache entry.
static Value canonicalizeActivationKey(Value v, int64_t M, int64_t K) {
  Value cur = v;
  for (int hop = 0; hop < 4; ++hop) {
    if (auto col = dyn_cast_or_null<tensor::CollapseShapeOp>(cur.getDefiningOp())) {
      auto srcTy = dyn_cast<RankedTensorType>(col.getSrc().getType());
      if (srcTy && srcTy.hasStaticShape() && srcTy.getNumElements() == M * K &&
          srcTy.getDimSize(srcTy.getRank() - 1) == K) {
        cur = col.getSrc();
        continue;
      }
    } else if (auto exp = dyn_cast_or_null<tensor::ExpandShapeOp>(cur.getDefiningOp())) {
      auto srcTy = dyn_cast<RankedTensorType>(exp.getSrc().getType());
      if (srcTy && srcTy.hasStaticShape() && srcTy.getNumElements() == M * K &&
          srcTy.getDimSize(srcTy.getRank() - 1) == K) {
        cur = exp.getSrc();
        continue;
      }
    }
    break;
  }
  return cur;
}

struct QuantizedActivationCache {
  // Key: (parentBlock, canonicalA, M, K, precMode /*1=MXFP8, 2=NVFP4*/)
  using Key = std::tuple<Block *, Value, int64_t, int64_t, int>;
  llvm::DenseMap<Key, std::pair<Value, Value>> entries;

  std::pair<Value, Value> getOrEmit(mlir::ModuleOp moduleOp,
                                    Operation *anchorOp, OpBuilder &builder,
                                    Location loc, Value a2d, int64_t M,
                                    int64_t K, int precMode, int32_t channelId,
                                    bool enablePdl, int64_t &cmdCounter) {
    Value keyVal = canonicalizeActivationKey(a2d, M, K);
    Block *blk = anchorOp->getBlock();
    Key k{blk, keyVal, M, K, precMode};
    auto it = entries.find(k);
    if (it != entries.end()) {
      Operation *defQ = it->second.first.getDefiningOp();
      if (defQ && defQ->getBlock() == blk && defQ->isBeforeInBlock(anchorOp)) {
        return it->second;
      }
    }

    auto i8Ty = builder.getI8Type();
    IREE::Flow::CallOp qACall;
    if (precMode == 2) {
      int64_t packedK = (K + 1) / 2;
      int64_t numKBlks16 = (K + 15) / 16;
      int64_t numKTiles16 = (numKBlks16 + 3) / 4;
      int64_t sfaBytes = ((M + 127) / 128) * numKTiles16 * 512;
      auto aFp4Ty = RankedTensorType::get({M, packedK}, i8Ty);
      auto sfaTy = RankedTensorType::get({sfaBytes}, i8Ty);
      std::string qASpec = "laser_nvfp4_epilogue_gemm_sm120|M=" +
                           std::to_string(M) + ",N=0,K=" + std::to_string(K) +
                           ",prec=nvfp4,sf=swizzled_128x4";
      qACall = emitFlowCmdCall(moduleOp, anchorOp, builder, loc, qASpec,
                               channelId, enablePdl, ValueRange{a2d},
                               TypeRange{aFp4Ty, sfaTy}, cmdCounter);
    } else {
      int64_t numKBlks = K / 32;
      int64_t numKTiles = (numKBlks + 3) / 4;
      int64_t sfaBytes = ((M + 127) / 128) * numKTiles * 512;
      auto aFp8Ty = RankedTensorType::get({M, K}, i8Ty);
      auto sfaTy = RankedTensorType::get({sfaBytes}, i8Ty);
      std::string qASpec = "laser_mxfp8_epilogue_gemm_sm120|M=" +
                           std::to_string(M) + ",N=0,K=" + std::to_string(K) +
                           ",sf=swizzled_128x4";
      qACall = emitFlowCmdCall(moduleOp, anchorOp, builder, loc, qASpec,
                               channelId, enablePdl, ValueRange{a2d},
                               TypeRange{aFp8Ty, sfaTy}, cmdCounter);
    }
    std::pair<Value, Value> res{qACall.getResult(0), qACall.getResult(1)};
    entries[k] = res;
    return res;
  }
};

static bool isBinaryElementwiseMul(linalg::GenericOp gen, Value &inA,
                                   Value &inB) {
  if (!gen || gen.getNumDpsInputs() != 2 || gen.getNumReductionLoops() != 0) {
    return false;
  }
  auto maps = gen.getIndexingMapsArray();
  if (maps.size() != 3 || !maps[0].isIdentity() || !maps[1].isIdentity() ||
      !maps[2].isIdentity()) {
    return false;
  }
  bool hasMul = false;
  for (Operation &inner : gen.getRegion().front()) {
    if (isa<arith::MulFOp>(inner)) {
      hasMul = true;
    } else if (!isa<linalg::YieldOp>(inner)) {
      return false;
    }
  }
  if (!hasMul) return false;
  inA = gen.getDpsInputOperand(0)->get();
  inB = gen.getDpsInputOperand(1)->get();
  return true;
}

static bool feedsSwiGluAfterSilu(Value siluOut) {
  if (!siluOut.hasOneUse()) return false;
  auto gen = dyn_cast<linalg::GenericOp>(*siluOut.getUsers().begin());
  Value a, b;
  return isBinaryElementwiseMul(gen, a, b);
}

static bool tryLowerGemmOpToFlowCall(mlir::ModuleOp moduleOp, Operation *mmOp,
                                     StringRef candKernelId, StringRef quantTier,
                                     int32_t channelId, bool enablePdl,
                                     int64_t mxfp8MinM, WeightHoister &hoister,
                                     QuantizedActivationCache &actCache,
                                     int64_t &cmdCounter) {
  Value aVal, bVal;
  int64_t batch = 1, seqLen = 0, M = 0, N = 0, K = 0;
  bool isRank3Out = false;
  bool bAlreadyNK = false;

  if (auto mm = dyn_cast<linalg::MatmulOp>(mmOp)) {
    aVal = mm.getInputs()[0];
    bVal = mm.getInputs()[1];
    auto aTy = dyn_cast<RankedTensorType>(aVal.getType());
    auto bTy = dyn_cast<RankedTensorType>(bVal.getType());
    if (!aTy || !bTy || !aTy.hasStaticShape() || !bTy.hasStaticShape() ||
        aTy.getRank() != 2 || bTy.getRank() != 2 ||
        !aTy.getElementType().isBF16() || !bTy.getElementType().isBF16()) {
      return false;
    }
    auto maps = mm.getIndexingMapsArray();
    MLIRContext *ctx = mm.getContext();
    auto d0 = getAffineDimExpr(0, ctx);
    auto d1 = getAffineDimExpr(1, ctx);
    auto d2 = getAffineDimExpr(2, ctx);
    if (maps.size() == 3 &&
        maps[0] == AffineMap::get(3, 0, {d0, d2}, ctx) &&
        maps[2] == AffineMap::get(3, 0, {d0, d1}, ctx)) {
      if (maps[1] == AffineMap::get(3, 0, {d2, d1}, ctx)) {
        M = aTy.getDimSize(0);
        K = aTy.getDimSize(1);
        N = bTy.getDimSize(1);
        if (bTy.getDimSize(0) != K) return false;
        bAlreadyNK = false;
      } else if (maps[1] == AffineMap::get(3, 0, {d1, d2}, ctx)) {
        M = aTy.getDimSize(0);
        K = aTy.getDimSize(1);
        N = bTy.getDimSize(0);
        if (bTy.getDimSize(1) != K) return false;
        bAlreadyNK = true;
      } else {
        return false;
      }
    } else {
      return false;
    }
    seqLen = M;
  } else if (auto bmm = dyn_cast<linalg::BatchMatmulOp>(mmOp)) {
    aVal = bmm.getInputs()[0];
    bVal = bmm.getInputs()[1];
    auto aTy = dyn_cast<RankedTensorType>(aVal.getType());
    auto bTy = dyn_cast<RankedTensorType>(bVal.getType());
    if (!aTy || !bTy || !aTy.hasStaticShape() || !bTy.hasStaticShape() ||
        aTy.getRank() != 3 ||
        (bTy.getRank() != 2 &&
         (bTy.getRank() != 3 ||
          (bTy.getDimSize(0) != aTy.getDimSize(0) &&
           bTy.getDimSize(0) != 1))) ||
        !aTy.getElementType().isBF16() || !bTy.getElementType().isBF16()) {
      return false;
    }
    auto maps = bmm.getIndexingMapsArray();
    MLIRContext *ctx = bmm.getContext();
    auto d0 = getAffineDimExpr(0, ctx);
    auto d1 = getAffineDimExpr(1, ctx);
    auto d2 = getAffineDimExpr(2, ctx);
    auto d3 = getAffineDimExpr(3, ctx);
    if (maps.size() != 3 ||
        maps[0] != AffineMap::get(4, 0, {d0, d1, d3}, ctx) ||
        maps[2] != AffineMap::get(4, 0, {d0, d1, d2}, ctx)) {
      return false;
    }
    batch = aTy.getDimSize(0);
    seqLen = aTy.getDimSize(1);
    M = batch * seqLen;
    K = aTy.getDimSize(2);
    if (bTy.getRank() == 2) {
      if (maps[1] == AffineMap::get(4, 0, {d3, d2}, ctx)) {
        N = bTy.getDimSize(1);
        if (bTy.getDimSize(0) != K) return false;
        bAlreadyNK = false;
      } else if (maps[1] == AffineMap::get(4, 0, {d2, d3}, ctx)) {
        N = bTy.getDimSize(0);
        if (bTy.getDimSize(1) != K) return false;
        bAlreadyNK = true;
      } else {
        return false;
      }
    } else {
      if (maps[1] == AffineMap::get(4, 0, {d0, d3, d2}, ctx)) {
        N = bTy.getDimSize(2);
        if (bTy.getDimSize(1) != K) return false;
        bAlreadyNK = false;
      } else if (maps[1] == AffineMap::get(4, 0, {d0, d2, d3}, ctx)) {
        N = bTy.getDimSize(1);
        if (bTy.getDimSize(2) != K) return false;
        bAlreadyNK = true;
      } else {
        return false;
      }
      if (bTy.getDimSize(0) == 1) {
        if (bAlreadyNK || batch > 1) {
          OpBuilder tmpBuilder(mmOp);
          bVal = collapseRank3BatchTo2D(tmpBuilder, mmOp->getLoc(), bVal);
        }
      } else if (batch > 1) {
        OpBuilder tmpBuilder(mmOp);
        int64_t bD1 = bAlreadyNK ? N : K;
        int64_t bD2 = bAlreadyNK ? K : N;
        Value unwrappedB = unwrapBatchInvariantB(tmpBuilder, mmOp->getLoc(),
                                                 bVal, batch, bD1, bD2);
        if (!unwrappedB) {
          return false;
        }
        bVal = unwrappedB;
        if (bAlreadyNK) {
          bVal = collapseRank3BatchTo2D(tmpBuilder, mmOp->getLoc(), bVal);
        }
      } else if (bAlreadyNK) {
        OpBuilder tmpBuilder(mmOp);
        bVal = collapseRank3BatchTo2D(tmpBuilder, mmOp->getLoc(), bVal);
      }
    }
    isRank3Out = true;
  } else if (isBatchedContractionGeneric(mmOp, &batch, &seqLen, &N, &K,
                                         &isRank3Out)) {
    auto gen = cast<linalg::GenericOp>(mmOp);
    aVal = gen.getDpsInputOperand(0)->get();
    bVal = gen.getDpsInputOperand(1)->get();
    M = batch * seqLen;
    bAlreadyNK = true;
  } else {
    return false;
  }

  if (M <= 0 || N <= 0 || K <= 0) {
    return false;
  }
  int64_t rawK = K;
  bool needsKPad = (K % 4 != 0);
  if (needsKPad) {
    Operation *topCheck = mmOp;
    while (topCheck && topCheck->getParentOp() != moduleOp.getOperation()) {
      topCheck = topCheck->getParentOp();
    }
    if (!hoister.canHoistStaticWeight(topCheck, bVal, bAlreadyNK, K, N)) {
      return false;
    }
    K = ((K + 31) / 32) * 32;
  }

  // Follow output through optional collapse_shape/expand_shape chain +
  // truncf(f32->bf16).
  SmallVector<Operation *> deadChainOps;
  SmallVector<Operation *> preTruncShapeOps;
  bool trailingDimChanged = false;
  Value targetVal = mmOp->getResult(0);
  auto resTy = dyn_cast<RankedTensorType>(targetVal.getType());
  if (!resTy) {
    return false;
  }
  if (resTy.getElementType().isF32()) {
    Value cur = targetVal;
    while (cur.hasOneUse()) {
      Operation *u = *cur.getUsers().begin();
      if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(u)) {
        deadChainOps.push_back(u);
        preTruncShapeOps.push_back(u);
        auto uTy = cast<RankedTensorType>(u->getResult(0).getType());
        if (uTy.getDimSize(uTy.getRank() - 1) != N) {
          trailingDimChanged = true;
        }
        cur = u->getResult(0);
      } else {
        break;
      }
    }
    if (!cur.hasOneUse()) {
      return false;
    }
    auto truncGen = dyn_cast<linalg::GenericOp>(*cur.getUsers().begin());
    if (!truncGen || !isPureTruncF32ToBF16(truncGen)) {
      return false;
    }
    deadChainOps.push_back(truncGen);
    targetVal = truncGen.getResult(0);
  } else if (!resTy.getElementType().isBF16()) {
    return false;
  }

  // Absorb 1D bias / activation epilogues when trailing dim is still N
  // (rank 2 {M, N} or rank 3 {batch, seqLen, N}), OR when trailing dim N was
  // expanded to suffix dims [H, D] or [3, H, D] whose product == N.
  std::string epiStr;
  bool geluIsErf = false;
  Value biasVal;
  auto targetTy = cast<RankedTensorType>(targetVal.getType());
  auto tryMatchReshapedBias = [&](Value tVal, RankedTensorType tTy, int64_t nDim,
                                  Value &outBias, Operation *&outBiasOp) {
    if (!tVal.hasOneUse()) return false;
    auto biasGen = dyn_cast<linalg::GenericOp>(*tVal.getUsers().begin());
    if (!biasGen || biasGen.getNumDpsInputs() != 2 ||
        biasGen.getNumReductionLoops() != 0) {
      return false;
    }
    Value in0 = biasGen.getDpsInputOperand(0)->get();
    Value in1 = biasGen.getDpsInputOperand(1)->get();
    Value bCand = (in0 == tVal) ? in1 : (in1 == tVal ? in0 : Value{});
    bool onlyAdd = bCand && llvm::all_of(biasGen.getRegion().front(), [](Operation &op) {
      return isa<arith::AddFOp, linalg::YieldOp>(op);
    });
    auto bTy = bCand ? dyn_cast<RankedTensorType>(bCand.getType())
                     : RankedTensorType{};
    if (!onlyAdd || !bTy || !bTy.getElementType().isBF16() ||
        bTy.getRank() < 1 || bTy.getRank() >= tTy.getRank() ||
        bTy.getNumElements() != nDim ||
        tTy.getShape().take_back(bTy.getRank()) != bTy.getShape()) {
      return false;
    }
    if (bTy.getRank() == 1) {
      outBias = bCand;
    } else {
      OpBuilder bTmp(biasGen);
      SmallVector<ReassociationIndices> reassoc(1);
      for (int64_t dIdx = 0; dIdx < bTy.getRank(); ++dIdx) {
        reassoc[0].push_back(dIdx);
      }
      outBias = tensor::CollapseShapeOp::create(
                    bTmp, biasGen->getLoc(),
                    RankedTensorType::get({nDim}, bTmp.getBF16Type()), bCand,
                    reassoc)
                    .getResult();
    }
    outBiasOp = biasGen;
    return true;
  };
  if (trailingDimChanged && targetTy.getRank() >= 3) {
    Value foundBias;
    Operation *foundBiasOp = nullptr;
    if (tryMatchReshapedBias(targetVal, targetTy, N, foundBias, foundBiasOp)) {
      biasVal = foundBias;
      deadChainOps.push_back(foundBiasOp);
      targetVal = foundBiasOp->getResult(0);
    }
  } else if (!trailingDimChanged &&
             (targetTy.getRank() == 2 || targetTy.getRank() == 3 ||
              (M == 1 && targetTy.getRank() == 1))) {
    auto tryBiasAt = [&](Value candVal, Operation *collapseOp) -> bool {
      if (!candVal.hasOneUse()) return false;
      auto biasGen = dyn_cast<linalg::GenericOp>(*candVal.getUsers().begin());
      if (!biasGen) return false;
      Value foundBias;
      if (!is1DBiasAdd(biasGen, candVal, N, foundBias)) return false;
      auto fbTy = cast<RankedTensorType>(foundBias.getType());
      auto cTy = cast<RankedTensorType>(candVal.getType());
      if ((collapseOp || cTy.getRank() == 1) && fbTy.getRank() != 1) {
        return false;
      }
      if (fbTy.getRank() > 1) {
        OpBuilder bTmp(biasGen);
        SmallVector<ReassociationIndices> reassoc(1);
        for (int64_t dIdx = 0; dIdx < fbTy.getRank(); ++dIdx) {
          reassoc[0].push_back(dIdx);
        }
        foundBias = tensor::CollapseShapeOp::create(
                        bTmp, biasGen->getLoc(),
                        RankedTensorType::get({N}, bTmp.getBF16Type()),
                        foundBias, reassoc)
                        .getResult();
      }
      if (collapseOp) deadChainOps.push_back(collapseOp);
      biasVal = foundBias;
      deadChainOps.push_back(biasGen);
      targetVal = biasGen.getResult(0);
      return true;
    };
    if (!tryBiasAt(targetVal, nullptr) && M == 1 && targetVal.hasOneUse()) {
      if (auto col = dyn_cast<tensor::CollapseShapeOp>(*targetVal.getUsers().begin())) {
        auto cTy = dyn_cast<RankedTensorType>(col.getResult().getType());
        if (cTy && cTy.getRank() == 1 && cTy.getDimSize(0) == N) {
          (void)tryBiasAt(col.getResult(), col);
        }
      }
    }

    Operation *sigOp = nullptr;
    Operation *mulOp = nullptr;
    Operation *geluOp = nullptr;
    if (matchSiluAfter(targetVal, sigOp, mulOp) &&
        !feedsSwiGluAfterSilu(mulOp->getResult(0))) {
      epiStr = "silu";
      deadChainOps.push_back(sigOp);
      deadChainOps.push_back(mulOp);
      targetVal = mulOp->getResult(0);
    } else if (matchGeluAfter(targetVal, geluOp, &geluIsErf)) {
      epiStr = "gelu";
      deadChainOps.push_back(geluOp);
      targetVal = geluOp->getResult(0);
    }
  }

  // Choose supported SM120 runtime kernel_id matching hal_runtime.cpp and
  // QuantDomainPass sensitivity decisions.
  auto domain = mmOp->getAttrOfType<VLA::QuantDomainAttr>("laser.quant_domain");
  ElemFmt targetFmt = domain && quantTier != "bf16" ? domain.getElemFmt() : ElemFmt::BF16;
  const bool forceWeightOnly = mmOp->hasAttr("laser.weight_only");
  const bool canPack = !biasVal || !biasVal.getDefiningOp<tensor::ExtractSliceOp>();
  auto choose = [&](bool packing) {
    return chooseProjection(hoister.cost, M, N, K, targetFmt, epiStr,
                            enablePdl, packing, forceWeightOnly, !!biasVal);
  };
  auto physical = choose(canPack);
  std::string kernelId = physical.provenance.kernel_id;
  const bool useMxfp8 = physical.fmt == ElemFmt::MXFP8;
  const bool useNvfp4 = physical.fmt == ElemFmt::NVFP4;
  const bool useInt8 = physical.fmt == ElemFmt::INT8;
  (void)candKernelId;
  (void)mxfp8MinM;

  OpBuilder builder(mmOp);
  Location loc = mmOp->getLoc();
  Operation *anchorOp =
      deadChainOps.empty() ? mmOp : deadChainOps.back();
  builder.setInsertionPoint(anchorOp);

  Operation *topFuncOp = mmOp;
  while (topFuncOp && topFuncOp->getParentOp() != moduleOp.getOperation()) {
    topFuncOp = topFuncOp->getParentOp();
  }

  Value a2d = collapseRank3BatchTo2D(builder, loc, aVal);
  if (needsKPad) {
    Value zero = arith::ConstantOp::create(
        builder, loc, builder.getZeroAttr(builder.getBF16Type()));
    Value emptyPadA = tensor::EmptyOp::create(
        builder, loc, ArrayRef<int64_t>{M, K}, builder.getBF16Type());
    Value filledPadA =
        linalg::FillOp::create(builder, loc, zero, emptyPadA).getResult(0);
    SmallVector<OpFoldResult> offs{builder.getIndexAttr(0),
                                   builder.getIndexAttr(0)};
    SmallVector<OpFoldResult> sizes{builder.getIndexAttr(M),
                                    builder.getIndexAttr(rawK)};
    SmallVector<OpFoldResult> strides{builder.getIndexAttr(1),
                                      builder.getIndexAttr(1)};
    a2d = tensor::InsertSliceOp::create(builder, loc, a2d, filledPadA, offs,
                                        sizes, strides)
              .getResult();
  }
  auto out2DTy = RankedTensorType::get({M, N}, builder.getBF16Type());
  auto i8Ty = builder.getI8Type();

  Value out2D;
  if (useNvfp4) {
    int64_t packedK = (K + 1) / 2;
    int64_t numKBlks16 = (K + 15) / 16;
    int64_t numKTiles16 = (numKBlks16 + 3) / 4;
    int64_t sfbBytes = ((N + 127) / 128) * numKTiles16 * 512;
    auto bFp4Ty = RankedTensorType::get({N, packedK}, i8Ty);
    auto sfbTy = RankedTensorType::get({sfbBytes}, i8Ty);
    bool mxfp8In = physical.needs_act_quant;
    const bool packed = kernelId == "laser_curated_tile_nvfp4_sm120";
    const bool wantTile256 = packed && physical.provenance.tile_n == 256;
    const bool wantTile128 = packed && physical.provenance.tile_n == 128;

    Value bQ, sfb;
    bool useTile256 = false;
    bool useTile128 = false;
    if (wantTile256 &&
        hoister.getOrHoistWeight(topFuncOp, builder, loc, bVal, bAlreadyNK,
                                 rawK, N, WeightCacheMode::NVFP4_TILE256,
                                 channelId, enablePdl, bQ, sfb, K)) {
      useTile256 = true;
    } else if (wantTile128 &&
               hoister.getOrHoistWeight(topFuncOp, builder, loc, bVal,
                                        bAlreadyNK, rawK, N,
                                        WeightCacheMode::NVFP4_TILE128,
                                        channelId, enablePdl, bQ, sfb, K)) {
      useTile128 = true;
    } else if (!hoister.getOrHoistWeight(topFuncOp, builder, loc, bVal,
                                         bAlreadyNK, rawK, N,
                                         WeightCacheMode::NVFP4_NK, channelId,
                                         enablePdl, bQ, sfb, K)) {
      Value bNK = bAlreadyNK ? bVal
                             : prepareGemmBMatrixNK(builder, loc, bVal, K, N);
      std::string qBSpec = "laser_nvfp4_epilogue_gemm_sm120|M=" +
                           std::to_string(N) + ",N=0,K=" + std::to_string(K) +
                           ",prec=nvfp4,sf=swizzled_128x4";
      auto qBCall = emitFlowCmdCall(moduleOp, anchorOp, builder, loc, qBSpec,
                                    channelId, enablePdl, ValueRange{bNK},
                                    TypeRange{bFp4Ty, sfbTy}, cmdCounter);
      bQ = qBCall.getResult(0);
      sfb = qBCall.getResult(1);
    }

    bool useTileNv = (useTile256 || useTile128);
    if (packed && !useTileNv) {
      physical = choose(false);
      mxfp8In = physical.needs_act_quant;
    }
    std::string gemmKernelName = physical.provenance.kernel_id;
    std::string gemmSpec =
        gemmKernelName + "|M=" + std::to_string(M) +
        ",N=" + std::to_string(N) + ",K=" + std::to_string(K) + ",prec=nvfp4,sf=" +
        std::string(useTile128 ? "nk_tile128"
                               : (useTile256 ? "nk_tile256" : "swizzled_128x4"));
    SmallVector<Value> gemmIns;
    if (mxfp8In) {
      gemmSpec += ",mxfp8_in=1";
      auto [aQ, sfa] = actCache.getOrEmit(moduleOp, anchorOp, builder, loc, a2d,
                                          M, K, /*precMode=*/2, channelId,
                                          enablePdl, cmdCounter);
      if (a2d != aVal && a2d.use_empty()) {
        if (auto *def = a2d.getDefiningOp()) def->erase();
      }
      if (useTileNv) {
        gemmIns = {aQ, bQ, sfa};
      } else {
        gemmIns = {aQ, bQ, sfa, sfb};
      }
    } else {
      gemmSpec += ",mxfp8_in=0";
      gemmIns = {a2d, bQ, sfb};
    }
    if (biasVal) {
      gemmSpec += ",has_bias=1";
      gemmIns.push_back(biasVal);
    }
    if (!epiStr.empty()) {
      gemmSpec += ",epi=" + epiStr;
      if (useTileNv && epiStr == "gelu" && geluIsErf) {
        gemmSpec += ",op_kind=erf";
      }
    }
    auto gemmCall = emitFlowCmdCall(moduleOp, anchorOp, builder, loc, gemmSpec,
                                    channelId, enablePdl, gemmIns,
                                    TypeRange{out2DTy}, cmdCounter);
    out2D = gemmCall.getResult(0);
  } else if (useInt8) {
    auto bInt8Ty = RankedTensorType::get({N, K}, i8Ty);
    auto sfbTy = RankedTensorType::get({N, K / 32}, builder.getBF16Type());
    Value bQ, sfb;
    if (!hoister.getOrHoistWeight(topFuncOp, builder, loc, bVal, bAlreadyNK,
                                  rawK, N, WeightCacheMode::INT8_B32, channelId,
                                  enablePdl, bQ, sfb, K)) {
      Value bNK = bAlreadyNK ? bVal
                             : prepareGemmBMatrixNK(builder, loc, bVal, K, N);
      std::string qBSpec = "laser_quantize_int8_b32_sm120|M=" +
                           std::to_string(N) + ",N=0,K=" + std::to_string(K) +
                           ",sf=linear,op_kind=0";
      auto qBCall = emitFlowCmdCall(moduleOp, anchorOp, builder, loc, qBSpec,
                                    channelId, enablePdl, ValueRange{bNK},
                                    TypeRange{bInt8Ty, sfbTy}, cmdCounter);
      bQ = qBCall.getResult(0);
      sfb = qBCall.getResult(1);
    }
    std::string gemmSpec =
        "laser_curated_w8a16_skinny_sm120|M=" + std::to_string(M) +
        ",N=" + std::to_string(N) + ",K=" + std::to_string(K) +
        ",prec=int8,block_size=32,sf=linear,mxfp8_in=0";
    SmallVector<Value> gemmIns{a2d, bQ, sfb};
    if (biasVal) {
      gemmSpec += ",has_bias=1";
      gemmIns.push_back(biasVal);
    }
    if (!epiStr.empty()) {
      gemmSpec += ",epi=" + epiStr;
    }
    auto gemmCall = emitFlowCmdCall(moduleOp, anchorOp, builder, loc, gemmSpec,
                                    channelId, enablePdl, gemmIns,
                                    TypeRange{out2DTy}, cmdCounter);
    out2D = gemmCall.getResult(0);
  } else if (useMxfp8) {
    int64_t numKBlks = K / 32;
    int64_t numKTiles = (numKBlks + 3) / 4;
    int64_t sfbBytes = ((N + 127) / 128) * numKTiles * 512;
    auto bFp8Ty = RankedTensorType::get({N, K}, i8Ty);
    auto sfbTy = RankedTensorType::get({sfbBytes}, i8Ty);
    bool mxfp8In = physical.needs_act_quant;
    const bool wantTileMxfp8 = kernelId == "laser_curated_tile_mxfp8_sm120";

    Value bQ, sfb;
    bool useTileMxfp8 = false;
    if (wantTileMxfp8 &&
        hoister.getOrHoistWeight(topFuncOp, builder, loc, bVal, bAlreadyNK,
                                 rawK, N, WeightCacheMode::MXFP8_TILE256,
                                 channelId, enablePdl, bQ, sfb, K)) {
      useTileMxfp8 = true;
    } else if (!hoister.getOrHoistWeight(topFuncOp, builder, loc, bVal,
                                         bAlreadyNK, rawK, N,
                                         WeightCacheMode::MXFP8_NK, channelId,
                                         enablePdl, bQ, sfb, K)) {
      Value bNK = bAlreadyNK ? bVal
                             : prepareGemmBMatrixNK(builder, loc, bVal, K, N);
      std::string qBSpec = "laser_mxfp8_epilogue_gemm_sm120|M=" +
                           std::to_string(N) + ",N=0,K=" + std::to_string(K) +
                           ",sf=swizzled_128x4";
      auto qBCall = emitFlowCmdCall(moduleOp, anchorOp, builder, loc, qBSpec,
                                    channelId, enablePdl, ValueRange{bNK},
                                    TypeRange{bFp8Ty, sfbTy}, cmdCounter);
      bQ = qBCall.getResult(0);
      sfb = qBCall.getResult(1);
    }

    if (wantTileMxfp8 && !useTileMxfp8) {
      physical = choose(false);
      mxfp8In = physical.needs_act_quant;
    }
    std::string gemmKernelName = physical.provenance.kernel_id;
    std::string gemmSpec =
        gemmKernelName + "|M=" + std::to_string(M) +
        ",N=" + std::to_string(N) + ",K=" + std::to_string(K) +
        ",prec=mxfp8,sf=" +
        std::string(useTileMxfp8 ? "nk_tile256" : "swizzled_128x4") +
        ",mxfp8_in=" + std::string(mxfp8In ? "1" : "0");
    SmallVector<Value> gemmIns;
    if (mxfp8In) {
      auto [aQ, sfa] = actCache.getOrEmit(moduleOp, anchorOp, builder, loc, a2d,
                                          M, K, /*precMode=*/1, channelId,
                                          enablePdl, cmdCounter);
      if (a2d != aVal && a2d.use_empty()) {
        if (auto *def = a2d.getDefiningOp()) def->erase();
      }
      if (useTileMxfp8) {
        gemmIns = {aQ, bQ, sfa};
      } else {
        gemmIns = {aQ, bQ, sfa, sfb};
      }
    } else {
      gemmIns = {a2d, bQ, sfb};
    }
    if (biasVal) {
      gemmSpec += ",has_bias=1";
      gemmIns.push_back(biasVal);
    }
    if (!epiStr.empty()) {
      gemmSpec += ",epi=" + epiStr;
    }
    auto gemmCall = emitFlowCmdCall(moduleOp, anchorOp, builder, loc, gemmSpec,
                                    channelId, enablePdl, gemmIns,
                                    TypeRange{out2DTy}, cmdCounter);
    out2D = gemmCall.getResult(0);
  } else {
    Value bNK;
    Value unusedSf;
    if (needsKPad) {
      if (!hoister.getOrHoistWeight(topFuncOp, builder, loc, bVal, bAlreadyNK,
                                    rawK, N, WeightCacheMode::BF16_NK,
                                    channelId, enablePdl, bNK, unusedSf, K)) {
        return false;
      }
    } else {
      bool resolvedNK = bAlreadyNK;
      bNK = hoister.tryResolveToLocalNK(builder, loc, bVal, K, N, resolvedNK);
      if (!resolvedNK) {
        bNK = prepareGemmBMatrixNK(builder, loc, bNK, K, N);
      }
    }
    std::string gemmSpec = kernelId + "|M=" + std::to_string(M) +
                           ",N=" + std::to_string(N) +
                           ",K=" + std::to_string(K) + ",prec=bf16";
    SmallVector<Value> gemmIns{a2d, bNK};
    if (biasVal) {
      gemmSpec += ",has_bias=1";
      gemmIns.push_back(biasVal);
    }
    if (!epiStr.empty()) {
      gemmSpec += ",epi=" + epiStr;
    }
    if (geluIsErf) gemmSpec += ",gelu_erf=1";
    auto gemmCall = emitFlowCmdCall(moduleOp, anchorOp, builder, loc, gemmSpec,
                                    channelId, enablePdl, gemmIns,
                                    TypeRange{out2DTy}, cmdCounter);
    out2D = gemmCall.getResult(0);
  }

  Value replacement = out2D;
  if (!preTruncShapeOps.empty()) {
    replacement =
        isRank3Out ? expand2DToRank3Batch(builder, loc, out2D, batch) : out2D;
    for (Operation *shapeOp : preTruncShapeOps) {
      if (auto col = dyn_cast<tensor::CollapseShapeOp>(shapeOp)) {
        auto colTy = cast<RankedTensorType>(col.getResult().getType());
        auto bf16Ty = RankedTensorType::get(colTy.getShape(), builder.getBF16Type());
        replacement = tensor::CollapseShapeOp::create(
                          builder, loc, bf16Ty, replacement,
                          col.getReassociationIndices())
                          .getResult();
      } else if (auto expOp = dyn_cast<tensor::ExpandShapeOp>(shapeOp)) {
        auto expTy = cast<RankedTensorType>(expOp.getResult().getType());
        auto bf16Ty = RankedTensorType::get(expTy.getShape(), builder.getBF16Type());
        replacement = tensor::ExpandShapeOp::create(
                          builder, loc, bf16Ty, replacement,
                          expOp.getReassociationIndices())
                          .getResult();
      }
    }
  } else if (cast<RankedTensorType>(targetVal.getType()).getRank() == 3) {
    replacement = expand2DToRank3Batch(builder, loc, out2D, batch);
  } else if (cast<RankedTensorType>(targetVal.getType()).getRank() == 1) {
    SmallVector<ReassociationIndices> colRe{{0, 1}};
    replacement = tensor::CollapseShapeOp::create(
                      builder, loc, targetVal.getType(), out2D, colRe)
                      .getResult();
  }
  targetVal.replaceAllUsesWith(replacement);

  for (Operation *dead : llvm::reverse(deadChainOps)) {
    if (dead->use_empty()) {
      dead->erase();
    }
  }
  if (mmOp->use_empty()) {
    mmOp->erase();
  }
  return true;
}

static bool getScalarFloatConst(Value v, double &outVal) {
  if (auto ext = dyn_cast_or_null<arith::ExtFOp>(v.getDefiningOp())) {
    v = ext.getIn();
  } else if (auto tr = dyn_cast_or_null<arith::TruncFOp>(v.getDefiningOp())) {
    v = tr.getIn();
  }
  FloatAttr attr;
  if (matchPattern(v, m_Constant(&attr))) {
    outVal = attr.getValueAsDouble();
    return true;
  }
  IntegerAttr iAttr;
  if (matchPattern(v, m_Constant(&iAttr))) {
    outVal = static_cast<double>(iAttr.getInt());
    return true;
  }
  return false;
}

static bool isCausalAttentionMask(Value mask, int64_t qLen, int64_t kvLen) {
  if (!mask || qLen != kvLen || qLen <= 0) {
    return false;
  }
  Value cur = mask;
  for (int hop = 0; hop < 4; ++hop) {
    if (auto col = dyn_cast_or_null<tensor::CollapseShapeOp>(cur.getDefiningOp())) {
      cur = col.getSrc();
      continue;
    }
    if (auto exp = dyn_cast_or_null<tensor::ExpandShapeOp>(cur.getDefiningOp())) {
      cur = exp.getSrc();
      continue;
    }
    if (auto gen = dyn_cast_or_null<linalg::GenericOp>(cur.getDefiningOp())) {
      if (gen.getNumDpsInputs() == 1 && gen.getNumReductionLoops() == 0 &&
          llvm::all_of(gen.getRegion().front(),
                       [](Operation &o) { return isa<linalg::YieldOp>(o); })) {
        cur = gen.getDpsInputOperand(0)->get();
        continue;
      }
    }
    break;
  }

  auto gen = dyn_cast_or_null<linalg::GenericOp>(cur.getDefiningOp());
  if (!gen || gen.getNumDpsInputs() != 0 || gen.getNumReductionLoops() != 0) {
    return false;
  }
  auto outTy = dyn_cast<RankedTensorType>(cur.getType());
  if (!outTy || outTy.getRank() < 2) {
    return false;
  }
  int64_t rank = outTy.getRank();
  if (outTy.getDimSize(rank - 2) != qLen ||
      outTy.getDimSize(rank - 1) != kvLen) {
    return false;
  }

  auto yieldOp = dyn_cast<linalg::YieldOp>(gen.getRegion().front().getTerminator());
  if (!yieldOp || yieldOp.getNumOperands() != 1) {
    return false;
  }
  Value yielded = yieldOp.getOperand(0);
  if (auto ext = dyn_cast_or_null<arith::ExtFOp>(yielded.getDefiningOp())) {
    yielded = ext.getIn();
  } else if (auto tr = dyn_cast_or_null<arith::TruncFOp>(yielded.getDefiningOp())) {
    yielded = tr.getIn();
  }
  auto sel = dyn_cast_or_null<arith::SelectOp>(yielded.getDefiningOp());
  if (!sel) {
    return false;
  }
  auto cmp = dyn_cast_or_null<arith::CmpIOp>(sel.getCondition().getDefiningOp());
  if (!cmp) {
    return false;
  }
  auto lhsIdx = dyn_cast_or_null<linalg::IndexOp>(cmp.getLhs().getDefiningOp());
  auto rhsIdx = dyn_cast_or_null<linalg::IndexOp>(cmp.getRhs().getDefiningOp());
  if (!lhsIdx || !rhsIdx) {
    return false;
  }
  int64_t rowDim = rank - 2;
  int64_t colDim = rank - 1;
  bool lhsIsRow = (static_cast<int64_t>(lhsIdx.getDim()) == rowDim &&
                   static_cast<int64_t>(rhsIdx.getDim()) == colDim);
  bool rhsIsRow = (static_cast<int64_t>(lhsIdx.getDim()) == colDim &&
                   static_cast<int64_t>(rhsIdx.getDim()) == rowDim);
  if (!lhsIsRow && !rhsIsRow) {
    return false;
  }

  auto pred = cmp.getPredicate();
  bool trueKeepsLower =
      (lhsIsRow && (pred == arith::CmpIPredicate::sge ||
                    pred == arith::CmpIPredicate::uge)) ||
      (rhsIsRow && (pred == arith::CmpIPredicate::sle ||
                    pred == arith::CmpIPredicate::ule));
  bool trueMasksUpper =
      (lhsIsRow && (pred == arith::CmpIPredicate::slt ||
                    pred == arith::CmpIPredicate::ult)) ||
      (rhsIsRow && (pred == arith::CmpIPredicate::sgt ||
                    pred == arith::CmpIPredicate::ugt));
  if (!trueKeepsLower && !trueMasksUpper) {
    return false;
  }

  double tv = 0.0, fv = 0.0;
  if (!getScalarFloatConst(sel.getTrueValue(), tv) ||
      !getScalarFloatConst(sel.getFalseValue(), fv)) {
    return false;
  }
  if (trueKeepsLower) {
    return std::abs(tv) < 1e-5 && (fv < -1e4 || (std::isinf(fv) && fv < 0));
  }
  return std::abs(fv) < 1e-5 && (tv < -1e4 || (std::isinf(tv) && tv < 0));
}

// Extracts `(perm, src)` from a `linalg.transpose` or a yield-only 1-input
// `linalg.generic` transpose (supporting both `maps[1].isIdentity()` and
// `maps[0].isIdentity()` via inverse map). `perm[outDim] = inDim`.
static bool extractTransposePerm(Operation *op, SmallVectorImpl<int64_t> &perm,
                                 Value &srcVal) {
  perm.clear();
  if (!op) return false;
  if (auto tr = dyn_cast<linalg::TransposeOp>(op)) {
    perm.assign(tr.getPermutation().begin(), tr.getPermutation().end());
    srcVal = tr.getInput();
    return true;
  }
  auto gen = dyn_cast<linalg::GenericOp>(op);
  if (!gen || gen.getNumDpsInputs() != 1 || gen.getNumReductionLoops() != 0 ||
      !llvm::all_of(gen.getRegion().front(),
                    [](Operation &o) { return isa<linalg::YieldOp>(o); })) {
    return false;
  }
  auto maps = gen.getIndexingMapsArray();
  if (maps.size() != 2) return false;
  unsigned r = gen.getNumLoops();
  if (maps[0].getNumInputs() != r || maps[1].getNumInputs() != r ||
      maps[0].getNumResults() != r || maps[1].getNumResults() != r) {
    return false;
  }
  // PULL semantics (`perm[outDim] = inDim`), matching `linalg.transpose` and
  // `generic_sm120_ops.cu:make_nd_desc` (`dst_dims[d] = dims[perm[d]]`):
  // - If `maps[1].isIdentity()`: `out[d0..] = in[d_{q0}..]` => inDim `i` is `d_{q_i}` => `perm[q_i] = i`.
  // - If `maps[0].isIdentity()`: `out[d_{p0}..] = in[d0..]` => outDim `j` is `d_{p_j}` => `perm[j] = p_j`.
  if (maps[1].isIdentity() && maps[0].isPermutation()) {
    perm.assign(r, 0);
    for (unsigned i = 0; i < r; ++i) {
      perm[maps[0].getDimPosition(i)] = i;
    }
    srcVal = gen.getDpsInputOperand(0)->get();
    return true;
  }
  if (maps[0].isIdentity() && maps[1].isPermutation()) {
    for (unsigned i = 0; i < r; ++i) {
      perm.push_back(maps[1].getDimPosition(i));
    }
    srcVal = gen.getDpsInputOperand(0)->get();
    return true;
  }
  return false;
}

// Attempts to unwrap a rank-3 GQA/MQA repeat_interleave broadcast + optional
// transpose on K or V (`[qHeads, S, D]` or `[qHeads, D, S]`) back to an
// un-repeated `[kvHeads, S, D]` tensor so `laser_flash_attn_split_kv_sm120`
// executes GQA natively without broadcast/transpose dispatches.
static bool unwrapGqaRepeatRank3(OpBuilder &builder, Location loc, Value kvVal,
                                 bool wasTransposed, int64_t qHeads,
                                 int64_t kvLen, int64_t d,
                                 Value &outBhsd, int64_t &outKvHeads) {
  auto yieldOnly = [](linalg::GenericOp g) {
    return g && g.getNumDpsInputs() == 1 && g.getNumReductionLoops() == 0 &&
           llvm::all_of(g.getRegion().front(),
                        [](Operation &o) { return isa<linalg::YieldOp>(o); });
  };

  // Pattern A: MQA broadcast [kvLen, D] -> [qHeads, kvLen, D] or [qHeads, D, kvLen]
  if (auto gen = dyn_cast_or_null<linalg::GenericOp>(kvVal.getDefiningOp())) {
    if (yieldOnly(gen)) {
      Value src = gen.getDpsInputOperand(0)->get();
      auto srcTy = dyn_cast<RankedTensorType>(src.getType());
      auto maps = gen.getIndexingMapsArray();
      if (srcTy && maps.size() == 2 && maps[1].isIdentity()) {
        MLIRContext *ctx = gen.getContext();
        auto d1 = getAffineDimExpr(1, ctx);
        auto d2 = getAffineDimExpr(2, ctx);
        if (srcTy.getRank() == 2 && srcTy.getDimSize(0) == kvLen &&
            srcTy.getDimSize(1) == d &&
            ((!wasTransposed && maps[0] == AffineMap::get(3, 0, {d1, d2}, ctx)) ||
             (wasTransposed && maps[0] == AffineMap::get(3, 0, {d2, d1}, ctx)))) {
          auto bhsd1Ty =
              RankedTensorType::get({1, kvLen, d}, builder.getBF16Type());
          SmallVector<ReassociationIndices> expRe = {{0, 1}, {2}};
          outBhsd = tensor::ExpandShapeOp::create(builder, loc, bhsd1Ty, src,
                                                  expRe)
                        .getResult();
          outKvHeads = 1;
          return true;
        }
      }
    }
  }

  // Pattern B: GQA repeat via collapse_shape([[0, 1], [2], [3]]) of
  // linalg.generic <kvH, rep, ...>
  if (auto col = dyn_cast_or_null<tensor::CollapseShapeOp>(kvVal.getDefiningOp())) {
    auto gen = dyn_cast_or_null<linalg::GenericOp>(col.getSrc().getDefiningOp());
    auto genOutTy = dyn_cast<RankedTensorType>(col.getSrc().getType());
    if (gen && genOutTy && genOutTy.getRank() == 4 && yieldOnly(gen)) {
      int64_t kvH = genOutTy.getDimSize(0);
      int64_t rep = genOutTy.getDimSize(1);
      if (kvH > 0 && rep > 1 && kvH * rep == qHeads) {
        Value src = gen.getDpsInputOperand(0)->get();
        auto srcTy = dyn_cast<RankedTensorType>(src.getType());
        auto maps = gen.getIndexingMapsArray();
        if (srcTy && srcTy.getRank() == 3 && maps.size() == 2 &&
            maps[1].isIdentity()) {
          MLIRContext *ctx = gen.getContext();
          auto d0 = getAffineDimExpr(0, ctx);
          auto d2 = getAffineDimExpr(2, ctx);
          auto d3 = getAffineDimExpr(3, ctx);
          if (!wasTransposed && srcTy.getDimSize(0) == kvH &&
              srcTy.getDimSize(1) == kvLen && srcTy.getDimSize(2) == d &&
              maps[0] == AffineMap::get(4, 0, {d0, d2, d3}, ctx)) {
            outBhsd = src;
            outKvHeads = kvH;
            return true;
          }
          if (wasTransposed && srcTy.getDimSize(0) == kvLen &&
              srcTy.getDimSize(1) == kvH && srcTy.getDimSize(2) == d &&
              maps[0] == AffineMap::get(4, 0, {d3, d0, d2}, ctx)) {
            Value emptyKV = tensor::EmptyOp::create(
                builder, loc, ArrayRef<int64_t>{kvH, kvLen, d},
                builder.getBF16Type());
            outBhsd = linalg::TransposeOp::create(builder, loc, src, emptyKV,
                                                  ArrayRef<int64_t>{1, 0, 2})
                          .getResult()[0];
            outKvHeads = kvH;
            return true;
          }
          if (wasTransposed && srcTy.getDimSize(0) == kvH &&
              srcTy.getDimSize(1) == kvLen && srcTy.getDimSize(2) == d &&
              maps[0] == AffineMap::get(4, 0, {d0, d3, d2}, ctx)) {
            outBhsd = src;
            outKvHeads = kvH;
            return true;
          }
        }
      }
    }
  }
  return false;
}

static bool unwrapBhsdToBshd(OpBuilder &builder, Location loc, Value v,
                               int64_t expB, int64_t expH, int64_t expS,
                               int64_t expD, Value &outBshd4D,
                               SmallVectorImpl<Operation *> &maybeDeadOps) {
  Value v4 = v;
  for (int hop = 0; hop < 8; ++hop) {
    if (auto exp = dyn_cast_or_null<tensor::ExpandShapeOp>(v4.getDefiningOp())) {
      auto eTy = dyn_cast<RankedTensorType>(exp.getResult().getType());
      auto sTy = dyn_cast<RankedTensorType>(exp.getSrc().getType());
      if (eTy && sTy && eTy.hasStaticShape() && sTy.hasStaticShape() &&
          eTy.getNumElements() == sTy.getNumElements() &&
          eTy.getDimSize(eTy.getRank() - 1) ==
              sTy.getDimSize(sTy.getRank() - 1) &&
          ((eTy.getRank() == 5 && eTy.getDimSize(0) == 1 &&
            sTy.getRank() == 4 && sTy.getDimSize(0) == expB &&
            sTy.getDimSize(1) == expH && sTy.getDimSize(2) == expS) ||
           (expB == 1 && expH == 1 && eTy.getRank() == 4 &&
            sTy.getRank() == 3 && eTy.getDimSize(0) == 1 &&
            eTy.getDimSize(1) == 1 && sTy.getDimSize(0) == 1 &&
            sTy.getDimSize(1) == expS) ||
           (expB >= 1 && eTy.getRank() == 4 && sTy.getRank() == 3 &&
            eTy.getDimSize(0) == expB && eTy.getDimSize(1) == expH &&
            eTy.getDimSize(2) == expS &&
            sTy.getDimSize(0) == expB * expH && sTy.getDimSize(1) == expS) ||
           (expB == 1 && eTy.getRank() == 4 && sTy.getRank() == 3 &&
            eTy.getDimSize(0) == 1 && sTy.getDimSize(0) == expH &&
            sTy.getDimSize(1) == expS) ||
           (expB == 1 && expH == 1 && eTy.getRank() == 3 &&
            sTy.getRank() == 2 && eTy.getDimSize(0) == 1 &&
            sTy.getDimSize(0) == expS))) {
        maybeDeadOps.push_back(exp);
        v4 = exp.getSrc();
        continue;
      }
    } else if (auto col = dyn_cast_or_null<tensor::CollapseShapeOp>(v4.getDefiningOp())) {
      auto sTy = dyn_cast<RankedTensorType>(col.getSrc().getType());
      auto cTy = dyn_cast<RankedTensorType>(col.getResult().getType());
      if (sTy && cTy && sTy.hasStaticShape() && cTy.hasStaticShape() &&
          sTy.getNumElements() == cTy.getNumElements() &&
          sTy.getDimSize(sTy.getRank() - 1) ==
              cTy.getDimSize(cTy.getRank() - 1) &&
          ((sTy.getRank() == 4 && cTy.getRank() == 3 &&
            sTy.getDimSize(0) == expB && cTy.getDimSize(0) == expB &&
            sTy.getDimSize(1) == 1 && sTy.getDimSize(2) == expS &&
            cTy.getDimSize(1) == expS && expH == 1) ||
           (sTy.getRank() == 5 && sTy.getDimSize(0) == 1 &&
            cTy.getRank() == 4 && cTy.getDimSize(0) == expB &&
            cTy.getDimSize(1) == expH && cTy.getDimSize(2) == expS) ||
           (expB == 1 && expH == 1 && sTy.getRank() == 4 &&
            cTy.getRank() == 3 && sTy.getDimSize(0) == 1 &&
            sTy.getDimSize(1) == expS && sTy.getDimSize(2) == 1 &&
            cTy.getDimSize(0) == 1 && cTy.getDimSize(1) == expS) ||
           (expB >= 1 && sTy.getRank() == 4 && cTy.getRank() == 3 &&
            sTy.getDimSize(0) == expB && sTy.getDimSize(1) == expH &&
            sTy.getDimSize(2) == expS &&
            cTy.getDimSize(0) == expB * expH && cTy.getDimSize(1) == expS) ||
           (expB == 1 && sTy.getRank() == 4 && cTy.getRank() == 3 &&
            sTy.getDimSize(0) == 1 && cTy.getDimSize(0) == expH &&
            cTy.getDimSize(1) == expS) ||
           (expB == 1 && expH == 1 && sTy.getRank() == 4 &&
            cTy.getRank() == 2 && sTy.getDimSize(0) == 1 &&
            sTy.getDimSize(1) == 1 && cTy.getDimSize(0) == expS))) {
        maybeDeadOps.push_back(col);
        v4 = col.getSrc();
        continue;
      }
    }
    break;
  }
  auto vTy = dyn_cast<RankedTensorType>(v4.getType());
  if (!vTy) return false;
  if (expB == 1 && expH == 1 && vTy.getRank() == 2 &&
      vTy.getDimSize(0) == expS && vTy.getDimSize(1) == expD) {
    auto ty4 = RankedTensorType::get({1, expS, 1, expD}, builder.getBF16Type());
    SmallVector<ReassociationIndices> re{{0, 1}, {2, 3}};
    outBshd4D = tensor::ExpandShapeOp::create(builder, loc, ty4, v4, re)
                    .getResult();
    return true;
  }
  if ((expH == 1 || expS == 1) && vTy.getRank() == 4 &&
      vTy.getDimSize(0) == expB && vTy.getDimSize(1) == expS &&
      vTy.getDimSize(2) == expH && vTy.getDimSize(3) == expD) {
    outBshd4D = v4;
    return true;
  }
  if ((expH == 1 || expS == 1) && vTy.getRank() == 4 &&
      vTy.getDimSize(0) == expB && vTy.getDimSize(1) == expH &&
      vTy.getDimSize(2) == expS && vTy.getDimSize(3) == expD) {
    auto ty3 =
        RankedTensorType::get({expB, expS * expH, expD}, builder.getBF16Type());
    auto ty4 =
        RankedTensorType::get({expB, expS, expH, expD}, builder.getBF16Type());
    SmallVector<ReassociationIndices> cRe{{0}, {1, 2}, {3}};
    SmallVector<ReassociationIndices> eRe{{0}, {1, 2}, {3}};
    Value c3 =
        tensor::CollapseShapeOp::create(builder, loc, ty3, v4, cRe).getResult();
    outBshd4D =
        tensor::ExpandShapeOp::create(builder, loc, ty4, c3, eRe).getResult();
    return true;
  }
  if (vTy.getRank() == 4) {
    SmallVector<int64_t> perm;
    Value trSrc;
    if (extractTransposePerm(v4.getDefiningOp(), perm, trSrc)) {
      auto srcTy = dyn_cast<RankedTensorType>(trSrc.getType());
      if (perm.size() == 4 && perm[0] == 0 && perm[1] == 2 && perm[2] == 1 &&
          perm[3] == 3 && srcTy && srcTy.getRank() == 4 &&
          srcTy.getDimSize(0) == expB && srcTy.getDimSize(1) == expS &&
          srcTy.getDimSize(2) == expH && srcTy.getDimSize(3) == expD) {
        maybeDeadOps.push_back(v4.getDefiningOp());
        outBshd4D = trSrc;
        return true;
      }
    }
    return false;
  }
  if (expB == 1 && vTy.getRank() == 3) {
    Value bshd3;
    SmallVector<int64_t> perm;
    Value trSrc;
    if (extractTransposePerm(v4.getDefiningOp(), perm, trSrc)) {
      auto srcTy = dyn_cast<RankedTensorType>(trSrc.getType());
      if (perm.size() == 3 && perm[0] == 1 && perm[1] == 0 && perm[2] == 2 &&
          srcTy && srcTy.getRank() == 3 && srcTy.getDimSize(0) == expS &&
          srcTy.getDimSize(1) == expH && srcTy.getDimSize(2) == expD) {
        maybeDeadOps.push_back(v4.getDefiningOp());
        bshd3 = trSrc;
      } else if (perm.size() == 3 && perm[0] == 0 && perm[1] == 2 &&
                 perm[2] == 1 && srcTy && srcTy.getRank() == 3 &&
                 srcTy.getDimSize(0) == expH && srcTy.getDimSize(1) == expD &&
                 srcTy.getDimSize(2) == expS) {
        // Trace V chain: [S, H*D] -> tr[1,0] -> [H*D, S] -> reshape [H,D,S] -> tr[0,2,1]
        Value mid = trSrc;
        Operation *shapeOp = mid.getDefiningOp();
        if (auto exp = dyn_cast_or_null<tensor::ExpandShapeOp>(shapeOp)) {
          mid = exp.getSrc();
        } else if (auto col = dyn_cast_or_null<tensor::CollapseShapeOp>(shapeOp)) {
          mid = col.getSrc();
        } else {
          shapeOp = nullptr;
        }
        auto midTy = dyn_cast<RankedTensorType>(mid.getType());
        SmallVector<int64_t> p2;
        Value orig2d;
        if (shapeOp && midTy && midTy.getRank() == 2 &&
            midTy.getDimSize(0) == expH * expD && midTy.getDimSize(1) == expS &&
            extractTransposePerm(mid.getDefiningOp(), p2, orig2d)) {
          auto o2Ty = dyn_cast<RankedTensorType>(orig2d.getType());
          if (p2.size() == 2 && p2[0] == 1 && p2[1] == 0 && o2Ty &&
              o2Ty.getRank() == 2 && o2Ty.getDimSize(0) == expS &&
              o2Ty.getDimSize(1) == expH * expD) {
            maybeDeadOps.push_back(v4.getDefiningOp());
            maybeDeadOps.push_back(shapeOp);
            maybeDeadOps.push_back(mid.getDefiningOp());
            auto ty4 = RankedTensorType::get({1, expS, expH, expD},
                                             builder.getBF16Type());
            SmallVector<ReassociationIndices> expRe{{0, 1}, {2, 3}};
            outBshd4D = tensor::ExpandShapeOp::create(builder, loc, ty4,
                                                      orig2d, expRe)
                            .getResult();
            return true;
          }
        }
      }
    }
    if (!bshd3) return false;
    if (auto col = dyn_cast_or_null<tensor::CollapseShapeOp>(bshd3.getDefiningOp())) {
      auto cSrcTy = dyn_cast<RankedTensorType>(col.getSrc().getType());
      if (cSrcTy && cSrcTy.getRank() == 4 && cSrcTy.getDimSize(0) == 1 &&
          cSrcTy.getDimSize(1) == expS && cSrcTy.getDimSize(2) == expH &&
          cSrcTy.getDimSize(3) == expD) {
        maybeDeadOps.push_back(col);
        outBshd4D = col.getSrc();
        return true;
      }
    }
    auto ty4 = RankedTensorType::get({1, expS, expH, expD}, builder.getBF16Type());
    SmallVector<ReassociationIndices> expRe{{0, 1}, {2}, {3}};
    outBshd4D = tensor::ExpandShapeOp::create(builder, loc, ty4, bshd3, expRe)
                    .getResult();
    return true;
  }
  return false;
}

static bool unwrapRank4GqaAndTransposes(
    OpBuilder &builder, Location loc, Value val, bool isRank4Input,
    bool wasTransposed, int64_t expB, int64_t qHeads, int64_t kvLen,
    int64_t d, Value &out4Bhsd, int64_t &outKvHeads,
    SmallVectorImpl<Operation *> &maybeDeadOps) {
  auto yieldOnly = [](linalg::GenericOp g) {
    return g && g.getNumDpsInputs() == 1 && g.getNumReductionLoops() == 0 &&
           llvm::all_of(g.getRegion().front(),
                        [](Operation &o) { return isa<linalg::YieldOp>(o); });
  };

  Value cur4 = val;
  bool effTransposed = wasTransposed;
  if (!isRank4Input) {
    // Peel optional trailing rank-3 [0, 2, 1] transpose before CollapseShapeOp
    // (e.g. V branch [B*Hq, D, S] -> [B*Hq, S, D]).
    SmallVector<int64_t> prePerm;
    Value preSrc;
    if (extractTransposePerm(cur4.getDefiningOp(), prePerm, preSrc)) {
      auto preTy = dyn_cast<RankedTensorType>(preSrc.getType());
      if (prePerm.size() == 3 && prePerm[0] == 0 && prePerm[1] == 2 &&
          prePerm[2] == 1 && preTy && preTy.getRank() == 3 &&
          preTy.getDimSize(0) == expB * qHeads) {
        maybeDeadOps.push_back(cur4.getDefiningOp());
        cur4 = preSrc;
        effTransposed = !effTransposed;
      }
    }
    auto col3 = dyn_cast_or_null<tensor::CollapseShapeOp>(cur4.getDefiningOp());
    if (!col3) return false;
    auto srcTy = dyn_cast<RankedTensorType>(col3.getSrc().getType());
    if (!srcTy) return false;
    if (srcTy.getRank() == 4 && srcTy.getDimSize(0) == expB &&
        srcTy.getDimSize(1) == qHeads) {
      maybeDeadOps.push_back(col3);
      cur4 = col3.getSrc();
    } else if (srcTy.getRank() == 5 && srcTy.getDimSize(0) == expB &&
               srcTy.getDimSize(1) * srcTy.getDimSize(2) == qHeads) {
      // Direct 5D [B, Hkv, rep, ...] -> 3D [B*Hq, ...] collapse.
      maybeDeadOps.push_back(col3);
      cur4 = col3.getSrc();
    } else {
      return false;
    }
  }

  // Strip rank-4/rank-5 GQA repeat_interleave:
  //   (a) direct linalg.generic 5D [B, Hkv, rep, S, D] (or [B, Hkv, rep, D, S])
  //   (b) linalg.transpose(perm=[1,2,0,3,4] or [1,2,0,4,3]) of linalg.generic
  //       5D [rep, B, Hkv, S, D] (or [rep, B, Hkv, D, S]) emitted by IREE
  //       interchange when B > 1.
  {
    auto cur4Ty = dyn_cast<RankedTensorType>(cur4.getType());
    Value cand5 = cur4;
    SmallVector<Operation *, 2> gqaDead;
    if (cur4Ty && cur4Ty.getRank() == 4) {
      if (auto col5 = dyn_cast_or_null<tensor::CollapseShapeOp>(
              cur4.getDefiningOp())) {
        gqaDead.push_back(col5);
        cand5 = col5.getSrc();
      }
    }
    if (auto cand5Ty = dyn_cast<RankedTensorType>(cand5.getType());
        cand5Ty && cand5Ty.getRank() == 5) {
      Operation *tr5Op = nullptr;
      SmallVector<int64_t> tr5Perm;
      Value tr5Src;
      Value bcastVal = cand5;
      if (extractTransposePerm(cand5.getDefiningOp(), tr5Perm, tr5Src) &&
          tr5Perm.size() == 5 && tr5Perm[0] == 1 && tr5Perm[1] == 2 &&
          tr5Perm[2] == 0 &&
          ((tr5Perm[3] == 3 && tr5Perm[4] == 4) ||
           (tr5Perm[3] == 4 && tr5Perm[4] == 3))) {
        tr5Op = cand5.getDefiningOp();
        bcastVal = tr5Src;
        gqaDead.push_back(tr5Op);
      }
      if (auto gen = dyn_cast_or_null<linalg::GenericOp>(
              bcastVal.getDefiningOp());
          yieldOnly(gen)) {
        auto genTy = dyn_cast<RankedTensorType>(gen.getResult(0).getType());
        Value src = gen.getDpsInputOperand(0)->get();
        auto srcTy = dyn_cast<RankedTensorType>(src.getType());
        auto maps = gen.getIndexingMapsArray();
        if (genTy && genTy.getRank() == 5 && srcTy && srcTy.getRank() == 4 &&
            maps.size() == 2 && maps[1].isIdentity() &&
            srcTy.getDimSize(0) == expB) {
          MLIRContext *ctx = gen.getContext();
          auto d0 = getAffineDimExpr(0, ctx), d1 = getAffineDimExpr(1, ctx),
               d2 = getAffineDimExpr(2, ctx), d3 = getAffineDimExpr(3, ctx),
               d4 = getAffineDimExpr(4, ctx);
          bool swapLastTwo =
              (tr5Op != nullptr && tr5Perm[3] == 4 && tr5Perm[4] == 3);
          bool srcIsHSD = (!tr5Op && effTransposed) ? false : true;
          bool srcIsBSHD = false;
          int64_t kvH = -1;
          bool validDims = false;
          bool bcastSwapsLast = false;
          if (!tr5Op && genTy.getDimSize(0) == expB &&
              genTy.getDimSize(1) * genTy.getDimSize(2) == qHeads &&
              srcTy.getDimSize(1) == genTy.getDimSize(1)) {
            kvH = genTy.getDimSize(1);
            if (maps[0] == AffineMap::get(5, 0, {d0, d1, d3, d4}, ctx)) {
              validDims = true;
              srcIsHSD = (srcTy.getDimSize(2) == kvLen && srcTy.getDimSize(3) == d);
            } else if (effTransposed &&
                       maps[0] == AffineMap::get(5, 0, {d0, d1, d4, d3}, ctx) &&
                       srcTy.getDimSize(2) == kvLen && srcTy.getDimSize(3) == d) {
              validDims = true;
              srcIsHSD = true;
              bcastSwapsLast = true;
            }
          } else if (!tr5Op && genTy.getDimSize(0) == expB &&
                     genTy.getDimSize(1) * genTy.getDimSize(2) == qHeads &&
                     srcTy.getDimSize(2) == genTy.getDimSize(1) &&
                     srcTy.getDimSize(1) == kvLen && srcTy.getDimSize(3) == d) {
            kvH = genTy.getDimSize(1);
            if (!effTransposed &&
                maps[0] == AffineMap::get(5, 0, {d0, d3, d1, d4}, ctx)) {
              validDims = true;
              srcIsHSD = true;
              srcIsBSHD = true;
            } else if (effTransposed &&
                       maps[0] == AffineMap::get(5, 0, {d0, d4, d1, d3}, ctx)) {
              validDims = true;
              srcIsHSD = true;
              srcIsBSHD = true;
              bcastSwapsLast = true;
            }
          } else if (tr5Op && genTy.getDimSize(1) == expB &&
                     genTy.getDimSize(2) * genTy.getDimSize(0) == qHeads &&
                     srcTy.getDimSize(1) == genTy.getDimSize(2) &&
                     maps[0] == AffineMap::get(5, 0, {d1, d2, d3, d4}, ctx)) {
            kvH = genTy.getDimSize(2);
            validDims = true;
            srcIsHSD = (srcTy.getDimSize(2) == kvLen && srcTy.getDimSize(3) == d);
          }
          if (validDims && kvH > 0) {
            bool isHDS = !srcIsBSHD &&
                         (srcTy.getDimSize(2) == d && srcTy.getDimSize(3) == kvLen);
            bool expectFinalHDS = effTransposed;
            bool producedHDS = swapLastTwo || bcastSwapsLast ? !isHDS : isHDS;
            if ((srcIsHSD || isHDS) && producedHDS == expectFinalHDS) {
              maybeDeadOps.append(gqaDead);
              maybeDeadOps.push_back(gen);
              if (srcIsBSHD) {
                Value emptyK = tensor::EmptyOp::create(
                    builder, loc, ArrayRef<int64_t>{expB, kvH, kvLen, d},
                    builder.getBF16Type());
                out4Bhsd = linalg::TransposeOp::create(
                               builder, loc, src, emptyK,
                               ArrayRef<int64_t>{0, 2, 1, 3})
                               .getResult()[0];
              } else if (isHDS) {
                Value emptyK = tensor::EmptyOp::create(
                    builder, loc, ArrayRef<int64_t>{expB, kvH, kvLen, d},
                    builder.getBF16Type());
                out4Bhsd = linalg::TransposeOp::create(
                               builder, loc, src, emptyK,
                               ArrayRef<int64_t>{0, 1, 3, 2})
                               .getResult()[0];
              } else {
                out4Bhsd = src;
              }
              outKvHeads = kvH;
              return true;
            }
          }
        }
      }
    } else if (cur4Ty && cur4Ty.getRank() == 4) {
      // MQA Hkv=1 with B >= 1:
      //   (a) direct linalg.generic 4D [B, qHeads, S, D] or [B, qHeads, D, S]
      //       <- [B, S, D] (or [B, D, S])
      //   (b) optional trailing [0,1,3,2] transpose ->
      //       linalg.transpose(perm=[1,0,2,3] or [1,0,3,2]) of
      //       linalg.generic 4D [qHeads, B, S, D] <- [B, S, D] (or [B, D, S]).
      Value cand4 = cur4;
      bool subTransposed = effTransposed;
      SmallVector<Operation *, 3> mqaDead;
      SmallVector<int64_t> tr4TailPerm;
      Value tr4TailSrc;
      if (!subTransposed &&
          extractTransposePerm(cand4.getDefiningOp(), tr4TailPerm, tr4TailSrc)) {
        auto tSrcTy = dyn_cast<RankedTensorType>(tr4TailSrc.getType());
        if (tr4TailPerm.size() == 4 && tr4TailPerm[0] == 0 &&
            tr4TailPerm[1] == 1 && tr4TailPerm[2] == 3 &&
            tr4TailPerm[3] == 2 && tSrcTy && tSrcTy.getRank() == 4 &&
            tSrcTy.getDimSize(0) == expB && tSrcTy.getDimSize(1) == qHeads &&
            tSrcTy.getDimSize(2) == d && tSrcTy.getDimSize(3) == kvLen) {
          mqaDead.push_back(cand4.getDefiningOp());
          cand4 = tr4TailSrc;
          subTransposed = true;
        }
      }
      if (auto directGen = dyn_cast_or_null<linalg::GenericOp>(
              cand4.getDefiningOp());
          yieldOnly(directGen)) {
        auto genTy = dyn_cast<RankedTensorType>(directGen.getResult(0).getType());
        Value src = directGen.getDpsInputOperand(0)->get();
        auto srcTy = dyn_cast<RankedTensorType>(src.getType());
        auto maps = directGen.getIndexingMapsArray();
        if (genTy && genTy.getRank() == 4 && srcTy && srcTy.getRank() == 3 &&
            maps.size() == 2 && maps[1].isIdentity() &&
            genTy.getDimSize(0) == expB && genTy.getDimSize(1) == qHeads &&
            srcTy.getDimSize(0) == expB) {
          MLIRContext *ctx = directGen.getContext();
          auto d0 = getAffineDimExpr(0, ctx), d2 = getAffineDimExpr(2, ctx),
               d3 = getAffineDimExpr(3, ctx);
          bool srcIsBSD =
              (srcTy.getDimSize(1) == kvLen && srcTy.getDimSize(2) == d);
          bool srcIsBDS =
              (srcTy.getDimSize(1) == d && srcTy.getDimSize(2) == kvLen);
          bool mapIdTail =
              (maps[0] == AffineMap::get(4, 0, {d0, d2, d3}, ctx));
          bool mapSwapTail =
              (maps[0] == AffineMap::get(4, 0, {d0, d3, d2}, ctx));
          bool producedHDS = mapSwapTail ? !srcIsBDS : srcIsBDS;
          if ((mapIdTail || mapSwapTail) && (srcIsBSD || srcIsBDS) &&
              producedHDS == subTransposed) {
            maybeDeadOps.append(mqaDead);
            maybeDeadOps.push_back(directGen);
            Value bhsdSrc = src;
            if (auto srcCol = dyn_cast_or_null<tensor::CollapseShapeOp>(
                    src.getDefiningOp())) {
              auto scTy = dyn_cast<RankedTensorType>(srcCol.getSrc().getType());
              if (scTy && scTy.getRank() == 4 && scTy.getDimSize(0) == expB &&
                  scTy.getDimSize(1) == 1 &&
                  scTy.getDimSize(2) == srcTy.getDimSize(1) &&
                  scTy.getDimSize(3) == srcTy.getDimSize(2)) {
                maybeDeadOps.push_back(srcCol);
                bhsdSrc = srcCol.getSrc();
              }
            }
            auto bhsd4Ty = dyn_cast<RankedTensorType>(bhsdSrc.getType());
            if (bhsd4Ty && bhsd4Ty.getRank() == 3) {
              auto ty4 = RankedTensorType::get(
                  {expB, 1, bhsd4Ty.getDimSize(1), bhsd4Ty.getDimSize(2)},
                  builder.getBF16Type());
              SmallVector<ReassociationIndices> expRe{{0}, {1, 2}, {3}};
              bhsdSrc = tensor::ExpandShapeOp::create(builder, loc, ty4,
                                                      bhsdSrc, expRe)
                            .getResult();
            }
            if (srcIsBDS) {
              Value emptyK = tensor::EmptyOp::create(
                  builder, loc, ArrayRef<int64_t>{expB, 1, kvLen, d},
                  builder.getBF16Type());
              out4Bhsd = linalg::TransposeOp::create(
                             builder, loc, bhsdSrc, emptyK,
                             ArrayRef<int64_t>{0, 1, 3, 2})
                             .getResult()[0];
            } else {
              out4Bhsd = bhsdSrc;
            }
            outKvHeads = 1;
            return true;
          }
        }
      }
      SmallVector<int64_t> tr4Perm;
      Value tr4Src;
      if (extractTransposePerm(cand4.getDefiningOp(), tr4Perm, tr4Src) &&
          tr4Perm.size() == 4 && tr4Perm[0] == 1 && tr4Perm[1] == 0 &&
          ((tr4Perm[2] == 2 && tr4Perm[3] == 3) ||
           (tr4Perm[2] == 3 && tr4Perm[3] == 2))) {
        mqaDead.push_back(cand4.getDefiningOp());
        if (auto gen = dyn_cast_or_null<linalg::GenericOp>(tr4Src.getDefiningOp());
            yieldOnly(gen)) {
          auto genTy = dyn_cast<RankedTensorType>(gen.getResult(0).getType());
          Value src = gen.getDpsInputOperand(0)->get();
          auto srcTy = dyn_cast<RankedTensorType>(src.getType());
          auto maps = gen.getIndexingMapsArray();
          if (genTy && genTy.getRank() == 4 && srcTy && srcTy.getRank() == 3 &&
              maps.size() == 2 && maps[1].isIdentity() &&
              genTy.getDimSize(0) == qHeads && genTy.getDimSize(1) == expB &&
              srcTy.getDimSize(0) == expB) {
            MLIRContext *ctx = gen.getContext();
            auto d1 = getAffineDimExpr(1, ctx), d2 = getAffineDimExpr(2, ctx),
                 d3 = getAffineDimExpr(3, ctx);
            bool swapLastTwo = (tr4Perm[2] == 3 && tr4Perm[3] == 2);
            bool srcIsBSD = (srcTy.getDimSize(1) == kvLen && srcTy.getDimSize(2) == d);
            bool srcIsBDS = (srcTy.getDimSize(1) == d && srcTy.getDimSize(2) == kvLen);
            bool validMap = (maps[0] == AffineMap::get(4, 0, {d1, d2, d3}, ctx));
            bool producedHDS = swapLastTwo ? !srcIsBDS : srcIsBDS;
            if (validMap && (srcIsBSD || srcIsBDS) &&
                producedHDS == subTransposed) {
              maybeDeadOps.append(mqaDead);
              maybeDeadOps.push_back(gen);
              Value bhsdSrc = src;
              if (auto srcCol = dyn_cast_or_null<tensor::CollapseShapeOp>(
                      src.getDefiningOp())) {
                auto scTy = dyn_cast<RankedTensorType>(srcCol.getSrc().getType());
                if (scTy && scTy.getRank() == 4 && scTy.getDimSize(0) == expB &&
                    scTy.getDimSize(1) == 1 &&
                    scTy.getDimSize(2) == srcTy.getDimSize(1) &&
                    scTy.getDimSize(3) == srcTy.getDimSize(2)) {
                  maybeDeadOps.push_back(srcCol);
                  bhsdSrc = srcCol.getSrc();
                }
              }
              auto bhsd4Ty = dyn_cast<RankedTensorType>(bhsdSrc.getType());
              if (bhsd4Ty && bhsd4Ty.getRank() == 3) {
                auto ty4 = RankedTensorType::get(
                    {expB, 1, bhsd4Ty.getDimSize(1), bhsd4Ty.getDimSize(2)},
                    builder.getBF16Type());
                SmallVector<ReassociationIndices> expRe{{0}, {1, 2}, {3}};
                bhsdSrc = tensor::ExpandShapeOp::create(builder, loc, ty4,
                                                        bhsdSrc, expRe)
                              .getResult();
              }
              if (srcIsBDS) {
                Value emptyK = tensor::EmptyOp::create(
                    builder, loc, ArrayRef<int64_t>{expB, 1, kvLen, d},
                    builder.getBF16Type());
                out4Bhsd = linalg::TransposeOp::create(
                               builder, loc, bhsdSrc, emptyK,
                               ArrayRef<int64_t>{0, 1, 3, 2})
                               .getResult()[0];
              } else {
                out4Bhsd = bhsdSrc;
              }
              outKvHeads = 1;
              return true;
            }
          }
        }
      }
    }
  }

  // No GQA repeat: just undo K/V trailing transpose if present.
  if (effTransposed) {
    SmallVector<int64_t> trPerm;
    Value trSrc;
    if (extractTransposePerm(cur4.getDefiningOp(), trPerm, trSrc)) {
      auto srcTy = dyn_cast<RankedTensorType>(trSrc.getType());
      if (trPerm.size() == 4 && trPerm[0] == 0 && trPerm[1] == 1 &&
          trPerm[2] == 3 && trPerm[3] == 2 && srcTy && srcTy.getRank() == 4 &&
          srcTy.getDimSize(0) == expB && srcTy.getDimSize(1) == qHeads &&
          srcTy.getDimSize(2) == kvLen && srcTy.getDimSize(3) == d) {
        maybeDeadOps.push_back(cur4.getDefiningOp());
        out4Bhsd = trSrc;
        outKvHeads = qHeads;
        return true;
      }
    }
    Value emptyKV = tensor::EmptyOp::create(
        builder, loc, ArrayRef<int64_t>{expB, qHeads, kvLen, d},
        builder.getBF16Type());
    out4Bhsd = linalg::TransposeOp::create(builder, loc, cur4, emptyKV,
                                           ArrayRef<int64_t>{0, 1, 3, 2})
                   .getResult()[0];
    outKvHeads = qHeads;
    return true;
  }

  out4Bhsd = cur4;
  outKvHeads = qHeads;
  return true;
}

static bool tryLowerAttentionOpToFlowCall(mlir::ModuleOp moduleOp,
                                          IREE::LinalgExt::AttentionOp attn,
                                          int32_t channelId, bool enablePdl,
                                          int64_t &cmdCounter) {
  auto qTy = dyn_cast<RankedTensorType>(attn.getQuery().getType());
  auto kTy = dyn_cast<RankedTensorType>(attn.getKey().getType());
  auto vTy = dyn_cast<RankedTensorType>(attn.getValue().getType());
  auto outTy = dyn_cast<RankedTensorType>(attn.getResult(0).getType());
  if (!qTy || !kTy || !vTy || !outTy || !qTy.hasStaticShape() ||
      !kTy.hasStaticShape() || !vTy.hasStaticShape() ||
      (qTy.getRank() != 3 && qTy.getRank() != 4) ||
      kTy.getRank() != qTy.getRank() || vTy.getRank() != qTy.getRank() ||
      outTy.getRank() != qTy.getRank() ||
      !qTy.getElementType().isBF16() || !kTy.getElementType().isBF16() ||
      !vTy.getElementType().isBF16() || !outTy.getElementType().isBF16()) {
    return false;
  }

  bool isRank4 = (qTy.getRank() == 4);
  auto maps = attn.getIndexingMapsArray();
  bool kTransposed = false;
  bool vTransposed = false;
  if (maps.size() >= 3) {
    AffineMap kMap = maps[1];
    AffineMap vMap = maps[2];
    if (!isRank4) {
      if (kMap.getNumResults() == 3 &&
          kMap.getDimPosition(1) == 3 && kMap.getDimPosition(2) == 4) {
        kTransposed = true;
      }
      if (vMap.getNumResults() == 3 &&
          vMap.getDimPosition(1) == 2 && vMap.getDimPosition(2) == 4) {
        vTransposed = true;
      }
    } else {
      if (kMap.getNumResults() == 4 &&
          kMap.getDimPosition(2) == 4 && kMap.getDimPosition(3) == 5) {
        kTransposed = true;
      }
      if (vMap.getNumResults() == 4 &&
          vMap.getDimPosition(2) == 3 && vMap.getDimPosition(3) == 5) {
        vTransposed = true;
      }
    }
  }

  int64_t batch = isRank4 ? qTy.getDimSize(0) : 1;
  int64_t qHeads = isRank4 ? qTy.getDimSize(1) : qTy.getDimSize(0);
  int64_t qLen = isRank4 ? qTy.getDimSize(2) : qTy.getDimSize(1);
  int64_t d = isRank4 ? qTy.getDimSize(3) : qTy.getDimSize(2);
  if (isRank4 &&
      (kTy.getDimSize(0) != batch || vTy.getDimSize(0) != batch)) {
    return false;
  }
  int64_t kvHeads = isRank4 ? kTy.getDimSize(1) : kTy.getDimSize(0);
  int64_t vHeads = isRank4 ? vTy.getDimSize(1) : vTy.getDimSize(0);
  int64_t kDimSeqOrD1 = isRank4 ? kTy.getDimSize(2) : kTy.getDimSize(1);
  int64_t kDimSeqOrD2 = isRank4 ? kTy.getDimSize(3) : kTy.getDimSize(2);
  int64_t kvLen = kTransposed ? kDimSeqOrD2 : kDimSeqOrD1;
  int64_t kHeadDim = kTransposed ? kDimSeqOrD1 : kDimSeqOrD2;
  if (batch <= 0 || kvHeads <= 0 || vHeads != kvHeads ||
      (qHeads % kvHeads != 0) || kHeadDim != d || d <= 0 || d > 256 ||
      qLen <= 0 || kvLen <= 0) {
    return false;
  }

  bool isCausal = false;
  if (Value mask = attn.getMask()) {
    if (!isCausalAttentionMask(mask, qLen, kvLen)) {
      return false;
    }
    isCausal = true;
  }

  float scaleVal = 1.0f / std::sqrt(static_cast<float>(d));
  FloatAttr scaleAttr;
  if (matchPattern(attn.getScale(), m_Constant(&scaleAttr))) {
    scaleVal = static_cast<float>(scaleAttr.getValueAsDouble());
  }

  OpBuilder builder(attn);
  Location loc = attn.getLoc();
  SmallVector<Operation *> maybeDeadOps;

  // Recover 4D BHSD (or DropUnitDims B=1 rank-3 BHSD lifted to [1, H, S, D]).
  bool haveRank4Bhsd = isRank4;
  bool isDropUnitRank3 = false;
  Value q4, k4, v4;
  Value q3Raw, k3Raw, v3Raw;
  int64_t trueB = batch, trueHq = qHeads, trueHkv = kvHeads;
  if (isRank4) {
    q4 = attn.getQuery();
    int64_t kH = 0, vH = 0;
    if (unwrapRank4GqaAndTransposes(builder, loc, attn.getKey(), true,
                                    kTransposed, trueB, trueHq, kvLen, d, k4,
                                    kH, maybeDeadOps) &&
        unwrapRank4GqaAndTransposes(builder, loc, attn.getValue(), true,
                                    vTransposed, trueB, trueHq, kvLen, d, v4,
                                    vH, maybeDeadOps) &&
        kH == vH && kH > 0 && (trueHq % kH == 0)) {
      trueHkv = kH;
    } else {
      haveRank4Bhsd = false;
    }
  } else if (auto qCol = dyn_cast_or_null<tensor::CollapseShapeOp>(
                 attn.getQuery().getDefiningOp())) {
    auto qSrcTy = dyn_cast<RankedTensorType>(qCol.getSrc().getType());
    if (qSrcTy && qSrcTy.getRank() == 4 &&
        qSrcTy.getDimSize(0) * qSrcTy.getDimSize(1) == qHeads &&
        qSrcTy.getDimSize(2) == qLen && qSrcTy.getDimSize(3) == d) {
      int64_t candB = qSrcTy.getDimSize(0);
      int64_t candHq = qSrcTy.getDimSize(1);
      int64_t kH = 0, vH = 0;
      Value candK4, candV4;
      if (unwrapRank4GqaAndTransposes(builder, loc, attn.getKey(), false,
                                      kTransposed, candB, candHq, kvLen, d,
                                      candK4, kH, maybeDeadOps) &&
          unwrapRank4GqaAndTransposes(builder, loc, attn.getValue(), false,
                                      vTransposed, candB, candHq, kvLen, d,
                                      candV4, vH, maybeDeadOps) &&
          kH == vH && kH > 0 && (candHq % kH == 0)) {
        maybeDeadOps.push_back(qCol);
        q4 = qCol.getSrc();
        k4 = candK4;
        v4 = candV4;
        trueB = candB;
        trueHq = candHq;
        trueHkv = kH;
        haveRank4Bhsd = true;
      }
    }
  }

  // Also lift B=1 rank-3 DropUnitDims [Hq, Sq, D] / [Hkv, Skv, D] into the same
  // BSHD + 2-segment ring path!
  Value vDirectBshd3;
  Operation *vDirectTrOp = nullptr;
  if (!isRank4 && !haveRank4Bhsd) {
    Value unK3 = attn.getKey(), unV3 = attn.getValue();
    int64_t kUnH = kvHeads, vUnH = kvHeads;
    bool kOk = true, vOk = true;
    if (kvHeads == qHeads) {
      Value tmpK, tmpV;
      int64_t kh = 0, vh = 0;
      if (unwrapGqaRepeatRank3(builder, loc, unK3, kTransposed, qHeads, kvLen,
                               d, tmpK, kh) &&
          unwrapGqaRepeatRank3(builder, loc, unV3, vTransposed, qHeads, kvLen,
                               d, tmpV, vh) &&
          kh == vh && kh > 0 && (qHeads % kh == 0)) {
        unK3 = tmpK;
        unV3 = tmpV;
        kUnH = kh;
        vUnH = vh;
      }
    }
    auto stripRank3Transpose = [&](Value vIn, bool trans, int64_t h,
                                   Value &out3, Value *outDirectBshd3,
                                   Operation **outDirectTr) -> bool {
      if (!trans) {
        out3 = vIn;
        return true;
      }
      SmallVector<int64_t> perm;
      Value src;
      if (extractTransposePerm(vIn.getDefiningOp(), perm, src)) {
        auto sTy = dyn_cast<RankedTensorType>(src.getType());
        if (perm.size() == 3 && perm[0] == 0 && perm[1] == 2 && perm[2] == 1 &&
            sTy && sTy.getRank() == 3 && sTy.getDimSize(0) == h &&
            sTy.getDimSize(1) == kvLen && sTy.getDimSize(2) == d) {
          out3 = src;
          return true;
        }
        if (outDirectBshd3 && perm.size() == 3 && perm[0] == 1 &&
            perm[1] == 2 && perm[2] == 0 && sTy && sTy.getRank() == 3 &&
            sTy.getDimSize(0) == kvLen && sTy.getDimSize(1) == h &&
            sTy.getDimSize(2) == d) {
          *outDirectBshd3 = src;
          if (outDirectTr) *outDirectTr = vIn.getDefiningOp();
          out3 = vIn;
          return true;
        }
      }
      return false;
    };
    kOk = stripRank3Transpose(unK3, kTransposed && (kUnH == kvHeads), kUnH,
                              unK3, nullptr, nullptr);
    vOk = stripRank3Transpose(unV3, vTransposed && (vUnH == kvHeads), vUnH,
                              unV3, &vDirectBshd3, &vDirectTrOp);
    if (kOk && vOk && kUnH == vUnH) {
      isDropUnitRank3 = true;
      haveRank4Bhsd = true;
      trueB = 1;
      trueHq = qHeads;
      trueHkv = kUnH;
      q3Raw = attn.getQuery();
      k3Raw = unK3;
      v3Raw = unV3;
      auto lift3To4 = [&](Value v3, int64_t h, int64_t s) {
        auto ty4 = RankedTensorType::get({1, h, s, d}, builder.getBF16Type());
        SmallVector<ReassociationIndices> exp{{0, 1}, {2}, {3}};
        return tensor::ExpandShapeOp::create(builder, loc, ty4, v3, exp)
            .getResult();
      };
      q4 = lift3To4(q3Raw, trueHq, qLen);
      k4 = lift3To4(k3Raw, trueHkv, kvLen);
      v4 = lift3To4(v3Raw, trueHkv, kvLen);
    }
  }

  if (haveRank4Bhsd) {
    // Check 2-segment tensor.concat on K and V -> zero-copy ring segments!
    // Matches either rank-4 dim(2) [B, Hkv, S_i, D] or DropUnitDims rank-3 dim(1) [Hkv, S_i, D].
    bool useRingSegments = false;
    Value kSeg0, kSeg1, vSeg0, vSeg1;
    int64_t seg0Len = 0, seg1Len = 0;
    auto kBase = isDropUnitRank3 ? k3Raw : k4;
    auto vBase = isDropUnitRank3 ? v3Raw : v4;
    SmallVector<Operation *, 8> ringDeadOps;
    auto matchTwoSegChain = [&](Value val, Value &s0, Value &s1,
                                int64_t &l0, int64_t &l1) -> bool {
      Value cur = val;
      SmallVector<Operation *, 4> peeled;
      for (int hop = 0; hop < 4; ++hop) {
        if (auto col = dyn_cast_or_null<tensor::CollapseShapeOp>(cur.getDefiningOp())) {
          auto srcTy = dyn_cast<RankedTensorType>(col.getSrc().getType());
          auto dstTy = dyn_cast<RankedTensorType>(col.getResult().getType());
          if (srcTy && dstTy && srcTy.hasStaticShape() && dstTy.hasStaticShape() &&
              srcTy.getNumElements() == dstTy.getNumElements() &&
              dstTy.getDimSize(dstTy.getRank() - 1) ==
                  srcTy.getDimSize(srcTy.getRank() - 1) &&
              ((srcTy.getRank() == 4 && srcTy.getDimSize(0) == 1 &&
                (dstTy.getRank() == 3 ||
                 (dstTy.getRank() == 2 && srcTy.getDimSize(1) == 1))) ||
               (srcTy.getRank() == 4 && dstTy.getRank() == 3 &&
                srcTy.getDimSize(1) == 1 &&
                dstTy.getDimSize(0) == srcTy.getDimSize(0)) ||
               (srcTy.getRank() == 3 && dstTy.getRank() == 2 &&
                srcTy.getDimSize(0) == 1))) {
            peeled.push_back(col);
            cur = col.getSrc();
            continue;
          }
        } else if (auto exp = dyn_cast_or_null<tensor::ExpandShapeOp>(cur.getDefiningOp())) {
          auto srcTy = dyn_cast<RankedTensorType>(exp.getSrc().getType());
          auto dstTy = dyn_cast<RankedTensorType>(exp.getResult().getType());
          if (srcTy && dstTy && srcTy.hasStaticShape() && dstTy.hasStaticShape() &&
              srcTy.getNumElements() == dstTy.getNumElements() &&
              dstTy.getDimSize(dstTy.getRank() - 1) ==
                  srcTy.getDimSize(srcTy.getRank() - 1) &&
              ((dstTy.getRank() == 4 && dstTy.getDimSize(0) == 1 &&
                (srcTy.getRank() == 3 ||
                 (srcTy.getRank() == 2 && dstTy.getDimSize(1) == 1))) ||
               (dstTy.getRank() == 3 && srcTy.getRank() == 2 &&
                dstTy.getDimSize(0) == 1))) {
            peeled.push_back(exp);
            cur = exp.getSrc();
            continue;
          }
        }
        break;
      }
      if (auto cat = dyn_cast_or_null<tensor::ConcatOp>(cur.getDefiningOp())) {
        if (cat.getInputs().size() != 2) return false;
        auto t0 = dyn_cast<RankedTensorType>(cat.getInputs()[0].getType());
        auto t1 = dyn_cast<RankedTensorType>(cat.getInputs()[1].getType());
        if (!t0 || !t1 || t0.getRank() != t1.getRank() ||
            (t0.getRank() != 3 && t0.getRank() != 4)) {
          return false;
        }
        int64_t concatDim = (t0.getRank() == 3) ? 1 : 2;
        bool dimsMatch = (t0.getRank() == 3)
            ? (t0.getDimSize(0) == trueHkv && t1.getDimSize(0) == trueHkv &&
               t0.getDimSize(2) == d && t1.getDimSize(2) == d)
            : (t0.getDimSize(0) == trueB && t1.getDimSize(0) == trueB &&
               t0.getDimSize(1) == trueHkv && t1.getDimSize(1) == trueHkv &&
               t0.getDimSize(3) == d && t1.getDimSize(3) == d);
        if (!dimsMatch || static_cast<int64_t>(cat.getDim()) != concatDim ||
            t0.getDimSize(concatDim) <= 0 || t1.getDimSize(concatDim) <= 0 ||
            t0.getDimSize(concatDim) + t1.getDimSize(concatDim) != kvLen) {
          return false;
        }
        s0 = cat.getInputs()[0];
        s1 = cat.getInputs()[1];
        l0 = t0.getDimSize(concatDim);
        l1 = t1.getDimSize(concatDim);
        ringDeadOps.push_back(cat);
        ringDeadOps.append(peeled);
        return true;
      }
      if (auto ins1 = dyn_cast_or_null<tensor::InsertSliceOp>(cur.getDefiningOp())) {
        auto ins0 = dyn_cast_or_null<tensor::InsertSliceOp>(
            ins1.getDest().getDefiningOp());
        if (!ins0 || !isa<tensor::EmptyOp>(ins0.getDest().getDefiningOp())) {
          return false;
        }
        auto destTy = dyn_cast<RankedTensorType>(cur.getType());
        if (!destTy || !destTy.hasStaticShape() ||
            (destTy.getRank() != 3 && destTy.getRank() != 4)) {
          return false;
        }
        int r = static_cast<int>(destTy.getRank());
        int seqDim = (r == 3) ? 1 : 2;
        bool shapeOk = (r == 3)
            ? (destTy.getDimSize(0) == trueHkv &&
               destTy.getDimSize(1) == kvLen && destTy.getDimSize(2) == d)
            : (destTy.getDimSize(0) == trueB &&
               destTy.getDimSize(1) == trueHkv &&
               destTy.getDimSize(2) == kvLen && destTy.getDimSize(3) == d);
        if (!shapeOk) return false;
        auto o0 = ins0.getStaticOffsets(), sz0 = ins0.getStaticSizes(),
             st0 = ins0.getStaticStrides();
        auto o1 = ins1.getStaticOffsets(), sz1 = ins1.getStaticSizes(),
             st1 = ins1.getStaticStrides();
        if (static_cast<int>(o0.size()) != r || static_cast<int>(o1.size()) != r ||
            static_cast<int>(sz0.size()) != r || static_cast<int>(sz1.size()) != r) {
          return false;
        }
        for (int k = 0; k < r; ++k) {
          if (st0[k] != 1 || st1[k] != 1) return false;
          if (k != seqDim &&
              (o0[k] != 0 || o1[k] != 0 || sz0[k] != destTy.getDimSize(k) ||
               sz1[k] != destTy.getDimSize(k))) {
            return false;
          }
        }
        if (o0[seqDim] != 0 || sz0[seqDim] <= 0 || o1[seqDim] != sz0[seqDim] ||
            sz1[seqDim] <= 0 || sz0[seqDim] + sz1[seqDim] != kvLen) {
          return false;
        }
        s0 = ins0.getSource();
        s1 = ins1.getSource();
        auto s0Ty = dyn_cast<RankedTensorType>(s0.getType());
        auto s1Ty = dyn_cast<RankedTensorType>(s1.getType());
        if (!s0Ty || !s1Ty ||
            (s0Ty.getRank() < 2 || s0Ty.getRank() > 4) ||
            (s1Ty.getRank() < 2 || s1Ty.getRank() > 4)) {
          return false;
        }
        if ((s0Ty.getRank() == 2 || s1Ty.getRank() == 2) &&
            (trueB != 1 || trueHkv != 1)) {
          return false;
        }
        l0 = sz0[seqDim];
        l1 = sz1[seqDim];
        ringDeadOps.push_back(ins0);
        ringDeadOps.push_back(ins1);
        ringDeadOps.append(peeled);
        return true;
      }
      return false;
    };
    int64_t kl0 = 0, kl1 = 0, vl0 = 0, vl1 = 0;
    if (matchTwoSegChain(kBase, kSeg0, kSeg1, kl0, kl1) &&
        matchTwoSegChain(vBase, vSeg0, vSeg1, vl0, vl1) &&
        kl0 == vl0 && kl1 == vl1) {
      useRingSegments = true;
      seg0Len = kl0;
      seg1Len = kl1;
    }

    // Check output reshape/transpose:
    //   - [B,Hq,Sq,D] -> [B,Sq,Hq,D] (transpose [0,2,1,3] or generic)
    //   - [1,Hq,Sq,D] -> collapse [Hq,Sq,D] -> [Sq,Hq,D]
    //   - DropUnitDims rank-3 [Hq,Sq,D] -> expand [Hq,1,Sq,D] -> [1,Sq,Hq,D] (or [Sq,Hq,D])
    tensor::ExpandShapeOp outExpOp = nullptr;
    tensor::CollapseShapeOp outColOp = nullptr;
    Operation *outTrOp = nullptr;
    bool outTrIsRank3 = false;
    bool outTrIsS1HD = false;
    Value attnOut = attn.getResult(0);
    if (attnOut.hasOneUse()) {
      Value cur = attnOut;
      if (!isRank4) {
        if (auto exp = dyn_cast<tensor::ExpandShapeOp>(*cur.getUsers().begin())) {
          auto eTy = dyn_cast<RankedTensorType>(exp.getResult().getType());
          if (eTy && eTy.getRank() == 4 && exp.getResult().hasOneUse()) {
            if (eTy.getDimSize(0) == trueB && eTy.getDimSize(1) == trueHq &&
                eTy.getDimSize(2) == qLen && eTy.getDimSize(3) == d) {
              outExpOp = exp;
              cur = exp.getResult();
            } else if (isDropUnitRank3 && eTy.getDimSize(0) == trueHq &&
                       eTy.getDimSize(1) == 1 && eTy.getDimSize(2) == qLen &&
                       eTy.getDimSize(3) == d) {
              outExpOp = exp;
              cur = exp.getResult();
            }
          }
        }
      } else if (trueB == 1) {
        if (auto col = dyn_cast<tensor::CollapseShapeOp>(*cur.getUsers().begin())) {
          auto cTy = dyn_cast<RankedTensorType>(col.getResult().getType());
          if (cTy && cTy.getRank() == 3 && col.getResult().hasOneUse() &&
              cTy.getDimSize(0) == trueHq && cTy.getDimSize(1) == qLen &&
              cTy.getDimSize(2) == d) {
            outColOp = col;
            cur = col.getResult();
            if (auto exp = dyn_cast<tensor::ExpandShapeOp>(*cur.getUsers().begin())) {
              auto eTy = dyn_cast<RankedTensorType>(exp.getResult().getType());
              if (eTy && eTy.getRank() == 4 && exp.getResult().hasOneUse() &&
                  eTy.getDimSize(0) == trueHq && eTy.getDimSize(1) == 1 &&
                  eTy.getDimSize(2) == qLen && eTy.getDimSize(3) == d) {
                outExpOp = exp;
                cur = exp.getResult();
              }
            }
          }
        }
      }
      SmallVector<int64_t> perm;
      Value unusedSrc;
      Operation *trCand = *cur.getUsers().begin();
      if (extractTransposePerm(trCand, perm, unusedSrc)) {
        auto trTy = dyn_cast<RankedTensorType>(trCand->getResult(0).getType());
        if (trTy && perm.size() == 4 && trTy.getRank() == 4 &&
            trTy.getDimSize(0) == trueB && trTy.getDimSize(1) == qLen &&
            trTy.getDimSize(2) == trueHq && trTy.getDimSize(3) == d) {
          if (perm[0] == 0 && perm[1] == 2 && perm[2] == 1 && perm[3] == 3) {
            outTrOp = trCand;
          } else if ((isDropUnitRank3 || (trueB == 1 && outExpOp)) &&
                     perm[0] == 1 && perm[1] == 2 && perm[2] == 0 &&
                     perm[3] == 3) {
            outTrOp = trCand;
          }
        } else if (trTy && perm.size() == 4 && trTy.getRank() == 4 &&
                   trueB == 1 && trTy.getDimSize(0) == qLen &&
                   trTy.getDimSize(1) == 1 && trTy.getDimSize(2) == trueHq &&
                   trTy.getDimSize(3) == d &&
                   ((!isDropUnitRank3 && perm[0] == 2 && perm[1] == 0 &&
                     perm[2] == 1 && perm[3] == 3) ||
                    (isDropUnitRank3 && perm[0] == 2 && perm[1] == 1 &&
                     perm[2] == 0 && perm[3] == 3))) {
          outTrOp = trCand;
          outTrIsS1HD = true;
        } else if ((isDropUnitRank3 || outColOp) && !outExpOp && trTy &&
                   perm.size() == 3 && trTy.getRank() == 3 && perm[0] == 1 &&
                   perm[1] == 0 && perm[2] == 2 &&
                   trTy.getDimSize(0) == qLen &&
                   trTy.getDimSize(1) == trueHq && trTy.getDimSize(2) == d) {
          outTrOp = trCand;
          outTrIsRank3 = true;
        }
      }
    }

    // Unwrap BHSD -> BSHD transposes if beneficial (bhsd=0 native execution).
    Value qBshd, kBshd0, vBshd0, kBshd1, vBshd1;
    int savedTr = (outTrOp ? 1 : 0);
    int addedTr = 0;
    SmallVector<Operation *> unwrapDead;
    auto isZeroCostReshapeAxis = [&](int64_t h) {
      return h == 1 || qLen == 1;
    };
    bool qUn = unwrapBhsdToBshd(builder, loc, isDropUnitRank3 ? q3Raw : q4,
                                trueB, trueHq, qLen, d, qBshd, unwrapDead);
    if (qUn) savedTr++;
    else if (!isZeroCostReshapeAxis(trueHq)) addedTr++;

    bool k0Un = false, v0Un = false, k1Un = false, v1Un = false;
    bool kvUnitAxis = (trueHkv == 1);
    if (useRingSegments) {
      k0Un = unwrapBhsdToBshd(builder, loc, kSeg0, trueB, trueHkv, seg0Len, d,
                              kBshd0, unwrapDead);
      v0Un = unwrapBhsdToBshd(builder, loc, vSeg0, trueB, trueHkv, seg0Len, d,
                              vBshd0, unwrapDead);
      k1Un = unwrapBhsdToBshd(builder, loc, kSeg1, trueB, trueHkv, seg1Len, d,
                              kBshd1, unwrapDead);
      v1Un = unwrapBhsdToBshd(builder, loc, vSeg1, trueB, trueHkv, seg1Len, d,
                              vBshd1, unwrapDead);
      if (!kvUnitAxis) {
        savedTr += (k0Un ? 1 : 0) + (v0Un ? 1 : 0) + (k1Un ? 1 : 0) + (v1Un ? 1 : 0);
        addedTr += (k0Un ? 0 : 1) + (v0Un ? 0 : 1) + (k1Un ? 0 : 1) + (v1Un ? 0 : 1);
      }
    } else {
      k0Un = unwrapBhsdToBshd(builder, loc, isDropUnitRank3 ? k3Raw : k4, trueB,
                              trueHkv, kvLen, d, kBshd0, unwrapDead);
      if (vDirectBshd3) {
        auto ty4 =
            RankedTensorType::get({1, kvLen, trueHkv, d}, builder.getBF16Type());
        SmallVector<ReassociationIndices> exp{{0, 1}, {2}, {3}};
        vBshd0 = tensor::ExpandShapeOp::create(builder, loc, ty4, vDirectBshd3,
                                               exp)
                     .getResult();
        v0Un = true;
        if (vDirectTrOp) unwrapDead.push_back(vDirectTrOp);
      } else {
        v0Un = unwrapBhsdToBshd(builder, loc, isDropUnitRank3 ? v3Raw : v4,
                                trueB, trueHkv, kvLen, d, vBshd0, unwrapDead);
      }
      if (!kvUnitAxis) {
        savedTr += (k0Un ? 1 : 0) + (v0Un ? 1 : 0);
        addedTr += (k0Un ? 0 : 1) + (v0Un ? 0 : 1);
      }
    }

    bool useBhsd0 = (savedTr > addedTr) && (qUn || outTrOp != nullptr);
    auto makeBhsdToBshdTr = [&](Value bhsdVal, int64_t b, int64_t h, int64_t s) -> Value {
      auto bt = dyn_cast<RankedTensorType>(bhsdVal.getType());
      if (bt && bt.getRank() == 2 && b == 1 && h == 1) {
        auto ty4 = RankedTensorType::get({1, s, 1, d}, builder.getBF16Type());
        SmallVector<ReassociationIndices> exp{{0, 1}, {2, 3}};
        return tensor::ExpandShapeOp::create(builder, loc, ty4, bhsdVal, exp)
            .getResult();
      }
      if (bt && bt.getRank() == 3) {
        auto ty4 = RankedTensorType::get({b, h, s, d}, builder.getBF16Type());
        SmallVector<ReassociationIndices> exp{{0, 1}, {2}, {3}};
        bhsdVal = tensor::ExpandShapeOp::create(builder, loc, ty4, bhsdVal, exp)
                      .getResult();
        bt = ty4;
      }
      if (bt && bt.getRank() == 4 && (h == 1 || s == 1) &&
          bt.getDimSize(0) == b && bt.getDimSize(1) == h &&
          bt.getDimSize(2) == s && bt.getDimSize(3) == d) {
        auto ty3 = RankedTensorType::get({b, s * h, d}, builder.getBF16Type());
        auto ty4 = RankedTensorType::get({b, s, h, d}, builder.getBF16Type());
        SmallVector<ReassociationIndices> cRe{{0}, {1, 2}, {3}};
        SmallVector<ReassociationIndices> eRe{{0}, {1, 2}, {3}};
        Value c3 =
            tensor::CollapseShapeOp::create(builder, loc, ty3, bhsdVal, cRe)
                .getResult();
        return tensor::ExpandShapeOp::create(builder, loc, ty4, c3, eRe)
            .getResult();
      }
      Value empty = tensor::EmptyOp::create(
          builder, loc, ArrayRef<int64_t>{b, s, h, d}, builder.getBF16Type());
      return linalg::TransposeOp::create(builder, loc, bhsdVal, empty,
                                         ArrayRef<int64_t>{0, 2, 1, 3})
          .getResult()[0];
    };
    auto liftBhsdSegTo4D = [&](Value seg, int64_t s) -> Value {
      auto st = dyn_cast<RankedTensorType>(seg.getType());
      if (st && st.getRank() == 2 && trueB == 1 && trueHkv == 1) {
        auto ty4 = RankedTensorType::get({1, 1, s, d}, builder.getBF16Type());
        SmallVector<ReassociationIndices> exp{{0, 1, 2}, {3}};
        return tensor::ExpandShapeOp::create(builder, loc, ty4, seg, exp)
            .getResult();
      }
      if (st && st.getRank() == 3) {
        auto ty4 = RankedTensorType::get({trueB, trueHkv, s, d},
                                         builder.getBF16Type());
        SmallVector<ReassociationIndices> exp{{0, 1}, {2}, {3}};
        return tensor::ExpandShapeOp::create(builder, loc, ty4, seg, exp)
            .getResult();
      }
      return seg;
    };

    SmallVector<Value> attnIns;
    if (useBhsd0) {
      maybeDeadOps.append(unwrapDead);
      Value qIn = qUn ? qBshd : makeBhsdToBshdTr(q4, trueB, trueHq, qLen);
      attnIns.push_back(qIn);
      if (useRingSegments) {
        attnIns.push_back(k0Un ? kBshd0 : makeBhsdToBshdTr(kSeg0, trueB, trueHkv, seg0Len));
        attnIns.push_back(v0Un ? vBshd0 : makeBhsdToBshdTr(vSeg0, trueB, trueHkv, seg0Len));
        attnIns.push_back(k1Un ? kBshd1 : makeBhsdToBshdTr(kSeg1, trueB, trueHkv, seg1Len));
        attnIns.push_back(v1Un ? vBshd1 : makeBhsdToBshdTr(vSeg1, trueB, trueHkv, seg1Len));
        maybeDeadOps.append(ringDeadOps);
      } else {
        attnIns.push_back(k0Un ? kBshd0 : makeBhsdToBshdTr(k4, trueB, trueHkv, kvLen));
        attnIns.push_back(v0Un ? vBshd0 : makeBhsdToBshdTr(v4, trueB, trueHkv, kvLen));
      }
    } else {
      attnIns.push_back(q4);
      if (useRingSegments) {
        attnIns.push_back(liftBhsdSegTo4D(kSeg0, seg0Len));
        attnIns.push_back(liftBhsdSegTo4D(vSeg0, seg0Len));
        attnIns.push_back(liftBhsdSegTo4D(kSeg1, seg1Len));
        attnIns.push_back(liftBhsdSegTo4D(vSeg1, seg1Len));
        maybeDeadOps.append(ringDeadOps);
      } else {
        attnIns.push_back(k4);
        if (vDirectBshd3) {
          Value emp3 = tensor::EmptyOp::create(
              builder, loc, ArrayRef<int64_t>{trueHkv, kvLen, d},
              builder.getBF16Type());
          Value tr3 = linalg::TransposeOp::create(builder, loc, vDirectBshd3,
                                                  emp3,
                                                  ArrayRef<int64_t>{1, 0, 2})
                          .getResult()[0];
          auto ty4 = RankedTensorType::get({1, trueHkv, kvLen, d},
                                           builder.getBF16Type());
          SmallVector<ReassociationIndices> exp{{0, 1}, {2}, {3}};
          attnIns.push_back(
              tensor::ExpandShapeOp::create(builder, loc, ty4, tr3, exp)
                  .getResult());
        } else {
          attnIns.push_back(v4);
        }
      }
    }

    auto callOutTy = useBhsd0
        ? RankedTensorType::get({trueB, qLen, trueHq, d}, builder.getBF16Type())
        : RankedTensorType::get({trueB, trueHq, qLen, d}, builder.getBF16Type());

    std::string attnKernelId = "laser_flash_attn_split_kv_sm120";
    if (!useRingSegments) {
      if (qLen <= 64 && (d == 64 || d == 128 || d == 256)) {
        attnKernelId = "laser_curated_splitkv_attn_sm120";
      } else if (qLen > 64 &&
                 ((!isCausal && qLen == kvLen && trueHq == trueHkv &&
                   (d == 48 || d == 64 || d == 72 || d == 80 || d == 128 ||
                    d == 256)) ||
                  (isCausal &&
                   (d == 48 || d == 64 || d == 80 || d == 128 || d == 256)))) {
        attnKernelId = "laser_curated_prefill_attn_sm120";
      }
    }
    std::string spec;
    llvm::raw_string_ostream os(spec);
    os << attnKernelId << "|batch=" << trueB
       << ",q_tokens=" << qLen << ",kv_tokens=" << kvLen
       << ",kv_stride=" << (useRingSegments ? seg0Len : kvLen)
       << ",q_heads=" << trueHq << ",kv_heads=" << trueHkv
       << ",head_dim=" << d << ",scale=" << scaleVal
       << ",is_bf16=1,bhsd=" << (useBhsd0 ? 0 : 1);
    if (isCausal) os << ",causal=1";
    if (useRingSegments) {
      os << ",use_ring_segments=1,segments=2,kv_seq_offset=" << seg0Len
         << ",kv_seq_stride=" << seg1Len;
    }

    auto callOp = emitFlowCmdCall(moduleOp, attn, builder, loc, spec, channelId,
                                  enablePdl, attnIns, TypeRange{callOutTy},
                                  cmdCounter);
    Value res = callOp.getResult(0);
    if (useBhsd0) {
      if (outTrOp) {
        Value repOut = res;
        if (outTrIsRank3) {
          SmallVector<ReassociationIndices> colRe{{0, 1}, {2}, {3}};
          repOut = tensor::CollapseShapeOp::create(
                       builder, loc, outTrOp->getResult(0).getType(), res,
                       colRe)
                       .getResult();
        } else if (outTrIsS1HD) {
          SmallVector<ReassociationIndices> colRe{{0, 1}, {2}, {3}};
          auto r3Ty = RankedTensorType::get({qLen, trueHq, d},
                                            builder.getBF16Type());
          Value c3 = tensor::CollapseShapeOp::create(builder, loc, r3Ty, res,
                                                     colRe)
                         .getResult();
          SmallVector<ReassociationIndices> expRe{{0, 1}, {2}, {3}};
          repOut = tensor::ExpandShapeOp::create(
                       builder, loc, outTrOp->getResult(0).getType(), c3,
                       expRe)
                       .getResult();
        }
        outTrOp->getResult(0).replaceAllUsesWith(repOut);
        if (outTrOp->use_empty()) outTrOp->erase();
        if (outExpOp && outExpOp.use_empty()) outExpOp->erase();
        if (outColOp && outColOp.use_empty()) outColOp->erase();
      } else {
        Value emptyBhsd = tensor::EmptyOp::create(
            builder, loc, ArrayRef<int64_t>{trueB, trueHq, qLen, d},
            builder.getBF16Type());
        Value trOut = linalg::TransposeOp::create(
                          builder, loc, res, emptyBhsd,
                          ArrayRef<int64_t>{0, 2, 1, 3})
                          .getResult()[0];
        if (!isRank4) {
          SmallVector<ReassociationIndices> colRe = {{0, 1}, {2}, {3}};
          trOut = tensor::CollapseShapeOp::create(builder, loc, outTy, trOut,
                                                  colRe)
                      .getResult();
        }
        attn.getResult(0).replaceAllUsesWith(trOut);
      }
    } else {
      if (!isRank4) {
        SmallVector<ReassociationIndices> colRe = {{0, 1}, {2}, {3}};
        res = tensor::CollapseShapeOp::create(builder, loc, outTy, res, colRe)
                  .getResult();
      }
      attn.getResult(0).replaceAllUsesWith(res);
    }

    if (attn.use_empty()) attn.erase();
    for (Operation *dead : llvm::reverse(maybeDeadOps)) {
      if (dead && dead->use_empty()) dead->erase();
    }
    return true;
  }

  // Fallback rank-3 BHSD lowering when rank-4 recovery wasn't applicable.
  Value qBhsd = attn.getQuery();
  Value kBhsd = attn.getKey();
  Value vBhsd = attn.getValue();

  bool kAlreadyUnwrapped = false;
  bool vAlreadyUnwrapped = false;
  if (!isRank4 && kvHeads == qHeads) {
    Value unK, unV;
    int64_t kUnH = 0, vUnH = 0;
    if (unwrapGqaRepeatRank3(builder, loc, kBhsd, kTransposed, qHeads, kvLen, d,
                             unK, kUnH) &&
        unwrapGqaRepeatRank3(builder, loc, vBhsd, vTransposed, qHeads, kvLen, d,
                             unV, vUnH) &&
        kUnH == vUnH && kUnH > 0 && (qHeads % kUnH == 0)) {
      kBhsd = unK;
      vBhsd = unV;
      kvHeads = kUnH;
      kAlreadyUnwrapped = true;
      vAlreadyUnwrapped = true;
    }
  }

  if (!kAlreadyUnwrapped && kTransposed) {
    SmallVector<int64_t> kShape = isRank4
        ? SmallVector<int64_t>{batch, kvHeads, kvLen, d}
        : SmallVector<int64_t>{kvHeads, kvLen, d};
    SmallVector<int64_t> perm = isRank4
        ? SmallVector<int64_t>{0, 1, 3, 2}
        : SmallVector<int64_t>{0, 2, 1};
    Value emptyK = tensor::EmptyOp::create(builder, loc, kShape,
                                           builder.getBF16Type());
    kBhsd = linalg::TransposeOp::create(builder, loc, kBhsd, emptyK, perm)
                .getResult()[0];
  }
  if (!vAlreadyUnwrapped && vTransposed) {
    bool unwrapped = false;
    if (!isRank4) {
      SmallVector<int64_t> permV;
      Value srcV;
      if (auto col = dyn_cast_or_null<tensor::CollapseShapeOp>(
              vBhsd.getDefiningOp())) {
        if (extractTransposePerm(col.getSrc().getDefiningOp(), permV, srcV)) {
          auto srcTy = dyn_cast<RankedTensorType>(srcV.getType());
          if (srcTy && srcTy.getRank() == 4 &&
              srcTy.getDimSize(0) * srcTy.getDimSize(1) == kvHeads &&
              srcTy.getDimSize(2) == kvLen && srcTy.getDimSize(3) == d &&
              permV.size() == 4 && permV[0] == 0 && permV[1] == 1 &&
              permV[2] == 3 && permV[3] == 2) {
            auto vOutTy = RankedTensorType::get({kvHeads, kvLen, d},
                                                builder.getBF16Type());
            SmallVector<ReassociationIndices> colRe = {{0, 1}, {2}, {3}};
            vBhsd = tensor::CollapseShapeOp::create(builder, loc, vOutTy, srcV,
                                                    colRe)
                        .getResult();
            unwrapped = true;
          }
        }
      } else if (extractTransposePerm(vBhsd.getDefiningOp(), permV, srcV)) {
        auto srcTy = dyn_cast<RankedTensorType>(srcV.getType());
        if (permV.size() == 3 && permV[0] == 0 && permV[1] == 2 &&
            permV[2] == 1 && srcTy && srcTy.getRank() == 3 &&
            srcTy.getDimSize(0) == kvHeads && srcTy.getDimSize(1) == kvLen &&
            srcTy.getDimSize(2) == d) {
          vBhsd = srcV;
          unwrapped = true;
        }
      }
    }
    if (!unwrapped) {
      SmallVector<int64_t> vShape = isRank4
          ? SmallVector<int64_t>{batch, kvHeads, kvLen, d}
          : SmallVector<int64_t>{kvHeads, kvLen, d};
      SmallVector<int64_t> perm = isRank4
          ? SmallVector<int64_t>{0, 1, 3, 2}
          : SmallVector<int64_t>{0, 2, 1};
      Value emptyV = tensor::EmptyOp::create(builder, loc, vShape,
                                             builder.getBF16Type());
      vBhsd = linalg::TransposeOp::create(builder, loc, vBhsd, emptyV, perm)
                  .getResult()[0];
    }
  }

  std::string attnKernelId = "laser_flash_attn_split_kv_sm120";
  if (qLen <= 64 && (d == 64 || d == 128 || d == 256)) {
    attnKernelId = "laser_curated_splitkv_attn_sm120";
  } else if (qLen > 64 &&
             ((!isCausal && qLen == kvLen && qHeads == kvHeads &&
               (d == 48 || d == 64 || d == 72 || d == 80 || d == 128 ||
                d == 256)) ||
              (isCausal &&
               (d == 48 || d == 64 || d == 80 || d == 128 || d == 256)))) {
    attnKernelId = "laser_curated_prefill_attn_sm120";
  }

  std::string spec;
  llvm::raw_string_ostream os(spec);
  os << attnKernelId << "|batch=" << batch
     << ",q_tokens=" << qLen << ",kv_tokens=" << kvLen
     << ",kv_stride=" << kvLen << ",q_heads=" << qHeads
     << ",kv_heads=" << kvHeads << ",head_dim=" << d << ",scale=" << scaleVal
     << ",is_bf16=1,bhsd=1";
  if (isCausal) {
    os << ",causal=1";
  }

  auto callOp = emitFlowCmdCall(moduleOp, attn, builder, loc, spec, channelId,
                                enablePdl, ValueRange{qBhsd, kBhsd, vBhsd},
                                TypeRange{outTy}, cmdCounter);
  attn.getResult(0).replaceAllUsesWith(callOp.getResult(0));
  attn.erase();
  return true;
}

static llvm::json::Array capturePredictedSlices(mlir::ModuleOp moduleOp) {
  llvm::json::Array slicesArr;
  moduleOp.walk([&](Operation *op) {
    if (auto s = op->getAttrOfType<Sched::ResourceSliceAttr>(
            "laser.resource_slice")) {
      llvm::json::Object sObj;
      sObj["op"] = op->getName().getStringRef().str();
      sObj["resource_id"] = s.getResourceId().str();
      sObj["phase"] = s.getPhase().str();
      sObj["t_start_us"] = s.getTStartUs().getValueAsDouble();
      sObj["t_end_us"] = s.getTEndUs().getValueAsDouble();
      sObj["unit_share"] = s.getUnitShare().getValueAsDouble();
      sObj["bw_gbs"] = s.getBwGbs().getValueAsDouble();
      if (auto k = op->getAttrOfType<StringAttr>("laser.selected_kernel_id")) {
        sObj["kernel_id"] = k.getValue().str();
      }
      slicesArr.push_back(std::move(sObj));
    }
  });
  return slicesArr;
}

static void emitExecutionPlanJson(mlir::ModuleOp moduleOp, StringRef outPath,
                                  StringRef quantTier, bool enablePdl,
                                  int64_t batchSize, const GpuModel &gpu,
                                  llvm::json::Array preCapturedSlices) {
  if (outPath.empty()) {
    return;
  }
  llvm::sys::fs::create_directories(llvm::sys::path::parent_path(outPath));

  llvm::json::Object root;
  root["schema_version"] = "2.0";
  root["compiler"] = "iree-laser-vla-cpp";
  root["quant_tier"] = quantTier.str();
  root["pdl_enabled"] = enablePdl;
  root["batch_size"] = batchSize;

  llvm::json::Object gpuObj;
  gpuObj["arch"] = gpu.arch;
  gpuObj["sku"] = gpu.sku;
  gpuObj["sm_count"] = gpu.sm_count;
  gpuObj["l2_cache_bytes"] = gpu.l2_cache_bytes;
  gpuObj["l2_usable_bytes"] = gpu.l2UsableBytes();
  gpuObj["dram_bw_gbs"] = gpu.dram_bw_gbs;
  gpuObj["vram_budget_bytes"] = gpu.vram_budget_bytes;
  root["gpu_model"] = std::move(gpuObj);

  auto getI64 = [&](StringRef name, int64_t def = 0) -> int64_t {
    if (auto a = moduleOp->getAttrOfType<IntegerAttr>(name)) {
      return a.getInt();
    }
    return def;
  };
  auto getF64 = [&](StringRef name, double def = 0.0) -> double {
    if (auto a = moduleOp->getAttrOfType<FloatAttr>(name)) {
      return a.getValueAsDouble();
    }
    return def;
  };
  auto getBool = [&](StringRef name, bool def = false) -> bool {
    if (auto a = moduleOp->getAttrOfType<BoolAttr>(name)) {
      return a.getValue();
    }
    return def;
  };

  llvm::json::Object arenas;
  arenas["constant_bank_bytes"] = getI64("laser.constant_bank_bytes");
  arenas["transient_arena_bytes"] = getI64("laser.transient_arena_bytes");
  arenas["multi_reader_slot_bytes"] = getI64("laser.multi_reader_slot_bytes");
  arenas["session_arena_bytes"] = getI64("laser.session_arena_bytes");
  arenas["peak_vram_bytes"] = getI64("laser.peak_vram_bytes");
  arenas["vram_budget_bytes"] =
      getI64("laser.vram_budget_bytes", gpu.vram_budget_bytes);
  arenas["steady_state_malloc_count"] = getI64("laser.steady_state_malloc_count");
  arenas["emplaced_static_arena_bytes"] = getI64("laser.emplaced_static_arena_bytes");
  arenas["emplaced_linear_arena_bytes"] = getI64("laser.emplaced_linear_arena_bytes");
  root["arenas"] = std::move(arenas);

  llvm::json::Object des;
  des["makespan_us"] = getF64("laser.des_makespan_us");
  des["scheduling_makespan_us"] = getF64("laser.des_scheduling_makespan_us");
  des["dynamic_dispatches"] = getI64("laser.des_dynamic_dispatches");
  des["pdl_dispatches"] = getI64("laser.des_pdl_dispatches");
  des["copy_count"] = getI64("laser.des_copies");
  des["copy_bytes"] = getI64("laser.des_copy_bytes");
  des["forwarded_output_copies"] = getI64("laser.forwarded_output_copies");
  des["basis"] = moduleOp->hasAttr("laser.des_dynamic_dispatches") ? "hal_commands" : "stage_schedule";
  des["chunk_c"] = getI64("laser.des_chunk_c", 1);
  des["prefetch_lead"] = getI64("laser.des_prefetch_lead", 1);
  des["pingpong_session"] = getBool("laser.des_pingpong", true);
  des["bus_wires_total"] = getI64("laser.bus_wires_total");
  des["bus_wires_pruned"] = getI64("laser.bus_wires_pruned");
  des["static_hoisted_calls"] = getI64("laser.static_hoisted_calls");
  des["static_hoisted_bytes"] = getI64("laser.static_hoisted_bytes");
  des["licm_hoisted_ops"] = getI64("laser.licm_hoisted_ops");
  des["licm_deduped_unrolled_ops"] = getI64("laser.licm_deduped_unrolled_ops");
  des["stages_formed"] = getI64("laser.stages_formed");
  des["escape_values_promoted"] = getI64("laser.escape_values_promoted");
  des["megakernels_lifted"] = getI64("laser.megakernels_lifted");
  des["linear_recurrences_lifted"] = getI64("laser.linear_recurrences_lifted");
  root["des_summary"] = std::move(des);

  llvm::json::Object cert;
  cert["passed"] = getBool("laser.verifier_passed", true);
  cert["gate1_memory_budget"] = getBool("laser.gate_memory_budget", true);
  cert["gate2_raw_causality"] = getBool("laser.gate_raw_causality", true);
  cert["gate3_war_waw_safety"] = getBool("laser.gate_war_waw_safety", true);
  cert["gate4_acyclicity"] = getBool("laser.gate_acyclicity", true);
  cert["static_complete"] = getBool("laser.static_complete", true);
  cert["unfused_beneficial_ops"] = getI64("laser.unfused_beneficial_ops", 0);
  cert["unhoisted_invariant_ops"] = getI64("laser.unhoisted_invariant_ops", 0);
  cert["redundant_view_copy_dispatches"] =
      getI64("laser.redundant_view_copy_dispatches", 0);
  cert["iree_llvmgpu_ptx_dispatches"] =
      getI64("laser.iree_llvmgpu_ptx_dispatches", 0);
  cert["total_dispatches"] = getI64("laser.total_dispatches", 0);
  cert["estimated_dispatch_overhead_ms"] =
      getF64("laser.estimated_dispatch_overhead_ms", 0.0);
  root["verifier_cert"] = std::move(cert);
  root["row_norm_folds"] = getI64("laser.row_norm_folds");
  root["optimized_weight_tensors"] = getI64("laser.optimized_weight_blocks");
  root["compensated_bf16_calls"] = getI64("laser.compensated_bf16_calls");
  root["channels_last_patch_folds"] = getI64("laser.channels_last_patch_folds");
  root["identity_permutation_chains"] = getI64("laser.identity_permutation_chains");
  root["dead_helper_calls"] = getI64("laser.dead_helper_calls");
  root["total_dispatches"] = getI64("laser.total_dispatches", 0);
  root["estimated_dispatch_overhead_ms"] =
      getF64("laser.estimated_dispatch_overhead_ms", 0.0);
  root["unfused_beneficial_ops"] = getI64("laser.unfused_beneficial_ops", 0);
  root["unhoisted_invariant_ops"] = getI64("laser.unhoisted_invariant_ops", 0);
  root["redundant_view_copy_dispatches"] =
      getI64("laser.redundant_view_copy_dispatches", 0);
  root["iree_llvmgpu_ptx_dispatches"] =
      getI64("laser.iree_llvmgpu_ptx_dispatches", 0);

  llvm::json::Array provArr;
  if (auto arr =
          moduleOp->getAttrOfType<ArrayAttr>("laser.kernel_provenance_table")) {
    for (Attribute a : arr) {
      if (auto p = dyn_cast<HAL::KernelProvenanceAttr>(a)) {
        llvm::json::Object pObj;
        pObj["kernel_id"] = p.getKernelId().str();
        pObj["origin_kind"] = p.getOriginKind().str();
        pObj["source_repo"] = p.getSourceRepo().str();
        pObj["commit_or_version"] = p.getCommitOrVersion().str();
        pObj["source_file"] = p.getSourceFile().str();
        pObj["original_symbol"] = p.getOriginalSymbol().str();
        pObj["license"] = p.getLicense().str();
        provArr.push_back(std::move(pObj));
      }
    }
  }
  root["kernel_provenance"] = std::move(provArr);

  if (preCapturedSlices.empty()) {
    preCapturedSlices = capturePredictedSlices(moduleOp);
  }
  root["predicted_slices"] = std::move(preCapturedSlices);

  std::error_code ec;
  llvm::raw_fd_ostream os(outPath, ec, llvm::sys::fs::OF_Text);
  if (!ec) {
    os << llvm::formatv("{0:2}", llvm::json::Value(std::move(root))) << "\n";
  }
}

//===----------------------------------------------------------------------===//
// Horizontal Sibling GEMM Concatenation (Gate+Up, M==1 QKV) & 5-Kernel Fusion
//===----------------------------------------------------------------------===//

struct InspectedGemm {
  Operation *op = nullptr;
  std::string candKernelId;
  int32_t channelId = 2;
  Value aVal;
  Value bVal;
  int64_t batch = 1;
  int64_t seqLen = 0;
  int64_t M = 0;
  int64_t N = 0;
  int64_t K = 0;
  bool bAlreadyNK = false;
  bool isRank3Out = false;
  Value targetVal;
  Value biasVal;
  SmallVector<Operation *> deadChainOps;
  SmallVector<Operation *> preTruncShapeOps;
  ElemFmt resolvedFmt = ElemFmt::BF16;
  bool weightOnly = false;
  bool hasPointwiseEpi = false;
  // SwiGLU / GeGLU gate/up detection:
  bool isGeGlu = false;
  Operation *sigOp = nullptr;
  Operation *siluOp = nullptr;
  Operation *geGluOp = nullptr;
  Operation *swiGluMulOp = nullptr;
  Value swiGluOtherOperand;
};

static bool matchGeluBody(linalg::GenericOp gen);
static bool extractContigHalfSlicesFromPacked(
    Value a, Value b, Value &outPacked2D, int64_t &outM, int64_t &outN,
    SmallVectorImpl<Operation *> *deadSliceOps);

static int64_t padUnalignedPackedGluMlp(mlir::ModuleOp moduleOp,
                                       WeightHoister &hoister) {
  auto extractLinalgGemm = [&](Operation *op, Value &aVal, Value &bVal,
                               int64_t &batch, int64_t &seqLen, int64_t &M,
                               int64_t &N, int64_t &K, bool &bAlreadyNK,
                               bool &isRank3) -> bool {
    batch = 1;
    seqLen = 0;
    M = N = K = 0;
    bAlreadyNK = false;
    isRank3 = false;
    if (auto mm = dyn_cast<linalg::MatmulOp>(op)) {
      aVal = mm.getInputs()[0];
      bVal = mm.getInputs()[1];
      auto aTy = dyn_cast<RankedTensorType>(aVal.getType());
      auto bTy = dyn_cast<RankedTensorType>(bVal.getType());
      if (!aTy || !bTy || !aTy.hasStaticShape() || !bTy.hasStaticShape() ||
          aTy.getRank() != 2 || bTy.getRank() != 2 ||
          !aTy.getElementType().isBF16() || !bTy.getElementType().isBF16()) {
        return false;
      }
      auto maps = mm.getIndexingMapsArray();
      MLIRContext *ctx = mm.getContext();
      auto d0 = getAffineDimExpr(0, ctx), d1 = getAffineDimExpr(1, ctx),
           d2 = getAffineDimExpr(2, ctx);
      if (maps.size() != 3 || maps[0] != AffineMap::get(3, 0, {d0, d2}, ctx) ||
          maps[2] != AffineMap::get(3, 0, {d0, d1}, ctx)) {
        return false;
      }
      M = aTy.getDimSize(0);
      K = aTy.getDimSize(1);
      if (maps[1] == AffineMap::get(3, 0, {d2, d1}, ctx)) {
        N = bTy.getDimSize(1);
        bAlreadyNK = false;
        if (bTy.getDimSize(0) != K) return false;
      } else if (maps[1] == AffineMap::get(3, 0, {d1, d2}, ctx)) {
        N = bTy.getDimSize(0);
        bAlreadyNK = true;
        if (bTy.getDimSize(1) != K) return false;
      } else {
        return false;
      }
      seqLen = M;
      return true;
    }
    if (auto bmm = dyn_cast<linalg::BatchMatmulOp>(op)) {
      aVal = bmm.getInputs()[0];
      bVal = bmm.getInputs()[1];
      auto aTy = dyn_cast<RankedTensorType>(aVal.getType());
      auto bTy = dyn_cast<RankedTensorType>(bVal.getType());
      if (!aTy || !bTy || !aTy.hasStaticShape() || !bTy.hasStaticShape() ||
          aTy.getRank() != 3 ||
          (bTy.getRank() != 2 &&
           (bTy.getRank() != 3 ||
            (bTy.getDimSize(0) != aTy.getDimSize(0) &&
             bTy.getDimSize(0) != 1))) ||
          !aTy.getElementType().isBF16() || !bTy.getElementType().isBF16()) {
        return false;
      }
      auto maps = bmm.getIndexingMapsArray();
      MLIRContext *ctx = bmm.getContext();
      auto d0 = getAffineDimExpr(0, ctx), d1 = getAffineDimExpr(1, ctx),
           d2 = getAffineDimExpr(2, ctx), d3 = getAffineDimExpr(3, ctx);
      if (maps.size() != 3 ||
          maps[0] != AffineMap::get(4, 0, {d0, d1, d3}, ctx) ||
          maps[2] != AffineMap::get(4, 0, {d0, d1, d2}, ctx)) {
        return false;
      }
      batch = aTy.getDimSize(0);
      seqLen = aTy.getDimSize(1);
      M = batch * seqLen;
      K = aTy.getDimSize(2);
      if (bTy.getRank() == 2) {
        if (maps[1] == AffineMap::get(4, 0, {d3, d2}, ctx)) {
          N = bTy.getDimSize(1);
          bAlreadyNK = false;
          if (bTy.getDimSize(0) != K) return false;
        } else if (maps[1] == AffineMap::get(4, 0, {d2, d3}, ctx)) {
          N = bTy.getDimSize(0);
          bAlreadyNK = true;
          if (bTy.getDimSize(1) != K) return false;
        } else {
          return false;
        }
      } else if (maps[1] == AffineMap::get(4, 0, {d0, d3, d2}, ctx)) {
        N = bTy.getDimSize(2);
        bAlreadyNK = false;
        if (bTy.getDimSize(1) != K) return false;
      } else if (maps[1] == AffineMap::get(4, 0, {d0, d2, d3}, ctx)) {
        N = bTy.getDimSize(1);
        bAlreadyNK = true;
        if (bTy.getDimSize(2) != K) return false;
      } else {
        return false;
      }
      isRank3 = true;
      return true;
    }
    if (isBatchedContractionGeneric(op, &batch, &seqLen, &N, &K, &isRank3)) {
      auto gen = cast<linalg::GenericOp>(op);
      aVal = gen.getDpsInputOperand(0)->get();
      bVal = gen.getDpsInputOperand(1)->get();
      M = batch * seqLen;
      bAlreadyNK = true;
      return true;
    }
    return false;
  };

  SmallVector<linalg::GenericOp> mulOps;
  moduleOp.walk([&](linalg::GenericOp gen) {
    if (!gen->getParentOfType<IREE::Util::InitializerOp>()) {
      mulOps.push_back(gen);
    }
  });

  int64_t paddedCount = 0;
  DenseSet<Operation *> erasedOps;
  for (linalg::GenericOp mulOp : mulOps) {
    if (!mulOp || erasedOps.contains(mulOp.getOperation()) ||
        mulOp.use_empty() || !mulOp.getResult(0).hasOneUse()) {
      continue;
    }
    Value inA, inB;
    if (!isBinaryElementwiseMul(mulOp, inA, inB)) continue;

    Operation *downOp = *mulOp.getResult(0).getUsers().begin();
    if (!downOp || downOp->getBlock() != mulOp->getBlock()) continue;
    Value dA, dB;
    int64_t dBatch = 1, dSeq = 0, dM = 0, dN = 0, dK = 0;
    bool dNK = false, dR3 = false;
    if (!extractLinalgGemm(downOp, dA, dB, dBatch, dSeq, dM, dN, dK, dNK,
                           dR3) ||
        dA != mulOp.getResult(0)) {
      continue;
    }

    Value gateSlice, upSlice;
    linalg::GenericOp sgOp, mulSigOp, ggOp;
    bool isGeGlu = false;
    auto tryMatchSilu = [&](Value siluV, Value upV) -> bool {
      auto mSig = dyn_cast_or_null<linalg::GenericOp>(siluV.getDefiningOp());
      if (!mSig || !siluV.hasOneUse()) return false;
      Value m0, m1;
      if (!isBinaryElementwiseMul(mSig, m0, m1)) return false;
      auto checkSig = [&](Value sCand, Value gCand) -> bool {
        auto sg = dyn_cast_or_null<linalg::GenericOp>(sCand.getDefiningOp());
        if (!sg || !sCand.hasOneUse() || sg.getNumDpsInputs() != 1 ||
            sg.getDpsInputOperand(0)->get() != gCand) {
          return false;
        }
        bool hasNeg = false, hasExp = false, hasAdd = false, hasDiv = false;
        for (Operation &o : sg.getRegion().front()) {
          if (isa<arith::NegFOp>(o)) hasNeg = true;
          else if (isa<math::ExpOp>(o)) hasExp = true;
          else if (isa<arith::AddFOp>(o)) hasAdd = true;
          else if (isa<arith::DivFOp>(o)) hasDiv = true;
          else if (!isa<linalg::YieldOp>(o)) return false;
        }
        if (!(hasNeg && hasExp && hasAdd && hasDiv)) return false;
        sgOp = sg;
        mulSigOp = mSig;
        gateSlice = gCand;
        upSlice = upV;
        return true;
      };
      return checkSig(m0, m1) || checkSig(m1, m0);
    };
    auto tryMatchGelu = [&](Value geluV, Value upV) -> bool {
      auto gg = dyn_cast_or_null<linalg::GenericOp>(geluV.getDefiningOp());
      if (!gg || !geluV.hasOneUse() || !matchGeluBody(gg)) return false;
      ggOp = gg;
      isGeGlu = true;
      gateSlice = gg.getDpsInputOperand(0)->get();
      upSlice = upV;
      return true;
    };
    if (!tryMatchSilu(inA, inB) && !tryMatchSilu(inB, inA) &&
        !tryMatchGelu(inA, inB) && !tryMatchGelu(inB, inA)) {
      continue;
    }

    Value packedSrc;
    int64_t packM = 0, packN = 0;
    SmallVector<Operation *> sliceDeadOps;
    if (!extractContigHalfSlicesFromPacked(gateSlice, upSlice, packedSrc, packM,
                                          packN, &sliceDeadOps)) {
      continue;
    }
    int64_t H = packN;
    if (H < 256 || (H % 32) == 0 || dK != H || dM != packM) continue;

    // Trace `packedSrc` back through optional 1D bias and truncf to `guOp`.
    Value cur = packedSrc;
    linalg::GenericOp biasOp, truncOp;
    Value biasVal;
    if (auto bGen = dyn_cast_or_null<linalg::GenericOp>(cur.getDefiningOp())) {
      bool allUsersAreSlices = llvm::all_of(cur.getUsers(), [&](Operation *u) {
        return llvm::is_contained(sliceDeadOps, u);
      });
      if (allUsersAreSlices && bGen.getNumDpsInputs() == 2) {
        Value candBias;
        if (is1DBiasAdd(bGen, bGen.getDpsInputOperand(0)->get(), 2 * H,
                        candBias)) {
          biasOp = bGen;
          biasVal = candBias;
          cur = bGen.getDpsInputOperand(0)->get();
        }
      }
    }
    if (auto tGen = dyn_cast_or_null<linalg::GenericOp>(cur.getDefiningOp())) {
      bool truncOnlyUsedHere =
          cur.hasOneUse() ||
          llvm::all_of(cur.getUsers(), [&](Operation *u) {
            return llvm::is_contained(sliceDeadOps, u);
          });
      if (truncOnlyUsedHere && isPureTruncF32ToBF16(tGen)) {
        truncOp = tGen;
        cur = tGen.getDpsInputOperand(0)->get();
      }
    }
    Operation *guOp = cur.getDefiningOp();
    bool guOnlyUsedHere =
        cur.hasOneUse() ||
        llvm::all_of(cur.getUsers(), [&](Operation *u) {
          return llvm::is_contained(sliceDeadOps, u);
        });
    if (!guOp || !guOnlyUsedHere || guOp->getBlock() != mulOp->getBlock()) {
      continue;
    }
    Value gA, gB;
    int64_t gBatch = 1, gSeq = 0, gM = 0, gN = 0, gK = 0;
    bool gNK = false, gR3 = false;
    if (!extractLinalgGemm(guOp, gA, gB, gBatch, gSeq, gM, gN, gK, gNK, gR3) ||
        gM != dM || gN != 2 * H || (gK % 16) != 0) {
      continue;
    }

    Operation *topFuncOp = mulOp;
    while (topFuncOp && topFuncOp->getParentOp() != moduleOp.getOperation()) {
      topFuncOp = topFuncOp->getParentOp();
    }
    if (!topFuncOp || topFuncOp->getNumRegions() == 0 ||
        topFuncOp->getRegion(0).empty()) {
      continue;
    }
    Block *entryBlock = &topFuncOp->getRegion(0).front();

    auto resolveWeight2D = [&](Value bIn, bool bNK, int64_t batch, int64_t K,
                               int64_t N, bool r3) -> Value {
      auto bTy = dyn_cast<RankedTensorType>(bIn.getType());
      if (!r3 || (bTy && bTy.getRank() == 2)) return bIn;
      if (batch > 1) {
        OpBuilder tb(downOp);
        Value unwrapped = unwrapBatchInvariantB(tb, downOp->getLoc(), bIn,
                                                batch, bNK ? N : K, bNK ? K : N);
        if (!unwrapped) return Value{};
        return bNK ? collapseRank3BatchTo2D(tb, downOp->getLoc(), unwrapped)
                   : unwrapped;
      }
      if (bNK) {
        OpBuilder tb(downOp);
        return collapseRank3BatchTo2D(tb, downOp->getLoc(), bIn);
      }
      OpBuilder tb(downOp);
      auto ty = cast<RankedTensorType>(bIn.getType());
      auto out2DTy =
          RankedTensorType::get({ty.getDimSize(1), ty.getDimSize(2)},
                                ty.getElementType());
      SmallVector<ReassociationIndices> colRe{{0, 1}, {2}};
      return tensor::CollapseShapeOp::create(tb, downOp->getLoc(), out2DTy,
                                             bIn, colRe)
          .getResult();
    };

    Value gB2D = resolveWeight2D(gB, gNK, gBatch, gK, 2 * H, gR3);
    Value dB2D = resolveWeight2D(dB, dNK, dBatch, H, dN, dR3);
    if (!gB2D || !dB2D) continue;
    if (!hoister.canHoistStaticWeight(topFuncOp, gB2D, gNK, gK, 2 * H) ||
        !hoister.canHoistStaticWeight(topFuncOp, dB2D, dNK, H, dN)) {
      continue;
    }
    if (biasVal) {
      SmallVector<Operation *> bOps;
      DenseSet<Operation *> bVis;
      if (!hoister.collectStaticChain(biasVal, entryBlock, bOps, bVis)) {
        continue;
      }
    }

    int64_t HPad = ((H + 127) / 128) * 128;
    int64_t twoHPad = 2 * HPad;
    Location loc = downOp->getLoc();
    NamedAttrList dialectAttrs;
    hoister.ensureSharedInit(topFuncOp, loc, dialectAttrs);
    OpBuilder modBuilder(hoister.sharedInitOp);
    OpBuilder initBuilder(hoister.sharedRetOp);
    auto bf16Ty = initBuilder.getBF16Type();

    auto makeGlobal = [&](StringRef prefix,
                          Value valToStore) -> IREE::Util::GlobalOp {
      std::string symName;
      do {
        symName = (prefix + Twine(hoister.globalCounter++)).str();
      } while (moduleOp.lookupSymbol(symName));
      auto gOp = IREE::Util::GlobalOp::create(
          modBuilder, loc, symName, /*isMutable=*/false, valToStore.getType());
      SymbolTable::setSymbolVisibility(gOp, SymbolTable::Visibility::Private);
      gOp->setDialectAttrs(dialectAttrs);
      gOp.createStoreOp(loc, valToStore, initBuilder);
      return gOp;
    };

    // Pack Gate+Up weight [2*H, gK] -> [2*HPad, gK] (0-padded) -> [gK, 2*HPad]
    Value wGuNK =
        hoister.materializeNKInInit(topFuncOp, initBuilder, loc, gB2D, gNK, gK,
                                    2 * H);
    if (!wGuNK) continue;
    Value zeroBf16 = arith::ConstantOp::create(
        initBuilder, loc, initBuilder.getZeroAttr(bf16Ty));
    Value empPadGu = tensor::EmptyOp::create(
                         initBuilder, loc, ArrayRef<int64_t>{twoHPad, gK},
                         bf16Ty)
                         .getResult();
    Value wGuPadNK =
        linalg::FillOp::create(initBuilder, loc, zeroBf16, empPadGu)
            .getResult(0);
    Value wGateSlice = tensor::ExtractSliceOp::create(
                           initBuilder, loc, wGuNK,
                           ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(0),
                                                  initBuilder.getIndexAttr(0)},
                           ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(H),
                                                  initBuilder.getIndexAttr(gK)},
                           ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(1),
                                                  initBuilder.getIndexAttr(1)})
                           .getResult();
    Value wUpSlice = tensor::ExtractSliceOp::create(
                         initBuilder, loc, wGuNK,
                         ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(H),
                                                initBuilder.getIndexAttr(0)},
                         ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(H),
                                                initBuilder.getIndexAttr(gK)},
                         ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(1),
                                                initBuilder.getIndexAttr(1)})
                         .getResult();
    wGuPadNK = tensor::InsertSliceOp::create(
                   initBuilder, loc, wGateSlice, wGuPadNK,
                   ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(0),
                                          initBuilder.getIndexAttr(0)},
                   ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(H),
                                          initBuilder.getIndexAttr(gK)},
                   ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(1),
                                          initBuilder.getIndexAttr(1)})
                   .getResult();
    wGuPadNK = tensor::InsertSliceOp::create(
                   initBuilder, loc, wUpSlice, wGuPadNK,
                   ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(HPad),
                                          initBuilder.getIndexAttr(0)},
                   ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(H),
                                          initBuilder.getIndexAttr(gK)},
                   ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(1),
                                          initBuilder.getIndexAttr(1)})
                   .getResult();
    auto gWGu = makeGlobal("__laser_wgu_pad_", wGuPadNK);
    hoister.sharedInitValues[gWGu.getSymName()] = wGuPadNK;

    IREE::Util::GlobalOp gBiasGu;
    if (biasVal) {
      SmallVector<Operation *> bOps;
      DenseSet<Operation *> bVis;
      hoister.collectStaticChain(biasVal, entryBlock, bOps, bVis);
      IRMapping bMap;
      for (Operation *srcOp : bOps) {
        if (auto lOp = dyn_cast<IREE::Util::GlobalLoadOp>(srcOp)) {
          auto g = moduleOp.lookupSymbol<IREE::Util::GlobalOp>(lOp.getGlobal());
          if (g && g.getInitialValueAttr() &&
              isa<TypedAttr>(g.getInitialValueAttr())) {
            auto cst = IREE::Flow::TensorConstantOp::create(
                initBuilder, loc, g.getType(),
                cast<TypedAttr>(g.getInitialValueAttr()));
            bMap.map(lOp.getResult(), cst.getResult());
            continue;
          }
        }
        Operation *cloned = srcOp->clone(bMap);
        initBuilder.insert(cloned);
      }
      Value bInit = bMap.lookup(biasVal);
      auto bTy = cast<RankedTensorType>(bInit.getType());
      if (bTy.getRank() > 1) {
        SmallVector<ReassociationIndices> reassoc(1);
        for (int64_t d = 0; d < bTy.getRank(); ++d) reassoc[0].push_back(d);
        bInit = tensor::CollapseShapeOp::create(
                    initBuilder, loc, RankedTensorType::get({2 * H}, bf16Ty),
                    bInit, reassoc)
                    .getResult();
      }
      Value empBPad = tensor::EmptyOp::create(
                          initBuilder, loc, ArrayRef<int64_t>{twoHPad}, bf16Ty)
                          .getResult();
      Value bPad =
          linalg::FillOp::create(initBuilder, loc, zeroBf16, empBPad)
              .getResult(0);
      Value bg = tensor::ExtractSliceOp::create(
                     initBuilder, loc, bInit,
                     ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(0)},
                     ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(H)},
                     ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(1)})
                     .getResult();
      Value bu = tensor::ExtractSliceOp::create(
                     initBuilder, loc, bInit,
                     ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(H)},
                     ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(H)},
                     ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(1)})
                     .getResult();
      bPad = tensor::InsertSliceOp::create(
                 initBuilder, loc, bg, bPad,
                 ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(0)},
                 ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(H)},
                 ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(1)})
                 .getResult();
      bPad = tensor::InsertSliceOp::create(
                 initBuilder, loc, bu, bPad,
                 ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(HPad)},
                 ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(H)},
                 ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(1)})
                 .getResult();
      gBiasGu = makeGlobal("__laser_bgu_pad_", bPad);
    }

    // Pack Down weight [dN, H] -> [dN, HPad] (0-padded) -> [HPad, dN]
    Value wDnNK =
        hoister.materializeNKInInit(topFuncOp, initBuilder, loc, dB2D, dNK, H,
                                    dN);
    if (!wDnNK) continue;
    Value empPadDn = tensor::EmptyOp::create(
                         initBuilder, loc, ArrayRef<int64_t>{dN, HPad}, bf16Ty)
                         .getResult();
    Value wDnPadNK =
        linalg::FillOp::create(initBuilder, loc, zeroBf16, empPadDn)
            .getResult(0);
    wDnPadNK = tensor::InsertSliceOp::create(
                   initBuilder, loc, wDnNK, wDnPadNK,
                   ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(0),
                                          initBuilder.getIndexAttr(0)},
                   ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(dN),
                                          initBuilder.getIndexAttr(H)},
                   ArrayRef<OpFoldResult>{initBuilder.getIndexAttr(1),
                                          initBuilder.getIndexAttr(1)})
                   .getResult();
    auto gWDn = makeGlobal("__laser_wdn_pad_", wDnPadNK);
    hoister.sharedInitValues[gWDn.getSymName()] = wDnPadNK;

    OpBuilder builder(downOp);
    Value a2d = collapseRank3BatchTo2D(builder, loc, gA);
    auto guWL = gWGu.createLoadOp(loc, builder);
    guWL.setGlobalImmutable(true);
    auto dnWL = gWDn.createLoadOp(loc, builder);
    dnWL.setGlobalImmutable(true);

    auto f32Ty = builder.getF32Type();
    Value zeroF32 = arith::ConstantOp::create(
        builder, loc, builder.getZeroAttr(f32Ty));
    Value empGuFill = tensor::EmptyOp::create(
                          builder, loc, ArrayRef<int64_t>{gM, twoHPad}, f32Ty)
                          .getResult();
    Value guFill =
        linalg::FillOp::create(builder, loc, zeroF32, empGuFill).getResult(0);
    auto *mCtx = builder.getContext();
    auto d0E = getAffineDimExpr(0, mCtx), d1E = getAffineDimExpr(1, mCtx),
         d2E = getAffineDimExpr(2, mCtx);
    SmallVector<AffineMap> contrMaps{
        AffineMap::get(3, 0, {d0E, d2E}, mCtx),
        AffineMap::get(3, 0, {d1E, d2E}, mCtx),
        AffineMap::get(3, 0, {d0E, d1E}, mCtx)};
    SmallVector<utils::IteratorType> contrIters{
        utils::IteratorType::parallel, utils::IteratorType::parallel,
        utils::IteratorType::reduction};
    auto buildContraction = [&](Value lhs, Value rhs, Value initF32,
                                RankedTensorType outTy) -> Operation * {
      return linalg::GenericOp::create(
          builder, loc, TypeRange{outTy}, ValueRange{lhs, rhs},
          ValueRange{initF32}, contrMaps, contrIters,
          [&](OpBuilder &b, Location l, ValueRange args) {
            Value la = arith::ExtFOp::create(b, l, f32Ty, args[0]).getResult();
            Value rb = arith::ExtFOp::create(b, l, f32Ty, args[1]).getResult();
            Value pr = arith::MulFOp::create(b, l, la, rb).getResult();
            Value sm = arith::AddFOp::create(b, l, args[2], pr).getResult();
            linalg::YieldOp::create(b, l, sm);
          });
    };
    Operation *newGu =
        buildContraction(a2d, guWL.getLoadedGlobalValue(), guFill,
                         cast<RankedTensorType>(guFill.getType()));
    if (auto qd = guOp->getAttr("laser.quant_domain")) {
      newGu->setAttr("laser.quant_domain", qd);
    }
    if (auto ln = guOp->getAttr("laser.lane")) {
      newGu->setAttr("laser.lane", ln);
    }
    if (auto ep = guOp->getAttr("laser.epoch")) {
      newGu->setAttr("laser.epoch", ep);
    }

    auto id2 = AffineMap::getMultiDimIdentityMap(2, builder.getContext());
    SmallVector<utils::IteratorType> par2(2, utils::IteratorType::parallel);
    auto bf16GuTy = RankedTensorType::get({gM, twoHPad}, bf16Ty);
    Value guBf16 =
        linalg::GenericOp::create(
            builder, loc, TypeRange{bf16GuTy}, ValueRange{newGu->getResult(0)},
            ValueRange{
                tensor::EmptyOp::create(builder, loc, bf16GuTy.getShape(),
                                        bf16Ty)
                    .getResult()},
            ArrayRef<AffineMap>{id2, id2}, par2,
            [&](OpBuilder &b, Location l, ValueRange args) {
              Value t = arith::TruncFOp::create(b, l, bf16Ty, args[0]);
              linalg::YieldOp::create(b, l, t);
            })
            .getResult(0);

    Value guPost = guBf16;
    if (gBiasGu) {
      auto bl = gBiasGu.createLoadOp(loc, builder);
      bl.setGlobalImmutable(true);
      auto bMap1D = AffineMap::get(2, 0, {builder.getAffineDimExpr(1)},
                                   builder.getContext());
      guPost = linalg::GenericOp::create(
                   builder, loc, TypeRange{bf16GuTy},
                   ValueRange{guBf16, bl.getLoadedGlobalValue()},
                   ValueRange{tensor::EmptyOp::create(
                                  builder, loc, bf16GuTy.getShape(), bf16Ty)
                                  .getResult()},
                   ArrayRef<AffineMap>{id2, bMap1D, id2}, par2,
                   [&](OpBuilder &b, Location l, ValueRange args) {
                     Value s = arith::AddFOp::create(b, l, args[0], args[1]);
                     linalg::YieldOp::create(b, l, s);
                   })
                   .getResult(0);
    }

    Value s0 = tensor::ExtractSliceOp::create(
                   builder, loc, guPost,
                   ArrayRef<OpFoldResult>{builder.getIndexAttr(0),
                                          builder.getIndexAttr(0)},
                   ArrayRef<OpFoldResult>{builder.getIndexAttr(gM),
                                          builder.getIndexAttr(HPad)},
                   ArrayRef<OpFoldResult>{builder.getIndexAttr(1),
                                          builder.getIndexAttr(1)})
                   .getResult();
    Value s1 = tensor::ExtractSliceOp::create(
                   builder, loc, guPost,
                   ArrayRef<OpFoldResult>{builder.getIndexAttr(0),
                                          builder.getIndexAttr(HPad)},
                   ArrayRef<OpFoldResult>{builder.getIndexAttr(gM),
                                          builder.getIndexAttr(HPad)},
                   ArrayRef<OpFoldResult>{builder.getIndexAttr(1),
                                          builder.getIndexAttr(1)})
                   .getResult();

    auto bf16ActTy = RankedTensorType::get({gM, HPad}, bf16Ty);
    Value actGate;
    if (isGeGlu) {
      Value empG = tensor::EmptyOp::create(builder, loc, bf16ActTy.getShape(),
                                           bf16Ty);
      actGate = linalg::GenericOp::create(
                    builder, loc, TypeRange{bf16ActTy}, ValueRange{s0},
                    ValueRange{empG}, ArrayRef<AffineMap>{id2, id2}, par2,
                    [&](OpBuilder &b, Location l, ValueRange args) {
                      Value x =
                          arith::ExtFOp::create(b, l, f32Ty, args[0]).getResult();
                      Value cHalf = arith::ConstantOp::create(
                          b, l, b.getFloatAttr(f32Ty, 0.5));
                      Value cK = arith::ConstantOp::create(
                          b, l, b.getFloatAttr(f32Ty, 0.7978845608028654));
                      Value cA = arith::ConstantOp::create(
                          b, l, b.getFloatAttr(f32Ty, 0.044715));
                      Value cOne = arith::ConstantOp::create(
                          b, l, b.getFloatAttr(f32Ty, 1.0));
                      Value x3 = arith::MulFOp::create(
                          b, l, x,
                          arith::MulFOp::create(b, l, x, x).getResult())
                          .getResult();
                      Value ax3 = arith::MulFOp::create(b, l, cA, x3).getResult();
                      Value xAx3 = arith::AddFOp::create(b, l, x, ax3).getResult();
                      Value inner = arith::MulFOp::create(b, l, cK, xAx3).getResult();
                      Value th = math::TanhOp::create(b, l, inner).getResult();
                      Value hx = arith::MulFOp::create(b, l, cHalf, x).getResult();
                      Value opth = arith::AddFOp::create(b, l, cOne, th).getResult();
                      Value y = arith::MulFOp::create(b, l, hx, opth).getResult();
                      Value yt = arith::TruncFOp::create(b, l, bf16Ty, y).getResult();
                      linalg::YieldOp::create(b, l, yt);
                    })
                    .getResult(0);
    } else {
      Value empS = tensor::EmptyOp::create(builder, loc, bf16ActTy.getShape(),
                                           bf16Ty)
                       .getResult();
      Value one = arith::ConstantOp::create(
          builder, loc, builder.getFloatAttr(bf16Ty, 1.0));
      Value sigVal = linalg::GenericOp::create(
                         builder, loc, TypeRange{bf16ActTy}, ValueRange{s0},
                         ValueRange{empS}, ArrayRef<AffineMap>{id2, id2}, par2,
                         [&](OpBuilder &b, Location l, ValueRange args) {
                           Value neg =
                               arith::NegFOp::create(b, l, args[0]).getResult();
                           Value ex = math::ExpOp::create(b, l, neg).getResult();
                           Value den =
                               arith::AddFOp::create(b, l, ex, one).getResult();
                           Value sig =
                               arith::DivFOp::create(b, l, one, den).getResult();
                           linalg::YieldOp::create(b, l, sig);
                         })
                         .getResult(0);
      Value empM = tensor::EmptyOp::create(builder, loc, bf16ActTy.getShape(),
                                           bf16Ty)
                       .getResult();
      actGate = linalg::GenericOp::create(
                    builder, loc, TypeRange{bf16ActTy}, ValueRange{sigVal, s0},
                    ValueRange{empM}, ArrayRef<AffineMap>{id2, id2, id2}, par2,
                    [&](OpBuilder &b, Location l, ValueRange args) {
                      Value p = arith::MulFOp::create(b, l, args[0], args[1]);
                      linalg::YieldOp::create(b, l, p);
                    })
                    .getResult(0);
    }

    Value actPad =
        linalg::GenericOp::create(
            builder, loc, TypeRange{bf16ActTy}, ValueRange{actGate, s1},
            ValueRange{tensor::EmptyOp::create(builder, loc,
                                               bf16ActTy.getShape(), bf16Ty)
                           .getResult()},
            ArrayRef<AffineMap>{id2, id2, id2}, par2,
            [&](OpBuilder &b, Location l, ValueRange args) {
              Value p = arith::MulFOp::create(b, l, args[0], args[1]);
              linalg::YieldOp::create(b, l, p);
            })
            .getResult(0);

    Value empDnFill = tensor::EmptyOp::create(
                          builder, loc, ArrayRef<int64_t>{gM, dN}, f32Ty)
                          .getResult();
    Value dnFill =
        linalg::FillOp::create(builder, loc, zeroF32, empDnFill).getResult(0);
    Operation *newDn =
        buildContraction(actPad, dnWL.getLoadedGlobalValue(), dnFill,
                         cast<RankedTensorType>(dnFill.getType()));
    if (auto ln = downOp->getAttr("laser.lane")) {
      newDn->setAttr("laser.lane", ln);
    }
    if (auto ep = downOp->getAttr("laser.epoch")) {
      newDn->setAttr("laser.epoch", ep);
    }

    Value repDn = newDn->getResult(0);
    auto origDnTy = cast<RankedTensorType>(downOp->getResult(0).getType());
    if (origDnTy.getRank() == 3) {
      repDn = expand2DToRank3Batch(builder, loc, repDn, dBatch);
    }
    downOp->getResult(0).replaceAllUsesWith(repDn);

    auto eraseIfUnused = [&](Operation *op) {
      if (op && !erasedOps.contains(op) && op->use_empty()) {
        erasedOps.insert(op);
        op->erase();
      }
    };
    eraseIfUnused(downOp);
    eraseIfUnused(mulOp.getOperation());
    if (ggOp) eraseIfUnused(ggOp.getOperation());
    if (mulSigOp) eraseIfUnused(mulSigOp.getOperation());
    if (sgOp) eraseIfUnused(sgOp.getOperation());
    for (Operation *ds : llvm::reverse(sliceDeadOps)) {
      eraseIfUnused(ds);
    }
    if (biasOp) eraseIfUnused(biasOp.getOperation());
    if (truncOp) eraseIfUnused(truncOp.getOperation());
    eraseIfUnused(guOp);
    paddedCount++;
  }
  return paddedCount;
}

static bool inspectGemmForFusion(Operation *mmOp, StringRef candKernelId,
                                 int32_t channelId, StringRef quantTier,
                                 int64_t mxfp8MinM, InspectedGemm &info) {
  info = InspectedGemm{};
  info.op = mmOp;
  info.candKernelId = candKernelId.str();
  info.channelId = channelId;

  if (auto mm = dyn_cast<linalg::MatmulOp>(mmOp)) {
    info.aVal = mm.getInputs()[0];
    info.bVal = mm.getInputs()[1];
    auto aTy = dyn_cast<RankedTensorType>(info.aVal.getType());
    auto bTy = dyn_cast<RankedTensorType>(info.bVal.getType());
    if (!aTy || !bTy || !aTy.hasStaticShape() || !bTy.hasStaticShape() ||
        aTy.getRank() != 2 || bTy.getRank() != 2 ||
        !aTy.getElementType().isBF16() || !bTy.getElementType().isBF16()) {
      return false;
    }
    auto maps = mm.getIndexingMapsArray();
    MLIRContext *ctx = mm.getContext();
    auto d0 = getAffineDimExpr(0, ctx);
    auto d1 = getAffineDimExpr(1, ctx);
    auto d2 = getAffineDimExpr(2, ctx);
    if (maps.size() == 3 &&
        maps[0] == AffineMap::get(3, 0, {d0, d2}, ctx) &&
        maps[2] == AffineMap::get(3, 0, {d0, d1}, ctx)) {
      if (maps[1] == AffineMap::get(3, 0, {d2, d1}, ctx)) {
        info.M = aTy.getDimSize(0);
        info.K = aTy.getDimSize(1);
        info.N = bTy.getDimSize(1);
        if (bTy.getDimSize(0) != info.K) return false;
        info.bAlreadyNK = false;
      } else if (maps[1] == AffineMap::get(3, 0, {d1, d2}, ctx)) {
        info.M = aTy.getDimSize(0);
        info.K = aTy.getDimSize(1);
        info.N = bTy.getDimSize(0);
        if (bTy.getDimSize(1) != info.K) return false;
        info.bAlreadyNK = true;
      } else {
        return false;
      }
    } else {
      return false;
    }
    info.seqLen = info.M;
  } else if (auto bmm = dyn_cast<linalg::BatchMatmulOp>(mmOp)) {
    info.aVal = bmm.getInputs()[0];
    info.bVal = bmm.getInputs()[1];
    auto aTy = dyn_cast<RankedTensorType>(info.aVal.getType());
    auto bTy = dyn_cast<RankedTensorType>(info.bVal.getType());
    if (!aTy || !bTy || !aTy.hasStaticShape() || !bTy.hasStaticShape() ||
        aTy.getRank() != 3 ||
        (bTy.getRank() != 2 &&
         (bTy.getRank() != 3 ||
          (bTy.getDimSize(0) != aTy.getDimSize(0) &&
           bTy.getDimSize(0) != 1))) ||
        !aTy.getElementType().isBF16() || !bTy.getElementType().isBF16()) {
      return false;
    }
    auto maps = bmm.getIndexingMapsArray();
    MLIRContext *ctx = bmm.getContext();
    auto d0 = getAffineDimExpr(0, ctx);
    auto d1 = getAffineDimExpr(1, ctx);
    auto d2 = getAffineDimExpr(2, ctx);
    auto d3 = getAffineDimExpr(3, ctx);
    if (maps.size() != 3 ||
        maps[0] != AffineMap::get(4, 0, {d0, d1, d3}, ctx) ||
        maps[2] != AffineMap::get(4, 0, {d0, d1, d2}, ctx)) {
      return false;
    }
    info.batch = aTy.getDimSize(0);
    info.seqLen = aTy.getDimSize(1);
    info.M = info.batch * info.seqLen;
    info.K = aTy.getDimSize(2);
    if (bTy.getRank() == 2) {
      if (maps[1] == AffineMap::get(4, 0, {d3, d2}, ctx)) {
        info.N = bTy.getDimSize(1);
        if (bTy.getDimSize(0) != info.K) return false;
        info.bAlreadyNK = false;
      } else if (maps[1] == AffineMap::get(4, 0, {d2, d3}, ctx)) {
        info.N = bTy.getDimSize(0);
        if (bTy.getDimSize(1) != info.K) return false;
        info.bAlreadyNK = true;
      } else {
        return false;
      }
    } else {
      if (maps[1] == AffineMap::get(4, 0, {d0, d3, d2}, ctx)) {
        info.N = bTy.getDimSize(2);
        if (bTy.getDimSize(1) != info.K) return false;
        info.bAlreadyNK = false;
      } else if (maps[1] == AffineMap::get(4, 0, {d0, d2, d3}, ctx)) {
        info.N = bTy.getDimSize(1);
        if (bTy.getDimSize(2) != info.K) return false;
        info.bAlreadyNK = true;
      } else {
        return false;
      }
      if (info.batch > 1 && bTy.getDimSize(0) == info.batch) {
        OpBuilder tmpBuilder(mmOp);
        int64_t bD1 = info.bAlreadyNK ? info.N : info.K;
        int64_t bD2 = info.bAlreadyNK ? info.K : info.N;
        Value unwrapped = unwrapBatchInvariantB(tmpBuilder, mmOp->getLoc(),
                                                info.bVal, info.batch, bD1, bD2);
        if (!unwrapped) return false;
        info.bVal = unwrapped;
      }
    }
    info.isRank3Out = true;
  } else if (isBatchedContractionGeneric(mmOp, &info.batch, &info.seqLen,
                                         &info.N, &info.K, &info.isRank3Out)) {
    auto gen = cast<linalg::GenericOp>(mmOp);
    info.aVal = gen.getDpsInputOperand(0)->get();
    info.bVal = gen.getDpsInputOperand(1)->get();
    info.M = info.batch * info.seqLen;
    info.bAlreadyNK = true;
  } else {
    return false;
  }

  if (info.M <= 0 || info.N <= 0 || info.K < 4 || (info.K % 4 != 0)) {
    return false;
  }

  bool trailingDimChanged = false;
  Value targetVal = mmOp->getResult(0);
  auto resTy = dyn_cast<RankedTensorType>(targetVal.getType());
  if (!resTy) return false;
  if (resTy.getElementType().isF32()) {
    Value cur = targetVal;
    while (cur.hasOneUse()) {
      Operation *u = *cur.getUsers().begin();
      if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(u)) {
        info.deadChainOps.push_back(u);
        info.preTruncShapeOps.push_back(u);
        auto uTy = cast<RankedTensorType>(u->getResult(0).getType());
        if (uTy.getDimSize(uTy.getRank() - 1) != info.N) {
          trailingDimChanged = true;
        }
        cur = u->getResult(0);
      } else {
        break;
      }
    }
    if (!cur.hasOneUse()) return false;
    auto truncGen = dyn_cast<linalg::GenericOp>(*cur.getUsers().begin());
    if (!truncGen || !isPureTruncF32ToBF16(truncGen)) return false;
    info.deadChainOps.push_back(truncGen);
    targetVal = truncGen.getResult(0);
  } else if (!resTy.getElementType().isBF16()) {
    return false;
  }
  auto targetTy = cast<RankedTensorType>(targetVal.getType());
  if (!trailingDimChanged && targetTy.getRank() != 2 &&
      targetTy.getRank() != 3 &&
      !(info.M == 1 && targetTy.getRank() == 1)) {
    return false;
  }
  if (trailingDimChanged &&
      (targetTy.getRank() < 3 || targetTy.getNumElements() != info.M * info.N)) {
    return false;
  }

  if (targetVal.hasOneUse()) {
    if (auto biasGen =
            dyn_cast<linalg::GenericOp>(*targetVal.getUsers().begin())) {
      if (!trailingDimChanged) {
        Value foundBias;
        if (is1DBiasAdd(biasGen, targetVal, info.N, foundBias) &&
            (targetTy.getRank() != 1 ||
             cast<RankedTensorType>(foundBias.getType()).getRank() == 1)) {
          auto fbTy = cast<RankedTensorType>(foundBias.getType());
          if (fbTy.getRank() > 1) {
            OpBuilder bTmp(biasGen);
            SmallVector<ReassociationIndices> reassoc(1);
            for (int64_t dIdx = 0; dIdx < fbTy.getRank(); ++dIdx) {
              reassoc[0].push_back(dIdx);
            }
            foundBias = tensor::CollapseShapeOp::create(
                            bTmp, biasGen->getLoc(),
                            RankedTensorType::get({info.N}, bTmp.getBF16Type()),
                            foundBias, reassoc)
                            .getResult();
          }
          info.biasVal = foundBias;
          info.deadChainOps.push_back(biasGen);
          targetVal = biasGen.getResult(0);
        }
      } else if (biasGen.getNumDpsInputs() == 2 &&
                 biasGen.getNumReductionLoops() == 0) {
        Value in0 = biasGen.getDpsInputOperand(0)->get();
        Value in1 = biasGen.getDpsInputOperand(1)->get();
        Value bCand = (in0 == targetVal) ? in1 : (in1 == targetVal ? in0 : Value{});
        bool onlyAdd = bCand && llvm::all_of(biasGen.getRegion().front(), [](Operation &op) {
          return isa<arith::AddFOp, linalg::YieldOp>(op);
        });
        auto bTy = bCand ? dyn_cast<RankedTensorType>(bCand.getType())
                         : RankedTensorType{};
        if (onlyAdd && bTy && bTy.getElementType().isBF16() &&
            bTy.getRank() >= 1 && bTy.getRank() < targetTy.getRank() &&
            bTy.getNumElements() == info.N &&
            targetTy.getShape().take_back(bTy.getRank()) == bTy.getShape()) {
          if (bTy.getRank() == 1) {
            info.biasVal = bCand;
          } else {
            OpBuilder bTmp(biasGen);
            SmallVector<ReassociationIndices> reassoc(1);
            for (int64_t dIdx = 0; dIdx < bTy.getRank(); ++dIdx) {
              reassoc[0].push_back(dIdx);
            }
            info.biasVal = tensor::CollapseShapeOp::create(
                               bTmp, biasGen->getLoc(),
                               RankedTensorType::get({info.N}, bTmp.getBF16Type()),
                               bCand, reassoc)
                               .getResult();
          }
          info.deadChainOps.push_back(biasGen);
          targetVal = biasGen.getResult(0);
        }
      }
    }
  }
  info.targetVal = targetVal;
  if (trailingDimChanged) {
    info.hasPointwiseEpi = false;
  } else {
  Operation *sigOp = nullptr, *mulOp = nullptr, *geluOp = nullptr;
  if (matchSiluAfter(targetVal, sigOp, mulOp)) {
    if (feedsSwiGluAfterSilu(mulOp->getResult(0))) {
      info.sigOp = sigOp;
      info.siluOp = mulOp;
      info.swiGluMulOp = *mulOp->getResult(0).getUsers().begin();
      auto mg = cast<linalg::GenericOp>(info.swiGluMulOp);
      Value a, b;
      isBinaryElementwiseMul(mg, a, b);
      info.swiGluOtherOperand = (a == mulOp->getResult(0)) ? b : a;
    } else {
      info.hasPointwiseEpi = true;
    }
  } else if (matchGeluAfter(targetVal, geluOp)) {
    if (feedsSwiGluAfterSilu(geluOp->getResult(0))) {
      info.isGeGlu = true;
      info.geGluOp = geluOp;
      info.swiGluMulOp = *geluOp->getResult(0).getUsers().begin();
      auto mg = cast<linalg::GenericOp>(info.swiGluMulOp);
      Value a, b;
      isBinaryElementwiseMul(mg, a, b);
      info.swiGluOtherOperand = (a == geluOp->getResult(0)) ? b : a;
    } else {
      info.hasPointwiseEpi = true;
    }
  }
  }

  auto domain = mmOp->getAttrOfType<VLA::QuantDomainAttr>("laser.quant_domain");
  info.resolvedFmt = domain && quantTier != "bf16" ? domain.getElemFmt() : ElemFmt::BF16;
  info.weightOnly = mmOp->hasAttr("laser.weight_only");
  (void)mxfp8MinM;
  return true;
}

static void fuseSiblingGateUpAndQkvGemms(
    mlir::ModuleOp moduleOp,
    SmallVectorImpl<std::tuple<Operation *, std::string, int32_t>> &pending,
    StringRef quantTier, bool enablePdl, int64_t mxfp8MinM,
    WeightHoister &hoister, QuantizedActivationCache &actCache,
    int64_t &cmdCounter, int64_t &pathBCount) {
  std::vector<InspectedGemm> infos(pending.size());
  SmallVector<bool> valid(pending.size(), false);
  SmallVector<bool> consumed(pending.size(), false);
  for (size_t i = 0; i < pending.size(); ++i) {
    auto &[op, kId, ch] = pending[i];
    if (!op || op->getParentOfType<IREE::Util::InitializerOp>()) continue;
    valid[i] =
        inspectGemmForFusion(op, kId, ch, quantTier, mxfp8MinM, infos[i]);
  }

  // 1. Fuse Gate + Up -> single GEMM [M, 2*N] + laser_fused_silu_mul_quant_sm120
  for (size_t i = 0; i < infos.size(); ++i) {
    if (!valid[i] || consumed[i] || !infos[i].swiGluMulOp) continue;
    InspectedGemm &gate = infos[i];
    if (gate.hasPointwiseEpi) continue;
    auto gateTargetTy = cast<RankedTensorType>(gate.targetVal.getType());

    // Find partner Up GEMM in the same block feeding swiGluOtherOperand.
    size_t jMatch = infos.size();
    for (size_t j = 0; j < infos.size(); ++j) {
      if (j == i || !valid[j] || consumed[j]) continue;
      if (infos[j].targetVal == gate.swiGluOtherOperand &&
          infos[j].targetVal.hasOneUse() &&
          infos[j].op->getBlock() == gate.op->getBlock() &&
          infos[j].M == gate.M && infos[j].K == gate.K &&
          infos[j].N == gate.N && !infos[j].hasPointwiseEpi &&
          infos[j].resolvedFmt == gate.resolvedFmt &&
          infos[j].weightOnly == gate.weightOnly &&
          static_cast<bool>(infos[j].biasVal) ==
              static_cast<bool>(gate.biasVal) &&
          canonicalizeActivationKey(infos[j].aVal, infos[j].M, infos[j].K) ==
              canonicalizeActivationKey(gate.aVal, gate.M, gate.K)) {
        jMatch = j;
        break;
      }
    }
    if (jMatch == infos.size()) continue;
    InspectedGemm &up = infos[jMatch];

    Operation *topFuncOp = gate.op;
    while (topFuncOp && topFuncOp->getParentOp() != moduleOp.getOperation()) {
      topFuncOp = topFuncOp->getParentOp();
    }

    auto resolveHoistB = [&](const InspectedGemm &g) -> Value {
      if (isa<linalg::BatchMatmulOp>(g.op) && g.bAlreadyNK) {
        OpBuilder tb(g.op);
        return collapseRank3BatchTo2D(tb, g.op->getLoc(), g.bVal);
      }
      return g.bVal;
    };
    Value bGate = resolveHoistB(gate);
    Value bUp = resolveHoistB(up);

    WeightCacheMode wMode = WeightCacheMode::BF16_NK;
    if (gate.resolvedFmt == ElemFmt::NVFP4) wMode = WeightCacheMode::NVFP4_NK;
    else if (gate.resolvedFmt == ElemFmt::MXFP8) wMode = WeightCacheMode::MXFP8_NK;
    else if (gate.resolvedFmt == ElemFmt::INT8) wMode = WeightCacheMode::INT8_B32;

    Operation *anchorOp = gate.swiGluMulOp;
    OpBuilder builder(anchorOp);
    Location loc = anchorOp->getLoc();

    SmallVector<Value> bVals{bGate, bUp};
    SmallVector<bool> bNKs{gate.bAlreadyNK, up.bAlreadyNK};
    SmallVector<int64_t> nSizes{gate.N, up.N};
    SmallVector<Value> biasVals;
    if (gate.biasVal) {
      biasVals.push_back(gate.biasVal);
      biasVals.push_back(up.biasVal);
    }
    int64_t totalN = gate.N + up.N;
    Value wCat, sfCat, biasCat;
    if (!hoister.getOrHoistConcatWeights(
            topFuncOp, builder, loc, bVals, bNKs, nSizes, gate.K, wMode,
            gate.channelId, enablePdl, wCat, sfCat, biasVals,
            gate.biasVal ? &biasCat : nullptr)) {
      continue;
    }

    // Ensure `a2d` dominates `anchorOp` (it came from `gate` in same block).
    Value a2d = collapseRank3BatchTo2D(builder, loc, gate.aVal);
    auto packedTy =
        RankedTensorType::get({gate.M, totalN}, builder.getBF16Type());
    Value packedOut;
    auto choice = chooseProjection(hoister.cost, gate.M, totalN, gate.K,
                                   gate.resolvedFmt, "", enablePdl, /*allowPacking=*/false,
                                   gate.weightOnly, !!biasCat);
    if (wMode == WeightCacheMode::NVFP4_NK) {
      bool mxfp8In = choice.needs_act_quant;
      std::string kName = choice.provenance.kernel_id;
      std::string gemmSpec = kName + "|M=" +
                             std::to_string(gate.M) + ",N=" +
                             std::to_string(totalN) + ",K=" +
                             std::to_string(gate.K) +
                             ",prec=nvfp4,sf=swizzled_128x4";
      SmallVector<Value> gemmIns;
      if (mxfp8In) {
        gemmSpec += ",mxfp8_in=1";
        auto [aQ, sfa] = actCache.getOrEmit(
            moduleOp, anchorOp, builder, loc, a2d, gate.M, gate.K, 2,
            gate.channelId, enablePdl, cmdCounter);
        gemmIns = {aQ, wCat, sfa, sfCat};
      } else {
        gemmSpec += ",mxfp8_in=0";
        gemmIns = {a2d, wCat, sfCat};
      }
      if (biasCat) {
        gemmSpec += ",has_bias=1";
        gemmIns.push_back(biasCat);
      }
      packedOut = emitFlowCmdCall(moduleOp, anchorOp, builder, loc, gemmSpec,
                                  gate.channelId, enablePdl, gemmIns,
                                  TypeRange{packedTy}, cmdCounter)
                      .getResult(0);
    } else if (wMode == WeightCacheMode::MXFP8_NK) {
      bool mxfp8In = choice.needs_act_quant;
      std::string kName = choice.provenance.kernel_id;
      std::string gemmSpec = kName + "|M=" +
                             std::to_string(gate.M) + ",N=" +
                             std::to_string(totalN) + ",K=" +
                             std::to_string(gate.K) +
                             ",prec=mxfp8,sf=swizzled_128x4,mxfp8_in=" +
                             std::string(mxfp8In ? "1" : "0");
      SmallVector<Value> gemmIns;
      if (mxfp8In) {
        auto [aQ, sfa] = actCache.getOrEmit(
            moduleOp, anchorOp, builder, loc, a2d, gate.M, gate.K, 1,
            gate.channelId, enablePdl, cmdCounter);
        gemmIns = {aQ, wCat, sfa, sfCat};
      } else {
        gemmIns = {a2d, wCat, sfCat};
      }
      if (biasCat) {
        gemmSpec += ",has_bias=1";
        gemmIns.push_back(biasCat);
      }
      packedOut = emitFlowCmdCall(moduleOp, anchorOp, builder, loc, gemmSpec,
                                  gate.channelId, enablePdl, gemmIns,
                                  TypeRange{packedTy}, cmdCounter)
                      .getResult(0);
    } else if (wMode == WeightCacheMode::INT8_B32) {
      std::string gemmSpec =
          "laser_curated_w8a16_skinny_sm120|M=" + std::to_string(gate.M) +
          ",N=" + std::to_string(totalN) + ",K=" + std::to_string(gate.K) +
          ",prec=int8,block_size=32,sf=linear,mxfp8_in=0";
      SmallVector<Value> gemmIns{a2d, wCat, sfCat};
      if (biasCat) {
        gemmSpec += ",has_bias=1";
        gemmIns.push_back(biasCat);
      }
      packedOut = emitFlowCmdCall(moduleOp, anchorOp, builder, loc, gemmSpec,
                                  gate.channelId, enablePdl, gemmIns,
                                  TypeRange{packedTy}, cmdCounter)
                      .getResult(0);
    } else {
      std::string kId = choice.provenance.kernel_id;
      std::string gemmSpec = kId + "|M=" + std::to_string(gate.M) + ",N=" +
                             std::to_string(totalN) + ",K=" +
                             std::to_string(gate.K) + ",prec=bf16";
      SmallVector<Value> gemmIns{a2d, wCat};
      if (biasCat) {
        gemmSpec += ",has_bias=1";
        gemmIns.push_back(biasCat);
      }
      packedOut = emitFlowCmdCall(moduleOp, anchorOp, builder, loc, gemmSpec,
                                  gate.channelId, enablePdl, gemmIns,
                                  TypeRange{packedTy}, cmdCounter)
                      .getResult(0);
    }

    auto out2DTy =
        RankedTensorType::get({gate.M, gate.N}, builder.getBF16Type());
    std::string actSpec =
        gate.isGeGlu
            ? ("laser_fused_act_quant_sm120|M=" + std::to_string(gate.M) +
               ",N=" + std::to_string(gate.N) +
               ",act_kind=2,is_geglu=1,precision=bf16,"
               "sf_layout=swizzled_128x4,global_scale=1.0,quant_out=0")
            : ("laser_fused_silu_mul_quant_sm120|M=" + std::to_string(gate.M) +
               ",N=" + std::to_string(gate.N) +
               ",precision=bf16,sf_layout=swizzled_128x4,global_scale=1.0,"
               "quant_out=0");
    Value fusedAct =
        emitFlowCmdCall(moduleOp, anchorOp, builder, loc, actSpec,
                        gate.channelId, enablePdl, ValueRange{packedOut},
                        TypeRange{out2DTy}, cmdCounter)
            .getResult(0);

    Value replacement = fusedAct;
    auto mulResTy =
        cast<RankedTensorType>(gate.swiGluMulOp->getResult(0).getType());
    if (mulResTy.getRank() == 3) {
      replacement = expand2DToRank3Batch(builder, loc, fusedAct,
                                         mulResTy.getDimSize(0));
    }
    (void)gateTargetTy;
    gate.swiGluMulOp->getResult(0).replaceAllUsesWith(replacement);
    Value oldSwiGluRes = gate.swiGluMulOp->getResult(0);
    for (size_t k = 0; k < infos.size(); ++k) {
      if (!consumed[k] && valid[k] && infos[k].aVal == oldSwiGluRes) {
        infos[k].aVal = replacement;
      }
    }
    gate.swiGluMulOp->erase();
    if (gate.geGluOp && gate.geGluOp->use_empty()) gate.geGluOp->erase();
    if (gate.siluOp && gate.siluOp->use_empty()) gate.siluOp->erase();
    if (gate.sigOp && gate.sigOp->use_empty()) gate.sigOp->erase();
    for (Operation *d : llvm::reverse(gate.deadChainOps)) {
      if (d->use_empty()) d->erase();
    }
    if (gate.op->use_empty()) gate.op->erase();
    for (Operation *d : llvm::reverse(up.deadChainOps)) {
      if (d->use_empty()) d->erase();
    }
    if (up.op->use_empty()) up.op->erase();

    consumed[i] = true;
    consumed[jMatch] = true;
    pathBCount += 2;
  }

  // Helper: checks if a GEMM output directly feeds Attention/RoPE/QK-Norm so
  // large-M Q/K/V siblings can also fuse into packed QKV with zero slice copy.
  auto feedsRopeOrAttention = [](Value v) -> bool {
    SmallVector<Value> wl{v};
    DenseSet<Value> visited;
    for (int step = 0; step < 24 && !wl.empty(); ++step) {
      SmallVector<Value> next;
      for (Value cur : wl) {
        if (!visited.insert(cur).second) continue;
        for (Operation *u : cur.getUsers()) {
          if (isa<linalg::TransposeOp, IREE::LinalgExt::AttentionOp>(u)) {
            return true;
          }
          if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp,
                  tensor::ExtractSliceOp, tensor::InsertSliceOp,
                  tensor::ConcatOp, linalg::GenericOp>(u) &&
              u->getNumResults() == 1) {
            next.push_back(u->getResult(0));
          }
        }
      }
      wl = std::move(next);
    }
    return false;
  };

  auto findDownstreamAttn = [](Value v) -> IREE::LinalgExt::AttentionOp {
    SmallVector<Value> wl{v};
    llvm::DenseSet<Value> vis;
    for (int hop = 0; hop < 14 && !wl.empty(); ++hop) {
      SmallVector<Value> next;
      for (Value cur : wl) {
        if (!vis.insert(cur).second) continue;
        for (Operation *u : cur.getUsers()) {
          if (auto attn = dyn_cast<IREE::LinalgExt::AttentionOp>(u)) {
            return attn;
          }
          if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp,
                  tensor::ExtractSliceOp, tensor::InsertSliceOp,
                  tensor::ConcatOp, linalg::TransposeOp, linalg::GenericOp>(
                  u) &&
              u->getNumResults() == 1) {
            next.push_back(u->getResult(0));
          }
        }
      }
      wl = std::move(next);
    }
    return nullptr;
  };

  // 2. Fuse sibling Q/K/V (both symmetric and asymmetric GQA [Nq, Nkv, Nkv])
  //    for M <= 64, or M > 64 when feeding RoPE/Attention (or narrow BF16
  //    shared-input gate siblings such as linear-recurrence a/b projections).
  for (size_t i = 0; i < infos.size(); ++i) {
    if (!valid[i] || consumed[i] || infos[i].hasPointwiseEpi ||
        infos[i].swiGluMulOp) {
      continue;
    }
    bool smallM = (infos[i].M <= 64);
    bool isNarrowSharedBf16 =
        (!smallM && infos[i].N <= 64 && !infos[i].biasVal &&
         infos[i].resolvedFmt == ElemFmt::BF16);
    if (!smallM && !feedsRopeOrAttention(infos[i].targetVal) &&
        !isNarrowSharedBf16) {
      continue;
    }
    IREE::LinalgExt::AttentionOp symAttn0 =
        (!smallM && !isNarrowSharedBf16)
            ? findDownstreamAttn(infos[i].targetVal)
            : nullptr;
    if (!smallM && !isNarrowSharedBf16 && !symAttn0) {
      continue;
    }
    SmallVector<size_t, 3> grp{i};
    Value keyA = canonicalizeActivationKey(infos[i].aVal, infos[i].M, infos[i].K);
    for (size_t j = i + 1; j < infos.size() && grp.size() < 3; ++j) {
      if (!valid[j] || consumed[j] || infos[j].M != infos[i].M ||
          infos[j].hasPointwiseEpi || infos[j].swiGluMulOp) {
        continue;
      }
      bool jNarrow = (!smallM && infos[j].N <= 64 && !infos[j].biasVal &&
                      infos[j].resolvedFmt == ElemFmt::BF16);
      if (!smallM && !feedsRopeOrAttention(infos[j].targetVal) &&
          !(isNarrowSharedBf16 && jNarrow)) {
        continue;
      }
      if (!smallM && !isNarrowSharedBf16 &&
          findDownstreamAttn(infos[j].targetVal) != symAttn0) {
        continue;
      }
      if (infos[j].op->getBlock() == infos[i].op->getBlock() &&
          infos[j].K == infos[i].K &&
          infos[j].resolvedFmt == infos[i].resolvedFmt &&
          infos[j].weightOnly == infos[i].weightOnly &&
          static_cast<bool>(infos[j].biasVal) ==
              static_cast<bool>(infos[i].biasVal) &&
          canonicalizeActivationKey(infos[j].aVal, infos[j].M, infos[j].K) ==
              keyA) {
        grp.push_back(j);
      }
    }
    // GQA asymmetric-format Q/K/V fallback (e.g. Nq >= K got NVFP4 while
    // Nkv < K got MXFP8): preserve the more accurate common format.
    ElemFmt packedFmt = infos[i].resolvedFmt;
    if (grp.size() != 3 && infos[i].resolvedFmt != ElemFmt::BF16 &&
        infos[i].resolvedFmt != ElemFmt::INT8 &&
        feedsRopeOrAttention(infos[i].targetVal)) {
      SmallVector<size_t, 3> gqaGrp{i};
      auto attn0 = findDownstreamAttn(infos[i].targetVal);
      for (size_t j = i + 1; j < infos.size() && gqaGrp.size() < 3; ++j) {
        if (!valid[j] || consumed[j] || infos[j].M != infos[i].M ||
            infos[j].hasPointwiseEpi || infos[j].swiGluMulOp ||
            infos[j].resolvedFmt == ElemFmt::BF16) {
          continue;
        }
        if (infos[j].op->getBlock() == infos[i].op->getBlock() &&
            infos[j].K == infos[i].K &&
            static_cast<bool>(infos[j].biasVal) ==
                static_cast<bool>(infos[i].biasVal) &&
            canonicalizeActivationKey(infos[j].aVal, infos[j].M, infos[j].K) ==
                keyA &&
            feedsRopeOrAttention(infos[j].targetVal)) {
          auto attnJ = findDownstreamAttn(infos[j].targetVal);
          if (attn0 && attnJ == attn0) {
            gqaGrp.push_back(j);
          }
        }
      }
      if (gqaGrp.size() == 3) {
        grp = std::move(gqaGrp);
        // A mixed set may be widened to the common higher precision only.
        // Do not reduce the precision of a K/V projection to match Q.
        packedFmt = ElemFmt::MXFP8;
      }
    }
    if (grp.size() < 2) continue;
    if (!smallM && grp.size() == 2 &&
        !(infos[grp[0]].N == infos[grp[1]].N && isNarrowSharedBf16)) {
      continue;
    }

    // Insert at the FIRST sibling in block order so packed output & slices
    // strictly dominate every consumer of all grouped siblings.
    size_t anchorIdx = grp.front();
    Operation *anchorOp = infos[anchorIdx].op;
    for (size_t idx : grp) {
      if (infos[idx].op->isBeforeInBlock(anchorOp)) {
        anchorIdx = idx;
        anchorOp = infos[idx].op;
      }
    }
    Operation *topFuncOp = anchorOp;
    while (topFuncOp && topFuncOp->getParentOp() != moduleOp.getOperation()) {
      topFuncOp = topFuncOp->getParentOp();
    }
    WeightCacheMode wMode = WeightCacheMode::BF16_NK;
    if (packedFmt == ElemFmt::NVFP4)
      wMode = WeightCacheMode::NVFP4_NK;
    else if (packedFmt == ElemFmt::MXFP8)
      wMode = WeightCacheMode::MXFP8_NK;
    else if (packedFmt == ElemFmt::INT8)
      wMode = WeightCacheMode::INT8_B32;

    SmallVector<Value> bVals, biasVals;
    SmallVector<bool> bNKs;
    SmallVector<int64_t> nSizes;
    int64_t totalN = 0;
    for (size_t idx : grp) {
      Value b = infos[idx].bVal;
      if (isa<linalg::BatchMatmulOp>(infos[idx].op) && infos[idx].bAlreadyNK) {
        OpBuilder tb(infos[idx].op);
        b = collapseRank3BatchTo2D(tb, infos[idx].op->getLoc(), b);
      }
      bVals.push_back(b);
      bNKs.push_back(infos[idx].bAlreadyNK);
      nSizes.push_back(infos[idx].N);
      totalN += infos[idx].N;
      if (infos[idx].biasVal) biasVals.push_back(infos[idx].biasVal);
    }

    OpBuilder builder(anchorOp);
    Location loc = anchorOp->getLoc();
    Value wCat, sfCat, biasCat;
    if (!hoister.getOrHoistConcatWeights(
            topFuncOp, builder, loc, bVals, bNKs, nSizes, infos[i].K, wMode,
            infos[i].channelId, enablePdl, wCat, sfCat, biasVals,
            infos[i].biasVal ? &biasCat : nullptr)) {
      continue;
    }

    int64_t M = infos[i].M;
    Value a2d = collapseRank3BatchTo2D(builder, loc, infos[anchorIdx].aVal);
    auto packedTy = RankedTensorType::get({M, totalN}, builder.getBF16Type());
    Value packedOut;
    auto choice = chooseProjection(hoister.cost, infos[i].M, totalN, infos[i].K,
                                   packedFmt, "", enablePdl, /*allowPacking=*/false,
                                   infos[i].weightOnly, !!biasCat);
    if (wMode == WeightCacheMode::NVFP4_NK) {
      bool mxfp8In = choice.needs_act_quant;
      std::string kName = choice.provenance.kernel_id;
      std::string gemmSpec = kName + "|M=" +
                             std::to_string(M) + ",N=" +
                             std::to_string(totalN) + ",K=" +
                             std::to_string(infos[i].K) +
                             ",prec=nvfp4,sf=swizzled_128x4";
      SmallVector<Value> gemmIns;
      if (mxfp8In) {
        gemmSpec += ",mxfp8_in=1";
        auto [aQ, sfa] = actCache.getOrEmit(
            moduleOp, anchorOp, builder, loc, a2d, M, infos[i].K, 2,
            infos[i].channelId, enablePdl, cmdCounter);
        gemmIns = {aQ, wCat, sfa, sfCat};
      } else {
        gemmSpec += ",mxfp8_in=0";
        gemmIns = {a2d, wCat, sfCat};
      }
      if (biasCat) {
        gemmSpec += ",has_bias=1";
        gemmIns.push_back(biasCat);
      }
      packedOut = emitFlowCmdCall(moduleOp, anchorOp, builder, loc, gemmSpec,
                                  infos[i].channelId, enablePdl, gemmIns,
                                  TypeRange{packedTy}, cmdCounter)
                      .getResult(0);
    } else if (wMode == WeightCacheMode::MXFP8_NK) {
      bool mxfp8In = choice.needs_act_quant;
      std::string kName = choice.provenance.kernel_id;
      std::string gemmSpec = kName + "|M=" +
                             std::to_string(M) + ",N=" +
                             std::to_string(totalN) + ",K=" +
                             std::to_string(infos[i].K) +
                             ",prec=mxfp8,sf=swizzled_128x4,mxfp8_in=" +
                             std::string(mxfp8In ? "1" : "0");
      SmallVector<Value> gemmIns;
      if (mxfp8In) {
        auto [aQ, sfa] = actCache.getOrEmit(
            moduleOp, anchorOp, builder, loc, a2d, M, infos[i].K, 1,
            infos[i].channelId, enablePdl, cmdCounter);
        gemmIns = {aQ, wCat, sfa, sfCat};
      } else {
        gemmIns = {a2d, wCat, sfCat};
      }
      if (biasCat) {
        gemmSpec += ",has_bias=1";
        gemmIns.push_back(biasCat);
      }
      packedOut = emitFlowCmdCall(moduleOp, anchorOp, builder, loc, gemmSpec,
                                  infos[i].channelId, enablePdl, gemmIns,
                                  TypeRange{packedTy}, cmdCounter)
                      .getResult(0);
    } else if (wMode == WeightCacheMode::INT8_B32) {
      std::string gemmSpec =
          "laser_curated_w8a16_skinny_sm120|M=" + std::to_string(M) +
          ",N=" + std::to_string(totalN) + ",K=" + std::to_string(infos[i].K) +
          ",prec=int8,block_size=32,sf=linear,mxfp8_in=0";
      SmallVector<Value> gemmIns{a2d, wCat, sfCat};
      if (biasCat) {
        gemmSpec += ",has_bias=1";
        gemmIns.push_back(biasCat);
      }
      packedOut = emitFlowCmdCall(moduleOp, anchorOp, builder, loc, gemmSpec,
                                  infos[i].channelId, enablePdl, gemmIns,
                                  TypeRange{packedTy}, cmdCounter)
                      .getResult(0);
    } else {
      std::string kId = choice.provenance.kernel_id;
      std::string gemmSpec = kId + "|M=" + std::to_string(M) + ",N=" +
                             std::to_string(totalN) + ",K=" +
                             std::to_string(infos[i].K) + ",prec=bf16";
      SmallVector<Value> gemmIns{a2d, wCat};
      if (biasCat) {
        gemmSpec += ",has_bias=1";
        gemmIns.push_back(biasCat);
      }
      packedOut = emitFlowCmdCall(moduleOp, anchorOp, builder, loc, gemmSpec,
                                  infos[i].channelId, enablePdl, gemmIns,
                                  TypeRange{packedTy}, cmdCounter)
                      .getResult(0);
    }

    int64_t colOff = 0;
    for (size_t idx : grp) {
      InspectedGemm &g = infos[idx];
      SmallVector<OpFoldResult> offs{builder.getIndexAttr(0),
                                     builder.getIndexAttr(colOff)};
      SmallVector<OpFoldResult> sizes{builder.getIndexAttr(M),
                                      builder.getIndexAttr(g.N)};
      SmallVector<OpFoldResult> strides{builder.getIndexAttr(1),
                                        builder.getIndexAttr(1)};
      auto sliceTy = RankedTensorType::get({M, g.N}, builder.getBF16Type());
      Value sl = tensor::ExtractSliceOp::create(builder, loc, sliceTy,
                                                packedOut, offs, sizes, strides)
                     .getResult();
      auto tgtTy = cast<RankedTensorType>(g.targetVal.getType());
      Value rep = sl;
      if (!g.preTruncShapeOps.empty()) {
        size_t startIdx = 0;
        if (g.isRank3Out) {
          if (auto firstCol =
                  dyn_cast<tensor::CollapseShapeOp>(g.preTruncShapeOps.front())) {
            auto fcTy = cast<RankedTensorType>(firstCol.getResult().getType());
            if (fcTy.getRank() == 2 && fcTy.getDimSize(0) == M &&
                fcTy.getDimSize(1) == g.N) {
              startIdx = 1;
            }
          }
          if (startIdx == 0) {
            rep = expand2DToRank3Batch(builder, loc, sl, g.batch);
          }
        }
        for (size_t sIdx = startIdx; sIdx < g.preTruncShapeOps.size(); ++sIdx) {
          Operation *shapeOp = g.preTruncShapeOps[sIdx];
          if (auto col = dyn_cast<tensor::CollapseShapeOp>(shapeOp)) {
            auto colTy = cast<RankedTensorType>(col.getResult().getType());
            auto bf16Ty =
                RankedTensorType::get(colTy.getShape(), builder.getBF16Type());
            rep = tensor::CollapseShapeOp::create(
                      builder, loc, bf16Ty, rep, col.getReassociationIndices())
                      .getResult();
          } else if (auto expOp = dyn_cast<tensor::ExpandShapeOp>(shapeOp)) {
            auto expTy = cast<RankedTensorType>(expOp.getResult().getType());
            auto bf16Ty =
                RankedTensorType::get(expTy.getShape(), builder.getBF16Type());
            rep = tensor::ExpandShapeOp::create(
                      builder, loc, bf16Ty, rep, expOp.getReassociationIndices())
                      .getResult();
          }
        }
      } else if (tgtTy.getRank() == 3) {
        rep = expand2DToRank3Batch(builder, loc, sl, tgtTy.getDimSize(0));
      }
      g.targetVal.replaceAllUsesWith(rep);
      for (size_t k = 0; k < infos.size(); ++k) {
        if (!consumed[k] && valid[k] && infos[k].aVal == g.targetVal) {
          infos[k].aVal = rep;
        }
      }
      colOff += g.N;
      consumed[idx] = true;
    }
    // Erase original ops only after `builder` is done inserting at `anchorOp`.
    for (size_t idx : grp) {
      InspectedGemm &g = infos[idx];
      for (Operation *d : llvm::reverse(g.deadChainOps)) {
        if (d->use_empty()) d->erase();
      }
      if (g.op->use_empty()) g.op->erase();
    }
    pathBCount += grp.size();
  }

  // Filter out consumed GEMMs from `pending`.
  SmallVector<std::tuple<Operation *, std::string, int32_t>> remaining;
  for (size_t i = 0; i < pending.size(); ++i) {
    if (!consumed[i]) remaining.push_back(pending[i]);
  }
  pending = std::move(remaining);
}

// Shared helper: matches RoPE arithmetic on (lo, hi) slices with either
// insert_slice or tensor.concat dim(3).
struct RopePairMatch {
  Value cosVal, sinVal;
  Value finalVal;
  SmallVector<Operation *> deadOps;
};

static bool matchRopePairOps(Value lo, Value hi, RopePairMatch &rm) {
  SmallVector<linalg::GenericOp> muls;
  for (Operation *u : lo.getUsers()) {
    if (auto g = dyn_cast<linalg::GenericOp>(u)) muls.push_back(g);
  }
  if (muls.size() != 2) return false;
  linalg::GenericOp mLoCos, mLoSin;
  for (auto g : muls) {
    if (g.getNumDpsInputs() != 2 || !g.getResult(0).hasOneUse()) return false;
    bool isMul = llvm::all_of(g.getRegion().front(), [](Operation &o) {
      return isa<arith::MulFOp, linalg::YieldOp>(o);
    });
    if (!isMul) return false;
    Operation *next = *g.getResult(0).getUsers().begin();
    auto ng = dyn_cast<linalg::GenericOp>(next);
    if (!ng || ng.getNumDpsInputs() != 2) return false;
    bool hasSub = llvm::any_of(
        ng.getRegion().front(), [](Operation &o) { return isa<arith::SubFOp>(o); });
    bool hasAdd = llvm::any_of(
        ng.getRegion().front(), [](Operation &o) { return isa<arith::AddFOp>(o); });
    if (hasSub) mLoCos = g;
    else if (hasAdd) mLoSin = g;
  }
  if (!mLoCos || !mLoSin) return false;
  Value cosVal = (mLoCos.getDpsInputOperand(0)->get() == lo)
                     ? mLoCos.getDpsInputOperand(1)->get()
                     : mLoCos.getDpsInputOperand(0)->get();
  Value sinVal = (mLoSin.getDpsInputOperand(0)->get() == lo)
                     ? mLoSin.getDpsInputOperand(1)->get()
                     : mLoSin.getDpsInputOperand(0)->get();
  auto subGen = cast<linalg::GenericOp>(*mLoCos.getResult(0).getUsers().begin());
  auto addGen = cast<linalg::GenericOp>(*mLoSin.getResult(0).getUsers().begin());
  Value subOther = (subGen.getDpsInputOperand(0)->get() == mLoCos.getResult(0))
                       ? subGen.getDpsInputOperand(1)->get()
                       : subGen.getDpsInputOperand(0)->get();
  Value addOther = (addGen.getDpsInputOperand(0)->get() == mLoSin.getResult(0))
                       ? addGen.getDpsInputOperand(1)->get()
                       : addGen.getDpsInputOperand(0)->get();
  auto mHiSin = dyn_cast_or_null<linalg::GenericOp>(subOther.getDefiningOp());
  auto mHiCos = dyn_cast_or_null<linalg::GenericOp>(addOther.getDefiningOp());
  if (!mHiSin || !mHiCos) return false;
  auto usesHiAnd = [](linalg::GenericOp g, Value a, Value b) {
    if (g.getNumDpsInputs() != 2) return false;
    Value i0 = g.getDpsInputOperand(0)->get();
    Value i1 = g.getDpsInputOperand(1)->get();
    return (i0 == a && i1 == b) || (i1 == a && i0 == b);
  };
  if (!usesHiAnd(mHiSin, hi, sinVal) || !usesHiAnd(mHiCos, hi, cosVal)) {
    return false;
  }
  if (!subGen.getResult(0).hasOneUse() || !addGen.getResult(0).hasOneUse()) {
    return false;
  }
  rm.cosVal = cosVal;
  rm.sinVal = sinVal;
  rm.deadOps = {mLoCos, mHiSin, subGen, mHiCos, mLoSin, addGen};

  Operation *u0 = *subGen.getResult(0).getUsers().begin();
  Operation *u1 = *addGen.getResult(0).getUsers().begin();
  auto peelShape = [&](Operation *&u) {
    for (int hop = 0; hop < 2; ++hop) {
      if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(u) &&
          u->getResult(0).hasOneUse()) {
        rm.deadOps.push_back(u);
        u = *u->getResult(0).getUsers().begin();
      } else {
        break;
      }
    }
  };
  peelShape(u0);
  peelShape(u1);
  if (u0 == u1) {
    if (auto cat = dyn_cast<tensor::ConcatOp>(u0)) {
      if (cat.getInputs().size() == 2 || cat.getInputs().size() == 3) {
        rm.finalVal = cat.getResult();
        rm.deadOps.push_back(cat);
        return true;
      }
    }
    return false;
  }
  auto ins0 = dyn_cast<tensor::InsertSliceOp>(u0);
  auto ins1 = dyn_cast<tensor::InsertSliceOp>(u1);
  if (ins0 && ins1 && ins0.getResult() == ins1.getDest()) {
    rm.finalVal = ins1.getResult();
    rm.deadOps.push_back(ins0);
    rm.deadOps.push_back(ins1);
    return true;
  }
  auto matchPadThenInsert = [&](Operation *pOp, Operation *iOp) -> bool {
    auto pad = dyn_cast<tensor::PadOp>(pOp);
    auto ins = dyn_cast<tensor::InsertSliceOp>(iOp);
    if (!pad || !ins || pad.getResult() != ins.getDest()) return false;
    auto low = pad.getStaticLow();
    auto high = pad.getStaticHigh();
    if (low.empty() || high.size() != low.size()) return false;
    for (size_t k = 0; k + 1 < low.size(); ++k) {
      if (low[k] != 0 || high[k] != 0) return false;
    }
    if (low.back() != 0 || high.back() <= 0) return false;
    rm.finalVal = ins.getResult();
    rm.deadOps.push_back(pad);
    rm.deadOps.push_back(ins);
    return true;
  };
  if (matchPadThenInsert(u0, u1) || matchPadThenInsert(u1, u0)) {
    return true;
  }
  return false;
}

static bool normalizeCosSinForRope(OpBuilder &builder, Location loc,
                                   Value rawCosOrSin, int64_t B, int64_t S,
                                   int64_t dRot, Value &outTable,
                                   int &outCausalFlags) {
  Value cur = rawCosOrSin;
  for (int hop = 0; hop < 4; ++hop) {
    if (auto exp = dyn_cast_or_null<tensor::ExpandShapeOp>(cur.getDefiningOp())) {
      cur = exp.getSrc();
      continue;
    }
    if (auto gen = dyn_cast_or_null<linalg::GenericOp>(cur.getDefiningOp())) {
      if (gen.getNumDpsInputs() == 1 && gen.getNumReductionLoops() == 0 &&
          llvm::all_of(gen.getRegion().front(),
                       [](Operation &o) { return isa<linalg::YieldOp>(o); })) {
        cur = gen.getDpsInputOperand(0)->get();
        continue;
      }
    }
    break;
  }
  auto ty = dyn_cast<RankedTensorType>(cur.getType());
  if (!ty || !ty.hasStaticShape() || !ty.getElementType().isBF16()) {
    return false;
  }
  int64_t csLast = ty.getDimSize(ty.getRank() - 1);
  if (csLast != dRot && csLast != dRot / 2) {
    return false;
  }
  int flags = (csLast == dRot) ? 2 : 0;
  if (ty.getRank() == 2 && ty.getDimSize(0) == S) {
    outTable = cur;
    outCausalFlags = flags;
    return true;
  }
  if (ty.getRank() == 3 && ty.getDimSize(1) == S) {
    if (ty.getDimSize(0) == 1) {
      auto ty2 = RankedTensorType::get({S, csLast}, builder.getBF16Type());
      SmallVector<ReassociationIndices> re{{0, 1}, {2}};
      outTable = tensor::CollapseShapeOp::create(builder, loc, ty2, cur, re)
                     .getResult();
      outCausalFlags = flags;
      return true;
    }
    if (ty.getDimSize(0) == B) {
      outTable = cur;
      outCausalFlags = flags | 1;
      return true;
    }
  }
  if (ty.getRank() == 4 && ty.getDimSize(2) == S && ty.getDimSize(1) == 1) {
    if (ty.getDimSize(0) == 1) {
      auto ty2 = RankedTensorType::get({S, csLast}, builder.getBF16Type());
      SmallVector<ReassociationIndices> re{{0, 1, 2}, {3}};
      outTable = tensor::CollapseShapeOp::create(builder, loc, ty2, cur, re)
                     .getResult();
      outCausalFlags = flags;
      return true;
    }
    if (ty.getDimSize(0) == B) {
      auto ty3 = RankedTensorType::get({B, S, csLast}, builder.getBF16Type());
      SmallVector<ReassociationIndices> re{{0}, {1, 2}, {3}};
      outTable = tensor::CollapseShapeOp::create(builder, loc, ty3, cur, re)
                     .getResult();
      outCausalFlags = flags | 1;
      return true;
    }
  }
  return false;
}

static bool matchOptionalRank4RmsNorm(Value in4, int64_t B, int64_t S, int64_t H,
                                      int64_t D, Value &outNorm4, Value &normW,
                                      double &epsVal,
                                      SmallVectorImpl<Operation *> &deadOps,
                                      bool isRank3SHD = false,
                                      bool *outAlreadyHSD = nullptr) {
  outNorm4 = in4;
  normW = Value{};
  epsVal = 1e-6;
  if (outAlreadyHSD) *outAlreadyHSD = false;
  if (!in4.hasOneUse()) return false;
  Operation *u0 = *in4.getUsers().begin();
  linalg::GenericOp extGen = nullptr;
  Value sqIn = in4;
  if (auto eg = dyn_cast<linalg::GenericOp>(u0)) {
    if (eg.getNumDpsInputs() == 1 && eg.getNumReductionLoops() == 0 &&
        llvm::all_of(eg.getRegion().front(), [](Operation &o) {
          return isa<arith::ExtFOp, linalg::YieldOp>(o);
        })) {
      extGen = eg;
      sqIn = eg.getResult(0);
    }
  }
  linalg::GenericOp sqGen = nullptr;
  linalg::GenericOp mulNormGen = nullptr;
  Operation *sqTrOp = nullptr;
  bool transposedInsideMulNorm = false;
  for (Operation *u : sqIn.getUsers()) {
    auto g = dyn_cast<linalg::GenericOp>(u);
    if (g) {
      if (g.getNumDpsInputs() == 1 && g.getNumReductionLoops() == 0) {
        bool isSq = false;
        for (Operation &o : g.getRegion().front()) {
          if (auto m = dyn_cast<arith::MulFOp>(o)) {
            if (m.getLhs() == m.getRhs()) isSq = true;
          } else if (isa<math::FPowIOp>(o)) {
            isSq = true;
          } else if (!isa<linalg::YieldOp>(o)) {
            isSq = false;
            break;
          }
        }
        if (isSq) {
          sqGen = g;
          continue;
        }
      } else if (g.getNumDpsInputs() == 2 && g.getNumReductionLoops() == 0 &&
                 g.getDpsInputOperand(0)->get() == sqIn &&
                 g.getDpsInputOperand(1)->get() == sqIn &&
                 llvm::all_of(g.getRegion().front(), [](Operation &o) {
                   return isa<arith::MulFOp, linalg::YieldOp>(o);
                 })) {
        sqGen = g;
        continue;
      } else if (g.getNumDpsInputs() == 2 && g.getNumReductionLoops() == 0 &&
                 llvm::all_of(g.getRegion().front(), [](Operation &o) {
                   return isa<arith::MulFOp, arith::TruncFOp, linalg::YieldOp>(o);
                 })) {
        mulNormGen = g;
        if (isRank3SHD && B == 1) {
          auto gMaps = g.getIndexingMapsArray();
          if (gMaps.size() == 3 && gMaps[2].isIdentity() &&
              gMaps[2].getNumDims() == 3) {
            unsigned sqOpIdx =
                (g.getDpsInputOperand(0)->get() == sqIn) ? 0 : 1;
            AffineMap sm = gMaps[sqOpIdx];
            if (sm.getNumResults() == 3 &&
                isa<AffineDimExpr>(sm.getResult(0)) &&
                isa<AffineDimExpr>(sm.getResult(1)) &&
                isa<AffineDimExpr>(sm.getResult(2)) &&
                cast<AffineDimExpr>(sm.getResult(0)).getPosition() == 1 &&
                cast<AffineDimExpr>(sm.getResult(1)).getPosition() == 0 &&
                cast<AffineDimExpr>(sm.getResult(2)).getPosition() == 2) {
              transposedInsideMulNorm = true;
            }
          }
        } else if (!isRank3SHD) {
          auto gMaps = g.getIndexingMapsArray();
          if (gMaps.size() == 3 && gMaps[2].isIdentity() &&
              gMaps[2].getNumDims() == 4) {
            unsigned sqOpIdx =
                (g.getDpsInputOperand(0)->get() == sqIn) ? 0 : 1;
            AffineMap sm = gMaps[sqOpIdx];
            if (sm.getNumResults() == 4 &&
                isa<AffineDimExpr>(sm.getResult(0)) &&
                isa<AffineDimExpr>(sm.getResult(1)) &&
                isa<AffineDimExpr>(sm.getResult(2)) &&
                isa<AffineDimExpr>(sm.getResult(3)) &&
                cast<AffineDimExpr>(sm.getResult(0)).getPosition() == 0 &&
                cast<AffineDimExpr>(sm.getResult(1)).getPosition() == 2 &&
                cast<AffineDimExpr>(sm.getResult(2)).getPosition() == 1 &&
                cast<AffineDimExpr>(sm.getResult(3)).getPosition() == 3) {
              transposedInsideMulNorm = true;
            }
          }
        }
        continue;
      }
    }
    if (isRank3SHD && B == 1 && u->getNumResults() == 1 &&
        u->getResult(0).hasOneUse()) {
      SmallVector<int64_t> perm;
      Value unusedSrc;
      if (extractTransposePerm(u, perm, unusedSrc) && perm.size() == 3 &&
          perm[0] == 1 && perm[1] == 0 && perm[2] == 2) {
        if (auto mg = dyn_cast<linalg::GenericOp>(*u->getResult(0).getUsers().begin())) {
          if (mg.getNumDpsInputs() == 2 && mg.getNumReductionLoops() == 0 &&
              llvm::all_of(mg.getRegion().front(), [](Operation &o) {
                return isa<arith::MulFOp, arith::TruncFOp, linalg::YieldOp>(o);
              })) {
            sqTrOp = u;
            mulNormGen = mg;
          }
        }
      }
    } else if (!isRank3SHD && u->getNumResults() == 1 &&
               u->getResult(0).hasOneUse()) {
      SmallVector<int64_t> perm;
      Value unusedSrc;
      if (extractTransposePerm(u, perm, unusedSrc) && perm.size() == 4 &&
          perm[0] == 0 && perm[1] == 2 && perm[2] == 1 && perm[3] == 3) {
        if (auto mg = dyn_cast<linalg::GenericOp>(*u->getResult(0).getUsers().begin())) {
          if (mg.getNumDpsInputs() == 2 && mg.getNumReductionLoops() == 0 &&
              llvm::all_of(mg.getRegion().front(), [](Operation &o) {
                return isa<arith::MulFOp, arith::TruncFOp, linalg::YieldOp>(o);
              })) {
            sqTrOp = u;
            mulNormGen = mg;
          }
        }
      }
    }
  }
  if (!sqGen || !mulNormGen || !sqGen.getResult(0).hasOneUse()) return false;
  auto sumGen = dyn_cast<linalg::GenericOp>(*sqGen.getResult(0).getUsers().begin());
  if (!sumGen || sumGen.getNumReductionLoops() != 1 ||
      !sumGen.getResult(0).hasOneUse() ||
      !llvm::all_of(sumGen.getRegion().front(), [](Operation &o) {
        return isa<arith::AddFOp, linalg::YieldOp>(o);
      })) {
    return false;
  }
  auto divKGen =
      dyn_cast<linalg::GenericOp>(*sumGen.getResult(0).getUsers().begin());
  if (!divKGen || divKGen.getNumDpsInputs() != 1 ||
      !divKGen.getResult(0).hasOneUse() ||
      !llvm::any_of(divKGen.getRegion().front(), [](Operation &o) {
        return isa<arith::DivFOp, arith::MulFOp>(o);
      })) {
    return false;
  }
  auto addEpsGen =
      dyn_cast<linalg::GenericOp>(*divKGen.getResult(0).getUsers().begin());
  if (!addEpsGen || addEpsGen.getNumDpsInputs() != 1 ||
      !addEpsGen.getResult(0).hasOneUse()) {
    return false;
  }
  bool okEps = false;
  for (Operation &o : addEpsGen.getRegion().front()) {
    if (auto add = dyn_cast<arith::AddFOp>(o)) {
      double c = 0.0;
      if (getScalarFloatConst(add.getRhs(), c) ||
          getScalarFloatConst(add.getLhs(), c)) {
        epsVal = c;
        okEps = true;
      }
    } else if (!isa<arith::TruncFOp, arith::ExtFOp, linalg::YieldOp>(o)) {
      okEps = false;
      break;
    }
  }
  if (!okEps) return false;
  auto rsqrtGen =
      dyn_cast<linalg::GenericOp>(*addEpsGen.getResult(0).getUsers().begin());
  if (!rsqrtGen || rsqrtGen.getNumDpsInputs() != 1 ||
      !rsqrtGen.getResult(0).hasOneUse() ||
      !llvm::all_of(rsqrtGen.getRegion().front(), [](Operation &o) {
        return isa<math::RsqrtOp, linalg::YieldOp>(o);
      })) {
    return false;
  }
  Value rOut = rsqrtGen.getResult(0);
  Operation *rUse = *rOut.getUsers().begin();
  linalg::GenericOp bcastGen = nullptr;
  tensor::CollapseShapeOp bcastCol = nullptr;
  Operation *rTrOp = nullptr;
  if (auto col = dyn_cast<tensor::CollapseShapeOp>(rUse)) {
    if (!col.getResult().hasOneUse()) return false;
    bcastCol = col;
    rUse = *col.getResult().getUsers().begin();
  }
  if (sqTrOp && rUse != mulNormGen) {
    SmallVector<int64_t> perm;
    Value unusedSrc;
    if (extractTransposePerm(rUse, perm, unusedSrc) &&
        ((isRank3SHD && perm.size() == 2 && perm[0] == 1 && perm[1] == 0) ||
         (!isRank3SHD && perm.size() == 3 && perm[0] == 0 && perm[1] == 2 &&
          perm[2] == 1)) &&
        rUse->getNumResults() == 1 &&
        rUse->getResult(0).hasOneUse()) {
      rTrOp = rUse;
      rUse = *rUse->getResult(0).getUsers().begin();
    }
  }
  if (auto bg = dyn_cast<linalg::GenericOp>(rUse); bg != mulNormGen) {
    if (!bg || bg.getNumDpsInputs() != 1 || bg.getNumReductionLoops() != 0 ||
        !bg.getResult(0).hasOneUse() ||
        !llvm::all_of(bg.getRegion().front(), [](Operation &o) {
          return isa<linalg::YieldOp>(o);
        })) {
      return false;
    }
    bcastGen = bg;
    rUse = *bg.getResult(0).getUsers().begin();
  }
  if (rUse != mulNormGen || !mulNormGen.getResult(0).hasOneUse()) return false;
  if (static_cast<bool>(sqTrOp) != static_cast<bool>(rTrOp)) return false;

  Value cur = mulNormGen.getResult(0);
  linalg::GenericOp truncGen = nullptr;
  if (auto tg = dyn_cast<linalg::GenericOp>(*cur.getUsers().begin())) {
    if (isPureTruncF32ToBF16(tg)) {
      truncGen = tg;
      if (!tg.getResult(0).hasOneUse()) return false;
      cur = tg.getResult(0);
    }
  }
  auto mulWGen = dyn_cast<linalg::GenericOp>(*cur.getUsers().begin());
  if (!mulWGen || mulWGen.getNumDpsInputs() != 2 ||
      mulWGen.getNumReductionLoops() != 0 ||
      !llvm::all_of(mulWGen.getRegion().front(), [](Operation &o) {
        return isa<arith::MulFOp, arith::ExtFOp, arith::TruncFOp, linalg::YieldOp>(
            o);
      })) {
    return false;
  }
  Value wCand = (mulWGen.getDpsInputOperand(0)->get() == cur)
                    ? mulWGen.getDpsInputOperand(1)->get()
                    : mulWGen.getDpsInputOperand(0)->get();
  if (auto wExt = dyn_cast_or_null<linalg::GenericOp>(wCand.getDefiningOp())) {
    if (wExt.getNumDpsInputs() == 1 &&
        llvm::all_of(wExt.getRegion().front(), [](Operation &o) {
          return isa<arith::ExtFOp, linalg::YieldOp>(o);
        })) {
      wCand = wExt.getDpsInputOperand(0)->get();
    }
  }
  auto wTy = dyn_cast<RankedTensorType>(wCand.getType());
  if (!wTy || wTy.getRank() != 1 || wTy.getDimSize(0) != D ||
      !wTy.getElementType().isBF16()) {
    return false;
  }
  Value outV = mulWGen.getResult(0);
  linalg::GenericOp postTrunc = nullptr;
  if (outV.hasOneUse()) {
    if (auto tg = dyn_cast<linalg::GenericOp>(*outV.getUsers().begin())) {
      if (isPureTruncF32ToBF16(tg)) {
        postTrunc = tg;
        outV = tg.getResult(0);
      }
    }
  }
  tensor::ExpandShapeOp normExp = nullptr;
  if ((isRank3SHD || transposedInsideMulNorm) && B == 1 && outV.hasOneUse()) {
    if (auto exp = dyn_cast<tensor::ExpandShapeOp>(*outV.getUsers().begin())) {
      auto eTy = dyn_cast<RankedTensorType>(exp.getResult().getType());
      if (eTy && eTy.getRank() == 4 && eTy.getDimSize(0) == 1 &&
          eTy.getDimSize(1) == H && eTy.getDimSize(2) == S &&
          eTy.getDimSize(3) == D) {
        normExp = exp;
        outV = exp.getResult();
      }
    }
  }
  auto oTy = dyn_cast<RankedTensorType>(outV.getType());
  if (!oTy || !oTy.getElementType().isBF16()) {
    return false;
  }
  if (isRank3SHD) {
    if (B != 1) return false;
    if (normExp ||
        (transposedInsideMulNorm && oTy.getRank() == 4 &&
         oTy.getDimSize(0) == 1 && oTy.getDimSize(1) == H &&
         oTy.getDimSize(2) == S && oTy.getDimSize(3) == D)) {
      if (outAlreadyHSD) *outAlreadyHSD = true;
    } else if (oTy.getRank() == 3 && oTy.getDimSize(2) == D) {
      if (oTy.getDimSize(0) == H && oTy.getDimSize(1) == S) {
        if (outAlreadyHSD) *outAlreadyHSD = true;
      } else if (oTy.getDimSize(0) == S && oTy.getDimSize(1) == H) {
        if (outAlreadyHSD) *outAlreadyHSD = false;
      } else {
        return false;
      }
    } else {
      return false;
    }
  } else {
    if (oTy.getRank() != 4 || oTy.getDimSize(0) != B ||
        oTy.getDimSize(3) != D) {
      return false;
    }
    if ((sqTrOp || transposedInsideMulNorm) &&
        oTy.getDimSize(1) == H && oTy.getDimSize(2) == S) {
      if (outAlreadyHSD) *outAlreadyHSD = true;
    } else if (!sqTrOp && !transposedInsideMulNorm &&
               oTy.getDimSize(1) == S && oTy.getDimSize(2) == H) {
      if (outAlreadyHSD) *outAlreadyHSD = false;
    } else {
      return false;
    }
  }
  outNorm4 = outV;
  normW = wCand;
  if (extGen) deadOps.push_back(extGen);
  deadOps.push_back(sqGen);
  deadOps.push_back(sumGen);
  deadOps.push_back(divKGen);
  deadOps.push_back(addEpsGen);
  deadOps.push_back(rsqrtGen);
  if (bcastCol) deadOps.push_back(bcastCol);
  if (rTrOp) deadOps.push_back(rTrOp);
  if (bcastGen) deadOps.push_back(bcastGen);
  if (sqTrOp) deadOps.push_back(sqTrOp);
  deadOps.push_back(mulNormGen);
  if (truncGen) deadOps.push_back(truncGen);
  deadOps.push_back(mulWGen);
  if (postTrunc) deadOps.push_back(postTrunc);
  if (normExp) deadOps.push_back(normExp);
  return true;
}

static bool feedsAttentionConsumer(Value v);

static bool matchHeadTransposeAndRope(Value branchIn, int64_t B, int64_t S,
                                      int64_t H, int64_t D, bool expectRope,
                                      Value &outFinalBhsd, Value &cosRaw,
                                      Value &sinRaw, int64_t &outDRot,
                                      SmallVectorImpl<Operation *> &deadOps,
                                      bool isS1HD = false,
                                      bool isRank3SHD = false,
                                      bool alreadyBhsd = false,
                                      bool *outAlreadyBshd3 = nullptr,
                                      bool *outIsHDS = nullptr) {
  if (outAlreadyBshd3) *outAlreadyBshd3 = false;
  if (outIsHDS) *outIsHDS = false;
  Value bhsdVal;
  auto peelTo1HSD = [&](Value v) -> Value {
    if (v.hasOneUse()) {
      if (auto exp = dyn_cast<tensor::ExpandShapeOp>(*v.getUsers().begin())) {
        auto eTy = dyn_cast<RankedTensorType>(exp.getResult().getType());
        if (eTy && eTy.getRank() == 4 && eTy.getDimSize(0) == B &&
            eTy.getDimSize(1) == H && eTy.getDimSize(2) == S &&
            eTy.getDimSize(3) == D) {
          deadOps.push_back(exp);
          return exp.getResult();
        }
      }
    }
    return v;
  };
  auto peelTo1HDS = [&](Value v) -> Value {
    if (v.hasOneUse()) {
      if (auto exp = dyn_cast<tensor::ExpandShapeOp>(*v.getUsers().begin())) {
        auto eTy = dyn_cast<RankedTensorType>(exp.getResult().getType());
        if (eTy && eTy.getRank() == 4 && eTy.getDimSize(0) == B &&
            eTy.getDimSize(1) == H && eTy.getDimSize(2) == D &&
            eTy.getDimSize(3) == S) {
          deadOps.push_back(exp);
          return exp.getResult();
        }
      }
    }
    return v;
  };
  if (alreadyBhsd) {
    bhsdVal = peelTo1HSD(branchIn);
  } else if (!expectRope && H == 1 &&
             isa<RankedTensorType>(branchIn.getType()) &&
             ((B == 1 &&
               cast<RankedTensorType>(branchIn.getType()).getRank() == 2) ||
              (B > 1 &&
               cast<RankedTensorType>(branchIn.getType()).getRank() == 3 &&
               cast<RankedTensorType>(branchIn.getType()).getDimSize(0) == B)) &&
             feedsAttentionConsumer(branchIn)) {
    outFinalBhsd = branchIn;
    outDRot = 0;
    if (outAlreadyBshd3) *outAlreadyBshd3 = true;
    return true;
  } else {
    if (!branchIn.hasOneUse()) {
      if (H == 1 && expectRope) {
        bhsdVal = branchIn;
      } else {
        return false;
      }
    } else {
      Operation *u0 = *branchIn.getUsers().begin();
      if (isRank3SHD && B == 1) {
        if (auto exp = dyn_cast<tensor::ExpandShapeOp>(u0)) {
          auto eTy = dyn_cast<RankedTensorType>(exp.getResult().getType());
          if (eTy && eTy.getRank() == 4 && eTy.getDimSize(0) == S &&
              eTy.getDimSize(1) == 1 && eTy.getDimSize(2) == H &&
              eTy.getDimSize(3) == D && exp.getResult().hasOneUse()) {
            deadOps.push_back(exp);
            isRank3SHD = false;
            isS1HD = true;
            u0 = *exp.getResult().getUsers().begin();
          } else if (eTy && eTy.getRank() == 4 && eTy.getDimSize(0) == 1 &&
                     eTy.getDimSize(1) == S && eTy.getDimSize(2) == H &&
                     eTy.getDimSize(3) == D && exp.getResult().hasOneUse()) {
            deadOps.push_back(exp);
            isRank3SHD = false;
            u0 = *exp.getResult().getUsers().begin();
          }
        }
      }
      SmallVector<int64_t> perm;
      Value unusedSrc;
      bool matchedHdsTr = false;
      if (extractTransposePerm(u0, perm, unusedSrc)) {
        auto tTy = dyn_cast<RankedTensorType>(u0->getResult(0).getType());
        if (!tTy) return false;
        if (isRank3SHD) {
          if (B == 1 && perm.size() == 3 && perm[0] == 1 && perm[1] == 0 &&
              perm[2] == 2 && tTy.getRank() == 3 && tTy.getDimSize(0) == H &&
              tTy.getDimSize(1) == S && tTy.getDimSize(2) == D) {
            // [S, H, D] -> [H, S, D]
          } else if (!expectRope && outIsHDS && B == 1 && perm.size() == 3 &&
                     perm[0] == 1 && perm[1] == 2 && perm[2] == 0 &&
                     tTy.getRank() == 3 && tTy.getDimSize(0) == H &&
                     tTy.getDimSize(1) == D && tTy.getDimSize(2) == S &&
                     feedsAttentionConsumer(u0->getResult(0))) {
            // [S, H, D] -> [H, D, S] (Attention V input)
            matchedHdsTr = true;
          } else {
            return false;
          }
        } else if (isS1HD) {
          if (B == 1 && perm.size() == 4 && perm[0] == 1 && perm[1] == 2 &&
              perm[2] == 0 && perm[3] == 3 && tTy.getRank() == 4 &&
              tTy.getDimSize(0) == 1 && tTy.getDimSize(1) == H &&
              tTy.getDimSize(2) == S && tTy.getDimSize(3) == D) {
            // [S, 1, H, D] -> [1, H, S, D]
          } else if (!expectRope && outIsHDS && B == 1 && perm.size() == 4 &&
                     perm[0] == 1 && perm[1] == 2 && perm[2] == 3 &&
                     perm[3] == 0 && tTy.getRank() == 4 &&
                     tTy.getDimSize(0) == 1 && tTy.getDimSize(1) == H &&
                     tTy.getDimSize(2) == D && tTy.getDimSize(3) == S &&
                     feedsAttentionConsumer(u0->getResult(0))) {
            matchedHdsTr = true;
          } else {
            return false;
          }
        } else {
          if (perm.size() == 4 && perm[0] == 0 && perm[1] == 2 &&
              perm[2] == 1 && perm[3] == 3 && tTy.getDimSize(0) == B &&
              tTy.getDimSize(1) == H && tTy.getDimSize(2) == S &&
              tTy.getDimSize(3) == D) {
            // [B, S, H, D] -> [B, H, S, D]
          } else if (!expectRope && outIsHDS && perm.size() == 4 &&
                     perm[0] == 0 && perm[1] == 2 && perm[2] == 3 &&
                     perm[3] == 1 && tTy.getDimSize(0) == B &&
                     tTy.getDimSize(1) == H && tTy.getDimSize(2) == D &&
                     tTy.getDimSize(3) == S &&
                     feedsAttentionConsumer(u0->getResult(0))) {
            matchedHdsTr = true;
          } else {
            return false;
          }
        }
        bhsdVal = u0->getResult(0);
        deadOps.push_back(u0);
        if (matchedHdsTr) {
          if (isRank3SHD) bhsdVal = peelTo1HDS(bhsdVal);
          if (outIsHDS) *outIsHDS = true;
          outFinalBhsd = bhsdVal;
          outDRot = 0;
          return true;
        }
      } else if (H == 1) {
        bhsdVal = branchIn;
      } else if (!expectRope && !isS1HD && feedsAttentionConsumer(branchIn)) {
        outFinalBhsd = branchIn;
        outDRot = 0;
        if (outAlreadyBshd3) *outAlreadyBshd3 = true;
        return true;
      } else {
        return false;
      }
      if (isRank3SHD || H == 1) {
        bhsdVal = peelTo1HSD(bhsdVal);
      }
    }
  }

  if (!expectRope) {
    if (isRank3SHD && bhsdVal.hasOneUse()) {
      if (auto exp = dyn_cast<tensor::ExpandShapeOp>(*bhsdVal.getUsers().begin())) {
        auto eTy = dyn_cast<RankedTensorType>(exp.getResult().getType());
        if (eTy && eTy.getRank() == 4 && eTy.getDimSize(0) == 1 &&
            eTy.getDimSize(1) == H && eTy.getDimSize(2) == S &&
            eTy.getDimSize(3) == D) {
          deadOps.push_back(exp);
          bhsdVal = exp.getResult();
        }
      }
    }
    outFinalBhsd = bhsdVal;
    outDRot = 0;
    return true;
  }

  // Match Full RoPE (D_rot == D) or Partial RoPE (D_rot < D + concat dim(3)):
  SmallVector<tensor::ExtractSliceOp> slices;
  for (Operation *u : bhsdVal.getUsers()) {
    if (auto es = dyn_cast<tensor::ExtractSliceOp>(u)) slices.push_back(es);
  }
  if (slices.size() < 2) return false;

  auto isContig4DSlice = [&](tensor::ExtractSliceOp es, int64_t &offD,
                             int64_t &szD) -> bool {
    auto offs = es.getStaticOffsets();
    auto sizes = es.getStaticSizes();
    auto strides = es.getStaticStrides();
    if (llvm::any_of(strides, [](int64_t s) { return s != 1; })) return false;
    if (offs.size() == 4 && sizes.size() == 4) {
      if (offs[0] != 0 || offs[1] != 0 || offs[2] != 0 || sizes[0] != B ||
          sizes[1] != H || sizes[2] != S) {
        return false;
      }
      offD = offs[3];
      szD = sizes[3];
      return true;
    }
    if (B == 1 && offs.size() == 3 && sizes.size() == 3) {
      if (offs[0] != 0 || offs[1] != 0 || sizes[0] != H || sizes[1] != S) {
        return false;
      }
      offD = offs[2];
      szD = sizes[2];
      return true;
    }
    if (H == 1 && offs.size() == 3 && sizes.size() == 3) {
      if (offs[0] != 0 || offs[1] != 0 || sizes[0] != B || sizes[1] != S) {
        return false;
      }
      offD = offs[2];
      szD = sizes[2];
      return true;
    }
    if (B == 1 && H == 1 && offs.size() == 2 && sizes.size() == 2) {
      if (offs[0] != 0 || sizes[0] != S) return false;
      offD = offs[1];
      szD = sizes[1];
      return true;
    }
    return false;
  };

  // Case A: [0..D_rot] and [D_rot..D], where rotSlice is sliced into [0..half] and [half..D_rot].
  if (slices.size() == 2) {
    int64_t off0, sz0, off1, sz1;
    if (!isContig4DSlice(slices[0], off0, sz0) ||
        !isContig4DSlice(slices[1], off1, sz1)) {
      return false;
    }
    if (off0 > off1) {
      std::swap(slices[0], slices[1]);
      std::swap(off0, off1);
      std::swap(sz0, sz1);
    }
    // Full RoPE directly on [0..D/2], [D/2..D] (with optional collapse_shape):
    if (off0 == 0 && sz0 == D / 2 && off1 == D / 2 && sz1 == D / 2) {
      Value loIn = slices[0].getResult();
      Value hiIn = slices[1].getResult();
      SmallVector<Operation *, 2> colDead;
      if (loIn.hasOneUse()) {
        if (auto c0 = dyn_cast<tensor::CollapseShapeOp>(*loIn.getUsers().begin())) {
          loIn = c0.getResult();
          colDead.push_back(c0);
        }
      }
      if (hiIn.hasOneUse()) {
        if (auto c1 = dyn_cast<tensor::CollapseShapeOp>(*hiIn.getUsers().begin())) {
          hiIn = c1.getResult();
          colDead.push_back(c1);
        }
      }
      RopePairMatch rm;
      if (!matchRopePairOps(loIn, hiIn, rm)) {
        return false;
      }
      cosRaw = rm.cosVal;
      sinRaw = rm.sinVal;
      outFinalBhsd = rm.finalVal;
      outDRot = D;
      deadOps.push_back(slices[0]);
      deadOps.push_back(slices[1]);
      deadOps.append(colDead);
      deadOps.append(rm.deadOps);
      return true;
    }
    // Partial RoPE when pass-through slice wasn't pre-extracted: slices[0]=[0..half],
    // slices[1]=[half..D_rot], D_rot < D, followed by insert_slice/3-input concat with D-D_rot tail.
    if (off0 == 0 && off1 == sz0 && sz0 == sz1 && (sz0 + sz1) < D) {
      int64_t dRot = sz0 + sz1;
      RopePairMatch rm;
      if (matchRopePairOps(slices[0].getResult(), slices[1].getResult(), rm)) {
        if (auto cat3 = dyn_cast_or_null<tensor::ConcatOp>(
                rm.finalVal.getDefiningOp());
            cat3 && cat3.getInputs().size() == 3) {
          Value finalOut = rm.finalVal;
          SmallVector<Operation *, 2> colDead;
          if (finalOut.hasOneUse()) {
            if (auto col = dyn_cast<tensor::CollapseShapeOp>(
                    *finalOut.getUsers().begin())) {
              auto cTy = dyn_cast<RankedTensorType>(col.getResult().getType());
              if (cTy && B == 1 && cTy.getRank() == 3 &&
                  cTy.getDimSize(0) == H && cTy.getDimSize(1) == S &&
                  cTy.getDimSize(2) == D) {
                finalOut = col.getResult();
                colDead.push_back(col);
              }
            }
          }
          cosRaw = rm.cosVal;
          sinRaw = rm.sinVal;
          outFinalBhsd = finalOut;
          outDRot = dRot;
          deadOps.push_back(slices[0]);
          deadOps.push_back(slices[1]);
          deadOps.append(rm.deadOps);
          deadOps.append(colDead);
          return true;
        }
        if (rm.finalVal.hasOneUse()) {
          Operation *fUse = *rm.finalVal.getUsers().begin();
          if (auto ins2 = dyn_cast<tensor::InsertSliceOp>(fUse)) {
            if (ins2.getDest() == rm.finalVal) {
              Value finalOut = ins2.getResult();
              SmallVector<Operation *, 2> colDead;
              if (finalOut.hasOneUse()) {
                if (auto col = dyn_cast<tensor::CollapseShapeOp>(
                        *finalOut.getUsers().begin())) {
                  auto cTy =
                      dyn_cast<RankedTensorType>(col.getResult().getType());
                  if (cTy && B == 1 && cTy.getRank() == 3 &&
                      cTy.getDimSize(0) == H && cTy.getDimSize(1) == S &&
                      cTy.getDimSize(2) == D) {
                    finalOut = col.getResult();
                    colDead.push_back(col);
                  }
                }
              }
              cosRaw = rm.cosVal;
              sinRaw = rm.sinVal;
              outFinalBhsd = finalOut;
              outDRot = dRot;
              deadOps.push_back(slices[0]);
              deadOps.push_back(slices[1]);
              deadOps.append(rm.deadOps);
              deadOps.push_back(ins2);
              deadOps.append(colDead);
              return true;
            }
          }
        }
      }
    }
    // Partial RoPE: slices[0] is [0..D_rot], slices[1] is [D_rot..D].
    if (off0 == 0 && sz0 > 0 && (sz0 % 2) == 0 && off1 == sz0 &&
        sz0 + sz1 == D) {
      int64_t dRot = sz0;
      int64_t half = dRot / 2;
      tensor::ExtractSliceOp sLo, sHi;
      auto checkRotSubSlice = [&](tensor::ExtractSliceOp subEs, int64_t &so,
                                  int64_t &ss) -> bool {
        if (isContig4DSlice(subEs, so, ss)) return true;
        auto sOffs = subEs.getStaticOffsets();
        auto sSizes = subEs.getStaticSizes();
        if (B == 1 && sOffs.size() == 3 && sSizes.size() == 3 &&
            sOffs[0] == 0 && sOffs[1] == 0 && sSizes[0] == H &&
            sSizes[1] == S) {
          so = sOffs[2];
          ss = sSizes[2];
          return true;
        }
        return false;
      };
      for (Operation *u : slices[0].getResult().getUsers()) {
        auto subEs = dyn_cast<tensor::ExtractSliceOp>(u);
        if (!subEs) return false;
        int64_t so, ss;
        if (!checkRotSubSlice(subEs, so, ss)) return false;
        if (so == 0 && ss == half) sLo = subEs;
        else if (so == half && ss == half) sHi = subEs;
        else return false;
      }
      if (!sLo || !sHi) return false;
      RopePairMatch rm;
      if (!matchRopePairOps(sLo.getResult(), sHi.getResult(), rm) ||
          !rm.finalVal.hasOneUse()) {
        return false;
      }
      Value catLhs = rm.finalVal;
      Operation *fUse = *rm.finalVal.getUsers().begin();
      SmallVector<Operation *, 4> extraDead;
      if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(fUse) &&
          fUse->getResult(0).hasOneUse()) {
        extraDead.push_back(fUse);
        catLhs = fUse->getResult(0);
        fUse = *catLhs.getUsers().begin();
      }
      auto matchesTail = [&](Value tailVal) -> bool {
        if (tailVal == slices[1].getResult()) return true;
        if (auto shOp = tailVal.getDefiningOp()) {
          if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(shOp) &&
              shOp->getOperand(0) == slices[1].getResult()) {
            extraDead.push_back(shOp);
            return true;
          }
        }
        return false;
      };
      if (auto fullCat = dyn_cast<tensor::ConcatOp>(fUse)) {
        auto fTy = dyn_cast<RankedTensorType>(fullCat.getResult().getType());
        int64_t expectedCatDim = (fTy && fTy.getRank() == 3) ? 2 : 3;
        if (static_cast<int64_t>(fullCat.getDim()) == expectedCatDim &&
            fullCat.getInputs().size() == 2 &&
            fullCat.getInputs()[0] == catLhs &&
            matchesTail(fullCat.getInputs()[1])) {
          cosRaw = rm.cosVal;
          sinRaw = rm.sinVal;
          outFinalBhsd = fullCat.getResult();
          outDRot = dRot;
          deadOps.push_back(slices[0]);
          deadOps.push_back(slices[1]);
          deadOps.push_back(sLo);
          deadOps.push_back(sHi);
          deadOps.append(rm.deadOps);
          deadOps.append(extraDead);
          deadOps.push_back(fullCat);
          return true;
        }
      } else if (auto ins2 = dyn_cast<tensor::InsertSliceOp>(fUse)) {
        if (ins2.getDest() == catLhs && matchesTail(ins2.getSource())) {
          cosRaw = rm.cosVal;
          sinRaw = rm.sinVal;
          outFinalBhsd = ins2.getResult();
          outDRot = dRot;
          deadOps.push_back(slices[0]);
          deadOps.push_back(slices[1]);
          deadOps.push_back(sLo);
          deadOps.push_back(sHi);
          deadOps.append(rm.deadOps);
          deadOps.append(extraDead);
          deadOps.push_back(ins2);
          return true;
        }
      }
    }
    return false;
  }

  // Case B: 3 slices directly on bhsdVal: [0..half], [half..D_rot], [D_rot..D].
  if (slices.size() == 3) {
    SmallVector<std::tuple<int64_t, int64_t, tensor::ExtractSliceOp>> slList;
    for (auto es : slices) {
      int64_t o, s;
      if (!isContig4DSlice(es, o, s)) return false;
      slList.push_back({o, s, es});
    }
    std::sort(slList.begin(), slList.end(),
              [](const auto &a, const auto &b) {
                return std::get<0>(a) < std::get<0>(b);
              });
    auto [o0, sz0, sLo] = slList[0];
    auto [o1, sz1, sHi] = slList[1];
    auto [o2, sz2, sPass] = slList[2];
    if (o0 != 0 || sz0 != sz1 || o1 != sz0 || o2 != sz0 + sz1 ||
        sz0 + sz1 + sz2 != D) {
      return false;
    }
    int64_t dRot = sz0 + sz1;
    RopePairMatch rm;
    if (!matchRopePairOps(sLo.getResult(), sHi.getResult(), rm)) {
      return false;
    }
    if (auto cat3 = dyn_cast_or_null<tensor::ConcatOp>(
            rm.finalVal.getDefiningOp());
        cat3 && cat3.getInputs().size() == 3 &&
        cat3.getInputs()[2] == sPass.getResult()) {
      cosRaw = rm.cosVal;
      sinRaw = rm.sinVal;
      outFinalBhsd = cat3.getResult();
      outDRot = dRot;
      deadOps.push_back(sLo);
      deadOps.push_back(sHi);
      deadOps.push_back(sPass);
      deadOps.append(rm.deadOps);
      return true;
    }
    if (!rm.finalVal.hasOneUse()) return false;
    Operation *fUse = *rm.finalVal.getUsers().begin();
    if (auto fullCat = dyn_cast<tensor::ConcatOp>(fUse)) {
      if (fullCat.getDim() == 3 && fullCat.getInputs().size() == 2 &&
          fullCat.getInputs()[0] == rm.finalVal &&
          fullCat.getInputs()[1] == sPass.getResult()) {
        cosRaw = rm.cosVal;
        sinRaw = rm.sinVal;
        outFinalBhsd = fullCat.getResult();
        outDRot = dRot;
        deadOps.push_back(sLo);
        deadOps.push_back(sHi);
        deadOps.push_back(sPass);
        deadOps.append(rm.deadOps);
        deadOps.push_back(fullCat);
        return true;
      }
    } else if (auto ins2 = dyn_cast<tensor::InsertSliceOp>(fUse)) {
      if (ins2.getDest() == rm.finalVal &&
          ins2.getSource() == sPass.getResult()) {
        Value finalOut = ins2.getResult();
        SmallVector<Operation *, 2> colDead;
        if (finalOut.hasOneUse()) {
          if (auto col = dyn_cast<tensor::CollapseShapeOp>(
                  *finalOut.getUsers().begin())) {
            auto cTy = dyn_cast<RankedTensorType>(col.getResult().getType());
            if (cTy && B == 1 && cTy.getRank() == 3 &&
                cTy.getDimSize(0) == H && cTy.getDimSize(1) == S &&
                cTy.getDimSize(2) == D) {
              finalOut = col.getResult();
              colDead.push_back(col);
            }
          }
        }
        cosRaw = rm.cosVal;
        sinRaw = rm.sinVal;
        outFinalBhsd = finalOut;
        outDRot = dRot;
        deadOps.push_back(sLo);
        deadOps.push_back(sHi);
        deadOps.push_back(sPass);
        deadOps.append(rm.deadOps);
        deadOps.push_back(ins2);
        deadOps.append(colDead);
        return true;
      }
    }
  }
  return false;
}

static bool feedsAttentionConsumer(Value v) {
  SmallVector<Value> wl{v};
  llvm::DenseSet<Value> visited;
  for (int hop = 0; hop < 14 && !wl.empty(); ++hop) {
    SmallVector<Value> next;
    for (Value cur : wl) {
      if (!visited.insert(cur).second) continue;
      for (Operation *u : cur.getUsers()) {
        if (isa<IREE::LinalgExt::AttentionOp>(u)) return true;
        if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp,
                tensor::ExtractSliceOp, tensor::ConcatOp,
                tensor::InsertSliceOp, linalg::TransposeOp,
                linalg::GenericOp>(u)) {
          for (Value r : u->getResults()) next.push_back(r);
        }
      }
    }
    wl = std::move(next);
  }
  return false;
}

// Lowers:
//   Variant 1: Rank-5 QKV transpose [B, S, 3, H, D] -> [3, B, H, S, D] + RoPE
//   Variant 2: Asymmetric packed QKV [M or B,S, Nq + 2*Nkv] -> slices +
//              optional rank-4 QK-RMSNorm + full/partial RoPE
// onto `laser_fused_qkv_rope_split_sm120` (preferring native BSHD bhsd=0 when
// feeding AttentionOp so downstream tryLowerAttentionOpToFlowCall unwraps it).
static bool ensurePureValuesBefore(Operation *insertBeforeOp,
                                 ValueRange values) {
  if (!insertBeforeOp) return false;
  Block *blk = insertBeforeOp->getBlock();
  SmallVector<Operation *, 8> toMove;
  SmallPtrSet<Operation *, 8> seen;
  std::function<bool(Value)> collect = [&](Value v) -> bool {
    if (!v) return true;
    Operation *def = v.getDefiningOp();
    if (!def || def->getBlock() != blk ||
        def->isBeforeInBlock(insertBeforeOp)) {
      return true;
    }
    if (seen.contains(def)) return true;
    if (!isa<IREE::Util::GlobalLoadOp, arith::ConstantOp,
             tensor::ExtractSliceOp, tensor::ExpandShapeOp,
             tensor::CollapseShapeOp>(def)) {
      return false;
    }
    for (Value opnd : def->getOperands()) {
      if (!collect(opnd)) return false;
    }
    seen.insert(def);
    toMove.push_back(def);
    return true;
  };
  for (Value v : values) {
    if (!collect(v)) return false;
  }
  for (Operation *m : toMove) {
    m->moveBefore(insertBeforeOp);
  }
  return true;
}

static int64_t lowerQkvRopeSplitOps(mlir::ModuleOp moduleOp, bool enablePdl,
                                    int64_t &cmdCounter) {
  int64_t lowered = 0;
  DenseSet<Operation *> erasedOps;
  auto safeErase = [&](Operation *op) {
    if (op && !erasedOps.contains(op) && op->use_empty()) {
      erasedOps.insert(op);
      op->erase();
    }
  };
  auto safeEraseList = [&](ArrayRef<Operation *> ops) {
    DenseSet<Operation *> done;
    for (Operation *d : llvm::reverse(ops)) {
      if (d && !erasedOps.contains(d) && done.insert(d).second && d->use_empty()) {
        erasedOps.insert(d);
        d->erase();
      }
    }
  };

  // --- Variant 1: Rank-5 [B, S, 3, H, D] -> [3, B, H, S, D] ---
  SmallVector<Operation *> candTransposes;
  moduleOp.walk([&](Operation *op) {
    if (op->getParentOfType<IREE::Util::InitializerOp>()) return;
    if (!isa<linalg::GenericOp, linalg::TransposeOp>(op) ||
        op->getNumResults() != 1) {
      return;
    }
    SmallVector<int64_t> perm;
    Value srcVal;
    if (!extractTransposePerm(op, perm, srcVal) || perm.size() != 5 ||
        perm[0] != 2 || perm[1] != 0 || perm[2] != 3 || perm[3] != 1 ||
        perm[4] != 4) {
      return;
    }
    auto inTy = dyn_cast<RankedTensorType>(srcVal.getType());
    auto outTy = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!inTy || !outTy || !inTy.hasStaticShape() || !outTy.hasStaticShape() ||
        !inTy.getElementType().isBF16() || inTy.getDimSize(2) != 3 ||
        (inTy.getDimSize(4) % 2) != 0) {
      return;
    }
    candTransposes.push_back(op);
  });

  for (Operation *tr : candTransposes) {
    if (!tr || erasedOps.contains(tr) || tr->use_empty()) continue;
    SmallVector<int64_t> unusedPerm;
    Value trIn;
    if (!extractTransposePerm(tr, unusedPerm, trIn)) continue;
    auto inTy = cast<RankedTensorType>(trIn.getType());
    int64_t B = inTy.getDimSize(0);
    int64_t S = inTy.getDimSize(1);
    int64_t H = inTy.getDimSize(3);
    int64_t D = inTy.getDimSize(4);
    int64_t half = D / 2;

    tensor::ExtractSliceOp qSlice, kSlice, vSlice, qLo, qHi, kLo, kHi;
    bool ok = true;
    for (Operation *u : tr->getUsers()) {
      auto es = dyn_cast<tensor::ExtractSliceOp>(u);
      if (!es) {
        ok = false;
        break;
      }
      auto offs = es.getStaticOffsets();
      auto sizes = es.getStaticSizes();
      if (offs.size() != 5 || sizes.size() != 5) {
        ok = false;
        break;
      }
      if (offs[0] == 2 && offs[4] == 0 && sizes[4] == D) {
        vSlice = es;
      } else if (offs[0] == 0 && offs[4] == 0 && sizes[4] == D) {
        qSlice = es;
      } else if (offs[0] == 1 && offs[4] == 0 && sizes[4] == D) {
        kSlice = es;
      } else if (offs[0] == 0 && offs[4] == 0 && sizes[4] == half) {
        qLo = es;
      } else if (offs[0] == 0 && offs[4] == half && sizes[4] == half) {
        qHi = es;
      } else if (offs[0] == 1 && offs[4] == 0 && sizes[4] == half) {
        kLo = es;
      } else if (offs[0] == 1 && offs[4] == half && sizes[4] == half) {
        kHi = es;
      } else {
        ok = false;
        break;
      }
    }
    bool isNoRope3 = (ok && qSlice && kSlice && vSlice && !qLo && !qHi && !kLo && !kHi);
    bool isRope5 = (ok && vSlice && qLo && qHi && kLo && kHi && !qSlice && !kSlice);
    if (!isNoRope3 && !isRope5) continue;

    SmallVector<Operation *, 6> variant1ColDead;
    Value vOutTarget = vSlice.getResult();
    RopePairMatch qRm, kRm;
    Value qFinal, kFinal;
    Value cosNorm, sinNorm;
    int causalCos = 0, causalSin = 0;
    Operation *insertBeforeOp = tr->getNextNode();
    if (isRope5) {
      if (!matchRopePairOps(qLo.getResult(), qHi.getResult(), qRm) ||
          !matchRopePairOps(kLo.getResult(), kHi.getResult(), kRm)) {
        continue;
      }
      if (qRm.cosVal != kRm.cosVal || qRm.sinVal != kRm.sinVal) continue;
      if (!ensurePureValuesBefore(insertBeforeOp,
                                  ValueRange{qRm.cosVal, qRm.sinVal})) {
        continue;
      }
      qFinal = qRm.finalVal;
      kFinal = kRm.finalVal;
    } else {
      // Unwrap optional [1, B, H, S, D] -> [B, H, S, D] collapse_shape on
      // qSlice/kSlice/vSlice to detect ViT/pre-split RoPE (e.g. Qwen/ViT).
      auto unwrapRank5To4Col = [&](Value val, Operation *&colOut) -> Value {
        if (val.hasOneUse()) {
          if (auto col = dyn_cast<tensor::CollapseShapeOp>(*val.getUsers().begin())) {
            auto sTy = dyn_cast<RankedTensorType>(col.getSrc().getType());
            auto dTy = dyn_cast<RankedTensorType>(col.getResult().getType());
            if (sTy && dTy && sTy.getRank() == 5 && dTy.getRank() == 4 &&
                sTy.getDimSize(0) == 1 && dTy.getDimSize(0) == B &&
                dTy.getDimSize(1) == H && dTy.getDimSize(2) == S &&
                dTy.getDimSize(3) == D) {
              colOut = col;
              return col.getResult();
            }
          }
        }
        return val;
      };
      Operation *qColOp = nullptr, *kColOp = nullptr, *vColOp = nullptr;
      Value qBase = unwrapRank5To4Col(qSlice.getResult(), qColOp);
      Value kBase = unwrapRank5To4Col(kSlice.getResult(), kColOp);
      auto match2HalfSlices4D = [&](Value srcVal, tensor::ExtractSliceOp &lo,
                                    tensor::ExtractSliceOp &hi) -> bool {
        SmallVector<Operation *, 2> users(srcVal.getUsers().begin(),
                                          srcVal.getUsers().end());
        if (users.size() != 2) return false;
        auto es0 = dyn_cast<tensor::ExtractSliceOp>(users[0]);
        auto es1 = dyn_cast<tensor::ExtractSliceOp>(users[1]);
        if (!es0 || !es1) return false;
        auto check4DHalf = [&](tensor::ExtractSliceOp es, int64_t &offD) {
          auto o = es.getStaticOffsets();
          auto sz = es.getStaticSizes();
          auto st = es.getStaticStrides();
          if (o.size() != 4 || sz.size() != 4 || st.size() != 4) return false;
          if (!llvm::all_of(st, [](int64_t s) { return s == 1; })) return false;
          if (o[0] != 0 || o[1] != 0 || o[2] != 0 || sz[0] != B ||
              sz[1] != H || sz[2] != S || sz[3] != half) {
            return false;
          }
          offD = o[3];
          return true;
        };
        int64_t o0 = -1, o1 = -1;
        if (!check4DHalf(es0, o0) || !check4DHalf(es1, o1)) return false;
        if (o0 == 0 && o1 == half) {
          lo = es0;
          hi = es1;
          return true;
        }
        if (o1 == 0 && o0 == half) {
          lo = es1;
          hi = es0;
          return true;
        }
        return false;
      };
      tensor::ExtractSliceOp qLo4, qHi4, kLo4, kHi4;
      RopePairMatch qRm4, kRm4;
      if (match2HalfSlices4D(qBase, qLo4, qHi4) &&
          match2HalfSlices4D(kBase, kLo4, kHi4) &&
          matchRopePairOps(qLo4.getResult(), qHi4.getResult(), qRm4) &&
          matchRopePairOps(kLo4.getResult(), kHi4.getResult(), kRm4) &&
          qRm4.cosVal == kRm4.cosVal && qRm4.sinVal == kRm4.sinVal &&
          ensurePureValuesBefore(insertBeforeOp,
                                 ValueRange{qRm4.cosVal, qRm4.sinVal})) {
        isRope5 = true;
        isNoRope3 = false;
        qRm = std::move(qRm4);
        kRm = std::move(kRm4);
        qLo = qLo4;
        qHi = qHi4;
        kLo = kLo4;
        kHi = kHi4;
        qFinal = qRm.finalVal;
        kFinal = kRm.finalVal;
        Value vBase = unwrapRank5To4Col(vSlice.getResult(), vColOp);
        if (vColOp) {
          vOutTarget = vBase;
          variant1ColDead.push_back(vColOp);
        }
        if (qColOp) variant1ColDead.push_back(qColOp);
        if (kColOp) variant1ColDead.push_back(kColOp);
      } else {
        qFinal = qSlice.getResult();
        kFinal = kSlice.getResult();
      }
    }

    OpBuilder builder(insertBeforeOp);
    Location loc = tr->getLoc();
    if (isRope5) {
      if (!normalizeCosSinForRope(builder, loc, qRm.cosVal, B, S, D, cosNorm,
                                  causalCos) ||
          !normalizeCosSinForRope(builder, loc, qRm.sinVal, B, S, D, sinNorm,
                                  causalSin) ||
          causalCos != causalSin) {
        continue;
      }
    } else {
      auto csTy = RankedTensorType::get({S, half}, builder.getBF16Type());
      Value one = arith::ConstantOp::create(
          builder, loc, builder.getFloatAttr(builder.getBF16Type(), 1.0));
      Value zero = arith::ConstantOp::create(
          builder, loc, builder.getZeroAttr(builder.getBF16Type()));
      cosNorm = IREE::Flow::TensorSplatOp::create(builder, loc, csTy, one,
                                                  ValueRange{})
                    .getResult();
      sinNorm = IREE::Flow::TensorSplatOp::create(builder, loc, csTy, zero,
                                                  ValueRange{})
                    .getResult();
    }

    SmallVector<ReassociationIndices> colIdx{{0, 1}, {2, 3, 4}};
    auto qkv2dTy = RankedTensorType::get({B * S, 3 * H * D}, builder.getBF16Type());
    Value qkv2d = tensor::CollapseShapeOp::create(builder, loc, qkv2dTy, trIn, colIdx)
                      .getResult();

    bool emitBshd = feedsAttentionConsumer(qFinal) &&
                    feedsAttentionConsumer(kFinal) &&
                    feedsAttentionConsumer(vOutTarget);

    auto outTensorTy = emitBshd
        ? RankedTensorType::get({B, S, H, D}, builder.getBF16Type())
        : RankedTensorType::get({B, H, S, D}, builder.getBF16Type());
    int32_t ch = 2;
    if (auto l = tr->getAttrOfType<Sched::LaneKindAttr>("laser.lane")) {
      ch = laneToChannelId(l.getValue());
    }
    std::string spec = "laser_fused_qkv_rope_split_sm120|batch=" +
                       std::to_string(B) + ",seq_len=" + std::to_string(S) +
                       ",q_heads=" + std::to_string(H) + ",kv_heads=" +
                       std::to_string(H) + ",head_dim=" + std::to_string(D) +
                       ",eps=1e-06,causal=" + std::to_string(causalCos) +
                       ",bhsd=" + (emitBshd ? "0" : "1");
    auto callOp = emitFlowCmdCall(
        moduleOp, insertBeforeOp, builder, loc, spec, ch, enablePdl,
        ValueRange{qkv2d, cosNorm, sinNorm},
        TypeRange{outTensorTy, outTensorTy, outTensorTy}, cmdCounter);

    auto adaptOut = [&](Value outRaw, Value origVal) -> Value {
      Value bhsdVal = outRaw;
      if (emitBshd) {
        Value emptyBhsd = tensor::EmptyOp::create(
            builder, loc, ArrayRef<int64_t>{B, H, S, D}, builder.getBF16Type());
        bhsdVal = linalg::TransposeOp::create(builder, loc, outRaw, emptyBhsd,
                                              ArrayRef<int64_t>{0, 2, 1, 3})
                      .getResult()[0];
      }
      auto origTy = cast<RankedTensorType>(origVal.getType());
      if (origTy.getRank() == 5 && origTy.getDimSize(0) == 1) {
        auto expTy =
            RankedTensorType::get({1, B, H, S, D}, builder.getBF16Type());
        SmallVector<ReassociationIndices> expIdx{{0, 1}, {2}, {3}, {4}};
        return tensor::ExpandShapeOp::create(builder, loc, expTy, bhsdVal,
                                             expIdx)
            .getResult();
      }
      return bhsdVal;
    };
    qFinal.replaceAllUsesWith(adaptOut(callOp.getResult(0), qFinal));
    kFinal.replaceAllUsesWith(adaptOut(callOp.getResult(1), kFinal));
    vOutTarget.replaceAllUsesWith(adaptOut(callOp.getResult(2), vOutTarget));

    safeEraseList(kRm.deadOps);
    safeEraseList(qRm.deadOps);
    safeErase(qLo);
    safeErase(qHi);
    safeErase(kLo);
    safeErase(kHi);
    safeEraseList(variant1ColDead);
    safeErase(vSlice);
    safeErase(qSlice);
    safeErase(kSlice);
    safeErase(tr);
    lowered++;
  }

  // --- Variant 2: Packed [M, Nq + 2*Nkv] or [B, S, Nq + 2*Nkv] + optional
  //     rank-4 QK-RMSNorm + full/partial RoPE ---
  // Also handles ExpandShape leading-unit wrappers (e.g. [10,2560]->[1,1,10,2560]),
  // canonicalizer-folded RoPE half-slices on K, and KV-only prefix QKV (dead Q).
  auto isLeadingUnitExpand = [&](Operation *op, RankedTensorType baseTy) -> tensor::ExpandShapeOp {
    auto exp = dyn_cast<tensor::ExpandShapeOp>(op);
    if (!exp) return nullptr;
    auto eTy = dyn_cast<RankedTensorType>(exp.getResult().getType());
    if (!eTy || !eTy.hasStaticShape() || eTy.getRank() <= baseTy.getRank()) return nullptr;
    int extra = static_cast<int>(eTy.getRank() - baseTy.getRank());
    for (int i = 0; i < extra; ++i) {
      if (eTy.getDimSize(i) != 1) return nullptr;
    }
    for (int i = 0; i < static_cast<int>(baseTy.getRank()); ++i) {
      if (eTy.getDimSize(extra + i) != baseTy.getDimSize(i)) return nullptr;
    }
    return exp;
  };
  auto collectPackedSlices = [&](Value pVal, RankedTensorType pTy,
                                 SmallVectorImpl<std::tuple<int64_t, int64_t, tensor::ExtractSliceOp>> &outSlices,
                                 SmallVectorImpl<Operation *> &wrapperExps) -> bool {
    outSlices.clear();
    wrapperExps.clear();
    auto checkAndAddSlice = [&](tensor::ExtractSliceOp es, RankedTensorType parentTy) -> bool {
      auto offs = es.getStaticOffsets();
      auto sizes = es.getStaticSizes();
      int r = static_cast<int>(parentTy.getRank());
      if (static_cast<int>(offs.size()) != r || static_cast<int>(sizes.size()) != r)
        return false;
      for (int dIdx = 0; dIdx < r - 1; ++dIdx) {
        if (offs[dIdx] != 0 || sizes[dIdx] != parentTy.getDimSize(dIdx)) return false;
      }
      if (sizes[r - 1] <= 0) return false;
      outSlices.push_back({offs[r - 1], sizes[r - 1], es});
      return true;
    };
    for (Operation *u : pVal.getUsers()) {
      if (auto es = dyn_cast<tensor::ExtractSliceOp>(u)) {
        if (!checkAndAddSlice(es, pTy)) return false;
      } else if (auto exp = isLeadingUnitExpand(u, pTy)) {
        wrapperExps.push_back(exp);
        auto eTy = cast<RankedTensorType>(exp.getResult().getType());
        for (Operation *eu : exp.getResult().getUsers()) {
          auto es = dyn_cast<tensor::ExtractSliceOp>(eu);
          if (!es || !checkAndAddSlice(es, eTy)) return false;
        }
      } else {
        return false;
      }
    }
    return outSlices.size() >= 2 && outSlices.size() <= 4;
  };

  SmallVector<Operation *> packedCands;
  moduleOp.walk([&](Operation *op) {
    if (op->getParentOfType<IREE::Util::InitializerOp>()) return;
    if (op->getNumResults() != 1) return;
    auto ty = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!ty || !ty.hasStaticShape() || !ty.getElementType().isBF16() ||
        (ty.getRank() != 2 && ty.getRank() != 3)) {
      return;
    }
    SmallVector<std::tuple<int64_t, int64_t, tensor::ExtractSliceOp>> tmpSlices;
    SmallVector<Operation *> tmpExps;
    if (collectPackedSlices(op->getResult(0), ty, tmpSlices, tmpExps)) {
      packedCands.push_back(op);
    }
  });

  for (Operation *packedOp : packedCands) {
    if (!packedOp || erasedOps.contains(packedOp) || packedOp->use_empty()) continue;
    Value packedVal = packedOp->getResult(0);
    auto pTy = cast<RankedTensorType>(packedVal.getType());
    int64_t totalN = pTy.getDimSize(pTy.getRank() - 1);

    SmallVector<std::tuple<int64_t, int64_t, tensor::ExtractSliceOp>> slices;
    SmallVector<Operation *> deadOps;
    if (!collectPackedSlices(packedVal, pTy, slices, deadOps)) continue;
    std::sort(slices.begin(), slices.end(),
              [](const auto &a, const auto &b) {
                return std::get<0>(a) < std::get<0>(b);
              });

    bool hasQSlice = true;
    bool kFoldedHalfSlices = false;
    int64_t offQ = 0, nQ = 0, offK = 0, nK = 0, offV = 0, nV = 0;
    tensor::ExtractSliceOp esQ, esK, esKHi, esV;
    if (slices.size() == 3) {
      std::tie(offQ, nQ, esQ) = slices[0];
      std::tie(offK, nK, esK) = slices[1];
      std::tie(offV, nV, esV) = slices[2];
      if (offQ != 0 || offK != nQ || offV != nQ + nK ||
          nQ + nK + nV != totalN || nK != nV || (nQ % nK) != 0) {
        continue;
      }
    } else if (slices.size() == 4) {
      auto [o0, s0, e0] = slices[0];
      auto [o1, s1, e1] = slices[1];
      auto [o2, s2, e2] = slices[2];
      auto [o3, s3, e3] = slices[3];
      if (o0 != 0 || o1 != s0 || o2 != o1 + s1 || s1 != s2 ||
          o3 != o2 + s2 || s1 + s2 != s3 || s0 + s1 + s2 + s3 != totalN ||
          (s0 % s3) != 0) {
        continue;
      }
      nQ = s0; esQ = e0;
      nK = s1 + s2; esK = e1; esKHi = e2;
      nV = s3; esV = e3;
      kFoldedHalfSlices = true;
    } else if (slices.size() == 2) {
      std::tie(offK, nK, esK) = slices[0];
      std::tie(offV, nV, esV) = slices[1];
      nQ = totalN - nK - nV;
      if (nK != nV || nQ <= 0 || offK != nQ || offV != nQ + nK ||
          (nQ % nK) != 0) {
        continue;
      }
      hasQSlice = false;
    } else {
      continue;
    }

    int64_t flatM = (pTy.getRank() == 3)
                        ? (pTy.getDimSize(0) * pTy.getDimSize(1))
                        : pTy.getDimSize(0);
    int64_t expB = (pTy.getRank() == 3) ? pTy.getDimSize(0) : 0;
    int64_t expS = (pTy.getRank() == 3) ? pTy.getDimSize(1) : 0;
    auto unwrapBranch = [&](Value sl, int64_t nDim, int64_t &outH,
                            int64_t &outD, Value &outVal, bool &isS1HD,
                            bool &isRank3SHD, bool &isAlreadyBhsd,
                            bool allowDirectRank2KV = false) -> bool {
      Value cur = sl;
      isS1HD = false;
      isRank3SHD = false;
      isAlreadyBhsd = false;
      auto matchBS = [&](int64_t b, int64_t s) -> bool {
        if (b <= 0 || s <= 0 || b * s != flatM) return false;
        if (expB == 0) {
          return true;
        }
        return b == expB && s == expS;
      };
      auto commitBS = [&](int64_t b, int64_t s) {
        if (expB == 0) {
          expB = b;
          expS = s;
        }
      };
      auto checkDirect = [&](Value v, bool &matched) -> bool {
        auto ty = dyn_cast<RankedTensorType>(v.getType());
        if (!ty || !ty.hasStaticShape()) return false;
        if (ty.getRank() == 4 && ty.getDimSize(2) * ty.getDimSize(3) == nDim &&
            matchBS(ty.getDimSize(0), ty.getDimSize(1))) {
          commitBS(ty.getDimSize(0), ty.getDimSize(1));
          outH = ty.getDimSize(2);
          outD = ty.getDimSize(3);
          outVal = v;
          isS1HD = false;
          isRank3SHD = false;
          isAlreadyBhsd = false;
          matched = true;
          return true;
        }
        if (ty.getRank() == 4 && ty.getDimSize(1) == 1 &&
            ty.getDimSize(3) == nDim &&
            matchBS(ty.getDimSize(0), ty.getDimSize(2))) {
          commitBS(ty.getDimSize(0), ty.getDimSize(2));
          outH = 1;
          outD = nDim;
          outVal = v;
          isAlreadyBhsd = true;
          matched = true;
          return true;
        }
        if (allowDirectRank2KV && ty.getRank() == 2 &&
            ty.getDimSize(1) == nDim && matchBS(1, ty.getDimSize(0))) {
          commitBS(1, ty.getDimSize(0));
          outH = 1;
          outD = nDim;
          outVal = v;
          isAlreadyBhsd = true;
          matched = true;
          return true;
        }
        if (allowDirectRank2KV && ty.getRank() == 3 &&
            ty.getDimSize(2) == nDim &&
            matchBS(ty.getDimSize(0), ty.getDimSize(1))) {
          commitBS(ty.getDimSize(0), ty.getDimSize(1));
          outH = 1;
          outD = nDim;
          outVal = v;
          isAlreadyBhsd = true;
          matched = true;
          return true;
        }
        if (ty.getRank() == 4 && ty.getDimSize(1) == 1 &&
            ty.getDimSize(2) * ty.getDimSize(3) == nDim &&
            matchBS(1, ty.getDimSize(0))) {
          commitBS(1, ty.getDimSize(0));
          outH = ty.getDimSize(2);
          outD = ty.getDimSize(3);
          outVal = v;
          isS1HD = true;
          isRank3SHD = false;
          isAlreadyBhsd = false;
          matched = true;
          return true;
        }
        if (ty.getRank() == 3 && ty.getDimSize(1) * ty.getDimSize(2) == nDim &&
            matchBS(1, ty.getDimSize(0))) {
          commitBS(1, ty.getDimSize(0));
          outH = ty.getDimSize(1);
          outD = ty.getDimSize(2);
          outVal = v;
          isS1HD = false;
          isRank3SHD = true;
          isAlreadyBhsd = false;
          matched = true;
          return true;
        }
        return false;
      };
      bool matched = false;
      for (int hop = 0; hop < 6; ++hop) {
        (void)checkDirect(cur, matched);
        if (!cur.hasOneUse()) break;
        Operation *u = *cur.getUsers().begin();
        if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(u)) {
          deadOps.push_back(u);
          cur = u->getResult(0);
          (void)checkDirect(cur, matched);
          continue;
        }
        break;
      }
      return matched;
    };

    int64_t hQ = 0, dQ = 0, hKV = 0, dK = 0, hV = 0, dV = 0;
    bool qS1 = false, qR3 = false, qBhsd = false;
    bool kS1 = false, kR3 = false, kBhsd = false;
    bool vS1 = false, vR3 = false, vBhsd = false;
    Value qBr, kBr, vBr;
    if (hasQSlice) {
      if (!unwrapBranch(esQ.getResult(), nQ, hQ, dQ, qBr, qS1, qR3, qBhsd)) {
        continue;
      }
    }
    if (!unwrapBranch(esV.getResult(), nV, hV, dV, vBr, vS1, vR3, vBhsd,
                      /*allowDirectRank2KV=*/true)) {
      continue;
    }
    if (kFoldedHalfSlices) {
      auto esKTy = dyn_cast<RankedTensorType>(esK.getType());
      bool okFold = false;
      if (esKTy) {
        if (esKTy.getRank() == 4 && esKTy.getDimSize(0) == expB &&
            esKTy.getDimSize(1) == 1 && esKTy.getDimSize(2) == expS &&
            esKTy.getDimSize(3) == nK / 2) {
          okFold = true;
        } else if (esKTy.getRank() == 3 && esKTy.getDimSize(0) == expB &&
                   esKTy.getDimSize(1) == expS &&
                   esKTy.getDimSize(2) == nK / 2) {
          okFold = true;
        } else if (expB == 1 && esKTy.getRank() == 3 &&
                   esKTy.getDimSize(0) == 1 && esKTy.getDimSize(1) == expS &&
                   esKTy.getDimSize(2) == nK / 2) {
          okFold = true;
        } else if (expB == 1 && esKTy.getRank() == 2 &&
                   esKTy.getDimSize(0) == expS &&
                   esKTy.getDimSize(1) == nK / 2) {
          okFold = true;
        }
      }
      if (!okFold) {
        continue;
      }
      hKV = 1;
      dK = nK;
      kBhsd = true;
    } else if (!unwrapBranch(esK.getResult(), nK, hKV, dK, kBr, kS1, kR3, kBhsd,
                             /*allowDirectRank2KV=*/true)) {
      continue;
    }
    if (!hasQSlice) {
      dQ = dK;
      hQ = nQ / dQ;
      if (hQ * dQ != nQ) continue;
    }
    if (dQ != dK || dQ != dV || hKV != hV || (hQ % hKV) != 0 || dQ <= 0 ||
        (dQ % 2) != 0) {
      continue;
    }
    int64_t qB = expB, qS = expS;

    Value qNormed = qBr, kNormed = kBr, qNormW, kNormW;
    double qEps = 1e-6, kEps = 1e-6;
    bool qNormHSD = false, kNormHSD = false;
    bool hasQNorm = hasQSlice && !qS1 && !qBhsd &&
                    matchOptionalRank4RmsNorm(qBr, qB, qS, hQ, dQ, qNormed,
                                              qNormW, qEps, deadOps, qR3,
                                              &qNormHSD);
    bool hasKNorm = !kFoldedHalfSlices && !kS1 && !kBhsd &&
                    matchOptionalRank4RmsNorm(kBr, qB, qS, hKV, dQ, kNormed,
                                              kNormW, kEps, deadOps, kR3,
                                              &kNormHSD);
    if (hasQNorm != hasKNorm) continue;

    Value qFinal, kFinal, vFinal, qCosRaw, qSinRaw, kCosRaw, kSinRaw, uCos, uSin;
    int64_t qDRot = 0, kDRot = 0, vDRot = 0;
    bool hasNoRope = false;
    bool qIsAlreadyBshd = false, kIsAlreadyBshd = false, vIsAlreadyBshd3 = false;
    if (kFoldedHalfSlices) {
      RopePairMatch kRm;
      if (!matchRopePairOps(esK.getResult(), esKHi.getResult(), kRm)) continue;
      kFinal = kRm.finalVal;
      kCosRaw = kRm.cosVal;
      kSinRaw = kRm.sinVal;
      kDRot = nK;
      deadOps.append(kRm.deadOps);
    } else {
      size_t baseDeadSz = deadOps.size();
      if (!matchHeadTransposeAndRope(kNormed, qB, qS, hKV, dQ, /*expectRope=*/true,
                                     kFinal, kCosRaw, kSinRaw, kDRot, deadOps,
                                     kS1, kR3, kBhsd || kNormHSD)) {
        // Fallback for non-RoPE QKV split + head transpose (e.g. Action / DiT).
        deadOps.truncate(baseDeadSz);
        if (!matchHeadTransposeAndRope(kNormed, qB, qS, hKV, dQ, /*expectRope=*/false,
                                       kFinal, kCosRaw, kSinRaw, kDRot, deadOps,
                                       kS1, kR3, kBhsd || kNormHSD,
                                       &kIsAlreadyBshd)) {
          continue;
        }
        hasNoRope = true;
      }
    }
    if (hasQSlice) {
      if (!matchHeadTransposeAndRope(qNormed, qB, qS, hQ, dQ,
                                     /*expectRope=*/!hasNoRope,
                                     qFinal, qCosRaw, qSinRaw, qDRot, deadOps,
                                     qS1, qR3, qBhsd || qNormHSD,
                                     &qIsAlreadyBshd)) {
        continue;
      }
      if (!hasNoRope &&
          (qCosRaw != kCosRaw || qSinRaw != kSinRaw || qDRot != kDRot || qDRot <= 0)) {
        continue;
      }
    } else {
      if (hasNoRope) continue;
      qCosRaw = kCosRaw;
      qSinRaw = kSinRaw;
      qDRot = kDRot;
      if (qDRot <= 0) continue;
    }
    bool vIsHDS = false;
    if (!matchHeadTransposeAndRope(vBr, qB, qS, hKV, dQ, /*expectRope=*/false,
                                   vFinal, uCos, uSin, vDRot, deadOps,
                                   vS1, vR3, vBhsd, &vIsAlreadyBshd3,
                                   &vIsHDS)) {
      continue;
    }
    if (hasNoRope) {
      if ((dQ % 2) != 0 || dQ < 2) continue;
      qDRot = dQ;
      // Avoid fusing unrelated sibling projections (e.g. [K1, V1, K2] across
      // different cross-attention layers) into a no-RoPE QKV split unless
      // they feed QK-Norm or the exact same AttentionOp consumer.
      if (!hasQNorm && hasQSlice) {
        auto getAttnConsumer = [](Value v) -> Operation * {
          SmallVector<Value> wl{v};
          llvm::DenseSet<Value> vis;
          for (int hop = 0; hop < 14 && !wl.empty(); ++hop) {
            SmallVector<Value> next;
            for (Value cur : wl) {
              if (!vis.insert(cur).second) continue;
              for (Operation *u : cur.getUsers()) {
                if (isa<IREE::LinalgExt::AttentionOp>(u)) return u;
                if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp,
                        tensor::ConcatOp, tensor::InsertSliceOp,
                        linalg::TransposeOp, linalg::GenericOp>(u) &&
                    u->getNumResults() == 1) {
                  next.push_back(u->getResult(0));
                }
              }
            }
            wl = std::move(next);
          }
          return nullptr;
        };
        Operation *attnQ = getAttnConsumer(qFinal);
        Operation *attnK = getAttnConsumer(kFinal);
        Operation *attnV = getAttnConsumer(vFinal);
        if (!attnQ || attnQ != attnK || attnQ != attnV) {
          continue;
        }
      }
    }

    Operation *insertBeforeOp = packedOp->getNextNode();
    SmallVector<Value, 4> hoistCands;
    if (!hasNoRope) {
      hoistCands.push_back(qCosRaw);
      hoistCands.push_back(qSinRaw);
    }
    if (qNormW) hoistCands.push_back(qNormW);
    if (kNormW) hoistCands.push_back(kNormW);
    if (!ensurePureValuesBefore(insertBeforeOp, hoistCands)) {
      continue;
    }

    OpBuilder builder(insertBeforeOp);
    Location loc = packedOp->getLoc();
    Value cosNorm, sinNorm;
    int causalCos = 0, causalSin = 0;
    if (hasNoRope) {
      auto csTy = RankedTensorType::get({qS, qDRot / 2}, builder.getBF16Type());
      Value one = arith::ConstantOp::create(
          builder, loc, builder.getFloatAttr(builder.getBF16Type(), 1.0));
      Value zero = arith::ConstantOp::create(
          builder, loc, builder.getZeroAttr(builder.getBF16Type()));
      cosNorm = IREE::Flow::TensorSplatOp::create(builder, loc, csTy, one,
                                                  ValueRange{})
                    .getResult();
      sinNorm = IREE::Flow::TensorSplatOp::create(builder, loc, csTy, zero,
                                                  ValueRange{})
                    .getResult();
    } else {
      if (!normalizeCosSinForRope(builder, loc, qCosRaw, qB, qS, qDRot, cosNorm,
                                  causalCos) ||
          !normalizeCosSinForRope(builder, loc, qSinRaw, qB, qS, qDRot, sinNorm,
                                  causalSin) ||
          causalCos != causalSin) {
        continue;
      }
    }

    Value qkv2d = collapseRank3BatchTo2D(builder, loc, packedVal);
    bool emitBshd = (!hasQSlice || feedsAttentionConsumer(qFinal)) &&
                    feedsAttentionConsumer(kFinal) &&
                    feedsAttentionConsumer(vFinal);
    if ((vIsAlreadyBshd3 || kIsAlreadyBshd || qIsAlreadyBshd) && !emitBshd) {
      continue;
    }

    auto qOutTy = emitBshd
        ? RankedTensorType::get({qB, qS, hQ, dQ}, builder.getBF16Type())
        : RankedTensorType::get({qB, hQ, qS, dQ}, builder.getBF16Type());
    auto kvOutTy = emitBshd
        ? RankedTensorType::get({qB, qS, hKV, dQ}, builder.getBF16Type())
        : RankedTensorType::get({qB, hKV, qS, dQ}, builder.getBF16Type());

    int32_t ch = 2;
    if (auto l = packedOp->getAttrOfType<Sched::LaneKindAttr>("laser.lane")) {
      ch = laneToChannelId(l.getValue());
    }
    std::string spec = "laser_fused_qkv_rope_split_sm120|batch=" +
                       std::to_string(qB) + ",seq_len=" + std::to_string(qS) +
                       ",q_heads=" + std::to_string(hQ) + ",kv_heads=" +
                       std::to_string(hKV) + ",head_dim=" + std::to_string(dQ);
    if (qDRot < dQ) {
      spec += ",d_rot=" + std::to_string(qDRot);
    }
    spec += ",eps=" + encodeF32(hasQNorm ? qEps : 1e-6) +
            ",causal=" + std::to_string(causalCos) +
            ",bhsd=" + (emitBshd ? "0" : "1") +
            ",has_qk_norm=" + (hasQNorm ? "1" : "0");

    SmallVector<Value> ins{qkv2d, cosNorm, sinNorm};
    if (hasQNorm) {
      ins.push_back(qNormW);
      ins.push_back(kNormW);
    }
    auto callOp = emitFlowCmdCall(
        moduleOp, insertBeforeOp, builder, loc, spec, ch, enablePdl, ins,
        TypeRange{qOutTy, kvOutTy, kvOutTy}, cmdCounter);

    auto wrapOut = [&](Value outRaw, Value origFinal, int64_t h,
                       bool directBshd3 = false, bool isHDS = false) -> Value {
      Value cur = outRaw;
      auto origTy = dyn_cast<RankedTensorType>(origFinal.getType());
      // A dropped singleton KV head is [B,S,D] even when B is not a
      // unit dimension. Restore that exact rank before replacing any use:
      // retaining [B,S,1,D] makes a three-result broadcast indexing map
      // silently lose its innermost extent in a later lowering.
      if (!isHDS && h == 1 && origTy &&
          origTy.getShape() == ArrayRef<int64_t>{qB, qS, dQ}) {
        SmallVector<ReassociationIndices> col{{0}, {1, 2}, {3}};
        return tensor::CollapseShapeOp::create(builder, loc, origTy, outRaw,
                                               col).getResult();
      }
      if (isHDS) {
        if (emitBshd && origTy && origTy.getRank() == 3 && qB == 1) {
          auto s3Ty = RankedTensorType::get({qS, h, dQ}, builder.getBF16Type());
          SmallVector<ReassociationIndices> col{{0, 1}, {2}, {3}};
          Value s3 = tensor::CollapseShapeOp::create(builder, loc, s3Ty,
                                                     outRaw, col)
                         .getResult();
          Value empty = tensor::EmptyOp::create(
              builder, loc, ArrayRef<int64_t>{h, dQ, qS}, builder.getBF16Type());
          return linalg::TransposeOp::create(builder, loc, s3, empty,
                                             ArrayRef<int64_t>{1, 2, 0})
              .getResult()[0];
        }
        Value empty = tensor::EmptyOp::create(
            builder, loc, ArrayRef<int64_t>{qB, h, dQ, qS}, builder.getBF16Type());
        cur = linalg::TransposeOp::create(
                  builder, loc, outRaw, empty,
                  emitBshd ? ArrayRef<int64_t>{0, 2, 3, 1}
                           : ArrayRef<int64_t>{0, 1, 3, 2})
                  .getResult()[0];
        if (origTy && origTy.getRank() == 3 && qB == 1) {
          SmallVector<ReassociationIndices> col{{0, 1}, {2}, {3}};
          cur = tensor::CollapseShapeOp::create(builder, loc, origTy, cur, col)
                    .getResult();
        }
        return cur;
      }
      if (emitBshd && !directBshd3) {
        if (h == 1 || qS == 1) {
          auto bhsdTy =
              RankedTensorType::get({qB, h, qS, dQ}, builder.getBF16Type());
          auto c3Ty = RankedTensorType::get({qB, qS * h, dQ}, builder.getBF16Type());
          SmallVector<ReassociationIndices> cRe{{0}, {1, 2}, {3}};
          SmallVector<ReassociationIndices> eRe{{0}, {1, 2}, {3}};
          cur = tensor::CollapseShapeOp::create(builder, loc, c3Ty, outRaw, cRe)
                    .getResult();
          cur = tensor::ExpandShapeOp::create(builder, loc, bhsdTy, cur, eRe)
                    .getResult();
        } else {
          Value empty = tensor::EmptyOp::create(
              builder, loc, ArrayRef<int64_t>{qB, h, qS, dQ}, builder.getBF16Type());
          cur = linalg::TransposeOp::create(builder, loc, outRaw, empty,
                                            ArrayRef<int64_t>{0, 2, 1, 3})
                    .getResult()[0];
        }
      }
      if (origTy && origTy.getRank() == 2 && qB == 1 && h == 1) {
        SmallVector<ReassociationIndices> col{{0, 1, 2}, {3}};
        cur = tensor::CollapseShapeOp::create(builder, loc, origTy, cur, col)
                  .getResult();
      }
      if (origTy && origTy.getRank() == 3 && qB == 1) {
        SmallVector<ReassociationIndices> col{{0, 1}, {2}, {3}};
        cur = tensor::CollapseShapeOp::create(builder, loc, origTy, cur, col)
                  .getResult();
      }
      return cur;
    };
    if (hasQSlice) {
      qFinal.replaceAllUsesWith(
          wrapOut(callOp.getResult(0), qFinal, hQ, qIsAlreadyBshd, false));
    }
    kFinal.replaceAllUsesWith(
        wrapOut(callOp.getResult(1), kFinal, hKV, kIsAlreadyBshd, false));
    vFinal.replaceAllUsesWith(
        wrapOut(callOp.getResult(2), vFinal, hKV, vIsAlreadyBshd3, vIsHDS));

    safeEraseList(deadOps);
    safeErase(esQ);
    safeErase(esK);
    safeErase(esKHi);
    safeErase(esV);
    lowered++;
  }
  return lowered;
}

static bool extractScalarConstOrCast(Value v, double &out) {
  return getScalarFloatConst(v, out);
}

static bool matchGeluBody(linalg::GenericOp gen) {
  if (!gen || gen.getNumDpsInputs() != 1 || gen.getNumReductionLoops() != 0) {
    return false;
  }
  bool hasTanhOrErf = false, hasMul = false;
  for (Operation &o : gen.getRegion().front()) {
    if (isa<math::TanhOp, math::ErfOp>(o)) {
      hasTanhOrErf = true;
    } else if (isa<arith::MulFOp>(o)) {
      hasMul = true;
    } else if (!isa<math::FPowIOp, arith::AddFOp, arith::DivFOp,
                  arith::ExtFOp, arith::TruncFOp, linalg::YieldOp>(o)) {
      return false;
    }
  }
  return hasTanhOrErf && hasMul;
}

static Value unwrapAdaBroadcastMod(OpBuilder &builder, Location loc, Value v,
                                   int64_t B, int64_t S, int64_t K,
                                   int &outBcastMode, bool &outAddOne) {
  outAddOne = false;
  Value cur = v;
  for (int hop = 0; hop < 4; ++hop) {
    if (auto gen = dyn_cast_or_null<linalg::GenericOp>(cur.getDefiningOp())) {
      if (gen.getNumDpsInputs() == 1 && gen.getNumReductionLoops() == 0) {
        bool onlyYieldOrCast = true;
        bool hasAddOne = false;
        for (Operation &o : gen.getRegion().front()) {
          if (isa<arith::AddFOp>(o)) {
            auto add = cast<arith::AddFOp>(o);
            double c = 0.0;
            if ((getScalarFloatConst(add.getRhs(), c) ||
                 getScalarFloatConst(add.getLhs(), c)) &&
                std::abs(c - 1.0) < 1e-3) {
              hasAddOne = true;
            } else {
              onlyYieldOrCast = false;
              break;
            }
          } else if (!isa<arith::ExtFOp, arith::TruncFOp, linalg::YieldOp>(o)) {
            onlyYieldOrCast = false;
            break;
          }
        }
        if (onlyYieldOrCast) {
          if (hasAddOne) outAddOne = true;
          cur = gen.getDpsInputOperand(0)->get();
          continue;
        }
      }
    } else if (auto exp = dyn_cast_or_null<tensor::ExpandShapeOp>(
                   cur.getDefiningOp())) {
      cur = exp.getSrc();
      continue;
    } else if (auto col = dyn_cast_or_null<tensor::CollapseShapeOp>(
                   cur.getDefiningOp())) {
      cur = col.getSrc();
      continue;
    }
    break;
  }

  auto ty = dyn_cast<RankedTensorType>(cur.getType());
  if (!ty || !ty.hasStaticShape() || !ty.getElementType().isBF16() ||
      ty.getDimSize(ty.getRank() - 1) != K) {
    return {};
  }
  if (ty.getRank() == 1) {
    outBcastMode = 1;
    SmallVector<ReassociationIndices> exp{{0, 1}};
    return tensor::ExpandShapeOp::create(
               builder, loc, RankedTensorType::get({1, K}, builder.getBF16Type()),
               cur, exp)
        .getResult();
  }
  if (ty.getRank() == 2) {
    if (ty.getDimSize(0) == 1) {
      outBcastMode = 1;
      return cur;
    }
    if (B > 1 && ty.getDimSize(0) == B) {
      outBcastMode = 2;
      return cur;
    }
    if (ty.getDimSize(0) == B * S) {
      outBcastMode = 0;
      return cur;
    }
  }
  if (ty.getRank() == 3) {
    if (ty.getDimSize(0) == 1 && ty.getDimSize(1) == 1) {
      outBcastMode = 1;
      SmallVector<ReassociationIndices> col{{0, 1}, {2}};
      return tensor::CollapseShapeOp::create(
                 builder, loc,
                 RankedTensorType::get({1, K}, builder.getBF16Type()), cur, col)
          .getResult();
    }
    if (B > 1 && ty.getDimSize(0) == B && ty.getDimSize(1) == 1) {
      outBcastMode = 2;
      SmallVector<ReassociationIndices> col{{0, 1}, {2}};
      return tensor::CollapseShapeOp::create(
                 builder, loc,
                 RankedTensorType::get({B, K}, builder.getBF16Type()), cur, col)
          .getResult();
    }
    if (ty.getDimSize(0) == B && ty.getDimSize(1) == S) {
      outBcastMode = 0;
      return collapseRank3BatchTo2D(builder, loc, cur);
    }
  }
  return {};
}

static void peelAdaCondSlice(Value raw, int adaBroadcast, int64_t K,
                             Value &outBase, int64_t &outOff,
                             int64_t &outRowStride,
                             SmallVectorImpl<Operation *> &deadCands) {
  outBase = raw;
  outOff = 0;
  outRowStride = 0;
  if (!raw) return;

  Value cur = raw;
  int64_t accOff = 0;
  int64_t stride = 0;
  bool sawSlice = false;
  SmallVector<Operation *, 16> traceOps;
  for (int hop = 0; hop < 16; ++hop) {
    Operation *def = cur.getDefiningOp();
    if (!def) break;
    if (auto c = dyn_cast<tensor::CollapseShapeOp>(def)) {
      traceOps.push_back(c);
      cur = c.getSrc();
    } else if (auto e = dyn_cast<tensor::ExpandShapeOp>(def)) {
      traceOps.push_back(e);
      cur = e.getSrc();
    } else if (auto es = dyn_cast<tensor::ExtractSliceOp>(def)) {
      auto srcTy = dyn_cast<RankedTensorType>(es.getSource().getType());
      auto dstTy = dyn_cast<RankedTensorType>(es.getType());
      if (!srcTy || !dstTy || !srcTy.hasStaticShape() ||
          !dstTy.hasStaticShape() || !srcTy.getElementType().isBF16() ||
          !dstTy.getElementType().isBF16()) {
        break;
      }
      if (!llvm::all_of(es.getStaticStrides(),
                        [](int64_t s) { return s == 1; })) {
        break;
      }
      auto offs = es.getStaticOffsets();
      auto dSh = es.getStaticSizes();
      int64_t R = srcTy.getRank();
      if (static_cast<int64_t>(offs.size()) != R ||
          static_cast<int64_t>(dSh.size()) != R ||
          llvm::any_of(offs,
                       [](int64_t o) { return ShapedType::isDynamic(o); }) ||
          llvm::any_of(dSh,
                       [](int64_t s) { return ShapedType::isDynamic(s); })) {
        break;
      }
      auto sSh = srcTy.getShape();
      int64_t dSplit = -1;
      for (int64_t d = 0; d < R; ++d) {
        if (dSh[d] != sSh[d] || offs[d] != 0) {
          dSplit = d;
          break;
        }
      }
      if (dSplit < 0) {
        sawSlice = true;
        traceOps.push_back(es);
        cur = es.getSource();
        continue;
      }
      bool innerFull = true;
      int64_t innerStride = 1;
      for (int64_t d = R - 1; d > dSplit; --d) {
        if (dSh[d] != sSh[d] || offs[d] != 0) {
          innerFull = false;
          break;
        }
        innerStride *= sSh[d];
      }
      if (!innerFull) break;

      if (adaBroadcast == 1) {
        bool outerUnit = true;
        int64_t outerStride = innerStride * sSh[dSplit];
        int64_t localOff = offs[dSplit] * innerStride;
        for (int64_t d = dSplit - 1; d >= 0; --d) {
          if (dSh[d] != 1) {
            outerUnit = false;
            break;
          }
          localOff += offs[d] * outerStride;
          outerStride *= sSh[d];
        }
        if (!outerUnit) break;
        accOff += localOff;
        sawSlice = true;
        traceOps.push_back(es);
        cur = es.getSource();
      } else {
        if (dSplit != R - 1 || dSh[R - 1] != K || sSh[R - 1] <= K) break;
        int64_t thisStride = sSh[R - 1];
        if (stride != 0 && stride != thisStride) break;
        stride = thisStride;
        accOff += offs[R - 1];
        sawSlice = true;
        traceOps.push_back(es);
        cur = es.getSource();
      }
    } else {
      break;
    }
  }
  if (sawSlice || accOff > 0 || stride > 0) {
    outBase = cur;
    outOff = accOff;
    outRowStride = stride;
    for (Operation *op : traceOps) deadCands.push_back(op);
  }
}

static int64_t lowerRmsAndLayerNormOps(mlir::ModuleOp moduleOp, bool enablePdl,
                                       int64_t &cmdCounter) {
  SmallVector<Operation *> allDeadAdaSliceOps;
  SmallVector<linalg::GenericOp> rsqrtOps;
  moduleOp.walk([&](linalg::GenericOp gen) {
    if (gen->getParentOfType<IREE::Util::InitializerOp>()) return;
    if (gen.getNumDpsInputs() != 1 || gen.getNumReductionLoops() != 0) return;
    bool hasRsqrt = llvm::any_of(gen.getRegion().front(), [](Operation &o) {
      return isa<math::RsqrtOp>(o);
    });
    if (hasRsqrt) rsqrtOps.push_back(gen);
  });

  int64_t lowered = 0;
  for (linalg::GenericOp rsqrtGen : rsqrtOps) {
    if (!rsqrtGen || rsqrtGen.use_empty()) continue;
    bool pureRsqrt = llvm::all_of(rsqrtGen.getRegion().front(), [](Operation &o) {
      return isa<math::RsqrtOp, linalg::YieldOp>(o);
    });
    if (!pureRsqrt) continue;

    // Trace backward: addEps -> divK -> sumOp -> sqOp
    auto addEpsGen = dyn_cast_or_null<linalg::GenericOp>(
        rsqrtGen.getDpsInputOperand(0)->get().getDefiningOp());
    if (!addEpsGen || addEpsGen.getNumDpsInputs() != 1 ||
        addEpsGen.getNumReductionLoops() != 0) {
      continue;
    }
    double epsVal = 1e-6;
    bool okEps = false;
    for (Operation &o : addEpsGen.getRegion().front()) {
      if (auto add = dyn_cast<arith::AddFOp>(o)) {
        double c = 0.0;
        if (extractScalarConstOrCast(add.getRhs(), c) ||
            extractScalarConstOrCast(add.getLhs(), c)) {
          epsVal = c;
          okEps = true;
        }
      } else if (!isa<arith::TruncFOp, arith::ExtFOp, linalg::YieldOp>(o)) {
        okEps = false;
        break;
      }
    }
    if (!okEps) continue;

    auto divKGen = dyn_cast_or_null<linalg::GenericOp>(
        addEpsGen.getDpsInputOperand(0)->get().getDefiningOp());
    if (!divKGen || divKGen.getNumDpsInputs() != 1 ||
        divKGen.getNumReductionLoops() != 0) {
      continue;
    }
    bool okDivK = llvm::any_of(divKGen.getRegion().front(), [](Operation &o) {
      return isa<arith::DivFOp, arith::MulFOp>(o);
    });
    if (!okDivK) continue;

    auto sumGen = dyn_cast_or_null<linalg::GenericOp>(
        divKGen.getDpsInputOperand(0)->get().getDefiningOp());
    if (!sumGen || sumGen.getNumDpsInputs() != 1 ||
        sumGen.getNumReductionLoops() != 1) {
      continue;
    }
    bool onlyAdd = llvm::all_of(sumGen.getRegion().front(), [](Operation &o) {
      return isa<arith::AddFOp, linalg::YieldOp>(o);
    });
    if (!onlyAdd) continue;

    auto sqGen = dyn_cast_or_null<linalg::GenericOp>(
        sumGen.getDpsInputOperand(0)->get().getDefiningOp());
    if (!sqGen || sqGen.getNumReductionLoops() != 0 ||
        (sqGen.getNumDpsInputs() != 1 &&
         !(sqGen.getNumDpsInputs() == 2 &&
           sqGen.getDpsInputOperand(0)->get() ==
               sqGen.getDpsInputOperand(1)->get()))) {
      continue;
    }
    bool isSq = false;
    for (Operation &o : sqGen.getRegion().front()) {
      if (auto m = dyn_cast<arith::MulFOp>(o)) {
        if (m.getLhs() == m.getRhs() ||
            (sqGen.getNumDpsInputs() == 2 &&
             isa<BlockArgument>(m.getLhs()) &&
             isa<BlockArgument>(m.getRhs()))) {
          isSq = true;
        }
      } else if (isa<math::FPowIOp>(o)) {
        isSq = true;
      } else if (!isa<linalg::YieldOp>(o)) {
        isSq = false;
        break;
      }
    }
    if (!isSq) continue;

    Value sqIn = sqGen.getDpsInputOperand(0)->get();
    Value subCandVal = sqIn;
    tensor::CollapseShapeOp sqCollapse = nullptr;
    if (auto col = dyn_cast_or_null<tensor::CollapseShapeOp>(
            sqIn.getDefiningOp())) {
      sqCollapse = col;
      subCandVal = col.getSrc();
    }
    // Case 1: RMSNorm (sqIn is x or extf(x)); Case 2: LayerNorm (sqIn is subf(x, mean))
    linalg::GenericOp diffGen = nullptr;
    Operation *meanSumOp = nullptr;
    Value xVal = sqIn;
    bool isLayerNorm = false;
    if (auto subCand = dyn_cast_or_null<linalg::GenericOp>(subCandVal.getDefiningOp())) {
      bool isSub = (subCand.getNumDpsInputs() == 2 &&
                    subCand.getNumReductionLoops() == 0 &&
                    llvm::any_of(subCand.getRegion().front(), [](Operation &o) {
                      return isa<arith::SubFOp>(o);
                    }));
      if (isSub) {
        isLayerNorm = true;
        diffGen = subCand;
        xVal = subCand.getDpsInputOperand(0)->get();
        Value mCur = subCand.getDpsInputOperand(1)->get();
        for (int hop = 0; hop < 5 && mCur; ++hop) {
          Operation *mDef = mCur.getDefiningOp();
          if (!mDef) break;
          if (auto lg = dyn_cast<linalg::GenericOp>(mDef)) {
            if (lg.getNumReductionLoops() == 1 && lg.getNumDpsInputs() >= 1) {
              meanSumOp = lg;
              break;
            }
            if (lg.getNumDpsInputs() >= 1) {
              mCur = lg.getDpsInputOperand(0)->get();
              continue;
            }
          } else if (auto col = dyn_cast<tensor::CollapseShapeOp>(mDef)) {
            mCur = col.getSrc();
            continue;
          } else if (auto exp = dyn_cast<tensor::ExpandShapeOp>(mDef)) {
            mCur = exp.getSrc();
            continue;
          }
          break;
        }
      }
    }
    if (sqCollapse && !isLayerNorm) continue;

    linalg::GenericOp extGen = nullptr;
    Value xBF16 = xVal;
    if (auto eg = dyn_cast_or_null<linalg::GenericOp>(xVal.getDefiningOp())) {
      if (eg.getNumDpsInputs() == 1 && eg.getNumReductionLoops() == 0 &&
          llvm::all_of(eg.getRegion().front(), [](Operation &o) {
            return isa<arith::ExtFOp, linalg::YieldOp>(o);
          })) {
        extGen = eg;
        xBF16 = eg.getDpsInputOperand(0)->get();
      }
    }
    auto xRawTy = dyn_cast<RankedTensorType>(xBF16.getType());
    auto xTy = sqCollapse
        ? dyn_cast<RankedTensorType>(sqCollapse.getResultType())
        : xRawTy;
    if (!xRawTy || !xRawTy.hasStaticShape() || !xRawTy.getElementType().isBF16() ||
        !xTy || !xTy.hasStaticShape() || !xTy.getElementType().isBF16() ||
        (xTy.getRank() != 2 && xTy.getRank() != 3) ||
        (sqCollapse &&
         xRawTy.getShape() != sqCollapse.getSrcType().getShape())) {
      continue;
    }
    int64_t K = xTy.getDimSize(xTy.getRank() - 1);
    int64_t M = xTy.getNumElements() / K;
    int64_t B = (xTy.getRank() == 3) ? xTy.getDimSize(0) : 1;
    int64_t S = (xTy.getRank() == 3) ? xTy.getDimSize(1) : M;

    // Trace forward from rsqrtGen:
    // Optional collapse_shape/expand_shape + optional broadcast -> mulNorm(x/diff, rsqrt)
    if (!rsqrtGen.getResult(0).hasOneUse()) continue;
    Value rsqrtOut = rsqrtGen.getResult(0);
    Operation *rsqrtConsumer = *rsqrtOut.getUsers().begin();
    if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(rsqrtConsumer)) {
      if (!rsqrtConsumer->getResult(0).hasOneUse()) continue;
      rsqrtOut = rsqrtConsumer->getResult(0);
      rsqrtConsumer = *rsqrtOut.getUsers().begin();
    }
    linalg::GenericOp rsqrtBcast = nullptr;
    if (auto bg = dyn_cast<linalg::GenericOp>(rsqrtConsumer)) {
      if (bg.getNumDpsInputs() == 1 && bg.getNumReductionLoops() == 0 &&
          llvm::all_of(bg.getRegion().front(),
                       [](Operation &o) { return isa<linalg::YieldOp>(o); })) {
        rsqrtBcast = bg;
        if (!bg.getResult(0).hasOneUse()) continue;
        rsqrtOut = bg.getResult(0);
        rsqrtConsumer = *rsqrtOut.getUsers().begin();
      }
    }
    auto mulNormGen = dyn_cast<linalg::GenericOp>(rsqrtConsumer);
    if (!mulNormGen || mulNormGen.getNumDpsInputs() != 2) {
      continue;
    }
    bool isMulNorm = llvm::all_of(mulNormGen.getRegion().front(), [](Operation &o) {
      return isa<arith::MulFOp, linalg::YieldOp>(o);
    });
    if (!isMulNorm) continue;

    Value curNorm = mulNormGen.getResult(0);
    linalg::GenericOp truncNormGen = nullptr;
    if (curNorm.hasOneUse()) {
      if (auto tg = dyn_cast<linalg::GenericOp>(*curNorm.getUsers().begin())) {
        if (isPureTruncF32ToBF16(tg)) {
          truncNormGen = tg;
          curNorm = tg.getResult(0);
        }
      }
    }

    Value finalVal = curNorm;
    Value gammaCand, betaCand;
    bool hasNormW = false;
    if (curNorm.hasOneUse()) {
      if (auto mulGammaGen =
              dyn_cast<linalg::GenericOp>(*curNorm.getUsers().begin())) {
        if (mulGammaGen.getNumDpsInputs() == 2 &&
            mulGammaGen.getNumReductionLoops() == 0 &&
            llvm::all_of(mulGammaGen.getRegion().front(), [](Operation &o) {
              return isa<arith::MulFOp, arith::ExtFOp, arith::TruncFOp,
                         linalg::YieldOp>(o);
            })) {
          Value gCand = (mulGammaGen.getDpsInputOperand(0)->get() == curNorm)
                            ? mulGammaGen.getDpsInputOperand(1)->get()
                            : mulGammaGen.getDpsInputOperand(0)->get();
          if (auto gExt =
                  dyn_cast_or_null<linalg::GenericOp>(gCand.getDefiningOp())) {
            if (gExt.getNumDpsInputs() == 1 &&
                llvm::all_of(gExt.getRegion().front(), [](Operation &o) {
                  return isa<arith::ExtFOp, linalg::YieldOp>(o);
                })) {
              gCand = gExt.getDpsInputOperand(0)->get();
            }
          }
          auto gTy = dyn_cast<RankedTensorType>(gCand.getType());
          if (gTy && gTy.getRank() == 1 && gTy.getDimSize(0) == K &&
              gTy.getElementType().isBF16()) {
            hasNormW = true;
            gammaCand = gCand;
            finalVal = mulGammaGen.getResult(0);
            if (finalVal.hasOneUse()) {
              if (auto tg =
                      dyn_cast<linalg::GenericOp>(*finalVal.getUsers().begin());
                  tg && isPureTruncF32ToBF16(tg)) {
                finalVal = tg.getResult(0);
              }
            }
            if (isLayerNorm && finalVal.hasOneUse()) {
              if (auto betaGen =
                      dyn_cast<linalg::GenericOp>(*finalVal.getUsers().begin())) {
                if (is1DBiasAdd(betaGen, finalVal, K, betaCand)) {
                  auto bt = cast<RankedTensorType>(betaCand.getType());
                  if (bt.getRank() > 1) {
                    OpBuilder bTmp(betaGen);
                    SmallVector<ReassociationIndices> re(1);
                    for (int64_t dIdx = 0; dIdx < bt.getRank(); ++dIdx) {
                      re[0].push_back(dIdx);
                    }
                    betaCand = tensor::CollapseShapeOp::create(
                                   bTmp, betaGen->getLoc(),
                                   RankedTensorType::get({K}, bt.getElementType()),
                                   betaCand, re)
                                   .getResult();
                  }
                  finalVal = betaGen.getResult(0);
                }
              }
            }
          }
        }
      }
    }

    auto finalNormTy = dyn_cast<RankedTensorType>(finalVal.getType());
    if (!finalNormTy || !finalNormTy.getElementType().isBF16() ||
        finalNormTy.getShape() != xTy.getShape()) {
      continue;
    }

    // Match optional AdaLN / AdaRMS modulation:
    //   y *= (ada_add_one ? 1 + ada_scale : ada_scale), y += ada_shift
    Value adaScaleRaw, adaShiftRaw;
    int adaBroadcast = 0;
    bool adaBroadcastLocked = false;
    bool adaAddOne = true;
    if (finalVal.hasOneUse()) {
      if (auto mulAda =
              dyn_cast<linalg::GenericOp>(*finalVal.getUsers().begin())) {
        if (mulAda.getNumDpsInputs() == 2 &&
            mulAda.getNumReductionLoops() == 0 &&
            llvm::all_of(mulAda.getRegion().front(), [](Operation &o) {
              return isa<arith::MulFOp, linalg::YieldOp>(o);
            })) {
          Value sCand = (mulAda.getDpsInputOperand(0)->get() == finalVal)
                            ? mulAda.getDpsInputOperand(1)->get()
                            : mulAda.getDpsInputOperand(0)->get();
          OpBuilder bTmp(mulAda);
          int scBcast = 0;
          bool scAddOne = false;
          Value unwrapped = unwrapAdaBroadcastMod(
              bTmp, mulAda.getLoc(), sCand, B, S, K, scBcast, scAddOne);
          if (unwrapped) {
            adaScaleRaw = unwrapped;
            adaBroadcast = scBcast;
            adaBroadcastLocked = true;
            adaAddOne = scAddOne;
            finalVal = mulAda.getResult(0);
          }
        }
      }
    }
    if (finalVal.hasOneUse()) {
      if (auto addSh =
              dyn_cast<linalg::GenericOp>(*finalVal.getUsers().begin())) {
        if (addSh.getNumDpsInputs() == 2 &&
            addSh.getNumReductionLoops() == 0 &&
            llvm::all_of(addSh.getRegion().front(), [](Operation &o) {
              return isa<arith::AddFOp, linalg::YieldOp>(o);
            })) {
          Value shCand = (addSh.getDpsInputOperand(0)->get() == finalVal)
                             ? addSh.getDpsInputOperand(1)->get()
                             : addSh.getDpsInputOperand(0)->get();
          OpBuilder bTmp(addSh);
          int shBcast = 0;
          bool dummyAddOne = false;
          Value unwrapped = unwrapAdaBroadcastMod(
              bTmp, addSh.getLoc(), shCand, B, S, K, shBcast, dummyAddOne);
          if (unwrapped && !dummyAddOne &&
              (!adaBroadcastLocked || shBcast == adaBroadcast)) {
            adaShiftRaw = unwrapped;
            adaBroadcast = shBcast;
            adaBroadcastLocked = true;
            finalVal = addSh.getResult(0);
          }
        }
      }
    }

    if (!hasNormW && !adaScaleRaw && !adaShiftRaw) {
      continue;
    }

    auto finalTy = dyn_cast<RankedTensorType>(finalVal.getType());
    if (!finalTy || !finalTy.getElementType().isBF16() ||
        finalTy.getShape() != xTy.getShape()) {
      continue;
    }

    // Check optional upstream residual add: xBF16 = addf(resA, resB)
    // and optional gated residual: resB = mulf(x_raw, res_gate)
    Value resA, resB, resGateRaw;
    linalg::GenericOp resAddOp = nullptr;
    bool resOutNeeded = false;
    bool hasResGate = false;
    if (!sqCollapse) {
      if (auto ag = dyn_cast_or_null<linalg::GenericOp>(xBF16.getDefiningOp())) {
      if (ag.getNumDpsInputs() == 2 && ag.getNumReductionLoops() == 0) {
        auto maps = ag.getIndexingMapsArray();
        bool idMaps = maps.size() == 3 && maps[0].isIdentity() &&
                      maps[1].isIdentity() && maps[2].isIdentity();
        bool onlyAdd = llvm::all_of(ag.getRegion().front(), [](Operation &o) {
          return isa<arith::AddFOp, linalg::YieldOp>(o);
        });
        if (idMaps && onlyAdd) {
          auto t0 = dyn_cast<RankedTensorType>(ag.getDpsInputOperand(0)->get().getType());
          auto t1 = dyn_cast<RankedTensorType>(ag.getDpsInputOperand(1)->get().getType());
          if (t0 && t1 && t0.getShape() == xTy.getShape() &&
              t1.getShape() == xTy.getShape() &&
              t0.getElementType().isBF16() && t1.getElementType().isBF16()) {
            resAddOp = ag;
            resA = ag.getDpsInputOperand(0)->get();
            resB = ag.getDpsInputOperand(1)->get();
            Operation *anchorCandidate = finalVal.getDefiningOp();
            bool hasPreAnchorExtUse = false;
            for (Operation *u : xBF16.getUsers()) {
              if (u != extGen.getOperation() && u != sqGen.getOperation() &&
                  u != mulNormGen.getOperation() && u != diffGen.getOperation() &&
                  u != meanSumOp) {
                if (!anchorCandidate ||
                    u->getBlock() != anchorCandidate->getBlock() ||
                    !anchorCandidate->isBeforeInBlock(u)) {
                  hasPreAnchorExtUse = true;
                  break;
                }
                resOutNeeded = true;
              }
            }
            if (hasPreAnchorExtUse) {
              resAddOp = nullptr;
              resOutNeeded = false;
            } else {
              // Check gated residual on resB (or resA)
              auto checkGate = [&](Value gatedCand, Value residCand) -> bool {
                auto mg = dyn_cast_or_null<linalg::GenericOp>(
                    gatedCand.getDefiningOp());
                if (!mg || mg.getNumDpsInputs() != 2 ||
                    mg.getNumReductionLoops() != 0 ||
                    !llvm::all_of(mg.getRegion().front(), [](Operation &o) {
                      return isa<arith::MulFOp, linalg::YieldOp>(o);
                    })) {
                  return false;
                }
                Value i0 = mg.getDpsInputOperand(0)->get();
                Value i1 = mg.getDpsInputOperand(1)->get();
                auto tryOrder = [&](Value xC, Value gC) -> bool {
                  auto xt = dyn_cast<RankedTensorType>(xC.getType());
                  if (!xt || xt.getShape() != xTy.getShape() ||
                      !xt.getElementType().isBF16()) {
                    return false;
                  }
                  OpBuilder bTmp(ag);
                  int gBcast = 0;
                  bool gAddOne = false;
                  Value gUn = unwrapAdaBroadcastMod(bTmp, ag.getLoc(), gC, B, S,
                                                    K, gBcast, gAddOne);
                  if (!gUn || gAddOne ||
                      (adaBroadcastLocked && gBcast != adaBroadcast)) {
                    return false;
                  }
                  hasResGate = true;
                  resGateRaw = gUn;
                  adaBroadcast = gBcast;
                  adaBroadcastLocked = true;
                  resA = xC;
                  resB = residCand;
                  return true;
                };
                return tryOrder(i0, i1) || tryOrder(i1, i0);
              };
          if (!checkGate(resB, resA)) (void)checkGate(resA, resB);
            }
          }
        }
      }
    }
    }

    Operation *anchorOp = finalVal.getDefiningOp();
    OpBuilder builder(anchorOp);
    Location loc = anchorOp->getLoc();
    Value xNormBF16 = sqCollapse
        ? tensor::CollapseShapeOp::create(builder, loc, xTy, xBF16,
                                          sqCollapse.getReassociationIndices())
              .getResult()
        : xBF16;
    auto x2dTy = RankedTensorType::get({M, K}, builder.getBF16Type());
    bool useUnifiedAdaKernel =
        hasResGate || adaScaleRaw || adaShiftRaw || !hasNormW;

    SmallVector<Value> inputs;
    std::string spec;
    if (!useUnifiedAdaKernel) {
      if (resAddOp) {
        inputs.push_back(collapseRank3BatchTo2D(builder, loc, resA));
        inputs.push_back(collapseRank3BatchTo2D(builder, loc, resB));
      } else {
        inputs.push_back(collapseRank3BatchTo2D(builder, loc, xNormBF16));
      }
      inputs.push_back(gammaCand);
      if (isLayerNorm && betaCand) {
        inputs.push_back(betaCand);
      }
      spec = std::string(isLayerNorm ? "laser_fused_layernorm_quant_sm120"
                                     : "laser_fused_residual_rmsnorm_quant_sm120") +
             "|M=" + std::to_string(M) + ",K=" + std::to_string(K) +
             ",eps=" + encodeF32(epsVal) +
             ",precision=bf16,sf_layout=swizzled_128x4,global_scale=1.0,"
             "has_residual=" + (resAddOp ? "1" : "0");
      if (isLayerNorm) {
        spec += std::string(",has_bias=") + (betaCand ? "1" : "0");
      }
      spec += ",quant_out=0";
    } else {
      // Exact ABI input order for laser_fused_norm_ada_quant_sm120:
      // [x, (residual), (res_gate), (norm_w), (beta), (ada_scale), (ada_shift)]
      Value scBase = adaScaleRaw, shBase = adaShiftRaw, rgBase = resGateRaw;
      int64_t scOff = 0, shOff = 0, rgOff = 0;
      int64_t scStride = 0, shStride = 0, rgStride = 0;
      SmallVector<Operation *, 8> candsSc, candsSh, candsRg;
      if (adaScaleRaw) {
        peelAdaCondSlice(adaScaleRaw, adaBroadcast, K, scBase, scOff, scStride,
                         candsSc);
      }
      if (adaShiftRaw) {
        peelAdaCondSlice(adaShiftRaw, adaBroadcast, K, shBase, shOff, shStride,
                         candsSh);
      }
      if (hasResGate) {
        peelAdaCondSlice(resGateRaw, adaBroadcast, K, rgBase, rgOff, rgStride,
                         candsRg);
      }
      int64_t adaStride = 0;
      if (adaBroadcast != 1) {
        int64_t commonStride = 0;
        bool strideConflict = false;
        auto checkStride = [&](bool present, int64_t st) {
          if (!present) return;
          if (commonStride == 0) commonStride = st;
          else if (commonStride != st) strideConflict = true;
        };
        checkStride(static_cast<bool>(adaScaleRaw), scStride);
        checkStride(static_cast<bool>(adaShiftRaw), shStride);
        checkStride(hasResGate, rgStride);
        if (strideConflict) {
          scBase = adaScaleRaw; scOff = 0; candsSc.clear();
          shBase = adaShiftRaw; shOff = 0; candsSh.clear();
          rgBase = resGateRaw; rgOff = 0; candsRg.clear();
        } else {
          adaStride = commonStride;
        }
      }
      allDeadAdaSliceOps.append(candsSc.begin(), candsSc.end());
      allDeadAdaSliceOps.append(candsSh.begin(), candsSh.end());
      allDeadAdaSliceOps.append(candsRg.begin(), candsRg.end());

      if (resAddOp) {
        inputs.push_back(collapseRank3BatchTo2D(builder, loc, resA));
        inputs.push_back(collapseRank3BatchTo2D(builder, loc, resB));
      } else {
        inputs.push_back(collapseRank3BatchTo2D(builder, loc, xNormBF16));
      }
      if (hasResGate) inputs.push_back(rgBase);
      if (hasNormW) inputs.push_back(gammaCand);
      if (isLayerNorm && betaCand) inputs.push_back(betaCand);
      if (adaScaleRaw) inputs.push_back(scBase);
      if (adaShiftRaw) inputs.push_back(shBase);

      spec = "laser_fused_norm_ada_quant_sm120|M=" + std::to_string(M) +
             ",K=" + std::to_string(K) + ",eps=" + encodeF32(epsVal) +
             ",precision=bf16,sf_layout=swizzled_128x4,global_scale=1.0" +
             ",has_residual=" + (resAddOp ? "1" : "0") +
             ",has_res_gate=" + (hasResGate ? "1" : "0") +
             ",has_norm_w=" + (hasNormW ? "1" : "0") +
             ",has_bias=" + ((isLayerNorm && betaCand) ? "1" : "0") +
             ",has_ada_scale=" + (adaScaleRaw ? "1" : "0") +
             ",has_ada_shift=" + (adaShiftRaw ? "1" : "0") +
             ",ada_add_one=" + (adaAddOne ? "1" : "0") +
             ",ada_broadcast=" + std::to_string(adaBroadcast) +
             ",batch=" + std::to_string(B) + ",seq_len=" + std::to_string(S) +
             (isLayerNorm ? ",tile_config=1" : ",tile_config=0") +
             ",quant_out=0";
      if (scOff > 0 || shOff > 0 || rgOff > 0) {
        spec += ",offsets=" + std::to_string(scOff) + "x" +
                std::to_string(shOff) + "x" + std::to_string(rgOff);
      }
      if (adaStride > K) {
        spec += ",shape=" + std::to_string(adaStride);
      }
    }

    SmallVector<Type> outTys{x2dTy};
    if (resAddOp && resOutNeeded) {
      outTys.push_back(x2dTy);
    }

    int32_t ch = 2;
    if (auto l = anchorOp->getAttrOfType<Sched::LaneKindAttr>("laser.lane")) {
      ch = laneToChannelId(l.getValue());
    }
    auto callOp = emitFlowCmdCall(moduleOp, anchorOp, builder, loc, spec, ch,
                                  enablePdl, inputs, outTys, cmdCounter);
    Value yRep = (xTy.getRank() == 3)
                     ? expand2DToRank3Batch(builder, loc, callOp.getResult(0),
                                            xTy.getDimSize(0))
                     : callOp.getResult(0);
    finalVal.replaceAllUsesWith(yRep);
    if (resAddOp && resOutNeeded) {
      Value resRep =
          (xTy.getRank() == 3)
              ? expand2DToRank3Batch(builder, loc, callOp.getResult(1),
                                     xTy.getDimSize(0))
              : callOp.getResult(1);
      xBF16.replaceUsesWithIf(resRep, [&](OpOperand &use) {
        Operation *u = use.getOwner();
        return u != extGen.getOperation() && u != sqGen.getOperation() &&
               u != mulNormGen.getOperation() && u != diffGen.getOperation() &&
               u != meanSumOp && u != callOp.getOperation();
      });
    }
    lowered++;
  }
  bool adaErased = true;
  while (adaErased) {
    adaErased = false;
    for (size_t idx = 0; idx < allDeadAdaSliceOps.size(); ++idx) {
      Operation *d = allDeadAdaSliceOps[idx];
      if (d && d->use_empty()) {
        d->erase();
        allDeadAdaSliceOps[idx] = nullptr;
        adaErased = true;
      }
    }
  }
  return lowered;
}

static bool extractContigHalfSlicesFromPacked(
    Value a, Value b, Value &outPacked2D, int64_t &outM, int64_t &outN,
    SmallVectorImpl<Operation *> *deadSliceOps) {
  auto stripExpand = [&](Value v) -> Value {
    if (auto exp = dyn_cast_or_null<tensor::ExpandShapeOp>(v.getDefiningOp())) {
      auto inTy = dyn_cast<RankedTensorType>(exp.getSrc().getType());
      auto outTy = dyn_cast<RankedTensorType>(exp.getResult().getType());
      if (inTy && outTy && inTy.getRank() == 2 && outTy.getRank() == 3 &&
          inTy.getDimSize(1) == outTy.getDimSize(2)) {
        if (deadSliceOps) deadSliceOps->push_back(exp);
        return exp.getSrc();
      }
    }
    return v;
  };
  auto sa = dyn_cast_or_null<tensor::ExtractSliceOp>(stripExpand(a).getDefiningOp());
  auto sb = dyn_cast_or_null<tensor::ExtractSliceOp>(stripExpand(b).getDefiningOp());
  if (!sa || !sb || sa.getSource() != sb.getSource()) return false;
  if (deadSliceOps) {
    deadSliceOps->push_back(sa);
    deadSliceOps->push_back(sb);
  }
  auto srcTy = dyn_cast<RankedTensorType>(sa.getSource().getType());
  auto aTy = dyn_cast<RankedTensorType>(sa.getResult().getType());
  auto bTy = dyn_cast<RankedTensorType>(sb.getResult().getType());
  if (!srcTy || !aTy || !bTy || !srcTy.hasStaticShape() ||
      aTy.getShape() != bTy.getShape() ||
      (srcTy.getRank() != 2 && srcTy.getRank() != 3) ||
      (aTy.getRank() != 2 && aTy.getRank() != 3)) {
    return false;
  }
  int sr = static_cast<int>(srcTy.getRank());
  int ar = static_cast<int>(aTy.getRank());
  int64_t N = aTy.getDimSize(ar - 1);
  if (srcTy.getDimSize(sr - 1) != 2 * N) return false;
  auto offA = sa.getStaticOffsets(), szA = sa.getStaticSizes();
  auto offB = sb.getStaticOffsets(), szB = sb.getStaticSizes();
  if (static_cast<int>(offA.size()) != sr ||
      static_cast<int>(offB.size()) != sr ||
      static_cast<int>(szA.size()) != sr ||
      static_cast<int>(szB.size()) != sr) {
    return false;
  }
  if (offA[sr - 1] != 0 || offB[sr - 1] != N ||
      szA[sr - 1] != N || szB[sr - 1] != N) {
    return false;
  }
  outN = N;
  outM = aTy.getNumElements() / N;
  outPacked2D = stripExpand(sa.getSource());
  return true;
}

static int64_t lowerRemainingSiluMulAndGeluOps(mlir::ModuleOp moduleOp,
                                               bool enablePdl,
                                               int64_t &cmdCounter) {
  SmallVector<linalg::GenericOp> candidates;
  moduleOp.walk([&](linalg::GenericOp gen) {
    if (!gen->getParentOfType<IREE::Util::InitializerOp>()) {
      candidates.push_back(gen);
    }
  });
  int64_t lowered = 0;
  for (linalg::GenericOp gen : candidates) {
    if (!gen || gen.use_empty()) continue;
    // Check SiLU(gate) * up OR GeGLU(gate) * up (including pre-packed gate_up)
    Value inA, inB;
    if (isBinaryElementwiseMul(gen, inA, inB)) {
      auto checkSiluSrc = [&](Value siluV, Value upV) -> bool {
        auto mulSig = dyn_cast_or_null<linalg::GenericOp>(siluV.getDefiningOp());
        if (!mulSig || mulSig.getNumDpsInputs() != 2 || !siluV.hasOneUse()) {
          return false;
        }
        Value m0 = mulSig.getDpsInputOperand(0)->get();
        Value m1 = mulSig.getDpsInputOperand(1)->get();
        auto trySig = [&](Value sigCand, Value gateCand) -> bool {
          auto sg = dyn_cast_or_null<linalg::GenericOp>(sigCand.getDefiningOp());
          if (!sg || sg.getNumDpsInputs() != 1 ||
              sg.getDpsInputOperand(0)->get() != gateCand) {
            return false;
          }
          bool hasNeg = false, hasExp = false, hasAdd = false, hasDiv = false;
          for (Operation &o : sg.getRegion().front()) {
            if (isa<arith::NegFOp>(o)) hasNeg = true;
            else if (isa<math::ExpOp>(o)) hasExp = true;
            else if (isa<arith::AddFOp>(o)) hasAdd = true;
            else if (isa<arith::DivFOp>(o)) hasDiv = true;
            else if (!isa<linalg::YieldOp>(o)) return false;
          }
          if (!(hasNeg && hasExp && hasAdd && hasDiv)) return false;
          auto gTy = dyn_cast<RankedTensorType>(gateCand.getType());
          auto uTy = dyn_cast<RankedTensorType>(upV.getType());
          if (!gTy || !uTy || gTy.getShape() != uTy.getShape() ||
              !gTy.getElementType().isBF16() ||
              (gTy.getRank() != 2 && gTy.getRank() != 3)) {
            return false;
          }
          int64_t N = gTy.getDimSize(gTy.getRank() - 1);
          int64_t M = gTy.getNumElements() / N;
          OpBuilder builder(gen);
          Location loc = gen.getLoc();
          Value packedSrc;
          int64_t packM = 0, packN = 0;
          SmallVector<Operation *> deadSlices;
          SmallVector<Value> actIns;
          if (extractContigHalfSlicesFromPacked(gateCand, upV, packedSrc, packM,
                                                packN, &deadSlices) &&
              packM == M && packN == N) {
            actIns.push_back(collapseRank3BatchTo2D(builder, loc, packedSrc));
          } else {
            deadSlices.clear();
            actIns.push_back(collapseRank3BatchTo2D(builder, loc, gateCand));
            actIns.push_back(collapseRank3BatchTo2D(builder, loc, upV));
          }
          auto outTy = RankedTensorType::get({M, N}, builder.getBF16Type());
          std::string spec = "laser_fused_act_quant_sm120|M=" +
                             std::to_string(M) + ",N=" + std::to_string(N) +
                             ",act_kind=0,precision=bf16,"
                             "sf_layout=swizzled_128x4,global_scale=1.0,"
                             "quant_out=0";
          auto callOp = emitFlowCmdCall(moduleOp, gen, builder, loc, spec, 2,
                                        enablePdl, actIns, TypeRange{outTy},
                                        cmdCounter);
          Value rep = (gTy.getRank() == 3)
                          ? expand2DToRank3Batch(builder, loc, callOp.getResult(0),
                                                 gTy.getDimSize(0))
                          : callOp.getResult(0);
          gen.getResult(0).replaceAllUsesWith(rep);
          gen.erase();
          if (mulSig.use_empty()) mulSig.erase();
          if (sg.use_empty()) sg.erase();
          for (Operation *ds : deadSlices) {
            if (ds && ds->use_empty()) ds->erase();
          }
          lowered++;
          return true;
        };
        return trySig(m0, m1) || trySig(m1, m0);
      };
      auto checkGeGluSrc = [&](Value geluV, Value upV) -> bool {
        auto gg = dyn_cast_or_null<linalg::GenericOp>(geluV.getDefiningOp());
        if (!gg || !geluV.hasOneUse() || !matchGeluBody(gg)) return false;
        Value gateCand = gg.getDpsInputOperand(0)->get();
        auto gTy = dyn_cast<RankedTensorType>(gateCand.getType());
        auto uTy = dyn_cast<RankedTensorType>(upV.getType());
        if (!gTy || !uTy || gTy.getShape() != uTy.getShape() ||
            !gTy.getElementType().isBF16() ||
            (gTy.getRank() != 2 && gTy.getRank() != 3)) {
          return false;
        }
        int64_t N = gTy.getDimSize(gTy.getRank() - 1);
        int64_t M = gTy.getNumElements() / N;
        OpBuilder builder(gen);
        Location loc = gen.getLoc();
        Value packedSrc;
        int64_t packM = 0, packN = 0;
        SmallVector<Operation *> deadSlices;
        SmallVector<Value> actIns;
        if (extractContigHalfSlicesFromPacked(gateCand, upV, packedSrc, packM,
                                              packN, &deadSlices) &&
            packM == M && packN == N) {
          actIns.push_back(collapseRank3BatchTo2D(builder, loc, packedSrc));
        } else {
          deadSlices.clear();
          actIns.push_back(collapseRank3BatchTo2D(builder, loc, gateCand));
          actIns.push_back(collapseRank3BatchTo2D(builder, loc, upV));
        }
        auto outTy = RankedTensorType::get({M, N}, builder.getBF16Type());
        std::string spec = "laser_fused_act_quant_sm120|M=" +
                           std::to_string(M) + ",N=" + std::to_string(N) +
                           ",act_kind=2,is_geglu=1,precision=bf16,"
                           "sf_layout=swizzled_128x4,global_scale=1.0,"
                           "quant_out=0";
        auto callOp = emitFlowCmdCall(moduleOp, gen, builder, loc, spec, 2,
                                      enablePdl, actIns, TypeRange{outTy},
                                      cmdCounter);
        Value rep = (gTy.getRank() == 3)
                        ? expand2DToRank3Batch(builder, loc, callOp.getResult(0),
                                               gTy.getDimSize(0))
                        : callOp.getResult(0);
        gen.getResult(0).replaceAllUsesWith(rep);
        gen.erase();
        if (gg.use_empty()) gg.erase();
        for (Operation *ds : deadSlices) {
          if (ds && ds->use_empty()) ds->erase();
        }
        lowered++;
        return true;
      };
      if (checkSiluSrc(inA, inB) || checkSiluSrc(inB, inA) ||
          checkGeGluSrc(inA, inB) || checkGeGluSrc(inB, inA)) {
        continue;
      }
    }

    // Check standalone unary GELU(x)
    if (matchGeluBody(gen)) {
      Value xIn = gen.getDpsInputOperand(0)->get();
      auto xTy = dyn_cast<RankedTensorType>(xIn.getType());
      auto oTy = dyn_cast<RankedTensorType>(gen.getResult(0).getType());
      if (xTy && oTy && xTy.getShape() == oTy.getShape() &&
          xTy.getElementType().isBF16() && oTy.getElementType().isBF16() &&
          (xTy.getRank() == 2 || xTy.getRank() == 3)) {
        int64_t N = xTy.getDimSize(xTy.getRank() - 1);
        int64_t M = xTy.getNumElements() / N;
        OpBuilder builder(gen);
        Location loc = gen.getLoc();
        Value x2d = collapseRank3BatchTo2D(builder, loc, xIn);
        auto outTy = RankedTensorType::get({M, N}, builder.getBF16Type());
        std::string spec = "laser_fused_act_quant_sm120|M=" +
                           std::to_string(M) + ",N=" + std::to_string(N) +
                           ",act_kind=1,precision=bf16,"
                           "sf_layout=swizzled_128x4,global_scale=1.0,"
                           "quant_out=0";
        auto callOp = emitFlowCmdCall(moduleOp, gen, builder, loc, spec, 2,
                                      enablePdl, ValueRange{x2d},
                                      TypeRange{outTy}, cmdCounter);
        Value rep = (xTy.getRank() == 3)
                        ? expand2DToRank3Batch(builder, loc, callOp.getResult(0),
                                               xTy.getDimSize(0))
                        : callOp.getResult(0);
        gen.getResult(0).replaceAllUsesWith(rep);
        gen.erase();
        lowered++;
      }
    }
  }
  return lowered;
}

// Upgrades `laser_fused_*` BF16 producers directly to quant_out=1 when their
// sole consumer is a `qACall` (eliminating the standalone quantizer launch).
static int64_t fuseQuantIntoProducers(mlir::ModuleOp moduleOp, bool enablePdl,
                                      int64_t &cmdCounter) {
  // Prune dead collapse/expand shape ops created prior to QuantizedActivationCache
  // lookups so single-consumer chains are visible to `hasOneUse()`.
  for (int pass = 0; pass < 4; ++pass) {
    SmallVector<Operation *> deadShapes;
    moduleOp.walk([&](Operation *op) {
      if (op->getParentOfType<IREE::Util::InitializerOp>()) return;
      if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(op) &&
          op->use_empty()) {
        deadShapes.push_back(op);
      }
    });
    if (deadShapes.empty()) break;
    for (Operation *op : llvm::reverse(deadShapes)) {
      if (op->use_empty()) op->erase();
    }
  }

  llvm::StringMap<IREE::Flow::FuncOp> funcMap;
  for (auto fn : moduleOp.getOps<IREE::Flow::FuncOp>()) {
    funcMap[fn.getSymName()] = fn;
  }

  // Pack (W_fp8, SFB_128x4) initialized in `util.initializer` into an
  // immutable `nk_tile256` global for `laser_curated_tile_mxfp8_sm120`.
  DenseMap<Operation *, IREE::Util::GlobalStoreOp> initStoresByOp;
  llvm::StringMap<IREE::Util::GlobalStoreOp> initStoreBySym;
  for (auto initOp : moduleOp.getOps<IREE::Util::InitializerOp>()) {
    initOp.walk([&](IREE::Util::GlobalStoreOp st) {
      initStoreBySym[st.getGlobal()] = st;
      initStoresByOp[st.getOperation()] = st;
    });
  }
  DenseMap<std::pair<StringAttr, StringAttr>, IREE::Util::GlobalOp>
      packedTile256Globals;
  int64_t packTileGlobalCtr = 0;
  auto packMxfp8Tile256Global = [&](Value bQ, Value sfb, int64_t gN, int64_t gK,
                                    int32_t ch) -> IREE::Util::GlobalOp {
    auto bLoad = dyn_cast_or_null<IREE::Util::GlobalLoadOp>(bQ.getDefiningOp());
    auto sfLoad =
        dyn_cast_or_null<IREE::Util::GlobalLoadOp>(sfb.getDefiningOp());
    if (!bLoad || !sfLoad) return nullptr;
    auto bSym = bLoad.getGlobalAttr().getAttr();
    auto sfSym = sfLoad.getGlobalAttr().getAttr();
    auto key = std::make_pair(bSym, sfSym);
    if (auto it = packedTile256Globals.find(key);
        it != packedTile256Globals.end()) {
      return it->second;
    }
    auto bSt = initStoreBySym.lookup(bSym.getValue());
    auto sfSt = initStoreBySym.lookup(sfSym.getValue());
    if (!bSt || !sfSt || bSt->getBlock() != sfSt->getBlock()) return nullptr;
    Operation *laterSt = bSt->isBeforeInBlock(sfSt) ? sfSt.getOperation()
                                                    : bSt.getOperation();
    OpBuilder initB(laterSt);
    initB.setInsertionPointAfter(laterSt);
    int64_t packedBytes = (gN / 16) * (gK / 32) * 544;
    auto packedTy = RankedTensorType::get({packedBytes}, initB.getI8Type());
    std::string packSpec = "laser_curated_tile_mxfp8_sm120|M=" +
                           std::to_string(gN) + ",N=0,K=" + std::to_string(gK) +
                           ",sf=nk_tile256";
    auto packCall = emitFlowCmdCall(
        moduleOp, laterSt, initB, laterSt->getLoc(), packSpec, ch, enablePdl,
        ValueRange{bSt.getValue(), sfSt.getValue()}, TypeRange{packedTy},
        cmdCounter);
    funcMap[packCall.getCallee()] =
        moduleOp.lookupSymbol<IREE::Flow::FuncOp>(packCall.getCallee());
    OpBuilder modB(moduleOp.getBodyRegion());
    std::string symName;
    do {
      symName = ("__laser_wq_nk256_post_" + Twine(packTileGlobalCtr++)).str();
    } while (moduleOp.lookupSymbol(symName));
    auto gOp = IREE::Util::GlobalOp::create(modB, laterSt->getLoc(), symName,
                                            /*isMutable=*/false, packedTy);
    SymbolTable::setSymbolVisibility(gOp, SymbolTable::Visibility::Private);
    gOp.createStoreOp(laterSt->getLoc(), packCall.getResult(0), initB);
    packedTile256Globals[key] = gOp;
    return gOp;
  };

  DenseMap<std::tuple<StringAttr, StringAttr, int>, IREE::Util::GlobalOp>
      packedNvfp4TileGlobals;
  auto packNvfp4TileGlobal = [&](Value bQ, Value sfb, int64_t gN, int64_t gK,
                                 int32_t ch, int tcols,
                                 bool isGlu) -> IREE::Util::GlobalOp {
    auto bLoad = dyn_cast_or_null<IREE::Util::GlobalLoadOp>(bQ.getDefiningOp());
    auto sfLoad =
        dyn_cast_or_null<IREE::Util::GlobalLoadOp>(sfb.getDefiningOp());
    if (!bLoad || !sfLoad) return nullptr;
    auto bSym = bLoad.getGlobalAttr().getAttr();
    auto sfSym = sfLoad.getGlobalAttr().getAttr();
    int kindKey = isGlu ? 2561 : tcols;
    auto key = std::make_tuple(bSym, sfSym, kindKey);
    if (auto it = packedNvfp4TileGlobals.find(key);
        it != packedNvfp4TileGlobals.end()) {
      return it->second;
    }
    auto bSt = initStoreBySym.lookup(bSym.getValue());
    auto sfSt = initStoreBySym.lookup(sfSym.getValue());
    if (!bSt || !sfSt || bSt->getBlock() != sfSt->getBlock()) return nullptr;
    Operation *laterSt =
        bSt->isBeforeInBlock(sfSt) ? sfSt.getOperation() : bSt.getOperation();
    OpBuilder initB(laterSt);
    initB.setInsertionPointAfter(laterSt);
    int64_t packedBytes =
        isGlu ? (((gN / 2) / 128) * (gK / 128) * 18432)
              : ((tcols == 128) ? ((gN / 128) * (gK / 128) * 9216)
                                : ((gN / 256) * (gK / 128) * 18432));
    auto packedTy = RankedTensorType::get({packedBytes}, initB.getI8Type());
    std::string packSpec =
        "laser_pack_nvfp4_nk_tile_sm120|M=" + std::to_string(gN) + ",N=0,K=" +
        std::to_string(gK) +
        (tcols == 128 ? ",sf=nk_tile128" : ",sf=nk_tile256") +
        (isGlu ? ",epi=swiglu" : "");
    auto packCall = emitFlowCmdCall(
        moduleOp, laterSt, initB, laterSt->getLoc(), packSpec, ch, enablePdl,
        ValueRange{bSt.getValue(), sfSt.getValue()}, TypeRange{packedTy},
        cmdCounter);
    funcMap[packCall.getCallee()] =
        moduleOp.lookupSymbol<IREE::Flow::FuncOp>(packCall.getCallee());
    OpBuilder modB(moduleOp.getBodyRegion());
    std::string symName;
    do {
      symName =
          ("__laser_wq_nvfp4_tile_post_" + Twine(packTileGlobalCtr++)).str();
    } while (moduleOp.lookupSymbol(symName));
    auto gOp = IREE::Util::GlobalOp::create(modB, laterSt->getLoc(), symName,
                                            /*isMutable=*/false, packedTy);
    SymbolTable::setSymbolVisibility(gOp, SymbolTable::Visibility::Private);
    gOp.createStoreOp(laterSt->getLoc(), packCall.getResult(0), initB);
    packedNvfp4TileGlobals[key] = gOp;
    return gOp;
  };

  // Upgrade eligible non-epilogue `laser_mxfp8_epilogue_gemm_sm120` dispatches
  // (e.g., from sibling QKV/GateUp packing) onto `laser_curated_tile_mxfp8_sm120`.
  SmallVector<IREE::Flow::CallOp> tileMxfp8Candidates;
  moduleOp.walk([&](IREE::Flow::CallOp callOp) {
    if (callOp->getParentOfType<IREE::Util::InitializerOp>()) return;
    auto it = funcMap.find(callOp.getCallee());
    if (it == funcMap.end()) return;
    auto specAttr =
        it->second->getAttrOfType<StringAttr>("laser_hal.kernel_spec");
    if (!specAttr) return;
    StringRef sp = specAttr.getValue();
    if (sp.starts_with("laser_mxfp8_epilogue_gemm_sm120|") &&
        !sp.contains(",N=0,") && sp.contains("mxfp8_in=1") &&
        !sp.contains("epi=") && !sp.contains("has_residual=1") &&
        !sp.contains("dtype_out=f32") && !sp.contains("quant_out=")) {
      tileMxfp8Candidates.push_back(callOp);
    }
  });
  for (IREE::Flow::CallOp cOp : tileMxfp8Candidates) {
    auto fn = funcMap.lookup(cOp.getCallee());
    if (!fn) continue;
    StringRef sp =
        fn->getAttrOfType<StringAttr>("laser_hal.kernel_spec").getValue();
    int64_t gM = parseSpecIntVal(sp, "M=", -1);
    int64_t gN = parseSpecIntVal(sp, "N=", -1);
    int64_t gK = parseSpecIntVal(sp, "K=", -1);
    int64_t hasBias = parseSpecIntVal(sp, "has_bias=", 0);
    if (!(gM > 64 && gN >= 256 && gK >= 128 && (gN % 256) == 0 &&
          (gK % 128) == 0 && (((gM + 159) / 160) * (gN / 128) <= 82))) {
      continue;
    }
    if (cOp.getNumOperands() != (hasBias ? 5u : 4u)) continue;
    int32_t ch = 2;
    if (auto cAttr = fn->getAttrOfType<IntegerAttr>("laser_hal.channel_id")) {
      ch = static_cast<int32_t>(cAttr.getInt());
    }
    auto packedGlobal =
        packMxfp8Tile256Global(cOp.getOperand(1), cOp.getOperand(3), gN, gK, ch);
    if (!packedGlobal) continue;
    OpBuilder b(cOp);
    Value wPacked = packedGlobal.createLoadOp(cOp.getLoc(), b).getLoadedGlobalValue();
    cast<IREE::Util::GlobalLoadOp>(wPacked.getDefiningOp()).setGlobalImmutable(true);
    SmallVector<Value> newIns{cOp.getOperand(0), wPacked, cOp.getOperand(2)};
    if (hasBias) newIns.push_back(cOp.getOperand(4));
    std::string newSpec = "laser_curated_tile_mxfp8_sm120|M=" +
                          std::to_string(gM) + ",N=" + std::to_string(gN) +
                          ",K=" + std::to_string(gK) +
                          ",prec=mxfp8,sf=nk_tile256,mxfp8_in=1" +
                          std::string(hasBias ? ",has_bias=1" : "");
    auto newCall = emitFlowCmdCall(moduleOp, cOp, b, cOp.getLoc(), newSpec, ch,
                                   enablePdl, newIns, cOp.getResultTypes(),
                                   cmdCounter);
    funcMap[newCall.getCallee()] =
        moduleOp.lookupSymbol<IREE::Flow::FuncOp>(newCall.getCallee());
    cOp.replaceAllUsesWith(newCall.getResults());
    cOp.erase();
    if (fn.use_empty()) {
      funcMap.erase(fn.getSymName());
      fn->erase();
    }
  }

  // Upgrade eligible non-epilogue `laser_nvfp4_epilogue_gemm_sm120` dispatches
  // (e.g., from sibling QKV/GateUp packing) onto `laser_curated_tile_nvfp4_sm120`.
  SmallVector<IREE::Flow::CallOp> tileNvfp4Candidates;
  moduleOp.walk([&](IREE::Flow::CallOp callOp) {
    if (callOp->getParentOfType<IREE::Util::InitializerOp>()) return;
    auto it = funcMap.find(callOp.getCallee());
    if (it == funcMap.end()) return;
    auto specAttr =
        it->second->getAttrOfType<StringAttr>("laser_hal.kernel_spec");
    if (!specAttr) return;
    StringRef sp = specAttr.getValue();
    if (sp.starts_with("laser_nvfp4_epilogue_gemm_sm120|") &&
        !sp.contains(",N=0,") && !sp.contains("mxfp8_in=0") &&
        !sp.contains("epi=") && !sp.contains("has_residual=1") &&
        !sp.contains("dtype_out=f32") && !sp.contains("quant_out=")) {
      // Reserve GateUp feeding curated_swiglu_quant_sm120(nvfp4, quant_out=1)
      // for interleaved SwiGLU+NVFP4 fusion below.
      Value res = callOp.getResult(0);
      while (res.hasOneUse()) {
        Operation *u = *res.getUsers().begin();
        if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(u)) {
          res = u->getResult(0);
          continue;
        }
        if (auto actU = dyn_cast<IREE::Flow::CallOp>(u)) {
          if (auto afn = funcMap.lookup(actU.getCallee())) {
            if (auto aSp = afn->getAttrOfType<StringAttr>("laser_hal.kernel_spec")) {
              if (aSp.getValue().starts_with("laser_curated_swiglu_quant_sm120|") &&
                  aSp.getValue().contains("precision=nvfp4") &&
                  aSp.getValue().contains("quant_out=1")) {
                return;
              }
            }
          }
        }
        break;
      }
      tileNvfp4Candidates.push_back(callOp);
    }
  });
  for (IREE::Flow::CallOp cOp : tileNvfp4Candidates) {
    auto fn = funcMap.lookup(cOp.getCallee());
    if (!fn) continue;
    StringRef sp =
        fn->getAttrOfType<StringAttr>("laser_hal.kernel_spec").getValue();
    int64_t gM = parseSpecIntVal(sp, "M=", -1);
    int64_t gN = parseSpecIntVal(sp, "N=", -1);
    int64_t gK = parseSpecIntVal(sp, "K=", -1);
    int64_t hasBias = parseSpecIntVal(sp, "has_bias=", 0);
    if (cOp.getNumOperands() != (hasBias ? 5u : 4u)) continue;
    if (hasBias && cOp.getOperand(4).getDefiningOp<tensor::ExtractSliceOp>()) {
      continue;
    }
    bool fit256 =
        (gM >= 1 && gN >= 256 && gK >= 128 && (gN % 256) == 0 &&
         (gK % 128) == 0 &&
         ((((gM + 127) / 128) * (gN / 256) <= 82) ||
          (gM <= 192 && (gN / 256) <= 82)));
    bool fit128 =
        !fit256 && (gM >= 1 && gN >= 128 && gK >= 128 && (gN % 128) == 0 &&
                    (gK % 128) == 0 && (((gM + 159) / 160) * (gN / 128) <= 82));
    if (!fit256 && !fit128) continue;
    int tcols = fit256 ? 256 : 128;
    int32_t ch = 2;
    if (auto cAttr = fn->getAttrOfType<IntegerAttr>("laser_hal.channel_id")) {
      ch = static_cast<int32_t>(cAttr.getInt());
    }
    auto packedGlobal = packNvfp4TileGlobal(
        cOp.getOperand(1), cOp.getOperand(3), gN, gK, ch, tcols, false);
    if (!packedGlobal) continue;
    OpBuilder b(cOp);
    Value wPacked =
        packedGlobal.createLoadOp(cOp.getLoc(), b).getLoadedGlobalValue();
    cast<IREE::Util::GlobalLoadOp>(wPacked.getDefiningOp())
        .setGlobalImmutable(true);
    SmallVector<Value> newIns{cOp.getOperand(0), wPacked, cOp.getOperand(2)};
    if (hasBias) newIns.push_back(cOp.getOperand(4));
    std::string newSpec =
        "laser_curated_tile_nvfp4_sm120|M=" + std::to_string(gM) +
        ",N=" + std::to_string(gN) + ",K=" + std::to_string(gK) +
        ",prec=nvfp4,sf=" + std::string(tcols == 128 ? "nk_tile128" : "nk_tile256") +
        std::string(hasBias ? ",has_bias=1" : "");
    auto newCall = emitFlowCmdCall(moduleOp, cOp, b, cOp.getLoc(), newSpec, ch,
                                   enablePdl, newIns, cOp.getResultTypes(),
                                   cmdCounter);
    funcMap[newCall.getCallee()] =
        moduleOp.lookupSymbol<IREE::Flow::FuncOp>(newCall.getCallee());
    cOp.replaceAllUsesWith(newCall.getResults());
    cOp.erase();
    if (fn.use_empty()) {
      funcMap.erase(fn.getSymName());
      fn->erase();
    }
  }

  SmallVector<IREE::Flow::CallOp> qACalls;
  moduleOp.walk([&](IREE::Flow::CallOp callOp) {
    if (callOp->getParentOfType<IREE::Util::InitializerOp>()) return;
    auto it = funcMap.find(callOp.getCallee());
    if (it == funcMap.end()) return;
    auto specAttr =
        it->second->getAttrOfType<StringAttr>("laser_hal.kernel_spec");
    if (!specAttr) return;
    StringRef sp = specAttr.getValue();
    if (sp.contains(",N=0,") && callOp.getNumOperands() == 1 &&
        callOp.getNumResults() == 2) {
      qACalls.push_back(callOp);
    }
  });

  int64_t fused = 0;
  for (IREE::Flow::CallOp qCall : qACalls) {
    if (!qCall || qCall.use_empty()) continue;
    auto qSpec =
        funcMap[qCall.getCallee()]->getAttrOfType<StringAttr>("laser_hal.kernel_spec").getValue();
    bool isNvfp4 = qSpec.contains("prec=nvfp4");

    // Trace input through single-use collapse/expand back to producer flow.call.
    Value cur = qCall.getOperand(0);
    SmallVector<Operation *> shapeOps;
    while (cur && cur.hasOneUse()) {
      if (auto col = dyn_cast_or_null<tensor::CollapseShapeOp>(cur.getDefiningOp())) {
        shapeOps.push_back(col);
        cur = col.getSrc();
      } else if (auto exp = dyn_cast_or_null<tensor::ExpandShapeOp>(cur.getDefiningOp())) {
        shapeOps.push_back(exp);
        cur = exp.getSrc();
      } else {
        break;
      }
    }
    auto prodCall = dyn_cast_or_null<IREE::Flow::CallOp>(cur.getDefiningOp());
    if (!prodCall || !cur.hasOneUse()) continue;
    if (cast<OpResult>(cur).getResultNumber() != 0) continue;
    auto pIt = funcMap.find(prodCall.getCallee());
    if (pIt == funcMap.end()) continue;
    StringRef pSpec =
        pIt->second->getAttrOfType<StringAttr>("laser_hal.kernel_spec").getValue();
    if (isNvfp4 && pSpec.starts_with("laser_nvfp4_epilogue_gemm_sm120") &&
        !pSpec.contains(",N=0,") && !pSpec.contains("mxfp8_in=0") &&
        !pSpec.contains("quant_out=") && !pSpec.contains("has_residual=1") &&
        !pSpec.contains("dtype_out=f32") &&
        (!pSpec.contains("epi=") || pSpec.contains("epi=gelu") ||
         pSpec.contains("epi=silu"))) {
      int64_t gM = parseSpecIntVal(pSpec, "M=", -1);
      int64_t gN = parseSpecIntVal(pSpec, "N=", -1);
      int64_t gK = parseSpecIntVal(pSpec, "K=", -1);
      int64_t hasBias = parseSpecIntVal(pSpec, "has_bias=", 0);
      if (gM > 64 && gN >= 32 && gK >= 64 && (gN % 32) == 0 && (gK % 64) == 0) {
        std::string epiTok =
            pSpec.contains("epi=gelu")
                ? "gelu"
                : (pSpec.contains("epi=silu") ? "silu" : "none");
        bool canTile256Gelu =
            (epiTok == "gelu" && gN >= 256 && gK >= 128 && (gN % 256) == 0 &&
             (gK % 128) == 0 &&
             ((((gM + 127) / 128) * (gN / 256) <= 82) ||
              (gM <= 192 && (gN / 256) <= 82)) &&
             prodCall.getNumOperands() == (hasBias ? 5u : 4u) &&
             (!hasBias ||
              !prodCall.getOperand(4).getDefiningOp<tensor::ExtractSliceOp>()));
        int32_t ch = 2;
        if (auto cAttr =
                pIt->second->getAttrOfType<IntegerAttr>("laser_hal.channel_id")) {
          ch = static_cast<int32_t>(cAttr.getInt());
        }
        IREE::Util::GlobalOp packedTileGelu =
            canTile256Gelu
                ? packNvfp4TileGlobal(prodCall.getOperand(1),
                                      prodCall.getOperand(3), gN, gK, ch, 256,
                                      false)
                : nullptr;
        SmallVector<Type> newOutTys{qCall.getResult(0).getType(),
                                    qCall.getResult(1).getType()};
        OpBuilder builder(prodCall);
        IREE::Flow::CallOp newProd;
        if (packedTileGelu) {
          Value wPacked =
              packedTileGelu.createLoadOp(prodCall.getLoc(), builder)
                  .getLoadedGlobalValue();
          cast<IREE::Util::GlobalLoadOp>(wPacked.getDefiningOp())
              .setGlobalImmutable(true);
          SmallVector<Value> newIns{prodCall.getOperand(0), wPacked,
                                    prodCall.getOperand(2)};
          if (hasBias) newIns.push_back(prodCall.getOperand(4));
          std::string newSpec =
              "laser_curated_tile_nvfp4_sm120|M=" + std::to_string(gM) +
              ",N=" + std::to_string(gN) + ",K=" + std::to_string(gK) +
              ",prec=nvfp4,sf=nk_tile256" +
              std::string(hasBias ? ",has_bias=1" : "") +
              ",epi=gelu,quant_out=nvfp4" +
              (pSpec.contains("op_kind=erf") ? ",op_kind=erf" : "");
          newProd = emitFlowCmdCall(moduleOp, prodCall, builder,
                                    prodCall.getLoc(), newSpec, ch, enablePdl,
                                    newIns, newOutTys, cmdCounter);
        } else {
          std::string newSpec =
              "laser_cutlass_nvfp4_gelu_fp4out_sm120|M=" + std::to_string(gM) +
              ",N=" + std::to_string(gN) + ",K=" + std::to_string(gK) +
              ",prec=nvfp4,sf=swizzled_128x4" +
              std::string(hasBias ? ",has_bias=1" : "") + ",epi=" + epiTok +
              ",quant_out=2";
          newProd = emitFlowCmdCall(
              moduleOp, prodCall, builder, prodCall.getLoc(), newSpec, ch,
              enablePdl, prodCall.getOperands(), newOutTys, cmdCounter);
        }
        funcMap[newProd.getCallee()] =
            moduleOp.lookupSymbol<IREE::Flow::FuncOp>(newProd.getCallee());
        qCall.getResult(0).replaceAllUsesWith(newProd.getResult(0));
        qCall.getResult(1).replaceAllUsesWith(newProd.getResult(1));
        qCall.erase();
        for (Operation *so : shapeOps) {
          if (so->use_empty()) so->erase();
        }
        if (prodCall.use_empty()) {
          auto oldSym = prodCall.getCallee();
          prodCall.erase();
          if (auto oldFn = funcMap.lookup(oldSym); oldFn && oldFn->use_empty()) {
            oldFn->erase();
          }
        }
        fused++;
        continue;
      }
    }
    bool isMxfp8Q = !isNvfp4 && (qSpec.contains("prec=mxfp8") ||
                                 qSpec.starts_with("laser_mxfp8_"));
    if (isMxfp8Q &&
        pSpec.starts_with("laser_mxfp8_epilogue_gemm_sm120|") &&
        !pSpec.contains(",N=0,") && pSpec.contains("mxfp8_in=1") &&
        pSpec.contains("epi=gelu") && !pSpec.contains("quant_out=") &&
        !pSpec.contains("has_residual=1") && !pSpec.contains("dtype_out=f32")) {
      int64_t gM = parseSpecIntVal(pSpec, "M=", -1);
      int64_t gN = parseSpecIntVal(pSpec, "N=", -1);
      int64_t gK = parseSpecIntVal(pSpec, "K=", -1);
      int64_t hasBias = parseSpecIntVal(pSpec, "has_bias=", 0);
      if (gM > 64 && (gM % 128) == 0 && gN >= 256 && gK >= 128 &&
          gK <= 1024 && (gN % 256) == 0 && (gK % 128) == 0 &&
          (((gM + 159) / 160) * (gN / 256) <= 82) &&
          prodCall.getNumOperands() == (hasBias ? 5u : 4u)) {
        int32_t ch = 2;
        if (auto cAttr =
                pIt->second->getAttrOfType<IntegerAttr>("laser_hal.channel_id")) {
          ch = static_cast<int32_t>(cAttr.getInt());
        }
        if (auto packedGlobal = packMxfp8Tile256Global(
                prodCall.getOperand(1), prodCall.getOperand(3), gN, gK, ch)) {
          OpBuilder builder(prodCall);
          Value wPacked = packedGlobal.createLoadOp(prodCall.getLoc(), builder)
                              .getLoadedGlobalValue();
          cast<IREE::Util::GlobalLoadOp>(wPacked.getDefiningOp())
              .setGlobalImmutable(true);
          SmallVector<Value> newIns{prodCall.getOperand(0), wPacked,
                                    prodCall.getOperand(2)};
          if (hasBias) newIns.push_back(prodCall.getOperand(4));
          std::string newSpec =
              "laser_curated_tile_mxfp8_sm120|M=" + std::to_string(gM) +
              ",N=" + std::to_string(gN) + ",K=" + std::to_string(gK) +
              ",prec=mxfp8,sf=nk_tile256,mxfp8_in=1" +
              std::string(hasBias ? ",has_bias=1" : "") +
              ",epi=gelu,quant_out=mxfp8";
          SmallVector<Type> newOutTys{qCall.getResult(0).getType(),
                                      qCall.getResult(1).getType()};
          auto newProd = emitFlowCmdCall(
              moduleOp, prodCall, builder, prodCall.getLoc(), newSpec, ch,
              enablePdl, newIns, newOutTys, cmdCounter);
          funcMap[newProd.getCallee()] =
              moduleOp.lookupSymbol<IREE::Flow::FuncOp>(newProd.getCallee());
          qCall.getResult(0).replaceAllUsesWith(newProd.getResult(0));
          qCall.getResult(1).replaceAllUsesWith(newProd.getResult(1));
          qCall.erase();
          for (Operation *so : shapeOps) {
            if (so->use_empty()) so->erase();
          }
          if (prodCall.use_empty()) {
            auto oldSym = prodCall.getCallee();
            prodCall.erase();
            if (auto oldFn = funcMap.lookup(oldSym);
                oldFn && oldFn->use_empty()) {
              oldFn->erase();
            }
          }
          fused++;
          continue;
        }
      }
    }
    if (!pSpec.contains("precision=bf16") || !pSpec.contains("quant_out=0")) {
      continue;
    }
    if (!pSpec.starts_with("laser_fused_residual_rmsnorm_quant_sm120") &&
        !pSpec.starts_with("laser_fused_layernorm_quant_sm120") &&
        !pSpec.starts_with("laser_fused_norm_ada_quant_sm120") &&
        !pSpec.starts_with("laser_fused_silu_mul_quant_sm120") &&
        !pSpec.starts_with("laser_fused_gelu_quant_sm120") &&
        !pSpec.starts_with("laser_fused_act_quant_sm120")) {
      continue;
    }

    std::string newSpec = pSpec.str();
    size_t posP = newSpec.find("precision=bf16");
    newSpec.replace(posP, 14, isNvfp4 ? "precision=nvfp4" : "precision=mxfp8");
    size_t posQ = newSpec.find("quant_out=0");
    newSpec.replace(posQ, 11, "quant_out=1");

    // Route quantized norm/activation epilogues to curated SM120 kernels when aligned.
    int64_t qAlign = isNvfp4 ? 16 : 32;
    auto parseDimParam = [&](StringRef sp, StringRef key) -> int64_t {
      size_t p = sp.find(key);
      if (p == StringRef::npos) return -1;
      int64_t v = -1;
      sp.drop_front(p + key.size()).consumeInteger(10, v);
      return v;
    };
    int64_t actN = parseDimParam(pSpec, ",N=");
    int64_t normK = parseDimParam(pSpec, ",K=");
    if ((pSpec.starts_with("laser_fused_silu_mul_quant_sm120") ||
         (pSpec.starts_with("laser_fused_act_quant_sm120") &&
          pSpec.contains("act_kind=0"))) &&
        actN > 0 && (actN % qAlign) == 0) {
      size_t bar = newSpec.find('|');
      newSpec.replace(0, bar, "laser_curated_swiglu_quant_sm120");
    } else if (pSpec.starts_with("laser_fused_act_quant_sm120") &&
               (pSpec.contains("act_kind=2") || pSpec.contains("is_geglu=1")) &&
               actN > 0 && (actN % qAlign) == 0) {
      size_t bar = newSpec.find('|');
      newSpec.replace(0, bar, "laser_curated_geglu_quant_sm120");
    } else if ((pSpec.starts_with("laser_fused_residual_rmsnorm_quant_sm120") ||
                pSpec.starts_with("laser_fused_layernorm_quant_sm120")) &&
               !pSpec.contains("dtype_out=f32") &&
               (!pSpec.contains("has_residual=1") || prodCall.getNumResults() >= 2) &&
               normK > 0 && (normK % 16) == 0) {
      size_t bar = newSpec.find('|');
      newSpec.replace(0, bar, "laser_curated_res_norm_quant_sm120");
    }

    SmallVector<Type> newOutTys{qCall.getResult(0).getType(),
                                qCall.getResult(1).getType()};
    if (prodCall.getNumResults() > 1) {
      for (unsigned r = 1; r < prodCall.getNumResults(); ++r) {
        newOutTys.push_back(prodCall.getResult(r).getType());
      }
    }
    int32_t ch = 2;
    if (auto cAttr = pIt->second->getAttrOfType<IntegerAttr>("laser_hal.channel_id")) {
      ch = static_cast<int32_t>(cAttr.getInt());
    }

    OpBuilder builder(prodCall);
    auto newProd = emitFlowCmdCall(
        moduleOp, prodCall, builder, prodCall.getLoc(), newSpec, ch, enablePdl,
        prodCall.getOperands(), newOutTys, cmdCounter);
    funcMap[newProd.getCallee()] =
        moduleOp.lookupSymbol<IREE::Flow::FuncOp>(newProd.getCallee());

    qCall.getResult(0).replaceAllUsesWith(newProd.getResult(0));
    qCall.getResult(1).replaceAllUsesWith(newProd.getResult(1));
    for (unsigned r = 1; r < prodCall.getNumResults(); ++r) {
      prodCall.getResult(r).replaceAllUsesWith(newProd.getResult(r + 1));
    }
    qCall.erase();
    for (Operation *so : shapeOps) {
      if (so->use_empty()) so->erase();
    }
    if (prodCall.use_empty()) {
      auto oldSym = prodCall.getCallee();
      prodCall.erase();
      if (auto oldFn = funcMap.lookup(oldSym); oldFn && oldFn->use_empty()) {
        oldFn->erase();
      }
    }
    fused++;
  }

  // Collapse `laser_nvfp4_epilogue_gemm_sm120` + `laser_curated_swiglu_quant_sm120`
  // (`precision=nvfp4,quant_out=1`) into `laser_curated_tile_nvfp4_sm120` (`kFp4GluSiluQuant`).
  SmallVector<IREE::Flow::CallOp> swigluNvCalls;
  moduleOp.walk([&](IREE::Flow::CallOp callOp) {
    if (callOp->getParentOfType<IREE::Util::InitializerOp>()) return;
    auto it = funcMap.find(callOp.getCallee());
    if (it == funcMap.end()) return;
    auto specAttr =
        it->second->getAttrOfType<StringAttr>("laser_hal.kernel_spec");
    if (!specAttr) return;
    StringRef sp = specAttr.getValue();
    if (sp.starts_with("laser_curated_swiglu_quant_sm120|") &&
        sp.contains("precision=nvfp4") && sp.contains("quant_out=1") &&
        callOp.getNumOperands() == 1 && callOp.getNumResults() == 2) {
      swigluNvCalls.push_back(callOp);
    }
  });
  for (IREE::Flow::CallOp actCall : swigluNvCalls) {
    if (!actCall || actCall.use_empty()) continue;
    Value cur = actCall.getOperand(0);
    SmallVector<Operation *> shapeOps;
    while (cur && cur.hasOneUse()) {
      if (auto col =
              dyn_cast_or_null<tensor::CollapseShapeOp>(cur.getDefiningOp())) {
        shapeOps.push_back(col);
        cur = col.getSrc();
      } else if (auto exp = dyn_cast_or_null<tensor::ExpandShapeOp>(
                     cur.getDefiningOp())) {
        shapeOps.push_back(exp);
        cur = exp.getSrc();
      } else {
        break;
      }
    }
    auto prodCall = dyn_cast_or_null<IREE::Flow::CallOp>(cur.getDefiningOp());
    if (!prodCall || !cur.hasOneUse() || prodCall->getBlock() != actCall->getBlock()) {
      continue;
    }
    auto pIt = funcMap.find(prodCall.getCallee());
    if (pIt == funcMap.end()) continue;
    StringRef pSpec =
        pIt->second->getAttrOfType<StringAttr>("laser_hal.kernel_spec").getValue();
    if (!pSpec.starts_with("laser_nvfp4_epilogue_gemm_sm120|") ||
        pSpec.contains(",N=0,") || pSpec.contains("mxfp8_in=0") ||
        pSpec.contains("epi=") || pSpec.contains("has_residual=1") ||
        pSpec.contains("dtype_out=f32") || pSpec.contains("quant_out=")) {
      continue;
    }
    int64_t gM = parseSpecIntVal(pSpec, "M=", -1);
    int64_t gN = parseSpecIntVal(pSpec, "N=", -1);
    int64_t gK = parseSpecIntVal(pSpec, "K=", -1);
    int64_t hasBias = parseSpecIntVal(pSpec, "has_bias=", 0);
    StringRef aSpec =
        funcMap[actCall.getCallee()]->getAttrOfType<StringAttr>("laser_hal.kernel_spec").getValue();
    int64_t actN = parseSpecIntVal(aSpec, "N=", -1);
    int64_t actM = parseSpecIntVal(aSpec, "M=", -1);
    if (actM != gM || gN != 2 * actN || gM < 1 || gN < 256 || gK < 128 ||
        (actN % 128) != 0 || (gK % 128) != 0 ||
        !((((gM + 127) / 128) * (gN / 256) <= 82) ||
          (gM <= 192 && (gN / 256) <= 82))) {
      continue;
    }
    if (prodCall.getNumOperands() != (hasBias ? 5u : 4u)) continue;
    if (hasBias && prodCall.getOperand(4).getDefiningOp<tensor::ExtractSliceOp>()) {
      continue;
    }
    int32_t ch = 2;
    if (auto cAttr =
            pIt->second->getAttrOfType<IntegerAttr>("laser_hal.channel_id")) {
      ch = static_cast<int32_t>(cAttr.getInt());
    }
    auto packedGlobal = packNvfp4TileGlobal(
        prodCall.getOperand(1), prodCall.getOperand(3), gN, gK, ch, 256, true);
    if (!packedGlobal) continue;
    OpBuilder b(actCall);
    Value wPacked =
        packedGlobal.createLoadOp(actCall.getLoc(), b).getLoadedGlobalValue();
    cast<IREE::Util::GlobalLoadOp>(wPacked.getDefiningOp())
        .setGlobalImmutable(true);
    SmallVector<Value> newIns{prodCall.getOperand(0), wPacked,
                              prodCall.getOperand(2)};
    if (hasBias) newIns.push_back(prodCall.getOperand(4));
    std::string newSpec =
        "laser_curated_tile_nvfp4_sm120|M=" + std::to_string(gM) +
        ",N=" + std::to_string(gN) + ",K=" + std::to_string(gK) +
        ",prec=nvfp4,sf=nk_tile256" +
        std::string(hasBias ? ",has_bias=1" : "") +
        ",epi=swiglu,quant_out=nvfp4";
    auto newCall = emitFlowCmdCall(moduleOp, actCall, b, actCall.getLoc(),
                                   newSpec, ch, enablePdl, newIns,
                                   actCall.getResultTypes(), cmdCounter);
    funcMap[newCall.getCallee()] =
        moduleOp.lookupSymbol<IREE::Flow::FuncOp>(newCall.getCallee());
    actCall.getResult(0).replaceAllUsesWith(newCall.getResult(0));
    actCall.getResult(1).replaceAllUsesWith(newCall.getResult(1));
    actCall.erase();
    for (Operation *so : llvm::reverse(shapeOps)) {
      if (so->use_empty()) so->erase();
    }
    if (prodCall.use_empty()) {
      auto oldSym = prodCall.getCallee();
      prodCall.erase();
      if (auto oldFn = funcMap.lookup(oldSym); oldFn && oldFn->use_empty()) {
        oldFn->erase();
      }
    }
    fused++;
  }
  return fused;
}

static int64_t fuseAdaLnSwiGluBlocks(mlir::ModuleOp moduleOp, bool enablePdl,
                                     int64_t &cmdCounter) {
  for (int pass = 0; pass < 4; ++pass) {
    SmallVector<Operation *> deadOps;
    moduleOp.walk([&](Operation *op) {
      if (op->getParentOfType<IREE::Util::InitializerOp>()) return;
      if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp,
              tensor::ExtractSliceOp>(op) &&
          op->use_empty()) {
        deadOps.push_back(op);
      }
    });
    if (deadOps.empty()) break;
    for (Operation *op : llvm::reverse(deadOps)) {
      if (op->use_empty()) op->erase();
    }
  }
  llvm::StringMap<IREE::Flow::FuncOp> funcMap;
  for (auto fn : moduleOp.getOps<IREE::Flow::FuncOp>()) {
    funcMap[fn.getSymName()] = fn;
  }

  SmallVector<IREE::Flow::CallOp> normCalls;
  moduleOp.walk([&](IREE::Flow::CallOp callOp) {
    if (callOp->getParentOfType<IREE::Util::InitializerOp>()) return;
    auto it = funcMap.find(callOp.getCallee());
    if (it == funcMap.end()) return;
    auto specAttr =
        it->second->getAttrOfType<StringAttr>("laser_hal.kernel_spec");
    if (!specAttr) return;
    StringRef sp = specAttr.getValue();
    if (sp.starts_with("laser_fused_norm_ada_quant_sm120") &&
        sp.contains("precision=bf16") && sp.contains("quant_out=0") &&
        sp.contains("tile_config=1") && sp.contains("has_residual=0") &&
        sp.contains("has_res_gate=0") && sp.contains("has_bias=0") &&
        sp.contains("has_ada_scale=1") && sp.contains("has_ada_shift=1") &&
        sp.contains("ada_add_one=1")) {
      normCalls.push_back(callOp);
    }
  });

  int64_t fused = 0;
  for (IREE::Flow::CallOp normCall : normCalls) {
    if (!normCall || normCall.use_empty() || normCall.getNumResults() != 1) {
      continue;
    }
    StringRef nSpec =
        funcMap[normCall.getCallee()]->getAttrOfType<StringAttr>("laser_hal.kernel_spec").getValue();
    if (nSpec.contains("offsets=") || nSpec.contains("shape=")) continue;
    int64_t M = parseSpecIntVal(nSpec, "M=", -1);
    int64_t K = parseSpecIntVal(nSpec, "K=", -1);
    int64_t bcast = parseSpecIntVal(nSpec, "ada_broadcast=", 0);
    int64_t hasNormW = parseSpecIntVal(nSpec, "has_norm_w=", 0);
    if (M <= 0 || M > 64 || K <= 0 || (K % 64) != 0 ||
        (bcast != 0 && bcast != 1)) {
      continue;
    }
    // Extract eps string
    StringRef epsStr = "1e-06";
    if (size_t ePos = nSpec.find("eps="); ePos != StringRef::npos) {
      StringRef tail = nSpec.drop_front(ePos + 4);
      size_t comma = tail.find(',');
      epsStr = (comma != StringRef::npos) ? tail.take_front(comma) : tail;
    }

    Value normOut = normCall.getResult(0);
    if (!normOut.hasOneUse()) continue;
    Operation *normConsumer = *normOut.getUsers().begin();
    Operation *optExpand = nullptr;
    Operation *optCol = nullptr;
    if (auto exp = dyn_cast<tensor::ExpandShapeOp>(normConsumer)) {
      if (!exp.getResult().hasOneUse()) continue;
      optExpand = exp;
      normConsumer = *exp.getResult().getUsers().begin();
    }
    if (auto col = dyn_cast<tensor::CollapseShapeOp>(normConsumer)) {
      if (!col.getResult().hasOneUse()) continue;
      optCol = col;
      normConsumer = *col.getResult().getUsers().begin();
    }
    auto gemmCall = dyn_cast<IREE::Flow::CallOp>(normConsumer);
    if (!gemmCall || !gemmCall.getResult(0).hasOneUse()) continue;
    auto gIt = funcMap.find(gemmCall.getCallee());
    if (gIt == funcMap.end()) continue;
    StringRef gSpec =
        gIt->second->getAttrOfType<StringAttr>("laser_hal.kernel_spec").getValue();
    if ((!gSpec.starts_with("cublaslt_bf16_tc") &&
         !gSpec.starts_with("xinfer_smallm_tma_gemm_sm120") &&
         !gSpec.starts_with("laser_cutlass_sm120_uncovered_gemm")) ||
        !gSpec.contains("prec=bf16") || gSpec.contains("tile_config=")) {
      continue;
    }
    int64_t gM = parseSpecIntVal(gSpec, "M=", -1);
    int64_t gN2 = parseSpecIntVal(gSpec, "N=", -1);
    int64_t gK = parseSpecIntVal(gSpec, "K=", -1);
    int64_t hasBias = parseSpecIntVal(gSpec, "has_bias=", 0);
    if (gM != M || gK != K || gN2 <= 0 || (gN2 % 64) != 0) continue;
    if (hasBias != 0 && hasNormW == 0) continue;
    int64_t N = gN2 / 2;

    Operation *actUser = *gemmCall.getResult(0).getUsers().begin();
    auto actCall = dyn_cast<IREE::Flow::CallOp>(actUser);
    if (!actCall || actCall.getNumOperands() != 1 || actCall.getNumResults() != 1) {
      continue;
    }
    auto aIt = funcMap.find(actCall.getCallee());
    if (aIt == funcMap.end()) continue;
    StringRef aSpec =
        aIt->second->getAttrOfType<StringAttr>("laser_hal.kernel_spec").getValue();
    bool isSwiGlu = aSpec.starts_with("laser_fused_silu_mul_quant_sm120") ||
                    (aSpec.starts_with("laser_fused_act_quant_sm120") &&
                     aSpec.contains("act_kind=0"));
    if (!isSwiGlu || !aSpec.contains("precision=bf16") ||
        !aSpec.contains("quant_out=0")) {
      continue;
    }
    int64_t aM = parseSpecIntVal(aSpec, "M=", -1);
    int64_t aN = parseSpecIntVal(aSpec, "N=", -1);
    if (aM != M || aN != N) continue;

    // normCall inputs: [x, (norm_w), ada_scale, ada_shift]
    size_t idx = 0;
    Value xIn = normCall.getOperand(idx++);
    Value normWIn = hasNormW ? normCall.getOperand(idx++) : Value{};
    Value scaleIn = normCall.getOperand(idx++);
    Value shiftIn = normCall.getOperand(idx++);
    Value wGateUp = gemmCall.getOperand(1);
    Value biasIn = hasBias ? gemmCall.getOperand(2) : Value{};

    // Reshape [1, K] -> [K] if per_row_mod == 0
    OpBuilder builder(actCall);
    Location loc = actCall.getLoc();
    if (bcast == 1) {
      auto r1Ty = RankedTensorType::get({K}, builder.getBF16Type());
      SmallVector<ReassociationIndices> col{{0, 1}};
      if (auto t = dyn_cast<RankedTensorType>(scaleIn.getType());
          t && t.getRank() == 2) {
        scaleIn = tensor::CollapseShapeOp::create(builder, loc, r1Ty, scaleIn, col)
                      .getResult();
      }
      if (auto t = dyn_cast<RankedTensorType>(shiftIn.getType());
          t && t.getRank() == 2) {
        shiftIn = tensor::CollapseShapeOp::create(builder, loc, r1Ty, shiftIn, col)
                      .getResult();
      }
    }

    SmallVector<Value> tc3Ins{xIn, wGateUp, shiftIn, scaleIn};
    if (normWIn) tc3Ins.push_back(normWIn);
    if (biasIn) tc3Ins.push_back(biasIn);

    std::string tc3Spec = "laser_cutlass_sm120_uncovered_gemm|M=" +
                          std::to_string(M) + ",N=" + std::to_string(N) +
                          ",K=" + std::to_string(K) +
                          ",tile_config=3,eps=" + epsStr.str() +
                          ",has_residual=" + (bcast == 0 ? "1" : "0") +
                          ",has_bias=" + (hasBias ? "1" : "0");
    int32_t ch = 2;
    if (auto cAttr =
            gIt->second->getAttrOfType<IntegerAttr>("laser_hal.channel_id")) {
      ch = static_cast<int32_t>(cAttr.getInt());
    }
    auto tc3Call = emitFlowCmdCall(
        moduleOp, actCall, builder, loc, tc3Spec, ch, enablePdl, tc3Ins,
        TypeRange{actCall.getResult(0).getType()}, cmdCounter);
    funcMap[tc3Call.getCallee()] =
        moduleOp.lookupSymbol<IREE::Flow::FuncOp>(tc3Call.getCallee());

    actCall.getResult(0).replaceAllUsesWith(tc3Call.getResult(0));
    actCall.erase();
    if (gemmCall.use_empty()) gemmCall.erase();
    if (optCol && optCol->use_empty()) optCol->erase();
    if (optExpand && optExpand->use_empty()) optExpand->erase();
    if (normCall.use_empty()) normCall.erase();
    fused++;
  }
  return fused;
}

// Fuses 1 <= M <= 64 GEMMs into their sole downstream SwiGLU/GeGLU or
// Residual + RMSNorm/AdaRMS consumer using SM120 K-split partial consumers.
static int64_t fuseSkinnyGemmEpilogues(mlir::ModuleOp moduleOp, bool enablePdl,
                                      int64_t &cmdCounter) {
  auto extractSpecKv = [](StringRef sp, StringRef key) -> std::string {
    size_t pos = 0;
    while ((pos = sp.find(key, pos)) != StringRef::npos) {
      if (pos == 0 || sp[pos - 1] == ',' || sp[pos - 1] == '|') {
        StringRef tail = sp.drop_front(pos);
        size_t comma = tail.find(',');
        return (comma != StringRef::npos) ? tail.take_front(comma).str()
                                           : tail.str();
      }
      pos += key.size();
    }
    return {};
  };

  llvm::StringMap<IREE::Flow::FuncOp> funcMap;
  for (auto fn : moduleOp.getOps<IREE::Flow::FuncOp>()) {
    funcMap[fn.getSymName()] = fn;
  }

  SmallVector<IREE::Flow::CallOp> gemmCalls;
  moduleOp.walk([&](IREE::Flow::CallOp callOp) {
    if (callOp->getParentOfType<IREE::Util::InitializerOp>()) return;
    auto it = funcMap.find(callOp.getCallee());
    if (it == funcMap.end()) return;
    auto specAttr =
        it->second->getAttrOfType<StringAttr>("laser_hal.kernel_spec");
    if (!specAttr) return;
    StringRef sp = specAttr.getValue();
    size_t bar = sp.find('|');
    if (bar == StringRef::npos) return;
    StringRef kid = sp.take_front(bar);
    if (kid == "laser_curated_w4a16_skinny_sm120" ||
        kid == "laser_nvfp4_epilogue_gemm_sm120" ||
        kid == "laser_curated_w8a16_skinny_sm120" ||
        kid == "laser_mxfp8_epilogue_gemm_sm120" ||
        kid == "cublaslt_bf16_tc" ||
        kid == "laser_cutlass_sm120_uncovered_gemm" ||
        kid == "xinfer_smallm_tma_gemm_sm120" ||
        kid == "laser_curated_bf16_skinny_sm120") {
      gemmCalls.push_back(callOp);
    }
  });

  int64_t fused = 0;
  for (IREE::Flow::CallOp gemmCall : gemmCalls) {
    if (!gemmCall || gemmCall.use_empty() || gemmCall.getNumResults() != 1) {
      continue;
    }
    auto gIt = funcMap.find(gemmCall.getCallee());
    if (gIt == funcMap.end()) continue;
    StringRef gSpec =
        gIt->second->getAttrOfType<StringAttr>("laser_hal.kernel_spec").getValue();
    if (gSpec.contains("epi=") || gSpec.contains("tile_config=") ||
        gSpec.contains("has_residual=1") || gSpec.contains("quant_out=1") ||
        gSpec.contains("dtype_out=f32")) {
      continue;
    }
    int64_t M = parseSpecIntVal(gSpec, "M=", -1);
    int64_t N = parseSpecIntVal(gSpec, "N=", -1);
    int64_t K = parseSpecIntVal(gSpec, "K=", -1);
    int64_t hasBias = parseSpecIntVal(gSpec, "has_bias=", 0);
    int64_t mTiles160 = (M + 159) / 160;
    double mTileEff =
        static_cast<double>(M) / static_cast<double>(mTiles160 * 160);
    bool isLargeBf16GluCand =
        (M > 64 && gSpec.contains("prec=bf16") && N >= 128 &&
         (N % 128) == 0 && (K % 32) == 0 && mTileEff >= 0.80 &&
         (mTiles160 * ((N / 2) / 64) >= 82));
    bool isSmallBf16GluCand = false;
    if (M >= 1 && M <= 32 && gSpec.contains("prec=bf16") &&
        (N % 64) == 0 && (K % 256) == 0) {
      int64_t sCl = (K >= 4096) ? 8 : ((K >= 2048) ? 4 : 2);
      if ((K % 512) == 0 && K >= 1024 && K <= 4096) {
        sCl = K / 512;
      }
      int64_t kw = K / (sCl * 4);
      int64_t hHalf = N / 2;
      int64_t bnSm =
          ((hHalf % 64) == 0 && (hHalf > 1024 || M > 16)) ? 64 : 32;
      int64_t mtSm = (M > 16 && hHalf >= 2048) ? 32 : 16;
      auto calcGluSm = [&](int64_t bTry) -> int64_t {
        int64_t xb = mtSm * (kw * 4 + 8) * 2;
        int64_t wb = bTry * (kw * 4 + 8) * 2;
        int64_t rb = 2 * 4 * mtSm * (bTry + 8) * 4;
        return (rb <= xb + wb) ? (xb + wb) : (xb + wb + rb);
      };
      int64_t smemSm = calcGluSm(bnSm);
      if (smemSm > 96 * 1024 && bnSm == 64 && (hHalf % 32) == 0) {
        bnSm = 32;
        smemSm = calcGluSm(bnSm);
      }
      bool s28 = (sCl >= 2 && sCl <= 8);
      bool clusterInstOk =
          (mtSm == 16 && bnSm == 64 && kw == 128 && s28) ||
          (mtSm == 16 && bnSm == 32 && kw == 128 && s28) ||
          (mtSm == 32 && bnSm == 32 && kw == 128 && s28) ||
          (mtSm == 32 && bnSm == 64 && kw == 128 && (sCl == 2 || sCl == 4)) ||
          (mtSm == 32 && bnSm == 64 && kw == 64 && sCl == 2) ||
          (mtSm == 16 && bnSm == 32 && kw == 64 && sCl == 2);
      isSmallBf16GluCand =
          ((K % (sCl * 4)) == 0 && smemSm <= 96 * 1024 && clusterInstOk);
    }
    bool isSmallBf16ResRmsCand =
        (M >= 1 && M <= 32 && gSpec.contains("prec=bf16") &&
         !gSpec.contains("mxfp8_in=1") && (N % 32) == 0 && (K % 128) == 0);
    if (((!isSmallBf16GluCand && !isSmallBf16ResRmsCand && M < 32) ||
         (!isLargeBf16GluCand && M > 64)) ||
        N < 32 || K < 64 || (N % 32) != 0) {
      continue;
    }

    size_t bar = gSpec.find('|');
    StringRef origKid = gSpec.take_front(bar);
    std::string outKid = origKid.str();
    std::string precArgs;
    if (gSpec.contains("prec=nvfp4") && gSpec.contains("mxfp8_in=0")) {
      if ((K % 128) != 0) continue;
      precArgs = "prec=nvfp4,sf=swizzled_128x4,mxfp8_in=0";
    } else if (gSpec.contains("prec=mxfp8")) {
      if ((K % 64) != 0) continue;
      bool isW8A8 = !gSpec.contains("mxfp8_in=0");
      precArgs = isW8A8 ? "prec=mxfp8,sf=swizzled_128x4,mxfp8_in=1"
                        : "prec=mxfp8,sf=swizzled_128x4,mxfp8_in=0";
    } else if (gSpec.contains("prec=bf16")) {
      if (M <= 64 && (K % 128) != 0) continue;
      precArgs = "prec=bf16";
      if (origKid == "laser_curated_bf16_skinny_sm120" || origKid == "cublaslt_bf16_tc") {
        outKid = "laser_cutlass_sm120_uncovered_gemm";
      }
    } else {
      continue;
    }

    // Require a single consumer flow.call through zero or more single-use
    // CollapseShape / ExpandShape ops.
    Value chainVal = gemmCall.getResult(0);
    SmallVector<Operation *, 4> shapeOps;
    while (chainVal && chainVal.hasOneUse()) {
      Operation *u = *chainVal.getUsers().begin();
      if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(u)) {
        shapeOps.push_back(u);
        chainVal = u->getResult(0);
      } else {
        break;
      }
    }
    if (!chainVal || !chainVal.hasOneUse()) continue;
    auto consCall = dyn_cast<IREE::Flow::CallOp>(*chainVal.getUsers().begin());
    if (!consCall || consCall->getBlock() != gemmCall->getBlock()) continue;
    auto cIt = funcMap.find(consCall.getCallee());
    if (cIt == funcMap.end()) continue;
    StringRef cSpec =
        cIt->second->getAttrOfType<StringAttr>("laser_hal.kernel_spec").getValue();

    int32_t ch = 2;
    if (auto cAttr =
            gIt->second->getAttrOfType<IntegerAttr>("laser_hal.channel_id")) {
      ch = static_cast<int32_t>(cAttr.getInt());
    }

    // Rule A: Gate+Up GEMM + SwiGLU / GeGLU -> epi=swiglu / epi=geglu
    bool isSwiGlu =
        cSpec.starts_with("laser_fused_silu_mul_quant_sm120") ||
        cSpec.starts_with("laser_curated_swiglu_quant_sm120") ||
        (cSpec.starts_with("laser_fused_act_quant_sm120") &&
         cSpec.contains("act_kind=0"));
    bool isGeGlu =
        cSpec.starts_with("laser_curated_geglu_quant_sm120") ||
        (cSpec.starts_with("laser_fused_act_quant_sm120") &&
         (cSpec.contains("act_kind=2") || cSpec.contains("is_geglu=1")));
    if ((isSwiGlu || isGeGlu) && consCall.getNumOperands() == 1 &&
        (N % 64) == 0 && !cSpec.contains("precision=nvfp4")) {
      int64_t cM = parseSpecIntVal(cSpec, "M=", -1);
      int64_t cN = parseSpecIntVal(cSpec, "N=", -1);
      int64_t cQuantOut = parseSpecIntVal(cSpec, "quant_out=", 0);
      bool okLarge = !isLargeBf16GluCand || (cQuantOut == 0);
      bool okSmall = !isSmallBf16GluCand || (cQuantOut == 0);
      bool okOut =
          (cQuantOut == 0 && consCall.getNumResults() == 1) ||
          (cQuantOut == 1 && cSpec.contains("precision=mxfp8") &&
           consCall.getNumResults() == 2);
      if (okLarge && okSmall && okOut &&
          (M >= 32 || isSmallBf16GluCand) && cM == M && cN == N / 2) {
        std::string glueKid =
            isLargeBf16GluCand
                ? "laser_tma_streamk_glu_bf16_sm120"
                : (isSmallBf16GluCand ? "laser_curated_bf16_skinny_sm120"
                                      : outKid);
        std::string spec = glueKid + "|M=" + std::to_string(M) +
                           ",N=" + std::to_string(N) +
                           ",K=" + std::to_string(K) +
                           (isLargeBf16GluCand
                                ? (",hidden_dim=" + std::to_string(N / 2))
                                : std::string()) +
                           "," + precArgs + (hasBias ? ",has_bias=1" : "") +
                           ",epi=" + (isGeGlu ? "geglu" : "swiglu");
        if (cQuantOut == 1) {
          spec += ",quant_out=1";
          if (!StringRef(precArgs).contains("sf=")) {
            spec += ",sf=swizzled_128x4";
          }
          if (std::string gs = extractSpecKv(cSpec, "global_scale=");
              !gs.empty()) {
            spec += "," + gs;
          }
        }
        OpBuilder builder(consCall);
        auto fusedCall = emitFlowCmdCall(
            moduleOp, consCall, builder, consCall.getLoc(), spec, ch, enablePdl,
            gemmCall.getOperands(), consCall.getResultTypes(), cmdCounter);
        funcMap[fusedCall.getCallee()] =
            moduleOp.lookupSymbol<IREE::Flow::FuncOp>(fusedCall.getCallee());
        for (auto [oldR, newR] :
             llvm::zip(consCall.getResults(), fusedCall.getResults())) {
          oldR.replaceAllUsesWith(newR);
        }
        consCall.erase();
        for (Operation *so : llvm::reverse(shapeOps)) {
          if (so->use_empty()) so->erase();
        }
        if (gemmCall.use_empty()) gemmCall.erase();
        fused++;
        continue;
      }
    }

    if (isLargeBf16GluCand) continue;
    // Rule B: O_proj / Down_proj + Res + RMSNorm / AdaRMS -> epi=res_* / rmsnorm
    bool isResRms =
        (cSpec.starts_with("laser_fused_residual_rmsnorm_quant_sm120") ||
         cSpec.starts_with("laser_curated_res_norm_quant_sm120")) &&
        !cSpec.contains("has_bias=1") && !cSpec.contains("tile_config=1");
    bool isAdaRms = cSpec.starts_with("laser_fused_norm_ada_quant_sm120") &&
                    !cSpec.contains("tile_config=1") &&
                    !cSpec.contains("has_bias=1");
    bool allowResRmsSmallBf16 =
        isResRms && gSpec.contains("prec=bf16") && !gSpec.contains("mxfp8_in=1") &&
        cSpec.contains("has_residual=1");
    if (M < 32 && !allowResRmsSmallBf16) {
      continue;
    }
    if ((isResRms || isAdaRms) && N <= 6144 &&
        !cSpec.contains("dtype_out=f32") && !cSpec.contains("dtype_in=f32") &&
        !cSpec.contains("precision=nvfp4")) {
      int64_t cM = parseSpecIntVal(cSpec, "M=", -1);
      int64_t cK = parseSpecIntVal(cSpec, "K=", -1);
      int64_t cQuantOut = parseSpecIntVal(cSpec, "quant_out=", 0);
      int64_t hasRes = parseSpecIntVal(cSpec, "has_residual=", 0);
      int64_t hasRg = isAdaRms ? parseSpecIntVal(cSpec, "has_res_gate=", 0) : 0;
      int64_t hasNw = isAdaRms ? parseSpecIntVal(cSpec, "has_norm_w=", 0) : 1;
      int64_t hasSc = isAdaRms ? parseSpecIntVal(cSpec, "has_ada_scale=", 0) : 0;
      int64_t hasSh = isAdaRms ? parseSpecIntVal(cSpec, "has_ada_shift=", 0) : 0;
      size_t trailStart = hasRes ? 2 : 1;
      size_t expectedIns = trailStart + static_cast<size_t>(hasRg + hasNw + hasSc + hasSh);
      bool okQuant = (cQuantOut == 0) ||
                     (cQuantOut == 1 && cSpec.contains("precision=mxfp8"));
      if (okQuant && cM == M && cK == N &&
          consCall.getNumOperands() == expectedIns &&
          consCall.getNumResults() >= static_cast<unsigned>(cQuantOut == 1 ? 2 : 1)) {
        Value otherRes;
        bool matched = false;
        if (consCall.getOperand(0) == chainVal) {
          if (!hasRes) {
            matched = true;
          } else if (consCall.getOperand(1) != chainVal) {
            otherRes = consCall.getOperand(1);
            matched = true;
          }
        } else if (hasRes && !hasRg && consCall.getOperand(1) == chainVal &&
                   consCall.getOperand(0) != chainVal) {
          otherRes = consCall.getOperand(0);
          matched = true;
        }
        if (matched) {
          SmallVector<Value> newIns(gemmCall.getOperands().begin(),
                                    gemmCall.getOperands().end());
          if (otherRes) newIns.push_back(otherRes);
          for (size_t idx = trailStart; idx < expectedIns; ++idx) {
            newIns.push_back(consCall.getOperand(idx));
          }

          std::string epiName =
              (!hasRes && !hasRg && !hasSc && !hasSh)
                  ? "rmsnorm"
                  : ((!hasRg && !hasSc && !hasSh) ? "res_rmsnorm" : "res_adarms");
          std::string spec =
              outKid + "|M=" + std::to_string(M) + ",N=" + std::to_string(N) +
              ",K=" + std::to_string(K) + "," + precArgs +
              (hasBias ? ",has_bias=1" : "") + ",epi=" + epiName +
              ",has_residual=" + (hasRes ? "1" : "0") +
              ",has_res_gate=" + (hasRg ? "1" : "0") +
              ",has_norm_w=" + (hasNw ? "1" : "0") +
              ",has_ada_scale=" + (hasSc ? "1" : "0") +
              ",has_ada_shift=" + (hasSh ? "1" : "0");
          for (StringRef k : {"eps=", "ada_add_one=", "ada_broadcast=",
                              "batch=", "seq_len=", "offsets=", "shape="}) {
            if (std::string kv = extractSpecKv(cSpec, k); !kv.empty()) {
              spec += "," + kv;
            }
          }
          if (cQuantOut == 1) {
            spec += ",quant_out=1";
            if (!StringRef(precArgs).contains("sf=")) {
              spec += ",sf=swizzled_128x4";
            }
            if (std::string gs = extractSpecKv(cSpec, "global_scale=");
                !gs.empty()) {
              spec += "," + gs;
            }
          }

          OpBuilder builder(consCall);
          auto fusedCall = emitFlowCmdCall(
              moduleOp, consCall, builder, consCall.getLoc(), spec, ch, enablePdl,
              newIns, consCall.getResultTypes(), cmdCounter);
          funcMap[fusedCall.getCallee()] =
              moduleOp.lookupSymbol<IREE::Flow::FuncOp>(fusedCall.getCallee());
          for (auto [oldR, newR] :
               llvm::zip(consCall.getResults(), fusedCall.getResults())) {
            oldR.replaceAllUsesWith(newR);
          }
          consCall.erase();
          for (Operation *so : llvm::reverse(shapeOps)) {
            if (so->use_empty()) so->erase();
          }
          if (gemmCall.use_empty()) gemmCall.erase();
          fused++;
        }
      }
    }
  }
  return fused;
}

static int64_t fuseQkvRopeIntoCuratedSplitKvAttn(mlir::ModuleOp moduleOp,
                                                  bool enablePdl,
                                                  int64_t &cmdCounter) {
  llvm::StringMap<IREE::Flow::FuncOp> funcMap;
  moduleOp.walk([&](IREE::Flow::FuncOp f) { funcMap[f.getSymName()] = f; });

  SmallVector<IREE::Flow::CallOp> attnCalls;
  moduleOp.walk([&](IREE::Flow::CallOp callOp) {
    if (callOp->getParentOfType<IREE::Util::InitializerOp>()) return;
    auto it = funcMap.find(callOp.getCallee());
    if (it == funcMap.end()) return;
    auto sa = it->second->getAttrOfType<StringAttr>("laser_hal.kernel_spec");
    if (!sa) return;
    if (sa.getValue().starts_with("laser_curated_splitkv_attn_sm120|") ||
        sa.getValue().starts_with("laser_flash_attn_split_kv_sm120|")) {
      attnCalls.push_back(callOp);
    }
  });

  auto unwrapShape = [](Value v, SmallVectorImpl<Operation *> &chain) -> Value {
    while (v && v.hasOneUse()) {
      Operation *def = v.getDefiningOp();
      if (auto col = dyn_cast_or_null<tensor::CollapseShapeOp>(def)) {
        chain.push_back(col);
        v = col.getSrc();
      } else if (auto exp = dyn_cast_or_null<tensor::ExpandShapeOp>(def)) {
        chain.push_back(exp);
        v = exp.getSrc();
      } else {
        break;
      }
    }
    return v;
  };

  auto extractSpecKv = [](StringRef sp, StringRef key) -> std::string {
    size_t pos = 0;
    while ((pos = sp.find(key, pos)) != StringRef::npos) {
      if (pos == 0 || sp[pos - 1] == ',' || sp[pos - 1] == '|') {
        StringRef tail = sp.drop_front(pos);
        size_t comma = tail.find(',');
        return (comma != StringRef::npos) ? tail.take_front(comma).str()
                                           : tail.str();
      }
      pos += key.size();
    }
    return {};
  };

  int64_t fused = 0;
  for (IREE::Flow::CallOp attnCall : attnCalls) {
    if (!attnCall || attnCall.use_empty() || attnCall.getNumResults() != 1) {
      continue;
    }
    auto aIt = funcMap.find(attnCall.getCallee());
    if (aIt == funcMap.end()) continue;
    StringRef aSpec =
        aIt->second->getAttrOfType<StringAttr>("laser_hal.kernel_spec").getValue();
    int64_t useRing = parseSpecIntVal(aSpec, "use_ring_segments=", 0);
    int64_t segments = parseSpecIntVal(aSpec, "segments=", 1);
    bool isSingleSeg = (useRing == 0 && attnCall.getNumOperands() == 3);
    bool isTwoSeg =
        (useRing == 1 && segments == 2 && attnCall.getNumOperands() == 5);
    if ((!isSingleSeg && !isTwoSeg) ||
        parseSpecIntVal(aSpec, "op_kind=", 0) != 0 ||
        parseSpecIntVal(aSpec, "op=", 0) != 0 ||
        parseSpecIntVal(aSpec, "bhsd=", 1) != 0 ||
        parseSpecIntVal(aSpec, "is_bf16=", 0) != 1 ||
        parseSpecIntVal(aSpec, "banded_width=", 0) > 0) {
      continue;
    }
    int64_t batch = parseSpecIntVal(aSpec, "batch=", 1);
    int64_t qTokens = parseSpecIntVal(aSpec, "q_tokens=", -1);
    int64_t kvTokens = parseSpecIntVal(aSpec, "kv_tokens=", -1);
    int64_t seg0Len = parseSpecIntVal(aSpec, "kv_seq_offset=", 0);
    int64_t qHeads = parseSpecIntVal(aSpec, "q_heads=", -1);
    int64_t kvHeads = parseSpecIntVal(aSpec, "kv_heads=", -1);
    int64_t d = parseSpecIntVal(aSpec, "head_dim=", -1);
    if (batch < 1 || qTokens < 1 || qHeads < 1 || kvHeads < 1 ||
        (d != 64 && d != 128 && d != 256)) {
      continue;
    }
    if (isSingleSeg && kvTokens != qTokens) {
      continue;
    }
    if (isTwoSeg && (seg0Len <= 0 || kvTokens != seg0Len + qTokens)) {
      continue;
    }

    Value kSeg0, vSeg0;
    if (isTwoSeg) {
      kSeg0 = attnCall.getOperand(1);
      vSeg0 = attnCall.getOperand(2);
      auto k0Ty = dyn_cast<RankedTensorType>(kSeg0.getType());
      auto v0Ty = dyn_cast<RankedTensorType>(vSeg0.getType());
      if (!k0Ty || !v0Ty || k0Ty != v0Ty || !k0Ty.getElementType().isBF16() ||
          k0Ty.getRank() != 4 || k0Ty.getDimSize(0) != batch ||
          k0Ty.getDimSize(1) != seg0Len || k0Ty.getDimSize(2) != kvHeads ||
          k0Ty.getDimSize(3) != d) {
        continue;
      }
    }

    SmallVector<Operation *, 4> shapeOps;
    Value qRaw = unwrapShape(attnCall.getOperand(0), shapeOps);
    Value kRaw = unwrapShape(attnCall.getOperand(isTwoSeg ? 3 : 1), shapeOps);
    Value vRaw = unwrapShape(attnCall.getOperand(isTwoSeg ? 4 : 2), shapeOps);
    auto ropeCall = qRaw.getDefiningOp<IREE::Flow::CallOp>();
    if (!ropeCall || ropeCall->getBlock() != attnCall->getBlock() ||
        kRaw.getDefiningOp() != ropeCall.getOperation() ||
        vRaw.getDefiningOp() != ropeCall.getOperation() ||
        ropeCall.getNumOperands() != 3 || ropeCall.getNumResults() != 3 ||
        qRaw != ropeCall.getResult(0) || kRaw != ropeCall.getResult(1) ||
        vRaw != ropeCall.getResult(2)) {
      continue;
    }
    if (!qRaw.hasOneUse() || !kRaw.hasOneUse() || !vRaw.hasOneUse()) {
      continue;
    }
    auto rIt = funcMap.find(ropeCall.getCallee());
    if (rIt == funcMap.end()) continue;
    StringRef rSpec =
        rIt->second->getAttrOfType<StringAttr>("laser_hal.kernel_spec").getValue();
    if (!rSpec.starts_with("laser_fused_qkv_rope_split_sm120|") ||
        parseSpecIntVal(rSpec, "bhsd=", 1) != 0 ||
        parseSpecIntVal(rSpec, "has_qk_norm=", 0) != 0 ||
        parseSpecIntVal(rSpec, "batch=", 1) != batch ||
        parseSpecIntVal(rSpec, "seq_len=", -1) != qTokens ||
        parseSpecIntVal(rSpec, "q_heads=", -1) != qHeads ||
        parseSpecIntVal(rSpec, "kv_heads=", -1) != kvHeads ||
        parseSpecIntVal(rSpec, "head_dim=", -1) != d ||
        parseSpecIntVal(rSpec, "d_rot=", d) != d) {
      continue;
    }

    Value qkvBuf = ropeCall.getOperand(0);
    Value cosBuf = ropeCall.getOperand(1);
    Value sinBuf = ropeCall.getOperand(2);
    auto cosTy = dyn_cast<RankedTensorType>(cosBuf.getType());
    auto sinTy = dyn_cast<RankedTensorType>(sinBuf.getType());
    if (!cosTy || !sinTy || cosTy != sinTy || cosTy.getRank() < 2) {
      continue;
    }
    int64_t csLast = cosTy.getDimSize(cosTy.getRank() - 1);
    if (csLast != d && csLast != d / 2) {
      continue;
    }
    int64_t cosFullDim = (csLast == d) ? 1 : 0;
    int64_t cosIsBatched = (cosTy.getRank() >= 3 && cosTy.getDimSize(0) == batch && batch > 1) ? 1 : 0;

    OpBuilder builder(attnCall);
    Location loc = attnCall.getLoc();
    Value kArg = kSeg0;
    Value vArg = vSeg0;
    if (!isTwoSeg) {
      auto kvTy = RankedTensorType::get({batch, kvTokens, kvHeads, d},
                                        builder.getBF16Type());
      kArg = tensor::EmptyOp::create(builder, loc, kvTy.getShape(),
                                     builder.getBF16Type());
      vArg = tensor::EmptyOp::create(builder, loc, kvTy.getShape(),
                                     builder.getBF16Type());
    }

    int32_t ch = 2;
    if (auto cAttr = aIt->second->getAttrOfType<IntegerAttr>("laser_hal.channel_id")) {
      ch = static_cast<int32_t>(cAttr.getInt());
    }
    std::string newSpec;
    if (isTwoSeg) {
      std::string scaleKv = extractSpecKv(aSpec, "scale=");
      int64_t causalVal = parseSpecIntVal(aSpec, "causal=", 0);
      int64_t winSize = parseSpecIntVal(aSpec, "window_size=", 0);
      newSpec = "laser_curated_splitkv_attn_sm120|batch=" +
                std::to_string(batch) + ",q_tokens=" + std::to_string(qTokens) +
                ",kv_tokens=" + std::to_string(kvTokens) +
                ",kv_stride=" + std::to_string(seg0Len) +
                ",q_heads=" + std::to_string(qHeads) +
                ",kv_heads=" + std::to_string(kvHeads) +
                ",head_dim=" + std::to_string(d) +
                (scaleKv.empty() ? std::string() : ("," + scaleKv)) +
                (causalVal ? ",causal=1" : "") +
                (winSize > 0 ? (",window_size=" + std::to_string(winSize)) : "") +
                ",is_bf16=1,bhsd=0,kv_seq_offset=" + std::to_string(seg0Len) +
                ",op=3,bcast_mode=1,shape=0x0x0x" +
                std::to_string(cosIsBatched) + "x1x" +
                std::to_string(cosFullDim);
    } else {
      newSpec = aSpec.str() + ",op=2,bcast_mode=1,shape=0x0x0x" +
                std::to_string(cosIsBatched) + "x1x" +
                std::to_string(cosFullDim);
    }
    auto fusedCall = emitFlowCmdCall(
        moduleOp, attnCall, builder, loc, newSpec, ch, enablePdl,
        ValueRange{qkvBuf, cosBuf, sinBuf, kArg, vArg},
        attnCall.getResultTypes(), cmdCounter);
    funcMap[fusedCall.getCallee()] =
        moduleOp.lookupSymbol<IREE::Flow::FuncOp>(fusedCall.getCallee());
    attnCall.getResult(0).replaceAllUsesWith(fusedCall.getResult(0));
    attnCall.erase();
    for (Operation *so : llvm::reverse(shapeOps)) {
      if (so->use_empty()) so->erase();
    }
    if (ropeCall.use_empty()) ropeCall.erase();
    fused++;
  }
  return fused;
}

// =============================================================================
// Tier-2 Generic SM120 Lowering (100% Zero IREE LLVMGPU PTX)
// =============================================================================
static StringRef tier2DtypeToken(Type elemTy) {
  if (!elemTy) return "bf16";
  if (elemTy.isBF16()) return "bf16";
  if (elemTy.isF16()) return "f16";
  if (elemTy.isF32()) return "f32";
  if (elemTy.isInteger(32)) return "i32";
  if (elemTy.isInteger(64)) return "i64";
  if (elemTy.isInteger(8)) return "i8";
  return "bf16";
}

static std::string tier2JoinInts(ArrayRef<int64_t> vals) {
  if (vals.empty()) return "1";
  std::string out;
  for (size_t i = 0; i < vals.size(); ++i) {
    if (i > 0) out += "x";
    out += std::to_string(vals[i]);
  }
  return out;
}

static void tier2FlattenMK(ArrayRef<int64_t> dims, int64_t &M, int64_t &K) {
  if (dims.empty()) {
    M = 1;
    K = 1;
    return;
  }
  if (dims.size() == 1) {
    M = 1;
    K = std::max<int64_t>(1, dims[0]);
    return;
  }
  K = std::max<int64_t>(1, dims.back());
  int64_t total = 1;
  for (int64_t d : dims) total *= std::max<int64_t>(1, d);
  M = std::max<int64_t>(1, total / K);
}

static int32_t tier2ChannelOf(Operation *op) {
  if (auto l = op->getAttrOfType<Sched::LaneKindAttr>("laser.lane")) {
    return laneToChannelId(l.getValue());
  }
  return 2;
}

static bool isConstevalOnlyOp(Operation *op) {
  if (!op) return false;
  if (auto ufn = op->getParentOfType<IREE::Util::FuncOp>()) {
    if (ufn->hasAttr("iree.consteval")) return true;
  }
  if (auto fop = op->getParentOfType<FunctionOpInterface>()) {
    if (fop->hasAttr("iree.consteval")) return true;
  }
  return false;
}

static bool isInitOrConstevalOp(Operation *op) {
  if (!op) return false;
  if (op->getParentOfType<IREE::Util::InitializerOp>()) return true;
  return isConstevalOnlyOp(op);
}

static Value emitTier2ReshapeView(OpBuilder &builder, Location loc, Value v,
                                  RankedTensorType dstTy) {
  auto curTy = cast<RankedTensorType>(v.getType());
  if (curTy == dstTy) return v;
  if (curTy.getRank() > dstTy.getRank()) {
    if (auto re = getReassociationIndicesForReshape(curTy, dstTy)) {
      return tensor::CollapseShapeOp::create(builder, loc, dstTy, v, *re)
          .getResult();
    }
  } else if (curTy.getRank() < dstTy.getRank()) {
    if (auto re = getReassociationIndicesForReshape(curTy, dstTy)) {
      return tensor::ExpandShapeOp::create(builder, loc, dstTy, v, *re)
          .getResult();
    }
  }
  auto flatTy =
      RankedTensorType::get({dstTy.getNumElements()}, dstTy.getElementType());
  if (curTy.getRank() > 1) {
    if (auto cRe = getReassociationIndicesForReshape(curTy, flatTy)) {
      v = tensor::CollapseShapeOp::create(builder, loc, flatTy, v, *cRe)
              .getResult();
    }
  }
  if (dstTy.getRank() > 1) {
    if (auto eRe = getReassociationIndicesForReshape(
            cast<RankedTensorType>(v.getType()), dstTy)) {
      v = tensor::ExpandShapeOp::create(builder, loc, dstTy, v, *eRe)
              .getResult();
    }
  }
  return v;
}

static void runTier2Dce(mlir::ModuleOp moduleOp) {
  for (int iter = 0; iter < 16; ++iter) {
    SmallVector<Operation *> dead;
    moduleOp.walk([&](Operation *op) {
      if (isConstevalOnlyOp(op) || !op->use_empty()) return;
      if (auto callOp = dyn_cast<IREE::Flow::CallOp>(op)) {
        if (callOp->hasAttr("nosideeffects")) {
          dead.push_back(op);
        }
        return;
      }
      if (isa<linalg::LinalgOp, tensor::ExtractSliceOp, tensor::InsertSliceOp,
              tensor::PadOp, tensor::ConcatOp, tensor::ExpandShapeOp,
              tensor::CollapseShapeOp, tensor::EmptyOp,
              IREE::Flow::TensorSplatOp, IREE::Flow::TensorReshapeOp,
              IREE::Flow::TensorConstantOp, IREE::Util::GlobalLoadOp,
              arith::ConstantOp>(op)) {
        dead.push_back(op);
      }
    });
    if (dead.empty()) break;
    for (Operation *op : llvm::reverse(dead)) {
      if (op->use_empty()) op->erase();
    }
  }
}

static void pruneDeadInitializersAndMaterializeParams(
    mlir::ModuleOp moduleOp, bool mergeInitializers = false) {
  // 1. Erase dead util.global.store -> dead pure ops -> empty initializers.
  for (int iter = 0; iter < 8; ++iter) {
    bool changed = false;
    llvm::DenseSet<StringRef> loadedGlobals;
    moduleOp.walk([&](IREE::Util::GlobalLoadOp loadOp) {
      loadedGlobals.insert(loadOp.getGlobal());
    });
    SmallVector<IREE::Util::GlobalStoreOp> deadStores;
    moduleOp.walk([&](IREE::Util::GlobalStoreOp storeOp) {
      auto initOp = storeOp->getParentOfType<IREE::Util::InitializerOp>();
      if (!initOp || initOp->hasAttr("laser.hoisted_init")) return;
      auto g = moduleOp.lookupSymbol<IREE::Util::GlobalOp>(storeOp.getGlobal());
      if (g && g.isPrivate() && !loadedGlobals.contains(g.getSymName())) {
        deadStores.push_back(storeOp);
      }
    });
    for (auto s : deadStores) {
      s.erase();
      changed = true;
    }
    runTier2Dce(moduleOp);
    SmallVector<IREE::Util::InitializerOp> emptyInits;
    for (auto initOp : moduleOp.getOps<IREE::Util::InitializerOp>()) {
      if (initOp->hasAttr("laser.hoisted_init")) continue;
      Block &blk = initOp.getBody().front();
      if (llvm::hasSingleElement(blk)) {
        emptyInits.push_back(initOp);
      }
    }
    for (auto initOp : emptyInits) {
      initOp.erase();
      changed = true;
    }
    if (!changed) break;
  }

  // 2. Materialize parameter/constant global loads inside remaining initializers
  // directly as flow.tensor.constant, avoiding Stream::PackConstants emitting
  // util.global.store @__auto.* after stream.cmd.execute in combined
  // initializers.
  llvm::DenseSet<StringRef> storedGlobals;
  moduleOp.walk([&](IREE::Util::GlobalStoreOp storeOp) {
    storedGlobals.insert(storeOp.getGlobal());
  });
  SmallVector<IREE::Util::GlobalLoadOp> paramLoads;
  moduleOp.walk([&](IREE::Util::GlobalLoadOp loadOp) {
    auto initOp = loadOp->getParentOfType<IREE::Util::InitializerOp>();
    if (!initOp || initOp->hasAttr("laser.hoisted_init")) return;
    if (storedGlobals.contains(loadOp.getGlobal())) return;
    auto g = moduleOp.lookupSymbol<IREE::Util::GlobalOp>(loadOp.getGlobal());
    if (g && g.getInitialValueAttr() &&
        isa<TypedAttr>(g.getInitialValueAttr()) &&
        isa<RankedTensorType>(loadOp.getResult().getType())) {
      paramLoads.push_back(loadOp);
    }
  });
  for (auto loadOp : paramLoads) {
    auto g = moduleOp.lookupSymbol<IREE::Util::GlobalOp>(loadOp.getGlobal());
    OpBuilder b(loadOp);
    auto cst = IREE::Flow::TensorConstantOp::create(
        b, loadOp.getLoc(), g.getType(),
        cast<TypedAttr>(g.getInitialValueAttr()));
    loadOp.getResult().replaceAllUsesWith(cst.getResult());
    loadOp.erase();
  }

  if (!mergeInitializers) return;

  // 3. Consolidate all live initializers into a single initializer so IREE's
  // Stream CombineInitializers/ScheduleExecution never interleaves parameter
  // stores after global loads, forwarding intra-init stores/loads and CSE-ing
  // identical Flow::TensorConstantOps.
  SmallVector<IREE::Util::InitializerOp> inits;
  IREE::Util::InitializerOp targetInit;
  for (auto initOp : moduleOp.getOps<IREE::Util::InitializerOp>()) {
    inits.push_back(initOp);
    if (initOp->hasAttr("laser.hoisted_init")) {
      targetInit = initOp;
    }
  }
  if (!targetInit && !inits.empty()) {
    targetInit = inits.back();
  }
  if (targetInit && inits.size() > 1) {
    Block &tBlk = targetInit.getBody().front();
    Operation *origFirst = &tBlk.front();
    Operation *origTerm = tBlk.getTerminator();
    bool seenTarget = false;
    for (auto initOp : inits) {
      if (initOp == targetInit) {
        seenTarget = true;
        continue;
      }
      Block &srcBlk = initOp.getBody().front();
      Operation *insertPt = seenTarget ? origTerm : origFirst;
      SmallVector<Operation *> toMove;
      for (Operation &op : srcBlk.without_terminator()) {
        toMove.push_back(&op);
      }
      for (Operation *op : toMove) {
        op->moveBefore(insertPt);
      }
      initOp.erase();
    }
  }
  if (targetInit) {
    llvm::DenseSet<StringRef> loadedOutsideInit;
    moduleOp.walk([&](IREE::Util::GlobalLoadOp loadOp) {
      if (loadOp->getParentOfType<IREE::Util::InitializerOp>() != targetInit) {
        loadedOutsideInit.insert(loadOp.getGlobal());
      }
    });
    llvm::DenseMap<StringRef, Value> storedInInit;
    llvm::DenseMap<std::pair<Type, Attribute>, Value> seenCsts;
    Block &tBlk = targetInit.getBody().front();
    SmallVector<Operation *> ops;
    for (Operation &op : tBlk.without_terminator()) {
      ops.push_back(&op);
    }
    for (Operation *op : ops) {
      if (auto cst = dyn_cast<IREE::Flow::TensorConstantOp>(op)) {
        auto key = std::make_pair(cst.getType(), cst.getValueAttr());
        auto it = seenCsts.find(key);
        if (it != seenCsts.end()) {
          cst.getResult().replaceAllUsesWith(it->second);
          cst.erase();
        } else {
          seenCsts[key] = cst.getResult();
        }
      } else if (auto loadOp = dyn_cast<IREE::Util::GlobalLoadOp>(op)) {
        auto it = storedInInit.find(loadOp.getGlobal());
        if (it != storedInInit.end() &&
            it->second.getType() == loadOp.getResult().getType()) {
          loadOp.getResult().replaceAllUsesWith(it->second);
          loadOp.erase();
        }
      } else if (auto storeOp = dyn_cast<IREE::Util::GlobalStoreOp>(op)) {
        storedInInit[storeOp.getGlobal()] = storeOp.getValue();
        auto g =
            moduleOp.lookupSymbol<IREE::Util::GlobalOp>(storeOp.getGlobal());
        if (g && g.isPrivate() &&
            !loadedOutsideInit.contains(storeOp.getGlobal())) {
          storeOp.erase();
        }
      }
    }
    runTier2Dce(moduleOp);
    if (llvm::hasSingleElement(tBlk)) {
      targetInit.erase();
    }
  }
}

static void foldSmallConstIntGenerics(mlir::ModuleOp moduleOp) {
  for (int iter = 0; iter < 4; ++iter) {
    SmallVector<linalg::GenericOp> candidates;
    moduleOp.walk([&](linalg::GenericOp gen) {
      if (isConstevalOnlyOp(gen)) return;
      if (gen.getNumReductionLoops() != 0 || gen.getNumResults() != 1) return;
      auto outTy = dyn_cast<RankedTensorType>(gen.getResult(0).getType());
      if (!outTy || !outTy.hasStaticShape() || outTy.getNumElements() <= 0 ||
          outTy.getNumElements() > 4096) {
        return;
      }
      auto elemTy = dyn_cast<IntegerType>(outTy.getElementType());
      if (!elemTy) return;
      auto maps = gen.getIndexingMapsArray();
      if (maps.size() != gen.getNumDpsInputs() + 1) return;
      if (!maps.back().isIdentity()) return;
      for (unsigned i = 0; i < gen.getNumDpsInputs(); ++i) {
        if (!maps[i].isProjectedPermutation()) return;
        Value inV = gen.getDpsInputOperand(i)->get();
        if (!inV.getDefiningOp<arith::ConstantOp>() &&
            !inV.getDefiningOp<IREE::Flow::TensorConstantOp>()) {
          return;
        }
      }
      candidates.push_back(gen);
    });
    if (candidates.empty()) break;
    bool anyFolded = false;
    for (auto gen : candidates) {
      auto outTy = cast<RankedTensorType>(gen.getResult(0).getType());
      auto outElemTy = cast<IntegerType>(outTy.getElementType());
      unsigned nIn = gen.getNumDpsInputs();
      SmallVector<DenseIntElementsAttr> inAttrs(nIn);
      SmallVector<SmallVector<int64_t>> inStrides(nIn);
      bool inputsOk = true;
      for (unsigned i = 0; i < nIn; ++i) {
        Value inV = gen.getDpsInputOperand(i)->get();
        Attribute attr;
        if (auto c = inV.getDefiningOp<arith::ConstantOp>()) attr = c.getValue();
        else if (auto fc = inV.getDefiningOp<IREE::Flow::TensorConstantOp>())
          attr = fc.getValue();
        auto dAttr = dyn_cast_or_null<DenseIntElementsAttr>(attr);
        auto inTy = dyn_cast<RankedTensorType>(inV.getType());
        if (!dAttr || !inTy || !inTy.hasStaticShape()) {
          inputsOk = false;
          break;
        }
        inAttrs[i] = dAttr;
        inStrides[i].assign(inTy.getRank(), 1);
        for (int64_t r = inTy.getRank() - 2; r >= 0; --r) {
          inStrides[i][r] = inStrides[i][r + 1] * inTy.getDimSize(r + 1);
        }
      }
      if (!inputsOk) continue;

      Block &blk = gen.getRegion().front();
      auto yieldOp = dyn_cast<linalg::YieldOp>(blk.getTerminator());
      if (!yieldOp || yieldOp.getNumOperands() != 1) continue;

      auto maps = gen.getIndexingMapsArray();
      int64_t rank = outTy.getRank();
      int64_t total = outTy.getNumElements();
      SmallVector<int64_t> outStrides(rank, 1);
      for (int64_t r = rank - 2; r >= 0; --r) {
        outStrides[r] = outStrides[r + 1] * outTy.getDimSize(r + 1);
      }

      SmallVector<APInt> results;
      results.reserve(total);
      bool evalOk = true;
      SmallVector<int64_t> coords(rank);
      for (int64_t flat = 0; flat < total && evalOk; ++flat) {
        int64_t rem = flat;
        for (int64_t r = 0; r < rank; ++r) {
          coords[r] = rem / outStrides[r];
          rem %= outStrides[r];
        }
        llvm::DenseMap<Value, APInt> env;
        for (unsigned i = 0; i < nIn; ++i) {
          int64_t inFlat = 0;
          if (!inAttrs[i].isSplat()) {
            SmallVector<int64_t> inCoords = maps[i].compose(coords);
            for (size_t d = 0; d < inCoords.size(); ++d) {
              inFlat += inCoords[d] * inStrides[i][d];
            }
          }
          APInt v = inAttrs[i].isSplat()
                        ? inAttrs[i].getSplatValue<APInt>()
                        : inAttrs[i].getValues<APInt>()[inFlat];
          env[blk.getArgument(i)] = v;
        }
        auto getInt = [&](Value v, APInt &out) -> bool {
          auto it = env.find(v);
          if (it != env.end()) {
            out = it->second;
            return true;
          }
          if (auto c = v.getDefiningOp<arith::ConstantIntOp>()) {
            out = APInt(c.getType().getIntOrFloatBitWidth(), c.value(), true);
            return true;
          }
          if (auto c = v.getDefiningOp<arith::ConstantIndexOp>()) {
            out = APInt(64, c.value(), true);
            return true;
          }
          if (auto c = v.getDefiningOp<arith::ConstantOp>()) {
            if (auto ia = dyn_cast<IntegerAttr>(c.getValue())) {
              out = ia.getValue();
              return true;
            }
          }
          return false;
        };
        for (Operation &inner : blk.without_terminator()) {
          if (auto idxOp = dyn_cast<linalg::IndexOp>(&inner)) {
            uint64_t d = idxOp.getDim();
            if (d >= static_cast<uint64_t>(rank)) {
              evalOk = false;
              break;
            }
            env[idxOp.getResult()] = APInt(64, coords[d], true);
          } else if (auto cstOp = dyn_cast<arith::ConstantOp>(&inner)) {
            if (auto ia = dyn_cast<IntegerAttr>(cstOp.getValue())) {
              env[cstOp.getResult()] = ia.getValue();
            } else {
              evalOk = false;
              break;
            }
          } else if (auto ic = dyn_cast<arith::IndexCastOp>(&inner)) {
            APInt v;
            auto dstInt = dyn_cast<IntegerType>(ic.getType());
            if (!getInt(ic.getIn(), v) || !dstInt) {
              evalOk = false;
              break;
            }
            env[ic.getResult()] = v.sextOrTrunc(dstInt.getWidth());
          } else if (auto op = dyn_cast<arith::AddIOp>(&inner)) {
            APInt l, r;
            if (!getInt(op.getLhs(), l) || !getInt(op.getRhs(), r)) {
              evalOk = false;
              break;
            }
            env[op.getResult()] = l + r;
          } else if (auto op = dyn_cast<arith::SubIOp>(&inner)) {
            APInt l, r;
            if (!getInt(op.getLhs(), l) || !getInt(op.getRhs(), r)) {
              evalOk = false;
              break;
            }
            env[op.getResult()] = l - r;
          } else if (auto op = dyn_cast<arith::MulIOp>(&inner)) {
            APInt l, r;
            if (!getInt(op.getLhs(), l) || !getInt(op.getRhs(), r)) {
              evalOk = false;
              break;
            }
            env[op.getResult()] = l * r;
          } else if (auto op = dyn_cast<arith::RemSIOp>(&inner)) {
            APInt l, r;
            if (!getInt(op.getLhs(), l) || !getInt(op.getRhs(), r) ||
                r.isZero()) {
              evalOk = false;
              break;
            }
            env[op.getResult()] = l.srem(r);
          } else if (auto op = dyn_cast<arith::RemUIOp>(&inner)) {
            APInt l, r;
            if (!getInt(op.getLhs(), l) || !getInt(op.getRhs(), r) ||
                r.isZero()) {
              evalOk = false;
              break;
            }
            env[op.getResult()] = l.urem(r);
          } else if (auto op = dyn_cast<arith::DivSIOp>(&inner)) {
            APInt l, r;
            if (!getInt(op.getLhs(), l) || !getInt(op.getRhs(), r) ||
                r.isZero()) {
              evalOk = false;
              break;
            }
            env[op.getResult()] = l.sdiv(r);
          } else if (auto op = dyn_cast<arith::DivUIOp>(&inner)) {
            APInt l, r;
            if (!getInt(op.getLhs(), l) || !getInt(op.getRhs(), r) ||
                r.isZero()) {
              evalOk = false;
              break;
            }
            env[op.getResult()] = l.udiv(r);
          } else if (auto op = dyn_cast<arith::AndIOp>(&inner)) {
            APInt l, r;
            if (!getInt(op.getLhs(), l) || !getInt(op.getRhs(), r)) {
              evalOk = false;
              break;
            }
            env[op.getResult()] = l & r;
          } else if (auto op = dyn_cast<arith::OrIOp>(&inner)) {
            APInt l, r;
            if (!getInt(op.getLhs(), l) || !getInt(op.getRhs(), r)) {
              evalOk = false;
              break;
            }
            env[op.getResult()] = l | r;
          } else if (auto op = dyn_cast<arith::XOrIOp>(&inner)) {
            APInt l, r;
            if (!getInt(op.getLhs(), l) || !getInt(op.getRhs(), r)) {
              evalOk = false;
              break;
            }
            env[op.getResult()] = l ^ r;
          } else if (auto op = dyn_cast<arith::CmpIOp>(&inner)) {
            APInt l, r;
            if (!getInt(op.getLhs(), l) || !getInt(op.getRhs(), r)) {
              evalOk = false;
              break;
            }
            bool res = false;
            switch (op.getPredicate()) {
              case arith::CmpIPredicate::eq: res = l == r; break;
              case arith::CmpIPredicate::ne: res = l != r; break;
              case arith::CmpIPredicate::slt: res = l.slt(r); break;
              case arith::CmpIPredicate::sle: res = l.sle(r); break;
              case arith::CmpIPredicate::sgt: res = l.sgt(r); break;
              case arith::CmpIPredicate::sge: res = l.sge(r); break;
              case arith::CmpIPredicate::ult: res = l.ult(r); break;
              case arith::CmpIPredicate::ule: res = l.ule(r); break;
              case arith::CmpIPredicate::ugt: res = l.ugt(r); break;
              case arith::CmpIPredicate::uge: res = l.uge(r); break;
            }
            env[op.getResult()] = APInt(1, res ? 1 : 0);
          } else if (auto op = dyn_cast<arith::SelectOp>(&inner)) {
            APInt c, t, f;
            if (!getInt(op.getCondition(), c) ||
                !getInt(op.getTrueValue(), t) ||
                !getInt(op.getFalseValue(), f)) {
              evalOk = false;
              break;
            }
            env[op.getResult()] = c.getBoolValue() ? t : f;
          } else if (auto op = dyn_cast<arith::ExtSIOp>(&inner)) {
            APInt v;
            auto dstInt = dyn_cast<IntegerType>(op.getType());
            if (!getInt(op.getIn(), v) || !dstInt) {
              evalOk = false;
              break;
            }
            env[op.getResult()] = v.sext(dstInt.getWidth());
          } else if (auto op = dyn_cast<arith::ExtUIOp>(&inner)) {
            APInt v;
            auto dstInt = dyn_cast<IntegerType>(op.getType());
            if (!getInt(op.getIn(), v) || !dstInt) {
              evalOk = false;
              break;
            }
            env[op.getResult()] = v.zext(dstInt.getWidth());
          } else if (auto op = dyn_cast<arith::TruncIOp>(&inner)) {
            APInt v;
            auto dstInt = dyn_cast<IntegerType>(op.getType());
            if (!getInt(op.getIn(), v) || !dstInt) {
              evalOk = false;
              break;
            }
            env[op.getResult()] = v.trunc(dstInt.getWidth());
          } else {
            evalOk = false;
            break;
          }
        }
        if (!evalOk) break;
        APInt yVal;
        if (!getInt(yieldOp.getOperand(0), yVal)) {
          evalOk = false;
          break;
        }
        results.push_back(yVal.sextOrTrunc(outElemTy.getWidth()));
      }
      if (!evalOk || static_cast<int64_t>(results.size()) != total) continue;
      OpBuilder b(gen);
      auto denseAttr = DenseElementsAttr::get(outTy, results);
      Value rep =
          arith::ConstantOp::create(b, gen.getLoc(), outTy, denseAttr);
      gen.getResult(0).replaceAllUsesWith(rep);
      gen.erase();
      anyFolded = true;
    }
    if (!anyFolded) break;
  }
}

static bool evalFloatGenericAttr(
    linalg::GenericOp gen, RankedTensorType outTy,
    ArrayRef<DenseElementsAttr> inAttrs, SmallVectorImpl<APFloat> &outFloats) {
  auto outFloatTy = dyn_cast<FloatType>(outTy.getElementType());
  if (!outFloatTy) return false;
  Block &blk = gen.getRegion().front();
  auto yieldOp = dyn_cast<linalg::YieldOp>(blk.getTerminator());
  if (!yieldOp || yieldOp.getNumOperands() != 1) return false;

  unsigned nIn = gen.getNumDpsInputs();
  if (inAttrs.size() != nIn) return false;
  auto maps = gen.getIndexingMapsArray();
  if (maps.size() != nIn + 1 || !maps.back().isIdentity()) return false;

  SmallVector<SmallVector<double>> inDoubles(nIn);
  SmallVector<SmallVector<int64_t>> inStrides(nIn);
  for (unsigned i = 0; i < nIn; ++i) {
    auto inTy = dyn_cast<RankedTensorType>(inAttrs[i].getType());
    if (!inTy || !inTy.hasStaticShape() || !isa<FloatType>(inTy.getElementType()))
      return false;
    inStrides[i].assign(inTy.getRank(), 1);
    for (int64_t r = inTy.getRank() - 2; r >= 0; --r) {
      inStrides[i][r] = inStrides[i][r + 1] * inTy.getDimSize(r + 1);
    }
    if (inAttrs[i].isSplat()) {
      inDoubles[i].push_back(inAttrs[i].getSplatValue<APFloat>().convertToDouble());
    } else {
      for (const APFloat &x : inAttrs[i].getValues<APFloat>()) {
        inDoubles[i].push_back(x.convertToDouble());
      }
    }
  }

  int64_t rank = outTy.getRank();
  int64_t total = outTy.getNumElements();
  SmallVector<int64_t> outStrides(rank, 1);
  for (int64_t r = rank - 2; r >= 0; --r) {
    outStrides[r] = outStrides[r + 1] * outTy.getDimSize(r + 1);
  }
  outFloats.clear();
  outFloats.reserve(total);
  SmallVector<int64_t> coords(rank);
  for (int64_t flat = 0; flat < total; ++flat) {
    int64_t rem = flat;
    for (int64_t r = 0; r < rank; ++r) {
      coords[r] = rem / outStrides[r];
      rem %= outStrides[r];
    }
    llvm::DenseMap<Value, double> env;
    llvm::DenseMap<Value, int64_t> ienv;
    for (unsigned i = 0; i < nIn; ++i) {
      int64_t inFlat = 0;
      if (inDoubles[i].size() > 1) {
        SmallVector<int64_t> inCoords = maps[i].compose(coords);
        for (size_t d = 0; d < inCoords.size(); ++d) {
          inFlat += inCoords[d] * inStrides[i][d];
        }
      }
      env[blk.getArgument(i)] = inDoubles[i][inFlat];
    }
    auto getD = [&](Value v, double &out) -> bool {
      auto it = env.find(v);
      if (it != env.end()) {
        out = it->second;
        return true;
      }
      if (auto c = v.getDefiningOp<arith::ConstantOp>()) {
        if (auto fa = dyn_cast<FloatAttr>(c.getValue())) {
          out = fa.getValueAsDouble();
          return true;
        }
      }
      return false;
    };
    auto getI = [&](Value v, int64_t &out) -> bool {
      auto it = ienv.find(v);
      if (it != ienv.end()) {
        out = it->second;
        return true;
      }
      if (auto c = v.getDefiningOp<arith::ConstantIntOp>()) {
        out = c.value();
        return true;
      }
      if (auto c = v.getDefiningOp<arith::ConstantIndexOp>()) {
        out = c.value();
        return true;
      }
      if (auto c = v.getDefiningOp<arith::ConstantOp>()) {
        if (auto ia = dyn_cast<IntegerAttr>(c.getValue())) {
          out = ia.getInt();
          return true;
        }
      }
      return false;
    };
    for (Operation &inner : blk.without_terminator()) {
      if (auto idxOp = dyn_cast<linalg::IndexOp>(&inner)) {
        uint64_t d = idxOp.getDim();
        if (d >= static_cast<uint64_t>(rank)) return false;
        ienv[idxOp.getResult()] = coords[d];
      } else if (auto cst = dyn_cast<arith::ConstantOp>(&inner)) {
        if (auto fa = dyn_cast<FloatAttr>(cst.getValue())) {
          env[cst.getResult()] = fa.getValueAsDouble();
        } else if (auto ia = dyn_cast<IntegerAttr>(cst.getValue())) {
          ienv[cst.getResult()] = ia.getInt();
        } else {
          return false;
        }
      } else if (auto op = dyn_cast<arith::IndexCastOp>(&inner)) {
        int64_t iv = 0;
        if (!getI(op.getIn(), iv)) return false;
        ienv[op.getResult()] = iv;
      } else if (auto op = dyn_cast<arith::SIToFPOp>(&inner)) {
        int64_t iv = 0;
        if (!getI(op.getIn(), iv)) return false;
        env[op.getResult()] = static_cast<double>(iv);
      } else if (auto op = dyn_cast<arith::UIToFPOp>(&inner)) {
        int64_t iv = 0;
        if (!getI(op.getIn(), iv)) return false;
        env[op.getResult()] = static_cast<double>(static_cast<uint64_t>(iv));
      } else if (auto op = dyn_cast<arith::ExtFOp>(&inner)) {
        double x = 0;
        if (!getD(op.getIn(), x)) return false;
        env[op.getResult()] = x;
      } else if (auto op = dyn_cast<arith::TruncFOp>(&inner)) {
        double x = 0;
        if (!getD(op.getIn(), x)) return false;
        APFloat ap(x);
        bool loses = false;
        ap.convert(cast<FloatType>(op.getType()).getFloatSemantics(),
                   APFloat::rmNearestTiesToEven, &loses);
        env[op.getResult()] = ap.convertToDouble();
      } else if (auto op = dyn_cast<arith::NegFOp>(&inner)) {
        double x = 0;
        if (!getD(op.getOperand(), x)) return false;
        env[op.getResult()] = -x;
      } else if (auto op = dyn_cast<arith::AddFOp>(&inner)) {
        double l = 0, r = 0;
        if (!getD(op.getLhs(), l) || !getD(op.getRhs(), r)) return false;
        env[op.getResult()] = l + r;
      } else if (auto op = dyn_cast<arith::SubFOp>(&inner)) {
        double l = 0, r = 0;
        if (!getD(op.getLhs(), l) || !getD(op.getRhs(), r)) return false;
        env[op.getResult()] = l - r;
      } else if (auto op = dyn_cast<arith::MulFOp>(&inner)) {
        double l = 0, r = 0;
        if (!getD(op.getLhs(), l) || !getD(op.getRhs(), r)) return false;
        env[op.getResult()] = l * r;
      } else if (auto op = dyn_cast<arith::DivFOp>(&inner)) {
        double l = 0, r = 0;
        if (!getD(op.getLhs(), l) || !getD(op.getRhs(), r) || r == 0.0)
          return false;
        env[op.getResult()] = l / r;
      } else if (auto op = dyn_cast<math::SinOp>(&inner)) {
        double x = 0;
        if (!getD(op.getOperand(), x)) return false;
        env[op.getResult()] = std::sin(x);
      } else if (auto op = dyn_cast<math::CosOp>(&inner)) {
        double x = 0;
        if (!getD(op.getOperand(), x)) return false;
        env[op.getResult()] = std::cos(x);
      } else if (auto op = dyn_cast<math::ExpOp>(&inner)) {
        double x = 0;
        if (!getD(op.getOperand(), x)) return false;
        env[op.getResult()] = std::exp(x);
      } else if (auto op = dyn_cast<math::SqrtOp>(&inner)) {
        double x = 0;
        if (!getD(op.getOperand(), x) || x < 0.0) return false;
        env[op.getResult()] = std::sqrt(x);
      } else if (auto op = dyn_cast<math::RsqrtOp>(&inner)) {
        double x = 0;
        if (!getD(op.getOperand(), x) || x <= 0.0) return false;
        env[op.getResult()] = 1.0 / std::sqrt(x);
      } else if (auto op = dyn_cast<math::PowFOp>(&inner)) {
        double l = 0, r = 0;
        if (!getD(op.getLhs(), l) || !getD(op.getRhs(), r)) return false;
        env[op.getResult()] = std::pow(l, r);
      } else {
        return false;
      }
    }
    double yVal = 0;
    if (!getD(yieldOp.getOperand(0), yVal)) return false;
    APFloat ap(yVal);
    bool loses = false;
    ap.convert(outFloatTy.getFloatSemantics(), APFloat::rmNearestTiesToEven,
               &loses);
    outFloats.push_back(ap);
  }
  return static_cast<int64_t>(outFloats.size()) == total;
}

static DenseElementsAttr extractConstAttrFromValue(
    Value v, mlir::ModuleOp moduleOp) {
  if (auto c = v.getDefiningOp<arith::ConstantOp>()) {
    if (auto d = dyn_cast<DenseElementsAttr>(c.getValue())) return d;
  }
  if (auto fc = v.getDefiningOp<IREE::Flow::TensorConstantOp>()) {
    if (auto d = dyn_cast<DenseElementsAttr>(fc.getValue())) return d;
  }
  if (auto sp = v.getDefiningOp<IREE::Flow::TensorSplatOp>()) {
    auto rTy = dyn_cast<RankedTensorType>(sp.getType());
    if (!rTy) return {};
    if (auto fc = sp.getValue().getDefiningOp<arith::ConstantOp>()) {
      if (auto fa = dyn_cast<FloatAttr>(fc.getValue())) {
        return DenseElementsAttr::get(rTy, ArrayRef<Attribute>{fa});
      }
    }
  }
  if (auto gl = v.getDefiningOp<IREE::Util::GlobalLoadOp>()) {
    if (moduleOp) {
      if (auto g = moduleOp.lookupSymbol<IREE::Util::GlobalOp>(gl.getGlobal())) {
        if (!g.getIsMutable()) {
          if (auto initVal = g.getInitialValue()) {
            if (auto d = dyn_cast<DenseElementsAttr>(*initVal)) return d;
          }
          DenseElementsAttr storedConst;
          moduleOp.walk([&](IREE::Util::InitializerOp initOp) {
            if (storedConst) return;
            initOp.walk([&](IREE::Util::GlobalStoreOp st) {
              if (st.getGlobal() == g.getSymName()) {
                if (auto c = st.getValue().getDefiningOp<arith::ConstantOp>()) {
                  if (auto d = dyn_cast<DenseElementsAttr>(c.getValue())) {
                    storedConst = d;
                  }
                }
              }
            });
          });
          if (storedConst) return storedConst;
        }
      }
    }
  }
  return {};
}

static void foldSmallConstFloatGenerics(mlir::ModuleOp moduleOp) {
  // 1. Fold top-level static float/bf16 linalg.generic ops (<= 4096 elems).
  for (int iter = 0; iter < 6; ++iter) {
    SmallVector<linalg::GenericOp> cands;
    moduleOp.walk([&](linalg::GenericOp gen) {
      if (isConstevalOnlyOp(gen)) return;
      if (gen.getNumReductionLoops() != 0 || gen.getNumResults() != 1) return;
      auto outTy = dyn_cast<RankedTensorType>(gen.getResult(0).getType());
      if (!outTy || !outTy.hasStaticShape() || outTy.getNumElements() <= 0 ||
          outTy.getNumElements() > 4096 ||
          !isa<FloatType>(outTy.getElementType())) {
        return;
      }
      auto maps = gen.getIndexingMapsArray();
      if (maps.size() != gen.getNumDpsInputs() + 1 || !maps.back().isIdentity())
        return;
      for (unsigned i = 0; i < gen.getNumDpsInputs(); ++i) {
        if (!maps[i].isProjectedPermutation()) return;
        if (!extractConstAttrFromValue(gen.getDpsInputOperand(i)->get(),
                                       moduleOp)) {
          return;
        }
      }
      cands.push_back(gen);
    });
    if (cands.empty()) break;
    bool any = false;
    for (auto gen : cands) {
      auto outTy = cast<RankedTensorType>(gen.getResult(0).getType());
      SmallVector<DenseElementsAttr> inAttrs;
      for (unsigned i = 0; i < gen.getNumDpsInputs(); ++i) {
        inAttrs.push_back(extractConstAttrFromValue(
            gen.getDpsInputOperand(i)->get(), moduleOp));
      }
      SmallVector<APFloat> resFloats;
      if (!evalFloatGenericAttr(gen, outTy, inAttrs, resFloats)) continue;
      OpBuilder b(gen);
      auto attr = DenseElementsAttr::get(outTy, resFloats);
      Value rep = arith::ConstantOp::create(b, gen.getLoc(), outTy, attr);
      gen.getResult(0).replaceAllUsesWith(rep);
      gen.erase();
      any = true;
    }
    if (!any) break;
  }

  // 2. Fold scf.for step-indexed constant float/bf16 DAGs (e.g. timestep
  //    sin/cos embeddings inside re-rolled iterative solver loops) into a
  //    single [K, ...] constant table + dynamic extract_slice for gather.
  SmallVector<scf::ForOp> loops;
  moduleOp.walk([&](scf::ForOp f) {
    if (!isConstevalOnlyOp(f) && !isInitOrConstevalOp(f)) loops.push_back(f);
  });
  for (scf::ForOp loop : loops) {
    APInt lbInt, ubInt, stepInt;
    if (!matchPattern(loop.getLowerBound(), m_ConstantInt(&lbInt)) ||
        !matchPattern(loop.getUpperBound(), m_ConstantInt(&ubInt)) ||
        !matchPattern(loop.getStep(), m_ConstantInt(&stepInt)) ||
        lbInt.getSExtValue() != 0 || stepInt.getSExtValue() != 1) {
      continue;
    }
    int64_t K = ubInt.getSExtValue();
    if (K < 2 || K > 64) continue;

    Value iv = loop.getInductionVar();
    llvm::DenseMap<Value, SmallVector<DenseElementsAttr>> stepVals;
    SmallVector<Operation *> foldedOps;

    for (Operation &op : *loop.getBody()) {
      if (auto es = dyn_cast<tensor::ExtractSliceOp>(&op)) {
        auto srcTy = dyn_cast<RankedTensorType>(es.getSourceType());
        auto dstTy = dyn_cast<RankedTensorType>(es.getType());
        DenseElementsAttr srcAttr =
            extractConstAttrFromValue(es.getSource(), moduleOp);
        if (!srcAttr || !srcTy || !dstTy || !srcTy.hasStaticShape() ||
            !dstTy.hasStaticShape() || !isa<FloatType>(dstTy.getElementType()) ||
            srcTy.getDimSize(0) != K || dstTy.getNumElements() > 16384 ||
            K * dstTy.getNumElements() > 262144) {
          continue;
        }
        auto offs = es.getStaticOffsets();
        auto sizes = es.getStaticSizes();
        auto strides = es.getStaticStrides();
        if (offs.empty() || !ShapedType::isDynamic(offs[0]) ||
            es.getOffsets()[0] != iv || sizes[0] != 1) {
          continue;
        }
        bool okStatic = llvm::all_of(strides, [](int64_t s) { return s == 1; });
        for (size_t d = 1; d < offs.size() && okStatic; ++d) {
          if (offs[d] != 0 || sizes[d] != srcTy.getDimSize(d)) okStatic = false;
        }
        if (!okStatic) continue;
        int64_t sliceElems = dstTy.getNumElements();
        SmallVector<APFloat> allSrc;
        if (srcAttr.isSplat()) {
          allSrc.assign(srcTy.getNumElements(),
                        srcAttr.getSplatValue<APFloat>());
        } else {
          for (const APFloat &f : srcAttr.getValues<APFloat>())
            allSrc.push_back(f);
        }
        SmallVector<DenseElementsAttr> perStep(K);
        for (int64_t k = 0; k < K; ++k) {
          ArrayRef<APFloat> sl(allSrc.data() + k * sliceElems, sliceElems);
          perStep[k] = DenseElementsAttr::get(dstTy, sl);
        }
        stepVals[es.getResult()] = std::move(perStep);
      } else if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(&op)) {
        Value src = op.getOperand(0);
        auto dstTy = dyn_cast<RankedTensorType>(op.getResult(0).getType());
        auto it = stepVals.find(src);
        if (it == stepVals.end() || !dstTy || !dstTy.hasStaticShape()) continue;
        SmallVector<DenseElementsAttr> perStep(K);
        for (int64_t k = 0; k < K; ++k) {
          perStep[k] = it->second[k].reshape(dstTy);
        }
        stepVals[op.getResult(0)] = std::move(perStep);
      } else if (auto gen = dyn_cast<linalg::GenericOp>(&op)) {
        if (gen.getNumReductionLoops() != 0 || gen.getNumResults() != 1)
          continue;
        auto outTy = dyn_cast<RankedTensorType>(gen.getResult(0).getType());
        if (!outTy || !outTy.hasStaticShape() || outTy.getNumElements() <= 0 ||
            outTy.getNumElements() > 16384 ||
            K * outTy.getNumElements() > 262144 ||
            !isa<FloatType>(outTy.getElementType())) {
          continue;
        }
        auto maps = gen.getIndexingMapsArray();
        if (maps.size() != gen.getNumDpsInputs() + 1 ||
            !maps.back().isIdentity()) {
          continue;
        }
        bool hasStepDep = false;
        bool allKnown = true;
        unsigned nIn = gen.getNumDpsInputs();
        SmallVector<DenseElementsAttr> invAttrs(nIn);
        SmallVector<const SmallVector<DenseElementsAttr> *> dynAttrs(nIn,
                                                                     nullptr);
        for (unsigned i = 0; i < nIn; ++i) {
          if (!maps[i].isProjectedPermutation()) {
            allKnown = false;
            break;
          }
          Value inV = gen.getDpsInputOperand(i)->get();
          auto it = stepVals.find(inV);
          if (it != stepVals.end()) {
            hasStepDep = true;
            dynAttrs[i] = &it->second;
          } else {
            DenseElementsAttr ca = extractConstAttrFromValue(inV, moduleOp);
            if (!ca) {
              allKnown = false;
              break;
            }
            invAttrs[i] = ca;
          }
        }
        if (!allKnown || !hasStepDep) continue;
        SmallVector<DenseElementsAttr> perStep(K);
        bool evalOk = true;
        for (int64_t k = 0; k < K; ++k) {
          SmallVector<DenseElementsAttr> curIn(nIn);
          for (unsigned i = 0; i < nIn; ++i) {
            curIn[i] = dynAttrs[i] ? (*dynAttrs[i])[k] : invAttrs[i];
          }
          SmallVector<APFloat> outF;
          if (!evalFloatGenericAttr(gen, outTy, curIn, outF)) {
            evalOk = false;
            break;
          }
          perStep[k] = DenseElementsAttr::get(outTy, outF);
        }
        if (!evalOk) continue;
        stepVals[gen.getResult(0)] = std::move(perStep);
        foldedOps.push_back(gen);
      } else if (auto cat = dyn_cast<tensor::ConcatOp>(&op)) {
        auto outTy = dyn_cast<RankedTensorType>(cat.getResult().getType());
        if (!outTy || !outTy.hasStaticShape() || outTy.getNumElements() <= 0 ||
            outTy.getNumElements() > 16384 ||
            K * outTy.getNumElements() > 262144 ||
            !isa<FloatType>(outTy.getElementType())) {
          continue;
        }
        bool hasStepDep = false;
        bool allKnown = true;
        unsigned nIn = cat.getInputs().size();
        SmallVector<DenseElementsAttr> invAttrs(nIn);
        SmallVector<const SmallVector<DenseElementsAttr> *> dynAttrs(nIn, nullptr);
        for (unsigned i = 0; i < nIn; ++i) {
          Value inV = cat.getInputs()[i];
          if (auto it = stepVals.find(inV); it != stepVals.end()) {
            hasStepDep = true;
            dynAttrs[i] = &it->second;
          } else if (auto ca = extractConstAttrFromValue(inV, moduleOp)) {
            invAttrs[i] = ca;
          } else {
            allKnown = false;
            break;
          }
        }
        if (!allKnown || !hasStepDep) continue;
        int64_t axis = cat.getDim();
        int64_t outer = 1;
        for (int64_t d = 0; d < axis; ++d) outer *= outTy.getDimSize(d);
        int64_t inner = 1;
        for (int64_t d = axis + 1; d < outTy.getRank(); ++d)
          inner *= outTy.getDimSize(d);
        SmallVector<DenseElementsAttr> perStep(K);
        for (int64_t k = 0; k < K; ++k) {
          SmallVector<SmallVector<APFloat>> inVals(nIn);
          for (unsigned i = 0; i < nIn; ++i) {
            DenseElementsAttr attr = dynAttrs[i] ? (*dynAttrs[i])[k] : invAttrs[i];
            if (attr.isSplat()) {
              auto rTy = cast<RankedTensorType>(cat.getInputs()[i].getType());
              inVals[i].assign(rTy.getNumElements(),
                               attr.getSplatValue<APFloat>());
            } else {
              for (const APFloat &f : attr.getValues<APFloat>())
                inVals[i].push_back(f);
            }
          }
          SmallVector<APFloat> outF;
          outF.reserve(outTy.getNumElements());
          for (int64_t o = 0; o < outer; ++o) {
            for (unsigned i = 0; i < nIn; ++i) {
              int64_t cDim =
                  cast<RankedTensorType>(cat.getInputs()[i].getType())
                      .getDimSize(axis);
              int64_t chunk = cDim * inner;
              int64_t base = o * chunk;
              for (int64_t idx = 0; idx < chunk; ++idx) {
                outF.push_back(inVals[i][base + idx]);
              }
            }
          }
          perStep[k] = DenseElementsAttr::get(outTy, outF);
        }
        stepVals[cat.getResult()] = std::move(perStep);
        foldedOps.push_back(cat);
      }
    }

    for (Operation *op : llvm::reverse(foldedOps)) {
      Value res = op->getResult(0);
      if (res.use_empty()) {
        op->erase();
        continue;
      }
      bool hasNonFoldedUse = llvm::any_of(res.getUsers(), [&](Operation *u) {
        return !stepVals.count(u->getNumResults() ? u->getResult(0) : Value{});
      });
      if (!hasNonFoldedUse) continue;
      const auto &perStep = stepVals[res];
      auto outTy = cast<RankedTensorType>(res.getType());
      SmallVector<int64_t> tblShape{K};
      tblShape.append(outTy.getShape().begin(), outTy.getShape().end());
      auto tblTy = RankedTensorType::get(tblShape, outTy.getElementType());
      SmallVector<APFloat> packed;
      packed.reserve(tblTy.getNumElements());
      for (int64_t k = 0; k < K; ++k) {
        if (perStep[k].isSplat()) {
          packed.append(outTy.getNumElements(),
                        perStep[k].getSplatValue<APFloat>());
        } else {
          for (const APFloat &f : perStep[k].getValues<APFloat>())
            packed.push_back(f);
        }
      }
      OpBuilder bOut(loop);
      Value tbl = arith::ConstantOp::create(
          bOut, loop.getLoc(), tblTy, DenseElementsAttr::get(tblTy, packed));
      OpBuilder bIn(op);
      SmallVector<int64_t> sliceShape{1};
      sliceShape.append(outTy.getShape().begin(), outTy.getShape().end());
      auto sliceTy = RankedTensorType::get(sliceShape, outTy.getElementType());
      SmallVector<OpFoldResult> offs{iv};
      SmallVector<OpFoldResult> sizes{bIn.getIndexAttr(1)};
      SmallVector<OpFoldResult> strides{bIn.getIndexAttr(1)};
      for (int64_t d : outTy.getShape()) {
        offs.push_back(bIn.getIndexAttr(0));
        sizes.push_back(bIn.getIndexAttr(d));
        strides.push_back(bIn.getIndexAttr(1));
      }
      Value sl = tensor::ExtractSliceOp::create(bIn, op->getLoc(), sliceTy, tbl,
                                                offs, sizes, strides);
      SmallVector<ReassociationIndices> re;
      if (outTy.getRank() > 0) {
        re.push_back({0, 1});
        for (int64_t r = 1; r < outTy.getRank(); ++r) re.push_back({r + 1});
      }
      Value rep = tensor::CollapseShapeOp::create(bIn, op->getLoc(), outTy, sl, re);
      res.replaceAllUsesWith(rep);
      op->erase();
    }
  }
}

static void splitMultiResultGenerics(mlir::ModuleOp moduleOp) {
  SmallVector<linalg::GenericOp> multi;
  moduleOp.walk([&](linalg::GenericOp gen) {
    if (isConstevalOnlyOp(gen)) return;
    if (gen.getNumResults() > 1) multi.push_back(gen);
  });
  for (auto gen : multi) {
    if (!gen || gen->use_empty()) continue;
    OpBuilder builder(gen);
    Location loc = gen.getLoc();
    auto yield = cast<linalg::YieldOp>(gen.getRegion().front().getTerminator());
    auto origMaps = gen.getIndexingMapsArray();
    unsigned nIn = gen.getNumDpsInputs();
    for (unsigned r = 0; r < gen.getNumResults(); ++r) {
      if (gen.getResult(r).use_empty()) continue;
      SmallVector<AffineMap> maps(origMaps.begin(), origMaps.begin() + nIn);
      maps.push_back(origMaps[nIn + r]);
      auto single = linalg::GenericOp::create(
          builder, loc, TypeRange{gen.getResult(r).getType()},
          gen.getInputs(), ValueRange{gen.getDpsInitOperand(r)->get()}, maps,
          gen.getIteratorTypesArray(),
          [&](OpBuilder &rb, Location bLoc, ValueRange args) {
            IRMapping mp;
            Block &origBlk = gen.getRegion().front();
            for (unsigned i = 0; i < nIn; ++i) {
              mp.map(origBlk.getArgument(i), args[i]);
            }
            mp.map(origBlk.getArgument(nIn + r), args[nIn]);
            for (Operation &inner : origBlk.without_terminator()) {
              rb.clone(inner, mp);
            }
            linalg::YieldOp::create(rb, bLoc,
                                    mp.lookupOrDefault(yield.getOperand(r)));
          });
      single->setDiscardableAttrs(
          gen->getDiscardableAttrDictionary().getValue());
      gen.getResult(r).replaceAllUsesWith(single.getResult(0));
    }
    if (gen->use_empty()) gen.erase();
  }
}

static int64_t lowerTier2FillToSplat(mlir::ModuleOp moduleOp) {
  int64_t count = 0;
  SmallVector<linalg::FillOp> fills;
  moduleOp.walk([&](linalg::FillOp op) {
    if (!isConstevalOnlyOp(op)) fills.push_back(op);
  });
  for (auto fill : fills) {
    if (!fill || fill.getNumResults() != 1) continue;
    auto outTy = dyn_cast<RankedTensorType>(fill.getResult(0).getType());
    if (!outTy || !outTy.hasStaticShape()) continue;
    Value scal = fill.getInputs()[0];
    if (scal.getType() != outTy.getElementType()) continue;
    OpBuilder builder(fill);
    auto splat = IREE::Flow::TensorSplatOp::create(
        builder, fill.getLoc(), outTy, scal, ValueRange{});
    fill.getResult(0).replaceAllUsesWith(splat.getResult());
    fill.erase();
    count++;
  }
  return count;
}

static int64_t lowerTier2ConvOps(mlir::ModuleOp moduleOp, bool enablePdl,
                                 int64_t &cmdCounter) {
  int64_t count = 0;
  auto emitPatchConv = [&](Operation *convOp, Value input, Value weight,
                           int64_t batch, int64_t inC, int64_t outC,
                           int64_t inT, int64_t inH, int64_t inW, int64_t outT,
                           int64_t outH, int64_t outW, int64_t kT, int64_t kH,
                           int64_t kW, bool isChw, bool outNchw,
                           Value origOut) -> bool {
    auto inTy = dyn_cast<RankedTensorType>(input.getType());
    auto wTy = dyn_cast<RankedTensorType>(weight.getType());
    if (!inTy || !wTy || !inTy.hasStaticShape() || !wTy.hasStaticShape()) {
      return false;
    }
    Value targetVal = origOut;
    bool curOutNchw = outNchw;
    Type outElemTy = cast<RankedTensorType>(targetVal.getType()).getElementType();
    SmallVector<Operation *> deadOps;

    Value biasBf16, biasF32, posVal;
    auto extractBroadcast1DBias = [&](Value v, Value &b16, Value &b32) -> bool {
      Value cur = v;
      for (int bHop = 0; bHop < 3; ++bHop) {
        auto cTy = dyn_cast<RankedTensorType>(cur.getType());
        if (!cTy || !cTy.hasStaticShape()) return false;
        if (cTy.getRank() == 1 && cTy.getDimSize(0) == outC) {
          if (cTy.getElementType().isBF16()) b16 = cur;
          else if (cTy.getElementType().isF32()) b32 = cur;
          if (auto bg = cur.getDefiningOp<linalg::GenericOp>()) {
            if (bg.getNumDpsInputs() == 1 && bg.getNumReductionLoops() == 0 &&
                llvm::all_of(bg.getRegion().front(), [](Operation &o) {
                  return isa<arith::ExtFOp, arith::TruncFOp, linalg::YieldOp>(o);
                })) {
              cur = bg.getDpsInputOperand(0)->get();
              auto sTy = dyn_cast<RankedTensorType>(cur.getType());
              if (sTy && sTy.getRank() == 1 && sTy.getDimSize(0) == outC) {
                if (sTy.getElementType().isBF16()) b16 = cur;
                else if (sTy.getElementType().isF32()) b32 = cur;
              }
            }
          }
          return static_cast<bool>(b16 || b32);
        }
        if (auto bcast = cur.getDefiningOp<linalg::BroadcastOp>()) {
          cur = bcast.getInput();
          continue;
        }
        if (auto bg = cur.getDefiningOp<linalg::GenericOp>()) {
          if (bg.getNumDpsInputs() == 1 && bg.getNumReductionLoops() == 0 &&
              llvm::all_of(bg.getRegion().front(), [](Operation &o) {
                return isa<arith::ExtFOp, arith::TruncFOp, linalg::YieldOp>(o);
              })) {
            cur = bg.getDpsInputOperand(0)->get();
            continue;
          }
        }
        break;
      }
      return false;
    };

    for (int hop = 0; hop < 4; ++hop) {
      if (!targetVal.hasOneUse()) break;
      Operation *u = *targetVal.getUsers().begin();
      if (auto tr = dyn_cast<linalg::TransposeOp>(u)) {
        if (posVal) break;
        auto perm = tr.getPermutation();
        if (curOutNchw &&
            ((perm.size() == 4 && perm[0] == 0 && perm[1] == 2 &&
              perm[2] == 3 && perm[3] == 1) ||
             (perm.size() == 3 && perm[0] == 1 && perm[1] == 2 &&
              perm[2] == 0))) {
          curOutNchw = false;
          deadOps.push_back(u);
          targetVal = u->getResult(0);
          continue;
        }
      } else if (auto gen = dyn_cast<linalg::GenericOp>(u)) {
        if (gen.getNumReductionLoops() == 0 && gen.getNumDpsInputs() == 1) {
          bool onlyCastOrYield = llvm::all_of(gen.getRegion().front(), [](Operation &o) {
            return isa<arith::TruncFOp, arith::ExtFOp, linalg::YieldOp>(o);
          });
          auto maps = gen.getIndexingMapsArray();
          if (onlyCastOrYield && maps.size() == 2) {
            auto inGenTy = cast<RankedTensorType>(gen.getDpsInputOperand(0)->get().getType());
            auto outGenTy = cast<RankedTensorType>(gen.getResult(0).getType());
            if (posVal && outGenTy.getElementType() != inGenTy.getElementType()) {
              break;
            }
            SmallVector<int64_t> perm;
            Value trSrc;
            if (extractTransposePerm(gen, perm, trSrc)) {
              if (curOutNchw &&
                  ((perm.size() == 4 && perm[0] == 0 && perm[1] == 2 &&
                    perm[2] == 3 && perm[3] == 1) ||
                   (perm.size() == 3 && perm[0] == 1 && perm[1] == 2 &&
                    perm[2] == 0))) {
                if (posVal) break;
                curOutNchw = false;
              } else {
                break;
              }
            } else if (!maps[0].isIdentity() || !maps[1].isIdentity()) {
              break;
            }
            deadOps.push_back(gen);
            targetVal = gen.getResult(0);
            outElemTy = outGenTy.getElementType();
            continue;
          }
        } else if (gen.getNumReductionLoops() == 0 && gen.getNumDpsInputs() == 2) {
          bool onlyAdd = llvm::all_of(gen.getRegion().front(), [](Operation &o) {
            return isa<arith::AddFOp, linalg::YieldOp>(o);
          });
          Value other = (gen.getDpsInputOperand(0)->get() == targetVal)
                            ? gen.getDpsInputOperand(1)->get()
                            : gen.getDpsInputOperand(0)->get();
          auto otherTy = dyn_cast<RankedTensorType>(other.getType());
          auto tTy = dyn_cast<RankedTensorType>(targetVal.getType());
          auto outGenTy = dyn_cast<RankedTensorType>(gen.getResult(0).getType());
          auto maps = gen.getIndexingMapsArray();
          if (onlyAdd && otherTy && tTy && outGenTy &&
              otherTy.hasStaticShape() && outGenTy.hasStaticShape() &&
              maps.size() == 3 && maps[2].isIdentity()) {
            bool flippedNchw = false;
            bool mapsIdentity = maps[0].isIdentity() && maps[1].isIdentity();
            if (!mapsIdentity && curOutNchw && maps[0] == maps[1]) {
              MLIRContext *ctx = gen.getContext();
              if (tTy.getRank() == 4) {
                auto d0 = getAffineDimExpr(0, ctx), d1 = getAffineDimExpr(1, ctx),
                     d2 = getAffineDimExpr(2, ctx), d3 = getAffineDimExpr(3, ctx);
                if (maps[0] == AffineMap::get(4, 0, {d0, d3, d1, d2}, ctx)) {
                  flippedNchw = true;
                }
              } else if (tTy.getRank() == 3) {
                auto d0 = getAffineDimExpr(0, ctx), d1 = getAffineDimExpr(1, ctx),
                     d2 = getAffineDimExpr(2, ctx);
                if (maps[0] == AffineMap::get(3, 0, {d2, d0, d1}, ctx)) {
                  flippedNchw = true;
                }
              }
            }
            Value candB16, candB32;
            bool is1DBiasBcast = extractBroadcast1DBias(other, candB16, candB32);
            if (!biasBf16 && !biasF32 && is1DBiasBcast &&
                (mapsIdentity || flippedNchw)) {
              if (flippedNchw) curOutNchw = false;
              biasBf16 = candB16;
              biasF32 = candB32;
              deadOps.push_back(gen);
              targetVal = gen.getResult(0);
              outElemTy = outGenTy.getElementType();
              continue;
            }
            if (!biasBf16 && !biasF32 && otherTy.getNumElements() == outC &&
                otherTy.getElementType() == outGenTy.getElementType() &&
                (flippedNchw || maps[0].isIdentity())) {
              if (flippedNchw) curOutNchw = false;
              if (otherTy.getElementType().isBF16()) biasBf16 = other;
              else if (otherTy.getElementType().isF32()) biasF32 = other;
              deadOps.push_back(gen);
              targetVal = gen.getResult(0);
              outElemTy = outGenTy.getElementType();
              continue;
            }
            if (!posVal && !is1DBiasBcast && mapsIdentity &&
                otherTy.getShape() == tTy.getShape() &&
                otherTy.getElementType() == outGenTy.getElementType() &&
                otherTy.getElementType() == tTy.getElementType()) {
              posVal = other;
              deadOps.push_back(gen);
              targetVal = gen.getResult(0);
              outElemTy = outGenTy.getElementType();
              continue;
            }
          }
        }
      }
      break;
    }

    Value biasVal = outElemTy.isBF16() ? biasBf16
                                       : (outElemTy.isF32() ? biasF32 : Value{});
    if ((biasBf16 || biasF32) && !biasVal) {
      // Fallback safely: if bias dtype doesn't match final outElemTy, cast 1D bias.
      Value rawB = biasBf16 ? biasBf16 : biasF32;
      auto rbTy = cast<RankedTensorType>(rawB.getType());
      if (rbTy.getRank() > 1) {
        OpBuilder bTmp(deadOps.empty() ? convOp : deadOps.back());
        SmallVector<ReassociationIndices> re(1);
        for (int64_t i = 0; i < rbTy.getRank(); ++i) re[0].push_back(i);
        rawB = tensor::CollapseShapeOp::create(
                   bTmp, convOp->getLoc(),
                   RankedTensorType::get({outC}, rbTy.getElementType()), rawB, re)
                   .getResult();
      }
      OpBuilder bTmp(deadOps.empty() ? convOp : deadOps.back());
      std::string cSpec = "laser_elem_generic_sm120|op=cast,M=1,K=" +
                          std::to_string(outC) + ",bcast=0,dtype_in=" +
                          tier2DtypeToken(rbTy.getElementType()).str() +
                          ",dtype_out=" + tier2DtypeToken(outElemTy).str();
      biasVal = emitFlowCmdCall(
                    moduleOp, deadOps.empty() ? convOp : deadOps.back(), bTmp,
                    convOp->getLoc(), cSpec, tier2ChannelOf(convOp), enablePdl,
                    ValueRange{rawB},
                    TypeRange{RankedTensorType::get({outC}, outElemTy)},
                    cmdCounter)
                    .getResult(0);
    }

    Operation *anchor = deadOps.empty() ? convOp : deadOps.back();
    OpBuilder builder(anchor);
    Location loc = convOp->getLoc();
    int32_t ch = tier2ChannelOf(convOp);

    SmallVector<Value> ins{input, weight};
    if (biasVal) {
      auto bTy = cast<RankedTensorType>(biasVal.getType());
      if (bTy.getRank() > 1) {
        SmallVector<ReassociationIndices> re(1);
        for (int64_t i = 0; i < bTy.getRank(); ++i) re[0].push_back(i);
        biasVal = tensor::CollapseShapeOp::create(
                      builder, loc, RankedTensorType::get({outC}, bTy.getElementType()),
                      biasVal, re)
                      .getResult();
      }
      ins.push_back(biasVal);
    }
    if (posVal) {
      ins.push_back(posVal);
    }

    std::string spec = "laser_patch_conv_sm120|batch=" + std::to_string(batch) +
                       ",in_c=" + std::to_string(inC) +
                       ",out_c=" + std::to_string(outC) +
                       ",in_t=" + std::to_string(inT) +
                       ",in_h=" + std::to_string(inH) +
                       ",in_w=" + std::to_string(inW) +
                       ",kt=" + std::to_string(kT) +
                       ",kh=" + std::to_string(kH) +
                       ",kw=" + std::to_string(kW) +
                       ",out_h=" + std::to_string(outH) +
                       ",out_w=" + std::to_string(outW) +
                       ",is_chw=" + std::string(isChw ? "1" : "0") +
                       ",out_nchw=" + std::string(curOutNchw ? "1" : "0") +
                       ",has_bias=" + std::string(biasVal ? "1" : "0") +
                       ",has_residual=" + std::string(posVal ? "1" : "0") +
                       ",dtype_in=" + tier2DtypeToken(inTy.getElementType()).str() +
                       ",dtype_out=" + tier2DtypeToken(outElemTy).str();
    auto callOp = emitFlowCmdCall(
        moduleOp, anchor, builder, loc, spec, ch, enablePdl, ins,
        TypeRange{targetVal.getType()}, cmdCounter);
    targetVal.replaceAllUsesWith(callOp.getResult(0));
    for (Operation *d : llvm::reverse(deadOps)) {
      if (d->use_empty()) d->erase();
    }
    if (convOp->use_empty()) convOp->erase();
    count++;
    return true;
  };

  SmallVector<Operation *> convOps;
  moduleOp.walk([&](Operation *op) {
    if (isConstevalOnlyOp(op)) return;
    if (isa<linalg::Conv2DNchwFchwOp, linalg::Conv3DNcdhwFcdhwOp>(op)) {
      convOps.push_back(op);
    } else if (auto gen = dyn_cast<linalg::GenericOp>(op)) {
      if (gen.getNumDpsInputs() == 2 &&
          (((gen.getNumReductionLoops() == 3 || gen.getNumReductionLoops() == 4) &&
            gen.getNumParallelLoops() == 4) ||
           (gen.getNumReductionLoops() == 3 && gen.getNumParallelLoops() == 3))) {
        bool isConvBody = llvm::all_of(gen.getRegion().front(), [](Operation &o) {
          return isa<arith::ExtFOp, arith::MulFOp, arith::AddFOp, linalg::YieldOp>(o);
        });
        if (isConvBody) convOps.push_back(gen);
      }
    }
  });
  for (Operation *op : convOps) {
    if (!op || op->use_empty()) continue;
    if (auto c2 = dyn_cast<linalg::Conv2DNchwFchwOp>(op)) {
      auto iTy = cast<RankedTensorType>(c2.getInputs()[0].getType());
      auto wTy = cast<RankedTensorType>(c2.getInputs()[1].getType());
      auto oTy = cast<RankedTensorType>(c2.getResult(0).getType());
      emitPatchConv(op, c2.getInputs()[0], c2.getInputs()[1], iTy.getDimSize(0),
                    iTy.getDimSize(1), oTy.getDimSize(1), 1, iTy.getDimSize(2),
                    iTy.getDimSize(3), 1, oTy.getDimSize(2), oTy.getDimSize(3),
                    1, wTy.getDimSize(2), wTy.getDimSize(3), true, true,
                    c2.getResult(0));
    } else if (auto c3 = dyn_cast<linalg::Conv3DNcdhwFcdhwOp>(op)) {
      auto iTy = cast<RankedTensorType>(c3.getInputs()[0].getType());
      auto wTy = cast<RankedTensorType>(c3.getInputs()[1].getType());
      auto oTy = cast<RankedTensorType>(c3.getResult(0).getType());
      emitPatchConv(op, c3.getInputs()[0], c3.getInputs()[1], iTy.getDimSize(0),
                    iTy.getDimSize(1), oTy.getDimSize(1), iTy.getDimSize(2),
                    iTy.getDimSize(3), iTy.getDimSize(4), oTy.getDimSize(2),
                    oTy.getDimSize(3), oTy.getDimSize(4), wTy.getDimSize(2),
                    wTy.getDimSize(3), wTy.getDimSize(4), true, true,
                    c3.getResult(0));
    } else if (auto gen = dyn_cast<linalg::GenericOp>(op)) {
      Value in0 = gen.getDpsInputOperand(0)->get();
      Value in1 = gen.getDpsInputOperand(1)->get();
      auto t0 = dyn_cast<RankedTensorType>(in0.getType());
      auto t1 = dyn_cast<RankedTensorType>(in1.getType());
      auto oTy = dyn_cast<RankedTensorType>(gen.getResult(0).getType());
      if (!t0 || !t1 || !oTy || !t0.hasStaticShape() || !t1.hasStaticShape() ||
          !oTy.hasStaticShape()) {
        continue;
      }
      if (t0.getRank() == 5 && t1.getRank() == 5 && oTy.getRank() == 4 &&
          t0.getDimSize(1) == t1.getDimSize(1) &&
          t1.getDimSize(0) == oTy.getDimSize(1) &&
          t0.getDimSize(0) == oTy.getDimSize(0) &&
          t0.getDimSize(2) == t1.getDimSize(2)) {
        emitPatchConv(op, in0, in1, t0.getDimSize(0), t0.getDimSize(1),
                      t1.getDimSize(0), t0.getDimSize(2), t0.getDimSize(3),
                      t0.getDimSize(4), 1, oTy.getDimSize(2), oTy.getDimSize(3),
                      t1.getDimSize(2), t1.getDimSize(3), t1.getDimSize(4),
                      true, true, gen.getResult(0));
      } else if (t0.getRank() == 4 && t1.getRank() == 4 && oTy.getRank() == 4 &&
                 t0.getDimSize(1) == t1.getDimSize(1) &&
                 t1.getDimSize(0) == oTy.getDimSize(1) &&
                 t0.getDimSize(0) == oTy.getDimSize(0)) {
        emitPatchConv(op, in0, in1, t0.getDimSize(0), t0.getDimSize(1),
                      t1.getDimSize(0), 1, t0.getDimSize(2), t0.getDimSize(3),
                      1, oTy.getDimSize(2), oTy.getDimSize(3), 1,
                      t1.getDimSize(2), t1.getDimSize(3), true, true,
                      gen.getResult(0));
      } else if (t0.getRank() == 3 && t1.getRank() == 4 && oTy.getRank() == 3 &&
                 t0.getDimSize(0) == t1.getDimSize(1) &&
                 t1.getDimSize(0) == oTy.getDimSize(0) &&
                 oTy.getDimSize(1) > 0 && oTy.getDimSize(2) > 0) {
        emitPatchConv(op, in0, in1, 1, t0.getDimSize(0), t1.getDimSize(0), 1,
                      t0.getDimSize(1), t0.getDimSize(2), 1, oTy.getDimSize(1),
                      oTy.getDimSize(2), 1, t1.getDimSize(2), t1.getDimSize(3),
                      true, true, gen.getResult(0));
      }
    }
  }
  return count;
}

static int64_t lowerTier2GatherEmbedOps(mlir::ModuleOp moduleOp, bool enablePdl,
                                        int64_t &cmdCounter) {
  int64_t count = 0;
  SmallVector<linalg::GenericOp> gathers;
  moduleOp.walk([&](linalg::GenericOp gen) {
    if (isConstevalOnlyOp(gen)) return;
    if (gen.getNumReductionLoops() != 0 || gen.getNumResults() != 1) return;
    bool hasExtract = false;
    for (Operation &o : gen.getRegion().front()) {
      if (isa<tensor::ExtractOp>(o)) hasExtract = true;
    }
    if (hasExtract) gathers.push_back(gen);
  });
  for (auto gen : gathers) {
    if (!gen || gen->use_empty() || gen.getNumDpsInputs() < 1) continue;
    tensor::ExtractOp extOp = nullptr;
    for (Operation &o : gen.getRegion().front()) {
      if (auto ex = dyn_cast<tensor::ExtractOp>(o)) {
        if (extOp) {
          extOp = nullptr;
          break;
        }
        extOp = ex;
      }
    }
    if (!extOp || extOp.getIndices().size() < 2) continue;
    Value table = extOp.getTensor();
    auto tblTy = dyn_cast<RankedTensorType>(table.getType());
    auto resTy = dyn_cast<RankedTensorType>(gen.getResult(0).getType());
    if (!tblTy || !resTy || !tblTy.hasStaticShape() || !resTy.hasStaticShape() ||
        tblTy.getRank() < 2 || resTy.getRank() < 2) {
      continue;
    }
    Value idxVal = gen.getDpsInputOperand(0)->get();
    auto idxTy = dyn_cast<RankedTensorType>(idxVal.getType());
    if (!idxTy || !idxTy.hasStaticShape()) continue;
    int64_t K = tblTy.getDimSize(tblTy.getRank() - 1);
    if (resTy.getDimSize(resTy.getRank() - 1) != K) continue;
    int64_t M = resTy.getNumElements() / K;
    if (idxTy.getNumElements() != M) continue;
    int64_t N = tblTy.getNumElements() / K;

    OpBuilder builder(gen);
    Location loc = gen.getLoc();
    Value tbl2D = table;
    if (tblTy.getRank() != 2) {
      SmallVector<ReassociationIndices> re(2);
      for (int64_t i = 0; i < tblTy.getRank() - 1; ++i) re[0].push_back(i);
      re[1].push_back(tblTy.getRank() - 1);
      tbl2D = tensor::CollapseShapeOp::create(
                  builder, loc, RankedTensorType::get({N, K}, tblTy.getElementType()),
                  table, re)
                  .getResult();
    }
    Value idx1D = idxVal;
    if (idxTy.getRank() != 1) {
      SmallVector<ReassociationIndices> re(1);
      for (int64_t i = 0; i < idxTy.getRank(); ++i) re[0].push_back(i);
      idx1D = tensor::CollapseShapeOp::create(
                  builder, loc, RankedTensorType::get({M}, idxTy.getElementType()),
                  idxVal, re)
                  .getResult();
    }
    auto out2DTy = RankedTensorType::get({M, K}, resTy.getElementType());
    std::string spec = "laser_gather_embed_sm120|M=" + std::to_string(M) +
                       ",K=" + std::to_string(K) + ",N=" + std::to_string(N) +
                       ",dtype_in=" + tier2DtypeToken(tblTy.getElementType()).str() +
                       ",dtype_out=" + tier2DtypeToken(resTy.getElementType()).str() +
                       ",idx_dtype=" + tier2DtypeToken(idxTy.getElementType()).str();
    auto callOp = emitFlowCmdCall(
        moduleOp, gen, builder, loc, spec, tier2ChannelOf(gen), enablePdl,
        ValueRange{tbl2D, idx1D}, TypeRange{out2DTy}, cmdCounter);
    Value rep = callOp.getResult(0);
    if (resTy.getRank() != 2) {
      if (resTy.getRank() == 1) {
        SmallVector<ReassociationIndices> re{{0, 1}};
        rep = tensor::CollapseShapeOp::create(builder, loc, resTy, rep, re)
                  .getResult();
      } else {
        SmallVector<ReassociationIndices> re(2);
        for (int64_t i = 0; i < resTy.getRank() - 1; ++i) re[0].push_back(i);
        re[1].push_back(resTy.getRank() - 1);
        rep = tensor::ExpandShapeOp::create(builder, loc, resTy, rep, re)
                  .getResult();
      }
    }
    gen.getResult(0).replaceAllUsesWith(rep);
    gen.erase();
    count++;
  }
  return count;
}

static int64_t lowerTier2ResidualMatmuls(mlir::ModuleOp moduleOp, bool enablePdl,
                                         int64_t &cmdCounter) {
  int64_t count = 0;
  SmallVector<Operation *> matmuls;
  moduleOp.walk([&](Operation *op) {
    if (isConstevalOnlyOp(op)) return;
    if (isa<linalg::MatmulOp, linalg::BatchMatmulOp, linalg::MatmulTransposeBOp>(
            op) ||
        isBatchedContractionGeneric(op)) {
      matmuls.push_back(op);
    }
  });
  for (Operation *mm : matmuls) {
    if (!mm || mm->use_empty()) continue;
    Value aVal, bVal;
    int64_t batch = 1, M = 0, N = 0, K = 0;
    bool bAlreadyNK = false;
    if (auto mOp = dyn_cast<linalg::MatmulOp>(mm)) {
      aVal = mOp.getInputs()[0];
      bVal = mOp.getInputs()[1];
      auto aTy = dyn_cast<RankedTensorType>(aVal.getType());
      auto bTy = dyn_cast<RankedTensorType>(bVal.getType());
      if (!aTy || !bTy || aTy.getRank() != 2 || bTy.getRank() != 2) continue;
      auto maps = mOp.getIndexingMapsArray();
      MLIRContext *ctx = mm->getContext();
      auto d0 = getAffineDimExpr(0, ctx), d1 = getAffineDimExpr(1, ctx),
           d2 = getAffineDimExpr(2, ctx);
      if (maps.size() != 3 ||
          maps[0] != AffineMap::get(3, 0, {d0, d2}, ctx) ||
          maps[2] != AffineMap::get(3, 0, {d0, d1}, ctx)) {
        continue;
      }
      M = aTy.getDimSize(0);
      K = aTy.getDimSize(1);
      if (maps[1] == AffineMap::get(3, 0, {d2, d1}, ctx)) {
        if (bTy.getDimSize(0) != K) continue;
        N = bTy.getDimSize(1);
        bAlreadyNK = false;
      } else if (maps[1] == AffineMap::get(3, 0, {d1, d2}, ctx)) {
        if (bTy.getDimSize(1) != K) continue;
        N = bTy.getDimSize(0);
        bAlreadyNK = true;
      } else {
        continue;
      }
    } else if (auto mtOp = dyn_cast<linalg::MatmulTransposeBOp>(mm)) {
      aVal = mtOp.getInputs()[0];
      bVal = mtOp.getInputs()[1];
      auto aTy = dyn_cast<RankedTensorType>(aVal.getType());
      auto bTy = dyn_cast<RankedTensorType>(bVal.getType());
      if (!aTy || !bTy || aTy.getRank() != 2 || bTy.getRank() != 2) continue;
      M = aTy.getDimSize(0);
      K = aTy.getDimSize(1);
      N = bTy.getDimSize(0);
      bAlreadyNK = true;
    } else if (auto bmm = dyn_cast<linalg::BatchMatmulOp>(mm)) {
      aVal = bmm.getInputs()[0];
      bVal = bmm.getInputs()[1];
      auto aTy = dyn_cast<RankedTensorType>(aVal.getType());
      auto bTy = dyn_cast<RankedTensorType>(bVal.getType());
      if (!aTy || !bTy || aTy.getRank() != 3 ||
          (bTy.getRank() != 2 &&
           (bTy.getRank() != 3 ||
            (bTy.getDimSize(0) != aTy.getDimSize(0) &&
             bTy.getDimSize(0) != 1)))) {
        continue;
      }
      batch = aTy.getDimSize(0);
      M = batch * aTy.getDimSize(1);
      K = aTy.getDimSize(2);
      auto maps = bmm.getIndexingMapsArray();
      MLIRContext *ctx = mm->getContext();
      auto d0 = getAffineDimExpr(0, ctx), d1 = getAffineDimExpr(1, ctx),
           d2 = getAffineDimExpr(2, ctx), d3 = getAffineDimExpr(3, ctx);
      if (bTy.getRank() == 2) {
        if (maps[1] == AffineMap::get(4, 0, {d2, d3}, ctx)) {
          N = bTy.getDimSize(0);
          bAlreadyNK = true;
        } else {
          N = bTy.getDimSize(1);
          bAlreadyNK = false;
        }
      } else {
        if (maps[1] == AffineMap::get(4, 0, {d0, d2, d3}, ctx)) {
          N = bTy.getDimSize(1);
          bAlreadyNK = true;
        } else {
          N = bTy.getDimSize(2);
          bAlreadyNK = false;
        }
        if (batch > 1 && bTy.getDimSize(0) == batch) {
          OpBuilder tb(mm);
          Value uw = unwrapBatchInvariantB(tb, mm->getLoc(), bVal, batch,
                                           bAlreadyNK ? N : K,
                                           bAlreadyNK ? K : N);
          if (!uw) continue;
          bVal = uw;
        }
      }
      (void)d1;
    } else {
      int64_t seqLen = 0;
      bool isRank3Out = false;
      if (isBatchedContractionGeneric(mm, &batch, &seqLen, &N, &K, &isRank3Out)) {
        auto gen = cast<linalg::GenericOp>(mm);
        aVal = gen.getDpsInputOperand(0)->get();
        bVal = gen.getDpsInputOperand(1)->get();
        M = batch * seqLen;
        bAlreadyNK = true;
      } else {
        continue;
      }
    }
    if (batch < 1 || M <= 0 || N <= 0 || K <= 0) continue;

    OpBuilder builder(mm);
    Location loc = mm->getLoc();
    Value resV = mm->getResult(0);
    auto rTy = cast<RankedTensorType>(resV.getType());
    SmallVector<Operation *> dead;
    Value targetVal = resV;
    if (rTy.getElementType().isF32() && targetVal.hasOneUse()) {
      Value cur = targetVal;
      while (cur.hasOneUse()) {
        Operation *u = *cur.getUsers().begin();
        if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(u)) {
          dead.push_back(u);
          cur = u->getResult(0);
        } else {
          break;
        }
      }
      if (cur.hasOneUse()) {
        if (auto tg = dyn_cast<linalg::GenericOp>(*cur.getUsers().begin())) {
          if (isPureTruncF32ToBF16(tg)) {
            dead.push_back(tg);
            targetVal = tg.getResult(0);
          }
        }
      }
    }
    Value biasVal;
    auto tTy = cast<RankedTensorType>(targetVal.getType());
    if (tTy.getElementType().isBF16() &&
        (tTy.getRank() == 2 || tTy.getRank() == 3) && targetVal.hasOneUse()) {
      if (auto biasGen =
              dyn_cast<linalg::GenericOp>(*targetVal.getUsers().begin())) {
        Value foundBias;
        if (is1DBiasAdd(biasGen, targetVal, N, foundBias)) {
          auto fbTy = cast<RankedTensorType>(foundBias.getType());
          if (fbTy.getRank() > 1) {
            OpBuilder bTmp(biasGen);
            SmallVector<ReassociationIndices> re(1);
            for (int64_t dIdx = 0; dIdx < fbTy.getRank(); ++dIdx) {
              re[0].push_back(dIdx);
            }
            foundBias = tensor::CollapseShapeOp::create(
                            bTmp, biasGen->getLoc(),
                            RankedTensorType::get({N}, bTmp.getBF16Type()),
                            foundBias, re)
                            .getResult();
          }
          biasVal = foundBias;
          dead.push_back(biasGen);
          targetVal = biasGen.getResult(0);
          tTy = cast<RankedTensorType>(targetVal.getType());
        }
      }
    }
    Operation *anchor = dead.empty() ? mm : dead.back();
    builder.setInsertionPoint(anchor);
    Value a2d = collapseRank3BatchTo2D(builder, loc, aVal);
    Value b2d = isa<linalg::BatchMatmulOp>(mm)
                    ? collapseRank3BatchTo2D(builder, loc, bVal)
                    : bVal;
    Value bNK = bAlreadyNK ? b2d : prepareGemmBMatrixNK(builder, loc, b2d, K, N);

    int64_t effK = K;
    if ((K % 4) != 0) {
      effK = ((K + 3) / 4) * 4;
      Value zero = arith::ConstantOp::create(
          builder, loc, builder.getZeroAttr(builder.getBF16Type()));
      auto padA = IREE::Flow::TensorSplatOp::create(
          builder, loc, RankedTensorType::get({M, effK}, builder.getBF16Type()),
          zero, ValueRange{});
      auto padB = IREE::Flow::TensorSplatOp::create(
          builder, loc, RankedTensorType::get({N, effK}, builder.getBF16Type()),
          zero, ValueRange{});
      SmallVector<OpFoldResult> offs{builder.getIndexAttr(0), builder.getIndexAttr(0)};
      SmallVector<OpFoldResult> st{builder.getIndexAttr(1), builder.getIndexAttr(1)};
      a2d = tensor::InsertSliceOp::create(
                builder, loc, a2d, padA, offs,
                SmallVector<OpFoldResult>{builder.getIndexAttr(M),
                                          builder.getIndexAttr(K)},
                st)
                .getResult();
      bNK = tensor::InsertSliceOp::create(
                builder, loc, bNK, padB, offs,
                SmallVector<OpFoldResult>{builder.getIndexAttr(N),
                                          builder.getIndexAttr(K)},
                st)
                .getResult();
    }

    auto out2DTy = RankedTensorType::get({M, N}, builder.getBF16Type());
    std::string spec = "laser_cutlass_sm120_uncovered_gemm|M=" +
                       std::to_string(M) + ",N=" + std::to_string(N) +
                       ",K=" + std::to_string(effK) + ",prec=bf16";
    SmallVector<Value> ins{a2d, bNK};
    if (biasVal) {
      spec += ",has_bias=1";
      ins.push_back(biasVal);
    }
    auto callOp = emitFlowCmdCall(
        moduleOp, anchor, builder, loc, spec, tier2ChannelOf(mm), enablePdl,
        ins, TypeRange{out2DTy}, cmdCounter);
    Value rep = callOp.getResult(0);
    if (tTy.getRank() == 3) {
      rep = expand2DToRank3Batch(builder, loc, rep, batch);
    }
    if (tTy.getElementType().isF32()) {
      std::string castSpec =
          "laser_elem_generic_sm120|op=cast,M=" + std::to_string(M) +
          ",K=" + std::to_string(N) + ",bcast=0,dtype_in=bf16,dtype_out=f32";
      auto castCall = emitFlowCmdCall(
          moduleOp, anchor, builder, loc, castSpec, tier2ChannelOf(mm),
          enablePdl, ValueRange{callOp.getResult(0)},
          TypeRange{RankedTensorType::get({M, N}, builder.getF32Type())},
          cmdCounter);
      rep = castCall.getResult(0);
      if (tTy.getRank() == 3) {
        builder.setInsertionPointAfter(castCall);
        rep = expand2DToRank3Batch(builder, loc, rep, batch);
      }
    }
    targetVal.replaceAllUsesWith(rep);
    for (Operation *d : llvm::reverse(dead)) {
      if (d->use_empty()) d->erase();
    }
    if (mm->use_empty()) mm->erase();
    count++;
  }
  return count;
}

static int64_t lowerDynamicLoopExtractSlices(mlir::ModuleOp moduleOp,
                                             bool enablePdl,
                                             int64_t &cmdCounter) {
  int64_t count = 0;
  SmallVector<scf::ForOp> loops;
  moduleOp.walk([&](scf::ForOp f) {
    if (!isConstevalOnlyOp(f) && !isInitOrConstevalOp(f)) {
      loops.push_back(f);
    }
  });

  for (scf::ForOp forOp : loops) {
    Block *body = forOp.getBody();
    Value iv = forOp.getInductionVar();
    SmallVector<tensor::ExtractSliceOp> dynSlices;
    for (Operation &op : *body) {
      auto es = dyn_cast<tensor::ExtractSliceOp>(&op);
      if (!es || es.use_empty()) continue;
      auto srcTy = dyn_cast<RankedTensorType>(es.getSourceType());
      auto dstTy = dyn_cast<RankedTensorType>(es.getType());
      if (!srcTy || !dstTy || !srcTy.hasStaticShape() || !dstTy.hasStaticShape()) {
        continue;
      }
      auto offs = es.getStaticOffsets();
      auto sizes = es.getStaticSizes();
      auto strides = es.getStaticStrides();
      if (offs.size() != static_cast<size_t>(srcTy.getRank()) ||
          !ShapedType::isDynamic(offs[0]) || es.getOffsets()[0] != iv ||
          sizes[0] != 1) {
        continue;
      }
      bool restStaticOk = true;
      for (size_t d = 1; d < offs.size(); ++d) {
        if (offs[d] != 0 || ShapedType::isDynamic(sizes[d])) {
          restStaticOk = false;
          break;
        }
      }
      if (!restStaticOk ||
          !llvm::all_of(strides, [](int64_t s) { return s == 1; })) {
        continue;
      }
      dynSlices.push_back(es);
    }
    if (dynSlices.empty()) continue;

    APInt lbInt, stepInt;
    if (!matchPattern(forOp.getLowerBound(), m_ConstantInt(&lbInt)) ||
        !matchPattern(forOp.getStep(), m_ConstantInt(&stepInt)) ||
        stepInt.sle(0)) {
      continue;
    }

    OpBuilder bBefore(forOp);
    Location loc = forOp.getLoc();
    auto idx1DTy = RankedTensorType::get({1}, bBefore.getI32Type());
    Value initIdx = arith::ConstantOp::create(
        bBefore, loc,
        DenseIntElementsAttr::get(
            idx1DTy, ArrayRef<int32_t>{static_cast<int32_t>(lbInt.getSExtValue())}));
    SmallVector<Value> newInits(forOp.getInitArgs().begin(),
                                forOp.getInitArgs().end());
    newInits.push_back(initIdx);

    auto newFor = scf::ForOp::create(bBefore, loc, forOp.getLowerBound(),
                                     forOp.getUpperBound(), forOp.getStep(),
                                     newInits);
    if (auto a = forOp->getAttr("laser.solver_loop_steps"))
      newFor->setAttr("laser.solver_loop_steps", a);
    if (auto a = forOp->getAttr("laser.epoch"))
      newFor->setAttr("laser.epoch", a);
    if (auto a = forOp->getAttr("laser.lane"))
      newFor->setAttr("laser.lane", a);

    Block *newBody = newFor.getBody();
    if (!newBody->empty()) {
      newBody->back().erase();
    }
    unsigned origNumArgs = body->getNumArguments();
    for (unsigned a = 0; a < origNumArgs; ++a) {
      body->getArgument(a).replaceAllUsesWith(newBody->getArgument(a));
    }
    newBody->getOperations().splice(newBody->end(), body->getOperations());
    for (unsigned r = 0; r < forOp.getNumResults(); ++r) {
      forOp.getResult(r).replaceAllUsesWith(newFor.getResult(r));
    }
    forOp.erase();

    Value stepIdxArg = newBody->getArgument(origNumArgs);
    auto yld = cast<scf::YieldOp>(newBody->getTerminator());
    OpBuilder bYld(yld);
    std::string incSpec =
        "laser_elem_generic_sm120|op=affine,M=1,K=1,bcast=0,alpha=1.000000,"
        "beta=" +
        std::to_string(stepInt.getSExtValue()) +
        ".000000,dtype_in=i32,dtype_out=i32";
    int32_t chLoop = tier2ChannelOf(newFor);
    Value nextIdx =
        emitFlowCmdCall(moduleOp, yld, bYld, loc, incSpec, chLoop, enablePdl,
                        ValueRange{stepIdxArg}, TypeRange{idx1DTy}, cmdCounter)
            .getResult(0);
    yld.getResultsMutable().append(nextIdx);

    for (auto es : dynSlices) {
      auto srcTy = cast<RankedTensorType>(es.getSourceType());
      auto dstTy = cast<RankedTensorType>(es.getType());
      int64_t N = srcTy.getDimSize(0);
      int64_t K = srcTy.getNumElements() / N;
      OpBuilder bEs(es);
      Location eLoc = es.getLoc();
      auto tbl2DTy = RankedTensorType::get({N, K}, srcTy.getElementType());
      Value tbl2D = emitTier2ReshapeView(bEs, eLoc, es.getSource(), tbl2DTy);
      auto out2DTy = RankedTensorType::get({1, K}, srcTy.getElementType());
      std::string gSpec =
          "laser_gather_embed_sm120|M=1,K=" + std::to_string(K) +
          ",N=" + std::to_string(N) +
          ",dtype_in=" + tier2DtypeToken(srcTy.getElementType()).str() +
          ",dtype_out=" + tier2DtypeToken(dstTy.getElementType()).str() +
          ",idx_dtype=i32";
      Value gathered = emitFlowCmdCall(moduleOp, es, bEs, eLoc, gSpec,
                                       tier2ChannelOf(es), enablePdl,
                                       ValueRange{tbl2D, stepIdxArg},
                                       TypeRange{out2DTy}, cmdCounter)
                           .getResult(0);
      Value rep = (out2DTy == dstTy)
                      ? gathered
                      : emitTier2ReshapeView(bEs, eLoc, gathered, dstTy);
      es.getResult().replaceAllUsesWith(rep);
      es.erase();
      count++;
    }
  }
  return count;
}

static int64_t lowerTier2ViewSlicePadConcatOps(mlir::ModuleOp moduleOp,
                                              bool enablePdl,
                                              int64_t &cmdCounter) {
  int64_t count = lowerDynamicLoopExtractSlices(moduleOp, enablePdl, cmdCounter);

  SmallVector<tensor::ExtractSliceOp> extracts;
  moduleOp.walk([&](tensor::ExtractSliceOp op) {
    if (!isConstevalOnlyOp(op)) extracts.push_back(op);
  });
  for (auto es : extracts) {
    if (!es || es.use_empty()) continue;
    auto srcTy = dyn_cast<RankedTensorType>(es.getSourceType());
    auto dstTy = dyn_cast<RankedTensorType>(es.getType());
    if (!srcTy || !dstTy || !srcTy.hasStaticShape() || !dstTy.hasStaticShape() ||
        srcTy.getRank() > 6) {
      continue;
    }
    auto offs = es.getStaticOffsets();
    auto sizes = es.getStaticSizes();
    auto strides = es.getStaticStrides();
    if (llvm::any_of(offs, ShapedType::isDynamic) ||
        llvm::any_of(sizes, ShapedType::isDynamic) ||
        llvm::any_of(strides, ShapedType::isDynamic)) {
      continue;
    }
    bool allUnitStride =
        llvm::all_of(strides, [](int64_t s) { return s == 1; });
    bool fullExtent =
        allUnitStride && (srcTy.getShape() == ArrayRef<int64_t>(sizes)) &&
        llvm::all_of(offs, [](int64_t o) { return o == 0; });
    if (fullExtent) {
      if (srcTy == dstTy) {
        es.getResult().replaceAllUsesWith(es.getSource());
        es.erase();
        continue;
      }
      if (dstTy.getNumElements() == srcTy.getNumElements()) {
        OpBuilder builder(es);
        Value rep = emitTier2ReshapeView(builder, es.getLoc(), es.getSource(),
                                         dstTy);
        es.getResult().replaceAllUsesWith(rep);
        es.erase();
        continue;
      }
    }

    if (!allUnitStride) {
      int stridedAxis = -1;
      for (int i = 0; i < static_cast<int>(strides.size()); ++i) {
        if (strides[i] != 1) {
          if (stridedAxis >= 0) {
            stridedAxis = -2;
            break;
          }
          stridedAxis = i;
        }
      }
      if (stridedAxis == 0 && srcTy.getRank() == 2) {
        OpBuilder builder(es);
        int64_t N = srcTy.getDimSize(0), K = srcTy.getDimSize(1);
        int64_t M = sizes[0];
        std::string spec =
            "laser_gather_embed_sm120|M=" + std::to_string(M) +
            ",K=" + std::to_string(K) + ",N=" + std::to_string(N) +
            ",dtype_in=" + tier2DtypeToken(srcTy.getElementType()).str() +
            ",dtype_out=" + tier2DtypeToken(dstTy.getElementType()).str() +
            ",kv_seq_offset=" + std::to_string(offs[0]) +
            ",kv_seq_stride=" + std::to_string(strides[0]);
        auto unredTy = RankedTensorType::get(sizes, srcTy.getElementType());
        auto callOp = emitFlowCmdCall(
            moduleOp, es, builder, es.getLoc(), spec, tier2ChannelOf(es),
            enablePdl, ValueRange{es.getSource()}, TypeRange{unredTy},
            cmdCounter);
        Value rep = callOp.getResult(0);
        if (unredTy != dstTy) {
          rep = emitTier2ReshapeView(builder, es.getLoc(), rep, dstTy);
        }
        es.getResult().replaceAllUsesWith(rep);
        es.erase();
        count++;
      }
      continue;
    }

    OpBuilder builder(es);
    Location loc = es.getLoc();
    auto unredTy = RankedTensorType::get(sizes, srcTy.getElementType());
    std::string spec =
        "laser_slice_insert_pad_sm120|op=extract,nd=" +
        std::to_string(srcTy.getRank()) +
        ",shape=" + tier2JoinInts(srcTy.getShape()) +
        ",sub_shape=" + tier2JoinInts(sizes) +
        ",off=" + tier2JoinInts(offs) +
        ",dtype_in=" + tier2DtypeToken(srcTy.getElementType()).str();
    auto callOp = emitFlowCmdCall(moduleOp, es, builder, loc, spec,
                                  tier2ChannelOf(es), enablePdl,
                                  ValueRange{es.getSource()}, TypeRange{unredTy},
                                  cmdCounter);
    Value rep = callOp.getResult(0);
    if (unredTy != dstTy) {
      rep = emitTier2ReshapeView(builder, loc, rep, dstTy);
    }
    es.getResult().replaceAllUsesWith(rep);
    es.erase();
    count++;
  }

  SmallVector<tensor::PadOp> pads;
  moduleOp.walk([&](tensor::PadOp op) {
    if (!isConstevalOnlyOp(op)) pads.push_back(op);
  });
  for (auto pad : pads) {
    if (!pad || pad.use_empty() || pad.getNofold()) continue;
    auto srcTy = dyn_cast<RankedTensorType>(pad.getSourceType());
    auto dstTy = dyn_cast<RankedTensorType>(pad.getResultType());
    if (!srcTy || !dstTy || !srcTy.hasStaticShape() || !dstTy.hasStaticShape() ||
        srcTy.getRank() > 6) {
      continue;
    }
    ArrayRef<int64_t> lows = pad.getStaticLow();
    if (llvm::any_of(lows, ShapedType::isDynamic)) continue;
    Block &regBlk = pad.getRegion().front();
    auto yieldOp = dyn_cast<tensor::YieldOp>(regBlk.getTerminator());
    if (!yieldOp) continue;
    double padVal = 0.0;
    if (!getScalarFloatConst(yieldOp.getValue(), padVal)) padVal = 0.0;

    OpBuilder builder(pad);
    std::string spec =
        "laser_slice_insert_pad_sm120|op=pad,nd=" +
        std::to_string(dstTy.getRank()) +
        ",shape=" + tier2JoinInts(dstTy.getShape()) +
        ",sub_shape=" + tier2JoinInts(srcTy.getShape()) +
        ",off=" + tier2JoinInts(lows) +
        ",pad_val=" + std::to_string(padVal) +
        ",dtype_in=" + tier2DtypeToken(srcTy.getElementType()).str();
    auto callOp = emitFlowCmdCall(moduleOp, pad, builder, pad.getLoc(), spec,
                                  tier2ChannelOf(pad), enablePdl,
                                  ValueRange{pad.getSource()}, TypeRange{dstTy},
                                  cmdCounter);
    pad.getResult().replaceAllUsesWith(callOp.getResult(0));
    pad.erase();
    count++;
  }

  SmallVector<tensor::ConcatOp> concats;
  moduleOp.walk([&](tensor::ConcatOp op) {
    if (!isConstevalOnlyOp(op)) concats.push_back(op);
  });
  for (auto cat : concats) {
    if (!cat || cat.use_empty()) continue;
    auto dstTy = dyn_cast<RankedTensorType>(cat.getType());
    if (!dstTy || !dstTy.hasStaticShape() || dstTy.getRank() > 6) continue;
    int64_t axis = cat.getDim();
    auto emitConcatChunk = [&](OpBuilder &b, Location l, ValueRange inputs,
                               int32_t ch) -> Value {
      SmallVector<int64_t> outShape(dstTy.getShape().begin(),
                                    dstTy.getShape().end());
      SmallVector<int64_t> axLens;
      int64_t sumAx = 0;
      for (Value v : inputs) {
        auto vt = cast<RankedTensorType>(v.getType());
        axLens.push_back(vt.getDimSize(axis));
        sumAx += vt.getDimSize(axis);
      }
      outShape[axis] = sumAx;
      auto chunkTy = RankedTensorType::get(outShape, dstTy.getElementType());
      std::string spec =
          "laser_slice_insert_pad_sm120|op=concat,nd=" +
          std::to_string(dstTy.getRank()) +
          ",shape=" + tier2JoinInts(outShape) +
          ",sub_shape=" + tier2JoinInts(axLens) +
          ",axis=" + std::to_string(axis) +
          ",dtype_in=" + tier2DtypeToken(dstTy.getElementType()).str();
      return emitFlowCmdCall(moduleOp, cat, b, l, spec, ch, enablePdl, inputs,
                             TypeRange{chunkTy}, cmdCounter)
          .getResult(0);
    };
    OpBuilder builder(cat);
    SmallVector<Value> cur(cat.getInputs().begin(), cat.getInputs().end());
    int32_t ch = tier2ChannelOf(cat);
    while (cur.size() > 6) {
      SmallVector<Value> next;
      for (size_t i = 0; i < cur.size(); i += 6) {
        size_t end = std::min(cur.size(), i + 6);
        if (end - i == 1) {
          next.push_back(cur[i]);
        } else {
          next.push_back(emitConcatChunk(
              builder, cat.getLoc(), ArrayRef<Value>(cur).slice(i, end - i),
              ch));
        }
      }
      cur = std::move(next);
    }
    Value finalV = (cur.size() == 1)
                       ? cur[0]
                       : emitConcatChunk(builder, cat.getLoc(), cur, ch);
    cat.getResult().replaceAllUsesWith(finalV);
    cat.erase();
    count++;
  }

  SmallVector<tensor::InsertSliceOp> inserts;
  moduleOp.walk([&](tensor::InsertSliceOp op) {
    if (!isConstevalOnlyOp(op)) inserts.push_back(op);
  });
  for (auto ins : inserts) {
    if (!ins || ins.use_empty()) continue;
    auto srcTy = dyn_cast<RankedTensorType>(ins.getSourceType());
    auto dstTy = dyn_cast<RankedTensorType>(ins.getType());
    if (!srcTy || !dstTy || !srcTy.hasStaticShape() || !dstTy.hasStaticShape() ||
        dstTy.getRank() > 6) {
      continue;
    }
    auto offs = ins.getStaticOffsets();
    auto sizes = ins.getStaticSizes();
    auto strides = ins.getStaticStrides();
    if (llvm::any_of(offs, ShapedType::isDynamic) ||
        llvm::any_of(sizes, ShapedType::isDynamic) ||
        llvm::any_of(strides, ShapedType::isDynamic) ||
        !llvm::all_of(strides, [](int64_t s) { return s == 1; })) {
      continue;
    }
    bool identityInsert =
        (dstTy.getShape() == ArrayRef<int64_t>(sizes)) &&
        llvm::all_of(offs, [](int64_t o) { return o == 0; });
    OpBuilder builder(ins);
    Location loc = ins.getLoc();
    Value srcVal = ins.getSource();
    auto unredTy = RankedTensorType::get(sizes, dstTy.getElementType());
    if (srcTy != unredTy) {
      if (auto re = getReassociationIndicesForReshape(unredTy, srcTy)) {
        srcVal = tensor::ExpandShapeOp::create(builder, loc, unredTy, srcVal, *re)
                     .getResult();
      } else {
        continue;
      }
    }
    if (identityInsert) {
      ins.getResult().replaceAllUsesWith(srcVal);
      ins.erase();
      continue;
    }

    Value destVal = ins.getDest();
    bool destIsEmpty = isa_and_nonnull<tensor::EmptyOp>(destVal.getDefiningOp());
    bool destIsConstSplat = false;
    double padVal = 0.0;
    if (auto sp = dyn_cast_or_null<IREE::Flow::TensorSplatOp>(
            destVal.getDefiningOp())) {
      if (getScalarFloatConst(sp.getValue(), padVal)) destIsConstSplat = true;
    }
    if (destIsEmpty || destIsConstSplat) {
      std::string spec =
          "laser_slice_insert_pad_sm120|op=pad,nd=" +
          std::to_string(dstTy.getRank()) +
          ",shape=" + tier2JoinInts(dstTy.getShape()) +
          ",sub_shape=" + tier2JoinInts(sizes) +
          ",off=" + tier2JoinInts(offs) +
          ",pad_val=" + std::to_string(padVal) +
          ",dtype_in=" + tier2DtypeToken(dstTy.getElementType()).str();
      auto callOp = emitFlowCmdCall(moduleOp, ins, builder, loc, spec,
                                    tier2ChannelOf(ins), enablePdl,
                                    ValueRange{srcVal}, TypeRange{dstTy},
                                    cmdCounter);
      ins.getResult().replaceAllUsesWith(callOp.getResult(0));
    } else {
      std::string spec =
          "laser_slice_insert_pad_sm120|op=insert,nd=" +
          std::to_string(dstTy.getRank()) +
          ",shape=" + tier2JoinInts(dstTy.getShape()) +
          ",sub_shape=" + tier2JoinInts(sizes) +
          ",off=" + tier2JoinInts(offs) +
          ",dtype_in=" + tier2DtypeToken(dstTy.getElementType()).str();
      auto callOp = emitFlowCmdCall(
          moduleOp, ins, builder, loc, spec, tier2ChannelOf(ins), enablePdl,
          ValueRange{destVal, srcVal}, TypeRange{dstTy}, cmdCounter);
      ins.getResult().replaceAllUsesWith(callOp.getResult(0));
    }
    ins.erase();
    count++;
  }
  return count;
}

static bool extractTransposeOrCastPerm(Operation *op,
                                       SmallVectorImpl<int64_t> &perm,
                                       Value &srcVal) {
  if (extractTransposePerm(op, perm, srcVal)) return true;
  auto gen = dyn_cast_or_null<linalg::GenericOp>(op);
  if (!gen || gen.getNumDpsInputs() != 1 || gen.getNumReductionLoops() != 0 ||
      gen.getNumResults() != 1) {
    return false;
  }
  bool onlyCastOrYield = llvm::all_of(gen.getRegion().front(), [](Operation &o) {
    return isa<arith::TruncFOp, arith::ExtFOp, arith::SIToFPOp,
               arith::FPToSIOp, linalg::YieldOp>(o);
  });
  if (!onlyCastOrYield) return false;
  auto maps = gen.getIndexingMapsArray();
  auto inTy = dyn_cast<RankedTensorType>(gen.getDpsInputOperand(0)->get().getType());
  auto outTy = dyn_cast<RankedTensorType>(gen.getResult(0).getType());
  if (!inTy || !outTy || maps.size() != 2 ||
      inTy.getRank() != outTy.getRank()) {
    return false;
  }
  unsigned rank = inTy.getRank();
  auto isIdentityPerm = [](ArrayRef<int64_t> p) {
    for (size_t i = 0; i < p.size(); ++i) {
      if (p[i] != static_cast<int64_t>(i)) return false;
    }
    return true;
  };
  if (maps[1].isIdentity() && maps[0].isPermutation()) {
    perm.assign(rank, 0);
    for (unsigned i = 0; i < rank; ++i) {
      perm[maps[0].getDimPosition(i)] = i;
    }
    if (isIdentityPerm(perm)) return false;
    srcVal = gen.getDpsInputOperand(0)->get();
    return true;
  }
  if (maps[0].isIdentity() && maps[1].isPermutation()) {
    perm.clear();
    for (unsigned i = 0; i < rank; ++i) {
      perm.push_back(maps[1].getDimPosition(i));
    }
    if (isIdentityPerm(perm)) return false;
    srcVal = gen.getDpsInputOperand(0)->get();
    return true;
  }
  return false;
}

static int64_t lowerTier2TransposeOps(mlir::ModuleOp moduleOp, bool enablePdl,
                                      int64_t &cmdCounter) {
  int64_t count = 0;
  SmallVector<Operation *> trOps;
  moduleOp.walk([&](Operation *op) {
    if (isConstevalOnlyOp(op)) return;
    if (isa<linalg::TransposeOp, linalg::GenericOp>(op)) trOps.push_back(op);
  });
  for (Operation *op : trOps) {
    if (!op || op->use_empty()) continue;
    SmallVector<int64_t> perm;
    Value src;
    if (!extractTransposeOrCastPerm(op, perm, src)) continue;
    auto inTy = dyn_cast<RankedTensorType>(src.getType());
    auto outTy = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!inTy || !outTy || !inTy.hasStaticShape() || !outTy.hasStaticShape() ||
        perm.size() > 6 || perm.empty()) {
      continue;
    }
    // Check if permutation preserves relative order of all non-unit axes:
    // if so and dtypes match, transpose is a zero-copy reshape view!
    if (inTy.getElementType() == outTy.getElementType()) {
      SmallVector<int64_t> nonUnitOrder;
      for (int64_t d : perm) {
        if (inTy.getDimSize(d) > 1) nonUnitOrder.push_back(d);
      }
      bool strictlyIncreasing = true;
      for (size_t i = 1; i < nonUnitOrder.size(); ++i) {
        if (nonUnitOrder[i] <= nonUnitOrder[i - 1]) {
          strictlyIncreasing = false;
          break;
        }
      }
      if (strictlyIncreasing) {
        OpBuilder builder(op);
        Value view =
            emitTier2ReshapeView(builder, op->getLoc(), src, outTy);
        op->getResult(0).replaceAllUsesWith(view);
        op->erase();
        continue;
      }
    }
    OpBuilder builder(op);
    std::string spec =
        "laser_transpose_nd_sm120|nd=" + std::to_string(inTy.getRank()) +
        ",shape=" + tier2JoinInts(inTy.getShape()) +
        ",perm=" + tier2JoinInts(perm) +
        ",dtype_in=" + tier2DtypeToken(inTy.getElementType()).str() +
        ",dtype_out=" + tier2DtypeToken(outTy.getElementType()).str();
    auto callOp = emitFlowCmdCall(
        moduleOp, op, builder, op->getLoc(), spec, tier2ChannelOf(op),
        enablePdl, ValueRange{src}, TypeRange{outTy}, cmdCounter);
    op->getResult(0).replaceAllUsesWith(callOp.getResult(0));
    op->erase();
    count++;
  }
  return count;
}

static Value emitTier2SafeBroadcast(mlir::ModuleOp moduleOp,
                                    Operation *insertBefore,
                                    OpBuilder &builder, Location loc,
                                    Value src, RankedTensorType dstTy,
                                    AffineMap srcMap, int32_t channelId,
                                    bool enablePdl, int64_t &cmdCounter) {
  auto srcTy = dyn_cast<RankedTensorType>(src.getType());
  if (!srcTy || !srcTy.hasStaticShape() || !dstTy.hasStaticShape()) return Value{};
  // An indexing map describes each source dimension exactly once. Reject
  // rank-changing replacements or mismatched extents instead of emitting a
  // kernel whose (M*K) exceeds its intermediate buffer.
  if (srcMap.getNumResults() != static_cast<unsigned>(srcTy.getRank()) ||
      srcMap.getNumDims() != static_cast<unsigned>(dstTy.getRank()) ||
      srcMap.getNumSymbols() != 0)
    return {};
  if (srcTy == dstTy && srcMap.isIdentity()) return src;
  StringRef dIn = tier2DtypeToken(srcTy.getElementType());
  StringRef dOut = tier2DtypeToken(dstTy.getElementType());
  if (srcTy.getNumElements() == 1) {
    int64_t total = dstTy.getNumElements();
    std::string spec = "laser_elem_generic_sm120|op=cast,M=" +
                       std::to_string(total) + ",K=1,bcast=4,dtype_in=" +
                       dIn.str() + ",dtype_out=" + dOut.str();
    Value b = emitFlowCmdCall(moduleOp, insertBefore, builder, loc, spec,
                              channelId, enablePdl, ValueRange{src},
                              TypeRange{RankedTensorType::get({total},
                                                              dstTy.getElementType())},
                              cmdCounter)
                  .getResult(0);
    return emitTier2ReshapeView(builder, loc, b, dstTy);
  }

  int dstRank = dstTy.getRank();
  SmallVector<bool> mappedDim(dstRank, false);
  SmallVector<int64_t> mappedOrder;
  bool validDimOrder = true;
  SmallVector<int64_t> keptSrcDims;
  for (unsigned si = 0; si < srcMap.getNumResults(); ++si) {
    AffineExpr e = srcMap.getResult(si);
    if (auto de = dyn_cast<AffineDimExpr>(e)) {
      unsigned pos = de.getPosition();
      if (pos >= static_cast<unsigned>(dstRank) || mappedDim[pos] ||
          srcTy.getDimSize(si) != dstTy.getDimSize(pos)) {
        validDimOrder = false;
        break;
      }
      mappedDim[pos] = true;
      mappedOrder.push_back(static_cast<int64_t>(pos));
      keptSrcDims.push_back(srcTy.getDimSize(si));
    } else if (auto ce = dyn_cast<AffineConstantExpr>(e)) {
      if (ce.getValue() != 0 || srcTy.getDimSize(si) != 1) {
        validDimOrder = false;
        break;
      }
    } else {
      validDimOrder = false;
      break;
    }
  }
  int firstMapped = -1, lastMapped = -1;
  bool contiguousMapped = validDimOrder;
  for (int i = 0; i < dstRank; ++i) {
    if (mappedDim[i]) {
      if (firstMapped < 0) firstMapped = i;
      if (lastMapped >= 0 && lastMapped != i - 1) contiguousMapped = false;
      lastMapped = i;
    }
  }
  bool ascending = true;
  for (size_t k = 1; k < mappedOrder.size(); ++k) {
    if (mappedOrder[k] < mappedOrder[k - 1]) ascending = false;
  }
  if (!validDimOrder || firstMapped < 0) return {};
  // Equal cardinality permits a reshape only if non-unit dimensions
  // preserve their order. In particular, square transposes are not views.
  if (ascending && srcTy.getNumElements() == dstTy.getNumElements()) {
    Value v = src;
    if (dIn != dOut) {
      int64_t M, K;
      tier2FlattenMK(srcTy.getShape(), M, K);
      std::string spec = "laser_elem_generic_sm120|op=cast,M=" +
                         std::to_string(M) + ",K=" + std::to_string(K) +
                         ",bcast=0,dtype_in=" + dIn.str() +
                         ",dtype_out=" + dOut.str();
      v = emitFlowCmdCall(
              moduleOp, insertBefore, builder, loc, spec, channelId, enablePdl,
              ValueRange{v},
              TypeRange{RankedTensorType::get(srcTy.getShape(),
                                              dstTy.getElementType())},
              cmdCounter)
              .getResult(0);
    }
    if (srcTy.getShape() != dstTy.getShape()) {
      v = emitTier2ReshapeView(builder, loc, v, dstTy);
    }
    return v;
  }

  if (!contiguousMapped || !ascending) {
    if (dstRank > 6) return Value{};
    Value cur = src;
    if (keptSrcDims.size() != static_cast<size_t>(srcTy.getRank())) {
      if (keptSrcDims.empty()) {
        keptSrcDims.push_back(1);
      }
      cur = emitTier2ReshapeView(
          builder, loc, cur,
          RankedTensorType::get(keptSrcDims, srcTy.getElementType()));
    }
    SmallVector<int64_t> unmappedDims;
    int64_t bcastM = 1;
    for (int d = 0; d < dstRank; ++d) {
      if (!mappedDim[d]) {
        unmappedDims.push_back(d);
        bcastM *= dstTy.getDimSize(d);
      }
    }
    SmallVector<int64_t> interShape;
    SmallVector<int64_t> interDstDim;
    for (int64_t u : unmappedDims) {
      interShape.push_back(dstTy.getDimSize(u));
      interDstDim.push_back(u);
    }
    for (size_t k = 0; k < mappedOrder.size(); ++k) {
      interShape.push_back(keptSrcDims[k]);
      interDstDim.push_back(mappedOrder[k]);
    }
    if (static_cast<int>(interShape.size()) != dstRank) return Value{};
    int64_t srcElems = cast<RankedTensorType>(cur.getType()).getNumElements();
    if (bcastM > 1) {
      auto interTy = RankedTensorType::get(interShape, dstTy.getElementType());
      std::string spec = "laser_elem_generic_sm120|op=cast,M=" +
                         std::to_string(bcastM) + ",K=" +
                         std::to_string(srcElems) + ",bcast=4,dtype_in=" +
                         dIn.str() + ",dtype_out=" + dOut.str();
      cur = emitFlowCmdCall(moduleOp, insertBefore, builder, loc, spec,
                            channelId, enablePdl, ValueRange{cur},
                            TypeRange{interTy}, cmdCounter)
                .getResult(0);
    } else if (dIn != dOut) {
      int64_t M0, K0;
      tier2FlattenMK(interShape, M0, K0);
      auto interTy = RankedTensorType::get(interShape, dstTy.getElementType());
      std::string spec = "laser_elem_generic_sm120|op=cast,M=" +
                         std::to_string(M0) + ",K=" + std::to_string(K0) +
                         ",bcast=0,dtype_in=" + dIn.str() +
                         ",dtype_out=" + dOut.str();
      cur = emitFlowCmdCall(moduleOp, insertBefore, builder, loc, spec,
                            channelId, enablePdl, ValueRange{cur},
                            TypeRange{interTy}, cmdCounter)
                .getResult(0);
    } else {
      cur = emitTier2ReshapeView(
          builder, loc, cur,
          RankedTensorType::get(interShape, dstTy.getElementType()));
    }
    SmallVector<int64_t> perm(dstRank, 0);
    bool isId = true;
    for (int d = 0; d < dstRank; ++d) {
      int foundP = -1;
      for (int p = 0; p < dstRank; ++p) {
        if (interDstDim[p] == d) {
          foundP = p;
          break;
        }
      }
      if (foundP < 0) return Value{};
      perm[d] = foundP;
      if (foundP != d) isId = false;
    }
    if (!isId) {
      std::string trSpec =
          "laser_transpose_nd_sm120|nd=" + std::to_string(dstRank) +
          ",shape=" + tier2JoinInts(interShape) +
          ",perm=" + tier2JoinInts(perm) + ",dtype_in=" + dOut.str() +
          ",dtype_out=" + dOut.str();
      cur = emitFlowCmdCall(moduleOp, insertBefore, builder, loc, trSpec,
                            channelId, enablePdl, ValueRange{cur},
                            TypeRange{dstTy}, cmdCounter)
                .getResult(0);
    }
    return cur;
  }

  int64_t outer = 1, mid = 1, inner = 1;
  for (int i = 0; i < firstMapped; ++i) outer *= dstTy.getDimSize(i);
  for (int i = firstMapped; i <= lastMapped; ++i) mid *= dstTy.getDimSize(i);
  for (int i = lastMapped + 1; i < dstRank; ++i) inner *= dstTy.getDimSize(i);

  Value cur = src;
  StringRef curDIn = dIn;
  if (outer > 1) {
    auto midTy =
        RankedTensorType::get({outer, mid}, dstTy.getElementType());
    std::string spec = "laser_elem_generic_sm120|op=cast,M=" +
                       std::to_string(outer) + ",K=" + std::to_string(mid) +
                       ",bcast=4,dtype_in=" + curDIn.str() +
                       ",dtype_out=" + dOut.str();
    cur = emitFlowCmdCall(moduleOp, insertBefore, builder, loc, spec, channelId,
                          enablePdl, ValueRange{cur}, TypeRange{midTy},
                          cmdCounter)
              .getResult(0);
    curDIn = dOut;
  }
  if (inner > 1) {
    int64_t mAll = outer * mid;
    std::string spec = "laser_elem_generic_sm120|op=cast,M=" +
                       std::to_string(mAll) + ",K=" + std::to_string(inner) +
                       ",bcast=5,dtype_in=" + curDIn.str() +
                       ",dtype_out=" + dOut.str();
    cur = emitFlowCmdCall(moduleOp, insertBefore, builder, loc, spec, channelId,
                          enablePdl, ValueRange{cur}, TypeRange{dstTy},
                          cmdCounter)
              .getResult(0);
    return cur;
  }
  if (cast<RankedTensorType>(cur.getType()).getShape() != dstTy.getShape()) {
    cur = emitTier2ReshapeView(builder, loc, cur, dstTy);
  }
  return cur;
}

static int64_t lowerTier2BroadcastGenerics(mlir::ModuleOp moduleOp,
                                           bool enablePdl,
                                           int64_t &cmdCounter) {
  int64_t count = 0;
  SmallVector<linalg::GenericOp> gens;
  moduleOp.walk([&](linalg::GenericOp g) {
    if (isConstevalOnlyOp(g)) return;
    if (g.getNumDpsInputs() == 1 && g.getNumReductionLoops() == 0 &&
        g.getNumResults() == 1) {
      bool onlyCastOrYield = llvm::all_of(g.getRegion().front(), [](Operation &o) {
        return isa<arith::TruncFOp, arith::ExtFOp, arith::SIToFPOp,
                   arith::FPToSIOp, linalg::YieldOp>(o);
      });
      if (onlyCastOrYield) gens.push_back(g);
    }
  });
  for (auto gen : gens) {
    if (!gen || gen->use_empty()) continue;
    auto maps = gen.getIndexingMapsArray();
    if (maps.size() != 2 || !maps[1].isIdentity()) continue;
    auto outTy = dyn_cast<RankedTensorType>(gen.getResult(0).getType());
    auto inTy =
        dyn_cast<RankedTensorType>(gen.getDpsInputOperand(0)->get().getType());
    if (!outTy || !inTy || !outTy.hasStaticShape() || !inTy.hasStaticShape()) {
      continue;
    }
    OpBuilder builder(gen);
    Value bVal = emitTier2SafeBroadcast(
        moduleOp, gen, builder, gen.getLoc(), gen.getDpsInputOperand(0)->get(),
        outTy, maps[0], tier2ChannelOf(gen), enablePdl, cmdCounter);
    if (!bVal) continue;
    gen.getResult(0).replaceAllUsesWith(bVal);
    gen.erase();
    count++;
  }
  return count;
}

static int64_t lowerTier2ReductionGenerics(mlir::ModuleOp moduleOp,
                                           bool enablePdl,
                                           int64_t &cmdCounter) {
  int64_t count = 0;
  SmallVector<linalg::GenericOp> reds;
  moduleOp.walk([&](linalg::GenericOp g) {
    if (isConstevalOnlyOp(g)) return;
    if (g.getNumReductionLoops() == 1 && g.getNumDpsInputs() == 1 &&
        g.getNumResults() == 1) {
      reds.push_back(g);
    }
  });
  for (auto gen : reds) {
    if (!gen || gen->use_empty()) continue;
    Value in0 = gen.getDpsInputOperand(0)->get();
    auto inTy = dyn_cast<RankedTensorType>(in0.getType());
    auto outTy = dyn_cast<RankedTensorType>(gen.getResult(0).getType());
    if (!inTy || !outTy || !inTy.hasStaticShape() || !outTy.hasStaticShape()) {
      continue;
    }
    auto iters = gen.getIteratorTypesArray();
    int redLoopIdx = -1;
    for (int i = 0; i < static_cast<int>(iters.size()); ++i) {
      if (iters[i] == utils::IteratorType::reduction) {
        redLoopIdx = i;
        break;
      }
    }
    auto maps = gen.getIndexingMapsArray();
    if (redLoopIdx < 0 || maps.size() != 2 || !maps[0].isIdentity()) continue;
    StringRef redOpStr;
    bool hasExt = false;
    bool hasSq = false;
    bool okBody = true;
    for (Operation &o : gen.getRegion().front()) {
      if (isa<arith::ExtFOp>(o)) {
        hasExt = true;
      } else if (auto mp = dyn_cast<math::FPowIOp>(o)) {
        double p = 0;
        if (getScalarFloatConst(mp.getRhs(), p) && std::abs(p - 2.0) < 1e-3) {
          hasSq = true;
        } else {
          okBody = false;
        }
      } else if (auto m = dyn_cast<arith::MulFOp>(o)) {
        if (m.getLhs() == m.getRhs()) hasSq = true;
        else okBody = false;
      } else if (isa<arith::AddFOp>(o)) {
        redOpStr = "sum";
      } else if (isa<arith::MaximumFOp>(o)) {
        redOpStr = "max";
      } else if (!isa<linalg::YieldOp>(o)) {
        okBody = false;
      }
    }
    if (!okBody || redOpStr.empty()) continue;
    if (hasSq && redOpStr == "sum") redOpStr = "sum_sq";

    OpBuilder builder(gen);
    Location loc = gen.getLoc();
    int32_t ch = tier2ChannelOf(gen);
    Value curIn = in0;
    RankedTensorType curInTy = inTy;
    if (redLoopIdx != curInTy.getRank() - 1) {
      SmallVector<int64_t> perm;
      SmallVector<int64_t> permShape;
      for (int i = 0; i < curInTy.getRank(); ++i) {
        if (i != redLoopIdx) {
          perm.push_back(i);
          permShape.push_back(curInTy.getDimSize(i));
        }
      }
      perm.push_back(redLoopIdx);
      permShape.push_back(curInTy.getDimSize(redLoopIdx));
      Value emp = tensor::EmptyOp::create(builder, loc, permShape,
                                          curInTy.getElementType());
      curIn = linalg::TransposeOp::create(builder, loc, curIn, emp, perm)
                  .getResult()[0];
      curInTy = cast<RankedTensorType>(curIn.getType());
    }
    if (hasExt && curInTy.getElementType() != outTy.getElementType()) {
      int64_t M0, K0;
      tier2FlattenMK(curInTy.getShape(), M0, K0);
      auto castTy = RankedTensorType::get(curInTy.getShape(),
                                          outTy.getElementType());
      std::string castSpec =
          "laser_elem_generic_sm120|op=cast,M=" + std::to_string(M0) +
          ",K=" + std::to_string(K0) + ",bcast=0,dtype_in=" +
          tier2DtypeToken(curInTy.getElementType()).str() +
          ",dtype_out=" + tier2DtypeToken(outTy.getElementType()).str();
      curIn = emitFlowCmdCall(moduleOp, gen, builder, loc, castSpec, ch,
                              enablePdl, ValueRange{curIn}, TypeRange{castTy},
                              cmdCounter)
                  .getResult(0);
      curInTy = castTy;
    }

    int64_t M, K;
    tier2FlattenMK(curInTy.getShape(), M, K);
    std::string spec = "laser_reduce_generic_sm120|op=" + redOpStr.str() +
                       ",M=" + std::to_string(M) + ",K=" + std::to_string(K) +
                       ",dtype_in=" + tier2DtypeToken(curInTy.getElementType()).str() +
                       ",dtype_out=" + tier2DtypeToken(outTy.getElementType()).str();
    auto callOp = emitFlowCmdCall(moduleOp, gen, builder, loc, spec, ch,
                                  enablePdl, ValueRange{curIn},
                                  TypeRange{outTy}, cmdCounter);
    gen.getResult(0).replaceAllUsesWith(callOp.getResult(0));
    gen.erase();
    count++;
  }
  return count;
}

static bool matchAtomicScalarOpToken(Operation *op, StringRef &tok,
                                     bool &isBinary) {
  isBinary = false;
  if (isa<arith::NegFOp>(op)) { tok = "neg"; return true; }
  if (isa<math::ExpOp>(op)) { tok = "exp"; return true; }
  if (isa<math::Log1pOp>(op)) { tok = "log1p"; return true; }
  if (isa<math::AbsFOp>(op)) { tok = "abs"; return true; }
  if (isa<math::TanhOp>(op)) { tok = "tanh"; return true; }
  if (isa<math::RsqrtOp>(op)) { tok = "rsqrt"; return true; }
  if (isa<arith::TruncFOp, arith::ExtFOp, arith::SIToFPOp, arith::FPToSIOp>(op)) {
    tok = "cast";
    return true;
  }
  if (isa<arith::AddFOp>(op)) { tok = "add"; isBinary = true; return true; }
  if (isa<arith::SubFOp>(op)) { tok = "sub"; isBinary = true; return true; }
  if (isa<arith::MulFOp>(op)) { tok = "mul"; isBinary = true; return true; }
  if (isa<arith::DivFOp>(op)) { tok = "div"; isBinary = true; return true; }
  return false;
}

static int64_t lowerTier2ElementwiseGenerics(mlir::ModuleOp moduleOp,
                                             bool enablePdl,
                                             int64_t &cmdCounter) {
  int64_t count = 0;

  // 0. Fold multi-op softplus / neg_softplus DAGs:
  //    select(x > ~20, x, relu(x) + log1p(exp(-abs(x)))) -> softplus / neg_softplus
  auto matchSingleBodyOp = [](linalg::GenericOp g,
                              llvm::function_ref<bool(Operation &)> pred) {
    if (!g || g.getNumReductionLoops() != 0 || g.getNumResults() != 1) {
      return false;
    }
    int opCnt = 0;
    for (Operation &o : g.getRegion().front()) {
      if (isa<linalg::YieldOp>(o)) continue;
      if (!pred(o)) return false;
      opCnt++;
    }
    return opCnt >= 1;
  };
  SmallVector<linalg::GenericOp> selOps;
  moduleOp.walk([&](linalg::GenericOp g) {
    if (isConstevalOnlyOp(g)) return;
    if (g.getNumDpsInputs() == 3 && g.getNumReductionLoops() == 0 &&
        g.getNumResults() == 1 &&
        matchSingleBodyOp(g, [](Operation &o) { return isa<arith::SelectOp>(o); })) {
      selOps.push_back(g);
    }
  });
  for (auto selGen : selOps) {
    if (!selGen || selGen->use_empty()) continue;
    auto selOp = cast<arith::SelectOp>(*selGen.getRegion().front().begin());
    Block &selBlk = selGen.getRegion().front();
    if (selOp.getCondition() != selBlk.getArgument(0) ||
        selOp.getTrueValue() != selBlk.getArgument(1) ||
        selOp.getFalseValue() != selBlk.getArgument(2)) {
      continue;
    }
    auto cmpGen = selGen.getDpsInputOperand(0)->get().getDefiningOp<linalg::GenericOp>();
    Value xVal = selGen.getDpsInputOperand(1)->get();
    auto addGen = selGen.getDpsInputOperand(2)->get().getDefiningOp<linalg::GenericOp>();
    if (!cmpGen || !addGen || cmpGen.getNumDpsInputs() != 1 ||
        cmpGen.getDpsInputOperand(0)->get() != xVal ||
        addGen.getNumDpsInputs() != 2) {
      continue;
    }
    bool cmpOk = matchSingleBodyOp(cmpGen, [](Operation &o) {
      auto c = dyn_cast<arith::CmpFOp>(o);
      double thr = 0.0;
      return c &&
             (c.getPredicate() == arith::CmpFPredicate::OGT ||
              c.getPredicate() == arith::CmpFPredicate::UGT) &&
             getScalarFloatConst(c.getRhs(), thr) && thr >= 10.0;
    });
    bool addOk = matchSingleBodyOp(addGen, [](Operation &o) {
      return isa<arith::AddFOp>(o);
    });
    if (!cmpOk || !addOk) continue;

    Value addA = addGen.getDpsInputOperand(0)->get();
    Value addB = addGen.getDpsInputOperand(1)->get();
    auto isReluOfX = [&](Value v, linalg::GenericOp &reluG) -> bool {
      auto rg = v.getDefiningOp<linalg::GenericOp>();
      if (!rg || rg.getNumDpsInputs() != 1 ||
          rg.getDpsInputOperand(0)->get() != xVal ||
          rg.getNumReductionLoops() != 0) {
        return false;
      }
      arith::CmpFOp cOp = nullptr;
      arith::SelectOp sOp = nullptr;
      for (Operation &o : rg.getRegion().front()) {
        if (isa<linalg::YieldOp>(o)) continue;
        if (auto c = dyn_cast<arith::CmpFOp>(o)) cOp = c;
        else if (auto s = dyn_cast<arith::SelectOp>(o)) sOp = s;
        else return false;
      }
      double thr = 1.0;
      if (!cOp || !sOp || !getScalarFloatConst(cOp.getRhs(), thr) ||
          std::abs(thr) > 1e-6) {
        return false;
      }
      reluG = rg;
      return true;
    };
    auto isLog1pExpNegAbsOfX =
        [&](Value v, SmallVectorImpl<Operation *> &chain) -> bool {
      auto lg = v.getDefiningOp<linalg::GenericOp>();
      auto eg = lg ? lg.getDpsInputOperand(0)->get().getDefiningOp<linalg::GenericOp>()
                   : nullptr;
      auto ng = eg ? eg.getDpsInputOperand(0)->get().getDefiningOp<linalg::GenericOp>()
                   : nullptr;
      auto ag = ng ? ng.getDpsInputOperand(0)->get().getDefiningOp<linalg::GenericOp>()
                   : nullptr;
      if (!lg || !eg || !ng || !ag || ag.getNumDpsInputs() != 1 ||
          ag.getDpsInputOperand(0)->get() != xVal) {
        return false;
      }
      if (!matchSingleBodyOp(lg, [](Operation &o) { return isa<math::Log1pOp>(o); }) ||
          !matchSingleBodyOp(eg, [](Operation &o) { return isa<math::ExpOp>(o); }) ||
          !matchSingleBodyOp(ng, [](Operation &o) { return isa<arith::NegFOp>(o); }) ||
          !matchSingleBodyOp(ag, [](Operation &o) { return isa<math::AbsFOp>(o); })) {
        return false;
      }
      chain.assign({lg, eg, ng, ag});
      return true;
    };

    linalg::GenericOp reluGen;
    SmallVector<Operation *> logChain;
    if (!((isReluOfX(addA, reluGen) && isLog1pExpNegAbsOfX(addB, logChain)) ||
          (isReluOfX(addB, reluGen) && isLog1pExpNegAbsOfX(addA, logChain)))) {
      continue;
    }

    auto xTy = dyn_cast<RankedTensorType>(xVal.getType());
    auto selTy = dyn_cast<RankedTensorType>(selGen.getResult(0).getType());
    if (!xTy || !selTy || xTy.getShape() != selTy.getShape()) continue;

    linalg::GenericOp targetGen = selGen;
    bool isNeg = false;
    if (selGen.getResult(0).hasOneUse()) {
      if (auto ng = dyn_cast<linalg::GenericOp>(*selGen.getResult(0).getUsers().begin())) {
        if (ng.getNumDpsInputs() == 1 &&
            matchSingleBodyOp(ng, [](Operation &o) { return isa<arith::NegFOp>(o); })) {
          targetGen = ng;
          isNeg = true;
        }
      }
    }
    auto outTy = cast<RankedTensorType>(targetGen.getResult(0).getType());
    int64_t M, K;
    tier2FlattenMK(outTy.getShape(), M, K);
    OpBuilder builder(targetGen);
    std::string spec = std::string("laser_elem_generic_sm120|op=") +
                       (isNeg ? "neg_softplus" : "softplus") +
                       ",M=" + std::to_string(M) +
                       ",K=" + std::to_string(K) + ",bcast=0,dtype_in=" +
                       tier2DtypeToken(xTy.getElementType()).str() +
                       ",dtype_out=" +
                       tier2DtypeToken(outTy.getElementType()).str();
    auto callOp = emitFlowCmdCall(
        moduleOp, targetGen, builder, targetGen.getLoc(), spec,
        tier2ChannelOf(targetGen), enablePdl, ValueRange{xVal}, TypeRange{outTy},
        cmdCounter);
    targetGen.getResult(0).replaceAllUsesWith(callOp.getResult(0));
    if (isNeg && targetGen->use_empty()) targetGen->erase();
    if (selGen->use_empty()) selGen->erase();
    if (cmpGen->use_empty()) cmpGen->erase();
    if (addGen->use_empty()) addGen->erase();
    if (reluGen && reluGen->use_empty()) reluGen->erase();
    for (Operation *op : logChain) {
      if (op->use_empty()) op->erase();
    }
    count++;
  }

  SmallVector<linalg::GenericOp> gens;
  moduleOp.walk([&](linalg::GenericOp g) {
    if (isConstevalOnlyOp(g)) return;
    if (g.getNumReductionLoops() == 0 && g.getNumResults() == 1) {
      gens.push_back(g);
    }
  });

  for (auto gen : gens) {
    if (!gen || gen->use_empty()) continue;
    auto outTy = dyn_cast<RankedTensorType>(gen.getResult(0).getType());
    if (!outTy || !outTy.hasStaticShape()) continue;
    auto maps = gen.getIndexingMapsArray();
    unsigned nIn = gen.getNumDpsInputs();
    if (maps.size() != nIn + 1) continue;

    OpBuilder builder(gen);
    Location loc = gen.getLoc();
    int32_t ch = tier2ChannelOf(gen);

    AffineMap outMap = maps.back();
    if (!outMap.isIdentity() && !outMap.isPermutation()) continue;

    SmallVector<Value> normIns(nIn);
    SmallVector<AffineMap> normMaps(nIn);
    bool inputOk = true;
    for (unsigned i = 0; i < nIn; ++i) {
      Value v = gen.getDpsInputOperand(i)->get();
      auto vTy = dyn_cast<RankedTensorType>(v.getType());
      if (!vTy || !vTy.hasStaticShape()) {
        inputOk = false;
        break;
      }
      AffineMap im = maps[i];
      if (!outMap.isIdentity()) {
        im = im.compose(inversePermutation(outMap));
      }
      // A rank mismatch here indicates an invalid earlier replacement, not
      // a request to drop the unmatched dimensions when sorting the map.
      if (im.getNumResults() != static_cast<unsigned>(vTy.getRank()) ||
          im.getNumDims() != static_cast<unsigned>(outTy.getRank())) {
        gen.emitError("incompatible operand rank after layout fusion ")
            << vTy << " for " << AffineMapAttr::get(im) << " mapping to " << outTy;
        inputOk = false;
        break;
      }
      SmallVector<unsigned> usedDims;
      bool validMap = true;
      unsigned rIdx = 0;
      for (AffineExpr e : im.getResults()) {
        if (auto de = dyn_cast<AffineDimExpr>(e)) {
          usedDims.push_back(de.getPosition());
        } else if (auto ce = dyn_cast<AffineConstantExpr>(e)) {
          if (ce.getValue() != 0 ||
              rIdx >= static_cast<unsigned>(vTy.getRank()) ||
              vTy.getDimSize(rIdx) != 1) {
            validMap = false;
          }
        } else {
          validMap = false;
        }
        rIdx++;
      }
      if (!validMap) {
        inputOk = false;
        break;
      }
      bool ascending = true;
      for (size_t k = 1; k < usedDims.size(); ++k) {
        if (usedDims[k] <= usedDims[k - 1]) ascending = false;
      }
      if (!ascending) {
        SmallVector<int64_t> dimKey;
        dimKey.reserve(vTy.getRank());
        for (AffineExpr e : im.getResults()) {
          if (auto de = dyn_cast<AffineDimExpr>(e)) {
            dimKey.push_back(de.getPosition());
          } else {
            dimKey.push_back(outTy.getRank());
          }
        }
        SmallVector<int64_t> idxOrder(vTy.getRank());
        std::iota(idxOrder.begin(), idxOrder.end(), 0);
        std::stable_sort(
            idxOrder.begin(), idxOrder.end(),
            [&](int64_t a, int64_t b) { return dimKey[a] < dimKey[b]; });
        SmallVector<int64_t> trShape;
        SmallVector<AffineExpr> sortedExprs;
        for (int64_t d : idxOrder) {
          trShape.push_back(vTy.getDimSize(d));
          sortedExprs.push_back(im.getResult(d));
        }
        Value emp =
            tensor::EmptyOp::create(builder, loc, trShape, vTy.getElementType());
        v = linalg::TransposeOp::create(builder, loc, v, emp, idxOrder)
                .getResult()[0];
        im = AffineMap::get(outTy.getRank(), 0, sortedExprs, builder.getContext());
      }
      normIns[i] = v;
      normMaps[i] = im;
    }
    if (!inputOk) continue;

    if (nIn == 1) {
      bool hasAbs = false, hasExp = false, hasLog1p = false, hasCmp = false,
           hasSel = false, okSoftplus = true;
      for (Operation &o : gen.getRegion().front()) {
        if (isa<math::AbsFOp>(o)) hasAbs = true;
        else if (isa<math::ExpOp>(o)) hasExp = true;
        else if (isa<math::Log1pOp>(o)) hasLog1p = true;
        else if (isa<arith::CmpFOp>(o)) hasCmp = true;
        else if (isa<arith::SelectOp>(o)) hasSel = true;
        else if (!isa<arith::ExtFOp, arith::TruncFOp, arith::AddFOp,
                      arith::NegFOp, linalg::YieldOp>(o)) {
          okSoftplus = false;
        }
      }
      if (okSoftplus && hasAbs && hasExp && hasLog1p && hasSel && hasCmp) {
        auto yOp = cast<linalg::YieldOp>(gen.getRegion().front().getTerminator());
        bool isNeg =
            isa_and_nonnull<arith::NegFOp>(yOp.getOperand(0).getDefiningOp());
        auto in0Ty = cast<RankedTensorType>(normIns[0].getType());
        Value curIn = normIns[0];
        if (in0Ty.getShape() != outTy.getShape()) {
          curIn = emitTier2SafeBroadcast(
              moduleOp, gen, builder, loc, curIn,
              RankedTensorType::get(outTy.getShape(), in0Ty.getElementType()),
              normMaps[0], ch, enablePdl, cmdCounter);
          if (!curIn) continue;
          in0Ty = cast<RankedTensorType>(curIn.getType());
        }
        int64_t M, K;
        tier2FlattenMK(outTy.getShape(), M, K);
        std::string spec = std::string("laser_elem_generic_sm120|op=") +
                           (isNeg ? "neg_softplus" : "softplus") +
                           ",M=" + std::to_string(M) +
                           ",K=" + std::to_string(K) + ",bcast=0,dtype_in=" +
                           tier2DtypeToken(in0Ty.getElementType()).str() +
                           ",dtype_out=" +
                           tier2DtypeToken(outTy.getElementType()).str();
        auto callOp = emitFlowCmdCall(moduleOp, gen, builder, loc, spec, ch,
                                      enablePdl, ValueRange{curIn},
                                      TypeRange{outTy}, cmdCounter);
        gen.getResult(0).replaceAllUsesWith(callOp.getResult(0));
        gen.erase();
        count++;
        continue;
      }

      bool hasNeg = false, hasExpS = false, hasAddS = false, hasDivS = false,
           hasMulS = false, okSilu = true;
      for (Operation &o : gen.getRegion().front()) {
        if (isa<arith::NegFOp>(o)) hasNeg = true;
        else if (isa<math::ExpOp>(o)) hasExpS = true;
        else if (isa<arith::AddFOp>(o)) hasAddS = true;
        else if (isa<arith::DivFOp>(o)) hasDivS = true;
        else if (isa<arith::MulFOp>(o)) hasMulS = true;
        else if (!isa<arith::ConstantOp, arith::ExtFOp, arith::TruncFOp,
                      linalg::YieldOp>(o)) {
          okSilu = false;
        }
      }
      if (okSilu && hasNeg && hasExpS && hasAddS && hasDivS && hasMulS) {
        auto yOpS = cast<linalg::YieldOp>(gen.getRegion().front().getTerminator());
        Value ySrc = yOpS.getOperand(0);
        if (auto tr = dyn_cast_or_null<arith::TruncFOp>(ySrc.getDefiningOp())) {
          ySrc = tr.getIn();
        }
        if (auto mulOp = dyn_cast_or_null<arith::MulFOp>(ySrc.getDefiningOp())) {
          auto matchesX = [&](Value v) {
            if (v == gen.getRegion().front().getArgument(0)) return true;
            if (auto ex = dyn_cast_or_null<arith::ExtFOp>(v.getDefiningOp())) {
              return ex.getIn() == gen.getRegion().front().getArgument(0);
            }
            return false;
          };
          auto matchesSig = [&](Value v) {
            auto div = dyn_cast_or_null<arith::DivFOp>(v.getDefiningOp());
            if (!div) return false;
            double cOne = 0.0;
            if (!getScalarFloatConst(div.getLhs(), cOne) ||
                std::abs(cOne - 1.0) > 1e-4) {
              return false;
            }
            auto add = dyn_cast_or_null<arith::AddFOp>(div.getRhs().getDefiningOp());
            if (!add) return false;
            Value expV;
            double c1 = 0.0;
            if (getScalarFloatConst(add.getLhs(), c1) &&
                std::abs(c1 - 1.0) < 1e-4) {
              expV = add.getRhs();
            } else if (getScalarFloatConst(add.getRhs(), c1) &&
                       std::abs(c1 - 1.0) < 1e-4) {
              expV = add.getLhs();
            } else {
              return false;
            }
            auto exp = dyn_cast_or_null<math::ExpOp>(expV.getDefiningOp());
            if (!exp) return false;
            auto neg = dyn_cast_or_null<arith::NegFOp>(
                exp.getOperand().getDefiningOp());
            return neg && matchesX(neg.getOperand());
          };
          if ((matchesX(mulOp.getLhs()) && matchesSig(mulOp.getRhs())) ||
              (matchesX(mulOp.getRhs()) && matchesSig(mulOp.getLhs()))) {
            auto in0Ty = cast<RankedTensorType>(normIns[0].getType());
            Value curIn = normIns[0];
            if (in0Ty.getShape() != outTy.getShape()) {
              curIn = emitTier2SafeBroadcast(
                  moduleOp, gen, builder, loc, curIn,
                  RankedTensorType::get(outTy.getShape(),
                                        in0Ty.getElementType()),
                  normMaps[0], ch, enablePdl, cmdCounter);
              if (!curIn) continue;
              in0Ty = cast<RankedTensorType>(curIn.getType());
            }
            int64_t M, K;
            tier2FlattenMK(outTy.getShape(), M, K);
            std::string spec = "laser_elem_generic_sm120|op=silu,M=" +
                               std::to_string(M) + ",K=" + std::to_string(K) +
                               ",bcast=0,dtype_in=" +
                               tier2DtypeToken(in0Ty.getElementType()).str() +
                               ",dtype_out=" +
                               tier2DtypeToken(outTy.getElementType()).str();
            auto callOp = emitFlowCmdCall(moduleOp, gen, builder, loc, spec, ch,
                                          enablePdl, ValueRange{curIn},
                                          TypeRange{outTy}, cmdCounter);
            gen.getResult(0).replaceAllUsesWith(callOp.getResult(0));
            gen.erase();
            count++;
            continue;
          }
        }
      }

      bool hasErf = false, okGelu = true;
      for (Operation &o : gen.getRegion().front()) {
        if (isa<math::ErfOp>(o)) hasErf = true;
        else if (!isa<arith::ConstantOp, arith::ExtFOp, arith::TruncFOp,
                      arith::DivFOp, arith::MulFOp, arith::AddFOp,
                      math::SqrtOp, math::RsqrtOp, linalg::YieldOp>(o)) {
          okGelu = false;
        }
      }
      if (okGelu && hasErf) {
        auto in0Ty = cast<RankedTensorType>(normIns[0].getType());
        Value curIn = normIns[0];
        if (in0Ty.getShape() != outTy.getShape()) {
          curIn = emitTier2SafeBroadcast(
              moduleOp, gen, builder, loc, curIn,
              RankedTensorType::get(outTy.getShape(), in0Ty.getElementType()),
              normMaps[0], ch, enablePdl, cmdCounter);
          if (!curIn) continue;
          in0Ty = cast<RankedTensorType>(curIn.getType());
        }
        int64_t M, K;
        tier2FlattenMK(outTy.getShape(), M, K);
        std::string spec = "laser_elem_generic_sm120|op=gelu,M=" +
                           std::to_string(M) + ",K=" + std::to_string(K) +
                           ",bcast=0,dtype_in=" +
                           tier2DtypeToken(in0Ty.getElementType()).str() +
                           ",dtype_out=" +
                           tier2DtypeToken(outTy.getElementType()).str();
        auto callOp = emitFlowCmdCall(moduleOp, gen, builder, loc, spec, ch,
                                      enablePdl, ValueRange{curIn},
                                      TypeRange{outTy}, cmdCounter);
        gen.getResult(0).replaceAllUsesWith(callOp.getResult(0));
        gen.erase();
        count++;
        continue;
      }
    }

    struct ScalarVal {
      Value tensor;
      AffineMap map;
      bool isConst = false;
      double constVal = 0.0;
    };
    llvm::DenseMap<Value, ScalarVal> smap;
    Block &blk = gen.getRegion().front();
    for (unsigned i = 0; i < nIn; ++i) {
      smap[blk.getArgument(i)] = {normIns[i], normMaps[i], false, 0.0};
    }

    auto ensureFullTensor = [&](const ScalarVal &sv,
                                Type reqElemTy) -> Value {
      if (sv.isConst) {
        Type eTy = reqElemTy ? reqElemTy : outTy.getElementType();
        TypedAttr a = builder.getFloatAttr(eTy, sv.constVal);
        Value c = arith::ConstantOp::create(builder, loc, a);
        return IREE::Flow::TensorSplatOp::create(
                   builder, loc, RankedTensorType::get(outTy.getShape(), eTy), c,
                   ValueRange{})
            .getResult();
      }
      auto st = cast<RankedTensorType>(sv.tensor.getType());
      if (st.getShape() == outTy.getShape() &&
          (!reqElemTy || st.getElementType() == reqElemTy)) {
        return sv.tensor;
      }
      auto tgtTy = RankedTensorType::get(
          outTy.getShape(), reqElemTy ? reqElemTy : st.getElementType());
      return emitTier2SafeBroadcast(moduleOp, gen, builder, loc, sv.tensor,
                                    tgtTy, sv.map, ch, enablePdl, cmdCounter);
    };

    auto lookupOrConst = [&](Value v, ScalarVal &out) -> bool {
      auto it = smap.find(v);
      if (it != smap.end()) {
        out = it->second;
        return true;
      }
      double c = 0.0;
      if (getScalarFloatConst(v, c)) {
        out = {Value{}, AffineMap{}, true, c};
        return true;
      }
      return false;
    };

    auto emitBinaryTensor = [&](StringRef opTok, ScalarVal lhs, ScalarVal rhs,
                                Type outElemTy) -> Value {
      if (lhs.isConst && rhs.isConst) {
        double val = 0.0;
        if (opTok == "add") val = lhs.constVal + rhs.constVal;
        else if (opTok == "sub") val = lhs.constVal - rhs.constVal;
        else if (opTok == "mul") val = lhs.constVal * rhs.constVal;
        else if (opTok == "div") val = lhs.constVal / rhs.constVal;
        TypedAttr a = builder.getFloatAttr(outElemTy, val);
        Value c = arith::ConstantOp::create(builder, loc, a);
        return IREE::Flow::TensorSplatOp::create(
                   builder, loc,
                   RankedTensorType::get(outTy.getShape(), outElemTy), c,
                   ValueRange{})
            .getResult();
      }
      if (lhs.isConst || rhs.isConst) {
        const ScalarVal &tv = lhs.isConst ? rhs : lhs;
        double c = lhs.isConst ? lhs.constVal : rhs.constVal;
        bool cIsLhs = lhs.isConst;
        Value aFull = ensureFullTensor(tv, Type{});
        if (!aFull) return Value{};
        auto aTy = cast<RankedTensorType>(aFull.getType());
        int64_t M, K;
        tier2FlattenMK(outTy.getShape(), M, K);
        if (opTok == "div" && cIsLhs) {
          TypedAttr ca = builder.getFloatAttr(aTy.getElementType(), c);
          Value cOp = arith::ConstantOp::create(builder, loc, ca);
          Value c1 = IREE::Flow::TensorSplatOp::create(
                         builder, loc,
                         RankedTensorType::get({1}, aTy.getElementType()), cOp,
                         ValueRange{})
                         .getResult();
          std::string spec =
              "laser_elem_generic_sm120|op=div,M=" +
              std::to_string(outTy.getNumElements()) +
              ",K=1,bcast=4,dtype_in=" +
              tier2DtypeToken(aTy.getElementType()).str() + ",dtype_out=" +
              tier2DtypeToken(outElemTy).str();
          return emitFlowCmdCall(
                     moduleOp, gen, builder, loc, spec, ch, enablePdl,
                     ValueRange{c1, aFull},
                     TypeRange{RankedTensorType::get(outTy.getShape(), outElemTy)},
                     cmdCounter)
              .getResult(0);
        }
        double alpha = 1.0, beta = 0.0;
        if (opTok == "add") { alpha = 1.0; beta = c; }
        else if (opTok == "sub" && !cIsLhs) { alpha = 1.0; beta = -c; }
        else if (opTok == "sub" && cIsLhs) { alpha = -1.0; beta = c; }
        else if (opTok == "mul") { alpha = c; beta = 0.0; }
        else if (opTok == "div") { alpha = 1.0 / c; beta = 0.0; }
        std::string spec =
            "laser_elem_generic_sm120|op=affine,M=" + std::to_string(M) +
            ",K=" + std::to_string(K) + ",bcast=0,alpha=" +
            encodeF32(alpha) + ",beta=" + encodeF32(beta) +
            ",dtype_in=" + tier2DtypeToken(aTy.getElementType()).str() +
            ",dtype_out=" + tier2DtypeToken(outElemTy).str();
        return emitFlowCmdCall(
                   moduleOp, gen, builder, loc, spec, ch, enablePdl,
                   ValueRange{aFull},
                   TypeRange{RankedTensorType::get(outTy.getShape(), outElemTy)},
                   cmdCounter)
            .getResult(0);
      }

      Type lhsETy = cast<RankedTensorType>(lhs.tensor.getType()).getElementType();
      Type rhsETy = cast<RankedTensorType>(rhs.tensor.getType()).getElementType();
      Type commonInTy = (lhsETy.isF32() || rhsETy.isF32()) ? builder.getF32Type() : lhsETy;
      Value aFull = ensureFullTensor(lhs, commonInTy);
      if (!aFull) return Value{};
      Value bRaw = rhs.tensor;
      auto bTy = cast<RankedTensorType>(bRaw.getType());
      if (bTy.getElementType() != commonInTy) {
        int64_t bM, bK;
        tier2FlattenMK(bTy.getShape(), bM, bK);
        std::string cSpec = "laser_elem_generic_sm120|op=cast,M=" +
                            std::to_string(bM) + ",K=" + std::to_string(bK) +
                            ",bcast=0,dtype_in=" +
                            tier2DtypeToken(bTy.getElementType()).str() +
                            ",dtype_out=" + tier2DtypeToken(commonInTy).str();
        bRaw = emitFlowCmdCall(
                   moduleOp, gen, builder, loc, cSpec, ch, enablePdl,
                   ValueRange{bRaw},
                   TypeRange{RankedTensorType::get(bTy.getShape(), commonInTy)},
                   cmdCounter)
                   .getResult(0);
        bTy = cast<RankedTensorType>(bRaw.getType());
      }
      int64_t M, K;
      tier2FlattenMK(outTy.getShape(), M, K);
      int bcastMode = 0;
      std::string extraMeta;
      int outRank = outTy.getRank();
      SmallVector<int64_t> subDims(outRank, 1);
      bool mapAscending = true;
      int prevPos = -1;
      for (int bIdx = 0; bIdx < bTy.getRank(); ++bIdx) {
        if (bIdx >= static_cast<int>(rhs.map.getNumResults())) {
          mapAscending = false;
          break;
        }
        AffineExpr e = rhs.map.getResult(bIdx);
        if (auto de = dyn_cast<AffineDimExpr>(e)) {
          int pos = static_cast<int>(de.getPosition());
          if (pos <= prevPos || pos >= outRank) {
            mapAscending = false;
            break;
          }
          prevPos = pos;
          subDims[pos] = bTy.getDimSize(bIdx);
        } else {
          if (bTy.getDimSize(bIdx) != 1) {
            mapAscending = false;
            break;
          }
        }
      }
      int64_t subProd = 1;
      bool validSubDims = mapAscending;
      for (int d = 0; d < outRank; ++d) {
        subProd *= subDims[d];
        if (subDims[d] != 1 && subDims[d] != outTy.getDimSize(d)) {
          validSubDims = false;
        }
      }
      if (!validSubDims || subProd != bTy.getNumElements()) {
        bRaw = ensureFullTensor({bRaw, rhs.map, false, 0.0}, commonInTy);
        if (!bRaw) return Value{};
        bcastMode = 0;
      } else if (bTy.getShape() == outTy.getShape()) {
        bcastMode = 0;
      } else if (bTy.getNumElements() == 1) {
        bcastMode = 3;
      } else if (subDims.back() == K && bTy.getNumElements() == K) {
        bcastMode = 1;
      } else if (K > 1 && subDims.back() == 1 && bTy.getNumElements() == M) {
        bcastMode = 2;
      } else if (outRank <= 6) {
        bcastMode = 6;
        extraMeta = ",nd=" + std::to_string(outRank) +
                    ",shape=" + tier2JoinInts(outTy.getShape()) +
                    ",sub_shape=" + tier2JoinInts(subDims);
      } else {
        bRaw = ensureFullTensor({bRaw, rhs.map, false, 0.0}, commonInTy);
        if (!bRaw) return Value{};
        bcastMode = 0;
      }
      std::string spec = "laser_elem_generic_sm120|op=" + opTok.str() +
                         ",M=" + std::to_string(M) +
                         ",K=" + std::to_string(K) +
                         ",bcast=" + std::to_string(bcastMode) + extraMeta +
                         ",dtype_in=" + tier2DtypeToken(commonInTy).str() +
                         ",dtype_out=" + tier2DtypeToken(outElemTy).str();
      return emitFlowCmdCall(
                 moduleOp, gen, builder, loc, spec, ch, enablePdl,
                 ValueRange{aFull, bRaw},
                 TypeRange{RankedTensorType::get(outTy.getShape(), outElemTy)},
                 cmdCounter)
          .getResult(0);
    };

    auto isLosslessWidening = [](Type srcTy, Type dstTy) -> bool {
      return (srcTy.isBF16() && dstTy.isF32()) ||
             (srcTy.isF16() && (dstTy.isF32() || dstTy.isBF16()));
    };
    auto yOp = cast<linalg::YieldOp>(blk.getTerminator());

    // Fast path for 2-input linear combination `alpha * A + beta * B` (`op=axpby`)
    // with optional lossless input ExtFOp and output TruncFOp when shapes &
    // input dtypes match cleanly.
    if (nIn == 2 &&
        cast<RankedTensorType>(normIns[0].getType()).getShape() ==
            outTy.getShape() &&
        cast<RankedTensorType>(normIns[1].getType()).getShape() ==
            outTy.getShape() &&
        cast<RankedTensorType>(normIns[0].getType()).getElementType() ==
            cast<RankedTensorType>(normIns[1].getType()).getElementType()) {
      auto unwrapAxpbyTerm = [&](Value v, unsigned &argIdx, double &coeff) -> bool {
        coeff = 1.0;
        Value cur = v;
        if (auto mul = dyn_cast_or_null<arith::MulFOp>(cur.getDefiningOp())) {
          double c0 = 0.0, c1 = 0.0;
          if (getScalarFloatConst(mul.getRhs(), c1)) {
            coeff = c1;
            cur = mul.getLhs();
          } else if (getScalarFloatConst(mul.getLhs(), c0)) {
            coeff = c0;
            cur = mul.getRhs();
          } else {
            return false;
          }
        }
        if (auto ext = dyn_cast_or_null<arith::ExtFOp>(cur.getDefiningOp())) {
          if (!isLosslessWidening(ext.getIn().getType(), ext.getType())) {
            return false;
          }
          cur = ext.getIn();
        }
        if (auto ba = dyn_cast<BlockArgument>(cur)) {
          if (ba.getOwner() == &blk && ba.getArgNumber() < 2) {
            argIdx = ba.getArgNumber();
            return true;
          }
        }
        return false;
      };
      Value rootVal = yOp.getOperand(0);
      if (auto tr = dyn_cast_or_null<arith::TruncFOp>(rootVal.getDefiningOp())) {
        if (tr.getType() == outTy.getElementType()) {
          rootVal = tr.getIn();
        } else {
          rootVal = Value{};
        }
      }
      if (rootVal) {
        Operation *binOp = rootVal.getDefiningOp();
        bool isAdd = isa_and_nonnull<arith::AddFOp>(binOp);
        bool isSub = isa_and_nonnull<arith::SubFOp>(binOp);
        if (isAdd || isSub) {
          unsigned a0 = 0, a1 = 0;
          double c0 = 0.0, c1 = 0.0;
          if (unwrapAxpbyTerm(binOp->getOperand(0), a0, c0) &&
              unwrapAxpbyTerm(binOp->getOperand(1), a1, c1) &&
              a0 != a1) {
            if (isSub) c1 = -c1;
            double alpha = (a0 == 0) ? c0 : c1;
            double beta = (a0 == 0) ? c1 : c0;
            auto inElemTy =
                cast<RankedTensorType>(normIns[0].getType()).getElementType();
            int64_t M, K;
            tier2FlattenMK(outTy.getShape(), M, K);
            std::string spec =
                "laser_elem_generic_sm120|op=axpby,M=" + std::to_string(M) +
                ",K=" + std::to_string(K) + ",bcast=0,alpha=" +
                encodeF32(alpha) + ",beta=" + encodeF32(beta) +
                ",dtype_in=" + tier2DtypeToken(inElemTy).str() +
                ",dtype_out=" + tier2DtypeToken(outTy.getElementType()).str();
            auto callOp = emitFlowCmdCall(
                moduleOp, gen, builder, loc, spec, ch, enablePdl,
                ValueRange{normIns[0], normIns[1]}, TypeRange{outTy}, cmdCounter);
            gen.getResult(0).replaceAllUsesWith(callOp.getResult(0));
            gen.erase();
            count++;
            continue;
          }
        }
      }
    }

    bool decompOk = true;
    llvm::SmallPtrSet<Operation *, 4> absorbedTerminals;
    for (Operation &inner : blk.without_terminator()) {
      if (absorbedTerminals.contains(&inner)) continue;
      if (isa<arith::ConstantOp>(inner)) continue;
      if (auto ext = dyn_cast<arith::ExtFOp>(inner)) {
        ScalarVal arg;
        if (lookupOrConst(ext.getIn(), arg)) {
          if (arg.isConst) {
            smap[ext.getResult()] = {Value{}, AffineMap{}, true, arg.constVal};
            continue;
          }
          if (yOp.getOperand(0) != ext.getResult() &&
              isLosslessWidening(ext.getIn().getType(), ext.getType())) {
            smap[ext.getResult()] = arg;
            continue;
          }
        }
      }
      if (auto tr = dyn_cast<arith::TruncFOp>(inner)) {
        ScalarVal arg;
        if (lookupOrConst(tr.getIn(), arg) && arg.isConst) {
          smap[tr.getResult()] = {Value{}, AffineMap{}, true, arg.constVal};
          continue;
        }
      }
      if (auto mp = dyn_cast<math::FPowIOp>(inner)) {
        double p = 0;
        ScalarVal x;
        if (lookupOrConst(mp.getLhs(), x) &&
            getScalarFloatConst(mp.getRhs(), p) &&
            (std::abs(p - 2.0) < 1e-3 || std::abs(p - 3.0) < 1e-3)) {
          Value x2 = emitBinaryTensor("mul", x, x, mp.getType());
          if (!x2) { decompOk = false; break; }
          if (std::abs(p - 3.0) < 1e-3) {
            ScalarVal sx2{x2, builder.getMultiDimIdentityMap(outTy.getRank()),
                          false, 0.0};
            x2 = emitBinaryTensor("mul", sx2, x, mp.getType());
            if (!x2) { decompOk = false; break; }
          }
          smap[mp.getResult()] = {
              x2, builder.getMultiDimIdentityMap(outTy.getRank()), false, 0.0};
          continue;
        }
        decompOk = false;
        break;
      }
      if (auto sq = dyn_cast<math::SqrtOp>(inner)) {
        ScalarVal arg;
        if (lookupOrConst(sq.getOperand(), arg) && arg.isConst &&
            arg.constVal >= 0.0) {
          smap[sq.getResult()] = {Value{}, AffineMap{}, true,
                                  std::sqrt(arg.constVal)};
          continue;
        }
        decompOk = false;
        break;
      }
      if (isa<arith::TruncFOp, arith::ExtFOp>(inner)) {
        ScalarVal arg;
        if (lookupOrConst(inner.getOperand(0), arg) && arg.isConst) {
          smap[inner.getResult(0)] = {Value{}, AffineMap{}, true, arg.constVal};
          continue;
        }
      }
      StringRef tok;
      bool isBin = false;
      if (!matchAtomicScalarOpToken(&inner, tok, isBin)) {
        decompOk = false;
        break;
      }
      Type outOpElemTy = inner.getResult(0).getType();
      arith::TruncFOp fusedYieldTrunc = nullptr;
      if (inner.getResult(0).hasOneUse()) {
        if (auto tr = dyn_cast<arith::TruncFOp>(
                *inner.getResult(0).getUsers().begin())) {
          if (yOp.getOperand(0) == tr.getResult()) {
            fusedYieldTrunc = tr;
            outOpElemTy = tr.getType();
            absorbedTerminals.insert(tr);
          }
        }
      }
      if (isBin) {
        ScalarVal lhs, rhs;
        if (!lookupOrConst(inner.getOperand(0), lhs) ||
            !lookupOrConst(inner.getOperand(1), rhs)) {
          decompOk = false;
          break;
        }
        Value resT = emitBinaryTensor(tok, lhs, rhs, outOpElemTy);
        if (!resT) {
          decompOk = false;
          break;
        }
        ScalarVal outSv{resT, builder.getMultiDimIdentityMap(outTy.getRank()),
                        false, 0.0};
        smap[inner.getResult(0)] = outSv;
        if (fusedYieldTrunc) smap[fusedYieldTrunc.getResult()] = outSv;
      } else {
        ScalarVal arg;
        if (!lookupOrConst(inner.getOperand(0), arg) || arg.isConst) {
          decompOk = false;
          break;
        }
        Value aFull = ensureFullTensor(arg, Type{});
        if (!aFull) {
          decompOk = false;
          break;
        }
        auto aTy = cast<RankedTensorType>(aFull.getType());
        int64_t M, K;
        tier2FlattenMK(outTy.getShape(), M, K);
        std::string spec = "laser_elem_generic_sm120|op=" + tok.str() +
                           ",M=" + std::to_string(M) +
                           ",K=" + std::to_string(K) + ",bcast=0,dtype_in=" +
                           tier2DtypeToken(aTy.getElementType()).str() +
                           ",dtype_out=" +
                           tier2DtypeToken(outOpElemTy).str();
        Value resT =
            emitFlowCmdCall(moduleOp, gen, builder, loc, spec, ch, enablePdl,
                            ValueRange{aFull},
                            TypeRange{RankedTensorType::get(outTy.getShape(),
                                                             outOpElemTy)},
                            cmdCounter)
                .getResult(0);
        ScalarVal outSv{resT, builder.getMultiDimIdentityMap(outTy.getRank()),
                        false, 0.0};
        smap[inner.getResult(0)] = outSv;
        if (fusedYieldTrunc) smap[fusedYieldTrunc.getResult()] = outSv;
      }
    }
    if (!decompOk) continue;
    ScalarVal outSv;
    if (!lookupOrConst(yOp.getOperand(0), outSv)) continue;
    Value outFinal = ensureFullTensor(outSv, outTy.getElementType());
    if (!outFinal) continue;
    gen.getResult(0).replaceAllUsesWith(outFinal);
    gen.erase();
    count++;
  }
  return count;
}

static int64_t fuseTier2ElementwiseChains(mlir::ModuleOp moduleOp) {
  int64_t fused = 0;
  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<linalg::GenericOp> gens;
    moduleOp.walk([&](linalg::GenericOp g) {
      if (!isConstevalOnlyOp(g) && g.getNumReductionLoops() == 0 &&
          g.getNumResults() == 1) {
        gens.push_back(g);
      }
    });
    for (linalg::GenericOp cons : gens) {
      if (!cons || cons.use_empty()) continue;
      auto consOutTy = dyn_cast<RankedTensorType>(cons.getResult(0).getType());
      if (!consOutTy || !consOutTy.hasStaticShape() ||
          cons.getIndexingMapsArray().size() != cons.getNumDpsInputs() + 1 ||
          !cons.getIndexingMapsArray().back().isIdentity()) {
        continue;
      }
      for (unsigned inpIdx = 0; inpIdx < cons.getNumDpsInputs(); ++inpIdx) {
        OpOperand *opnd = cons.getDpsInputOperand(inpIdx);
        auto prod = dyn_cast_or_null<linalg::GenericOp>(opnd->get().getDefiningOp());
        if (!prod || prod == cons || !prod->hasOneUse() ||
            prod->getBlock() != cons->getBlock() ||
            prod.getNumReductionLoops() != 0 || prod.getNumResults() != 1) {
          continue;
        }
        auto prodTy = dyn_cast<RankedTensorType>(prod.getResult(0).getType());
        if (!prodTy || prodTy.getShape() != consOutTy.getShape() ||
            prod.getIndexingMapsArray().size() != prod.getNumDpsInputs() + 1 ||
            !prod.getIndexingMapsArray().back().isIdentity()) {
          continue;
        }
        if (!cons.getMatchingIndexingMap(opnd).isIdentity()) continue;
        SmallVector<Value> mergedIns;
        SmallVector<AffineMap> mergedMaps;
        auto addInput = [&](Value v, AffineMap m) {
          for (size_t k = 0; k < mergedIns.size(); ++k) {
            if (mergedIns[k] == v && mergedMaps[k] == m) {
              return static_cast<int>(k);
            }
          }
          mergedIns.push_back(v);
          mergedMaps.push_back(m);
          return static_cast<int>(mergedIns.size() - 1);
        };
        SmallVector<int> prodArgMap(prod.getNumDpsInputs());
        for (unsigned pi = 0; pi < prod.getNumDpsInputs(); ++pi) {
          prodArgMap[pi] = addInput(prod.getDpsInputOperand(pi)->get(),
                                    prod.getIndexingMapsArray()[pi]);
        }
        SmallVector<int> consArgMap(cons.getNumDpsInputs(), -1);
        for (unsigned ci = 0; ci < cons.getNumDpsInputs(); ++ci) {
          if (ci == inpIdx) continue;
          consArgMap[ci] = addInput(cons.getDpsInputOperand(ci)->get(),
                                    cons.getIndexingMapsArray()[ci]);
        }
        if (mergedIns.size() > 2) continue;

        mergedMaps.push_back(cons.getIndexingMapsArray().back());
        OpBuilder b(cons);
        auto fusedOp = linalg::GenericOp::create(
            b, cons.getLoc(), cons.getResultTypes(), mergedIns,
            cons.getDpsInits(), mergedMaps, cons.getIteratorTypesArray(),
            [&](OpBuilder &nb, Location loc, ValueRange bArgs) {
              IRMapping pMap;
              Block &pBlk = prod.getRegion().front();
              for (unsigned pi = 0; pi < prod.getNumDpsInputs(); ++pi) {
                pMap.map(pBlk.getArgument(pi), bArgs[prodArgMap[pi]]);
              }
              Value pYieldVal;
              for (Operation &po : pBlk) {
                if (auto y = dyn_cast<linalg::YieldOp>(po)) {
                  pYieldVal = pMap.lookupOrDefault(y.getOperand(0));
                } else {
                  nb.clone(po, pMap);
                }
              }
              IRMapping cMap;
              Block &cBlk = cons.getRegion().front();
              for (unsigned ci = 0; ci < cons.getNumDpsInputs(); ++ci) {
                cMap.map(cBlk.getArgument(ci),
                         (ci == inpIdx) ? pYieldVal : bArgs[consArgMap[ci]]);
              }
              for (Operation &co : cBlk) {
                nb.clone(co, cMap);
              }
            });
        cons.getResult(0).replaceAllUsesWith(fusedOp.getResult(0));
        cons.erase();
        prod.erase();
        fused++;
        changed = true;
        break;
      }
      if (changed) break;
    }
  }
  return fused;
}

static int64_t lowerTier2GenericSm120Ops(mlir::ModuleOp moduleOp, bool enablePdl,
                                        int64_t &cmdCounter) {
  int64_t total = 0;
  runTier2Dce(moduleOp);
  splitMultiResultGenerics(moduleOp);
  fuseTier2ElementwiseChains(moduleOp);
  total += lowerTier2ConvOps(moduleOp, enablePdl, cmdCounter);
  total += lowerTier2GatherEmbedOps(moduleOp, enablePdl, cmdCounter);
  total += lowerTier2ResidualMatmuls(moduleOp, enablePdl, cmdCounter);
  total += lowerTier2FillToSplat(moduleOp);
  total += lowerTier2ViewSlicePadConcatOps(moduleOp, enablePdl, cmdCounter);
  total += lowerTier2TransposeOps(moduleOp, enablePdl, cmdCounter);
  total += lowerTier2BroadcastGenerics(moduleOp, enablePdl, cmdCounter);
  total += lowerTier2ReductionGenerics(moduleOp, enablePdl, cmdCounter);
  total += lowerTier2ElementwiseGenerics(moduleOp, enablePdl, cmdCounter);
  total += lowerTier2TransposeOps(moduleOp, enablePdl, cmdCounter);
  total += lowerTier2FillToSplat(moduleOp);
  total += lowerTier2ViewSlicePadConcatOps(moduleOp, enablePdl, cmdCounter);
  runTier2Dce(moduleOp);
  return total;
}

static int64_t fuseTileMxfp8ResidualAdd(mlir::ModuleOp moduleOp, bool enablePdl,
                                         int64_t &cmdCounter) {
  llvm::StringMap<IREE::Flow::FuncOp> funcMap;
  for (auto fn : moduleOp.getOps<IREE::Flow::FuncOp>()) {
    funcMap[fn.getSymName()] = fn;
  }
  SmallVector<IREE::Flow::CallOp> tileCalls;
  moduleOp.walk([&](IREE::Flow::CallOp callOp) {
    if (callOp->getParentOfType<IREE::Util::InitializerOp>()) return;
    auto it = funcMap.find(callOp.getCallee());
    if (it == funcMap.end()) return;
    auto specAttr =
        it->second->getAttrOfType<StringAttr>("laser_hal.kernel_spec");
    if (!specAttr) return;
    StringRef sp = specAttr.getValue();
    if ((sp.starts_with("laser_curated_tile_mxfp8_sm120|") ||
         (sp.starts_with("laser_curated_tile_nvfp4_sm120|") &&
          sp.contains("sf=nk_tile128"))) &&
        !sp.contains(",N=0,") && !sp.contains("epi=") &&
        !sp.contains("has_residual=1") && !sp.contains("quant_out=") &&
        !sp.contains("dtype_out=f32") && callOp.getNumResults() == 1) {
      tileCalls.push_back(callOp);
    }
  });
  int64_t fused = 0;
  for (IREE::Flow::CallOp prodCall : tileCalls) {
    if (!prodCall || prodCall.use_empty()) continue;
    Value cur = prodCall.getResult(0);
    SmallVector<Operation *> shapeOps;
    while (cur && cur.hasOneUse()) {
      Operation *u = *cur.getUsers().begin();
      if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp,
              IREE::Flow::TensorReshapeOp>(u)) {
        shapeOps.push_back(u);
        cur = u->getResult(0);
      } else {
        break;
      }
    }
    if (!cur || !cur.hasOneUse()) continue;
    auto addCall = dyn_cast<IREE::Flow::CallOp>(*cur.getUsers().begin());
    if (!addCall || addCall->getBlock() != prodCall->getBlock() ||
        addCall.getNumOperands() != 2 || addCall.getNumResults() != 1) {
      continue;
    }
    auto aIt = funcMap.find(addCall.getCallee());
    if (aIt == funcMap.end()) continue;
    auto aSpecAttr =
        aIt->second->getAttrOfType<StringAttr>("laser_hal.kernel_spec");
    if (!aSpecAttr) continue;
    StringRef aSpec = aSpecAttr.getValue();
    if (!aSpec.starts_with("laser_elem_generic_sm120|op=add,") ||
        !aSpec.contains("bcast=0") || !aSpec.contains("dtype_in=bf16") ||
        !aSpec.contains("dtype_out=bf16")) {
      continue;
    }
    int resIdx = (addCall.getOperand(0) == cur)
                     ? 1
                     : ((addCall.getOperand(1) == cur) ? 0 : -1);
    if (resIdx < 0) continue;
    Value otherVal = addCall.getOperand(resIdx);
    auto prodFn = funcMap.lookup(prodCall.getCallee());
    if (!prodFn) continue;
    StringRef pSpec =
        prodFn->getAttrOfType<StringAttr>("laser_hal.kernel_spec").getValue();
    int64_t gM = parseSpecIntVal(pSpec, "M=", -1);
    int64_t gN = parseSpecIntVal(pSpec, "N=", -1);
    int64_t gK = parseSpecIntVal(pSpec, "K=", -1);
    bool isTileNv128 = pSpec.starts_with("laser_curated_tile_nvfp4_sm120|");
    int64_t nAlign = isTileNv128 ? 128 : 256;
    if (isTileNv128
            ? (gM < 1 || gN < 128 || gK < 128 || (gN % nAlign) != 0 ||
               (gK % 128) != 0 || (((gM + 159) / 160) * (gN / 128) > 82))
            : (gM <= 64 || gN < 256 || gK < 128 || (gN % nAlign) != 0 ||
               (gK % 128) != 0 || (((gM + 159) / 160) * (gN / 128) > 82))) {
      continue;
    }
    int32_t ch = 2;
    if (auto cAttr =
            prodFn->getAttrOfType<IntegerAttr>("laser_hal.channel_id")) {
      ch = static_cast<int32_t>(cAttr.getInt());
    }
    OpBuilder b(addCall);
    auto prodOutTy = cast<RankedTensorType>(prodCall.getResult(0).getType());
    Value res2D = otherVal;
    if (res2D.getType() != prodOutTy) {
      res2D = emitTier2ReshapeView(b, addCall.getLoc(), res2D, prodOutTy);
    }
    SmallVector<Value> newIns(prodCall.getOperands().begin(),
                              prodCall.getOperands().end());
    newIns.push_back(res2D);
    std::string newSpec = pSpec.str() + ",has_residual=1,epi=residual_add";
    auto newProd = emitFlowCmdCall(moduleOp, addCall, b, addCall.getLoc(),
                                   newSpec, ch, enablePdl, newIns,
                                   TypeRange{prodOutTy}, cmdCounter);
    funcMap[newProd.getCallee()] =
        moduleOp.lookupSymbol<IREE::Flow::FuncOp>(newProd.getCallee());
    Value outVal = newProd.getResult(0);
    auto addOutTy = cast<RankedTensorType>(addCall.getResult(0).getType());
    if (outVal.getType() != addOutTy) {
      outVal = emitTier2ReshapeView(b, addCall.getLoc(), outVal, addOutTy);
    }
    addCall.getResult(0).replaceAllUsesWith(outVal);
    addCall.erase();
    for (Operation *so : llvm::reverse(shapeOps)) {
      if (so->use_empty()) so->erase();
    }
    if (prodCall.use_empty()) {
      prodCall.erase();
      if (prodFn.use_empty()) {
        funcMap.erase(prodFn.getSymName());
        prodFn->erase();
      }
    }
    fused++;
  }
  return fused;
}

static void hoistLoopInvariantOpsPostLowering(mlir::ModuleOp moduleOp) {
  llvm::StringSet<> mutatedAtRuntimeGlobals;
  moduleOp.walk([&](IREE::Util::GlobalStoreOp st) {
    if (!st->getParentOfType<IREE::Util::InitializerOp>()) {
      mutatedAtRuntimeGlobals.insert(st.getGlobal());
    }
  });
  bool changed = true;
  while (changed) {
    changed = false;
    moduleOp.walk([&](LoopLikeOpInterface loop) {
      if (isInitOrConstevalOp(loop)) return;
      SmallVector<Operation *> toMove;
      for (Region *reg : loop.getLoopRegions()) {
        for (Block &blk : *reg) {
          for (Operation &op : blk) {
            if (op.hasTrait<OpTrait::IsTerminator>() ||
                op.getNumRegions() > 0) {
              continue;
            }
            if (auto gl = dyn_cast<IREE::Util::GlobalLoadOp>(&op)) {
              if (!mutatedAtRuntimeGlobals.contains(gl.getGlobal())) {
                toMove.push_back(&op);
              }
              continue;
            }
            bool isBarrier = op.getName().getStringRef().starts_with(
                "iree_tensor_ext.compute_barrier.");
            if (!isBarrier &&
                !isa<IREE::Flow::CallOp, IREE::Flow::TensorSplatOp,
                     IREE::Flow::TensorConstantOp, IREE::Flow::TensorReshapeOp,
                     IREE::Flow::TensorBitCastOp, tensor::EmptyOp,
                     tensor::ExpandShapeOp, tensor::CollapseShapeOp,
                     arith::ConstantOp>(&op)) {
              continue;
            }
            if (llvm::all_of(op.getOperands(), [&](Value v) {
                  return loop.isDefinedOutsideOfLoop(v);
                })) {
              toMove.push_back(&op);
            }
          }
        }
      }
      for (Operation *op : toMove) {
        op->moveBefore(loop);
        changed = true;
      }
    });
  }
}

namespace {

struct ActionPtrRefData {
  uint64_t byte_offset = 0;
  uint16_t slot = 0xFFFFu;
  uint16_t flags = 0;
  uint32_t reserved = 0;
};
static_assert(sizeof(ActionPtrRefData) == 16, "ActionPtrRefData must be 16B");

struct ActionOpDescData {
  uint32_t opcode = 0;
  uint32_t flags = 0;
  uint32_t d0 = 0;
  uint32_t d1 = 0;
  uint32_t d2 = 0;
  uint32_t d3 = 0;
  float f0 = 0.0f;
  float f1 = 0.0f;
  uint32_t aux[4] = {0, 0, 0, 0};
  ActionPtrRefData in[6];
  ActionPtrRefData out[3];
};
static_assert(sizeof(ActionOpDescData) == 192, "ActionOpDescData must be 192B");

constexpr uint16_t kActionSlotScratch = 1u;
constexpr uint16_t kActionSlotInBase = 2u;
constexpr uint16_t kActionSlotOutBase = 258u;
constexpr uint16_t kActionSlotNull = 0xFFFFu;

constexpr uint32_t kActionOpNormAda = 0u;
constexpr uint32_t kActionOpGemmSkinny = 1u;
constexpr uint32_t kActionOpQkvRopeSplit = 2u;
constexpr uint32_t kActionOpAttnSplitKv = 3u;
constexpr uint32_t kActionOpActGlu = 4u;
constexpr uint32_t kActionOpElemOrSlice = 5u;
constexpr uint32_t kActionOpGatherStep = 6u;

constexpr uint32_t kActionSubCopy = 0u;
constexpr uint32_t kActionSubAxpby = 1u;
constexpr uint32_t kActionSubMul = 2u;
constexpr uint32_t kActionSubAdd = 3u;
constexpr uint32_t kActionSubAffine = 4u;
constexpr uint32_t kActionSubBf16ToF32 = 5u;
constexpr uint32_t kActionSubF32ToBf16 = 6u;

constexpr uint32_t kActionGluSwiglu = 0u;
constexpr uint32_t kActionGluGeglu = 1u;
constexpr uint32_t kActionGluGelu = 2u;
constexpr uint32_t kActionGluSilu = 3u;

constexpr uint32_t kActionDtypeFp32 = 0u;
constexpr uint32_t kActionDtypeBf16 = 2u;
constexpr uint32_t kActionPrecBf16 = 0u;
constexpr uint32_t kActionPrecMxfp8 = 1u;
constexpr uint32_t kActionPrecNvfp4 = 2u;
constexpr uint32_t kActionSfSwizzled128x4 = 1u;

static StringRef parseSpecStrVal(StringRef spec, StringRef key,
                                 StringRef defVal = "") {
  size_t pos = spec.find(key);
  if (pos == StringRef::npos) return defVal;
  StringRef tail = spec.drop_front(pos + key.size());
  size_t comma = tail.find(',');
  return (comma == StringRef::npos) ? tail : tail.take_front(comma);
}

static float parseSpecFloatVal(StringRef spec, StringRef key, float defVal) {
  StringRef s = parseSpecStrVal(spec, key, "");
  if (s.empty()) return defVal;
  double dv = defVal;
  if (!s.getAsDouble(dv)) return static_cast<float>(dv);
  return defVal;
}

static bool parseSpecIntList(StringRef s, SmallVectorImpl<int64_t> &out) {
  out.clear();
  while (!s.empty()) {
    size_t xPos = s.find('x');
    StringRef tok = (xPos == StringRef::npos) ? s : s.take_front(xPos);
    int64_t v = 0;
    if (tok.getAsInteger(10, v)) return false;
    out.push_back(v);
    if (xPos == StringRef::npos) break;
    s = s.drop_front(xPos + 1);
  }
  return !out.empty();
}

static uint32_t specDtypeToActionCode(StringRef tok, uint32_t defCode) {
  if (tok == "f32" || tok == "fp32") return kActionDtypeFp32;
  if (tok == "bf16") return kActionDtypeBf16;
  return defCode;
}

static uint64_t typeByteSize(Type t) {
  auto rt = dyn_cast<RankedTensorType>(t);
  if (!rt || !rt.hasStaticShape()) return 0;
  unsigned bits = rt.getElementType().getIntOrFloatBitWidth();
  return static_cast<uint64_t>(rt.getNumElements()) *
         static_cast<uint64_t>((bits + 7u) / 8u);
}

static uint64_t alignUpPow2(uint64_t v, uint64_t a) {
  return (v + a - 1ULL) & ~(a - 1ULL);
}

static bool tryLowerSingleForOpToActionLoop(
    mlir::ModuleOp moduleOp, scf::ForOp forOp, bool enablePdl,
    int64_t &cmdCounter, int64_t &slabCounter,
    llvm::StringMap<IREE::Flow::FuncOp> &flowFuncMap,
    const llvm::StringSet<> &mutatedAtRuntimeGlobals,
    std::string &rejectReason) {
  auto fail = [&](const std::string &why) -> bool {
    rejectReason = why;
    return false;
  };
  APInt lbInt, ubInt, stepInt;
  if (!matchPattern(forOp.getLowerBound(), m_ConstantInt(&lbInt)) ||
      !matchPattern(forOp.getUpperBound(), m_ConstantInt(&ubInt)) ||
      !matchPattern(forOp.getStep(), m_ConstantInt(&stepInt))) {
    return fail("non_const_bounds");
  }
  int64_t lb = lbInt.getSExtValue();
  int64_t ub = ubInt.getSExtValue();
  int64_t step = stepInt.getSExtValue();
  if (step <= 0 || ub <= lb) return fail("bad_bounds");
  int64_t numSteps = (ub - lb + step - 1) / step;
  if (numSteps < 2 || numSteps > 64) return fail("num_steps_out_of_range");

  Block *body = forOp.getBody();
  for (Operation &op : body->without_terminator()) {
    if (op.getNumRegions() > 0) return fail(std::string("nested_region:") + op.getName().getStringRef().str());
  }
  auto yieldOp = dyn_cast<scf::YieldOp>(body->getTerminator());
  if (!yieldOp) return fail("no_yield");

  // Identify optional scalar stepIdxArg emitted by lowerDynamicLoopExtractSlices.
  int stepIdxArgPos = -1;
  Operation *stepIdxAffineOp = nullptr;
  for (unsigned a = 0; a < forOp.getNumRegionIterArgs(); ++a) {
    if (!forOp.getResult(a).use_empty()) continue;
    Value initVal = forOp.getInitArgs()[a];
    auto initTy = dyn_cast<RankedTensorType>(initVal.getType());
    if (!initTy || !initTy.getElementType().isInteger(32) ||
        initTy.getNumElements() != 1) {
      continue;
    }
    int32_t initCst = 0;
    bool hasInitCst = false;
    if (auto cst = initVal.getDefiningOp<arith::ConstantOp>()) {
      if (auto dea = dyn_cast<DenseIntElementsAttr>(cst.getValue())) {
        initCst = static_cast<int32_t>(dea.getSplatValue<APInt>().getSExtValue());
        hasInitCst = true;
      }
    } else if (auto fc = initVal.getDefiningOp<IREE::Flow::TensorConstantOp>()) {
      if (auto dea = dyn_cast<DenseIntElementsAttr>(fc.getValue())) {
        initCst = static_cast<int32_t>(dea.getSplatValue<APInt>().getSExtValue());
        hasInitCst = true;
      }
    }
    if (!hasInitCst || initCst != lb) continue;

    Value regArg = forOp.getRegionIterArg(a);
    Value yVal = yieldOp.getOperand(a);
    auto affCall = dyn_cast_or_null<IREE::Flow::CallOp>(yVal.getDefiningOp());
    if (!affCall || affCall.getNumOperands() != 1 ||
        affCall.getOperand(0) != regArg) {
      continue;
    }
    auto fn = flowFuncMap.lookup(affCall.getCallee());
    if (!fn) continue;
    StringRef sp = fn->getAttrOfType<StringAttr>("laser_hal.kernel_spec").getValue();
    if (!sp.starts_with("laser_elem_generic_sm120|op=affine,") ||
        !sp.contains("dtype_in=i32")) {
      continue;
    }
    bool allUsesSupported = true;
    for (Operation *u : regArg.getUsers()) {
      if (u == affCall.getOperation()) continue;
      auto gCall = dyn_cast<IREE::Flow::CallOp>(u);
      if (!gCall || gCall.getNumOperands() < 2 || gCall.getOperand(1) != regArg) {
        allUsesSupported = false;
        break;
      }
      auto gFn = flowFuncMap.lookup(gCall.getCallee());
      if (!gFn || !gFn->getAttrOfType<StringAttr>("laser_hal.kernel_spec")
                       .getValue()
                       .starts_with("laser_gather_embed_sm120|")) {
        allUsesSupported = false;
        break;
      }
    }
    if (allUsesSupported) {
      stepIdxArgPos = static_cast<int>(a);
      stepIdxAffineOp = affCall.getOperation();
      break;
    }
  }

  // Track used results of the loop (must have >= 1 used result, <= 30).
  SmallVector<unsigned> usedResults;
  DenseMap<unsigned, unsigned> origResultToDense;
  for (unsigned r = 0; r < forOp.getNumResults(); ++r) {
    if (static_cast<int>(r) == stepIdxArgPos) continue;
    if (!forOp.getResult(r).use_empty()) {
      origResultToDense[r] = usedResults.size();
      usedResults.push_back(r);
    }
  }
  if (usedResults.empty() || usedResults.size() > 30) return fail("L11587");

  // Virtual memory representation before liveness allocation.
  enum class BufKind : uint8_t { Scratch, StaticSlab, RuntimeIn, LoopOut };
  struct BufDesc {
    BufKind kind = BufKind::Scratch;
    uint64_t bytes = 0;
    Value srcVal;             // RuntimeIn or StaticSlab Value
    bool isConstSplat = false;
    uint64_t constSplatBits = 0;
    unsigned elemBits = 16;
    uint16_t outSlotIdx = 0;
    uint64_t assignedByteOff = 0;
    uint16_t assignedSlot = kActionSlotNull;
    size_t birthOp = 0;
    size_t deathOp = 0;
  };
  struct VLoc {
    int bufId = -1;
    uint64_t byteOff = 0;
  };
  struct VOp {
    uint32_t opcode = 0;
    uint32_t flags = 0;
    uint32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    float f0 = 0.0f, f1 = 0.0f;
    uint32_t aux[4] = {0, 0, 0, 0};
    VLoc in[6];
    VLoc out[3];
  };

  std::vector<BufDesc> bufs;
  std::vector<VOp> vOps;
  DenseMap<Value, int> staticValToBuf;
  DenseMap<std::tuple<uint64_t, unsigned, uint64_t>, int> splatKeyToBuf;
  DenseMap<Value, int> runtimeValToBuf;
  SmallVector<Value> runtimeInputs;
  DenseMap<unsigned, int> loopOutToBuf;
  for (unsigned di = 0; di < usedResults.size(); ++di) {
    BufDesc bd;
    bd.kind = BufKind::LoopOut;
    bd.outSlotIdx = kActionSlotOutBase + static_cast<uint16_t>(di);
    int id = static_cast<int>(bufs.size());
    bufs.push_back(bd);
    loopOutToBuf[di] = id;
  }

  uint64_t maxPartialsBytes = 4096ULL;
  auto newScratchBuf = [&](uint64_t bytes, size_t opIdx) -> int {
    BufDesc bd;
    bd.kind = BufKind::Scratch;
    bd.bytes = std::max<uint64_t>(64ULL, alignUpPow2(bytes, 64ULL));
    bd.birthOp = opIdx;
    bd.deathOp = opIdx;
    int id = static_cast<int>(bufs.size());
    bufs.push_back(bd);
    return id;
  };
  auto getStaticSlabBuf = [&](Value root) -> int {
    auto it = staticValToBuf.find(root);
    if (it != staticValToBuf.end()) return it->second;
    uint64_t b = typeByteSize(root.getType());
    if (b == 0) return -1;
    BufDesc bd;
    bd.kind = BufKind::StaticSlab;
    bd.bytes = alignUpPow2(b, 64ULL);
    bd.srcVal = root;
    int id = static_cast<int>(bufs.size());
    bufs.push_back(bd);
    staticValToBuf[root] = id;
    return id;
  };
  auto getConstSplatBuf = [&](uint64_t bits, unsigned elemBits,
                              uint64_t count) -> int {
    auto key = std::make_tuple(bits, elemBits, count);
    auto it = splatKeyToBuf.find(key);
    if (it != splatKeyToBuf.end()) return it->second;
    uint64_t b = count * static_cast<uint64_t>((elemBits + 7u) / 8u);
    BufDesc bd;
    bd.kind = BufKind::StaticSlab;
    bd.bytes = std::max<uint64_t>(64ULL, alignUpPow2(b, 64ULL));
    bd.isConstSplat = true;
    bd.constSplatBits = bits;
    bd.elemBits = elemBits;
    int id = static_cast<int>(bufs.size());
    bufs.push_back(bd);
    splatKeyToBuf[key] = id;
    return id;
  };
  auto getRuntimeInBuf = [&](Value root) -> int {
    auto it = runtimeValToBuf.find(root);
    if (it != runtimeValToBuf.end()) return it->second;
    if (runtimeInputs.size() >= 255) return -1;
    BufDesc bd;
    bd.kind = BufKind::RuntimeIn;
    bd.srcVal = root;
    int id = static_cast<int>(bufs.size());
    bufs.push_back(bd);
    runtimeValToBuf[root] = id;
    runtimeInputs.push_back(root);
    return id;
  };
  auto isStaticValueOutside = [&](Value v) -> bool {
    Operation *def = v.getDefiningOp();
    if (!def) return fail("L11691");
    if (isa<arith::ConstantOp, IREE::Flow::TensorConstantOp>(def)) {
      return true;
    }
    if (auto sp = dyn_cast<IREE::Flow::TensorSplatOp>(def)) {
      double dummy = 0.0;
      return getScalarFloatConst(sp.getValue(), dummy) &&
             isa<RankedTensorType>(v.getType()) &&
             cast<RankedTensorType>(v.getType()).hasStaticShape();
    }
    if (auto gl = dyn_cast<IREE::Util::GlobalLoadOp>(def)) {
      return !mutatedAtRuntimeGlobals.contains(gl.getGlobal());
    }
    return fail("L11704");
  };

  auto touchRead = [&](VLoc loc, size_t opIdx) {
    if (loc.bufId >= 0 && loc.bufId < static_cast<int>(bufs.size())) {
      if (opIdx > bufs[loc.bufId].deathOp) bufs[loc.bufId].deathOp = opIdx;
    }
  };
  auto emitVOp = [&](VOp op) -> size_t {
    size_t idx = vOps.size();
    for (int i = 0; i < 6; ++i) touchRead(op.in[i], idx);
    vOps.push_back(op);
    return idx;
  };

  DenseMap<Value, VLoc> valMap;
  auto resolveVal = [&](Value v) -> std::optional<VLoc> {
    Value cur = v;
    for (int hop = 0; hop < 16; ++hop) {
      auto it = valMap.find(cur);
      if (it != valMap.end()) return it->second;
      Operation *def = cur.getDefiningOp();
      if (!def) {
        if (auto ba = dyn_cast<BlockArgument>(cur)) {
          if (ba.getOwner() == body) return std::nullopt;
          auto rt = dyn_cast<RankedTensorType>(cur.getType());
          if (!rt || !rt.hasStaticShape()) return std::nullopt;
          int id = getRuntimeInBuf(cur);
          if (id < 0) return std::nullopt;
          return VLoc{id, 0};
        }
        return std::nullopt;
      }
      if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp,
              IREE::Flow::TensorReshapeOp, IREE::Flow::TensorBitCastOp>(def) ||
          (def->getName().getStringRef().starts_with(
               "iree_tensor_ext.compute_barrier.") &&
           def->getNumOperands() >= 1)) {
        cur = def->getOperand(0);
        continue;
      }
      if (auto c = dyn_cast<IREE::Flow::CallOp>(def)) {
        if (auto fn = flowFuncMap.lookup(c.getCallee())) {
          StringRef sp =
              fn->getAttrOfType<StringAttr>("laser_hal.kernel_spec").getValue();
          if ((sp.starts_with("laser_mxfp8_epilogue_gemm_sm120|") ||
               sp.starts_with("laser_nvfp4_epilogue_gemm_sm120|")) &&
              parseSpecIntVal(sp, ",N=", -1) == 0 && c.getNumOperands() >= 1) {
            cur = c.getOperand(0);
            continue;
          }
        }
      }
      if (isStaticValueOutside(cur)) {
        int id = getStaticSlabBuf(cur);
        if (id < 0) {
          fail("L11742");
          return std::nullopt;
        }
        return VLoc{id, 0};
      }
      if (def->getBlock() == body) {
        fail(std::string("in_body_unhandled:") +
             def->getName().getStringRef().str());
        return std::nullopt;
      }
      auto rt = dyn_cast<RankedTensorType>(cur.getType());
      if (!rt || !rt.hasStaticShape()) return std::nullopt;
      int id = getRuntimeInBuf(cur);
      if (id < 0) return std::nullopt;
      return VLoc{id, 0};
    }
    return std::nullopt;
  };

  // Seed iter_args for step 0.
  SmallVector<VLoc> iterLocs(forOp.getNumRegionIterArgs());
  for (unsigned a = 0; a < forOp.getNumRegionIterArgs(); ++a) {
    if (static_cast<int>(a) == stepIdxArgPos) continue;
    auto locOpt = resolveVal(forOp.getInitArgs()[a]);
    if (!locOpt) return fail("resolve_init_arg");
    iterLocs[a] = *locOpt;
  }

  // Cache for [S, d_rot] -> [S, half_rot] slices on RoPE cos/sin across steps.
  DenseMap<std::tuple<int, uint64_t, int64_t, int64_t>, VLoc> ropeHalfCache;

  int64_t singleStepCallCount = 0;
  for (int64_t k = 0; k < numSteps; ++k) {
    int64_t curStepVal = lb + k * step;
    valMap.clear();
    for (unsigned a = 0; a < forOp.getNumRegionIterArgs(); ++a) {
      if (static_cast<int>(a) == stepIdxArgPos) continue;
      valMap[forOp.getRegionIterArg(a)] = iterLocs[a];
    }

    for (Operation &op : body->without_terminator()) {
      if (&op == stepIdxAffineOp) continue;
      if (isa<tensor::EmptyOp, arith::ConstantOp,
              IREE::Flow::TensorConstantOp, IREE::Util::GlobalLoadOp,
              IREE::Flow::TensorSplatOp>(&op)) {
        continue;
      }
      if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp,
              IREE::Flow::TensorReshapeOp, IREE::Flow::TensorBitCastOp>(&op) ||
          (op.getName().getStringRef().starts_with(
               "iree_tensor_ext.compute_barrier.") &&
           op.getNumOperands() >= 1 && op.getNumResults() >= 1)) {
        auto r = resolveVal(op.getOperand(0));
        if (!r) return fail("L11800");
        valMap[op.getResult(0)] = *r;
        continue;
      }
      if (auto es = dyn_cast<tensor::ExtractSliceOp>(&op)) {
        if (es.use_empty()) continue;
        auto srcTy = dyn_cast<RankedTensorType>(es.getSourceType());
        auto dstTy = dyn_cast<RankedTensorType>(es.getType());
        if (!srcTy || !dstTy || !srcTy.hasStaticShape() ||
            !dstTy.hasStaticShape()) {
          return fail("L11810");
        }
        auto offs = es.getStaticOffsets();
        auto sizes = es.getStaticSizes();
        auto strides = es.getStaticStrides();
        if (!llvm::all_of(strides, [](int64_t s) { return s == 1; })) {
          return fail("L11816");
        }
        auto srcLoc = resolveVal(es.getSource());
        if (!srcLoc) return fail("L11819");
        unsigned elemBytes =
            (srcTy.getElementType().getIntOrFloatBitWidth() + 7u) / 8u;
        if (ShapedType::isDynamic(offs[0]) &&
            es.getOffsets()[0] == forOp.getInductionVar() && sizes[0] == 1) {
          for (size_t d = 1; d < offs.size(); ++d) {
            if (offs[d] != 0 || sizes[d] != srcTy.getDimSize(d)) return fail("L11825");
          }
          int64_t count = dstTy.getNumElements();
          int outId = newScratchBuf(count * elemBytes, vOps.size());
          VOp g;
          g.opcode = kActionOpGatherStep;
          g.d0 = static_cast<uint32_t>(count);
          g.d1 = static_cast<uint32_t>(curStepVal);
          g.d2 = static_cast<uint32_t>(count);
          g.d3 = static_cast<uint32_t>(elemBytes);
          g.in[0] = *srcLoc;
          g.out[0] = {outId, 0};
          emitVOp(g);
          valMap[es.getResult()] = {outId, 0};
          continue;
        }
        if (llvm::any_of(offs, ShapedType::isDynamic) ||
            llvm::any_of(sizes, ShapedType::isDynamic)) {
          return fail("L11843");
        }
        // Contiguous byte-offset alias check.
        int64_t flatOff = 0;
        int64_t strideProd = 1;
        bool contig = true;
        bool seenPartial = false;
        for (int d = static_cast<int>(srcTy.getRank()) - 1; d >= 0; --d) {
          flatOff += offs[d] * strideProd;
          if (!seenPartial) {
            if (sizes[d] == srcTy.getDimSize(d) && offs[d] == 0) {
              strideProd *= srcTy.getDimSize(d);
              continue;
            }
            seenPartial = true;
          } else {
            if (sizes[d] != 1) contig = false;
          }
          strideProd *= srcTy.getDimSize(d);
        }
        if (contig) {
          valMap[es.getResult()] = {
              srcLoc->bufId,
              srcLoc->byteOff + static_cast<uint64_t>(flatOff) * elemBytes};
          continue;
        }
        return fail("L11869");
      }

      auto call = dyn_cast<IREE::Flow::CallOp>(&op);
      if (!call) return fail(std::string("non_call_op:") + op.getName().getStringRef().str());
      auto fn = flowFuncMap.lookup(call.getCallee());
      if (!fn) return fail(std::string("missing_flow_fn:") + call.getCallee().str());
      StringRef spec =
          fn->getAttrOfType<StringAttr>("laser_hal.kernel_spec").getValue();
      size_t bar = spec.find('|');
      StringRef kid = (bar == StringRef::npos) ? spec : spec.take_front(bar);
      if (k == 0) singleStepCallCount++;

      // A. Activation quantizer pass-through (N=0) or BF16 pure alias.
      if ((kid == "laser_mxfp8_epilogue_gemm_sm120" ||
           kid == "laser_nvfp4_epilogue_gemm_sm120") &&
          parseSpecIntVal(spec, ",N=", -1) == 0 && call.getNumOperands() >= 1) {
        auto aLoc = resolveVal(call.getOperand(0));
        if (!aLoc) return fail("L11887");
        valMap[call.getResult(0)] = *aLoc;
        continue;
      }

      // B. gather_embed indexed by loop step.
      if (kid == "laser_gather_embed_sm120") {
        if (call.getNumOperands() < 2 || stepIdxArgPos < 0 ||
            call.getOperand(1) != forOp.getRegionIterArg(stepIdxArgPos)) {
          return fail(std::string("gather_embed_stepidx:") + std::to_string(stepIdxArgPos));
        }
        auto tblLoc = resolveVal(call.getOperand(0));
        if (!tblLoc) return fail("L11899");
        int64_t M = parseSpecIntVal(spec, "M=", 1);
        int64_t K = parseSpecIntVal(spec, "K=", -1);
        if (M != 1 || K <= 0) return fail("L11902");
        StringRef dtTok = parseSpecStrVal(spec, "dtype_out=", "bf16");
        uint32_t eb = (dtTok == "f32" || dtTok == "fp32" || dtTok == "i32") ? 4u : 2u;
        int outId = newScratchBuf(static_cast<uint64_t>(K) * eb, vOps.size());
        VOp g;
        g.opcode = kActionOpGatherStep;
        g.d0 = static_cast<uint32_t>(K);
        g.d1 = static_cast<uint32_t>(curStepVal);
        g.d2 = static_cast<uint32_t>(K);
        g.d3 = eb;
        g.in[0] = *tblLoc;
        g.out[0] = {outId, 0};
        emitVOp(g);
        valMap[call.getResult(0)] = {outId, 0};
        continue;
      }

      // C. RMSNorm / LayerNorm / AdaNorm.
      if (kid == "laser_fused_residual_rmsnorm_quant_sm120" ||
          kid == "laser_fused_layernorm_quant_sm120" ||
          kid == "laser_curated_res_norm_quant_sm120" ||
          kid == "laser_fused_norm_ada_quant_sm120") {
        if (spec.contains("offsets=") || spec.contains("shape=")) {
          return fail("ada_offsets");
        }
        int64_t M = parseSpecIntVal(spec, "M=", -1);
        int64_t K = parseSpecIntVal(spec, "K=", -1);
        if (M <= 0 || K <= 0) return fail("L11926");
        float eps = parseSpecFloatVal(spec, "eps=", 1e-6f);
        bool hasRes = parseSpecIntVal(spec, "has_residual=", 0) != 0;
        bool hasRg = parseSpecIntVal(spec, "has_res_gate=", 0) != 0;
        bool hasNw = parseSpecIntVal(spec, "has_norm_w=", 1) != 0;
        bool hasBias = parseSpecIntVal(spec, "has_bias=", 0) != 0;
        bool hasSc = parseSpecIntVal(spec, "has_ada_scale=", 0) != 0;
        bool hasSh = parseSpecIntVal(spec, "has_ada_shift=", 0) != 0;
        bool adaAdd1 = parseSpecIntVal(spec, "ada_add_one=", 0) != 0;
        bool adaBcast = parseSpecIntVal(spec, "ada_broadcast=", 0) != 0;
        int64_t batch = parseSpecIntVal(spec, "batch=", 1);
        int64_t tileCfg = parseSpecIntVal(spec, "tile_config=", 0);
        bool quantOut = parseSpecIntVal(spec, "quant_out=", 0) != 0;
        if (hasBias && hasSh) return fail("L11939");
        if (adaBcast && batch > 1) return fail("L11940");

        uint32_t dtIn = specDtypeToActionCode(
            parseSpecStrVal(spec, "dtype_in=", "bf16"), kActionDtypeBf16);
        uint32_t dtOut = specDtypeToActionCode(
            parseSpecStrVal(spec, "dtype_out=", "bf16"), kActionDtypeBf16);
        uint32_t normKind =
            (kid == "laser_fused_layernorm_quant_sm120" || tileCfg == 1 || hasBias)
                ? 1u
                : 0u;

        size_t idx = 0;
        auto getInOpt = [&](bool cond) -> std::optional<VLoc> {
          if (!cond) return VLoc{-1, 0};
          if (idx >= call.getNumOperands()) return std::nullopt;
          return resolveVal(call.getOperand(idx++));
        };
        auto xLoc = getInOpt(true);
        auto resLoc = getInOpt(hasRes);
        auto rgLoc = getInOpt(hasRg);
        auto nwLoc = getInOpt(hasNw);
        auto betaLoc = getInOpt(hasBias);
        auto scLoc = getInOpt(hasSc);
        auto shLoc = getInOpt(hasSh);
        if (!xLoc || !resLoc || !rgLoc || !nwLoc || !betaLoc || !scLoc || !shLoc) {
          return fail("L11965");
        }
        bool effSh = hasSh || hasBias;
        bool effBcast = adaBcast || (hasBias && !hasSc);
        if (hasBias && !hasSh) shLoc = betaLoc;

        uint64_t outEb = (dtOut == kActionDtypeFp32) ? 4ULL : 2ULL;
        uint64_t inEb = (dtIn == kActionDtypeFp32) ? 4ULL : 2ULL;
        int outNormId = newScratchBuf(static_cast<uint64_t>(M * K) * outEb, vOps.size());
        unsigned resOutIdx = quantOut ? 2u : 1u;
        bool needResOut = hasRes && call.getNumResults() > resOutIdx;
        int outResId = needResOut
                           ? newScratchBuf(static_cast<uint64_t>(M * K) * inEb,
                                           vOps.size())
                           : -1;

        VOp nOp;
        nOp.opcode = kActionOpNormAda;
        nOp.d0 = static_cast<uint32_t>(M);
        nOp.d1 = static_cast<uint32_t>(K);
        nOp.d2 = normKind;
        nOp.d3 = 0u; // Always BF16/FP32 output inside ActionLoop!
        nOp.f0 = eps;
        nOp.aux[0] = dtIn;
        nOp.aux[1] = dtOut;
        nOp.aux[2] = kActionSfSwizzled128x4;
        nOp.flags = (hasNw ? 1u : 0u) | (hasRes ? 2u : 0u) |
                    (hasSc ? 4u : 0u) | (effSh ? 8u : 0u) |
                    (adaAdd1 ? 16u : 0u) | (effBcast ? 32u : 0u) |
                    (hasRg ? 64u : 0u);
        nOp.in[0] = *xLoc;
        if (hasNw) nOp.in[1] = *nwLoc;
        if (hasRes) nOp.in[2] = *resLoc;
        if (hasSc) nOp.in[3] = *scLoc;
        if (effSh) nOp.in[4] = *shLoc;
        if (hasRg) nOp.in[5] = *rgLoc;
        nOp.out[0] = {outNormId, 0};
        if (needResOut) nOp.out[2] = {outResId, 0};
        emitVOp(nOp);

        valMap[call.getResult(0)] = {outNormId, 0};
        if (needResOut) valMap[call.getResult(resOutIdx)] = {outResId, 0};
        continue;
      }

      // D. Small-M GEMMs (W4A16 / W8A16 / BF16, optional bias & epi).
      if (kid == "laser_curated_w4a16_skinny_sm120" ||
          kid == "laser_curated_w8a16_skinny_sm120" ||
          kid == "laser_curated_bf16_skinny_sm120" ||
          kid == "laser_mxfp8_epilogue_gemm_sm120" ||
          kid == "laser_nvfp4_epilogue_gemm_sm120" ||
          kid == "laser_cutlass_sm120_uncovered_gemm" ||
          kid == "cublaslt_bf16_tc" ||
          kid == "xinfer_smallm_tma_gemm_sm120") {
        int64_t M = parseSpecIntVal(spec, "M=", -1);
        int64_t N = parseSpecIntVal(spec, "N=", -1);
        int64_t K = parseSpecIntVal(spec, "K=", -1);
        if (M <= 0 || M > 64 || N <= 0 || K <= 0) return fail("L12022");
        if (parseSpecIntVal(spec, "tile_config=", 0) != 0) return fail("L12023");
        if (parseSpecIntVal(spec, "has_residual=", 0) != 0) return fail("L12024");

        StringRef precTok = parseSpecStrVal(spec, "prec=", "");
        if (precTok.empty()) {
          if (kid == "laser_curated_w4a16_skinny_sm120" ||
              kid == "laser_nvfp4_epilogue_gemm_sm120")
            precTok = "nvfp4";
          else if (kid == "laser_curated_w8a16_skinny_sm120" ||
                   kid == "laser_mxfp8_epilogue_gemm_sm120")
            precTok = "mxfp8";
          else
            precTok = "bf16";
        }
        uint32_t prec = kActionPrecBf16;
        if (precTok == "nvfp4") prec = kActionPrecNvfp4;
        else if (precTok == "mxfp8") prec = kActionPrecMxfp8;
        else if (precTok != "bf16") return fail("L12040");

        bool hasSfa = (prec != kActionPrecBf16) &&
                      (parseSpecIntVal(spec, "mxfp8_in=", 1) != 0);
        bool hasBias = parseSpecIntVal(spec, "has_bias=", 0) != 0;
        StringRef epiTok = parseSpecStrVal(spec, "epi=", "");
        uint32_t epi = 0u;
        if (epiTok == "gelu") epi = 1u;
        else if (epiTok == "silu") epi = 2u;
        else if (epiTok == "relu") epi = 5u;
        else if (!epiTok.empty()) return fail("L12050");

        auto aTy = dyn_cast<RankedTensorType>(call.getOperand(0).getType());
        // If A was quantized via mxfp8_in=1, resolveVal traces to BF16 source.
        size_t opIdx = 0;
        auto aLoc = resolveVal(call.getOperand(opIdx++));
        if (!aLoc || opIdx >= call.getNumOperands()) return fail("L12056");
        auto wLoc = resolveVal(call.getOperand(opIdx++));
        if (!wLoc) return fail("L12058");
        if (hasSfa) {
          if (opIdx >= call.getNumOperands()) return fail("L12060");
          opIdx++; // Skip sfa inside ActionLoop (A stays BF16!)
        }
        VLoc sfwLoc;
        if (prec != kActionPrecBf16) {
          if (opIdx >= call.getNumOperands()) return fail("L12065");
          auto sOpt = resolveVal(call.getOperand(opIdx++));
          if (!sOpt) return fail("L12067");
          sfwLoc = *sOpt;
        }
        VLoc biasLoc;
        uint32_t biasDtype = kActionDtypeBf16;
        if (hasBias) {
          if (opIdx >= call.getNumOperands()) return fail("L12073");
          Value bv = call.getOperand(opIdx++);
          auto bOpt = resolveVal(bv);
          if (!bOpt) return fail("L12076");
          biasLoc = *bOpt;
          if (auto bTy = dyn_cast<RankedTensorType>(bv.getType());
              bTy && bTy.getElementType().isF32()) {
            biasDtype = kActionDtypeFp32;
          }
        }
        (void)aTy;

        uint32_t dtOut = specDtypeToActionCode(
            parseSpecStrVal(spec, "dtype_out=", "bf16"), kActionDtypeBf16);
        uint64_t outEb = (dtOut == kActionDtypeFp32) ? 4ULL : 2ULL;
        int outId = newScratchBuf(static_cast<uint64_t>(M * N) * outEb, vOps.size());

        VOp g;
        g.opcode = kActionOpGemmSkinny;
        g.d0 = static_cast<uint32_t>(M);
        g.d1 = static_cast<uint32_t>(N);
        g.d2 = static_cast<uint32_t>(K);
        g.d3 = prec;
        g.f0 = parseSpecFloatVal(spec, "global_scale=", 1.0f);
        g.aux[0] = epi;
        g.aux[1] = kActionSfSwizzled128x4;
        g.aux[2] = dtOut;
        g.aux[3] = biasDtype;
        g.in[0] = *aLoc;
        g.in[1] = *wLoc;
        if (prec != kActionPrecBf16) g.in[2] = sfwLoc;
        if (hasBias) g.in[3] = biasLoc;
        g.out[0] = {outId, 0};
        emitVOp(g);

        maxPartialsBytes =
            std::max<uint64_t>(maxPartialsBytes, 4ULL * static_cast<uint64_t>(M * N) * 4ULL);
        valMap[call.getResult(0)] = {outId, 0};
        continue;
      }

      // E. QKV + RoPE + Split.
      if (kid == "laser_fused_qkv_rope_split_sm120") {
        int64_t batch = parseSpecIntVal(spec, "batch=", 1);
        int64_t seqLen = parseSpecIntVal(spec, "seq_len=", -1);
        int64_t qh = parseSpecIntVal(spec, "q_heads=", -1);
        int64_t kvh = parseSpecIntVal(spec, "kv_heads=", -1);
        int64_t D = parseSpecIntVal(spec, "head_dim=", -1);
        int64_t dRot = parseSpecIntVal(spec, "d_rot=", D);
        bool hasQkNorm = parseSpecIntVal(spec, "has_qk_norm=", 0) != 0;
        bool hasBias = parseSpecIntVal(spec, "has_bias=", 0) != 0;
        bool bhsd = parseSpecIntVal(spec, "bhsd=", 1) != 0;
        if (batch != 1 || seqLen <= 0 || seqLen > 64 || D <= 0 || D > 256 ||
            hasBias || call.getNumOperands() < 3 || call.getNumResults() < 3) {
          return fail("L12127");
        }
        auto qkvLoc = resolveVal(call.getOperand(0));
        auto cosLoc = resolveVal(call.getOperand(1));
        auto sinLoc = resolveVal(call.getOperand(2));
        if (!qkvLoc || !cosLoc || !sinLoc) return fail("L12132");

        // If cos/sin table has width dRot (= 2 * half_rot), copy left half_rot
        // slice once so exec_qkv_rope_split's half_rot row stride matches.
        auto sliceCosOrSinIfFullDim = [&](Value rawVal, VLoc rawLoc) -> VLoc {
          auto rt = dyn_cast<RankedTensorType>(rawVal.getType());
          int64_t halfRot = dRot / 2;
          if (!rt || rt.getRank() == 0 || rt.getDimSize(rt.getRank() - 1) != dRot ||
              halfRot <= 0) {
            return rawLoc;
          }
          auto key = std::make_tuple(rawLoc.bufId, rawLoc.byteOff, seqLen, dRot);
          auto it = ropeHalfCache.find(key);
          if (it != ropeHalfCache.end()) return it->second;
          int hId = newScratchBuf(static_cast<uint64_t>(seqLen * halfRot) * 2ULL,
                                  vOps.size());
          VOp cp;
          cp.opcode = kActionOpElemOrSlice;
          cp.d0 = static_cast<uint32_t>(seqLen);
          cp.d1 = static_cast<uint32_t>(halfRot);
          cp.d2 = kActionSubCopy;
          cp.aux[0] = static_cast<uint32_t>(dRot);
          cp.aux[2] = static_cast<uint32_t>(halfRot);
          cp.aux[3] = kActionDtypeBf16;
          cp.in[0] = rawLoc;
          cp.out[0] = {hId, 0};
          emitVOp(cp);
          VLoc resLoc{hId, 0};
          ropeHalfCache[key] = resLoc;
          return resLoc;
        };
        VLoc cosUse = sliceCosOrSinIfFullDim(call.getOperand(1), *cosLoc);
        VLoc sinUse = sliceCosOrSinIfFullDim(call.getOperand(2), *sinLoc);

        VLoc qnwLoc, knwLoc;
        if (hasQkNorm) {
          if (call.getNumOperands() < 5) return fail("L12168");
          auto qn = resolveVal(call.getOperand(3));
          auto kn = resolveVal(call.getOperand(4));
          if (!qn || !kn) return fail("L12171");
          qnwLoc = *qn;
          knwLoc = *kn;
        }

        int qOutId = newScratchBuf(static_cast<uint64_t>(seqLen * qh * D) * 2ULL,
                                   vOps.size());
        int kOutId = newScratchBuf(static_cast<uint64_t>(seqLen * kvh * D) * 2ULL,
                                   vOps.size());
        int vOutId = newScratchBuf(static_cast<uint64_t>(seqLen * kvh * D) * 2ULL,
                                   vOps.size());
        VOp rOp;
        rOp.opcode = kActionOpQkvRopeSplit;
        rOp.d0 = static_cast<uint32_t>(seqLen);
        rOp.d1 = static_cast<uint32_t>(qh);
        rOp.d2 = static_cast<uint32_t>(kvh);
        rOp.d3 = static_cast<uint32_t>(D);
        rOp.aux[0] = static_cast<uint32_t>(dRot);
        rOp.aux[1] = 0u;
        rOp.aux[2] = bhsd ? 1u : 0u;
        rOp.aux[3] = static_cast<uint32_t>((qh + 2 * kvh) * D);
        rOp.flags = (hasQkNorm ? 3u : 0u) | 4u;
        rOp.f0 = parseSpecFloatVal(spec, "eps=", 1e-6f);
        rOp.in[0] = *qkvLoc;
        rOp.in[1] = cosUse;
        rOp.in[2] = sinUse;
        if (hasQkNorm) {
          rOp.in[3] = qnwLoc;
          rOp.in[4] = knwLoc;
        }
        rOp.out[0] = {qOutId, 0};
        rOp.out[1] = {kOutId, 0};
        rOp.out[2] = {vOutId, 0};
        emitVOp(rOp);

        valMap[call.getResult(0)] = {qOutId, 0};
        valMap[call.getResult(1)] = {kOutId, 0};
        valMap[call.getResult(2)] = {vOutId, 0};
        continue;
      }

      // F. Split-KV / Ring-KV / Cross Attention.
      if (kid == "laser_flash_attn_split_kv_sm120" ||
          kid == "laser_curated_splitkv_attn_sm120" ||
          kid == "laser_curated_prefill_attn_sm120") {
        int64_t batch = parseSpecIntVal(spec, "batch=", 1);
        int64_t qTok = parseSpecIntVal(spec, "q_tokens=", -1);
        int64_t kvTok = parseSpecIntVal(spec, "kv_tokens=", -1);
        int64_t kvStride = parseSpecIntVal(spec, "kv_stride=", kvTok);
        int64_t qh = parseSpecIntVal(spec, "q_heads=", -1);
        int64_t kvh = parseSpecIntVal(spec, "kv_heads=", -1);
        int64_t D = parseSpecIntVal(spec, "head_dim=", -1);
        bool causal = parseSpecIntVal(spec, "causal=", 0) != 0;
        bool bhsd = parseSpecIntVal(spec, "bhsd=", 1) != 0;
        bool useRing = parseSpecIntVal(spec, "use_ring_segments=", 0) != 0;
        int64_t seg0Len = parseSpecIntVal(spec, "kv_seq_offset=", kvTok);
        int64_t seg1Stride =
            parseSpecIntVal(spec, "kv_seq_stride=", std::max<int64_t>(0, kvTok - seg0Len));
        if (batch != 1 || qTok <= 0 || qTok > 64 || kvTok <= 0 || D <= 0 ||
            D > 256 || parseSpecIntVal(spec, "window_size=", 0) != 0 ||
            parseSpecIntVal(spec, "banded_width=", 0) != 0) {
          return fail("L12232");
        }
        if (call.getNumOperands() < (useRing ? 5u : 3u)) return fail("L12234");
        auto qLoc = resolveVal(call.getOperand(0));
        auto k0Loc = resolveVal(call.getOperand(1));
        auto v0Loc = resolveVal(call.getOperand(2));
        if (!qLoc || !k0Loc || !v0Loc) return fail("L12238");
        VLoc k1Loc, v1Loc;
        if (useRing) {
          auto k1Opt = resolveVal(call.getOperand(3));
          auto v1Opt = resolveVal(call.getOperand(4));
          if (!k1Opt || !v1Opt) return fail("L12243");
          k1Loc = *k1Opt;
          v1Loc = *v1Opt;
        }

        int outId = newScratchBuf(static_cast<uint64_t>(qTok * qh * D) * 2ULL,
                                  vOps.size());
        VOp aOp;
        aOp.opcode = kActionOpAttnSplitKv;
        aOp.d0 = static_cast<uint32_t>(qTok);
        aOp.d1 = static_cast<uint32_t>(kvTok);
        aOp.d2 = static_cast<uint32_t>(qh);
        aOp.d3 = static_cast<uint32_t>(kvh);
        aOp.aux[0] = static_cast<uint32_t>(D);
        aOp.aux[1] = static_cast<uint32_t>(useRing ? seg0Len : kvTok);
        aOp.aux[2] = static_cast<uint32_t>(kvStride);
        aOp.aux[3] = static_cast<uint32_t>(useRing ? seg1Stride : 0);
        aOp.flags = (causal ? 1u : 0u) | (bhsd ? 2u : 0u) | (useRing ? 4u : 0u);
        aOp.f0 = parseSpecFloatVal(spec, "scale=", 0.0f);
        aOp.in[0] = *qLoc;
        aOp.in[1] = *k0Loc;
        aOp.in[2] = *v0Loc;
        if (useRing) {
          aOp.in[3] = k1Loc;
          aOp.in[4] = v1Loc;
        }
        aOp.out[0] = {outId, 0};
        emitVOp(aOp);

        maxPartialsBytes =
            std::max<uint64_t>(maxPartialsBytes,
                     16ULL * static_cast<uint64_t>(qTok * qh * (D + 2)) * 4ULL);
        valMap[call.getResult(0)] = {outId, 0};
        continue;
      }

      // G. GLU / GELU / SiLU activations.
      if (kid == "laser_curated_swiglu_quant_sm120" ||
          kid == "laser_curated_geglu_quant_sm120" ||
          kid == "laser_fused_silu_mul_quant_sm120" ||
          kid == "laser_fused_gelu_quant_sm120" ||
          kid == "laser_fused_act_quant_sm120") {
        int64_t M = parseSpecIntVal(spec, "M=", -1);
        int64_t N = parseSpecIntVal(spec, "N=", parseSpecIntVal(spec, "K=", -1));
        if (M <= 0 || N <= 0 || call.getNumOperands() < 1) return fail("L12287");
        auto in0Loc = resolveVal(call.getOperand(0));
        if (!in0Loc) return fail("L12289");
        VLoc in1Loc;
        bool has2 = call.getNumOperands() >= 2;
        if (has2) {
          auto opt1 = resolveVal(call.getOperand(1));
          if (!opt1) return fail("L12294");
          in1Loc = *opt1;
        }
        auto in0Ty = dyn_cast<RankedTensorType>(call.getOperand(0).getType());
        int64_t inLastDim =
            (in0Ty && in0Ty.getRank() >= 1) ? in0Ty.getDimSize(in0Ty.getRank() - 1) : N;
        uint32_t gluKind = kActionGluSwiglu;
        if (kid == "laser_curated_geglu_quant_sm120" ||
            parseSpecIntVal(spec, "is_geglu=", 0) != 0 ||
            parseSpecIntVal(spec, "act_kind=", -1) == 2) {
          gluKind = kActionGluGeglu;
        } else if (kid == "laser_fused_gelu_quant_sm120" ||
                   parseSpecIntVal(spec, "act_kind=", -1) == 1) {
          gluKind = has2 ? kActionGluGeglu : kActionGluGelu;
        } else if (kid == "laser_fused_act_quant_sm120" && !has2 &&
                   inLastDim == N) {
          gluKind = kActionGluSilu;
        }
        int outId = newScratchBuf(static_cast<uint64_t>(M * N) * 2ULL, vOps.size());
        VOp act;
        act.opcode = kActionOpActGlu;
        act.d0 = static_cast<uint32_t>(M);
        act.d1 = static_cast<uint32_t>(N);
        act.d2 = gluKind;
        act.d3 = 0u; // BF16 output inside ActionLoop!
        act.aux[0] = kActionSfSwizzled128x4;
        act.aux[1] = static_cast<uint32_t>(
            (gluKind <= kActionGluGeglu) ? (2 * N) : N);
        act.aux[2] = static_cast<uint32_t>(N);
        act.in[0] = *in0Loc;
        if (has2) act.in[1] = in1Loc;
        act.out[0] = {outId, 0};
        emitVOp(act);
        valMap[call.getResult(0)] = {outId, 0};
        continue;
      }

      // H. Tier-2 elementwise ops.
      if (kid == "laser_elem_generic_sm120") {
        StringRef eOp = parseSpecStrVal(spec, "op=", "");
        int64_t M = parseSpecIntVal(spec, "M=", -1);
        int64_t K = parseSpecIntVal(spec, "K=", -1);
        int64_t bcast = parseSpecIntVal(spec, "bcast=", 0);
        if (bcast == 6) {
          SmallVector<int64_t> sh, sub;
          if (parseSpecIntList(parseSpecStrVal(spec, "shape=", ""), sh) &&
              parseSpecIntList(parseSpecStrVal(spec, "sub_shape=", ""), sub) &&
              sh.size() == sub.size() && sub.back() == K) {
            int64_t subProd = 1;
            for (int64_t x : sub) subProd *= x;
            if (subProd == K) bcast = 1;
          }
        }
        StringRef dtInTok = parseSpecStrVal(spec, "dtype_in=", "bf16");
        StringRef dtOutTok = parseSpecStrVal(spec, "dtype_out=", dtInTok);
        if (M <= 0 || K <= 0 || bcast < 0 || bcast > 2 ||
            (dtInTok != "bf16" && dtInTok != "f32") ||
            (dtOutTok != "bf16" && dtOutTok != "f32")) {
          return fail("L12352");
        }
        if (eOp == "silu" || eOp == "gelu") {
          auto in0Loc = resolveVal(call.getOperand(0));
          if (!in0Loc || dtInTok != "bf16" || dtOutTok != "bf16") return fail("L12356");
          int outId = newScratchBuf(static_cast<uint64_t>(M * K) * 2ULL, vOps.size());
          VOp act;
          act.opcode = kActionOpActGlu;
          act.d0 = static_cast<uint32_t>(M);
          act.d1 = static_cast<uint32_t>(K);
          act.d2 = (eOp == "silu") ? kActionGluSilu : kActionGluGelu;
          act.d3 = 0u;
          act.aux[1] = static_cast<uint32_t>(K);
          act.in[0] = *in0Loc;
          act.out[0] = {outId, 0};
          emitVOp(act);
          valMap[call.getResult(0)] = {outId, 0};
          continue;
        }
        uint32_t subOp = 0u;
        bool isBinary = false;
        if (eOp == "cast") {
          if (dtInTok == dtOutTok) {
            subOp = kActionSubCopy;
          } else if (dtInTok == "bf16" && dtOutTok == "f32") {
            subOp = kActionSubBf16ToF32;
          } else if (dtInTok == "f32" && dtOutTok == "bf16") {
            subOp = kActionSubF32ToBf16;
          } else {
            return fail("L12381");
          }
        } else if (eOp == "affine") {
          if (dtInTok != dtOutTok) return fail("L12384");
          subOp = kActionSubAffine;
        } else if (eOp == "axpby") {
          if (dtInTok != dtOutTok) return fail("L12387");
          subOp = kActionSubAxpby;
          isBinary = true;
        } else if (eOp == "mul") {
          if (dtInTok != dtOutTok) return fail("L12391");
          subOp = kActionSubMul;
          isBinary = true;
        } else if (eOp == "add") {
          if (dtInTok != dtOutTok) return fail("L12395");
          subOp = kActionSubAdd;
          isBinary = true;
        } else {
          return fail("L12399");
        }
        auto in0Loc = resolveVal(call.getOperand(0));
        if (!in0Loc) return fail("L12402");
        VLoc in1Loc;
        if (isBinary) {
          if (call.getNumOperands() < 2) return fail("L12405");
          auto opt1 = resolveVal(call.getOperand(1));
          if (!opt1) return fail("L12407");
          in1Loc = *opt1;
        }
        uint64_t outEb = (dtOutTok == "f32") ? 4ULL : 2ULL;
        int outId = newScratchBuf(static_cast<uint64_t>(M * K) * outEb, vOps.size());
        VOp el;
        el.opcode = kActionOpElemOrSlice;
        el.d0 = static_cast<uint32_t>(M);
        el.d1 = static_cast<uint32_t>(K);
        el.d2 = subOp;
        el.d3 = static_cast<uint32_t>(bcast);
        el.f0 = parseSpecFloatVal(spec, "alpha=", 1.0f);
        el.f1 = parseSpecFloatVal(spec, "beta=", (subOp == kActionSubAffine ? 0.0f : 1.0f));
        el.aux[0] = static_cast<uint32_t>(K);
        el.aux[1] = static_cast<uint32_t>(bcast == 2 ? 1 : K);
        el.aux[2] = static_cast<uint32_t>(K);
        el.aux[3] = (dtInTok == "f32") ? kActionDtypeFp32 : kActionDtypeBf16;
        el.in[0] = *in0Loc;
        if (isBinary) el.in[1] = in1Loc;
        el.out[0] = {outId, 0};
        emitVOp(el);
        valMap[call.getResult(0)] = {outId, 0};
        continue;
      }

      // I. Tier-2 slice extract / pad / insert.
      if (kid == "laser_slice_insert_pad_sm120") {
        StringRef sOp = parseSpecStrVal(spec, "op=", "");
        StringRef dtTok = parseSpecStrVal(spec, "dtype_in=", "bf16");
        if (dtTok != "bf16" && dtTok != "f32") return fail("L12436");
        uint32_t dtCode = (dtTok == "f32") ? kActionDtypeFp32 : kActionDtypeBf16;
        uint64_t eb = (dtTok == "f32") ? 4ULL : 2ULL;
        SmallVector<int64_t> sh, sub, off;
        if (!parseSpecIntList(parseSpecStrVal(spec, "shape=", ""), sh) ||
            !parseSpecIntList(parseSpecStrVal(spec, "sub_shape=", ""), sub) ||
            !parseSpecIntList(parseSpecStrVal(spec, "off=", ""), off) ||
            sh.size() != sub.size() || sh.size() != off.size()) {
          return fail("L12444");
        }
        int nd = static_cast<int>(sh.size());
        int64_t flatOff = 0, strideProd = 1, subProd = 1, fullProd = 1;
        bool contig = true, seenPartial = false;
        for (int d = nd - 1; d >= 0; --d) {
          flatOff += off[d] * strideProd;
          if (!seenPartial) {
            if (sub[d] == sh[d] && off[d] == 0) {
              strideProd *= sh[d];
              subProd *= sub[d];
              fullProd *= sh[d];
              continue;
            }
            seenPartial = true;
          } else {
            if (sub[d] != 1) contig = false;
          }
          strideProd *= sh[d];
          subProd *= sub[d];
          fullProd *= sh[d];
        }
        // Check 2D strided slice along last dim when nd == 2 (or leading dims == 1).
        bool is2DStrided = false;
        int64_t sRows = 1, sCols = sub.back(), fCols = sh.back(), sRowOff = 0,
                sColOff = off.back();
        if (!contig && off.back() >= 0) {
          is2DStrided = true;
          for (int d = 0; d < nd - 2; ++d) {
            if (sub[d] != 1 || sh[d] != 1 || off[d] != 0) is2DStrided = false;
          }
          if (nd >= 2) {
            sRows = sub[nd - 2];
            sRowOff = off[nd - 2];
          }
        }
        if (sOp == "extract") {
          auto srcLoc = resolveVal(call.getOperand(0));
          if (!srcLoc) return fail("L12482");
          if (contig) {
            valMap[call.getResult(0)] = {
                srcLoc->bufId,
                srcLoc->byteOff + static_cast<uint64_t>(flatOff) * eb};
            continue;
          }
          if (is2DStrided) {
            int outId = newScratchBuf(static_cast<uint64_t>(sRows * sCols) * eb,
                                      vOps.size());
            VOp cp;
            cp.opcode = kActionOpElemOrSlice;
            cp.d0 = static_cast<uint32_t>(sRows);
            cp.d1 = static_cast<uint32_t>(sCols);
            cp.d2 = kActionSubCopy;
            cp.aux[0] = static_cast<uint32_t>(fCols);
            cp.aux[2] = static_cast<uint32_t>(sCols);
            cp.aux[3] = dtCode;
            cp.in[0] = {srcLoc->bufId,
                        srcLoc->byteOff +
                            static_cast<uint64_t>(sRowOff * fCols + sColOff) * eb};
            cp.out[0] = {outId, 0};
            emitVOp(cp);
            valMap[call.getResult(0)] = {outId, 0};
            continue;
          }
          return fail("L12508");
        }
        if (sOp == "pad") {
          if (!contig && !is2DStrided) return fail("L12511");
          auto srcLoc = resolveVal(call.getOperand(0));
          if (!srcLoc) return fail("L12513");
          float padVal = parseSpecFloatVal(spec, "pad_val=", 0.0f);
          uint64_t bits = 0;
          if (eb == 4) {
            uint32_t u32 = llvm::bit_cast<uint32_t>(padVal);
            bits = u32;
          } else {
            llvm::APFloat apf(padVal);
            bool loses = false;
            apf.convert(llvm::APFloat::BFloat(),
                        llvm::APFloat::rmNearestTiesToEven, &loses);
            bits = static_cast<uint64_t>(apf.bitcastToAPInt().getZExtValue());
          }
          int cstId = getConstSplatBuf(bits, static_cast<unsigned>(eb * 8u),
                                       static_cast<uint64_t>(fullProd));
          int outId = newScratchBuf(static_cast<uint64_t>(fullProd) * eb,
                                    vOps.size());
          VOp initCopy;
          initCopy.opcode = kActionOpElemOrSlice;
          initCopy.d0 = 1u;
          initCopy.d1 = static_cast<uint32_t>(fullProd);
          initCopy.d2 = kActionSubCopy;
          initCopy.aux[0] = static_cast<uint32_t>(fullProd);
          initCopy.aux[2] = static_cast<uint32_t>(fullProd);
          initCopy.aux[3] = dtCode;
          initCopy.in[0] = {cstId, 0};
          initCopy.out[0] = {outId, 0};
          emitVOp(initCopy);

          VOp insCopy;
          insCopy.opcode = kActionOpElemOrSlice;
          insCopy.d0 = static_cast<uint32_t>(contig ? 1 : sRows);
          insCopy.d1 = static_cast<uint32_t>(contig ? subProd : sCols);
          insCopy.d2 = kActionSubCopy;
          insCopy.aux[0] = static_cast<uint32_t>(contig ? subProd : sCols);
          insCopy.aux[2] = static_cast<uint32_t>(contig ? subProd : fCols);
          insCopy.aux[3] = dtCode;
          insCopy.in[0] = *srcLoc;
          insCopy.out[0] = {outId, static_cast<uint64_t>(flatOff) * eb};
          emitVOp(insCopy);
          valMap[call.getResult(0)] = {outId, 0};
          continue;
        }
        if (sOp == "insert" && call.getNumOperands() >= 2) {
          if (!contig && !is2DStrided) return fail("L12557");
          auto dstLoc = resolveVal(call.getOperand(0));
          auto srcLoc = resolveVal(call.getOperand(1));
          if (!dstLoc || !srcLoc) return fail("L12560");
          int outId = newScratchBuf(static_cast<uint64_t>(fullProd) * eb,
                                    vOps.size());
          VOp bgCopy;
          bgCopy.opcode = kActionOpElemOrSlice;
          bgCopy.d0 = 1u;
          bgCopy.d1 = static_cast<uint32_t>(fullProd);
          bgCopy.d2 = kActionSubCopy;
          bgCopy.aux[0] = static_cast<uint32_t>(fullProd);
          bgCopy.aux[2] = static_cast<uint32_t>(fullProd);
          bgCopy.aux[3] = dtCode;
          bgCopy.in[0] = *dstLoc;
          bgCopy.out[0] = {outId, 0};
          emitVOp(bgCopy);

          VOp ovCopy;
          ovCopy.opcode = kActionOpElemOrSlice;
          ovCopy.d0 = static_cast<uint32_t>(contig ? 1 : sRows);
          ovCopy.d1 = static_cast<uint32_t>(contig ? subProd : sCols);
          ovCopy.d2 = kActionSubCopy;
          ovCopy.aux[0] = static_cast<uint32_t>(contig ? subProd : sCols);
          ovCopy.aux[2] = static_cast<uint32_t>(contig ? subProd : fCols);
          ovCopy.aux[3] = dtCode;
          ovCopy.in[0] = *srcLoc;
          ovCopy.out[0] = {outId, static_cast<uint64_t>(flatOff) * eb};
          emitVOp(ovCopy);
          valMap[call.getResult(0)] = {outId, 0};
          continue;
        }
        return fail("L12589");
      }

      // Any unrecognized Flow::CallOp cleanly falls back.
      return fail(std::string("unsupported_call:") + spec.str());
    }

    // Advance iter_args via scf.yield.
    SmallVector<VLoc> nextIterLocs(forOp.getNumRegionIterArgs());
    for (unsigned a = 0; a < forOp.getNumRegionIterArgs(); ++a) {
      if (static_cast<int>(a) == stepIdxArgPos) continue;
      auto yLoc = resolveVal(yieldOp.getOperand(a));
      if (!yLoc) return fail("L12601");
      nextIterLocs[a] = *yLoc;
    }
    iterLocs = std::move(nextIterLocs);
  }

  if (vOps.empty() || numSteps * singleStepCallCount < 20) {
    return fail("L12608");
  }

  // Emit final copies for used loop results.
  for (unsigned di = 0; di < usedResults.size(); ++di) {
    unsigned origIdx = usedResults[di];
    auto rt = dyn_cast<RankedTensorType>(forOp.getResult(origIdx).getType());
    if (!rt || !rt.hasStaticShape()) return fail("L12615");
    uint32_t dtCode = rt.getElementType().isF32()
                          ? kActionDtypeFp32
                          : (rt.getElementType().isBF16() ? kActionDtypeBf16
                                                          : 99u);
    if (dtCode == 99u) return fail("L12620");
    int64_t elems = rt.getNumElements();
    VOp cp;
    cp.opcode = kActionOpElemOrSlice;
    cp.d0 = 1u;
    cp.d1 = static_cast<uint32_t>(elems);
    cp.d2 = kActionSubCopy;
    cp.aux[0] = static_cast<uint32_t>(elems);
    cp.aux[2] = static_cast<uint32_t>(elems);
    cp.aux[3] = dtCode;
    cp.in[0] = iterLocs[origIdx];
    cp.out[0] = {loopOutToBuf[di], 0};
    emitVOp(cp);
  }

  // Partition static slab items into chunks of <= 32 updates each so Stream's
  // AffinityAnalysis solver (default max_iterations=128) always converges.
  SmallVector<int> staticIds;
  for (int i = 0; i < static_cast<int>(bufs.size()); ++i) {
    if (bufs[i].kind == BufKind::StaticSlab) staticIds.push_back(i);
  }
  size_t availInputSlots =
      (runtimeInputs.size() < 256) ? (256 - runtimeInputs.size()) : 0;
  if (availInputSlots == 0) return fail("too_many_inputs");
  size_t chunkSize = 32;
  if (!staticIds.empty()) {
    size_t needSlabs = (staticIds.size() + chunkSize - 1) / chunkSize;
    if (needSlabs > availInputSlots) {
      chunkSize = (staticIds.size() + availInputSlots - 1) / availInputSlots;
      if (chunkSize > 80) return fail("slab_depth_exceeded");
    }
  }
  size_t numSlabs =
      staticIds.empty() ? 0 : ((staticIds.size() + chunkSize - 1) / chunkSize);
  SmallVector<uint64_t> slabTotalBytes(numSlabs, 0);
  SmallVector<SmallVector<int>> slabChunkIds(numSlabs);
  for (size_t idx = 0; idx < staticIds.size(); ++idx) {
    size_t g = idx / chunkSize;
    int id = staticIds[idx];
    bufs[id].assignedSlot = kActionSlotInBase + static_cast<uint16_t>(g);
    bufs[id].assignedByteOff = slabTotalBytes[g];
    slabTotalBytes[g] += std::max<uint64_t>(64ULL, bufs[id].bytes);
    slabChunkIds[g].push_back(id);
  }
  uint16_t numSlabSlots = static_cast<uint16_t>(std::max<size_t>(1, numSlabs));
  uint16_t rtIdx = 0;
  for (size_t i = 0; i < bufs.size(); ++i) {
    if (bufs[i].kind == BufKind::RuntimeIn) {
      bufs[i].assignedSlot = kActionSlotInBase + numSlabSlots + rtIdx++;
      bufs[i].assignedByteOff = 0;
    } else if (bufs[i].kind == BufKind::LoopOut) {
      bufs[i].assignedSlot = bufs[i].outSlotIdx;
      bufs[i].assignedByteOff = 0;
    }
  }

  // Linear-scan interval coloring for Scratch buffers above barrier+partials.
  uint64_t scratchBase = 256ULL + alignUpPow2(maxPartialsBytes, 256ULL);
  constexpr uint64_t kMaxScratchBytes = 32ULL * 1024ULL * 1024ULL;
  if (scratchBase >= kMaxScratchBytes) return fail("L12656");

  SmallVector<int> scratchIds;
  for (int i = 0; i < static_cast<int>(bufs.size()); ++i) {
    if (bufs[i].kind == BufKind::Scratch) scratchIds.push_back(i);
  }
  llvm::sort(scratchIds, [&](int a, int b) {
    if (bufs[a].birthOp != bufs[b].birthOp)
      return bufs[a].birthOp < bufs[b].birthOp;
    return a < b;
  });

  struct AllocChunk {
    uint64_t off;
    uint64_t size;
    size_t death;
  };
  SmallVector<AllocChunk> active;
  SmallVector<std::pair<uint64_t, uint64_t>> freeBlocks; // (off, size)
  uint64_t bumpEnd = scratchBase;

  for (int id : scratchIds) {
    size_t curBirth = bufs[id].birthOp;
    uint64_t need = bufs[id].bytes;
    // Expire intervals strictly dead BEFORE curBirth.
    for (size_t ai = 0; ai < active.size();) {
      if (active[ai].death < curBirth) {
        freeBlocks.push_back({active[ai].off, active[ai].size});
        active[ai] = active.back();
        active.pop_back();
      } else {
        ++ai;
      }
    }
    if (freeBlocks.size() > 1) {
      llvm::sort(freeBlocks,
                 [](const auto &x, const auto &y) { return x.first < y.first; });
      SmallVector<std::pair<uint64_t, uint64_t>> coalesced;
      for (const auto &fb : freeBlocks) {
        if (!coalesced.empty() &&
            coalesced.back().first + coalesced.back().second == fb.first) {
          coalesced.back().second += fb.second;
        } else {
          coalesced.push_back(fb);
        }
      }
      freeBlocks = std::move(coalesced);
    }

    int bestIdx = -1;
    uint64_t bestSize = UINT64_MAX;
    for (int fi = 0; fi < static_cast<int>(freeBlocks.size()); ++fi) {
      if (freeBlocks[fi].second >= need && freeBlocks[fi].second < bestSize) {
        bestSize = freeBlocks[fi].second;
        bestIdx = fi;
      }
    }
    uint64_t chosenOff = 0;
    if (bestIdx >= 0) {
      chosenOff = freeBlocks[bestIdx].first;
      uint64_t rem = freeBlocks[bestIdx].second - need;
      if (rem > 0) {
        freeBlocks[bestIdx].first += need;
        freeBlocks[bestIdx].second = rem;
      } else {
        freeBlocks.erase(freeBlocks.begin() + bestIdx);
      }
    } else {
      chosenOff = bumpEnd;
      bumpEnd += need;
      if (bumpEnd > kMaxScratchBytes) return fail("L12726");
    }
    bufs[id].assignedSlot = kActionSlotScratch;
    bufs[id].assignedByteOff = chosenOff;
    active.push_back({chosenOff, need, bufs[id].deathOp});
  }

  // Materialize packed static slabs in util.initializer if needed.
  OpBuilder modBuilder(moduleOp.getContext());
  Location loc = forOp.getLoc();
  SmallVector<Value> slabLoadVals;
  if (numSlabs > 0) {
    IREE::Util::InitializerOp targetInit;
    for (auto initOp : moduleOp.getOps<IREE::Util::InitializerOp>()) {
      targetInit = initOp;
      if (initOp->hasAttr("laser.hoisted_init")) break;
    }
    if (!targetInit) {
      modBuilder.setInsertionPointToStart(moduleOp.getBody());
      targetInit = IREE::Util::InitializerOp::create(modBuilder, loc);
      targetInit->setAttr("laser.hoisted_init", modBuilder.getUnitAttr());
      Block *b = targetInit.addEntryBlock();
      OpBuilder ib(b, b->begin());
      IREE::Util::ReturnOp::create(ib, loc);
    }
    Block &initBlk = targetInit.getBody().front();
    Operation *initTerm = initBlk.getTerminator();
    OpBuilder ib(initTerm);
    auto i8Ty = ib.getI8Type();

    // Map global stores inside targetInit so quantized weights forward directly.
    llvm::StringMap<Value> initStoredMap;
    for (Operation &iop : initBlk.without_terminator()) {
      if (auto st = dyn_cast<IREE::Util::GlobalStoreOp>(&iop)) {
        initStoredMap[st.getGlobal()] = st.getValue();
      }
    }

    for (size_t gIdx = 0; gIdx < numSlabs; ++gIdx) {
      auto slabTy = RankedTensorType::get(
          {static_cast<int64_t>(slabTotalBytes[gIdx])}, i8Ty);
      Value slabCur =
          IREE::Flow::TensorEmptyOp::create(ib, loc, slabTy, ValueRange{})
              .getResult();
      for (int id : slabChunkIds[gIdx]) {
        const BufDesc &bd = bufs[id];
        Value srcInInit;
        if (bd.isConstSplat) {
          uint64_t count =
              bd.bytes / std::max<uint64_t>(1ULL, (bd.elemBits + 7u) / 8u);
          auto eTy = (bd.elemBits == 32) ? static_cast<Type>(ib.getF32Type())
                                         : static_cast<Type>(ib.getBF16Type());
          auto sTy = RankedTensorType::get({static_cast<int64_t>(count)}, eTy);
          Attribute fillAttr =
              (bd.elemBits == 32)
                  ? cast<Attribute>(ib.getFloatAttr(
                        eTy, llvm::bit_cast<float>(
                                 static_cast<uint32_t>(bd.constSplatBits))))
                  : cast<Attribute>(ib.getFloatAttr(
                        eTy, llvm::APFloat(llvm::APFloat::BFloat(),
                                           llvm::APInt(16, bd.constSplatBits))));
          auto dea = DenseElementsAttr::get(sTy, fillAttr);
          srcInInit =
              IREE::Flow::TensorConstantOp::create(ib, loc, sTy, dea).getResult();
        } else {
          Operation *def = bd.srcVal.getDefiningOp();
          if (auto cst = dyn_cast<arith::ConstantOp>(def)) {
            srcInInit = IREE::Flow::TensorConstantOp::create(
                            ib, loc, cst.getType(), cast<TypedAttr>(cst.getValue()))
                            .getResult();
          } else if (auto fc = dyn_cast<IREE::Flow::TensorConstantOp>(def)) {
            srcInInit = IREE::Flow::TensorConstantOp::create(
                            ib, loc, fc.getType(), cast<TypedAttr>(fc.getValue()))
                            .getResult();
          } else if (auto sp = dyn_cast<IREE::Flow::TensorSplatOp>(def)) {
            double dv = 0.0;
            getScalarFloatConst(sp.getValue(), dv);
            auto rTy = cast<RankedTensorType>(sp.getType());
            Attribute fa = rTy.getElementType().isF32()
                               ? cast<Attribute>(ib.getF32FloatAttr(static_cast<float>(dv)))
                               : cast<Attribute>(ib.getFloatAttr(ib.getBF16Type(), dv));
            srcInInit = IREE::Flow::TensorConstantOp::create(
                            ib, loc, rTy, DenseElementsAttr::get(rTy, fa))
                            .getResult();
          } else if (auto gl = dyn_cast<IREE::Util::GlobalLoadOp>(def)) {
            auto itS = initStoredMap.find(gl.getGlobal());
            if (itS != initStoredMap.end()) {
              srcInInit = itS->second;
            } else if (auto g = moduleOp.lookupSymbol<IREE::Util::GlobalOp>(
                           gl.getGlobal())) {
              if (g.getInitialValueAttr() &&
                  isa<TypedAttr>(g.getInitialValueAttr())) {
                srcInInit = IREE::Flow::TensorConstantOp::create(
                                ib, loc, g.getType(),
                                cast<TypedAttr>(g.getInitialValueAttr()))
                                .getResult();
              } else {
                auto l2 = IREE::Util::GlobalLoadOp::create(ib, loc, gl.getType(),
                                                           gl.getGlobal());
                l2.setGlobalImmutable(true);
                srcInInit = l2.getResult();
              }
            }
          }
        }
        if (!srcInInit) return fail("L12825");
        uint64_t rawBytes = typeByteSize(srcInInit.getType());
        auto i8VecTy =
            RankedTensorType::get({static_cast<int64_t>(rawBytes)}, i8Ty);
        Value srcI8 =
            IREE::Flow::TensorBitCastOp::create(ib, loc, i8VecTy, srcInInit, ValueRange{})
                .getResult();
        Value offIdx = arith::ConstantIndexOp::create(
            ib, loc, static_cast<int64_t>(bd.assignedByteOff));
        slabCur = IREE::Flow::TensorUpdateOp::create(ib, loc, slabCur,
                                                     ValueRange{offIdx}, srcI8)
                      .getResult();
      }

      std::string slabName =
          "__laser_action_slab_" + std::to_string(slabCounter++);
      modBuilder.setInsertionPointToStart(moduleOp.getBody());
      auto slabGlobal = IREE::Util::GlobalOp::create(
          modBuilder, loc, slabName, /*isMutable=*/false, slabTy);
      SymbolTable::setSymbolVisibility(slabGlobal,
                                       SymbolTable::Visibility::Private);
      IREE::Util::GlobalStoreOp::create(ib, loc, slabCur, slabName);

      OpBuilder bBefore(forOp);
      auto gLoad = IREE::Util::GlobalLoadOp::create(bBefore, loc, slabTy, slabName);
      gLoad.setGlobalImmutable(true);
      slabLoadVals.push_back(gLoad.getResult());
    }
  } else {
    OpBuilder bBefore(forOp);
    auto i8Ty = bBefore.getI8Type();
    auto dummyTy = RankedTensorType::get({64}, i8Ty);
    slabLoadVals.push_back(
        arith::ConstantOp::create(
            bBefore, loc,
            DenseElementsAttr::get(dummyTy, bBefore.getI8IntegerAttr(0)))
            .getResult());
  }

  // Finalize concrete ActionOpDesc array.
  std::vector<ActionOpDescData> ops(vOps.size());
  auto resolveRef = [&](const VLoc &vl) -> ActionPtrRefData {
    ActionPtrRefData r;
    if (vl.bufId < 0 || vl.bufId >= static_cast<int>(bufs.size())) return r;
    r.slot = bufs[vl.bufId].assignedSlot;
    r.byte_offset = bufs[vl.bufId].assignedByteOff + vl.byteOff;
    return r;
  };
  for (size_t i = 0; i < vOps.size(); ++i) {
    ActionOpDescData &d = ops[i];
    d.opcode = vOps[i].opcode;
    d.flags = vOps[i].flags;
    d.d0 = vOps[i].d0;
    d.d1 = vOps[i].d1;
    d.d2 = vOps[i].d2;
    d.d3 = vOps[i].d3;
    d.f0 = vOps[i].f0;
    d.f1 = vOps[i].f1;
    for (int j = 0; j < 4; ++j) d.aux[j] = vOps[i].aux[j];
    for (int j = 0; j < 6; ++j) d.in[j] = resolveRef(vOps[i].in[j]);
    for (int j = 0; j < 3; ++j) d.out[j] = resolveRef(vOps[i].out[j]);
  }

  OpBuilder builder(forOp);
  auto i8Ty = builder.getI8Type();
  auto bcTy =
      RankedTensorType::get({static_cast<int64_t>(ops.size() * sizeof(ActionOpDescData))},
                            i8Ty);
  auto bcAttr = DenseElementsAttr::get(
      bcTy, ArrayRef<int8_t>(reinterpret_cast<const int8_t *>(ops.data()),
                             ops.size() * sizeof(ActionOpDescData)));
  Value bcVal = arith::ConstantOp::create(builder, loc, bcAttr).getResult();

  SmallVector<Value> callIns{bcVal};
  for (Value sv : slabLoadVals) callIns.push_back(sv);
  for (Value rv : runtimeInputs) callIns.push_back(rv);
  SmallVector<Type> callOutTys;
  for (unsigned origIdx : usedResults) {
    callOutTys.push_back(forOp.getResult(origIdx).getType());
  }

  std::string loopSpec =
      "laser_action_loop_sm120|shape=" + std::to_string(ops.size()) +
      ",num_steps=" + std::to_string(numSteps) + ",tile_config=0";
  auto loopCall = emitFlowCmdCall(moduleOp, forOp, builder, loc, loopSpec,
                                  /*channelId=*/3, enablePdl, callIns,
                                  callOutTys, cmdCounter);
  for (unsigned di = 0; di < usedResults.size(); ++di) {
    forOp.getResult(usedResults[di]).replaceAllUsesWith(loopCall.getResult(di));
  }
  forOp.erase();
  return true;
}

} // namespace

static bool tryLowerSingleForOpToCoopActionDecoder(
    mlir::ModuleOp moduleOp, scf::ForOp forOp, bool enablePdl,
    int64_t &cmdCounter, llvm::StringMap<IREE::Flow::FuncOp> &flowFuncMap,
    const llvm::StringSet<> &mutatedAtRuntimeGlobals) {
  APInt lbInt, ubInt, stepInt;
  if (!matchPattern(forOp.getLowerBound(), m_ConstantInt(&lbInt)) ||
      !matchPattern(forOp.getUpperBound(), m_ConstantInt(&ubInt)) ||
      !matchPattern(forOp.getStep(), m_ConstantInt(&stepInt))) {
    return false;
  }
  int64_t lb = lbInt.getSExtValue();
  int64_t ub = ubInt.getSExtValue();
  int64_t step = stepInt.getSExtValue();
  if (step <= 0 || ub <= lb) return false;
  int64_t numSteps = (ub - lb + step - 1) / step;
  if (numSteps < 2 || numSteps > 64) return false;

  Block *body = forOp.getBody();
  for (Operation &op : body->without_terminator()) {
    if (op.getNumRegions() > 0) return false;
  }
  auto yieldOp = dyn_cast<scf::YieldOp>(body->getTerminator());
  if (!yieldOp) return false;

  int stepIdxArgPos = -1;
  Operation *stepIdxAffineOp = nullptr;
  for (unsigned a = 0; a < forOp.getNumRegionIterArgs(); ++a) {
    if (!forOp.getResult(a).use_empty()) continue;
    Value initVal = forOp.getInitArgs()[a];
    auto initTy = dyn_cast<RankedTensorType>(initVal.getType());
    if (!initTy || !initTy.getElementType().isInteger(32) ||
        initTy.getNumElements() != 1) {
      continue;
    }
    int32_t initCst = 0;
    bool hasInitCst = false;
    if (auto cst = initVal.getDefiningOp<arith::ConstantOp>()) {
      if (auto dea = dyn_cast<DenseIntElementsAttr>(cst.getValue())) {
        initCst = static_cast<int32_t>(dea.getSplatValue<APInt>().getSExtValue());
        hasInitCst = true;
      }
    } else if (auto fc = initVal.getDefiningOp<IREE::Flow::TensorConstantOp>()) {
      if (auto dea = dyn_cast<DenseIntElementsAttr>(fc.getValue())) {
        initCst = static_cast<int32_t>(dea.getSplatValue<APInt>().getSExtValue());
        hasInitCst = true;
      }
    }
    if (!hasInitCst || initCst != lb) continue;
    Value regArg = forOp.getRegionIterArg(a);
    Value yVal = yieldOp.getOperand(a);
    auto affCall = dyn_cast_or_null<IREE::Flow::CallOp>(yVal.getDefiningOp());
    if (!affCall || affCall.getNumOperands() != 1 ||
        affCall.getOperand(0) != regArg) {
      continue;
    }
    auto fn = flowFuncMap.lookup(affCall.getCallee());
    if (!fn) continue;
    StringRef sp = fn->getAttrOfType<StringAttr>("laser_hal.kernel_spec").getValue();
    if (!sp.starts_with("laser_elem_generic_sm120|op=affine,") ||
        !sp.contains("dtype_in=i32")) {
      continue;
    }
    stepIdxArgPos = static_cast<int>(a);
    stepIdxAffineOp = affCall.getOperation();
    break;
  }

  SmallVector<unsigned> usedResults;
  for (unsigned r = 0; r < forOp.getNumResults(); ++r) {
    if (static_cast<int>(r) == stepIdxArgPos) continue;
    if (!forOp.getResult(r).use_empty()) usedResults.push_back(r);
  }
  if (usedResults.size() != 1) return false;
  unsigned stateIdx = usedResults[0];
  Value stateArg = forOp.getRegionIterArg(stateIdx);
  Value stateInit = forOp.getInitArgs()[stateIdx];
  auto stateTy = dyn_cast<RankedTensorType>(stateInit.getType());
  if (!stateTy || !stateTy.hasStaticShape() || !stateTy.getElementType().isBF16() ||
      (stateTy.getRank() != 2 &&
       !(stateTy.getRank() == 3 && stateTy.getDimSize(0) == 1))) {
    return false;
  }
  int64_t M = (stateTy.getRank() == 3) ? stateTy.getDimSize(1)
                                       : stateTy.getDimSize(0);
  int64_t rawInDim = stateTy.getDimSize(stateTy.getRank() - 1);
  if (M < 1 || M > 16) return false;

  auto stripViews = [&](Value v) -> Value {
    for (int h = 0; h < 16 && v; ++h) {
      Operation *d = v.getDefiningOp();
      if (!d) break;
      if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp,
              IREE::Flow::TensorReshapeOp, IREE::Flow::TensorBitCastOp>(d) ||
          (d->getName().getStringRef().starts_with(
               "iree_tensor_ext.compute_barrier.") &&
           d->getNumOperands() >= 1)) {
        v = d->getOperand(0);
      } else {
        break;
      }
    }
    return v;
  };
  auto isOutsideOrConst = [&](Value v) -> bool {
    v = stripViews(v);
    Operation *d = v.getDefiningOp();
    if (!d) {
      auto ba = dyn_cast<BlockArgument>(v);
      return ba && ba.getOwner() != body;
    }
    if (d->getBlock() != body) return true;
    return false;
  };
  auto getFlowSpec = [&](IREE::Flow::CallOp c) -> StringRef {
    auto fn = flowFuncMap.lookup(c.getCallee());
    if (!fn) return {};
    auto attr = fn->getAttrOfType<StringAttr>("laser_hal.kernel_spec");
    return attr ? attr.getValue() : StringRef{};
  };
  auto isPureViewOp = [](Operation *op) -> bool {
    return isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp,
               IREE::Flow::TensorReshapeOp, IREE::Flow::TensorBitCastOp>(op) ||
           op->getName().getStringRef().starts_with(
               "iree_tensor_ext.compute_barrier.");
  };

  // Partition body ops into: stepIdx-only ops (re-materializable per step) vs
  // state-path Flow::CallOps in execution order.
  Value stepIdxArg =
      stepIdxArgPos >= 0 ? forOp.getRegionIterArg(stepIdxArgPos) : Value{};
  DenseSet<Value> stepOnlyVals;
  if (stepIdxArg) stepOnlyVals.insert(stepIdxArg);
  SmallVector<Operation *> stepOnlyOps;
  SmallVector<IREE::Flow::CallOp> stateCalls;

  for (Operation &op : body->without_terminator()) {
    if (&op == stepIdxAffineOp) continue;
    if (op.getNumOperands() == 0 &&
        isa<arith::ConstantOp, IREE::Flow::TensorConstantOp,
            IREE::Flow::TensorSplatOp, tensor::EmptyOp,
            IREE::Util::GlobalLoadOp>(&op)) {
      if (auto gl = dyn_cast<IREE::Util::GlobalLoadOp>(&op)) {
        if (mutatedAtRuntimeGlobals.contains(gl.getGlobal())) return false;
      }
      for (Value r : op.getResults()) stepOnlyVals.insert(r);
      stepOnlyOps.push_back(&op);
      continue;
    }
    bool allStepOrOut =
        op.getNumOperands() > 0 &&
        llvm::all_of(op.getOperands(), [&](Value v) {
          return stepOnlyVals.contains(v) || isOutsideOrConst(v);
        });
    if (allStepOrOut) {
      for (Value r : op.getResults()) stepOnlyVals.insert(r);
      stepOnlyOps.push_back(&op);
      continue;
    }
    if (isPureViewOp(&op)) continue;
    auto callOp = dyn_cast<IREE::Flow::CallOp>(&op);
    if (!callOp) return false;
    stateCalls.push_back(callOp);
  }
  if (stateCalls.size() < 10) return false;

  // Helpers to validate linear GEMM ops along the state path.
  auto parseGemmCall = [&](IREE::Flow::CallOp c, int64_t expM, int64_t expK,
                           int64_t expN, StringRef &precTok, Value &outW,
                           Value &outSF, Value &outB, int64_t &outN,
                           std::string &sfTok, bool allowGluEpi = false) -> bool {
    StringRef sp = getFlowSpec(c);
    if (!sp.starts_with("laser_curated_w8a16_skinny_sm120|") &&
        !sp.starts_with("laser_mxfp8_epilogue_gemm_sm120|") &&
        !sp.starts_with("laser_curated_w4a16_skinny_sm120|") &&
        !sp.starts_with("laser_nvfp4_epilogue_gemm_sm120|") &&
        !sp.starts_with("xinfer_smallm_tma_gemm_sm120|") &&
        !sp.starts_with("laser_cutlass_sm120_uncovered_gemm|") &&
        !sp.starts_with("laser_curated_bf16_skinny_sm120|")) {
      return false;
    }
    bool validEpi = !sp.contains("epi=") ||
                    (allowGluEpi && (sp.contains("epi=swiglu") ||
                                     sp.contains("epi=geglu")));
    if (sp.contains(",N=0,") || !validEpi ||
        sp.contains("has_residual=1") || sp.contains("dtype_out=f32") ||
        sp.contains("quant_out=")) {
      return false;
    }
    int64_t gM = parseSpecIntVal(sp, "M=", -1);
    int64_t gN = parseSpecIntVal(sp, "N=", -1);
    int64_t gK = parseSpecIntVal(sp, "K=", -1);
    int64_t hasB = parseSpecIntVal(sp, "has_bias=", 0);
    if (gM != expM || (expK > 0 && gK != expK) || (expN > 0 && gN != expN)) {
      return false;
    }
    outN = gN;
    if (sp.contains("prec=bf16")) {
      precTok = "bf16";
      sfTok = "linear";
      if (c.getNumOperands() != (hasB ? 3u : 2u)) return false;
      outW = stripViews(c.getOperand(1));
      outSF = Value{};
      outB = hasB ? stripViews(c.getOperand(2)) : Value{};
      return true;
    }
    if (sp.contains("prec=mxfp8")) {
      if (!sp.contains("mxfp8_in=0")) return false;
      precTok = "mxfp8";
      sfTok = sp.contains("sf=linear") ? "linear" : "swizzled_128x4";
      if (c.getNumOperands() != (hasB ? 4u : 3u)) return false;
      outW = stripViews(c.getOperand(1));
      outSF = stripViews(c.getOperand(2));
      outB = hasB ? stripViews(c.getOperand(3)) : Value{};
      return true;
    }
    if (sp.contains("prec=nvfp4")) {
      if (!sp.contains("mxfp8_in=0")) return false;
      precTok = "nvfp4";
      sfTok = sp.contains("sf=linear") ? "linear" : "swizzled_128x4";
      if (c.getNumOperands() != (hasB ? 4u : 3u)) return false;
      outW = stripViews(c.getOperand(1));
      outSF = stripViews(c.getOperand(2));
      outB = hasB ? stripViews(c.getOperand(3)) : Value{};
      return true;
    }
    return false;
  };

  size_t curIdx = 0;
  int64_t inDim = rawInDim;
  Value curVal = stateArg;
  bool hasInputPad = false;
  if (curIdx < stateCalls.size()) {
    StringRef sp = getFlowSpec(stateCalls[curIdx]);
    if (sp.starts_with("laser_slice_insert_pad_sm120|op=pad,") &&
        stripViews(stateCalls[curIdx].getOperand(0)) == stateArg &&
        sp.contains("off=0x0,") && sp.contains("pad_val=0.000000") &&
        sp.contains("dtype_in=bf16")) {
      auto pt = cast<RankedTensorType>(stateCalls[curIdx].getResult(0).getType());
      if (pt.getRank() == 2 && pt.getDimSize(0) == M) {
        inDim = pt.getDimSize(1);
        curVal = stateCalls[curIdx].getResult(0);
        hasInputPad = true;
        curIdx++;
      }
    }
  }

  Value wIn, bIn;
  int64_t D = inDim;
  if (curIdx < stateCalls.size()) {
    StringRef sp = getFlowSpec(stateCalls[curIdx]);
    if ((sp.starts_with("xinfer_smallm_tma_gemm_sm120|") ||
         sp.starts_with("laser_cutlass_sm120_uncovered_gemm|") ||
         sp.starts_with("laser_curated_bf16_skinny_sm120|")) &&
        sp.contains("prec=bf16") &&
        stripViews(stateCalls[curIdx].getOperand(0)) == stripViews(curVal)) {
      StringRef pTok;
      Value sfUnused;
      int64_t candD = 0;
      std::string sfUnusedStr;
      if (parseGemmCall(stateCalls[curIdx], M, inDim, -1, pTok, wIn, sfUnused,
                        bIn, candD, sfUnusedStr)) {
        if (!isOutsideOrConst(wIn) || (bIn && !isOutsideOrConst(bIn))) {
          return false;
        }
        D = candD;
        curVal = stateCalls[curIdx].getResult(0);
        curIdx++;
      }
    }
  }
  bool stemMode = false;
  size_t stemEnd = 0;
  if (D < 128 || D > 2048 || (D % 64) != 0) {
    // Fallback: detect a state-dependent pre-layer stem ending at layer-0 norm.
    for (size_t probe = 1; probe + 8 <= stateCalls.size(); ++probe) {
      StringRef nsp = getFlowSpec(stateCalls[probe]);
      if (!nsp.starts_with("laser_fused_residual_rmsnorm_quant_sm120|") &&
          !nsp.starts_with("laser_curated_res_norm_quant_sm120|") &&
          !nsp.starts_with("laser_fused_norm_ada_quant_sm120|")) {
        continue;
      }
      if (!nsp.contains("precision=bf16") || !nsp.contains("quant_out=0") ||
          nsp.contains("has_bias=1") || nsp.contains("tile_config=1") ||
          nsp.contains("dtype_out=f32")) {
        continue;
      }
      if (parseSpecIntVal(nsp, "M=", -1) != M ||
          parseSpecIntVal(nsp, "has_residual=", 0) != 0 ||
          parseSpecIntVal(nsp, "has_ada_scale=", 0) != 0 ||
          parseSpecIntVal(nsp, "has_ada_shift=", 0) != 0) {
        continue;
      }
      int64_t candD = parseSpecIntVal(nsp, "K=", -1);
      if (candD < 128 || candD > 2048 || (candD % 64) != 0) continue;
      Value candIn = stateCalls[probe].getOperand(0);
      auto candTy = dyn_cast<RankedTensorType>(candIn.getType());
      if (!candTy || candTy.getRank() != 2 || candTy.getDimSize(0) != M ||
          candTy.getDimSize(1) != candD || !candTy.getElementType().isBF16() ||
          isOutsideOrConst(candIn) || stripViews(candIn) == stateArg) {
        continue;
      }
      stemMode = true;
      stemEnd = probe;
      curIdx = probe;
      hasInputPad = false;
      wIn = Value{};
      bIn = Value{};
      inDim = candD;
      D = candD;
      curVal = candIn;
      break;
    }
    if (!stemMode) return false;
  }

  struct LayerMatch {
    Value wQkv, sfQkv, bQkv;
    Value wO, sfO, bO;
    Value wGu, sfGu, bGu;
    Value wDown, sfDown, bDown;
    Value norm1W, norm2W;
    Value kPrefix, vPrefix;
    Value adaBuf1, adaBuf2;
    int64_t adaOff1 = 0, adaOff2 = 0;
  };
  SmallVector<LayerMatch> layers;
  StringRef loopPrec;
  std::string loopSfLayout;
  int64_t Hq = 0, Hkv = 0, Dh = 0, Hffn = 0, kvLen = 0, prefixLen = 0;
  int actKind = -1;
  bool hasNormW = true;
  bool hasAda = false;
  int adaAddOne = 1;
  double eps = 1e-6;
  double attnScale = 0.0;
  Value ropeCos, ropeSin;
  bool bQkvMask = false, bOMask = false, bGuMask = false, bDownMask = false;

  auto parseNormCall = [&](IREE::Flow::CallOp c, bool expectRes, Value inA,
                           Value inB, Value &outNormW, Value &outAdaBuf,
                           int64_t &outAdaOff, Value &outNormRes,
                           Value &outPassthroughRes) -> bool {
    StringRef sp = getFlowSpec(c);
    bool isAda = sp.starts_with("laser_fused_norm_ada_quant_sm120|");
    bool isRms = sp.starts_with("laser_fused_residual_rmsnorm_quant_sm120|") ||
                 sp.starts_with("laser_curated_res_norm_quant_sm120|");
    if (!isAda && !isRms) return false;
    if (!sp.contains("precision=bf16") || !sp.contains("quant_out=0") ||
        sp.contains("has_bias=1") || sp.contains("tile_config=1") ||
        sp.contains("dtype_out=f32")) {
      return false;
    }
    if (parseSpecIntVal(sp, "M=", -1) != M ||
        parseSpecIntVal(sp, "K=", -1) != D) {
      return false;
    }
    int64_t hasRes = parseSpecIntVal(sp, "has_residual=", 0);
    if ((hasRes != 0) != expectRes) return false;
    if (isAda) {
      if (parseSpecIntVal(sp, "has_res_gate=", 0) != 0 ||
          parseSpecIntVal(sp, "has_ada_shift=", 0) != 0 ||
          parseSpecIntVal(sp, "has_norm_w=", 1) != 1) {
        return false;
      }
      int64_t hAda = parseSpecIntVal(sp, "has_ada_scale=", 0);
      size_t expOps = (expectRes ? 3u : 2u) + (hAda ? 1u : 0u);
      if (c.getNumOperands() != expOps) return false;
      if (stripViews(c.getOperand(0)) != stripViews(inA)) return false;
      if (expectRes && stripViews(c.getOperand(1)) != stripViews(inB)) {
        return false;
      }
      outNormW = stripViews(c.getOperand(expectRes ? 2 : 1));
      if (hAda) {
        outAdaBuf = stripViews(c.getOperand(expectRes ? 3 : 2));
        outAdaOff = 0;
        if (sp.contains("offsets=")) {
          outAdaOff = parseSpecIntVal(sp, "offsets=", 0);
        }
        adaAddOne = parseSpecIntVal(sp, "ada_add_one=", 1);
      } else {
        outAdaBuf = Value{};
      }
    } else {
      size_t expOps = expectRes ? 3u : 2u;
      if (c.getNumOperands() != expOps) return false;
      if (stripViews(c.getOperand(0)) != stripViews(inA)) return false;
      if (expectRes && stripViews(c.getOperand(1)) != stripViews(inB)) {
        return false;
      }
      outNormW = stripViews(c.getOperand(expectRes ? 2 : 1));
      outAdaBuf = Value{};
    }
    if (!isOutsideOrConst(outNormW)) return false;
    outNormRes = c.getResult(0);
    outPassthroughRes =
        (c.getNumResults() >= 2) ? c.getResult(1) : outNormRes;
    return true;
  };

  // Match transformer layers while the next 8-9 calls match
  // (norm1 -> qkv -> rope -> attn -> o -> norm2 -> gu -> [glu] -> down).
  Value curRes;
  Value prevDownOrInit = curVal;
  while (curIdx + 8 <= stateCalls.size()) {
    // Check if curIdx is final_norm (followed by <= 3 calls) rather than layer.
    StringRef next1Sp = getFlowSpec(stateCalls[curIdx + 1]);
    if ((parseSpecIntVal(next1Sp, "N=", -1) == rawInDim &&
         stateCalls.size() - curIdx <= 4) ||
        stateCalls.size() - curIdx <= 3) {
      break;
    }

    LayerMatch L;
    Value n1Out, n1ResOut;
    bool n1ExpectRes = !layers.empty();
    Value n1InA = n1ExpectRes ? curRes : prevDownOrInit;
    Value n1InB = n1ExpectRes ? prevDownOrInit : Value{};
    if (!parseNormCall(stateCalls[curIdx], n1ExpectRes, n1InA, n1InB, L.norm1W,
                       L.adaBuf1, L.adaOff1, n1Out, n1ResOut)) {
      break;
    }
    if (layers.empty()) {
      hasAda = static_cast<bool>(L.adaBuf1);
    } else if (static_cast<bool>(L.adaBuf1) != hasAda) {
      return false;
    }
    Value layerResBase = n1ExpectRes ? n1ResOut : curVal;

    // QKV GEMM
    IREE::Flow::CallOp qkvCall = stateCalls[curIdx + 1];
    if (stripViews(qkvCall.getOperand(0)) != stripViews(n1Out)) break;
    StringRef qkvPrec;
    std::string qkvSf;
    int64_t qkvN = 0;
    if (!parseGemmCall(qkvCall, M, D, -1, qkvPrec, L.wQkv, L.sfQkv, L.bQkv,
                       qkvN, qkvSf)) {
      return false;
    }
    if (!isOutsideOrConst(L.wQkv) || (L.sfQkv && !isOutsideOrConst(L.sfQkv)) ||
        (L.bQkv && !isOutsideOrConst(L.bQkv))) {
      return false;
    }

    // RoPE split
    IREE::Flow::CallOp ropeCall = stateCalls[curIdx + 2];
    StringRef ropeSp = getFlowSpec(ropeCall);
    if (!ropeSp.starts_with("laser_fused_qkv_rope_split_sm120|") ||
        ropeCall.getNumOperands() != 3 || ropeCall.getNumResults() != 3 ||
        stripViews(ropeCall.getOperand(0)) != stripViews(qkvCall.getResult(0)) ||
        parseSpecIntVal(ropeSp, "seq_len=", -1) != M ||
        parseSpecIntVal(ropeSp, "has_qk_norm=", 0) != 0) {
      return false;
    }
    int64_t lHq = parseSpecIntVal(ropeSp, "q_heads=", -1);
    int64_t lHkv = parseSpecIntVal(ropeSp, "kv_heads=", -1);
    int64_t lDh = parseSpecIntVal(ropeSp, "head_dim=", -1);
    if (lHq <= 0 || lHkv <= 0 || (lHq % lHkv) != 0 ||
        (lDh != 64 && lDh != 128 && lDh != 256) ||
        (lHq + 2 * lHkv) * lDh != qkvN) {
      return false;
    }
    Value cosV = stripViews(ropeCall.getOperand(1));
    Value sinV = stripViews(ropeCall.getOperand(2));
    if (!isOutsideOrConst(cosV) || !isOutsideOrConst(sinV)) return false;
    auto valuesEquivalent = [&](auto &self, Value a, Value b, int depth = 0) -> bool {
      a = stripViews(a);
      b = stripViews(b);
      if (a == b) return true;
      if (depth > 4 || !a || !b || a.getType() != b.getType()) return false;
      Operation *da = a.getDefiningOp();
      Operation *db = b.getDefiningOp();
      if (!da || !db) return false;
      if (auto ca = dyn_cast<arith::ConstantOp>(da)) {
        if (auto cb = dyn_cast<arith::ConstantOp>(db)) {
          return ca.getValue() == cb.getValue();
        }
      }
      if (auto fa = dyn_cast<IREE::Flow::TensorConstantOp>(da)) {
        if (auto fb = dyn_cast<IREE::Flow::TensorConstantOp>(db)) {
          return fa.getValue() == fb.getValue();
        }
      }
      if (auto sa = dyn_cast<IREE::Flow::TensorSplatOp>(da)) {
        if (auto sb = dyn_cast<IREE::Flow::TensorSplatOp>(db)) {
          return self(self, sa.getValue(), sb.getValue(), depth + 1);
        }
      }
      if (auto ga = dyn_cast<IREE::Util::GlobalLoadOp>(da)) {
        if (auto gb = dyn_cast<IREE::Util::GlobalLoadOp>(db)) {
          return ga.getGlobal() == gb.getGlobal();
        }
      }
      if (auto calA = dyn_cast<IREE::Flow::CallOp>(da)) {
        if (auto calB = dyn_cast<IREE::Flow::CallOp>(db)) {
          if (cast<OpResult>(a).getResultNumber() !=
              cast<OpResult>(b).getResultNumber()) {
            return false;
          }
          if (getFlowSpec(calA) != getFlowSpec(calB) ||
              calA.getNumOperands() != calB.getNumOperands()) {
            return false;
          }
          for (unsigned i = 0; i < calA.getNumOperands(); ++i) {
            if (!self(self, calA.getOperand(i), calB.getOperand(i), depth + 1)) {
              return false;
            }
          }
          return true;
        }
      }
      return false;
    };
    if (layers.empty()) {
      Hq = lHq;
      Hkv = lHkv;
      Dh = lDh;
      ropeCos = cosV;
      ropeSin = sinV;
    } else if (lHq != Hq || lHkv != Hkv || lDh != Dh ||
               !valuesEquivalent(valuesEquivalent, cosV, ropeCos) ||
               !valuesEquivalent(valuesEquivalent, sinV, ropeSin)) {
      return false;
    }

    // Attention split-KV
    IREE::Flow::CallOp attnCall = stateCalls[curIdx + 3];
    StringRef attnSp = getFlowSpec(attnCall);
    if ((!attnSp.starts_with("laser_flash_attn_split_kv_sm120|") &&
         !attnSp.starts_with("laser_curated_splitkv_attn_sm120|")) ||
        parseSpecIntVal(attnSp, "q_tokens=", -1) != M ||
        parseSpecIntVal(attnSp, "q_heads=", -1) != Hq ||
        parseSpecIntVal(attnSp, "kv_heads=", -1) != Hkv ||
        parseSpecIntVal(attnSp, "head_dim=", -1) != Dh ||
        parseSpecIntVal(attnSp, "segments=", -1) != 2 ||
        attnCall.getNumOperands() != 5 ||
        stripViews(attnCall.getOperand(0)) != ropeCall.getResult(0) ||
        stripViews(attnCall.getOperand(3)) != ropeCall.getResult(1) ||
        stripViews(attnCall.getOperand(4)) != ropeCall.getResult(2)) {
      return false;
    }
    int64_t lKvLen = parseSpecIntVal(attnSp, "kv_tokens=", -1);
    int64_t lPref = parseSpecIntVal(attnSp, "kv_seq_offset=", -1);
    if (lKvLen <= M || lPref + M != lKvLen) return false;
    L.kPrefix = stripViews(attnCall.getOperand(1));
    L.vPrefix = stripViews(attnCall.getOperand(2));
    if (!isOutsideOrConst(L.kPrefix) || !isOutsideOrConst(L.vPrefix)) {
      return false;
    }
    if (layers.empty()) {
      kvLen = lKvLen;
      prefixLen = lPref;
      attnScale = 1.0 / std::sqrt(static_cast<double>(Dh));
    } else if (lKvLen != kvLen || lPref != prefixLen) {
      return false;
    }

    // O proj
    IREE::Flow::CallOp oCall = stateCalls[curIdx + 4];
    if (stripViews(oCall.getOperand(0)) != stripViews(attnCall.getResult(0))) {
      return false;
    }
    StringRef oPrec;
    std::string oSf;
    int64_t oN = 0;
    if (!parseGemmCall(oCall, M, Hq * Dh, D, oPrec, L.wO, L.sfO, L.bO, oN,
                       oSf) ||
        !isOutsideOrConst(L.wO) || (L.sfO && !isOutsideOrConst(L.sfO)) ||
        (L.bO && !isOutsideOrConst(L.bO))) {
      return false;
    }

    // Norm 2
    Value n2Out, n2ResOut;
    if (!parseNormCall(stateCalls[curIdx + 5], true, layerResBase,
                       oCall.getResult(0), L.norm2W, L.adaBuf2, L.adaOff2,
                       n2Out, n2ResOut)) {
      return false;
    }
    if (static_cast<bool>(L.adaBuf2) != hasAda) return false;

    // Gate+Up GEMM (+ optional inline SwiGLU/GeGLU epilogue)
    IREE::Flow::CallOp guCall = stateCalls[curIdx + 6];
    if (stripViews(guCall.getOperand(0)) != stripViews(n2Out)) return false;
    StringRef guPrec;
    std::string guSf;
    int64_t guN = 0;
    if (!parseGemmCall(guCall, M, D, -1, guPrec, L.wGu, L.sfGu, L.bGu, guN,
                       guSf, /*allowGluEpi=*/true) ||
        (guN % 128) != 0 || !isOutsideOrConst(L.wGu) ||
        (L.sfGu && !isOutsideOrConst(L.sfGu)) ||
        (L.bGu && !isOutsideOrConst(L.bGu))) {
      return false;
    }

    StringRef guSp = getFlowSpec(guCall);
    bool guFusedGlu = guSp.contains("epi=swiglu") || guSp.contains("epi=geglu");
    int64_t lHffn = 0;
    int lActKind = 0;
    Value downIn;
    size_t downIdx = 0;
    if (guFusedGlu) {
      lHffn = guN / 2;
      lActKind = guSp.contains("epi=geglu") ? 0 : 1;
      downIn = guCall.getResult(0);
      downIdx = curIdx + 7;
    } else {
      if (curIdx + 9 > stateCalls.size()) return false;
      IREE::Flow::CallOp gluCall = stateCalls[curIdx + 7];
      StringRef gluSp = getFlowSpec(gluCall);
      bool isGe = gluSp.starts_with("laser_fused_act_quant_sm120|") &&
                  (gluSp.contains("is_geglu=1") || gluSp.contains("act_kind=2"));
      bool isSwi = gluSp.starts_with("laser_fused_silu_mul_quant_sm120|") ||
                   (gluSp.starts_with("laser_fused_act_quant_sm120|") &&
                    gluSp.contains("act_kind=0"));
      if ((!isGe && !isSwi) || !gluSp.contains("quant_out=0") ||
          gluCall.getNumOperands() != 1 ||
          stripViews(gluCall.getOperand(0)) != stripViews(guCall.getResult(0))) {
        return false;
      }
      lHffn = parseSpecIntVal(gluSp, "N=", -1);
      if (lHffn <= 0 || 2 * lHffn != guN) return false;
      lActKind = isGe ? 0 : 1;
      downIn = gluCall.getResult(0);
      downIdx = curIdx + 8;
    }

    // Down GEMM
    IREE::Flow::CallOp downCall = stateCalls[downIdx];
    if (stripViews(downCall.getOperand(0)) != stripViews(downIn)) {
      return false;
    }
    StringRef dnPrec;
    std::string dnSf;
    int64_t dnN = 0;
    if (!parseGemmCall(downCall, M, lHffn, D, dnPrec, L.wDown, L.sfDown,
                       L.bDown, dnN, dnSf) ||
        !isOutsideOrConst(L.wDown) ||
        (L.sfDown && !isOutsideOrConst(L.sfDown)) ||
        (L.bDown && !isOutsideOrConst(L.bDown))) {
      return false;
    }

    if (qkvPrec != oPrec || qkvPrec != guPrec || qkvPrec != dnPrec ||
        qkvSf != oSf || qkvSf != guSf || qkvSf != dnSf) {
      return false;
    }
    if (layers.empty()) {
      loopPrec = qkvPrec;
      loopSfLayout = qkvSf;
      Hffn = lHffn;
      actKind = lActKind;
      bQkvMask = static_cast<bool>(L.bQkv);
      bOMask = static_cast<bool>(L.bO);
      bGuMask = static_cast<bool>(L.bGu);
      bDownMask = static_cast<bool>(L.bDown);
    } else if (qkvPrec != loopPrec || qkvSf != loopSfLayout ||
               lHffn != Hffn || lActKind != actKind ||
               static_cast<bool>(L.bQkv) != bQkvMask ||
               static_cast<bool>(L.bO) != bOMask ||
               static_cast<bool>(L.bGu) != bGuMask ||
               static_cast<bool>(L.bDown) != bDownMask) {
      return false;
    }

    layers.push_back(std::move(L));
    curRes = n2ResOut;
    prevDownOrInit = downCall.getResult(0);
    curIdx = downIdx + 1;
  }

  if (layers.size() < 2 || curIdx >= stateCalls.size()) return false;
  if (stemMode && hasAda) return false;

  // Match final norm -> optional w_out -> Euler axpby.
  Value finalNormW, finalAdaUnused, finalNormOut, finalResUnused;
  int64_t finalAdaOffUnused = 0;
  if (!parseNormCall(stateCalls[curIdx], true, curRes, prevDownOrInit,
                     finalNormW, finalAdaUnused, finalAdaOffUnused,
                     finalNormOut, finalResUnused) ||
      finalAdaUnused) {
    return false;
  }
  curIdx++;

  Value wOut, bOut;
  int64_t outDim = D;
  Value vPreEuler = finalNormOut;
  if (curIdx < stateCalls.size()) {
    StringRef sp = getFlowSpec(stateCalls[curIdx]);
    if ((sp.starts_with("xinfer_smallm_tma_gemm_sm120|") ||
         sp.starts_with("laser_cutlass_sm120_uncovered_gemm|") ||
         sp.starts_with("laser_curated_bf16_skinny_sm120|")) &&
        sp.contains("prec=bf16") &&
        stripViews(stateCalls[curIdx].getOperand(0)) ==
            stripViews(finalNormOut)) {
      StringRef pTok;
      Value sfUnused;
      std::string sfStr;
      if (!parseGemmCall(stateCalls[curIdx], M, D, -1, pTok, wOut, sfUnused,
                         bOut, outDim, sfStr) ||
          !isOutsideOrConst(wOut) || (bOut && !isOutsideOrConst(bOut))) {
        return false;
      }
      vPreEuler = stateCalls[curIdx].getResult(0);
      curIdx++;
    }
  }
  if (outDim != stateTy.getDimSize(stateTy.getRank() - 1)) return false;

  size_t coopEnd = curIdx;
  bool isEuler = false;
  float dtVal = 0.0f;
  Value finalYieldVal = vPreEuler;
  if (curIdx < stateCalls.size()) {
    IREE::Flow::CallOp eOp = stateCalls[curIdx];
    StringRef esp = getFlowSpec(eOp);
    if (!esp.starts_with("laser_elem_generic_sm120|op=axpby,") ||
        !esp.contains("bcast=0") || !esp.contains("dtype_in=bf16") ||
        !esp.contains("dtype_out=bf16") || eOp.getNumOperands() != 2) {
      return false;
    }
    auto parseSpecFloat = [&](StringRef key) -> double {
      size_t p = esp.find(key);
      if (p == StringRef::npos) return 0.0;
      StringRef tail = esp.drop_front(p + key.size());
      size_t cm = tail.find(',');
      std::string s =
          (cm == StringRef::npos ? tail : tail.take_front(cm)).str();
      return std::atof(s.c_str());
    };
    double alphaV = parseSpecFloat("alpha=");
    double betaV = parseSpecFloat("beta=");
    Value op0 = stripViews(eOp.getOperand(0));
    Value op1 = stripViews(eOp.getOperand(1));
    if (op0 == stripViews(vPreEuler) && op1 == stateArg &&
        std::fabs(betaV - 1.0) < 1e-5) {
      dtVal = static_cast<float>(alphaV);
      isEuler = true;
    } else if (op1 == stripViews(vPreEuler) && op0 == stateArg &&
               std::fabs(alphaV - 1.0) < 1e-5) {
      dtVal = static_cast<float>(betaV);
      isEuler = true;
    } else {
      return false;
    }
    finalYieldVal = eOp.getResult(0);
    curIdx++;
  }
  if (curIdx != stateCalls.size() ||
      stripViews(yieldOp.getOperand(stateIdx)) != stripViews(finalYieldVal)) {
    return false;
  }

  // Check cooperative residency upper bound (max 160 active CTAs on SM120 Laptop).
  int64_t splitsKv = (kvLen + 63) / 64;
  int64_t minGrid = M + 8 + 8 + 8 + 16 + (Hkv * splitsKv) + 4;
  if (minGrid > 160) return false;

  // Verify contiguous Ada scale layout before mutating IR so we never leave partial IR.
  SmallVector<SmallVector<Value>> stepAdaProjsOrder;
  int64_t nLayers = static_cast<int64_t>(layers.size());
  if (hasAda) {
    SmallVector<Value> uniqProjs;
    int64_t expectedOff = 0;
    for (int64_t l = 0; l < nLayers; ++l) {
      auto checkSlot = [&](Value buf, int64_t off) -> bool {
        if (!buf) return false;
        auto bt = dyn_cast<RankedTensorType>(buf.getType());
        if (!bt || bt.getNumElements() % D != 0) return false;
        if (uniqProjs.empty() || uniqProjs.back() != buf) {
          if (!uniqProjs.empty()) {
            auto prevTy = cast<RankedTensorType>(uniqProjs.back().getType());
            if (expectedOff != prevTy.getNumElements()) return false;
          }
          expectedOff = 0;
          uniqProjs.push_back(buf);
        }
        if (off != expectedOff) return false;
        expectedOff += D;
        return true;
      };
      if (!checkSlot(layers[l].adaBuf1, layers[l].adaOff1)) return false;
      if (!checkSlot(layers[l].adaBuf2, layers[l].adaOff2)) return false;
    }
    auto lastTy = cast<RankedTensorType>(uniqProjs.back().getType());
    if (expectedOff != lastTy.getNumElements()) return false;
    // Also verify all uniqProjs are produced inside stepOnlyVals (not state).
    for (Value p : uniqProjs) {
      if (!stepOnlyVals.contains(p)) return false;
    }
    stepAdaProjsOrder.push_back(std::move(uniqProjs));
  }

  // Lower cleanly before anchorOp (before forOp in full mode, or right
  // before layer-0 norm at stemEnd inside forOp in stemMode so coopOut
  // strictly dominates every downstream view and trailing axpby).
  Operation *anchorOp =
      stemMode ? stateCalls[stemEnd].getOperation() : forOp.getOperation();
  OpBuilder b(anchorOp);
  Location loc = forOp.getLoc();
  int32_t ch = 3; // HAL_CH_ACTION
  auto joinInts = [](ArrayRef<int64_t> vals) {
    std::string out;
    for (size_t i = 0; i < vals.size(); ++i) {
      if (i > 0) out += "x";
      out += std::to_string(vals[i]);
    }
    return out;
  };
  auto emitConcatTree = [&](SmallVectorImpl<Value> &items, int64_t axis) -> Value {
    if (items.size() == 1) return items[0];
    SmallVector<Value> cur(items.begin(), items.end());
    while (cur.size() > 1) {
      SmallVector<Value> next;
      for (size_t idx = 0; idx < cur.size(); idx += 6) {
        size_t end = std::min(cur.size(), idx + 6);
        if (end - idx == 1) {
          next.push_back(cur[idx]);
          continue;
        }
        auto t0 = cast<RankedTensorType>(cur[idx].getType());
        SmallVector<int64_t> outShape(t0.getShape().begin(), t0.getShape().end());
        SmallVector<int64_t> axLens;
        int64_t sumAx = 0;
        for (size_t k = idx; k < end; ++k) {
          auto tk = cast<RankedTensorType>(cur[k].getType());
          axLens.push_back(tk.getDimSize(axis));
          sumAx += tk.getDimSize(axis);
        }
        outShape[axis] = sumAx;
        auto outTy = RankedTensorType::get(outShape, t0.getElementType());
        std::string sp = "laser_slice_insert_pad_sm120|op=concat,nd=" +
                         std::to_string(t0.getRank()) + ",shape=" +
                         joinInts(outShape) + ",sub_shape=" +
                         joinInts(axLens) + ",axis=" + std::to_string(axis) +
                         ",dtype_in=bf16";
        SmallVector<Value> chunk(cur.begin() + idx, cur.begin() + end);
        next.push_back(emitFlowCmdCall(moduleOp, anchorOp, b, loc, sp, ch,
                                       enablePdl, chunk, TypeRange{outTy},
                                       cmdCounter)
                           .getResult(0));
      }
      cur = std::move(next);
    }
    return cur[0];
  };

  Value styleAttn, styleFfn;
  if (hasAda) {
    SmallVector<Value> stepScales;
    for (int64_t k = 0; k < numSteps; ++k) {
      IRMapping mp;
      if (stepIdxArg) {
        auto idxTy = cast<RankedTensorType>(stepIdxArg.getType());
        Value stepCst = IREE::Flow::TensorConstantOp::create(
            b, loc, idxTy,
            DenseIntElementsAttr::get(
                idxTy, {static_cast<int32_t>(lb + k * step)}));
        mp.map(stepIdxArg, stepCst);
      }
      for (Operation *so : stepOnlyOps) {
        b.clone(*so, mp);
      }
      SmallVector<Value> flatProjs;
      for (Value p : stepAdaProjsOrder[0]) {
        Value mv = mp.lookupOrDefault(p);
        auto mt = cast<RankedTensorType>(mv.getType());
        if (mt.getRank() != 2 || mt.getDimSize(0) != 1) {
          auto rTy = RankedTensorType::get({1, mt.getNumElements()},
                                           b.getBF16Type());
          mv = emitTier2ReshapeView(b, loc, mv, rTy);
        }
        flatProjs.push_back(mv);
      }
      stepScales.push_back(emitConcatTree(flatProjs, /*axis=*/1));
    }
    Value allSteps = emitConcatTree(stepScales, /*axis=*/0); // [numSteps, 2*L*D]
    int64_t SL = numSteps * nLayers;
    auto tySL2D = RankedTensorType::get({SL, 2, D}, b.getBF16Type());
    Value rSL2D = emitTier2ReshapeView(b, loc, allSteps, tySL2D);
    auto ty2SLD = RankedTensorType::get({2, SL, D}, b.getBF16Type());
    std::string trSp = "laser_transpose_nd_sm120|nd=3,shape=" +
                       joinInts({SL, 2, D}) +
                       ",perm=1x0x2,dtype_in=bf16,dtype_out=bf16";
    Value tr = emitFlowCmdCall(moduleOp, anchorOp, b, loc, trSp, ch, enablePdl,
                               ValueRange{rSL2D}, TypeRange{ty2SLD}, cmdCounter)
                   .getResult(0);
    auto ty2Flat = RankedTensorType::get({2, SL * D}, b.getBF16Type());
    Value trFlat = emitTier2ReshapeView(b, loc, tr, ty2Flat);
    auto tySlice = RankedTensorType::get({1, SL * D}, b.getBF16Type());
    auto tySLD = RankedTensorType::get({SL, D}, b.getBF16Type());
    auto sliceHalf = [&](int64_t rowIdx) -> Value {
      std::string sp = "laser_slice_insert_pad_sm120|op=extract,nd=2,shape=2x" +
                       std::to_string(SL * D) + ",sub_shape=1x" +
                       std::to_string(SL * D) + ",off=" +
                       std::to_string(rowIdx) + "x0,dtype_in=bf16";
      Value s = emitFlowCmdCall(moduleOp, anchorOp, b, loc, sp, ch, enablePdl,
                                ValueRange{trFlat}, TypeRange{tySlice}, cmdCounter)
                    .getResult(0);
      return emitTier2ReshapeView(b, loc, s, tySLD);
    };
    Value attnSc = sliceHalf(0);
    Value ffnSc = sliceHalf(1);
    Value zeroCst = arith::ConstantOp::create(
        b, loc, b.getBF16Type(), b.getFloatAttr(b.getBF16Type(), 0.0));
    Value oneCst = arith::ConstantOp::create(
        b, loc, b.getBF16Type(), b.getFloatAttr(b.getBF16Type(), 1.0));
    Value zeros =
        IREE::Flow::TensorSplatOp::create(b, loc, tySLD, zeroCst).getResult();
    Value ones =
        IREE::Flow::TensorSplatOp::create(b, loc, tySLD, oneCst).getResult();
    SmallVector<Value> aParts{attnSc, zeros, ones};
    SmallVector<Value> fParts{ffnSc, zeros, ones};
    styleAttn = emitConcatTree(aParts, /*axis=*/1);
    styleFfn = emitConcatTree(fParts, /*axis=*/1);
  }

  // Reshape noise_or_x to [M, inDim] (padding if needed).
  Value noiseX = stemMode ? curVal : stateInit;
  auto tyRawIn = RankedTensorType::get({M, rawInDim}, b.getBF16Type());
  if (!stemMode && noiseX.getType() != tyRawIn) {
    noiseX = emitTier2ReshapeView(b, loc, noiseX, tyRawIn);
  }
  if (!stemMode && hasInputPad && inDim != rawInDim) {
    auto tyPadIn = RankedTensorType::get({M, inDim}, b.getBF16Type());
    std::string padSp =
        "laser_slice_insert_pad_sm120|op=pad,nd=2,shape=" +
        joinInts({M, inDim}) + ",sub_shape=" + joinInts({M, rawInDim}) +
        ",off=0x0,pad_val=0.000000,dtype_in=bf16";
    noiseX = emitFlowCmdCall(moduleOp, anchorOp, b, loc, padSp, ch, enablePdl,
                             ValueRange{noiseX}, TypeRange{tyPadIn}, cmdCounter)
                 .getResult(0);
  }

  // Concat RoPE cos/sin -> [M, Dh] BF16 (loop-invariant -> emit before forOp).
  OpBuilder bLoopPre(forOp);
  Value ropeCat;
  if (ropeCos && ropeSin) {
    int64_t halfD = Dh / 2;
    auto tyHalf = RankedTensorType::get({M, halfD}, b.getBF16Type());
    Value c2d = ropeCos;
    if (c2d.getType() != tyHalf) {
      c2d = emitTier2ReshapeView(bLoopPre, loc, c2d, tyHalf);
    }
    Value s2d = ropeSin;
    if (s2d.getType() != tyHalf) {
      s2d = emitTier2ReshapeView(bLoopPre, loc, s2d, tyHalf);
    }
    SmallVector<Value> rParts{c2d, s2d};
    if (rParts.size() > 1) {
      auto t0 = cast<RankedTensorType>(rParts[0].getType());
      SmallVector<int64_t> outShape(t0.getShape().begin(), t0.getShape().end());
      outShape[1] = t0.getDimSize(1) + cast<RankedTensorType>(rParts[1].getType()).getDimSize(1);
      auto outTy = RankedTensorType::get(outShape, t0.getElementType());
      std::string sp = "laser_slice_insert_pad_sm120|op=concat,nd=2,shape=" +
                       joinInts(outShape) + ",sub_shape=" +
                       joinInts({t0.getDimSize(1), t0.getDimSize(1)}) +
                       ",axis=1,dtype_in=bf16";
      ropeCat = emitFlowCmdCall(moduleOp, forOp, bLoopPre, loc, sp, ch,
                                enablePdl, rParts, TypeRange{outTy}, cmdCounter)
                    .getResult(0);
    } else {
      ropeCat = rParts[0];
    }
  }

  SmallVector<Value> callIns;
  callIns.push_back(noiseX);
  int dims0 = wIn ? (bIn ? 2 : 1) : 0;
  int dims1 = wOut ? (bOut ? 2 : 1) : 0;
  int dims2 = ropeCat ? 1 : 0;
  if (wIn) callIns.push_back(wIn);
  if (bIn) callIns.push_back(bIn);
  if (wOut) callIns.push_back(wOut);
  if (bOut) callIns.push_back(bOut);
  if (hasNormW) callIns.push_back(finalNormW);
  if (ropeCat) callIns.push_back(ropeCat);
  if (hasAda) {
    callIns.push_back(styleAttn);
    callIns.push_back(styleFfn);
  }

  auto tyKvPref =
      RankedTensorType::get({prefixLen, Hkv * Dh}, b.getBF16Type());
  auto tyKvBuf = RankedTensorType::get({kvLen, Hkv * Dh}, b.getBF16Type());
  std::string kvPadSp = "laser_slice_insert_pad_sm120|op=pad,nd=2,shape=" +
                        joinInts({kvLen, Hkv * Dh}) + ",sub_shape=" +
                        joinInts({prefixLen, Hkv * Dh}) +
                        ",off=0x0,pad_val=0.000000,dtype_in=bf16";
  for (const LayerMatch &L : layers) {
    callIns.push_back(L.wQkv);
    if (L.sfQkv) callIns.push_back(L.sfQkv);
    if (L.bQkv) callIns.push_back(L.bQkv);
    callIns.push_back(L.wO);
    if (L.sfO) callIns.push_back(L.sfO);
    if (L.bO) callIns.push_back(L.bO);
    callIns.push_back(L.wGu);
    if (L.sfGu) callIns.push_back(L.sfGu);
    if (L.bGu) callIns.push_back(L.bGu);
    callIns.push_back(L.wDown);
    if (L.sfDown) callIns.push_back(L.sfDown);
    if (L.bDown) callIns.push_back(L.bDown);
    if (hasNormW) {
      callIns.push_back(L.norm1W);
      callIns.push_back(L.norm2W);
    }
    Value kP = L.kPrefix;
    if (kP.getType() != tyKvPref) {
      kP = emitTier2ReshapeView(bLoopPre, loc, kP, tyKvPref);
    }
    Value vP = L.vPrefix;
    if (vP.getType() != tyKvPref) {
      vP = emitTier2ReshapeView(bLoopPre, loc, vP, tyKvPref);
    }
    Value kBuf = emitFlowCmdCall(moduleOp, forOp, bLoopPre, loc, kvPadSp, ch, enablePdl,
                                 ValueRange{kP}, TypeRange{tyKvBuf}, cmdCounter)
                     .getResult(0);
    Value vBuf = emitFlowCmdCall(moduleOp, forOp, bLoopPre, loc, kvPadSp, ch, enablePdl,
                                 ValueRange{vP}, TypeRange{tyKvBuf}, cmdCounter)
                     .getResult(0);
    callIns.push_back(kBuf);
    callIns.push_back(vBuf);
  }

  int64_t coopSteps = stemMode ? 1 : numSteps;
  bool coopIsEuler = stemMode ? false : isEuler;
  float coopDt = stemMode ? 0.0f : dtVal;
  int biasMask = (bQkvMask ? 1 : 0) | (bOMask ? 2 : 0) | (bGuMask ? 4 : 0) |
                 (bDownMask ? 8 : 0);
  std::string coopSpec =
      "laser_coop_action_decoder_sm120|op_kind=flat,M=" + std::to_string(M) +
      ",num_steps=" + std::to_string(coopSteps) +
      ",num_layers=" + std::to_string(nLayers) +
      ",hidden_dim=" + std::to_string(D) + ",N=" + std::to_string(Hffn) +
      ",K=" + std::to_string(inDim) + ",out_c=" + std::to_string(outDim) +
      ",q_heads=" + std::to_string(Hq) + ",kv_heads=" + std::to_string(Hkv) +
      ",head_dim=" + std::to_string(Dh) + ",kv_tokens=" + std::to_string(kvLen) +
      ",kv_seq_offset=" + std::to_string(prefixLen) +
      ",act_kind=" + std::to_string(actKind) + ",prec=" + loopPrec.str() +
      ",mxfp8_in=0,sf=" + loopSfLayout +
      ",ada_add_one=" + std::to_string(adaAddOne) +
      ",ada_broadcast=1,bcast=0,tile_config=" + std::to_string(coopIsEuler ? 1 : 0) +
      ",dt=" + encodeF32(coopDt) + ",scale=" + encodeF32(attnScale) +
      ",eps=" + encodeF32(eps) + ",segments=1,shape=" +
      std::to_string(dims0) + "x" + std::to_string(dims1) + "x" +
      std::to_string(dims2) + "x0,has_norm_w=" + std::to_string(hasNormW ? 1 : 0) +
      ",has_ada_scale=" + std::to_string(hasAda ? 1 : 0) +
      ",has_ada_shift=" + std::to_string(hasAda ? 1 : 0) +
      ",has_res_gate=0,has_bias=" + std::to_string(biasMask);
  auto out2DTy = RankedTensorType::get({M, outDim}, b.getBF16Type());
  Value coopOut =
      emitFlowCmdCall(moduleOp, anchorOp, b, loc, coopSpec, ch, enablePdl,
                      callIns, TypeRange{out2DTy}, cmdCounter)
          .getResult(0);
  if (stemMode) {
    Value repOut = coopOut;
    auto preTy = cast<RankedTensorType>(vPreEuler.getType());
    if (repOut.getType() != preTy) {
      repOut = emitTier2ReshapeView(b, loc, repOut, preTy);
    }
    vPreEuler.replaceAllUsesWith(repOut);
    DenseSet<Operation *> deadCalls;
    for (size_t idx = stemEnd; idx < coopEnd; ++idx) {
      deadCalls.insert(stateCalls[idx].getOperation());
    }
    // Prune dead calls and intermediate view ops in reverse dataflow order so
    // views consuming a layer call are erased before their producer call.
    SmallVector<Operation *> revOps;
    for (Operation &op : llvm::reverse(body->without_terminator())) {
      revOps.push_back(&op);
    }
    bool changed = true;
    while (changed) {
      changed = false;
      for (Operation *&op : revOps) {
        if (!op || op == stepIdxAffineOp) continue;
        if ((deadCalls.contains(op) || isPureViewOp(op)) && op->use_empty()) {
          op->erase();
          op = nullptr;
          changed = true;
        }
      }
    }
  } else {
    Value repOut = coopOut;
    if (repOut.getType() != stateTy) {
      repOut = emitTier2ReshapeView(b, loc, repOut, stateTy);
    }
    forOp.getResult(stateIdx).replaceAllUsesWith(repOut);
    forOp.erase();
  }
  return true;
}

static int64_t lowerCoopActionDecoders(mlir::ModuleOp moduleOp, bool enablePdl,
                                       int64_t &cmdCounter) {
  llvm::StringSet<> mutatedAtRuntimeGlobals;
  moduleOp.walk([&](IREE::Util::GlobalStoreOp st) {
    if (!st->getParentOfType<IREE::Util::InitializerOp>()) {
      mutatedAtRuntimeGlobals.insert(st.getGlobal());
    }
  });
  llvm::StringMap<IREE::Flow::FuncOp> flowFuncMap;
  for (auto fn : moduleOp.getOps<IREE::Flow::FuncOp>()) {
    flowFuncMap[fn.getSymName()] = fn;
  }
  SmallVector<scf::ForOp> loops;
  moduleOp.walk([&](scf::ForOp f) {
    if (!isConstevalOnlyOp(f) && !isInitOrConstevalOp(f)) {
      loops.push_back(f);
    }
  });
  int64_t lowered = 0;
  for (scf::ForOp f : loops) {
    if (tryLowerSingleForOpToCoopActionDecoder(moduleOp, f, enablePdl,
                                               cmdCounter, flowFuncMap,
                                               mutatedAtRuntimeGlobals)) {
      lowered++;
    }
  }
  OpBuilder db(moduleOp.getContext());
  moduleOp->setAttr("laser.coop_action_lowered", db.getI64IntegerAttr(lowered));
  if (lowered > 0) {
    llvm::DenseSet<StringRef> liveCallees;
    moduleOp.walk([&](IREE::Flow::CallOp c) {
      liveCallees.insert(c.getCallee());
    });
    SmallVector<IREE::Flow::FuncOp> deadFuncs;
    for (auto fn : moduleOp.getOps<IREE::Flow::FuncOp>()) {
      if (fn.getSymName().starts_with("__laser_hal_cmd_") &&
          !liveCallees.contains(fn.getSymName())) {
        deadFuncs.push_back(fn);
      }
    }
    for (auto fn : deadFuncs) fn.erase();
  }
  return lowered;
}

static int64_t lowerActionLoopsToActionLoopKernel(mlir::ModuleOp moduleOp,
                                                  bool enablePdl,
                                                  int64_t &cmdCounter) {
  llvm::StringSet<> mutatedAtRuntimeGlobals;
  moduleOp.walk([&](IREE::Util::GlobalStoreOp st) {
    if (!st->getParentOfType<IREE::Util::InitializerOp>()) {
      mutatedAtRuntimeGlobals.insert(st.getGlobal());
    }
  });
  llvm::StringMap<IREE::Flow::FuncOp> flowFuncMap;
  for (auto fn : moduleOp.getOps<IREE::Flow::FuncOp>()) {
    flowFuncMap[fn.getSymName()] = fn;
  }

  SmallVector<scf::ForOp> loops;
  moduleOp.walk([&](scf::ForOp f) {
    if (!isConstevalOnlyOp(f) && !isInitOrConstevalOp(f)) {
      loops.push_back(f);
    }
  });

  int64_t slabCounter = 0;
  int64_t lowered = 0;
  for (scf::ForOp f : loops) {
    std::string why;
    if (tryLowerSingleForOpToActionLoop(moduleOp, f, enablePdl, cmdCounter,
                                        slabCounter, flowFuncMap,
                                        mutatedAtRuntimeGlobals, why)) {
      lowered++;
    }
  }
  OpBuilder db(moduleOp.getContext());
  moduleOp->setAttr("laser.action_loops_lowered", db.getI64IntegerAttr(lowered));

  if (lowered > 0) {
    llvm::DenseSet<StringRef> liveCallees;
    moduleOp.walk([&](IREE::Flow::CallOp c) {
      liveCallees.insert(c.getCallee());
    });
    SmallVector<IREE::Flow::FuncOp> deadFuncs;
    for (auto fn : moduleOp.getOps<IREE::Flow::FuncOp>()) {
      if (fn.getSymName().starts_with("__laser_hal_cmd_") &&
          !liveCallees.contains(fn.getSymName())) {
        deadFuncs.push_back(fn);
      }
    }
    for (auto fn : deadFuncs) fn.erase();
  }
  return lowered;
}

static void computePostLoweringFormalMetrics(mlir::ModuleOp moduleOp,
                                            bool enablePdl,
                                            const GpuModel &gpu,
                                            bool forbidPtx,
                                            bool &outPtxFailed) {
  outPtxFailed = false;
  OpBuilder builder(moduleOp.getContext());
  llvm::StringMap<std::string> specBySym;
  for (auto fn : moduleOp.getOps<IREE::Flow::FuncOp>()) {
    if (auto s = fn->getAttrOfType<StringAttr>("laser_hal.kernel_spec")) {
      specBySym[fn.getSymName()] = s.getValue().str();
    }
  }

  // Fusion may replace every early candidate with a different ABI. Derive
  // provenance from live commands (including initializer packs) in the final
  // IR, keeping the search table only for modules with no lowered calls.
  llvm::StringSet<> liveKernels;
  moduleOp.walk([&](IREE::Flow::CallOp call) {
    auto it = specBySym.find(call.getCallee());
    if (it != specBySym.end()) liveKernels.insert(StringRef(it->second).split('|').first);
  });
  if (!liveKernels.empty()) {
    SmallVector<Attribute> live;
    KernelProvenanceRegistry registry;
    for (const auto &entry : registry.entries()) {
      if (!liveKernels.erase(entry.kernel_id)) continue;
      CandidateResult candidate;
      candidate.provenance = entry;
      live.push_back(candidate.toProvenanceAttr(moduleOp.getContext()));
    }
    for (const auto &unregistered : liveKernels) {
      moduleOp.emitError("missing provenance for emitted kernel ") << unregistered.getKey();
      outPtxFailed = true;
    }
    moduleOp->setAttr("laser.kernel_provenance_table", builder.getArrayAttr(live));
  }

  int64_t totalDispatches = 0;
  int64_t unfusedOps = 0;
  int64_t unhoistedOps = 0;
  int64_t redViewCopies = 0;
  int64_t ptxSurvivors = 0;
  std::string compViolations;
  std::string ptxList;

  moduleOp.walk([&](IREE::Flow::CallOp call) {
    if (isInitOrConstevalOp(call)) return;
    StringRef callee = call.getCallee();
    if (!callee.starts_with("__laser_hal_cmd_")) return;
    if (!call->getParentOfType<IREE::Util::InitializerOp>()) {
      totalDispatches++;
    }

    StringRef spec = "";
    auto it = specBySym.find(callee);
    if (it != specBySym.end()) spec = it->second;

    if (spec.contains("laser_slice_insert_pad_sm120|op=extract") ||
        spec.contains("laser_slice_insert_pad_sm120|op=insert")) {
      size_t pShape = spec.find("shape=");
      size_t pSub = spec.find("sub_shape=");
      size_t pOff = spec.find("off=");
      if (pShape != StringRef::npos && pSub != StringRef::npos &&
          pOff != StringRef::npos) {
        auto tok = [&](size_t pos) {
          size_t eq = spec.find('=', pos);
          size_t cm = spec.find(',', eq);
          return spec.slice(eq + 1, cm == StringRef::npos ? spec.size() : cm);
        };
        StringRef sh = tok(pShape), sb = tok(pSub), off = tok(pOff);
        bool allZero = true;
        for (char c : off) {
          if (c != '0' && c != 'x') { allZero = false; break; }
        }
        if (allZero && sh == sb) {
          redViewCopies++;
        }
      }
    }

    if (spec.contains("has_bias=0") || !spec.contains("has_bias=1")) {
      if ((spec.contains("epilogue_gemm_sm120") ||
           spec.contains("uncovered_gemm") ||
           spec.contains("tma_gemm_sm120") ||
           spec.contains("skinny_sm120")) &&
          !spec.contains("N=0") && call.getNumResults() >= 1 &&
          call.getResult(0).hasOneUse()) {
        Operation *u = *call.getResult(0).getUsers().begin();
        if (auto uc = dyn_cast<IREE::Flow::CallOp>(u)) {
          auto uit = specBySym.find(uc.getCallee());
          if (uit != specBySym.end()) {
            StringRef us = uit->second;
            if (us.contains("laser_elem_generic_sm120|op=add") &&
                us.contains("bcast=1") && !spec.contains("has_bias=1")) {
              unfusedOps++;
              if (compViolations.size() < 256) compViolations += "gemm+bias;";
            } else if ((us.contains("laser_mxfp8_epilogue_gemm_sm120|") ||
                        us.contains("laser_nvfp4_epilogue_gemm_sm120|")) &&
                       us.contains(",N=0,") && spec.contains("M=")) {
              // check M <= 64
              size_t mp = us.find("M=");
              int64_t mVal = 0;
              if (mp != StringRef::npos) {
                us.drop_front(mp + 2).getAsInteger(10, mVal);
              }
              if (mVal > 0 && mVal <= 64 && us.contains("N=0")) {
                // Only flag if every consumer GEMM is skinny M<=64 with epi=none
                bool allSkinny = true;
                for (Operation *qu : uc.getResult(0).getUsers()) {
                  auto qgc = dyn_cast<IREE::Flow::CallOp>(qu);
                  auto qit = qgc ? specBySym.find(qgc.getCallee()) : specBySym.end();
                  if (!qgc || qit == specBySym.end() ||
                      StringRef(qit->second).contains("epi=")) {
                    allSkinny = false;
                  }
                }
                if (allSkinny && !uc.getResult(0).use_empty()) {
                  unfusedOps++;
                  if (compViolations.size() < 256) compViolations += "quant_skinny;";
                }
              }
            }
          }
        }
      }
    }
  });

  moduleOp.walk([&](Operation *op) {
    if (isConstevalOnlyOp(op)) return;
    if (!isInitOrConstevalOp(op)) {
      if (auto l = op->getParentOfType<LoopLikeOpInterface>()) {
        if (isa<IREE::Flow::CallOp, linalg::LinalgOp>(op) &&
            op->getNumOperands() > 0 &&
            llvm::all_of(op->getOperands(), [&](Value v) {
              return l.isDefinedOutsideOfLoop(v);
            })) {
          unhoistedOps++;
        }
      }
    }
    if (isa<linalg::LinalgOp, IREE::LinalgExt::AttentionOp, tensor::PadOp,
            tensor::ConcatOp, tensor::ExtractSliceOp, tensor::InsertSliceOp>(
            op)) {
      if (auto empty = dyn_cast<tensor::EmptyOp>(op)) {
        (void)empty;
        return;
      }
      ptxSurvivors++;
      if (ptxList.size() < 512) {
        if (!ptxList.empty()) ptxList += "; ";
        ptxList += op->getName().getStringRef().str();
        if (op->getNumResults() > 0) {
          if (auto rt = dyn_cast<RankedTensorType>(op->getResult(0).getType())) {
            ptxList += "[" + tier2JoinInts(rt.getShape()) + "]";
          }
        }
      }
    }
  });

  double slopeUs = enablePdl ? gpu.tau_pdl_us : gpu.tau_node_us;
  double estOverheadMs = static_cast<double>(totalDispatches) * slopeUs / 1000.0;

  moduleOp->setAttr("laser.total_dispatches",
                    builder.getI64IntegerAttr(totalDispatches));
  moduleOp->setAttr("laser.estimated_dispatch_overhead_ms",
                    builder.getF64FloatAttr(estOverheadMs));
  moduleOp->setAttr("laser.unfused_beneficial_ops",
                    builder.getI64IntegerAttr(unfusedOps));
  moduleOp->setAttr("laser.unhoisted_invariant_ops",
                    builder.getI64IntegerAttr(unhoistedOps));
  moduleOp->setAttr("laser.redundant_view_copy_dispatches",
                    builder.getI64IntegerAttr(redViewCopies));
  moduleOp->setAttr("laser.iree_llvmgpu_ptx_dispatches",
                    builder.getI64IntegerAttr(ptxSurvivors));
  if (!compViolations.empty()) {
    moduleOp->setAttr("laser.completeness_violations",
                      builder.getStringAttr(compViolations));
  }

  if (forbidPtx && ptxSurvivors > 0) {
    moduleOp.emitError()
        << "forbid-llvmgpu-ptx violation in LowerLaserHalPass: " << ptxSurvivors
        << " unlowered compute op(s) would compile to IREE LLVMGPU PTX: ["
        << ptxList << "]";
    outPtxFailed = true;
  }
}

struct LowerLaserHalPass
    : public impl::LowerLaserHalPassBase<LowerLaserHalPass> {
  using LowerLaserHalPassBase::LowerLaserHalPassBase;

  void runOnOperation() override {
    mlir::ModuleOp moduleOp = getOperation();
    OpBuilder builder(&getContext());
    if (moduleOp->hasAttr("iree.consteval")) {
      moduleOp->setAttr("laser.hal_path_a_count",
                        builder.getI64IntegerAttr(0));
      moduleOp->setAttr("laser.hal_path_b_count",
                        builder.getI64IntegerAttr(0));
      moduleOp->setAttr("laser.hal_flow_calls",
                        builder.getI64IntegerAttr(0));
      moduleOp->setAttr("laser.total_dispatches",
                        builder.getI64IntegerAttr(0));
      moduleOp->setAttr("laser.unfused_beneficial_ops",
                        builder.getI64IntegerAttr(0));
      moduleOp->setAttr("laser.unhoisted_invariant_ops",
                        builder.getI64IntegerAttr(0));
      moduleOp->setAttr("laser.redundant_view_copy_dispatches",
                        builder.getI64IntegerAttr(0));
      moduleOp->setAttr("laser.iree_llvmgpu_ptx_dispatches",
                        builder.getI64IntegerAttr(0));
      moduleOp->setAttr("laser.verifier_passed", builder.getBoolAttr(true));
      return;
    }
    GpuModel gpu = GpuModel::fromSpecStringOrPath(gpuSpec);
    moduleOp->setAttr("laser.gpu_sm_count",
                      builder.getI32IntegerAttr(gpu.sm_count));

    // Capture predicted_slices before unwrapping regions, then emit full
    // ExecutionPlan JSON after Tier-1 + Tier-2 lowering & completeness checks.
    llvm::json::Array preCapturedSlices = capturePredictedSlices(moduleOp);

    // 2. ABI Split & End-to-End Dispatch Lowering:
    int64_t pathACount = 0;
    int64_t pathBCount = 0;
    int64_t cmdCounter = 0;

    if (!unwrapRegions) {
      moduleOp.walk([&](HAL::CustomDispatchOp dispatchOp) {
        if (dispatchOp.getExecMode() == ExecModeKind::device_only) {
          dispatchOp->setAttr("laser.hal_abi_path",
                              builder.getStringAttr("hal_executable_source"));
          pathACount++;
        } else {
          dispatchOp->setAttr("laser.hal_abi_path",
                              builder.getStringAttr("vm_import_laser_hal"));
          pathBCount++;
        }
      });
      moduleOp->setAttr("laser.hal_path_a_count",
                        builder.getI64IntegerAttr(pathACount));
      moduleOp->setAttr("laser.hal_path_b_count",
                        builder.getI64IntegerAttr(pathBCount));
      emitExecutionPlanJson(moduleOp, planOutPath, quantTier, enablePdl,
                            batchSize, gpu, std::move(preCapturedSlices));
      return;
    }

    // 2a. Lower lifted HAL::CustomDispatchOp (e.g. GatedDeltaNet linear
    //     recurrences) directly to flow.call @__laser_hal_cmd_*.
    SmallVector<HAL::CustomDispatchOp> customDispatches;
    moduleOp.walk([&](HAL::CustomDispatchOp op) {
      if (!op->getParentOfType<IREE::Util::InitializerOp>()) {
        customDispatches.push_back(op);
      }
    });
    for (HAL::CustomDispatchOp dispatchOp : customDispatches) {
      if (dispatchOp.getKernelId() == "laser_gated_deltanet_rec_sm120" &&
          dispatchOp.getInputs().size() == 5 &&
          dispatchOp.getNumResults() == 1) {
        int64_t b = 1, seqLen = 1, hK = 1, hV = 1, dK = 64, dV = 64;
        if (auto a = dispatchOp->getAttrOfType<IntegerAttr>("laser.gdn_batch"))
          b = a.getInt();
        if (auto a =
                dispatchOp->getAttrOfType<IntegerAttr>("laser.gdn_seq_len"))
          seqLen = a.getInt();
        if (auto a = dispatchOp->getAttrOfType<IntegerAttr>("laser.gdn_h_k"))
          hK = a.getInt();
        if (auto a = dispatchOp->getAttrOfType<IntegerAttr>("laser.gdn_h_v"))
          hV = a.getInt();
        if (auto a = dispatchOp->getAttrOfType<IntegerAttr>("laser.gdn_d_k"))
          dK = a.getInt();
        if (auto a = dispatchOp->getAttrOfType<IntegerAttr>("laser.gdn_d_v"))
          dV = a.getInt();

        bool useQkL2Norm = true;
        bool useG = true;
        bool useBetaSigmoid = false;
        if (auto a = dispatchOp->getAttrOfType<BoolAttr>("laser.gdn_use_qk_l2norm"))
          useQkL2Norm = a.getValue();
        if (auto a = dispatchOp->getAttrOfType<BoolAttr>("laser.gdn_use_g"))
          useG = a.getValue();
        if (auto a = dispatchOp->getAttrOfType<BoolAttr>("laser.gdn_use_beta_sigmoid"))
          useBetaSigmoid = a.getValue();

        std::string gdnKernel = (seqLen > 1 && dK == 128 && dV == 128)
                                    ? "laser_curated_gdn_chunk32_sm120"
                                    : "laser_gated_deltanet_rec_sm120";
        std::string spec = gdnKernel + "|batch=" +
                           std::to_string(b) + ",seq_len=" +
                           std::to_string(seqLen) + ",h_k=" +
                           std::to_string(hK) + ",h_v=" + std::to_string(hV) +
                           ",d_k=" + std::to_string(dK) + ",d_v=" +
                           std::to_string(dV) + ",is_bf16=1,use_qk_l2norm=" +
                           (useQkL2Norm ? "1" : "0") +
                           ",use_g=" + (useG ? "1" : "0") +
                           ",use_beta_sigmoid=" + (useBetaSigmoid ? "1" : "0") +
                           ",store_final_state=0";
        int32_t ch = laneToChannelId(dispatchOp.getLane());
        builder.setInsertionPoint(dispatchOp);
        auto callOp = emitFlowCmdCall(
            moduleOp, dispatchOp, builder, dispatchOp.getLoc(), spec, ch,
            enablePdl, dispatchOp.getInputs(), dispatchOp.getResultTypes(),
            cmdCounter);
        dispatchOp.replaceAllUsesWith(callOp.getResults());
        dispatchOp.erase();
        pathBCount++;
      } else {
        pathACount++;
      }
    }

    // 2b. Unwrap MegaKernelRegionOp into inner StageRegionOps (runtime funcs only).
    SmallVector<Sched::MegaKernelRegionOp> megas;
    moduleOp.walk([&](Sched::MegaKernelRegionOp op) {
      if (!op->getParentOfType<IREE::Util::InitializerOp>()) {
        megas.push_back(op);
      }
    });
    for (auto mega : megas) {
      auto yieldOp =
          cast<Sched::YieldOp>(mega.getBody().front().getTerminator());
      unwrapRegionToParent(mega, mega.getBody(), yieldOp.getOperands(),
                           yieldOp);
    }

    // 2c. Collect candidate GEMMs/Attentions from StageRegionOps & standalone
    //     runtime ops (skipping `util.initializer`s so startup hoisting stays
    //     pure `flow.dispatch` without breaking Stream parameter ordering),
    //     unwrap ALL StageRegionOps first, then run sibling concat + fused ops.
    int64_t mxfp8MinMThreshold = mxfp8MinM;
    WeightHoister weightHoister{moduleOp, cmdCounter, 0, {}, nullptr, BlackwellCostModel(gpu)};
    QuantizedActivationCache actCache;

    SmallVector<std::tuple<Operation *, std::string, int32_t>> allPendingGemms;
    SmallVector<std::pair<IREE::LinalgExt::AttentionOp, int32_t>> allPendingAttns;
    DenseSet<Operation *> seenGemms, seenAttns;
    SmallVector<Sched::StageRegionOp> stages;
    moduleOp.walk([&](Sched::StageRegionOp op) {
      if (!op->getParentOfType<IREE::Util::InitializerOp>()) {
        stages.push_back(op);
      }
    });
    for (auto stage : stages) {
      auto candAttr = stage.getSelectedKernelCandidate();
      auto laneAttr = stage.getLaneAttr();
      bool foundPrimary = false;
      for (Operation &inner : stage.getBody().front()) {
        if (isa<linalg::MatmulOp, linalg::BatchMatmulOp>(&inner) ||
            isBatchedContractionGeneric(&inner) ||
            isa<IREE::LinalgExt::AttentionOp>(&inner)) {
          if (candAttr && !inner.hasAttr("laser.selected_candidate")) {
            inner.setAttr("laser.selected_candidate", *candAttr);
          }
          if (laneAttr && !inner.hasAttr("laser.lane")) {
            inner.setAttr("laser.lane", laneAttr);
          }
          foundPrimary = true;
        }
      }
      if (!foundPrimary) {
        pathACount++;
      }

      auto yieldOp =
          cast<Sched::YieldOp>(stage.getBody().front().getTerminator());
      unwrapRegionToParent(stage, stage.getBody(), yieldOp.getOperands(),
                           yieldOp);
    }

    (void)padUnalignedPackedGluMlp(moduleOp, weightHoister);

    moduleOp.walk([&](Operation *op) {
      if (op->getParentOfType<Sched::StageRegionOp>() ||
          op->getParentOfType<IREE::Util::InitializerOp>()) {
        return;
      }
      auto cand = op->getAttrOfType<HAL::KernelCandidateAttr>(
          "laser.selected_candidate");
      std::string kId = cand ? cand.getKernelId().str()
                             : "laser_cutlass_sm120_uncovered_gemm";
      int32_t ch = 2;
      if (auto l = op->getAttrOfType<Sched::LaneKindAttr>("laser.lane")) {
        ch = laneToChannelId(l.getValue());
      }
      if (isa<linalg::MatmulOp, linalg::BatchMatmulOp>(op) ||
          isBatchedContractionGeneric(op)) {
        if (seenGemms.insert(op).second) {
          allPendingGemms.push_back({op, kId, ch});
        }
      } else if (auto attn = dyn_cast<IREE::LinalgExt::AttentionOp>(op)) {
        if (seenAttns.insert(attn.getOperation()).second) {
          allPendingAttns.push_back({attn, ch});
        }
      }
    });

    // Horizontal sibling concat: Gate+Up -> SwiGLU, QKV concat.
    fuseSiblingGateUpAndQkvGemms(moduleOp, allPendingGemms, quantTier,
                                 enablePdl, mxfp8MinMThreshold,
                                 weightHoister, actCache, cmdCounter,
                                 pathBCount);

    for (auto &[mmOp, kId, ch] : allPendingGemms) {
      if (!mmOp || mmOp->use_empty()) continue;
      if (tryLowerGemmOpToFlowCall(moduleOp, mmOp, kId, quantTier, ch,
                                   enablePdl, mxfp8MinMThreshold,
                                   weightHoister, actCache, cmdCounter)) {
        pathBCount++;
      } else {
        pathACount++;
      }
    }

    // Fuse QKV transpose + RoPE + split BEFORE attention lowering so attention
    // sees direct BHSD inputs without intermediate transposes.
    pathBCount += lowerQkvRopeSplitOps(moduleOp, enablePdl, cmdCounter);

    for (auto &[attn, ch] : allPendingAttns) {
      if (!attn || attn->use_empty()) continue;
      if (tryLowerAttentionOpToFlowCall(moduleOp, attn, ch, enablePdl,
                                        cmdCounter)) {
        pathBCount++;
      } else {
        pathACount++;
      }
    }

    // Fuse RMSNorm/LayerNorm (+ Residual), remaining SiLU*up, and GELU ops.
    pathBCount += lowerRmsAndLayerNormOps(moduleOp, enablePdl, cmdCounter);
    pathBCount +=
        lowerRemainingSiluMulAndGeluOps(moduleOp, enablePdl, cmdCounter);

    // Upgrade BF16 fused norm/activation ops directly to quant_out=1 when their
    // sole consumer is a qACall.
    (void)fuseQuantIntoProducers(moduleOp, enablePdl, cmdCounter);
    pathBCount += fuseAdaLnSwiGluBlocks(moduleOp, enablePdl, cmdCounter);

    // Prune dead pre-lowering norm/residual arithmetic so single-use GEMM
    // -> Expand/Collapse -> Norm chains are visible to fuseSkinnyGemmEpilogues.
    pruneDeadInitializersAndMaterializeParams(moduleOp, /*mergeInitializers=*/false);
    pathBCount += fuseQkvRopeIntoCuratedSplitKvAttn(moduleOp, enablePdl, cmdCounter);
    pathBCount += fuseSkinnyGemmEpilogues(moduleOp, enablePdl, cmdCounter);

    pruneDeadInitializersAndMaterializeParams(moduleOp, /*mergeInitializers=*/false);
    foldSmallConstIntGenerics(moduleOp);
    foldSmallConstFloatGenerics(moduleOp);

    pathBCount += lowerTier2GenericSm120Ops(moduleOp, enablePdl, cmdCounter);
    pathBCount += fuseTileMxfp8ResidualAdd(moduleOp, enablePdl, cmdCounter);
    pruneDeadInitializersAndMaterializeParams(moduleOp, /*mergeInitializers=*/true);

    hoistLoopInvariantOpsPostLowering(moduleOp);
    optimizeFlowPrecision(moduleOp, gpu, enablePdl,
        [&](IREE::Flow::CallOp anchor, StringRef spec, ValueRange inputs,
            TypeRange results) {
          OpBuilder b(anchor);
          return emitFlowCmdCall(moduleOp, anchor, b, anchor.getLoc(), spec,
                                 tier2ChannelOf(anchor), enablePdl, inputs,
                                 results, cmdCounter);
        });
    optimizeStaticFlow(moduleOp);
    pruneDeadInitializersAndMaterializeParams(moduleOp, /*mergeInitializers=*/true);
    if (clEnableCoopActionDecoder) {
      pathBCount += lowerCoopActionDecoders(moduleOp, enablePdl, cmdCounter);
      pruneDeadInitializersAndMaterializeParams(moduleOp,
                                                /*mergeInitializers=*/true);
    }
    if (actionLoop) {
      pathBCount +=
          lowerActionLoopsToActionLoopKernel(moduleOp, enablePdl, cmdCounter);
      pruneDeadInitializersAndMaterializeParams(moduleOp,
                                                /*mergeInitializers=*/true);
    }

    bool ptxFailed = false;
    computePostLoweringFormalMetrics(moduleOp, enablePdl, gpu, forbidLlvmgpuPtx,
                                     ptxFailed);

    emitExecutionPlanJson(moduleOp, planOutPath, quantTier, enablePdl,
                          batchSize, gpu, std::move(preCapturedSlices));

    moduleOp->setAttr("laser.hal_path_a_count",
                      builder.getI64IntegerAttr(pathACount));
    moduleOp->setAttr("laser.hal_path_b_count",
                      builder.getI64IntegerAttr(pathBCount));
    moduleOp->setAttr("laser.hal_flow_calls",
                      builder.getI64IntegerAttr(cmdCounter));

    if (ptxFailed) {
      signalPassFailure();
    }
  }
};

} // namespace

LogicalResult emitSubmittedPlan(ModuleOp moduleOp, StringRef path, StringRef tier,
                                  bool pdl, int64_t batch, StringRef gpuSpec) {
  GpuModel gpu = GpuModel::fromSpecStringOrPath(gpuSpec);
  llvm::json::Array slices;
  if (failed(planLoweredDispatches(moduleOp, gpu, slices))) return failure();
  if (!slices.empty()) emitExecutionPlanJson(moduleOp, path, tier, pdl, batch, gpu,
                                              std::move(slices));
  return success();
}

} // namespace mlir::iree_compiler::IREE::LaserVLA
