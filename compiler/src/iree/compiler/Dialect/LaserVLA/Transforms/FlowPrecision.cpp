// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/Transforms/FlowPrecision.h"
#include "iree/compiler/Dialect/LaserVLA/CostModel/KernelProvenanceRegistry.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/CommandLine.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"

#include <charconv>
#include <cmath>

namespace mlir::iree_compiler::IREE::LaserVLA {
namespace {
using Call = IREE::Flow::CallOp;
using Func = IREE::Flow::FuncOp;

static llvm::cl::opt<bool> enableCompensation(
    "iree-laser-vla-compensated-bf16",
    llvm::cl::desc("Preserve BF16 projection roundoff across rotary pre-norm residual paths"),
    llvm::cl::init(true));

// Follow only contiguous views. Never assume a transpose is a reshape, even
// when input and output shapes happen to be identical.
static Value base(Value x) {
  while (auto *op = x.getDefiningOp()) {
    if (!isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp,
             IREE::Flow::TensorReshapeOp>(op)) break;
    x = op->getOperand(0);
  }
  return x;
}
static Call producer(Value x) { return base(x).getDefiningOp<Call>(); }
static RankedTensorType ranked(Value x) { return dyn_cast<RankedTensorType>(x.getType()); }
static StringRef field(StringRef spec, StringRef key) {
  StringRef tail = spec.split('|').second;
  while (!tail.empty()) {
    auto [kv, rest] = tail.split(',');
    auto [name, value] = kv.split('=');
    if (name == key) return value;
    tail = rest;
  }
  return {};
}
static int64_t number(StringRef spec, StringRef key, int64_t fallback = 0) {
  int64_t n;
  return field(spec, key).getAsInteger(10, n) ? fallback : n;
}
static bool unit(StringRef spec, StringRef key) {
  double v;
  return !field(spec, key).getAsDouble(v) && v == 1.0;
}
static std::string setField(StringRef spec, StringRef key, StringRef value) {
  auto [name, tail] = spec.split('|');
  std::string out = name.str() + "|";
  while (!tail.empty()) {
    auto [kv, rest] = tail.split(',');
    if (kv.split('=').first != key) out += kv.str() + ",";
    tail = rest;
  }
  return out + key.str() + "=" + value.str();
}

struct FlowPrecision {
  FlowPrecision(ModuleOp module, const GpuModel &gpu, bool enablePdl, FlowEmitter emit)
      : module(module), model(gpu), pdl(enablePdl), emit(emit), b(module.getContext()) {
    for (auto fn : module.getOps<Func>()) {
      auto attr = fn->getAttrOfType<StringAttr>("laser_hal.kernel_spec");
      if (attr && fn.isPrivate() && fn->hasAttr("nosideeffects") &&
          !fn->hasAttr("tied_operands")) specs[fn.getSymName()] = attr.getValue();
    }
  }
  StringRef spec(Call op) const {
    if (!op || op->hasAttr("tied_operands")) return {};
    auto it = specs.find(op.getCallee());
    if (it != specs.end()) return it->second;
    if (auto fn = module.lookupSymbol<Func>(op.getCallee())) {
      if (auto attr = fn->getAttrOfType<StringAttr>("laser_hal.kernel_spec")) {
        if (fn.isPrivate() && fn->hasAttr("nosideeffects") &&
            !fn->hasAttr("tied_operands")) {
          return specs[op.getCallee()] = attr.getValue();
        }
      }
    }
    return {};
  }
  StringRef kernel(Call op) const { return spec(op).split('|').first; }
  std::string choose(KernelABI abi, OpRoleKind role, int64_t m, int64_t n,
                     int64_t k, int64_t batch = 1, int64_t seq = 1, int64_t heads = 0) {
    auto candidates = registry.selectParetoCandidates(
        model, role, m, n, k, batch, ElemFmt::BF16, EpilogueKind::NONE, pdl,
        0, 1, 0, 0, 0, seq, heads, false, abi);
    return candidates.empty() ? std::string() : candidates.front().provenance.kernel_id;
  }
  Value castTo(Call at, Value x, RankedTensorType type) {
    auto src = ranked(x);
    if (src == type) return x;
    std::string s = "laser_elem_generic_sm120|op=cast,M=1,K=" +
                    std::to_string(type.getNumElements()) + ",bcast=0,dtype_in=" +
                    (src.getElementType().isF32() ? "f32" : "bf16") + ",dtype_out=" +
                    (type.getElementType().isF32() ? "f32" : "bf16");
    return emit(at, s, ValueRange{x}, TypeRange{type}).getResult(0);
  }
  Value getWide(Call at, Value x) {
    if (Value v = wide.lookup(base(x))) return v;
    return castTo(at, x, RankedTensorType::get(ranked(x).getShape(), b.getF32Type()));
  }
  // Consumers outside the protected path see the original BF16 type. The
  // cleanup pass removes these casts when all consumers use the carry.
  void replaceWide(Call op, unsigned i, Value x) {
    auto out = op.getResult(i);
    auto narrow = castTo(op, x, ranked(out));
    wide[narrow] = x;
    out.replaceAllUsesWith(narrow);
  }
  void replacePair(Call op, Call pair) {
    Value hi = pair.getResult(0);
    lows[hi] = pair.getResult(1);
    op.getResult(0).replaceAllUsesWith(hi);
    ++paired;
  }

  // Prefer a direct channels-last patch projection when the only intervening
  // work is a permutation and a bias broadcast. Both source maps must agree.
  bool foldPatch(Call op, bool preserve) {
    StringRef s = spec(op);
    if (kernel(op) != "laser_elem_generic_sm120" || field(s, "op") != "axpby" ||
        !unit(s, "alpha") || !unit(s, "beta") || number(s, "bcast") ||
        field(s, "dtype_in") != "f32" || field(s, "dtype_out") != "bf16" ||
        op.getNumOperands() != 2) return false;
    Call t = producer(op.getOperand(0)), tb = producer(op.getOperand(1));
    if (kernel(t) != "laser_transpose_nd_sm120" || kernel(tb) != kernel(t) ||
        t.getNumOperands() != 1 || tb.getNumOperands() != 1 ||
        spec(t) != spec(tb) || !t.getResult(0).hasOneUse() || !tb.getResult(0).hasOneUse())
      return false;
    auto perm = field(spec(t), "perm");
    if (perm != "0x2x3x1" && perm != "1x2x0") return false;
    Call patch = producer(t.getOperand(0)), col = producer(tb.getOperand(0));
    if (kernel(patch) != "laser_patch_conv_sm120" || patch.getNumOperands() != 2 ||
        !patch.getResult(0).hasOneUse() || number(spec(patch), "out_nchw") != 1 ||
        field(spec(patch), "dtype_out") != "f32" ||
        kernel(col) != "laser_elem_generic_sm120" || field(spec(col), "op") != "cast" ||
        number(spec(col), "bcast") != 5) return false;
    const int64_t c = number(spec(patch), "out_c"), batch = number(spec(patch), "batch");
    auto dst = ranked(op.getResult(0));
    if (c < 1 || batch < 1 || dst.getShape().back() != c ||
        number(spec(col), "M") != c * batch ||
        number(spec(col), "K") * c * batch != dst.getNumElements()) return false;
    Value bias = col.getOperand(0);
    if (auto rep = producer(bias); kernel(rep) == "laser_elem_generic_sm120" &&
        field(spec(rep), "op") == "cast" && number(spec(rep), "bcast") == 4 &&
        number(spec(rep), "K") == c && number(spec(rep), "M") == batch)
      bias = rep.getOperand(0);
    if (ranked(bias).getNumElements() != c || !ranked(bias).getElementType().isF32()) return false;
    std::string desc = setField(spec(patch), "out_nchw", "0");
    SmallVector<Value> args(patch.getOperands());
    if (preserve) {
      auto ty = RankedTensorType::get(dst.getShape(), b.getF32Type());
      auto x = emit(op, desc, args, TypeRange{ty}).getResult(0);
      std::string add = "laser_elem_generic_sm120|op=add,M=" +
                        std::to_string(dst.getNumElements() / c) + ",K=" +
                        std::to_string(c) + ",bcast=1,dtype_in=f32,dtype_out=f32";
      replaceWide(op, 0, emit(op, add, ValueRange{x, bias}, TypeRange{ty}).getResult(0));
    } else {
      auto bc = producer(bias);
      if (kernel(bc) != "laser_elem_generic_sm120" || field(spec(bc), "op") != "cast" ||
          number(spec(bc), "bcast") != 0 || !ranked(bc.getOperand(0)).getElementType().isBF16())
        return false;
      args.push_back(bc.getOperand(0));
      desc = setField(setField(desc, "dtype_out", "bf16"), "has_bias", "1");
      auto newOp = emit(op, desc, args, TypeRange{dst});
      op.getResult(0).replaceAllUsesWith(newOp.getResult(0));
    }
    op.erase();
    ++folded;
    return true;
  }

  // Compensated rotary attention consumes a single packed QKV projection.
  // Check each edge, including identity of all three split results, instead
  // of treating equal shapes as proof of self-attention.
  Call rotaryInput(Call attn) const {
    if (kernel(attn) != "laser_curated_prefill_attn_sm120" ||
        attn.getNumOperands() != 3 || attn.getNumResults() != 1) return {};
    auto r = producer(attn.getOperand(0));
    if (kernel(r) != "laser_fused_qkv_rope_split_sm120" ||
        r.getNumOperands() != 3 || r.getNumResults() != 3) return {};
    for (unsigned j = 0; j < 3; ++j)
      if (attn.getOperand(j) != r.getResult(j) || !r.getResult(j).hasOneUse()) return {};
    StringRef rs = spec(r), as = spec(attn);
    int64_t batch = number(rs, "batch"), heads = number(rs, "q_heads");
    int64_t seq = number(rs, "seq_len"), d = number(rs, "head_dim");
    if (batch <= 0 || heads <= 0 || batch > 65535 / heads || seq <= 0 ||
        d <= 0 || d % 16 || d > 65535 * 64 || number(rs, "kv_heads") != heads ||
        number(rs, "d_rot", d) != d || number(rs, "causal") || number(rs, "bhsd") ||
        number(rs, "has_qk_norm") || number(rs, "has_bias") ||
        number(as, "batch") != batch || number(as, "q_heads") != heads ||
        number(as, "kv_heads") != heads || number(as, "head_dim") != d ||
        number(as, "q_tokens") != seq || number(as, "kv_tokens") != seq ||
        number(as, "kv_stride", seq) != seq || number(as, "bhsd") ||
        number(as, "causal") || number(as, "is_bf16") != 1 || field(as, "scale").empty())
      return {};
    for (Value x : {r.getOperand(1), r.getOperand(2)}) {
      auto ty = ranked(x);
      if (!ty || !ty.getElementType().isBF16() ||
          ty.getShape() != ArrayRef<int64_t>{seq, d / 2} ||
          base(x).getDefiningOp<IREE::Flow::TensorSplatOp>()) return {};
    }
    if (ranked(r.getOperand(0)).getNumElements() != 3 * batch * seq * heads * d ||
        ranked(attn.getResult(0)).getShape() != ArrayRef<int64_t>{batch, seq, heads, d})
      return {};
    return r;
  }

  void mark(Call attn) {
    Call r = rotaryInput(attn);
    if (!r) return;
    auto qkv = producer(r.getOperand(0));
    if (!isProjection(qkv) || !field(spec(qkv), "epi").empty()) return;
    auto norm = producer(qkv.getOperand(0));
    if (kernel(norm) != "laser_fused_layernorm_quant_sm120") return;
    // A centered pre-normalization followed by rotary Q/K can amplify very
    // small carry errors through both the softmax and residual paths. Follow
    // the actual backward slice. Independent branches are left alone.
    SmallVector<Call> stack{norm};
    while (!stack.empty()) {
      auto cur = stack.pop_back_val();
      if (!protectedOps.insert(cur).second) continue;
      for (Value operand : cur.getOperands()) {
        auto src = producer(operand);
        if (src && !src->getParentOfType<IREE::Util::InitializerOp>()) stack.push_back(src);
      }
    }
  }

  bool isProjection(Call op) const {
    StringRef id = kernel(op);
    if (id != "laser_cutlass_sm120_uncovered_gemm" && id != "cublaslt_bf16_tc" &&
        id != "xinfer_smallm_tma_gemm_sm120") return false;
    StringRef s = spec(op);
    int64_t m = number(s, "M"), n = number(s, "N"), k = number(s, "K");
    return field(s, "prec") == "bf16" &&
           (field(s, "epi").empty() || (field(s, "epi") == "gelu" && !number(s, "gelu_erf"))) &&
           !number(s, "has_residual") && !number(s, "quant_out") &&
           op.getNumResults() == 1 && op.getNumOperands() == 2u + !!number(s, "has_bias") &&
           m > 0 && n > 0 && k > 0 && k % 4 == 0 &&
           ranked(op.getOperand(0)).getNumElements() == m * k &&
           ranked(op.getOperand(1)).getShape() == ArrayRef<int64_t>{n, k} &&
           ranked(op.getResult(0)).getNumElements() == m * n &&
           llvm::all_of(op.getOperands(), [](Value v) {
             return ranked(v) && ranked(v).getElementType().isBF16();
           });
  }

  bool norm(Call op) {
    auto s = spec(op);
    if (kernel(op) != "laser_fused_layernorm_quant_sm120" ||
        field(s, "precision") != "bf16" || number(s, "quant_out") ||
        !number(s, "has_bias")) return false;
    const bool res = number(s, "has_residual");
    if (op.getNumOperands() != 3u + res || op.getNumResults() != 1u + res ||
        (!protectedOps.contains(op) && !wide.count(base(op.getOperand(0))) &&
         !(res && wide.count(base(op.getOperand(1)))))) return false;
    int64_t m = number(s, "M"), k = number(s, "K");
    if (m <= 0 || k <= 0 || ranked(op.getResult(0)).getNumElements() != m * k ||
        !llvm::all_of(op.getOperands(), [](Value x) {
          return ranked(x) && ranked(x).getElementType().isBF16();
        })) return false;
    auto name = choose(KernelABI::PairNorm, OpRoleKind::Norm, m, 1, k);
    if (name.empty()) return false;
    SmallVector<Value> args{getWide(op, op.getOperand(0))};
    if (res) args.push_back(getWide(op, op.getOperand(1)));
    args.push_back(op.getOperand(1 + res));
    args.push_back(op.getOperand(2 + res));
    auto out = ranked(op.getResult(0));
    SmallVector<Type> types{out, out};
    if (res) types.push_back(RankedTensorType::get(out.getShape(), b.getF32Type()));
    auto next = emit(op, name + "|" + s.split('|').second.str(), args, types);
    replacePair(op, next);
    if (res) replaceWide(op, 1, next.getResult(2));
    op.erase();
    return true;
  }

  bool projection(Call op) {
    if (!isProjection(op)) return false;
    Value low = lows.lookup(base(op.getOperand(0)));
    if (!low) return false;
    StringRef s = spec(op);
    const bool gelu = field(s, "epi") == "gelu";
    bool fusedAct = false;
    if (!gelu && op.getResult(0).hasOneUse()) {
      if (auto actUser = dyn_cast<Call>(*op.getResult(0).getUsers().begin())) {
        fusedAct = (kernel(actUser) == "laser_fused_act_quant_sm120" &&
                    number(spec(actUser), "act_kind") == 1);
      }
    }
    auto inProd = producer(op.getOperand(0));
    const bool postGelu = inProd && kernel(inProd) == "laser_pair_gelu_sm120";
    const bool postAttn = inProd && kernel(inProd) == "laser_pair_attention_sm120";
    // Single-pass BF16->FP32 cuBLASLt preserves FP32 residual/softmax inputs
    // with half the tensor-core & HBM traffic of two-pass compensated GEMM.
    const bool useSingleF32 = true;
    (void)gelu;
    (void)fusedAct;
    (void)postGelu;
    (void)postAttn;
    auto ty = RankedTensorType::get(ranked(op.getResult(0)).getShape(), b.getF32Type());
    Call x;
    if (useSingleF32) {
      std::string stdName = choose(KernelABI::Standard, OpRoleKind::GEMM,
                                   number(s, "M"), number(s, "N"), number(s, "K"));
      if (stdName == "cublaslt_bf16_tc" ||
          stdName == "laser_cutlass_sm120_uncovered_gemm") {
        std::string dims = "|M=" + field(s, "M").str() + ",N=" + field(s, "N").str();
        std::string desc = "cublaslt_bf16_tc" + dims + ",K=" + field(s, "K").str() +
                           ",prec=bf16,dtype_out=f32,has_bias=" +
                           (op.getNumOperands() == 3 ? "1" : "0");
        x = emit(op, desc, op.getOperands(), TypeRange{ty});
      }
    }
    if (!x) {
      auto name = choose(KernelABI::PairGemm, OpRoleKind::GEMM,
                         number(s, "M"), number(s, "N"), number(s, "K"));
      if (name.empty()) return false;
      SmallVector<Value> args{op.getOperand(0), low};
      llvm::append_range(args, op.getOperands().drop_front());
      std::string dims = "|M=" + field(s, "M").str() + ",N=" + field(s, "N").str();
      auto desc = name + dims + ",K=" + field(s, "K").str() +
                  ",prec=bf16,dtype_out=f32,has_bias=" + (args.size() == 4 ? "1" : "0");
      x = emit(op, desc, args, TypeRange{ty});
    }
    // A GELU epilogue sees the sum of both linear terms, never each term
    // separately. Preserve the low component across either export form.
    if (gelu) {
      std::string activation = choose(KernelABI::PairGelu, OpRoleKind::Elementwise,
                                      number(s, "M"), number(s, "N"), 1);
      if (activation.empty()) return false;
      std::string dims = "|M=" + field(s, "M").str() + ",N=" + field(s, "N").str();
      auto out = op.getResult(0).getType();
      replacePair(op, emit(op, activation + dims, ValueRange{x.getResult(0)}, TypeRange{out, out}));
    } else {
      replaceWide(op, 0, x.getResult(0));
    }
    op.erase();
    ++paired;
    return true;
  }

  bool activation(Call op) {
    if (kernel(op) != "laser_fused_act_quant_sm120" || op.getNumOperands() != 1 ||
        op.getNumResults() != 1 || number(spec(op), "act_kind") != 1 ||
        field(spec(op), "precision") != "bf16" || number(spec(op), "quant_out")) return false;
    auto x = wide.lookup(base(op.getOperand(0)));
    if (!x) return false;
    auto name = choose(KernelABI::PairGelu, OpRoleKind::Elementwise,
                       number(spec(op), "M"), number(spec(op), "N"), 1);
    if (name.empty()) return false;
    auto ty = op.getResult(0).getType();
    auto next = emit(op, name + "|" + spec(op).split('|').second.str(),
                     ValueRange{x}, TypeRange{ty, ty});
    replacePair(op, next);
    op.erase();
    return true;
  }

  bool attention(Call op) {
    auto r = rotaryInput(op);
    if (!r) return false;
    Value x = wide.lookup(base(r.getOperand(0)));
    if (!x) return false;
    auto s = spec(op);
    int64_t batch = number(s, "batch"), h = number(s, "q_heads");
    int64_t seq = number(s, "q_tokens"), d = number(s, "head_dim");
    auto rot = choose(KernelABI::PairRope, OpRoleKind::Elementwise, seq * h, 1, d, batch);
    auto att = choose(KernelABI::PairAttention, OpRoleKind::Attention, seq * h, seq, d,
                      batch, seq, h);
    if (rot.empty() || att.empty()) return false;
    auto bufTy = RankedTensorType::get({2, 3, batch, h, (seq + 15) / 16 * 16, d},
                                       b.getBF16Type());
    const auto fields = "|" + s.split('|').second.str();
    auto packed = emit(op, rot + fields, ValueRange{x, r.getOperand(1), r.getOperand(2)},
                       TypeRange{bufTy});
    Type ty = op.getResult(0).getType();
    auto next = emit(op, att + fields, ValueRange{packed.getResult(0)}, TypeRange{ty, ty});
    replacePair(op, next);
    op.erase();
    return true;
  }

  bool carry(Call op) {
    auto s = spec(op);
    if (kernel(op) != "laser_elem_generic_sm120" || op.getNumOperands() != 2 ||
        (field(s, "op") != "axpby" && field(s, "op") != "add") ||
        field(s, "dtype_out") != "bf16" || field(s, "dtype_in") != "bf16") return false;
    bool left = wide.count(base(op.getOperand(0))), right = wide.count(base(op.getOperand(1)));
    if (!(left && right) && !(protectedOps.contains(op) && (left || right))) return false;
    Value x = getWide(op, op.getOperand(0)), y = getWide(op, op.getOperand(1));
    auto ty = RankedTensorType::get(ranked(op.getResult(0)).getShape(), b.getF32Type());
    std::string desc = setField(setField(s, "dtype_in", "f32"), "dtype_out", "f32");
    auto next = emit(op, desc, ValueRange{x, y}, TypeRange{ty});
    replaceWide(op, 0, next.getResult(0));
    op.erase();
    return true;
  }

  // Follow a packed data plane through the immutable parameter globals and
  // optional tile packing. Apply a reciprocal exponent shift only when every
  // reader is a compatible B operand. The scale factor plane is unchanged.
  void improveWeightScales() {
    llvm::StringMap<SmallVector<Value>> loads;
    llvm::StringMap<int> stores;
    module.walk([&](IREE::Util::GlobalLoadOp op) {
      loads[op.getGlobal()].push_back(op.getResult());
    });
    module.walk([&](IREE::Util::GlobalStoreOp op) { ++stores[op.getGlobal()]; });
    llvm::StringMap<Func> declarations;
    for (auto fn : module.getOps<Func>()) declarations[fn.getSymName()] = fn;
    auto update = [&](Call op, StringRef suffix) {
      auto fn = declarations.lookup(op.getCallee());
      auto attr = b.getStringAttr((spec(op) + suffix).str());
      fn->setAttr("laser_hal.kernel_spec", attr);
      specs[fn.getSymName()] = attr.getValue();
    };
    int64_t optimized = 0;
    module.walk([&](IREE::Util::InitializerOp init) {
      init.walk([&](Call q) {
        if (kernel(q) != "laser_nvfp4_epilogue_gemm_sm120" || number(spec(q), "N") != 0 ||
            q.getNumResults() != 2 || !field(spec(q), "global_scale").empty()) return;
        int64_t k = number(spec(q), "K");
        if (k <= 0 || k % 16) return;
        SmallVector<Value> worklist{q.getResult(0)};
        llvm::DenseSet<Value> seen;
        SmallVector<Call> consumers;
        while (!worklist.empty()) {
          Value v = worklist.pop_back_val();
          if (!seen.insert(v).second) continue;
          for (OpOperand &use : v.getUses()) {
            auto *owner = use.getOwner();
            if (auto st = dyn_cast<IREE::Util::GlobalStoreOp>(owner)) {
              auto g = module.lookupSymbol<IREE::Util::GlobalOp>(st.getGlobal());
              if (!g || !g.isPrivate() || g.getIsMutable() || stores.lookup(st.getGlobal()) != 1)
                return;
              llvm::append_range(worklist, loads[st.getGlobal()]);
              continue;
            }
            if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp, IREE::Flow::TensorReshapeOp>(owner)) {
              worklist.push_back(owner->getResult(0));
              continue;
            }
            auto op = dyn_cast<Call>(owner);
            if (!op) return;
            if (kernel(op) == "laser_pack_nvfp4_nk_tile_sm120" && use.getOperandNumber() == 0) {
              worklist.push_back(op.getResult(0));
              continue;
            }
            if (use.getOperandNumber() != 1 || field(spec(op), "prec") != "nvfp4" ||
                number(spec(op), "K") != k || number(spec(op), "N") <= 0 ||
                !field(spec(op), "global_scale").empty() || number(spec(op), "tile_config") == 3)
              return;
            consumers.push_back(op);
          }
        }
        if (consumers.empty()) return;
        // Normalize the fan-in scale (1/sqrt(K)) by an exact power of two.
        // Limit the shift to the E4M3 normal exponent headroom. B quantization
        // divides by this value, GEMM multiplies by it exactly once. A uses
        // its own unchanged dynamic scales.
        int shift = std::min(6, std::ilogb(static_cast<double>(k)) / 2);
        const float factor = std::ldexp(1.f, -shift);
        char digits[32];
        auto enc = std::to_chars(digits, digits + sizeof(digits), factor);
        std::string suffix = ",global_scale=" + std::string(digits, enc.ptr);
        update(q, suffix + ",op_kind=1");
        for (Call op : consumers) update(op, suffix);
        ++optimized;
      });
    });
    module->setAttr("laser.optimized_weight_blocks", b.getI64IntegerAttr(optimized));
  }

  bool elem(Call op, StringRef name, int broadcast, unsigned inputs) const {
    return kernel(op) == "laser_elem_generic_sm120" && op.getNumOperands() == inputs &&
           op.getNumResults() == 1 && field(spec(op), "op") == name &&
           number(spec(op), "bcast", -1) == broadcast;
  }

  // Recognize row means after reshape propagation. Both reductions must use
  // the very same row width; a scalar times an unrelated sum is not a mean.
  Value meanSource(Value x, int64_t rows, int64_t cols) const {
    auto a = producer(x);
    if (elem(a, "cast", 5, 1)) {
      if (number(spec(a), "M") != rows || number(spec(a), "K") != cols) return {};
      a = producer(a.getOperand(0));
    }
    double multiplier, bias;
    if (!elem(a, "affine", 0, 1) || field(spec(a), "alpha").getAsDouble(multiplier) ||
        field(spec(a), "beta").getAsDouble(bias) || bias != 0 ||
        static_cast<float>(multiplier) != 1.f / static_cast<float>(cols)) return {};
    auto reduce = producer(a.getOperand(0));
    if (kernel(reduce) != "laser_reduce_generic_sm120" || reduce.getNumOperands() != 1 ||
        field(spec(reduce), "op") != "sum" || number(spec(reduce), "K") != cols ||
        number(spec(reduce), "M") != rows) return {};
    return reduce.getOperand(0);
  }

  bool foldRowNorm(Call op) {
    bool centered = elem(op, "add", 1, 2);
    auto gamma = centered ? producer(op.getOperand(0)) : op;
    if (!elem(gamma, "mul", 1, 2)) return false;
    const int64_t cols = number(spec(gamma), "K"), rows = number(spec(gamma), "M");
    if (cols < 1 || rows < 1 || !ranked(op.getResult(0)).getElementType().isBF16() ||
        ranked(gamma.getOperand(1)).getNumElements() != cols ||
        !ranked(gamma.getOperand(1)).getElementType().isBF16()) return false;
    if (centered && (number(spec(op), "K") != cols || number(spec(op), "M") != rows ||
                     ranked(op.getOperand(1)).getNumElements() != cols ||
                     !ranked(op.getOperand(1)).getElementType().isBF16())) return false;
    auto norm = producer(gamma.getOperand(0));
    if (!elem(norm, "mul", 2, 2) && !elem(norm, "mul", 0, 2)) return false;
    if (number(spec(norm), "K") != cols || number(spec(norm), "M") != rows) return false;
    Value z = norm.getOperand(0), inv = norm.getOperand(1);
    // An exporter may distribute a row permutation across both operands of
    // the final multiply. Commute it past the normalization only when the
    // innermost normalized axis and its complete extent remain intact.
    Call transpose;
    if (number(spec(norm), "bcast") == 0) {
      transpose = producer(z);
      auto other = producer(inv);
      if (kernel(transpose) != "laser_transpose_nd_sm120" || spec(transpose) != spec(other) ||
          transpose.getNumOperands() != 1 || other.getNumOperands() != 1) return false;
      int64_t lastAxis;
      auto srcType = ranked(transpose.getOperand(0));
      if (field(spec(transpose), "perm").rsplit('x').second.getAsInteger(10, lastAxis) ||
          lastAxis != srcType.getRank() - 1 || srcType.getShape().back() != cols ||
          !srcType.getElementType().isBF16()) return false;
      z = transpose.getOperand(0);
      auto broadcast = producer(other.getOperand(0));
      if (!elem(broadcast, "cast", 5, 1) || number(spec(broadcast), "K") != cols ||
          number(spec(broadcast), "M") != rows) return false;
      inv = broadcast.getOperand(0);
    }
    auto rsqrt = producer(inv);
    if (!elem(rsqrt, "rsqrt", 0, 1)) return false;
    auto add = producer(rsqrt.getOperand(0));
    double eps;
    if (!elem(add, "affine", 0, 1) || !unit(spec(add), "alpha") ||
        field(spec(add), "beta").getAsDouble(eps) || !std::isfinite(eps) || eps <= 0) return false;
    Value sq = meanSource(add.getOperand(0), rows, cols);
    if (!sq) return false;
    auto mul = producer(sq);
    if (!elem(mul, "mul", 0, 2) || base(mul.getOperand(0)) != base(z) ||
        base(mul.getOperand(1)) != base(z)) return false;
    Value x = z;
    if (centered) {
      auto sub = producer(z);
      if (!elem(sub, "sub", 2, 2)) {
        double beta;
        if (!elem(sub, "axpby", 0, 2) || !unit(spec(sub), "alpha") ||
            field(spec(sub), "beta").getAsDouble(beta) || beta != -1) return false;
      } else if (number(spec(sub), "M") != rows || number(spec(sub), "K") != cols) {
        return false;
      }
      x = sub.getOperand(0);
      auto mean = meanSource(sub.getOperand(1), rows, cols);
      if (!mean || base(x) != base(mean)) return false;
    } else {
      // Only collapse an explicitly widened, uncentered RMS reduction. This
      // also prevents folding a partial LayerNorm before its bias is visited.
      auto extend = producer(z);
      if (!elem(extend, "cast", 0, 1) || field(spec(extend), "dtype_in") != "bf16" ||
          field(spec(extend), "dtype_out") != "f32") return false;
      x = extend.getOperand(0);
    }
    auto ty = ranked(x);
    if (!ty.getElementType().isBF16() || ty.getNumElements() != rows * cols) return false;
    auto input = wide.lookup(base(x));
    if (!input) input = x;
    std::string desc = centered ? "laser_fused_layernorm_quant_sm120" :
                                  "laser_fused_residual_rmsnorm_quant_sm120";
    desc += "|M=" + std::to_string(rows) + ",K=" + std::to_string(cols) +
            ",eps=" + field(spec(add), "beta").str() + ",precision=bf16,has_residual=0," +
            "has_norm_w=1,has_bias=" + (centered ? "1" : "0") + ",quant_out=0";
    if (ranked(input).getElementType().isF32()) desc += ",dtype_in=f32";
    SmallVector<Value> args{input, gamma.getOperand(1)};
    if (centered) args.push_back(op.getOperand(1));
    auto outputType = op.getResult(0).getType();
    auto normType = transpose ? transpose.getOperand(0).getType() : outputType;
    Value out = emit(op, desc, args, TypeRange{normType}).getResult(0);
    if (transpose) out = emit(op, spec(transpose), ValueRange{out}, TypeRange{outputType}).getResult(0);
    op.getResult(0).replaceAllUsesWith(out);
    op.erase();
    ++rowNorms;
    return true;
  }

  void run(bool allowCompensation) {
    improveWeightScales();
    SmallVector<Call> calls;
    module.walk([&](Call op) {
      if (op->getParentOfType<IREE::Util::InitializerOp>() || spec(op).empty()) return;
      calls.push_back(op);
      if (enableCompensation && allowCompensation) mark(op);
    });
    for (auto op : calls) {
      if (foldPatch(op, protectedOps.contains(op))) continue;
      if (foldRowNorm(op)) continue;
      if (protectedOps.empty()) continue;
      if (norm(op) || projection(op) || activation(op) || attention(op) || carry(op)) continue;
    }
    module->setAttr("laser.row_norm_folds", b.getI64IntegerAttr(rowNorms));
    module->setAttr("laser.compensated_bf16_calls", b.getI64IntegerAttr(paired));
    module->setAttr("laser.channels_last_patch_folds", b.getI64IntegerAttr(folded));
  }
  mutable ModuleOp module;
  BlackwellCostModel model;
  KernelProvenanceRegistry registry;
  bool pdl;
  FlowEmitter emit;
  Builder b;
  llvm::DenseMap<Value, Value> lows, wide;
  llvm::DenseSet<Operation *> protectedOps;
  mutable llvm::StringMap<StringRef> specs;
  int64_t folded = 0, paired = 0, rowNorms = 0;
};
} // namespace

void optimizeFlowPrecision(ModuleOp module, const GpuModel &gpu, bool enablePdl,
                           FlowEmitter emit, bool allowCompensation) {
  FlowPrecision(module, gpu, enablePdl, emit).run(allowCompensation);
}
} // namespace mlir::iree_compiler::IREE::LaserVLA
