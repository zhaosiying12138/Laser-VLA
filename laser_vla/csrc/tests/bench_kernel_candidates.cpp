// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Direct CUDA graph timings of the exact contracts enumerated by laser-vla-opt.
// Input is a whitespace-delimited list, one candidate per line. No kernel is
// inferred from substrings in a trace or from the result of another trial.
#include <cuda.h>
#include "laser_curated_sm120.h"
#include "laser_sm120_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using laser_hal::KernelShapeMeta;
using laser_hal::dispatch_sm120_kernel;

void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Buffer {
  void* ptr = nullptr;
  explicit Buffer(size_t bytes) {
    if (bytes) check(cudaMalloc(&ptr, bytes));
  }
  ~Buffer() { if (ptr) cudaFree(ptr); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  uintptr_t address() const { return reinterpret_cast<uintptr_t>(ptr); }
};

struct Trial {
  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  cudaEvent_t begin = nullptr, end = nullptr;
  bool capturing = false;
  Trial() {
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
  }
  ~Trial() {
    if (capturing) cudaStreamEndCapture(stream, &graph);
    cudaStreamSynchronize(stream);
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    cudaEventDestroy(begin); cudaEventDestroy(end); cudaStreamDestroy(stream);
  }
};

uint16_t bf16(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  return bits >> 16;
}
float widen(uint16_t u) {
  uint32_t bits = uint32_t(u) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

// Exactly representable test vectors isolate implementation errors from
// quantization error. The end-to-end suite separately checks true FP32 parity.
std::vector<uint16_t> values(size_t size, float unit, unsigned seed) {
  std::mt19937 rng(seed);
  constexpr float alphabet[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  std::vector<uint16_t> result(size);
  for (size_t i = 0; i < size; ++i) {
    const uint32_t word = rng();
    const float v = (i % 16 == 0) ? 6.f : alphabet[word & 7];
    result[i] = bf16((word & 8 ? unit : -unit) * v);
  }
  return result;
}

std::string escape(std::string s) {
  std::string out;
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += (c < ' ' ? ' ' : static_cast<char>(c));
  }
  return out;
}

struct Problem {
  std::string id, weight, activation, epilogue;
  int m = 0, n = 0, k = 0, tile = 0, pdl = 0, warmups = 0, iters = 0;
};

std::string measure(const Problem& p, Buffer& eviction, size_t evict_bytes) {
  if (p.m < 1 || p.n < 1 || p.k < 1 || p.iters < 1 || p.warmups < 1 ||
      p.m > INT32_MAX / p.n || p.n > INT32_MAX / p.k || p.m > INT32_MAX / p.k)
    throw std::invalid_argument("invalid dimensions or iteration counts");
  const size_t m = p.m, n = p.n, k = p.k;
  const bool bf = p.weight == "BF16", mx = p.weight == "MXFP8", nv = p.weight == "NVFP4";
  const bool quantize_a = p.activation != "BF16";
  const bool packed = p.id == "laser_curated_tile_mxfp8_sm120" ||
                      p.id == "laser_curated_tile_nvfp4_sm120";
  if (!(bf || mx || nv) || (quantize_a && p.activation != p.weight))
    throw std::invalid_argument("unsupported precision pair");
  if (p.epilogue != "NONE" && p.epilogue != "GELU" && p.epilogue != "SILU")
    throw std::invalid_argument("unsupported epilogue");
  auto scale_bytes = [&](size_t rows) {
    const size_t group = nv ? 16 : 32;
    return ((rows + 127) / 128) * ((k + 4 * group - 1) / (4 * group)) * 512;
  };
  auto matrix_bytes = [&](size_t rows) { return rows * (nv ? (k + 1) / 2 : k); };
  auto x = values(m * k, .125f, 19037), weight = values(n * k, .015625f, 51913);
  Buffer dx(x.size() * 2), dw(weight.size() * 2), dy(m * n * 2);
  Buffer qa(quantize_a ? matrix_bytes(m) : 0), sa(quantize_a ? scale_bytes(m) : 0);
  Buffer qw(bf ? 0 : matrix_bytes(n)), sw(bf ? 0 : scale_bytes(n));
  const size_t packed_bytes = nv ? n * k / 2 + n * k / 16 : n * k + n * k / 16;
  Buffer pack(packed ? packed_bytes : 0);
  Trial t;
  auto st = reinterpret_cast<uintptr_t>(t.stream);
  check(cudaMemcpyAsync(dx.ptr, x.data(), x.size() * 2, cudaMemcpyHostToDevice, t.stream));
  check(cudaMemcpyAsync(dw.ptr, weight.data(), weight.size() * 2, cudaMemcpyHostToDevice, t.stream));
  KernelShapeMeta meta{};
  meta.M = m; meta.N = n; meta.K = k; meta.use_pdl = p.pdl;
  meta.precision_mode = bf ? LASER_PRECISION_BF16 : mx ? LASER_PRECISION_MXFP8 : LASER_PRECISION_NVFP4;
  meta.mxfp8_inputs = quantize_a;
  meta.epilogue = p.epilogue == "GELU" ? LASER_EPILOGUE_GELU :
                  p.epilogue == "SILU" ? LASER_EPILOGUE_SILU : LASER_EPILOGUE_NONE;
  meta.sf_layout = packed ? (p.tile == 128 ? LASER_SF_NK_TILE128 : LASER_SF_NK_TILE256) :
                            LASER_SF_SWIZZLED_128X4;
  KernelShapeMeta quant{};
  quant.K = k; quant.N = 0; quant.use_pdl = p.pdl;
  quant.sf_layout = LASER_SF_SWIZZLED_128X4;
  quant.precision_mode = meta.precision_mode;
  quant.block_size = nv ? 16 : 32;
  const char* quant_id = nv ? "laser_nvfp4_epilogue_gemm_sm120" : "laser_mxfp8_epilogue_gemm_sm120";
  if (!bf) {
    quant.M = n;
    dispatch_sm120_kernel(quant_id, {dw.address()}, {qw.address(), sw.address()}, quant, st);
    if (packed) {
      KernelShapeMeta layout = meta;
      layout.M = 0;
      dispatch_sm120_kernel(nv ? "laser_pack_nvfp4_nk_tile_sm120" : "laser_pack_mxfp8_nk_tile256_sm120",
                            {qw.address(), sw.address()}, {pack.address()}, layout, st);
    }
  }
  quant.M = m;
  std::vector<uintptr_t> inputs{quantize_a ? qa.address() : dx.address(),
                                bf ? dw.address() : packed ? pack.address() : qw.address()};
  if (quantize_a) inputs.push_back(sa.address());
  if (!bf && !packed) inputs.push_back(sw.address());
  auto submit = [&]() {
    if (quantize_a) dispatch_sm120_kernel(quant_id, {dx.address()}, {qa.address(), sa.address()}, quant, st);
    dispatch_sm120_kernel(p.id, inputs, {dy.address()}, meta, st);
  };
  submit();
  check(cudaStreamSynchronize(t.stream));
  std::vector<uint16_t> first(m * n), again(m * n);
  check(cudaMemcpy(first.data(), dy.ptr, first.size() * 2, cudaMemcpyDeviceToHost));
  check(cudaMemsetAsync(dy.ptr, 0xff, first.size() * 2, t.stream));
  check(cudaStreamSynchronize(t.stream));
  // Amortize timestamp and replay overhead without benchmarking a single
  // artificially L2-resident weight matrix. Rotate independent copies of the
  // prepacked weights over two cache capacities; never time the replication.
  const size_t weight_plane = bf ? n * k * 2 : packed ? packed_bytes : matrix_bytes(n);
  const size_t scale_plane = bf || packed ? 0 : scale_bytes(n);
  const size_t weight_bytes = weight_plane + scale_plane;
  const size_t repeats = std::max<size_t>(1, (evict_bytes + weight_bytes - 1) / weight_bytes);
  const size_t step = (weight_bytes + 255) & ~size_t(255);
  Buffer replicas(step * repeats);
  for (size_t i = 0; i < repeats; ++i) {
    auto* dst = static_cast<uint8_t*>(replicas.ptr) + i * step;
    check(cudaMemcpyAsync(dst, reinterpret_cast<const void*>(inputs[1]), weight_plane,
                          cudaMemcpyDeviceToDevice, t.stream));
    if (scale_plane) check(cudaMemcpyAsync(dst + weight_plane, sw.ptr, scale_plane,
                                          cudaMemcpyDeviceToDevice, t.stream));
  }
  check(cudaStreamSynchronize(t.stream));
  laser_hal::reset_sm120_kernel_hit_counts();
  check(cudaStreamBeginCapture(t.stream, cudaStreamCaptureModeThreadLocal));
  t.capturing = true;
  check(cudaEventRecordWithFlags(t.begin, t.stream, cudaEventRecordExternal));
  for (size_t i = 0; i < repeats; ++i) {
    inputs[1] = replicas.address() + i * step;
    if (scale_plane) inputs.back() = inputs[1] + weight_plane;
    submit();
  }
  check(cudaEventRecordWithFlags(t.end, t.stream, cudaEventRecordExternal));
  check(cudaStreamEndCapture(t.stream, &t.graph));
  t.capturing = false;
  auto hits = laser_hal::format_sm120_kernel_hit_counts_json();
  check(cudaGraphInstantiate(&t.exec, t.graph, nullptr, nullptr, 0));
  for (int i = 0; i < p.warmups; ++i) check(cudaGraphLaunch(t.exec, t.stream));
  check(cudaStreamSynchronize(t.stream));
  check(cudaMemcpy(again.data(), dy.ptr, again.size() * 2, cudaMemcpyDeviceToHost));
  if (first != again) throw std::runtime_error("non-deterministic output or missing store");
  for (uint16_t y : first) if (!std::isfinite(widen(y))) throw std::runtime_error("nonfinite output");
  double xx = 0, yy = 0, xy = 0, max_error = 0;
  std::mt19937 indices(801);
  for (int i = 0; i < 192; ++i) {
    size_t row = indices() % m, col = indices() % n;
    double expected = 0;
    for (size_t j = 0; j < k; ++j) expected += widen(x[row * k + j]) * widen(weight[col * k + j]);
    if (p.epilogue == "GELU") expected *= 0.5 * (1.0 + std::tanh(0.7978845608 * expected * (1.0 + 0.044715 * expected * expected)));
    if (p.epilogue == "SILU") expected /= 1. + std::exp(-expected);
    const double y = widen(first[row * n + col]);
    xx += expected * expected; yy += y * y; xy += expected * y;
    max_error = std::max(max_error, std::abs(expected - y));
  }
  const double cosine = xy / std::sqrt(xx * yy);
  if (!std::isfinite(cosine) || cosine < 0.995)
    throw std::runtime_error("candidate reference cosine " + std::to_string(cosine));
  std::vector<float> us;
  for (int i = 0; i < p.iters; ++i) {
    if (evict_bytes) check(cudaMemsetAsync(eviction.ptr, i, evict_bytes, t.stream));
    check(cudaGraphLaunch(t.exec, t.stream));
    check(cudaStreamSynchronize(t.stream));
    float ms = 0.f;
    check(cudaEventElapsedTime(&ms, t.begin, t.end));
    if (!(ms > 0.f) || !std::isfinite(ms)) throw std::runtime_error("invalid CUDA event interval");
    us.push_back(ms * 1000.f / repeats);
  }
  const size_t active_bytes = 2 * m * k + 2 * m * n + weight_bytes +
      (quantize_a ? matrix_bytes(m) + scale_bytes(m) : 0);
  std::ostringstream os;
  os << std::setprecision(10) << "{\"ok\":true,\"cosine\":" << cosine << ",\"max_error\":" << max_error
     << ",\"resident_bytes\":" << active_bytes << ",\"graph_repetitions\":" << repeats
     << ",\"bit_exact\":true,\"kernel_hits\":" << hits << ",\"samples_us\":[";
  for (size_t i = 0; i < us.size(); ++i) os << (i ? "," : "") << us[i];
  os << "],\"evict_bytes\":" << evict_bytes << ",\"launches\":[";
  size_t count = 0;
  check(cudaGraphGetNodes(t.graph, nullptr, &count));
  std::vector<cudaGraphNode_t> nodes(count);
  check(cudaGraphGetNodes(t.graph, nodes.data(), &count));
  size_t kernels = 0;
  std::map<std::string, size_t> signatures;
  for (auto node : nodes) {
    cudaGraphNodeType type{};
    check(cudaGraphNodeGetType(node, &type));
    if (type == cudaGraphNodeTypeMemAlloc || type == cudaGraphNodeTypeMemFree)
      throw std::runtime_error("graph contains a dynamic allocation");
    if (type != cudaGraphNodeTypeKernel) continue;
    // cuBLASLt may add driver-owned functions to a runtime capture. Query
    // these as CUfunction handles, never as runtime stub addresses.
    CUDA_KERNEL_NODE_PARAMS params{};
    if (cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(node), &params) != CUDA_SUCCESS)
      throw std::runtime_error("cannot inspect CUDA graph kernel");
    const char* symbol = nullptr;
    if (cuFuncGetName(&symbol, params.func) != CUDA_SUCCESS) symbol = nullptr;
    ++kernels;
    std::ostringstream key;
    key << "{\"symbol\":\"" << escape(symbol ? symbol : "unavailable") << "\",\"grid\":["
       << params.gridDimX << ',' << params.gridDimY << ',' << params.gridDimZ
       << "],\"block\":[" << params.blockDimX << ',' << params.blockDimY << ','
       << params.blockDimZ << "],\"smem_bytes\":" << params.sharedMemBytes;
    ++signatures[key.str()];
  }
  size_t ordinal = 0;
  for (const auto& [key, multiplicity] : signatures) {
    if (multiplicity % repeats) throw std::runtime_error("inconsistent captured launches");
    if (ordinal++) os << ',';
    os << key << ",\"count\":" << multiplicity / repeats << '}';
  }
  if (!kernels) throw std::runtime_error("graph has no kernels");
  os << "]}";
  return os.str();
}
}  // namespace

int main() {
  try {
    int l2 = 0;
    check(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
    const size_t eviction_bytes = 2u * static_cast<size_t>(l2);
    Buffer eviction(eviction_bytes);
    laser_hal::init_cublaslt_workspace();
    laser_hal::init_curated_sm120_workspaces();
    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.empty()) continue;
      try {
        Problem p;
        std::istringstream is(line);
        if (!(is >> p.id >> p.weight >> p.activation >> p.epilogue >> p.m >> p.n >> p.k
                 >> p.tile >> p.pdl >> p.warmups >> p.iters)) throw std::invalid_argument("bad trial");
        std::cout << measure(p, eviction, eviction_bytes) << std::endl;
      } catch (const std::exception& e) {
        (void)cudaGetLastError();
        std::cout << "{\"ok\":false,\"error\":\"" << escape(e.what()) << "\"}" << std::endl;
      }
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
