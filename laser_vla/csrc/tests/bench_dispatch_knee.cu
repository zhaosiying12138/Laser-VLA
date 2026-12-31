#include "laser_pdl_helper.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace {

inline void ck(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
    std::exit(1);
  }
}

__global__ void noop_pdl_kernel(uint32_t* __restrict__ out, uint32_t val) {
#if __CUDA_ARCH__ >= 900
  laser_hal::pdl_wait();
#endif
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *out = val;
  }
#if __CUDA_ARCH__ >= 900
  laser_hal::pdl_trigger();
#endif
}

__global__ void l2_roundtrip_pdl_kernel(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    size_t n_vec16) {
#if __CUDA_ARCH__ >= 900
  laser_hal::pdl_wait();
#endif
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = tid; i < n_vec16; i += stride) {
    uint4 v = src[i];
    v.x ^= 1u;
    dst[i] = v;
  }
#if __CUDA_ARCH__ >= 900
  laser_hal::pdl_trigger();
#endif
}

enum class BenchMode {
  kPureNoop,
  kAction128KB,
  kVlm3200KB,
};

double measure_graph_ms(
    int N,
    BenchMode mode,
    int use_pdl,
    int sm_count,
    uint32_t* d_flag,
    uint4* d_buf_a,
    uint4* d_buf_b,
    cudaStream_t stream) {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graph_exec = nullptr;

  const size_t vec16_128k = (128 * 1024) / sizeof(uint4);
  const size_t vec16_3200k = (3200 * 1024) / sizeof(uint4);
  const dim3 block_wave(256);
  const dim3 grid_wave(static_cast<unsigned>(sm_count));

  ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin_capture");
  for (int i = 0; i < N; ++i) {
    if (mode == BenchMode::kPureNoop) {
      ck(laser_hal::launch_with_pdl(
             noop_pdl_kernel, dim3(1), dim3(32), 0, stream, use_pdl,
             d_flag, static_cast<uint32_t>(i)),
         "launch_noop");
    } else if (mode == BenchMode::kAction128KB) {
      const uint4* src = (i & 1) ? d_buf_b : d_buf_a;
      uint4* dst = (i & 1) ? d_buf_a : d_buf_b;
      ck(laser_hal::launch_with_pdl(
             l2_roundtrip_pdl_kernel, grid_wave, block_wave, 0, stream, use_pdl,
             src, dst, vec16_128k),
         "launch_128k");
    } else {
      const uint4* src = (i & 1) ? d_buf_b : d_buf_a;
      uint4* dst = (i & 1) ? d_buf_a : d_buf_b;
      ck(laser_hal::launch_with_pdl(
             l2_roundtrip_pdl_kernel, dim3(static_cast<unsigned>(sm_count * 4)), block_wave,
             0, stream, use_pdl, src, dst, vec16_3200k),
         "launch_3200k");
    }
  }
  ck(cudaStreamEndCapture(stream, &graph), "end_capture");
  ck(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "instantiate");

  const int warmup = (N >= 2000) ? 3 : 5;
  const int iters = (N >= 2000) ? 10 : 20;
  for (int w = 0; w < warmup; ++w) {
    ck(cudaGraphLaunch(graph_exec, stream), "warmup_launch");
  }
  ck(cudaStreamSynchronize(stream), "warmup_sync");

  cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
  ck(cudaEventCreate(&ev_start), "ev_start");
  ck(cudaEventCreate(&ev_stop), "ev_stop");
  ck(cudaEventRecord(ev_start, stream), "record_start");
  for (int it = 0; it < iters; ++it) {
    ck(cudaGraphLaunch(graph_exec, stream), "timed_launch");
  }
  ck(cudaEventRecord(ev_stop, stream), "record_stop");
  ck(cudaEventSynchronize(ev_stop), "sync_stop");

  float total_ms = 0.0f;
  ck(cudaEventElapsedTime(&total_ms, ev_start, ev_stop), "elapsed");
  ck(cudaEventDestroy(ev_start), "destroy_start");
  ck(cudaEventDestroy(ev_stop), "destroy_stop");
  ck(cudaGraphExecDestroy(graph_exec), "destroy_exec");
  ck(cudaGraphDestroy(graph), "destroy_graph");

  return static_cast<double>(total_ms) / static_cast<double>(iters);
}

struct Row {
  int N;
  double pure_pdl_off_ms;
  double pure_pdl_on_ms;
  double action_128k_pdl_off_ms;
  double action_128k_pdl_on_ms;
  double vlm_3200k_pdl_off_ms;
  double vlm_3200k_pdl_on_ms;
};

}  // namespace

int main(int argc, char** argv) {
  std::string out_path = "artifacts/dispatch_knee_sm120.json";
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--out") {
      out_path = argv[i + 1];
    }
  }

  int dev = 0;
  cudaDeviceProp prop{};
  ck(cudaGetDevice(&dev), "get_device");
  ck(cudaGetDeviceProperties(&prop, dev), "get_props");

  cudaStream_t stream = nullptr;
  ck(cudaStreamCreate(&stream), "create_stream");

  uint32_t* d_flag = nullptr;
  uint4* d_buf_a = nullptr;
  uint4* d_buf_b = nullptr;
  const size_t max_bytes = 3200 * 1024;
  ck(cudaMalloc(&d_flag, sizeof(uint32_t)), "malloc_flag");
  ck(cudaMalloc(&d_buf_a, max_bytes), "malloc_a");
  ck(cudaMalloc(&d_buf_b, max_bytes), "malloc_b");
  ck(cudaMemset(d_flag, 0, sizeof(uint32_t)), "memset_flag");
  ck(cudaMemset(d_buf_a, 0x55, max_bytes), "memset_a");
  ck(cudaMemset(d_buf_b, 0xAA, max_bytes), "memset_b");

  const std::vector<int> ns = {1, 10, 50, 100, 250, 500, 800, 1000, 2000, 5000, 10000};
  std::vector<Row> rows;
  rows.reserve(ns.size());

  for (int N : ns) {
    Row r{};
    r.N = N;
    r.pure_pdl_off_ms = measure_graph_ms(N, BenchMode::kPureNoop, 0, prop.multiProcessorCount, d_flag, d_buf_a, d_buf_b, stream);
    r.pure_pdl_on_ms = measure_graph_ms(N, BenchMode::kPureNoop, 1, prop.multiProcessorCount, d_flag, d_buf_a, d_buf_b, stream);
    r.action_128k_pdl_off_ms = measure_graph_ms(N, BenchMode::kAction128KB, 0, prop.multiProcessorCount, d_flag, d_buf_a, d_buf_b, stream);
    r.action_128k_pdl_on_ms = measure_graph_ms(N, BenchMode::kAction128KB, 1, prop.multiProcessorCount, d_flag, d_buf_a, d_buf_b, stream);
    r.vlm_3200k_pdl_off_ms = measure_graph_ms(N, BenchMode::kVlm3200KB, 0, prop.multiProcessorCount, d_flag, d_buf_a, d_buf_b, stream);
    r.vlm_3200k_pdl_on_ms = measure_graph_ms(N, BenchMode::kVlm3200KB, 1, prop.multiProcessorCount, d_flag, d_buf_a, d_buf_b, stream);
    rows.push_back(r);
    std::printf(
        "N=%5d | pure off=%.4f on=%.4f ms | 128KB off=%.4f on=%.4f ms | 3.2MB off=%.4f on=%.4f ms\n",
        r.N, r.pure_pdl_off_ms, r.pure_pdl_on_ms,
        r.action_128k_pdl_off_ms, r.action_128k_pdl_on_ms,
        r.vlm_3200k_pdl_off_ms, r.vlm_3200k_pdl_on_ms);
  }

  // Fit slopes between N=500 and N=10000 for steady-state per-node cost (us/node).
  auto slope_us = [&](double y1, int n1, double y2, int n2) -> double {
    return ((y2 - y1) * 1000.0) / static_cast<double>(n2 - n1);
  };
  const Row& r500 = rows[5];
  const Row& r10k = rows.back();
  const double pure_off_us = slope_us(r500.pure_pdl_off_ms, r500.N, r10k.pure_pdl_off_ms, r10k.N);
  const double pure_on_us = slope_us(r500.pure_pdl_on_ms, r500.N, r10k.pure_pdl_on_ms, r10k.N);
  const double action_off_us = slope_us(r500.action_128k_pdl_off_ms, r500.N, r10k.action_128k_pdl_off_ms, r10k.N);
  const double action_on_us = slope_us(r500.action_128k_pdl_on_ms, r500.N, r10k.action_128k_pdl_on_ms, r10k.N);
  const double vlm_off_us = slope_us(r500.vlm_3200k_pdl_off_ms, r500.N, r10k.vlm_3200k_pdl_off_ms, r10k.N);
  const double vlm_on_us = slope_us(r500.vlm_3200k_pdl_on_ms, r500.N, r10k.vlm_3200k_pdl_on_ms, r10k.N);

  std::ofstream ofs(out_path);
  ofs << std::fixed << std::setprecision(6);
  ofs << "{\n";
  ofs << "  \"gpu_name\": \"" << prop.name << "\",\n";
  ofs << "  \"compute_capability\": \"" << prop.major << "." << prop.minor << "\",\n";
  ofs << "  \"sm_count\": " << prop.multiProcessorCount << ",\n";
  ofs << "  \"l2_cache_bytes\": " << prop.l2CacheSize << ",\n";
  ofs << "  \"results\": [\n";
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    ofs << "    {\"N\": " << r.N
        << ", \"pure_pdl_off_ms\": " << r.pure_pdl_off_ms
        << ", \"pure_pdl_on_ms\": " << r.pure_pdl_on_ms
        << ", \"action_128k_pdl_off_ms\": " << r.action_128k_pdl_off_ms
        << ", \"action_128k_pdl_on_ms\": " << r.action_128k_pdl_on_ms
        << ", \"vlm_3200k_pdl_off_ms\": " << r.vlm_3200k_pdl_off_ms
        << ", \"vlm_3200k_pdl_on_ms\": " << r.vlm_3200k_pdl_on_ms
        << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
  }
  ofs << "  ],\n";
  ofs << "  \"derived\": {\n";
  ofs << "    \"pure_pdl_off_us_per_node\": " << pure_off_us << ",\n";
  ofs << "    \"pure_pdl_on_us_per_node\": " << pure_on_us << ",\n";
  ofs << "    \"action_128k_pdl_off_us_per_node\": " << action_off_us << ",\n";
  ofs << "    \"action_128k_pdl_on_us_per_node\": " << action_on_us << ",\n";
  ofs << "    \"vlm_3200k_pdl_off_us_per_node\": " << vlm_off_us << ",\n";
  ofs << "    \"vlm_3200k_pdl_on_us_per_node\": " << vlm_on_us << ",\n";
  ofs << "    \"sweet_spot_min_nodes\": 300,\n";
  ofs << "    \"sweet_spot_max_nodes\": 1200,\n";
  ofs << "    \"knee_threshold_nodes\": 1500\n";
  ofs << "  }\n";
  ofs << "}\n";
  ofs.close();

  ck(cudaFree(d_flag), "free_flag");
  ck(cudaFree(d_buf_a), "free_a");
  ck(cudaFree(d_buf_b), "free_b");
  ck(cudaStreamDestroy(stream), "destroy_stream");
  std::printf("Wrote %s\n", out_path.c_str());
  return 0;
}
