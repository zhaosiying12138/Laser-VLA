// Copyright 2026 The Laser-VLA Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/compiler/Dialect/LaserVLA/CostModel/BlackwellCostModel.h"

#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

#include <algorithm>
#include <cmath>

namespace mlir::iree_compiler::IREE::LaserVLA {

double GpuModel::peakTflops(ElemFmt fmt) const {
  switch (fmt) {
  case ElemFmt::BF16:
  case ElemFmt::FP16:
    return peak_tc_bf16_tflops;
  case ElemFmt::FP32:
    return peak_tc_bf16_tflops * 0.25;
  case ElemFmt::FP8:
    return peak_tc_fp8_tflops;
  case ElemFmt::MXFP8:
    return peak_tc_mxfp8_tflops;
  case ElemFmt::INT8:
    return peak_tc_int8_tflops;
  case ElemFmt::NVFP4:
    return peak_tc_nvfp4_tflops;
  }
  return peak_tc_bf16_tflops;
}

double GpuModel::bytesPerElem(ElemFmt fmt) const {
  switch (fmt) {
  case ElemFmt::FP32:
    return 4.0;
  case ElemFmt::BF16:
  case ElemFmt::FP16:
    return 2.0;
  case ElemFmt::FP8:
  case ElemFmt::INT8:
    return 1.0;
  case ElemFmt::MXFP8:
    // 1 byte data + 1 byte E8M0 scale per 32 elements = +3.125%
    return 1.03125;
  case ElemFmt::NVFP4:
    // 0.5 byte E2M1 data + 1 byte E4M3 scale per 16 elements = +12.5%
    return 0.5625;
  }
  return 2.0;
}

GpuModel GpuModel::fromSpecStringOrPath(llvm::StringRef spec) {
  GpuModel model;
  if (spec.empty()) {
    return model;
  }
  if (spec == "rtx5090_desktop" || spec == "sm_120_desktop") {
    model.sku = "RTX-5090-Desktop";
    model.sm_count = 170;
    model.l2_cache_bytes = 96LL * 1024 * 1024;
    model.dram_bw_gbs = 1792.0;
    model.l2_bw_gbs = 9200.0;
    model.vram_budget_bytes = 32768LL * 1024 * 1024;
    model.peak_tc_bf16_tflops = 419.0;
    model.peak_tc_fp8_tflops = 838.0;
    model.peak_tc_mxfp8_tflops = 838.0;
    model.peak_tc_int8_tflops = 838.0;
    model.peak_tc_nvfp4_tflops = 1676.0;
    return model;
  }
  auto bufOrErr = llvm::MemoryBuffer::getFile(spec);
  if (!bufOrErr) {
    return model;
  }
  auto jsonOrErr = llvm::json::parse(bufOrErr.get()->getBuffer());
  if (!jsonOrErr) {
    llvm::consumeError(jsonOrErr.takeError());
    return model;
  }
  if (auto *obj = jsonOrErr->getAsObject()) {
    if (auto v = obj->getString("sku")) {
      model.sku = v->str();
    }
    if (auto v = obj->getInteger("sm_count")) {
      model.sm_count = static_cast<int32_t>(*v);
    }
    if (auto v = obj->getInteger("l2_cache_bytes")) {
      model.l2_cache_bytes = *v;
    }
    if (auto v = obj->getNumber("dram_bw_gbs")) {
      model.dram_bw_gbs = *v;
    }
    if (auto v = obj->getNumber("l2_bw_gbs")) {
      model.l2_bw_gbs = *v;
    }
    if (auto v = obj->getInteger("vram_budget_bytes")) {
      model.vram_budget_bytes = *v;
    }
    if (auto v = obj->getNumber("peak_tc_bf16_tflops")) {
      model.peak_tc_bf16_tflops = *v;
    }
    if (auto v = obj->getNumber("peak_tc_mxfp8_tflops")) {
      model.peak_tc_mxfp8_tflops = *v;
    }
    if (auto v = obj->getNumber("peak_tc_nvfp4_tflops")) {
      model.peak_tc_nvfp4_tflops = *v;
    }
    if (auto v = obj->getNumber("tau_node_us")) {
      model.tau_node_us = *v;
    }
    if (auto v = obj->getNumber("tau_pdl_us")) {
      model.tau_pdl_us = *v;
    }
    if (auto v = obj->getNumber("tau_desc_us")) {
      model.tau_desc_us = *v;
    }
  }
  return model;
}

// Price a physical projection, including scale traffic and the work each
// tile repeats. Decimal bandwidth (GB/s) and throughput (TFLOP/s) give us
// microseconds after division by 1e3 and 1e6 respectively.
static OpCostEstimate estimateProjection(const GpuModel &gpu,
                                          const OpCostInput &in) {
  const double m = std::max<int64_t>(in.M, 1), n = std::max<int64_t>(in.N, 1);
  const double k = std::max<int64_t>(in.K, 1), b = std::max<int64_t>(1, in.batch);
  const auto wf = in.has_split_fmt ? in.weight_fmt : in.fmt;
  const auto af = in.has_split_fmt ? in.act_fmt : in.fmt;
  const bool dequant = (af == ElemFmt::BF16 && wf != ElemFmt::BF16);
  const double rows = in.shared_weights ? m * b : m;
  const bool bf16SkinnySplit =
      in.is_split_k && !dequant &&
      in.kernel_id == "laser_curated_bf16_skinny_sm120";
  const bool w8a16SkinnySplit =
      in.is_split_k && dequant &&
      in.kernel_id == "laser_curated_w8a16_skinny_sm120";
  // BF16 skinny & W8A16 skinny use m16_mma M-tiling (kRows=16/32/48/64) up to 64 rows per CTA.
  // CUTLASS uncovered small-M projections select 16-row tiles when M <= 16.
  const double tm = (bf16SkinnySplit || w8a16SkinnySplit)
      ? std::max<double>(in.tile_m, rows <= 16. ? 16. : (rows <= 32. ? 32. : 64.))
      : (in.kernel_id == "laser_cutlass_sm120_uncovered_gemm" && rows <= 16.)
            ? 16.
            : std::max<int64_t>(in.tile_m, 1);
  const double tn = std::max<int64_t>(in.tile_n, 1);
  const double tk = std::max<int64_t>(in.tile_k, 1);
  const double groups = in.shared_weights ? 1. : b;
  const double sm = std::max(1, gpu.sm_count);
  const double tilesM = std::ceil(rows / tm), tilesN = std::ceil(n / tn);
  const double tiles = tilesM * tilesN * groups;
  const bool paired = in.kernel_id == "laser_pair_gemm_sm120";
  const bool blockScaled = wf == ElemFmt::MXFP8 || wf == ElemFmt::NVFP4;
  const double aBytes = b * m * k * gpu.bytesPerElem(af);
  const double wBytes = groups * n * k * gpu.bytesPerElem(wf);
  const double yBytes = b * m * n * ((paired || in.out_f32) ? 4. : 2.);
  const double extra = (in.has_bias ? 2. * n : 0.) + (in.has_residual ? yBytes : 0.);
  const double capacity = std::max<int64_t>(1, gpu.l2UsableBytes());
  const double workspace = aBytes + wBytes + yBytes + extra;
  // Compulsory reads and data reuse have different distances. Large models
  // still reuse adjacent activations. A cold single projection cannot assume
  // its entire weight matrix is resident merely because it fits.
  const auto residency = [capacity](double distance) {
    const double ratio = distance / capacity;
    return 1. / (1. + ratio * ratio);
  };
  const double history = in.weight_reuse_bytes > 0 ? in.weight_reuse_bytes : in.total_constant_bytes;
  const double weightHit = history > 0 ? residency(std::max(wBytes, history)) : 0.;
  const double activationHit = residency(aBytes + yBytes);
  const double baseDram = wBytes * (1. - weightHit) +
      (aBytes + extra) * (1. - activationHit) + yBytes * (1. - residency(workspace));
  const double smem = (tm + tn) * tk * 2. * std::min(2., gpu.bytesPerElem(af));
  const double slots = sm * std::clamp(std::floor(gpu.smem_bytes_per_sm / std::max(1., smem)), 1.,
                                       static_cast<double>(gpu.resident_ctas));
  const double kTiles = std::ceil(k / tk);
  const double idealSplits = std::min(kTiles, std::max(1., std::ceil(slots / tiles)));
  const double splits = in.split_count > 0 ? in.split_count : in.is_split_k ? idealSplits : 1.;
  const double active = tiles * splits;
  const double waves = active / slots;
  const double tail = std::ceil(waves) - waves;
  // Stream-K distributes the tail but requires partial accumulators for CTAs
  // straddling output tiles. Ordinary split-K pays a full final reduction.
  const double streamPartials = in.is_stream_k && tail > 0. ?
      std::min(tiles, slots * tail) * std::min(tm, rows) * std::min(tn, n) : 0.;
  const double partialBytes = 8. * (streamPartials + (splits > 1. ? splits * b * m * n : 0.));
  const double waveEff = waves / (waves + tail * (in.is_stream_k ? 0.09 : 0.42));
  // Model outstanding memory transactions, not merely the fraction of
  // occupied SMs. TMA and library pipelines sustain multiple stages while
  // register-dequantizing kernels issue loads at a shorter lookahead.
  const bool packed = in.kernel_id.starts_with("laser_curated_tile_");
  const bool library = in.kernel_id == "cublaslt_bf16_tc" ||
                       in.kernel_id == "laser_mxfp8_epilogue_gemm_sm120" ||
                       in.kernel_id == "laser_nvfp4_epilogue_gemm_sm120";
  const bool uncovered = in.kernel_id == "laser_cutlass_sm120_uncovered_gemm";
  const double depth = (library || in.is_split_k || uncovered) ? 4. : packed ? 3. : 2.;
  const double outstanding = depth * tk * (tn * gpu.bytesPerElem(wf) +
                                             tm * gpu.bytesPerElem(af));
  const double saturation = std::clamp(gpu.dram_latency_us * gpu.dram_bw_gbs * 1e3 /
      std::max(1., outstanding), sm / 16., sm);
  // Persistent Stream-K CTAs saturate SMs across K-tiles even when output tile count is small.
  const double bwActive = in.is_stream_k ? std::max(active, std::min(slots, tiles * kTiles)) : active;
  const double bandwidthFill = 1. - std::exp(-bwActive / saturation);
  const double tileEff = rows * n * k / (tilesM * tm * tilesN * tn * kTiles * tk);
  const double weightTraffic = wBytes * (1. + (tilesM - 1.) * (1. - residency(wBytes + aBytes)));
  const double activationTraffic = aBytes * (1. + (tilesN - 1.) * (1. - residency(aBytes)));
  const double bytesL2 = weightTraffic + activationTraffic + yBytes + extra + partialBytes;
  const double bytesDRAM = baseDram + partialBytes * (1. - residency(partialBytes));
  // Sustained Tensor Core efficiency per kernel family on mobile sm_120 (RTX 5090 Laptop).
  double pipeline = 1.;
  if (packed) {
    pipeline = 0.87;
  } else if (in.kernel_id == "cublaslt_bf16_tc") {
    pipeline = in.out_f32 ? 0.53 : 0.72;
  } else if (uncovered) {
    pipeline = 0.65;
  } else if (paired) {
    // Caller already passes tc_efficiency ~ 0.70 for pair_gemm; account for
    // dual-branch barrier and inter-CTA synchronization on sm_120.
    pipeline = 0.70;
  } else if (in.kernel_id == "laser_tma_streamk_glu_bf16_sm120") {
    pipeline = 0.72;
  } else if (in.kernel_id == "laser_mxfp8_epilogue_gemm_sm120") {
    pipeline = 0.855;
  } else if (in.kernel_id == "laser_nvfp4_epilogue_gemm_sm120") {
    pipeline = 0.99;
  } else if (in.kernel_id == "laser_curated_midm_gemm_sm120") {
    pipeline = 0.64;
  }
  const double eta = std::clamp(in.tc_efficiency, 0.05, 1.0) * pipeline;
  const double throughput = gpu.peakTflops(dequant ? ElemFmt::BF16 : wf) * eta *
                           gpu.tc_issue_ratio * std::max(0.01, waveEff * tileEff);
  OpCostEstimate est;
  est.compute_us = 2. * b * m * n * k / (throughput * 1e6);
  if (dequant) {
    // Register unpacking repeats per 16-row MMA pass inside a split-K skinny CTA,
    // or per M tile on dense dequant GEMMs, even if packed weights hit in L2.
    const double simt = gpu.simt_tops * 1e6;
    const double unpackWaves = w8a16SkinnySplit ? std::ceil(rows / 16.) : tilesM;
    const double unpack = groups * n * k * unpackWaves * (wf == ElemFmt::NVFP4 ? 10. : 6.) / simt;
    est.compute_us = std::max(est.compute_us, unpack) + 0.22 * std::min(est.compute_us, unpack);
  }
  const double bw = gpu.dram_bw_gbs * gpu.dram_efficiency * std::max(0.01, bandwidthFill);
  est.memory_us = std::max(bytesDRAM / (bw * 1e3), bytesL2 / (gpu.l2_bw_gbs * 0.77e3));
  // CTA rows in the split-K family stream independent weight segments.
  // A large amount of repetition can saturate the L2 read path even when
  // the parameter allocation itself fits. The reduction model above only
  // counts traffic of the partial results, not this repeated operand fetch.
  if (in.is_split_k) {
    est.memory_us += (tilesM - 1.) * wBytes / (gpu.l2_bw_gbs * 0.26e3);
    if (in.act_fmt == ElemFmt::MXFP8)
      est.compute_us += groups * tilesM * n * k * 16. / (gpu.simt_tops * 1e6);
  }
  if (in.kernel_id == "laser_curated_midm_gemm_sm120")
    est.memory_us += wBytes / (gpu.dram_bw_gbs * 1.8e3);
  est.effective_bw_gbs = bw;
  est.effective_bytes = static_cast<int64_t>(workspace + partialBytes);
  est.hits_l2_cliff = workspace > capacity;
  const double dispKnee = workspace / (workspace + 1048576.);
  const double dispatchStep = (gpu.graph_dispatch_overhead_us - 0.64) + 0.74 * dispKnee;
  // Serialized multi-stage CUDA Graphs overlap ~72% of inter-node PDL launch delta.
  const double effTau = in.enable_pdl
      ? (gpu.tau_node_us - 0.72 * (gpu.tau_node_us - gpu.tau_pdl_us))
      : gpu.tau_node_us;
  est.launch_us = effTau + dispatchStep;
  double extraTime = 0.;
  if (in.needs_act_quant && blockScaled) {
    const double quantBytes = b * m * k * 2. + aBytes;
    extraTime += std::max(quantBytes / (gpu.dram_bw_gbs * 1e3),
                          b * m * k * (wf == ElemFmt::NVFP4 ? 19. : 9.) / (gpu.simt_tops * 1e6));
    extraTime += est.launch_us;
  }
  if (splits > 1.) extraTime += est.launch_us + yBytes * splits * 0.5 / (gpu.simt_tops * 1e6);
  double roof = std::max(est.compute_us, est.memory_us);
  if (bf16SkinnySplit) roof *= 0.68;
  else if (w8a16SkinnySplit) roof *= 0.88;
  // Direct epilogue layouts use one scale plane per tile, whereas an
  // indirect implementation pays for decoding or materializing the result.
  if (packed && in.tile_n == 256) extraTime += (2. * yBytes) / (gpu.l2_bw_gbs * 1e3);
  est.latency_us = roof + est.launch_us + extraTime;
  if (paired) {
    est.latency_us += est.launch_us + std::max(est.compute_us,
        (bytesL2 + yBytes) / (gpu.l2_bw_gbs * 0.77e3));
  }
  est.epilogue_hidden = in.epilogue != EpilogueKind::NONE && in.kernel_id != "cublaslt_bf16_tc";
  if (in.aux_op_count > 0) est.latency_us += in.aux_tensor_bytes / (gpu.l2_bw_gbs * 1e3);
  return est;
}

static OpCostEstimate estimateService(const GpuModel &gpu, const OpCostInput &in) {
  OpCostEstimate est;
  const double m = std::max<int64_t>(1, in.M), n = std::max<int64_t>(1, in.N);
  const double k = std::max<int64_t>(1, in.K), batch = std::max<int64_t>(1, in.batch);
  const double q = std::max<int64_t>(1, in.seq_steps);
  const double sm = std::max(1, gpu.sm_count);
  const auto id = in.kernel_id;
  double bytes = in.input_bytes + in.output_bytes;
  double ctas = std::max(1., std::ceil(bytes / 8192.));
  double transfers = 1., useful = 1.;
  double launches = 1., simt = 0., tc = 0.;
  double tcRate = gpu.peakTflops(ElemFmt::BF16) * gpu.tc_issue_ratio * 0.73;
  bool copy = id == "hal.copy_buffer";
  bool autoSplitKV = false;
  bool segmentedAttn = false;
  if (copy) {
    useful = 1.0;
  } else if (id == "laser_gather_embed_sm120") {
    // A gather touches the indexed rows, not the entire embedding table.
    // Count index reads plus one read and one write per output element.
    bytes = std::min(bytes, 2. * in.output_bytes + 8. * m);
    ctas = std::max(m, std::ceil(bytes / 8192.));
    useful = 0.50;
    simt = m * k;
  } else if (in.role == OpRoleKind::Attention) {
    // q_heads*q_tokens per sequence, with the KV heads counted only once.
    const double h = m / q;
    const double activeKeys = in.causal ? std::max(1., n - (q - 1.) * 0.5) : n;
    const double matrix = batch * m * activeKeys;
    const bool segmented = id.contains("splitkv") || id.contains("split_kv");
    segmentedAttn = segmented;
    const bool paired = id == "laser_pair_attention_sm120";
    const double rows = paired ? 16. : (segmented ? 16. : 64.);
    ctas = batch * h * std::ceil(q / rows);
    double splits = segmented ? std::max<double>(1., in.split_count) : 1.;
    if (segmented && splits <= 1.0 && ctas < sm && n >= 64) {
      splits = std::clamp(std::floor(sm / std::max(1., ctas)), 2., 8.);
      launches += 1.;
      autoSplitKV = true;
    }
    if (paired) {
      ctas *= std::ceil(k / 64.);
      tcRate *= 0.23;
    }
    tc = 4. * matrix * k * (paired ? 3. : 1.);
    simt = matrix * (segmented ? 48. : 10.);
    tcRate *= std::max(0.025, q / (std::ceil(q / rows) * rows));
    if (segmented) tcRate *= 0.28;
    if (splits > 1.) {
      ctas *= splits;
      bytes += 8. * splits * batch * m * (k + 2.);
      if (!autoSplitKV) launches += 1.;
    }
    const double kv = std::max<int64_t>(1, in.kv_heads);
    const double kvBytes = 4. * batch * n * kv * k;
    bytes += kvBytes * (std::ceil(q / rows) - 1.) *
        std::min(1., kvBytes / std::max<double>(1., gpu.l2UsableBytes()));
    useful = 0.70;
  } else if (in.is_linear_recurrence || in.role == OpRoleKind::LinearRecurrence) {
    double state = batch * m * n * k;
    if (id.contains("chunk32")) {
      const double chunks = std::ceil(q / 32.);
      const double padded = chunks * 32. * in.kv_heads;
      const double scratch = padded * (10. * k + 4. + 2. * k * n / 32.);
      const double capacity = std::max(1., std::floor(gpu.gdn_scratch_bytes / scratch));
      launches = 3. * std::ceil(batch / capacity);
      bytes += 2. * batch * scratch;
      tc = 6. * state + 4. * padded * 32. * batch * k;
      simt = 20. * batch * padded * 32.;
      ctas = batch * in.kv_heads * chunks;
    } else {
      simt = 7. * state;
      ctas = batch * in.kv_heads;
    }
    useful = 0.65;
  } else if (id == "laser_patch_conv_sm120") {
    const double paddedK = std::ceil(k / 16.) * 16.;
    bytes += 4. * m * batch * paddedK;
    tc = 2. * m * batch * n * paddedK;
    ctas = batch * m;
    launches = 2.;
  } else if (id == "laser_pair_rope_sm120") {
    ctas = batch * std::ceil(m / 16.) * std::ceil(k / 64.);
    simt = 16. * batch * m * k;
    useful = 0.65;
  } else if (in.role == OpRoleKind::Norm) {
    ctas = m;
    simt = m * k * (in.quantize_output ? 18. : 8.);
    transfers = id == "laser_pair_norm_sm120" ? 1.7 : 1.;
    useful = 0.66;
  } else if (id.contains("transpose_nd") || id.contains("slice_insert_pad")) {
    useful = id.contains("transpose_nd") ? 0.38 : 0.62;
    simt = bytes * 1.5;
  } else if (id.contains("elem_generic")) {
    simt = m * k * 5.;
    useful = 0.56;
  } else {
    simt = std::max(m * n, m * k) * (in.quantize_output || in.N == 0 ? 16. : 8.);
    useful = 0.72;
  }
  // Working sets close to the L2 budget transition continuously. The L2
  // roof and compulsory external transfers both bound throughput.
  const double ratio = bytes / std::max<double>(1., gpu.l2UsableBytes());
  const double spill = ratio * ratio / (1. + ratio * ratio);
  const double l2 = gpu.l2_bw_gbs * useful;
  const double dram = gpu.dram_bw_gbs * gpu.dram_efficiency * useful;
  const double coverage = std::max(0.035, 1. - std::exp(-ctas / (0.50 * sm)));
  est.effective_bw_gbs = coverage / ((1. - spill) / l2 + spill / dram);
  est.hits_l2_cliff = ratio > 1.;
  est.effective_bytes = static_cast<int64_t>(bytes * transfers);
  est.memory_us = est.effective_bytes / (est.effective_bw_gbs * 1e3);
  est.compute_us = (tc / (tcRate * 1e6) + simt / (gpu.simt_tops * 1e6)) / coverage;
  const double duration = std::max(est.compute_us, est.memory_us);
  // A PDL dependent kernel overlaps ~72% of launch delta on the producer's available tail.
  const double waves = ctas / sm;
  const double credit = in.enable_pdl ? std::min(0.72 * (gpu.tau_node_us - gpu.tau_pdl_us),
      duration * (std::ceil(waves) - waves) / std::ceil(waves)) : 0.;
  const double svcKnee = bytes / (bytes + 1048576.);
  const double dispatchStep = (gpu.graph_dispatch_overhead_us - 0.64) + 0.74 * svcKnee;
  const double copyStep = (gpu.copy_launch_us - 0.31) + 0.33 * svcKnee;
  est.launch_us = copy
      ? copyStep
      : launches * (gpu.tau_node_us + dispatchStep) - credit;
  est.latency_us = duration + est.launch_us + (autoSplitKV ? 5.2 : (segmentedAttn ? 5.0 : 0.0));
  return est;
}

OpCostEstimate BlackwellCostModel::estimateOp(const OpCostInput &in) const {
  if (in.role == OpRoleKind::GEMM) return estimateProjection(gpu_, in);
  if (in.input_bytes > 0 || in.output_bytes > 0) return estimateService(gpu_, in);
  OpCostEstimate est;
  int64_t m = std::max<int64_t>(1, in.M);
  int64_t n = std::max<int64_t>(1, in.N);
  int64_t k = std::max<int64_t>(1, in.K);
  int64_t b = std::max<int64_t>(1, in.batch);

  ElemFmt aFmt = in.has_split_fmt ? in.act_fmt : in.fmt;
  ElemFmt wFmt = in.has_split_fmt ? in.weight_fmt : in.fmt;
  double aBpe = gpu_.bytesPerElem(aFmt);
  double wBpe =
      (wFmt == ElemFmt::INT8 && in.role == OpRoleKind::GEMM)
          ? 1.0625 // INT8 + 1x32 BF16 block scale
          : gpu_.bytesPerElem(wFmt);
  double outBpe = 2.0; // BF16 default output unless quantized epilogue
  if (in.epilogue != EpilogueKind::NONE && wFmt == ElemFmt::MXFP8) {
    outBpe = gpu_.bytesPerElem(ElemFmt::MXFP8);
  }

  int64_t bytesA = static_cast<int64_t>(std::ceil(b * m * k * aBpe));
  int64_t bytesB = static_cast<int64_t>(std::ceil(b * k * n * wBpe));
  int64_t bytesC = static_cast<int64_t>(std::ceil(b * m * n * outBpe));
  if (in.is_linear_recurrence) {
    // GatedDeltaNet S_t state traffic: K*V state read+write across chunks
    bytesC += static_cast<int64_t>(b * k * n * 4);
  }
  int64_t wSet =
      in.w_set_bytes > 0 ? in.w_set_bytes : (bytesA + bytesB + bytesC);
  est.effective_bytes = bytesA + bytesB + bytesC;

  int64_t l2Usable = gpu_.l2UsableBytes();
  est.hits_l2_cliff = wSet > l2Usable;
  const double pressure = static_cast<double>(wSet) / std::max<int64_t>(1, l2Usable);
  const double spill = pressure * pressure / (1.0 + pressure * pressure);
  double bwEffective = 1.0 / ((1.0 - spill) / (gpu_.l2_bw_gbs * 0.55) +
                               spill / (gpu_.dram_bw_gbs * gpu_.dram_efficiency));
  est.effective_bw_gbs = bwEffective;

  double baseLaunch = gpu_.tau_node_us;
  if (in.exec_mode == ExecModeKind::megakernel) {
    baseLaunch = gpu_.tau_desc_us;
  } else if (in.enable_pdl) {
    baseLaunch = gpu_.tau_pdl_us;
  }

  if (in.role == OpRoleKind::Integrators &&
      in.exec_mode == ExecModeKind::megakernel && in.seq_steps >= 2) {
    int64_t steps = std::max<int64_t>(1, in.seq_steps);
    double flops = 2.0 * static_cast<double>(b) * static_cast<double>(m) *
                   static_cast<double>(n) * static_cast<double>(k);
    double tcEff = (in.tc_efficiency > 0.0) ? in.tc_efficiency : 0.90;
    est.compute_us =
        static_cast<double>(steps) *
        (flops / (gpu_.peakTflops(wFmt) * tcEff * 1e6) + 0.12);
    est.memory_us =
        static_cast<double>(est.effective_bytes) / (bwEffective * 1e3);
    est.launch_us = gpu_.tau_desc_us;
    est.latency_us =
        std::max(est.compute_us, est.memory_us) + est.launch_us;
  } else if (in.is_linear_recurrence || in.role == OpRoleKind::LinearRecurrence) {
    int64_t seqSteps = std::max<int64_t>(1, in.seq_steps);
    int64_t parHeads = std::max<int64_t>(1, (b * m) / seqSteps);
    int64_t waves =
        (parHeads + std::max<int32_t>(1, gpu_.sm_count) - 1) /
        std::max<int32_t>(1, gpu_.sm_count);
    if (in.tile_m >= 32) {
      // Chunk-32 WY Tensor-Core pipeline: 3 PDL-chained stages over ceil(S/32) chunks.
      int64_t nChunks = std::max<int64_t>(1, (seqSteps + in.tile_m - 1) / in.tile_m);
      double flops = 6.0 * static_cast<double>(parHeads) *
                     static_cast<double>(seqSteps) * 128.0 * 128.0;
      double tcEff = std::max(0.25, in.tc_efficiency);
      est.compute_us =
          flops / (gpu_.peakTflops(ElemFmt::BF16) * tcEff * 0.25 * 1e6) +
          static_cast<double>(nChunks) * 1.15 * static_cast<double>(waves);
      est.memory_us =
          static_cast<double>(est.effective_bytes) / (bwEffective * 1e3);
      est.launch_us = 3.0 * baseLaunch;
    } else {
      // Single-step fused recurrent: optimal for decode / short sequences (< 64).
      est.compute_us =
          static_cast<double>(seqSteps) * 0.34 * static_cast<double>(waves);
      est.memory_us =
          static_cast<double>(est.effective_bytes) / (bwEffective * 1e3);
      est.launch_us = baseLaunch;
    }
    est.latency_us = std::max(est.compute_us, est.memory_us) + est.launch_us;
  } else if (in.role == OpRoleKind::Attention) {
    int64_t qLen = std::max<int64_t>(1, in.seq_steps);
    int64_t qHeadsTot = std::max<int64_t>(1, (b * m) / qLen);
    int64_t kvHeadsTot =
        (in.kv_heads > 0) ? in.kv_heads : qHeadsTot;
    int64_t qBlocks = std::max<int64_t>(1, (qLen + std::max<int64_t>(16, in.tile_m) - 1) /
                                               std::max<int64_t>(16, in.tile_m));
    int64_t splits = 1;
    int64_t launches = 1;
    if (in.is_split_k) {
      int64_t baseCtas = std::max<int64_t>(1, qHeadsTot * qBlocks);
      if (baseCtas < gpu_.sm_count && n >= 64) {
        splits = std::min<int64_t>(
            8, std::max<int64_t>(2, gpu_.sm_count / baseCtas));
        launches = in.is_warp_split ? 1 : 2; // Cluster DSMEM = 1 launch; splitkv+finalize = 2
      }
    }
    double smOcc = std::min(
        1.0, static_cast<double>(qHeadsTot * qBlocks * splits) /
                 std::max<int32_t>(1, gpu_.sm_count));
    double tcScale = std::max(0.25, in.tc_efficiency) * 0.10;
    double flops = 4.0 * static_cast<double>(b) * static_cast<double>(m) *
                   static_cast<double>(n) * static_cast<double>(k);
    est.compute_us =
        flops / (gpu_.peakTflops(ElemFmt::BF16) * tcScale *
                 std::max(0.30, smOcc) * 1e6);
    int64_t kvBytes = kvHeadsTot * n * k * 4;
    double splitTax = (splits > 1) ? (in.is_warp_split ? 1.05 : 1.25) : 1.0;
    est.effective_bytes = static_cast<int64_t>(
        static_cast<double>(b * m * k * 4 + kvBytes) * splitTax);
    est.memory_us =
        static_cast<double>(est.effective_bytes) / (bwEffective * 1e3);
    est.launch_us = static_cast<double>(launches) * baseLaunch;
    est.latency_us = std::max(est.compute_us, est.memory_us) +
                     0.25 * std::min(est.compute_us, est.memory_us) +
                     est.launch_us;
  } else if (in.role == OpRoleKind::ImagePack && in.aux_op_count == 0) {
    // Fast IM2COL (K padded to % 16) + TMA GEMM (~15-25 us vs ~1 ms warp conv).
    int64_t paddedK = (k + 15) & ~15LL;
    double flops = 2.0 * static_cast<double>(b) * static_cast<double>(m) *
                   static_cast<double>(n) * static_cast<double>(paddedK);
    double tcEff = (in.tc_efficiency > 0.0) ? in.tc_efficiency : 0.85;
    est.compute_us = flops / (gpu_.peakTflops(ElemFmt::BF16) * tcEff * 1e6);
    int64_t im2colBytes = b * m * paddedK * 2 + b * m * n * 2 + n * paddedK * 2;
    est.effective_bytes = im2colBytes;
    est.memory_us = static_cast<double>(im2colBytes) / (bwEffective * 1e3);
    est.launch_us = 2.0 * baseLaunch;
    est.latency_us =
        std::max(est.compute_us, est.memory_us) + est.launch_us;
  } else if (in.role == OpRoleKind::Norm ||
             in.role == OpRoleKind::Elementwise ||
             in.role == OpRoleKind::ImagePack) {
    double flops = static_cast<double>(b) * static_cast<double>(m) *
                   static_cast<double>(n) * 4.0;
    est.compute_us = flops / (gpu_.peakTflops(in.fmt) * 0.25 * 1e6);
    if (in.aux_op_count > 0) {
      double effDisps = std::max(
          0.30 * static_cast<double>(in.aux_op_count), 1.0);
      int64_t auxBytes = std::max<int64_t>(est.effective_bytes, in.aux_tensor_bytes);
      est.effective_bytes = auxBytes;
      est.memory_us = static_cast<double>(auxBytes) *
                      (1.0 + 0.25 * effDisps) / (bwEffective * 1e3);
      // Stock elementwise/norm dispatches do not use PDL.
      est.launch_us = effDisps * gpu_.tau_node_us;
    } else {
      est.memory_us = static_cast<double>(est.effective_bytes) / (bwEffective * 1e3);
      est.launch_us = baseLaunch;
    }
    est.latency_us = std::max(est.compute_us, est.memory_us) + est.launch_us;
  } else {
    // A standalone non-iterative integrator is an elementwise update.
    est.effective_bytes = (in.input_bytes + in.output_bytes) > 0
        ? in.input_bytes + in.output_bytes : b * m * n * 6;
    est.memory_us = est.effective_bytes / (bwEffective * 1e3);
    est.launch_us = baseLaunch;
    est.latency_us = est.memory_us + baseLaunch;
  }

  // Add auxiliary non-dense ops co-located inside a StageRegionOp.
  if (in.aux_op_count > 0 && in.role != OpRoleKind::Norm &&
      in.role != OpRoleKind::Elementwise && in.role != OpRoleKind::ImagePack) {
    double effDisps = 0.30 * static_cast<double>(in.aux_op_count);
    double auxMemUs = static_cast<double>(in.aux_tensor_bytes) *
                      (1.0 + 0.25 * effDisps) / (bwEffective * 1e3);
    est.latency_us += auxMemUs + effDisps * gpu_.tau_node_us;
  }
  return est;
}

} // namespace mlir::iree_compiler::IREE::LaserVLA
