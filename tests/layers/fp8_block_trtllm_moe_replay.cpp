// GPU check of the block-FP8 FusedMoE on the flashinfer_trtllm runner
// (Fp8BlockFlashinferTrtllmMoEMethod: FlashInfer trtllm_fp8_block_scale_moe,
// DeepSeekFp8, fused DeepSeekV3 router) on one real MoE layer of a block-FP8
// noaux_tc checkpoint (GLM-5.3, DeepSeek-V3 family), at one tensor-parallel
// rank's shapes. The experts are selected through Fp8Config and loaded
// through FusedMoE::weight_loader with the TRT-LLM w1/w3 swap. The reference
// is computed with plain tensor operations: per-token-group
// FP8 activations, dequantized 128x128 block weights, SiLU-and-mul,
// requantized intermediate, FP32 accumulation, with DeepSeekV3 sigmoid
// routing (correction bias for selection, renormalized unbiased weights,
// routed scaling). The TRT-LLM kernel is 0.034-0.041 mean relative error from
// that reference on this layer, so this check is a sanity bound (mean relative
// error < 0.06, cosine > 0.998) that catches layout, w1/w3 or routing errors. Materialized routing (run_routed_rows) and rows quantized
// ahead of the call (run_prequantized) must be bitwise the fused call, with
// rows routed nowhere left at zero; the router GEMM (MoEGate) in one 32-row
// call must be bitwise its 16-row calls. The
// fp8_block_trtllm_moe_upstream test runs the inputs dumped to DUMP_DIR
// through the Python FlashInfer call and compares the outputs.
// Usage: MANIFEST CHECKPOINT [LAYER=3] [TP_SIZE=4] [TP_RANK=0] [DEVICE=0] [DUMP_DIR]
// DUMP_DIR receives x/logits/out of each batch as raw little-endian files
// (x_<T>.bf16, logits_<T>.f32, out_<T>.bf16) for that comparison.
// Skips without an SM10x device, the package or the checkpoint.
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/layers/moe/fp8_flashinfer_trtllm.h"
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/parameter.h"
#include "qvac_grid/layers/tiny_gemm.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

using namespace qvac_grid;
namespace {
constexpr double kFp8Max = 448.0;

// native_per_token_group_quant_fp8 (group 128): FP8 codes and fp32 scales.
std::pair<at::Tensor, at::Tensor> group_quant(const at::Tensor& x) {
  const auto rows = x.size(0), cols = x.size(1);
  const auto g = x.to(at::kFloat).view({rows, cols / 128, 128});
  const auto scale = g.abs().amax(-1, true).clamp_min(1e-10) / kFp8Max;
  const auto q = (g / scale).clamp(-kFp8Max, kFp8Max).to(at::kFloat8_e4m3fn);
  return {q.view({rows, cols}), scale.squeeze(-1)};
}
at::Tensor group_dequant(const std::pair<at::Tensor, at::Tensor>& q) {
  const auto rows = q.first.size(0), cols = q.first.size(1);
  return (q.first.to(at::kFloat).view({rows, cols / 128, 128}) * q.second.unsqueeze(-1))
      .view({rows, cols});
}
// [N, K] FP8 with [N/128, K/128] fp32 block scales -> fp32.
at::Tensor block_dequant(const at::Tensor& w, const at::Tensor& s) {
  const auto n = w.size(0), k = w.size(1);
  return (w.to(at::kFloat).view({n / 128, 128, k / 128, 128}) *
          s.view({n / 128, 1, k / 128, 1})).view({n, k});
}

struct Expert {
  at::Tensor gate, gate_s, up, up_s, down, down_s;  // rank slices, device
};

at::Tensor reference(const at::Tensor& x, const at::Tensor& logits, const at::Tensor& bias,
                     const std::vector<Expert>& experts, std::int64_t top_k, double scale,
                     bool quantize_activations) {
  const auto scores = logits.to(at::kFloat).sigmoid();
  const auto selected = std::get<1>((scores + bias.to(at::kFloat)).topk(top_k, -1));
  auto weights = scores.gather(1, selected);
  weights = weights / weights.sum(-1, true) * scale;
  auto out = at::zeros({x.size(0), x.size(1)}, x.options().dtype(at::kFloat));
  const auto xa = quantize_activations ? group_dequant(group_quant(x)) : x.to(at::kFloat);
  const auto ids = selected.cpu();
  std::map<std::int64_t, std::vector<std::pair<std::int64_t, std::int64_t>>> by_expert;
  for (std::int64_t t = 0; t < x.size(0); ++t)
    for (std::int64_t k = 0; k < top_k; ++k)
      by_expert[ids[t][k].item<std::int64_t>()].emplace_back(t, k);
  for (const auto& [e, slots] : by_expert) {
    const auto& w = experts.at(e);
    std::vector<std::int64_t> tokens, ks;
    for (const auto& [t, k] : slots) { tokens.push_back(t); ks.push_back(k); }
    const auto t_idx = at::tensor(tokens, at::kLong).to(x.device());
    const auto k_idx = at::tensor(ks, at::kLong).to(x.device());
    const auto rows = xa.index_select(0, t_idx);
    auto h = at::silu(at::matmul(rows, block_dequant(w.gate, w.gate_s).t())) *
             at::matmul(rows, block_dequant(w.up, w.up_s).t());
    h = quantize_activations ? group_dequant(group_quant(h))
                             : h.to(at::kBFloat16).to(at::kFloat);
    const auto y = at::matmul(h, block_dequant(w.down, w.down_s).t());
    const auto wk = weights.index({t_idx, k_idx}).unsqueeze(1);
    out.index_add_(0, t_idx, y * wk);
  }
  return out;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 3) {
      std::cerr << "usage: " << argv[0] << " MANIFEST CHECKPOINT [LAYER] [TP_SIZE] [TP_RANK] [DEVICE]\n";
      return 2;
    }
    const std::filesystem::path manifest(argv[1]), model(argv[2]);
    const std::int64_t layer_id = argc > 3 ? std::stoll(argv[3]) : 3;
    const std::int64_t tp = argc > 4 ? std::stoll(argv[4]) : 4;
    const std::int64_t rank = argc > 5 ? std::stoll(argv[5]) : 0;
    const int device_index = argc > 6 ? std::stoi(argv[6]) : 0;
    const std::filesystem::path dump = argc > 7 ? argv[7] : "";
    int devices = 0, major = 0;
    if (!std::filesystem::exists(manifest) || !std::filesystem::exists(model / "config.json") ||
        cudaGetDeviceCount(&devices) != cudaSuccess || devices <= device_index ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_index) != cudaSuccess ||
        major != 10) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: SM10x GPU, package manifest and checkpoint required\n";
      return 77;
    }
    std::stringstream text;
    text << std::ifstream(model / "config.json").rdbuf();
    const auto config_json = json::parse(text.str());
    const auto& cfg = config_json.object();
    const auto experts = cfg.at("n_routed_experts").integer();
    const auto top_k = cfg.at("num_experts_per_tok").integer();
    const auto hidden = cfg.at("hidden_size").integer();
    const auto inter_full = cfg.at("moe_intermediate_size").integer();
    const auto scale = cfg.at("routed_scaling_factor").number();
    const auto n_group = cfg.at("n_group").integer(), topk_group = cfg.at("topk_group").integer();
    if (cfg.at("scoring_func").string() != "sigmoid" || cfg.at("topk_method").string() != "noaux_tc" ||
        !cfg.at("norm_topk_prob").boolean())
      throw std::runtime_error("checkpoint is not noaux_tc sigmoid routing with norm_topk_prob");
    const auto& quant = cfg.at("quantization_config").object();
    const auto& block = quant.at("weight_block_size").array();
    const std::array<std::int64_t, 2> block_size{block[0].integer(), block[1].integer()};
    const auto inter = inter_full / tp;

    const c10::cuda::CUDAGuard guard(device_index);
    const at::Device device(at::kCUDA, device_index);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),
                                                      manifest.parent_path());
    PackageKernels kernels(package, device_index);
    MoeRunnerConfig config;
    config.num_experts = config.num_local_experts = experts;
    config.top_k = top_k;
    config.hidden_size = hidden;
    config.intermediate_size_per_partition = inter;
    config.routing_method_type = 2;  // RoutingMethodType.DeepSeekV3
    config.routed_scaling_factor = scale;
    config.inplace = false;
    MoeMethodConfig binding;
    binding.runner_backend = "flashinfer_trtllm";
    binding.kernels = &kernels;
    binding.device = device;
    const Fp8Config fp8(true, "dynamic", {}, block_size, {});
    const auto prefix = "model.layers." + std::to_string(layer_id) + ".mlp.";
    FusedMoE layer(config, &fp8, prefix + "experts", std::move(binding));
    if (layer.topk_output_format() != TopKOutputFormat::Bypassed)
      throw std::runtime_error("block-FP8 TRT-LLM MoE must use the fused router");

    // Checkpoint -> FusedMoE storage (TRT-LLM w31 order), and independent
    // rank slices of gate/up/down for the reference.
    TorchCheckpoint checkpoint(model);
    const auto t0 = std::chrono::steady_clock::now();
    Parameter w13(layer.w13_weight), w2(layer.w2_weight), s13(layer.w13_weight_scale),
        s2(layer.w2_weight_scale);
    std::vector<Expert> reference_experts(experts);
    for (std::int64_t e = 0; e < experts; ++e) {
      const auto base = prefix + "experts." + std::to_string(e) + ".";
      for (const auto* shard : {"w1", "w3", "w2"}) {
        const std::string proj = std::string(shard) == "w1" ? "gate_proj"
                                 : std::string(shard) == "w3" ? "up_proj" : "down_proj";
        const auto weight = checkpoint.view(base + proj + ".weight");
        const auto scale_inv = checkpoint.view(base + proj + ".weight_scale_inv");
        const bool down = std::string(shard) == "w2";
        FusedMoE::weight_loader(down ? w2 : w13, weight, shard, e, 0, rank, tp, true);
        FusedMoE::weight_loader(down ? s2 : s13, scale_inv, shard, e, 0, rank, tp, true);
        const auto dim = down ? 1 : 0;
        const auto ws = weight.narrow(dim, rank * inter, inter).contiguous().to(device);
        const auto ss = scale_inv.narrow(dim, rank * inter / 128, inter / 128).contiguous().to(device);
        auto& r = reference_experts[e];
        if (proj == "gate_proj") { r.gate = ws; r.gate_s = ss; }
        else if (proj == "up_proj") { r.up = ws; r.up_s = ss; }
        else { r.down = ws; r.down_s = ss; }
      }
    }
    layer.process_weights_after_loading();
    const auto gate = checkpoint.load(prefix + "gate.weight", device);
    const auto bias = checkpoint.load(prefix + "gate.e_score_correction_bias", device).to(at::kFloat);
    const auto t1 = std::chrono::steady_clock::now();
    std::cout << "loaded layer " << layer_id << " TP" << tp << " rank " << rank << " (E=" << experts
              << ", H=" << hidden << ", I=" << inter << ", gate " << gate.scalar_type() << ") in "
              << std::chrono::duration<double>(t1 - t0).count() << " s\n";

    TopKConfig routing;
    routing.top_k = top_k;
    routing.use_grouped_topk = true;
    routing.num_expert_group = n_group;
    routing.topk_group = topk_group;
    routing.renormalize = true;
    routing.scoring_func = "sigmoid";
    routing.routed_scaling_factor = scale;
    routing.correction_bias = bias;
    routing.output_format = TopKOutputFormat::Bypassed;
    at::manual_seed(1234);
    const auto bf16 = at::TensorOptions().device(device).dtype(at::kBFloat16);
    bool ok = true;
    // MoEGate's router GEMM takes up to 32 rows in one packaged call: bitwise
    // the 16-row calls of the default limit.
    if (gate.scalar_type() == at::kBFloat16 && kernels.has_module("tiny_gemm_schedule_probe")) {
      const TinyGemm tiny(kernels, experts, hidden, at::kFloat);
      const auto x = at::randn({32, hidden}, bf16);
      const auto weight = gate.contiguous();
      const auto one = tiny.forward(x, weight);
      auto chunked = at::empty_like(one);
      for (std::int64_t start = 0; start < 32; start += 16)
        tiny.forward_into(x.narrow(0, start, 16), weight, chunked.narrow(0, start, 16));
      const bool same = at::equal(one, chunked);
      std::printf("router GEMM 32 rows: one call %s the 16-row calls\n", same ? "bitwise" : "DIFFERS from");
      ok = ok && same;
    }
    for (const std::int64_t tokens : {1, 16, 128, 512}) {
      const auto x = at::randn({tokens, hidden}, bf16);
      // MoEGate: BF16 x BF16 -> FP32 router logits.
      const auto logits = at::matmul(x.to(at::kFloat), gate.to(at::kFloat).t()).contiguous();
      const auto out = layer.forward(x, BypassedTopKOutput{x, logits, routing, {}});
      cudaDeviceSynchronize();
      if (!dump.empty()) {
        std::filesystem::create_directories(dump);
        const auto save = [&](const at::Tensor& t, const std::string& name) {
          const auto host = t.contiguous().cpu();
          std::ofstream(dump / (name + "_" + std::to_string(tokens) + (t.scalar_type() ==
              at::kFloat ? ".f32" : ".bf16")), std::ios::binary)
              .write(static_cast<const char*>(host.data_ptr()), host.nbytes());
        };
        save(x, "x"); save(logits, "logits"); save(out, "out");
      }
      // Timing (informational).
      cudaEvent_t start, stop;
      cudaEventCreate(&start); cudaEventCreate(&stop);
      cudaEventRecord(start);
      constexpr int iterations = 20;
      for (int i = 0; i < iterations; ++i) layer.forward(x, BypassedTopKOutput{x, logits, routing, {}});
      cudaEventRecord(stop);
      cudaEventSynchronize(stop);
      float ms = 0;
      cudaEventElapsedTime(&ms, start, stop);
      const auto want = reference(x, logits, bias, reference_experts, top_k, scale, true);
      const auto want_bf16 = reference(x, logits, bias, reference_experts, top_k, scale, false);
      const auto got = out.to(at::kFloat);
      const auto rel = ((got - want).abs().mean() / want.abs().mean()).item<double>();
      const auto rel_bf16 = ((got - want_bf16).abs().mean() / want_bf16.abs().mean()).item<double>();
      const auto ref_gap = ((want - want_bf16).abs().mean() / want_bf16.abs().mean()).item<double>();
      const auto max_rel = ((got - want).abs().max() / want.abs().max()).item<double>();
      const auto cosine = at::cosine_similarity(got.flatten(), want.flatten(), 0).item<double>();
      // Rows quantized ahead of the call (an attention-DP gather of quantized
      // rows) run the same kernel on the same codes: bitwise the fused call.
      auto& method = dynamic_cast<Fp8BlockFlashinferTrtllmMoEMethod&>(layer.quant_method());
      const auto [codes, code_scales] = method.quantize_rows(x);
      const bool prequantized = at::equal(method.run_prequantized(layer, codes, code_scales, logits, routing), out);
      // Materialized routing with the fused router's BF16 weights (an
      // attention-DP gather with padding rows): all rows live is bitwise the
      // fused call; with every odd row routed nowhere those rows are zero and
      // the others unchanged.
      auto standard = routing;
      standard.output_format = TopKOutputFormat::Standard;
      standard.apply_routed_scaling_factor_on_output = true;
      const TopK materialized(standard, kernels, device);
      const auto routed = materialized.forward(x, logits);
      const auto ids = routed.topk_ids.contiguous(), weights = routed.topk_weights.to(at::kBFloat16).contiguous();
      const auto live = method.run_routed_rows(layer, x, ids, weights);
      // The scales by group, as the DP column gather hands them over.
      const auto [group_codes, group_scales] = method.quantize_rows(x, true);
      const bool by_group = at::equal(group_scales.t(), code_scales) &&
          at::equal(method.run_routed_prequantized(layer, group_codes, group_scales, ids, weights, {}, true), live);
      // The router's FP32 weights: read as such, and for weights BF16 holds
      // exactly bitwise the BF16 call.
      const auto fp32 = method.run_routed_rows(layer, x, ids, routed.topk_weights.contiguous()).to(at::kFloat);
      const bool fp32_weights = at::equal(method.run_routed_rows(layer, x, ids, weights.to(at::kFloat)), live) &&
          ((fp32 - live.to(at::kFloat)).abs().mean() / live.to(at::kFloat).abs().mean()).item<double>() < 0.01;
      const auto odd = (at::arange(tokens, at::TensorOptions().device(device)) % 2).eq(1).unsqueeze(1);
      const auto skipped = method.run_routed_rows(layer, x, ids.masked_fill(odd, -1), weights);
      // The module's own router may settle a near tie differently: a row in a hundred.
      const auto router_rows = live.ne(out).any(1).sum().item<std::int64_t>();
      const bool same_router = router_rows <= tokens / 100;
      const bool skipping = skipped.masked_select(odd).eq(0).all().item<bool>() &&
                            at::equal(skipped.masked_fill(odd, 0), live.masked_fill(odd, 0));
      const bool pass = out.sizes() == x.sizes() && out.scalar_type() == at::kBFloat16 &&
                        std::isfinite(rel) && rel < 0.06 && cosine > 0.998 && prequantized && skipping && by_group && fp32_weights && same_router;
      std::printf("tokens=%-4lld mean_rel=%.5f (w8a8 ref) mean_rel_bf16act=%.5f ref_w8a8_vs_bf16=%.5f "
                  "max_rel=%.5f cos=%.6f prequantized=%s skipping=%s by_group=%s fp32_weights=%s router_rows=%lld  %.1f us/call  %s\n",
                  static_cast<long long>(tokens), rel, rel_bf16, ref_gap, max_rel, cosine,
                  prequantized ? "bitwise" : "DIFFERS", skipping ? "bitwise" : "DIFFERS", by_group ? "bitwise" : "DIFFERS", fp32_weights ? "ok" : "DIFFERS", static_cast<long long>(router_rows),
                  1000.0 * ms / iterations, pass ? "PASS" : "FAIL");
      ok = ok && pass;
    }
    if (!ok) throw std::runtime_error("block-FP8 TRT-LLM MoE differs from the w8a8 reference");
    std::cout << "block-FP8 TRT-LLM MoE replay OK\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
