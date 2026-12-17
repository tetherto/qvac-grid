// GPU check of the shared UnquantizedFusedMoEMethod on the flashinfer_trtllm
// runner (FlashInfer trtllm_bf16_moe, fused DeepSeekV3 router, BF16 block
// layout) against an ATen reference of the same routing and SwiGLU experts.
// This runner gets no gemm1 clamp, so the reference has none.
// Usage: MANIFEST (an SM10x package with the trtllm_fused_moe recipe).
// Skips without an SM10x device or the package.
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/layers/moe/unquantized.h"
#include "qvac_grid/kernels/package_kernels.h"

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <filesystem>
#include <iostream>

using namespace qvac_grid;
namespace {
at::Tensor reference(const at::Tensor& x, const at::Tensor& logits, const at::Tensor& bias,
    const at::Tensor& gate, const at::Tensor& up, const at::Tensor& down, std::int64_t top_k,
    double scale) {
  // DeepSeekV3 routing with one group: select on sigmoid + bias, weight by
  // the selected sigmoid scores, renormalize, then routed scaling.
  const auto scores = logits.to(at::kFloat).sigmoid();
  const auto selected = std::get<1>((scores + bias.to(at::kFloat)).topk(top_k, -1));
  auto weights = scores.gather(1, selected);
  weights = weights / weights.sum(-1, true) * scale;
  auto out = at::zeros({x.size(0), x.size(1)}, x.options().dtype(at::kFloat));
  const auto xf = x.to(at::kFloat);
  for (std::int64_t t = 0; t < x.size(0); ++t)
    for (std::int64_t k = 0; k < top_k; ++k) {
      const auto e = selected[t][k].item<std::int64_t>();
      const auto row = xf[t].unsqueeze(0);
      auto h = at::silu(at::matmul(row, gate[e].to(at::kFloat).t())) *
               at::matmul(row, up[e].to(at::kFloat).t());
      h = h.to(at::kBFloat16).to(at::kFloat);
      out[t] += weights[t][k] * at::matmul(h, down[e].to(at::kFloat).t()).squeeze(0);
    }
  return out;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    int devices = 0, major = 0;
    if (argc != 2 || !std::filesystem::exists(argv[1]) ||
        cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess ||
        major != 10) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: SM10x GPU and package manifest required\n";
      return 77;
    }
    const c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    const std::filesystem::path manifest(argv[1]);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),
                                                      manifest.parent_path());
    PackageKernels kernels(package, 0);
    const std::int64_t experts = 288, top_k = 8, hidden = 512, inter = 256;
    const double scale = 2.5;
    MoeRunnerConfig config;
    config.num_experts = config.num_local_experts = experts;
    config.top_k = top_k;
    config.hidden_size = hidden;
    config.intermediate_size_per_partition = inter;
    config.routing_method_type = 2;  // DeepSeekV3
    config.routed_scaling_factor = scale;
    config.inplace = false;
    MoeMethodConfig binding;
    binding.runner_backend = "flashinfer_trtllm";
    binding.kernels = &kernels;
    binding.device = device;
    FusedMoE layer(config, nullptr, "test.experts", std::move(binding));
    if (layer.topk_output_format() != TopKOutputFormat::Bypassed)
      throw std::runtime_error("TRT-LLM BF16 MoE must use the fused router");
    at::manual_seed(1234);
    const auto bf16 = at::TensorOptions().device(device).dtype(at::kBFloat16);
    const auto gate = at::randn({experts, inter, hidden}, bf16) * 0.05;
    const auto up = at::randn({experts, inter, hidden}, bf16) * 0.05;
    const auto down = at::randn({experts, hidden, inter}, bf16) * 0.05;
    // FusedMoE.weight_loader's TRT-LLM w1/w3 swap: [up; gate].
    layer.w13_weight.copy_(at::cat({up, gate}, 1));
    layer.w2_weight.copy_(down);
    layer.process_weights_after_loading();
    TopKConfig routing;
    routing.top_k = top_k;
    routing.use_grouped_topk = true;
    routing.num_expert_group = 1;
    routing.topk_group = 1;
    routing.renormalize = true;
    routing.scoring_func = "sigmoid";
    routing.routed_scaling_factor = scale;
    routing.apply_routed_scaling_factor_on_output = true;
    routing.correction_bias = at::randn({experts}, bf16.dtype(at::kFloat)) * 0.1;
    routing.output_format = TopKOutputFormat::Bypassed;
    int checks = 0;
    for (const std::int64_t tokens : {1, 3, 8, 33}) {
      const auto x = at::randn({tokens, hidden}, bf16);
      const auto logits = at::randn({tokens, experts}, bf16.dtype(at::kFloat));
      const auto out = layer.forward(x, BypassedTopKOutput{x, logits, routing, {}});
      const auto want = reference(x, logits, routing.correction_bias, gate, up, down, top_k, scale);
      const auto error = (out.to(at::kFloat) - want).abs().max().item<double>();
      const auto bound = 3e-2 * want.abs().max().item<double>() + 1e-3;
      if (out.sizes() != x.sizes() || out.scalar_type() != at::kBFloat16 || !(error <= bound))
        throw std::runtime_error("TRT-LLM BF16 MoE differs from reference: tokens=" +
            std::to_string(tokens) + " max_abs=" + std::to_string(error) +
            " bound=" + std::to_string(bound));
      ++checks;
    }
    std::cout << "TRT-LLM BF16 MoE replay OK (" << checks << " batches)\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
