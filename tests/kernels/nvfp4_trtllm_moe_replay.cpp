#include "qvac_grid/layers/moe/quant_methods.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>

using namespace qvac_grid;
namespace {
void exact(const at::Tensor& got, const at::Tensor& want, const std::string& name) {
  if (got.scalar_type() != want.scalar_type() || got.sizes() != want.sizes() ||
      !at::equal(got.contiguous().view(at::kByte), want.contiguous().view(at::kByte)))
    throw std::runtime_error("TRT-LLM NVFP4 mismatch: " + name);
}
}
int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("usage: nvfp4_trtllm_moe_replay MANIFEST DEVICE FIXTURE");
    const at::Device device(at::kCUDA, std::stoi(argv[2]));
    c10::cuda::CUDAGuard guard(device);
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, device.index()));
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[1]),
        std::filesystem::path(argv[1]).parent_path());
    PackageKernels kernels(package, device.index());
    TorchCheckpoint fixture(argv[3]);
    int cases = 0;
    for (; fixture.contains("case" + std::to_string(cases) + ".input"); ++cases) {
      const auto prefix = "case" + std::to_string(cases) + ".";
      const auto get = [&](const std::string& name) { return fixture.load(prefix + name, device); };
      auto x = get("input"), ids = get("ids"), scores = get("scores");
      auto w13 = get("w13"), w2 = get("w2");
      MoeRunnerConfig config;
      config.num_experts = config.num_local_experts = w13.size(0);
      config.hidden_size = x.size(1);
      config.intermediate_size_per_partition = w2.size(2) * 2;
      config.top_k = ids.size(1);
      const bool bypassed = fixture.contains(prefix + "logits");
      at::Tensor logits, bias;
      TopKConfig routing;
      if (bypassed) {
        config.num_fused_shared_experts = get("shared").item<int64_t>();
        config.top_k += config.num_fused_shared_experts;
        config.routing_method_type = 2;
        config.routed_scaling_factor = 1.75;
        logits = get("logits"); bias = get("bias");
        routing.top_k = config.top_k;
        routing.use_grouped_topk = true;
        routing.num_expert_group = routing.topk_group = 1;
        routing.scoring_func = "sigmoid";
        routing.correction_bias = bias;
        routing.routed_scaling_factor = config.routed_scaling_factor;
        routing.apply_routed_scaling_factor_on_output = true;
        routing.shared_experts.num_fused_shared_experts = config.num_fused_shared_experts;
        routing.output_format = TopKOutputFormat::Bypassed;
      }
      const auto limit = get("limit").item<float>();
      if (limit > 0) config.swiglu_limit = limit;
      FusedMoE layer(config, std::make_unique<ModelOptNvFp4TrtllmMoEMethod>(
          Nvfp4MoeWeights{w13, w2, get("s13"), get("s2"), get("g13"), get("g2"),
              get("input13"), get("input_scale2")}, kernels));
      layer.process_weights_after_loading();
      for (const auto& [name, tensor] : std::vector<std::pair<std::string, at::Tensor>>{
          {"w13", layer.w13_weight}, {"w2", layer.w2_weight},
          {"s13", layer.w13_weight_scale}, {"s2", layer.w2_weight_scale}})
        exact(tensor, get(name + "_prepared"), prefix + name + " preparation");
      StandardTopKOutput topk;
      topk.topk_ids = ids; topk.topk_weights = scores;
      const auto forward = [&] {
        return layer.forward(x, bypassed ? TopK(routing).forward_output(x, logits) : TopKOutput(topk));
      };
      exact(forward(), get("output"), prefix + " eager");
      at::cuda::CUDAGraph graph;
      graph.capture_begin();
      auto output = forward();
      graph.capture_end();
      x.copy_(get("input2")); ids.copy_(get("ids2")); scores.copy_(get("scores2"));
      if (bypassed) { logits.copy_(get("logits2")); bias.copy_(get("bias2")); }
      graph.replay();
      exact(output, get("output2"), prefix + " changed-input/routes graph");
      x.copy_(get("input")); ids.copy_(get("ids")); scores.copy_(get("scores"));
      if (bypassed) { logits.copy_(get("logits")); bias.copy_(get("bias")); }
      graph.replay();
      exact(output, get("output"), prefix + " restored graph");
    }
    if (!cases) throw std::runtime_error("empty TRT-LLM NVFP4 MoE fixture");
    std::cout << "PASS " << cases << " TRT-LLM NVFP4 preparation/eager/changed-input-and-routes/restore graph cases\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
