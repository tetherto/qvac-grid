#include "qvac_grid/layers/moe/mxfp4_flashinfer.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_weights.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_moe.h"
#include <c10/cuda/CUDAGuard.h>
#include <iostream>

int main(int argc, char** argv) {
  try {
    if (argc != 4 && argc != 5)
      throw std::runtime_error("usage: replay FIXTURE MANIFEST ARTIFACTS [CHECKPOINT]");
    c10::cuda::CUDAGuard guard(0);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(argv[2]), argv[3]);
    qvac_grid::PackageKernels kernels(package, 0);
    qvac_grid::TorchCheckpoint fixture(argv[1]);
    auto load = [&](const std::string& name) {
      return fixture.load(name, at::Device(at::kCUDA, 0));
    };
    auto tp_sizes = fixture.load("tp_sizes", at::Device(at::kCPU));
    auto row_counts = fixture.load("row_counts", at::Device(at::kCPU));
    if (argc == 5) {
      const int tp = tp_sizes[0].item<int>();
      auto config = qvac_grid::DeepseekV4ModelConfig::from_model_directory(argv[4]);
      qvac_grid::DeepseekV4Weights weights(argv[4], config, tp-1, tp,
                                         at::Device(at::kCUDA, 0));
      weights.load_target(1);
      for (const auto& [fixture_name, parameter] :
           std::vector<std::pair<std::string, std::string>>{
               {"w13", "gate_up_proj.weight"}, {"w2", "down_proj.weight"},
               {"s13", "gate_up_proj.weight_scale_inv"},
               {"s2", "down_proj.weight_scale_inv"}}) {
        if (!at::equal(weights.tensor("model.layers.0.mlp.experts." + parameter)
                           .view(at::kByte), load(fixture_name)))
          throw std::runtime_error("checkpoint TP loader differs: " + parameter);
      }
      std::cout << "checkpoint layer-0 packed weights/scales exact\n";
    }
    int cases = 0;
    for (auto storage : {at::kByte, at::kChar})
    for (int64_t ti = 0; ti < tp_sizes.numel(); ++ti) {
      const int tp = tp_sizes[ti].item<int>();
      qvac_grid::Mxfp4MoeWeights w{load("w13").view(storage), load("w2").view(storage),
          load("s13").view(at::kFloat8_e8m0fnu), load("s2").view(at::kFloat8_e8m0fnu)};
      qvac_grid::MoeRunnerConfig c;
      c.num_experts = c.num_local_experts = w.w13.size(0);
      c.hidden_size = w.w2.size(1);
      c.intermediate_size_per_partition = w.w13.size(1)/2;
      c.top_k = fixture.load("top_k", at::Device(at::kCPU)).item<int64_t>();
      c.swiglu_limit = fixture.load("swiglu_limit", at::Device(at::kCPU)).item<double>();
      c.inplace = false;
      qvac_grid::FusedMoE moe(c,
          std::make_unique<qvac_grid::Mxfp4FlashinferCutlassMoEMethod>(
              std::move(w), kernels, tp, tp-1));
      if (argc == 5 && !load("fuse_routed_scale").item<bool>())
        throw std::runtime_error("DeepSeek FlashInfer scaling policy differs from pinned upstream");
      moe.process_weights_after_loading();
      auto exact = [](const at::Tensor& a, const at::Tensor& b) {
        if (!at::equal(a, b))
          throw std::runtime_error("FlashInfer replay differs: max_abs=" +
            std::to_string((a.to(at::kFloat)-b.to(at::kFloat)).abs().max().item<float>()));
      };
      exact(moe.w13_weight, load("packed13"));
      exact(moe.w2_weight, load("packed2"));
      exact(moe.w13_weight_scale, load("scale13"));
      exact(moe.w2_weight_scale, load("scale2"));
      std::vector<std::unique_ptr<qvac_grid::MultiDeviceCudaGraph>> graphs;
      std::vector<at::Tensor> graph_inputs, graph_expected;
      for (int64_t ri = 0; ri < row_counts.numel(); ++ri) {
        const int rows = row_counts[ri].item<int>();
        ++cases;
        auto key = std::to_string(rows);
        auto x = load("x"+key), ids = load("ids"+key), scores = load("scores"+key);
        auto expected = load("out"+std::to_string(tp)+"_"+key);
        auto run = [&] { return moe.forward(x, {scores, ids, {}}); };
        exact(run(), expected);
        auto graph = std::make_unique<qvac_grid::MultiDeviceCudaGraph>(std::vector<int>{0});
        graph->capture(run, true);
        graph->replay(); graph->synchronize();
        exact(graph->output(), expected);
        graphs.push_back(std::move(graph));
        graph_inputs.insert(graph_inputs.end(), {x, ids, scores});
        graph_expected.push_back(expected);
      }
      // Larger eager forwards must not invalidate smaller captured workspaces.
      // Keep each graph and its inputs alive, then replay in reverse order.
      for (std::size_t j = graphs.size(); j-- > 0;) {
        graphs[j]->replay(); graphs[j]->synchronize();
        exact(graphs[j]->output(), graph_expected[j]);
      }
    }
    if (argc == 5) {
      const int tp = tp_sizes[0].item<int>();
      auto config = qvac_grid::DeepseekV4ModelConfig::from_model_directory(argv[4]);
      config.moe_runner_backend = "flashinfer_mxfp4";
      qvac_grid::DeepseekV4Weights weights(argv[4], config, tp-1, tp,
                                         at::Device(at::kCUDA, 0));
      weights.load_target(1);
      qvac_grid::DeepseekAotOps ops(*package, 0);
      qvac_grid::DeepseekV2MoE moe(weights, config, ops, kernels.deep_gemm(), 0, tp);
      auto exact_route = [](const at::Tensor& actual, const at::Tensor& expected,
                            const std::string& context) {
        if (!at::equal(actual, expected))
          throw std::runtime_error("pinned upstream routing differs: " + context +
              " max_abs=" + std::to_string(
                  (actual.to(at::kFloat) - expected.to(at::kFloat)).abs().max().item<float>()));
      };
      for (int64_t ri = 0; ri < row_counts.numel(); ++ri) {
        const auto rows = row_counts[ri].item<int>();
        const auto key = std::to_string(rows);
        auto x = load("x"+key);
        auto token_ids = at::arange(rows, x.options().dtype(at::kLong));
        auto routing = moe.route(x, token_ids);
        exact_route(routing.logits, load("route_hash_logits"+key), "hash logits " + key);
        exact_route(routing.weights, load("route_hash_weights"+key), "hash weights " + key);
        exact_route(routing.ids, load("route_hash_ids"+key), "hash ids " + key);
        auto gate = load("route_gate_biased");
        auto logits = rows <= 16 ? ops.tiny_router_gemm(x, gate)
                                 : ops.linear_bf16_fp32(x, gate);
        exact_route(logits, load("route_biased_logits"+key), "biased logits " + key);
        auto [biased_weights, biased_ids] = ops.sqrtsoftplus_topk(
            logits, load("route_bias"), config.num_experts_per_tok,
            config.routed_scaling_factor);
        exact_route(biased_weights, load("route_biased_weights"+key), "biased weights " + key);
        exact_route(biased_ids, load("route_biased_ids"+key), "biased ids " + key);
        const auto scale = load("fuse_routed_scale").item<bool>()
                               ? config.routed_scaling_factor : 1.0;
        if (!at::allclose(routing.weights.sum(-1),
                          at::full({rows}, scale, routing.weights.options()), 1e-5, 1e-6))
          throw std::runtime_error("FlashInfer model HashTopK scaling differs from pinned upstream");
        auto routed = moe.routed_experts(x, {{}, load("scores"+key), load("ids"+key)});
        auto combined = load("shared"+key).add_(routed);
        auto expected = load("combined"+key);
        if (!at::equal(combined, expected))
          throw std::runtime_error("FlashInfer model shared-expert scaling differs");
      }
      std::cout << "checkpoint hash/biased router logits, ids and weights exact against pinned upstream\n"
                << "checkpoint model TopK policy and shared-expert scaling exact\n";
    }
    std::cout << cases << " eager and graph cases, retained-graph replays plus packed weights/scales exact (U8/I8)\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
  }
}
