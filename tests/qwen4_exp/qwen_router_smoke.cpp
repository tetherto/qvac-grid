#include <ATen/ATen.h>
#include <torch/torch.h>

#include <iostream>
#include <set>
#include <utility>

#include "qvac_grid/kernels/aot_ops.h"
#include "qvac_grid/layers/moe/topk_triton.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/models/qwen4_exp/qwen_router.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

int main(int argc, char** argv) {
  try {
    if (argc != 3 && argc != 4) {
      std::cerr << "usage: " << argv[0]
                << " MODEL_DIRECTORY /path/to/libsgl_kernel_common_ops_sm90a.so"
                   " [QWEN_KERNEL_MANIFEST]\n";
      return 2;
    }
    if (!torch::cuda::is_available()) {
      return 3;
    }

    torch::manual_seed(11);
    const at::Device device(at::kCUDA, 0);
    qvac_grid::AotOps ops(argv[2]);
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    // The fused decode router compiles at run time through the Qwen4Exp
    // kernel package named by the manifest.
    if (argc == 4) (void)qvac_grid::qwen_package_kernels(device.index(), argv[3]);
    qvac_grid::QwenRouter router(
        checkpoint,
        ops,
        "model.language_model.layers.0.mlp.gate.weight",
        10,
        device,
        argc == 4);

    int shared_cases = 0;
    int refused_warp_shapes = 0;
    if (argc == 4) {
      auto& kernels = qvac_grid::qwen_package_kernels(device.index());
      // The CUDA warp router serves 128..512 experts (multiples of 32) and
      // the package ships it only for the (experts, top-k) pairs its models
      // route with; smaller expert counts take the run-time Triton router.
      std::set<std::pair<std::int64_t, std::int64_t>> warp_routes;
      for (const auto& artifact : kernels.manifest().artifacts()) {
        const auto& s = artifact.selectors;
        const auto family = s.find("operation_family");
        if (family != s.end() && family->second == "moe_route_warp" &&
            s.at("scoring") == "softmax")
          warp_routes.emplace(std::stoll(s.at("experts")), std::stoll(s.at("routed_top_k")));
      }
      if (!warp_routes.contains({512, 10}))
        throw std::runtime_error("package lacks the Qwen4Exp 512-expert top-10 warp router");
      for (const std::int64_t experts : {16, 64, 512}) {
        for (const std::int64_t k : {1, 3, 10}) {
          qvac_grid::TopKConfig config;
          config.top_k = k;
          qvac_grid::TopK topk(config,
              qvac_grid::make_triton_topk_kernel(config, kernels, device));
          const bool warp = experts >= 128 && experts <= 512 && experts % 32 == 0;
          if (warp && !warp_routes.contains({experts, k})) {
            // A shape the package does not ship fails loudly instead of
            // falling back to another router.
            auto scores = at::rand({1, experts}, at::TensorOptions().device(device));
            bool refused = false;
            try { (void)topk.forward(at::zeros({1, 8}, scores.options()), scores); }
            catch (const std::invalid_argument&) { refused = true; }
            if (!refused) throw std::runtime_error("undeclared warp router shape accepted");
            ++refused_warp_shapes;
            continue;
          }
          for (const std::int64_t rows : {1, 4, 7, 32}) {
            // FP32 unique scores make the selected IDs unambiguous. Shapes
            // exercise both the cached decode outputs and larger allocations.
            auto scores = at::randperm(experts, at::TensorOptions().device(device))
                .to(at::kFloat).div(experts).repeat({rows, 1});
            auto h = at::zeros({rows, 8}, scores.options());
            const auto result = topk.forward(h, scores);
            const auto ids = std::get<1>(scores.topk(k, -1));
            const auto selected = scores.softmax(-1).gather(-1, ids);
            if (!at::equal(result.topk_ids.to(at::kLong), ids) ||
                !at::allclose(result.topk_weights, selected / selected.sum(-1, true),
                              1.e-5, 1.e-6))
              throw std::runtime_error("shared Triton TopK reference mismatch");
            ++shared_cases;
          }
        }
      }
      // Grouped selection with more than one expert group is not a device
      // routing this adapter serves.
      qvac_grid::TopKConfig unsupported;
      unsupported.top_k = 2;
      unsupported.scoring_func = "sigmoid";
      unsupported.use_grouped_topk = true;
      unsupported.num_expert_group = 4;
      unsupported.topk_group = 2;
      bool refused = false;
      try { (void)qvac_grid::make_triton_topk_kernel(unsupported, kernels, device); }
      catch (const std::invalid_argument&) { refused = true; }
      if (!refused) throw std::runtime_error("unsupported device routing accepted");
    }
    std::cout << "shared_triton_topk_cases=" << shared_cases
              << " refused_warp_shapes=" << refused_warp_shapes << "\n";

    const std::int64_t tokens = argc == 4 ? 1 : 8;
    const at::Tensor hidden = at::randn(
        {tokens, 2560},
        at::TensorOptions().device(device).dtype(at::kBFloat16));
    const qvac_grid::QwenTopKOutput actual = router.forward(hidden);

    const at::Tensor probabilities =
        at::softmax(actual.logits.to(at::kFloat), -1);
    const at::Tensor selected = probabilities.gather(
        -1, actual.indices.to(at::kLong));
    const at::Tensor expected = selected / selected.sum(-1, true);
    const bool weights_match = at::allclose(
        actual.weights, expected, 1.0e-5, 1.0e-5);
    const bool sums_match = at::allclose(
        actual.weights.sum(-1),
        at::ones({hidden.size(0)}, actual.weights.options()),
        1.0e-5,
        1.0e-5);

    std::cout << "component=qwen_moe_router\n"
              << "weight_shape=" << router.weight().sizes() << "\n"
              << "tokens=" << hidden.size(0) << "\n"
              << "selected_experts=" << actual.indices.size(1) << "\n"
              << "weights_match_reference="
              << (weights_match ? "true" : "false") << "\n"
              << "weights_sum_to_one=" << (sums_match ? "true" : "false")
              << "\n";
    return weights_match && sums_match ? 0 : 4;
  } catch (const c10::Error& error) {
    std::cerr << error.what() << "\n";
    return 5;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 6;
  }
}
