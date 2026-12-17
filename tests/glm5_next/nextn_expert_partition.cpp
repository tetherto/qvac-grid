#include "qvac_grid/layers/moe/expert_partition.h"
#include "qvac_grid/layers/moe/unquantized.h"
#include <c10/cuda/CUDAGuard.h>
#include <iostream>

using namespace qvac_grid;

int main(int argc, char** argv) {
  try {
    if (argc != 3) throw std::invalid_argument("expected the GLM kernel package manifest and device");
    const at::Device device(at::kCUDA, std::stoi(argv[2]));
    const c10::cuda::CUDAGuard guard(device);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[1]),
        std::filesystem::path(argv[1]).parent_path());
    PackageKernels kernels(package, device.index());
    const auto& tuning = kernels.data("tuning").at("unquantized_moe");
    // Both 72- and 36-expert NEXTN GEMMs have package tuning records.
    // Comparing one owner of 72 with two owners of 36 exercises the same
    // dispatch and local kernel paths without loading a checkpoint.
    constexpr int experts = 72, hidden = 128, intermediate = 2048;
    auto make_layer = [&](int ep, int rank) {
      ExpertPartition partition(experts, ParallelTopology(ep, 1, ep), rank);
      MoeRunnerConfig c;
      c.num_experts = experts;
      c.num_local_experts = partition.count;
      c.hidden_size = hidden;
      c.intermediate_size_per_partition = intermediate;
      c.top_k = 2;
      c.swiglu_limit = 10.;
      c.inplace = false;
      auto layer = std::make_unique<FusedMoE>(c,
          std::make_unique<UnquantizedFusedMoEMethod>(kernels, device, tuning), partition.mapping(device));
      layer->w13_weight.fill_(1.0 / hidden);
      for (int local = 0; local < partition.count; ++local)
        layer->w2_weight[local].fill_((1 + partition.first + local) / double(intermediate));
      layer->process_weights_after_loading();
      return layer;
    };
    auto full = make_layer(1, 0), left = make_layer(2, 0), right = make_layer(2, 1);
    const auto options = at::TensorOptions().device(device).dtype(at::kBFloat16);
    const auto ids = at::tensor({0, 35, 36, 71, 35, 36}, at::kInt).view({3, 2}).to(device);
    for (int repetitions : {1, 16}) {
      const auto routes = ids.repeat({repetitions, 1});
      const auto x = at::ones({routes.size(0), hidden}, options);
      StandardTopKOutput topk{at::full(routes.sizes(), 0.5, options.dtype(at::kFloat)), routes, {}};
      const auto expected = full->forward(x, topk);
      const auto a = left->forward(x, topk), b = right->forward(x, topk);
      if (!a[1].eq(0).all().item<bool>() || !b[0].eq(0).all().item<bool>() ||
          !expected.gt(0).all().item<bool>() || !(a + b).equal(expected))
        throw std::runtime_error("local NEXTN contributions do not reproduce the unpartitioned routes");
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
