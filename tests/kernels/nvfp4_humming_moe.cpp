#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/model_executor/forward_context.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>

namespace {
using namespace qvac_grid;

struct NoAttention final : AttentionBackend {};

// `breakable`: routes whose foreign rows exceed L2, run in a breakable
// prefill graph, then replayed with all and with no routes local.
void check_projection(const PackageKernels& kernels, const at::Device& device, bool grouped, bool breakable) {
  constexpr int experts = 2, width = 256;
  // Each projection is a scaled identity. Alternating nibble positions,
  // group scales and expert globals have an exact elementwise BF16 oracle.
  const auto channels = at::arange(width, at::kLong);
  const auto diagonal = at::eye(width, at::kByte).mul(2).reshape({width, width / 2, 2});
  const auto packed = (diagonal.select(2, 0) + diagonal.select(2, 1) * 16)
                          .unsqueeze(0).repeat({experts, 1, 1}).to(device);
  const auto shifts = (channels.view({width, 1}) + at::arange(width / 16).view({1, -1})) % 3;
  const auto scales = at::exp2(shifts.to(at::kFloat) - 1).repeat({experts, 1, 1});
  const auto scale = scales[0].gather(1, at::floor_divide(channels, 16).unsqueeze(1)).flatten().to(device);
  const auto global = at::tensor({0.5f, 2.0f}).to(device);
  const auto block = scales.to(device).to(at::kFloat8_e4m3fn);
  MoeMethodConfig binding;
  binding.device = device;
  binding.kernels = &kernels;
  binding.runner_backend = "humming";
  const auto global_up = grouped ? global * 2 : global;
  binding.nvfp4 = {at::cat({packed, packed}, 1), packed, at::cat({block, block}, 1), block,
                   at::stack({global, global_up}, 1), global.flip({0}), {}, {}};
  MoeRunnerConfig config;
  config.num_experts = grouped ? 2 * experts : experts;
  config.num_local_experts = experts;
  config.hidden_size = config.intermediate_size_per_partition = width;
  config.inplace = false;
  config.top_k = 1;
  config.swiglu_limit = 10.0;
  ModelOptFp4Config quant(true, std::nullopt, 16, {}, {});
  at::Tensor mapping;
  if (grouped) mapping = at::tensor({-1, -1, 0, 1}, at::kInt).to(device);
  FusedMoE layer(config, &quant, "experts", std::move(binding), mapping);
  layer.process_weights_after_loading();

  // Half the global experts are foreign; the BF16 rows of the foreign half
  // just exceed L2.
  const std::int64_t l2 = at::cuda::getDeviceProperties(device.index())->l2CacheSize;
  const std::int64_t rows = breakable ? 2 * (l2 / 2 / width) + 2 : 12;
  if (breakable)
    TORCH_CHECK(expert_parallel_packs_prefill(config, rows, 2, l2), "breakable case below the L2 estimate");
  auto x = ((at::arange(rows * width) % 19).to(at::kFloat) - 7).reshape({rows, width})
               .to(device).to(at::kBFloat16);
  auto routing = at::full({rows, 1}, 0.5, x.options().dtype(at::kFloat));
  const auto expect = [&](const at::Tensor& ids) {
    auto local = grouped ? ids - experts : ids;
    auto selected = local.clamp_min(0).to(at::kLong);
    auto scaled = x.to(at::kFloat) * scale;
    auto gate = (scaled * global.index_select(0, selected).unsqueeze(1)).to(at::kBFloat16);
    auto up = (scaled * global_up.index_select(0, selected).unsqueeze(1)).to(at::kBFloat16);
    auto act = at::silu(gate.clamp_max(10).to(at::kFloat)).to(at::kBFloat16) * up.clamp(-10, 10);
    auto down = (act.to(at::kFloat) * scale * global.flip({0}).index_select(0, selected).unsqueeze(1))
                    .to(at::kBFloat16);
    return (down * 0.5).masked_fill(local.lt(0).unsqueeze(1), 0);
  };
  const auto ids = (at::arange(rows, at::kInt) % config.num_experts).to(device);
  const char* label = breakable ? "breakable grouped" : grouped ? "grouped" : "indexed";
  if (!breakable) {
    auto actual = layer.forward(x, {routing, ids.view({rows, 1}), {}});
    TORCH_CHECK(actual.equal(expect(ids)), "NVFP4 Humming ", label, " output differs from scaled identity oracle");
    return;
  }
  NoAttention backend;
  ForwardContextScope scope({.attn_backend = backend, .is_prefill = true});
  BreakableCudaGraph graph({device.index()});
  const auto work = [&](const BreakableCudaGraph::Tensors& in) {
    return BreakableCudaGraph::Tensors{layer.forward(in[0], {in[1], in[2].view({rows, 1}), {}})};
  };
  // Capture with half the routes local, then replay the same shape with all
  // and with none local.
  for (const auto& replay : {ids, ids % experts + experts, ids % experts}) {
    auto actual = graph.run({x, routing, replay}, work).at(0);
    TORCH_CHECK(actual.equal(expect(replay)), "NVFP4 Humming ", label,
                " replay differs from scaled identity oracle");
  }
}
}

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  const int index = std::stoi(argv[3]);
  c10::cuda::CUDAGuard guard(index);
  const auto package = std::make_shared<qvac_grid::AotKernelPackage>(
      qvac_grid::KernelManifest::from_file(argv[1]), argv[2]);
  const qvac_grid::PackageKernels kernels(package, index);
  if (!kernels.runtime_compile_enabled()) {
    std::cout << "QVAC_GRID_TEST_SKIPPED: Humming needs a runtime compile package\n";
    return 77;
  }
  const at::Device device(at::kCUDA, index);
  for (bool grouped : {false, true}) check_projection(kernels, device, grouped, false);
  check_projection(kernels, device, true, true);
}
