// Replay a captured batch through the full and overlapped MoE stages.
// Read one layer's checkpoint weights through the serving loaders.
#include "qvac_grid/models/deepseek_v41/deepseek_v41_config.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_weight_loader.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_moe.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/model_executor/two_batch_overlap.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "../common/launch_test_ranks.h"

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace qvac_grid;
namespace {
int replay(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "split") {
    const auto check = [](std::vector<std::int32_t> lengths, double threshold, int expected) {
      TORCH_CHECK(tbo_split_tokens(lengths, threshold) == expected, "incorrect two-batch split");
    };
    check({}, 0.48, 0);
    check({1}, 0.48, 0);
    check({13}, 0.48, 6);
    check({13}, 0, 0);
    check({3, 5, 8}, 0.48, 8);
    check({1, 1, 1, 1, 1}, 0.48, 3);
    check({4, 9, 2}, 0.48, 7);
    check({4, 9, 2}, 0, 4);
    return 0;
  }
  const std::string_view mode = argc == 2 ? argv[1] : "";
  const bool distributed = mode == "distributed-prefill";
  if (mode != "prefill" && mode != "verify" && !distributed)
    throw std::invalid_argument("expected prefill, distributed-prefill or verify");
  auto env = [](const char* key) -> std::string {
    const char* value = std::getenv(key);
    return value ? value : "";
  };
  const std::filesystem::path fixture = env("QVAC_GRID_TEST_TBO_HIDDEN");
  const std::filesystem::path checkpoint = env("QVAC_GRID_TEST_V41_CHECKPOINT");
  const std::filesystem::path manifest = env("QVAC_GRID_TEST_TBO_MANIFEST");
  if (!is_regular_file(fixture) || !is_regular_file(checkpoint / "config.json") ||
      !is_regular_file(manifest) || env("QVAC_GRID_TEST_TBO_LAYER").empty() ||
      env("QVAC_GRID_TEST_TBO_WORLD").empty() || env("QVAC_GRID_TEST_TBO_PREFILL_ROWS").empty())
    return 77;
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
  const auto layer = std::stoll(env("QVAC_GRID_TEST_TBO_LAYER"));
  const auto world = std::stoll(env("QVAC_GRID_TEST_TBO_WORLD"));
  const auto prefill_rows = std::stoll(env("QVAC_GRID_TEST_TBO_PREFILL_ROWS"));
  if (layer < 0 || world <= 1 || prefill_rows < 2)
    throw std::invalid_argument("invalid layer, world size or prefill rows");
  if (distributed && devices < world) return 77;
  const auto rank_env = env(distributed ? "QVAC_GRID_TP_RANK" : "QVAC_GRID_TEST_TBO_RANK");
  if (distributed && rank_env.empty()) return launch_test_ranks(argv, world);
  const auto rank = rank_env.empty() ? 0 : std::stoll(rank_env);
  if (rank < 0 || rank >= world) throw std::invalid_argument("invalid expert partition");
  const auto device_index = static_cast<c10::DeviceIndex>(rank % devices);
  c10::cuda::CUDAGuard guard(device_index);
  const at::Device device(at::kCUDA, device_index);
  auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest), manifest.parent_path());
  PackageKernels kernels(package, device_index);
  DeepseekAotOps ops(*package, device_index);
  std::ifstream config(checkpoint / "config.json");
  std::ostringstream raw;
  raw << config.rdbuf();
  auto model = normalize_deepseek_v41_config(json::parse(raw.str()));
  auto n = [&](auto name) { return model.at(name).integer(); };
  DeepseekV4ModelConfig c;
  c.hidden_size = n("hidden_size");
  c.moe_intermediate_size = n("moe_intermediate_size");
  c.n_routed_experts = n("n_routed_experts");
  c.n_shared_experts = n("n_shared_experts");
  c.num_experts_per_tok = n("num_experts_per_tok");
  c.n_group = c.topk_group = 1;
  c.scoring_func = model.at("scoring_func").string();
  c.norm_topk_prob = model.at("norm_topk_prob").boolean();
  c.routed_scaling_factor = model.at("routed_scaling_factor").number();
  c.swiglu_limit = model.at("swiglu_limit").number();
  c.moe_runner_backend = "humming_adaptive";

  const auto prefix = "model.layers." + std::to_string(layer) + ".mlp";
  const auto source = "layers." + std::to_string(layer) + ".ffn.";
  auto quant = Fp8Config::from_config(model.at("quantization_config"));
  auto linear_options = [&](const std::string& suffix) {
    return LinearOptions{.bias=false, .params_dtype=at::kBFloat16,
        .quant_config=quant.get(), .prefix=prefix + suffix,
        .device=device, .tp_group={rank, world}, .kernels=&kernels};
  };
  const auto width = c.moe_intermediate_size * c.n_shared_experts;
  MergedColumnParallelLinear up(c.hidden_size, {width, width}, linear_options(".shared_experts.gate_up_proj"));
  RowParallelLinear down(width, c.hidden_size, linear_options(".shared_experts.down_proj"), true, false);
  DeepseekV41ExpertWeights weights(c.n_routed_experts, c.hidden_size, c.moe_intermediate_size, rank, world, device, world);
  ModelWeights params;
  params.add(up, up.prefix());
  params.add(down, down.prefix());
  std::map<std::string, DeepseekV41ExpertLoader> loaders;
  weights.bind(params, prefix + ".experts", loaders);
  TorchCheckpoint ck(checkpoint);
  deepseek_v41_load_weights(ck, params, layer + 1, c.n_routed_experts, false, loaders,
      [&](std::string_view key) {
        return key.starts_with(source + "experts.") || key.starts_with(source + "shared_experts.")
            ? std::string(key) : std::string{};
      });
  auto gate = ck.load(source + "gate.weight", device);
  auto bias = ck.load(source + "gate.bias", device);
  DeepseekV2MoE moe(c, ops, kernels.deep_gemm().num_sms(), up, down, gate, bias,
      weights.w13, weights.w2, weights.s13, weights.s2, world, true, &kernels, world, rank);
  SafetensorsFile capture(fixture);
  const auto& info = capture.tensor("hidden");
  if (info.dtype != "BF16" || info.shape.size() != 2 || info.shape[1] != c.hidden_size ||
      info.shape[0] < 2 * world || info.shape[0] % world)
    throw std::invalid_argument("expected rank-major captured BF16 hidden rows");
  auto host = at::empty(info.shape, at::TensorOptions().dtype(at::kBFloat16));
  const auto bytes = capture.data("hidden");
  if (bytes.size() != static_cast<std::size_t>(host.nbytes()))
    throw std::invalid_argument("captured hidden byte count differs from shape");
  std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
  auto captured = host.to(device).view({world, -1, c.hidden_size});
  at::Tensor vision_bias;
  std::optional<int64_t> image_token;
  if (ck.contains(source + "gate.bias_vl")) {
    vision_bias = ck.load(source + "gate.bias_vl", device);
    image_token = n("image_token_id");
  }
  auto route_rows = [&](const at::Tensor& x) {
    // All captured rows are language rows on the DSpark benchmark.
    auto ids = at::full({x.size(0)}, image_token == 0 ? 1 : 0, x.options().dtype(at::kLong));
    return moe.route(x, ids, vision_bias, image_token, image_token ? 1e-20 : 0.0);
  };
  auto compute = [&](const at::Tensor& x) {
    auto route = route_rows(x);
    auto routed = moe.routed_experts(x, route);
    auto shared = moe.shared_expert(x);
    auto sum = at::empty_like(x);
    at::add_out(sum, routed, shared);
    return std::array<at::Tensor, 5>{route.ids, route.weights, routed, shared, sum};
  };
  int failures = 0;
  {
    const int64_t rows = mode == "verify" ? captured.size(1) : prefill_rows;
    auto x = captured;
    if (rows != captured.size(1)) {
      x = captured.repeat({1, (rows + captured.size(1) - 1) / captured.size(1), 1})
              .narrow(1, 0, rows).contiguous();
    }
    auto parent = compute(x.flatten(0, 1));
    const auto split = rows / 2;
    if (distributed) {
      NcclGroup group({device_index});
      auto expected = at::empty_like(x[rank]);
      group.reduce_scatter_tensor(expected, parent.back());
      std::vector<std::int64_t> counts(world, rows), first_rows(world, split);
      TwoBatchOverlap overlap(group, counts, first_rows, device_index);
      auto local_routes = [&](const at::Tensor& local) {
        auto routes = route_rows(local);
        return at::cat({routes.ids, routes.weights.view(at::kInt)}, 1);
      };
      auto shared = [&](const at::Tensor& hidden) { return moe.shared_expert(hidden); };
      auto unpack = [&](const at::Tensor& packed) {
        const auto k = c.num_experts_per_tok;
        DeepseekV4RoutingOutput routes;
        routes.ids = packed.narrow(1, 0, k).contiguous();
        routes.weights = packed.narrow(1, k, k).contiguous().view(at::kFloat);
        return routes;
      };
      auto actual = overlap.forward(x[rank], local_routes, shared,
          [&](const at::Tensor& hidden, const at::Tensor& packed) {
        return moe.routed_experts(hidden, unpack(packed));
      });
      overlap.issue_gather(0, x[rank]);
      overlap.issue_gather(1, x[rank]);
      auto fused = overlap.forward_deferred(x[rank], local_routes, shared,
          [&](const at::Tensor& hidden, const at::Tensor& packed) {
        auto routes = unpack(packed);
        auto reference = moe.routed_experts(hidden, routes);
        auto parts = moe.routed_experts_deferred(hidden, routes);
        return [&, reference, parts](int64_t start, at::Tensor slot, const at::Tensor& shard) {
          // The serving schedule finalizes into the child's consumed input rows.
          auto result = moe.finish_expert_rows(parts, start, shard, slot);
          TORCH_CHECK(result.data_ptr() == slot.data_ptr(),
                      "fused child did not land in its input rows on rank ", rank, " at row ", start);
          auto sum = reference.narrow(0, start, shard.size(0)) + shard;
          TORCH_CHECK(at::equal(result.view(at::kShort), sum.view(at::kShort)),
                      "fused child differs before collective on rank ", rank, " at row ", start);
          return result;
        };
      }, true);
      overlap.join_second();
      const auto changed = expected.view(at::kShort).ne(actual.view(at::kShort)).sum().item<int64_t>()
          + expected.view(at::kShort).ne(fused.view(at::kShort)).sum().item<int64_t>();
      std::cout << "rank " << rank << " returned " << changed << "/" << 2 * expected.numel()
                << " differing BF16 words" << std::endl;
      group.shutdown();
      return changed != 0;
    }
    auto first_x = x.narrow(1, 0, split).contiguous().flatten(0, 1);
    auto second_x = x.narrow(1, split, rows - split).contiguous().flatten(0, 1);
    // Gather the locally computed gate outputs in child-major order,
    // then project routed experts at parent M and shared experts at child M.
    std::vector<at::Tensor> ids, weights;
    for (int64_t rank = 0; rank < world; ++rank) {
      auto route = route_rows(x[rank]);
      ids.push_back(route.ids);
      weights.push_back(route.weights);
    }
    auto join = [&](const std::vector<at::Tensor>& shards) {
      auto ranked = at::stack(shards);
      return at::cat({ranked.narrow(1, 0, split).flatten(0, 1),
                      ranked.narrow(1, split, rows - split).flatten(0, 1)});
    };
    DeepseekV4RoutingOutput routes;
    routes.ids = join(ids);
    routes.weights = join(weights);
    auto routed = moe.routed_experts(at::cat({first_x, second_x}), routes);
    auto child = [&](const at::Tensor& hidden, int64_t start) {
      auto count = hidden.size(0);
      auto local_routed = routed.narrow(0, start, count);
      auto shared = moe.shared_expert(hidden);
      return decltype(parent){routes.ids.narrow(0, start, count),
          routes.weights.narrow(0, start, count), local_routed, shared, local_routed + shared};
    };
    auto first = child(first_x, 0);
    auto second = child(second_x, first_x.size(0));
    for (std::size_t i = 0; i < parent.size(); ++i) {
      auto combined = at::cat({first[i].view({world, split, -1}), second[i].view({world, rows - split, -1})}, 1).view_as(parent[i]);
      auto bits = parent[i].element_size() == 2 ? at::kShort : at::kInt;
      const auto changed = parent[i].view(bits).ne(combined.view(bits)).sum().item<int64_t>();
      std::cout << rows << " rows/rank " << std::array{"ids", "weights", "routed", "shared", "sum"}[i]
                << ": " << changed << "/" << parent[i].numel() << " differing words\n";
      failures += changed != 0;
    }
  }
  return failures != 0;
}
}  // namespace
int main(int argc, char** argv) {
  try { return replay(argc, argv); }
  catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
