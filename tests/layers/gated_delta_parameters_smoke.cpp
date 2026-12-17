#include "qvac_grid/layers/attention/gated_delta_parameters.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_weight_loader.h"
#include <iostream>

using namespace qvac_grid;
int main() {
  try {
    int cases = 0;
    for (const std::int64_t dim : {64, 128, 256})
      for (const std::int64_t tp : {1, 2, 4})
        for (std::int64_t rank = 0; rank < tp; ++rank) {
          const GatedDeltaConfig config{4, 12, dim, dim, 4, 1e-6, "swish", 16};
          const auto kw = 4 * dim, vw = 12 * dim;
          const std::string prefix = "model.layers.0.linear_attn";
          ModelWeights registry;
          GatedDeltaParameters layer(registry, nullptr, prefix, config, nullptr, nullptr,
                                     at::Device(at::kCPU), rank, tp);
          const auto tensor = [](std::vector<std::int64_t> shape, at::ScalarType dtype) {
            std::int64_t size = 1;
            for (const auto n : shape) size *= n;
            return (at::arange(size, at::kFloat).remainder(127) / 128).to(dtype).reshape(shape);
          };
          std::map<std::string, at::Tensor> source{
            {"in_proj_qkv.weight", tensor({2 * kw + vw, 16}, at::kBFloat16)},
            {"in_proj_z.weight", tensor({vw, 16}, at::kBFloat16)},
            {"in_proj_b.weight", tensor({12, 16}, at::kBFloat16)},
            {"in_proj_a.weight", tensor({12, 16}, at::kBFloat16)},
            {"out_proj.weight", tensor({16, vw}, at::kBFloat16)},
            {"conv1d.weight", tensor({2 * kw + vw, 1, 4}, at::kBFloat16)},
            {"A_log", tensor({12}, dim == 64 ? at::kBFloat16 : at::kFloat)},
            {"dt_bias", tensor({12}, at::kBFloat16)},
            {"norm.weight", tensor({dim}, at::kBFloat16)}};
          qwen3_5_load_weights(registry, [&](auto&& visit) {
            for (const auto& [name, value] : source)
              visit(prefix + "." + name, [&] { return value; });
          });
          const auto shard = [&](const at::Tensor& value, int axis = 0) {
            return value.chunk(tp, axis).at(rank);
          };
          // Independent slice oracle: old Qwen4Exp packed QKV + separate Z.
          const auto qkv = source.at("in_proj_qkv.weight").split_with_sizes({kw, kw, vw}, 0);
          const auto expected_qkvz = at::cat({shard(qkv[0]), shard(qkv[1]), shard(qkv[2]),
                                             shard(source.at("in_proj_z.weight"))}, 0);
          const auto expected_ba = at::cat({shard(source.at("in_proj_b.weight")),
                                           shard(source.at("in_proj_a.weight"))}, 0);
          const auto conv = source.at("conv1d.weight").split_with_sizes({kw, kw, vw}, 0);
          const auto require = [](bool ok, const char* what) {
            if (!ok) throw std::runtime_error(what);
          };
          require(at::equal(layer.in_proj_qkvz_.param("weight").data, expected_qkvz), "QKVZ shard");
          require(at::equal(layer.in_proj_ba_.param("weight").data, expected_ba), "BA shard");
          require(at::equal(layer.out_proj_.param("weight").data, shard(source.at("out_proj.weight"), 1)), "output shard");
          require(at::equal(layer.conv_weight_, at::cat({shard(conv[0]), shard(conv[1]), shard(conv[2])}, 0).squeeze(1)), "convolution shard");
          require(at::equal(layer.a_log_, shard(source.at("A_log")).to(at::kFloat)), "A_log shard");
          require(at::equal(layer.dt_bias_, shard(source.at("dt_bias"))), "dt_bias shard");
          require(at::equal(layer.norm_weight_, source.at("norm.weight")), "norm replication");
          layer.finalize_fused_in_proj();
          const auto* storage = layer.fused_in_proj_weight_.data_ptr();
          layer.finalize_fused_in_proj();
          require(storage == layer.fused_in_proj_weight_.data_ptr(), "packing idempotence");
          require(at::equal(layer.fused_in_proj_weight_, at::cat({expected_qkvz, expected_ba}, 0)), "packed weights");
          require(layer.in_proj_qkvz_.param("weight").data.is_alias_of(layer.fused_in_proj_weight_) &&
                  layer.in_proj_ba_.param("weight").data.is_alias_of(layer.fused_in_proj_weight_), "packed aliases");
          ++cases;
        }
    std::cout << "status=pass cases=" << cases << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
