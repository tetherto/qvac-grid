#include "qvac_grid/models/deepseek_v4/deepseek_v4_linear.h"

#include "qvac_grid/layers/parameter.h"

#include <ATen/Functions.h>

#include <stdexcept>
#include <utility>

namespace qvac_grid {

LinearOptions deepseek_v4_linear_options(const DeepseekV4Weights& weights,
                                         const PackageKernels& kernels, std::string prefix,
                                         bool quantized, bool attention_tp) {
  return LinearOptions{.bias = false,
                       .params_dtype = at::kBFloat16,
                       .quant_config = quantized ? weights.quant_config() : nullptr,
                       .prefix = std::move(prefix),
                       .device = weights.device(),
                       .tp_group = attention_tp
                           ? LinearParallelGroup{weights.attention_tp_rank(),
                                                 weights.attention_tp_size()}
                           : LinearParallelGroup{weights.tensor_parallel_rank(),
                                                 weights.tensor_parallel_size()},
                       .use_presharded_weights = true,
                       .kernels = &kernels};
}

void deepseek_v4_load_linear(LinearBase& layer, DeepseekV4Weights& weights,
                             const std::vector<std::string>& modules, bool keep_sources) {
  auto* merged = dynamic_cast<MergedColumnParallelLinear*>(&layer);
  if (modules.empty() || (merged && modules.size() != 1))
    throw std::invalid_argument(layer.prefix() + ": invalid DeepSeek linear source modules");
  for (const auto& name : layer.parameter_names()) {
    Parameter* param = layer.parameter(name);
    if (!param) continue;  // None (no bias, dynamic activation scales)
    std::vector<at::Tensor> parts;
    for (const auto& module : modules) {
      const std::string source = module + "." + name;
      if (!weights.contains(source))
        throw std::runtime_error("DeepSeek checkpoint has no " + source + " for " +
                                 layer.prefix());
      parts.push_back(keep_sources ? weights.tensor(source) : weights.take_tensor(source));
      if (parts.back().scalar_type() != param->data.scalar_type())
        throw std::runtime_error("DeepSeek " + source + " has dtype " +
                                 std::string(c10::toString(parts.back().scalar_type())) +
                                 ", " + layer.prefix() + "." + name + " expects " +
                                 std::string(c10::toString(param->data.scalar_type())));
    }
    const at::Tensor loaded = parts.size() == 1 ? parts.front() : at::cat(parts, 0);
    if (!merged) {
      param->weight_loader(*param, loaded, LoadedShardId());
      continue;
    }
    // The packed module holds this rank's outputs in shard order; a block
    // scale holds ceil(rows / block_n) rows per output.
    std::int64_t block_n = 1;
    if (dynamic_cast<BlockQuantScaleParameter*>(param)) {
      const auto block = layer.quant_config() ? layer.quant_config()->weight_block_size()
                                              : std::nullopt;
      if (!block) throw std::logic_error(layer.prefix() + ": block scale without a block size");
      block_n = (*block)[0];
    }
    std::int64_t offset = 0;
    const auto& sizes = merged->output_partition_sizes();
    for (std::size_t shard = 0; shard < sizes.size(); ++shard) {
      const std::int64_t rows = (sizes[shard] + block_n - 1) / block_n;
      if (offset + rows > loaded.size(0))
        throw std::runtime_error(layer.prefix() + "." + name +
                                 ": packed DeepSeek tensor is smaller than its outputs");
      param->weight_loader(*param, loaded.narrow(0, offset, rows),
                           LoadedShardId(static_cast<std::int64_t>(shard)));
      offset += rows;
    }
    if (offset != loaded.size(0))
      throw std::runtime_error(layer.prefix() + "." + name +
                               ": packed DeepSeek tensor is larger than its outputs");
  }
  layer.process_weights_after_loading();
}

}  // namespace qvac_grid
