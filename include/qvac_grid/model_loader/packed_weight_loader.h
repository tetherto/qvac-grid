#pragma once

#include "qvac_grid/layers/linear/linear.h"

namespace qvac_grid {

// A tuple shard id (in_proj_qkv -> outputs 0, 1, 2 of in_proj_qkvz) splits the
// checkpoint tensor into its logical outputs, each loaded with its own index by
// the parameter's loader.
inline void bind_packed_weight_loaders(MergedColumnParallelLinear& module) {
  for (const char* name : {"weight", "weight_scale_inv", "weight_scale", "input_scale"}) {
    auto* parameter = module.parameter(name);
    if (!parameter || !parameter->weight_loader) continue;
    parameter->weight_loader = [&module, original = parameter->weight_loader](
                                   Parameter& param, const at::Tensor& loaded_weight,
                                   const LoadedShardId& loaded_shard_id) {
      const auto* ids = std::get_if<std::vector<std::int64_t>>(&loaded_shard_id);
      if (!ids) return original(param, loaded_weight, loaded_shard_id);
      // Each listed shard's size along the parameter's output dimension.
      std::vector<std::int64_t> split_sizes;
      for (const auto index : *ids) {
        const auto size = module.output_sizes().at(index);
        if (dynamic_cast<const BlockQuantScaleParameter*>(&param)) {
          const auto block = module.quant_method().quant_config()->weight_block_size();
          const auto block_n = param.format_ue8m0 ? 1 : block->at(0);
          split_sizes.push_back((size + block_n - 1) / block_n);
        } else if (dynamic_cast<const PerTensorScaleParameter*>(&param)) {
          split_sizes.push_back(1);
        } else {
          split_sizes.push_back(size);
        }
      }
      std::vector<at::Tensor> chunks;
      if (loaded_weight.numel() == 1)
        chunks.assign(ids->size(), loaded_weight.view(-1));
      else
        chunks = loaded_weight.split_with_sizes(split_sizes, param.output_dim.value_or(0));
      for (std::size_t i = 0; i < ids->size(); ++i) original(param, chunks[i], (*ids)[i]);
    };
  }
}


}  // namespace qvac_grid
