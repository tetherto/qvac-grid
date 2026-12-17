#pragma once

#include "qvac_grid/models/deepseek_v4/deepseek_v4_weights.h"
#include "qvac_grid/layers/linear/linear.h"

#include <string>
#include <vector>

namespace qvac_grid {

class PackageKernels;

// DeepSeek V4's dense projections are the shared parallel linears: the
// attention's wqkv_a (or wq_a and wkv) and the indexer's wq_b and weights_proj
// are ReplicatedLinear, wq_b ColumnParallelLinear, wo_b RowParallelLinear
// (reduce_results stays with the caller), the shared experts' gate_up_proj
// MergedColumnParallelLinear and down_proj RowParallelLinear, DSpark's
// main_proj ReplicatedLinear. Their quant_method comes from the checkpoint's
// quantization config (Fp8Config, [128, 128] blocks, scale_fmt "ue8m0":
// Fp8LinearMethod). wo_a stays model-owned (its fp8 einsum reads the weight
// directly).
//
// DeepseekV4Weights streams the checkpoint one shard file at a time and
// keeps only this rank's partition, under the names load_weights maps the
// checkpoint to (".scale" -> ".weight_scale_inv",
// w1 / w3 packed into gate_up_proj). Its tensors are therefore presharded:
// the layers are built with use_presharded_weights and every parameter
// loads through its own weight_loader.

// LinearOptions for a DeepSeek V4 projection `prefix`: no bias, BF16
// params, this rank's TP group, presharded weights, the kernel package; the
// checkpoint's quantization config when `quantized` (the Indexer's
// weights_proj is built unquantized).
[[nodiscard]] LinearOptions deepseek_v4_linear_options(const DeepseekV4Weights& weights,
                                                       const PackageKernels& kernels,
                                                       std::string prefix, bool quantized = true,
                                                       bool attention_tp = false);

// load_weights for one layer, then process_weights_after_loading. Every
// parameter <module>.<name> the layer's method created is loaded from
// DeepseekV4Weights with its dtype unchanged:
// - one module loads as it is;
// - several modules are concatenated along the output rows and load as
//   one tensor (the fused wqkv_a);
// - a MergedColumnParallelLinear's module is the packed stack of its
//   outputs, which loads shard by shard (gate_up_proj shards 0 and 1).
// The source tensors leave DeepseekV4Weights unless `keep_sources`, so the
// rank holds one copy.
void deepseek_v4_load_linear(LinearBase& layer, DeepseekV4Weights& weights,
                             const std::vector<std::string>& modules, bool keep_sources = false);

}  // namespace qvac_grid
