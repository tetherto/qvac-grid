#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace qvac_grid {

// The model owns name routing. LinearBase/ModelWeights own parameter loading;
// neither shared abstraction needs to know the architecture name.
std::string deepseek_v41_remap_weight_name(std::string name);
struct DeepseekV41WeightRoute {
  std::string parameter;
  std::string shard;  // "0"/"1" for dense stacks; w1/w2/w3 for experts.
  std::int64_t expert{-1};
  // A pair loads only once both pieces have arrived, in this order.
  std::string pair_part;  // q/kv for wqkv_a, kv/gate for compressor.
  bool skip{false};
};
DeepseekV41WeightRoute deepseek_v41_weight_route(
    std::string_view checkpoint_name, std::int64_t num_hidden_layers,
    std::int64_t num_experts, bool fuse_wqa_wkv,
    const std::unordered_set<std::string>& parameters);

// Engram layout: hash columns consume one shared sequence of primes.
// Metadata only; no allocation of the potentially hundreds-of-GB table.
struct DeepseekV41EngramLayout {
  std::vector<std::vector<std::int64_t>> column_bounds;
  static DeepseekV41EngramLayout build(
      std::int64_t layers, std::int64_t max_ngram_size,
      std::int64_t n_heads, std::int64_t vocab_size);
  std::pair<std::int64_t, std::int64_t> shard_range(
      std::size_t layer, std::int64_t num_embeddings,
      std::int64_t tp_rank, std::int64_t tp_size) const;
};
}  // namespace qvac_grid
