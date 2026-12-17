#pragma once

#include <ATen/ATen.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <utility>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_weight_schema.h"
#include "qvac_grid/model_loader/safetensors.h"

namespace qvac_grid {

enum class DeepseekV4WeightComponent { Target, DSpark };
enum class DeepseekV4PackingKind {
  None,
  GateUp,
  ExpertGateUp,
  ExpertDown,
  CompressorKvGate,
};

struct DeepseekV4WeightSlice {
  std::string checkpoint_name;
  std::string parameter_name;
  std::string shard_file;
  TensorInfo source;
  std::vector<std::int64_t> local_shape;
  DeepseekV4WeightComponent component = DeepseekV4WeightComponent::Target;
  DeepseekV4PackingKind packing = DeepseekV4PackingKind::None;
  std::optional<std::int64_t> tensor_parallel_dimension;
  std::optional<std::int64_t> expert_id;
  std::optional<std::int64_t> packed_shard_id;
  std::int64_t tensor_parallel_rank = 0;
  std::int64_t tensor_parallel_size = 1;
  std::int64_t narrow_start = 0;
  std::int64_t narrow_length = 0;

  [[nodiscard]] std::uint64_t local_element_count() const;
  [[nodiscard]] std::uint64_t local_size_bytes() const;
};

struct DeepseekV4WeightLoadPlan {
  std::vector<DeepseekV4WeightSlice> weights;
  std::uint64_t source_bytes = 0;
  std::uint64_t rank_local_bytes = 0;
  std::size_t target_tensor_count = 0;
  std::size_t dspark_tensor_count = 0;
};

// One-shard-at-a-time checkpoint loader. The callback must consume the span
// before returning; the shard mapping is released before the next file opens.
// The partitions under attention DP: the embedding replicated, wq_b/wo_a/wo_b
// and the attention sink on attention TP, the LM head on attention TP with
// --enable-dp-lm-head. Unset: every sharded tensor partitions over parent TP.
struct DeepseekV4AttentionParallel {
  std::int64_t attn_tp_rank = 0;
  std::int64_t attn_tp_size = 0;  // 0: no attention DP
  bool enable_dp_lm_head = false;
  [[nodiscard]] bool dp_attention() const noexcept { return attn_tp_size > 0; }
};

class DeepseekV4WeightLoader final {
public:
  using Visitor = std::function<void(const DeepseekV4WeightSlice &,
                                     std::span<const std::byte>)>;

  DeepseekV4WeightLoader(std::filesystem::path model_directory,
                         DeepseekV4ModelConfig config,
                         DeepseekV4WeightSchema schema,
                         std::int64_t tensor_parallel_rank,
                         std::int64_t tensor_parallel_size,
                         DeepseekV4AttentionParallel attention = {});

  [[nodiscard]] DeepseekV4WeightLoadPlan plan() const;
  void visit(const DeepseekV4WeightLoadPlan &plan,
             const Visitor &visitor) const;
  [[nodiscard]] at::Tensor load(const DeepseekV4WeightSlice &slice,
                                const at::Device &device) const;

  [[nodiscard]] static std::optional<std::int64_t>
  tensor_parallel_dimension(std::string_view checkpoint_name);
  // The {rank, size} a sharded checkpoint tensor partitions over.
  [[nodiscard]] std::pair<std::int64_t, std::int64_t>
  partition(std::string_view checkpoint_name) const;

private:
  std::filesystem::path model_directory_;
  DeepseekV4ModelConfig config_;
  DeepseekV4WeightSchema schema_;
  std::int64_t rank_ = 0;
  std::int64_t world_size_ = 1;
  DeepseekV4AttentionParallel attention_;
};

} // namespace qvac_grid
