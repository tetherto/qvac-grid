#pragma once

#include "qvac_grid/models/deepseek_v4/deepseek_v4_weight_loader.h"
#include "qvac_grid/layers/quantization/quantization_config.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <stdexcept>
#include <unordered_map>

namespace qvac_grid {

// Rank-local parameter storage with packed-parameter loading.
// Expert shards are assembled directly into one tensor per layer/parameter;
// the full checkpoint and per-expert GPU tensors are never materialized.
class DeepseekV4Weights final {
 public:
  DeepseekV4Weights(std::filesystem::path model_directory,
                    DeepseekV4ModelConfig config,
                    std::int64_t tensor_parallel_rank,
                    std::int64_t tensor_parallel_size,
                    at::Device device,
                    DeepseekV4AttentionParallel attention = {});

  void load_target(std::int64_t layer_limit = 0);
  void load_dspark();
  // attach_shared_modules: vocabulary views share the target's storage.
  void share_target_vocabulary(const DeepseekV4Weights& target) {
    for (auto name : {"model.embed_tokens.weight", "lm_head.weight"}) {
      if (!tensors_.emplace(name, target.tensor(name)).second)
        throw std::logic_error("DSpark shared vocabulary already installed");
    }
  }

  [[nodiscard]] bool contains(std::string_view name) const;
  [[nodiscard]] const at::Tensor& tensor(std::string_view name) const;
  [[nodiscard]] at::Tensor take_tensor(std::string_view name);
  [[nodiscard]] std::size_t tensor_count() const noexcept {
    return tensors_.size();
  }
  [[nodiscard]] std::uint64_t allocated_bytes() const noexcept;
  [[nodiscard]] const DeepseekV4ModelConfig& config() const noexcept {
    return config_;
  }
  // The checkpoint's quantization config (DeepseekV4ForCausalLM has no
  // packed_modules_mapping), which the model's linear layers are built with;
  // null when unquantized.
  [[nodiscard]] const QuantizationConfig* quant_config() const noexcept {
    return quant_config_.get();
  }
  [[nodiscard]] const at::Device& device() const noexcept { return device_; }
  // The TP partition the tensors were streamed for.
  [[nodiscard]] std::int64_t tensor_parallel_rank() const noexcept {
    return rank_;
  }
  [[nodiscard]] std::int64_t tensor_parallel_size() const noexcept {
    return world_size_;
  }
  // The partition of the attention projections and sink: attention TP
  // under attention DP, otherwise parent TP.
  [[nodiscard]] const DeepseekV4AttentionParallel& attention_parallel() const noexcept {
    return attention_;
  }
  [[nodiscard]] std::int64_t attention_tp_rank() const noexcept {
    return attention_.dp_attention() ? attention_.attn_tp_rank : rank_;
  }
  [[nodiscard]] std::int64_t attention_tp_size() const noexcept {
    return attention_.dp_attention() ? attention_.attn_tp_size : world_size_;
  }

 private:
  std::filesystem::path model_directory_;
  DeepseekV4ModelConfig config_;
  DeepseekV4WeightSchema schema_;
  std::int64_t rank_{};
  std::int64_t world_size_{};
  DeepseekV4AttentionParallel attention_;
  at::Device device_;
  std::unordered_map<std::string, at::Tensor> tensors_;
  std::unique_ptr<QuantizationConfig> quant_config_;
};

}  // namespace qvac_grid
