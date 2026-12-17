#pragma once
#include "qvac_grid/layers/moe/shared_experts.h"
#include <ATen/ATen.h>
#include <functional>
#include <optional>
#include <string>
#include <variant>

namespace qvac_grid {
class PackageKernels;
// Models own routing, independently of FusedMoE.
enum class TopKOutputFormat { Standard, Bypassed };
struct TopKConfig {
  int64_t top_k = 0;
  bool use_grouped_topk = false;
  std::optional<int64_t> topk_group, num_expert_group;
  bool renormalize = true;
  SharedExpertsConfig shared_experts;
  int64_t num_shared_topk_slots() const {
    return shared_experts.num_shared_topk_slots();
  }
  at::Tensor correction_bias;
  std::optional<double> routed_scaling_factor;
  bool apply_routed_scaling_factor_on_output = false;
  std::optional<double> fused_shared_experts_scaling_factor;
  std::string scoring_func = "softmax";
  bool sqrtsoftplus_log1p = false;
  TopKOutputFormat output_format = TopKOutputFormat::Standard;
};
struct StandardTopKOutput {
  at::Tensor topk_weights, topk_ids, router_logits;
};
struct BypassedTopKOutput {
  at::Tensor hidden_states, router_logits;
  TopKConfig topk_config;
  std::optional<int64_t> num_token_non_padded;
};
using TopKOutput = std::variant<StandardTopKOutput, BypassedTopKOutput>;
using TopKKernel = std::function<StandardTopKOutput(
    const at::Tensor &, const at::Tensor &, const TopKConfig &,
    const std::optional<int64_t> &)>;
// Bindings to existing compiled operations; selection belongs to
// TopK, while model/package wrappers may still supply their native ABI.
struct TopKDeviceOps {
  std::function<std::pair<at::Tensor, at::Tensor>(const at::Tensor&,
      const at::Tensor&, int64_t, double, bool)> sqrtsoftplus;
  std::function<std::pair<at::Tensor, at::Tensor>(const at::Tensor&,
      const at::Tensor&, const at::Tensor&, double)> hash;
};
class TopK {
public:
  explicit TopK(TopKConfig config, TopKKernel kernel = {});
  TopK(TopKConfig config, PackageKernels& kernels, const at::Device& device);
  TopK(TopKConfig config, const TopKDeviceOps& ops);
  StandardTopKOutput
  forward(const at::Tensor &hidden_states, const at::Tensor &router_logits,
          std::optional<int64_t> num_token_non_padded = {}) const;
  TopKOutput forward_output(const at::Tensor &hidden_states,
      const at::Tensor &router_logits,
      std::optional<int64_t> num_token_non_padded = {}) const;
  const TopKConfig &config() const { return config_; }

private:
  TopKConfig config_;
  TopKKernel kernel_;
};
// CPU oracle of torch-native routing; never a device fallback.
StandardTopKOutput select_experts_cpu(const at::Tensor &, const at::Tensor &,
                                      const TopKConfig &,
                                      std::optional<int64_t> = {});
using HashTopKKernel = std::function<StandardTopKOutput(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const TopKConfig&, std::optional<int64_t>)>;
class HashTopK {
public:
  HashTopK(TopKConfig config, int64_t num_experts, int64_t vocab_size,
          HashTopKKernel kernel = {}, at::Tensor mapping = {});
  HashTopK(TopKConfig config, int64_t num_experts, int64_t vocab_size,
          const TopKDeviceOps& ops, at::Tensor mapping);
  StandardTopKOutput forward(const at::Tensor& hidden_states,
      const at::Tensor& router_logits, const at::Tensor& input_ids,
      std::optional<int64_t> num_token_non_padded = {}) const;
  at::Tensor tid2eid; // checkpoint-owned integer mapping
  StandardTopKOutput
  forward_cpu(const at::Tensor &hidden_states, const at::Tensor &router_logits,
              const at::Tensor &input_ids,
              std::optional<int64_t> num_token_non_padded = {}) const;

private:
  TopKConfig config_;
  int64_t num_experts_;
  HashTopKKernel kernel_;
};
} // namespace qvac_grid
