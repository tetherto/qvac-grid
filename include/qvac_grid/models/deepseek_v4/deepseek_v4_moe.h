#pragma once

#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/layers/moe/moe_runner.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_linear.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_weights.h"
#include "qvac_grid/layers/moe/mxfp4_marlin.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <memory>
#include <string>
#include <variant>

namespace qvac_grid {

struct DeepseekV4RoutingOutput {
  at::Tensor logits;
  at::Tensor weights;
  at::Tensor ids;
};

// The DeepSeek V2 MoE block, used by V4.
class DeepseekV2MoE final {
public:
  DeepseekV2MoE(DeepseekV4Weights &weights, const DeepseekV4ModelConfig &config,
                DeepseekAotOps &ops, DeepGemmAot &deep_gemm,
                std::int64_t layer_id, std::int64_t tensor_parallel_size);
  DeepseekV2MoE(DeepseekV4Weights &weights, const DeepseekV4ModelConfig &config,
                DeepseekAotOps &ops, DeepGemmAot &deep_gemm,
                std::string parameter_prefix, bool hash_routing,
                std::int64_t tensor_parallel_size);

  // Bind an already loaded parameter graph. The caller owns the linears and
  // config and hands over the logical MXFP4 expert tensors, which the
  // selected MXFP4 method pads and repacks. This is also the V4.1 path, with
  // checkpoint-driven routing; the runner comes from config.moe_runner_backend
  // or --moe-runner-backend (unset: TRT-LLM on SM100/SM103, Marlin elsewhere).
  // Expert parallelism (--ep-size dividing TP): the routed experts are the
  // rank's MoE EP group's contiguous block of n_routed_experts / ep_size
  // experts, moe_intermediate_size split over the moe_tp_size = TP / EP ranks
  // of the group; the dispatcher maps foreign experts to -1 and the TP
  // all-reduce sums the blocks. Shared experts keep the TP partition.
  DeepseekV2MoE(const DeepseekV4ModelConfig& config, DeepseekAotOps& ops,
      std::int64_t num_sms, LinearBase& shared_gate_up, LinearBase& shared_down,
      const at::Tensor& gate, const at::Tensor& correction_bias,
      at::Tensor w13, at::Tensor w2, at::Tensor s13, at::Tensor s2,
      std::int64_t tensor_parallel_size, bool sqrtsoftplus_log1p,
      const PackageKernels* kernels = nullptr,
      std::int64_t expert_parallel_size = 1, std::int64_t expert_parallel_rank = 0);
  DeepseekV2MoE(const DeepseekV4ModelConfig& config, DeepseekAotOps& ops,
      std::int64_t num_sms, LinearBase& shared_gate_up, LinearBase& shared_down,
      const at::Tensor& gate, const at::Tensor& correction_bias,
      std::variant<Mxfp4MoeWeights, Nvfp4MoeWeights> weights,
      std::int64_t tensor_parallel_size, bool sqrtsoftplus_log1p,
      const PackageKernels* kernels = nullptr,
      std::int64_t expert_parallel_size = 1, std::int64_t expert_parallel_rank = 0);

  [[nodiscard]] DeepseekV4RoutingOutput
  route(const at::Tensor &hidden_states, const at::Tensor &input_ids,
        const at::Tensor& correction_bias_alt = {},
        std::optional<std::int64_t> bias_alt_token_id = std::nullopt,
        double renormalize_epsilon = 0.0) const;
  // Leaves the given rows (bool [tokens, 1]; undefined: none) out of the
  // routed-expert dispatch: their ids become -1, which the Marlin alignment
  // places in its skipped inactive prefix and whose output rows it zeroes.
  // Only for rows whose MoE output is discarded (MLP-sync padding). Other
  // runners keep the normal routing of those rows.
  void exclude_rows(DeepseekV4RoutingOutput &routing, const at::Tensor &rows) const;
  [[nodiscard]] at::Tensor shared_expert(const at::Tensor &hidden_states) const;
  [[nodiscard]] at::Tensor
  routed_experts(const at::Tensor &hidden_states,
                 const DeepseekV4RoutingOutput &routing) const;
  // Return the expert outputs, routing weights and row mapping for collective postprocessing.
  [[nodiscard]] bool supports_prequantized_rows() const {
    return experts_->supports_prequantized_rows();
  }
  [[nodiscard]] std::vector<at::Tensor> prequantize_rows(const at::Tensor& x) const {
    return experts_->prequantize_rows(x);
  }
  [[nodiscard]] at::Tensor prequant_input_scale() const { return experts_->prequant_input_scale(); }
  void set_prequant_input_scale(const at::Tensor& a) const { experts_->set_prequant_input_scale(a); }
  [[nodiscard]] bool supports_deferred_finalize() const {
    return experts_->supports_deferred_finalize();
  }
  DeferredFinalizeOutput routed_experts_deferred(const at::Tensor& hidden,
                                                const DeepseekV4RoutingOutput& routing) const;
  // A defined destination (the child's consumed input rows) receives the
  // finalized rows when the expert method supports it; use the result.
  at::Tensor finish_expert_rows(const DeferredFinalizeOutput&, std::int64_t start,
                                const at::Tensor& shared,
                                const at::Tensor& destination = {}) const;
  [[nodiscard]] MarlinMoeTrace
  routed_experts_trace(const at::Tensor &hidden_states,
                       const DeepseekV4RoutingOutput &routing,
                       const MarlinMoeTrace *replay_alignment = nullptr) const;
  [[nodiscard]] const at::Tensor &routed_w13() const noexcept {
    return experts_->w13_weight;
  }
  [[nodiscard]] const at::Tensor &routed_w2() const noexcept {
    return experts_->w2_weight;
  }
  [[nodiscard]] const at::Tensor &routed_w13_scale() const noexcept {
    return experts_->w13_weight_scale;
  }
  [[nodiscard]] const at::Tensor &routed_w2_scale() const noexcept {
    return experts_->w2_weight_scale;
  }

private:
  std::unique_ptr<FusedMoE> experts_;
  // Runner selected when binding the loaded graph.
  std::string runner_backend_;
  const DeepseekV4ModelConfig *config_{};
  DeepseekAotOps *ops_{};
  // The device's SM count (the Marlin MoE workspace is sized by it).
  std::int64_t num_sms_{};
  MarlinMoeKernels marlin_kernels_;
  // The shared experts' gate_up_proj and down_proj (reduce_results=False; the
  // decoder layer reduces).
  std::unique_ptr<MergedColumnParallelLinear> shared_gate_up_;
  std::unique_ptr<RowParallelLinear> shared_down_;
  LinearBase *shared_gate_up_view_{};
  LinearBase *shared_down_view_{};
  const at::Tensor *gate_weight_{};
  std::unique_ptr<TopK> topk_;
  std::unique_ptr<HashTopK> hash_topk_;
  bool sqrtsoftplus_log1p_ = false;
};

} // namespace qvac_grid
