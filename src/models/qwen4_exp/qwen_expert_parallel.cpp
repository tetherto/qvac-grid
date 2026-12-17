#include "qvac_grid/models/qwen4_exp/qwen_expert_parallel.h"

#include "qvac_grid/layers/moe/quant_methods.h"
#include "qvac_grid/layers/quantization/quantization_config.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/kernels/package_kernels.h"

#include <stdexcept>
#include <utility>
#include <vector>

namespace qvac_grid {
QwenExpertParallelMoe::QwenExpertParallelMoe(
    TorchCheckpoint& checkpoint, std::string layer_prefix,
    const QwenModelConfig& config, std::string common_ops_path,
    at::Device device, std::int64_t ep_rank, std::int64_t ep_size,
    QwenExpertQuantization /*quantization*/, std::int64_t verify_width,
    QwenWeightRegistries *weights, std::string moe_runner_backend)
    : device_(device), hidden_size_(config.hidden_size) {
  if (ep_size <= 0 || ep_rank < 0 || ep_rank >= ep_size ||
      config.num_experts % ep_size != 0) {
    throw std::invalid_argument("invalid expert-parallel rank or expert partition");
  }
  const std::int64_t local_experts = config.num_experts / ep_size;
  router_ops_ = std::make_unique<AotOps>(common_ops_path);
  router_ = std::make_unique<QwenRouter>(
      checkpoint, *router_ops_, layer_prefix + "gate.weight",
      config.num_experts_per_tok, device, true,
      qwen_weight_registry(weights, device.index()));
  std::vector<std::int32_t> mapping(config.num_experts, -1);
  for (std::int64_t local = 0; local < local_experts; ++local) {
    mapping[ep_rank * local_experts + local] =
        static_cast<std::int32_t>(local);
  }
  auto local_expert_mapping =
      at::tensor(mapping, at::TensorOptions().dtype(at::kInt)).to(device);
  MoeRunnerConfig moe_config;
  moe_config.num_experts = config.num_experts;
  moe_config.num_local_experts = local_experts;
  moe_config.hidden_size = config.hidden_size;
  moe_config.intermediate_size_per_partition = config.moe_intermediate_size;
  moe_config.top_k = config.num_experts_per_tok;
  MoeWeightSource source{checkpoint, layer_prefix, common_ops_path, device,
                        ep_rank * local_experts,
                        &qwen_package_kernels(device.index()), verify_width,
                        qwen_weight_registry(weights, device.index())};
  auto quant = get_quant_config(checkpoint.model_directory(), {});
  MoeMethodConfig binding;
  // Empty: the server's --moe-runner-backend.
  binding.runner_backend = std::move(moe_runner_backend);
  binding.source.emplace(std::move(source));
  binding.device = device;
  binding.kernels = &qwen_package_kernels(device.index());
  auto experts = std::make_unique<FusedMoE>(moe_config, quant.get(), layer_prefix + "experts",
      std::move(binding), std::move(local_expert_mapping));
  if (auto* registry = qwen_weight_registry(weights, device.index()))
    registry->after_loading.push_back([layer = experts.get()] { layer->process_weights_after_loading(); });
  else experts->process_weights_after_loading();
  experts_ = std::move(experts);
}

at::Tensor QwenExpertParallelMoe::forward(const at::Tensor& hidden) {
  if (hidden.dim() != 2 || hidden.size(0) <= 0 ||
      hidden.size(1) != hidden_size_ || hidden.scalar_type() != at::kBFloat16 ||
      hidden.device() != device_) {
    throw std::invalid_argument(
        "rank-resident expert input must be BF16 [tokens,hidden_size]");
  }
  const auto routing = router_->forward(hidden);
  return experts_->forward(hidden, {routing.weights, routing.indices, routing.logits});
}

}  // namespace qvac_grid
