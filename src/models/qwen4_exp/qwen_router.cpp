#include "qvac_grid/models/qwen4_exp/qwen_router.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "qvac_grid/model_executor/debug_tensor_dump.h"
#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/layers/moe/topk_triton.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

namespace qvac_grid {
QwenRouter::QwenRouter(TorchCheckpoint &checkpoint, const AotOps &ops,
                       std::string weight_name, std::int64_t selected_experts,
                       const at::Device &device, bool fused_router, ModelWeights *weights)
    : ops_(&ops),
      selected_experts_(selected_experts) {
  dump_name_ = weight_name.substr(0, weight_name.rfind(".weight"));
  if (const auto at = dump_name_.find("language_model."); at != std::string::npos)
    dump_name_.erase(at, std::string("language_model.").size());
  const auto shape = checkpoint.tensor_info(weight_name).shape;
  if (shape.size() != 2 || selected_experts_ <= 0 || selected_experts_ > shape[0])
    throw std::runtime_error("invalid router dimensions");
  LinearOptions options{.bias = false,
                        .params_dtype = checkpoint.view(weight_name).scalar_type(),
                        .prefix = weight_name.substr(0, weight_name.rfind(".weight")),
                        .device = device};
  gate_ = std::make_unique<ReplicatedLinear>(shape[1], shape[0], options);
  if (weights) weights->add(*gate_, options.prefix);
  else load_weights(*gate_, checkpoint, {{options.prefix, {}}});
  TopKConfig config;
  config.top_k = selected_experts_;
  if (fused_router || deterministic_inference())
    kernels_ = &qwen_package_kernels(device.index());
  fused_router_ = fused_router;
  TopKKernel kernel;
  if (fused_router) {
    topk_ = std::make_unique<TopK>(config, *kernels_, device);
  } else {
    kernel = [this](const at::Tensor& hidden, const at::Tensor& logits,
                    const TopKConfig&, const std::optional<int64_t>& non_padded) {
      if (non_padded)
        throw std::invalid_argument("softmax router does not accept a padding bound");
      return route(hidden, logits);
    };
  }
  if (!topk_) topk_ = std::make_unique<TopK>(config, std::move(kernel));
}

QwenTopKOutput QwenRouter::forward(const at::Tensor &hidden_states) const {
  if (hidden_states.dim() != 2 || hidden_states.size(1) != gate_->input_size() ||
      hidden_states.device() != gate_->device()) {
    throw std::runtime_error(
        "Qwen router input is incompatible with its weight");
  }

  // ReplicatedLinear produces BF16 logits, which the Triton router consumes
  // directly (promoting inside the kernel).
  at::Tensor logits = deterministic_inference()
      ? batch_invariant::linear(hidden_states, weight(), kernels_)
      : gate_->forward(hidden_states);
  auto output = topk_->forward(hidden_states, logits);
  if (fused_router_) {
    debug_tensor_dump(dump_name_, logits);
    debug_tensor_dump(dump_name_.substr(0, dump_name_.rfind('.')) + ".topk.0", output.topk_weights);
    debug_tensor_dump(dump_name_.substr(0, dump_name_.rfind('.')) + ".topk.1", output.topk_ids);
  }
  return {output.topk_weights, output.topk_ids, output.router_logits};
}

StandardTopKOutput QwenRouter::route(const at::Tensor& hidden_states,
                                     at::Tensor logits) const {
  // Without the kernel package (component tests): sgl_kernel topk_softmax on
  // FP32 logits.
  logits = logits.to(at::kFloat);
  at::Tensor weights =
      at::empty({hidden_states.size(0), selected_experts_}, logits.options());
  at::Tensor indices = at::empty({hidden_states.size(0), selected_experts_},
                                 logits.options().dtype(at::kInt));
  ops_->topk_softmax(weights, indices, logits, true);
  return {std::move(weights), std::move(indices), std::move(logits)};
}

} // namespace qvac_grid
