#include "qvac_grid/models/qwen4_exp/qwen_model_output.h"

namespace qvac_grid {
Qwen3_5ModelOutput::Qwen3_5ModelOutput(ModelWeights& weights,
    const std::string& prefix, std::int64_t hidden_size, double eps,
    const PackageKernels& kernels, const at::Device& device)
    : norm_(std::make_unique<GemmaRmsNorm>(weights, prefix + ".norm.weight",
          hidden_size, eps, kernels, device)) {}

QwenModelOutput Qwen3_5ModelOutput::forward(
    at::Tensor hidden, at::Tensor residual) const {
  if (residual.defined()) norm_->forward_residual(hidden, residual);
  else hidden = norm_->forward(hidden);
  return {hidden, hidden};
}
} // namespace qvac_grid
