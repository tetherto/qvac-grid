#include "qvac_grid/models/qwen4_exp/qwen_model_output.h"
#include <stdexcept>

namespace qvac_grid {
Qwen4ExpModelOutput::Qwen4ExpModelOutput(TorchCheckpoint& checkpoint,
    const std::string& prefix, const at::Device& device,
    std::int64_t hc_count, std::int64_t hidden_size,
    std::int64_t hc_lowrank, double eps, ModelWeights* weights)
    : mixer_(checkpoint, prefix + ".hyper_connection_mixer.", device,
          false, hc_count, hidden_size, hc_lowrank, eps, true, weights) {}

QwenModelOutput Qwen4ExpModelOutput::forward(
    at::Tensor hidden, at::Tensor residual) const {
  // Qwen4Exp decoder layers finish with no separate residual.
  if (residual.defined())
    throw std::invalid_argument("Qwen4Exp final mixer requires HC branches without a residual");
  return {mixer_.mix(hidden).mixed, hidden};
}
} // namespace qvac_grid
