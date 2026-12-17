#include "qvac_grid/models/qwen4_exp/qwen_mtp_input_fusion.h"

#include <stdexcept>

namespace qvac_grid {
namespace {
std::unique_ptr<ReplicatedLinear> make_fc(std::int64_t hidden_size,
                                         const at::Device& device, const PackageKernels& kernels) {
  return std::make_unique<ReplicatedLinear>(2 * hidden_size, hidden_size,
      LinearOptions{.bias = false, .params_dtype = at::kBFloat16,
                    .prefix = "mtp.fc", .device = device, .kernels = &kernels});
}
}  // namespace

Qwen3_5MTPInputFusion::Qwen3_5MTPInputFusion(ModelWeights& weights,
    std::int64_t hidden_size, double eps, const PackageKernels& kernels,
    const at::Device& device)
    : embedding_norm_(std::make_unique<GemmaRmsNorm>(weights,
          "mtp.pre_fc_norm_embedding.weight", hidden_size, eps, kernels, device)),
      hidden_norm_(std::make_unique<GemmaRmsNorm>(weights,
          "mtp.pre_fc_norm_hidden.weight", hidden_size, eps, kernels, device)),
      fc_(make_fc(hidden_size, device, kernels)) {
  weights.add(*fc_, "mtp.fc");
}

Qwen3_5MTPInputFusion::Qwen3_5MTPInputFusion(TorchCheckpoint& checkpoint,
    std::int64_t hidden_size, std::int64_t hc_count, double eps,
    const PackageKernels& kernels, const at::Device& device, ModelWeights* weights) {
  if (hidden_size <= 0 || hc_count <= 0)
    throw std::invalid_argument("MTP input fusion requires positive hidden size and HC count");
  auto make_norm = [&](const std::string& name) {
    if (weights)
      return std::make_unique<GemmaRmsNorm>(*weights, name,
          checkpoint.tensor_info(name).shape.at(0), eps, kernels, device);
    return std::make_unique<GemmaRmsNorm>(checkpoint, name, eps, kernels, device);
  };
  embedding_norm_ = make_norm("mtp.pre_fc_norm_embedding.weight");
  hidden_norm_ = make_norm("mtp.pre_fc_norm_hidden.weight");
  if (hc_count == 1) {
    fc_ = make_fc(hidden_size, device, kernels);
    if (weights) weights->add(*fc_, "mtp.fc");
    else fc_->param("weight").data.copy_(checkpoint.load("mtp.fc.weight", device));
  }
}

at::Tensor Qwen3_5MTPInputFusion::forward(const at::Tensor& embedding,
                                        const at::Tensor& hidden) const {
  const auto normalized_embedding = embedding_norm_->forward(embedding);
  const auto normalized_hidden = hidden_norm_->forward(hidden);
  return fc_->forward(at::cat({normalized_embedding, normalized_hidden}, -1));
}

}  // namespace qvac_grid
