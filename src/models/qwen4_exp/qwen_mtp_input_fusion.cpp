#include "qvac_grid/models/qwen4_exp/qwen_mtp_input_fusion.h"
#include "qvac_grid/models/qwen4_exp/qwen4_exp_weight_loader.h"

namespace qvac_grid {
Qwen4ExpMTPInputFusion::Qwen4ExpMTPInputFusion(TorchCheckpoint& checkpoint,
    std::int64_t hidden_size, std::int64_t hc_count, double eps,
    const PackageKernels& kernels, const at::Device& device,
    const PackageKernels* deterministic_kernels, ModelWeights* weights)
    : Qwen3_5MTPInputFusion(checkpoint, hidden_size, hc_count, eps, kernels, device, weights),
      hidden_size_(hidden_size), hc_count_(hc_count) {
  if (hc_count_ > 1) {
    LinearOptions options{.bias = false, .prefix = "mtp.fc_embedding",
        .device = device, .kernels = deterministic_kernels};
    fc_embedding_ = qwen_load_linear(checkpoint, std::make_shared<ReplicatedLinear>(
        hidden_size_, hidden_size_, options), weights);
    options.prefix = "mtp.fc_hidden";
    fc_hidden_ = qwen_load_linear(checkpoint, std::make_shared<ReplicatedLinear>(
        hidden_size_, hidden_size_, options), weights);
  }
}

at::Tensor Qwen4ExpMTPInputFusion::forward(const at::Tensor& embedding,
                                          const at::Tensor& hidden) const {
  if (hc_count_ == 1) {
    const auto normalized_embedding = embedding_norm_->forward(embedding);
    const auto normalized_hidden = hidden_norm_->forward(hidden);
    return fc_->forward(at::cat({normalized_embedding, normalized_hidden}, -1));
  }
  const auto projected_embedding = fc_embedding_->forward(embedding_norm_->forward(embedding));
  const auto projected_hidden = fc_hidden_->forward(
      hidden_norm_->forward(hidden).view({-1, hc_count_, hidden_size_}));
  return (projected_embedding.unsqueeze(1) + projected_hidden).view_as(hidden);
}
}  // namespace qvac_grid
