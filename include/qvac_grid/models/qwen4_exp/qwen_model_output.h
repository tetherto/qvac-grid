#pragma once

#include "qvac_grid/layers/norm/gemma_rms_norm.h"
#include "qvac_grid/models/qwen4_exp/qwen_hyperconnection.h"

namespace qvac_grid {

// The model's final hidden state and the input to LogitsProcessor can differ:
// Qwen4Exp keeps HC branches for the next draft step, but mixes them for logits.
struct QwenModelOutput {
  at::Tensor logits_hidden;
  at::Tensor hidden;
};

class Qwen3_5ModelOutput {
 public:
  Qwen3_5ModelOutput(ModelWeights& weights, const std::string& prefix,
      std::int64_t hidden_size, double eps, const PackageKernels& kernels,
      const at::Device& device);
  virtual ~Qwen3_5ModelOutput() = default;
  [[nodiscard]] virtual QwenModelOutput forward(
      at::Tensor hidden, at::Tensor residual = {}) const;

 protected:
  Qwen3_5ModelOutput() = default;

 private:
  std::unique_ptr<GemmaRmsNorm> norm_;
};

class Qwen4ExpModelOutput final : public Qwen3_5ModelOutput {
 public:
  Qwen4ExpModelOutput(TorchCheckpoint& checkpoint, const std::string& prefix,
      const at::Device& device, std::int64_t hc_count, std::int64_t hidden_size,
      std::int64_t hc_lowrank, double eps, ModelWeights* weights = nullptr);
  [[nodiscard]] QwenModelOutput forward(
      at::Tensor hidden, at::Tensor residual = {}) const override;

 private:
  QwenHyperConnection mixer_;
};

} // namespace qvac_grid
