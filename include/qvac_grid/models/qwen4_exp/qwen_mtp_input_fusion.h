#pragma once

#include "qvac_grid/layers/norm/gemma_rms_norm.h"
#include "qvac_grid/layers/linear/linear.h"

namespace qvac_grid {

// Input side of the Qwen3.5 MTP draft. The Qwen4Exp specialization keeps the
// same norms and standard fusion, overriding only the HC projection.
class Qwen3_5MTPInputFusion {
 public:
  Qwen3_5MTPInputFusion(ModelWeights& weights, std::int64_t hidden_size,
      double eps, const PackageKernels& kernels, const at::Device& device);
  virtual ~Qwen3_5MTPInputFusion() = default;
  [[nodiscard]] virtual at::Tensor forward(const at::Tensor& embedding,
                                            const at::Tensor& hidden) const;

 protected:
  Qwen3_5MTPInputFusion(TorchCheckpoint& checkpoint, std::int64_t hidden_size,
      std::int64_t hc_count, double eps, const PackageKernels& kernels,
      const at::Device& device, ModelWeights* weights = nullptr);
  std::unique_ptr<GemmaRmsNorm> embedding_norm_, hidden_norm_;
  std::unique_ptr<ReplicatedLinear> fc_;
};

class Qwen4ExpMTPInputFusion final : public Qwen3_5MTPInputFusion {
 public:
  Qwen4ExpMTPInputFusion(TorchCheckpoint& checkpoint, std::int64_t hidden_size,
      std::int64_t hc_count, double eps, const PackageKernels& kernels,
      const at::Device& device, const PackageKernels* deterministic_kernels, ModelWeights* weights = nullptr);
  [[nodiscard]] at::Tensor forward(const at::Tensor& embedding,
                                    const at::Tensor& hidden) const override;
 private:
  std::int64_t hidden_size_, hc_count_;
  std::shared_ptr<ReplicatedLinear> fc_embedding_, fc_hidden_;
};

}  // namespace qvac_grid
