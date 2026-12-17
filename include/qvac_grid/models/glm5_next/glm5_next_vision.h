#pragma once

#include "qvac_grid/models/glm5_next/glm5_next_config.h"
#include "qvac_grid/model_loader/model_weights.h"
#include "qvac_grid/kernels/aot_kernel_package.h"
#include <array>
#include <string_view>

namespace qvac_grid {
struct Glm5NextVisionInput;
class RotaryEmbedding;

// The GLM5-Next vision tower. Registers directly into the target's
// ModelWeights: an executable owner of its existing vision residency, not an
// additional tower loaded alongside it. The normal target loader remains owner.
class Glm5NextVisionModel {
 public:
  using Grid = std::vector<std::array<std::int64_t,3>>;
  using Reduce = std::function<at::Tensor(at::Tensor)>;
  Glm5NextVisionModel(ModelWeights&,const Glm5NextConfig&,const QuantizationConfig*,
      const at::Device&,LinearParallelGroup,const PackageKernels* = nullptr,
      const AutotuneTable* = nullptr);
  ~Glm5NextVisionModel();
  Glm5NextVisionModel(const Glm5NextVisionModel&) = delete;
  Glm5NextVisionModel& operator=(const Glm5NextVisionModel&) = delete;
  // VisionAttention backend for this device and --mm-attention-backend (empty
  // or "auto" = unset), through the shared vision selector. Before capture.
  void prepare_attention(const PackageKernels&,std::string_view mm_attention_backend);
  std::shared_ptr<const Glm5NextVisionInput> prepare(const at::Tensor& pixels,const Grid&) const;
  at::Tensor forward(const Glm5NextVisionInput&,const Reduce&) const;
  // Differential inspection calls the production components on fixed inputs.
  at::Tensor patch_embed(const at::Tensor&) const;
  at::Tensor block(std::size_t,const at::Tensor&,const Glm5NextVisionInput&,const Reduce&) const;
  at::Tensor post_layernorm(const at::Tensor&) const;
  at::Tensor downsample(const at::Tensor&) const;
  at::Tensor merge(const at::Tensor&,const Reduce&) const;
  std::int64_t omitted_resident_bytes(std::int64_t context,
      std::int64_t steps, std::int64_t drafts) const;
  RotaryEmbedding& rotary_embedding() const;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace qvac_grid
