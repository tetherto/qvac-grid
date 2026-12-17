#pragma once
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/model_loader/model_weights.h"
#include "qvac_grid/layers/attention/vision_attention.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <string_view>

namespace qvac_grid {
// The vision encoder is replicated on each language TP rank. It shares the
// target's ModelWeights residency.
class DeepseekV41VisionModel {
 public:
  DeepseekV41VisionModel(ModelWeights&,const json::Value&,const at::Device&,
                        const PackageKernels* = nullptr);
  ~DeepseekV41VisionModel();
  // The vision attention backend: --mm-attention-backend, else the platform
  // default (SM9x FA3, SM10x FA4, other CUDA Triton). Call before serving.
  void prepare_attention(const PackageKernels&,KernelSelection,std::string_view mm_attention_backend);
  at::Tensor patch_embed(const at::Tensor&) const;
  std::pair<at::Tensor,at::Tensor> positions(std::int64_t h,std::int64_t w) const;
  at::Tensor block(std::size_t,const at::Tensor&,const VisionAttentionMetadata&,
                   const at::Tensor&,const at::Tensor&) const;
  at::Tensor normalize(const at::Tensor&) const;
  at::Tensor align(const at::Tensor&,std::int64_t h,std::int64_t w) const;
  at::Tensor forward(const at::Tensor&,std::int64_t h,std::int64_t w) const;
  at::Tensor image_span(const at::Tensor&,std::int64_t h,std::int64_t w) const;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
std::pair<at::Tensor,at::Tensor> deepseek_v41_vision_rotary(
    const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&);
} // namespace qvac_grid
