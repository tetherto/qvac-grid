#pragma once

#include "qvac_grid/model_loader/model_weights.h"

#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

#include <tvm/ffi/c_api.h>

#include <ATen/ATen.h>

#include <string>

namespace qvac_grid {

// GemmaRMSNorm owns both buffers even when its fused caller uses only weight.
// Checkpoint reloads refresh 1 + weight without replacing either storage.
at::Tensor register_shifted_norm_weight(ModelWeights& weights,
    const std::string& name, at::Tensor& weight);

// GemmaRMSNorm (out = x / rms(x) * (1 + w)) on SM12x:
// sgl_kernel.gemma_(fused_add_)rmsnorm -> flashinfer.norm, CuTe DSL kernels
// compiled with weight_bias=1.0 for the model's hidden size and dtype and the
// device's SM: the package's flashinfer_gemma_{rmsnorm,fused_add_rmsnorm}_
// <dtype>_<H> modules, or built at run time (PackageKernels::
// cute_dsl_function) when it compiles its Python-DSL kernels at run time.
class GemmaRmsNorm final {
 public:
  // Legacy caller retained for Qwen4Exp until its model migration.
  GemmaRmsNorm(TorchCheckpoint& checkpoint, const std::string& weight_name, double eps,
               const PackageKernels& kernels, const at::Device& device);
  GemmaRmsNorm(ModelWeights& weights, const std::string& weight_name, std::int64_t hidden_size, double eps,
               const PackageKernels& kernels, const at::Device& device);

  // [M, H] -> [M, H].
  [[nodiscard]] at::Tensor forward(const at::Tensor& x) const;
  // residual += x; x = norm(residual). Both in place.
  void forward_residual(at::Tensor& x, at::Tensor& residual) const;
  // gemma_weight: 1 + weight in the weight's dtype (torch.add(weight, 1.0,
  // out=gemma_weight)), the weight fused all-reduce + RMSNorm kernels take.
  // Resident from construction and refreshed by the checkpoint loader.
  void prepare_gemma_weight();
  [[nodiscard]] const at::Tensor& gemma_weight() const;
  [[nodiscard]] double eps() const noexcept { return eps_; }

 private:
  const PackageKernels& kernels_;
  at::Tensor weight_;
  at::Tensor gemma_weight_;
  double eps_;
  TVMFFISafeCallType rmsnorm_ = nullptr;
  TVMFFISafeCallType fused_add_rmsnorm_ = nullptr;
};

}  // namespace qvac_grid
