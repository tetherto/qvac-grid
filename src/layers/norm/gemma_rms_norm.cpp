#include "qvac_grid/layers/norm/gemma_rms_norm.h"

#include "qvac_grid/kernels/tvm_ffi_call.h"

#include <ATen/cuda/CUDAContext.h>

#include <stdexcept>

namespace qvac_grid {

namespace {

// flashinfer.norm's compile-cache key for gemma_(fused_add_)rmsnorm on a
// contiguous BF16 [M, H] input: weight_bias 1.0, PDL on devices that
// support it (SM 9.0 and newer), the device's SM.
TVMFFISafeCallType norm_function(const PackageKernels& kernels, const std::string& kind,
                                 std::int64_t hidden, const at::Device& device) {
  // The driver attributes, not LibTorch's cudaDeviceProp (whose layout
  // follows LibTorch's CUDA build, not the headers this file is compiled with).
  int major = 0, minor = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device.index()) !=
          cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device.index()) !=
          cudaSuccess)
    throw std::runtime_error("could not query the compute capability");
  const int sm = major * 10 + minor;
  const std::string name = "flashinfer_gemma_" + kind + "_bf16_" + std::to_string(hidden);
  const std::string entry =
      "{\"recipe\":\"flashinfer_norm\",\"parameters\":{\"kind\":\"" + kind +
      "\",\"dtype\":\"bfloat16\",\"hidden\":" + std::to_string(hidden) +
      ",\"weight_bias\":1.0,\"enable_pdl\":" + (sm >= 90 ? "true" : "false") +
      ",\"sm\":" + std::to_string(sm) + ",\"contiguous\":true,\"function_name\":\"" +
      name + "\"}}";
  return kernels.cute_dsl_function(name, entry, name);
}

}  // namespace

at::Tensor register_shifted_norm_weight(ModelWeights& weights,
    const std::string& name, at::Tensor& weight) {
  weight.zero_();
  auto gemma_weight = at::ones_like(weight);
  weights.add(name, weight, [gemma_weight](Parameter& param,
      const at::Tensor& source, const LoadedShardId&) mutable {
    if (param.data.sizes() != source.sizes())
      throw std::invalid_argument("shifted norm checkpoint weight shape mismatch");
    param.data.copy_(source);
    gemma_weight.copy_(param.data).add_(1.0);
  });
  return gemma_weight;
}

GemmaRmsNorm::GemmaRmsNorm(TorchCheckpoint& checkpoint, const std::string& weight_name,
                           double eps, const PackageKernels& kernels,
                           const at::Device& device)
    : kernels_(kernels),
      weight_(checkpoint.load(weight_name, device).to(at::kBFloat16).contiguous()),
      gemma_weight_(at::add(weight_, 1.0)),
      eps_(eps),
      rmsnorm_(norm_function(kernels, "rmsnorm", weight_.size(0), device)),
      fused_add_rmsnorm_(norm_function(kernels, "fused_add_rmsnorm", weight_.size(0), device)) {}

GemmaRmsNorm::GemmaRmsNorm(ModelWeights& weights, const std::string& weight_name, std::int64_t hidden_size,
                           double eps, const PackageKernels& kernels,
                           const at::Device& device)
    : kernels_(kernels),
      weight_(at::empty({hidden_size}, at::TensorOptions().device(device).dtype(at::kBFloat16))),
      eps_(eps),
      rmsnorm_(norm_function(kernels, "rmsnorm", weight_.size(0), device)),
      fused_add_rmsnorm_(norm_function(kernels, "fused_add_rmsnorm", weight_.size(0), device)) {
  gemma_weight_ = register_shifted_norm_weight(weights, weight_name, weight_);
}

at::Tensor GemmaRmsNorm::forward(const at::Tensor& x) const {
  if (x.dim() != 2 || !x.is_contiguous() || x.scalar_type() != at::kBFloat16)
    throw std::invalid_argument("GemmaRmsNorm expects a contiguous bf16 [M, H] input");
  at::Tensor out = at::empty_like(x);
  tvm_ffi_call(rmsnorm_, x.device(), x, weight_, out, static_cast<std::int64_t>(x.size(0)),
               eps_);
  return out;
}

void GemmaRmsNorm::prepare_gemma_weight() {
  gemma_weight_.copy_(weight_).add_(1.0);
}

const at::Tensor& GemmaRmsNorm::gemma_weight() const {
  return gemma_weight_;
}

void GemmaRmsNorm::forward_residual(at::Tensor& x, at::Tensor& residual) const {
  if (x.sizes() != residual.sizes() || !x.is_contiguous() || !residual.is_contiguous())
    throw std::invalid_argument("GemmaRmsNorm residual mismatch");
  tvm_ffi_call(fused_add_rmsnorm_, x.device(), x, residual, weight_,
               static_cast<std::int64_t>(x.size(0)), eps_);
}

}  // namespace qvac_grid
