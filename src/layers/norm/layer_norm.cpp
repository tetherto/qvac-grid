#include "qvac_grid/layers/norm/layer_norm.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <c10/cuda/CUDAGuard.h>
#include <cmath>

namespace qvac_grid {
LayerNorm::LayerNorm(ModelWeights& weights, const std::string& prefix,
    std::int64_t hidden, double eps, const PackageKernels& kernels, const at::Device& device)
    : eps_(eps) {
  if (!device.is_cuda() || device.index() != kernels.device_index() || hidden <= 0 ||
      !std::isfinite(eps) || eps <= 0)
    throw std::invalid_argument("LayerNorm requires positive hidden size/epsilon on the package CUDA device");
  const c10::cuda::CUDAGuard guard(device);
  auto options = at::TensorOptions().device(device).dtype(at::kFloat);
  weight_ = at::ones({hidden}, options);
  bias_ = at::zeros({hidden}, options);
  weights.add(prefix + ".weight", weight_);
  weights.add(prefix + ".bias", bias_);
  // The LayerNorm launches without PDL (enable_pdl=False), independently of
  // the RMSNorm default. H and affine dtype specialize; M/strides/eps do not.
  const std::string name = "flashinfer_layernorm_bf16_fp32_" + std::to_string(hidden);
  function_ = kernels.cute_dsl_function(name,
      "{\"recipe\":\"flashinfer_layernorm\",\"parameters\":{\"dtype\":\"bfloat16\","
      "\"gamma_dtype\":\"float32\",\"hidden\":" + std::to_string(hidden) +
      ",\"enable_pdl\":false,\"function_name\":\"" + name + "\"}}", name);
}
at::Tensor LayerNorm::forward(const at::Tensor& x) const {
  if (x.device() != weight_.device() || x.scalar_type() != at::kBFloat16 ||
      x.dim() != 2 || x.size(1) != weight_.numel() || x.stride(1) != 1 ||
      x.stride(0) % 8 || reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 16)
    throw std::invalid_argument("LayerNorm requires aligned CUDA BF16 [M,H] with unit column stride and FP32 affine parameters");
  const c10::cuda::CUDAGuard guard(x.device());
  auto out = at::empty_like(x);
  if (x.size(0)) tvm_ffi_call(function_, x.device(), out, x, weight_, bias_, x.size(0), eps_);
  return out;
}
}  // namespace qvac_grid
