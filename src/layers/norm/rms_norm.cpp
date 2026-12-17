#include "qvac_grid/layers/norm/rms_norm.h"
#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <stdexcept>
#include <string>
#include <tuple>

namespace qvac_grid {
namespace {
// flashinfer.norm.rmsnorm on SM90+: rmsnorm_cute for dtype, hidden, weight
// bias 0, PDL, SM and contiguity, built at run time by the sidecar.
TVMFFISafeCallType rmsnorm_function(const PackageKernels& kernels, std::int64_t hidden,
                                    bool contiguous) {
  int major = 0, minor = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, kernels.device_index()));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, kernels.device_index()));
  const std::string layout = contiguous ? "contiguous" : "strided";
  const std::string function = "flashinfer_rmsnorm_" + layout + "_" + std::to_string(hidden);
  const std::string recipe = "{\"recipe\":\"flashinfer_rmsnorm\",\"parameters\":{"
      "\"dtype\":\"bfloat16\",\"hidden\":" + std::to_string(hidden) +
      ",\"weight_bias\":0.0,\"enable_pdl\":" + (major >= 9 ? "true" : "false") +
      ",\"sm\":" + std::to_string(major * 10 + minor) + ",\"contiguous\":" +
      (contiguous ? "true" : "false") + ",\"function_name\":\"" + function + "\"}}";
  return kernels.cute_dsl_function(
      "flashinfer_cute_rmsnorm_" + layout + "_bf16_" + std::to_string(hidden), recipe, function);
}
}  // namespace

at::Tensor rms_norm(const PackageKernels& kernels, const at::Tensor& x,
    const at::Tensor& weight, double eps) {
  if (!x.is_cuda() || x.get_device() != kernels.device_index() || x.dim() < 2 ||
      x.scalar_type() != at::kBFloat16 || x.stride(-1) != 1 ||
      weight.device() != x.device() || weight.scalar_type() != x.scalar_type() ||
      weight.dim() != 1 || weight.numel() != x.size(-1) || !std::isfinite(eps) || eps <= 0)
    throw std::invalid_argument("rms_norm expects BF16 rows matching the norm weight on the package device");
  // Flatten to 2-D (x.contiguous().reshape(-1, H)).
  const auto rows = x.dim() == 2 ? x : x.contiguous().reshape({-1, x.size(-1)});
  auto output = at::empty(rows.sizes(), rows.options());
  if (!rows.size(0)) return x.dim() == 2 ? output : output.reshape(x.sizes());
  tvm_ffi_call(rmsnorm_function(kernels, rows.size(1), rows.is_contiguous()), x.device(),
      rows, weight, output, rows.size(0), static_cast<float>(eps));
  return x.dim() == 2 ? output : output.reshape(x.sizes());
}

RMSNorm::RMSNorm(ModelWeights& weights, const std::string& name,
    std::int64_t hidden, double eps, const PackageKernels& kernels, const at::Device& device,
    bool with_residual, bool deterministic)
    : eps_(eps), with_residual_(with_residual) {
  if (!device.is_cuda() || hidden <= 0 || !std::isfinite(eps) || eps <= 0)
    throw std::invalid_argument("RMSNorm requires CUDA, positive hidden size and epsilon");
  weight_ = at::empty({hidden}, at::TensorOptions().device(device).dtype(at::kBFloat16));
  weights.add(name, weight_);
  if (deterministic) {
    deterministic_kernels_ = &kernels;
    batch_invariant::prepare_rms_norm(kernels, weight_.scalar_type(), hidden, eps_, with_residual_);
    return;
  }
  contiguous_ = rmsnorm_function(kernels, hidden, true);
  strided_ = rmsnorm_function(kernels, hidden, false);
  if (with_residual) {
    int major = 0, minor = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device.index()));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device.index()));
    const std::string name = "flashinfer_fused_add_rmsnorm_bf16_" + std::to_string(hidden);
    const std::string recipe = "{\"recipe\":\"flashinfer_norm\",\"parameters\":{"
        "\"kind\":\"fused_add_rmsnorm\",\"dtype\":\"bfloat16\",\"hidden\":" + std::to_string(hidden) +
        ",\"weight_bias\":0.0,\"enable_pdl\":" + (major >= 9 ? "true" : "false") +
        ",\"sm\":" + std::to_string(major*10+minor) + ",\"contiguous\":true,\"function_name\":\"" + name + "\"}}";
    residual_ = kernels.cute_dsl_function(name,recipe,name);
  }
}
at::Tensor RMSNorm::forward(const at::Tensor& x) const {
  if (x.dim() < 2 || x.size(-1) != weight_.numel() || x.stride(-1) != 1 ||
      x.device() != weight_.device() || x.scalar_type() != weight_.scalar_type())
    throw std::invalid_argument("RMSNorm expects BF16 rows with the configured width and device");
  if (!x.numel()) return x;
  if (deterministic_kernels_)
    return batch_invariant::rms_norm(x, {weight_.numel()}, weight_, eps_, deterministic_kernels_);
  auto rows = x.dim() == 2 ? x : x.contiguous().reshape({-1, x.size(-1)});
  auto output = at::empty(rows.sizes(), rows.options());
  tvm_ffi_call(rows.is_contiguous() ? contiguous_ : strided_, x.device(),
      rows, weight_, output, rows.size(0), static_cast<float>(eps_));
  return x.dim() == 2 ? output : output.reshape(x.sizes());
}
void RMSNorm::forward_residual(at::Tensor& hidden, at::Tensor& residual) const {
  if (!with_residual_)
    throw std::logic_error("RMSNorm residual kernel was not prepared before capture");
  if (hidden.dim() != 2 || hidden.size(1) != weight_.numel() || hidden.sizes() != residual.sizes() ||
      hidden.device() != weight_.device() || residual.device() != hidden.device() ||
      hidden.scalar_type() != weight_.scalar_type() || residual.scalar_type() != hidden.scalar_type() ||
      !hidden.is_contiguous() || !residual.is_contiguous())
    throw std::invalid_argument("RMSNorm residual expects matching contiguous BF16 rows on its configured device");
  if (!hidden.numel()) return;
  if (deterministic_kernels_) {
    std::tie(hidden, residual) = batch_invariant::fused_add_rms_norm(
        hidden, residual, weight_, eps_, *deterministic_kernels_);
    return;
  }
  tvm_ffi_call(residual_,hidden.device(),hidden,residual,weight_,hidden.size(0),static_cast<float>(eps_));
}
}  // namespace qvac_grid
