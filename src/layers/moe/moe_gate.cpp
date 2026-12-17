#include "qvac_grid/layers/moe/moe_gate.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <ATen/cuda/CUDAContextLight.h>
#include <cublas_v2.h>
#include <dlfcn.h>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
MoEGate::MoEGate(ModelWeights& weights, const std::string& prefix,
    int64_t hidden, int64_t experts, at::ScalarType dtype,
    const at::Device& device, const PackageKernels& kernels) {
  if (!device.is_cuda() || hidden <= 0 || experts <= 0 ||
      (dtype != at::kFloat && dtype != at::kBFloat16))
    throw std::invalid_argument("MoEGate requires CUDA BF16 or FP32 weights");
  weight = at::empty({experts, hidden}, at::TensorOptions().device(device).dtype(dtype));
  e_score_correction_bias = at::empty({experts}, weight.options().dtype(at::kFloat));
  weights.add(prefix + ".weight", weight);
  weights.add(prefix + ".e_score_correction_bias", e_score_correction_bias);
  if (dtype == at::kBFloat16 && kernels.has_module("tiny_gemm_schedule_probe")) {
    target_tiny_ = std::make_unique<TinyGemm>(kernels, experts, hidden, at::kFloat);
    return;
  }
  int major = 0, sms = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device.index()));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device.index()));
  // tiny_gemm eligibility and its default N split.
  const auto threads = hidden / 16;
  if (dtype == at::kBFloat16 && major >= 9 && experts < hidden && hidden % 16 == 0 &&
      threads % 32 == 0 && threads >= 16 && threads <= 1024) {
    int64_t split = 1;
    for (int64_t d = 1; d <= std::min(experts, threads/16); ++d)
      if (experts % d == 0) { split = d; if (experts/d <= sms) break; }
    const auto name = "sgl_kernel_jit_tiny_n_gemm_" + std::to_string(experts) + "_" +
        std::to_string(hidden) + "_16_" + std::to_string(split) + "_fp32_t_true_bf16_t";
    tiny_ = kernels.tvm_function(name, "run");
  } else if (dtype == at::kBFloat16 && major >= 9 && experts >= hidden) {
    throw std::invalid_argument("MoEGate: tiny-K package binding is not installed");
  }
}
at::Tensor MoEGate::forward(const at::Tensor& x) const {
  if (x.dim() != 2 || x.size(1) != weight.size(1) || x.device() != weight.device() ||
      x.scalar_type() != at::kBFloat16 || !x.is_contiguous())
    throw std::invalid_argument("MoEGate requires contiguous BF16 [tokens, hidden]");
  if (weight.scalar_type() == at::kFloat) return at::linear(x.to(at::kFloat), weight);
  // The packaged kernel up to the rows its shape is qualified for, cuBLAS above.
  if (target_tiny_ && x.size(0) <= target_tiny_->max_rows()) return target_tiny_->forward(x, weight);
  auto output = at::empty({x.size(0), weight.size(0)}, x.options().dtype(at::kFloat));
  if (!x.size(0)) return output;
  if (tiny_ && x.size(0) <= 16) {
    tvm_ffi_call(tiny_, x.device(), x, weight, output);
    return output;
  }
  using Gemm = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t,
      int, int, int, const void*, const void*, cudaDataType_t, int,
      const void*, cudaDataType_t, int, const void*, void*, cudaDataType_t,
      int, cublasComputeType_t, cublasGemmAlgo_t);
  static const auto gemm = [] {
    auto symbol = dlsym(RTLD_DEFAULT, "cublasGemmEx");
    if (!symbol) throw std::runtime_error("MoEGate: LibTorch runtime does not expose cublasGemmEx");
    return reinterpret_cast<Gemm>(symbol);
  }();
  if (x.size(0) > std::numeric_limits<int>::max()) throw std::invalid_argument("MoEGate: too many rows");
  const float alpha = 1, beta = 0;
  const auto status = gemm(at::cuda::getCurrentCUDABlasHandle(), CUBLAS_OP_T, CUBLAS_OP_N,
      weight.size(0), x.size(0), weight.size(1), &alpha, weight.data_ptr(), CUDA_R_16BF,
      weight.size(1), x.data_ptr(), CUDA_R_16BF, weight.size(1), &beta, output.data_ptr(),
      CUDA_R_32F, weight.size(0), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("MoEGate: cuBLAS launch failed");
  return output;
}
} // namespace qvac_grid
