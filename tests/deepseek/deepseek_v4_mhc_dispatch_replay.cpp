#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_hyperconnection.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_weights.h"
#include "qvac_grid/model_loader/kernel_manifest.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdlib>
#include <cstdint>
#include <memory>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
std::uint64_t fnv1a(const at::Tensor& tensor) {
  const at::Tensor bytes = tensor.cpu().contiguous().view(at::kByte).flatten();
  const auto* data = bytes.const_data_ptr<std::uint8_t>();
  std::uint64_t hash = 14695981039346656037ULL;
  for (std::int64_t i = 0; i < bytes.numel(); ++i) {
    hash ^= data[i];
    hash *= 1099511628211ULL;
  }
  return hash;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5 && argc != 6) throw std::runtime_error(
        "usage: deepseek_v4_hyperconnection_smoke MODEL MANIFEST ARTIFACTS "
        "DEVICE [UPSTREAM_REFERENCE_DIRECTORY]");
    if (!std::getenv("CUDA_DISABLE_PTX_JIT") ||
        std::string(std::getenv("CUDA_DISABLE_PTX_JIT")) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    const int device = std::stoi(argv[4]);
    c10::cuda::CUDAGuard guard(device);
    auto config = qvac_grid::DeepseekV4ModelConfig::from_model_directory(argv[1]);
    qvac_grid::DeepseekV4Weights weights(
        argv[1], config, 0, 4, at::Device(at::kCUDA, device));
    weights.load_target(1);
    qvac_grid::AotKernelPackage package(
        qvac_grid::KernelManifest::from_file(argv[2]), argv[3]);
    package.preflight("DeepseekV4ForCausalLM", "sm90", 4);
    // DeepGEMM kernels are compiled by the PackageKernels sidecar.
    qvac_grid::PackageKernels deep_gemm_kernels(
        std::shared_ptr<const qvac_grid::AotKernelPackage>(&package, [](const auto*) {}), device);
    qvac_grid::DeepGemmAot& deep_gemm = deep_gemm_kernels.deep_gemm();
    qvac_grid::DeepseekAotOps ops(package, device);
    qvac_grid::DeepseekV4Hyperconnection hyper(
        weights, config, ops, deep_gemm, 0, "attn");
    auto options = at::TensorOptions().device(at::kCUDA, device).dtype(at::kFloat);
    const auto norm = weights.tensor("model.layers.0.input_layernorm.weight").to(at::kBFloat16).contiguous();
    for (const auto rows : {1, 2, 8, 32, 33, 48, 256, 257}) {
      auto residual = at::sin(at::arange(rows * config.hc_mult * config.hidden_size, options) * 0.0001)
          .to(at::kBFloat16).reshape({rows, config.hc_mult, config.hidden_size}).contiguous();
      auto pre = hyper.pre(residual, norm);
      auto separate = hyper.pre_then_norm(residual, norm);
      auto branch = pre.layer_input * 0.25;
      auto post = hyper.post(branch, residual, pre.post, pre.combine);
      auto standalone = hyper.hc_post(branch, residual, pre.post, pre.combine);
      auto fused = hyper.fused_post_pre(branch, residual, pre.post, pre.combine, norm);
      std::cout << "RESULT " << rows;
      for (const auto& tensor : {pre.layer_input, pre.post, pre.combine,
          separate.layer_input, separate.post, separate.combine, post, standalone,
          fused.residual, fused.pre.layer_input, fused.pre.post, fused.pre.combine})
        std::cout << ' ' << fnv1a(tensor);
      std::cout << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
