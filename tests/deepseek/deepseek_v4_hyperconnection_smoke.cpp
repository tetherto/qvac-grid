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

at::Tensor reference_tensor(
    const std::filesystem::path& directory, std::string_view name,
    at::IntArrayRef shape, at::ScalarType dtype, const at::Device& device) {
  const std::filesystem::path path =
      directory / (std::string(name) + ".bin");
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) throw std::runtime_error("could not open " + path.string());
  const std::streamsize size = input.tellg();
  input.seekg(0);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
  if (size != 0 &&
      !input.read(reinterpret_cast<char*>(bytes.data()), size))
    throw std::runtime_error("could not read " + path.string());
  const std::int64_t elements =
      std::accumulate(shape.begin(), shape.end(), std::int64_t{1},
                      std::multiplies<>());
  const std::int64_t expected =
      elements * static_cast<std::int64_t>(c10::elementSize(dtype));
  if (size != expected)
    throw std::runtime_error("invalid reference byte count for " +
                             std::string(name));
  return at::from_blob(
             bytes.data(), {size},
             at::TensorOptions().device(at::kCPU).dtype(at::kByte))
      .clone()
      .view(dtype)
      .reshape(shape)
      .to(device);
}

void compare_reference(
    std::string_view name, const at::Tensor& actual,
    const std::filesystem::path& directory, double max_tolerance,
    double mean_tolerance) {
  const at::Tensor expected = reference_tensor(
      directory, name, actual.sizes(), actual.scalar_type(), actual.device());
  const at::Tensor error =
      (actual.to(at::kFloat) - expected.to(at::kFloat)).abs();
  const double maximum = error.max().item<double>();
  const double mean = error.mean().item<double>();
  std::cout << name << "_reference_max_abs_error=" << maximum << "\n"
            << name << "_reference_mean_abs_error=" << mean << "\n";
  if (maximum > max_tolerance || mean > mean_tolerance)
    throw std::runtime_error("DeepSeek mHC upstream reference mismatch: " +
                             std::string(name));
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
    at::Tensor residual =
        at::sin(at::arange(3 * config.hc_mult * config.hidden_size, options) *
                0.0001)
            .to(at::kBFloat16)
            .reshape({3, config.hc_mult, config.hidden_size})
            .contiguous();
    at::Tensor norm_weight =
        weights.tensor("model.layers.0.input_layernorm.weight")
            .to(at::kBFloat16)
            .contiguous();
    auto pre = hyper.pre(residual, norm_weight);
    at::Tensor branch = pre.layer_input * 0.25;
    at::Tensor output = hyper.post(branch, residual, pre.post, pre.combine);
    if (pre.layer_input.sizes() != at::IntArrayRef({3, config.hidden_size}) ||
        pre.post.sizes() != at::IntArrayRef({3, config.hc_mult}) ||
        pre.combine.sizes() != at::IntArrayRef({3, config.hc_mult, config.hc_mult}) ||
        output.sizes() != residual.sizes())
      throw std::runtime_error("DeepSeek hyperconnection shape mismatch");
    if (fnv1a(pre.layer_input) != 13142280306052050107ULL ||
        fnv1a(pre.post) != 12139170086500193888ULL ||
        fnv1a(pre.combine) != 1184240158998974100ULL ||
        fnv1a(output) != 7216248037016974979ULL)
      throw std::runtime_error(
          "DeepSeek hyperconnection numerical fixture mismatch");
    constexpr std::int64_t kLargeTokens = 48;
    at::Tensor large_residual =
        at::sin(at::arange(
                    kLargeTokens * config.hc_mult * config.hidden_size,
                    options) *
                0.0001)
            .to(at::kBFloat16)
            .reshape({kLargeTokens, config.hc_mult, config.hidden_size})
            .contiguous();
    auto large_pre = hyper.pre(large_residual, norm_weight);
    at::Tensor large_branch = large_pre.layer_input * 0.25;
    at::Tensor large_post = hyper.post(
        large_branch, large_residual, large_pre.post, large_pre.combine);
    auto large_next = hyper.pre(large_post, norm_weight);
    auto large_fused = hyper.fused_post_pre(
        large_branch, large_residual, large_pre.post, large_pre.combine,
        norm_weight);
    if (!at::equal(large_fused.residual, large_post) ||
        !at::equal(large_fused.pre.layer_input, large_next.layer_input) ||
        !at::equal(large_fused.pre.post, large_next.post) ||
        !at::equal(large_fused.pre.combine, large_next.combine))
      throw std::runtime_error(
          "DeepSeek large-batch MHC fallback mismatch");
    std::cout << "component=deepseek_v4_hyperconnection\n"
              << "layer_input_sum=" << pre.layer_input.to(at::kFloat).sum().item<float>() << "\n"
              << "post_sum=" << pre.post.sum().item<float>() << "\n"
              << "combine_sum=" << pre.combine.sum().item<float>() << "\n"
              << "output_sum=" << output.to(at::kFloat).sum().item<float>() << "\n"
              << "layer_input_fnv1a=" << fnv1a(pre.layer_input) << "\n"
              << "post_fnv1a=" << fnv1a(pre.post) << "\n"
              << "combine_fnv1a=" << fnv1a(pre.combine) << "\n"
              << "output_fnv1a=" << fnv1a(output) << "\n"
              << "large_batch_fallback=true\n";
    if (argc == 6) {
      const std::filesystem::path reference(argv[5]);
      compare_reference(
          "layer_input", pre.layer_input, reference, 0.0005, 0.00001);
      compare_reference("post", pre.post, reference, 0.000002, 0.0000003);
      compare_reference("combine", pre.combine, reference, 0.00001, 0.000001);
      compare_reference("output", output, reference, 0.004, 0.000002);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "deepseek_v4_hyperconnection_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
