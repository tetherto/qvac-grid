#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_linear.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_weights.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/model_loader/kernel_manifest.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <cstdlib>
#include <cstdint>
#include <memory>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5) {
      throw std::runtime_error(
          "usage: deepseek_v4_linear_smoke MODEL MANIFEST ARTIFACT_DIR DEVICE");
    }
    const char* ptx_jit = std::getenv("CUDA_DISABLE_PTX_JIT");
    require(ptx_jit && std::string(ptx_jit) == "1",
            "CUDA_DISABLE_PTX_JIT=1 is required");
    const int device = std::stoi(argv[4]);
    c10::cuda::CUDAGuard guard(device);
    const auto config =
        qvac_grid::DeepseekV4ModelConfig::from_model_directory(argv[1]);
    qvac_grid::DeepseekV4Weights weights(
        argv[1], config, 0, 4, at::Device(at::kCUDA, device));
    weights.load_target(1);
    qvac_grid::AotKernelPackage package(
        qvac_grid::KernelManifest::from_file(argv[2]), argv[3]);
    package.preflight("DeepseekV4ForCausalLM", "sm90", 4);
    qvac_grid::DeepseekAotOps ops(package, device);
    // DeepGEMM kernels are compiled by the PackageKernels sidecar.
    qvac_grid::PackageKernels deep_gemm_kernels(
        std::shared_ptr<const qvac_grid::AotKernelPackage>(&package, [](const auto*) {}), device);
    qvac_grid::DeepGemmAot& deep_gemm = deep_gemm_kernels.deep_gemm();
    // wq_a as the model builds its projections: a ReplicatedLinear with the
    // checkpoint's Fp8Config, loaded from DeepseekV4Weights (kept there for
    // the reference below).
    qvac_grid::ReplicatedLinear linear(
        config.hidden_size, config.q_lora_rank,
        qvac_grid::deepseek_v4_linear_options(
            weights, deep_gemm.kernels(), "model.layers.0.self_attn.wq_a"));
    qvac_grid::deepseek_v4_load_linear(
        linear, weights, {"model.layers.0.self_attn.wq_a"},
        /*keep_sources=*/true);
    require(linear.quant_method().name() == std::string_view("Fp8LinearMethod"),
            "DeepSeek wq_a is not an Fp8LinearMethod layer");

    const auto options = at::TensorOptions()
                             .device(at::kCUDA, device)
                             .dtype(at::kBFloat16);
    at::Tensor input =
        at::sin(at::arange(5 * config.hidden_size,
                           options.dtype(at::kFloat)) * 0.001)
            .to(at::kBFloat16)
            .reshape({5, config.hidden_size});
    const at::Tensor output = linear.forward(input.contiguous());
    // scale_fmt "ue8m0": power-of-two, row-major activation scales.
    const auto [input_fp8, input_scale] = qvac_grid::per_token_group_quant_fp8(
        deep_gemm_kernels, input.contiguous(), 128, true);
    const at::Tensor input_dequant =
        input_fp8.to(at::kFloat) * input_scale.repeat_interleave(128, 1);
    const at::Tensor& weight =
        weights.tensor("model.layers.0.self_attn.wq_a.weight");
    const at::Tensor& scale =
        weights.tensor("model.layers.0.self_attn.wq_a.weight_scale_inv");
    const at::Tensor weight_dequant =
        weight.to(at::kFloat).view({8, 128, 32, 128}) *
        scale.view({8, 1, 32, 1});
    const at::Tensor reference =
        at::matmul(input_dequant, weight_dequant.reshape_as(weight).t())
            .to(at::kBFloat16);
    require(output.sizes() == at::IntArrayRef({5, config.q_lora_rank}),
            "DeepSeek wq_a output shape mismatch");
    require(at::allclose(output, reference, 0.03, 0.03),
            "checkpoint-backed DeepSeek wq_a differs from reference");
    require(cudaDeviceSynchronize() == cudaSuccess,
            "DeepSeek checkpoint-backed dense projection failed");
    const at::Tensor output_cpu = output.cpu().contiguous().view(at::kByte);
    const auto* bytes = output_cpu.const_data_ptr<std::uint8_t>();
    std::uint64_t fnv1a = 14695981039346656037ULL;
    for (std::int64_t index = 0; index < output_cpu.numel(); ++index) {
      fnv1a ^= bytes[index];
      fnv1a *= 1099511628211ULL;
    }
    std::cout << "component=deepseek_v4_replicated_linear\n"
              << "projection=wq_a\n"
              << "shape=" << output.sizes() << "\n"
              << "sum=" << output.to(at::kFloat).sum().item<float>() << "\n"
              << "fnv1a=" << fnv1a << "\n";
    require(fnv1a == 11556657762856778284ULL,
            "DeepSeek dense projection numerical fixture mismatch");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "deepseek_v4_linear_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
