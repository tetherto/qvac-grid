#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_moe.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_weights.h"
#include "qvac_grid/model_loader/kernel_manifest.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <memory>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
std::uint64_t hash(const at::Tensor& value) {
  at::Tensor bytes = value.cpu().contiguous().view(at::kByte).flatten();
  const auto* data = bytes.const_data_ptr<std::uint8_t>();
  std::uint64_t result = 14695981039346656037ULL;
  for (std::int64_t i = 0; i < bytes.numel(); ++i) {
    result ^= data[i];
    result *= 1099511628211ULL;
  }
  return result;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5) throw std::runtime_error(
        "usage: deepseek_v4_nonhash_route_smoke MODEL MANIFEST ARTIFACT_DIR DEVICE");
    if (!std::getenv("CUDA_DISABLE_PTX_JIT") ||
        std::string(std::getenv("CUDA_DISABLE_PTX_JIT")) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    const int device = std::stoi(argv[4]);
    c10::cuda::CUDAGuard guard(device);
    auto config = qvac_grid::DeepseekV4ModelConfig::from_model_directory(argv[1]);
    // The fixture covers routing only, which no expert runner changes. Marlin
    // ships in the package; the SM90 default (FlashInfer MXFP4) would compile
    // its module on first use, which can take over an hour.
    config.moe_runner_backend = "marlin";
    constexpr std::int64_t layer = 3;
    qvac_grid::DeepseekV4Weights weights(argv[1], config, 0, 4,
                                   at::Device(at::kCUDA, device));
    weights.load_target(layer + 1);
    qvac_grid::AotKernelPackage package(qvac_grid::KernelManifest::from_file(argv[2]), argv[3]);
    package.preflight("DeepseekV4ForCausalLM", "sm90", 4);
    qvac_grid::DeepseekAotOps ops(package, device);
    // DeepGEMM kernels are compiled by the PackageKernels sidecar.
    qvac_grid::PackageKernels deep_gemm_kernels(
        std::shared_ptr<const qvac_grid::AotKernelPackage>(&package, [](const auto*) {}), device);
    qvac_grid::DeepGemmAot& deep_gemm = deep_gemm_kernels.deep_gemm();
    qvac_grid::DeepseekV2MoE moe(weights, config, ops, deep_gemm, layer, 4);
    const auto options = at::TensorOptions().device(at::kCUDA, device);
    at::Tensor input = at::cos(
        at::arange(5 * config.hidden_size, options.dtype(at::kFloat)) * 0.0007)
        .to(at::kBFloat16).reshape({5, config.hidden_size}).contiguous();
    at::Tensor ids = at::tensor({9419, 1, 7, 1024, 129279},
                                options.dtype(at::kLong));
    const auto routing = moe.route(input, ids);
    if (hash(routing.logits) != 17273665730312969397ULL ||
        hash(routing.weights) != 17886273040771743833ULL ||
        hash(routing.ids) != 11791151001479652786ULL)
      throw std::runtime_error(
          "DeepSeek non-hash routing numerical fixture mismatch: router_fnv1a=" +
          std::to_string(hash(routing.logits)) + " weights_fnv1a=" +
          std::to_string(hash(routing.weights)) + " ids_fnv1a=" + std::to_string(hash(routing.ids)));
    std::cout << "component=deepseek_v4_nonhash_route\n"
              << "router_sum=" << routing.logits.sum().item<float>() << "\n"
              << "weights_sum=" << routing.weights.sum().item<float>() << "\n"
              << "ids_sum=" << routing.ids.sum().item<std::int64_t>() << "\n"
              << "router_fnv1a=" << hash(routing.logits) << "\n"
              << "weights_fnv1a=" << hash(routing.weights) << "\n"
              << "ids_fnv1a=" << hash(routing.ids) << "\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "deepseek_v4_nonhash_route_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
