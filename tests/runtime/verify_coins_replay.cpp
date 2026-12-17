#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/sampling/sampler.h"
#include <c10/cuda/CUDAGuard.h>
#include <filesystem>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("usage: verify_coins_replay MANIFEST CASES OUT");
    const at::Device device(at::kCUDA, 0);
    const c10::cuda::CUDAGuard guard(device);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(argv[1]), std::filesystem::path(argv[1]).parent_path());
    qvac_grid::PackageKernels kernels(package, 0);
    std::ifstream input(argv[2]);
    const auto fixture = qvac_grid::json::parse(
        std::string(std::istreambuf_iterator<char>(input), {}));
    std::filesystem::create_directories(argv[3]);
    for (const auto& test : fixture.array()) {
      std::vector<std::int64_t> seeds, lengths;
      for (const auto& value : test.at("seeds").array()) seeds.push_back(value.integer());
      for (const auto& value : test.at("lengths").array()) lengths.push_back(value.integer());
      const auto seed = test.at("seeded").boolean()
          ? at::tensor(seeds, at::kLong).to(device).view(at::kUInt64) : at::Tensor();
      qvac_grid::Sampler sampler(kernels, device, 1234, qvac_grid::SamplingBackend::kPyTorch);
      const auto [coins, final] = sampler.speculative_verify_coins(
          seed, at::tensor(lengths, at::kLong).to(device), lengths.size(), test.at("width").integer());
      for (const auto& [suffix, tensor] : {std::pair{"coins", coins}, {"final", final}}) {
        const auto host = tensor.cpu().contiguous();
        if (host.scalar_type() != at::kFloat || !tensor.is_contiguous() ||
            !host.ge(0).all().item<bool>() || !host.lt(1).all().item<bool>())
          throw std::runtime_error("verify coins must be contiguous float32 in [0,1)");
        std::ofstream output(std::filesystem::path(argv[3]) /
            (test.at("name").string() + "." + suffix), std::ios::binary);
        output.write(static_cast<const char*>(host.data_ptr()), host.nbytes());
        if (!output) throw std::runtime_error("cannot write verify coins");
      }
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
