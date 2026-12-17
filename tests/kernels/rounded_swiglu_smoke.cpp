// The routed experts' clamped SwiGLU against SGLang:
// tools/upstream_reference/rounded_swiglu_fixture.py runs swiglu_limit_func
// (the non-fast-math rounded_activation kernel on SM90) on DeepSeek V4's
// routed shapes and on every BF16 bit pattern. The native
// shared Marlin launcher silu_and_mul_with_activation_rounding must reproduce it
// bit for bit, and so must the eager clamp / silu / mul it replaced.
//
//   rounded_swiglu_smoke MANIFEST ARTIFACT_DIR DEVICE FIXTURE

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/layers/moe/marlin_runner.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/model_loader/safetensors.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

at::Tensor load(const qvac_grid::SafetensorsFile& file, const std::string& name,
                const at::Device& device) {
  const qvac_grid::TensorInfo& info = file.tensor(name);
  at::ScalarType type;
  if (info.dtype == "BF16") type = at::kBFloat16;
  else if (info.dtype == "F32") type = at::kFloat;
  else throw std::runtime_error("unexpected fixture dtype " + info.dtype);
  at::Tensor host = at::empty(info.shape, at::TensorOptions().dtype(type));
  const auto bytes = file.data(name);
  if (bytes.size() != static_cast<std::size_t>(host.nbytes()))
    throw std::runtime_error("fixture size mismatch for " + name);
  std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
  return host.to(device);
}

bool same_bits(const at::Tensor& a, const at::Tensor& b) {
  return a.sizes() == b.sizes() && at::equal(a.view(at::kShort), b.view(at::kShort));
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5)
      throw std::invalid_argument(
          "usage: rounded_swiglu_smoke MANIFEST ARTIFACT_DIR DEVICE FIXTURE");
    const char* ptx_jit = std::getenv("CUDA_DISABLE_PTX_JIT");
    if (!ptx_jit || std::string(ptx_jit) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    const int device_index = std::stoi(argv[3]);
    c10::cuda::CUDAGuard guard(device_index);
    const at::Device device(at::kCUDA, device_index);
    qvac_grid::AotKernelPackage package(qvac_grid::KernelManifest::from_file(argv[1]), argv[2]);
    const qvac_grid::PackageKernels kernels(
        std::shared_ptr<const qvac_grid::AotKernelPackage>(&package, [](const auto*) {}), device_index);
    const auto ops = qvac_grid::make_marlin_moe_kernels(kernels);
    const qvac_grid::SafetensorsFile fixture(argv[4]);
    int cases = 0;
    int failures = 0;
    for (; fixture.tensors().contains("case" + std::to_string(cases) + ".input"); ++cases) {
      const std::string prefix = "case" + std::to_string(cases) + ".";
      const at::Tensor input = load(fixture, prefix + "input", device);
      const at::Tensor expected = load(fixture, prefix + "output", device);
      const double limit = load(fixture, prefix + "limit", device).cpu().item<float>();
      const std::int64_t d = input.size(1) / 2;
      at::Tensor output = at::empty({input.size(0), d}, input.options());
      ops.silu_and_mul_with_activation_rounding(input, output, limit);
      const at::Tensor eager =
          at::silu(at::clamp_max(input.narrow(1, 0, d), limit)) *
          at::clamp(input.narrow(1, d, d), -limit, limit);
      std::string mismatch;
      // NaN results compare by bits: both sides must produce the same NaN.
      if (!same_bits(output, expected)) mismatch += " kernel";
      if (!same_bits(eager, expected)) mismatch += " eager";
      std::cout << "case " << cases << " rows=" << input.size(0)
                << (mismatch.empty() ? ": identical" : ": DIFFERS:") << mismatch << '\n';
      failures += !mismatch.empty();
    }
    if (cases == 0) throw std::runtime_error("the fixture has no cases");
    std::cout << "rounded_swiglu_smoke: " << cases - failures << "/" << cases
              << " cases bit-identical to upstream\n";
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "rounded_swiglu_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
