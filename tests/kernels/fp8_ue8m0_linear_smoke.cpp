// UE8M0 block-FP8 linears against SGLang: tools/upstream_reference/
// fp8_ue8m0_linear_fixture.py runs
// sglang_per_token_group_quant_fp8(scale_ue8m0=True) and
// deepgemm_w8a8_block_fp8_linear_with_fallback(act_scale_ue8m0=True) on
// DeepSeek V4's TP4 block-FP8 shapes and saves inputs and outputs. The shared
// per_token_group_quant_fp8 (UE8M0, row-major fp32 scales) and
// deepgemm_w8a8_block_fp8_linear must reproduce the FP8 codes, the scales and
// the GEMM output bit for bit.
//
//   fp8_ue8m0_linear_smoke MANIFEST ARTIFACT_DIR DEVICE FIXTURE

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/safetensors.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

at::Tensor load(const qvac_grid::SafetensorsFile& file, const std::string& name,
                const at::Device& device) {
  const qvac_grid::TensorInfo& info = file.tensor(name);
  at::ScalarType type;
  if (info.dtype == "BF16") type = at::kBFloat16;
  else if (info.dtype == "F32") type = at::kFloat;
  else if (info.dtype == "F8_E4M3") type = at::kFloat8_e4m3fn;
  else throw std::runtime_error("unexpected fixture dtype " + info.dtype);
  at::Tensor host = at::empty(info.shape, at::TensorOptions().dtype(type));
  const auto bytes = file.data(name);
  if (bytes.size() != static_cast<std::size_t>(host.nbytes()))
    throw std::runtime_error("fixture size mismatch for " + name);
  std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
  return host.to(device);
}

bool same_bytes(const at::Tensor& a, const at::Tensor& b) {
  return a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() &&
         at::equal(a.contiguous().view(at::kByte), b.contiguous().view(at::kByte));
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5)
      throw std::invalid_argument(
          "usage: fp8_ue8m0_linear_smoke MANIFEST ARTIFACT_DIR DEVICE FIXTURE");
    const char* ptx_jit = std::getenv("CUDA_DISABLE_PTX_JIT");
    if (!ptx_jit || std::string(ptx_jit) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    const int device_index = std::stoi(argv[3]);
    c10::cuda::CUDAGuard guard(device_index);
    const at::Device device(at::kCUDA, device_index);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(argv[1]), argv[2]);
    qvac_grid::PackageKernels kernels(package, device_index);
    const qvac_grid::SafetensorsFile fixture(argv[4]);
    int cases = 0;
    int failures = 0;
    for (; fixture.tensors().contains("case" + std::to_string(cases) + ".input"); ++cases) {
      const std::string prefix = "case" + std::to_string(cases) + ".";
      const auto get = [&](const char* name) { return load(fixture, prefix + name, device); };
      const at::Tensor input = get("input");
      const at::Tensor weight = get("weight");
      const at::Tensor weight_scale = get("weight_scale");
      const auto group_size = input.size(1) / get("scale").size(1);
      const auto [q, scale] = qvac_grid::per_token_group_quant_fp8(kernels, input, group_size, true);
      const at::Tensor output = qvac_grid::deepgemm_w8a8_block_fp8_linear(
          kernels, input, weight, weight_scale, true, group_size);
      // The exact-scale call (column-major, TMA-aligned) keeps its values.
      const auto [exact_q, exact_scale] = qvac_grid::per_token_group_quant_fp8(kernels, input, group_size);
      std::string mismatch;
      if (!same_bytes(q, get("q"))) mismatch += " q";
      if (!same_bytes(scale, get("scale"))) mismatch += " scale";
      if (!same_bytes(output, get("output"))) mismatch += " output";
      if (!same_bytes(exact_scale.contiguous(), get("exact_scale"))) mismatch += " exact_scale";
      std::cout << "case " << cases << " M=" << input.size(0) << " N=" << weight.size(0)
                << " K=" << input.size(1) << " group=" << group_size << (mismatch.empty() ? ": identical" : ": DIFFERS:")
                << mismatch << '\n';
      failures += !mismatch.empty();
    }
    if (cases == 0) throw std::runtime_error("the fixture has no cases");
    std::cout << "fp8_ue8m0_linear_smoke: " << cases - failures << "/" << cases
              << " cases bit-identical to upstream\n";
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "fp8_ue8m0_linear_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
