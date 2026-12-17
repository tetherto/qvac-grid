// SM100 UE8M0 DeepGEMM block-FP8 linears against a reference fixture: weight
// requantization, activation quantization with packed, TMA-aligned UE8M0
// scales, and the GEMM, on GLM-5.3's rank-local block-FP8 shapes (TP4 and
// TP8) on an SM100-family GPU. With the package's data (kernel_dispatch
// "block_fp8_gemm" with packed UE8M0 scales):
// - requant_weight_ue8m0 must reproduce the requantized FP8 weight and the
//   packed scales (values and MN-major, TMA-aligned strides) bit for bit,
//   requant_block_scale_ue8m0_for_deepgemm must do the same in place, and
//   inverse_transform_scale_ue8m0 must round-trip the packed scales;
// - per_token_group_quant_fp8_packed_ue8m0 must reproduce the FP8 codes and
//   packed scales, and deepgemm_w8a8_block_fp8_linear the GEMM output, bit
//   for bit;
// - against the fp32 product of the same quantized operands the output must
//   stay within mean |out - ref| / mean |ref| < 0.001; the error against the BF16
//   activation times the dequantized original checkpoint weight (the
//   quantization error of FP8 codes with UE8M0 scales) is reported, with a
//   loose sanity bound of 0.1.
//
//   fp8_ue8m0_deepgemm_sm100_smoke MANIFEST ARTIFACT_DIR DEVICE FIXTURE

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/parameter.h"
#include "qvac_grid/model_loader/safetensors.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

at::Tensor load(const qvac_grid::SafetensorsFile& file, const std::string& name,
                const at::Device& device) {
  const qvac_grid::TensorInfo& info = file.tensor(name);
  at::ScalarType type;
  if (info.dtype == "BF16") type = at::kBFloat16;
  else if (info.dtype == "F32") type = at::kFloat;
  else if (info.dtype == "F8_E4M3") type = at::kFloat8_e4m3fn;
  else if (info.dtype == "I32") type = at::kInt;
  else throw std::runtime_error("unexpected fixture dtype " + info.dtype);
  at::Tensor host = at::empty(info.shape, at::TensorOptions().dtype(type));
  const auto bytes = file.data(name);
  if (bytes.size() != static_cast<std::size_t>(host.nbytes()))
    throw std::runtime_error("fixture size mismatch for " + name);
  std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
  return host.to(device);
}

// The bytes of a fresh row-major copy (contiguous() keeps the strides of
// size-1 dims, which a byte view rejects).
at::Tensor bytes_of(const at::Tensor& t) {
  return at::empty(t.sizes(), t.options()).copy_(t).view({-1}).view(at::kByte);
}

bool same_bytes(const at::Tensor& a, const at::Tensor& b) {
  return a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() &&
         at::equal(bytes_of(a), bytes_of(b));
}

double relative_error(const at::Tensor& output, const at::Tensor& reference) {
  return (output.to(at::kFloat) - reference).abs().mean().item<double>() /
         reference.abs().mean().item<double>();
}

// Packed UE8M0 scales [MN, G4]: MN-major with the TMA-aligned stride.
bool packed_layout(const at::Tensor& s) {
  return s.scalar_type() == at::kInt && s.dim() == 2 && s.stride(0) == 1 &&
         s.stride(1) == (s.size(0) + 3) / 4 * 4;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5)
      throw std::invalid_argument(
          "usage: fp8_ue8m0_deepgemm_sm100_smoke MANIFEST ARTIFACT_DIR DEVICE FIXTURE");
    const char* ptx_jit = std::getenv("CUDA_DISABLE_PTX_JIT");
    if (!ptx_jit || std::string(ptx_jit) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    const int device_index = std::stoi(argv[3]);
    c10::cuda::CUDAGuard guard(device_index);
    const at::Device device(at::kCUDA, device_index);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(argv[1]), argv[2]);
    qvac_grid::PackageKernels kernels(package, device_index);
    if (!qvac_grid::package_deep_gemm_scale_ue8m0(kernels)) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: the package's DeepGEMM does not take UE8M0 "
                   "scales\n";
      return 0;
    }
    const qvac_grid::SafetensorsFile fixture(argv[4]);
    const std::array<std::int64_t, 2> block{128, 128};
    int failures = 0;
    int shapes = 0;
    std::vector<at::Tensor> req_weights, req_scales;
    for (; fixture.tensors().contains("shape" + std::to_string(shapes) + ".weight"); ++shapes) {
      const std::string prefix = "shape" + std::to_string(shapes) + ".";
      const at::Tensor weight = load(fixture, prefix + "weight", device);
      const at::Tensor weight_scale = load(fixture, prefix + "weight_scale", device);
      const at::Tensor up_w = load(fixture, prefix + "req_weight", device);
      const at::Tensor up_s = load(fixture, prefix + "req_scale", device);
      const auto [req_w, req_s] = qvac_grid::requant_weight_ue8m0(weight, weight_scale, block);
      // The load hook on a layer's parameters.
      qvac_grid::Parameter w_param(weight.clone());
      qvac_grid::Parameter s_param(weight_scale.clone());
      const bool hooked = qvac_grid::requant_block_scale_ue8m0_for_deepgemm(
          kernels, w_param, s_param, block, at::kBFloat16);
      const bool again = qvac_grid::requant_block_scale_ue8m0_for_deepgemm(
          kernels, w_param, s_param, block, at::kBFloat16);
      std::string mismatch;
      if (!same_bytes(req_w, up_w)) mismatch += " req_weight";
      if (!same_bytes(req_s, up_s) || !packed_layout(req_s)) mismatch += " req_scale";
      if (!hooked || again || !s_param.format_ue8m0 || !same_bytes(w_param.data, up_w) ||
          !same_bytes(s_param.data, up_s) || !packed_layout(s_param.data))
        mismatch += " hook";
      if (weight.size(0) % 128 == 0) {
        const at::Tensor fp32 = qvac_grid::inverse_transform_scale_ue8m0(req_s, weight.size(0));
        if (!at::equal(qvac_grid::transform_scale_ue8m0(fp32, weight.size(0)), req_s))
          mismatch += " inverse";
      }
      std::cout << "shape " << shapes << " N=" << weight.size(0) << " K=" << weight.size(1)
                << " requant" << (mismatch.empty() ? ": identical" : ": DIFFERS:") << mismatch
                << '\n';
      failures += !mismatch.empty();
      req_weights.push_back(req_w);
      req_scales.push_back(req_s);
    }
    int cases = 0;
    double worst = 0, worst_q = 0;
    for (; fixture.tensors().contains("case" + std::to_string(cases) + ".input"); ++cases) {
      const std::string prefix = "case" + std::to_string(cases) + ".";
      const auto get = [&](const char* name) { return load(fixture, prefix + name, device); };
      const auto shape = get("shape").cpu().item<std::int32_t>();
      const at::Tensor input = get("input");
      const at::Tensor& weight = req_weights.at(shape);
      const at::Tensor& weight_scale = req_scales.at(shape);
      const auto [q, scale] =
          qvac_grid::per_token_group_quant_fp8_packed_ue8m0(kernels, input, 128);
      const at::Tensor output = qvac_grid::deepgemm_w8a8_block_fp8_linear(
          kernels, input, weight, weight_scale, /*act_scale_ue8m0=*/false);
      cudaDeviceSynchronize();
      // GEMM accuracy: against the fp32 product of the same quantized
      // operands, cast to the output dtype
      // (mean |out - ref| / mean |ref| < 0.001).
      const double error_q = relative_error(
          output, get("reference_q").to(at::kBFloat16).to(at::kFloat));
      // End to end against the original checkpoint weight and the BF16
      // activation: FP8 activation codes and UE8M0 (power-of-two) weight and
      // activation scales; reported, with a loose sanity bound.
      const double error = relative_error(output, get("reference"));
      worst_q = std::max(worst_q, error_q);
      worst = std::max(worst, error);
      std::string mismatch;
      if (!same_bytes(q, get("q"))) mismatch += " q";
      if (!same_bytes(scale, get("scale")) || !packed_layout(scale)) mismatch += " scale";
      if (!same_bytes(output, get("output"))) mismatch += " output";
      if (!(error_q < 1e-3)) mismatch += " gemm_tolerance";
      if (!(error < 0.1)) mismatch += " end_to_end_bound";
      std::cout << "case " << cases << " M=" << input.size(0) << " N=" << weight.size(0)
                << " K=" << input.size(1) << std::setprecision(3) << " err_q=" << error_q
                << " err_bf16=" << error
                << (mismatch.empty() ? ": identical" : ": DIFFERS:") << mismatch << '\n';
      failures += !mismatch.empty();
    }
    if (shapes == 0 || cases == 0) throw std::runtime_error("the fixture has no cases");
    std::cout << "fp8_ue8m0_deepgemm_sm100_smoke: " << shapes << " shapes, " << cases
              << " cases, " << failures << " failures; worst mean|out-ref|/mean|ref|: "
              << worst_q << " vs the quantized operands, " << worst
              << " vs the original weight\n";
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "fp8_ue8m0_deepgemm_sm100_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
