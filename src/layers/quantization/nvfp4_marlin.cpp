#include "qvac_grid/layers/quantization/nvfp4_marlin.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <cuda_runtime_api.h>
#include <cmath>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace qvac_grid {
namespace {
// The package module of spec entry `id`, recorded under its spec id or with
// the sgl_kernel_jit_ prefix of a module imported from SGLang's JIT cache.
std::string marlin_module(const PackageKernels& kernels, const std::string& id) {
  auto module = kernels.find_jit_module(id);
  if (module.empty())
    throw std::runtime_error("kernel package " + kernels.manifest().manifest_id() +
                             " has no module " + id + ", which the NVFP4 Marlin linear needs");
  return module;
}
}  // namespace
at::Tensor nvfp4_marlin_process_scales(const at::Tensor& source) {
  if (!source.ge(0).all().item<bool>()) {
    static std::once_flag warning;
    std::call_once(warning, [] { std::cerr << "NVFP4 Marlin assumes non-negative scales; accuracy may be degraded\n"; });
  }
  auto scales = source.to(at::kHalf);
  const auto rows = scales.size(0);
  auto indices = at::tensor({0, 2, 1, 3}, source.options().dtype(at::kLong));
  scales = scales.reshape({-1, 4}).index_select(1, indices).reshape({rows, -1});
  scales = at::bitwise_left_shift((scales * 128).view(at::kShort), 1);
  return scales.view(at::kFloat8_e4m3fn).slice(1, 1, {}, 2).contiguous();
}
at::Tensor nvfp4_marlin_process_global_scale(const at::Tensor& source) {
  if (source.scalar_type() != at::kHalf && source.scalar_type() != at::kBFloat16)
    throw std::invalid_argument("NVFP4 Marlin global scale requires FP16 or BF16");
  // fp4 exponent=2; target exponent=5 (FP16) or 8 (BF16).
  const int exponent_bits = source.scalar_type() == at::kHalf ? 5 : 8;
  auto value = source * std::ldexp(1.0, (1 << (exponent_bits - 1)) - 2 - 7);
  return source.dim() == 0 ? value.reshape({1}) : value;
}
std::pair<std::int64_t, std::int64_t> nvfp4_marlin_padded_nk(std::int64_t n, std::int64_t k) {
  if (n <= 0 || k <= 0) throw std::invalid_argument("NVFP4 Marlin dimensions must be positive");
  const auto up = [](auto x, auto a) { return (x + a - 1) / a * a; };
  const auto a = std::pair{up(n, 64), up(k, 128)}, b = std::pair{up(n, 128), up(k, 64)};
  return std::tuple{a.first * a.second, a.first + a.second} <=
                 std::tuple{b.first * b.second, b.first + b.second} ? a : b;
}
Nvfp4MarlinWeights prepare_nvfp4_marlin(const at::Tensor& weight,
    const at::Tensor& scales, const at::Tensor& global_scale,
    at::ScalarType dtype, std::int64_t group_size, const PackageKernels& kernels) {
  if (group_size != 16 || (dtype != at::kHalf && dtype != at::kBFloat16))
    throw std::invalid_argument("NVFP4 Marlin requires group_size=16 and FP16/BF16 activations");
  if (!weight.is_cuda() || weight.dim() != 2 || weight.scalar_type() != at::kByte ||
      scales.device() != weight.device() || scales.dim() != 2 ||
      scales.scalar_type() != at::kFloat8_e4m3fn || scales.size(0) != weight.size(0) ||
      scales.size(1) * 16 != weight.size(1) * 2)
    throw std::invalid_argument("NVFP4 Marlin expects packed uint8 [N,K/2] and e4m3 [N,K/16]");
  const auto n = weight.size(0), k = weight.size(1) * 2;
  const auto [pn, pk] = nvfp4_marlin_padded_nk(n, k);
  auto padded_weight = weight, padded_scales = scales;
  if (pn != n || pk != k) {
    padded_weight = at::constant_pad_nd(weight, {0, (pk - k) / 2, 0, pn - n}, 0);
    padded_scales = at::constant_pad_nd(scales, {0, (pk - k) / 16, 0, pn - n}, 0);
  }
  int sms = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, weight.get_device()) != cudaSuccess || sms <= 0)
    throw std::runtime_error("NVFP4 Marlin could not query device SM count");
  Nvfp4MarlinWeights result;
  result.workspace = at::zeros({sms}, weight.options().dtype(at::kInt));
  auto packed = padded_weight.view(at::kInt).transpose(0, 1).contiguous();
  auto perm = at::empty({0}, weight.options().dtype(at::kInt));
  result.weight = at::empty({pk / 16, pn * 2}, weight.options().dtype(at::kInt));
  tvm_ffi_call(kernels.tvm_function(marlin_module(kernels, "gptq_marlin_repack"), "gptq_marlin_repack"),
      weight.device(), packed, perm, result.weight, pk, pn, std::int64_t{4});
  std::vector<std::int64_t> order;
  for (std::int64_t i = 0; i < 8; ++i) for (std::int64_t j = 0; j < 8; ++j) order.push_back(i + 8 * j);
  auto indices = at::tensor(order, weight.options().dtype(at::kLong));
  auto marlin_scales = padded_scales.transpose(0, 1).contiguous().to(dtype)
      .reshape({-1, 64}).index_select(1, indices).reshape({-1, pn}).contiguous();
  result.scales = nvfp4_marlin_process_scales(marlin_scales);
  result.global_scale = nvfp4_marlin_process_global_scale(global_scale.to(dtype));
  return result;
}
at::Tensor apply_nvfp4_marlin(const at::Tensor& input, const Nvfp4MarlinWeights& w,
    int64_t size_n, int64_t size_k, const std::optional<at::Tensor>& bias,
    const PackageKernels& kernels) {
  if (!input.is_cuda() || input.scalar_type() != w.global_scale.scalar_type() ||
      (input.scalar_type() != at::kHalf && input.scalar_type() != at::kBFloat16) ||
      input.size(-1) != size_k || input.device() != w.weight.device())
    throw std::invalid_argument("NVFP4 Marlin requires prepared FP16/BF16 activations with the logical K");
  auto x = input.reshape({-1, size_k});
  const int64_t pk = w.weight.size(0)*16, pn = w.weight.size(1)/2;
  if (pk != size_k) x = at::constant_pad_nd(x, {0, pk-size_k}, 0);
  auto out = at::empty({x.size(0), pn}, x.options());
  if (x.size(0)) {
    int sms = 0, major = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, input.get_device()) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, input.get_device()) != cudaSuccess)
      throw std::runtime_error("NVFP4 Marlin cannot query device properties");
    const bool atomic = pn < 2048 && pk >= 2048 && (major >= 9 || input.scalar_type() == at::kHalf);
    auto tmp = at::empty({sms * std::min<int64_t>((x.size(0)+15)/16*16, 64) * 256}, x.options().dtype(at::kFloat));
    auto empty_int = at::empty({0}, x.options().dtype(at::kInt));
    auto empty_a = at::empty({0}, x.options());
    const auto operation = marlin_module(kernels, std::string("gptq_marlin_") +
        (input.scalar_type() == at::kBFloat16 ? "bf16_t" : "fp16_t"));
    tvm_ffi_call(kernels.tvm_function(operation, "gptq_marlin_gemm"), x.device(),
        x, w.weight, w.scales, w.global_scale, empty_int, empty_int, empty_int,
        out, tmp, empty_a, w.workspace, int64_t{562949953487106LL}, true, atomic, true, false);
  }
  if (bias) out.add_(*bias);
  if (pn != size_n) out = out.slice(1, 0, size_n).contiguous();
  auto shape = input.sizes().vec(); shape.back() = size_n;
  return out.reshape(shape);
}
}  // namespace qvac_grid
