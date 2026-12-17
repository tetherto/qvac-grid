#include "qvac_grid/layers/tiny_gemm.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <tuple>

namespace qvac_grid {
namespace {
std::string schedule_name(const char* kind, const json::Value& schedule) {
  std::string name = kind;
  if (schedule.array().size() != 3) throw std::runtime_error("tiny_gemm: invalid packaged schedule");
  for (const auto& v : schedule.array()) name += "_" + std::to_string(v.integer());
  return name;
}
}

TinyGemm::TinyGemm(const PackageKernels& kernels, int64_t n, int64_t k,
    at::ScalarType output_dtype)
    : device_(kernels.device_index()), n_(n), k_(k), output_dtype_(output_dtype) {
  c10::cuda::CUDAGuard guard(device_);
  const KernelArtifactRecord* selected = nullptr;
  for (const auto& a : kernels.manifest().artifacts()) {
    const auto matches = [&](const char* key, const std::string& value) {
      const auto it = a.selectors.find(key);
      return it != a.selectors.end() && it->second == value;
    };
    if (!matches("operation_family", "tiny_gemm") || !matches("n", std::to_string(n)) ||
        !matches("k", std::to_string(k)) || !matches("weight_dtype", "BFloat16") ||
        !matches("out_dtype", c10::toString(output_dtype))) continue;
    if (selected) throw std::runtime_error("tiny_gemm: ambiguous packaged shape");
    selected = &a;
  }
  if (!selected) throw std::invalid_argument("tiny_gemm: missing packaged shape N=" +
      std::to_string(n) + " K=" + std::to_string(k) + " output=" + c10::toString(output_dtype));
  int sms = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_));
  const auto simt = json::parse(selected->selectors.at("simt_schedules"));
  int64_t n_tile = 0;
  for (const auto& schedule : simt.array()) {
    simt_name_ = schedule_name("simt", schedule);
    n_tile = schedule.array().at(0).integer();
    if (n / n_tile <= sms) break;
  }
  if (!simt_name_.empty()) simt_ = kernels.tvm_function(selected->operation, simt_name_);
  const auto mma = json::parse(selected->selectors.at("mma_schedules"));
  if (!mma.array().empty()) {
    const auto probe = kernels.tvm_function("tiny_gemm_schedule_probe", "get_max_active_clusters");
    std::map<std::pair<int64_t, int64_t>, int64_t> occupancy;
    using Score = std::tuple<int64_t, bool, bool, int64_t, int64_t>;
    Score best; bool found = false;
    for (const auto& schedule : mma.array()) {
      const auto warps = schedule.array().at(0).integer(), cluster = schedule.array().at(1).integer();
      if (cluster != 1) {
        const int64_t waves = 16 * k / cluster * 2 <= 32768 && warps <= 8 ? 2 : 1;
        const auto key = std::make_pair(cluster, waves);
        if (!occupancy.contains(key))
          occupancy[key] = tvm_ffi_call(probe, at::Device(at::kCUDA, device_), cluster, waves).cast<int64_t>();
        if (!occupancy[key]) throw std::runtime_error("tiny_gemm: no schedulable clusters");
        if (n / 16 > occupancy[key]) continue;
      }
      const auto chunks = k / 64, splits = warps * cluster, ctas = n / 16 * cluster;
      const Score score{-std::abs((chunks + splits - 1) / splits - 2), chunks % splits == 0,
          ctas <= sms, ctas, -warps};
      if (!found || score > best) {
        found = true; best = score; mma_name_ = schedule_name("mma", schedule);
      }
    }
    if (!found) throw std::runtime_error("tiny_gemm: missing legal MMA schedule");
    mma_ = kernels.tvm_function(selected->operation, mma_name_);
    mma_min_m_ = simt_ ? std::max<int64_t>(2, std::nearbyint(1 + 300.0 / (k * (4 + n_tile) / 128.0))) : 1;
  }
  if (const auto it = selected->selectors.find("mma_min_m"); it != selected->selectors.end())
    mma_min_m_ = std::stoll(it->second);
  if (const auto it = selected->selectors.find("consumer_max_m"); it != selected->selectors.end())
    max_rows_ = std::stoll(it->second);
  if (!simt_ && !mma_) throw std::runtime_error("tiny_gemm: package has no legal schedule");
}

at::Tensor TinyGemm::forward(const at::Tensor& x, const at::Tensor& weight) const {
  if (!x.is_cuda() || x.get_device() != device_ || x.dim() != 2 ||
      x.scalar_type() != at::kBFloat16 || x.size(1) != k_ || !x.is_contiguous() ||
      weight.device() != x.device() || weight.scalar_type() != at::kBFloat16 ||
      weight.dim() != 2 || weight.size(0) != n_ || weight.size(1) != k_ || !weight.is_contiguous())
    throw std::invalid_argument("tiny_gemm requires contiguous BF16 [M,K] and [N,K] on its package device");
  auto output = at::empty({x.size(0), n_}, x.options().dtype(output_dtype_));
  if (x.size(0)) tvm_ffi_call(x.size(0) >= mma_min_m_ ? mma_ : simt_, x.device(), x, weight, output);
  return output;
}
void TinyGemm::forward_into(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& output) const {
  if (output.dim() != 2 || output.size(0) != x.size(0) || output.size(1) != n_ ||
      output.scalar_type() != output_dtype_ || output.device() != x.device() || !output.is_contiguous())
    throw std::invalid_argument("tiny_gemm output must be contiguous [M,N] in the output dtype on the input device");
  if (!x.is_cuda() || x.get_device() != device_ || x.dim() != 2 ||
      x.scalar_type() != at::kBFloat16 || x.size(1) != k_ || !x.is_contiguous() ||
      weight.device() != x.device() || weight.scalar_type() != at::kBFloat16 ||
      weight.dim() != 2 || weight.size(0) != n_ || weight.size(1) != k_ || !weight.is_contiguous())
    throw std::invalid_argument("tiny_gemm requires contiguous BF16 [M,K] and [N,K] on its package device");
  if (x.size(0)) tvm_ffi_call(x.size(0) >= mma_min_m_ ? mma_ : simt_, x.device(), x, weight, output);
}
}  // namespace qvac_grid
