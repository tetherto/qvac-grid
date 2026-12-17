#pragma once
#include <ATen/ATen.h>
#include <cstdint>
#include <map>
#include <utility>

namespace qvac_grid {
class PackageKernels;
// Radix top-k, deterministic + sorted. The owner retains eager scratch per
// stream; captured calls allocate in their graph pool as FlashInfer does, so
// concurrent graph replays never share row counters.
class RadixTopK final {
 public:
  explicit RadixTopK(const PackageKernels& kernels) : kernels_(kernels) {}
  std::pair<at::Tensor, at::Tensor> operator()(const at::Tensor& scores, std::int64_t k);
 private:
  const PackageKernels& kernels_;
  std::map<std::uintptr_t, at::Tensor> row_states_;
};
}  // namespace qvac_grid
