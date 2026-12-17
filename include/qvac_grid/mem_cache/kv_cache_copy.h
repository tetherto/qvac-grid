#pragma once
#include <ATen/ATen.h>
#include <cstdint>
#include <functional>
#include <vector>

namespace qvac_grid {
class PackageKernels;

// Launch configuration of the KV cache copy kernel, computed once from the
// buffers. These values describe immutable storage, not a tensor that serving
// must read back.
struct KvCacheCopyConfig {
  std::int64_t bytes_per_tile, byte_tiles, num_warps, num_locs_upper;
};
using KvCacheCopyKernel = std::function<void(const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, std::int64_t, std::int64_t,
    const KvCacheCopyConfig&)>;

class KvCacheCopy final {
 public:
  KvCacheCopy(std::vector<at::Tensor> buffers, KvCacheCopyKernel kernel);
  KvCacheCopy(std::vector<at::Tensor> buffers, const PackageKernels& kernels);
  void move(const at::Tensor& target, const at::Tensor& source) const;
  [[nodiscard]] const KvCacheCopyConfig& config() const { return config_; }
 private:
  std::vector<at::Tensor> buffers_;
  at::Tensor pointers_, strides_;
  KvCacheCopyConfig config_{};
  KvCacheCopyKernel kernel_;
};
} // namespace qvac_grid
