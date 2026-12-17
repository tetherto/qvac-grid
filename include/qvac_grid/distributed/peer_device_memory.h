#pragma once
#include <ATen/ATen.h>
#include <memory>
#include <vector>
namespace qvac_grid {
class NcclGroup;
// CUDA VMM allocation and TP peer mappings, matching cuda_vmm_utils. The
// allocation is outside the caching allocator; unequal rank sizes are valid.
class PeerDeviceMemory {
 public:
  PeerDeviceMemory(std::int64_t bytes, int device);
  ~PeerDeviceMemory();
  PeerDeviceMemory(const PeerDeviceMemory&) = delete;
  PeerDeviceMemory& operator=(const PeerDeviceMemory&) = delete;
  at::Tensor bytes() const;
  std::size_t allocated_bytes() const;
  std::vector<std::int64_t> connect(NcclGroup& group);
 private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};
} // namespace qvac_grid
