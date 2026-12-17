#pragma once

#include <ATen/core/CachingHostAllocator.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <memory>
#include <vector>

namespace qvac_grid {

// CUDAGraph owns both device and pinned-host pools under the same id.
// Preserve both across invalidation/failed capture, without routing
// allocations.
class CudaGraphPoolLease final {
public:
  CudaGraphPoolLease(const std::vector<int> &devices, c10::MempoolId_t pool)
      : pool_(pool) {
    devices_.reserve(devices.size());
    try {
      for (int device : devices) {
        c10::cuda::CUDACachingAllocator::createOrIncrefPool(device, pool_,
                                                            nullptr);
        devices_.push_back(device);
      }
      auto *host = at::getHostAllocator(at::kCUDA);
      host->begin_allocate_to_pool(pool_, [](c10::Stream) { return false; });
      host_live_ = true;
      host->end_allocate_to_pool(pool_);
    } catch (...) {
      release();
      throw;
    }
  }
  ~CudaGraphPoolLease() { release(); }
  CudaGraphPoolLease(const CudaGraphPoolLease &) = delete;
  CudaGraphPoolLease &operator=(const CudaGraphPoolLease &) = delete;

private:
  void release() {
    if (host_live_)
      at::getHostAllocator(at::kCUDA)->release_pool(pool_);
    for (int device : devices_)
      c10::cuda::CUDACachingAllocator::releasePool(device, pool_);
  }
  c10::MempoolId_t pool_;
  std::vector<int> devices_;
  bool host_live_ = false;
};

// A process-global pool retains its allocator leases until the last handle
// expires, including intervals between captures by different runners.
std::shared_ptr<CudaGraphPoolLease> lease_cuda_graph_pool(
    const std::vector<int>& devices, c10::MempoolId_t pool);

} // namespace qvac_grid
