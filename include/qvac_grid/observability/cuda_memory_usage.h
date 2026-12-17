#pragma once

#include "qvac_grid/model_executor/memory_defaults.h"
#include <c10/cuda/CUDACachingAllocator.h>

namespace qvac_grid {
// get_available_gpu_memory: capture/weight boundaries empty inactive blocks;
// the scheduler's final startup reading leaves the allocator cache intact.
inline double available_gpu_memory_gb(int device, bool empty_cache = true) {
  if (empty_cache) c10::cuda::CUDACachingAllocator::emptyCache();
  return static_cast<double>(available_device_memory_bytes(device)) / (1ULL << 30);
}
} // namespace qvac_grid
