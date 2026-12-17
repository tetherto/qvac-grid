#include "qvac_grid/mem_cache/kv_cache_configurator.h"

#include <ATen/Functions.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime_api.h>
#include <array>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

int main() {
  try {
    if (cudaSetDevice(0) != cudaSuccess)
      throw std::runtime_error("cannot select CUDA device");
    const std::array devices{0};
    auto* allocator = c10::cuda::CUDACachingAllocator::get();
    if (allocator->initialized())
      throw std::runtime_error("test requires the pre-allocation startup state");
    setenv("QVAC_GRID_MEMORY_PROFILE_TRACE", "1", 1);
    if (qvac_grid::KVCacheConfigurator::minimum_available_bytes(devices, nullptr) <= 0 ||
        allocator->initialized())
      throw std::runtime_error("pre-load tracing initialized the allocator");
    auto tensor = at::empty({1}, at::TensorOptions().device(at::kCUDA).dtype(at::kLong));
    const auto before = allocator->getDeviceStats(0);
    if (qvac_grid::KVCacheConfigurator::minimum_available_bytes(devices, nullptr) <= 0)
      throw std::runtime_error("post-load trace failed");
    const auto after = allocator->getDeviceStats(0);
    const auto all = static_cast<std::size_t>(c10::CachingAllocator::StatType::AGGREGATE);
    if (before.allocated_bytes[all].current != after.allocated_bytes[all].current)
      throw std::runtime_error("tracing changed live allocations");
    std::cout << "pre/post allocator memory tracing passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
