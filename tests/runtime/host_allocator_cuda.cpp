#include "qvac_grid/mem_cache/host_allocator.h"
#include "qvac_grid/mem_cache/host_registration.h"
#include <ATen/Parallel.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <iostream>
#include <limits>
#include <source_location>
#include <stdexcept>

using namespace qvac_grid;
void check(bool b, std::source_location where = std::source_location::current()) {
  if (!b) throw std::runtime_error("HiCache allocator check failed at line " + std::to_string(where.line()));
}
template<class F> void rejects(F&& fn) {
  try { fn(); } catch (const std::exception&) { return; }
  throw std::runtime_error("Expected allocator rejection");
}
int main(int argc, char** argv) {
#ifndef __linux__
  std::cout << "QVAC_GRID_TEST_SKIPPED: Linux mmap required\n"; return 77;
#else
  const bool cpu = argc > 1 && std::string(argv[1]) == "--cpu";
  int count = 0;
  if (!cpu && (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)) {
    std::cout << "QVAC_GRID_TEST_SKIPPED: CUDA required\n"; return 77;
  }
  try {
    at::set_num_threads(1);
    // Serving constructs device pools before host pools. Initialize ATen's
    // CUDA hooks as well as the CUDA runtime before querying is_pinned().
    if (!cpu) (void)at::empty({1}, at::TensorOptions().device(at::Device(at::kCUDA, 0)));
    for (int threads : {0, 1, 3}) {
      auto alloc = make_mmap_host_allocator({{}, 256, threads, !cpu});
      // Multiple independent allocations and aliases outlive allocator objects.
      // Cross multiple 2 MiB prefault chunks in the multi-threaded case.
      const auto rows = threads == 3 ? 131103 : 1031;
      auto owner = alloc({rows, 13}, at::kFloat, 13 * 4);
      owner.copy_(at::arange(owner.numel(), owner.options()).reshape(owner.sizes()));
      auto expected = owner.clone();
      auto alias = owner.slice(0, 1);
      auto pointer = owner.data_ptr();
      owner = at::Tensor{};
      alloc = {};
      check(at::equal(alias, expected.slice(0, 1)));
      if (!cpu) {
        cudaPointerAttributes attrs{};
        C10_CUDA_CHECK(cudaPointerGetAttributes(&attrs, pointer));
        check(attrs.type == cudaMemoryTypeHost);
        check(alias.is_pinned());
        auto stream = c10::cuda::getStreamFromPool();
        {
          c10::cuda::CUDAStreamGuard guard(stream);
          auto device = alias.to(at::Device(at::kCUDA, 0), true);
          auto loaded = make_mmap_host_allocator()(alias.sizes(), at::kFloat, 52);
          loaded.copy_(device, true);
          stream.synchronize();
          check(at::equal(loaded, expected.slice(0, 1)));
        }
        alias = at::Tensor{};
        C10_CUDA_CHECK(cudaPointerGetAttributes(&attrs, pointer));
        check(attrs.type == cudaMemoryTypeUnregistered);
      }
    }
    auto alloc = make_mmap_host_allocator({{}, 256, 0, !cpu});
    check(alloc({0, 5}, at::kFloat, {}).numel() == 0);
    rejects([&] { alloc({-1}, at::kFloat, {}); });
    rejects([&] { alloc({std::numeric_limits<std::int64_t>::max()}, at::kFloat, {}); });
    rejects([&] { make_mmap_host_allocator({{123, HugepageMode::Required}}); });
    rejects([&] { make_mmap_host_allocator({{0, HugepageMode::Required}, 256, 0, false})({4}, at::kFloat, {}); });
    if (!cpu) rejects([&] { alloc({100}, at::kFloat, 0); });
    rejects([&] { host_registration_ranges(std::numeric_limits<std::uintptr_t>::max(), 1); });
    rejects([&] { host_registration_ranges(0, std::numeric_limits<std::int64_t>::max(), {}, 4096); });
    rejects([&] { host_registration_ranges(0, 1, std::numeric_limits<std::int64_t>::max(), 4096); });
    std::cout << "PASS mmap prefault, storage aliases, registration lifetime, DMA, invalid geometry\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
#endif
}
