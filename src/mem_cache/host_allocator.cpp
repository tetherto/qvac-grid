#include "qvac_grid/mem_cache/host_allocator.h"
#include "qvac_grid/mem_cache/host_registration.h"
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <thread>
#ifdef __linux__
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace qvac_grid {
namespace {
void warn(const std::string& message) { std::cerr << "HiCache: " << message << '\n'; }

#ifdef __linux__
constexpr std::int64_t kTwoMiB = 2LL << 20;
constexpr std::int64_t kOneGiB = 1LL << 30;
// Older libc headers can accompany a kernel supporting this Linux 5.14 API.
constexpr int kMadvPopulateWrite = 23;

std::int64_t round_up(std::int64_t n, std::int64_t alignment) {
  if (n > std::numeric_limits<std::int64_t>::max() - (alignment - 1))
    throw std::overflow_error("HiCache host allocation rounding overflow");
  return (n + alignment - 1) / alignment * alignment;
}
std::system_error system_error(const char* operation) {
  return std::system_error(errno, std::generic_category(), operation);
}

struct Mapping {
  void* pointer = MAP_FAILED;
  std::int64_t bytes = 0, logical_bytes = 0, hugepage = 0;
  bool locked = false;
  std::unique_ptr<HostRegistration> registration;
  ~Mapping() {
    if (registration && !registration->close()) {
      // Never unmap storage that CUDA may still access after failed cleanup.
      warn("host unregister failed; retaining mapping until process exit");
      return;
    }
    if (pointer == MAP_FAILED) return;
    if (locked && munlock(pointer, logical_bytes)) warn("munlock failed during host-pool destroy");
    if (munmap(pointer, bytes)) warn("munmap failed during host-pool destroy");
  }
};

bool has_populate_write() {
  static const bool supported = [] {
    const auto bytes = sysconf(_SC_PAGESIZE);
    if (bytes <= 0) return false;
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return false;
    const bool ok = madvise(p, bytes, kMadvPopulateWrite) == 0;
    munmap(p, bytes);
    return ok;
  }();
  return supported;
}

std::shared_ptr<Mapping> plain_mapping(std::int64_t logical, std::int64_t bytes, int threads) {
  auto result = std::make_shared<Mapping>();
  result->logical_bytes = logical;
  result->bytes = bytes;
  if (threads > 0) {
    result->pointer = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (result->pointer != MAP_FAILED) {
      if (madvise(result->pointer, bytes, MADV_DONTFORK) == 0) {
        madvise(result->pointer, bytes, MADV_HUGEPAGE);  // Best-effort THP
        const auto per_thread = bytes / threads + (bytes % threads != 0);
        const auto chunk = round_up(std::max(kTwoMiB, per_thread), kTwoMiB);
        std::vector<std::jthread> workers;
        for (std::int64_t offset = 0; offset < bytes;) {
          const auto count = std::min(chunk, bytes - offset);
          workers.emplace_back([p = static_cast<char*>(result->pointer) + offset, count] {
            std::memset(p, 0, static_cast<std::size_t>(count));
          });
          offset += count;
        }
        return result;  // jthreads join before storage leaves this scope
      }
      munmap(result->pointer, bytes);
      result->pointer = MAP_FAILED;
    }
    warn("parallel private host allocation failed; using shared prefaulted mmap");
  }
  const bool populate = has_populate_write();
  result->pointer = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                         MAP_SHARED | MAP_ANONYMOUS | (populate ? 0 : MAP_POPULATE), -1, 0);
  if (result->pointer == MAP_FAILED) throw system_error("HiCache mmap");
  if (populate && madvise(result->pointer, bytes, kMadvPopulateWrite))
    throw system_error("HiCache madvise(MADV_POPULATE_WRITE)");
  return result;
}

std::shared_ptr<Mapping> allocate_mapping(std::int64_t bytes, const HostAllocationOptions& options) {
  const auto page = sysconf(_SC_PAGESIZE);
  if (page <= 0) throw std::runtime_error("Cannot determine host page size");
  const auto policy = options.pages;
  if (policy.mode == HugepageMode::Required && !policy.page_size)
    throw std::invalid_argument("Required hugepages need a 2MB or 1GB page size");
  if (policy.mode != HugepageMode::Off && policy.page_size) {
    auto result = std::make_shared<Mapping>();
    result->bytes = round_up(bytes, policy.page_size);
    result->logical_bytes = bytes;
    result->hugepage = policy.page_size;
    const int huge = (policy.page_size == kTwoMiB ? 21 : 30) << MAP_HUGE_SHIFT;
    result->pointer = mmap(nullptr, result->bytes, PROT_READ | PROT_WRITE,
                           MAP_SHARED | MAP_ANONYMOUS | MAP_POPULATE | MAP_HUGETLB | huge, -1, 0);
    if (result->pointer != MAP_FAILED) return result;
    if (policy.mode == HugepageMode::Required) throw system_error("HiCache required hugepage mmap");
    warn("hugepage mmap failed; using plain mmap");
  }
  return plain_mapping(bytes, round_up(bytes, page), options.parallel_alloc_threads);
}

void lock_mapping(Mapping& mapping) {
  struct rlimit limit{};
  if (getrlimit(RLIMIT_MEMLOCK, &limit)) throw system_error("HiCache getrlimit(RLIMIT_MEMLOCK)");
  if (limit.rlim_cur != RLIM_INFINITY &&
      (limit.rlim_max == RLIM_INFINITY || limit.rlim_cur < limit.rlim_max)) {
    limit.rlim_cur = limit.rlim_max;
    if (setrlimit(RLIMIT_MEMLOCK, &limit)) throw system_error("HiCache setrlimit(RLIMIT_MEMLOCK)");
  }
  if (mlock(mapping.pointer, mapping.logical_bytes)) {
    warn("mlock failed: " + std::string(std::strerror(errno)) +
         "; buffer stays pinned but unlocked; RLIMIT_MEMLOCK soft=" +
         std::to_string(limit.rlim_cur) + " hard=" + std::to_string(limit.rlim_max));
  } else mapping.locked = true;
}
#endif
}  // namespace

HostTensorAllocator make_mmap_host_allocator(HostAllocationOptions options) {
#ifndef __linux__
  (void)options;
  throw std::runtime_error("HiCache mmap host allocation requires Linux");
#else
  if (options.pages.page_size != 0 && options.pages.page_size != kTwoMiB &&
      options.pages.page_size != kOneGiB)
    throw std::invalid_argument("HiCache mmap supports 2MB or 1GB hugepages");
  return [options](at::IntArrayRef shape, at::ScalarType dtype, std::optional<std::int64_t> granularity) {
    std::int64_t bytes = c10::elementSize(dtype);
    for (const auto dim : shape) {
      if (dim < 0 || (dim && bytes > std::numeric_limits<std::int64_t>::max() / dim))
        throw std::invalid_argument("Invalid HiCache host allocation shape");
      bytes *= dim;
    }
    if (!bytes) return at::empty(shape, at::TensorOptions().dtype(dtype).device(at::kCPU));
    auto mapping = allocate_mapping(bytes, options);
    if (options.pin_memory) {
      int device;
      C10_CUDA_CHECK(cudaGetDevice(&device));
      mapping->registration = std::make_unique<HostRegistration>(HostRegistrationOps{
          [device](std::uintptr_t pointer, std::int64_t size) {
            c10::cuda::CUDAGuard guard(device);
            return static_cast<int>(cudaHostRegister(reinterpret_cast<void*>(pointer), size, 0));
          },
          [device](std::uintptr_t pointer) {
            c10::cuda::CUDAGuard guard(device);
            return static_cast<int>(cudaHostUnregister(reinterpret_cast<void*>(pointer)));
          }, warn});
      mapping->registration->register_ranges(host_registration_ranges(
          reinterpret_cast<std::uintptr_t>(mapping->pointer), bytes, granularity,
          mapping->hugepage, options.register_chunk_gib));
      lock_mapping(*mapping);
    }
    return at::from_blob(mapping->pointer, shape,
        [owner = mapping](void*) mutable { owner.reset(); },
        at::TensorOptions().dtype(dtype).device(at::kCPU));
  };
#endif
}
}  // namespace qvac_grid
