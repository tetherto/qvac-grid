#pragma once

#include "qvac_grid/model_loader/model_weights.h"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace qvac_grid {
// Diagnostic memory breakdown, enabled by QVAC_GRID_MEMORY_PROFILE_TRACE.
// Reads device and caching-allocator counters only: no allocation, cache
// flush or synchronization, so sizing and results are unchanged.
inline bool memory_trace_enabled() {
  static const bool enabled = std::getenv("QVAC_GRID_MEMORY_PROFILE_TRACE") != nullptr;
  return enabled;
}

struct MemoryTraceSample {
  long long used = 0, allocated = 0, reserved = 0, allocated_peak = 0, reserved_peak = 0;
  long long stack = 0;  // per-thread local-memory reservation (cudaLimitStackSize)
};

inline MemoryTraceSample memory_trace_sample(int device) {
  MemoryTraceSample s;
  int previous = 0;
  if (cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(device) == cudaSuccess) {
    std::size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) == cudaSuccess)
      s.used = static_cast<long long>(total - free);
    std::size_t stack = 0;
    if (cudaDeviceGetLimit(&stack, cudaLimitStackSize) == cudaSuccess)
      s.stack = static_cast<long long>(stack);
    (void)cudaSetDevice(previous);
  }
  if (c10::cuda::CUDACachingAllocator::get()->initialized()) {
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(device);
    const auto all = static_cast<std::size_t>(c10::CachingAllocator::StatType::AGGREGATE);
    s.allocated = stats.allocated_bytes[all].current;
    s.reserved = stats.reserved_bytes[all].current;
    s.allocated_peak = stats.allocated_bytes[all].peak;
    s.reserved_peak = stats.reserved_bytes[all].peak;
  }
  return s;
}

inline void memory_trace_print(int device, std::string_view phase, const MemoryTraceSample& s,
                               std::string_view detail = {}) {
  std::fprintf(stderr,
      "memory trace: device=%d phase=%.*s used=%lld allocated=%lld reserved=%lld "
      "allocated_peak=%lld reserved_peak=%lld stack=%lld%s%.*s\n",
      device, static_cast<int>(phase.size()), phase.data(), s.used, s.allocated, s.reserved,
      s.allocated_peak, s.reserved_peak, s.stack, detail.empty() ? "" : " ",
      static_cast<int>(detail.size()), detail.empty() ? "" : detail.data());
}

inline void memory_trace_phase(int device, std::string_view phase) {
  if (!memory_trace_enabled()) return;
  memory_trace_print(device, phase, memory_trace_sample(device));
}

// Allocator peaks last reported per device by memory_trace_forward.
struct MemoryTraceReported {
  std::mutex mutex;
  std::map<int, std::pair<long long, long long>> peaks;
};
inline MemoryTraceReported& memory_trace_reported() {
  static MemoryTraceReported reported;
  return reported;
}

// Restarts the allocator peak counters so later forward reports measure
// serving activations rather than weight loading. Statistics only.
inline void memory_trace_reset_peaks(int device) {
  if (!memory_trace_enabled() || !c10::cuda::CUDACachingAllocator::get()->initialized()) return;
  c10::cuda::CUDACachingAllocator::resetPeakStats(device);
  auto& reported = memory_trace_reported();
  const std::lock_guard lock(reported.mutex);
  reported.peaks.erase(device);
}

// Reports a forward whose allocator peaks grew by at least 32 MiB since the
// last report on this device, with the batch that caused it.
inline void memory_trace_forward(int device, std::string_view mode, long long tokens,
                                 long long batch) {
  if (!memory_trace_enabled() || !c10::cuda::CUDACachingAllocator::get()->initialized()) return;
  const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(device);
  const auto all = static_cast<std::size_t>(c10::CachingAllocator::StatType::AGGREGATE);
  const long long allocated_peak = stats.allocated_bytes[all].peak;
  const long long reserved_peak = stats.reserved_bytes[all].peak;
  {
    auto& reported = memory_trace_reported();
    const std::lock_guard lock(reported.mutex);
    auto& last = reported.peaks[device];
    constexpr long long step = 32ll << 20;
    if (allocated_peak < last.first + step && reserved_peak < last.second + step) return;
    last = {allocated_peak, reserved_peak};
  }
  std::string detail = "mode=" + std::string(mode) + " tokens=" + std::to_string(tokens) +
      " batch=" + std::to_string(batch);
  memory_trace_print(device, "forward", memory_trace_sample(device), detail);
}

// Caching-allocator layout: per pool (0 = default, otherwise a graph pool)
// the segment, allocated and free bytes, then live blocks grouped by
// requested size and free blocks by size.
inline void memory_trace_blocks(int device, std::string_view label) {
  if (!memory_trace_enabled() || !c10::cuda::CUDACachingAllocator::get()->initialized()) return;
  struct Pool { long long segments = 0, bytes = 0, allocated = 0, free = 0, largest_free = 0; };
  std::map<long long, Pool> pools;
  // Blocks never move between streams: (pool, stream, expandable) -> totals.
  std::map<std::tuple<long long, std::uintptr_t, bool>, Pool> streams;
  std::map<long long, std::pair<long long, long long>> live, idle;  // size -> count, bytes
  for (const auto& segment : c10::cuda::CUDACachingAllocator::snapshot().segments) {
    if (segment.device != device) continue;
    const long long id = static_cast<long long>(segment.owner_private_pool_id.first) * 1000003 +
                         static_cast<long long>(segment.owner_private_pool_id.second);
    auto& pool = pools[id];
    auto& by_stream = streams[{id, reinterpret_cast<std::uintptr_t>(segment.stream),
                               segment.is_expandable}];
    for (Pool* p : {&pool, &by_stream}) {
      ++p->segments;
      p->bytes += static_cast<long long>(segment.total_size);
      p->allocated += static_cast<long long>(segment.allocated_size);
    }
    for (const auto& block : segment.blocks) {
      const auto size = static_cast<long long>(block.size);
      if (block.allocated) {
        auto& row = live[static_cast<long long>(block.requested_size)];
        ++row.first;
        row.second += size;
      } else {
        for (Pool* p : {&pool, &by_stream}) {
          p->free += size;
          p->largest_free = std::max(p->largest_free, size);
        }
        auto& row = idle[size];
        ++row.first;
        row.second += size;
      }
    }
  }
  const int n = static_cast<int>(label.size());
  for (const auto& [id, pool] : pools)
    std::fprintf(stderr,
        "memory blocks: device=%d label=%.*s pool=%lld segments=%lld bytes=%lld allocated=%lld "
        "free=%lld largest_free=%lld\n",
        device, n, label.data(), id, pool.segments, pool.bytes, pool.allocated, pool.free,
        pool.largest_free);
  const auto current = reinterpret_cast<std::uintptr_t>(
      c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device)).stream());
  for (const auto& [key, pool] : streams)
    std::fprintf(stderr,
        "memory blocks: device=%d label=%.*s stream_pool=%lld stream=%#llx current=%d "
        "expandable=%d segments=%lld bytes=%lld allocated=%lld free=%lld largest_free=%lld\n",
        device, n, label.data(), std::get<0>(key),
        static_cast<unsigned long long>(std::get<1>(key)), std::get<1>(key) == current ? 1 : 0,
        std::get<2>(key) ? 1 : 0, pool.segments, pool.bytes, pool.allocated, pool.free,
        pool.largest_free);
  const auto top = [&](const char* kind, const auto& rows) {
    std::vector<std::pair<long long, std::pair<long long, long long>>> sorted(rows.begin(), rows.end());
    std::sort(sorted.begin(), sorted.end(),
              [](const auto& a, const auto& b) { return a.second.second > b.second.second; });
    if (sorted.size() > 60) sorted.resize(60);
    for (const auto& [size, value] : sorted)
      std::fprintf(stderr, "memory blocks: device=%d label=%.*s kind=%s size=%lld count=%lld bytes=%lld\n",
                   device, n, label.data(), kind, size, value.first, value.second);
  };
  top("live", live);
  top("free", idle);
}

// Device bytes of the registered parameters, grouped by name with layer and
// expert indexes folded; shared storage counts once.
inline void memory_trace_census(int device, std::string_view label, const ModelWeights& weights) {
  if (!memory_trace_enabled()) return;
  const auto fold = [](const std::string& name) {
    std::string out;
    for (std::size_t i = 0; i < name.size();) {
      if (std::isdigit(static_cast<unsigned char>(name[i])) && (i == 0 || name[i - 1] == '.')) {
        while (i < name.size() && std::isdigit(static_cast<unsigned char>(name[i]))) ++i;
        out += '*';
      } else {
        out += name[i++];
      }
    }
    return out;
  };
  std::map<std::string, std::pair<long long, long long>> groups;
  std::set<const void*> seen;
  long long total = 0;
  for (const auto& [name, parameter] : weights.parameters) {
    if (!parameter) continue;
    const auto& t = parameter->data;
    if (!t.defined() || !t.is_cuda() || !t.has_storage()) continue;
    if (!seen.insert(t.storage().data()).second) continue;
    const auto bytes = static_cast<long long>(t.storage().nbytes());
    auto& group = groups[fold(name)];
    group.first += bytes;
    ++group.second;
    total += bytes;
  }
  std::vector<std::pair<std::string, std::pair<long long, long long>>> rows(groups.begin(),
                                                                            groups.end());
  std::sort(rows.begin(), rows.end(),
            [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
  for (const auto& [name, value] : rows)
    std::fprintf(stderr, "memory census: device=%d label=%.*s group=%s bytes=%lld tensors=%lld\n",
                 device, static_cast<int>(label.size()), label.data(), name.c_str(),
                 value.first, value.second);
  std::fprintf(stderr, "memory census: device=%d label=%.*s group=TOTAL bytes=%lld tensors=%zu\n",
               device, static_cast<int>(label.size()), label.data(), total, seen.size());
}
}  // namespace qvac_grid
