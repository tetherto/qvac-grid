#pragma once
#include "qvac_grid/mem_cache/unified_radix_cache.h"
#include <algorithm>
#include <stdexcept>
namespace hicache_test {
using namespace qvac_grid;
using unified_cache::ComponentType;
using I = std::int64_t;
inline void check(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
inline HostIndices ids(const std::vector<std::int32_t>& v) {
  return std::make_shared<const std::vector<I>>(v.begin(), v.end());
}
#ifndef QVAC_GRID_HICACHE_TEST_CUDA
struct Event final : CacheEvent {
  bool ready = false;
  int queries = 0, waits = 0;
  void record() override { ready = false; }
  void wait() override {}
  bool query() override { ++queries; return ready; }
  void synchronize() override { ++waits; ready = true; }
};
struct Controller final : HiCacheControllerInterface {
  std::shared_ptr<HostPoolGroup> group;
  std::map<std::string, std::shared_ptr<HostKVCache>> device;
  std::vector<I> writes, loads;
  std::vector<HostIndices> write_sources;
  std::vector<std::pair<HostIndices, std::shared_ptr<Event>>> active_sources;
  std::vector<std::size_t> write_batches;
  std::deque<HiCacheAck> wa, la;
  LayerDoneCounter counter{1, [] { return std::make_shared<Event>(); }};
  bool fail_load = false;
  std::function<HostIndices(I)> allocate_full;
  int flushes = 0;
  HostIndices write(HostIndices value, std::optional<I>, I node,
                    std::span<PoolTransfer> extra, bool flush) override {
    auto host = group->alloc(value->size());
    if (!host) return {};
    if (!extra.empty() && !group->resolve_host_transfers(extra, value, host)) { group->free(host); return {}; }
    writes.push_back(node);
    write_sources.push_back(value);
    if (flush) start_writing();
    return host;
  }
  HostIndices load(HostIndices host, std::optional<I>, I node,
                   std::span<PoolTransfer> extra, HostIndices, HostIndices) override {
    if (fail_load) return {};
    auto dst = allocate_full ? allocate_full(host->size()) : device.at("kv")->alloc(host->size());
    check(bool(dst), "test device allocator exhausted");
    for (auto& t : extra) if (!t.device_indices) {
      t.device_indices = device.at(t.name)->alloc(t.host_indices->size());
      check(bool(t.device_indices), "test side allocator exhausted");
    }
    loads.push_back(node);
    return dst;
  }
  void start_writing() override {
    ++flushes;
    if (writes.empty()) return;
    write_batches.push_back(writes.size());
    auto event = std::make_shared<Event>();
    for (auto& source : write_sources) active_sources.emplace_back(std::move(source), event);
    write_sources.clear();
    wa.push_back({{}, std::move(event), std::move(writes)}); writes.clear();
  }
  int start_loading() override {
    if (loads.empty()) return -1;
    la.push_back({{}, std::make_shared<Event>(), std::move(loads)}); loads.clear(); return 0;
  }
  void before_free(const std::vector<std::int32_t>& slots) {
    for (const auto& source : write_sources) for (auto i : slots)
      check(std::find(source->begin(), source->end(), i) == source->end(), "queued copy source freed before dispatch");
    for (const auto& [source, event] : active_sources) if (!event->query()) for (auto i : slots)
      check(std::find(source->begin(), source->end(), i) == source->end(), "copy source freed before completion");
  }
  void reset() override {
    writes.clear(); loads.clear(); wa.clear(); la.clear();
    write_sources.clear(); active_sources.clear(); write_batches.clear();
  }
  void synchronize() override {
    for (auto* q : {&wa, &la}) for (auto& a : *q) a.finish_event->synchronize();
  }
  std::shared_ptr<HostPoolGroup> host_pool_group() const override { return group; }
  LayerDoneCounter& layer_done_counter() override { return counter; }
  std::deque<HiCacheAck>& ack_write_queue() override { return wa; }
  std::deque<HiCacheAck>& ack_load_queue() override { return la; }
  // A real storage half (CPU host pools) when a test attaches L3 storage.
  std::unique_ptr<CacheControllerStorage> storage_half;
  CacheControllerStorage* storage() override { return storage_half.get(); }
};

#endif
}  // namespace hicache_test
