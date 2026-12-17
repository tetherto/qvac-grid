// HiCache L3 write path through the tree (storage backup from the
// write-through acknowledgement, ongoing_backup host locks, the backup drain
// in check_hicache_events): write_through and write_back policies with the
// fixture L2 controller and a real storage half over CPU host pools and the
// `file` backend; nodes that predate storage are backfilled. Then the L3 read
// path (prefetch from storage, the hit / ack drains, insert_host): a stored
// prefix evicted from both tiers comes back as host nodes under each stop
// policy; a miss arms a retry; an abandoned attempt releases its anchor lock
// and occupancy. A FULL+SWA tree with a KV-derived sidecar stores and
// refetches its trailing window and sidecar pages. Runtime attach / detach /
// clear go through StorageAttachment.
#include "hicache_test_controller.h"
#include "qvac_grid/mem_cache/host_pool_payload.h"
#include "qvac_grid/mem_cache/storage_hash.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <tuple>
#include <numeric>
#include <thread>
#include <unistd.h>

using namespace hicache_test;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

namespace {
constexpr I kPage = 4;

HostTensorAllocator allocator = [](at::IntArrayRef dims, at::ScalarType dtype, std::optional<I>) {
  return at::empty(dims, at::TensorOptions().dtype(dtype));
};

struct Fixture {
  std::shared_ptr<HostKVCache> device = std::make_shared<HostKVCache>(256, 1);
  Controller* cc = nullptr;
  std::unique_ptr<UnifiedRadixCache> cache;

  Fixture(const std::string& policy) {
    auto owner = std::make_unique<Controller>();
    cc = owner.get();
    owner->device["kv"] = device;
    auto host = std::make_shared<MHATokenToKVPoolHost>(128, kPage, MHAHostGeometry{2, 2, 8, at::kBFloat16},
                                                       "layer_first", allocator);
    owner->group = std::make_shared<HostPoolGroup>(std::vector<PoolEntry>{{"kv", host, true, {}}});
    owner->storage_half = std::make_unique<CacheControllerStorage>(owner->group, kPage);
    UnifiedRadixCache::AllocatorPort port;
    auto full = device;
    port.free_kv = [full](const auto& v) { full->free(ids(v)); };
    port.available_size = [full] { return full->available_size(); };
    CacheInitParams params;
    params.tree_components = {ComponentType::FULL};
    params.page_size = kPage;
    cache = std::make_unique<UnifiedRadixCache>(port, params);
    cache->init_hicache(std::move(owner), policy);
  }
  void insert(const std::vector<I>& key) {
    const auto slots = device->alloc(static_cast<I>(key.size()));
    cache->insert(key, std::vector<std::int32_t>(slots->begin(), slots->end()), {}, 0);
  }
  // Complete the fixture's D2H copies and retire them through the tick.
  void tick() {
    cache->flush_pending_backups();
    for (auto& ack : cc->wa) ack.finish_event->synchronize();
    cache->check_hicache_events();
  }
  // Tick until the backup worker acknowledged every queued operation.
  void drain_backups() {
    for (int i = 0; i < 2000 && cache->ongoing_backup_count() > 0; ++i) {
      std::this_thread::sleep_for(5ms);
      cache->check_hicache_events();
    }
    check(cache->ongoing_backup_count() == 0, "backup acknowledgements did not arrive");
  }
};

HiCacheStorageConfig config(const fs::path& dir) {
  HiCacheStorageConfig c;
  c.model_name = "org/model";
  c.extra_config = StorageExtraConfig{{"file_storage_path", json::Value(dir.string())}};
  return c;
}
std::vector<I> key(I n, I base) {
  std::vector<I> k(static_cast<std::size_t>(n));
  std::iota(k.begin(), k.end(), base);
  return k;
}
bool stored(const fs::path& dir, const std::vector<I>& tokens, std::optional<std::string> prior = {}) {
  for (const auto& h : mem_cache::get_storage_hash_str(tokens, std::nullopt, std::nullopt, prior, kPage))
    if (!fs::exists(dir / (h + "_org-model_0_1.bin"))) return false;
  return true;
}

void write_through(const fs::path& dir) {
  Fixture f("write_through");
  UnifiedRadixCache::StorageRuntimeConfig on;
  on.enable_storage = true;
  bool rejected = false;
  try { f.cache->apply_storage_runtime_config(on); } catch (const std::logic_error&) { rejected = true; }
  check(rejected, "storage enabled without an attached backend");

  // A node backed to host before storage exists is hashed on attach but
  // not written (writes happen at the write-through acknowledgement).
  const auto early = key(8, 1000);
  f.insert(early);
  f.tick();
  f.cc->storage_half->attach_storage_backend("file", config(dir));
  f.cache->apply_storage_runtime_config(on);
  check(f.cache->enable_storage() && f.cache->ongoing_backup_count() == 0, "attach queued no backup");

  const auto k = key(16, 2000);
  f.insert(k);
  f.tick();
  check(f.cache->ongoing_backup_count() == 1, "write-through ack queued one storage backup");
  check(f.cache->evict(EvictParams{.num_tokens = 24}).num_tokens_evicted == 24, "device copies demoted");
  check(f.cache->evict_host(24) == 8, "storage backup pins its host node");
  f.drain_backups();
  check(stored(dir, k) && !stored(dir, early), "write-through pages in storage");
  check(f.cache->evict_host(16) == 16, "host copy reclaimable after the backup");

  // A child extends the chain from its parent's last page hash.
  const auto parent = key(8, 3000);
  auto child = parent;
  for (I t : key(8, 4000)) child.push_back(t);
  f.insert(parent);
  f.tick();
  f.insert(child);
  f.tick();
  f.drain_backups();
  check(stored(dir, child), "chained child pages in storage");
  f.cc->storage_half->detach_storage_backend();
}

// Ticks until the request's prefetch left ongoing_prefetch (or gives up).
void settle_prefetch_any(UnifiedRadixCache* cache, const CacheRequestHandle& request) {
  for (int i = 0; i < 2000 && cache->has_ongoing_prefetch(request); ++i) {
    std::this_thread::sleep_for(5ms);
    cache->check_hicache_events();
    if (!cache->check_prefetch_progress(request)) continue;
  }
  check(!cache->has_ongoing_prefetch(request), "prefetch did not settle");
}
void settle_prefetch(Fixture& f, const CacheRequestHandle& request) {
  settle_prefetch_any(f.cache.get(), request);
}

void prefetch(const fs::path& dir, const std::string& policy) {
  Fixture f("write_through");
  f.cc->storage_half->attach_storage_backend("file", config(dir), kPage);
  UnifiedRadixCache::StorageRuntimeConfig on;
  on.enable_storage = true;
  on.prefetch_threshold = kPage;
  on.prefetch_stop_policy = policy;
  f.cache->apply_storage_runtime_config(on);
  const auto k = key(16, 7000 + (policy == "timeout" ? 100 : policy == "best_effort" ? 200 : 300));
  f.insert(k);
  f.tick();
  f.drain_backups();
  check(stored(dir, k), "prefetch source pages in storage");
  // Lose both tiers: the node leaves the tree.
  check(f.cache->evict(EvictParams{.num_tokens = 16}).num_tokens_evicted == 16, "device copy evicted");
  check(f.cache->evict_host(16) == 16, "host copy evicted");
  check(f.cache->match_prefix(k).host_hit_length == 0, "prefix gone from both tiers");

  const CacheRequestHandle request{"prefetch-" + policy, 0};
  const auto root = f.cache->root_id();
  check(!f.cache->prefetch_from_storage(request, root, k, std::nullopt, std::nullopt, 0, std::nullopt),
        "cache mode returns no PP decision");
  check(f.cache->has_ongoing_prefetch(request), "lookup issued");
  if (policy == "best_effort") {
    // best_effort ends the prefetch at the first poll; poll only once the
    // transfer has been acknowledged so the whole span lands.
    for (int i = 0; i < 2000 && f.cache->has_ongoing_prefetch(request); ++i) {
      std::this_thread::sleep_for(5ms);
      f.cache->check_hicache_events();
    }
  }
  settle_prefetch(f, request);
  const auto [loaded, start] = f.cache->pop_prefetch_loaded_span(request);
  check(loaded == 16 && start == std::optional<std::int64_t>(0), "whole span loaded from storage at 0");
  const auto hit = f.cache->match_prefix(k);
  check(hit.device_indices.empty() && hit.host_hit_length == 16, "prefetched span is a host hit");
  check(f.cache->pop_prefetch_loaded_span(request).first == 0, "loaded span pops once");

  // A miss leaves nothing behind but a retry.
  const CacheRequestHandle miss{"miss-" + policy, 0};
  f.cache->prefetch_from_storage(miss, root, key(16, 9000), std::nullopt, std::nullopt, 0, std::nullopt);
  settle_prefetch(f, miss);
  check(f.cache->pop_prefetch_loaded_span(miss).first == 0, "miss loads nothing");
  check(f.cache->storage_prefetch_retries().contains(miss.rid), "miss arms a retry");

  // Abandoning an attempt releases the anchor lock and the occupancy.
  const CacheRequestHandle aborted{"aborted-" + policy, 0};
  f.cache->prefetch_from_storage(aborted, root, key(16, 9500), std::nullopt, std::nullopt, 0, std::nullopt);
  f.cache->abandon_attempt(aborted);
  check(!f.cache->has_ongoing_prefetch(aborted) && f.cc->storage_half->prefetch_tokens_occupied == 0,
        "abandoned attempt released its occupancy");
  // Below the threshold no lookup is issued.
  f.cache->prefetch_from_storage({"short", 0}, root, key(kPage - 1, 9900), std::nullopt, std::nullopt, 0,
                                 std::nullopt);
  check(f.cache->ongoing_prefetch_count() == 0, "below-threshold span issues no lookup");
  for (int i = 0; i < 200; ++i) {
    std::this_thread::sleep_for(5ms);
    f.cache->check_hicache_events();
  }
  check(f.cache->evict_host(16) == 16, "prefetched host node is reclaimable after its anchor unlock");
  f.cc->storage_half->detach_storage_backend();
}

// FULL+SWA tree with a KV-derived ALL_PAGES sidecar (the DSA index shape):
// BACKUP_STORAGE writes the node's trailing window pages as `<hash>.swa`, the
// sidecar every KV page as `<hash>.indexer`; a prefetch stages one window,
// the sidecar resolves from the KV staging, and the window lands on the
// leaf->anchor path (split at the buffer edge).
struct SwaFixture {
  std::shared_ptr<HostKVCache> device = std::make_shared<HostKVCache>(256, 1);
  std::shared_ptr<HostKVCache> swa_device = std::make_shared<HostKVCache>(256, 1);
  std::map<std::int32_t, std::int32_t> mapping;
  Controller* cc = nullptr;
  std::unique_ptr<UnifiedRadixCache> cache;

  SwaFixture() {
    auto owner = std::make_unique<Controller>();
    cc = owner.get();
    owner->device["kv"] = device;
    owner->device["swa"] = swa_device;
    const MHAHostGeometry geometry{2, 2, 8, at::kBFloat16};
    auto host = std::make_shared<MHATokenToKVPoolHost>(128, kPage, geometry, "layer_first", allocator);
    auto swa = std::make_shared<MHATokenToKVPoolHost>(128, kPage, geometry, "layer_first", allocator);
    auto index = std::make_shared<MHATokenToKVPoolHost>(128, kPage, MHAHostGeometry{1, 1, 8, at::kBFloat16},
                                                        "layer_first", allocator);
    owner->group = std::make_shared<HostPoolGroup>(std::vector<PoolEntry>{
        {"kv", host, true, {}}, {"swa", swa, false, {}}, {"indexer", index, false, {}}});
    owner->storage_half = std::make_unique<CacheControllerStorage>(owner->group, kPage);
    UnifiedRadixCache::AllocatorPort port;
    auto full = device;
    auto side = swa_device;
    port.free_full_attn_kv = port.free_full_kv = [full](const auto& v) { full->free(ids(v)); };
    port.available_size = port.full_available_size = [full] { return full->available_size(); };
    port.swa_available_size = [side] { return side->available_size(); };
    port.window_pool_names = {"swa"};
    port.translate_full_to_swa = [this](const auto& v) {
      std::vector<std::int32_t> r;
      for (auto x : v) r.push_back(mapping.at(x));
      return r;
    };
    port.set_full_to_swa_mapping = [this](const auto& f, const auto& s) {
      for (std::size_t i = 0; i < f.size(); ++i) mapping[f[i]] = s[i];
    };
    port.clear_full_to_swa_mapping = [this](const auto& f) { for (auto x : f) mapping.erase(x); };
    port.free_swa_kv = [this, side](const auto& f) {
      std::vector<std::int32_t> s;
      for (auto x : f)
        if (auto it = mapping.find(x); it != mapping.end()) { s.push_back(it->second); mapping.erase(it); }
      if (!s.empty()) side->free(ids(s));
    };
    port.free_kv = [a = port.free_swa_kv, b = port.free_full_kv](const auto& f) { a(f); b(f); };
    CacheInitParams params;
    params.tree_components = {ComponentType::FULL, ComponentType::SWA};
    params.page_size = kPage;
    params.sliding_window_size = 8;
    params.swa_host_pool_name = "swa";
    cache = std::make_unique<UnifiedRadixCache>(port, params);
    cache->init_hicache(std::move(owner), "write_through");
    cache->register_sidecar_pool({"indexer", "kv", PoolHitPolicy::AllPages});
  }
  void insert(const std::vector<I>& key) {
    const auto slots = device->alloc(static_cast<I>(key.size()));
    const auto window = swa_device->alloc(static_cast<I>(key.size()));
    std::vector<std::int32_t> value(slots->begin(), slots->end());
    for (std::size_t i = 0; i < value.size(); ++i) mapping[value[i]] = static_cast<std::int32_t>(window->at(i));
    InsertParams insertion;
    insertion.key = key;
    insertion.value = value;
    cache->insert(insertion);
  }
  void tick() {
    cache->flush_pending_backups();
    for (auto& ack : cc->wa) ack.finish_event->synchronize();
    cache->check_hicache_events();
  }
};

bool stored_pool(const fs::path& dir, const std::vector<I>& tokens, const std::string& pool,
                 std::size_t first_page) {
  const auto hashes = mem_cache::get_storage_hash_str(tokens, std::nullopt, std::nullopt, std::nullopt, kPage);
  for (std::size_t i = first_page; i < hashes.size(); ++i)
    if (!fs::exists(dir / (hashes[i] + "." + pool + "_org-model_0_1.bin"))) return false;
  return true;
}

void swa_sidecar(const fs::path& dir) {
  SwaFixture f;
  f.cc->storage_half->attach_storage_backend("file", config(dir), kPage);
  UnifiedRadixCache::StorageRuntimeConfig on;
  on.enable_storage = true;
  on.prefetch_threshold = kPage;
  on.prefetch_stop_policy = "wait_complete";
  f.cache->apply_storage_runtime_config(on);
  const auto k = key(16, 12000);
  f.insert(k);
  f.tick();
  for (int i = 0; i < 2000 && f.cache->ongoing_backup_count() > 0; ++i) {
    std::this_thread::sleep_for(5ms);
    f.cache->check_hicache_events();
  }
  check(f.cache->ongoing_backup_count() == 0, "SWA backup acknowledgements did not arrive");
  check(stored(dir, k), "SWA tree KV pages in storage");
  check(stored_pool(dir, k, "indexer", 0), "KV-derived sidecar pages in storage");
  // The window covers the last two pages of the leaf.
  check(stored_pool(dir, k, "swa", 2), "trailing SWA window pages in storage");

  check(f.cache->evict(EvictParams{.num_tokens = 16, .swa_num_tokens = 16}).num_tokens_evicted == 16,
        "device copies evicted");
  check(f.cache->evict_host(16) == 16, "host copies evicted");
  check(f.cache->match_prefix(k).host_hit_length == 0, "prefix gone from both tiers");

  const CacheRequestHandle request{"swa-prefetch", 0};
  f.cache->prefetch_from_storage(request, f.cache->root_id(), k, std::nullopt, std::nullopt, 0, std::nullopt);
  check(f.cache->has_ongoing_prefetch(request), "SWA lookup issued");
  settle_prefetch_any(f.cache.get(), request);
  const auto [loaded, start] = f.cache->pop_prefetch_loaded_span(request);
  check(loaded == 16 && start == std::optional<std::int64_t>(0), "SWA span loaded from storage at 0");
  const auto hit = f.cache->match_prefix(k);
  check(hit.device_indices.empty() && hit.host_hit_length == 16,
        "prefetched span with its SWA window is a host hit");
  for (int i = 0; i < 200; ++i) {
    std::this_thread::sleep_for(5ms);
    f.cache->check_hicache_events();
  }
  check(f.cache->evict_host(16) == 16, "prefetched host nodes are reclaimable");
  f.cc->storage_half->detach_storage_backend();
}

// StorageAttachment through the cache API (PUT/DELETE/POST clear land
// here): policy validation without side effects, the extra-config parse,
// runtime attach, the same-backend policy update, a different backend,
// idempotent detach and clear.
void runtime_attach(const fs::path& dir) {
  Fixture f("write_through");
  f.cc->storage_half->set_storage_config_generator(
      [](const std::optional<std::string>& model, StorageExtraConfig extra) {
        HiCacheStorageConfig c;
        c.model_name = model.value_or("");
        c.extra_config = std::move(extra);
        return c;
      });
  auto& cache = *f.cache;
  const std::string extra = "{\"file_storage_path\": \"" + dir.string() + "\"}";
  auto [ok, message] = cache.attach_storage_backend("file", extra, "org/model", "nope", std::nullopt);
  check(!ok && message == "Invalid hicache_storage_prefetch_policy: 'nope'. Expected one of "
                         "['best_effort', 'wait_complete', 'timeout'].", "invalid prefetch policy");
  std::tie(ok, message) = cache.attach_storage_backend("file", extra, "org/model", std::nullopt, "write_all");
  check(!ok && message.starts_with("Invalid hicache_write_policy: 'write_all'."), "invalid write policy");
  std::tie(ok, message) = cache.attach_storage_backend("file", std::string("{not json"), "org/model",
                                                       std::nullopt, std::nullopt);
  check(!ok && message.starts_with("Failed to parse storage_backend_extra_config_json '{not json': "),
        "unparsable extra config");
  std::tie(ok, message) = cache.attach_storage_backend("file", std::string("{\"prefetch_threshold\": 1}"),
                                                       "org/model", std::nullopt, std::nullopt);
  check(!ok && message.starts_with("Failed to attach storage backend 'file': "), "missing directory");
  check(!cache.enable_storage() && cache.storage_runtime_config().prefetch_stop_policy == "best_effort",
        "a rejected attach has no side effects");

  std::tie(ok, message) = cache.attach_storage_backend("file", extra, "org/model", "wait_complete", std::nullopt);
  check(ok && message == "Attached HiCache storage backend successfully." && cache.enable_storage() &&
            cache.storage_runtime_config().prefetch_stop_policy == "wait_complete",
        "runtime attach");
  const auto k = key(16, 15000);
  f.insert(k);
  f.tick();
  f.drain_backups();
  check(stored(dir, k), "runtime-attached backend stores write-through pages");
  std::tie(ok, message) = cache.attach_storage_backend("file", std::nullopt, "org/model", "timeout", "write_back");
  check(ok && message == "HiCache storage backend already enabled with same backend; policies updated." &&
            cache.storage_runtime_config().prefetch_stop_policy == "timeout",
        "same backend updates policies");
  std::tie(ok, message) = cache.attach_storage_backend("mooncake", std::nullopt, "org/model", std::nullopt,
                                                       std::nullopt);
  check(!ok && message == "HiCache storage backend is already enabled with backend 'file'. Cannot attach "
                          "different backend 'mooncake'. Detach first.", "different backend");

  std::tie(ok, message) = cache.detach_storage_backend();
  check(ok && message == "Detached HiCache storage backend successfully." && !cache.enable_storage(),
        "detach");
  std::tie(ok, message) = cache.detach_storage_backend();
  check(ok && !cache.enable_storage(), "detach is idempotent");
  check(!cache.clear_storage_backend(), "clear without a backend fails");
  std::tie(ok, message) = cache.attach_storage_backend("file", extra, "org/model", std::nullopt, "write_through");
  check(ok && cache.enable_storage(), "re-attach");
  check(cache.clear_storage_backend() && fs::is_empty(dir), "clear drops every stored page");
  cache.shutdown_storage_backend();
  check(!cache.enable_storage(), "shutdown detaches");
}

void write_back(const fs::path& dir) {
  Fixture f("write_back");
  f.cc->storage_half->attach_storage_backend("file", config(dir));
  UnifiedRadixCache::StorageRuntimeConfig on;
  on.enable_storage = true;
  f.cache->apply_storage_runtime_config(on);
  const auto k = key(12, 5000);
  f.insert(k);
  f.tick();
  check(f.cache->ongoing_backup_count() == 0 && !stored(dir, k), "write_back defers the host copy");
  // Device eviction backs the node up, which queues its storage backup.
  check(f.cache->evict(EvictParams{.num_tokens = 12}).num_tokens_evicted == 12, "device eviction");
  check(f.cache->ongoing_backup_count() == 1, "write-back eviction queued a storage backup");
  f.drain_backups();
  check(stored(dir, k), "write-back pages in storage");
  f.cc->storage_half->detach_storage_backend();
}
}  // namespace

int main() {
  try {
    const char* tmp = std::getenv("TMPDIR");
    if (tmp == nullptr) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: a workspace TMPDIR is required\n";
      return 77;
    }
    ::unsetenv("SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR");
    const fs::path root = fs::path(tmp) / ("hicache_storage_tree_" + std::to_string(::getpid()));
    fs::remove_all(root);
    fs::create_directories(root / "wt");
    fs::create_directories(root / "wb");
    write_through(root / "wt");
    write_back(root / "wb");
    for (const std::string policy : {"best_effort", "wait_complete", "timeout"}) {
      fs::create_directories(root / ("pf_" + policy));
      prefetch(root / ("pf_" + policy), policy);
    }
    fs::create_directories(root / "swa");
    swa_sidecar(root / "swa");
    fs::create_directories(root / "runtime");
    runtime_attach(root / "runtime");
    fs::remove_all(root);
    std::cout << "HiCache storage tree smoke passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
