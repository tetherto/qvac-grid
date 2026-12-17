// Cache-owned policy/receipts with real pool ledgers and delayed test events.
// DMA payload correctness is covered separately by the CUDA integration test.
#include "qvac_grid/mem_cache/unified_radix_cache.h"
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include <algorithm>
#include <barrier>
#include <future>
#include <iostream>
#include <numeric>
#include <stdexcept>
#ifdef QVAC_GRID_HICACHE_TEST_CUDA
#include "qvac_grid/mem_cache/hybrid_pool_stack.h"
#include "qvac_grid/mem_cache/host_allocator.h"
#include <ATen/Parallel.h>
#include <cuda_runtime_api.h>
#include <c10/cuda/CUDAGuard.h>
#include <dlfcn.h>
#endif
#include "hicache_test_controller.h"
using namespace qvac_grid;
using namespace hicache_test;
#ifndef QVAC_GRID_HICACHE_TEST_CUDA
// An idle flush resets even with a final background backup or restore.
// Keep the event alive after reset to verify completion precedes pool reuse.
void reset_smoke() {
  for (bool load : {false, true}) for (bool dispatched : {false, true}) {
    auto full = std::make_shared<HostKVCache>(64, 1);
    auto state = std::make_shared<HostKVCache>(64, 1);
    auto owner = std::make_unique<Controller>();
    auto* cc = owner.get();
    auto group = std::make_shared<HostPoolGroup>(std::vector<PoolEntry>{
        {"kv", std::make_shared<HostKVCache>(64, 1), true, {}},
        {"mamba", std::make_shared<HostKVCache>(64, 1), false, {}}});
    owner->group = group; owner->device = {{"kv", full}, {"mamba", state}};
    UnifiedRadixCache::AllocatorPort port;
    port.free_kv = [full](const auto& v) { full->free(ids(v)); };
    port.free_mamba = [state](auto i) { state->free(ids({i})); };
    port.available_size = [full] { return full->available_size(); };
    CacheInitParams params;
    params.tree_components = {ComponentType::FULL, ComponentType::MAMBA};
    params.mamba_cache_chunk_size = 1;
    UnifiedRadixCache cache(port, params);
    cache.init_hicache(std::move(owner), "write_through");
    for (int cycle = 0; cycle < 8; ++cycle) {
      std::vector<I> key(16); std::iota(key.begin(), key.end(), 100 + cycle * 16);
      const auto slots = full->alloc(16);
      const auto node = cache.insert(key, std::vector<std::int32_t>(slots->begin(), slots->end()),
                                     state->alloc(1)->front(), 0).last_node;
      if (load) {
        cache.writing_check(true);
        cache.evict(EvictParams{.num_tokens=16});
        check(cache.load_back(node), "reset fixture did not load");
      }
      std::shared_ptr<CacheEvent> finish;
      if (dispatched) {
        if (load) cache.ready_to_load_host_cache();
        else cache.flush_pending_backups();
        finish = (load ? cc->la : cc->wa).back().finish_event;
        check(!finish->query(), "reset fixture must have delayed DMA");
      }
      check(cache.transfers_in_flight(), "reset fixture lost its transfer");
      check(cache.reset(), "idle reset refused background transfers");
      check(!finish || finish->query(), "reset reused pools before DMA completion");
      check(!cache.transfers_in_flight() && cache.node_count() == 1 &&
            cc->wa.empty() && cc->la.empty() && cc->writes.empty() && cc->loads.empty(),
            "reset retained tree/controller ownership");
      check(group->available_size("kv") == 64 && group->available_size("mamba") == 64,
            "reset leaked host KV or recurrent slots");
      // Scheduler resets the device allocators wholesale after tree reset.
      full->clear(); state->clear();
    }
  }
}

// Real tree receipts on two independently scheduled ranks. A fast rank may
// neither release a backup lock nor reclaim its host copy before its peer.
void event_consensus_smoke() {
  std::array<std::unique_ptr<UnifiedRadixCache>, 2> caches;
  std::array<Controller*, 2> controllers;
  std::array<std::array<I, 4>, 2> messages{};
  bool divergent_peer = false;
  std::barrier rendezvous(2);
  for (int rank = 0; rank < 2; ++rank) {
    auto full = std::make_shared<HostKVCache>(64, 1);
    auto owner = std::make_unique<Controller>();
    owner->device["kv"] = full;
    owner->group = std::make_shared<HostPoolGroup>(std::vector<PoolEntry>{
        {"kv", std::make_shared<HostKVCache>(64, 1), true, {}}});
    controllers[rank] = owner.get();
    UnifiedRadixCache::AllocatorPort port;
    port.free_kv = [full](const auto& v) { full->free(ids(v)); };
    port.available_size = [full] { return full->available_size(); };
    CacheInitParams params;
    params.tree_components = {ComponentType::FULL};
    caches[rank] = std::make_unique<UnifiedRadixCache>(port, params);
    UnifiedRadixCache::HiCacheEventSync sync;
    sync.tp_world_size = 2;
    sync.all_reduce = [&, rank](std::span<I> values) {
      check(values.size() == 4, "tick must combine acknowledgement counts and digest");
      std::copy(values.begin(), values.end(), messages[rank].begin());
      if (divergent_peer && rank == 1) {
        messages[rank][2] = 1;
        messages[rank][3] = -1;
      }
      rendezvous.arrive_and_wait();
      if (rank == 0) for (int i = 0; i < 4; ++i)
        messages[0][i] = std::min(messages[0][i], messages[1][i]);
      rendezvous.arrive_and_wait();
      std::copy(messages[0].begin(), messages[0].end(), values.begin());
      rendezvous.arrive_and_wait();
    };
    caches[rank]->init_hicache(std::move(owner), "write_through", std::move(sync));
    std::vector<I> key(16); std::iota(key.begin(), key.end(), 100);
    const auto slots = full->alloc(16);
    caches[rank]->insert(key, std::vector<std::int32_t>(slots->begin(), slots->end()), {}, 0);
    caches[rank]->flush_pending_backups();
  }
  auto tick = [&] {
    auto a = std::async(std::launch::async, [&] { caches[0]->check_hicache_events(); });
    auto b = std::async(std::launch::async, [&] { caches[1]->check_hicache_events(); });
    a.get(); b.get();
  };
  controllers[0]->wa.front().finish_event->synchronize();
  tick();
  for (const auto& cache : caches) {
    check(cache->transfers_in_flight(), "lagging peer must retain backup receipt");
    check(cache->evict(EvictParams{.num_tokens=16}).num_tokens_evicted == 0,
          "lagging peer must retain source device lock");
    check(cache->evict_host(16) == 0, "pending duplicate must retain host slots");
  }
  controllers[1]->wa.front().finish_event->synchronize();
  tick();
  for (const auto& cache : caches) check(!cache->transfers_in_flight(), "agreed completions must retire");
  // Inject a different peer digest: every rank must fail before reaping queues.
  divergent_peer = true;
  std::array<bool, 2> failed{};
  auto divergent = [&](int rank) {
    try { caches[rank]->check_hicache_events(); }
    catch (const std::runtime_error&) { failed[rank] = true; }
  };
  auto a = std::async(std::launch::async, divergent, 0);
  auto b = std::async(std::launch::async, divergent, 1);
  a.get(); b.get();
  check(failed[0] && failed[1], "reclaim disagreement must fail on both ranks");
}

// Exact query/collective/drain transcript compared to the unmodified
// reference methods.
void event_cases() {
  for (int mode : {0,1,2}) for (int pp : {0,1}) for (int wm = 0; wm < 8; ++wm)
    for (int lm = 0; lm < 8; ++lm) for (int peer = 0; peer <= 3; ++peer)
      for (bool divergence : {false,true}) {
    auto owner = std::make_unique<Controller>(); auto* cc = owner.get();
    cc->group = std::make_shared<HostPoolGroup>(std::vector<PoolEntry>{
        {"kv",std::make_shared<HostKVCache>(64,1),true,{}}});
    std::array<std::shared_ptr<Event>, 6> events;
    for (int i = 0; i < 6; ++i) {
      events[i] = std::make_shared<Event>();
      events[i]->ready = ((i < 3 ? wm : lm) & (1 << (i % 3))) != 0;
      (i < 3 ? cc->wa : cc->la).push_back({{}, events[i], {}});
    }
    int reduces = 0, rounds = 0;
    UnifiedRadixCache::HiCacheEventSync sync;
    sync.pp_rank = pp; sync.pp_size = pp ? 2 : 1; sync.tp_world_size = 2;
    sync.bound_async_work = [&] { ++rounds; };
    sync.all_reduce = [&](std::span<I> values) {
      ++reduces;
      check(values.size() == (mode == 0 ? 4 : mode == 1 ? 1 : 3), "event reduction shape");
      for (int i = 0; i < (mode == 0 ? 2 : 1); ++i)
        values[i] = pp ? peer : std::min<I>(values[i], peer);
      if (divergence && mode != 1) values.back() = -1;
    };
    CacheInitParams params; params.tree_components = {ComponentType::FULL};
    UnifiedRadixCache cache({}, params);
    cache.init_hicache(std::move(owner), "write_through", std::move(sync));
    bool failed = false;
    try {
      if (mode == 0) cache.check_hicache_events();
      else if (mode == 1) cache.writing_check();
      else cache.loading_check();
    } catch (const std::runtime_error&) { failed = true; }
    std::cout << '[' << mode << ',' << pp << ',' << wm << ',' << lm << ',' << peer << ',' << divergence
      << ',' << failed << ',' << cc->wa.size() << ',' << cc->la.size();
    for (const auto& event : events) std::cout << ',' << event->queries << ',' << event->waits;
    std::cout << ',' << reduces << ',' << rounds << ',' << cc->flushes << ','
      << cache.has_free_load_back_slot() << ',' << cache.is_load_back_event_done(-1)
      << ',' << cache.is_load_back_event_done(0) << "]\n";
  }
}
void writeback_batch_smoke() {
  for (int host_size : {32, 64}) for (int requested : {32, 64}) for (bool clamp : {false, true}) {
    auto full = std::make_shared<HostKVCache>(64, 1);
    auto group = std::make_shared<HostPoolGroup>(std::vector<PoolEntry>{
        {"kv", std::make_shared<HostKVCache>(host_size, 1), true, {}}});
    auto owner = std::make_unique<Controller>();
    owner->device["kv"] = full; owner->group = group;
    auto* controller = owner.get();
    UnifiedRadixCache::AllocatorPort port;
    port.free_kv = [full, controller](const auto& slots) {
      controller->before_free(slots); full->free(ids(slots));
    };
    port.available_size = [full, clamp] { return std::max<I>(0, full->available_size() - (clamp ? 16 : 0)); };
    CacheInitParams params;
    params.tree_components = {ComponentType::FULL};
    UnifiedRadixCache cache(port, params);
    cache.init_hicache(std::move(owner), "write_back");
    for (int k = 0; k < 4; ++k) {
      std::vector<I> key(16); std::iota(key.begin(), key.end(), 100+k*100);
      auto slots = full->alloc(16);
      cache.insert(key, std::vector<std::int32_t>(slots->begin(), slots->end()), {}, 0);
    }
    check(!cache.transfers_in_flight(), "write-back insertion must be lazy");
    // evict_pool_shortfalls returns before evicting when no pool is short: no
    // write-back drain (writing_check) runs.
    const int flushes = controller->flushes;
    auto unshort = cache.evict_for_alloc(KVDemand{.full_tokens=full->available_size(), .state_slots=4});
    check(unshort.num_tokens_evicted == 0 && controller->flushes == flushes,
          "a demand that fits must not evict or drain write-back copies");
    auto result = cache.evict_for_alloc(KVDemand{.full_tokens=requested});
    auto evicted = std::min(64, requested + (clamp ? 16 : 0));
    check(result.num_tokens_evicted == evicted && full->available_size() == evicted, "allocation quota/clamp walk");
    check(!cache.transfers_in_flight() && controller->ack_write_queue().empty(), "write-back drain incomplete");
    const std::vector<std::size_t> expected = evicted == 32 ? std::vector<std::size_t>{2} :
        evicted == 48 ? std::vector<std::size_t>{2,1} :
        host_size == 32 ? std::vector<std::size_t>{2,2} : std::vector<std::size_t>{4};
    check(controller->write_batches == expected, "queued victims must share the expected copy batches");
    cache.evict(EvictParams{.num_tokens=64});
    cache.evict_host(64);
    check(full->available_size() == 64 && group->available_size() == host_size && cache.node_count() == 1,
          "host pressure retry leaked slots or nodes");
  }
}

// Observe real cache/controller admission; the Python oracle independently runs
// SGLang's component preparation/finalization and init_load_back methods.
void request_admission_cases() {
  for (int page : {1,2,4}) for (bool host_only : {false,true})
    for (bool existing : {false,true}) for (bool success : {false,true})
      for (bool retry : {false,true}) for (bool state_only : {false,true}) {
    auto full = std::make_shared<HostKVCache>(64,page);
    auto state = std::make_shared<HostKVCache>(64,1);
    auto group = std::make_shared<HostPoolGroup>(std::vector<PoolEntry>{
        {"kv",std::make_shared<HostKVCache>(64,page),true,{}},
        {"mamba",std::make_shared<HostKVCache>(64,1),false,{}}});
    auto owner = std::make_unique<Controller>();
    auto* controller = owner.get();
    owner->group = group; owner->device = {{"kv",full},{"mamba",state}};
    int takes = 0, frees = 0;
    UnifiedRadixCache::AllocatorPort port;
    port.free_kv = [full](const auto& v) { full->free(ids(v)); };
    port.free_mamba = [&](auto i) { ++frees; state->free(ids({i})); };
    port.available_size = [full] { return full->available_size(); };
    port.mamba_available_size = [state] { return state->available_size(); };
    port.take_mamba = [&]() -> std::optional<std::int32_t> {
      if (++takes == 1 && retry) return {};
      const auto v = state->alloc(1);
      return v ? std::optional<std::int32_t>{v->front()} : std::nullopt;
    };
    CacheInitParams params;
    params.page_size = page; params.mamba_cache_chunk_size = page;
    params.tree_components = {ComponentType::FULL,ComponentType::MAMBA};
    params.host_only_mamba_checkpoint = host_only;
    UnifiedRadixCache cache(port,params);
    cache.init_hicache(std::move(owner),"write_through");
    std::vector<I> key(16); std::iota(key.begin(),key.end(),100);
    const auto slots = full->alloc(16);
    const auto node = cache.insert(key, std::vector<std::int32_t>(slots->begin(),slots->end()),
                                   state->alloc(1)->front(),0).last_node;
    cache.writing_check(true);
    if (state_only) {
      // Evict an internal checkpoint: a leaf eviction also reclaims its FULL
      // rows. Keep a child so this case is a genuine state-only host hit.
      auto child_key = key; child_key.resize(32);
      std::iota(child_key.begin()+16,child_key.end(),200);
      auto child_slots = std::vector<std::int32_t>(slots->begin(),slots->end());
      const auto tail = full->alloc(16);
      child_slots.insert(child_slots.end(),tail->begin(),tail->end());
      cache.insert(child_key,child_slots,state->alloc(1)->front(),16);
      cache.writing_check(true);
    }
    cache.evict(state_only ? EvictParams{.mamba_num=1} : EvictParams{.num_tokens=16});
    check(!cache.node_view(node).mamba_value, "fixture checkpoint must be host-only");
    check(cache.node_view(node).full_value.has_value() == state_only, "fixture FULL residency");
    HybridCacheRequest req;
    req.last_node = state_only ? node : cache.root_id();
    req.mamba_host_hit_length = 1;
    req.cow_src = 0;
    req.needs_clear = true;
    if (existing) req.mamba = state->alloc(1)->front();
    const auto original = req.mamba;
    takes = frees = 0;
    controller->fail_load = !success;
    const auto loaded = cache.init_load_back({node,state_only ? 0 : 16,{},&req});
    check(loaded.has_value(), "first admission must decide");
    check(success ? (!req.cow_src && !req.needs_clear) : (req.cow_src && req.needs_clear),
          "restored request state must suppress deferred COW/clear only on success");
    const int observed_takes = takes, observed_frees = frees;
    bool deferred = false;
    if (success && host_only) {
      HybridCacheRequest next; next.last_node = node; next.mamba_host_hit_length = 1;
      deferred = !cache.init_load_back({node,0,{},&next});
      check(next.mamba < 0 && takes == observed_takes, "deferred request must not allocate");
    }
    std::cout << "[" << page << ',' << host_only << ',' << existing << ',' << success
              << ',' << retry << ',' << state_only << ',' << loaded->first << ','
              << (loaded->second == node) << ',' << (req.mamba >= 0) << ','
              << (existing && req.mamba == original) << ',' << observed_takes << ','
              << observed_frees << ',' << deferred << "]\n";
    if (success) { cache.ready_to_load_host_cache(); cache.loading_check(1); }
    if (req.mamba >= 0) port.free_mamba(req.mamba);
    cache.evict(EvictParams{.num_tokens=64,.mamba_num=64});
    cache.evict_host(64);
    check(cache.reset() && full->available_size() == 64 && state->available_size() == 64,
          "request admission leaked state or transfer ownership");
  }
}
#endif
void run(int kind, int page, bool selective, bool pressure, const std::string& layout = "layer_first", bool write_back = false) {
  std::map<std::string, std::shared_ptr<HostKVCache>> device;
  std::vector<PoolEntry> entries;
  std::vector<std::string> names{"kv"};
  if (kind) names.push_back(kind == 1 ? "swa" : "mamba");
  for (const auto& name : names) {
    const int p = name == "mamba" ? 1 : page;
    device[name] = std::make_shared<HostKVCache>(64, p);
    entries.push_back({name, std::make_shared<HostKVCache>(pressure ? 8 : 64, p), name == "kv", {}});
  }
  auto group = std::make_shared<HostPoolGroup>(std::move(entries));
#ifndef QVAC_GRID_HICACHE_TEST_CUDA
  (void)layout;
  auto owner = std::make_unique<Controller>();
  owner->device = device; owner->group = group;
#else
  HostMemoryBudgetScope budget(1LL << 30);
  struct Payload { at::Tensor data; int axis; std::string pool; };
  std::vector<Payload> payloads;
  auto data = [&](std::vector<I> shape, int axis, const std::string& name, bool integer = false) {
    I n = 1; for (auto dim : shape) n *= dim;
    auto t = at::arange(n, at::TensorOptions().dtype(at::kLong)).reshape(shape)
        .to(at::Device(at::kCUDA, 0), integer ? at::kLong : at::kFloat);
    payloads.push_back({t, axis, name}); return t;
  };
  auto allocator = [&](const std::string& name) {
    HostStackDeviceAllocator a;
    auto slots = device.at(name);
    a.alloc = [slots](I n) { return slots->alloc(n); };
    a.free = [slots](HostIndices x) { slots->free(x); };
    return a;
  };
  auto mha = [&](const std::string& name, int offset) {
    MHAHostStackPool p;
    p.device_capacity = 63; p.host_capacity_bytes = 64 * 2 * 2 * 2 * 8 * 4;
    p.allocator = allocator(name); p.make_transfer = make_mha_direct_l2_binding;
    p.buffers.target_layer_num = 2;
    for (int l = 0; l < 2; ++l) {
      p.buffers.k_buffers.push_back(data({64,2,8}, 0, name));
      p.buffers.v_buffers.push_back(data({64,2,8}, 0, name));
      p.layer_mapping[kind ? l * 2 + offset : l] = l;
    }
    return p;
  };
  HostStackParams hp;
  hp.page_size = page; hp.layout = layout; hp.io_backend = "direct";
  hp.construction.sizing.host_to_device_ratio = 2;
  hp.construction.allocate = make_mmap_host_allocator();
  auto stack = [&] {
    auto full = mha("kv", 0);
    if (!kind) return build_kv_stack(hp, full);
    if (kind == 1) return build_hybrid_swa_stack(hp, full, mha("swa", 1));
    MambaHostStackPool state;
    state.device_capacity = 63; state.host_capacity_bytes = 64 * (2 * (8+5) * 4 + 3 * 8);
    state.layer_ids = {1,3}; state.allocator = allocator("mamba");
    state.buffers = {data({2,64,8}, 1, "mamba"), {data({2,64,5}, 1, "mamba")},
                    {data({64,3}, 0, "mamba", true)}};
    state.make_transfer = make_mamba_direct_l2_binding;
    return build_hybrid_mamba_stack(hp, full, state);
  }();
  auto owner = std::move(stack.cache_controller);
  group = stack.host_pool_group;
  auto index = [](const std::vector<std::int32_t>& values) {
    return at::tensor(std::vector<I>(values.begin(), values.end()), at::TensorOptions().dtype(at::kLong));
  };
#endif
  auto* controller = owner.get();
  std::map<std::string, I> host_capacity;
  for (const auto& name : names) host_capacity[name] = group->available_size(name);
  auto full = device.at("kv");
  std::map<std::int32_t, std::int32_t> mapping;
  UnifiedRadixCache::AllocatorPort port;
  port.free_kv = port.free_full_attn_kv = port.free_full_kv = [full](const auto& v) { full->free(ids(v)); };
  port.available_size = port.full_available_size = [full] { return full->available_size(); };
  if (kind == 1) {
    auto side = device.at("swa");
    port.swa_available_size = [side] { return side->available_size(); };
    port.window_pool_names = {"swa"};
    port.translate_full_to_swa = [&mapping](const auto& v) {
      std::vector<std::int32_t> r; for (auto x : v) r.push_back(mapping.at(x)); return r;
    };
    port.set_full_to_swa_mapping = [&mapping](const auto& f, const auto& s) {
      for (std::size_t i = 0; i < f.size(); ++i) mapping[f[i]] = s[i];
    };
    port.clear_full_to_swa_mapping = [&mapping](const auto& f) { for (auto x : f) mapping.erase(x); };
    port.free_swa_kv = [side, &mapping](const auto& f) {
      std::vector<std::int32_t> s;
      for (auto x : f) if (auto it = mapping.find(x); it != mapping.end()) { s.push_back(it->second); mapping.erase(it); }
      if (!s.empty()) side->free(ids(s));
    };
    port.free_kv = [a = port.free_swa_kv, b = port.free_full_kv](const auto& f) { a(f); b(f); };
  } else if (kind == 2) {
    auto state = device.at("mamba");
    port.free_mamba = [state](auto i) { state->free(ids({i})); };
    port.mamba_available_size = [state] { return state->available_size(); };
    port.take_mamba = [state]() -> std::optional<std::int32_t> {
      const auto slots = state->alloc(1);
      return slots ? std::optional<std::int32_t>{slots->front()} : std::nullopt;
    };
  }
  CacheInitParams params;
  params.page_size = page; params.sliding_window_size = 8; params.mamba_cache_chunk_size = page;
  params.tree_components = {ComponentType::FULL};
  if (kind) params.tree_components.push_back(kind == 1 ? ComponentType::SWA : ComponentType::MAMBA);
  UnifiedRadixCache cache(port, params);
  cache.init_hicache(std::move(owner), write_back ? "write_back" : selective ? "write_through_selective" : "write_through");
  std::vector<I> key(16); std::iota(key.begin(), key.end(), 100);
  for (int repeat = 0; repeat < 8; ++repeat) {
#ifdef QVAC_GRID_HICACHE_TEST_CUDA
    for (auto& payload : payloads)
      payload.data.copy_(at::arange(payload.data.numel(), payload.data.options()).reshape(payload.data.sizes()));
#endif
    auto put = [&](bool restore = false) {
      auto value = full->alloc(16);
      std::vector<std::int32_t> v(value->begin(), value->end());
      std::optional<std::int32_t> state;
      if (kind == 1) {
        auto side = device.at("swa")->alloc(16);
        for (int i = 0; i < 16; ++i) mapping[v[i]] = side->at(i);
      } else if (kind == 2) state = device.at("mamba")->alloc(1)->front();
      InsertParams insertion;
      insertion.key = key; insertion.value = v; insertion.mamba_value = state;
      insertion.track_adopted_ranges = restore;
      auto inserted = cache.insert(insertion);
      if (restore) {
        check(inserted.adopted_ranges.has_value(), "missing ownership intervals");
        const auto& full_ranges = inserted.adopted_ranges->at(ComponentType::FULL);
        check(full_ranges == std::vector<std::pair<I,I>>{{0,16}}, "fresh FULL adoption must cover the demoted path");
      }
      if (state && inserted.mamba_exist) port.free_mamba(*state);
      return inserted.last_node;
    };
    auto node = put();
    if (selective && !write_back) { check(!cache.transfers_in_flight(), "selective first hit"); node = put(); }
    if (pressure) {
      // SWA splits its long insert: the first 8-token backup can succeed
      // before the second fails. Keep that receipt until its own ack.
      check(cache.node_view(node).full_lock_ref == 0, "failed tail backup acquired a lock");
      cache.writing_check(true);
      cache.evict(EvictParams{.num_tokens=16});
      cache.evict_host(64);
      check(group->available_size() == 8, "failed backup leaked host slots");
      check(cache.reset(), "pressure reset"); continue;
    }
    if (write_back) {
      check(!cache.transfers_in_flight(), "write-back must not copy on insert");
      cache.match_prefix(std::vector<I>(key.begin(), key.begin() + 8));
    } else {
    check(cache.transfers_in_flight(), "pending backup must retain its receipt");
    check(cache.evict(EvictParams{.num_tokens=16}).num_tokens_evicted == 0, "backup lock must block eviction");
    // Split an in-flight write; both fragments must be published by its ack.
    cache.match_prefix(std::vector<I>(key.begin(), key.begin() + 8));
    cache.flush_pending_backups();
    check(controller->ack_write_queue().size() == 1, "merged backup ack");
#ifndef QVAC_GRID_HICACHE_TEST_CUDA
    check(!controller->ack_write_queue().front().finish_event->query(), "backup is asynchronous");
#endif
    cache.writing_check(false, 0);
    check(cache.transfers_in_flight(), "zero rank-agreed completions must retain receipt");
    cache.writing_check(false, 1);
    check(!cache.transfers_in_flight(), "backup ack");
    }
#ifdef QVAC_GRID_HICACHE_TEST_CUDA
    auto payload_indices = [&](const std::string& pool) {
      auto full_rows = cache.path_device_indices(node);
      if (pool == "kv") return full_rows;
      if (pool == "mamba") return std::vector<std::int32_t>{*cache.node_view(node).mamba_value};
      std::vector<std::int32_t> rows;
      for (auto it = full_rows.end()-8; it != full_rows.end(); ++it) rows.push_back(mapping.at(*it));
      return rows;
    };
    std::vector<at::Tensor> saved;
    for (auto& payload : payloads) {
      saved.push_back(payload.data.index_select(payload.axis,
          index(payload_indices(payload.pool)).to(payload.data.device())).cpu());
    }


#endif
    cache.evict(EvictParams{.num_tokens=16});
    check(!cache.transfers_in_flight(), "write-back must drain before device reuse");
#ifdef QVAC_GRID_HICACHE_TEST_CUDA
    for (auto& payload : payloads) payload.data.fill_(-2);
#endif
    auto hit = cache.match_prefix(key);
    check(hit.host_hit_length == 16 && hit.device_indices.empty(), "spill must retain a full host prefix");
    if (repeat % 2 == 0) {
      // A concurrent request may have computed this prefix before its host
      // hit became visible. Its insertion must adopt fresh slots, retaining
      // the settled host copy and rebuilding the window/checkpoint.
      node = put(true);
      check(cache.match_prefix(key).device_indices.size() == 16, "fresh restoration is not reusable");
#ifdef QVAC_GRID_HICACHE_TEST_CUDA
      for (std::size_t i = 0; i < payloads.size(); ++i) {
        const auto& payload = payloads[i];
        payload.data.index_copy_(payload.axis,
            index(payload_indices(payload.pool)).to(payload.data.device()), saved[i].to(payload.data.device()));
      }
#endif
      cache.writing_check(true);
      cache.evict(EvictParams{.num_tokens=16});
      check(cache.match_prefix(key).host_hit_length == 16, "restored path lost its host backup");
#ifdef QVAC_GRID_HICACHE_TEST_CUDA
      for (auto& payload : payloads) payload.data.fill_(-3);
#endif
    }
    HybridCacheRequest req;
    req.last_node = cache.root_id();
    req.mamba_host_hit_length = kind == 2 ? 1 : 0;
    if (kind == 2 && repeat % 2) req.mamba = *port.take_mamba();
    const auto previous_state = req.mamba;
    const auto state_available = kind == 2 ? device.at("mamba")->available_size() : 0;
    check(!cache.load_back(node, 0, &req), "quota must refuse load");
    check(req.mamba == previous_state && (kind != 2 || device.at("mamba")->available_size() == state_available),
          "quota refusal must roll back only the newly allocated request state");
#ifndef QVAC_GRID_HICACHE_TEST_CUDA
    controller->fail_load = true;
    check(!cache.load_back(node, {}, &req), "failed load"); controller->fail_load = false;
    check(req.mamba == previous_state && (kind != 2 || device.at("mamba")->available_size() == state_available),
          "allocation refusal must preserve request ownership");
#endif
    const auto loaded = cache.init_load_back({node,16,{},&req});
    check(loaded == std::pair{I{16},node}, "host load admission result");
    if (kind == 2) check(req.mamba >= 0, "request state was not prepared");
    check(cache.transfers_in_flight(), "in-flight load must retain its receipt");
    check(cache.evict_host(64) == 0, "host locks must protect pending load");
    check(cache.ready_to_load_host_cache() >= 0, "load dispatch");
#ifndef QVAC_GRID_HICACHE_TEST_CUDA
    check(!controller->ack_load_queue().front().finish_event->query(), "load is asynchronous");
#endif
    cache.loading_check(1);
    check(cache.match_prefix(key).device_indices.size() == 16, "loaded prefix");
    check(!cache.transfers_in_flight(), "load ack");
#ifdef QVAC_GRID_HICACHE_TEST_CUDA
    for (std::size_t i = 0; i < payloads.size(); ++i) {
      const auto& payload = payloads[i];
      check(at::equal(payload.data.index_select(payload.axis,
          index(payload_indices(payload.pool)).to(payload.data.device())).cpu(), saved[i]),
          "KV/recurrent payload changed across spill/reload");
      if (payload.pool == "mamba")
        check(at::equal(payload.data.index_select(payload.axis,
            index({req.mamba}).to(payload.data.device())).cpu(), saved[i]),
            "request recurrent state changed across spill/reload");
    }
#endif
    if (kind == 2) port.free_mamba(req.mamba);
    cache.evict(EvictParams{.num_tokens=16});
    check(cache.evict_host(64) == 16, "host pressure must reclaim prefix");
    check(cache.node_count() == 1, "host eviction must remove tombstones");
    for (const auto& name : names) {
      check(group->available_size(name) == host_capacity.at(name), "host slots leaked");
      check(device.at(name)->available_size() == 64, "device slots leaked");
    }
    check(cache.reset(), "idle reset");
  }
}
int main(int argc, char** argv) {
  try {
#ifndef QVAC_GRID_HICACHE_TEST_CUDA
    if (argc == 2 && std::string(argv[1]) == "--events") {
      event_cases(); return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--request-admission") {
      request_admission_cases(); return 0;
    }
#else
    (void)argc; (void)argv;
#endif
#ifdef QVAC_GRID_HICACHE_TEST_CUDA
    int devices = 0;
    const char* library = std::getenv("QVAC_GRID_TEST_HICACHE_C10_LIBRARY");
    if (!library || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: CUDA or HiCache C10 library unavailable\n"; return 77;
    }
    if (!dlopen(library, RTLD_NOW | RTLD_GLOBAL)) throw std::runtime_error(dlerror());
    c10::cuda::CUDAGuard guard(0);
    at::set_num_threads(1);
    for (const auto& layout : {"layer_first", "page_first_direct"})
      for (int kind : {0,1,2}) for (int page : {1,2,4}) for (int policy : {0,1,2})
        if (kind != 2 || std::string(layout) == "page_first_direct") {
          try { run(kind,page,policy == 1,false,layout,policy == 2); }
          catch (...) { std::cerr << "kind=" << kind << " page=" << page << " selective=" << policy << " layout=" << layout << "\n"; throw; }
        }
    std::cout << "HiCache CUDA cache lifecycle: 45 configurations / 360 exact payload spill-reuse cycles passed\n";
#else
    reset_smoke();
    event_consensus_smoke();
    writeback_batch_smoke();
    for (int kind : {0,1,2}) for (int page : {1,2,4})
      for (int policy : {0,1,2}) for (bool pressure : {false,true}) {
        try { run(kind,page,policy == 1,pressure,"layer_first",policy == 2); }
        catch (...) { std::cerr << "kind=" << kind << " page=" << page << " selective=" << policy << " pressure=" << pressure << "\n"; throw; }
      }
    std::cout << "HiCache cache lifecycle: 54 configurations / 432 spill-reuse cycles and 8 batch-pressure cases passed\n";
#endif
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
