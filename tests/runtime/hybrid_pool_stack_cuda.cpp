// Actual constructor -> mmap/register -> typed ops -> grouped controller.
#include "qvac_grid/mem_cache/hybrid_pool_stack.h"
#include "qvac_grid/mem_cache/host_allocator.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/mem_cache/unified_radix_cache.h"
#include <ATen/Parallel.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <iostream>
#include <numeric>

using namespace qvac_grid;
using I = std::int64_t;
void check(bool value) { if (!value) throw std::runtime_error("HiCache stack check failed"); }
HostIndices ids(std::initializer_list<I> v) { return std::make_shared<const std::vector<I>>(v); }
at::Tensor tensor(const HostIndices& v) { return at::tensor(*v, at::TensorOptions().dtype(at::kLong)); }
struct State {
  at::Tensor data;
  int axis;
  std::string pool;
};

// Root and index payloads must use one allocation and one acknowledgement.
void replay_mla(const json::Value& input) {
  const bool indexed = input.at("kind").string() == "mla_index";
  const int layers = input.at("layers").integer(), drafts = input.at("drafts").integer();
  const int page = input.at("page").integer();
  HostMemoryBudgetScope budget(1LL << 30);
  HostStackParams params;
  params.page_size = page; params.layout = input.at("layout").string();
  params.io_backend = "direct";
  params.construction.sizing.host_to_device_ratio = 2;
  params.construction.sizing.host_size_gb = input.at("fixed").boolean() ? .0001 : 0;
  int allocations = 0;
  params.construction.allocate = [allocate = make_mmap_host_allocator(), &allocations](
      at::IntArrayRef shape, at::ScalarType dtype, auto granularity) {
    ++allocations; return allocate(shape, dtype, granularity);
  };
  auto slots = std::make_shared<HostKVCache>(12, page);
  MLAHostStackPool pool;
  pool.device_capacity = 11;
  pool.geometry = {layers + drafts, 16, at::kFloat};
  pool.buffers.target_layer_num = layers;
  pool.make_transfer = make_mla_direct_l2_binding;
  pool.allocator.alloc = [slots](I n) { return slots->alloc(n); };
  pool.allocator.free = [slots](HostIndices indices) { slots->free(std::move(indices)); };
  std::vector<State> states;
  auto data = [&](std::vector<I> shape, bool index) {
    I n = 1; for (auto dim : shape) n *= dim;
    auto t = (at::arange(n, at::TensorOptions().dtype(at::kLong)) + states.size() * 37)
        .reshape(shape).to(at::Device(at::kCUDA, 0), index ? at::kByte : at::kFloat);
    states.push_back({t, 0, index ? "indexer" : "kv"}); return t;
  };
  for (int i = 0; i < layers + drafts; ++i) {
    pool.buffers.buffers.push_back(data({12, 1, 16}, false));
    pool.buffers.layer_mapping[i] = i;
    if (i < layers) pool.layer_mapping[i] = i;
  }
  if (indexed) {
    IndexHostStackPool index;
    index.name = "indexer";
    index.buffers.target_layer_num = layers;
    index.make_transfer = make_index_direct_l2_binding;
    for (int i = 0; i < layers + drafts; ++i) {
      if (i < layers && i % 2) continue;  // omitted target index layers
      index.buffers.layer_mapping[i] = index.buffers.buffers.size();
      index.buffers.buffers.push_back(data({12 / page, page * 132}, true));
      if (i < layers) index.layer_mapping[i] = i;
    }
    index.geometry = {static_cast<I>(index.buffers.buffers.size()), page * 132};
    pool.sidecars.push_back(std::move(index));
  }
  auto rejects = [&](auto bad) {
    const int before = allocations;
    bool rejected = false;
    try { build_kv_stack(params, bad); } catch (const std::invalid_argument&) { rejected = true; }
    check(rejected && allocations == before);
  };
  auto bad = pool; bad.make_transfer = {}; rejects(bad);
  bad = pool; bad.buffers.layer_mapping[0] = -1; rejects(bad);
  if (indexed) {
    bad = pool; bad.sidecars[0].make_transfer = {}; rejects(bad);
    bad = pool; bad.sidecars.push_back(bad.sidecars[0]); rejects(bad);
    bad = pool; bad.sidecars[0].layer_mapping[layers] = 0; rejects(bad);
  }
  auto result = build_kv_stack(params, pool);
  check(result.component_host_pools.size() == 1 && !result.loads_state_layer_wise);
  check(result.transfer_layer_id_max == layers);
  check(result.sidecars.size() == (indexed ? 1 : 0));
  auto group = result.host_pool_group;
  auto& controller = *result.cache_controller;
  const auto source = ids({4, 5, 0, 1}), destination = ids({6, 7, 8, 9});
  std::vector<PoolTransfer> transfers;
  for (const auto& spec : result.sidecars) {
    check(spec.pool_name == "indexer" && spec.indices_from_pool == "kv");
    transfers.push_back({spec.pool_name, {}, {}, spec.indices_from_pool});
    const auto& entry = group->get_entry(spec.pool_name);
    check(!entry.device_pool->alloc && !entry.device_pool->free);
  }
  auto index_available = indexed ? group->available_size("indexer") : 0;
  const auto host = controller.write(source, {}, 51, transfers, false);
  check(bool(host));
  for (const auto& t : transfers) check(t.host_indices == host && t.device_indices == source);
  controller.start_writing();
  auto& write = controller.ack_write_queue().front();
  write.finish_event->synchronize();
  I bytes = 0;
  for (const auto& e : group->entries()) bytes += 4 * e.device_pool->size_per_token;
  check(write.num_bytes == bytes);
  controller.ack_write_queue().pop_front();
  auto rows = [&](const HostIndices& values, const State& state) {
    auto t = tensor(values);
    if (state.pool == "indexer") t = at::floor_divide(t.reshape({-1, page}).select(1, 0), page);
    return t;
  };
  std::vector<at::Tensor> saved;
  for (auto& state : states) {
    saved.push_back(state.data.index_select(0, rows(source, state).to(state.data.device())).cpu());
    state.data.fill_(0);
  }
  check(bool(slots->alloc(6)));
  for (auto& t : transfers) { t.host_indices.reset(); t.device_indices.reset(); }
  const auto loaded = controller.load(host, {}, 52, transfers);
  check(loaded && *loaded == *destination);
  for (const auto& t : transfers) check(t.host_indices == host && t.device_indices == loaded);
  auto consumer = controller.start_loading();
  controller.layer_done_counter().set_consumer(consumer);
  controller.layer_done_counter().wait_until(layers - 1);
  c10::cuda::getCurrentCUDAStream().synchronize();
  auto& load = controller.ack_load_queue().front();
  load.finish_event->synchronize(); check(load.num_bytes == bytes);
  controller.ack_load_queue().pop_front();
  for (std::size_t i = 0; i < states.size(); ++i) {
    auto expected = at::zeros(states[i].data.sizes(), states[i].data.options().device(at::kCPU));
    expected.index_copy_(0, rows(destination, states[i]), saved[i]);
    check(at::equal(states[i].data.cpu(), expected));
  }
  check(group->release_transfers(transfers) == 0);
  if (indexed) check(group->available_size("indexer") == index_available);
  // Derived host indices must never be freed twice or consume a second ledger.
  group->free(host);
  check(group->available_size() == group->get_entry().host_pool->logical_size());
  // Now let the actual tree create derived descriptors. A controller-only
  // fixture would miss a forgotten sidecar at backup or load-back admission.
  slots->clear();
  UnifiedRadixCache::AllocatorPort allocator;
  allocator.available_size = [slots] { return slots->available_size(); };
  allocator.free_kv = [slots](const auto& values) {
    slots->free(std::make_shared<const std::vector<I>>(values.begin(), values.end()));
  };
  CacheInitParams config;
  config.page_size = page;
  config.tree_components = {unified_cache::ComponentType::FULL};
  UnifiedRadixCache tree(allocator, config);
  const bool write_back = input.at("fixed").boolean();
  tree.init_hicache(std::move(result.cache_controller), write_back ? "write_back" : "write_through");
  for (auto& spec : result.sidecars) tree.register_sidecar_pool(std::move(spec));
  for (int cycle = 0; cycle < 3; ++cycle) {
    std::vector<at::Tensor> original;
    for (auto& state : states) {
      state.data.fill_(cycle + 7 + original.size());
      original.push_back(state.data.cpu());
    }
    const auto owned = slots->alloc(12);
    check(bool(owned));
    std::vector<I> key(12); std::iota(key.begin(), key.end(), 100 + 20 * cycle);
    const auto node = tree.insert(key, std::vector<std::int32_t>(owned->begin(), owned->end()), {}, 0).last_node;
    if (!write_back) {
      tree.flush_pending_backups();
      check(tree.transfers_in_flight());
      check(controller.ack_write_queue().front().num_bytes == 3 * bytes);
      tree.writing_check(true);
    }
    check(tree.evict(EvictParams{.num_tokens=12}).num_tokens_evicted == 12);
    check(!tree.node_view(node).full_value);
    for (auto& state : states) state.data.zero_();
    check(tree.load_back(node));
    const auto consumer = tree.ready_to_load_host_cache();
    controller.layer_done_counter().set_consumer(consumer);
    controller.layer_done_counter().wait_until(layers - 1);
    c10::cuda::getCurrentCUDAStream().synchronize();
    check(controller.ack_load_queue().front().num_bytes == 3 * bytes);
    for (std::size_t i = 0; i < states.size(); ++i)
      check(at::equal(states[i].data.cpu(), original[i]));
    // Reset drains the outstanding load receipt, retaining sidecar registrations
    // for the next cycle. Derived indices must consume no independent ledger.
    check(tree.reset());
    slots->clear();
    check(!tree.transfers_in_flight());
    check(group->available_size() == group->get_entry().host_pool->logical_size());
    if (indexed) check(group->available_size("indexer") == index_available);
  }
  std::cout << "{\"bound\":" << layers << ",\"state\":false,\"pools\":[";
  bool first = true;
  for (const auto& entry : group->entries()) {
    if (!first) std::cout << ',';
    first = false;
    std::cout << "{\"name\":\"" << entry.name << "\",\"size\":" << entry.host_pool->logical_size()
              << ",\"bytes\":" << entry.device_pool->size_per_token << ",\"mapping\":[";
    for (int l = -1; l <= layers + drafts; ++l) {
      if (l != -1) std::cout << ',';
      const auto mapped = entry.device_pool->layer_mapper(l);
      if (mapped) std::cout << *mapped; else std::cout << "null";
    }
    std::cout << "]}";
  }
  std::cout << "]}\n";
}

void replay(const json::Value& input) {
  const auto kind = input.at("kind").string();
  if (kind == "mla" || kind == "mla_index") return replay_mla(input);
  const int drafts = input.at("drafts").integer();
  const int start = input.at("start").integer();
  const bool fixed = input.at("fixed").boolean();
  const int page = input.at("page").integer();
  const int layers = input.at("layers").integer();
  const std::string layout = input.at("layout").string();
  HostMemoryBudgetScope budget(1LL << 30);
  HostStackParams params;
  params.page_size = page; params.layout = layout; params.io_backend = "direct";
  params.construction.sizing.host_to_device_ratio = 2;
  params.construction.sizing.host_size_gb = fixed ? .0001 : 0;
  int allocations = 0;
  params.construction.allocate = [allocate = make_mmap_host_allocator(), &allocations](
      at::IntArrayRef shape, at::ScalarType type, auto granularity) {
    ++allocations;
    return allocate(shape, type, granularity);
  };
  auto rejects_before_alloc = [&](auto fn) {
    const int before = allocations;
    bool rejected = false;
    try { fn(); } catch (const std::invalid_argument&) { rejected = true; }
    check(rejected && before == allocations);
  };
  std::vector<State> states;
  std::map<std::string, std::shared_ptr<HostKVCache>> allocators;
  int host_evictions = 0;
  auto allocator = [&](const std::string& name, int p) {
    auto slots = std::make_shared<HostKVCache>(12, p);
    allocators[name] = slots;
    HostStackDeviceAllocator a;
    a.alloc = [slots](I n) { return slots->alloc(n); };
    a.free = [slots](HostIndices indices) { slots->free(std::move(indices)); };
    a.evict_host = [&](I) { ++host_evictions; };
    return a;
  };
  auto data = [&](std::vector<I> shape, int axis, const std::string& name, bool integer = false) {
    I n = 1; for (auto s : shape) n *= s;
    auto t = (at::arange(n, at::TensorOptions().dtype(at::kLong)) + states.size() * 1000)
        .reshape(shape).to(at::Device(at::kCUDA, 0), integer ? at::kLong : at::kFloat);
    states.push_back({t, axis, name}); return t;
  };
  auto mha = [&](const std::string& name, bool side) {
    MHAHostStackPool p;
    p.device_capacity = 11;
    p.host_capacity_bytes = 12 * layers * 2 * 2 * 8 * 4;
    p.allocator = allocator(name, page);
    p.make_transfer = make_mha_direct_l2_binding;
    p.buffers.target_layer_num = layers;
    for (int l = 0; l < layers; ++l) {
      p.buffers.k_buffers.push_back(data({12, 2, 8}, 0, name));
      p.buffers.v_buffers.push_back(data({12, 2, 8}, 0, name));
      p.layer_mapping[kind == "kv" ? l : l * 2 + (side ? 1 : 0)] = l;
    }
    for (int i = 0; i < drafts; ++i)
      p.packed_drafts.push_back({{data({12, 2, 8}, 0, name)},
                                {data({12, 2, 8}, 0, name)}, 1});
    return p;
  };
  auto full = kind == "mla_mamba" ? MHAHostStackPool{} : mha("kv", false);
  if (kind == "kv") {
    auto invalid = full;
    invalid.make_transfer = {};
    rejects_before_alloc([&] { build_kv_stack(params, invalid); });
    invalid = full;
    invalid.layer_mapping[-1] = 0;
    rejects_before_alloc([&] { build_kv_stack(params, invalid); });
    invalid = full;
    invalid.packed_drafts.push_back({{}, {}, 2});
    rejects_before_alloc([&] { build_kv_stack(params, invalid); });
  }
  auto result = [&]() {
    if (kind == "kv") return build_kv_stack(params, full);
    if (kind == "swa") {
      auto side = mha("swa", true), invalid = side;
      invalid.make_transfer = {};
      rejects_before_alloc([&] { build_hybrid_swa_stack(params, full, invalid); });
      return build_hybrid_swa_stack(params, full, side);
    }
    MambaHostStackPool state;
    state.device_capacity = 11;
    state.host_capacity_bytes = 12 * (layers * (8 + 5) * 4 + 3 * 8);
    state.start_layer = start;
    for (int l = 0; l < layers; ++l) state.layer_ids.push_back(start + l * 2 + 1);
    auto info = [&](int count) {
      return MambaStateBufferInfo{data({count, 12, 8}, 1, "mamba"),
          {data({count, 12, 5}, 1, "mamba")}, {data({12, 3}, 0, "mamba", true)}};
    };
    state.buffers = info(layers);
    for (int i = 0; i < drafts; ++i) state.packed_drafts.push_back(info(1));
    state.allocator = allocator("mamba", 1);
    state.make_transfer = make_mamba_direct_l2_binding;
    FullHostStackPool root = full;
    if (kind == "mla_mamba") {
      MLAHostStackPool mla;
      mla.device_capacity = 11;
      mla.host_capacity_bytes = 12 * layers * 16 * 4;
      mla.geometry = {layers + drafts, 16, at::kFloat};
      mla.buffers.target_layer_num = layers;
      mla.allocator = allocator("kv", page);
      mla.make_transfer = make_mla_direct_l2_binding;
      for (int i = 0; i < layers + drafts; ++i) {
        mla.buffers.buffers.push_back(data({12, 1, 16}, 0, "kv"));
        mla.buffers.layer_mapping[i] = i;
        if (i < layers) mla.layer_mapping[2 * i] = i;
      }
      root = std::move(mla);
    }
    auto invalid = state;
    invalid.layer_ids.clear();
    rejects_before_alloc([&] { build_hybrid_mamba_stack(params, root, invalid); });
    invalid = state;
    invalid.make_transfer = {};
    rejects_before_alloc([&] { build_hybrid_mamba_stack(params, root, invalid); });
    return build_hybrid_mamba_stack(params, root, state);
  }();
  check(result.loads_state_layer_wise == (kind == "mamba" || kind == "mla_mamba"));
  const int bound = kind == "kv" ? layers : layers * 2;
  check(result.transfer_layer_id_max == bound);
  auto group = result.host_pool_group;
  auto& controller = *result.cache_controller;
  std::map<std::string, HostIndices> source, host;
  for (const auto& entry : group->entries()) {
    // State rows represent checkpoints, not one state per KV token.
    source[entry.name] = entry.name == "mamba" ? ids({4, 1}) : ids({4, 5, 0, 1});
    host[entry.name] = entry.host_pool->alloc(source[entry.name]->size());
    check(bool(host[entry.name]));
  }
  // The controller must publish newly allocated side indices back into the
  // tree's descriptors, not just its private queued operation.
  for (const auto& entry : group->entries()) group->free(host.at(entry.name), entry.name);
  std::vector<PoolTransfer> extras;
  for (const auto& entry : group->entries()) if (entry.name != "kv")
    extras.push_back({entry.name, {}, source.at(entry.name), {}});
  host["kv"] = controller.write(source.at("kv"), {}, 41, extras, false);
  for (const auto& t : extras) {
    check(t.host_indices && t.host_indices->size() == t.device_indices->size());
    host[t.name] = t.host_indices;
  }
  check(controller.ack_write_queue().empty());
  controller.start_writing();
  auto& write_ack = controller.ack_write_queue().front();
  write_ack.finish_event->synchronize();
  check(write_ack.node_ids == std::vector<I>{41});
  I expected_bytes = 0;
  for (const auto& entry : group->entries())
    expected_bytes += source.at(entry.name)->size() * entry.device_pool->size_per_token;
  check(write_ack.num_bytes == expected_bytes);
  controller.ack_write_queue().pop_front();

  std::vector<at::Tensor> saved;
  for (auto& state : states) {
    saved.push_back(state.data.index_select(state.axis, tensor(source.at(state.pool)).to(state.data.device())).cpu());
    state.data.fill_(-2);
  }
  std::map<std::string, HostIndices> destination;
  // Leave early slots unavailable so allocator-selected destinations differ
  // from the source and exercise the side pool's own ID space.
  for (const auto& entry : group->entries()) {
    check(bool(allocators.at(entry.name)->alloc(6)));
    destination[entry.name] = entry.name == "mamba" ? ids({6, 7}) : ids({6, 7, 8, 9});
  }
  std::vector<PoolTransfer> loads;
  for (const auto& entry : group->entries()) if (entry.name != "kv")
    loads.push_back({entry.name, host.at(entry.name), {}, {}});
  const auto loaded = controller.load(host.at("kv"), {}, 42, loads);
  check(loaded && *loaded == *destination.at("kv"));
  for (const auto& t : loads) check(t.device_indices && *t.device_indices == *destination.at(t.name));
  const int consumer = controller.start_loading();
  controller.layer_done_counter().set_consumer(consumer);
  controller.layer_done_counter().wait_until(bound - 1);
  c10::cuda::getCurrentCUDAStream().synchronize();
  auto& load_ack = controller.ack_load_queue().front();
  load_ack.finish_event->synchronize();
  check(load_ack.num_bytes == expected_bytes && load_ack.node_ids == std::vector<I>{42});
  for (std::size_t i = 0; i < states.size(); ++i) {
    const auto& state = states[i];
    auto expected = at::full(state.data.sizes(), -2, state.data.options().device(at::kCPU));
    expected.index_copy_(state.axis, tensor(destination.at(state.pool)), saved[i]);
    check(at::equal(state.data.cpu(), expected));
  }
  controller.ack_load_queue().pop_front();
  // Exhaustion must roll back the new anchor allocation; a failed side
  // allocation cannot admit half of a hybrid prefix.
  if (kind != "kv") {
    auto primary = allocators.at("kv");
    primary->clear();
    const auto side = kind == "swa" ? "swa" : "mamba";
    auto secondary = allocators.at(side);
    secondary->clear(); check(bool(secondary->alloc(12)));
    std::vector<PoolTransfer> failed_load{{side, host.at(side), {}, {}}};
    check(!controller.load(host.at("kv"), {}, 43, failed_load));
    check(!failed_load[0].device_indices);
    check(primary->available_size() == 12);
    check(controller.start_loading() == -1);
  }
  std::cout << "{\"bound\":" << bound << ",\"state\":" << (result.loads_state_layer_wise ? "true" : "false")
            << ",\"pools\":[";
  bool first = true;
  for (const auto& entry : group->entries()) {
    if (!first) std::cout << ',';
    first = false;
    std::cout << "{\"name\":\"" << entry.name << "\",\"size\":" << entry.host_pool->logical_size()
              << ",\"bytes\":" << entry.device_pool->size_per_token << ",\"mapping\":[";
    for (int l = -1; l <= bound + drafts; ++l) {
      if (l != -1) std::cout << ',';
      const auto mapped = entry.device_pool->layer_mapper(l);
      if (mapped) std::cout << *mapped; else std::cout << "null";
    }
    std::cout << "]}";
  }
  std::cout << "]}\n";
  check(host_evictions == 0);
}

int main() {
  const char* library = std::getenv("QVAC_GRID_TEST_HICACHE_C10_LIBRARY");
  int count = 0;
  if (!library || cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
  if (!dlopen(library, RTLD_NOW | RTLD_GLOBAL)) { std::cerr << dlerror() << '\n'; return 1; }
  try {
    c10::cuda::CUDAGuard guard(0); at::set_num_threads(1);
    std::string line;
    while (std::getline(std::cin, line)) replay(json::parse(line));
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
