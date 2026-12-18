#include "qvac_grid/mem_cache/hicache_attachment.h"
#include "qvac_grid/mem_cache/host_allocator.h"
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <ATen/Parallel.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <filesystem>
#include <cmath>
#include <iostream>
#include <map>
#include <numeric>
#include <thread>
#include <unistd.h>

using namespace qvac_grid;
using I = std::int64_t;
using CT = unified_cache::ComponentType;
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
at::Tensor index(std::span<const std::int32_t> v, at::Device device) {
  return at::tensor(std::vector<I>(v.begin(), v.end()), at::TensorOptions().dtype(at::kLong)).to(device);
}
std::vector<std::int32_t> narrow(HostIndices ids) { return {ids->begin(), ids->end()}; }
HybridPrefixCacheConfig config(int kind, int page) {
  HybridPrefixCacheConfig c;
  c.kv_slots = 64; c.page_size = page;
  c.checkpoint_grid = c.track_interval = 16;
  if (kind == 1) { c.sliding_window_size = 16; c.swa_kv_slots = 64; }
  if (kind == 2) c.mamba_slots = 16;
  return c;
}
struct CountWait : CacheEvent {
  int waits = 0;
  void record() override {}
  void wait() override { ++waits; }
  bool query() override { return true; }
  void synchronize() override {}
};
void production_inputs() {
  auto kv = std::make_shared<PagedAttentionKvPool>(4, 64, 1, 64, 8, at::kCPU, at::kFloat);
  kv->register_mha_layer(2); kv->register_mha_layer(2);
  auto state = std::make_shared<MambaStatePool>(16, at::kCPU);
  state->reserve_gdn_layers(2, 4, 3, 1, 2, 3, at::kFloat, at::kFloat);
  for (int i = 0; i < 2; ++i)
    state->register_gdn_layer(4, 3, 1, 2, 3, at::kFloat, at::kFloat);
  state->reserve_speculative(2, 4);
  HiCacheDevicePools pools{HiCacheMHADevicePool{kv, {2, 0}}, {}, HiCacheMambaDevicePool{state, {3, 1}}, {}};
  pools.full_draft = std::make_shared<PagedAttentionKvPool>(4, 64, 1, 64, 8, at::kCPU, at::kFloat);
  pools.full_draft->register_mha_layer(3);
  pools.full_draft->register_mha_layer(3);
  HiCacheArguments memory;
  memory.hicache_io_backend = "direct";
  memory.hicache_mem_layout = "page_first_direct";
  auto inputs = describe_hicache_device_pools(pools, memory);
  check(std::get<MHAHostStackPool>(inputs.full).device_capacity == 64 && inputs.state->device_capacity == 16 &&
        std::get<MHAHostStackPool>(inputs.full).layer_mapping == HostLayerMapping{{0, 1}, {2, 0}} &&
        inputs.state->layer_ids == std::vector<int>{3, 1}, "production layer routes changed");
  check(inputs.full_draft &&
        inputs.full_draft->layer_mapping == HostLayerMapping{{0, 0}, {1, 1}} &&
        inputs.full_draft->buffers.k_buffers.front().size(1) == 3,
        "draft sidecar lost its own layer routes or geometry");
  const auto& buffers = inputs.state->buffers;
  I bytes = buffers.temporal.nbytes();
  for (const auto& t : buffers.conv) bytes += t.nbytes();
  check(inputs.state->host_capacity_bytes == bytes &&
        std::get<MHAHostStackPool>(inputs.full).host_capacity_bytes == static_cast<I>(kv->memory_usage_bytes()),
        "production sizing included speculative scratch or lost padding");
  LayerDoneCounter counter(4, [] { return std::make_shared<CountWait>(); });
  counter.set_consumer(0);
  inputs.register_layer_counter(&counter);
  // Descriptor reads do not wait on the transfer they are about to produce.
  (void)describe_hicache_device_pools(pools, memory);
  (void)kv->key_cache(0);
  (void)state->gdn_temporal_state(1);
  (void)pools.full_draft->key_cache(0);
  (void)pools.full_draft->value_cache(1);
  const std::vector<int> expected_waits{1, 2, 1, 0};
  for (int layer = 0; layer < 4; ++layer)
    check(std::static_pointer_cast<CountWait>(counter.event(0).load_event(layer))->waits ==
              expected_waits[layer], "consumer used the wrong physical layer route");
  auto rejects = [&](HiCacheDevicePools invalid, HiCacheArguments args) {
    bool rejected = false;
    try { (void)describe_hicache_device_pools(invalid, args); }
    catch (const std::logic_error&) { rejected = true; }
    check(rejected, "incomplete production descriptor was accepted");
  };
  auto invalid = pools;
  std::get<HiCacheMHADevicePool>(invalid.full).layer_ids = {0}; rejects(invalid, memory);
  std::get<HiCacheMHADevicePool>(invalid.full).layer_ids = {0, 0}; rejects(invalid, memory);
  std::get<HiCacheMHADevicePool>(invalid.full).layer_ids = {0, -1}; rejects(invalid, memory);
  std::get<HiCacheMHADevicePool>(invalid.full).layer_ids = {0, 1}; rejects(invalid, memory);  // overlaps state
  std::get<HiCacheMHADevicePool>(invalid.full).pool.reset(); rejects(invalid, memory);
  invalid = pools;
  invalid.full_draft = std::make_shared<PagedAttentionKvPool>(4, 64, 1, 63, 8, at::kCPU, at::kFloat);
  invalid.full_draft->register_mha_layer(3);
  rejects(invalid, memory);
  auto kernel_memory = memory;
  kernel_memory.hicache_io_backend = "kernel";
  kernel_memory.hicache_mem_layout = "page_first";
  rejects(pools, kernel_memory);  // missing verified package, before host allocation
  invalid = {};
  std::weak_ptr<PagedAttentionKvPool> weak_kv = kv;
  std::weak_ptr<MambaStatePool> weak_state = state;
  kv.reset(); state.reset(); pools = {};
  check(!weak_kv.expired() && !weak_state.expired(), "pool registration lost its storage owners");
  inputs.register_layer_counter(nullptr);
  inputs.register_layer_counter = {};
  check(weak_kv.expired() && weak_state.expired(), "pool registration leaked its storage owners");
  check(std::get<MHAHostStackPool>(inputs.full).buffers.k_buffers[0].defined() && inputs.state->buffers.temporal.defined(),
        "transfer descriptors lost tensor ownership");
}
DsaKvPoolDescriptor mla_descriptor(int compression, bool skip) {
  DsaKvPoolDescriptor descriptor;
  descriptor.size = 512; descriptor.page_size = 64 * compression;
  descriptor.kv_lora_rank = 16; descriptor.index_head_dim = 128;
  descriptor.index_kpool = compression;
  descriptor.index_kpool_compress = compression > 1;
  descriptor.max_running_requests = 4;
  descriptor.layer_ids = {9, 4, 17};
  descriptor.skip_topk_layers = {false, skip, false};
  return descriptor;
}
void production_mla_inputs() {
  for (int compression : {1, 2, 4}) for (bool skip : {false, true}) {
    auto pool = std::make_shared<DSATokenToKVPool>(mla_descriptor(compression, skip), at::kCPU);
    HiCacheDevicePools pools;
    pools.full = HiCacheMLADevicePool{pool, {2, 0, 1}};
    HiCacheArguments memory;
    memory.hicache_io_backend = "direct"; memory.hicache_mem_layout = "page_first_direct";
    auto inputs = describe_hicache_device_pools(pools, memory);
    auto& full = std::get<MLAHostStackPool>(inputs.full);
    check(full.layer_mapping == HostLayerMapping{{0, 1}, {1, 2}, {2, 0}} &&
          full.device_capacity == 512 && full.geometry.layers == 3,
          "MLA production route confused model IDs with physical slots");
    const auto& side = full.sidecars.at(0);
    check(side.geometry.page_stride_bytes == 64 * 132 &&
          side.buffers.layer_mapping.at(2) == (skip ? 1 : 2) &&
          side.layer_mapping.contains(0) == !skip,
          "MLA index geometry or skipped layer routing changed");
    I bytes = 0;
    for (auto t : full.buffers.buffers) bytes += t.nbytes();
    for (auto t : side.buffers.buffers) bytes += t.nbytes();
    check(full.host_capacity_bytes == bytes, "MLA sizing included request-local compression tails");
    LayerDoneCounter counter(3, [] { return std::make_shared<CountWait>(); });
    counter.set_consumer(0);
    inputs.register_layer_counter(&counter);
    (void)describe_hicache_device_pools(pools, memory);
    for (int layer = 0; layer < 3; ++layer)
      check(std::static_pointer_cast<CountWait>(counter.event(0).load_event(layer))->waits == 0,
            "MLA descriptor acquisition waited on a transfer");
    (void)pool->get_key_buffer(9); (void)pool->get_index_k_with_scale_buffer(17);
    check(std::static_pointer_cast<CountWait>(counter.event(0).load_event(2))->waits == 1 &&
          std::static_pointer_cast<CountWait>(counter.event(0).load_event(1))->waits == 1,
          "MLA/index reads used the wrong transfer event");
    std::weak_ptr<DSATokenToKVPool> weak = pool;
    pool.reset(); pools = {};
    check(!weak.expired(), "MLA registration lost its pool owner");
    inputs.register_layer_counter(nullptr); inputs.register_layer_counter = {};
    check(weak.expired() && full.buffers.buffers[0].defined(), "MLA descriptor lifetime changed");
  }
  // A one-layer NEXTN draft MLA/index pool packs after the target's rows and
  // index pages.
  for (bool skip : {false, true}) {
    auto target = std::make_shared<DSATokenToKVPool>(mla_descriptor(2, skip), at::kCPU);
    auto draft_descriptor = mla_descriptor(2, false);
    draft_descriptor.layer_ids = {0}; draft_descriptor.skip_topk_layers = {false};
    auto draft = std::make_shared<DSATokenToKVPool>(draft_descriptor, at::kCPU);
    HiCacheDevicePools pools;
    pools.full = HiCacheMLADevicePool{target, {2, 0, 1}, {draft}};
    HiCacheArguments memory;
    memory.hicache_io_backend = "direct"; memory.hicache_mem_layout = "page_first_direct";
    auto inputs = describe_hicache_device_pools(pools, memory);
    const auto& full = std::get<MLAHostStackPool>(inputs.full);
    check(full.geometry.layers == 4 && full.buffers.target_layer_num == 3 &&
          full.buffers.layer_mapping.at(3) == 3 &&
          full.buffers.buffers[3].data_ptr() == draft->raw_key_buffer(0).data_ptr() &&
          full.layer_mapping == HostLayerMapping{{0, 1}, {1, 2}, {2, 0}},
          "MLA packed draft row is not physical layer target+0");
    const auto& side = full.sidecars.at(0);
    const int side_slot = skip ? 2 : 3;
    check(side.buffers.target_layer_num == 3 && side.buffers.layer_mapping.at(3) == side_slot &&
          side.buffers.buffers.size() == static_cast<std::size_t>(side_slot + 1) &&
          side.geometry.layers == side_slot + 1, "MLA packed draft index page not after the target's");
    I target_bytes = 0, draft_bytes = draft->raw_key_buffer(0).nbytes();
    for (std::size_t i = 0; i < 3; ++i) target_bytes += full.buffers.buffers[i].nbytes();
    for (std::size_t i = 0; i < static_cast<std::size_t>(side_slot); ++i)
      target_bytes += side.buffers.buffers[i].nbytes();
    draft_bytes += side.buffers.buffers[side_slot].nbytes();
    check(full.host_capacity_bytes == target_bytes && full.packed_draft_sizing.size() == 1 &&
          full.packed_draft_sizing[0].pool.host_capacity_bytes == draft_bytes &&
          full.packed_draft_sizing[0].target_capacity == 512 &&
          full.packed_draft_sizing[0].draft_capacity == 512, "MLA packed draft sizing changed");
    // A packed draft registers no transfer counter: its loads finish with
    // target transfer layer 0, which every target forward waits on first.
    LayerDoneCounter counter(3, [] { return std::make_shared<CountWait>(); });
    counter.set_consumer(0);
    inputs.register_layer_counter(&counter);
    (void)draft->get_key_buffer(0); (void)draft->get_index_k_with_scale_buffer(0);
    for (int layer = 0; layer < 3; ++layer)
      check(std::static_pointer_cast<CountWait>(counter.event(0).load_event(layer))->waits == 0,
            "MLA packed draft read waited on a transfer event");
    inputs.register_layer_counter(nullptr);
    auto rejects = [&](std::shared_ptr<DSATokenToKVPool> bad) {
      HiCacheDevicePools invalid;
      invalid.full = HiCacheMLADevicePool{target, {2, 0, 1}, {bad}};
      bool rejected = false;
      try { (void)describe_hicache_device_pools(invalid, memory); }
      catch (const std::invalid_argument&) { rejected = true; }
      check(rejected, "invalid MLA packed draft was accepted");
    };
    rejects(nullptr);
    auto two = draft_descriptor; two.layer_ids = {0, 1}; two.skip_topk_layers = {false, false};
    rejects(std::make_shared<DSATokenToKVPool>(two, at::kCPU));
    auto small = draft_descriptor; small.size = 256;
    rejects(std::make_shared<DSATokenToKVPool>(small, at::kCPU));
    auto wide = draft_descriptor; wide.kv_lora_rank = 32;
    rejects(std::make_shared<DSATokenToKVPool>(wide, at::kCPU));
    auto unindexed = draft_descriptor; unindexed.skip_topk_layers = {true};
    rejects(std::make_shared<DSATokenToKVPool>(unindexed, at::kCPU));
  }
}
void cpu() {
  production_inputs();
  production_mla_inputs();
  {
    HybridPrefixCache cache(config(0, 1), {});
    HiCacheArguments memory;
    HostStackParams params;
    params.construction.sample = [](bool) -> HostMemorySnapshot {
      throw std::runtime_error("disabled attachment sampled host memory");
    };
    auto unexpected_min = [](double) -> double {
      throw std::runtime_error("disabled attachment entered a collective");
    };
    auto unexpected_registration = [](LayerDoneCounter*) {
      throw std::runtime_error("disabled attachment registered a counter");
    };
    attach_hicache(cache, memory, params, {}, {}, {}, unexpected_min, unexpected_registration);
    attach_hicache(cache, memory, params, HiCacheDevicePools{}, unexpected_min);
    attach_hicache(cache, memory, params, MLAHostStackPool{}, {}, {},
                   unexpected_min, unexpected_registration);
    check(!memory.hicache_ratio && !cache.tree()->layer_done_counter(),
          "disabled attachment changed arguments or cache");
    memory.enable_hierarchical_cache = true;
    bool rejected = false;
    try { attach_hicache(cache, memory, params, MHAHostStackPool{}); }
    catch (const std::logic_error&) { rejected = true; }
    check(rejected, "unresolved arguments reached host construction");
  }
  // MLA sizing retains draft-pool grouping and index bytes. Flattening draft
  // layers before integer division would round each layer separately.
  for (bool draft : {false, true}) {
    HybridPrefixCache cache(config(0, 4), {});
    MLAHostStackPool full;
    full.device_capacity = 64; full.host_capacity_bytes = 10000;
    full.buffers.target_layer_num = 2;
    if (draft) {
      full.buffers.layer_mapping = {{2, 0}, {3, 1}};
      full.packed_draft_sizing.push_back({{0, {{501, {}}, {502, {}}}}, 64, 15});
    }
    HiCacheArguments memory;
    memory.enable_hierarchical_cache = true;
    handle_hicache_ratio_default(memory, {}); handle_hicache(memory, {});
    HostStackParams params; params.page_size = 4;
    int sampled = 0, reduced = 0, registered = 0;
    params.construction.sample = [&](bool automatic) {
      check(automatic, "MLA attachment sampled outside automatic scope"); ++sampled;
      return HostMemorySnapshot{kHiCacheHostMemoryReserveBytes + 10000, 0, 1};
    };
    HostMemoryBudgetScope outer(123456);
    const auto before = HostMemoryBudgetScope::current();
    bool rejected = false;
    try {
      attach_hicache(cache, memory, params, full, {}, {}, [&](double ratio) {
        ++reduced;
        check(std::abs(ratio - 7600.0 / (10000 + (draft ? 1003 * 64 / 15 : 0))) < 1e-12,
              "MLA/index draft grouping differs from T sizing");
        return ratio;
      }, [&](LayerDoneCounter*) { ++registered; });
    } catch (const std::invalid_argument&) { rejected = true; }
    check(rejected && sampled == 1 && reduced == 1 && registered == 0 &&
          !cache.tree()->layer_done_counter() && HostMemoryBudgetScope::current() == before,
          "failed MLA assembly published a controller or leaked budget");
  }
  // An assembly failure must unwind the single auto-size scope without
  // publishing a controller/consumer. Packed draft bytes scale to target
  // capacity, independently of their smaller device allocation.
  for (int page : {1, 4}) for (int kind : {0, 1, 2}) {
    HybridPrefixCache cache(config(kind, page), {});
    HiCacheArguments memory;
    memory.enable_hierarchical_cache = true;
    handle_hicache_ratio_default(memory, {});
    handle_hicache(memory, {});
    HostStackParams params;
    params.page_size = page;
    int sampled = 0, reduced = 0, registered = 0;
    params.construction.sample = [&](bool auto_size) {
      check(auto_size, "attachment did not use the automatic sample");
      ++sampled;
      return HostMemorySnapshot{kHiCacheHostMemoryReserveBytes + 10000, 0, 1};
    };
    MHAHostStackPool full;
    full.device_capacity = 64; full.host_capacity_bytes = 10000;
    MHATransferBufferInfo draft;
    draft.k_buffers = {at::zeros({16 + page, 2, 8})};
    draft.v_buffers = {at::zeros_like(draft.k_buffers[0])};
    draft.target_layer_num = 1;
    full.packed_drafts.push_back(draft);
    I bytes = 10000 + (16 + page) * 2 * 8 * 4 * 2 * 64 / 16;
    std::optional<MHAHostStackPool> swa;
    std::optional<MambaHostStackPool> state;
    if (kind == 1) { swa = full; bytes *= 2; }
    if (kind == 2) {
      state.emplace(); state->device_capacity = 16; state->host_capacity_bytes = 2000;
      MambaStateBufferInfo s;
      s.temporal = at::zeros({1, 5, 2, 3});
      s.conv = {at::zeros({1, 5, 4, 3})};
      s.extra_checkpoint_buffers = {at::zeros({5, 2}, at::kLong)};
      state->packed_drafts.push_back(s);
      bytes += 2000 + (5 * (2 * 3 + 4 * 3) * 4 + 5 * 2 * 8) * 16 / 4;
    }
    HostMemoryBudgetScope outer(123456);
    const auto before = HostMemoryBudgetScope::current();
    bool rejected = false;
    try {
      attach_hicache(cache, memory, params, full, swa, state,
          [&](double value) {
            ++reduced;
            check(std::abs(value - 7600.0 / bytes) < 1e-12,
                  "stack/draft estimate differs from T capacity scaling");
            check(HostMemoryBudgetScope::current() == before,
                  "auto-size entered construction before world MIN");
            return value;
          }, [&](LayerDoneCounter*) { ++registered; });
    } catch (const std::invalid_argument&) { rejected = true; }
    check(rejected && sampled == 1 && reduced == 1 && registered == 0 &&
          !cache.tree()->layer_done_counter(), "failed attachment published a partial stack");
    check(HostMemoryBudgetScope::current() == before, "failed attachment leaked its budget scope");
  }
  for (int page : {1, 4}) for (int kind : {0, 1, 2}) {
    HybridPrefixCache cache(config(kind, page), {});
    auto full = cache.hicache_allocator(CT::FULL);
    auto slots = full.alloc(32);
    check(slots && slots->size() == 32 && cache.available_kv() == 32, "FULL uses a separate ledger");
    check(!full.alloc(64) && cache.available_kv() == 32, "failed FULL allocation mutated free list");
    if (kind == 1) {
      auto side = cache.hicache_allocator(CT::SWA);
      check(cache.available_swa() == 64, "FULL load reserved an unwanted SWA prefix");
      auto window = side.alloc(16);
      check(window && cache.available_swa() == 48, "SWA load ignored live ledger");
      side.free(window);
    }
    if (kind == 2) {
      auto state = cache.hicache_allocator(CT::MAMBA);
      cache.mamba_alloc_group_begin(3);
      auto one = state.alloc(1), two = state.alloc(2);
      check(one && two && cache.available_mamba() == 11, "state allocation group semantics differ from T");
      check(!state.alloc(12), "state load consumed admission group for a bulk allocation");
      state.free(one); state.free(two);
      cache.mamba_alloc_group_end();
      check(cache.available_mamba() == 16, "state rollback leaked reserved slots");
    }
    full.free(slots);
    check(cache.available_kv() == 64 && cache.reset(), "FULL rollback leaked pages");
  }
  std::cout << "6 live allocator configurations passed\n";
}

void mla_gpu(const std::shared_ptr<PackageKernels>& kernels) {
  for (const auto* op : {"sgl_kernel::transfer_kv_direct",
                        "sgl_kernel::transfer_kv_per_layer_direct_pf_lf",
                        "sgl_kernel::transfer_kv_all_layer_direct_lf_pf"})
    kernels->require_c10_operator(op);
  const at::Device device(at::kCUDA, 0);
  int cycles = 0;
  for (int page : {1, 4}) for (const std::string layout : {"layer_first", "page_first_direct"})
      for (bool automatic : {false, true}) {
    HybridPrefixCache cache(config(0, page), {});
    MLAHostStackPool full;
    full.device_capacity = 64;
    full.geometry = {3, 16, at::kFloat};
    full.buffers.target_layer_num = 3;
    full.layer_mapping = {{0, 0}, {2, 2}};
    full.buffers.layer_mapping = {{0, 0}, {2, 1}, {3, 2}};
    for (int i = 0; i < 3; ++i)
      full.buffers.buffers.push_back(at::zeros({64 + page, 1, 16},
          at::TensorOptions().device(device).dtype(at::kFloat)));
    full.make_transfer = [kernels](auto host, auto buffers) {
      auto binding = std::make_shared<L2PoolBinding>(
          *make_mla_direct_l2_binding(std::move(host), std::move(buffers)));
      binding->code_owner = kernels; return binding;
    };
    IndexHostStackPool side;
    side.name = "indexer"; side.geometry = {2, page * 132};
    side.buffers.target_layer_num = 3;
    side.layer_mapping = {{0, 0}};
    side.buffers.layer_mapping = {{0, 0}, {3, 1}};
    for (int i = 0; i < 2; ++i)
      side.buffers.buffers.push_back(at::zeros({64 / page + 1, page * 132},
          at::TensorOptions().device(device).dtype(at::kByte)));
    side.make_transfer = [kernels](auto host, auto buffers) {
      auto binding = std::make_shared<L2PoolBinding>(
          *make_index_direct_l2_binding(std::move(host), std::move(buffers)));
      binding->code_owner = kernels; return binding;
    };
    full.host_capacity_bytes = full.buffers.buffers[0].nbytes() * 2 +
                               side.buffers.buffers[0].nbytes();
    full.packed_draft_sizing.push_back({{static_cast<I>(
        full.buffers.buffers[2].nbytes() + side.buffers.buffers[1].nbytes()), {}}, 64, 64});
    full.sidecars.push_back(side);
    HostMemoryBudgetScope budget(1LL << 30);
    HostStackParams params; params.page_size = page;
    params.construction.allocate = make_mmap_host_allocator();
    int sampled = 0, reduced = 0, registered = 0;
    params.construction.sample = [&](bool value) {
      check(value, "MLA construction sampled outside automatic scope"); ++sampled;
      return HostMemorySnapshot{kHiCacheHostMemoryReserveBytes + (1LL << 30), 0, 1};
    };
    HiCacheArguments memory;
    memory.enable_hierarchical_cache = true;
    memory.hicache_io_backend = "direct"; memory.hicache_mem_layout = layout;
    memory.hicache_write_policy = automatic ? "write_through" : "write_back";
    if (!automatic) memory.hicache_ratio = 2;
    handle_hicache_ratio_default(memory, {}); handle_hicache(memory, {});
    attach_hicache(cache, memory, params, full, {}, {},
        [&](double ratio) { ++reduced; return ratio; }, [&](LayerDoneCounter* counter) {
          check(counter == cache.tree()->layer_done_counter(), "MLA counter published before attachment");
          ++registered;
        });
    check(sampled == int(automatic) && reduced == int(automatic) && registered == 1,
          "MLA attachment sizing/consumer lifecycle differs from T");
    auto* tree = cache.tree();
    auto group = tree->host_pool_group();
    check(group->entries().size() == 2 && !group->get_entry("indexer").device_pool->alloc,
          "MLA index acquired an independent allocation ledger");
    struct Payload { at::Tensor data; bool index; };
    std::vector<Payload> payloads;
    for (auto t : full.buffers.buffers) payloads.push_back({t, false});
    for (auto t : side.buffers.buffers) payloads.push_back({t, true});
    auto rows = [&](const auto& values, bool pages) {
      auto result = at::tensor(std::vector<I>(values.begin(), values.end()),
          at::TensorOptions().dtype(at::kLong));
      if (pages) result = at::floor_divide(result.reshape({-1, page}).select(1, 0), page);
      return result.to(device);
    };
    for (int cycle = 0; cycle < 3; ++cycle, ++cycles) {
      auto owned = cache.hicache_allocator(CT::FULL).alloc(32);
      check(bool(owned), "MLA live allocator exhausted after reset");
      std::vector<I> key(33); std::iota(key.begin(), key.end(), 100 + cycle * 100);
      std::vector<at::Tensor> expected;
      for (auto p : payloads) {
        p.data.copy_((at::arange(p.data.numel(), at::TensorOptions().dtype(at::kLong)) +
            cycle * 13 + expected.size() * 17).reshape(p.data.sizes()).to(p.data.options()));
        expected.push_back(p.data.index_select(0, rows(*owned, p.index)).cpu());
      }
      tree->insert(std::vector<I>(key.begin(), key.begin() + 32), narrow(owned), {}, 0);
      tree->writing_check(true);
      tree->evict(EvictParams{.num_tokens = 64});
      check(cache.available_kv() == 64, "MLA backup/eviction leaked device slots");
      for (auto p : payloads) p.data.zero_();
      HybridCacheRequest req;
      check(cache.match(req, key, 32) == 0 && req.host_hit_length == 32,
            "MLA/index host prefix was not published");
      const auto loaded = cache.init_load_back(req);
      check(loaded && *loaded == 32, "MLA live allocator reload failed");
      cache.admit(req);
      tree->layer_done_counter()->set_consumer(tree->ready_to_load_host_cache());
      tree->layer_done_counter()->wait_until(2);
      c10::cuda::getCurrentCUDAStream().synchronize();
      tree->loading_check(1);
      for (std::size_t i = 0; i < payloads.size(); ++i)
        check(at::equal(payloads[i].data.index_select(0, rows(req.kv, payloads[i].index)).cpu(), expected[i]),
              "MLA/index or packed draft changed during live allocator reload");
      cache.release(req, key, false);
      check(cache.reset() && cache.available_kv() == 64, "MLA attachment reset leaked slots");
    }
  }
  std::cout << cycles << " MLA/index attachment spill/reload/reset cycles pass\n";
}

void production_mla_gpu(const std::shared_ptr<PackageKernels>& kernels) {
  const at::Device device(at::kCUDA, 0);
  int cycles = 0;
  for (int compression : {1, 2}) for (bool skip : {false, true})
      for (const std::string backend : {"direct", "kernel"})
      for (bool paged : {false, true}) for (bool hybrid : {false, true})
      for (bool packed : {false, true}) {
    const auto descriptor = mla_descriptor(compression, skip);
    auto pool = std::make_shared<DSATokenToKVPool>(descriptor, device);
    // A NEXTN draft: one MLA/index layer on the target's FULL slots, packed
    // into the same host pages.
    auto draft_descriptor = mla_descriptor(compression, false);
    draft_descriptor.layer_ids = {0}; draft_descriptor.skip_topk_layers = {false};
    auto draft = packed ? std::make_shared<DSATokenToKVPool>(draft_descriptor, device) : nullptr;
    auto cfg = config(hybrid ? 2 : 0, descriptor.page_size); cfg.kv_slots = descriptor.size;
    auto state = std::make_shared<MambaStatePool>(16, device);
    KDAStateDescriptor shape{8, 3, 1, 2, 4, at::kBFloat16, at::kFloat};
    state->reserve_kda_layers(2, shape);
    for (int i = 0; i < 2; ++i) state->register_kda_layer(shape);
    HybridPrefixCache cache(cfg, {
      [state](int src, int dst) { state->copy_slot(src, dst); },
      [state](int slot) { state->clear_slot(slot); }});
    HiCacheDevicePools pools;
    pools.full = HiCacheMLADevicePool{pool, hybrid ? std::vector<int>{4, 0, 2} : std::vector<int>{2, 0, 1},
        packed ? std::vector{draft} : std::vector<std::shared_ptr<DSATokenToKVPool>>{}};
    if (hybrid) pools.state = HiCacheMambaDevicePool{state, {3, 1}};
    pools.kernels = kernels;
    HiCacheArguments memory;
    memory.enable_hierarchical_cache = true;
    memory.hicache_ratio = 2;
    memory.hicache_io_backend = backend;
    memory.hicache_mem_layout = paged ? "page_first" : "layer_first";
    memory.hicache_write_policy = skip ? "write_back" : "write_through";
    handle_hicache_ratio_default(memory, {}); handle_hicache(memory, {});
    HostStackParams params; params.construction.allocate = make_mmap_host_allocator();
    HostMemoryBudgetScope budget(1LL << 30);
    if (hybrid && !paged) {
      // MambaPoolHost rejects layer_first for both IO backends.
      bool rejected = false;
      try { attach_hicache(cache, memory, params, pools); }
      catch (const std::invalid_argument&) { rejected = true; }
      check(rejected && !cache.tree()->layer_done_counter(),
            "unsupported recurrent layout published a controller");
      continue;
    }
    attach_hicache(cache, memory, params, pools);
    auto* tree = cache.tree();
    struct Payload { at::Tensor data; bool index; int axis = 0; bool state = false; };
    std::vector<Payload> payloads;
    for (auto id : descriptor.layer_ids) {
      payloads.push_back({pool->raw_key_buffer(id), false});
      auto index = pool->raw_index_k_with_scale_buffer(id);
      if (index.numel()) payloads.push_back({index, true});
    }
    if (draft) {
      payloads.push_back({draft->raw_key_buffer(0), false});
      payloads.push_back({draft->raw_index_k_with_scale_buffer(0), true});
    }
    if (hybrid) {
      const auto info = state->get_device_buffer_info();
      payloads.push_back({info.temporal, false, 1, true});
      for (auto t : info.conv) payloads.push_back({t, false, 1, true});
      check(state->layer_transfer_binding().counter() == tree->layer_done_counter(),
            "MLA and recurrent consumers did not share their controller");
    }
    auto rows = [&](const auto& ids, bool index_pages) {
      std::vector<I> result;
      for (std::size_t i = 0; i < ids.size(); i += index_pages ? descriptor.page_size : 1)
        result.push_back(index_pages ? ids[i] / descriptor.page_size : ids[i]);
      return at::tensor(result, at::TensorOptions().dtype(at::kLong).device(device));
    };
    for (int cycle = 0; cycle < 2; ++cycle, ++cycles) {
      auto owned = cache.hicache_allocator(CT::FULL).alloc(256);
      check(bool(owned), "production MLA allocator exhausted");
      std::vector<I> key(257); std::iota(key.begin(), key.end(), 1000 + cycle * 1000);
      auto state_slot = hybrid ? cache.hicache_allocator(CT::MAMBA).alloc(1) : HostIndices{};
      check(!hybrid || bool(state_slot), "MLA hybrid state allocation failed");
      std::vector<at::Tensor> expected;
      for (auto p : payloads) {
        p.data.copy_(((at::arange(p.data.numel(), at::TensorOptions().dtype(at::kLong)) +
            cycle * 13 + expected.size() * 17) % 251).reshape(p.data.sizes()).to(p.data.options()));
        expected.push_back(p.data.index_select(p.axis, rows(p.state ? *state_slot : *owned, p.index)).cpu());
      }
      const auto values = narrow(owned);
      InsertParams put; put.key = std::span<const I>(key).first(256); put.value = values;
      if (hybrid) put.mamba_value = state_slot->front();
      tree->insert(put);
      tree->writing_check(true);
      tree->evict(EvictParams{.num_tokens = descriptor.size, .mamba_num = hybrid ? 16 : 0});
      check(cache.available_kv() == descriptor.size, "production MLA eviction leaked slots");
      for (auto p : payloads) p.data.zero_();
      HybridCacheRequest req;
      check(cache.match(req, key, 256) == 0 && req.host_hit_length == 256,
            "production MLA host prefix missing");
      const auto loaded = cache.init_load_back(req);
      check(loaded && *loaded == 256, "production MLA host load failed");
      cache.admit(req);
      tree->layer_done_counter()->set_consumer(tree->ready_to_load_host_cache());
      // Read through the actual consumer accessor, not a fixture-owned fence.
      (void)pool->get_key_buffer(9);
      (void)pool->get_index_k_with_scale_buffer(17);
      if (hybrid) for (int i = 0; i < 2; ++i) (void)state->kda_temporal_state(i);
      c10::cuda::getCurrentCUDAStream().synchronize();
      tree->loading_check(1);
      for (std::size_t i = 0; i < payloads.size(); ++i)
        check(at::equal(payloads[i].data.index_select(payloads[i].axis,
            rows(payloads[i].state ? std::vector<std::int32_t>{req.mamba} : req.kv, payloads[i].index)).cpu(), expected[i]),
              "production MLA/index changed after GPU eviction and host reload");
      cache.release(req, key, false);
      check(cache.reset() && cache.available_kv() == descriptor.size &&
            (!hybrid || cache.available_mamba() == 16),
            "production MLA reset leaked slots or transfer receipts");
    }
    pool->register_layer_transfer_counter(nullptr, {});
    state->register_layer_transfer_counter(nullptr, {});
  }
  std::cout << cycles << " production MLA/index (packed draft on/off) spill/reload/reset cycles pass\n";
}

// The DeepSeek V4 HiCache stack through production attachment: logical FULL
// anchor, paged SWA, FULL-derived (incl. folded low-ratio index) pages and
// SWA-derived checkpoint rings survive eviction and reload; invalid stacks are
// rejected.
void compressed_gpu(const std::shared_ptr<PackageKernels>& kernels) {
  const at::Device device(at::kCUDA, 0);
  const auto bytes = at::TensorOptions().device(device).dtype(at::kByte);
  int cycles = 0;
  for (int page : {4, 8}) for (const std::string backend : {"direct", "kernel"})
      for (const std::string layout : backend == "direct"
               ? std::vector<std::string>{"layer_first", "page_first_direct"}
               : std::vector<std::string>{"layer_first", "page_first"}) {
    const I pages = 64 / page + 1, swa_window = 16;
    auto region = [&](const char* name, const char* from, std::vector<I> layers, I rows,
                      I row_bytes, I slots, const char* format, I ratio) {
      std::vector<at::Tensor> buffers;
      for (std::size_t i = 0; i < layers.size(); ++i) buffers.push_back(at::zeros({rows, row_bytes}, bytes));
      return DevicePoolInfo{name, from, std::move(layers),
                            PagedBufferInfo::from_buffers(std::move(buffers), slots, format, ratio)};
    };
    HiCacheCompressedDevicePool compressed;
    compressed.infos.push_back(region("swa", "swa", {0, 1}, pages, 128, page, "v4", 0));
    compressed.infos.push_back(region("c1", "kv", {0}, pages, 512, page, "v4", 1));
    compressed.infos.push_back(region("c1_indexer", "kv", {0}, 2 * pages, 64, page / 2, "index_fused", 1));
    compressed.infos.push_back(region("c4", "kv", {1}, pages, 64, page / 4, "v4", 4));
    compressed.infos.push_back(region("c4_indexer", "kv", {1}, pages, 256, page / 4, "index_fused", 4));
    CheckpointBufferInfo rings;
    rings.states.push_back({at::zeros({pages, 256}, bytes), 2, at::kFloat});
    compressed.infos.push_back({"c4_state", "swa", {1}, rings});
    compressed.stage_layer_ids = {0, 1};
    compressed.page_size = compressed.swa_page_size = page;
    compressed.full_size = compressed.swa_size = 64;
    // DSpark: one draft pool keeps every stage, here deeper than the target.
    compressed.packed_drafts.push_back({region("swa", "swa", {0, 1, 2}, pages, 128, page, "v4", 0)});
    int registered = 0;
    HybridPrefixCache cache(config(1, page), {});
    compressed.register_layer_transfer_counter = [&](LayerDoneCounter* counter) {
      check(counter == cache.tree()->layer_done_counter(), "compressed counter published early");
      ++registered;
    };
    HiCacheDevicePools pools;
    pools.kernels = kernels;
    pools.compressed = compressed;
    HostMemoryBudgetScope budget(1LL << 30);
    HostStackParams params;
    params.construction.allocate = make_mmap_host_allocator();
    params.construction.sample = [](bool) -> HostMemorySnapshot {
      throw std::logic_error("compressed attachment sampled automatic host memory");
    };
    auto arguments = [&](std::optional<double> ratio, I size, std::string mem_layout) {
      HiCacheArguments memory;
      memory.enable_hierarchical_cache = true;
      memory.hicache_io_backend = backend;
      memory.hicache_mem_layout = std::move(mem_layout);
      memory.hicache_write_policy = "write_through";
      memory.hicache_ratio = ratio;
      memory.hicache_size = size;
      handle_hicache_ratio_default(memory, {});
      handle_hicache(memory, {});
      return memory;
    };
    auto rejects = [&](HiCacheArguments memory, const char* expected) {
      try { attach_hicache(cache, memory, params, pools); }
      catch (const std::exception& e) {
        check(std::string(e.what()).find(expected) != std::string::npos, e.what());
        check(!cache.tree()->layer_done_counter() && registered == 0, "rejected attachment had effects");
        return;
      }
      throw std::runtime_error(std::string("compressed attachment accepted: ") + expected);
    };
    rejects(arguments({}, 0, layout), "auto-sizing does not support");
    rejects(arguments({}, 1, layout), "does not support --hicache-size");
    if (backend == "kernel") rejects(arguments(2.0, 0, "page_head"), "Unsupported layout");
    for (const auto& [draft, expected] : std::vector<std::pair<DevicePoolInfo, const char*>>{
             {region("c4", "kv", {0}, pages, 64, page / 4, "v4", 4), "requires paged SWA storage"},
             {region("swa", "swa", {0}, pages, 64, page, "v4", 0), "geometry differs"}}) {
      auto bad = pools;
      bad.compressed->packed_drafts = {{draft}};
      auto bad_memory = arguments(1.5, 0, layout);
      try { attach_hicache(cache, bad_memory, params, bad); }
      catch (const std::exception& e) {
        check(std::string(e.what()).find(expected) != std::string::npos, e.what());
        check(!cache.tree()->layer_done_counter() && registered == 0, "rejected draft attachment had effects");
        continue;
      }
      throw std::runtime_error(std::string("compressed draft accepted: ") + expected);
    }
    auto memory = arguments(1.5, 0, layout);
    attach_hicache(cache, memory, params, pools);
    check(registered == 1, "compressed pool waits were not registered");
    const auto& swa_entry = cache.tree()->host_pool_group()->get_entry("swa");
    check(std::dynamic_pointer_cast<PagedHostPool>(swa_entry.host_pool)->geometry().layers == 5 &&
          swa_entry.device_pool->packed_draft_pools.size() == 3,
          "packed draft SWA layers do not follow the target SWA layers");
    auto* tree = cache.tree();
    auto group = tree->host_pool_group();
    const I full_pages = static_cast<I>((64 / page) * 1.5);
    std::vector<std::string> names;
    for (const auto& e : group->entries()) names.push_back(e.name);
    check(names == std::vector<std::string>{"kv", "swa", "c1", "c1_indexer", "c4", "c4_indexer", "c4_state"},
          "compressed entry order differs from T");
    check(group->get_entry().host_pool->logical_size() == full_pages * page &&
          group->get_entry().is_primary_index_anchor &&
          group->get_entry("swa").host_pool->logical_size() == full_pages * page &&
          bool(group->get_entry("swa").device_pool->alloc) &&
          !group->get_entry("c4").device_pool->alloc && !group->get_entry("c4_state").device_pool->alloc,
          "compressed host pages or allocation ownership differ from T");
    for (const auto& e : group->entries()) {
      if (e.name == "kv") continue;
      auto paged = std::dynamic_pointer_cast<PagedHostPool>(e.host_pool);
      check(paged && paged->layout() == layout, "compressed payload layout differs");
      const auto expected = e.name == "c1_indexer" ? 128 : e.name == "c4_state" ? 256 :
          std::get<PagedBufferInfo>(std::find_if(compressed.infos.begin(), compressed.infos.end(),
              [&](const auto& info) { return info.pool_name == e.name; })->buffer_info).page_bytes;
      check(paged->geometry().item_bytes == expected, "compressed row bytes differ (fold/state)");
    }
    struct Payload { at::Tensor data; bool window; I fold; };
    std::vector<Payload> payloads;
    for (const auto& info : compressed.infos) {
      if (const auto* p = std::get_if<PagedBufferInfo>(&info.buffer_info))
        for (const auto& t : p->buffers)
          payloads.push_back({t, info.pool_name == "swa", info.pool_name == "c1_indexer" ? 2 : 1});
      else
        for (const auto& s : std::get<CheckpointBufferInfo>(info.buffer_info).states)
          payloads.push_back({s.pages, true, 1});
    }
    // Packed drafts reload with the target SWA indices before the last target layer.
    for (const auto& draft : compressed.packed_drafts)
      for (const auto& t : std::get<PagedBufferInfo>(draft.front().buffer_info).buffers)
        payloads.push_back({t, true, 1});
    auto page_rows = [&](std::span<const std::int32_t> slots, I fold) {
      std::vector<I> rows;
      for (std::size_t i = 0; i < slots.size(); i += page)
        for (I f = 0; f < fold; ++f) rows.push_back(slots[i] / page * fold + f);
      return at::tensor(rows, at::TensorOptions().dtype(at::kLong)).to(device);
    };
    std::vector<I> key(33); std::iota(key.begin(), key.end(), 300);
    for (int cycle = 0; cycle < 4; ++cycle, ++cycles) {
      InsertParams put;
      put.key = std::span<const I>(key).first(32);
      const auto values = narrow(cache.hicache_allocator(CT::FULL).alloc(32));
      put.value = values;
      auto s = cache.hicache_allocator(CT::SWA).alloc(32);
      const auto window = narrow(s);
      cache.swa_allocator()->set_full_to_swa_mapping(std::vector<I>(values.begin(), values.end()), *s);
      std::vector<at::Tensor> expected;
      for (auto p : payloads) {
        p.data.copy_((at::arange(p.data.numel(), at::TensorOptions().dtype(at::kLong)) * 7 + cycle * 31 +
            expected.size() * 11).remainder(251).to(at::kByte).reshape(p.data.sizes()));
        auto rows = p.window ? std::vector<std::int32_t>(window.end() - swa_window, window.end()) : values;
        expected.push_back(p.data.index_select(0, page_rows(rows, p.fold)).cpu());
      }
      tree->insert(put);
      tree->writing_check(true);
      tree->evict(EvictParams{.num_tokens = 64, .swa_num_tokens = 64});
      check(cache.available_kv() == 64 && cache.available_swa() == 64,
            "compressed backup/eviction leaked device slots");
      for (auto p : payloads) p.data.zero_();
      HybridCacheRequest req;
      check(cache.match(req, key, 32) == 0 && req.host_hit_length == 32,
            "compressed host prefix was not published");
      const auto loaded = cache.init_load_back(req);
      check(loaded && *loaded == 32, "compressed live allocator reload failed");
      cache.admit(req);
      tree->layer_done_counter()->set_consumer(tree->ready_to_load_host_cache());
      tree->layer_done_counter()->wait_until(1);
      c10::cuda::getCurrentCUDAStream().synchronize();
      tree->loading_check(1);
      auto mapped = cache.swa_allocator()->translate_loc_from_full_to_swa(
          std::vector<I>(req.kv.end() - swa_window, req.kv.end()));
      const std::vector<std::int32_t> reloaded_window(mapped.begin(), mapped.end());
      for (std::size_t i = 0; i < payloads.size(); ++i) {
        const auto& p = payloads[i];
        const auto& rows = p.window ? reloaded_window : req.kv;
        check(at::equal(p.data.index_select(0, page_rows(rows, p.fold)).cpu(), expected[i]),
              "compressed region changed after GPU eviction and host reload");
      }
      (void)cache.prepare_extend({{&req, 32, 1}});
      cache.release(req, key, false);
      tree->evict(EvictParams{.num_tokens = 64, .swa_num_tokens = 64});
      tree->evict_host(128);
      check(cache.available_kv() == 64 && cache.available_swa() == 64 && cache.reset(),
            "compressed cancel/evict/reuse leaked slots or receipts");
    }
  }
  std::cout << cycles << " compressed FULL+SWA attachment spill/reload/reset cycles pass\n";
}

// QSA KV pool + MambaStatePool slot siblings (Qwen4-Exp): MHA root with a
// KEY_ROWS indexer sidecar, recurrent state with PLE short convolution and
// host-resident n-gram context, and an optional packed one-layer draft.
void production_qsa_gpu(const std::shared_ptr<PackageKernels>& kernels) {
  const at::Device device(at::kCUDA, 0);
  int cycles = 0;
  constexpr int page = 8;
  for (const std::string backend : {"direct", "kernel"}) for (bool draft : {false, true}) {
    auto kv = std::make_shared<PagedAttentionKvPool>(4, 64, page, 64 / page, 64, device, at::kFloat);
    kv->register_layer(AttentionKvKind::Qsa); kv->register_layer(AttentionKvKind::Qsa);
    std::shared_ptr<PagedAttentionKvPool> draft_kv;
    if (draft) {
      draft_kv = std::make_shared<PagedAttentionKvPool>(4, 64, page, 64 / page, 64, device, at::kFloat);
      draft_kv->register_layer(AttentionKvKind::Qsa);
    }
    auto state = std::make_shared<MambaStatePool>(16, device);
    state->reserve_gdn_layers(2, 4, 3, 1, 2, 4, at::kFloat, at::kFloat);
    for (int i = 0; i < 2; ++i) state->register_gdn_layer(4, 3, 1, 2, 4, at::kFloat, at::kFloat);
    state->reserve_ple_layers(1, 4, 3, at::kFloat);
    state->register_ple_layer(4, 3, 9, at::kFloat);
    HybridPrefixCache cache(config(2, page), {
      [state](int src, int dst) { state->copy_slot(src, dst); },
      [state](int slot) { state->clear_slot(slot); }});
    HiCacheDevicePools pools;
    HiCacheMHADevicePool root{kv, {1, 3}, {}};
    if (draft) root.packed_drafts = {draft_kv};
    pools.full = root;
    pools.state = HiCacheMambaDevicePool{state, {0, 2}, {2}};
    pools.kernels = kernels;
    HiCacheArguments memory;
    memory.enable_hierarchical_cache = true;
    memory.hicache_ratio = 2;
    memory.hicache_io_backend = backend;
    memory.hicache_mem_layout = backend == "direct" ? "page_first_direct" : "page_first";
    memory.hicache_write_policy = draft ? "write_back" : "write_through";
    handle_hicache_ratio_default(memory, {}); handle_hicache(memory, {});
    HostStackParams params; params.construction.allocate = make_mmap_host_allocator();
    HostMemoryBudgetScope budget(1LL << 30);
    attach_hicache(cache, memory, params, pools);
    auto* tree = cache.tree();
    auto group = tree->host_pool_group();
    check(group->entries().size() == 3 && !group->get_entry("indexer").device_pool->alloc,
          "QSA indexer acquired an independent ledger or the stack lost an entry");
    check(state->layer_transfer_binding().counter() == tree->layer_done_counter(),
          "QSA and recurrent consumers did not share their controller");
    struct Payload { at::Tensor data; bool page_rows = false; int axis = 0; bool state = false; };
    std::vector<Payload> payloads;
    for (const auto& pool : {kv, draft_kv}) {
      if (!pool) continue;
      const auto info = pool->get_device_buffer_info();
      for (auto t : info.k_buffers) payloads.push_back({t});
      for (auto t : info.v_buffers) payloads.push_back({t});
      for (auto t : std::get<IndexKeyBufferInfo>(pool->get_device_pool_infos().front().buffer_info).page_views())
        payloads.push_back({t, true});
    }
    const auto info = state->get_device_buffer_info();
    payloads.push_back({info.temporal, false, 1, true});
    for (auto t : info.conv) payloads.push_back({t, false, 1, true});
    for (auto t : info.extra_checkpoint_buffers) payloads.push_back({t, false, 0, true});
    auto rows = [&](const auto& ids, bool pages, at::Device on) {
      std::vector<I> result;
      for (std::size_t i = 0; i < ids.size(); i += pages ? page : 1)
        result.push_back(pages ? ids[i] / page : ids[i]);
      return at::tensor(result, at::TensorOptions().dtype(at::kLong).device(on));
    };
    for (int cycle = 0; cycle < 2; ++cycle, ++cycles) {
      auto owned = cache.hicache_allocator(CT::FULL).alloc(32);
      auto slot = cache.hicache_allocator(CT::MAMBA).alloc(1);
      check(owned && slot, "QSA attachment allocators exhausted");
      std::vector<I> key(33); std::iota(key.begin(), key.end(), 500 + cycle * 100);
      std::vector<at::Tensor> expected;
      for (auto p : payloads) {
        p.data.copy_(((at::arange(p.data.numel(), at::TensorOptions().dtype(at::kLong)) +
            cycle * 13 + expected.size() * 17) % 251).reshape(p.data.sizes()).to(p.data.options()));
        expected.push_back(p.data.index_select(p.axis,
            rows(p.state ? *slot : *owned, p.page_rows, p.data.device())).cpu());
      }
      // InsertParams borrows its spans: keep the values alive through insert.
      const auto values = narrow(owned);
      InsertParams put; put.key = std::span<const I>(key).first(32); put.value = values;
      put.mamba_value = slot->front();
      tree->insert(put);
      tree->writing_check(true);
      tree->evict(EvictParams{.num_tokens = 64, .mamba_num = 16});
      check(cache.available_kv() == 64, "QSA eviction leaked device slots");
      for (auto p : payloads) p.data.zero_();
      HybridCacheRequest req;
      check(cache.match(req, key, 32) == 0 && req.host_hit_length == 32, "QSA host prefix missing");
      const auto loaded = cache.init_load_back(req);
      check(loaded && *loaded == 32, "QSA host load failed");
      cache.admit(req);
      tree->layer_done_counter()->set_consumer(tree->ready_to_load_host_cache());
      // Consumers read through their pool accessors, as the model does.
      (void)kv->key_cache(0); (void)kv->qsa_compressed_key_cache(1);
      (void)state->gdn_temporal_state(1); (void)state->ple_convolution_state(0);
      if (draft) (void)draft_kv->qsa_compressed_key_cache(0);
      c10::cuda::getCurrentCUDAStream().synchronize();
      tree->loading_check(1);
      for (std::size_t i = 0; i < payloads.size(); ++i) {
        const auto& p = payloads[i];
        const auto ids = p.state ? std::vector<std::int32_t>{req.mamba} : req.kv;
        check(at::equal(p.data.index_select(p.axis, rows(ids, p.page_rows, p.data.device())).cpu(), expected[i]),
              "QSA KV/indexer/draft or recurrent/PLE state changed after eviction and host reload");
      }
      cache.release(req, key, false);
      check(cache.reset() && cache.available_kv() == 64 && cache.available_mamba() == 16,
            "QSA reset leaked slots or transfer receipts");
    }
    kv->register_layer_transfer_counter(nullptr, {});
    if (draft_kv) draft_kv->register_layer_transfer_counter(nullptr, {});
    state->register_layer_transfer_counter(nullptr, {});
  }
  std::cout << cycles << " production QSA/PLE spill/reload/reset cycles pass\n";
}

void storage_gpu(std::shared_ptr<PackageKernels> kernels);
// only: the --cuda-<name> production path to run alone ("" runs the MHA matrix).
void gpu(bool kernel, const std::string& only = {}) {
  c10::cuda::CUDAGuard guard(0);
  const at::Device device(at::kCUDA, 0);
  std::shared_ptr<PackageKernels> kernels;
  {
    const auto directory = std::filesystem::path(std::getenv("QVAC_GRID_TEST_MHA_KERNEL_PACKAGE"));
    auto package = std::make_shared<AotKernelPackage>(
        KernelManifest::from_file(directory / "manifest.json"), directory);
    package->preflight(package->manifest().architectures().front(), AotKernelPackage::device_target(device.index()), 1);
    kernels = std::make_shared<PackageKernels>(std::move(package), 0);
  }
  if (only == "mla") { production_mla_gpu(kernels); return; }
  if (only == "compressed") { compressed_gpu(kernels); return; }
  if (only == "storage") { storage_gpu(kernels); return; }
  if (only == "qsa") { production_qsa_gpu(kernels); return; }
  int cycles = 0;
  for (int kind : {0, 1, 2}) for (int page : {1, 4})
      for (const std::string policy : {"write_through", "write_through_selective", "write_back"}) {
    auto kv_owner = std::make_shared<PagedAttentionKvPool>(4, 64, page, 64 / page, 8, device, at::kFloat);
    auto window_owner = std::make_shared<PagedAttentionKvPool>(4, 64, page, 64 / page, 8, device, at::kFloat);
    auto state_owner = std::make_shared<MambaStatePool>(16, device);
    auto& kv = *kv_owner;
    auto& window = *window_owner;
    auto& recurrent = *state_owner;
    kv.register_mha_layer(2);
    window.register_mha_layer(2);
    recurrent.register_gdn_layer(4, 3, 1, 2, 4, at::kFloat, at::kFloat);
    auto state_info = recurrent.get_device_buffer_info();
    HybridPrefixCache cache(config(kind, page), {
      [&](int src, int dst) {
        state_info.temporal.select(1, dst).copy_(state_info.temporal.select(1, src));
        for (auto t : state_info.conv) t.select(1, dst).copy_(t.select(1, src));
      }, [&](int slot) {
        state_info.temporal.select(1, slot).zero_();
        for (auto t : state_info.conv) t.select(1, slot).zero_();
      }});
    HiCacheDevicePools pools;
    pools.kernels = kernels;
    pools.full = HiCacheMHADevicePool{kv_owner, {0}};
    if (kind == 1) pools.swa = HiCacheMHADevicePool{window_owner, {1}};
    if (kind == 2) pools.state = HiCacheMambaDevicePool{state_owner, {1}};
    HostMemoryBudgetScope budget(1LL << 30);
    HostStackParams params;
    params.page_size = page;
    params.construction.allocate = make_mmap_host_allocator();
    int sampled = 0, reduced = 0;
    params.construction.sample = [&](bool automatic) {
      check(automatic, "assembly sampled outside its automatic scope");
      ++sampled;
      return HostMemorySnapshot{kHiCacheHostMemoryReserveBytes + (1LL << 30), 0, 1};
    };
    HiCacheArguments memory;
    memory.enable_hierarchical_cache = true;
    memory.hicache_io_backend = kernel ? "kernel" : "direct";
    memory.hicache_write_policy = policy;
    // Explicit ratio disables automatic sizing; default ratio samples once.
    const bool automatic = policy != "write_back";
    if (!automatic) memory.hicache_ratio = 2;
    handle_hicache_ratio_default(memory, {});
    handle_hicache(memory, {});
    const auto outer_budget = HostMemoryBudgetScope::current();
    attach_hicache(cache, memory, params, pools,
        [&](double ratio) { ++reduced; return ratio * 0.75; });
    check(sampled == int(automatic) && reduced == int(automatic),
          "assembly violated explicit sizing or registration order");
    check(cache.tree()->layer_done_counter() != nullptr &&
          (kind != 2 || recurrent.layer_transfer_binding().counter() ==
                            cache.tree()->layer_done_counter()),
          "production pool consumers were not registered");
    check(HostMemoryBudgetScope::current() == outer_budget || !automatic,
          "automatic construction leaked its budget scope");
    check(*memory.hicache_ratio == (automatic ? 1.5 : 2.0), "world ratio was not retained");
    auto* tree = cache.tree();
    struct Payload { at::Tensor data; int axis; CT component; };
    std::vector<Payload> payloads{{kv.raw_key_cache(0), 0, CT::FULL}, {kv.raw_value_cache(0), 0, CT::FULL}};
    if (kind == 1) {
      payloads.push_back({window.raw_key_cache(0), 0, CT::SWA});
      payloads.push_back({window.raw_value_cache(0), 0, CT::SWA});
    }
    if (kind == 2) {
      payloads.push_back({state_info.temporal, 1, CT::MAMBA});
      for (auto t : state_info.conv) payloads.push_back({t, 1, CT::MAMBA});
    }
    std::vector<I> key(33); std::iota(key.begin(), key.end(), 100);
    for (int cycle = 0; cycle < 8; ++cycle, ++cycles) {
      InsertParams put;
      put.key = std::span<const I>(key).first(32);
      const auto values = narrow(cache.hicache_allocator(CT::FULL).alloc(32));
      put.value = values;
      std::vector<std::int32_t> side;
      if (kind == 1) {
        auto s = cache.hicache_allocator(CT::SWA).alloc(32); side = narrow(s);
        cache.swa_allocator()->set_full_to_swa_mapping(std::vector<I>(put.value.begin(), put.value.end()), *s);
      }
      if (kind == 2) { side = narrow(cache.hicache_allocator(CT::MAMBA).alloc(1)); put.mamba_value = side[0]; }
      std::vector<at::Tensor> expected;
      for (auto p : payloads) {
        p.data.copy_((at::arange(p.data.numel(), p.data.options()) + cycle * 1000).reshape(p.data.sizes()));
        auto rows = p.component == CT::FULL ? values : side;
        if (p.component == CT::SWA) rows.erase(rows.begin(), rows.end() - 16);
        expected.push_back(p.data.index_select(p.axis, index(rows, device)).cpu());
      }
      tree->insert(put);
      // Selective writes count insertion hits, not prefix matches.
      if (policy == "write_through_selective") {
        // This hit borrows the already cached KV, just like a matched
        // request. Without prev_prefix_len, insert owns and frees these
        // indices as a redundant fresh prefix.
        auto hit = put;
        hit.prev_prefix_len = 32;
        tree->insert(hit);
      }
      check(cache.available_kv() == 32, "insertion released borrowed prefix slots");
      tree->writing_check(true);
      tree->evict(EvictParams{.num_tokens = 64, .swa_num_tokens = 64, .mamba_num = 16});
      if (cache.available_kv() != 64)
        throw std::runtime_error("GPU eviction did not release the live KV ledger: kind=" +
            std::to_string(kind) + " page=" + std::to_string(page) + " policy=" + policy +
            " cycle=" + std::to_string(cycle) + " free=" + std::to_string(cache.available_kv()) +
            " evictable=" + std::to_string(cache.evictable_kv()));
      for (auto p : payloads) p.data.fill_(-1);
      HybridCacheRequest req;
      check(cache.match(req, key, 32) == 0 && req.host_hit_length == 32, "host prefix was lost at eviction");
      auto loaded = cache.init_load_back(req);
      check(loaded && *loaded == 32, "production allocator load-back failed");
      cache.admit(req);
      auto consumer = tree->ready_to_load_host_cache();
      tree->layer_done_counter()->set_consumer(consumer);
      (void)kv.key_cache(0);
      if (kind == 1) (void)window.key_cache(0);
      if (kind == 2) (void)recurrent.gdn_temporal_state(0);
      c10::cuda::getCurrentCUDAStream().synchronize();
      // Per-layer readiness permits consumption before the controller's
      // separate completion event. Drain the one submitted acknowledgement
      // before asserting that eviction can release every source/destination.
      tree->loading_check(1);
      for (std::size_t i = 0; i < payloads.size(); ++i) {
        const auto& p = payloads[i];
        std::vector<std::int32_t> rows = req.kv;
        if (p.component == CT::SWA) {
          auto mapped = cache.swa_allocator()->translate_loc_from_full_to_swa(std::vector<I>(rows.end() - 16, rows.end()));
          rows.assign(mapped.begin(), mapped.end());
        } else if (p.component == CT::MAMBA) rows = {req.mamba};
        check(at::equal(p.data.index_select(p.axis, index(rows, device)).cpu(), expected[i]), "live allocator reload changed KV or recurrent payload");
      }
      (void)cache.prepare_extend({{&req, 32, 1}});
      cache.release(req, key, false);
      tree->evict(EvictParams{.num_tokens = 64, .swa_num_tokens = 64, .mamba_num = 16});
      tree->evict_host(128);
      if (cache.available_kv() != 64 || (kind == 1 && cache.available_swa() != 64) ||
          (kind == 2 && cache.available_mamba() != 16))
        throw std::runtime_error("cancel/evict/reuse leaked device slots: kind=" + std::to_string(kind) +
            " page=" + std::to_string(page) + " policy=" + policy + " cycle=" + std::to_string(cycle) +
            " free=" + std::to_string(cache.available_kv()) + "," + std::to_string(cache.available_swa()) +
            "," + std::to_string(cache.available_mamba()));
      check(cache.reset(), "completed DMA left pending receipts");
    }
    kv.register_layer_transfer_counter(nullptr, {});
    window.register_layer_transfer_counter(nullptr, {});
    recurrent.register_layer_transfer_counter(nullptr, {});
  }
  std::cout << cycles << " live request allocator CUDA spill/load/cancel/reuse cycles pass\n";
  if (!kernel) mla_gpu(kernels);
}
// --cuda-storage: --hicache-storage-backend file through the serving entry
// point: extra-config parsing, the --file-storage-path default, storage config
// names and write-through L3 pages for FULL, FULL+SWA and FULL+MAMBA.
// Unsupported options and topologies reject by name.
struct StorageFixture {
  std::shared_ptr<PagedAttentionKvPool> kv, window, draft;
  std::shared_ptr<MambaStatePool> state;
  MambaStateBufferInfo info;
  std::unique_ptr<HybridPrefixCache> cache;
  StorageFixture(int kind, int page, at::Device device) {
    kv = std::make_shared<PagedAttentionKvPool>(4, 64, page, 64 / page, 8, device, at::kFloat);
    window = std::make_shared<PagedAttentionKvPool>(4, 64, page, 64 / page, 8, device, at::kFloat);
    state = std::make_shared<MambaStatePool>(16, device);
    kv->register_mha_layer(2);
    window->register_mha_layer(2);
    state->register_gdn_layer(4, 3, 1, 2, 4, at::kFloat, at::kFloat);
    info = state->get_device_buffer_info();
    cache = std::make_unique<HybridPrefixCache>(config(kind, page), HybridStateOps{
      [this](int src, int dst) {
        info.temporal.select(1, dst).copy_(info.temporal.select(1, src));
        for (auto t : info.conv) t.select(1, dst).copy_(t.select(1, src));
      }, [this](int slot) {
        info.temporal.select(1, slot).zero_();
        for (auto t : info.conv) t.select(1, slot).zero_();
      }});
  }
  ~StorageFixture() {
    cache.reset();
    kv->register_layer_transfer_counter(nullptr, {});
    window->register_layer_transfer_counter(nullptr, {});
    state->register_layer_transfer_counter(nullptr, {});
    if (draft) draft->register_layer_transfer_counter(nullptr, {});
  }
  void attach(int kind, std::shared_ptr<PackageKernels> kernels, HiCacheArguments memory,
              const HiCacheStorageContext& storage, bool sidecar_draft = false) {
    HiCacheDevicePools pools;
    pools.kernels = std::move(kernels);
    pools.full = HiCacheMHADevicePool{kv, {0}};
    if (sidecar_draft) pools.full_draft = draft;
    else if (draft) std::get<HiCacheMHADevicePool>(pools.full).packed_drafts = {draft};
    if (kind == 1) pools.swa = HiCacheMHADevicePool{window, {1}};
    if (kind == 2) pools.state = HiCacheMambaDevicePool{state, {1}};
    HostMemoryBudgetScope budget(1LL << 30);
    HostStackParams params;
    params.construction.allocate = make_mmap_host_allocator();
    memory.enable_hierarchical_cache = true;
    memory.hicache_io_backend = "direct";
    memory.hicache_ratio = 2;
    handle_hicache_ratio_default(memory, {});
    handle_hicache(memory, {});
    attach_hicache(*cache, memory, params, pools, {}, storage);
  }
};

void storage_gpu(std::shared_ptr<PackageKernels> kernels) {
  namespace fs = std::filesystem;
  // The path environment variable would win over both directories below.
  ::unsetenv("SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR");
  const at::Device device(at::kCUDA, 0);
  const auto root = fs::temp_directory_path() / ("qvac-grid-hicache-l3-" + std::to_string(::getpid()));
  fs::remove_all(root);
  const std::string suffix = "_fixture-model-dtype_float32_0_1.bin";
  int cases = 0;
  for (int kind : {0, 1, 2}) for (int page : {1, 4}) for (bool extra_dir : {false, true})
  for (int draft_mode : {0, 1, 2}) {
    if (draft_mode && (kind != 2 || !extra_dir)) continue;
    const bool sidecar = draft_mode == 2;
    const auto tag = std::to_string(kind) + "-" + std::to_string(page) + "-" +
        std::to_string(extra_dir) + "-" + std::to_string(draft_mode);
    const auto flag_dir = root / ("flag-" + tag), extra = root / ("extra-" + tag);
    HiCacheArguments memory;
    memory.hicache_storage_backend = "file";
    memory.hicache_storage_prefetch_policy = "wait_complete";
    // The extra config's own directory wins over --file-storage-path.
    if (extra_dir)
      memory.hicache_storage_backend_extra_config =
          "{\"file_storage_path\": \"" + extra.string() + "\", \"prefetch_threshold\": 4}";
    HiCacheStorageContext storage;
    storage.served_model_name = "fixture/model";
    storage.file_storage_path = flag_dir.string();
    StorageFixture f(kind, page, device);
    if (draft_mode) {
      const auto heads = sidecar ? 3 : 2;
      f.draft = std::make_shared<PagedAttentionKvPool>(4, 64, page, 64 / page, 8, device, at::kFloat);
      f.draft->register_mha_layer(heads);
      if (sidecar) f.draft->register_mha_layer(heads);
    }
    f.attach(kind, kernels, memory, storage, sidecar);
    auto* tree = f.cache->tree();
    auto* controller = tree->cache_controller()->storage();
    check(tree->enable_storage() && controller->enable_storage() &&
          controller->storage_config().model_name == "fixture/model-dtype_float32" &&
          controller->prefetch_threshold() == std::max<I>(extra_dir ? 4 : 256, page),
          "storage backend did not attach with T's config");
    std::vector<I> key(32);
    std::iota(key.begin(), key.end(), 700 + 100 * kind + 10 * page);
    InsertParams put;
    put.key = key;
    const auto values = narrow(f.cache->hicache_allocator(CT::FULL).alloc(32));
    put.value = values;
    std::vector<at::Tensor> draft_payloads, expected_draft;
    if (f.draft) {
      for (std::size_t i = 0; i < f.draft->layer_count(); ++i) {
        draft_payloads.push_back(f.draft->raw_key_cache(i));
        draft_payloads.push_back(f.draft->raw_value_cache(i));
      }
      for (std::size_t i = 0; i < draft_payloads.size(); ++i) {
        auto payload = draft_payloads[i];
        payload.copy_((at::arange(payload.numel(), payload.options()) + i * 10000)
                          .reshape(payload.sizes()));
        expected_draft.push_back(payload.index_select(0, index(values, device)).cpu());
      }
    }
    if (kind == 2) put.mamba_value = narrow(f.cache->hicache_allocator(CT::MAMBA).alloc(1))[0];
    if (kind == 1) {
      auto window = f.cache->hicache_allocator(CT::SWA).alloc(32);
      f.cache->swa_allocator()->set_full_to_swa_mapping(std::vector<I>(values.begin(), values.end()), *window);
    }
    tree->insert(put);
    tree->writing_check(true);
    for (int i = 0; i < 2000 && tree->ongoing_backup_count() > 0; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      tree->check_hicache_events();
    }
    check(tree->ongoing_backup_count() == 0, "storage backup acknowledgements did not arrive");
    check(!extra_dir || !fs::exists(flag_dir), "--file-storage-path overrode the extra config");
    int kv_files = 0, state_files = 0, window_files = 0, draft_files = 0;
    for (const auto& entry : fs::directory_iterator(extra_dir ? extra : flag_dir)) {
      const auto name = entry.path().filename().string();
      if (name.ends_with(".mamba" + suffix)) ++state_files;
      else if (name.ends_with(".swa" + suffix)) ++window_files;
      else if (name.ends_with(".draft" + suffix)) {
        ++draft_files;
        check(entry.file_size() == 2 * 2 * 3 * 8 * sizeof(float) * page,
              "file sidecar did not carry both draft layers");
      }
      else if (name.ends_with(suffix) && name.size() == 64 + suffix.size()) ++kv_files;
      else throw std::runtime_error("unexpected L3 object " + name);
    }
    // BACKUP_STORAGE keys the node's whole SWA host value by its page hashes.
    check(kv_files == 32 / page && state_files == (kind == 2 ? 1 : 0) &&
              window_files == (kind == 1 ? 32 / page : 0) &&
              draft_files == (sidecar ? 32 / page : 0),
          "write-through did not store every page once");
    if (draft_mode) {
      tree->evict(EvictParams{.num_tokens = 64, .mamba_num = 16});
      check(tree->evict_host(32) == 32, "speculative prefix did not leave the host tier");
      for (auto payload : draft_payloads) payload.fill_(-1);
      const CacheRequestHandle request{"draft-reload", 0};
      tree->prefetch_from_storage(request, tree->root_id(), key, {}, {}, 0, {});
      for (int i = 0; i < 2000 && tree->has_ongoing_prefetch(request); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        tree->check_hicache_events();
        tree->check_prefetch_progress(request);
      }
      check(tree->pop_prefetch_loaded_span(request).first == 32,
            "draft prefetch did not restore the full prefix");
      HybridCacheRequest req;
      check(f.cache->match(req, key, 32) == 0 && req.host_hit_length == 32,
            "storage prefix did not become a host hit");
      check(f.cache->init_load_back(req) == 32, "storage prefix did not reload to device");
      f.cache->admit(req);
      tree->layer_done_counter()->set_consumer(tree->ready_to_load_host_cache());
      for (std::size_t i = 0; i < draft_payloads.size(); ++i) {
        const auto& payload = i % 2 ? f.draft->value_cache(i / 2) : f.draft->key_cache(i / 2);
        check(at::equal(payload.index_select(0, index(req.kv, device)).cpu(), expected_draft[i]),
              "storage round trip changed speculative KV");
      }
      tree->loading_check(1);
      f.cache->release(req, key, false);
    }
    ++cases;
  }
  // Static MLA stack: a packed NEXTN draft's MLA row and index page ride
  // inside each L3 page under unchanged keys.
  std::map<bool, std::pair<I, I>> mla_l3;  // packed -> (files, bytes)
  I draft_page_bytes = 0;
  for (bool packed : {false, true}) {
    const auto descriptor = mla_descriptor(1, false);
    auto pool = std::make_shared<DSATokenToKVPool>(descriptor, device);
    auto draft_descriptor = descriptor;
    draft_descriptor.layer_ids = {0}; draft_descriptor.skip_topk_layers = {false};
    auto draft = std::make_shared<DSATokenToKVPool>(draft_descriptor, device);
    auto cfg = config(0, descriptor.page_size); cfg.kv_slots = descriptor.size;
    HybridPrefixCache cache(cfg, {});
    HiCacheDevicePools pools;
    pools.kernels = kernels;
    pools.full = HiCacheMLADevicePool{pool, {2, 0, 1},
        packed ? std::vector{draft} : std::vector<std::shared_ptr<DSATokenToKVPool>>{}};
    HiCacheArguments memory;
    memory.enable_hierarchical_cache = true;
    memory.hicache_io_backend = "direct";
    memory.hicache_ratio = 2;
    memory.hicache_storage_backend = "file";
    handle_hicache_ratio_default(memory, {}); handle_hicache(memory, {});
    const auto dir = root / ("mla-" + std::to_string(packed));
    HiCacheStorageContext storage;
    storage.served_model_name = "fixture/model";
    storage.file_storage_path = dir.string();
    HostMemoryBudgetScope budget(1LL << 30);
    HostStackParams params;
    params.construction.allocate = make_mmap_host_allocator();
    attach_hicache(cache, memory, params, pools, {}, storage);
    auto* tree = cache.tree();
    std::vector<I> key(2 * descriptor.page_size);
    std::iota(key.begin(), key.end(), 5000);
    InsertParams put; put.key = key;
    const auto values = narrow(cache.hicache_allocator(CT::FULL).alloc(key.size()));
    put.value = values;
    tree->insert(put);
    tree->writing_check(true);
    for (int i = 0; i < 2000 && tree->ongoing_backup_count() > 0; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      tree->check_hicache_events();
    }
    check(tree->ongoing_backup_count() == 0, "MLA storage backup acknowledgements did not arrive");
    I files = 0, bytes = 0;
    for (const auto& entry : fs::directory_iterator(dir)) { ++files; bytes += entry.file_size(); }
    mla_l3[packed] = {files, bytes};
    const auto& row = draft->raw_key_buffer(0);
    draft_page_bytes = row.nbytes() / row.size(0) * descriptor.page_size +
                       descriptor.index_page_bytes();
    pool->register_layer_transfer_counter(nullptr, {});
  }
  check(mla_l3[true].first == mla_l3[false].first && mla_l3[false].first > 0 &&
        mla_l3[true].second - mla_l3[false].second == 2 * draft_page_bytes,
        "L3 MLA/index pages do not carry the packed draft layer");
  ++cases;
  // Unsupported stacks and topologies reject by name.
  const auto rejects = [&](int kind, auto mutate, const std::string& expected) {
    HiCacheArguments memory;
    memory.hicache_storage_backend = "file";
    HiCacheStorageContext storage;
    storage.file_storage_path = (root / "rejected").string();
    mutate(memory, storage);
    StorageFixture f(kind, 4, device);
    try {
      f.attach(kind, kernels, memory, storage);
    } catch (const std::exception& error) {
      if (std::string(error.what()).find(expected) != std::string::npos) return;
      throw std::runtime_error("storage rejection changed: " + std::string(error.what()));
    }
    throw std::runtime_error("storage attach accepted an unported case: " + expected);
  };
  rejects(0, [](auto& m, auto&) { m.hicache_storage_key_scheme = "unified"; },
          "unified storage key scheme is not implemented");
  rejects(0, [](auto&, auto& s) { s.tp_size = 2; }, "TP > 1 without one rank process per GPU");
  rejects(0, [](auto& m, auto& s) {
    s.tp_size = 2;
    s.make_sync_group = [] { return StorageAllReduceMin([](std::span<I>) {}); };
    m.hicache_storage_backend_extra_config = "{\"tp_lcm_size\": 3}";
  }, "tp_lcm_size must be divisible by tp_size.");
  rejects(0, [](auto& m, auto&) { m.hicache_storage_backend = "fast_file"; }, "fast_file");
  fs::remove_all(root);
  std::cout << cases << " file-backend attach/write-through cases and 4 rejections pass\n";
}

int main(int argc, char** argv) {
  try {
    at::set_num_threads(1);
    if (argc == 1) { cpu(); return 0; }
    int count = 0;
    const char* library = std::getenv("QVAC_GRID_TEST_HICACHE_C10_LIBRARY");
    const bool kernel = std::string(argv[1]) == "--cuda-kernel";
    const char* package = std::getenv("QVAC_GRID_TEST_MHA_KERNEL_PACKAGE");
    if (!package || !std::filesystem::is_regular_file(
                                  std::filesystem::path(package) / "manifest.json")) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: HiCache transfer kernel package required\n";
      return 77;
    }
    if ((kernel && (!library || !std::filesystem::is_regular_file(library))) ||
        cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: CUDA and T C10 transfer library required\n";
      return 77;
    }
    // Direct serving must load its own manifest dependency. Preloading the
    // library here hid the missing production attachment path.
    if (kernel && !dlopen(library, RTLD_NOW | RTLD_GLOBAL)) throw std::runtime_error(dlerror());
    const std::string mode = argv[1];
    gpu(kernel, mode == "--cuda" || mode == "--cuda-kernel" ? std::string() : mode.substr(7));
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
