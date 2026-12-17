// Static typed host pool stacks.
#include "qvac_grid/mem_cache/hybrid_pool_stack.h"

#include <algorithm>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>

namespace qvac_grid {
namespace {
using CT = unified_cache::ComponentType;

int layer_bound(const HostLayerMapping& a, const HostLayerMapping& b = {}) {
  if (a.empty() && b.empty()) throw std::invalid_argument("HiCache stack has no transfer layers");
  const int last = std::max(a.empty() ? -1 : a.rbegin()->first,
                            b.empty() ? -1 : b.rbegin()->first);
  if (last == std::numeric_limits<int>::max()) throw std::overflow_error("HiCache layer bound overflow");
  return last + 1;
}

void validate_mapping(const HostLayerMapping& mapping, int layers, int bound) {
  for (auto [transfer, device] : mapping) {
    if (transfer < 0 || transfer >= bound)
      throw std::invalid_argument("HiCache transfer layer outside stage-local range");
    if (device < 0 || device >= layers)
      throw std::invalid_argument("HiCache device layer outside pool range");
  }
}

void validate(const MHAHostStackPool& pool, int bound, c10::DeviceIndex device) {
  if (!pool.make_transfer) throw std::invalid_argument("HiCache MHA transfer binding is missing");
  const auto& info = pool.buffers;
  if (info.target_layer_num < 1 || info.k_buffers.size() != std::size_t(info.target_layer_num) ||
      info.v_buffers.size() != info.k_buffers.size())
    throw std::invalid_argument("HiCache target KV layer count mismatch");
  validate_mapping(pool.layer_mapping, info.target_layer_num, bound);
  const auto& first = info.k_buffers.front();
  auto tensors = [&](const MHATransferBufferInfo& buffers) {
    for (const auto* group : {&buffers.k_buffers, &buffers.v_buffers})
      for (const auto& t : *group)
        if (!t.defined() || !t.is_cuda() || t.get_device() != device || t.dim() != 3 ||
            t.sizes().slice(1) != first.sizes().slice(1) || t.scalar_type() != first.scalar_type())
          throw std::invalid_argument("HiCache packed MHA geometry/device mismatch");
  };
  if (!first.defined() || first.dim() != 3)
    throw std::invalid_argument("HiCache MHA tensor must have three dimensions");
  tensors(info);
  for (const auto& draft : pool.packed_drafts) {
    if (draft.target_layer_num != 1 || draft.k_buffers.size() != 1 || draft.v_buffers.size() != 1)
      throw std::invalid_argument("packed draft requires exactly one KV layer per draft pool");
    tensors(draft);
  }
}

int validate_layer_pool(const LayerTransferBufferInfo& info,
    const HostLayerMapping& mapping, std::int64_t layers, std::int64_t width,
    at::ScalarType dtype, const HostStackParams& params, int bound) {
  if (info.target_layer_num < 1 || info.buffers.empty() ||
      info.buffers.size() != std::size_t(layers) ||
      info.layer_mapping.size() != info.buffers.size() || width <= 0)
    throw std::invalid_argument("HiCache single-payload stack layer geometry mismatch");
  if (info.dcp_size < 1 || info.dcp_rank < 0 || info.dcp_rank >= info.dcp_size ||
      params.page_size <= 0 || params.page_size % info.dcp_size)
    throw std::invalid_argument("HiCache single-payload stack DCP geometry mismatch");
  std::set<int> slots, draft_layers;
  for (const auto& [layer, slot] : info.layer_mapping) {
    if (layer < 0 || slot < 0 || slot >= layers || !slots.insert(slot).second)
      throw std::invalid_argument("HiCache single-payload physical layer mapping mismatch");
    if (layer >= info.target_layer_num) draft_layers.insert(layer);
  }
  if (draft_layers.size() > static_cast<std::size_t>(
          std::numeric_limits<int>::max() - info.target_layer_num))
    throw std::invalid_argument("HiCache packed layer range overflow");
  for (int i = 0; i < static_cast<int>(draft_layers.size()); ++i)
    if (!draft_layers.contains(info.target_layer_num + i))
      throw std::invalid_argument("HiCache packed draft layers must follow target layers");
  validate_mapping(mapping, info.target_layer_num, bound);
  for (const auto& [transfer, layer] : mapping)
    if (!info.layer_mapping.contains(layer))
      throw std::invalid_argument("HiCache layer route has no physical payload");
  for (const auto& t : info.buffers)
    if (!t.defined() || !t.is_cuda() || t.get_device() != params.device ||
        t.dim() < 2 || t.size(0) < 1 || t.numel() / t.size(0) != width ||
        t.scalar_type() != dtype || !t[0].is_contiguous())
      throw std::invalid_argument("HiCache single-payload stack tensor geometry/device mismatch");
  return draft_layers.size();
}

PoolEntry build_pool_entry(std::string name, std::shared_ptr<HostKVCache> host,
    std::shared_ptr<const L2PoolBinding> transfer, const HostStackDeviceAllocator& allocator,
    HostLayerMapping mapping, int bound, int drafts, std::int64_t bytes, bool anchor) {
  auto device = std::make_shared<HiCacheDevicePool>();
  device->transfer = std::move(transfer);
  device->alloc = allocator.alloc; device->free = allocator.free;
  device->evict = allocator.evict; device->device_translate = allocator.translate;
  device->size_per_token = bytes;
  device->layer_mapper = [mapping = std::move(mapping), bound](int layer) -> std::optional<int> {
    if (layer < 0 || layer >= bound) return {};
    auto it = mapping.find(layer);
    return it == mapping.end() ? std::nullopt : std::optional<int>(it->second);
  };
  // Typed transfer bindings own packed target+draft views; the physical layer
  // selects the draft's view.
  device->packed_draft_pools.assign(drafts, device->transfer);
  return {std::move(name), std::move(host), anchor, allocator.evict_host, std::move(device)};
}

PoolEntry mha_entry(const HostStackParams& params, const MHAHostStackPool& pool,
                    std::string name, int bound, double size, bool anchor,
                    std::optional<std::int64_t> host_capacity = {}) {
  auto info = pool.buffers;
  for (const auto& draft : pool.packed_drafts) {
    info.k_buffers.insert(info.k_buffers.end(), draft.k_buffers.begin(), draft.k_buffers.end());
    info.v_buffers.insert(info.v_buffers.end(), draft.v_buffers.begin(), draft.v_buffers.end());
  }
  auto construction = params.construction;
  construction.sizing.device_capacity = pool.device_capacity;
  construction.sizing.host_size_gb = size;
  const auto& first = info.k_buffers.front();
  auto host = build_mha_host_pool(construction, params.page_size,
      {static_cast<std::int64_t>(info.k_buffers.size()), first.size(1), first.size(2), first.scalar_type()},
      params.layout, host_capacity);
  auto transfer = pool.make_transfer(host, std::move(info));
  const int drafts = pool.packed_drafts.size();
  auto mapping = with_packed_draft_layer_mapping(pool.layer_mapping, bound,
                                                pool.buffers.target_layer_num, drafts);
  return build_pool_entry(std::move(name), host, std::move(transfer), pool.allocator,
      std::move(mapping), bound + drafts, drafts, host->get_size_per_token(), anchor);
}

StackBuildResult finish(const HostStackParams& params, std::vector<PoolEntry> entries,
                        std::vector<CT> components, int bound, bool state,
                        std::vector<SidecarPoolSpec> sidecars = {}) {
  StackBuildResult result;
  result.host_pool_group = std::make_shared<HostPoolGroup>(std::move(entries));
  for (const auto component : components)
    result.component_host_pools.emplace(component, result.host_pool_group->get_entry(
        component == CT::FULL ? "kv" : unified_cache::to_string(component)).host_pool);
  result.sidecars = std::move(sidecars);
  result.loads_state_layer_wise = state;
  result.transfer_layer_id_max = bound;
  result.cache_controller = std::make_unique<HybridCacheController>(
      result.host_pool_group, bound, params.io_backend, params.device,
      params.make_storage_sync_group);
  return result;
}

std::vector<double> shares(const HostStackParams& params, std::int64_t a, std::int64_t b) {
  if (params.construction.sizing.host_size_gb <= 0) return {0, 0};
  const std::int64_t bytes[] = {a, b};
  return split_hicache_size(params.construction.sizing.host_size_gb, bytes);
}
}  // namespace

HostLayerMapping with_packed_draft_layer_mapping(HostLayerMapping mapping,
    int start, int target, int drafts) {
  if (drafts < 0 || start < 0 || target < 0 ||
      drafts > std::numeric_limits<int>::max() - std::max(start, target))
    throw std::invalid_argument("HiCache packed layer range overflow");
  for (int i = 0; i < drafts; ++i) mapping[start + i] = target + i;
  return mapping;
}


namespace {
// Root and derived index entries are shared by the FULL and FULL+MAMBA
// strategies, with one controller created by the caller. Resolve every factory
// and layer route before allocating any host mapping.
void validate_sidecars(const std::vector<IndexHostStackPool>& sidecars,
    const HostLayerMapping& root_mapping, int root_layers, int drafts,
    const HostStackParams& params, int bound) {
  std::set<std::string> names{"kv"};
  for (const auto& side : sidecars) {
    if (side.name.empty() || !names.insert(side.name).second ||
        !(side.key_rows ? bool(side.make_paged_transfer) : bool(side.make_transfer)))
      throw std::invalid_argument("HiCache index entry name or transfer binding is invalid");
    const int side_drafts = validate_layer_pool(side.buffers, side.layer_mapping,
        side.geometry.layers, side.geometry.page_stride_bytes, at::kByte, params, bound);
    if (side.buffers.target_layer_num != root_layers || side_drafts != drafts)
      throw std::invalid_argument("HiCache index target/draft layers differ from root");
    for (const auto& [transfer, layer] : side.layer_mapping) {
      const auto it = root_mapping.find(transfer);
      if (it == root_mapping.end() || it->second != layer)
        throw std::invalid_argument("HiCache index layer route is outside root layers");
    }
    if (side.key_rows) {
      // Compressed key rows on full-KV pages with every device layer (device
      // layer == host layer).
      if (side.key_page_bytes <= 0 || side.key_page_bytes != side.geometry.page_stride_bytes ||
          side.buffers.dcp_size != 1 || side.buffers.layer_sharded)
        throw std::invalid_argument(side.name + ": QSA indexer host requires compressed keys "
                                    "on full-KV pages with every device layer");
      for (const auto& [layer, slot] : side.buffers.layer_mapping)
        if (layer != slot)
          throw std::invalid_argument(side.name + ": QSA indexer host requires compressed keys "
                                      "on full-KV pages with every device layer");
    }
  }
}

void append_sidecar_entries(std::vector<PoolEntry>& entries,
    std::vector<SidecarPoolSpec>& specs, const std::vector<IndexHostStackPool>& sidecars,
    const HostPoolConstruction& construction, const HostStackParams& params,
    std::int64_t pages, std::int64_t physical_page, int bound, int drafts,
    const HostStackDeviceAllocator& root_allocator) {
  for (const auto& side : sidecars) {
    auto side_mapping = with_packed_draft_layer_mapping(side.layer_mapping, bound,
        side.buffers.target_layer_num, drafts);
    // Index slots are resolved from KV by PoolTransfer.indices_from_pool;
    // no independent alloc/free/evict ledger is attached to this entry.
    HostStackDeviceAllocator inherited;
    inherited.translate = root_allocator.translate;
    if (side.key_rows) {
      auto index = build_paged_index_host_pool(construction, pages, params.page_size,
          {side.geometry.layers, side.key_page_bytes}, params.layout);
      // Size per token: every layer's page row per token.
      entries.push_back(build_pool_entry(side.name, index,
          side.make_paged_transfer(index, side.buffers), inherited, std::move(side_mapping),
          bound + drafts, drafts,
          side.geometry.layers * side.key_page_bytes / params.page_size, false));
    } else {
      auto index = build_index_host_pool(construction, pages, physical_page,
          side.geometry, params.layout, side.buffers.dcp_size);
      entries.push_back(build_pool_entry(side.name, index,
          side.make_transfer(index, side.buffers), inherited, std::move(side_mapping),
          bound + drafts, drafts, index->get_size_per_token(), false));
    }
    specs.push_back({side.name, "kv"});
  }
}

std::vector<PoolEntry> mla_entries(const HostStackParams& params,
    const MLAHostStackPool& pool, int bound, double size,
    std::vector<SidecarPoolSpec>& sidecars) {
  if (!pool.make_transfer) throw std::invalid_argument("HiCache MLA transfer binding is missing");
  const int drafts = validate_layer_pool(pool.buffers, pool.layer_mapping,
      pool.geometry.layers, pool.geometry.kv_cache_dim, pool.geometry.dtype, params, bound);
  validate_sidecars(pool.sidecars, pool.layer_mapping, pool.buffers.target_layer_num,
                    drafts, params, bound);
  auto construction = params.construction;
  construction.sizing.device_capacity = pool.device_capacity;
  construction.sizing.host_size_gb = size;
  auto host = build_mla_host_pool(construction, params.page_size, pool.geometry,
      params.layout, {}, pool.buffers.dcp_size);
  auto mapping = with_packed_draft_layer_mapping(pool.layer_mapping, bound, pool.buffers.target_layer_num, drafts);
  std::vector<PoolEntry> entries;
  entries.push_back(build_pool_entry("kv", host, pool.make_transfer(host, pool.buffers),
      pool.allocator, std::move(mapping), bound + drafts, drafts,
      host->get_size_per_token(), true));
  append_sidecar_entries(entries, sidecars, pool.sidecars, construction, params,
      host->logical_size() / params.page_size, params.page_size / pool.buffers.dcp_size,
      bound, drafts, pool.allocator);
  return entries;
}

std::vector<PoolEntry> mha_entries(const HostStackParams& params,
    const MHAHostStackPool& pool, int bound, double size,
    std::vector<SidecarPoolSpec>& sidecars) {
  validate(pool, bound, params.device);
  const int drafts = pool.packed_drafts.size();
  validate_sidecars(pool.sidecars, pool.layer_mapping, pool.buffers.target_layer_num,
                    drafts, params, bound);
  std::vector<PoolEntry> entries{mha_entry(params, pool, "kv", bound, size, true)};
  auto construction = params.construction;
  construction.sizing.device_capacity = pool.device_capacity;
  const auto& host = *entries.front().host_pool;
  append_sidecar_entries(entries, sidecars, pool.sidecars, construction, params,
      host.logical_size() / params.page_size, params.page_size, bound, drafts, pool.allocator);
  return entries;
}

// Compressed key rows share the KV host budget.
std::int64_t key_row_bytes(const std::vector<IndexHostStackPool>& sidecars) {
  std::int64_t bytes = 0;
  for (const auto& side : sidecars)
    if (side.key_rows)
      for (const auto& buffer : side.buffers.buffers) bytes += buffer.nbytes();
  return bytes;
}
}  // namespace

void append_full_draft_sidecar(const HostStackParams& params, StackBuildResult& stack,
    const MHAHostStackPool& draft) {
  // The sidecar has no separate allocation ledger. Its pages are addressed
  // using the anchor's host and device IDs.
  const auto& anchor = *stack.host_pool_group->get_entry().host_pool;
  const int layers = draft.buffers.target_layer_num;
  if (layers > stack.transfer_layer_id_max)
    throw std::invalid_argument("Draft HiCache layers exceed the target transfer stages");
  validate(draft, layers, params.device);
  stack.host_pool_group->add_entry(
      mha_entry(params, draft, "draft", layers, 0, false, anchor.logical_size()));
  stack.sidecars.push_back({"draft", "kv"});
}

StackBuildResult build_kv_stack(const HostStackParams& params, const MHAHostStackPool& pool) {
  const int bound = pool.buffers.target_layer_num;
  std::vector<SidecarPoolSpec> sidecars;
  auto entries = mha_entries(params, pool, bound,
      params.construction.sizing.host_size_gb, sidecars);
  return finish(params, std::move(entries), {CT::FULL}, bound, false, std::move(sidecars));
}

StackBuildResult build_kv_stack(const HostStackParams& params, const MLAHostStackPool& pool) {
  const int bound = pool.buffers.target_layer_num;
  std::vector<SidecarPoolSpec> sidecars;
  auto entries = mla_entries(params, pool, bound,
      params.construction.sizing.host_size_gb, sidecars);
  return finish(params, std::move(entries), {CT::FULL}, bound, false, std::move(sidecars));
}

StackBuildResult build_hybrid_swa_stack(const HostStackParams& params,
    const MHAHostStackPool& full, const MHAHostStackPool& swa) {
  const int bound = layer_bound(full.layer_mapping, swa.layer_mapping);
  validate(full, bound, params.device); validate(swa, bound, params.device);
  if (!full.sidecars.empty() || !swa.sidecars.empty())
    throw std::invalid_argument("HiCache FULL+SWA stack has no index sidecar entries");
  const auto size = shares(params, full.host_capacity_bytes, swa.host_capacity_bytes);
  auto anchor = mha_entry(params, full, "kv", bound, size[0], true);
  auto window = mha_entry(params, swa, "swa", bound, size[1], false);
  return finish(params, {std::move(anchor), std::move(window)}, {CT::FULL, CT::SWA}, bound, false);
}

StackBuildResult build_hybrid_mamba_stack(const HostStackParams& params,
    const FullHostStackPool& root, const MambaHostStackPool& state) {
  if (!state.make_transfer) throw std::invalid_argument("HiCache Mamba transfer binding is missing");
  state.buffers.validate();
  if (state.layer_ids.size() != std::size_t(state.buffers.temporal.size(0)))
    throw std::invalid_argument("HiCache recurrent layer IDs do not describe physical state");
  HostLayerMapping mapping;
  for (std::size_t i = 0; i < state.layer_ids.size(); ++i) {
    const auto id = std::int64_t(state.layer_ids[i]) - state.start_layer;
    if (id < 0 || id >= std::numeric_limits<int>::max())
      throw std::invalid_argument("HiCache recurrent layer outside stage-local range");
    mapping[static_cast<int>(id)] = i;
  }
  const int bound = std::visit([&](const auto& full) {
    return layer_bound(full.layer_mapping, mapping);
  }, root);
  auto check_device = [&](const MambaStateBufferInfo& info) {
    info.validate();
    std::vector<at::Tensor> tensors{info.temporal};
    tensors.insert(tensors.end(), info.conv.begin(), info.conv.end());
    for (const auto& t : tensors)
      if (!t.is_cuda() || t.get_device() != params.device)
        throw std::invalid_argument("HiCache recurrent tensor device mismatch");
    for (const auto& t : info.extra_checkpoint_buffers)
      if (!t.is_cpu() && (!t.is_cuda() || t.get_device() != params.device))
        throw std::invalid_argument("HiCache recurrent side state device mismatch");
  };
  check_device(state.buffers);
  for (const auto& draft : state.packed_drafts) {
    check_device(draft);
    if (draft.temporal.size(0) != 1)
      throw std::invalid_argument("packed draft requires exactly one recurrent layer per draft pool");
  }
  const int drafts = state.packed_drafts.size();
  mapping = with_packed_draft_layer_mapping(std::move(mapping), bound,
      state.layer_ids.size(), drafts);
  auto size = shares(params, std::visit([](const auto& full) {
    return full.host_capacity_bytes;
  }, root), state.host_capacity_bytes);
  std::vector<SidecarPoolSpec> sidecars;
  auto entries = std::visit([&](const auto& full) -> std::vector<PoolEntry> {
    // An explicit KV share also covers key rows.
    if (const auto index = key_row_bytes(full.sidecars); index && size[0] > 0)
      size[0] *= static_cast<double>(full.host_capacity_bytes) /
                 static_cast<double>(full.host_capacity_bytes + index);
    if constexpr (std::is_same_v<std::decay_t<decltype(full)>, MHAHostStackPool>)
      return mha_entries(params, full, bound, size[0], sidecars);
    else return mla_entries(params, full, bound, size[0], sidecars);
  }, root);
  auto construction = params.construction;
  construction.sizing.device_capacity = state.device_capacity;
  construction.sizing.host_size_gb = size[1];
  const auto layout = params.layout == "page_first_kv_split" || params.layout == "layer_first_kv_split"
      ? "page_first_direct" : params.layout;
  auto host = build_mamba_host_pool(construction, state.buffers, layout, state.packed_drafts);
  auto entry = build_pool_entry("mamba", host, state.make_transfer(host), state.allocator,
      std::move(mapping), bound + drafts, drafts, host->get_size_per_token(), false);
  // State follows the root's derived sidecar entries.
  entries.push_back(std::move(entry));
  return finish(params, std::move(entries), {CT::FULL, CT::MAMBA}, bound, true,
      std::move(sidecars));
}

namespace {
using I = std::int64_t;
// Stage-local transfer ID -> buffer index.
HostLayerMapping transfer_layer_mapping(std::span<const I> layer_ids, I start, int bound) {
  HostLayerMapping mapping;
  for (std::size_t index = 0; index < layer_ids.size(); ++index) {
    const auto id = layer_ids[index] - start;
    if (id < 0 || id >= bound || !mapping.emplace(static_cast<int>(id), static_cast<int>(index)).second)
      throw std::invalid_argument("HiCache compressed layer outside stage-local range");
  }
  return mapping;
}
// Byte rows addressed by page; every region is viewed as uint8 page rows.
std::vector<at::Tensor> byte_rows(const std::vector<at::Tensor>& buffers, I fold = 1) {
  std::vector<at::Tensor> rows;
  for (const auto& buffer : buffers) {
    if (!buffer.defined() || buffer.dim() < 1 || buffer.size(0) < fold)
      throw std::invalid_argument("HiCache compressed region buffer is empty");
    // Drop only padding rows past the FULL pages.
    const auto pages = buffer.size(0) / fold;
    rows.push_back(buffer.narrow(0, 0, pages * fold).view(at::kByte).reshape({pages, -1}));
  }
  return rows;
}
// Packed draft rows follow the target rows; their physical layers are not
// target transfer layers.
LayerTransferBufferInfo region_buffers(std::vector<at::Tensor> buffers, int drafts) {
  LayerTransferBufferInfo info;
  for (std::size_t i = 0; i < buffers.size(); ++i) info.layer_mapping.emplace(i, i);
  info.target_layer_num = static_cast<int>(buffers.size()) - drafts;
  info.buffers = std::move(buffers);
  return info;
}
// NextN has one layer per pool, while DSpark keeps all stages in one pool; each
// draft SWA buffer is one packed draft layer of the target SWA host pool.
std::vector<at::Tensor> packed_draft_swa_buffers(
    const std::vector<std::vector<DevicePoolInfo>>& drafts, const PagedBufferInfo& target) {
  std::vector<at::Tensor> buffers;
  for (const auto& infos : drafts) {
    const auto it = std::find_if(infos.begin(), infos.end(),
        [](const auto& info) { return info.pool_name == "swa"; });
    // A draft with no SWA layer has no SWA buffer to pack.
    if (it != infos.end() && it->layer_ids.empty()) continue;
    const auto* region = it == infos.end() ? nullptr : std::get_if<PagedBufferInfo>(&it->buffer_info);
    if (!region) throw std::invalid_argument("Packed compressed draft requires paged SWA storage");
    if (region->page_slots != target.page_slots || region->page_bytes != target.page_bytes)
      throw std::invalid_argument("Packed compressed draft SWA geometry differs from the target");
    buffers.insert(buffers.end(), region->buffers.begin(), region->buffers.end());
  }
  return buffers;
}
I host_pages(I size, I page, double ratio) {
  if (size <= 0 || page <= 0) throw std::invalid_argument("HiCache compressed device pool is empty");
  const auto pages = static_cast<I>(static_cast<double>((size + page - 1) / page) * ratio);
  if (pages <= 0) throw std::invalid_argument("HiCache ratio leaves no compressed host pages");
  return pages;
}
}  // namespace

StackBuildResult build_compressed_swa_stack(const HostStackParams& params,
    const CompressedHostStackPool& pool, double ratio) {
  if (!pool.resolve_transfer) throw std::invalid_argument("HiCache compressed transfer resolver is missing");
  if (params.construction.sizing.host_size_gb > 0)
    throw std::invalid_argument("Compressed FULL+SWA HiCache currently does not support "
                                "--hicache-size; use --hicache-ratio instead.");
  if (!(ratio > 0)) throw std::invalid_argument("HiCache ratio must be positive");
  const I page = params.page_size;
  const int bound = static_cast<int>(pool.stage_layer_ids.size());
  if (page <= 0 || bound < 1) throw std::invalid_argument("HiCache compressed stack geometry is empty");
  const auto full_mapping = transfer_layer_mapping(pool.stage_layer_ids, pool.start_layer, bound);
  const DevicePoolInfo* swa = nullptr;
  for (const auto& info : pool.infos)
    if (info.pool_name == "swa") swa = &info;
  // FULL/SWA pages scale by the ratio; the KV-derived C128 sidecar keeps the
  // FULL page count on GPU.
  const auto full_pages = host_pages(pool.device_full_size, page, ratio);
  const auto swa_pages = swa ? host_pages(pool.device_swa_size, pool.swa_page_size, ratio) : 0;

  // Plan every region and resolve its transfer before any host allocation.
  struct Plan {
    const DevicePoolInfo* info;
    std::vector<at::Tensor> rows;
    std::vector<StateBufferInfo> states;
    HostLayerMapping mapping;
    I pages, slot_page, item_bytes;
    PagedTransferBinder bind;
    int drafts = 0;
  };
  std::vector<Plan> plans;
  std::set<std::string> names{"kv"};
  auto plan_swa = [&](const DevicePoolInfo& info) {
    const auto& region = std::get<PagedBufferInfo>(info.buffer_info);
    if (pool.swa_page_size != region.page_slots)
      throw std::invalid_argument("HiCache does not support compressed SWA pages stored as " +
          std::to_string(region.page_slots) + "-token rows for " +
          std::to_string(pool.swa_page_size) + "-token logical pages");
    const auto drafts = packed_draft_swa_buffers(pool.packed_drafts, region);
    auto rows = byte_rows(region.buffers);
    for (auto& row : byte_rows(drafts)) {
      // Drafts are addressed by the target SWA indices.
      if (row.size(0) != rows.front().size(0))
        throw std::invalid_argument("Packed compressed draft SWA geometry differs from the target");
      rows.push_back(std::move(row));
    }
    // Map the SWA layers alone; the other regions own no SWA buffer.
    auto mapping = with_packed_draft_layer_mapping(
        transfer_layer_mapping(info.layer_ids, pool.start_layer, bound), bound,
        static_cast<int>(info.layer_ids.size()), static_cast<int>(drafts.size()));
    PagedTransferPolicy policy{info.pool_name, pool.swa_page_size,
        region.layout != "v4" && region.layout != "index_fused" && region.layout != "pa_nd", {}};
    plans.push_back({&info, std::move(rows), {}, std::move(mapping), swa_pages,
        pool.swa_page_size, region.page_bytes,
        pool.resolve_transfer(info.pool_name, region.page_bytes, region.page_slots, policy),
        static_cast<int>(drafts.size())});
  };
  if (swa) plan_swa(*swa);
  for (const auto& info : pool.infos) {
    if (&info == swa) continue;
    if (!names.insert(info.pool_name).second || info.pool_name == "swa")
      throw std::invalid_argument("HiCache compressed region name repeats: " + info.pool_name);
    auto mapping = transfer_layer_mapping(info.layer_ids, pool.start_layer, bound);
    if (const auto* region = std::get_if<PagedBufferInfo>(&info.buffer_info)) {
      if (info.indices_from_pool != "kv")
        throw std::invalid_argument("HiCache paged region must derive FULL indices: " + info.pool_name);
      const bool index = region->layout.starts_with("index_");
      if (region->layout == "index_fp4" && page % region->page_slots)
        throw std::invalid_argument("Tree page size " + std::to_string(page) +
            " must be a multiple of the FP4 indexer slots per page " +
            std::to_string(region->page_slots));
      I fold = 1;
      bool aligned_only = region->layout != "v4" && region->layout != "index_fused" &&
                          region->layout != "pa_nd";
      if (region->compress_ratio == 1 || region->compress_ratio == 2) {
        // Low-ratio regions: FULL-page rows, whole pages only.
        if (page % region->compress_ratio) throw std::invalid_argument("Invalid low-ratio page size");
        const auto slots = page / region->compress_ratio;
        if (index) {
          if (slots % region->page_slots)
            throw std::invalid_argument("Low-ratio index pages do not tile a FULL page");
          fold = slots / region->page_slots;
        }
        aligned_only = true;
      }
      auto rows = byte_rows(region->buffers, fold);
      const auto bytes = rows.front().size(1);
      // NPU pa_nd C128 keeps native kernel pages; GPU regions use FULL pages.
      const auto slot_page = region->layout == "pa_nd" ? region->page_slots : page;
      PagedTransferPolicy policy{info.pool_name, slot_page, aligned_only, {}};
      plans.push_back({&info, std::move(rows), {}, std::move(mapping), full_pages, slot_page,
          bytes, pool.resolve_transfer(info.pool_name, bytes, region->page_slots, policy)});
    } else if (const auto* checkpoint = std::get_if<CheckpointBufferInfo>(&info.buffer_info)) {
      if (!swa || info.indices_from_pool != "swa" || checkpoint->states.empty())
        throw std::invalid_argument("HiCache checkpoint region must derive SWA indices: " + info.pool_name);
      std::vector<at::Tensor> rows;
      for (const auto& state : checkpoint->states) rows.push_back(state.pages);
      const auto bytes = rows.front().size(1);
      PagedTransferPolicy policy{info.pool_name, pool.swa_page_size, true, {}};
      plans.push_back({&info, std::move(rows), checkpoint->states, std::move(mapping), swa_pages,
          pool.swa_page_size, bytes, pool.resolve_transfer(info.pool_name, bytes, 0, policy)});
    } else {
      throw std::invalid_argument("Unsupported compressed HiCache region: " + info.pool_name);
    }
  }
  for (const auto& plan : plans) {
    if (!plan.bind) throw std::invalid_argument("HiCache region has no transfer binding: " + plan.info->pool_name);
    for (const auto& t : plan.rows)
      if (!t.is_cuda() || t.get_device() != params.device || t.size(1) != plan.item_bytes)
        throw std::invalid_argument("HiCache compressed region geometry/device mismatch: " +
                                    plan.info->pool_name);
  }

  auto logical = std::make_shared<LogicalHostPool>(full_pages * page, page, params.layout);
  std::vector<PoolEntry> entries;
  entries.push_back(build_pool_entry("kv", logical,
      make_logical_l2_binding(logical, at::Device(at::kCUDA, params.device)), pool.allocator,
      full_mapping, bound, 0, 0, true));
  std::vector<SidecarPoolSpec> sidecars;
  for (auto& plan : plans) {
    const auto& name = plan.info->pool_name;
    const PagedHostGeometry geometry{static_cast<I>(plan.rows.size()), plan.item_bytes};
    std::shared_ptr<PagedHostPool> host = plan.states.empty()
        ? build_paged_host_pool(params.construction, name, plan.pages, plan.slot_page, geometry, params.layout)
        : build_state_host_pool(params.construction, name, plan.pages, plan.slot_page,
                                plan.states, params.layout);
    auto transfer = plan.bind(host, region_buffers(std::move(plan.rows), plan.drafts));
    const bool window = plan.info == swa;
    HostStackDeviceAllocator inherited;
    entries.push_back(build_pool_entry(name, host, std::move(transfer),
        window ? pool.swa_allocator : inherited, std::move(plan.mapping), bound + plan.drafts,
        plan.drafts, plan.item_bytes, false));
    if (!window)
      sidecars.push_back({name, plan.info->indices_from_pool,
          plan.info->indices_from_pool == "swa" ? PoolHitPolicy::TrailingPages : PoolHitPolicy::AllPages});
  }
  std::vector<CT> components{CT::FULL};
  if (swa) components.push_back(CT::SWA);
  return finish(params, std::move(entries), std::move(components), bound, false, std::move(sidecars));
}
}  // namespace qvac_grid
