#include "qvac_grid/mem_cache/hicache_attachment.h"
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include "qvac_grid/mem_cache/hicache_auto_size.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/mem_cache/device_pool_info.h"

#include <functional>
#include <map>

#include <algorithm>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

namespace qvac_grid {
namespace {
using CT = unified_cache::ComponentType;
using I = std::int64_t;
HostIndices indices(std::optional<std::vector<I>> values) {
  return values ? std::make_shared<const std::vector<I>>(std::move(*values)) : nullptr;
}

I tensor_bytes(std::span<const at::Tensor> tensors) {
  I bytes = 0;
  for (const auto& tensor : tensors) {
    if (!tensor.defined() || tensor.nbytes() >
        static_cast<std::uint64_t>(std::numeric_limits<I>::max() - bytes))
      throw std::invalid_argument("HiCache draft byte estimate overflows int64");
    bytes += static_cast<I>(tensor.nbytes());
  }
  return bytes;
}

// Draft bytes: each packed draft is sized per target slot, even when its
// independent device allocator is smaller. Padding is excluded from the
// allocator capacity, but included in get_kv_size_bytes.
void append_draft_bytes(std::vector<HiCacheDraftByteView>& drafts,
    const MHAHostStackPool& pool, I page_size) {
  for (const auto& draft : pool.packed_drafts) {
    if (draft.k_buffers.empty() || draft.k_buffers.front().dim() != 3)
      throw std::invalid_argument("HiCache draft KV descriptor is empty or malformed");
    std::vector<at::Tensor> tensors = draft.k_buffers;
    tensors.insert(tensors.end(), draft.v_buffers.begin(), draft.v_buffers.end());
    drafts.push_back({{tensor_bytes(tensors), {}}, pool.device_capacity,
                      draft.k_buffers.front().size(0) - page_size});
  }
}

void append_draft_bytes(std::vector<HiCacheDraftByteView>& drafts,
    const MLAHostStackPool& pool, I) {
  const bool has_drafts = std::any_of(pool.buffers.layer_mapping.begin(),
      pool.buffers.layer_mapping.end(), [&](const auto& entry) {
        return entry.first >= pool.buffers.target_layer_num;
      });
  if (has_drafts != !pool.packed_draft_sizing.empty())
    throw std::invalid_argument("HiCache MLA packed drafts require their pool sizing views");
  for (const auto& draft : pool.packed_draft_sizing) {
    if (draft.target_capacity != pool.device_capacity)
      throw std::invalid_argument("HiCache MLA draft sizing target capacity differs from FULL");
    drafts.push_back(draft);
  }
}

I attachment_bytes(const FullHostStackPool& root,
    const std::optional<MHAHostStackPool>& swa,
    const std::optional<MambaHostStackPool>& state,
    const std::optional<MHAHostStackPool>& full_draft, I page_size) {
  const I full_bytes = std::visit([](const auto& full) { return full.host_capacity_bytes; }, root);
  HiCachePoolByteView kv{full_bytes, {}};
  if (swa) kv = {0, {{full_bytes, {}}, {swa->host_capacity_bytes, {}}}};
  std::vector<HiCacheDraftByteView> drafts;
  std::visit([&](const auto& full) { append_draft_bytes(drafts, full, page_size); }, root);
  if (full_draft) {
    const auto capacity = std::visit([](const auto& full) { return full.device_capacity; }, root);
    drafts.push_back({{full_draft->host_capacity_bytes, {}}, capacity, full_draft->device_capacity});
  }
  if (swa) append_draft_bytes(drafts, *swa, page_size);
  if (state) for (const auto& draft : state->packed_drafts) {
    draft.validate();
    std::vector<at::Tensor> tensors{draft.temporal};
    tensors.insert(tensors.end(), draft.conv.begin(), draft.conv.end());
    tensors.insert(tensors.end(), draft.extra_checkpoint_buffers.begin(),
                   draft.extra_checkpoint_buffers.end());
    drafts.push_back({{tensor_bytes(tensors), {}}, state->device_capacity,
                      draft.temporal.size(1) - 1});
  }
  return estimate_hicache_bytes(kv, state ? state->host_capacity_bytes : 0, drafts);
}
// Typed binding factories for the two sidecar index host pools (DSA indexer,
// QSA key rows).
struct IndexDirect {
  using Host = DSAIndexerPoolHost;
  auto operator()(std::shared_ptr<Host> h, LayerTransferBufferInfo b) const {
    return make_index_direct_l2_binding(std::move(h), std::move(b));
  }
};
struct IndexKernel {
  using Host = DSAIndexerPoolHost;
  auto operator()(std::shared_ptr<Host> h, LayerTransferBufferInfo b,
                  const MLATransferKernels& k) const {
    return make_index_kernel_l2_binding(std::move(h), std::move(b), k);
  }
};
// QSA indexer: a paged host pool named "qsa_indexer" with
// page_aligned_only=True (whole full-KV page rows, no token copy).
PagedTransferPolicy qsa_indexer_policy(const PagedHostPool& h) {
  return {"qsa_indexer", h.logical_page_size(), true, {}};
}
struct PagedDirect {
  using Host = PagedHostPool;
  auto operator()(std::shared_ptr<Host> h, LayerTransferBufferInfo b) const {
    auto policy = qsa_indexer_policy(*h);
    return make_paged_direct_l2_binding(std::move(h), std::move(b), std::move(policy));
  }
};
struct PagedKernel {
  using Host = PagedHostPool;
  auto operator()(std::shared_ptr<Host> h, LayerTransferBufferInfo b,
                  const MLATransferKernels& k) const {
    auto policy = qsa_indexer_policy(*h);
    return make_paged_kernel_l2_binding(std::move(h), std::move(b), k, std::move(policy));
  }
};
}  // namespace

HiCacheStackInputs describe_hicache_device_pools(
    const HiCacheDevicePools& pools, const HiCacheArguments& memory) {
  if (!std::visit([](const auto& root) { return bool(root.pool); }, pools.full) ||
      (pools.swa && !pools.swa->pool) ||
      (pools.state && !pools.state->pool))
    throw std::invalid_argument("HiCache device pool is missing");
  if (pools.swa && pools.state)
    throw std::invalid_argument("HiCache static stack needs FULL, FULL+SWA or FULL+MAMBA");
  if (memory.hicache_io_backend != "direct" && memory.hicache_io_backend != "kernel")
    throw std::invalid_argument("HiCache transfer backend is not resolved");
  const bool direct = memory.hicache_io_backend == "direct";
  const I page_size = std::visit([](const auto& root) -> I {
    if constexpr (std::is_same_v<std::decay_t<decltype(root)>, HiCacheMHADevicePool>)
      return root.pool->page_size();
    else return root.pool->descriptor().page_size;
  }, pools.full);
  if (direct ? (memory.hicache_mem_layout != "layer_first" &&
                memory.hicache_mem_layout != "page_first_direct") :
               (memory.hicache_mem_layout != "layer_first" &&
                memory.hicache_mem_layout != "page_first" &&
                memory.hicache_mem_layout != "page_head" &&
                memory.hicache_mem_layout != "page_unified"))
    throw std::invalid_argument("HiCache memory layout is not resolved for its backend");

  // Validate every route before host allocation/consumer registration.
  // The layer router associates each physical pool layer with one transfer ID.
  std::set<int> routed;
  auto validate_route = [&](const auto& ids, std::size_t count) {
    if (ids.size() != count || ids.empty())
      throw std::invalid_argument("HiCache layer route does not cover its pool");
    for (const int id : ids)
      if (id < 0 || id == std::numeric_limits<int>::max() || !routed.insert(id).second)
        throw std::invalid_argument("HiCache layer route overlaps or is outside its range");
  };
  // One index entry per declared sidecar; packed draft buffers follow the
  // target's physical layers. layer_of maps a sidecar's pool layer ID to the
  // root's device layer.
  auto describe_sidecar = [&](const DevicePoolInfo& info, const std::string& root_name,
      const std::map<int, int>& root_routes, int target_layers,
      const std::function<int(I)>& layer_of,
      const std::vector<IndexKeyBufferInfo>& drafts) {
    if (info.indices_from_pool != root_name)
      throw std::invalid_argument("HiCache index pool does not inherit FULL indices");
    const auto& index = std::get<IndexKeyBufferInfo>(info.buffer_info);
    IndexHostStackPool side;
    side.name = info.pool_name;
    side.key_rows = index.key_layout == IndexKeyLayout::KEY_ROWS;
    side.buffers.target_layer_num = target_layers;
    side.buffers.buffers = index.page_views();
    for (std::size_t slot = 0; slot < info.layer_ids.size(); ++slot) {
      const int layer = layer_of(info.layer_ids[slot]);
      side.buffers.layer_mapping.emplace(layer, static_cast<int>(slot));
      for (auto [transfer, physical] : root_routes)
        if (physical == layer) side.layer_mapping.emplace(transfer, layer);
    }
    for (std::size_t depth = 0; depth < drafts.size(); ++depth) {
      const auto& draft = drafts[depth];
      if (draft.buffers.size() != 1 || draft.page_size != index.page_size ||
          draft.compress_ratio != index.compress_ratio || draft.key_layout != index.key_layout ||
          draft.kernel_page_bytes() != index.kernel_page_bytes())
        throw std::invalid_argument(info.pool_name + ": packed draft index key layout differs from target");
      side.buffers.layer_mapping.emplace(target_layers + static_cast<int>(depth),
                                         static_cast<int>(side.buffers.buffers.size()));
      side.buffers.buffers.push_back(draft.page_views().front());
    }
    side.geometry = {static_cast<I>(side.buffers.buffers.size()), index.page_bytes()};
    side.key_page_bytes = side.key_rows ? index.page_bytes() : 0;
    auto make = [&](auto direct_factory, auto kernel_factory) {
      using Host = typename decltype(direct_factory)::Host;
      std::function<std::shared_ptr<const L2PoolBinding>(std::shared_ptr<Host>, LayerTransferBufferInfo)> f;
      if (direct) f = [kernels = pools.kernels, direct_factory](auto host, auto buffers) {
        auto binding = std::make_shared<L2PoolBinding>(*direct_factory(std::move(host), std::move(buffers)));
        binding->code_owner = kernels;
        return binding;
      };
      else {
        auto kernels = make_mla_transfer_kernels(pools.kernels, index.page_bytes(),
            page_size, memory.hicache_mem_layout, true, false, true);
        f = [kernels = std::move(kernels), owner = pools.kernels, kernel_factory](auto host, auto buffers) {
          auto binding = std::make_shared<L2PoolBinding>(*kernel_factory(std::move(host), std::move(buffers), kernels));
          binding->code_owner = owner;
          return binding;
        };
      }
      return f;
    };
    if (side.key_rows)
      side.make_paged_transfer = make(PagedDirect{}, PagedKernel{});
    else
      side.make_transfer = make(IndexDirect{}, IndexKernel{});
    return side;
  };
  auto describe_mha = [&](const HiCacheMHADevicePool& input, bool root) {
    MHAHostStackPool result;
    result.buffers = input.pool->get_device_buffer_info();
    result.device_capacity = input.pool->physical_token_capacity();
    // Sizing bytes: the full KV view's K/V bytes; compressed key rows are
    // budgeted with their sidecar.
    std::vector<at::Tensor> kv = result.buffers.k_buffers;
    kv.insert(kv.end(), result.buffers.v_buffers.begin(), result.buffers.v_buffers.end());
    result.host_capacity_bytes = tensor_bytes(kv);
    for (std::size_t i = 0; i < input.layer_ids.size(); ++i)
      result.layer_mapping.emplace(input.layer_ids[i], static_cast<int>(i));
    if (!root) {
      if (!input.packed_drafts.empty() || !input.pool->get_device_pool_infos().empty())
        throw std::invalid_argument("HiCache derived MHA pool cannot carry nested pools");
      return result;
    }
    // Packed drafts declare the target's pools.
    const auto targets = input.pool->get_device_pool_infos();
    std::vector<std::vector<IndexKeyBufferInfo>> draft_index(targets.size());
    for (const auto& draft : input.packed_drafts) {
      if (!draft || draft->layer_count() != 1)
        throw std::invalid_argument("packed draft requires exactly one KV layer per draft pool");
      // Packed drafts take the target's FULL slot indices.
      if (draft->page_size() != input.pool->page_size() ||
          draft->physical_token_capacity() < input.pool->physical_token_capacity())
        throw std::invalid_argument("HiCache packed draft pages do not cover the target's");
      result.packed_drafts.push_back(draft->get_device_buffer_info());
      const auto infos = draft->get_device_pool_infos();
      if (infos.size() != targets.size())
        throw std::invalid_argument("packed draft pools differ from target");
      for (std::size_t i = 0; i < infos.size(); ++i) {
        if (infos[i].pool_name != targets[i].pool_name || infos[i].layer_ids.size() != 1)
          throw std::invalid_argument("packed draft pools differ from target");
        draft_index[i].push_back(std::get<IndexKeyBufferInfo>(infos[i].buffer_info));
      }
    }
    for (std::size_t i = 0; i < targets.size(); ++i)
      result.sidecars.push_back(describe_sidecar(targets[i], "kv", result.layer_mapping,
          result.buffers.target_layer_num, [](I layer) { return static_cast<int>(layer); },
          draft_index[i]));
    return result;
  };
  auto describe_mla = [&](const HiCacheMLADevicePool& input) {
    MLAHostStackPool result;
    const auto infos = input.pool->get_device_pool_infos();
    const auto& root = infos.front();
    const auto& mla = std::get<MLABufferInfo>(root.buffer_info);
    validate_route(input.layer_ids, root.layer_ids.size());
    result.buffers.buffers = std::get<std::vector<at::Tensor>>(mla.buffers);
    result.buffers.target_layer_num = static_cast<int>(mla.device_layer_num);
    result.device_capacity = input.pool->descriptor().size;
    result.geometry = {static_cast<I>(result.buffers.buffers.size()),
                       mla.kv_cache_dim, mla.dtype};
    result.host_capacity_bytes = tensor_bytes(result.buffers.buffers);
    std::map<I, int> physical_layers;
    for (std::size_t slot = 0; slot < root.layer_ids.size(); ++slot) {
      const int layer = static_cast<int>(mla.layer_indices.at(slot));
      physical_layers.emplace(root.layer_ids[slot], layer);
      result.buffers.layer_mapping.emplace(layer, static_cast<int>(slot));
      result.layer_mapping.emplace(input.layer_ids[slot], layer);
    }
    // Each packed draft declares the target's pools with one layer and the
    // target's KV row; its MLA row becomes physical layer target+d of the root
    // and its index page follows the target's.
    std::vector<std::vector<IndexKeyBufferInfo>> draft_index(infos.size() - 1);
    for (std::size_t depth = 0; depth < input.packed_drafts.size(); ++depth) {
      const auto& draft = input.packed_drafts[depth];
      if (!draft) throw std::invalid_argument("HiCache packed draft pool is missing");
      // Packed drafts take the target's FULL slot indices.
      if (draft->descriptor().page_size != page_size ||
          draft->descriptor().size < input.pool->descriptor().size)
        throw std::invalid_argument("HiCache packed draft pages do not cover the target's");
      const auto draft_infos = draft->get_device_pool_infos();
      if (draft_infos.size() != infos.size())
        throw std::invalid_argument("packed draft pools differ from target");
      for (std::size_t i = 0; i < infos.size(); ++i)
        if (draft_infos[i].pool_name != infos[i].pool_name)
          throw std::invalid_argument("packed draft pools differ from target");
      const auto& draft_mla = std::get<MLABufferInfo>(draft_infos.front().buffer_info);
      const auto& draft_buffers = std::get<std::vector<at::Tensor>>(draft_mla.buffers);
      if (draft_mla.device_layer_num != 1 || draft_buffers.size() != 1)
        throw std::invalid_argument("MLA packed draft must contain one layer");
      if (draft_mla.kv_cache_dim != mla.kv_cache_dim || draft_mla.dtype != mla.dtype)
        throw std::invalid_argument("packed draft KV row differs from target KV row");
      result.buffers.layer_mapping.emplace(result.buffers.target_layer_num + static_cast<int>(depth),
                                           static_cast<int>(result.buffers.buffers.size()));
      result.buffers.buffers.push_back(draft_buffers.front());
      // Draft bytes: the draft pool's KV and index bytes, counted per target
      // slot.
      I bytes = tensor_bytes(draft_buffers);
      for (std::size_t i = 1; i < draft_infos.size(); ++i) {
        const auto& index = std::get<IndexKeyBufferInfo>(draft_infos[i].buffer_info);
        if (draft_infos[i].layer_ids.size() != 1)
          throw std::invalid_argument(infos[i].pool_name + ": packed draft requires one owned layer");
        bytes += tensor_bytes(index.buffers);
        draft_index[i - 1].push_back(index);
      }
      result.packed_draft_sizing.push_back({{bytes, {}}, result.device_capacity,
                                            draft->descriptor().size});
    }
    result.geometry.layers = static_cast<I>(result.buffers.buffers.size());
    if (direct) result.make_transfer = [kernels = pools.kernels](auto host, auto buffers) {
      auto binding = std::make_shared<L2PoolBinding>(
          *make_mla_direct_l2_binding(std::move(host), std::move(buffers)));
      binding->code_owner = kernels;
      return binding;
    };
    else {
      const auto& first = result.buffers.buffers.front();
      const bool packed = std::all_of(result.buffers.buffers.begin(), result.buffers.buffers.end(),
          [](const auto& tensor) { return tensor.is_contiguous(); });
      auto kernels = make_mla_transfer_kernels(pools.kernels,
          mla.kv_cache_dim * first.element_size(), page_size,
          memory.hicache_mem_layout, packed, false);
      result.make_transfer = [kernels = std::move(kernels), owner = pools.kernels](auto host, auto buffers) {
        auto binding = std::make_shared<L2PoolBinding>(
            *make_mla_kernel_l2_binding(std::move(host), std::move(buffers), kernels));
        binding->code_owner = owner;
        return binding;
      };
    }
    for (std::size_t i = 1; i < infos.size(); ++i) {
      auto side = describe_sidecar(infos[i], root.pool_name, result.layer_mapping,
          result.buffers.target_layer_num,
          [&](I layer) { return physical_layers.at(layer); }, draft_index[i - 1]);
      // Target index pages only; packed draft pages are sized with their draft.
      const I bytes = tensor_bytes(std::span<const at::Tensor>(side.buffers.buffers)
          .first(side.buffers.buffers.size() - draft_index[i - 1].size()));
      if (bytes > std::numeric_limits<I>::max() - result.host_capacity_bytes)
        throw std::overflow_error("HiCache KV/index byte size exceeds int64");
      result.host_capacity_bytes += bytes;
      result.sidecars.push_back(std::move(side));
    }
    return result;
  };
  HiCacheStackInputs result;
  result.full = std::visit([&](const auto& input) -> FullHostStackPool {
    if constexpr (std::is_same_v<std::decay_t<decltype(input)>, HiCacheMHADevicePool>) {
      validate_route(input.layer_ids, input.pool->layer_count());
      return describe_mha(input, true);
    } else return describe_mla(input);
  }, pools.full);
  if (pools.swa) {
    if (pools.swa->pool->page_size() != page_size)
      throw std::invalid_argument("HiCache FULL and SWA page sizes differ");
    validate_route(pools.swa->layer_ids, pools.swa->pool->layer_count());
    result.swa = describe_mha(*pools.swa, false);
  }
  if (pools.state) {
    result.state.emplace();
    auto& state = *result.state;
    state.buffers = pools.state->pool->get_device_buffer_info();
    validate_route(pools.state->layer_ids, state.buffers.temporal.size(0));
    state.layer_ids = pools.state->layer_ids;
    state.device_capacity = pools.state->pool->capacity();
    // Sizing bytes: the state's own tensors; registered slot siblings (PLE)
    // are outside them.
    std::vector<at::Tensor> tensors{state.buffers.temporal};
    tensors.insert(tensors.end(), state.buffers.conv.begin(), state.buffers.conv.end());
    state.host_capacity_bytes = tensor_bytes(tensors);
  }
  const int target_bound = *routed.rbegin() + 1;
  std::vector<int> draft_layers;
  if (pools.full_draft) {
    const auto& draft = pools.full_draft;
    const auto capacity = std::visit([](const auto& full) { return full.device_capacity; }, result.full);
    if (draft->page_size() != page_size || draft->physical_token_capacity() < capacity)
      throw std::invalid_argument("HiCache draft sidecar pages do not cover the target's");
    if (draft->layer_count() > static_cast<std::size_t>(target_bound))
      throw std::invalid_argument("Draft HiCache layers exceed the target transfer stages");
    if (draft->layer_count()) {
      draft_layers.resize(draft->layer_count());
      std::iota(draft_layers.begin(), draft_layers.end(), 0);
      result.full_draft = describe_mha({draft, draft_layers, {}}, false);
    }
  }

  // Specialization bytes follow the physical head row; the static page-unified
  // stack has one head group. Inspect every row, since K/V or layers can have
  // different physical strides.
  auto resolve_mha = [&](MHAHostStackPool& pool) {
    if (direct) {
      pool.make_transfer = [kernels = pools.kernels](auto host, auto buffers) {
        auto binding = std::make_shared<L2PoolBinding>(
            *make_mha_direct_l2_binding(std::move(host), std::move(buffers)));
        binding->code_owner = kernels;
        return binding;
      };
      return;
    }
    bool packed = true;
    for (const auto* buffers : {&pool.buffers.k_buffers, &pool.buffers.v_buffers})
      for (const auto& tensor : *buffers) packed &= tensor.is_contiguous();
    const auto& first = pool.buffers.k_buffers.front();
    auto kernels = make_mha_transfer_kernels(pools.kernels,
        first.size(1) * first.size(2) * first.element_size(),
        page_size, memory.hicache_mem_layout, packed);
    pool.make_transfer = [kernels = std::move(kernels)](auto host, auto buffers) {
      return make_mha_kernel_l2_binding(std::move(host), std::move(buffers), kernels);
    };
  };
  if (auto* mha = std::get_if<MHAHostStackPool>(&result.full)) resolve_mha(*mha);
  if (result.swa) resolve_mha(*result.swa);
  if (result.full_draft) resolve_mha(*result.full_draft);
  if (result.state) {
    if (direct) result.state->make_transfer = [kernels = pools.kernels](auto host) {
      auto binding = std::make_shared<L2PoolBinding>(*make_mamba_direct_l2_binding(std::move(host)));
      binding->code_owner = kernels;
      return binding;
    };
    else {
      auto kernels = make_mamba_transfer_kernels(pools.kernels);
      result.state->make_transfer = [kernels = std::move(kernels)](auto host) {
        return make_mamba_kernel_l2_binding(std::move(host), kernels);
      };
    }
  }
  // Draft depth d maps to host layer (target bound + d), but
  // HybridCacheController loads it with target transfer layer
  // min(d, bound - 1); a draft consumer waits on that event, since packed
  // draft pools share the target counter.
  result.register_layer_counter = [pools, target_bound, draft_layers = std::move(draft_layers)](
                                      LayerDoneCounter* counter) {
    std::visit([&](const auto& root) {
      root.pool->register_layer_transfer_counter(counter, root.layer_ids);
      if constexpr (std::is_same_v<std::decay_t<decltype(root)>, HiCacheMHADevicePool>)
        for (std::size_t depth = 0; depth < root.packed_drafts.size(); ++depth)
          root.packed_drafts[depth]->register_layer_transfer_counter(
              counter, {std::min(static_cast<int>(depth), target_bound - 1)});
    }, pools.full);
    if (pools.swa)
      pools.swa->pool->register_layer_transfer_counter(counter, pools.swa->layer_ids);
    if (pools.state)
      pools.state->pool->register_layer_transfer_counter(counter, pools.state->layer_ids,
                                                         pools.state->side_layer_ids);
    if (!draft_layers.empty())
      pools.full_draft->register_layer_transfer_counter(counter, draft_layers);
  };
  return result;
}

namespace {
void require_cache_host_memory(const HiCacheArguments& memory) {
  if (memory.hicache_host_memory_mode != "cache")
    throw std::runtime_error("HiCache buffer_only storage pipeline is not implemented");
  if (!memory.hicache_ratio)
    throw std::logic_error("HiCache argument defaults must resolve before pool attachment");
}

// Normalized name of the token KV view's logical dtype.
std::string torch_dtype_name(at::ScalarType dtype) {
  switch (dtype) {
    case at::kBFloat16: return "bfloat16";
    case at::kHalf: return "float16";
    case at::kFloat: return "float32";
    case at::kFloat8_e4m3fn: return "float8_e4m3fn";
    case at::kFloat8_e5m2: return "float8_e5m2";
    default:
      throw std::invalid_argument(std::string("HiCache storage keys have no name for KV dtype ") +
                                  c10::toString(dtype));
  }
}

std::runtime_error storage_missing(const HiCacheArguments& memory, const std::string& what) {
  return std::runtime_error("HiCache storage backend " + *memory.hicache_storage_backend +
                            " is not implemented for " + what);
}

// Checks shared by every stack strategy, before any host allocation.
void require_storage_common(const HiCacheArguments& memory, const HiCacheStorageContext& context) {
  if (memory.hicache_storage_key_scheme == "unified")
    throw std::runtime_error("HiCache unified storage key scheme is not implemented");
  if (context.tp_size > 1 && !context.make_sync_group)
    throw storage_missing(memory, "TP > 1 without one rank process per GPU");
}

// Packed MHA and MLA layers serialize as part of their primary KV pages.
void require_storage_scope(const HiCacheArguments& memory,
    const std::optional<MambaHostStackPool>& state,
    const HiCacheStorageContext& context) {
  require_storage_common(memory, context);
  if (state && !state->packed_drafts.empty())
    throw storage_missing(memory, "packed Mamba draft pools");
}

// Storage config for one TP stage without DP attention, CP or DCP. MLA latents
// (and the compressed DeepSeek-V4 pool) are rank-replicated: one rank writes
// them under a rank-free key suffix and every rank reads them.
HiCacheStorageConfig make_storage_config(const std::string& mem_layout,
    const HiCacheStorageContext& context, const std::optional<std::string>& model_name,
    StorageExtraConfig extra_config, const HostKVCache& anchor, const std::string& kv_cache_dtype,
    bool is_mla_model) {
  HiCacheStorageConfig config;
  config.tp_rank = context.tp_rank;
  config.tp_size = context.tp_size;
  config.is_mla_model = is_mla_model;
  config.rank_replicated = is_mla_model;
  config.enable_storage_metrics = context.enable_storage_metrics;
  config.is_page_first_layout = mem_layout == "page_first";
  if (const auto it = extra_config.find("tp_lcm_size"); it != extra_config.end()) {
    const auto value = it->second;
    extra_config.erase(it);
    if (!value.is_null()) {
      if (!value.is_integer()) throw std::invalid_argument("tp_lcm_size must be int");
      const auto tp_lcm_size = value.integer();
      if (tp_lcm_size) {
        if (tp_lcm_size % config.tp_size)
          throw std::invalid_argument("tp_lcm_size must be divisible by tp_size.");
        config.should_split_heads = !config.is_rank_replicated() &&
            mem_layout == "page_head" && tp_lcm_size > config.tp_size;
      }
      config.tp_lcm_size = tp_lcm_size;
    }
  }
  config.model_name = storage_model_name(model_name, anchor, kv_cache_dtype);
  config.extra_config = std::move(extra_config);
  return config;
}

// Installs the storage config generator on the controller for startup and
// runtime attach (PUT /hicache/storage-backend). The KV dtype is read only
// when a backend attaches.
void install_storage_config_generator(HybridPrefixCache& cache, const HiCacheArguments& memory,
    const HiCacheStorageContext& context, std::optional<at::ScalarType> kv_cache_dtype,
    bool is_mla_model) {
  auto* controller = cache.tree()->cache_controller()->storage();
  if (!controller) return;
  auto storage = context;
  storage.make_sync_group = {};
  controller->set_storage_config_generator(
      [layout = memory.hicache_mem_layout, storage = std::move(storage), kv_cache_dtype, is_mla_model,
       controller](const std::optional<std::string>& model_name, StorageExtraConfig extra_config) {
        if (!kv_cache_dtype)
          throw std::invalid_argument("HiCache storage keys need the device pool's logical KV dtype");
        return make_storage_config(layout, storage, model_name, std::move(extra_config),
                                   controller->storage_host_pool(), torch_dtype_name(*kv_cache_dtype),
                                   is_mla_model);
      });
}

// Parse the storage config once, before assembly. The storage groups are the
// controller's whether or not a backend attaches at startup (a runtime attach
// creates them).
std::optional<StorageBackendExtraConfig> parse_startup_storage(const HiCacheArguments& memory,
    const HiCacheStorageContext& storage, HostStackParams& params) {
  params.make_storage_sync_group = storage.make_sync_group;
  if (!memory.hicache_storage_backend) return std::nullopt;
  auto startup = parse_storage_backend_extra_config(memory.hicache_storage_backend_extra_config);
  if (storage.file_storage_path && !storage.file_storage_path->empty())
    startup.extra_config.try_emplace("file_storage_path", json::Value(*storage.file_storage_path));
  return startup;
}

// HybridCacheController startup attach, then the storage runtime config
// (UnifiedRadixCache::apply_storage_runtime_config). Without a backend the
// tree still records the startup prefetch policy, which a runtime attach
// without an explicit policy keeps.
void attach_startup_storage(HybridPrefixCache& cache, const HiCacheArguments& memory,
    const HiCacheStorageContext& storage, std::optional<StorageBackendExtraConfig> startup) {
  UnifiedRadixCache::StorageRuntimeConfig config;
  config.prefetch_stop_policy = memory.hicache_storage_prefetch_policy;
  if (startup) {
    auto& controller = *cache.tree()->cache_controller()->storage();
    controller.attach_storage_backend(*memory.hicache_storage_backend, startup->prefetch_threshold,
        storage.served_model_name.empty() ? std::nullopt : std::optional(storage.served_model_name),
        std::move(startup->extra_config));
    config = {startup->prefetch_threshold, startup->prefetch_timeout_base,
              startup->prefetch_timeout_per_ki_token, startup->hicache_storage_pass_prefix_keys,
              controller.enable_storage(), memory.hicache_storage_prefetch_policy};
  }
  cache.tree()->apply_storage_runtime_config(config);
}

// The pool owns its whole stack. Host sizing is ratio-only; auto-sizing has no
// estimate for this pool family.
void attach_compressed_hicache(HybridPrefixCache& cache, HiCacheArguments& memory,
    HostStackParams params, const HiCacheDevicePools& pools, const HiCacheStorageContext& storage) {
  const auto& device = *pools.compressed;
  if (std::visit([](const auto& root) { return bool(root.pool); }, pools.full) ||
      pools.swa || pools.state || pools.full_draft)
    throw std::invalid_argument("HiCache compressed pool assembles its stack alone");
  require_cache_host_memory(memory);
  if (memory.hicache_storage_backend) {
    require_storage_common(memory, storage);
    if (!device.kv_cache_dtype)
      throw std::invalid_argument("HiCache storage keys need the compressed pool's KV cache dtype");
  }
  auto startup = parse_startup_storage(memory, storage, params);
  if (memory.hicache_host_memory_fraction)
    throw std::invalid_argument("HiCache auto-sizing does not support the compressed FULL+SWA "
                                "pool; set --hicache-ratio or --hicache-size explicitly.");
  const bool direct = memory.hicache_io_backend == "direct";
  if (!direct && memory.hicache_io_backend != "kernel")
    throw std::invalid_argument("HiCache transfer backend is not resolved");
  // The paged and state host pools accept these layouts only.
  if (direct ? memory.hicache_mem_layout != "layer_first" &&
                   memory.hicache_mem_layout != "page_first_direct"
             : memory.hicache_mem_layout != "layer_first" &&
                   memory.hicache_mem_layout != "page_first")
    throw std::invalid_argument("Unsupported layout: " + memory.hicache_mem_layout);
  if (!pools.kernels) throw std::invalid_argument("HiCache compressed transfers require a verified kernel package");
  for (const auto* op : direct
           ? std::vector<const char*>{"sgl_kernel::transfer_kv_direct",
                                      "sgl_kernel::transfer_kv_per_layer_direct_pf_lf",
                                      "sgl_kernel::transfer_kv_all_layer_direct_lf_pf"}
           : std::vector<const char*>{"sgl_kernel::transfer_kv_per_layer_mla",
                                      "sgl_kernel::transfer_kv_per_layer_mla_pf_lf",
                                      "sgl_kernel::transfer_kv_all_layer_mla",
                                      "sgl_kernel::transfer_kv_all_layer_mla_lf_pf"})
    pools.kernels->require_c10_operator(op);

  const auto& config = cache.config();
  const bool swa = std::any_of(device.infos.begin(), device.infos.end(),
      [](const auto& info) { return info.pool_name == "swa"; });
  if (device.page_size != config.page_size || device.full_size != config.kv_slots ||
      swa != cache.has_swa() || (swa && device.swa_size != config.swa_kv_slots) ||
      config.mamba_slots > 0 || device.infos.empty())
    throw std::invalid_argument("HiCache descriptors disagree with the request allocator");
  if (!cache.tree() || cache.tree()->node_count() != 1 || cache.tree()->layer_done_counter())
    throw std::logic_error("HiCache must attach before request admission");
  CompressedHostStackPool stack;
  stack.infos = device.infos;
  stack.stage_layer_ids = device.stage_layer_ids;
  stack.start_layer = device.start_layer;
  stack.swa_page_size = device.swa_page_size;
  stack.device_full_size = device.full_size;
  stack.device_swa_size = device.swa_size;
  stack.packed_drafts = device.packed_drafts;
  stack.allocator = cache.hicache_allocator(CT::FULL);
  if (swa) stack.swa_allocator = cache.hicache_allocator(CT::SWA);
  const auto layout = memory.hicache_mem_layout;
  stack.resolve_transfer = [kernels = pools.kernels, direct, layout](const std::string&,
      I bytes, I page_slots, PagedTransferPolicy policy) -> PagedTransferBinder {
    if (!policy.page_aligned_only && page_slots > 0)
      policy.token_copy = make_paged_token_copy(kernels, page_slots, bytes);
    if (direct)
      return [kernels, policy](auto host, auto buffers) {
        auto binding = std::make_shared<L2PoolBinding>(
            *make_paged_direct_l2_binding(std::move(host), std::move(buffers), policy));
        binding->code_owner = kernels;
        return std::shared_ptr<const L2PoolBinding>(std::move(binding));
      };
    auto jit = make_mla_transfer_kernels(kernels, bytes, policy.slot_page_size, layout,
                                         true, false, true);
    return [kernels, policy, jit = std::move(jit)](auto host, auto buffers) {
      auto binding = std::make_shared<L2PoolBinding>(
          *make_paged_kernel_l2_binding(std::move(host), std::move(buffers), jit, policy));
      binding->code_owner = kernels;
      return std::shared_ptr<const L2PoolBinding>(std::move(binding));
    };
  };
  const auto& first = device.infos.front();
  const auto& sample = std::visit([](const auto& region) -> at::Tensor {
    if constexpr (std::is_same_v<std::decay_t<decltype(region)>, CheckpointBufferInfo>)
      return region.states.at(0).pages;
    else if constexpr (std::is_same_v<std::decay_t<decltype(region)>, MLABufferInfo>)
      throw std::invalid_argument("HiCache compressed pool has an MLA region");
    else return region.buffers.at(0);
  }, first.buffer_info);
  if (!sample.is_cuda()) throw std::invalid_argument("HiCache serving pools must be on CUDA");
  params.device = sample.device().index();
  params.page_size = device.page_size;
  params.layout = memory.hicache_mem_layout;
  params.io_backend = memory.hicache_io_backend;
  params.construction.sizing.host_size_gb = memory.hicache_size;
  params.construction.sizing.host_to_device_ratio = *memory.hicache_ratio;
  auto result = build_compressed_swa_stack(params, stack, *memory.hicache_ratio);
  cache.tree()->init_hicache(std::move(result.cache_controller), memory.hicache_write_policy);
  for (auto& sidecar : result.sidecars) cache.tree()->register_sidecar_pool(std::move(sidecar));
  if (device.register_layer_transfer_counter)
    device.register_layer_transfer_counter(cache.tree()->layer_done_counter());
  // Storage config: the compressed pool is MLA-style and rank-replicated; its
  // logical FULL anchor stores zero-byte presence pages.
  install_storage_config_generator(cache, memory, storage, device.kv_cache_dtype, true);
  attach_startup_storage(cache, memory, storage, std::move(startup));
}
}  // namespace

void attach_hicache(HybridPrefixCache& cache, HiCacheArguments& memory,
    HostStackParams params, const HiCacheDevicePools& pools,
    const std::function<double(double)>& world_min, const HiCacheStorageContext& storage) {
  if (!memory.enable_hierarchical_cache) return;
  if (pools.compressed) {
    attach_compressed_hicache(cache, memory, std::move(params), pools, storage);
    return;
  }
  if (memory.hicache_io_backend == "direct") {
    if (!pools.kernels) throw std::invalid_argument("HiCache direct transfers require a verified kernel package");
    for (const auto* op : {"sgl_kernel::transfer_kv_direct",
                          "sgl_kernel::transfer_kv_per_layer_direct_pf_lf",
                          "sgl_kernel::transfer_kv_all_layer_direct_lf_pf"})
      pools.kernels->require_c10_operator(op);
  }
  // MLA roots and index sidecars load through the C10 MLA copies.
  const bool index_sidecars = std::visit([](const auto& root) {
    if constexpr (std::is_same_v<std::decay_t<decltype(root)>, HiCacheMHADevicePool>)
      return root.pool && !root.pool->get_device_pool_infos().empty();
    else return false;
  }, pools.full);
  if (memory.hicache_io_backend == "kernel" &&
      (std::holds_alternative<HiCacheMLADevicePool>(pools.full) || index_sidecars)) {
    if (!pools.kernels) throw std::invalid_argument("HiCache MLA/index transfers require a verified kernel package");
    for (const auto* op : {"sgl_kernel::transfer_kv_per_layer_mla",
                          "sgl_kernel::transfer_kv_per_layer_mla_pf_lf",
                          "sgl_kernel::transfer_kv_all_layer_mla",
                          "sgl_kernel::transfer_kv_all_layer_mla_lf_pf"})
      pools.kernels->require_c10_operator(op);
  }
  auto inputs = describe_hicache_device_pools(pools, memory);
  const auto device = std::visit([](const auto& root) {
    if constexpr (std::is_same_v<std::decay_t<decltype(root)>, MHAHostStackPool>)
      return root.buffers.k_buffers.front().device();
    else return root.buffers.buffers.front().device();
  }, inputs.full);
  if (!device.is_cuda()) throw std::invalid_argument("HiCache serving pools must be on CUDA");
  params.device = device.index();
  params.page_size = std::visit([](const auto& root) -> I {
    if constexpr (std::is_same_v<std::decay_t<decltype(root)>, HiCacheMHADevicePool>)
      return root.pool->page_size();
    else return root.pool->descriptor().page_size;
  }, pools.full);
  attach_hicache(cache, memory, std::move(params), std::move(inputs.full),
      std::move(inputs.swa), std::move(inputs.state), world_min,
      inputs.register_layer_counter, storage, std::move(inputs.full_draft));
}

HostStackDeviceAllocator HybridPrefixCache::hicache_allocator(CT component) {
  if (component != CT::FULL && !(component == CT::SWA && swa_) &&
      !(component == CT::MAMBA && config_.mamba_slots > 0))
    throw std::invalid_argument("HiCache allocator component is absent from the cache");
  HostStackDeviceAllocator result;
  result.alloc = [this, component](I count) -> HostIndices {
    if (count < 0 || (component != CT::MAMBA && count % config_.page_size))
      throw std::invalid_argument("HiCache allocation is not a whole component page");
    if (component == CT::MAMBA) {
      // Only alloc(1) consumes an admission group.
      if (count == 1 && mamba_alloc_group_ && !mamba_alloc_group_->empty())
        return indices(std::vector<I>{*try_alloc_mamba()});
      if (count > static_cast<I>(free_mamba_.size())) return {};
      auto out = std::make_shared<const std::vector<I>>(free_mamba_.begin(), free_mamba_.begin() + count);
      free_mamba_.erase(free_mamba_.begin(), free_mamba_.begin() + count);
      return out;
    }
    if (swa_)
      return indices((component == CT::FULL ? swa_->full_attn_allocator() :
                                              swa_->swa_attn_allocator()).alloc(count));
    if (paged_) return indices(paged_->alloc(count));
    if (count > static_cast<I>(free_kv_.size())) return {};
    auto out = std::make_shared<const std::vector<I>>(free_kv_.begin(), free_kv_.begin() + count);
    free_kv_.erase(free_kv_.begin(), free_kv_.begin() + count);
    return out;
  };
  result.free = [this, component](HostIndices slots) {
    if (!slots) return;
    if (component == CT::MAMBA) {
      free_mamba_.insert(free_mamba_.end(), slots->begin(), slots->end());
    } else if (swa_) {
      // A pending load has not installed FULL->SWA mappings. Rollback frees
      // the independent subpool; commit_load_back publishes the mapping.
      (component == CT::FULL ? swa_->full_attn_allocator() :
                              swa_->swa_attn_allocator()).free(*slots);
    } else if (paged_) {
      paged_->free(*slots);
    } else {
      free_kv_.insert(free_kv_.end(), slots->begin(), slots->end());
    }
  };
  result.evict = [this, component](I count) {
    KVDemand demand;
    if (component == CT::FULL) demand.full_tokens = count;
    else if (component == CT::SWA) demand.window_tokens["swa"] = count;
    else demand.state_slots = count;
    tree_->evict_for_alloc(demand);
  };
  result.evict_host = [this, component](I count) { tree_->evict_host(count, component); };
  return result;
}

void attach_hicache(HybridPrefixCache& cache, const HostStackParams& params,
    FullHostStackPool root, const std::string& policy,
    std::optional<MHAHostStackPool> swa, std::optional<MambaHostStackPool> state,
    std::optional<MHAHostStackPool> full_draft) {
  const auto& config = cache.config();
  const auto capacity = std::visit([](const auto& pool) { return pool.device_capacity; }, root);
  if (params.page_size != config.page_size || capacity != config.kv_slots ||
      bool(swa) != cache.has_swa() || bool(state) != (config.mamba_slots > 0) ||
      (swa && swa->device_capacity != config.swa_kv_slots) ||
      (state && state->device_capacity != config.mamba_slots))
    throw std::invalid_argument("HiCache descriptors disagree with the request allocator");
  if (!cache.tree() || cache.tree()->node_count() != 1 || cache.tree()->layer_done_counter())
    throw std::logic_error("HiCache must attach before request admission");
  auto stack = std::visit([&](auto& full) -> StackBuildResult {
    full.allocator = cache.hicache_allocator(CT::FULL);
    if (state) {
      state->allocator = cache.hicache_allocator(CT::MAMBA);
      return build_hybrid_mamba_stack(params, full, *state);
    }
    if constexpr (std::is_same_v<std::decay_t<decltype(full)>, MHAHostStackPool>) {
      if (swa) {
        swa->allocator = cache.hicache_allocator(CT::SWA);
        return build_hybrid_swa_stack(params, full, *swa);
      }
    } else if (swa) {
      throw std::invalid_argument("HiCache MLA root requires its FULL stack strategy");
    }
    return build_kv_stack(params, full);
  }, root);
  if (full_draft) append_full_draft_sidecar(params, stack, *full_draft);
  cache.tree()->init_hicache(std::move(stack.cache_controller), policy);
  for (auto& sidecar : stack.sidecars)
    cache.tree()->register_sidecar_pool(std::move(sidecar));
}

void attach_hicache(HybridPrefixCache& cache, HiCacheArguments& memory,
    HostStackParams params, FullHostStackPool full,
    std::optional<MHAHostStackPool> swa, std::optional<MambaHostStackPool> state,
    const std::function<double(double)>& world_min,
    const std::function<void(LayerDoneCounter*)>& register_layer_counter,
    const HiCacheStorageContext& storage, std::optional<MHAHostStackPool> full_draft) {
  if (!memory.enable_hierarchical_cache) return;
  if (memory.hicache_host_memory_mode != "cache")
    throw std::runtime_error("HiCache buffer_only storage pipeline is not implemented");
  if (!memory.hicache_ratio)
    throw std::logic_error("HiCache argument defaults must resolve before pool attachment");
  if (memory.hicache_storage_backend) require_storage_scope(memory, state, storage);
  auto startup = parse_startup_storage(memory, storage, params);
  // Storage keys are anchored on the token KV view's logical dtype; MLA views
  // are rank-replicated.
  const bool is_mla_model = std::holds_alternative<MLAHostStackPool>(full);
  const auto kv_cache_dtype = std::visit([](const auto& root) -> std::optional<at::ScalarType> {
    if constexpr (std::is_same_v<std::decay_t<decltype(root)>, MHAHostStackPool>) {
      if (root.buffers.k_buffers.empty()) return std::nullopt;
      return root.buffers.k_buffers.front().scalar_type();
    } else return root.geometry.dtype;
  }, full);
  params.layout = memory.hicache_mem_layout;
  params.io_backend = memory.hicache_io_backend;
  params.construction.sizing.host_size_gb = memory.hicache_size;
  AutoSizeHiCache budget(true, memory.hicache_host_memory_fraction,
      *memory.hicache_ratio,
      [&] { return attachment_bytes(full, swa, state, full_draft, params.page_size); },
      params.construction.pages, params.construction.sample, world_min);
  params.construction.sizing.host_to_device_ratio = *memory.hicache_ratio;
  attach_hicache(cache, params, std::move(full), memory.hicache_write_policy,
                 std::move(swa), std::move(state), std::move(full_draft));
  if (register_layer_counter) register_layer_counter(cache.tree()->layer_done_counter());
  install_storage_config_generator(cache, memory, storage, kv_cache_dtype, is_mla_model);
  attach_startup_storage(cache, memory, storage, std::move(startup));
}
}  // namespace qvac_grid
