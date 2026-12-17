#pragma once

#include "qvac_grid/mem_cache/device_pool_info.h"

#include <functional>
#include <memory>
#include <optional>
#include <vector>
#include <variant>

namespace qvac_grid {
class PagedAttentionKvPool;
class MambaStatePool;
class DSATokenToKVPool;
class PackageKernels;
class LayerDoneCounter;

// The model's device pools as HiCache sees them. These references retain
// existing storage; they create no device allocation ledger.
struct HiCacheMHADevicePool {
  std::shared_ptr<PagedAttentionKvPool> pool;
  std::vector<int> layer_ids;  // stage-local transfer IDs, in physical pool order
  // MTP draft device pools: one-layer packed draft pools that follow the
  // target's FULL indices; transfer IDs follow the target's.
  std::vector<std::shared_ptr<PagedAttentionKvPool>> packed_drafts;
};
struct HiCacheMLADevicePool {
  std::shared_ptr<DSATokenToKVPool> pool;
  std::vector<int> layer_ids;  // stage-local IDs in physical KV order
  // Packable MTP draft device pools: one-layer NEXTN draft MLA/index pools on
  // the target's FULL indices, packed after the target's MLA rows and index
  // pages.
  std::vector<std::shared_ptr<DSATokenToKVPool>> packed_drafts;
};
struct HiCacheMambaDevicePool {
  std::shared_ptr<MambaStatePool> pool;
  std::vector<int> layer_ids;
  // Short-conv side-state routes: transfer layer each registered per-layer
  // side state waits for (its own model layer), in the pool's side-layer order.
  std::vector<int> side_layer_ids;
};
// Compressed pool family, assembled by its own stack strategy: a logical FULL
// anchor whose persistent payloads are the pool's compressed/SWA/checkpoint
// regions.
// Infos are the pool's get_device_pool_infos (owning views). The model pool
// keeps storage and its wait_layer_transfer; shared assembly owns policy.
struct HiCacheCompressedDevicePool {
  std::vector<DevicePoolInfo> infos;
  std::vector<std::int64_t> stage_layer_ids;  // global target layers
  std::int64_t start_layer = 0;
  std::int64_t page_size = 0, swa_page_size = 0;
  std::int64_t full_size = 0, swa_size = 0;  // device tokens: size_full, swa_size
  // The pool's logical KV dtype; storage keys are namespaced by it.
  std::optional<at::ScalarType> kv_cache_dtype;
  std::function<void(LayerDoneCounter*)> register_layer_transfer_counter;
  // Each packed MTP draft pool's get_device_pool_infos. Its SWA buffers ride
  // in the target SWA host pool.
  std::vector<std::vector<DevicePoolInfo>> packed_drafts;
};
struct HiCacheDevicePools {
  std::variant<HiCacheMHADevicePool, HiCacheMLADevicePool> full;
  std::optional<HiCacheMHADevicePool> swa;
  std::optional<HiCacheMambaDevicePool> state;
  std::shared_ptr<const PackageKernels> kernels;
  // When present this strategy alone assembles the stack; full/swa/state must
  // then be empty.
  std::optional<HiCacheCompressedDevicePool> compressed;
  // Sidecar draft mode: a separate draft KV payload with the FULL pool's token
  // indices, but its own geometry and transfer layers.
  std::shared_ptr<PagedAttentionKvPool> full_draft;
};
}  // namespace qvac_grid
