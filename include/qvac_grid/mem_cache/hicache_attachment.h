#pragma once

#include "qvac_grid/mem_cache/hybrid_pool_stack.h"
#include "qvac_grid/entrypoints/arg_groups/hicache.h"
#include "qvac_grid/mem_cache/hicache_device_pools.h"

namespace qvac_grid {
class HybridPrefixCache;

// Descriptor selection for the hybrid pool assembler. Factory resolution
// happens before any host mapping is allocated. Pool consumers bind only after
// the resulting controller has attached to the cache.
struct HiCacheStackInputs {
  FullHostStackPool full;
  std::optional<MHAHostStackPool> swa;
  std::optional<MambaHostStackPool> state;
  std::function<void(LayerDoneCounter*)> register_layer_counter;
  std::optional<MHAHostStackPool> full_draft;
};
HiCacheStackInputs describe_hicache_device_pools(
    const HiCacheDevicePools&, const HiCacheArguments&);

// HiCache storage inputs: what the storage config generation reads besides the
// pools, and the storage workers' group factory (empty at TP1).
struct HiCacheStorageContext {
  std::string served_model_name;                 // resolved --served-model-name
  std::optional<std::string> file_storage_path;  // --file-storage-path
  std::int64_t tp_rank = 0, tp_size = 1;
  bool enable_storage_metrics = false;           // --enable-metrics
  StorageSyncGroupFactory make_sync_group;
};

void attach_hicache(HybridPrefixCache&, HiCacheArguments&, HostStackParams,
    const HiCacheDevicePools&, const std::function<double(double)>& world_min = {},
    const HiCacheStorageContext& storage = {});

// Descriptors borrow production tensors and resolved transfer factories; the
// existing request allocator supplies all device indices. The tree retains the
// stack.
void attach_hicache(HybridPrefixCache&, const HostStackParams&, FullHostStackPool,
    const std::string& write_policy, std::optional<MHAHostStackPool> swa = {},
    std::optional<MambaHostStackPool> state = {},
    std::optional<MHAHostStackPool> full_draft = {});

// Attaches the hybrid pool stack inside an AutoSizeHiCache scope. Arguments
// are already resolved. Construction carries the platform sampler/allocator
// and optional PP fixed-size MIN; world_min is the single pre-construction
// world CPU MIN. Registration applies the stack result and binds existing
// pool consumers to the tree's counter. An empty callback is allowed for
// producers without layer-wise consumers. With --hicache-storage-backend the
// controller then attaches the backend and the tree applies its runtime config.
void attach_hicache(HybridPrefixCache&, HiCacheArguments&, HostStackParams,
    FullHostStackPool, std::optional<MHAHostStackPool> swa = {},
    std::optional<MambaHostStackPool> state = {},
    const std::function<double(double)>& world_min = {},
    const std::function<void(LayerDoneCounter*)>& register_layer_counter = {},
    const HiCacheStorageContext& storage = {},
    std::optional<MHAHostStackPool> full_draft = {});
}  // namespace qvac_grid
