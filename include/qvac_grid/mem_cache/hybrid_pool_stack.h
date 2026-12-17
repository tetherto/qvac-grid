#pragma once

#include "qvac_grid/managers/hicache_controller.h"
#include "qvac_grid/mem_cache/host_pool_transfer.h"
#include "qvac_grid/mem_cache/hybrid_pool_assembler.h"
#include "qvac_grid/mem_cache/hicache_auto_size.h"
#include "qvac_grid/mem_cache/unified_cache/component_type.h"

namespace qvac_grid {

using HostLayerMapping = std::map<int, int>;

// Captured device-pool inputs to the hybrid pool assembler. These callbacks
// bind existing allocators; the stack never creates a device allocation ledger.
struct HostStackDeviceAllocator {
  std::function<HostIndices(std::int64_t)> alloc;
  std::function<void(HostIndices)> free;
  std::function<void(std::int64_t)> evict;
  std::function<void(std::int64_t)> evict_host;
  std::function<at::Tensor(const at::Tensor&)> translate;
};

// Index payloads borrow the root's FULL indices and page count. Their compact
// physical layers need not cover every KV layer. KEY_ROWS compressed keys (the
// QSA indexer) move whole full-KV pages through a paged host pool; other key
// layouts use the DSA indexer host pool.
struct IndexHostStackPool {
  std::string name;
  LayerTransferBufferInfo buffers;
  HostLayerMapping layer_mapping;  // stage-local ID -> device layer ID
  IndexHostGeometry geometry{0, 0};
  std::function<std::shared_ptr<const L2PoolBinding>(
      std::shared_ptr<DSAIndexerPoolHost>, LayerTransferBufferInfo)> make_transfer;
  bool key_rows = false;
  std::int64_t key_page_bytes = 0;  // KEY_ROWS: bytes of one full-KV page of keys
  std::function<std::shared_ptr<const L2PoolBinding>(
      std::shared_ptr<PagedHostPool>, LayerTransferBufferInfo)> make_paged_transfer;
};

struct MHAHostStackPool {
  MHATransferBufferInfo buffers;
  std::vector<MHATransferBufferInfo> packed_drafts;
  HostLayerMapping layer_mapping;  // stage-local transfer ID -> local pool layer
  std::int64_t device_capacity = 0;
  std::int64_t host_capacity_bytes = 0;  // target pool's resolved sizing bytes
  HostStackDeviceAllocator allocator;
  // Resolved by backend/package selection before assembly, never a fallback.
  std::function<std::shared_ptr<const L2PoolBinding>(
      std::shared_ptr<MHATokenToKVPoolHost>, MHATransferBufferInfo)> make_transfer;
  // Pools the hybrid KV pool declares beside its full KV.
  std::vector<IndexHostStackPool> sidecars;
};

struct MambaHostStackPool {
  MambaStateBufferInfo buffers;
  std::vector<MambaStateBufferInfo> packed_drafts;
  std::vector<int> layer_ids;  // physical layer axis, global layer IDs
  int start_layer = 0;
  std::int64_t device_capacity = 0;
  std::int64_t host_capacity_bytes = 0;
  HostStackDeviceAllocator allocator;
  std::function<std::shared_ptr<const L2PoolBinding>(
      std::shared_ptr<MambaPoolHost>)> make_transfer;
};

struct MLAHostStackPool {
  LayerTransferBufferInfo buffers;  // target followed by packed draft views
  HostLayerMapping layer_mapping;  // target stage-local ID -> device layer ID
  MLAHostGeometry geometry{0, 0, at::kBFloat16};
  std::int64_t device_capacity = 0;
  std::int64_t host_capacity_bytes = 0;  // target KV and index sizing bytes
  // Preserve draft-pool boundaries for integer draft-byte scaling; the compact
  // transfer-layer map alone cannot recover multi-layer draft pools.
  std::vector<HiCacheDraftByteView> packed_draft_sizing;
  HostStackDeviceAllocator allocator;
  std::vector<IndexHostStackPool> sidecars;
  std::function<std::shared_ptr<const L2PoolBinding>(
      std::shared_ptr<MLATokenToKVPoolHost>, LayerTransferBufferInfo)> make_transfer;
};

using FullHostStackPool = std::variant<MHAHostStackPool, MLAHostStackPool>;

// Compressed stack inputs, without model names: regions are the pool's
// get_device_pool_infos; entry policy follows their typed infos, index sources
// and compression ratios. Transfer binders are resolved for every region before
// any host mapping is allocated.
using PagedTransferBinder = std::function<std::shared_ptr<const L2PoolBinding>(
    std::shared_ptr<PagedHostPool>, LayerTransferBufferInfo)>;
struct CompressedHostStackPool {
  std::vector<DevicePoolInfo> infos;
  std::vector<std::int64_t> stage_layer_ids;
  std::int64_t start_layer = 0, swa_page_size = 0;
  std::int64_t device_full_size = 0, device_swa_size = 0;  // tokens
  HostStackDeviceAllocator allocator, swa_allocator;
  // Packed MTP draft pools' infos; only their SWA buffers are packed, after the
  // target SWA layers.
  std::vector<std::vector<DevicePoolInfo>> packed_drafts;
  // (region name, row bytes, native page slots, policy) -> binder.
  std::function<PagedTransferBinder(const std::string&, std::int64_t, std::int64_t,
                                    PagedTransferPolicy)> resolve_transfer;
};

struct HostStackParams {
  HostPoolConstruction construction;
  std::int64_t page_size = 1;
  std::string layout;
  std::string io_backend;
  c10::DeviceIndex device = 0;
  // The controller's storage sync group factory.
  StorageSyncGroupFactory make_storage_sync_group;
};

// Destruction order drains controller streams before releasing host storage.
// This result is attached to the existing tree, not a second cache.
struct StackBuildResult {
  std::shared_ptr<HostPoolGroup> host_pool_group;
  std::map<unified_cache::ComponentType, std::shared_ptr<HostKVCache>> component_host_pools;
  bool loads_state_layer_wise = false;
  int transfer_layer_id_max = 0;
  std::vector<SidecarPoolSpec> sidecars;
  std::unique_ptr<HybridCacheController> cache_controller;
};

HostLayerMapping with_packed_draft_layer_mapping(HostLayerMapping mapping,
    int transfer_layer_start, int target_device_layer_num, int draft_layer_num);

StackBuildResult build_kv_stack(const HostStackParams&, const MHAHostStackPool&);
StackBuildResult build_kv_stack(const HostStackParams&, const MLAHostStackPool&);
StackBuildResult build_hybrid_swa_stack(const HostStackParams&,
    const MHAHostStackPool& full, const MHAHostStackPool& swa);
StackBuildResult build_hybrid_mamba_stack(const HostStackParams&,
    const FullHostStackPool& full, const MambaHostStackPool& state);
void append_full_draft_sidecar(const HostStackParams&, StackBuildResult&,
    const MHAHostStackPool&);
// Builds the compressed stack: logical FULL anchor, paged SWA, FULL-indexed
// paged regions and SWA-indexed checkpoints. Host pages scale the device pages
// by the resolved --hicache-ratio.
StackBuildResult build_compressed_swa_stack(const HostStackParams&,
    const CompressedHostStackPool&, double hicache_ratio);

}  // namespace qvac_grid
