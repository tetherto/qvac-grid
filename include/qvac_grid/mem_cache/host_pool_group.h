#pragma once

// Host pool groups: the CPU-tier allocation boundary.
#include "qvac_grid/mem_cache/host_pool.h"

namespace qvac_grid {

struct HiCacheDevicePool;

enum class PoolHitPolicy { AllPages, TrailingPages, BlockGroups };

// A sidecar payload borrows a real pool's transfer indices; it does not own an
// independent allocation lifetime.
struct SidecarPoolSpec {
  std::string pool_name;
  std::string indices_from_pool;
  PoolHitPolicy hit_policy = PoolHitPolicy::AllPages;
};

struct PoolTransfer {
  std::string name;
  HostIndices host_indices;
  HostIndices device_indices;
  std::optional<std::string> indices_from_pool;
  std::optional<std::vector<std::string>> keys = {};
  PoolHitPolicy hit_policy = PoolHitPolicy::AllPages;
  // Tree geometry only, not a DMA allocation owner.
  std::optional<std::vector<std::uint64_t>> nodes_to_load = {};
};

std::optional<PoolTransfer> merge_source_transfers(
    std::span<const PoolTransfer> transfers, const std::string& pool);

struct PoolEntry {
  std::string name;
  std::shared_ptr<HostKVCache> host_pool;
  bool is_primary_index_anchor = false;
  std::function<void(std::int64_t)> host_evict_fn;
  std::shared_ptr<const HiCacheDevicePool> device_pool = {};
};

// Scheduler-owned. Only individual pool ledgers are thread safe; callers
// serialize group entry changes and transfer transactions.
class HostPoolGroup {
 public:
  explicit HostPoolGroup(std::vector<PoolEntry> entries);
  void add_entry(PoolEntry entry);
  PoolEntry& get_entry(const std::optional<std::string>& name = {});
  const PoolEntry& get_entry(const std::optional<std::string>& name = {}) const;
  HostIndices alloc(std::int64_t need_size, const std::optional<std::string>& pool = {},
                    const std::function<void(std::int64_t)>& reclaim = {});
  std::int64_t free(HostIndices indices, const std::optional<std::string>& pool = {});
  std::int64_t available_size(const std::optional<std::string>& pool = {}) const;
  void clear();
  const std::vector<PoolEntry>& entries() const { return entries_; }

  // False: nothing to resolve, or a host allocation failed. Existing
  // allocations are never rolled back; only allocations made here are released,
  // even if cleanup throws.
  bool resolve_host_transfers(std::span<PoolTransfer> transfers,
                             HostIndices primary_device_indices = {},
                             HostIndices primary_host_indices = {});
  // Invoke only after the controller's transfer acknowledgement.
  std::int64_t release_transfers(std::span<const PoolTransfer> transfers);

  class LayoutLease {
   public:
    explicit LayoutLease(const HostPoolGroup& group);
    ~LayoutLease();
    LayoutLease(const LayoutLease&) = delete;
    LayoutLease& operator=(const LayoutLease&) = delete;
   private:
    std::vector<std::shared_ptr<SharedPageEnvelopeHostBacking>> domains_;
  };
  LayoutLease layout_lease() const { return LayoutLease(*this); }

 private:
  std::vector<PoolEntry> entries_;
  std::map<std::string, std::size_t> entry_map_;
  std::size_t anchor_ = 0;
};

}  // namespace qvac_grid
