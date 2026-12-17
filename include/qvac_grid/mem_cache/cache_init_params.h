#pragma once

// Cache construction parameters, restricted to what the unified radix cache's
// tree core and components read. Pools, allocators and process groups are not
// here: the cache frees slots into, and reads available sizes from, its
// UnifiedRadixCache::AllocatorPort instead. Eviction policy is LRU (the only
// one implemented), so eviction_policy is not a field.

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "qvac_grid/mem_cache/unified_cache/component_type.h"

namespace qvac_grid {

struct CacheInitParams {
  // The tree page.
  std::int64_t page_size = 1;
  // The tree components (the ids of the tree slots), in drive order: FULL,
  // then SWA for a hybrid sliding-window model, then MAMBA for a hybrid SSM
  // model.
  std::vector<unified_cache::ComponentType> tree_components;
  // The SWA layers' window, required with SWA.
  std::optional<std::int64_t> sliding_window_size;
  // The resolved server mamba cache chunk size (max(FLA chunk, page_size)),
  // required with MAMBA.
  std::int64_t mamba_cache_chunk_size = 0;
  // Derived path cap; -1 preserves P until target checkpoint policy is
  // selected.
  std::int64_t mamba_max_states_per_path = -1;
  // A disabled UnifiedRadixCache keeps the component lifecycle but no prefixes.
  bool disable = false;
  // Derived runtime_context.host_only_mamba_checkpoint(), not a CLI knob.
  bool host_only_mamba_checkpoint = false;
  // Resolved tree-slot host-pool name; an unnamed window defaults to swa.
  std::string swa_host_pool_name = "swa";
};

}  // namespace qvac_grid
