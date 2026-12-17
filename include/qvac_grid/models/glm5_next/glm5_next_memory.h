#pragma once

#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include "qvac_grid/models/glm5_next/glm5_next_config.h"
#include "qvac_grid/models/glm5_next/glm5_next_runtime_config.h"
#include "qvac_grid/mem_cache/kv_cache_configurator.h"

namespace qvac_grid {
// Model-owned config -> DSA pool and KDA state layout. The shared
// configurator and runner resolve token/request capacities later.
DsaKvPoolDescriptor glm5_next_dsa_pool_descriptor(const Glm5NextConfig&,
    std::int64_t page_size, std::int64_t tail_extra_slots = 0, bool is_nextn = false);
// Geometry/pricing only. Physical pools are constructed after the complete
// target and vision weights are resident and the shared profiler has run.
ModelMemoryLayout glm5_next_memory_layout(const Glm5NextConfig&,
    const Glm5NextRuntimeConfig&, std::int64_t tail_extra_slots = 0);
KvCacheConfiguratorOptions glm5_next_cache_options(const Glm5NextConfig&,
    const Glm5NextRuntimeConfig&, const ModelRuntimeContext&, double gpu_memory_mib);
}  // namespace qvac_grid
