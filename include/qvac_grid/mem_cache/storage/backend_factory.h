#pragma once

// Only the `file` backend is implemented. The other registered backends and
// `dynamic` (a Python class named in the extra config) reject by name; unknown
// names reject with the list of registered backends. The test-only
// failure-injector wrapper is not implemented and rejects when its environment
// variables are set.

#include <memory>
#include <string>
#include <vector>

#include "qvac_grid/mem_cache/hicache_storage.h"

namespace qvac_grid {

class StorageBackendFactory {
 public:
  // In registration order.
  [[nodiscard]] static const std::vector<std::string>& registered_backends();
  [[nodiscard]] static std::unique_ptr<HiCacheStorage> create_backend(
      const std::string& backend_name, const HiCacheStorageConfig& storage_config,
      std::shared_ptr<HostKVCache> mem_pool_host);
};

}  // namespace qvac_grid
