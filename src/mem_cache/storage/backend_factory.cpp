#include "qvac_grid/mem_cache/storage/backend_factory.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace qvac_grid {
namespace {

bool env_set(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr && *value != '\0';
}

// These behavior settings come from the extra-config flag only; setting one in
// the environment is rejected instead of silently ignored.
void reject_behavior_environment() {
  static constexpr std::pair<const char*, const char*> kFileEnv[] = {
      {"SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE", "max_size"},
      {"SGLANG_HICACHE_FILE_BACKEND_EVICTION_RATIO", "eviction_ratio"},
      {"SGLANG_HICACHE_FILE_BACKEND_MIN_FREE_SPACE", "min_free_space"},
      {"SGLANG_HICACHE_FILE_BACKEND_ENABLE_METADATA_CACHE", "enable_metadata_cache"},
      {"SGLANG_HICACHE_FILE_BACKEND_METADATA_TTL", "metadata_ttl"}};
  for (const auto& [env, key] : kFileEnv)
    if (env_set(env))
      throw std::invalid_argument(std::string(env) +
                                  " is not supported; set the --hicache-storage-backend-extra-config "
                                  "key \"" + key + "\" instead");
}

}  // namespace

const std::vector<std::string>& StorageBackendFactory::registered_backends() {
  static const std::vector<std::string> names{
      "file", "fast_file", "sim", "nixl", "mooncake", "npu_memcache", "hf3fs",
      "aibrix", "eic", "simm", "mori", "shm", "tensorcast", "seaweedfs"};
  return names;
}

std::unique_ptr<HiCacheStorage> StorageBackendFactory::create_backend(
    const std::string& backend_name, const HiCacheStorageConfig& storage_config,
    std::shared_ptr<HostKVCache> mem_pool_host) {
  if (env_set("SGLANG_TEST_HICACHE_BACKEND_RANDOM_DELAY") ||
      env_set("SGLANG_TEST_HICACHE_BACKEND_RANDOM_FAILURE"))
    throw std::invalid_argument("The HiCache storage failure injector is not implemented");
  const auto& names = registered_backends();
  if (backend_name == "file") {
    reject_behavior_environment();
    auto backend = std::make_unique<HiCacheFile>(storage_config, std::string{});
    (void)mem_pool_host;  // `file` is constructed from the storage config alone.
    return backend;
  }
  if (std::find(names.begin(), names.end(), backend_name) != names.end() ||
      backend_name == "dynamic")
    throw std::invalid_argument("HiCache storage backend is not implemented: " + backend_name);
  std::string listed = "[";
  for (std::size_t i = 0; i < names.size(); ++i) listed += (i ? ", '" : "'") + names[i] + "'";
  throw std::invalid_argument("Unknown storage backend '" + backend_name +
                              "'. Registered backends: " + listed + "]. ");
}

}  // namespace qvac_grid
