#pragma once

// The storage-backend lifecycle of a UnifiedRadixCache (runtime attach,
// detach, shutdown and clear). The cache owns one from init_hicache; the
// scheduler guarantees no running or queued request around attach/detach.
// apply_runtime_config stays UnifiedRadixCache::apply_storage_runtime_config
// (the single storage-enable point, shared with the startup attach).
//
// Not implemented: buffer_only host memory and the kv-cache-sharding check
// (both rejected at startup), the storage metrics collector.

#include <optional>
#include <string>
#include <utility>

namespace qvac_grid {
class UnifiedRadixCache;
}

namespace qvac_grid::unified_cache {

class StorageAttachment {
 public:
  explicit StorageAttachment(UnifiedRadixCache& cache) : cache_(cache) {}

  // Attach: validate first (a rejected request has no side effects); the same
  // backend degenerates to a policy update; policies roll back if the
  // controller attach fails.
  std::pair<bool, std::string> attach(const std::string& storage_backend,
                                      const std::optional<std::string>& extra_config_json,
                                      const std::optional<std::string>& served_model_name,
                                      const std::optional<std::string>& prefetch_policy,
                                      const std::optional<std::string>& write_policy);
  // Detach: drain while bookkeeping is intact, stop the workers, release
  // still-tracked operations, drain again.
  std::pair<bool, std::string> detach();
  // Shutdown: best-effort detach at process exit.
  void shutdown();
  // Clear: drop everything the backend stored, keeping it attached.
  bool clear();

  // Checks the prefetch and write policies: the rejection reason, or nullopt.
  static std::optional<std::string> validate_policies(const std::optional<std::string>& prefetch_policy,
                                                      const std::optional<std::string>& write_policy);

 private:
  void apply_policies(const std::optional<std::string>& prefetch_policy,
                      const std::optional<std::string>& write_policy);
  void release_pending_storage_ops();

  UnifiedRadixCache& cache_;
};

}  // namespace qvac_grid::unified_cache
