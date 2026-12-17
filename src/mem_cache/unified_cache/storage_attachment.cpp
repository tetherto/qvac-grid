#include "qvac_grid/mem_cache/unified_cache/storage_attachment.h"

#include <array>
#include <exception>
#include <iostream>

#include "qvac_grid/mem_cache/unified_cache/unified_tree_core.h"
#include "qvac_grid/mem_cache/unified_radix_cache.h"

namespace qvac_grid::unified_cache {

namespace {
constexpr std::array<const char*, 3> kPrefetchPolicies{"best_effort", "wait_complete", "timeout"};
constexpr std::array<const char*, 3> kWritePolicies{"write_back", "write_through",
                                                    "write_through_selective"};

template <std::size_t N>
bool contains(const std::array<const char*, N>& values, const std::string& value) {
  for (const auto* v : values)
    if (value == v) return true;
  return false;
}

template <std::size_t N>
std::string python_list(const std::array<const char*, N>& values) {
  std::string out = "[";
  for (std::size_t i = 0; i < N; ++i) out += (i ? ", '" : "'") + std::string(values[i]) + "'";
  return out + "]";
}
}  // namespace

std::optional<std::string> StorageAttachment::validate_policies(
    const std::optional<std::string>& prefetch_policy, const std::optional<std::string>& write_policy) {
  if (prefetch_policy && !contains(kPrefetchPolicies, *prefetch_policy))
    return "Invalid hicache_storage_prefetch_policy: '" + *prefetch_policy + "'. Expected one of " +
           python_list(kPrefetchPolicies) + ".";
  if (write_policy && !contains(kWritePolicies, *write_policy))
    return "Invalid hicache_write_policy: '" + *write_policy + "'. Expected one of " +
           python_list(kWritePolicies) + ".";
  return std::nullopt;
}

void StorageAttachment::apply_policies(const std::optional<std::string>& prefetch_policy,
                                       const std::optional<std::string>& write_policy) {
  if (prefetch_policy) {
    cache_.storage_runtime_config_.prefetch_stop_policy = *prefetch_policy;
    std::cerr << "HiCache: Set hicache_storage_prefetch_policy to " << *prefetch_policy << '\n';
  }
  if (write_policy) {
    cache_.set_write_policy(*write_policy);
    std::cerr << "HiCache: Set hicache_write_policy to " << *write_policy << '\n';
  }
}

std::pair<bool, std::string> StorageAttachment::attach(
    const std::string& storage_backend, const std::optional<std::string>& extra_config_json,
    const std::optional<std::string>& served_model_name, const std::optional<std::string>& prefetch_policy,
    const std::optional<std::string>& write_policy) {
  if (auto invalid = validate_policies(prefetch_policy, write_policy)) return {false, *invalid};
  auto* controller = cache_.cache_controller_ ? cache_.cache_controller_->storage() : nullptr;
  if (!controller)
    return {false,
            "HiCache is not initialized (no cache controller); launch with "
            "--enable-hierarchical-cache to attach a backend."};
  // Write-back can retain auxiliary host rows without FULL, or backed
  // descendants below an unbacked FULL ancestor: invalid under write-through.
  if (cache_.tree_core_->is_write_back &&
      (write_policy == "write_through" || write_policy == "write_through_selective") &&
      !cache_.tree_core_->is_write_through_compatible())
    return {false,
            "Cannot switch HiCache from write_back to write_through while the cache has host data "
            "without its FULL prefix. Flush the cache before changing the write policy."};
  if (cache_.enable_storage_) {
    const auto current = controller->storage_backend_type().value_or("");
    if (current != storage_backend)
      return {false, "HiCache storage backend is already enabled with backend '" + current +
                         "'. Cannot attach different backend '" + storage_backend + "'. Detach first."};
    // Same backend: the request degenerates to a policy update.
    apply_policies(prefetch_policy, write_policy);
    return {true, "HiCache storage backend already enabled with same backend; policies updated."};
  }
  std::cerr << "HiCache: Attaching HiCache storage backend: " << storage_backend << '\n';
  StorageBackendExtraConfig parsed;
  try {
    parsed = parse_storage_backend_extra_config(extra_config_json);
  } catch (const std::exception& error) {
    return {false, "Failed to parse storage_backend_extra_config_json '" +
                       extra_config_json.value_or("None") + "': " + error.what()};
  }
  const auto original_policy = cache_.storage_runtime_config_.prefetch_stop_policy;
  const auto original_write_back = cache_.tree_core_->is_write_back;
  const auto original_threshold = cache_.tree_core_->write_through_threshold;
  try {
    // New workers must see the requested policy from their first operation.
    apply_policies(prefetch_policy, write_policy);
    controller->attach_storage_backend(storage_backend, parsed.prefetch_threshold, served_model_name,
                                       std::move(parsed.extra_config));
  } catch (const std::exception& error) {
    cache_.storage_runtime_config_.prefetch_stop_policy = original_policy;
    cache_.tree_core_->is_write_back = original_write_back;
    cache_.tree_core_->write_through_threshold = original_threshold;
    std::cerr << "HiCache: Failed to attach storage backend '" << storage_backend
              << "': " << error.what() << '\n';
    return {false, "Failed to attach storage backend '" + storage_backend + "': " + error.what()};
  }
  UnifiedRadixCache::StorageRuntimeConfig config;
  config.prefetch_threshold = parsed.prefetch_threshold;
  config.prefetch_timeout_base = parsed.prefetch_timeout_base;
  config.prefetch_timeout_per_ki_token = parsed.prefetch_timeout_per_ki_token;
  config.hicache_storage_pass_prefix_keys = parsed.hicache_storage_pass_prefix_keys;
  config.enable_storage = true;
  config.prefetch_stop_policy = cache_.storage_runtime_config_.prefetch_stop_policy;
  cache_.apply_storage_runtime_config(config);
  return {true, "Attached HiCache storage backend successfully."};
}

std::pair<bool, std::string> StorageAttachment::detach() {
  auto* controller = cache_.cache_controller_ ? cache_.cache_controller_->storage() : nullptr;
  if (!controller) return {false, "HiCache storage backend is not initialized."};
  try {
    cache_.drain_storage_control_queues_local();
    // Idempotent: a previous partial detach may have left state behind.
    controller->detach_storage_backend();
  } catch (const std::exception& error) {
    // The controller throws while its threads are alive: keep ongoing_*
    // so a retry can still match their acknowledgements.
    std::cerr << "HiCache: Failed to detach storage backend: " << error.what() << '\n';
    return {false, std::string("Failed to detach HiCache storage backend: ") + error.what()};
  }
  try {
    release_pending_storage_ops();
    cache_.drain_storage_control_queues_local();
  } catch (const std::exception& error) {
    std::cerr << "HiCache: Failed post-detach cleanup of storage bookkeeping: " << error.what() << '\n';
  }
  cache_.enable_storage_ = false;
  cache_.tree_core_->enable_storage = false;
  cache_.storage_runtime_config_.enable_storage = false;
  return {true, "Detached HiCache storage backend successfully."};
}

void StorageAttachment::shutdown() {
  try {
    if (cache_.enable_storage_) detach();
  } catch (const std::exception& error) {
    std::cerr << "HiCache: Failed to detach storage backend on process shutdown: " << error.what() << '\n';
  }
}

bool StorageAttachment::clear() {
  auto* controller = cache_.cache_controller_ ? cache_.cache_controller_->storage() : nullptr;
  bool ok = false;
  try {
    ok = controller && controller->clear_storage_backend();
  } catch (const std::exception& error) {
    std::cerr << "HiCache: Failed to clear hierarchical cache storage backend: " << error.what() << '\n';
    return false;
  }
  if (ok) std::cerr << "HiCache: Hierarchical cache storage backend cleared successfully!\n";
  return ok;
}

// A safety net (the scheduler refuses a detach unless nothing is in flight),
// for the exit path: no cross-rank barrier, and only a prefetch's completed
// prefix is freed (the IO worker owns and frees the tail).
void StorageAttachment::release_pending_storage_ops() {
  auto& cache = cache_;
  auto* controller = cache.cache_controller_->storage();
  std::vector<CacheRequestHandle> handles;
  for (const auto& [handle, info] : cache.ongoing_prefetch_) handles.push_back(handle);
  for (const auto& handle : handles) {
    auto* info = cache.find_prefetch(handle);
    if (!info) continue;
    try {
      if (!info->host_indices) {
        cache.revoke_pending_prefetch(handle);
        continue;
      }
      const auto completed = controller->terminate_prefetch(*info->operation).first;
      std::vector<PoolTransfer> extra;
      if (info->operation->pool_transfers_done)
        for (const auto& [ct, transfers] : info->comp_xfers)
          extra.insert(extra.end(), transfers.begin(), transfers.end());
      auto prefix = std::make_shared<const std::vector<std::int64_t>>(
          info->host_indices->begin(),
          info->host_indices->begin() +
              static_cast<std::ptrdiff_t>(std::min<std::size_t>(static_cast<std::size_t>(completed),
                                                                 info->host_indices->size())));
      cache.retire_ongoing_prefetch(handle, std::move(prefix),
                                    info->operation->pool_transfers_done ? &extra : nullptr);
    } catch (const std::exception& error) {
      std::cerr << "HiCache: Failed to release pending prefetch " << handle.rid << ": " << error.what()
                << '\n';
      if (cache.find_prefetch(handle)) (void)cache.take_prefetch(handle);
    }
  }
  for (auto it = cache.ongoing_backup_.begin(); it != cache.ongoing_backup_.end();) {
    const auto entry = it->second;
    it = cache.ongoing_backup_.erase(it);
    try {
      cache.tree_core_->dec_host_lock_ref(entry.node, entry.host_lock);
    } catch (const std::exception& error) {
      std::cerr << "HiCache: Failed to release host lock for a backup op: " << error.what() << '\n';
    }
  }
  cache.prefetch_loaded_tokens_by_reqid_.clear();
  cache.prefetch_loaded_storage_start_by_reqid_.clear();
  cache.storage_prefetch_retries_.clear();
  cache.storage_prefetch_wait_.clear();
}

}  // namespace qvac_grid::unified_cache
