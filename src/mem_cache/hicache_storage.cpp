#include "qvac_grid/mem_cache/hicache_storage.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

#include "qvac_grid/mem_cache/storage/lru_file_evictor.h"

namespace qvac_grid {
namespace {

constexpr const char* kKvPool = "kv";
constexpr const char* kMambaPool = "mamba";

const json::Value* extra_get(const std::optional<StorageExtraConfig>& extra, const char* key) {
  if (!extra) return nullptr;
  const auto it = extra->find(key);
  return it == extra->end() || it->second.is_null() ? nullptr : &it->second;
}

// Python truthiness of a JSON value.
bool truthy(const json::Value& value) {
  if (value.is_null()) return false;
  if (value.is_boolean()) return value.boolean();
  if (value.is_number()) return value.number() != 0.0;
  if (value.is_string()) return !value.string().empty();
  if (value.is_array()) return !value.array().empty();
  return !value.object().empty();
}

double to_float(const json::Value& value, const char* what) {
  if (value.is_boolean()) return value.boolean() ? 1.0 : 0.0;
  if (value.is_number()) return value.number();
  if (value.is_string()) {
    const auto& text = value.string();
    char* end = nullptr;
    const double parsed = std::strtod(text.c_str(), &end);
    if (end != text.c_str() && std::all_of(static_cast<const char*>(end), text.c_str() + text.size(), [](char c) {
          return c == ' ' || (c >= '\t' && c <= '\r');
        }) && text.find_first_of("xXpP") == std::string::npos)
      return parsed;
  }
  throw std::invalid_argument(std::string("HiCacheFile: invalid ") + what);
}

std::string join(const std::string& dir, const std::string& name) { return dir + "/" + name; }

std::string random_hex() {
  thread_local std::mt19937_64 rng{std::random_device{}()};
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(32, '0');
  for (std::size_t i = 0; i < out.size(); i += 16) {
    auto bits = rng();
    for (std::size_t j = 0; j < 16; ++j, bits >>= 4) out[i + j] = kHex[bits & 15];
  }
  return out;
}

bool path_exists(const std::string& path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0;
}

bool is_regular_file(const std::string& path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

}  // namespace

void HiCacheStorageConfig::validate() const {
  if (dcp_size < 1 || dcp_rank < 0 || dcp_rank >= dcp_size)
    throw std::invalid_argument("Invalid DCP size or rank for HiCache storage.");
  if (dcp_size == 1) return;
  if (!is_mla_model)
    throw std::invalid_argument("DCP storage shard identity currently requires MLA.");
  if (tp_size % dcp_size != 0 || tp_rank < 0 || tp_rank >= tp_size ||
      tp_rank % dcp_size != dcp_rank)
    throw std::invalid_argument("DCP storage requires contiguous DCP groups within TP.");
  if (!logical_page_size || *logical_page_size <= 0 || *logical_page_size % dcp_size != 0)
    throw std::invalid_argument("DCP storage requires a DCP-aligned logical page size.");
}

std::int64_t l3_page_span(const HostKVCache& host_pool) { return host_pool.logical_page_size(); }

std::map<std::string, std::int64_t> count_pool_hits(const PoolIoResults& results) {
  std::map<std::string, std::int64_t> counts;
  for (const auto& [name, rs] : results)
    counts[name] = std::find(rs.begin(), rs.end(), false) - rs.begin();
  return counts;
}

void HiCacheStorage::register_mem_pool_host(std::shared_ptr<HostKVCache> mem_pool_host) {
  mem_pool_host_ = std::move(mem_pool_host);
}

void HiCacheStorage::register_mem_host_pool_v2(std::shared_ptr<HostKVCache> host_pool,
                                               const std::string& host_pool_name) {
  registered_pools_[host_pool_name] = std::move(host_pool);
}

PoolTransferResult HiCacheStorage::batch_exists_v2(const std::vector<std::string>&,
                                                   const std::vector<PoolTransfer>*,
                                                   const HiCacheStorageExtraInfo*) {
  throw std::logic_error("HiCacheStorage::batch_exists_v2 is not implemented");
}
PoolIoResults HiCacheStorage::batch_get_v2(const std::vector<PoolTransfer>&,
                                           const HiCacheStorageExtraInfo*) {
  throw std::logic_error("HiCacheStorage::batch_get_v2 is not implemented");
}
PoolIoResults HiCacheStorage::batch_set_v2(const std::vector<PoolTransfer>&,
                                           const HiCacheStorageExtraInfo*) {
  throw std::logic_error("HiCacheStorage::batch_set_v2 is not implemented");
}

std::int64_t HiCacheStorage::batch_exists(const std::vector<std::string>& keys,
                                          const HiCacheStorageExtraInfo*) {
  for (std::size_t i = 0; i < keys.size(); ++i)
    if (!exists(keys[i])) return static_cast<std::int64_t>(i);
  return static_cast<std::int64_t>(keys.size());
}

void MetadataCache::add(const std::string& key) {
  std::lock_guard lock(mutex_);
  cache_.try_emplace(key, std::chrono::steady_clock::now());
}
void MetadataCache::remove(const std::string& key) {
  std::lock_guard lock(mutex_);
  cache_.erase(key);
}
bool MetadataCache::contains(const std::string& key) {
  std::lock_guard lock(mutex_);
  const auto it = cache_.find(key);
  if (it == cache_.end()) return false;
  if (ttl_seconds_ == -1.0) return true;
  const std::chrono::duration<double> age = std::chrono::steady_clock::now() - it->second;
  if (age.count() > ttl_seconds_) {
    cache_.erase(it);
    return false;
  }
  return true;
}
void MetadataCache::clear() {
  std::lock_guard lock(mutex_);
  cache_.clear();
}

void HiCacheFile::init_config_suffix(const HiCacheStorageConfig& config) {
  if (config.unified_suffixes)
    throw std::invalid_argument(
        "HiCacheFile: the unified storage key scheme is not implemented natively");
  if (config.unified_chunk_spans)
    throw std::invalid_argument("Unified chunk spans require unified storage suffixes.");
  std::string model = config.model_name.value_or("");
  std::replace(model.begin(), model.end(), '/', '-');
  std::string shard;
  if (config.pp_size > 1)
    shard += "_" + std::to_string(config.pp_size) + "_" + std::to_string(config.pp_rank);
  // Each attention-CP rank holds a disjoint slice of every page.
  if (config.attn_cp_size > 1)
    shard += "_cp" + std::to_string(config.attn_cp_rank) + "_" + std::to_string(config.attn_cp_size);
  // MLA KV is replicated across TP ranks and shares one file per page.
  tp_config_suffix_ = "_" + model + "_" + std::to_string(config.tp_rank) + "_" +
                      std::to_string(config.tp_size) + shard;
  config_suffix_ = config.is_rank_replicated() ? "_" + model + shard : tp_config_suffix_;
  if (config.dcp_size > 1) {
    const auto dcp = "_tp" + std::to_string(config.tp_size) + "_dcp" +
                     std::to_string(config.dcp_rank) + "_" + std::to_string(config.dcp_size) +
                     "_page" + std::to_string(*config.logical_page_size);
    config_suffix_ += dcp;
    tp_config_suffix_ += dcp;
  }
}

HiCacheFile::HiCacheFile(const HiCacheStorageConfig& storage_config, std::string file_path) {
  storage_config.validate();
  // Precedence: the path env var, then extra-config file_storage_path, then the
  // argument.
  const char* env = std::getenv("SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR");
  const auto* configured = extra_get(storage_config.extra_config, "file_storage_path");
  if (env != nullptr && *env != '\0') {
    file_path_ = env;
  } else if (configured != nullptr && truthy(*configured)) {
    if (!configured->is_string())
      throw std::invalid_argument("HiCacheFile: file_storage_path must be a string");
    file_path_ = configured->string();
  } else {
    file_path_ = std::move(file_path);
  }
  if (file_path_.empty())
    throw std::invalid_argument(
        "HiCacheFile needs a storage directory: set --file-storage-path, the "
        "--hicache-storage-backend-extra-config key file_storage_path or "
        "SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR");

  init_config_suffix(storage_config);
  if (!path_exists(file_path_) && storage_config.tp_rank == 0 && storage_config.attn_cp_rank == 0) {
    std::filesystem::create_directories(file_path_);
    std::cerr << "HiCache: Created HiCacheFile storage directory at " << file_path_ << '\n';
  }

  // Positive-lookup metadata cache toggle and TTL (extra config only).
  const auto* enable_raw = extra_get(storage_config.extra_config, "enable_metadata_cache");
  if (enable_raw != nullptr && truthy(*enable_raw)) {
    const auto* ttl_raw = extra_get(storage_config.extra_config, "metadata_ttl");
    metadata_cache_ = std::make_unique<MetadataCache>(
        ttl_raw != nullptr ? to_float(*ttl_raw, "metadata_ttl") : 5.0);
    scan_existing_files_to_metadata_cache();
  }

  // Each rank owns its TP-sharded state; DCP/TP writers also own shared MLA files.
  std::vector<std::string> owned{tp_config_suffix_};
  if (storage_config.is_rank_replicated() && storage_config.is_storage_writer())
    owned.push_back(config_suffix_);
  std::function<void(const std::string&)> on_evict;
  if (metadata_cache_) on_evict = [cache = metadata_cache_.get()](const std::string& key) {
    cache->remove(key);
  };
  evictor_ = std::make_unique<LRUFileEvictor>(
      file_path_, std::move(owned), storage_config.tp_rank,
      storage_config.extra_config ? &*storage_config.extra_config : nullptr, std::move(on_evict));
}

HiCacheFile::~HiCacheFile() = default;

std::string HiCacheFile::get_suffixed_key(const std::string& key) const {
  // Mamba state is TP-sharded even when the model's MLA KV is replicated.
  if (key.ends_with(std::string(".") + kMambaPool)) return key + tp_config_suffix_;
  return key + config_suffix_;
}

std::string HiCacheFile::get_component_key(const std::string& key,
                                           const std::string& component) const {
  if (component.empty() || component == "__default__" || component == kKvPool)
    return get_suffixed_key(key);
  return get_suffixed_key(log_key(component, key));
}

std::string HiCacheFile::log_key(const std::string& pool_name, const std::string& key) const {
  return pool_name == kKvPool ? key : key + "." + pool_name;
}

void HiCacheFile::scan_existing_files_to_metadata_cache() {
  std::error_code error;
  std::filesystem::directory_iterator it(file_path_, error);
  if (error) return;
  for (const auto& entry : it) {
    const auto name = entry.path().filename().string();
    if (!name.ends_with(".bin")) continue;
    const auto stem = name.substr(0, name.size() - 4);
    if (stem.ends_with(config_suffix_) || stem.ends_with(tp_config_suffix_))
      metadata_cache_->add(stem);
  }
}

bool HiCacheFile::get(const std::string& key, std::span<std::byte> target) {
  return get_file(get_suffixed_key(key), target);
}

bool HiCacheFile::get_file(const std::string& suffixed, std::span<std::byte> target) {
  const auto path = join(file_path_, suffixed + ".bin");
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  bool ok = fd >= 0;
  if (ok) {
    struct stat st {};
    ok = ::fstat(fd, &st) == 0 && static_cast<std::size_t>(st.st_size) == target.size();
    std::size_t done = 0;
    while (ok && done < target.size()) {
      const auto n = ::read(fd, target.data() + done, target.size() - done);
      if (n < 0 && errno == EINTR) continue;
      ok = n > 0;
      if (ok) done += static_cast<std::size_t>(n);
    }
    ::close(fd);
  }
  if (!ok) {
    if (metadata_cache_) metadata_cache_->remove(suffixed);
    std::cerr << "HiCache: Failed to fetch " << suffixed << " from HiCacheFile storage.\n";
    return false;
  }
  evictor_->touch(suffixed, path);
  if (metadata_cache_) metadata_cache_->add(suffixed);
  return true;
}

std::vector<bool> HiCacheFile::batch_get(const std::vector<std::string>& keys,
                                         const std::vector<std::span<std::byte>>& targets) {
  std::vector<bool> results;
  const auto n = std::min(keys.size(), targets.size());
  results.reserve(n);
  for (std::size_t i = 0; i < n; ++i) results.push_back(get(keys[i], targets[i]));
  return results;
}

bool HiCacheFile::set(const std::string& key, std::span<const std::byte> value) {
  return set_file(get_suffixed_key(key), value);
}

bool HiCacheFile::set_file(const std::string& suffixed, std::span<const std::byte> value) {
  const auto path = join(file_path_, suffixed + ".bin");
  // Same key already on disk: refresh recency and skip the rewrite.
  if (file_exists(suffixed)) {
    evictor_->touch(suffixed, path);
    return true;
  }
  if (!evictor_->reserve(suffixed, static_cast<std::int64_t>(value.size()), suffixed)) return false;
  const auto tmp = join(file_path_, "." + random_hex() + ".tmp");
  bool ok = false;
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (fd >= 0) {
    ok = true;
    std::size_t done = 0;
    while (ok && done < value.size()) {
      const auto n = ::write(fd, value.data() + done, value.size() - done);
      if (n < 0 && errno == EINTR) continue;
      ok = n > 0;
      if (ok) done += static_cast<std::size_t>(n);
    }
    ok = ::close(fd) == 0 && ok;
    ok = ok && std::rename(tmp.c_str(), path.c_str()) == 0;
  }
  if (!ok) {
    std::cerr << "HiCache: Failed to save tensor " << suffixed << '\n';
    evictor_->abort(suffixed);
    if (fd >= 0) std::remove(tmp.c_str());
    if (metadata_cache_) metadata_cache_->remove(suffixed);
    return false;
  }
  evictor_->commit(suffixed);
  if (metadata_cache_) metadata_cache_->add(suffixed);
  return true;
}

bool HiCacheFile::batch_set(const std::vector<std::string>& keys,
                            const std::vector<std::span<const std::byte>>& values) {
  const auto n = std::min(keys.size(), values.size());
  for (std::size_t i = 0; i < n; ++i)
    if (!set(keys[i], values[i])) return false;
  return true;
}

bool HiCacheFile::exists(const std::string& key) { return file_exists(get_suffixed_key(key)); }

bool HiCacheFile::file_exists(const std::string& key) {
  if (metadata_cache_ && metadata_cache_->contains(key)) return true;
  if (path_exists(join(file_path_, key + ".bin"))) {
    if (metadata_cache_) metadata_cache_->add(key);
    return true;
  }
  if (metadata_cache_) metadata_cache_->remove(key);
  return false;
}

PoolTransferResult HiCacheFile::batch_exists_v2(const std::vector<std::string>& keys,
                                                const std::vector<PoolTransfer>* pool_transfers,
                                                const HiCacheStorageExtraInfo*) {
  std::set<std::string> targets;
  for (const auto& key : keys) targets.insert(get_component_key(key, ""));
  if (pool_transfers)
    for (const auto& transfer : *pool_transfers)
      for (const auto& key : keys) targets.insert(get_component_key(key, transfer.name));
  std::set<std::string> existing;
  for (const auto& stem : targets) {
    const auto path = join(file_path_, stem + ".bin");
    if (!metadata_cache_) {
      if (is_regular_file(path)) existing.insert(stem);
    } else if (metadata_cache_->contains(stem)) {
      existing.insert(stem);
    } else if (path_exists(path)) {
      metadata_cache_->add(stem);
      existing.insert(stem);
    }
  }
  const auto has_component = [&](std::size_t page, const std::string& name) {
    return existing.contains(get_component_key(keys[page], name));
  };
  // Longest contiguous KV prefix present in storage.
  std::int64_t kv_pages = 0;
  while (static_cast<std::size_t>(kv_pages) < keys.size() && has_component(kv_pages, kKvPool))
    ++kv_pages;
  PoolTransferResult result;
  if (kv_pages) result.extra_pool_hit_pages[kKvPool] = kv_pages;
  std::vector<std::int64_t> restorable;
  for (std::int64_t p = 1; p <= kv_pages; ++p) restorable.push_back(p);
  for (const auto& transfer : pool_transfers ? *pool_transfers : std::vector<PoolTransfer>{}) {
    if (restorable.empty()) break;
    std::set<std::int64_t> pool_restorable;
    std::int64_t boundary = 0;
    if (transfer.hit_policy == PoolHitPolicy::AllPages) {
      while (boundary < kv_pages && has_component(boundary, transfer.name)) ++boundary;
      for (std::int64_t p = 1; p <= boundary; ++p) pool_restorable.insert(p);
    } else if (transfer.hit_policy == PoolHitPolicy::TrailingPages) {
      const std::int64_t trailing =
          std::max<std::int64_t>(1, transfer.keys && !transfer.keys->empty()
                                        ? static_cast<std::int64_t>(transfer.keys->size())
                                        : 1);
      for (std::int64_t prefix = 1; prefix <= kv_pages; ++prefix) {
        bool all = true;
        for (std::int64_t i = std::max<std::int64_t>(0, prefix - trailing); all && i < prefix; ++i)
          all = has_component(i, transfer.name);
        if (all) pool_restorable.insert(prefix);
      }
      boundary = pool_restorable.empty() ? 0 : *pool_restorable.rbegin();
    } else {
      throw std::invalid_argument("Unsupported pool hit policy: PoolHitPolicy.BLOCK_GROUPS");
    }
    if (boundary) result.extra_pool_hit_pages[transfer.name] = boundary;
    std::erase_if(restorable, [&](std::int64_t p) { return !pool_restorable.contains(p); });
  }
  result.kv_hit_pages = restorable.empty() ? 0 : restorable.back();
  result.restorable_prefix_pages = std::move(restorable);
  return result;
}

bool HiCacheFile::read_page(const std::string& pool_name, const std::string& key,
                            HostKVCache& host_pool, std::int64_t page_offset) {
  const auto page = host_pool.get_dummy_flat_data_page_bytes();
  if (!get(log_key(pool_name, key), page.bytes)) return false;
  host_pool.set_from_flat_data_page(page_offset, page.bytes);
  return true;
}

bool HiCacheFile::write_page(const std::string& pool_name, const std::string& key,
                             HostKVCache& host_pool, std::int64_t page_offset) {
  std::vector<std::byte> page(static_cast<std::size_t>(host_pool.flat_data_page_bytes()));
  host_pool.get_data_page(page_offset, page);
  return set(log_key(pool_name, key), page);
}

template <typename Op>
PoolIoResults HiCacheFile::batch_io_v2(const std::vector<PoolTransfer>& transfers,
                                       const char* name, Op op) {
  PoolIoResults results;
  for (const auto& transfer : transfers) {
    const auto pool = registered_pools_.find(transfer.name);
    if (pool == registered_pools_.end())
      throw std::out_of_range("HiCacheFile: unregistered host pool " + transfer.name);
    const auto& keys = transfer.keys ? *transfer.keys : std::vector<std::string>{};
    const auto page_size = l3_page_span(*pool->second);
    const auto expected = static_cast<std::int64_t>(keys.size()) * page_size;
    const auto& indices = transfer.host_indices;
    if (!indices || static_cast<std::int64_t>(indices->size()) != expected) {
      std::cerr << "HiCache: " << name << " indices length mismatch for " << transfer.name
                << ": expected " << expected << ", got " << (indices ? indices->size() : 0) << '\n';
      results[transfer.name] = std::vector<bool>(keys.size(), false);
      continue;
    }
    std::vector<bool> ok;
    ok.reserve(keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i)
      ok.push_back((this->*op)(transfer.name, keys[i], *pool->second,
                               (*indices)[i * static_cast<std::size_t>(page_size)]));
    results[transfer.name] = std::move(ok);
  }
  return results;
}

PoolIoResults HiCacheFile::batch_get_v2(const std::vector<PoolTransfer>& transfers,
                                        const HiCacheStorageExtraInfo*) {
  return batch_io_v2(transfers, "_read_page", &HiCacheFile::read_page);
}

PoolIoResults HiCacheFile::batch_set_v2(const std::vector<PoolTransfer>& transfers,
                                        const HiCacheStorageExtraInfo*) {
  return batch_io_v2(transfers, "_write_page", &HiCacheFile::write_page);
}

bool HiCacheFile::clear() {
  try {
    for (const auto& entry : std::filesystem::directory_iterator(file_path_))
      if (entry.is_regular_file()) std::filesystem::remove(entry.path());
    evictor_->clear();
    if (metadata_cache_) metadata_cache_->clear();
    std::cerr << "HiCache: Cleared all entries in HiCacheFile storage.\n";
    return true;
  } catch (const std::exception& error) {
    std::cerr << "HiCache: Failed to clear HiCacheFile storage: " << error.what() << '\n';
    return false;
  }
}

}  // namespace qvac_grid
