#pragma once

// HiCache L3 storage: storage config, the HiCacheStorage interface, the
// positive-existence MetadataCache and the `file` backend (HiCacheFile). Pages
// are raw byte spans and host pools expose their page bytes (HostKVCache page
// IO). The unified key scheme, DCP shard identity beyond config validation and
// the zero-copy v1 interface (fast_file and remote backends) are not
// implemented yet.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "qvac_grid/utils/json.h"
#include "qvac_grid/mem_cache/host_pool_group.h"

namespace qvac_grid {

class LRUFileEvictor;

// Max pages per batched storage IO call.
inline constexpr std::size_t STORAGE_BATCH_SIZE = 128;

using StorageExtraConfig = json::Value::Object;

struct HiCacheStorageConfig {
  std::int64_t tp_rank = 0, tp_size = 1, pp_rank = 0, pp_size = 1;
  std::int64_t attn_cp_rank = 0, attn_cp_size = 1;
  bool is_mla_model = false;
  bool enable_storage_metrics = false;
  bool is_page_first_layout = false;
  std::optional<std::string> model_name;
  std::optional<std::int64_t> tp_lcm_size;
  bool should_split_heads = false;
  std::int64_t dp_rank = 0;
  std::optional<StorageExtraConfig> extra_config;
  std::optional<std::vector<std::string>> unified_suffixes;
  std::int64_t dcp_size = 1, dcp_rank = 0;
  std::optional<std::int64_t> logical_page_size;
  std::optional<std::vector<std::pair<std::int64_t, std::int64_t>>> unified_chunk_spans;
  std::optional<bool> rank_replicated;

  // Throws std::invalid_argument for an invalid DCP storage configuration.
  void validate() const;
  [[nodiscard]] bool is_rank_replicated() const {
    return rank_replicated.value_or(is_mla_model);
  }
  [[nodiscard]] bool is_storage_writer() const {
    if (unified_suffixes && attn_cp_rank != 0) return false;
    return !is_rank_replicated() || tp_rank == dcp_rank;
  }
};

struct HiCacheStorageExtraInfo {
  // Page hashes preceding the call's keys, from the sequence start.
  std::optional<std::vector<std::string>> prefix_keys;
};

// Tracks how many pages were processed per pool.
struct PoolTransferResult {
  std::int64_t kv_hit_pages = 0;
  std::map<std::string, std::int64_t> extra_pool_hit_pages;
  // Restorable prefix lengths; ranks intersect these sets.
  std::optional<std::vector<std::int64_t>> restorable_prefix_pages;
  void update_kv_hit_pages(std::int64_t pages) { kv_hit_pages = std::max(kv_hit_pages, pages); }
  void update_extra_pool_hit_pages(const std::map<std::string, std::int64_t>& results) {
    for (const auto& [name, pages] : results) extra_pool_hit_pages[name] = pages;
  }
};

using PoolIoResults = std::map<std::string, std::vector<bool>>;

// Logical slots one L3 key covers for this host pool (page * DCP).
[[nodiscard]] std::int64_t l3_page_span(const HostKVCache& host_pool);
[[nodiscard]] std::map<std::string, std::int64_t> count_pool_hits(const PoolIoResults& results);

// A get/set target is one flat page of raw bytes.
class HiCacheStorage {
 public:
  virtual ~HiCacheStorage() = default;
  virtual void register_mem_pool_host(std::shared_ptr<HostKVCache> mem_pool_host);
  virtual void register_mem_host_pool_v2(std::shared_ptr<HostKVCache> host_pool,
                                         const std::string& host_pool_name);
  virtual void on_host_pools_registered() {}

  virtual PoolTransferResult batch_exists_v2(const std::vector<std::string>& keys,
                                             const std::vector<PoolTransfer>* pool_transfers = nullptr,
                                             const HiCacheStorageExtraInfo* extra_info = nullptr);
  virtual PoolIoResults batch_get_v2(const std::vector<PoolTransfer>& transfers,
                                     const HiCacheStorageExtraInfo* extra_info = nullptr);
  virtual PoolIoResults batch_set_v2(const std::vector<PoolTransfer>& transfers,
                                     const HiCacheStorageExtraInfo* extra_info = nullptr);

  // False: the page was not found or could not be read.
  virtual bool get(const std::string& key, std::span<std::byte> target) = 0;
  virtual std::vector<bool> batch_get(const std::vector<std::string>& keys,
                                      const std::vector<std::span<std::byte>>& targets) = 0;
  virtual bool set(const std::string& key, std::span<const std::byte> value) = 0;
  virtual bool batch_set(const std::vector<std::string>& keys,
                         const std::vector<std::span<const std::byte>>& values) = 0;
  virtual bool exists(const std::string& key) = 0;
  // Number of consecutive existing keys from the start.
  virtual std::int64_t batch_exists(const std::vector<std::string>& keys,
                                    const HiCacheStorageExtraInfo* extra_info = nullptr);
  virtual bool clear() { return true; }
  // The backend's type name, reported as cached_tokens_details
  // "storage_backend".
  [[nodiscard]] virtual std::string_view type_name() const = 0;

  [[nodiscard]] std::shared_ptr<HostKVCache> mem_pool_host() const { return mem_pool_host_; }

 protected:
  std::shared_ptr<HostKVCache> mem_pool_host_;
  std::map<std::string, std::shared_ptr<HostKVCache>> registered_pools_;
};

// Positive existence lookups with an optional TTL (-1 keeps entries).
class MetadataCache {
 public:
  explicit MetadataCache(double ttl_seconds) : ttl_seconds_(ttl_seconds) {}
  void add(const std::string& key);
  void remove(const std::string& key);
  bool contains(const std::string& key);
  void clear();
  [[nodiscard]] double ttl_seconds() const { return ttl_seconds_; }

 private:
  const double ttl_seconds_;
  std::mutex mutex_;
  std::unordered_map<std::string, std::chrono::steady_clock::time_point> cache_;
};

// One `<key><suffix>.bin` file per page and pool.
class HiCacheFile final : public HiCacheStorage {
 public:
  // file_path is the fallback directory: the environment variable
  // SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR and the extra-config
  // `file_storage_path` take precedence, in that order.
  HiCacheFile(const HiCacheStorageConfig& storage_config, std::string file_path);
  ~HiCacheFile() override;

  PoolTransferResult batch_exists_v2(const std::vector<std::string>& keys,
                                     const std::vector<PoolTransfer>* pool_transfers = nullptr,
                                     const HiCacheStorageExtraInfo* extra_info = nullptr) override;
  PoolIoResults batch_get_v2(const std::vector<PoolTransfer>& transfers,
                             const HiCacheStorageExtraInfo* extra_info = nullptr) override;
  PoolIoResults batch_set_v2(const std::vector<PoolTransfer>& transfers,
                             const HiCacheStorageExtraInfo* extra_info = nullptr) override;
  bool get(const std::string& key, std::span<std::byte> target) override;
  std::vector<bool> batch_get(const std::vector<std::string>& keys,
                              const std::vector<std::span<std::byte>>& targets) override;
  bool set(const std::string& key, std::span<const std::byte> value) override;
  bool batch_set(const std::vector<std::string>& keys,
                 const std::vector<std::span<const std::byte>>& values) override;
  bool exists(const std::string& key) override;
  bool clear() override;
  [[nodiscard]] std::string_view type_name() const override { return "HiCacheFile"; }

  [[nodiscard]] const std::string& file_path() const { return file_path_; }
  [[nodiscard]] const std::string& config_suffix() const { return config_suffix_; }
  [[nodiscard]] const std::string& tp_config_suffix() const { return tp_config_suffix_; }
  [[nodiscard]] bool enable_metadata_cache() const { return metadata_cache_ != nullptr; }
  [[nodiscard]] const LRUFileEvictor& evictor() const { return *evictor_; }

 private:
  void init_config_suffix(const HiCacheStorageConfig& storage_config);
  std::string get_suffixed_key(const std::string& key) const;
  std::string get_component_key(const std::string& key, const std::string& component) const;
  void scan_existing_files_to_metadata_cache();
  bool get_file(const std::string& suffixed, std::span<std::byte> target);
  bool set_file(const std::string& suffixed, std::span<const std::byte> value);
  bool file_exists(const std::string& suffixed);
  std::string log_key(const std::string& pool_name, const std::string& key) const;
  bool read_page(const std::string& pool_name, const std::string& key, HostKVCache& host_pool,
                 std::int64_t page_offset);
  bool write_page(const std::string& pool_name, const std::string& key, HostKVCache& host_pool,
                  std::int64_t page_offset);
  template <typename Op>
  PoolIoResults batch_io_v2(const std::vector<PoolTransfer>& transfers, const char* name, Op op);

  std::string file_path_;
  std::string config_suffix_, tp_config_suffix_;
  std::unique_ptr<MetadataCache> metadata_cache_;
  std::unique_ptr<LRUFileEvictor> evictor_;
};

}  // namespace qvac_grid
