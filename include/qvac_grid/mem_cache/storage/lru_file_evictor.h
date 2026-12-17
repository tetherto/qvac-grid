#pragma once

// Bounds the HiCacheFile directory by an optional byte cap and free-space
// watermark, evicting this rank's least recently used page files. Inert
// (always admits) when neither bound is configured. Configuration comes from
// the backend's extra config; environment-variable settings are rejected at
// backend creation.

#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "qvac_grid/utils/json.h"

namespace qvac_grid {

// k/M/G/T (decimals allowed) and Ki/Mi/Gi/Ti suffixes, case-sensitive. Throws
// std::invalid_argument.
[[nodiscard]] std::int64_t human_readable_int(std::string_view value);
// null/empty/"0"/invalid disable (0); negatives clamp to 0.
[[nodiscard]] std::int64_t parse_size_to_bytes(const json::Value* value);

class LRUFileEvictor {
 public:
  LRUFileEvictor(std::string file_path, std::vector<std::string> owned_suffixes,
                 std::int64_t tp_rank, const json::Value::Object* extra_config,
                 std::function<void(const std::string&)> on_evict = {});

  [[nodiscard]] bool enabled() const { return eviction_enabled_; }
  [[nodiscard]] std::int64_t max_size_bytes() const { return max_size_bytes_; }
  [[nodiscard]] std::int64_t min_free_bytes() const { return min_free_bytes_; }
  [[nodiscard]] double eviction_ratio() const { return eviction_ratio_; }
  [[nodiscard]] std::int64_t total_bytes() const;
  // Tracked keys, oldest first.
  [[nodiscard]] std::vector<std::pair<std::string, std::int64_t>> entries() const;

  bool reserve(const std::string& suffixed_key, std::int64_t value_bytes,
               const std::string& key = "");
  void commit(const std::string& suffixed_key);
  void abort(const std::string& suffixed_key);
  void touch(const std::string& suffixed_key, const std::string& tensor_path);
  void clear();

 private:
  using Lru = std::list<std::pair<std::string, std::int64_t>>;
  void load_config(const json::Value::Object& extra);
  [[nodiscard]] bool owns(const std::string& suffixed_key) const;
  [[nodiscard]] std::optional<std::pair<std::int64_t, std::int64_t>> fs_stats() const;
  bool enforce_free_space_locked(std::int64_t value_bytes);
  void scan_existing_files();
  enum class EvictOutcome { Evicted, Skipped, Stop };
  std::pair<EvictOutcome, std::int64_t> evict_one_lru_locked();
  template <typename Continue>
  std::int64_t evict_while(Continue should_continue);
  void evict_locked(std::int64_t needed_bytes);
  void push_mru_locked(const std::string& key, std::int64_t bytes);
  void erase_locked(const std::string& key);

  std::string file_path_;
  std::vector<std::string> owned_suffixes_;
  std::int64_t tp_rank_;
  std::function<void(const std::string&)> on_evict_;
  std::int64_t max_size_bytes_ = 0, min_free_bytes_ = 0;
  double eviction_ratio_ = 0.9;
  bool eviction_enabled_ = false;

  mutable std::mutex mutex_;
  Lru lru_;  // oldest at the front
  std::unordered_map<std::string, Lru::iterator> index_;
  std::unordered_set<std::string> pending_writes_;
  std::int64_t total_bytes_ = 0;
};

}  // namespace qvac_grid
