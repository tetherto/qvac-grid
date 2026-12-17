#pragma once

// Storage (L3) half of HiCacheController, with the hybrid behavior (pool
// transfers, sidecar pools, trailing keys, rank-sharded backup). Native
// production controllers are hybrid; with no pool transfers only the base KV
// path runs.
//
// HiCacheController owns one CacheControllerStorage and forwards its storage
// methods to it. It is CUDA-free so the CPU suite drives it with CPU host
// pools. Scheduler-thread methods and the four worker threads
// (hicache-prefetch, -prefetch-io, -prefetch-sync, -backup) communicate only
// through the queues. Worker collectives go through dedicated groups that the
// caller creates per attach.
//
// Not supported (rejected at attach): buffer_only host memory and its PP ticket
// thread, zero-copy v1 page IO (fast_file and remote backends), the unified
// key scheme, DCP L3, shared page-envelope host arenas, trace spans.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "qvac_grid/mem_cache/hicache_storage.h"

namespace qvac_grid {

// Blocking FIFO used between the scheduler and storage workers.
template <class T>
class StorageQueue {
 public:
  void put(T value) {
    {
      std::lock_guard lock(mutex_);
      queue_.push_back(std::move(value));
    }
    ready_.notify_one();
  }
  // nullopt when the queue stays empty until the timeout.
  std::optional<T> get(std::chrono::milliseconds timeout) {
    std::unique_lock lock(mutex_);
    if (!ready_.wait_for(lock, timeout, [&] { return !queue_.empty(); })) return std::nullopt;
    T value = std::move(queue_.front());
    queue_.pop_front();
    return value;
  }
  std::optional<T> get_nowait() { return get(std::chrono::milliseconds(0)); }
  [[nodiscard]] bool empty() const {
    std::lock_guard lock(mutex_);
    return queue_.empty();
  }
  [[nodiscard]] std::size_t qsize() const {
    std::lock_guard lock(mutex_);
    return queue_.size();
  }
  void clear() {
    std::lock_guard lock(mutex_);
    queue_.clear();
  }

 private:
  mutable std::mutex mutex_;
  std::condition_variable ready_;
  std::deque<T> queue_;
};

// One storage transfer; hybrid controllers also fill pool_transfers and
// pool_storage_result. token_ids/extra_key form the radix key for prefetches
// (cache_salt is not supported). Workers write completed_tokens; the scheduler
// reads it after the operation's acknowledgement.
class StorageOperation {
 public:
  StorageOperation(HostIndices host_indices, std::vector<std::int64_t> token_ids,
                   std::optional<std::string> last_hash = {},
                   std::vector<std::string> hash_value = {},
                   std::optional<std::vector<std::string>> prefix_keys = {},
                   std::optional<std::vector<PoolTransfer>> pool_transfers = {});
  virtual ~StorageOperation() = default;
  StorageOperation(const StorageOperation&) = delete;
  StorageOperation& operator=(const StorageOperation&) = delete;

  HostIndices host_indices;
  std::vector<std::int64_t> token_ids;
  std::optional<std::string> extra_key;
  std::optional<std::string> last_hash;
  std::atomic<std::int64_t> completed_tokens{0};
  std::vector<std::string> hash_value;
  std::optional<std::vector<std::string>> prefix_keys;
  // The full queried chain, set before hash_value is cut to the hit.
  std::optional<std::vector<std::string>> all_hash_values;
  std::int64_t stats_requested_tokens = 0;
  std::int64_t storage_start = 0;
  std::optional<std::vector<PoolTransfer>> pool_transfers;
  PoolTransferResult pool_storage_result;
  const std::int64_t id;
};

// Hybrid prefetch operation, keyed by the request id and its admission
// attempt.
class PrefetchOperation final : public StorageOperation {
 public:
  PrefetchOperation(std::string request_id, std::vector<std::int64_t> token_ids,
                    std::optional<std::string> extra_key = {},
                    std::optional<std::string> last_hash = {},
                    std::optional<std::vector<std::string>> prefix_keys = {},
                    std::optional<std::vector<PoolTransfer>> pool_transfers = {},
                    bool assume_stored = false, std::int64_t attempt_id = 0);
  void mark_terminate();
  [[nodiscard]] bool is_terminated() const;
  // The query worker publishes hash_value/storage_hit_count under this lock;
  // terminate_prefetch may read them before the hit is drained.
  [[nodiscard]] std::pair<std::int64_t, std::vector<std::string>> snapshot() const;

  const std::string request_id;
  const std::int64_t attempt_id;
  std::int64_t storage_hit_count = 0;
  const std::chrono::steady_clock::time_point start_time;
  const bool assume_stored;
  bool pool_transfers_done;
  std::map<std::string, std::int64_t> query_pool_hit_pages;
  bool ack_releases_incomplete_host_indices = true;
  std::optional<std::vector<std::string>> sidecar_hash_values;
  std::int64_t sidecar_hit_pages = 0;
  bool deadline_expired = false;

 private:
  friend class CacheControllerStorage;
  mutable std::mutex lock_;
  bool terminated_ = false;
};

// Prefetch acknowledgement: per-batch completed tokens, sidecar pool hits,
// then a final completed_req. Every rank emits the same sequence.
struct PrefetchAck {
  std::string rid;
  std::shared_ptr<PrefetchOperation> operation;
  std::optional<std::int64_t> completed_tokens;
  std::optional<std::map<std::string, std::int64_t>> pool_hits;
  std::optional<bool> completed_req;
};

// All-reduce (MIN) over one set of dedicated gloo groups. An empty function is
// a single-rank set. The factory runs at attach; detach destroys what it
// returned.
using StorageAllReduceMin = std::function<void(std::span<std::int64_t>)>;
using StorageSyncGroupFactory = std::function<StorageAllReduceMin()>;

// Storage backend extra config: inline JSON or @file.json.
struct StorageBackendExtraConfig {
  StorageExtraConfig extra_config;
  std::int64_t prefetch_threshold = 256;
  double prefetch_timeout_base = 1.0;
  double prefetch_timeout_per_ki_token = 0.25;
  bool hicache_storage_pass_prefix_keys = false;
};
[[nodiscard]] StorageBackendExtraConfig parse_storage_backend_extra_config(
    const std::optional<std::string>& storage_backend_extra_config);

// Storage model name: the served model name, the host pool's
// storage_format_tag and dtype_<logical KV dtype> (normalized dtype name).
[[nodiscard]] std::string storage_model_name(const std::optional<std::string>& model_name,
                                             const HostKVCache& host_pool,
                                             const std::string& kv_cache_dtype);

// Bound on waiting for the storage workers to stop.
inline constexpr std::chrono::seconds STORAGE_STOP_JOIN{60};

class CacheControllerStorage {
 public:
  using OperationPtr = std::shared_ptr<StorageOperation>;
  using PrefetchPtr = std::shared_ptr<PrefetchOperation>;

  // page_size is the server's token page; mem_pool_host is the controller's
  // host pool group, whose anchor entry is the storage host pool.
  CacheControllerStorage(std::shared_ptr<HostPoolGroup> mem_pool_host, std::int64_t page_size,
                         StorageSyncGroupFactory make_sync_group = {});
  ~CacheControllerStorage();
  CacheControllerStorage(const CacheControllerStorage&) = delete;
  CacheControllerStorage& operator=(const CacheControllerStorage&) = delete;

  // storage_config is the generated storage config, resolved by the caller
  // from rank, model and pool facts. Requires no in-flight requests; registers
  // every host pool entry with the backend.
  void attach_storage_backend(const std::string& storage_backend,
                              const HiCacheStorageConfig& storage_config,
                              std::int64_t prefetch_threshold = 256);
  // Generates the storage config for this controller's device pools:
  // installed by the shared attachment, which knows the pool family
  // (rank-replicated MLA/compressed KV, layout, logical KV dtype). Consumes
  // tp_lcm_size.
  using StorageConfigGenerator = std::function<HiCacheStorageConfig(
      const std::optional<std::string>& model_name, StorageExtraConfig extra_config)>;
  void set_storage_config_generator(StorageConfigGenerator generator) {
    generate_storage_config_ = std::move(generator);
  }
  // Attach from backend name, threshold, model name and extra config: startup
  // and runtime attach.
  void attach_storage_backend(const std::string& storage_backend, std::int64_t prefetch_threshold,
                              const std::optional<std::string>& model_name,
                              StorageExtraConfig extra_config);
  void detach_storage_backend();
  bool clear_storage_backend();
  // A sidecar added after construction (e.g. a draft pool) joins the group
  // and, when attached, the backend.
  void register_host_pool_entry(PoolEntry entry);
  // Storage part of reset: stop, clear queues, restart when attached.
  void reset();
  [[nodiscard]] std::vector<std::string> dead_storage_workers() const;

  // Scheduler-thread API.
  PrefetchPtr prefetch(const std::string& request_id, std::vector<std::int64_t> new_input_tokens,
                       std::optional<std::string> extra_key = {},
                       std::optional<std::string> last_hash = {},
                       std::optional<std::vector<std::string>> prefix_keys = {},
                       std::optional<std::vector<PoolTransfer>> extra_pools = {},
                       bool assume_stored = false, std::int64_t attempt_id = 0);
  // Returns (completed_tokens, hash_value).
  std::pair<std::int64_t, std::vector<std::string>> terminate_prefetch(PrefetchOperation& operation);
  void append_host_mem_release(HostIndices host_indices,
                               std::span<const PoolTransfer> extra_pools = {});
  std::int64_t write_storage(HostIndices host_indices, std::vector<std::int64_t> token_ids,
                             std::vector<std::string> hash_value,
                             std::optional<std::vector<std::string>> prefix_keys = {},
                             std::optional<std::vector<PoolTransfer>> extra_pools = {});
  [[nodiscard]] bool prefetch_rate_limited() const;
  [[nodiscard]] bool can_fit_prefetch_host_buffers(const StorageOperation& operation,
                                                   std::int64_t need_size) const;
  HostIndices alloc_prefetch_host_buffers(StorageOperation& operation, std::int64_t need_size);
  // Returns (host indices or null, allocated tokens).
  std::pair<HostIndices, std::int64_t> allocate_storage_hit(
      StorageOperation& operation, std::int64_t hit_tokens, bool allow_partial,
      std::int64_t min_tokens, const std::function<std::int64_t(std::int64_t)>& evict_host);
  void free_prefetch_host_buffers(StorageOperation& operation, HostIndices host_indices);
  [[nodiscard]] bool should_backup(const PoolTransfer& transfer) const;

  [[nodiscard]] bool enable_storage() const { return enable_storage_; }
  [[nodiscard]] bool backup_skip() const { return !storage_config_.is_storage_writer(); }
  [[nodiscard]] const HiCacheStorageConfig& storage_config() const { return storage_config_; }
  [[nodiscard]] HiCacheStorage* storage_backend() const { return storage_backend_.get(); }
  [[nodiscard]] const std::optional<std::string>& storage_backend_type() const { return storage_backend_type_; }
  [[nodiscard]] std::int64_t prefetch_threshold() const { return prefetch_threshold_; }
  [[nodiscard]] std::int64_t prefetch_capacity_limit() const { return prefetch_capacity_limit_; }
  [[nodiscard]] std::int64_t page_size() const { return page_size_; }
  // The host pool group's anchor entry.
  [[nodiscard]] HostKVCache& storage_host_pool() const;
  // Tokens locked in prefetching; owned by the scheduler thread.
  std::int64_t prefetch_tokens_occupied = 0;

  // The scheduler puts allocated hits into prefetch_buffer and drains the
  // hit/ack/release queues.
  StorageQueue<PrefetchPtr>& prefetch_buffer() { return prefetch_buffer_; }
  StorageQueue<PrefetchPtr>& prefetch_hit_queue() { return prefetch_hit_queue_; }
  StorageQueue<std::shared_ptr<PrefetchAck>>& ack_prefetch_queue() { return ack_prefetch_queue_; }
  StorageQueue<OperationPtr>& ack_backup_queue() { return ack_backup_queue_; }
  StorageQueue<HostIndices>& host_mem_release_queue() { return host_mem_release_queue_; }
  std::map<std::string, StorageQueue<HostIndices>>& extra_host_mem_release_queues() {
    return extra_host_mem_release_queues_;
  }

 private:
  struct Worker {
    std::string name;
    std::thread thread;
    bool done = false;  // guarded by workers_mutex_
  };
  void start_storage_threads();
  void start_storage_worker_threads();
  void start_storage_worker(const std::string& name, void (CacheControllerStorage::*target)());
  void stop_storage_threads();
  bool worker_alive(const std::string& name) const;
  void init_extra_host_mem_release_queues();
  void clear_queues();
  void all_reduce(std::span<std::int64_t> values, const StorageAllReduceMin& group) const;
  std::vector<std::string> host_pool_schema(const StorageAllReduceMin& group);

  // Worker loops.
  void prefetch_thread_func();
  void prefetch_io_aux_func();
  void prefetch_sync_thread_func();
  void backup_thread_func();

  std::pair<std::vector<std::string>, std::int64_t> storage_hit_query(PrefetchOperation& operation);
  std::int64_t sync_prefetch_hit_query(PrefetchOperation& operation, std::int64_t storage_hit_count);
  void page_transfer(PrefetchOperation& operation, const PrefetchPtr& owner);
  std::int64_t page_transfer_kv(PrefetchOperation& operation, const PrefetchPtr& owner);
  std::int64_t page_transfer_kv_batch(PrefetchOperation& operation,
                                      const std::vector<std::string>& batch_hashes,
                                      const HostIndices& batch_host_indices,
                                      const HiCacheStorageExtraInfo& extra_info,
                                      const std::vector<PoolTransfer>& kv_derived_transfers);
  void page_transfer_sidecar(PrefetchOperation& operation, const PrefetchPtr& owner,
                             std::int64_t kv_completed_pages);
  std::int64_t generic_page_get(PrefetchOperation& operation, const std::vector<std::string>& hash_values,
                                const HostIndices& host_indices);
  bool generic_page_set(const std::vector<std::string>& hash_values, const HostIndices& host_indices);
  void page_backup(StorageOperation& operation);
  void page_backup_kv(StorageOperation& operation);
  void reduce_prefetch_ack(PrefetchAck& ack);
  void resolve_sidecar_kv_derived_pool_transfers(StorageOperation& operation) const;
  void resolve_sidecar_nonkv_derived_pool_transfers(StorageOperation& operation) const;
  void sync_trailing_keys(std::vector<PoolTransfer>& pool_transfers,
                          const std::vector<std::string>& all_hashes, std::int64_t kv_hit_pages);
  void sync_prefetch_trailing_keys(StorageOperation& operation, std::int64_t need_size);

  std::shared_ptr<HostPoolGroup> mem_pool_host_;
  const std::int64_t page_size_;
  StorageSyncGroupFactory make_sync_group_;

  bool enable_storage_ = false;
  std::unique_ptr<HiCacheStorage> storage_backend_;
  std::optional<std::string> storage_backend_type_;
  StorageConfigGenerator generate_storage_config_;
  HiCacheStorageConfig storage_config_;
  std::int64_t prefetch_threshold_ = 256;
  std::int64_t prefetch_capacity_limit_ = 0;
  StorageAllReduceMin prefetch_hits_sync_group_, prefetch_completion_sync_group_;
  std::optional<std::vector<std::string>> hits_schema_, completion_schema_;

  std::atomic<bool> storage_stop_event_{false};
  mutable std::mutex workers_mutex_;
  std::condition_variable worker_exited_;
  std::vector<std::unique_ptr<Worker>> workers_;
  std::map<std::string, std::string> storage_worker_failures_;

  StorageQueue<PrefetchPtr> prefetch_queue_, prefetch_buffer_, prefetch_hit_queue_;
  StorageQueue<std::shared_ptr<PrefetchAck>> prefetch_sync_queue_, ack_prefetch_queue_;
  StorageQueue<OperationPtr> backup_queue_, ack_backup_queue_;
  StorageQueue<HostIndices> host_mem_release_queue_;
  std::map<std::string, StorageQueue<HostIndices>> extra_host_mem_release_queues_;
};

}  // namespace qvac_grid
