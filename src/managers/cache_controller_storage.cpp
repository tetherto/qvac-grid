#include "qvac_grid/managers/cache_controller_storage.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "qvac_grid/mem_cache/storage/backend_factory.h"
#include "qvac_grid/mem_cache/storage_hash.h"

namespace qvac_grid {
namespace {

using namespace std::chrono_literals;
constexpr auto kQueuePoll = 1000ms;
constexpr std::int64_t kNoPoolVerdict = -1;
const std::string kKvPool = "kv";
const std::string kMambaPool = "mamba";

std::int64_t next_storage_operation_id() {
  static std::atomic<std::int64_t> counter{0};
  return counter.fetch_add(1, std::memory_order_relaxed);
}

HostIndices slice(const HostIndices& indices, std::size_t begin, std::size_t end) {
  if (!indices) throw std::invalid_argument("HiCache storage indices must be resolved");
  end = std::min(end, indices->size());
  begin = std::min(begin, end);
  return std::make_shared<const std::vector<std::int64_t>>(indices->begin() + begin,
                                                           indices->begin() + end);
}

std::vector<std::string> slice(const std::vector<std::string>& values, std::size_t begin,
                               std::size_t end) {
  end = std::min(end, values.size());
  begin = std::min(begin, end);
  return {values.begin() + begin, values.begin() + end};
}

const PoolEntry* find_entry(const HostPoolGroup& group, const std::string& name) {
  for (const auto& entry : group.entries())
    if (entry.name == name) return &entry;
  return nullptr;
}

// One extra_info per tail length, so that prefix_keys + keys stays a
// contiguous chain.
std::vector<std::pair<HiCacheStorageExtraInfo, std::vector<PoolTransfer>>> trailing_chain_groups(
    const std::optional<std::vector<std::string>>& prefix_keys,
    const std::vector<std::string>& span_hashes, const std::vector<PoolTransfer>& transfers) {
  if (!prefix_keys) return {{HiCacheStorageExtraInfo{}, transfers}};
  std::vector<std::pair<std::size_t, std::vector<PoolTransfer>>> groups;
  for (const auto& transfer : transfers) {
    const std::size_t keys = transfer.keys ? transfer.keys->size() : 0;
    const std::size_t covered = span_hashes.size() >= keys ? span_hashes.size() - keys : 0;
    auto it = std::find_if(groups.begin(), groups.end(),
                           [&](const auto& group) { return group.first == covered; });
    if (it == groups.end()) groups.push_back({covered, {transfer}});
    else it->second.push_back(transfer);
  }
  std::vector<std::pair<HiCacheStorageExtraInfo, std::vector<PoolTransfer>>> result;
  for (auto& [covered, group] : groups) {
    auto keys = *prefix_keys;
    keys.insert(keys.end(), span_hashes.begin(), span_hashes.begin() + covered);
    result.push_back({HiCacheStorageExtraInfo{std::move(keys)}, std::move(group)});
  }
  return result;
}

void merge_results(PoolIoResults& into, PoolIoResults from) {
  for (auto& [name, results] : from) into[name] = std::move(results);
}

void append(std::optional<std::vector<std::string>>& prefix_keys,
            const std::vector<std::string>& hashes) {
  if (prefix_keys) prefix_keys->insert(prefix_keys->end(), hashes.begin(), hashes.end());
}

// Python type names for extra-config error messages.
std::string python_type(const json::Value& value) {
  if (value.is_null()) return "NoneType";
  if (value.is_boolean()) return "bool";
  if (value.is_integer_literal()) return "int";
  if (value.is_number()) return "float";
  if (value.is_string()) return "str";
  if (value.is_array()) return "list";
  return "dict";
}

std::uint64_t fnv1a(const std::vector<std::string>& names) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (const auto& name : names) {
    for (unsigned char c : name) hash = (hash ^ c) * 1099511628211ULL;
    hash = (hash ^ 0xffU) * 1099511628211ULL;
  }
  return hash;
}

}  // namespace

StorageOperation::StorageOperation(HostIndices host_indices_, std::vector<std::int64_t> token_ids_,
                                   std::optional<std::string> last_hash_,
                                   std::vector<std::string> hash_value_,
                                   std::optional<std::vector<std::string>> prefix_keys_,
                                   std::optional<std::vector<PoolTransfer>> pool_transfers_)
    : host_indices(std::move(host_indices_)), token_ids(std::move(token_ids_)),
      last_hash(std::move(last_hash_)), hash_value(std::move(hash_value_)),
      prefix_keys(std::move(prefix_keys_)), pool_transfers(std::move(pool_transfers_)),
      id(next_storage_operation_id()) {}

PrefetchOperation::PrefetchOperation(std::string request_id_, std::vector<std::int64_t> token_ids_,
                                     std::optional<std::string> extra_key_,
                                     std::optional<std::string> last_hash_,
                                     std::optional<std::vector<std::string>> prefix_keys_,
                                     std::optional<std::vector<PoolTransfer>> pool_transfers_,
                                     bool assume_stored_, std::int64_t attempt_id_)
    : StorageOperation(nullptr, std::move(token_ids_), std::move(last_hash_), {},
                       std::move(prefix_keys_), std::move(pool_transfers_)),
      request_id(std::move(request_id_)), attempt_id(attempt_id_), start_time(std::chrono::steady_clock::now()),
      assume_stored(assume_stored_),
      pool_transfers_done(!pool_transfers || pool_transfers->empty()) {
  extra_key = std::move(extra_key_);
}

void PrefetchOperation::mark_terminate() {
  std::lock_guard lock(lock_);
  terminated_ = true;
}

bool PrefetchOperation::is_terminated() const {
  std::lock_guard lock(lock_);
  return terminated_;
}

std::pair<std::int64_t, std::vector<std::string>> PrefetchOperation::snapshot() const {
  std::lock_guard lock(lock_);
  return {completed_tokens.load(), hash_value};
}

StorageBackendExtraConfig parse_storage_backend_extra_config(
    const std::optional<std::string>& storage_backend_extra_config) {
  StorageBackendExtraConfig result;
  json::Value parsed{json::Value::Object{}};
  if (storage_backend_extra_config && !storage_backend_extra_config->empty()) {
    const auto& text = *storage_backend_extra_config;
    if (text.front() == '@') {
      const std::string path = text.substr(1);
      std::string ext = std::filesystem::path(path).extension().string();
      std::transform(ext.begin(), ext.end(), ext.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      std::ifstream file(path);
      if (!file) throw std::invalid_argument("Cannot open config file " + path);
      if (ext == ".toml" || ext == ".yaml" || ext == ".yml")
        throw std::invalid_argument("HiCache storage extra config " + path +
                                    ": TOML and YAML files are not supported natively; use JSON");
      if (ext != ".json")
        throw std::invalid_argument("Unsupported config file " + path + " (config format: " + ext + ")");
      std::stringstream buffer;
      buffer << file.rdbuf();
      parsed = json::parse(buffer.str());
    } else {
      parsed = json::parse(text);
    }
  }
  if (!parsed.is_object())
    throw std::invalid_argument("HiCache storage extra config must be a JSON object");
  result.extra_config = parsed.object();
  auto& config = result.extra_config;
  auto pop = [&](const char* key) -> std::optional<json::Value> {
    auto it = config.find(key);
    if (it == config.end()) return std::nullopt;
    auto value = std::move(it->second);
    config.erase(it);
    return value;
  };
  // A bool is accepted as an int (Python bool is an int subclass).
  if (auto v = pop("prefetch_threshold")) {
    if (v->is_boolean()) result.prefetch_threshold = v->boolean() ? 1 : 0;
    else if (v->is_integer()) result.prefetch_threshold = v->integer();
    else throw std::invalid_argument("prefetch_threshold must be int, got " + python_type(*v));
  }
  auto number = [&](const char* key, double& out) {
    if (auto v = pop(key)) {
      if (v->is_boolean()) out = v->boolean() ? 1.0 : 0.0;
      else if (v->is_number()) out = v->number();
      else throw std::invalid_argument(std::string(key) + " must be number, got " + python_type(*v));
    }
  };
  number("prefetch_timeout_base", result.prefetch_timeout_base);
  number("prefetch_timeout_per_ki_token", result.prefetch_timeout_per_ki_token);
  if (auto v = pop("hicache_storage_pass_prefix_keys")) {
    if (!v->is_boolean())
      throw std::invalid_argument("hicache_storage_pass_prefix_keys must be bool, got " + python_type(*v));
    result.hicache_storage_pass_prefix_keys = v->boolean();
  }
  return result;
}

std::string storage_model_name(const std::optional<std::string>& model_name,
                               const HostKVCache& host_pool, const std::string& kv_cache_dtype) {
  if (kv_cache_dtype.empty())
    throw std::invalid_argument(
        "HiCache storage keys require a resolved logical KV cache dtype, got ''.");
  std::string result;
  for (const auto& part : {model_name.value_or(""), host_pool.storage_format_tag.value_or(""),
                           "dtype_" + kv_cache_dtype}) {
    if (part.empty()) continue;
    if (!result.empty()) result += '-';
    result += part;
  }
  return result;
}

CacheControllerStorage::CacheControllerStorage(std::shared_ptr<HostPoolGroup> mem_pool_host,
                                               std::int64_t page_size,
                                               StorageSyncGroupFactory make_sync_group)
    : mem_pool_host_(std::move(mem_pool_host)), page_size_(page_size),
      make_sync_group_(std::move(make_sync_group)) {
  if (!mem_pool_host_) throw std::invalid_argument("HiCache storage requires a host pool group");
  if (page_size_ <= 0) throw std::invalid_argument("HiCache storage requires a positive page size");
}

CacheControllerStorage::~CacheControllerStorage() {
  storage_stop_event_ = true;
  prefetch_queue_.put(nullptr);
  backup_queue_.put(nullptr);
  prefetch_buffer_.put(nullptr);
  prefetch_sync_queue_.put(nullptr);
  for (auto& worker : workers_)
    if (worker->thread.joinable()) worker->thread.join();
}

HostKVCache& CacheControllerStorage::storage_host_pool() const {
  return *mem_pool_host_->get_entry().host_pool;
}

void CacheControllerStorage::attach_storage_backend(const std::string& storage_backend,
                                                    const HiCacheStorageConfig& storage_config,
                                                    std::int64_t prefetch_threshold) {
  if (enable_storage_) throw std::runtime_error("Storage backend already attached.");
  // Native scope: rejected by name rather than served differently.
  if (storage_config.unified_suffixes)
    throw std::invalid_argument("The unified HiCache storage key scheme is not implemented");
  if (storage_config.dcp_size > 1)
    throw std::invalid_argument("HiCache L3 with DCP is not implemented");
  // The hit/completion groups are created at attach; without them the ranks
  // would agree on nothing.
  if (storage_config.tp_size > 1 && !make_sync_group_)
    throw std::invalid_argument("HiCache storage at TP > 1 requires the storage CPU groups");
  for (const auto& entry : mem_pool_host_->entries())
    if (entry.host_pool && entry.host_pool->shared_allocation_domain())
      throw std::invalid_argument(
          "HiCache storage with a shared page-envelope host arena is not implemented (pool " +
          entry.name + ")");
  // A previous partial detach may have left workers alive.
  try {
    stop_storage_threads();
  } catch (const std::exception&) {
    std::throw_with_nested(std::runtime_error(
        "Cannot attach storage backend: previous detach did not stop storage threads cleanly."));
  }
  storage_config.validate();
  storage_backend_type_ = storage_backend;
  storage_config_ = storage_config;
  try {
    const auto anchor = mem_pool_host_->get_entry().host_pool;
    storage_backend_ = StorageBackendFactory::create_backend(storage_backend, storage_config_, anchor);
    storage_backend_->register_mem_pool_host(anchor);
    enable_storage_ = true;
    prefetch_threshold_ = std::max(prefetch_threshold, page_size_);
    // Leave half the pool for write-back; occupancy counts logical tokens.
    prefetch_capacity_limit_ = static_cast<std::int64_t>(0.5 * static_cast<double>(anchor->logical_size()));
    prefetch_tokens_occupied = 0;
    prefetch_hits_sync_group_ = make_sync_group_ ? make_sync_group_() : StorageAllReduceMin{};
    prefetch_completion_sync_group_ = make_sync_group_ ? make_sync_group_() : StorageAllReduceMin{};
    hits_schema_.reset();
    completion_schema_.reset();
    storage_stop_event_ = false;
    start_storage_threads();
  } catch (...) {
    try { stop_storage_threads(); } catch (...) { }
    prefetch_hits_sync_group_ = {};
    prefetch_completion_sync_group_ = {};
    storage_backend_.reset();
    storage_backend_type_.reset();
    enable_storage_ = false;
    throw;
  }
  // Register every pool, then fire once.
  for (const auto& entry : mem_pool_host_->entries())
    storage_backend_->register_mem_host_pool_v2(entry.host_pool, entry.name);
  storage_backend_->on_host_pools_registered();
}

void CacheControllerStorage::attach_storage_backend(const std::string& storage_backend,
                                                    std::int64_t prefetch_threshold,
                                                    const std::optional<std::string>& model_name,
                                                    StorageExtraConfig extra_config) {
  if (enable_storage_) throw std::runtime_error("Storage backend already attached.");
  if (!generate_storage_config_)
    throw std::logic_error("HiCache storage config generator is not installed");
  attach_storage_backend(storage_backend, generate_storage_config_(model_name, std::move(extra_config)),
                         prefetch_threshold);
}

void CacheControllerStorage::detach_storage_backend() {
  try {
    stop_storage_threads();
  } catch (const std::exception& error) {
    std::cerr << "HiCache: Stop storage threads failed: " << error.what() << '\n';
    std::throw_with_nested(std::runtime_error("Stop storage threads failed; detach aborted."));
  }
  prefetch_hits_sync_group_ = {};
  prefetch_completion_sync_group_ = {};
  hits_schema_.reset();
  completion_schema_.reset();
  storage_backend_.reset();
  storage_backend_type_.reset();
  enable_storage_ = false;
  storage_stop_event_ = false;
}

bool CacheControllerStorage::clear_storage_backend() {
  if (!enable_storage_) {
    std::cerr << "HiCache: Hierarchical cache storage backend is not enabled.\n";
    return false;
  }
  storage_backend_->clear();
  return true;
}

void CacheControllerStorage::register_host_pool_entry(PoolEntry entry) {
  const bool attached = enable_storage_ && storage_backend_;
  auto host_pool = entry.host_pool;
  const auto name = entry.name;
  const bool extra = !entry.is_primary_index_anchor;
  mem_pool_host_->add_entry(std::move(entry));
  if (extra) extra_host_mem_release_queues_.try_emplace(name);
  if (attached) storage_backend_->register_mem_host_pool_v2(host_pool, name);
}

void CacheControllerStorage::reset() {
  stop_storage_threads();
  if (enable_storage_) {
    clear_queues();
    prefetch_tokens_occupied = 0;
  }
  storage_stop_event_ = false;
  if (enable_storage_) start_storage_worker_threads();
}

void CacheControllerStorage::clear_queues() {
  prefetch_queue_.clear();
  backup_queue_.clear();
  prefetch_buffer_.clear();
  prefetch_sync_queue_.clear();
  prefetch_hit_queue_.clear();
  ack_prefetch_queue_.clear();
  ack_backup_queue_.clear();
  host_mem_release_queue_.clear();
  for (auto& [name, queue] : extra_host_mem_release_queues_) queue.clear();
}

void CacheControllerStorage::init_extra_host_mem_release_queues() {
  extra_host_mem_release_queues_.clear();
  const auto& anchor = mem_pool_host_->get_entry();
  for (const auto& entry : mem_pool_host_->entries()) {
    if (entry.name == anchor.name || entry.is_primary_index_anchor) continue;
    extra_host_mem_release_queues_.try_emplace(entry.name);
  }
}

void CacheControllerStorage::start_storage_threads() {
  if (!enable_storage_ || storage_stop_event_)
    throw std::logic_error("HiCache storage threads start only while attached and not stopping");
  clear_queues();
  init_extra_host_mem_release_queues();
  start_storage_worker_threads();
}

void CacheControllerStorage::start_storage_worker_threads() {
  {
    std::lock_guard lock(workers_mutex_);
    for (const auto& worker : workers_)
      if (worker->thread.joinable())
        throw std::logic_error("HiCache storage workers are still running");
    workers_.clear();
    storage_worker_failures_.clear();
  }
  // The IO worker starts before the sync thread, which checks its liveness.
  start_storage_worker("hicache-prefetch", &CacheControllerStorage::prefetch_thread_func);
  start_storage_worker("hicache-prefetch-io", &CacheControllerStorage::prefetch_io_aux_func);
  start_storage_worker("hicache-prefetch-sync", &CacheControllerStorage::prefetch_sync_thread_func);
  start_storage_worker("hicache-backup", &CacheControllerStorage::backup_thread_func);
}

void CacheControllerStorage::start_storage_worker(const std::string& name,
                                                  void (CacheControllerStorage::*target)()) {
  auto worker = std::make_unique<Worker>();
  worker->name = name;
  auto* raw = worker.get();
  {
    std::lock_guard lock(workers_mutex_);
    workers_.push_back(std::move(worker));
  }
  // An escaping exception is recorded by name and ends the worker; the tick's
  // dead-worker check fails the rank.
  raw->thread = std::thread([this, raw, target] {
    std::optional<std::string> failure;
    try {
      (this->*target)();
    } catch (const std::exception& error) {
      failure = error.what();
    } catch (...) {
      failure = "unknown exception";
    }
    if (failure)
      std::cerr << "HiCache storage worker " << raw->name << " exited on an exception: "
                << *failure << '\n';
    {
      std::lock_guard lock(workers_mutex_);
      if (failure) storage_worker_failures_[raw->name] = *failure;
      raw->done = true;
    }
    worker_exited_.notify_all();
    // For speed only: the sync worker's stop condition reads the IO worker's
    // liveness, so a worker exiting during a stop wakes it to re-check instead
    // of leaving it in its 1 s queue poll. Otherwise a flush or detach can wait
    // that poll out on a rank that does not reply, and the next request stalls
    // on it.
    if (storage_stop_event_) prefetch_sync_queue_.put(nullptr);
  });
}

bool CacheControllerStorage::worker_alive(const std::string& name) const {
  std::lock_guard lock(workers_mutex_);
  for (const auto& worker : workers_)
    if (worker->name == name) return !worker->done;
  return false;
}

std::vector<std::string> CacheControllerStorage::dead_storage_workers() const {
  std::lock_guard lock(workers_mutex_);
  std::vector<std::string> failed;
  for (const auto& [name, error] : storage_worker_failures_) failed.push_back(name);
  if (storage_stop_event_) return failed;
  for (const auto& worker : workers_)
    if (worker->done && std::find(failed.begin(), failed.end(), worker->name) == failed.end())
      failed.push_back(worker->name);
  return failed;
}

void CacheControllerStorage::stop_storage_threads() {
  // Do not clear the stop event unless every worker has stopped.
  storage_stop_event_ = true;
  prefetch_queue_.put(nullptr);
  backup_queue_.put(nullptr);
  prefetch_buffer_.put(nullptr);
  prefetch_sync_queue_.put(nullptr);
  std::unique_lock lock(workers_mutex_);
  worker_exited_.wait_until(lock, std::chrono::steady_clock::now() + STORAGE_STOP_JOIN, [&] {
    return std::all_of(workers_.begin(), workers_.end(), [](const auto& w) { return w->done; });
  });
  std::vector<std::string> alive;
  for (auto& worker : workers_) {
    if (!worker->done) alive.push_back(worker->name);
    else if (worker->thread.joinable()) worker->thread.join();
  }
  if (!alive.empty()) {
    std::string names;
    for (const auto& name : alive) names += (names.empty() ? "" : ", ") + name;
    std::cerr << "HiCache: Failed to stop storage threads cleanly within "
              << STORAGE_STOP_JOIN.count() << "s: " << names << '\n';
    throw std::runtime_error("Failed to stop HiCache storage threads cleanly.");
  }
  if (!storage_worker_failures_.empty()) {
    std::string message = "HiCache storage worker thread(s) exited on an exception: ";
    bool first = true;
    for (const auto& [name, error] : storage_worker_failures_) {
      message += (first ? "" : ", ") + name + " (" + error + ")";
      first = false;
    }
    throw std::runtime_error(message);
  }
  workers_.clear();
}

void CacheControllerStorage::all_reduce(std::span<std::int64_t> values,
                                        const StorageAllReduceMin& group) const {
  if (group) group(values);
}

// Ranks form one TP stage with identical registrations (no PP stage holding
// only its own windows), so the schema is agreed by checking that the sorted
// names hash identically on every rank; a difference fails loudly.
std::vector<std::string> CacheControllerStorage::host_pool_schema(const StorageAllReduceMin& group) {
  std::vector<std::string> names;
  for (const auto& entry : mem_pool_host_->entries()) names.push_back(entry.name);
  std::sort(names.begin(), names.end());
  names.erase(std::unique(names.begin(), names.end()), names.end());
  const auto digest = static_cast<std::int64_t>(fnv1a(names) >> 1);
  std::array<std::int64_t, 2> packed{digest, -digest};
  all_reduce(packed, group);
  if (packed[0] != digest || -packed[1] != digest)
    throw std::runtime_error("HiCache host pool names differ across ranks");
  return names;
}

// Scheduler-thread API.

CacheControllerStorage::PrefetchPtr CacheControllerStorage::prefetch(
    const std::string& request_id, std::vector<std::int64_t> new_input_tokens,
    std::optional<std::string> extra_key, std::optional<std::string> last_hash,
    std::optional<std::vector<std::string>> prefix_keys,
    std::optional<std::vector<PoolTransfer>> extra_pools, bool assume_stored,
    std::int64_t attempt_id) {
  if (!enable_storage_) throw std::logic_error("HiCache prefetch requires an attached storage backend");
  auto operation = std::make_shared<PrefetchOperation>(
      request_id, std::move(new_input_tokens), std::move(extra_key), std::move(last_hash),
      std::move(prefix_keys), std::move(extra_pools), assume_stored, attempt_id);
  prefetch_queue_.put(operation);
  return operation;
}

std::pair<std::int64_t, std::vector<std::string>> CacheControllerStorage::terminate_prefetch(
    PrefetchOperation& operation) {
  operation.mark_terminate();
  return operation.snapshot();
}

void CacheControllerStorage::append_host_mem_release(HostIndices host_indices,
                                                     std::span<const PoolTransfer> extra_pools) {
  auto split = [](StorageQueue<HostIndices>& queue, const HostIndices& indices, std::int64_t page) {
    if (!indices || indices->empty()) return;
    for (std::size_t i = 0; i < indices->size(); i += static_cast<std::size_t>(page))
      queue.put(slice(indices, i, i + static_cast<std::size_t>(page)));
  };
  if (host_indices)
    split(host_mem_release_queue_, host_indices, storage_host_pool().logical_page_size());
  for (const auto& transfer : extra_pools) {
    if (!transfer.host_indices || transfer.host_indices->empty()) continue;
    const auto* entry = find_entry(*mem_pool_host_, transfer.name);
    if (!entry || entry->is_primary_index_anchor || transfer.indices_from_pool) continue;
    auto it = extra_host_mem_release_queues_.find(transfer.name);
    if (it == extra_host_mem_release_queues_.end()) continue;
    split(it->second, transfer.host_indices, entry->host_pool->logical_page_size());
  }
}

std::int64_t CacheControllerStorage::write_storage(HostIndices host_indices,
                                                   std::vector<std::int64_t> token_ids,
                                                   std::vector<std::string> hash_value,
                                                   std::optional<std::vector<std::string>> prefix_keys,
                                                   std::optional<std::vector<PoolTransfer>> extra_pools) {
  if (!enable_storage_) throw std::logic_error("HiCache backup requires an attached storage backend");
  auto operation = std::make_shared<StorageOperation>(std::move(host_indices), std::move(token_ids),
                                                      std::nullopt, std::move(hash_value),
                                                      std::move(prefix_keys), std::move(extra_pools));
  const auto id = operation->id;
  backup_queue_.put(std::move(operation));
  return id;
}

bool CacheControllerStorage::prefetch_rate_limited() const {
  return prefetch_tokens_occupied >= prefetch_capacity_limit_;
}

bool CacheControllerStorage::can_fit_prefetch_host_buffers(const StorageOperation&,
                                                           std::int64_t need_size) const {
  return need_size <= storage_host_pool().logical_size();
}

HostIndices CacheControllerStorage::alloc_prefetch_host_buffers(StorageOperation& operation,
                                                                std::int64_t need_size) {
  auto host_indices = mem_pool_host_->alloc(need_size);
  if (host_indices) sync_prefetch_trailing_keys(operation, need_size);
  return host_indices;
}

std::pair<HostIndices, std::int64_t> CacheControllerStorage::allocate_storage_hit(
    StorageOperation& operation, std::int64_t hit_tokens, bool allow_partial, std::int64_t min_tokens,
    const std::function<std::int64_t(std::int64_t)>& evict_host) {
  auto host_indices = alloc_prefetch_host_buffers(operation, hit_tokens);
  if (!host_indices) {
    if (evict_host) evict_host(hit_tokens);
    host_indices = alloc_prefetch_host_buffers(operation, hit_tokens);
  }
  if (host_indices || !allow_partial) return {host_indices, hit_tokens};
  const auto available = mem_pool_host_->available_size();
  const auto alloc_len = std::min(hit_tokens, available - available % page_size_);
  if (alloc_len >= min_tokens) host_indices = alloc_prefetch_host_buffers(operation, alloc_len);
  return {host_indices, alloc_len};
}

void CacheControllerStorage::free_prefetch_host_buffers(StorageOperation& operation,
                                                        HostIndices host_indices) {
  mem_pool_host_->free(std::move(host_indices));
  if (!operation.pool_transfers) return;
  for (auto& transfer : *operation.pool_transfers) {
    if (transfer.indices_from_pool || !transfer.host_indices) continue;
    if (const auto* entry = find_entry(*mem_pool_host_, transfer.name))
      entry->host_pool->free(transfer.host_indices);
    transfer.host_indices.reset();
  }
}

bool CacheControllerStorage::should_backup(const PoolTransfer& transfer) const {
  if (!backup_skip()) return true;
  // Mamba/KDA state is TP-sharded even when the primary MLA KV is replicated.
  return transfer.name == kMambaPool;
}

void CacheControllerStorage::sync_prefetch_trailing_keys(StorageOperation& operation,
                                                         std::int64_t need_size) {
  if (!operation.pool_transfers) return;
  auto* prefetch = dynamic_cast<PrefetchOperation*>(&operation);
  const bool sidecar = prefetch && prefetch->sidecar_hash_values.has_value();
  const auto& hashes = sidecar && !prefetch->sidecar_hash_values->empty()
                           ? *prefetch->sidecar_hash_values
                           : operation.hash_value;
  sync_trailing_keys(*operation.pool_transfers, hashes,
                     sidecar ? prefetch->sidecar_hit_pages : need_size / page_size_);
}

// Re-align trailing-page keys to the actual hit and release a pre-allocated
// window tail that the hit no longer covers.
void CacheControllerStorage::sync_trailing_keys(std::vector<PoolTransfer>& pool_transfers,
                                                const std::vector<std::string>& all_hashes,
                                                std::int64_t kv_hit_pages) {
  for (auto& transfer : pool_transfers) {
    if (transfer.hit_policy == PoolHitPolicy::TrailingPages) {
      const std::int64_t trailing =
          transfer.keys && !transfer.keys->empty() ? static_cast<std::int64_t>(transfer.keys->size()) : 1;
      const auto end = static_cast<std::size_t>(std::max<std::int64_t>(0, kv_hit_pages));
      const auto begin = static_cast<std::size_t>(std::max<std::int64_t>(0, kv_hit_pages - trailing));
      transfer.keys = slice(all_hashes, begin, end);
    } else if (transfer.hit_policy == PoolHitPolicy::BlockGroups) {
      throw std::invalid_argument("Unsupported pool hit policy: block groups");
    } else {
      continue;
    }
    if (!transfer.host_indices || transfer.indices_from_pool) continue;
    const auto* entry = find_entry(*mem_pool_host_, transfer.name);
    const auto pool_page = entry ? entry->host_pool->logical_page_size() : page_size_;
    const auto needed = static_cast<std::size_t>(transfer.keys->size()) * static_cast<std::size_t>(pool_page);
    if (transfer.host_indices->size() > needed) {
      PoolTransfer tail{transfer.name, slice(transfer.host_indices, needed, transfer.host_indices->size()), {}};
      append_host_mem_release(nullptr, std::span<const PoolTransfer>(&tail, 1));
      transfer.host_indices = slice(transfer.host_indices, 0, needed);
    }
  }
}

void CacheControllerStorage::resolve_sidecar_kv_derived_pool_transfers(StorageOperation& operation) const {
  for (auto& transfer : *operation.pool_transfers)
    if (transfer.indices_from_pool == kKvPool) {
      transfer.host_indices = operation.host_indices;
      transfer.keys = operation.hash_value;
    }
}

void CacheControllerStorage::resolve_sidecar_nonkv_derived_pool_transfers(StorageOperation& operation) const {
  for (auto& transfer : *operation.pool_transfers) {
    if (!transfer.indices_from_pool || *transfer.indices_from_pool == kKvPool) continue;
    auto source = merge_source_transfers(*operation.pool_transfers, *transfer.indices_from_pool);
    if (!source)
      throw std::logic_error("Storage sidecar derived pool source missing: " + transfer.name +
                             " from " + *transfer.indices_from_pool + ".");
    transfer.host_indices = source->host_indices;
    if (!transfer.keys) transfer.keys = source->keys;
  }
}

// Worker: hit queries.

void CacheControllerStorage::prefetch_thread_func() {
  while (!storage_stop_event_ || !prefetch_queue_.empty()) {
    auto item = prefetch_queue_.get(kQueuePoll);
    if (!item || !*item) continue;
    auto& operation = **item;
    // The peers join the MIN below even when this rank's query fails or
    // the operation is cancelled: those answer 0 hits.
    std::vector<std::string> hash_value;
    std::int64_t storage_hit_count = 0;
    try {
      if (!operation.is_terminated() && !storage_stop_event_)
        std::tie(hash_value, storage_hit_count) = storage_hit_query(operation);
    } catch (const std::exception& error) {
      std::cerr << "HiCache storage query failed for request " << operation.request_id << ": "
                << error.what() << '\n';
      hash_value.clear();
      storage_hit_count = 0;
    }
    storage_hit_count = sync_prefetch_hit_query(operation, storage_hit_count);
    {
      std::lock_guard lock(operation.lock_);
      operation.hash_value = slice(hash_value, 0, static_cast<std::size_t>(storage_hit_count / page_size_));
      operation.storage_hit_count = storage_hit_count;
    }
    prefetch_hit_queue_.put(*item);
  }
}

std::pair<std::vector<std::string>, std::int64_t> CacheControllerStorage::storage_hit_query(
    PrefetchOperation& operation) {
  auto hash_value = mem_cache::get_storage_hash_str(
      operation.token_ids, operation.extra_key, std::nullopt, operation.last_hash,
      static_cast<std::size_t>(page_size_));
  operation.all_hash_values = hash_value;
  if (operation.assume_stored) {
    const auto pages = static_cast<std::int64_t>(hash_value.size());
    operation.pool_storage_result.update_kv_hit_pages(pages);
    operation.query_pool_hit_pages.clear();
    return {hash_value, pages * page_size_};
  }
  HiCacheStorageExtraInfo extra_info{operation.prefix_keys};
  PoolTransferResult hit_result;
  if (operation.pool_transfers && !operation.pool_transfers->empty())
    hit_result = storage_backend_->batch_exists_v2(hash_value, &*operation.pool_transfers, &extra_info);
  else
    hit_result.kv_hit_pages = storage_backend_->batch_exists(hash_value, &extra_info);
  const auto kv_hit_pages = hit_result.kv_hit_pages;
  operation.pool_storage_result.update_kv_hit_pages(kv_hit_pages);
  operation.pool_storage_result.restorable_prefix_pages = hit_result.restorable_prefix_pages;
  const auto& pool_hits = hit_result.extra_pool_hit_pages;
  const auto kv = pool_hits.find(kKvPool);
  operation.query_pool_hit_pages = {{kKvPool, kv != pool_hits.end() ? kv->second : kv_hit_pages}};
  if (operation.pool_transfers)
    for (const auto& transfer : *operation.pool_transfers)
      if (auto it = pool_hits.find(transfer.name); it != pool_hits.end())
        operation.query_pool_hit_pages[transfer.name] = it->second;
  return {slice(hash_value, 0, static_cast<std::size_t>(kv_hit_pages)), kv_hit_pages * page_size_};
}

// Hybrid hit-query sync: one MIN for the folded hit count
// (or one restorable flag per prefix length when a pool keeps trailing pages)
// and every host pool's own boundary.
std::int64_t CacheControllerStorage::sync_prefetch_hit_query(PrefetchOperation& operation,
                                                             std::int64_t storage_hit_count) {
  std::vector<std::int64_t> hits;
  const bool trailing = operation.pool_transfers &&
      std::any_of(operation.pool_transfers->begin(), operation.pool_transfers->end(),
                  [](const auto& t) { return t.hit_policy == PoolHitPolicy::TrailingPages; });
  if (trailing) {
    hits.assign(operation.token_ids.size() / static_cast<std::size_t>(page_size_) + 1, 0);
    hits[0] = 1;
    if (storage_hit_count > 0) {
      const auto hit_pages = storage_hit_count / page_size_;
      auto mark = [&](std::int64_t page) {
        if (page > 0 && page <= hit_pages && page < static_cast<std::int64_t>(hits.size()))
          hits[static_cast<std::size_t>(page)] = 1;
      };
      if (const auto& pages = operation.pool_storage_result.restorable_prefix_pages)
        for (auto page : *pages) mark(page);
      else
        for (std::int64_t page = 1; page <= hit_pages; ++page) mark(page);
    }
  } else {
    hits = {storage_hit_count};
  }
  if (!hits_schema_) hits_schema_ = host_pool_schema(prefetch_hits_sync_group_);
  const auto& pools = *hits_schema_;
  std::vector<std::int64_t> packed = hits;
  for (const auto& pool : pools) {
    auto it = operation.query_pool_hit_pages.find(pool);
    packed.push_back(it == operation.query_pool_hit_pages.end() ? kNoPoolVerdict : it->second);
  }
  all_reduce(packed, prefetch_hits_sync_group_);
  operation.query_pool_hit_pages.clear();
  for (std::size_t i = 0; i < pools.size(); ++i)
    if (packed[hits.size() + i] != kNoPoolVerdict)
      operation.query_pool_hit_pages[pools[i]] = packed[hits.size() + i];
  if (hits.size() == 1) return packed[0];
  std::int64_t best = 0;
  for (std::size_t i = 0; i < hits.size(); ++i)
    if (packed[i]) best = static_cast<std::int64_t>(i);
  return best * page_size_;
}

// Worker: page reads.

void CacheControllerStorage::prefetch_io_aux_func() {
  // After the stop event the queued operations are still taken, so every
  // rank publishes the acks of the same operations (no backend reads).
  while (!storage_stop_event_ || !prefetch_buffer_.empty()) {
    auto item = prefetch_buffer_.get(kQueuePoll);
    if (!item || !*item) continue;
    const auto& operation = *item;
    auto final_ack = [&] {
      prefetch_sync_queue_.put(std::make_shared<PrefetchAck>(
          PrefetchAck{operation->request_id, operation, std::nullopt, std::nullopt, true}));
    };
    try {
      page_transfer(*operation, operation);
    } catch (...) {
      std::cerr << "HiCache prefetch transfer failed for request " << operation->request_id
                << "; the prefetch IO worker exits\n";
      final_ack();
      throw;
    }
    final_ack();
  }
}

void CacheControllerStorage::page_transfer(PrefetchOperation& operation, const PrefetchPtr& owner) {
  auto lease = mem_pool_host_->layout_lease();
  const auto kv_completed_pages = page_transfer_kv(operation, owner);
  page_transfer_sidecar(operation, owner, kv_completed_pages);
}

std::int64_t CacheControllerStorage::page_transfer_kv(PrefetchOperation& operation, const PrefetchPtr& owner) {
  auto prefix_keys = operation.prefix_keys;
  std::vector<PoolTransfer> kv_derived;
  if (operation.pool_transfers)
    for (const auto& transfer : *operation.pool_transfers)
      if (transfer.indices_from_pool == kKvPool) kv_derived.push_back(transfer);
  bool all_success = true;
  std::int64_t completed_pages = 0;
  const auto page = static_cast<std::size_t>(page_size_);
  for (std::size_t i = 0; i < operation.hash_value.size(); i += STORAGE_BATCH_SIZE) {
    // Keep producing one ack per batch after a failure: the peers' sync
    // threads reduce the same number of acks.
    if (all_success && (operation.is_terminated() || storage_stop_event_)) all_success = false;
    if (all_success) {
      const auto batch_hashes = slice(operation.hash_value, i, i + STORAGE_BATCH_SIZE);
      const auto batch_host = slice(operation.host_indices, i * page, (i + batch_hashes.size()) * page);
      const HiCacheStorageExtraInfo extra_info{prefix_keys};
      std::int64_t hit_pages = 0;
      try {
        hit_pages = page_transfer_kv_batch(operation, batch_hashes, batch_host, extra_info, kv_derived);
      } catch (const std::exception& error) {
        std::cerr << "HiCache prefetch transfer failed for request " << operation.request_id << ": "
                  << error.what() << '\n';
        hit_pages = 0;
      }
      if (hit_pages != static_cast<std::int64_t>(batch_hashes.size())) all_success = false;
      append(prefix_keys, batch_hashes);
      completed_pages += hit_pages;
    }
    prefetch_sync_queue_.put(std::make_shared<PrefetchAck>(
        PrefetchAck{operation.request_id, owner, completed_pages * page_size_, std::nullopt, std::nullopt}));
  }
  return completed_pages;
}

std::int64_t CacheControllerStorage::page_transfer_kv_batch(
    PrefetchOperation& operation, const std::vector<std::string>& batch_hashes,
    const HostIndices& batch_host_indices, const HiCacheStorageExtraInfo& extra_info,
    const std::vector<PoolTransfer>& kv_derived_transfers) {
  std::int64_t hits = generic_page_get(operation, batch_hashes, batch_host_indices);
  if (!kv_derived_transfers.empty()) {
    std::vector<PoolTransfer> current;
    for (const auto& transfer : kv_derived_transfers)
      current.push_back(PoolTransfer{transfer.name, batch_host_indices, {}, {}, batch_hashes});
    for (const auto& [name, pages] : count_pool_hits(storage_backend_->batch_get_v2(current, &extra_info)))
      hits = std::min(hits, pages);
  }
  return hits;
}

std::int64_t CacheControllerStorage::generic_page_get(PrefetchOperation& operation,
                                                      const std::vector<std::string>& hash_values,
                                                      const HostIndices& host_indices) {
  auto& host_pool = storage_host_pool();
  // One dummy flat data page of the storage host pool per hash value.
  std::vector<HostKVCache::DummyFlatDataPage> pages;
  std::vector<std::span<std::byte>> targets;
  pages.reserve(hash_values.size());
  targets.reserve(hash_values.size());
  for (std::size_t i = 0; i < hash_values.size(); ++i) {
    pages.push_back(host_pool.get_dummy_flat_data_page_bytes());
    targets.push_back(pages.back().bytes);
  }
  const auto results = storage_backend_->batch_get(hash_values, targets);
  std::int64_t count = 0;
  for (std::size_t i = 0; i < hash_values.size(); ++i) {
    if (i >= results.size() || !results[i]) {
      std::cerr << "HiCache: Prefetch operation " << operation.request_id
                << " failed to retrieve page " << hash_values[i] << ".\n";
      break;
    }
    if (operation.is_terminated()) break;
    host_pool.set_from_flat_data_page(host_indices->at(i * static_cast<std::size_t>(page_size_)),
                                      pages[i].bytes);
    ++count;
  }
  return count;
}

void CacheControllerStorage::page_transfer_sidecar(PrefetchOperation& operation, const PrefetchPtr& owner,
                                                   std::int64_t kv_completed_pages) {
  if (!operation.pool_transfers) return;
  std::map<std::string, std::int64_t> pool_hits;
  // Sidecars only after the whole KV span landed, so pools stay aligned.
  if (!operation.is_terminated() && !storage_stop_event_ &&
      kv_completed_pages == static_cast<std::int64_t>(operation.hash_value.size())) {
    const auto& sidecar_hashes = operation.sidecar_hash_values && !operation.sidecar_hash_values->empty()
                                     ? *operation.sidecar_hash_values
                                     : operation.hash_value;
    const auto sidecar_hit_pages =
        operation.sidecar_hash_values ? operation.sidecar_hit_pages : kv_completed_pages;
    std::vector<PoolTransfer> nonkv;
    std::vector<std::size_t> positions;
    for (std::size_t i = 0; i < operation.pool_transfers->size(); ++i)
      if ((*operation.pool_transfers)[i].indices_from_pool != kKvPool) {
        nonkv.push_back((*operation.pool_transfers)[i]);
        positions.push_back(i);
      }
    sync_trailing_keys(nonkv, sidecar_hashes, sidecar_hit_pages);
    for (std::size_t i = 0; i < positions.size(); ++i) (*operation.pool_transfers)[positions[i]] = nonkv[i];
    resolve_sidecar_nonkv_derived_pool_transfers(operation);
    nonkv.clear();
    for (auto i : positions) nonkv.push_back((*operation.pool_transfers)[i]);
    try {
      PoolIoResults results;
      for (const auto& [extra_info, transfers] :
           trailing_chain_groups(operation.prefix_keys, sidecar_hashes, nonkv))
        merge_results(results, storage_backend_->batch_get_v2(transfers, &extra_info));
      pool_hits = count_pool_hits(results);
    } catch (const std::exception& error) {
      std::cerr << "HiCache sidecar prefetch failed for request " << operation.request_id << ": "
                << error.what() << '\n';
    }
  }
  // One ack even when cancelled: the peers reduce the same sequence.
  prefetch_sync_queue_.put(std::make_shared<PrefetchAck>(
      PrefetchAck{operation.request_id, owner, std::nullopt, std::move(pool_hits), std::nullopt}));
}

// Worker: rank agreement on acks.

void CacheControllerStorage::prefetch_sync_thread_func() {
  // Runs until stopped and this rank's IO worker has exited with its acks
  // consumed: an ack it still owes is one the peers reduce too.
  auto should_run = [&] {
    if (!storage_stop_event_) return true;
    return worker_alive("hicache-prefetch-io") || !prefetch_sync_queue_.empty();
  };
  while (should_run()) {
    auto item = prefetch_sync_queue_.get(kQueuePoll);
    if (!item || !*item) continue;
    reduce_prefetch_ack(**item);
    ack_prefetch_queue_.put(*item);
  }
}

void CacheControllerStorage::reduce_prefetch_ack(PrefetchAck& ack) {
  if (ack.completed_tokens) {
    std::array<std::int64_t, 1> value{*ack.completed_tokens};
    all_reduce(value, prefetch_completion_sync_group_);
    ack.completed_tokens = value[0];
  }
  if (ack.pool_hits) {
    if (!completion_schema_) completion_schema_ = host_pool_schema(prefetch_completion_sync_group_);
    const auto& names = *completion_schema_;
    std::vector<std::int64_t> packed;
    for (const auto& name : names) {
      auto it = ack.pool_hits->find(name);
      packed.push_back(it == ack.pool_hits->end() ? 0 : it->second);
    }
    all_reduce(packed, prefetch_completion_sync_group_);
    for (std::size_t i = 0; i < names.size(); ++i) (*ack.pool_hits)[names[i]] = packed[i];
  }
}

// Worker: backups (hybrid, every TP rank).

void CacheControllerStorage::backup_thread_func() {
  while (!storage_stop_event_) {
    auto item = backup_queue_.get(kQueuePoll);
    if (!item || !*item) continue;
    try {
      auto lease = mem_pool_host_->layout_lease();
      page_backup(**item);
    } catch (const std::exception& error) {
      std::cerr << "HiCache backup failed after " << (*item)->completed_tokens.load() << " tokens: "
                << error.what() << '\n';
    }
    ack_backup_queue_.put(*item);
  }
}

void CacheControllerStorage::page_backup(StorageOperation& operation) {
  if (storage_stop_event_) return;
  // Primary KV only on the writer rank; rank-sharded sidecars on every rank.
  std::vector<std::size_t> positions;
  if (operation.pool_transfers)
    for (std::size_t i = 0; i < operation.pool_transfers->size(); ++i)
      if (should_backup((*operation.pool_transfers)[i])) positions.push_back(i);
  PoolIoResults results;
  if (!positions.empty()) {
    resolve_sidecar_kv_derived_pool_transfers(operation);
    resolve_sidecar_nonkv_derived_pool_transfers(operation);
    std::vector<PoolTransfer> backup;
    for (auto i : positions) backup.push_back((*operation.pool_transfers)[i]);
    for (const auto& [extra_info, transfers] :
         trailing_chain_groups(operation.prefix_keys, operation.hash_value, backup)) {
      if (storage_stop_event_) break;
      merge_results(results, storage_backend_->batch_set_v2(transfers, &extra_info));
    }
    operation.pool_storage_result.update_extra_pool_hit_pages(count_pool_hits(results));
  }
  if (!backup_skip()) {
    page_backup_kv(operation);
    return;
  }
  bool sidecar_ok = !positions.empty();
  if (sidecar_ok) {
    for (auto i : positions) {
      const auto& transfer = (*operation.pool_transfers)[i];
      auto it = results.find(transfer.name);
      std::size_t expected = transfer.keys ? transfer.keys->size() : 0;
      if (expected == 0 && transfer.host_indices) expected = transfer.host_indices->size();
      if (it == results.end() || it->second.size() != expected ||
          !std::all_of(it->second.begin(), it->second.end(), [](bool ok) { return ok; })) {
        sidecar_ok = false;
        break;
      }
    }
    if (!sidecar_ok)
      std::cerr << "HiCache: Write sidecar pages to storage failed (operation " << operation.id
                << "); the sidecar span stays un-backed.\n";
  }
  operation.completed_tokens =
      sidecar_ok ? static_cast<std::int64_t>(operation.hash_value.size()) * page_size_ : 0;
}

void CacheControllerStorage::page_backup_kv(StorageOperation& operation) {
  auto prefix_keys = operation.prefix_keys;
  const auto page = static_cast<std::size_t>(page_size_);
  for (std::size_t start = 0; start < operation.hash_value.size(); start += STORAGE_BATCH_SIZE) {
    if (storage_stop_event_) break;  // the ack carries what completed
    const auto batch_hashes = slice(operation.hash_value, start, start + STORAGE_BATCH_SIZE);
    const auto batch_host = slice(operation.host_indices, start * page, (start + batch_hashes.size()) * page);
    if (!generic_page_set(batch_hashes, batch_host)) {
      std::cerr << "HiCache: Write page to storage: " << batch_hashes.size() << " pages failed.\n";
      break;
    }
    append(prefix_keys, batch_hashes);
    operation.completed_tokens += page_size_ * static_cast<std::int64_t>(batch_hashes.size());
  }
}

bool CacheControllerStorage::generic_page_set(const std::vector<std::string>& hash_values,
                                              const HostIndices& host_indices) {
  const auto& host_pool = storage_host_pool();
  const auto bytes = static_cast<std::size_t>(host_pool.flat_data_page_bytes());
  std::vector<std::vector<std::byte>> pages(hash_values.size(), std::vector<std::byte>(bytes));
  std::vector<std::span<const std::byte>> values;
  for (std::size_t i = 0; i < hash_values.size(); ++i) {
    host_pool.get_data_page(host_indices->at(i * static_cast<std::size_t>(page_size_)), pages[i]);
    values.emplace_back(pages[i]);
  }
  return storage_backend_->batch_set(hash_values, values);
}

}  // namespace qvac_grid
