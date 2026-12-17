#include "qvac_grid/managers/hicache_controller.h"
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <exception>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
namespace {
std::int64_t count(const HostIndices& indices) {
  if (!indices) throw std::invalid_argument("HiCache indices must be resolved");
  return static_cast<std::int64_t>(indices->size());
}
at::Tensor index_tensor(const HostIndices& indices, bool pinned) {
  auto result = at::empty({count(indices)}, at::TensorOptions().dtype(at::kLong).pinned_memory(pinned));
  std::copy(indices->begin(), indices->end(), result.template data_ptr<std::int64_t>());
  return result;
}
const HiCacheDevicePool& device_pool(const PoolEntry& entry) {
  if (!entry.device_pool || !entry.device_pool->transfer ||
      entry.device_pool->transfer->host_pool != entry.host_pool ||
      entry.device_pool->size_per_token < 0)
    throw std::invalid_argument("HiCache device pool binding missing or mismatched: " + entry.name);
  return *entry.device_pool;
}
void add_bytes(std::int64_t& total, std::int64_t rows, std::int64_t bytes) {
  if (rows < 0 || bytes < 0 || (bytes && rows > (std::numeric_limits<std::int64_t>::max() - total) / bytes))
    throw std::overflow_error("HiCache transferred byte count overflow");
  total += rows * bytes;
}
}  // namespace

namespace {
std::shared_ptr<HostPoolGroup> require_group(std::shared_ptr<HostPoolGroup> group) {
  if (!group) throw std::invalid_argument("HiCacheController requires a host pool");
  return group;
}
}  // namespace

HiCacheController::HiCacheController(std::shared_ptr<HostPoolGroup> group, int layers,
    std::string backend, c10::DeviceIndex device, StorageSyncGroupFactory make_storage_sync_group)
    : host_group_(require_group(std::move(group))), io_backend_(std::move(backend)),
      transfer_layer_id_max_(layers), device_(device),
      layer_done_counter_(layers, [] { return make_cuda_cache_event(); }),
      engine_(io_backend_, device),
      storage_(host_group_, host_group_->get_entry().host_pool->logical_page_size(),
               std::move(make_storage_sync_group)) {
  for (const auto& entry : host_group_->entries()) device_pool(entry);
}
HiCacheController::~HiCacheController() = default;
void HiCacheController::check_usable() const {
  if (failed_) throw std::runtime_error("HiCache transfer failed; rank must shut down");
}

std::optional<HiCacheController::HostAllocation> HiCacheController::allocate_host_transfers(
    HostIndices device, std::span<PoolTransfer> extras) {
  if (!extras.empty()) throw std::invalid_argument("Side-pool transfers require HybridCacheController.");
  auto host = host_group_->alloc(count(device));
  if (!host) return {};
  return HostAllocation{std::move(host), {}};
}

HostIndices HiCacheController::write(HostIndices device, std::optional<std::int64_t> priority,
    std::int64_t node, std::span<PoolTransfer> extras, bool flush) {
  check_usable();
  write_queue_.reserve(write_queue_.size() + 1);
  std::vector<bool> existing;
  for (const auto& t : extras) existing.push_back(bool(t.host_indices) || bool(t.indices_from_pool));
  auto allocation = allocate_host_transfers(device, extras);
  if (!allocation) return {};
  auto host = allocation->indices;
  // The tree owns allocated indices after return. Until then allocation
  // failures unwind here; a failed DMA drains and poisons the controller.
  CacheOperation::Ptr operation;
  try { operation = std::make_shared<CacheOperation>(host, device, node, priority); }
  catch (...) {
    auto error = std::current_exception();
    for (std::size_t i = 0; i < allocation->transfers.size(); ++i) {
      const auto& t = allocation->transfers[i];
      if (!existing[i] && t.host_indices)
        { try { host_group_->free(t.host_indices, t.name); } catch (...) { }
          extras[i].host_indices.reset(); }
    }
    try { host_group_->free(host); } catch (...) { }
    std::rethrow_exception(error);
  }
  if (!allocation->transfers.empty()) operation->pool_transfers = std::move(allocation->transfers);
  write_queue_.push_back(std::move(operation));
  if (flush) start_writing();
  return host;
}

bool HiCacheController::resolve_device_transfers(std::span<PoolTransfer> extras,
                                                HostIndices, HostIndices) {
  if (!extras.empty()) throw std::invalid_argument("Side-pool transfers require HybridCacheController.");
  return true;
}

HostIndices HiCacheController::load(HostIndices host, std::optional<std::int64_t> priority,
    std::int64_t node, std::span<PoolTransfer> extras, HostIndices device, HostIndices anchor) {
  check_usable();
  load_queue_.reserve(load_queue_.size() + 1);
  // Caller descriptors are mutated in place; queue storage is reserved before
  // any slots.
  std::vector<PoolTransfer> snapshot(extras.begin(), extras.end());
  std::vector<bool> existing;
  for (const auto& t : extras) existing.push_back(bool(t.device_indices) || bool(t.indices_from_pool));
  const bool caller_owned = bool(device);
  const auto& pool = device_pool(host_group_->get_entry());
  if (caller_owned && count(device) != count(host))
    throw std::invalid_argument("HiCache load source/destination size mismatch");
  if (!caller_owned) {
    if (count(host) == 0) device = std::make_shared<const std::vector<std::int64_t>>();
    else {
      if (!pool.alloc || !pool.free) throw std::invalid_argument("HiCache anchor allocator missing");
      device = pool.alloc(count(host));
      if (!device) return {};
    }
  }
  bool resolved;
  try {
    resolved = resolve_device_transfers(extras, anchor ? anchor : device, host);
  } catch (...) {
    if (!caller_owned && count(host)) pool.free(device);
    throw;
  }
  if (!resolved) {
    if (!caller_owned && count(host)) pool.free(device);
    return {};
  }
  CacheOperation::Ptr operation;
  try { operation = std::make_shared<CacheOperation>(host, device, node, priority); }
  catch (...) {
    auto error = std::current_exception();
    for (std::size_t i = 0; i < extras.size(); ++i) {
      const auto& t = extras[i];
      if (!existing[i] && t.device_indices)
        { try { device_pool(host_group_->get_entry(t.name)).free(t.device_indices); } catch (...) { }
          extras[i].device_indices.reset(); }
    }
    if (!caller_owned && count(host)) try { pool.free(device); } catch (...) { }
    std::rethrow_exception(error);
  }
  for (std::size_t i = 0; i < extras.size(); ++i) {
    snapshot[i].host_indices = extras[i].host_indices;
    snapshot[i].device_indices = extras[i].device_indices;
  }
  if (!snapshot.empty()) operation->pool_transfers = std::move(snapshot);
  load_queue_.push_back(std::move(operation));
  return device;
}

void HiCacheController::fence(const std::optional<c10::cuda::CUDAStream>& producer,
                            c10::cuda::CUDAStream consumer) {
  if (!producer) return;
  auto event = make_cuda_cache_event();
  { c10::cuda::CUDAStreamGuard guard(*producer); event->record(); }
  { c10::cuda::CUDAStreamGuard guard(consumer); event->wait(); }
}

std::vector<L2Transfer> HiCacheController::l2_transfers(const CacheOperation& op, bool loading) {
  std::vector<L2Transfer> transfers;
  auto append = [&](const PoolEntry& entry, HostIndices host, HostIndices device) {
    if (!host || !device) throw std::invalid_argument("Unresolved L2 transfer for " + entry.name);
    if (host->empty() && device->empty()) return;
    const auto& pool = device_pool(entry);
    auto h = index_tensor(host, io_backend_ == "kernel");
    auto d = index_tensor(device, io_backend_ == "kernel");
    if (io_backend_ == "kernel") {
      d = d.to(pool.transfer->device, at::kLong, true);
      if (loading || !pool.transfer->can_use_write_back_jit ||
          (pool.transfer->layout != "page_first" && pool.transfer->layout != "page_unified"))
        h = h.to(pool.transfer->device, at::kLong, true);
    } else if (pool.transfer->layout == "layer_first") {
      auto [sorted, order] = h.sort();
      h = sorted;
      d = d.index_select(0, order);
    } else if (pool.transfer->layout != "page_first_direct") {
      throw std::invalid_argument("Unsupported host layout for direct HiCache: " + pool.transfer->layout);
    }
    transfers.push_back({pool.transfer, h, d, pool.layer_mapper, false, pool.device_translate});
  };
  append(host_group_->get_entry(), op.host_indices, op.device_indices);
  for (const auto& transfer : op.pool_transfers.value_or(std::vector<PoolTransfer>{}))
    append(host_group_->get_entry(transfer.name), transfer.host_indices, transfer.device_indices);
  if (loading) {
    const auto targets = transfers;
    for (const auto& entry : host_group_->entries()) {
      const auto& pool = device_pool(entry);
      auto target = std::find_if(targets.begin(), targets.end(), [&](const auto& t) { return t.pool == pool.transfer; });
      if (target == targets.end() || !target->layer_mapper) continue;
      for (std::size_t depth = 0; depth < pool.packed_draft_pools.size(); ++depth) {
        auto layer = target->layer_mapper(transfer_layer_id_max_ + static_cast<int>(depth));
        if (!layer) continue;
        const int expected = std::min(static_cast<int>(depth), transfer_layer_id_max_ - 1);
        transfers.push_back({pool.packed_draft_pools[depth], target->host_indices,
            target->device_indices, [expected, layer](int i) -> std::optional<int> {
              return i == expected ? layer : std::nullopt;
            }, true, {}});
      }
    }
  }
  return transfers;
}

HiCacheAck HiCacheController::acknowledgement(const CacheOperation& op,
                                             const TransferCompletion& completion) const {
  HiCacheAck ack{completion.start_event, completion.finish_event, op.node_ids,
      count(op.device_indices), completion.timing_enabled, std::map<std::string, std::int64_t>{}, 0};
  const auto& anchor = host_group_->get_entry();
  (*ack.num_tokens_by_pool)[anchor.name] = count(op.device_indices);
  add_bytes(ack.num_bytes, count(op.device_indices), device_pool(anchor).size_per_token);
  std::map<std::string, std::int64_t> source_len{{anchor.name, count(op.device_indices)}};
  const auto extras = op.pool_transfers.value_or(std::vector<PoolTransfer>{});
  for (const auto& t : extras) if (!t.indices_from_pool && t.host_indices) {
    source_len[t.name] += count(t.host_indices);
    (*ack.num_tokens_by_pool)[t.name] += count(t.host_indices);
  }
  for (const auto& t : extras)
    add_bytes(ack.num_bytes, t.indices_from_pool ? source_len[*t.indices_from_pool] :
        (t.host_indices ? count(t.host_indices) : 0), device_pool(host_group_->get_entry(t.name)).size_per_token);
  return ack;
}

void HiCacheController::start_writing() {
  check_usable();
  if (write_queue_.empty()) return;
  c10::cuda::CUDAGuard guard(device_);
  try {
    auto op = CacheOperation::merge_ops(write_queue_);
    auto transfers = l2_transfers(*op, false);
    write_queue_.clear();
    fence(write_fence_stream_, engine_.device_to_host_stream());
    auto completion = engine_.submit_device_to_host(transfers);
    if (record_host_transfer) record_host_transfer(completion.finish_event, transfers, false);
    ack_write_queue_.push_back(acknowledgement(*op, completion));
  } catch (...) { failed_ = true; throw; }
}
int HiCacheController::start_loading() {
  check_usable();
  if (load_queue_.empty()) return -1;
  c10::cuda::CUDAGuard guard(device_);
  try {
    const auto producer = layer_done_counter_.update_producer();
    auto op = CacheOperation::merge_ops(load_queue_);
    auto transfers = l2_transfers(*op, true);
    load_queue_.clear();
    auto& events = layer_done_counter_.event(producer);
    events.start_event()->record();
    fence(load_fence_stream_, engine_.host_to_device_stream());
    auto completion = engine_.submit_host_to_device(transfers, transfer_layer_id_max_,
        events.start_event(), [&](int layer) { events.complete(layer); });
    if (record_host_transfer) record_host_transfer(completion.finish_event, transfers, true);
    if (end_load_reservations) end_load_reservations();
    ack_load_queue_.push_back(acknowledgement(*op, completion));
    return producer;
  } catch (...) { failed_ = true; throw; }
}
void HiCacheController::reset() {
  check_usable();
  engine_.synchronize();
  write_queue_.clear(); load_queue_.clear();
  ack_write_queue_.clear(); ack_load_queue_.clear();
  storage_.reset();
}
std::int64_t HiCacheController::evict_host(HostIndices indices, bool backup_only) {
  if (!backup_only) throw std::invalid_argument("Other eviction policies are not supported yet.");
  return host_group_->free(std::move(indices));
}

std::optional<HiCacheController::HostAllocation> HybridCacheController::allocate_host_transfers(
    HostIndices device, std::span<PoolTransfer> extras) {
  std::vector<PoolTransfer> snapshot(extras.begin(), extras.end());
  auto host = host_group_->alloc(count(device));
  if (!host) return {};
  bool resolved;
  try {
    resolved = extras.empty() || host_group_->resolve_host_transfers(extras, device, host);
  } catch (...) { host_group_->free(host); throw; }
  if (!resolved) { host_group_->free(host); return {}; }
  for (std::size_t i = 0; i < extras.size(); ++i) {
    snapshot[i].host_indices = extras[i].host_indices;
    snapshot[i].device_indices = extras[i].device_indices;
  }
  return HostAllocation{std::move(host), std::move(snapshot)};
}

bool HybridCacheController::resolve_device_transfers(std::span<PoolTransfer> extras,
                                                    HostIndices device, HostIndices host) {
  struct Allocation { PoolTransfer* transfer; std::shared_ptr<const HiCacheDevicePool> pool; HostIndices ids; };
  std::vector<Allocation> allocated;
  allocated.reserve(extras.size());
  auto rollback = [&] {
    std::exception_ptr error;
    while (!allocated.empty()) {
      auto a = std::move(allocated.back()); allocated.pop_back();
      a.transfer->device_indices.reset();
      try { a.pool->free(std::move(a.ids)); } catch (...) { if (!error) error = std::current_exception(); }
    }
    if (error) std::rethrow_exception(error);
  };
  try {
    for (auto& t : extras) {
      if (t.indices_from_pool || t.device_indices || !t.host_indices) continue;
      const auto& entries = host_group_->entries();
      auto entry = std::find_if(entries.begin(), entries.end(), [&](const auto& e) { return e.name == t.name; });
      if (entry == entries.end()) continue;
      auto pool = entry->device_pool;
      if (!pool || !pool->alloc || !pool->free) throw std::invalid_argument("HiCache side allocator missing: " + t.name);
      auto indices = pool->alloc(count(t.host_indices));
      if (!indices && pool->evict) { pool->evict(count(t.host_indices)); indices = pool->alloc(count(t.host_indices)); }
      if (!indices) { rollback(); return false; }
      t.device_indices = indices;
      allocated.push_back({&t, pool, std::move(indices)});
    }
    for (auto& t : extras) {
      if (!t.indices_from_pool) continue;
      if (*t.indices_from_pool == host_group_->get_entry().name) {
        t.host_indices = host;
        if (!t.device_indices) t.device_indices = device;
      } else {
        auto source = merge_source_transfers(extras, *t.indices_from_pool);
        if (!source) { rollback(); return false; }
        t.host_indices = source->host_indices;
        if (!t.device_indices) t.device_indices = source->device_indices;
      }
    }
  } catch (...) {
    auto error = std::current_exception();
    try { rollback(); } catch (...) { }
    std::rethrow_exception(error);
  }
  return true;
}

}  // namespace qvac_grid
