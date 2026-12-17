#include "qvac_grid/mem_cache/host_pool_group.h"
#include <algorithm>
#include <exception>
#include <stdexcept>

namespace qvac_grid {

std::optional<PoolTransfer> merge_source_transfers(
    std::span<const PoolTransfer> transfers, const std::string& pool) {
  std::vector<const PoolTransfer*> sources;
  for (const auto& t : transfers)
    if (!t.indices_from_pool && t.name == pool) sources.push_back(&t);
  if (sources.empty()) return {};
  if (sources.size() == 1) return *sources.front();
  auto cat = [&](HostIndices PoolTransfer::*member) -> HostIndices {
    auto result = std::make_shared<std::vector<std::int64_t>>();
    for (const auto* source : sources) {
      const auto& part = source->*member;
      if (!part) return {};
      result->insert(result->end(), part->begin(), part->end());
    }
    return result;
  };
  PoolTransfer result{pool, cat(&PoolTransfer::host_indices),
                      cat(&PoolTransfer::device_indices), {}, {}, sources.front()->hit_policy};
  result.keys.emplace();
  for (const auto* source : sources) {
    if (!source->keys) { result.keys.reset(); break; }
    result.keys->insert(result.keys->end(), source->keys->begin(), source->keys->end());
  }
  return result;
}

HostPoolGroup::HostPoolGroup(std::vector<PoolEntry> entries) : entries_(std::move(entries)) {
  if (entries_.empty()) throw std::invalid_argument("HostPoolGroup requires at least one pool entry");
  bool anchored = false;
  for (std::size_t i = 0; i < entries_.size(); ++i) {
    const auto& entry = entries_[i];
    if (!entry.host_pool) throw std::invalid_argument("HostPoolGroup requires a host pool");
    if (!entry_map_.emplace(entry.name, i).second)
      throw std::invalid_argument("HostPoolGroup pool names must be unique");
    if (entry.is_primary_index_anchor) {
      if (anchored) throw std::invalid_argument("HostPoolGroup requires at most one anchor pool");
      anchor_ = i;
      anchored = true;
    }
  }
}

void HostPoolGroup::add_entry(PoolEntry entry) {
  if (!entry.host_pool || entry.is_primary_index_anchor || entry_map_.contains(entry.name))
    throw std::invalid_argument("Cannot add missing/duplicate pool or replace HostPoolGroup anchor");
  auto [it, inserted] = entry_map_.emplace(entry.name, entries_.size());
  (void)inserted;
  try { entries_.push_back(std::move(entry)); }
  catch (...) { entry_map_.erase(it); throw; }
}

PoolEntry& HostPoolGroup::get_entry(const std::optional<std::string>& name) {
  return entries_.at(name ? entry_map_.at(*name) : anchor_);
}
const PoolEntry& HostPoolGroup::get_entry(const std::optional<std::string>& name) const {
  return entries_.at(name ? entry_map_.at(*name) : anchor_);
}
HostIndices HostPoolGroup::alloc(std::int64_t size, const std::optional<std::string>& pool,
                                const std::function<void(std::int64_t)>& reclaim) {
  // Retain the pool across callbacks, which may extend the group.
  auto host_pool = get_entry(pool).host_pool;
  auto result = host_pool->alloc(size);
  if (!result && reclaim) { reclaim(size); result = host_pool->alloc(size); }
  return result;
}
std::int64_t HostPoolGroup::free(HostIndices indices, const std::optional<std::string>& pool) {
  return get_entry(pool).host_pool->free(std::move(indices));
}
std::int64_t HostPoolGroup::available_size(const std::optional<std::string>& pool) const {
  return get_entry(pool).host_pool->available_size();
}
void HostPoolGroup::clear() {
  for (auto& entry : entries_) entry.host_pool->clear();
}

bool HostPoolGroup::resolve_host_transfers(std::span<PoolTransfer> transfers,
                                         HostIndices primary_device, HostIndices primary_host) {
  if (transfers.empty()) return false;
  std::vector<std::pair<PoolTransfer*, HostIndices>> allocated;
  std::vector<PoolTransfer*> sorted, derived;
  // Reserve bookkeeping before allocating any pool slots.
  allocated.reserve(transfers.size());
  sorted.reserve(transfers.size());
  derived.reserve(transfers.size());
  for (auto& t : transfers) sorted.push_back(&t);
  std::stable_sort(sorted.begin(), sorted.end(), [](auto* a, auto* b) { return a->name < b->name; });
  auto rollback = [&] {
    std::exception_ptr error;
    while (!allocated.empty()) {
      auto [t, indices] = std::move(allocated.back());
      allocated.pop_back();
      t->host_indices.reset();
      try { free(std::move(indices), t->name); }
      catch (...) { if (!error) error = std::current_exception(); }
    }
    if (error) std::rethrow_exception(error);
  };
  try {
    for (auto* t : sorted) {
      if (t->indices_from_pool) { derived.push_back(t); continue; }
      if (t->host_indices || !t->device_indices || !entry_map_.contains(t->name)) continue;
      const auto reclaim = get_entry(t->name).host_evict_fn;
      auto indices = alloc(static_cast<std::int64_t>(t->device_indices->size()), t->name, reclaim);
      if (!indices) { rollback(); return false; }
      t->host_indices = indices;
      allocated.emplace_back(t, std::move(indices));
    }
    for (auto* t : derived) {
      if (*t->indices_from_pool == get_entry().name) {
        t->host_indices = primary_host;
        if (!t->device_indices) t->device_indices = primary_device;
      } else {
        auto source = merge_source_transfers(transfers, *t->indices_from_pool);
        if (!source) { rollback(); return false; }
        t->host_indices = source->host_indices;
        if (!t->device_indices) t->device_indices = source->device_indices;
      }
    }
  } catch (...) {
    const auto error = std::current_exception();
    try { rollback(); } catch (...) { /* Preserve the original failure. */ }
    std::rethrow_exception(error);
  }
  return true;
}

std::int64_t HostPoolGroup::release_transfers(std::span<const PoolTransfer> transfers) {
  std::int64_t released = 0;
  for (const auto& t : transfers)
    if (!t.indices_from_pool && t.host_indices) released += free(t.host_indices, t.name);
  return released;
}

HostPoolGroup::LayoutLease::LayoutLease(const HostPoolGroup& group) {
  domains_.reserve(group.entries_.size());
  try {
    for (const auto& entry : group.entries_) {
      auto domain = entry.host_pool->shared_allocation_domain();
      if (!domain || std::find(domains_.begin(), domains_.end(), domain) != domains_.end()) continue;
      domain->acquire_layout();
      domains_.push_back(std::move(domain));
    }
  } catch (...) {
    for (auto it = domains_.rbegin(); it != domains_.rend(); ++it) (*it)->release_layout();
    throw;
  }
}
HostPoolGroup::LayoutLease::~LayoutLease() {
  for (auto it = domains_.rbegin(); it != domains_.rend(); ++it) (*it)->release_layout();
}

}  // namespace qvac_grid
