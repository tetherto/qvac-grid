#include "qvac_grid/mem_cache/host_pool.h"
#include <limits>
#include <numeric>
#include <stdexcept>

namespace qvac_grid {
namespace {
std::int64_t checked_product(std::int64_t value, std::int64_t multiplier) {
  if (value <= 0 || multiplier <= 0 ||
      value > std::numeric_limits<std::int64_t>::max() / multiplier)
    throw std::invalid_argument("Host pool geometry must be positive and fit int64");
  return value * multiplier;
}
}  // namespace

HostKVCache::HostKVCache(std::int64_t size, std::int64_t page_size, std::int64_t dcp_size)
    : HostKVCache(size, page_size, dcp_size, IndexOwnership::Owned) {}

HostKVCache::HostKVCache(std::int64_t size, std::int64_t page_size, std::int64_t dcp_size,
    IndexOwnership ownership)
    : logical_size_(size == 0 && ownership == IndexOwnership::Logical ? 0 :
                    checked_product(size, dcp_size)),
      logical_page_size_(checked_product(page_size, dcp_size)), ownership_(ownership) {
  if (size % page_size) throw std::invalid_argument("Host capacity must be page-aligned");
  if (ownership != IndexOwnership::Borrowed) clear();
}

void HostKVCache::clear() {
  std::lock_guard lock(mutex_);
  std::vector<std::int64_t> slots(static_cast<std::size_t>(logical_size_));
  std::vector<bool> used(ownership_ == IndexOwnership::Logical ? 0 : slots.size(), false);
  std::iota(slots.begin(), slots.end(), 0);
  free_slots_.swap(slots);
  slot_used_.swap(used);
  free_begin_ = 0;
  release_slots_.clear();
  num_release_slots_ = 0;
}

std::int64_t HostKVCache::available_size() const {
  std::lock_guard lock(mutex_);
  return static_cast<std::int64_t>(free_slots_.size() - free_begin_) + num_release_slots_;
}

void HostKVCache::merge_release_slots() {
  if (!num_release_slots_) return;
  std::vector<std::int64_t> merged;
  merged.reserve(static_cast<std::size_t>(available_size()));
  merged.insert(merged.end(), free_slots_.begin() + free_begin_, free_slots_.end());
  for (const auto& slots : release_slots_)
    merged.insert(merged.end(), slots->begin(), slots->end());
  free_slots_.swap(merged);
  free_begin_ = 0;
  release_slots_.clear();
  num_release_slots_ = 0;
}

HostIndices HostKVCache::alloc(std::int64_t need_size) {
  std::lock_guard lock(mutex_);
  if (need_size < 0 || need_size % logical_page_size_)
    throw std::invalid_argument("The requested size should be a nonnegative multiple of the page size");
  if (need_size > available_size()) return {};
  if (need_size > static_cast<std::int64_t>(free_slots_.size() - free_begin_))
    merge_release_slots();
  auto slots = std::make_shared<std::vector<std::int64_t>>(
      free_slots_.begin() + free_begin_, free_slots_.begin() + free_begin_ + need_size);
  if (ownership_ != IndexOwnership::Logical) {
    for (auto i : *slots)
      if (slot_used_[i]) throw std::logic_error("Double-alloc detected in host pool");
    for (auto i : *slots) slot_used_[i] = true;
  }
  free_begin_ += static_cast<std::size_t>(need_size);
  return slots;
}

std::int64_t HostKVCache::free(HostIndices indices) {
  std::lock_guard lock(mutex_);
  if (!indices) throw std::invalid_argument("Host pool free needs indices");
  if (ownership_ == IndexOwnership::Logical && indices->size() % logical_page_size_)
    throw std::invalid_argument("LogicalHostPool free must be page-aligned");
  if (indices->empty()) return 0;
  // Check the complete input before mutation: a free slot, duplicate input and
  // out-of-range indices all reject.
  std::set<std::int64_t> seen;
  if (ownership_ != IndexOwnership::Logical) for (auto i : *indices) {
    if (i < 0 || i >= logical_size_) throw std::out_of_range("Host pool index out of range");
    if (!slot_used_[i] || !seen.insert(i).second)
      throw std::logic_error("Double-free detected in host pool");
  }
  release_slots_.push_back(indices);
  if (ownership_ != IndexOwnership::Logical)
    for (auto i : *indices) slot_used_[i] = false;
  num_release_slots_ += static_cast<std::int64_t>(indices->size());
  return static_cast<std::int64_t>(indices->size());
}

std::int64_t HostKVCache::flat_data_page_bytes() const {
  throw std::logic_error("HostKVCache: storage page IO requires a payload host pool");
}
void HostKVCache::get_data_page(std::int64_t, std::span<std::byte>) const {
  throw std::logic_error("HostKVCache: storage page IO requires a payload host pool");
}
void HostKVCache::set_from_flat_data_page(std::int64_t, std::span<const std::byte>) {
  throw std::logic_error("HostKVCache: storage page IO requires a payload host pool");
}
HostKVCache::DummyFlatDataPage HostKVCache::get_dummy_flat_data_page_bytes() const {
  auto page = std::make_shared<std::vector<std::byte>>(
      static_cast<std::size_t>(flat_data_page_bytes()));
  return {page, std::span<std::byte>(page->data(), page->size())};
}

void LogicalHostPool::get_data_page(std::int64_t, std::span<std::byte> page) const {
  if (!page.empty()) throw std::invalid_argument("LogicalHostPool pages hold no bytes");
}
void LogicalHostPool::set_from_flat_data_page(std::int64_t, std::span<const std::byte> page) {
  if (!page.empty()) throw std::invalid_argument("LogicalHostPool pages hold no bytes");
}

}  // namespace qvac_grid
