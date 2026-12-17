#include "qvac_grid/mem_cache/token_to_kv_pool_allocator.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace qvac_grid {

TokenToKVPoolAllocator::TokenToKVPoolAllocator(std::int64_t size, bool need_sort)
    : size_(size), need_sort_(need_sort) {
  if (size < 0) throw std::invalid_argument("TokenToKVPoolAllocator needs size >= 0");
  clear();
}

std::vector<std::int64_t> TokenToKVPoolAllocator::get_all_free_pages() const {
  std::vector<std::int64_t> pages(free_pages_.begin(), free_pages_.end());
  pages.insert(pages.end(), release_pages_.begin(), release_pages_.end());
  return pages;
}

void TokenToKVPoolAllocator::merge_and_sort_free() {
  // The free list becomes sort(cat(free, release)).
  if (release_pages_.empty()) return;
  std::vector<std::int64_t> pages = get_all_free_pages();
  std::sort(pages.begin(), pages.end());
  free_pages_.assign(pages.begin(), pages.end());
  release_pages_.clear();
}

std::optional<std::vector<std::int64_t>> TokenToKVPoolAllocator::alloc(std::int64_t need_size) {
  if (need_sort_ && need_size > static_cast<std::int64_t>(free_pages_.size())) {
    merge_and_sort_free();
  }
  if (need_size > static_cast<std::int64_t>(free_pages_.size())) return std::nullopt;
  const auto count = static_cast<std::ptrdiff_t>(std::max<std::int64_t>(need_size, 0));
  std::vector<std::int64_t> out(free_pages_.begin(), free_pages_.begin() + count);
  free_pages_.erase(free_pages_.begin(), free_pages_.begin() + count);
  return out;
}

void TokenToKVPoolAllocator::free(std::span<const std::int64_t> free_index) {
  if (free_index.empty()) return;
  if (free_group_.has_value()) {
    free_group_->insert(free_group_->end(), free_index.begin(), free_index.end());
  } else if (need_sort_) {
    release_pages_.insert(release_pages_.end(), free_index.begin(), free_index.end());
  } else {
    free_pages_.insert(free_pages_.end(), free_index.begin(), free_index.end());
  }
}

void TokenToKVPoolAllocator::free_group_begin() {
  if (free_group_.has_value()) throw std::logic_error("free groups cannot be nested");
  free_group_.emplace();
}

void TokenToKVPoolAllocator::free_group_end() {
  std::optional<std::vector<std::int64_t>> pending = std::move(free_group_);
  free_group_.reset();
  if (pending.has_value() && !pending->empty()) free(*pending);
}

void TokenToKVPoolAllocator::clear() {
  // The padded slot 0 is used for writing dummy outputs from padded tokens.
  free_pages_.clear();
  for (std::int64_t slot = 1; slot <= size_; ++slot) free_pages_.push_back(slot);
  free_group_.reset();
  release_pages_.clear();
}

}  // namespace qvac_grid
