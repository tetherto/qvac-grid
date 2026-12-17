#include "qvac_grid/mem_cache/paged_token_to_kv_pool_allocator.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <stdexcept>
#include <string>

namespace qvac_grid {

namespace {

std::int64_t ceil_to_page(std::int64_t length, std::int64_t page_size) {
  return (length + page_size - 1) / page_size * page_size;
}

}  // namespace

PagedTokenToKVPoolAllocator::PagedTokenToKVPoolAllocator(std::int64_t size,
                                                         std::int64_t page_size, bool need_sort)
    : size_(size), page_size_(page_size), num_pages_(page_size > 0 ? size / page_size : 0),
      need_sort_(need_sort) {
  if (page_size <= 1 || size < 0) {
    throw std::invalid_argument("PagedTokenToKVPoolAllocator needs page_size > 1 and size >= 0");
  }
  clear();
}

std::int64_t PagedTokenToKVPoolAllocator::available_size() const noexcept {
  return (static_cast<std::int64_t>(free_pages_.size()) + num_staged_pages_) * page_size_;
}

std::vector<std::int64_t> PagedTokenToKVPoolAllocator::get_all_free_pages() const {
  std::vector<std::int64_t> pages(free_pages_.begin(), free_pages_.end());
  for (const auto& staged : staged_pages_) pages.insert(pages.end(), staged.begin(), staged.end());
  return pages;
}

void PagedTokenToKVPoolAllocator::merge_and_sort_free() {
  if (staged_pages_.empty()) return;
  std::vector<std::int64_t> pages = get_all_free_pages();
  std::sort(pages.begin(), pages.end());
  free_pages_.assign(pages.begin(), pages.end());
  staged_pages_.clear();
  num_staged_pages_ = 0;
}

void PagedTokenToKVPoolAllocator::take_head(std::int64_t count) {
  free_pages_.erase(free_pages_.begin(), free_pages_.begin() + count);
}

std::optional<std::vector<std::int64_t>> PagedTokenToKVPoolAllocator::alloc(
    std::int64_t need_size) {
  const std::int64_t num_pages = need_size / page_size_;
  if (num_pages > static_cast<std::int64_t>(free_pages_.size())) merge_and_sort_free();
  if (num_pages > static_cast<std::int64_t>(free_pages_.size())) return std::nullopt;
  std::vector<std::int64_t> out;
  out.reserve(static_cast<std::size_t>(num_pages * page_size_));
  for (std::int64_t i = 0; i < num_pages; ++i) {
    const std::int64_t first = free_pages_[static_cast<std::size_t>(i)] * page_size_;
    for (std::int64_t offset = 0; offset < page_size_; ++offset) out.push_back(first + offset);
  }
  take_head(num_pages);
  return out;
}

std::optional<std::vector<std::int64_t>> PagedTokenToKVPoolAllocator::alloc_extend(
    std::span<const std::int64_t> prefix_lens, std::span<const std::int64_t> seq_lens,
    std::span<const std::int64_t> last_loc, std::int64_t extend_num_tokens) {
  const std::size_t bs = prefix_lens.size();
  if (seq_lens.size() != bs || last_loc.size() != bs) {
    throw std::invalid_argument("alloc_extend: prefix_lens, seq_lens and last_loc differ in length");
  }
  if (extend_num_tokens / page_size_ + static_cast<std::int64_t>(bs) + 1 >
      static_cast<std::int64_t>(free_pages_.size())) {
    merge_and_sort_free();
  }
  // num_new_pages = get_num_new_pages(seq_lens, page_size, prefix_lens).
  std::int64_t num_new_pages = 0;
  std::int64_t total = 0;
  for (std::size_t i = 0; i < bs; ++i) {
    num_new_pages += ceil_to_page(seq_lens[i], page_size_) / page_size_ -
                     ceil_to_page(prefix_lens[i], page_size_) / page_size_;
    total += seq_lens[i] - prefix_lens[i];
  }
  if (total != extend_num_tokens) {
    throw std::invalid_argument("alloc_extend: extend_num_tokens is not sum(seq_lens - prefix_lens)");
  }
  if (num_new_pages > static_cast<std::int64_t>(free_pages_.size())) return std::nullopt;

  // alloc_extend_kernel: per row, (1) fill the old partial page, (2) whole
  // new pages, (3) the new partial page; rows take new pages in batch order.
  std::vector<std::int64_t> out;
  out.reserve(static_cast<std::size_t>(extend_num_tokens));
  std::size_t next_page = 0;
  for (std::size_t i = 0; i < bs; ++i) {
    const std::int64_t prefix = prefix_lens[i];
    const std::int64_t seq = seq_lens[i];
    const std::int64_t part1 = std::min(seq, ceil_to_page(prefix, page_size_)) - prefix;
    for (std::int64_t j = 0; j < part1; ++j) out.push_back(last_loc[i] + 1 + j);
    if (prefix + part1 == seq) continue;
    const std::int64_t part2 = seq / page_size_ * page_size_ - ceil_to_page(prefix, page_size_);
    for (std::int64_t j = 0; j < part2; j += page_size_) {
      const std::int64_t first = free_pages_[next_page++] * page_size_;
      for (std::int64_t offset = 0; offset < page_size_; ++offset) out.push_back(first + offset);
    }
    const std::int64_t part3 = seq - seq / page_size_ * page_size_;
    if (part3 == 0) continue;
    const std::int64_t first = free_pages_[next_page++] * page_size_;
    for (std::int64_t offset = 0; offset < part3; ++offset) out.push_back(first + offset);
  }
  take_head(num_new_pages);
  return out;
}

std::optional<std::vector<std::int64_t>> PagedTokenToKVPoolAllocator::alloc_decode(
    std::span<const std::int64_t> seq_lens, std::span<const std::int64_t> last_loc) {
  const std::size_t bs = seq_lens.size();
  if (last_loc.size() != bs) {
    throw std::invalid_argument("alloc_decode: seq_lens and last_loc differ in length");
  }
  if (static_cast<std::int64_t>(bs) > static_cast<std::int64_t>(free_pages_.size())) {
    merge_and_sort_free();
  }
  std::int64_t num_new_pages = 0;
  for (const std::int64_t seq : seq_lens) num_new_pages += seq % page_size_ == 1 ? 1 : 0;
  if (num_new_pages > static_cast<std::int64_t>(free_pages_.size())) return std::nullopt;

  // alloc_decode_kernel: a row starting a page takes the next new page.
  std::vector<std::int64_t> out(bs);
  std::size_t next_page = 0;
  for (std::size_t i = 0; i < bs; ++i) {
    out[i] = seq_lens[i] % page_size_ == 1 ? free_pages_[next_page++] * page_size_
                                           : last_loc[i] + 1;
  }
  take_head(num_new_pages);
  return out;
}

void PagedTokenToKVPoolAllocator::free(std::span<const std::int64_t> free_index) {
  if (free_index.empty()) return;
  if (free_group_.has_value()) {
    free_group_->insert(free_group_->end(), free_index.begin(), free_index.end());
    return;
  }
  // torch.unique(free_index // page_size): sorted, distinct.
  std::vector<std::int64_t> pages;
  pages.reserve(free_index.size());
  for (const std::int64_t index : free_index) pages.push_back(index / page_size_);
  std::sort(pages.begin(), pages.end());
  pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
  release_page_ids(std::move(pages));
}

void PagedTokenToKVPoolAllocator::free_segment(std::span<const std::int64_t> free_index,
                                               std::int64_t start_pos) {
  if (free_index.empty()) return;
  if (start_pos % page_size_ != 0) {
    throw std::invalid_argument("free_segment: segment start " + std::to_string(start_pos) +
                                " is not page-aligned");
  }
  std::vector<std::int64_t> pages;
  for (std::size_t i = 0; i < free_index.size(); i += static_cast<std::size_t>(page_size_)) {
    pages.push_back(free_index[i] / page_size_);
  }
  free_page_ids(pages);
}

void PagedTokenToKVPoolAllocator::free_page_ids(std::span<const std::int64_t> page_ids) {
  if (page_ids.empty()) return;
  if (free_group_.has_value()) {
    free_page_ids_group_.insert(free_page_ids_group_.end(), page_ids.begin(), page_ids.end());
    return;
  }
  release_page_ids(std::vector<std::int64_t>(page_ids.begin(), page_ids.end()));
}

void PagedTokenToKVPoolAllocator::release_page_ids(std::vector<std::int64_t> page_ids) {
  if (need_sort_) {
    num_staged_pages_ += static_cast<std::int64_t>(page_ids.size());
    staged_pages_.push_back(std::move(page_ids));
  } else {
    free_pages_.insert(free_pages_.begin(), page_ids.begin(), page_ids.end());
  }
}

void PagedTokenToKVPoolAllocator::free_group_begin() {
  if (free_group_.has_value()) throw std::logic_error("free groups cannot be nested");
  free_group_.emplace();
  free_page_ids_group_.clear();
}

void PagedTokenToKVPoolAllocator::free_group_end() {
  std::optional<std::vector<std::int64_t>> pending = std::move(free_group_);
  free_group_.reset();
  if (pending.has_value() && !pending->empty()) free(*pending);
  if (!free_page_ids_group_.empty()) {
    release_page_ids(std::move(free_page_ids_group_));
    free_page_ids_group_.clear();
  }
}

void PagedTokenToKVPoolAllocator::clear() {
  // Page 0 is the padding page padded tokens write their dummy outputs to.
  free_pages_.clear();
  for (std::int64_t page = 1; page <= num_pages_; ++page) free_pages_.push_back(page);
  free_group_.reset();
  free_page_ids_group_.clear();
  staged_pages_.clear();
  num_staged_pages_ = 0;
}

}  // namespace qvac_grid
