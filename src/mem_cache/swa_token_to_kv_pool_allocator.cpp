#include "qvac_grid/mem_cache/swa_token_to_kv_pool_allocator.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include "qvac_grid/mem_cache/paged_token_to_kv_pool_allocator.h"
#include "qvac_grid/mem_cache/token_to_kv_pool_allocator.h"

namespace qvac_grid {

namespace {

std::int64_t ceil_div(std::int64_t value, std::int64_t divisor) {
  return (value + divisor - 1) / divisor;
}

// Floor division (rounding toward negative infinity), as torch's // on int64.
std::int64_t floor_div(std::int64_t value, std::int64_t divisor) {
  const std::int64_t quotient = value / divisor;
  return (value % divisor != 0 && ((value < 0) != (divisor < 0))) ? quotient - 1 : quotient;
}

// get_num_new_pages(seq_lens, page_size, prefix_lens).
std::int64_t num_new_pages(std::span<const std::int64_t> prefix_lens,
                           std::span<const std::int64_t> seq_lens, std::int64_t page_size) {
  if (prefix_lens.size() != seq_lens.size()) {
    throw std::invalid_argument("alloc_extend: prefix_lens and seq_lens differ in length");
  }
  std::int64_t pages = 0;
  for (std::size_t i = 0; i < seq_lens.size(); ++i) {
    pages += ceil_div(seq_lens[i], page_size) - ceil_div(prefix_lens[i], page_size);
  }
  return pages;
}

void check_within_size(const BaseTokenToKVPoolAllocator& allocator, const char* side) {
  if (allocator.available_size() > allocator.size()) {
    throw std::logic_error(std::string("SWATokenToKVPoolAllocator: the ") + side +
                           " allocator has more free slots than its size (double free)");
  }
}

}  // namespace

SWATokenToKVPoolAllocator::SWATokenToKVPoolAllocator(std::int64_t size, std::int64_t size_swa,
                                                     std::int64_t page_size, bool need_sort)
    : size_full_(size), size_swa_(size_swa), page_size_(page_size), need_sort_(need_sort) {
  if (page_size < 1 || size < 0 || size_swa < 0) {
    throw std::invalid_argument(
        "SWATokenToKVPoolAllocator needs page_size >= 1, size >= 0 and size_swa >= 0");
  }
  if (page_size == 1) {
    full_ = std::make_unique<TokenToKVPoolAllocator>(size, need_sort);
    swa_ = std::make_unique<TokenToKVPoolAllocator>(size_swa, need_sort);
  } else {
    full_ = std::make_unique<PagedTokenToKVPoolAllocator>(size, page_size, need_sort);
    swa_ = std::make_unique<PagedTokenToKVPoolAllocator>(size_swa, page_size, need_sort);
  }
  // Trailing -1: a last_loc of -1 (no prefix) indexes it, so alloc_extend and
  // alloc_decode see -1 on the SWA side as well.
  mapping_.assign(static_cast<std::size_t>(size + page_size), 0);
  mapping_.push_back(-1);
  mapping_page_dirty_.assign(
      static_cast<std::size_t>(ceil_div(static_cast<std::int64_t>(mapping_.size()), page_size)),
      0);
  clear();
}

std::int64_t SWATokenToKVPoolAllocator::size() const noexcept {
  return std::min(size_full_, size_swa_);
}

std::int64_t SWATokenToKVPoolAllocator::available_size() const noexcept {
  return std::min(full_->available_size(), swa_->available_size());
}

std::int64_t SWATokenToKVPoolAllocator::full_available_size() const noexcept {
  return full_->available_size();
}

std::int64_t SWATokenToKVPoolAllocator::swa_available_size() const noexcept {
  return swa_->available_size();
}

std::string SWATokenToKVPoolAllocator::debug_print() const {
  return "#swa-available-size: " + std::to_string(swa_available_size()) +
         ", #full-attn-available-size: " + std::to_string(full_->available_size()) + ", ";
}

std::size_t SWATokenToKVPoolAllocator::mapping_index(std::int64_t index) const {
  const auto length = static_cast<std::int64_t>(mapping_.size());
  if (index < -length || index >= length) {
    throw std::out_of_range("full_to_swa_index_mapping index " + std::to_string(index) +
                            " is out of range for " + std::to_string(length) + " entries");
  }
  return static_cast<std::size_t>(index < 0 ? index + length : index);
}

void SWATokenToKVPoolAllocator::write_mapping(std::int64_t index, std::int64_t value) {
  const std::size_t entry = mapping_index(index);
  mapping_[entry] = value;
  const std::size_t page = entry / static_cast<std::size_t>(page_size_);
  if (mapping_page_dirty_[page] == 0) {
    mapping_page_dirty_[page] = 1;
    dirty_mapping_pages_.push_back(static_cast<std::int64_t>(page));
  }
}

SwaMappingUpdate SWATokenToKVPoolAllocator::take_mapping_update() {
  std::vector<std::int64_t> pages = std::move(dirty_mapping_pages_);
  dirty_mapping_pages_.clear();
  for (const std::int64_t page : pages) mapping_page_dirty_[static_cast<std::size_t>(page)] = 0;
  std::sort(pages.begin(), pages.end());
  return {std::exchange(mapping_reset_pending_, false), std::move(pages)};
}

std::vector<std::int64_t> SWATokenToKVPoolAllocator::translate_loc_from_full_to_swa(
    std::span<const std::int64_t> kv_indices) const {
  std::vector<std::int64_t> out;
  out.reserve(kv_indices.size());
  for (const std::int64_t index : kv_indices) out.push_back(mapping_[mapping_index(index)]);
  return out;
}

std::optional<std::vector<std::int64_t>> SWATokenToKVPoolAllocator::alloc(
    std::int64_t need_size) {
  if (page_size_ != 1) {
    throw std::logic_error("SWATokenToKVPoolAllocator::alloc is for page_size 1; use "
                           "alloc_extend / alloc_decode");
  }
  if (need_size > full_->available_size()) return std::nullopt;
  if (need_size > swa_->available_size()) return std::nullopt;

  std::optional<std::vector<std::int64_t>> full_indices = full_->alloc(need_size);
  std::optional<std::vector<std::int64_t>> swa_indices = swa_->alloc(need_size);
  if (!full_indices.has_value() || !swa_indices.has_value()) {
    throw std::logic_error("SWATokenToKVPoolAllocator::alloc failed after its capacity check");
  }
  set_full_to_swa_mapping(*full_indices, *swa_indices);
  return full_indices;
}

bool SWATokenToKVPoolAllocator::new_pages_available(std::int64_t num_full_pages,
                                                    std::int64_t num_swa_pages) const noexcept {
  return num_full_pages <= full_->available_size() / page_size_ &&
         num_swa_pages <= swa_->available_size() / page_size_;
}

std::optional<std::vector<std::int64_t>> SWATokenToKVPoolAllocator::alloc_extend(
    std::span<const std::int64_t> prefix_lens, std::span<const std::int64_t> seq_lens,
    std::span<const std::int64_t> last_loc, std::int64_t extend_num_tokens) {
  if (page_size_ <= 1) {
    throw std::logic_error("SWATokenToKVPoolAllocator::alloc_extend needs page_size > 1");
  }
  const std::int64_t pages = num_new_pages(prefix_lens, seq_lens, page_size_);
  if (!new_pages_available(pages, pages)) return std::nullopt;

  const std::vector<std::int64_t> swa_last_loc = translate_loc_from_full_to_swa(last_loc);
  std::optional<std::vector<std::int64_t>> full_indices =
      full_->alloc_extend(prefix_lens, seq_lens, last_loc, extend_num_tokens);
  std::optional<std::vector<std::int64_t>> swa_indices =
      swa_->alloc_extend(prefix_lens, seq_lens, swa_last_loc, extend_num_tokens);
  if (!full_indices.has_value() || !swa_indices.has_value()) {
    throw std::logic_error(
        "SWATokenToKVPoolAllocator::alloc_extend failed after its capacity check");
  }
  set_full_to_swa_mapping(*full_indices, *swa_indices);
  return full_indices;
}

std::optional<std::vector<std::int64_t>> SWATokenToKVPoolAllocator::alloc_extend_swa_tail(
    std::span<const std::int64_t> prefix_lens, std::span<const std::int64_t> seq_lens,
    std::span<const std::int64_t> last_loc, std::int64_t extend_num_tokens,
    std::int64_t swa_tail_len) {
  if (page_size_ <= 1) {
    throw std::logic_error("SWATokenToKVPoolAllocator::alloc_extend_swa_tail needs page_size > 1");
  }
  if (seq_lens.size() != 1 || prefix_lens.size() != 1) {
    throw std::invalid_argument("SWA tail allocation currently supports bs=1");
  }
  if (swa_tail_len < 0 || swa_tail_len > extend_num_tokens) {
    throw std::invalid_argument("alloc_extend_swa_tail: swa_tail_len " +
                                std::to_string(swa_tail_len) + " is outside [0, " +
                                std::to_string(extend_num_tokens) + "]");
  }
  const std::int64_t num_full_pages = num_new_pages(prefix_lens, seq_lens, page_size_);
  const std::int64_t num_swa_pages = ceil_div(swa_tail_len, page_size_);
  if (!new_pages_available(num_full_pages, num_swa_pages)) return std::nullopt;

  std::optional<std::vector<std::int64_t>> full_indices =
      full_->alloc_extend(prefix_lens, seq_lens, last_loc, extend_num_tokens);
  if (!full_indices.has_value()) {
    throw std::logic_error(
        "SWATokenToKVPoolAllocator::alloc_extend_swa_tail failed after its capacity check");
  }
  if (swa_tail_len == 0) return full_indices;

  const std::int64_t zero = 0;
  const std::int64_t no_prefix = -1;
  std::optional<std::vector<std::int64_t>> swa_indices =
      swa_->alloc_extend(std::span<const std::int64_t>(&zero, 1),
                         std::span<const std::int64_t>(&swa_tail_len, 1),
                         std::span<const std::int64_t>(&no_prefix, 1), swa_tail_len);
  if (!swa_indices.has_value()) {
    throw std::logic_error(
        "SWATokenToKVPoolAllocator::alloc_extend_swa_tail failed after its capacity check");
  }
  const std::span<const std::int64_t> full_span(*full_indices);
  const std::size_t head = full_span.size() - static_cast<std::size_t>(swa_tail_len);
  set_full_to_swa_mapping(full_span.subspan(head), *swa_indices);
  if (swa_tail_len < extend_num_tokens) clear_full_to_swa_mapping(full_span.first(head));
  return full_indices;
}

std::optional<std::vector<std::int64_t>> SWATokenToKVPoolAllocator::alloc_decode(
    std::span<const std::int64_t> seq_lens, std::span<const std::int64_t> last_loc) {
  if (page_size_ <= 1) {
    throw std::logic_error("SWATokenToKVPoolAllocator::alloc_decode needs page_size > 1");
  }
  const std::vector<std::int64_t> swa_last_loc = translate_loc_from_full_to_swa(last_loc);
  std::optional<std::vector<std::int64_t>> full_indices = full_->alloc_decode(seq_lens, last_loc);
  std::optional<std::vector<std::int64_t>> swa_indices = swa_->alloc_decode(seq_lens, swa_last_loc);
  if (!full_indices.has_value() || !swa_indices.has_value()) return std::nullopt;
  for (std::size_t i = 0; i < full_indices->size(); ++i) {
    write_mapping((*full_indices)[i], (*swa_indices)[i]);
  }
  return full_indices;
}

void SWATokenToKVPoolAllocator::free(std::span<const std::int64_t> free_index) {
  if (free_index.empty()) return;
  // SWA first: it reads the mapping, and a cache action later in this group
  // can re-point free_index at a different SWA slot.
  free_swa(free_index);
  free_full(free_index);
}

void SWATokenToKVPoolAllocator::set_full_to_swa_mapping(
    std::span<const std::int64_t> full_indices, std::span<const std::int64_t> swa_indices) {
  if (full_indices.empty()) return;
  if (full_indices.size() != swa_indices.size()) {
    throw std::invalid_argument("set_full_to_swa_mapping: " + std::to_string(full_indices.size()) +
                                " full indices for " + std::to_string(swa_indices.size()) +
                                " SWA indices");
  }
  for (std::size_t i = 0; i < full_indices.size(); ++i) {
    write_mapping(full_indices[i], swa_indices[i]);
  }
}

void SWATokenToKVPoolAllocator::clear_full_to_swa_mapping(
    std::span<const std::int64_t> full_indices) {
  for (const std::int64_t index : full_indices) write_mapping(index, 0);
}

std::vector<std::int64_t> SWATokenToKVPoolAllocator::expand_to_full_pages(
    std::span<const std::int64_t> indices) const {
  // Duplicates are kept (every consumer ends in the paged free's own page
  // dedup).
  std::vector<std::int64_t> expanded;
  expanded.reserve(indices.size() * static_cast<std::size_t>(page_size_));
  for (const std::int64_t index : indices) {
    const std::int64_t base = floor_div(index, page_size_) * page_size_;
    for (std::int64_t offset = 0; offset < page_size_; ++offset) expanded.push_back(base + offset);
  }
  return expanded;
}

void SWATokenToKVPoolAllocator::free_swa(std::span<const std::int64_t> free_index) {
  if (free_index.empty()) return;
  if (page_size_ == 1) {
    free_swa_pages(free_index, 0);
    return;
  }
  // The expansion gathers slots this caller never allocated, which read as
  // the padding slot; release_swa filters them once per group.
  const std::vector<std::int64_t> mapping_indices = expand_to_full_pages(free_index);
  std::vector<std::int64_t> swa_indices = translate_loc_from_full_to_swa(mapping_indices);
  clear_full_to_swa_mapping(mapping_indices);
  if (in_free_group_) {
    // Resolve ownership now. A cache action later in this group may install
    // a new mapping for the same full index.
    swa_free_group_.insert(swa_free_group_.end(), swa_indices.begin(), swa_indices.end());
    return;
  }
  release_swa(std::move(swa_indices));
}

void SWATokenToKVPoolAllocator::free_swa_segment(std::span<const std::int64_t> free_index,
                                                 std::int64_t start_pos) {
  if (free_index.empty()) return;
  free_swa_pages(free_index, start_pos);
}

void SWATokenToKVPoolAllocator::free_swa_pages(std::span<const std::int64_t> free_index,
                                               std::int64_t start_pos) {
  const std::int64_t ps = page_size_;
  if (start_pos % ps != 0) {
    throw std::invalid_argument("segment start " + std::to_string(start_pos) +
                                " is not page-aligned");
  }
  // First token of every page the segment touches; the caller allocated each
  // one, so a dead entry means the caller wanted free_full.
  std::vector<std::int64_t> reps;
  reps.reserve(static_cast<std::size_t>(ceil_div(static_cast<std::int64_t>(free_index.size()), ps)));
  for (std::size_t i = 0; i < free_index.size(); i += static_cast<std::size_t>(ps)) {
    reps.push_back(free_index[i]);
  }
  std::vector<std::int64_t> swa_pages = translate_loc_from_full_to_swa(reps);
  for (const std::int64_t token : swa_pages) {
    if (token <= 0) {
      throw std::logic_error("invariant swa.peer_mapped failed: caller wants free_full");
    }
  }
  if (ps == 1) {
    clear_full_to_swa_mapping(free_index);
  } else {
    for (std::int64_t& token : swa_pages) token = floor_div(token, ps);
    // Both pools page in step (alloc_extend / alloc_decode drive them with one
    // seq_lens), so a rep's peer page is the whole peer page.
    clear_full_to_swa_mapping(expand_to_full_pages(reps));
  }
  if (in_free_group_) {
    swa_page_ids_group_.insert(swa_page_ids_group_.end(), swa_pages.begin(), swa_pages.end());
    return;
  }
  swa_->free_page_ids(swa_pages);
  check_within_size(*swa_, "SWA");
}

void SWATokenToKVPoolAllocator::release_swa(std::vector<std::int64_t> swa_indices) {
  if (page_size_ > 1) {
    // Set-shaped frees only (see free_swa): drop the padding-slot entries the
    // page expansion picked up.
    std::erase_if(swa_indices, [](std::int64_t index) { return index <= 0; });
  }
  swa_->free(swa_indices);
  check_within_size(*swa_, "SWA");
}

void SWATokenToKVPoolAllocator::check_peers_released(std::span<const std::int64_t> free_index,
                                                     const char* msg) const {
  for (const std::int64_t index : free_index) {
    if (mapping_[mapping_index(index)] != 0) {
      throw std::logic_error(std::string("invariant swa.peer_released failed: ") + msg);
    }
  }
}

void SWATokenToKVPoolAllocator::free_full(std::span<const std::int64_t> free_index) {
  if (free_index.empty()) return;
  // Checked at enqueue: a cache action later in this group may pair the slot
  // again, and that new peer is not this call's to judge.
  check_peers_released(free_index, "caller wants free");
  full_->free(free_index);
  check_within_size(*full_, "full");
}

void SWATokenToKVPoolAllocator::free_segment(std::span<const std::int64_t> free_index,
                                             std::int64_t start_pos) {
  if (free_index.empty()) return;
  // SWA first, as in free(): it reads the mapping that a later cache action
  // in this group may re-point.
  free_swa_segment(free_index, start_pos);
  full_->free_segment(free_index, start_pos);
}

void SWATokenToKVPoolAllocator::free_full_segment(std::span<const std::int64_t> free_index,
                                                  std::int64_t start_pos) {
  if (free_index.empty()) return;
  check_peers_released(free_index, "caller wants free_segment");
  full_->free_segment(free_index, start_pos);
}

void SWATokenToKVPoolAllocator::free_group_begin() {
  if (in_free_group_) throw std::logic_error("free groups cannot be nested");
  in_free_group_ = true;
  swa_free_group_.clear();
  swa_page_ids_group_.clear();
  // No full-side pile here: the full allocator's own group defers those.
  full_->free_group_begin();
}

void SWATokenToKVPoolAllocator::free_group_end() {
  in_free_group_ = false;
  if (!swa_page_ids_group_.empty()) {
    const std::vector<std::int64_t> page_ids = std::move(swa_page_ids_group_);
    swa_page_ids_group_.clear();
    swa_->free_page_ids(page_ids);
  }
  if (!swa_free_group_.empty()) {
    std::vector<std::int64_t> swa_indices = std::move(swa_free_group_);
    swa_free_group_.clear();
    release_swa(std::move(swa_indices));
  }
  full_->free_group_end();
  check_within_size(*full_, "full");
  check_within_size(*swa_, "SWA");
}

void SWATokenToKVPoolAllocator::clear() {
  swa_->clear();
  full_->clear();
  // The last entry is the -1 sentinel; it is not cleared.
  std::fill(mapping_.begin(), mapping_.end() - 1, 0);
  for (const auto page : dirty_mapping_pages_)
    mapping_page_dirty_[static_cast<std::size_t>(page)] = 0;
  dirty_mapping_pages_.clear();
  mapping_reset_pending_ = true;
  in_free_group_ = false;
  swa_free_group_.clear();
  swa_page_ids_group_.clear();
}

}  // namespace qvac_grid
