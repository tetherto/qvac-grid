#include "qvac_grid/mem_cache/paged_sequence_allocator.h"
#include "qvac_grid/utils/confidential_compute.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace qvac_grid {
namespace {
// Host-to-device upload of a small index vector through pinned memory, so it
// is asynchronous: a pageable at::tensor(...).to(device) copy synchronizes the
// stream, which would wait for every launched step (the host caching
// allocator keeps the pinned block alive until the copy completes).
at::Tensor upload_int32(const std::vector<std::int32_t> &values,
                        const at::Device &device) {
  auto tensor = at::tensor(values, at::TensorOptions().dtype(at::kInt));
  // CPU pools also use this helper; pinning would require a CUDA device.
  if (is_pin_memory_available(device)) tensor = tensor.pin_memory();
  return tensor.to(device, /*non_blocking=*/true);
}


}

PagedSequenceAllocator::PagedSequenceAllocator(PagedAttentionKvPool& pool)
    : pool_(pool), state_slots_(pool.state_slots()),
      row_capacity_(pool.request_row_capacity()), page_size_(pool.page_size()),
      page_count_(pool.page_count()),
      sequence_lengths_(state_slots_, 0), reserved_lengths_(state_slots_, 0),
      sequence_pages_(state_slots_), generations_(state_slots_, 0),
      active_(state_slots_, false), external_(state_slots_, false),
      page_references_(page_count_ + 1, 0) {
  for (std::int32_t page = 1; page <= page_count_; ++page) free_pages_.insert(page);
}

void PagedSequenceAllocator::validate_state_slot(std::int64_t slot) const {
  pool_.validate_state_slot(slot);
}

std::optional<PagedSequenceAllocation>
PagedSequenceAllocator::allocate_sequence(std::int64_t state_slot) {
  validate_state_slot(state_slot);
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  if (active_[slot])
    return std::nullopt;
  if (generations_[slot] == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("paged sequence generation overflow");
  }
  pool_.storage_frozen_ = true;
  ++generations_[slot];
  active_[slot] = true;
  sequence_lengths_[slot] = 0;
  reserved_lengths_[slot] = 0;
  sequence_pages_[slot].clear();
  rebuild_metadata(state_slot);
  return PagedSequenceAllocation{state_slot, generations_[slot]};
}

std::optional<PagedSequenceAllocation>
PagedSequenceAllocator::fork_sequence(const PagedSequenceAllocation &source,
                                    std::int64_t target_state_slot) {
  return fork_sequence_prefix(source, target_state_slot,
                              sequence_length(source.state_slot));
}

std::optional<PagedSequenceAllocation>
PagedSequenceAllocator::fork_sequence_prefix(
    const PagedSequenceAllocation &source, std::int64_t target_state_slot,
    std::int64_t prefix_length) {
  validate_active(source);
  validate_state_slot(target_state_slot);
  const std::size_t target = static_cast<std::size_t>(target_state_slot);
  if (active_[target])
    return std::nullopt;
  const std::size_t source_slot = static_cast<std::size_t>(source.state_slot);
  if (prefix_length < 0 || prefix_length > sequence_lengths_[source_slot]) {
    throw std::out_of_range("paged KV fork prefix exceeds source sequence");
  }
  for (const PagedAttentionKvPool::LayerStorage &storage : pool_.layers_) {
    if (storage.qsa_compressed_key.defined() &&
        prefix_length % storage.qsa_compress_ratio != 0) {
      throw std::invalid_argument(
          "QSA sequence forks must end on a compression boundary");
    }
  }
  if (generations_[target] == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("paged sequence generation overflow");
  }

  ++generations_[target];
  active_[target] = true;
  sequence_lengths_[target] = prefix_length;
  reserved_lengths_[target] = prefix_length;
  const std::int64_t prefix_pages =
      (prefix_length + page_size_ - 1) / page_size_;
  sequence_pages_[target].assign(sequence_pages_[source_slot].begin(),
                                 sequence_pages_[source_slot].begin() +
                                     prefix_pages);
  for (const std::int32_t page : sequence_pages_[target]) {
    ++page_references_[static_cast<std::size_t>(page)];
  }
  rebuild_metadata(target_state_slot);
  return PagedSequenceAllocation{target_state_slot, generations_[target]};
}

std::optional<PagedPrefixAllocation>
PagedSequenceAllocator::retain_prefix(const PagedSequenceAllocation &source,
                                    std::int64_t prefix_length) {
  validate_active(source);
  const std::size_t source_slot = static_cast<std::size_t>(source.state_slot);
  if (prefix_length <= 0 || prefix_length > sequence_lengths_[source_slot]) {
    throw std::out_of_range("paged KV retained prefix exceeds source sequence");
  }
  for (const PagedAttentionKvPool::LayerStorage &storage : pool_.layers_) {
    if (storage.qsa_compressed_key.defined() &&
        prefix_length % storage.qsa_compress_ratio != 0) {
      throw std::invalid_argument(
          "QSA retained prefixes must end on a compression boundary");
    }
  }
  if (next_prefix_id_ == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("paged prefix generation overflow");
  }
  const std::int64_t prefix_pages =
      (prefix_length + page_size_ - 1) / page_size_;
  PrefixStorage storage;
  storage.length = prefix_length;
  storage.pages.assign(sequence_pages_[source_slot].begin(),
                       sequence_pages_[source_slot].begin() + prefix_pages);
  for (const std::int32_t page : storage.pages) {
    ++page_references_[static_cast<std::size_t>(page)];
  }
  const PagedPrefixAllocation allocation{next_prefix_id_++};
  prefixes_.emplace(allocation.id, std::move(storage));
  return allocation;
}

std::optional<PagedPrefixAllocation>
PagedSequenceAllocator::duplicate_prefix(const PagedPrefixAllocation &source) {
  const PrefixStorage &prefix = validate_active(source);
  if (next_prefix_id_ == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("paged prefix generation overflow");
  }
  PrefixStorage copy;
  copy.length = prefix.length;
  copy.pages = prefix.pages;
  for (const std::int32_t page : copy.pages)
    ++page_references_[static_cast<std::size_t>(page)];
  const PagedPrefixAllocation allocation{next_prefix_id_++};
  prefixes_.emplace(allocation.id, std::move(copy));
  return allocation;
}

std::optional<std::vector<std::pair<std::int32_t, std::int32_t>>>
PagedSequenceAllocator::detach_shared_pages(
    const PagedSequenceAllocation &allocation) {
  validate_active(allocation);
  const std::size_t slot = static_cast<std::size_t>(allocation.state_slot);
  std::vector<std::size_t> shared;
  for (std::size_t index = 0; index < sequence_pages_[slot].size(); ++index) {
    const std::int32_t page = sequence_pages_[slot][index];
    if (page_references_[static_cast<std::size_t>(page)] > 1)
      shared.push_back(index);
  }
  if (shared.empty())
    return std::vector<std::pair<std::int32_t, std::int32_t>>{};
  if (static_cast<std::int64_t>(shared.size()) > available_pages()) {
    ++out_of_memory_count_;
    return std::nullopt;
  }

  std::vector<std::int32_t> selected;
  selected.reserve(shared.size());
  auto free = free_pages_.begin();
  for (std::size_t index = 0; index < shared.size(); ++index, ++free)
    selected.push_back(*free);
  for (const std::int32_t page : selected)
    free_pages_.erase(page);

  std::vector<std::pair<std::int32_t, std::int32_t>> replaced;
  replaced.reserve(shared.size());
  for (std::size_t index = 0; index < shared.size(); ++index) {
    const std::int32_t source_page = sequence_pages_[slot][shared[index]];
    const std::int32_t replacement = selected[index];
    pool_.copy_page(source_page, replacement);
    decrement_page(source_page);
    sequence_pages_[slot][shared[index]] = replacement;
    page_references_[static_cast<std::size_t>(replacement)] = 1;
    replaced.emplace_back(source_page, replacement);
    ++copy_on_write_count_;
  }

  std::vector<std::int32_t> page_ids;
  page_ids.reserve(shared.size());
  for (const std::size_t index : shared)
    page_ids.push_back(sequence_pages_[slot][index]);
  const std::int64_t first = static_cast<std::int64_t>(shared.front());
  const std::int64_t last = static_cast<std::int64_t>(shared.back());
  if (last == first + static_cast<std::int64_t>(shared.size()) - 1) {
    pool_.page_table_.select(0, allocation.state_slot)
        .narrow(0, first, static_cast<std::int64_t>(shared.size()))
        .copy_(upload_int32(page_ids, pool_.device_));
  } else {
    for (std::size_t index = 0; index < shared.size(); ++index) {
      pool_.page_table_.select(0, allocation.state_slot)
          .narrow(0, static_cast<std::int64_t>(shared[index]), 1)
          .fill_(page_ids[index]);
    }
  }

  const std::int64_t token_begin =
      static_cast<std::int64_t>(shared.front()) * page_size_;
  const std::int64_t token_end = std::min(
      row_capacity_,
      (static_cast<std::int64_t>(shared.back()) + 1) * page_size_);
  if (token_begin < token_end) {
    std::vector<std::int32_t> locations;
    locations.reserve(static_cast<std::size_t>(token_end - token_begin));
    for (std::int64_t logical = token_begin; logical < token_end; ++logical) {
      const std::int32_t page =
          sequence_pages_[slot][static_cast<std::size_t>(logical / page_size_)];
      locations.push_back(static_cast<std::int32_t>(
          page * page_size_ + logical % page_size_));
    }
    at::Tensor token_suffix =
        pool_.state_to_token_.select(0, allocation.state_slot)
            .narrow(0, token_begin, static_cast<std::int64_t>(locations.size()));
    token_suffix.copy_(
        upload_int32(locations, pool_.device_));
    if (pool_.qsa_compact_token_table_.defined()) {
      pool_.qsa_compact_token_table_.select(0, allocation.state_slot)
          .narrow(0, token_begin, static_cast<std::int64_t>(locations.size()))
          .copy_(token_suffix);
    }
  }
  return replaced;
}

std::optional<PagedSequenceAllocation>
PagedSequenceAllocator::fork_prefix(const PagedPrefixAllocation &source,
                                  std::int64_t target_state_slot) {
  const PrefixStorage &prefix = validate_active(source);
  validate_state_slot(target_state_slot);
  const std::size_t target = static_cast<std::size_t>(target_state_slot);
  if (active_[target])
    return std::nullopt;
  if (generations_[target] == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("paged sequence generation overflow");
  }
  ++generations_[target];
  active_[target] = true;
  sequence_lengths_[target] = prefix.length;
  reserved_lengths_[target] = prefix.length;
  sequence_pages_[target] = prefix.pages;
  for (const std::int32_t page : sequence_pages_[target]) {
    ++page_references_[static_cast<std::size_t>(page)];
  }
  rebuild_metadata(target_state_slot);
  return PagedSequenceAllocation{target_state_slot, generations_[target]};
}

void PagedSequenceAllocator::release_prefix(
    const PagedPrefixAllocation &allocation) {
  const PrefixStorage &prefix = validate_active(allocation);
  for (const std::int32_t page : prefix.pages)
    decrement_page(page);
  prefixes_.erase(allocation.id);
}

std::optional<std::vector<std::int32_t>>
PagedSequenceAllocator::reserve(const PagedSequenceAllocation &allocation,
                              std::int64_t target_length,
                              bool return_all_locations) {
  validate_active(allocation);
  if (target_length < 0 || target_length > row_capacity_) {
    throw std::out_of_range("paged KV target length exceeds context capacity");
  }
  const std::size_t slot = static_cast<std::size_t>(allocation.state_slot);
  const std::int64_t old_length = reserved_lengths_[slot];
  if (target_length < sequence_lengths_[slot]) {
    throw std::invalid_argument(
        "paged KV reserve cannot drop committed tokens");
  }
  if (external_[slot] && target_length > old_length) {
    throw std::logic_error("paged KV position " + std::to_string(target_length - 1) +
                           " was not placed by the request allocator");
  }
  if (target_length < old_length) {
    // A speculative window may already cover this length. One-token decode
    // and a mixed batch ask only for the next committed token; keep the pages.
    return return_all_locations ? locations(allocation, 0, target_length)
                                : std::vector<std::int32_t>{};
  }
  if (target_length == old_length) {
    return return_all_locations ? row_locations(allocation.state_slot)
                                : std::vector<std::int32_t>{};
  }

  const std::int64_t target_pages =
      (target_length + page_size_ - 1) / page_size_;
  const std::int64_t existing_pages =
      static_cast<std::int64_t>(sequence_pages_[slot].size());
  const bool needs_copy_on_write =
      old_length > 0 && old_length % page_size_ != 0 &&
      page_references_[static_cast<std::size_t>(sequence_pages_[slot].back())] >
          1;
  const std::int64_t additional_pages = target_pages - existing_pages;
  const std::int64_t demand = additional_pages + (needs_copy_on_write ? 1 : 0);
  if (demand > available_pages()) {
    ++out_of_memory_count_;
    return std::nullopt;
  }

  std::vector<std::int32_t> selected;
  selected.reserve(static_cast<std::size_t>(demand));
  auto free = free_pages_.begin();
  for (std::int64_t index = 0; index < demand; ++index, ++free) {
    selected.push_back(*free);
  }
  for (const std::int32_t page : selected)
    free_pages_.erase(page);

  std::size_t next = 0;
  if (needs_copy_on_write) {
    const std::int32_t source_page = sequence_pages_[slot].back();
    const std::int32_t replacement = selected[next++];
    pool_.copy_page(source_page, replacement);
    decrement_page(source_page);
    sequence_pages_[slot].back() = replacement;
    page_references_[static_cast<std::size_t>(replacement)] = 1;
    ++copy_on_write_count_;
  }

  while (next < selected.size()) {
    const std::int32_t page = selected[next++];
    sequence_pages_[slot].push_back(page);
    page_references_[static_cast<std::size_t>(page)] = 1;
  }
  reserved_lengths_[slot] = target_length;

  // Extend only the changed page-table and request-to-token suffix, the newly
  // assigned locations. Rebuilding the full row would make every four-token
  // speculative step upload the whole prefix (e.g. 10k tokens).
  const std::int64_t changed_page =
      needs_copy_on_write ? std::max<std::int64_t>(existing_pages - 1, 0)
                          : existing_pages;
  const std::int64_t page_count =
      static_cast<std::int64_t>(sequence_pages_[slot].size());
  if (changed_page < page_count) {
    const std::vector<std::int32_t> pages(sequence_pages_[slot].begin() +
                                              changed_page,
                                          sequence_pages_[slot].end());
    pool_.page_table_.select(0, allocation.state_slot)
        .narrow(0, changed_page, page_count - changed_page)
        .copy_(
            upload_int32(pages, pool_.device_));
  }
  // Keep the request-to-token row populated for every slot owned by the
  // request's pages, not just for the currently committed logical length.
  // A verify window can then reuse already-reserved page locations without
  // rebuilding and uploading a four-token suffix on every decode round.  Only
  // a newly allocated page (or a COW replacement) changes the stable mapping.
  const std::int64_t changed_token =
      needs_copy_on_write
          ? (old_length / page_size_) * page_size_
          : existing_pages * page_size_;
  const std::int64_t mapped_end =
      std::min(row_capacity_, page_count * page_size_);
  std::vector<std::int32_t> appended;
  appended.reserve(static_cast<std::size_t>(
      std::max(mapped_end - changed_token, std::int64_t{0})));
  for (std::int64_t logical = changed_token; logical < mapped_end;
       ++logical) {
    const std::int32_t page =
        sequence_pages_[slot][static_cast<std::size_t>(logical / page_size_)];
    appended.push_back(
        static_cast<std::int32_t>(page * page_size_ + logical % page_size_));
  }
  if (!appended.empty()) {
    at::Tensor token_suffix =
        pool_.state_to_token_.select(0, allocation.state_slot)
            .narrow(0, changed_token,
                    static_cast<std::int64_t>(appended.size()));
    token_suffix.copy_(
        upload_int32(appended, pool_.device_));
    if (pool_.qsa_compact_token_table_.defined()) {
      pool_.qsa_compact_token_table_.select(0, allocation.state_slot)
          .narrow(0, changed_token, static_cast<std::int64_t>(appended.size()))
          .copy_(token_suffix);
    }
  }
  return return_all_locations ? row_locations(allocation.state_slot)
                              : std::vector<std::int32_t>{};
}

std::optional<PagedSequenceAllocation>
PagedSequenceAllocator::allocate_external_sequence(std::int64_t state_slot) {
  validate_state_slot(state_slot);
  const auto slot = static_cast<std::size_t>(state_slot);
  if (active_[slot]) return std::nullopt;
  external_[slot] = true;
  try { return allocate_sequence(state_slot); }
  catch (...) { external_[slot] = false; throw; }
}

bool PagedSequenceAllocator::external(std::int64_t state_slot) const {
  validate_state_slot(state_slot);
  return external_[static_cast<std::size_t>(state_slot)];
}

void PagedSequenceAllocator::assign_locations(
    const PagedSequenceAllocation &allocation, std::int64_t start,
    std::span<const std::int32_t> locations, bool upload_mapping) {
  validate_active(allocation);
  const std::int64_t state_slot = allocation.state_slot;
  const auto count = static_cast<std::int64_t>(locations.size());
  if (start < 0 || start + count > row_capacity_) {
    throw std::out_of_range("paged KV placement exceeds context capacity");
  }
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  if (!external_[slot]) {
    throw std::logic_error("paged KV placement on a slot the pool allocates");
  }
  if (count == 0) return;
  auto &pages = sequence_pages_[slot];
  const std::int64_t first_page = start / page_size_;
  const std::int64_t last_page = (start + count - 1) / page_size_;
  if (static_cast<std::int64_t>(pages.size()) < last_page + 1)
    pages.resize(static_cast<std::size_t>(last_page + 1), 0);
  bool remapped = false;
  for (std::int64_t index = 0; index < count; ++index) {
    const std::int64_t position = start + index;
    const std::int32_t location = locations[static_cast<std::size_t>(index)];
    const std::int64_t page = location / page_size_;
    if (location <= 0 || page > page_count_ || location % page_size_ != position % page_size_) {
      throw std::invalid_argument("paged KV placement location " + std::to_string(location) +
                                  " is not page-aligned with position " +
                                  std::to_string(position));
    }
    auto &entry = pages[static_cast<std::size_t>(position / page_size_)];
    remapped = remapped || entry != static_cast<std::int32_t>(page);
    entry = static_cast<std::int32_t>(page);
  }
  reserved_lengths_[slot] = std::max(reserved_lengths_[slot], start + count);
  if (!upload_mapping) return;
  // The device tables map whole pages: positions in an already mapped page
  // need no upload.
  if (!remapped) return;

  const std::int64_t touched = last_page - first_page + 1;
  const std::vector<std::int32_t> touched_pages(pages.begin() + first_page,
                                                pages.begin() + last_page + 1);
  pool_.page_table_.select(0, state_slot)
      .narrow(0, first_page, touched)
      .copy_(upload_int32(touched_pages, pool_.device_));
  const std::int64_t token_begin = first_page * page_size_;
  const std::int64_t token_end =
      std::min(row_capacity_, (last_page + 1) * page_size_);
  std::vector<std::int32_t> mapped;
  mapped.reserve(static_cast<std::size_t>(token_end - token_begin));
  for (std::int64_t position = token_begin; position < token_end; ++position) {
    mapped.push_back(static_cast<std::int32_t>(
        pages[static_cast<std::size_t>(position / page_size_)] * page_size_ +
        position % page_size_));
  }
  at::Tensor token_range = pool_.state_to_token_.select(0, state_slot)
                               .narrow(0, token_begin, token_end - token_begin);
  if (!pool_.shared_request_table_)
    token_range.copy_(upload_int32(mapped, pool_.device_));
  if (pool_.qsa_compact_token_table_.defined()) {
    pool_.qsa_compact_token_table_.select(0, state_slot)
        .narrow(0, token_begin, token_end - token_begin)
        .copy_(pool_.shared_request_table_ ? upload_int32(mapped, pool_.device_) : token_range);
  }
}

void PagedSequenceAllocator::commit(const PagedSequenceAllocation &allocation,
                                  std::int64_t target_length) {
  validate_active(allocation);
  const std::size_t slot = static_cast<std::size_t>(allocation.state_slot);
  if (target_length < sequence_lengths_[slot] ||
      target_length > reserved_lengths_[slot]) {
    throw std::out_of_range(
        "paged KV commit must stay inside the reserved extent");
  }
  sequence_lengths_[slot] = target_length;
}

void PagedSequenceAllocator::truncate(const PagedSequenceAllocation &allocation,
                                    std::int64_t target_length) {
  validate_active(allocation);
  const std::size_t slot = static_cast<std::size_t>(allocation.state_slot);
  const std::int64_t old_length = reserved_lengths_[slot];
  if (target_length < 0 || target_length > old_length) {
    throw std::out_of_range("invalid paged KV truncation length");
  }
  if (external_[slot]) {
    // The request allocator owns the placed positions past the committed
    // length (speculative allocate-ahead).
    sequence_lengths_[slot] = std::min(sequence_lengths_[slot], target_length);
    return;
  }
  const std::int64_t keep_pages = (target_length + page_size_ - 1) / page_size_;
  while (static_cast<std::int64_t>(sequence_pages_[slot].size()) > keep_pages) {
    const std::int32_t page = sequence_pages_[slot].back();
    sequence_pages_[slot].pop_back();
    decrement_page(page);
  }
  sequence_lengths_[slot] = target_length;
  reserved_lengths_[slot] = target_length;
  if (target_length < old_length) {
    const std::int64_t old_pages = (old_length + page_size_ - 1) / page_size_;
    if (keep_pages < old_pages) {
      // Retained pages remain pre-mapped past the committed length.  Clear
      // only mappings that belonged to pages returned to the allocator; a
      // later extension inside the retained tail can then reuse its stable
      // physical locations.
      const std::int64_t clear_begin = keep_pages * page_size_;
      const std::int64_t clear_end =
          std::min(row_capacity_, old_pages * page_size_);
      if (clear_begin < clear_end) {
        pool_.state_to_token_.select(0, allocation.state_slot)
            .narrow(0, clear_begin, clear_end - clear_begin)
            .zero_();
        if (pool_.qsa_compact_token_table_.defined()) {
          pool_.qsa_compact_token_table_.select(0, allocation.state_slot)
              .narrow(0, clear_begin, clear_end - clear_begin)
              .zero_();
        }
      }
      pool_.page_table_.select(0, allocation.state_slot)
          .narrow(0, keep_pages, old_pages - keep_pages)
          .zero_();
    }
  }
}

void PagedSequenceAllocator::release(const PagedSequenceAllocation &allocation) {
  validate_active(allocation);
  const std::size_t slot = static_cast<std::size_t>(allocation.state_slot);
  if (!external_[slot]) {
    for (const std::int32_t page : sequence_pages_[slot])
      decrement_page(page);
  }
  sequence_pages_[slot].clear();
  sequence_lengths_[slot] = 0;
  reserved_lengths_[slot] = 0;
  active_[slot] = false;
  rebuild_metadata(allocation.state_slot);
  external_[slot] = false;
}

void PagedSequenceAllocator::clear() {
  pool_.clear_storage();
  free_pages_.clear();
  for (std::int32_t page = 1; page <= page_count_; ++page) {
    free_pages_.insert(page);
  }
  std::fill(sequence_lengths_.begin(), sequence_lengths_.end(), 0);
  std::fill(reserved_lengths_.begin(), reserved_lengths_.end(), 0);
  for (auto &pages : sequence_pages_)
    pages.clear();
  std::fill(active_.begin(), active_.end(), false);
  std::fill(page_references_.begin(), page_references_.end(), 0);
  prefixes_.clear();
  pool_.page_table_.zero_();
  if (!pool_.shared_request_table_) pool_.state_to_token_.zero_();
  if (pool_.qsa_compact_token_table_.defined()) {
    pool_.qsa_compact_token_table_.zero_();
  }
  copy_on_write_count_ = 0;
  out_of_memory_count_ = 0;
}

std::vector<std::int32_t>
PagedSequenceAllocator::locations(const PagedSequenceAllocation &allocation,
                                std::int64_t start, std::int64_t count) const {
  validate_active(allocation);
  const std::int64_t length = reserved_length(allocation.state_slot);
  if (start < 0 || count < 0 || start + count > length) {
    throw std::out_of_range("paged KV location range is invalid");
  }
  const std::vector<std::int32_t> row = row_locations(allocation.state_slot);
  return std::vector<std::int32_t>(row.begin() + start,
                                   row.begin() + start + count);
}

std::int32_t PagedSequenceAllocator::location(
    const PagedSequenceAllocation &allocation,
    std::int64_t logical_position) const {
  validate_active(allocation);
  const std::size_t slot = static_cast<std::size_t>(allocation.state_slot);
  if (logical_position < 0 ||
      logical_position >= reserved_lengths_[slot]) {
    throw std::out_of_range("paged KV logical position is invalid");
  }
  const std::int32_t page = sequence_pages_[slot].at(
      static_cast<std::size_t>(logical_position / page_size_));
  return static_cast<std::int32_t>(
      page * page_size_ + logical_position % page_size_);
}

bool PagedSequenceAllocator::active(
    const PagedSequenceAllocation &allocation) const noexcept {
  if (allocation.state_slot < 0 || allocation.state_slot >= state_slots_) {
    return false;
  }
  const std::size_t slot = static_cast<std::size_t>(allocation.state_slot);
  return active_[slot] && generations_[slot] == allocation.generation;
}

bool PagedSequenceAllocator::active(
    const PagedPrefixAllocation &allocation) const noexcept {
  return allocation.id != 0 && prefixes_.contains(allocation.id);
}

std::int64_t PagedSequenceAllocator::prefix_length(
    const PagedPrefixAllocation &allocation) const {
  return validate_active(allocation).length;
}

std::vector<std::int32_t>
PagedSequenceAllocator::page_ids(const PagedPrefixAllocation &allocation) const {
  return validate_active(allocation).pages;
}

bool PagedSequenceAllocator::state_slot_active(
    std::int64_t state_slot) const noexcept {
  return state_slot >= 0 && state_slot < state_slots_ &&
         active_[static_cast<std::size_t>(state_slot)];
}

std::int64_t
PagedSequenceAllocator::sequence_length(std::int64_t state_slot) const {
  validate_state_slot(state_slot);
  if (!active_[static_cast<std::size_t>(state_slot)]) {
    throw std::logic_error("paged KV state slot is not active");
  }
  return sequence_lengths_[static_cast<std::size_t>(state_slot)];
}

std::int64_t
PagedSequenceAllocator::reserved_length(std::int64_t state_slot) const {
  validate_state_slot(state_slot);
  if (!active_[static_cast<std::size_t>(state_slot)]) {
    throw std::logic_error("paged KV state slot is not active");
  }
  return reserved_lengths_[static_cast<std::size_t>(state_slot)];
}

std::vector<std::int32_t> PagedSequenceAllocator::page_ids(
    const PagedSequenceAllocation &allocation) const {
  validate_active(allocation);
  return sequence_pages_[static_cast<std::size_t>(allocation.state_slot)];
}

std::int64_t PagedSequenceAllocator::page_reference_count(
    std::int32_t page_id) const {
  if (page_id <= 0 || page_id > page_count_) {
    throw std::out_of_range("paged KV page ID is out of range");
  }
  return page_references_[static_cast<std::size_t>(page_id)];
}

std::size_t PagedSequenceAllocator::active_sequences() const noexcept {
  return static_cast<std::size_t>(
      std::count(active_.begin(), active_.end(), true));
}

void PagedSequenceAllocator::validate_active(
    const PagedSequenceAllocation &allocation) const {
  validate_state_slot(allocation.state_slot);
  const std::size_t slot = static_cast<std::size_t>(allocation.state_slot);
  if (!active_[slot])
    throw std::logic_error("paged KV sequence is not active");
  if (generations_[slot] != allocation.generation) {
    throw std::logic_error("paged KV sequence allocation is stale");
  }
}

const PagedSequenceAllocator::PrefixStorage &
PagedSequenceAllocator::validate_active(
    const PagedPrefixAllocation &allocation) const {
  const auto found = prefixes_.find(allocation.id);
  if (allocation.id == 0 || found == prefixes_.end()) {
    throw std::logic_error("paged KV prefix allocation is stale");
  }
  return found->second;
}

void PagedSequenceAllocator::rebuild_metadata(std::int64_t state_slot) {
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  at::Tensor page_row = pool_.page_table_.select(0, state_slot);
  at::Tensor token_row = pool_.state_to_token_.select(0, state_slot);
  at::Tensor compact_row;
  if (pool_.qsa_compact_token_table_.defined()) {
    compact_row = pool_.qsa_compact_token_table_.select(0, state_slot);
  }
  page_row.zero_();
  const bool write_requests = !pool_.shared_request_table_ || !external_[slot];
  if (write_requests) token_row.zero_();
  if (compact_row.defined())
    compact_row.zero_();
  if (!sequence_pages_[slot].empty()) {
    page_row
        .narrow(0, 0, static_cast<std::int64_t>(sequence_pages_[slot].size()))
        .copy_(upload_int32(sequence_pages_[slot], pool_.device_));
  }
  const std::vector<std::int32_t> token_locations = row_locations(state_slot);
  if (!token_locations.empty()) {
    if (write_requests)
      token_row.narrow(0, 0, static_cast<std::int64_t>(token_locations.size()))
          .copy_(upload_int32(token_locations, pool_.device_));
    if (compact_row.defined()) {
      compact_row
          .narrow(0, 0, static_cast<std::int64_t>(token_locations.size()))
          .copy_(token_row.narrow(
              0, 0, static_cast<std::int64_t>(token_locations.size())));
    }
  }
}

void PagedSequenceAllocator::decrement_page(std::int32_t page_id) {
  if (page_id <= 0 || page_id > page_count_) {
    throw std::out_of_range("paged KV page ID is out of range");
  }
  std::int64_t &references =
      page_references_[static_cast<std::size_t>(page_id)];
  if (references <= 0) {
    throw std::logic_error("paged KV page reference count underflow");
  }
  --references;
  if (references == 0) {
    pool_.clear_page(page_id);
    const auto [_, inserted] = free_pages_.insert(page_id);
    if (!inserted)
      throw std::logic_error("paged KV page was double-freed");
  }
}

std::vector<std::int32_t>
PagedSequenceAllocator::row_locations(std::int64_t state_slot) const {
  validate_state_slot(state_slot);
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  std::vector<std::int32_t> result;
  result.reserve(static_cast<std::size_t>(reserved_lengths_[slot]));
  for (const std::int32_t page : sequence_pages_[slot]) {
    for (std::int64_t offset = 0; offset < page_size_; ++offset) {
      if (static_cast<std::int64_t>(result.size()) == reserved_lengths_[slot]) {
        return result;
      }
      result.push_back(static_cast<std::int32_t>(page * page_size_ + offset));
    }
  }
  return result;
}

std::int64_t PagedSequenceAllocator::page_table_entries() const noexcept {
  std::int64_t entries = 0;
  for (const std::vector<std::int32_t> &pages : sequence_pages_)
    entries += std::count_if(pages.begin(), pages.end(),
                             [](std::int32_t page) { return page != 0; });
  return entries;
}

} // namespace qvac_grid
