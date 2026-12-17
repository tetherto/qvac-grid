#pragma once

#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include <optional>
#include <span>
#include <set>
#include <unordered_map>
#include <utility>

namespace qvac_grid {

struct PagedSequenceAllocation {
  std::int64_t state_slot = -1;
  std::uint64_t generation = 0;

  bool operator==(const PagedSequenceAllocation &) const = default;
};

struct PagedPrefixAllocation {
  std::uint64_t id = 0;

  bool operator==(const PagedPrefixAllocation &) const = default;
};

// Sequence/page ownership for standalone forwards and external request placement.
// The scheduler's TokenToKVPoolAllocator/PagedTokenToKVPoolAllocator owns externally
// placed pages; this allocator only maps them. The pool owns tensor storage only.
// The referenced pool must outlive this allocator.
class PagedSequenceAllocator final {
public:
  explicit PagedSequenceAllocator(PagedAttentionKvPool& pool);
  PagedSequenceAllocator(const PagedSequenceAllocator&) = delete;
  PagedSequenceAllocator& operator=(const PagedSequenceAllocator&) = delete;
  std::optional<PagedSequenceAllocation>
  allocate_sequence(std::int64_t state_slot);
  std::optional<PagedSequenceAllocation>
  fork_sequence(const PagedSequenceAllocation &source,
                std::int64_t target_state_slot);
  std::optional<PagedSequenceAllocation>
  fork_sequence_prefix(const PagedSequenceAllocation &source,
                       std::int64_t target_state_slot,
                       std::int64_t prefix_length);
  std::optional<PagedPrefixAllocation>
  retain_prefix(const PagedSequenceAllocation &source,
                std::int64_t prefix_length);
  // Second owner of the same page ids. The live sequence is not rewritten.
  std::optional<PagedPrefixAllocation>
  duplicate_prefix(const PagedPrefixAllocation &source);
  // Give this sequence private copies of pages whose reference count is above
  // one. The previous page ids stay with any retained prefix.
  std::optional<std::vector<std::pair<std::int32_t, std::int32_t>>>
  detach_shared_pages(const PagedSequenceAllocation &allocation);
  std::optional<PagedSequenceAllocation>
  fork_prefix(const PagedPrefixAllocation &source,
              std::int64_t target_state_slot);
  void release_prefix(const PagedPrefixAllocation &allocation);
  std::optional<std::vector<std::int32_t>>
  reserve(const PagedSequenceAllocation &allocation, std::int64_t target_length,
          bool return_all_locations = true);
  // Move the committed length up to a length already reserved. Does not
  // release pages, so a speculative window can stay mapped.
  void commit(const PagedSequenceAllocation &allocation,
              std::int64_t target_length);
  void truncate(const PagedSequenceAllocation &allocation,
                std::int64_t target_length);
  void release(const PagedSequenceAllocation &allocation);
  void clear();

  // External placement: the request allocator (PagedTokenToKVPoolAllocator)
  // chooses the token slots and the radix tree owns page lifetimes. An
  // external sequence starts empty; assign_locations writes its
  // req_to_token rows; reserve() then only checks that the positions were
  // placed, truncate() only lowers the committed length, and release()
  // returns no pages to this pool's free list.
  std::optional<PagedSequenceAllocation>
  allocate_external_sequence(std::int64_t state_slot);
  // Logical positions start .. start + n - 1 of the external sequence live
  // at locations[i]; a request's slots are page-aligned (location %
  // page_size == position % page_size), so each page the range touches is
  // mapped whole in the page table and the request-to-token rows, as
  // reserve() maps its pages. Positions may be placed again (the radix
  // cache re-points a row at the tree's pages).
  void assign_locations(const PagedSequenceAllocation &allocation, std::int64_t start,
                        std::span<const std::int32_t> locations,
                        bool upload_mapping = true);
  [[nodiscard]] bool external(std::int64_t state_slot) const;

  [[nodiscard]] std::vector<std::int32_t>
  locations(const PagedSequenceAllocation &allocation, std::int64_t start,
            std::int64_t count) const;
  [[nodiscard]] std::int32_t location(
      const PagedSequenceAllocation &allocation,
      std::int64_t logical_position) const;

  [[nodiscard]] bool
  active(const PagedSequenceAllocation &allocation) const noexcept;
  [[nodiscard]] bool state_slot_active(std::int64_t state_slot) const noexcept;
  [[nodiscard]] std::int64_t sequence_length(std::int64_t state_slot) const;
  [[nodiscard]] std::int64_t reserved_length(std::int64_t state_slot) const;
  [[nodiscard]] std::vector<std::int32_t>
  page_ids(const PagedSequenceAllocation &allocation) const;
  [[nodiscard]] std::int64_t page_reference_count(
      std::int32_t page_id) const;

  [[nodiscard]] std::int64_t available_pages() const noexcept {
    return static_cast<std::int64_t>(free_pages_.size());
  }
  [[nodiscard]] std::int64_t available_tokens() const noexcept {
    return available_pages() * page_size_;
  }
  [[nodiscard]] std::int64_t used_pages() const noexcept {
    return page_count_ - available_pages();
  }
  [[nodiscard]] std::size_t active_sequences() const noexcept;
  [[nodiscard]] std::size_t active_prefixes() const noexcept {
    return prefixes_.size();
  }
  [[nodiscard]] bool
  active(const PagedPrefixAllocation &allocation) const noexcept;
  [[nodiscard]] std::int64_t
  prefix_length(const PagedPrefixAllocation &allocation) const;
  [[nodiscard]] std::vector<std::int32_t>
  page_ids(const PagedPrefixAllocation &allocation) const;
  [[nodiscard]] std::uint64_t copy_on_write_count() const noexcept {
    return copy_on_write_count_;
  }
  [[nodiscard]] std::uint64_t out_of_memory_count() const noexcept {
    return out_of_memory_count_;
  }
  [[nodiscard]] std::int64_t page_table_entries() const noexcept;
private:
  struct PrefixStorage {
    std::int64_t length = 0;
    std::vector<std::int32_t> pages;
  };

  void validate_active(const PagedSequenceAllocation &allocation) const;
  const PrefixStorage &
  validate_active(const PagedPrefixAllocation &allocation) const;
  void validate_state_slot(std::int64_t state_slot) const;
  void rebuild_metadata(std::int64_t state_slot);
  void decrement_page(std::int32_t page_id);
  std::vector<std::int32_t> row_locations(std::int64_t state_slot) const;
  PagedAttentionKvPool& pool_;
  const std::int64_t state_slots_, row_capacity_, page_size_, page_count_;
  std::set<std::int32_t> free_pages_;
  std::vector<std::int64_t> sequence_lengths_;
  std::vector<std::int64_t> reserved_lengths_;
  std::vector<std::vector<std::int32_t>> sequence_pages_;
  std::vector<std::uint64_t> generations_;
  std::vector<bool> active_;
  std::vector<bool> external_;
  std::vector<std::int64_t> page_references_;
  std::unordered_map<std::uint64_t, PrefixStorage> prefixes_;
  std::uint64_t next_prefix_id_ = 1;
  std::uint64_t copy_on_write_count_ = 0;
  std::uint64_t out_of_memory_count_ = 0;
};

} // namespace qvac_grid
