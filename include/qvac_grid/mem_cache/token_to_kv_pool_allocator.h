#pragma once

#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <vector>

#include "qvac_grid/mem_cache/base_token_to_kv_pool_allocator.h"

namespace qvac_grid {

// The page-size-1 free list of KV slots 1..size; slot 0 is the padding slot
// padded tokens write their dummy outputs to and is never handed out.
//
// The free list is host state. Allocations take slots from the head, frees are
// appended at the tail in the order given (no dedup), or, with need_sort (PD
// disaggregation), appended to release_pages and merged sorted when an
// allocation runs short.
class TokenToKVPoolAllocator final : public BaseTokenToKVPoolAllocator {
 public:
  TokenToKVPoolAllocator(std::int64_t size, bool need_sort);

  [[nodiscard]] std::int64_t size() const noexcept override { return size_; }
  [[nodiscard]] std::int64_t page_size() const noexcept override { return 1; }
  [[nodiscard]] std::int64_t available_size() const noexcept override {
    return static_cast<std::int64_t>(free_pages_.size() + release_pages_.size());
  }
  [[nodiscard]] const std::deque<std::int64_t>& free_pages() const noexcept {
    return free_pages_;
  }
  [[nodiscard]] const std::vector<std::int64_t>& release_pages() const noexcept {
    return release_pages_;
  }
  // free_pages followed by release_pages.
  [[nodiscard]] std::vector<std::int64_t> get_all_free_pages() const;
  void merge_and_sort_free();

  // need_size slots from the head; nullopt when the free list is short.
  [[nodiscard]] std::optional<std::vector<std::int64_t>> alloc(std::int64_t need_size) override;
  void free(std::span<const std::int64_t> free_index) override;
  // page_size == 1: page ids are token ids.
  void free_page_ids(std::span<const std::int64_t> page_ids) override { free(page_ids); }
  void free_group_begin() override;
  void free_group_end() override;
  void clear() override;

 private:
  std::int64_t size_;
  bool need_sort_;
  std::deque<std::int64_t> free_pages_;
  std::vector<std::int64_t> release_pages_;
  // free_group; engaged while a group is open.
  std::optional<std::vector<std::int64_t>> free_group_;
};

}  // namespace qvac_grid
