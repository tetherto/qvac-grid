#pragma once

#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <vector>

#include "qvac_grid/mem_cache/base_token_to_kv_pool_allocator.h"

namespace qvac_grid {

// The free list of KV pages behind a page-aligned req_to_token row. Token index
// t lives on page t / page_size; page 0 is the padding page and is never handed
// out.
//
// The free list is host state. Allocations take pages from the head, frees are
// prepended (or staged and merged sorted when need_sort, as in PD
// disaggregation).
class PagedTokenToKVPoolAllocator final : public BaseTokenToKVPoolAllocator {
 public:
  PagedTokenToKVPoolAllocator(std::int64_t size, std::int64_t page_size, bool need_sort);

  [[nodiscard]] std::int64_t size() const noexcept override { return size_; }
  [[nodiscard]] std::int64_t page_size() const noexcept override { return page_size_; }
  [[nodiscard]] std::int64_t num_pages() const noexcept { return num_pages_; }
  [[nodiscard]] std::int64_t available_size() const noexcept override;
  [[nodiscard]] const std::deque<std::int64_t>& free_pages() const noexcept {
    return free_pages_;
  }
  [[nodiscard]] std::int64_t num_staged_pages() const noexcept { return num_staged_pages_; }
  [[nodiscard]] std::vector<std::int64_t> get_all_free_pages() const;
  void merge_and_sort_free();

  // need_size page-aligned tokens on whole pages from the head.
  [[nodiscard]] std::optional<std::vector<std::int64_t>> alloc(std::int64_t need_size) override;
  // Tokens prefix_lens[i] .. seq_lens[i] - 1 of every row, in batch order:
  // the rest of the row's last page (last_loc[i] + 1 ...), then whole new
  // pages, then one partial page. nullopt when the pages are short.
  [[nodiscard]] std::optional<std::vector<std::int64_t>> alloc_extend(
      std::span<const std::int64_t> prefix_lens, std::span<const std::int64_t> seq_lens,
      std::span<const std::int64_t> last_loc, std::int64_t extend_num_tokens) override;
  // One token per row at position seq_lens[i] - 1: last_loc[i] + 1, or the
  // first token of a new page when seq_lens[i] % page_size == 1.
  [[nodiscard]] std::optional<std::vector<std::int64_t>> alloc_decode(
      std::span<const std::int64_t> seq_lens, std::span<const std::int64_t> last_loc) override;

  // Every page any of free_index touches, once.
  void free(std::span<const std::int64_t> free_index) override;
  // kv_row[start_pos : start_pos + n] of one request; start_pos is page
  // aligned and each page's tokens are contiguous.
  void free_segment(std::span<const std::int64_t> free_index, std::int64_t start_pos) override;
  // Exactly these pages; no page twice.
  void free_page_ids(std::span<const std::int64_t> page_ids) override;
  // Frees between begin and end are released together at end.
  void free_group_begin() override;
  void free_group_end() override;
  void clear() override;

 private:
  void release_page_ids(std::vector<std::int64_t> page_ids);
  void take_head(std::int64_t count);

  std::int64_t size_;
  std::int64_t page_size_;
  std::int64_t num_pages_;
  bool need_sort_;
  std::deque<std::int64_t> free_pages_;
  std::vector<std::vector<std::int64_t>> staged_pages_;
  std::int64_t num_staged_pages_ = 0;
  // free_group / free_page_ids_group; engaged while a group is open.
  std::optional<std::vector<std::int64_t>> free_group_;
  std::vector<std::int64_t> free_page_ids_group_;
};

}  // namespace qvac_grid
