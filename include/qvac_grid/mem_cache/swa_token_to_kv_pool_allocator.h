#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "qvac_grid/mem_cache/base_token_to_kv_pool_allocator.h"

namespace qvac_grid {

struct SwaMappingUpdate {
  bool reset = false;
  std::vector<std::int64_t> pages;
};

// The allocator of a hybrid KV cache whose full-attention and sliding-window
// (SWA) layers live in two pools. It composes two allocators, two
// TokenToKVPoolAllocator at page size 1 and two PagedTokenToKVPoolAllocator
// above it, and pairs every full-attention slot it hands out with an SWA slot
// through the token-level full_to_swa_index_mapping. Callers address KV by
// full-attention index only; the SWA layers find their slot through the
// mapping (translate_loc_from_full_to_swa), and the prefix cache releases the
// SWA side of a range before its full side when the range leaves the sliding
// window (free_swa / free_swa_segment, then free_full / free_full_segment).
//
// The mapping has size + page_size entries, 0 meaning "no SWA peer" (slot /
// page 0 of the SWA pool is the padding sink and is never handed out),
// followed by one trailing -1, so a last_loc of -1 (a row with no prefix)
// translates to -1 for the SWA allocator as well.
//
// The mapping, like the free lists, is kept on the host. The kernels that read
// it on the device (the attention backends' translate, KV compressors) get it
// from a device mirror kept by the KV pool: after a batch's allocator calls and
// before its forward, the mirror's owner clears the device mapping if it was
// reset, then uploads the pages written since the last update or reset.
//
// Not implemented: the per-request SWA ring, resize(), get_cpu_copy /
// load_cpu_copy, and an allocator for all-SWA models. The two invariants
// (swa.peer_mapped, swa.peer_released) are always checked and throw
// std::logic_error.
class SWATokenToKVPoolAllocator final : public BaseTokenToKVPoolAllocator {
 public:
  SWATokenToKVPoolAllocator(std::int64_t size, std::int64_t size_swa, std::int64_t page_size,
                            bool need_sort);

  [[nodiscard]] std::int64_t size() const noexcept override;
  [[nodiscard]] std::int64_t size_full() const noexcept override { return size_full_; }
  [[nodiscard]] std::int64_t size_swa() const noexcept { return size_swa_; }
  [[nodiscard]] std::int64_t page_size() const noexcept override { return page_size_; }
  [[nodiscard]] bool need_sort() const noexcept { return need_sort_; }
  // min(full, SWA): what a request that needs both can get.
  [[nodiscard]] std::int64_t available_size() const noexcept override;
  [[nodiscard]] std::int64_t full_available_size() const noexcept;
  [[nodiscard]] std::int64_t swa_available_size() const noexcept;
  [[nodiscard]] std::int64_t owner_available_size() const noexcept override {
    return full_available_size();
  }
  [[nodiscard]] std::vector<std::string> window_pool_names() const override { return {"swa"}; }
  [[nodiscard]] std::int64_t window_available_size(const std::string& name) const override {
    return window_capacity_and_available(name).second;
  }
  [[nodiscard]] std::pair<std::int64_t, std::int64_t>
  window_capacity_and_available(const std::string& name) const override {
    if (name != "swa") throw std::invalid_argument("no window pool " + name);
    return {size_swa_, swa_available_size()};
  }
  [[nodiscard]] std::string debug_print() const override;

  // The two sub-allocators (TokenToKVPoolAllocator at page size 1, else
  // PagedTokenToKVPoolAllocator).
  [[nodiscard]] BaseTokenToKVPoolAllocator& full_attn_allocator() noexcept { return *full_; }
  [[nodiscard]] const BaseTokenToKVPoolAllocator& full_attn_allocator() const noexcept {
    return *full_;
  }
  [[nodiscard]] BaseTokenToKVPoolAllocator& swa_attn_allocator() noexcept { return *swa_; }
  [[nodiscard]] const BaseTokenToKVPoolAllocator& swa_attn_allocator() const noexcept {
    return *swa_;
  }

  // The host mapping, size_full() + page_size() + 1 entries (see above).
  [[nodiscard]] std::span<const std::int64_t> full_to_swa_index_mapping() const noexcept {
    return mapping_;
  }
  // The device mirror clears all entries except the sentinel on reset.
  // The ascending pages contain writes since the last update or reset.
  [[nodiscard]] SwaMappingUpdate take_mapping_update();
  // mapping[kv_indices], with torch's indexing (-1 is the trailing -1).
  [[nodiscard]] std::vector<std::int64_t> translate_loc_from_full_to_swa(
      std::span<const std::int64_t> kv_indices) const;

  // Page size 1 only: need_size paired slots; nullopt when either pool is
  // short.
  [[nodiscard]] std::optional<std::vector<std::int64_t>> alloc(std::int64_t need_size) override;
  [[nodiscard]] bool new_pages_available(std::int64_t num_full_pages,
                                         std::int64_t num_swa_pages) const noexcept;
  // Page size > 1: both allocators extend with the same seq_lens (the SWA
  // side from the translated last_loc), so their pages pair up one to one;
  // nullopt, with nothing taken, when either pool lacks the new pages.
  [[nodiscard]] std::optional<std::vector<std::int64_t>> alloc_extend(
      std::span<const std::int64_t> prefix_lens, std::span<const std::int64_t> seq_lens,
      std::span<const std::int64_t> last_loc, std::int64_t extend_num_tokens) override;
  // Page size > 1, one row: full KV for the whole extend, SWA KV only for its
  // last swa_tail_len tokens; the full tokens before the tail have no SWA peer.
  [[nodiscard]] std::optional<std::vector<std::int64_t>> alloc_extend_swa_tail(
      std::span<const std::int64_t> prefix_lens, std::span<const std::int64_t> seq_lens,
      std::span<const std::int64_t> last_loc, std::int64_t extend_num_tokens,
      std::int64_t swa_tail_len);
  // Page size > 1. There is no capacity check across the two pools: when one
  // side is short the other side's new pages stay taken and nullopt is
  // returned (the scheduler checks capacity before decoding).
  [[nodiscard]] std::optional<std::vector<std::int64_t>> alloc_decode(
      std::span<const std::int64_t> seq_lens, std::span<const std::int64_t> last_loc) override;

  // Both sides: free_swa, then free_full. Not idempotent.
  void free(std::span<const std::int64_t> free_index) override;
  void set_full_to_swa_mapping(std::span<const std::int64_t> full_indices,
                               std::span<const std::int64_t> swa_indices);
  void clear_full_to_swa_mapping(std::span<const std::int64_t> full_indices);
  // The SWA peers of an arbitrary slot set (whole pages above page size 1;
  // slots with no peer are skipped), and their mapping entries.
  void free_swa(std::span<const std::int64_t> free_index);
  // free_swa() for a kv-row segment (page-aligned start); every page's first
  // slot must have an SWA peer.
  void free_swa_segment(std::span<const std::int64_t> free_index, std::int64_t start_pos);
  // Full slots whose SWA peers are already released (mapping entries 0).
  void free_full(std::span<const std::int64_t> free_index) override;
  void free_segment(std::span<const std::int64_t> free_index, std::int64_t start_pos) override;
  void free_full_segment(std::span<const std::int64_t> free_index,
                         std::int64_t start_pos) override;
  // SWA frees in a group resolve their peers (and clear the mapping) at the
  // call, and release the peers at free_group_end; the full side is deferred
  // by the full allocator's own group.
  void free_group_begin() override;
  void free_group_end() override;
  void clear() override;

 private:
  void free_swa_pages(std::span<const std::int64_t> free_index, std::int64_t start_pos);
  void release_swa(std::vector<std::int64_t> swa_indices);
  [[nodiscard]] std::vector<std::int64_t> expand_to_full_pages(
      std::span<const std::int64_t> indices) const;
  [[nodiscard]] std::size_t mapping_index(std::int64_t index) const;
  void write_mapping(std::int64_t index, std::int64_t value);
  void check_peers_released(std::span<const std::int64_t> free_index, const char* msg) const;
  void check_capacity() const;

  std::int64_t size_full_;
  std::int64_t size_swa_;
  std::int64_t page_size_;
  bool need_sort_;
  std::unique_ptr<BaseTokenToKVPoolAllocator> full_;
  std::unique_ptr<BaseTokenToKVPoolAllocator> swa_;
  std::vector<std::int64_t> mapping_;
  // free_group is not None.
  bool in_free_group_ = false;
  // swa_free_group / swa_page_ids_group, concatenated in call order.
  std::vector<std::int64_t> swa_free_group_;
  std::vector<std::int64_t> swa_page_ids_group_;
  std::vector<char> mapping_page_dirty_;
  std::vector<std::int64_t> dirty_mapping_pages_;
  bool mapping_reset_pending_ = false;
};

}  // namespace qvac_grid
