#pragma once

#include "qvac_grid/models/deepseek_v4/deepseek_v4_kv_pool.h"
#include "qvac_grid/mem_cache/request_to_token_pool.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace qvac_grid {

class SWATokenToKVPoolAllocator;
struct SwaMappingUpdate;

// A request's row of the request-to-token pool (req_pool_idx).
struct DeepseekV4RequestAllocation {
  RequestSlotAllocation request;

  bool operator==(const DeepseekV4RequestAllocation&) const = default;
};

// Device side of the DeepSeek V4 token-to-KV pool for one rank: the KV
// storage (DeepseekV4KvPool) addressed by the full-attention locations an
// SWATokenToKVPoolAllocator hands out, the request rows (req_to_token) and
// the device copy of the allocator's full_to_swa_index_mapping.
//
// The pool allocates nothing itself. The prefix cache (HybridPrefixCache
// with FULL + SWA over the allocator) owns every location; its owner hands
// a row's locations to assign_locations after each allocation and the
// mapping pages the allocator wrote to sync_mapping before the forward. SWA
// KV and C4 compressor state live at the SWA location of a token, C4, C128
// and indexer KV at its full page, C128 compressor state in the row's ring.
//
// The model asks reserve(row, length) for the extent it is about to write
// and commit(row, length) for the length it wrote (sequence_length); a
// real row's reserve only checks the assigned locations. A padding row
// (allocate_padding_request: CUDA-graph padding) maps every position to
// location 0, the padding sink.
class DeepseekV4TokenToKvPool final {
 public:
  DeepseekV4TokenToKvPool(const DeepseekV4ModelConfig& config,
                          std::int64_t max_requests,
                          std::int64_t max_context_length,
                          std::int64_t page_count,
                          std::int64_t speculative_num_draft_tokens,
                          at::Device device,
                          std::int64_t swa_page_count);

  // A request row; nullopt when every row is taken.
  [[nodiscard]] std::optional<DeepseekV4RequestAllocation> allocate_request();
  // The request row `slot`, leased by the scheduler side, with
  // written_length positions already written (a matched prefix, whose
  // locations assign_locations hands over next); nullopt when it is taken.
  [[nodiscard]] std::optional<DeepseekV4RequestAllocation> claim_request(
      std::int64_t slot, std::int64_t written_length);
  // Borrow the permanent CUDA-graph sink (slot zero), without a live lease.
  // Every position maps to location zero; release is a no-op.
  [[nodiscard]] std::optional<DeepseekV4RequestAllocation>
  allocate_padding_request();
  // The row's locations from `start` (the prefix cache's req_to_token
  // write): host copy and device row.
  void assign_locations(const DeepseekV4RequestAllocation& allocation,
                        std::int64_t start,
                        std::span<const std::int32_t> locations);
  // Several rows' locations with one device upload.
  struct LocationWrite {
    DeepseekV4RequestAllocation allocation;
    std::int64_t start = 0;
    std::span<const std::int32_t> locations;
  };
  void assign_locations(std::span<const LocationWrite> writes);
  // Mirror the allocator's reset and writes since the last call.
  void sync_mapping(SWATokenToKVPoolAllocator& allocator);
  void sync_mapping(const SwaMappingUpdate& update,
                    std::span<const std::int64_t> mapping);
  // Without a reserve hook, true when the row has locations for
  // target_length positions (a padding row always). A hook (tests that run
  // the model without a scheduler) may assign them first.
  [[nodiscard]] std::optional<std::vector<std::int32_t>> reserve(
      const DeepseekV4RequestAllocation& allocation,
      std::int64_t target_length,
      bool return_all_locations = true);
  using ReserveHook = std::function<bool(const DeepseekV4RequestAllocation&,
                                         std::int64_t target_length)>;
  void set_reserve_hook(ReserveHook hook) { reserve_hook_ = std::move(hook); }
  // The model's written length (sequence_length).
  void commit(const DeepseekV4RequestAllocation& allocation,
              std::int64_t target_length);
  // The written length after a verify (at most the assigned locations):
  // rejected positions keep their locations (the prefix cache frees them).
  void truncate(const DeepseekV4RequestAllocation& allocation,
                std::int64_t target_length);
  // Rejected draft positions keep their compressor state: a later
  // verify overwrites the ring positions before they are read.
  void discard_speculative_suffix(
      const DeepseekV4RequestAllocation& allocation,
      std::int64_t begin, std::int64_t end);
  void release(const DeepseekV4RequestAllocation& allocation);
  void clear();

  [[nodiscard]] bool active(
      const DeepseekV4RequestAllocation& allocation) const noexcept;
  [[nodiscard]] std::int64_t sequence_length(
      const DeepseekV4RequestAllocation& allocation) const;
  [[nodiscard]] std::int64_t reserved_length(
      const DeepseekV4RequestAllocation& allocation) const;
  // The row's full pages, in sequence order (location / page_size of each
  // page's first position).
  [[nodiscard]] std::vector<std::int32_t> page_ids(
      const DeepseekV4RequestAllocation& allocation) const;

  [[nodiscard]] at::Tensor swa_locations(
      const DeepseekV4RequestAllocation& allocation,
      const at::Tensor& logical_positions) const;
  [[nodiscard]] std::int32_t swa_location(
      const DeepseekV4RequestAllocation& allocation,
      std::int64_t logical_position) const;
  [[nodiscard]] at::Tensor compressed_locations(
      const DeepseekV4RequestAllocation& allocation,
      const at::Tensor& completed_logical_positions,
      std::int64_t compression_ratio) const;
  [[nodiscard]] std::int64_t compressed_location(
      const DeepseekV4RequestAllocation& allocation,
      std::int64_t logical_position,
      std::int64_t compression_ratio) const;
  // [1, pages] page ids of the row's assigned pages, from req_to_token.
  [[nodiscard]] at::Tensor compressed_page_table(
      const DeepseekV4RequestAllocation& allocation) const;
  // Widest page table a row can need.
  [[nodiscard]] std::int64_t max_pages() const noexcept { return max_pages_; }

  [[nodiscard]] at::Tensor& swa_buffer(std::int64_t layer_id) {
    return storage_.swa_buffer(layer_id);
  }
  [[nodiscard]] at::Tensor& dspark_swa_buffer(std::int64_t stage_id) {
    return storage_.dspark_swa_buffer(stage_id);
  }
  [[nodiscard]] at::Tensor& compressed_buffer(std::int64_t layer_id) {
    return storage_.compressed_buffer(layer_id);
  }
  [[nodiscard]] at::Tensor& indexer_buffer(std::int64_t layer_id) {
    return storage_.indexer_buffer(layer_id);
  }
  [[nodiscard]] at::Tensor attention_state(
      std::int64_t layer_id,
      const DeepseekV4RequestAllocation& allocation);
  [[nodiscard]] at::Tensor attention_state_pool(std::int64_t layer_id);
  [[nodiscard]] at::Tensor indexer_state_pool(std::int64_t layer_id);
  // Per-row workspaces of the non-paged indexer, refilled from the paged
  // indexer cache by every call that reads them.
  [[nodiscard]] at::Tensor index_keys(
      std::int64_t layer_id,
      const DeepseekV4RequestAllocation& allocation);
  [[nodiscard]] at::Tensor index_scales(
      std::int64_t layer_id,
      const DeepseekV4RequestAllocation& allocation);

  [[nodiscard]] const RequestToTokenPool& request_pool() const noexcept {
    return *request_pool_;
  }
  const std::shared_ptr<RequestToTokenPool>& shared_request_pool() const { return request_pool_; }
  [[nodiscard]] DeepseekV4KvPool& storage() noexcept { return storage_; }
  [[nodiscard]] const DeepseekV4KvPool& storage() const noexcept {
    return storage_;
  }
  [[nodiscard]] std::vector<DevicePoolInfo> get_device_pool_infos() const {
    return storage_.get_device_pool_infos();
  }
  [[nodiscard]] const DeepseekV4CacheLayout& layout() const noexcept {
    return storage_.layout();
  }
  [[nodiscard]] const at::Tensor& full_to_swa_index_mapping() const noexcept {
    return full_to_swa_index_mapping_;
  }
  [[nodiscard]] std::int64_t max_context_length() const noexcept {
    return max_context_length_;
  }
  // Full pages (1..page_count) and SWA pages (1..swa_page_count) the
  // allocator serving this pool must have.
  [[nodiscard]] std::int64_t page_count() const noexcept { return page_count_; }
  [[nodiscard]] std::int64_t swa_page_count() const noexcept {
    return swa_page_count_;
  }

 private:
  struct Row {
    std::vector<std::int32_t> locations;  // assigned, from position 0
    std::int64_t length = 0;              // written (sequence_length)
    bool padding = false;
    bool owns_request = false;
    bool claimed = false;
  };

  [[nodiscard]] static DeepseekV4PoolSizes make_sizes(
      const DeepseekV4ModelConfig& config,
      std::int64_t max_requests,
      std::int64_t page_count,
      std::int64_t speculative_num_draft_tokens, std::int64_t swa_page_count);
  void validate_active(const DeepseekV4RequestAllocation& allocation) const;
  [[nodiscard]] Row& row(const DeepseekV4RequestAllocation& allocation);
  [[nodiscard]] const Row& row(
      const DeepseekV4RequestAllocation& allocation) const;
  [[nodiscard]] std::size_t request_layer_index(
      std::int64_t layer_id, std::int64_t request_slot) const;

  DeepseekV4ModelConfig config_;
  std::int64_t max_requests_{};
  std::int64_t max_context_length_{};
  std::int64_t page_count_{};
  std::int64_t swa_page_count_{};
  std::int64_t max_pages_{};
  at::Device device_;
  std::shared_ptr<RequestToTokenPool> request_pool_;
  DeepseekV4KvPool storage_;
  at::Tensor full_to_swa_index_mapping_;
  std::vector<std::int64_t> host_mapping_;
  std::vector<Row> rows_;
  ReserveHook reserve_hook_;
  std::vector<at::Tensor> index_keys_;
  std::vector<at::Tensor> index_scales_;
};

}  // namespace qvac_grid
