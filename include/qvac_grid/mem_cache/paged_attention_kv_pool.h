#pragma once

#include <ATen/ATen.h>
#include "qvac_grid/kernels/kv_cache_prefix.h"
#include "qvac_grid/managers/cache_controller.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include <memory>

#include "qvac_grid/mem_cache/kv_cache_copy.h"

namespace qvac_grid {
class PackageKernels;
class RadixAttention;
class KVLayerView;
class PlainPoolRouter;

struct MHATransferBufferInfo;
struct DevicePoolInfo;

enum class AttentionKvKind : std::uint8_t { Mha = 0, Qsa = 1 };

class PagedAttentionKvPool final {
public:
  PagedAttentionKvPool(std::int64_t state_slots,
                       std::int64_t max_context_length, std::int64_t page_size,
                       std::int64_t page_count, std::int64_t head_dimension,
                       at::Device device, at::ScalarType dtype = at::kBFloat16,
                       bool defer_storage = false,
                       at::Tensor request_table = {});
  ~PagedAttentionKvPool();

  // Lazily created; existing callers keep their storage/dispatch unchanged.
  // The pool owns both objects; routed layer records borrow this view.
  PlainPoolRouter& layer_router(const PackageKernels* kernels = nullptr);

  PagedAttentionKvPool(const PagedAttentionKvPool &) = delete;
  PagedAttentionKvPool &operator=(const PagedAttentionKvPool &) = delete;
  PagedAttentionKvPool(PagedAttentionKvPool &&) = delete;
  PagedAttentionKvPool &operator=(PagedAttentionKvPool &&) = delete;

  std::size_t register_layer(AttentionKvKind kind,
                             std::int64_t qsa_compress_ratio = 4,
                             std::int64_t qsa_index_dimension = 128);
  // Multi-head attention layer whose caches are [tokens, kv_heads, head_dim]
  // (FlashInfer NHD with page_size tokens per page). register_layer(Mha)
  // keeps the single-head [tokens, head_dim] layout.
  std::size_t register_mha_layer(std::int64_t kv_heads);
  // Deferred pools collect every layer descriptor first, then allocate all
  // physical tensors together after model loading and memory sizing.
  void allocate_storage();
  [[nodiscard]] bool storage_allocated() const noexcept;
  // Data tensors only, excluding placement tables.
  [[nodiscard]] std::size_t memory_usage_bytes() const;
  void register_layer_transfer_counter(LayerDoneCounter* counter, std::vector<int> layers) {
    layer_transfer_.bind(counter, std::move(layers), layer_count());
  }
  // Descriptor/transfer access must not wait on the consumer it is producing.
  [[nodiscard]] const at::Tensor& raw_key_cache(std::size_t layer) const;
  [[nodiscard]] const at::Tensor& raw_value_cache(std::size_t layer) const;
  // Persistent MHA views for host construction.
  // Tensor references retain storage without waiting on an H2D consumer.
  [[nodiscard]] MHATransferBufferInfo get_device_buffer_info() const;
  // Pools carried beside the full KV, here the compressed QSA keys (indices
  // from KV, physical layer IDs). Empty when no layer has a sidecar;
  // request-private state is excluded.
  [[nodiscard]] std::vector<DevicePoolInfo> get_device_pool_infos() const;
  void store(std::size_t layer, const at::Tensor &token_locations,
             const at::Tensor &key, const at::Tensor &value);
  // set_kv_buffer_prefix_valid for already converted storage tensors (same
  // dtype contract as store). No host accepted-length readback or packed
  // temporary rows, including during graph replay.
  void store_prefix(const PackageKernels&, std::size_t layer,
                    at::Tensor locations, at::Tensor commit_lens,
                    const at::Tensor& key, const at::Tensor& value);
  // The MHA pool entrypoint: quantization precedes the storage-dtype writer. A
  // fused scalar scale leaves inputs intact; eager tensor division mutates them
  // in place. layer_index is the router's view-layer override.
  void set_kv_buffer_prefix_valid(const PackageKernels&, const RadixAttention&,
      std::size_t layer_index, at::Tensor locations, at::Tensor commit_lens,
      at::Tensor key, at::Tensor value,
      const KVCacheScale& key_scale = {}, const KVCacheScale& value_scale = {});
  [[nodiscard]] at::Tensor gather_key(std::size_t layer,
                                      const at::Tensor &token_locations) const;
  [[nodiscard]] at::Tensor
  gather_value(std::size_t layer, const at::Tensor &token_locations) const;
  [[nodiscard]] at::Tensor
  locations_for_positions(std::int64_t state_slot,
                          const at::Tensor &logical_positions) const;
  [[nodiscard]] at::Tensor
  locations_for_positions(const at::Tensor &state_indices,
                          const at::Tensor &logical_positions) const;
  [[nodiscard]] at::Tensor
  page_table_for_states(const at::Tensor &state_indices) const;
  [[nodiscard]] const at::Tensor &key_cache(std::size_t layer) const;
  [[nodiscard]] const at::Tensor &value_cache(std::size_t layer) const;
  [[nodiscard]] const at::Tensor &
  qsa_compressed_key_cache(std::size_t layer) const;
  [[nodiscard]] const at::Tensor &qsa_compact_token_table() const;
  [[nodiscard]] const at::Tensor &page_table() const noexcept {
    return page_table_;
  }
  [[nodiscard]] const at::Tensor &state_to_token() const noexcept {
    return state_to_token_;
  }

  [[nodiscard]] std::int64_t state_slots() const noexcept {
    return state_slots_;
  }
  // Attention width: the public context.
  [[nodiscard]] std::int64_t max_context_length() const noexcept {
    return max_context_length_;
  }
  // Row width for allocation and bounds: a borrowed request table's width
  // (context plus speculative headroom), else the context.
  [[nodiscard]] std::int64_t request_row_capacity() const noexcept {
    return row_capacity_;
  }
  [[nodiscard]] std::int64_t page_size() const noexcept { return page_size_; }
  [[nodiscard]] std::int64_t page_count() const noexcept { return page_count_; }
  [[nodiscard]] std::int64_t head_dimension() const noexcept {
    return head_dimension_;
  }
  [[nodiscard]] std::int64_t physical_token_capacity() const noexcept {
    return page_count_ * page_size_;
  }
  [[nodiscard]] std::size_t layer_count() const noexcept {
    return layers_.size();
  }
  // MHATokenToKVPool: the copy plan belongs to the target KV pool, not to
  // whichever speculative algorithm first needs to compact a verify tree.
  // Initialize after storage is final and before CUDA graph capture.
  void init_kv_copy_and_warmup(const PackageKernels&);
  void init_kv_copy_and_warmup(KvCacheCopyKernel);
  void move_kv_cache(const at::Tensor& target, const at::Tensor& source) const;

private:
  friend class PagedSequenceAllocator;
  LayerTransferBinding layer_transfer_;
  bool storage_frozen_ = false;
  struct LayerStorage {
    AttentionKvKind kind;
    at::Tensor key;
    at::Tensor value;
    std::int64_t mha_kv_heads = 0;
    std::int64_t qsa_compress_ratio = 0;
    std::int64_t qsa_index_dimension = 0;
    at::Tensor qsa_compressed_key;
  };
  void validate_state_slot(std::int64_t state_slot) const;
  void clear_page(std::int32_t page_id);
  void copy_page(std::int32_t source_page, std::int32_t replacement);
  void clear_storage();
  const LayerStorage &layer(std::size_t index) const;
  LayerStorage &layer(std::size_t index);

  std::int64_t state_slots_;
  std::int64_t max_context_length_;
  std::int64_t row_capacity_;
  std::int64_t page_size_;
  std::int64_t page_count_;
  std::int64_t max_pages_per_sequence_;
  std::int64_t head_dimension_;
  at::Device device_;
  at::ScalarType dtype_;
  bool defer_storage_ = false;
  bool shared_request_table_ = false;

  std::vector<LayerStorage> layers_;
  std::unique_ptr<KvCacheCopy> kv_copy_;
  [[nodiscard]] std::vector<at::Tensor> kv_copy_buffers() const;
  at::Tensor page_table_;
  at::Tensor state_to_token_;
  at::Tensor qsa_compact_token_table_;
  std::unique_ptr<KVLayerView> routed_view_;
  std::unique_ptr<PlainPoolRouter> layer_router_;
};

} // namespace qvac_grid
