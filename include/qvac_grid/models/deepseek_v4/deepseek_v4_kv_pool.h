#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <vector>

#include "qvac_grid/models/deepseek_v4/deepseek_v4_cache_layout.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/managers/cache_controller.h"
#include "qvac_grid/mem_cache/device_pool_info.h"

namespace qvac_grid {

struct DeepseekV4PoolSizes {
  std::int64_t full_tokens{};
  std::int64_t swa_tokens{};
  std::int64_t c4_tokens{};
  std::int64_t c128_tokens{};
  std::int64_t c4_state_rows{};
  std::int64_t c128_state_rows{};
};

// Rank-local storage in DeepSeek V4's non-unified CUDA KV layout.  Address
// translation and attention are separate backend concerns.
class DeepseekV4KvPool final {
 public:
  DeepseekV4KvPool(const DeepseekV4ModelConfig& config,
                   DeepseekV4PoolSizes sizes,
                   std::int64_t speculative_num_draft_tokens,
                   const at::Device& device);

  [[nodiscard]] const DeepseekV4CacheLayout& layout() const noexcept {
    return layout_;
  }
  [[nodiscard]] const DeepseekV4PoolSizes& sizes() const noexcept {
    return sizes_;
  }
  [[nodiscard]] const std::vector<at::Tensor>& swa_buffers() const noexcept {
    return swa_buffers_;
  }
  [[nodiscard]] const std::vector<at::Tensor>& c4_buffers() const noexcept {
    return c4_buffers_;
  }
  [[nodiscard]] const std::vector<at::Tensor>& c128_buffers() const noexcept {
    return c128_buffers_;
  }
  [[nodiscard]] const std::vector<at::Tensor>& indexer_buffers() const noexcept {
    return indexer_buffers_;
  }
  [[nodiscard]] const std::vector<at::Tensor>&
  attention_state_buffers() const noexcept {
    return attention_state_buffers_;
  }
  [[nodiscard]] const std::vector<at::Tensor>&
  indexer_state_buffers() const noexcept {
    return indexer_state_buffers_;
  }
  [[nodiscard]] at::Tensor& swa_buffer(std::int64_t layer_id);
  [[nodiscard]] const at::Tensor& swa_buffer(
      std::int64_t layer_id) const;
  // Transfer ownership after profiling; keep the same layer views and addresses.
  void transfer_dspark_storage(std::vector<at::Tensor>& storage);
  [[nodiscard]] at::Tensor& dspark_swa_buffer(std::int64_t stage_id);
  [[nodiscard]] const at::Tensor& dspark_swa_buffer(
      std::int64_t stage_id) const;
  [[nodiscard]] at::Tensor& compressed_buffer(std::int64_t layer_id);
  [[nodiscard]] const at::Tensor& compressed_buffer(
      std::int64_t layer_id) const;
  [[nodiscard]] at::Tensor& indexer_buffer(std::int64_t layer_id);
  [[nodiscard]] const at::Tensor& indexer_buffer(
      std::int64_t layer_id) const;
  [[nodiscard]] at::Tensor& attention_state_buffer(
      std::int64_t layer_id);
  [[nodiscard]] const at::Tensor& attention_state_buffer(
      std::int64_t layer_id) const;
  [[nodiscard]] at::Tensor& indexer_state_buffer(
      std::int64_t layer_id);
  [[nodiscard]] const at::Tensor& indexer_state_buffer(
      std::int64_t layer_id) const;
  void clear_compressed_page(std::int32_t page_id);
  void copy_compressed_page(std::int32_t source_page,
                            std::int32_t target_page);
  [[nodiscard]] std::uint64_t allocated_bytes() const noexcept;
  // Persistent target regions only. Tensor
  // views retain storage; request-private state and separate draft pools are
  // absent.
  [[nodiscard]] std::vector<DevicePoolInfo> get_device_pool_infos() const;
  // Layer transfer waits: the read accessors above wait for the layer's host
  // load; layers[i] is target layer i's transfer ID.
  void register_layer_transfer_counter(LayerDoneCounter* counter, std::vector<int> layers) {
    layer_transfer_.bind(counter, std::move(layers), layout_.target_layers.size());
  }

 private:
  [[nodiscard]] std::vector<at::Tensor>
  make_packed_kv_buffers(std::int64_t tokens, std::int64_t local_page_size,
                         std::int64_t logical_page_size,
                         std::int64_t layers) const;
  [[nodiscard]] at::Tensor make_compress_state(
      std::int64_t requested_rows, std::int64_t ratio,
      std::int64_t head_dimension, bool overlap) const;

  at::Device device_;
  DeepseekV4CacheLayout layout_;
  DeepseekV4PoolSizes sizes_;
  std::vector<at::Tensor> swa_buffers_;
  std::vector<at::Tensor> dspark_swa_buffers_;
  const std::vector<at::Tensor>* dspark_storage_ = &dspark_swa_buffers_;
  std::vector<at::Tensor> c4_buffers_;
  std::vector<at::Tensor> c128_buffers_;
  std::vector<at::Tensor> indexer_buffers_;
  // Indexed by absolute target layer. Undefined tensors represent FULL layers.
  std::vector<at::Tensor> attention_state_buffers_;
  std::vector<at::Tensor> indexer_state_buffers_;
  LayerTransferBinding layer_transfer_;
};

}  // namespace qvac_grid
