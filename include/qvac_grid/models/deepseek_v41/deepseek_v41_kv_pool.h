#pragma once
#include "qvac_grid/models/deepseek_v41/deepseek_v41_pool_layout.h"
#include "qvac_grid/managers/cache_controller.h"
#include "qvac_grid/mem_cache/device_pool_info.h"
#include <ATen/ATen.h>
namespace qvac_grid {
// Paged Hopper layout. Compressed KV and index K alias the nearest preceding
// source of the same ratio; pending-pair state belongs only to its writer.
class DeepseekV41KvPool {
 public:
  DeepseekV41KvPool(DeepseekV41PoolOptions options, DeepseekV41PoolSizes sizes,
                   const at::Device& device);
  const at::Tensor& swa_buffer(std::int64_t layer) const;
  const at::Tensor& compressed_buffer(std::int64_t layer) const;
  const at::Tensor& indexer_buffer(std::int64_t layer) const;
  bool fp4_index() const {return options_.fp4_index;}
  const at::Tensor& pair_state(std::int64_t layer) const;
  std::int64_t source_layer_of(std::int64_t layer) const;
  std::int64_t pair_ring_size() const {return get_compress_state_ring_size(2,options_.speculative_num_draft_tokens);}
  void clear_request(std::int64_t slot);
  void copy_request(std::int64_t from, std::int64_t to);
  void clear_compressed_page(std::int64_t page);
  void copy_compressed_page(std::int64_t from, std::int64_t to);
  std::uint64_t allocated_bytes() const;
  // Persistent owner stores only; request-private pending-pair state is rebuilt.
  [[nodiscard]] std::vector<DevicePoolInfo> get_device_pool_infos() const;
  // The read accessors above wait for the reading layer's host load (owners
  // load no later than readers).
  void register_layer_transfer_counter(LayerDoneCounter* counter, std::vector<int> layers) {
    layer_transfer_.bind(counter, std::move(layers), swa_.size());
  }
 private:
  void check_slot(std::int64_t slot) const;
  void check_page(std::int64_t page) const;
  DeepseekV41PoolOptions options_;
  DeepseekV41PoolSizes sizes_;
  std::vector<std::int64_t> sources_;
  std::vector<at::Tensor> swa_, compressed_, index_, state_;
  LayerTransferBinding layer_transfer_;
};
}  // namespace qvac_grid
