#include "qvac_grid/models/deepseek_v4/deepseek_v4_kv_pool.h"

#include <limits>
#include <stdexcept>
#include <string>

namespace qvac_grid {
namespace {

std::int64_t ceil_div(std::int64_t value, std::int64_t divisor) {
  return (value + divisor - 1) / divisor;
}

// Physical KV page count: the paged allocator reserves one page at the
// logical (model-wide) page size, so the highest token index is
// size + logical_page_size - 1. Every V4 KV pool and the C4 indexer pool use
// it: the SWA pools with the SWA page size, the compressed KV pools and the
// C4 indexer pool with the model-wide page size (256).
std::int64_t physical_kv_pages(std::int64_t size,
                               std::int64_t physical_page_size,
                               std::int64_t logical_page_size) {
  return ceil_div(size + logical_page_size, physical_page_size);
}

std::int64_t packed_page_bytes(std::int64_t page_size,
                               std::int64_t bytes_per_token) {
  return ceil_div(page_size * bytes_per_token, 576) * 576;
}

}  // namespace

DeepseekV4KvPool::DeepseekV4KvPool(
    const DeepseekV4ModelConfig& config, DeepseekV4PoolSizes sizes,
    std::int64_t speculative_num_draft_tokens, const at::Device& device)
    : device_(device),
      layout_(DeepseekV4CacheLayout::from_config(
          config, speculative_num_draft_tokens)),
      sizes_(sizes) {
  if (sizes.full_tokens <= 0 || sizes.swa_tokens <= 0 ||
      sizes.c4_tokens <= 0 || sizes.c128_tokens <= 0 ||
      sizes.c4_state_rows <= 0 || sizes.c128_state_rows <= 0) {
    throw std::invalid_argument("DeepSeek V4 target cache sizes must be positive");
  }
  swa_buffers_ = make_packed_kv_buffers(
      sizes.swa_tokens, layout_.swa_page_size, layout_.swa_page_size,
      static_cast<std::int64_t>(layout_.target_layers.size()));
  dspark_swa_buffers_ = make_packed_kv_buffers(
      sizes.swa_tokens, layout_.swa_page_size, layout_.swa_page_size,
      static_cast<std::int64_t>(layout_.dspark_compression_ratios.size()));
  c4_buffers_ = make_packed_kv_buffers(
      sizes.c4_tokens, layout_.c4_page_size, layout_.page_size,
      layout_.c4_layer_count);
  c128_buffers_ = make_packed_kv_buffers(
      sizes.c128_tokens, layout_.c128_page_size, layout_.page_size,
      layout_.c128_layer_count);

  // The indexer buffers: the same page count as the C4 KV pool.
  const std::int64_t index_pages = physical_kv_pages(
      sizes.c4_tokens, layout_.c4_page_size, layout_.page_size);
  const auto byte_options =
      at::TensorOptions().device(device_).dtype(at::kByte);
  indexer_buffers_.reserve(static_cast<std::size_t>(layout_.c4_layer_count));
  for (std::int64_t layer = 0; layer < layout_.c4_layer_count; ++layer) {
    indexer_buffers_.push_back(at::zeros(
        {index_pages,
         layout_.c4_page_size * layout_.index_bytes_per_token},
        byte_options));
  }

  attention_state_buffers_.resize(layout_.target_layers.size());
  indexer_state_buffers_.resize(layout_.target_layers.size());
  for (std::size_t layer = 0; layer < layout_.target_layers.size(); ++layer) {
    const std::int64_t ratio =
        layout_.target_layers[layer].compression_ratio;
    if (ratio == 0)
      continue;
    const std::int64_t rows = ratio == 4 ? sizes.c4_state_rows
                                         : sizes.c128_state_rows;
    attention_state_buffers_[layer] =
        make_compress_state(rows, ratio,
                            layout_.qk_nope_head_dim + layout_.qk_rope_head_dim,
                            ratio == 4);
    if (ratio == 4) {
      indexer_state_buffers_[layer] =
          make_compress_state(rows, ratio, layout_.index_head_dim, true);
    }
  }
}

std::vector<at::Tensor> DeepseekV4KvPool::make_packed_kv_buffers(
    std::int64_t tokens, std::int64_t local_page_size,
    std::int64_t logical_page_size, std::int64_t layers) const {
  const std::int64_t pages =
      physical_kv_pages(tokens, local_page_size, logical_page_size);
  const std::int64_t page_bytes =
      packed_page_bytes(local_page_size, layout_.kv_bytes_per_token);
  std::vector<at::Tensor> result;
  result.reserve(static_cast<std::size_t>(layers));
  const auto options = at::TensorOptions().device(device_).dtype(at::kByte);
  for (std::int64_t layer = 0; layer < layers; ++layer)
    result.push_back(at::zeros({pages, page_bytes}, options));
  return result;
}

at::Tensor DeepseekV4KvPool::make_compress_state(
    std::int64_t requested_rows, std::int64_t ratio,
    std::int64_t head_dimension, bool overlap) const {
  const std::int64_t ring = ratio == 4 ? layout_.c4_state_ring_size
                                       : layout_.c128_state_ring_size;
  std::int64_t rows = requested_rows + ring + 1;
  rows = ceil_div(rows, ratio) * ratio;
  const std::int64_t last_dimension =
      2 * (overlap ? 2 : 1) * head_dimension;
  auto result = at::empty(
      {rows, last_dimension},
      at::TensorOptions().device(device_).dtype(at::kFloat));
  // Request slots can be reused before a layer has written every ring row.
  // Initialize the entire pool to the empty-state sentinel; allocation
  // and release restore the same representation for deterministic reuse.
  const std::int64_t item_dimension = last_dimension / 2;
  result.narrow(1, 0, item_dimension).zero_();
  result.narrow(1, item_dimension, item_dimension)
      .fill_(-std::numeric_limits<float>::infinity());
  return result;
}

at::Tensor& DeepseekV4KvPool::swa_buffer(std::int64_t layer_id) {
  return const_cast<at::Tensor&>(
      static_cast<const DeepseekV4KvPool*>(this)->swa_buffer(layer_id));
}

const at::Tensor& DeepseekV4KvPool::swa_buffer(
    std::int64_t layer_id) const {
  if (layer_id < 0 ||
      layer_id >= static_cast<std::int64_t>(swa_buffers_.size())) {
    throw std::out_of_range("DeepSeek SWA layer is out of range");
  }
  layer_transfer_.wait(static_cast<std::size_t>(layer_id));
  return swa_buffers_[static_cast<std::size_t>(layer_id)];
}

void DeepseekV4KvPool::transfer_dspark_storage(std::vector<at::Tensor>& storage) {
  if (dspark_storage_ != &dspark_swa_buffers_ || !storage.empty())
    throw std::logic_error("DSpark cache storage already transferred");
  storage = std::move(dspark_swa_buffers_);
  dspark_storage_ = &storage;
}

at::Tensor& DeepseekV4KvPool::dspark_swa_buffer(std::int64_t stage_id) {
  return const_cast<at::Tensor&>(
      static_cast<const DeepseekV4KvPool*>(this)->dspark_swa_buffer(stage_id));
}

const at::Tensor& DeepseekV4KvPool::dspark_swa_buffer(
    std::int64_t stage_id) const {
  if (stage_id < 0 ||
      stage_id >= static_cast<std::int64_t>(dspark_storage_->size())) {
    throw std::out_of_range("DeepSeek DSpark SWA stage is out of range");
  }
  return (*dspark_storage_)[static_cast<std::size_t>(stage_id)];
}

at::Tensor& DeepseekV4KvPool::compressed_buffer(std::int64_t layer_id) {
  return const_cast<at::Tensor&>(
      static_cast<const DeepseekV4KvPool*>(this)->compressed_buffer(layer_id));
}

const at::Tensor& DeepseekV4KvPool::compressed_buffer(
    std::int64_t layer_id) const {
  if (layer_id < 0 ||
      layer_id >= static_cast<std::int64_t>(layout_.target_layers.size())) {
    throw std::out_of_range("DeepSeek compressed layer is out of range");
  }
  layer_transfer_.wait(static_cast<std::size_t>(layer_id));
  const DeepseekV4LayerCacheLayout& mapping =
      layout_.target_layers[static_cast<std::size_t>(layer_id)];
  if (mapping.compression_ratio == 4) {
    return c4_buffers_.at(
        static_cast<std::size_t>(mapping.compressed_layer_index));
  }
  if (mapping.compression_ratio == 128) {
    return c128_buffers_.at(
        static_cast<std::size_t>(mapping.compressed_layer_index));
  }
  throw std::logic_error("FULL DeepSeek layer has no compressed cache");
}

at::Tensor& DeepseekV4KvPool::indexer_buffer(std::int64_t layer_id) {
  return const_cast<at::Tensor&>(
      static_cast<const DeepseekV4KvPool*>(this)->indexer_buffer(layer_id));
}

const at::Tensor& DeepseekV4KvPool::indexer_buffer(
    std::int64_t layer_id) const {
  if (layer_id < 0 ||
      layer_id >= static_cast<std::int64_t>(layout_.target_layers.size())) {
    throw std::out_of_range("DeepSeek indexer layer is out of range");
  }
  layer_transfer_.wait(static_cast<std::size_t>(layer_id));
  const DeepseekV4LayerCacheLayout& mapping =
      layout_.target_layers[static_cast<std::size_t>(layer_id)];
  if (mapping.compression_ratio != 4) {
    throw std::logic_error("only DeepSeek C4 layers own indexer cache");
  }
  return indexer_buffers_.at(
      static_cast<std::size_t>(mapping.compressed_layer_index));
}

at::Tensor& DeepseekV4KvPool::attention_state_buffer(
    std::int64_t layer_id) {
  return const_cast<at::Tensor&>(
      static_cast<const DeepseekV4KvPool*>(this)
          ->attention_state_buffer(layer_id));
}

const at::Tensor& DeepseekV4KvPool::attention_state_buffer(
    std::int64_t layer_id) const {
  if (layer_id < 0 ||
      layer_id >= static_cast<std::int64_t>(attention_state_buffers_.size()) ||
      !attention_state_buffers_[static_cast<std::size_t>(layer_id)].defined()) {
    throw std::logic_error(
        "FULL DeepSeek layer has no compression state");
  }
  layer_transfer_.wait(static_cast<std::size_t>(layer_id));
  return attention_state_buffers_[static_cast<std::size_t>(layer_id)];
}

at::Tensor& DeepseekV4KvPool::indexer_state_buffer(
    std::int64_t layer_id) {
  return const_cast<at::Tensor&>(
      static_cast<const DeepseekV4KvPool*>(this)
          ->indexer_state_buffer(layer_id));
}

const at::Tensor& DeepseekV4KvPool::indexer_state_buffer(
    std::int64_t layer_id) const {
  if (layer_id < 0 ||
      layer_id >= static_cast<std::int64_t>(indexer_state_buffers_.size()) ||
      !indexer_state_buffers_[static_cast<std::size_t>(layer_id)].defined()) {
    throw std::logic_error(
        "only DeepSeek C4 layers own indexer compression state");
  }
  layer_transfer_.wait(static_cast<std::size_t>(layer_id));
  return indexer_state_buffers_[static_cast<std::size_t>(layer_id)];
}

void DeepseekV4KvPool::clear_compressed_page(std::int32_t page_id) {
  if (page_id <= 0) {
    throw std::out_of_range("DeepSeek compressed page must be positive");
  }
  const auto clear = [page_id](std::vector<at::Tensor>& buffers) {
    for (at::Tensor& buffer : buffers) {
      if (page_id >= buffer.size(0)) {
        throw std::out_of_range("DeepSeek compressed page is out of range");
      }
      buffer.select(0, page_id).zero_();
    }
  };
  clear(c4_buffers_);
  clear(c128_buffers_);
  clear(indexer_buffers_);
}

void DeepseekV4KvPool::copy_compressed_page(
    std::int32_t source_page, std::int32_t target_page) {
  if (source_page <= 0 || target_page <= 0) {
    throw std::out_of_range("DeepSeek compressed pages must be positive");
  }
  const auto copy = [source_page, target_page](
                        std::vector<at::Tensor>& buffers) {
    for (at::Tensor& buffer : buffers) {
      if (source_page >= buffer.size(0) || target_page >= buffer.size(0)) {
        throw std::out_of_range("DeepSeek compressed page is out of range");
      }
      buffer.select(0, target_page).copy_(buffer.select(0, source_page));
    }
  };
  copy(c4_buffers_);
  copy(c128_buffers_);
  copy(indexer_buffers_);
}

std::uint64_t DeepseekV4KvPool::allocated_bytes() const noexcept {
  std::uint64_t result = 0;
  const auto accumulate = [&](const std::vector<at::Tensor>& tensors) {
    for (const auto& tensor : tensors) {
      if (tensor.defined())
        result += static_cast<std::uint64_t>(tensor.nbytes());
    }
  };
  accumulate(swa_buffers_);
  accumulate(*dspark_storage_);
  accumulate(c4_buffers_);
  accumulate(c128_buffers_);
  accumulate(indexer_buffers_);
  accumulate(attention_state_buffers_);
  accumulate(indexer_state_buffers_);
  return result;
}

std::vector<DevicePoolInfo> DeepseekV4KvPool::get_device_pool_infos() const {
  std::vector<std::int64_t> swa_layers, c4_layers, c128_layers;
  for (std::size_t layer = 0; layer < layout_.target_layers.size(); ++layer) {
    swa_layers.push_back(layer);
    const auto ratio = layout_.target_layers[layer].compression_ratio;
    if (ratio == 4) c4_layers.push_back(layer);
    if (ratio == 128) c128_layers.push_back(layer);
  }
  std::vector<DevicePoolInfo> result;
  const auto paged = [&](const char* name, const char* anchor,
                         const std::vector<std::int64_t>& layers,
                         const std::vector<at::Tensor>& buffers,
                         std::int64_t slots, const char* format, std::int64_t ratio) {
    if (buffers.size() != layers.size())
      throw std::logic_error("Compressed cache owner and buffer counts differ");
    result.push_back({name, anchor, layers,
                     PagedBufferInfo::from_buffers(buffers, slots, format, ratio)});
  };
  paged("swa", "swa", swa_layers, swa_buffers_, layout_.swa_page_size, "v4", 0);
  if (!c4_layers.empty()) {
    paged("deepseek_v4_c4", "kv", c4_layers, c4_buffers_, layout_.c4_page_size, "v4", 4);
    paged("deepseek_v4_c4_indexer", "kv", c4_layers, indexer_buffers_,
          layout_.index_page_tokens(), "index_fused", 4);
    const auto checkpoint = [&](const char* name, const std::vector<at::Tensor>& buffers) {
      CheckpointBufferInfo info;
      for (const auto layer : c4_layers) {
        const auto& state = buffers.at(layer);
        if (!state.is_contiguous())
          throw std::logic_error("Compressor checkpoint state must be contiguous");
        const auto ring = layout_.c4_state_ring_size;
        const auto page_bytes = ring * static_cast<std::int64_t>(state[0].nbytes());
        const auto usable = state.size(0) / ring * ring;
        auto pages = state.view(at::kByte).reshape({state.size(0), -1})
                         .narrow(0, 0, usable).reshape({-1, page_bytes});
        info.states.push_back({std::move(pages), ring, state.scalar_type()});
      }
      result.push_back({name, "swa", c4_layers, std::move(info)});
    };
    checkpoint("deepseek_v4_c4_state", attention_state_buffers_);
    checkpoint("deepseek_v4_c4_indexer_state", indexer_state_buffers_);
  }
  if (!c128_layers.empty())
    paged("deepseek_v4_c128", "kv", c128_layers, c128_buffers_, layout_.c128_page_size, "v4", 128);
  return result;
}

}  // namespace qvac_grid
