#pragma once

#include <ATen/ATen.h>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace qvac_grid {

// Device pool descriptors are owning tensor views, not pool allocators or
// transfer bindings. Physical slots and model IDs are distinct.
using DevicePoolLayerIds = std::optional<std::span<const std::int64_t>>;

enum class IndexKeyLayout {
  PAGED_FP8_KEYS_WITH_SCALES,
  PAGED_FP4_KEYS_WITH_SCALES,
  KEY_ROWS,
};

struct IndexKeyBufferInfo {
  std::int64_t page_size = 0;
  std::vector<at::Tensor> buffers;
  std::int64_t compress_ratio = 1;
  IndexKeyLayout key_layout = IndexKeyLayout::PAGED_FP8_KEYS_WITH_SCALES;
  std::optional<std::int64_t> kernel_page_size;

  std::int64_t page_bytes() const;
  std::int64_t kernel_page_bytes() const;
  void validate(DevicePoolLayerIds layer_ids = {}) const;
  std::vector<at::Tensor> page_views() const;
};

struct MLASplitBuffers {
  at::Tensor k, v, index_k, index_scales;
  std::vector<std::int64_t> index_layer_indices;
  std::int64_t k_width = 0, v_width = 0, index_width = 0;
};

struct MLABufferInfo {
  std::variant<std::vector<at::Tensor>, MLASplitBuffers> buffers;
  at::Tensor data_ptrs;  // absent when the device pool has no pointer allocation
  std::vector<std::int64_t> layer_indices;
  std::int64_t device_layer_num = 0;
  std::int64_t page_size = 0, kv_lora_rank = 0, qk_rope_head_dim = 0, kv_cache_dim = 0;
  at::ScalarType dtype = at::kBFloat16;
  at::Device device = at::kCPU;
  bool packed_fp8 = false;
  std::optional<std::vector<at::Tensor>> scales;
  std::function<MLASplitBuffers()> native_buffers;
  void validate(DevicePoolLayerIds layer_ids = {}) const;
};

// Compressed paged/state descriptors, with model-neutral names. page_slots
// counts physical compressed slots, not logical tree tokens. Layout is format
// data; the transfer consumer validates support. compress_ratio carries the
// compression ratio explicitly (0: uncompressed SWA) rather than deriving it
// from the region name; shared assembly must not key policy on model names.
struct PagedBufferInfo {
  std::vector<at::Tensor> buffers;
  std::int64_t page_bytes = 0, page_slots = 0;
  std::string layout;
  std::int64_t compress_ratio = 0;

  static PagedBufferInfo from_buffers(std::vector<at::Tensor> buffers,
                                     std::int64_t page_slots, std::string layout,
                                     std::int64_t compress_ratio = 0);
};

struct StateBufferInfo {
  at::Tensor pages;
  std::int64_t ring_size = 0;
  at::ScalarType dtype = at::kFloat;
};

struct CheckpointBufferInfo {
  std::vector<StateBufferInfo> states;
};

// Typed variants grow with the corresponding providers. Index payloads use
// the anchor pool's indices; they do not receive an independent allocator.
struct DevicePoolInfo {
  std::string pool_name, indices_from_pool;
  std::vector<std::int64_t> layer_ids;
  std::variant<MLABufferInfo, IndexKeyBufferInfo, PagedBufferInfo,
               CheckpointBufferInfo> buffer_info;
  void validate() const;
};

}  // namespace qvac_grid
