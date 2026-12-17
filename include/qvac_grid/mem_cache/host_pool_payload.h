#pragma once

#include "qvac_grid/mem_cache/host_pool.h"
#include "qvac_grid/mem_cache/device_pool_info.h"
#include <ATen/ATen.h>

namespace qvac_grid {

// Host pool allocation boundary. The returned CPU tensor owns the allocation
// and its registration. Empty state tensors bypass the allocator.
using HostTensorAllocator = std::function<at::Tensor(
    at::IntArrayRef, at::ScalarType, std::optional<std::int64_t>)>;

struct HostPageBufferMeta {
  std::vector<std::uintptr_t> pointers;
  std::vector<std::int64_t> lengths;
};

// HostKVCache abstract page IO for payload pools. The torch-free index ledger
// cannot declare tensor methods; this base adds them and bridges them to the
// raw-byte overrides storage backends call.
class HostPayloadPool : public HostKVCache {
 public:
  using HostKVCache::HostKVCache;
  virtual at::Tensor get_data_page(std::int64_t index, bool flat = true) const = 0;
  virtual at::Tensor get_dummy_flat_data_page() const = 0;
  virtual void set_from_flat_data_page(std::int64_t index, const at::Tensor& data) = 0;
  std::int64_t flat_data_page_bytes() const override;
  void get_data_page(std::int64_t index, std::span<std::byte> page) const override;
  void set_from_flat_data_page(std::int64_t index, std::span<const std::byte> page) override;
  DummyFlatDataPage get_dummy_flat_data_page_bytes() const override;
  // Whether the payload is pinned: the assembler sets it when its allocator
  // registers the payload with CUDA.
  void set_pin_memory(bool pin_memory) { pin_memory_ = pin_memory; }
  bool pin_memory() const { return pin_memory_; }

 protected:
  // Options for the zeroed dummy page: CPU, pinned when the pool is.
  at::TensorOptions dummy_page_options(at::ScalarType dtype) const {
    return at::TensorOptions().dtype(dtype).device(at::kCPU).pinned_memory(pin_memory_);
  }

 private:
  bool pin_memory_ = false;
  void cache_flat_page() const;
  mutable std::once_flag flat_page_once_;
  mutable std::int64_t flat_page_numel_ = 0;
  mutable at::ScalarType flat_page_dtype_ = at::kByte;
};

// Extra state has a checkpoint axis but no layer axis; speculative
// intermediates are deliberately absent.
struct MambaStateBufferInfo {
  at::Tensor temporal;
  std::vector<at::Tensor> conv;
  std::vector<at::Tensor> extra_checkpoint_buffers;
  void validate() const;
};

// Typed Mamba host payload pool. Capacity is already sized by the assembler;
// this does not implement GPU DMA or sizing.
class MambaPoolHost final : public HostPayloadPool {
 public:
  MambaPoolHost(std::int64_t size, MambaStateBufferInfo buffer_info,
                std::string layout, HostTensorAllocator allocate,
                std::vector<MambaStateBufferInfo> drafts = {});
  std::int64_t get_size_per_token() const { return size_per_token_; }
  std::int64_t get_ksize_per_token() const { return size_per_token_; }
  std::vector<std::int64_t> get_mapping_lengths() const;
  std::vector<at::Tensor> get_hybrid_pool_buffer() const;
  const std::vector<MambaStateBufferInfo>& buffer_infos() const { return buffer_infos_; }
  const std::string& layout() const { return layout_; }
  using HostPayloadPool::get_data_page;
  using HostPayloadPool::set_from_flat_data_page;
  at::Tensor get_data_page(std::int64_t index, bool flat = true) const override;
  at::Tensor get_dummy_flat_data_page() const override;
  void set_from_flat_data_page(std::int64_t index, const at::Tensor& data) override;
  HostPageBufferMeta get_page_buffer_meta(std::span<const std::int64_t> indices) const;
  bool is_stride_page_aligned(std::int64_t page_size_bytes = 4096) const;

 private:
  std::vector<at::Tensor> page_tensors(std::int64_t index) const;
  std::vector<MambaStateBufferInfo> buffer_infos_;
  std::string layout_;
  at::Tensor temporal_buffer_;
  std::vector<at::Tensor> conv_buffers_, slot_state_buffers_;
  std::int64_t size_per_token_ = 0;
};

// Symmetric MHA payload layout. Geometry includes packed draft layers after the
// target layers, as the assembler lays them out.
struct MHAHostGeometry {
  std::int64_t layers, heads, head_dim;
  at::ScalarType dtype;
  std::int64_t head_groups = 1;
};

// Construction geometry, shared by sizing/preflight and payload allocation.
std::int64_t mha_host_bytes_per_token(const MHAHostGeometry& geometry);
std::vector<std::int64_t> mamba_host_mapping_lengths(
    std::int64_t capacity, const MambaStateBufferInfo& info,
    const std::vector<MambaStateBufferInfo>& drafts = {});

class MHATokenToKVPoolHost final : public HostPayloadPool {
 public:
  MHATokenToKVPoolHost(std::int64_t size, std::int64_t page_size,
                      MHAHostGeometry geometry, std::string layout,
                      HostTensorAllocator allocate);
  std::int64_t get_size_per_token() const;
  std::int64_t get_ksize_per_token() const { return get_size_per_token() / 2; }
  const at::Tensor& kv_buffer() const { return kv_buffer_; }
  const MHAHostGeometry& geometry() const { return geometry_; }
  const std::string& layout() const { return layout_; }
  std::vector<at::Tensor> get_hybrid_pool_buffer() const;
  using HostPayloadPool::get_data_page;
  using HostPayloadPool::set_from_flat_data_page;
  at::Tensor get_data_page(std::int64_t index, bool flat = true) const override;
  at::Tensor get_dummy_flat_data_page() const override;
  void set_from_flat_data_page(std::int64_t index, const at::Tensor& data) override;
  HostPageBufferMeta get_page_buffer_meta(std::span<const std::int64_t> indices) const;
  HostPageBufferMeta get_split_heads_page_buffer_meta(
      std::span<const std::int64_t> indices, std::int64_t split_factor) const;
  bool is_stride_page_aligned(std::int64_t page_size_bytes = 4096) const;

 private:
  MHAHostGeometry geometry_;
  std::string layout_;
  at::Tensor kv_buffer_;
};

// Finished CUDA MLA geometry, including packed draft layers. Separate FP4
// scales and NPU split payloads require their own assembler/transfer contract.
struct MLAHostGeometry {
  std::int64_t layers, kv_cache_dim;
  at::ScalarType dtype;
};
std::int64_t mla_host_bytes_per_token(const MLAHostGeometry& geometry);

class MLATokenToKVPoolHost final : public HostPayloadPool {
 public:
  MLATokenToKVPoolHost(std::int64_t size, std::int64_t page_size,
                      MLAHostGeometry geometry, std::string layout,
                      HostTensorAllocator allocate, std::int64_t dcp_size = 1);
  std::int64_t get_size_per_token() const;
  std::int64_t get_ksize_per_token() const { return get_size_per_token(); }
  const MLAHostGeometry& geometry() const { return geometry_; }
  const std::string& layout() const { return layout_; }
  const at::Tensor& kv_buffer() const { return kv_buffer_; }
  std::vector<at::Tensor> get_hybrid_pool_buffer() const { return {kv_buffer_}; }
  std::vector<std::int64_t> get_mapping_lengths() const;
  using HostPayloadPool::get_data_page;
  using HostPayloadPool::set_from_flat_data_page;
  at::Tensor get_data_page(std::int64_t index, bool flat = true) const override;
  at::Tensor get_dummy_flat_data_page() const override;
  void set_from_flat_data_page(std::int64_t index, const at::Tensor& data) override;
  HostPageBufferMeta get_page_buffer_meta(std::span<const std::int64_t> indices) const;
  bool is_stride_page_aligned(std::int64_t page_size_bytes = 4096) const;

 private:
  std::int64_t storage_page_index(std::int64_t index) const;
  MLAHostGeometry geometry_;
  std::string layout_;
  std::int64_t size_, page_size_;
  at::Tensor kv_buffer_;
};

// Keys and scales are stored as one uint8 page payload.
struct IndexHostGeometry {
  std::int64_t layers, page_stride_bytes;
};
IndexHostGeometry index_host_geometry(const IndexKeyBufferInfo& info,
                                     std::int64_t transfer_page_size);
std::vector<std::int64_t> index_host_mapping_lengths(
    std::int64_t size, std::int64_t page_size, const IndexHostGeometry& geometry);

class DSAIndexerPoolHost final : public HostPayloadPool {
 public:
  DSAIndexerPoolHost(std::int64_t size, std::int64_t page_size,
                     IndexHostGeometry geometry, std::string layout,
                     HostTensorAllocator allocate, std::int64_t dcp_size = 1);
  std::int64_t get_size_per_token() const;
  std::int64_t get_ksize_per_token() const { return get_size_per_token(); }
  const IndexHostGeometry& geometry() const { return geometry_; }
  const std::string& layout() const { return layout_; }
  const at::Tensor& index_k_with_scale_buffer() const { return index_buffer_; }
  std::vector<at::Tensor> get_hybrid_pool_buffer() const { return {index_buffer_}; }
  std::vector<std::int64_t> get_mapping_lengths() const;
  using HostPayloadPool::get_data_page;
  using HostPayloadPool::set_from_flat_data_page;
  at::Tensor get_data_page(std::int64_t index, bool flat = true) const override;
  at::Tensor get_dummy_flat_data_page() const override;
  void set_from_flat_data_page(std::int64_t index, const at::Tensor& data) override;
  HostPageBufferMeta get_page_buffer_meta(std::span<const std::int64_t> indices) const;
  bool is_stride_page_aligned(std::int64_t page_size_bytes = 4096) const;

 private:
  std::int64_t storage_page_number(std::int64_t index) const;
  IndexHostGeometry geometry_;
  std::string layout_;
  std::int64_t size_, page_size_;
  at::Tensor index_buffer_;
};

// Paged KV/index payload. The assembler derives these physical byte rows from
// PagedBufferInfo; indices remain logical tokens.
struct PagedHostGeometry {
  std::int64_t layers, item_bytes;
};
std::vector<std::int64_t> paged_host_mapping_lengths(
    std::int64_t num_host_pages, const PagedHostGeometry& geometry,
    const std::string& layout);

class PagedHostPool : public HostPayloadPool {
 public:
  PagedHostPool(std::int64_t num_host_pages, std::int64_t slot_page_size,
                PagedHostGeometry geometry, std::string layout,
                HostTensorAllocator allocate);
  std::int64_t get_size_per_token() const { return geometry_.item_bytes; }
  std::int64_t get_ksize_per_token() const { return geometry_.item_bytes; }
  const PagedHostGeometry& geometry() const { return geometry_; }
  const std::string& layout() const { return layout_; }
  std::vector<at::Tensor> get_hybrid_pool_buffer() const { return buffers_; }
  std::vector<std::int64_t> get_mapping_lengths() const;
  using HostPayloadPool::get_data_page;
  using HostPayloadPool::set_from_flat_data_page;
  at::Tensor get_data_page(std::int64_t index, bool flat = true) const override;
  at::Tensor get_dummy_flat_data_page() const override;
  void set_from_flat_data_page(std::int64_t index, const at::Tensor& data) override;
  HostPageBufferMeta get_page_buffer_meta(std::span<const std::int64_t> indices) const;
  bool is_stride_page_aligned(std::int64_t page_size_bytes = 4096) const;

 protected:
  PagedHostPool(std::int64_t num_host_pages, std::int64_t slot_page_size,
                PagedHostGeometry geometry, std::string layout,
                HostTensorAllocator allocate, IndexOwnership ownership);

 private:
  std::int64_t page_index(std::int64_t index) const;
  PagedHostGeometry geometry_;
  std::string layout_;
  std::vector<at::Tensor> buffers_;
};

// State checkpoint payloads. SWA owns all indices; identical byte-page storage
// is shared with PagedHostPool, without a ledger.
class StateHostPool final : public PagedHostPool {
 public:
  StateHostPool(std::int64_t num_host_pages, std::int64_t swa_page_size,
                std::vector<StateBufferInfo> state_infos, std::string layout,
                HostTensorAllocator allocate);
  const std::vector<StateBufferInfo>& state_infos() const { return state_infos_; }
  std::int64_t ring_size() const { return ring_size_; }
  HostIndices alloc(std::int64_t need_size) override;
  std::int64_t free(HostIndices indices) override;
  std::int64_t available_size() const override;
  void clear() override {}

 private:
  std::vector<StateBufferInfo> state_infos_;
  std::int64_t ring_size_;
};

}  // namespace qvac_grid
