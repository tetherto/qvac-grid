#pragma once
#include "qvac_grid/layers/attention/dsa_kpool_plan.h"
#include "qvac_grid/managers/cache_controller.h"
#include "qvac_grid/mem_cache/device_pool_info.h"

#include <ATen/ATen.h>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace qvac_grid {
class PackageKernels;

// DSA KV and index-key cache storage. This describes storage, not a model:
// global layer ids map to compact full-attention pool slots.
// Request rows and logical page allocation stay with the shared
// RequestToTokenPool and token-to-KV pool allocator.
struct DsaKvPoolDescriptor {
  std::int64_t size = 0;  // usable logical tokens, excluding the padding page
  std::int64_t page_size = 0;
  std::int64_t kv_lora_rank = 0;
  std::int64_t qk_rope_head_dim = 0;
  std::int64_t index_head_dim = 0;
  std::int64_t index_kpool = 1;
  bool index_kpool_compress = false;
  std::int64_t tail_extra_slots = 0;
  std::int64_t max_running_requests = 0;
  at::ScalarType dtype = at::kBFloat16;
  std::vector<std::int64_t> layer_ids;
  std::vector<bool> skip_topk_layers;

  void validate() const;
  std::int64_t index_page_size() const;
  std::int64_t num_pages() const;
  std::int64_t kv_cache_dim() const;
  std::int64_t index_page_bytes() const;
  std::int64_t tail_width() const;
};

struct DsaPoolSnapshot {
  std::vector<at::Tensor> kv, index_k, tail_k, tail_score;
};

class DSATokenToKVPool final {
 public:
  explicit DSATokenToKVPool(DsaKvPoolDescriptor descriptor, at::Device device);
  DSATokenToKVPool(const DSATokenToKVPool&) = delete;
  DSATokenToKVPool& operator=(const DSATokenToKVPool&) = delete;
  DSATokenToKVPool(DSATokenToKVPool&&) = delete;
  DSATokenToKVPool& operator=(DSATokenToKVPool&&) = delete;
  const DsaKvPoolDescriptor& descriptor() const noexcept { return descriptor_; }
  // The captured MLA rows and KV-derived index pages. No transfer waits
  // or pointer-table allocations; returned views retain the existing storage.
  std::vector<DevicePoolInfo> get_device_pool_infos() const;
  void register_layer_transfer_counter(LayerDoneCounter* counter, std::vector<int> layers) {
    layer_transfer_.bind(counter, std::move(layers), descriptor_.layer_ids.size());
  }
  const LayerTransferBinding& layer_transfer_binding() const { return layer_transfer_; }
  // Transfer descriptors and write destinations must not wait on their own H2D.
  const at::Tensor& raw_key_buffer(std::int64_t layer_id) const;
  const at::Tensor& raw_index_k_with_scale_buffer(std::int64_t layer_id) const;
  const at::Tensor& get_key_buffer(std::int64_t layer_id) const;
  const at::Tensor& get_index_k_with_scale_buffer(std::int64_t layer_id) const;
  const at::Tensor& compress_tail_k(std::int64_t layer_id) const;
  const at::Tensor& compress_tail_score(std::int64_t layer_id) const;
  // Per-page views: keys occupy the first physical_page_size*head_dim bytes,
  // followed by FP32 scales. These are views into the same uint8 allocation.
  at::Tensor index_key_view(std::int64_t layer_id) const;
  at::Tensor index_scale_view(std::int64_t layer_id) const;
  // Bind the NoPE scatter and quantized index writer kernels through the
  // compile sidecar. Call every required specialization before CUDA graph
  // capture.
  void set_mla_kv_buffer(const PackageKernels&, std::int64_t layer_id,
      const at::Tensor& locations, const at::Tensor& latent_k, bool use_gdc,
      std::optional<double> fp8_scale = std::nullopt);
  // The RoPE-tail write ([tokens, kv_lora_rank] and [tokens,
  // qk_rope_head_dim], optionally with a singleton head axis). Rows are cast
  // to the pool dtype, then written by the SM90+ TMA writer, the TVM-FFI
  // module set_mla_kv_buffer_<nope_bytes>_<rope_bytes>_<use_pdl>; writes to
  // slot 0 (CUDA-graph padding) are skipped. A pool without RoPE takes the
  // NoPE writer above.
  void set_mla_kv_buffer(const PackageKernels&, std::int64_t layer_id,
      const at::Tensor& locations, const at::Tensor& k_nope,
      const at::Tensor& k_rope, bool use_gdc);
  void set_index_k_scale_buffer(const PackageKernels&, std::int64_t layer_id,
      const at::Tensor& index_locations, const at::Tensor& key,
      const at::Tensor& scale);
  // Keys/scores are the indexer's BF16 normalized projection and compression
  // gate projection; APE is FP32 [index_kpool, index_head_dim]. These launch
  // the fused softmax/Hadamard/FP8/cache and unfinished-tail kernels.
  void compress_index_extend(const PackageKernels&, std::int64_t layer_id,
      const at::Tensor& key, const at::Tensor& score, const at::Tensor& ape,
      const KPoolExtendPlan&, bool round_scale);
  void compress_index_decode(const PackageKernels&, std::int64_t layer_id,
      const at::Tensor& key, const at::Tensor& score, const at::Tensor& ape,
      const at::Tensor& block_tables, const at::Tensor& req_rows,
      const at::Tensor& positions, const at::Tensor& seq_lens,
      const at::Tensor& out_cache_loc, bool round_scale);
  void compress_index_speculative(const PackageKernels&, std::int64_t layer_id,
      const at::Tensor& key, const at::Tensor& score, const at::Tensor& ape,
      const KPoolWritePlan&, const at::Tensor& out_cache_loc, bool round_scale);
  void gather_index_prefix(const PackageKernels&, std::int64_t layer_id,
      const at::Tensor& page_indices, at::Tensor key_out, at::Tensor scale_out) const;
  void set_compress_tail_for_request(std::int64_t layer_id,
      const at::Tensor& req_pool_idx, const at::Tensor& key_tail,
      const at::Tensor& score_tail, std::int64_t n_remain,
      std::int64_t dst_logical_start);
  std::size_t memory_usage_bytes() const;

  // Retraction offloads latent rows, pooled keys/scales and request tails
  // together. Pages are allocator-owned logical page ids, not token ids.
  DsaPoolSnapshot get_cpu_copy(std::span<const std::int64_t> page_ids,
      std::optional<std::int64_t> request_row = std::nullopt) const;
  void load_cpu_copy(const DsaPoolSnapshot&, std::span<const std::int64_t> page_ids,
      std::optional<std::int64_t> request_row = std::nullopt);
  // Rejects token-granular relocation for pooled index keys (index_kpool > 1).
  void move_kv_cache(const at::Tensor& target, const at::Tensor& source);

 private:
  LayerTransferBinding layer_transfer_;
  std::size_t layer_slot(std::int64_t layer_id) const;
  at::Tensor page_indices(std::span<const std::int64_t>) const;
  void validate_request_row(std::int64_t) const;
  DsaKvPoolDescriptor descriptor_;
  at::Device device_;
  std::vector<at::Tensor> kv_, index_, tail_k_, tail_score_;
};

}  // namespace qvac_grid
