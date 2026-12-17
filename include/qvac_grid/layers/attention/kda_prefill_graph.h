#pragma once
#include "qvac_grid/layers/attention/kda_kernel_dispatcher.h"
#include <algorithm>

namespace qvac_grid {
// Upper bound on the static sequence tables used by KDA prefill graphs.
inline constexpr std::int64_t kda_prefill_graph_max_seqs = 128;

inline constexpr std::int64_t kda_prefill_graph_request_limit(std::int64_t request_pool_size) {
  return std::min(request_pool_size, kda_prefill_graph_max_seqs);
}

// Stable per-token-bucket tables, refreshed outside capture. No request, pool
// or model ownership belongs here.
class KDAPrefillGraphMetadata final {
 public:
  KDAPrefillGraphMetadata(std::int64_t tokens, bool track, const at::Device&,
      std::int64_t max_seqs_cap = kda_prefill_graph_max_seqs, bool flashinfer = false);
  void fill(const std::vector<std::int64_t>& lengths,
      const std::vector<std::int64_t>& prefixes, const at::Tensor& slots,
      const std::vector<std::int64_t>& track_lengths = {},
      const std::vector<std::int64_t>& track_slots = {}, std::int64_t conv_len = 0,
      std::int64_t cache_chunk_size = 64);
  at::Tensor forward(const PackageKernels&, const AutotuneTable&,
      const at::Tensor& input, const at::Tensor& weight,
      const at::Tensor& conv_pool, const at::Tensor& state,
      const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_log,
      const at::Tensor& dt_bias, std::optional<double> lower_bound,
      const FlashInferKDAPrefill* prefill = nullptr) const;
  GatedDeltaBatch batch;
  const std::int64_t num_tokens, max_seqs, max_chunks, max_conv_blocks;
  const bool track;
  at::Tensor packed, conv_block_table, track_chunk_idx, track_mode,
      track_conv_start, num_logical_tokens, track_dst, token_index;
  at::Tensor flashinfer_cu_seqlens, flashinfer_cache_indices,
      checkpoint_cu_starts, checkpoint_indices, checkpoint_rows;
  // Optional BF16 buffer of at least 3 * num_tokens * heads * head_dim elements
  // for the convolution's output, shared by layers and buckets that never run
  // at once. Held outside the graph's pool, which it would fragment.
  at::Tensor planes;
 private:
  std::vector<std::int32_t> host_;
};
}  // namespace qvac_grid
