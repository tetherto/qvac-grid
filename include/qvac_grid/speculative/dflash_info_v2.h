#pragma once

#include <ATen/ATen.h>
#include <optional>
#include <span>
#include "qvac_grid/mem_cache/allocation_sizing.h"
#include "qvac_grid/speculative/spec_info.h"
#include "qvac_grid/speculative/decode_preparation.h"

namespace c10::cuda { class CUDAStream; }
namespace qvac_grid {
class HybridPrefixCache;
struct HybridCacheRequest;
struct ScheduleBatch;

struct DFlashDraftInputV2 : SpecInput {
  at::Tensor topk_p, topk_index, bonus_tokens, new_seq_lens, hidden_states;
  std::int64_t max_top_k = 1;
  std::optional<std::int64_t> uniform_top_k_value;
  at::Tensor nxt_kv_lens_cpu;
  std::optional<std::int64_t> nxt_kv_lens_sum;
  at::Tensor future_indices;
  SpecInputRelayView overlap_relay() override { return {future_indices, bonus_tokens}; }
  std::optional<std::int64_t> verify_token_budget;
  std::int64_t num_tokens_per_req = 1, num_tokens_for_logprob_per_req = 1;

  static DFlashDraftInputV2 create_idle_input(at::Device);
  SpecDecodePreparedLengths prepare_for_decode(ScheduleBatch&, const SpecDecodePreparation&) override;
  void ensure_prepare_length_buffers(std::int64_t bs, at::Device);
  // The staging slice of prepare_for_decode: cur/nxt are the allocator's
  // already-planned bounds, distinct from committed lengths. The caller
  // orders uploads/allocation with its plan stream and increments requests'
  // decode counters after allocation; this method performs neither action.
  // Returned tensors alias reusable storage until growth or the next prepare.
  SpecDecodePreparedLengths prepare_length_metadata(
      std::span<const std::int64_t> committed,
      std::span<const std::int64_t> cur,
      std::span<const std::int64_t> nxt,
      std::span<const std::int64_t> top_ks, at::Device);
  // The reservation/staging boundary of prepare_for_decode. Invoke after SWA
  // eviction, on the scheduler's ordered plan stream; hand the result to the
  // existing allocator before publishing host bounds/counters.
  SpecDecodePreparedLengths prepare_allocation_lengths(
      std::span<const std::int64_t> allocated,
      std::span<const std::int64_t> committed,
      std::span<const std::int64_t> top_ks, std::int64_t block_size,
      std::int64_t page_size, std::int64_t row_capacity,
      std::int64_t configured_headroom_pages, bool hisparse,
      const std::function<bool(std::int64_t)>& tokens_fit, at::Device);
  void filter_batch(const at::Tensor& new_indices,
      std::optional<std::span<const std::int64_t>> new_indices_cpu = std::nullopt);
  void filter_batch(std::span<const std::int64_t>) override;
  void merge_batch(const SpecInput&) override;
  void merge_batch(const DFlashDraftInputV2&);

  // Scratch for prepare_for_decode; CPU buffers grow together, device buffers
  // separately.
  at::Tensor prepare_batch_seq_lens_cpu_buf, prepare_cur_kv_lens_cpu_buf;
  at::Tensor prepare_nxt_kv_lens_cpu_buf, prepare_cur_kv_lens_gpu_buf;
  at::Tensor prepare_nxt_kv_lens_gpu_buf;
};

// Returned metadata aliases int64 inputs; proposal/hidden tensors are owned
// empty placeholders.
DFlashDraftInputV2 make_draft_input_v2(const at::Tensor& bonus_tokens,
    const at::Tensor& new_seq_lens);

}  // namespace qvac_grid
