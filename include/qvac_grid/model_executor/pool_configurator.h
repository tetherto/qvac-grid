#pragma once

#include <cstdint>
#include <optional>
#include <vector>

namespace qvac_grid {

// Pool sizing, CUDA-free. The fields are the values the sizing reads from the
// model config, the KVCacheConfigurator and the resolved server-argument bags.

// The bag values compute_swa_request_cap reads. alloc_len_per_decode is the KV
// slots a request takes per verify step of the speculative worker.
struct SwaRequestCapInputs {
  std::int64_t page_size = 0, window = 0, attn_dp_size = 1;
  std::int64_t max_running_requests = 0;
  std::optional<std::int64_t> chunked_prefill_size;
  bool disable_overlap_schedule = false;
  std::int64_t swa_eviction_interval = 128;
  bool speculative = false;
  std::int64_t speculative_num_steps = 0, speculative_eagle_topk = 0;
  std::int64_t speculative_num_draft_tokens = 0, alloc_len_per_decode = 1;
  bool disaggregation_decode = false;
  std::int64_t disaggregation_decode_extra_slots = 0;
};
// Worst-case SWA slots the scheduler holds live at max_running_requests.
[[nodiscard]] std::int64_t compute_swa_request_cap(const SwaRequestCapInputs& inputs);

// deepseek_v4_memory_pool.get_compress_state_ring_size; zero draft tokens
// means no speculative decoding.
[[nodiscard]] std::int64_t get_compress_state_ring_size(
    std::int64_t compress_ratio, std::int64_t num_draft_tokens);

// Bytes per token of a low-ratio (compress ratio 1 or 2) index K pool: FP8 keys
// and one fp32 scale per token, the row that DeepGEMM fp8_paged_mqa_logits, the
// index-K store and the prefill gather read.
[[nodiscard]] constexpr std::int64_t low_ratio_index_bytes_per_token(
    std::int64_t index_head_dim) {
  return index_head_dim + static_cast<std::int64_t>(sizeof(float));
}

// Bytes per token of a low-ratio index K pool with FP4 keys: index_head_dim / 2
// bytes of payload and one UE8M0 scale byte per 32 values.
[[nodiscard]] constexpr std::int64_t low_ratio_fp4_index_bytes_per_token(
    std::int64_t index_head_dim) {
  return index_head_dim / 2 + index_head_dim / 32;
}

// MemoryPoolConfig fields DSV4PoolConfigurator fills.
struct MemoryPoolConfig {
  std::int64_t max_total_num_tokens = 0;  // full_max_total_num_tokens
  std::int64_t swa_max_total_num_tokens = 0;
  std::int64_t c4_max_total_num_tokens = 0, c128_max_total_num_tokens = 0;
  std::int64_t c4_state_pool_size = 0, c128_state_pool_size = 0;
  // Set by finalize_with_max_running_requests.
  std::int64_t max_running_requests = 0;
};

// Paged (non-unified, non-encoder-replay, non-HiSparse) DSV4 sizing: the
// per-token coefficient is bytes_per_full_token, inflated by (T+1)/T for a
// draft worker; the bias is the request-scoped pools.
class DSV4PoolConfigurator {
 public:
  static constexpr double kDefaultSwaFullTokensRatio = 0.1;
  struct Options {
    // The checkpoint's compress_ratios and kv_source_layer_ids
    // (ratio-1/2 owners). Ratios 4 and 128 own storage on every such layer.
    std::vector<std::int64_t> compress_ratios;
    std::vector<std::int64_t> kv_source_layer_ids;
    // ModelRunner layer_info's half-open target/stage range. Checkpoints
    // may also describe draft/hash layers outside that range.
    std::int64_t start_layer = 0;
    std::optional<std::int64_t> end_layer;
    std::int64_t qk_nope_head_dim = 0, qk_rope_head_dim = 0, index_head_dim = 0;
    std::int64_t sliding_window = 0, context_length = 0;
    // Paged FlashMLA V4 layout (KVLayout.V4): page_align and the V4.1 indexer page.
    std::int64_t page_size = 256, kv_page_alignment = 576, index_page_size = 64;
    // Low-ratio index K stored as FP4 (packages with the FP4 indexer).
    bool fp4_index = false;
    // Scheduler bags. max_running_requests is the requested (pre-attn-DP) value.
    std::optional<std::int64_t> max_running_requests;
    std::int64_t attn_dp_size = 1;
    std::optional<std::int64_t> chunked_prefill_size;
    std::optional<std::int64_t> swa_prefix_tails;
    // The resolved --swa-full-tokens-ratio when explicitly set (by the operator
    // or a model override); unset selects cap mode or the 0.1 default.
    std::optional<double> swa_full_tokens_ratio;
    bool disable_radix_cache = false, disable_overlap_schedule = false;
    std::int64_t swa_eviction_interval = 128;
    bool speculative = false;
    std::int64_t speculative_num_steps = 0, speculative_eagle_topk = 0;
    std::int64_t speculative_num_draft_tokens = 0, alloc_len_per_decode = 1;
    bool disaggregation_decode = false;
    std::int64_t disaggregation_decode_extra_slots = 0;
  };

  explicit DSV4PoolConfigurator(Options options);
  [[nodiscard]] const std::vector<std::int64_t>& stage_compress_ratios() const {
    return options_.compress_ratios;
  }
  [[nodiscard]] const std::vector<std::int64_t>& stage_kv_source_layer_ids() const {
    return options_.kv_source_layer_ids;
  }
  [[nodiscard]] MemoryPoolConfig calculate_pool_sizes(std::int64_t available_bytes) const;
  // A token count no larger than what calculate_pool_sizes derived.
  [[nodiscard]] MemoryPoolConfig calculate_pool_sizes_from_max_tokens(
      std::int64_t max_total_num_tokens) const;
  [[nodiscard]] MemoryPoolConfig finalize_with_max_running_requests(
      MemoryPoolConfig config) const;
  // KVCacheConfigurator.resolve_max_num_reqs (no mamba state cap): per-worker
  // requests the finalized token capacity serves.
  [[nodiscard]] std::int64_t resolve_max_num_reqs(std::int64_t token_capacity) const;

  [[nodiscard]] std::int64_t num_layers(std::int64_t ratio) const;
  [[nodiscard]] std::int64_t ring_size(std::int64_t ratio) const;
  [[nodiscard]] double bytes_per_full_token() const { return bytes_per_full_token_; }
  [[nodiscard]] double bytes_per_swa_token() const { return bytes_per_swa_token_; }
  [[nodiscard]] std::optional<std::int64_t> swa_cap_tokens() const { return swa_cap_tokens_; }
  [[nodiscard]] std::int64_t swa_prefix_tails() const { return swa_prefix_tails_; }
  [[nodiscard]] double swa_fixed_bytes() const;
  [[nodiscard]] double low_ratio_kv_padding_bytes(std::int64_t full_tokens) const;
  [[nodiscard]] std::int64_t resolve_max_running_requests_per_worker(
      std::int64_t available_bytes) const;
  [[nodiscard]] std::int64_t num_req_slots(std::int64_t max_running_requests) const;
  [[nodiscard]] std::int64_t c2_state_rows(std::int64_t max_running_requests) const;
  [[nodiscard]] std::int64_t c2_state_fixed_bytes(std::int64_t max_running_requests) const;
  [[nodiscard]] std::int64_t c128_state_fixed_bytes(std::int64_t max_running_requests) const;

 private:
  [[nodiscard]] double paged_kv_bytes_per_token(std::int64_t ratio) const;
  [[nodiscard]] double compressed_bytes_per_full_token(std::int64_t ratio) const;
  [[nodiscard]] MemoryPoolConfig compute_sizes(std::int64_t full_tokens) const;

  Options options_;
  std::int64_t owners_[5]{};  // ratios 1, 2, 4, 128 at indexes 1, 2, 3, 4
  std::optional<std::int64_t> requested_per_worker_, swa_cap_tokens_;
  std::int64_t swa_prefix_tails_ = 0, kv_bytes_ = 0;
  std::int64_t indexer_bytes_per_token_ = 0, low_ratio_index_bytes_ = 0;
  double swa_ratio_ = kDefaultSwaFullTokensRatio;
  double bytes_per_swa_token_ = 0, bytes_per_full_token_ = 0;
};

}  // namespace qvac_grid
