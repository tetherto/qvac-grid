#pragma once

// The requests a runtime accepts and the events and results it returns
// (TokenizedGenerateReqInput, BatchTokenIDOutput and the finished request's
// meta_info). Every model's runtime and every frontend use these types.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "qvac_grid/model_loader/generation_config.h"
#include "qvac_grid/multimodal/multimodal.h"

namespace qvac_grid {

using RequestId = std::string;

enum class GenerationFinishReasonKind {
  Stop,
  Length,
  Abort,
  Error,
};

struct GenerationFinishReason {
  GenerationFinishReasonKind kind = GenerationFinishReasonKind::Stop;
  std::optional<std::uint32_t> matched_token_id;
  std::string message;
  // FINISH_MATCHED_STR: the stop string the scheduler matched.
  std::optional<std::string> matched_str;
  // FINISH_ABORT.status_code: the HTTP status of an abort (400 for a
  // request the scheduler refused).
  std::optional<std::uint32_t> status_code;
  std::optional<std::string> err_type;
};

struct GenerationRequest {
  RequestId request_id;
  std::vector<std::uint32_t> prompt_token_ids;
  std::uint32_t max_new_tokens = 128;
  SamplingParameters sampling;
  std::optional<std::int64_t> priority;
  std::string routing_key;
  // The attention-DP shard to serve on.
  std::optional<std::int64_t> routed_dp_rank;
  bool cacheable = true;
  bool stream = false;
  // First prompt position whose input logprob is returned when
  // sampling.return_logprobs is set; -1 returns output logprobs only (the same
  // as starting at the prompt length).
  std::int64_t logprob_start_len = -1;
  std::optional<MultimodalProcessorOutput> mm_inputs;
};

struct GenerationEvent {
  RequestId request_id;
  std::vector<std::uint32_t> output_token_ids;
  std::vector<std::uint32_t> accumulated_token_ids;
  struct TokenLogprob {
    std::uint32_t token_id = 0;
    float logprob = 0.0F;
    std::vector<std::pair<std::uint32_t, float>> top_logprobs;
  };
  std::vector<TokenLogprob> output_logprobs;
  std::vector<TokenLogprob> accumulated_logprobs;
  // Prompt logprobs from logprob_start_len, returned as
  // meta_info.input_token_logprobs / input_top_logprobs: the first entry has
  // no logprob (and no top logprobs), each later entry scores its prompt token
  // given the tokens before it.
  struct InputTokenLogprob {
    std::uint32_t token_id = 0;
    std::optional<float> logprob;
    std::vector<std::pair<std::uint32_t, float>> top_logprobs;
  };
  std::vector<InputTokenLogprob> input_logprobs;
  std::optional<GenerationFinishReason> finish_reason;
  std::uint64_t scheduler_epoch = 0;
  std::size_t cached_tokens = 0;
  std::uint64_t cached_tokens_device = 0;
  std::uint64_t cached_tokens_host = 0;
  std::uint64_t cached_tokens_storage = 0;
  std::string storage_backend;
  std::string plan_digest;
  std::optional<std::int64_t> dp_rank;
  std::uint64_t retraction_count = 0;
};

struct GenerationResult {
  RequestId request_id;
  std::vector<std::uint32_t> prompt_token_ids;
  std::vector<std::uint32_t> output_token_ids;
  std::vector<GenerationEvent::TokenLogprob> output_logprobs;
  std::vector<GenerationEvent::InputTokenLogprob> input_logprobs;
  std::string text;
  std::optional<GenerationFinishReason> finish_reason;
  bool stopped_on_eos = false;
  std::optional<std::int64_t> dp_rank;
  std::uint64_t retraction_count = 0;
  // Speculative decoding statistics: verify rounds, accepted drafts, drafts
  // proposed, and the per-round accepted-draft histogram. spec_verify_ct stays
  // 0 without speculation.
  std::int64_t spec_verify_ct = 0;
  std::int64_t spec_num_correct_drafts = 0;
  std::int64_t spec_num_proposed_drafts = 0;
  std::vector<std::int64_t> spec_correct_drafts_histogram;
  double queue_seconds = 0.0;
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;
  double ttft_seconds = 0.0;
  double inter_token_latency_seconds = 0.0;
  double makespan_seconds = 0.0;
  // Public cumulative flag: true once this request has used a decode graph
  // bucket in any epoch.
  bool cuda_graph_used = false;
  bool cuda_graph_used_this_epoch = false;
  bool cuda_graph_captured_this_epoch = false;
  // Per-rank node count from the authoritative rank-zero worker.
  std::size_t cuda_graph_nodes = 0;
  std::uint64_t cuda_graph_capture_count = 0;
  std::uint64_t cuda_graph_replay_count = 0;
  // Cumulative per request, unlike the explicitly epoch-scoped flags above.
  bool concurrent_batch_cuda_graph_used = false;
  bool flashinfer_allreduce_enabled = false;
  std::uint64_t flashinfer_allreduce_calls = 0;
  std::int64_t request_slot = -1;
  std::uint64_t request_generation = 0;
  std::size_t request_pool_capacity = 0;
  std::size_t request_pool_available_after = 0;
  std::size_t request_mapping_entries_after = 0;
  bool request_mapping_cleared = false;
  std::int64_t kv_page_size = 0;
  std::int64_t kv_page_count = 0;
  std::int64_t kv_available_pages_after = 0;
  std::size_t kv_page_table_entries_after = 0;
  bool kv_page_table_cleared = false;
  std::int64_t mamba_state_slot = -1;
  std::int64_t mamba_state_capacity = 0;
  std::int64_t mamba_state_available_after = 0;
  bool mamba_state_cleared = false;
  bool radix_cache_enabled = false;
  bool radix_cache_hit = false;
  std::uint64_t cached_tokens_device = 0;
  std::uint64_t cached_tokens_host = 0;
  std::uint64_t cached_tokens_storage = 0;
  std::string storage_backend;
  std::int64_t radix_prefix_tokens = 0;
  std::int64_t radix_cached_tokens = 0;
  std::size_t radix_snapshot_count = 0;
  std::uint64_t radix_splits = 0;
  std::uint64_t radix_evictions = 0;
  std::size_t radix_lock_count_after = 0;
  bool radix_locks_cleared = false;
  std::size_t max_batch_size = 0;
  std::size_t mixed_batch_size = 0;
  std::vector<std::uint64_t> batch_size_histogram;
  std::uint64_t timed_decode_tokens = 0;
  std::uint64_t decode_tokens_batch_ge_2 = 0;
  std::uint64_t prefill_forward_calls = 0;
  std::uint64_t prefill_rows = 0;
  std::uint64_t prefill_input_tokens = 0;
  std::uint64_t prefill_rows_in_packed_calls = 0;
  std::uint64_t max_prefill_batch_size = 0;
  std::uint64_t mixed_epochs = 0;
  std::uint64_t mixed_prefill_rows = 0;
  std::uint64_t mixed_decode_rows = 0;
  std::uint64_t preemption_count = 0;
  std::uint64_t prefix_cache_hit_count = 0;
  std::size_t request_slots_high_watermark = 0;
  std::size_t kv_pages_high_watermark = 0;
  std::size_t kv_tokens_high_watermark = 0;
  std::size_t recurrent_slots_high_watermark = 0;
  std::size_t radix_locks_high_watermark = 0;
  std::size_t radix_snapshots_high_watermark = 0;
  std::uint64_t scheduler_epochs = 0;
  bool scheduler_zero_mq = false;
  bool plan_consensus = false;
  bool result_consensus = false;
  std::string last_plan_digest;
  std::string last_result_digest;
};

// FlushCacheReqOutput: whether the scheduler flushed, and its message when
// it did not.
struct FlushCacheResult {
  bool success = false;
  std::string message;
};

}  // namespace qvac_grid
