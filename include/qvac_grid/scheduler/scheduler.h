#pragma once

#include "qvac_grid/model_executor/forward_mode.h"
#include "qvac_grid/scheduler/prefill_delayer.h"
#include "qvac_grid/speculative/spec_info.h"
#include "qvac_grid/managers/scheduler_random.h"
#include "qvac_grid/mem_cache/prefix_cache_coverage.h"
#include "qvac_grid/managers/scheduler_components/request_list.h"
#include "qvac_grid/managers/scheduler_components/request_retirer.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace at { class Tensor; }

namespace qvac_grid {

struct MultimodalProcessorOutput;

using SchedulerTokenId = std::int64_t;

struct FinishReason {
  enum class Kind {
    kStop,
    kLength,
    kAbort,
    kResourceExhausted,
    kError,
  };

  Kind kind = Kind::kStop;
  std::string message;
  // FINISH_MATCHED_STR: the stop string matched (a stop finish).
  std::optional<std::string> matched_str;
  // FINISH_ABORT.status_code: the HTTP status of an abort.
  std::optional<std::uint32_t> status_code;
  std::optional<std::string> err_type;
};

struct ReqKvInfo {
  std::optional<std::size_t> req_pool_idx;
  std::optional<std::size_t> recurrent_pool_idx;
  bool request_slot_reserved = false;
  bool recurrent_slot_reserved = false;
  std::int64_t cache_protected_len = 0;
  std::int64_t kv_committed_len = 0;
  // Page-rounded request-owned pool tokens, excluding cache-owned prefix.
  std::int64_t kv_allocated_len = 0;

  [[nodiscard]] bool holds_kv() const noexcept {
    return req_pool_idx.has_value() || request_slot_reserved;
  }
  [[nodiscard]] bool holds_recurrent() const noexcept {
    return recurrent_pool_idx.has_value() || recurrent_slot_reserved;
  }
  [[nodiscard]] bool is_released() const noexcept {
    return !holds_kv() && !holds_recurrent() && kv_allocated_len == 0;
  }
  void mark_released() noexcept;
};

struct ExtendRange {
  std::int64_t begin = 0;
  std::int64_t end = 0;

  [[nodiscard]] std::int64_t size() const noexcept { return end - begin; }
};

struct Req {
  using Clock = std::chrono::steady_clock;

  std::string rid;
  // Non-owning back pointer; ReqList clears it before its own destruction.
  ReqList* owner_list = nullptr;
  std::vector<SchedulerTokenId> origin_input_ids;
  // CPU-owned processor envelope persists across chunking and retraction.
  std::shared_ptr<const MultimodalProcessorOutput> mm_inputs;
  std::vector<SchedulerTokenId> output_ids;
  std::int64_t max_new_tokens = 1;
  bool ignore_eos = false;
  std::optional<std::int64_t> priority;
  std::string routing_key;
  std::string extra_key;
  std::optional<std::uint64_t> last_node;
  std::uint64_t sampling_seed = 0;
  std::uint64_t sampling_offset = 0;

  ReqKvInfo kv;
  // Native session lending is not exposed yet; ordinary and SSE requests
  // retain the independent-record default.
  PrefixCacheRecordOwnership prefix_cache_record_ownership =
      PrefixCacheRecordOwnership::kIndependentRequest;
  std::int64_t num_matched_prefix_tokens = 0;
  // Req's L2 match is a promise until PrefillAdder materializes it.
  std::int64_t host_hit_length = 0;
  std::int64_t mamba_host_hit_length = 0;
  std::map<std::string, std::int64_t> window_host_hit_lengths;
  std::int64_t host_loaded_length = 0;
  // L3 fields: the span a completed storage prefetch loaded (set by
  // pop_prefetch_loaded_span at admission) and its absolute start; cache-mode
  // host memory is a resident L2 tier, so host_hit_is_storage stays false.
  std::int64_t storage_hit_length = 0;
  std::optional<std::int64_t> storage_hit_start;
  bool host_hit_is_storage = false;
  std::int64_t storage_prefetch_retry_attempts = 0;
  std::optional<std::int64_t> storage_prefetch_last_match_len;
  [[nodiscard]] bool needs_host_load_back() const noexcept;
  [[nodiscard]] std::int64_t materialized_host_hit_len() const noexcept {
    return std::min(host_hit_length, host_loaded_length);
  }
  [[nodiscard]] std::int64_t fulfilled_storage_hit_len(std::int64_t prefix_len) const noexcept;
  std::optional<ExtendRange> extend_range;
  std::uint64_t queue_sequence = 0;
  std::uint64_t arrival_processed_tokens = 0;
  std::optional<Clock::time_point> wait_queue_entry_time;
  std::optional<Clock::time_point> forward_entry_time;
  bool retracted_stain = false;
  std::uint64_t retraction_count = 0;
  // An executing row cannot be removed safely. Abort is finalized by its
  // completion path after the model result has been drained.
  bool abort_pending = false;
  // The finish message of a timeout abort; empty for the generic message.
  std::string abort_message;
  std::optional<FinishReason> finished_reason;

  Req() = default;
  Req(std::string request_id, std::vector<SchedulerTokenId> input_ids,
      std::int64_t requested_new_tokens = 1);

  [[nodiscard]] std::int64_t prompt_length() const noexcept;
  [[nodiscard]] std::int64_t sequence_length() const noexcept;
  [[nodiscard]] std::int64_t remaining_new_tokens() const noexcept;
  [[nodiscard]] bool next_output_finishes_by_length() const noexcept;
  [[nodiscard]] bool finished() const noexcept {
    return finished_reason.has_value();
  }
  void set_extend_range(std::int64_t begin, std::int64_t end);
  void reset_for_retract() noexcept;
};

using ReqPtr = std::shared_ptr<Req>;

// A cached prefix split by tier: (device, host, storage).
struct CachedPrefixTiers {
  std::int64_t device = 0;
  std::int64_t host = 0;
  std::int64_t storage = 0;
};
[[nodiscard]] CachedPrefixTiers split_cached_prefix_by_tier(
    std::int64_t prefix_len, std::int64_t host_hit_len, std::int64_t storage_hit_len,
    std::optional<std::int64_t> storage_hit_start = {}, bool host_hit_is_storage = false);

// ScheduleBatch.new_tokens_required_next_decode, one row. allocated_len
// includes the cached prefix. reserve_tokens == 1 is ordinary decode;
// speculative decode reserves more (at least two).
[[nodiscard]] std::int64_t decode_kv_tokens_required(
    std::int64_t committed_len, std::int64_t allocated_len,
    std::int64_t page_size, std::int64_t reserve_tokens = 1);

struct ResourceReservation {
  std::string rid;
  // Conservative admission charge, including per-admission page safety.
  std::int64_t budget_kv_tokens = 0;
  // Actual page-rounded ownership growth if the planned forward completes.
  std::int64_t actual_kv_tokens = 0;
  // Separate sliding-window pool charge when the model uses split FULL/SWA
  // storage. Zero when no independent SWA pool is configured.
  std::int64_t budget_swa_tokens = 0;
  std::int64_t actual_swa_tokens = 0;
  std::int64_t future_tokens = 0;
  std::int64_t request_slots = 0;
  std::int64_t recurrent_slots = 0;
  // Transient activation rows consumed by this prefill. Unlike KV tokens,
  // this capacity is released automatically after the batch completes.
  std::int64_t prefill_workspace_tokens = 0;
};

struct ResourceRelease {
  std::string rid;
  std::int64_t kv_tokens = 0;
  std::int64_t request_slots = 0;
  std::int64_t recurrent_slots = 0;
  // release_kv_cache's is_insert for a release that is not a stop or length
  // finish: an aborted request whose step ran is released with that step's
  // result and inserts its KV, as a finished one does. Retraction, preemption
  // and the other aborts release without inserting.
  bool insert = false;
};

// Scheduler-owned lifecycle and forward inputs of a batch.
// Optional tensor inputs use shared ownership to keep this header CPU-only.
struct ScheduleBatch {
  // A batch copy shares spec_info with the queued result snapshot.
  std::shared_ptr<SpecInput> spec_info;
  // Immutable predecessor snapshot for checkpoint n-gram embeddings.
  std::shared_ptr<at::Tensor> engram_history;
  std::vector<ReqPtr> reqs;
  ForwardMode forward_mode = ForwardMode::IDLE;
  std::size_t num_prefill_reqs = 0;
  bool batch_is_full = false;
  ReqPtr chunked_req;
  bool contains_last_prefill_chunk = true;
  // Controller event slot for this batch's CPU -> GPU loads.
  int hicache_consumer_index = -1;
  // The overlap loop has advanced this prefill's KV/last-batch lifecycle;
  // host sample processing still belongs to the queued result.
  bool prefill_merged = false;
  std::vector<std::int64_t> prefix_lens;
  std::vector<std::int64_t> extend_lens;
  std::vector<ResourceReservation> reservations;
  std::optional<ForwardMode> global_forward_mode;

  std::vector<std::int64_t> input_ids;
  std::vector<std::int64_t> req_pool_indices;
  std::vector<std::int64_t> seq_lens;
  std::vector<std::int64_t> out_cache_loc;
  std::optional<std::vector<std::int32_t>> orig_seq_lens;
  std::optional<std::vector<std::int64_t>> out_cache_loc_virtual;
  std::optional<std::int64_t> seq_lens_sum;

  std::optional<std::vector<std::int32_t>> extend_seq_lens;
  std::optional<std::vector<std::int32_t>> extend_prefix_lens;
  std::optional<std::int64_t> extend_num_tokens;
  std::optional<std::vector<std::int32_t>> extend_logprob_start_lens;
  std::optional<std::vector<std::int64_t>> extend_input_logprob_token_ids;

  // Speculative and diffusion modes can override the ordinary positions.
  std::optional<std::vector<std::int64_t>> positions;

  std::optional<std::vector<std::int64_t>> mamba_track_indices;
  std::optional<std::vector<bool>> mamba_track_mask;
  std::optional<std::vector<std::int64_t>> mamba_track_seqlens;
  std::optional<std::vector<std::int64_t>> mamba_cow_src_indices;
  std::optional<std::vector<std::int64_t>> mamba_cow_dst_indices;
  std::optional<std::vector<std::int64_t>> mamba_clear_indices;

  std::shared_ptr<at::Tensor> input_embeds;
  std::shared_ptr<at::Tensor> replace_embeds;
  std::shared_ptr<at::Tensor> replace_positions;
  std::shared_ptr<at::Tensor> token_type_ids;
  std::optional<std::vector<std::int64_t>> encoder_lens;
  std::optional<std::vector<std::int64_t>> encoder_out_cache_loc;

  bool return_logprob = false;
  // Some request advances a grammar FSM.
  bool has_grammar = false;
  bool is_prefill_only = false;
  bool is_extend_in_batch = false;
  bool can_run_decode_cuda_graph = false;
  std::int64_t decode_cuda_graph_token_width = 1;
  std::int64_t decode_cuda_graph_bucket_size = 0;
  std::uint64_t decode_cuda_graph_generation = 0;
  bool decode_cuda_graph_captured = false;
  bool can_run_dp_prefill_cuda_graph = false;
  std::int64_t dp_prefill_cuda_graph_max_prefix_len = 0;
  CaptureHiddenMode capture_hidden_mode = CaptureHiddenMode::NULL_MODE;
  bool return_hidden_states_before_norm = false;

  std::optional<std::vector<std::int32_t>> top_logprobs_nums;
  std::optional<std::vector<std::vector<std::int64_t>>> token_ids_logprobs;
  std::optional<std::vector<std::int64_t>> global_num_tokens;
  std::optional<std::vector<std::int64_t>> global_num_tokens_for_logprob;
  std::optional<std::int32_t> global_num_token_non_padded;
  std::optional<std::int32_t> num_token_non_padded;


  [[nodiscard]] std::size_t batch_size() const noexcept { return reqs.size(); }
  [[nodiscard]] bool empty() const noexcept { return reqs.empty(); }
  [[nodiscard]] std::int64_t compute_extend_num_tokens() const noexcept;
  // A prepared worker view only; the scheduler keeps its original decode plan
  // for result/cache handling.
  void convert_decode_to_extend();
  [[nodiscard]] std::int64_t
  new_tokens_required_next_decode(std::int64_t page_size,
                                  std::int64_t reserve_tokens = 1) const;
  void filter_finished(const ReqPtr &excluded = nullptr);
  void filter_finished(const std::vector<ReqPtr> &excluded);
  // Stateful speculative branch of decode preparation. Ordinary decode and
  // legacy stateless speculative preparation keep their existing owners.
  SpecDecodePreparedLengths prepare_for_spec_decode(const SpecDecodePreparation&);
  void filter_batch(std::span<const std::int64_t> keep_indices);
  void merge_batch(const ScheduleBatch &other);
};

struct TokenOutputEvent {
  std::string rid;
  std::vector<SchedulerTokenId> token_ids;
  std::optional<FinishReason> finished_reason;
};

struct SchedulerOutputBatch {
  std::vector<TokenOutputEvent> events;
  std::vector<ResourceRelease> releases;

  [[nodiscard]] bool empty() const noexcept {
    return events.empty() && releases.empty();
  }
};

// Decode scopes skip prefill admission. kLaunchedDecode accounts for an
// ordinary overlap step whose KV was already allocated before launch.
enum class PlanScope { kAll, kDecodeOnly, kPrefillOnly, kLaunchedDecode };

// Only a row in the queued forward can be excluded before its result is
// collected. Request identity, not rid, matters here. Beam search is not a
// supported serving mode.
[[nodiscard]] std::vector<ReqPtr>
reqs_finishing_inflight(const ScheduleBatch &batch,
                       const ScheduleBatch &queued_batch);

struct SchedulerConfig;
// Whether get_next_batch_to_run's prefill admission is blocked for a nonempty
// waiting queue. get_next_batch_to_run filters finished rows before prefill
// every step and clears batch_is_full when that shrinks the batch, so finished
// rows never count toward max_running_requests.
[[nodiscard]] bool prefill_admission_blocked(const ScheduleBatch &running,
                                             const SchedulerConfig &config);

struct NextBatchPlan {
  std::optional<ScheduleBatch> batch_to_run;
  ScheduleBatch running_batch;
  std::vector<ResourceRelease> releases;
  SchedulerOutputBatch output;
  // Speculation with DP attention: the prefill gate found another shard
  // prefilling; this shard runs an IDLE prefill round and plans no decode.
  bool dp_peer_prefill = false;
};

enum class SchedulePolicyKind {
  kFcfs,
  kLongestPrefixMatch,
  kRandom,
  kDfsWeight,
  kLongestOutput,
  kRoutingKey,
  kHrrn,
};

struct PrefixObservation {
  std::int64_t matched_tokens = 0;
  std::optional<std::uint64_t> last_node;
  // The prefix length before the max-prefix cap applies to the score.
  std::optional<std::int64_t> device_prefix_len;
};

using DfsOrder = std::function<std::vector<std::size_t>(const std::vector<ReqPtr>&)>;

using PrefixObserver = std::function<PrefixObservation(const Req &)>;

// The prefix cache's side of the decode memory check and release_req, for a
// runtime whose scheduler drives its prefix cache directly. With them, a decode
// round's memory check and retract_decode act on the cache call for call
// (retract_decode below) and priority preemption releases each victim through
// release_req; without them the scheduler retracts from its resource
// observation and the runtime releases afterwards.
struct RetractDecodeResult;
struct RetractionHooks {
  // token_to_kv_pool_allocator.check_decode_capacity(num_tokens, tree_cache):
  // evict_from_tree_cache for num_tokens, then whether the allocator can
  // serve them.
  std::function<bool(std::int64_t num_tokens)> check_decode_capacity;
  // release_req's cache side for a request leaving the running batch:
  // release_kv_cache(is_insert=False), then evict_from_tree_cache(remaining *
  // SGLANG_RETRACT_DECODE_STEPS), remaining being the requests the batch
  // keeps.
  std::function<void(const ReqPtr &req, std::size_t remaining)> release_req;
  // Optional observers of a decode retraction, for update_running_batch's
  // "KV cache pool is full. Retract requests." warning: retraction_started
  // runs once check_decode_mem has failed (or a forced retraction begins),
  // before the first request leaves; retraction_finished runs after the
  // running batch is updated, with the new-token ratio the retraction replaced.
  std::function<void()> retraction_started;
  std::function<void(const RetractDecodeResult &result, double old_new_token_ratio)>
      retraction_finished;
};

class SchedulePolicy final {
public:
  SchedulePolicy(SchedulePolicyKind policy,
                 bool enable_priority_scheduling = false,
                 bool schedule_low_priority_values_first = false,
                 std::uint64_t random_seed = 0);
  void calc_priority(std::vector<ReqPtr> &waiting_queue,
                     const PrefixObserver &prefix_observer = {},
                     const ScheduleBatch *running_batch = nullptr,
                     std::uint64_t processed_tokens = 0,
                     const DfsOrder &dfs_order = {}) const;

private:
  mutable SchedulerRandom random_;
  SchedulePolicyKind policy_;
  bool enable_priority_scheduling_;
  bool low_priority_values_first_;
};

struct ResourceObservation {
  std::int64_t available_kv_tokens = 0;
  std::int64_t evictable_kv_tokens = 0;
  // Negative means the model has no separately scheduled SWA pool.
  std::int64_t available_swa_tokens = -1;
  std::int64_t evictable_swa_tokens = 0;
  std::int64_t available_request_slots = 0;
  // Negative means the model has no recurrent-state pool.
  std::int64_t available_recurrent_slots = -1;
  std::int64_t available_prefill_workspace_tokens = 0;

  [[nodiscard]] std::int64_t schedulable_kv_tokens() const noexcept {
    return available_kv_tokens + evictable_kv_tokens;
  }
  [[nodiscard]] std::int64_t schedulable_swa_tokens() const noexcept {
    return available_swa_tokens < 0
               ? std::numeric_limits<std::int64_t>::max()
               : available_swa_tokens + evictable_swa_tokens;
  }
};

// Whether `after` can schedule more device memory than `before`: FULL or SWA
// tokens, or recurrent slots, available or evictable.
[[nodiscard]] inline bool memory_returned(const ResourceObservation &before,
                                          const ResourceObservation &after) noexcept {
  return after.schedulable_kv_tokens() > before.schedulable_kv_tokens() ||
         (after.available_swa_tokens >= 0 &&
          after.schedulable_swa_tokens() > before.schedulable_swa_tokens()) ||
         after.available_recurrent_slots > before.available_recurrent_slots;
}

enum class AddReqResult {
  kContinue,
  kNoToken,
  kOther,
};

// Runtime callbacks around one waiting request's admission attempt: the radix
// match and mamba copy-on-write run before PrefillAdder.add_one_req, and the
// copy-on-write slot of a request that was not admitted is freed.
struct AdmissionHooks {
  // Sets req.num_matched_prefix_tokens from the prefix cache.
  std::function<void(Req &)> match_prefix;
  std::function<void(Req &)> not_admitted;
  // Around the waiting-queue loop: admission_begin receives the queue length,
  // admission_end runs after the loop.
  std::function<void(std::size_t waiting)> admission_begin;
  std::function<void()> admission_end;
  // The allocator and tree as PrefillAdder reads them (its rem_total_tokens
  // and rem_swa_tokens properties): available and evictable tokens move with
  // the locks admission takes. Unset: the round's resource observation.
  std::function<ResourceObservation()> observe_resources;
  // A temporary lock on the request's matched node around the budget re-check;
  // returns its release.
  std::function<std::function<void()>(Req &)> lock_prefix;
  // The lock an admitted request keeps.
  std::function<void(Req &)> admit;
  // nullopt defers admission; zero declines FULL loading. The cache owns
  // submitted copies; the result counts newly restored FULL tokens, which can
  // exceed the promised hit behind host-only side state.
  std::function<std::optional<std::int64_t>(Req &)> init_load_back;
  // Dispatches once after successful admission, before preparing the nonempty
  // batch for execution. No queued loads: -1.
  std::function<int()> ready_to_load_host_cache;
  // HiCache storage: issue the L3 lookup of a request entering the waiting
  // queue.
  std::function<void(Req &)> enqueue_prefetch;
  // At admission: check_prefetch_progress, then pop_prefetch_loaded_span; false
  // skips the request this pass (its prefetch is still ongoing).
  std::function<bool(Req &)> storage_prefetch_ready;
  // After the admission match: true re-issued an L3 lookup and skips the
  // request this pass.
  std::function<bool(Req &)> prefetch_after_device_hit_loss;
};

struct PrefillConfig {
  std::int64_t page_size = 1;
  std::int64_t max_prefill_tokens = 16384;
  std::optional<std::int64_t> chunked_prefill_size;
  double new_token_ratio = 1.0;
  std::int64_t mixed_decode_tokens = 0;
  std::optional<std::size_t> max_prefill_requests;
  bool schedule_low_priority_values_first = false;
  std::int64_t priority_preemption_threshold = 0;
  // Compute budgets (chunk, prefill tokens) take the raw extend; KV budgets and
  // chunk cuts stay page-aligned.
  bool exact_chunk_fill = false;
  // A hybrid sliding-window model (SWATokenToKVPoolAllocator): the window
  // and the SWA pool's size (size_swa) for PrefillAdder's SWA budget.
  std::optional<std::int64_t> sliding_window_size;
  std::int64_t swa_pool_tokens = 0;
};

// The prefill delayer's view of one admission pass: its single-pass executor
// and what this rank reports with a candidate.
struct PrefillDelayerPass {
  PrefillDelayerSinglePass *single_pass = nullptr;
  std::int64_t max_prefill_bs = 0;
  std::int64_t max_running_requests = 0;
  std::int64_t waiting_queue_len = 0;
};

class PrefillAdder final {
public:
  static constexpr std::int64_t kClipMaxNewTokens = 4096;

  PrefillAdder(PrefillConfig config, ResourceObservation resources,
               const ScheduleBatch &running_batch,
               const AdmissionHooks *hooks = nullptr,
               PrefillDelayerPass delayer = {});
  // has_chunked_req: the scheduler still tracks an unfinished chunked
  // request, so this one may not be cut into a second.
  [[nodiscard]] AddReqResult add_one_req(const ReqPtr &req,
                                         bool has_chunked_req = false);
  [[nodiscard]] ReqPtr add_chunked_req(const ReqPtr &req);
  [[nodiscard]] std::vector<ReqPtr>
  plan_preemption(const ReqPtr &req, bool require_running_slot = false) const;
  void commit_preemption(const std::vector<ReqPtr> &victims);

  [[nodiscard]] const std::vector<ReqPtr> &can_run_list() const noexcept {
    return can_run_list_;
  }
  [[nodiscard]] const std::vector<ResourceReservation> &
  reservations() const noexcept {
    return reservations_;
  }
  [[nodiscard]] const ReqPtr &new_chunked_req() const noexcept {
    return new_chunked_req_;
  }
  // The unfinished chunked request could not run this pass; only one is
  // tracked, and others would take its room, so none is admitted.
  [[nodiscard]] bool chunked_req_waits() const noexcept {
    return chunked_req_waits_;
  }
  // rem_total_tokens: available and evictable full KV less the reserved offset,
  // which sums the running requests' fractional future tokens
  // (new_token_ratio), so it is fractional; the integer form truncates it as
  // int() does.
  [[nodiscard]] double rem_total_tokens_exact() const;
  [[nodiscard]] std::int64_t rem_total_tokens() const;
  [[nodiscard]] std::int64_t cur_rem_tokens() const;
  // rem_swa_tokens (a hybrid sliding-window model): available and evictable
  // SWA KV less the SWA budget of the requests admitted so far.
  [[nodiscard]] std::int64_t rem_swa_tokens() const;
  [[nodiscard]] bool is_hybrid_swa() const noexcept {
    return config_.sliding_window_size.has_value();
  }
  [[nodiscard]] std::int64_t rem_input_tokens() const noexcept {
    return rem_input_tokens_;
  }
  [[nodiscard]] std::optional<std::int64_t> rem_chunk_tokens() const noexcept {
    return rem_chunk_tokens_;
  }
  [[nodiscard]] AddReqResult budget_state() const;
  [[nodiscard]] std::int64_t available_request_rows() const {
    return observed().available_request_slots;
  }
  [[nodiscard]] std::int64_t
  ceil_paged_tokens(std::int64_t tokens) const noexcept;

private:
  [[nodiscard]] double running_future_tokens(const Req &req) const;
  [[nodiscard]] ResourceObservation observed() const;
  // The static FULL/SWA budget.
  [[nodiscard]] std::int64_t swa_budget_for_req(std::int64_t extend_input_len,
                                                std::int64_t max_new_tokens,
                                                std::int64_t host_hit = 0) const;
  [[nodiscard]] std::int64_t swa_reserved_tokens(std::int64_t extend_input_len,
                                                 std::int64_t max_new_tokens) const;
  [[nodiscard]] std::int64_t swa_chunk_cap(std::int64_t max_new_tokens,
                                          std::int64_t host_hit = 0) const;
  [[nodiscard]] bool swa_req_never_fits(std::int64_t extend_input_len,
                                        std::int64_t max_new_tokens,
                                        std::int64_t host_hit = 0) const;
  [[nodiscard]] ResourceReservation
  reservation_for(const Req &req, std::int64_t extend_len, std::int64_t end,
                  std::int64_t max_new_tokens, bool continuation) const;
  [[nodiscard]] bool priority_can_preempt(const Req &incoming,
                                          const Req &victim) const;
  // The next chunk's budget and admission.
  [[nodiscard]] ReqPtr add_chunked_req_impl(const ReqPtr &req);
  // Reports this rank prefillable to the delayer (once per pass); true
  // without a delayer.
  bool delayer_allows_prefill();
  void account_admission(const ReqPtr &req,
                         const ResourceReservation &reservation,
                         std::int64_t extend_len);

  PrefillConfig config_;
  ResourceObservation resources_;
  ScheduleBatch running_batch_;
  const AdmissionHooks *hooks_ = nullptr;
  PrefillDelayerPass delayer_;
  std::int64_t rem_input_tokens_;
  std::int64_t rem_prefill_workspace_tokens_;
  std::optional<std::int64_t> rem_chunk_tokens_;
  double rem_total_token_offset_;
  std::int64_t cur_rem_token_offset_;
  std::int64_t rem_swa_token_offset_ = 0;
  std::int64_t used_request_slots_ = 0;
  std::int64_t used_recurrent_slots_ = 0;
  std::vector<ReqPtr> can_run_list_;
  std::vector<ResourceReservation> reservations_;
  ReqPtr new_chunked_req_;
  bool chunked_req_waits_ = false;
};

struct NewTokenRatioTracker {
  double init = 1.0;
  double min = 0.1;
  double decay = 0.0;
  double current = 1.0;

  NewTokenRatioTracker() = default;
  NewTokenRatioTracker(double initial, double minimum,
                       std::uint64_t decay_steps);
  void decay_step() noexcept;
  void reset() noexcept { current = init; }
  [[nodiscard]] static double
  estimate_after_retract(const std::vector<ReqPtr> &retracted_reqs,
                         std::int64_t retract_decode_steps = 20) noexcept;
};

enum class RetractionPolicy {
  kLength,
  kPriority,
};

struct SchedulerConfig {
  PrefillConfig prefill;
  std::uint64_t random_seed = 0;
  SchedulePolicyKind policy = SchedulePolicyKind::kFcfs;
  bool enable_priority_scheduling = false;
  bool enable_priority_preemption = false;
  bool enable_mixed_prefill_decode = false;
  // Zero by default: no prefill deferral; positive values opt in to it.
  std::int64_t prefill_decode_interval = 0;
  bool schedule_low_priority_values_first = false;
  RetractionPolicy retraction_policy = RetractionPolicy::kLength;
  std::size_t max_running_requests = 256;
  std::optional<std::size_t> max_queued_requests;
  std::int64_t retract_decode_steps = 20;
  std::int64_t decode_reserve_tokens = 1;
  double min_new_token_ratio = 0.1;
  std::uint64_t new_token_ratio_decay_steps = 1000;
  // SGLANG_REQ_WAITING_TIMEOUT and SGLANG_REQ_RUNNING_TIMEOUT. Non-positive
  // durations disable the timeout.
  std::chrono::duration<double> request_waiting_timeout{0};
  std::chrono::duration<double> request_running_timeout{0};
  // A runtime that decides timeouts on rank 0 and broadcasts them as aborts
  // with the iteration's requests calls poll_timeout_aborts() and clears this;
  // otherwise get_next_batch_to_run aborts expired requests itself.
  bool abort_timeouts_in_scheduler = true;
};

// A request whose waiting or running timeout expired, with the message the
// abort finishes it with.
struct TimeoutAbort {
  std::string rid;
  std::string message;

  bool operator==(const TimeoutAbort &) const = default;
};

// SGLANG_REQ_WAITING_TIMEOUT or SGLANG_REQ_RUNNING_TIMEOUT: seconds, disabled
// when unset, empty or not positive.
// Throws std::invalid_argument for a value that is not a finite number.
[[nodiscard]] std::chrono::duration<double>
request_timeout_from_environment(const char *name);

struct PrefillResult {
  std::string rid;
  std::optional<SchedulerTokenId> token_id;
  std::optional<FinishReason> finished_reason;
  std::uint64_t rng_advance = 1;
};

struct DecodeResult {
  std::string rid;
  std::optional<SchedulerTokenId> token_id;
  std::optional<FinishReason> finished_reason;
  std::uint64_t rng_advance = 1;
  // Speculative decode emits an accepted chain in one scheduler completion.
  // Empty preserves the ordinary single-token token_id contract.
  std::vector<SchedulerTokenId> token_ids;
  // The worker could not reserve this step. The scheduler pauses the
  // request and readmits it from the tokens it already has.
  bool retracted = false;
  // Speculative grammar rejection can retain zero tokens. Distinguish that
  // explicit commit from an ordinary decode's implicit one input token.
  std::optional<std::int64_t> committed_tokens;
};

// Indices of reqs from the most to the least preferred to keep (longer outputs,
// then shorter prompts; with the priority policy, priority first).
[[nodiscard]] std::vector<std::size_t>
decode_retraction_order(const std::vector<ReqPtr> &reqs, const SchedulerConfig &config);

struct RetractDecodeResult {
  // The batch after filter_batch(keep_indices): the kept requests in
  // retraction order (most preferred first).
  std::vector<ReqPtr> kept;
  std::vector<ReqPtr> retracted;  // in retraction order
  ReqPtr aborted;                 // the last request, when even it does not fit
  double new_token_ratio = 0.0;   // estimate_new_token_ratio_after_retract(kept)
  // check_decode_mem passed for the whole batch first (a forced retraction).
  bool fitted = false;
};

// Decode retraction with its check_decode_mem: retract from the end of the
// retraction order (always one, never the last) until the remaining requests'
// next decode step fits, then abort the last request if even it does not. Each
// retracted or aborted request goes through hooks.release_req as it leaves; the
// caller does the scheduler-side release.
[[nodiscard]] RetractDecodeResult retract_decode(const std::vector<ReqPtr> &reqs,
                                                 const SchedulerConfig &config,
                                                 const RetractionHooks &hooks);

// The memory check of a non-empty decode batch: check_decode_mem for all of it,
// retract_decode when that fails (or when force_retract); nullopt when it fits.
[[nodiscard]] std::optional<RetractDecodeResult>
check_decode_mem_or_retract(const std::vector<ReqPtr> &reqs, const SchedulerConfig &config,
                            const RetractionHooks &hooks, bool force_retract = false);

class Scheduler final {
public:
  explicit Scheduler(SchedulerConfig config,
                     PrefixObserver prefix_observer = {},
                     AdmissionHooks admission_hooks = {},
                     RetractionHooks retraction_hooks = {},
                     DfsOrder dfs_order = {});

  // Remove and finish the rejected request; caller releases runtime state
  // and publishes its abort before submitting an accepted arrival.
  [[nodiscard]] ReqPtr abort_on_queued_limit(const ReqPtr &recv_req);
  [[nodiscard]] bool submit(const ReqPtr &req);
  // Remove predictable length finishes from the next running batch while
  // the queued batch still owns their result and resources. No releases
  // happen until complete_decode consumes that result.
  [[nodiscard]] std::vector<ReqPtr>
  filter_finishing_inflight(const ScheduleBatch &queued_batch);
  // The previous extend's result finished rows of the decode just planned
  // (an unpredictable finish, e.g. EOS from prefill): drop them from the
  // planned decode and its in-flight copy (a rider rejoins the step as a
  // rider). Returns true when the planned decode is left empty; the
  // in-flight batch is then cleared too.
  bool drop_finished_planned_decode_rows(ScheduleBatch &planned);
  // finishing_inflight: requests of the collected step finish by length and
  // hold KV until its result is processed. A decode that does not fit then
  // runs next round, after that release, instead of retracting.
  [[nodiscard]] NextBatchPlan
  get_next_batch_to_run(ResourceObservation resources,
                        PlanScope scope = PlanScope::kAll,
                        bool finishing_inflight = false);
  // With speculation and DP attention: before any decode is planned, the
  // prefill candidate (or none) takes one MLP sync, so prefill and decode never
  // mix across shards. The gate returns true when any shard prefills (or a peer
  // shuts down); this shard then plans no decode in that round.
  using SpecDpPrefillGate = std::function<bool(const ScheduleBatch* prefill)>;
  void set_spec_dp_prefill_gate(SpecDpPrefillGate gate) {
    spec_dp_prefill_gate_ = std::move(gate);
  }
  // The prefill delayer negotiates once in every round that runs the prefill
  // gate, before it, so its gather stays one collective per round on every
  // shard. token_usage reads the largest pool usage; released is told each
  // prefill a delay ends.
  using PrefillDelayerReleased = std::function<void(const PrefillDelayer::Output &)>;
  void set_prefill_delayer(PrefillDelayerConfig config, PrefillDelayer::Gather gather,
                           std::function<double()> token_usage,
                           PrefillDelayerReleased released = {});
  [[nodiscard]] bool has_prefill_delayer() const noexcept {
    return prefill_delayer_.has_value();
  }
  // A round whose prefill gate runs without planning here: this shard
  // reports that it cannot prefill.
  void skip_prefill_delayer_pass();
  // event_loop_overlap plans an independent prefill before collecting the
  // preceding decode. A failed admission leaves that decode in flight.
  [[nodiscard]] NextBatchPlan
  get_new_batch_prefill(ResourceObservation resources);
  // get_next_batch_to_run(last_batch=...): merge completed prompt rows and
  // advance middle-chunk ownership before collecting their host samples.
  // Returns the merged requests that finish by length with this batch's
  // result (see filter_finishing_inflight).
  std::vector<ReqPtr> merge_last_batch(ScheduleBatch &batch);
  [[nodiscard]] SchedulerOutputBatch
  complete_prefill(const ScheduleBatch &batch,
                   const std::vector<PrefillResult> &results);
  [[nodiscard]] SchedulerOutputBatch
  complete_mixed(const ScheduleBatch &batch,
                 const std::vector<PrefillResult> &prefill_results,
                 const std::vector<DecodeResult> &decode_results);
  [[nodiscard]] SchedulerOutputBatch
  complete_decode(const ScheduleBatch &batch,
                  const std::vector<DecodeResult> &results);
  // abort_message: the finish message of a timeout abort; empty for the generic
  // one. defer_inflight: a request in the launched batch finishes with that
  // batch's result. A running request outside the launched batch also finishes
  // with its next step's result.
  [[nodiscard]] NextBatchPlan abort_request(const std::string &rid,
                                            bool abort_all = false,
                                            bool defer_inflight = true,
                                            const std::string &abort_message = {});
  // Emits aborts only, so that every rank drops the same requests in the same
  // iteration.
  [[nodiscard]] std::vector<TimeoutAbort>
  poll_timeout_aborts(Req::Clock::time_point now) const;

  [[nodiscard]] const std::vector<ReqPtr> &waiting_queue() const noexcept {
    return waiting_queue_.items();
  }
  [[nodiscard]] const ScheduleBatch &running_batch() const noexcept {
    return running_batch_;
  }
  [[nodiscard]] const ReqPtr &chunked_req() const noexcept {
    return chunked_req_;
  }
  // Finished rows that rode a step (still in the running batch when the next
  // batch was scheduled) left; rows leaving the batch clear batch_is_full.
  void finished_rows_left() noexcept { running_batch_.batch_is_full = false; }
  // A HiCache acknowledgement gave device memory back (a write-through lock
  // released): a request refused for memory is tried again, without waiting for
  // a request to leave.
  void cache_memory_returned() noexcept { running_batch_.batch_is_full = false; }
  // Whether the next scheduling round must defer prefill. The overlap loop
  // reads this without consuming the round; planning consumes it once.
  [[nodiscard]] bool prefill_deferred() const noexcept {
    return prefill_decode_interval_remaining_ > 0;
  }
  [[nodiscard]] const SchedulerConfig &config() const noexcept {
    return config_;
  }
  [[nodiscard]] const std::optional<ScheduleBatch> &
  inflight_batch() const noexcept {
    return inflight_batch_;
  }
  [[nodiscard]] const NewTokenRatioTracker &
  new_token_ratio_tracker() const noexcept {
    return ratio_tracker_;
  }

private:
  [[nodiscard]] static bool contains_req(const std::vector<ReqPtr> &reqs,
                                         const ReqPtr &req);
  [[nodiscard]] std::vector<std::size_t> decode_retraction_order() const;
  [[nodiscard]] ResourceRelease release_req(const ReqPtr &req);
  // insert: the request's step ran to its end (not a middle prefill chunk).
  [[nodiscard]] bool finalize_pending_abort(const ReqPtr &req,
                                            SchedulerOutputBatch &output, bool insert);
  void abort_timed_out_requests(NextBatchPlan &plan);
  void requeue_once(const ReqPtr &req, SchedulerOutputBatch &output,
                    std::vector<ResourceRelease> &releases);
  [[nodiscard]] SchedulerOutputBatch
  complete_prefill_rows(const ScheduleBatch &batch,
                        const std::vector<PrefillResult> &results);
  [[nodiscard]] SchedulerOutputBatch
  complete_decode_rows(const std::vector<ReqPtr> &rows,
                       const std::vector<ResourceReservation> &reservations,
                       const std::vector<DecodeResult> &results);

  SchedulerConfig config_;
  SchedulePolicy policy_;
  PrefixObserver prefix_observer_;
  DfsOrder dfs_order_;
  AdmissionHooks admission_hooks_;
  RetractionHooks retraction_hooks_;
  NewTokenRatioTracker ratio_tracker_;
  ReqList waiting_queue_{ListKind::Waiting};
  ReqList decoding_{ListKind::Decoding};
  ReqList chunked_{ListKind::Chunked};
  ReqList prefill_launched_{ListKind::PrefillLaunched};
  ReqList deferred_{ListKind::Deferred};
  ScheduleBatch running_batch_;
  ReqPtr chunked_req_;
  std::optional<ScheduleBatch> inflight_batch_;
  SpecDpPrefillGate spec_dp_prefill_gate_;
  std::optional<PrefillDelayer> prefill_delayer_;
  std::function<double()> prefill_delayer_token_usage_;
  PrefillDelayerReleased prefill_delayer_released_;
  RecentPrefillBatchSizeTracker prefill_bs_tracker_;
  std::int64_t max_prefill_bs_ = 0;
  // Ends a delayer pass: negotiates if admission never asked, and feeds the
  // recent prefill batch size.
  void end_prefill_delayer_pass(PrefillDelayerSinglePass &pass,
                                std::int64_t actual_prefill_bs);
  std::optional<ScheduleBatch> queued_decode_batch_;
  std::int64_t prefill_decode_interval_remaining_ = 0;
  std::uint64_t next_queue_sequence_ = 0;
  std::uint64_t processed_prefill_tokens_ = 0;
};

} // namespace qvac_grid
