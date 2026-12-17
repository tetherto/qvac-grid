#pragma once

#include "qvac_grid/model_executor/forward_mode.h"
#include "qvac_grid/multimodal/multimodal.h"
#include "qvac_grid/managers/external_corpus_io.h"
#include "qvac_grid/managers/hicache_storage_io.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace qvac_grid::scheduler_ipc {
using qvac_grid::ExternalCorpusReqInput;
using qvac_grid::ExternalCorpusReqOutput;
using qvac_grid::HiCacheStorageReqInput;
using qvac_grid::HiCacheStorageReqOutput;

inline constexpr std::uint32_t kSchemaVersion = 21;
inline constexpr std::size_t kMaximumFrameBytes = 64U * 1024U * 1024U;
inline constexpr std::size_t kMaximumBatchSize = 65536;
inline constexpr std::size_t kMaximumTokensPerRequest = 4U * 1024U * 1024U;
inline constexpr std::size_t kCudaIpcMemHandleBytes = 64;

enum class MessageKind {
  Ready,
  TokenizedGenerateReqInput,
  BatchTokenizedGenerateReqInput,
  AbortReq,
  SchedulerStep,
  AllreduceIpcHandles,
  AllreduceIpcStatus,
  RankConsensus,
  BatchTokenIDOutput,
  WorkerError,
  Shutdown,
  FlushCacheReqInput,
  FlushCacheReqOutput,
  ExternalCorpusReqInput,
  ExternalCorpusReqOutput,
  HiCacheStorageReqInput,
  HiCacheStorageReqOutput,
};

[[nodiscard]] std::string_view message_kind_name(MessageKind kind) noexcept;

struct SamplingParameters {
  std::uint32_t max_new_tokens = 128;
  std::uint32_t min_new_tokens = 0;
  bool ignore_eos = false;
  double temperature = 1.0;
  std::int64_t top_k = -1;
  double top_p = 1.0;
  double min_p = 0.0;
  double repetition_penalty = 1.0;
  double presence_penalty = 0.0;
  double frequency_penalty = 0.0;
  std::vector<std::uint32_t> stop_token_ids;
  // Stop strings and stop_str_max_len (normalized by the frontend, which
  // holds the tokenizer).
  std::vector<std::string> stop_strs;
  std::uint32_t stop_str_max_len = 0;
  std::vector<std::string> stop_regex_strs;
  std::int64_t stop_regex_max_len = 0;
  // sampling_seed; nil on the wire when the request sets none.
  std::optional<std::uint64_t> seed;
  bool return_logprobs = false;
  std::uint32_t top_logprobs = 0;
  std::string constraint_kind;
  std::string constraint;
  // The prompt ended in thinking mode, so any grammar is deferred until the
  // think-end sequence has been generated.
  bool require_reasoning = false;
  std::vector<std::uint32_t> logit_bias_token_ids;
  std::vector<double> logit_bias_values;

  bool operator==(const SamplingParameters &) const = default;
};

struct Ready {
  std::string worker_id;
  std::int64_t process_id = 0;
  std::int64_t rank = 0;
  std::int64_t device = 0;
  bool python_runtime_mapped = false;
  std::uint64_t plan_epoch = 0;
  std::string plan_digest;
  // The rank's model worker computes prompt logprobs (logprob_start_len
  // below the prompt length); the engine refuses them otherwise.
  bool supports_input_logprobs = false;
  // Capacities resolved after the rank loads weights and sizes its pools.
  // Every rank must report the same values before the engine accepts work.
  std::uint64_t request_pool_capacity = 0;
  std::int64_t kv_page_size = 0;
  std::int64_t kv_page_count = 0;
  std::int64_t recurrent_state_capacity = 0;
  // Server arguments the rank resolves at launch; /server_info reports rank
  // 0's.
  double mem_fraction_static = 0.;
  std::int64_t chunked_prefill_size = 0;
  std::string attention_backend;
  std::string moe_runner_backend;
  std::string kv_cache_dtype;

  bool operator==(const Ready &) const = default;
};

struct RankResolvedArgs {
  double mem_fraction_static = 0.;
  std::int64_t chunked_prefill_size = 0;
  std::string attention_backend;
  std::string moe_runner_backend;
  std::string kv_cache_dtype;

  bool operator==(const RankResolvedArgs &) const = default;
};

struct PoolCapacities {
  std::uint64_t request_pool_capacity = 0;
  std::int64_t kv_page_size = 0;
  std::int64_t kv_page_count = 0;
  std::int64_t recurrent_state_capacity = 0;

  bool operator==(const PoolCapacities &) const = default;
};

struct TokenizedGenerateReqInput {
  std::string request_id;
  std::vector<std::uint32_t> prompt_token_ids;
  SamplingParameters sampling;
  std::optional<std::int64_t> priority;
  std::string routing_key;
  bool cacheable = true;
  bool stream = false;
  // The first prompt position whose logprob is returned with
  // sampling.return_logprobs; -1 for none.
  std::int64_t logprob_start_len = -1;
  std::optional<MultimodalProcessorOutput> mm_inputs;
  std::optional<std::int64_t> routed_dp_rank;
  std::optional<std::int64_t> bootstrap_room;

  bool operator==(const TokenizedGenerateReqInput &) const = default;
};

// A frontend batch is one ingress transaction. Scheduler budgets still choose
// execution shapes.
struct BatchTokenizedGenerateReqInput {
  std::vector<TokenizedGenerateReqInput> batch;
  bool operator==(const BatchTokenizedGenerateReqInput &) const = default;
};

struct AbortReq {
  std::string request_id;
  bool abort_all = false;
  // Set by a timeout abort, which finishes the request with this message (and
  // HTTP 503) instead of the generic one.
  std::string abort_message;

  bool operator==(const AbortReq &) const = default;
};

struct Shutdown {
  std::string reason;

  bool operator==(const Shutdown &) const = default;
};

// Reset the prefix cache and memory pools once the scheduler is fully idle.
// With timeout_s > 0 rank 0 defers it until the scheduler is idle or the
// timeout passes; the flush itself rides a SchedulerStep so every rank resets
// at the same point.
struct FlushCacheReqInput {
  // Pairs the reply with its request.
  std::string request_id;
  double timeout_s = 0.0;

  bool operator==(const FlushCacheReqInput &) const = default;
};

// The flush reply, from rank 0.
struct FlushCacheReqOutput {
  std::string request_id;
  bool success = false;
  std::string message;

  bool operator==(const FlushCacheReqOutput &) const = default;
};

// What rank 0 received from the engine, or decided itself, for one
// scheduler iteration.
using SchedulerInput = std::variant<TokenizedGenerateReqInput,
                                    BatchTokenizedGenerateReqInput, AbortReq,
                                    Shutdown, FlushCacheReqInput, ExternalCorpusReqInput,
                                    HiCacheStorageReqInput>;

// One scheduler iteration, broadcast by rank 0 to every other rank: the
// received requests, with rank 0's timeout aborts appended, every iteration,
// even when there are none. Every rank applies the inputs in order and then
// runs epoch `epoch` if it still has active requests.
struct SchedulerStep {
  std::uint64_t epoch = 0;
  std::vector<SchedulerInput> inputs;

  bool operator==(const SchedulerStep &) const = default;
};

struct AllreduceIpcHandles {
  std::int64_t rank = -1;
  std::int64_t world_size = 0;
  std::int64_t max_tokens = 0;
  std::int64_t hidden_size = 0;
  std::vector<std::uint64_t> allocation_sizes;
  std::vector<std::vector<std::byte>> handles;
  bool available = false;
  std::string error;

  bool operator==(const AllreduceIpcHandles &) const = default;
};

enum class AllreduceIpcPhase {
  Mapped,
  Quiesced,
  Closed,
};

[[nodiscard]] std::string_view
allreduce_ipc_phase_name(AllreduceIpcPhase phase) noexcept;

struct AllreduceIpcStatus {
  std::int64_t rank = -1;
  std::int64_t world_size = 0;
  AllreduceIpcPhase phase = AllreduceIpcPhase::Mapped;
  bool success = false;
  std::string error;

  bool operator==(const AllreduceIpcStatus &) const = default;
};

// One round of the rank consensus checker, which all-reduces over a
// dedicated group: every other rank sends rank 0 its pending event count and
// then the digest of the events it drained; rank 0 answers with the minimum
// count, then with whether every digest matched.
struct RankConsensus {
  std::int64_t rank = 0;
  std::uint64_t round = 0;
  std::uint64_t count = 0;
  std::string digest;
  bool agreed = true;

  bool operator==(const RankConsensus &) const = default;
};

enum class FinishReasonKind {
  Stop,
  Length,
  Abort,
  Error,
};

[[nodiscard]] std::string_view
finish_reason_name(FinishReasonKind kind) noexcept;

struct FinishReason {
  FinishReasonKind kind = FinishReasonKind::Stop;
  std::optional<std::uint32_t> matched_token_id;
  std::string message;
  std::optional<std::string> matched_str;  // FINISH_MATCHED_STR
  // FINISH_ABORT.status_code: the HTTP status of an abort (400 for a
  // request the scheduler refused).
  std::optional<std::uint32_t> status_code;
  std::optional<std::string> err_type;

  bool operator==(const FinishReason &) const = default;
};

struct RequestMetrics {
  std::uint64_t prompt_tokens = 0;
  std::uint64_t completion_tokens = 0;
  std::uint64_t cached_tokens = 0;
  double queue_seconds = 0.0;
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;
  double ttft_seconds = 0.0;
  double makespan_seconds = 0.0;
  std::int64_t request_slot = -1;
  std::uint64_t request_generation = 0;
  std::int64_t recurrent_state_slot = -1;
  // Speculative decoding (verify rounds, correct drafts and their histogram,
  // indexed by correct drafts per verify), and the drafts it proposed (verify
  // rounds x draft tokens per round).
  std::int64_t spec_verify_ct = 0;
  std::int64_t spec_num_correct_drafts = 0;
  std::int64_t spec_num_proposed_drafts = 0;
  std::vector<std::int64_t> spec_correct_drafts_histogram;

  std::uint64_t retraction_count = 0;

  std::uint64_t cached_tokens_device = 0;
  std::uint64_t cached_tokens_host = 0;
  // Cached-token details: the L3 tier and, while a storage backend is
  // attached, its class name (empty: no backend).
  std::uint64_t cached_tokens_storage = 0;
  std::string storage_backend;

  bool operator==(const RequestMetrics &) const = default;
};

[[nodiscard]] std::string_view
runtime_forward_mode_name(ForwardMode mode) noexcept;

// Typed process-runtime observability attached to each scheduler epoch. These
// are rank-zero values after rank consensus, not an untyped diagnostics map.
struct RuntimeMetrics {
  std::uint64_t scheduler_epochs = 0;
  std::uint64_t max_batch_size = 0;
  std::uint64_t mixed_batch_size = 0;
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
  ForwardMode forward_mode = ForwardMode::IDLE;
  std::uint64_t request_pool_capacity = 0;
  std::uint64_t request_pool_available = 0;
  std::uint64_t request_mapping_entries = 0;
  bool request_mapping_cleared = true;
  std::int64_t kv_page_size = 0;
  std::int64_t kv_page_count = 0;
  std::int64_t kv_available_pages = 0;
  std::uint64_t kv_page_table_entries = 0;
  bool kv_page_table_cleared = true;
  std::int64_t mamba_state_capacity = 0;
  std::int64_t mamba_state_available = 0;
  bool mamba_state_cleared = true;
  std::uint64_t prefix_cache_hits = 0;
  std::uint64_t prefix_snapshots_inserted = 0;
  std::int64_t radix_cached_tokens = 0;
  std::uint64_t radix_snapshot_count = 0;
  std::uint64_t radix_splits = 0;
  std::uint64_t radix_evictions = 0;
  std::uint64_t radix_lock_count = 0;
  bool radix_locks_cleared = true;
  std::uint64_t request_slots_high_watermark = 0;
  std::uint64_t kv_pages_high_watermark = 0;
  std::uint64_t kv_tokens_high_watermark = 0;
  std::uint64_t recurrent_slots_high_watermark = 0;
  std::uint64_t radix_locks_high_watermark = 0;
  std::uint64_t radix_snapshots_high_watermark = 0;
  double scheduling_seconds = 0.0;
  double model_seconds = 0.0;
  // cuda_graph_nodes is the rank-zero worker's per-rank graph node count. It
  // is deliberately not summed across the TP group.
  bool cuda_graph_used = false;
  bool cuda_graph_used_this_epoch = false;
  bool cuda_graph_captured_this_epoch = false;
  std::uint64_t cuda_graph_nodes = 0;
  std::uint64_t cuda_graph_capture_count = 0;
  std::uint64_t cuda_graph_replay_count = 0;
  bool concurrent_batch_cuda_graph_used = false;
  bool flashinfer_allreduce_enabled = false;
  std::uint64_t flashinfer_allreduce_calls = 0;

  bool operator==(const RuntimeMetrics &) const = default;
};

// Per-request fields are deliberately parallel arrays. A null finish reason
// denotes an incremental streaming chunk.
struct BatchTokenIDOutput {
  struct TokenLogprob {
    std::uint32_t token_id = 0;
    double logprob = 0.0;
    std::vector<std::uint32_t> top_token_ids;
    std::vector<double> top_logprobs;

    bool operator==(const TokenLogprob &) const = default;
  };
  // A prompt token's logprob: the first returned position has none.
  struct InputTokenLogprob {
    std::uint32_t token_id = 0;
    std::optional<double> logprob;
    std::vector<std::uint32_t> top_token_ids;
    std::vector<double> top_logprobs;

    bool operator==(const InputTokenLogprob &) const = default;
  };
  std::vector<std::string> request_ids;
  std::vector<std::vector<std::uint32_t>> output_token_ids;
  std::vector<std::vector<TokenLogprob>> output_logprobs;
  std::vector<std::optional<FinishReason>> finish_reasons;
  std::vector<RequestMetrics> metrics;
  std::uint64_t plan_epoch = 0;
  std::string plan_digest;
  std::string result_digest;
  RuntimeMetrics runtime_metrics;
  // Prompt logprobs from logprob_start_len (input_token_logprobs_val/_idx
  // and input_top_logprobs), per request, in the first output after its
  // prefill; empty rows otherwise, or no rows at all when none of the batch's
  // requests carries any.
  std::vector<std::vector<InputTokenLogprob>> input_logprobs;

  // Each output frame comes from one attention shard leader.
  std::optional<std::int64_t> dp_rank;

  bool operator==(const BatchTokenIDOutput &) const = default;
};

struct WorkerError {
  std::optional<std::string> request_id;
  std::string message;
  bool fatal = true;
  std::uint64_t plan_epoch = 0;
  std::string plan_digest;

  bool operator==(const WorkerError &) const = default;
};

using Message =
    std::variant<Ready, TokenizedGenerateReqInput, BatchTokenizedGenerateReqInput, AbortReq, SchedulerStep,
                 AllreduceIpcHandles, AllreduceIpcStatus, RankConsensus,
                 BatchTokenIDOutput, WorkerError, Shutdown, FlushCacheReqInput,
                 FlushCacheReqOutput, ExternalCorpusReqInput, ExternalCorpusReqOutput,
                 HiCacheStorageReqInput, HiCacheStorageReqOutput>;

[[nodiscard]] MessageKind message_kind(const Message &message) noexcept;

class ProtocolError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

void validate(const SamplingParameters &parameters);
void validate(const Ready &ready);
void validate(const TokenizedGenerateReqInput &request);
void validate(const BatchTokenizedGenerateReqInput &request);
void validate(const AbortReq &request);
void validate(const FlushCacheReqInput &request);
void validate(const FlushCacheReqOutput &output);
void validate(const ExternalCorpusReqInput &request);
void validate(const ExternalCorpusReqOutput &output);
void validate(const HiCacheStorageReqInput &request);
void validate(const HiCacheStorageReqOutput &output);
void validate(const SchedulerStep &step);
void validate(const AllreduceIpcHandles &handles);
void validate(const AllreduceIpcStatus &status);
void validate(const RankConsensus &round);
void validate(const FinishReason &reason);
void validate(const RequestMetrics &metrics);
void validate(const RuntimeMetrics &metrics);
void validate(const BatchTokenIDOutput &output);
void validate(const WorkerError &error);
void validate(const Shutdown &shutdown);
void validate(const Message &message);

[[nodiscard]] std::vector<std::byte> encode(const Message &message);
[[nodiscard]] Message decode(std::span<const std::byte> bytes);

// Owns the filesystem name backing an ipc:// endpoint. Cleanup is performed
// only by the process that created the object, which makes it safe across fork.
class IpcEndpoint final {
public:
  [[nodiscard]] static IpcEndpoint
  unique(std::string_view prefix = "qvac-grid-scheduler");

  explicit IpcEndpoint(std::filesystem::path path, bool cleanup = true);
  ~IpcEndpoint();

  IpcEndpoint(const IpcEndpoint &) = delete;
  IpcEndpoint &operator=(const IpcEndpoint &) = delete;
  IpcEndpoint(IpcEndpoint &&other) noexcept;
  IpcEndpoint &operator=(IpcEndpoint &&other) noexcept;

  [[nodiscard]] const std::filesystem::path &path() const noexcept {
    return path_;
  }
  [[nodiscard]] const std::string &endpoint() const noexcept {
    return endpoint_;
  }
  void cleanup() noexcept;

private:
  std::filesystem::path path_;
  std::string endpoint_;
  std::int64_t owner_process_id_ = 0;
  bool cleanup_enabled_ = false;
};

enum class SocketType {
  Push,
  Pull,
};

class Context final {
public:
  Context();
  ~Context();

  Context(const Context &) = delete;
  Context &operator=(const Context &) = delete;
  Context(Context &&) = delete;
  Context &operator=(Context &&) = delete;

  [[nodiscard]] void *native_handle() const noexcept { return context_; }

private:
  void *context_ = nullptr;
};

class Socket final {
public:
  Socket(Context &context, SocketType type);
  ~Socket();

  Socket(const Socket &) = delete;
  Socket &operator=(const Socket &) = delete;
  Socket(Socket &&other) noexcept;
  Socket &operator=(Socket &&other) noexcept;

  void bind(std::string_view endpoint);
  void connect(std::string_view endpoint);

  void send(const Message &message);
  [[nodiscard]] bool try_send(const Message &message);
  // Reuse one immutable encoding across followers/retries. The bytes must
  // remain alive until this call returns; multipart framing is unchanged.
  [[nodiscard]] bool try_send_encoded(std::span<const std::byte> bytes);
  [[nodiscard]] Message receive();
  [[nodiscard]] std::optional<Message> try_receive();
  [[nodiscard]] bool poll(std::chrono::milliseconds timeout) const;

  // Exposed for protocol conformance tests and version negotiation. Each call
  // send_bytes sends one bounded frame. receive_bytes reconstructs a logical
  // message; typed multimodal messages may use bounded multipart frames.
  [[nodiscard]] bool send_bytes(std::span<const std::byte> bytes,
                                bool nonblocking = false);
  [[nodiscard]] std::optional<std::vector<std::byte>>
  receive_bytes(bool nonblocking = false);

  [[nodiscard]] SocketType type() const noexcept { return type_; }
  [[nodiscard]] void *native_handle() const noexcept { return socket_; }

private:
  bool send_encoded(std::span<const std::byte> bytes,bool nonblocking);
  void close() noexcept;

  void *socket_ = nullptr;
  SocketType type_ = SocketType::Pull;
};

} // namespace qvac_grid::scheduler_ipc
