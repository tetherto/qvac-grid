#pragma once
#include "qvac_grid/managers/load_snapshot.h"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "qvac_grid/model_loader/generation_config.h"
#include "qvac_grid/managers/io_struct.h"
#include "qvac_grid/managers/schedule_arguments.h"
#include "qvac_grid/models/qwen4_exp/qwen_decoder_layer.h"

namespace qvac_grid {

struct ServerArgs;

// Source-compatible names retained for the existing Qwen implementation and
// external users. The serving protocol is model-independent; model family
// names must not leak into scheduler or HTTP interfaces.
using QwenSamplingParameters = SamplingParameters;
using QwenRequestId = RequestId;
using QwenFinishReasonKind = GenerationFinishReasonKind;
using QwenFinishReason = GenerationFinishReason;
using QwenGenerationRequest = GenerationRequest;
using QwenGenerationEvent = GenerationEvent;
using QwenGenerationResult = GenerationResult;

// Python-free process runtime. Each CUDA rank runs in a fresh worker executable
// image. Public calls are thread-safe; one dispatcher owns the parent output
// socket and preserves scheduler event ordering.
class QwenGeneration final {
public:
  QwenGeneration(const std::filesystem::path &model_directory,
                 QwenKernelArtifacts artifacts,
                 std::vector<int> devices = {0, 1},
                 std::int64_t max_sequence_length = 2052,
                 std::int64_t layer_limit = 0,
                 bool deterministic_inference = false,
                 // --random-seed (drawn at random when unset) and
                 // --sampling-backend (empty: the default) for the shared
                 // Sampler on every rank.
                 std::optional<std::uint64_t> random_seed = std::nullopt,
                 std::string sampling_backend = {},
                 // The server's scheduling arguments for every rank.
                 ScheduleArguments schedule = {},
                 // --mamba-full-memory-ratio (default 0.9).
                 double mamba_full_memory_ratio = 0.9,
                 // --enable-torch-symm-mem, and --max-running-requests as
                 // given (the logits gatherer's sizing).
                 bool enable_torch_symm_mem = false,
                 std::optional<std::size_t> requested_max_running_requests = std::nullopt,
                 std::shared_ptr<const ServerArgs> server_args = {});
  ~QwenGeneration();

  QwenGeneration(const QwenGeneration &) = delete;
  QwenGeneration &operator=(const QwenGeneration &) = delete;

  [[nodiscard]] QwenGenerationResult
  generate(std::string_view prompt, std::uint32_t max_new_tokens,
           QwenSamplingParameters sampling = {});

  // Exact-token entry point used by serving integrations and reproducible
  // benchmarks. It avoids tokenizer-dependent prompt-length drift.
  [[nodiscard]] QwenGenerationResult
  generate_token_ids(std::vector<std::uint32_t> prompt_token_ids,
                     std::uint32_t max_new_tokens,
                     QwenSamplingParameters sampling = {});

  // Explicit asynchronous serving API. An empty request ID is replaced with a
  // process-local stable ID. Duplicate nonempty IDs are rejected.
  [[nodiscard]] QwenRequestId submit_token_ids(QwenGenerationRequest request);
  [[nodiscard]] std::vector<QwenRequestId> submit_token_ids_batch(
      std::vector<QwenGenerationRequest> requests);
  [[nodiscard]] QwenRequestId submit_token_ids(
      std::vector<std::uint32_t> prompt_token_ids, std::uint32_t max_new_tokens,
      QwenSamplingParameters sampling = {}, QwenRequestId request_id = {});

  // Targeted cancellation is idempotent. disconnect() is the serving-layer
  // alias used when a client disappears.
  [[nodiscard]] bool abort(std::string_view request_id);
  void abort_request(std::string_view rid, bool abort_all);
  [[nodiscard]] bool cancel(std::string_view request_id);
  [[nodiscard]] bool disconnect(std::string_view request_id);

  [[nodiscard]] std::optional<QwenGenerationEvent> poll_event();
  [[nodiscard]] std::optional<QwenGenerationEvent>
  wait_event(std::chrono::milliseconds timeout);
  [[nodiscard]] QwenGenerationResult wait(std::string_view request_id);

  // All requests are submitted before the first wait, allowing the scheduler
  // to observe and execute them concurrently.
  [[nodiscard]] std::vector<QwenGenerationResult>
  generate_batch(std::vector<QwenGenerationRequest> requests);

  [[nodiscard]] std::vector<LoadSnapshot> get_loads() const;
  [[nodiscard]] std::string prometheus_metrics() const;
  [[nodiscard]] std::size_t worker_count() const noexcept;
  [[nodiscard]] std::vector<std::int64_t> worker_process_ids() const;
  [[nodiscard]] bool spawned_before_cuda() const noexcept;
  [[nodiscard]] bool workers_python_free() const noexcept;
  // The ranks' model workers compute prompt logprobs (logprob_start_len).
  [[nodiscard]] bool supports_input_logprobs() const noexcept;
  // SchedulerEngine::publish_resolved_server_args.
  void publish_resolved_server_args(ServerArgs& args) const;
  // Flushes the cache through SchedulerProcessGroup::flush_cache.
  [[nodiscard]] FlushCacheResult flush_cache(double timeout_s);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace qvac_grid
