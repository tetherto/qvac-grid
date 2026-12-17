#pragma once

#include "qvac_grid/entrypoints/server_args.h"

// The engine side of the scheduler processes: it registers requests,
// sends them to rank 0 as TokenizedGenerateReqInput, routes rank 0's outputs
// to their requests and answers flush_cache. Every model served by
// SchedulerLoop scheduler processes uses it; a model supplies its rank-worker
// arguments and the sizes its results report.

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "qvac_grid/model_executor/generation_runtime.h"
#include "qvac_grid/managers/io_struct.h"
#include "qvac_grid/managers/schedule_arguments.h"
#include "qvac_grid/distributed/parallel_config.h"

namespace qvac_grid {

class SchedulerEngine final {
public:
  struct Options {
    // generation_config.json, the tokenizer (stop strings) and the empty
    // prompt's token.
    std::filesystem::path model_directory;
    // The architecture the rank workers run, from the model registry.
    std::string architecture;
    ParallelConfig parallel_config;
    // The complete resolved server arguments, identical on every rank.
    ServerArgs server_args;
    bool deterministic_inference = false;
    // --random-seed; drawn at random in [0, 2^30] when unset.
    std::optional<std::uint64_t> random_seed;
    // --sampling-backend (empty: the default).
    std::string sampling_backend;
    ScheduleArguments schedule;
    // !--disable-radix-cache: requests may use the prefix cache.
    bool radix_cache = true;
    // Prefix of the IDs given to requests submitted without one.
    std::string request_id_prefix = "req";
    // The sizes a request's result reports before its first output
    // (request pool, KV pages, recurrent slots).
    GenerationResult initial_result;
    std::chrono::milliseconds consensus_timeout{30000};
    std::chrono::milliseconds startup_timeout{120000};
  };

  // Spawns the scheduler processes and returns once every rank is ready.
  explicit SchedulerEngine(Options options);
  ~SchedulerEngine();

  SchedulerEngine(const SchedulerEngine &) = delete;
  SchedulerEngine &operator=(const SchedulerEngine &) = delete;

  // An empty request ID is replaced with a process-local one; duplicate
  // IDs are rejected. Thread-safe.
  [[nodiscard]] RequestId submit(GenerationRequest request);
  // One ingress transaction (BatchTokenizedGenerateReqInput).
  [[nodiscard]] std::vector<RequestId> submit_batch(std::vector<GenerationRequest> requests);
  // abort_request: idempotent; false for an unknown request.
  [[nodiscard]] bool abort(std::string_view request_id);
  void abort_request(std::string_view rid, bool abort_all);
  [[nodiscard]] std::optional<GenerationEvent> wait_event(std::chrono::milliseconds timeout);
  [[nodiscard]] GenerationResult wait(std::string_view request_id);
  [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view prompt) const;

  // One snapshot per scheduler, in attention DP rank order.
  [[nodiscard]] std::vector<LoadSnapshot> get_loads() const;
  [[nodiscard]] std::shared_ptr<IngressActivity> ingress_activity() const;
  [[nodiscard]] std::string prometheus_metrics() const;
  [[nodiscard]] std::size_t worker_count() const noexcept;
  [[nodiscard]] std::vector<std::int64_t> process_ids() const;
  [[nodiscard]] bool supports_input_logprobs() const noexcept;
  void publish_resolved_server_args(ServerArgs& args) const;
  [[nodiscard]] FlushCacheResult flush_cache(double timeout_s);
  [[nodiscard]] AddExternalCorpusReqOutput add_external_corpus(AddExternalCorpusReqInput);
  [[nodiscard]] RemoveExternalCorpusReqOutput remove_external_corpus(std::string);
  [[nodiscard]] ListExternalCorporaReqOutput list_external_corpora();
  [[nodiscard]] HiCacheStorageReqOutput hicache_storage(HiCacheStorageReqInput);
  // No rank has failed and the processes are not shutting down.
  [[nodiscard]] bool healthy() const noexcept;
  [[nodiscard]] std::string failure_reason() const;
  // A one-token generation probe; healthy on any output within timeout.
  [[nodiscard]] bool generation_healthy(std::chrono::milliseconds timeout);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// The GenerationRuntime of a model served through a SchedulerEngine.
class SchedulerEngineRuntime final : public GenerationRuntime {
public:
  explicit SchedulerEngineRuntime(SchedulerEngine::Options options);
  [[nodiscard]] std::vector<LoadSnapshot> get_loads() const override { return engine_.get_loads(); }
  [[nodiscard]] std::shared_ptr<IngressActivity> ingress_activity() const override {
    return engine_.ingress_activity();
  }
  [[nodiscard]] std::string prometheus_metrics() const override { return engine_.prometheus_metrics(); }

  [[nodiscard]] GenerationResult generate(std::string_view prompt, std::uint32_t max_new_tokens,
                                          SamplingParameters sampling = {}) override;
  [[nodiscard]] RequestId submit_token_ids(GenerationRequest request) override;
  [[nodiscard]] std::vector<RequestId>
  submit_token_ids_batch(std::vector<GenerationRequest> requests) override;
  [[nodiscard]] bool cancel(std::string_view request_id) override;
  void abort_request(std::string_view rid, bool abort_all) override;
  [[nodiscard]] std::optional<GenerationEvent>
  wait_event(std::chrono::milliseconds timeout) override;
  [[nodiscard]] GenerationResult wait(std::string_view request_id) override;
  [[nodiscard]] std::vector<GenerationResult>
  generate_batch(std::vector<GenerationRequest> requests) override;
  [[nodiscard]] bool supports_input_logprobs() const noexcept override;
  void publish_resolved_server_args(ServerArgs& args) const override;
  [[nodiscard]] bool supports_prefill_only() const noexcept override { return true; }
  [[nodiscard]] std::optional<FlushCacheResult> flush_cache(double timeout_s) override;
  [[nodiscard]] AddExternalCorpusReqOutput add_external_corpus(AddExternalCorpusReqInput) override;
  [[nodiscard]] RemoveExternalCorpusReqOutput remove_external_corpus(std::string) override;
  [[nodiscard]] ListExternalCorporaReqOutput list_external_corpora() override;
  [[nodiscard]] HiCacheStorageReqOutput hicache_storage(HiCacheStorageReqInput) override;
  [[nodiscard]] bool healthy() const noexcept override;
  [[nodiscard]] std::string failure_reason() const override;
  [[nodiscard]] bool generation_healthy(std::chrono::milliseconds timeout) override;
  // SchedulerLoop finishes requests on their stop strings.
  [[nodiscard]] bool evaluates_stop_strings() const noexcept override { return true; }

private:
  SchedulerEngine engine_;
};

}  // namespace qvac_grid
