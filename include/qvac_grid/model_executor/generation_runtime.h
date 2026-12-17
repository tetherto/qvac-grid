#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "qvac_grid/managers/io_struct.h"
#include "qvac_grid/managers/external_corpus_io.h"
#include "qvac_grid/managers/hicache_storage_io.h"
#include "qvac_grid/managers/ingress_activity.h"
#include "qvac_grid/managers/load_snapshot.h"
#include "qvac_grid/model_executor/model_adapter.h"
#include "qvac_grid/distributed/parallel_config.h"

namespace qvac_grid {

// Architecture-neutral serving boundary. Implementations own their scheduler
// and worker processes, while HTTP and other frontends consume only this API.
class GenerationRuntime {
public:
  virtual ~GenerationRuntime() = default;
  [[nodiscard]] virtual std::string prometheus_metrics() const { return {}; }
  // One snapshot per scheduler, in attention DP rank order (a single one
  // without attention DP).
  [[nodiscard]] virtual std::vector<LoadSnapshot> get_loads() const {
    throw std::runtime_error("load snapshots are not supported by this runtime");
  }
  [[nodiscard]] virtual GenerationResult
  generate(std::string_view prompt, std::uint32_t max_new_tokens,
           SamplingParameters sampling = {}) = 0;
  [[nodiscard]] virtual RequestId submit_token_ids(GenerationRequest request) = 0;
  // Publish one frontend batch before the scheduler can admit any of its rows.
  // This does not override normal scheduling, chunking or capacity limits.
  [[nodiscard]] virtual std::vector<RequestId>
  submit_token_ids_batch(std::vector<GenerationRequest> requests) = 0;
  [[nodiscard]] virtual bool cancel(std::string_view request_id) = 0;
  // An empty rid alone is a no-op; abort_all is a scheduler message, covering
  // waiting, grammar and running requests.
  virtual void abort_request(std::string_view rid, bool abort_all) {
    if (abort_all) throw std::invalid_argument("abort_all is not supported by this runtime");
    if (!rid.empty()) (void)cancel(rid);
  }
  [[nodiscard]] virtual std::optional<GenerationEvent>
  wait_event(std::chrono::milliseconds timeout) = 0;
  [[nodiscard]] virtual GenerationResult wait(std::string_view request_id) = 0;
  [[nodiscard]] virtual std::vector<GenerationResult>
  generate_batch(std::vector<GenerationRequest> requests) = 0;
  [[nodiscard]] virtual bool healthy() const noexcept { return true; }
  [[nodiscard]] virtual bool ready() const noexcept { return healthy(); }
  [[nodiscard]] virtual bool generation_healthy(
      std::chrono::milliseconds timeout) {
    (void)timeout;
    return ready();
  }
  [[nodiscard]] virtual std::string failure_reason() const { return {}; }
  // True when the runtime computes prompt logprobs (logprob_start_len >= 0).
  [[nodiscard]] virtual bool supports_input_logprobs() const noexcept { return false; }
  // Fill in the server arguments this runtime resolves (memory and attention
  // defaults, sampling backend, random seed); /server_info reports the
  // result.
  virtual void publish_resolved_server_args(ServerArgs& args) const { (void)args; }
  // Reset the prefix cache and memory pools once no request is waiting or
  // running; with timeout_s > 0, wait up to that long for the scheduler to go
  // idle. nullopt = the runtime has no flush.
  [[nodiscard]] virtual std::optional<FlushCacheResult> flush_cache(double timeout_s) {
    (void)timeout_s;
    return std::nullopt;
  }
  [[nodiscard]] virtual AddExternalCorpusReqOutput add_external_corpus(AddExternalCorpusReqInput) {
    return {false, "", "Ngram speculative decoding is not enabled."};
  }
  [[nodiscard]] virtual RemoveExternalCorpusReqOutput remove_external_corpus(std::string) {
    return {false, "Ngram speculative decoding is not enabled."};
  }
  [[nodiscard]] virtual ListExternalCorporaReqOutput list_external_corpora() {
    return {false, {}, "Ngram speculative decoding is not enabled."};
  }
  // Attaches, detaches or clears the HiCache storage backend: every scheduler
  // applies it at the same step (rank 0 answers).
  [[nodiscard]] virtual HiCacheStorageReqOutput hicache_storage(HiCacheStorageReqInput req) {
    return {std::move(req.request_id), false, "Hierarchical cache is not enabled."};
  }
  // True when max_new_tokens == 0 runs a prefill-only request, which n > 1
  // uses to cache the shared prompt first.
  [[nodiscard]] virtual bool supports_prefill_only() const noexcept { return false; }
  // True when the scheduler finishes a request on sampling.stop_strs and
  // reports the match in the finish reason. Otherwise the frontend matches
  // stop strings in the text and cancels the request.
  [[nodiscard]] virtual bool evaluates_stop_strings() const noexcept { return false; }
  // Where the frontend counts the requests it is still reading; null when the
  // scheduler does not look.
  [[nodiscard]] virtual std::shared_ptr<IngressActivity> ingress_activity() const { return nullptr; }
};

struct GenerationRuntimeInstance {
  std::string architecture;
  std::unique_ptr<GenerationRuntime> runtime;
};

// The registry architecture the checkpoint resolves to (config.json
// `architectures` through the model registry), without loading weights, so a
// frontend can validate model-specific options before the load.
[[nodiscard]] std::string
resolve_architecture(const std::filesystem::path &model_directory,
                     const std::filesystem::path &artifact_directory);

// Complete CUDA-free preflight followed by model-family construction. This is
// the only production entry point used by serving frontends.
[[nodiscard]] GenerationRuntimeInstance
make_generation_runtime(const ModelRuntimeContext &context);

} // namespace qvac_grid
