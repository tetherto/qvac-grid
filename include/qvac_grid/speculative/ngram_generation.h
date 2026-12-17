#pragma once

#include "qvac_grid/model_executor/model_runner_output.h"
#include "qvac_grid/speculative/eagle_sample.h"
#include "qvac_grid/speculative/ngram_verify.h"
#include "qvac_grid/speculative/ngram_worker.h"
#include "qvac_grid/speculative/base_spec_worker.h"

#include <functional>

namespace qvac_grid {
class ModelRunner;
// The target TpModelWorker's forward_batch_generation result. Ordinary extend
// includes its sampled token; target verify leaves sampling to eagle_sample.
struct NgramTargetResult {
  ModelRunnerOutput output;
  at::Tensor next_token_ids;
  std::shared_ptr<Sampler::Pending> sample;
};

// Bind to the existing target worker/runner and pool utilities, never a draft
// ModelRunner. These are the call boundaries of the free speculative utility
// functions NGRAMWorker uses. A serving adapter must supply all hooks.
struct NgramTargetHooks {
  std::function<NgramTargetResult(ForwardBatch&, bool is_verify,
      const SamplingBatchInfo*)> forward;
  std::function<void(ForwardBatch&)> prepare_mamba_track;
  std::function<void(ForwardBatch&, const at::Tensor& accept_lens,
      const at::Tensor& accept_index, std::int64_t width)> commit_mamba_states;
  std::function<void(ForwardBatch&, const at::Tensor& accept_index,
      const at::Tensor& num_correct_drafts)> move_accept_tokens;
  std::function<void(ForwardBatch&, ModelRunnerOutput&, const at::Tensor& predict,
      const at::Tensor& accept_index, const SamplingBatchInfo*)> compute_logprobs;
  SpeculativeAcceptanceSync sync_acceptance;
};

struct NgramGenerationBatch {
  ForwardBatch& forward;
  std::span<const NgramRequestView> requests;
  // Already filtered/merged into this batch's row order.
  const NgramVerifyInput* previous = nullptr;
  const SamplingBatchInfo* sampling = nullptr;
  std::function<void()> grammar_barrier;
};
struct NgramGenerationResult {
  ModelRunnerOutput output;
  at::Tensor next_token_ids, accept_lens, new_seq_lens;
  std::shared_ptr<Sampler::Pending> sample;
  NgramVerifyInput next_draft_input;
  std::int64_t speculative_num_draft_tokens = 0;
};

// Owns corpus and proposal/acceptance buffers; borrows the existing target's
// request table, sampler and hooks. Scheduler selection and target
// attention/graph bindings are separate from this algorithm's forward
// lifecycle.
class NGRAMWorker final : public BaseSpecWorker {
 public:
  NGRAMWorker(const struct ServerArgs&, std::unique_ptr<TpModelWorker>);
  NGRAMWorker(NgramCorpusOptions, const PackageKernels&, const at::Device&,
      std::int64_t max_batch_size, at::Tensor req_to_token, Sampler*, NgramTargetHooks);
  // Production binding: the existing target supplies execution and every pool.
  NGRAMWorker(NgramCorpusOptions, ModelRunner&, bool enable_mamba_extra_buffer,
              std::int64_t mamba_track_interval);
  ~NGRAMWorker();
  NGRAMWorker(const NGRAMWorker&) = delete;
  NGRAMWorker& operator=(const NGRAMWorker&) = delete;
  [[nodiscard]] NgramGenerationResult forward_batch_generation(
      NgramGenerationBatch, const std::function<void(const at::Tensor&)>& on_publish = {});
  void clear_cache_pool();
  [[nodiscard]] NgramCorpus& corpus() noexcept;
  [[nodiscard]] std::size_t add_external_corpus(const std::string&, const std::vector<NgramTokens>&);
  void commit_corpus_load(const std::string&, std::size_t);
  void remove_external_corpus(const std::string&);
  [[nodiscard]] std::map<std::string, std::int64_t> list_external_corpora();
  const Info& info() const noexcept override;
  bool needs_speculative_request_context() const noexcept override { return true; }
  std::optional<SpeculativeStep> launch_speculative_batch(std::span<const SpeculativeRequestView>,
      std::size_t, std::span<const std::int64_t>, std::int64_t, const SamplingBatchInfo*,
      const std::function<void()>&) override;
  std::optional<SpeculativeStep> launch_speculative_step(std::span<const std::int64_t>,
      std::size_t, std::span<const std::int64_t>, std::int64_t) override;
  std::vector<SpeculativeModelOutput> peek_speculative_step(const SpeculativeStep&,
      std::span<const SpeculativeDecodeRequest>) override;
  std::vector<SpeculativeModelOutput> collect_speculative_step(const SpeculativeStep&,
      std::span<const SpeculativeDecodeRequest>) override;
  std::int64_t max_speculative_step_batch() const override;
  std::vector<SpeculativeModelOutput> speculative_decode_greedy_batch(
      std::span<const SpeculativeDecodeRequest>, std::size_t,
      std::span<const std::int64_t>, std::int64_t) override;
  void extend_speculative_sequence(std::int64_t, std::int64_t, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, const at::Tensor&, bool) override;
  void extend_speculative_batch(std::span<const SpeculativePrefillRequest>) override;
  void end_speculative_sequence(std::int64_t) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  struct Serving;
  std::shared_ptr<Serving> serving_;
};
}  // namespace qvac_grid
