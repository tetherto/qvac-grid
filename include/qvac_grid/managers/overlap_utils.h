#pragma once

#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/managers/async_d2h_copy_worker.h"
#include "qvac_grid/model_executor/model_runner_output.h"
#include <array>
#include <functional>
#include <memory>
#include <span>

namespace qvac_grid {
class AttentionBackend;

// Resolved once at overlap setup, before the FutureMap is constructed. Null
// backend slots are skipped; AttentionBackend's default true capability keeps
// undeclared backends on the host-mirror path.
bool decide_needs_cpu_seq_lens(std::span<AttentionBackend* const> attn_backends,
    bool enable_two_batch_overlap = false, bool is_ngram = false);

// Request-pool-indexed token/committed-length relay.
// Slot zero is the graph padding row. Serving reads/writes on the forward
// stream, independently of result collection on the host.
class FutureMap {
 public:
  FutureMap(const at::Device&, std::int64_t request_pool_size);
  // The speculative map needs a publish fence and (on CUDA) a private host
  // mirror. Existing token-only callers retain their allocation/stream setup.
  FutureMap(const at::Device&, std::int64_t request_pool_size,
            bool needs_cpu_seq_lens, int prepare_stream_priority = 0);
  ~FutureMap();
  void stash_bonus_tokens(const at::Tensor& indices, const at::Tensor& tokens);
  void publish(const at::Tensor& indices, const at::Tensor& new_seq_lens);
  struct SeqLens {
    at::Tensor seq_lens, seq_lens_cpu;
    std::optional<std::int64_t> seq_lens_sum;
  };
  // Undefined future indices mean no relay yet; return no replacement.
  // Device and CPU indices intentionally remain separate.
  std::optional<SeqLens> resolve_seq_lens_cpu(const at::Tensor& future_indices,
      std::span<const std::int64_t> req_pool_indices_cpu,
      bool stream_ordered = false);
  // Structural access to ScheduleBatch.spec_info. A missing input/handle
  // leaves bootstrap state unchanged. Resolution only updates the bonus;
  // seq_lens belongs to the batch, not draft_input.new_seq_lens.
  std::optional<SeqLens> resolve_seq_lens_cpu(SpecInput*,
      std::span<const std::int64_t> req_pool_indices_cpu,
      bool stream_ordered = false);
  void resolve_spec_extras(SpecInput*);
  // The relay's no-topk/no-hidden branch. The scheduler installs future_indices
  // on next_draft_input after forward isolation, not during this stash.
  void stash_bonus_tokens(const at::Tensor& indices, SpecInput& next_draft_input);
  at::Tensor output_tokens_buf;
  at::Tensor new_seq_lens_buf;
 private:
  bool needs_cpu_seq_lens_ = true;
  std::unique_ptr<at::cuda::CUDAEvent> publish_ready_;
  std::optional<c10::cuda::CUDAStream> fwd_prepare_d2h_stream_;
  at::Tensor new_seq_lens_cpu_pinned_;
};

// Host-known seeds enter through the same relay as uncollected device samples.
void resolve_forward_inputs(ForwardBatch&, FutureMap&,
                            std::span<const std::int64_t> seeds);

// One ordinary-decode launch/sample/collect lifecycle for every worker. Model
// callbacks only prepare model-owned metadata and execute its normal forward.
// A DecodeInput (a prefill's uncollected device sample) is stored into the
// FutureMap at its rows before resolution, like a prefill result. Under DP
// attention `mlp_sync` (the batch this launch synchronized) lends its global
// counts and votes to the step's ForwardBatch.
class OverlapDecodeRelay {
 public:
  using Forward = std::function<ModelRunnerOutput(ForwardBatch&)>;
  OverlapDecodeRelay(const at::Device&, std::int64_t request_pool_size, Sampler&);
  DecodeStep launch(std::span<const std::int64_t> slots,
                    std::span<const std::int64_t> positions,
                    std::span<const std::int64_t> seeds,
                    std::span<const std::int64_t> tracks,
                    const SamplingBatchInfo*, const Forward&,
                    const DecodeInput* input = nullptr,
                    const ScheduleBatch* mlp_sync = nullptr);
  void sample(DecodeStep&, const SamplingBatchInfo&);
  std::vector<SampledToken> collect(DecodeStep&);
 private:
  struct Buffer {
    at::Tensor host_metadata, metadata, host_tokens;
    at::cuda::CUDAEvent ready;
    bool busy = false;
    std::size_t ticket = 0;
  };
  Buffer& buffer(const DecodeStep&);
  at::Device device_;
  std::int64_t capacity_;
  Sampler& sampler_;
  // Set under Confidential Computing, where the result readback would block the
  // overlap thread at issue.
  std::unique_ptr<AsyncD2HCopyWorker> async_d2h_worker_;
  FutureMap future_map_;
  std::array<Buffer, 2> buffers_;
  std::size_t next_ticket_ = 0;
};
} // namespace qvac_grid
