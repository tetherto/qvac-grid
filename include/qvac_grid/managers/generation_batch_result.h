#pragma once

#include "qvac_grid/model_executor/model_runner_output.h"
#include "qvac_grid/speculative/spec_info.h"
#include "qvac_grid/managers/async_d2h_copy_worker.h"

namespace qvac_grid {
class FutureMap;
struct ScheduleBatch;
// The device-side generation result shared by the worker and scheduler.
// ModelRunnerOutput retains the existing logits/forward receipt; pending_sample
// retains native async sample lifetime. Tensor storage is borrowed until the
// scheduler collects the result.
struct GenerationBatchResult {
  ModelRunnerOutput target_output;
  at::Tensor next_token_ids, accept_lens, new_seq_lens;
  at::Tensor block_accept_lens, cap_lens;
  std::shared_ptr<SpecInput> next_draft_input;
  bool can_run_cuda_graph = false;
  std::optional<std::int64_t> speculative_num_draft_tokens;
  std::optional<std::int64_t> speculative_output_stride;
  std::int64_t num_non_draft_tokens_per_req = 1;
  std::int64_t num_correct_drafts = 0, num_block_accept_tokens = 0, num_cap_tokens = 0;
  std::optional<std::vector<std::int64_t>> num_correct_drafts_per_req_cpu;
  bool grammar_advanced = false;
  std::optional<std::vector<std::optional<std::vector<std::int64_t>>>> grammar_retained_tokens;
  std::unique_ptr<Sampler::Pending> pending_sample;
  // copy_result_to_cpu owns stream ordering. copy_to_cpu runs on that current
  // stream (or the existing CC copy worker's stream).
  std::unique_ptr<at::cuda::CUDAEvent> copy_done;
  std::shared_ptr<HostCopyDone> host_copy_done;
  void copy_to_cpu(bool return_hidden_states = true);
  void synchronize_copy() const;
};

// Streams/worker are scheduler-owned and must outlive submission. A queued
// callback retains its result. A null worker means asynchronous CC copying is
// disabled.
void copy_result_to_cpu(std::shared_ptr<GenerationBatchResult> result,
    c10::cuda::CUDAStream forward_stream, c10::cuda::CUDAStream copy_stream,
    AsyncD2HCopyWorker* async_d2h_worker, bool return_hidden_states, bool is_dspark);

// Forward isolation for speculative generation. Batches separate host
// scheduling fields from prepared device fields; restore both after the worker,
// also on failure. SamplingBatchInfo already stores frozen penalties without an
// orchestrator: its copy shares the tensor storage. Overlap callers lend
// record_batch_in_overlap to retain the substituted views for two iterations.
// Synchronous callers leave it empty.
using SpeculativeForward = std::function<GenerationBatchResult(
    ScheduleBatch&, ForwardBatch&, const SamplingBatchInfo&)>;
using RecordForwardBatch = std::function<void(
    const ScheduleBatch&, const ForwardBatch&, const SamplingBatchInfo&)>;
GenerationBatchResult isolated_speculative_forward(ScheduleBatch&, ForwardBatch&,
    const SamplingBatchInfo&, const SpeculativeForward&,
    const RecordForwardBatch& record_batch_in_overlap = {});

// The PP1 speculative result handoff, after forward isolation restores the
// scheduling batch. All services are borrowed; future_map selects overlap,
// nullptr selects synchronous execution.
struct SpeculativeResultHandoff {
  FutureMap* future_map = nullptr;
  std::optional<c10::cuda::CUDAStream> forward_stream, copy_stream;
  AsyncD2HCopyWorker* async_d2h_worker = nullptr;
  bool return_hidden_states = false, is_dspark = false;
  bool needs_cpu_seq_lens = true;
  std::function<void()> update_cache;
};
void handoff_speculative_result(ScheduleBatch&, ForwardBatch&,
    std::shared_ptr<GenerationBatchResult>, const SpeculativeResultHandoff&);
}  // namespace qvac_grid
