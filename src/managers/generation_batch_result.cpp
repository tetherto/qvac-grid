#include "qvac_grid/managers/generation_batch_result.h"
#include "qvac_grid/managers/overlap_utils.h"
#include "qvac_grid/scheduler/scheduler.h"
#include "qvac_grid/utils/device.h"
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>

namespace qvac_grid {
void GenerationBatchResult::copy_to_cpu(bool return_hidden_states) {
  // Native sampling already copied its logprob fields into pending_sample;
  // input logprobs are host vectors. Neither is copied a second time here.
  const auto device = next_token_ids.device();
  auto& hidden = target_output.logits_output.hidden_states;
  if (return_hidden_states && hidden.defined()) hidden = async_d2h(hidden);
  next_token_ids = async_d2h(next_token_ids);
  for (auto* tensor : {&accept_lens, &block_accept_lens, &cap_lens})
    if (tensor->defined()) *tensor = async_d2h(*tensor);
  // new_seq_lens and next_draft_input belong to the device relay, not the
  // host output processor. The sampler retains its independent copy fence.
  if (device.is_cuda()) {
    if (!copy_done) copy_done = std::make_unique<at::cuda::CUDAEvent>();
    copy_done->record(c10::cuda::getCurrentCUDAStream(device.index()));
  }
}

void GenerationBatchResult::synchronize_copy() const {
  if (host_copy_done) host_copy_done->synchronize();
  else if (copy_done) copy_done->synchronize();
}

void copy_result_to_cpu(std::shared_ptr<GenerationBatchResult> result,
    c10::cuda::CUDAStream forward_stream, c10::cuda::CUDAStream copy_stream,
    AsyncD2HCopyWorker* async_d2h_worker, bool return_hidden_states, bool is_dspark) {
  // This is a one-way dependency: forward never waits for the leaf copy
  // stream. AsyncD2HCopyWorker records readiness on this guarded copy stream.
  at::cuda::CUDAEvent produced;
  produced.record(forward_stream);
  produced.block(copy_stream);
  c10::cuda::CUDAStreamGuard guard(copy_stream);
  auto copy = [result, return_hidden_states] { result->copy_to_cpu(return_hidden_states); };
  if (!async_d2h_worker || return_hidden_states || is_dspark) {
    // These outputs can alias graph storage rewritten by the next replay:
    // issue their copies immediately, not on the async copy worker.
    copy();
  } else {
    result->host_copy_done = async_d2h_worker->submit(std::move(copy));
  }
}

void handoff_speculative_result(ScheduleBatch& batch, ForwardBatch& prepared,
    std::shared_ptr<GenerationBatchResult> result, const SpeculativeResultHandoff& services) {
  TORCH_CHECK(result && result->next_draft_input,
      "speculative result handoff requires the next draft input");
  const bool cuda = result->next_token_ids.is_cuda();
  if (services.future_map) {
    TORCH_CHECK(!cuda || (services.forward_stream && services.copy_stream),
        "overlap result handoff requires scheduler forward and copy streams");
    // Relay on the forward stream before issuing host readback. Do not install
    // future_indices until after copy submission: it is scheduler state.
    std::optional<c10::cuda::CUDAStreamGuard> guard;
    if (cuda) guard.emplace(*services.forward_stream);
    services.future_map->stash_bonus_tokens(prepared.req_pool_indices,
        *result->next_draft_input);
    if (cuda)
      copy_result_to_cpu(result, *services.forward_stream, *services.copy_stream,
          services.async_d2h_worker, services.return_hidden_states, services.is_dspark);
    else result->copy_to_cpu(services.return_hidden_states);
    batch.input_ids.clear();
    prepared.input_ids = at::Tensor{};
    batch.spec_info = result->next_draft_input;
    batch.spec_info->overlap_relay().future_indices = prepared.req_pool_indices;
    return;
  }

  batch.spec_info = result->next_draft_input;
  // Prefill returns the original tensor: avoid a needless device-to-host
  // synchronization. Decode replaces lengths before the scheduler cache hook.
  if (result->new_seq_lens.defined() &&
      !result->new_seq_lens.is_same(prepared.seq_lens)) {
    prepared.seq_lens = result->new_seq_lens;
    if (services.needs_cpu_seq_lens) {
      const auto host = result->new_seq_lens.to(at::kCPU, at::kLong).contiguous();
      std::vector<std::int64_t> lengths(host.numel());
      if (!lengths.empty())
        std::copy_n(host.data_ptr<std::int64_t>(), lengths.size(), lengths.begin());
      batch.seq_lens = lengths;
      prepared.seq_lens_cpu = std::move(lengths);
      prepared.seq_lens_sum = host.sum().item<std::int64_t>();
      batch.seq_lens_sum = prepared.seq_lens_sum;
    }
  }
  batch.input_ids.clear();
  prepared.input_ids = at::Tensor{};
  if (services.update_cache) services.update_cache();
  result->copy_to_cpu(services.return_hidden_states);
}

GenerationBatchResult isolated_speculative_forward(ScheduleBatch& batch,
    ForwardBatch& prepared, const SamplingBatchInfo& sampling,
    const SpeculativeForward& forward, const RecordForwardBatch& record) {
  auto batch_snapshot = batch;
  auto prepared_snapshot = prepared;
  auto forward_sampling = sampling;
  // Record after substituting sampling and before entering the worker. The
  // callback belongs to the scheduler; no stream or ring is created here.
  if (record) record(batch, prepared, forward_sampling);
  struct Restore {
    ScheduleBatch& batch;
    ForwardBatch& prepared;
    ScheduleBatch& batch_snapshot;
    ForwardBatch& prepared_snapshot;
    ~Restore() {
      batch = std::move(batch_snapshot);
      prepared = std::move(prepared_snapshot);
    }
  } restore{batch, prepared, batch_snapshot, prepared_snapshot};
  return forward(batch, prepared, forward_sampling);
}
}  // namespace qvac_grid
