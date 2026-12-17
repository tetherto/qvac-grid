#include "qvac_grid/speculative/target_runtime.h"

#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/speculative/spec_utils.h"

#include <algorithm>
#include <limits>

namespace qvac_grid {
namespace {
// compute_spec_logprobs after the gather: logits [bs * width, vocab] and the
// output tokens they score, in row order.
void spec_logprobs_from_rows(ModelRunnerOutput& result, at::Tensor logits,
    const at::Tensor& tokens, std::int64_t bs, std::int64_t width,
    const SamplingBatchInfo* sampling, std::int64_t top_k, const PackageKernels* kernels) {
  auto& output = result.logits_output;
  TORCH_CHECK(!sampling || sampling->size() == bs,
      "speculative logprobs sampling rows differ from the target batch");
  if (sampling && !sampling->is_all_greedy)
    logits = logits / sampling->temperatures.repeat_interleave(width, 0);
  auto logprobs = batch_invariant::log_softmax(logits, -1, kernels);
  logprobs.clamp_min_(std::numeric_limits<float>::lowest());
  output.next_token_logprobs = logprobs.gather(1, tokens.to(at::kLong).view({-1, 1}))
      .view({bs, width});
  if (top_k > 0) {
    const auto [values, indices] = logprobs.topk(top_k, -1);
    output.next_token_top_logprobs_val = values.view({bs, width, top_k});
    output.next_token_top_logprobs_idx = indices.view({bs, width, top_k});
  }
}
}  // namespace

void compute_spec_logprobs(ModelRunnerOutput& result, const at::Tensor& predict,
    const at::Tensor& accept_index, const SamplingBatchInfo* sampling,
    std::int64_t top_k, const PackageKernels* kernels) {
  TORCH_CHECK(accept_index.dim() == 2, "speculative logprobs require acceptance rows");
  const auto index = accept_index.to(at::kLong).flatten();
  // Indexing deliberately preserves -1 for unused padded output rows.
  spec_logprobs_from_rows(result, result.logits_output.next_token_logits.index({index}),
      predict.flatten().index({index}), accept_index.size(0), accept_index.size(1),
      sampling, top_k, kernels);
}

void compute_spec_logprobs(ModelRunnerOutput& result, const at::Tensor& predict,
    std::int64_t chain_stride, const SamplingBatchInfo* sampling,
    std::int64_t top_k, const PackageKernels* kernels) {
  const auto& logits = result.logits_output.next_token_logits;
  // The layout contract the identity gather rests on.
  TORCH_CHECK(chain_stride > 0 && logits.dim() == 2 && logits.size(0) % chain_stride == 0 &&
      predict.numel() == logits.size(0),
      "chain layout expects one logits row per output token, batch * stride rows");
  spec_logprobs_from_rows(result, logits, predict.flatten(), logits.size(0) / chain_stride,
      chain_stride, sampling, top_k, kernels);
}

NgramTargetHooks bind_ngram_target_runtime(ModelRunner& runner,
    bool enable_mamba_extra_buffer, std::int64_t mamba_track_interval) {
  NgramTargetHooks hooks;
  hooks.prepare_mamba_track = [&runner, enable_mamba_extra_buffer](ForwardBatch& f) {
    // ForwardStateSlots: resolve once before launch, retain until both commit
    // hooks finish. Request mappings may change after the target forward.
    if (std::any_of(runner.state_pools().begin(), runner.state_pools().end(),
                    [](const auto& pool) { return pool->speculative_reserved(); }))
      f.mamba_cache_indices = runner.recurrent_state_indices(f.req_pool_indices).to(at::kInt);
    prepare_mamba_track_for_verify(f, f.mamba_track_indices, enable_mamba_extra_buffer);
  };
  hooks.forward = [&runner](ForwardBatch& f, bool verify, const SamplingBatchInfo* sampling) {
    NgramTargetResult result;
    result.output = runner.forward(f);
    if (!verify) {
      if (is_idle(f.forward_mode)) {
        result.next_token_ids = at::empty({0}, f.seq_lens.options().dtype(at::kLong));
      } else if (sampling) {
        result.sample = runner.sampler().launch(result.output.logits_output.next_token_logits,
                                                *sampling);
        result.next_token_ids = result.sample->token_ids;
      } else {
        result.next_token_ids = result.output.logits_output.next_token_logits.argmax(-1);
      }
    }
    return result;
  };
  hooks.commit_mamba_states = [&runner, mamba_track_interval](ForwardBatch& f,
      const at::Tensor& lens, const at::Tensor& index, std::int64_t width) {
    for (const auto& pool : runner.state_pools()) {
      if (!pool->speculative_reserved()) continue;
      commit_mamba_states_after_verify(runner.package_kernels(), pool.get(),
          f.mamba_cache_indices, lens, index, width, f.seq_lens,
          f.mamba_track_indices, mamba_track_interval);
    }
  };
  hooks.move_accept_tokens = [&runner](ForwardBatch& f, const at::Tensor& index,
                                      const at::Tensor&) {
    const auto* spec = dynamic_cast<const TreeSpecInput*>(f.spec_info.get());
    TORCH_CHECK(spec && spec->is_verify_input(), "target KV commit requires verify metadata");
    for (const auto& pool : runner.kv_pools())
      move_accept_tokens_to_target_kvcache(*pool, index, f.out_cache_loc,
                                          spec->num_tokens_per_req());
  };
  hooks.compute_logprobs = [&runner](ForwardBatch& f, ModelRunnerOutput& output,
      const at::Tensor& predict, const at::Tensor& index, const SamplingBatchInfo* sampling) {
    std::int64_t top_k = 0;
    if (f.top_logprobs_nums)
      for (const auto count : *f.top_logprobs_nums) top_k = std::max(top_k, std::int64_t(count));
    compute_spec_logprobs(output, predict, index, sampling, top_k, &runner.package_kernels());
  };
  hooks.sync_acceptance = [&runner](auto& predict, auto& index, auto& count) {
    if (const auto& group = runner.group(); group && group->process_rank_mode()) {
      group->broadcast(predict, 0);
      group->broadcast(index, 0);
      group->broadcast(count, 0);
    }
  };
  return hooks;
}
}  // namespace qvac_grid
