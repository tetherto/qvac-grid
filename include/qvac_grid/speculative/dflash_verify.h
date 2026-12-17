#pragma once

#include <ATen/ATen.h>
#include <functional>

namespace qvac_grid {
struct SamplingBatchInfo;

// Borrowed SamplingBatchInfo protocol. Callbacks belong to sampling, not to a
// model or this helper. The view must not outlive its sampling snapshot. In
// particular, acc_additive/scaling_penalties are NOT acc_linear_penalties: the
// overlap snapshot supplies the former and this utility reads the latter.
struct DFlashVerifySamplingInfo {
  std::int64_t batch_size = 0;
  at::Tensor acc_linear_penalties, logit_bias;
  bool penalizer_required = false, has_grammar_mask = false;
  std::function<void(at::Tensor&, std::int64_t)> custom_logit_processor;
  // Effective mask state is explicit: build_grammar_vocab_mask may clear a
  // prefill mask before this fallback, including when penalties still need it.
  std::function<void(at::Tensor&, bool has_grammar_mask)> apply_logits_bias;
};

// Forward-only scheduler snapshot, after the worker has rebuilt/cleared the
// prefill grammar mask. Neither additive nor scaling snapshot fields are read.
DFlashVerifySamplingInfo dflash_verify_sampling_snapshot(const SamplingBatchInfo&);

void apply_dflash_verify_logits_adjustments(at::Tensor& next_token_logits,
    const DFlashVerifySamplingInfo*, std::int64_t draft_token_num);

// Selector-sampled acceptance. The worker owns the scratch; the DSpark
// acceptance boundary borrows dense q only for this invocation. Its callback
// captures resolved sampling/draft metadata and must not retain q.
using DFlashSelectorAccept = std::function<std::pair<at::Tensor, at::Tensor>(
    const at::Tensor& candidates, const at::Tensor& target_logits,
    const at::Tensor& draft_probs)>;
std::pair<at::Tensor, at::Tensor> dflash_selector_sampling_accept(
    at::Tensor& draft_probs_buffer, const at::Tensor& candidates,
    const at::Tensor& next_token_logits, const at::Tensor& candidate_ids,
    const at::Tensor& q_rows, const DFlashSelectorAccept& accept);

struct DFlashChainVerifyBuffers {
  at::Tensor retrieve_index, retrieve_next_token, retrieve_next_sibling;
  at::Tensor predicts, accept_index, accept_token_num;
};
// A process-local cache, one per native worker thread. Returned views alias
// scratch until growth, and callers must finish consuming them before reuse.
DFlashChainVerifyBuffers get_or_create_dflash_chain_verify_buffers(
    std::int64_t bs, std::int64_t draft_token_num, at::Device);

}  // namespace qvac_grid
