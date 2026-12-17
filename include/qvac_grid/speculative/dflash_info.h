#pragma once

#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include <functional>

namespace qvac_grid {
// The runner/graph owner retains the paged plan; tensors alias the current
// iteration's storage. This is the uniform paged input boundary, not the
// ragged/CSR implementation.
struct DFlashVerifyInput final : PagedAttentionSpecInput {
  DFlashVerifyInput(at::Tensor draft_token, at::Tensor positions,
      std::int64_t draft_token_num);
  at::Tensor draft_token, positions, custom_mask;
  std::int64_t draft_token_num, topk = 1;
  CaptureHiddenMode capture_hidden_mode = CaptureHiddenMode::FULL;
  std::int64_t num_tokens_per_req, num_tokens_for_logprob_per_req;
  std::int64_t uniform_verify_tokens() const override { return draft_token_num; }

  // Native ForwardBatch already carries the scheduler's device tensors.
  // Snapshot them instead of uploading speculative IDs through host vectors.
  // The callback is the existing owner's prepare_mamba_track_for_verify:
  // it runs only for non-idle batches, before metadata is snapshotted.
  ForwardBatch prepare_forward_batch(const ForwardBatch&,
      std::shared_ptr<PagedAttentionPlan>,
      const std::function<void(ForwardBatch&)>& prepare_mamba_track) const;
};

// The worker's temporary host-length expansion before prepare_for_verify.
// No mutation of the scheduler's committed lengths, no device readback.
ForwardBatch dflash_verify_host_bounds(const ForwardBatch& committed,
    std::int64_t block_size, const at::Tensor& nxt_kv_lens_cpu = {},
    std::optional<std::int64_t> nxt_kv_lens_sum = std::nullopt);
}  // namespace qvac_grid
