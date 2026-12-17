#pragma once

#include "qvac_grid/speculative/ngram_generation.h"

namespace qvac_grid {
class ModelRunner;

// bind_eagle_runtime_hooks: borrow the target's existing runner/pools. Hooks
// are invoked in forward order on the scheduler stream, without a draft model.
[[nodiscard]] NgramTargetHooks bind_ngram_target_runtime(ModelRunner&,
    bool enable_mamba_extra_buffer, std::int64_t mamba_track_interval);

// The accept_index variant. All tensors stay on device; the scheduler owns
// result readback. Invalid padded indices keep their negative-index semantics
// and are delimited by the acceptance lengths. top_k is the maximum requested
// count across batch rows.
void compute_spec_logprobs(ModelRunnerOutput&, const at::Tensor& predict,
    const at::Tensor& accept_index, const SamplingBatchInfo*,
    std::int64_t top_k, const PackageKernels* = nullptr);
// chain_stride variant (DFLASH): out token (b, j) is predict[b * stride + j]
// and comes from logits row b * stride + j; no gather.
void compute_spec_logprobs(ModelRunnerOutput&, const at::Tensor& predict,
    std::int64_t chain_stride, const SamplingBatchInfo*,
    std::int64_t top_k, const PackageKernels* = nullptr);
}  // namespace qvac_grid
