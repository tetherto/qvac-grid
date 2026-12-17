#pragma once

#include <ATen/ATen.h>
#include <functional>

namespace qvac_grid {
class PackageKernels;
class Sampler;
class SpeculativeAotOps;
struct SamplingBatchInfo;

// eagle_sample is shared by learned drafts and NGRAM. The caller applies
// penalties/grammar before this acceptance stage. Depth is the acceptance
// budget, independent of the proposal node count.
struct EagleSampleInput {
  at::Tensor candidates, retrieve_index, retrieve_next_token, retrieve_next_sibling;
  std::int64_t max_tree_depth = 0;
};
struct EagleSampleBuffers {
  at::Tensor predicts, indices, counts, retrieve_index, next_token, next_sibling;
  static EagleSampleBuffers allocate(std::int64_t capacity, std::int64_t width,
                                    const at::Device&);
};
struct EagleSampleOutput {
  at::Tensor predict, num_correct_drafts, accept_index;
  // NGRAM relays counts including the bonus. The KV mover consumes drafts only.
  [[nodiscard]] at::Tensor accept_lens() const { return num_correct_drafts + 1; }
};
using SpeculativeAcceptanceSync =
    std::function<void(at::Tensor&, at::Tensor&, at::Tensor&)>;
// Greedy target rows use the sampling.argmax kernel from `argmax_kernels` (ATen
// argmax when null).
[[nodiscard]] EagleSampleOutput eagle_sample(
    const EagleSampleInput&, const at::Tensor& logits, const at::Tensor& seq_lens,
    const SamplingBatchInfo*, const SpeculativeAotOps&, Sampler*,
    const EagleSampleBuffers&, const PackageKernels* argmax_kernels,
    const SpeculativeAcceptanceSync& = {});
}  // namespace qvac_grid
