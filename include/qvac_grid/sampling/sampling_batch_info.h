#pragma once

#include "qvac_grid/model_executor/constrained_decoding.h"
#include "qvac_grid/model_loader/generation_config.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/sampling/penaltylib.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace qvac_grid {

// The sampling_seed of a request that sets none.
inline constexpr std::uint64_t kDefaultSamplingSeed = 42;

// One request of a sampling batch.
struct SamplingRow {
  const ResolvedSamplingParameters* params = nullptr;
  // Its BatchedPenalizerOrchestrator row, or -1.
  std::int64_t penalty_row = -1;
  TokenConstraint* constraint = nullptr;  // grammar, or null
  // Deterministic inference: the request's sampling_seed (the default 42 when
  // it sets none) and the position of its last input token
  // (forward_batch.positions in decode, seq_lens - 1 in prefill).
  std::uint64_t sampling_seed = kDefaultSamplingSeed;
  std::int64_t position = -1;
};

// One batch's sampling parameters on the device (from_schedule_batch), its
// penalties (update_penalties), grammar vocab masks and dense logit_bias.
// apply_logits_bias applies them in this order: penalties, the vocab mask,
// logit_bias. The penalties take the update_penalties form: the additive
// penalizers accumulated into zeros and added, then the repetition scaling
// through `kernels`' copy of the kernel torch.compile generates for
// apply_scaling_penalties.
struct SamplingBatchInfo {
  // `enable_deterministic_inference` fills sampling_seed and positions.
  SamplingBatchInfo(std::span<const SamplingRow> rows, std::int64_t vocab_size,
                    const at::Device& device, const BatchedPenalizerOrchestrator* penalizers,
                    bool enable_deterministic_inference);

  [[nodiscard]] std::int64_t size() const noexcept {
    return static_cast<std::int64_t>(params.size());
  }
  // In place on contiguous fp32 [B, V] logits.
  void apply_logits_bias(at::Tensor& logits, const PackageKernels& kernels) const;
  // Speculative verify (penalizer_orchestrator.apply with repeat, then
  // logit_bias): each request's penalties and logit_bias on its `repeat`
  // consecutive rows of contiguous fp32 [B * repeat, V] logits; no vocab
  // mask.
  void apply_penalties_and_bias(at::Tensor& logits, std::int64_t repeat,
                                const PackageKernels& kernels) const;

  std::vector<const ResolvedSamplingParameters*> params;
  std::vector<TokenConstraint*> grammars;
  std::int64_t vocab_size;
  // is_all_greedy: every row has top_k == 1.
  bool is_all_greedy = true;
  bool need_top_p_sampling = false;
  bool need_top_k_sampling = false;
  bool need_min_p_sampling = false;
  // A host-side upper bound, absent when a row samples the whole vocabulary.
  std::optional<std::int64_t> max_top_k;
  // Defined unless is_all_greedy (greedy rows: temperature 1, top_k 1).
  at::Tensor temperatures;  // f32 [B, 1]
  at::Tensor top_ps;        // f32 [B]
  at::Tensor top_ks;        // i32 [B]
  at::Tensor min_ps;        // f32 [B]
  // Deterministic inference only: each row's seed and position, for
  // multinomial_with_seed.
  at::Tensor sampling_seed;  // u64 [B]
  at::Tensor positions;      // i64 [B]
  BatchedPenalizerOrchestrator::BatchPenalties penalties;
  at::Tensor logit_bias;  // f32 [B, V], or undefined
};

}  // namespace qvac_grid
