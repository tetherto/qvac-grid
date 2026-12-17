#pragma once

#include "qvac_grid/model_loader/model_weights.h"
#include "qvac_grid/sampling/topk.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"
#include <utility>

namespace qvac_grid {
class Bf16GemmDispatcher;

// The draft borrows the target head and its vocabulary group before graph
// capture. Gather is an all_gather over the last dimension, as in
// LogitsProcessor; only K values and IDs per rank cross the group, never the
// full vocabulary.
using DFlashCandidateGather = std::function<at::Tensor(const at::Tensor&)>;
at::Tensor project_candidate_logits(const at::Tensor& hidden,
    const ParallelLMHead& head, bool use_quant_head,
    const Bf16GemmDispatcher* dense_gemm = nullptr);
std::pair<at::Tensor, at::Tensor> candidate_topk(const at::Tensor& hidden,
    const ParallelLMHead& head, std::int64_t k, RadixTopK& topk,
    std::int64_t draft_tp_size, const DFlashCandidateGather& gather,
    bool use_quant_head, const Bf16GemmDispatcher* dense_gemm = nullptr);
// DFlash2DraftModel's unary logits transform (output multiplier, softcap);
// transform AFTER global top-k.
at::Tensor transform_dflash_unary_logits(at::Tensor logits,
    double output_multiplier, std::optional<double> softcap);

// Both submodules are owned by the draft model. The codebooks and projections
// are replicated on every TP rank.
class DFlashGroupedConv final {
 public:
  DFlashGroupedConv(ModelWeights& weights, std::string prefix,
      std::int64_t hidden_size, std::int64_t block_size, std::int64_t taps,
      std::int64_t group_size, at::TensorOptions options,
      const PackageKernels* kernels);
  std::pair<at::Tensor, at::Tensor> prepare(const at::Tensor& hidden) const;
  at::Tensor finish(const at::Tensor& hidden, const at::Tensor& coefficients) const;
  void set_block_size(std::int64_t block_size);

 private:
  at::Tensor convolve(const at::Tensor& hidden, const at::Tensor& delta, int side) const;
  std::int64_t block_size_, taps_, group_size_, num_groups_;
  const PackageKernels* kernels_;
  at::Tensor base_kernel_;
  std::unique_ptr<ReplicatedLinear> kernel_projection_;
};

class CandidateSelector final {
 public:
  CandidateSelector(ModelWeights& weights, std::string prefix,
      std::int64_t hidden_size, std::int64_t vocab_size, std::int64_t state_rank,
      std::int64_t top_k, at::TensorOptions options, const PackageKernels* kernels);
  at::Tensor build_lattice(const at::Tensor& candidate_ids, const at::Tensor& unary_logits,
      const at::Tensor& hidden_states, const at::Tensor& anchor_token_ids) const;
  std::pair<at::Tensor, at::Tensor> sample_path(const at::Tensor& candidate_ids,
      const at::Tensor& scores, const at::Tensor& uniforms,
      const at::Tensor& temperatures, const at::Tensor& greedy_mask) const;
  std::int64_t top_k() const { return top_k_; }

 private:
  std::int64_t top_k_;
  const PackageKernels* kernels_;
  at::Tensor predecessor_codebook_, successor_codebook_, hidden_projection_;
};
}  // namespace qvac_grid
