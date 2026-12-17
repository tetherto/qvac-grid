#pragma once

#include "qvac_grid/kernels/package_kernels.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <string>
#include <vector>

namespace qvac_grid {

// Direct C++ orchestrator for FlashInfer's SM90 GDN prefill, as
// flashinfer.gdn_prefill.chunk_gated_delta_rule(use_cp="auto") runs it: the
// four context-parallel kernels when the batch has too little parallelism
// for the device (should_use_cp_host), else the fused non-CP kernel
// (delta_rule_prefill_dsl_sm90). Both write state checkpoints when asked
// (FlashInfer 0.7.4 serves checkpoints on the CP path too, with a
// checkpointing variant of the CP prefill kernel). Calls pass the exported
// argument lists of the FlashInfer release the build uses exactly (0.7.4's
// non-CP kernel takes 26). All are CuTe DSL modules compiled at run time by
// the package's compile sidecar (PackageKernels::cute_dsl_function), before
// any CUDA graph capture.
class FlashInferGDNPrefill final {
 public:
  // State checkpoints every every_n_tokens tokens of each sequence
  // (checkpoint_every_n_tokens): states [cu_starts[-1], HV, D, D] float32,
  // cu_starts [sequences + 1] int64 on the device (sequence i's
  // checkpoints start at cu_starts[i], seq_len_i / every_n_tokens of them).
  struct StateCheckpoints {
    at::Tensor states;
    at::Tensor cu_starts;
    std::int64_t every_n_tokens = 0;
  };

  FlashInferGDNPrefill(
      const PackageKernels& kernels,
      const at::Device& device,
      std::int64_t key_heads,
      std::int64_t value_heads);

  FlashInferGDNPrefill(const FlashInferGDNPrefill&) = delete;
  FlashInferGDNPrefill& operator=(const FlashInferGDNPrefill&) = delete;

  [[nodiscard]] at::Tensor forward(
      const at::Tensor& query,
      const at::Tensor& key,
      const at::Tensor& value,
      const at::Tensor& alpha,
      const at::Tensor& beta,
      const at::Tensor& initial_state,
      at::Tensor& final_state);
  [[nodiscard]] at::Tensor forward_packed(
      const at::Tensor& query,
      const at::Tensor& key,
      const at::Tensor& value,
      const at::Tensor& alpha,
      const at::Tensor& beta,
      const at::Tensor& initial_state,
      const std::vector<std::int32_t>& sequence_lens,
      at::Tensor& final_state,
      const StateCheckpoints* checkpoints = nullptr);
  // FlashInfer's dispatch (should_use_cp_host) for a batch of `sequences`.
  [[nodiscard]] bool uses_context_parallel(std::int64_t sequences) const;

 private:
  [[nodiscard]] at::Tensor forward_non_cp(
      const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
      const at::Tensor& alpha, const at::Tensor& beta, const at::Tensor& initial_state,
      const at::Tensor& cu_seqlens, std::int64_t batch, at::Tensor& final_state,
      const StateCheckpoints* checkpoints);

  const PackageKernels* kernels_;
  at::Device device_;
  std::int64_t key_heads_;
  std::int64_t value_heads_;
  int multiprocessor_count_{};
  TVMFFISafeCallType t_precompute_{nullptr};
  TVMFFISafeCallType mn_precompute_{nullptr};
  TVMFFISafeCallType fixup_{nullptr};
  TVMFFISafeCallType prefill_{nullptr};
  TVMFFISafeCallType prefill_checkpoints_{nullptr};
  TVMFFISafeCallType non_cp_prefill_{nullptr};
  TVMFFISafeCallType non_cp_prefill_checkpoints_{nullptr};
  bool gddr_device_{false};
};

}  // namespace qvac_grid
