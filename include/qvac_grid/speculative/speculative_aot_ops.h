#pragma once

#include <ATen/ATen.h>
#include <tvm/ffi/c_api.h>

namespace qvac_grid {

class PackageKernels;

// eagle.prepare_verify_commit_outputs: device outputs reused by the recurrent
// commit and draft extension instead of rebuilding each field with ATen.
struct EagleCommitOutputs {
  at::Tensor seq_lens, bonus_tokens, last_steps, track_steps;
  at::Tensor correct_drafts, select_index, input_ids;
};

// Wrapper around the packaged speculative acceptance kernels verify_tree_greedy
// and tree_speculative_sampling_target_only from the speculative tvm-ffi
// modules. They are loaded before serving; this class never compiles or
// substitutes a runtime kernel.
class SpeculativeAotOps final {
public:
  explicit SpeculativeAotOps(const PackageKernels &kernels);

  [[nodiscard]] EagleCommitOutputs prepare_verify_commit_outputs(
      const at::Tensor& predict, const at::Tensor& accept_index,
      const at::Tensor& accept_lens, const at::Tensor& seq_lens,
      std::int64_t draft_width, std::int64_t track_interval) const;

  void verify_tree_greedy(at::Tensor &predicts, at::Tensor &accept_index,
                          at::Tensor &accept_token_num,
                          const at::Tensor &candidates,
                          const at::Tensor &retrieve_index,
                          const at::Tensor &retrieve_next_token,
                          const at::Tensor &retrieve_next_sibling,
                          const at::Tensor &target_predict) const;

  void sample_target_only(at::Tensor &predicts, at::Tensor &accept_index,
                          at::Tensor &accept_token_num,
                          const at::Tensor &candidates,
                          const at::Tensor &retrieve_index,
                          const at::Tensor &retrieve_next_token,
                          const at::Tensor &retrieve_next_sibling,
                          const at::Tensor &coins, const at::Tensor &final_coins,
                          const at::Tensor &target_probs) const;
private:
  const PackageKernels &kernels_;
  TVMFFISafeCallType verify_tree_greedy_;
};

} // namespace qvac_grid
