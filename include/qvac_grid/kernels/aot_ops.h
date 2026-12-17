#pragma once

#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>

#include <cstdint>
#include <string>

#include "qvac_grid/kernels/aot_library.h"

namespace qvac_grid {

class AotOps final {
 public:
  explicit AotOps(std::string common_ops_path);

  void rmsnorm(
      at::Tensor& output,
      const at::Tensor& input,
      const at::Tensor& weight,
      double eps,
      bool enable_pdl = false) const;

  void gemma_rmsnorm(
      at::Tensor& output,
      const at::Tensor& input,
      const at::Tensor& weight,
      double eps,
      bool enable_pdl = false) const;

  void silu_and_mul(at::Tensor& output, const at::Tensor& input) const;

  void topk_softmax(
      at::Tensor& topk_weights,
      at::Tensor& topk_indices,
      const at::Tensor& gating_output,
      bool renormalize,
      double moe_softcapping = 0.0,
      const at::Tensor& correction_bias = {}) const;

  // In-place single-token depthwise convolution from the compiled causal-conv1d
  // CUDA extension. `input_output` is [batch, channels] and `state` is the
  // indexed request-state pool [slots, channels, width].
  void causal_conv1d_update(
      at::Tensor& input_output,
      at::Tensor& state,
      const at::Tensor& weight,
      bool silu_activation,
      const at::Tensor& state_indices,
      std::int64_t pad_slot_id = -1) const;

  void per_token_group_quant_fp8(
      const at::Tensor& input,
      at::Tensor& output,
      at::Tensor& scales,
      std::int64_t group_size = 128) const;

  void moe_align_block_size(
      const at::Tensor& topk_ids,
      std::int64_t num_experts,
      std::int64_t block_size,
      at::Tensor& sorted_token_ids,
      at::Tensor& expert_ids,
      at::Tensor& num_tokens_post_pad,
      at::Tensor& cumsum_buffer,
      bool pad_sorted_token_ids = true,
      bool ignore_invalid_expert = false) const;

  void moe_sum_reduce(
      const at::Tensor& input,
      at::Tensor& output,
      double routed_scaling_factor = 1.0) const;

  void prepare_moe_input(
      const at::Tensor& topk_ids,
      at::Tensor& expert_offsets,
      at::Tensor& problem_sizes1,
      at::Tensor& problem_sizes2,
      at::Tensor& input_permutation,
      at::Tensor& output_permutation,
      std::int64_t num_experts,
      std::int64_t intermediate_size,
      std::int64_t hidden_size) const;

  void shuffle_rows(
      const at::Tensor& input,
      const at::Tensor& source_map,
      at::Tensor& output) const;

  void fp8_blockwise_scaled_grouped_mm(
      at::Tensor& output,
      at::Tensor& a_ptrs,
      at::Tensor& b_ptrs,
      at::Tensor& out_ptrs,
      at::Tensor& a_scales_ptrs,
      at::Tensor& b_scales_ptrs,
      const at::Tensor& a,
      const at::Tensor& b,
      const at::Tensor& scales_a,
      const at::Tensor& scales_b,
      const at::Tensor& stride_a,
      const at::Tensor& stride_b,
      const at::Tensor& stride_c,
      at::Tensor& layout_sfa,
      at::Tensor& layout_sfb,
      const at::Tensor& problem_sizes,
      const at::Tensor& expert_offsets,
      at::Tensor& workspace) const;

  void apply_shuffle_mul_sum(
      const at::Tensor& input,
      at::Tensor& output,
      const at::Tensor& permutation,
      const at::Tensor& factors) const;

 private:
  AotLibrary common_ops_;
  c10::OperatorHandle rmsnorm_;
  c10::OperatorHandle gemma_rmsnorm_;
  c10::OperatorHandle silu_and_mul_;
  c10::OperatorHandle topk_softmax_;
  c10::OperatorHandle causal_conv1d_update_;
  c10::OperatorHandle per_token_group_quant_fp8_;
  c10::OperatorHandle moe_align_block_size_;
  c10::OperatorHandle moe_sum_reduce_;
  c10::OperatorHandle prepare_moe_input_;
  c10::OperatorHandle shuffle_rows_;
  c10::OperatorHandle fp8_blockwise_scaled_grouped_mm_;
  c10::OperatorHandle apply_shuffle_mul_sum_;
};

}  // namespace qvac_grid
