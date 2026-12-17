#include "qvac_grid/kernels/aot_ops.h"

#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDAGuard.h>

#include <utility>
#include <vector>

namespace qvac_grid {

AotOps::AotOps(std::string common_ops_path)
    : common_ops_(std::move(common_ops_path)),
      rmsnorm_(c10::Dispatcher::singleton().findSchemaOrThrow(
          "sgl_kernel::rmsnorm", "")),
      gemma_rmsnorm_(c10::Dispatcher::singleton().findSchemaOrThrow(
          "sgl_kernel::gemma_rmsnorm", "")),
      silu_and_mul_(c10::Dispatcher::singleton().findSchemaOrThrow(
          "sgl_kernel::silu_and_mul", "")),
      topk_softmax_(c10::Dispatcher::singleton().findSchemaOrThrow(
          "sgl_kernel::topk_softmax", "")),
      causal_conv1d_update_(c10::Dispatcher::singleton().findSchemaOrThrow(
          "sgl_kernel::causal_conv1d_update", "")),
      per_token_group_quant_fp8_(
          c10::Dispatcher::singleton().findSchemaOrThrow(
              "sgl_kernel::sgl_per_token_group_quant_8bit", "")),
      moe_align_block_size_(c10::Dispatcher::singleton().findSchemaOrThrow(
          "sgl_kernel::moe_align_block_size", "")),
      moe_sum_reduce_(c10::Dispatcher::singleton().findSchemaOrThrow(
          "sgl_kernel::moe_sum_reduce", "")),
      prepare_moe_input_(c10::Dispatcher::singleton().findSchemaOrThrow(
          "sgl_kernel::prepare_moe_input", "")),
      shuffle_rows_(c10::Dispatcher::singleton().findSchemaOrThrow(
          "sgl_kernel::shuffle_rows", "")),
      fp8_blockwise_scaled_grouped_mm_(
          c10::Dispatcher::singleton().findSchemaOrThrow(
              "sgl_kernel::fp8_blockwise_scaled_grouped_mm", "")),
      apply_shuffle_mul_sum_(c10::Dispatcher::singleton().findSchemaOrThrow(
          "sgl_kernel::apply_shuffle_mul_sum", "")) {}

void AotOps::rmsnorm(
    at::Tensor& output,
    const at::Tensor& input,
    const at::Tensor& weight,
    double eps,
    bool enable_pdl) const {
  c10::cuda::CUDAGuard device_guard(output.device());
  std::vector<c10::IValue> stack;
  stack.reserve(5);
  stack.emplace_back(output);
  stack.emplace_back(input);
  stack.emplace_back(weight);
  stack.emplace_back(eps);
  stack.emplace_back(enable_pdl);
  rmsnorm_.callBoxed(&stack);
}

void AotOps::gemma_rmsnorm(
    at::Tensor& output,
    const at::Tensor& input,
    const at::Tensor& weight,
    double eps,
    bool enable_pdl) const {
  c10::cuda::CUDAGuard device_guard(output.device());
  std::vector<c10::IValue> stack;
  stack.reserve(5);
  stack.emplace_back(output);
  stack.emplace_back(input);
  stack.emplace_back(weight);
  stack.emplace_back(eps);
  stack.emplace_back(enable_pdl);
  gemma_rmsnorm_.callBoxed(&stack);
}

void AotOps::silu_and_mul(
    at::Tensor& output,
    const at::Tensor& input) const {
  c10::cuda::CUDAGuard device_guard(output.device());
  std::vector<c10::IValue> stack;
  stack.reserve(2);
  stack.emplace_back(output);
  stack.emplace_back(input);
  silu_and_mul_.callBoxed(&stack);
}

void AotOps::topk_softmax(
    at::Tensor& topk_weights,
    at::Tensor& topk_indices,
    const at::Tensor& gating_output,
    bool renormalize,
    double moe_softcapping,
    const at::Tensor& correction_bias) const {
  c10::cuda::CUDAGuard device_guard(gating_output.device());
  std::vector<c10::IValue> stack;
  stack.reserve(6);
  stack.emplace_back(topk_weights);
  stack.emplace_back(topk_indices);
  stack.emplace_back(gating_output);
  stack.emplace_back(renormalize);
  stack.emplace_back(moe_softcapping);
  if (correction_bias.defined()) {
    stack.emplace_back(correction_bias);
  } else {
    stack.emplace_back();
  }
  topk_softmax_.callBoxed(&stack);
}

void AotOps::causal_conv1d_update(
    at::Tensor& input_output,
    at::Tensor& state,
    const at::Tensor& weight,
    bool silu_activation,
    const at::Tensor& state_indices,
    std::int64_t pad_slot_id) const {
  c10::cuda::CUDAGuard device_guard(input_output.device());
  at::Tensor kernel_input =
      input_output.dim() == 2 ? input_output.unsqueeze(-1) : input_output;
  std::vector<c10::IValue> stack;
  stack.reserve(8);
  stack.emplace_back(kernel_input);
  stack.emplace_back(state);
  stack.emplace_back(weight);
  stack.emplace_back();  // bias
  stack.emplace_back(silu_activation);
  stack.emplace_back();  // cache_seqlens
  stack.emplace_back(state_indices);
  stack.emplace_back(pad_slot_id);
  causal_conv1d_update_.callBoxed(&stack);
}

void AotOps::per_token_group_quant_fp8(
    const at::Tensor& input,
    at::Tensor& output,
    at::Tensor& scales,
    std::int64_t group_size) const {
  c10::cuda::CUDAGuard device_guard(input.device());
  std::vector<c10::IValue> stack = {
      input,
      output,
      scales,
      group_size,
      1.0e-10,
      -448.0,
      448.0,
      false,
  };
  per_token_group_quant_fp8_.callBoxed(&stack);
}

void AotOps::moe_align_block_size(
    const at::Tensor& topk_ids,
    std::int64_t num_experts,
    std::int64_t block_size,
    at::Tensor& sorted_token_ids,
    at::Tensor& expert_ids,
    at::Tensor& num_tokens_post_pad,
    at::Tensor& cumsum_buffer,
    bool pad_sorted_token_ids,
    bool ignore_invalid_expert) const {
  c10::cuda::CUDAGuard device_guard(topk_ids.device());
  std::vector<c10::IValue> stack = {
      topk_ids,
      num_experts,
      block_size,
      sorted_token_ids,
      expert_ids,
      num_tokens_post_pad,
      cumsum_buffer,
      pad_sorted_token_ids,
      ignore_invalid_expert,
  };
  moe_align_block_size_.callBoxed(&stack);
}

void AotOps::moe_sum_reduce(
    const at::Tensor& input,
    at::Tensor& output,
    double routed_scaling_factor) const {
  c10::cuda::CUDAGuard device_guard(input.device());
  std::vector<c10::IValue> stack = {
      input, output, routed_scaling_factor};
  moe_sum_reduce_.callBoxed(&stack);
}

void AotOps::prepare_moe_input(
    const at::Tensor& topk_ids,
    at::Tensor& expert_offsets,
    at::Tensor& problem_sizes1,
    at::Tensor& problem_sizes2,
    at::Tensor& input_permutation,
    at::Tensor& output_permutation,
    std::int64_t num_experts,
    std::int64_t intermediate_size,
    std::int64_t hidden_size) const {
  c10::cuda::CUDAGuard device_guard(topk_ids.device());
  std::vector<c10::IValue> stack;
  stack.reserve(10);
  stack.emplace_back(topk_ids);
  stack.emplace_back(expert_offsets);
  stack.emplace_back();  // blockscale_offsets (SM100 MXFP8 only)
  stack.emplace_back(problem_sizes1);
  stack.emplace_back(problem_sizes2);
  stack.emplace_back(input_permutation);
  stack.emplace_back(output_permutation);
  stack.emplace_back(num_experts);
  stack.emplace_back(intermediate_size);
  stack.emplace_back(hidden_size);
  prepare_moe_input_.callBoxed(&stack);
}

void AotOps::shuffle_rows(
    const at::Tensor& input,
    const at::Tensor& source_map,
    at::Tensor& output) const {
  c10::cuda::CUDAGuard device_guard(input.device());
  std::vector<c10::IValue> stack = {input, source_map, output};
  shuffle_rows_.callBoxed(&stack);
}

void AotOps::fp8_blockwise_scaled_grouped_mm(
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
    at::Tensor& workspace) const {
  c10::cuda::CUDAGuard device_guard(output.device());
  std::vector<c10::IValue> stack = {
      output, a_ptrs, b_ptrs, out_ptrs, a_scales_ptrs, b_scales_ptrs,
      a, b, scales_a, scales_b, stride_a, stride_b, stride_c,
      layout_sfa, layout_sfb, problem_sizes, expert_offsets, workspace,
  };
  fp8_blockwise_scaled_grouped_mm_.callBoxed(&stack);
}

void AotOps::apply_shuffle_mul_sum(
    const at::Tensor& input,
    at::Tensor& output,
    const at::Tensor& permutation,
    const at::Tensor& factors) const {
  c10::cuda::CUDAGuard device_guard(input.device());
  std::vector<c10::IValue> stack = {input, output, permutation, factors};
  apply_shuffle_mul_sum_.callBoxed(&stack);
}

}  // namespace qvac_grid
