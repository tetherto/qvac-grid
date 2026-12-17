#include "qvac_grid/layers/moe/checkpoint_weights.h"
#include "qvac_grid/layers/moe/triton_runner.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/kernels/triton_specialization.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid {
namespace {
bool is_arch_support_pdl(int device) {
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  return major >= 9;
}

constexpr std::int64_t kGroup = 128;

std::int64_t next_power_of_two(std::int64_t value) {
  std::int64_t power = 1;
  while (power < value)
    power <<= 1;
  return power;
}

std::int64_t ceil_div(std::int64_t value, std::int64_t divisor) {
  return (value + divisor - 1) / divisor;
}

// The fused-MoE Triton config for block-wise FP8 ([128, 128]) experts. No
// tuned table exists for these experts (N=640) on H100, so the default
// block-wise FP8 config applies, independent of M: BLOCK_SIZE_M 64,
// BLOCK_SIZE_N block_n, BLOCK_SIZE_K block_k, GROUP_SIZE_M 32, num_warps 4,
// num_stages 3.
struct FusedMoeConfig {
  std::int64_t block_size_m = 64;
  std::int64_t block_size_n = kGroup;
  std::int64_t block_size_k = kGroup;
  std::int64_t group_size_m = 32;
  std::int64_t num_warps = 4;
  std::int64_t num_stages = 3;
};

// The block-wise FP8 default config, or under
// --enable-deterministic-inference the fixed 64/64/32 group-8 config (no
// tuned configs; Triton's default 4 warps / 3 stages).
FusedMoeConfig fused_moe_config() {
  if (!deterministic_inference())
    return {};
  return {.block_size_m = 64,
          .block_size_n = 64,
          .block_size_k = 32,
          .group_size_m = 8,
          .num_warps = 4,
          .num_stages = 3};
}

// moe_align_small_numel.moe_align_small_numel: one CTA, NP
// next_power_of_2(max(numel, 2)), NB next_power_of_2(max(expert_ids.numel(),
// 2)), num_warps 4, USE_GDC and launch_pdl when is_arch_support_pdl().
void moe_align_small_numel(const PackageKernels &kernels, bool pdl,
                           const at::Tensor &topk_ids, std::int64_t num_experts,
                           std::int64_t block_size,
                           const at::Tensor &sorted_token_ids,
                           const at::Tensor &expert_ids,
                           const at::Tensor &num_tokens_post_pad,
                           CUstream stream) {
  const std::int64_t numel = topk_ids.numel();
  TritonLaunchArgs args;
  args.pointer(topk_ids).pointer(sorted_token_ids).pointer(expert_ids)
      .pointer(num_tokens_post_pad).integer(num_experts).integer(block_size)
      .integer(numel)
      .constexpr_int(next_power_of_two(std::max<std::int64_t>(numel, 2)))
      .constexpr_int(
          next_power_of_two(std::max<std::int64_t>(expert_ids.numel(), 2)))
      .constexpr_bool(pdl)     // USE_GDC
      .constexpr_bool(false);  // WRITE_INACTIVE_PREFIX_COUNT (one-word count)
  kernels.launch_triton("_moe_align_small_numel_kernel", args,
                        std::string("{'num_warps': 4, ") +
                            (pdl ? "'launch_pdl': True, " : "") +
                            "'debug': False, 'instrumentation_mode': ''}",
                        {1, 1, 1}, stream);
}

// fused_moe_triton_kernels.invoke_fused_moe_kernel for block-wise FP8 with
// pre-quantized activations (no bias, no TMA descriptors, no LoRA mask):
// fused_moe_kernel with grid cdiv(EM, BLOCK_SIZE_M) * cdiv(N, BLOCK_SIZE_N),
// even_Ks K % BLOCK_SIZE_K == 0, swap_ab should_enable_swap_ab, USE_GDC,
// launch_pdl and GDC_EARLY A.shape[0] <= 512 when is_arch_support_pdl(),
// and the config's num_warps / num_stages.
void invoke_fused_moe_kernel(
    const PackageKernels &kernels, bool pdl, const at::Tensor &a, const at::Tensor &b, const at::Tensor &c,
    const at::Tensor &a_scale, const at::Tensor &b_scale,
    const at::Tensor &topk_weights, const at::Tensor &topk_ids,
    const at::Tensor &sorted_token_ids, const at::Tensor &expert_ids,
    const at::Tensor &num_tokens_post_padded, bool mul_routed_weight,
    std::int64_t top_k, std::int64_t router_topk,
    const FusedMoeConfig &config, CUstream stream) {
  const std::int64_t n = b.size(1);
  const std::int64_t k = b.size(2);
  const std::int64_t em = sorted_token_ids.size(0);
  const bool even_ks = k % config.block_size_k == 0;
  // should_enable_swap_ab: SM90 with BLOCK_SIZE_M < 64 and BLOCK_SIZE_N >= 64
  // (this package targets SM90).
  const bool swap_ab =
      config.block_size_m < 64 && config.block_size_n >= 64;
  TritonLaunchArgs args;
  args.pointer(a).none().pointer(b).none().none().pointer(c)
      .pointer(a_scale).pointer(b_scale).pointer(topk_weights)
      .pointer(sorted_token_ids).pointer(expert_ids)
      .pointer(num_tokens_post_padded).none()
      .integer(n).integer(k).integer(em).integer(topk_ids.numel())
      .integer(a.stride(0)).integer(a.stride(1))
      .integer(b.stride(0)).integer(b.stride(2)).integer(b.stride(1))
      .integer(0).integer(0)
      .integer(c.stride(-2)).integer(c.stride(-1))
      .integer(a_scale.stride(0)).integer(a_scale.stride(1))
      .integer(b_scale.stride(0)).integer(b_scale.stride(2))
      .integer(b_scale.stride(1))
      .constexpr_int(kGroup).constexpr_int(kGroup)
      .constexpr_int(config.block_size_m).constexpr_int(config.block_size_n)
      .constexpr_int(config.block_size_k).constexpr_int(config.group_size_m)
      .constexpr_bool(mul_routed_weight).constexpr_int(top_k)
      .constexpr_dtype(c.scalar_type() == at::kBFloat16 ? "bfloat16"
                                                        : "float16")
      .constexpr_bool(true)    // use_fp8_w8a8
      .constexpr_bool(false)   // use_int8_w8a8
      .constexpr_bool(false)   // use_int8_w8a16
      .constexpr_bool(false)   // per_channel_quant
      .constexpr_bool(even_ks)
      .constexpr_bool(false)   // c_sorted
      .constexpr_bool(swap_ab)
      .constexpr_bool(false)   // FUSE_ADD_TO_OUTPUT
      .constexpr_bool(false)   // MASK_OUTPUT
      .constexpr_bool(false)   // FUSE_SUM_ALL_REDUCE
      .constexpr_int(router_topk).constexpr_bool(false)  // FUSE_SWIGLU
      .constexpr_bool(pdl)                                 // USE_GDC
      .constexpr_bool(pdl && a.size(0) <= 512)             // GDC_EARLY
      .constexpr_int(1)        // A_OUTPUT_SLICES (a_output_slices=1)
      .constexpr_int(0)        // A_OUTPUT_SLICE_WIDTH
      .constexpr_int(0);       // A_OUTPUT_SLICE_K
  const std::int64_t grid = ceil_div(em, config.block_size_m) *
                            ceil_div(n, config.block_size_n);
  kernels.launch_triton("fused_moe_kernel", args,
                        "{'num_warps': " + std::to_string(config.num_warps) +
                            ", 'num_stages': " +
                            std::to_string(config.num_stages) +
                            (pdl ? ", 'launch_pdl': True" : "") +
                            ", 'debug': False, 'instrumentation_mode': ''}",
                        {static_cast<std::uint32_t>(grid), 1, 1}, stream);
}

// fused_moe_triton_kernels.moe_sum_reduce_triton: BLOCK_M 1, BLOCK_DIM 2048,
// NUM_STAGE 1, num_warps 16, grid (cdiv(token_num, BLOCK_M),
// cdiv(hidden_dim, BLOCK_DIM)), USE_GDC and launch_pdl when
// is_arch_support_pdl().
void moe_sum_reduce_triton(const PackageKernels &kernels, bool pdl,
                           const at::Tensor &input, const at::Tensor &output,
                           double routed_scaling_factor, CUstream stream) {
  constexpr std::int64_t kBlockM = 1;
  constexpr std::int64_t kBlockDim = 2048;
  const std::int64_t token_num = input.size(0);
  const std::int64_t hidden_dim = input.size(2);
  TritonLaunchArgs args;
  args.pointer(input).integer(input.stride(0)).integer(input.stride(1))
      .integer(input.stride(2)).pointer(output).integer(output.stride(0))
      .integer(output.stride(1))
      .annotated_int(static_cast<std::int32_t>(token_num))
      .annotated_int(static_cast<std::int32_t>(input.size(1)))
      .annotated_int(static_cast<std::int32_t>(hidden_dim))
      .constexpr_float(routed_scaling_factor).constexpr_int(kBlockM)
      .constexpr_int(kBlockDim).constexpr_int(1)
      .constexpr_bool(pdl);  // USE_GDC
  kernels.launch_triton("_moe_sum_reduce_kernel", args,
                        std::string("{'num_warps': 16, ") +
                            (pdl ? "'launch_pdl': True, " : "") +
                            "'debug': False, 'instrumentation_mode': ''}",
                        {static_cast<std::uint32_t>(ceil_div(token_num, kBlockM)),
                         static_cast<std::uint32_t>(ceil_div(hidden_dim, kBlockDim)),
                         1},
                        stream);
}

} // namespace

TritonRunnerCore::TritonRunnerCore(TorchCheckpoint &checkpoint,
                                       std::string layer_prefix,
                                       std::string common_ops_path,
                                       const at::Device &device,
                                       std::int64_t first_expert,
                                       std::int64_t num_experts,
                                       const MoeRunnerConfig& config, PackageKernels* kernels,
                                       bool packaged_triton,
                                       std::int64_t verify_width, ModelWeights* weights)
    : hidden_(config.hidden_size), intermediate_(config.intermediate_size_per_partition),
      topk_(config.top_k), ops_(std::move(common_ops_path)), device_(device),
      first_expert_(first_expert), num_experts_(num_experts),
      verify_width_(verify_width) {
  if (verify_width_ < 1)
    throw std::invalid_argument("MoE verify width must be positive");
  if (!device_.is_cuda() || first_expert_ < 0 || num_experts_ <= 0) {
    throw std::invalid_argument("invalid local CUTLASS expert range");
  }
  const auto expert = layer_prefix + "experts." + std::to_string(first_expert_);
  validate_block_fp8_expert_layout(checkpoint.tensor_info(expert + ".gate_proj.weight").shape,
      checkpoint.tensor_info(expert + ".down_proj.weight").shape, hidden_, intermediate_, kGroup);
  ModelWeights standalone;
  auto& registry = weights ? *weights : standalone;
  registry.expert_params_mapping = FusedMoE::make_expert_params_mapping(
      "gate_proj", "down_proj", "up_proj", config.num_experts);
  w13_triton_ = allocate_expert_parameter(checkpoint, registry, layer_prefix,
      "weight", false, first_expert_, num_experts_, device_);
  w2_triton_ = allocate_expert_parameter(checkpoint, registry, layer_prefix,
      "weight", true, first_expert_, num_experts_, device_);
  w13_scale_triton_ = allocate_expert_parameter(checkpoint, registry, layer_prefix,
      "weight_scale_inv", false, first_expert_, num_experts_, device_, false, true);
  w2_scale_triton_ = allocate_expert_parameter(checkpoint, registry, layer_prefix,
      "weight_scale_inv", true, first_expert_, num_experts_, device_, false, true);
  if (!weights) load_expert_checkpoint(registry, checkpoint, layer_prefix);
  w13_ = w13_triton_.transpose(1, 2);
  w2_ = w2_triton_.transpose(1, 2);
  w13_scale_ = w13_scale_triton_.transpose(1, 2);
  w2_scale_ = w2_scale_triton_.transpose(1, 2);
  if (w13_.sizes() !=
          at::IntArrayRef({num_experts_, hidden_, 2 * intermediate_}) ||
      w2_.sizes() != at::IntArrayRef({num_experts_, intermediate_, hidden_}) ||
      w13_scale_.sizes() != at::IntArrayRef({num_experts_, hidden_ / kGroup, 2 * intermediate_ / kGroup}) ||
      w2_scale_.sizes() != at::IntArrayRef({num_experts_, intermediate_ / kGroup, hidden_ / kGroup})) {
    throw std::runtime_error("invalid block-FP8 expert checkpoint layout");
  }

  const auto long_options =
      at::TensorOptions().device(device_).dtype(at::kLong);
  const auto int_options = at::TensorOptions().device(device_).dtype(at::kInt);
  stride1_ = at::full({num_experts_}, hidden_, long_options);
  output_stride1_ = at::full({num_experts_}, 2 * intermediate_, long_options);
  stride2_ = at::full({num_experts_}, intermediate_, long_options);
  output_stride2_ = at::full({num_experts_}, hidden_, long_options);
  workspace_ =
      at::empty({90000}, at::TensorOptions().device(device_).dtype(at::kByte));
  a_ptrs_ = at::empty({num_experts_}, long_options);
  b_ptrs_ = at::empty({num_experts_}, long_options);
  output_ptrs_ = at::empty({num_experts_}, long_options);
  a_scale_ptrs_ = at::empty({num_experts_}, long_options);
  b_scale_ptrs_ = at::empty({num_experts_}, long_options);
  expert_offsets_ = at::empty({num_experts_ + 1}, int_options);
  problem_sizes1_ = at::empty({num_experts_, 3}, int_options);
  problem_sizes2_ = at::empty({num_experts_, 3}, int_options);

  if (packaged_triton) {
    packaged_triton_ = true;
    if (!kernels) throw std::invalid_argument("Triton MoE requires PackageKernels");
    kernels_ = kernels;
    pdl_supported_ = is_arch_support_pdl(device_.index());
    activation_filtered_ = kernels_->tvm_function(
        "activation_bf16_t_true", "run_activation_filtered");
    per_token_group_quant_ = kernels_->tvm_function(
        "per_token_group_quant_bf16_t_fp8_e4m3_t_128_false_true_true_false_true_flat",
        "per_token_group_quant");
    sorted_token_ids_ = at::empty({topk_ * fused_moe_config().block_size_m}, int_options);
    aligned_expert_ids_ = at::empty({topk_}, int_options);
    num_tokens_post_padded_ = at::empty({1}, int_options);
    decode_input_q_ = at::empty(
        {1, hidden_},
        at::TensorOptions().device(device_).dtype(at::kFloat8_e4m3fn));
    decode_input_scales_ =
        at::empty({1, hidden_ / kGroup},
                  at::TensorOptions().device(device_).dtype(at::kFloat));
    decode_gate_up_ =
        at::empty({topk_, 2 * intermediate_},
                  at::TensorOptions().device(device_).dtype(at::kBFloat16));
    decode_intermediate_ =
        at::empty({topk_, intermediate_},
                  at::TensorOptions().device(device_).dtype(at::kBFloat16));
    decode_intermediate_q_ = at::empty(
        {topk_, intermediate_},
        at::TensorOptions().device(device_).dtype(at::kFloat8_e4m3fn));
    decode_intermediate_scales_ =
        at::empty({topk_, intermediate_ / kGroup},
                  at::TensorOptions().device(device_).dtype(at::kFloat));
    decode_expert_output_ =
        at::empty({1, topk_, hidden_},
                  at::TensorOptions().device(device_).dtype(at::kBFloat16));
    decode_output_ = at::empty(
        {1, hidden_}, at::TensorOptions().device(device_).dtype(at::kBFloat16));
    const auto assignments = verify_width_ * topk_;
    const auto block_m = fused_moe_config().block_size_m;
    const auto sorted_count = assignments < num_experts_ + 1
        ? assignments * block_m
        : assignments + (num_experts_ + 1) * (block_m - 1);
    target_verify_cumsum_ = at::empty({num_experts_ + 2}, int_options);
    target_verify_sorted_token_ids_ = at::empty({sorted_count}, int_options);
    target_verify_aligned_expert_ids_ = at::empty({ceil_div(sorted_count, block_m)}, int_options);
    target_verify_num_tokens_post_padded_ = at::empty({1}, int_options);
    target_verify_input_q_ = at::empty(
        {verify_width_, hidden_},
        at::TensorOptions().device(device_).dtype(at::kFloat8_e4m3fn));
    target_verify_input_scales_ =
        at::empty({verify_width_, hidden_ / kGroup},
                  at::TensorOptions().device(device_).dtype(at::kFloat));
    target_verify_gate_up_ =
        at::empty({assignments, 2 * intermediate_},
                  at::TensorOptions().device(device_).dtype(at::kBFloat16));
    target_verify_intermediate_ =
        at::empty({assignments, intermediate_},
                  at::TensorOptions().device(device_).dtype(at::kBFloat16));
    target_verify_intermediate_q_ = at::empty(
        {assignments, intermediate_},
        at::TensorOptions().device(device_).dtype(at::kFloat8_e4m3fn));
    target_verify_intermediate_scales_ =
        at::empty({assignments, intermediate_ / kGroup},
                  at::TensorOptions().device(device_).dtype(at::kFloat));
    target_verify_expert_output_ =
        at::empty({verify_width_, topk_, hidden_},
                  at::TensorOptions().device(device_).dtype(at::kBFloat16));
    target_verify_output_ = at::empty(
        {verify_width_, hidden_}, at::TensorOptions().device(device_).dtype(at::kBFloat16));
  }
}

at::Tensor TritonRunnerCore::forward(const at::Tensor &hidden_states,
                                       const at::Tensor &topk_weights,
                                       const at::Tensor &local_topk_ids) {
  if (hidden_states.dim() != 2 || hidden_states.size(1) != hidden_ ||
      hidden_states.device() != device_ ||
      hidden_states.scalar_type() != at::kBFloat16 ||
      topk_weights.sizes() != local_topk_ids.sizes() ||
      topk_weights.size(0) != hidden_states.size(0) ||
      local_topk_ids.scalar_type() != at::kInt) {
    throw std::invalid_argument("invalid CUTLASS MoE inputs");
  }
  const std::int64_t rows = hidden_states.size(0);
  const std::int64_t topk = local_topk_ids.size(1);
  if (rows == 1 && topk == topk_ && packaged_triton_) {
    return forward_triton_decode(hidden_states, topk_weights, local_topk_ids);
  }
  if (rows == verify_width_ && topk == topk_ && packaged_triton_) {
    return forward_triton_target_verify(hidden_states, topk_weights,
                                          local_topk_ids);
  }
  if (rows > 1 && topk == topk_ && packaged_triton_) {
    return forward_triton_prefill(hidden_states, topk_weights,
                                    local_topk_ids);
  }
  // A negative expert id is an intentionally masked assignment in the
  // GPU-resident EP decode path. The preparation kernel ignores it.
  // Initialize both maps so the masked lanes safely reference row zero; their
  // factors are zero and therefore contribute nothing to the final reduction.
  at::Tensor input_map = at::zeros({rows * topk}, local_topk_ids.options());
  at::Tensor output_map = at::zeros({rows * topk}, local_topk_ids.options());
  ops_.prepare_moe_input(local_topk_ids, expert_offsets_, problem_sizes1_,
                         problem_sizes2_, input_map, output_map, num_experts_,
                         intermediate_, hidden_);

  const auto fp8_options = hidden_states.options().dtype(at::kFloat8_e4m3fn);
  const auto scale_options = hidden_states.options().dtype(at::kFloat);
  at::Tensor input_q = at::empty_like(hidden_states, fp8_options);
  at::Tensor input_scales = at::empty({rows, hidden_ / kGroup}, scale_options);
  ops_.per_token_group_quant_fp8(hidden_states, input_q, input_scales, kGroup);
  at::Tensor repeated_q = at::empty({rows * topk, hidden_}, fp8_options);
  at::Tensor repeated_scales =
      at::empty({rows * topk, hidden_ / kGroup}, scale_options);
  ops_.shuffle_rows(input_q, input_map, repeated_q);
  ops_.shuffle_rows(input_scales, input_map, repeated_scales);

  at::Tensor first =
      at::empty({rows * topk, 2 * intermediate_}, hidden_states.options());
  at::Tensor layout_a = at::empty(
      {num_experts_, 5}, at::TensorOptions().device(device_).dtype(at::kInt));
  at::Tensor layout_b = at::empty_like(layout_a);
  ops_.fp8_blockwise_scaled_grouped_mm(
      first, a_ptrs_, b_ptrs_, output_ptrs_, a_scale_ptrs_, b_scale_ptrs_,
      repeated_q, w13_, repeated_scales, w13_scale_, stride1_, stride1_,
      output_stride1_, layout_a, layout_b, problem_sizes1_,
      expert_offsets_.narrow(0, 0, num_experts_), workspace_);

  at::Tensor intermediate =
      at::empty({rows * topk, intermediate_}, hidden_states.options());
  ops_.silu_and_mul(intermediate, first);
  at::Tensor intermediate_q = at::empty_like(intermediate, fp8_options);
  at::Tensor intermediate_scales =
      at::empty({rows * topk, intermediate_ / kGroup}, scale_options);
  ops_.per_token_group_quant_fp8(intermediate, intermediate_q,
                                 intermediate_scales, kGroup);

  at::Tensor second =
      at::zeros({rows * topk, hidden_}, hidden_states.options());
  ops_.fp8_blockwise_scaled_grouped_mm(
      second, a_ptrs_, b_ptrs_, output_ptrs_, a_scale_ptrs_, b_scale_ptrs_,
      intermediate_q, w2_, intermediate_scales, w2_scale_, stride2_, stride2_,
      output_stride2_, layout_a, layout_b, problem_sizes2_,
      expert_offsets_.narrow(0, 0, num_experts_), workspace_);
  at::Tensor output = at::empty_like(hidden_states);
  at::Tensor factors = topk_weights.to(hidden_states.scalar_type());
  ops_.apply_shuffle_mul_sum(second, output, output_map, factors);
  return output;
}

// moe_sum_reduce_triton up to 32 tokens on PDL-capable GPUs, sgl_kernel's
// moe_sum_reduce above or under --enable-deterministic-inference
// (batch-invariant mode).
void TritonRunnerCore::per_token_group_quant(const at::Tensor &input,
                                               at::Tensor &output_q,
                                               at::Tensor &output_s) const {
  tvm_ffi_call(per_token_group_quant_, device_, input, output_q, output_s);
}

void TritonRunnerCore::sum_reduce(const at::Tensor &expert_output,
                                    at::Tensor &output,
                                    std::int64_t tokens, CUstream stream) {
  if (tokens <= 32 && pdl_supported_ && !deterministic_inference()) {
    moe_sum_reduce_triton(*kernels_, pdl_supported_, expert_output, output,
                          1.0, stream);
  } else {
    ops_.moe_sum_reduce(expert_output, output, 1.0);
  }
}

at::Tensor
TritonRunnerCore::forward_triton_decode(const at::Tensor &hidden_states,
                                            const at::Tensor &topk_weights,
                                            const at::Tensor &local_topk_ids) {
  c10::cuda::CUDAGuard guard(device_);
  const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
  const CUstream cu_stream = reinterpret_cast<CUstream>(stream.stream());
  const FusedMoeConfig config = fused_moe_config();
  const std::int64_t topk = local_topk_ids.size(1);

  // Buckets follow the "+1 offset" convention for masked EP ids.
  moe_align_small_numel(
      *kernels_, pdl_supported_, local_topk_ids, num_experts_ + 1,
      config.block_size_m, sorted_token_ids_, aligned_expert_ids_,
      num_tokens_post_padded_, cu_stream);

  per_token_group_quant(hidden_states, decode_input_q_, decode_input_scales_);

  invoke_fused_moe_kernel(
      *kernels_, pdl_supported_, decode_input_q_, w13_triton_, decode_gate_up_,
      decode_input_scales_, w13_scale_triton_, topk_weights, local_topk_ids,
      sorted_token_ids_, aligned_expert_ids_, num_tokens_post_padded_, false,
      topk, 1, config, cu_stream);

  tvm_ffi_call(activation_filtered_, device_, decode_gate_up_, decode_intermediate_,
               local_topk_ids.to(at::kInt).view({-1}), std::int64_t{1},
               std::string("silu"));
  per_token_group_quant(decode_intermediate_, decode_intermediate_q_,
                        decode_intermediate_scales_);

  invoke_fused_moe_kernel(
      *kernels_, pdl_supported_, decode_intermediate_q_, w2_triton_,
      decode_expert_output_, decode_intermediate_scales_, w2_scale_triton_,
      topk_weights, local_topk_ids, sorted_token_ids_, aligned_expert_ids_,
      num_tokens_post_padded_, true, 1, topk, config, cu_stream);

  sum_reduce(decode_expert_output_, decode_output_, 1, cu_stream);
  return decode_output_;
}

at::Tensor TritonRunnerCore::forward_triton_target_verify(
    const at::Tensor &hidden_states, const at::Tensor &topk_weights,
    const at::Tensor &local_topk_ids) {
  c10::cuda::CUDAGuard guard(device_);
  const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
  const CUstream cu_stream = reinterpret_cast<CUstream>(stream.stream());
  const FusedMoeConfig config = fused_moe_config();
  const std::int64_t topk = local_topk_ids.size(1);

  // Small-input or general alignment dispatch, for any width.
  if (hidden_states.size(0) * topk <= 64 && num_experts_ + 1 > 64) {
  moe_align_small_numel(
      *kernels_, pdl_supported_, local_topk_ids, num_experts_ + 1,
      config.block_size_m, target_verify_sorted_token_ids_,
      target_verify_aligned_expert_ids_, target_verify_num_tokens_post_padded_,
      cu_stream);
  } else {
    ops_.moe_align_block_size(local_topk_ids, num_experts_ + 1,
        config.block_size_m, target_verify_sorted_token_ids_,
        target_verify_aligned_expert_ids_, target_verify_num_tokens_post_padded_,
        target_verify_cumsum_, true, false);
  }

  per_token_group_quant(hidden_states, target_verify_input_q_,
                        target_verify_input_scales_);

  invoke_fused_moe_kernel(
      *kernels_, pdl_supported_, target_verify_input_q_, w13_triton_,
      target_verify_gate_up_, target_verify_input_scales_, w13_scale_triton_,
      topk_weights, local_topk_ids, target_verify_sorted_token_ids_,
      target_verify_aligned_expert_ids_, target_verify_num_tokens_post_padded_,
      false, topk, 1, config, cu_stream);

  tvm_ffi_call(activation_filtered_, device_, target_verify_gate_up_, target_verify_intermediate_,
               local_topk_ids.to(at::kInt).view({-1}), std::int64_t{1},
               std::string("silu"));
  per_token_group_quant(target_verify_intermediate_,
                        target_verify_intermediate_q_,
                        target_verify_intermediate_scales_);

  invoke_fused_moe_kernel(
      *kernels_, pdl_supported_, target_verify_intermediate_q_, w2_triton_,
      target_verify_expert_output_, target_verify_intermediate_scales_,
      w2_scale_triton_, topk_weights, local_topk_ids,
      target_verify_sorted_token_ids_, target_verify_aligned_expert_ids_,
      target_verify_num_tokens_post_padded_, true, 1, topk, config, cu_stream);

  sum_reduce(target_verify_expert_output_, target_verify_output_,
             hidden_states.size(0), cu_stream);
  return target_verify_output_;
}

at::Tensor
TritonRunnerCore::forward_triton_prefill(const at::Tensor &hidden_states,
                                             const at::Tensor &topk_weights,
                                             const at::Tensor &local_topk_ids) {
  c10::cuda::CUDAGuard guard(device_);
  const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
  const CUstream cu_stream = reinterpret_cast<CUstream>(stream.stream());
  const FusedMoeConfig config = fused_moe_config();
  const std::int64_t rows = hidden_states.size(0);
  const std::int64_t topk = local_topk_ids.size(1);
  const std::int64_t valid_tokens = rows * topk;
  const std::int64_t block_m = config.block_size_m;
  const std::int64_t sorted_count =
      valid_tokens < num_experts_ + 1
          ? valid_tokens * block_m
          : valid_tokens + (num_experts_ + 1) * (block_m - 1);
  const std::int64_t block_count = ceil_div(sorted_count, block_m);
  const auto int_options = at::TensorOptions().device(device_).dtype(at::kInt);
  const auto fp8_options = hidden_states.options().dtype(at::kFloat8_e4m3fn);
  const auto scale_options = hidden_states.options().dtype(at::kFloat);

  at::Tensor sorted_ids = at::empty({sorted_count}, int_options);
  at::Tensor expert_ids = at::empty({block_count}, int_options);
  at::Tensor post_pad = at::empty({1}, int_options);
  at::Tensor cumsum = at::empty({num_experts_ + 2}, int_options);
  // moe_align_block_size: the single-CTA Triton kernel for tiny batches
  // (numel <= SMALL_NUMEL_LIMIT 64 with more than 64 expert buckets), else
  // sgl_kernel's align.
  if (valid_tokens <= 64 && num_experts_ + 1 > 64) {
    moe_align_small_numel(*kernels_, pdl_supported_, local_topk_ids,
                          num_experts_ + 1, block_m, sorted_ids, expert_ids,
                          post_pad, cu_stream);
  } else {
    ops_.moe_align_block_size(local_topk_ids, num_experts_ + 1, block_m,
                              sorted_ids, expert_ids, post_pad, cumsum, true,
                              false);
  }

  at::Tensor input_q = at::empty_like(hidden_states, fp8_options);
  at::Tensor input_scales = at::empty({rows, hidden_ / kGroup}, scale_options);
  per_token_group_quant(hidden_states, input_q, input_scales);
  at::Tensor gate_up =
      at::empty({valid_tokens, 2 * intermediate_}, hidden_states.options());

  invoke_fused_moe_kernel(
      *kernels_, pdl_supported_, input_q, w13_triton_, gate_up, input_scales,
      w13_scale_triton_, topk_weights, local_topk_ids, sorted_ids, expert_ids,
      post_pad, false, topk, 1, config, cu_stream);
  // These quantization temporaries stop owning storage once the invocation
  // returns. All uses are enqueued on the current stream; the caching
  // allocator can safely reuse it there.
  input_q.reset();
  input_scales.reset();

  at::Tensor intermediate =
      at::empty({valid_tokens, intermediate_}, hidden_states.options());
  // Expert-parallel activation: skip remote expert rows.
  // The down projection masks those rows before consuming its input.
  tvm_ffi_call(activation_filtered_, device_, gate_up, intermediate,
               local_topk_ids.to(at::kInt).view({-1}), std::int64_t{1},
               std::string("silu"));
  // The activation is the final reader of the gate/up result; no owner needs
  // to retain it through the down GEMM.
  gate_up.reset();
  at::Tensor intermediate_q = at::empty_like(intermediate, fp8_options);
  at::Tensor intermediate_scales =
      at::empty({valid_tokens, intermediate_ / kGroup}, scale_options);
  per_token_group_quant(intermediate, intermediate_q, intermediate_scales);
  intermediate.reset();
  at::Tensor expert_output =
      at::empty({rows, topk, hidden_}, hidden_states.options());

  invoke_fused_moe_kernel(
      *kernels_, pdl_supported_, intermediate_q, w2_triton_, expert_output,
      intermediate_scales, w2_scale_triton_, topk_weights, local_topk_ids,
      sorted_ids, expert_ids, post_pad, true, 1, topk, config, cu_stream);
  intermediate_q.reset();
  intermediate_scales.reset();

  at::Tensor output = at::empty_like(hidden_states);
  sum_reduce(expert_output, output, rows, cu_stream);
  return output;
}

at::Tensor
TritonRunnerCore::dequantize_block_weight(const at::Tensor &weight,
                                            const at::Tensor &scale) const {
  at::Tensor expanded = scale.repeat_interleave(kGroup, 0)
                            .repeat_interleave(kGroup, 1)
                            .narrow(0, 0, weight.size(0))
                            .narrow(1, 0, weight.size(1));
  return weight.to(at::kFloat) * expanded;
}

at::Tensor
TritonRunnerCore::reference(const at::Tensor &hidden_states,
                              const at::Tensor &topk_weights,
                              const at::Tensor &local_topk_ids) const {
  at::Tensor output =
      at::zeros_like(hidden_states, hidden_states.options().dtype(at::kFloat));
  const at::Tensor original_w13 = w13_.transpose(1, 2);
  const at::Tensor original_w2 = w2_.transpose(1, 2);
  const at::Tensor original_s13 = w13_scale_.transpose(1, 2);
  const at::Tensor original_s2 = w2_scale_.transpose(1, 2);
  for (std::int64_t row = 0; row < hidden_states.size(0); ++row) {
    for (std::int64_t choice = 0; choice < local_topk_ids.size(1); ++choice) {
      const std::int64_t expert =
          local_topk_ids.index({row, choice}).item<std::int64_t>();
      at::Tensor w13 = dequantize_block_weight(original_w13.select(0, expert),
                                               original_s13.select(0, expert));
      at::Tensor w2 = dequantize_block_weight(original_w2.select(0, expert),
                                              original_s2.select(0, expert));
      at::Tensor first = at::matmul(hidden_states.select(0, row).to(at::kFloat),
                                    w13.transpose(0, 1));
      at::Tensor activated = at::silu(first.narrow(0, 0, intermediate_)) *
                             first.narrow(0, intermediate_, intermediate_);
      at::Tensor value = at::matmul(activated, w2.transpose(0, 1));
      output.select(0, row).add_(
          value * topk_weights.index({row, choice}).item<double>());
    }
  }
  return output.to(hidden_states.scalar_type());
}

} // namespace qvac_grid

namespace qvac_grid {
void TritonRunnerCore::bind_weights(FusedMoE& layer) const {
  layer.w13_weight = w13_triton_;
  layer.w2_weight = w2_triton_;
  layer.w13_weight_scale = w13_scale_triton_;
  layer.w2_weight_scale = w2_scale_triton_;
}
} // namespace qvac_grid
