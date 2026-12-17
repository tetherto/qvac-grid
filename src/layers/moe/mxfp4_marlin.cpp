#include "qvac_grid/layers/moe/mxfp4_marlin.h"
#include <stdexcept>
#include <vector>
namespace qvac_grid {
at::Tensor marlin_permute_scale(const at::Tensor &source, std::int64_t size_n) {
  static const std::vector<std::int64_t> scale_permutation = [] {
    std::vector<std::int64_t> result;
    result.reserve(64);
    for (std::int64_t i = 0; i < 8; ++i)
      for (std::int64_t j = 0; j < 8; ++j)
        result.push_back(i + 8 * j);
    return result;
  }();
  const auto index_options =
      at::TensorOptions().device(source.device()).dtype(at::kLong);
  at::Tensor first_index = at::tensor(scale_permutation, index_options);
  at::Tensor result = source.to(at::kBFloat16)
                          .transpose(0, 1)
                          .contiguous()
                          .reshape({-1, 64})
                          .index_select(1, first_index)
                          .reshape({-1, size_n});
  at::Tensor second_index = at::tensor({0, 2, 1, 3}, index_options);
  return result.reshape({-1, 4})
      .index_select(1, second_index)
      .reshape_as(result)
      .to(at::kFloat8_e8m0fnu)
      .contiguous();
}

Mxfp4MarlinMoEMethod::Mxfp4MarlinMoEMethod(Mxfp4MoeWeights weights,
                                           MarlinMoeKernels kernels,
                                           int64_t num_sms)
    : weights_(std::move(weights)), kernels_(std::move(kernels)),
      num_sms_(num_sms) {}
void Mxfp4MarlinMoEMethod::create_weights(FusedMoE &layer) {
  if (deferred_) {
    const auto& b = layer.method_config();
    weights_ = b.mxfp4; kernels_ = b.marlin; num_sms_ = b.num_sms;
    deferred_ = false;
  }
  const auto &c = layer.config();
  if (c.activation != "silu" || !c.is_gated || c.apply_router_weight_on_input ||
      c.silu_mul_keep_fp32 || c.num_fused_shared_experts ||
      c.routed_scaling_factor ||
      (c.num_experts != c.num_local_experts && !layer.local_expert_mapping().defined()) ||
      !c.swiglu_limit || *c.swiglu_limit <= 0 || c.hidden_size % 64 ||
      c.intermediate_size_per_partition <= 0 || num_sms_ <= 0)
    throw std::invalid_argument(
        "MXFP4 Marlin: unsupported activation, routing, expert partition or "
        "hidden size not divisible by 64");
  if (!kernels_.marlin_repack || !kernels_.marlin_moe_gemm ||
      !kernels_.moe_align_single_token || !kernels_.moe_align_block_size ||
      !kernels_.silu_and_mul_with_activation_rounding || !kernels_.topk_sum)
    throw std::invalid_argument(
        "MXFP4 Marlin: required package kernel missing");
}
void Mxfp4MarlinMoEMethod::process_weights_after_loading(FusedMoE &layer) {
  // Gated experts, no bias: pad each w13 shard and w2 to the padded
  // intermediate size, scales normalized to BF16 first (numerical zero
  // padding), then repack. Under expert parallelism the layer holds its rank's
  // local experts only.
  const auto &config = layer.config();
  const std::int64_t count = config.num_local_experts;
  const std::int64_t hidden = config.hidden_size;
  const std::int64_t intermediate = config.intermediate_size_per_partition;
  if (weights_.w13.dim() != 3 || weights_.w2.dim() != 3 ||
      weights_.s13.dim() != 3 || weights_.s2.dim() != 3 ||
      weights_.w13.sizes() != at::IntArrayRef({count, 2 * intermediate, hidden / 2}) ||
      weights_.w2.sizes() != at::IntArrayRef({count, hidden, intermediate / 2}) ||
      weights_.s13.sizes() != at::IntArrayRef({count, 2 * intermediate, hidden / 32}) ||
      weights_.s2.size(0) != count || weights_.s2.size(1) != hidden ||
      weights_.s2.size(2) * 32 < intermediate)
    throw std::invalid_argument("MXFP4 Marlin: invalid logical expert weight shapes");
  const std::int64_t padded = hidden % 128 == 0 ? (intermediate + 63) / 64 * 64
                                                : (intermediate + 127) / 128 * 128;
  const auto pad13 = [&](const at::Tensor &x) {
    if (padded == intermediate) return x;
    auto result = at::zeros({count, 2, padded, x.size(2)}, x.options());
    result.narrow(2, 0, intermediate).copy_(x.view({count, 2, intermediate, x.size(2)}));
    return result.view({count, 2 * padded, x.size(2)});
  };
  const auto pad2 = [&](const at::Tensor &x, std::int64_t packing) {
    if (padded == intermediate) return x;
    auto result = at::zeros({count, hidden, padded / packing}, x.options());
    result.narrow(2, 0, x.size(2)).copy_(x);
    return result;
  };
  const at::Tensor w13_source = pad13(weights_.w13);
  const at::Tensor w2_source = pad2(weights_.w2, 2);
  const at::Tensor s13_source =
      padded == intermediate ? weights_.s13 : pad13(weights_.s13.to(at::kBFloat16));
  const at::Tensor s2_source =
      padded == intermediate ? weights_.s2 : pad2(weights_.s2.to(at::kBFloat16), 32);
  weights_ = {}; // consumed loader tensors must not retain a second expert copy
  std::vector<at::Tensor> w13;
  std::vector<at::Tensor> w2;
  std::vector<at::Tensor> s13;
  std::vector<at::Tensor> s2;
  w13.reserve(count);
  w2.reserve(count);
  s13.reserve(count);
  s2.reserve(count);
  for (std::int64_t expert = 0; expert < count; ++expert) {
    w13.emplace_back(kernels_.marlin_repack(
        w13_source.select(0, expert).view(at::kInt).transpose(0, 1).contiguous(),
        hidden, 2 * padded));
    w2.emplace_back(kernels_.marlin_repack(
        w2_source.select(0, expert).view(at::kInt).transpose(0, 1).contiguous(),
        padded, hidden));
    s13.emplace_back(marlin_permute_scale(s13_source.select(0, expert), 2 * padded));
    s2.emplace_back(marlin_permute_scale(s2_source.select(0, expert), hidden));
  }
  layer.w13_weight = at::stack(w13).contiguous();
  layer.w2_weight = at::stack(w2).contiguous();
  layer.w13_weight_scale = at::stack(s13).contiguous();
  layer.w2_weight_scale = at::stack(s2).contiguous();
}
MarlinMoeQuantInfo build_marlin_moe_quant_info(const FusedMoE &layer) {
  MarlinMoeQuantInfo q;
  q.w13_qweight = layer.w13_weight;
  q.w2_qweight = layer.w2_weight;
  q.w13_scales = layer.w13_weight_scale;
  q.w2_scales = layer.w2_weight_scale;
  return q;
}
void Mxfp4MarlinMoEMethod::create_moe_runner(FusedMoE &,
                                             const MoeRunnerConfig &config) {
  runner_ = make_marlin_moe_runner(config, kernels_, num_sms_);
}
StandardCombineInput
Mxfp4MarlinMoEMethod::apply(FusedMoE &layer,
                            const StandardDispatchOutput &input) {
  if (input.hidden_states.scalar_type() != at::kBFloat16)
    throw std::invalid_argument(
        "MXFP4 Marlin: packaged activation path requires BF16");
  return runner_->run(input, build_marlin_moe_quant_info(layer));
}
} // namespace qvac_grid
