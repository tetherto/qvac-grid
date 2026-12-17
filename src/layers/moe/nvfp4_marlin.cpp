#include "qvac_grid/layers/moe/quant_methods.h"
#include "qvac_grid/layers/moe/checkpoint_weights.h"
#include "qvac_grid/layers/quantization/nvfp4_marlin.h"
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace qvac_grid {
ModelOptNvFp4FusedMoEMethod::ModelOptNvFp4FusedMoEMethod(
    Nvfp4MoeWeights weights, MarlinMoeKernels kernels, at::ScalarType dtype,
    int64_t num_sms, bool bf16_atomic_add)
    : marlin_weights_(std::move(weights)), marlin_kernels_(std::move(kernels)),
      activation_dtype_(dtype), num_sms_(num_sms), bf16_atomic_add_(bf16_atomic_add) {}

void ModelOptNvFp4FusedMoEMethod::bind_marlin_source(const FusedMoE& layer,
                                                     const MoeMethodConfig& b) {
  const auto& s = *b.source;
  const auto& c = layer.config();
  if (!marlin_kernels_.marlin_moe_gemm) {
    if (!b.kernels)
      throw std::invalid_argument("NVFP4 Marlin: a checkpoint weight source needs the kernel package");
    marlin_kernels_ = make_marlin_moe_kernels(*b.kernels);
  }
  if (num_sms_ <= 0) {
    int sms = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, s.device.index()));
    num_sms_ = sms;
  }
  // fused_marlin_moe reduces with atomic adds for FP16, or BF16 on compute
  // capability 9.0 and newer.
  bf16_atomic_add_ = bf16_atomic_add_ || b.capability >= 90;
  marlin_weights_ = bind_nvfp4_expert_source(s, c.num_experts, c.num_local_experts);
  if (s.weights) {
    marlin_registry_ = s.weights;
    marlin_prefix_ = s.prefix;
  }
}
void ModelOptNvFp4FusedMoEMethod::create_marlin_weights(FusedMoE& layer) {
  const auto& c = layer.config();
  // fused_marlin_moe's gated SiLU, with or without a clamp limit.
  if (c.activation != "silu" || !c.is_gated || c.apply_router_weight_on_input ||
      c.silu_mul_keep_fp32 || c.num_local_experts <= 0 || c.num_experts % c.num_local_experts ||
      num_sms_ <= 0 || (activation_dtype_ != at::kHalf && activation_dtype_ != at::kBFloat16))
    throw std::invalid_argument("NVFP4 Marlin: unsupported activation, expert partition or dtype");
  const auto h = c.hidden_size, i = c.intermediate_size_per_partition, e = c.num_local_experts;
  // Gated MoE has no padding in the Marlin layer preparation.
  if (!((2*i % 64 == 0 && h % 128 == 0) || (2*i % 128 == 0 && h % 64 == 0)) ||
      !((h % 64 == 0 && i % 128 == 0) || (h % 128 == 0 && i % 64 == 0)))
    throw std::invalid_argument("NVFP4 Marlin: unsupported gated expert tile dimensions");
  const auto check = [&](const at::Tensor& t, at::ScalarType dtype, at::IntArrayRef shape) {
    if (!t.defined() || t.scalar_type() != dtype || t.sizes() != shape ||
        t.device() != marlin_weights_.w13.device() || !t.is_contiguous())
      throw std::invalid_argument("NVFP4 Marlin: invalid checkpoint expert storage");
  };
  check(marlin_weights_.w13, at::kByte, {e, 2*i, h/2});
  check(marlin_weights_.w2, at::kByte, {e, h, i/2});
  check(marlin_weights_.s13, at::kFloat8_e4m3fn, {e, 2*i, h/16});
  check(marlin_weights_.s2, at::kFloat8_e4m3fn, {e, h, i/16});
  // Unused Marlin swizzles are left absent.
  if (!marlin_weights_.g13.defined() ||
      (marlin_weights_.g13.sizes() != at::IntArrayRef{e, 2} &&
       marlin_weights_.g13.sizes() != at::IntArrayRef{e}))
    throw std::invalid_argument("NVFP4 Marlin: expected per-expert gate/up global scales");
  check(marlin_weights_.g2, at::kFloat, {e});
  if (marlin_weights_.g13.scalar_type() != at::kFloat ||
      marlin_weights_.g13.device() != marlin_weights_.w13.device())
    throw std::invalid_argument("NVFP4 Marlin: invalid gate/up global scales");
  if (!marlin_kernels_.marlin_repack || !marlin_kernels_.marlin_moe_gemm ||
      !marlin_kernels_.moe_align_single_token || !marlin_kernels_.moe_align_block_size ||
      !(c.swiglu_limit ? bool(marlin_kernels_.silu_and_mul_with_activation_rounding)
                       : bool(marlin_kernels_.silu_and_mul)) ||
      !marlin_kernels_.moe_sum_reduce)
    throw std::invalid_argument("NVFP4 Marlin: the package lacks a required kernel");
  layer.w13_weight = marlin_weights_.w13;
  layer.w2_weight = marlin_weights_.w2;
  layer.w13_weight_scale = marlin_weights_.s13;
  layer.w2_weight_scale = marlin_weights_.s2;
  layer.w13_weight_scale_2 = marlin_weights_.g13;
  layer.w2_weight_scale_2 = marlin_weights_.g2;
  layer.w13_input_scale = marlin_weights_.input13;
  layer.w2_input_scale = marlin_weights_.input2;
  marlin_weights_ = {};
}
void ModelOptNvFp4FusedMoEMethod::process_weights_after_loading(FusedMoE& layer) {
  if (source_) return; // Existing CUTLASS weight lifecycle.
  auto globals = layer.w13_weight_scale_2;
  if (globals.dim() == 2) {
    if (!at::allclose(globals.select(1, 0), globals.select(1, 1)))
      std::cerr << "w1_weight_scale_2 must match w3_weight_scale_2. Accuracy may be affected.\n";
    globals = globals.select(1, 0).contiguous();
  }
  // Keep loader-format tensors alive for the whole preparation. Repacking both
  // weights precedes conversion of either scale.
  const auto w13 = layer.w13_weight, w2 = layer.w2_weight;
  const auto s13 = layer.w13_weight_scale, s2 = layer.w2_weight_scale;
  const auto g2 = layer.w2_weight_scale_2;
  layer.workspace = at::zeros({num_sms_ * 4}, w13.options().dtype(at::kInt));
  const auto repack = [&](const at::Tensor& w) {
    std::vector<at::Tensor> packed;
    const auto n = w.size(1), k = w.size(2)*2;
    at::Tensor qweight;
    for (int64_t e = 0; e < w.size(0); ++e) {
      qweight = w[e].view(at::kInt).transpose(0, 1).contiguous();
      packed.push_back(marlin_kernels_.marlin_repack(qweight, k, n));
    }
    return at::stack(packed);
  };
  const auto permute_scales = [&](const at::Tensor& source) {
    const auto s = source.to(activation_dtype_);
    std::vector<at::Tensor> scales;
    const auto n = s.size(1);
    const auto index_options = s.options().dtype(at::kLong);
    std::vector<int64_t> order;
    for (int64_t a = 0; a < 8; ++a) for (int64_t b = 0; b < 8; ++b) order.push_back(a + 8*b);
    auto indices = at::tensor(order, index_options);
    at::Tensor scale, marlin_scales;
    for (int64_t e = 0; e < s.size(0); ++e) {
      scale = s[e].transpose(0, 1).contiguous();
      marlin_scales = scale.reshape({-1, 64}).index_select(1, indices).reshape({-1, n});
      scales.push_back(nvfp4_marlin_process_scales(marlin_scales));
    }
    return at::stack(scales);
  };
  layer.w13_weight = repack(w13);
  layer.w2_weight = repack(w2);
  layer.w13_weight_scale = permute_scales(s13);
  layer.w2_weight_scale = permute_scales(s2);
  layer.w13_weight_scale_2 = nvfp4_marlin_process_global_scale(globals.to(activation_dtype_));
  layer.w2_weight_scale_2 = nvfp4_marlin_process_global_scale(g2.to(activation_dtype_));
  if (marlin_registry_) {
    // named_parameters keeps aliases to the prepared storage, not a second
    // checkpoint-layout copy of the experts.
    alias_prepared_experts(*marlin_registry_, marlin_prefix_, layer);
    marlin_registry_ = nullptr;
  }
}
void ModelOptNvFp4FusedMoEMethod::create_marlin_runner(const MoeRunnerConfig& config) {
  runner_ = make_marlin_moe_runner(config, marlin_kernels_, num_sms_);
}
StandardCombineInput ModelOptNvFp4FusedMoEMethod::apply_marlin(
    FusedMoE& layer, const StandardDispatchOutput& input) {
  if (input.hidden_states.scalar_type() != activation_dtype_)
    throw std::invalid_argument("NVFP4 Marlin: activation dtype differs from prepared scales");
  MarlinMoeQuantInfo q;
  q.w13_qweight = layer.w13_weight; q.w2_qweight = layer.w2_weight;
  q.w13_scales = layer.w13_weight_scale; q.w2_scales = layer.w2_weight_scale;
  q.w13_global_scale = layer.w13_weight_scale_2; q.w2_global_scale = layer.w2_weight_scale_2;
  q.use_atomic_add = activation_dtype_ == at::kHalf || bf16_atomic_add_;
  return runner_->run(input, q);
}
} // namespace qvac_grid
