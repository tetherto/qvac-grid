#pragma once
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/kernels/package_kernels.h"

#include <array>
#include <memory>
#include <utility>

namespace qvac_grid {
// Fp8MoEMethod on --moe-runner-backend flashinfer_trtllm with block
// quantization (Fp8Config weight_block_size [128, 128], fp32 scales):
// fused_experts_none_to_flashinfer_trtllm_fp8's block_quant branch, i.e.
// FlashInfer trtllm_fp8_block_scale_moe with Fp8QuantizationType.DeepSeekFp8.
// Fp8Config::get_quant_method selects it from the resolved runner (the SM100
// DeepSeek-family default, resolve_sm100_family_moe_runner_backend).
//
// Weights (create_weights allocates them on the binding's device; the model
// registers and loads them):
//   w13_weight        [E, 2I, H] float8_e4m3fn, rows [up; gate]
//   w13_weight_scale  [E, 2I/128, H/128] float32 (checkpoint weight_scale_inv)
//   w2_weight         [E, H, I] float8_e4m3fn
//   w2_weight_scale   [E, H/128, I/128] float32
// This runner holds w1/w3 swapped, for the weights and their scales alike:
// register both w13 tensors with
// FusedMoE::register_expert_parameter(..., reverse=true). Post-load processing
// shuffles the weights into the BlockMajorK layout the kernel runs and
// materializes the optional gemm1 clamp.
//
// Routing: bypassed top-k only (TopKOutputFormat::Bypassed). The kernel runs
// the model's routing_method_type (DeepSeekV3 for noaux_tc sigmoid routing)
// on the FP32 router logits with the correction bias, n_group/topk_group,
// renormalization and routed_scaling_factor.
// Activations are quantized per token and 128 columns with fp32 column-major
// scales (per_token_group_quant_fp8(column_major_scales=True)).
class Fp8BlockFlashinferTrtllmMoEMethod final : public FusedMoEMethodBase {
 public:
  explicit Fp8BlockFlashinferTrtllmMoEMethod(std::array<std::int64_t, 2> weight_block_size);
  TopKOutputFormat topk_output_format() const override { return TopKOutputFormat::Bypassed; }
  void create_weights(FusedMoE&) override;
  void process_weights_after_loading(FusedMoE&) override;
  void create_moe_runner(FusedMoE&, const MoeRunnerConfig&) override;
  StandardCombineInput apply(FusedMoE&, const StandardDispatchOutput&) override;
  // No deferred finalize for FP8 experts.

  // The package module that quantizes BF16 activations to FP8 E4M3 with fp32
  // column-major scales; `pdl` selects programmatic dependent launch.
  [[nodiscard]] static std::string activation_quant_module(std::int64_t group_size, bool pdl);

  // The method's activation quantization: [M, H] BF16 -> e4m3 rows and
  // row-major fp32 1x128 scales [M, H/128], or with `by_group` the scales as
  // the kernels take them, [H/128, M].
  std::pair<at::Tensor, at::Tensor> quantize_rows(const at::Tensor& x, bool by_group = false) const;
  // The fused-routing kernel (as apply()) on rows already quantized by
  // quantize_rows, e.g. gathered from other ranks in that form: a_q [M, H]
  // e4m3, a_sf_rows [M, H/128] fp32, router logits [M, experts] and the
  // model's routing configuration. Returns [M, H] BF16.
  at::Tensor run_prequantized(FusedMoE& layer, const at::Tensor& a_q, const at::Tensor& a_sf_rows,
                              const at::Tensor& logits, const TopKConfig& routing);
  // trtllm_fp8_block_scale_routed_moe (RoutingInputMode.UnpackedPrecomputed)
  // on BF16 rows with materialized routing: ids [M, K] int32 (-1: the row
  // takes no expert, as padding rows), weights [M, K] carrying the routed
  // scaling factor, BF16 (the fused router's own weight type, so its rows
  // finalize as the fused call's) or fp32. Returns [M, H] BF16.
  at::Tensor run_routed_rows(FusedMoE& layer, const at::Tensor& x, const at::Tensor& ids,
                             const at::Tensor& weights);
  // The same on rows already quantized by quantize_rows, with its `by_group`.
  at::Tensor run_routed_prequantized(FusedMoE& layer, const at::Tensor& a_q, const at::Tensor& a_sf,
                                     const at::Tensor& ids, const at::Tensor& weights, const at::Tensor& given = {},
                                     bool by_group = false);

 private:
  at::Tensor launch_routed(FusedMoE& layer, const at::Tensor& a_q, const at::Tensor& a_sf_t,
                           const at::Tensor& ids, const at::Tensor& weights, const at::Tensor& given = {});
  StandardCombineInput run(FusedMoE&, const StandardDispatchOutput&, const MoeRunnerConfig&);
  std::int64_t block_k_ = 128;
  const PackageKernels* kernels_ = nullptr;
  at::Device device_{at::kCPU};
  bool pdl_ = false;
  TVMFFISafeCallType function_ = nullptr, quantize_ = nullptr;
  at::Tensor gemm1_clamp_limit_;
  std::unique_ptr<AutotuneTable> tuning_;
  AutotuneTable::TrtllmMoeShape tuned_shape_{};
  std::unique_ptr<MoeRunner> runner_;
  MoeQuantInfo quant_;
};
}  // namespace qvac_grid
