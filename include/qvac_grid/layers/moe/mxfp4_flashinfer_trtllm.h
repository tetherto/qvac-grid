#pragma once
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/layers/quantization/mxfp8_quantize.h"
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/layers/moe/method_config.h"
#include "qvac_grid/layers/moe/trtllm_moe_common.h"

#include <memory>

namespace qvac_grid {
// FlashInfer TRT-LLM-Gen MoE with E2M1 weights, group-32 E8M0 scales and
// MXFP8 activations. Fp8Config selects it for flashinfer_mxfp4 outside
// SM90/SM12x. The package supplies the trtllm_fused_moe module.
//
// Post-load processing pads each TP-local intermediate to 128, swaps w1/w3,
// then applies the epilogue_tile_m=128 row shuffle, gated interleave
// and block_scale_interleave per expert.
//
// trtllm_fp4_block_scale_routed_moe uses precomputed top-k with routed scaling
// folded into the weights. configure_bypassed_topk routing is rejected.
class Mxfp4FlashinferTrtllmMoEMethod final : public FusedMoEMethodBase {
 public:
  Mxfp4FlashinferTrtllmMoEMethod() = default;  // Bound by FusedMoE::method_config().
  Mxfp4FlashinferTrtllmMoEMethod(Mxfp4MoeWeights, const PackageKernels&);
  void create_weights(FusedMoE&) override;
  void process_weights_after_loading(FusedMoE&) override;
  void create_moe_runner(FusedMoE&, const MoeRunnerConfig&) override;
  StandardCombineInput apply(FusedMoE&, const StandardDispatchOutput&) override;
  // Deferred finalize with standard DeepseekV2MoE routing. The triple keeps
  // the caller's top-k weights.
  bool supports_deferred_finalize() const override { return true; }
  at::Tensor finalize_deferred(const DeferredFinalizeOutput&, const at::Tensor&) override;
  // Routed input: MXFP8 [M, H] values and linear [M, H/32] scales.
  [[nodiscard]] Mxfp8Activation quantize_routed_input(const at::Tensor& hidden_states) const;

 private:
  Mxfp4MoeWeights weights_;
  const PackageKernels* kernels_ = nullptr;
  std::unique_ptr<FlashinferMxfp8Quantizer> quantize_;
  TVMFFISafeCallType function_ = nullptr;
  std::unique_ptr<TrtllmMoEFinalize> finalize_;
  // gemm1_clamp_limit and unit FP32 output scales.
  at::Tensor gemm1_clamp_limit_, output1_scale_scalar_, output1_scale_gate_scalar_,
      output2_scale_scalar_;
  // Kernel's padded TP-local intermediate size.
  std::int64_t intermediate_size_ = 0;
  std::unique_ptr<MoeRunner> runner_;
  MoeQuantInfo quant_;
  // Package tuning for trtllm_fp4_block_scale_moe.
  std::unique_ptr<AutotuneTable> tuning_;
  AutotuneTable::TrtllmMoeShape tuned_shape_{};
};
}  // namespace qvac_grid
