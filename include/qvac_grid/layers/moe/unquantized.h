#pragma once
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/autotune_table.h"

namespace qvac_grid {
// UnquantizedFusedMoEMethod. The layer's resolved runner selects its path:
// - flashinfer_trtllm (use_flashinfer_trtllm_moe): BF16 block-layout weights
//   and FlashInfer's trtllm_bf16_moe with its fused (bypassed) router;
// - flashinfer_trtllm_routed (not implemented) is rejected;
// - otherwise the ordinary Triton runner (flashinfer_cutlass, deep_gemm,
//   triton_kernels and lora_* unquantized paths are not implemented and keep
//   this runner). Package data records the tuned Triton up/down maps
//   (including an explicitly empty map when there is no tuned map). Shapes
//   and swap-AB capability belong to that data.
class UnquantizedFusedMoEMethod final : public FusedMoEMethodBase {
 public:
  // `tables` is the package's unquantized_moe data (Triton runner only).
  UnquantizedFusedMoEMethod(const PackageKernels&, const at::Device&, const json::Value& tables,
      std::string_view runner_backend = {});
  // Whether `runner_backend` selects use_flashinfer_trtllm_moe; throws for
  // runners whose unquantized path is not supported.
  static bool uses_flashinfer_trtllm(std::string_view runner_backend);
  TopKOutputFormat topk_output_format() const override {
    return trtllm_ ? TopKOutputFormat::Bypassed : TopKOutputFormat::Standard;
  }
  void create_weights(FusedMoE&) override;
  void process_weights_after_loading(FusedMoE&) override;
  void create_moe_runner(FusedMoE&, const MoeRunnerConfig&) override;
  StandardCombineInput apply(FusedMoE&, const StandardDispatchOutput&) override;
  void prepare_kernels(FusedMoE&, std::int64_t max_tokens) override;
 private:
  StandardCombineInput run(FusedMoE&, const StandardDispatchOutput&);
  StandardCombineInput run_trtllm(FusedMoE&, const StandardDispatchOutput&, const MoeRunnerConfig&);
  bool trtllm_ = false;
  TVMFFISafeCallType trtllm_function_ = nullptr;
  std::unique_ptr<AutotuneTable> trtllm_tuning_;
  AutotuneTable::TrtllmMoeShape trtllm_shape_{};
  const PackageKernels& kernels_;
  at::Device device_;
  json::Value tables_, up_, down_;
  bool pdl_ = false, swap_ab_ = false;
  TVMFFISafeCallType activation_ = nullptr;
  std::shared_ptr<AotLibrary> sum_library_;
  std::function<void(const at::Tensor&, int64_t, int64_t, at::Tensor&, at::Tensor&,
      at::Tensor&, at::Tensor&)> align_;
  std::function<void(const at::Tensor&, at::Tensor&, double)> sum_;
  std::unique_ptr<MoeRunner> runner_;
  MoeQuantInfo quant_;
};
}  // namespace qvac_grid
