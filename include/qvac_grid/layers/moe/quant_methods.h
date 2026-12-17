#pragma once
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/layers/moe/marlin_runner.h"
#include "qvac_grid/layers/moe/triton_runner.h"
#include "qvac_grid/layers/moe/flashinfer_cutlass_runner.h"
#include "qvac_grid/layers/moe/method_config.h"
#include "qvac_grid/layers/moe/trtllm_moe_common.h"
#include "qvac_grid/layers/linear/modelopt_fp4_linear.h"

namespace qvac_grid {
// The model supplies the parameter registry. The method prepares the
// runner's packed weights after model-level checkpoint iteration;
// FusedMoE and its runner retain aliases to the same storage.
class Fp8MoEMethod final : public FusedMoEMethodBase {
 public:
  Fp8MoEMethod() = default;
  explicit Fp8MoEMethod(MoeWeightSource source) : source_(std::move(source)) {}
  void create_weights(FusedMoE&) override;
  void process_weights_after_loading(FusedMoE&) override {}
  void create_moe_runner(FusedMoE&, const MoeRunnerConfig&) override;
  StandardCombineInput apply(FusedMoE&, const StandardDispatchOutput&) override;
 private:
  std::optional<MoeWeightSource> source_;
  std::unique_ptr<TritonRunnerCore> core_;
  std::unique_ptr<MoeRunner> runner_;
  MoeQuantInfo quant_;
};
// ModelOpt's TRT-LLM W4A4 path. Checkpoint storage follows the TRT-LLM
// loader: up/gate weights and scales, with the same scalar columns.
// ModelOptFp4Config selects it for --moe-runner-backend flashinfer_trtllm;
// this method has no GPU or model-name dispatch. Modules are supplied by the
// package's runtime recipes.
class ModelOptNvFp4TrtllmMoEMethod final : public FusedMoEMethodBase {
 public:
  ModelOptNvFp4TrtllmMoEMethod() = default;  // Bound from FusedMoE::method_config().
  ModelOptNvFp4TrtllmMoEMethod(Nvfp4MoeWeights, const PackageKernels&);
  TopKOutputFormat topk_output_format() const override { return routing_; }
  bool load_up_proj_weight_first() const override { return true; }
  void create_weights(FusedMoE&) override;
  void process_weights_after_loading(FusedMoE&) override;
  void create_moe_runner(FusedMoE&, const MoeRunnerConfig&) override;
  StandardCombineInput apply(FusedMoE&, const StandardDispatchOutput&) override;
  // With precomputed routing, DeepSeek V4.1's fused MoE post returns wrong output.
  bool takes_global_experts() const override { return true; }
  bool supports_prequantized_rows() const override { return routing_ == TopKOutputFormat::Standard; }
  std::vector<at::Tensor> prequantize_rows(const at::Tensor& x) const override;
  at::Tensor prequant_input_scale() const override { return a1_; }
  void set_prequant_input_scale(const at::Tensor& a1) override;
  bool supports_deferred_finalize() const override { return routing_ == TopKOutputFormat::Bypassed; }
  at::Tensor finalize_deferred(const DeferredFinalizeOutput&, const at::Tensor&) override;
 private:
  Nvfp4MoeWeights weights_;
  TopKOutputFormat routing_ = TopKOutputFormat::Bypassed;
  const PackageKernels* kernels_ = nullptr;
  std::unique_ptr<FlashinferNvfp4Quantizer> quantize_;
  TVMFFISafeCallType function_ = nullptr;
  std::unique_ptr<TrtllmMoEFinalize> finalize_;
  at::Tensor input_scale_inv_, g1_alpha_, g1_scale_c_, g2_alpha_, clamp_;
  // GEMM1 input scale a1 (max over this rank's experts) and the gate/up weight
  // globals and a2 the alphas derive from, for set_prequant_input_scale.
  at::Tensor a1_, a2_, gate_global_, up_global_;
  std::optional<double> swiglu_limit_;
  std::unique_ptr<MoeRunner> runner_;
  MoeQuantInfo quant_;
  // Recorded trtllm_fp4_block_scale_moe winners (package tuning).
  std::unique_ptr<AutotuneTable> tuning_;
  AutotuneTable::TrtllmMoeShape tuned_shape_{};
};
class ModelOptNvFp4FusedMoEMethod final : public FusedMoEMethodBase {
 public:
  ModelOptNvFp4FusedMoEMethod() : deferred_(true) {}
  explicit ModelOptNvFp4FusedMoEMethod(MoeWeightSource source) : source_(std::move(source)) {}
  ModelOptNvFp4FusedMoEMethod(Nvfp4MoeWeights weights, MarlinMoeKernels kernels,
      at::ScalarType activation_dtype, int64_t num_sms, bool supports_bf16_atomic_add);
  void create_weights(FusedMoE&) override;
  void process_weights_after_loading(FusedMoE&) override;
  void create_moe_runner(FusedMoE&, const MoeRunnerConfig&) override;
  StandardCombineInput apply(FusedMoE&, const StandardDispatchOutput&) override;
 private:
  bool deferred_ = false;
  // Marlin storage in the checkpoint layout from a model's weight source,
  // with the package's Marlin kernels and the device's SM count.
  void bind_marlin_source(const FusedMoE&, const MoeMethodConfig&);
  void create_marlin_weights(FusedMoE&);
  void create_marlin_runner(const MoeRunnerConfig&);
  StandardCombineInput apply_marlin(FusedMoE&, const StandardDispatchOutput&);
  std::optional<MoeWeightSource> source_;
  Nvfp4MoeWeights marlin_weights_;
  MarlinMoeKernels marlin_kernels_;
  at::ScalarType activation_dtype_ = at::kBFloat16;
  int64_t num_sms_ = 0;
  bool bf16_atomic_add_ = false;
  // The source's parameter registry, rebound to the prepared Marlin tensors
  // so no checkpoint-layout copy outlives preparation.
  ModelWeights* marlin_registry_ = nullptr;
  std::string marlin_prefix_;
  std::unique_ptr<FlashinferCutlassRunner> kernel_;
  std::unique_ptr<MoeRunner> runner_;
  MoeQuantInfo quant_;
};
} // namespace qvac_grid
