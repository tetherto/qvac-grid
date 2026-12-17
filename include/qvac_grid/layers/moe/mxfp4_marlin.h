#pragma once
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/layers/moe/marlin_runner.h"
#include "qvac_grid/layers/moe/method_config.h"
namespace qvac_grid {
at::Tensor marlin_permute_scale(const at::Tensor &, std::int64_t size_n);
class Mxfp4MarlinMoEMethod final : public FusedMoEMethodBase {
public:
  Mxfp4MarlinMoEMethod() : deferred_(true) {}
  Mxfp4MarlinMoEMethod(Mxfp4MoeWeights weights, MarlinMoeKernels kernels,
                       int64_t num_sms);
  void create_weights(FusedMoE &) override;
  void process_weights_after_loading(FusedMoE &) override;
  void create_moe_runner(FusedMoE &, const MoeRunnerConfig &) override;
  StandardCombineInput apply(FusedMoE &,
                             const StandardDispatchOutput &) override;

private:
  bool deferred_ = false;
  Mxfp4MoeWeights weights_;
  MarlinMoeKernels kernels_;
  int64_t num_sms_ = 0;
  std::unique_ptr<MoeRunner> runner_;
};
MarlinMoeQuantInfo build_marlin_moe_quant_info(const FusedMoE &);
} // namespace qvac_grid
