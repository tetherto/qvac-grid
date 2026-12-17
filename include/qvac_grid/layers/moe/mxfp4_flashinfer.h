#pragma once
#include "qvac_grid/layers/moe/mxfp4_marlin.h"

namespace qvac_grid {
class PackageKernels;
void validate_mxfp4_flashinfer_dimensions(int64_t hidden, int64_t intermediate);
// FlashInfer SM90 W4A16: raw E8M0 scales and packed E2M1 weights.
// The loader supplies [gate; up]; post-load processing installs [up; gate].
class Mxfp4FlashinferCutlassMoEMethod final : public FusedMoEMethodBase {
public:
  Mxfp4FlashinferCutlassMoEMethod();
  Mxfp4FlashinferCutlassMoEMethod(Mxfp4MoeWeights, const PackageKernels&,
                                 int64_t tp_size = 1, int64_t tp_rank = 0);
  ~Mxfp4FlashinferCutlassMoEMethod();
  void create_weights(FusedMoE&) override;
  void process_weights_after_loading(FusedMoE&) override;
  void create_moe_runner(FusedMoE&, const MoeRunnerConfig&) override;
  StandardCombineInput apply(FusedMoE&, const StandardDispatchOutput&) override;
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
// FlashInfer's group-32 E8M0 scale layout, using ATen only.
at::Tensor interleave_mxfp4_scales(const at::Tensor&);
} // namespace qvac_grid
