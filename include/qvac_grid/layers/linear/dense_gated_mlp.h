#pragma once

#include "qvac_grid/model_loader/model_weights.h"

#include <ATen/cuda/CUDAEvent.h>

#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/layers/linear/linear.h"
#include "qvac_grid/layers/linear/modelopt_fp4_linear.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

#include <ATen/ATen.h>

#include <memory>
#include <string>
#include <vector>

namespace qvac_grid {

// Dense gated MLP: gate_up_proj (MergedColumnParallelLinear), SiLU(gate) * up,
// down_proj (RowParallelLinear, reduce_results=False). With fuse_silu_fp4
// (both projections NVFP4) the activation and down_proj's input quantization
// run as one FlashInfer kernel; otherwise the sglang JIT act_and_mul runs and
// down_proj quantizes its own input.
class DenseGatedMlp final {
 public:
  DenseGatedMlp(ModelWeights& weights, const QuantizationConfig* quant_config,
                const std::string& prefix, std::int64_t hidden_size,
                std::int64_t intermediate_size, bool fuse_silu_fp4,
                const PackageKernels& kernels, const AutotuneTable& tuning,
                const at::Device& device, std::int64_t tp_rank = 0, std::int64_t tp_size = 1,
                std::optional<double> swiglu_limit = {});

  [[nodiscard]] at::Tensor forward(const at::Tensor& x) const;
  // Intermediate output, for fixtures.
  [[nodiscard]] at::Tensor gate_up(const at::Tensor& x) const { return gate_up_.forward(x); }
  [[nodiscard]] at::Tensor down(const at::Tensor& gate_up) const;
  [[nodiscard]] bool fused_silu_fp4() const noexcept { return fused_; }

 private:
  const PackageKernels& kernels_;
  MergedColumnParallelLinear gate_up_;
  RowParallelLinear down_;
  bool fused_;
  std::optional<double> swiglu_limit_;
  mutable at::cuda::CUDAEvent activation_ready_;
};

}  // namespace qvac_grid
