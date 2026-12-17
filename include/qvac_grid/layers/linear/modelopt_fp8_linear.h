#pragma once

#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/layers/linear/linear_partition.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

#include <ATen/ATen.h>

#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

namespace qvac_grid {

// ModelOpt static per-tensor FP8 W8A8 linear as it runs on SM12x:
//
// load:    fused shards are dequantized to fp16 with their own scale and
//          requantized to the largest weight scale, input_scale = max over
//          shards, alpha = input_scale * weight_scale.
// forward: x -> _static_quant_fp8 (Triton) -> the first of:
//          M == 1 and a supported GEMV shape: sm120_fp8_gemv (sglang JIT);
//          an (M, K, N) of the KDA production table, when the package ships
//          the KDA CUTLASS skinny GEMM (used on compute capability 12.0
//          only, so only the SM120 package has it);
//          otherwise FlashInfer bmm_fp8 on cuBLASLt with the recorded
//          autotuner tactic (an index into cuBLASLt's heuristic list for the
//          runtime shape), or cuBLASLt's top heuristic when untuned.
class ModelOptFp8Linear final {
 public:
  // `shards` are checkpoint module prefixes whose weights are concatenated
  // along the output dimension, in order.
  ModelOptFp8Linear(TorchCheckpoint& checkpoint, const std::vector<std::string>& shards,
                    const PackageKernels& kernels, const AutotuneTable& tuning,
                    const at::Device& device, LinearPartition partition = {});
  // ModelOptFp8LinearMethod.process_weights_after_loading from the loaded
  // parameters: `weight` [N, K] FP8 holds the shards of `logical_widths`
  // rows, `weight_scale` and `input_scale` one fp32 scale per shard.
  ModelOptFp8Linear(at::Tensor weight, const at::Tensor& weight_scale,
                    const at::Tensor& input_scale,
                    const std::vector<std::int64_t>& logical_widths,
                    const PackageKernels& kernels, const AutotuneTable& tuning,
                    const at::Device& device);

  // x: [M, K] bf16 contiguous. Returns [M, N] bf16.
  [[nodiscard]] at::Tensor forward(const at::Tensor& x) const;

  [[nodiscard]] std::int64_t in_features() const noexcept { return in_features_; }
  [[nodiscard]] std::int64_t out_features() const noexcept { return out_features_; }
  // Processed parameters, for fixtures.
  [[nodiscard]] const at::Tensor& weight() const noexcept { return weight_; }
  [[nodiscard]] const at::Tensor& weight_scale() const noexcept { return weight_scale_; }
  [[nodiscard]] const at::Tensor& input_scale() const noexcept { return input_scale_; }

  [[nodiscard]] static bool gemv_supported(std::int64_t m, std::int64_t n,
                                           std::int64_t k);
  // The KDA production shape table.
  [[nodiscard]] static bool kda_skinny_gemm_shape(std::int64_t m, std::int64_t k,
                                                  std::int64_t n);

 private:
  void initialize(at::Tensor weight, const at::Tensor& weight_scale,
                  const at::Tensor& input_scale,
                  const std::vector<std::int64_t>& logical_widths);
  at::Tensor static_quant(const at::Tensor& x) const;
  at::Tensor bmm(const at::Tensor& quantized) const;

  const PackageKernels& kernels_;
  const AutotuneTable& tuning_;
  at::Device device_;
  std::int64_t in_features_ = 0;
  std::int64_t out_features_ = 0;
  at::Tensor weight_;        // fp8 [N, K] storage
  at::Tensor weight_scale_;  // fp32 0-dim (max over shards)
  at::Tensor input_scale_;   // fp32 0-dim (max over shards)
  at::Tensor alpha_;         // fp32 [1]
  std::string gemv_module_;
  // bmm_fp8_get_algos result per runtime M (cuBLASLt heuristics of the
  // actual shape), as CublasFp8GemmRunner caches them per shape.
  mutable std::mutex algos_mutex_;
  mutable std::map<std::int64_t, std::pair<at::Tensor, std::int64_t>> algos_;
};

// FlashInfer's shared cuBLASLt workspace for bmm_fp8, at FlashInfer's default
// workspace size, one per device.
at::Tensor flashinfer_bmm_fp8_workspace(const at::Device& device);

}  // namespace qvac_grid
