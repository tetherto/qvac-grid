#pragma once
#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"
#include "qvac_grid/models/qwen4_exp/qwen4_exp_weight_loader.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <memory>
#include <string>

#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {

class PackageKernels;

struct QwenPreparedQkv {
  at::Tensor query;
  at::Tensor key;
  at::Tensor value;
  at::Tensor gate;
};

// Qwen4Exp full-attention input projection and the fused Q/K-GemmaRMSNorm +
// MRoPE + gate-deinterleave epilogue for the packaged TP specialization.
class QwenFullAttentionPrepare final {
 public:
  QwenFullAttentionPrepare(
      TorchCheckpoint& checkpoint, const QwenModelConfig &config,
      std::string prefix,
      const at::Device& device,
      std::int64_t tensor_parallel_rank,
      std::int64_t tensor_parallel_size,
      std::int64_t max_positions = 32768, ModelWeights *weights = nullptr);

  [[nodiscard]] QwenPreparedQkv forward(
      const at::Tensor& hidden_states,
      const at::Tensor& positions);

  // Independent LibTorch version used for artifact validation.
  [[nodiscard]] QwenPreparedQkv forward_reference(
      const at::Tensor& hidden_states,
      const at::Tensor& positions);

  // KV heads of this rank (the KV cache's heads dimension).
  [[nodiscard]] std::int64_t kv_heads() const noexcept { return kv_heads_; }

 private:
  [[nodiscard]] QwenPreparedQkv projected_inputs(
      const at::Tensor& hidden_states) const;
  [[nodiscard]] at::Tensor gemma_norm(
      const at::Tensor& input,
      const at::Tensor& weight) const;
  void apply_reference_rope(at::Tensor& tensor, const at::Tensor& positions) const;

  std::int64_t hidden_size_, head_dim_, rotary_dim_;
  double rms_norm_eps_;
  at::Device device_;
  std::int64_t tp_rank_;
  std::int64_t tp_size_;
  std::int64_t query_heads_;
  std::int64_t kv_heads_;
  PackageKernels* kernels_{nullptr};
  std::string dump_prefix_;
  // is_arch_support_pdl(), queried once: the kernel's ENABLE_PDL.
  bool pdl_supported_{false};
  // qkv_proj (QKVParallelLinear): this rank's query+gate, key and value rows
  // stacked, so one GEMM projects all three.
  std::shared_ptr<QKVParallelLinear> qkv_proj_;
  at::Tensor q_norm_weight_;
  at::Tensor k_norm_weight_;
  at::Tensor cos_sin_cache_;
  at::Tensor mrope_axis_map_;
};

}  // namespace qvac_grid
