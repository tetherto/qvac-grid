#pragma once
#include "qvac_grid/models/qwen4_exp/qwen4_exp_weight_loader.h"

#include <ATen/ATen.h>

#include <tvm/ffi/c_api.h>

#include <cstdint>
#include <string>

#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {

class PackageKernels;

// grouped_gemma_rmsnorm (GroupedGemmaRMSNormKernel, the packaged
// hyperconnection module) over contiguous BF16 rows: each group of `group_size`
// elements is normalized as x * rsqrt(mean(x^2) + eps) * (1 + weight). The
// hyperconnection hc_norm and the Qwen4Exp PLE norms both run it. Without the
// module (component tests) it computes the same expression with ATen.
[[nodiscard]] at::Tensor qwen_grouped_gemma_rmsnorm(const at::Tensor& input,
                                                    const at::Tensor& weight,
                                                    std::int64_t group_size,
                                                    double eps,
                                                    const PackageKernels* kernels = nullptr);

struct QwenHyperResiduals {
  at::Tensor input;
  at::Tensor normalized;
  // FP32 [rows, branches] gate sums of the combine that closes this sublayer,
  // when the launch that produced `normalized` reduced them already
  // (--enable-fused-hc-combine-gate); undefined otherwise.
  at::Tensor gate;
};

struct QwenHyperMixOutput {
  at::Tensor mixed;
  QwenHyperResiduals residuals;
};

// The Qwen4Exp gated-residual hyperconnection.
class QwenHyperConnection final {
 public:
  QwenHyperConnection(
      TorchCheckpoint& checkpoint,
      std::string prefix,
      const at::Device& device,
      bool use_combine = true,
      std::int64_t branches = 4,
      std::int64_t hidden_size = 2560,
      std::int64_t low_rank = 320,
      double eps = 1.0e-6,
      bool fused_mix = false, ModelWeights *weights = nullptr);

  [[nodiscard]] QwenHyperMixOutput mix(const at::Tensor& input) const;
  [[nodiscard]] at::Tensor combine(
      const at::Tensor& block_output,
      const QwenHyperResiduals& residuals) const;

  // Names the hyperconnection whose mix() reads this one's combine() output
  // unchanged: the same layer's MLP stage, the next layer's attention stage
  // when no PLE embedding joins the streams first, or the model's final
  // mixer. With the package's first-party hc_combine_norm module, a combine()
  // of at most kFusedCombineRows rows then also computes `next`'s hc_norm in
  // the same launch (gate, apply and norm: one kernel instead of three, same
  // bits) and offers it to `next`, whose mix() takes it only for that very
  // tensor. With --enable-fused-hc-combine-gate, that kernel serves up to
  // kRowWideCombineRows rows, and a combine() of more rows does the same in
  // hc_combine_norm_gate, which also reduces the gate sums of `next`'s own
  // combine from the normalized row and offers them with it (the
  // per-(row, branch) kernel is the faster one up to a few hundred rows).
  // `next` must outlive this object's forwards; nullptr unlinks.
  void set_next_mix(const QwenHyperConnection* next);
  static constexpr std::int64_t kFusedCombineRows = 32;
  static constexpr std::int64_t kRowWideCombineRows = 512;

 private:
  [[nodiscard]] at::Tensor grouped_gemma_rmsnorm(
      const at::Tensor& input) const;

  at::Tensor norm_weight_;
  at::Tensor mix_down_weight_;
  at::Tensor mix_up_weight_;
  at::Tensor block_inject_weight_;
  at::Tensor combine_partials_;
  std::int64_t branches_;
  std::int64_t hidden_size_;
  std::int64_t low_rank_;
  double eps_;
  // The persistent Triton mix (fused_hc_mix), compiled at run time by the
  // Qwen4Exp kernel package.
  bool hc_mix_{false};
  PackageKernels* kernels_{nullptr};
  at::Tensor hc_mix_counters_;
  int multiprocessor_count_{};
  // The normalization's module name, for debug_tensor_dump.
  std::string dump_name_;
  // hc_combine_norm of the kernel package for this shape, if it ships one.
  TVMFFISafeCallType combine_norm_{nullptr};
  // --enable-fused-hc-combine-gate: the same module's hc_combine_norm_gate.
  TVMFFISafeCallType combine_norm_gate_{nullptr};
  // --enable-fused-hc-up-mix: mixes above 16 rows run the up projection, gate
  // and stream mean as one kernel.
  bool fused_up_mix_{false};
  const QwenHyperConnection* next_mix_{nullptr};
  // The previous combine()'s output and its hc_norm under this object's
  // weight (and, from hc_combine_norm_gate, this object's combine gate sums),
  // held until the next mix() and dropped by it either way.
  struct OfferedNorm {
    at::Tensor input;
    at::Tensor normalized;
    at::Tensor gate;
  };
  mutable OfferedNorm offered_norm_;
};

}  // namespace qvac_grid
