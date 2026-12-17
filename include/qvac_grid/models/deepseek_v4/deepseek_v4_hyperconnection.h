#pragma once

#include "qvac_grid/layers/hyperconnection/mhc.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_weights.h"

#include <ATen/ATen.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <array>
#include <optional>
#include <string_view>
#include <c10/cuda/CUDAStream.h>
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_executor/forward_mode.h"

namespace qvac_grid {

// _MHC_POST_MULT_VALUE: the post-mix multiplier the mHC kernels apply (a
// constant, not a config.json field).
inline constexpr double kDeepseekV4MhcPostMultValue = 2.0;

using DeepseekV4HyperPreOutput = MhcPreOutput;
using DeepseekV4HyperBoundaryOutput = MhcBoundaryOutput;
inline auto deepseek_v4_mhc_pre_num_splits(std::int64_t n, std::int64_t h, std::int64_t sm) {
  return mhc_pre_num_splits(n, h, sm);
}
inline auto deepseek_v4_mhc_pre_token_count_representatives(std::int64_t n, std::int64_t h, std::int64_t sm) {
  return mhc_pre_token_count_representatives(n, h, sm);
}
struct DeepseekHcState {
  at::Tensor residual, pre;
  // Set by a fused MoE post: the next attention's normalized input and its
  // swizzled MXFP8 form.
  at::Tensor normed, normed_mxfp8, normed_scales;
  // Set by a fused boundary that also computed the next sublayer's mixes
  // from this residual.
  at::Tensor next_pre, next_post, next_combine;
};
// Model exit uses the previous FFN's pre coefficients, then final RMSNorm;
// there is no separately parameterized hc_head in V4.1.
at::Tensor deepseek_hc_final_norm(const PackageKernels& kernels, DeepseekAotOps& ops,
    const DeepseekHcState& state, const at::Tensor& norm, double eps);
struct DeepseekHcTriplet { at::Tensor pre, post, combine; };
struct DeepseekHcStreamPolicy {
  std::int64_t decode_max_rows{},verify_max_rows{};
  bool enabled() const {return decode_max_rows>0 || verify_max_rows>0;}
  bool allows(ForwardMode mode,std::int64_t rows) const {
    return rows>0 && ((mode==ForwardMode::DECODE && rows<=decode_max_rows) ||
        (mode==ForwardMode::TARGET_VERIFY && rows<=verify_max_rows));
  }

};
DeepseekHcStreamPolicy deepseek_parse_hc_stream_policy(
    std::string_view payload,std::string_view upstream,bool compensated);
// Compensated HC projections are chosen by row count from the package's
// mhc_projection_policy. The first matching range wins;
// unmatched rows use plain split-K. Without the file, Hopper uses bf16x3 for
// 32..65536 rows and fuses Sinkhorn only for one row.
struct DeepseekHcProjectionPolicy {
  enum class Backend { bf16x3, deepgemm_tf32 };
  struct Range {
    Backend backend{};
    std::int64_t min_rows{}, max_rows{-1};  // max_rows -1: unbounded
    std::int64_t block_m{};                 // bf16x3 Triton BLOCK_M
    // bf16x3 K splits: 16 by default, or 64 for the small-row SM100 policy.
    std::int64_t slices{16};
  };
  std::vector<Range> ranges;
  // hc_mix_stats_sinkhorn fuses reduction for all row counts on Blackwell,
  // but only for one row on Hopper.
  bool plain_fused_sinkhorn{};
  // The fused combine and RMSNorm runs at every row count on Blackwell; on
  // Hopper only up to 96 rows and for prefill.
  bool fused_combine_all_rows{};
  [[nodiscard]] const Range* select(std::int64_t rows) const;
  [[nodiscard]] bool uses(Backend backend) const;
  static DeepseekHcProjectionPolicy hopper();
};
DeepseekHcProjectionPolicy deepseek_parse_hc_projection_policy(
    std::string_view payload,std::string_view upstream);
// One DeepSeek boundary, selected by hc_pre_from_prev_sublayer. The pre/post
// convention and the pre-from-previous convention use distinct kernels.
class DeepseekV4Hyperconnection final {
 public:
  DeepseekV4Hyperconnection(
      const DeepseekV4Weights& weights,
      const DeepseekV4ModelConfig& config,
      DeepseekAotOps& ops,
      DeepGemmAot& deep_gemm,
      std::int64_t layer_id,
      std::string kind);
  DeepseekV4Hyperconnection(
      const DeepseekV4Weights& weights,
      const DeepseekV4ModelConfig& config,
      DeepseekAotOps& ops,
      DeepGemmAot& deep_gemm,
      std::string parameter_prefix);

  DeepseekV4Hyperconnection(const PackageKernels& kernels, DeepseekAotOps& ops,
      at::Tensor fn, at::Tensor scale, at::Tensor base, at::Tensor norm,
      DeepseekHyperconnectionParams params, bool compensated_projection,
      bool fused_combine, bool split_post);
  // With stats_stream the kernels run on that stream. The caller must make
  // the stream that owns `residual` wait for stats_stream's work before it
  // releases `residual`; the returned coefficients carry a recorded use on
  // the caller's current stream.
  // parent_rows: these rows are a slice of a parent batch of that many rows
  // (two-batch children); kernels and launch shapes are selected for the
  // parent, so every row gets the parent call's arithmetic. 0: the rows are
  // the batch. `out` (combine, post): write into this contiguous tensor.
  [[nodiscard]] DeepseekHcTriplet mix_stats(const at::Tensor& residual,
      std::optional<c10::cuda::CUDAStream> stats_stream = {},
      std::int64_t parent_rows = 0) const;
  [[nodiscard]] at::Tensor combine(const DeepseekHcState& state,
      std::int64_t parent_rows = 0, const at::Tensor& out = {}) const;
  [[nodiscard]] DeepseekHcState post(const at::Tensor& output,
      const at::Tensor& residual, const DeepseekHcTriplet& stats,
      std::int64_t parent_rows = 0, const at::Tensor& out = {}) const;
  const DeepseekHcStreamPolicy& stats_stream_policy() const {return stream_policy_;}
  // The sublayer's input RMSNorm weight.
  [[nodiscard]] const at::Tensor& norm_weight() const noexcept {return norm_;}
  [[nodiscard]] const at::Tensor& fn() const noexcept {return fn_;}
  [[nodiscard]] const at::Tensor& scale() const noexcept {return scale_;}
  [[nodiscard]] const at::Tensor& base() const noexcept {return base_;}
  [[nodiscard]] const DeepseekHyperconnectionParams& params() const noexcept {return params_;}
  [[nodiscard]] MhcPreOutput pre(const at::Tensor& x,const at::Tensor& norm) const {return normal().pre(x,norm);}
  [[nodiscard]] MhcPreOutput pre_then_norm(const at::Tensor& x,const at::Tensor& norm) const {return normal().pre_then_norm(x,norm);}
  std::size_t prewarm_pre(std::int64_t n,const at::Tensor& norm) const {return normal().prewarm_pre(n,norm);}
  std::vector<std::int64_t> size_class_boundaries(std::int64_t n) const {return normal().size_class_boundaries(n);}
  void prewarm_post() const {normal().prewarm_post();}
  [[nodiscard]] at::Tensor post(const at::Tensor& x,const at::Tensor& residual,
      const at::Tensor& scale,const at::Tensor& mix) const {return normal().post(x,residual,scale,mix);}
  [[nodiscard]] at::Tensor hc_post(const at::Tensor& x,const at::Tensor& residual,
      const at::Tensor& scale,const at::Tensor& mix) const {return normal().hc_post(x,residual,scale,mix);}
  [[nodiscard]] MhcBoundaryOutput fused_post_pre(const at::Tensor& x,const at::Tensor& residual,
      const at::Tensor& post,const at::Tensor& mix,const at::Tensor& norm) const {
    return normal().fused_post_pre(x,residual,post,mix,norm);
  }
 private:
  const MHC& normal() const {
    if(!normal_)throw std::logic_error("DeepSeek boundary uses pre-from-previous coefficients");
    return *normal_;
  }
  std::unique_ptr<MHC> normal_;
  void check_residual(const at::Tensor& x) const;
  const PackageKernels* kernels_{};
  DeepseekAotOps* ops_{};
  at::Tensor fn_, scale_, base_, norm_;
  std::array<at::Tensor,3> parts_;
  // TF32-exact high part and its FP32 residual.
  std::array<at::Tensor,2> tf32_parts_;
  DeepseekHyperconnectionParams params_{};
  bool fused_combine_{}, split_post_{};
  DeepseekHcStreamPolicy stream_policy_;
  DeepseekHcProjectionPolicy projection_policy_;
};
}  // namespace qvac_grid
