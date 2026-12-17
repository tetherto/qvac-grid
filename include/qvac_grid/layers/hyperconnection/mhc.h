#pragma once
#include <ATen/ATen.h>
#include <cstdint>
#include <memory>
#include <vector>

namespace qvac_grid {
struct MhcParams {
  std::int64_t hc_mult{};
  std::int64_t hidden_size{};
  double rms_norm_eps{};
  double hc_eps{};
  double post_mult_value{};
  std::int64_t sinkhorn_iters{};
};
struct MhcPreOutput {
  at::Tensor layer_input;
  at::Tensor post;
  at::Tensor combine;
};

struct MhcBoundaryOutput {
  at::Tensor residual;
  MhcPreOutput pre;
};

class MhcKernels {
 public:
  virtual ~MhcKernels() = default;
  virtual MhcPreOutput pre(const at::Tensor& residual, const at::Tensor& fn,
      const at::Tensor& scale, const at::Tensor& base, const at::Tensor& norm,
      std::int64_t splits, const MhcParams& params) const = 0;
  virtual at::Tensor norm(const at::Tensor&, const at::Tensor&, double) const = 0;
  virtual at::Tensor post(const at::Tensor& branch, const at::Tensor& residual,
      const at::Tensor& scale, const at::Tensor& combine,
      const MhcParams& params, std::int64_t blocks) const = 0;
  // post() into `out` (residual's shape, contiguous; for example a row slice
  // of a larger result). Same kernel and per-element arithmetic.
  virtual void post_into(const at::Tensor& branch, const at::Tensor& residual,
      const at::Tensor& scale, const at::Tensor& combine,
      const MhcParams& params, std::int64_t blocks, const at::Tensor& out) const {
    out.copy_(post(branch, residual, scale, combine, params, blocks));
  }
  virtual MhcBoundaryOutput fused(const at::Tensor& branch,
      const at::Tensor& residual, const at::Tensor& post, const at::Tensor& combine,
      const at::Tensor& fn, const at::Tensor& scale, const at::Tensor& base,
      const at::Tensor& norm, const MhcParams& params) const = 0;
};

std::int64_t mhc_pre_num_splits(std::int64_t tokens, std::int64_t width,
                                 std::int64_t multiprocessor_count);
// Hidden blocks per token of the post kernel: hidden / gcd(hidden, 1024) for
// at most 256 tokens, else 1.
std::int64_t mhc_post_num_h_blocks(std::int64_t tokens, std::int64_t hidden_size);
std::vector<std::int64_t> mhc_pre_token_count_representatives(
    std::int64_t max_tokens, std::int64_t width, std::int64_t multiprocessor_count);
// The last token count of each configuration class of MHC::pre and
// MHC::fused_post_pre within [1, max_tokens] (merge_prefill_size_class_boundaries):
// every prenorm split-K count (mhc_pre_token_count_representatives), the
// fused boundary's tile and split choice below 8 rows and its 32-row limit.
std::vector<std::int64_t> mhc_size_class_boundaries(
    std::int64_t max_tokens, std::int64_t width, std::int64_t multiprocessor_count);
class MHC {
 public:
  MHC(at::Tensor fn, at::Tensor scale, at::Tensor base, MhcParams params,
      std::int64_t multiprocessor_count, std::shared_ptr<const MhcKernels> kernels);
  // hc_pre with the norm fused into the TileLang mix (mhc_pre(norm_weight=)),
  // the read of a boundary with mHC fusions (target layers).
  [[nodiscard]] MhcPreOutput pre(
      const at::Tensor& residual,
      const at::Tensor& norm_weight) const;
  // A boundary read with boundary_mhc_fusions off (the DSpark draft stages):
  // the mix without a fused norm, then the layer's RMSNorm module on the
  // un-normalized mix.  Not bit-identical to the fused pre().
  [[nodiscard]] MhcPreOutput pre_then_norm(
      const at::Tensor& residual,
      const at::Tensor& norm_weight) const;
  // Runs pre() once per split-count bucket over [1, max_num_tokens] so each
  // bucket's run-time compiled prenorm module is built before serving. Returns
  // the number of buckets.
  std::size_t prewarm_pre(std::int64_t max_num_tokens,
                          const at::Tensor& norm_weight) const;
  // mhc_size_class_boundaries for this module's width and SM count.
  [[nodiscard]] std::vector<std::int64_t> size_class_boundaries(
      std::int64_t max_num_tokens) const;
  // Prewarms the one-token post (the split-hidden instance) and the
  // one-CTA-per-token instance.
  void prewarm_post() const;
  // A layer boundary's post. mhc_fused_post_pre above 32 tokens calls
  // mhc_post_tilelang with one CTA per token; this uses the standalone
  // mhc_post's hidden split (mhc_post_num_h_blocks) instead: the same kernel
  // and per-element arithmetic, bit-identical output, more CTAs at small
  // batches.
  [[nodiscard]] at::Tensor post(
      const at::Tensor& branch_output,
      const at::Tensor& residual,
      const at::Tensor& post_scale,
      const at::Tensor& combine) const;
  // The standalone post (the final layer's hc_post, the DSpark capture
  // materialize): small batches split the hidden dimension.
  [[nodiscard]] at::Tensor hc_post(
      const at::Tensor& branch_output,
      const at::Tensor& residual,
      const at::Tensor& post_scale,
      const at::Tensor& combine) const;
  [[nodiscard]] MhcBoundaryOutput fused_post_pre(
      const at::Tensor& branch_output,
      const at::Tensor& previous_residual,
      const at::Tensor& previous_post,
      const at::Tensor& previous_combine,
      const at::Tensor& norm_weight) const;

 private:
  at::Tensor fn_, scale_, base_;
  MhcParams params_;
  std::int64_t hidden_size_, hc_mult_, multiprocessor_count_;
  std::shared_ptr<const MhcKernels> kernels_;
};
}  // namespace qvac_grid
