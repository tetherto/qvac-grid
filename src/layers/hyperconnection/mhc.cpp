#include "qvac_grid/layers/hyperconnection/mhc.h"
#include <algorithm>
#include <map>
#include <numeric>
#include <stdexcept>

namespace qvac_grid {
std::int64_t mhc_pre_num_splits(std::int64_t num_tokens,
                                            std::int64_t hc_hidden_size,
                                            std::int64_t multiprocessor_count) {
  // The split count is
  //   max(1, min(n_sms // max(grid, 1), num_block_k // 4))
  constexpr std::int64_t kBlockM = 64;
  constexpr std::int64_t kBlockK = 64;
  const std::int64_t grid = (num_tokens + kBlockM - 1) / kBlockM;
  const std::int64_t num_block_k = (hc_hidden_size + kBlockK - 1) / kBlockK;
  return std::max<std::int64_t>(
      1, std::min<std::int64_t>(
             multiprocessor_count / std::max<std::int64_t>(grid, 1),
             num_block_k / 4));
}

std::int64_t mhc_post_num_h_blocks(std::int64_t tokens, std::int64_t hidden_size) {
  return tokens <= 256 ? hidden_size / std::gcd(hidden_size, std::int64_t{1024}) : 1;
}

std::vector<std::int64_t> mhc_pre_token_count_representatives(
    std::int64_t max_num_tokens, std::int64_t hc_hidden_size,
    std::int64_t multiprocessor_count) {
  // Walk the 64-row grids of [1, max_num_tokens]; the last (largest) token
  // count of each split count represents it, and the representatives are
  // returned in order.
  const std::int64_t limit = std::max<std::int64_t>(1, max_num_tokens);
  std::map<std::int64_t, std::int64_t> representatives;
  for (std::int64_t grid = 1; grid <= (limit + 63) / 64; ++grid) {
    const std::int64_t num_tokens = std::min<std::int64_t>(grid * 64, limit);
    representatives[mhc_pre_num_splits(
        num_tokens, hc_hidden_size, multiprocessor_count)] = num_tokens;
  }
  std::vector<std::int64_t> result;
  result.reserve(representatives.size());
  for (const auto& [num_splits, num_tokens] : representatives)
    result.push_back(num_tokens);
  std::sort(result.begin(), result.end());
  return result;
}

std::vector<std::int64_t> mhc_size_class_boundaries(
    std::int64_t max_tokens, std::int64_t width, std::int64_t multiprocessor_count) {
  // MHC::fused (mhc_fused_post_pre_fma): two tile rows and eight splits below
  // eight rows; the boundaries take it through 32 rows, then post + pre.
  constexpr std::int64_t kFusedSmallRows = 7;
  constexpr std::int64_t kFusedMaxRows = 32;
  std::vector<std::int64_t> result =
      mhc_pre_token_count_representatives(max_tokens, width, multiprocessor_count);
  for (const std::int64_t rows : {kFusedSmallRows, kFusedMaxRows})
    if (rows <= max_tokens) result.push_back(rows);
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

MHC::MHC(at::Tensor fn, at::Tensor scale, at::Tensor base, MhcParams params,
         std::int64_t sms, std::shared_ptr<const MhcKernels> kernels)
    : fn_(std::move(fn)), scale_(std::move(scale)), base_(std::move(base)),
      params_(params), hidden_size_(params.hidden_size), hc_mult_(params.hc_mult),
      multiprocessor_count_(sms), kernels_(std::move(kernels)) {
  const auto mix = (2 + hc_mult_) * hc_mult_;
  if (hidden_size_ <= 0 || hc_mult_ <= 0 || sms <= 0 || !kernels_ ||
      fn_.scalar_type() != at::kFloat || !fn_.is_contiguous() ||
      fn_.sizes() != at::IntArrayRef({mix, hc_mult_ * hidden_size_}) ||
      scale_.scalar_type() != at::kFloat || scale_.numel() != 3 ||
      base_.scalar_type() != at::kFloat || base_.numel() != mix)
    throw std::invalid_argument("invalid mHC parameter ABI");
}

MhcPreOutput MHC::pre(
    const at::Tensor& residual,
    const at::Tensor& norm_weight) const {
  if (residual.scalar_type() != at::kBFloat16 ||
      residual.dim() != 3 || !residual.is_contiguous() ||
      residual.size(1) != hc_mult_ || residual.size(2) != hidden_size_) {
    throw std::invalid_argument("invalid mHC residual");
  }
  const std::int64_t tokens = residual.size(0);
  const std::int64_t num_splits = mhc_pre_num_splits(
      tokens, hc_mult_ * hidden_size_, multiprocessor_count_);
  return kernels_->pre(residual, fn_, scale_, base_, norm_weight, num_splits, params_);
}

MhcPreOutput MHC::pre_then_norm(
    const at::Tensor& residual,
    const at::Tensor& norm_weight) const {
  if (residual.scalar_type() != at::kBFloat16 ||
      residual.dim() != 3 || !residual.is_contiguous() ||
      residual.size(1) != hc_mult_ || residual.size(2) != hidden_size_) {
    throw std::invalid_argument("invalid mHC residual");
  }
  // The mix without norm_weight: the same DeepGEMM prenorm partials and
  // mhc_pre_big_fuse_tilelang; then input_layernorm /
  // post_attention_layernorm (RMSNorm, eps rms_norm_eps).
  const std::int64_t tokens = residual.size(0);
  const std::int64_t num_splits = mhc_pre_num_splits(
      tokens, hc_mult_ * hidden_size_, multiprocessor_count_);
  auto mixed = kernels_->pre(residual, fn_, scale_, base_, {}, num_splits, params_);
  mixed.layer_input = kernels_->norm(mixed.layer_input, norm_weight, params_.rms_norm_eps);
  return mixed;
}

std::size_t MHC::prewarm_pre(
    std::int64_t max_num_tokens, const at::Tensor& norm_weight) const {
  // Replay pre() with the layer's real weights at one token count per
  // split-count bucket, so every split count's TileLang prenorm module is
  // compiled at run time (or loaded from the on-disk cache) here instead of
  // on a serving forward.
  const std::vector<std::int64_t> buckets =
      mhc_pre_token_count_representatives(
          max_num_tokens, hc_mult_ * hidden_size_, multiprocessor_count_);
  const auto options = fn_.options().dtype(at::kBFloat16);
  for (const std::int64_t num_tokens : buckets)
    (void)pre(at::zeros({num_tokens, hc_mult_, hidden_size_}, options), norm_weight);
  return buckets.size();
}

std::vector<std::int64_t> MHC::size_class_boundaries(std::int64_t max_num_tokens) const {
  return mhc_size_class_boundaries(max_num_tokens, hc_mult_ * hidden_size_,
                                   multiprocessor_count_);
}

void MHC::prewarm_post() const {
  // The one-token mhc_post prewarm (the split-hidden instance), and the
  // one-CTA-per-token instance used above the split limit, which a TileLang
  // JIT would build on first use: built here, off the serving path.
  const auto options = fn_.options();
  const at::Tensor branch = at::zeros({1, hidden_size_}, options.dtype(at::kBFloat16));
  const at::Tensor residual =
      at::zeros({1, hc_mult_, hidden_size_}, options.dtype(at::kBFloat16));
  const at::Tensor post_scale = at::zeros({1, hc_mult_}, options.dtype(at::kFloat));
  const at::Tensor combine = at::zeros({1, hc_mult_, hc_mult_}, options.dtype(at::kFloat));
  (void)hc_post(branch, residual, post_scale, combine);
  (void)kernels_->post(branch, residual, post_scale, combine, params_, 1);
}

namespace {

void check_post_inputs(const at::Tensor& branch_output, const at::Tensor& residual,
                       const at::Tensor& post_scale, const at::Tensor& combine,
                       std::int64_t hidden_size_, std::int64_t hc_mult_) {
  if (branch_output.dim() != 2 || residual.dim() != 3 ||
      post_scale.dim() != 2 || combine.dim() != 3 ||
      branch_output.size(0) != residual.size(0) ||
      branch_output.size(1) != hidden_size_ ||
      residual.sizes().slice(1) != at::IntArrayRef({hc_mult_, hidden_size_}) ||
      post_scale.sizes() != at::IntArrayRef({branch_output.size(0), hc_mult_}) ||
      combine.sizes() != at::IntArrayRef(
          {branch_output.size(0), hc_mult_, hc_mult_})) {
    throw std::invalid_argument("invalid mHC post inputs");
  }
}

}  // namespace

at::Tensor MHC::post(
    const at::Tensor& branch_output, const at::Tensor& residual,
    const at::Tensor& post_scale, const at::Tensor& combine) const {
  return hc_post(branch_output, residual, post_scale, combine);
}

at::Tensor MHC::hc_post(
    const at::Tensor& branch_output, const at::Tensor& residual,
    const at::Tensor& post_scale, const at::Tensor& combine) const {
  check_post_inputs(branch_output, residual, post_scale, combine, hidden_size_, hc_mult_);
  return kernels_->post(branch_output, residual, post_scale, combine, params_,
                        mhc_post_num_h_blocks(residual.size(0), hidden_size_));
}

MhcBoundaryOutput MHC::fused_post_pre(
    const at::Tensor& branch_output,
    const at::Tensor& previous_residual,
    const at::Tensor& previous_post,
    const at::Tensor& previous_combine,
    const at::Tensor& norm_weight) const {
  // The scalar-FMA boundary is used only through 32 tokens. Larger DSpark
  // batches keep the TileLang post + DeepGEMM prenorm path, which is both
  // valid for dynamic token counts and faster on tensor cores.
  if (previous_residual.size(0) > 32) {
    at::Tensor residual = post(
        branch_output, previous_residual, previous_post, previous_combine);
    MhcPreOutput next = pre(residual, norm_weight);
    return {
        .residual = std::move(residual),
        .pre = std::move(next),
    };
  }
  return kernels_->fused(branch_output, previous_residual, previous_post,
                         previous_combine, fn_, scale_, base_, norm_weight, params_);
}

}  // namespace qvac_grid
