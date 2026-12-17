#pragma once

#include <ATen/ATen.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>

namespace qvac_grid {

// Computed on the host: never reduce top_ks on the device and synchronize to
// choose a kernel.
inline std::optional<std::int64_t> sampling_max_top_k(
    std::span<const std::int64_t> top_ks) {
  if (top_ks.empty()) return std::nullopt;
  std::int64_t bound = 1;
  for (const auto k : top_ks) {
    if (k < 1 || k >= (std::int64_t{1} << 30)) return std::nullopt;
    bound = std::max(bound, k);
  }
  return bound;
}

// The filtering part of top_k_top_p_min_p_sampling_from_probs_torch. Keep
// seeded sampling's full sort: ties in topk can depend on the batch-wide k.
inline std::tuple<at::Tensor, at::Tensor> torch_sampling_weights(
    const at::Tensor& probs, const at::Tensor& top_ks,
    const at::Tensor& top_ps, const at::Tensor& min_ps,
    bool need_min_p_sampling, bool seeded,
    std::optional<std::int64_t> max_top_k,
    bool return_filtered_probs = false) {
  auto [weights, indices] =
      max_top_k && *max_top_k < probs.size(-1) && !seeded && !return_filtered_probs
          ? at::topk(probs, *max_top_k, -1, /*largest=*/true, /*sorted=*/true)
          : at::sort(probs, -1, /*descending=*/true);
  const auto cumulative = at::cumsum(weights, -1);
  weights.masked_fill_(
      at::arange(weights.size(-1), probs.options().dtype(at::kLong)).view({1, -1}) >=
          top_ks.view({-1, 1}), 0.0);
  weights.masked_fill_((cumulative - weights) > top_ps.view({-1, 1}), 0.0);
  if (need_min_p_sampling) {
    if (seeded)
      throw std::invalid_argument(
          "min_p sampling is not supported with --enable-deterministic-inference: seeded "
          "multinomial sampling gives wrong results with min_p");
    const auto thresholds = weights.select(1, 0) * min_ps;
    weights.masked_fill_(weights < thresholds.view({-1, 1}), 0.0);
  }
  return {weights, indices};
}

}  // namespace qvac_grid
