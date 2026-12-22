#pragma once

// The package's mhc_projection_policy, kept free of LibTorch so the
// model-free CPU CI subset can build its test.

#include <cstdint>
#include <string_view>
#include <vector>

namespace qvac_grid {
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
}  // namespace qvac_grid
