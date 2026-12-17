#pragma once

#include <ATen/ATen.h>
#include <cstdint>

namespace qvac_grid {

// The GDN ReplaySSM spec-verify ring (--enable-linear-replayssm-spec),
// request-scoped: rows are request rows, not state slots. Per layer (or all
// layers packed in front): compact chunked deltas d [rows, HV, L, V] and
// L2-normalized keys k [rows, H, L, K] in the activation dtype, the fp32
// log-decay g [rows, HV, L] and, for 16-bit rings, their low parts. The
// cursors are shared by all layers: write_pos / cache_base int32 [rows],
// is_flush int8 [rows].
struct GDNReplaySSMRing {
  at::Tensor d, k, g, d_low, k_low;
  at::Tensor write_pos, cache_base, is_flush;
  [[nodiscard]] bool defined() const noexcept { return d.defined(); }
  [[nodiscard]] std::int64_t cache_len() const { return d.size(-2); }
};

}  // namespace qvac_grid
