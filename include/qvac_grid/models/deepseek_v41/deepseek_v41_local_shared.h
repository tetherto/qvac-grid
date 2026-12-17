#pragma once

#include <cstdint>
#include <string_view>

namespace qvac_grid {
// With attention DP, the shared experts hold their full weights on every rank
// and run on the rank's own rows; the routed sum returns alone and the local
// shared output is added after it. Humming adaptive keeps sharded shared
// experts (its return adds them per shard); attention TP > 1 keeps them
// sharded too (their partial output would need an attention-TP reduction).
inline bool deepseek_v41_local_shared(std::string_view moe_runner_backend, std::int64_t attn_tp_size) {
  return moe_runner_backend != "humming_adaptive" && attn_tp_size == 1;
}
}  // namespace qvac_grid
