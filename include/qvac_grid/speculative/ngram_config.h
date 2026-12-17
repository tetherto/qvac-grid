#pragma once

#include <string_view>

namespace qvac_grid {
struct ServerArgs;

// Resolves the NGRAM server arguments. Called after model and attention
// defaults and adaptive eligibility, before worker construction. Device and
// DP-attention enablement come from the existing runtime context; these
// arguments do not introduce user-facing options.
void resolve_ngram_server_args(ServerArgs&, std::string_view device = "cuda",
                               bool enable_dp_attention = false);
}  // namespace qvac_grid
