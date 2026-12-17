#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace qvac_grid {

// Result of greedy top-k=1 EAGLE/MTP verification.  target_tokens contains
// one target prediction for every proposed token plus the final bonus token.
// The emitted suffix is always safe to expose to the scheduler: accepted
// draft tokens followed by exactly one target token, bounded by the remaining
// generation budget and the first stopping token.
struct SpeculativeAcceptance {
  std::vector<std::uint32_t> emitted_tokens;
  std::size_t accepted_draft_tokens = 0;
  std::size_t committed_input_tokens = 0;
  bool stopped = false;
  bool used_fallback = false;
};

[[nodiscard]] SpeculativeAcceptance resolve_greedy_speculation(
    std::span<const std::uint32_t> draft_tokens,
    std::span<const std::uint32_t> target_tokens,
    std::size_t remaining_generation_tokens,
    std::span<const std::int64_t> stop_token_ids = {}, bool ignore_eos = false,
    std::size_t generated_tokens_before = 0, std::size_t min_new_tokens = 0);

// Finalize the compact accepted chain produced by the GPU verify_tree_greedy
// kernel. verified_tokens contains accepted drafts followed by the target
// replacement/bonus token; matching itself has already happened on the GPU.
[[nodiscard]] SpeculativeAcceptance finalize_greedy_speculation(
    std::span<const std::uint32_t> verified_tokens,
    std::size_t accepted_draft_tokens, std::size_t remaining_generation_tokens,
    std::span<const std::int64_t> stop_token_ids = {}, bool ignore_eos = false,
    std::size_t generated_tokens_before = 0, std::size_t min_new_tokens = 0);

// Ordinary decode fallback uses the same stopping and budget semantics as a
// speculative result, while making the fallback observable to tests/metrics.
[[nodiscard]] SpeculativeAcceptance resolve_speculative_fallback(
    std::uint32_t target_token, std::size_t remaining_generation_tokens,
    std::span<const std::int64_t> stop_token_ids = {}, bool ignore_eos = false,
    std::size_t generated_tokens_before = 0, std::size_t min_new_tokens = 0);

} // namespace qvac_grid
