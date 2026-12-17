#pragma once

#include "qvac_grid/managers/generation_batch_result.h"
#include "qvac_grid/model_executor/forward_mode.h"
#include <functional>
#include <span>

namespace qvac_grid {
class TokenConstraint;
struct FinishReason;
// Borrowed request state for the eager/lazy grammar barrier. The queued
// result owns the retained tokens; the scheduler owns matchers and request
// finishing.
struct GrammarResultRow {
  TokenConstraint* grammar = nullptr;
  bool still_in_batch = true, chunked = false;
  std::function<void(const FinishReason&)> request_finish;
};
void advance_grammar_fsm(GenerationBatchResult&, ForwardMode, bool has_grammar,
    std::span<const GrammarResultRow>);

// Req's speculative counters. The scheduler owns these across queued results;
// result processing borrows them and never creates another request lifecycle.
struct SpecDecodeStats {
  std::int64_t spec_verify_ct = 0, spec_num_correct_drafts = 0;
  std::int64_t spec_num_block_accept_tokens = 0, spec_num_cap_tokens = 0;
  std::vector<std::int64_t> spec_correct_drafts_histogram, spec_cap_lens_histogram;
  void update_spec_correct_drafts_histogram(std::int64_t);
  void update_spec_cap_lens_histogram(std::int64_t);
};

// Native Req and cache state are separate. The scheduler supplies its existing
// commit_decode boundary, so the output processor cannot allocate or free KV.
struct SpecDecodeResultRow {
  bool still_in_batch = true, has_grammar = false;
  SpecDecodeStats* stats = nullptr;
  std::function<void(std::int64_t)> commit_decode;
};
struct SpecDecodeResultServices {
  std::function<void()> snapshot_spec_decode_metrics;
  std::function<void(std::span<const std::int64_t>, std::size_t)> on_verify_complete_cpu;
  std::function<void()> advance_grammar_fsm;
};

std::int64_t get_speculative_output_stride(const GenerationBatchResult&);

// Call after the existing result-copy fence. Retained grammar tokens are owned
// by the queued result; the borrowed barrier fills them once, possibly before
// result processing.
std::vector<std::vector<std::int64_t>> resolve_spec_v2_tokens(
    GenerationBatchResult&, std::span<const SpecDecodeResultRow>,
    const SpecDecodeResultServices&);
}  // namespace qvac_grid
