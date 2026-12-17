#include "qvac_grid/managers/scheduler_components/batch_result_processor.h"
#include "qvac_grid/model_executor/constrained_decoding.h"
#include "qvac_grid/sampling/grammar_accept.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace qvac_grid {
namespace {
void update_histogram(std::vector<std::int64_t>& histogram, std::int64_t value) {
  if (value >= static_cast<std::int64_t>(histogram.size()))
    histogram.resize(static_cast<std::size_t>(value + 1), 0);
  // Match Python indexing, including an invalid negative count raising when
  // no corresponding histogram entry exists; never index native memory unsafely.
  if (value < 0) value += static_cast<std::int64_t>(histogram.size());
  ++histogram.at(static_cast<std::size_t>(value));
}
std::vector<std::int64_t> host_values(const at::Tensor& tensor) {
  TORCH_CHECK(tensor.defined() && tensor.device().is_cpu() && tensor.dim() == 1,
      "speculative result requires a one-dimensional CPU tensor");
  const auto values = tensor.to(at::kLong).contiguous();
  std::vector<std::int64_t> out(static_cast<std::size_t>(values.numel()));
  if (!out.empty()) std::copy_n(values.const_data_ptr<std::int64_t>(), out.size(), out.begin());
  return out;
}
std::vector<std::int64_t> slice_tokens(const std::vector<std::int64_t>& tokens,
    std::size_t row, std::int64_t stride, std::int64_t accepted) {
  // List-slice semantics (a negative end counts from the back). Clamp to the
  // list, not the row stride: the worker owns the valid acceptance envelope.
  const auto size = static_cast<std::int64_t>(tokens.size());
  const auto start = static_cast<std::int64_t>(row) * stride;
  auto end = start + accepted;
  if (end < 0) end += size;
  const auto begin = std::min(start, size);
  end = std::clamp(end, begin, size);
  return {tokens.begin() + begin, tokens.begin() + end};
}
}  // namespace

void SpecDecodeStats::update_spec_correct_drafts_histogram(std::int64_t value) {
  update_histogram(spec_correct_drafts_histogram, value);
}
void SpecDecodeStats::update_spec_cap_lens_histogram(std::int64_t value) {
  update_histogram(spec_cap_lens_histogram, value);
}
std::int64_t get_speculative_output_stride(const GenerationBatchResult& result) {
  const auto stride = result.speculative_output_stride
      ? result.speculative_output_stride : result.speculative_num_draft_tokens;
  if (!stride || *stride < 1)
    throw std::runtime_error("speculative result is missing a positive output row stride");
  return *stride;
}

void advance_grammar_fsm(GenerationBatchResult& result, ForwardMode mode,
    bool has_grammar, std::span<const GrammarResultRow> rows) {
  if (result.grammar_advanced || !has_grammar) return;
  const bool decode = is_decode(mode);
  if (!decode && !is_extend(mode)) return;
  result.synchronize_copy();
  const auto tokens = host_values(result.next_token_ids);
  const auto advance = [](const GrammarResultRow& row,
      const std::vector<std::int64_t>& selected) {
    auto accepted = accept_grammar_tokens(row.grammar,
        std::vector<std::uint32_t>(selected.begin(), selected.end()));
    if (accepted.error) {
      TORCH_CHECK(row.request_finish, "grammar rejection requires request-finish service");
      row.request_finish(grammar_accept_finish(*accepted.error));
    }
    return std::vector<std::int64_t>(accepted.tokens.begin(), accepted.tokens.end());
  };
  if (!decode) {
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto& row = rows[i];
      if (row.grammar && row.still_in_batch && !row.chunked)
        advance(row, {tokens.at(i)});
    }
    result.grammar_advanced = true;
    return;
  }
  // A non-speculative decode still waits/copies above, but its ordinary
  // grammar advancement is left to the ordinary decode result processor.
  if (!result.accept_lens.defined()) return;
  const auto accepted = host_values(result.accept_lens);
  const auto stride = get_speculative_output_stride(result);
  std::vector<std::optional<std::vector<std::int64_t>>> retained(rows.size());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& row = rows[i];
    if (row.grammar && row.still_in_batch)
      retained[i] = advance(row, slice_tokens(tokens, i, stride, accepted.at(i)));
  }
  result.grammar_retained_tokens = std::move(retained);
  result.grammar_advanced = true;
}

std::vector<std::vector<std::int64_t>> resolve_spec_v2_tokens(
    GenerationBatchResult& result, std::span<const SpecDecodeResultRow> rows,
    const SpecDecodeResultServices& services) {
  TORCH_CHECK(result.next_token_ids.device().is_cpu() && result.accept_lens.device().is_cpu(),
      "speculative result must be copied to CPU before token resolution");
  if (services.snapshot_spec_decode_metrics) services.snapshot_spec_decode_metrics();
  const auto tokens = host_values(result.next_token_ids);
  const auto accepted = host_values(result.accept_lens);
  const auto stride = get_speculative_output_stride(result);
  result.num_correct_drafts_per_req_cpu = accepted;
  for (auto& count : *result.num_correct_drafts_per_req_cpu)
    count -= result.num_non_draft_tokens_per_req;
  result.num_correct_drafts = std::accumulate(result.num_correct_drafts_per_req_cpu->begin(),
      result.num_correct_drafts_per_req_cpu->end(), std::int64_t{0});
  const auto blocks = result.block_accept_lens.defined()
      ? std::optional(host_values(result.block_accept_lens)) : std::nullopt;
  const auto caps = result.cap_lens.defined()
      ? std::optional(host_values(result.cap_lens)) : std::nullopt;
  result.num_block_accept_tokens = blocks
      ? std::accumulate(blocks->begin(), blocks->end(), std::int64_t{0}) : 0;
  result.num_cap_tokens = caps
      ? std::accumulate(caps->begin(), caps->end(), std::int64_t{0}) : 0;
  if (services.on_verify_complete_cpu)
    services.on_verify_complete_cpu(*result.num_correct_drafts_per_req_cpu, rows.size());
  if (services.advance_grammar_fsm) services.advance_grammar_fsm();
  std::vector<std::vector<std::int64_t>> predicted;
  predicted.reserve(rows.size());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    auto output = slice_tokens(tokens, i, stride, accepted.at(i));
    const auto& row = rows[i];
    if (row.still_in_batch) {
      if (row.has_grammar) {
        TORCH_CHECK(result.grammar_retained_tokens &&
            result.grammar_retained_tokens->at(i), "speculative grammar retained no token list");
        output = *result.grammar_retained_tokens->at(i);
      }
      TORCH_CHECK(row.stats && row.commit_decode, "speculative result requires live request services");
      row.commit_decode(static_cast<std::int64_t>(output.size()));
      auto& stats = *row.stats;
      ++stats.spec_verify_ct;
      const auto correct = result.num_correct_drafts_per_req_cpu->at(i);
      stats.spec_num_correct_drafts += correct;
      stats.update_spec_correct_drafts_histogram(correct);
      if (blocks) stats.spec_num_block_accept_tokens += blocks->at(i);
      if (caps) {
        stats.spec_num_cap_tokens += caps->at(i);
        stats.update_spec_cap_lens_histogram(caps->at(i));
      }
    }
    predicted.push_back(std::move(output));
  }
  return predicted;
}
}  // namespace qvac_grid
