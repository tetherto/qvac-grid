#pragma once

#include "qvac_grid/model_executor/forward_batch.h"

#include <optional>

namespace qvac_grid {

// The forward retains ownership; a backend call borrows only live cache
// locations and positions.
class AttentionRealRowsScope {
 public:
  AttentionRealRowsScope(ForwardBatch& batch, std::int64_t tokens)
      : batch_(batch), locations_(batch.out_cache_loc), positions_(batch.positions) {
    auto locations = locations_.slice(0, 0, tokens);
    auto positions = positions_.defined() ? positions_.slice(0, 0, tokens) : positions_;
    batch_.out_cache_loc = std::move(locations);
    batch_.positions = std::move(positions);
  }
  ~AttentionRealRowsScope() {
    batch_.out_cache_loc = std::move(locations_);
    batch_.positions = std::move(positions_);
  }
  AttentionRealRowsScope(const AttentionRealRowsScope&) = delete;
  AttentionRealRowsScope& operator=(const AttentionRealRowsScope&) = delete;

 private:
  ForwardBatch& batch_;
  at::Tensor locations_, positions_;
};

// Real rows of an extend batch that MLP sync padded beyond its attention
// metadata; target verify plans its own padded rows.
[[nodiscard]] inline std::optional<std::int64_t> padded_extend_real_tokens(
    std::int64_t num_tokens, const ForwardBatch& batch) {
  if (!is_extend(batch.forward_mode) || is_target_verify(batch.forward_mode)) return std::nullopt;
  const auto real = batch.global_num_token_non_padded_cpu;
  if (!real || *real <= 0 || *real >= num_tokens) return std::nullopt;
  return *real;
}

[[nodiscard]] inline at::Tensor pad_with_zero_rows(const at::Tensor& tensor, std::int64_t rows) {
  auto shape = tensor.sizes().vec();
  shape.front() = rows;
  auto full = at::empty(shape, tensor.options());
  full.narrow(0, 0, tensor.size(0)).copy_(tensor);
  full.narrow(0, tensor.size(0), rows - tensor.size(0)).zero_();
  return full;
}

}  // namespace qvac_grid
