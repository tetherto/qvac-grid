#pragma once

#include <ATen/ATen.h>

#include <cstdint>

namespace qvac_grid {

// Qwen4Exp layer positions come in two layouts:
//   [4, T]  rows 0-2 are the M-RoPE temporal/height/width positions and row 3
//           the sequence position. The executable model, the decode, verify
//           and draft CUDA graphs and every eager forward use this layout; for
//           text rows all four rows hold the sequence position.
//   [3, T]  the M-RoPE axes alone, with row 0 doubling as the sequence
//           position. Only text batches use it (the captured prefill graphs
//           and direct model callers).
// Rotary embeddings read the M-RoPE rows. QSA sequence lengths, KV locations,
// compression groups and the n-gram history follow the sequence position.
inline constexpr std::int64_t kQwenRopeAxes = 3;
inline constexpr std::int64_t kQwenPositionRows = 4;

[[nodiscard]] inline bool qwen_valid_positions(const at::Tensor &positions) {
  return positions.defined() && positions.dim() == 2 &&
         (positions.size(0) == kQwenRopeAxes || positions.size(0) == kQwenPositionRows);
}

[[nodiscard]] inline bool qwen_valid_positions(const at::Tensor &positions,
                                               std::int64_t tokens) {
  return qwen_valid_positions(positions) && positions.size(1) == tokens;
}

// [T]: the sequence position of each token.
[[nodiscard]] inline at::Tensor qwen_sequence_positions(const at::Tensor &positions) {
  return positions.select(0, positions.size(0) == kQwenPositionRows ? kQwenRopeAxes : 0);
}

// [3, T]: the M-RoPE axes (a view; the row stride may exceed T).
[[nodiscard]] inline at::Tensor qwen_rope_positions(const at::Tensor &positions) {
  return positions.size(0) == kQwenRopeAxes ? positions
                                            : positions.narrow(0, 0, kQwenRopeAxes);
}

// [4, T] text positions: every row holds the sequence position.
[[nodiscard]] inline at::Tensor qwen_text_positions(const at::Tensor &sequence) {
  return sequence.reshape({1, -1}).repeat({kQwenPositionRows, 1});
}

// [4, T] from the M-RoPE axes [3, T] and the sequence positions [T].
[[nodiscard]] inline at::Tensor qwen_multimodal_positions(const at::Tensor &rope,
                                                          const at::Tensor &sequence) {
  return at::cat({rope.to(at::kLong), sequence.to(at::kLong).reshape({1, -1})}, 0);
}

// [4, T] whose M-RoPE axes are the sequence position plus a per-row delta
// (the generated, verified and drafted rows of image requests).
[[nodiscard]] inline at::Tensor qwen_shifted_positions(const at::Tensor &sequence,
                                                       const at::Tensor &delta) {
  const at::Tensor flat = sequence.to(at::kLong).reshape({1, -1});
  return at::cat({(flat + delta.to(at::kLong).reshape({1, -1})).expand({kQwenRopeAxes, -1}),
                  flat},
                 0);
}

}  // namespace qvac_grid
