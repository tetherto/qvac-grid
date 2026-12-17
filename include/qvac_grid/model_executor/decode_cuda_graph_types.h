#pragma once

// The identity and state of the decode CUDA graphs a model worker captures.
// Graphs are keyed by batch size, forward mode, per-request token width and
// captured layer range.

#include <cstdint>
#include <vector>

#include "qvac_grid/model_executor/forward_batch.h"

namespace qvac_grid {

enum class DecodeGraphExecutionKind {
  Eager,
  Capture,
  Replay,
};

struct DecodeGraphKey {
  ForwardMode forward_mode = ForwardMode::DECODE;
  std::int64_t token_width = 1;
  std::int64_t batch_size = 0;
  // Zero captures the full model. A later pipeline stage captures its own
  // layer range under the same graph owner.
  std::int64_t layer_range = 0;

  bool operator==(const DecodeGraphKey &) const = default;
};

struct DecodeGraphState {
  std::uint64_t generation = 0;
  std::vector<std::int64_t> batch_sizes;
  std::vector<DecodeGraphKey> captured_graphs;
  std::uint64_t capture_count = 0;
  std::uint64_t replay_count = 0;
};

} // namespace qvac_grid
