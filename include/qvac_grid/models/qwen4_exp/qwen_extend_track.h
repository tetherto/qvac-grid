#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qvac_grid {

// ForwardBatch.mamba_track_* of one extend, per row in batch order: the
// recurrent slot that receives the state at the last checkpoint-grid boundary
// (-1: untracked) and mamba_track_seqlens - extend_prefix_lens.
struct QwenExtendTrack {
  std::vector<std::int64_t> slots;
  std::vector<std::int64_t> track_lengths;
  std::int64_t chunk_size = 64;  // mamba_cache_chunk_size

  [[nodiscard]] bool any() const {
    return std::any_of(slots.begin(), slots.end(), [](std::int64_t slot) { return slot >= 0; });
  }
  // The track length rounded down to chunk_size and clamped to the row: the
  // offset the PLE side states are gathered at.
  [[nodiscard]] std::int64_t aligned_offset(std::size_t row, std::int64_t length) const {
    const std::int64_t aligned = track_lengths[row] / chunk_size * chunk_size;
    return std::clamp<std::int64_t>(aligned, 0, length);
  }
};

}  // namespace qvac_grid
