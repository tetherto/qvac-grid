#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace qvac_grid {
using MRopeGrid = std::array<std::int64_t,3>;
struct MRopePositions {
  std::vector<std::int64_t> positions; // axis-major [3, sequence length]
  std::int64_t delta = 0;
};

// The ordinal temporal-grid branch of M-RoPE position indexing.
// Processor policy supplies the grid granularity; no architecture dispatch
// lives here.
MRopePositions get_rope_index(std::span<const std::int64_t> input_ids,
    std::span<const MRopeGrid> image_grid_thw,
    std::span<const MRopeGrid> video_grid_thw,
    std::int64_t spatial_merge_size, std::int64_t image_token_id,
    std::int64_t video_token_id, std::int64_t vision_start_token_id,
    bool split_video_frames);
} // namespace qvac_grid
