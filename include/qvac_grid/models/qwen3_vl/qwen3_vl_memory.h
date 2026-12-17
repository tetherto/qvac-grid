#pragma once

#include <cstdint>
#include <filesystem>

namespace qvac_grid {

// Qwen3VL module sharding, shared by Qwen3.5 and Qwen4Exp. BF16 per-rank
// parameters; the model-owned implementation rejects unknown tensor layouts.
[[nodiscard]] std::int64_t checkpoint_vision_tower_bytes(
    const std::filesystem::path& model_directory, std::int64_t tp_size = 1);

}  // namespace qvac_grid
