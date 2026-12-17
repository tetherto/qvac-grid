#pragma once
#include "qvac_grid/models/deepseek_v41/deepseek_v41_engram.h"
#include <filesystem>
namespace qvac_grid {
// Only package generation invokes HF normalization/NumPy. Serving verifies
// both the metadata artifact and every tokenizer/config input before use.
std::unique_ptr<DeepseekV41EngramHistory> deepseek_v41_load_engram_history(
    const PackageKernels& kernels,const std::filesystem::path& checkpoint,
    std::int64_t request_slots);
}  // namespace qvac_grid
