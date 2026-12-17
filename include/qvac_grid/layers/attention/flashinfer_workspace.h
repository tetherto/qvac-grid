#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include <string_view>

namespace qvac_grid {

// Process-wide FlashInfer byte storage by name/device.
// Growth retains prior allocations because captured graphs may still use them.
// Callers serialize workspace use.
[[nodiscard]] at::Tensor flashinfer_cache_buffer(std::string_view name,
    std::int64_t bytes, const at::Device& device, bool zero_init = false);

}  // namespace qvac_grid
