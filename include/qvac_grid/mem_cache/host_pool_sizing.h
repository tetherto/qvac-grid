#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace qvac_grid {

// Resolved inputs to HostKVCache/MambaPoolHost construction. Fixed
// sizes are decimal GB, including fractional shares from the hybrid assembler.
struct HostPoolSizing {
  std::int64_t device_capacity = 0;
  double host_to_device_ratio = 2.0;
  double host_size_gb = 0.0;
  // Syncs a fixed HiCache size: caller binds the PP CPU group's MIN, if any.
  std::function<std::int64_t(std::int64_t)> sync_fixed_size;
};

std::int64_t resolve_host_pool_capacity(
    const HostPoolSizing& sizing, std::int64_t bytes_per_token,
    std::int64_t page_size, std::optional<std::int64_t> host_token_capacity = {});

// Splits host_size_gb across pools in proportion to their device bytes; sizes
// come from device pool descriptors (host_capacity_bytes, or
// get_kv_size_bytes), never model names.
std::vector<double> split_hicache_size(double host_size_gb,
                                      std::span<const std::int64_t> device_pool_bytes);

}  // namespace qvac_grid
