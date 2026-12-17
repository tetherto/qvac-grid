#include "qvac_grid/mem_cache/host_pool_sizing.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
namespace {
using I = std::int64_t;
I capacity(double value) {
  // Avoid undefined floating-to-integer conversion at the int64 boundary.
  if (!std::isfinite(value) || value < 0 || value >= std::ldexp(1.0, 63))
    throw std::invalid_argument("HiCache host capacity is outside int64 range");
  return static_cast<I>(value);
}
}  // namespace

I resolve_host_pool_capacity(const HostPoolSizing& s, I row_bytes, I page,
                             std::optional<I> explicit_size) {
  if (page <= 0 || row_bytes <= 0 || s.device_capacity < 0)
    throw std::invalid_argument("HiCache requires valid page, payload and device capacity");
  if (explicit_size) {
    if (*explicit_size <= 0 || *explicit_size % page)
      throw std::invalid_argument("Host token capacity must be positive and page-aligned");
    return *explicit_size;
  }
  I size;
  if (s.host_size_gb > 0) {
    // Python float // preserves a remainder correction at exact boundaries.
    // Match CPython's float_divmod rather than floor(a / b).
    const double bytes = s.host_size_gb * 1e9;
    const double divisor = static_cast<double>(row_bytes);
    const double remainder = std::fmod(bytes, divisor);
    const double quotient = (bytes - remainder) / divisor;
    double floored = std::floor(quotient);
    if (quotient - floored > 0.5) floored += 1;
    size = capacity(floored);
    if (s.sync_fixed_size) size = s.sync_fixed_size(size);
  } else {
    size = capacity(static_cast<double>(s.device_capacity) * s.host_to_device_ratio);
  }
  if (size < 0 || size / page >= std::numeric_limits<I>::max() / page)
    throw std::overflow_error("HiCache padded host capacity overflows int64");
  return (size / page + 1) * page;
}

std::vector<double> split_hicache_size(double gb, std::span<const I> sizes) {
  I total = 0;
  for (auto bytes : sizes) {
    if (bytes < 0 || bytes > std::numeric_limits<I>::max() - total)
      throw std::invalid_argument("HiCache device byte capacity is invalid");
    total += bytes;
  }
  if (total <= 0 || !std::isfinite(gb))
    throw std::invalid_argument("HiCache fixed size requires nonempty device pools");
  std::vector<double> result;
  for (auto bytes : sizes) result.push_back(gb * static_cast<double>(bytes) / total);
  return result;
}
}  // namespace qvac_grid
