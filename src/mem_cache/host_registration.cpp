#include "qvac_grid/mem_cache/host_registration.h"
#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace qvac_grid {
namespace {
std::int64_t checked_product(std::int64_t a, std::int64_t b) {
  if (a && b > std::numeric_limits<std::int64_t>::max() / a)
    throw std::overflow_error("HiCache host registration size overflow");
  return a * b;
}
}  // namespace

std::vector<HostRegistrationRange> host_registration_ranges(
    std::uintptr_t base, std::int64_t bytes, std::optional<std::int64_t> granularity,
    std::int64_t hugepage, std::int64_t limit_gib) {
  if (bytes < 0 || hugepage < 0 || (granularity && *granularity <= 0))
    throw std::invalid_argument("HiCache registration requires nonnegative sizes and positive copy granularity");
  if (hugepage && bytes % hugepage) {
    const auto padding = hugepage - bytes % hugepage;
    if (bytes > std::numeric_limits<std::int64_t>::max() - padding)
      throw std::overflow_error("HiCache host registration rounding overflow");
    bytes += padding;
  }
  if (static_cast<std::uint64_t>(bytes) > std::numeric_limits<std::uintptr_t>::max() - base)
    throw std::overflow_error("HiCache host registration address overflow");
  auto chunk = bytes;  // A single range when the copy layout is unknown.
  if (granularity) {
    const auto alignment = checked_product(*granularity / std::gcd(*granularity, std::max(hugepage, std::int64_t{1})),
                                          std::max(hugepage, std::int64_t{1}));
    const auto limit = checked_product(std::max(limit_gib, std::int64_t{1}), 1LL << 30);
    if (alignment > limit)
      throw std::invalid_argument("Host registration alignment exceeds the configured chunk limit");
    chunk = limit / alignment * alignment;
  }
  std::vector<HostRegistrationRange> ranges;
  for (std::int64_t offset = 0; offset < bytes;) {
    const auto size = std::min(chunk, bytes - offset);
    ranges.push_back({base + static_cast<std::uintptr_t>(offset), size});
    offset += size;
  }
  return ranges;
}

HostRegistration::HostRegistration(HostRegistrationOps ops) : ops_(std::move(ops)) {
  if (!ops_.register_range || !ops_.unregister_range)
    throw std::invalid_argument("HiCache host registration requires device runtime callbacks");
}
HostRegistration::~HostRegistration() { close(); }

void HostRegistration::register_ranges(const std::vector<HostRegistrationRange>& ranges) {
  if (!ranges_.empty()) throw std::logic_error("HiCache host allocation is already registered");
  ranges_.reserve(ranges.size());  // allocation cannot fail after registration
  try {
    for (const auto& range : ranges) {
      const int rc = ops_.register_range(range.pointer, range.bytes);
      if (rc) throw std::runtime_error("cudaHostRegister failed (rc=" + std::to_string(rc) +
          ") at pointer=" + std::to_string(range.pointer) + " size=" + std::to_string(range.bytes) +
          "; host buffer is not pinned and transfers may return stale data");
      ranges_.push_back(range);
    }
  } catch (...) {
    close();
    throw;
  }
}

bool HostRegistration::close() noexcept {
  // Erase in place: cleanup must not allocate, and one failure must not prevent
  // later ranges from being released. Keep failures in original order for retry.
  for (std::size_t i = ranges_.size(); i > 0; --i) {
    int rc = -1;
    try { rc = ops_.unregister_range(ranges_[i - 1].pointer); } catch (...) {}
    if (!rc) {
      ranges_.erase(ranges_.begin() + static_cast<std::ptrdiff_t>(i - 1));
    } else if (ops_.warn) {
      try { ops_.warn("cudaHostUnregister failed (rc=" + std::to_string(rc) +
                      "); retaining registered host range for retry"); } catch (...) {}
    }
  }
  return ranges_.empty();
}
}  // namespace qvac_grid
