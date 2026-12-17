#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace qvac_grid {

// Host registration boundaries. No CUDA context is needed to plan ranges;
// actual registration uses the supplied device runtime.
struct HostRegistrationRange {
  std::uintptr_t pointer;
  std::int64_t bytes;
  bool operator==(const HostRegistrationRange&) const = default;
};
std::vector<HostRegistrationRange> host_registration_ranges(
    std::uintptr_t base, std::int64_t bytes,
    std::optional<std::int64_t> copy_granularity = {},
    std::int64_t hugepage_bytes = 0, std::int64_t chunk_limit_gib = 256);

struct HostRegistrationOps {
  std::function<int(std::uintptr_t, std::int64_t)> register_range;
  std::function<int(std::uintptr_t)> unregister_range;
  std::function<void(const std::string&)> warn;
};

// The allocation owner must call close before unmapping and retain the mapping
// if it fails. close retries only failed ranges, in reverse registration order.
class HostRegistration {
 public:
  explicit HostRegistration(HostRegistrationOps ops);
  ~HostRegistration();
  HostRegistration(const HostRegistration&) = delete;
  HostRegistration& operator=(const HostRegistration&) = delete;
  void register_ranges(const std::vector<HostRegistrationRange>& ranges);
  bool close() noexcept;
  const std::vector<HostRegistrationRange>& ranges() const { return ranges_; }
 private:
  HostRegistrationOps ops_;
  std::vector<HostRegistrationRange> ranges_;
};
}  // namespace qvac_grid
