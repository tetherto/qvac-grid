#pragma once
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>

namespace qvac_grid {
// resolve_shared_experts_config: model classes supply their eligibility gate
// and count; the shared resolver knows no model name.
struct SharedExpertsConfig {
  bool fusion_disabled = false;
  std::int64_t num_fused_shared_experts = 0;
  bool use_waterfill = false;
  std::int64_t num_shared_topk_slots() const {
    return use_waterfill ? 0 : num_fused_shared_experts;
  }
};
inline SharedExpertsConfig resolve_shared_experts_config(bool disabled,
    const std::function<std::optional<std::string>()>& gate = {},
    const std::function<std::int64_t()>& count = {}) {
  if (!disabled && gate && gate()) disabled = true;
  const auto fused = disabled || !gate || !count ? 0 : count();
  if (fused < 0) throw std::invalid_argument("shared expert count must be nonnegative");
  return {disabled, fused};
}
}  // namespace qvac_grid
