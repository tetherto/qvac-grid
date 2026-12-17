#pragma once

// The per-attention component identity of the unified radix cache.

#include <cstddef>
#include <cstdint>

namespace qvac_grid::unified_cache {

// An integer enum so that per-node storage (UnifiedTreeNode::component_data,
// the LRU pointer slots) is indexed directly.
enum class ComponentType : std::uint8_t {
  FULL = 0,
  SWA = 1,
  MAMBA = 2,
  C128 = 3,
};

// The number of component types: the four fixed ids.
inline constexpr std::size_t kNumComponentTypes = 4;

inline constexpr ComponentType BASE_COMPONENT_TYPE = ComponentType::FULL;

[[nodiscard]] constexpr std::size_t index_of(ComponentType component_type) noexcept {
  return static_cast<std::size_t>(component_type);
}

// The lower-case name.
[[nodiscard]] constexpr const char* to_string(ComponentType component_type) noexcept {
  switch (component_type) {
    case ComponentType::FULL:
      return "full";
    case ComponentType::SWA:
      return "swa";
    case ComponentType::MAMBA:
      return "mamba";
    case ComponentType::C128:
      return "c128";
  }
  return "unknown";
}

}  // namespace qvac_grid::unified_cache
