#pragma once
#include <string_view>

namespace qvac_grid {
// Length is public. For equal lengths, access every byte regardless of content.
[[nodiscard]] bool constant_time_equal(std::string_view left,
                                       std::string_view right) noexcept;
}  // namespace qvac_grid
