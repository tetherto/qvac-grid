#pragma once

#include <cstdint>
#include <optional>

namespace qvac_grid {
// The dispatcher knows the local count in eager execution. Capture uses a
// common estimate so graph replay can accept a different expert distribution.
inline std::int64_t humming_grouped_rows(std::int64_t slots, std::int64_t owners,
                                        std::optional<std::int64_t> local) {
  return local ? *local : slots / owners + (slots % owners != 0);
}
}  // namespace qvac_grid
