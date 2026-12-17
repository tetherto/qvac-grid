#pragma once

#include <string_view>

#include <unistd.h>

namespace qvac_grid {
// Rank processes share stderr. A diagnostic trace record goes out in one
// write, so records of different ranks never splice into each other.
inline void write_trace(std::string_view line) {
  [[maybe_unused]] const ssize_t written = ::write(STDERR_FILENO, line.data(), line.size());
}
}  // namespace qvac_grid
