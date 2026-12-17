#include "qvac_grid/common/constant_time.h"

namespace qvac_grid {
bool constant_time_equal(std::string_view left, std::string_view right) noexcept {
  if (left.size() != right.size()) return false;
  // Volatile reads prevent the optimizer from replacing the full scan with
  // an early-exit memcmp, including with link-time optimization enabled.
  const volatile unsigned char* a =
      reinterpret_cast<const unsigned char*>(left.data());
  const volatile unsigned char* b =
      reinterpret_cast<const unsigned char*>(right.data());
  volatile unsigned difference = 0;
  for (std::size_t i = 0; i < left.size(); ++i) difference = difference | (a[i] ^ b[i]);
  return difference == 0;
}
}  // namespace qvac_grid
