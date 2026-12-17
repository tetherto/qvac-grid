#pragma once

#include <cstdint>
#include <stdexcept>

namespace qvac_grid {

// A restored prefix is a length, not the position of a token to write.
// EAGLE can retain the entire reserved verify window while an overlapping
// step is in flight, including a window ending exactly at capacity. No KV
// is accessed here: a subsequent token write still requires position < capacity.
inline void validate_qsa_restored_prefix(std::int64_t state_slot,
                                         std::int64_t state_slots,
                                         std::int64_t prefix_length,
                                         std::int64_t capacity) {
  if (state_slot < 0 || state_slot >= state_slots || prefix_length < 0 ||
      prefix_length > capacity) {
    throw std::out_of_range("QSA restored prefix is outside sequence capacity");
  }
}

} // namespace qvac_grid
