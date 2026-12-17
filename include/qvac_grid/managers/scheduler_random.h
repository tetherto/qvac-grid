#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <cstddef>

namespace qvac_grid {
// CPython _random's integer seeding and random.Random._randbelow. Scheduling
// shuffle must agree across TP ranks and with CPython's random.shuffle.
class SchedulerRandom {
 public:
  explicit SchedulerRandom(std::uint64_t seed = 0) {
    state_[0] = 19650218U;
    for (std::uint32_t i = 1; i < 624; ++i)
      state_[i] = 1812433253U * (state_[i-1] ^ (state_[i-1] >> 30)) + i;
    std::array<std::uint32_t, 2> key{static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32)};
    const std::size_t count = key[1] ? 2 : 1;
    std::size_t i = 1, j = 0;
    for (int k = 0; k < 624; ++k) {
      state_[i] = (state_[i] ^ ((state_[i-1] ^ (state_[i-1] >> 30)) * 1664525U)) + key[j] + j;
      if (++i == 624) { state_[0] = state_[623]; i = 1; }
      if (++j == count) j = 0;
    }
    for (int k = 0; k < 623; ++k) {
      state_[i] = (state_[i] ^ ((state_[i-1] ^ (state_[i-1] >> 30)) * 1566083941U)) - i;
      if (++i == 624) { state_[0] = state_[623]; i = 1; }
    }
    state_[0] = 0x80000000U;
  }
  std::uint32_t next() {
    if (index_ == 624) {
      for (std::size_t i = 0; i < 624; ++i) {
        const auto y = (state_[i] & 0x80000000U) | (state_[(i+1)%624] & 0x7fffffffU);
        state_[i] = state_[(i+397)%624] ^ (y >> 1) ^ ((y & 1) ? 0x9908b0dfU : 0);
      }
      index_ = 0;
    }
    auto y = state_[index_++];
    y ^= y >> 11; y ^= (y << 7) & 0x9d2c5680U;
    y ^= (y << 15) & 0xefc60000U; y ^= y >> 18;
    return y;
  }
  std::size_t below(std::size_t n) {
    const auto bits = std::bit_width(n);
    std::uint64_t value;
    do {
      value = bits <= 32 ? next() >> (32-bits)
          : std::uint64_t(next()) | (std::uint64_t(next() >> (64-bits)) << 32);
    } while (value >= n);
    return value;
  }
 private:
  std::array<std::uint32_t, 624> state_{};
  std::size_t index_ = 624;
};
} // namespace qvac_grid
