// eagle_device_attention against the host row builder it replaces: live rows
// follow req_to_token from each committed length (plus M-RoPE offsets),
// padded rows keep slot zero, pad_position and pad_kv.
#include "qvac_grid/speculative/eagle_utils.h"
#include <array>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace qvac_grid;

int main() {
  try {
    const auto i64 = at::TensorOptions().dtype(at::kLong);
    // Strided request table: a narrowed view, like a shared draft mapping.
    const auto storage = at::arange(5 * 40, i64).view({5, 40}).to(at::kInt);
    const auto table = storage.narrow(1, 0, 32);
    const std::vector<std::int64_t> requests{3, 1, 0, 0}, bases{7, 12, 0, 0}, offsets{0, -4, 0, 0};
    const std::int64_t live = 2;
    for (const bool shifted : {false, true}) {
      for (const auto& [first, tokens, pad_kv, pad_position] :
           std::vector<std::array<std::int64_t, 4>>{{0, 4, 5, 0}, {2, 1, 3, 2}, {0, 4, 1, 0}}) {
        const auto rows = eagle_device_attention(table, at::tensor(requests, i64),
            at::tensor(bases, i64), shifted ? at::tensor(offsets, i64) : at::Tensor{}, live,
            first, tokens, pad_kv, pad_position);
        if (rows.positions.numel() != 4 * tokens || rows.cache_loc.numel() != 4 * tokens ||
            rows.kv_lens.numel() != 4 || rows.cache_loc.scalar_type() != at::kLong ||
            rows.kv_lens.scalar_type() != at::kLong)
          throw std::runtime_error("EAGLE device rows have the wrong shape");
        for (std::int64_t row = 0; row < 4; ++row) {
          const bool real = row < live;
          const auto kv = rows.kv_lens[row].item<std::int64_t>();
          if (kv != (real ? bases[row] + first + tokens : pad_kv))
            throw std::runtime_error("EAGLE device KV length differs from the host builder");
          for (std::int64_t t = 0; t < tokens; ++t) {
            const auto column = bases[row] + first + t;
            const auto position = rows.positions[row * tokens + t].item<std::int64_t>();
            const auto location = rows.cache_loc[row * tokens + t].item<std::int64_t>();
            if (position != (real ? column + (shifted ? offsets[row] : 0) : pad_position) ||
                location != (real ? table[requests[row]][column].item<std::int64_t>() : 0))
              throw std::runtime_error("EAGLE device position or write location differs");
          }
        }
      }
    }
    bool rejected = false;
    try {
      (void)eagle_device_attention(table, at::tensor(requests, i64).to(at::kInt),
          at::tensor(bases, i64), {}, live, 0, 1, 1, 0);
    } catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("EAGLE device rows accepted int32 request rows");
    std::cout << "eagle device attention: ok\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
