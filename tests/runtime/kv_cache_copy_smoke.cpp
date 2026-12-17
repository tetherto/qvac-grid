#include "qvac_grid/mem_cache/kv_cache_copy.h"
#include "qvac_grid/speculative/eagle_utils.h"
#include <ATen/Functions.h>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
}
int main() {
  try {
    // CPU kernel injection verifies the launch contract, chunk boundaries,
    // storage ownership and actual cross-layer moves without CUDA inputs.
    for (const auto row_bytes : {128, 4096, 8192}) {
      auto key = at::arange(600, at::kLong).to(at::kByte).view({600, 1}).repeat({1, row_bytes});
      auto value = key.clone().bitwise_xor_(127);
      const auto original_key = key.clone(), original_value = value.clone();
      int calls = 0;
      qvac_grid::KvCacheCopy copy({key, value},
          [&](const at::Tensor& pointers, const at::Tensor& strides,
              const at::Tensor& target, const at::Tensor& source, std::int64_t count,
              std::int64_t bucket,
              const qvac_grid::KvCacheCopyConfig& config) {
            require(pointers.scalar_type() == at::kUInt64 && pointers.numel() == 2,
                    "KV pointer table differs");
            require(pointers.data_ptr<std::uint64_t>()[0] ==
                        reinterpret_cast<std::uintptr_t>(key.data_ptr()), "KV storage changed");
            require(strides[0].item<std::int64_t>() == row_bytes, "KV row bytes differ");
            require(count <= config.num_locs_upper, "KV copy exceeded chunk bound");
            require(count <= bucket && bucket <= config.num_locs_upper,
                    "KV specialization exceeded chunk bound");
            for (auto buffer : {key, value})
              buffer.index_copy_(0, target.narrow(0, 0, count),
                                 buffer.index_select(0, source.narrow(0, 0, count)));
            ++calls;
          });
      require(calls == 1, "KV copy was not warmed at initialization");
      const auto config = copy.config();
      require(config.bytes_per_tile == (row_bytes >= 8192 ? 512 : row_bytes >= 4096 ? 256 : 128),
              "KV tiling differs from upstream");
      const auto source = at::arange(1, 281, at::kLong);
      const auto target = source + 300;
      copy.move(target, source);
      require(calls == 1 + (280 + config.num_locs_upper - 1) / config.num_locs_upper,
              "KV copy chunk count differs");
      require(at::equal(key.index_select(0, target), original_key.index_select(0, source)) &&
              at::equal(value.index_select(0, target), original_value.index_select(0, source)),
              "KV copy changed data");
      copy.move(at::empty({0}, at::kLong), at::empty({0}, at::kLong));
      try {
        copy.move(target.to(at::kInt), source);
        throw std::runtime_error("KV copy accepted incompatible locations");
      } catch (const std::invalid_argument&) {}
    }
    const auto accepted = at::tensor({0, 3, -1, -1, 4, 6, 7, -1}, at::kInt).view({2, 4});
    const auto locations = qvac_grid::eagle_kv_move_locations(
        accepted, at::arange(100, 108, at::kLong), 4);
    require(at::equal(locations.target, at::tensor({100, 101, 104, 105, 106, 0, 0, 0}, at::kLong)) &&
            at::equal(locations.source, at::tensor({100, 103, 104, 106, 107, 0, 0, 0}, at::kLong)),
            "accepted tree KV move order differs");
    std::cout << "KV startup plan, chunked copies and accepted tree locations pass\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
  }
}
