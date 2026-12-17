#include "qvac_grid/managers/request_length.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

void check(std::uint32_t requested, std::uint32_t minimum,
           std::int64_t input, std::int64_t context, std::int64_t capacity,
           std::int64_t page, std::uint32_t expected) {
  const auto limits = qvac_grid::init_req_max_new_tokens(
      requested, minimum, input, std::min(context - 1, capacity - 1),
      capacity, page);
  if (limits.max_new_tokens != expected ||
      limits.min_new_tokens != std::min(minimum, expected))
    throw std::runtime_error("request-length clamp differs from upstream");
}

void test_boundaries() {
  // Normal-document serving regression: the clamp gives 959, not 1000.
  check(1000, 0, 10198, 11200, 11264, 64, 959);
  check(1000, 1000, 10198, 11200, 11264, 64, 959);
  check(1000, 900, 10198, 11200, 11264, 64, 959);
  // The same document has enough space with one more KV page.
  check(1000, 1000, 10198, 11264, 11328, 64, 1000);
  // Exact page alignment, one token either side, and strict admission '<'.
  check(100, 0, 63, 256, 192, 64, 63);
  check(100, 0, 64, 256, 192, 64, 63);
  check(100, 0, 65, 256, 192, 64, 0);
  check(63, 63, 64, 256, 192, 64, 63);
  // Context bound is independent of the page-reserve bound.
  check(100, 100, 90, 100, 256, 1, 8);
  check(0, 0, 90, 100, 256, 1, 0);
  check(5, 2, 90, 100, 256, 1, 5);
  // Requests already invalid for input length still cannot underflow.
  check(100, 100, 256, 128, 128, 64, 0);
  check(100, 100, std::numeric_limits<std::int64_t>::max(), 128, 128,
        64, 0);
  check(std::numeric_limits<std::uint32_t>::max(), 0, 90, 100, 256, 1, 8);
}

void test_reference_grid() {
  // Closed-form max_new_tokens limit (the scheduler's request clamp with the
  // base allocator's memory bound) over a grid. The shared-byte pool
  // overrides are not covered. Exercise page-1 and paged allocators, both
  // binding limits, zero-output prefill, and min-token repair.
  for (const std::int64_t page : {1, 4, 16, 64, 256}) {
    for (const std::int64_t pages : {1, 2, 3, 8, 32}) {
      const std::int64_t capacity = pages * page;
      if (capacity <= 1)
        continue;
      for (const std::int64_t context : {capacity / 2 + 2, capacity + 128}) {
        for (std::int64_t input = 0; input <= capacity + page; ++input) {
          for (const std::uint32_t requested : {0U, 1U, 7U, 1000U}) {
            const std::int64_t rounded = ((input + page - 1) / page) * page;
            const auto expected = static_cast<std::uint32_t>(
                std::max<std::int64_t>(
                    0, std::min({static_cast<std::int64_t>(requested),
                                 std::min(context - 1, capacity - 1) - input - 1,
                                 capacity - rounded - page - 1})));
            check(requested, requested, input, context, capacity, page, expected);
            check(requested, 0, input, context, capacity, page, expected);
          }
        }
      }
    }
  }
}

} // namespace

int main() {
  try {
    test_boundaries();
    test_reference_grid();
  } catch (const std::exception &error) {
    std::cerr << "request_length_smoke failure: " << error.what() << '\n';
    return 1;
  }
  std::cout << "request_length=ok\npage_reserve_clamp=true\n"
               "context_clamp=true\nmin_new_tokens_invariant=true\n"
               "upstream_reference_grid=true\n";
}
