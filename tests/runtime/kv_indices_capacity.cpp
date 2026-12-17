#include "qvac_grid/layers/attention/kv_indices.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
template <class Exception, class F> void rejects(F fn) {
  try { fn(); } catch (const Exception&) { return; }
  throw std::runtime_error("invalid graph capacity accepted");
}
}  // namespace

int main() {
  try {
    using qvac_grid::cuda_graph_kv_indices_capacity;
    // The image stress has eight 8192-token histories sharing a cached
    // prefix. Its physical 49152-token pool is not a bound on CSR length.
    require(cuda_graph_kv_indices_capacity(8, 32768) == 262144,
            "graph capacity differs from pinned upstream");
    for (const auto batch : {1, 2, 4, 8}) {
      for (const auto length : {79, 6144, 6145, 6146, 8192, 32768}) {
        const auto logical = std::int64_t(batch) * length + (8 - batch);
        require(logical <= cuda_graph_kv_indices_capacity(8, 32768),
                "shared histories or padded rows exceed graph capacity");
      }
    }
    require(8 * (6145 + 1) > 49152 + 8 + 1,
            "regression no longer crosses the old physical-pool bound");
    // Context length includes processed image positions; no text-token,
    // physical-pool, batch-specific or model-specific calibration applies.
    require(cuda_graph_kv_indices_capacity(3, 101) == 303,
            "non-power-of-two graph capacity differs");
    require(cuda_graph_kv_indices_capacity(1, 1) == 1,
            "single-position graph capacity differs");
    require(cuda_graph_kv_indices_capacity(65536, 65536) == 4294967296LL,
            "graph sizing truncated to int32");
    for (const auto invalid : {0, -1}) {
      rejects<std::invalid_argument>([&] { cuda_graph_kv_indices_capacity(invalid, 1); });
      rejects<std::invalid_argument>([&] { cuda_graph_kv_indices_capacity(1, invalid); });
    }
    rejects<std::overflow_error>([] {
      cuda_graph_kv_indices_capacity(2, std::numeric_limits<std::int64_t>::max());
    });
    // Token-block parallelism of the KV index gather follows the pinned
    // spec_kv_index_token_blocks: one program below a 32768-wide table, else
    // one per 8192 tokens of the length bound, at most 512 programs in total.
    using qvac_grid::kv_index_token_blocks;
    require(kv_index_token_blocks(32767, 1 << 20, 1) == 1, "narrow table must keep the 1D gather");
    require(kv_index_token_blocks(262144, 100, 1) == 1, "short rows must keep the 1D gather");
    require(kv_index_token_blocks(262144, 16384, 1) == 2, "16K row blocks differ");
    require(kv_index_token_blocks(262144, 65536, 1) == 8, "64K row blocks differ");
    require(kv_index_token_blocks(262144, 65537, 1) == 9, "block count must round up");
    require(kv_index_token_blocks(262144, -1, 1) == 32, "unknown bound must use the table width");
    require(kv_index_token_blocks(65536, 1 << 20, 1) == 8, "bound must be capped by the table width");
    require(kv_index_token_blocks(262144, 4 * 65536, 4) == 32, "batched blocks differ");
    require(kv_index_token_blocks(262144, 1 << 22, 64) == 8, "512-program cap differs");
    require(kv_index_token_blocks(40000, 1 << 30, 600) == 1, "oversubscribed batch must keep one block");
    require(kv_index_token_blocks(262144, 65536, 0) == 1, "empty batch must keep one block");
    std::cout << "logical decode KV graph capacity and token blocks match upstream\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
