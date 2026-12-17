#include "qvac_grid/mem_cache/paged_sequence_allocator.h"
#include "qvac_grid/layers/attention/qsa_sequence_capacity.h"
#include "qvac_grid/mem_cache/allocation_sizing.h"
#include "qvac_grid/mem_cache/request_to_token_pool.h"

#include <iostream>
#include <stdexcept>

namespace {
void require(bool value, const char *message) {
  if (!value) throw std::runtime_error(message);
}
template <class F> void rejects(F fn) {
  try { fn(); } catch (const std::out_of_range &) { return; }
  throw std::runtime_error("out-of-capacity input was accepted");
}
} // namespace

int main() {
  try {
    // The saved steps=2 request: 32732 prompt + 33 output + 3 EAGLE
    // reserved tokens = 32768. Reproduce the host collection retaining the
    // next in-flight verify window, then restoring that length in QSA.
    // Also cover steps 1/3 and either side of a page/compression boundary.
    for (const std::int64_t capacity : {32767, 32768, 32769}) {
      for (const std::int64_t steps : {1, 2, 3}) {
        const auto width = steps + 1;
        const auto prompt = capacity - 33 - width;
        const auto previous = prompt + 33 - width;
        const auto committed = previous + width;
        const auto keep = committed + width; // one step still in flight
        qvac_grid::PagedAttentionKvPool pool(
            2, capacity, 64, (capacity + 63) / 64, 1,
            at::Device(at::kCPU), at::kFloat);
        const auto layer = pool.register_layer(qvac_grid::AttentionKvKind::Qsa,
                                               4, 1);
        qvac_grid::PagedSequenceAllocator allocator(pool);
        const auto allocation = allocator.allocate_sequence(1);
        require(allocation.has_value(), "sequence allocation failed");
        require(allocator.reserve(*allocation, keep, false).has_value(),
                "valid verify reservation failed");
        allocator.truncate(*allocation, keep);
        require(allocator.sequence_length(1) == capacity, "retained length differs");
        qvac_grid::validate_qsa_restored_prefix(1, 2, keep, capacity);
        qvac_grid::validate_qsa_restored_prefix(1, 2, committed, capacity);
        // Compressed rows: ceil((size + page_size) / compress_ratio).
        const auto physical = ((capacity + 63) / 64 + 1) * 64;
        require(pool.qsa_compressed_key_cache(layer).size(0) ==
                    (physical + 3) / 4,
                "compressed KV capacity differs from upstream");
        rejects([&] { qvac_grid::validate_qsa_restored_prefix(
                          1, 2, capacity + 1, capacity); });
        rejects([&] { (void)allocator.reserve(*allocation, capacity + 1); });
        rejects([&] { qvac_grid::validate_qsa_restored_prefix(
                          1, 2, -1, capacity); });
        rejects([&] { qvac_grid::validate_qsa_restored_prefix(
                          2, 2, 0, capacity); });
        rejects([&] { qvac_grid::validate_qsa_restored_prefix(
                          -1, 2, 0, capacity); });
        qvac_grid::validate_qsa_restored_prefix(1, 2, 0, capacity);

        // Headroom covers two windows, rounded to a full page. A valid final
        // request can therefore need mappings beyond public context.
        const auto internal = qvac_grid::req_to_token_capacity(
            capacity, 64, width, width);
        require(internal == capacity + 2 * width + 63,
                "EAGLE paged headroom differs from upstream");
        qvac_grid::RequestToTokenPool rows(1, internal, at::Device(at::kCPU));
        const auto row = rows.allocate_rows(1);
        require(row.has_value(), "request row allocation failed");
        for (auto base = capacity - width - 8; base < capacity; ++base) {
          const auto reserved = (base + 2 * width + 63) / 64 * 64;
          rows.write(row->front(), 0, std::vector<std::int32_t>(reserved, 1));
          qvac_grid::validate_qsa_restored_prefix(1, 2, base + 2 * width,
                                                 internal);
        }
      }
    }
    require(qvac_grid::req_to_token_capacity(100, 1, 0, 0) == 104,
            "ordinary allocation headroom differs");
    require(qvac_grid::req_to_token_capacity(100, 1, 4, 4) == 108,
            "page-one EAGLE headroom differs");
    require(qvac_grid::req_to_token_capacity(100, 1, 4, 5, true) == 110,
            "UNO double-buffer headroom differs");
    // The compact-kv token table takes the request-to-token capacity as its
    // row width: a 131072-token context needs 131076 rows plain and 131141
    // with NEXTN width 3 (a fixed 131072 stride would reject it).
    for (const std::int64_t width : {0, 3}) {
      const auto capacity = qvac_grid::req_to_token_capacity(131072, 64, width, width);
      qvac_grid::PagedAttentionKvPool pool(2, capacity, 64, (capacity + 63) / 64, 1,
                                           at::Device(at::kCPU), at::kFloat);
      (void)pool.register_layer(qvac_grid::AttentionKvKind::Qsa, 4, 1);
      const auto& table = pool.qsa_compact_token_table();
      require(table.size(1) == capacity && table.stride(0) == capacity,
              "QSA compact token table width differs from the request-to-token capacity");
      qvac_grid::PagedSequenceAllocator allocator(pool);
      const auto allocation = allocator.allocate_sequence(1);
      require(allocation.has_value() && allocator.reserve(*allocation, capacity, false).has_value(),
              "full-capacity QSA reservation failed");
      require(table.select(0, allocation->state_slot).equal(pool.state_to_token().select(0, allocation->state_slot)),
              "QSA compact token row differs from the request row");
    }
    std::cout << "QSA EAGLE boundary restore and compressed capacity: 11 cases passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
