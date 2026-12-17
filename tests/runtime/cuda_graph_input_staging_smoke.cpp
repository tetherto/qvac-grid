// cuda_graph_buffer_registry fill_from: live rows into the head, the padded
// tail reset to the slot's pad value, nothing reset for an unpadded replay.
// The result must equal a whole-buffer reset followed by the head copy.
#include "qvac_grid/model_executor/cuda_graph_input_staging.h"
#include "qvac_grid/utils/host_tensor.h"

#include <ATen/ATen.h>

#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void check(bool value, const char *message) {
  if (!value) throw std::runtime_error(message);
}
at::Tensor whole_reset(const at::Tensor &stale, const at::Tensor &source,
                       std::int64_t pad, std::int64_t dim) {
  auto expected = stale.clone().fill_(pad);
  expected.narrow(dim, 0, source.size(dim)).copy_(source);
  return expected;
}
} // namespace

int main() {
  try {
    const auto opts = at::TensorOptions().dtype(at::kLong);
    // A larger previous replay left live rows in what is now padding.
    auto buffer = at::arange(8, opts) + 100;
    const auto rows = at::arange(3, opts);
    auto expected = whole_reset(buffer, rows, 1, 0);
    qvac_grid::stage_graph_rows(buffer, rows, 1);
    check(at::equal(buffer, expected), "padded tail was not reset to the pad value");

    // Unpadded: the copy alone, the stale contents fully overwritten.
    const auto full = at::arange(8, opts) + 7;
    qvac_grid::stage_graph_rows(buffer, full, 1);
    check(at::equal(buffer, full), "unpadded replay changed the staged rows");

    // A non-leading axis (M-RoPE positions [3, rows]).
    auto positions = at::full({3, 6}, 9, opts);
    const auto live = at::arange(6, opts).view({3, 2});
    expected = whole_reset(positions, live, 0, 1);
    qvac_grid::stage_graph_rows(positions, live, 0, 1);
    check(at::equal(positions, expected), "axis-1 staging differs from a whole reset");

    // Empty live rows leave the whole buffer padded.
    auto empty_target = at::full({4}, 5, opts);
    qvac_grid::stage_graph_rows(empty_target, at::empty({0}, opts), -1);
    check(at::equal(empty_target, at::full({4}, -1, opts)), "empty staging did not pad");

    bool rejected = false;
    try { qvac_grid::stage_graph_rows(empty_target, at::arange(5, opts)); }
    catch (const std::invalid_argument &) { rejected = true; }
    check(rejected, "rows beyond the captured capacity were accepted");

    // Grouped replay includes conversion and strided views. Reuse the same
    // buffers at full, partial and empty batch sizes so stale rows are visible.
    auto ids = at::full({4}, -99, opts);
    auto lengths = at::full({4}, -99, opts.dtype(at::kInt));
    auto table = at::full({4, 6}, -99, opts.dtype(at::kInt));
    const auto ids_address = ids.data_ptr();
    for (const auto count : {4, 1, 3, 0, 4}) {
      const auto source = at::arange(count, opts) + 17;
      const auto live_table = at::arange(count * 3, opts.dtype(at::kInt)).view({count, 3});
      qvac_grid::GraphInputCopyBatch copies;
      copies.add_rows(ids, source, -1);
      copies.add_rows(lengths, source, 1);
      copies.add_rows(table.slice(1, 0, 6, 2), live_table, -7);
      copies.copy();
      auto expected_ids = at::full({4}, -1, opts);
      expected_ids.narrow(0, 0, count).copy_(source);
      check(at::equal(ids, expected_ids), "grouped IDs or padding differ");
      check(ids.data_ptr() == ids_address, "grouped copy replaced a captured buffer");
      auto expected_lengths = at::full({4}, 1, opts.dtype(at::kInt));
      expected_lengths.narrow(0, 0, count).copy_(source);
      check(at::equal(lengths, expected_lengths), "grouped dtype conversion differs");
      auto expected_table = at::full({4, 3}, -7, opts.dtype(at::kInt));
      expected_table.narrow(0, 0, count).copy_(live_table);
      check(at::equal(table.slice(1, 0, 6, 2), expected_table), "grouped strided rows differ");
      check(table.slice(1, 1, 6, 2).eq(-99).all().item<bool>(), "grouped copy overwrote adjacent fields");
    }
    rejected = false;
    try {
      qvac_grid::GraphInputCopyBatch copies;
      copies.add_rows(table, at::zeros({2, 5}, table.options()));
    } catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "incompatible grouped row shapes were accepted");

    // Host values copied straight into an existing buffer.
    auto slots = at::zeros({4}, opts.dtype(at::kInt));
    qvac_grid::copy_host_values(slots, std::vector<std::int32_t>{3, -1, 4, -1}, at::kInt);
    check(at::equal(slots, at::tensor({3, -1, 4, -1}, opts.dtype(at::kInt))),
          "host values were not copied into the buffer");
  } catch (const std::exception &error) {
    std::cerr << "cuda_graph_input_staging_smoke failure: " << error.what() << '\n';
    return 1;
  }
  std::cout << "cuda_graph_input_staging=ok\n";
  return 0;
}
