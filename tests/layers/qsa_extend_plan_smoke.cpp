#include "qvac_grid/layers/attention/qsa_extend_plan.h"

#include <stdexcept>

namespace {
void check(bool v) { if (!v) throw std::runtime_error("QSA extend metadata mismatch"); }
template <typename F> void rejects(F&& f) {
  bool rejected = false;
  try { f(); } catch (const std::logic_error&) { rejected = true; }
  check(rejected);
}
void expect_values(const at::Tensor& actual, const std::vector<std::int64_t>& expected) {
  check(at::equal(actual.to(at::kLong), at::tensor(expected, at::kLong)));
}
void expect_aligned(const qvac_grid::QsaExtendPlan& p) {
  for (const auto& t : {p.lengths, p.slots_long, p.slots_int, p.cu_query,
                       p.total_lengths, p.cu_key, p.tail_rows, p.tail_slots,
                       p.tail_positions, p.group_counts, p.prefix_lengths,
                       p.source_indices, p.final_group_counts}) {
    check(t.is_contiguous());
    check(reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16 == 0);
  }
}
}

int main() {
  using qvac_grid::QsaExtendPlan;
  const at::Device cpu(at::kCPU);
  // Unequal rows; row zero completes a group containing a cached prefix.
  QsaExtendPlan p;
  p.prepare({0, 5}, {5, 2}, {3, 1}, {3, 4}, 4, 64, 32, true, cpu);
  expect_aligned(p);
  expect_values(p.lengths, {5, 2}); expect_values(p.slots_long, {3, 1}); expect_values(p.slots_int, {3, 1});
  expect_values(p.total_lengths, {8, 6}); expect_values(p.cu_query, {0, 5, 7}); expect_values(p.cu_key, {0, 8, 14});
  expect_values(p.group_counts, {2, 0}); expect_values(p.final_group_counts, {2, 1});
  expect_values(p.prefix_lengths, {3, 4});
  expect_values(p.tail_rows, {1, 2, 3, 4, 5, 6});
  expect_values(p.tail_slots, {3, 3, 3, 3, 1, 1});
  expect_values(p.tail_positions, {4, 5, 6, 7, 4, 5});
  expect_values(p.source_indices, {12, 13, 14, 32, 33, 34, 35, 36});
  auto source = p.source_indices;
  p.prepare({0, 5}, {5, 2}, {3, 1}, {3, 4}, 4, 64, 32, true, cpu);
  check(source.is_same(p.source_indices));
  p.validate_sequences({5, 2}, {3, 1}, {3, 4});
  rejects([&] { p.validate_sequences({5, 2}, {3, 1}, {2, 4}); });
  rejects([&] { p.prepare({0, 5}, {5, 2}, {3, 1}, {3, 4}, 2, 64, 32, true, cpu); });
  // A new owner has fresh storage. Retained views survive owner teardown.
  p = QsaExtendPlan{};
  expect_values(source, {12, 13, 14, 32, 33, 34, 35, 36});
  p.prepare({0}, {2}, {2}, {1}, 3, 16, 48, false, cpu);
  expect_aligned(p);
  expect_values(p.source_indices, {32, 48, 49});
  expect_values(p.tail_rows, {0, 1});
  QsaExtendPlan short_row;
  short_row.prepare({0}, {1}, {2}, {0}, 8, 32, 64, true, cpu);
  expect_aligned(short_row);
  // Odd request counts used to move cumulative lengths to an 8-byte offset;
  // int32 views also varied with request count. Values and upload sharing
  // must survive padding between all metadata fields.
  QsaExtendPlan odd;
  odd.prepare({0, 1, 3}, {1, 2, 3}, {0, 1, 2}, {0, 0, 0}, 4, 32, 12, true, cpu);
  expect_aligned(odd);
  expect_values(odd.cu_query, {0, 1, 3, 6});
  expect_values(odd.total_lengths, {1, 2, 3});
  check(odd.cu_query.storage().is_alias_of(odd.slots_long.storage()));
  expect_values(short_row.group_counts, {0}); expect_values(short_row.source_indices, {});
  QsaExtendPlan invalid;
  rejects([&] { invalid.prepare({1}, {1}, {0}, {0}, 4, 16, 8, true, cpu); });
  rejects([&] { invalid.prepare({0, 1}, {1, 1}, {2, 2}, {0, 0}, 4, 16, 8, true, cpu); });
  rejects([&] { invalid.prepare({0}, {8}, {0}, {8}, 4, 16, 8, true, cpu); });
}
