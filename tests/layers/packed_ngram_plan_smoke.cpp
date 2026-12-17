#include "qvac_grid/layers/packed_ngram_plan.h"

#include <stdexcept>

namespace {
void check(bool value) {
  if (!value) throw std::runtime_error("packed n-gram plan contract failed");
}
template <typename F> void rejects(F&& f) {
  bool rejected = false;
  try { f(); } catch (const std::logic_error&) { rejected = true; }
  check(rejected);
}
}

int main() {
  using qvac_grid::PackedNgramPlan;
  // Unequal partitions, a singleton, and EOS inside a row. Windows must not
  // cross request boundaries or strip EOS before the hash sees them.
  auto tokens = at::tensor({7, 0, 9, 4}, at::kInt);
  auto slots = at::tensor({3, 1}, at::kInt);
  PackedNgramPlan plan;
  plan.prepare(tokens, slots, {0, 3}, {3, 1}, {{1, 2}, {5, 6}});
  auto expected = at::tensor({1, 2, 7, 2, 7, 0, 7, 0, 9, 5, 6, 4}, at::kLong).view({4, 3});
  check(at::equal(plan.contexts, expected) && plan.contexts.is_contiguous());
  check(at::equal(plan.host_tokens, tokens.to(at::kLong)));
  check(at::equal(plan.sequence_ids, at::tensor({0, 0, 0, 1}, at::kLong)));
  check(at::equal(plan.token_offsets, at::tensor({0, 1, 2, 0}, at::kLong)));
  check(at::equal(plan.starts_gpu, at::tensor({0, 3}, at::kLong)));
  check(at::equal(plan.lengths_gpu, at::tensor({3, 1}, at::kLong)));
  auto contexts = plan.contexts;
  auto metadata = plan.sequence_ids;
  plan.prepare(tokens, slots, {0, 3}, {3, 1}, {{1, 2}, {5, 6}});
  check(plan.contexts.is_same(contexts) && plan.sequence_ids.is_same(metadata));
  rejects([&] { plan.prepare(tokens, slots, {0, 3}, {3, 1}, {{8, 2}, {5, 6}}); });
  rejects([&] { plan.prepare(tokens.clone(), slots, {0, 3}, {3, 1}, {{1, 2}, {5, 6}}); });
  PackedNgramPlan invalid;
  rejects([&] { invalid.prepare(tokens, slots, {0, 2}, {3, 1}, {{1, 2}, {5, 6}}); });
  rejects([&] { invalid.prepare(tokens, slots, {0, 3}, {3, 1}, {{1}, {5, 6}}); });
  PackedNgramPlan next;
  next.prepare(tokens, slots, {0, 3}, {3, 1}, {{8, 2}, {5, 6}});
  check(!next.contexts.is_same(contexts) && next.contexts[0][0].item<std::int64_t>() == 8);
  // The abstraction derives the window width from history, rather than a
  // particular model's n-gram size.
  PackedNgramPlan wide;
  wide.prepare(tokens, slots, {0, 3}, {3, 1}, {{1, 2, 3}, {4, 5, 6}});
  check(wide.contexts.size(1) == 4);
  check(at::equal(wide.contexts[2], at::tensor({3, 7, 0, 9}, at::kLong)));
  // ForwardBatch can retain its original upload source. The planner must
  // retain that owning view rather than read the device inputs back again.
  PackedNgramPlan mirrored;
  auto host = tokens.to(at::kLong).clone();
  mirrored.prepare(tokens, slots, {0, 3}, {3, 1}, {{1, 2}, {5, 6}}, host);
  check(mirrored.host_tokens.is_same(host));
  check(at::equal(mirrored.contexts, expected));
  host = at::Tensor{};
  check(at::equal(mirrored.host_tokens, tokens.to(at::kLong)));
  PackedNgramPlan invalid_host;
  rejects([&] { invalid_host.prepare(tokens, slots, {0, 3}, {3, 1},
      {{1, 2}, {5, 6}}, tokens); });
}
