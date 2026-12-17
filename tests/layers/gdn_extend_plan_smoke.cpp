#include "qvac_grid/layers/attention/gdn_attention_metadata.h"

#include <stdexcept>

namespace {
void check(bool value) {
  if (!value) throw std::runtime_error("GDN extend plan contract failed");
}
template <typename F> void rejects(F&& f) {
  bool rejected = false;
  try { f(); } catch (const std::logic_error&) { rejected = true; }
  check(rejected);
}
}

int main() {
  using qvac_grid::GatedDeltaExtendPlan;
  auto slots = at::tensor({3, 1}, at::kInt);
  GatedDeltaExtendPlan plan;
  const auto& first = plan.prepare({65, 3}, {0, 7}, slots);
  check(at::equal(first.query_start_loc, at::tensor({0, 65, 68}, at::kInt)));
  check(at::equal(first.has_initial_state, at::tensor({0, 1}, at::kInt).to(at::kBool)));
  check(at::equal(first.chunk_indices_64,
      at::tensor({0, 0, 0, 1, 1, 0}, at::kInt).view({3, 2})));
  check(at::equal(first.chunk_offsets_64, at::tensor({0, 2, 3}, at::kLong)));
  check(first.num_tokens == 68 && first.max_extend_len == 65);
  const auto& next_layer = plan.prepare({65, 3}, {0, 7}, slots);
  check(&next_layer == &first);
  check(next_layer.query_start_loc.is_same(first.query_start_loc));
  check(next_layer.chunk_indices_64.is_same(first.chunk_indices_64));
  // Prefix lengths are only initial-state flags in this metadata.
  check(&plan.prepare({65, 3}, {0, 8}, slots) == &first);
  // A layer may attach tracking to its copy without mutating the shared plan.
  auto layer = first;
  qvac_grid::GatedDeltaExtendTrack track;
  track.conv_dst = at::tensor({5}, at::kLong);
  layer.set_extend_tracking(track);
  check(layer.track_conv_dst.defined() && !first.track_conv_dst.defined());
  rejects([&] { (void)plan.prepare({3, 65}, {0, 7}, slots); });
  rejects([&] { (void)plan.prepare({65, 3}, {1, 7}, slots); });
  rejects([&] { (void)plan.prepare({65, 3}, {0, 7}, slots.clone()); });
  rejects([&] { (void)plan.prepare({65, 3}, {0, 7}, slots, false); });
  // The next forward owns new metadata, even for the same shape/slot layout.
  GatedDeltaExtendPlan next_forward;
  const auto& fresh = next_forward.prepare({65, 3}, {0, 7}, slots);
  check(!fresh.query_start_loc.is_same(first.query_start_loc));
  GatedDeltaExtendPlan checkpoints;
  const auto& fi = checkpoints.prepare({65, 3}, {0, 7}, slots, false);
  check(!fi.chunk_indices_64.defined() && !fi.chunk_offsets_64.defined());
  check(at::equal(fi.has_initial_state, first.has_initial_state));
  GatedDeltaExtendPlan invalid;
  rejects([&] { (void)invalid.prepare({65}, {}, slots); });
  rejects([&] { (void)invalid.prepare({65, 0}, {0, 7}, slots); });
}
