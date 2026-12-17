#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/layers/attention/attention_graph_utils.h"
#include <c10/core/InferenceMode.h>
#include <stdexcept>

namespace {
void check(bool value) {
  if (!value) throw std::runtime_error("forward input snapshot contract failed");
}
qvac_grid::ScheduleBatch batch() {
  qvac_grid::ScheduleBatch b;
  b.forward_mode = qvac_grid::ForwardMode::DECODE;
  b.input_ids = {31, 32};
  b.req_pool_indices = {1, 2};
  b.seq_lens = {3, 4};
  b.out_cache_loc = {1, 2};
  return b;
}
}

int main() {
  auto source = batch();
  auto forward = qvac_grid::ForwardBatch::init_new(source, at::Device(at::kCPU));
  check(forward.global_num_token_non_padded_cpu == 2);
  check(!forward.global_num_token_non_padded.defined());
  const auto locations = forward.out_cache_loc, positions = forward.positions;
  try {
    qvac_grid::AttentionRealRowsScope scope(forward, 1);
    check(forward.out_cache_loc.numel() == 1 && forward.positions.numel() == 1);
    check(forward.global_num_token_non_padded_cpu == 2);
    throw 7;
  } catch (int) {}
  check(forward.out_cache_loc.is_same(locations) && forward.positions.is_same(positions));
  {
    qvac_grid::AttentionRealRowsScope scope(forward, 0);
    check(forward.out_cache_loc.numel() == 0 && forward.positions.numel() == 0);
  }
  check(forward.out_cache_loc.is_same(locations) && forward.positions.is_same(positions));
  const auto idle = qvac_grid::ForwardBatch::init_new({}, at::Device(at::kCPU));
  check(idle.global_num_token_non_padded_cpu == 0);
  auto host = forward.host_input_ids();
  source.input_ids[0] = 99;
  check(host.defined() && host[0].item<std::int64_t>() == 31);
  check(host.data_ptr() != forward.input_ids.data_ptr());
  auto original = forward.input_ids;
  forward.input_ids = original.clone();
  check(!forward.host_input_ids().defined());
  forward.input_ids = original;
  check(forward.host_input_ids().is_same(host));
  forward.input_ids.add_(1);
  check(!forward.host_input_ids().defined());
  check(host[0].item<std::int64_t>() == 31);
  // Inference tensors have no version counter; decline a host mirror rather
  // than trusting a snapshot that cannot detect in-place device changes.
  c10::InferenceMode inference;
  auto inferred = qvac_grid::ForwardBatch::init_new(batch(), at::Device(at::kCPU));
  check(!inferred.host_input_ids().defined());
}
