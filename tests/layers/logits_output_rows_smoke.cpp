#include "qvac_grid/layers/logits_processor.h"

#include <stdexcept>

namespace {
void check(bool value) {
  if (!value) throw std::runtime_error("logits output row assembly failed");
}
}

int main() {
  using qvac_grid::LogitsProcessorOutput;
  qvac_grid::ForwardBatch batch;
  batch.forward_mode = qvac_grid::ForwardMode::EXTEND;
  batch.is_extend_in_batch = true;
  batch.original_num_tokens = 5;
  check(!qvac_grid::LogitsMetadata::from_forward_batch(batch).padded_idle_prefill);
  batch.original_forward_mode = qvac_grid::ForwardMode::IDLE;
  batch.original_num_tokens = 0;
  check(qvac_grid::LogitsMetadata::from_forward_batch(batch).padded_idle_prefill);
  batch.forward_mode = qvac_grid::ForwardMode::TARGET_VERIFY;
  check(!qvac_grid::LogitsMetadata::from_forward_batch(batch).padded_idle_prefill);

  // Contiguous singleton rows must not allocate: cudaMalloc here is on the
  // first-token critical path, even when all model work has completed.
  auto source = at::arange(24, at::kFloat).view({6, 4});
  auto row = source.narrow(0, 5, 1);
  auto output = LogitsProcessorOutput::concatenate_rows({row});
  check(output.data_ptr() == row.data_ptr());
  source = row = at::Tensor{};
  check(at::equal(output, at::arange(20, 24, at::kFloat).view({1, 4})));

  auto matrix = at::arange(12, at::kLong).view({3, 4});
  auto strided = matrix.transpose(0, 1);
  auto dense = LogitsProcessorOutput::concatenate_rows({strided});
  check(dense.is_contiguous() && at::equal(dense, strided));
  check(dense.data_ptr() != strided.data_ptr());
  auto combined = LogitsProcessorOutput::concatenate_rows(
      {matrix.narrow(0, 0, 1), matrix.narrow(0, 1, 2)});
  check(combined.is_contiguous() && at::equal(combined, matrix));
  check(combined.data_ptr() != matrix.data_ptr());
  bool rejected = false;
  try { (void)LogitsProcessorOutput::concatenate_rows({}); }
  catch (const std::invalid_argument&) { rejected = true; }
  check(rejected);
}
