#pragma once

// What a model worker returns to the scheduler loop: LogitsProcessorOutput
// and the result of ModelRunner.forward, and the handle of a launched
// overlapped decode step.

#include <ATen/ATen.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "qvac_grid/sampling/sampler.h"
#include "qvac_grid/layers/logits_processor.h"

namespace qvac_grid {

struct ModelRunnerOutput {
  LogitsProcessorOutput logits_output;
  bool can_run_graph = false;
  bool state_updated = false;
  bool split_prefill_complete = true;
  std::uint64_t forward_pass_id = 0;
  std::uint64_t prefill_forward_calls = 0;
  std::uint64_t prefill_rows = 0;
  std::uint64_t prefill_input_tokens = 0;
  std::uint64_t prefill_rows_in_packed_calls = 0;
  std::uint64_t max_prefill_batch_size = 0;
};

// A launched overlapped decode step: the rows' state slots and positions, its
// double-buffer index, the recurrent track slot each row's state goes to
// after the step (-1 for none), its float32 next-token logits until it is
// sampled, and the shared Sampler's pending result once it is.
// FutureMap's ordinary-token relay. Device rows may be consumed immediately;
// host rows are borrowed pinned views and must only be read after collection.
struct DecodeInput {
  at::Tensor token_ids;
  std::vector<at::Tensor> host_token_ids;
  void validate(std::size_t rows, const at::Device &device) const {
    if (!token_ids.defined() || token_ids.dim() != 1 ||
        token_ids.numel() != static_cast<std::int64_t>(rows) ||
        token_ids.scalar_type() != at::kLong || token_ids.device() != device ||
        host_token_ids.size() != rows)
      throw std::invalid_argument("invalid device decode input rows");
    for (const auto &host : host_token_ids)
      if (!host.defined() || !host.device().is_cpu() ||
          host.scalar_type() != at::kLong || host.numel() != 1)
        throw std::invalid_argument("invalid pinned decode input host view");
  }
};

struct DecodeStep {
  std::vector<std::int64_t> state_slots;
  std::vector<std::int64_t> positions;
  std::size_t buffer = 0;
  std::vector<std::int64_t> track_slots;
  at::Tensor logits;
  std::shared_ptr<Sampler::Pending> sample;
  std::optional<DecodeInput> input;
  // The step replayed a decode graph (DP: chosen by the global vote).
  bool can_run_graph = false;
};

} // namespace qvac_grid
