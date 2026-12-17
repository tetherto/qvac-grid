#include "qvac_grid/layers/packed_ngram_plan.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qvac_grid {

void PackedNgramPlan::prepare(
    const at::Tensor& tokens, const at::Tensor& state_indices,
    const std::vector<std::int32_t>& starts,
    const std::vector<std::int32_t>& lengths,
    const std::vector<std::vector<std::int64_t>>& initial_history,
    const at::Tensor& host_input) {
  if (tokens_.defined()) {
    if (!tokens_.is_same(tokens) || !state_indices_.is_same(state_indices) ||
        starts_ != starts || lengths_ != lengths ||
        initial_history_ != initial_history)
      throw std::logic_error("n-gram plan reused with different forward inputs");
    return;
  }
  const auto batch = static_cast<std::int64_t>(lengths.size());
  if (!tokens.defined() || tokens.dim() != 1 || tokens.numel() <= 0 ||
      (tokens.scalar_type() != at::kInt && tokens.scalar_type() != at::kLong) ||
      starts.size() != lengths.size() || batch <= 0 ||
      initial_history.size() != lengths.size() ||
      initial_history.front().empty() || !state_indices.defined() ||
      state_indices.sizes() != at::IntArrayRef({batch}) ||
      state_indices.device() != tokens.device() ||
      (state_indices.scalar_type() != at::kInt &&
       state_indices.scalar_type() != at::kLong))
    throw std::logic_error("invalid packed n-gram inputs");
  std::int64_t count = 0;
  const auto width = static_cast<std::int64_t>(initial_history.front().size());
  for (std::int64_t i = 0; i < batch; ++i) {
    if (starts[i] != count || lengths[i] <= 0 ||
        initial_history[i].size() != static_cast<std::size_t>(width) ||
        count > std::numeric_limits<std::int32_t>::max() - lengths[i])
      throw std::logic_error("n-gram rows must be dense with equal history widths");
    count += lengths[i];
  }
  if (count != tokens.numel())
    throw std::logic_error("n-gram rows do not cover the token span");
  if (host_input.defined() &&
      (!host_input.device().is_cpu() || host_input.scalar_type() != at::kLong ||
       host_input.sizes() != tokens.sizes() || !host_input.is_contiguous()))
    throw std::logic_error("invalid n-gram host input snapshot");

  const auto cpu = at::TensorOptions().dtype(at::kLong).pinned_memory(tokens.is_cuda());
  metadata_host_ = at::empty({2 * count + 2 * batch}, cpu);
  history_host_ = at::empty({batch, width}, cpu);
  auto* metadata = metadata_host_.data_ptr<std::int64_t>();
  auto* history = history_host_.data_ptr<std::int64_t>();
  for (std::int64_t i = 0; i < batch; ++i) {
    metadata[2 * count + i] = starts[i];
    metadata[2 * count + batch + i] = lengths[i];
    for (std::int64_t j = 0; j < lengths[i]; ++j) {
      metadata[starts[i] + j] = i;
      metadata[count + starts[i] + j] = j;
    }
    std::copy(initial_history[i].begin(), initial_history[i].end(), history + i * width);
  }
  const auto device_metadata = metadata_host_.to(tokens.device(), at::kLong, true);
  sequence_ids = device_metadata.narrow(0, 0, count);
  token_offsets = device_metadata.narrow(0, count, count);
  starts_gpu = device_metadata.narrow(0, 2 * count, batch);
  lengths_gpu = device_metadata.narrow(0, 2 * count + batch, batch);
  state_long = state_indices.to(at::kLong);
  const auto device_history = history_host_.to(tokens.device(), at::kLong, true);
  const auto device_tokens = tokens.to(at::kLong);
  // Build device contexts once, then each embedding hashes them with its own
  // multipliers/vocabulary. Never round-trip layer hash IDs.
  std::vector<at::Tensor> windows;
  windows.reserve(batch);
  for (std::int64_t i = 0; i < batch; ++i) {
    auto sequence = at::cat({device_history.select(0, i),
                            device_tokens.narrow(0, starts[i], lengths[i])});
    windows.push_back(sequence.unfold(0, width + 1, 1));
  }
  contexts = at::cat(windows).contiguous();
  // Existing adapters maintain CPU recurrent histories. Reuse the forward's
  // owned upload source when available; device-generated inputs still need
  // a readback until that state ownership migrates to the device.
  host_tokens = host_input.defined() ? host_input :
      tokens.to(at::TensorOptions().device(at::kCPU).dtype(at::kLong)).contiguous();
  tokens_ = tokens;
  state_indices_ = state_indices;
  starts_ = starts;
  lengths_ = lengths;
  initial_history_ = initial_history;
}

}  // namespace qvac_grid
