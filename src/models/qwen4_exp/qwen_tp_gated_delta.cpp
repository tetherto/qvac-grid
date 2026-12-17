#include "qvac_grid/models/qwen4_exp/qwen_tp_gated_delta.h"

#include "qvac_grid/distributed/parallel_state.h"

#include <stdexcept>
#include <utility>

namespace qvac_grid {

QwenTensorParallelGatedDelta::QwenTensorParallelGatedDelta(
    TorchCheckpoint &checkpoint, GatedDeltaConfig config, std::string prefix,
    std::string common_ops_path, std::vector<int> devices,
    std::int64_t state_slots, std::shared_ptr<NcclGroup> group,
    bool capture_collective_reference,
    std::vector<std::shared_ptr<MambaStatePool>> state_pools,
    bool defer_memory_pools, LinearAttnBackendOptions linear_attention, QwenWeightRegistries *weights)
    : devices_(std::move(devices)),
      group_(group ? std::move(group) : get_tp_group()),
      hidden_size_(config.hidden_size),
      capture_collective_reference_(capture_collective_reference) {
  if (!state_pools.empty() && state_pools.size() != devices_.size()) {
    throw std::invalid_argument(
        "one Mamba state pool is required per local rank");
  }
  ranks_.reserve(devices_.size());
  for (std::size_t local_rank = 0; local_rank < devices_.size(); ++local_rank) {
    const std::int64_t global_rank =
        group_->process_rank_mode() ? group_->rank() : local_rank;
    ranks_.push_back(std::make_unique<QwenGatedDeltaDecode>(
        checkpoint, config, prefix, common_ops_path,
        at::Device(at::kCUDA, devices_[local_rank]), global_rank,
        group_->world_size(), state_slots,
        state_pools.empty() ? nullptr : state_pools[local_rank],
        defer_memory_pools, linear_attention,
        qwen_weight_registry(weights, devices_[local_rank])));
  }
}

void QwenTensorParallelGatedDelta::bind_state_pools(
    std::span<const std::shared_ptr<MambaStatePool>> state_pools) {
  if (state_pools.size() != ranks_.size())
    throw std::invalid_argument("one Mamba state pool is required per local rank");
  for (std::size_t rank = 0; rank < ranks_.size(); ++rank)
    ranks_[rank]->bind_state_pool(state_pools[rank]);
}

void QwenTensorParallelGatedDelta::reset_state() {
  for (auto &rank : ranks_)
    rank->reset_state();
  pre_collective_reference_ = at::Tensor();
}

void QwenTensorParallelGatedDelta::prepare_sequence(bool has_prefix,
                                                    std::int64_t state_slot) {
  for (auto &rank : ranks_)
    rank->prepare_sequence(has_prefix, state_slot);
  pre_collective_reference_ = at::Tensor();
}

at::Tensor
QwenTensorParallelGatedDelta::forward_decode(const at::Tensor &hidden_states,
                                             const at::Tensor &state_indices) {
  if (hidden_states.dim() != 2 || hidden_states.size(1) != hidden_size_ ||
      hidden_states.scalar_type() != at::kBFloat16 ||
      hidden_states.device() != at::Device(at::kCUDA, devices_.front()) ||
      state_indices.dim() != 1 ||
      state_indices.size(0) != hidden_states.size(0) ||
      state_indices.scalar_type() != at::kInt ||
      state_indices.device() != hidden_states.device()) {
    throw std::invalid_argument(
        "TP gated-delta input must be BF16 [batch,hidden_size] on rank 0");
  }
  std::vector<at::Tensor> rank_hidden;
  std::vector<at::Tensor> rank_states;
  rank_hidden.reserve(ranks_.size());
  rank_states.reserve(ranks_.size());
  for (std::size_t rank = 0; rank < ranks_.size(); ++rank) {
    const at::Device device(at::kCUDA, devices_[rank]);
    rank_hidden.push_back(hidden_states.to(device));
    rank_states.push_back(state_indices.to(device));
  }
  return forward_decode_ranks(rank_hidden, rank_states).front();
}

std::vector<at::Tensor> QwenTensorParallelGatedDelta::forward_decode_ranks(
    const std::vector<at::Tensor> &hidden_states,
    const std::vector<at::Tensor> &state_indices) {
  if (hidden_states.size() != ranks_.size() ||
      state_indices.size() != ranks_.size()) {
    throw std::invalid_argument("one gated-delta input is required per rank");
  }
  std::vector<at::Tensor> partials;
  partials.reserve(ranks_.size());
  for (std::size_t rank = 0; rank < ranks_.size(); ++rank) {
    const at::Tensor &hidden = hidden_states[rank];
    const at::Tensor &states = state_indices[rank];
    const at::Device device(at::kCUDA, devices_[rank]);
    if (hidden.dim() != 2 || hidden.size(1) != hidden_size_ ||
        hidden.scalar_type() != at::kBFloat16 || hidden.device() != device ||
        states.dim() != 1 || states.size(0) != hidden.size(0) ||
        states.scalar_type() != at::kInt || states.device() != device) {
      throw std::invalid_argument("invalid rank-resident gated-delta input");
    }
    partials.push_back(ranks_[rank]->forward_decode(hidden, states, true));
  }
  if (capture_collective_reference_) {
    pre_collective_reference_ = partials.front().clone();
    for (std::size_t rank = 1; rank < partials.size(); ++rank) {
      pre_collective_reference_.add_(
          partials[rank].to(hidden_states.front().device()));
    }
  }
  group_->all_reduce_sum(partials);
  return partials;
}

at::Tensor
QwenTensorParallelGatedDelta::forward_prefill(const at::Tensor &hidden_states,
                                              const at::Tensor &state_indices,
                                              std::int64_t state_slot) {
  if ((devices_.size() > 1 && group_->world_size() != 2) || hidden_states.dim() != 2 ||
      hidden_states.size(0) <= 0 || hidden_states.size(1) != hidden_size_ ||
      hidden_states.scalar_type() != at::kBFloat16 ||
      hidden_states.device() != at::Device(at::kCUDA, devices_.front()) ||
      state_indices.dim() != 1 || state_indices.size(0) != 1 ||
      state_indices.scalar_type() != at::kInt ||
      state_indices.device() != hidden_states.device()) {
    throw std::invalid_argument(
        "TP gated-delta prefill requires one BF16 sequence on two GPUs");
  }
  std::vector<at::Tensor> partials;
  partials.reserve(ranks_.size());
  for (std::size_t rank = 0; rank < ranks_.size(); ++rank) {
    const at::Device device(at::kCUDA, devices_[rank]);
    partials.push_back(ranks_[rank]->forward_prefill(
        hidden_states.to(device), state_indices.to(device), state_slot));
  }
  group_->all_reduce_sum(partials);
  return partials.front();
}

std::vector<at::Tensor> QwenTensorParallelGatedDelta::forward_prefill_ranks(
    const std::vector<at::Tensor> &hidden_states,
    const std::vector<at::Tensor> &state_indices, std::int64_t state_slot,
    const std::vector<GatedDeltaExtendTrack> *tracks) {
  if ((devices_.size() > 1 && group_->world_size() != 2) || hidden_states.size() != ranks_.size() ||
      state_indices.size() != ranks_.size() ||
      (tracks != nullptr && tracks->size() != ranks_.size())) {
    throw std::invalid_argument(
        "one gated-delta prefill input is required per rank");
  }
  std::vector<at::Tensor> partials;
  partials.reserve(ranks_.size());
  for (std::size_t rank = 0; rank < ranks_.size(); ++rank) {
    const at::Device device(at::kCUDA, devices_[rank]);
    const at::Tensor &hidden = hidden_states[rank];
    const at::Tensor &states = state_indices[rank];
    if (hidden.dim() != 2 || hidden.size(0) <= 0 || hidden.size(1) != hidden_size_ ||
        hidden.scalar_type() != at::kBFloat16 || hidden.device() != device ||
        states.dim() != 1 || states.size(0) != 1 ||
        states.scalar_type() != at::kInt || states.device() != device) {
      throw std::invalid_argument(
          "invalid rank-resident gated-delta prefill input");
    }
    partials.push_back(ranks_[rank]->forward_prefill(
        hidden, states, state_slot, tracks ? &(*tracks)[rank] : nullptr));
  }
  group_->all_reduce_sum(partials);
  return partials;
}

void QwenTensorParallelGatedDelta::prepare_graph_prefill(
    std::int64_t tokens, std::int64_t max_requests) {
  for (auto &rank : ranks_)
    rank->prepare_graph_prefill(tokens, max_requests);
}

std::vector<at::Tensor>
QwenTensorParallelGatedDelta::forward_prefill_graph_ranks(
    const std::vector<at::Tensor> &hidden_states,
    const std::vector<at::Tensor> &state_indices) {
  if ((devices_.size() > 1 && group_->world_size() != 2) || hidden_states.size() != ranks_.size() ||
      state_indices.size() != ranks_.size()) {
    throw std::invalid_argument(
        "one gated-delta graph-prefill input is required per rank");
  }
  std::vector<at::Tensor> partials;
  partials.reserve(ranks_.size());
  for (std::size_t rank = 0; rank < ranks_.size(); ++rank) {
    partials.push_back(
        ranks_[rank]->forward_prefill_graph(hidden_states[rank],
                                            state_indices[rank]));
  }
  group_->all_reduce_sum(partials);
  return partials;
}

std::vector<at::Tensor>
QwenTensorParallelGatedDelta::forward_prefill_packed_ranks(
    const std::vector<at::Tensor> &hidden_states,
    const std::vector<at::Tensor> &state_indices,
    const std::vector<std::int32_t> &start_locs,
    const std::vector<std::int32_t> &sequence_lens,
    const std::vector<std::int64_t> &state_slots,
    const std::vector<GatedDeltaExtendTrack> *tracks) {
  const std::size_t batch = sequence_lens.size();
  if ((devices_.size() > 1 && group_->world_size() != 2) || hidden_states.size() != ranks_.size() ||
      state_indices.size() != ranks_.size() || batch == 0 ||
      start_locs.size() != batch || state_slots.size() != batch ||
      (tracks != nullptr && tracks->size() != ranks_.size())) {
    throw std::invalid_argument("invalid packed gated-delta prefill metadata");
  }
  std::vector<at::Tensor> partials;
  partials.reserve(ranks_.size());
  for (std::size_t rank = 0; rank < ranks_.size(); ++rank) {
    const at::Device device(at::kCUDA, devices_[rank]);
    const at::Tensor &hidden = hidden_states[rank];
    const at::Tensor &states = state_indices[rank];
    if (hidden.dim() != 2 || hidden.size(1) != hidden_size_ ||
        hidden.scalar_type() != at::kBFloat16 || hidden.device() != device ||
        states.dim() != 1 ||
        states.size(0) != static_cast<std::int64_t>(batch) ||
        states.scalar_type() != at::kInt || states.device() != device) {
      throw std::invalid_argument(
          "invalid rank-resident packed gated-delta prefill input");
    }
    partials.push_back(ranks_[rank]->forward_prefill_packed(
        hidden, states, start_locs, sequence_lens, state_slots,
        tracks ? &(*tracks)[rank] : nullptr));
  }
  group_->all_reduce_sum(partials);
  return partials;
}

ChunkStateLayout QwenTensorParallelGatedDelta::chunk_state_layout() const {
  return ranks_.front()->chunk_state_layout();
}

const at::Tensor &
QwenTensorParallelGatedDelta::pre_collective_reference() const {
  return pre_collective_reference_;
}

std::vector<at::Tensor> QwenTensorParallelGatedDelta::forward_breakable_prefill(
    const std::vector<at::Tensor> &hidden,
    const std::vector<at::Tensor> &positions, const QwenPrefillBatch &batch) {
  if (hidden.size() != ranks_.size() || positions.size() != ranks_.size())
    throw std::invalid_argument("breakable prefill requires one input per rank");
  std::vector<at::Tensor> outputs;
  for (std::size_t rank = 0; rank < ranks_.size(); ++rank)
    outputs.push_back(ranks_[rank]->forward_breakable_prefill(hidden[rank], batch, rank));
  group_->all_reduce_sum(outputs);
  return outputs;
}

} // namespace qvac_grid
