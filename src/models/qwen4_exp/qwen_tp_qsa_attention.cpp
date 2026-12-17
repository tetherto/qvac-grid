#include "qvac_grid/models/qwen4_exp/qwen_tp_qsa_attention.h"
#include "qvac_grid/models/qwen4_exp/qwen_positions.h"

#include "qvac_grid/distributed/parallel_state.h"

#include <stdexcept>
#include <utility>

namespace qvac_grid {

QwenTensorParallelQsaAttention::QwenTensorParallelQsaAttention(
    TorchCheckpoint &checkpoint, const QwenModelConfig &config, std::string prefix, std::string qsa_aot_module,
    std::vector<int> devices, std::int64_t state_slots,
    std::int64_t max_sequence_length, std::shared_ptr<NcclGroup> group,
    bool capture_collective_reference, std::string flash_attention_ops,
    std::vector<std::shared_ptr<PagedAttentionKvPool>> kv_pools,
    bool defer_memory_pools, std::int64_t layer_id,
    QwenWeightRegistries *weights, std::int64_t verify_width)
    : hidden_size_(config.hidden_size), devices_(std::move(devices)),
      group_(group ? std::move(group) : get_tp_group()),
      capture_collective_reference_(capture_collective_reference) {
  // The attention partition: the TP group, or its attention-TP subgroup under
  // attention DP. The package's TP size is validated by the model against the
  // TP group.
  if (config.num_attention_heads % group_->world_size() != 0)
    throw std::invalid_argument("Qwen4Exp attention heads must divide the attention-TP group");
  if (!kv_pools.empty() && kv_pools.size() != devices_.size()) {
    throw std::invalid_argument("one paged KV pool is required per local rank");
  }
  ranks_.reserve(devices_.size());
  for (std::size_t local_rank = 0; local_rank < devices_.size(); ++local_rank) {
    const std::int64_t global_rank =
        group_->process_rank_mode() ? group_->rank() : local_rank;
    ranks_.push_back(std::make_unique<QwenQsaAttentionDecode>(
        checkpoint, config, prefix, qsa_aot_module,
        at::Device(at::kCUDA, devices_[local_rank]), global_rank,
        group_->world_size(), state_slots, max_sequence_length,
        flash_attention_ops, kv_pools.empty() ? nullptr : kv_pools[local_rank],
        defer_memory_pools, layer_id,
        qwen_weight_registry(weights, devices_[local_rank]), verify_width));
  }
}

void QwenTensorParallelQsaAttention::register_kv_pools(
    std::span<const std::shared_ptr<PagedAttentionKvPool>> kv_pools) {
  if (kv_pools.size() != ranks_.size())
    throw std::invalid_argument("one paged KV pool is required per local rank");
  for (std::size_t rank = 0; rank < ranks_.size(); ++rank)
    ranks_[rank]->register_kv_pool(kv_pools[rank]);
}

void QwenTensorParallelQsaAttention::bind_kv_pool_storage() {
  for (auto &rank : ranks_)
    rank->bind_kv_pool_storage();
}

void QwenTensorParallelQsaAttention::reset_state() {
  for (auto &rank : ranks_)
    rank->reset_state();
  pre_collective_reference_ = at::Tensor();
}

void QwenTensorParallelQsaAttention::prepare_sequence(
    std::int64_t state_slot, std::int64_t prefix_length) {
  for (auto &rank : ranks_) {
    rank->prepare_sequence(state_slot, prefix_length);
  }
  pre_collective_reference_ = at::Tensor();
}

void QwenTensorParallelQsaAttention::seed_prefix(
    const at::Tensor &hidden_states, const at::Tensor &positions,
    std::int64_t state_slot) {
  if (hidden_states.device() != at::Device(at::kCUDA, devices_.front())) {
    throw std::invalid_argument("TP QSA prefix must originate on rank 0");
  }
  for (std::size_t rank = 0; rank < ranks_.size(); ++rank) {
    const at::Device device(at::kCUDA, devices_[rank]);
    ranks_[rank]->seed_prefix(hidden_states.to(device), positions.to(device),
                              state_slot);
  }
}

at::Tensor
QwenTensorParallelQsaAttention::forward_prefill(const at::Tensor &hidden_states,
                                                const at::Tensor &positions,
                                                std::int64_t state_slot) {
  if ((devices_.size() > 1 && group_->world_size() != 2) || hidden_states.dim() != 2 ||
      hidden_states.size(0) <= 0 || hidden_states.size(1) != hidden_size_ ||
      hidden_states.scalar_type() != at::kBFloat16 ||
      hidden_states.device() != at::Device(at::kCUDA, devices_.front()) ||
      !qwen_valid_positions(positions) ||
      positions.size(1) != hidden_states.size(0) ||
      positions.scalar_type() != at::kLong ||
      positions.device() != hidden_states.device()) {
    throw std::invalid_argument(
        "TP QSA prefill requires one BF16 sequence on two GPUs");
  }
  std::vector<at::Tensor> partials;
  partials.reserve(ranks_.size());
  for (std::size_t rank = 0; rank < ranks_.size(); ++rank) {
    const at::Device device(at::kCUDA, devices_[rank]);
    partials.push_back(ranks_[rank]->forward_prefill(
        hidden_states.to(device), positions.to(device), state_slot));
  }
  group_->all_reduce_sum(partials);
  return partials.front();
}

std::vector<at::Tensor> QwenTensorParallelQsaAttention::forward_prefill_ranks(
    const std::vector<at::Tensor> &hidden_states,
    const std::vector<at::Tensor> &positions, std::int64_t state_slot) {
  if ((devices_.size() > 1 && group_->world_size() != 2) || hidden_states.size() != ranks_.size() ||
      positions.size() != ranks_.size()) {
    throw std::invalid_argument("one QSA prefill input is required per rank");
  }
  std::vector<at::Tensor> partials;
  partials.reserve(ranks_.size());
  for (std::size_t rank = 0; rank < ranks_.size(); ++rank) {
    const at::Device device(at::kCUDA, devices_[rank]);
    const at::Tensor &hidden = hidden_states[rank];
    const at::Tensor &rank_positions = positions[rank];
    if (hidden.dim() != 2 || hidden.size(0) <= 0 || hidden.size(1) != hidden_size_ ||
        hidden.scalar_type() != at::kBFloat16 || hidden.device() != device ||
        !qwen_valid_positions(rank_positions) ||
        rank_positions.size(1) != hidden.size(0) ||
        rank_positions.scalar_type() != at::kLong ||
        rank_positions.device() != device) {
      throw std::invalid_argument("invalid rank-resident QSA prefill input");
    }
    partials.push_back(
        ranks_[rank]->forward_prefill(hidden, rank_positions, state_slot));
  }
  group_->all_reduce_sum(partials);
  return partials;
}

std::vector<at::Tensor>
QwenTensorParallelQsaAttention::forward_prefill_packed_ranks(
    const std::vector<at::Tensor> &hidden_states,
    const std::vector<at::Tensor> &positions,
    const std::vector<std::int32_t> &start_locs,
    const std::vector<std::int32_t> &sequence_lens,
    const std::vector<std::int64_t> &state_slots,
    std::int64_t num_prefill_sequences) {
  const std::size_t batch = sequence_lens.size();
  if ((devices_.size() > 1 && group_->world_size() != 2) || hidden_states.size() != ranks_.size() ||
      positions.size() != ranks_.size() || batch == 0 ||
      start_locs.size() != batch || state_slots.size() != batch) {
    throw std::invalid_argument("invalid packed QSA prefill metadata");
  }
  std::vector<at::Tensor> partials;
  partials.reserve(ranks_.size());
  for (std::size_t rank = 0; rank < ranks_.size(); ++rank) {
    const at::Device device(at::kCUDA, devices_[rank]);
    const at::Tensor &hidden = hidden_states[rank];
    const at::Tensor &rank_positions = positions[rank];
    if (hidden.dim() != 2 || hidden.size(1) != hidden_size_ ||
        hidden.scalar_type() != at::kBFloat16 || hidden.device() != device ||
        !qwen_valid_positions(rank_positions) ||
        rank_positions.size(1) != hidden.size(0) ||
        rank_positions.scalar_type() != at::kLong ||
        rank_positions.device() != device) {
      throw std::invalid_argument(
          "invalid rank-resident packed QSA prefill input");
    }
    partials.push_back(ranks_[rank]->forward_prefill_packed(
        hidden, rank_positions, start_locs, sequence_lens, state_slots,
        num_prefill_sequences));
  }
  group_->all_reduce_sum(partials);
  return partials;
}

QwenTpQsaOutput
QwenTensorParallelQsaAttention::forward(const at::Tensor &hidden_states,
                                        const at::Tensor &positions,
                                        const at::Tensor &state_indices) {
  if (hidden_states.device() != at::Device(at::kCUDA, devices_.front())) {
    throw std::invalid_argument("TP QSA input must be on rank 0");
  }
  std::vector<at::Tensor> rank_hidden;
  std::vector<at::Tensor> rank_positions;
  std::vector<at::Tensor> rank_states;
  rank_hidden.reserve(ranks_.size());
  rank_positions.reserve(ranks_.size());
  rank_states.reserve(ranks_.size());
  for (std::size_t rank = 0; rank < ranks_.size(); ++rank) {
    const at::Device device(at::kCUDA, devices_[rank]);
    rank_hidden.push_back(hidden_states.to(device));
    rank_positions.push_back(positions.to(device));
    rank_states.push_back(state_indices.to(device));
  }
  QwenTpQsaRanksOutput result =
      forward_ranks(rank_hidden, rank_positions, rank_states);
  return {std::move(result.outputs.front()), result.selections_consistent};
}

QwenTpQsaRanksOutput QwenTensorParallelQsaAttention::forward_ranks(
    const std::vector<at::Tensor> &hidden_states,
    const std::vector<at::Tensor> &positions,
    const std::vector<at::Tensor> &state_indices,
    const std::vector<QwenQsaDecodeGraphMetadata> *graph_metadata,
    const std::vector<at::Tensor> *reused_selected_tokens, ForwardMode forward_mode) {
  if (hidden_states.size() != ranks_.size() ||
      positions.size() != ranks_.size() ||
      state_indices.size() != ranks_.size() ||
      (graph_metadata != nullptr && graph_metadata->size() != ranks_.size()) ||
      (reused_selected_tokens != nullptr &&
       reused_selected_tokens->size() != ranks_.size())) {
    throw std::invalid_argument("one QSA input is required per rank");
  }
  std::vector<at::Tensor> partials;
  partials.reserve(ranks_.size());
  bool consistent = true;
  at::Tensor first_selection;
  for (std::size_t rank = 0; rank < ranks_.size(); ++rank) {
    const at::Device device(at::kCUDA, devices_[rank]);
    const at::Tensor &hidden = hidden_states[rank];
    const at::Tensor &rank_positions = positions[rank];
    const at::Tensor &states = state_indices[rank];
    if (hidden.dim() != 2 || hidden.size(1) != hidden_size_ ||
        hidden.scalar_type() != at::kBFloat16 || hidden.device() != device ||
        !qwen_valid_positions(rank_positions) ||
        rank_positions.size(1) != hidden.size(0) ||
        rank_positions.scalar_type() != at::kLong ||
        rank_positions.device() != device || states.dim() != 1 ||
        states.size(0) != hidden.size(0) || states.scalar_type() != at::kInt ||
        states.device() != device) {
      throw std::invalid_argument("invalid rank-resident QSA input");
    }
    partials.push_back(ranks_[rank]->forward(
        hidden, rank_positions, states,
        graph_metadata == nullptr ? nullptr : &(*graph_metadata)[rank],
        reused_selected_tokens == nullptr ? at::Tensor()
                                          : (*reused_selected_tokens)[rank], forward_mode));
    if (capture_collective_reference_) {
      const at::Tensor selection = ranks_[rank]->last_selected_tokens().to(
          hidden_states.front().device());
      if (!first_selection.defined())
        first_selection = selection;
      else
        consistent = consistent && at::equal(selection, first_selection);
    }
  }
  if (capture_collective_reference_) {
    pre_collective_reference_ = partials.front().clone();
    for (std::size_t rank = 1; rank < partials.size(); ++rank)
      pre_collective_reference_.add_(
          partials[rank].to(hidden_states.front().device()));
  }
  group_->all_reduce_sum(partials);
  return {std::move(partials), consistent};
}

std::vector<at::Tensor>
QwenTensorParallelQsaAttention::last_selected_tokens() const {
  std::vector<at::Tensor> result;
  result.reserve(ranks_.size());
  for (const auto &rank : ranks_)
    result.push_back(rank->last_selected_tokens());
  return result;
}

const at::Tensor &
QwenTensorParallelQsaAttention::pre_collective_reference() const {
  return pre_collective_reference_;
}

std::vector<at::Tensor> QwenTensorParallelQsaAttention::forward_breakable_prefill(
    const std::vector<at::Tensor> &hidden,
    const std::vector<at::Tensor> &positions, const QwenPrefillBatch &batch) {
  if (hidden.size() != ranks_.size() || positions.size() != ranks_.size())
    throw std::invalid_argument("breakable prefill requires one input per rank");
  std::vector<at::Tensor> outputs;
  for (std::size_t rank = 0; rank < ranks_.size(); ++rank)
    outputs.push_back(ranks_[rank]->forward_breakable_prefill(hidden[rank], positions[rank], batch, rank));
  group_->all_reduce_sum(outputs);
  return outputs;
}

void QwenTensorParallelQsaAttention::release_prefill_bridges() {
  for (auto &rank : ranks_) rank->release_prefill_bridges();
}

} // namespace qvac_grid
