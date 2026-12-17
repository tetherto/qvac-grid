#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/models/qwen4_exp/qwen_gated_delta.h"
#include "qvac_grid/layers/attention/gdn_convolution.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/models/qwen4_exp/qwen_prefill_batch.h"

#include <cuda_runtime_api.h>
#include <c10/cuda/CUDAStream.h>

#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/layers/attention/gdn_kernel_dispatcher.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_weight_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qvac_grid {
namespace {

// MAX_ROWS_PER_BLOCK of the gated RMSNorm: calc_rows_per_block's value under
// the piecewise prefill CUDA-graph backend.
constexpr std::int64_t kMaxRowsPerBlock = 4;

} // namespace

QwenGatedDeltaDecode::QwenGatedDeltaDecode(
    TorchCheckpoint &checkpoint, GatedDeltaConfig config, std::string prefix,
    std::string common_ops_path, const at::Device &device,
    std::int64_t tensor_parallel_rank, std::int64_t tensor_parallel_size,
    std::int64_t state_slots, std::shared_ptr<MambaStatePool> state_pool,
    bool defer_state_pool, LinearAttnBackendOptions linear_attention, ModelWeights *weights)
    : config_(std::move(config)), aot_ops_(std::move(common_ops_path)), device_(device),
      tp_rank_(tensor_parallel_rank), tp_size_(tensor_parallel_size),
      key_heads_(0), value_heads_(0), key_width_(0), value_width_(0), conv_width_(0),
      state_pool_(std::move(state_pool)), state_slots_(state_slots) {
  if (!device_.is_cuda() || tp_size_ <= 0 || tp_rank_ < 0 ||
      tp_rank_ >= tp_size_ || state_slots <= 0) {
    throw std::invalid_argument(
        "GDN layer requires CUDA, positive TP size/state slots and a valid TP rank");
  }
  qwen_require_unquantized_weights(checkpoint, {prefix + "in_proj_qkv.weight",
      prefix + "in_proj_z.weight", prefix + "in_proj_a.weight", prefix + "in_proj_b.weight"});
  // Both families use Qwen3_5GatedDeltaNet's parameter layout and loaders.
  // Establish the primary context before the package loads driver modules.
  (void)at::empty({0}, at::TensorOptions().device(device_).dtype(at::kBFloat16));
  kernels_ = &qwen_package_kernels(device_.index());
  ModelWeights local_weights;
  local_weights.name_mapper = [](std::string name) {
    return qwen3_5_parameter_name(std::move(name));
  };
  const auto layer_prefix = prefix.ends_with('.') ? prefix.substr(0, prefix.size() - 1) : prefix;
  layer_ = std::make_unique<GatedDeltaLayer>(weights ? *weights : local_weights, nullptr, layer_prefix,
      config_,
      kernels_, nullptr, device_, tp_rank_, tp_size_, true);
  key_heads_ = layer_->config_.num_key_heads;
  value_heads_ = layer_->config_.num_value_heads;
  key_width_ = key_heads_ * config_.key_dim;
  value_width_ = value_heads_ * config_.value_dim;
  conv_width_ = 2 * key_width_ + value_width_;
  if (!weights) qwen3_5_load_weights(local_weights, [&](auto&& visit) {
    for (const auto& name : checkpoint.tensor_names())
      if (name.starts_with(layer_prefix + "."))
        visit(name, [&] { return checkpoint.view(name); });
  });
  if (weights)
    weights->after_loading.push_back([this] {
      layer_->finalize_fused_in_proj();
      in_qkvz_weight_ = layer_->in_proj_qkvz_.param("weight").data;
      in_ba_weight_ = layer_->in_proj_ba_.param("weight").data;
    });
  else
    layer_->finalize_fused_in_proj();
  in_qkvz_weight_ = layer_->in_proj_qkvz_.param("weight").data;
  in_ba_weight_ = layer_->in_proj_ba_.param("weight").data;
  out_weight_ = layer_->out_proj_.param("weight").data;
  conv_weight_ = layer_->conv_weight_;
  a_log_ = layer_->a_log_;
  dt_bias_ = layer_->dt_bias_;
  norm_weight_ = layer_->norm_weight_;
  pdl_supported_ = qwen_is_arch_support_pdl(device_.index());
  // The runner resolves automatic prefill from its scheduling and pool domain.
  // Standalone layers without that context use the explicitly supplied backends.
  const auto backends = resolve_linear_attn_backends(linear_attention);
  validate_gdn_linear_attn_backends(backends, deterministic_inference());
  dispatcher_ = std::make_unique<GDNKernelDispatcher>(*kernels_, backends,
      GDNKernelConfig{device_, key_heads_, value_heads_, config_.key_dim, config_.value_dim});

  if (in_qkvz_weight_.sizes() !=
          at::IntArrayRef({conv_width_ + value_width_, config_.hidden_size}) ||
      in_ba_weight_.sizes() != at::IntArrayRef({2 * value_heads_, config_.hidden_size}) ||
      out_weight_.sizes() != at::IntArrayRef({config_.hidden_size, value_width_}) ||
      conv_weight_.sizes() != at::IntArrayRef({conv_width_, config_.conv_kernel}) ||
      norm_weight_.sizes() != at::IntArrayRef({config_.value_dim})) {
    throw std::runtime_error("invalid Qwen gated-delta checkpoint layout");
  }

  if (state_pool_) {
    if (state_pool_->slot_count() != state_slots ||
        state_pool_->device() != device_) {
      throw std::invalid_argument("incompatible GDN Mamba state pool");
    }
    state_layer_ = state_pool_->register_gdn_layer(
        conv_width_, config_.conv_kernel - 1, value_heads_, config_.value_dim, config_.key_dim);
    conv_state_ = state_pool_->gdn_convolution_state(state_layer_);
    recurrent_state_ = state_pool_->gdn_temporal_state(state_layer_);
  } else if (!defer_state_pool) {
    conv_state_ = at::zeros({state_slots, conv_width_, config_.conv_kernel - 1},
                            in_qkvz_weight_.options());
    recurrent_state_ =
        at::zeros({state_slots, value_heads_, config_.value_dim, config_.key_dim},
                  in_qkvz_weight_.options().dtype(at::kFloat));
  }
  prefill_query_start_ =
      at::zeros({2}, in_qkvz_weight_.options().dtype(at::kInt));
  prefill_has_initial_ =
      at::zeros({1}, in_qkvz_weight_.options().dtype(at::kBool));
  graph_prefill_query_start_ =
      at::zeros({2}, in_qkvz_weight_.options().dtype(at::kInt));
  graph_prefill_has_initial_ =
      at::ones({1}, in_qkvz_weight_.options().dtype(at::kBool));
  prefill_has_initial_by_slot_.assign(static_cast<std::size_t>(state_slots),
                                      false);
  gated_output_ =
      at::empty({value_heads_, config_.value_dim}, in_qkvz_weight_.options());
  gated_rstd_ =
      at::empty({value_heads_}, in_qkvz_weight_.options().dtype(at::kFloat));
}

void QwenGatedDeltaDecode::bind_state_pool(
    std::shared_ptr<MambaStatePool> state_pool) {
  if (state_pool_ || !state_pool || conv_state_.defined() ||
      recurrent_state_.defined())
    throw std::logic_error("Qwen GDN state pool is already bound");
  if (state_pool->slot_count() <= 0 || state_pool->device() != device_)
    throw std::invalid_argument("incompatible GDN Mamba state pool");
  state_pool_ = std::move(state_pool);
  state_slots_ = state_pool_->slot_count();
  prefill_has_initial_by_slot_.assign(
      static_cast<std::size_t>(state_slots_), false);
  state_layer_ = state_pool_->register_gdn_layer(
      conv_width_, config_.conv_kernel - 1, value_heads_, config_.value_dim, config_.key_dim);
  conv_state_ = state_pool_->gdn_convolution_state(state_layer_);
  recurrent_state_ = state_pool_->gdn_temporal_state(state_layer_);
}

void QwenGatedDeltaDecode::reset_state() {
  conv_state_.zero_();
  recurrent_state_.zero_();
  prepare_sequence(false);
}

void QwenGatedDeltaDecode::prepare_sequence(bool has_prefix,
                                            std::int64_t state_slot) {
  if (state_slot < 0) {
    std::fill(prefill_has_initial_by_slot_.begin(),
              prefill_has_initial_by_slot_.end(), has_prefix);
  } else if (state_slot >=
             static_cast<std::int64_t>(prefill_has_initial_by_slot_.size())) {
    throw std::out_of_range("gated-delta state slot is out of range");
  } else {
    prefill_has_initial_by_slot_[static_cast<std::size_t>(state_slot)] =
        has_prefix;
  }
  prefill_tokens_ = -1;
}

at::Tensor QwenGatedDeltaDecode::recurrent_reference(
    const at::Tensor &mixed_qkv, const at::Tensor &a, const at::Tensor &b,
    const at::Tensor &state_indices) {
  const std::int64_t batch = mixed_qkv.size(0);
  const at::Tensor q_flat = mixed_qkv.narrow(1, 0, key_width_);
  const at::Tensor k_flat = mixed_qkv.narrow(1, key_width_, key_width_);
  const at::Tensor v = mixed_qkv.narrow(1, 2 * key_width_, value_width_)
                           .view({batch, value_heads_, config_.value_dim})
                           .to(at::kFloat);
  at::Tensor q = q_flat.view({batch, key_heads_, config_.key_dim}).to(at::kFloat);
  at::Tensor k = k_flat.view({batch, key_heads_, config_.key_dim}).to(at::kFloat);
  q = q / at::sqrt(q.square().sum(-1, true) + 1.0e-6);
  k = k / at::sqrt(k.square().sum(-1, true) + 1.0e-6);
  const std::int64_t head_ratio = value_heads_ / key_heads_;
  q = q.repeat_interleave(head_ratio, 1) /
      std::sqrt(static_cast<double>(config_.key_dim));
  k = k.repeat_interleave(head_ratio, 1);

  const at::Tensor long_indices = state_indices.to(at::kLong);
  at::Tensor state = recurrent_state().index_select(0, long_indices).clone();
  const at::Tensor decay =
      at::exp(-at::exp(a_log_).unsqueeze(0) *
              at::softplus(a.to(at::kFloat) + dt_bias_.unsqueeze(0)));
  const at::Tensor beta = at::sigmoid(b).to(b.scalar_type()).to(at::kFloat);
  state = state * decay.unsqueeze(-1).unsqueeze(-1);
  at::Tensor delta = v - at::matmul(state, k.unsqueeze(-1)).squeeze(-1);
  delta = delta * beta.unsqueeze(-1);
  state = state + delta.unsqueeze(-1) * k.unsqueeze(-2);
  const at::Tensor output = at::matmul(state, q.unsqueeze(-1))
                                .squeeze(-1)
                                .to(mixed_qkv.scalar_type());
  recurrent_state_.index_copy_(0, long_indices, state);
  return output;
}

ChunkStateLayout QwenGatedDeltaDecode::chunk_state_layout() const noexcept {
  if (dispatcher_->extend_uses_state_checkpoints())
    return ChunkStateLayout::FlashInferCheckpoints;
  return ChunkStateLayout::TritonChunkStates;
}

GDNOutputLayout QwenGatedDeltaDecode::output_layout(std::int64_t tokens) const {
  // Preserve calc_rows_per_block and stable decode buffers while the backend
  // owns graph policy. Multi-row prefill uses MAX_ROWS_PER_BLOCK.
  GDNOutputLayout layout;
  layout.rows_per_block = tokens > 1 || deterministic_inference() ? kMaxRowsPerBlock : 0;
  layout.pdl = pdl_supported_;
  if (tokens == 1) {
    layout.output = gated_output_;
    layout.rstd = gated_rstd_;
  }
  return layout;
}

at::Tensor
QwenGatedDeltaDecode::forward_prefill(const at::Tensor &hidden_states,
                                      const at::Tensor &state_indices,
                                      std::int64_t state_slot,
                                      const GatedDeltaExtendTrack *track) {
  if (hidden_states.dim() != 2 || hidden_states.size(0) <= 0 ||
      hidden_states.size(1) != config_.hidden_size || hidden_states.device() != device_ ||
      hidden_states.scalar_type() != at::kBFloat16 ||
      state_indices.dim() != 1 || state_indices.size(0) < 1 ||
      state_indices.device() != device_ ||
      state_indices.scalar_type() != at::kInt) {
    throw std::invalid_argument("invalid gated-delta prefill inputs");
  }
  const bool graph_dynamic_state = state_slot == -2;
  if (track != nullptr && track->defined() && graph_dynamic_state)
    throw std::invalid_argument("gated-delta extend tracking is not a graph path");
  // TARGET_VERIFY (graph only): state_indices.size(0) requests, each
  // verifying target_verify_width_ consecutive rows.
  const std::int64_t verify_requests =
      graph_dynamic_state && target_verify_width_ > 0 &&
              hidden_states.size(0) ==
                  target_verify_width_ * state_indices.size(0)
          ? state_indices.size(0)
          : 0;
  if (state_indices.size(0) != 1 && verify_requests == 0)
    throw std::invalid_argument("invalid gated-delta prefill inputs");
  if (state_slot < 0 && !graph_dynamic_state) {
    state_slot = state_indices.to(at::kCPU).item<std::int32_t>();
  }
  if (!graph_dynamic_state &&
      (state_slot < 0 || state_slot >= recurrent_state_.size(0))) {
    throw std::out_of_range("gated-delta prefill state slot is out of range");
  }
  if (!graph_dynamic_state) {
    prefill_has_initial_.fill_(static_cast<bool>(
        prefill_has_initial_by_slot_[static_cast<std::size_t>(state_slot)]));
  }

  if (verify_requests > 0) {
    if (!target_verify_conv_intermediate_.defined() ||
        (!target_verify_recurrent_intermediate_.defined() &&
         !target_verify_tuples_.defined()) ||
        !target_verify_intermediate_indices_.defined())
      throw std::logic_error("TARGET_VERIFY GDN graph was not prepared");
    GatedDeltaBatch batch;
    batch.num_sequences = verify_requests;
    batch.target_verify = true;
    batch.draft_tokens = target_verify_width_;
    batch.cache_indices = state_indices;
    batch.query_start_loc = target_verify_query_start_.narrow(0, 0, verify_requests + 1);
    batch.intermediate_indices = target_verify_intermediate_indices_.narrow(0, 0, verify_requests);
    GDNLayerState state{convolution_state(), recurrent_state(), target_verify_conv_intermediate_,
                        target_verify_recurrent_intermediate_};
    state.tuples = target_verify_tuples_;
    return layer_->forward_stages(hidden_states, batch, state, *dispatcher_, nullptr,
        {.projection = GDNInputProjection::Packed,
         .core = {.pdl = pdl_supported_},
         .output = output_layout(hidden_states.size(0))}).output;
  }
  const std::int64_t tokens = hidden_states.size(0);
  if (prefill_tokens_ != tokens) {
    prefill_query_start_.copy_(host_tensor(
        std::vector<std::int32_t>{0, static_cast<std::int32_t>(tokens)},
        at::kInt, device_));
    prefill_tokens_ = tokens;
  }
  const bool recurrent = graph_dynamic_state && !dispatcher_->extend_uses_state_checkpoints();
  const auto indices = graph_dynamic_state ? state_indices
      : at::full({1}, state_slot, hidden_states.options().dtype(at::kInt));
  GatedDeltaBatch batch;
  if (!recurrent && !dispatcher_->extend_uses_state_checkpoints())
    batch = GatedDeltaBatch::extend({tokens}, {0}, indices);
  else {
    batch.cache_indices = indices;
    batch.num_sequences = 1;
    batch.extend_lens_cpu = {static_cast<std::int32_t>(tokens)};
  }
  batch.num_tokens = tokens;
  batch.max_extend_len = tokens;
  batch.has_initial_state = graph_dynamic_state ? graph_prefill_has_initial_ : prefill_has_initial_;
  batch.query_start_loc = graph_dynamic_state ? graph_prefill_query_start_ : prefill_query_start_;
  if (track) batch.set_extend_tracking(*track);
  if (!recurrent && !chunk_tuning_)
    chunk_tuning_ = std::make_unique<AutotuneTable>(
        kernels_->data("tuning"), std::vector<int>{static_cast<int>(device_.index())});
  const auto result = layer_->forward_stages(hidden_states, batch,
      {convolution_state(), recurrent_state()}, *dispatcher_, chunk_tuning_.get(),
      {.projection = GDNInputProjection::Separate,
       .core = {.fused_extend_split = true, .recurrent_extend = recurrent},
       .output = output_layout(tokens)});
  if (!graph_dynamic_state)
    prefill_has_initial_by_slot_[static_cast<std::size_t>(state_slot)] = true;
  return result.output;
}

void QwenGatedDeltaDecode::prepare_graph_prefill(std::int64_t tokens,
                                                 std::int64_t max_requests) {
  if (tokens <= 1) {
    throw std::invalid_argument("invalid gated-delta graph prefill width");
  }
  if (target_verify_intermediate_indices_.defined() &&
      (target_verify_width_ != tokens ||
       target_verify_intermediate_indices_.numel() < max_requests))
    throw std::logic_error("GDN captured verify shape cannot change");
  if (prefill_tokens_ != tokens) {
    graph_prefill_query_start_.copy_(host_tensor(
        std::vector<std::int32_t>{0, static_cast<std::int32_t>(tokens)},
        at::kInt, device_));
    prefill_tokens_ = tokens;
  }
  // TARGET_VERIFY always forks an existing committed recurrent state.
  graph_prefill_has_initial_.fill_(true);
  if (!target_verify_intermediate_indices_.defined()) {
    if (max_requests < 1)
      throw std::invalid_argument("invalid TARGET_VERIFY request capacity");
    target_verify_width_ = tokens;
    // Per bucket the graph reads the first B + 1 / B entries: query starts of
    // B requests of `tokens` rows, and verify row = request index.
    target_verify_query_start_ = at::arange(
        0, tokens * (max_requests + 1), tokens,
        recurrent_state_.options().dtype(at::kInt));
    // The pool's speculative per-step states (one verify row per request),
    // which the speculative commit scatters into each request's slot, or the
    // tuples it replays them from. A layer without a pool (standalone) keeps
    // snapshots private.
    if (state_pool_) {
      if (!state_pool_->speculative_reserved() ||
          state_pool_->speculative_steps() != tokens ||
          state_pool_->speculative_rows() < max_requests)
        throw std::logic_error(
            "GDN TARGET_VERIFY speculative state is not reserved");
      target_verify_conv_intermediate_ =
          state_pool_->gdn_intermediate_convolution_windows(state_layer_);
      if (state_pool_->verify_tuples_reserved())
        target_verify_tuples_ = state_pool_->gdn_verify_tuples(state_layer_);
      else
        target_verify_recurrent_intermediate_ =
            state_pool_->gdn_intermediate_temporal(state_layer_);
    } else {
      // Match MambaPool's deduplicated rolling buffer even in the
      // standalone harness: adjacent verify steps share window columns.
      const at::Tensor rolling = at::empty(
          {max_requests, conv_width_, tokens + config_.conv_kernel - 2},
          conv_state_.options());
      target_verify_conv_intermediate_ = rolling.as_strided(
          {max_requests, tokens, conv_width_, config_.conv_kernel - 1},
          {rolling.stride(0), rolling.stride(2), rolling.stride(1),
           rolling.stride(2)});
      target_verify_recurrent_intermediate_ =
          at::empty({max_requests, tokens, value_heads_, config_.value_dim, config_.key_dim},
                    recurrent_state_.options());
    }
    target_verify_intermediate_indices_ = at::arange(
        max_requests, recurrent_state_.options().dtype(at::kInt));
  }
}

at::Tensor
QwenGatedDeltaDecode::forward_prefill_graph(const at::Tensor &hidden_states,
                                            const at::Tensor &state_indices) {
  const bool target_verify =
      target_verify_width_ > 0 && state_indices.dim() == 1 &&
      hidden_states.size(0) == target_verify_width_ * state_indices.size(0);
  if (prefill_tokens_ != hidden_states.size(0) && !target_verify) {
    throw std::logic_error("gated-delta graph prefill was not prepared");
  }
  return forward_prefill(hidden_states, state_indices, -2);
}

at::Tensor QwenGatedDeltaDecode::forward_prefill_packed(
    const at::Tensor &hidden_states, const at::Tensor &state_indices,
    const std::vector<std::int32_t> &start_locs,
    const std::vector<std::int32_t> &sequence_lens,
    const std::vector<std::int64_t> &state_slots,
    const GatedDeltaExtendTrack *track) {
  const std::size_t batch = sequence_lens.size();
  if (batch == 0 || start_locs.size() != batch ||
      state_slots.size() != batch || hidden_states.dim() != 2 ||
      hidden_states.size(0) <= 0 || hidden_states.size(1) != config_.hidden_size ||
      hidden_states.device() != device_ ||
      hidden_states.scalar_type() != at::kBFloat16 ||
      state_indices.dim() != 1 ||
      state_indices.size(0) != static_cast<std::int64_t>(batch) ||
      state_indices.device() != device_ ||
      state_indices.scalar_type() != at::kInt) {
    throw std::invalid_argument("invalid packed gated-delta prefill inputs");
  }
  const auto metadata = prefill_packed_metadata(hidden_states.size(0), state_indices,
      start_locs, sequence_lens, state_slots, track);
  const auto result = layer_->forward_stages(hidden_states, metadata,
      {convolution_state(), recurrent_state()}, *dispatcher_, chunk_tuning_.get(),
      {.projection = GDNInputProjection::Packed,
       .core = {.contiguous_extend_input = true,
                .fused_extend_split = true},
       .output = output_layout(hidden_states.size(0))});
  for (const auto slot : state_slots)
    prefill_has_initial_by_slot_[static_cast<std::size_t>(slot)] = true;
  return result.output;
}

GatedDeltaBatch QwenGatedDeltaDecode::prefill_packed_metadata(
    std::int64_t tokens, const at::Tensor& state_indices,
    const std::vector<std::int32_t>& start_locs,
    const std::vector<std::int32_t>& sequence_lens,
    const std::vector<std::int64_t>& state_slots,
    const GatedDeltaExtendTrack* track, GatedDeltaExtendPlan* plan) {
  const auto batch = sequence_lens.size();
  std::int64_t packed_rows = 0;
  std::vector<bool> seen_slots(prefill_has_initial_by_slot_.size(), false);
  std::vector<std::int64_t> prefix_lens;
  prefix_lens.reserve(batch);
  for (std::size_t sequence = 0; sequence < batch; ++sequence) {
    const std::int32_t start = start_locs[sequence];
    const std::int32_t length = sequence_lens[sequence];
    const std::int64_t state_slot = state_slots[sequence];
    if (start != packed_rows || length <= 0 || state_slot < 0 ||
        state_slot >=
            static_cast<std::int64_t>(prefill_has_initial_by_slot_.size()) ||
        seen_slots[static_cast<std::size_t>(state_slot)] ||
        packed_rows > std::numeric_limits<std::int32_t>::max() - length) {
      throw std::invalid_argument(
          "packed gated-delta metadata must be dense with unique state slots");
    }
    seen_slots[static_cast<std::size_t>(state_slot)] = true;
    prefix_lens.push_back(
        prefill_has_initial_by_slot_[static_cast<std::size_t>(state_slot)] ? 1
                                                                           : 0);
    packed_rows += length;
  }
  if (packed_rows != tokens) {
    throw std::invalid_argument(
        "packed gated-delta metadata does not cover the hidden rows");
  }
  const std::vector<std::int64_t> lengths(sequence_lens.begin(), sequence_lens.end());
  GatedDeltaExtendPlan local_plan;
  auto metadata = (plan ? *plan : local_plan).prepare(
      lengths, prefix_lens, state_indices, !dispatcher_->extend_uses_state_checkpoints());
  if (track) metadata.set_extend_tracking(*track);
  if (!chunk_tuning_)
    chunk_tuning_ = std::make_unique<AutotuneTable>(
        kernels_->data("tuning"), std::vector<int>{static_cast<int>(device_.index())});
  return metadata;
}

at::Tensor QwenGatedDeltaDecode::prefill_packed_core(
    const at::Tensor &qkvz, const at::Tensor &ba,
    const at::Tensor &state_indices, const std::vector<std::int32_t> &start_locs,
    const std::vector<std::int32_t> &sequence_lens,
    const std::vector<std::int64_t> &state_slots,
    const GatedDeltaExtendTrack *track, bool contiguous_input,
    GatedDeltaExtendPlan* plan) {
  const auto metadata = prefill_packed_metadata(qkvz.size(0), state_indices,
      start_locs, sequence_lens, state_slots, track, plan);
  const auto result = layer_->forward_core(*dispatcher_, chunk_tuning_.get(), qkvz, ba,
      metadata, {convolution_state(), recurrent_state()},
      {.contiguous_extend_input = contiguous_input,
       .fused_extend_split = true});
  for (const std::int64_t state_slot : state_slots)
    prefill_has_initial_by_slot_[static_cast<std::size_t>(state_slot)] = true;
  return result.core.squeeze(0);
}

at::Tensor QwenGatedDeltaDecode::forward_breakable_prefill(
    const at::Tensor &hidden, const QwenPrefillBatch &batch, std::size_t rank) {
  const auto [qkvz, ba] = layer_->input_projections(hidden, GatedDeltaBatch{});
  const auto z = qkvz.narrow(1, conv_width_, value_width_)
                    .view({-1, value_heads_, config_.value_dim});
  // Caller-held output: no owning per-layer/per-bucket activation bridge.
  auto core = at::empty({hidden.size(0), value_heads_, config_.value_dim}, hidden.options());
  BreakableCudaGraph::eager({qkvz, ba, core}, [this, &batch, rank](const auto &in) {
    const auto n = batch.num_tokens;
    const auto *track = batch.gdn_tracks.empty() ? nullptr : &batch.gdn_tracks.at(rank);
    const auto result = prefill_packed_core(
        in[0].narrow(0, 0, n), in[1].narrow(0, 0, n),
        batch.recurrent_states.at(rank), batch.metadata.start_locs,
        batch.metadata.sequence_lens, batch.metadata.recurrent_state_slots, track, false,
        &batch.gdn_extend_plans.at(rank));
    in[2].zero_();
    in[2].narrow(0, 0, n).copy_(result.reshape({n, value_heads_, config_.value_dim}));
    return BreakableCudaGraph::Tensors{};
  });
  return layer_->output_projection(core, z, output_layout(hidden.size(0))).second;
}

at::Tensor QwenGatedDeltaDecode::forward_decode(const at::Tensor &hidden_states,
                                                const at::Tensor &state_indices,
                                                bool use_layer_stages) {
  if (hidden_states.dim() != 2 || hidden_states.size(1) != config_.hidden_size ||
      hidden_states.device() != device_ ||
      hidden_states.scalar_type() != at::kBFloat16 ||
      state_indices.dim() != 1 ||
      state_indices.size(0) != hidden_states.size(0) ||
      state_indices.device() != device_ ||
      state_indices.scalar_type() != at::kInt) {
    throw std::invalid_argument("invalid gated-delta decode inputs");
  }

  if (use_layer_stages) {
    return layer_->forward_stages(hidden_states, GatedDeltaBatch::decode_step(state_indices),
        {convolution_state(), recurrent_state()}, *dispatcher_, nullptr,
        {.projection = GDNInputProjection::Packed,
         .output = output_layout(hidden_states.size(0))}).output;
  }
  const auto [projected_qkvz, projected_ba] = layer_->packed_input_projections(hidden_states);
  const auto inputs = gdn_convolution_decode(*kernels_, layer_->config_, conv_weight_,
      convolution_state(), projected_qkvz, projected_ba, GatedDeltaBatch::decode_step(state_indices));
  const auto& mixed_qkv = inputs.mixed_qkv;
  const auto& z = inputs.z;
  const auto& a = inputs.a;
  const auto& b = inputs.b;
  const auto core = recurrent_reference(mixed_qkv, a, b, state_indices);
  return layer_->output_projection(core, z, output_layout(hidden_states.size(0))).second;
}

const at::Tensor &QwenGatedDeltaDecode::convolution_state() const {
  return state_pool_ ? state_pool_->gdn_convolution_state(state_layer_) : conv_state_;
}

const at::Tensor &QwenGatedDeltaDecode::recurrent_state() const {
  return state_pool_ ? state_pool_->gdn_temporal_state(state_layer_) : recurrent_state_;
}

} // namespace qvac_grid
