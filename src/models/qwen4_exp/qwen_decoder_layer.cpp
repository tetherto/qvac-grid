#include "qvac_grid/models/qwen4_exp/qwen_decoder_layer.h"
#include "qvac_grid/models/qwen4_exp/qwen_positions.h"
#include "qvac_grid/models/qwen4_exp/qwen_dp_rows.h"
#include "qvac_grid/layers/moe/method_config.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/model_executor/speculative_decoding.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <utility>

namespace qvac_grid {
namespace {

void maybe_dump_stage(std::int64_t layer, const char *stage,
                      const at::Tensor &tensor) {
  const char *path = std::getenv("QVAC_GRID_PARITY_DETAIL_DUMP");
  if (path == nullptr || *path == '\0' || tensor.size(0) != 1)
    return;
  const at::Tensor values =
      tensor.detach().to(at::kFloat).to(at::kCPU).flatten();
  const float *data = values.const_data_ptr<float>();
  const std::int64_t sample_count = std::min<std::int64_t>(16, values.numel());
  std::ofstream output(path, std::ios::app);
  output << std::setprecision(9) << "{\"layer\":" << layer << ",\"stage\":\""
         << stage << "\""
         << ",\"mean\":" << values.mean().item<float>()
         << ",\"square_mean\":" << values.square().mean().item<float>()
         << ",\"max_abs\":" << values.abs().max().item<float>()
         << ",\"sample\":[";
  for (std::int64_t index = 0; index < sample_count; ++index) {
    if (index != 0)
      output << ',';
    output << data[index];
  }
  output << "]}\n";
}

} // namespace

Qwen4ExpLayerExtensionMixin::AttentionInputs
Qwen4ExpLayerExtensionMixin::attn_mix(
    const std::vector<at::Tensor>& sources) const {
  if (sources.size() != attention_hyperconnections.size())
    throw std::invalid_argument("one attention HC input is required per local rank");
  AttentionInputs result;
  result.mix.reserve(sources.size());
  result.hidden.reserve(sources.size());
  for (std::size_t rank = 0; rank < sources.size(); ++rank) {
    result.mix.push_back(attention_hyperconnections[rank]->mix(sources[rank]));
    result.hidden.push_back(result.mix.back().mixed);
  }
  return result;
}

std::vector<at::Tensor> Qwen4ExpLayerExtensionMixin::attn_combine(
    const std::vector<at::Tensor>& outputs,
    const std::vector<QwenHyperMixOutput>& mix) const {
  if (outputs.size() != attention_hyperconnections.size() || mix.size() != outputs.size())
    throw std::invalid_argument("one attention HC output and residual is required per local rank");
  std::vector<at::Tensor> result;
  result.reserve(outputs.size());
  for (std::size_t rank = 0; rank < outputs.size(); ++rank)
    result.push_back(attention_hyperconnections[rank]->combine(outputs[rank], mix[rank].residuals));
  return result;
}

std::vector<at::Tensor> Qwen4ExpLayerExtensionMixin::add_ple_decode(
    const std::vector<at::Tensor>& branch_states,
    const std::vector<at::Tensor>& linear_states, const at::Tensor& token_ids,
    const at::Tensor& prepared_ple_embedding, const QwenDpRows* dp) const {
  std::vector<at::Tensor> attention_sources = branch_states;
  if (!ple.empty()) {
    at::Tensor embedding = prepared_ple_embedding;
    if (!embedding.defined()) {
      if (!token_ids.defined()) {
        throw std::invalid_argument("configured PLE layer requires token IDs");
      }
      embedding =
          ple.front()->prepare_embedding(token_ids, linear_states.front());
    }
    for (std::size_t rank = 0; rank < branch_states.size(); ++rank) {
      const auto device = branch_states[rank].device();
      attention_sources[rank] = ple[rank]->forward_with_embedding(
          branch_states[rank], embedding.to(device), linear_states[rank], dp);
    }
  }
  return attention_sources;
}

std::vector<at::Tensor> Qwen4ExpLayerExtensionMixin::add_ple_extend(
    const std::vector<at::Tensor>& branch_states,
    const std::vector<at::Tensor>& token_ids,
    const std::vector<at::Tensor>& linear_states, const QwenExtendTrack* track) const {
  std::vector<at::Tensor> attention_sources = branch_states;
  if (!ple.empty()) {
    for (std::size_t rank = 0; rank < branch_states.size(); ++rank) {
      attention_sources[rank] = ple[rank]->forward_prefill(
          branch_states[rank], token_ids[rank], linear_states[rank], track);
    }
  }

  return attention_sources;
}

std::vector<at::Tensor> Qwen4ExpLayerExtensionMixin::add_ple_packed_extend(
    const std::vector<at::Tensor>& branch_states,
    const std::vector<at::Tensor>& token_ids,
    const std::vector<at::Tensor>& linear_states,
    const QwenPackedPrefillMetadata& metadata, const QwenDpRows* dp) const {
  std::vector<at::Tensor> attention_sources = branch_states;
  if (!ple.empty()) {
    for (std::size_t rank = 0; rank < branch_states.size(); ++rank) {
      attention_sources[rank] = ple[rank]->forward_prefill_packed(
          branch_states[rank], token_ids[rank], linear_states[rank],
          metadata.start_locs, metadata.sequence_lens,
          metadata.recurrent_state_slots, metadata.track, nullptr,
          metadata.host_input_ids, dp);
    }
  }

  return attention_sources;
}

std::vector<at::Tensor> Qwen4ExpLayerExtensionMixin::add_ple_breakable_extend(
    const std::vector<at::Tensor>& branches, const QwenPrefillBatch& batch) const {
  auto sources = branches;
  for (std::size_t rank = 0; rank < ple.size(); ++rank) {
    auto output = at::empty_like(branches[rank]);
    // The PLE forward writes caller-held graph storage. Only the live rows
    // update PLE history/convolution/checkpoints; padding adds nothing.
    BreakableCudaGraph::eager({branches[rank], output},
        [this, &batch, rank](const auto &in) {
      const auto n = batch.num_tokens;
      const auto result = ple[rank]->forward_prefill_packed(
          in[0].narrow(0, 0, n), batch.token_ids.at(rank),
          batch.recurrent_states.at(rank), batch.metadata.start_locs,
          batch.metadata.sequence_lens, batch.metadata.recurrent_state_slots,
          batch.track && batch.track->any() ? &*batch.track : nullptr,
          &batch.ngram_plans.at(rank), batch.metadata.host_input_ids);
      in[1].copy_(in[0]);
      in[1].narrow(0, 0, n).copy_(result);
      return BreakableCudaGraph::Tensors{};
    });
    sources[rank] = output;
  }
  return sources;
}

std::vector<at::Tensor> Qwen4ExpLayerExtensionMixin::add_ple_verify(
    const std::vector<at::Tensor>& branch_states, const at::Tensor& token_ids,
    const at::Tensor& prepared_ple_embedding,
    const std::vector<at::Tensor>& recurrent_state_indices, const QwenDpRows* dp) const {
  const auto tokens = branch_states.front().size(0);
  std::vector<at::Tensor> attention_sources = branch_states;
  if (!ple.empty()) {
    // A [requests, 2] int64 context is each request's PLE n-gram history.
    const bool is_context =
        prepared_ple_embedding.defined() &&
        prepared_ple_embedding.scalar_type() == at::kLong &&
        prepared_ple_embedding.dim() == 2 &&
        prepared_ple_embedding.size(1) == 2;
    if (!prepared_ple_embedding.defined() ||
        (!is_context && prepared_ple_embedding.size(0) != tokens)) {
      throw std::invalid_argument(
          "target-verify graph requires prepared PLE embeddings");
    }
    // Under attention DP the lookup ids of the n-gram context are gathered
    // over DP from the verify rows.
    if (dp && !is_context)
      throw std::logic_error("Qwen4Exp DP verify requires the PLE n-gram context");
    for (std::size_t rank = 0; rank < branch_states.size(); ++rank) {
      const auto rank_device = branch_states[rank].device();
      if (is_context) {
        attention_sources[rank] =
            ple[rank]->forward_target_verify_with_context(
                branch_states[rank], token_ids.to(rank_device),
                prepared_ple_embedding.to(rank_device),
                recurrent_state_indices[rank], dp);
      } else {
        attention_sources[rank] = ple[rank]->forward_prefill_with_embedding(
            branch_states[rank], prepared_ple_embedding.to(rank_device),
            recurrent_state_indices[rank]);
      }
    }
  }

  return attention_sources;
}

at::Tensor Qwen4ExpLayerExtensionMixin::add_ple_extend(
    const at::Tensor& branch_states, const at::Tensor& token_ids,
    const at::Tensor& state_indices) const {
  at::Tensor attention_source = branch_states;
  if (!ple.empty()) {
    if (!token_ids.defined()) {
      throw std::invalid_argument(
          "configured PLE layer requires token IDs for prefill");
    }
    attention_source =
        ple.front()->forward_prefill(branch_states, token_ids, state_indices);
    for (std::size_t rank = 1; rank < ple.size(); ++rank) {
      ple[rank]->copy_state_from(*ple.front());
    }
  }
  return attention_source;
}

QwenDecoderLayerDecode::QwenDecoderLayerDecode(
    TorchCheckpoint &checkpoint, const QwenModelConfig &config,
    std::int64_t layer_index, QwenAttentionKind attention_kind,
    const QwenKernelArtifacts &artifacts, std::vector<int> devices,
    std::int64_t state_slots, std::int64_t max_sequence_length,
    std::shared_ptr<NcclGroup> group,
    std::vector<std::shared_ptr<PagedAttentionKvPool>> kv_pools,
    std::vector<std::shared_ptr<MambaStatePool>> state_pools,
    std::string layer_prefix, bool defer_memory_pools, LinearAttnBackendOptions linear_attention, QwenWeightRegistries *weights, std::int64_t max_prefill_tokens, std::int64_t verify_width,
    std::shared_ptr<NcclGroup> attention_group)
    : layer_index_(layer_index), hidden_size_(config.hidden_size),
      hc_count_(config.hc_count), attention_kind_(attention_kind),
      world_size_(group ? group->world_size()
                        : static_cast<std::int64_t>(devices.size())),
      devices_(devices) {
  if (layer_index < 0 || world_size_ <= 0 ||
      state_slots <= 0 || max_sequence_length <= 0) {
    throw std::invalid_argument("invalid Qwen decoder-layer configuration");
  }
  if (!state_pools.empty() && state_pools.size() != devices_.size()) {
    throw std::invalid_argument(
        "one Mamba state pool is required per local rank");
  }
  // QSA/GDN are built on the attention-TP group; the PLE table and the MoE stay
  // on the TP group.
  if (!attention_group) attention_group = group;
  if (attention_group && attention_group != group &&
      (!group || devices_.size() != 1 ||
       attention_group->devices() != group->devices() ||
       group->world_size() % attention_group->world_size() != 0))
    throw std::invalid_argument("Qwen4Exp attention TP must divide one process-rank TP group");
  // GDN and PLE state is indexed by recurrent slot (the state pool's
  // slots), attention by request slot.
  const std::int64_t recurrent_slots =
      state_pools.empty() ? state_slots : state_pools.front()->slot_count();
  const std::string layer =
      layer_prefix.empty()
          ? "model.language_model.layers." + std::to_string(layer_index) + "."
          : std::move(layer_prefix);
  std::vector<std::unique_ptr<QwenHyperConnection>> attention_hyperconnections;
  attention_hyperconnections.reserve(devices.size());
  for (int device_index : devices) {
    attention_hyperconnections.push_back(std::make_unique<QwenHyperConnection>(
        checkpoint, layer + "attn_hyper_connection.",
        at::Device(at::kCUDA, device_index), true, config.hc_count,
        config.hidden_size, config.hc_lowrank, config.rms_norm_eps, true,
        qwen_weight_registry(weights, device_index)));
  }
  std::vector<std::unique_ptr<QwenPleDecode>> ple;
  if (config.layer_has_ple(layer_index)) {
    ple.reserve(devices.size());
    for (int device_index : devices) {
      ple.push_back(std::make_unique<QwenPleDecode>(
          checkpoint, config, at::Device(at::kCUDA, device_index), recurrent_slots,
          layer_index, config.eos_token_id,
          state_pools.empty() ? nullptr : state_pools[ple.size()], true,
          defer_memory_pools,
          group && group->process_rank_mode() ? group : nullptr,
          qwen_weight_registry(weights, device_index), max_prefill_tokens));
    }
  }
  if (attention_kind_ == QwenAttentionKind::GatedDelta) {
    auto attention = std::make_unique<QwenTensorParallelGatedDelta>(
        checkpoint, config.gated_delta_config(), layer + "linear_attn.", artifacts.common_ops, devices,
        recurrent_slots, attention_group, false, state_pools, defer_memory_pools, linear_attention,
        weights);
    gated_delta_ = attention.get();
    layer_ = std::make_unique<Qwen4ExpLinearDecoderLayer>(std::move(attention));
  } else {
    auto attention = std::make_unique<QwenTensorParallelQsaAttention>(
        checkpoint, config, layer + "self_attn.", artifacts.qsa_indexer_module, devices,
        state_slots, max_sequence_length, attention_group, false,
        artifacts.flash_attention_ops, std::move(kv_pools),
        defer_memory_pools, layer_index, weights, verify_width);
    qsa_ = attention.get();
    layer_ = std::make_unique<Qwen4ExpAttentionDecoderLayer>(std::move(attention));
  }
  layer_->ple = std::move(ple);
  layer_->attention_hyperconnections = std::move(attention_hyperconnections);
  // ModelOpt NVFP4 exports keep the MTP draft experts in block FP8. The
  // draft's experts take the speculative MoE runner.
  const bool draft = layer.rfind("mtp.", 0) == 0;
  const QwenExpertQuantization expert_quantization =
      draft ? QwenExpertQuantization::Fp8Block128 : config.expert_quantization;
  // Preserve the inactive model's existing workspace; active MTP follows its
  // configured width, shared by the target and draft model constructors.
  layer_->mlp = std::make_unique<QwenMoeSublayer>(
      checkpoint, layer, config, artifacts.common_ops, std::move(devices),
      std::move(group), config.hc_count, config.hidden_size, config.hc_lowrank,
      config.rms_norm_eps, expert_quantization,
      verify_width > 1 ? verify_width : config.indexer_compress_ratio, weights,
      draft ? speculative_moe_runner_backend() : std::string{});
  // The attention combine's output is the MLP stage's mix input.
  if (layer_->attention_hyperconnections.size() == 1)
    layer_->attention_hyperconnections.front()->set_next_mix(
        &layer_->mlp->hyperconnection());
}

const QwenHyperConnection* QwenDecoderLayerDecode::attention_mix() const {
  return layer_->ple.empty() && layer_->attention_hyperconnections.size() == 1
             ? layer_->attention_hyperconnections.front().get()
             : nullptr;
}

void QwenDecoderLayerDecode::set_next_mix(const QwenHyperConnection* next) {
  layer_->mlp->hyperconnection().set_next_mix(next);
}

void QwenDecoderLayerDecode::register_memory_pools(
    std::span<const std::shared_ptr<PagedAttentionKvPool>> kv_pools,
    std::span<const std::shared_ptr<MambaStatePool>> state_pools) {
  if (qsa_)
    qsa_->register_kv_pools(kv_pools);
  if (gated_delta_)
    gated_delta_->bind_state_pools(state_pools);
  if (!layer_->ple.empty()) {
    if (state_pools.size() != layer_->ple.size())
      throw std::invalid_argument("one PLE state pool is required per local rank");
    for (std::size_t rank = 0; rank < layer_->ple.size(); ++rank)
      layer_->ple[rank]->bind_state_pool(state_pools[rank]);
  }
}

void QwenDecoderLayerDecode::bind_memory_pool_storage() {
  if (qsa_)
    qsa_->bind_kv_pool_storage();
}

void QwenDecoderLayerDecode::reset_state() {
  for (auto &rank : layer_->ple)
    rank->reset_state();
  if (gated_delta_)
    gated_delta_->reset_state();
  if (qsa_)
    qsa_->reset_state();
}

void QwenDecoderLayerDecode::prepare_sequence(
    std::int64_t state_slot, std::int64_t prefix_length,
    std::int64_t recurrent_state_slot) {
  if (recurrent_state_slot < 0)
    recurrent_state_slot = state_slot;
  for (auto &rank : layer_->ple)
    rank->prepare_sequence();
  if (gated_delta_) {
    gated_delta_->prepare_sequence(prefix_length > 0, recurrent_state_slot);
  }
  if (qsa_)
    qsa_->prepare_sequence(state_slot, prefix_length);
}

at::Tensor
QwenDecoderLayerDecode::prepare_ple_embedding(const at::Tensor &token_ids,
                                              const at::Tensor &state_indices) {
  if (layer_->ple.empty())
    return at::Tensor();
  return layer_->ple.front()->prepare_embedding(token_ids, state_indices);
}

at::Tensor
QwenDecoderLayerDecode::prepare_ple_embedding_device(const at::Tensor &token_ids,
                                                     const at::Tensor &state_indices) {
  if (layer_->ple.empty())
    return at::Tensor();
  return layer_->ple.front()->prepare_embedding_device(token_ids, state_indices);
}

at::Tensor
QwenDecoderLayerDecode::prepare_ple_embedding_token(std::int64_t token_id,
                                                    std::int64_t state_slot) {
  if (layer_->ple.empty())
    return at::Tensor();
  return layer_->ple.front()->prepare_embedding_token(token_id, state_slot);
}

void QwenDecoderLayerDecode::upload_ple_history(std::int64_t state_slot) {
  for (auto &rank : layer_->ple)
    rank->upload_history(state_slot);
}

void QwenDecoderLayerDecode::reserve_ple_verify_context(std::int64_t rows,
                                                        std::int64_t steps) {
  for (auto &rank : layer_->ple) rank->reserve_verify_context(rows, steps);
}

void QwenDecoderLayerDecode::write_ple_verify_context(const at::Tensor &state_slots,
                                                      const at::Tensor &tokens) {
  for (std::size_t rank = 0; rank < layer_->ple.size(); ++rank) {
    const at::Device device(at::kCUDA, devices_[rank]);
    layer_->ple[rank]->write_verify_context(state_slots.to(device, true),
                                            tokens.to(device, true));
  }
}

at::Tensor QwenDecoderLayerDecode::target_verify_ple_context(
    const at::Tensor &state_slots) {
  if (layer_->ple.empty())
    return at::Tensor();
  return layer_->ple.front()->target_verify_context(state_slots);
}

void QwenDecoderLayerDecode::advance_ple_history_device(
    const at::Tensor &state_slots, const at::Tensor &tokens,
    const at::Tensor &counts) {
  for (std::size_t rank = 0; rank < layer_->ple.size(); ++rank) {
    const at::Device device(at::kCUDA, devices_[rank]);
    layer_->ple[rank]->advance_history_device(state_slots.to(device, true),
                                       tokens.to(device, true),
                                       counts.to(device, true));
  }
}

void QwenDecoderLayerDecode::advance_ple_history(
    std::int64_t state_slot, std::span<const std::int64_t> tokens) {
  for (auto &rank : layer_->ple)
    rank->advance_history(state_slot, tokens);
}

QwenDecoderLayerOutput QwenDecoderLayerDecode::forward(
    const at::Tensor &branch_states, const at::Tensor &positions,
    const at::Tensor &state_indices, const at::Tensor &token_ids,
    const at::Tensor &prepared_ple_embedding) {
  std::vector<at::Tensor> branches;
  std::vector<at::Tensor> rank_positions;
  std::vector<at::Tensor> rank_states;
  branches.reserve(devices_.size());
  rank_positions.reserve(devices_.size());
  rank_states.reserve(devices_.size());
  for (int device_index : devices_) {
    const at::Device device(at::kCUDA, device_index);
    branches.push_back(branch_states.to(device));
    rank_positions.push_back(positions.to(device));
    rank_states.push_back(state_indices.to(device));
  }
  QwenDecoderLayerRanksOutput result = forward_ranks(
      branches, rank_positions, rank_states, token_ids, prepared_ple_embedding);
  return {
      std::move(result.branches.front()),
      std::move(result.attention_inputs.front()),
      std::move(result.attention_outputs.front()),
  };
}

QwenDecoderLayerRanksOutput QwenDecoderLayerDecode::forward_ranks(
    const std::vector<at::Tensor> &branch_states,
    const std::vector<at::Tensor> &positions,
    const std::vector<at::Tensor> &state_indices, const at::Tensor &token_ids,
    const at::Tensor &prepared_ple_embedding,
    const std::vector<QwenQsaDecodeGraphMetadata> *qsa_graph_metadata,
    const std::vector<at::Tensor> *recurrent_state_indices,
    const std::vector<at::Tensor> *reused_qsa_selected_tokens,
    const QwenDpRows *dp) {
  const std::vector<at::Tensor> &linear_states =
      recurrent_state_indices ? *recurrent_state_indices : state_indices;
  if (branch_states.size() != devices_.size() ||
      positions.size() != devices_.size() ||
      state_indices.size() != devices_.size() ||
      linear_states.size() != devices_.size()) {
    throw std::invalid_argument("one decoder-layer input is required per rank");
  }
  auto attention_sources = layer_->add_ple_decode(branch_states, linear_states, token_ids,
                                                  prepared_ple_embedding, dp);

  maybe_dump_stage(layer_index_, "attention_source", attention_sources.front());

  auto [attention_mix, attention_inputs] = layer_->attn_mix(attention_sources);
  maybe_dump_stage(layer_index_, "attention_input", attention_inputs.front());

  std::vector<at::Tensor> attention_outputs;
  if (attention_kind_ == QwenAttentionKind::GatedDelta) {
    attention_outputs =
        gated_delta_->forward_decode_ranks(attention_inputs, linear_states);
  } else {
    attention_outputs =
        qsa_->forward_ranks(attention_inputs, positions, state_indices,
                            qsa_graph_metadata, reused_qsa_selected_tokens)
            .outputs;
  }
  maybe_dump_stage(layer_index_, "attention_output", attention_outputs.front());

  auto after_attention = layer_->attn_combine(attention_outputs, attention_mix);
  maybe_dump_stage(layer_index_, "after_attention", after_attention.front());
  std::vector<at::Tensor> final_branches = layer_->mlp->forward_ranks(after_attention, dp);
  maybe_dump_stage(layer_index_, "final", final_branches.front());
  return {
      std::move(final_branches),
      std::move(attention_inputs),
      std::move(attention_outputs),
  };
}

void QwenDecoderLayerDecode::forward_idle(const QwenDpRows &dp) {
  if (devices_.size() != 1)
    throw std::logic_error("Qwen4Exp attention DP requires one process-rank device");
  // The PLE read joins its peers' lookup; the FFN boundary then gathers,
  // sums and scatters with no local rows.
  for (auto &rank : layer_->ple) rank->forward_idle(dp);
  layer_->mlp->forward_idle(dp);
}

std::vector<at::Tensor> QwenDecoderLayerDecode::qsa_selected_tokens() const {
  return qsa_ ? qsa_->last_selected_tokens() : std::vector<at::Tensor>{};
}

QwenDecoderLayerOutput QwenDecoderLayerDecode::forward_prefill(
    const at::Tensor &branch_states, const at::Tensor &positions,
    const at::Tensor &state_indices, const at::Tensor &token_ids) {
  if (branch_states.dim() != 2 || branch_states.size(0) <= 0 ||
      branch_states.size(1) != hc_count_ * hidden_size_ ||
      branch_states.scalar_type() != at::kBFloat16 || !qwen_valid_positions(positions) || positions.size(1) != branch_states.size(0) ||
      state_indices.dim() != 1 || state_indices.size(0) != 1) {
    throw std::invalid_argument("invalid decoder-layer prefill inputs");
  }
  auto attention_source = layer_->add_ple_extend(branch_states, token_ids, state_indices);
  const QwenHyperMixOutput attention_mix =
      layer_->attention_hyperconnections.front()->mix(attention_source);
  at::Tensor attention_output;
  if (attention_kind_ == QwenAttentionKind::GatedDelta) {
    attention_output =
        gated_delta_->forward_prefill(attention_mix.mixed, state_indices);
  } else {
    const std::int64_t state_slot =
        state_indices.to(at::kCPU).item<std::int32_t>();
    attention_output =
        qsa_->forward_prefill(attention_mix.mixed, positions, state_slot);
  }
  const at::Tensor after_attention =
      layer_->attention_hyperconnections.front()->combine(attention_output,
                                                   attention_mix.residuals);
  QwenMoeSublayerOutput mlp_output = layer_->mlp->forward(after_attention);
  return {
      std::move(mlp_output.branches),
      attention_mix.mixed,
      std::move(attention_output),
  };
}

std::optional<ChunkStateLayout> QwenDecoderLayerDecode::chunk_state_layout() const {
  if (!gated_delta_) return std::nullopt;
  return gated_delta_->chunk_state_layout();
}

QwenDecoderLayerRanksOutput QwenDecoderLayerDecode::forward_prefill_ranks(
    const std::vector<at::Tensor> &branch_states,
    const std::vector<at::Tensor> &positions,
    const std::vector<at::Tensor> &state_indices,
    const std::vector<at::Tensor> &token_ids, std::int64_t state_slot,
    const std::vector<at::Tensor> *recurrent_state_indices,
    std::int64_t recurrent_state_slot, const QwenExtendTrack *track,
    const std::vector<GatedDeltaExtendTrack> *gdn_tracks) {
  const std::vector<at::Tensor> &linear_states =
      recurrent_state_indices ? *recurrent_state_indices : state_indices;
  if (recurrent_state_slot < 0)
    recurrent_state_slot = state_slot;
  if (branch_states.size() != devices_.size() ||
      positions.size() != devices_.size() ||
      state_indices.size() != devices_.size() ||
      linear_states.size() != devices_.size() ||
      token_ids.size() != devices_.size()) {
    throw std::invalid_argument(
        "one decoder-layer prefill input is required per rank");
  }
  const std::int64_t tokens = branch_states.front().size(0);
  for (std::size_t rank = 0; rank < devices_.size(); ++rank) {
    const at::Device device(at::kCUDA, devices_[rank]);
    if (branch_states[rank].dim() != 2 || tokens <= 0 ||
        branch_states[rank].sizes() !=
            at::IntArrayRef({tokens, hc_count_ * hidden_size_}) ||
        branch_states[rank].scalar_type() != at::kBFloat16 ||
        branch_states[rank].device() != device ||
        !qwen_valid_positions(positions[rank], tokens) ||
        positions[rank].scalar_type() != at::kLong ||
        positions[rank].device() != device ||
        state_indices[rank].sizes() != at::IntArrayRef({1}) ||
        state_indices[rank].scalar_type() != at::kInt ||
        state_indices[rank].device() != device ||
        token_ids[rank].sizes() != at::IntArrayRef({tokens}) ||
        token_ids[rank].device() != device) {
      throw std::invalid_argument(
          "invalid rank-resident decoder prefill input");
    }
  }

  auto attention_sources = layer_->add_ple_extend(branch_states, token_ids, linear_states, track);

  auto [attention_mix, attention_inputs] = layer_->attn_mix(attention_sources);

  std::vector<at::Tensor> attention_outputs;
  if (attention_kind_ == QwenAttentionKind::GatedDelta) {
    attention_outputs = gated_delta_->forward_prefill_ranks(
        attention_inputs, linear_states, recurrent_state_slot, gdn_tracks);
  } else {
    attention_outputs =
        qsa_->forward_prefill_ranks(attention_inputs, positions, state_slot);
  }

  auto after_attention = layer_->attn_combine(attention_outputs, attention_mix);
  std::vector<at::Tensor> final_branches = layer_->mlp->forward_ranks(after_attention);
  return {
      std::move(final_branches),
      std::move(attention_inputs),
      std::move(attention_outputs),
  };
}

QwenDecoderLayerRanksOutput
QwenDecoderLayerDecode::forward_prefill_packed_ranks(
    const std::vector<at::Tensor> &branch_states,
    const std::vector<at::Tensor> &positions,
    const std::vector<at::Tensor> &state_indices,
    const std::vector<at::Tensor> &token_ids,
    const QwenPackedPrefillMetadata &metadata,
    const std::vector<at::Tensor> *recurrent_state_indices, const QwenDpRows *dp) {
  const std::vector<at::Tensor> &linear_states =
      recurrent_state_indices ? *recurrent_state_indices : state_indices;
  const std::size_t batch = metadata.sequence_lens.size();
  // Packed extend includes a single request.
  // Target and draft execution share this decoder-layer validation.
  if (batch == 0 || metadata.start_locs.size() != batch ||
      metadata.state_slots.size() != batch ||
      metadata.recurrent_state_slots.size() != batch ||
      branch_states.size() != devices_.size() ||
      positions.size() != devices_.size() ||
      state_indices.size() != devices_.size() ||
      linear_states.size() != devices_.size() ||
      token_ids.size() != devices_.size()) {
    throw std::invalid_argument("invalid packed decoder prefill metadata");
  }
  const std::int64_t tokens = branch_states.front().size(0);
  for (std::size_t rank = 0; rank < devices_.size(); ++rank) {
    const at::Device device(at::kCUDA, devices_[rank]);
    if (branch_states[rank].sizes() !=
            at::IntArrayRef({tokens, hc_count_ * hidden_size_}) ||
        branch_states[rank].scalar_type() != at::kBFloat16 ||
        branch_states[rank].device() != device ||
        !qwen_valid_positions(positions[rank], tokens) ||
        positions[rank].scalar_type() != at::kLong ||
        positions[rank].device() != device ||
        state_indices[rank].sizes() !=
            at::IntArrayRef({static_cast<std::int64_t>(batch)}) ||
        state_indices[rank].scalar_type() != at::kInt ||
        state_indices[rank].device() != device ||
        linear_states[rank].sizes() !=
            at::IntArrayRef({static_cast<std::int64_t>(batch)}) ||
        linear_states[rank].scalar_type() != at::kInt ||
        linear_states[rank].device() != device ||
        token_ids[rank].sizes() != at::IntArrayRef({tokens}) ||
        token_ids[rank].device() != device) {
      throw std::invalid_argument(
          "invalid rank-resident packed decoder prefill input");
    }
  }

  auto attention_sources = layer_->add_ple_packed_extend(branch_states, token_ids, linear_states,
                                                         metadata, dp);

  auto [attention_mix, attention_inputs] = layer_->attn_mix(attention_sources);

  std::vector<at::Tensor> attention_outputs;
  if (attention_kind_ == QwenAttentionKind::GatedDelta) {
    attention_outputs = gated_delta_->forward_prefill_packed_ranks(
        attention_inputs, linear_states, metadata.start_locs,
        metadata.sequence_lens, metadata.recurrent_state_slots, metadata.gdn_tracks);
  } else {
    attention_outputs = qsa_->forward_prefill_packed_ranks(
        attention_inputs, positions, metadata.start_locs,
        metadata.sequence_lens, metadata.state_slots,
        metadata.num_prefill_sequences);
  }

  auto after_attention = layer_->attn_combine(attention_outputs, attention_mix);
  std::vector<at::Tensor> final_branches = layer_->mlp->forward_ranks(after_attention, dp);
  return {
      std::move(final_branches),
      std::move(attention_inputs),
      std::move(attention_outputs),
  };
}

void QwenDecoderLayerDecode::release_prefill_bridges() {
  if (qsa_) qsa_->release_prefill_bridges();
}

void QwenDecoderLayerDecode::reserve_ple_prefill_workspace(std::int64_t tokens) {
  for (auto &ple : layer_->ple)
    if (ple) ple->reserve_prefill_workspace(tokens);
}

std::vector<at::Tensor> QwenDecoderLayerDecode::forward_breakable_prefill(
    const std::vector<at::Tensor> &branches,
    const std::vector<at::Tensor> &positions, const QwenPrefillBatch &batch) {
  if (branches.size() != devices_.size() || positions.size() != devices_.size())
    throw std::invalid_argument("breakable decoder requires one input per rank");
  auto sources = layer_->add_ple_breakable_extend(branches, batch);
  auto [mixed, inputs] = layer_->attn_mix(sources);
  const auto outputs = gated_delta_
      ? gated_delta_->forward_breakable_prefill(inputs, positions, batch)
      : qsa_->forward_breakable_prefill(inputs, positions, batch);
  auto combined = layer_->attn_combine(outputs, mixed);
  return layer_->mlp->forward_ranks(combined);
}

} // namespace qvac_grid
