#include "qvac_grid/models/qwen4_exp/qwen_text_model.h"
#include "qvac_grid/models/qwen4_exp/qwen_positions.h"
#include "qvac_grid/models/qwen4_exp/qwen_dp_rows.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/model_executor/forward_context.h"

#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <iostream>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include "qvac_grid/distributed/parallel_state.h"

#include <stdexcept>
#include <string>
#include <utility>

#include "qvac_grid/model_executor/multi_device_cuda_graph.h"

namespace qvac_grid {

void QwenTextModelDecode::load_weights(TorchCheckpoint &checkpoint) {
  qwen4_exp_load_weights(weight_parameters_, checkpoint);
}

namespace {

void maybe_dump_layer_state(std::int64_t layer, const at::Tensor &branches) {
  const char *path = std::getenv("QVAC_GRID_PARITY_DUMP");
  if (path == nullptr || *path == '\0' || branches.size(0) != 1)
    return;
  const at::Tensor values =
      branches.detach().to(at::kFloat).to(at::kCPU).flatten();
  const float *data = values.const_data_ptr<float>();
  const std::int64_t sample_count = std::min<std::int64_t>(16, values.numel());
  std::ofstream output(path, std::ios::app);
  output << std::setprecision(9) << "{\"layer\":" << layer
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

void QwenDecoderLayerDecode::prepare_target_verify_graph(
    std::int64_t token_width, std::int64_t max_requests) {
  if (gated_delta_)
    gated_delta_->prepare_graph_prefill(token_width, max_requests);
}

QwenDecoderLayerRanksOutput
QwenDecoderLayerDecode::forward_target_verify_graph_ranks(
    const std::vector<at::Tensor> &branch_states,
    const std::vector<at::Tensor> &positions,
    const std::vector<at::Tensor> &state_indices,
    const at::Tensor &token_ids,
    const at::Tensor &prepared_ple_embedding,
    const std::vector<at::Tensor> &recurrent_state_indices,
    const std::vector<QwenQsaDecodeGraphMetadata> *qsa_graph_metadata,
    const std::vector<at::Tensor> *qsa_row_state_indices,
    ForwardMode forward_mode, const QwenDpRows *dp) {
  if (branch_states.size() != devices_.size() ||
      positions.size() != devices_.size() ||
      state_indices.size() != devices_.size() ||
      recurrent_state_indices.size() != devices_.size() ||
      (qsa_graph_metadata != nullptr &&
       qsa_graph_metadata->size() != devices_.size()) ||
      (qsa_row_state_indices != nullptr &&
       qsa_row_state_indices->size() != devices_.size())) {
    throw std::invalid_argument(
        "one target-verify graph input is required per rank");
  }
  const std::int64_t tokens = branch_states.front().size(0);
  if (tokens <= 1) {
    throw std::invalid_argument("invalid target-verify graph width");
  }

  auto attention_sources = layer_->add_ple_verify(
      branch_states, token_ids, prepared_ple_embedding, recurrent_state_indices, dp);

  auto [attention_mix, attention_inputs] = layer_->attn_mix(attention_sources);

  std::vector<at::Tensor> attention_outputs;
  if (gated_delta_) {
    attention_outputs = gated_delta_->forward_prefill_graph_ranks(
        attention_inputs, recurrent_state_indices);
  } else {
    std::vector<at::Tensor> qsa_states;
    if (qsa_row_state_indices == nullptr) {
      qsa_states.reserve(devices_.size());
      for (const at::Tensor &state : state_indices)
        qsa_states.push_back(
            state.repeat_interleave(tokens / state.size(0)));
      qsa_row_state_indices = &qsa_states;
    }
    attention_outputs =
        qsa_->forward_ranks(attention_inputs, positions, *qsa_row_state_indices,
                            qsa_graph_metadata, nullptr, forward_mode)
            .outputs;
  }

  auto after_attention = layer_->attn_combine(attention_outputs, attention_mix);
  std::vector<at::Tensor> final_branches = layer_->mlp->forward_ranks(after_attention, dp);
  return {std::move(final_branches), std::move(attention_inputs),
          std::move(attention_outputs)};
}

QwenTextModelDecode::QwenTextModelDecode(
    TorchCheckpoint &checkpoint, const QwenModelConfig &config,
    const QwenKernelArtifacts &artifacts, std::vector<int> devices,
    std::int64_t state_slots, std::int64_t max_sequence_length,
    std::int64_t layer_limit,
    std::vector<std::shared_ptr<PagedAttentionKvPool>> kv_pools,
    std::vector<std::shared_ptr<MambaStatePool>> state_pools,
    std::shared_ptr<NcclGroup> group, bool defer_memory_pools, LinearAttnBackendOptions linear_attention,
    std::int64_t sequence_capacity, std::int64_t max_prefill_tokens, std::int64_t verify_width,
    QwenAttentionGroups attention_groups)
    : devices_(std::move(devices)), hc_count_(config.hc_count),
      hidden_size_(config.hidden_size) {
  if (state_slots <= 0) {
    throw std::invalid_argument("invalid Qwen4Exp text-model configuration");
  }
  if (!kv_pools.empty() && kv_pools.size() != devices_.size()) {
    throw std::invalid_argument("one paged KV pool is required per local rank");
  }
  if (!state_pools.empty() && state_pools.size() != devices_.size()) {
    throw std::invalid_argument(
        "one Mamba state pool is required per local rank");
  }
  group_ = group ? std::move(group) : get_tp_group();
  attention_group_ = attention_groups.attention ? attention_groups.attention : group_;
  config.validate_runtime_compatibility(group_->world_size(),
                                        max_sequence_length, layer_limit);
  // Check public context against the checkpoint before adding allocator
  // headroom for the two in-flight speculative windows and page rounding.
  if (sequence_capacity == 0) sequence_capacity = max_sequence_length;
  if (sequence_capacity < max_sequence_length)
    throw std::invalid_argument("sequence capacity is smaller than context length");
  std::vector<std::int64_t> full_layers;
  const auto attention_layer_count = layer_limit == 0 ? config.num_hidden_layers : layer_limit;
  for (std::int64_t id = 0; id < attention_layer_count; ++id)
    if (config.layer_uses_qsa(id)) full_layers.push_back(id);
  owned_attention_backend_ = make_qsa_attention_backend(std::move(full_layers), qsa_backend_);
  attention_backend_ = owned_attention_backend_.get();
  if (!kv_pools.empty() && !artifacts.qsa_indexer_module.empty()) {
    qsa_backend_->bind_pools(kv_pools, devices_);
  }
  conv_state_len_ = config.linear_conv_kernel_dim - 1;
  const std::int64_t layer_count =
      layer_limit == 0 ? config.num_hidden_layers : layer_limit;
  initialize_qwen_weight_registries(weight_parameters_, devices_);
  boundary_ = std::make_unique<QwenModelBoundary>(checkpoint, config, devices_,
                                                  group_, &weight_parameters_,
                                                  attention_groups.embedding,
                                                  attention_groups.head);
  layers_.reserve(layer_count);
  for (std::int64_t layer = 0; layer < layer_count; ++layer) {
    const QwenAttentionKind kind = config.layer_uses_qsa(layer)
                                       ? QwenAttentionKind::Qsa
                                       : QwenAttentionKind::GatedDelta;
    if (config.layer_has_ple(layer))
      ple_layer_index_ = layer;
    layers_.push_back(std::make_unique<QwenDecoderLayerDecode>(
        checkpoint, config, layer, kind, artifacts, devices_, state_slots,
        sequence_capacity, group_, kv_pools, state_pools, std::string{},
        defer_memory_pools, linear_attention, &weight_parameters_, max_prefill_tokens, verify_width,
        attention_group_));
  }
  // Each layer's output is read by the next layer's attention mix, or by the
  // final mixer after the last layer of the complete stack.
  if (devices_.size() == 1) {
    for (std::size_t index = 0; index < layers_.size(); ++index) {
      if (index + 1 < layers_.size())
        layers_[index]->set_next_mix(layers_[index + 1]->attention_mix());
      else if (layer_count == config.num_hidden_layers)
        layers_[index]->set_next_mix(boundary_->final_mixer());
    }
  }
  load_weights(checkpoint);
}

void QwenTextModelDecode::bind_memory_pools(
    std::span<const std::shared_ptr<PagedAttentionKvPool>> kv_pools,
    std::span<const std::shared_ptr<MambaStatePool>> state_pools) {
  if (kv_pools.size() != devices_.size() ||
      state_pools.size() != devices_.size())
    throw std::invalid_argument("Qwen4Exp memory-pool shard count mismatch");
  for (auto &layer : layers_)
    layer->register_memory_pools(kv_pools, state_pools);
  for (const auto &pool : kv_pools)
    pool->allocate_storage();
  for (auto &layer : layers_)
    layer->bind_memory_pool_storage();
  qsa_backend_->bind_pools(kv_pools, devices_);
}

void QwenTextModelDecode::reset_state() {
  for (auto &layer : layers_)
    layer->reset_state();
}

void QwenTextModelDecode::set_aux_capture_layers(std::span<const std::int64_t> layer_ids) {
  std::vector<bool> layers(layers_.size(), false);
  std::int64_t previous = -1;
  for (const auto id : layer_ids) {
    // The draft's contract captures completed outputs of earlier layers.
    if (id <= previous || id < 0 || id + 1 >= static_cast<std::int64_t>(layers_.size()))
      throw std::invalid_argument(
          "target_layer_ids must be unique, strictly increasing, and in [0, num_layers - 1)");
    layers[static_cast<std::size_t>(id)] = true;
    previous = id;
  }
  if (prefill_graph_runner_)
    throw std::logic_error("Qwen4Exp auxiliary captures must be set before graph capture");
  aux_capture_layers_ = std::move(layers);
  aux_capture_count_ = static_cast<std::int64_t>(layer_ids.size());
}

void QwenTextModelDecode::capture_aux(std::size_t layer, const at::Tensor &branches,
                                      bool graph_output) {
  if (aux_capture_count_ == 0 || !aux_capture_layers_[layer] || !(aux_active_ || graph_output))
    return;
  // The draft patch: hidden_states.unflatten(-1, (hc_count, hidden)).mean(-2).
  aux_captured_.push_back(branches.unflatten(-1, {hc_count_, hidden_size_}).mean(-2));
}

QwenTextModelDecode::AuxScope::AuxScope(QwenTextModelDecode &model) : model_(model) {
  model_.aux_captured_.clear();
  model_.aux_active_ = model_.aux_capture_count_ > 0;
}
QwenTextModelDecode::AuxScope::~AuxScope() {
  model_.aux_active_ = false;
  model_.aux_captured_.clear();
}

at::Tensor QwenTextModelDecode::take_aux() {
  if (!aux_active_) return {};
  auto captured = std::exchange(aux_captured_, {});
  if (static_cast<std::int64_t>(captured.size()) != aux_capture_count_)
    throw std::logic_error("Qwen4Exp forward did not produce every auxiliary capture");
  return at::cat(captured, -1);
}

void QwenTextModelDecode::prepare_sequence(std::int64_t state_slot,
                                           std::int64_t prefix_length,
                                           std::int64_t recurrent_state_slot) {
  for (auto &layer : layers_) {
    layer->prepare_sequence(state_slot, prefix_length, recurrent_state_slot);
  }
}

at::Tensor
QwenTextModelDecode::prepare_decode_ple(const at::Tensor &token_ids,
                                        const at::Tensor &state_indices) {
  if (ple_layer_index_ < 0)
    return at::Tensor();
  return layers_[ple_layer_index_]->prepare_ple_embedding(token_ids,
                                                          state_indices);
}

at::Tensor
QwenTextModelDecode::prepare_decode_ple_device(const at::Tensor &token_ids,
                                               const at::Tensor &state_indices) {
  if (ple_layer_index_ < 0)
    return at::Tensor();
  return layers_[ple_layer_index_]->prepare_ple_embedding_device(token_ids,
                                                                 state_indices);
}

at::Tensor
QwenTextModelDecode::prepare_decode_ple_token(std::int64_t token_id,
                                              std::int64_t state_slot) {
  if (ple_layer_index_ < 0)
    return at::Tensor();
  return layers_[ple_layer_index_]->prepare_ple_embedding_token(token_id,
                                                                 state_slot);
}

void QwenTextModelDecode::upload_ple_history(std::int64_t state_slot) {
  if (ple_layer_index_ >= 0)
    layers_[ple_layer_index_]->upload_ple_history(state_slot);
}

void QwenTextModelDecode::reserve_ple_verify_context(std::int64_t rows, std::int64_t steps) {
  if (ple_layer_index_ >= 0)
    layers_[ple_layer_index_]->reserve_ple_verify_context(rows, steps);
}

void QwenTextModelDecode::write_ple_verify_context(const at::Tensor &state_slots,
                                                   const at::Tensor &tokens) {
  if (ple_layer_index_ >= 0)
    layers_[ple_layer_index_]->write_ple_verify_context(state_slots, tokens);
}

at::Tensor
QwenTextModelDecode::target_verify_ple_context(const at::Tensor &state_slots) {
  if (ple_layer_index_ < 0)
    return at::Tensor();
  return layers_[ple_layer_index_]->target_verify_ple_context(state_slots);
}

void QwenTextModelDecode::advance_ple_history_device(
    const at::Tensor &state_slots, const at::Tensor &tokens,
    const at::Tensor &counts) {
  if (ple_layer_index_ >= 0)
    layers_[ple_layer_index_]->advance_ple_history_device(state_slots, tokens,
                                                          counts);
}

void QwenTextModelDecode::advance_ple_history(
    std::int64_t state_slot, std::span<const std::int64_t> tokens) {
  if (ple_layer_index_ >= 0)
    layers_[ple_layer_index_]->advance_ple_history(state_slot, tokens);
}

at::Tensor QwenTextModelDecode::run_layers(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &state_indices, const at::Tensor &prepared_ple_embedding,
    const at::Tensor &recurrent_state_indices, ForwardBatch* prepared_attention_batch,
    const QwenDpRows* dp) {
  ForwardContextScope attention_scope(ForwardContext{*attention_backend_});
  const at::Tensor &linear_states = recurrent_state_indices.defined()
                                        ? recurrent_state_indices
                                        : state_indices;
  const at::Tensor embedded = boundary_->embed(token_ids);
  std::vector<at::Tensor> branches;
  std::vector<at::Tensor> rank_positions;
  std::vector<at::Tensor> rank_states;
  std::vector<at::Tensor> rank_linear_states;
  branches.reserve(devices_.size());
  rank_positions.reserve(devices_.size());
  rank_states.reserve(devices_.size());
  rank_linear_states.reserve(devices_.size());
  for (int device_index : devices_) {
    const at::Device device(at::kCUDA, device_index);
    branches.push_back(embedded.to(device));
    rank_positions.push_back(positions.to(device));
    rank_states.push_back(state_indices.to(device));
    rank_linear_states.push_back(linear_states.to(device));
  }
  const std::vector<QwenQsaDecodeGraphMetadata> *qsa_graph_metadata = nullptr;
  // Decode graphs (the graph runner's warm-up takes this path too, in capture
  // mode) build the QSA metadata once per step with
  // launch_graph_metadata(mode=0), for every batch size, and all QSA layers
  // read it. Without the kernel package's paged-KV builders (component tests),
  // a single row falls back to the LibTorch metadata.
  const bool decode_graph_metadata = get_is_capture_mode() &&
      (qsa_backend_->has_paged_builders(devices_.size()) || token_ids.size(0) == 1);
  ForwardBatch attention_batch;
  if (prepared_attention_batch) {
    auto* metadata = dynamic_cast<QsaIndexerMetadata*>(
        qsa_backend_->get_indexer_metadata(0, *prepared_attention_batch));
    if (!metadata || metadata->ranks.size() != devices_.size())
      throw std::logic_error("QSA decode graph metadata was not prepared by its runner");
    qsa_graph_metadata = &metadata->ranks;
  } else if (decode_graph_metadata) {
    attention_batch.forward_mode = ForwardMode::DECODE;
    auto input = std::make_shared<QsaMetadataInput>();
    input->positions = rank_positions;
    input->request_indices = rank_states;
    attention_batch.spec_info = std::move(input);
    qsa_backend_->init_forward_metadata(attention_batch);
    qsa_graph_metadata = &dynamic_cast<QsaIndexerMetadata&>(
        *qsa_backend_->get_indexer_metadata(0, attention_batch)).ranks;
  }
  for (std::size_t index = 0; index < layers_.size(); ++index) {
    branches =
        layers_[index]
            ->forward_ranks(branches, rank_positions, rank_states, token_ids,
                            static_cast<std::int64_t>(index) == ple_layer_index_
                                ? prepared_ple_embedding
                                : at::Tensor(),
                            qsa_graph_metadata, &rank_linear_states, nullptr, dp)
            .branches;
    maybe_dump_layer_state(static_cast<std::int64_t>(index), branches.front());
  }
  return branches.front();
}

at::Tensor
QwenTextModelDecode::decode_logits(const at::Tensor &token_ids,
                                   const at::Tensor &positions,
                                   const at::Tensor &state_indices,
                                   const at::Tensor &recurrent_state_indices) {
  return decode_output(token_ids, positions, state_indices,
                       recurrent_state_indices)
      .logits;
}

QwenTextModelOutput
QwenTextModelDecode::decode_output(const at::Tensor &token_ids,
                                   const at::Tensor &positions,
                                   const at::Tensor &state_indices,
                                   const at::Tensor &recurrent_state_indices) {
  at::Tensor hidden = run_layers(token_ids, positions, state_indices,
                                 at::Tensor(), recurrent_state_indices);
  return {boundary_->logits(hidden), std::move(hidden)};
}

QwenTextModelOutput QwenTextModelDecode::decode_output_prepared(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &state_indices, const at::Tensor &prepared_ple_embedding,
    const at::Tensor &recurrent_state_indices) {
  at::Tensor hidden =
      run_layers(token_ids, positions, state_indices, prepared_ple_embedding,
                 recurrent_state_indices);
  return {boundary_->logits(hidden), std::move(hidden)};
}

void QwenTextModelDecode::prepare_target_verify_graph(
    std::int64_t token_width, std::int64_t max_requests) {
  for (auto &layer : layers_)
    layer->prepare_target_verify_graph(token_width, max_requests);
}

QwenTextModelOutput QwenTextModelDecode::target_verify_output_prepared(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &state_indices, const at::Tensor &prepared_ple_embedding,
    const at::Tensor &recurrent_state_indices,
    ForwardBatch& attention_batch, const QwenDpRows* dp) {
  ForwardContextScope attention_scope(ForwardContext{*attention_backend_});
  // state_indices.size(0) requests, each verifying the same number of
  // consecutive rows of token_ids.
  const std::int64_t tokens = token_ids.size(0);
  const std::int64_t requests =
      state_indices.dim() == 1 ? state_indices.size(0) : 0;
  if (token_ids.dim() != 1 || requests <= 0 || tokens <= requests ||
      tokens % requests != 0 || positions.dim() != 2 ||
      !qwen_valid_positions(positions, tokens) ||
      recurrent_state_indices.sizes() != at::IntArrayRef({requests})) {
    throw std::invalid_argument("invalid target-verify graph inputs");
  }
  // The same prepared forward serves capture and eager speculative batches.
  if (!get_is_capture_mode()) {
    throw std::logic_error(
        "target verify requires prepared speculative execution mode");
  }

  const AuxScope aux(*this);
  const at::Tensor embedded = boundary_->embed(token_ids);
  std::vector<at::Tensor> branches;
  std::vector<at::Tensor> rank_positions;
  std::vector<at::Tensor> rank_states;
  std::vector<at::Tensor> rank_recurrent_states;
  branches.reserve(devices_.size());
  rank_positions.reserve(devices_.size());
  rank_states.reserve(devices_.size());
  rank_recurrent_states.reserve(devices_.size());
  for (int device_index : devices_) {
    const at::Device device(at::kCUDA, device_index);
    branches.push_back(embedded.to(device));
    rank_positions.push_back(positions.to(device));
    rank_states.push_back(state_indices.to(device));
    rank_recurrent_states.push_back(recurrent_state_indices.to(device));
  }

  if (attention_batch.forward_mode != ForwardMode::TARGET_VERIFY)
    throw std::logic_error("target verify requires runner-prepared attention metadata");
  const auto* metadata = dynamic_cast<QsaIndexerMetadata*>(
      qsa_backend_->get_indexer_metadata(0, attention_batch));
  if (!metadata || metadata->ranks.size() != devices_.size() ||
      metadata->row_request_indices.size() != devices_.size())
    throw std::logic_error("target verify metadata was not prepared by its runner");
  const auto& target_qsa_metadata = metadata->ranks;
  const auto& target_qsa_states = metadata->row_request_indices;

  for (std::size_t index = 0; index < layers_.size(); ++index) {
    const bool layer_capture_diagnostic =
        std::getenv("QVAC_GRID_TARGET_VERIFY_CAPTURE_DIAGNOSTIC") != nullptr;
    if (layer_capture_diagnostic)
      std::cerr << "target_verify_layer begin=" << index << '\n';
    branches =
        layers_[index]
            ->forward_target_verify_graph_ranks(
                branches, rank_positions, rank_states, token_ids,
                static_cast<std::int64_t>(index) == ple_layer_index_
                    ? prepared_ple_embedding
                    : at::Tensor(),
                rank_recurrent_states, &target_qsa_metadata, &target_qsa_states,
                ForwardMode::TARGET_VERIFY, dp)
            .branches;
    capture_aux(index, branches.front());
    if (layer_capture_diagnostic)
      std::cerr << "target_verify_layer done=" << index << '\n';
    if (layer_capture_diagnostic) {
      for (int device_index : devices_) {
        const cudaError_t selected = cudaSetDevice(device_index);
        const cudaError_t pending =
            selected == cudaSuccess ? cudaPeekAtLastError() : selected;
        if (pending != cudaSuccess) {
          throw std::runtime_error("target-verify capture failed after layer " +
                                   std::to_string(index) + " on device " +
                                   std::to_string(device_index) + ": " +
                                   cudaGetErrorString(pending));
        }
        // The eager warm-up reports no capture; only an invalidated
        // capture is a failure.
        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        const cudaError_t capture_query = cudaStreamIsCapturing(
            c10::cuda::getCurrentCUDAStream(device_index).stream(),
            &capture_status);
        if (capture_query != cudaSuccess ||
            capture_status == cudaStreamCaptureStatusInvalidated) {
          throw std::runtime_error(
              "target-verify capture invalidated after layer " +
              std::to_string(index) + " on device " +
              std::to_string(device_index) + ": " +
              cudaGetErrorString(capture_query) +
              " status=" + std::to_string(static_cast<int>(capture_status)));
        }
      }
      (void)cudaSetDevice(devices_.front());
    }
  }
  at::Tensor hidden = branches.front();
  // Under attention DP every verify row is a logits row (TARGET_VERIFY's
  // global_num_tokens_for_logprob); the head exchange returns this shard's.
  at::Tensor logits = dp ? boundary_->dp_logits(hidden, *dp) : boundary_->logits(hidden);
  if (std::getenv("QVAC_GRID_TARGET_VERIFY_CAPTURE_DIAGNOSTIC") != nullptr) {
    for (int device_index : devices_) {
      (void)cudaSetDevice(device_index);
      cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
      const cudaError_t capture_query = cudaStreamIsCapturing(
          c10::cuda::getCurrentCUDAStream(device_index).stream(),
          &capture_status);
      if (capture_query != cudaSuccess ||
          capture_status == cudaStreamCaptureStatusInvalidated) {
        throw std::runtime_error(
            "target-verify capture invalidated by logits on device " +
            std::to_string(device_index) + ": " +
            cudaGetErrorString(capture_query) +
            " status=" + std::to_string(static_cast<int>(capture_status)));
      }
    }
    (void)cudaSetDevice(devices_.front());
  }
  return {std::move(logits), std::move(hidden), take_aux()};
}

at::Tensor QwenTextModelDecode::decode_logits_prepared(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &state_indices, const at::Tensor &prepared_ple_embedding,
    const at::Tensor &recurrent_state_indices, ForwardBatch* attention_batch,
    const QwenDpRows* dp) {
  const at::Tensor hidden = run_layers(token_ids, positions, state_indices,
                                       prepared_ple_embedding, recurrent_state_indices,
                                       attention_batch, dp);
  return dp ? boundary_->dp_logits(hidden, *dp) : boundary_->logits(hidden);
}

void QwenTextModelDecode::forward_idle(const QwenDpRows &dp) {
  // No local rows: attention and the embedding are skipped (their groups
  // are this shard's own); the TP-wide exchanges run as on the peers.
  for (auto &layer : layers_) layer->forward_idle(dp);
  boundary_->dp_logits_idle(dp);
}

CudaGraphInit::Prefill QwenTextModelDecode::prefill_graph_init(
    std::vector<std::int64_t> buckets, std::int64_t max_live_tokens,
    c10::MempoolId_t pool) {
  if (prefill_graph_runner_)
    throw std::logic_error("Qwen4Exp prefill graphs were already configured");
  // Every captured bucket must fit the persistent PLE prefill workspace.
  if (!buckets.empty())
    for (auto &layer : layers_)
      layer->reserve_ple_prefill_workspace(buckets.back());
  CudaGraphInit::Prefill init;
  init.token_buckets = std::move(buckets);
  init.max_capture_tokens = max_live_tokens;
  init.breakable = true;
  init.breakable_pool = pool;
  init.capture_barrier = [this] { if (group_) group_->barrier(); };
  init.model = this;
  init.on_built = [this](PrefillCudaGraphRunner& runner) { prefill_graph_runner_ = &runner; };
  return init;
}

void QwenTextModelDecode::release_prefill_graphs() {
  prefill_graph_runner_ = nullptr;
  prefill_graph_tokens_ = 0;
  prefill_batch_ = {};
  for (auto &layer : layers_) layer->release_prefill_bridges();
}

void QwenTextModelDecode::capture_prefill_shape(std::int64_t padded, std::int64_t live) {
  const auto options = at::TensorOptions().device(at::Device(at::kCUDA, devices_.front()));
  const auto ids = at::zeros({live}, options.dtype(at::kLong));
  const auto positions = at::arange(live, ids.options()).unsqueeze(0).repeat({3, 1});
  const auto states = at::zeros({1}, options.dtype(at::kInt));
  QwenPackedPrefillMetadata metadata;
  metadata.start_locs = {0};
  metadata.sequence_lens = {static_cast<std::int32_t>(live)};
  metadata.state_slots = metadata.recurrent_state_slots = {0};
  metadata.num_prefill_sequences = 1;
  (void)run_breakable_prefill(ids, positions, states, states, metadata, padded, true);
}

void QwenTextModelDecode::finish_prefill_capture() {
  reset_state();
  prefill_batch_ = {};
}

at::Tensor QwenTextModelDecode::run_breakable_prefill(
    const at::Tensor &ids, const at::Tensor &positions,
    const at::Tensor &states, const at::Tensor &recurrent_states,
    const QwenPackedPrefillMetadata &metadata, std::int64_t padded,
    bool capture_scratch) {
  ForwardContextScope attention_scope(ForwardContext{*attention_backend_});
  auto &batch = prefill_batch_;
  batch = {};
  batch.gdn_extend_plans.resize(devices_.size());
  batch.ngram_plans.resize(devices_.size());
  batch.qsa_extend_plans.resize(devices_.size());
  batch.num_tokens = ids.numel();
  batch.metadata = metadata;
  batch.metadata.track = nullptr;
  batch.metadata.gdn_tracks = nullptr;
  batch.capture_scratch = capture_scratch;
  batch.track = std::exchange(extend_track_, std::nullopt);
  if (batch.track && batch.track->any())
    batch.gdn_tracks = gdn_extend_tracks(*batch.track,
        std::vector<std::int64_t>(metadata.sequence_lens.begin(), metadata.sequence_lens.end()),
        metadata.recurrent_state_slots);
  auto padded_ids = at::zeros({padded}, ids.options());
  padded_ids.narrow(0, 0, batch.num_tokens).copy_(ids);
  BreakableCudaGraph::Tensors inputs{padded_ids};
  for (int device_index : devices_) {
    const at::Device device(at::kCUDA, device_index);
    batch.positions.push_back(positions.to(device));
    batch.token_ids.push_back(ids.to(device));
    batch.states.push_back(states.to(device));
    batch.recurrent_states.push_back(recurrent_states.to(device));
    // The captured graph reads the M-RoPE axes; text rows (the only rows a
    // replay serves) carry their sequence position on every axis.
    auto p = at::zeros({kQwenRopeAxes, padded}, positions.options().device(device));
    p.narrow(1, 0, batch.num_tokens).copy_(qwen_rope_positions(batch.positions.back()));
    inputs.push_back(p);
  }
  const auto result = prefill_graph_runner_->run_breakable(inputs, [this](const auto &stable) {
    // Startup warmups replay only the reserved row. Reset their scratch state
    // on each warmup/capture; ordinary replays retain the live request state.
    BreakableCudaGraph::eager({}, [this](const auto &) {
      if (prefill_batch_.capture_scratch) reset_state();
      return BreakableCudaGraph::Tensors{};
    });
    auto branches = begin_prefill_layers(stable[0]);
    const std::vector<at::Tensor> rank_positions(stable.begin() + 1, stable.end());
    for (std::size_t index = 0; index < layers_.size(); ++index) {
      branches = layers_[index]->forward_breakable_prefill(branches, rank_positions, prefill_batch_);
      capture_aux(index, branches.front(), /*graph_output=*/true);
    }
    // DFLASH captures are graph outputs of the captured prefill.
    BreakableCudaGraph::Tensors outputs{branches.front()};
    for (auto &captured : std::exchange(aux_captured_, {})) outputs.push_back(std::move(captured));
    return outputs;
  }, [this](const auto &capture) {
    auto collectives = group_->graph_capture();
    capture();
    collectives.finish();
  });
  if (!capture_scratch && std::getenv("QVAC_GRID_PREFILL_GRAPH_TRACE"))
    std::cerr << "prefill_graph target tokens=" << batch.num_tokens
              << " padded=" << padded << " replay=" << prefill_graph_runner_->breakable_replays() << '\n';
  if (aux_capture_count_ > 0 &&
      static_cast<std::int64_t>(result.size()) != aux_capture_count_ + 1)
    throw std::logic_error("Qwen4Exp prefill graph lacks its auxiliary outputs");
  if (aux_active_) {
    aux_captured_.clear();
    for (std::size_t index = 1; index < result.size(); ++index)
      aux_captured_.push_back(result[index].narrow(0, 0, batch.num_tokens));
  }
  return result[0].narrow(0, 0, batch.num_tokens);
}

at::Tensor QwenTextModelDecode::run_layers_prefill(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &state_indices,
    const at::Tensor &recurrent_state_indices,
    const at::Tensor &host_input_ids) {
  ForwardContextScope attention_scope(ForwardContext{*attention_backend_});
  if (token_ids.dim() != 1 || token_ids.size(0) <= 0 || !qwen_valid_positions(positions) || positions.size(1) != token_ids.size(0) ||
      state_indices.dim() != 1 || state_indices.size(0) != 1) {
    throw std::invalid_argument("invalid text-model prefill inputs");
  }
  if (prefill_graph_tokens_ > 0 && !prefill_input_embeds_.defined()) {
    const auto padded = prefill_graph_tokens_;
    if (padded > 0) {
      const auto &linear = recurrent_state_indices.defined()
          ? recurrent_state_indices : state_indices;
      QwenPackedPrefillMetadata metadata;
      metadata.host_input_ids = host_input_ids;
      metadata.start_locs = {0};
      metadata.sequence_lens = {static_cast<std::int32_t>(token_ids.numel())};
      metadata.state_slots = {state_indices.to(at::kCPU).item<std::int32_t>()};
      metadata.recurrent_state_slots = {linear.to(at::kCPU).item<std::int32_t>()};
      metadata.num_prefill_sequences = 1;
      return run_breakable_prefill(token_ids, positions, state_indices,
                                  linear, metadata, padded);
    }
  }
  std::vector<at::Tensor> branches = begin_prefill_layers(token_ids);
  std::optional<QwenExtendTrack> track = std::exchange(extend_track_, std::nullopt);
  if (track && track->any()) {
    // The single-row run with this extend's checkpoint: the layer-range
    // loop with the track passed to every layer.
    const at::Tensor &linear_states =
        recurrent_state_indices.defined() ? recurrent_state_indices : state_indices;
    const std::int64_t state_slot = state_indices.to(at::kCPU).item<std::int32_t>();
    const std::int64_t recurrent_slot = linear_states.to(at::kCPU).item<std::int32_t>();
    const std::vector<GatedDeltaExtendTrack> gdn_tracks =
        gdn_extend_tracks(*track, {token_ids.size(0)}, {recurrent_slot});
    std::vector<at::Tensor> rank_positions, rank_states, rank_linear_states, rank_token_ids;
    for (int device_index : devices_) {
      const at::Device device(at::kCUDA, device_index);
      rank_positions.push_back(positions.to(device));
      rank_states.push_back(state_indices.to(device));
      rank_linear_states.push_back(linear_states.to(device));
      rank_token_ids.push_back(token_ids.to(device));
    }
    for (std::size_t index = 0; index < layers_.size(); ++index) {
      branches = layers_[index]
                     ->forward_prefill_ranks(branches, rank_positions, rank_states,
                                             rank_token_ids, state_slot, &rank_linear_states,
                                             recurrent_slot, &*track, &gdn_tracks)
                     .branches;
      capture_aux(index, branches.front());
    }
    return branches.front();
  }
  advance_prefill_layers(branches, token_ids, positions, state_indices, 0,
                         layers_.size(), recurrent_state_indices);
  return branches.front();
}

std::vector<GatedDeltaExtendTrack> QwenTextModelDecode::gdn_extend_tracks(
    const QwenExtendTrack &track, const std::vector<std::int64_t> &extend_lens,
    const std::vector<std::int64_t> &working_slots) const {
  if (track.slots.size() != extend_lens.size() ||
      track.track_lengths.size() != extend_lens.size()) {
    throw std::invalid_argument("extend track does not match the prefill rows");
  }
  std::optional<ChunkStateLayout> layout;
  for (const auto &layer : layers_) {
    if ((layout = layer->chunk_state_layout())) break;
  }
  std::vector<GatedDeltaExtendTrack> tracks;
  if (!layout) return tracks;
  std::vector<std::int64_t> track_seqlens;
  for (std::size_t row = 0; row < extend_lens.size(); ++row)
    track_seqlens.push_back(track.slots[row] >= 0 ? track.track_lengths[row] : -1);
  for (int device_index : devices_) {
    tracks.push_back(make_gated_delta_extend_track(
        extend_lens, std::vector<std::int64_t>(extend_lens.size(), 0), track_seqlens,
        track.slots, working_slots, conv_state_len_, track.chunk_size, *layout,
        at::Device(at::kCUDA, device_index)));
  }
  return tracks;
}

at::Tensor QwenTextModelDecode::run_layers_prefill_packed(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &state_indices, const at::Tensor &recurrent_state_indices,
    const QwenPackedPrefillMetadata &metadata, const QwenDpRows *dp) {
  ForwardContextScope attention_scope(ForwardContext{*attention_backend_});
  const std::int64_t batch =
      static_cast<std::int64_t>(metadata.sequence_lens.size());
  if (batch <= 0 || token_ids.dim() != 1 || token_ids.size(0) <= 0 ||
      !qwen_valid_positions(positions, token_ids.size(0)) ||
      state_indices.sizes() != at::IntArrayRef({batch}) ||
      recurrent_state_indices.sizes() != at::IntArrayRef({batch}) ||
      metadata.start_locs.size() != static_cast<std::size_t>(batch) ||
      metadata.state_slots.size() != static_cast<std::size_t>(batch) ||
      metadata.recurrent_state_slots.size() !=
          static_cast<std::size_t>(batch)) {
    throw std::invalid_argument("invalid text-model packed prefill inputs");
  }
  if (prefill_graph_tokens_ > 0 && dp)
    throw std::logic_error("Qwen4Exp prefill graphs under attention DP are not implemented");
  if (prefill_graph_tokens_ > 0 && !prefill_input_embeds_.defined() &&
      (metadata.num_prefill_sequences < 0 || metadata.num_prefill_sequences == batch)) {
    const auto padded = prefill_graph_tokens_;
    if (padded > 0)
      return run_breakable_prefill(token_ids, positions, state_indices,
                                  recurrent_state_indices, metadata, padded);
  }
  std::vector<at::Tensor> branches = begin_prefill_layers(token_ids);
  std::optional<QwenExtendTrack> track = std::exchange(extend_track_, std::nullopt);
  std::vector<GatedDeltaExtendTrack> gdn_tracks;
  QwenPackedPrefillMetadata tracked_metadata = metadata;
  if (track && track->any()) {
    gdn_tracks = gdn_extend_tracks(
        *track,
        std::vector<std::int64_t>(metadata.sequence_lens.begin(), metadata.sequence_lens.end()),
        metadata.recurrent_state_slots);
    tracked_metadata.track = &*track;
    tracked_metadata.gdn_tracks = gdn_tracks.empty() ? nullptr : &gdn_tracks;
  }
  std::vector<at::Tensor> rank_positions;
  std::vector<at::Tensor> rank_states;
  std::vector<at::Tensor> rank_linear_states;
  std::vector<at::Tensor> rank_token_ids;
  rank_positions.reserve(devices_.size());
  rank_states.reserve(devices_.size());
  rank_linear_states.reserve(devices_.size());
  rank_token_ids.reserve(devices_.size());
  for (int device_index : devices_) {
    const at::Device device(at::kCUDA, device_index);
    rank_positions.push_back(positions.to(device));
    rank_states.push_back(state_indices.to(device));
    rank_linear_states.push_back(recurrent_state_indices.to(device));
    rank_token_ids.push_back(token_ids.to(device));
  }
  for (std::size_t index = 0; index < layers_.size(); ++index) {
    branches = layers_[index]
                   ->forward_prefill_packed_ranks(branches, rank_positions,
                                                  rank_states, rank_token_ids,
                                                  tracked_metadata, &rank_linear_states, dp)
                   .branches;
    capture_aux(index, branches.front());
  }
  return branches.front();
}

std::vector<at::Tensor>
QwenTextModelDecode::begin_prefill_layers(const at::Tensor &token_ids) {
  if (token_ids.dim() != 1 || token_ids.size(0) <= 0) {
    throw std::invalid_argument("invalid text-model prefill token IDs");
  }
  const at::Tensor supplied = std::exchange(prefill_input_embeds_, at::Tensor());
  if (supplied.defined() &&
      (supplied.dim() != 2 || supplied.size(0) != token_ids.size(0) ||
       supplied.size(1) != hidden_size_ || supplied.scalar_type() != at::kBFloat16 ||
       supplied.device() != at::Device(at::kCUDA, devices_.front())))
    throw std::invalid_argument("prefill input embeddings must be [tokens, hidden] BF16 on rank 0");
  // Every hyper-connection branch starts from the token's embedding.
  const at::Tensor embedded =
      supplied.defined() ? supplied.repeat({1, hc_count_}) : boundary_->embed(token_ids);
  std::vector<at::Tensor> branches;
  branches.reserve(devices_.size());
  for (int device_index : devices_) {
    branches.push_back(embedded.to(at::Device(at::kCUDA, device_index)));
  }
  return branches;
}

void QwenTextModelDecode::advance_prefill_layers(
    std::vector<at::Tensor> &branches, const at::Tensor &token_ids,
    const at::Tensor &positions, const at::Tensor &state_indices,
    std::int64_t begin_layer, std::int64_t end_layer,
    const at::Tensor &recurrent_state_indices) {
  ForwardContextScope attention_scope(ForwardContext{*attention_backend_});
  const at::Tensor &linear_states = recurrent_state_indices.defined()
                                        ? recurrent_state_indices
                                        : state_indices;
  if (branches.size() != devices_.size() || token_ids.dim() != 1 ||
      token_ids.size(0) <= 0 || !qwen_valid_positions(positions) || positions.size(1) != token_ids.size(0) ||
      state_indices.dim() != 1 || state_indices.size(0) != 1 ||
      begin_layer < 0 || end_layer < begin_layer ||
      end_layer > static_cast<std::int64_t>(layers_.size())) {
    throw std::invalid_argument("invalid text-model prefill layer range");
  }
  const std::int64_t state_slot =
      state_indices.to(at::kCPU).item<std::int32_t>();
  const std::int64_t recurrent_state_slot =
      linear_states.to(at::kCPU).item<std::int32_t>();
  std::vector<at::Tensor> rank_positions;
  std::vector<at::Tensor> rank_states;
  std::vector<at::Tensor> rank_linear_states;
  std::vector<at::Tensor> rank_token_ids;
  rank_positions.reserve(devices_.size());
  rank_states.reserve(devices_.size());
  rank_linear_states.reserve(devices_.size());
  rank_token_ids.reserve(devices_.size());
  for (int device_index : devices_) {
    const at::Device device(at::kCUDA, device_index);
    rank_positions.push_back(positions.to(device));
    rank_states.push_back(state_indices.to(device));
    rank_linear_states.push_back(linear_states.to(device));
    rank_token_ids.push_back(token_ids.to(device));
  }
  for (std::int64_t layer = begin_layer; layer < end_layer; ++layer) {
    branches = layers_[layer]
                   ->forward_prefill_ranks(
                       branches, rank_positions, rank_states, rank_token_ids,
                       state_slot, &rank_linear_states, recurrent_state_slot)
                   .branches;
    capture_aux(static_cast<std::size_t>(layer), branches.front());
  }
}

at::Tensor QwenTextModelDecode::prefill_logits_from_branches(
    const std::vector<at::Tensor> &branches, bool all_tokens) {
  if (branches.size() != devices_.size() || branches.empty() ||
      branches.front().dim() < 1 || branches.front().size(0) <= 0) {
    throw std::invalid_argument("invalid text-model prefill branches");
  }
  return all_tokens ? boundary_->logits(branches.front())
                    : boundary_->prefill_logits(branches.front());
}

at::Tensor
QwenTextModelDecode::prefill_logits(const at::Tensor &token_ids,
                                    const at::Tensor &positions,
                                    const at::Tensor &state_indices,
                                    const at::Tensor &recurrent_state_indices,
                                    const at::Tensor &host_input_ids) {
  const at::Tensor branches = run_layers_prefill(
      token_ids, positions, state_indices, recurrent_state_indices, host_input_ids);
  return boundary_->prefill_logits(branches);
}

at::Tensor QwenTextModelDecode::prefill_all_logits(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &state_indices,
    const at::Tensor &recurrent_state_indices) {
  return boundary_->logits(run_layers_prefill(
      token_ids, positions, state_indices, recurrent_state_indices));
}

QwenTextModelOutput QwenTextModelDecode::prefill_output(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &state_indices, bool all_logits,
    const at::Tensor &recurrent_state_indices,
    const at::Tensor &host_input_ids) {
  const AuxScope aux(*this);
  at::Tensor hidden = run_layers_prefill(token_ids, positions, state_indices,
                                         recurrent_state_indices, host_input_ids);
  at::Tensor logits = all_logits ? boundary_->logits(hidden)
                                 : boundary_->prefill_logits(hidden);
  return {std::move(logits), std::move(hidden), take_aux()};
}

at::Tensor
QwenTextModelDecode::embed_tokens(const at::Tensor &token_ids) const {
  return boundary_->embed(token_ids);
}

at::Tensor
QwenTextModelDecode::embed_base_tokens(const at::Tensor &token_ids) const {
  return boundary_->embed_base(token_ids);
}

at::Tensor
QwenTextModelDecode::head_logits(const at::Tensor &hidden_states) const {
  return boundary_->head_logits(hidden_states);
}

at::Tensor QwenTextModelDecode::dp_head_logits(const at::Tensor &hidden_states,
                                               const QwenDpRows &dp) const {
  return boundary_->dp_head_logits(hidden_states, dp);
}

at::Tensor QwenTextModelDecode::prefill_packed_logits(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &state_indices, const at::Tensor &recurrent_state_indices,
    const QwenPackedPrefillMetadata &metadata,
    const at::Tensor &extend_seq_lens, const QwenDpRows *dp) {
  const at::Tensor branches = run_layers_prefill_packed(
      token_ids, positions, state_indices, recurrent_state_indices, metadata, dp);
  return dp ? boundary_->dp_logits(branches, *dp, extend_seq_lens)
            : boundary_->prefill_logits(branches, extend_seq_lens);
}

QwenTextModelOutput QwenTextModelDecode::prefill_packed_output(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &state_indices,
    const at::Tensor &recurrent_state_indices,
    const QwenPackedPrefillMetadata &metadata,
    const at::Tensor &extend_seq_lens, const QwenDpRows *dp) {
  const AuxScope aux(*this);
  at::Tensor hidden = run_layers_prefill_packed(
      token_ids, positions, state_indices, recurrent_state_indices, metadata, dp);
  auto logits = dp ? boundary_->dp_logits(hidden, *dp, extend_seq_lens)
                   : boundary_->prefill_logits(hidden, extend_seq_lens);
  return {std::move(logits), std::move(hidden), take_aux()};
}

void QwenTextModelDecode::advance_prefill(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &state_indices,
    const at::Tensor &recurrent_state_indices) {
  (void)run_layers_prefill(token_ids, positions, state_indices,
                           recurrent_state_indices);
}

void QwenTextModelDecode::advance(const at::Tensor &token_ids,
                                  const at::Tensor &positions,
                                  const at::Tensor &state_indices,
                                  const at::Tensor &recurrent_state_indices) {
  (void)run_layers(token_ids, positions, state_indices, at::Tensor(),
                   recurrent_state_indices);
}

at::Tensor
QwenTextModelDecode::decode_greedy(const at::Tensor &token_ids,
                                   const at::Tensor &positions,
                                   const at::Tensor &state_indices,
                                   const at::Tensor &recurrent_state_indices) {
  return std::get<1>(decode_logits(token_ids, positions, state_indices,
                                   recurrent_state_indices)
                         .max(-1));
}

at::Tensor QwenTextModelDecode::decode_greedy_prepared(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &state_indices, const at::Tensor &prepared_ple_embedding,
    const at::Tensor &recurrent_state_indices) {
  return std::get<1>(decode_logits_prepared(token_ids, positions, state_indices,
                                            prepared_ple_embedding,
                                            recurrent_state_indices)
                         .max(-1));
}

std::int64_t QwenTextModelDecode::layer_count() const { return layers_.size(); }

} // namespace qvac_grid
