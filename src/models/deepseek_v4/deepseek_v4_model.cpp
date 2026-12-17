#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"
#include "qvac_grid/layers/norm/rms_norm.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model.h"
#include "qvac_grid/model_executor/debug_tensor_dump.h"

#include <ATen/Functions.h>
#include "qvac_grid/layers/logits_processor.h"
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace qvac_grid {
namespace {

// AuxHiddenStatePacker with mhc_stream_mean (79e5c4bb9): each captured
// layer's stream mean is written straight into its slot of one
// [tokens, captures * hidden] buffer, in capture order.
class DsparkHiddenPacker {
 public:
  DsparkHiddenPacker(DeepseekAotOps& ops, const DeepseekV4ModelConfig& config,
                     std::size_t layers, bool enabled)
      : ops_(&ops), config_(&config), enabled_(enabled) {
    if (!enabled_) return;
    for (const std::int64_t layer : config.dspark_target_layer_ids)
      captures_ += layer >= 0 && static_cast<std::size_t>(layer) < layers ? 1 : 0;
  }

  [[nodiscard]] bool wants(std::size_t layer) const {
    return enabled_ &&
        std::find(config_->dspark_target_layer_ids.begin(),
                  config_->dspark_target_layer_ids.end(),
                  static_cast<std::int64_t>(layer)) !=
        config_->dspark_target_layer_ids.end();
  }

  void capture(const at::Tensor& streams) {
    const std::int64_t hidden = streams.size(2);
    if (!buffer_.defined())
      buffer_ = at::empty({streams.size(0), captures_ * hidden}, streams.options());
    ops_->mhc_stream_mean(streams, buffer_.narrow(1, next_ * hidden, hidden));
    ++next_;
  }

  [[nodiscard]] at::Tensor take() {
    if (buffer_.defined() && next_ != captures_)
      throw std::logic_error("DSpark target hidden captures are incomplete");
    return std::move(buffer_);
  }

 private:
  DeepseekAotOps* ops_;
  const DeepseekV4ModelConfig* config_;
  bool enabled_;
  std::int64_t captures_ = 0;
  std::int64_t next_ = 0;
  at::Tensor buffer_;
};

}  // namespace

DeepseekV4ForCausalLM::DeepseekV4ForCausalLM(
    DeepseekV4Weights& weights,
    const DeepseekV4ModelConfig& config,
    DeepseekAotOps& ops,
    DeepGemmAot& deep_gemm,
    FlashMlaAot& flash_mla,
    std::int64_t tensor_parallel_rank,
    std::int64_t tensor_parallel_size,
    std::int64_t layer_limit,
    bool capture_dspark_hidden)
    : config_(&config),
      ops_(&ops),
      rank_(tensor_parallel_rank),
      world_size_(tensor_parallel_size),
      capture_dspark_hidden_(capture_dspark_hidden) {
  config.validate_tensor_parallel(world_size_);
  if (rank_ < 0 || rank_ >= world_size_ || layer_limit < 0 ||
      layer_limit > config.num_hidden_layers) {
    throw std::invalid_argument("invalid DeepSeek model topology");
  }
  const std::int64_t layer_count =
      layer_limit == 0 ? config.num_hidden_layers : layer_limit;
  // Under attention DP the embedding is replicated; the LM head moves to
  // attention TP only with --enable-dp-lm-head.
  const DeepseekV4AttentionParallel& attention = weights.attention_parallel();
  dp_attention_ = attention.dp_attention();
  VocabParallelOptions vocab_options{.prefix = "model.embed_tokens",
      .device = weights.device(), .tp_group = {rank_, world_size_},
      .kernels = &deep_gemm.kernels(), .enable_tp = !dp_attention_};
  embedding_ = std::make_unique<VocabParallelEmbedding>(config.vocab_size, config.hidden_size, vocab_options);
  vocab_options.prefix = "lm_head";
  vocab_options.enable_tp = true;
  vocab_options.use_attn_tp_group = attention.enable_dp_lm_head;
  if (attention.enable_dp_lm_head)
    vocab_options.attn_tp_group = LinearParallelGroup{weights.attention_tp_rank(),
                                                      weights.attention_tp_size()};
  lm_head_ = std::make_unique<ParallelLMHead>(config.vocab_size, config.hidden_size, vocab_options);
  // DeepseekV4Weights owns these pre-sharded tensors; target and DSpark
  // share storage.
  if (embedding_->param("weight").data.sizes() != weights.tensor("model.embed_tokens.weight").sizes() ||
      lm_head_->param("weight").data.sizes() != weights.tensor("lm_head.weight").sizes())
    throw std::runtime_error("DeepSeek pre-sharded vocabulary does not match shared padded partitions");
  embedding_->param("weight").data = weights.tensor("model.embed_tokens.weight");
  lm_head_->param("weight").data = weights.tensor("lm_head.weight");
  embedding_->process_weights_after_loading();
  lm_head_->process_weights_after_loading();
  final_norm_ = &weights.tensor("model.norm.weight");
  hc_head_fn_ = &weights.tensor("model.hc_head_fn");
  hc_head_base_ = &weights.tensor("model.hc_head_base");
  hc_head_scale_ = &weights.tensor("model.hc_head_scale");
  const std::int64_t embedding_vocab = config.vocab_size / (dp_attention_ ? 1 : world_size_);
  const std::int64_t head_vocab = config.vocab_size /
      (attention.enable_dp_lm_head ? weights.attention_tp_size() : world_size_);
  if (embedding_->param("weight").data.sizes() != at::IntArrayRef({embedding_vocab, config.hidden_size}) ||
      lm_head_->param("weight").data.sizes() != at::IntArrayRef({head_vocab, config.hidden_size}) ||
      final_norm_->numel() != config.hidden_size ||
      hc_head_fn_->sizes() != at::IntArrayRef(
          {config.hc_mult, config.hc_mult * config.hidden_size}) ||
      hc_head_base_->numel() != config.hc_mult ||
      hc_head_scale_->numel() != 1) {
    throw std::runtime_error("invalid DeepSeek model-boundary checkpoint ABI");
  }

  // RoPE tables are memoized and shared so 43 layers do not duplicate
  // multi-gigabyte position tables.
  at::Tensor uncompressed_freqs;
  at::Tensor compressed_freqs;
  layers_.reserve(layer_count);
  for (std::int64_t layer = 0; layer < layer_count; ++layer) {
    at::Tensor& shared = config.compress_ratios.at(layer) == 0
        ? uncompressed_freqs
        : compressed_freqs;
    auto decoder = std::make_unique<DeepseekV4DecoderLayer>(
        weights, config, ops, deep_gemm, flash_mla, layer, rank_, world_size_,
        shared);
    if (!shared.defined()) {
      // The attention object constructed the immutable table; retain the same
      // tensor for all later layers with this RoPE configuration.
      // freqs_real() is a view-free contiguous tensor.
      shared = decoder->freqs_real();
    }
    layers_.emplace_back(std::move(decoder));
  }
}

at::Tensor DeepseekV4ForCausalLM::embed(
    const at::Tensor& input_ids, const AllReduce& all_reduce) const {
  if (!all_reduce || !input_ids.is_cuda() || input_ids.scalar_type() != at::kLong ||
      input_ids.dim() != 1) {
    throw std::invalid_argument("invalid DeepSeek embedding input");
  }
  at::Tensor output = embedding_->forward(input_ids);
  if (world_size_ > 1 && !dp_attention_) all_reduce(output);
  debug_tensor_dump("model.embed_tokens", output);
  return output;
}

at::Tensor DeepseekV4ForCausalLM::rms_norm(
    const at::Tensor& input, const at::Tensor& weight) const {
  return qvac_grid::rms_norm(ops_->kernels(), input.contiguous(), weight, config_->rms_norm_eps);
}

at::Tensor DeepseekV4ForCausalLM::hc_head(
    const at::Tensor& residual) const {
  return ops_->hc_head(
      residual, *hc_head_fn_, *hc_head_scale_, *hc_head_base_,
      config_->rms_norm_eps, config_->hc_eps);
}

DeepseekV4ModelOutput DeepseekV4ForCausalLM::forward_prefill(
    const at::Tensor& input_ids,
    const at::Tensor& positions,
    const AllReduce& all_reduce) const {
  if (positions.dim() != 1 || positions.scalar_type() != at::kLong ||
      positions.size(0) != input_ids.size(0)) {
    throw std::invalid_argument("invalid DeepSeek model positions");
  }
  at::Tensor embedded = embed(input_ids, all_reduce);
  at::Tensor residual = ops_->hc_broadcast(embedded, config_->hc_mult);
  DsparkHiddenPacker dspark_hidden(*ops_, *config_, layers_.size(), capture_dspark_hidden_);
  DeepseekV4DeferredMhcState deferred;
  for (std::size_t index = 0; index < layers_.size(); ++index) {
    residual = layers_[index]->forward_prefill(
        residual, input_ids, positions, all_reduce, &deferred);
    if (dspark_hidden.wants(index))
      dspark_hidden.capture(layers_[index]->complete_deferred_mhc(deferred));
  }
  if (deferred.hidden_states.defined())
    residual = layers_.back()->complete_deferred_mhc(deferred);
  debug_tensor_dump("model.pre_hc_head", residual);
  at::Tensor pre_hc_head = residual.flatten(1).contiguous();
  return {
      .hidden_states = rms_norm(hc_head(residual), *final_norm_),
      .pre_hc_head = std::move(pre_hc_head),
      .dspark_target_hidden = dspark_hidden.take(),
  };
}

DeepseekV4ModelOutput DeepseekV4ForCausalLM::forward_decode(
    const at::Tensor& input_ids,
    const at::Tensor& positions,
    const AllReduce& all_reduce) const {
  if (input_ids.numel() != 1 || positions.numel() != 1 ||
      positions.scalar_type() != at::kLong) {
    throw std::invalid_argument("invalid DeepSeek model decode inputs");
  }
  at::Tensor residual = ops_->hc_broadcast(embed(input_ids, all_reduce), config_->hc_mult);
  DsparkHiddenPacker dspark_hidden(*ops_, *config_, layers_.size(), capture_dspark_hidden_);
  DeepseekV4DeferredMhcState deferred;
  for (std::size_t index = 0; index < layers_.size(); ++index) {
    residual = layers_[index]->forward_decode(
        residual, input_ids, positions, all_reduce, &deferred);
    if (dspark_hidden.wants(index))
      dspark_hidden.capture(layers_[index]->complete_deferred_mhc(deferred));
  }
  if (deferred.hidden_states.defined())
    residual = layers_.back()->complete_deferred_mhc(deferred);
  debug_tensor_dump("model.pre_hc_head", residual);
  at::Tensor pre_hc_head = residual.flatten(1).contiguous();
  return {
      .hidden_states = rms_norm(hc_head(residual), *final_norm_),
      .pre_hc_head = std::move(pre_hc_head),
      .dspark_target_hidden = dspark_hidden.take(),
  };
}

DeepseekV4ModelOutput DeepseekV4ForCausalLM::forward_target_verify(
    const at::Tensor& input_ids, const DSV4AttnMetadata& metadata,
    const AllReduce& all_reduce, DeepseekV4TokenToKvPool& cache,
    const DeepseekV4RequestAllocation& request) const {
  return forward_target_verify(
      input_ids, metadata, all_reduce, cache,
      std::vector<DeepseekV4RequestAllocation>{request});
}

DeepseekV4ModelOutput DeepseekV4ForCausalLM::forward_target_verify(
    const at::Tensor& input_ids, const DSV4AttnMetadata& supplied_metadata,
    const AllReduce& all_reduce, DeepseekV4TokenToKvPool& cache,
    const std::vector<DeepseekV4RequestAllocation>& requests) const {
  // The backend is authoritative during serving; the explicit argument keeps
  // the standalone model differential API available without a ModelRunner.
  const auto* backend_metadata = has_forward_context()
      ? dynamic_cast<const DSV4BackendMetadata*>(get_attn_backend().forward_metadata.get())
      : nullptr;
  const auto& metadata = backend_metadata ? backend_metadata->core : supplied_metadata;
  if (input_ids.dim() != 1 || input_ids.size(0) != metadata.graph_bucket ||
      metadata.positions_causal.numel() != input_ids.numel() ||
      requests.size() != static_cast<std::size_t>(metadata.batch_size) ||
      std::any_of(requests.begin(), requests.end(),
                  [&](const auto& request) { return !cache.active(request); })) {
    throw std::invalid_argument("invalid DeepSeek target-verify batch");
  }
  at::Tensor residual = ops_->hc_broadcast(embed(input_ids, all_reduce), config_->hc_mult);
  metadata.c4_paged_mqa_metadata = ops_->paged_mqa_metadata(
      metadata.c4_topk_lengths_raw.unsqueeze(1).contiguous());
  DsparkHiddenPacker dspark_hidden(*ops_, *config_, layers_.size(), capture_dspark_hidden_);
  DeepseekV4DeferredMhcState deferred;
  bool has_deferred = false;
  for (std::size_t index = 0; index < layers_.size(); ++index) {
    deferred = layers_[index]->forward_verify_deferred(
        residual, has_deferred ? &deferred : nullptr, input_ids, metadata,
        all_reduce, cache, requests);
    has_deferred = true;
    if (dspark_hidden.wants(index))
      dspark_hidden.capture(
          layers_[index]->complete_deferred_mhc(deferred));
  }
  if (has_deferred)
    residual = layers_.back()->complete_deferred_mhc(deferred);
  debug_tensor_dump("model.pre_hc_head", residual);
  at::Tensor pre_hc_head = residual.flatten(1).contiguous();
  return {
      .hidden_states = rms_norm(hc_head(residual), *final_norm_),
      .pre_hc_head = std::move(pre_hc_head),
      .dspark_target_hidden = dspark_hidden.take(),
  };
}

DSV4PrefillMetadata DeepseekV4ForCausalLM::plan_prefill(
    const at::Tensor& input_ids,
    const at::Tensor& positions,
    DeepseekV4TokenToKvPool& cache,
    const DeepseekV4RequestAllocation& request) const {
  if (positions.dim() != 1 || positions.scalar_type() != at::kLong ||
      positions.size(0) != input_ids.size(0) || input_ids.size(0) == 0) {
    throw std::invalid_argument("invalid DeepSeek pooled prefill inputs");
  }
  const std::int64_t prefix_length = cache.sequence_length(request);
  const std::int64_t sequence_length = prefix_length + input_ids.size(0);
  if (!cache.reserve(request, sequence_length, false)) {
    throw std::runtime_error(
        "DeepSeek KV cache exhausted during prefill: prefix=" +
        std::to_string(prefix_length) +
        " target=" + std::to_string(sequence_length) +
        " assigned=" + std::to_string(cache.reserved_length(request)));
  }
  cache.commit(request, sequence_length);
  // Both compression prefill plans are created once per ForwardBatch.
  // Decoder layers only consume these stable planner outputs.
  at::Tensor request_indices = at::full(
      {1}, request.request.slot, positions.options().dtype(at::kLong));
  // Host lengths: the planner builds the exact (compact) prefill plan, as
  // the backend passes seq_lens_cpu / extend_lens_cpu.
  const auto host_long = at::TensorOptions().device(at::kCPU).dtype(at::kLong);
  at::Tensor sequence_lengths = at::full({1}, sequence_length, host_long);
  at::Tensor extend_lengths = at::full({1}, input_ids.size(0), host_long);
  DeepseekV4AttnBackend component_backend(*ops_, *config_, cache);
  auto& backend = has_forward_context()
      ? dynamic_cast<DeepseekV4AttnBackend&>(get_attn_backend()) : component_backend;
  DSV4PrefillMetadata prefill_metadata = backend.prepare_prefill_metadata(
      request_indices, sequence_lengths, extend_lengths, input_ids.size(0),
      mem_fraction_static_);
  // These addresses, like the compressor plans, must precede every layer's
  // PDL producers. The fused store reads locations before its primary wait.
  for (const std::int64_t ratio : {4, 128}) {
    prefill_metadata.ratios[ratio].store_locations =
        cache.compressed_locations(request, positions, ratio);
  }
  return prefill_metadata;
}

DeepseekV4ModelOutput DeepseekV4ForCausalLM::forward_prefill(
    const at::Tensor& input_ids,
    const at::Tensor& positions,
    const AllReduce& all_reduce,
    DeepseekV4TokenToKvPool& cache,
    const DeepseekV4RequestAllocation& request) const {
  const DSV4PrefillMetadata prefill_metadata = plan_prefill(input_ids, positions, cache, request);
  at::Tensor residual = ops_->hc_broadcast(embed(input_ids, all_reduce), config_->hc_mult);
  DsparkHiddenPacker dspark_hidden(*ops_, *config_, layers_.size(), capture_dspark_hidden_);
  DeepseekV4DeferredMhcState deferred;
  for (std::size_t index = 0; index < layers_.size(); ++index) {
    residual = layers_[index]->forward_prefill(
        residual, input_ids, positions, all_reduce, cache, request,
        prefill_metadata, &deferred);
    if (dspark_hidden.wants(index))
      dspark_hidden.capture(layers_[index]->complete_deferred_mhc(deferred));
  }
  if (deferred.hidden_states.defined())
    residual = layers_.back()->complete_deferred_mhc(deferred);
  debug_tensor_dump("model.pre_hc_head", residual);
  at::Tensor pre_hc_head = residual.flatten(1).contiguous();
  return {
      .hidden_states = rms_norm(hc_head(residual), *final_norm_),
      .pre_hc_head = std::move(pre_hc_head),
      .dspark_target_hidden = dspark_hidden.take(),
  };
}

DeepseekV4ModelOutput DeepseekV4ForCausalLM::forward_decode(
    const at::Tensor& input_ids,
    const at::Tensor& positions,
    const AllReduce& all_reduce,
    DeepseekV4TokenToKvPool& cache,
    const DeepseekV4RequestAllocation& request) const {
  return forward_decode(input_ids, positions, all_reduce, cache,
                        std::vector<DeepseekV4RequestAllocation>{request});
}

DeepseekV4ModelOutput DeepseekV4ForCausalLM::forward_decode(
    const at::Tensor& input_ids,
    const at::Tensor& positions,
    const AllReduce& all_reduce,
    DeepseekV4TokenToKvPool& cache,
    const std::vector<DeepseekV4RequestAllocation>& requests) const {
  const auto rows = static_cast<std::int64_t>(requests.size());
  if (rows == 0 || input_ids.numel() != rows || positions.numel() != rows ||
      positions.scalar_type() != at::kLong) {
    throw std::invalid_argument("invalid DeepSeek pooled decode inputs");
  }
  std::vector<std::int64_t> prefixes;
  prefixes.reserve(requests.size());
  for (const auto& request : requests) {
    const auto prefix = cache.sequence_length(request);
    if (!cache.reserve(request, prefix + 1, false))
      throw std::runtime_error("DeepSeek KV cache exhausted during decode");
    prefixes.push_back(prefix);
  }
  for (std::size_t row = 0; row < requests.size(); ++row)
    cache.commit(requests[row], prefixes[row] + 1);
  // Share the model/attention forward while selecting the decode
  // compressor plans explicitly; width alone must not select a forward mode.
  DSV4AttnMetadata metadata = make_dsv4_attn_metadata_batch(
      *config_, cache, requests, prefixes, 1);
  metadata.forward_mode = ForwardMode::DECODE;
  DeepseekV4AttnBackend component_backend(*ops_, *config_, cache);
  auto& backend = has_forward_context() ? get_attn_backend() : component_backend;
  auto input = std::make_shared<DSV4MetadataInput>();
  input->metadata = std::make_shared<DSV4BackendMetadata>();
  input->metadata->core = std::move(metadata);
  ForwardBatch batch;
  batch.forward_mode = ForwardMode::DECODE;
  batch.spec_info = input;
  backend.init_forward_metadata(batch);
  return forward_target_verify(input_ids, input->metadata->core, all_reduce, cache, requests);
}

std::vector<DeepseekV4MixedRow> DeepseekV4ForCausalLM::plan_mixed(
    const at::Tensor& input_ids, const at::Tensor& positions,
    DeepseekV4TokenToKvPool& cache,
    const std::vector<DeepseekV4RequestAllocation>& requests,
    const std::vector<std::int64_t>& row_lengths,
    std::size_t num_prefill_reqs) const {
  // Prefill rows first, then one-token decode rows; a batch of prefill rows
  // only is a packed multi-request EXTEND.
  if (requests.empty() || requests.size() != row_lengths.size() ||
      num_prefill_reqs == 0 || num_prefill_reqs > requests.size() ||
      positions.dim() != 1 || positions.scalar_type() != at::kLong ||
      input_ids.dim() != 1 || positions.size(0) != input_ids.size(0)) {
    throw std::invalid_argument("invalid DeepSeek mixed forward inputs");
  }
  std::vector<DeepseekV4MixedRow> rows;
  rows.reserve(requests.size());
  std::int64_t offset = 0;
  for (std::size_t index = 0; index < requests.size(); ++index) {
    const std::int64_t length = row_lengths[index];
    const bool prefill = index < num_prefill_reqs;
    if (length <= 0 || offset + length > input_ids.size(0) ||
        (!prefill && length != 1)) {
      throw std::invalid_argument("invalid DeepSeek mixed row length");
    }
    const auto& request = requests[index];
    const std::int64_t sequence_length =
        cache.sequence_length(request) + length;
    if (!cache.reserve(request, sequence_length, false))
      throw std::runtime_error("DeepSeek mixed KV cache exhausted");
    cache.commit(request, sequence_length);
    rows.push_back(DeepseekV4MixedRow{
        .request = request,
        .offset = offset,
        .length = length,
        .prefill = prefill,
    });
    offset += length;
  }
  if (offset != input_ids.size(0))
    throw std::invalid_argument("DeepSeek mixed rows do not cover input");
  {
    // One compressor plan for the ForwardBatch. Every layer reuses it.
    std::vector<std::int64_t> slots;
    std::vector<std::int64_t> ends;
    std::vector<std::int64_t> extends;
    slots.reserve(rows.size());
    ends.reserve(rows.size());
    extends.reserve(rows.size());
    for (const auto& row : rows) {
      slots.push_back(row.request.request.slot);
      ends.push_back(cache.sequence_length(row.request));
      extends.push_back(row.length);
    }
    const auto i64 = positions.options().dtype(at::kLong);
    const auto host_i64 = at::TensorOptions().device(at::kCPU).dtype(at::kLong);
    const at::Tensor request_indices = at::tensor(slots, i64);
    // Host lengths: the exact plan, as the backend passes seq_lens_cpu.
    const at::Tensor sequence_lengths = at::tensor(ends, host_i64);
    const at::Tensor extend_lengths = at::tensor(extends, host_i64);
    DeepseekV4AttnBackend component_backend(*ops_, *config_, cache);
    auto& backend = has_forward_context()
        ? dynamic_cast<DeepseekV4AttnBackend&>(get_attn_backend()) : component_backend;
    DSV4PrefillMetadata metadata = backend.prepare_prefill_metadata(
        request_indices, sequence_lengths, extend_lengths, offset,
        mem_fraction_static_);
    for (auto& row : rows) row.prefill_metadata = metadata;
    // Output locations are derived with the forward metadata, before
    // launching any layer. The fused compressor store reads them
    // before PDLWaitPrimary, so producing them immediately before that store
    // lets its early launch observe stale allocator contents.
    for (const std::int64_t ratio : {4, 128}) {
      std::vector<at::Tensor> locations;
      locations.reserve(rows.size());
      for (auto& row : rows) {
        auto& local = row.prefill_metadata->ratios[ratio].store_locations;
        local = cache.compressed_locations(
            row.request, positions.narrow(0, row.offset, row.length), ratio);
        locations.push_back(local);
      }
      const auto packed = at::cat(locations, 0).contiguous();
      for (auto& row : rows) {
        auto& local = *row.prefill_metadata;
        (ratio == 4 ? local.c4_out_loc : local.c128_out_loc) = packed;
      }
    }
  }

  return rows;
}

DeepseekV4ModelOutput DeepseekV4ForCausalLM::forward_mixed(
    const at::Tensor& input_ids, const at::Tensor& positions,
    const AllReduce& all_reduce, DeepseekV4TokenToKvPool& cache,
    const std::vector<DeepseekV4RequestAllocation>& requests,
    const std::vector<std::int64_t>& row_lengths,
    std::size_t num_prefill_reqs) const {
  const std::vector<DeepseekV4MixedRow> rows =
      plan_mixed(input_ids, positions, cache, requests, row_lengths, num_prefill_reqs);
  at::Tensor residual = ops_->hc_broadcast(embed(input_ids, all_reduce), config_->hc_mult);
  DsparkHiddenPacker dspark_hidden(*ops_, *config_, layers_.size(), capture_dspark_hidden_);
  DeepseekV4DeferredMhcState deferred;
  for (std::size_t index = 0; index < layers_.size(); ++index) {
    residual = layers_[index]->forward_mixed(
        residual, input_ids, positions, all_reduce, cache, rows, &deferred);
    if (dspark_hidden.wants(index))
      dspark_hidden.capture(layers_[index]->complete_deferred_mhc(deferred));
  }
  if (deferred.hidden_states.defined())
    residual = layers_.back()->complete_deferred_mhc(deferred);
  debug_tensor_dump("model.pre_hc_head", residual);
  at::Tensor pre_hc_head = residual.flatten(1).contiguous();
  return {
      .hidden_states = rms_norm(hc_head(residual), *final_norm_),
      .pre_hc_head = std::move(pre_hc_head),
      .dspark_target_hidden = dspark_hidden.take(),
  };
}

DeepseekV4ModelOutput DeepseekV4ForCausalLM::forward_prefill_graph(
    const at::Tensor& input_ids, const at::Tensor& positions,
    const AllReduce& all_reduce, const DeepseekV4PrefillGraphLive& live) const {
  // The eager forward_prefill / forward_mixed on the bucket's rows (padding
  // rows are token 0 at position 0); each attention's sparse core is an
  // eager break on the live rows.
  at::Tensor residual = ops_->hc_broadcast(embed(input_ids, all_reduce), config_->hc_mult);
  DsparkHiddenPacker dspark_hidden(*ops_, *config_, layers_.size(), capture_dspark_hidden_);
  DeepseekV4DeferredMhcState deferred;
  for (std::size_t index = 0; index < layers_.size(); ++index) {
    residual = layers_[index]->forward_prefill_graph(
        residual, input_ids, positions, all_reduce, live, &deferred);
    if (dspark_hidden.wants(index))
      dspark_hidden.capture(layers_[index]->complete_deferred_mhc(deferred));
  }
  if (deferred.hidden_states.defined())
    residual = layers_.back()->complete_deferred_mhc(deferred);
  return {
      .hidden_states = rms_norm(hc_head(residual), *final_norm_),
      .pre_hc_head = {},
      .dspark_target_hidden = dspark_hidden.take(),
  };
}

void DeepseekV4ForCausalLM::reserve_single_request_cache(
    std::int64_t max_total_tokens) const {
  for (const auto& layer : layers_)
    layer->reserve_single_request_cache(max_total_tokens);
}

std::size_t DeepseekV4ForCausalLM::prewarm_mhc_kernels(
    std::int64_t max_num_tokens) const {
  if (layers_.empty()) return 0;
  return layers_.front()->prewarm_mhc_kernels(max_num_tokens);
}

std::vector<std::int64_t> DeepseekV4ForCausalLM::prefill_size_class_boundaries(
    std::int64_t max_num_tokens) const {
  // Every layer's hyperconnections share one width and SM count.
  if (layers_.empty()) return {};
  return layers_.front()->prefill_size_class_boundaries(max_num_tokens);
}

void DeepseekV4ForCausalLM::forward_idle(const AllReduce& call) const {
  if (!call.dp_rows())
    throw std::logic_error("DeepSeek idle forward requires an attention-DP layer call");
  for (const auto& layer : layers_) layer->forward_idle(call);
}

at::Tensor DeepseekV4ForCausalLM::logits(
    const at::Tensor& hidden_states, const AllGather& all_gather,
    const LogitsMetadata* metadata) const {
  if (!all_gather || hidden_states.dim() != 2 ||
      hidden_states.size(1) != config_->hidden_size ||
      hidden_states.scalar_type() != lm_head_->param("weight").data.scalar_type()) {
    throw std::invalid_argument("invalid DeepSeek logits input");
  }
  // Under attention DP the logits gather the DP rows before a full-TP head
  // (or keep them on an attention-TP head) and scatter back.
  if (dp_logits_ && !metadata)
    throw std::invalid_argument("DeepSeek attention-DP logits require the batch's metadata");
  LogitsProcessor processor({.vocab_size = config_->vocab_size,
                             .enable_dp_attention = dp_logits_.has_value(),
                             .enable_dp_lm_head = enable_dp_lm_head_},
                            dp_logits_ ? &ops_->kernels() : nullptr, 2048, dp_logits_);
  debug_tensor_dump("model.norm", hidden_states);
  const LogitsProcessor::LMHeads heads{
      [this](const at::Tensor& rows) { return lm_head_->logits(rows); }};
  const LogitsProcessor::Gather gather = [&](const std::vector<at::Tensor>& shards) {
    const auto local = shards.front().contiguous();
    return logits_gatherer_ ? (*logits_gatherer_)(local) : all_gather(local);
  };
  const auto copy = [this](const at::Tensor& gathered) {
    return ops_->cast_to_float32_logits(gathered.contiguous());
  };
  // Prune all extend rows before the single head/gather. Consume the reusable
  // BF16 gather buffer into owning FP32 storage before another collective
  // can overwrite it.
  auto output = metadata
      ? processor.forward(hidden_states, *metadata, heads,
            [&](const std::vector<at::Tensor>& shards) { return copy(gather(shards)); })
            .next_token_logits
      : processor._get_logits(hidden_states, heads, gather, copy);
  debug_tensor_dump("logits", output);
  return output;
}

at::Tensor DeepseekV4ForCausalLM::forward_prefill_logits(
    const at::Tensor& input_ids,
    const at::Tensor& positions,
    const AllReduce& all_reduce,
    const AllGather& all_gather) const {
  return logits(forward_prefill(input_ids, positions, all_reduce).hidden_states,
                all_gather);
}

}  // namespace qvac_grid
