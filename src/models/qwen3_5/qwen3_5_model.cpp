#include "qvac_grid/models/qwen3_5/qwen3_5_weight_loader.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_model.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/distributed/flashinfer_allreduce_tuning.h"
#include "qvac_grid/multimodal/multimodal_embedding.h"

#include <cstring>

#include "qvac_grid/distributed/collective_topology.h"
#include "qvac_grid/distributed/custom_all_reduce_dispatch.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_model_adapter.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/observability/memory_trace.h"

#include <stdexcept>
#include <algorithm>
#include <iostream>
#include <map>
#include <sstream>
#include <c10/cuda/CUDAGuard.h>

namespace qvac_grid {
namespace {


// Qwen3_5ForConditionalGeneration stores the text model under
// model.language_model.*; Qwen3_5ForCausalLM under model.*.
std::string weight_prefix(TorchCheckpoint& checkpoint) {
  try {
    (void)checkpoint.tensor_info("model.language_model.embed_tokens.weight");
    return "model.language_model.";
  } catch (const std::exception&) {
    return "model.";
  }
}

}  // namespace

const PackedModulesMapping& Qwen3_5Model::packed_modules_mapping() {
  static const PackedModulesMapping mapping{
      {"qkv_proj", {"q_proj", "k_proj", "v_proj"}},
      {"gate_up_proj", {"gate_proj", "up_proj"}},
      {"in_proj_qkvz", {"in_proj_qkv", "in_proj_z"}},
      {"in_proj_ba", {"in_proj_b", "in_proj_a"}},
  };
  return mapping;
}

void Qwen3_5Model::load_weights(TorchCheckpoint& weights) {
  qwen3_5_load_checkpoint(weight_parameters_, weights, false);
}

Qwen3_5Model::Qwen3_5Model(const std::filesystem::path& model_directory,
                           const PackageKernels& kernels, const AutotuneTable& tuning,
                           const at::Device& device, std::int64_t tp_rank, std::int64_t tp_size,
                           LinearAttnBackends linear_backends, std::string_view kv_cache_dtype)
    : config_(Qwen3_5TextConfig::from_model_directory(model_directory)),
      local_config_(config_.rank_config(tp_size)),
      quantization_(get_quant_config(model_directory, packed_modules_mapping())),
      kernels_(kernels),
      device_(device) {
  // Missing per-layout autotuning is rejected before checkpoint allocation.
  if (!config_.linear_attention_layer_ids().empty())
    (void)tuning.triton_config("chunk_gated_delta_rule_fwd_kkt_solve_kernel", "BK",
        {local_config_.linear_num_value_heads, local_config_.linear_num_key_heads,
         local_config_.linear_key_head_dim, 16});
  TorchCheckpoint checkpoint(model_directory);
  auto& weights = weight_parameters_;
  weights.name_mapper = [](std::string name) { return qwen3_5_parameter_name(std::move(name), false); };
  const std::string prefix = weight_prefix(checkpoint);
  const QuantizationConfig* quantization = quantization_.get();
  // FP8 e4m3 KV for an explicit fp8_e4m3, or for "auto" with ModelOpt FP8 KV
  // quantization; the K/V scales stay 1.0 unless the checkpoint quantizes KV.
  fp8_kv_cache_ = qwen3_5_kv_cache_dtype(kv_cache_dtype, quantization) == at::kFloat8_e4m3fn;
  if (const auto vision = Qwen3VLVisionConfig::from_model_directory(model_directory)) {
    // Qwen3VLForConditionalGeneration constructs vision before language.
    // Preserve that order: allocator fragmentation is part of the memory
    // footprint measured by the shared automatic pool profiler.
    visual_ = std::make_unique<Qwen3VLMoeVisionModel>(*vision, device,
        LinearParallelGroup{tp_rank, tp_size}, &kernels, &tuning);
  }
  rope_ = get_rope({.head_size = config_.head_dim,
                    .rotary_dim = config_.head_dim,
                    .max_position = config_.max_position_embeddings,
                    .base = config_.rope_theta,
                    .rope_scaling = config_.rope_scaling,
                    .partial_rotary_factor = config_.partial_rotary_factor,
                    .device = device});
  // VocabParallelEmbedding (Qwen3_5ForCausalLM.embed_tokens) over the
  // vocabulary-parallel group.
  embed_tokens_ = std::make_unique<VocabParallelEmbedding>(
      config_.vocab_size, config_.hidden_size,
      VocabParallelOptions{.params_dtype = at::kBFloat16,
                           .quant_config = quantization,
                           .prefix = prefix + "embed_tokens",
                           .device = device,
                           .tp_group = {tp_rank, tp_size},
                           .kernels = &kernels,
                           .tuning = &tuning});
  weights.add(*embed_tokens_, prefix + "embed_tokens");

  piecewise_pool_ = std::make_shared<PiecewiseGraphPool>();
  for (std::int64_t index = 0; index < config_.num_hidden_layers; ++index) {
    const std::string layer_prefix = prefix + "layers." + std::to_string(index);
    std::unique_ptr<Qwen3_5DecoderLayer> layer;
    if (config_.is_full_attention_layer(index)) {
      auto decoder = std::make_unique<Qwen3_5AttentionDecoderLayer<>>(
          weights, quantization, layer_prefix, config_, rope_, kernels,
          tuning, device, tp_rank, tp_size);
      decoder->index = static_cast<std::int64_t>(full_attention_.size());
      full_attention_.push_back(decoder->self_attn.get());
      decoder->self_attn->set_layer_id(index);
      decoder->self_attn->set_piecewise_pool(piecewise_pool_);
      layer = std::move(decoder);
    } else {
      auto decoder = std::make_unique<Qwen3_5LinearDecoderLayer<>>(
          weights, quantization, layer_prefix, config_,
          static_cast<std::int64_t>(linear_attention_.size()), kernels,
          tuning, device, tp_rank, tp_size, linear_backends);
      linear_attention_.push_back(decoder->linear_attn.get());
      decoder->linear_attn->set_layer_id(index);
      decoder->linear_attn->set_piecewise_pool(piecewise_pool_);
      layer = std::move(decoder);
    }
    layer->norm_graph.set_pool(piecewise_pool_);
    layer->mlp_graph.set_pool(piecewise_pool_);
    layer->mlp_only_graph.set_pool(piecewise_pool_);
    layers_.push_back(std::move(layer));
  }
  final_norm_ = std::make_unique<GemmaRmsNorm>(weights, prefix + "norm.weight", config_.hidden_size,
                                               config_.rms_norm_eps, kernels, device);
  if (config_.tie_word_embeddings)
    throw std::runtime_error("tied word embeddings are not supported yet");
  lm_head_ = std::make_unique<ParallelLMHead>(
      config_.vocab_size, config_.hidden_size,
      VocabParallelOptions{.params_dtype = at::kBFloat16,
                           .quant_config = quantization,
                           .prefix = "lm_head",
                           .device = device,
                           .tp_group = {tp_rank, tp_size},
                           .kernels = &kernels,
                           .tuning = &tuning});
  weights.add(*lm_head_, "lm_head");
  if (visual_) {
    visual_->load_weights(checkpoint);
    memory_trace_phase(device.index(), "vision_weights");
  }
  load_weights(checkpoint);
  memory_trace_phase(device.index(), "target_weights");
  memory_trace_census(device.index(), "target", weight_parameters_);
}

Qwen3_5Model::Qwen3_5Model(const std::filesystem::path& model_directory,
                           std::unique_ptr<PackageKernels> kernels,
                           const AutotuneTable& tuning, const at::Device& device,
                           std::int64_t rank, std::int64_t size, LinearAttnBackends linear_backends,
                           std::string_view kv_cache_dtype)
    : Qwen3_5Model(model_directory, *kernels, tuning, device, rank, size, linear_backends,
                   kv_cache_dtype) {
  rank_kernels_.push_back(std::move(kernels));
}

Qwen3_5Model::Qwen3_5Model(const std::filesystem::path& model_directory,
                           std::shared_ptr<const AotKernelPackage> package,
                           const AutotuneTable& tuning, const ParallelConfig& parallel,
                           std::shared_ptr<NcclGroup> process_group, LinearAttnBackends linear_backends,
                           std::string_view kv_cache_dtype)
    : Qwen3_5Model(model_directory,
                  std::make_unique<PackageKernels>(package, parallel.local_devices.at(0)),
                  tuning, at::Device(at::kCUDA, parallel.local_devices.at(0)),
                  process_group ? parallel.tp_rank : 0, parallel.tp_size, linear_backends,
                  kv_cache_dtype) {
  if (process_group) {
    parallel.validate_worker();
    if (process_group->world_size() != parallel.tp_size ||
        process_group->rank() != parallel.tp_rank)
      throw std::invalid_argument("the Qwen3.5 rank's TP group does not match its topology");
    tp_group_ = std::move(process_group);
    return;
  }
  parallel.validate_worker();
  if (parallel.tp_size > 1)
    throw std::invalid_argument("Qwen3.5 TP requires ModelRunner's rank-local group");
}

void Qwen3_5Model::release_prefill_graphs() {
  prefill_graph_.reset();
  prefill_batch_ = {};
  for (const auto& rank : ranks_) rank->release_prefill_graphs();
}

std::uint64_t Qwen3_5Model::piecewise_replays() const {
  std::uint64_t count = prefill_graph_ ? prefill_graph_->replays() : 0;
  for (const auto& layer : layers_)
    count += layer->norm_graph.replays() + layer->mlp_graph.replays() + layer->mlp_only_graph.replays();
  for (const auto& layer : full_attention_) count += layer->piecewise_replays();
  for (const auto& layer : linear_attention_) count += layer->piecewise_replays();
  for (const auto& rank : ranks_) count += rank->piecewise_replays();
  return count;
}

void Qwen3_5Model::configure_collectives(const AotKernelPackage& package,
    bool enforce_disable_flashinfer_allreduce_fusion,
    std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous) {
  if (!tp_group_ || tp_group_->single_rank_mode()) return;
  // Deterministic inference disables all-reduce fusion and the custom
  // all-reduce: NCCL's fixed tree/channel reduction, configured by
  // scheduler_process.
  if (deterministic_inference()) return;
  const bool process_rank = tp_group_->process_rank_mode();
  const auto world = tp_group_->world_size();
  // Every rank's device (a process-rank worker gathers its peers'; they share
  // the visible device set) for the topology checks.
  const std::vector<int> devices = collective_group_devices(*tp_group_);
  // Whether every rank agrees, for a decision each process-rank worker makes
  // on its own.
  const auto all_ranks = [&](bool local) {
    if (!process_rank) return local;
    const auto gathered = tp_group_->all_gather_bytes({static_cast<std::uint8_t>(local)});
    return std::all_of(gathered.begin(), gathered.end(),
                       [](const auto& rank) { return rank.front() != 0; });
  };
  const bool peer_access = cuda_peer_access_available(devices);

  // FlashInfer all-reduce fusion: on for this model at TP > 1, with its
  // FUSE_ALLREDUCE_MAX_BATCH_SIZE-token workspace created only when every
  // rank's workspace preflight passes; otherwise the fusion is skipped.
  std::string flashinfer_module;
  if (enforce_disable_flashinfer_allreduce_fusion) {
    std::cerr << "Qwen3.5 collective: FlashInfer allreduce fusion is forcibly disabled via "
                 "--enforce-disable-flashinfer-allreduce-fusion\n";
  } else {
    const auto* artifact = package.manifest().find_flashinfer_module("trtllm_comm");
    if (!artifact) throw std::runtime_error("package lacks FlashInfer trtllm_comm runtime recipe");
    const auto worlds = artifact->selectors.find("world_sizes");
    const auto alignment = artifact->selectors.find("element_alignment");
    if (worlds == artifact->selectors.end() || alignment == artifact->selectors.end())
      throw std::runtime_error("trtllm_comm manifest lacks world-size/alignment capabilities");
    std::istringstream supported(worlds->second);
    std::string value;
    bool eligible = false;
    while (std::getline(supported, value, ','))
      eligible |= std::stoll(value) == world;
    const auto elements = std::stoll(alignment->second);
    if (elements <= 0) throw std::runtime_error("invalid trtllm_comm alignment capability");
    if (!eligible || config_.hidden_size % elements || !peer_access) {
      std::cerr << "Qwen3.5 collective: skipping FlashInfer allreduce fusion (layout outside "
                   "the packaged trtllm_comm capabilities)\n";
    } else {
      // Each rank probes its own device's workspace; the fusion needs all.
      const auto preflight = flashinfer_workspace_preflight(
          process_rank ? tp_group_->devices() : devices, kFuseAllreduceMaxBatchSize,
          config_.hidden_size, 2);
      if (all_ranks(preflight.proceed))
        flashinfer_module = kernels_.flashinfer_module("trtllm_comm").path;
      else
        std::cerr << "Qwen3.5 collective: FlashInfer workspace preflight probe failed ("
                  << (preflight.proceed ? std::string("on another rank") : preflight.reason)
                  << "). Skipping allreduce fusion.\n";
    }
  }
  if (!flashinfer_module.empty()) {
    tp_group_->set_flashinfer_allreduce(flashinfer_module, rendezvous,
                                       kFuseAllreduceMaxBatchSize, config_.hidden_size);
    apply_flashinfer_allreduce_tuning(*tp_group_, kernels_, "Qwen3.5 collective");
    std::cerr << "Qwen3.5 collective: flashinfer_trtllm max_tokens=" << kFuseAllreduceMaxBatchSize
              << " hidden_size=" << config_.hidden_size << " ranks=" << world << '\n';
    // The Gemma weights the fused all-reduce + RMSNorm takes
    // (forward_parallel), on every local shard.
    std::vector<Qwen3_5Model*> shards{this};
    for (const auto& rank : ranks_) shards.push_back(rank.get());
    for (auto* shard : shards) {
      const c10::cuda::CUDAGuard guard(shard->device_);
      for (auto& layer : shard->layers_) {
        layer->input_norm->prepare_gemma_weight();
        layer->post_attention_norm->prepare_gemma_weight();
      }
    }
  }

  // GroupCoordinator's custom communicator is already owned and initialized
  // by ModelRunner before its pre-model memory baseline.
}

CustomAllReduceV2::Capture Qwen3_5Model::collective_graph_capture() const {
  return tp_group_ ? tp_group_->graph_capture() : CustomAllReduceV2::Capture(nullptr);
}

at::Tensor Qwen3_5Model::embed_input_ids(const at::Tensor& ids) const {
  std::vector<at::Tensor> hidden{embed_tokens_->forward(ids)};
  if (tp_group_) {
    tp_group_->all_reduce_sum(hidden);
  }
  return hidden.front();
}

std::vector<std::shared_ptr<PagedAttentionKvPool>>
Qwen3_5Model::allocate_kv_pools(std::int64_t token_slots,
                                std::int64_t state_slots,
                                std::int64_t max_context_length) const {
  if (token_slots <= 1)
    throw std::invalid_argument("Qwen3.5 KV pool requires a padding row and token slots");
  std::vector<const Qwen3_5Model*> models{this};
  for (const auto& rank : ranks_) models.push_back(rank.get());
  std::vector<std::shared_ptr<PagedAttentionKvPool>> pools;
  pools.reserve(models.size());
  for (const Qwen3_5Model* model : models) {
    auto pool = std::make_shared<PagedAttentionKvPool>(
        state_slots, max_context_length, /*page_size=*/1,
        /*page_count=*/token_slots - 1, model->local_config_.head_dim,
        model->device_, model->fp8_kv_cache_ ? at::kFloat8_e4m3fn : at::kBFloat16);
    for (std::size_t layer = 0; layer < model->full_attention_.size(); ++layer)
      (void)pool->register_mha_layer(model->local_config_.num_key_value_heads);
    pools.push_back(std::move(pool));
  }
  return pools;
}

void Qwen3_5Model::bind_memory_pools(
    std::span<const std::shared_ptr<PagedAttentionKvPool>> kv_pools,
    std::span<const std::shared_ptr<MambaStatePool>> state_pools) const {
  std::vector<const Qwen3_5Model*> models{this};
  for (const auto& rank : ranks_) models.push_back(rank.get());
  if (kv_pools.size() != models.size() || state_pools.size() != models.size())
    throw std::invalid_argument("Qwen3.5 memory-pool shard count mismatch");
  for (std::size_t rank = 0; rank < models.size(); ++rank) {
    const Qwen3_5Model& model = *models[rank];
    auto& kv = *kv_pools[rank];
    auto& state = *state_pools[rank];
    if (kv.page_size() != 1 || kv.head_dimension() != model.local_config_.head_dim ||
        kv.state_to_token().device() != model.device_ || state.device() != model.device_)
      throw std::invalid_argument("Qwen3.5 memory pool is incompatible with its model rank");
    for (std::size_t layer = 0; layer < model.full_attention_.size(); ++layer)
      (void)kv.register_mha_layer(model.local_config_.num_key_value_heads);
    kv.allocate_storage();
    const auto ssm = model.local_config_.mamba_ssm_dtype == "float32"
                         ? at::kFloat
                     : model.local_config_.mamba_ssm_dtype == "bfloat16"
                         ? at::kBFloat16
                         : at::kHalf;
    for (std::size_t layer = 0; layer < model.linear_attention_.size(); ++layer)
      (void)state.register_gdn_layer(
          model.local_config_.linear_conv_dim(),
          model.local_config_.linear_conv_kernel_dim - 1,
          model.local_config_.linear_num_value_heads,
          model.local_config_.linear_value_head_dim,
          model.local_config_.linear_key_head_dim, at::kBFloat16, ssm);
  }
}

std::vector<RotaryEmbedding*> Qwen3_5Model::rotary_embeddings() const {
  std::vector<RotaryEmbedding*> caches{rope_.get()};
  if (visual_) caches.push_back(visual_->rotary_embedding());
  return caches;
}

ModelMemoryLayout Qwen3_5Model::memory_layout() const {
  ModelMemoryLayout layout;
  layout.kv_page_size = 1;
  layout.kv_head_dim = local_config_.head_dim;
  layout.kv_dtype = fp8_kv_cache_ ? at::kFloat8_e4m3fn : at::kBFloat16;
  layout.defer_kv_storage = true;
  layout.gated_delta_layers = num_linear_attention_layers();
  layout.gated_delta_conv_width = local_config_.linear_conv_dim();
  layout.gated_delta_conv_length = local_config_.linear_conv_kernel_dim - 1;
  layout.gated_delta_value_heads = local_config_.linear_num_value_heads;
  layout.gated_delta_value_dim = local_config_.linear_value_head_dim;
  layout.gated_delta_key_dim = local_config_.linear_key_head_dim;
  layout.gated_delta_key_heads = local_config_.linear_num_key_heads;
  layout.gated_delta_state_dtype = local_config_.mamba_ssm_dtype == "float32"
                                         ? at::kFloat
                                     : local_config_.mamba_ssm_dtype == "bfloat16"
                                         ? at::kBFloat16
                                         : at::kHalf;
  layout.attention_layers.assign(
      full_attention_.size(),
      AttentionKvLayerDescriptor{local_config_.num_key_value_heads,
                                 local_config_.head_dim,
                                 local_config_.head_dim,
                                 layout.kv_dtype});
  layout.recurrent_layers.assign(
      linear_attention_.size(),
      RecurrentStateLayerDescriptor{
          local_config_.linear_conv_dim(),
          local_config_.linear_conv_kernel_dim - 1,
          at::kBFloat16,
          local_config_.linear_num_value_heads,
          local_config_.linear_value_head_dim,
          local_config_.linear_key_head_dim,
          layout.gated_delta_state_dtype});
  return layout;
}

std::vector<std::shared_ptr<MambaStatePool>>
Qwen3_5Model::allocate_state_pools(std::int64_t slots) const {
  std::vector<const Qwen3_5Model*> models{this};
  for (const auto& rank : ranks_) models.push_back(rank.get());
  std::vector<std::shared_ptr<MambaStatePool>> pools;
  pools.reserve(models.size());
  for (const Qwen3_5Model* model : models) {
    const auto ssm = model->local_config_.mamba_ssm_dtype == "float32"
                         ? at::kFloat
                     : model->local_config_.mamba_ssm_dtype == "bfloat16"
                         ? at::kBFloat16
                         : at::kHalf;
    auto pool = std::make_shared<MambaStatePool>(slots, model->device_);
    pool->reserve_gdn_layers(
        model->num_linear_attention_layers(),
        model->local_config_.linear_conv_dim(),
        model->local_config_.linear_conv_kernel_dim - 1,
        model->local_config_.linear_num_value_heads,
        model->local_config_.linear_value_head_dim,
        model->local_config_.linear_key_head_dim, at::kBFloat16, ssm);
    for (std::int64_t layer = 0; layer < model->num_linear_attention_layers(); ++layer)
      (void)pool->register_gdn_layer(
          model->local_config_.linear_conv_dim(),
          model->local_config_.linear_conv_kernel_dim - 1,
          model->local_config_.linear_num_value_heads,
          model->local_config_.linear_value_head_dim,
          model->local_config_.linear_key_head_dim, at::kBFloat16, ssm);
    pools.push_back(std::move(pool));
  }
  return pools;
}

at::Tensor Qwen3_5Model::embed_tokens(const at::Tensor& ids) const {
  if (!ranks_.empty()) throw std::invalid_argument("image embedding requires process-rank tensor parallel execution");
  std::vector<at::Tensor> values{embed_tokens_->forward(ids)};
  if (tp_group_) tp_group_->all_reduce_sum(values);
  return values.front();
}

std::vector<at::Tensor> Qwen3_5Model::encode_images(
    std::span<const MultimodalDataItem* const> items) const {
  if (!visual_ || !ranks_.empty()) throw std::invalid_argument("Qwen image encoder requires resident vision weights and process-rank execution");
  std::vector<at::Tensor> patches;
  VisionGrid grids;
  for (const auto* item:items) {
    if (!item || (item->modality!="image" && item->modality!="video")) throw std::invalid_argument("Qwen encoder supports image/video items only");
    patches.push_back(multimodal_tensor(item->feature,device_,at::kBFloat16));
    const auto& grid=item->model_specific_data.at(item->modality=="video"?"video_grid_thw":"image_grid_thw");
    if (grid.dtype!="int64" || grid.shape!=std::vector<std::int64_t>{1,3})
      throw std::invalid_argument("Qwen image encoder requires one image_grid_thw per item");
    std::array<std::int64_t,3> dimensions;
    grid.validate();std::memcpy(dimensions.data(),grid.data.data(),sizeof(dimensions));grids.push_back(dimensions);
  }
  const VisionReduce reduce=[this](at::Tensor value) {
    std::vector<at::Tensor> values{std::move(value)};
    if (tp_group_) tp_group_->all_reduce_sum(values);
    return values.front();
  };
  const auto prepared=visual_->prepare(at::cat(patches),grids,reduce);
  const auto encoded=visual_->forward(prepared,reduce);
  std::vector<at::Tensor> result;
  std::int64_t offset=0;
  const auto merge=visual_->config().spatial_merge_size;
  for (const auto& grid:grids) {
    const auto count=grid[0]*(grid[1]/merge)*(grid[2]/merge);
    // Cache each image independently; a view must not retain a whole batch.
    result.push_back(encoded.narrow(0,offset,count).clone());offset+=count;
  }
  if (offset!=encoded.size(0)) throw std::invalid_argument("Qwen vision output does not match image grid token counts");
  return result;
}

void Qwen3_5Model::set_dflash_layers_to_capture(std::span<const std::int64_t> ids) {
  std::int64_t previous = -1;
  for (const auto id : ids) {
    if (id <= previous || id < 0 || id >= config_.num_hidden_layers - 1)
      throw std::invalid_argument("target_layer_ids must be unique, strictly increasing, and in [0, num_layers - 1)");
    previous = id;
  }
  capture_aux_hidden_states_ = true;
  for (const auto id : ids) layers_.at(id + 1)->is_layer_to_capture = true;
  for (const auto& rank : ranks_) rank->set_dflash_layers_to_capture(ids);
}

at::Tensor Qwen3_5Model::forward_hidden(
    const Qwen3_5Batch& batch,
    std::span<const std::shared_ptr<PagedAttentionKvPool>> kv_pools,
    std::span<const std::shared_ptr<MambaStatePool>> pools, AuxHiddenStateList* aux) const {
  std::optional<ForwardContextScope> attention_scope;
  if (batch.attention.backend)
    attention_scope.emplace(ForwardContext{*batch.attention.backend});
  if (kv_pools.empty())
    throw std::invalid_argument("Qwen3.5 requires one paged KV pool per rank");
  if (pools.empty())
    throw std::invalid_argument("Qwen3.5 requires one Mamba state pool per rank");
  if (batch.piecewise_graph && !batch.decode && !BreakableCudaGraph::active()) {
    if (prefill_graph_reads_embeds() && !batch.input_embeds.defined()) {
      // prefill_cuda_graph_runner.py replay: embed_tokens outside the graph,
      // copied into the input_embeds slot of the one captured body.
      auto embedded = batch;
      embedded.input_embeds = embed_input_ids(batch.input_ids);
      return forward_hidden(embedded, kv_pools, pools, aux);
    }
    auto prepared = batch;
    if (!ranks_.empty() && !prepared.rank_batches) prepare_batch(prepared);
    prefill_batch_ = prepared;
    std::vector<const Qwen3_5Model*> models{this};
    for (const auto& rank : ranks_) models.push_back(rank.get());
    BreakableCudaGraph::Tensors inputs;
    std::vector<int> devices;
    for (std::size_t i = 0; i < models.size(); ++i) {
      const auto& model = *models[i];
      const c10::cuda::CUDAGuard guard(model.device_);
      if (i) model.prefill_batch_ = prepared.rank_batches->at(i - 1);
      auto ids = model.prefill_batch_.input_ids;
      if (batch.padded_tokens > ids.size(0))
        ids = at::cat({ids, at::zeros({batch.padded_tokens - ids.size(0)}, ids.options())});
      inputs.push_back(ids);
      inputs.push_back(model.prefill_batch_.attention.positions);
      if (batch.input_embeds.defined()) {
        auto embeds=model.prefill_batch_.input_embeds;
        if (batch.padded_tokens>embeds.size(0))
          embeds=at::cat({embeds,at::zeros({batch.padded_tokens-embeds.size(0),embeds.size(1)},embeds.options())});
        inputs.push_back(embeds);
      }
      devices.push_back(model.device_.index());
    }
    if (!prefill_graph_) prefill_graph_ = std::make_unique<BreakableCudaGraph>(
        devices, [this] { if (tp_group_) tp_group_->barrier(); });
    const auto output = prefill_graph_->run(inputs, [&](const auto& stable) {
      for (std::size_t i = 0; i < models.size(); ++i) {
        const auto stride=batch.input_embeds.defined()?3:2;
        models[i]->prefill_batch_.input_ids = stable[stride * i];
        models[i]->prefill_batch_.attention.positions = stable[stride * i + 1];
        if (batch.input_embeds.defined()) models[i]->prefill_batch_.input_embeds=stable[stride*i+2];
      }
      AuxHiddenStateList captured;
      BreakableCudaGraph::Tensors result{forward_hidden(prefill_batch_, kv_pools, pools,
          aux ? &captured : nullptr)};
      result.insert(result.end(), captured.values.begin(), captured.values.end());
      return result;
    }, [this](const auto& capture) {
      auto collectives = collective_graph_capture();
      capture();
      collectives.finish();
    });
    if (aux) aux->values.assign(output.begin() + 1, output.end());
    return output[0];
  }
  if (tp_group_) return forward_parallel(batch, kv_pools, pools, aux);
  if (kv_pools.size() != 1 || pools.size() != 1)
    throw std::invalid_argument("Qwen3.5 single-rank execution received extra pools");
  PagedAttentionKvPool& kv = *kv_pools.front();
  MambaStatePool& pool = *pools.front();
  at::Tensor input_ids = batch.input_ids;
  if (batch.padded_tokens > input_ids.size(0))
    input_ids = at::cat({input_ids, at::zeros({batch.padded_tokens - input_ids.size(0)},
                                              input_ids.options())});
  at::Tensor hidden = batch.input_embeds.defined() ? batch.input_embeds : embed_tokens_->forward(input_ids);
  at::Tensor residual;
  for (std::size_t index = 0; index < layers_.size(); ++index) {
    const auto& layer = *layers_[index];
    // The input norm (with the residual add) before attention.
    layer.prepare(hidden, residual, batch.piecewise_graph && !batch.decode &&
                                   !BreakableCudaGraph::active());
    if (aux && layer.is_layer_to_capture) aux->capture(residual);
    if (layer.full_attention) {
      const auto layer_index = static_cast<std::size_t>(layer.index);
      const at::Tensor key = kv.key_cache(layer_index).view(
          {kv.page_count() + 1, kv.page_size(), local_config_.num_key_value_heads,
           local_config_.head_dim});
      const at::Tensor value = kv.value_cache(layer_index).view_as(key);
      hidden = full_attention_[static_cast<std::size_t>(layer.index)]->forward(
          hidden, batch.attention, key, value);
    } else {
      hidden = linear_attention_[static_cast<std::size_t>(layer.index)]->forward(
          hidden, batch.linear_attention, pool);
    }
    // prepare_mlp.
    layer.finish(hidden, residual, batch.piecewise_graph && !batch.decode &&
                                  !BreakableCudaGraph::active());
  }
  final_norm_->forward_residual(hidden, residual);
  return hidden;
}

void Qwen3_5Model::prepare_batch(Qwen3_5Batch& batch) const {
  const c10::cuda::CUDAGuard leader_guard(device_);
  if (ranks_.empty()) return;
  const bool update = static_cast<bool>(batch.rank_batches);
  if (!update) batch.rank_batches = std::make_shared<std::vector<Qwen3_5Batch>>();
  auto& batches = *batch.rank_batches;
  if (update && batches.size() != ranks_.size())
    throw std::invalid_argument("Qwen3.5 prepared rank count changed");
  std::size_t rank_index = 0;
  for (const auto& rank : ranks_) {
    const c10::cuda::CUDAGuard guard(rank->device_);
    auto local = update ? batches.at(rank_index) : batch;
    local.rank_batches.reset();
    const auto copy = [&](at::Tensor& destination, const at::Tensor& source) {
      if (!update) {
        destination = source.defined() ? source.to(rank->device_) : at::Tensor{};
        return;
      }
      if (source.defined() != destination.defined() ||
          (source.defined() && (source.sizes() != destination.sizes() ||
                               source.scalar_type() != destination.scalar_type())))
        throw std::invalid_argument("Qwen3.5 prepared input shape or dtype changed");
      if (source.defined()) destination.copy_(source);
    };
    copy(local.input_ids, batch.input_ids);
    copy(local.input_embeds, batch.input_embeds);
    copy(local.last_token_rows, batch.last_token_rows);
#define COPY_ATTN(name) copy(local.attention.name, batch.attention.name)
    COPY_ATTN(positions); COPY_ATTN(out_cache_loc); COPY_ATTN(qo_indptr);
    COPY_ATTN(kv_indptr); COPY_ATTN(kv_indices); COPY_ATTN(kv_last_page_len);
#undef COPY_ATTN
#define COPY_GDN(name) copy(local.linear_attention.name, batch.linear_attention.name)
    COPY_GDN(cache_indices); COPY_GDN(query_start_loc); COPY_GDN(has_initial_state);
    COPY_GDN(chunk_indices_64); COPY_GDN(chunk_offsets_64); COPY_GDN(chunk_indices_o);
    COPY_GDN(track_conv_indices); COPY_GDN(track_conv_dst);
    COPY_GDN(track_ssm_h_src); COPY_GDN(track_ssm_h_dst);
    COPY_GDN(track_ssm_final_src); COPY_GDN(track_ssm_final_dst);
#undef COPY_GDN
    local.linear_attention.alt_stream.reset();
    if (batch.attention.triton) {
      auto& wrapper = rank->rank_triton_attention_[batch.attention.triton];
      if (!wrapper) wrapper = std::make_unique<TritonPagedAttention>(rank->kernels_,
          local_config_.num_attention_heads, local_config_.num_key_value_heads, config_.head_dim);
      batch.attention.triton->copy_plan_to(*wrapper);
      local.attention.triton = wrapper.get();
    } else {
    auto& wrapper = rank->rank_attention_[batch.attention.flashinfer];
    if (!wrapper) wrapper = std::make_unique<FlashInferPagedAttention>(
        rank->kernels_, config_.full_attention_module(fp8_kv_cache_), rank->device_,
        local_config_.num_attention_heads, local_config_.num_key_value_heads,
        config_.head_dim, 1, batch.attention.flashinfer->cuda_graph());
    batch.attention.flashinfer->copy_plan_to(*wrapper);
    local.attention.flashinfer = wrapper.get();
    }
    if (update) batches[rank_index] = std::move(local);
    else batches.push_back(std::move(local));
    ++rank_index;
  }
}

at::Tensor Qwen3_5Model::forward_parallel(
    const Qwen3_5Batch& batch,
    std::span<const std::shared_ptr<PagedAttentionKvPool>> kv_pools,
    std::span<const std::shared_ptr<MambaStatePool>> pools, AuxHiddenStateList* aux) const {
  const c10::cuda::CUDAGuard leader_guard(device_);
  std::vector<const Qwen3_5Model*> models{this};
  for (const auto& rank : ranks_) models.push_back(rank.get());
  if (kv_pools.size() != models.size() || pools.size() != models.size())
    throw std::invalid_argument("Qwen3.5 TP cache/state shard count mismatch");
  Qwen3_5Batch prepared = batch;
  if (!prepared.rank_batches) prepare_batch(prepared);
  std::vector<Qwen3_5Batch> batches{prepared};
  // A process-rank worker has no local peers to prepare.
  if (prepared.rank_batches)
    batches.insert(batches.end(), prepared.rank_batches->begin(), prepared.rank_batches->end());
  std::vector<at::Tensor> hidden, residual(models.size());
  for (std::size_t rank = 0; rank < models.size(); ++rank) {
    const auto& model = *models[rank];
    const c10::cuda::CUDAGuard guard(model.device_);
    auto ids = BreakableCudaGraph::active() ? model.prefill_batch_.input_ids
                                           : batches[rank].input_ids;
    if (batch.padded_tokens > ids.size(0))
      ids = at::cat({ids, at::zeros({batch.padded_tokens - ids.size(0)}, ids.options())});
    // VocabParallelEmbedding: each rank's shard, summed by the all-reduce.
    hidden.push_back(batch.input_embeds.defined() ? batches[rank].input_embeds : model.embed_tokens_->forward(ids));
  }
  if (!batch.input_embeds.defined()) tp_group_->all_reduce_sum(hidden);
  const bool graph = batch.piecewise_graph && !batch.decode && !BreakableCudaGraph::active();
  // With the FlashInfer all-reduce fusion (the fusion workspace exists, which
  // needs the auto-enable at TP > 1 and every rank's preflight, and
  // 0 < tokens <= kFuseAllreduceMaxBatchSize), the attention output is
  // reduced by the fused all-reduce + residual RMSNorm into the
  // post-attention norm, and every MLP all-reduce but the last layer's is
  // deferred into the next layer's input norm. Otherwise each output is
  // all-reduced before the plain norm. Gemma norms hand the kernel
  // 1 + weight.
  const std::int64_t tokens = hidden.front().size(0);
  const bool fuse = tp_group_->flashinfer_allreduce_enabled() && tokens > 0 &&
                    tokens <= kFuseAllreduceMaxBatchSize;
  const auto fused_norm = [&](std::size_t index, bool post_attention) {
    std::vector<at::Tensor> gamma;
    for (const auto* model : models) {
      const auto& layer = *model->layers_[index];
      gamma.push_back((post_attention ? layer.post_attention_norm : layer.input_norm)->gemma_weight());
    }
    const auto& norm = post_attention ? layers_[index]->post_attention_norm : layers_[index]->input_norm;
    if (!tp_group_->all_reduce_residual_rmsnorm(hidden, residual, gamma, norm->eps()))
      throw std::runtime_error("FlashInfer all-reduce fusion workspace does not cover " +
                               std::to_string(tokens) + " tokens");
  };
  bool mlp_reduction_deferred = false;
  for (std::size_t index = 0; index < layers_.size(); ++index) {
    // prepare_attn: the deferred MLP all-reduce fused into the input norm.
    if (mlp_reduction_deferred) fused_norm(index, /*post_attention=*/false);
    for (std::size_t rank = 0; rank < models.size(); ++rank) {
      const auto& model = *models[rank];
      const c10::cuda::CUDAGuard guard(model.device_);
      const auto& layer = *model.layers_[index];
      if (!mlp_reduction_deferred) layer.prepare(hidden[rank], residual[rank], graph);
      if (rank == 0 && aux && layer.is_layer_to_capture) aux->capture(residual[rank]);
      auto& rank_kv = *kv_pools[rank];
      auto& rank_pool = *pools[rank];
      const auto& local_batch = BreakableCudaGraph::active() ? model.prefill_batch_
                                                            : batches[rank];
      if (layer.full_attention) {
        const auto layer_index = static_cast<std::size_t>(layer.index);
        const at::Tensor key = rank_kv.key_cache(layer_index).view(
            {rank_kv.page_count() + 1, rank_kv.page_size(),
             model.local_config_.num_key_value_heads,
             model.local_config_.head_dim});
        const at::Tensor value = rank_kv.value_cache(layer_index).view_as(key);
        hidden[rank] = model.full_attention_[layer.index]->forward(hidden[rank],
            local_batch.attention, key, value);
      } else hidden[rank] = model.linear_attention_[layer.index]->forward(
          hidden[rank], local_batch.linear_attention, rank_pool);
    }
    // prepare_mlp.
    if (fuse) fused_norm(index, /*post_attention=*/true);
    else tp_group_->all_reduce_sum(hidden);
    for (std::size_t rank = 0; rank < models.size(); ++rank) {
      const c10::cuda::CUDAGuard guard(models[rank]->device_);
      const auto& layer = *models[rank]->layers_[index];
      if (fuse) layer.mlp_forward(hidden[rank], graph);
      else layer.finish(hidden[rank], residual[rank], graph);
    }
    // should_fuse_mlp_allreduce_with_next_layer: not for the last layer,
    // whose MLP output is all-reduced before the final norm.
    mlp_reduction_deferred = fuse && index + 1 < layers_.size();
    if (!mlp_reduction_deferred) tp_group_->all_reduce_sum(hidden);
  }
  const c10::cuda::CUDAGuard guard(device_);
  final_norm_->forward_residual(hidden.front(), residual.front());
  return hidden.front();
}

at::Tensor Qwen3_5Model::compute_logits(const at::Tensor& hidden,
                                        const at::Tensor& last_token_rows, bool draft,
                                        const at::Tensor& logits_buffer) const {
  LogitsMetadata metadata;
  metadata.forward_mode = ForwardMode::DECODE;
  metadata.select_index = last_token_rows;
  metadata.next_token_logits_buffer = logits_buffer;
  return process_logits(hidden, metadata, draft).next_token_logits;
}

LogitsProcessorOutput Qwen3_5Model::process_logits(const at::Tensor& hidden,
                                                const LogitsMetadata& metadata,
                                                bool draft, const AuxHiddenStates& aux) const {
  const c10::cuda::CUDAGuard leader_guard(device_);
  LogitsProcessor processor({config_.vocab_size, config_.final_logit_softcapping,
                             config_.logit_scale}, &kernels_);
  LogitsProcessor::LMHeads heads;
  heads.emplace_back([&](const at::Tensor& pruned) { return lm_head_->logits(pruned); });
  for (const auto& rank : ranks_) {
    heads.emplace_back([model = rank.get()](const at::Tensor& pruned) {
      const c10::cuda::CUDAGuard guard(model->device_);
      return model->lm_head_->logits(pruned.to(model->device_));
    });
  }
  // A process-rank worker (one shard) gathers with its logits gatherer; the
  // coordinating layout gathers every local shard with NCCL. The gathered
  // view is cast to fp32 before the next gather.
  MultimemAllGatherer* const gatherer =
      draft ? draft_logits_gatherer_.get() : logits_gatherer_.get();
  LogitsProcessor::Gather gather;
  if (tp_group_) gather = [&](const std::vector<at::Tensor>& shards) {
    return gatherer && shards.size() == 1 ? (*gatherer)(shards.front())
                                          : tp_group_->all_gather(shards);
  };
  return processor.forward(hidden, metadata, heads, gather, aux);
}

at::Tensor Qwen3_5Model::forward(
    const Qwen3_5Batch& batch,
    std::span<const std::shared_ptr<PagedAttentionKvPool>> kv_pools,
    std::span<const std::shared_ptr<MambaStatePool>> pools) const {
  return compute_logits(forward_hidden(batch, kv_pools, pools), batch.last_token_rows);
}

}  // namespace qvac_grid
