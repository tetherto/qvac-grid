#include "qvac_grid/models/glm5_next/glm5_next_model.h"
#include "qvac_grid/models/glm5_next/glm5_next_attention.h"
#include "qvac_grid/models/glm5_next/glm5_next_linear_attention.h"
#include "qvac_grid/models/glm5_next/glm5_next_decoder_layer.h"
#include "qvac_grid/models/glm5_next/glm5_next_forward_metadata.h"
#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include "qvac_grid/models/glm5_next/glm5_next_shared_experts.h"
#include "qvac_grid/models/glm5_next/glm5_next_vision_weights.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/distributed/multimem_all_gather.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"
#include "qvac_grid/layers/attention/kda_prefill_graph.h"
#include "qvac_grid/multimodal/multimodal_embedding.h"
#include "qvac_grid/kernels/kernel_backend_defaults.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/speculative/eagle_worker.h"

#include <cstring>
#include <iostream>
#include <stdexcept>

namespace qvac_grid {
layer_boundary::LayerStack glm5_next_layer_stack(const DpAttentionConfig& dp,
    std::shared_ptr<NcclGroup> stage_group, std::shared_ptr<NcclGroup> stage_attn_group,
    const PackageKernels& kernels, std::shared_ptr<DpRowTransport> row_transport,
    std::shared_ptr<Glm5NextGatherHook> gather_hook) {
  layer_boundary::FactoryConfig factory;
  factory.tp_size=factory.moe_dense_tp_size=dp.topology.tp_size();
  // With local shared experts each attention-DP rank also runs the dense layers
  // on its own rows: they need no gather or return.
  if (gather_hook) factory.moe_dense_tp_size=1;
  factory.attn_tp_size=dp.topology.attn_tp_size();
  factory.attn_dp_size=dp.topology.attn_dp_size();
  factory.attn_dp_enabled=dp.topology.attn_dp_size() > 1;
  // With a row transport, the fixed-size reduce-scatter (rs) returns MAX_LEN FFN
  // rows over attention DP (dp_reduce_scatter_return); SUM_LEN keeps the
  // all-reduce + dp_scatter.
  if (factory.attn_dp_enabled && row_transport) factory.boundary_reduction="rs";
  layer_boundary::StageConstruction construction;
  const auto resolve=layer_boundary::make_sum_group_resolver(stage_group,stage_attn_group,stage_group);
  const auto sum=[resolve](at::Tensor h,auto name,ForwardBatch&,bool) {
    std::vector<at::Tensor> values{h};resolve(name)->all_reduce_sum(values);return values.front();
  };
  construction.boundary=layer_boundary::make_boundary_runtime(dp,stage_group,stage_attn_group,
      &kernels,resolve,sum,row_transport);
  if (gather_hook) {
    auto& gather = construction.boundary.dp_gather;
    gather = [hook = std::move(gather_hook), inner = gather](at::Tensor h, ForwardBatch& b) {
      return hook->replace ? hook->replace(h, b, inner) : inner(h, b);
    };
  }
  construction.runtime=layer_boundary::make_exit_runtime(dp,stage_group,stage_attn_group,
      &kernels,resolve,sum,row_transport);
  construction.exit_config.tp_size = dp.topology.tp_size();
  construction.exit_config.moe_tp_size = dp.topology.moe_tp_size();
  construction.exit_config.moe_ep_size = dp.topology.moe_ep_size();
  if (factory.attn_dp_enabled && factory.attn_dp_size == factory.tp_size &&
      dp.topology.moe_ep_size() == factory.tp_size) {
    factory.boundary_reduction = "rs+rsv";
    construction.exit_config.use_reduce_scatterv = true;
    // The row transport's reduce-scatter also returns a decode step's equal
    // slots faster than the all-reduce and copy; NCCL's does not.
    construction.runtime.prefer_dp_reduce_scatter = [transport = row_transport != nullptr](ForwardBatch& b) {
      return layer_boundary::is_partitioned_prefill(b) ||
          (transport && b.dp_padding_mode == DpPaddingMode::MAX_LEN);
    };
  }
  construction.variants.attn_tp_size=dp.topology.attn_tp_size();
  return layer_boundary::LayerStack(factory, construction);
}
namespace {
class Glm5NextModel {
 public:
  Glm5NextModel(const std::filesystem::path& directory, const Glm5NextConfig& config,
      Glm5NextPools pools, std::shared_ptr<PackageKernels> kernels,
      const AutotuneTable& tuning, const at::Device& device, LinearParallelGroup parallel,
      std::shared_ptr<NcclGroup> group, std::shared_ptr<TopkV2Ops> topk,
      std::shared_ptr<MultimemAllGatherer> gatherer, LinearAttnBackends backends,
      const std::string& moe_backend, std::optional<DpAttentionLogitsContext> dp_attention,
      bool enable_dp_lm_head, std::int64_t ep_size)
      : parallel_(parallel), directory_(directory), config_(config), pools_(std::move(pools)),
        kernels_(std::move(kernels)), tuning_(tuning), group_(std::move(group)),
        topk_(std::move(topk)), quant_(get_quant_config(directory, glm5_next_packed_modules_mapping(),
                                                     &glm5_next_hf_to_native_mapper())),
        gatherer_(std::move(gatherer)), flashinfer_prefill_(backends.prefill == "flashinfer"),
        dp_attention_(std::move(dp_attention)), enable_dp_lm_head_(enable_dp_lm_head) {
    config.validate_tensor_parallel_size(parallel.world_size);
    if (!kernels_ || !topk_)
      throw std::invalid_argument("GLM model requires kernels and top-k");
    if (pools_.requests || pools_.dsa || pools_.kda) bind_pools(pools_);
    if ((parallel.world_size > 1 && !group_) || (group_ &&
        (!group_->process_rank_mode() || group_->rank() != parallel.rank_in_group ||
         group_->world_size() != parallel.world_size)))
      throw std::invalid_argument("GLM model requires its matching process-rank TP group");
    auto* fp4 = dynamic_cast<ModelOptFp4Config*>(quant_.get());
    const bool fp8 = dynamic_cast<Fp8Config*>(quant_.get()) != nullptr;
    if (!fp4 && !fp8) throw std::invalid_argument("GLM model requires an NVFP4 ModelOpt or block-FP8 checkpoint");
    int capability_major = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&capability_major, cudaDevAttrComputeCapabilityMajor, device.index()));
    fused_shared_experts_ = resolve_shared_experts_config(
        moe_runner_disables_shared_expert_fusion(moe_backend) || ep_size > 1 || fp8,
        [&] { return glm5_next_shared_experts_fusion_disable_reason(config, fp4, capability_major); },
        [&] { return config.integer("n_shared_experts"); }).num_fused_shared_experts;
    const auto hidden = config.integer("hidden_size"), vocab = config.integer("vocab_size");
    attn_group_ = group_;
    auto attn_parallel = parallel;
    if (dp_attention_) {
      const auto& dp = *dp_attention_;
      // Validate the shared worker/group contract before allocating parameters.
      (void)LogitsProcessor({vocab, {}, {}, true, false, false, enable_dp_lm_head_},
          kernels_.get(), 2048, dp_attention_);
      if (dp.tp_group != group_ || dp.config.hidden_size != hidden)
        throw std::invalid_argument("GLM DP context differs from model TP/hidden geometry");
      attn_group_ = dp.attn_tp_group;
      attn_parallel = {attn_group_->rank(), attn_group_->world_size()};
      config.validate_tensor_parallel_size(attn_parallel.world_size);
    } else if (enable_dp_lm_head_) {
      throw std::invalid_argument("GLM attention LM head requires a DP context");
    }
    VocabParallelOptions options{.quant_config = quant_.get(), .prefix = "model.embed_tokens",
        .device = device, .tp_group = parallel, .kernels = kernels_.get(), .tuning = &tuning_};
    // Embeddings are unquantized; only the head uses quant_config.
    auto embedding_options = options; embedding_options.quant_config = nullptr;
    // Vocab shards and reduction use attention TP.
    embedding_options.use_attn_tp_group = dp_attention_.has_value();
    embedding_options.attn_tp_group = attn_parallel;
    embedding_ = std::make_unique<VocabParallelEmbedding>(vocab, hidden, embedding_options);
    weights_.add(*embedding_, "model.embed_tokens");
    auto stage_group=group_ ? group_ : NcclGroup::create_process_group(device.index(),0,1,ncclUniqueId{});
    auto stage_attn_group=attn_group_ ? attn_group_ : stage_group;
    DpAttentionConfig dp=dp_attention_ ? dp_attention_->config :
        DpAttentionConfig{ParallelTopology(parallel.world_size,1,ep_size),parallel.rank_in_group,hidden};
    if (dp.topology.moe_ep_size() != ep_size)
      throw std::invalid_argument("GLM DP context differs from the model's expert-parallel size");
    // With a row transport, each rank runs the unfused shared expert on its own
    // rows.
    const bool local_shared = dp_attention_ && dp_attention_->row_transport && dp.topology.attn_dp_size() > 1 &&
        dp.topology.attn_tp_size() == 1 && !fused_shared_experts_ && config.integer("n_shared_experts");
    auto gather_hook = local_shared ? std::make_shared<Glm5NextGatherHook>() : nullptr;
    std::shared_ptr<DpPackedRowGather> packed_gather;
    if (local_shared && moe_backend == "flashinfer_trtllm") {
      // A quantized row, its scales (E4M3 per 16 NVFP4 values, fp32 per 128
      // FP8 values) and its experts' int32 ids and fp32 weights.
      const auto row_bytes = (fp8 ? hidden + hidden / 32 : hidden / 2 + hidden / 16) +
          config.integer("num_experts_per_tok") * 8;
      packed_gather = DpPackedRowGather::make(dp_attention_->tp_group, *kernels_, row_bytes,
                                              dp_attention_->row_transport_rows);
      if (parallel.rank_in_group == 0)
        std::cerr << "GLM5Next decode MoE rows: " << (packed_gather ? "quantized" : "BF16") << '\n';
    }
    auto stack = glm5_next_layer_stack(dp, stage_group, stage_attn_group, *kernels_,
        dp_attention_ ? dp_attention_->row_transport : nullptr, gather_hook);
    // One alt stream for the model, used by the MoE layers' dual-stream shared
    // expert under graph capture.
    alt_stream_ = c10::cuda::getStreamFromPool(false, device.index());
    std::size_t pool_layer = 0;
    for (std::int64_t i = 0; i < config.integer("num_hidden_layers"); ++i) {
      const auto prefix = "model.layers." + std::to_string(i);
      Glm5NextDecoderLayer::Branch attention;
      if (config.is_kda_layer(i)) {
        auto layer = std::make_unique<Glm5NextLinearAttention>(weights_, config, quant_.get(),
            prefix + ".self_attn", i, pool_layer++, kernels_.get(), &tuning_, device, attn_parallel, at::kBFloat16, backends);
        attention = [this, p = layer.get()](const at::Tensor& hidden) {
          // A KDA layer clears the carried top-k indices.
          carried_topk_ = at::Tensor();
          return p->forward(hidden, *batch_, metadata_.linear, *pools_.kda, &metadata_.track, prefill_metadata_);
        };
        linear_.push_back(std::move(layer));
      } else {
        auto layer = std::make_unique<Glm5NextAttention>(weights_, config, quant_.get(),
            prefix + ".self_attn", i, *kernels_, device, attn_parallel);
        attention = [this, p = layer.get()](const at::Tensor& hidden) {
          return p->forward(hidden, *batch_, *pools_.dsa, *topk_, carried_topk_);
        };
        full_.push_back(std::move(layer));
      }
      layers.push_back(std::make_shared<Glm5NextDecoderLayer>(weights_, config, quant_.get(), fused_shared_experts_, prefix, i,
          *kernels_, device, parallel.rank_in_group, parallel.world_size,
          std::move(attention), moe_backend, alt_stream_, dp.topology.moe_ep_size(), local_shared));
      if (local_shared) layers.back()->bind_local_moe(stage_group, gather_hook, packed_gather,
          dp_attention_->row_transport);
      // The linear-attention group is attention TP without CP/TP sharing.
      layers.back()->bind_stages(stack,config.is_sparse_layer(i),config.is_sparse_layer(i+1),
          false,attn_parallel.rank_in_group,attn_parallel.world_size);
    }
    stack.close();
    // Glm5NextModel constructs its final norm after the decoder layers;
    // Glm5NextForConditionalGeneration then constructs the output head.
    norm_ = std::make_unique<RMSNorm>(weights_, "model.norm.weight", hidden,
        config.text_config().object().at("rms_norm_eps").number(), *kernels_, device);
    options.prefix = "lm_head";
    options.use_attn_tp_group = enable_dp_lm_head_;
    options.attn_tp_group = attn_parallel;
    head_ = std::make_unique<ParallelLMHead>(vocab, hidden, options);
    if (config.text_config().object().at("tie_word_embeddings").boolean()) {
      if (head_->parameter_names() != std::vector<std::string>{"weight"})
        throw std::invalid_argument("GLM tied quantized LM head is not supported");
      head_->param("weight").data = embedding_->param("weight").data;
    } else weights_.add(*head_, "lm_head");
    // The model's checkpoint iterator builds this mapping once, with no layer
    // prefix. Keep each module's scoped loaders; the substituted source name
    // still includes the layer and selects its registered destination.
    weights_.expert_params_mapping = FusedMoE::make_expert_params_mapping("gate_proj",
        "down_proj", "up_proj", config.integer("n_routed_experts") + fused_shared_experts_);
    vision_ = std::make_unique<Glm5NextVisionWeights>(weights_, config, quant_.get(), device,
        attn_parallel, kernels_.get(), &tuning_);
  }
  void load() {
    TorchCheckpoint checkpoint(directory_);
    glm5_next_load_checkpoint(weights_, checkpoint, config_.integer("num_hidden_layers"), true,
        config_.integer("n_routed_experts"), fused_shared_experts_);
  }
  void bind_pools(Glm5NextPools pools) {
    if (!pools.requests || !pools.dsa || !pools.kda)
      throw std::invalid_argument("GLM model requires all hybrid pools");
    if (batch_) throw std::logic_error("GLM cannot rebind pools after a forward");
    pools_ = std::move(pools);
  }
  void prepare(ForwardBatch& b, const std::vector<std::int64_t>& slots) {
    if (!pools_.requests || !pools_.dsa || !pools_.kda)
      throw std::logic_error("GLM forward before profiled pool binding");
    metadata_ = make_glm5_next_forward_metadata(b, slots, pools_.kda->capacity(),
        config_.text_config().object().at("linear_attn_config").object().at("short_conv_kernel_size").integer() - 1,
        pools_.requests->size(), flashinfer_prefill_);
    metadata_.linear.backend = &get_attn_backend();
    prefill_metadata_=nullptr;
    if(b.prefill_cuda_graph_num_tokens>0) {
      auto& graph=prefill_metadata_by_bucket_[b.prefill_cuda_graph_num_tokens];
      if (!graph) {
        graph = std::make_unique<KDAPrefillGraphMetadata>(b.prefill_cuda_graph_num_tokens, pools_.mamba_extra_buffer,
            b.device, kda_prefill_graph_request_limit(pools_.requests->size()), flashinfer_prefill_);
        // One buffer for every layer and bucket: the graphs replay one at a time.
        const auto state = pools_.kda->kda_temporal_state(0);
        const auto planes = 3 * b.prefill_cuda_graph_num_tokens * state.size(1) * state.size(3);
        if (!prefill_planes_.defined() || prefill_planes_.numel() < planes)
          prefill_planes_ = at::empty({planes}, at::TensorOptions().device(b.device).dtype(at::kBFloat16));
        graph->planes = prefill_planes_;
      }
      std::vector<std::int64_t> track_lengths(b.batch_size,-1), destinations(b.batch_size,0);
      if(b.mamba_track_seqlens_cpu) track_lengths=*b.mamba_track_seqlens_cpu;
      if(b.mamba_track_indices_cpu) destinations=*b.mamba_track_indices_cpu;
      if(b.mamba_track_mask_cpu) for(std::int64_t i=0;i<b.batch_size;++i)
        if(!(*b.mamba_track_mask_cpu)[i]) track_lengths[i]=-1;
      graph->fill(std::vector<std::int64_t>(b.extend_seq_lens_cpu->begin(),b.extend_seq_lens_cpu->end()),
          std::vector<std::int64_t>(b.extend_prefix_lens_cpu->begin(),b.extend_prefix_lens_cpu->end()),
          metadata_.linear.cache_indices,track_lengths,destinations,
          config_.text_config().object().at("linear_attn_config").object().at("short_conv_kernel_size").integer()-1);
      prefill_metadata_=graph.get();
    }
    carried_topk_ = at::Tensor(); batch_ = &b;
  }
  void prepare_graph(ForwardBatch& b, const Glm5NextForwardMetadata& metadata) {
    prefill_metadata_=nullptr;
    metadata_ = metadata;
    metadata_.linear.backend = &get_attn_backend();
    carried_topk_ = at::Tensor(); batch_ = &b;
  }
  at::Tensor embed(ForwardBatch& b) {
    auto hidden = b.input_embeds.defined() ? b.input_embeds : embed_tokens(b.input_ids);
    layer_boundary::residual_batch::start(b);
    return hidden;
  }
  at::Tensor embed_tokens(const at::Tensor& ids) {
    auto hidden = embedding_->forward(ids);
    if (attn_group_) {
      std::vector<at::Tensor> values{hidden}; attn_group_->all_reduce_sum(values); hidden = values.front();
    }
    return hidden;
  }
  void prepare_vision(std::string_view mm_attention_backend) {
    vision_->prepare_attention(*kernels_,mm_attention_backend);
    vision_attention_ready_=true;
  }
  std::vector<at::Tensor> encode_images(std::span<const MultimodalDataItem* const> items) {
    if (items.empty()) return {};
    if (!vision_attention_ready_)
      throw std::logic_error("GLM vision attention must be prepared before encoding images");
    const at::Device device(at::kCUDA,kernels_->device_index());
    std::vector<at::Tensor> patches;
    Glm5NextVisionModel::Grid grids;
    for (const auto* item:items) {
      if (!item || item->modality!="image")
        throw std::invalid_argument("GLM vision supports image items only");
      patches.push_back(multimodal_tensor(item->feature,device,at::kBFloat16));
      const auto& grid=item->model_specific_data.at("image_grid_thw");
      if (grid.dtype!="int64" || grid.shape!=std::vector<std::int64_t>{1,3})
        throw std::invalid_argument("GLM vision requires one image_grid_thw per item");
      grid.validate();
      std::array<std::int64_t,3> dimensions;
      std::memcpy(dimensions.data(),grid.data.data(),sizeof(dimensions));
      if (dimensions[0]!=1) throw std::invalid_argument("GLM video inputs are unsupported");
      grids.push_back(dimensions);
    }
    const auto reduce=[this](at::Tensor value) {
      if (!attn_group_) return value;
      std::vector<at::Tensor> values{std::move(value)};
      attn_group_->all_reduce_sum(values);return values.front();
    };
    const auto prepared=vision_->prepare(at::cat(patches),grids);
    const auto encoded=vision_->forward(*prepared,reduce);
    std::vector<at::Tensor> result;
    std::int64_t offset=0;
    const auto merge=config_.vision_config().at("spatial_merge_size").integer();
    for (const auto& grid:grids) {
      const auto count=grid[0]*(grid[1]/merge)*(grid[2]/merge);
      // An image cache entry must not retain storage for the packed batch.
      result.push_back(encoded.narrow(0,offset,count).clone());offset+=count;
    }
    if (offset!=encoded.size(0)) throw std::invalid_argument("GLM vision output token count differs from grids");
    return result;
  }
  at::Tensor head_logits(const at::Tensor& hidden) {
    ForwardBatch b;
    b.forward_mode = ForwardMode::DECODE;
    b.batch_size = hidden.size(0);
    return process_logits(hidden,b).next_token_logits;
  }
  at::Tensor draft_head_logits(const at::Tensor& selected, const ForwardBatch& batch) {
    // Draft callers already selected the rows to project.
    ForwardBatch head_batch;
    head_batch.forward_mode = ForwardMode::DECODE;
    head_batch.global_num_tokens_for_logprob_cpu = batch.global_num_tokens_for_logprob_cpu;
    head_batch.global_num_tokens_for_logprob_gpu = batch.global_num_tokens_for_logprob_gpu;
    head_batch.global_dp_buffer_len = batch.global_dp_buffer_len;
    return process_logits(selected, head_batch).next_token_logits;
  }
  at::Tensor topk_indices() const { return carried_topk_; }
  const VocabParallelEmbedding& input_embeddings() const { return *embedding_; }
  const ParallelLMHead& lm_head() const { return *head_; }
  LogitsProcessorOutput logits(const at::Tensor& hidden, ForwardBatch& b,
                               const AuxHiddenStates& aux = {}) {
    return process_logits(is_idle(b.forward_mode) ? hidden : norm_->forward(hidden),b,aux);
  }
  LogitsProcessorOutput process_logits(const at::Tensor& normalized, ForwardBatch& b,
                                       const AuxHiddenStates& aux = {}) {
    LogitsProcessor processor({config_.integer("vocab_size"), {}, {},
        dp_attention_.has_value(), false, false, enable_dp_lm_head_}, kernels_.get(),
        2048, dp_attention_);
    LogitsProcessor::Gather gather;
    if (group_) gather = [this](const std::vector<at::Tensor>& shards) {
      return gatherer_ ? (*gatherer_)(shards.front()) : group_->all_gather(shards);
    };
    return processor.forward(normalized, LogitsMetadata::from_forward_batch(b),
        {[this](const at::Tensor& x) { return head_->logits(x); }}, gather, aux);
  }
  std::vector<std::shared_ptr<Glm5NextDecoderLayer>> layers;
  RotaryEmbedding& vision_rotary_embedding() const { return vision_->rotary_embedding(); }
  std::int64_t omitted_resident_bytes(std::int64_t context,
      std::int64_t steps, std::int64_t drafts) const {
    auto bytes = vision_->omitted_resident_bytes(context, steps, drafts);
    for (const auto& layer : layers) bytes += layer->omitted_resident_bytes();
    return bytes;
  }
 private:
  LinearParallelGroup parallel_;
  std::filesystem::path directory_;
  Glm5NextConfig config_;
  Glm5NextPools pools_;
  std::shared_ptr<PackageKernels> kernels_;
  AutotuneTable tuning_;
  std::shared_ptr<NcclGroup> group_;
  std::shared_ptr<TopkV2Ops> topk_;
  std::unique_ptr<QuantizationConfig> quant_;
  ModelWeights weights_;
  std::unique_ptr<VocabParallelEmbedding> embedding_;
  std::unique_ptr<ParallelLMHead> head_;
  std::unique_ptr<RMSNorm> norm_;
  std::unique_ptr<Glm5NextVisionWeights> vision_;
  bool vision_attention_ready_=false;
  std::shared_ptr<MultimemAllGatherer> gatherer_;
  bool flashinfer_prefill_;
  std::optional<DpAttentionLogitsContext> dp_attention_;
  bool enable_dp_lm_head_ = false;
  std::shared_ptr<NcclGroup> attn_group_;
  std::int64_t fused_shared_experts_ = 0;
  std::optional<c10::cuda::CUDAStream> alt_stream_;
  std::vector<std::unique_ptr<Glm5NextLinearAttention>> linear_;
  std::vector<std::unique_ptr<Glm5NextAttention>> full_;
  Glm5NextForwardMetadata metadata_;
  ForwardBatch* batch_ = nullptr;
  at::Tensor carried_topk_;
  std::map<std::int64_t,std::unique_ptr<KDAPrefillGraphMetadata>> prefill_metadata_by_bucket_;
  KDAPrefillGraphMetadata* prefill_metadata_=nullptr;
  at::Tensor prefill_planes_;
};
}  // namespace
Glm5NextModelBindings make_glm5_next_model_bindings(const std::filesystem::path& directory,
    const Glm5NextConfig& config, Glm5NextPools pools, std::shared_ptr<PackageKernels> kernels,
    const AutotuneTable& tuning, const at::Device& device, LinearParallelGroup parallel,
    std::shared_ptr<NcclGroup> group, std::shared_ptr<TopkV2Ops> topk,
    std::shared_ptr<MultimemAllGatherer> gatherer, LinearAttnBackends backends,
    std::string moe_backend, std::optional<DpAttentionLogitsContext> dp_attention,
    bool enable_dp_lm_head, std::int64_t ep_size) {
  auto model = std::make_shared<Glm5NextModel>(directory, config, std::move(pools),
      std::move(kernels), tuning, device, parallel, std::move(group), std::move(topk),
      std::move(gatherer), std::move(backends), moe_backend, dp_attention,
      enable_dp_lm_head, ep_size);
  Glm5NextModelBindings b;
  b.rotary_cache_reservation.caches = {&model->vision_rotary_embedding()};
  b.load_weights = [model] { model->load(); };
  b.omitted_resident_bytes = [model](std::int64_t context, std::int64_t steps, std::int64_t drafts) {
    return model->omitted_resident_bytes(context, steps, drafts);
  };
  b.bind_pools = [model](Glm5NextPools pools) { model->bind_pools(std::move(pools)); };
  b.prepare_attention = [model](ForwardBatch& f, const std::vector<std::int64_t>& slots) { model->prepare(f, slots); };
  b.prepare_graph_attention = [model](ForwardBatch& f, const Glm5NextForwardMetadata& m) { model->prepare_graph(f, m); };
  b.topk_indices = [model] { return model->topk_indices(); };
  b.embed_tokens = [model](const at::Tensor& ids) { return model->embed_tokens(ids); };
  b.prepare_vision = [model](std::string_view backend) { model->prepare_vision(backend); };
  b.encode_images = [model](std::span<const MultimodalDataItem* const> items) { return model->encode_images(items); };
  if (dp_attention) b.dp_draft_head_logits = [model](const at::Tensor& h, const ForwardBatch& batch) {
    return model->draft_head_logits(h, batch);
  };
  b.head_logits = [model](const at::Tensor& h) { return model->head_logits(h); };
  b.input_embeddings = [model]() -> const VocabParallelEmbedding& { return model->input_embeddings(); };
  b.lm_head = [model]() -> const ParallelLMHead& { return model->lm_head(); };
  b.embed = [model](ForwardBatch& f) { return model->embed(f); };
  b.logits = [model](const at::Tensor& h, ForwardBatch& f, const AuxHiddenStates& aux) {
    return model->logits(h, f, aux);
  };
  b.layers = model->layers;
  return b;
}
}  // namespace qvac_grid
