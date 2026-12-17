#include "qvac_grid/speculative/spec_info.h"
#include "qvac_grid/entrypoints/server_args.h"
// Compiled only when the DSA attention backend and GLM decoder layer headers
// exist (CMakeLists.txt).
#include "qvac_grid/models/glm5_next/glm5_next_executable_model.h"
#include "qvac_grid/models/glm5_next/glm5_next_decoder_layer.h"
#include "qvac_grid/models/glm5_next/glm5_next_memory.h"
#include "qvac_grid/models/glm5_next/glm5_next_tp_model_worker.h"
#include "qvac_grid/models/glm5_next/glm5_next_model.h"
#include "qvac_grid/models/glm5_next/glm5_next_eagle_backend.h"
#include "qvac_grid/models/glm5_next/glm5_next_draft_model.h"
#include "qvac_grid/layers/moe/method_config.h"
#include "qvac_grid/kernels/flash_attention_ops.h"
#include "qvac_grid/kernels/topk_ops.h"
#include "qvac_grid/managers/scheduler_options.h"
#include "qvac_grid/model_executor/memory_defaults.h"
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/distributed/dp_row_transport.h"
#include "qvac_grid/distributed/custom_all_reduce_dispatch.h"
#include "qvac_grid/kernels/cuda_kernel_capabilities.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/layers/attention/kda_attn_backend.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/utils/host_tensor.h"
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <iostream>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime_api.h>

namespace qvac_grid {
Glm5NextPools make_glm5_next_pools(const Glm5NextConfig& config,
    const Glm5NextRuntimeConfig& resolved, const at::Device& device,
    std::int64_t tokens, std::int64_t requests, std::int64_t recurrent,
    std::int64_t tail_extra_slots) {
  if (resolved.page_size<=0 || resolved.context_length<=0 || tokens <= 0 ||
      tokens % resolved.page_size || requests <= 0 || recurrent <= 0 ||
      resolved.local_linear_heads<=0 || resolved.linear_head_dim<=0 || resolved.convolution_length<=0)
    throw std::invalid_argument("GLM pools require profiled positive, page-aligned capacities");
  auto descriptor = glm5_next_dsa_pool_descriptor(config,resolved.page_size,tail_extra_slots);
  descriptor.dtype = resolved.kv_dtype == "fp8_e4m3" ? at::kFloat8_e4m3fn : at::kBFloat16;
  descriptor.size = tokens; descriptor.max_running_requests = requests;
  MemoryPoolBuildConfig build;
  build.device = device; build.max_running_requests = requests;
  build.context_length = resolved.context_length; build.max_total_tokens = tokens;
  build.recurrent_slots = recurrent; build.layout.dsa_pool = descriptor;
  const auto width = 3*resolved.local_linear_heads*resolved.linear_head_dim;
  build.kda_state = KDAStateDescriptor{width,resolved.convolution_length,resolved.local_linear_heads,
      resolved.linear_head_dim,resolved.linear_head_dim,at::kBFloat16,at::kFloat};
  build.kda_layers = resolved.kda_layers.size();
  if (resolved.replayssm_spec_cache_len) {
    build.layout.speculative_verify_steps = resolved.speculative_width;
    build.layout.speculative_verify_rows = requests + 1;
    build.layout.replayssm_spec_cache_len = resolved.replayssm_spec_cache_len;
  }
  auto pools = KVCacheConfigurator::configure(build);
  return {pools.requests, pools.dsa, pools.recurrent, resolved.mamba_extra_buffer};
}
std::unique_ptr<AttentionBackend> make_glm5_next_attention_backend(
    const Glm5NextConfig& config, const Glm5NextPools& pools,
    const PackageKernels& kernels, const AutotuneTable& tuning,
    std::shared_ptr<FlashAttentionOps> ops, std::shared_ptr<TopkV2Ops> indexer,
    bool use_gdc, std::int64_t tp, LinearAttnBackends backends, DsaAttentionOptions options) {
  config.validate_tensor_parallel_size(tp);
  if (!pools.dsa || !pools.requests || !pools.kda || !indexer)
    throw std::invalid_argument("GLM hybrid backend requires DSA/indexer and KDA pools/operations");
  options.index_topk = config.integer("index_topk");
  options.local_heads = config.integer("num_attention_heads")/tp;
  options.use_gdc = use_gdc;
  const auto& linear_config = config.text_config().object().at("linear_attn_config").object();
  std::optional<double> lower;
  if (const auto i = linear_config.find("gate_lower_bound"); i != linear_config.end() && !i->second.is_null())
    lower = i->second.number();
  AttentionBackendContext context;
  context.bind(DsaAttentionBackendParameters{*pools.dsa, *pools.requests, kernels,
      std::move(ops), options, std::move(indexer)});
  context.bind(KDAAttentionBackendParameters{kernels, tuning, std::move(backends), lower});
  AttentionBackendConfig backend_config;
  backend_config.hybrid_kda = true;
  backend_config.use_mla_backend = true;
  backend_config.full_attention_layer_ids = config.full_attention_layer_ids();
  auto backend = attention_backend_registry().build({"dsa", "dsa", false}, backend_config, context);
  // The model owns the KDA pool; the shared verify commit reads it through
  // the recurrent backend, as Qwen3.5 binds its GDN pool.
  const auto& hybrid = dynamic_cast<const HybridLinearAttnBackend&>(*backend);
  for (auto* child : hybrid.children())
    if (auto* linear = dynamic_cast<MambaAttnBackendBase*>(child)) linear->bind_state_pool(kernels, *pools.kda);
  return backend;
}
Glm5NextExecutableModel::Glm5NextExecutableModel(Glm5NextConfig config,
    Glm5NextModelBindings bindings)
    : vocab_size_(config.integer("vocab_size")), bindings_(std::move(bindings)) {
  const auto full = config.full_attention_layer_ids();
  const auto recurrent = config.linear_layer_ids();
  full_layer_ids_.assign(full.begin(), full.end());
  recurrent_layer_ids_.assign(recurrent.begin(), recurrent.end());
  if (!bindings_.load_weights ||
      !bindings_.embed || !bindings_.logits || !bindings_.prepare_attention ||
      bindings_.layers.size()!=static_cast<std::size_t>(config.integer("num_hidden_layers")) ||
      std::any_of(bindings_.layers.begin(),bindings_.layers.end(),[](const auto& p){return !p;}))
    throw std::invalid_argument("GLM executable requires all target layers and loader bindings");
  const auto& rope=config.text_config().at("rope_scaling");
  mrope_=!rope.is_null() && rope.object().contains("mrope_section");
  hc_mult_=config.text_config().object().at("mhc").boolean() ? config.integer("hc_mult") : 1;
  layers_to_capture_.assign(bindings_.layers.size(), false);
}
void Glm5NextExecutableModel::set_dflash_layers_to_capture(std::span<const std::int64_t> ids) {
  // Capturing before layer k + 1 gives the completed output of layer k.
  std::fill(layers_to_capture_.begin(), layers_to_capture_.end(), false);
  for (const auto id : ids) layers_to_capture_.at(static_cast<std::size_t>(id + 1)) = true;
  dflash_capture_ = true;
}
void Glm5NextExecutableModel::set_speculative_draft_layout(const ModelMemoryLayout& layout) {
  if (pools_.requests || !dflash_capture_ || layout.attention_layers.empty())
    throw std::logic_error("external draft layout must precede GLM pool allocation on a DFLASH target");
  external_draft_layout_ = layout;
}
const VocabParallelEmbedding& Glm5NextExecutableModel::get_input_embeddings() const {
  if (!bindings_.input_embeddings) throw std::logic_error("GLM embedding binding is missing");
  return bindings_.input_embeddings();
}
const ParallelLMHead& Glm5NextExecutableModel::lm_head() const {
  if (!bindings_.lm_head) throw std::logic_error("GLM lm_head binding is missing");
  return bindings_.lm_head();
}
at::Tensor Glm5NextExecutableModel::forward_layers(at::Tensor hidden, ForwardBatch& batch,
    AuxHiddenStateList* aux) {
  for (std::size_t i = 0; i < bindings_.layers.size(); ++i) {
    layer_boundary::StageCall::Capture capture;
    // hc_contract (the mean over the mHC copies) of the residual the attention
    // boundary reads; it allocates, so owned.
    if (aux && layers_to_capture_[i])
      capture = [this, aux](const at::Tensor& value, bool) {
        aux->capture(value.unflatten(-1, {hc_mult_, -1}).mean(-2), true);
      };
    hidden = bindings_.layers[i]->forward(hidden, batch, std::move(capture));
  }
  return hidden;
}
void Glm5NextExecutableModel::bind_pools(Glm5NextPools pools) {
  if (!loaded_ || pools_.requests || !pools.requests || !pools.dsa || !pools.kda)
    throw std::logic_error("GLM binds its profiled DSA/KDA pools once, after loading");
  pools_ = std::move(pools);
  rows_.resize(pools_.requests->size()+1);
  recurrent_slots_.resize(rows_.size(),0);
  if (bindings_.bind_pools) bindings_.bind_pools(pools_);
}
void Glm5NextExecutableModel::alloc_memory_pool() {
  if (!pools_.requests)
    throw std::logic_error("GLM alloc_memory_pool requires its profiled pools");
}
void Glm5NextExecutableModel::set_mtp_draft_device_pools(
    std::vector<std::shared_ptr<DSATokenToKVPool>> pools) {
  if (!pools_.dsa || std::any_of(pools.begin(), pools.end(), [](const auto& p) { return !p; }))
    throw std::logic_error("GLM draft pools follow the target's bound pools");
  mtp_draft_device_pools_ = std::move(pools);
}
HiCacheDevicePools Glm5NextExecutableModel::get_hicache_device_pools(
    std::shared_ptr<const PackageKernels> kernels) const {
  if (!pools_.dsa || !pools_.kda || !kernels)
    throw std::logic_error("HiCache requires bound MLA/recurrent pools and a verified package");
  HiCacheDevicePools result;
  result.full = HiCacheMLADevicePool{pools_.dsa, full_layer_ids_, mtp_draft_device_pools_};
  result.state = HiCacheMambaDevicePool{pools_.kda, recurrent_layer_ids_};
  result.kernels = std::move(kernels);
  return result;
}
Glm5NextExecutableModel::~Glm5NextExecutableModel() = default;
void Glm5NextExecutableModel::load_weights() {
  if (loaded_) throw std::logic_error("GLM weights are already loaded");
  bindings_.load_weights(); loaded_=true;
}
void Glm5NextExecutableModel::prepare_multimodal_inputs(ForwardBatch& batch) {
  // Glm5NextForConditionalGeneration uses scalar positions unless the
  // checkpoint selects M-RoPE. Processor 3-axis metadata is still transported.
  if (mrope_) throw std::invalid_argument("GLM image M-RoPE execution is not qualified");
  mm_embedding_.prepare(batch,{vocab_size_,bindings_.embed_tokens,bindings_.encode_images});
}
ModelRunnerOutput Glm5NextExecutableModel::forward(ForwardBatch& batch, std::int64_t split) {
  if (!loaded_) throw std::logic_error("GLM forward before weight loading");
  const bool verify = is_target_verify(batch.forward_mode);
  if (split!=1 || (batch.forward_mode!=ForwardMode::EXTEND && batch.forward_mode!=ForwardMode::DECODE &&
      batch.forward_mode!=ForwardMode::IDLE && !verify))
    throw std::invalid_argument("GLM G5 composition supports ordinary unsplit extend/decode/verify only");
  ModelRunnerOutput result;
  if (batch.forward_mode==ForwardMode::IDLE && !batch.global_num_tokens_cpu) return result;
  // Batches beyond the KDA tables' capacity were already left eager by the
  // runner's can_replay_locally (prefill_graph_init's max_batch_size).
  // A FULL/LAST capture returns the auxiliary states with the logits.
  AuxHiddenStateList aux;
  auto* captured = dflash_capture_ && batch.capture_hidden_mode != CaptureHiddenMode::NULL_MODE
      ? &aux : nullptr;
  const auto finish = [&](const at::Tensor& hidden) {
    result.logits_output=bindings_.logits(hidden,batch,
        captured ? AuxHiddenStates{aux.values} : AuxHiddenStates{});
    result.state_updated=true;
    return result;
  };
  if (verify) {
    // Uniform verify on a runner-planned batch (external DFLASH block,
    // DFlashVerifyInput). NEXTN's typed input keeps forward_target_verify.
    if (!verify_width_ || !batch.spec_info ||
        batch.spec_info->uniform_verify_tokens() != verify_width_ ||
        dynamic_cast<const Glm5NextVerifyInput*>(batch.spec_info.get()))
      throw std::invalid_argument("GLM uniform verify requires its reserved width and an external verify input");
    if (!batch.forward_metadata_ready)
      throw std::logic_error("GLM verify requires runner-planned attention metadata");
    bindings_.prepare_attention(batch,recurrent_slots_);
    publish_verify_state_slots(batch);
    return finish(forward_layers(bindings_.embed(batch),batch,captured));
  }
  if(batch.prefill_cuda_graph_num_tokens>0)
    return finish(forward_prefill_graph(batch,false,captured));
  // ModelRunner planned this eager batch's forward metadata.
  if (!batch.forward_metadata_ready && !is_idle(batch.forward_mode))
    throw std::logic_error("GLM eager forward requires runner-planned attention metadata");
  bindings_.prepare_attention(batch,recurrent_slots_);
  return finish(forward_layers(bindings_.embed(batch),batch,captured));
}
void Glm5NextExecutableModel::publish_verify_state_slots(const ForwardBatch& batch) {
  // MambaAttnBackendBase forward metadata: the working slots the shared
  // update_mamba_state_after_mtp_verify commits into after acceptance.
  std::vector<std::int32_t> working;  // int32 slot ids, as the graph adapters stage
  working.reserve(batch.req_pool_indices_cpu.size());
  for (const auto row : batch.req_pool_indices_cpu)
    working.push_back(static_cast<std::int32_t>(recurrent_slots_.at(row)));
  publish_verify_state_slots(host_tensor(working, at::kInt, batch.device), batch.mamba_track_indices);
}
void Glm5NextExecutableModel::publish_verify_state_slots(const at::Tensor& slots,
    const at::Tensor& track_indices) {
  for (auto* child : get_attn_backend().children())
    if (auto* linear = dynamic_cast<MambaAttnBackendBase*>(child))
      linear->set_forward_state_slots({slots, track_indices, {}});
}
void Glm5NextExecutableModel::prepare_sequence(std::int64_t row, std::int64_t, std::int64_t recurrent) {
  if (row<=0 || row>pools_.requests->size() || recurrent<0 || recurrent>pools_.kda->capacity())
    throw std::out_of_range("GLM request/recurrent slot outside profiled pools");
  recurrent_slots_.at(row)=recurrent;
}
void Glm5NextExecutableModel::begin_external_sequence(std::int64_t row, std::int64_t) {
  if (recurrent_slots_.at(row)<=0)
    throw std::logic_error("GLM active request requires its scheduler-assigned recurrent slot");
  if (rows_.at(row)) throw std::logic_error("GLM request row is already active");
  rows_[row]=pools_.requests->allocation(row);
}
void Glm5NextExecutableModel::assign_kv_locations(std::int64_t row, std::int64_t start,
    std::span<const std::int32_t> locations) {
  if (!rows_.at(row)) throw std::logic_error("GLM KV placement on an inactive row");
  // Placement is already in the scheduler/runner-owned request table.
  (void)start; (void)locations;
}
void Glm5NextExecutableModel::end_sequence(std::int64_t row) {
  rows_.at(row).reset();
  recurrent_slots_.at(row)=0;
}
void Glm5NextExecutableModel::copy_recurrent_slot(std::int64_t src, std::int64_t dst) { pools_.kda->copy_slot(src,dst); }
void Glm5NextExecutableModel::clear_recurrent_slot(std::int64_t slot) { pools_.kda->clear_slot(slot); }
void Glm5NextExecutableModel::reset_state() {
  for (std::size_t i=1;i<rows_.size();++i) end_sequence(i);
  // Clear the shared pool, including padding, in one operation. clear_slot
  // intentionally accepts only active slots 1..capacity.
  if (pools_.kda) pools_.kda->clear();
}
ModelFactory make_glm5_next_model_factory(Glm5NextConfig config,
    Glm5NextModelBindings bindings) {
  ModelFactory factory;
  // The model owns the typed DSA/KDA pool bundle (Glm5NextPools), bound in
  // alloc_memory_pool, not a second allocator/cache policy.
  auto pending=std::make_shared<std::optional<Glm5NextModelBindings>>(std::move(bindings));
  factory.make_model=[config=std::move(config),pending](ModelRunner&) mutable {
    if (!*pending) throw std::logic_error("GLM ModelFactory may construct only one rank model");
    auto model=std::make_unique<Glm5NextExecutableModel>(config,std::move(**pending));
    pending->reset(); return model;
  };
  return factory;
}
namespace {
Glm5NextExecutableModel& glm5_next_model(ModelRunner& runner) {
  return dynamic_cast<Glm5NextExecutableModel&>(runner.model());
}
TpModelWorker::Info glm5_next_worker_info(const Glm5NextConfig& config,
    const Glm5NextRuntimeConfig& resolved, const Glm5NextPools& pools) {
  const auto& dsa=pools.dsa->descriptor();
  TpModelWorker::Info info;
  info.vocab_size=config.integer("vocab_size");
  const auto& eos=config.text_config().object().at("eos_token_id");
  if (eos.is_integer()) info.eos_token_ids.push_back(eos.integer());
  else if (!eos.is_null()) for (const auto& id:eos.array()) info.eos_token_ids.push_back(id.integer());
  info.kv_page_size=dsa.page_size; info.kv_page_count=dsa.size/dsa.page_size;
  info.recurrent_state_capacity=pools.kda->capacity(); info.recurrent_chunk_size=64;
  info.enable_mamba_extra_buffer=resolved.mamba_extra_buffer;
  info.max_running_requests=pools.requests->size();
  info.image_speculative_mode=ImageSpeculativeMode::PrefillOnly;
  return info;
}
}  // namespace
std::unique_ptr<Glm5NextTpModelWorker> make_glm5_next_tp_worker(
    ModelRunnerConfig runner_config, const Glm5NextConfig& config,
    const Glm5NextRuntimeConfig& resolved, Glm5NextPools pools,
    Glm5NextModelBindings bindings, std::unique_ptr<AttentionBackend> backend) {
  if (!pools.requests || !pools.dsa || !pools.kda || !backend || !runner_config.sampling_kernels)
    throw std::invalid_argument("GLM TP worker requires profiled hybrid pools, backend and shared Sampler kernels");
  const auto& dsa=pools.dsa->descriptor();
  if (dsa.page_size!=resolved.page_size || runner_config.devices.size()!=1 ||
      runner_config.state_slots!=pools.requests->size()+1)
    throw std::invalid_argument("GLM TP worker requires matching DSA pages, request capacity and one device per rank");
  auto info=glm5_next_worker_info(config,resolved,pools);
  runner_config.request_pool = pools.requests;
  auto runner=std::make_unique<ModelRunner>(std::move(runner_config),
      make_glm5_next_model_factory(config,std::move(bindings)));
  runner->initialize();
  glm5_next_model(*runner).bind_pools(std::move(pools));
  runner->alloc_memory_pool();
  runner->init_attention_backends(std::move(backend));
  info.memory_usage=runner->memory_usage;
  return std::make_unique<Glm5NextTpModelWorker>(std::move(runner),std::move(info));
}
std::unique_ptr<TpModelWorker> make_glm5_next_profiled_worker(
    const ModelRuntimeContext& context, std::shared_ptr<AotKernelPackage> package) {
  const auto config = Glm5NextConfig::from_model_directory(context.model_directory);
  auto resolved = resolve_glm5_next_runtime_config(config, context);
  if (context.parallel.local_devices.size() != 1 || !package || !context.backend.random_seed)
    throw std::invalid_argument("GLM worker requires one local device, a verified package and resolved random seed");
  const auto device_index = context.parallel.local_devices.front();
  const at::Device device(at::kCUDA, device_index);
  int major = 0, minor = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_index));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device_index));
  resolve_glm5_next_device_config(resolved, config, context.backend, major, minor);
  const LinearAttnBackends linear_backends{resolved.linear_decode_backend,
      resolved.linear_prefill_backend, resolved.linear_verify_backend};
  auto kernels = std::make_shared<PackageKernels>(package, device_index);
  // DeepGEMM's FP8 kernels for every row count of a shape, compiled at its
  // first call on the first rank; the other ranks load them from the same
  // cache. Only block-FP8 checkpoints have such linears.
  if (context.parallel.tp_rank == 0)
    kernels->deep_gemm().set_fp8_precompile(deep_gemm_precompile_m_list(
        context.server_args && context.server_args->original_chunked_prefill_size != 0
            ? context.server_args->original_chunked_prefill_size : context.chunked_prefill_size));
  ModelRunnerConfig runner_config;
  runner_config.devices = context.parallel.local_devices;
  runner_config.profile_memory_before_load = true;
  runner_config.expert_location = ExpertLocationConfig{
      config.integer("num_hidden_layers"), config.integer("n_routed_experts")};
  runner_config.enable_torch_symm_mem = context.enable_torch_symm_mem;
  runner_config.collective_package = package.get();
  runner_config.disable_custom_all_reduce = context.disable_custom_all_reduce ||
      context.backend.enable_deterministic_inference;
  runner_config.communication_hidden_size = config.integer("hidden_size");
  runner_config.max_sequence_length = resolved.context_length;
  runner_config.sampling_kernels = kernels.get();
  runner_config.random_seed = *context.backend.random_seed;
  runner_config.sampling_backend = resolve_sampling_backend(
      context.backend.sampling_backend, context.backend.enable_deterministic_inference);
  // DFLASH capture layers are set before the target's weights load.
  if (resolved.external_draft) {
    if (!context.server_args) throw std::invalid_argument("GLM DFLASH requires the launch server arguments");
    runner_config.spec_aux_config = dflash_target_worker_startup(*context.server_args,
        config.integer("num_hidden_layers")).spec_aux_config;
  }
  const ParallelTopology topology(context.parallel.tp_size, context.parallel.attn_dp_size,
      context.parallel.ep_size);
  if (topology.attn_dp_size() > 1) {
    runner_config.dp_attention = DpAttentionConfig{
        topology, context.parallel.tp_rank, config.integer("hidden_size")};
    const auto& text = config.text_config().object();
    const auto pattern = text.find("hybrid_override_pattern");
    runner_config.dp_attention->max_len_with_idle =
        pattern != text.end() && !pattern->second.is_null();
    runner_config.dp_attention->hybrid_ssm = !config.linear_layer_ids().empty();
    runner_config.dp_attention->speculative = resolved.speculative_width > 0;
  }
  auto runner = std::make_unique<ModelRunner>(runner_config);
  auto group = runner->group();
  std::optional<DpAttentionLogitsContext> dp_logits;
  if (runner_config.dp_attention) {
    dp_logits = DpAttentionLogitsContext{
        *runner_config.dp_attention, group, runner->attention_tp_group()};
    // One TP rank per attention-DP shard: the MoE row gather and return ride
    // the custom all-reduce planes (collective; null on every rank when the
    // group or package cannot). A shard gathers at most its decode or verify
    // rows through it; larger gathers keep NCCL. Shared by the NEXTN draft.
    const bool transported = topology.attn_tp_size() == 1 &&
        DpRowTransport::packaged(*kernels, group->world_size());
    if (auto* reduce = group->custom_all_reduce(); reduce && transported &&
        context.chunked_prefill_size > 0) {
      // A whole prefill step's MoE return (every shard's chunk) over the
      // multicast pull plane.
      constexpr std::int64_t kMaxPullBytes = std::int64_t{1} << 30;
      const bool grown = reduce->reserve_pull_bytes(std::min(kMaxPullBytes,
          context.chunked_prefill_size * (topology.attn_dp_size() * config.integer("hidden_size") * 2 + 8)));
      if (context.parallel.tp_rank == 0)
        std::cerr << "GLM5Next prefill MoE return: " << (grown ? "pull plane, " : "NCCL, ")
                  << (reduce->max_pull_size() >> 20) << " MiB\n";
    }
    if (transported) {
      dp_logits->row_transport_rows = static_cast<std::int64_t>(context.requested_max_running_requests.value_or(
          context.max_running_requests)) * std::max<std::int64_t>(1, resolved.speculative_width);
      dp_logits->row_transport = DpRowTransport::make(group, *kernels, config.integer("hidden_size"),
          at::kBFloat16, dp_logits->row_transport_rows,
          /*reduce_scatter_any_size=*/true);
    }
    if (context.parallel.tp_rank == 0)
      std::cerr << "GLM5Next attention-DP MoE row transport: "
                << (dp_logits->row_transport ? "custom all-reduce planes" : "NCCL") << '\n';
  }
  auto tuning = std::make_shared<AutotuneTable>(kernels->data("tuning"), context.parallel.local_devices);
  auto topk = std::make_shared<TopkV2Ops>(*package, device_index);
  const auto pre = runner->pre_model_load_available_bytes();
  // ModelRunner first, then the startup phases in order. No pools exist before
  // profiling; vision parameters are real resident tensors loaded by the same
  // checkpoint iterator as the target.
  auto bindings = make_glm5_next_model_bindings(context.model_directory,
          config, {}, kernels, *tuning, device, {context.parallel.tp_rank, context.parallel.tp_size},
          group, topk, make_logits_gatherer(group, *kernels,
              context.requested_max_running_requests.value_or(0), resolved.speculative_width, 1),
          linear_backends, resolved.moe_runner_backend, dp_logits,
          context.server_args && context.server_args->enable_dp_lm_head, context.parallel.ep_size);
  bindings.rotary_cache_reservation.context_length = resolved.context_length;
  bindings.rotary_cache_reservation.speculative_steps =
      resolved.speculative_width ? context.speculative_num_steps : 0;
  bindings.rotary_cache_reservation.speculative_drafts = resolved.speculative_width;
  runner->initialize_model(make_glm5_next_model_factory(config, std::move(bindings)));
  auto& target = glm5_next_model(*runner);
  runner->initialize();
  // Vision attention modules load before profiling: the encoder backend is
  // resolved at model construction.
  target.bindings().prepare_vision(
      context.server_args ? context.server_args->mm_attention_backend : std::string());
  const KernelArtifactRecord* fa3 = nullptr;
  for (const auto& artifact : package->manifest().artifacts())
    if ((artifact.operation == "sgl_kernel_fwd" || artifact.operation == "sgl_fa3_fwd") &&
        artifact.abi_kind == "c10_dispatcher") {
      if (fa3) throw std::runtime_error("GLM package has ambiguous FA3 modules");
      fa3 = &artifact;
    }
  std::shared_ptr<FlashAttentionOps> ops;
  if (resolved.dsa_decode_backend == "fa3" || resolved.dsa_decode_backend == "flashinfer_mla_sparse") {
    if (!fa3) throw std::runtime_error("GLM package is missing FA3");
    ops = std::make_shared<FlashAttentionOps>(package->load_c10_dispatcher(*fa3));
  }
  std::unique_ptr<DraftTpModelWorker> draft;
  Glm5NextDraftModel* draft_model = nullptr;
  if (resolved.speculative_width && !resolved.external_draft) {
    auto reduce = [group](const at::Tensor& x) {
      std::vector<at::Tensor> values{x}; group->all_reduce_sum(values); return values.front();
    };
    ModelRunnerConfig dc;
    dc.devices=context.parallel.local_devices;dc.state_slots=2;
    dc.max_sequence_length=resolved.context_length;dc.init_collectives=false;dc.group=group;
    dc.dp_attention = runner_config.dp_attention;
    if (dc.dp_attention) {
      dc.attention_tp_group = runner->attention_tp_group();
      const auto& text = config.text_config().object();
      const auto pattern = text.find("mtp_hybrid_override_pattern");
      dc.dp_attention->hybrid_ssm = pattern != text.end() && !pattern->second.is_null();
    }
    auto draft_runner = std::make_unique<ModelRunner>(std::move(dc));
    draft_runner->initialize_draft_model([&](ModelRunner&) {
      auto model = std::make_unique<Glm5NextDraftModel>(context.model_directory, config, kernels,
        device, LinearParallelGroup{context.parallel.tp_rank, context.parallel.tp_size},
        nullptr, nullptr, ops, topk, target.bindings().embed_tokens, target.bindings().head_logits, reduce,
        // speculative_moe_backend_context: the draft experts take the
        // speculative runner; shared-expert fusion follows the target's.
        Glm5NextNextNMoeBackends{resolved.moe_runner_backend,
            resolve_speculative_moe_runner_backend(context.backend.speculative_moe_runner_backend,
                                                   resolved.moe_runner_backend)},
        dp_logits, context.server_args && context.server_args->enable_dp_lm_head,
        target.bindings().dp_draft_head_logits);
      draft_model = model.get();
      return model;
    });
    draft=std::make_unique<DraftTpModelWorker>(std::move(draft_runner));
    draft->runner().initialize();
    // The draft's largest eager forward: a target prefill chunk (draft
    // extend) or a verify-width batch.
    const std::int64_t chunk = context.chunked_prefill_size > 0 ? context.chunked_prefill_size
        : context.max_prefill_tokens > 0 ? context.max_prefill_tokens : resolved.context_length;
    draft_model->prepare_kernels(std::max<std::int64_t>(chunk,
        static_cast<std::int64_t>(context.max_running_requests) * resolved.speculative_width));
  }
  // Worker startup phases. Plain and NEXTN startups run them in order here; an
  // external DFLASH draft defers them to the shared create_worker, which runs
  // each on this target and then on the draft it built.
  struct Phases {
    std::int64_t post = 0;
    KvCacheConfiguratorOptions options;
    KvCacheConfiguration capacity;
    Glm5NextPools pools;
    DsaAttentionOptions dsa;
  };
  auto phases = std::make_shared<Phases>();
  auto shared_context = std::make_shared<ModelRuntimeContext>(context);
  ModelRunner* target_runner = runner.get();
  Glm5NextExecutableModel* target_model = &target;
  const auto alloc_target_pools = [=] {
    // alloc_memory_pool: profile the rank-minimum free memory, then the pools.
    const auto& ctx = *shared_context;
    auto& phase = *phases;
    phase.post = KVCacheConfigurator::minimum_available_bytes(ctx.parallel.local_devices, group);
    phase.options = glm5_next_cache_options(config, resolved, ctx, device_memory_capacity_mib(device_index));
    // An external DFLASH draft's paged KV adds its own bytes per target row.
    if (resolved.external_draft) {
      const auto& draft = target_model->external_draft_layout();
      if (!draft) throw std::logic_error("GLM DFLASH pools require the draft's KV layout");
      phase.options.layout.draft_attention_layers = draft->attention_layers;
    }
    phase.options.omitted_resident_bytes = target_model->bindings().omitted_resident_bytes(resolved.context_length,
        resolved.speculative_width ? ctx.speculative_num_steps : 0, resolved.speculative_width);
    phase.capacity = KVCacheConfigurator(phase.options).configure({pre, phase.post});
    phase.pools = make_glm5_next_pools(config, resolved, device, phase.capacity.max_total_tokens,
        phase.capacity.max_running_requests, phase.capacity.max_mamba_cache_size, resolved.speculative_width);
    target_runner->configure_request_capacity(phase.capacity.max_running_requests + 1);
    target_runner->bind_request_pool(phase.pools.requests);
    target_model->bind_pools(phase.pools);
    target_runner->alloc_memory_pool();
    // Resolved DSA attention arguments shared by the target and draft runners,
    // including dsa_backend's single process-wide TRT-LLM workspace.
    auto& dsa = phase.dsa;
    dsa.sparse_backend = resolved.dsa_decode_backend;
    dsa.dense_backend = dsa.sparse_backend == "flashinfer_mla_sparse" ? "fa3" : dsa.sparse_backend;
    dsa.use_gdc = cuda_arch_supports_pdl(device_index);
    dsa.max_queries = std::max<std::int64_t>(phase.capacity.max_running_requests,
        ctx.max_prefill_tokens > 0 ? ctx.max_prefill_tokens : 16384);
    if (dsa.sparse_backend == "trtllm")
      dsa.trtllm_workspace = at::empty({dsa.workspace_bytes}, at::TensorOptions().device(device).dtype(at::kByte));
    // An external verify block reserves its DSA tail rows and KDA per-step
    // snapshots here; NEXTN reserves them when its verify graphs capture.
    if (resolved.external_draft) target_model->reserve_verify(resolved.speculative_width);
  };
  const auto make_target_backend = [=] {
    return make_glm5_next_attention_backend(config, phases->pools, *kernels, *tuning, ops, topk,
        cuda_arch_supports_pdl(device_index), topology.attn_tp_size(), linear_backends, phases->dsa);
  };
  const auto worker_info = [=] {
    auto info = glm5_next_worker_info(config, resolved, phases->pools);
    info.mem_fraction_static = phases->options.mem_fraction_static;
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    auto& usage = target_runner->memory_usage;
    usage.weight_memory_usage_gb = (pre - phases->post) / gib;
    usage.startup_available_gpu_memory_gb = pre / gib;
    usage.kv_cache_memory_usage_gb = phases->pools.dsa->memory_usage_bytes() / gib;
    info.memory_usage = usage;
    return info;
  };
  if (resolved.external_draft) {
    // DFLASH: the shared worker builds the draft on this loaded target, then
    // runs pools, backends and graphs target-then-draft.
    Glm5NextTpModelWorker::StagedStartup staged;
    staged.alloc_memory_pool = [=] { alloc_target_pools(); return worker_info(); };
    staged.init_attention_backends = [=] { target_runner->init_attention_backends(make_target_backend()); };
    staged.init_cuda_graphs = [=](const CudaGraphInit* external) {
      // The target keeps its prefill graphs; its decode runner captures the
      // external draft's TARGET_VERIFY.
      const auto graph_args = resolved_rank_server_args(*shared_context, device_memory_capacity_mib(device_index));
      const auto prefill_bs = prefill_cuda_graph_bs(graph_args, true);
      CudaGraphInit graphs;
      if (!prefill_bs.empty())
        graphs.prefill = target_model->prefill_graph_init(*target_runner, prefill_bs,
            std::min({prefill_bs.back(), phases->capacity.max_total_tokens, resolved.context_length}),
            graph_args.enable_hierarchical_cache);
      // The shared worker's TARGET_VERIFY buckets and block width, staged by
      // GLM's own adapter (host-planned DSA rows, model-owned KDA slots).
      if (external && external->decode && !external->decode->batch_sizes.empty())
        graphs.decode = target_model->uniform_verify_graph_init(*target_runner,
            external->decode->batch_sizes, external->decode->token_width,
            phases->capacity.max_running_requests);
      const bool captured = graphs.prefill || graphs.decode;
      target_runner->init_cuda_graphs(std::move(graphs));
      if (captured) target_runner->reset_state();
    };
    auto worker = std::make_unique<Glm5NextTpModelWorker>(std::move(runner), kernels, std::move(staged));
    worker->retain_tuning(tuning);
    const DFlashTargetResources resources{kernels.get(), package.get(), [=] {
      const auto graph_args = resolved_rank_server_args(*shared_context, device_memory_capacity_mib(device_index));
      return decode_cuda_graph_disabled(graph_args) ? std::vector<std::int64_t>{} :
          get_batch_sizes_to_capture(parse_cuda_graph_batch_sizes(graph_args.cuda_graph_batch_sizes),
              phases->capacity.max_running_requests,
              topology.attn_dp_size() > 1 ? topology.attn_tp_size() : 1);
    }};
    auto args = *context.server_args;
    args.page_size = resolved.page_size;
    return create_worker(args, std::move(worker), nullptr, {}, &resources);
  }
  alloc_target_pools();
  const auto post = phases->post;
  const auto& options = phases->options;
  const auto& capacity = phases->capacity;
  const auto& pools = phases->pools;
  const auto& dsa = phases->dsa;
  std::shared_ptr<DSATokenToKVPool> draft_pool;
  if (draft) {
    draft_model->set_attention_options(dsa);
    auto descriptor = *options.layout.draft_dsa_pool;
    descriptor.size = capacity.max_total_tokens;
    descriptor.max_running_requests = capacity.max_running_requests;
    draft_pool = std::make_shared<DSATokenToKVPool>(descriptor, device);
    draft->runner().configure_request_capacity(capacity.max_running_requests+1);
    draft->runner().bind_draft_pools(pools.requests, draft_pool);
    draft->runner().alloc_memory_pool();
    // HiCache draft plan: a NEXTN draft packs (PACKED mode).
    target.set_mtp_draft_device_pools({draft_pool});
  }
  // init_attention_backends: the target's, then the draft's.
  runner->init_attention_backends(make_target_backend());
  if (draft) draft->runner().init_attention_backends();
  auto info = glm5_next_worker_info(config, resolved, pools);
  info.memory_usage = runner->memory_usage;
  auto worker = std::make_unique<Glm5NextTpModelWorker>(std::move(runner), std::move(info), kernels);
  worker->retain_tuning(std::move(tuning));
  worker->set_mem_fraction_static(options.mem_fraction_static);
  constexpr double gib = 1024.0 * 1024.0 * 1024.0;
  auto& usage = worker->runner().memory_usage;
  usage.weight_memory_usage_gb = (pre - post) / gib;
  usage.startup_available_gpu_memory_gb = pre / gib;
  usage.kv_cache_memory_usage_gb = (pools.dsa->memory_usage_bytes() +
      (draft_pool ? draft_pool->memory_usage_bytes() : 0)) / gib;
  // init_cuda_graphs from the rank's resolved cuda_graph_config (GLM's DSA
  // attention is MLA): the target's prefill and decode graphs, then EAGLE's
  // verify and draft graphs.
  const auto graph_args = resolved_rank_server_args(context, device_memory_capacity_mib(device_index));
  const bool decode_graphs = !decode_cuda_graph_disabled(graph_args);
  const auto prefill_bs = prefill_cuda_graph_bs(graph_args, true);
  std::unique_ptr<Glm5NextEagleDraftWorker> eagle;
  if (draft) eagle = std::make_unique<Glm5NextEagleDraftWorker>(worker->runner(), config, pools,
      std::move(draft), kernels, resolved.speculative_width, capacity.max_running_requests,
      decode_graphs, graph_args.disable_cuda_graph_padding);
  const auto alignment = topology.attn_dp_size() > 1 ? topology.attn_tp_size() : 1;
  const auto requested_buckets = decode_graphs ? parse_cuda_graph_batch_sizes(graph_args.cuda_graph_batch_sizes)
                                               : std::vector<std::int64_t>{};
  const auto buckets = decode_graphs ? get_batch_sizes_to_capture(
      requested_buckets, capacity.max_running_requests, alignment)
      : std::vector<std::int64_t>{};
  CudaGraphInit graphs;
  if (!prefill_bs.empty())
    graphs.prefill = target.prefill_graph_init(worker->runner(), prefill_bs,
        std::min({prefill_bs.back(), capacity.max_total_tokens, resolved.context_length}),
        graph_args.enable_hierarchical_cache);
  if (decode_graphs && !eagle) graphs.decode = target.decode_graph_init(worker->runner(), buckets);
  worker->runner().init_cuda_graphs(std::move(graphs));
  if (decode_graphs && eagle) {
    c10::cuda::CUDACachingAllocator::emptyCache();
    const auto before_decode = available_device_memory_bytes(device_index);
    // Log each phase's graph memory.
    const auto log_phase = [&](const char* name, auto&& capture) {
      const double before = available_device_memory_bytes(device_index) / gib;
      capture();
      const double after = available_device_memory_bytes(device_index) / gib;
      std::fprintf(stderr, "Capture %s CUDA graph end. mem usage=%.2f GB, avail mem=%.2f GB\n",
                   name, before - after, after);
    };
    log_phase("target verify", [&] {
      const auto verify_buckets = get_batch_sizes_to_capture(requested_buckets,
          capacity.max_running_requests, alignment, resolved.speculative_width);
      capture_glm5_next_verify(worker->runner(), verify_buckets, resolved.speculative_width, capacity.max_running_requests);
    });
    log_phase("draft decode/extend", [&] { eagle->capture_draft_graphs(buckets); });
    worker->runner().reset_state();
    c10::cuda::CUDACachingAllocator::emptyCache();
    usage.graph_memory_usage["decode"] =
        (before_decode - available_device_memory_bytes(device_index)) / gib;
  } else if (decode_graphs || !prefill_bs.empty()) {
    worker->runner().reset_state();
  }
  worker->update_runtime_info();
  std::cerr << "GLM memory: weights=" << usage.weight_memory_usage_gb
      << " GiB, pre=" << pre << ", post=" << post
      << ", omitted-resident-bytes=" << options.omitted_resident_bytes
      << " GiB, fraction=" << options.mem_fraction_static << ", cell=" << capacity.kv_cell_bytes
      << ", recurrent-slot=" << capacity.recurrent_slot_bytes << ", tokens=" << capacity.max_total_tokens
      << ", recurrent=" << capacity.max_mamba_cache_size << ", requests=" << capacity.max_running_requests << '\n';
  ServerArgs args;
  if (context.server_args) args = *context.server_args;
  args.speculative_algorithm = context.speculative_algorithm;
  args.speculative_num_steps = context.speculative_num_steps;
  args.speculative_eagle_topk = context.speculative_eagle_topk;
  args.speculative_num_draft_tokens = context.speculative_num_draft_tokens;
  return create_worker(args, std::move(worker), std::move(eagle));
}
}  // namespace qvac_grid
