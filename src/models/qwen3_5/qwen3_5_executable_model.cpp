#include "qvac_grid/speculative/eagle_worker.h"
#include "qvac_grid/managers/overlap_utils.h"
#include "qvac_grid/observability/cuda_memory_usage.h"
#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/layers/attention/flashattention_backend.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/layers/attention/gdn_attn_backend.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_executable_model.h"
#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/speculative/spec_input.h"
#include "qvac_grid/speculative/ngram_cuda_graph.h"
#include <cstdlib>
#include <fstream>
#include "qvac_grid/models/qwen3_5/qwen3_5_eagle_draft_worker.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/mem_cache/allocation_sizing.h"
#include "qvac_grid/mem_cache/kv_cache_configurator.h"
#include "qvac_grid/layers/attention/kv_indices.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include "qvac_grid/model_executor/memory_defaults.h"

#include <algorithm>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace qvac_grid {
namespace {

at::Tensor to_i32(const std::vector<std::int32_t>& values, const at::Device& device) {
  return host_tensor(values, at::kInt, device);
}

at::Tensor to_i64(const std::vector<std::int64_t>& values, const at::Device& device) {
  return host_tensor(values, at::kLong, device);
}

// Paged FlashInfer/Triton backends keep their native wrapper plans, bound
// here. Backends such as FA3 consume their own ForwardBatch metadata.
void bind_attention_plan(AttentionBackend& backend, FullAttentionBatch& batch) {
  if (auto* paged = dynamic_cast<PagedAttentionBackend*>(&backend))
    paged->active_plan().bind(batch);
}
at::ScalarType attention_index_dtype(AttentionBackend& backend) {
  if (auto* paged = dynamic_cast<PagedAttentionBackend*>(&backend))
    return paged->index_dtype();
  return at::kInt;
}

}  // namespace

// Decode CUDA graphs: per bucket its FlashInfer decode wrapper (planned on
// the host before every replay, as FlashInferAttnBackend's cuda-graph decode
// wrappers are) and stable inputs. Graphs/logits belong to CudaGraphRunner.
struct Qwen3_5ExecutableModel::DecodeGraph final : CudaGraphModel {
  explicit DecodeGraph(Qwen3_5ExecutableModel& owner) : owner(owner) {}
  AttentionBackend* attention_backend() override { return owner.attention_backend_; }
  ForwardBatch* attention_capture_batch() override { return &metadata; }
  ForwardBatch& attention_replay_batch(ForwardBatch&) override { return metadata; }
  void capture_barrier() override { owner.model_->capture_barrier(); }
  at::Tensor prepare_replay(ForwardBatch&) override {
    owner.model_->prepare_batch(inputs);
    // The next launch may reuse pinned input/plan buffers before GPU work
    // completes. Preserve the existing per-rank host-image lifetime boundary.
    for (std::size_t rank = 0; rank < owner.context_.parallel.local_devices.size(); ++rank)
      owner.rank_graph_inputs_copied_[rank]->record(
          c10::cuda::getCurrentCUDAStream(owner.context_.parallel.local_devices[rank]));
    return {};
  }
  void prepare_capture() override {
    bind_attention_plan(*owner.decode_backend_, inputs.attention);
    owner.model_->prepare_batch(inputs);
  }
  void restore_replay(ForwardBatch&, const at::Tensor&) override {
    throw std::logic_error("Qwen3.5 decode graphs must be captured at startup");
  }
  void with_capture_context(const std::function<void()>& capture) override {
    auto collectives = owner.model_->collective_graph_capture();
    capture();
    collectives.finish();
  }
  at::Tensor forward() override {
    const auto before = owner.model_->optimized_allreduce_calls();
    auto output = owner.model_->forward(inputs, owner.kv_pools_, owner.state_pools_);
    collective_nodes = owner.model_->optimized_allreduce_calls() - before;
    return output;
  }
  Qwen3_5ExecutableModel& owner;
  ForwardBatch metadata;
  Qwen3_5Batch inputs;
  std::uint64_t replays = 0, collective_nodes = 0;
};

Qwen3_5ExecutableModel::Qwen3_5ExecutableModel(ModelRunner& runner,
                                               const ModelRuntimeContext& context,
                                               HybridRuntimeOptions options,
                                               std::shared_ptr<AotKernelPackage> package,
                                               const PackageKernels& kernels,
                                               const AutotuneTable& tuning,
                                               std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous)
    : runner_(runner),
      context_(context),
      rendezvous_(std::move(rendezvous)),
      options_(std::move(options)),
      device_(at::kCUDA, options_.device),
      package_(std::move(package)),
      kernels_(kernels),
      tuning_(tuning) {}

Qwen3_5ExecutableModel::~Qwen3_5ExecutableModel() {
  // Synchronize/destroy captures before the shared static input buffers and
  // model members are released (including during failed startup).
  release_cuda_graphs();
}

std::string_view Qwen3_5ExecutableModel::architecture() const noexcept {
  return model_ ? std::string_view(model_->config().architecture) : std::string_view("Qwen3.5");
}

std::int64_t Qwen3_5ExecutableModel::vocab_size() const noexcept {
  return model_ ? model_->config().vocab_size : 0;
}

void Qwen3_5ExecutableModel::load_weights() {
  const c10::cuda::CUDAGuard guard(device_);
  // A process-rank worker runs one rank on the runner's TP group, which
  // spans the processes.
  const std::shared_ptr<NcclGroup>& group = runner_.group();
  // ModelRunner captures this after group initialization, before the
  // sampler creates its stream pool.
  pre_load_available_ = runner_.pre_model_load_available_bytes();
  // The GDN prefill default is resolved from the runner, before the backend
  // is constructed. Use the same config dtype that register_memory_pools uses;
  // do not infer it from the weights' dtype.
  const auto text_config = Qwen3_5TextConfig::from_model_directory(context_.model_directory);
  GDNPrefillDomain domain;
  if (cudaDeviceGetAttribute(&domain.device_major, cudaDevAttrComputeCapabilityMajor,
                            device_.index()) != cudaSuccess)
    throw std::runtime_error("could not query GDN prefill device capability");
  domain.cuda_major = CUDA_VERSION / 1000;
  domain.deterministic = context_.backend.enable_deterministic_inference;
  domain.chunk_size = options_.chunked_prefill_size;
  domain.key_dim = text_config.linear_key_head_dim;
  domain.value_dim = text_config.linear_value_head_dim;
  domain.state_dtype = text_config.mamba_ssm_dtype == "float32"
      ? GDNPrefillDomain::StateDtype::Float32
      : text_config.mamba_ssm_dtype == "bfloat16"
          ? GDNPrefillDomain::StateDtype::BFloat16
          : GDNPrefillDomain::StateDtype::Other;
#ifdef QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT
  domain.flashinfer_available = kernels_.runtime_compile_enabled();
#endif
  linear_backends_ = resolve_linear_attn_backends(options_.linear_attention,
      flashinfer_gdn_prefill_default(options_.linear_attention, domain));
  const auto& linear_backends = linear_backends_;
  validate_gdn_linear_attn_backends(linear_backends, domain.deterministic);
  std::clog << "GDN backends: decode=" << linear_backends.decode
            << " prefill=" << linear_backends.prefill
            << " verify=" << linear_backends.verify << '\n';
  const double weight_before = available_gpu_memory_gb(runner_.device().index());
  model_ = std::make_unique<Qwen3_5Model>(context_.model_directory, package_, tuning_,
                                          context_.parallel, group,
                                          linear_backends, context_.backend.kv_cache_dtype);
  if (model_->visual()) {
    KernelSelection selection;
    selection.architecture=model_->config().architecture;
    selection.sm_target=package_->manifest().target();
    selection.tensor_parallel_size=context_.parallel.tp_size;
    model_->visual()->prepare_attention(*package_, selection,
        context_.server_args ? context_.server_args->mm_attention_backend : std::string());
  }
  runner_.memory_usage.weight_memory_usage_gb = weight_before -
      available_gpu_memory_gb(runner_.device().index());
  const bool speculative = this->speculative();
  if (draft_)
    draft_->load_weights();
  // The target's and the MTP draft's logits gatherers, sized from the server
  // arguments at model construction: --max-running-requests as given, the
  // speculative settings.
  const auto speculative_setting = [&](std::int64_t value) { return speculative ? value : 0; };
  const auto make_gatherer = [&] {
    return make_logits_gatherer(
        group, kernels_,
        static_cast<std::int64_t>(context_.requested_max_running_requests.value_or(0)),
        speculative_setting(max_draft_tokens()),
        speculative_setting(options_.speculative_eagle_topk));
  };
  model_->set_logits_gatherers(make_gatherer(), draft_ ? make_gatherer() : nullptr);
}

RotaryCacheReservation Qwen3_5ExecutableModel::rotary_cache_reservation() const {
  const bool speculative = this->speculative();
  return {model_->rotary_embeddings(), options_.context_length,
      speculative ? options_.speculative_num_steps : 0,
      speculative ? options_.speculative_num_draft_tokens : 0};
}

void Qwen3_5ExecutableModel::set_speculative_draft_layout(const ModelMemoryLayout& layout) {
  if (runner_.stage() != ModelRunner::Stage::kInitialized || draft_)
    throw std::logic_error("external draft layout must precede target pool allocation without an MTP draft");
  external_draft_layout_ = layout;
}

void Qwen3_5ExecutableModel::alloc_memory_pool() {
  const c10::cuda::CUDAGuard guard(device_);
  const std::shared_ptr<NcclGroup>& group = runner_.group();
  const auto& config = model_->local_config();
  const bool speculative = this->speculative();
  std::int64_t spec_rows = 0;
  const auto resolved_backend = resolve_attention_backend_strs({options_.attention_backend,
      options_.prefill_attention_backend, options_.decode_attention_backend});
  const bool use_fa3 = resolved_backend.prefill == "fa3" || resolved_backend.decode == "fa3";
  if (use_fa3 && context_.parallel.local_devices.size() > 1)
    throw std::invalid_argument("FA3 requires process-per-rank attention");
  ModelMemoryLayout layout = model_->memory_layout();
  layout.external_kv_device_mapping = true;
  // --enable-linear-replayssm-spec: the GDN verify runs on the request ring.
  if (speculative && context_.backend.enable_linear_replayssm_spec) {
    // Server argument resolution sets --mamba-ssm-dtype float32 for the ring's
    // checkpoint; the runtime keeps the checkpoint's recurrent dtype, so it
    // must agree.
    if (layout.gated_delta_state_dtype != at::kFloat)
      throw std::invalid_argument("--enable-linear-replayssm-spec: this checkpoint's "
          "mamba_ssm_dtype is not float32, and the native runtime does not override the "
          "recurrent state dtype to float32");
    layout.replayssm_spec_cache_len = context_.backend.linear_replayssm_cache_len;
  }
  if (external_draft_layout_) {
    layout.draft_attention_layers = external_draft_layout_->attention_layers;
    layout.draft_dsa_pool = external_draft_layout_->dsa_pool;
  }
  // The MTP draft pool holds max_total_tokens rows: the token budget prices
  // its layers.
  const std::int64_t priced_draft_layers = draft_ ? config.eagle_draft_kv_layers() : 0;
  if (priced_draft_layers > 0)
    // Describe the draft's own resolved storage, including explicit KV flags.
    layout.draft_attention_layers.assign(
        priced_draft_layers,
        AttentionKvLayerDescriptor{config.num_key_value_heads,
                                   config.head_dim,
                                   config.head_dim,
                                   draft_->kv_cache_dtype()});
  KvCacheConfiguratorOptions sizing;
  sizing.layout = layout;
  sizing.context_length = options_.context_length;
  sizing.page_size = layout.kv_page_size;
  sizing.mem_fraction_static = options_.mem_fraction_static;
  sizing.multimodal = options_.multimodal;
  sizing.max_total_tokens = options_.max_total_tokens;
  sizing.max_running_requests = options_.max_running_requests;
  sizing.max_mamba_cache_size = options_.mamba_cache_size;
  sizing.mamba_full_memory_ratio = options_.mamba_full_memory_ratio;
  sizing.radix_cache = !options_.disable_radix_cache;
  sizing.overlap_schedule = options_.overlap_schedule;
  sizing.mamba_strategy = options_.enable_mamba_extra_buffer
      ? MambaCacheStrategy::ExtraBuffer : MambaCacheStrategy::NoBuffer;
  sizing.eagle_draft_layers = priced_draft_layers;
  // The mamba budget reserves the startup width (speculative_num_draft_tokens);
  // the pools below allocate the widest adaptive candidate
  // (max_speculative_num_draft_tokens).
  sizing.speculative_num_draft_tokens =
      speculative ? options_.speculative_num_draft_tokens : 0;
  // Visual parameters and the MTP draft are resident in model_ before
  // profiling. The draft shares the target's embedding and LM head and never
  // allocates its own, so nothing more is charged for them.
  const std::int64_t post_load_available =
      KVCacheConfigurator::minimum_available_bytes(
          context_.parallel.local_devices, group);
  const KvCacheConfiguration resolved = KVCacheConfigurator(std::move(sizing)).configure(
      {pre_load_available_, post_load_available});
  options_.max_total_tokens = resolved.max_total_tokens;
  options_.max_running_requests = resolved.max_running_requests;
  options_.mamba_cache_size = resolved.max_mamba_cache_size;
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  std::cerr << "Qwen3.5 runtime: memory profile: pre-load avail "
            << static_cast<double>(pre_load_available_) / kGiB
            << " GiB, avail " << static_cast<double>(post_load_available) / kGiB
            << " GiB, mem_fraction_static=" << options_.mem_fraction_static
            << ", KV budget "
            << static_cast<double>(resolved.available_pool_bytes) / kGiB
            << " GiB, cell " << resolved.kv_cell_bytes << " bytes, state slot "
            << resolved.recurrent_slot_bytes << " bytes\n";
  if (speculative)
    // Speculative recurrent state: one row of per-step SSM states and conv
    // windows per request. The verify writes rows [0, padded batch) and the
    // commit reads rows [0, batch); the padded batch is a decode graph bucket,
    // never above max_running_requests (get_batch_sizes_to_capture), or the
    // batch itself.
    spec_rows = static_cast<std::int64_t>(options_.max_running_requests);
  if (speculative) {
    const auto width = max_draft_tokens();
    const auto alloc_len = std::max(
        width, options_.speculative_eagle_topk * options_.speculative_num_steps);
    layout.request_row_capacity = req_to_token_capacity(
        options_.context_length, layout.kv_page_size, width, alloc_len);
    layout.speculative_verify_rows = spec_rows;
    layout.speculative_verify_steps = width;
    // NGRAM keeps the tree snapshot layout of the recurrent pool (topk -1).
    layout.speculative_verify_topk = context_.speculative_algorithm == "NGRAM"
        ? -1 : options_.speculative_eagle_topk;
  }
  model_->configure_collectives(*package_,
                                context_.backend.enforce_disable_flashinfer_allreduce_fusion,
                                rendezvous_);
  if (options_.decode_graphs)
    options_.decode_graph_buckets = get_batch_sizes_to_capture(
        parse_cuda_graph_batch_sizes(options_.decode_graph_batch_sizes),
        static_cast<std::int64_t>(options_.max_running_requests));
  std::cerr << "Qwen3.5 decode graph buckets:";
  for (const auto bucket : options_.decode_graph_buckets) std::cerr << ' ' << bucket;
  std::cerr << '\n';
  std::cerr << "Qwen3.5 runtime: max_total_num_tokens=" << options_.max_total_tokens
            << ", max_mamba_cache_size=" << options_.mamba_cache_size
            << ", max_running_requests=" << options_.max_running_requests << '\n';
  runner_.configure_request_capacity(
      static_cast<std::int64_t>(options_.max_running_requests) + 1);
  runner_.init_memory_pool(layout, options_.max_total_tokens,
                           options_.mamba_cache_size);
  model_->bind_memory_pools(runner_.kv_pools(), runner_.state_pools());
  kv_pools_ = runner_.kv_pools();
  runner_.memory_usage.kv_cache_memory_usage_gb =
      static_cast<double>(runner_.kv_pools().front()->memory_usage_bytes()) / (1ULL << 30);
  state_pools_ = runner_.state_pools();
  if (draft_) draft_->init_memory_pool();
  if (speculative) {
    // KV cache copy is enabled for every speculative algorithm: proposals
    // without an MTP draft move accepted KV through the target pools.
    if (draft_)
      draft_->verify_intermediate_indices_ =
          at::arange(spec_rows, at::TensorOptions().device(device_).dtype(at::kInt));
    else
      for (const auto& pool : kv_pools_)
        pool->init_kv_copy_and_warmup(kernels_);
    // EAGLE tree build and verify: the speculative_tree tvm-ffi module; a
    // package without it is rejected.
    (void)kernels_.tvm_function("speculative_tree", "verify_tree_greedy");
  }
  positions_ = at::zeros({3, std::max(options_.max_prefill_tokens, options_.chunked_prefill_size)},
                         at::TensorOptions().device(device_).dtype(at::kLong));
}

std::unique_ptr<AttentionBackend> Qwen3_5ExecutableModel::make_attention_backend() {
  const c10::cuda::CUDAGuard guard(device_);
  const auto& config = model_->local_config();
  const auto& linear_backends = linear_backends_;
  const auto resolved_backend = resolve_attention_backend_strs({options_.attention_backend,
      options_.prefill_attention_backend, options_.decode_attention_backend});
  const bool use_fa3 = resolved_backend.prefill == "fa3" || resolved_backend.decode == "fa3";
  const auto& registry = attention_backend_registry();
  AttentionBackendContext backend_context;
  backend_context.bind(PagedAttentionBackendParameters{kernels_,
      {config.full_attention_module(model_->fp8_kv_cache()), device_,
       config.num_attention_heads, config.num_key_value_heads, config.head_dim, 1,
       options_.multimodal, /*ragged_dtype=*/at::kBFloat16,
       kv_pools_.front()->state_to_token()}});
  backend_context.bind(GDNAttentionBackendParameters{&kernels_, linear_backends,
      GDNKernelConfig{device_, config.linear_num_key_heads, config.linear_num_value_heads,
          config.linear_key_head_dim, config.linear_value_head_dim}});
  AttentionBackendConfig backend_config;
  backend_config.hybrid_gdn = true;
  for (std::int64_t layer = 0; layer < config.num_hidden_layers; ++layer)
    if (config.is_full_attention_layer(layer)) backend_config.full_attention_layer_ids.push_back(layer);
  if (use_fa3) {
    std::map<std::int64_t, std::size_t> slots;
    for (const auto layer : backend_config.full_attention_layer_ids)
      slots.emplace(layer, slots.size());
    KernelSelection selection;
    selection.architecture = model_->config().architecture;
    selection.sm_target = package_->manifest().target();
    selection.tensor_parallel_size = context_.parallel.tp_size;
    backend_context.bind(FlashAttentionBackendParameters{*package_, kernels_, selection,
        *kv_pools_.front(), std::move(slots), config.num_attention_heads,
        config.num_key_value_heads, context_.backend.enable_deterministic_inference});
  }
  auto backend = registry.build(resolved_backend, backend_config, backend_context);
  auto& hybrid = dynamic_cast<HybridLinearAttnBackend&>(*backend);
  for (std::int64_t layer = 0; layer < config.num_hidden_layers; ++layer) {
    if (!config.is_full_attention_layer(layer)) {
      auto& linear = dynamic_cast<GDNAttnBackend&>(hybrid.backend_for_layer(layer));
      linear.bind_request_state_resolver([this](const at::Tensor& requests) {
        return runner_.recurrent_state_indices(requests.to(at::kInt));
      }, static_cast<std::int64_t>(options_.max_running_requests));
      linear.bind_state_pool(kernels_, *state_pools_.front());
      gdn_chunk_state_layout_ = linear.extend_uses_state_checkpoints() ? ChunkStateLayout::FlashInferCheckpoints
                                         : ChunkStateLayout::TritonChunkStates;
      break;
    }
  }
  auto& full = hybrid.backend_for_layer(backend_config.full_attention_layer_ids.at(0));
  auto* split = dynamic_cast<HybridAttnBackend*>(&full);
  prefill_backend_ = split ? &split->select_backend(ForwardMode::EXTEND) : &full;
  decode_backend_ = split ? &split->select_backend(ForwardMode::DECODE) : &full;
  attention_backend_ = backend.get();
  // The draft's backends follow the target's (init_all_attention_backends).
  if (draft_) draft_->init_attention_backends();
  return backend;
}

CudaGraphInit Qwen3_5ExecutableModel::cuda_graph_init() {
  const c10::cuda::CUDAGuard guard(device_);
  // Compile the shared index gather before any graph capture or serving.
  // Ordinary batches carry int64 lengths; speculative descriptors use int32.
  // Short rows take the one-program launch, long rows the token-block one
  // (kv_index_token_blocks: a length bound past the table width).
  {
    const auto opts = at::TensorOptions().device(device_);
    auto requests = at::zeros({1}, opts.dtype(at::kLong));
    auto indptr = at::zeros({2}, opts.dtype(at::kInt));
    auto starts = at::zeros({1}, opts.dtype(at::kInt));
    const auto& table = kv_pools_.front()->state_to_token();
    for (auto dtype : {attention_index_dtype(*prefill_backend_), attention_index_dtype(*decode_backend_), at::kInt}) {
      auto indices = at::empty({1}, opts.dtype(dtype));
      for (auto length_dtype : {at::kLong, at::kInt}) {
        auto lengths = at::ones({1}, opts.dtype(length_dtype));
        create_kv_indptr(lengths, indptr);
        for (std::int64_t bound : {std::int64_t{1}, table.size(1)}) {
          create_flashinfer_kv_indices(kernels_, table, requests, lengths, indptr, indices, {}, bound);
          create_flashinfer_kv_indices(kernels_, table, requests, lengths, indptr, indices, starts, bound);
        }
      }
    }
  }
  CudaGraphInit init;
  if (!options_.prefill_graph_buckets.empty()) {
    CudaGraphInit::Prefill prefill;
    prefill.token_buckets = options_.prefill_graph_buckets;
    prefill.max_capture_tokens = std::min(options_.context_length, options_.max_total_tokens);
    prefill.supports_input_embeds = model_->visual() != nullptr;
    prefill.model = this;
    init.prefill = std::move(prefill);
  }
  // With a draft, the EAGLE worker captures the verify and draft graphs
  // after the target's (init_all_cuda_graphs).
  if (!speculative() && !options_.decode_graph_buckets.empty()) {
    CudaGraphInit::Decode decode;
    decode.batch_sizes = options_.decode_graph_buckets;
    decode.make_model = [this](const DecodeGraphKey& key) { return make_decode_graph(key); };
    decode.on_captured = [this](std::int64_t batch_size) {
      std::cerr << "Qwen3.5 decode graph: batch=" << batch_size
                << " nodes=" << decode_graph_node_count(batch_size) << '\n';
    };
    init.decode = std::move(decode);
  }
  // Draft-free proposals (NGRAM) capture target verify here. An external
  // DFLASH draft supplies its own TARGET_VERIFY init after pool allocation
  // (DFlashWorkerV2::target_cuda_graph_init).
  if (speculative() && !draft_ && !external_draft_layout_ &&
      !options_.decode_graph_buckets.empty())
    init.verify = ngram_target_graph_init(runner_, options_.decode_graph_buckets,
                                        options_.speculative_num_draft_tokens);
  return init;
}

void Qwen3_5ExecutableModel::after_cuda_graphs() {
  if (decode_graphs_.empty()) return;
  std::cerr << "Qwen3.5 runtime: captured decode CUDA graphs for batch sizes";
  for (const std::int64_t batch_size : options_.decode_graph_buckets) std::cerr << ' ' << batch_size;
  std::cerr << '\n';
}

void Qwen3_5ExecutableModel::copy_recurrent_slot(std::int64_t source, std::int64_t target) {
  for (const auto& pool : state_pools_) pool->copy_slot(source, target);
}

void Qwen3_5ExecutableModel::clear_recurrent_slot(std::int64_t slot) {
  for (const auto& pool : state_pools_) pool->clear_slot(slot);
}

void Qwen3_5ExecutableModel::release_cuda_graphs() {
  if (draft_) draft_->release_graphs();
  decode_graphs_.clear();
  runner_.release_cuda_graphs();
  if (model_) model_->release_prefill_graphs();
}

void Qwen3_5ExecutableModel::prepare_multimodal_inputs(ForwardBatch& batch) {
  if (!model_->visual()) throw std::invalid_argument("checkpoint has no resident Qwen image encoder");
  if (model_->config().is_mrope_enabled)
    for (std::size_t row=0; row<batch.mm_inputs.size(); ++row)
      mrope_deltas_[batch.req_pool_indices_cpu.at(row)]=batch.mm_inputs[row] ? batch.mm_inputs[row]->mrope_position_delta : 0;
  mm_embedding_.prepare(batch,MultimodalEmbeddingHooks{
      model_->config().vocab_size,
      [this](const at::Tensor& ids) { return model_->embed_tokens(ids); },
      [this](std::span<const MultimodalDataItem* const> items) { return model_->encode_images(items); }});
  if (const char* path=std::getenv("QVAC_GRID_MM_TRACE_DIR"); path && batch.input_embeds.defined()) {
    static std::uint64_t step=0;
    const auto prefix=std::filesystem::path(path)/("rank"+std::to_string(context_.parallel.tp_rank)+"-"+std::to_string(step++));
    std::filesystem::create_directories(prefix.parent_path());
    const auto write=[&](std::string_view name,const at::Tensor& value) {
      if (!value.defined()) return;
      const auto cpu=value.to(at::kCPU).contiguous();
      std::ofstream file(prefix.string()+"-"+std::string(name)+".bin",std::ios::binary);
      file.write(static_cast<const char*>(cpu.const_data_ptr()),cpu.nbytes());
      if (!file) throw std::runtime_error("cannot write multimodal trace tensor");
    };
    write("embeds",batch.input_embeds);write("ids",batch.input_ids);write("positions",batch.mrope_positions);
    std::ofstream metadata(prefix.string()+".json");
    metadata << "{\"tokens\":" << batch.input_embeds.size(0) << ",\"hidden\":" << batch.input_embeds.size(1) << ",\"slots\":[";
    for (std::size_t i=0;i<batch.req_pool_indices_cpu.size();++i) {
      if (i) metadata << ',';
      metadata << batch.req_pool_indices_cpu[i];
    }
    metadata << "]}";
  }
}

void Qwen3_5ExecutableModel::set_dflash_layers_to_capture(std::span<const std::int64_t> ids) {
  model_->set_dflash_layers_to_capture(ids);
}

const VocabParallelEmbedding& Qwen3_5ExecutableModel::get_input_embeddings() const {
  return model_->get_input_embeddings();
}

const ParallelLMHead& Qwen3_5ExecutableModel::lm_head() const {
  return model_->lm_head();
}

void Qwen3_5ExecutableModel::prepare_speculative_graph_inputs(ForwardBatch& batch) {
  if (!model_->config().is_mrope_enabled) return;
  const auto* spec = dynamic_cast<const TreeSpecInput*>(batch.spec_info.get());
  TORCH_CHECK(spec, "speculative rotary preparation requires verify metadata");
  std::vector<std::int64_t> deltas;
  for (const auto slot : batch.req_pool_indices_cpu)
    deltas.push_back(mrope_deltas_.contains(slot) ? mrope_deltas_.at(slot) : 0);
  batch.mrope_positions = (batch.positions +
      to_i64(deltas, device_).repeat_interleave(spec->num_tokens_per_req()))
      .expand({3, batch.num_tokens()}).contiguous();
}

ModelRunnerOutput Qwen3_5ExecutableModel::forward(ForwardBatch& batch, std::int64_t) {
  if (batch.forward_mode == ForwardMode::TARGET_VERIFY) {
    const auto input = std::dynamic_pointer_cast<Qwen3_5VerifyInput>(batch.spec_info);
    if (!batch.forward_metadata_ready)
      throw std::invalid_argument("Qwen3.5 verify requires prepared target metadata");
    Qwen3_5Batch prepared;
    if (!input && std::dynamic_pointer_cast<PagedAttentionSpecInput>(batch.spec_info)) {
      // Uniform verify on a runner-prepared paged plan (external DFLASH draft).
      prepared.input_ids = batch.input_ids;
      prepared.input_embeds = batch.input_embeds;
      prepared.attention = prepared_paged_verify_attention(batch, *attention_backend_,
          kv_pools_.front()->state_to_token(), kernels_);
      // Text-only speculative M-RoPE positions: the verify positions repeated
      // over the three M-RoPE axes, so the fused QK-norm/RoPE kernel takes its
      // MROPE path. Image requests are not admitted with this verify input, so
      // no request carries a delta. Derived per forward from batch.positions
      // and never stored on the batch: a verify graph captures this copy and
      // replays it from the staged positions.
      if (model_->config().is_mrope_enabled && !batch.mrope_positions.defined()) {
        for (const auto slot : batch.req_pool_indices_cpu)
          if (mrope_deltas_.contains(slot) && mrope_deltas_.at(slot) != 0)
            throw std::logic_error("Qwen3.5 uniform verify has no M-RoPE image deltas");
        prepared.attention.positions =
            batch.positions.to(at::kLong).flatten().unsqueeze(0).repeat({3, 1});
      }
      auto& hybrid = dynamic_cast<HybridLinearAttnBackend&>(*attention_backend_);
      prepared.linear_attention =
          dynamic_cast<GDNAttnBackend&>(*hybrid.children()[1]).verify_metadata();
      prepared.linear_attention.backend = attention_backend_;
      prepared.linear_attention.alt_stream = alt_stream_;
      prepared.last_token_rows = at::arange(batch.num_tokens(), batch.input_ids.options());
    } else if (!input) {
      // Backend-planned tree verify (TreeSpecInput: NGRAM).
      prepared.input_ids = batch.input_ids;
      prepared.attention = speculative_full_attention_batch(batch, *attention_backend_);
      if (model_->config().is_mrope_enabled) {
        if (!batch.mrope_positions.defined()) prepare_speculative_graph_inputs(batch);
        prepared.attention.positions = batch.mrope_positions;
      }
      prepared.linear_attention = GatedDeltaBatch::target_verify_batch(batch,
          batch.mamba_cache_indices.defined() ? batch.mamba_cache_indices :
              runner_.recurrent_state_indices(batch.req_pool_indices).to(at::kInt),
          at::arange(batch.batch_size, batch.seq_lens.options().dtype(at::kInt)));
      prepared.linear_attention.backend = attention_backend_;
      prepared.last_token_rows = at::arange(batch.num_tokens(), batch.input_ids.options());
      model_->prepare_batch(prepared);
    }
    const auto& model_batch = input ? input->batch : prepared;
    AuxHiddenStateList aux;
    const auto hidden = model_->forward_hidden(model_batch, kv_pools_, state_pools_,
        model_->capture_aux_hidden_states() ? &aux : nullptr);
    ModelRunnerOutput output;
    output.logits_output.hidden_states = aux.values.empty() ? hidden : pack_aux_hidden_states(aux.values);
    output.logits_output.next_token_logits = model_->compute_logits(
        hidden, model_batch.last_token_rows, false, batch.next_token_logits_buffer);
    output.state_updated = true;
    return output;
  }

  if (is_decode(batch.forward_mode)) {
    ModelRunnerOutput output;
    output.logits_output.next_token_logits = prepare_decode(batch, batch.batch_size, false);
    output.state_updated = true;
    return output;
  }
  if (batch.forward_mode != ForwardMode::EXTEND)
    throw std::invalid_argument(std::string("Qwen3.5 forward does not support ") +
                                std::string(to_string(batch.forward_mode)));
  if (!batch.extend_prefix_lens_cpu || !batch.extend_seq_lens_cpu)
    throw std::invalid_argument("Qwen3.5 EXTEND batch has no extend lengths");
  const auto i64 = at::TensorOptions().device(device_).dtype(at::kLong);
  const auto rows = static_cast<std::size_t>(batch.batch_size);
  std::vector<std::int64_t> prefix_lens, extend_lens, last_rows;
  std::vector<std::int32_t> qo_indptr{0}, kv_indptr{0}, state_slots;
  std::int64_t offset = 0;
  for (std::size_t row = 0; row < rows; ++row) {
    const std::int64_t begin = (*batch.extend_prefix_lens_cpu)[row];
    const std::int64_t count = (*batch.extend_seq_lens_cpu)[row];
    const std::int64_t slot = batch.req_pool_indices_cpu[row];
    const auto locations = runner_.request_token_locations(slot);
    if (static_cast<std::int64_t>(locations.size()) < begin + count)
      throw std::logic_error("Qwen3.5 EXTEND row's KV locations were not placed");
    offset += count;
    qo_indptr.push_back(static_cast<std::int32_t>(offset));
    kv_indptr.push_back(kv_indptr.back() + begin + count);
    prefix_lens.push_back(begin);
    extend_lens.push_back(count);
    state_slots.push_back(static_cast<std::int32_t>(runner_.recurrent_state_slot(slot)));
    last_rows.push_back(offset - 1);
  }
  positions_.narrow(1, 0, offset).copy_(model_->config().is_mrope_enabled && batch.mrope_positions.defined()
      ? batch.mrope_positions : batch.positions.expand({3, offset}));
  Qwen3_5Batch forward;
  forward.input_ids = batch.input_ids;
  forward.input_embeds = batch.input_embeds;
  // prefill_cuda_graph_runner can_replay_locally: pad to the next bucket
  // when that at most doubles the tokens (otherwise the batch runs eager).
  {
    const auto padded = batch.prefill_cuda_graph_num_tokens;
    if (padded > 0) {
      forward.padded_tokens = padded;
      forward.piecewise_graph = true;
      positions_.narrow(1, offset, padded - offset).zero_();
    }
  }
  auto& a = forward.attention;
  a.num_tokens = offset;
  a.piecewise_graph = forward.padded_tokens > 0;
  a.positions = model_->config().is_mrope_enabled ? positions_ : positions_.select(0, 0);
  a.out_cache_loc = batch.out_cache_loc;
  a.qo_indptr = to_i32(qo_indptr, device_);
  a.kv_indptr = at::empty({batch.batch_size + 1}, i64.dtype(at::kInt));
  create_kv_indptr(batch.seq_lens, a.kv_indptr);
  a.kv_indices = at::empty({kv_indptr.back()}, i64.dtype(attention_index_dtype(*prefill_backend_)));
  create_flashinfer_kv_indices(kernels_, kv_pools_.front()->state_to_token(),
      batch.req_pool_indices, batch.seq_lens, a.kv_indptr, a.kv_indices, {}, kv_indptr.back());
  a.kv_last_page_len = at::ones({static_cast<std::int64_t>(rows)}, i64.dtype(at::kInt));
  // ModelRunner plans an eager batch (init_forward_metadata); a piecewise
  // prefill graph replay plans its own here.
  if (forward.padded_tokens > 0) {
    attention_backend_->init_forward_metadata(batch);
    batch.mark_forward_metadata_ready();
  } else if (!batch.forward_metadata_ready) {
    throw std::logic_error("Qwen3.5 EXTEND requires runner-planned attention metadata");
  }
  bind_attention_plan(*prefill_backend_, a);
  a.backend = attention_backend_;
  forward.linear_attention =
      GatedDeltaBatch::extend(extend_lens, prefix_lens, to_i32(state_slots, device_));
  forward.linear_attention.backend = attention_backend_;
  forward.linear_attention.piecewise_graph = forward.padded_tokens > 0;
  {
    // ScheduleBatch mamba_track_*: the rows' extend checkpoints.
    std::vector<std::int64_t> track_seqlens(rows, -1);
    std::vector<std::int32_t> track_slots(rows, 0);
    if (batch.mamba_track_seqlens_cpu) track_seqlens = *batch.mamba_track_seqlens_cpu;
    if (batch.mamba_track_indices_cpu)
      track_slots.assign(batch.mamba_track_indices_cpu->begin(),
                         batch.mamba_track_indices_cpu->end());
    forward.linear_attention.set_extend_tracking(extend_lens, prefix_lens, track_seqlens,
                                                 track_slots, state_slots,
                                                 state_pools_.front()
                                                     ->gdn_convolution_state(0)
                                                     .size(-1),
                                                 options_.mamba_checkpoint_grid,
                                                 gdn_chunk_state_layout_);
  }
  forward.last_token_rows = to_i64(last_rows, device_);

  auto metadata = LogitsMetadata::from_forward_batch(batch);
  if (!metadata.extend_return_logprob) metadata.select_index = forward.last_token_rows;
  ModelRunnerOutput output;
  model_->prepare_batch(forward);
  AuxHiddenStateList aux;
  const auto hidden = model_->forward_hidden(forward, kv_pools_, state_pools_,
      model_->capture_aux_hidden_states() ? &aux : nullptr);
  AuxHiddenStates captures = at::Tensor{};
  if (!aux.values.empty()) {
    for (auto& value : aux.values) value = value.narrow(0, 0, offset);
    captures = std::move(aux.values);
  }
  output.logits_output = model_->process_logits(hidden.narrow(0, 0, offset), metadata, false, captures);
  const at::Tensor target_hidden = output.logits_output.hidden_states;
  output.state_updated = true;
  observation_ = Qwen3_5ForwardObservation{};
  observation_.padded_tokens = forward.padded_tokens;
  last_extend_ = ExtendAttention{};
  last_extend_.state_slots = batch.req_pool_indices_cpu;
  last_extend_.qo_indptr = std::move(qo_indptr);
  last_extend_.kv_indptr = std::move(kv_indptr);
  last_extend_.kv_indices = a.kv_indices;
  last_extend_.out_cache_loc = a.out_cache_loc;
  last_extend_.hidden = target_hidden;
  last_extend_.input_embeds = batch.input_embeds;
  last_extend_.tokens = offset;
  last_extend_.padded_tokens = forward.padded_tokens;
  return output;
}

Qwen3_5Batch Qwen3_5ExecutableModel::decode_graph_batch(
    std::int64_t batch_size) const {
  Qwen3_5Batch forward;
  forward.decode = true;
  forward.input_ids = graph_input_ids_.narrow(0, 0, batch_size);
  auto& a = forward.attention;
  a.decode = true;
  a.num_tokens = batch_size;
  a.positions = model_->config().is_mrope_enabled ? positions_ : positions_.select(0, 0);
  a.out_cache_loc = graph_out_cache_loc_.narrow(0, 0, batch_size);
  a.qo_indptr = graph_qo_indptr_.narrow(0, 0, batch_size + 1);
  a.kv_indptr = graph_kv_indptr_.narrow(0, 0, batch_size + 1);
  a.kv_indices = graph_kv_indices_;
  a.kv_last_page_len = graph_kv_last_page_len_.narrow(0, 0, batch_size);
  a.backend = attention_backend_;
  forward.linear_attention =
      GatedDeltaBatch::decode_step(graph_state_slots_.narrow(0, 0, batch_size));
  forward.linear_attention.backend = attention_backend_;
  forward.last_token_rows = graph_last_token_rows_.narrow(0, 0, batch_size);
  return forward;
}

void Qwen3_5ExecutableModel::capture_prefill_shape(
    std::int64_t padded_tokens, std::int64_t tokens) {
  const auto i64 = at::TensorOptions().device(device_).dtype(at::kLong);
  Qwen3_5Batch forward;
  forward.input_ids = at::zeros({tokens}, i64);
  forward.padded_tokens = padded_tokens;
  forward.piecewise_graph = true;
  positions_.zero_();
  positions_.narrow(1, 0, tokens).copy_(at::arange(tokens, i64).expand({3, tokens}));
  auto& a = forward.attention;
  a.num_tokens = tokens;
  a.piecewise_graph = true;
  a.positions = model_->config().is_mrope_enabled ? positions_ : positions_.select(0, 0);
  a.out_cache_loc = at::arange(1, tokens + 1, i64);
  a.qo_indptr = to_i32({0, static_cast<std::int32_t>(tokens)}, device_);
  a.kv_indptr = a.qo_indptr.clone();
  a.kv_indices = a.out_cache_loc.to(
      attention_index_dtype(*prefill_backend_));
  a.kv_last_page_len = at::ones({1}, i64.dtype(at::kInt));
  ForwardBatch metadata;
  metadata.forward_mode = ForwardMode::EXTEND;
  metadata.batch_size = 1;
  metadata.seq_lens_cpu = {tokens};
  metadata.extend_seq_lens_cpu = {static_cast<std::int32_t>(tokens)};
  if (dynamic_cast<PagedAttentionBackend*>(prefill_backend_) == nullptr) {
    metadata.seq_lens = to_i32({static_cast<std::int32_t>(tokens)}, device_);
    metadata.extend_seq_lens = metadata.seq_lens;
    metadata.req_pool_indices = at::zeros({1}, i64);
    // Startup owns row zero until capture finishes; real requests are not
    // admitted yet. Mirror the capture KV locations in the device table.
    kv_pools_.front()->page_table().select(0, 0).narrow(0, 0, tokens)
        .copy_(a.out_cache_loc);
  }
  attention_backend_->init_forward_metadata(metadata);
  bind_attention_plan(*prefill_backend_, a);
  a.backend = attention_backend_;
  forward.linear_attention = GatedDeltaBatch::extend({tokens}, {0}, to_i32({0}, device_));
  forward.linear_attention.backend = attention_backend_;
  forward.linear_attention.piecewise_graph = true;
  forward.last_token_rows = at::full({1}, tokens - 1, i64);
  // Capture the serving forward: with DFLASH/EAGLE3 aux layers the graph also
  // returns their hidden states.
  const auto capture = [&] {
    AuxHiddenStateList aux;
    (void)model_->compute_logits(model_->forward_hidden(forward, kv_pools_, state_pools_,
        model_->capture_aux_hidden_states() ? &aux : nullptr), forward.last_token_rows);
  };
  const auto with_embeds = [&] {
    forward.input_embeds=at::zeros({tokens,model_->config().hidden_size},i64.dtype(at::kBFloat16));
    forward.rank_batches.reset();
    model_->prepare_batch(forward);
  };
  // Upstream captures a multimodal model's body once, reading input_embeds
  // (prefill_cuda_graph_runner.py); text-only replays embed outside it.
  if (model_->prefill_graph_reads_embeds()) {
    with_embeds();
    capture();
  } else {
    model_->prepare_batch(forward);
    capture();
    if (model_->visual()) {
      with_embeds();
      capture();
    }
  }
  std::cerr << "Qwen3.5 prefill graph: tokens=" << padded_tokens << '\n';
}

void Qwen3_5ExecutableModel::finish_prefill_capture() {
  // No request owns this startup scratch state. Restore the reserved row.
  for (const auto& pool : state_pools_) pool->reset_padding_slot();
  if (dynamic_cast<PagedAttentionBackend*>(prefill_backend_) == nullptr)
    kv_pools_.front()->page_table().select(0, 0).zero_();
  positions_.zero_();
}

void Qwen3_5ExecutableModel::init_decode_graph_inputs(std::int64_t max_bs) {
  attention_backend_->init_cuda_graph_state(max_bs, max_bs);
  for (int device : context_.parallel.local_devices) {
    (void)device;
    rank_graph_inputs_copied_.push_back(std::make_unique<at::cuda::CUDAEvent>());
  }
  const auto i32 = at::TensorOptions().device(device_).dtype(at::kInt);
  const auto i64 = at::TensorOptions().device(device_).dtype(at::kLong);
  // int64: input ids | KV write slots | positions; int32: KV indptr |
  // recurrent slots. Small inputs use pinned copies; GPU gathers fill the
  // separate stable KV-index allocation. Every segment starts on a 16-byte
  // boundary: Triton specializes pointer arguments on 16-byte alignment, so
  // the kernel keys must match the package's.
  const auto aligned = [](std::int64_t count, std::int64_t per_16_bytes) {
    return (count + per_16_bytes - 1) / per_16_bytes * per_16_bytes;
  };
  const auto kv_capacity = cuda_graph_kv_indices_capacity(max_bs, options_.context_length);
  graph_i64_stride_ = aligned(max_bs, 2);
  graph_slots_offset_ = aligned(max_bs + 1, 4);
  graph_kv_indices_offset_ = graph_slots_offset_ + aligned(max_bs, 4);
  const std::int64_t i32_size = graph_kv_indices_offset_;
  graph_i64_ = at::zeros({3 * graph_i64_stride_}, i64);
  graph_i32_ = at::zeros({i32_size}, i32);
  graph_host_i64_ = at::zeros({3 * graph_i64_stride_},
                              at::TensorOptions().dtype(at::kLong).pinned_memory(true));
  graph_host_i32_ = at::zeros({i32_size}, at::TensorOptions().dtype(at::kInt).pinned_memory(true));
  graph_input_ids_ = graph_i64_.narrow(0, 0, max_bs);
  graph_out_cache_loc_ = graph_i64_.narrow(0, graph_i64_stride_, max_bs);
  graph_kv_indptr_ = graph_i32_.narrow(0, 0, max_bs + 1);
  graph_state_slots_ = graph_i32_.narrow(0, graph_slots_offset_, max_bs);
  // TritonAttnBackend uses int64 KV indices: int32 cache-row arithmetic
  // overflows when row * per-token stride exceeds INT_MAX, even though the
  // row index itself fits in int32. Keep stable int64 storage before capture.
  graph_kv_indices_ = at::zeros({kv_capacity}, i64.dtype(attention_index_dtype(*decode_backend_)));
  for (const at::Tensor* input : {&graph_input_ids_, &graph_out_cache_loc_, &graph_kv_indptr_,
                                  &graph_state_slots_, &graph_kv_indices_})
    if (reinterpret_cast<std::uintptr_t>(input->data_ptr()) % 16 != 0)
      throw std::logic_error("decode graph input buffer is not 16-byte aligned");
  graph_qo_indptr_ = at::arange(max_bs + 1, i32);
  graph_kv_last_page_len_ = at::ones({max_bs}, i32);
  graph_last_token_rows_ = at::arange(max_bs, i64);
  // Capture rows: KV slot 0 (the padding slot) with length 1, and no
  // recurrent state.
  graph_kv_indptr_.copy_(at::arange(max_bs + 1, i32));
  graph_state_slots_.fill_(-1);
  alt_stream_ = c10::cuda::getStreamFromPool(false, device_.index());
}

// CudaGraphRunner.capture: the runner captures the buckets largest first in
// one shared memory pool, each forward warmed up before capture and captured
// in capture mode (the alt-stream input projections of GatedDeltaNet). The
// first (largest) bucket sizes the shared static inputs.
std::unique_ptr<CudaGraphModel> Qwen3_5ExecutableModel::make_decode_graph(
    const DecodeGraphKey& key) {
  if (!graph_i64_.defined()) init_decode_graph_inputs(options_.decode_graph_buckets.back());
  {
    const std::int64_t batch_size = key.batch_size;
    auto graph = std::make_unique<DecodeGraph>(*this);
    graph->metadata.forward_mode = ForwardMode::DECODE;
    graph->metadata.batch_size = batch_size;
    graph->metadata.can_run_decode_cuda_graph = true;
    graph->metadata.seq_lens_cpu.assign(batch_size,
        attention_backend_->get_cuda_graph_seq_len_fill_value());
    if (dynamic_cast<PagedAttentionBackend*>(decode_backend_) == nullptr) {
      graph->metadata.seq_lens = at::ones({batch_size},
          at::TensorOptions().device(device_).dtype(at::kInt));
      graph->metadata.req_pool_indices = at::zeros({batch_size},
          at::TensorOptions().device(device_).dtype(at::kLong));
    }
    positions_.narrow(1, 0, batch_size).zero_();
    graph->inputs = decode_graph_batch(batch_size);
    graph->inputs.linear_attention.alt_stream = alt_stream_;
    // A non-owning lookup: on a failed capture ModelRunner releases the
    // runner's graphs and this model's lookup together.
    decode_graphs_.emplace(batch_size, graph.get());
    return graph;
  }
}

std::uint64_t Qwen3_5ExecutableModel::decode_graph_replays() const noexcept {
  std::uint64_t replays = 0;
  for (const auto &[batch_size, graph] : decode_graphs_) {
    (void)batch_size;
    replays += graph->replays;
  }
  return replays;
}

std::size_t Qwen3_5ExecutableModel::decode_graph_node_count(std::int64_t batch_size) const {
  return runner_.decode_graph_runner()
      ? runner_.decode_graph_runner()->node_count({ForwardMode::DECODE, 1, batch_size, 0}) : 0;
}

std::int64_t Qwen3_5ExecutableModel::max_decode_step_batch() const noexcept {
  return decode_graphs_.empty() || options_.decode_graph_buckets.empty()
             ? 0
             : options_.decode_graph_buckets.back();
}

DecodeStep Qwen3_5ExecutableModel::launch_decode_step(std::span<const std::int64_t> slots,
    std::span<const std::int64_t> positions, std::span<const std::int64_t> seeds,
    const SamplingBatchInfo* sampling, const DecodeInput* input) {
  return runner_.decode_relay().launch(slots, positions, seeds, {}, sampling,
      [this](ForwardBatch& batch) { return runner_.forward(batch); }, input);
}

void Qwen3_5ExecutableModel::prepare_decode_graph(ForwardBatch& batch,
                                                  std::int64_t padded_batch) {
  (void)prepare_decode(batch, padded_batch, true);
}

at::Tensor Qwen3_5ExecutableModel::prepare_decode(ForwardBatch& batch,
                                                 std::int64_t batch_size,
                                                 bool use_graph) {
  const auto i64 = at::TensorOptions().device(device_).dtype(at::kLong);
  const auto& state_slots = batch.req_pool_indices_cpu;
  const auto real_size = batch.batch_size;
  std::vector<std::int64_t> cache_loc, host_positions;
  std::vector<std::int32_t> qo_indptr{0}, kv_indptr{0}, recurrent_slots;
  std::int64_t index = 0;
  for (std::size_t row = 0; row < state_slots.size(); ++row) {
    const auto slot = state_slots[row];
    const auto position = batch.seq_lens_cpu[row] - 1;
    const auto kv = runner_.request_token_locations(slot);
    if (position < 0 || static_cast<std::int64_t>(kv.size()) <= position)
      throw std::logic_error("Qwen3.5 decode row's KV locations were not placed");
    cache_loc.push_back(kv[position]);
    host_positions.push_back(position+(mrope_deltas_.contains(slot)?mrope_deltas_.at(slot):0));
    qo_indptr.push_back(++index);
    kv_indptr.push_back(kv_indptr.back() + position + 1);
    recurrent_slots.push_back(runner_.recurrent_state_slot(slot));
  }
  for (std::int64_t pad = real_size; pad < batch_size; ++pad) {
    cache_loc.push_back(0);
    host_positions.push_back(0);
    qo_indptr.push_back(static_cast<std::int32_t>(pad + 1));
    kv_indptr.push_back(kv_indptr.back() + 1);
    recurrent_slots.push_back(-1);
  }
  observation_ = Qwen3_5ForwardObservation{};
  observation_.padded_batch = batch_size;
  at::Tensor logits;
  if (use_graph) {
    const auto graph = decode_graphs_.find(batch_size);
    for (const auto& copied : rank_graph_inputs_copied_) copied->synchronize();
    // Graph replay: copy the step into the static inputs (one pinned host
    // image per dtype, laid out like the device buffers), plan the bucket's
    // decode wrapper, replay.
    auto* host64 = graph_host_i64_.data_ptr<std::int64_t>();
    std::fill_n(host64, batch_size, 0);
    std::copy(cache_loc.begin(), cache_loc.end(), host64 + graph_i64_stride_);
    std::copy(host_positions.begin(), host_positions.end(), host64 + 2 * graph_i64_stride_);
    auto* host32 = graph_host_i32_.data_ptr<std::int32_t>();
    std::copy(recurrent_slots.begin(), recurrent_slots.end(), host32 + graph_slots_offset_);
    graph_i64_.copy_(graph_host_i64_, /*non_blocking=*/true);
    graph_i32_.copy_(graph_host_i32_, /*non_blocking=*/true);
    auto requests = at::zeros({batch_size}, batch.req_pool_indices.options());
    requests.narrow(0, 0, real_size).copy_(batch.req_pool_indices);
    auto lengths = at::ones({batch_size}, batch.seq_lens.options());
    lengths.narrow(0, 0, real_size).copy_(batch.seq_lens);
    create_kv_indptr(lengths, graph_kv_indptr_.narrow(0, 0, batch_size + 1));
    if (kv_indptr.back() > graph_kv_indices_.numel())
      throw std::logic_error("decode KV indices exceed the captured capacity");
    create_flashinfer_kv_indices(kernels_, kv_pools_.front()->state_to_token(),
        requests, lengths, graph_kv_indptr_, graph_kv_indices_, {}, kv_indptr.back());
    graph_input_ids_.narrow(0, 0, real_size).copy_(batch.input_ids);
    positions_.narrow(1, 0, batch_size)
        .copy_(graph_i64_.narrow(0, 2 * graph_i64_stride_, batch_size).expand({3, batch_size}));
    auto& metadata = graph->second->metadata;
    metadata.seq_lens_cpu.clear();
    for (std::int64_t row = 0; row < batch_size; ++row)
      metadata.seq_lens_cpu.push_back(kv_indptr[row + 1] - kv_indptr[row]);
    if (dynamic_cast<PagedAttentionBackend*>(decode_backend_) == nullptr) {
      metadata.seq_lens = host_tensor(metadata.seq_lens_cpu, at::kLong, device_);
      std::vector<std::int64_t> requests(state_slots.begin(), state_slots.end());
      requests.resize(batch_size, 0);
      metadata.req_pool_indices = host_tensor(requests, at::kLong, device_);
    }
    ++graph->second->replays;
    observation_.graph_replay = true;
    observation_.collective_graph_nodes = graph->second->collective_nodes;
  } else {
    positions_.narrow(1, 0, batch_size)
        .copy_(to_i64(host_positions, device_).expand({3, batch_size}));
    Qwen3_5Batch forward;
    forward.decode = true;
    forward.input_ids = batch.input_ids;
    auto& a = forward.attention;
    a.decode = true;
    a.num_tokens = batch_size;
    a.positions = model_->config().is_mrope_enabled ? positions_ : positions_.select(0, 0);
    a.out_cache_loc = to_i64(cache_loc, device_);
    a.qo_indptr = to_i32(qo_indptr, device_);
    a.kv_indptr = at::empty({batch_size + 1}, i64.dtype(at::kInt));
    create_kv_indptr(batch.seq_lens, a.kv_indptr);
    a.kv_indices = at::empty({kv_indptr.back()}, i64.dtype(attention_index_dtype(*decode_backend_)));
    create_flashinfer_kv_indices(kernels_, kv_pools_.front()->state_to_token(),
        batch.req_pool_indices, batch.seq_lens, a.kv_indptr, a.kv_indices, {}, kv_indptr.back());
    a.kv_last_page_len = at::ones({batch_size}, i64.dtype(at::kInt));
    // ModelRunner planned this eager batch (init_forward_metadata).
    if (!batch.forward_metadata_ready)
      throw std::logic_error("Qwen3.5 eager decode requires runner-planned attention metadata");
    bind_attention_plan(*decode_backend_, a);
    a.backend = attention_backend_;
    forward.linear_attention = GatedDeltaBatch::decode_step(to_i32(recurrent_slots, device_));
    forward.linear_attention.backend = attention_backend_;
    forward.last_token_rows = at::arange(batch_size, i64);
    model_->prepare_batch(forward);
    logits = model_->forward(forward, kv_pools_, state_pools_);
  }
  return logits;
}

void Qwen3_5ExecutableModel::sample_decode_step(DecodeStep& step,
    const SamplingBatchInfo& sampling) {
  runner_.decode_relay().sample(step, sampling);
}
std::vector<SampledToken> Qwen3_5ExecutableModel::collect_decode_step(DecodeStep& step) {
  return runner_.decode_relay().collect(step);
}

} // namespace qvac_grid
