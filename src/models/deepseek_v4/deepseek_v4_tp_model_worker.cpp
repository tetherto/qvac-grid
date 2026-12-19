#include "qvac_grid/managers/overlap_utils.h"
#include "qvac_grid/managers/scheduler_components/dp_attn.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_tp_model_worker.h"

#include "qvac_grid/distributed/custom_all_reduce_dispatch.h"
#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attention.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_cache_layout.h"
#include "qvac_grid/model_executor/pool_configurator.h"
#include "qvac_grid/mem_cache/kv_cache_configurator.h"
#include "qvac_grid/mem_cache/kv_cache_dtype.h"
#include "qvac_grid/model_executor/memory_defaults.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/layers/moe/method_config.h"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid {

DeepseekV4TpModelWorker::DeepseekV4TpModelWorker(Config config)
    : device_(config.device),
      rank_(config.rank),
      config_(DeepseekV4ModelConfig::from_model_directory(config.model_directory)) {
  auto startup_graph_cleanup = std::unique_ptr<DeepseekV4TpModelWorker,
      std::function<void(DeepseekV4TpModelWorker*)>>(this, [](auto* worker) {
        if (worker->draft_worker_) worker->draft_worker_->runner().release_cuda_graphs();
        if (worker->runner_) worker->runner_->release_cuda_graphs();
        worker->decode_inputs_.clear();
      });
  config_.moe_runner_backend = config.moe_runner_backend;
  const at::Device device(at::kCUDA, config.device);
  // KVCacheConfigurator profiles every launch; --max-total-tokens only caps
  // the profiled pools (config_from_budget).
  const std::int64_t pre_load_available = available_device_memory_bytes(config.device);
  if (config.mem_fraction_static == 0.) {
    const double capacity = device_memory_capacity_mib(config.device);
    MemFractionInputs fraction;
    fraction.gpu_mem_mib = capacity;
    fraction.activation_tokens = std::max<std::int64_t>(config.chunked_prefill_size, 2048);
    fraction.tp_size = config.world_size;
    // Config carries the resolved cuda_graph_config[decode].bs; max_bs is
    // its maximum.
    if (config.cuda_graph && !config.graph_batch_sizes.empty())
      fraction.decode_graph_max_bs = *std::max_element(
          config.graph_batch_sizes.begin(), config.graph_batch_sizes.end());
    config.mem_fraction_static = default_mem_fraction_static(fraction);
  }
  package_ = std::make_shared<AotKernelPackage>(KernelManifest::from_file(config.manifest),
                                                config.artifacts);
  package_->preflight(config.dspark ? "DeepseekV4ForCausalLMDSpark"
                                    : "DeepseekV4ForCausalLM",
                      AotKernelPackage::device_target(config.device), config.world_size);
  // The shared Sampler's kernels (FlashInfer sampling, the penalty and
  // seeded-sampling Triton kernels) and DeepGEMM's, compiled at run time.
  sampling_kernels_ = std::make_shared<PackageKernels>(package_, config.device);
  ops_ = std::make_unique<DeepseekAotOps>(*package_, config.device);
  deep_gemm_ = &sampling_kernels_->deep_gemm();
  // DeepGEMM's FP8 GEMMs are pre-compiled for every M on the node's first
  // rank; the other ranks compile on demand into, or load from, the same
  // cache.
  if (config.rank == 0)
    deep_gemm_->set_fp8_precompile(deep_gemm_precompile_m_list(config.chunked_prefill_size));
  flash_mla_ = std::make_unique<FlashMlaAot>(*package_, config.device);
  // The FlashInfer all-reduce fusion is on for DeepSeek V4 at TP > 1 whether
  // or not --disable-custom-all-reduce is given (that flag only drops the
  // custom all-reduce).
  ModelRunnerConfig runner_config;
  runner_config.devices = {config.device};
  runner_config.communication_module =
      compile_flashinfer_module(*package_, config.device, "trtllm_comm").path;
  runner_config.rendezvous = config.rendezvous;
  runner_config.communication_max_tokens = 2048;
  runner_config.communication_hidden_size = config_.hidden_size;
  runner_config.sampling_kernels = sampling_kernels_.get();
  runner_config.random_seed = config.random_seed;
  runner_config.sampling_backend = config.sampling_backend;
  // Attention DP within TP:
  // the runner derives the attention-TP group and synchronizes MLP batches.
  const ParallelTopology topology(config.world_size, config.attn_dp_size, 1);
  dp_attention_ = topology.attn_dp_size() > 1;
  DeepseekV4AttentionParallel attention_parallel;
  if (dp_attention_) {
    runner_config.dp_attention = DpAttentionConfig{topology, config.rank, config_.hidden_size};
    // get_spec().speculative_algorithm is not None.
    runner_config.dp_attention->speculative = config.dspark;
    attention_parallel = {topology.attn_tp_rank(config.rank), topology.attn_tp_size(),
                          config.enable_dp_lm_head};
  } else if (config.enable_dp_lm_head) {
    throw std::invalid_argument("--enable-dp-lm-head requires attention DP");
  }
  const std::optional<DpAttentionConfig> dp_config = runner_config.dp_attention;
  runner_ = std::make_unique<ModelRunner>(std::move(runner_config));
  group_ = runner_->group();
  // GroupCoordinator's ca_comm (dispatch_custom_allreduce): the all-reduces
  // the FlashInfer workspace does not cover go to CustomAllReduceV2 when it
  // takes the size.
  dispatch_custom_allreduce(*group_, *package_, *sampling_kernels_,
                            collective_group_devices(*group_), config.disable_custom_all_reduce,
                            "DeepSeek V4 collective");
  // The derived attention group inherits the custom-allreduce policy.
  if (const auto& attention = runner_->attention_tp_group(); attention && attention != group_)
    dispatch_custom_allreduce(*attention, *package_, *sampling_kernels_,
                              collective_group_devices(*attention), config.disable_custom_all_reduce,
                              "DeepSeek V4 attention collective");
  // GroupCoordinator(use_torch_symm_mem_all_reduce=--enable-torch-symm-mem).
  if (config.enable_torch_symm_mem) group_->enable_torch_symm_mem();
  // ModelRunner first: it owns the TP group above and the shared
  // Sampler (ModelRunner.sampler); the adapter keeps its own cache, bound in
  // alloc_memory_pool. initialize() loads the target (load_model).
  // layer_limit 0 is the full model. A later pipeline stage passes its slice
  // and may forward with split_forward_count other than 1.
  auto executable = std::make_unique<DeepseekV4ExecutableModel>(
      [this, config, device, attention_parallel]() -> DeepseekV4ForCausalLM& {
        weights_ = std::make_unique<DeepseekV4Weights>(config.model_directory, config_,
                                                       config.rank, config.world_size, device,
                                                       attention_parallel);
        weights_->load_target(0);
        model_ = std::make_unique<DeepseekV4ForCausalLM>(*weights_, config_, *ops_, *deep_gemm_,
                                                         *flash_mla_, config.rank,
                                                         config.world_size, 0, config.dspark);
        if (config.mem_fraction_static > 0.0)
          model_->set_mem_fraction_static(config.mem_fraction_static);
        // The LogitsProcessor's logits gatherer. DeepSeek V4 has no EAGLE
        // top-k.
        model_->set_logits_gatherer(make_logits_gatherer(
            group_, *sampling_kernels_, config.max_running_requests,
            config.speculative_num_draft_tokens, 0));
        prewarm_mhc_kernels(config.chunked_prefill_size);
        prewarm_prefill_triton_kernels(config.max_sequence_length, config.max_running_requests);
        return *model_;
      },
      config_.vocab_size,
      [this](at::Tensor& tensor) { all_reduce(tensor); },
      [this](const at::Tensor& tensor) { return all_gather(tensor); }, 0);
  executable_ = executable.get();
  {
    ModelFactory factory;
    factory.make_model = [&](ModelRunner&) -> std::unique_ptr<ExecutableModel> {
      return std::move(executable);
    };
    runner_->initialize_model(factory);
  }
  runner_->initialize();
  if (dp_config) {
    executable_->set_dp_attention({*dp_config, group_, runner_->attention_tp_group(),
                                   sampling_kernels_.get()});
    model_->set_dp_attention_logits({*dp_config, group_, runner_->attention_tp_group()},
                                    config.enable_dp_lm_head);
  }
  if (config.dspark) {
    ModelRunnerConfig draft_config;
    draft_config.devices = {config.device};
    draft_config.init_collectives = false;
    draft_config.group = group_;
    draft_config.random_seed = config.random_seed;
    // The draft runs on the target's DP geometry and attention-TP group.
    if (dp_config) {
      draft_config.dp_attention = dp_config;
      draft_config.attention_tp_group = runner_->attention_tp_group();
    }
    ModelFactory factory;
    factory.make_model = [&, config, attention_parallel](ModelRunner&) {
      auto model = std::make_unique<DeepseekV4DSparkExecutableModel>(config_.vocab_size,
          std::make_unique<DeepseekV4Weights>(config.model_directory, config_, config.rank,
              config.world_size, at::Device(at::kCUDA, config.device), attention_parallel),
          [this, config](DeepseekV4Weights& weights) {
            weights.share_target_vocabulary(*weights_);
            weights.load_dspark();
            return std::make_unique<DeepseekV4ForCausalLMDSpark>(weights, config_,
                *ops_, *deep_gemm_, *flash_mla_, config.rank, config.world_size,
                config.random_seed);
          }, [this](at::Tensor& tensor) { all_reduce(tensor); },
          [this](const at::Tensor& tensor) { return all_gather(tensor); });
      draft_executable_ = model.get();
      return model;
    };
    initial_draft_worker_ = std::make_unique<DraftTpModelWorker>(
        std::make_unique<ModelRunner>(std::move(draft_config), factory));
    draft_worker_ = initial_draft_worker_.get();
    draft_worker_->runner().initialize();
    draft_ = &draft_executable_->model();
    if (dp_config)
      draft_executable_->set_dp_attention({*dp_config, group_, runner_->attention_tp_group(),
                                           sampling_kernels_.get()});
  }
  // Both target and draft weights are resident. Rank-minimum profiles keep
  // every scheduler's logical pools identical.
  std::vector<at::Tensor> before{at::full({1}, pre_load_available,
      at::TensorOptions().device(device).dtype(at::kLong))};
  group_->all_reduce_min(before);
  const auto minimum_before = before.front().item<std::int64_t>();
  before.clear();
  const int devices[] = {config.device};
  KvTokenBudgetInputs profile;
  profile.pre_model_load_available_bytes = minimum_before;
  profile.available_bytes = KVCacheConfigurator::minimum_available_bytes(devices, group_);
  profile.mem_fraction_static = config.mem_fraction_static;
  const auto rest = profile_available_memory_gib(profile);
  // create_memory_pool_configurator -> the shared DSV4PoolConfigurator.
  const std::int64_t draft_tokens = config.dspark ? config_.dspark_block_size + 1 : 0;
  const auto layout = DeepseekV4CacheLayout::from_config(config_, draft_tokens);
  DSV4PoolConfigurator::Options sizing;
  for (const auto& layer : layout.target_layers)
    sizing.compress_ratios.push_back(layer.compression_ratio);
  sizing.qk_nope_head_dim = layout.qk_nope_head_dim;
  sizing.qk_rope_head_dim = layout.qk_rope_head_dim;
  sizing.index_head_dim = layout.index_head_dim;
  sizing.sliding_window = config_.sliding_window;
  sizing.context_length = config.max_sequence_length;
  sizing.page_size = layout.page_size;
  sizing.kv_page_alignment = DeepseekV4CacheLayout::kKvPageAlignment;
  sizing.max_running_requests = config.max_running_requests;
  sizing.attn_dp_size = topology.attn_dp_size();
  sizing.chunked_prefill_size = config.chunked_prefill_size;
  sizing.swa_full_tokens_ratio = config.swa_full_tokens_ratio;
  sizing.disable_radix_cache = !config.radix_cache;
  sizing.disable_overlap_schedule = config.disable_overlap_schedule;
  sizing.speculative = config.dspark;
  if (config.dspark) {
    // DSpark resolves speculative_num_steps and eagle_topk to 1.
    sizing.speculative_num_steps = sizing.speculative_eagle_topk = 1;
    sizing.speculative_num_draft_tokens = sizing.alloc_len_per_decode = draft_tokens;
  }
  const DSV4PoolConfigurator configurator(std::move(sizing));
  auto pools = configurator.calculate_pool_sizes(
      static_cast<std::int64_t>(rest * (std::int64_t{1} << 30)));
  if (rank_ == 0) std::fprintf(stderr, "%s\n", deepseek_v4_pool_sizes_log(pools).c_str());
  if (config.max_total_tokens > 0 && config.max_total_tokens < pools.max_total_num_tokens) {
    pools = configurator.calculate_pool_sizes_from_max_tokens(config.max_total_tokens);
    if (rank_ == 0) std::fprintf(stderr, "%s\n", deepseek_v4_pool_sizes_log(pools).c_str());
  }
  pools.max_running_requests = configurator.resolve_max_num_reqs(pools.max_total_num_tokens);
  pools = configurator.finalize_with_max_running_requests(pools);
  config.max_total_tokens = pools.max_total_num_tokens;
  config.max_running_requests = pools.max_running_requests;
  const std::int64_t page_count = pools.max_total_num_tokens / layout.page_size;
  const std::int64_t swa_page_count = pools.swa_max_total_num_tokens / layout.page_size;
  if (rank_ == 0)
    std::fprintf(stderr, "DSV4 profiled pools: requests=%ld mem_fraction_static=%.6f\n",
        pools.max_running_requests, config.mem_fraction_static);
  executable_->bind_cache(std::make_unique<DeepseekV4TokenToKvPool>(
      config_, config.max_running_requests, config.max_sequence_length, page_count,
      draft_tokens, device, swa_page_count), draft_);
  runner_->configure_request_capacity(config.max_running_requests + 1);
  runner_->bind_request_pool(executable_->cache().shared_request_pool());
  runner_->alloc_memory_pool();
  if (draft_) {
    draft_worker_->runner().bind_request_pool(runner_->request_pool());
    draft_executable_->bind_cache(executable_->cache());
    draft_worker_->runner().alloc_memory_pool();
  }
  runner_->init_attention_backends(make_dsv4_attention_backend(*ops_, config_, executable_->cache()));
  if (draft_)
    draft_worker_->runner().init_attention_backends(
        make_dsv4_attention_backend(*ops_, config_, executable_->cache(), true));
  // The pools as the loop sizes itself by them. DSpark runs whole rounds of
  // one verify window (speculative_num_steps and speculative_eagle_topk 1),
  // each taking num_draft_tokens KV positions.
  cuda_graph_ = config.cuda_graph;
  random_seed_ = config.random_seed;
  // The MoE TP gather needs a gathered buffer under attention DP, so buckets
  // align to the attention-TP size.
  if (config.cuda_graph && !config.graph_batch_sizes.empty())
    graph_batch_sizes_ = get_batch_sizes_to_capture(
        config.graph_batch_sizes, config.max_running_requests,
        dp_attention_ ? topology.attn_tp_size() : 1);
  info_.vocab_size = config_.vocab_size;
  info_.eos_token_ids = config_.eos_token_ids;
  info_.kv_page_size = executable_->cache().layout().page_size;
  info_.kv_page_count = executable_->cache().page_count();
  info_.sliding_window_size = config_.sliding_window;
  info_.swa_kv_page_count = executable_->cache().swa_page_count();
  info_.max_running_requests = static_cast<std::size_t>(config.max_running_requests);
  // apply_deepseek_v4_defaults: the DSV4 attention backend, its FP8 KV pool
  // and the FP4-expert MoE runner the FusedMoE layers resolve.
  info_.mem_fraction_static = config.mem_fraction_static;
  info_.attention_backend = "dsv4";
  info_.kv_cache_dtype = "fp8_e4m3";
  info_.moe_runner_backend = resolve_moe_runner_backend(
      "fp8", true, config.moe_runner_backend, device_capability(device));
  info_.supports_mixed_forward = true;
  if (config.dspark) {
    info_.speculative.kind = Info::Speculative::Kind::kDSparkRound;
    info_.speculative.num_steps = 1;
    info_.speculative.eagle_topk = 1;
    info_.speculative.num_draft_tokens = config_.dspark_block_size + 1;
    info_.speculative.alloc_len_per_decode = config_.dspark_block_size + 1;
  }
  // DSpark draft/verify graphs belong to the shared DSparkWorker; the
  // target captures ordinary decode graphs only without speculation.
  CudaGraphInit graphs = config.dspark ? CudaGraphInit{}
      : decode_graph_init(graph_batch_sizes_, cuda_graph_, config.max_sequence_length);
  if (!config.prefill_cuda_graph_bs.empty()) {
    if (dp_attention_)
      throw std::invalid_argument(
          "DeepSeek V4 breakable prefill CUDA graphs do not support attention DP yet; "
          "use --cuda-graph-backend-prefill disabled");
    const auto& buckets = config.prefill_cuda_graph_bs;
    graphs.prefill = executable_->prefill_graph_init(*runner_, buckets,
        std::min({buckets.back(), config.max_total_tokens, config.max_sequence_length}));
  }
  runner_->init_cuda_graphs(std::move(graphs));
  if (!config.prefill_cuda_graph_bs.empty())
    info_.prefill_cuda_graph_bs = runner_->captured_prefill_buckets();

  startup_graph_cleanup.release();
}

HiCacheDevicePools DeepseekV4TpModelWorker::get_hicache_device_pools() const {
  // DSpark is the only V4 speculative worker; its compressed-KV draft is
  // packed.
  if (info_.speculative_enabled() && !draft_executable_)
    throw std::logic_error("HiCache packed draft pool descriptors are not attached");
  const auto& pool = cache();
  const auto& layout = pool.layout();
  HiCacheCompressedDevicePool compressed;
  compressed.infos = pool.get_device_pool_infos();
  std::vector<int> layers;
  for (std::size_t layer = 0; layer < layout.target_layers.size(); ++layer) {
    compressed.stage_layer_ids.push_back(static_cast<std::int64_t>(layer));
    layers.push_back(static_cast<int>(layer));
  }
  compressed.page_size = layout.page_size;
  compressed.swa_page_size = layout.swa_page_size;
  compressed.full_size = info_.kv_page_count * info_.kv_page_size;
  compressed.swa_size = info_.swa_kv_page_count * info_.kv_page_size;
  compressed.kv_cache_dtype = resolve_kv_cache_dtype(info_.kv_cache_dtype, at::kBFloat16);
  auto* storage = &executable_->cache().storage();
  compressed.register_layer_transfer_counter = [storage, layers](LayerDoneCounter* counter) {
    storage->register_layer_transfer_counter(counter, layers);
  };
  if (draft_executable_) compressed.packed_drafts.push_back(draft_executable_->get_device_pool_infos());
  HiCacheDevicePools pools;
  pools.compressed = std::move(compressed);
  pools.kernels = sampling_kernels_;
  return pools;
}

DeepseekV4TpModelWorker::~DeepseekV4TpModelWorker() {
  // Both owners must release before any metadata, draft cache or target storage.
  if (draft_worker_) draft_worker_->runner().release_cuda_graphs();
  if (runner_) runner_->release_cuda_graphs();
  decode_inputs_.clear();
}
void DeepseekV4TpModelWorker::shutdown_collectives() {
  if (draft_worker_) draft_worker_->runner().release_cuda_graphs();
  runner_->release_cuda_graphs();
  graphs_ = nullptr;
  decode_inputs_.clear();
  runner_->shutdown_collectives();
}

void DeepseekV4TpModelWorker::prewarm_mhc_kernels(std::int64_t chunked_prefill_size) {
  // At the end of the target's load_weights and before the memory pool:
  // compile the mHC kernels of every prenorm split count up to the
  // scheduler's chunked_prefill_size, so no serving forward waits for a
  // run-time compile; then drop the transient buffers before the pool is
  // sized and wait for every rank.
  const auto start = std::chrono::steady_clock::now();
  const std::size_t buckets = model_->prewarm_mhc_kernels(chunked_prefill_size);
  c10::cuda::getCurrentCUDAStream(device_).synchronize();
  const double compile_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  c10::cuda::CUDACachingAllocator::emptyCache();
  group_->barrier();
  const double total_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  if (rank_ == 0) {
    std::fprintf(stderr,
                 "DeepSeek V4 MHC prenorm prewarm: %zu n_splits buckets\n"
                 "DeepSeek V4 MHC prewarm at load: compile %.1fs, rank sync +%.1fs\n",
                 buckets, compile_seconds, total_seconds - compile_seconds);
  }
}

void DeepseekV4TpModelWorker::prewarm_prefill_triton_kernels(std::int64_t max_sequence_length,
                                                             std::int64_t max_running_requests) {
  // The sparse-prefill Triton kernels specialize on request lengths (token
  // count, compressed length, selection width), so a new key would otherwise
  // compile when a served prompt first reaches it. Compile every key the
  // configuration can reach at load instead, next to the mHC prewarm.
  // forward_prefill_impl combines one request row per launch.
  const auto start = std::chrono::steady_clock::now();
  const DeepseekV4CacheLayout& layout = DeepseekV4CacheLayout::packaged_defaults();
  std::set<std::int64_t> ratios;
  for (const std::int64_t ratio : config_.compress_ratios)
    if (ratio > 0) ratios.insert(ratio);
  std::set<std::int64_t> page_sizes{layout.page_size, layout.swa_page_size};
  for (const std::int64_t ratio : ratios) page_sizes.insert(layout.page_size / ratio);
  ops_->prepare_dequantize_k_cache_paged(
      std::vector<std::int64_t>(page_sizes.begin(), page_sizes.end()));
  // The C4 indexer's [tokens, index_topk] selection and C128's [tokens, T]
  // positions (T = sequence_length / 128 >= 1), both with the default window.
  // A multi-request EXTEND combines C4 rows and the window-only rows
  // (SWA-only layers, C128 requests before their first boundary) of up to
  // max_running_requests requests in one launch; C128 combines per request.
  constexpr std::int64_t kWindow = 128;
  const std::int64_t batch_requests = std::max<std::int64_t>(1, max_running_requests);
  if (ratios.contains(4))
    ops_->prepare_combine_topk_swa_indices(4, kWindow, config_.index_topk, config_.index_topk,
                                           batch_requests);
  if (ratios.contains(128))
    ops_->prepare_combine_topk_swa_indices(
        128, kWindow, 1, std::max<std::int64_t>(1, max_sequence_length / 128), 1);
  ops_->prepare_combine_topk_swa_indices(1, kWindow, 0, 0, batch_requests);
  if (rank_ == 0) {
    std::fprintf(stderr, "DeepSeek V4 sparse-prefill Triton prewarm at load: %.1fs\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  }
}

void DeepseekV4TpModelWorker::all_reduce(at::Tensor& tensor) {
  std::vector<at::Tensor> values{tensor};
  group_->all_reduce_sum(values);
  tensor = std::move(values.front());
}

at::Tensor DeepseekV4TpModelWorker::all_gather(const at::Tensor& tensor) {
  return group_->all_gather(tensor);
}

CudaGraphInit DeepseekV4TpModelWorker::decode_graph_init(
    const std::vector<std::int64_t>& graph_batch_sizes, bool cuda_graph,
    std::int64_t max_sequence_length) {
  const std::int64_t verify_window = config_.dspark_block_size + 1;
  CudaGraphInit init;
  if (graph_batch_sizes.empty() || !cuda_graph || max_sequence_length < 128 + 3 + verify_window)
    return init;
  decode_pool_ = at::cuda::graph_pool_handle();
  CudaGraphInit::Decode decode;
  decode.batch_sizes = graph_batch_sizes;
  decode.pool = decode_pool_;
  decode.on_built = [this](CudaGraphRunner& graphs) { graphs_ = &graphs; };
  decode.make_model = [this](const DecodeGraphKey& key) -> std::unique_ptr<CudaGraphModel> {
    return decode_inputs_.at(key.batch_size)->make_decode_model(
        std::vector<std::int64_t>(key.batch_size, 128),
        [this](const ForwardBatch& batch) {
          std::vector<DeepseekV4RequestAllocation> requests;
          for (auto slot : batch.req_pool_indices_cpu) requests.push_back(row(slot));
          return requests;
        }, [this](const DeepseekV4GraphState& state) { record_graph_state(state); },
        dp_attention_ ? executable_ : nullptr);
  };
  // parallel_state.graph_capture: every group's custom all-reduce capture()
  // context (TP, attention TP) across the whole capture, its inputs
  // registered after it. The capture rows are padding requests held for the
  // whole capture.
  auto warm_requests = std::make_shared<std::vector<DeepseekV4RequestAllocation>>();
  decode.capture_scope = [this, warm_requests, verify_window](const std::function<void()>& capture) {
    auto collectives = runner_->graph_capture();
    DeepseekV4TokenToKvPool& pool = cache();
    const auto warm_count = static_cast<std::size_t>(graph_batch_sizes_.back());
    warm_requests->reserve(warm_count);
    for (std::size_t row = 0; row < warm_count; ++row) {
      auto allocation = pool.allocate_padding_request();
      if (!allocation || !pool.reserve(*allocation, 128 + 3 + verify_window, false))
        throw std::runtime_error("cannot allocate DeepSeek decode graph capture request");
      warm_requests->push_back(*allocation);
    }
    capture();
    for (const auto& request : *warm_requests) pool.release(request);
    warm_requests->clear();
    collectives.finish();
  };
  // Ordinary buckets replay serially. Capture largest-first into a shared
  // allocator pool rather than retaining scratch once per bucket.
  decode.capture_bucket = [this, warm_requests](CudaGraphRunner& graphs, std::int64_t batch) {
    std::vector<DeepseekV4RequestAllocation> requests(
        warm_requests->begin(), warm_requests->begin() + batch);
    auto& inputs = decode_inputs_[batch];
    inputs = std::make_unique<DeepseekV4CudaGraphRunner>(
        *model_, nullptr, *ops_, config_, cache(), requests,
        [this](at::Tensor& tensor) { all_reduce(tensor); },
        [this](const at::Tensor& tensor) { return all_gather(tensor); },
        device_, graph_batch_sizes_, true, true, [this] { group_->barrier(); }, decode_pool_);
    inputs->set_capture_enabled(true);
    graphs.capture({ForwardMode::DECODE, 1, batch, 0});
    inputs->set_capture_enabled(false);
    inputs->synchronize();
  };
  init.decode = std::move(decode);
  return init;
}

const DeepseekV4RequestAllocation& DeepseekV4TpModelWorker::row(std::int64_t state_slot) const {
  const auto found = rows_.find(state_slot);
  if (found == rows_.end())
    throw std::invalid_argument("DeepSeek request row " + std::to_string(state_slot) +
                                " has no sequence");
  return found->second;
}

void DeepseekV4TpModelWorker::record_graph_state(const DeepseekV4GraphState& state) {
  graph_state_ = state;
  ++replayed_steps_;
}

namespace {

// Host token ids on the device (a pinned staging copy, stream ordered).
at::Tensor device_tokens(std::span<const std::int64_t> tokens, int device) {
  at::Tensor host = at::empty({static_cast<std::int64_t>(tokens.size())},
                              at::TensorOptions().device(at::kCPU).dtype(at::kLong).pinned_memory(true));
  std::copy(tokens.begin(), tokens.end(), host.data_ptr<std::int64_t>());
  return host.to(at::Device(at::kCUDA, device), /*non_blocking=*/true);
}

}  // namespace

MLPSyncBatchInfo::Exchange DeepseekV4TpModelWorker::dp_attention_device_exchange() {
  if (!dp_attention_) throw std::logic_error("DeepSeek worker has no attention DP");
  return make_mlp_sync_device_exchange(group_);
}

ModelRunnerOutput DeepseekV4TpModelWorker::forward(ForwardBatch& batch) {
  // An empty attention-DP shard still enters the MLP-synchronized forward.
  if (dp_attention_ && batch.forward_mode == ForwardMode::IDLE) {
    static const std::vector<DeepseekV4RequestAllocation> none;
    return executable_->run_batch(*runner_, batch, none);
  }
  const std::vector<std::int64_t>& slots = batch.req_pool_indices_cpu;
  const auto rows = static_cast<std::int64_t>(slots.size());
  if (rows == 0 || !batch.input_ids.defined())
    throw std::invalid_argument("DeepSeek forward batch has no rows");
  if (batch.forward_mode == ForwardMode::DECODE) {
    // Disabling graphs must keep the batched model forward; it must
    // not turn one scheduler batch into serial per-request forwards.
    if (batch.seq_lens_cpu.size() != slots.size() || batch.input_ids.numel() != rows)
      throw std::invalid_argument("DeepSeek DECODE batch rows differ");
    std::vector<DeepseekV4RequestAllocation> allocations;
    std::vector<std::int64_t> host_positions;
    for (std::size_t index = 0; index < slots.size(); ++index) {
      allocations.push_back(row(slots[index]));
      host_positions.push_back(batch.seq_lens_cpu[index] - 1);
    }
    const auto positions = at::tensor(
        host_positions, batch.input_ids.options().dtype(at::kLong));
    batch.positions = positions;
    return executable_->run_batch(*runner_, batch, allocations);
  } else if (batch.forward_mode == ForwardMode::EXTEND ||
             batch.forward_mode == ForwardMode::MIXED) {
    if (!batch.extend_prefix_lens_cpu || !batch.extend_seq_lens_cpu ||
        batch.extend_prefix_lens_cpu->size() != slots.size() ||
        batch.extend_seq_lens_cpu->size() != slots.size())
      throw std::invalid_argument("DeepSeek extend batch has no lengths");
    const auto& prefixes = *batch.extend_prefix_lens_cpu;
    const auto& lengths = *batch.extend_seq_lens_cpu;
    if (batch.forward_mode == ForwardMode::EXTEND &&
        static_cast<std::size_t>(batch.num_prefill_reqs) != slots.size())
      throw std::invalid_argument("DeepSeek EXTEND batch has non-prefill rows");
    // The scheduler's batch itself goes through ModelRunner.forward, so the
    // fields it carries (DP token counts among them) reach the model.
    std::vector<at::Tensor> row_positions;
    std::vector<DeepseekV4RequestAllocation> allocations;
    std::vector<std::int64_t> spans;
    const auto cuda = batch.input_ids.options().dtype(at::kLong);
    std::int64_t tokens = 0;
    for (std::size_t index = 0; index < slots.size(); ++index) {
      allocations.push_back(row(slots[index]));
      spans.push_back(lengths[index]);
      row_positions.push_back(
          at::arange(prefixes[index], prefixes[index] + lengths[index], cuda));
      tokens += lengths[index];
    }
    if (batch.input_ids.numel() != tokens)
      throw std::invalid_argument("DeepSeek extend batch input ids differ from its lengths");
    // One request's EXTEND is the single-request prefill; otherwise one
    // packed forward over every row (MIXED with decode rows).
    const bool packed = batch.forward_mode != ForwardMode::EXTEND || rows != 1;
    batch.positions = packed ? at::cat(row_positions, 0).contiguous() : row_positions.front();
    return executable_->run_batch(*runner_, batch, allocations, packed ? &spans : nullptr);
  }
  throw std::invalid_argument("DeepSeek forward takes EXTEND, MIXED and DECODE batches");
}

std::unique_ptr<Sampler::Pending> DeepseekV4TpModelWorker::launch_sample(
    at::Tensor& logits, const SamplingBatchInfo& info) {
  return sampler().launch(logits, info);
}

std::vector<SampledToken> DeepseekV4TpModelWorker::collect_sample(Sampler::Pending& pending) {
  return sampler().collect(pending);
}

void DeepseekV4TpModelWorker::begin_external_sequence(std::int64_t state_slot,
                                                      std::int64_t recurrent_slot,
                                                      std::int64_t prefix_length) {
  (void)recurrent_slot;  // no recurrent layers
  if (rows_.contains(state_slot))
    throw std::logic_error("DeepSeek request row already has a sequence");
  const auto allocation = cache().claim_request(state_slot, prefix_length);
  if (!allocation) throw std::runtime_error("DeepSeek request row is taken");
  rows_.emplace(state_slot, *allocation);
}

void DeepseekV4TpModelWorker::assign_kv_locations(std::int64_t state_slot, std::int64_t start,
                                                  std::span<const std::int32_t> locations) {
  cache().assign_locations(row(state_slot), start, locations);
}

void DeepseekV4TpModelWorker::assign_kv_locations_batch(
    std::span<const KvLocationWrite> writes) {
  std::vector<DeepseekV4TokenToKvPool::LocationWrite> rows;
  rows.reserve(writes.size());
  for (const KvLocationWrite& write : writes)
    rows.push_back({row(write.state_slot), write.start, write.locations});
  cache().assign_locations(rows);
}

void DeepseekV4TpModelWorker::end_kv_sequence(std::int64_t state_slot) {
  const auto found = rows_.find(state_slot);
  if (found == rows_.end()) return;
  if (cache().active(found->second)) cache().release(found->second);
  rows_.erase(found);
}

std::int64_t DeepseekV4TpModelWorker::kv_sequence_length(std::int64_t state_slot) const {
  return cache().sequence_length(row(state_slot));
}

std::int64_t DeepseekV4TpModelWorker::kv_page_table_entries() const {
  // The request rows' assigned locations (their req_to_token entries).
  std::int64_t entries = 0;
  for (const auto& [slot, allocation] : rows_) entries += cache().reserved_length(allocation);
  return entries;
}

void DeepseekV4TpModelWorker::copy_recurrent_slot(std::int64_t, std::int64_t) {
  throw std::logic_error("DeepSeek V4 has no recurrent state");
}

void DeepseekV4TpModelWorker::clear_recurrent_slot(std::int64_t) {
  throw std::logic_error("DeepSeek V4 has no recurrent state");
}

void DeepseekV4TpModelWorker::sync_kv_mapping(const SwaMappingUpdate& update,
                                              std::span<const std::int64_t> mapping) {
  cache().sync_mapping(update, mapping);
}

void DeepseekV4TpModelWorker::truncate_kv_sequence(std::int64_t state_slot, std::int64_t length) {
  cache().truncate(row(state_slot), length);
}

std::optional<DecodeStep> DeepseekV4TpModelWorker::launch_decode_step(
    std::span<const std::int64_t> slots, std::span<const std::int64_t> positions,
    std::span<const std::int64_t> seeds, std::span<const std::int64_t> tracks,
    const SamplingBatchInfo* sampling) {
  if (slots.size()>info_.max_running_requests) return std::nullopt;
  return relay_decode_step(slots,positions,seeds,tracks,sampling,nullptr);
}
DecodeStep DeepseekV4TpModelWorker::launch_dp_decode_step(const ScheduleBatch& mlp_sync,
    std::span<const std::int64_t> slots, std::span<const std::int64_t> positions,
    std::span<const std::int64_t> seeds, std::span<const std::int64_t> tracks,
    const SamplingBatchInfo* sampling, const DecodeInput* input) {
  if (input) throw std::logic_error("DeepSeek V4 decode steps take host seeds");
  if (slots.size()>info_.max_running_requests)
    throw std::logic_error("synchronized DP decode step exceeds the request pool");
  return relay_decode_step(slots,positions,seeds,tracks,sampling,&mlp_sync);
}
DecodeStep DeepseekV4TpModelWorker::relay_decode_step(std::span<const std::int64_t> slots,
    std::span<const std::int64_t> positions, std::span<const std::int64_t> seeds,
    std::span<const std::int64_t> tracks, const SamplingBatchInfo* sampling,
    const ScheduleBatch* mlp_sync) {
  return runner_->decode_relay().launch(slots,positions,seeds,tracks,sampling,
      [this](ForwardBatch& batch) {
        std::vector<DeepseekV4RequestAllocation> requests;
        for (auto slot:batch.req_pool_indices_cpu) requests.push_back(row(slot));
        return executable_->run_batch(*runner_,batch,requests);
      }, nullptr, mlp_sync);
}
void DeepseekV4TpModelWorker::sample_decode_step(DecodeStep& step, const SamplingBatchInfo& sampling) {
  runner_->decode_relay().sample(step,sampling);
}
std::vector<SampledToken> DeepseekV4TpModelWorker::collect_decode_step(DecodeStep& step) {
  return runner_->decode_relay().collect(step);
}

std::int64_t DeepseekV4TpModelWorker::max_decode_step_batch() const {
  return cuda_graph_ && !graph_batch_sizes_.empty() ? graph_batch_sizes_.back() : 0;
}

std::optional<SpeculativeStep> DeepseekV4TpModelWorker::launch_speculative_step(
    std::span<const std::int64_t>, std::size_t, std::span<const std::int64_t>, std::int64_t) {
  throw std::logic_error("DeepSeek DSpark runs on the shared DSparkWorker");
}

std::vector<SpeculativeModelOutput> DeepseekV4TpModelWorker::collect_speculative_step(
    const SpeculativeStep&, std::span<const SpeculativeDecodeRequest>) {
  throw std::logic_error("DeepSeek DSpark runs on the shared DSparkWorker");
}

std::vector<SpeculativeModelOutput> DeepseekV4TpModelWorker::speculative_decode_greedy_batch(
    std::span<const SpeculativeDecodeRequest>, std::size_t, std::span<const std::int64_t>,
    std::int64_t) {
  throw std::logic_error("DeepSeek DSpark runs on the shared DSparkWorker");
}

void DeepseekV4TpModelWorker::extend_speculative_sequence(std::int64_t, std::int64_t,
                                                          const at::Tensor&, const at::Tensor&,
                                                          const at::Tensor&, const at::Tensor &, bool) {
  throw std::logic_error("DeepSeek DSpark takes the target hidden states in every forward");
}

void DeepseekV4TpModelWorker::end_speculative_sequence(std::int64_t) {
  // The DSpark draft keeps no per-request session beyond the KV pool row.
}

void DeepseekV4TpModelWorker::draft_extend_for_prefill(std::span<const std::int64_t>) {
  // Every EXTEND and MIXED forward already injected the target hidden states
  // into the DSpark draft (DeepseekV4ExecutableModel::run_batch).
}

SpeculativeRoundOutput DeepseekV4TpModelWorker::speculative_round(
    std::span<const SpeculativeRoundRow>, const SamplingBatchInfo&, std::int64_t) {
  throw std::logic_error("DeepSeek target requires the DSpark worker wrapper");
}

void DeepseekV4TpModelWorker::clear_cache_pool() {
  if (draft_worker_) draft_worker_->runner().reset_state();
}

DecodeGraphState DeepseekV4TpModelWorker::decode_cuda_graph_state() const {
  // The buckets, and the graph runner of the last step or round that ran
  // entirely on CUDA graphs: its captured draft and target-verify graphs,
  // and how many such steps and rounds ran.
  DecodeGraphState state;
  state.batch_sizes = graph_batch_sizes_;
  if (graphs_) state = graphs_->state();
  state.capture_count += static_cast<std::uint64_t>(graph_state_.captured_draft_graphs +
                                                   graph_state_.captured_target_graphs);
  state.replay_count = replayed_steps_;
  return state;
}

std::size_t DeepseekV4TpModelWorker::decode_cuda_graph_node_count(const DecodeGraphKey& key) const {
  if (graphs_ && graphs_->contains(key)) return graphs_->node_count(key);
  return static_cast<std::size_t>(graph_state_.node_count);
}

void DeepseekV4TpModelWorker::invalidate_decode_cuda_graphs() {
  if (draft_worker_) draft_worker_->runner().release_speculative_graphs();
  runner_->release_speculative_graphs();
  if (graphs_) graphs_->invalidate();
  decode_inputs_.clear();
  graph_state_ = {};
}

at::Tensor DeepseekV4TpModelWorker::logits(const at::Tensor& hidden) {
  return model_->logits(hidden, [this](const at::Tensor& tensor) { return all_gather(tensor); });
}

}  // namespace qvac_grid
