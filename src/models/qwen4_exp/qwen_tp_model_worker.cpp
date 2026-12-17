#include "qvac_grid/observability/cuda_memory_usage.h"
#include "qvac_grid/models/qwen4_exp/qwen_tp_model_worker.h"

#include "qvac_grid/managers/scheduler_components/dp_attn.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/models/qwen4_exp/qwen_eagle_draft_worker.h"

#include <cuda_runtime_api.h>
#include <iostream>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qvac_grid {
namespace {

// The FLA chunk Qwen4Exp's gated delta net prefill checkpoints on
// (mamba_cache_chunk_size).
constexpr std::int64_t kGatedDeltaChunkSize = 64;

std::filesystem::path
require_supported_rank_local(const std::filesystem::path &model_directory) {
  const char *world_text = std::getenv("QVAC_GRID_TP_WORLD_SIZE");
  require_qwen_tensor_parallel_size(world_text ? std::strtoll(world_text, nullptr, 10) : 1);
  return model_directory;
}

std::int64_t checked_pool_size(std::size_t value) {
  if (value == 0 ||
      value > static_cast<std::size_t>(
                  std::numeric_limits<std::int64_t>::max() - 1)) {
    throw std::invalid_argument(
        "max_running_requests must fit a positive int64");
  }
  return static_cast<std::int64_t>(value);
}

} // namespace

QwenTpModelWorker::QwenTpModelWorker(
    const std::filesystem::path &model_directory, QwenKernelArtifacts artifacts,
    int device, std::int64_t max_sequence_length, std::int64_t layer_limit,
    std::size_t max_running_requests, std::int64_t max_total_tokens,
    std::int64_t max_mamba_cache_size,
    double mem_fraction_static, double mamba_full_memory_ratio,
    bool radix_cache,
    std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous, int local_ranks,
    std::uint64_t random_seed, SamplingBackend sampling_backend,
    bool enable_cuda_graph, std::int64_t prefill_capture_tokens,
    bool enable_torch_symm_mem,
    std::optional<std::size_t> requested_max_running_requests,
    LinearAttnBackendOptions linear_attention, std::int64_t chunked_prefill_size,
    QwenModelRuntimeOptions runtime_options,
    std::uint32_t speculative_num_draft_tokens, TpModelWorkerStartup startup)
    // ModelRunner reserves state slot zero for padding: one slot per running
    // request plus one.
    : runner_([&] {
        // The topology is rejected before the kernel package is opened.
        const std::filesystem::path directory =
            require_supported_rank_local(model_directory);
        const std::int64_t state_slots = checked_pool_size(max_running_requests) + 1;
        const auto config = QwenModelConfig::from_model_directory(directory);
        GDNPrefillDomain domain;
        if (cudaDeviceGetAttribute(&domain.device_major,
                cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess)
          throw std::runtime_error("could not query GDN prefill device capability");
        domain.cuda_major = CUDA_VERSION / 1000;
        domain.deterministic = deterministic_inference();
        domain.chunk_size = chunked_prefill_size;
        domain.key_dim = config.linear_key_head_dim;
        domain.value_dim = config.linear_value_head_dim;
        // Qwen4Exp's validated pool layout uses config.mamba_ssm_dtype.
        domain.state_dtype = config.mamba_ssm_dtype == "float32"
            ? GDNPrefillDomain::StateDtype::Float32
            : config.mamba_ssm_dtype == "bfloat16"
                ? GDNPrefillDomain::StateDtype::BFloat16
                : GDNPrefillDomain::StateDtype::Other;
#ifdef QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT
        domain.flashinfer_available = qwen_package_kernels(device).runtime_compile_enabled();
#endif
        const auto backends = resolve_linear_attn_backends(linear_attention,
            flashinfer_gdn_prefill_default(linear_attention, domain));
        validate_gdn_linear_attn_backends(backends, domain.deterministic);
        linear_attention.prefill = backends.prefill;
        std::clog << "GDN backends: decode=" << backends.decode
                  << " prefill=" << backends.prefill
                  << " verify=" << backends.verify << '\n';
        return make_qwen_model_runner(
            directory, std::move(artifacts),
            std::vector<int>(static_cast<std::size_t>(std::max(local_ranks, 1)), device),
            state_slots, max_sequence_length, layer_limit, max_total_tokens,
            std::move(rendezvous), max_mamba_cache_size, mem_fraction_static,
            mamba_full_memory_ratio, radix_cache,
            &qwen_package_kernels(device), random_seed, sampling_backend, linear_attention, std::move(runtime_options),
            speculative_num_draft_tokens, std::move(startup.spec_aux_config));
      }()),
      model_(&qwen_model(*runner_)), device_(device),
      requested_max_running_requests_(requested_max_running_requests),
      speculative_num_draft_tokens_(speculative_num_draft_tokens),
      prefill_capture_tokens_(prefill_capture_tokens), enable_cuda_graph_(enable_cuda_graph) {
  // GroupCoordinator(use_torch_symm_mem_all_reduce=--enable-torch-symm-mem):
  // built with the TP group, before the pre-load memory reading.
  if (enable_torch_symm_mem && runner_->group())
    runner_->group()->enable_torch_symm_mem();
  model_->set_draft_worker_sink([this](std::unique_ptr<EagleDraftWorker> worker) {
    draft_worker_ = std::move(worker);
  });
  // Scheduler startup order: weights, pools, backends, graphs; the draft
  // follows the target in each phase.
  runner_->initialize();
  if (!startup.defer_runtime_initialization) {
    alloc_memory_pool();
    init_attention_backends();
    init_cuda_graphs();
  }
}

void QwenTpModelWorker::alloc_memory_pool() {
  runner_->alloc_memory_pool();
  // The logits gatherer, sized from the server arguments (the root-inclusive
  // draft width, top-k 1; DFLASH verifies the same block).
  const bool speculative = model_->speculative_enabled() ||
      runner_->spec_aux_config().dflash_use_aux_hidden_state;
  const auto draft_steps = static_cast<std::int64_t>(
      speculative_num_draft_tokens_ > 0 ? speculative_num_draft_tokens_ - 1 : 0);
  model_->set_logits_gatherer(make_logits_gatherer(
      runner_->group(), qwen_package_kernels(device_),
      static_cast<std::int64_t>(requested_max_running_requests_.value_or(0)),
      speculative ? draft_steps + 1 : 0, speculative ? 1 : 0));
  refresh_worker_info();
}

void QwenTpModelWorker::init_attention_backends() {
  runner_->init_attention_backends();
  // Ordinary decode graphs are not used under DFLASH: its rounds verify a
  // block (TARGET_VERIFY), captured by the shared worker's graph init.
  model_->configure_cuda_graphs(prefill_capture_tokens_,
      enable_cuda_graph_ && !runner_->spec_aux_config().dflash_use_aux_hidden_state);
}

void QwenTpModelWorker::init_cuda_graphs(const CudaGraphInit* init) {
  if (init && init->decode && !init->decode->batch_sizes.empty()) {
    // The target keeps its prefill graphs; its decode runner captures the
    // external draft's TARGET_VERIFY buckets, staged by Qwen's own verify
    // adapter.
    CudaGraphInit graphs;
    graphs.prefill = init->prefill;
    graphs.decode = model_->uniform_verify_graph_init(init->decode->batch_sizes,
                                                      init->decode->token_width);
    runner_->init_cuda_graphs(std::move(graphs));
  } else if (init) {
    runner_->init_cuda_graphs(*init);
  } else {
    runner_->init_cuda_graphs();
  }
  model_->init_draft_cuda_graphs();
  runner_->memory_usage.startup_available_gpu_memory_gb =
      available_gpu_memory_gb(runner_->device().index(), false);
  refresh_worker_info();
}

void QwenTpModelWorker::refresh_worker_info() {
  info_.memory_usage = runner_->memory_usage;
  info_.prefill_cuda_graph_bs = runner_->captured_prefill_buckets();
  info_.vocab_size = model_->config().vocab_size;
  info_.eos_token_ids = model_->config().eos_token_ids;
  info_.kv_page_size = runner_->kv_page_size();
  info_.kv_page_count = runner_->kv_page_count();
  info_.recurrent_state_capacity = runner_->mamba_state_capacity();
  info_.recurrent_chunk_size = kGatedDeltaChunkSize;
  info_.max_running_requests = model_->max_running_requests();
  info_.mem_fraction_static = model_->mem_fraction_static();
  // The FA3 attention this runtime implements (the SM90 default).
  info_.attention_backend = "fa3";
  info_.enable_mamba_extra_buffer = model_->mamba_strategy() != MambaCacheStrategy::NoBuffer;
  info_.supports_mixed_forward = true;
  // The Qwen4Exp forward returns no prompt logprobs (only raw all-token
  // logits with return_logprob).
  info_.supports_input_logprobs = false;
  if (model_->speculative_enabled()) {
    // A chain of qwen_speculative_num_draft_tokens() draft steps (topk 1),
    // verified with the root by the 4-wide TARGET_VERIFY graph.
    const auto drafts = static_cast<std::int64_t>(speculative_num_draft_tokens_ > 0 ? speculative_num_draft_tokens_ - 1 : 0);
    info_.speculative.kind = Info::Speculative::Kind::kStep;
    info_.speculative.num_steps = drafts;
    info_.speculative.eagle_topk = 1;
    info_.speculative.num_draft_tokens = drafts + 1;
    info_.speculative.alloc_len_per_decode = drafts + 1;
    // Image requests: the MTP draft extends over the target's merged prefill
    // embeddings, and every decode, verify and draft row carries the
    // request's M-RoPE delta.
    if (model_->has_vision_tower())
      info_.image_speculative_mode = ImageSpeculativeMode::PrefillOnly;
  }
}

MLPSyncBatchInfo::Exchange QwenTpModelWorker::dp_attention_device_exchange() {
  return make_mlp_sync_device_exchange(runner_->group());
}

HiCacheDevicePools QwenTpModelWorker::get_hicache_device_pools() const {
  if (runner_->kv_pools().size() != 1 || runner_->state_pools().size() != 1)
    throw std::logic_error("HiCache requires this worker's single-rank device pools");
  const QwenModelConfig &config = model_->config();
  const auto &kv = runner_->kv_pools().front();
  const auto &state = runner_->state_pools().front();
  // Physical pool order is model layer order; the IDs are global layer IDs (one
  // pipeline stage).
  std::vector<int> full, linear, side;
  for (std::int64_t layer = 0; layer < config.num_hidden_layers; ++layer) {
    const auto id = static_cast<int>(layer);
    if (static_cast<std::size_t>(layer) < config.layer_types.size() &&
        config.layer_types[layer] == "full_attention")
      full.push_back(id);
    else
      linear.push_back(id);
    // Short-convolution layer IDs: a PLE short convolution waits on its own
    // layer.
    if (config.layer_has_ple(layer)) side.push_back(id);
  }
  if (full.size() != kv->layer_count() || linear.size() != state->gdn_layer_count() ||
      side.size() != state->ple_layer_count())
    throw std::logic_error("HiCache requires every Qwen4Exp layer's KV and state storage");
  HiCacheMHADevicePool root{kv, std::move(full), {}};
  if (model_->speculative_enabled()) {
    // NEXTN MTP drafts pack into the target stack.
    const auto &drafts = model_->draft_runner().kv_pools();
    if (drafts.size() != 1)
      throw std::logic_error("HiCache requires the draft's single-rank KV pool");
    root.packed_drafts = drafts;
  }
  HiCacheDevicePools pools;
  pools.full = std::move(root);
  pools.state = HiCacheMambaDevicePool{state, std::move(linear), std::move(side)};
  pools.kernels = qwen_package_kernels_owner(runner_->device().index());
  return pools;
}

} // namespace qvac_grid
