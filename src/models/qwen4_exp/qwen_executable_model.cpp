#include "qvac_grid/speculative/eagle_worker.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/utils/trace.h"
#include "qvac_grid/managers/overlap_utils.h"
#include "qvac_grid/models/qwen3_vl/qwen3_vl_memory.h"
#include "qvac_grid/models/qwen3_vl/qwen3_vl_vision.h"
#include "qvac_grid/speculative/eagle_utils.h"
#include "qvac_grid/observability/cuda_memory_usage.h"
#include "qvac_grid/models/qwen4_exp/qwen_executable_model.h"
#include "qvac_grid/models/qwen4_exp/qwen_positions.h"

#include <ATen/Functions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <unordered_set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/model_executor/cuda_graph_runner.h"
#include "qvac_grid/layers/attention/gated_delta_net.h"
#include "qvac_grid/layers/attention/gdn_attn_backend.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/mem_cache/kv_cache_configurator.h"
#include "qvac_grid/model_loader/model_config.h"
#include "qvac_grid/mem_cache/allocation_sizing.h"
#include "qvac_grid/models/qwen4_exp/qwen_qsa_attn_backend.h"
#include "qvac_grid/model_loader/model_registry.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/models/qwen4_exp/qwen_mtp_model.h"
#include "qvac_grid/models/qwen4_exp/qwen_eagle_draft_worker.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/models/qwen4_exp/qwen_speculative_commit.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/speculative/speculative_aot_ops.h"
#include "qvac_grid/model_executor/speculative_decoding.h"
#include "qvac_grid/model_executor/memory_defaults.h"

namespace qvac_grid {
namespace {

constexpr std::int64_t kKvPageSize = 64;

std::int64_t sequence_capacity(std::int64_t context, std::int64_t layer_limit, std::int64_t width) {
  const auto drafts = width > 1 && layer_limit == 0 ? width : 0;
  return req_to_token_capacity(context, kKvPageSize, drafts, drafts);
}

// The attention backend owns the eager metadata; unlike captured buckets it
// retains no graph references. All three speculative phases use the same
// backend as capture.
ForwardBatch speculative_forward_batch(ForwardMode mode,
    const at::Tensor& positions, const at::Tensor& slots,
    std::span<const int> devices) {
  ForwardBatch batch;
  batch.forward_mode = mode;
  batch.batch_size = slots.size(0);
  auto input = std::make_shared<QsaMetadataInput>();
  // EagleDraftInput (draft decode, top-k 1; draft extend) or
  // EagleVerifyInput (TARGET_VERIFY): rows per request.
  input->draft = mode != ForwardMode::TARGET_VERIFY;
  input->width = is_decode(mode) || batch.batch_size == 0
      ? 1 : positions.size(-1) / batch.batch_size;
  for (int device : devices) {
    input->positions.push_back(positions);
    input->request_indices.push_back(slots);
    input->devices.push_back(device);
  }
  batch.spec_info = std::move(input);
  return batch;
}

void synchronize_loaded_weights(int device) {
  const c10::cuda::CUDAGuard device_guard(device);
  const cudaError_t result = cudaDeviceSynchronize();
  if (result != cudaSuccess) {
    throw std::runtime_error(
        std::string("model weight synchronization failed: ") +
        cudaGetErrorString(result));
  }
}

QwenModelConfig
load_validated_config(const std::filesystem::path &model_directory,
                      const QwenKernelArtifacts &artifacts) {
  QwenModelConfig result =
      QwenModelConfig::from_model_directory(model_directory);
  const char *registry_path = std::getenv("QVAC_GRID_MODEL_REGISTRY");
  const char *manifest_path = std::getenv("QVAC_GRID_KERNEL_MANIFEST");
  if (registry_path == nullptr && manifest_path == nullptr)
    return result;
  if (registry_path == nullptr || *registry_path == '\0' ||
      manifest_path == nullptr || *manifest_path == '\0') {
    throw std::runtime_error(
        "QVAC_GRID_MODEL_REGISTRY and QVAC_GRID_KERNEL_MANIFEST must be set together");
  }

  const ModelConfig generic =
      ModelConfig::from_model_directory(model_directory);
  const ModelRegistry registry = ModelRegistry::from_file(registry_path);
  const KernelManifest manifest = KernelManifest::from_file(manifest_path);
  const ModelRegistryEntry &entry = registry.resolve(generic.architectures);
  registry.require_startable(entry, manifest);
  if (generic.model_type != result.model_type) {
    throw std::runtime_error("Generic and Qwen model configurations disagree");
  }
  const std::filesystem::path artifact_directory =
      std::filesystem::path(manifest_path).parent_path();
  manifest.verify_all(artifact_directory);
  auto verify_selected_artifact = [&](const std::string &artifact) {
    if (artifact.empty())
      return;
    if (artifact == "runtime:trtllm_comm") {
      (void)manifest.flashinfer_module("trtllm_comm");
      return;
    }
    const std::filesystem::path path(artifact);
    const auto &record = manifest.resolve(path.filename().string());
    std::error_code error;
    const auto selected = std::filesystem::weakly_canonical(path, error);
    const auto verified = std::filesystem::weakly_canonical(
        KernelManifest::kernel_path(artifact_directory, record));
    if (error || selected != verified) {
      throw std::runtime_error(
          "Runtime AOT artifact is outside the verified manifest directory: " +
          path.string());
    }
  };
  for (const std::string *artifact :
       {&artifacts.common_ops, &artifacts.qsa_indexer_module,
        &artifacts.flash_attention_ops,
        &artifacts.trtllm_communication_module}) {
    verify_selected_artifact(*artifact);
  }
  if (const char *hyperconnection = std::getenv("QVAC_GRID_HYPERCONNECTION_OPS")) {
    verify_selected_artifact(hyperconnection);
  }
  return result;
}

struct QwenVerifyInput final : AttentionSpecInput {
  at::Tensor tokens, positions, slots, ple, recurrent;
  ForwardBatch* attention = nullptr;
  // Attention-DP rows of an MLP-synchronized verify (null otherwise).
  const QwenDpRows* dp = nullptr;
};

// [4, T] text layer positions of the runner's one-dimensional positions.
at::Tensor text_positions(const at::Tensor &positions) {
  if (!positions.defined() || positions.dim() != 1) {
    throw std::invalid_argument(
        "ModelRunner requires one-dimensional positions");
  }
  return qwen_text_positions(positions);
}

at::Tensor state_index(std::int64_t slot, const at::Device &device) {
  return at::tensor({slot}, at::TensorOptions().device(device).dtype(at::kInt));
}

std::string split_state_key(std::size_t request, std::size_t rank) {
  return "qwen.request." + std::to_string(request) + ".rank." +
         std::to_string(rank);
}

} // namespace

ModelMemoryLayout QwenExecutableModel::memory_layout(
    const QwenModelConfig &config, std::int64_t tp_size,
    std::int64_t layer_limit, std::int64_t verify_width) {
  if (tp_size <= 0)
    throw std::invalid_argument("Qwen4Exp memory layout requires a positive TP size");
  ModelMemoryLayout layout;
  layout.kv_page_size = kKvPageSize;
  // QSA stores each token's local KV heads as one flat row (an MHA pool
  // [size, head_num, head_dim] with the attention partition's heads).
  const std::int64_t local_kv_heads =
      std::max<std::int64_t>(1, config.num_key_value_heads / tp_size);
  layout.kv_head_dim = local_kv_heads * config.head_dim;
  layout.kv_dtype = at::kBFloat16;
  layout.defer_kv_storage = true;
  layout.external_kv_device_mapping = true;
  const std::int64_t runtime_layers =
      layer_limit == 0 ? config.num_hidden_layers : layer_limit;
  for (std::int64_t layer = 0; layer < runtime_layers; ++layer) {
    if (!config.layer_uses_qsa(layer)) {
      ++layout.gated_delta_layers;
    } else {
      layout.attention_layers.push_back(AttentionKvLayerDescriptor{
          local_kv_heads,
          config.head_dim,
          config.head_dim,
          at::kBFloat16,
          config.indexer_kv_heads,
          config.indexer_head_dim,
          config.indexer_compress_ratio});
    }
    if (config.layer_has_ple(layer))
      ++layout.extra_state_layers;
  }
  const std::int64_t local_key_heads = config.linear_num_key_heads / tp_size;
  const std::int64_t local_value_heads = config.linear_num_value_heads / tp_size;
  layout.gated_delta_conv_width =
      2 * local_key_heads * config.linear_key_head_dim +
      local_value_heads * config.linear_value_head_dim;
  layout.gated_delta_conv_length = config.linear_conv_kernel_dim - 1;
  layout.gated_delta_value_heads = local_value_heads;
  layout.gated_delta_value_dim = config.linear_value_head_dim;
  layout.gated_delta_key_dim = config.linear_key_head_dim;
  layout.gated_delta_state_dtype = at::kFloat;
  // The PLE n-gram history: hc_count x hidden per layer, (k - 1) x 3 steps.
  layout.extra_state_width = config.hc_count * config.hidden_size;
  layout.extra_state_length = (config.ple_conv_kernel_size - 1) * 3;
  layout.recurrent_layers.assign(
      static_cast<std::size_t>(layout.gated_delta_layers),
      RecurrentStateLayerDescriptor{
          layout.gated_delta_conv_width,
          layout.gated_delta_conv_length,
          at::kBFloat16,
          layout.gated_delta_value_heads,
          layout.gated_delta_value_dim,
          layout.gated_delta_key_dim,
          at::kFloat});
  layout.recurrent_layers.insert(
      layout.recurrent_layers.end(),
      static_cast<std::size_t>(layout.extra_state_layers),
      RecurrentStateLayerDescriptor{layout.extra_state_width,
                                    layout.extra_state_length,
                                    at::kBFloat16});
  // MTP verifies the bonus token plus num_draft_tokens drafts.
  layout.speculative_verify_steps =
      verify_width > 1 && layer_limit == 0
          ? verify_width
          : 0;
  return layout;
}

std::unique_ptr<ModelRunner> make_qwen_model_runner(
    const std::filesystem::path &model_directory, QwenKernelArtifacts artifacts,
    std::vector<int> devices, std::int64_t state_slots,
    std::int64_t max_sequence_length, std::int64_t layer_limit,
    std::int64_t max_total_tokens,
    std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous,
    std::int64_t recurrent_slots, double mem_fraction_static,
    double mamba_full_memory_ratio, bool radix_cache,
    const PackageKernels *sampling_kernels,
    std::uint64_t random_seed, SamplingBackend sampling_backend,
    LinearAttnBackendOptions linear_attention, QwenModelRuntimeOptions runtime_options,
    std::uint32_t speculative_num_draft_tokens, SpecAuxHiddenStateConfig spec_aux_config) {
  const QwenModelConfig config =
      load_validated_config(model_directory, artifacts);
  ModelRunnerConfig runner_config;
  runner_config.spec_aux_config = std::move(spec_aux_config);
  runner_config.devices = std::move(devices);
  runner_config.state_slots = state_slots;
  runner_config.max_sequence_length = sequence_capacity(max_sequence_length, layer_limit, std::max<std::int64_t>(1, speculative_num_draft_tokens));
  runner_config.max_total_tokens = max_total_tokens;
  runner_config.recurrent_slots = recurrent_slots;
  runner_config.communication_module = artifacts.trtllm_communication_module;
  runner_config.communication_hidden_size = config.hidden_size;
  runner_config.rendezvous = std::move(rendezvous);
  runner_config.sampling_kernels = sampling_kernels;
  runner_config.random_seed = random_seed;
  runner_config.sampling_backend = sampling_backend;
  // The runner derives the attention-TP group and synchronizes MLP batches
  // under attention DP.
  runner_config.dp_attention = runtime_options.dp_attention;
  ModelFactory factory;
  // Qwen4Exp loads weights before it profiles and allocates the shared pools.
  factory.make_model = [&](ModelRunner &runner) -> std::unique_ptr<ExecutableModel> {
    return std::make_unique<QwenExecutableModel>(
        runner, model_directory, TorchCheckpoint(model_directory), config,
        std::move(artifacts),
        max_sequence_length, layer_limit, max_total_tokens,
        static_cast<std::size_t>(state_slots - 1), recurrent_slots,
        mem_fraction_static, mamba_full_memory_ratio, radix_cache, linear_attention, std::move(runtime_options),
        speculative_num_draft_tokens);
  };
  return std::make_unique<ModelRunner>(std::move(runner_config), factory);
}

QwenExecutableModel &qwen_model(ModelRunner &runner) {
  auto *model = dynamic_cast<QwenExecutableModel *>(&runner.model());
  if (model == nullptr)
    throw std::logic_error("the runner does not run Qwen4Exp");
  return *model;
}

QwenExecutableModel::QwenExecutableModel(
    ModelRunner &runner, std::filesystem::path model_directory,
    TorchCheckpoint checkpoint,
    const QwenModelConfig &config, QwenKernelArtifacts artifacts,
    std::int64_t max_sequence_length, std::int64_t layer_limit,
    std::int64_t max_total_tokens, std::size_t max_running_requests,
    std::int64_t max_mamba_cache_size, double mem_fraction_static,
    double mamba_full_memory_ratio, bool radix_cache,
    LinearAttnBackendOptions linear_attention, QwenModelRuntimeOptions runtime_options,
    std::uint32_t speculative_num_draft_tokens)
    : runner_(runner), runtime_options_(std::move(runtime_options)), model_directory_(std::move(model_directory)),
      config_(config), checkpoint_(std::move(checkpoint)),
      artifacts_(std::move(artifacts)), linear_attention_(std::move(linear_attention)),
      max_sequence_length_(max_sequence_length), layer_limit_(layer_limit),
      requested_max_total_tokens_(max_total_tokens),
      requested_max_running_requests_(max_running_requests),
      requested_max_mamba_cache_size_(max_mamba_cache_size),
      mem_fraction_static_(mem_fraction_static),
      mamba_full_memory_ratio_(mamba_full_memory_ratio),
      radix_cache_(radix_cache),
      configured_verify_width_(std::max<std::int64_t>(1, speculative_num_draft_tokens)) {}

void QwenExecutableModel::load_weights() {
  if (model_)
    throw std::logic_error("Qwen4Exp weights are already loaded");
  const std::shared_ptr<NcclGroup> &group = runner_.group();
  pre_load_available_ =
      KVCacheConfigurator::minimum_available_bytes(runner_.devices(), group);
  const double weight_before = available_gpu_memory_gb(runner_.device().index());
  // Under attention DP, QSA/GDN partition their heads over attention TP and the
  // token embedding its vocabulary; the LM head joins them with
  // --enable-dp-lm-head. PLE and MoE stay on TP.
  QwenAttentionGroups attention_groups;
  if (runtime_options_.dp_attention) {
    const auto& attention = runner_.attention_tp_group();
    if (!attention || attention == group || runner_.devices().size() != 1)
      throw std::logic_error("Qwen4Exp attention DP requires the runner's attention-TP group");
    attention_groups = {attention, attention,
                        runtime_options_.enable_dp_lm_head ? attention : nullptr};
    dp_ = QwenDpAttention{*runtime_options_.dp_attention, group, attention,
                          &qwen_package_kernels(runner_.device().index())};
  } else if (runtime_options_.enable_dp_lm_head) {
    throw std::invalid_argument("--enable-dp-lm-head requires attention DP");
  }
  // A checkpoint declaring a vision_config gets its vision tower first: BF16,
  // partitioned over TP, its weight memory part of the profiled footprint.
  // Image serving runs one device per process on TP; under attention DP the
  // checkpoint serves text only and the tower stays unloaded, as with
  // --language-model-only.
  if (const auto vision = runtime_options_.language_model_only
                              ? std::nullopt
                              : Qwen3VLVisionConfig::from_model_directory(model_directory_);
      vision && !runtime_options_.dp_attention && runner_.devices().size() == 1 &&
      (!group || group->process_rank_mode() || group->world_size() == 1)) {
    const std::int64_t tp_size = group ? group->world_size() : 1;
    const std::int64_t tp_rank = group && group->process_rank_mode() ? group->rank() : 0;
    PackageKernels &kernels = qwen_package_kernels(runner_.device().index());
    visual_ = std::make_unique<Qwen3VLMoeVisionModel>(
        *vision, runner_.device(), LinearParallelGroup{tp_rank, tp_size}, &kernels);
    visual_->load_weights(checkpoint_);
    KernelSelection selection;
    selection.architecture = std::string(architecture());
    selection.sm_target = kernels.manifest().target();
    selection.tensor_parallel_size = tp_size;
    visual_->prepare_attention(*kernels.package(), std::move(selection),
                               runtime_options_.mm_attention_backend);
  }
  model_ = std::make_unique<QwenTextModelDecode>(
      checkpoint_, config_, artifacts_, runner_.devices(), runner_.state_slots(),
      max_sequence_length_, layer_limit_,
      std::vector<std::shared_ptr<PagedAttentionKvPool>>{},
      std::vector<std::shared_ptr<MambaStatePool>>{}, group,
      /*defer_memory_pools=*/true, linear_attention_,
      sequence_capacity(max_sequence_length_, layer_limit_, configured_verify_width_),
      runtime_options_.max_prefill_tokens, configured_verify_width_,
      std::move(attention_groups));
  runner_.memory_usage.weight_memory_usage_gb = weight_before -
      available_gpu_memory_gb(runner_.device().index());

  // KV and recurrent-state geometry follow the attention partition.
  ModelMemoryLayout layout = memory_layout(
      config_, dp_ ? dp_->attn_tp->world_size()
                   : group ? group->world_size()
                           : static_cast<std::int64_t>(runner_.devices().size()),
      layer_limit_, configured_verify_width_);
  // Qwen4Exp verifies a linear chain (--speculative-eagle-topk 1, or a DFLASH
  // block) and has no ReplaySSM spec ring.
  layout.speculative_verify_tuples =
      layout.speculative_verify_steps > 0 &&
      gdn_verify_tuples_enabled(resolve_linear_attn_backends(linear_attention_),
                                layout.speculative_verify_topk,
                                layout.replayssm_spec_cache_len > 0);
  const std::int64_t configured_draft_tokens = configured_verify_width_ - 1;
  std::unique_ptr<QwenMtpModel> pending_draft;
  if (configured_draft_tokens > 0 && layer_limit_ == 0 && !external_draft()) {
    speculative_ops_ =
        std::make_unique<SpeculativeAotOps>(runner_.package_kernels());
    pending_draft = make_qwen_speculative_draft_model(
        checkpoint_, config_, artifacts_, runner_.devices(),
        runner_.state_slots(), sequence_capacity(max_sequence_length_, layer_limit_, configured_verify_width_),
        runner_.group(), *model_, runtime_options_.max_prefill_tokens,
        configured_verify_width_, dp_ ? &*dp_ : nullptr);
    draft_ = pending_draft.get();
    auto worker = std::make_unique<QwenEagleDraftWorker>(*this, std::move(pending_draft),
                                                       configured_draft_tokens);
    draft_worker_ = worker.get();
    if (!draft_worker_sink_)
      throw std::logic_error("Qwen4Exp NEXTN requires a target/draft worker wrapper");
    auto sink = std::exchange(draft_worker_sink_, {});
    sink(std::move(worker));
    if (layout.attention_layers.empty())
      throw std::logic_error("Qwen MTP requires a target attention layer");
    layout.draft_attention_layers = {layout.attention_layers.front()};
  }
  layout_ = std::move(layout);
}

void QwenExecutableModel::alloc_memory_pool() {
  const std::shared_ptr<NcclGroup> &group = runner_.group();
  const ModelMemoryLayout& layout = layout_;
  const std::int64_t pre_load_available = pre_load_available_;
  const std::int64_t draft_tokens =
      draft_ ? configured_verify_width_ - 1 : 0;
  if (external_draft() && (!external_draft_layout_ || configured_verify_width_ <= 1 || layer_limit_ != 0))
    throw std::logic_error("Qwen4Exp DFLASH pools require the draft layout and a verify block");
  const std::int64_t post_load_available =
      KVCacheConfigurator::minimum_available_bytes(runner_.devices(), group);
  KvCacheConfiguratorOptions sizing;
  sizing.layout = layout;
  // The per-token KV cell size includes the external draft's KV per target row.
  if (external_draft()) sizing.layout.draft_attention_layers = external_draft_layout_->attention_layers;
  sizing.context_length = max_sequence_length_;
  sizing.page_size = layout.kv_page_size;
  const std::optional<VisionTowerShape> vision =
      runtime_options_.language_model_only ? std::nullopt
                                           : checkpoint_vision_tower_shape(model_directory_);
  if (mem_fraction_static_ == 0.0) {
    const double gpu_mem = device_memory_capacity_mib(runner_.devices().front());
    const GpuMemoryTier tier = gpu_memory_tier(
        gpu_mem, group ? group->world_size()
                       : static_cast<std::int64_t>(runner_.devices().size()));
    MemFractionInputs fraction;
    fraction.gpu_mem_mib = gpu_mem;
    fraction.activation_tokens = std::max<std::int64_t>(
        tier.chunked_prefill_size, 2048);
    fraction.tp_size = group ? group->world_size()
                             : static_cast<std::int64_t>(runner_.devices().size());
    // Standalone QwenGeneration defaults to eager execution.  Production
    // serving resolves this value in the adapter from its graph flags.
    fraction.vision = vision;
    mem_fraction_static_ = default_mem_fraction_static(fraction);
  }
  sizing.mem_fraction_static = mem_fraction_static_;
  sizing.multimodal = vision.has_value();
  // A resident tower is already in the post-load measurement; an unloaded one
  // (attention DP) is still charged, so both launches size the same pool.
  if (sizing.multimodal && !visual_)
    sizing.omitted_resident_bytes =
        checkpoint_vision_tower_bytes(
            model_directory_, group ? group->world_size()
                                    : static_cast<std::int64_t>(runner_.devices().size()));
  // The MTP draft shares the target's embedding and LM head
  // (set_embed_and_head) and never allocates its own: nothing to charge.
  sizing.max_total_tokens = requested_max_total_tokens_;
  sizing.max_running_requests = requested_max_running_requests_;
  sizing.max_mamba_cache_size = requested_max_mamba_cache_size_;
  // Explicit request and mamba-cache limits are server-wide and split per
  // attention-DP worker.
  if (dp_) sizing.attn_dp_size = dp_->config.topology.attn_dp_size();
  sizing.mamba_full_memory_ratio = mamba_full_memory_ratio_;
  sizing.radix_cache = radix_cache_;
  sizing.overlap_schedule = runtime_options_.overlap_schedule;
  sizing.mamba_strategy = runtime_options_.mamba_strategy;
  sizing.eagle_draft_layers = draft_tokens > 0 && layer_limit_ == 0 ? 1 : 0;
  // speculative_num_draft_tokens is root-inclusive (the verify width). The
  // intermediate recurrent scratch allocated below holds the full verify width.
  sizing.speculative_num_draft_tokens =
      draft_tokens > 0 || external_draft() ? configured_verify_width_ : 0;
  // Under attention DP the verify rows round up to attention-TP multiples
  // (qwen_speculative_verify_rows below).
  if (dp_) sizing.speculative_verify_row_alignment = dp_->config.topology.attn_tp_size();
  const KvCacheConfiguration resolved =
      KVCacheConfigurator(std::move(sizing)).configure(
          {pre_load_available, post_load_available});
  max_running_requests_ = resolved.max_running_requests;
  runner_.configure_request_capacity(
      static_cast<std::int64_t>(max_running_requests_) + 1);
  // Under attention DP the speculative graph capacity rounds up to
  // attention-TP multiples (an odd shard limit at attention TP 2 replays a
  // bucket one request larger); the verify rows cover that capacity.
  ModelMemoryLayout pool_layout = layout;
  if (dp_ && pool_layout.speculative_verify_steps > 0)
    pool_layout.speculative_verify_rows = qwen_speculative_verify_rows(
        static_cast<std::int64_t>(max_running_requests_),
        dp_->config.topology.attn_tp_size());
  runner_.init_memory_pool(pool_layout, resolved.max_total_tokens,
                           resolved.max_mamba_cache_size);
  model_->bind_memory_pools(runner_.kv_pools(), runner_.state_pools());
  runner_.memory_usage.kv_cache_memory_usage_gb =
      static_cast<double>(runner_.kv_pools().front()->memory_usage_bytes()) / (1ULL << 30);
  if (draft_) {
    auto draft_layout = layout;
    draft_layout.attention_layers = layout.draft_attention_layers;
    draft_layout.draft_attention_layers.clear();
    draft_layout.gated_delta_layers = 0;
    draft_layout.extra_state_layers = 0;
    draft_layout.recurrent_layers.clear();
    draft_layout.speculative_verify_steps = 0;
    draft_layout.speculative_verify_tuples = false;
    draft_layout.defer_kv_storage = true;
    draft_runner().configure_request_capacity(runner_.state_slots());
    draft_runner().bind_request_pool(runner_.request_pool());
    draft_runner().init_memory_pool(draft_layout, resolved.max_total_tokens,
                                    resolved.max_mamba_cache_size);
    draft_runner().bind_draft_paged_pools();
    // The draft's alloc_memory_pool follows the target's.
    draft_runner().alloc_memory_pool();
  }

  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  std::cerr << "Qwen4Exp runtime: memory profile: pre-load avail "
            << static_cast<double>(pre_load_available) / kGiB
            << " GiB, avail " << static_cast<double>(post_load_available) / kGiB
            << " GiB, KV budget "
            << static_cast<double>(resolved.available_pool_bytes) / kGiB
            << " GiB, cell " << resolved.kv_cell_bytes
            << " bytes, state slot " << resolved.recurrent_slot_bytes
            << " bytes\n"
            << "Qwen4Exp runtime: max_total_num_tokens="
            << resolved.max_total_tokens << ", max_mamba_cache_size="
            << resolved.max_mamba_cache_size << ", max_running_requests="
            << resolved.max_running_requests << '\n';

  draft_external_.assign(static_cast<std::size_t>(runner_.state_slots()), false);
  // The verify commit rolls the PLE n-gram context with the recurrent state.
  if (external_draft())
    model_->reserve_ple_verify_context(runner_.state_pools().front()->speculative_rows(),
                                       configured_verify_width_);
  if (draft_)
    (void)qwen_package_kernels(runner_.device().index()).tvm_function(
        "speculative_sampling_" + std::to_string(std::gcd(std::int64_t{4}, config_.vocab_size)) + "_True", "sample");
  decode_host_input_.assign(static_cast<std::size_t>(runner_.state_slots()), -1);
  mrope_deltas_.assign(static_cast<std::size_t>(runner_.state_slots()), 0);
  mrope_device_deltas_.assign(static_cast<std::size_t>(runner_.state_slots()), 0);
  mrope_delta_slots_ = 0;
  if (visual_)
    mrope_delta_table_ = at::zeros(
        {runner_.state_slots()}, at::TensorOptions().device(runner_.device()).dtype(at::kLong));

  graphs_ = std::make_unique<QwenDecodeCudaGraphRunner>(
      *this, runner_.device(),
      make_qwen_decode_graph_config(max_running_requests_,
          runtime_options_.decode_graph_batch_sizes,
          speculative_verify_width(),
          // get_cuda_graph_batch_size_alignment: attention-TP multiples.
          dp_ ? dp_->config.topology.attn_tp_size() : 1));
  for (int device : runner_.devices()) {
    synchronize_loaded_weights(device);
  }
}

std::unique_ptr<AttentionBackend> QwenExecutableModel::make_attention_backend() {
  auto backend = model_->release_attention_backend();
  if (external_draft()) {
    // The shared worker's uniform verify metadata and commit run on the
    // hybrid backend's linear part over this runner's recurrent pool, as for
    // Qwen3.5 (the Qwen layers keep their own GDN execution).
    auto &hybrid = dynamic_cast<HybridLinearAttnBackend &>(*backend);
    for (std::int64_t layer = 0; layer < config_.num_hidden_layers; ++layer) {
      if (config_.layer_uses_qsa(layer)) continue;
      auto &linear = dynamic_cast<GDNAttnBackend &>(hybrid.backend_for_layer(layer));
      linear.bind_request_state_resolver([this](const at::Tensor &requests) {
        return runner_.recurrent_state_indices(requests.to(at::kInt));
      }, static_cast<std::int64_t>(max_running_requests_));
      linear.bind_state_pool(qwen_package_kernels(runner_.device().index()),
                             *runner_.state_pools().front());
      break;
    }
  }
  // The draft's backends are its MTP model's own; its phase follows.
  if (draft_worker_) draft_runner().init_attention_backends();
  return backend;
}

void QwenExecutableModel::configure_cuda_graphs(std::int64_t prefill_capture_tokens,
                                                bool decode) {
  if (runner_.stage() != ModelRunner::Stage::kAttentionBackends)
    throw std::logic_error("Qwen4Exp graph flags are set before init_cuda_graphs");
  prefill_capture_tokens_ = prefill_capture_tokens;
  decode_cuda_graphs_ = decode;
}

CudaGraphInit QwenExecutableModel::cuda_graph_init() {
  CudaGraphInit init;
  if (prefill_capture_tokens_ > 0) {
    const auto buckets = generate_prefill_cuda_graph_batch_sizes(prefill_capture_tokens_);
    const auto live = std::min(prefill_capture_tokens_, max_sequence_length_ - 1);
    // Target and draft prefill graphs are captured into one global graph memory
    // pool, so the draft reuses the target's capture storage.
    prefill_graph_pool_ = at::cuda::graph_pool_handle();
    init.prefill = model_->prefill_graph_init(buckets, live, prefill_graph_pool_);
    if (draft_) {
      auto *draft = dynamic_cast<QwenMtpModel *>(draft_);
      if (!draft) throw std::logic_error("Qwen4Exp prefill capture requires its MTP adapter");
      draft->configure_prefill_graphs(buckets, live, prefill_graph_pool_);
    }
  }
  if (decode_cuda_graphs_) {
    if (!graphs_) throw std::logic_error("decode CUDA graph runner is not available");
    auto decode = graphs_->decode_graph_init();
    // The device PLE history is allocated lazily when the first request
    // uploads its host history. Startup capture has no request yet, so
    // initialize the permanently reserved padding row explicitly.
    decode.capture_scope = [this](const std::function<void()>& capture) {
      model_->upload_ple_history(0);
      capture();
    };
    init.decode = std::move(decode);
  }
  return init;
}

void QwenExecutableModel::after_cuda_graphs() {
  for (int device : runner_.devices()) synchronize_loaded_weights(device);
}

void QwenExecutableModel::init_draft_cuda_graphs() {
  if (!draft_worker_) return;
  const double before = available_gpu_memory_gb(runner_.device().index());
  draft_runner().init_cuda_graphs();
  if (prefill_capture_tokens_ > 0)
    runner_.memory_usage.draft_graph_memory_usage["draft_prefill"] =
        before - available_gpu_memory_gb(runner_.device().index());
  if (decode_cuda_graphs_) {
    graphs_->capture_speculative_steps();
    speculative_cuda_graphs_ = true;
  }
  for (int device : runner_.devices()) synchronize_loaded_weights(device);
}

QwenExecutableModel::~QwenExecutableModel() = default;
void QwenExecutableModel::set_draft_worker_sink(
    std::function<void(std::unique_ptr<EagleDraftWorker>)> sink) {
  if (model_ || draft_worker_sink_ || !sink)
    throw std::logic_error("Qwen4Exp draft worker destination must be installed before loading, once");
  draft_worker_sink_ = std::move(sink);
}
ModelRunner& QwenExecutableModel::draft_runner() const {
  if (!draft_worker_) throw std::logic_error("Qwen4Exp has no draft runner");
  return draft_worker_->runner();
}

ModelRunnerOutput
QwenExecutableModel::forward(ForwardBatch &batch,
                             std::int64_t split_forward_count) {
  if (auto input = std::dynamic_pointer_cast<QwenVerifyInput>(batch.spec_info)) {
    if (batch.forward_mode != ForwardMode::TARGET_VERIFY || !input->attention)
      throw std::invalid_argument("Qwen verify requires typed target metadata");
    auto verified = model_->target_verify_output_prepared(input->tokens, input->positions,
        input->slots, input->ple, input->recurrent, *input->attention, input->dp);
    ModelRunnerOutput output;
    output.logits_output.next_token_logits = std::move(verified.logits);
    output.logits_output.hidden_states = std::move(verified.hidden_states);
    output.state_updated = true;
    return output;
  }
  if (is_target_verify(batch.forward_mode) && batch.spec_info &&
      batch.spec_info->uniform_verify_tokens() > 0)
    return forward_uniform_verify(batch);
  // ModelRunner::forward_raw prepared an MLP-synchronized batch.
  if (dp_ && batch.global_num_tokens_cpu) return forward_dp(batch);
  sync_mrope_deltas(batch);
  struct PrefillSelection {
    QwenTextModelDecode& model;
    ~PrefillSelection() { model.set_prefill_graph_tokens(0); }
  } selection{*model_};
  model_->set_prefill_graph_tokens(batch.prefill_cuda_graph_num_tokens);

  if (is_split_prefill(batch.forward_mode)) {
    if (external_draft())
      throw std::invalid_argument("Qwen4Exp DFLASH does not support split prefill");
    return forward_split_prefill(batch, split_forward_count);
  }
  if (is_decode(batch.forward_mode)) {
    return forward_decode(batch);
  }
  if (is_extend(batch.forward_mode, /*include_draft_extend_v2=*/true)) {
    return forward_extend(batch);
  }
  throw std::invalid_argument(
      "forward mode is unsupported by the Qwen executable model");
}

RotaryCacheReservation QwenExecutableModel::rotary_cache_reservation() const {
  // The vision tower's rotary cache is reserved for the context length (and
  // the speculative rows) before the pools are profiled, like every rotary
  // cache of the model; the text rotary caches are built at full length.
  if (!visual_) return {};
  const bool speculative = configured_verify_width_ > 1 && layer_limit_ == 0;
  return {{visual_->rotary_embedding()}, max_sequence_length_,
          speculative ? configured_verify_width_ - 1 : 0,
          speculative ? configured_verify_width_ : 0};
}

void QwenExecutableModel::set_mrope_delta(std::int64_t state_slot, std::int64_t delta) {
  if (state_slot < 0 || state_slot >= static_cast<std::int64_t>(mrope_deltas_.size()))
    return;
  auto &current = mrope_deltas_[static_cast<std::size_t>(state_slot)];
  if (current == delta) return;
  if (!visual_) throw std::logic_error("Qwen4Exp M-RoPE deltas require the vision tower");
  mrope_delta_slots_ += static_cast<std::int64_t>(delta != 0) - static_cast<std::int64_t>(current != 0);
  current = delta;
}

void QwenExecutableModel::sync_mrope_deltas(const ForwardBatch &batch) {
  // Every request starts with an extend in its slot: its delta (the
  // processor's for an image request, 0 for text) is recorded there and
  // written to the device table on the forward stream, before any decode,
  // verify or draft row of the request reads it.
  if (!mrope_delta_table_.defined() ||
      (batch.forward_mode != ForwardMode::EXTEND && batch.forward_mode != ForwardMode::MIXED))
    return;
  const std::int64_t rows = batch.forward_mode == ForwardMode::MIXED ? batch.num_prefill_reqs
                                                                     : batch.batch_size;
  for (std::int64_t row = 0; row < rows; ++row) {
    const auto index = static_cast<std::size_t>(row);
    const auto slot = static_cast<std::size_t>(batch.req_pool_indices_cpu.at(index));
    if (slot >= mrope_deltas_.size()) continue;
    const auto &mm = index < batch.mm_inputs.size() ? batch.mm_inputs[index] : nullptr;
    set_mrope_delta(static_cast<std::int64_t>(slot), mm ? mm->mrope_position_delta : 0);
    if (mrope_device_deltas_[slot] == mrope_deltas_[slot]) continue;
    mrope_delta_table_.select(0, static_cast<std::int64_t>(slot)).fill_(mrope_deltas_[slot]);
    mrope_device_deltas_[slot] = mrope_deltas_[slot];
  }
}

at::Tensor QwenExecutableModel::slot_positions(const at::Tensor &positions,
                                               const at::Tensor &slots,
                                               bool step_major) const {
  if (!positions.defined() || (positions.dim() != 1 && !qwen_valid_positions(positions)))
    throw std::invalid_argument("Qwen4Exp positions must be [T] or [3|4, T]");
  const at::Tensor sequence = positions.dim() == 1 ? positions : qwen_sequence_positions(positions);
  const std::int64_t requests = slots.defined() ? slots.numel() : 0;
  if (mrope_delta_slots_ == 0 || requests == 0 || sequence.numel() == 0) {
    if (positions.dim() == 2 && positions.size(0) == kQwenPositionRows) return positions;
    return qwen_text_positions(sequence);
  }
  const std::int64_t rows = sequence.numel();
  if (rows % requests != 0)
    throw std::invalid_argument("Qwen4Exp positions do not divide over their requests");
  at::Tensor delta = mrope_delta_table_.index_select(
      0, slots.flatten().to(mrope_delta_table_.device(), at::kLong));
  const std::int64_t width = rows / requests;
  if (width > 1) delta = step_major ? delta.repeat({width}) : delta.repeat_interleave(width);
  return qwen_shifted_positions(sequence, delta);
}

at::Tensor QwenExecutableModel::extend_positions(const ForwardBatch &batch, std::int64_t start,
                                                 std::int64_t count) const {
  const std::int64_t tokens = batch.positions.size(0);
  if (count < 0) count = tokens - start;
  const at::Tensor sequence = batch.positions.narrow(0, start, count);
  if (!batch.mrope_positions.defined()) return text_positions(sequence);
  if (batch.mrope_positions.dim() != 2 || batch.mrope_positions.size(0) != kQwenRopeAxes ||
      batch.mrope_positions.size(1) != tokens)
    throw std::invalid_argument("Qwen4Exp M-RoPE positions must be [3, tokens]");
  return qwen_multimodal_positions(batch.mrope_positions.narrow(1, start, count), sequence);
}

std::vector<at::Tensor>
QwenExecutableModel::encode_media(std::span<const MultimodalDataItem *const> items) const {
  if (!visual_) throw std::invalid_argument("Qwen4Exp has no resident vision tower");
  std::vector<at::Tensor> patches;
  VisionGrid grids;
  for (const auto *item : items) {
    if (!item || (item->modality != "image" && item->modality != "video"))
      throw std::invalid_argument("the Qwen4Exp vision tower encodes image and video items only");
    patches.push_back(multimodal_tensor(item->feature, runner_.device(), at::kBFloat16));
    const auto &grid = item->model_specific_data.at(
        item->modality == "video" ? "video_grid_thw" : "image_grid_thw");
    if (grid.dtype != "int64" || grid.shape != std::vector<std::int64_t>{1, 3})
      throw std::invalid_argument("each Qwen4Exp media item requires one [1, 3] grid_thw");
    grid.validate();
    std::array<std::int64_t, 3> dimensions;
    std::memcpy(dimensions.data(), grid.data.data(), sizeof(dimensions));
    grids.push_back(dimensions);
  }
  const std::shared_ptr<NcclGroup> &group = runner_.group();
  const VisionReduce reduce = [&group](at::Tensor value) {
    std::vector<at::Tensor> values{std::move(value)};
    if (group) group->all_reduce_sum(values);
    return values.front();
  };
  const auto prepared = visual_->prepare(at::cat(patches), grids, reduce);
  const at::Tensor encoded = visual_->forward(prepared, reduce);
  std::vector<at::Tensor> result;
  std::int64_t offset = 0;
  const std::int64_t merge = visual_->config().spatial_merge_size;
  for (const auto &grid : grids) {
    const std::int64_t count = grid[0] * (grid[1] / merge) * (grid[2] / merge);
    // Each item is cached on its own; a view must not retain the whole batch.
    result.push_back(encoded.narrow(0, offset, count).clone());
    offset += count;
  }
  if (offset != encoded.size(0))
    throw std::invalid_argument("Qwen4Exp vision output does not match the media grid token counts");
  return result;
}

void QwenExecutableModel::use_placeholder_ids(ForwardBatch &batch) const {
  if (!batch.extend_prefix_lens_cpu || !batch.extend_seq_lens_cpu) return;
  at::Tensor host = batch.host_input_ids();
  host = (host.defined() ? host : batch.input_ids.to(at::kCPU)).to(at::kLong).contiguous().clone();
  auto *ids = host.data_ptr<std::int64_t>();
  bool changed = false;
  std::int64_t offset = 0;
  for (std::size_t row = 0; row < batch.mm_inputs.size(); ++row) {
    const std::int64_t begin = (*batch.extend_prefix_lens_cpu)[row];
    const std::int64_t count = (*batch.extend_seq_lens_cpu)[row];
    if (const auto &mm = batch.mm_inputs[row]) {
      for (const auto &item : mm->mm_items)
        for (const auto &span : item.offsets) {
          const std::int64_t lo = std::max<std::int64_t>(begin, span[0]);
          const std::int64_t hi = std::min<std::int64_t>(begin + count, span[1] + 1);
          for (std::int64_t position = lo; position < hi; ++position) {
            ids[offset + position - begin] = mm->input_ids.at(static_cast<std::size_t>(position));
            changed = true;
          }
        }
    }
    offset += count;
  }
  if (!changed) return;
  if (offset != host.numel())
    throw std::invalid_argument("Qwen4Exp image extend rows do not cover the input IDs");
  at::Tensor pinned = at::empty(host.sizes(), host.options().pinned_memory(true));
  pinned.copy_(host);
  at::Tensor device = pinned.to(batch.input_ids.device(), /*non_blocking=*/true);
  batch.input_ids = device;
  batch.input_ids_upload_source = pinned;
  batch.input_ids_upload_result = device;
  batch.input_ids_upload_version = device.is_inference() ? -1 : device._version();
}

void QwenExecutableModel::prepare_multimodal_inputs(ForwardBatch &batch) {
  if (!visual_)
    throw std::invalid_argument(
        "Qwen4Exp image and video inputs require the resident vision tower: a checkpoint "
        "with a vision_config, served on TP without attention DP");
  // Decode rows read the deltas their prefill recorded.
  if (is_decode(batch.forward_mode)) return;
  if (batch.forward_mode != ForwardMode::EXTEND && batch.forward_mode != ForwardMode::MIXED)
    throw std::invalid_argument("Qwen4Exp serves image and video inputs in EXTEND and MIXED batches");
  if (batch.mm_inputs.size() != static_cast<std::size_t>(batch.batch_size) ||
      batch.req_pool_indices_cpu.size() != static_cast<std::size_t>(batch.batch_size))
    throw std::invalid_argument("Qwen4Exp image batches require per-request inputs and slots");
  const MultimodalEmbeddingHooks hooks{
      config_.vocab_size,
      [this](const at::Tensor &ids) { return model_->embed_base_tokens(ids); },
      [this](std::span<const MultimodalDataItem *const> items) { return encode_media(items); },
      /*mixed=*/true};
  mm_embedding_.prepare(batch, hooks);
  // The rows of image requests always carry embeddings, so a chunk past its
  // images (M-RoPE positions shifted by the request's delta) runs eagerly
  // too.
  if (!batch.input_embeds.defined())
    batch.input_embeds = hooks.embed_tokens(batch.input_ids.clamp(0, config_.vocab_size - 1));
  use_placeholder_ids(batch);
}

ModelRunnerOutput QwenExecutableModel::forward_decode(ForwardBatch &batch,
                                                      const QwenDpRows *dp) {
  if (batch.input_ids.size(0) != batch.batch_size ||
      batch.positions.size(0) != batch.batch_size) {
    throw std::invalid_argument("invalid decode ForwardBatch shape");
  }
  ModelRunnerOutput output;
  const at::Tensor state_indices = batch.req_pool_indices.to(at::kInt);
  // Packed decode: every row carries an independent logical KV slot and
  // recurrent-state slot; the packaged GDN kernel treats the batch extent as a
  // runtime launch dimension and indexes state through recurrent_state_indices
  // rather than specializing batch=1.
  const at::Tensor recurrent_indices = runner_.recurrent_state_indices(state_indices);
  // Under attention DP image inputs are rejected: text rows only.
  const at::Tensor positions =
      dp ? text_positions(batch.positions) : slot_positions(batch.positions, state_indices);
  if (dp) {
    if (need_capture(batch.capture_hidden_mode))
      throw std::invalid_argument("Qwen4Exp attention DP does not capture hidden states");
    // The PLE lookup ids (host or device n-gram history), then the layers
    // with their DP transports and the DP logits exchange.
    const at::Tensor prepared = batch.decode_inputs_from_device
        ? model_->prepare_decode_ple_device(batch.input_ids, recurrent_indices)
        : at::Tensor();
    output.logits_output.next_token_logits = model_->decode_logits_prepared(
        batch.input_ids, positions, state_indices,
        prepared, recurrent_indices, nullptr, dp).to(at::kFloat);
  } else if (batch.decode_inputs_from_device) {
    const auto prepared = model_->prepare_decode_ple_device(batch.input_ids, recurrent_indices);
    output.logits_output.next_token_logits = model_->decode_logits_prepared(
        batch.input_ids, positions, state_indices,
        prepared, recurrent_indices).to(at::kFloat);
  } else if (need_capture(batch.capture_hidden_mode)) {
    QwenTextModelOutput captured =
        model_->decode_output(batch.input_ids, positions,
                              state_indices, recurrent_indices);
    output.logits_output.next_token_logits = std::move(captured.logits);
    output.logits_output.hidden_states = std::move(captured.hidden_states);
  } else {
    output.logits_output.next_token_logits =
        model_->decode_logits(batch.input_ids, positions,
                              state_indices, recurrent_indices);
  }
  output.state_updated = true;
  return output;
}

ModelRunnerOutput QwenExecutableModel::forward_dp(ForwardBatch &batch) {
  // An MLP-synchronized batch. The row transports (PLE lookup ids, MoE operand,
  // logits) carry this shard's padded rows; the attention, hyper-connections
  // and PLE run on its real rows (the padding only joins the exchanges, as in
  // DeepSeek V4).
  if (!batch.original_num_tokens || !batch.original_batch_size)
    throw std::logic_error("Qwen4Exp attention DP requires an MLP-synchronized batch");
  if (batch.original_forward_mode)
    throw std::logic_error("Qwen4Exp attention DP has no decode-to-extend conversion "
                           "(prefill CUDA graphs are rejected under DP)");
  const std::int64_t tokens = *batch.original_num_tokens;
  const std::int64_t requests = *batch.original_batch_size;
  const QwenDpRows rows(batch, *dp_, batch.input_ids.size(0));
  if (tokens == 0) {
    // ForwardMode IDLE: every layer's PLE lookup and FFN exchange, then the
    // logits exchange, with no local rows.
    model_->forward_idle(rows);
    ModelRunnerOutput output;
    output.logits_output.next_token_logits = at::empty(
        {0, config_.vocab_size}, at::TensorOptions().device(runner_.device()).dtype(at::kFloat));
    output.state_updated = true;
    return output;
  }
  // The real-row view of the padded batch: the same requests, slots and
  // lengths, narrowed to this shard's input.
  ForwardBatch local = batch;
  local.batch_size = requests;
  local.input_ids = batch.input_ids.narrow(0, 0, tokens);
  local.positions = batch.positions.narrow(0, 0, tokens);
  if (batch.mrope_positions.defined())
    local.mrope_positions = batch.mrope_positions.narrow(1, 0, tokens);
  local.req_pool_indices = batch.req_pool_indices.narrow(0, 0, requests);
  local.req_pool_indices_cpu.resize(static_cast<std::size_t>(requests));
  local.seq_lens = batch.seq_lens.narrow(0, 0, requests);
  local.seq_lens_cpu.resize(static_cast<std::size_t>(requests));
  if (batch.input_ids_upload_source.defined())
    local.input_ids_upload_source = batch.input_ids_upload_source.narrow(0, 0, tokens);
  local.input_ids_upload_result = local.input_ids;
  if (is_decode(batch.forward_mode)) return forward_decode(local, &rows);
  if (local.extend_seq_lens.defined())
    local.extend_seq_lens = batch.extend_seq_lens.narrow(0, 0, requests);
  if (local.extend_prefix_lens.defined())
    local.extend_prefix_lens = batch.extend_prefix_lens.narrow(0, 0, requests);
  if (local.extend_seq_lens_cpu)
    local.extend_seq_lens_cpu->resize(static_cast<std::size_t>(requests));
  if (local.extend_prefix_lens_cpu)
    local.extend_prefix_lens_cpu->resize(static_cast<std::size_t>(requests));
  local.extend_num_tokens = tokens;
  return forward_extend(local, &rows);
}

namespace {

// ForwardBatch.mamba_track_* of prefill rows [first, first + rows): each
// tracked row's track slot and mamba_track_seqlens - prefix; empty when no
// row is tracked.
std::optional<QwenExtendTrack> extend_track(const ForwardBatch &batch, std::int64_t first,
                                            std::int64_t rows) {
  if ((batch.forward_mode != ForwardMode::EXTEND && batch.forward_mode != ForwardMode::MIXED) ||
      !batch.mamba_track_mask_cpu || !batch.mamba_track_indices_cpu ||
      !batch.mamba_track_seqlens_cpu || !batch.extend_prefix_lens_cpu)
    return std::nullopt;
  const std::int64_t prefill_rows =
      batch.forward_mode == ForwardMode::MIXED ? batch.num_prefill_reqs : batch.batch_size;
  QwenExtendTrack track;
  for (std::int64_t row = first; row < first + rows; ++row) {
    const auto index = static_cast<std::size_t>(row);
    const bool tracked = row < prefill_rows && (*batch.mamba_track_mask_cpu)[index];
    track.slots.push_back(tracked ? (*batch.mamba_track_indices_cpu)[index] : -1);
    track.track_lengths.push_back(tracked ? (*batch.mamba_track_seqlens_cpu)[index] -
                                                (*batch.extend_prefix_lens_cpu)[index]
                                          : 0);
  }
  if (!track.any()) return std::nullopt;
  return track;
}

}  // namespace

ModelRunnerOutput QwenExecutableModel::forward_extend(ForwardBatch &batch,
                                                      const QwenDpRows *dp) {
  // Merged image embeddings come with prepare_multimodal_inputs (TP only).
  if (batch.input_embeds.defined() &&
      (dp || !visual_ || (batch.forward_mode != ForwardMode::EXTEND &&
                          batch.forward_mode != ForwardMode::MIXED) ||
       batch.input_embeds.size(0) != batch.input_ids.numel()))
    throw std::invalid_argument(
        "Qwen4Exp input embeddings are the merged image rows of an EXTEND or MIXED batch");

  // A one-token-per-request target verification batch is decode-shaped.
  if (is_target_verify(batch.forward_mode) && !batch.extend_seq_lens_cpu &&
      batch.input_ids.size(0) == batch.batch_size) {
    return forward_decode(batch);
  }
  if (!batch.extend_seq_lens_cpu || !batch.extend_prefix_lens_cpu ||
      batch.extend_seq_lens_cpu->size() !=
          static_cast<std::size_t>(batch.batch_size)) {
    throw std::invalid_argument(
        "extend ModelRunner path requires host length mirrors");
  }

  const bool speculative_rows = is_target_verify(batch.forward_mode) ||
                                is_draft_extend_v2(batch.forward_mode);
  const bool all_token_logits = speculative_rows || batch.return_logprob;
  // Under attention DP every extend is one packed forward, output logprobs
  // included: the DP logits rows are each request's last token.
  // A speculative prefill captures this shard's hidden streams (FULL).
  if (dp && (speculative_rows || (need_capture(batch.capture_hidden_mode) && external_draft()) ||
             (batch.forward_mode != ForwardMode::EXTEND &&
              batch.forward_mode != ForwardMode::MIXED)))
    throw std::invalid_argument("Qwen4Exp attention DP serves ordinary extend only");
  // Every request of an extend batch runs in one packed forward.
  if ((batch.forward_mode == ForwardMode::EXTEND ||
       batch.forward_mode == ForwardMode::MIXED) &&
      batch.batch_size > 0 && (!all_token_logits || dp)) {
    QwenPackedPrefillMetadata metadata;
    metadata.host_input_ids = batch.host_input_ids();
    metadata.sequence_lens = *batch.extend_seq_lens_cpu;
    metadata.state_slots = batch.req_pool_indices_cpu;
    metadata.num_prefill_sequences = batch.forward_mode == ForwardMode::MIXED
                                         ? batch.num_prefill_reqs
                                         : batch.batch_size;
    metadata.start_locs.reserve(static_cast<std::size_t>(batch.batch_size));
    metadata.recurrent_state_slots.reserve(
        static_cast<std::size_t>(batch.batch_size));
    std::int32_t start = 0;
    for (std::int64_t row = 0; row < batch.batch_size; ++row) {
      metadata.start_locs.push_back(start);
      start += metadata.sequence_lens[static_cast<std::size_t>(row)];
      metadata.recurrent_state_slots.push_back(
          runner_.recurrent_state_slot(batch.req_pool_indices_cpu[row]));
    }
    const at::Tensor state_indices = batch.req_pool_indices.to(at::kInt);
    const at::Tensor recurrent_indices = runner_.recurrent_state_indices(state_indices);
    const at::Tensor positions = extend_positions(batch);
    ModelRunnerOutput output;
    model_->set_extend_track(extend_track(batch, 0, batch.batch_size));
    if (batch.input_embeds.defined()) model_->set_prefill_input_embeds(batch.input_embeds);
    // Keep the process allocator policy unchanged: packed prefill must not
    // force a different policy from ordinary forwards.
    if (need_capture(batch.capture_hidden_mode)) {
      QwenTextModelOutput captured = model_->prefill_packed_output(
          batch.input_ids, positions, state_indices,
          recurrent_indices, metadata, batch.extend_seq_lens, dp);
      output.logits_output.next_token_logits = std::move(captured.logits);
      output.logits_output.hidden_states = external_draft()
          ? std::move(captured.aux_hidden_states) : std::move(captured.hidden_states);
    } else {
      output.logits_output.next_token_logits = model_->prefill_packed_logits(
          batch.input_ids, positions, state_indices,
          recurrent_indices, metadata, batch.extend_seq_lens, dp);
    }
    output.prefill_forward_calls = 1;
    const std::int64_t prefill_rows = batch.forward_mode == ForwardMode::MIXED
                                          ? batch.num_prefill_reqs
                                          : batch.batch_size;
    std::uint64_t prefill_tokens = 0;
    for (std::int64_t row = 0; row < prefill_rows; ++row) {
      prefill_tokens += static_cast<std::uint64_t>(
          metadata.sequence_lens[static_cast<std::size_t>(row)]);
    }
    output.prefill_rows = static_cast<std::uint64_t>(prefill_rows);
    output.prefill_input_tokens = prefill_tokens;
    output.prefill_rows_in_packed_calls =
        static_cast<std::uint64_t>(prefill_rows);
    output.max_prefill_batch_size = static_cast<std::uint64_t>(prefill_rows);
    output.state_updated = true;
    // The device n-gram context is written after every extend; the verify
    // commit continues from it.
    if (external_draft())
      for (const auto slot : metadata.recurrent_state_slots) model_->upload_ple_history(slot);
    return output;
  }
  std::vector<at::Tensor> next_logits;
  std::vector<at::Tensor> token_logits;
  std::vector<at::Tensor> captured_hidden;
  next_logits.reserve(batch.batch_size);
  token_logits.reserve(batch.batch_size);
  captured_hidden.reserve(batch.batch_size);

  const auto host_input_ids = batch.host_input_ids();
  std::int64_t start = 0;
  for (std::int64_t request = 0; request < batch.batch_size; ++request) {
    const std::int64_t count = (*batch.extend_seq_lens_cpu)[request];
    if (count <= 0) {
      throw std::invalid_argument(
          "native Qwen extend requests must contain at least one token");
    }
    const at::Tensor request_ids = batch.input_ids.narrow(0, start, count);
    const auto request_host_ids = host_input_ids.defined()
        ? host_input_ids.narrow(0, start, count) : at::Tensor{};
    const at::Tensor request_positions = extend_positions(batch, start, count);
    const at::Tensor request_state =
        state_index(batch.req_pool_indices_cpu[request], runner_.device());
    model_->set_extend_track(extend_track(batch, request, 1));
    if (batch.input_embeds.defined())
      model_->set_prefill_input_embeds(batch.input_embeds.narrow(0, start, count));
    if (all_token_logits || need_capture(batch.capture_hidden_mode)) {
      QwenTextModelOutput captured = model_->prefill_output(
          request_ids, request_positions, request_state,
          all_token_logits, runner_.recurrent_state_indices(request_state),
          request_host_ids);
      at::Tensor logits = std::move(captured.logits);
      if (need_capture(batch.capture_hidden_mode)) {
        auto hidden = external_draft() ? std::move(captured.aux_hidden_states)
                                       : std::move(captured.hidden_states);
        captured_hidden.push_back(
            is_last(batch.capture_hidden_mode) ? hidden.narrow(0, count - 1, 1) : std::move(hidden));
      }
      if (all_token_logits)
        token_logits.push_back(logits);
      next_logits.push_back(
          speculative_rows
              ? logits
              : (all_token_logits ? logits.narrow(0, count - 1, 1) : logits));
    } else {
      next_logits.push_back(model_->prefill_logits(
          request_ids, request_positions, request_state,
          runner_.recurrent_state_indices(request_state), request_host_ids));
    }
    if (external_draft() && !speculative_rows)
      model_->upload_ple_history(runner_.recurrent_state_slot(batch.req_pool_indices_cpu[request]));
    start += count;
  }

  ModelRunnerOutput output;
  output.logits_output.next_token_logits = LogitsProcessorOutput::concatenate_rows(next_logits);
  if (!token_logits.empty()) {
    output.logits_output.input_token_logits = LogitsProcessorOutput::concatenate_rows(token_logits);
  }
  if (!captured_hidden.empty()) {
    output.logits_output.hidden_states = LogitsProcessorOutput::concatenate_rows(captured_hidden);
  }
  if (batch.forward_mode == ForwardMode::EXTEND ||
      batch.forward_mode == ForwardMode::MIXED) {
    const std::int64_t prefill_rows = batch.forward_mode == ForwardMode::MIXED
                                          ? batch.num_prefill_reqs
                                          : batch.batch_size;
    std::uint64_t prefill_tokens = 0;
    for (std::int64_t row = 0; row < prefill_rows; ++row) {
      prefill_tokens +=
          static_cast<std::uint64_t>((*batch.extend_seq_lens_cpu)[row]);
    }
    // Stage 23 starts from the honest baseline: each prefill row above invoked
    // one complete model prefill. The packed implementation must reduce this
    // to one call and account every row in prefill_rows_in_packed_calls.
    output.prefill_forward_calls = static_cast<std::uint64_t>(prefill_rows);
    output.prefill_rows = static_cast<std::uint64_t>(prefill_rows);
    output.prefill_input_tokens = prefill_tokens;
    output.max_prefill_batch_size = prefill_rows > 0 ? 1 : 0;
  }
  output.state_updated = true;
  return output;
}

ModelRunnerOutput
QwenExecutableModel::forward_split_prefill(ForwardBatch &batch,
                                   std::int64_t split_forward_count) {
  if (!batch.extend_seq_lens_cpu || batch.split_index < 0 ||
      batch.split_index > model_->layer_count()) {
    throw std::invalid_argument("invalid split-prefill continuation state");
  }
  if (batch.input_embeds.defined())
    throw std::invalid_argument("Qwen4Exp split prefill does not take image inputs");
  const std::int64_t begin_layer = batch.split_index;
  const std::int64_t end_layer =
      std::min(begin_layer + split_forward_count, model_->layer_count());
  std::vector<at::Tensor> final_rank_zero_branches;
  std::vector<at::Tensor> next_logits;
  std::vector<at::Tensor> token_logits;
  std::int64_t start = 0;

  for (std::int64_t request = 0; request < batch.batch_size; ++request) {
    const std::int64_t count = (*batch.extend_seq_lens_cpu)[request];
    if (count <= 0) {
      throw std::invalid_argument("split-prefill request is empty");
    }
    const at::Tensor request_ids = batch.input_ids.narrow(0, start, count);
    const at::Tensor request_positions = extend_positions(batch, start, count);
    const at::Tensor request_state =
        state_index(batch.req_pool_indices_cpu[request], runner_.device());
    std::vector<at::Tensor> branches;
    branches.reserve(model_->device_count());
    if (begin_layer == 0) {
      branches = model_->begin_prefill_layers(request_ids);
    } else {
      for (std::size_t rank = 0; rank < model_->device_count(); ++rank) {
        const auto found =
            batch.model_specific_states.find(split_state_key(request, rank));
        if (found == batch.model_specific_states.end()) {
          throw std::invalid_argument(
              "split-prefill batch lost its model continuation state");
        }
        branches.push_back(found->second);
      }
    }
    model_->advance_prefill_layers(branches, request_ids,
                                   request_positions,
                                   request_state, begin_layer, end_layer,
                                   runner_.recurrent_state_indices(request_state));
    for (std::size_t rank = 0; rank < branches.size(); ++rank) {
      batch.model_specific_states[split_state_key(request, rank)] =
          branches[rank];
    }
    final_rank_zero_branches.push_back(branches.front());
    if (end_layer == model_->layer_count()) {
      const bool all_tokens = batch.return_logprob;
      at::Tensor logits =
          model_->prefill_logits_from_branches(branches, all_tokens);
      if (all_tokens) {
        token_logits.push_back(logits);
        next_logits.push_back(logits.narrow(0, count - 1, 1));
      } else {
        next_logits.push_back(logits);
      }
    }
    start += count;
  }

  batch.split_index = end_layer;
  batch.hidden_states = at::cat(final_rank_zero_branches, 0);
  ModelRunnerOutput output;
  output.logits_output.hidden_states = batch.hidden_states;
  output.state_updated = end_layer > begin_layer;
  output.split_prefill_complete = end_layer == model_->layer_count();
  if (output.split_prefill_complete) {
    output.logits_output.next_token_logits = LogitsProcessorOutput::concatenate_rows(next_logits);
    if (!token_logits.empty()) {
      output.logits_output.input_token_logits = LogitsProcessorOutput::concatenate_rows(token_logits);
    }
    batch.model_specific_states.clear();
  }
  return output;
}

void QwenExecutableModel::set_dflash_layers_to_capture(std::span<const std::int64_t> ids) {
  // ModelRunner::initialize sets them right after load_weights, before pools.
  if (!external_draft() || draft_ || !model_ ||
      runner_.stage() > ModelRunner::Stage::kInitialized)
    throw std::logic_error("Qwen4Exp DFLASH captures are set after loading, without an MTP draft");
  model_->set_aux_capture_layers(ids);
}

void QwenExecutableModel::set_speculative_draft_layout(const ModelMemoryLayout &layout) {
  if (!external_draft() || draft_ || !model_ ||
      runner_.stage() > ModelRunner::Stage::kInitialized || layout.attention_layers.empty())
    throw std::logic_error("external draft layout must precede Qwen4Exp DFLASH pool allocation");
  external_draft_layout_ = layout;
}

const VocabParallelEmbedding &QwenExecutableModel::get_input_embeddings() const {
  return model_->boundary().input_embeddings();
}

const ParallelLMHead &QwenExecutableModel::lm_head() const {
  return model_->boundary().lm_head();
}

// NEXTN's eagle_commit_host for a shared-worker step: the host n-gram
// history consumes the kept verify inputs and the QSA host view reaches the
// committed length (the device state was committed by the verify).
void QwenExecutableModel::speculative_tokens_committed(
    std::int64_t state_slot, std::int64_t length, std::span<const std::int64_t> consumed) {
  if (!external_draft() || !runner_.recurrent_state_active(state_slot)) return;
  const auto recurrent = runner_.recurrent_state_slot(state_slot);
  model_->advance_ple_history(recurrent, consumed);
  model_->prepare_sequence(state_slot, length, recurrent);
}

ModelRunnerOutput QwenExecutableModel::forward_uniform_verify(ForwardBatch &batch) {
  const auto width = batch.spec_info->uniform_verify_tokens();
  const auto requests = batch.batch_size;
  if (!external_draft() || width != speculative_verify_width() || requests <= 0 ||
      requests > runner_.state_pools().front()->speculative_rows() ||
      batch.input_ids.numel() != requests * width ||
      batch.positions.numel() != requests * width)
    throw std::invalid_argument("Qwen4Exp uniform verify requires the reserved block width");
  const at::Tensor slots = batch.req_pool_indices.to(at::kInt);
  const at::Tensor recurrent = runner_.recurrent_state_indices(slots);
  const at::Tensor positions = slot_positions(batch.positions, slots);
  if (!target_verify_prepared_) prepare_target_verify_graph(width);
  const at::Tensor prepared = prepare_target_verify_ple_context(recurrent);
  stage_uniform_verify_ple(recurrent, batch.input_ids);
  const ModelCaptureMode mode;
  auto attention = speculative_forward_batch(ForwardMode::TARGET_VERIFY, positions, slots,
                                             runner_.devices());
  auto &backend = *runner_.attention_backend();
  backend.init_forward_metadata_out_graph(attention);
  backend.init_forward_metadata_in_graph(attention);
  auto verified = uniform_verify_output(batch.input_ids, positions, slots, prepared, recurrent,
                                        attention);
  ModelRunnerOutput output;
  output.logits_output.next_token_logits = verified.logits.to(at::kFloat);
  if (need_capture(batch.capture_hidden_mode))
    output.logits_output.hidden_states = std::move(verified.aux_hidden_states);
  output.state_updated = true;
  return output;
}

void QwenExecutableModel::stage_uniform_verify_ple(const at::Tensor &recurrent_state_indices,
                                                   const at::Tensor &token_ids) {
  model_->write_ple_verify_context(recurrent_state_indices.to(at::kLong), token_ids);
}

void QwenExecutableModel::publish_uniform_verify_state_slots(
    const at::Tensor &recurrent_state_indices, const at::Tensor &track_indices) {
  const at::Tensor working = recurrent_state_indices.to(at::kInt);
  for (auto *child : runner_.attention_backend()->children())
    if (auto *linear = dynamic_cast<MambaAttnBackendBase *>(child))
      linear->set_forward_state_slots({working, track_indices, {}});
}

QwenTextModelOutput QwenExecutableModel::uniform_verify_output(
    const at::Tensor &token_ids, const at::Tensor &positions, const at::Tensor &state_indices,
    const at::Tensor &prepared_ple_embedding, const at::Tensor &recurrent_state_indices,
    ForwardBatch &attention_batch) {
  if (!external_draft())
    throw std::logic_error("Qwen4Exp uniform verify requires an external DFLASH draft");
  return model_->target_verify_output_prepared(token_ids, positions, state_indices,
                                               prepared_ple_embedding, recurrent_state_indices,
                                               attention_batch);
}

CudaGraphInit::Decode QwenExecutableModel::uniform_verify_graph_init(
    std::vector<std::int64_t> batch_sizes, std::int64_t width) {
  const auto &pool = *runner_.state_pools().front();
  if (!external_draft() || batch_sizes.empty() || batch_sizes.front() <= 0 ||
      !std::is_sorted(batch_sizes.begin(), batch_sizes.end()) ||
      width != speculative_verify_width() || !pool.speculative_reserved() ||
      batch_sizes.back() > pool.speculative_rows() || !runner_.attention_backend() ||
      runner_.decode_graph_runner())
    throw std::invalid_argument(
        "Qwen4Exp DFLASH verify graphs require sorted buckets within the reserved verify rows "
        "and the block width");
  CudaGraphInit::Decode init;
  init.forward_mode = ForwardMode::TARGET_VERIFY;
  init.token_width = width;
  init.batch_sizes = std::move(batch_sizes);
  init.capture_scope = [this, width](const std::function<void()> &capture) {
    // Startup capture has no request: the padding row's device n-gram
    // history and the verify scratch exist before the first bucket.
    model_->upload_ple_history(0);
    prepare_target_verify_graph(width);
    capture();
  };
  init.make_model = [this, width](const DecodeGraphKey &key) {
    return make_qwen_uniform_verify_graph(*this, key.batch_size, width);
  };
  return init;
}

void QwenExecutableModel::begin_sequence(std::int64_t state_slot) {
  set_mrope_delta(state_slot, 0);
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  if (draft_ && eagle_worker_->active(slot)) {
    if (eagle_worker_->in_flight(slot) != 0)
      throw std::logic_error(
          "speculative sequence ended with a step still in flight");
    draft_runner().end_kv_sequence(state_slot);
    eagle_worker_->clear(slot);
  }
}

void QwenExecutableModel::prepare_sequence(std::int64_t state_slot,
                                           std::int64_t prefix_length,
                                           std::int64_t recurrent_slot) {
  model_->prepare_sequence(state_slot, prefix_length, recurrent_slot);
}

void QwenExecutableModel::begin_external_sequence(std::int64_t state_slot,
                                                  std::int64_t prefix_length) {
  if (draft_) {
    draft_runner().begin_external_sequence(state_slot, runner_.recurrent_state_slot(state_slot), prefix_length);
    draft_external_[static_cast<std::size_t>(state_slot)] = true;
  }
}

void QwenExecutableModel::assign_kv_locations(
    std::int64_t state_slot, std::int64_t start,
    std::span<const std::int32_t> locations) {
  if (draft_ && draft_external_[static_cast<std::size_t>(state_slot)])
    draft_runner().assign_kv_locations(state_slot, start, locations);
}

void QwenExecutableModel::end_sequence(std::int64_t state_slot) {
  set_mrope_delta(state_slot, 0);
  end_speculative_sequence(state_slot);
}

void QwenExecutableModel::recurrent_slot_changed(std::int64_t slot) {
  model_->upload_ple_history(slot);
}

void QwenExecutableModel::reset_state() {
  for (std::size_t slot = 1; slot < static_cast<std::size_t>(runner_.state_slots()); ++slot) {
    if (draft_ && (eagle_worker_->active(slot) || draft_external_[slot])) {
      try {
        draft_runner().end_kv_sequence(static_cast<std::int64_t>(slot));
      } catch (...) {
      }
    }
    if (eagle_worker_) eagle_worker_->clear(slot);
    draft_external_[slot] = false;
    set_mrope_delta(static_cast<std::int64_t>(slot), 0);
  }
  model_->reset_state();
}

void QwenExecutableModel::end_speculative_sequence(std::int64_t state_slot) {
  if (state_slot < 0 || state_slot >= runner_.state_slots()) {
    throw std::out_of_range("speculative state slot is out of range");
  }
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  if (draft_ && (eagle_worker_->active(slot) || draft_external_[slot])) {
    draft_runner().end_kv_sequence(state_slot);
    if (eagle_worker_) eagle_worker_->clear(slot);
    draft_external_[slot] = false;
  }
}

void QwenExecutableModel::track_ple_history(std::int64_t working, std::int64_t track,
                                    std::span<const std::int64_t> consumed) {
  for (const auto &pool : runner_.state_pools()) pool->copy_host_slot(working, track);
  model_->advance_ple_history(track, consumed);
  model_->upload_ple_history(track);
}

QwenDecodeGraphState QwenExecutableModel::decode_cuda_graph_state() const {
  if (!graphs_) {
    throw std::logic_error("decode CUDA graph runner is not available");
  }
  return graphs_->state();
}

std::size_t
QwenExecutableModel::decode_cuda_graph_node_count(const QwenDecodeGraphKey &key) const {
  return graphs_ ? graphs_->node_count(key)
                                   : 0;
}

void QwenExecutableModel::release_cuda_graphs() {
  speculative_cuda_graphs_ = false;
  runner_.release_cuda_graphs();
  graphs_.reset();
  model_->release_prefill_graphs();
  if (draft_worker_) draft_worker_->release_graphs();
}

void QwenExecutableModel::set_logits_gatherer(
    std::shared_ptr<MultimemAllGatherer> gatherer) {
  if (!model_)
    throw std::logic_error("Qwen4Exp logits gatherer set before its weights");
  model_->set_logits_gatherer(std::move(gatherer));
}

void QwenExecutableModel::invalidate_decode_cuda_graphs() {
  if (!graphs_) {
    throw std::logic_error("decode CUDA graph runner is not available");
  }
  if (runner_.has_active_sequences()) {
    throw std::logic_error(
        "decode CUDA graph invalidation requires idle model state");
  }
  graphs_->invalidate();
}

bool QwenExecutableModel::speculative_enabled() const noexcept {
  return draft_ != nullptr;
}

SpeculativeAlgorithm QwenExecutableModel::speculative_algorithm() const noexcept {
  return draft_ ? draft_->algorithm()
                                  : SpeculativeAlgorithm::NONE;
}

SpeculativeDraftCapabilities
QwenExecutableModel::speculative_capabilities() const noexcept {
  return draft_ ? draft_->capabilities()
                                  : SpeculativeDraftCapabilities{};
}

void QwenExecutableModel::extend_speculative_sequence(
    std::int64_t state_slot, std::int64_t start, const at::Tensor &token_ids,
    const at::Tensor &positions, const at::Tensor &target_hidden_states,
    const at::Tensor &tail_token, bool seed) {
  if (!draft_ || state_slot <= 0 || state_slot >= runner_.state_slots() ||
      token_ids.dim() != 1 || token_ids.size(0) <= 0 || positions.dim() != 1 ||
      positions.size(0) != token_ids.size(0) ||
      target_hidden_states.size(0) != token_ids.size(0) ||
      tail_token.sizes() != at::IntArrayRef({1}) ||
      tail_token.scalar_type() != at::kLong ||
      tail_token.device() != token_ids.device() || start < 0) {
    throw std::invalid_argument("invalid speculative draft extend");
  }
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  if (!draft_external_[slot] || eagle_worker_->active(slot))
    throw std::logic_error("draft extend outside a prefilling external sequence");
  const std::int64_t count = token_ids.size(0);
  const std::int64_t end = start + count;
  if (!draft_runner().reserve_draft_sequence(state_slot, end))
    throw std::logic_error("draft KV of the extend was not placed");
  const at::Tensor &tail = tail_token;
  const at::Tensor shifted =
      count == 1 ? tail : at::cat({token_ids.narrow(0, 1, count - 1), tail}, 0);
  // Forward the scheduler's complete extend at once. QSA already bounds its
  // selection workspace internally; splitting the model here repeats
  // projections, reductions and logits work.
  const SpeculativeDraftOutput output = device_timer_ctx(runner_.device_timer(), "extend", [&] {
    return draft_runner().draft_prefill(shifted, text_positions(positions), target_hidden_states,
        std::vector<std::int64_t>{state_slot}, std::vector<std::int64_t>{start},
        std::vector<std::int32_t>{static_cast<std::int32_t>(count)});
  });
  if (!seed)
    return;
  // The draft's last row seeds the first speculative step.
  eagle_worker_->seed(state_slot, end, tail_token, output, [&] {
    auto state = draft_runner().draft_step_state_rows();
    for (auto& rank : state) rank = rank.narrow(0, rank.size(0) - 1, 1);
    return state;
  }());
  model_->upload_ple_history(runner_.recurrent_state_slot(state_slot));
}

void QwenExecutableModel::extend_speculative_batch(
    std::span<const SpeculativePrefillRequest> requests) {
  if (requests.empty()) {
    // The prefill draft extend on an idle shard of the DP round.
    if (dp_step_)
      draft_runner().draft_forward_idle(ForwardMode::EXTEND, 1,
                                        draft_runner().draft_extend_attention_backend());
    return;
  }
  // Image requests carry the target's merged embeddings and M-RoPE rows.
  const bool media = std::any_of(requests.begin(), requests.end(), [](const auto &r) {
    return r.input_embeds.defined() || r.mrope_positions.defined();
  });
  if (requests.size() == 1 && !media) {
    const auto &r = requests.front();
    extend_speculative_sequence(r.state_slot, r.start, r.token_ids, r.positions,
                                r.hidden_states, r.tail_token, r.seed);
    return;
  }
  std::vector<std::int64_t> slots, starts, last_rows;
  std::vector<std::int32_t> lengths;
  std::vector<at::Tensor> shifted, positions, hidden, rope, embeds, tails;
  std::unordered_set<std::int64_t> seen;
  std::int64_t total = 0;
  for (const auto &r : requests) {
    if (!draft_ || r.state_slot <= 0 || r.state_slot >= runner_.state_slots() ||
        !seen.insert(r.state_slot).second || r.start < 0 ||
        r.token_ids.dim() != 1 || r.token_ids.numel() <= 0 ||
        r.positions.sizes() != r.token_ids.sizes() ||
        r.hidden_states.dim() != 2 ||
        r.hidden_states.size(0) != r.token_ids.numel() ||
        r.tail_token.sizes() != at::IntArrayRef({1}) ||
        r.tail_token.scalar_type() != at::kLong ||
        r.tail_token.device() != r.token_ids.device() ||
        r.token_ids.device() != requests.front().token_ids.device() ||
        (r.input_embeds.defined() &&
         (r.input_embeds.dim() != 2 || r.input_embeds.size(0) != r.token_ids.numel())) ||
        (r.mrope_positions.defined() &&
         (!r.input_embeds.defined() ||
          r.mrope_positions.sizes() != at::IntArrayRef({kQwenRopeAxes, r.token_ids.numel()}))))
      throw std::invalid_argument("invalid packed speculative draft extend");
    const auto count = r.token_ids.numel();
    if (count > std::numeric_limits<std::int32_t>::max() - total ||
        r.start > std::numeric_limits<std::int64_t>::max() - count)
      throw std::out_of_range("packed speculative extend exceeds kernel metadata limits");
    if (!draft_external_[r.state_slot] || eagle_worker_->active(r.state_slot))
      throw std::logic_error("draft extend outside a prefilling external sequence");
    total += count;
    slots.push_back(r.state_slot);
    starts.push_back(r.start);
    lengths.push_back(static_cast<std::int32_t>(count));
    last_rows.push_back(total - 1);
  }
  for (const auto &r : requests) {
    const auto count = r.token_ids.numel();
    if (!draft_runner().reserve_draft_sequence(r.state_slot, r.start + count))
      throw std::logic_error("draft KV of the packed extend was not placed");
    shifted.push_back(count == 1 ? r.tail_token :
        at::cat({r.token_ids.narrow(0, 1, count - 1), r.tail_token}, 0));
    positions.push_back(r.positions);
    hidden.push_back(r.hidden_states);
    if (media) {
      rope.push_back(r.mrope_positions.defined()
                         ? r.mrope_positions.to(at::kLong)
                         : r.positions.reshape({1, count}).expand({kQwenRopeAxes, count}));
      embeds.push_back(r.input_embeds.defined() ? r.input_embeds
                                                : model_->embed_base_tokens(r.token_ids));
      tails.push_back(r.tail_token);
    }
  }
  const at::Tensor sequence = pack_speculative_prefill_rows(positions);
  at::Tensor draft_positions, draft_embeds;
  if (media) {
    // The draft reads each request's target embeddings shifted by one row,
    // its last row the embedding of its tail token. A middle chunk's tail is
    // its next prompt token; a media row's identity lies outside the
    // vocabulary and embeds to zero, as in the vocabulary-partitioned
    // embedding.
    draft_positions = qwen_multimodal_positions(at::cat(rope, 1), sequence);
    const at::Tensor tail_ids = at::cat(tails, 0);
    const at::Tensor outside = tail_ids.lt(0).logical_or(tail_ids.ge(config_.vocab_size));
    const at::Tensor tail_embeds =
        model_->embed_base_tokens(tail_ids.clamp(0, config_.vocab_size - 1))
            .masked_fill(outside.unsqueeze(1), 0);
    draft_embeds = eagle_rotate_embeddings(
        at::cat(embeds, 0), std::vector<std::int64_t>(lengths.begin(), lengths.end()),
        tail_embeds.to(embeds.front().scalar_type()));
  } else {
    draft_positions = text_positions(sequence);
  }
  if (std::getenv("QVAC_GRID_SPECULATIVE_TRACE") != nullptr) {
    const auto middle = std::count_if(requests.begin(), requests.end(),
                                     [](const auto &r) { return !r.seed; });
    write_trace("speculative_prefill_batch batch=" + std::to_string(requests.size()) +
                " tokens=" + std::to_string(total) + " unseeded=" + std::to_string(middle) +
                "\n");
  }
  const auto output = device_timer_ctx(runner_.device_timer(), "extend", [&] {
    return draft_runner().draft_prefill(
        at::cat(shifted, 0), draft_positions,
        pack_speculative_prefill_rows(hidden), slots, starts, lengths, draft_embeds);
  });
  const auto states = draft_runner().draft_step_state_rows();
  for (std::size_t row = 0; row < requests.size(); ++row) {
    const auto &r = requests[row];
    if (!r.seed)
      continue;
    SpeculativeStepState selected;
    for (const auto &rank : states)
      selected.push_back(rank.narrow(0, last_rows[row], 1));
    eagle_worker_->seed(r.state_slot, r.start + lengths[row], r.tail_token,
        {output.logits.narrow(0, row, 1), output.hidden_states.narrow(0, row, 1)},
        std::move(selected));
    model_->upload_ple_history(runner_.recurrent_state_slot(r.state_slot));
  }
}

std::int64_t QwenExecutableModel::max_speculative_step_batch() const {
  if (!draft_ || !runner_.state_pools().front()->speculative_reserved())
    return 0;
  return runner_.state_pools().front()->speculative_rows();
}

bool QwenExecutableModel::speculative_graph_can_run(std::int64_t batch) const {
  return speculative_cuda_graphs_ && graphs_ && batch > 0 &&
         batch <= graphs_->max_speculative_batch();
}

std::int64_t QwenExecutableModel::eagle_max_batch() const {
  return max_speculative_step_batch();
}
bool QwenExecutableModel::eagle_sequence_ready(std::int64_t slot) const {
  return draft_ && runner_.kv_sequence_active(slot) &&
         runner_.recurrent_state_active(slot);
}
std::int64_t
QwenExecutableModel::eagle_recurrent_slot(std::int64_t slot) const {
  return runner_.recurrent_state_slot(slot);
}
bool QwenExecutableModel::eagle_reserve(std::int64_t slot,
                                        std::int64_t length) {
  return runner_.reserve_kv_sequence(slot, length) &&
         draft_runner().reserve_draft_sequence(slot, length);
}
at::Tensor QwenExecutableModel::eagle_draft(const at::Tensor &seeds,
                                            const at::Tensor &bases,
                                            const at::Tensor &hidden,
                                            const at::Tensor &slots,
                                            const SpeculativeStepState &state,
                                            std::size_t num_draft_tokens,
                                            std::span<const std::int64_t>) {
  if (num_draft_tokens < 1 ||
      num_draft_tokens != static_cast<std::size_t>(speculative_verify_width() - 1))
    throw std::invalid_argument("draft width differs from reserved verify state");
  std::vector<at::Tensor> step_positions;
  for (std::size_t step = 0; step + 1 < num_draft_tokens; ++step)
    step_positions.push_back(step == 0 ? bases : bases + step);
  const at::Tensor positions = step_positions.empty()
                                  ? at::empty({0}, bases.options())
                                  : at::cat(step_positions);
  // Step-major rows: each step holds one row per request.
  const auto rank_positions = slot_positions(positions, slots, /*step_major=*/true);
  at::Tensor chain;
  if (const auto bucket = dp_graph_bucket(false, dp_step_ && dp_step_->can_run_draft_cuda_graph &&
                                                     dp_step_->can_run_decode_cuda_graph)) {
    chain = graphs_->execute_mtp_draft(seeds, rank_positions, hidden, slots,
                                       state, num_draft_tokens, *bucket);
  } else if (!dp_step_ && speculative_graph_can_run(slots.size(0))) {
    chain = graphs_->execute_mtp_draft(seeds, rank_positions, hidden, slots,
                                       state, num_draft_tokens);
  } else {
    const ModelCaptureMode mode;
    std::vector<ForwardBatch> batches;
    for (std::size_t step = 0; step + 1 < num_draft_tokens; ++step) {
      batches.push_back(speculative_forward_batch(ForwardMode::DECODE,
          rank_positions.narrow(1, step * slots.size(0), slots.size(0)),
          slots, runner_.devices()));
      draft_runner().draft_attention_backend(step, num_draft_tokens)
          .init_forward_metadata_out_graph(batches.back());
    }
    chain = speculative_draft_graph_output(seeds, rank_positions, hidden,
                                           slots, state, num_draft_tokens, batches);
  }
  const auto proposals = chain.view(
      {slots.size(0), static_cast<std::int64_t>(num_draft_tokens)});
  // Parity testing: force the rejection of draft column N (debug only).
  if (const char *reject_at =
          std::getenv("QVAC_GRID_SPECULATIVE_TEST_REJECT_AT")) {
    const std::int64_t index = std::stoll(reject_at);
    if (index >= 0 && index < proposals.size(1))
      proposals.select(1, index).add_(1).remainder_(config_.vocab_size);
  }

  return proposals;
}
at::Tensor
QwenExecutableModel::eagle_positions(const at::Tensor &positions) const {
  // Text layout; eagle_verify and eagle_extend add the requests' deltas.
  return text_positions(positions);
}
EagleForwardOutput QwenExecutableModel::eagle_verify(
    const at::Tensor &candidates, const at::Tensor &text_rows,
    const at::Tensor &slots, const at::Tensor &recurrent) {
  const at::Tensor positions = slot_positions(text_rows, slots);
  // Attention DP: this round's MLP-synchronized verify rows. An idle shard runs
  // its peers' exchanges (native attention, GDN and PLE run real rows only, as
  // in forward_dp).
  std::optional<ForwardBatch> sync;
  std::optional<QwenDpRows> rows;
  if (const auto bucket = dp_graph_bucket(true, dp_step_ && dp_step_->can_run_decode_cuda_graph)) {
    // Every shard replays the bucket of the largest shard (an idle one on
    // padding rows).
    if (slots.size(0) == 0) {
      graphs_->replay_idle_target_verify(*bucket);
      return {};
    }
    auto output = graphs_->execute_target_verify(candidates, positions, slots, recurrent, *bucket);
    return {output.logits, output.hidden_states, output.step_state};
  }
  if (dp_step_) {
    sync.emplace(qwen_dp_phase_batch(*dp_, *dp_step_, runner_.device(),
        ForwardMode::TARGET_VERIFY, speculative_verify_width(), false, slots.size(0)));
    rows.emplace(*sync, *dp_, sync->input_ids.size(0));
    if (slots.size(0) == 0) {
      model_->forward_idle(*rows);
      const auto options = at::TensorOptions().device(runner_.device());
      return {at::empty({0, config_.vocab_size}, options.dtype(at::kFloat)),
              at::empty({0, config_.hc_count * config_.hidden_size}, options.dtype(at::kBFloat16)),
              {}};
    }
  } else if (speculative_graph_can_run(slots.size(0))) {
    auto output = graphs_->execute_target_verify(candidates, positions, slots, recurrent);
    return {output.logits, output.hidden_states, output.step_state};
  }
  if (!target_verify_prepared_)
    prepare_target_verify_graph(speculative_verify_width());
  const auto prepared = prepare_target_verify_ple_context(recurrent);
  const ModelCaptureMode mode;
  auto batch = speculative_forward_batch(ForwardMode::TARGET_VERIFY,
                                         positions, slots, runner_.devices());
  auto& backend = *runner_.attention_backend();
  backend.init_forward_metadata_out_graph(batch);
  backend.init_forward_metadata_in_graph(batch);
  auto output = target_verify_output_prepared(candidates, positions, slots,
                                               prepared, recurrent, batch,
                                               rows ? &*rows : nullptr);
  return {std::move(output.logits), std::move(output.hidden_states), {}};
}
EagleForwardOutput QwenExecutableModel::eagle_extend(
    const at::Tensor &predicts, const at::Tensor &text_rows,
    const at::Tensor &hidden, const at::Tensor &slots,
    const at::Tensor &select_index) {
  const at::Tensor positions = slot_positions(text_rows, slots);
  if (const auto bucket = dp_graph_bucket(false, dp_step_ && dp_step_->can_run_decode_cuda_graph)) {
    auto output = graphs_->execute_mtp_extend(predicts, positions, hidden, slots, select_index,
                                              *bucket);
    return {output.logits, output.hidden_states, output.step_state};
  }
  if (!dp_step_ && speculative_graph_can_run(slots.size(0))) {
    auto output = graphs_->execute_mtp_extend(predicts, positions, hidden, slots, select_index);
    return {output.logits, output.hidden_states, output.step_state};
  }
  const ModelCaptureMode mode;
  auto batch = speculative_forward_batch(ForwardMode::DRAFT_EXTEND_V2,
                                         positions, slots, runner_.devices());
  draft_runner().draft_extend_attention_backend().init_forward_metadata_out_graph(batch);
  auto output = speculative_extend_graph_output(predicts, positions, hidden,
                                                slots, select_index, batch);
  return {std::move(output.logits), std::move(output.hidden_states),
          speculative_step_state_rows()};
}
void QwenExecutableModel::eagle_commit_device(const SpeculativeStep &step,
                                              const at::Tensor &recurrent_index,
                                              const at::Tensor &recurrent_long,
                                              const at::Tensor &candidates,
                                              const at::Tensor &accepted_steps,
                                              const at::Tensor &accept_lens,
                                              const at::Tensor &bases, const at::Tensor&) {
  const auto batch = candidates.size(0);
  const auto kVerifyWidth = candidates.size(1);
  const auto &track_slots = step.track_slots;
  const auto track_interval = step.track_interval;
  const auto host_int = at::TensorOptions().dtype(at::kInt);
  at::Tensor track_index, track_steps;
  if (!track_slots.empty()) {
    // The interval-crossing step (_fused_commit_track_indices_kernel over
    // the chain's accept index) goes to each row's track slot; -1 rows are
    // skipped by the masked commits.
    const auto int_device =
        at::TensorOptions().device(runner_.device()).dtype(at::kInt);
    const at::Tensor accept_index =
        (at::arange(batch, int_device) * kVerifyWidth).unsqueeze(1) +
        at::arange(kVerifyWidth, int_device).unsqueeze(0);
    const VerifyCommitSteps commit = verify_commit_steps(
        qwen_package_kernels(runner_.device().index()), accept_index,
        accept_lens.to(at::kInt), bases, kVerifyWidth, track_interval);
    track_index =
        at::tensor(
            std::vector<std::int64_t>(track_slots.begin(), track_slots.end()),
            host_int)
            .to(runner_.device(), /*non_blocking=*/true);
    track_steps = commit.track.to(at::kInt);
  }
  // Commit: each request's state after step accept_len - 1 (the accepted
  // draft count) goes into its slot and, when tracking, the interval-crossing
  // step into its track slot; then advance the device state the next step
  // reads.
  for (std::size_t rank = 0; rank < runner_.state_pools().size(); ++rank) {
    const at::Device rank_device(at::kCUDA, runner_.devices()[rank]);
    const bool track = track_index.defined();
    commit_speculative_states(*runner_.state_pools()[rank],
                              recurrent_index.to(rank_device, true),
                              accepted_steps.to(rank_device, true),
                              track ? track_index.to(rank_device, true) : at::Tensor(),
                              track ? track_steps.to(rank_device, true) : at::Tensor());
  }
  model_->advance_ple_history_device(recurrent_long, candidates, accept_lens);
}
void QwenExecutableModel::eagle_commit_host(
    const SpeculativeStep &step, std::size_t row, std::int64_t previous_length,
    std::int64_t commit, std::int64_t keep,
    std::span<const std::int64_t> verified) {
  const auto state_slot = step.state_slots[row];
  const auto *verified_row = verified.data();
  if (!step.track_slots.empty()) {
    const std::int64_t interval = step.track_interval;
    const std::int64_t pre = previous_length;
    const std::int64_t post = pre + commit;
    if (pre / interval != post / interval)
      track_ple_history(
          step.recurrent_slots[row], step.track_slots[row],
          std::span<const std::int64_t>(
              verified_row,
              static_cast<std::size_t>(post / interval * interval - pre)));
  }
  model_->advance_ple_history(
      step.recurrent_slots[row],
      std::span<const std::int64_t>(verified_row,
                                    static_cast<std::size_t>(commit)));
  runner_.truncate_kv_sequence(state_slot, keep);
  draft_runner().truncate_draft_sequence(state_slot, keep);
  model_->prepare_sequence(state_slot, previous_length + commit,
                           step.recurrent_slots[row]);
}
void QwenExecutableModel::eagle_set_dp_step(const SpeculativeDpStep* step) {
  if (step && !eagle_supports_dp())
    throw std::logic_error("Qwen4Exp speculative DP step without attention DP");
  dp_step_ = step;
  draft_runner().set_draft_dp_step(step);
}

void QwenExecutableModel::eagle_idle(std::size_t drafts) {
  const auto width = speculative_verify_width();
  if (!dp_step_ || drafts + 1 != static_cast<std::size_t>(width))
    throw std::logic_error("idle draft requires a synchronized fixed-width round");
  // On an IDLE batch the draft's steps - 1 forwards, the target verify and the
  // draft extend join their peers' exchanges, on the peers' captured bucket
  // (padding rows) when the round votes for graphs.
  if (const auto bucket = dp_graph_bucket(false, dp_step_->can_run_draft_cuda_graph &&
                                                     dp_step_->can_run_decode_cuda_graph)) {
    if (drafts > 1) graphs_->replay_idle_mtp_draft(*bucket);
  } else {
    for (std::size_t step = 0; step + 1 < drafts; ++step)
      draft_runner().draft_forward_idle(ForwardMode::DECODE, 1,
                                        draft_runner().draft_attention_backend(step, drafts));
  }
  const auto options = at::TensorOptions().device(runner_.device());
  const auto empty = at::empty({0}, options.dtype(at::kLong));
  (void)eagle_verify(empty, at::empty({kQwenPositionRows, 0}, options.dtype(at::kLong)),
                     at::empty({0}, options.dtype(at::kInt)), at::empty({0}, options.dtype(at::kInt)));
  if (const auto bucket = dp_graph_bucket(false, dp_step_->can_run_decode_cuda_graph))
    graphs_->replay_idle_mtp_extend(*bucket);
  else
    draft_runner().draft_forward_idle(ForwardMode::DRAFT_EXTEND_V2, width,
                                      draft_runner().draft_extend_attention_backend());
}

std::optional<std::int64_t> QwenExecutableModel::dp_graph_bucket(bool verify, bool vote) const {
  if (!dp_step_ || !vote || !speculative_cuda_graphs_ || !graphs_) return std::nullopt;
  return graphs_->speculative_dp_bucket(
      *std::max_element(dp_step_->num_tokens.begin(), dp_step_->num_tokens.end()), verify);
}

void QwenExecutableModel::eagle_abort(std::int64_t slot) noexcept {
  try {
    draft_runner().end_kv_sequence(slot);
  } catch (...) {
  }
  draft_external_[static_cast<std::size_t>(slot)] = false;
}

std::optional<SpeculativeStep> QwenExecutableModel::launch_speculative_step(
    std::span<const std::int64_t> slots, std::size_t drafts,
    std::span<const std::int64_t> track_slots, std::int64_t interval,
    const SamplingBatchInfo *sampling, const std::function<void()> &grammar_barrier) {
  return eagle_worker_->launch(slots, drafts, track_slots, interval, sampling, grammar_barrier);
}

std::vector<SpeculativeModelOutput> QwenExecutableModel::peek_speculative_step(
    const SpeculativeStep &step, std::span<const SpeculativeDecodeRequest> requests) {
  return eagle_worker_->peek(step, requests);
}

void QwenExecutableModel::eagle_sync_acceptance(
    at::Tensor &predicts, at::Tensor &indices, at::Tensor &counts) {
  // SpecTpSync on get_dp_tp_group(): each attention-DP shard accepts its own
  // requests (the attention-TP group; TP at attention DP 1).
  if (auto group = runner_.attention_tp_group(); group && group->process_rank_mode()) {
    group->broadcast(predicts, 0);
    group->broadcast(indices, 0);
    group->broadcast(counts, 0);
  }
}

std::vector<SpeculativeModelOutput> QwenExecutableModel::collect_speculative_step(
    const SpeculativeStep &step, std::span<const SpeculativeDecodeRequest> requests) {
  return eagle_worker_->collect(step, requests);
}

std::int64_t QwenExecutableModel::max_decode_step_batch() const {
  if (!graphs_)
    return 0;
  return graphs_->max_speculative_batch();
}

std::optional<DecodeStep>
QwenExecutableModel::launch_decode_step(std::span<const std::int64_t> slots,
    std::span<const std::int64_t> positions,std::span<const std::int64_t> seeds,
    std::span<const std::int64_t> tracks,const SamplingBatchInfo* sampling,
    const DecodeInput* input, const ScheduleBatch* mlp_sync) {
  if (mlp_sync && !dp_)
    throw std::invalid_argument("an MLP-synchronized decode step requires attention DP");
  // Under attention DP the synchronized step is committed: the global vote
  // picks graph or eager, and it launches or throws.
  if (!mlp_sync && static_cast<std::int64_t>(slots.size())>max_decode_step_batch())
    return std::nullopt;
  if (positions.size()!=slots.size() || seeds.size()!=slots.size() ||
      (!tracks.empty() && tracks.size()!=slots.size()))
    throw std::invalid_argument("invalid decode step");
  for (std::size_t i=0;i<slots.size();++i) {
    if (slots[i]<=0 || slots[i]>=runner_.state_slots() || positions[i]<0)
      throw std::invalid_argument("invalid row in decode step");
    try { runner_.ensure_kv_capacity(slots[i],positions[i]+1); }
    catch (const std::runtime_error&) {
      if (mlp_sync) throw;
      return std::nullopt;
    }
    if (seeds[i]>=0) decode_host_input_[slots[i]]=seeds[i];
    // The device n-gram history continues from the host one.
    if (seeds[i]>=0 || input)
      model_->upload_ple_history(runner_.recurrent_state_slot(slots[i]));
  }
  auto step=runner_.decode_relay().launch(slots,positions,seeds,tracks,sampling,
      [this,slots,tracks](ForwardBatch& batch) {
        return device_timer_ctx(runner_.device_timer(),"decode",[&] {
          auto output=runner_.forward(batch);
          std::vector<std::int32_t> sources,targets;
          for (std::size_t i=0;i<tracks.size();++i) {
            if (tracks[i]<0) continue;
            sources.push_back(static_cast<std::int32_t>(runner_.recurrent_state_slot(slots[i])));
            targets.push_back(static_cast<std::int32_t>(tracks[i]));
          }
          if (!sources.empty())
            for (std::size_t rank=0;rank<runner_.state_pools().size();++rank) {
              const at::Device device(at::kCUDA,runner_.devices()[rank]);
              runner_.state_pools()[rank]->copy_device_slots(host_tensor(sources,at::kInt,device),
                                                           host_tensor(targets,at::kInt,device),
                                                           /*disjoint=*/true);
            }
          return output;
        });
      },input,mlp_sync);
  return step;
}
void QwenExecutableModel::sample_decode_step(DecodeStep& step,const SamplingBatchInfo& sampling) {
  runner_.decode_relay().sample(step,sampling);
}

std::vector<SampledToken> QwenExecutableModel::collect_decode_step(DecodeStep &step) {
  std::vector<SampledToken> sampled = runner_.decode_relay().collect(step);
  std::vector<std::int64_t> result;
  result.reserve(sampled.size());
  for (const SampledToken &token : sampled)
    result.push_back(static_cast<std::int64_t>(token.token_id));
  // The host n-gram history follows the device one: it consumes the step's
  // input token (prepare_embedding would have in a synchronous step), and the
  // step's output is the next step's input.
  for (std::size_t row = 0; row < step.state_slots.size(); ++row) {
    const std::size_t slot = static_cast<std::size_t>(step.state_slots[row]);
    const std::int64_t consumed = step.input
        ? step.input->host_token_ids.at(row).const_data_ptr<std::int64_t>()[0]
        : decode_host_input_[slot];
    decode_host_input_[slot] = result[row];
    if (consumed < 0 || !runner_.recurrent_state_active(step.state_slots[row]))
      continue;  // released since launch (finished in overlap)
    const std::int64_t recurrent = runner_.recurrent_state_slot(step.state_slots[row]);
    if (!step.track_slots.empty() && step.track_slots[row] >= 0)
      track_ple_history(recurrent, step.track_slots[row],
                        std::span<const std::int64_t>(&consumed, 1));
    model_->advance_ple_history(
        recurrent, std::span<const std::int64_t>(&consumed, 1));
    // The graph advanced the device state; bring the model's host view of
    // the sequence (QSA lengths) to the committed length, as a speculative
    // collection does.
    model_->prepare_sequence(step.state_slots[row], step.positions[row] + 1,
                                    recurrent);
  }
  return sampled;
}

std::vector<SpeculativeModelOutput> QwenExecutableModel::speculative_decode_greedy_batch(
    std::span<const SpeculativeDecodeRequest> requests, std::size_t drafts,
    std::span<const std::int64_t> track_slots, std::int64_t interval) {
  // Non-overlap scheduling still runs one whole batch, without grouping.
  std::vector<std::int64_t> slots;
  for (const auto& request : requests) slots.push_back(request.state_slot);
  auto step = eagle_worker_->launch(slots, drafts, track_slots, interval);
  if (!step) return std::vector<SpeculativeModelOutput>(
      requests.size(), SpeculativeModelOutput{{}, 0, false, false, true});
  return eagle_worker_->collect(*step, requests);
}

at::Tensor QwenExecutableModel::prefill_logits(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &state_indices,
    const at::Tensor &supplied_recurrent_state_indices) {
  runner_.ensure_kv_capacity(state_indices, qwen_sequence_positions(positions));
  const at::Tensor recurrent = supplied_recurrent_state_indices.defined()
                                   ? supplied_recurrent_state_indices
                                   : runner_.recurrent_state_indices(state_indices);
  return model_->prefill_logits(token_ids, positions, state_indices, recurrent);
}

void QwenExecutableModel::advance_prefill(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &state_indices,
    const at::Tensor &supplied_recurrent_state_indices) {
  runner_.ensure_kv_capacity(state_indices, qwen_sequence_positions(positions));
  const at::Tensor recurrent = supplied_recurrent_state_indices.defined()
                                   ? supplied_recurrent_state_indices
                                   : runner_.recurrent_state_indices(state_indices);
  model_->advance_prefill(token_ids, positions, state_indices, recurrent);
}

at::Tensor
QwenExecutableModel::decode_logits(const at::Tensor &token_ids,
                           const at::Tensor &positions,
                           const at::Tensor &state_indices,
                           const at::Tensor &supplied_recurrent_state_indices) {
  runner_.ensure_kv_capacity(state_indices, qwen_sequence_positions(positions));
  const at::Tensor recurrent = supplied_recurrent_state_indices.defined()
                                   ? supplied_recurrent_state_indices
                                   : runner_.recurrent_state_indices(state_indices);
  return model_->decode_logits(token_ids, positions, state_indices, recurrent);
}

void QwenExecutableModel::advance(const at::Tensor &token_ids,
                          const at::Tensor &positions,
                          const at::Tensor &state_indices,
                          const at::Tensor &supplied_recurrent_state_indices) {
  runner_.ensure_kv_capacity(state_indices, qwen_sequence_positions(positions));
  const at::Tensor recurrent = supplied_recurrent_state_indices.defined()
                                   ? supplied_recurrent_state_indices
                                   : runner_.recurrent_state_indices(state_indices);
  model_->advance(token_ids, positions, state_indices, recurrent);
}

at::Tensor QwenExecutableModel::prepare_decode_ple(const at::Tensor &token_ids,
                                           const at::Tensor &state_indices) {
  return model_->prepare_decode_ple(token_ids,
                                    runner_.recurrent_state_indices(state_indices));
}

at::Tensor QwenExecutableModel::prepare_decode_ple_recurrent(
    const at::Tensor &token_ids, const at::Tensor &recurrent_state_indices) {
  return model_->prepare_decode_ple(token_ids, recurrent_state_indices);
}

at::Tensor QwenExecutableModel::prepare_decode_ple_device(
    const at::Tensor &token_ids, const at::Tensor &recurrent_state_indices) {
  return model_->prepare_decode_ple_device(token_ids,
                                                  recurrent_state_indices);
}

at::Tensor QwenExecutableModel::prepare_target_verify_ple_context(
    const at::Tensor &recurrent_state_index) {
  return model_->target_verify_ple_context(
      recurrent_state_index.to(at::kLong));
}

at::Tensor QwenExecutableModel::decode_graph_recurrent_state_indices(
    const at::Tensor &state_indices) const {
  return runner_.recurrent_state_indices(state_indices);
}

at::Tensor QwenExecutableModel::prepare_decode_ple_token(std::int64_t token_id,
                                                 std::int64_t state_slot) {
  return model_->prepare_decode_ple_token(token_id,
                                          runner_.recurrent_state_slot(state_slot));
}

at::Tensor QwenExecutableModel::decode_greedy_prepared(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &state_indices, const at::Tensor &prepared_ple_embedding,
    const at::Tensor &supplied_recurrent_state_indices) {
  runner_.ensure_kv_capacity(state_indices, qwen_sequence_positions(positions));
  const at::Tensor recurrent = supplied_recurrent_state_indices.defined()
                                   ? supplied_recurrent_state_indices
                                   : runner_.recurrent_state_indices(state_indices);
  return model_->decode_greedy_prepared(token_ids, positions, state_indices,
                                        prepared_ple_embedding, recurrent);
}

at::Tensor QwenExecutableModel::decode_logits_prepared(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &state_indices, const at::Tensor &prepared_ple_embedding,
    const at::Tensor &supplied_recurrent_state_indices, ForwardBatch* attention_batch,
    const QwenDpRows* dp) {
  runner_.ensure_kv_capacity(state_indices, qwen_sequence_positions(positions));
  const at::Tensor recurrent = supplied_recurrent_state_indices.defined()
                                   ? supplied_recurrent_state_indices
                                   : runner_.recurrent_state_indices(state_indices);
  return model_->decode_logits_prepared(token_ids, positions, state_indices,
                                        prepared_ple_embedding, recurrent, attention_batch, dp);
}

QwenTextModelOutput QwenExecutableModel::target_verify_output_prepared(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &state_indices, const at::Tensor &prepared_ple_embedding,
    const at::Tensor &recurrent_state_indices,
    ForwardBatch& attention_batch, const QwenDpRows* dp) {
  const std::int64_t width = speculative_verify_width();
  const std::int64_t requests =
      state_indices.dim() == 1 ? state_indices.size(0) : 0;
  if (width <= 1 || requests <= 0 || token_ids.dim() != 1 ||
      token_ids.size(0) != width * requests ||
      !qwen_valid_positions(positions, width * requests) ||
      recurrent_state_indices.sizes() != at::IntArrayRef({requests})) {
    throw std::invalid_argument("invalid target-verify graph tensors");
  }
  auto input = std::make_shared<QwenVerifyInput>();
  input->tokens = token_ids;
  input->positions = positions;
  input->slots = state_indices;
  input->ple = prepared_ple_embedding;
  input->recurrent = recurrent_state_indices;
  input->attention = &attention_batch;
  input->dp = dp;
  ForwardBatch dispatch;
  dispatch.forward_mode = ForwardMode::TARGET_VERIFY;
  dispatch.spec_info = std::move(input);
  dispatch.forward_metadata_ready = true;
  auto output = runner_.forward_prepared(dispatch);
  return {std::move(output.logits_output.next_token_logits),
          std::move(output.logits_output.hidden_states)};
}

std::int64_t QwenExecutableModel::speculative_verify_width() const {
  return draft_ || external_draft() ? runner_.state_pools().front()->speculative_steps() : 1;
}

void QwenExecutableModel::prepare_target_verify_graph(std::int64_t token_width) {
  if (token_width != speculative_verify_width())
    throw std::invalid_argument("graph verify width differs from reserved state");
  model_->prepare_target_verify_graph(
      token_width, runner_.state_pools().front()->speculative_reserved()
                       ? runner_.state_pools().front()->speculative_rows()
                       : 1);
  target_verify_prepared_ = true;
}

at::Tensor QwenExecutableModel::speculative_draft_graph_output(
    const at::Tensor &seed_token, const at::Tensor &positions,
    const at::Tensor &target_hidden_states, const at::Tensor &state_index,
    const SpeculativeStepState &seed_step_state,
    std::size_t num_draft_tokens, std::span<ForwardBatch> attention_batches) {
  if (!draft_)
    throw std::logic_error("MTP graph requested without a draft model");
  return draft_runner().draft_chain(
      seed_token, positions, target_hidden_states, state_index,
      seed_step_state, num_draft_tokens, attention_batches);
}

SpeculativeDraftOutput QwenExecutableModel::speculative_extend_graph_output(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &target_hidden_states, const at::Tensor &state_index,
    const at::Tensor &select_index, ForwardBatch& attention_batch) {
  if (!draft_)
    throw std::logic_error("MTP graph requested without a draft model");
  return draft_runner().draft_extend(
      token_ids, positions, target_hidden_states, state_index, select_index, attention_batch);
}

SpeculativeStepState QwenExecutableModel::speculative_step_state_rows() const {
  if (!draft_)
    throw std::logic_error("MTP step state requested without a draft model");
  return draft_runner().draft_step_state_rows();
}

} // namespace qvac_grid
