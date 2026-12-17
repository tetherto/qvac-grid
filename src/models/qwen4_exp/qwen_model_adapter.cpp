#include "qvac_grid/models/qwen4_exp/qwen_model_adapter.h"
#include "qvac_grid/model_executor/decode_graph_schedule.h"

#include "qvac_grid/model_executor/generation_runtime.h"
#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/managers/scheduler_options.h"
#include "qvac_grid/utils/process_environment.h"
#include "qvac_grid/models/qwen4_exp/qwen_artifact_package.h"
#include "qvac_grid/models/qwen4_exp/qwen_generation.h"
#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"
#include "qvac_grid/models/qwen4_exp/qwen_rank_worker.h"
#include "qvac_grid/sampling/sampling_backend.h"
#include "qvac_grid/model_executor/memory_defaults.h"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid {

std::uint32_t qwen_speculative_steps(
    const ModelRuntimeContext& context, std::int64_t indexer_compress_ratio) {
  if (context.speculative_algorithm.empty() || context.speculative_algorithm == "none") {
    if (context.speculative_num_steps || context.speculative_num_draft_tokens ||
        context.speculative_eagle_topk)
      throw std::invalid_argument("Qwen4Exp speculative parameters require EAGLE/NEXTN");
    return 0;
  }
  if (context.speculative_algorithm == "DFLASH") {
    // Native-only DFLASH target: an external block draft, no MTP steps.
    // The block is one QSA verify, bounded like NEXTN's verify width.
    if (context.speculative_num_draft_tokens > indexer_compress_ratio)
      throw std::invalid_argument("Qwen4Exp DFLASH --speculative-num-draft-tokens exceeds "
                                  "the checkpoint indexer_compress_ratio");
    return 0;
  }
  if (context.speculative_algorithm != "EAGLE")
    throw std::invalid_argument("Qwen4Exp supports EAGLE/NEXTN, not --speculative-algorithm " +
                                context.speculative_algorithm);
  if (context.speculative_eagle_topk != 1)
    throw std::invalid_argument("Qwen4Exp requires --speculative-eagle-topk 1");
  const std::int64_t steps = context.speculative_num_steps;
  const std::int64_t tokens = context.speculative_num_draft_tokens;
  if (steps < 1 || tokens != steps + 1)
    throw std::invalid_argument("Qwen4Exp requires --speculative-num-draft-tokens = "
                                "--speculative-num-steps + 1 (including the root)");
  if (tokens > indexer_compress_ratio)
    throw std::invalid_argument("Qwen4Exp --speculative-num-draft-tokens exceeds "
                                "the checkpoint indexer_compress_ratio");
  return context.speculative_num_steps;
}

namespace {

LinearAttnBackendOptions linear_attention_options(const RuntimeBackendArgs& args) {
  const auto explicit_name = [](const std::string& name) {
    return name == "auto" ? std::string() : name;
  };
  const auto base = explicit_name(args.linear_attn_backend);
  return {base.empty() ? "triton" : base,
          explicit_name(args.linear_attn_decode_backend),
          explicit_name(args.linear_attn_prefill_backend),
          explicit_name(args.linear_attn_verify_backend)};
}

std::string required_runtime_artifact(const char *name) {
  const char *value = std::getenv(name);
  if (value == nullptr || *value == '\0') {
    throw std::runtime_error(std::string("missing runtime artifact: ") + name);
  }
  return value;
}

std::string optional_runtime_artifact(const char *name) {
  const char *value = std::getenv(name);
  return value == nullptr ? std::string() : std::string(value);
}

QwenKernelArtifacts runtime_artifacts_from_environment() {
  // Production serving is registry/manifest strict. Standalone component
  // tests instantiate QwenGeneration directly and may omit these variables.
  (void)required_runtime_artifact("QVAC_GRID_MODEL_REGISTRY");
  (void)required_runtime_artifact("QVAC_GRID_KERNEL_MANIFEST");
  (void)required_runtime_artifact("QVAC_GRID_HYPERCONNECTION_OPS");
  QwenKernelArtifacts artifacts;
  artifacts.common_ops = required_runtime_artifact("QVAC_GRID_COMMON_OPS");
  artifacts.qsa_indexer_module =
      required_runtime_artifact("QVAC_GRID_QSA_INDEXER_MODULE");
  artifacts.flash_attention_ops =
      optional_runtime_artifact("QVAC_GRID_FLASH_ATTN_OPS");
  artifacts.trtllm_communication_module =
      optional_runtime_artifact("QVAC_GRID_FLASHINFER_TRTLLM_COMM");
  return artifacts;
}

class QwenGenerationRuntime final : public GenerationRuntime {
public:
  // `devices` are the coordinator's rank devices (ParallelConfig).
  explicit QwenGenerationRuntime(
      const std::filesystem::path &model_directory,
      std::vector<int> devices,
      std::int64_t max_sequence_length,
      bool deterministic_inference, std::optional<std::uint64_t> random_seed,
      std::string sampling_backend, ScheduleArguments schedule,
      double mamba_full_memory_ratio, bool enable_torch_symm_mem,
      std::optional<std::size_t> requested_max_running_requests,
      std::shared_ptr<const ServerArgs> server_args)
      : generation_(model_directory,
                    runtime_artifacts_from_environment(),
                    std::move(devices), max_sequence_length, 0,
                    deterministic_inference, random_seed, std::move(sampling_backend),
                    schedule, mamba_full_memory_ratio, enable_torch_symm_mem,
                    requested_max_running_requests, std::move(server_args)) {}

  [[nodiscard]] GenerationResult
  generate(std::string_view prompt, std::uint32_t max_new_tokens,
           SamplingParameters sampling = {}) override {
    return generation_.generate(prompt, max_new_tokens, sampling);
  }

  [[nodiscard]] RequestId
  submit_token_ids(GenerationRequest request) override {
    return generation_.submit_token_ids(std::move(request));
  }

  [[nodiscard]] std::vector<RequestId>
  submit_token_ids_batch(std::vector<GenerationRequest> requests) override {
    return generation_.submit_token_ids_batch(std::move(requests));
  }
  [[nodiscard]] bool cancel(std::string_view request_id) override {
    return generation_.cancel(request_id);
  }
  std::vector<LoadSnapshot> get_loads() const override { return generation_.get_loads(); }
  std::string prometheus_metrics() const override { return generation_.prometheus_metrics(); }
  void abort_request(std::string_view rid, bool abort_all) override {
    generation_.abort_request(rid, abort_all);
  }

  [[nodiscard]] std::optional<GenerationEvent>
  wait_event(std::chrono::milliseconds timeout) override {
    return generation_.wait_event(timeout);
  }

  [[nodiscard]] GenerationResult wait(std::string_view request_id) override {
    return generation_.wait(request_id);
  }

  [[nodiscard]] std::vector<GenerationResult>
  generate_batch(std::vector<GenerationRequest> requests) override {
    return generation_.generate_batch(std::move(requests));
  }

  [[nodiscard]] bool evaluates_stop_strings() const noexcept override { return true; }
  [[nodiscard]] bool supports_prefill_only() const noexcept override { return true; }
  [[nodiscard]] bool supports_input_logprobs() const noexcept override {
    return generation_.supports_input_logprobs();
  }
  void publish_resolved_server_args(ServerArgs& args) const override {
    generation_.publish_resolved_server_args(args);
  }
  [[nodiscard]] std::optional<FlushCacheResult> flush_cache(double timeout_s) override {
    return generation_.flush_cache(timeout_s);
  }

private:
  QwenGeneration generation_;
};

class QwenModelAdapter final : public ModelAdapter {
 public:
  [[nodiscard]] std::string_view architecture() const noexcept override {
    return "Qwen4ExpForConditionalGeneration";
  }
  [[nodiscard]] std::string_view runtime_factory_id() const noexcept override {
    return "qwen4_exp";
  }
  [[nodiscard]] bool has_draft_model() const noexcept override { return true; }
  [[nodiscard]] bool supports_eagle_draft() const noexcept override { return true; }
  [[nodiscard]] bool supports_fused_hc_kernels() const noexcept override { return true; }
  [[nodiscard]] bool supports_split_k_qsa_decode() const noexcept override { return true; }
  [[nodiscard]] bool supports_torch_symm_mem() const noexcept override { return true; }
  // QSA/GDN, the token embedding and (with --enable-dp-lm-head) the LM head on
  // attention TP; PLE and MoE on TP.
  [[nodiscard]] bool supports_attention_data_parallel() const noexcept override { return true; }
  // NEXTN (EAGLE with the MTP draft in the target's layout). DFLASH and HiCache
  // under DP are not qualified.
  [[nodiscard]] bool supports_attention_data_parallel_speculation(
      const ServerArgs& args) const noexcept override {
    return args.speculative_algorithm == "EAGLE" && !args.enable_hierarchical_cache;
  }
  [[nodiscard]] bool sizes_kv_cache_from_memory() const noexcept override {
    return true;
  }
  // The target returns the DFlash2 draft's completed-layer captures
  // (QwenExecutableModel); the rank worker admits the validated envelope only.
  [[nodiscard]] bool supports_dflash_target() const noexcept override { return true; }
  // --language-model-only leaves the vision tower and image processor out.
  [[nodiscard]] bool supports_language_model_only() const noexcept override { return true; }
  // Supports the extra-buffer Mamba strategy; the model forces 64-token pages.
  [[nodiscard]] std::optional<MambaRadixCacheModel> mamba_radix_cache_model(
      const std::filesystem::path&, const RuntimeBackendArgs&) const override {
    return MambaRadixCacheModel{.supports_extra_buffer = true, .page_size = 64};
  }

  void validate_parallel_config(const ParallelConfig& parallel) const override {
    require_qwen_tensor_parallel_size(parallel.tp_size);
    parallel.validate_coordinator();
    if (parallel.ep_size != parallel.tp_size)
      throw std::invalid_argument(
          "Qwen4Exp requires --ep-size equal to --tp-size (MoE EP uses the TP group)");
  }

  void validate_checkpoint(const std::filesystem::path& model_directory,
                           const ParallelConfig& parallel,
                           std::int64_t max_sequence_length,
                           std::int64_t layer_limit) const override {
    validate_parallel_config(parallel);
    QwenModelConfig::from_model_directory(model_directory)
        .validate_runtime_compatibility(parallel.tp_size, max_sequence_length,
                                        layer_limit);
  }

  void validate_aot_package(const KernelManifest& manifest,
                            const ParallelConfig& parallel) const override {
    require_qwen_tensor_parallel_size(parallel.tp_size);
    if (manifest.format_version() < 4 ||
        !manifest.supports_architecture(architecture())) {
      throw std::runtime_error(
          "Qwen requires its format-4 AOT package");
    }
    manifest.validate_production_abi();
    require_qwen_package_tensor_parallel_size(manifest, parallel.tp_size);
  }

  // --enable-deterministic-inference is supported. Qwen4Exp's full attention
  // runs through the QSA backend whatever --attention-backend names; fa3 (the
  // SM90 default, and what the deterministic mode resolves to) is accepted as
  // that name only.
  void validate_backend_args(const RuntimeBackendArgs& args) const override {
    if (args.max_mamba_cache_size < 0)
      throw std::invalid_argument("--max-mamba-cache-size must be positive");
    if (args.mamba_full_memory_ratio < 0.0)
      throw std::invalid_argument(
          "--mamba-full-memory-ratio must be positive");
    // Qwen4Exp forces 64-token pages.
    if (args.page_size != 0 && args.page_size != 64)
      throw std::invalid_argument("--page-size " + std::to_string(args.page_size) +
                                  " is not supported by the native " + std::string(architecture()) +
                                  " runtime, which uses 64-token pages");
    if (args.mamba_track_interval < 0 || args.mamba_track_interval % 64 != 0)
      throw std::invalid_argument("--mamba-track-interval must be a positive multiple of 64");
    // The shared Sampler takes --random-seed and --sampling-backend.
    (void)resolve_sampling_backend(args.sampling_backend, args.enable_deterministic_inference);
    RuntimeBackendArgs rest = args;
    rest.enable_deterministic_inference = false;
    rest.random_seed.reset();
    rest.sampling_backend.clear();
    // The shared quantization method validates the checkpoint/backend pair;
    // the MTP draft's experts take --speculative-moe-runner-backend.
    for (std::string* runner : {&rest.moe_runner_backend, &rest.speculative_moe_runner_backend})
      if (*runner == "triton" || *runner == "flashinfer_cutlass" || *runner == "marlin" ||
          *runner == "humming") runner->clear();
    if (rest.linear_attn_backend == "triton") rest.linear_attn_backend.clear();
    // --max-mamba-cache-size sizes the recurrent-state pool; the running
    // requests are capped by it.
    rest.max_mamba_cache_size = 0;
    rest.mamba_full_memory_ratio = 0.0;
    rest.page_size = 0;
    rest.mamba_track_interval = 0;
    rest.mamba_scheduler_strategy.clear();
    rest.mamba_radix_cache_strategy.clear();
    if (rest.attention_backend == "fa3") rest.attention_backend.clear();
    for (const auto& [flag, value] : {
        std::pair<const char*, std::string*>{"--linear-attn-backend", &rest.linear_attn_backend},
        {"--linear-attn-decode-backend", &rest.linear_attn_decode_backend},
        {"--linear-attn-prefill-backend", &rest.linear_attn_prefill_backend},
        {"--linear-attn-verify-backend", &rest.linear_attn_verify_backend}}) {
      if (!value->empty() && *value != "auto" && *value != "triton" && *value != "flashinfer")
        throw std::invalid_argument(std::string(flag) + " requires triton or flashinfer");
      value->clear();
    }
    validate_gdn_linear_attn_backends(
        resolve_linear_attn_backends(linear_attention_options(args)),
        args.enable_deterministic_inference);
    ModelAdapter::validate_backend_args(rest);
  }

  [[nodiscard]] std::unique_ptr<GenerationRuntime>
  create_generation_runtime(const ModelRuntimeContext& context) const override {
    const auto config = QwenModelConfig::from_model_directory(context.model_directory);
    (void)qwen_speculative_steps(context, config.indexer_compress_ratio);
    auto schedule = make_scheduler_engine_options(context, std::string(architecture())).schedule;
    if (context.memory_fraction_static > 0.0) {
      schedule.mem_fraction_static = context.memory_fraction_static;
    } else {
      const int device = context.parallel.local_devices.empty()
                             ? 0
                             : context.parallel.local_devices.front();
      const double gpu_mem = device_memory_capacity_mib(device);
      auto scheduler_args = make_scheduler_engine_options(context, std::string(architecture())).server_args;
      resolve_rank_scheduler_args(scheduler_args, gpu_mem);
      const auto chunked_prefill_size = scheduler_args.chunked_prefill_size;
      MemFractionInputs fraction;
      fraction.gpu_mem_mib = gpu_mem;
      fraction.activation_tokens = std::max<std::int64_t>(
          chunked_prefill_size > 0 ? chunked_prefill_size
                                   : schedule.max_prefill_tokens,
          2048);
      fraction.tp_size = context.parallel.tp_size;
      fraction.pp_size = context.parallel.pp_size;
      fraction.decode_graph_max_bs = decode_cuda_graph_reserve_bs(scheduler_args);
      fraction.attn_dp_size = context.parallel.attn_dp_size;
      fraction.dp_decode_graph_max_bs = scheduler_args.cuda_graph_max_bs;
      fraction.prefill_graph_buckets = static_cast<std::int64_t>(
          prefill_cuda_graph_bs(scheduler_args, false).size());
      if (!context.server_args || !context.server_args->language_model_only)
        fraction.vision = checkpoint_vision_tower_shape(context.model_directory);
      schedule.mem_fraction_static = default_mem_fraction_static(fraction);
    }
    auto server_args = std::make_shared<ServerArgs>(
        make_scheduler_engine_options(context, std::string(architecture())).server_args);
    const auto linear = linear_attention_options(context.backend);
    server_args->linear_attn_backend = linear.backend;
    server_args->linear_attn_decode_backend = linear.decode;
    server_args->linear_attn_prefill_backend = linear.prefill;
    server_args->linear_attn_verify_backend = linear.verify;
    return std::make_unique<QwenGenerationRuntime>(
        context.model_directory, context.parallel.local_devices,
        context.max_sequence_length, context.backend.enable_deterministic_inference,
        context.backend.random_seed, context.backend.sampling_backend, schedule,
        context.backend.mamba_full_memory_ratio > 0.0
            ? context.backend.mamba_full_memory_ratio
            : 0.9,
        context.enable_torch_symm_mem, context.requested_max_running_requests, std::move(server_args));
  }

  [[nodiscard]] std::int64_t default_tensor_parallel_size()
      const noexcept override {
    return 2;
  }
  // The legacy Qwen package is resolved by artifact file name per TP rank
  // (qwen_artifact_package.h) rather than by registry manifest id.
  [[nodiscard]] std::filesystem::path
  resolve_manifest(const std::filesystem::path& artifact_directory,
                   const ModelRegistryEntry&,
                   const ParallelConfig& parallel) const override {
    return resolve_qwen_artifact_package(
               artifact_directory,
               static_cast<std::size_t>(parallel.tp_size))
        .manifest;
  }
  void install_package(const std::filesystem::path& artifact_directory,
                       const std::filesystem::path&,
                       const std::filesystem::path&,
                       const ParallelConfig& parallel) const override {
    install_qwen_artifact_package(resolve_qwen_artifact_package(
        artifact_directory, static_cast<std::size_t>(parallel.tp_size)));
  }
  [[nodiscard]] RankWorkerFactory rank_worker_factory() const noexcept override {
    return &make_qwen_rank_worker;
  }
};

std::unique_ptr<ModelAdapter> construct() { return std::make_unique<QwenModelAdapter>(); }

}  // namespace

std::vector<ModelAdapterEntry> qwen_model_adapter_entries() {
  return {{"Qwen4ExpForConditionalGeneration", &construct}};
}

}  // namespace qvac_grid
