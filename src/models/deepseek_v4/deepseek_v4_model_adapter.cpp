#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_adapter.h"

#include "qvac_grid/model_executor/pool_configurator.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_cache_layout.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_rank_worker.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_weight_schema.h"
#include "qvac_grid/managers/scheduler_options.h"
#include "qvac_grid/sampling/sampling_backend.h"
#include "qvac_grid/entrypoints/server_args.h"

#include <chrono>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace qvac_grid {
namespace {

class DeepseekV4ModelAdapter final : public ModelAdapter {
 public:
  [[nodiscard]] std::string_view architecture() const noexcept override {
    return "DeepseekV4ForCausalLM";
  }
  [[nodiscard]] std::string_view runtime_factory_id() const noexcept override {
    return "deepseek_v4";
  }
  [[nodiscard]] bool has_draft_model() const noexcept override { return true; }
  [[nodiscard]] bool supports_torch_symm_mem() const noexcept override { return true; }
  // Compressed-KV attention keeps prefill graphs off unless a backend is
  // chosen.
  [[nodiscard]] bool prefill_cuda_graph_off_by_default() const noexcept override { return true; }
  [[nodiscard]] bool supports_attention_data_parallel() const noexcept override { return true; }
  // Native V4 breakable prefill graphs are attention-TP only
  // (DeepseekV4ExecutableModel::prefill_graph_init).
  [[nodiscard]] bool supports_attention_data_parallel_prefill_cuda_graph() const noexcept override {
    return false;
  }
  // DSparkWorkerV2 under attention DP; HiCache with DP speculation is not
  // qualified natively.
  [[nodiscard]] bool supports_attention_data_parallel_speculation(
      const ServerArgs& args) const noexcept override {
    return args.speculative_algorithm == "dspark" && !args.enable_hierarchical_cache;
  }
  [[nodiscard]] std::optional<std::string> attention_data_parallel_draft_rejection(
      const ServerArgs& args) const override {
    return deepseek_v4_dspark_draft_dp_rejection(args);
  }
  // No V4-specific DP+HiCache code: each attention shard owns its compressed
  // FULL+SWA host pools, radix tree and file storage.
  [[nodiscard]] bool supports_attention_data_parallel_hicache() const noexcept override {
    return true;
  }
  [[nodiscard]] bool sizes_kv_cache_from_memory() const noexcept override { return true; }
  [[nodiscard]] std::optional<std::uint32_t> default_max_running_requests()
      const noexcept override {
    return 256;
  }

  void validate_checkpoint(const std::filesystem::path& model_directory,
                           const ParallelConfig& parallel,
                           std::int64_t max_sequence_length,
                           std::int64_t layer_limit) const override {
    validate_parallel_config(parallel);
    const auto config =
        DeepseekV4ModelConfig::from_model_directory(model_directory);
    config.validate_runtime_compatibility(parallel.tp_size,
                                          max_sequence_length, layer_limit);
    DeepseekV4WeightSchema::from_model_directory(model_directory)
        .validate(config, model_directory);
  }

  void validate_aot_package(const KernelManifest& manifest,
                            const ParallelConfig& parallel) const override {
    if (manifest.format_version() < 4 ||
        !manifest.supports_architecture(architecture())) {
      throw std::runtime_error(
          "DeepSeek V4 requires a production-ABI AOT cache package");
    }
    if (!manifest.triton_runtime_compile())
      throw std::runtime_error(
          "DeepSeek kernel package " + manifest.manifest_id() +
          " does not compile its Triton kernels at run time");
    manifest.validate_production_abi();
    for (const auto& artifact : manifest.artifacts()) {
      if (artifact.sm_target != manifest.target() ||
          artifact.tensor_parallel_size != parallel.tp_size ||
          (artifact.architecture != "DeepseekV4ForCausalLM" &&
           artifact.architecture != "DeepseekV4ForCausalLMDSpark")) {
        throw std::runtime_error(
            "DeepSeek V4 AOT package contains a cross-topology artifact: " +
            artifact.file);
      }
      // Spec-built modules use the shared production ABI's source and
      // instantiation provenance, rather than Python cache directory keys.
    }
  }
  // The shared Sampler takes --random-seed and --sampling-backend;
  // deterministic inference is not supported.
  void validate_backend_args(const RuntimeBackendArgs& args) const override {
    (void)resolve_sampling_backend(args.sampling_backend, false);
    RuntimeBackendArgs rest = args;
    if (!args.moe_runner_backend.empty() && args.moe_runner_backend != "auto" &&
        args.moe_runner_backend != "marlin" && args.moe_runner_backend != "flashinfer_mxfp4")
      throw std::invalid_argument("DeepSeek MXFP4 supports --moe-runner-backend auto, marlin or flashinfer_mxfp4");
    rest.moe_runner_backend.clear();
    rest.random_seed.reset();
    rest.sampling_backend.clear();
    if (rest.linear_attn_backend == "triton") rest.linear_attn_backend.clear();
    // The Mamba default is inert for a model without Mamba layers.
    if (rest.mamba_track_interval == ServerArgs{}.mamba_track_interval)
      rest.mamba_track_interval = 0;
    ModelAdapter::validate_backend_args(rest);
  }
  bool supports_swa_full_tokens_ratio() const noexcept override { return true; }

  [[nodiscard]] std::unique_ptr<GenerationRuntime>
  create_generation_runtime(const ModelRuntimeContext& context) const override {
    if (!context.speculative_algorithm.empty() &&
        context.speculative_algorithm != "none" &&
        context.speculative_algorithm != "dspark") {
      throw std::invalid_argument(
          "--speculative-algorithm " + context.speculative_algorithm +
          " is not supported by the native DeepSeek V4 runtime");
    }
    const bool dspark = context.speculative_algorithm == "dspark";
    if (dspark != (context.speculative_num_draft_tokens != 0))
      throw std::invalid_argument("--speculative-algorithm dspark requires "
          "--speculative-num-draft-tokens, and draft tokens require dspark");
    const char* manifest_text = std::getenv("QVAC_GRID_KERNEL_MANIFEST");
    if (manifest_text == nullptr || *manifest_text == '\0')
      throw std::runtime_error("DeepSeek runtime has no selected AOT manifest");
    const DeepseekV4ModelConfig config =
        DeepseekV4ModelConfig::from_model_directory(context.model_directory);
    const std::int64_t page =
        DeepseekV4CacheLayout::from_config(
            config, config.dspark_block_size + 1)
            .page_size;

    auto engine = make_scheduler_engine_options(context, std::string(architecture()));
    ServerArgs& args = engine.server_args;
    args.manifest = manifest_text;
    // V4 (not V4.1) defaults the ratio to 0.1; setting it here makes it
    // explicit (ratio mode).
    if (!args.swa_full_tokens_ratio)
      args.swa_full_tokens_ratio = DSV4PoolConfigurator::kDefaultSwaFullTokensRatio;
    engine.request_id_prefix = "deepseek-v4";
    engine.initial_result.request_pool_capacity =
        context.max_running_requests;
    engine.initial_result.kv_page_size = page;
    engine.initial_result.kv_page_count =
        (context.max_total_tokens + page - 1) / page + 1;
    engine.startup_timeout = std::chrono::hours(1);
    return std::make_unique<SchedulerEngineRuntime>(std::move(engine));
  }

  [[nodiscard]] std::int64_t default_tensor_parallel_size()
      const noexcept override {
    return 4;
  }
  [[nodiscard]] RankWorkerFactory rank_worker_factory() const noexcept override {
    return &make_deepseek_v4_rank_worker;
  }
};

std::unique_ptr<ModelAdapter> construct() { return std::make_unique<DeepseekV4ModelAdapter>(); }

}  // namespace

std::optional<std::string> deepseek_v4_dspark_draft_dp_rejection(const ServerArgs& args) {
  if (args.speculative_algorithm != "dspark" || args.attn_dp_size <= 1 ||
      args.tp_size / args.attn_dp_size <= 1)
    return std::nullopt;
  return "DSpark + dp attention with a DeepSeek-V4 (MoE) draft requires attn_tp == 1 "
         "(set --dp-size == --tp). attn_tp > 1 corrupts the MoE-under-DP all-reduce.";
}

std::vector<ModelAdapterEntry> deepseek_v4_model_adapter_entries() {
  return {{"DeepseekV4ForCausalLM", &construct}, {"DeepseekV4ForCausalLMDSpark", &construct}};
}

}  // namespace qvac_grid
