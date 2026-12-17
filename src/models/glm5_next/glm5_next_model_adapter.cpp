#include "qvac_grid/models/glm5_next/glm5_next_model_adapter.h"
#include "qvac_grid/models/glm5_next/glm5_next_config.h"
#include "qvac_grid/models/glm5_next/glm5_next_runtime_config.h"
#include "qvac_grid/managers/scheduler_options.h"
#include "qvac_grid/models/glm5_next/glm5_next_tp_model_worker.h"
#include "qvac_grid/entrypoints/server_args.h"
#include <chrono>
#include <stdexcept>

namespace qvac_grid {
namespace {
class Glm5NextModelAdapter final : public ModelAdapter {
 public:
  std::string_view architecture() const noexcept override { return "Glm5NextForConditionalGeneration"; }
  std::string_view runtime_factory_id() const noexcept override { return "glm5_next"; }
  bool has_draft_model() const noexcept override { return false; }
  bool supports_linear_replayssm_spec() const noexcept override { return true; }
  bool supports_eagle_draft() const noexcept override { return true; }
  // An external block draft verifies on this target's DSA/KDA backend.
  bool supports_dflash_target() const noexcept override { return true; }
  bool derives_context_length() const noexcept override { return true; }
  bool sizes_kv_cache_from_memory() const noexcept override { return true; }
  RankWorkerFactory rank_worker_factory() const noexcept override { return &make_glm5_next_rank_worker; }
  bool supports_attention_backend_split() const noexcept override { return true; }
  bool supports_attention_data_parallel() const noexcept override { return true; }
  bool supports_attention_data_parallel_speculation(const ServerArgs& args) const noexcept override {
    // NEXTN, also with HiCache (each shard packs the draft MLA/index pool), and
    // the external DFLASH block draft (DFlashWorkerV2 on the attention-TP
    // group). HiCache exports no DFLASH draft pool.
    if (args.speculative_algorithm == "EAGLE") return true;
    return args.speculative_algorithm == "DFLASH" && !args.enable_hierarchical_cache;
  }
  bool supports_attention_data_parallel_hicache() const noexcept override { return true; }
  void apply_server_arg_overrides(ServerArgs& args) const override {
    // Each default yields to an explicit value.
    if (args.mamba_full_memory_ratio == 0) args.mamba_full_memory_ratio = 0.25;
    const auto strategy = requested_mamba_radix_cache_strategy(
        args.mamba_radix_cache_strategy, args.mamba_scheduler_strategy);
    if (strategy == "auto" && !args.disable_overlap_schedule && args.pp_size == 1 &&
        (args.linear_attn_backend.empty() || args.linear_attn_backend == "triton"))
      args.mamba_radix_cache_strategy = "extra_buffer_lazy";
  }
  void validate_backend_args(const RuntimeBackendArgs& args) const override {
    validate_glm5_next_backend_args(args);
  }
  // In _MAMBA_EXTRA_BUFFER_ARCHS; pages follow the checkpoint's index pool.
  std::optional<MambaRadixCacheModel> mamba_radix_cache_model(
      const std::filesystem::path& path, const RuntimeBackendArgs&) const override {
    return MambaRadixCacheModel{.supports_extra_buffer = true,
                                .page_size = glm5_next_page_size(Glm5NextConfig::from_model_directory(path))};
  }
  void validate_parallel_config(const ParallelConfig& parallel) const override {
    parallel.validate_coordinator();
    if (parallel.ep_size > 1 && parallel.attn_dp_size == 1)
      throw std::invalid_argument("GLM expert parallelism requires --enable-dp-attention");
  }
  void validate_checkpoint(const std::filesystem::path& path, const ParallelConfig& parallel,
                           std::int64_t context, std::int64_t layer_limit) const override {
    validate_parallel_config(parallel);
    if (parallel.pp_size != 1 || parallel.dp_size != 1 || parallel.cp_size != 1)
      throw std::invalid_argument("GLM has no pipeline, data or context parallel implementation");
    const auto config = Glm5NextConfig::from_model_directory(path);
    config.validate_tensor_parallel_size(parallel.tp_size);
    if (context > config.integer("max_position_embeddings") || layer_limit != 0)
      throw std::invalid_argument("GLM context exceeds checkpoint or unsupported layer limit");
  }
  void validate_aot_package(const KernelManifest& manifest, const ParallelConfig& parallel) const override {
    if (manifest.format_version() < 4 || !manifest.supports_architecture(architecture()) ||
        !manifest.triton_runtime_compile())
      throw std::invalid_argument("GLM requires a production-ABI package with runtime compilation");
    manifest.validate_production_abi();
    for (const auto& artifact : manifest.artifacts())
      if (!artifact.supports_tensor_parallel_size(parallel.tp_size) ||
          artifact.sm_target != manifest.target() || artifact.architecture != architecture())
        throw std::invalid_argument("GLM package contains a cross-topology artifact: " + artifact.file);
  }
  std::unique_ptr<GenerationRuntime> create_generation_runtime(const ModelRuntimeContext& context) const override {
    const auto config = Glm5NextConfig::from_model_directory(context.model_directory);
    auto options = glm5_next_scheduler_options(context, resolve_glm5_next_runtime_config(config, context));
    return std::make_unique<SchedulerEngineRuntime>(std::move(options));
  }
};
}  // namespace
SchedulerEngine::Options glm5_next_scheduler_options(const ModelRuntimeContext& context,
    const Glm5NextRuntimeConfig& resolved) {
  if (context.enable_mixed_chunk || context.schedule.enable_mixed_chunk)
    throw std::invalid_argument("GLM --enable-mixed-chunk is not yet supported");
  if (context.parallel.same_device_tp2_compatibility)
    throw std::invalid_argument("GLM requires one process and one device per TP rank");
  auto engine = make_scheduler_engine_options(context, "Glm5NextForConditionalGeneration");
  auto& args = engine.server_args;
  args.is_multimodal = true;
  args.context_length = resolved.context_length;
  args.page_size = resolved.page_size;
  // Preserve auto until the rank queries its selected device. The frontend's
  // CUDA-free geometry does not choose Hopper defaults for an SM10x rank.
  args.kv_cache_dtype = context.backend.kv_cache_dtype;
  args.attention_backend = "dsa";
  args.linear_attn_backend = "triton";
  args.mamba_ssm_dtype = "float32";
  args.max_mamba_cache_size = context.backend.max_mamba_cache_size;
  args.mamba_full_memory_ratio = context.backend.mamba_full_memory_ratio;
  args.mamba_track_interval = resolved.mamba_track_interval;
  engine.request_id_prefix = "glm5_next";
  engine.initial_result.request_pool_capacity = context.max_running_requests;
  engine.initial_result.kv_page_size = resolved.page_size;
  engine.initial_result.kv_page_count = context.max_total_tokens / resolved.page_size;
  engine.initial_result.mamba_state_capacity = context.backend.max_mamba_cache_size;
  engine.startup_timeout = std::chrono::hours(1);
  return engine;
}
std::vector<ModelAdapterEntry> glm5_next_model_adapter_entries() {
  return {{"Glm5NextForConditionalGeneration", []() -> std::unique_ptr<ModelAdapter> {
    return std::make_unique<Glm5NextModelAdapter>();
  }}};
}
}  // namespace qvac_grid
