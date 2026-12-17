#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_model_adapter.h"

#include "qvac_grid/managers/scheduler_options.h"
#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_config.h"
#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_executable_model.h"
#include "qvac_grid/entrypoints/server_args.h"

#include <chrono>
#include <stdexcept>

namespace qvac_grid {
namespace {

// GlmMoeDsaForCausalLM: MLA with DSA, dense and MoE layers, NEXTN.
class GlmMoeDsaModelAdapter final : public ModelAdapter {
 public:
  std::string_view architecture() const noexcept override { return "GlmMoeDsaForCausalLM"; }
  std::string_view runtime_factory_id() const noexcept override { return "glm_moe_dsa"; }
  // The NEXTN layer lives in the target checkpoint (no separate draft path);
  // the rank worker builds it for the shared EAGLE worker.
  bool has_draft_model() const noexcept override { return false; }
  bool supports_eagle_draft() const noexcept override { return true; }
  bool derives_context_length() const noexcept override { return true; }
  bool sizes_kv_cache_from_memory() const noexcept override { return true; }
  bool supports_attention_backend_split() const noexcept override { return true; }
  // --attn-dp-size: DSA attention per DP shard, dense/MoE TP with the DP
  // gather/reduce-scatter; NEXTN (EAGLE top-k 1) runs each
  // phase (draft chain, target verify, draft extend) on the synchronized
  // round, idle shards included. No HiCache.
  bool supports_attention_data_parallel() const noexcept override { return true; }
  bool supports_attention_data_parallel_speculation(const ServerArgs& args) const noexcept override {
    return args.speculative_algorithm == "EAGLE" && !args.enable_hierarchical_cache;
  }
  RankWorkerFactory rank_worker_factory() const noexcept override {
    return &make_glm_moe_dsa_rank_worker;
  }
  void validate_backend_args(const RuntimeBackendArgs& args) const override {
    validate_glm_moe_dsa_backend_args(args);
  }
  // --ep-size subdivides the TP group for the routed experts (ParallelTopology
  // checks it divides TP); the checkpoint check below takes the expert count.
  void validate_parallel_config(const ParallelConfig& parallel) const override {
    parallel.validate_coordinator();
  }
  void validate_checkpoint(const std::filesystem::path& path, const ParallelConfig& parallel,
                           std::int64_t context, std::int64_t layer_limit) const override {
    validate_parallel_config(parallel);
    if (parallel.pp_size != 1 || parallel.dp_size != 1 || parallel.cp_size != 1)
      throw std::invalid_argument("GlmMoeDsaForCausalLM supports tensor parallelism only");
    if (layer_limit != 0)
      throw std::invalid_argument("GlmMoeDsaForCausalLM does not support layer limits");
    const auto config = GlmMoeDsaConfig::from_model_directory(path);
    config.validate_tensor_parallel_size(parallel.tp_size);
    if (config.n_routed_experts % parallel.ep_size)
      throw std::invalid_argument("GlmMoeDsaForCausalLM routed expert count must be divisible by --ep-size");
    if (context > config.max_position_embeddings)
      throw std::invalid_argument("GlmMoeDsaForCausalLM context exceeds max_position_embeddings");
  }
  // Architecture-agnostic package envelope: the package's own target and
  // TP coverage decide, never a hard-coded GPU architecture.
  void validate_aot_package(const KernelManifest& manifest, const ParallelConfig& parallel) const override {
    if (manifest.format_version() < 4 || !manifest.supports_architecture(architecture()) ||
        !manifest.triton_runtime_compile())
      throw std::invalid_argument(
          "GlmMoeDsaForCausalLM requires a production-ABI package with runtime compilation; " +
          manifest.manifest_id() + " is not one");
    manifest.validate_production_abi();
    for (const auto& artifact : manifest.artifacts())
      if (!artifact.supports_tensor_parallel_size(parallel.tp_size) ||
          artifact.sm_target != manifest.target() || artifact.architecture != architecture())
        throw std::invalid_argument("GlmMoeDsaForCausalLM package " + manifest.manifest_id() +
            " does not cover --tp-size " + std::to_string(parallel.tp_size) + ": " + artifact.file);
  }
  std::unique_ptr<GenerationRuntime> create_generation_runtime(
      const ModelRuntimeContext& context) const override {
    const auto config = GlmMoeDsaConfig::from_model_directory(context.model_directory);
    const auto resolved = resolve_glm_moe_dsa_runtime_config(config, context);
    if (context.enable_mixed_chunk || context.schedule.enable_mixed_chunk)
      throw std::invalid_argument("GlmMoeDsaForCausalLM --enable-mixed-chunk is not implemented");
    if (context.parallel.same_device_tp2_compatibility)
      throw std::invalid_argument("GlmMoeDsaForCausalLM requires one process and one device per TP rank");
    auto engine = make_scheduler_engine_options(context, std::string(architecture()));
    auto& args = engine.server_args;
    args.context_length = resolved.context_length;
    args.page_size = resolved.page_size;
    // Keep auto: each rank resolves the KV dtype from its own device.
    args.kv_cache_dtype = context.backend.kv_cache_dtype;
    args.attention_backend = resolved.attention_backend;
    engine.request_id_prefix = "glm_moe_dsa";
    engine.initial_result.request_pool_capacity = context.max_running_requests;
    engine.initial_result.kv_page_size = resolved.page_size;
    engine.initial_result.kv_page_count = context.max_total_tokens / resolved.page_size;
    engine.startup_timeout = std::chrono::hours(1);
    return std::make_unique<SchedulerEngineRuntime>(std::move(engine));
  }
};

}  // namespace

std::vector<ModelAdapterEntry> glm_moe_dsa_model_adapter_entries() {
  return {{"GlmMoeDsaForCausalLM", []() -> std::unique_ptr<ModelAdapter> {
    return std::make_unique<GlmMoeDsaModelAdapter>();
  }}};
}

}  // namespace qvac_grid
