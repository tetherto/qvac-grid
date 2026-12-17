#include "qvac_grid/models/deepseek_v41/deepseek_v41_model_adapter.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_adapter.h"

#include "qvac_grid/models/deepseek_v4/deepseek_v4_cache_layout.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_parameters.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/layers/moe/mxfp4_flashinfer.h"
#include <fstream>
#include <sstream>
#include "qvac_grid/models/deepseek_v41/deepseek_v41_rank_worker.h"
#include "qvac_grid/managers/scheduler_options.h"
#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/sampling/sampling_backend.h"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace qvac_grid {
namespace {

class DeepseekV41ModelAdapter final : public ModelAdapter {
 public:
  [[nodiscard]] std::string_view architecture() const noexcept override {
    return "DeepseekV41ForCausalLM";
  }
  // This architecture is served with DeepseekV4ForCausalLM.
  [[nodiscard]] std::string_view model_class_name() const noexcept override {
    return "DeepseekV4ForCausalLM";
  }
  [[nodiscard]] std::string_view runtime_factory_id() const noexcept override {
    return "deepseek_v41";
  }
  [[nodiscard]] bool has_draft_model() const noexcept override { return true; }
  [[nodiscard]] bool supports_engram() const noexcept override { return true; }
  [[nodiscard]] bool supports_torch_symm_mem() const noexcept override { return true; }
  [[nodiscard]] bool supports_fused_indexer_prefill() const noexcept override { return true; }
  [[nodiscard]] bool supports_decoder_swa_bounded_replay() const noexcept override { return true; }
  // Compressed-KV attention keeps prefill graphs off unless a backend is
  // chosen.
  [[nodiscard]] bool prefill_cuda_graph_off_by_default() const noexcept override { return true; }
  // V4.1 is served under attention DP as V4 is.
  [[nodiscard]] bool supports_attention_data_parallel() const noexcept override { return true; }
  // Native V4.1 breakable prefill graphs are attention-TP only
  // (DeepseekV41ExecutableModel::prefill_graph_init).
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
  // The decoder SWA bounded replay resolution. Of its incompatible features
  // only DP attention with an attention-TP group (attn_dp_size != tp_size) is
  // reachable (no CP, PD, LoRA, a2a MoE or non-breakable prefill graphs serve
  // V4.1 here).
  void apply_server_arg_overrides(ServerArgs& args) const override {
    const bool dp_with_attention_tp = args.attn_dp_size > 1 && args.attn_dp_size != args.tp_size;
    if (args.enable_decoder_swa_bounded_replay.value_or(false)) {
      if (dp_with_attention_tp)
        throw std::invalid_argument(
            "--enable-decoder-swa-bounded-replay cannot be combined with DP attention other "
            "than attention TP 1 with supported MoE backends yet; disable one of them.");
    }
    if (!args.enable_decoder_swa_bounded_replay.has_value()) {
      args.enable_decoder_swa_bounded_replay = !dp_with_attention_tp && args.cp_size == 1;
      std::cerr << "DeepSeek-V4.1 decoder SWA bounded replay resolved to "
                << (*args.enable_decoder_swa_bounded_replay ? "True" : "False") << '\n';
    }
  }
  [[nodiscard]] bool sizes_kv_cache_from_memory() const noexcept override { return true; }
  [[nodiscard]] bool supports_language_model_only() const noexcept override { return true; }
  // The DeepSeek V4 defaults (V4.1 checkpoints map to DeepseekV4ForCausalLM).
  [[nodiscard]] std::optional<std::uint32_t> default_max_running_requests()
      const noexcept override {
    return 256;
  }

  void validate_checkpoint(const std::filesystem::path& model_directory,
                           const ParallelConfig& parallel,
                           std::int64_t max_sequence_length,
                           std::int64_t layer_limit) const override {
    parallel.validate_coordinator();
    if (layer_limit) throw std::invalid_argument("V4.1 layer limits are unsupported");
    std::ifstream f(model_directory/"config.json");
    if (!f) throw std::invalid_argument("cannot open V4.1 checkpoint config");
    std::ostringstream text;text<<f.rdbuf();
    const auto config=deepseek_v41_config_defaults(normalize_deepseek_v41_config(json::parse(text.str())));
    if (max_sequence_length<=0 || max_sequence_length>config.at("max_position_embeddings").integer())
      throw std::invalid_argument("V4.1 context is outside checkpoint capacity");
    DeepseekV41AttentionParallel attention;
    if (parallel.attn_dp_size > 1)
      attention.attention_tp = LinearParallelGroup{0, parallel.tp_size / parallel.attn_dp_size};
    // --ep-size: routed experts split by expert over TP (validated with the
    // checkpoint's n_routed_experts by the parameter graph).
    attention.moe_ep_size = parallel.ep_size;
    DeepseekV41Parameters validate(config,{0,parallel.tp_size},at::Device(at::kMeta),nullptr,false,{},
                                   nullptr,attention);

  }

  void validate_aot_package(const KernelManifest& manifest,
                            const ParallelConfig& parallel) const override {
    if (manifest.format_version() < 4 ||
        !manifest.supports_architecture(architecture())) {
      throw std::runtime_error(
          "DeepSeek V4.1 requires a production-ABI AOT cache package");
    }
    if (!manifest.triton_runtime_compile())
      throw std::runtime_error(
          "DeepSeek kernel package " + manifest.manifest_id() +
          " does not compile its Triton kernels at run time");
    manifest.validate_production_abi();

    for (const auto& artifact : manifest.artifacts()) {
      if (artifact.sm_target != manifest.target() ||
          !artifact.supports_tensor_parallel_size(parallel.tp_size) ||
          artifact.architecture != "DeepseekV41ForCausalLM") {
        throw std::runtime_error(
            "DeepSeek V4.1 AOT package contains a cross-topology artifact: " +
            artifact.file);
      }
      // New spec-built modules have source/instantiation provenance rather
      // than a legacy Python cache directory identity. Production ABI
      // validation plus AotKernelPackage::preflight verifies those records.

    }
  }
  // The shared Sampler takes --random-seed and --sampling-backend;
  // deterministic inference is not supported.
  void validate_backend_args(const RuntimeBackendArgs& args) const override {
    (void)resolve_sampling_backend(args.sampling_backend, false);
    RuntimeBackendArgs rest = args;
    // The compressed KV pool always uses E4M3, including with automatic selection.
    if (rest.kv_cache_dtype == "fp8_e4m3") rest.kv_cache_dtype.clear();
    if (!args.moe_runner_backend.empty() && args.moe_runner_backend!="auto" && args.moe_runner_backend!="marlin" &&
        args.moe_runner_backend!="flashinfer_mxfp4" && args.moe_runner_backend!="humming" && args.moe_runner_backend!="humming_adaptive")
      throw std::invalid_argument("DeepSeek MXFP4 supports --moe-runner-backend auto, marlin, humming or flashinfer_mxfp4");
    // Block-FP8 linears take --fp8-gemm-backend auto, deep_gemm or
    // flashinfer_cutedsl; DeepseekV41Parameters resolves it.
    (void)validate_fp8_gemm_runner_backend(args.fp8_gemm_backend);
    rest.fp8_gemm_backend.clear();
    rest.enforce_disable_flashinfer_allreduce_fusion = false;
    rest.moe_runner_backend.clear();
    rest.random_seed.reset();
    rest.sampling_backend.clear();
    if (rest.linear_attn_backend == "triton") rest.linear_attn_backend.clear();
    if (rest.mamba_track_interval == ServerArgs{}.mamba_track_interval)
      rest.mamba_track_interval = 0;
    ModelAdapter::validate_backend_args(rest);
  }
  bool supports_two_batch_overlap() const noexcept override { return true; }
  bool supports_swa_full_tokens_ratio() const noexcept override { return true; }
  bool supports_adaptive_speculation() const noexcept override { return true; }

  [[nodiscard]] std::unique_ptr<GenerationRuntime>
  create_generation_runtime(const ModelRuntimeContext& context) const override {
    if (!context.speculative_algorithm.empty() && context.speculative_algorithm!="none" && context.speculative_algorithm!="dspark")
      throw std::invalid_argument("V4.1 supports only DSPARK speculative decoding");
    if(context.server_args && !context.server_args->speculative_draft_model_path.empty() &&
       std::filesystem::weakly_canonical(context.server_args->speculative_draft_model_path)!=std::filesystem::weakly_canonical(context.model_directory))
      throw std::invalid_argument("V4.1 DSpark requires the original checkpoint-local draft; --speculative-draft-model-path must name the target checkpoint");
    const char* manifest_text=std::getenv("QVAC_GRID_KERNEL_MANIFEST");
    if (!manifest_text || !*manifest_text)throw std::runtime_error("V4.1 has no selected kernel package");
    // Marlin, humming (kernels compiled at run time),
    // or the package's TRT-LLM MoE (SM10x) for auto and flashinfer_mxfp4.
    // Without it they resolve to FlashInfer Cutlass, which cannot load V4.1
    // experts: reject before loading weights.
    if (context.backend.moe_runner_backend != "marlin" && context.backend.moe_runner_backend != "humming" &&
        context.backend.moe_runner_backend != "humming_adaptive" &&
        !KernelManifest::from_file(manifest_text).find_flashinfer_module("trtllm_fused_moe")) {
      std::ifstream input(context.model_directory / "config.json");
      if (!input) throw std::invalid_argument("cannot open V4.1 checkpoint config");
      std::ostringstream text; text << input.rdbuf();
      const auto config = deepseek_v41_config_defaults(
          normalize_deepseek_v41_config(json::parse(text.str())));
      const auto intermediate = config.at("moe_intermediate_size").integer();
      if (context.parallel.tp_size <= 0 || intermediate % context.parallel.tp_size)
        throw std::invalid_argument("DeepSeek MXFP4 intermediate size must divide TP size");
      validate_mxfp4_flashinfer_dimensions(config.at("hidden_size").integer(),
                                           intermediate / context.parallel.tp_size);
      throw std::invalid_argument("V4.1 selected package has no FlashInfer MXFP4 expert loading path");
    }
    const auto page=DeepseekV4CacheLayout::packaged_defaults().page_size;

    auto engine = make_scheduler_engine_options(context, std::string(architecture()));
    ServerArgs& args = engine.server_args;
    args.manifest = manifest_text;
    engine.request_id_prefix = "deepseek-v41";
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
    return 8;
  }
  [[nodiscard]] RankWorkerFactory rank_worker_factory() const noexcept override {
    return &make_deepseek_v41_rank_worker;
  }
};

std::unique_ptr<ModelAdapter> construct() { return std::make_unique<DeepseekV41ModelAdapter>(); }

}  // namespace

std::vector<ModelAdapterEntry> deepseek_v41_model_adapter_entries() {
  return {{"DeepseekV41ForCausalLM", &construct}};
}

}  // namespace qvac_grid
