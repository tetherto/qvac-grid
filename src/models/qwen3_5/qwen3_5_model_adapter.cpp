#include "qvac_grid/models/qwen3_5/qwen3_5_model_adapter.h"
#include "qvac_grid/model_executor/decode_graph_schedule.h"

#include "qvac_grid/managers/scheduler_options.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/speculative/adaptive_spec_params.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/layers/attention/attention_backend_defaults.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_config.h"
#include "qvac_grid/models/qwen3_5/hybrid_runtime_options.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_rank_worker.h"
#include "qvac_grid/model_executor/memory_defaults.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include "qvac_grid/mem_cache/kv_cache_dtype.h"
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid {
namespace {

// Qwen3.5-family hybrid models (GatedDeltaNet + gated full attention),
// served by one SchedulerLoop scheduler process per TP rank.
class Qwen3_5ModelAdapter final : public ModelAdapter {
 public:
  explicit Qwen3_5ModelAdapter(std::string architecture)
      : architecture_(std::move(architecture)) {}
  [[nodiscard]] std::string_view architecture() const noexcept override {
    return architecture_;
  }
  [[nodiscard]] std::string_view runtime_factory_id() const noexcept override {
    return "qwen3_5";
  }
  [[nodiscard]] bool has_draft_model() const noexcept override { return false; }
  [[nodiscard]] bool sizes_kv_cache_from_memory() const noexcept override { return true; }
  // A SchedulerLoop scheduler process per rank (qwen3_5_rank_worker).
  [[nodiscard]] RankWorkerFactory rank_worker_factory() const noexcept override {
    return &make_qwen3_5_rank_worker;
  }
  [[nodiscard]] bool derives_context_length() const noexcept override { return true; }
  [[nodiscard]] bool supports_eagle_draft() const noexcept override { return true; }
  [[nodiscard]] bool supports_dflash_target() const noexcept override { return true; }
  [[nodiscard]] bool supports_adaptive_speculation() const noexcept override { return true; }
  [[nodiscard]] bool supports_torch_symm_mem() const noexcept override { return true; }

  void validate_checkpoint(const std::filesystem::path& model_directory,
                           const ParallelConfig& parallel,
                           std::int64_t max_sequence_length,
                           std::int64_t) const override {
    validate_parallel_config(parallel);
    if (parallel.ep_size != 1 || parallel.pp_size != 1 ||
        parallel.dp_size != 1 || parallel.cp_size != 1)
      throw std::runtime_error(
          "Qwen3.5 has no expert, pipeline, data or context parallelism");
    const auto config = Qwen3_5TextConfig::from_model_directory(model_directory);
    config.validate_tensor_parallel_size(parallel.tp_size);
    if (max_sequence_length > config.max_position_embeddings)
      throw std::runtime_error("context length exceeds max_position_embeddings " +
                               std::to_string(config.max_position_embeddings));
  }

  void validate_aot_package(const KernelManifest& manifest,
                            const ParallelConfig& parallel) const override {
    if (manifest.format_version() < 4 || !manifest.supports_architecture(architecture()))
      throw std::runtime_error(
          "Qwen3.5 requires a production-ABI package listing " + architecture_);
    manifest.validate_production_abi();
    for (const auto& artifact : manifest.artifacts())
      if (!artifact.supports_tensor_parallel_size(parallel.tp_size) ||
          artifact.sm_target != manifest.target())
        throw std::runtime_error("Qwen3.5 package contains a cross-topology artifact: " +
                                 artifact.file);
  }

  // The values this runtime implements for the checkpoint on this GPU.
  bool supports_attention_backend_split() const noexcept override { return true; }
  // GDN layers verify through the shared ReplaySSM ring (Qwen3.5 targets of
  // NEXTN and DFLASH, linear chains).
  bool supports_linear_replayssm_spec() const noexcept override { return true; }

  void validate_backend_args(const RuntimeBackendArgs& args) const override {
    const auto one_of = [&](std::string_view flag, const std::string& value,
                            std::initializer_list<std::string_view> accepted) {
      if (value.empty()) return;
      for (auto name : accepted)
        if (value == name) return;
      throw std::invalid_argument(std::string(flag) + " " + value +
                                  " is not supported by the native " + architecture_ +
                                  " runtime");
    };
    // fp8_e4m3 applies to every checkpoint (qwen3_5_kv_cache_dtype).
    one_of("--kv-cache-dtype", args.kv_cache_dtype, {"auto", "fp8_e4m3"});
    if (args.prefill_attention_backend.empty() || args.decode_attention_backend.empty())
      one_of("--attention-backend", args.attention_backend, {"auto", "flashinfer", "triton", "fa3"});
    one_of("--prefill-attention-backend", args.prefill_attention_backend, {"flashinfer", "triton", "fa3"});
    one_of("--decode-attention-backend", args.decode_attention_backend, {"flashinfer", "triton", "fa3"});
    one_of("--linear-attn-backend", args.linear_attn_backend, {"triton", "flashinfer"});
    one_of("--linear-attn-decode-backend", args.linear_attn_decode_backend, {"triton", "flashinfer"});
    one_of("--linear-attn-verify-backend", args.linear_attn_verify_backend, {"triton", "flashinfer"});
    // The dispatcher validates the selected recipe against the local heads/device.
    one_of("--linear-attn-prefill-backend", args.linear_attn_prefill_backend, {"triton", "flashinfer"});
    one_of("--mamba-ssm-dtype", args.mamba_ssm_dtype, {"float32"});
    // auto: Marlin W4A16 on SM8x/SM90, FlashInfer CUTLASS elsewhere
    // (resolve_fp4_gemm_backend); the package must carry the selected kernels.
    one_of("--fp4-gemm-backend", args.fp4_gemm_backend, {"auto", "marlin", "flashinfer_cutlass"});
    one_of("--fp8-gemm-backend", args.fp8_gemm_backend, {"auto"});
    one_of("--quantization", args.quantization, {"modelopt_mixed"});
    one_of("--sampling-backend", args.sampling_backend, {"flashinfer", "pytorch"});
    if (args.page_size != 0 && args.page_size != 1)
      throw std::invalid_argument("--page-size " + std::to_string(args.page_size) +
                                  " is not supported by the native " + architecture_ +
                                  " runtime (page size 1)");
    if (args.mamba_track_interval < 0 || args.mamba_track_interval % 64 != 0)
      throw std::invalid_argument("--mamba-track-interval must be a positive multiple of 64");
  }

  // Both architectures are in _MAMBA_EXTRA_BUFFER_ARCHS; pages are one token.
  [[nodiscard]] std::optional<MambaRadixCacheModel> mamba_radix_cache_model(
      const std::filesystem::path&, const RuntimeBackendArgs& args) const override {
    return MambaRadixCacheModel{.supports_extra_buffer = true,
                                .page_size = args.page_size > 0 ? args.page_size : 1};
  }

  [[nodiscard]] std::unique_ptr<GenerationRuntime>
  create_generation_runtime(const ModelRuntimeContext& context) const override;

 private:
  std::string architecture_;
};

std::unique_ptr<GenerationRuntime> Qwen3_5ModelAdapter::create_generation_runtime(
    const ModelRuntimeContext& context) const {
  // Serving values of the package (the recurrent-state row count its Triton
  // kernels are specialized for).
  std::int64_t mamba_cache_size = 0;
  const bool speculative = context.speculative_algorithm == "EAGLE";
  const bool dflash = context.speculative_algorithm == "DFLASH";
  if (speculative) {
    // Any step count and topk run (the Triton kernels specialized on the
    // draft shape compile at run time). topk 1 is a linear chain of steps + 1
    // tokens; a draft tree (topk > 1) verifies the num_draft_tokens - 1
    // best-scored of its topk + (steps - 1) * topk^2 candidates
    // (organize_draft_results' torch.topk) plus the root, one CUDA block of
    // threads per request (build_tree_kernel_efficient).
    const std::int64_t steps = context.speculative_num_steps;
    const std::int64_t topk = context.speculative_eagle_topk;
    const std::int64_t draft_tokens = context.speculative_num_draft_tokens;
    if (steps < 1 || topk < 1)
      throw std::invalid_argument("--speculative-num-steps " + std::to_string(steps) +
                                  " and --speculative-eagle-topk " + std::to_string(topk) +
                                  " must both be at least 1");
    if (topk == 1 && draft_tokens != steps + 1)
      throw std::invalid_argument("--speculative-num-steps " + std::to_string(steps) +
                                  " with --speculative-num-draft-tokens " +
                                  std::to_string(draft_tokens) +
                                  ": topk 1 needs steps + 1 draft tokens");
    const std::int64_t candidates = topk + (steps - 1) * topk * topk;
    if (topk > 1 && (draft_tokens < 2 || draft_tokens - 1 > candidates || draft_tokens > 1024))
      throw std::invalid_argument(
          "--speculative-num-draft-tokens " + std::to_string(draft_tokens) +
          " with --speculative-num-steps " + std::to_string(steps) +
          " and --speculative-eagle-topk " + std::to_string(topk) +
          ": a draft tree needs 2..1024 draft tokens and at most " +
          std::to_string(candidates + 1) + " (the root plus every draft candidate)");
  }
  // The recurrent pool is sized at startup from free memory
  // (Qwen3_5ExecutableModel), unless --max-mamba-cache-size gives it; the
  // Triton kernels specialized on its row count are compiled at run time.
  mamba_cache_size = context.backend.max_mamba_cache_size;
  auto attention = context.backend.attention_backend;
  if ((attention.empty() || attention == "auto") &&
      (context.backend.prefill_attention_backend.empty() ||
       context.backend.decode_attention_backend.empty())) {
    const int device = context.parallel.local_devices.empty() ? 0 : context.parallel.local_devices.front();
    auto defaults = cuda_attention_backend_default_context(device);
    if (!context.speculative_algorithm.empty())
      defaults.speculative_algorithm = context.speculative_algorithm;
    if (context.speculative_eagle_topk != 0)
      defaults.speculative_eagle_topk = context.speculative_eagle_topk;
    if (context.backend.page_size != 0) defaults.page_size = context.backend.page_size;
    // Qwen3.5 full attention is ordinary MHA with equal K/V widths and no
    // attention sinks; its GDN layers are selected independently.
    if (context.backend.enable_deterministic_inference) {
      int major = 0;
      if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess)
        throw std::runtime_error("could not query deterministic attention device capability");
      attention = major >= 10 ? "flashinfer" : "fa3";
    } else attention = get_default_attn_backend(defaults);
  }
  const auto resolved_attention = resolve_attention_backend_strs({attention,
      context.backend.prefill_attention_backend, context.backend.decode_attention_backend});
  if (!context.speculative_algorithm.empty()) {
    for (const auto& backend : {resolved_attention.prefill, resolved_attention.decode}) {
      if (backend != "flashinfer" && backend != "fa3")
        throw std::invalid_argument("Qwen3.5 speculative decoding requires flashinfer or fa3 attention");
      if (backend == "fa3" && context.speculative_algorithm == "EAGLE" && context.speculative_eagle_topk > 1)
        throw std::invalid_argument("Qwen3.5 fa3 speculative attention supports EAGLE top-k 1 only");
    }
  }
  HybridRuntimeOptions options;
  options.linear_attention = {
      context.backend.linear_attn_backend.empty() ? "triton" : context.backend.linear_attn_backend,
      context.backend.linear_attn_decode_backend, context.backend.linear_attn_prefill_backend,
      context.backend.linear_attn_verify_backend};
  options.attention_backend = attention;
  options.prefill_attention_backend = context.backend.prefill_attention_backend;
  options.decode_attention_backend = context.backend.decode_attention_backend;
  options.device = context.parallel.local_devices.empty() ? 0 : context.parallel.local_devices.front();
  options.context_length = context.max_sequence_length;
  options.max_total_tokens = context.max_total_tokens;
  // GPU memory settings resolved for this GPU.
  const double gpu_mem = device_memory_capacity_mib(options.device);
  auto scheduler_args = make_scheduler_engine_options(context, architecture_).server_args;
  resolve_rank_scheduler_args(scheduler_args, gpu_mem);
  const auto prefill_graph_bs = prefill_cuda_graph_bs(scheduler_args, false);
  const std::optional<VisionTowerShape> vision =
      checkpoint_vision_tower_shape(context.model_directory);
  options.multimodal = vision.has_value();
  options.mamba_cache_size = mamba_cache_size;
  options.mamba_full_memory_ratio =
      context.backend.mamba_full_memory_ratio > 0.0 ? context.backend.mamba_full_memory_ratio : 0.9;
  // The requested limit; the engine caps it by the recurrent pool
  // (resolve_max_num_reqs) once the pool is sized.
  options.max_running_requests = context.max_running_requests;
  options.chunked_prefill_size = std::max<std::int64_t>(0, scheduler_args.chunked_prefill_size);
  options.max_prefill_tokens = context.max_prefill_tokens > 0 ? context.max_prefill_tokens : 16384;
  if (context.memory_fraction_static > 0.0) {
    options.mem_fraction_static = context.memory_fraction_static;
  } else {
    // Reserve for the resolved decode width (an explicit
    // --max-running-requests caps the tier default) and one breakable
    // prefill graph per bucket.
    MemFractionInputs fraction;
    fraction.gpu_mem_mib = gpu_mem;
    fraction.activation_tokens = std::max<std::int64_t>(
        options.chunked_prefill_size > 0 ? options.chunked_prefill_size : options.max_prefill_tokens,
        2048);
    fraction.tp_size = context.parallel.tp_size;
    fraction.pp_size = context.parallel.pp_size;
    fraction.decode_graph_max_bs = decode_cuda_graph_reserve_bs(scheduler_args);
    fraction.prefill_graph_buckets = static_cast<std::int64_t>(prefill_graph_bs.size());
    fraction.vision = vision;
    options.mem_fraction_static = default_mem_fraction_static(fraction);
  }
  // Mixed prefill/decode batches (--enable-mixed-chunk, off by default) are
  // not implemented by this runtime.
  if (context.enable_mixed_chunk)
    throw std::invalid_argument("--enable-mixed-chunk is not supported by the native " +
                                architecture_ + " runtime");
  options.enable_mixed_chunk = false;
  options.enable_priority_scheduling = context.enable_priority_scheduling;
  options.schedule_low_priority_values_first = context.schedule_low_priority_values_first;
  options.schedule_conservativeness = context.schedule_conservativeness;
  options.disable_radix_cache = !context.enable_radix_cache;
  // Deterministic inference: FlashInfer does not support prefix caching in
  // this mode; FA3 and Triton keep the requested cache policy.
  if (context.backend.enable_deterministic_inference &&
      (attention == "flashinfer" ||
       (context.backend.prefill_attention_backend == "flashinfer" &&
        context.backend.decode_attention_backend == "flashinfer")))
    options.disable_radix_cache = true;
  options.mamba_radix_cache_strategy = requested_mamba_radix_cache_strategy(
      context.backend.mamba_radix_cache_strategy, context.backend.mamba_scheduler_strategy);
  // CUDA default: breakable prefill graphs for every chunk size.
  options.prefill_graph_buckets = prefill_graph_bs;
  if (!decode_cuda_graph_disabled(context)) {
    // Captured sizes are clamped to max_running_requests once the recurrent
    // pool is sized (Qwen3_5ExecutableModel).
    options.decode_graphs = true;
    options.decode_graph_max_bs = scheduler_args.cuda_graph_max_bs;
    options.decode_graph_batch_sizes = scheduler_args.cuda_graph_batch_sizes;
  }
  if (context.backend.mamba_track_interval > 0)
    options.mamba_track_interval = context.backend.mamba_track_interval;
  options.random_seed = context.backend.random_seed;
  options.sampling_backend = resolve_sampling_backend(
      context.backend.sampling_backend, context.backend.enable_deterministic_inference);
  // Triton, TileLang and CuTe DSL kernels compile at run time; the runtime's
  // PackageKernels takes the --triton-compile-* settings from the
  // environment make_generation_runtime exported them to
  // (TritonCompileOptions::defaults).
  if (speculative) {
    if (Qwen3_5TextConfig::from_model_directory(context.model_directory).mtp_num_hidden_layers <= 0)
      throw std::invalid_argument("--speculative-algorithm EAGLE: " +
                                  context.model_directory.string() + " has no MTP layer");
    options.speculative_num_steps = context.speculative_num_steps;
    options.speculative_eagle_topk = context.speculative_eagle_topk;
    options.speculative_num_draft_tokens = context.speculative_num_draft_tokens;
    options.speculative_adaptive = context.speculative_adaptive;
    options.speculative_adaptive_config = context.speculative_adaptive_config;
    options.speculative_adaptive_policy = context.speculative_adaptive_policy;
    options.speculative_max_num_draft_tokens = max_speculative_num_draft_tokens(
        options.speculative_adaptive, options.speculative_adaptive_config,
        options.speculative_num_draft_tokens);
  } else if (dflash || context.speculative_algorithm == "NGRAM") {
    // Target verify without MTP weights: the DFLASH launch hook's draft block
    // or the n-gram width sizes the verify scratch; steps and top-k are one.
    options.speculative_num_steps = context.speculative_num_steps;
    options.speculative_eagle_topk = context.speculative_eagle_topk;
    options.speculative_num_draft_tokens = context.speculative_num_draft_tokens;
    options.speculative_max_num_draft_tokens = context.speculative_num_draft_tokens;
  } else if (!context.speculative_algorithm.empty() && context.speculative_algorithm != "none") {
    throw std::invalid_argument("--speculative-algorithm " + context.speculative_algorithm +
                                " is not supported by the native " + architecture_ + " runtime");
  }
  // One SchedulerLoop scheduler process per TP rank.
  if (context.parallel.same_device_tp2_compatibility)
    throw std::invalid_argument(
        "Qwen3.5 does not run two TP ranks on one GPU (same-device TP2); pass --tp-size 1 or "
        "one GPU per rank");
  {
    auto engine = make_scheduler_engine_options(context, architecture_);
    ServerArgs& args = engine.server_args;
    args.linear_attn_backend = options.linear_attention.backend;
    args.linear_attn_decode_backend = options.linear_attention.decode;
    args.linear_attn_prefill_backend = options.linear_attention.prefill;
    args.linear_attn_verify_backend = options.linear_attention.verify;
    args.attention_backend = options.attention_backend;
    args.is_multimodal = options.multimodal;
    args.chunked_prefill_size = options.chunked_prefill_size > 0 ? options.chunked_prefill_size : -1;
    args.max_mamba_cache_size = options.mamba_cache_size;
    args.disable_radix_cache = options.disable_radix_cache;
    args.mamba_track_interval = options.mamba_track_interval;
    args.mamba_radix_cache_strategy = options.mamba_radix_cache_strategy;
    args.prefill_cuda_graph_bs = options.prefill_graph_buckets;
    args.cuda_graph_max_bs = options.decode_graph_max_bs;
    args.cuda_graph_batch_sizes = options.decode_graph_batch_sizes;
    args.mamba_full_memory_ratio = options.mamba_full_memory_ratio;
    args.speculative_num_steps = options.speculative_num_steps;
    args.speculative_eagle_topk = options.speculative_eagle_topk;
    args.speculative_num_draft_tokens = options.speculative_num_draft_tokens;
    args.disable_custom_all_reduce = context.disable_custom_all_reduce ||
        (context.backend.enable_deterministic_inference && context.parallel.tp_size > 1);
    args.enforce_disable_flashinfer_allreduce_fusion =
        context.backend.enforce_disable_flashinfer_allreduce_fusion ||
        context.backend.enable_deterministic_inference;
    engine.schedule.mem_fraction_static = options.mem_fraction_static;
    engine.radix_cache = !options.disable_radix_cache;
    apply_schedule_arguments(args, engine.schedule);
    engine.request_id_prefix = "qwen3_5";
    // The requested sizes; each output reports the resolved ones.
    engine.initial_result.request_pool_capacity = options.max_running_requests;
    engine.initial_result.kv_page_size = 1;
    engine.initial_result.kv_page_count = options.max_total_tokens;
    engine.initial_result.mamba_state_capacity = options.mamba_cache_size;
    // Startup compiles the runtime kernels and captures the graphs, so the
    // scheduler gets a long time to become ready.
    engine.startup_timeout = std::chrono::hours(1);
    return std::make_unique<SchedulerEngineRuntime>(std::move(engine));
  }
}

template <const char* Architecture>
std::unique_ptr<ModelAdapter> construct() {
  return std::make_unique<Qwen3_5ModelAdapter>(Architecture);
}
constexpr char kQwen3_5Vl[] = "Qwen3_5ForConditionalGeneration";
constexpr char kQwen3_5Text[] = "Qwen3_5ForCausalLM";

}  // namespace

c10::ScalarType qwen3_5_kv_cache_dtype(std::string_view requested,
                                       const QuantizationConfig* quantization) {
  const auto* modelopt = dynamic_cast<const ModelOptQuantConfig*>(quantization);
  std::string algorithm = modelopt && modelopt->kv_cache_quant_algo()
      ? *modelopt->kv_cache_quant_algo() : "";
  std::transform(algorithm.begin(), algorithm.end(), algorithm.begin(),
      [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return resolve_kv_cache_dtype(requested.empty() ? "auto" : requested, at::kBFloat16,
                                algorithm == "FP8");
}

std::vector<ModelAdapterEntry> qwen3_5_model_adapter_entries() {
  return {{kQwen3_5Vl, &construct<kQwen3_5Vl>}, {kQwen3_5Text, &construct<kQwen3_5Text>}};
}

}  // namespace qvac_grid
