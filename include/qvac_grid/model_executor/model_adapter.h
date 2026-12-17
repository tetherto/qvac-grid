#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/mem_cache/mamba_radix_cache_strategy.h"
#include "qvac_grid/managers/schedule_arguments.h"
#include "qvac_grid/model_loader/model_registry.h"
#include "qvac_grid/distributed/parallel_config.h"

namespace qvac_grid {

class GenerationRuntime;
struct ServerArgs;
struct SchedulerProcessArguments;
struct FlashinferAllreduceRendezvous;
class TpModelWorker;
class ModelRunner;
class ExecutableModel;
class AotKernelPackage;
struct DraftModelOptions;

// Server args that select a runtime's kernels and caches. Empty / zero is
// "auto" (resolved for the checkpoint); a runtime accepts the values it
// implements and rejects every other one.
struct RuntimeBackendArgs {
  std::string kv_cache_dtype;            // --kv-cache-dtype
  std::int64_t page_size = 0;            // --page-size
  std::string attention_backend;         // --attention-backend
  std::string prefill_attention_backend; // --prefill-attention-backend
  std::string decode_attention_backend;  // --decode-attention-backend
  std::string linear_attn_backend;       // --linear-attn-backend
  std::string linear_attn_decode_backend;  // --linear-attn-decode-backend
  std::string linear_attn_verify_backend;  // --linear-attn-verify-backend
  std::string linear_attn_prefill_backend;  // --linear-attn-prefill-backend
  std::string mamba_ssm_dtype;           // --mamba-ssm-dtype
  double mamba_full_memory_ratio = 0.0;  // --mamba-full-memory-ratio
  std::string mamba_scheduler_strategy;  // --mamba-scheduler-strategy (older name)
  std::string mamba_radix_cache_strategy;  // --mamba-radix-cache-strategy
  std::int64_t mamba_track_interval = 0; // --mamba-track-interval
  std::int64_t max_mamba_cache_size = 0; // --max-mamba-cache-size
  // ReplaySSM: --enable-linear-replayssm (buffered decode ring, not
  // implemented), --linear-replayssm-cache-len (ring length L) and
  // --enable-linear-replayssm-spec (spec-verify ring).
  bool enable_linear_replayssm = false;
  std::int64_t linear_replayssm_cache_len = 16;
  bool enable_linear_replayssm_spec = false;
  std::string moe_runner_backend;        // --moe-runner-backend
  std::string speculative_moe_runner_backend;  // --speculative-moe-runner-backend (unset: target)
  std::string fp4_gemm_backend;          // --fp4-gemm-backend
  std::string fp8_gemm_backend = "auto"; // --fp8-gemm-backend
  std::string bf16_gemm_backend = "auto"; // --bf16-gemm-backend
  std::string quantization;              // --quantization
  std::optional<std::uint64_t> random_seed;  // --random-seed
  std::string sampling_backend;              // --sampling-backend
  bool enable_deterministic_inference = false;  // --enable-deterministic-inference
  // --enforce-disable-flashinfer-allreduce-fusion
  bool enforce_disable_flashinfer_allreduce_fusion = false;
  // Runtime compile sidecar (tools/aot/triton_compile_sidecar.py): the
  // interpreter, SGLang kernel sources and compile cache. A set flag wins;
  // make_generation_runtime exports it as QVAC_GRID_TRITON_COMPILE_* for
  // every runtime and rank worker. An empty one leaves an inherited variable,
  // else the build default, in effect (TritonCompileOptions::defaults).
  std::string kernel_bundle;                // --kernel-bundle: non-CuTe bundle-only lookup
  std::string kernel_bundle_record_dir;     // --kernel-bundle-record-dir: warmup export index
  std::string kernel_bundle_install_root;   // --kernel-bundle-install-root: installed wheel files
  std::string triton_compile_python;         // --triton-compile-python
  std::string triton_compile_sglang_source;  // --triton-compile-sglang-source
  std::string triton_compile_cache_dir;      // --triton-compile-cache-dir
};

struct ModelRuntimeContext {
  std::shared_ptr<const ServerArgs> server_args;
  std::filesystem::path model_directory;
  std::filesystem::path artifact_directory;
  ParallelConfig parallel;
  std::int64_t max_sequence_length = 0;
  std::int64_t max_total_tokens = 0;
  std::size_t max_running_requests = 16;
  // --max-running-requests as given; unset when the flag is absent.
  // max_running_requests above holds the serving default resolved without it
  // (256, or 48 for EAGLE), which the memory hook does not see.
  std::optional<std::size_t> requested_max_running_requests;
  std::int64_t max_prefill_tokens = 0;
  // --chunked-prefill-size. 0 = auto (GPU-memory tier default), negative
  // disables chunking.
  std::int64_t chunked_prefill_size = 0;
  // CUDA graphs are on by default. The raw switches; read them
  // through decode/prefill_cuda_graph_disabled.
  bool disable_cuda_graph = false;
  bool disable_decode_cuda_graph = false;   // --disable-decode-cuda-graph
  bool disable_prefill_cuda_graph = false;  // --disable-prefill-cuda-graph
  // --disable-custom-all-reduce: no custom all-reduce communicator. Runtimes
  // with the FlashInfer all-reduce fusion (Qwen3.5, DeepSeek V4) keep that
  // fusion; the others reduce with NCCL.
  bool disable_custom_all_reduce = false;
  // --enable-torch-symm-mem: the TP group's
  // TorchSymmMemCommunicator all-reduce (after the custom all-reduce, before
  // NCCL). Families without supports_torch_symm_mem() refuse it.
  bool enable_torch_symm_mem = false;
  std::string cuda_graph_batch_sizes;
  bool enable_radix_cache = true;
  bool enable_priority_scheduling = false;
  // --disable-priority-preemption: priority scheduling without preempting
  // running requests.
  bool disable_priority_preemption = false;
  bool schedule_low_priority_values_first = false;
  // ServerArgs defaults for the scheduler budget and preemption.
  double schedule_conservativeness = 1.0;
  bool enable_mixed_chunk = false;
  // Decode scheduling rounds between prefill batches; 0 disables deferral.
  // Positive values opt in to prefill deferral.
  std::int64_t prefill_decode_interval = 0;
  std::int64_t priority_scheduling_preemption_threshold = 10;
  double memory_fraction_static = 0.0;
  // Speculative decoding controls. Empty algorithm disables speculation;
  // "dspark" enables DeepSeek V4 DSpark (draft count is validated against the
  // checkpoint-pinned dspark_block_size); "EAGLE" (alias NEXTN) enables the
  // EAGLE-family draft of adapters with supports_eagle_draft(). Steps, topk
  // and draft tokens hold the values resolved at startup.
  std::string speculative_algorithm;
  std::int64_t speculative_num_draft_tokens = 0;
  std::int64_t speculative_num_steps = 0;
  std::int64_t speculative_eagle_topk = 0;
  // --speculative-adaptive after resolution, and its tuning config (empty:
  // default_adaptive_config()).
  bool speculative_adaptive = false;
  std::filesystem::path speculative_adaptive_config;
  std::string speculative_adaptive_policy = "acceptance";
  RuntimeBackendArgs backend;
  ScheduleArguments schedule;
  // The effective --reasoning-parser (the serving adapter's default when the
  // flag is unset); empty for none. The scheduler's grammar backend wraps
  // grammars in the reasoning grammar when it is set.
  std::string reasoning_parser;
  // --watchdog-timeout: a forward batch that runs longer takes the server
  // down; 0 disables it.
  double watchdog_timeout = 300.0;
};

// CUDA-free model-family boundary selected from the model registry.
class ModelAdapter {
 public:
  virtual ~ModelAdapter() = default;
  [[nodiscard]] virtual std::string_view architecture() const noexcept = 0;
  // Model class serving this architecture (the config may rewrite the
  // checkpoint architecture); messages naming the model class use it.
  [[nodiscard]] virtual std::string_view model_class_name() const noexcept {
    return architecture();
  }
  // Stable key consumed by the executable runtime factory. Keeping the
  // CUDA-free adapter separate lets checkpoint/AOT validation fail before a
  // worker touches CUDA while still selecting model-specific components.
  [[nodiscard]] virtual std::string_view runtime_factory_id() const noexcept = 0;
  [[nodiscard]] virtual bool has_draft_model() const noexcept = 0;
  // Topology support is model-owned; shared code only validates group shape.
  virtual void validate_parallel_config(const ParallelConfig& parallel) const {
    parallel.validate_coordinator();
    if (parallel.ep_size != 1)
      throw std::invalid_argument(std::string(architecture()) +
                                  " does not support --ep-size > 1");
  }
  virtual void validate_checkpoint(const std::filesystem::path& model_directory,
                                   const ParallelConfig& parallel,
                                   std::int64_t max_sequence_length,
                                   std::int64_t layer_limit) const = 0;
  // Validate the package envelope before CUDA initialization. Individual
  // operators resolve the exact kernel cache identity they invoke; the
  // adapter must not invent a second, coarser list of kernel names.
  virtual void validate_aot_package(const KernelManifest& manifest,
                                    const ParallelConfig& parallel) const = 0;
  // Called only after registry, checkpoint, topology, manifest, and artifact
  // hashes have passed the CUDA-free preflight. Model-specific process and
  // device construction stays behind this boundary.
  [[nodiscard]] virtual std::unique_ptr<GenerationRuntime>
  create_generation_runtime(const ModelRuntimeContext& context) const = 0;

  // Tensor-parallel size of a family whose packages exist for one topology
  // only (1 otherwise). Launch resolution does not read it: --tp-size
  // defaults to 1 unless a catalog launch layout supplies it.
  [[nodiscard]] virtual std::int64_t default_tensor_parallel_size()
      const noexcept {
    return 1;
  }
  // The request limit the architecture sets when --max-running-requests is
  // absent; nullopt leaves it unresolved.
  [[nodiscard]] virtual std::optional<std::uint32_t> default_max_running_requests()
      const noexcept {
    return std::nullopt;
  }
  // Config-time model defaults, applied before the catalog. Implementations
  // must preserve explicit CLI values; the catalog is the next defaults layer.
  virtual void apply_server_arg_overrides(ServerArgs&) const {}
  // The model hook declares Engram defaults; shared argument resolution and
  // the shared layer own validation, placement and topology selection.
  [[nodiscard]] virtual bool supports_engram() const noexcept { return false; }
  // The model resolves --[no-]enable-decoder-swa-bounded-replay in
  // apply_server_arg_overrides; shared resolution rejects an explicit enable
  // for every other model.
  [[nodiscard]] virtual bool supports_fused_indexer_prefill() const noexcept { return false; }
  [[nodiscard]] virtual bool supports_fused_hc_kernels() const noexcept { return false; }
  [[nodiscard]] virtual bool supports_split_k_qsa_decode() const noexcept { return false; }
  [[nodiscard]] virtual bool supports_decoder_swa_bounded_replay() const noexcept { return false; }
  // Models (compressed-KV attention) whose prefill graphs stay off unless
  // --cuda-graph-backend-prefill (or the model defaults) selects a backend.
  [[nodiscard]] virtual bool prefill_cuda_graph_off_by_default() const noexcept { return false; }
  // The model classes wire the attention-DP hooks (--attn-dp-size > 1).
  // Shared resolution rejects attention DP for every other model.
  [[nodiscard]] virtual bool supports_attention_data_parallel() const noexcept { return false; }
  // The model's breakable prefill graphs run under attention DP. Shared
  // resolution withdraws a catalog-selected breakable backend otherwise.
  [[nodiscard]] virtual bool supports_attention_data_parallel_prefill_cuda_graph() const noexcept {
    return true;
  }
  // The model's draft/verify classes wire the DP-aware speculative path
  // for the resolved algorithm and cache configuration.
  [[nodiscard]] virtual bool supports_attention_data_parallel_speculation(
      const ServerArgs&) const noexcept { return false; }
  // The model's own rejection of a speculative draft layout under attention DP
  // (a compressed-KV MoE draft needs attention TP 1), checked after the
  // algorithm's shared DP checks; nullopt accepts.
  [[nodiscard]] virtual std::optional<std::string> attention_data_parallel_draft_rejection(
      const ServerArgs&) const { return std::nullopt; }
  // The model's per-shard HiCache stack is qualified with attention DP.
  // Shared resolution rejects --enable-hierarchical-cache with --attn-dp-size
  // > 1 for every other model.
  [[nodiscard]] virtual bool supports_attention_data_parallel_hicache() const noexcept { return false; }
  // True when the runtime sizes its KV cache from free device memory
  // (max_total_tokens == 0 and --mem-fraction-static without
  // --max-total-tokens are then accepted).
  [[nodiscard]] virtual bool sizes_kv_cache_from_memory() const noexcept {
    return false;
  }
  // True when the family serves --speculative-algorithm EAGLE (NEXTN) with a
  // draft carried by the checkpoint; others refuse it.
  [[nodiscard]] virtual bool supports_eagle_draft() const noexcept {
    return false;
  }
  // True when the family's target installs DFLASH auxiliary captures for an
  // external block draft; others refuse it.
  [[nodiscard]] virtual bool supports_dflash_target() const noexcept {
    return false;
  }
  // Refuses DFLASH (natively before weight loading) unless supported, with
  // dflash_target_refusal().
  void validate_dflash_target() const;
  // Default: the missing-hook error. A family whose model class has the hook
  // but cannot serve it names the cause.
  [[nodiscard]] virtual std::string dflash_target_refusal() const;
  // True when the family's EAGLE runtime builds one runtime state per
  // adaptive candidate step count (--speculative-adaptive).
  [[nodiscard]] virtual bool supports_adaptive_speculation() const noexcept {
    return false;
  }
  // True when the family's TP group honours --enable-torch-symm-mem.
  [[nodiscard]] virtual bool supports_torch_symm_mem() const noexcept {
    return false;
  }
  // True when --context-length defaults to the checkpoint's derived context
  // length (ModelConfig::derived_context_length). Families
  // whose KV budget is derived from --context-length keep the fixed default.
  [[nodiscard]] virtual bool derives_context_length() const noexcept {
    return false;
  }
  // Reject RuntimeBackendArgs values this family does not implement. The
  // default accepts only "auto" everywhere.
  virtual void validate_backend_args(const RuntimeBackendArgs& args) const;
  virtual bool supports_two_batch_overlap() const noexcept { return false; }
  virtual bool supports_swa_full_tokens_ratio() const noexcept { return false; }
  // --enable-linear-replayssm-spec: this family's linear-attention layers
  // verify through the shared GDN ReplaySSM ring. Other families reject it.
  [[nodiscard]] virtual bool supports_linear_replayssm_spec() const noexcept { return false; }
  // --language-model-only skips the encoder; it is a no-op without one.
  virtual bool supports_language_model_only() const noexcept { return false; }
  // A hybrid-Mamba architecture (_MAMBA_RADIX_CACHE_ARCHS) reports what the
  // shared --mamba-radix-cache-strategy resolution reads from it; nullopt
  // for every other architecture.
  [[nodiscard]] virtual std::optional<MambaRadixCacheModel> mamba_radix_cache_model(
      const std::filesystem::path& /*model_directory*/, const RuntimeBackendArgs& /*args*/) const {
    return std::nullopt;
  }
  virtual bool supports_attention_backend_split() const noexcept { return false; }
  // Select the kernel manifest for this family. The default is the single
  // manifest under the artifact root whose id the registry entry lists, or,
  // among several, the one whose records serve the TP size.
  [[nodiscard]] virtual std::filesystem::path
  resolve_manifest(const std::filesystem::path& artifact_directory,
                   const ModelRegistryEntry& entry,
                   const ParallelConfig& parallel) const;
  // Publish the verified package to the runtime (worker processes inherit
  // it). The default exports QVAC_GRID_MODEL_REGISTRY and QVAC_GRID_KERNEL_MANIFEST.
  virtual void install_package(const std::filesystem::path& artifact_directory,
                               const std::filesystem::path& registry_path,
                               const std::filesystem::path& manifest_path,
                               const ParallelConfig& parallel) const;
  // The shared rank entry owns process parsing and SchedulerLoop construction.
  // Families only construct the target/speculative worker behind this seam.
  using RankWorkerFactory = std::unique_ptr<TpModelWorker> (*)(
      const SchedulerProcessArguments&,
      std::shared_ptr<FlashinferAllreduceRendezvous>);
  [[nodiscard]] virtual RankWorkerFactory rank_worker_factory() const noexcept {
    return nullptr;
  }

  // The same model registry selects external draft executables. Shared
  // speculative code never constructs a model class or names an architecture.
  using DraftModelFactory = std::unique_ptr<ExecutableModel> (*)(
      ModelRunner&, const DraftModelOptions&, const AotKernelPackage&);
  [[nodiscard]] virtual DraftModelFactory draft_model_factory() const noexcept {
    return nullptr;
  }

};

// One architecture a model family serves and the adapter built for it.
struct ModelAdapterEntry {
  std::string_view architecture;
  std::unique_ptr<ModelAdapter> (*construct)();
};

// Every model family's entries (src/models/registry.cpp). Each family lists
// its architectures in its own src/models/<family>/ adapter; a new model
// family adds one line to the registry. Lookup is by the registry's HF
// architecture string.
[[nodiscard]] const std::vector<ModelAdapterEntry>& model_adapter_entries();

[[nodiscard]] std::unique_ptr<ModelAdapter>
make_model_adapter(std::string_view architecture);
[[nodiscard]] std::unique_ptr<ModelAdapter>
make_model_adapter(const ModelRegistryEntry& entry);
// First architecture in checkpoint order that has an adapter, or nullptr.
[[nodiscard]] std::unique_ptr<ModelAdapter>
find_model_adapter(const std::vector<std::string>& architectures);
// Adapter whose runtime_factory_id() matches, or nullptr.
[[nodiscard]] std::unique_ptr<ModelAdapter>
find_model_adapter_by_factory_id(std::string_view runtime_factory_id);

// Registry and manifest discovery shared by every family.
[[nodiscard]] std::filesystem::path
find_model_registry(const std::filesystem::path& artifact_root);
[[nodiscard]] std::filesystem::path
find_registry_manifest(const std::filesystem::path& artifact_root,
                       const ModelRegistryEntry& entry,
                       std::int64_t tensor_parallel_size = 0);

}  // namespace qvac_grid
