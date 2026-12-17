#include "qvac_grid/speculative/spec_info.h"
#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/speculative/eagle_worker.h"
#include "qvac_grid/models/qwen4_exp/qwen_generation.h"
#include "qvac_grid/managers/finish_state.h"
#include "qvac_grid/managers/scheduler_options.h"
#include "qvac_grid/managers/scheduler_launcher.h"
#include "qvac_grid/managers/scheduler_process.h"
#include "qvac_grid/models/qwen4_exp/qwen_rank_worker.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_executor/memory_defaults.h"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "qvac_grid/distributed/flashinfer_allreduce.h"
#include "qvac_grid/layers/dp_attention.h"
#include "qvac_grid/distributed/parallel_config.h"
#include "qvac_grid/distributed/parallel_topology.h"
#include "qvac_grid/managers/scheduler_loop.h"
#include "qvac_grid/models/qwen4_exp/qwen_tp_model_worker.h"
#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"
#include "qvac_grid/scheduler/scheduler_ipc.h"
#include "qvac_grid/tokenization/tokenizer.h"

namespace qvac_grid {
namespace {

using namespace std::chrono_literals;
namespace ipc = scheduler_ipc;

constexpr std::int64_t kQwenKvPageSize = 64;
constexpr std::size_t kDefaultMaxRunningRequests = 16;

} // namespace

std::unique_ptr<TpModelWorker> make_qwen_rank_worker(
    const SchedulerProcessArguments& process,
    std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous) {
  const auto& model = process.server_args;
  const auto& schedule = process.schedule;
  const auto prefill_graph_bs = prefill_cuda_graph_bs(model, false);
  QwenKernelArtifacts artifacts;
  artifacts.common_ops = model.kernel_paths.at("common_ops");
  artifacts.qsa_indexer_module = model.kernel_paths.at("qsa_indexer_module");
  artifacts.flash_attention_ops = model.kernel_paths.at("flash_attention_ops");
  artifacts.trtllm_communication_module = model.kernel_paths.at("trtllm_communication_module");
  // An external DFLASH draft defers the target's pools, backends and graphs
  // until the shared worker has built the draft.
  const bool dflash = model.speculative_algorithm == "DFLASH";
  TpModelWorkerStartup startup;
  if (dflash) {
    // The validated native envelope: the draft card's block of 4.
    if (model.speculative_num_draft_tokens != 4)
      throw std::invalid_argument(
          "Qwen4Exp DFLASH is validated for --speculative-num-draft-tokens 4 only");
    startup = dflash_target_worker_startup(
        model, QwenModelConfig::from_model_directory(model.model_path).num_hidden_layers);
  }
  // Attention DP within TP.
  std::optional<DpAttentionConfig> dp_attention;
  if (model.attn_dp_size > 1) {
    // Qwen4Exp attention DP has no prefill-graph path: breakable prefill graphs
    // fail on grouped_gemma_rmsnorm over the PLE rows.
    if (!prefill_graph_bs.empty())
      throw std::invalid_argument("Qwen4Exp attention DP does not support prefill CUDA graphs; "
                                  "pass --disable-prefill-cuda-graph");
    if (process.local_ranks > 1)
      throw std::invalid_argument("Qwen4Exp attention DP requires one rank per process");
    // SGLANG_USE_ATTN_TP_NGRAM shards the PLE n-gram table within attention TP
    // instead of gathering every shard's lookup ids over TP; not supported.
    if (const char* ngram = std::getenv("SGLANG_USE_ATTN_TP_NGRAM");
        ngram && *ngram && std::string_view(ngram) != "0" && std::string_view(ngram) != "false")
      throw std::invalid_argument("SGLANG_USE_ATTN_TP_NGRAM (attention-TP PLE n-gram table) "
                                  "is not implemented natively");
    const auto config = QwenModelConfig::from_model_directory(model.model_path);
    dp_attention = DpAttentionConfig{
        ParallelTopology(process.world_size, static_cast<std::int64_t>(model.attn_dp_size),
                         process.world_size),
        process.rank, config.hidden_size};
    // MLP sync: speculation turns off the custom-AR SUM_LEN decode shortcut;
    // GDN layers keep verify batches in their layout and run an idle shard's
    // verify as TARGET_VERIFY.
    dp_attention->speculative = model.speculative_num_draft_tokens > 0;
    dp_attention->hybrid_ssm = std::any_of(config.layer_types.begin(), config.layer_types.end(),
        [](const std::string& type) { return type == "linear_attention"; });
  }
  auto target = std::make_unique<QwenTpModelWorker>(
      model.model_path, artifacts, process.device,
      model.context_length, model.layer_limit,
      model.max_running_requests, model.max_total_tokens,
      model.max_mamba_cache_size, schedule.mem_fraction_static,
      model.mamba_full_memory_ratio, !model.disable_radix_cache,
      std::move(rendezvous), process.local_ranks, process.random_seed,
      process.sampling_backend, !decode_cuda_graph_disabled(schedule),
      prefill_graph_bs.empty() ? 0 : prefill_graph_bs.back(),
      model.enable_torch_symm_mem, model.requested_max_running_requests,
      LinearAttnBackendOptions{model.linear_attn_backend, model.linear_attn_decode_backend,
                              model.linear_attn_prefill_backend, model.linear_attn_verify_backend},
      model.chunked_prefill_size,
      QwenModelRuntimeOptions{
          .max_prefill_tokens = model.max_prefill_tokens,
          .decode_graph_batch_sizes = model.cuda_graph_batch_sizes,
          .mamba_strategy = resolved_mamba_cache_strategy(model.mamba_radix_cache_strategy,
                                                          model.mamba_scheduler_strategy,
                                                          model.disable_radix_cache),
          .overlap_schedule = !schedule.disable_overlap_schedule,
          .dp_attention = dp_attention,
          .enable_dp_lm_head = model.enable_dp_lm_head,
          .mm_attention_backend = model.mm_attention_backend,
          .language_model_only = model.language_model_only},
      model.speculative_num_draft_tokens, std::move(startup));
  if (dflash) {
    const auto& kernels = qwen_package_kernels(process.device);
    // TARGET_VERIFY buckets: the resolved cuda_graph_config[decode].bs within
    // the profiled max_running_requests, as NEXTN's verify graphs.
    const QwenTpModelWorker* staged = target.get();
    const bool decode_graphs = !decode_cuda_graph_disabled(schedule);
    const DFlashTargetResources resources{&kernels, kernels.package().get(),
        [staged, decode_graphs, configured = model.cuda_graph_batch_sizes] {
          return decode_graphs
              ? make_qwen_decode_graph_config(staged->info().max_running_requests, configured)
                    .batch_sizes
              : std::vector<std::int64_t>{};
        }};
    // Qwen4Exp's model override forces 64-token pages (mamba_radix_cache_model).
    auto resolved = model;
    resolved.page_size = kQwenKvPageSize;
    return create_worker(resolved, std::move(target), nullptr, {}, &resources);
  }
  auto draft = target->take_draft_worker();
  return create_worker(model, std::move(target), std::move(draft));
}

namespace {

// True when every configured rank maps to one CUDA device (DGX Spark style
// single-GPU pseudo tensor parallelism).
bool same_device_group(const std::vector<int> &devices) {
  return devices.size() > 1 &&
         std::all_of(devices.begin(), devices.end(),
                     [&](int device) { return device == devices.front(); });
}

}  // namespace

class QwenGeneration::Impl final {
public:
  Impl(const std::filesystem::path &model_directory,
       QwenKernelArtifacts artifacts, std::vector<int> devices,
       std::int64_t max_sequence_length, std::int64_t layer_limit,
       bool deterministic_inference, std::optional<std::uint64_t> random_seed,
       const std::string &sampling_backend, const ScheduleArguments &schedule,
       double mamba_full_memory_ratio, bool enable_torch_symm_mem,
       std::optional<std::size_t> requested_max_running_requests,
       std::shared_ptr<const ServerArgs> server_args)
      : generation_config_(
            GenerationConfig::from_model_directory(model_directory)),
        model_config_(QwenModelConfig::from_model_directory(model_directory)),
        max_sequence_length_(max_sequence_length) {
    if (max_sequence_length <= 0) {
      throw std::invalid_argument("sequence capacity must be positive");
    }
    ParallelConfig parallel_config =
        ParallelConfig::local_tensor_parallel(devices, same_device_group(devices));
    // --attn-dp-size divides the TP world (handle_data_parallelism resolved it).
    if (server_args) parallel_config.attn_dp_size = static_cast<std::int64_t>(server_args->attn_dp_size);
    parallel_config.validate_coordinator();
    // The Qwen adapter owns its shape/AOT restrictions. The process launcher
    // itself is topology-generic and never substitutes another TP package.
    model_config_.validate_runtime_compatibility(
        parallel_config.tp_size, max_sequence_length, layer_limit);

    ServerArgs args = server_args ? *server_args : ServerArgs{};
    args.model_path = model_directory;
    args.context_length = max_sequence_length;
    args.max_running_requests = args.max_running_requests > 0 ? args.max_running_requests : kDefaultMaxRunningRequests;
    args.mamba_full_memory_ratio = mamba_full_memory_ratio;
    args.requested_max_running_requests = requested_max_running_requests;
    args.max_running_requests_explicit = requested_max_running_requests.has_value();
    args.enable_torch_symm_mem = enable_torch_symm_mem;
    args.enable_deterministic_inference = deterministic_inference;
    args.random_seed = random_seed;
    args.sampling_backend = sampling_backend;
    apply_schedule_arguments(args, schedule);
    auto context = make_runtime_context(args);
    context.parallel = parallel_config;
    auto options = make_scheduler_engine_options(context, "Qwen4ExpForConditionalGeneration");
    auto& resolved = options.server_args;
    resolved.layer_limit = layer_limit;
    resolved.kernel_paths = {{"common_ops", artifacts.common_ops},
                         {"qsa_indexer_module", artifacts.qsa_indexer_module},
                         {"flash_attention_ops", artifacts.flash_attention_ops},
                         {"trtllm_communication_module", deterministic_inference
                             ? std::string() : artifacts.trtllm_communication_module}};
    options.request_id_prefix = "qwen";
    options.initial_result.kv_page_size = kQwenKvPageSize;
    options.initial_result.kv_page_count =
        (args.max_total_tokens + kQwenKvPageSize - 1) / kQwenKvPageSize;
    engine_ = std::make_unique<SchedulerEngine>(std::move(options));
  }

  // The requests' own checks before the engine takes them.
  QwenGenerationRequest prepared(QwenGenerationRequest request) const {
    if (request.prompt_token_ids.empty()) {
      request.prompt_token_ids.push_back(
          static_cast<std::uint32_t>(generation_config_.pad_token_id.value_or(
              model_config_.eos_token_id)));
    }
    if (request.prompt_token_ids.size() + request.max_new_tokens >
        static_cast<std::size_t>(max_sequence_length_)) {
      throw std::invalid_argument(
          "prompt and output exceed configured sequence capacity");
    }
    return request;
  }

  QwenRequestId submit(QwenGenerationRequest request) {
    return engine_->submit(prepared(std::move(request)));
  }

  std::vector<QwenRequestId> submit_batch(std::vector<QwenGenerationRequest> requests) {
    for (auto &request : requests)
      request = prepared(std::move(request));
    return engine_->submit_batch(std::move(requests));
  }

  bool abort(std::string_view request_id) { return engine_->abort(request_id); }
  void abort_request(std::string_view rid, bool abort_all) { engine_->abort_request(rid, abort_all); }

  std::optional<QwenGenerationEvent> poll_event() {
    return engine_->wait_event(std::chrono::milliseconds(0));
  }

  std::optional<QwenGenerationEvent>
  wait_event(std::chrono::milliseconds timeout) {
    return engine_->wait_event(timeout);
  }

  QwenGenerationResult wait(std::string_view request_id) {
    return engine_->wait(request_id);
  }

  std::vector<std::uint32_t> encode(std::string_view prompt) const {
    return engine_->encode(prompt);
  }

  std::vector<QwenGenerationResult>
  generate_batch(std::vector<QwenGenerationRequest> requests) {
    const auto ids = submit_batch(std::move(requests));
    std::vector<QwenGenerationResult> results;
    results.reserve(ids.size());
    for (const QwenRequestId &id : ids)
      results.push_back(wait(id));
    return results;
  }

  std::vector<LoadSnapshot> get_loads() const { return engine_->get_loads(); }
  std::string prometheus_metrics() const { return engine_->prometheus_metrics(); }
  std::size_t worker_count() const noexcept { return engine_->worker_count(); }
  std::vector<std::int64_t> process_ids() const { return engine_->process_ids(); }
  // The ranks are spawned as fresh worker images before any CUDA state, and
  // run no Python.
  bool spawned_before_cuda() const noexcept { return true; }
  bool workers_python_free() const noexcept { return true; }
  void publish_resolved_server_args(ServerArgs& args) const {
    engine_->publish_resolved_server_args(args);
  }
  bool supports_input_logprobs() const noexcept {
    return engine_->supports_input_logprobs();
  }
  FlushCacheResult flush_cache(double timeout_s) {
    return engine_->flush_cache(timeout_s);
  }

private:
  GenerationConfig generation_config_;
  QwenModelConfig model_config_;
  std::int64_t max_sequence_length_;
  std::unique_ptr<SchedulerEngine> engine_;
};


QwenGeneration::QwenGeneration(const std::filesystem::path &model_directory,
                               QwenKernelArtifacts artifacts,
                               std::vector<int> devices,
                               std::int64_t max_sequence_length,
                               std::int64_t layer_limit,
                               bool deterministic_inference,
                               std::optional<std::uint64_t> random_seed,
                               std::string sampling_backend,
                               ScheduleArguments schedule,
                               double mamba_full_memory_ratio,
                               bool enable_torch_symm_mem,
                               std::optional<std::size_t> requested_max_running_requests,
       std::shared_ptr<const ServerArgs> server_args)
    : impl_(std::make_unique<Impl>(model_directory, std::move(artifacts),
                                   std::move(devices), max_sequence_length,
                                   layer_limit, deterministic_inference, random_seed,
                                   sampling_backend, schedule,
                                   mamba_full_memory_ratio, enable_torch_symm_mem,
                                   requested_max_running_requests, std::move(server_args))) {}

QwenGeneration::~QwenGeneration() = default;

QwenGenerationResult QwenGeneration::generate(std::string_view prompt,
                                              std::uint32_t max_new_tokens,
                                              QwenSamplingParameters sampling) {
  return generate_token_ids(impl_->encode(prompt), max_new_tokens,
                            std::move(sampling));
}

QwenGenerationResult
QwenGeneration::generate_token_ids(std::vector<std::uint32_t> prompt_token_ids,
                                   std::uint32_t max_new_tokens,
                                   QwenSamplingParameters sampling) {
  const QwenRequestId id = submit_token_ids(
      std::move(prompt_token_ids), max_new_tokens, std::move(sampling));
  return wait(id);
}

std::vector<QwenRequestId> QwenGeneration::submit_token_ids_batch(
    std::vector<QwenGenerationRequest> requests) {
  return impl_->submit_batch(std::move(requests));
}

QwenRequestId QwenGeneration::submit_token_ids(QwenGenerationRequest request) {
  return impl_->submit(std::move(request));
}

QwenRequestId QwenGeneration::submit_token_ids(
    std::vector<std::uint32_t> prompt_token_ids, std::uint32_t max_new_tokens,
    QwenSamplingParameters sampling, QwenRequestId request_id) {
  QwenGenerationRequest request;
  request.request_id = std::move(request_id);
  request.prompt_token_ids = std::move(prompt_token_ids);
  request.max_new_tokens = max_new_tokens;
  request.sampling = std::move(sampling);
  return impl_->submit(std::move(request));
}

bool QwenGeneration::abort(std::string_view request_id) {
  return impl_->abort(request_id);
}
void QwenGeneration::abort_request(std::string_view rid, bool abort_all) {
  impl_->abort_request(rid, abort_all);
}

bool QwenGeneration::cancel(std::string_view request_id) {
  return abort(request_id);
}

bool QwenGeneration::disconnect(std::string_view request_id) {
  return abort(request_id);
}

std::optional<QwenGenerationEvent> QwenGeneration::poll_event() {
  return impl_->poll_event();
}

std::optional<QwenGenerationEvent>
QwenGeneration::wait_event(std::chrono::milliseconds timeout) {
  return impl_->wait_event(timeout);
}

QwenGenerationResult QwenGeneration::wait(std::string_view request_id) {
  return impl_->wait(request_id);
}

std::vector<QwenGenerationResult>
QwenGeneration::generate_batch(std::vector<QwenGenerationRequest> requests) {
  return impl_->generate_batch(std::move(requests));
}

std::size_t QwenGeneration::worker_count() const noexcept {
  return impl_->worker_count();
}

std::vector<std::int64_t> QwenGeneration::worker_process_ids() const {
  return impl_->process_ids();
}

bool QwenGeneration::spawned_before_cuda() const noexcept {
  return impl_->spawned_before_cuda();
}

bool QwenGeneration::workers_python_free() const noexcept {
  return impl_->workers_python_free();
}

bool QwenGeneration::supports_input_logprobs() const noexcept {
  return impl_->supports_input_logprobs();
}

void QwenGeneration::publish_resolved_server_args(ServerArgs& args) const {
  impl_->publish_resolved_server_args(args);
}

std::vector<LoadSnapshot> QwenGeneration::get_loads() const { return impl_->get_loads(); }
std::string QwenGeneration::prometheus_metrics() const { return impl_->prometheus_metrics(); }

FlushCacheResult QwenGeneration::flush_cache(double timeout_s) {
  return impl_->flush_cache(timeout_s);
}

} // namespace qvac_grid
