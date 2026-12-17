#include "qvac_grid/observability/cuda_memory_usage.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_tp_model_worker.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_eagle_draft_worker.h"
#include "qvac_grid/observability/memory_trace.h"

#include <algorithm>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>

namespace qvac_grid {
namespace {

[[noreturn]] void reject_shared_speculative_call() {
  throw std::logic_error(
      "Qwen3.5 speculative execution belongs to its shared EagleWorker, not the "
      "target worker");
}

// server_args random_seed: a random value unless --random-seed is set.
std::uint64_t resolve_random_seed(const std::optional<std::uint64_t> &flag) {
  if (flag) return *flag;
  std::random_device entropy;
  return std::uniform_int_distribution<std::uint64_t>(0, (std::uint64_t{1} << 30) - 1)(entropy);
}

} // namespace

Qwen3_5TpModelWorker::Qwen3_5TpModelWorker(const ModelRuntimeContext &context,
                                           std::shared_ptr<AotKernelPackage> package,
                                           HybridRuntimeOptions options,
                                           std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous,
                                           TpModelWorkerStartup startup)
    : package_(std::move(package)) {
  if (options.max_running_requests == 0)
    throw std::invalid_argument("Qwen3.5 worker needs a positive max_running_requests");
  // The package's Triton, TileLang and CuTe DSL kernels compile at run time
  // in PackageKernels' sidecar, set up from the server's --triton-compile-*
  // flags (exported to the environment before the runtime was created).
  memory_trace_phase(options.device, "worker_start");
  kernels_ = std::make_shared<PackageKernels>(package_, options.device);
  tuning_ = std::make_unique<AutotuneTable>(kernels_->data("tuning"), context.parallel.local_devices);
  memory_trace_phase(options.device, "package_kernels");
  ModelRunnerConfig config;
  config.spec_aux_config = std::move(startup.spec_aux_config);
  config.devices = context.parallel.local_devices;
  config.profile_memory_before_load = true;
  config.enable_torch_symm_mem = context.enable_torch_symm_mem;
  config.collective_package = package_.get();
  config.disable_custom_all_reduce = context.disable_custom_all_reduce ||
      context.backend.enable_deterministic_inference;
  // Request slots 1..max_running_requests; slot 0 is the padding slot.
  config.state_slots = static_cast<std::int64_t>(options.max_running_requests) + 1;
  config.max_sequence_length = options.context_length;
  config.sampling_kernels = kernels_.get();
  config.random_seed = resolve_random_seed(options.random_seed);
  config.sampling_backend = options.sampling_backend;
  ModelFactory factory;
  factory.make_model = [&](ModelRunner &runner) -> std::unique_ptr<ExecutableModel> {
    auto made = std::make_unique<Qwen3_5ExecutableModel>(runner, context, std::move(options),
                                                         package_, *kernels_, *tuning_,
                                                         std::move(rendezvous));
    model_ = made.get();
    if (model_->options().speculative_num_steps > 0 &&
        !runner.spec_aux_config().dflash_use_aux_hidden_state &&
        context.speculative_algorithm != "NGRAM") {
      draft_worker_ = std::make_unique<Qwen3_5EagleDraftWorker>(*model_);
      model_->attach_draft_worker(draft_worker_.get());
    }
    return made;
  };
  runner_ = std::make_unique<ModelRunner>(std::move(config), factory);
  memory_trace_phase(runner_->device().index(), "model_runner_collectives");
  // Scheduler startup order (init_memory_pool_and_cache,
  // init_all_attention_backends, init_all_cuda_graphs): the draft follows
  // the target in each phase.
  runner_->initialize();
  memory_trace_phase(runner_->device().index(), "weights_and_rope");
  if (!startup.defer_runtime_initialization) {
    alloc_memory_pool();
    init_attention_backends();
    init_cuda_graphs();
  }
}

void Qwen3_5TpModelWorker::alloc_memory_pool() {
  runner_->alloc_memory_pool();
  memory_trace_phase(runner_->device().index(), "memory_pools");
  refresh_worker_info();
}

void Qwen3_5TpModelWorker::init_attention_backends() {
  runner_->init_attention_backends();
  memory_trace_phase(runner_->device().index(), "attention_backends");
}

void Qwen3_5TpModelWorker::init_cuda_graphs(const CudaGraphInit* init) {
  if (init) runner_->init_cuda_graphs(*init);
  else runner_->init_cuda_graphs();
  memory_trace_phase(runner_->device().index(), "target_cuda_graphs");
  if (draft_worker_) draft_worker_->init_cuda_graphs();
  memory_trace_phase(runner_->device().index(), "draft_cuda_graphs");
  memory_trace_blocks(runner_->device().index(), "startup");
  memory_trace_reset_peaks(runner_->device().index());
  runner_->memory_usage.startup_available_gpu_memory_gb =
      available_gpu_memory_gb(runner_->device().index(), false);
  refresh_worker_info();
}

void Qwen3_5TpModelWorker::refresh_worker_info() {
  const HybridRuntimeOptions &resolved = model_->options();
  info_.memory_usage = runner_->memory_usage;
  info_.prefill_cuda_graph_bs = runner_->captured_prefill_buckets();
  info_.vocab_size = model_->config().vocab_size;
  info_.eos_token_ids = model_->local_config().eos_token_ids;
  info_.kv_page_size = 1;
  info_.kv_page_count = resolved.max_total_tokens;
  info_.recurrent_state_capacity = resolved.mamba_cache_size;
  info_.recurrent_chunk_size = 64;
  info_.enable_mamba_extra_buffer = resolved.enable_mamba_extra_buffer;
  info_.max_running_requests = resolved.max_running_requests;
  info_.mem_fraction_static = resolved.mem_fraction_static;
  info_.attention_backend = resolved.attention_backend;
  info_.supports_mixed_forward = false;
  // Ordinary and overlap decode share ModelRunner dispatch. Pool sizes
  // come from free memory. The legacy step-only flag remains for DeepSeek.
  // Qwen3_5ExecutableModel's EXTEND forward runs the InputLogprobProcessor.
  info_.supports_input_logprobs = true;
  if (model_->speculative()) {
    info_.image_speculative_mode = ImageSpeculativeMode::PrefillOnly;
    info_.speculative.kind = Info::Speculative::Kind::kStep;
    info_.speculative.num_steps = resolved.speculative_num_steps;
    info_.speculative.eagle_topk = resolved.speculative_eagle_topk;
    info_.speculative.num_draft_tokens = resolved.speculative_num_draft_tokens;
    // get_alloc_len_per_decode: max(topk * steps, max draft tokens).
    info_.speculative.alloc_len_per_decode =
        std::max(resolved.speculative_eagle_topk * resolved.speculative_num_steps,
                 model_->max_draft_tokens());
  }
}

Qwen3_5TpModelWorker::~Qwen3_5TpModelWorker() = default;

HiCacheDevicePools Qwen3_5TpModelWorker::get_hicache_device_pools() const {
  if (runner_->kv_pools().size() != 1 || runner_->state_pools().size() != 1)
    throw std::logic_error("HiCache requires this worker's single-rank device pools");
  const auto full = model_->config().full_attention_layer_ids();
  const auto recurrent = model_->config().linear_attention_layer_ids();
  HiCacheDevicePools pools;
  HiCacheMHADevicePool root{runner_->kv_pools().front(), {full.begin(), full.end()}};
  // The checkpoint's MTP layer is packed on the target's token indices.
  // This draft has no recurrent layer.
  if (const auto* draft = model_->draft_worker()) {
    const auto& kv = draft->kv_pools();
    if (kv.size() != 1)
      throw std::logic_error("HiCache requires the draft's single-rank KV pool");
    root.packed_drafts = kv;
  }
  pools.full = std::move(root);
  if (!recurrent.empty())
    pools.state = HiCacheMambaDevicePool{
        runner_->state_pools().front(), {recurrent.begin(), recurrent.end()}};
  pools.kernels = kernels_;
  return pools;
}
std::unique_ptr<EagleDraftWorker> Qwen3_5TpModelWorker::take_draft_worker() {
  return std::move(draft_worker_);
}

std::optional<DecodeStep> Qwen3_5TpModelWorker::launch_decode_step(
    std::span<const std::int64_t> state_slots, std::span<const std::int64_t> positions,
    std::span<const std::int64_t> seed_tokens, std::span<const std::int64_t> track_slots,
    const SamplingBatchInfo *sampling) {
  return launch_decode_step_impl(state_slots, positions, seed_tokens, track_slots, sampling, nullptr);
}

std::optional<DecodeStep> Qwen3_5TpModelWorker::launch_decode_step_from_device(
    std::span<const std::int64_t> slots, std::span<const std::int64_t> positions,
    const DecodeInput &input, std::span<const std::int64_t> tracks,
    const SamplingBatchInfo *sampling) {
  return launch_decode_step_impl(slots, positions,
      std::vector<std::int64_t>(slots.size(), -1), tracks, sampling, &input);
}

std::optional<DecodeStep> Qwen3_5TpModelWorker::launch_decode_step_impl(
    std::span<const std::int64_t> state_slots, std::span<const std::int64_t> positions,
    std::span<const std::int64_t> seed_tokens, std::span<const std::int64_t> track_slots,
    const SamplingBatchInfo *sampling, const DecodeInput *input) {
  if (!track_slots.empty() && track_slots.size() != state_slots.size())
    throw std::invalid_argument("Qwen3.5 decode step track slots differ from its rows");
  DecodeStep step = model_->launch_decode_step(state_slots, positions, seed_tokens, sampling, input);
  // track_mamba_states_all_layers at the last linear-attention layer: a row
  // at a track boundary copies its working state to its track slot once
  // every layer has run (stream order puts the copy after the forward).
  for (std::size_t row = 0; row < track_slots.size(); ++row)
    if (track_slots[row] >= 0)
      runner_->copy_recurrent_slot(runner_->recurrent_state_slot(state_slots[row]),
                                   track_slots[row]);
  return step;
}

std::optional<SpeculativeStep> Qwen3_5TpModelWorker::launch_speculative_step(
    std::span<const std::int64_t>, std::size_t, std::span<const std::int64_t>, std::int64_t) {
  reject_shared_speculative_call();
}

std::vector<SpeculativeModelOutput> Qwen3_5TpModelWorker::collect_speculative_step(
    const SpeculativeStep &, std::span<const SpeculativeDecodeRequest>) {
  reject_shared_speculative_call();
}

std::vector<SpeculativeModelOutput> Qwen3_5TpModelWorker::speculative_decode_greedy_batch(
    std::span<const SpeculativeDecodeRequest>, std::size_t, std::span<const std::int64_t>,
    std::int64_t) {
  reject_shared_speculative_call();
}

void Qwen3_5TpModelWorker::extend_speculative_sequence(std::int64_t, std::int64_t,
                                                       const at::Tensor &, const at::Tensor &,
                                                       const at::Tensor &, const at::Tensor &, bool) {
  reject_shared_speculative_call();
}

void Qwen3_5TpModelWorker::end_speculative_sequence(std::int64_t) {
  reject_shared_speculative_call();
}

DecodeGraphState Qwen3_5TpModelWorker::decode_cuda_graph_state() const {
  DecodeGraphState state;
  if (model_->max_decode_step_batch() > 0) {
    // Every bucket's decode graph is captured at startup.
    state.batch_sizes = model_->options().decode_graph_buckets;
    for (const std::int64_t batch_size : state.batch_sizes)
      state.captured_graphs.push_back({ForwardMode::DECODE, 1, batch_size});
    state.capture_count = state.captured_graphs.size();
    state.replay_count = model_->decode_graph_replays();
  }
  return state;
}

std::size_t Qwen3_5TpModelWorker::decode_cuda_graph_node_count(const DecodeGraphKey &key) const {
  return model_->decode_graph_node_count(key.batch_size);
}

void Qwen3_5TpModelWorker::invalidate_decode_cuda_graphs() {
  throw std::logic_error("Qwen3.5 decode CUDA graphs are captured once at startup");
}

} // namespace qvac_grid
