#include "qvac_grid/managers/overlap_utils.h"
#include "qvac_grid/managers/scheduler_components/dp_attn.h"
#include "qvac_grid/models/glm5_next/glm5_next_tp_model_worker.h"
#include "qvac_grid/model_executor/cuda_graph_runner.h"
#include "qvac_grid/model_executor/speculative_cuda_graph_runner.h"
#include "qvac_grid/models/glm5_next/glm5_next_runtime_config.h"
#include "qvac_grid/models/glm5_next/glm5_next_executable_model.h"
#include "qvac_grid/managers/scheduler_process.h"
#include "qvac_grid/utils/host_tensor.h"
#include <algorithm>
#include <utility>
#include <cstdlib>
#include <iostream>

namespace qvac_grid {
Glm5NextTpModelWorker::Glm5NextTpModelWorker(std::unique_ptr<ModelRunner> runner, Info info,
    std::shared_ptr<const PackageKernels> kernels)
    : kernels_(std::move(kernels)),runner_(std::move(runner)),info_(std::move(info)) {
  validate_info();
}
Glm5NextTpModelWorker::Glm5NextTpModelWorker(std::unique_ptr<ModelRunner> runner,
    std::shared_ptr<const PackageKernels> kernels, StagedStartup staged)
    : staged_(std::move(staged)), kernels_(std::move(kernels)), runner_(std::move(runner)) {
  if (!runner_ || !staged_.alloc_memory_pool || !staged_.init_attention_backends ||
      !staged_.init_cuda_graphs || runner_->stage() != ModelRunner::Stage::kInitialized)
    throw std::invalid_argument("GLM staged worker requires a loaded runner and every startup phase");
}
void Glm5NextTpModelWorker::validate_info() const {
  if (!runner_ || runner_->architecture()!= "Glm5NextForConditionalGeneration" ||
      info_.vocab_size!=runner_->model().vocab_size() ||
      info_.kv_page_size<=0 || info_.kv_page_count<=0 || info_.recurrent_state_capacity<=0 ||
      info_.max_running_requests==0 || info_.sliding_window_size || info_.swa_kv_page_count ||
      info_.speculative_enabled())
    throw std::invalid_argument("GLM worker requires a plain ModelRunner and profiled FULL + MAMBA pools");
}
void Glm5NextTpModelWorker::alloc_memory_pool() {
  if (!staged_.alloc_memory_pool) throw std::logic_error("GLM worker has no staged pool phase");
  info_ = std::exchange(staged_.alloc_memory_pool, {})();
  validate_info();
}
void Glm5NextTpModelWorker::init_attention_backends() {
  if (!staged_.init_attention_backends || staged_.alloc_memory_pool)
    throw std::logic_error("GLM staged backends follow its pool phase, once");
  std::exchange(staged_.init_attention_backends, {})();
}
void Glm5NextTpModelWorker::init_cuda_graphs(const CudaGraphInit* init) {
  if (!staged_.init_cuda_graphs || staged_.init_attention_backends)
    throw std::logic_error("GLM staged graphs follow its backend phase, once");
  std::exchange(staged_.init_cuda_graphs, {})(init);
  update_runtime_info();
}
Glm5NextTpModelWorker::~Glm5NextTpModelWorker()=default;
MLPSyncBatchInfo::Exchange Glm5NextTpModelWorker::dp_attention_device_exchange() {
  return make_mlp_sync_device_exchange(runner_->group());
}

HiCacheDevicePools Glm5NextTpModelWorker::get_hicache_device_pools() const {
  return dynamic_cast<const Glm5NextExecutableModel&>(runner_->model())
      .get_hicache_device_pools(kernels_);
}
void Glm5NextTpModelWorker::shutdown_collectives() {
  runner_->shutdown_collectives();
}
void Glm5NextTpModelWorker::begin_external_sequence(std::int64_t row,std::int64_t recurrent,std::int64_t prefix) {
  runner_->begin_external_sequence(row,recurrent,prefix);
}
void Glm5NextTpModelWorker::assign_kv_locations(std::int64_t row,std::int64_t start,
    std::span<const std::int32_t> locations) {
  runner_->assign_kv_locations(row,start,locations);
}
void Glm5NextTpModelWorker::end_kv_sequence(std::int64_t row) {
  runner_->end_kv_sequence(row);
}
std::int64_t Glm5NextTpModelWorker::max_decode_step_batch() const {
  const auto state = decode_cuda_graph_state();
  return state.batch_sizes.empty() ? 0 : state.batch_sizes.back();
}
std::optional<DecodeStep> Glm5NextTpModelWorker::launch_decode_step(
    std::span<const std::int64_t> rows, std::span<const std::int64_t> positions,
    std::span<const std::int64_t> seeds, std::span<const std::int64_t> tracks,
    const SamplingBatchInfo* sampling) {
  if (static_cast<std::int64_t>(rows.size()) > max_decode_step_batch()) return std::nullopt;
  return runner_->launch_decode_step(rows, positions, seeds, tracks, sampling);
}
std::optional<DecodeStep> Glm5NextTpModelWorker::launch_decode_step_from_device(
    std::span<const std::int64_t> rows, std::span<const std::int64_t> positions,
    const DecodeInput& input, std::span<const std::int64_t> tracks,
    const SamplingBatchInfo* sampling) {
  if (static_cast<std::int64_t>(rows.size()) > max_decode_step_batch()) return std::nullopt;
  return runner_->launch_decode_step(rows, positions, {}, tracks, sampling, &input);
}
DecodeStep Glm5NextTpModelWorker::launch_dp_decode_step(const ScheduleBatch& mlp_sync,
    std::span<const std::int64_t> rows, std::span<const std::int64_t> positions,
    std::span<const std::int64_t> seeds, std::span<const std::int64_t> tracks,
    const SamplingBatchInfo* sampling, const DecodeInput* input) {
  return runner_->launch_decode_step(rows, positions, seeds, tracks, sampling, input, &mlp_sync);
}
void Glm5NextTpModelWorker::sample_decode_step(DecodeStep& step, const SamplingBatchInfo& sampling) {
  runner_->decode_relay().sample(step,sampling);
}
std::vector<SampledToken> Glm5NextTpModelWorker::collect_decode_step(DecodeStep& step) {
  return runner_->decode_relay().collect(step);
}

DecodeGraphState Glm5NextTpModelWorker::decode_cuda_graph_state() const {
  if (auto* graph = runner_->speculative_graph_runner())
    return graph->state(SpeculativeCudaGraphRunner::Phase::Verify,
        dynamic_cast<Glm5NextExecutableModel&>(runner_->model()).verify_width());
  auto* graph=static_cast<CudaGraphRunner*>(runner_->decode_graph_runner()); return graph ? graph->state() : DecodeGraphState{};
}
std::size_t Glm5NextTpModelWorker::decode_cuda_graph_node_count(const DecodeGraphKey& key) const {
  if (auto* graph = runner_->speculative_graph_runner())
    return key.forward_mode == ForwardMode::TARGET_VERIFY &&
        key.token_width == dynamic_cast<Glm5NextExecutableModel&>(runner_->model()).verify_width()
        ? graph->node_count(SpeculativeCudaGraphRunner::Phase::Verify, key.batch_size) : 0;
  auto* graph=runner_->decode_graph_runner(); return graph ? graph->node_count(key) : 0;
}
void Glm5NextTpModelWorker::invalidate_decode_cuda_graphs() {
  if (auto* graph=static_cast<CudaGraphRunner*>(runner_->decode_graph_runner())) graph->invalidate();
}
std::unique_ptr<TpModelWorker> make_glm5_next_rank_worker(
    const SchedulerProcessArguments& process,
    std::shared_ptr<FlashinferAllreduceRendezvous>) {
    const auto& args = process.server_args;
    auto context = make_runtime_context(args);
    context.parallel.tp_rank = process.rank;
    context.parallel.ep_rank = ParallelTopology(context.parallel.tp_size, context.parallel.attn_dp_size,
                                               context.parallel.ep_size).moe_ep_rank(process.rank);
    context.parallel.local_devices = {process.device};
    context.parallel.validate_worker();
    const auto* manifest = std::getenv("QVAC_GRID_KERNEL_MANIFEST");
    if (!manifest || !*manifest)
      throw std::invalid_argument("QVAC_GRID_KERNEL_MANIFEST names no GLM package");
    const std::filesystem::path path(manifest);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(path), path.parent_path());
    return make_glm5_next_profiled_worker(context, std::move(package));
}
}  // namespace qvac_grid
