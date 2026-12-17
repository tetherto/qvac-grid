#include "qvac_grid/observability/memory_trace.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/distributed/custom_all_reduce_dispatch.h"
#include "qvac_grid/distributed/flashinfer_allreduce_tuning.h"
#include "qvac_grid/managers/overlap_utils.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/model_executor/cuda_graph_runner.h"
#include "qvac_grid/model_executor/prefill_cuda_graph_runner.h"
#include "qvac_grid/model_executor/speculative_cuda_graph_runner.h"
#include "qvac_grid/speculative/speculative_model.h"
#include "qvac_grid/speculative/eagle_utils.h"

#include <ATen/Functions.h>
#include <ATen/Parallel.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <unordered_set>

#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/distributed/parallel_state.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/mem_cache/kv_cache_configurator.h"
#include "qvac_grid/model_executor/memory_defaults.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/layers/rotary_embedding.h"

namespace qvac_grid {

std::vector<std::int64_t> ModelRunner::captured_prefill_buckets() const {
  auto buckets = prefill_graph_runner_ ? prefill_graph_runner_->captured_num_tokens()
                                      : std::vector<std::int64_t>{};
  std::sort(buckets.begin(), buckets.end());
  return buckets;
}

OverlapDecodeRelay& ModelRunner::decode_relay() {
  if (!decode_relay_) decode_relay_=std::make_unique<OverlapDecodeRelay>(device_,state_slots_,sampler());
  return *decode_relay_;
}

DecodeStep ModelRunner::launch_decode_step(
    std::span<const std::int64_t> slots, std::span<const std::int64_t> positions,
    std::span<const std::int64_t> seeds, std::span<const std::int64_t> tracks,
    const SamplingBatchInfo* sampling, const DecodeInput* input,
    const ScheduleBatch* mlp_sync) {
  if (mlp_sync && !dp_attention_)
    throw std::invalid_argument("an MLP-synchronized decode step requires DP attention");
  // FutureMap.resolve_forward_inputs supplies the pending prefill's device
  // sample. Its host view stays unread until process_batch_result.
  std::vector<std::int64_t> device_seeds;
  if (input && seeds.empty()) {
    device_seeds.assign(slots.size(), -1);
    seeds = device_seeds;
  }
  return decode_relay().launch(slots, positions, seeds, tracks, sampling,
      [this, mlp_sync](ForwardBatch& batch) {
        std::vector<std::int64_t> locations;
        for (std::size_t i=0;i<batch.req_pool_indices_cpu.size();++i) {
          const auto row=request_token_locations(batch.req_pool_indices_cpu[i]);
          const auto position=batch.seq_lens_cpu[i]-1;
          if (position>=static_cast<std::int64_t>(row.size()) || row[position]<=0)
            throw std::invalid_argument("overlap decode has no scheduler-placed KV location");
          locations.push_back(row[position]);
        }
        batch.out_cache_loc=host_tensor(locations,at::kLong,batch.device);
        auto output=forward(batch);
        // Without DP the scheduler admits only graph-held steps; under DP the
        // MIN-reduced vote decides after the launch was committed.
        if (!output.can_run_graph && !mlp_sync)
          throw std::logic_error("overlapped decode did not execute its shared graph");
        return output;
      }, input, mlp_sync);
}

ModelRunner::ModelRunner(ModelRunnerConfig config)
    : devices_(std::move(config.devices)),
      device_(at::kCUDA, devices_.empty() ? 0 : devices_.front()),
      state_slots_(config.state_slots),
      max_sequence_length_(config.max_sequence_length),
      spec_aux_config_(std::move(config.spec_aux_config)),
      package_kernels_(config.sampling_kernels) {
  dp_attention_ = config.dp_attention;
  if (dp_attention_) (void)dp_attention_->topology.attn_dp_rank(dp_attention_->tp_rank);
  if (devices_.size() != 1)
    throw std::invalid_argument("ModelRunner requires exactly one CUDA device per rank");
  if (config.attention_tp_group && (config.init_collectives || !dp_attention_))
    throw std::invalid_argument("an adopted attention group requires DP geometry and an adopted TP group");
  if (config.profile_memory_before_load && !config.init_collectives)
    throw std::invalid_argument("an adopted draft group reuses its target's memory baseline");
  if (config.collective_package &&
      (!config.profile_memory_before_load || !config.sampling_kernels))
    throw std::invalid_argument("collective initialization needs shared profiling and package kernels");
  if (config.request_pool) bind_request_pool(std::move(config.request_pool));
  if (config.init_collectives) {
    if (config.group)
      throw std::invalid_argument("ModelRunner builds its own TP group; it adopts one only "
                                  "without init_collectives");
    group_ = std::make_shared<NcclGroup>(
        devices_, std::move(config.communication_module),
        std::move(config.rendezvous), config.communication_max_tokens,
        config.communication_hidden_size);
    if (package_kernels_)
      apply_flashinfer_allreduce_tuning(*group_, *package_kernels_, "ModelRunner collective");
  } else {
    group_ = std::move(config.group);
  }
  attention_tp_group_ = group_;
  if (dp_attention_) {
    const auto& topology = dp_attention_->topology;
    if (!group_ || group_->world_size() != topology.tp_size() ||
        group_->rank() != dp_attention_->tp_rank || group_->devices() != devices_)
      throw std::invalid_argument("ModelRunner DP geometry must match its TP group and device");
    if (topology.attn_dp_size() == 1) {
      if (config.attention_tp_group && config.attention_tp_group != group_)
        throw std::invalid_argument("DP1 must reuse the target TP group for attention");
    } else if (config.init_collectives) {
      attention_tp_group_ = create_attention_tp_group(group_, topology);
    } else {
      attention_tp_group_ = config.attention_tp_group;
      if (!attention_tp_group_ || attention_tp_group_->devices() != devices_ ||
          attention_tp_group_->rank() != topology.attn_tp_rank(dp_attention_->tp_rank) ||
          attention_tp_group_->world_size() != topology.attn_tp_size())
        throw std::invalid_argument("a DP draft must reuse its target's matching attention TP group");
    }
  }
  if (group_) initialize_model_parallel(group_);
  if (config.profile_memory_before_load) {
    group_->initialize_active_ranks();
    group_->warmup_nccl();
    if (config.enable_torch_symm_mem) group_->enable_torch_symm_mem();
    if (config.collective_package && !config.disable_custom_all_reduce &&
        !group_->single_rank_mode())
      dispatch_custom_allreduce(*group_, *config.collective_package,
          *config.sampling_kernels, collective_group_devices(*group_),
          config.disable_custom_all_reduce, "ModelRunner collective");
    if (attention_tp_group_ != group_) {
      attention_tp_group_->initialize_active_ranks();
      // The attention group's NCCL device group connects at first use, after
      // the pools are sized (init_cuda_graphs warms it). Its custom all-reduce
      // handles ride the warm TP group meanwhile. The derived attention group
      // inherits the custom-allreduce policy but does not enable torch
      // symmetric-memory allreduce independently.
      if (config.collective_package && !config.disable_custom_all_reduce &&
          !attention_tp_group_->single_rank_mode())
        dispatch_custom_allreduce(*attention_tp_group_, *config.collective_package,
            *config.sampling_kernels, collective_group_devices(*attention_tp_group_),
            config.disable_custom_all_reduce, "ModelRunner attention collective");
    }
    pre_model_load_available_bytes_ =
        KVCacheConfigurator::minimum_available_bytes(devices_, group_);
  }
  if (state_slots_ > 0)
    external_sequences_.resize(static_cast<std::size_t>(state_slots_));
  if (config.expert_location)
    expert_location_metadata_ = ExpertLocationMetadata::init_trivial(*config.expert_location, device_);
  initialization_config_ = std::move(config);
}

std::int64_t ModelRunner::pre_model_load_available_bytes() const {
  if (!pre_model_load_available_bytes_)
    throw std::logic_error("this ModelRunner has no shared pre-load memory baseline");
  return *pre_model_load_available_bytes_;
}

ModelRunner::ModelRunner(ModelRunnerConfig config, const ModelFactory &factory)
    : ModelRunner(std::move(config)) {
  initialize_model(factory);
}

void ModelRunner::initialize_model(const ModelFactory &factory) {
  if (!initialization_config_ || model_ || !factory.make_model)
    throw std::logic_error("ModelRunner requires one model factory initialization");
  const auto& config = *initialization_config_;
  model_ = factory.make_model(*this);
  if (!model_)
    throw std::logic_error("the model factory built no model");
  if (config.sampling_kernels != nullptr) {
    // Every rank samples; sync_token_ids agrees on grammar tokens.
    std::function<void(at::Tensor &)> sync_token_ids;
    if (attention_tp_group_ && attention_tp_group_->process_rank_mode() &&
        attention_tp_group_->world_size() > 1) {
      sync_token_ids = [group = attention_tp_group_](at::Tensor &token_ids) {
        std::vector<at::Tensor> tensors{token_ids};
        group->all_reduce_min(tensors);
      };
    }
    sampler_ = std::make_unique<Sampler>(*config.sampling_kernels, device_,
                                         config.random_seed, config.sampling_backend,
                                         std::move(sync_token_ids));
  }
  initialization_config_.reset();
}

namespace {
// ExecutableModel adapter for a draft worker's ModelRunner. Every ordinary
// ExecutableModel operation is valid or explicitly rejected.
class DraftExecutable final : public ExecutableModel {
 public:
  explicit DraftExecutable(std::unique_ptr<SpeculativeDraftModel> model) : draft(std::move(model)) {
    if (!draft) throw std::invalid_argument("draft ModelRunner requires a model");
  }
  std::string_view architecture() const noexcept override { return draft->architecture(); }
  void load_weights() override { draft->load_weights(); }
  CudaGraphInit cuda_graph_init() override { return draft->cuda_graph_init(); }
  std::int64_t vocab_size() const noexcept override { return 0; }
  ModelRunnerOutput forward(ForwardBatch&, std::int64_t) override {
    throw std::logic_error("draft ModelRunner requires typed draft forward inputs");
  }
  void begin_sequence(std::int64_t slot) override {
    if (!draft->begin_sequence(slot)) throw std::logic_error("draft sequence allocation failed");
    active.insert(slot);
  }
  void begin_external_sequence(std::int64_t slot, std::int64_t prefix) override {
    draft->begin_external_sequence(slot, prefix); active.insert(slot);
  }
  void assign_kv_locations(std::int64_t slot, std::int64_t start,
                           std::span<const std::int32_t> locations) override {
    draft->assign_locations(slot, start, locations);
  }
  void end_sequence(std::int64_t slot) override { draft->end_sequence(slot); active.erase(slot); }
  void reset_state() override {
    while (!active.empty()) end_sequence(*active.begin());
  }
  std::unique_ptr<SpeculativeDraftModel> draft;
 private:
  std::unordered_set<std::int64_t> active;
};
ModelFactory draft_factory(std::unique_ptr<SpeculativeDraftModel> draft) {
  auto holder = std::make_shared<std::unique_ptr<SpeculativeDraftModel>>(std::move(draft));
  return {[holder](ModelRunner&) { return std::make_unique<DraftExecutable>(std::move(*holder)); }};
}
ModelRunnerConfig draft_config(ModelRunnerConfig config) {
  if (config.init_collectives || config.state_slots < 2 || config.sampling_kernels)
    throw std::invalid_argument("draft ModelRunner requires adopted collectives, request capacity and target sampling");
  return config;
}
}  // namespace
ForwardBatch SpeculativeDraftModel::graph_batch(ForwardMode, const at::Tensor&,
    const at::Tensor&, const at::Tensor&) const {
  throw std::logic_error("draft model does not provide graph metadata");
}
ModelRunner::ModelRunner(ModelRunnerConfig config, std::unique_ptr<SpeculativeDraftModel> model)
    : ModelRunner(draft_config(std::move(config)), draft_factory(std::move(model))) {}
void ModelRunner::initialize_draft_model(
    const std::function<std::unique_ptr<SpeculativeDraftModel>(ModelRunner&)>& factory) {
  if (!initialization_config_ || model_ || !factory)
    throw std::logic_error("draft ModelRunner requires one model factory initialization");
  (void)draft_config(*initialization_config_);
  if (device_.is_cuda()) c10::cuda::CUDACachingAllocator::emptyCache();
  initialize_model({[&](ModelRunner& runner) {
    return std::make_unique<DraftExecutable>(factory(runner));
  }});
}
SpeculativeDraftModel& ModelRunner::draft_execution() const {
  auto* executable = dynamic_cast<DraftExecutable*>(model_.get());
  if (!executable) throw std::logic_error("ModelRunner is not a typed draft runner");
  return *executable->draft;
}
void ModelRunner::set_draft_dp_step(const SpeculativeDpStep* step) {
  draft_execution().set_dp_step(step);
}
void ModelRunner::draft_forward_idle(ForwardMode mode, std::int64_t width, AttentionBackend& backend) {
  draft_execution().forward_idle(mode, width, backend);
}
void ModelRunner::bind_draft_pools(std::shared_ptr<RequestToTokenPool> requests,
                                  std::shared_ptr<DSATokenToKVPool> pool) {
  if (requests) bind_request_pool(requests);
  draft_execution().bind_memory_pool(std::move(requests), std::move(pool));
}
void ModelRunner::bind_draft_paged_pools() {
  if (draft_paged_pools_bound_ || kv_pools_.size() != devices_.size() ||
      state_pools_.size() != devices_.size() || !dsa_pools_.empty() ||
      has_active_sequences())
    throw std::logic_error("paged draft binding requires initialized idle paged pools, once");
  draft_execution().bind_paged_memory_pools(kv_pools_, state_pools_);
  draft_paged_pools_bound_ = true;
}
ForwardBatch ModelRunner::draft_graph_batch(ForwardMode mode, const at::Tensor& positions,
    const at::Tensor& slots, const at::Tensor& selected,
    const at::Tensor& draft_prefix_lens) const {
  if (!is_decode(mode) && !is_draft_extend_v2(mode))
    throw std::invalid_argument("draft graph metadata requires DECODE or DRAFT_EXTEND_V2");
  if (draft_prefix_lens.defined() && (!is_decode(mode) ||
      draft_prefix_lens.sizes() != slots.sizes() ||
      draft_prefix_lens.device() != positions.device() ||
      (draft_prefix_lens.scalar_type() != at::kInt && draft_prefix_lens.scalar_type() != at::kLong)))
    throw std::invalid_argument("draft prefix lengths require one device integer per decode request");
  auto batch = draft_execution().graph_batch(mode, positions, slots, selected);
  // Draft preparation and the multi-step attention backend retain the
  // committed prefix for the whole chain. Only positions and write locations
  // advance; deriving read lengths from them would expose draft rows that the
  // attention metadata must not include.
  if (draft_prefix_lens.defined()) batch.seq_lens = draft_prefix_lens.to(at::kInt);
  return batch;
}
std::vector<ForwardBatch> ModelRunner::draft_chain_batches(const PackageKernels& kernels,
    const at::Tensor& bases, const at::Tensor& slots, std::size_t drafts) const {
  (void)draft_execution();
  if (!request_pool_ || drafts<1 || drafts>static_cast<std::size_t>(request_pool_->max_context_length()))
    throw std::invalid_argument("draft chain metadata requires a bound request table and valid chain width");
  if (drafts==1) return {};  // Seed-only chain has no draft forward steps.
  return eagle_draft_decode_batches(kernels,request_pool_->req_to_token(),bases,slots,drafts-1);
}
AttentionBackend& ModelRunner::draft_attention_backend(std::size_t step, std::size_t drafts) {
  if (draft_extend_backend_) {
    if (step + 1 >= drafts) throw std::out_of_range("draft attention step exceeds proposal chain");
    return *draft_attention_backends_.at(step);
  }
  return draft_execution().draft_attention_backend(step, drafts);
}
AttentionBackend& ModelRunner::draft_extend_attention_backend() {
  if (draft_extend_backend_) return *draft_extend_backend_;
  return draft_execution().draft_extend_attention_backend();
}
void ModelRunner::set_draft_attention_backends(
    std::vector<std::unique_ptr<AttentionBackend>> decode,
    std::unique_ptr<AttentionBackend> extend) {
  if (draft_extend_backend_ || !extend ||
      std::any_of(decode.begin(), decode.end(), [](const auto& p) { return !p; }))
    throw std::invalid_argument("draft attention requires uninstalled, non-null backends");
  draft_attention_backends_ = std::move(decode);
  draft_extend_backend_ = std::move(extend);
}
ModelRunnerOutput ModelRunner::forward_prepared(ForwardBatch& batch) {
  // An attention-DP shard with no local rows still joins its peers' phase
  // collectives: an IDLE batch carrying the synchronized counts. Without
  // counts IDLE has no prepared phase.
  const bool dp_idle = dp_attention_ && is_idle(batch.forward_mode) &&
      batch.global_num_tokens_cpu.has_value();
  if (!batch.spec_info || !batch.forward_metadata_ready ||
      (batch.forward_mode != ForwardMode::DECODE && batch.forward_mode != ForwardMode::EXTEND &&
       batch.forward_mode != ForwardMode::TARGET_VERIFY && batch.forward_mode != ForwardMode::DRAFT_EXTEND_V2 &&
       !dp_idle))
    throw std::invalid_argument("prepared forward requires speculative inputs and staged phase metadata");
  std::optional<ForwardContextScope> scope;
  if (attention_backend_) scope.emplace(ForwardContext{.attn_backend = *attention_backend_,
      .is_prefill = batch.is_extend_in_batch || batch.forward_mode == ForwardMode::EXTEND});
  if (!get_is_capture_mode() && is_target_verify(batch.forward_mode) &&
      batch.spec_info->uniform_verify_tokens() > 0 && batch.can_run_decode_cuda_graph &&
      decode_graph_runner_ && decode_graph_runner_->can_run_graph(batch)) {
    auto output = decode_graph_runner_->execute_prepared(batch);
    output.forward_pass_id = ++forward_pass_id_;
    memory_trace_forward(device_.index(), to_string(batch.forward_mode),
                         batch.input_ids.defined() ? batch.input_ids.numel() : 0, batch.batch_size);
    return output;
  }
  // Prepared EAGLE inputs still use the runner's prefill bucket dispatch.
  // Speculative decode/verify graph bodies call the model while warming or
  // capturing their enclosing graph; they must not replay a nested prefill.
  batch.prefill_cuda_graph_num_tokens = 0;
  if (!get_is_capture_mode() && prefill_graph_runner_ &&
      prefill_graph_runner_->can_run_graph(batch))
    batch.prefill_cuda_graph_num_tokens =
        prefill_graph_runner_->padded_num_tokens(batch.input_ids.numel());
  auto output = model_->forward(batch);
  if (prefill_graph_runner_)
    output.can_run_graph = batch.prefill_cuda_graph_num_tokens > 0;
  output.forward_pass_id = ++forward_pass_id_;
  memory_trace_forward(device_.index(), to_string(batch.forward_mode),
                       batch.input_ids.defined() ? batch.input_ids.numel() : 0, batch.batch_size);
  return output;
}
ModelRunnerOutput ModelRunner::forward_prepared_capture(ForwardBatch& batch) {
  auto output = forward_prepared(batch);
  for (const auto& hook : capture_tail_hooks)
    hook(*this, output, batch, batch.input_ids.numel());
  return output;
}
SpeculativeDraftOutput ModelRunner::draft_prefill(const at::Tensor& ids, const at::Tensor& positions,
    const at::Tensor& hidden, std::span<const std::int64_t> slots,
    std::span<const std::int64_t> starts, std::span<const std::int32_t> lengths,
    const at::Tensor& input_embeds) {
  ++forward_pass_id_;
  return draft_execution().prefill_batch(ids, positions, hidden, slots, starts, lengths, input_embeds);
}
at::Tensor ModelRunner::draft_chain(const at::Tensor& ids, const at::Tensor& positions,
    const at::Tensor& hidden, const at::Tensor& slots, const SpeculativeStepState& state,
    std::size_t drafts, std::span<ForwardBatch> batches) {
  for (auto& batch : batches)
    if (!is_decode(batch.forward_mode)) throw std::invalid_argument("draft chain requires DECODE metadata");
  ++forward_pass_id_;
  return draft_execution().draft_graph(ids, positions, hidden, slots, state, drafts, batches);
}
SpeculativeDraftOutput ModelRunner::draft_extend(const at::Tensor& ids, const at::Tensor& positions,
    const at::Tensor& hidden, const at::Tensor& slots, const at::Tensor& selected, ForwardBatch& batch) {
  if (!is_draft_extend_v2(batch.forward_mode))
    throw std::invalid_argument("draft extension requires DRAFT_EXTEND_V2 metadata");
  ++forward_pass_id_;
  return draft_execution().extend_graph(ids, positions, hidden, slots, selected, batch);
}
SpeculativeStepState ModelRunner::draft_step_state_rows() const { return draft_execution().step_state_rows(); }
SpeculativeStepState ModelRunner::draft_step_state() const { return draft_execution().step_state(); }
bool ModelRunner::reserve_draft_sequence(std::int64_t slot, std::int64_t length) {
  return draft_execution().reserve_sequence(slot, length);
}
void ModelRunner::truncate_draft_sequence(std::int64_t slot, std::int64_t length) {
  draft_execution().truncate_sequence(slot, length);
}
std::int64_t ModelRunner::draft_sequence_length(std::int64_t slot) const {
  if (auto* executable = dynamic_cast<DraftExecutable*>(model_.get()))
    return executable->draft->sequence_length(slot);
  return kv_sequence_length(slot);
}

void ModelRunner::init_memory_pool(const ModelMemoryLayout &layout,
                                   std::int64_t max_total_tokens,
                                   std::int64_t recurrent_slots) {
  if (!kv_pools_.empty() || !state_pools_.empty())
    throw std::logic_error("ModelRunner memory pools are already initialized");
  if (layout.kv_page_size <= 0 || layout.kv_head_dim <= 0 ||
      state_slots_ <= 1 || max_sequence_length_ <= 0 || max_total_tokens <= 0)
    throw std::invalid_argument("ModelRunner memory-pool capacities are invalid");
  if (recurrent_slots == 0) recurrent_slots = state_slots_ - 1;
  if (recurrent_slots < state_slots_ - 1)
    throw std::invalid_argument(
        "ModelRunner needs at least one recurrent-state slot per request slot");
  if (has_active_sequences())
    throw std::logic_error("ModelRunner cannot initialize pools with active sequences");

  auto dsa = layout.dsa_pool;
  if (dsa) {
    dsa->size = max_total_tokens;
    dsa->max_running_requests = state_slots_ - 1;
    dsa->validate();
    if (layout.kv_page_size != dsa->page_size ||
        layout.kv_head_dim != dsa->kv_cache_dim() || layout.kv_dtype != dsa->dtype ||
        !layout.defer_kv_storage || !layout.attention_layers.empty())
      throw std::invalid_argument(
          "DSA storage requires matching deferred MLA placement geometry without MHA layer storage");
    dsa_pools_.reserve(devices_.size());
  }

  external_kv_device_mapping_ = layout.external_kv_device_mapping;

  external_sequences_.assign(static_cast<std::size_t>(state_slots_), std::nullopt);
  kv_pools_.reserve(devices_.size());
  kv_allocations_.resize(devices_.size());
  state_pools_.reserve(devices_.size());
  state_allocations_.resize(devices_.size());
  for (std::size_t rank = 0; rank < devices_.size(); ++rank) {
    const at::Device rank_device(at::kCUDA, devices_[rank]);
    MemoryPoolBuildConfig config;
    config.device = rank_device;
    config.max_running_requests = state_slots_ - 1;
    config.context_length = max_sequence_length_;
    config.max_total_tokens = max_total_tokens;
    config.recurrent_slots = recurrent_slots;
    config.layout = layout;
    if (rank == 0) config.request_pool = request_pool_;
    auto pools = KVCacheConfigurator::configure(config);
    if (rank == 0) {
      request_pool_ = pools.requests;
      owned_request_rows_.resize(request_pool_->size() + 1);
    }
    kv_pools_.push_back(std::move(pools.paged));
    kv_allocators_.push_back(std::make_unique<PagedSequenceAllocator>(*kv_pools_.back()));
    if (pools.dsa) dsa_pools_.push_back(std::move(pools.dsa));
    kv_allocations_[rank].resize(static_cast<std::size_t>(state_slots_));
    state_pools_.push_back(std::move(pools.recurrent));
    state_allocations_[rank].resize(static_cast<std::size_t>(state_slots_));
  }
  state_to_recurrent_ = at::zeros(
      {state_slots_}, at::TensorOptions().device(device_).dtype(at::kInt));
}

void ModelRunner::configure_request_capacity(std::int64_t state_slots) {
  if (state_slots <= 1)
    throw std::invalid_argument("ModelRunner requires padding slot zero and active slots");
  if (!kv_pools_.empty() || !state_pools_.empty() || has_active_sequences())
    throw std::logic_error("ModelRunner request capacity is already in use");
  state_slots_ = state_slots;
  external_sequences_.assign(static_cast<std::size_t>(state_slots_), std::nullopt);
}

void ModelRunner::bind_request_pool(std::shared_ptr<RequestToTokenPool> pool) {
  if (!pool || request_pool_ || !kv_pools_.empty() || has_active_sequences() ||
      pool->req_to_token().device() != device_ ||
      (state_slots_ > 0 && pool->size() + 1 != state_slots_) ||
      (max_sequence_length_ > 0 && pool->max_context_length() < max_sequence_length_))
    throw std::invalid_argument("ModelRunner requires an unused matching request pool");
  request_pool_ = std::move(pool);
  owned_request_rows_.resize(request_pool_->size() + 1);
}

const std::shared_ptr<RequestToTokenPool>& ModelRunner::request_pool() const {
  if (!request_pool_) throw std::logic_error("ModelRunner request pool is not configured");
  return request_pool_;
}

const PackageKernels &ModelRunner::package_kernels() const {
  if (package_kernels_ == nullptr)
    throw std::logic_error("this ModelRunner has no kernel package");
  return *package_kernels_;
}

Sampler &ModelRunner::sampler() {
  if (!sampler_)
    throw std::logic_error("this ModelRunner has no Sampler");
  return *sampler_;
}

std::string_view ModelRunner::architecture() const noexcept {
  return model_ ? model_->architecture() : std::string_view{};
}

namespace {
const char* stage_name(ModelRunner::Stage stage) {
  switch (stage) {
    case ModelRunner::Stage::kConstructed: return "construction";
    case ModelRunner::Stage::kInitialized: return "initialize";
    case ModelRunner::Stage::kMemoryPool: return "alloc_memory_pool";
    case ModelRunner::Stage::kAttentionBackends: return "init_attention_backends";
    case ModelRunner::Stage::kCudaGraphs: return "init_cuda_graphs";
  }
  return "unknown";
}
}  // namespace

void ModelRunner::require_stage(Stage stage, const char* operation) const {
  if (stage_ < stage)
    throw std::logic_error(std::string("ModelRunner ") + operation + " requires " +
                           stage_name(stage) + " first");
}

void ModelRunner::advance_stage(Stage from, Stage to, const char* phase) {
  if (stage_ != from)
    throw std::logic_error(std::string("ModelRunner ") + phase + " runs once, after " +
                           stage_name(from) + " (current: " + stage_name(stage_) + ")");
  stage_ = to;
}

void ModelRunner::initialize() {
  if (stage_ != Stage::kConstructed || !model_)
    throw std::logic_error("ModelRunner initialize runs once, after model construction");
  // Limit non-CPU workers to one intra-op thread. Keep the limit for serving,
  // including host grammar-mask fills.
  if (!device_.is_cpu()) at::set_num_threads(1);
  {
    // Parameters load into expandable segments: one mapping grows in 2 MiB
    // pages, so mid-size parameters pack without the remainders ordinary
    // segments leave (three 5.3 MiB scales fill 16 MiB of a 20 MiB segment),
    // and the emptyCache below returns the pages load temporaries freed.
    // Nothing allocated here is IPC-exported: collectives own their buffers
    // from construction, and graph capture exports captured activations from
    // ordinary segments.
    std::optional<ScopedExpandableCudaSegments> expandable_segments;
    if (device_.is_cuda()) expandable_segments.emplace();
    model_->load_weights();
  }
  if (spec_aux_config_.dflash_use_aux_hidden_state)
    model_->set_dflash_layers_to_capture(spec_aux_config_.dflash_target_layer_ids);
  // load_model's weight-load-end get_available_gpu_memory(empty_cache=True)
  // precedes RoPE reservation. Otherwise the cache can pin a large freed
  // repacking segment, changing the subsequent KV profile.
  if (device_.is_cuda()) c10::cuda::CUDACachingAllocator::emptyCache();
  const auto reservation = model_->rotary_cache_reservation();
  if (!reservation.caches.empty()) {
    const auto rows = rope_cache_reserve_tokens(reservation.context_length,
        reservation.speculative_steps, reservation.speculative_drafts);
    std::unordered_set<RotaryEmbedding*> seen;
    for (auto* cache : reservation.caches) {
      if (!cache) throw std::invalid_argument("null RoPE component in model reservation");
      if (seen.insert(cache).second) cache->ensure_cos_sin_cache_length(rows - 1);
    }
  }
  stage_ = Stage::kInitialized;
}

void ModelRunner::alloc_memory_pool() {
  require_stage(Stage::kInitialized, "alloc_memory_pool");
  if (stage_ != Stage::kInitialized)
    throw std::logic_error("ModelRunner alloc_memory_pool runs once, after initialize");
  model_->alloc_memory_pool();
  advance_stage(Stage::kInitialized, Stage::kMemoryPool, "alloc_memory_pool");
}

void ModelRunner::init_attention_backends() {
  require_stage(Stage::kMemoryPool, "init_attention_backends");
  init_attention_backends(model_->make_attention_backend());
}

void ModelRunner::init_attention_backends(std::unique_ptr<AttentionBackend> backend) {
  require_stage(Stage::kMemoryPool, "init_attention_backends");
  if (stage_ == Stage::kMemoryPool && backend) {
    if (attention_backend_) throw std::logic_error("ModelRunner attention backend already installed");
    attention_backend_ = std::move(backend);
  }
  advance_stage(Stage::kMemoryPool, Stage::kAttentionBackends, "init_attention_backends");
}

void ModelRunner::init_cuda_graphs() {
  require_stage(Stage::kAttentionBackends, "init_cuda_graphs");
  init_cuda_graphs(model_->cuda_graph_init());
}

void ModelRunner::init_cuda_graphs(CudaGraphInit init) {
  require_stage(Stage::kAttentionBackends, "init_cuda_graphs");
  if (stage_ != Stage::kAttentionBackends)
    throw std::logic_error("ModelRunner init_cuda_graphs runs once, after init_attention_backends");
  // Connect the attention-TP device group after the pools are sized, outside
  // any capture, on every rank at the same point.
  if (attention_tp_group_ && attention_tp_group_ != group_) attention_tp_group_->warmup_nccl();
  // Finalize every group's requested symmetric workspace, with or without
  // graphs, in the same group order on every rank, before any capture.
  // Finalized lazily instead, attention-DP shards serving different batches
  // would reach their attention-TP allocation at different points and
  // desynchronize the process-wide symmetric-memory rendezvous sequence of
  // later full-TP allocations.
  if (group_) group_->finalize_symmetric_workspaces();
  if (attention_tp_group_ && attention_tp_group_ != group_)
    attention_tp_group_->finalize_symmetric_workspaces();
  // cuda_graph_setup profiles each capture phase through
  // get_available_gpu_memory(empty_cache=True): release eager warmup blocks
  // at the same boundaries; graph-private pools stay pinned by the graphs.
  const auto available_gb = [&] {
    c10::cuda::CUDACachingAllocator::emptyCache();
    double available = 0.;
    for (const int device : devices_) {
      const auto bytes = available_device_memory_bytes(device);
      if (device == device_.index()) available = static_cast<double>(bytes) / (1ULL << 30);
    }
    return available;
  };
  const bool graphs = (init.prefill && !init.prefill->token_buckets.empty()) ||
                      (init.decode && !init.decode->batch_sizes.empty()) ||
                      (init.verify && !init.verify->batch_sizes.empty());
  double before = graphs ? available_gb() : 0.;
  // Every runner captures into one global graph memory pool.
  if (graphs && !graph_memory_pool_) graph_memory_pool_ = global_graph_memory_pool();
  // One graph per device (process-local ranks may share one).
  auto graph_devices = devices_;
  std::sort(graph_devices.begin(), graph_devices.end());
  graph_devices.erase(std::unique(graph_devices.begin(), graph_devices.end()),
                      graph_devices.end());
  try {
    if (init.prefill && !init.prefill->token_buckets.empty()) {
      auto& prefill = *init.prefill;
      if (!prefill.model)
        throw std::invalid_argument("prefill CUDA graphs require the model's capture adapter");
      // Padded replays stay exact while every all-reduce of the captured
      // forward is size-invariant; that limit is one more class boundary.
      std::int64_t padded_limit = std::numeric_limits<std::int64_t>::max();
      for (const std::int64_t row_bytes : prefill.all_reduce_row_bytes)
        for (const NcclGroup* group : {group_.get(), attention_tp_group_.get()})
          if (group)
            padded_limit = std::min(padded_limit, prefill_padded_replay_limit(
                group->size_invariant_all_reduce_bytes(), row_bytes));
      auto boundaries = prefill.size_class_boundaries;
      if (padded_limit < std::numeric_limits<std::int64_t>::max())
        boundaries.push_back(padded_limit);
      prefill_graph_runner_ = std::make_unique<PrefillCudaGraphRunner>(
          merge_prefill_size_class_boundaries(std::move(prefill.token_buckets), boundaries),
          graph_devices, prefill.max_capture_tokens,
          prefill.supports_input_embeds, dp_attention_, prefill.max_batch_size);
      prefill_graph_runner_->set_padded_replay_limit(padded_limit);
      if (prefill.breakable)
        prefill_graph_runner_->configure_breakable(prefill.breakable_pool,
                                                   std::move(prefill.capture_barrier));
      if (prefill.on_built) prefill.on_built(*prefill_graph_runner_);
      prefill_graph_runner_->capture(*prefill.model);
      const double after = available_gb();
      memory_usage.graph_memory_usage["prefill"] = before - after;
      before = after;
    }
    if (init.decode && !init.decode->batch_sizes.empty()) {
      auto& decode = *init.decode;
      if (!decode.make_model)
        throw std::invalid_argument("decode CUDA graphs require the model's bucket inputs");
      auto buckets = decode.batch_sizes;
      auto runner = std::make_unique<CudaGraphRunner>(
          buckets, decode.pool ? *decode.pool : *graph_memory_pool_,
          [devices = graph_devices, make = decode.make_model, dp = dp_attention_,
           custom_max = group_ && group_->custom_all_reduce()
               ? group_->custom_all_reduce()->layout().max_size : 0](const DecodeGraphKey& key,
                                                              c10::MempoolId_t pool) {
            return std::make_unique<CudaGraphBucket>(key, devices, pool, make(key), dp, custom_max);
          },
          graph_devices, decode.forward_mode, decode.token_width, dp_attention_.has_value(),
          decode.supports_idle_verify);
      auto* graphs = runner.get();
      decode_graph_runner_ = std::move(runner);
      if (decode.on_built) decode.on_built(*graphs);
      // CudaGraphRunner.capture: largest bucket first, one shared pool.
      const auto capture = [&] {
        for (auto bucket = buckets.rbegin(); bucket != buckets.rend(); ++bucket) {
          if (decode.capture_bucket) decode.capture_bucket(*graphs, *bucket);
          else graphs->capture({decode.forward_mode, decode.token_width, *bucket, 0});
          if (decode.supports_idle_verify && dp_attention_ && !dp_attention_->force_max_len &&
              dp_attention_->topology.attn_tp_size() == 1 &&
              dp_attention_->topology.attn_dp_size() > 2 && !decode.capture_bucket) {
            // Additional global FFN shapes only for the smallest attention
            // bucket, where replicated padding costs the most at low load.
            const auto max_compact = *bucket == buckets.front()
                ? dp_attention_->topology.attn_dp_size() / 2 : 1;
            const auto ranks = dp_attention_->topology.attn_dp_size();
            std::vector<std::int64_t> counts(ranks, 0);
            for (std::int64_t shards = 1; shards <= max_compact; ++shards) {
              counts[shards - 1] = *bucket * decode.token_width;
              // Cover the first three occupancies and larger power-of-two
              // buckets while using the eager FFN layout at half occupancy.
              if (shards > 3 && (shards & (shards - 1)) != 0) continue;
              if (get_dp_padding_mode(false, counts, *dp_attention_, 0) != DpPaddingMode::SUM_LEN)
                continue;
              graphs->capture_compact({decode.forward_mode, decode.token_width, *bucket, 0},
                  shards * *bucket, [&](const DecodeGraphKey& key, c10::MempoolId_t pool) {
                    return std::make_unique<CudaGraphBucket>(key, graph_devices, pool,
                        decode.make_model(key), dp_attention_, 0, shards);
                  });
            }
          }
          if (decode.on_captured) decode.on_captured(*bucket);
        }
      };
      if (decode.capture_scope) decode.capture_scope(capture);
      else capture();
      memory_usage.graph_memory_usage["decode"] = before - available_gb();
    }
    if (init.verify && !init.verify->batch_sizes.empty()) {
      auto& verify = *init.verify;
      if (!verify.make_input || verify.token_width <= 0 || !attention_backend_)
        throw std::invalid_argument("target verify graphs require width, attention and stable inputs");
      attention_backend_->init_cuda_graph_state(verify.batch_sizes.back(),
          verify.batch_sizes.back() * verify.token_width);
      set_speculative_graph_runner(
          std::make_unique<SpeculativeCudaGraphRunner>(device_.index(), *graph_memory_pool_));
      before = available_gb();
      for (auto bucket = verify.batch_sizes.rbegin(); bucket != verify.batch_sizes.rend(); ++bucket)
        speculative_graph_runner_->capture(SpeculativeCudaGraphRunner::Phase::Verify,
            *bucket, graph_devices, group_, verify.make_input(*bucket));
      memory_usage.graph_memory_usage["target_verify"] = before - available_gb();
    }
  } catch (...) {
    // A model may hold non-owning views of the buckets; drop both before
    // the exception leaves startup.
    release_cuda_graphs();
    model_->release_cuda_graphs();
    throw;
  }
  model_->after_cuda_graphs();
  advance_stage(Stage::kAttentionBackends, Stage::kCudaGraphs, "init_cuda_graphs");
}

void ModelRunner::set_speculative_graph_runner(std::unique_ptr<SpeculativeCudaGraphRunner> runner) {
  require_stage(Stage::kAttentionBackends, "speculative graph capture");
  if (!runner || speculative_graph_runner_)
    throw std::logic_error("speculative graph runner already installed or null");
  speculative_graph_runner_ = std::move(runner);
}
void ModelRunner::release_speculative_graphs() { speculative_graph_runner_.reset(); }
void ModelRunner::release_cuda_graphs() {
  release_speculative_graphs();
  decode_graph_runner_.reset();
  prefill_graph_runner_.reset();
  graph_memory_pool_.reset();
  // Released graphs may be captured again.
  if (stage_ == Stage::kCudaGraphs) stage_ = Stage::kAttentionBackends;
}
ModelRunner::~ModelRunner() {
  release_cuda_graphs();
  model_.reset();
}

void ModelRunner::shutdown_collectives() {
  release_cuda_graphs();
  if (model_) model_->release_cuda_graphs();
  if (attention_tp_group_ && attention_tp_group_ != group_)
    attention_tp_group_->shutdown();
  if (group_)
    group_->shutdown();
}

ParallelGraphCapture ModelRunner::graph_capture() const {
  return ParallelGraphCapture({group_.get(), attention_tp_group_.get()});
}

bool ModelRunner::flashinfer_allreduce_enabled() const {
  return group_ && group_->flashinfer_allreduce_enabled();
}

std::uint64_t ModelRunner::flashinfer_allreduce_calls() const {
  return group_ ? group_->flashinfer_allreduce_calls() : 0;
}

void ModelRunner::require_runner_pools(const char *operation) const {
  if (model_owns_cache())
    throw std::logic_error(std::string("ModelRunner::") + operation +
                           ": the model keeps its own KV cache; its request "
                           "slots take KV from the request allocator");
}

void ModelRunner::require_state_slot(std::int64_t state_slot) const {
  if (state_slot < 0 || state_slot >= state_slots_)
    throw std::out_of_range("logical state slot is out of range");
}

bool ModelRunner::begin_kv_sequence(
    std::int64_t state_slot, std::int64_t target_length,
    std::vector<std::int32_t> *token_locations) {
  require_runner_pools("begin_kv_sequence");
  if (!dsa_pools_.empty())
    throw std::logic_error(
        "pooled DSA KV requires shared request-allocator placement via begin_external_sequence");
  if (state_slot < 0 || state_slot >= state_slots_ || target_length < 0) {
    throw std::out_of_range("invalid paged KV sequence request");
  }
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  model_->begin_sequence(state_slot);
  for (const auto &rank : kv_allocations_) {
    if (rank[slot])
      return false;
  }
  for (const auto &rank : state_allocations_) {
    if (rank[slot])
      return false;
  }
  for (const auto &pool : kv_allocators_) {
    if (pool->state_slot_active(state_slot))
      return false;
  }

  std::vector<PagedSequenceAllocation> allocations;
  allocations.reserve(kv_pools_.size());
  for (const auto &pool : kv_allocators_) {
    auto allocation = pool->allocate_sequence(state_slot);
    if (!allocation) {
      for (std::size_t index = 0; index < allocations.size(); ++index) {
        kv_allocators_[index]->release(allocations[index]);
      }
      return false;
    }
    allocations.push_back(*allocation);
  }

  std::vector<std::int32_t> first_locations;
  for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
    auto locations = kv_allocators_[rank]->reserve(allocations[rank], target_length);
    if (!locations) {
      for (std::size_t index = 0; index < allocations.size(); ++index) {
        kv_allocators_[index]->release(allocations[index]);
      }
      return false;
    }
    if (rank == 0) {
      first_locations = std::move(*locations);
    } else if (*locations != first_locations) {
      for (std::size_t index = 0; index < allocations.size(); ++index) {
        kv_allocators_[index]->release(allocations[index]);
      }
      throw std::runtime_error("rank-local paged KV locations diverged");
    }
  }
  for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
    kv_allocators_[rank]->commit(allocations[rank], target_length);
  }
  std::vector<MambaStateAllocation> state_allocations;
  state_allocations.reserve(state_pools_.size());
  for (const auto &pool : state_pools_) {
    auto allocation = pool->allocate();
    if (!allocation) {
      for (std::size_t index = 0; index < state_allocations.size(); ++index) {
        state_pools_[index]->release(state_allocations[index]);
      }
      for (std::size_t index = 0; index < allocations.size(); ++index) {
        kv_allocators_[index]->release(allocations[index]);
      }
      return false;
    }
    if (!state_allocations.empty() &&
        allocation->slot != state_allocations.front().slot) {
      pool->release(*allocation);
      for (std::size_t index = 0; index < state_allocations.size(); ++index) {
        state_pools_[index]->release(state_allocations[index]);
      }
      for (std::size_t index = 0; index < allocations.size(); ++index) {
        kv_allocators_[index]->release(allocations[index]);
      }
      throw std::runtime_error("rank-local Mamba state slots diverged");
    }
    state_allocations.push_back(*allocation);
  }
  for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
    kv_allocations_[rank][slot] = allocations[rank];
    state_allocations_[rank][slot] = state_allocations[rank];
  }
  state_to_recurrent_.select(0, state_slot).fill_(
      static_cast<std::int32_t>(state_allocations.front().slot));
  try {
    model_->prepare_sequence(state_slot, 0, state_allocations.front().slot);
  } catch (...) {
    end_kv_sequence(state_slot);
    throw;
  }
  if (token_locations)
    *token_locations = std::move(first_locations);
  return true;
}

bool ModelRunner::reserve_kv_sequence(
    std::int64_t state_slot, std::int64_t target_length,
    std::vector<std::int32_t> *token_locations) {
  require_runner_pools("reserve_kv_sequence");
  if (state_slot < 0 || state_slot >= state_slots_ || target_length < 0) {
    throw std::out_of_range("invalid paged KV sequence reservation");
  }
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  std::vector<std::int64_t> previous_lengths;
  previous_lengths.reserve(kv_pools_.size());
  for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
    if (!kv_allocations_[rank][slot] || !state_allocations_[rank][slot]) {
      throw std::logic_error(
          "paged KV reservation requires active composite state");
    }
    previous_lengths.push_back(kv_allocators_[rank]->sequence_length(state_slot));
    if (target_length < previous_lengths.back()) {
      throw std::invalid_argument("paged KV reservation cannot shrink");
    }
  }

  std::vector<std::int32_t> first_locations;
  for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
    auto locations =
        kv_allocators_[rank]->reserve(*kv_allocations_[rank][slot], target_length,
                                 token_locations != nullptr);
    if (!locations) {
      for (std::size_t rollback = 0; rollback < rank; ++rollback) {
        kv_allocators_[rollback]->truncate(*kv_allocations_[rollback][slot],
                                      previous_lengths[rollback]);
      }
      return false;
    }
    if (rank == 0) {
      first_locations = std::move(*locations);
    } else if (*locations != first_locations) {
      for (std::size_t rollback = 0; rollback <= rank; ++rollback) {
        kv_allocators_[rollback]->truncate(*kv_allocations_[rollback][slot],
                                      previous_lengths[rollback]);
      }
      throw std::runtime_error("rank-local paged KV locations diverged");
    }
  }
  for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
    kv_allocators_[rank]->commit(*kv_allocations_[rank][slot], target_length);
  }
  if (token_locations)
    *token_locations = std::move(first_locations);
  return true;
}

void ModelRunner::end_kv_sequence(std::int64_t state_slot) {
  if (state_slot < 0 || state_slot >= state_slots_) {
    throw std::out_of_range("paged KV state slot is out of range");
  }
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  model_->end_sequence(state_slot);
  if (request_pool_ && owned_request_rows_.at(slot)) {
    request_pool_->release_rows({*owned_request_rows_[slot]});
    owned_request_rows_[slot].reset();
  }
  std::int64_t recurrent_slot = 0;
  if (model_owns_cache()) {
    if (external_sequences_[slot]) {
      recurrent_slot = external_sequences_[slot]->recurrent_slot;
      external_sequences_[slot].reset();
    }
    model_->prepare_sequence(state_slot, 0, recurrent_slot);
    return;
  }
  if (!state_allocations_.empty() && state_allocations_.front()[slot]) {
    recurrent_slot = state_allocations_.front()[slot]->slot;
  }
  for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
    // An external sequence's KV positions and recurrent slot belong to the
    // request allocator, which may keep their contents in the prefix cache.
    const bool external = kv_allocations_[rank][slot] && kv_allocators_[rank]->external(state_slot);
    if (kv_allocations_[rank][slot]) {
      kv_allocators_[rank]->release(*kv_allocations_[rank][slot]);
      kv_allocations_[rank][slot].reset();
    }
    if (state_allocations_[rank][slot]) {
      if (external)
        state_pools_[rank]->disown(*state_allocations_[rank][slot]);
      else
        state_pools_[rank]->release(*state_allocations_[rank][slot]);
      state_allocations_[rank][slot].reset();
    }
  }
  external_sequences_[slot].reset();
  state_to_recurrent_.index({state_slot}).zero_();
  model_->prepare_sequence(state_slot, 0, recurrent_slot);
}

std::int64_t ModelRunner::kv_page_size() const noexcept {
  return kv_pools_.empty() ? 0 : kv_pools_.front()->page_size();
}

std::int64_t ModelRunner::kv_page_count() const noexcept {
  return kv_pools_.empty() ? 0 : kv_pools_.front()->page_count();
}

std::int64_t ModelRunner::kv_available_pages() const noexcept {
  return kv_pools_.empty() ? 0 : kv_allocators_.front()->available_pages();
}

std::int64_t ModelRunner::kv_available_tokens() const noexcept {
  return kv_pools_.empty() ? 0 : kv_allocators_.front()->available_tokens();
}

std::int64_t ModelRunner::kv_sequence_length(std::int64_t state_slot) const {
  if (state_slot < 0 || state_slot >= state_slots_) {
    throw std::out_of_range("logical state slot is out of range");
  }
  if (model_owns_cache()) {
    const auto &sequence =
        external_sequences_[static_cast<std::size_t>(state_slot)];
    return sequence ? static_cast<std::int64_t>(sequence->locations.size()) : 0;
  }
  if (!external_sequences_.empty() &&
      external_sequences_[static_cast<std::size_t>(state_slot)])
    return static_cast<std::int64_t>(request_token_locations(state_slot).size());
  const std::int64_t length = kv_allocators_.front()->sequence_length(state_slot);
  for (std::size_t rank = 1; rank < kv_pools_.size(); ++rank) {
    if (kv_allocators_[rank]->sequence_length(state_slot) != length) {
      throw std::logic_error("rank-local paged KV lengths diverged");
    }
  }
  return length;
}

std::int64_t ModelRunner::kv_page_table_entries() const {
  if (model_owns_cache()) {
    std::int64_t entries = 0;
    for (const auto &sequence : external_sequences_)
      if (sequence) entries += static_cast<std::int64_t>(sequence->locations.size());
    return entries;
  }
  return kv_allocators_.front()->page_table_entries();
}

std::span<const std::int32_t>
ModelRunner::request_token_locations(std::int64_t state_slot) const {
  require_state_slot(state_slot);
  const auto &sequence = external_sequences_[static_cast<std::size_t>(state_slot)];
  if (!sequence) return {};
  return sequence->locations;
}

const at::Tensor &ModelRunner::kv_page_table() const {
  if (kv_pools_.empty()) {
    throw std::logic_error("ModelRunner has no paged KV pool");
  }
  return kv_pools_.front()->page_table();
}

std::int64_t ModelRunner::recurrent_state_slot(std::int64_t state_slot) const {
  require_state_slot(state_slot);
  if (model_owns_cache()) {
    const auto &sequence = external_sequences_[static_cast<std::size_t>(state_slot)];
    if (!sequence)
      throw std::logic_error("logical state slot has no sequence");
    return sequence->recurrent_slot;
  }
  const auto &allocation =
      state_allocations_.front()[static_cast<std::size_t>(state_slot)];
  if (!allocation) {
    throw std::logic_error("logical state slot has no Mamba state allocation");
  }
  return allocation->slot;
}

std::int64_t ModelRunner::mamba_state_capacity() const noexcept {
  return state_pools_.empty() ? 0 : state_pools_.front()->capacity();
}

std::int64_t ModelRunner::mamba_state_available() const noexcept {
  return state_pools_.empty() ? 0 : state_pools_.front()->available();
}

bool ModelRunner::kv_state_slot_cleared(std::int64_t state_slot) const {
  require_state_slot(state_slot);
  if (model_owns_cache())
    return !external_sequences_[static_cast<std::size_t>(state_slot)].has_value();
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  for (const auto &rank : kv_allocations_) {
    if (rank[slot])
      return false;
  }
  return kv_pools_.front()
             ->page_table()
             .select(0, state_slot)
             .count_nonzero()
             .item<std::int64_t>() == 0;
}

bool ModelRunner::mamba_state_slot_cleared(std::int64_t state_slot) const {
  require_state_slot(state_slot);
  if (model_owns_cache())
    return !external_sequences_[static_cast<std::size_t>(state_slot)].has_value();
  if (state_allocations_.empty()) {
    throw std::out_of_range("logical state slot is out of range");
  }
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  return std::all_of(
      state_allocations_.begin(), state_allocations_.end(),
      [slot](const auto &rank) { return !rank[slot].has_value(); });
}

void ModelRunner::copy_recurrent_state(std::int64_t source_state_slot,
                                       std::int64_t target_state_slot) {
  if (source_state_slot < 0 || source_state_slot >= state_slots_ ||
      target_state_slot < 0 || target_state_slot >= state_slots_) {
    throw std::out_of_range("logical state copy slot is out of range");
  }
  if (model_owns_cache()) {
    copy_recurrent_slot(recurrent_state_slot(source_state_slot),
                        recurrent_state_slot(target_state_slot));
    return;
  }
  const std::size_t source = static_cast<std::size_t>(source_state_slot);
  const std::size_t target = static_cast<std::size_t>(target_state_slot);
  for (std::size_t rank = 0; rank < state_pools_.size(); ++rank) {
    if (!state_allocations_[rank][source] ||
        !state_allocations_[rank][target]) {
      throw std::logic_error(
          "Mamba state copy requires active source and target");
    }
    state_pools_[rank]->copy(*state_allocations_[rank][source],
                             *state_allocations_[rank][target]);
  }
}

void ModelRunner::truncate_kv_sequence(std::int64_t state_slot,
                                       std::int64_t length) {
  require_state_slot(state_slot);
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  if (model_owns_cache()) {
    auto &sequence = external_sequences_[slot];
    if (!sequence || length < 0 ||
        length > static_cast<std::int64_t>(sequence->locations.size()))
      throw std::invalid_argument("invalid KV truncation for the sequence");
    sequence->locations.resize(static_cast<std::size_t>(length));
    return;
  }
  if (external_sequences_[slot]) {
    const auto &sequence = *external_sequences_[slot];
    if (length < 0 ||
        length > static_cast<std::int64_t>(sequence.locations.size())) {
      throw std::invalid_argument(
          "invalid KV truncation for external sequence " +
          std::to_string(state_slot) + ": requested " +
          std::to_string(length) + ", placed " +
          std::to_string(sequence.locations.size()));
    }
    for (const auto &rank : kv_allocations_) {
      if (!rank[slot])
        throw std::logic_error("KV truncation requires an active sequence");
    }
    // The request allocator owns every placed location, including the
    // speculative lookahead past the committed length. Lower only the pool's
    // committed extent; retaining the host mirror lets an overlapped step
    // reuse the already placed suffix, matching PagedAttentionKvPool's
    // external-sequence contract.
    for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
      kv_allocators_[rank]->truncate(*kv_allocations_[rank][slot], length);
    }
    return;
  }
  for (const auto &rank : kv_allocations_) {
    if (!rank[slot])
      throw std::logic_error("KV truncation requires an active sequence");
  }
  for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank)
    kv_allocators_[rank]->truncate(*kv_allocations_[rank][slot], length);
}

bool ModelRunner::kv_sequence_active(std::int64_t state_slot) const {
  if (model_owns_cache())
    return !external_sequences_.empty() &&
           external_sequences_[static_cast<std::size_t>(state_slot)].has_value();
  return !kv_allocations_.empty() &&
         kv_allocations_.front()[static_cast<std::size_t>(state_slot)]
             .has_value();
}

bool ModelRunner::recurrent_state_active(std::int64_t state_slot) const {
  if (model_owns_cache())
    return kv_sequence_active(state_slot);
  return !state_allocations_.empty() &&
         state_allocations_.front()[static_cast<std::size_t>(state_slot)]
             .has_value();
}

bool ModelRunner::has_active_sequences() const {
  if (model_owns_cache())
    return std::any_of(external_sequences_.begin(), external_sequences_.end(),
                       [](const auto &sequence) { return sequence.has_value(); });
  return std::any_of(kv_allocations_.begin(), kv_allocations_.end(),
                     [](const auto &rank) {
                       return std::any_of(rank.begin(), rank.end(),
                                          [](const auto &allocation) {
                                            return allocation.has_value();
                                          });
                     });
}

void ModelRunner::copy_recurrent_slot(std::int64_t source, std::int64_t target) {
  if (model_owns_cache()) {
    model_->copy_recurrent_slot(source, target);
    return;
  }
  for (const auto &pool : state_pools_) pool->copy_slot(source, target);
  model_->recurrent_slot_changed(target);
}

void ModelRunner::clear_recurrent_slot(std::int64_t slot) {
  if (model_owns_cache()) {
    model_->clear_recurrent_slot(slot);
    return;
  }
  for (const auto &pool : state_pools_) pool->clear_slot(slot);
  model_->recurrent_slot_changed(slot);
}

void ModelRunner::begin_external_sequence(std::int64_t state_slot,
                                          std::int64_t recurrent_slot,
                                          std::int64_t prefix_length) {
  if (state_slot <= 0 || state_slot >= state_slots_ || prefix_length < 0)
    throw std::out_of_range("invalid external sequence request");
  const auto slot = static_cast<std::size_t>(state_slot);
  bool newly_owned = false;
  if (request_pool_ && !request_pool_->active({state_slot, request_pool_->generations().at(slot)})) {
    auto row = request_pool_->allocate_row(state_slot);
    if (!row) throw std::logic_error("request row is unavailable");
    owned_request_rows_.at(slot) = *row;
    newly_owned = true;
  }
  try {
    if (model_owns_cache()) {
      if (external_sequences_[slot])
        throw std::logic_error("external sequence slot is already active");
      external_sequences_[slot] = ExternalSequence{recurrent_slot,
          std::vector<std::int32_t>(dynamic_cast<DraftExecutable*>(model_.get()) ? prefix_length : 0)};
      model_->prepare_sequence(state_slot, prefix_length, recurrent_slot);
      model_->begin_external_sequence(state_slot, prefix_length);
      return;
    }
    for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
      if (kv_allocations_[rank][slot] || state_allocations_[rank][slot])
        throw std::logic_error("external sequence slot is already active");
    }
    std::vector<PagedSequenceAllocation> kv_allocations;
    std::vector<MambaStateAllocation> state_allocations;
    kv_allocations.reserve(kv_pools_.size());
    state_allocations.reserve(state_pools_.size());
    try {
      for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
        auto allocation = kv_allocators_[rank]->allocate_external_sequence(state_slot);
        if (!allocation)
          throw std::logic_error("external sequence KV slot is busy");
        kv_allocations.push_back(*allocation);
        state_allocations.push_back(state_pools_[rank]->adopt(recurrent_slot));
      }
    } catch (...) {
      for (std::size_t rank = 0; rank < state_allocations.size(); ++rank)
        state_pools_[rank]->disown(state_allocations[rank]);
      for (std::size_t rank = 0; rank < kv_allocations.size(); ++rank)
        kv_allocators_[rank]->release(kv_allocations[rank]);
      throw;
    }
    for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
      kv_allocations_[rank][slot] = kv_allocations[rank];
      state_allocations_[rank][slot] = state_allocations[rank];
    }
    external_sequences_[slot] = ExternalSequence{recurrent_slot, {}};
    // Update the device mapping without a host wait. Scalar index_put_ copies a
    // CPU scalar and synchronizes the CUDA stream; fill_ enqueues the same
    // value directly on the current device stream.
    state_to_recurrent_.select(0, state_slot).fill_(static_cast<std::int32_t>(recurrent_slot));
    // The row starts a new request, so its ReplaySSM spec-verify cursors
    // restart, on the same stream and before the request's first forward.
    for (const auto &pool : state_pools_) pool->reset_replayssm_spec_row(state_slot);
    model_->prepare_sequence(state_slot, prefix_length, recurrent_slot);
    model_->begin_external_sequence(state_slot, prefix_length);
  } catch (...) {
    if (newly_owned) {
      request_pool_->release_rows({*owned_request_rows_[slot]});
      owned_request_rows_[slot].reset();
    }
    throw;
  }
}

void ModelRunner::assign_kv_locations(std::int64_t state_slot, std::int64_t start,
                                      std::span<const std::int32_t> locations) {
  require_state_slot(state_slot);
  const auto slot = static_cast<std::size_t>(state_slot);
  if (model_owns_cache()) {
    auto &sequence = external_sequences_[slot];
    if (!sequence)
      throw std::logic_error("KV placement for an inactive sequence");
    if (start < 0 || start > static_cast<std::int64_t>(sequence->locations.size()))
      throw std::invalid_argument("KV placement leaves a gap in the sequence");
    const auto end = static_cast<std::size_t>(start) + locations.size();
    if (sequence->locations.size() < end) sequence->locations.resize(end);
    std::copy(locations.begin(), locations.end(),
              sequence->locations.begin() + static_cast<std::ptrdiff_t>(start));
    if (request_pool_ && owned_request_rows_.at(slot)) {
      const RequestToTokenPool::RowWrite write{*owned_request_rows_[slot], start, locations};
      request_pool_->write({&write, 1});
    }
    model_->assign_kv_locations(state_slot, start, locations);
    return;
  }
  auto &sequence = external_sequences_[slot];
  if (!sequence)
    throw std::logic_error("external KV placement has no host mirror");
  if (start < 0 || start > static_cast<std::int64_t>(sequence->locations.size()))
    throw std::invalid_argument("KV placement leaves a gap in the sequence");
  for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
    if (!kv_allocations_[rank][slot])
      throw std::logic_error("KV placement for an inactive sequence");
    kv_allocators_[rank]->assign_locations(*kv_allocations_[rank][slot], start,
                                      locations,
                                      external_kv_device_mapping_);
  }
  const auto end = static_cast<std::size_t>(start) + locations.size();
  if (sequence->locations.size() < end) sequence->locations.resize(end);
  std::copy(locations.begin(), locations.end(),
            sequence->locations.begin() + static_cast<std::ptrdiff_t>(start));
  if (request_pool_ && owned_request_rows_.at(slot)) {
    const RequestToTokenPool::RowWrite write{*owned_request_rows_[slot], start, locations};
    request_pool_->write({&write, 1});
  }
  model_->assign_kv_locations(state_slot, start, locations);
}

at::Tensor
ModelRunner::recurrent_state_indices(const at::Tensor &state_indices) const {
  require_runner_pools("recurrent_state_indices");
  if (!state_indices.defined() || state_indices.device() != device_ ||
      state_indices.scalar_type() != at::kInt) {
    throw std::invalid_argument("invalid logical recurrent-state indices");
  }
  return state_to_recurrent_.index_select(0, state_indices.to(at::kLong))
      .to(at::kInt);
}

void ModelRunner::ensure_kv_capacity(std::int64_t state_slot,
                                     std::int64_t target_length) {
  require_runner_pools("ensure_kv_capacity");
  if (state_slot < 0 || state_slot >= state_slots_) {
    throw std::out_of_range("paged KV state slot is out of range");
  }
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  if (external_sequences_[slot]) {
    if (target_length < 0 ||
        target_length > static_cast<std::int64_t>(
                            external_sequences_[slot]->locations.size())) {
      throw std::logic_error(
          "paged KV position " + std::to_string(target_length - 1) +
          " was not placed by the request allocator");
    }
    for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
      if (!kv_allocations_[rank][slot] || !state_allocations_[rank][slot]) {
        throw std::logic_error(
            "external KV and Mamba state ownership diverged");
      }
    }
    return;
  }
  if (!kv_allocations_.front()[slot]) {
    if (!begin_kv_sequence(state_slot, target_length)) {
      throw std::runtime_error("paged KV pool is out of memory");
    }
    return;
  }
  if (!state_allocations_.front()[slot]) {
    throw std::logic_error("KV and Mamba state ownership diverged");
  }
  for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
    if (!kv_allocations_[rank][slot]) {
      throw std::logic_error("rank-local paged KV ownership diverged");
    }
    if (kv_allocators_[rank]->reserved_length(state_slot) < target_length &&
        !kv_allocators_[rank]->reserve(*kv_allocations_[rank][slot], target_length,
                                  false)) {
      throw std::runtime_error("paged KV pool is out of memory");
    }
    if (kv_allocators_[rank]->sequence_length(state_slot) < target_length) {
      kv_allocators_[rank]->commit(*kv_allocations_[rank][slot], target_length);
    }
  }
}

void ModelRunner::ensure_kv_capacity(const at::Tensor &state_indices,
                                     const at::Tensor &positions) {
  // The graph runner's warm-up and capture run on the never-allocated padding
  // slot; replay capacity is reserved per batch before the graph replays.
  if (get_is_capture_mode())
    return;
  const at::Tensor states =
      state_indices.to(at::kLong).to(at::kCPU).contiguous().flatten();
  const at::Tensor logical =
      (positions.dim() == 2 ? positions.select(0, 0) : positions)
          .to(at::kLong)
          .to(at::kCPU)
          .contiguous()
          .flatten();
  if (states.numel() == 1) {
    ensure_kv_capacity(
        states.item<std::int64_t>(),
        logical.numel() == 0 ? 0 : logical.max().item<std::int64_t>() + 1);
    return;
  }
  if (states.numel() != logical.numel()) {
    throw std::invalid_argument(
        "paged KV state and position counts are incompatible");
  }
  for (std::int64_t index = 0; index < states.numel(); ++index) {
    ensure_kv_capacity(states[index].item<std::int64_t>(),
                       logical[index].item<std::int64_t>() + 1);
  }
}

void ModelRunner::validate_state_slots(const ForwardBatch &batch) const {
  if (batch.req_pool_indices_cpu.size() !=
      static_cast<std::size_t>(batch.batch_size)) {
    throw std::invalid_argument(
        "ForwardBatch is missing the request-slot CPU mirror");
  }
  for (std::int64_t slot : batch.req_pool_indices_cpu) {
    if (slot < 0 || slot >= state_slots_) {
      throw std::out_of_range("ForwardBatch request slot is out of range");
    }
  }
}

ModelRunnerOutput ModelRunner::forward(ForwardBatch &batch,
                                       std::int64_t split_forward_count) {
  require_stage(Stage::kAttentionBackends, "forward");
  std::optional<ForwardContextScope> forward_context;
  if (attention_backend_)
    forward_context.emplace(ForwardContext{.attn_backend = *attention_backend_,
        .is_prefill = batch.is_extend_in_batch || batch.forward_mode == ForwardMode::EXTEND});
  if (split_forward_count <= 0) {
    throw std::invalid_argument("split_forward_count must be positive");
  }
  if (kv_pools_.empty()) {
    // The model keeps its own cache: the batch goes to it unchanged.
    ++forward_pass_id_;
    ModelRunnerOutput output = forward_raw(batch, split_forward_count);
    output.forward_pass_id = forward_pass_id_;
    return output;
  }
  if (!batch.device.is_cuda() || batch.device != device_ ||
      !batch.all_tensors_on_device()) {
    throw std::invalid_argument(
        "ModelRunner received metadata on the wrong CUDA device");
  }
  ++forward_pass_id_;

  if ((is_idle(batch.forward_mode) && !dp_attention_) || is_prebuilt(batch.forward_mode)) {
    ModelRunnerOutput output;
    output.logits_output.next_token_logits =
        at::empty({0, model_->vocab_size()},
                  at::TensorOptions().device(device_).dtype(at::kFloat));
    output.state_updated = false;
    output.forward_pass_id = forward_pass_id_;
    return output;
  }

  validate_state_slots(batch);
  for (std::int64_t request = 0; request < batch.batch_size; ++request) {
    ensure_kv_capacity(batch.req_pool_indices_cpu[request],
                       batch.seq_lens_cpu[request]);
  }
  ModelRunnerOutput output = forward_raw(batch, split_forward_count);
  output.forward_pass_id = forward_pass_id_;
  return output;
}

ModelRunnerOutput ModelRunner::forward_raw(ForwardBatch& batch,
                                            std::int64_t split_forward_count) {
  if (!batch.mm_inputs.empty()) model_->prepare_multimodal_inputs(batch);
  const auto run = [&]() -> ModelRunnerOutput {
    batch.prefill_cuda_graph_num_tokens = 0;
    const bool mlp_sync = dp_attention_ && batch.global_num_tokens_cpu.has_value();
    if (speculative_graph_runner_)
      if (auto result = speculative_graph_runner_->forward_target(batch)) return std::move(*result);
    if (is_cuda_graph(batch.forward_mode) && decode_graph_runner_ &&
        decode_graph_runner_->can_run_graph(batch)) {
      model_->prepare_decode_graph(batch, decode_graph_runner_->replay_batch_size(batch));
      ModelRunnerOutput output;
      output.logits_output.next_token_logits = decode_graph_runner_->execute_unplanned(batch);
      output.can_run_graph = true;
      output.state_updated = true;
      return output;
    }
    // Under attention DP this flag carries the min-reduced decode vote, but
    // backends read it as a planned replay, so an eager forward (no bucket
    // covers the gathered rows) must not present it.
    if (dp_attention_) batch.can_run_decode_cuda_graph = false;
    if (mlp_sync) {
      if (!attention_backend_)
        throw std::logic_error("DP eager preparation requires an attention backend");
      const auto* custom = group_ ? group_->custom_all_reduce() : nullptr;
      const auto prefill_buckets = prefill_graph_runner_
          ? std::span<const std::int64_t>(prefill_graph_runner_->captured_num_tokens())
          : std::span<const std::int64_t>{};
      batch.prepare_mlp_sync_batch(*dp_attention_,
          attention_backend_->get_cuda_graph_seq_len_fill_value(), package_kernels_,
          custom ? custom->layout().max_size : 0, prefill_buckets, false,
          attention_backend_.get(), tp_cpu_group_ ? &tp_cpu_group_ : nullptr);
    }
    if (prefill_graph_runner_ && prefill_graph_runner_->can_run_graph(batch)) {
      batch.prefill_cuda_graph_num_tokens =
          prefill_graph_runner_->padded_num_tokens(batch.input_ids.numel());
    }
    // Plan the attention metadata of an eager forward unless the batch already
    // carries it. A prefill graph replay plans its own (PrefillCudaGraphRunner
    // replay_prepare).
    if (attention_backend_ && !is_idle(batch.forward_mode) &&
        batch.prefill_cuda_graph_num_tokens == 0 && batch.needs_forward_metadata_init()) {
      attention_backend_->init_forward_metadata(batch);
      batch.mark_forward_metadata_ready();
    }
    auto output = model_->forward(batch, split_forward_count);
    if (mlp_sync) batch.post_forward_mlp_sync_batch(output.logits_output);
    if (prefill_graph_runner_)
      output.can_run_graph = batch.prefill_cuda_graph_num_tokens > 0;
    return output;
  };
  const auto traced = [&](ModelRunnerOutput output) {
    memory_trace_forward(device_.index(), to_string(batch.forward_mode),
                         batch.input_ids.defined() ? batch.input_ids.numel() : 0, batch.batch_size);
    return output;
  };
  if (!device_timer_) return traced(run());
  std::string category(to_string(batch.forward_mode));
  for (auto& character : category)
    if (character >= 'A' && character <= 'Z') character += 'a' - 'A';
  return traced(device_timer_->wrap(std::move(category), run));
}

void ModelRunner::reset_state() {
  model_->clear_multimodal_cache();
  for (auto &rank : kv_allocations_) {
    for (auto &allocation : rank)
      allocation.reset();
  }
  for (const auto &allocator : kv_allocators_)
    allocator->clear();
  for (auto &rank : state_allocations_) {
    for (auto &allocation : rank)
      allocation.reset();
  }
  for (const auto &pool : state_pools_)
    pool->clear();
  if (state_to_recurrent_.defined())
    state_to_recurrent_.zero_();
  for (auto &sequence : external_sequences_)
    sequence.reset();
  model_->reset_state();
  for (auto& row : owned_request_rows_) {
    if (row && request_pool_->active(*row)) request_pool_->release_rows({*row});
    row.reset();
  }
  if (request_pool_) request_pool_->clear();
}

} // namespace qvac_grid
