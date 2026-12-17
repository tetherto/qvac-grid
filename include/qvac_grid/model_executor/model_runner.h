#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "qvac_grid/model_executor/executable_model.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/model_executor/graph_memory_pool.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/mem_cache/request_to_token_pool.h"
#include "qvac_grid/model_executor/model_runner_output.h"
#include "qvac_grid/mem_cache/paged_sequence_allocator.h"
#include "qvac_grid/sampling/sampler.h"
#include "qvac_grid/speculative/speculative_model.h"
#include "qvac_grid/observability/device_timer.h"
#include "qvac_grid/model_executor/memory_usage.h"
#include "qvac_grid/model_executor/spec_aux_hidden_state.h"
#include "qvac_grid/eplb/expert_location.h"

namespace qvac_grid {

struct FlashinferAllreduceRendezvous;
class ModelRunner;
class NcclGroup;
class ParallelGraphCapture;
class AotKernelPackage;
class DecodeGraphRunner;
class PrefillCudaGraphRunner;
class SpeculativeDraftModel;
struct SpeculativeDpStep;
class OverlapDecodeRelay;

struct ModelRunnerConfig {
  SpecAuxHiddenStateConfig spec_aux_config;
  std::vector<int> devices;
  // Request state slots; slot 0 is the padding slot.
  std::int64_t state_slots = 0;
  std::int64_t max_sequence_length = 0;
  // KV token capacity; 0 = max_sequence_length.
  std::int64_t max_total_tokens = 0;
  // Recurrent-state slots (max_mamba_cache_size); 0 = one per request slot.
  std::int64_t recurrent_slots = 0;
  // Draft workers and specialized configurators supply the same request table.
  std::shared_ptr<RequestToTokenPool> request_pool;
  // init_torch_distributed: one local CUDA device per rank. Draft runners
  // reuse their target's group.
  bool init_collectives = true;
  // Adopt the shared init_torch_distributed memory baseline. Capture it
  // after group initialization, before model/sampler stream construction.
  // Other adapters retain their existing profiling phase until migrated.
  bool profile_memory_before_load = false;
  // Target-only model metadata, initialized after the baseline and before
  // constructing weights.
  std::optional<ExpertLocationConfig> expert_location;
  bool enable_torch_symm_mem = false;
  // The group's custom communicator is initialized before the memory baseline.
  // Adapters adopting shared profiling supply its kernel package.
  const AotKernelPackage* collective_package = nullptr;
  bool disable_custom_all_reduce = false;
  // With init_collectives false: the target runner's already initialized group.
  std::shared_ptr<NcclGroup> group;
  // FlashInfer all-reduce fusion module; empty runs every all-reduce on NCCL.
  std::string communication_module;
  std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous;
  std::int64_t communication_max_tokens = 128;
  std::int64_t communication_hidden_size = 0;
  // The shared Sampler: the kernel package it launches from, --random-seed
  // and the resolved --sampling-backend. Null kernels: no Sampler (a model
  // that still samples on its own).
  const PackageKernels *sampling_kernels = nullptr;
  std::uint64_t random_seed = 0;
  SamplingBackend sampling_backend = SamplingBackend::kFlashInfer;
  // Published one-node attention geometry. No served adapter activates this
  // until its layer boundaries, graphs and speculative hooks are integrated.
  std::optional<DpAttentionConfig> dp_attention;
  // With init_collectives false, reuse the target's attention group. DP1
  // aliases group; DP>1 drafts must retain the target's subgroup explicitly.
  std::shared_ptr<NcclGroup> attention_tp_group;
};

// How a model is built on a ModelRunner, once the runner owns its devices
// and group. Its weights load in initialize() and its pools in
// alloc_memory_pool().
struct ModelFactory {
  std::function<std::unique_ptr<ExecutableModel>(ModelRunner &)> make_model;
};

// One rank's model, the TP group, the KV and recurrent-state pools sized from
// the model's ModelMemoryLayout, the request state slots, and forward
// dispatch. Model classes reach the pools and the group through it; it
// reaches the model only through ExecutableModel.
class SpeculativeCudaGraphRunner;

class ModelRunner final {
public:
  // Construction owns init_torch_distributed; initialize_model builds the
  // model after that group exists. initialize loads weights before pools,
  // attention backends and graphs are initialized.
  explicit ModelRunner(ModelRunnerConfig config);
  void initialize_model(const ModelFactory &factory);
  ModelRunner(ModelRunnerConfig config, const ModelFactory &factory);
  // A draft is a complete ExecutableModel with typed execution dispatch.
  // Ordinary forward rejects missing draft inputs; no nullable target model.
  ModelRunner(ModelRunnerConfig, std::unique_ptr<SpeculativeDraftModel>);
  // Draft bootstrap/load_model reads available memory with empty_cache=True
  // before constructing its parameters, while retaining the target baseline.
  void initialize_draft_model(
      const std::function<std::unique_ptr<SpeculativeDraftModel>(ModelRunner&)>&);
  void bind_draft_pools(std::shared_ptr<RequestToTokenPool>, std::shared_ptr<DSATokenToKVPool>);
  void bind_draft_paged_pools();
  void set_draft_dp_step(const SpeculativeDpStep*);
  void draft_forward_idle(ForwardMode, std::int64_t, AttentionBackend&);
  ForwardBatch draft_graph_batch(ForwardMode, const at::Tensor&, const at::Tensor&,
                                const at::Tensor& selected = {},
                                const at::Tensor& draft_prefix_lens = {}) const;
  std::vector<ForwardBatch> draft_chain_batches(const PackageKernels&,
      const at::Tensor& bases, const at::Tensor& slots, std::size_t drafts) const;
  AttentionBackend& draft_attention_backend(std::size_t step, std::size_t drafts);
  AttentionBackend& draft_extend_attention_backend();
  SpeculativeDraftOutput draft_prefill(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      std::span<const std::int64_t>, std::span<const std::int64_t>, std::span<const std::int32_t>,
      const at::Tensor& input_embeds = {});
  at::Tensor draft_chain(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const SpeculativeStepState&, std::size_t, std::span<ForwardBatch>);
  SpeculativeDraftOutput draft_extend(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, ForwardBatch&);
  SpeculativeStepState draft_step_state_rows() const;
  SpeculativeStepState draft_step_state() const;
  bool reserve_draft_sequence(std::int64_t, std::int64_t);
  void truncate_draft_sequence(std::int64_t, std::int64_t);
  std::int64_t draft_sequence_length(std::int64_t) const;
  ~ModelRunner();

  ModelRunner(const ModelRunner &) = delete;
  ModelRunner &operator=(const ModelRunner &) = delete;

  [[nodiscard]] ExecutableModel &model() noexcept { return *model_; }
  [[nodiscard]] std::int64_t pre_model_load_available_bytes() const;
  [[nodiscard]] const std::optional<ExpertLocationMetadata>& expert_location_metadata() const {
    return expert_location_metadata_;
  }
  [[nodiscard]] const ExecutableModel &model() const noexcept {
    return *model_;
  }
  [[nodiscard]] std::string_view architecture() const noexcept;
  [[nodiscard]] bool dp_attention_enabled() const noexcept { return dp_attention_.has_value(); }
  const std::optional<DpAttentionConfig>& dp_attention_config() const noexcept { return dp_attention_; }
  // The TP host exchange for prepare_mlp_sync_batch's late-layer row
  // exchange; the scheduler installs it.
  void set_tp_cpu_group(TpCpuAllGather group) { tp_cpu_group_ = std::move(group); }
  // Speculative phases have already staged immutable attention/pool metadata.
  // Execute through the same model boundary without scheduler KV allocation
  // or ordinary graph selection (the phase runner owns capture/replay).
  ModelRunnerOutput forward_prepared(ForwardBatch&);
  // Decode graph runner's model-forward tail, also used by prepared phase
  // warmups. Ordinary eager forwards never invoke these hooks.
  using CaptureTailHook = std::function<void(ModelRunner&, const ModelRunnerOutput&,
      const ForwardBatch&, std::int64_t)>;
  std::vector<CaptureTailHook> capture_tail_hooks;
  ModelRunnerOutput forward_prepared_capture(ForwardBatch&);
  void set_draft_attention_backends(std::vector<std::unique_ptr<AttentionBackend>>,
                                    std::unique_ptr<AttentionBackend> extend);

  // Startup, in order; each phase requires the previous one.
  // ModelRunner.initialize: the model's weights.
  void initialize();
  // ModelRunner.alloc_memory_pool: the model sizes and allocates its pools.
  void alloc_memory_pool();
  // ModelRunner.init_attention_backends: the model's backend over the pools,
  // or one its worker built from the same registry (null: none).
  void init_attention_backends();
  void init_attention_backends(std::unique_ptr<AttentionBackend> backend);
  // ModelRunner.init_cuda_graphs: the runner builds, captures and owns the
  // prefill and decode graph runners from the model's CudaGraphInit, and
  // records their memory (graph_memory_usage).
  void init_cuda_graphs();
  void init_cuda_graphs(CudaGraphInit init);
  enum class Stage : std::uint8_t {
    kConstructed, kInitialized, kMemoryPool, kAttentionBackends, kCudaGraphs };
  [[nodiscard]] Stage stage() const noexcept { return stage_; }

  ModelMemoryUsage memory_usage;
  const SpecAuxHiddenStateConfig& spec_aux_config() const noexcept { return spec_aux_config_; }
  void set_device_timer(std::shared_ptr<DeviceTimer> timer) { device_timer_ = std::move(timer); }
  [[nodiscard]] DeviceTimer* device_timer() const { return device_timer_.get(); }
  [[nodiscard]] DecodeGraphRunner* decode_graph_runner() noexcept { return decode_graph_runner_.get(); }
  [[nodiscard]] PrefillCudaGraphRunner* prefill_graph_runner() noexcept { return prefill_graph_runner_.get(); }
  [[nodiscard]] std::vector<std::int64_t> captured_prefill_buckets() const;
  // Speculative graph runners belong to the speculative worker; installed
  // once the backends exist.
  void set_speculative_graph_runner(std::unique_ptr<SpeculativeCudaGraphRunner> runner);
  [[nodiscard]] SpeculativeCudaGraphRunner* speculative_graph_runner() noexcept {
    return speculative_graph_runner_.get();
  }
  void release_speculative_graphs();
  // Also returns a started runner to init_cuda_graphs (recapture).
  void release_cuda_graphs();
  [[nodiscard]] AttentionBackend* attention_backend() noexcept {
    return attention_backend_.get();
  }
  // The runner's pools (KVCacheConfigurator.configure), allocated by the
  // model's alloc_memory_pool once its capacities are resolved, before its
  // layer storage is registered or graphs are captured.
  void init_memory_pool(const ModelMemoryLayout &layout,
                        std::int64_t max_total_tokens,
                        std::int64_t recurrent_slots);
  void configure_request_capacity(std::int64_t state_slots);
  void bind_request_pool(std::shared_ptr<RequestToTokenPool> pool);
  const std::shared_ptr<RequestToTokenPool>& request_pool() const;


  [[nodiscard]] ModelRunnerOutput forward(ForwardBatch &batch,
                                          std::int64_t split_forward_count = 1);
  // The shared sampler; throws when the runner has none.
  [[nodiscard]] Sampler &sampler();
  [[nodiscard]] OverlapDecodeRelay& decode_relay();
  // Ordinary overlap decode with scheduler-owned request/KV placement. Device
  // inputs let the first decode launch before collecting its prefill. Under DP
  // attention `mlp_sync` is the batch the launch synchronized; the global vote
  // then selects graph or eager.
  [[nodiscard]] DecodeStep launch_decode_step(
      std::span<const std::int64_t> slots, std::span<const std::int64_t> positions,
      std::span<const std::int64_t> seeds, std::span<const std::int64_t> tracks,
      const SamplingBatchInfo*, const DecodeInput* input = nullptr,
      const ScheduleBatch* mlp_sync = nullptr);
  // The root device's kernel package (ModelRunnerConfig::sampling_kernels),
  // available while the model is built; throws when the runner has none.
  [[nodiscard]] const PackageKernels &package_kernels() const;
  // A forward pass run outside forward() (an overlapped step).
  std::uint64_t begin_forward_pass() noexcept { return ++forward_pass_id_; }
  [[nodiscard]] std::uint64_t forward_pass_id() const noexcept {
    return forward_pass_id_;
  }
  void reset_state();
  void shutdown_collectives();
  [[nodiscard]] bool flashinfer_allreduce_enabled() const;
  [[nodiscard]] std::uint64_t flashinfer_allreduce_calls() const;

  [[nodiscard]] const std::vector<int> &devices() const noexcept {
    return devices_;
  }
  [[nodiscard]] const at::Device &device() const noexcept { return device_; }
  [[nodiscard]] std::int64_t state_slots() const noexcept {
    return state_slots_;
  }
  [[nodiscard]] std::int64_t max_sequence_length() const noexcept {
    return max_sequence_length_;
  }
  [[nodiscard]] const std::shared_ptr<NcclGroup> &group() const noexcept {
    return group_;
  }
  [[nodiscard]] const std::shared_ptr<NcclGroup>& attention_tp_group() const noexcept {
    return attention_tp_group_;
  }
  // parallel_state.graph_capture over this runner's TP and attention-TP
  // groups; hold it across a whole CUDA-graph capture, then finish it.
  [[nodiscard]] ParallelGraphCapture graph_capture() const;
  [[nodiscard]] const std::vector<std::shared_ptr<PagedAttentionKvPool>> &
  kv_pools() const noexcept {
    return kv_pools_;
  }
  [[nodiscard]] const std::vector<std::shared_ptr<DSATokenToKVPool>>&
  dsa_pools() const noexcept { return dsa_pools_; }
  [[nodiscard]] const std::vector<std::shared_ptr<MambaStatePool>> &
  state_pools() const noexcept {
    return state_pools_;
  }

  // Request state slots. A slot's sequence owns KV positions on every rank
  // and one recurrent-state slot.
  [[nodiscard]] bool
  begin_kv_sequence(std::int64_t state_slot, std::int64_t target_length,
                    std::vector<std::int32_t> *token_locations = nullptr);
  [[nodiscard]] bool
  reserve_kv_sequence(std::int64_t state_slot, std::int64_t target_length,
                      std::vector<std::int32_t> *token_locations = nullptr);
  // Shortens the sequence's committed KV on every rank.
  void truncate_kv_sequence(std::int64_t state_slot, std::int64_t length);
  void end_kv_sequence(std::int64_t state_slot);
  [[nodiscard]] bool kv_sequence_active(std::int64_t state_slot) const;
  [[nodiscard]] bool recurrent_state_active(std::int64_t state_slot) const;
  // True while any slot holds KV.
  [[nodiscard]] bool has_active_sequences() const;
  [[nodiscard]] std::int64_t kv_page_size() const noexcept;
  [[nodiscard]] std::int64_t kv_page_count() const noexcept;
  [[nodiscard]] std::int64_t kv_available_pages() const noexcept;
  [[nodiscard]] std::int64_t kv_available_tokens() const noexcept;
  [[nodiscard]] std::int64_t kv_sequence_length(std::int64_t state_slot) const;
  [[nodiscard]] const at::Tensor &kv_page_table() const;
  [[nodiscard]] std::int64_t kv_page_table_entries() const;
  [[nodiscard]] std::int64_t
  recurrent_state_slot(std::int64_t state_slot) const;
  [[nodiscard]] at::Tensor
  recurrent_state_indices(const at::Tensor &state_indices) const;
  [[nodiscard]] std::int64_t mamba_state_capacity() const noexcept;
  [[nodiscard]] std::int64_t mamba_state_available() const noexcept;
  [[nodiscard]] bool kv_state_slot_cleared(std::int64_t state_slot) const;
  [[nodiscard]] bool mamba_state_slot_cleared(std::int64_t state_slot) const;
  void copy_recurrent_state(std::int64_t source_state_slot,
                            std::int64_t target_state_slot);
  // HybridStateOps for the prefix cache: copy and clear recurrent state by
  // recurrent slot on every rank.
  void copy_recurrent_slot(std::int64_t source, std::int64_t target);
  void clear_recurrent_slot(std::int64_t slot);
  // Request-allocator mode (the paged radix cache owns KV pages and
  // recurrent slots): start state_slot's sequence on every rank with its
  // KV positions placed by assign_kv_locations and recurrent_slot as its
  // working state, prefix_length tokens already computed.
  // end_kv_sequence ends it.
  void begin_external_sequence(std::int64_t state_slot,
                               std::int64_t recurrent_slot,
                               std::int64_t prefix_length);
  // Host bookkeeping for scheduler-owned placement. The scheduler writes
  // the shared device table once; direct component callers that own their
  // row also write it here. Derived page/compact tables remain backend-owned.
  void assign_kv_locations(std::int64_t state_slot, std::int64_t start,
                           std::span<const std::int32_t> locations);
  // The host mirror of state_slot's scheduler-assigned req_to_token row.
  // Models consume it while their attention metadata is host-built. The
  // shared device pool owns the mapping and sequence identity.
  [[nodiscard]] std::span<const std::int32_t>
  request_token_locations(std::int64_t state_slot) const;
  // Reserves and commits KV up to target_length for the slot (starting its
  // sequence if it has none), or for every slot and position of a batch.
  void ensure_kv_capacity(std::int64_t state_slot, std::int64_t target_length);
  void ensure_kv_capacity(const at::Tensor &state_indices,
                          const at::Tensor &positions);

private:
  SpeculativeDraftModel& draft_execution() const;
  ModelRunnerOutput forward_raw(ForwardBatch& batch, std::int64_t split_forward_count);
  std::optional<DpAttentionConfig> dp_attention_;
  TpCpuAllGather tp_cpu_group_;
  void validate_state_slots(const ForwardBatch &batch) const;
  [[nodiscard]] bool model_owns_cache() const noexcept { return kv_pools_.empty(); }
  void require_runner_pools(const char *operation) const;
  void require_state_slot(std::int64_t state_slot) const;
  void require_stage(Stage stage, const char* operation) const;
  void advance_stage(Stage from, Stage to, const char* phase);

  std::vector<int> devices_;
  at::Device device_;
  std::int64_t state_slots_;
  std::int64_t max_sequence_length_;
  std::shared_ptr<NcclGroup> group_;
  std::shared_ptr<NcclGroup> attention_tp_group_;
  std::optional<ModelRunnerConfig> initialization_config_;
  SpecAuxHiddenStateConfig spec_aux_config_;
  std::optional<std::int64_t> pre_model_load_available_bytes_;
  std::optional<ExpertLocationMetadata> expert_location_metadata_;
  std::shared_ptr<RequestToTokenPool> request_pool_;
  std::vector<std::optional<RequestSlotAllocation>> owned_request_rows_;
  std::vector<std::shared_ptr<PagedAttentionKvPool>> kv_pools_;
  std::vector<std::unique_ptr<AttentionBackend>> draft_attention_backends_;
  std::unique_ptr<AttentionBackend> draft_extend_backend_;
  std::vector<std::shared_ptr<DSATokenToKVPool>> dsa_pools_;
  std::vector<std::unique_ptr<PagedSequenceAllocator>> kv_allocators_;
  std::vector<std::vector<std::optional<PagedSequenceAllocation>>>
      kv_allocations_;
  std::vector<std::shared_ptr<MambaStatePool>> state_pools_;
  std::vector<std::vector<std::optional<MambaStateAllocation>>>
      state_allocations_;
  at::Tensor state_to_recurrent_;
  // Each externally allocated request slot's working recurrent slot and KV
  // locations. This remains a host mirror when runner-owned pools are bound.
  struct ExternalSequence {
    std::int64_t recurrent_slot = 0;
    std::vector<std::int32_t> locations;
  };
  std::vector<std::optional<ExternalSequence>> external_sequences_;
  bool external_kv_device_mapping_ = false;
  bool draft_paged_pools_bound_ = false;
  std::uint64_t forward_pass_id_ = 0;
  Stage stage_ = Stage::kConstructed;
  const PackageKernels *package_kernels_ = nullptr;
  std::unique_ptr<Sampler> sampler_;
  std::unique_ptr<OverlapDecodeRelay> decode_relay_;
  // Destroy graph adapters before the model buffers and attention backend.
  std::unique_ptr<ExecutableModel> model_;
  std::shared_ptr<DeviceTimer> device_timer_;
  std::unique_ptr<AttentionBackend> attention_backend_;
  // The process-global graph pool of the decode/verify runners, held until
  // they are released (declared before them, destroyed after).
  GraphMemoryPoolHandle graph_memory_pool_;
  std::unique_ptr<DecodeGraphRunner> decode_graph_runner_;
  std::unique_ptr<PrefillCudaGraphRunner> prefill_graph_runner_;
  std::unique_ptr<SpeculativeCudaGraphRunner> speculative_graph_runner_;
};

} // namespace qvac_grid
