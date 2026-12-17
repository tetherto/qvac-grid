#pragma once
// DeepSeek V4's model side of one rank, under the shared TpModelWorker
// interface: its weights, kernel package, TP group, the target and DSpark
// draft models, the KV pool and CUDA graphs behind the generic ModelRunner,
// which owns the shared Sampler. SchedulerLoop drives every operation through
// this interface.
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/model_executor/constrained_decoding.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_cuda_graph.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_dspark.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_executable_model.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_request_cache.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_weights.h"
#include "qvac_grid/kernels/flash_mla_aot.h"
#include "qvac_grid/distributed/flashinfer_allreduce.h"
#include "qvac_grid/managers/tp_worker.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/managers/draft_tp_worker.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/sampling/sampler.h"
#include "qvac_grid/sampling/sampling_backend.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qvac_grid {

// Request slots that pad a CUDA-graph batch to its bucket; released when the
// guard goes.
struct DeepseekDummyGuard {
  DeepseekV4TokenToKvPool* cache = nullptr;
  std::vector<DeepseekV4RequestAllocation> dummies;

  DeepseekDummyGuard() = default;
  DeepseekDummyGuard(DeepseekV4TokenToKvPool* pool,
                     std::vector<DeepseekV4RequestAllocation> held)
      : cache(pool), dummies(std::move(held)) {}
  DeepseekDummyGuard(DeepseekDummyGuard&& other) noexcept
      : cache(std::exchange(other.cache, nullptr)), dummies(std::move(other.dummies)) {}
  DeepseekDummyGuard(const DeepseekDummyGuard&) = delete;
  DeepseekDummyGuard& operator=(const DeepseekDummyGuard&) = delete;
  DeepseekDummyGuard& operator=(DeepseekDummyGuard&&) = delete;
  ~DeepseekDummyGuard() {
    if (cache == nullptr) return;
    for (const auto& dummy : dummies) {
      if (cache->active(dummy)) cache->release(dummy);
    }
  }
};

class DeepseekV4TpModelWorker final : public TpModelWorker {
 public:
  void clear_cache_pool() override;
  RequestToTokenPool& request_to_token_pool() override { return *runner_->request_pool(); }
  struct Config {
    std::filesystem::path model_directory;
    std::string moe_runner_backend;
    std::filesystem::path manifest;
    std::filesystem::path artifacts;
    int rank = 0;
    int world_size = 1;
    int device = 0;
    std::int64_t max_running_requests = 0;
    std::int64_t max_sequence_length = 0;
    std::int64_t max_total_tokens = 0;
    // The scheduler's resolved chunked_prefill_size (-1 when chunking is
    // off): the largest token count the mHC prewarm covers.
    std::int64_t chunked_prefill_size = 0;
    bool disable_custom_all_reduce = false;
    // --enable-torch-symm-mem: the TP group's TorchSymmMemCommunicator.
    bool enable_torch_symm_mem = false;
    // --speculative-num-draft-tokens (0 without speculation): sizes the
    // logits all-gather buffer (make_logits_gatherer).
    std::int64_t speculative_num_draft_tokens = 0;
    // --mem-fraction-static (0 resolves the default): automatic KV
    // sizing and the prefill indexer's MQA-logits scratch limit.
    double mem_fraction_static = 0.0;
    std::optional<double> swa_full_tokens_ratio;
    bool radix_cache = true;
    bool disable_overlap_schedule = false;
    std::uint64_t random_seed = 0;
    SamplingBackend sampling_backend = SamplingBackend::kFlashInfer;
    // The worker's FlashInfer all-reduce rendezvous with its peers.
    std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous;
    // DSpark speculative decoding (Info::Speculative::Kind::kDSparkRound), and the
    // decode CUDA graphs (captured at construction, before the server reports
    // ready).
    bool dspark = false;
    bool cuda_graph = false;
    std::vector<std::int64_t> graph_batch_sizes;
    // Breakable prefill CUDA graph token buckets (--cuda-graph-backend-prefill
    // breakable); empty keeps prefill eager.
    std::vector<std::int64_t> prefill_cuda_graph_bs;
    // --attn-dp-size (attention DP within TP) and --enable-dp-lm-head.
    std::int64_t attn_dp_size = 1;
    bool enable_dp_lm_head = false;
  };

  explicit DeepseekV4TpModelWorker(Config config);
  ~DeepseekV4TpModelWorker() override;
  DeepseekV4TpModelWorker(const DeepseekV4TpModelWorker&) = delete;
  DeepseekV4TpModelWorker& operator=(const DeepseekV4TpModelWorker&) = delete;

  // TpModelWorker.
  [[nodiscard]] const Info& info() const noexcept override { return info_; }
  // EXTEND and MIXED batches (prefill rows, then one-token decode rows) as
  // one packed forward (a one-row EXTEND as the single-request prefill), a
  // DECODE batch as one batched forward. The batch names each row's request row
  // (req_pool_indices_cpu), lengths (extend_prefix_lens_cpu,
  // extend_seq_lens_cpu) and input ids; next_token_logits holds each row's
  // last-token logits from one packed LM head and TP gather.
  [[nodiscard]] ModelRunnerOutput forward(ForwardBatch& batch) override;
  // Attention DP: an empty shard and the batch's global token counts reach
  // every layer boundary (DeepseekV4ExecutableModel's DP forward).
  [[nodiscard]] bool supports_dp_attention() const noexcept override { return dp_attention_; }
  [[nodiscard]] MLPSyncBatchInfo::Exchange dp_attention_device_exchange() override;
  [[nodiscard]] std::unique_ptr<Sampler::Pending> launch_sample(
      at::Tensor& logits, const SamplingBatchInfo& info) override;
  [[nodiscard]] std::vector<SampledToken> collect_sample(Sampler::Pending& pending) override;
  // A request's row (state_slot, the request-to-token row it was leased),
  // with prefix_length positions already written; no recurrent state.
  void begin_external_sequence(std::int64_t state_slot, std::int64_t recurrent_slot,
                               std::int64_t prefix_length) override;
  void assign_kv_locations(std::int64_t state_slot, std::int64_t start,
                           std::span<const std::int32_t> locations) override;
  void assign_kv_locations_batch(std::span<const KvLocationWrite> writes) override;
  void end_kv_sequence(std::int64_t state_slot) override;
  [[nodiscard]] std::int64_t kv_sequence_length(std::int64_t state_slot) const override;
  [[nodiscard]] std::int64_t kv_page_table_entries() const override;
  void copy_recurrent_slot(std::int64_t source, std::int64_t target) override;
  void clear_recurrent_slot(std::int64_t slot) override;
  void sync_kv_mapping(const SwaMappingUpdate& update,
                       std::span<const std::int64_t> mapping) override;
  // One target-only decode step on the CUDA graph of the rows' bucket
  // (padded with padding rows), from host-known seed tokens; sampled at once
  // with `sampling`. nullopt when the bucket cannot be padded.
  [[nodiscard]] std::optional<DecodeStep> launch_decode_step(
      std::span<const std::int64_t> state_slots, std::span<const std::int64_t> positions,
      std::span<const std::int64_t> seed_tokens, std::span<const std::int64_t> track_slots,
      const SamplingBatchInfo* sampling) override;
  // DP attention under overlap: the same relay step, carrying the launch's
  // MLP-synchronized counts and votes.
  [[nodiscard]] DecodeStep launch_dp_decode_step(const ScheduleBatch& mlp_sync,
      std::span<const std::int64_t> state_slots, std::span<const std::int64_t> positions,
      std::span<const std::int64_t> seed_tokens, std::span<const std::int64_t> track_slots,
      const SamplingBatchInfo* sampling, const DecodeInput* input) override;
  void sample_decode_step(DecodeStep& step, const SamplingBatchInfo& sampling) override;
  [[nodiscard]] std::vector<SampledToken> collect_decode_step(DecodeStep& step) override;
  [[nodiscard]] std::int64_t max_decode_step_batch() const override;
  [[nodiscard]] std::optional<SpeculativeStep> launch_speculative_step(
      std::span<const std::int64_t> state_slots, std::size_t num_draft_tokens,
      std::span<const std::int64_t> track_slots, std::int64_t track_interval) override;
  [[nodiscard]] std::vector<SpeculativeModelOutput> collect_speculative_step(
      const SpeculativeStep& step, std::span<const SpeculativeDecodeRequest> requests) override;
  [[nodiscard]] std::int64_t max_speculative_step_batch() const override { return 0; }
  [[nodiscard]] std::vector<SpeculativeModelOutput> speculative_decode_greedy_batch(
      std::span<const SpeculativeDecodeRequest> requests, std::size_t num_draft_tokens,
      std::span<const std::int64_t> track_slots, std::int64_t track_interval) override;
  void extend_speculative_sequence(std::int64_t state_slot, std::int64_t start,
                                   const at::Tensor& token_ids, const at::Tensor& positions,
                                   const at::Tensor& target_hidden_states, const at::Tensor &tail_token,
                                   bool seed) override;
  void end_speculative_sequence(std::int64_t state_slot) override;
  // Target-only: DSpark rounds run on the shared DSparkWorker.
  [[nodiscard]] SpeculativeRoundOutput speculative_round(
      std::span<const SpeculativeRoundRow> rows, const SamplingBatchInfo& sampling,
      std::int64_t track_interval) override;
  void truncate_kv_sequence(std::int64_t state_slot, std::int64_t length) override;
  // The DSpark draft takes the target's hidden states in every forward.
  void draft_extend_for_prefill(std::span<const std::int64_t> input_ids) override;
  [[nodiscard]] DecodeGraphState decode_cuda_graph_state() const override;
  [[nodiscard]] std::size_t decode_cuda_graph_node_count(const DecodeGraphKey& key) const override;
  void invalidate_decode_cuda_graphs() override;
  [[nodiscard]] bool flashinfer_allreduce_enabled() const override {
    return group_->flashinfer_allreduce_enabled();
  }
  [[nodiscard]] std::uint64_t flashinfer_allreduce_calls() const override {
    return group_->flashinfer_allreduce_calls();
  }
  void shutdown_collectives() override;

  [[nodiscard]] const DeepseekV4ModelConfig& model_config() const noexcept { return config_; }
  // The compressed FULL+SWA pool family; shared assembly builds its host stack
  // and transfers.
  [[nodiscard]] HiCacheDevicePools get_hicache_device_pools() const override;

 private:
  friend class DeepseekV4DSparkBackend;
  friend std::unique_ptr<TpModelWorker> make_deepseek_v4_dspark_worker(
      std::unique_ptr<DeepseekV4TpModelWorker>);
  // The KV pool (DeepSeekV4TokenToKVPool's device side).
  [[nodiscard]] DeepseekV4TokenToKvPool& cache() noexcept { return executable_->cache(); }
  [[nodiscard]] const DeepseekV4TokenToKvPool& cache() const noexcept {
    return executable_->cache();
  }
  // The model's TP collectives (an all-reduce in place, an all-gather).
  void all_reduce(at::Tensor& tensor);
  [[nodiscard]] at::Tensor all_gather(const at::Tensor& tensor);
  // The ordinary decode buckets ModelRunner::init_cuda_graphs captures
  // before the server reports ready; replay later rebinds
  // real request slots onto them. Empty without graphs.
  [[nodiscard]] CudaGraphInit decode_graph_init(const std::vector<std::int64_t>& graph_batch_sizes,
                                                bool cuda_graph, std::int64_t max_sequence_length);
  [[nodiscard]] const DeepseekV4RequestAllocation& row(std::int64_t state_slot) const;
  // One relay decode step over the scheduler-placed rows; `mlp_sync` is the
  // DP-attention batch the launch synchronized (null without DP).
  [[nodiscard]] DecodeStep relay_decode_step(std::span<const std::int64_t> state_slots,
      std::span<const std::int64_t> positions, std::span<const std::int64_t> seed_tokens,
      std::span<const std::int64_t> track_slots, const SamplingBatchInfo* sampling,
      const ScheduleBatch* mlp_sync);
  void record_graph_state(const DeepseekV4GraphState& state);
  // LogitsProcessor: the vocab-parallel logits of `hidden`, gathered.
  [[nodiscard]] at::Tensor logits(const at::Tensor& hidden);

  // Prewarms the mHC kernels (see the constructor).
  void prewarm_mhc_kernels(std::int64_t chunked_prefill_size);
  // Compiles the length-specialized sparse-prefill Triton kernels at load.
  void prewarm_prefill_triton_kernels(std::int64_t max_sequence_length,
                                      std::int64_t max_running_requests);
  CudaGraphRunner* graphs_ = nullptr;  // owned by ModelRunner
  c10::MempoolId_t decode_pool_{0, 0};
  // Static inputs of each ordinary decode bucket; the graphs belong to
  // ModelRunner's shared CudaGraphRunner.
  std::unordered_map<std::int64_t, std::unique_ptr<DeepseekV4CudaGraphRunner>> decode_inputs_;
  [[nodiscard]] Sampler& sampler() { return runner_->sampler(); }

  int device_ = 0;
  int rank_ = 0;
  DeepseekV4ModelConfig config_;
  std::unique_ptr<DeepseekV4Weights> weights_;
  std::shared_ptr<AotKernelPackage> package_;
  // Shared with HiCache transfer bindings, which retain it through DMA receipts.
  std::shared_ptr<PackageKernels> sampling_kernels_;
  std::unique_ptr<DeepseekAotOps> ops_;
  DeepGemmAot* deep_gemm_{};  // owned by sampling_kernels_
  std::unique_ptr<FlashMlaAot> flash_mla_;
  std::shared_ptr<NcclGroup> group_;
  std::unique_ptr<DeepseekV4ForCausalLM> model_;
  DeepseekV4ForCausalLMDSpark* draft_ = nullptr;  // draft runner owns modules
  DeepseekV4DSparkExecutableModel* draft_executable_ = nullptr;
  // Construction transfers the draft to the model-owned DSpark wrapper.
  std::unique_ptr<DraftTpModelWorker> initial_draft_worker_;
  DraftTpModelWorker* draft_worker_ = nullptr;
  std::unique_ptr<ModelRunner> runner_;
  DeepseekV4ExecutableModel* executable_ = nullptr;
  Info info_;
  bool dp_attention_ = false;
  bool cuda_graph_ = false;
  std::uint64_t random_seed_ = 0;
  std::vector<std::int64_t> graph_batch_sizes_;
  // Device tokens sampled by the most recently launched decode step. The
  // shared overlap loop can launch the next graph before collecting these
  // tokens on the host.
  // Each request row's pool allocation (begin_external_sequence).
  std::unordered_map<std::int64_t, DeepseekV4RequestAllocation> rows_;
  // The graph runner's counters after the last step or round that ran
  // entirely on CUDA graphs, and how many such steps and rounds ran.
  DeepseekV4GraphState graph_state_;
  std::uint64_t replayed_steps_ = 0;
};

}  // namespace qvac_grid
