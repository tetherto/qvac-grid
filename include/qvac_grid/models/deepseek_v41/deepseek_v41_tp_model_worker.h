#pragma once
#include "qvac_grid/managers/tp_worker.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_executable_model.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_request_cache.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/distributed/vocab_gather.h"
#include "qvac_grid/distributed/multimem_all_gather.h"
#include "qvac_grid/managers/draft_tp_worker.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_dspark_model.h"

namespace qvac_grid {
struct DSparkAdaptiveConfig;
class DpRowTransport;
class DeepseekV41TpModelWorker final : public TpModelWorker {
 public:
  RequestToTokenPool& request_to_token_pool() override { return *runner_->request_pool(); }
  struct Config {
    std::filesystem::path checkpoint,manifest;
    int device{},rank{},world_size{1};
    std::int64_t context{},max_total_tokens{},max_requests{},chunked_prefill_size{};
    std::int64_t speculative_num_draft_tokens{};
    double mem_fraction_static{0.9};
    std::optional<double> swa_full_tokens_ratio;
    bool disable_radix_cache{},disable_overlap_schedule{},disable_custom_all_reduce{};
    bool enable_torch_symm_mem = false;
    bool cuda_graph{},dspark{};
    // --moe-runner-backend and the draft's
    // --speculative-moe-runner-backend (unset: the target's).
    std::string moe_runner_backend = "marlin", speculative_moe_runner_backend;
    // --language-model-only or the checkpoint's language_model_only.
    bool language_model_only{};
    // --mm-attention-backend for the vision encoder (empty: platform default).
    std::string mm_attention_backend;
    std::string cuda_graph_batch_sizes;
    // Resolved breakable prefill token buckets; empty when prefill graphs are off.
    std::vector<std::int64_t> prefill_cuda_graph_bs;
    EngramConfig engram;
    // --attn-dp-size (attention DP within TP), --enable-dp-lm-head and the
    // resolved --[no-]enable-decoder-swa-bounded-replay.
    std::int64_t attn_dp_size{1};
    // --ep-size: routed-expert blocks over the TP group.
    std::int64_t ep_size{1};
    bool enable_dp_lm_head{};
    bool fused_moe_finalize = false;
    // --moe-layout-prefill-switch-tokens.
    std::int64_t moe_layout_prefill_switch_tokens{0};
    std::optional<double> tbo_threshold;
    bool fused_indexer_prefill{false};
    bool decoder_swa_bounded_replay{true};
    bool enforce_disable_flashinfer_allreduce_fusion = false;
    std::uint64_t random_seed{};
    SamplingBackend sampling_backend{SamplingBackend::kFlashInfer};
    std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous;
  };
  explicit DeepseekV41TpModelWorker(Config config);
  const Info& info() const noexcept override { return info_; }
  ModelRunnerOutput forward(ForwardBatch& batch) override;
  // Attention DP: an empty shard and the batch's global token counts reach
  // every layer boundary (DeepseekV41ExecutableModel's DP forward).
  bool supports_dp_attention() const noexcept override { return dp_attention_; }
  MLPSyncBatchInfo::Exchange dp_attention_device_exchange() override;
  void set_dp_attention_cpu_exchange(MLPSyncBatchInfo::Exchange exchange) override;
  std::unique_ptr<Sampler::Pending> launch_sample(at::Tensor& logits,const SamplingBatchInfo& info) override;
  std::vector<SampledToken> collect_sample(Sampler::Pending& pending) override;
  void begin_external_sequence(std::int64_t slot,std::int64_t recurrent,std::int64_t prefix) override;
  void assign_kv_locations(std::int64_t slot,std::int64_t start,std::span<const std::int32_t> locations) override;
  void assign_kv_locations_batch(std::span<const KvLocationWrite> writes) override;
  void end_kv_sequence(std::int64_t slot) override;
  std::int64_t kv_sequence_length(std::int64_t slot) const override;
  std::int64_t kv_page_table_entries() const override;
  void sync_kv_mapping(const SwaMappingUpdate& update,
                       std::span<const std::int64_t> mapping) override;
  void truncate_kv_sequence(std::int64_t slot,std::int64_t length) override {cache_->truncate(rows_.at(slot),length);}
  void copy_recurrent_slot(std::int64_t,std::int64_t) override { unsupported(); }
  void clear_recurrent_slot(std::int64_t) override { unsupported(); }
  std::optional<DecodeStep> launch_decode_step(std::span<const std::int64_t>,std::span<const std::int64_t>,std::span<const std::int64_t>,std::span<const std::int64_t>,const SamplingBatchInfo*) override;
  // DP attention under overlap: the same relay step, carrying the launch's
  // MLP-synchronized counts and votes.
  DecodeStep launch_dp_decode_step(const ScheduleBatch& mlp_sync,std::span<const std::int64_t>,
      std::span<const std::int64_t>,std::span<const std::int64_t>,std::span<const std::int64_t>,
      const SamplingBatchInfo*,const DecodeInput*) override;
  void sample_decode_step(DecodeStep&,const SamplingBatchInfo&) override;
  std::vector<SampledToken> collect_decode_step(DecodeStep&) override;
  std::int64_t max_decode_step_batch() const override { return decode_graph_batches_.empty()?0:decode_graph_batches_.back(); }
  std::optional<SpeculativeStep> launch_speculative_step(std::span<const std::int64_t>,std::size_t,std::span<const std::int64_t>,std::int64_t) override { unsupported(); }
  std::vector<SpeculativeModelOutput> collect_speculative_step(const SpeculativeStep&,std::span<const SpeculativeDecodeRequest>) override { unsupported(); }
  std::int64_t max_speculative_step_batch() const override { return 0; }
  std::vector<SpeculativeModelOutput> speculative_decode_greedy_batch(std::span<const SpeculativeDecodeRequest>,std::size_t,std::span<const std::int64_t>,std::int64_t) override { unsupported(); }
  void extend_speculative_sequence(std::int64_t,std::int64_t,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,bool) override { unsupported(); }
  void end_speculative_sequence(std::int64_t) override { unsupported(); }
  DecodeGraphState decode_cuda_graph_state() const override;
  std::size_t decode_cuda_graph_node_count(const DecodeGraphKey&) const override;
  void invalidate_decode_cuda_graphs() override;
  bool flashinfer_allreduce_enabled() const override { return group_->flashinfer_allreduce_enabled(); }
  std::uint64_t flashinfer_allreduce_calls() const override { return group_->flashinfer_allreduce_calls(); }
  // The compressed FULL+SWA family for shared assembly.
  HiCacheDevicePools get_hicache_device_pools() const override;
  void shutdown_collectives() override { runner_->release_cuda_graphs(); logits_gatherer_.reset(); group_->shutdown(); draft_vocab_gather_.reset(); }
 private:
  [[noreturn]] static void unsupported() { throw std::invalid_argument("V4.1 worker requires eager target-only execution; graphs/speculation/recurrent slots are unsupported"); }
  friend class DeepseekV41DSparkBackend;
  friend std::unique_ptr<TpModelWorker> make_deepseek_v41_dspark_worker(
      std::unique_ptr<DeepseekV41TpModelWorker>,std::optional<DSparkAdaptiveConfig>);
  DecodeStep relay_decode_step(std::span<const std::int64_t>,std::span<const std::int64_t>,
      std::span<const std::int64_t>,std::span<const std::int64_t>,const SamplingBatchInfo*,
      const ScheduleBatch* mlp_sync);
  Info info_;
  bool dspark_{};
  bool dp_attention_{};
  bool enable_dp_lm_head_{};
  bool dspark_graphs_{};
  std::vector<std::int64_t> dspark_graph_batches_;
  std::vector<std::int64_t> decode_graph_batches_;
  std::uint64_t random_seed_{};
  at::Device device_{at::kCPU};
  DeepseekV41DSparkModel* draft_model_{};
  DraftTpModelWorker* draft_worker_{};
  std::unique_ptr<DraftTpModelWorker> initial_draft_worker_;
  std::shared_ptr<AotKernelPackage> package_;
  // Shared with HiCache transfer bindings, which retain it through DMA receipts.
  std::shared_ptr<PackageKernels> kernels_;
  std::unique_ptr<DeepseekAotOps> ops_;
  std::unique_ptr<FlashMlaAot> flash_;
  std::shared_ptr<NcclGroup> group_;
  std::shared_ptr<VocabGather> draft_vocab_gather_;
  std::shared_ptr<MultimemAllGatherer> logits_gatherer_;
  // Attention-DP MoE gather/return over the custom all-reduce planes.
  std::shared_ptr<DpRowTransport> dp_row_transport_;
  std::unique_ptr<DeepseekV41Parameters> parameters_;
  std::unique_ptr<DeepseekV41KvPool> pool_;
  std::unique_ptr<DeepseekV41RequestCache> cache_;
  DeepseekV4AttnBackend* attention_{};
  DeepseekV41ExecutableModel* executable_{};
  std::unique_ptr<ModelRunner> runner_;
  std::unordered_map<std::int64_t,RequestSlotAllocation> rows_;
};
}  // namespace qvac_grid
