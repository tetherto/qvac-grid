#pragma once
#include "qvac_grid/speculative/eagle_worker.h"
#include "qvac_grid/speculative/eagle_utils.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_executable_model.h"

namespace qvac_grid {
class GraphSharedOutput;
// Qwen3.5's EagleDraftWorker: MTP weights/KV, seed state, metadata adapters
// and model-specific cache commits. Shared runners own every graph.
class Qwen3_5EagleDraftWorker final : public EagleDraftWorker, private EagleWorkerBackend {
 public:
  explicit Qwen3_5EagleDraftWorker(Qwen3_5ExecutableModel& target);
  ~Qwen3_5EagleDraftWorker() override;
  std::optional<EagleStepConfig> step_config() override;
  std::vector<EagleSeed> extend_prefill(std::span<const SpeculativePrefillRequest>) override;
  void prepare_step(std::span<const std::int64_t>) override;
  void end_sequence(std::int64_t) override;
  const PackageKernels& kernels() const override;
  Sampler& sampler() override;
  void release_graphs() override;
  void init_cuda_graphs() override;
  const std::vector<std::shared_ptr<PagedAttentionKvPool>>& kv_pools() const;
 private:
  friend class Qwen3_5ExecutableModel;
  std::int64_t eagle_max_batch() const override;
  bool eagle_sequence_ready(std::int64_t) const override;
  std::int64_t eagle_recurrent_slot(std::int64_t) const override;
  bool eagle_reserve(std::int64_t, std::int64_t) override;
  at::Tensor eagle_draft(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const SpeculativeStepState&, std::size_t,
      std::span<const std::int64_t>) override;
  bool eagle_needs_host_bases() const override;
  std::optional<EagleVerifyInput> eagle_verify_input() const override;
  at::Tensor eagle_positions(const at::Tensor& p) const override { return p; }
  EagleForwardOutput eagle_verify(const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&) override;
  void eagle_commit_device(const SpeculativeStep&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&) override;
  EagleForwardOutput eagle_extend(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&) override;
  void eagle_commit_host(const SpeculativeStep&, std::size_t, std::int64_t,
      std::int64_t, std::int64_t, std::span<const std::int64_t>) override;
  void eagle_abort(std::int64_t) noexcept override;
  void eagle_sync_acceptance(at::Tensor&, at::Tensor&, at::Tensor&) override;
  void eagle_broadcast(at::Tensor&) override;
  void eagle_build_runtime_state(std::int64_t,
      const std::optional<std::vector<std::int64_t>>&) override;
  void eagle_apply_runtime_state(std::int64_t) override;
  std::optional<double> eagle_graph_round_ms(std::int64_t, std::int64_t) override;
  struct SpecState;
  void select_graph_variant(std::int64_t steps);
  void swap_state(std::int64_t steps);
  SpeculativeDraftOutput forward_prefill(const at::Tensor&);
  struct Step;
  struct SpecGraphInputs;
  struct SpecGraphs;
  struct SpecHostAttention;
  class DraftModel;
  void load_weights();
  [[nodiscard]] at::ScalarType kv_cache_dtype() const;
  void init_memory_pool();
  void init_attention_backends();
  // `logits_buffer`: GraphSharedOutput rows the FP32 logits are written into
  // (ForwardBatch next_token_logits_buffer).
  SpeculativeDraftOutput forward_draft(const at::Tensor&, const at::Tensor&,
      const FullAttentionBatch&, const at::Tensor& selected = {}, const at::Tensor& logit_rows = {},
      const at::Tensor& input_embeds = {}, const at::Tensor& logits_buffer = {});
  SpeculativeDraftOutput forward_target(Qwen3_5Batch&, const at::Tensor& logits_buffer = {});
  // EagleDraftInput of a request slot: the draft token after its newest
  // output (topk_index) and the draft hidden state that produced it; with a
  // draft tree, its topk probabilities and tokens.
  struct DraftInput {
    at::Tensor token;
    at::Tensor hidden, topk_p, topk_index;
  };
  void capture_graphs(const std::vector<std::int64_t>& buckets);
  at::Tensor build_spec_kv_indices(const SpecHostAttention&, at::Tensor indices = {},
      const at::Tensor& indptr = {}) const;
  void stage_spec_attention(const SpecHostAttention& host, const at::Tensor& positions,
                            const at::Tensor& cache_loc, const at::Tensor& kv_indptr,
                            const at::Tensor& kv_indices, const std::shared_ptr<PagedAttentionPlan>& wrapper,
                            std::int64_t batch_size, ForwardMode mode);
  void stage_device_attention(const at::Tensor& requests, const at::Tensor& bases,
                              const at::Tensor& position_offsets, std::int64_t live,
                              std::int64_t first, std::int64_t tokens, std::int64_t pad_kv,
                              std::int64_t pad_position, const at::Tensor& positions,
                              const at::Tensor& cache_loc,
                              const std::shared_ptr<PagedAttentionPlan>& wrapper, ForwardMode mode);
  void stage_verify_mask(const SpecHostAttention& host, const at::Tensor& mask,
                         std::int64_t batch_size);
  [[nodiscard]] FullAttentionBatch spec_graph_attention(
      const at::Tensor& positions, const at::Tensor& cache_loc, const at::Tensor& qo_indptr,
      const at::Tensor& kv_indptr, const at::Tensor& kv_indices, std::int64_t batch_size,
      std::int64_t tokens_per_row, const PagedAttentionPlan& wrapper, bool decode) const;
  void move_accepted_kv(const at::Tensor& accept_index, const at::Tensor& verify_loc,
                        std::int64_t draft_tokens);
  [[nodiscard]] EagleDraftResults spec_tree_draft(
      at::Tensor topk_p, at::Tensor topk_index, at::Tensor hidden,
      const std::function<FullAttentionBatch(std::int64_t)>& attention,
      DeviceTimer* device_timer = nullptr);
  void spec_draft_body(std::int64_t batch_size, SpecGraphs& graphs);
  void spec_verify_body(std::int64_t batch_size, SpecGraphs& graphs);
  void spec_extend_body(std::int64_t batch_size, SpecGraphs& graphs);
  [[nodiscard]] DraftInput& draft_input(std::int64_t state_slot);

  // EAGLE draft (speculative_num_steps > 0): the checkpoint's MTP layer, its
  // KV cache (indexed by the target's token slots), and the attention
  // wrappers of target verify and draft decode/extend. The explicit KV flag
  // applies to both runners; auto resolves from each model's quantization.
  std::shared_ptr<PagedAttentionPlan> verify_attention_;
  std::shared_ptr<PagedAttentionPlan> draft_decode_attention_;
  std::shared_ptr<PagedAttentionPlan> draft_extend_attention_;
  // Every target/draft backend is sync-free (needs_cpu_seq_lens false).
  bool device_spec_metadata_ = false;
  at::Tensor verify_intermediate_indices_;       // build_verify_intermediate_state_indices
  std::unique_ptr<SpecGraphInputs> spec_inputs_;
  std::map<std::int64_t, std::unique_ptr<SpecGraphs>> spec_graphs_;
  // The verify and draft-extend graphs write their logits into this device's
  // GraphSharedOutput, as decode_cuda_graph_runner.py and
  // eagle_draft_extend_cuda_graph_runner.py do.
  std::shared_ptr<GraphSharedOutput> graph_shared_output_;
  Qwen3_5ExecutableModel& target_;
  std::unique_ptr<Step> step_;
  std::vector<std::int64_t> active_slots_;
  std::unique_ptr<SpeculativeAotOps> ops_;
  // The active adaptive runtime state's chain (startup: the configured one);
  // other built states are parked until apply_runtime_state.
  std::int64_t steps_ = 0, draft_tokens_ = 0;
  std::map<std::int64_t, std::unique_ptr<SpecState>> parked_states_;
};
} // namespace qvac_grid
