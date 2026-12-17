#pragma once

#include "qvac_grid/models/deepseek_v4/deepseek_v4_dspark.h"
#include "qvac_grid/model_executor/cuda_graph_runner.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/model_executor/speculative_cuda_graph_runner.h"

#include <c10/cuda/CUDAGraphsC10Utils.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace qvac_grid {

struct DSV4BackendMetadata;
class AttentionBackend;
class ModelRunner;
class DeepseekV4ExecutableModel;
class DeepseekV4DSparkExecutableModel;

struct DeepseekV4TargetGraphOutput {
  at::Tensor logits;
  at::Tensor dspark_target_hidden;
  DeepseekDsparkVerifyAotOutput verify;
  bool target_hidden_injected{};
};

struct DeepseekV4GraphStageState {
  std::int64_t last_key{-1};
  std::int64_t capture_count{};
  std::int64_t replay_count{};
  std::int64_t eager_fallback_count{};
  std::string last_fallback_reason;
};

struct DeepseekV4GraphState {
  std::vector<std::int64_t> request_buckets;
  std::int64_t captured_draft_graphs{};
  std::int64_t captured_target_graphs{};
  std::int64_t replay_count{};
  std::int64_t eager_fallback_count{};
  std::int64_t capture_count{};
  std::int64_t node_count{};
  DeepseekV4GraphStageState draft;
  DeepseekV4GraphStageState target_verify;
  DeepseekV4GraphStageState decode;
};

// DSpark graph lifecycle. Draft and target verification
// own one graph per C4 compression phase because the exact boundary-row set is
// a capture-time specialization. Request slots are graph input buffers, so a
// captured batch bucket can be rebound to later requests without recapture.
// All entries share one allocator pool.
class DeepseekV4CudaGraphRunner final {
 public:
  DeepseekV4CudaGraphRunner(
      DeepseekV4ForCausalLM& target,
      DeepseekV4ForCausalLMDSpark* draft,
      DeepseekAotOps& ops,
      const DeepseekV4ModelConfig& config,
      DeepseekV4TokenToKvPool& cache,
      DeepseekV4RequestAllocation request,
      DeepseekV4ForCausalLM::AllReduce all_reduce,
      DeepseekV4ForCausalLM::AllGather all_gather,
      int device_index,
      std::vector<std::int64_t> request_buckets = {1, 2, 3, 4, 5, 6, 7, 8},
      bool pooled_dspark_state = false,
      bool device_progression = false,
      std::function<void()> capture_barrier = {},
      c10::MempoolId_t pool = {0, 0});
  DeepseekV4CudaGraphRunner(
      DeepseekV4ForCausalLM& target,
      DeepseekV4ForCausalLMDSpark* draft,
      DeepseekAotOps& ops,
      const DeepseekV4ModelConfig& config,
      DeepseekV4TokenToKvPool& cache,
      std::vector<DeepseekV4RequestAllocation> requests,
      DeepseekV4ForCausalLM::AllReduce all_reduce,
      DeepseekV4ForCausalLM::AllGather all_gather,
      int device_index,
      std::vector<std::int64_t> request_buckets = {1, 2, 3, 4, 5, 6, 7, 8},
      bool pooled_dspark_state = false,
      bool device_progression = false,
      std::function<void()> capture_barrier = {},
      c10::MempoolId_t pool = {0, 0});
  ~DeepseekV4CudaGraphRunner();

  DeepseekV4CudaGraphRunner(const DeepseekV4CudaGraphRunner&) = delete;
  DeepseekV4CudaGraphRunner& operator=(const DeepseekV4CudaGraphRunner&) = delete;

  [[nodiscard]] DSparkProposal execute_draft(
      const at::Tensor& anchor_token,
      std::int64_t prefix_length,
      const DSV4AttnMetadata& metadata);
  [[nodiscard]] DSparkProposal execute_draft(
      const at::Tensor& anchor_token,
      std::int64_t prefix_length);
  [[nodiscard]] DSparkProposal execute_draft(
      const at::Tensor& anchor_tokens,
      const std::vector<std::int64_t>& prefix_lengths);
  [[nodiscard]] DSparkProposal execute_draft_device(
      const at::Tensor& anchor_tokens,
      const std::vector<std::int64_t>& initial_prefix_lengths);
  // Sampled DSpark captures the proposal (including in-graph Philox
  // noise) but performs speculative acceptance after target graph replay.
  [[nodiscard]] DSparkProposal execute_sampled_draft(
      const at::Tensor& anchor_tokens, const at::Tensor& temperatures,
      const at::Tensor& greedy_mask, const DSV4AttnMetadata& metadata);
  [[nodiscard]] DeepseekV4TargetGraphOutput execute_target_verify(
      const at::Tensor& verify_ids,
      const DSV4AttnMetadata& metadata);
  [[nodiscard]] DeepseekV4TargetGraphOutput execute_target_verify(
      const at::Tensor& verify_ids,
      std::int64_t prefix_length);
  [[nodiscard]] DeepseekV4TargetGraphOutput execute_target_verify(
      const at::Tensor& verify_ids,
      const std::vector<std::int64_t>& prefix_lengths);
  [[nodiscard]] DeepseekV4TargetGraphOutput execute_target_verify_device(
      const at::Tensor& verify_ids,
      const std::vector<std::int64_t>& initial_prefix_lengths);
  [[nodiscard]] DeepseekV4TargetGraphOutput execute_sampled_target_verify(
      const at::Tensor& verify_ids, const DSV4AttnMetadata& metadata);
  // One-token target decode. Captured per batch-size bucket.
  // Commits the new token before replay so the page is stable across the graph.
  [[nodiscard]] at::Tensor execute_decode(
      const at::Tensor& token_ids,
      const std::vector<std::int64_t>& prefix_lengths,
      bool device_prefix_progression = false,
      bool return_greedy_tokens = false);
  // Static model buffers for a ModelRunner-owned ordinary decode bucket.
  // Under attention DP, `dp_attention` binds the layer transports and
  // logits to the bucket's static MLP-synchronized batch.
  using DecodeRequests = std::function<std::vector<DeepseekV4RequestAllocation>(const ForwardBatch&)>;
  std::unique_ptr<CudaGraphModel> make_decode_model(
      const std::vector<std::int64_t>& prefixes, DecodeRequests requests,
      std::function<void(const DeepseekV4GraphState&)> replayed,
      const DeepseekV4ExecutableModel* dp_attention = nullptr);
  [[nodiscard]] DeepseekV4GraphState state() const;
  // Recording is a startup step. Serving leaves this off and replays, or
  // runs the eager path when the shape was not recorded.
  void set_capture_enabled(bool enabled) noexcept {
    capture_enabled_ = enabled;
  }
  void rebind_request(DeepseekV4RequestAllocation request);
  void rebind_requests(std::vector<DeepseekV4RequestAllocation> requests);
  void reset_device_progression() noexcept {
    device_progression_initialized_ = false;
  }
  void bind_execution(ModelRunner& target, DeepseekV4ExecutableModel&,
                      ModelRunner& draft, DeepseekV4DSparkExecutableModel&);
  void synchronize() const;
  void invalidate();

 private:
  void prepare_decode_inputs(const std::vector<std::int64_t>& prefixes,
                             bool device_prefix_progression);
  [[nodiscard]] DeepseekV4ForCausalLMDSpark& draft_model() const;
  struct PhaseGraph;
  struct DraftEntry;
  struct TargetEntry;
  struct DecodeModel;
  struct DecodeEntry;

  [[nodiscard]] bool graph_enabled_for(const DSV4AttnMetadata& metadata) const;
  [[nodiscard]] DSV4AttnMetadata make_metadata(
      std::int64_t prefix_length) const;
  [[nodiscard]] DSV4AttnMetadata make_metadata(
      const std::vector<std::int64_t>& prefix_lengths) const;
  void select_attention_metadata(const std::shared_ptr<DSV4BackendMetadata>&) const;
  void record_attention_metadata(const std::shared_ptr<DSV4BackendMetadata>&,
                                 bool copy_prefix = true) const;
  void init_attention_metadata(const std::shared_ptr<DSV4BackendMetadata>&,
                               bool copy_prefix = true) const;
  void init_eager_attention_metadata(DSV4AttnMetadata&, bool copy_prefix = true) const;
  std::unique_ptr<AttentionBackend> attention_backend_;
  std::unique_ptr<AttentionBackend> draft_attention_backend_;

  DSparkProposal propose(const at::Tensor&, const DSV4AttnMetadata&,
      const at::Tensor& logits_out = {}, const at::Tensor& temperatures = {},
      const at::Tensor& greedy_mask = {}, bool unpooled = false, std::int64_t prefix = 0);
  DeepseekV4ModelOutput verify(const at::Tensor&, const DSV4AttnMetadata&);
  ModelRunner* target_runner_ = nullptr;
  ModelRunner* draft_runner_ = nullptr;
  DeepseekV4ExecutableModel* target_executable_ = nullptr;
  DeepseekV4DSparkExecutableModel* draft_executable_ = nullptr;
  // Standalone model tests use the same shared owners, without a serving worker.
  std::unique_ptr<SpeculativeCudaGraphRunner> standalone_target_graphs_, standalone_draft_graphs_;
  SpeculativeCudaGraphRunner& phase_graphs(bool draft);
  DeepseekV4ForCausalLM* target_{};
  DeepseekV4ForCausalLMDSpark* draft_{};
  DeepseekAotOps* ops_{};
  const DeepseekV4ModelConfig* config_{};
  DeepseekV4TokenToKvPool* cache_{};
  std::vector<DeepseekV4RequestAllocation> requests_;
  DeepseekV4ForCausalLM::AllReduce all_reduce_;
  DeepseekV4ForCausalLM::AllGather all_gather_;
  std::function<void()> capture_barrier_;
  int device_index_{};
  c10::MempoolId_t pool_{0, 0};
  at::Tensor prefix_lens_;
  at::Tensor host_prefix_lens_;
  at::Tensor request_slots_;
  std::vector<std::int64_t> request_buckets_;
  bool pooled_dspark_state_{};
  bool capture_enabled_{};
  bool device_progression_{};
  bool device_progression_initialized_{};
  std::unordered_map<std::int64_t, std::unique_ptr<DraftEntry>> draft_entries_;
  std::unordered_map<std::int64_t, std::unique_ptr<TargetEntry>> target_entries_;
  std::unordered_map<std::int64_t, std::unique_ptr<DraftEntry>>
      sampled_draft_entries_;
  std::unordered_map<std::int64_t, std::unique_ptr<TargetEntry>>
      sampled_target_entries_;
  // Each batch bucket delegates ordinary-decode ownership to the shared runner.
  // Compression phases and request slots are live GPU metadata.
  std::unordered_map<std::int64_t, std::unique_ptr<DecodeEntry>>
      decode_entries_;
  std::int64_t replay_count_{};
  std::int64_t eager_fallback_count_{};
  std::int64_t capture_count_{};
  DeepseekV4GraphStageState draft_state_;
  DeepseekV4GraphStageState target_state_;
  DeepseekV4GraphStageState decode_state_;
};

}  // namespace qvac_grid
