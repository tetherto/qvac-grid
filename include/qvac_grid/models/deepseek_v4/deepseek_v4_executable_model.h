#pragma once

#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_dspark.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_request_cache.h"
#include "qvac_grid/model_executor/executable_model.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/model_executor/prefill_cuda_graph_runner.h"
#include "qvac_grid/speculative/dspark_phase_input.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace qvac_grid {

// The DSpark draft block's typed inputs. The proposal math and target cache
// mapping remain model-specific; the distinct draft ModelRunner owns execution.
struct DSparkForwardInput final : AttentionSpecInput {
  const DSV4AttnMetadata* metadata = nullptr;
  const std::vector<DeepseekV4RequestAllocation>* requests = nullptr;
  at::Tensor temperatures, greedy_mask, logits_out;
  bool metadata_staged = false;
  bool unpooled = false;
  std::int64_t prefix = 0;
};

// DSparkWorkerV2's staged draft or verify window (the hooks' prepare_draft /
// prepare_verify): device metadata for the target verify window and each
// row's pool allocation (padding rows borrow the sink).
// The window width is the per-request token count attention-DP
// synchronization scales by.
struct DeepseekV4DSparkInput final : DSparkPhaseInput {
  std::shared_ptr<DSV4BackendMetadata> metadata;
  std::vector<DeepseekV4RequestAllocation> requests;
};

class DeepseekV4DSparkExecutableModel final : public ExecutableModel {
 public:
  using Loader = std::function<std::unique_ptr<DeepseekV4ForCausalLMDSpark>(DeepseekV4Weights&)>;
  DeepseekV4DSparkExecutableModel(std::int64_t vocab, std::unique_ptr<DeepseekV4Weights> weights, Loader loader,
      DeepseekV4ForCausalLM::AllReduce reduce,
      DeepseekV4ForCausalLM::AllGather gather)
      : vocab_(vocab), loader_(std::move(loader)), reduce_(std::move(reduce)),
        gather_(std::move(gather)), weights_(std::move(weights)) {}
  std::string_view architecture() const noexcept override { return "DeepseekV4ForCausalLMDSpark"; }
  std::int64_t vocab_size() const noexcept override { return vocab_; }
  void load_weights() override;
  ModelRunnerOutput forward(ForwardBatch&, std::int64_t = 1) override;
  DeepseekV4ForCausalLMDSpark& model() const;
  void bind_cache(DeepseekV4TokenToKvPool&);
  // The DSpark draft pool's device pool infos: every stage's SWA buffer,
  // addressed by the target SWA indices.
  [[nodiscard]] std::vector<DevicePoolInfo> get_device_pool_infos() const;
  // DeepseekV4ForCausalLMDSpark under attention DP:
  // the stages' MoE joins the target's DP gather, so an idle shard forwards
  // IDLE.
  void set_dp_attention(DeepseekV4DpAttention);
  DSparkProposal propose(ModelRunner&, const at::Tensor& anchors,
      const DSV4AttnMetadata&, const std::vector<DeepseekV4RequestAllocation>&,
      const at::Tensor& temperatures = {}, const at::Tensor& greedy_mask = {},
      const at::Tensor& logits_out = {}, bool metadata_staged = false,
      bool unpooled = false, std::int64_t prefix = 0);
 private:
  std::int64_t vocab_;
  Loader loader_;
  DeepseekV4ForCausalLM::AllReduce reduce_;
  DeepseekV4ForCausalLM::AllGather gather_;
  std::unique_ptr<DeepseekV4Weights> weights_;
  std::unique_ptr<DeepseekV4ForCausalLMDSpark> model_;
  DeepseekV4TokenToKvPool* cache_ = nullptr;
  // Own the original stage buffers, without reallocating or changing placement.
  std::vector<at::Tensor> swa_storage_;
  DSparkProposal proposal_;
  std::optional<DeepseekV4DpAttention> dp_;
};

// DeepSeek adapter behind the same ExecutableModel contract as Qwen.
// ForwardBatch is the execution boundary. Request allocations are bound for
// the call because ForwardBatch does not own DeepSeek cache slots.
// split_forward_count other than 1 is rejected until a pipeline stage has
// constructed this model with a layer range.
// It keeps its own cache (its ModelRunner allocates no
// pools) until the DeepSeek track makes the cache a shared pool class.
class DeepseekV4ExecutableModel final : public ExecutableModel {
 public:
  // `load` builds the target from the checkpoint (ModelRunner.initialize).
  using Loader = std::function<DeepseekV4ForCausalLM&()>;
  DeepseekV4ExecutableModel(
      Loader load,
      std::int64_t vocab_size,
      DeepseekV4ForCausalLM::AllReduce all_reduce,
      DeepseekV4ForCausalLM::AllGather all_gather,
      std::int64_t layer_limit = 0);

  [[nodiscard]] std::string_view architecture() const noexcept override {
    return "DeepseekV4ForCausalLM";
  }
  void load_weights() override;
  // The profiled page pool (and the DSpark draft sharing it), bound before
  // the runner's alloc_memory_pool.
  void bind_cache(std::unique_ptr<DeepseekV4TokenToKvPool> cache,
                  DeepseekV4ForCausalLMDSpark* draft);
  void alloc_memory_pool() override;

  [[nodiscard]] ModelRunnerOutput forward(
      ForwardBatch& batch, std::int64_t split_forward_count = 1) override;
  [[nodiscard]] std::int64_t vocab_size() const noexcept override {
    return vocab_size_;
  }

  [[nodiscard]] DeepseekV4TokenToKvPool& cache() { return *owned_cache_; }
  // ModelRunner.forward of the scheduler's DECODE, EXTEND or MIXED batch:
  // logits (EXTEND pruned to each row's last token) and the DSpark draft's
  // target-hidden injection. `row_lengths` packs several
  // extend rows; without it EXTEND is one request.
  [[nodiscard]] ModelRunnerOutput run_batch(
      ModelRunner& runner, ForwardBatch& batch,
      const std::vector<DeepseekV4RequestAllocation>& requests,
      const std::vector<std::int64_t>* row_lengths = nullptr);

  // One forward through `runner` with these allocations bound.
  [[nodiscard]] DeepseekV4ModelOutput run(
      ModelRunner& runner,
      ForwardMode mode,
      const at::Tensor& input_ids,
      const at::Tensor& positions,
      const std::vector<DeepseekV4RequestAllocation>& requests,
      const DSV4AttnMetadata* metadata,
      const std::vector<std::int64_t>* row_lengths,
      std::size_t num_prefill_reqs,
      std::int64_t split_forward_count = 1, bool metadata_staged = false);

  [[nodiscard]] const DeepseekV4ModelOutput& last_output() const {
    return last_output_;
  }

  // Attention DP: the worker's TP and attention-TP groups and the package
  // kernels the DP row transports launch. Set before the first forward.
  using DpAttention = DeepseekV4DpAttention;
  void set_dp_attention(DpAttention dp_attention);
  [[nodiscard]] bool dp_attention() const noexcept { return dp_.has_value(); }
  // The layer call of one MLP-synchronized forward under attention DP (the
  // forward batch with its gathered input_ids_global): an eager batch, or a
  // DP decode graph's static capture batch. It borrows `batch`, which must
  // outlive the forward.
  [[nodiscard]] DeepseekV4LayerCall dp_layer_call(ForwardBatch& batch) const;

  // Breakable prefill CUDA graphs (--cuda-graph-backend-prefill breakable):
  // the shared runner captures each token
  // bucket through this model at startup. Attention TP only.
  [[nodiscard]] CudaGraphInit::Prefill prefill_graph_init(
      ModelRunner& runner, const std::vector<std::int64_t>& buckets,
      std::int64_t max_capture_tokens);
  void release_cuda_graphs() override;

 private:
  class PrefillCapture;
  void capture_prefill_shape(std::int64_t padded, std::int64_t live);
  [[nodiscard]] DeepseekV4ModelOutput run_prefill_graph(
      const at::Tensor& input_ids, const at::Tensor& positions, std::int64_t padded);

  // Destroyed last: the graphs and the adapter use it.
  std::unique_ptr<DeepseekV4TokenToKvPool> owned_cache_;
  Loader load_;
  DeepseekV4ForCausalLM* model_ = nullptr;
  DeepseekV4ForCausalLMDSpark* draft_ = nullptr;
  DeepseekV4TokenToKvPool* cache_ = nullptr;
  std::int64_t vocab_size_;
  DeepseekV4ForCausalLM::AllReduce all_reduce_;
  DeepseekV4ForCausalLM::AllGather all_gather_;
  std::int64_t layer_limit_;

  const std::vector<DeepseekV4RequestAllocation>* requests_ = nullptr;
  const std::vector<std::int64_t>* row_lengths_ = nullptr;
  std::size_t num_prefill_reqs_ = 0;
  DeepseekV4ModelOutput last_output_;
  bool batch_logits_ = false;
  std::optional<DpAttention> dp_;
  ModelRunner* prefill_runner_ = nullptr;
  PrefillCudaGraphRunner* prefill_graph_runner_ = nullptr;
  std::shared_ptr<PrefillCudaGraphModel> prefill_capture_;
  // The replay's live rows, read by the retained attention breaks.
  DeepseekV4PrefillGraphLive prefill_live_;
};

}  // namespace qvac_grid
