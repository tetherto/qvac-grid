#pragma once

// Qwen3.5 target model, attention metadata and runner-owned KV/recurrent
// pools. The EAGLE wrapper owns its separate MTP draft worker; shared runners
// own ordinary and speculative CUDA graphs.

#include "qvac_grid/kernels/aot_library.h"

#include <algorithm>
#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/model_executor/cuda_graph_runner.h"
#include "qvac_grid/model_executor/executable_model.h"
#include "qvac_grid/layers/attention/linear_attn_backend.h"
#include "qvac_grid/multimodal/multimodal_embedding.h"
#include "qvac_grid/models/qwen3_5/hybrid_runtime_options.h"
#include "qvac_grid/model_executor/model_adapter.h"
#include "qvac_grid/model_executor/model_runner_output.h"
#include "qvac_grid/observability/device_timer.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_executor/prefill_cuda_graph_runner.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_model.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_mtp.h"
#include "qvac_grid/sampling/sampling_batch_info.h"
#include "qvac_grid/speculative/speculative_model.h"

#include <ATen/cuda/CUDAEvent.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace qvac_grid {

class ModelRunner;
class Qwen3_5EagleDraftWorker;

// Prepared TARGET_VERIFY metadata; the target runner remains the sole model
// dispatch boundary during eager execution and speculative graph capture.
struct Qwen3_5VerifyInput final : AttentionSpecInput {
  Qwen3_5Batch batch;
};

// What an EXTEND or decode forward did, for the forward trace.
struct Qwen3_5ForwardObservation {
  std::int64_t padded_tokens = 0;  // EXTEND: the prefill graph bucket (0: none)
  std::int64_t padded_batch = 0;   // decode: the batch size it ran at
  bool graph_replay = false;
  std::uint64_t collective_graph_nodes = 0;
};

class Qwen3_5ExecutableModel final : public ExecutableModel,
                                    private PrefillCudaGraphModel {
 public:
  // `kernels` and `tuning` belong to the caller and outlive the model.
  // `rendezvous`: a process-rank worker's (the FlashInfer all-reduce
  // workspace exchange); null for a process driving every rank.
  Qwen3_5ExecutableModel(ModelRunner& runner, const ModelRuntimeContext& context,
                         HybridRuntimeOptions options,
                         std::shared_ptr<AotKernelPackage> package,
                         const PackageKernels& kernels, const AutotuneTable& tuning,
                         std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous = nullptr);
  ~Qwen3_5ExecutableModel() override;

  [[nodiscard]] std::string_view architecture() const noexcept override;
  // ModelRunner.initialize: the target and draft weights.
  void load_weights() override;
  [[nodiscard]] RotaryCacheReservation rotary_cache_reservation() const override;
  // alloc_memory_pool: the pools sized from the memory left
  // (kv_cache_configurator, resolving the sizes the options left at 0).
  void alloc_memory_pool() override;
  void set_speculative_draft_layout(const ModelMemoryLayout&) override;
  [[nodiscard]] std::unique_ptr<AttentionBackend> make_attention_backend() override;
  [[nodiscard]] CudaGraphInit cuda_graph_init() override;
  void after_cuda_graphs() override;
  // EXTEND: the next-token logits of each request's last token, its input
  // logprobs with return_logprob, and with CaptureHiddenMode.FULL the hidden
  // state of every token (the draft's prefill input).
  [[nodiscard]] ModelRunnerOutput forward(ForwardBatch& batch,
                                          std::int64_t split_forward_count = 1) override;
  [[nodiscard]] std::int64_t vocab_size() const noexcept override;
  void set_dflash_layers_to_capture(std::span<const std::int64_t> ids) override;
  const VocabParallelEmbedding& get_input_embeddings() const override;
  const ParallelLMHead& lm_head() const override;
  void copy_recurrent_slot(std::int64_t source, std::int64_t target) override;
  void clear_recurrent_slot(std::int64_t slot) override;
  void release_cuda_graphs() override;
  void prepare_decode_graph(ForwardBatch& batch, std::int64_t padded_batch) override;
  void prepare_speculative_graph_inputs(ForwardBatch&) override;
  void prepare_multimodal_inputs(ForwardBatch&) override;
  void clear_multimodal_cache() override { mm_embedding_.clear(); }
  void begin_sequence(std::int64_t slot) override { mrope_deltas_.erase(slot); }
  void begin_external_sequence(std::int64_t slot, std::int64_t) override { mrope_deltas_.erase(slot); }
  void end_sequence(std::int64_t slot) override { mrope_deltas_.erase(slot); }
  void reset_state() override { mrope_deltas_.clear(); }

  // The options with the sizes load_weights resolved.
  [[nodiscard]] const HybridRuntimeOptions& options() const noexcept { return options_; }
  [[nodiscard]] const Qwen3_5TextConfig& config() const noexcept { return model_->config(); }
  [[nodiscard]] const Qwen3_5TextConfig& local_config() const noexcept {
    return model_->local_config();
  }
  [[nodiscard]] bool fp8_kv_cache() const noexcept { return model_->fp8_kv_cache(); }
  // A speculative algorithm is configured: the target verifies an MTP draft,
  // an external DFLASH draft or draft-free (NGRAM) proposals.
  [[nodiscard]] bool speculative() const noexcept {
    return draft_ != nullptr || (!context_.speculative_algorithm.empty() &&
                                 context_.speculative_algorithm != "none");
  }
  // Widest verify of any (adaptive) runtime state: sizes pools and buffers.
  [[nodiscard]] std::int64_t max_draft_tokens() const noexcept {
    return std::max(options_.speculative_num_draft_tokens, options_.speculative_max_num_draft_tokens);
  }
  [[nodiscard]] const char* configured_collective_backend() const {
    return model_->configured_collective_backend();
  }
  [[nodiscard]] std::uint64_t piecewise_replays() const { return model_->piecewise_replays(); }
  [[nodiscard]] std::uint64_t optimized_allreduce_calls() const {
    return model_->optimized_allreduce_calls();
  }
  [[nodiscard]] const Qwen3_5ForwardObservation& last_forward() const noexcept {
    return observation_;
  }

  // A decode step over the requests in state_slots at positions (their
  // sequence lengths - 1). seed_tokens[row] >= 0 is the row's input token;
  // -1 takes the token the previous step sampled for its request slot, still
  // on the device (event_loop_overlap). With `sampling` the step is sampled
  // at once; otherwise sample_decode_step samples it.
  [[nodiscard]] DecodeStep launch_decode_step(std::span<const std::int64_t> state_slots,
                                              std::span<const std::int64_t> positions,
                                              std::span<const std::int64_t> seed_tokens,
                                              const SamplingBatchInfo* sampling,
                                              const DecodeInput* input = nullptr);
  void sample_decode_step(DecodeStep& step, const SamplingBatchInfo& sampling);
  [[nodiscard]] std::vector<SampledToken> collect_decode_step(DecodeStep& step);
  // The largest captured decode batch (0 without decode graphs).
  [[nodiscard]] std::int64_t max_decode_step_batch() const noexcept;
  // Decode graph replays so far, and a bucket's graph node count (0 for a
  // bucket without a graph).
  [[nodiscard]] std::uint64_t decode_graph_replays() const noexcept;
  [[nodiscard]] std::size_t decode_graph_node_count(std::int64_t batch_size) const;

  void attach_draft_worker(Qwen3_5EagleDraftWorker* draft) { draft_ = draft; }
  const Qwen3_5EagleDraftWorker* draft_worker() const noexcept { return draft_; }

 private:
  MultimodalEmbedding mm_embedding_{100*1024*1024};
  std::unordered_map<std::int64_t,std::int64_t> mrope_deltas_;
  friend class Qwen3_5EagleDraftWorker;
  Qwen3_5EagleDraftWorker* draft_ = nullptr; // owned by the EAGLE worker
  std::optional<ModelMemoryLayout> external_draft_layout_;
  struct DecodeGraph;
  // The attention metadata of the last EXTEND forward, which the draft
  // prefill reuses.
  struct ExtendAttention {
    std::vector<std::int64_t> state_slots;
    std::vector<std::int32_t> qo_indptr, kv_indptr;
    at::Tensor kv_indices;
    at::Tensor out_cache_loc;
    at::Tensor hidden;
    at::Tensor input_embeds;
    std::int64_t tokens = 0, padded_tokens = 0;
  };

  [[nodiscard]] Qwen3_5Batch decode_graph_batch(std::int64_t batch_size) const;
  // The decode graphs' shared static inputs, sized for the largest bucket.
  void init_decode_graph_inputs(std::int64_t max_bs);
  [[nodiscard]] std::unique_ptr<CudaGraphModel> make_decode_graph(const DecodeGraphKey& key);
  void capture_prefill_shape(std::int64_t padded_tokens,
                             std::int64_t live_tokens) override;
  void finish_prefill_capture() override;

  ModelRunner& runner_;
  ModelRuntimeContext context_;
  std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous_;
  HybridRuntimeOptions options_;
  at::Device device_;
  std::shared_ptr<AotKernelPackage> package_;
  const PackageKernels& kernels_;
  const AutotuneTable& tuning_;
  std::unique_ptr<Qwen3_5Model> model_;
  at::Tensor prepare_decode(ForwardBatch& batch, std::int64_t padded_batch, bool graph);
  std::vector<std::shared_ptr<PagedAttentionKvPool>> kv_pools_;
  // One shared MambaPool per local TP rank. Process-per-rank serving has one
  // entry; the vector preserves the same model API for local-rank fixtures.
  std::vector<std::shared_ptr<MambaStatePool>> state_pools_;
  AttentionBackend* attention_backend_ = nullptr;  // runner-owned
  AttentionBackend* prefill_backend_ = nullptr;  // children of the above
  AttentionBackend* decode_backend_ = nullptr;
  ChunkStateLayout gdn_chunk_state_layout_ = ChunkStateLayout::TritonChunkStates;
  // Resolved in load_weights (attention_registry reads them from the runner
  // before the pools exist); consumed by the later startup phases.
  std::int64_t pre_load_available_ = 0;
  LinearAttnBackends linear_backends_;
  at::Tensor positions_;  // int64 [3, chunked_prefill_size], graph-style stride

  // Non-owning adapter lookup for host attention planning. The shared runner
  // owns adapters and graphs, and destroys graphs before their static inputs.
  std::map<std::int64_t, DecodeGraph*> decode_graphs_;

  // Static inputs shared by every bucket's graph (views of the first rows).
  at::Tensor graph_input_ids_, graph_out_cache_loc_, graph_qo_indptr_, graph_kv_indptr_,
      graph_kv_indices_, graph_kv_last_page_len_, graph_state_slots_, graph_last_token_rows_;
  // The device buffers the int64 / int32 inputs are views of, and their
  // pinned host images.
  at::Tensor graph_i64_, graph_i32_, graph_host_i64_, graph_host_i32_;
  // Element offsets of the segments (each 16-byte aligned).
  std::int64_t graph_i64_stride_ = 0, graph_slots_offset_ = 0, graph_kv_indices_offset_ = 0;
  std::optional<c10::cuda::CUDAStream> alt_stream_;  // the model's "alt" stream
  // Recorded on every rank once a graph step's inputs have been copied to
  // the device.
  std::vector<std::unique_ptr<at::cuda::CUDAEvent>> rank_graph_inputs_copied_;

  ExtendAttention last_extend_;
  Qwen3_5ForwardObservation observation_;
};

}  // namespace qvac_grid
