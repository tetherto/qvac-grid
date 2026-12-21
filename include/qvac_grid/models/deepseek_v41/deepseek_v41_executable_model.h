#pragma once
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_decoder_layer.h"
#include "qvac_grid/model_executor/executable_model.h"
#include "qvac_grid/model_executor/model_runner_output.h"
#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/multimodal/multimodal_embedding.h"
#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include <optional>
namespace qvac_grid {
// Early target taps are captured before late-tail pruning. Put those rows
// on the same index set that subsequent taps observe before packing stages.
void deepseek_v41_select_auxiliary_rows(std::vector<at::Tensor>& features,
    const at::Tensor& rows);
class ModelRunner;
struct DeepseekV41VerifyInput final : DSV4LowRatioInput {
  DeepseekV41EngramHistory::VerifyHistory history;
};
// Target-only model. The worker owns physical allocation, loaded parameters and
// tokenizer-derived Engram metadata; the model owns decoder execution and
// per-request history transitions. Collectives are rank-local transport hooks.
class DeepseekV41ExecutableModel final : public ExecutableModel {
 public:
  using AllReduce=std::function<void(at::Tensor&)>;
  using AllGather=std::function<at::Tensor(const at::Tensor&)>;
  using Layers=std::vector<std::unique_ptr<DeepseekV41DecoderLayer>>;
  // process_weights_after_loading (Marlin repack/padding), before profiling.
  static Layers make_layers(DeepseekV41Parameters& parameters,const json::Value& config,
      const PackageKernels& kernels,DeepseekAotOps& ops,LinearParallelGroup tp);
  // `load` loads the checkpoint's parameters (ModelRunner.initialize); the
  // decoder layers are built over them.
  using Loader=std::function<DeepseekV41Parameters&()>;
  DeepseekV41ExecutableModel(Loader load,const json::Value& config,
      const PackageKernels& kernels,DeepseekAotOps& ops,
      LinearParallelGroup tp,AllReduce all_reduce,AllGather all_gather);
  std::string_view architecture() const noexcept override { return "DeepseekV41ForCausalLM"; }
  std::int64_t vocab_size() const noexcept override { return vocab_; }
  void load_weights() override;
  // The profiled pools, their attention backend and the request tables,
  // bound before the runner's alloc_memory_pool.
  void bind_fused_moe_post(const std::shared_ptr<const DeepseekV41FusedMoePost>& post) {
    for(auto& layer:layers_)layer->bind_fused_moe_post(post);
    // Not after the last layer, nor before an Engram layer.
    for(std::size_t l=0;l+1<layers_.size();++l)
      if(!layers_[l+1]->has_engram())layers_[l]->bind_next_boundary(layers_[l+1]->attention_norm_weight());
  }
  void bind_fused_attn_post(const std::shared_ptr<const DeepseekV41FusedAttnPost>& post) {
    for(auto& layer:layers_)layer->bind_fused_attn_post(post);
  }
  // Attention DP: the per-layer NVFP4 MoE input scales prequantized gathers
  // share (collective over the TP group, before serving).
  void agree_prequant_input_scales(NcclGroup& group,std::int64_t attn_tp_size) {
    for(auto& layer:layers_)layer->agree_prequant_input_scale(group,attn_tp_size);
  }
  void bind_cache(DeepseekV4AttnBackend& attention,DeepseekV41KvPool& pool,
      std::unique_ptr<DeepseekV41EngramHistory> history,
      at::Tensor request_table,at::Tensor full_to_swa);
  void alloc_memory_pool() override;
  void prepare_multimodal_inputs(ForwardBatch&) override;
  void clear_multimodal_cache() override { mm_embedding_.clear(); }
  ModelRunnerOutput forward(ForwardBatch& batch,std::int64_t split_forward_count=1) override;
  DSV4LowRatioMetadata prepare_decode_graph_metadata(ForwardBatch& batch);
  ModelRunnerOutput forward_prepared(ForwardBatch& batch,
                                    std::shared_ptr<DSV4LowRatioMetadata> metadata);
  // ModelRunner::init_cuda_graphs inputs for the ordinary decode buckets.
  [[nodiscard]] CudaGraphInit::Decode decode_graph_init(ModelRunner& runner,
                                                        const std::vector<std::int64_t>& buckets);
  // Breakable prefill graphs (--cuda-graph-backend-prefill breakable): token
  // buckets, captured by the shared runner.
  [[nodiscard]] CudaGraphInit::Prefill prefill_graph_init(ModelRunner& runner,
      const std::vector<std::int64_t>& buckets,std::int64_t max_capture_tokens);
  // NCCL graph nodes retain communicator registrations: destroy the prefill
  // segments before ModelRunner shuts down the TP group.
  void release_cuda_graphs() override;
  // The worker calls restore with the retained raw prefix on cache hits,
  // retraction and slot reassignment, before forwarding the uncached suffix.
  void restore_history(std::int64_t slot,const std::vector<std::int64_t>& prefix);
  void end_sequence(std::int64_t slot) override;
  void configure_dspark(std::vector<std::int64_t> target_layers);
  // Attention DP (under an MLP-synchronized batch): the layers' transports
  // carry each forward's DP rows and the LogitsProcessor gathers DP rows (or
  // uses the attention-TP head with --enable-dp-lm-head). Set once after
  // loading, when the parameters partition attention for DP.
  void set_dp_attention(DeepseekV4DpAttention dp_attention,bool enable_dp_lm_head);
  [[nodiscard]] bool dp_attention() const noexcept { return dp_.has_value(); }
  void commit_verified(DeepseekV41VerifyInput& input,const at::Tensor& commit_lengths);
  void prepare_verify(ForwardBatch& batch);
 private:
  Loader load_;
  json::Value raw_;
  LinearParallelGroup tp_;
  const PackageKernels* kernels_;
  DeepseekAotOps* ops_;
  DeepseekV4AttnBackend* attention_{};
  DeepseekV41KvPool* pool_{};
  LinearBase* embedding_{};
  ParallelLMHead* head_{};
  std::int64_t vocab_,hc_;
  double eps_;
  bool dump_rank_{};
  at::Tensor norm_,table_,mapping_;
  std::vector<std::unique_ptr<DeepseekV41DecoderLayer>> layers_;
  std::optional<c10::cuda::CUDAStream> hc_stats_stream_;
  std::vector<std::int64_t> hash_layers_;
  std::vector<std::int64_t> dspark_layers_;
  std::unique_ptr<DeepseekV41EngramHistory> history_;
  AllReduce all_reduce_;
  AllGather all_gather_;
  std::shared_ptr<ExpertLayoutPrefillPolicy> expert_layout_prefill_;
  std::optional<LogitsProcessor> logits_;
  std::optional<DeepseekV4DpAttention> dp_;
  std::int64_t hidden_{};
  // Every layer's DP collectives (Engram lookup, MoE transport) and the DP
  // logits gather of a shard with no rows.
  ModelRunnerOutput forward_idle(ForwardBatch& batch);
  [[nodiscard]] LogitsProcessorOutput compute_logits(const at::Tensor& hidden,
      const LogitsMetadata& metadata);
  DeepseekV41VisionModel* vision_{};
  std::int64_t image_token_id_{};
  MultimodalEmbedding mm_embedding_{100*1024*1024};
  // Breakable prefill: the runner (bound before capture) and the adapter
  // the shared runner captures through.
  class PrefillCapture;
  friend class PrefillCapture;
  ModelRunner* prefill_runner_{};
  PrefillCudaGraphRunner* prefill_graph_runner_{};
  std::shared_ptr<PrefillCudaGraphModel> prefill_capture_;
  ModelRunnerOutput forward_prefill_graph(ForwardBatch& batch);
  ModelRunnerOutput run_prefill_graph(ForwardBatch& batch,
      std::shared_ptr<DSV4LowRatioMetadata> full);
  std::vector<at::Tensor> prefill_graph_body(const std::vector<at::Tensor>& inputs);
  // The decoder replay tail in one break (prefill-graph shapes of at least
  // kTailBreakTokens): the late layers on the live tail rows, from a row-bucket
  // tail graph when one covers them, eagerly otherwise; returns bucket-padded
  // outputs.
  std::vector<at::Tensor> prefill_tail_break(const std::vector<at::Tensor>& inputs,
      std::size_t late_start,bool pre,bool hashed,const std::vector<std::size_t>& auxiliary_slots);
  // Row-bucket graphs for the decoder replay tail: breakable graphs of the late
  // layers over buckets of SWA-window rows up to kTailGraphMaxRows, captured at
  // startup after the prefill buckets. Inputs: residual, token ids, positions,
  // then pre and Engram hashes when the break carries them; the attention
  // breaks read the bound live tail metadata.
  std::unique_ptr<BreakableCudaGraph> tail_graphs_;
  std::int64_t tail_graph_step_{},tail_graph_max_rows_{};
  // The break inputs' trailing shapes and options, recorded while the
  // prefill buckets capture, so the startup tail capture keys the same graphs.
  struct TailInputLayout {
    std::vector<std::int64_t> residual,pre,hashes;
    at::TensorOptions residual_options,ids_options,pre_options,hashes_options;
    bool has_pre{},hashed{};
  };
  std::optional<TailInputLayout> tail_layout_;
  [[nodiscard]] std::optional<std::int64_t> tail_graph_rows(std::int64_t rows) const;
  std::vector<at::Tensor> tail_graph_body(const std::vector<at::Tensor>& inputs,bool pre,bool hashed);
  std::vector<at::Tensor> run_tail_graph(std::vector<at::Tensor> inputs,bool pre,bool hashed);
  void capture_tail_graphs();
  // The live tail metadata and batch of the replay in progress (stable
  // members, as eager breaks require).
  std::shared_ptr<DSV4LowRatioMetadata> prefill_tail_live_;
  ForwardBatch* prefill_batch_live_{};
  void capture_prefill_shape(std::int64_t padded,std::int64_t live);
};
}  // namespace qvac_grid
